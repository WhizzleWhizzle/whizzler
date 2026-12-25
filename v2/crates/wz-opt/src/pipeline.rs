//! Pass manager (`OptPipeline`), target cost model, [`PreservedAnalyses`],
//! [`AnalysisCache`], and centralized `-Os`/`-Oz` expansion oracle.

use std::cmp::Reverse;
use std::fmt;
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, FuncId, Function, Module, Opcode, RegionKind, Signature, verify_function,
    verify_module,
};
use wz_runtime::ContentCache;
use wz_target::{Arch, CallingConv, OptLevel, SimdWidth, TargetSpec};

use crate::analysis::{
    CallGraph, CfgInfo, ColdTierMap, DomTree, FnEffectSummary, LoopForest, PostDomTree,
    ScevAnalysis, Tier,
};
use crate::optimize_for_size;
use crate::passes::heap_opt::HeapOptSummary;

/// Optimization error returned by [`OptPipeline`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OptError {
    /// IR verification failed before or after `pass`.
    VerifyFailed {
        pass: String,
        details: String,
    },
    /// Pass reported an internal error.
    PassFailed {
        pass: String,
        details: String,
    },
}

impl fmt::Display for OptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::VerifyFailed { pass, details } => {
                write!(f, "wz-opt verification failed after `{pass}`: {details}")
            }
            Self::PassFailed { pass, details } => {
                write!(f, "wz-opt pass `{pass}` failed: {details}")
            }
        }
    }
}

impl std::error::Error for OptError {}

/// Centralized `-Os`/`-Oz` and `ColdTier` loop-expansion gate (`06-wz-opt.md` §4.3).
///
/// Every loop vectorization and unrolling pass MUST query this oracle before
/// transforming a loop so size-sensitive profiles never suffer code bloat.
#[inline]
pub const fn allow_loop_expansion(
    level: OptLevel,
    block_tier: Tier,
    orig_est_bytes: u32,
    new_est_bytes: u32,
) -> bool {
    if optimize_for_size(level) || matches!(block_tier, Tier::Cold) {
        new_est_bytes <= orig_est_bytes
    } else if matches!(block_tier, Tier::Hot) {
        true
    } else {
        new_est_bytes <= orig_est_bytes.saturating_add(64)
    }
}

/// Target-specific cost parameters driving inlining, LUT lowering, and vectorization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetCostModel {
    pub target: TargetSpec,
    /// Preferred native byte-vector width in bytes (`16` on ARM64/SSE2, `32` on AVX2, `64` on AVX-512).
    pub native_vec_bytes: u32,
    /// Estimated average instruction size in bytes (`4` on AArch64, `4` on x86-64).
    pub avg_inst_bytes: u32,
    /// Estimated call-site overhead in cost units.
    pub call_overhead: u32,
    /// Estimated branch-chain bytes per equality case.
    pub switch_case_bytes: u32,
    /// Estimated bytes for a single LUT bounds-check + indexed load sequence.
    pub lut_overhead_bytes: u32,
}

impl TargetCostModel {
    /// Derives a clean target cost model from a [`TargetSpec`].
    pub fn from_target(target: TargetSpec) -> Self {
        let native_vec_bytes = match target.features.max_simd_width() {
            SimdWidth::V512 => 64,
            SimdWidth::V256 => 32,
            SimdWidth::V128 | SimdWidth::Scalar => 16,
        };
        let (avg_inst_bytes, switch_case_bytes, lut_overhead_bytes) = match target.arch {
            Arch::AArch64 => (4, 8, 20),
            Arch::X86_64 => (4, 10, 24),
        };
        Self {
            target,
            native_vec_bytes,
            avg_inst_bytes,
            call_overhead: 5,
            switch_case_bytes,
            lut_overhead_bytes,
        }
    }

    /// Inline cost threshold for a given `(OptLevel, Tier)` pair (`06-wz-opt.md` §3.9).
    pub const fn inline_threshold(&self, level: OptLevel, tier: Tier, max_budget: u32) -> u32 {
        let base = match (level, tier) {
            (OptLevel::None, _) => 0,
            (OptLevel::MinSize, _) => 8,
            (OptLevel::Size, _) => 20,
            (OptLevel::Less, _) => 25,
            (OptLevel::Default, Tier::Cold) => 15,
            (OptLevel::Default, Tier::Default) => 110,
            (OptLevel::Default, Tier::Hot) => 220,
            // Under -O3 with cold_tier, ColdTier blocks demote to -Os budgets!
            (OptLevel::Aggressive, Tier::Cold) => 20,
            (OptLevel::Aggressive, Tier::Default) => 150,
            (OptLevel::Aggressive, Tier::Hot) => 550,
        };
        if base > max_budget {
            max_budget
        } else {
            base
        }
    }
}

/// Configuration for [`OptPipeline`] (`06-wz-opt.md` §1.2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptPipelineConfig {
    pub level: OptLevel,
    pub target: TargetCostModel,
    /// Run `wz_ir::verify_function` / `verify_module` after every individual pass.
    pub verify_each: bool,
    /// Enable cross-crate `WFC6` canonical monomorphization cache (§5.8).
    pub enable_mono_cache: bool,
    /// Enable `cold_tier` O3 auto-tiering (§3.9; default `true` under `-O3`).
    pub cold_tier_enabled: bool,
    /// Upper clamp on inline cost threshold.
    pub max_inline_budget: u32,
    /// Allow `SroaMem2RegPass` to scalarize in-bounds stack-slot `Memcpy`s without
    /// proving every source byte (including struct/enum padding) was previously initialized.
    /// Kept `false` by default for strict IR-interpreter parity; enabled for native codegen.
    pub allow_uninit_memcpy_scalarize: bool,
    /// Intra-module worker thread count for independent function passes (`1` = sequential).
    pub threads: usize,
    /// Cross-partition external symbols provably guaranteed never to unwind (populated by
    /// ThinLTO from globally sound per-partition summaries; `None` outside cross-partition LTO).
    pub extern_nounwind: Option<Arc<FxHashSet<String>>>,
}

impl OptPipelineConfig {
    /// Builds default configuration for `(level, target)`.
    pub fn for_level(level: OptLevel, target: TargetSpec) -> Self {
        let max_inline_budget = match level {
            OptLevel::None => 0,
            OptLevel::MinSize => 12,
            OptLevel::Size => 28,
            OptLevel::Less => 35,
            OptLevel::Default => 220,
            OptLevel::Aggressive => 650,
        };
        Self {
            level,
            target: TargetCostModel::from_target(target),
            verify_each: cfg!(debug_assertions),
            enable_mono_cache: level != OptLevel::None,
            cold_tier_enabled: matches!(level, OptLevel::Aggressive | OptLevel::Default),
            max_inline_budget,
            allow_uninit_memcpy_scalarize: false,
            threads: 1,
            extern_nounwind: None,
        }
    }

    /// Sets the intra-module worker thread count (`>= 1`).
    #[inline]
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }
}

/// Bitset of analyses preserved across a pass run (`06-wz-opt.md` §1.2).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct PreservedAnalyses(u32);

impl PreservedAnalyses {
    pub const NONE: Self = Self(0);
    pub const CFG: Self = Self(1 << 0);
    pub const DOM_TREE: Self = Self(1 << 1);
    pub const POST_DOM_TREE: Self = Self(1 << 2);
    pub const LOOP_FOREST: Self = Self(1 << 3);
    pub const SCEV: Self = Self(1 << 4);
    pub const ALIAS_INFO: Self = Self(1 << 5);
    pub const CALL_GRAPH: Self = Self(1 << 6);
    pub const EFFECTS: Self = Self(1 << 7);
    pub const COLD_TIER: Self = Self(1 << 8);
    /// Signals that a `ModulePass` already invalidated every individual `FunctionAnalysisCache`
    /// it mutated, so `AnalysisCache::invalidate_module` must preserve untouched functions' caches.
    pub const FUNC_CACHES_MANAGED: Self = Self(1 << 9);
    pub const ALL: Self = Self(0x3FF);

    /// Preserves all CFG-shape analyses (valid when a pass only edits non-terminator instructions).
    pub const CFG_ONLY: Self = Self(
        Self::CFG.0 | Self::DOM_TREE.0 | Self::POST_DOM_TREE.0 | Self::LOOP_FOREST.0,
    );

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    #[inline]
    pub const fn contains(self, flag: Self) -> bool {
        (self.0 & flag.0) == flag.0
    }
}

/// Lazily computed, invalidation-tracked analysis cache for one function.
#[derive(Default)]
pub struct FunctionAnalysisCache {
    cfg: Option<CfgInfo>,
    dom: Option<DomTree>,
    post_dom: Option<PostDomTree>,
    loops: Option<LoopForest>,
    scev: Option<ScevAnalysis>,
    cold_tiers: Option<ColdTierMap>,
    module_effects: Option<Arc<FxHashMap<FuncId, FnEffectSummary>>>,
    cold_or_noreturn: Option<Arc<FxHashSet<FuncId>>>,
    func_sigs: Option<Arc<FxHashMap<FuncId, Signature>>>,
    readonly_funcs: Option<Arc<FxHashSet<FuncId>>>,
    heap_opt_summary: Option<Arc<HeapOptSummary>>,
    /// Bitmask of idempotent function passes proven to return `PreservedAnalyses::ALL`
    /// on this function since its last mutation.
    clean_passes: u32,
    /// `AnalysisCache::effects_gen` observed when `CLEAN_EFFECTS_MASK` bits were set.
    clean_effects_gen: u64,
    /// `AnalysisCache::func_sigs_gen` observed when `CLEAN_FUNC_SIGS_MASK` bits were set.
    clean_func_sigs_gen: u64,
    /// Set by an idempotent full-function fixpoint pass (e.g. `CfgSimplifyPass`) when it
    /// mutated the function but exited its internal loop on a clean no-op sweep.
    fixpoint_reached: bool,
    /// Set when a CFG-mutating pass (e.g. `CfgSimplifyPass`) hands back freshly computed
    /// post-mutation `cfg`/`dom` so `invalidate(NONE)` keeps them instead of forcing the
    /// next pass to recompute them immediately.
    fresh_cfg_dom: bool,
}

const CLEAN_CFG_SIMPLIFY: u32 = 1 << 0;
const CLEAN_INSTCOMBINE: u32 = 1 << 1;
const CLEAN_SCCP: u32 = 1 << 2;
const CLEAN_FILL_MEMSET: u32 = 1 << 3;
const CLEAN_TAIL_REC: u32 = 1 << 4;
const CLEAN_SROA: u32 = 1 << 5;
const CLEAN_DSE_ADCE: u32 = 1 << 6;
const CLEAN_GVN: u32 = 1 << 7;
const CLEAN_REASSOC: u32 = 1 << 8;
const CLEAN_CARRIED_VALUES: u32 = 1 << 9;
const CLEAN_NARROW_COPIES: u32 = 1 << 10;
const CLEAN_SINK_COLD_DEFS: u32 = 1 << 11;
const CLEAN_SWITCH_BIT_TEST: u32 = 1 << 12;
const CLEAN_LICM: u32 = 1 << 13;

const CLEAN_EFFECTS_MASK: u32 = CLEAN_SROA | CLEAN_DSE_ADCE | CLEAN_GVN | CLEAN_LICM;
const CLEAN_FUNC_SIGS_MASK: u32 = CLEAN_TAIL_REC | CLEAN_SROA;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
struct SummaryGens {
    effects_gen: u64,
    func_sigs_gen: u64,
}

#[inline]
fn func_has_direct_defined_call(func: &Function, module: &Module) -> bool {
    func.aux_calls.iter().any(|cd| {
        matches!(
            cd.target,
            wz_ir::CallTarget::Direct(cid)
                if matches!(module.func_index.get(cid.index()), Some(wz_ir::FuncEntry::Defined(_)))
        )
    })
}

#[inline]
fn clean_pass_bit(name: &str, func: &Function, module: &Module) -> u32 {
    match name {
        "cfg-simplify" => CLEAN_CFG_SIMPLIFY,
        "instcombine" => CLEAN_INSTCOMBINE,
        "sccp" => CLEAN_SCCP,
        "fill-memset" => CLEAN_FILL_MEMSET,
        "tail_rec" => CLEAN_TAIL_REC,
        "sroa-mem2reg" => CLEAN_SROA,
        "dse-adce" => CLEAN_DSE_ADCE,
        // `GvnPass::callee_is_arg_mem_only` can inspect direct defined callees' bodies;
        // only cache clean state when the function has no direct calls to defined functions.
        "gvn" if !func_has_direct_defined_call(func, module) => CLEAN_GVN,
        "reassoc" => CLEAN_REASSOC,
        "carried-values" => CLEAN_CARRIED_VALUES,
        "narrow-copies" => CLEAN_NARROW_COPIES,
        "sink-cold-defs" => CLEAN_SINK_COLD_DEFS,
        "switch-bit-test" => CLEAN_SWITCH_BIT_TEST,
        // `LicmPass` can inspect direct defined callees via `readonly_funcs`; only cache
        // clean state when the function has no direct calls to defined functions.
        "licm" if !func_has_direct_defined_call(func, module) => CLEAN_LICM,
        _ => 0,
    }
}

/// Returns `true` iff the reachable CFG has at least one RPO back-edge (`rpo_index(succ) <= rpo_index(bb)`).
/// Every natural loop header dominates its latch and therefore strictly precedes or equals the latch
/// in any RPO traversal; when this returns `false`, `LoopForest::compute` is guaranteed empty.
#[inline]
pub(crate) fn cfg_has_rpo_back_edge(cfg: &CfgInfo) -> bool {
    for (u_rpo, &bb) in cfg.rpo().iter().enumerate() {
        for &succ in cfg.succs(bb) {
            if let Some(v_rpo) = cfg.rpo_index(succ)
                && v_rpo <= u_rpo
            {
                return true;
            }
        }
    }
    false
}

impl FunctionAnalysisCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Invalidates every analysis bit NOT present in `preserved`.
    pub fn invalidate(&mut self, preserved: PreservedAnalyses) {
        let keep_fresh = std::mem::take(&mut self.fresh_cfg_dom);
        if preserved != PreservedAnalyses::ALL {
            self.clean_passes = 0;
        }
        if !preserved.contains(PreservedAnalyses::CFG) && !keep_fresh {
            self.cfg = None;
        }
        if !preserved.contains(PreservedAnalyses::DOM_TREE) && !keep_fresh {
            self.dom = None;
        }
        if !preserved.contains(PreservedAnalyses::POST_DOM_TREE) {
            self.post_dom = None;
        }
        if !preserved.contains(PreservedAnalyses::LOOP_FOREST) {
            self.loops = None;
        }
        if !preserved.contains(PreservedAnalyses::SCEV) {
            self.scev = None;
        }
        if !preserved.contains(PreservedAnalyses::COLD_TIER) {
            self.cold_tiers = None;
        }
        if !preserved.contains(PreservedAnalyses::EFFECTS) {
            self.module_effects = None;
            self.cold_or_noreturn = None;
            self.func_sigs = None;
            self.readonly_funcs = None;
            self.heap_opt_summary = None;
        }
    }

    /// Returns cached interprocedural module effects when provided by [`OptPipeline::run_module`].
    #[inline]
    pub fn module_effects(&self) -> Option<&FxHashMap<FuncId, FnEffectSummary>> {
        self.module_effects.as_deref()
    }

    /// Returns a shared `Arc` handle to cached interprocedural module effects without cloning the map.
    #[inline]
    pub fn module_effects_arc(&self) -> Option<Arc<FxHashMap<FuncId, FnEffectSummary>>> {
        self.module_effects.as_ref().map(Arc::clone)
    }

    #[inline]
    pub(crate) fn set_module_effects(
        &mut self,
        effects: Option<Arc<FxHashMap<FuncId, FnEffectSummary>>>,
    ) {
        self.module_effects = effects;
    }

    #[inline]
    pub(crate) fn set_cold_or_noreturn(&mut self, cold: Option<Arc<FxHashSet<FuncId>>>) {
        self.cold_or_noreturn = cold;
    }

    #[inline]
    pub fn func_sigs(&self) -> Option<&FxHashMap<FuncId, Signature>> {
        self.func_sigs.as_deref()
    }

    #[inline]
    pub(crate) fn set_func_sigs(&mut self, sigs: Option<Arc<FxHashMap<FuncId, Signature>>>) {
        self.func_sigs = sigs;
    }

    #[inline]
    pub fn readonly_funcs(&self) -> Option<&FxHashSet<FuncId>> {
        self.readonly_funcs.as_deref()
    }

    #[inline]
    pub(crate) fn set_readonly_funcs(&mut self, ro: Option<Arc<FxHashSet<FuncId>>>) {
        self.readonly_funcs = ro;
    }

    #[inline]
    pub fn heap_opt_summary_arc(&self) -> Option<Arc<HeapOptSummary>> {
        self.heap_opt_summary.as_ref().map(Arc::clone)
    }

    #[inline]
    pub(crate) fn set_heap_opt_summary(&mut self, summary: Option<Arc<HeapOptSummary>>) {
        self.heap_opt_summary = summary;
    }

    #[inline]
    pub fn clear_module_effects(&mut self) {
        self.module_effects = None;
        self.cold_or_noreturn = None;
        self.func_sigs = None;
        self.readonly_funcs = None;
        self.heap_opt_summary = None;
    }

    #[inline]
    fn is_pass_clean(
        &self,
        pass_name: &str,
        func: &Function,
        module: &Module,
        gens: SummaryGens,
    ) -> bool {
        if self.clean_passes == 0 {
            return false;
        }
        let bit = clean_pass_bit(pass_name, func, module);
        if bit == 0 || (self.clean_passes & bit) == 0 {
            return false;
        }
        if (bit & CLEAN_EFFECTS_MASK) != 0 && self.clean_effects_gen != gens.effects_gen {
            return false;
        }
        if (bit & CLEAN_FUNC_SIGS_MASK) != 0 && self.clean_func_sigs_gen != gens.func_sigs_gen {
            return false;
        }
        true
    }

    #[inline]
    fn mark_pass_clean(
        &mut self,
        pass_name: &str,
        func: &Function,
        module: &Module,
        gens: SummaryGens,
    ) {
        let bit = clean_pass_bit(pass_name, func, module);
        if bit == 0 {
            return;
        }
        if self.clean_effects_gen != gens.effects_gen {
            self.clean_passes &= !CLEAN_EFFECTS_MASK;
            self.clean_effects_gen = gens.effects_gen;
        }
        if self.clean_func_sigs_gen != gens.func_sigs_gen {
            self.clean_passes &= !CLEAN_FUNC_SIGS_MASK;
            self.clean_func_sigs_gen = gens.func_sigs_gen;
        }
        self.clean_passes |= bit;
    }

    #[inline]
    pub(crate) fn note_fixpoint_reached(&mut self) {
        self.fixpoint_reached = true;
    }

    #[inline]
    fn take_fixpoint_reached(&mut self) -> bool {
        std::mem::take(&mut self.fixpoint_reached)
    }

    #[inline]
    fn clear_clean_passes(&mut self) {
        self.clean_passes = 0;
    }

    pub fn cfg(&mut self, func: &Function) -> &CfgInfo {
        self.cfg.get_or_insert_with(|| CfgInfo::compute(func))
    }

    /// Returns `(&CfgInfo, &DomTree)` via split borrows with zero cloning.
    pub fn cfg_and_dom(&mut self, func: &Function) -> (&CfgInfo, &DomTree) {
        let cfg = self.cfg.get_or_insert_with(|| CfgInfo::compute(func));
        let dom = self.dom.get_or_insert_with(|| DomTree::compute(func, cfg));
        (&*cfg, &*dom)
    }

    /// Returns `(&CfgInfo, &DomTree, &LoopForest)` via split borrows with zero cloning.
    pub fn cfg_dom_loops(&mut self, func: &Function) -> (&CfgInfo, &DomTree, &LoopForest) {
        let cfg = self.cfg.get_or_insert_with(|| CfgInfo::compute(func));
        let dom = self.dom.get_or_insert_with(|| DomTree::compute(func, cfg));
        let loops = self
            .loops
            .get_or_insert_with(|| LoopForest::compute(func, cfg, dom));
        (&*cfg, &*dom, &*loops)
    }

    /// Returns `(&CfgInfo, &DomTree, Option<&FxHashMap<FuncId, FnEffectSummary>>)` via
    /// split borrows with zero cloning.
    pub fn cfg_dom_effects(
        &mut self,
        func: &Function,
    ) -> (&CfgInfo, &DomTree, Option<&FxHashMap<FuncId, FnEffectSummary>>) {
        let cfg = self.cfg.get_or_insert_with(|| CfgInfo::compute(func));
        let dom = self.dom.get_or_insert_with(|| DomTree::compute(func, cfg));
        (&*cfg, &*dom, self.module_effects.as_deref())
    }

    pub fn dom_tree(&mut self, func: &Function) -> &DomTree {
        if self.dom.is_none() {
            let cfg = self.cfg.get_or_insert_with(|| CfgInfo::compute(func));
            self.dom = Some(DomTree::compute(func, cfg));
        }
        self.dom.as_ref().unwrap()
    }

    pub fn post_dom_tree(&mut self, func: &Function) -> &PostDomTree {
        if self.post_dom.is_none() {
            let cfg = self.cfg.get_or_insert_with(|| CfgInfo::compute(func));
            self.post_dom = Some(PostDomTree::compute(func, cfg));
        }
        self.post_dom.as_ref().unwrap()
    }

    pub fn loop_forest(&mut self, func: &Function) -> &LoopForest {
        if self.loops.is_none() {
            let cfg = self.cfg.get_or_insert_with(|| CfgInfo::compute(func));
            let dom = self.dom.get_or_insert_with(|| DomTree::compute(func, cfg));
            self.loops = Some(LoopForest::compute(func, cfg, dom));
        }
        self.loops.as_ref().unwrap()
    }

    pub fn scev(&mut self, func: &Function) -> &ScevAnalysis {
        if self.scev.is_none() {
            let cfg = self.cfg.get_or_insert_with(|| CfgInfo::compute(func));
            let dom = self.dom.get_or_insert_with(|| DomTree::compute(func, cfg));
            let loops = self
                .loops
                .get_or_insert_with(|| LoopForest::compute(func, cfg, dom));
            self.scev = Some(ScevAnalysis::compute(func, dom, loops));
        }
        self.scev.as_ref().unwrap()
    }

    /// Returns `(&CfgInfo, &DomTree, &LoopForest, &ColdTierMap)` via split borrows with zero cloning.
    pub(crate) fn cfg_dom_loops_cold_tiers(
        &mut self,
        func: &Function,
        module: Option<&Module>,
    ) -> (&CfgInfo, &DomTree, &LoopForest, &ColdTierMap) {
        let cfg = self.cfg.get_or_insert_with(|| CfgInfo::compute(func));
        let dom = self.dom.get_or_insert_with(|| DomTree::compute(func, cfg));
        let loops = self
            .loops
            .get_or_insert_with(|| LoopForest::compute(func, cfg, dom));
        let post_dom = self
            .post_dom
            .get_or_insert_with(|| PostDomTree::compute(func, cfg));
        let cold_tiers = self.cold_tiers.get_or_insert_with(|| {
            ColdTierMap::compute_with_cold_set(
                func,
                module,
                self.cold_or_noreturn.as_deref(),
                cfg,
                post_dom,
                loops,
            )
        });
        (&*cfg, &*dom, &*loops, &*cold_tiers)
    }

    #[inline]
    pub(crate) fn has_cfg(&self) -> bool {
        self.cfg.is_some()
    }

    #[inline]
    pub(crate) fn take_cfg_and_dom(&mut self) -> (Option<CfgInfo>, Option<DomTree>) {
        (self.cfg.take(), self.dom.take())
    }

    #[inline]
    pub(crate) fn restore_cfg_and_dom(&mut self, cfg: Option<CfgInfo>, dom: Option<DomTree>) {
        if cfg.is_some() {
            self.cfg = cfg;
        }
        if dom.is_some() {
            self.dom = dom;
        }
    }

    /// Stores freshly computed post-mutation `CfgInfo`/`DomTree` that remain valid after
    /// the pass's final edit so the next pass can reuse them even when `PreservedAnalyses::NONE`
    /// is returned.
    #[inline]
    pub(crate) fn restore_fresh_cfg_and_dom(&mut self, cfg: Option<CfgInfo>, dom: Option<DomTree>) {
        self.cfg = cfg;
        self.dom = dom;
        self.fresh_cfg_dom = self.cfg.is_some() || self.dom.is_some();
    }

    pub fn cold_tiers(&mut self, func: &Function, module: Option<&Module>) -> &ColdTierMap {
        if self.cold_tiers.is_none() {
            let cfg = self.cfg.get_or_insert_with(|| CfgInfo::compute(func));
            let dom = self.dom.get_or_insert_with(|| DomTree::compute(func, cfg));
            let post_dom = self
                .post_dom
                .get_or_insert_with(|| PostDomTree::compute(func, cfg));
            let loops = self
                .loops
                .get_or_insert_with(|| LoopForest::compute(func, cfg, dom));
            self.cold_tiers = Some(ColdTierMap::compute_with_cold_set(
                func,
                module,
                self.cold_or_noreturn.as_deref(),
                cfg,
                post_dom,
                loops,
            ));
        }
        self.cold_tiers.as_ref().unwrap()
    }
}

/// Module-wide + per-function analysis cache managed by [`OptPipeline`].
#[derive(Default)]
pub struct AnalysisCache {
    funcs: FxHashMap<FuncId, FunctionAnalysisCache>,
    call_graph: Option<Arc<CallGraph>>,
    effects: Option<Arc<FxHashMap<FuncId, FnEffectSummary>>>,
    cold_or_noreturn: Option<Arc<FxHashSet<FuncId>>>,
    func_sigs: Option<Arc<FxHashMap<FuncId, Signature>>>,
    readonly_funcs: Option<Arc<FxHashSet<FuncId>>>,
    heap_opt_summary: Option<Arc<HeapOptSummary>>,
    extern_nounwind: Option<Arc<FxHashSet<String>>>,
    effects_gen: u64,
    func_sigs_gen: u64,
}

impl AnalysisCache {
    pub fn new() -> Self {
        Self {
            effects_gen: 1,
            func_sigs_gen: 1,
            ..Self::default()
        }
    }

    #[inline]
    fn summary_gens(&self) -> SummaryGens {
        SummaryGens {
            effects_gen: self.effects_gen,
            func_sigs_gen: self.func_sigs_gen,
        }
    }

    /// Sets the cross-partition guaranteed-`nounwind` extern symbol set used when
    /// computing module effects. Invalidates cached effects if the set changes.
    pub fn set_extern_nounwind(&mut self, extern_nounwind: Option<Arc<FxHashSet<String>>>) {
        let same = match (&self.extern_nounwind, &extern_nounwind) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
            _ => false,
        };
        if !same {
            self.extern_nounwind = extern_nounwind;
            self.effects = None;
            self.effects_gen = self.effects_gen.wrapping_add(1);
            for fc in self.funcs.values_mut() {
                fc.clear_module_effects();
            }
        }
    }

    pub fn invalidate_function(&mut self, fid: FuncId, preserved: PreservedAnalyses) {
        if let Some(fc) = self.funcs.get_mut(&fid) {
            fc.invalidate(preserved);
        }
        if !preserved.contains(PreservedAnalyses::CALL_GRAPH) {
            self.call_graph = None;
            self.heap_opt_summary = None;
            self.cold_or_noreturn = None;
        }
        if !preserved.contains(PreservedAnalyses::CFG) {
            self.cold_or_noreturn = None;
        }
        if preserved != PreservedAnalyses::ALL {
            self.readonly_funcs = None;
        }
        if !preserved.contains(PreservedAnalyses::EFFECTS) {
            self.effects = None;
            self.effects_gen = self.effects_gen.wrapping_add(1);
            self.cold_or_noreturn = None;
            self.func_sigs = None;
            self.func_sigs_gen = self.func_sigs_gen.wrapping_add(1);
            self.readonly_funcs = None;
        }
    }

    pub fn invalidate_module(&mut self, preserved: PreservedAnalyses) {
        if preserved.contains(PreservedAnalyses::FUNC_CACHES_MANAGED) {
            if !preserved.contains(PreservedAnalyses::EFFECTS) {
                for fc in self.funcs.values_mut() {
                    fc.clear_module_effects();
                }
            }
        } else {
            for fc in self.funcs.values_mut() {
                fc.invalidate(preserved);
            }
        }
        if !preserved.contains(PreservedAnalyses::CALL_GRAPH) {
            self.call_graph = None;
            self.heap_opt_summary = None;
            self.cold_or_noreturn = None;
            self.func_sigs = None;
            self.func_sigs_gen = self.func_sigs_gen.wrapping_add(1);
            self.readonly_funcs = None;
        }
        if !preserved.contains(PreservedAnalyses::EFFECTS) {
            self.effects = None;
            self.effects_gen = self.effects_gen.wrapping_add(1);
            self.cold_or_noreturn = None;
            self.readonly_funcs = None;
        }
    }

    /// Copies a cached [`FnEffectSummary`] from `from` to a newly specialized clone `to`
    /// so `ConstSpecializePass` preserves `EFFECTS` without recomputing module effects.
    pub fn copy_effect_summary(&mut self, from: FuncId, to: FuncId) {
        if let Some(ref mut effects_arc) = self.effects
            && let Some(sum) = effects_arc.get(&from).cloned()
        {
            Arc::make_mut(effects_arc).insert(to, sum);
            self.effects_gen = self.effects_gen.wrapping_add(1);
        }
    }

    /// Updates cached `readnone` bits conservatively when a pass introduces immutable
    /// `.rodata` loads (which remain `readonly`) in `modified_fids`, preserving `EFFECTS`.
    pub fn mark_rodata_read_non_readnone(&mut self, modified_fids: &[FuncId]) {
        if modified_fids.is_empty() {
            return;
        }
        let Some(ref mut effects_arc) = self.effects else {
            return;
        };
        self.effects_gen = self.effects_gen.wrapping_add(1);
        let map = Arc::make_mut(effects_arc);
        if let Some(ref cg) = self.call_graph {
            let mut rev: FxHashMap<FuncId, Vec<FuncId>> = FxHashMap::default();
            for (&caller, sites) in &cg.edges {
                for site in sites {
                    rev.entry(site.callee).or_default().push(caller);
                }
            }
            let mut stack: Vec<FuncId> = modified_fids.to_vec();
            while let Some(fid) = stack.pop() {
                if let Some(sum) = map.get_mut(&fid)
                    && sum.readnone
                {
                    sum.readnone = false;
                    if let Some(callers) = rev.get(&fid) {
                        stack.extend_from_slice(callers);
                    }
                }
            }
        } else {
            for sum in map.values_mut() {
                sum.readnone = false;
            }
        }
    }

    pub fn func_cache(&mut self, fid: FuncId) -> &mut FunctionAnalysisCache {
        self.funcs.entry(fid).or_default()
    }

    pub fn call_graph(&mut self, module: &Module) -> &CallGraph {
        self.call_graph
            .get_or_insert_with(|| Arc::new(CallGraph::compute(module)))
    }

    pub(crate) fn call_graph_arc(&mut self, module: &Module) -> Arc<CallGraph> {
        Arc::clone(
            self.call_graph
                .get_or_insert_with(|| Arc::new(CallGraph::compute(module))),
        )
    }

    pub fn effects(&mut self, module: &Module) -> &FxHashMap<FuncId, FnEffectSummary> {
        if self.effects.is_none() {
            let cg = self
                .call_graph
                .get_or_insert_with(|| Arc::new(CallGraph::compute(module)));
            self.effects = Some(Arc::new(
                crate::analysis::alias::compute_module_effects_with_extern_nounwind(
                    module,
                    cg,
                    self.extern_nounwind.as_deref(),
                ),
            ));
        }
        self.effects.as_deref().unwrap()
    }

    pub(crate) fn effects_arc(&mut self, module: &Module) -> Arc<FxHashMap<FuncId, FnEffectSummary>> {
        if self.effects.is_none() {
            let cg = self
                .call_graph
                .get_or_insert_with(|| Arc::new(CallGraph::compute(module)));
            self.effects = Some(Arc::new(
                crate::analysis::alias::compute_module_effects_with_extern_nounwind(
                    module,
                    cg,
                    self.extern_nounwind.as_deref(),
                ),
            ));
        }
        Arc::clone(self.effects.as_ref().unwrap())
    }

    pub(crate) fn effects_if_cached(&self) -> Option<&FxHashMap<FuncId, FnEffectSummary>> {
        self.effects.as_deref()
    }

    pub(crate) fn cold_or_noreturn_arc(&mut self, module: &Module) -> Arc<FxHashSet<FuncId>> {
        Arc::clone(self.cold_or_noreturn.get_or_insert_with(|| {
            Arc::new(crate::analysis::callgraph::compute_cold_or_noreturn_funcs(
                module,
            ))
        }))
    }

    pub(crate) fn func_sigs_arc(&mut self, module: &Module) -> Arc<FxHashMap<FuncId, Signature>> {
        Arc::clone(
            self.func_sigs
                .get_or_insert_with(|| Arc::new(compute_defined_func_sigs(module))),
        )
    }

    pub(crate) fn readonly_funcs_arc(&mut self, module: &Module) -> Arc<FxHashSet<FuncId>> {
        Arc::clone(
            self.readonly_funcs
                .get_or_insert_with(|| Arc::new(crate::passes::licm::compute_readonly_funcs(module))),
        )
    }

    pub(crate) fn heap_opt_summary_arc(&mut self, module: &Module) -> Arc<HeapOptSummary> {
        Arc::clone(
            self.heap_opt_summary
                .get_or_insert_with(|| Arc::new(HeapOptSummary::compute(module))),
        )
    }
}

/// Single-function optimization pass trait.
pub trait FunctionPass: Send + Sync {
    fn name(&self) -> &'static str;
    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String>;
}

/// Whole-module optimization pass trait.
pub trait ModulePass: Send + Sync {
    fn name(&self) -> &'static str;
    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        analyses: &mut AnalysisCache,
        wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String>;
}

/// Summary counters recorded for each [`OptPipeline::run_module`] invocation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PassStats {
    pub passes_executed: usize,
    pub verifications_run: usize,
}

enum PipelineStage {
    Module(Box<dyn ModulePass>),
    Function(Box<dyn FunctionPass>),
    /// Runs a module pass and then runs `cleanup` only on functions modified or
    /// created by `pass` (zero work when `pass` makes no changes).
    ModuleThenCleanup {
        pass: Box<dyn ModulePass>,
        cleanup: Vec<Box<dyn FunctionPass>>,
        only_if_prev_changed: bool,
    },
    /// Runs a function pass per function and immediately runs `cleanup` only on
    /// functions where `pass` returned `preserved != PreservedAnalyses::ALL`.
    FunctionThenCleanup {
        pass: Box<dyn FunctionPass>,
        cleanup: Vec<Box<dyn FunctionPass>>,
    },
}

/// Composable, verification-checked optimization pipeline (`06-wz-opt.md` §1).
pub struct OptPipeline {
    config: OptPipelineConfig,
    stages: Vec<PipelineStage>,
}

impl OptPipeline {
    /// Creates an empty pipeline configured with `config`.
    pub fn empty(config: OptPipelineConfig) -> Self {
        Self {
            config,
            stages: Vec::new(),
        }
    }

    /// Creates the canonical pipeline for `(level, target)` (`06-wz-opt.md` §1.3).
    pub fn for_level(level: OptLevel, target: TargetSpec) -> Self {
        use crate::passes::{
            CfgSimplifyPass, DseAdcePass, GvnPass, HotFastPathSplitPass, InlinePass,
            InstCombinePass, InvokeToCallPass, SroaMem2RegPass,
        };

        let mut pipe = Self::empty(OptPipelineConfig::for_level(level, target));
        match level {
            OptLevel::None => {}
            OptLevel::Less => {
                // Fast compile core (-O1, also used for host proc-macros)
                pipe.add_function_pass(CfgSimplifyPass);
                pipe.add_function_pass(SroaMem2RegPass);
                pipe.add_function_pass(InstCombinePass);
                pipe.add_function_pass(DseAdcePass);
            }
            OptLevel::Default | OptLevel::Aggressive | OptLevel::Size | OptLevel::MinSize => {
                // Early canonicalization
                pipe.add_function_pass(CfgSimplifyPass);
                pipe.add_function_pass(SroaMem2RegPass);
                pipe.add_function_pass(InstCombinePass);
                pipe.add_function_pass(GvnPass);
                pipe.add_function_pass(DseAdcePass);
                if level == OptLevel::Aggressive {
                    pipe.add_module_then_cleanup(
                        HotFastPathSplitPass,
                        vec![Box::new(CfgSimplifyPass), Box::new(DseAdcePass)],
                    );
                }
                // Interprocedural bottom-up SCC inliner (Round 1); only functions modified
                // by inlining need immediate re-SROA / re-InstCombine before TailRec/SCCP.
                pipe.add_module_then_cleanup(
                    InlinePass,
                    vec![Box::new(SroaMem2RegPass), Box::new(InstCombinePass)],
                );
                pipe.add_module_pass(InvokeToCallPass);
                Self::add_post_lto_stages(&mut pipe, level, target);
            }
        }
        pipe
    }

    /// Post-LTO optimization pipeline for modules that already passed through
    /// [`Self::for_pre_lto`]. Skips duplicate early canonicalization and the redundant
    /// round-1 inline pass while retaining `TailRec`, `ConstSpecialize`, cross-CGU
    /// round-2 `Inline`, `HeapOpt`, the full main optimization loop, and late passes.
    pub fn for_post_lto(level: OptLevel, target: TargetSpec) -> Self {
        match level {
            OptLevel::None | OptLevel::Less => Self::for_level(level, target),
            OptLevel::Default | OptLevel::Aggressive | OptLevel::Size | OptLevel::MinSize => {
                let mut pipe = Self::empty(OptPipelineConfig::for_level(level, target));
                Self::add_post_lto_early_stages(&mut pipe, level);
                Self::add_post_lto_late_stages(&mut pipe, level, target);
                pipe
            }
        }
    }

    /// Early half of [`Self::for_post_lto`]: everything through `ConstSpecialize` and the
    /// final `InlinePass` round. Callers with cross-CGU metadata (e.g. LTO partitions) can
    /// demote `AvailableExternally` imports and GC dead internalized functions between
    /// [`Self::for_post_lto_early`] and [`Self::for_post_lto_late`], avoiding 17 late passes
    /// on discarded functions.
    pub fn for_post_lto_early(level: OptLevel, target: TargetSpec) -> Self {
        match level {
            OptLevel::None | OptLevel::Less => Self::for_level(level, target),
            OptLevel::Default | OptLevel::Aggressive | OptLevel::Size | OptLevel::MinSize => {
                let mut pipe = Self::empty(OptPipelineConfig::for_level(level, target));
                Self::add_post_lto_early_stages(&mut pipe, level);
                pipe
            }
        }
    }

    /// Late half of [`Self::for_post_lto`]: `HeapOpt`, main loop/scalar/vector passes,
    /// `SwitchLut`, `BisimulationIcf`, `StackColoring`, and `SinkColdDefs`.
    pub fn for_post_lto_late(level: OptLevel, target: TargetSpec) -> Self {
        match level {
            OptLevel::None | OptLevel::Less => Self::empty(OptPipelineConfig::for_level(level, target)),
            OptLevel::Default | OptLevel::Aggressive | OptLevel::Size | OptLevel::MinSize => {
                let mut pipe = Self::empty(OptPipelineConfig::for_level(level, target));
                Self::add_post_lto_late_stages(&mut pipe, level, target);
                pipe
            }
        }
    }

    fn add_post_lto_early_stages(pipe: &mut Self, level: OptLevel) {
        use crate::passes::{
            CfgSimplifyPass, ConstSpecializePass, DseAdcePass, FillMemsetPass, GvnPass,
            HotFastPathSplitPass, InlinePass, InstCombinePass, InvokeToCallPass, OnceLockCsePass,
            SccpPass, SroaMem2RegPass, TailRecPass,
        };

        // `for_pre_lto` already ran early canonicalization (`CfgSimplify`, `Sroa`,
        // `InstCombine`, `DseAdce`) and intra-CGU inlining. Dirty-gate post-GVN,
        // post-import-inline, and post-SCCP cleanups so untouched functions skip
        // redundant full-module canonicalization sweeps while touched functions
        // receive the exact same cleanup cascade.
        pipe.add_function_then_cleanup(
            GvnPass,
            vec![
                Box::new(InstCombinePass),
                Box::new(CfgSimplifyPass),
                Box::new(DseAdcePass),
            ],
        );
        if level == OptLevel::Aggressive {
            pipe.add_module_then_cleanup(
                HotFastPathSplitPass,
                vec![Box::new(CfgSimplifyPass), Box::new(DseAdcePass)],
            );
        }
        pipe.add_module_then_cleanup(
            InlinePass,
            vec![
                Box::new(SroaMem2RegPass),
                Box::new(InstCombinePass),
                Box::new(GvnPass),
                Box::new(SccpPass),
                Box::new(CfgSimplifyPass),
                Box::new(DseAdcePass),
            ],
        );
        pipe.add_module_pass(InvokeToCallPass);
        pipe.add_function_pass(TailRecPass);
        pipe.add_function_then_cleanup(
            SccpPass,
            vec![
                Box::new(CfgSimplifyPass),
                Box::new(DseAdcePass),
                Box::new(SroaMem2RegPass),
                Box::new(InstCombinePass),
                Box::new(CfgSimplifyPass),
            ],
        );
        if matches!(level, OptLevel::Default | OptLevel::Aggressive) {
            pipe.add_module_then_cleanup(
                OnceLockCsePass,
                vec![Box::new(CfgSimplifyPass), Box::new(DseAdcePass)],
            );
        }
        if level == OptLevel::Aggressive {
            pipe.add_module_then_cleanup(
                ConstSpecializePass,
                vec![
                    Box::new(SccpPass),
                    Box::new(CfgSimplifyPass),
                    Box::new(SroaMem2RegPass),
                    Box::new(GvnPass),
                    Box::new(InstCombinePass),
                    Box::new(FillMemsetPass),
                    Box::new(CfgSimplifyPass),
                    Box::new(DseAdcePass),
                ],
            );
            pipe.add_module_then_cleanup(
                InlinePass,
                vec![
                    Box::new(SroaMem2RegPass),
                    Box::new(InstCombinePass),
                    Box::new(SccpPass),
                    Box::new(CfgSimplifyPass),
                    Box::new(DseAdcePass),
                    Box::new(SroaMem2RegPass),
                ],
            );
            pipe.add_module_pass(InvokeToCallPass);
            pipe.add_module_then_cleanup(
                HotFastPathSplitPass,
                vec![Box::new(CfgSimplifyPass), Box::new(DseAdcePass)],
            );
            pipe.add_module_if_prev_changed_then_cleanup(
                InlinePass,
                vec![
                    Box::new(SroaMem2RegPass),
                    Box::new(InstCombinePass),
                    Box::new(SccpPass),
                    Box::new(CfgSimplifyPass),
                    Box::new(DseAdcePass),
                    Box::new(SroaMem2RegPass),
                ],
            );
            pipe.add_module_pass(InvokeToCallPass);
        }
    }

    fn add_post_lto_stages(pipe: &mut Self, level: OptLevel, target: TargetSpec) {
        use crate::passes::{
            CfgSimplifyPass, ConstSpecializePass, DseAdcePass, FillMemsetPass, GvnPass, InlinePass,
            InstCombinePass, InvokeToCallPass, SccpPass, SroaMem2RegPass, TailRecPass,
        };

        pipe.add_function_pass(TailRecPass);
        pipe.add_function_pass(SccpPass);
        pipe.add_function_then_cleanup(
            CfgSimplifyPass,
            vec![
                Box::new(DseAdcePass),
                Box::new(SroaMem2RegPass),
                Box::new(InstCombinePass),
                Box::new(CfgSimplifyPass),
            ],
        );
        pipe.add_function_pass(DseAdcePass);
        if level == OptLevel::Aggressive {
            pipe.add_module_then_cleanup(
                ConstSpecializePass,
                vec![
                    Box::new(SccpPass),
                    Box::new(CfgSimplifyPass),
                    Box::new(SroaMem2RegPass),
                    Box::new(GvnPass),
                    Box::new(InstCombinePass),
                    Box::new(FillMemsetPass),
                    Box::new(CfgSimplifyPass),
                    Box::new(DseAdcePass),
                ],
            );
            pipe.add_module_then_cleanup(
                InlinePass,
                vec![
                    Box::new(SroaMem2RegPass),
                    Box::new(InstCombinePass),
                    Box::new(SccpPass),
                    Box::new(CfgSimplifyPass),
                    Box::new(DseAdcePass),
                    Box::new(SroaMem2RegPass),
                ],
            );
            pipe.add_module_pass(InvokeToCallPass);
        } else if level == OptLevel::Default {
            pipe.add_module_then_cleanup(
                InlinePass,
                vec![
                    Box::new(SroaMem2RegPass),
                    Box::new(InstCombinePass),
                    Box::new(SccpPass),
                    Box::new(CfgSimplifyPass),
                    Box::new(DseAdcePass),
                    Box::new(SroaMem2RegPass),
                ],
            );
            pipe.add_module_pass(InvokeToCallPass);
        }
        Self::add_post_lto_late_stages(pipe, level, target);
    }

    fn add_post_lto_late_stages(pipe: &mut Self, level: OptLevel, target: TargetSpec) {
        use crate::passes::{
            BisimulationIcfPass, ByteReductionsPass, CarriedValuesPass, CfgSimplifyPass,
            ColdSlotPromotePass, DseAdcePass, FillMemsetPass, FuseProducerConsumerPass, GvnPass,
            HeapOptPass, InstCombinePass, InvokeToCallPass, LicmPass, LoopRotatePass,
            MergeColdPanicsPass, MultiversionX86Pass, NarrowCopiesPass, NarrowLoopArrayPass,
            OnceLockCsePass, PrefixScanPass, ReassocPass, ScanUnrollPass, SccpPass,
            SimdLoopVecPass, SinkColdDefsPass, SroaMem2RegPass, StackColoringPass,
            SwitchBitTestPass, SwitchLutPass, TailRecPass, TinyConstLoopUnrollPass,
        };

        if level == OptLevel::Aggressive {
            pipe.add_function_then_cleanup(
                HeapOptPass,
                vec![
                    Box::new(SroaMem2RegPass),
                    Box::new(InstCombinePass),
                    Box::new(SccpPass),
                    Box::new(CfgSimplifyPass),
                    Box::new(DseAdcePass),
                    Box::new(SroaMem2RegPass),
                ],
            );
            pipe.add_function_pass(TailRecPass);
        }
        if matches!(level, OptLevel::Default | OptLevel::Aggressive) {
            pipe.add_module_then_cleanup(
                OnceLockCsePass,
                vec![Box::new(CfgSimplifyPass), Box::new(DseAdcePass)],
            );
        }
        // Main function optimization loop + Tier C specs (loop passes check allow_loop_expansion)
        pipe.add_function_pass(ReassocPass);
        pipe.add_function_pass(GvnPass);
        if matches!(level, OptLevel::Aggressive) {
            pipe.add_function_then_cleanup(
                LicmPass,
                vec![
                    Box::new(InstCombinePass),
                    Box::new(SroaMem2RegPass),
                    Box::new(GvnPass),
                ],
            );
        } else {
            pipe.add_function_pass(LicmPass);
            pipe.add_function_then_cleanup(InstCombinePass, vec![Box::new(SroaMem2RegPass)]);
        }
        pipe.add_function_pass(NarrowCopiesPass);
        pipe.add_function_pass(CarriedValuesPass);
        if target.arch == Arch::X86_64 {
            if matches!(level, OptLevel::Aggressive) {
                pipe.add_module_then_cleanup(MultiversionX86Pass, vec![Box::new(GvnPass)]);
            } else {
                pipe.add_module_pass(MultiversionX86Pass);
            }
        }
        if matches!(level, OptLevel::Aggressive) {
            pipe.add_function_then_cleanup(PrefixScanPass, vec![Box::new(GvnPass)]);
            pipe.add_function_then_cleanup(FillMemsetPass, vec![Box::new(GvnPass)]);
            pipe.add_function_then_cleanup(
                InstCombinePass,
                vec![Box::new(SroaMem2RegPass), Box::new(GvnPass)],
            );
        } else {
            pipe.add_function_pass(PrefixScanPass);
            pipe.add_function_pass(FillMemsetPass);
        }
        pipe.add_function_pass(ByteReductionsPass);
        if matches!(level, OptLevel::Default | OptLevel::Aggressive) {
            pipe.add_function_then_cleanup(
                TinyConstLoopUnrollPass,
                vec![
                    Box::new(CfgSimplifyPass),
                    Box::new(SroaMem2RegPass),
                    Box::new(InstCombinePass),
                    Box::new(LicmPass),
                    Box::new(GvnPass),
                    Box::new(CfgSimplifyPass),
                    Box::new(DseAdcePass),
                ],
            );
            if level == OptLevel::Aggressive {
                pipe.add_module_then_cleanup(
                    FuseProducerConsumerPass,
                    vec![
                        Box::new(CfgSimplifyPass),
                        Box::new(SroaMem2RegPass),
                        Box::new(InstCombinePass),
                        Box::new(GvnPass),
                        Box::new(DseAdcePass),
                    ],
                );
            }
            pipe.add_function_then_cleanup(
                SimdLoopVecPass,
                vec![
                    Box::new(GvnPass),
                    Box::new(SccpPass),
                    Box::new(CfgSimplifyPass),
                    Box::new(DseAdcePass),
                ],
            );
        }
        pipe.add_function_pass(ScanUnrollPass);
        // Lower remaining unvectorized byte switches BEFORE LoopRotatePass and run
        // LICM/InstCombine/GVN on modified functions so generated bitmasks (e.g.
        // whitespace 0x800013) hoist out of loops even when LoopRotate does not fire.
        if matches!(level, OptLevel::Default | OptLevel::Aggressive) {
            pipe.add_function_then_cleanup(
                SwitchBitTestPass,
                vec![
                    Box::new(LicmPass),
                    Box::new(InstCombinePass),
                    Box::new(GvnPass),
                ],
            );
        } else {
            pipe.add_function_pass(SwitchBitTestPass);
        }
        // Rotate remaining unvectorized top-tested scalar loops AFTER SIMD vectorizers
        // (PrefixScan, FillMemset, ByteReductions, ScanUnroll) so top-tested SIMD shapes
        // stay intact while scalar loops still get bottom-tested backedges and LICM/GVN.
        if matches!(level, OptLevel::Default | OptLevel::Aggressive) {
            pipe.add_function_then_cleanup(
                LoopRotatePass,
                vec![
                    Box::new(CfgSimplifyPass),
                    Box::new(LicmPass),
                    Box::new(InstCombinePass),
                    Box::new(GvnPass),
                ],
            );
        }
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        if level == OptLevel::Aggressive {
            // Dirty-gate trailing O3 cleanup (including Sccp/CfgSimplify/DseAdce so unfolded
            // constant branches left by late InstCombine/GVN/SROA collapse immediately without
            // re-sweeping untouched functions).
            pipe.add_function_then_cleanup(
                InstCombinePass,
                vec![
                    Box::new(SroaMem2RegPass),
                    Box::new(GvnPass),
                    Box::new(SccpPass),
                    Box::new(CfgSimplifyPass),
                    Box::new(DseAdcePass),
                ],
            );
        }
        // Re-run TailRecPass after late inlining/CFG/DSE cleanup so newly exposed
        // `Call (+ LifetimeEnd*); Return` sites become sibling `TailCall`s.
        if matches!(level, OptLevel::Default | OptLevel::Aggressive) {
            pipe.add_function_pass(TailRecPass);
        }
        if level == OptLevel::Aggressive {
            pipe.add_function_then_cleanup(
                ColdSlotPromotePass,
                vec![
                    Box::new(SroaMem2RegPass),
                    Box::new(InstCombinePass),
                    Box::new(GvnPass),
                    Box::new(CfgSimplifyPass),
                    Box::new(DseAdcePass),
                ],
            );
            pipe.add_function_then_cleanup(
                NarrowLoopArrayPass,
                vec![
                    Box::new(InstCombinePass),
                    Box::new(GvnPass),
                    Box::new(CfgSimplifyPass),
                    Box::new(DseAdcePass),
                ],
            );
        }
        // Release size & pre-backend late passes (collapse any Invoke sites newly proven
        // nounwind by late opts before SwitchLut/BisimulationIcf merge drop_glue functions).
        pipe.add_module_pass(InvokeToCallPass);
        pipe.add_module_then_cleanup(
            SwitchLutPass,
            vec![Box::new(CfgSimplifyPass), Box::new(DseAdcePass)],
        );
        pipe.add_function_pass(MergeColdPanicsPass);
        pipe.add_module_pass(BisimulationIcfPass);
        pipe.add_function_pass(StackColoringPass);
        pipe.add_function_pass(SinkColdDefsPass);
        pipe.add_function_pass(MaterializeColdBlocksPass);
    }

    /// Pre-LTO canonicalization and intra-module inlining pipeline run strictly over
    /// live reachable modules (after `select_reachable_modules` for lazy `.rlib`s, or
    /// per-CGU for explicit `-Clto=thin`). Inlines small intra-module helpers before
    /// partitioning so cross-partition boundaries stay clean without wasting work on
    /// unreachable `.rlib` functions.
    pub fn for_pre_lto(level: OptLevel, target: TargetSpec) -> Self {
        use crate::passes::{
            CfgSimplifyPass, DseAdcePass, InlinePass, InstCombinePass, InvokeToCallPass,
            SroaMem2RegPass,
        };

        let mut pipe = Self::empty(OptPipelineConfig::for_level(level, target));
        if level == OptLevel::None {
            return pipe;
        }
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(DseAdcePass);
        if matches!(level, OptLevel::Default | OptLevel::Aggressive) {
            pipe.add_module_then_cleanup(
                InlinePass,
                vec![Box::new(SroaMem2RegPass), Box::new(InstCombinePass)],
            );
        }
        if !matches!(level, OptLevel::None | OptLevel::Less) {
            pipe.add_module_pass(InvokeToCallPass);
        }
        pipe
    }

    #[inline]
    pub fn config(&self) -> &OptPipelineConfig {
        &self.config
    }

    #[inline]
    pub fn config_mut(&mut self) -> &mut OptPipelineConfig {
        &mut self.config
    }

    /// Sets the intra-module worker thread count (`>= 1`) for independent function passes.
    #[inline]
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.config.threads = threads.max(1);
        self
    }

    pub fn add_module_pass<P: ModulePass + 'static>(&mut self, pass: P) {
        self.stages.push(PipelineStage::Module(Box::new(pass)));
    }

    pub fn add_function_pass<P: FunctionPass + 'static>(&mut self, pass: P) {
        self.stages.push(PipelineStage::Function(Box::new(pass)));
    }

    fn add_module_then_cleanup<P: ModulePass + 'static>(
        &mut self,
        pass: P,
        cleanup: Vec<Box<dyn FunctionPass>>,
    ) {
        self.stages.push(PipelineStage::ModuleThenCleanup {
            pass: Box::new(pass),
            cleanup,
            only_if_prev_changed: false,
        });
    }

    fn add_module_if_prev_changed_then_cleanup<P: ModulePass + 'static>(
        &mut self,
        pass: P,
        cleanup: Vec<Box<dyn FunctionPass>>,
    ) {
        self.stages.push(PipelineStage::ModuleThenCleanup {
            pass: Box::new(pass),
            cleanup,
            only_if_prev_changed: true,
        });
    }

    fn add_function_then_cleanup<P: FunctionPass + 'static>(
        &mut self,
        pass: P,
        cleanup: Vec<Box<dyn FunctionPass>>,
    ) {
        self.stages.push(PipelineStage::FunctionThenCleanup {
            pass: Box::new(pass),
            cleanup,
        });
    }

    /// Runs a single function pass on `func_id` inside `module` with optional `verify_each` checking.
    pub fn run_single_function_pass(
        pass: &dyn FunctionPass,
        module: &mut Module,
        func_id: FuncId,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, OptError> {
        let Some(func) = module.defined_func_mut(func_id) else {
            return Err(OptError::PassFailed {
                pass: pass.name().to_owned(),
                details: format!("unknown or extern function {func_id}"),
            });
        };
        analyses.fresh_cfg_dom = false;
        let preserved = pass
            .run(func, None, cfg, analyses)
            .map_err(|details| OptError::PassFailed {
                pass: pass.name().to_owned(),
                details,
            })?;
        analyses.invalidate(preserved);
        if cfg.verify_each {
            verify_function(module, func_id).map_err(|errs| OptError::VerifyFailed {
                pass: pass.name().to_owned(),
                details: format_verify_errors(&errs),
            })?;
        }
        Ok(preserved)
    }

    /// Executes all configured stages over `module`.
    pub fn run_module(
        &self,
        module: &mut Module,
        wfc6_cache: Option<&ContentCache>,
    ) -> Result<PassStats, OptError> {
        let mut stats = PassStats::default();
        if self.config.verify_each {
            verify_module(module).map_err(|errs| OptError::VerifyFailed {
                pass: "<pre-pipeline>".to_owned(),
                details: format_verify_errors(&errs),
            })?;
            stats.verifications_run += 1;
        }
        if self.config.level == OptLevel::None {
            return Ok(stats);
        }

        let opt_time = std::env::var_os("WHIZZLER_OPT_TIME").is_some_and(|v| v == "1");
        let mut timer = OptTimer::new(opt_time);

        let mut cache = AnalysisCache::new();
        cache.set_extern_nounwind(self.config.extern_nounwind.clone());
        // Reuse a single zero-allocation placeholder across all function-pass swaps so we never
        // clone `Signature` (`Vec`s) or pre-allocate parameter/value arenas per function per pass.
        // Every `FunctionPass` that inspects `module` only reads `extern_funcs`, `data_objects`,
        // or other functions' entries (and `ColdTierMap` reads `meta.cold`), so updating only
        // `placeholder.id` and `placeholder.meta` (all Copy fields, zero heap allocation) is exact.
        let mut placeholder = wz_ir::Function::new(
            FuncId::new(0),
            String::new(),
            wz_ir::Signature::new(Vec::new(), Vec::new(), CallingConv::Rust),
            wz_ir::FunctionMeta::new(module.target.features),
        );
        let mut stage_idx = 0usize;
        let mut last_module_changed = false;
        while stage_idx < self.stages.len() {
            match &self.stages[stage_idx] {
                PipelineStage::Module(pass) => {
                    let t0 = timer.start();
                    let preserved = pass
                        .run(module, &self.config, &mut cache, wfc6_cache)
                        .map_err(|details| OptError::PassFailed {
                            pass: pass.name().to_owned(),
                            details,
                        })?;
                    if let Some(t0) = t0 {
                        timer.record(pass.name(), t0.elapsed(), preserved == PreservedAnalyses::ALL);
                    }
                    last_module_changed = preserved != PreservedAnalyses::ALL;
                    cache.invalidate_module(preserved);
                    stats.passes_executed += 1;
                    if self.config.verify_each {
                        verify_module(module).map_err(|errs| OptError::VerifyFailed {
                            pass: pass.name().to_owned(),
                            details: format_verify_errors(&errs),
                        })?;
                        stats.verifications_run += 1;
                    }
                    stage_idx += 1;
                }
                PipelineStage::Function(pass) => {
                    if self.config.threads > 1 {
                        let fn_count = module.functions.len();
                        let total_insts: usize =
                            module.functions.iter().map(|f| f.insts.len()).sum();
                        if parallel_opt_eligible(self.config.threads, fn_count, total_insts) {
                            let stop_before_effects = cache.effects.is_none()
                                && !pass_needs_module_effects(pass.name());
                            let end = if self.config.verify_each {
                                stage_idx + 1
                            } else {
                                let mut e = stage_idx + 1;
                                while e < self.stages.len() {
                                    if let PipelineStage::Function(p) = &self.stages[e]
                                        && !(stop_before_effects
                                            && pass_needs_module_effects(p.name()))
                                    {
                                        e += 1;
                                    } else {
                                        break;
                                    }
                                }
                                e
                            };
                            let batch: Vec<&dyn FunctionPass> = self.stages[stage_idx..end]
                                .iter()
                                .map(|s| match s {
                                    PipelineStage::Function(p) => p.as_ref(),
                                    _ => unreachable!(),
                                })
                                .collect();
                            let all_indices: Vec<usize> = (0..fn_count).collect();
                            run_function_passes_parallel(
                                &batch,
                                &all_indices,
                                module,
                                &self.config,
                                &mut cache,
                                &mut timer,
                                &mut stats,
                                false,
                                false,
                            )?;
                            if self.config.verify_each {
                                verify_module(module).map_err(|errs| OptError::VerifyFailed {
                                    pass: pass.name().to_owned(),
                                    details: format_verify_errors(&errs),
                                })?;
                                stats.verifications_run += 1;
                            }
                            stage_idx = end;
                            continue;
                        }
                    }

                    let all_indices: Vec<usize> = (0..module.functions.len()).collect();
                    run_single_function_pass_seq(
                        pass.as_ref(),
                        &all_indices,
                        module,
                        &self.config,
                        &mut cache,
                        &mut placeholder,
                        &mut timer,
                        &mut stats,
                        false,
                    )?;
                    if self.config.verify_each {
                        verify_module(module).map_err(|errs| OptError::VerifyFailed {
                            pass: pass.name().to_owned(),
                            details: format_verify_errors(&errs),
                        })?;
                        stats.verifications_run += 1;
                    }
                    stage_idx += 1;
                }
                PipelineStage::ModuleThenCleanup {
                    pass,
                    cleanup,
                    only_if_prev_changed,
                } => {
                    if *only_if_prev_changed && !last_module_changed {
                        last_module_changed = false;
                        stage_idx += 1;
                        continue;
                    }
                    let before_sigs: Vec<(FuncId, usize, usize, usize, usize)> = module
                        .functions
                        .iter()
                        .map(|f| {
                            (
                                f.id,
                                f.insts.len(),
                                f.blocks.len(),
                                f.operand_pool.len(),
                                f.aux_calls.len(),
                            )
                        })
                        .collect();
                    let t0 = timer.start();
                    let preserved = pass
                        .run(module, &self.config, &mut cache, wfc6_cache)
                        .map_err(|details| OptError::PassFailed {
                            pass: pass.name().to_owned(),
                            details,
                        })?;
                    if let Some(t0) = t0 {
                        timer.record(pass.name(), t0.elapsed(), preserved == PreservedAnalyses::ALL);
                    }
                    last_module_changed = preserved != PreservedAnalyses::ALL;
                    cache.invalidate_module(preserved);
                    stats.passes_executed += 1;
                    if self.config.verify_each {
                        verify_module(module).map_err(|errs| OptError::VerifyFailed {
                            pass: pass.name().to_owned(),
                            details: format_verify_errors(&errs),
                        })?;
                        stats.verifications_run += 1;
                    }
                    if preserved != PreservedAnalyses::ALL && !cleanup.is_empty() {
                        let dirty_indices: Vec<usize> = module
                            .functions
                            .iter()
                            .enumerate()
                            .filter(|&(fi, f)| {
                                before_sigs.get(fi).copied()
                                    != Some((
                                        f.id,
                                        f.insts.len(),
                                        f.blocks.len(),
                                        f.operand_pool.len(),
                                        f.aux_calls.len(),
                                    ))
                            })
                            .map(|(fi, _)| fi)
                            .collect();
                        if !dirty_indices.is_empty() {
                            run_cleanup_passes(
                                cleanup,
                                &dirty_indices,
                                module,
                                &self.config,
                                &mut cache,
                                &mut placeholder,
                                &mut timer,
                                &mut stats,
                            )?;
                        }
                    }
                    stage_idx += 1;
                }
                PipelineStage::FunctionThenCleanup { pass, cleanup } => {
                    let fn_count = module.functions.len();
                    let all_indices: Vec<usize> = (0..fn_count).collect();
                    let total_insts: usize = module.functions.iter().map(|f| f.insts.len()).sum();
                    if parallel_opt_eligible(self.config.threads, fn_count, total_insts) {
                        // Only fuse `pass + cleanup` when `cleanup` does not rely on any
                        // module summary that `pass` can invalidate (`heap_opt_summary`,
                        // `cold_or_noreturn`, `readonly_funcs`); `effects` and `func_sigs`
                        // are invariant across `FunctionPass`es.
                        let summary_barrier_safe = (cache.effects.is_some()
                            || pass_needs_module_effects(pass.name())
                            || !cleanup.iter().any(|c| pass_needs_module_effects(c.name())))
                            && (cache.func_sigs.is_some()
                                || pass_needs_func_sigs(pass.name())
                                || !cleanup.iter().any(|c| pass_needs_func_sigs(c.name())))
                            && !cleanup.iter().any(|c| {
                                pass_needs_cold_or_noreturn(c.name())
                                    || pass_needs_readonly_funcs(c.name())
                                    || pass_needs_heap_opt_summary(c.name())
                            });
                        if !self.config.verify_each && !cleanup.is_empty() && summary_barrier_safe {
                            let mut fused: Vec<&dyn FunctionPass> =
                                Vec::with_capacity(1 + cleanup.len());
                            fused.push(pass.as_ref());
                            for c in cleanup {
                                fused.push(c.as_ref());
                            }
                            run_function_passes_parallel(
                                &fused,
                                &all_indices,
                                module,
                                &self.config,
                                &mut cache,
                                &mut timer,
                                &mut stats,
                                false,
                                true,
                            )?;
                            stage_idx += 1;
                            continue;
                        }
                    }
                    let dirty_indices =
                        if parallel_opt_eligible(self.config.threads, fn_count, total_insts) {
                            run_function_passes_parallel(
                                &[pass.as_ref()],
                                &all_indices,
                                module,
                                &self.config,
                                &mut cache,
                                &mut timer,
                                &mut stats,
                                true,
                                false,
                            )?
                        } else {
                            run_single_function_pass_seq(
                                pass.as_ref(),
                                &all_indices,
                                module,
                                &self.config,
                                &mut cache,
                                &mut placeholder,
                                &mut timer,
                                &mut stats,
                                true,
                            )?
                        };
                    if self.config.verify_each {
                        verify_module(module).map_err(|errs| OptError::VerifyFailed {
                            pass: pass.name().to_owned(),
                            details: format_verify_errors(&errs),
                        })?;
                        stats.verifications_run += 1;
                    }
                    if !dirty_indices.is_empty() && !cleanup.is_empty() {
                        run_cleanup_passes(
                            cleanup,
                            &dirty_indices,
                            module,
                            &self.config,
                            &mut cache,
                            &mut placeholder,
                            &mut timer,
                            &mut stats,
                        )?;
                    }
                    stage_idx += 1;
                }
            }
        }
        timer.print_summary();
        Ok(stats)
    }
}

#[inline]
fn pass_needs_module_effects(name: &str) -> bool {
    matches!(
        name,
        "gvn" | "licm" | "dse-adce" | "heap-opt" | "stack-coloring"
    )
}

#[inline]
fn pass_needs_cold_or_noreturn(name: &str) -> bool {
    matches!(
        name,
        "byte-reductions"
            | "prefix-scan"
            | "scan-unroll"
            | "loop-rotate"
            | "materialize-cold-blocks"
    )
}

/// Late pass that materializes `ColdTierMap` cold classifications onto `func.blocks[b].cold`
/// so native backend CFG layout (`wz-arm64` / `wz-x86`) sinks panic/error/unlikely blocks
/// out of hot fallthrough paths.
struct MaterializeColdBlocksPass;

impl FunctionPass for MaterializeColdBlocksPass {
    fn name(&self) -> &'static str {
        "materialize-cold-blocks"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !cfg.cold_tier_enabled
            || !cfg.level.is_optimized()
            || func.meta.cold
            || func.blocks.len() <= 1
        {
            return Ok(PreservedAnalyses::ALL);
        }
        if !has_cold_tier_trigger(func) {
            return Ok(PreservedAnalyses::ALL);
        }
        let tiers = analyses.cold_tiers(func, module).tiers.clone();
        let mut changed = false;
        for (bi, &tier) in tiers.iter().enumerate().skip(1) {
            if tier == Tier::Cold && !func.blocks[bi].cold {
                func.blocks[bi].cold = true;
                changed = true;
            }
        }
        if changed {
            Ok(PreservedAnalyses::CFG_ONLY
                .union(PreservedAnalyses::CALL_GRAPH)
                .union(PreservedAnalyses::EFFECTS)
                .union(PreservedAnalyses::COLD_TIER))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

/// Zero-allocation pre-scan matching `ColdTierMap::compute_with_cold_set`: returns `false`
/// only when no block can possibly be classified `Tier::Cold` (no cold/EH metadata, no
/// calls/traps/unreachable/EH ops, no branch weights, and every block reachable from `bb0`).
fn has_cold_tier_trigger(func: &Function) -> bool {
    let n = func.blocks.len();
    for bi in 0..n {
        let bb = BlockId::from_usize(bi);
        let blk = &func.blocks[bi];
        if blk.cold || func.branch_weight(bb).is_some() {
            return true;
        }
        let mut region = blk.region;
        for _ in 0..64 {
            if region.is_invalid() {
                break;
            }
            let Some(reg) = func.regions.get(region.index()) else {
                break;
            };
            if matches!(reg.kind, RegionKind::Cold | RegionKind::EhScope { .. }) {
                return true;
            }
            if reg.parent == region {
                break;
            }
            region = reg.parent;
        }
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op.is_eh_pad()
                || matches!(
                    inst.op,
                    Opcode::Resume
                        | Opcode::CatchRet
                        | Opcode::CleanupRet
                        | Opcode::Trap
                        | Opcode::Unreachable
                        | Opcode::Invoke
                        | Opcode::CatchSwitch
                        | Opcode::Call
                        | Opcode::TailCall
                )
            {
                return true;
            }
            if inst.op == Opcode::InlineAsm
                && func
                    .aux_asm
                    .get(inst.aux as usize)
                    .is_some_and(|a| a.options.noreturn)
            {
                return true;
            }
        }
    }
    if n > 64 {
        return true;
    }
    // Verify all blocks are reachable from `bb0` without allocating (otherwise `ColdTierMap`
    // marks unreachable blocks `Tier::Cold`).
    let mut seen: u64 = 1;
    let mut queue = [0usize; 64];
    let mut head = 0usize;
    let mut tail = 1usize;
    while head < tail {
        let bi = queue[head];
        head += 1;
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() {
            continue;
        }
        let term = &func.insts[last.index()];
        let ops = func.inst_raw_operands(term);
        let mut visit = |raw: u32| {
            let t = BlockId::new(raw);
            if t.is_valid() && t.index() < n {
                let bit = 1u64 << t.index();
                if (seen & bit) == 0 {
                    seen |= bit;
                    queue[tail] = t.index();
                    tail += 1;
                }
            }
        };
        match term.op {
            Opcode::Jump => {
                if let Some(&t) = ops.first() {
                    visit(t);
                }
            }
            Opcode::Branch => {
                if let Some(&t) = ops.get(1) {
                    visit(t);
                }
                if let Some(&e) = ops.get(2) {
                    visit(e);
                }
            }
            Opcode::Switch => {
                if let Some(&def) = ops.get(1) {
                    visit(def);
                }
                if let Some(sw) = func.aux_switches.get(term.aux as usize) {
                    for &(_, target) in &sw.cases {
                        visit(target.raw());
                    }
                }
            }
            _ => {}
        }
    }
    (seen.count_ones() as usize) != n
}

#[inline]
fn pass_needs_func_sigs(name: &str) -> bool {
    matches!(name, "tail_rec" | "sroa-mem2reg")
}

#[inline]
fn pass_needs_readonly_funcs(name: &str) -> bool {
    name == "licm"
}

#[inline]
fn pass_needs_heap_opt_summary(name: &str) -> bool {
    matches!(name, "heap-opt" | "cold-slot-promote")
}

fn compute_defined_func_sigs(module: &Module) -> FxHashMap<FuncId, Signature> {
    let mut out = FxHashMap::with_capacity_and_hasher(module.functions.len(), Default::default());
    for f in &module.functions {
        out.insert(f.id, f.sig.clone());
    }
    out
}

#[inline]
fn parallel_opt_eligible(threads: usize, active_funcs: usize, total_insts: usize) -> bool {
    threads > 1 && active_funcs >= 32 && total_insts >= 2048
}

struct OptTimer {
    enabled: bool,
    totals: Vec<(
        &'static str,
        std::time::Duration,
        usize,
        std::time::Duration,
        usize,
    )>,
    idx_by_name: FxHashMap<&'static str, usize>,
}

impl OptTimer {
    fn new(enabled: bool) -> Self {
        Self {
            enabled,
            totals: Vec::new(),
            idx_by_name: FxHashMap::default(),
        }
    }

    #[inline]
    fn start(&self) -> Option<std::time::Instant> {
        self.enabled.then(std::time::Instant::now)
    }

    fn record(&mut self, name: &'static str, dt: std::time::Duration, unchanged: bool) {
        if !self.enabled {
            return;
        }
        let unch_dt = if unchanged {
            dt
        } else {
            std::time::Duration::ZERO
        };
        let unch_runs = usize::from(unchanged);
        self.record_batch(name, dt, 1, unch_dt, unch_runs);
    }

    fn record_batch(
        &mut self,
        name: &'static str,
        total_dt: std::time::Duration,
        runs: usize,
        unch_dt: std::time::Duration,
        unch_runs: usize,
    ) {
        if !self.enabled || runs == 0 {
            return;
        }
        let idx = *self.idx_by_name.entry(name).or_insert_with(|| {
            let i = self.totals.len();
            self.totals.push((
                name,
                std::time::Duration::ZERO,
                0,
                std::time::Duration::ZERO,
                0,
            ));
            i
        });
        self.totals[idx].1 += total_dt;
        self.totals[idx].2 += runs;
        self.totals[idx].3 += unch_dt;
        self.totals[idx].4 += unch_runs;
    }

    fn print_summary(&mut self) {
        if !self.enabled || self.totals.is_empty() {
            return;
        }
        self.totals.sort_by_key(|a| Reverse(a.1));
        for (name, total, runs, unch, unch_runs) in &self.totals {
            eprintln!(
                "  {name:<22} {:8.3} ms {:6} runs  unchanged: {:8.3} ms {:6} runs",
                total.as_secs_f64() * 1000.0,
                runs,
                unch.as_secs_f64() * 1000.0,
                unch_runs
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_single_function_pass_seq(
    pass: &dyn FunctionPass,
    active_indices: &[usize],
    module: &mut Module,
    config: &OptPipelineConfig,
    cache: &mut AnalysisCache,
    placeholder: &mut Function,
    timer: &mut OptTimer,
    stats: &mut PassStats,
    track_dirty: bool,
) -> Result<Vec<usize>, OptError> {
    let effects_was_cached = cache.effects.is_some();
    let t_eff = timer.start();
    let shared_effects = if pass_needs_module_effects(pass.name()) {
        Some(cache.effects_arc(module))
    } else {
        None
    };
    if let Some(t_eff) = t_eff
        && shared_effects.is_some()
    {
        timer.record("analysis:effects", t_eff.elapsed(), effects_was_cached);
    }

    let shared_cold = if pass_needs_cold_or_noreturn(pass.name()) {
        Some(cache.cold_or_noreturn_arc(module))
    } else {
        None
    };
    let shared_sigs = if pass_needs_func_sigs(pass.name()) {
        Some(cache.func_sigs_arc(module))
    } else {
        None
    };
    let shared_ro = if pass_needs_readonly_funcs(pass.name()) {
        Some(cache.readonly_funcs_arc(module))
    } else {
        None
    };
    let shared_heap_opt = if pass_needs_heap_opt_summary(pass.name()) {
        Some(cache.heap_opt_summary_arc(module))
    } else {
        None
    };

    let summary_gens = cache.summary_gens();
    let pass_name = pass.name();
    let mut dirty_indices = Vec::new();
    for &fi in active_indices {
        let fid = module.functions[fi].id;
        if cache
            .funcs
            .get(&fid)
            .is_some_and(|fc| fc.is_pass_clean(pass_name, &module.functions[fi], module, summary_gens))
        {
            continue;
        }
        placeholder.id = fid;
        placeholder.meta = module.functions[fi].meta.clone();
        std::mem::swap(&mut module.functions[fi], placeholder);
        let fcache = cache.func_cache(fid);
        fcache.set_module_effects(shared_effects.clone());
        fcache.set_cold_or_noreturn(shared_cold.clone());
        fcache.set_func_sigs(shared_sigs.clone());
        fcache.set_readonly_funcs(shared_ro.clone());
        fcache.set_heap_opt_summary(shared_heap_opt.clone());
        fcache.fixpoint_reached = false;
        fcache.fresh_cfg_dom = false;
        let had_calls = !placeholder.aux_calls.is_empty();
        let t0 = timer.start();
        let res = pass.run(placeholder, Some(module), config, fcache);
        let dt = t0.map(|t| t.elapsed());
        let reached_fp = fcache.take_fixpoint_reached();
        let has_calls_after = !placeholder.aux_calls.is_empty();
        fcache.set_cold_or_noreturn(None);
        fcache.set_func_sigs(None);
        fcache.set_readonly_funcs(None);
        fcache.set_heap_opt_summary(None);
        std::mem::swap(&mut module.functions[fi], placeholder);
        let preserved = res.map_err(|details| OptError::PassFailed {
            pass: pass_name.to_owned(),
            details,
        })?;
        if let Some(dt) = dt {
            timer.record(pass_name, dt, preserved == PreservedAnalyses::ALL);
        }
        if track_dirty && preserved != PreservedAnalyses::ALL {
            dirty_indices.push(fi);
        }
        // Function-level optimization passes only simplify or delete work and
        // never increase a function's memory/unwind/capture effects, so the
        // module-wide conservative `FnEffectSummary` remains sound across them
        // (recomputed only when a ModulePass alters the call graph).
        // Likewise, if a function had zero calls before and after the pass,
        // the module-wide call graph cannot have changed.
        let mut eff_preserved = preserved.union(PreservedAnalyses::EFFECTS);
        if !had_calls && !has_calls_after {
            eff_preserved = eff_preserved.union(PreservedAnalyses::CALL_GRAPH);
        }
        cache.invalidate_function(fid, eff_preserved);
        if preserved == PreservedAnalyses::ALL {
            cache
                .func_cache(fid)
                .mark_pass_clean(pass_name, &module.functions[fi], module, summary_gens);
        } else {
            let fc = cache.func_cache(fid);
            fc.clear_clean_passes();
            if reached_fp {
                fc.mark_pass_clean(pass_name, &module.functions[fi], module, summary_gens);
            }
        }
        stats.passes_executed += 1;
    }
    Ok(dirty_indices)
}

#[allow(clippy::too_many_arguments)]
fn run_function_passes_parallel(
    passes: &[&dyn FunctionPass],
    active_indices: &[usize],
    module: &mut Module,
    config: &OptPipelineConfig,
    cache: &mut AnalysisCache,
    timer: &mut OptTimer,
    stats: &mut PassStats,
    track_dirty: bool,
    gate_rest_on_first: bool,
) -> Result<Vec<usize>, OptError> {
    debug_assert!(!passes.is_empty());
    debug_assert!(!track_dirty || passes.len() == 1);
    debug_assert!(!gate_rest_on_first || !track_dirty);

    // Precompute shared read-only module summaries while `module.functions` is still intact,
    // computing each summary lazily ONLY if at least one pass in `passes` requires it.
    let mut shared_effects: Option<Arc<FxHashMap<FuncId, FnEffectSummary>>> = None;
    let mut shared_cold: Option<Arc<FxHashSet<FuncId>>> = None;
    let mut shared_sigs: Option<Arc<FxHashMap<FuncId, Signature>>> = None;
    let mut shared_ro: Option<Arc<FxHashSet<FuncId>>> = None;
    let mut shared_heap_opt: Option<Arc<HeapOptSummary>> = None;

    for pass in passes {
        let name = pass.name();
        if pass_needs_module_effects(name) && shared_effects.is_none() {
            let effects_was_cached = cache.effects.is_some();
            let t_eff = timer.start();
            shared_effects = Some(cache.effects_arc(module));
            if let Some(t_eff) = t_eff {
                timer.record("analysis:effects", t_eff.elapsed(), effects_was_cached);
            }
        }
        if pass_needs_cold_or_noreturn(name) && shared_cold.is_none() {
            shared_cold = Some(cache.cold_or_noreturn_arc(module));
        }
        if pass_needs_func_sigs(name) && shared_sigs.is_none() {
            shared_sigs = Some(cache.func_sigs_arc(module));
        }
        if pass_needs_readonly_funcs(name) && shared_ro.is_none() {
            shared_ro = Some(cache.readonly_funcs_arc(module));
        }
        if pass_needs_heap_opt_summary(name) && shared_heap_opt.is_none() {
            shared_heap_opt = Some(cache.heap_opt_summary_arc(module));
        }
    }

    struct PassSummaries {
        effects: Option<Arc<FxHashMap<FuncId, FnEffectSummary>>>,
        cold: Option<Arc<FxHashSet<FuncId>>>,
        sigs: Option<Arc<FxHashMap<FuncId, Signature>>>,
        ro: Option<Arc<FxHashSet<FuncId>>>,
        heap_opt: Option<Arc<HeapOptSummary>>,
    }

    let pass_summaries: Vec<PassSummaries> = passes
        .iter()
        .map(|p| {
            let name = p.name();
            PassSummaries {
                effects: if pass_needs_module_effects(name) {
                    shared_effects.clone()
                } else {
                    None
                },
                cold: if pass_needs_cold_or_noreturn(name) {
                    shared_cold.clone()
                } else {
                    None
                },
                sigs: if pass_needs_func_sigs(name) {
                    shared_sigs.clone()
                } else {
                    None
                },
                ro: if pass_needs_readonly_funcs(name) {
                    shared_ro.clone()
                } else {
                    None
                },
                heap_opt: if pass_needs_heap_opt_summary(name) {
                    shared_heap_opt.clone()
                } else {
                    None
                },
            }
        })
        .collect();

    let summary_gens = cache.summary_gens();
    let workers = config.threads.min(active_indices.len() / 8).max(1);
    let opt_time = timer.enabled;

    // Move `module.functions` out so `&*module` remains immutably borrowable across workers
    // (exposing `target`, `extern_funcs`, `data_objects`, `func_index`).
    let all_funcs = std::mem::take(&mut module.functions);
    let mut slots: Vec<Option<Function>> = all_funcs.into_iter().map(Some).collect();

    let mut work_items: Vec<(usize, Function, FunctionAnalysisCache)> =
        Vec::with_capacity(active_indices.len());
    for &fi in active_indices {
        let func = slots[fi]
            .take()
            .expect("duplicate function index in parallel opt batch");
        let fcache = cache.funcs.remove(&func.id).unwrap_or_default();
        work_items.push((fi, func, fcache));
    }

    // LPT partitioning into `workers` balanced buckets (deterministic tie-break by `fi`).
    work_items.sort_by_key(|(fi, func, _)| (Reverse(func.insts.len()), *fi));
    let mut buckets: Vec<Vec<(usize, Function, FunctionAnalysisCache)>> =
        (0..workers).map(|_| Vec::new()).collect();
    let mut bucket_loads: Vec<usize> = vec![0; workers];
    for item in work_items {
        let best = (0..workers)
            .min_by_key(|&b| (bucket_loads[b], b))
            .unwrap_or(0);
        bucket_loads[best] += item.1.insts.len().max(1);
        buckets[best].push(item);
    }

    struct WorkerOutcome {
        items: Vec<(usize, Function, FunctionAnalysisCache)>,
        timings: Vec<(std::time::Duration, usize, std::time::Duration, usize)>,
        first_err: Option<(usize, usize, OptError)>,
        dirty: Vec<usize>,
        invalidated_call_graph: bool,
        invalidated_cfg: bool,
        any_changed: bool,
        executed_passes: usize,
    }

    let run_bucket = |mut items: Vec<(usize, Function, FunctionAnalysisCache)>,
                      module_ref: &Module,
                      passes_ref: &[&dyn FunctionPass],
                      summaries_ref: &[PassSummaries]|
     -> WorkerOutcome {
        let mut timings = if opt_time {
            vec![
                (
                    std::time::Duration::ZERO,
                    0usize,
                    std::time::Duration::ZERO,
                    0usize,
                );
                passes_ref.len()
            ]
        } else {
            Vec::new()
        };
        let mut first_err: Option<(usize, usize, OptError)> = None;
        let mut dirty = Vec::new();
        let mut invalidated_call_graph = false;
        let mut invalidated_cfg = false;
        let mut any_changed = false;
        let mut executed_passes = 0usize;

        for (fi, func, fcache) in &mut items {
            for (pi, pass) in passes_ref.iter().enumerate() {
                let pass_name = pass.name();
                if fcache.is_pass_clean(pass_name, func, module_ref, summary_gens) {
                    if gate_rest_on_first && pi == 0 {
                        break;
                    }
                    continue;
                }
                let s = &summaries_ref[pi];
                fcache.set_module_effects(s.effects.clone());
                fcache.set_cold_or_noreturn(s.cold.clone());
                fcache.set_func_sigs(s.sigs.clone());
                fcache.set_readonly_funcs(s.ro.clone());
                fcache.set_heap_opt_summary(s.heap_opt.clone());
                fcache.fixpoint_reached = false;
                fcache.fresh_cfg_dom = false;
                let had_calls = !func.aux_calls.is_empty();
                let t0 = opt_time.then(std::time::Instant::now);
                let res = pass.run(func, Some(module_ref), config, fcache);
                let dt = t0.map(|t| t.elapsed());
                let reached_fp = fcache.take_fixpoint_reached();
                let has_calls_after = !func.aux_calls.is_empty();
                fcache.set_cold_or_noreturn(None);
                fcache.set_func_sigs(None);
                fcache.set_readonly_funcs(None);
                fcache.set_heap_opt_summary(None);
                match res {
                    Ok(preserved) => {
                        executed_passes += 1;
                        if let Some(dt) = dt {
                            timings[pi].0 += dt;
                            timings[pi].1 += 1;
                            if preserved == PreservedAnalyses::ALL {
                                timings[pi].2 += dt;
                                timings[pi].3 += 1;
                            }
                        }
                        if preserved != PreservedAnalyses::ALL {
                            any_changed = true;
                            if track_dirty {
                                dirty.push(*fi);
                            }
                        }
                        let mut eff_preserved = preserved.union(PreservedAnalyses::EFFECTS);
                        if !had_calls && !has_calls_after {
                            eff_preserved = eff_preserved.union(PreservedAnalyses::CALL_GRAPH);
                        }
                        fcache.invalidate(eff_preserved);
                        if preserved == PreservedAnalyses::ALL {
                            fcache.mark_pass_clean(pass_name, func, module_ref, summary_gens);
                        } else {
                            fcache.clear_clean_passes();
                            if reached_fp {
                                fcache.mark_pass_clean(pass_name, func, module_ref, summary_gens);
                            }
                        }
                        if !eff_preserved.contains(PreservedAnalyses::CALL_GRAPH) {
                            invalidated_call_graph = true;
                        }
                        if !eff_preserved.contains(PreservedAnalyses::CFG) {
                            invalidated_cfg = true;
                        }
                        if gate_rest_on_first && pi == 0 && preserved == PreservedAnalyses::ALL {
                            break;
                        }
                    }
                    Err(details) => {
                        let err = OptError::PassFailed {
                            pass: pass.name().to_owned(),
                            details,
                        };
                        let take_err = match &first_err {
                            None => true,
                            Some((epi, efi, _)) => (pi, *fi) < (*epi, *efi),
                        };
                        if take_err {
                            first_err = Some((pi, *fi, err));
                        }
                        break;
                    }
                }
            }
        }

        WorkerOutcome {
            items,
            timings,
            first_err,
            dirty,
            invalidated_call_graph,
            invalidated_cfg,
            any_changed,
            executed_passes,
        }
    };

    let module_ref: &Module = &*module;
    let summaries_ref = &pass_summaries;
    let outcomes: Vec<WorkerOutcome> = std::thread::scope(|scope| {
        let calling_bucket = buckets.pop().unwrap_or_default();
        let mut handles = Vec::with_capacity(buckets.len());
        for bucket in buckets {
            handles.push(scope.spawn(move || {
                run_bucket(bucket, module_ref, passes, summaries_ref)
            }));
        }
        let mut all = Vec::with_capacity(handles.len() + 1);
        all.push(run_bucket(calling_bucket, module_ref, passes, summaries_ref));
        for h in handles {
            all.push(h.join().expect("wz-opt parallel function-pass worker panicked"));
        }
        all
    });

    // Always restore all functions and caches to `module` / `cache` BEFORE propagating any error.
    let mut best_err: Option<(usize, usize, OptError)> = None;
    let mut dirty_indices = Vec::new();
    let mut any_invalidated_cg = false;
    let mut any_invalidated_cfg = false;
    let mut any_changed = false;
    let mut total_executed = 0usize;

    for outcome in outcomes {
        any_invalidated_cg |= outcome.invalidated_call_graph;
        any_invalidated_cfg |= outcome.invalidated_cfg;
        any_changed |= outcome.any_changed;
        total_executed += outcome.executed_passes;
        if let Some((pi, fi, err)) = outcome.first_err {
            let take_err = match &best_err {
                None => true,
                Some((epi, efi, _)) => (pi, fi) < (*epi, *efi),
            };
            if take_err {
                best_err = Some((pi, fi, err));
            }
        }
        if opt_time {
            for (pi, &(total_dt, runs, unch_dt, unch_runs)) in outcome.timings.iter().enumerate() {
                timer.record_batch(passes[pi].name(), total_dt, runs, unch_dt, unch_runs);
            }
        }
        if track_dirty {
            dirty_indices.extend(outcome.dirty);
        }
        for (fi, func, fcache) in outcome.items {
            cache.funcs.insert(func.id, fcache);
            slots[fi] = Some(func);
        }
    }

    module.functions = slots
        .into_iter()
        .map(|s| s.expect("missing function slot after parallel opt batch"))
        .collect();
    if any_invalidated_cg {
        cache.call_graph = None;
        cache.heap_opt_summary = None;
        cache.cold_or_noreturn = None;
    }
    if any_invalidated_cfg {
        cache.cold_or_noreturn = None;
    }
    if any_changed {
        cache.readonly_funcs = None;
    }

    if let Some((_, _, err)) = best_err {
        return Err(err);
    }

    stats.passes_executed += total_executed;
    if track_dirty {
        dirty_indices.sort_unstable();
    }
    Ok(dirty_indices)
}

#[allow(clippy::too_many_arguments)]
fn run_cleanup_passes(
    cleanup: &[Box<dyn FunctionPass>],
    dirty_indices: &[usize],
    module: &mut Module,
    config: &OptPipelineConfig,
    cache: &mut AnalysisCache,
    placeholder: &mut Function,
    timer: &mut OptTimer,
    stats: &mut PassStats,
) -> Result<(), OptError> {
    let mut ci = 0usize;
    while ci < cleanup.len() {
        let cpass = &cleanup[ci];
        if config.threads > 1 {
            let total_insts: usize = dirty_indices
                .iter()
                .map(|&fi| module.functions[fi].insts.len())
                .sum();
            if parallel_opt_eligible(config.threads, dirty_indices.len(), total_insts) {
                let stop_before_effects =
                    cache.effects.is_none() && !pass_needs_module_effects(cpass.name());
                let end = if config.verify_each {
                    ci + 1
                } else {
                    let mut e = ci + 1;
                    while e < cleanup.len()
                        && !(stop_before_effects && pass_needs_module_effects(cleanup[e].name()))
                    {
                        e += 1;
                    }
                    e
                };
                let batch: Vec<&dyn FunctionPass> =
                    cleanup[ci..end].iter().map(|p| p.as_ref()).collect();
                run_function_passes_parallel(
                    &batch,
                    dirty_indices,
                    module,
                    config,
                    cache,
                    timer,
                    stats,
                    false,
                    false,
                )?;
                if config.verify_each {
                    verify_module(module).map_err(|errs| OptError::VerifyFailed {
                        pass: cpass.name().to_owned(),
                        details: format_verify_errors(&errs),
                    })?;
                    stats.verifications_run += 1;
                }
                ci = end;
                continue;
            }
        }

        run_single_function_pass_seq(
            cpass.as_ref(),
            dirty_indices,
            module,
            config,
            cache,
            placeholder,
            timer,
            stats,
            false,
        )?;
        if config.verify_each {
            verify_module(module).map_err(|errs| OptError::VerifyFailed {
                pass: cpass.name().to_owned(),
                details: format_verify_errors(&errs),
            })?;
            stats.verifications_run += 1;
        }
        ci += 1;
    }
    Ok(())
}

fn format_verify_errors(errs: &[wz_ir::VerifyError]) -> String {
    errs.iter()
        .take(8)
        .map(|e| e.to_string())
        .collect::<Vec<_>>()
        .join("; ")
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use wz_ir::{ModuleBuilder, TypeId};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    use super::*;

    struct RecordEffectsPass {
        name: &'static str,
        return_preserved: PreservedAnalyses,
        seen_ptrs: Arc<Mutex<Vec<usize>>>,
    }

    impl FunctionPass for RecordEffectsPass {
        fn name(&self) -> &'static str {
            self.name
        }

        fn run(
            &self,
            _func: &mut Function,
            _module: Option<&Module>,
            _cfg: &OptPipelineConfig,
            analyses: &mut FunctionAnalysisCache,
        ) -> Result<PreservedAnalyses, String> {
            if let Some(arc) = analyses.module_effects_arc() {
                self.seen_ptrs
                    .lock()
                    .unwrap()
                    .push(Arc::as_ptr(&arc) as usize);
            }
            Ok(self.return_preserved)
        }
    }

    #[test]
    fn function_then_cleanup_preserves_module_effects_arc() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("f", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p0 = fb.param(0);
            fb.ret(&[p0]);
            fb.finish();
        }
        let mut module = mb.finish();

        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut pipe =
            OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        // Main pass uses effects (`"heap-opt"`) and returns `NONE` (triggering cleanup).
        // Cleanup pass returns `NONE` (like `CfgSimplifyPass`) followed by `"dse-adce"`.
        // Post-stage `"gvn"` also reads effects. All three effects readers must share
        // the exact same `Arc` allocation without recomputing `analysis:effects`.
        pipe.add_function_then_cleanup(
            RecordEffectsPass {
                name: "heap-opt",
                return_preserved: PreservedAnalyses::NONE,
                seen_ptrs: Arc::clone(&seen),
            },
            vec![
                Box::new(RecordEffectsPass {
                    name: "cfg-simplify",
                    return_preserved: PreservedAnalyses::NONE,
                    seen_ptrs: Arc::clone(&seen),
                }),
                Box::new(RecordEffectsPass {
                    name: "dse-adce",
                    return_preserved: PreservedAnalyses::NONE,
                    seen_ptrs: Arc::clone(&seen),
                }),
            ],
        );
        pipe.add_function_pass(RecordEffectsPass {
            name: "gvn",
            return_preserved: PreservedAnalyses::ALL,
            seen_ptrs: Arc::clone(&seen),
        });

        pipe.run_module(&mut module, None).unwrap();

        let ptrs = seen.lock().unwrap();
        assert_eq!(
            ptrs.len(),
            3,
            "expected heap-opt, cleanup dse-adce, and post gvn to each receive module effects"
        );
        assert_eq!(
            ptrs[0], ptrs[1],
            "FunctionThenCleanup cleanup returning NONE must not invalidate EFFECTS before dse-adce"
        );
        assert_eq!(
            ptrs[0], ptrs[2],
            "FunctionThenCleanup cleanup must preserve EFFECTS across stage boundary"
        );
    }

    fn build_48_func_opt_module(target: TargetSpec) -> Module {
        use wz_ir::{ICmpPred, InstFlags, Opcode};

        let mut mb = ModuleBuilder::new(target);
        let mut fids = Vec::with_capacity(48);
        for i in 0..48usize {
            let fid = mb.declare_function(
                format!("opt_fn_{i}"),
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            fids.push(fid);
        }
        for (i, &fid) in fids.iter().enumerate() {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let then_bb = fb.create_block();
            let else_bb = fb.create_block();
            let merge = fb.create_block();

            let slot = fb.create_slot(8, 8);
            fb.switch_to_block(entry);
            let a = fb.param(0);
            let b = fb.param(1);
            let slot_ptr = fb.addr_of_slot(slot);
            fb.store(slot_ptr, a, 8);
            let mut acc = fb.load(slot_ptr, TypeId::I64, 8);

            // Mix live arithmetic, redundant expressions (for GVN), and dead ops (for ADCE)
            // so total_insts >= 2048 across 48 functions and multiple optimization passes mutate IR.
            let steps = 14 + (i % 4) * 4;
            for step in 0..steps {
                let c = fb.const_int(
                    TypeId::I64,
                    ((i as u64 * 11) + (step as u64 * 7) + 3) as u128,
                );
                let s1 = fb.add(acc, c);
                let s2 = fb.add(acc, c); // redundant for GVN
                let dead = fb.binop(Opcode::Xor, InstFlags::NONE, s2, c);
                let _ = fb.sub(dead, s1); // dead for ADCE
                acc = fb.binop(Opcode::Xor, InstFlags::NONE, s1, b);
            }
            // Constant branch on even functions (folded by SCCP/CfgSimplify), dynamic on odd.
            let cond = if i % 2 == 0 {
                let k1 = fb.const_int(TypeId::I64, 5);
                let k2 = fb.const_int(TypeId::I64, 3);
                fb.icmp(ICmpPred::Sgt, k1, k2)
            } else {
                fb.icmp(ICmpPred::Slt, acc, b)
            };
            fb.branch(cond, then_bb, else_bb);

            fb.switch_to_block(then_bb);
            let v1 = fb.add(acc, b);
            let v1_call = if i > 0 && i % 6 == 0 {
                let prev = fids[i - 1];
                fb.call(prev, &[v1, b], TypeId::I64, None, None)
                    .expect("call returns i64")
            } else {
                v1
            };
            fb.jump(merge);

            fb.switch_to_block(else_bb);
            let v2 = fb.sub(acc, b);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let (_, out) = fb.phi(TypeId::I64, &[(then_bb, v1_call), (else_bb, v2)]);
            fb.ret(&[out]);
            fb.finish();
        }
        mb.finish()
    }

    #[test]
    fn parallel_opt_pipeline_is_bit_identical_to_single_thread() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let base = build_48_func_opt_module(target);
        let total_insts: usize = base.functions.iter().map(|f| f.insts.len()).sum();
        assert_eq!(base.functions.len(), 48);
        assert!(
            total_insts >= 2048,
            "test module must exceed parallel gate (got {total_insts} insts)"
        );

        // Test both fused (`verify_each = false`) and per-pass (`verify_each = true`) modes.
        for verify_each in [false, true] {
            let mut m1 = base.clone();
            let mut p1 = OptPipeline::for_level(OptLevel::Aggressive, target).with_threads(1);
            p1.config_mut().verify_each = verify_each;
            let s1 = p1.run_module(&mut m1, None).expect("1-thread opt failed");
            wz_ir::verify_module(&m1).expect("1-thread output must verify");

            let mut m4 = base.clone();
            let mut p4 = OptPipeline::for_level(OptLevel::Aggressive, target).with_threads(4);
            p4.config_mut().verify_each = verify_each;
            let s4 = p4.run_module(&mut m4, None).expect("4-thread opt failed");
            wz_ir::verify_module(&m4).expect("4-thread output must verify");

            assert_eq!(
                s1, s4,
                "PassStats must match (verify_each={verify_each})"
            );
            assert_eq!(
                wz_ir::print_module(&m1),
                wz_ir::print_module(&m4),
                "printed IR must be identical between 1 and 4 threads (verify_each={verify_each})"
            );
            assert_eq!(
                m1, m4,
                "Module IR structures must be bit-identical between 1 and 4 threads (verify_each={verify_each})"
            );
        }
    }

    #[test]
    fn parallel_fusion_splits_before_effects_when_effects_uncached() {
        use wz_ir::{InstFlags, Opcode, Signature};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let impure_ext = mb.declare_extern(
            "external_side_effect",
            Signature::new(Vec::new(), Vec::new(), CallingConv::C),
        );
        let callee_fid = mb.declare_function(
            "callee_with_dead_impure_branch",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let caller_fid = mb.declare_function(
            "caller_with_dead_call",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut pad_fids = Vec::with_capacity(46);
        for i in 0..46usize {
            pad_fids.push(mb.declare_function(
                format!("pad_fn_{i}"),
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            ));
        }

        // Callee has a constant-false branch calling an impure extern function.
        // Once `cfg-simplify` prunes the dead branch, `callee` becomes pure (`readnone + nounwind + willreturn`).
        {
            let mut fb = mb.build_function(callee_fid);
            let entry = fb.create_block();
            let dead_impure = fb.create_block();
            let live_pure = fb.create_block();

            fb.switch_to_block(entry);
            let x = fb.param(0);
            let zero = fb.const_int(TypeId::I1, 0);
            fb.branch(zero, dead_impure, live_pure);

            fb.switch_to_block(dead_impure);
            let _ = fb.call(impure_ext, &[], TypeId::VOID, None, None);
            fb.jump(live_pure);

            fb.switch_to_block(live_pure);
            let k = fb.const_int(TypeId::I64, 42);
            let out = fb.add(x, k);
            fb.ret(&[out]);
            fb.finish();
        }

        // Caller makes a dead call to `callee_with_dead_impure_branch` (result unused).
        // `dse-adce` can eliminate this call ONLY if `analysis:effects` runs AFTER `cfg-simplify`.
        {
            let mut fb = mb.build_function(caller_fid);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let x = fb.param(0);
            let _unused = fb.call(callee_fid, &[x], TypeId::I64, None, None);
            fb.ret(&[x]);
            fb.finish();
        }

        // Padding functions so total functions == 48 (>= 32) and total_insts >= 2048.
        for (i, &fid) in pad_fids.iter().enumerate() {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let mut acc = fb.param(0);
            let b = fb.param(1);
            for step in 0..16usize {
                let c = fb.const_int(TypeId::I64, ((i * 19) + (step * 3) + 1) as u128);
                let tmp = fb.add(acc, c);
                acc = fb.binop(Opcode::Xor, InstFlags::NONE, tmp, b);
            }
            fb.ret(&[acc]);
            fb.finish();
        }

        let base = mb.finish();
        let total_insts: usize = base.functions.iter().map(|f| f.insts.len()).sum();
        assert_eq!(base.functions.len(), 48);
        assert!(
            total_insts >= 2048,
            "regression module must exceed parallel gate (got {total_insts} insts)"
        );

        let build_pipe = |threads: usize| {
            let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target)
                .with_threads(threads);
            cfg.verify_each = false;
            let mut pipe = OptPipeline::empty(cfg);
            pipe.add_function_pass(crate::passes::CfgSimplifyPass);
            pipe.add_function_pass(crate::passes::DseAdcePass);
            pipe
        };

        let mut m1 = base.clone();
        let s1 = build_pipe(1).run_module(&mut m1, None).expect("1-thread opt failed");
        wz_ir::verify_module(&m1).expect("1-thread output must verify");

        let mut m4 = base.clone();
        let s4 = build_pipe(4).run_module(&mut m4, None).expect("4-thread opt failed");
        wz_ir::verify_module(&m4).expect("4-thread output must verify");

        assert_eq!(s1, s4, "PassStats must match between 1 and 4 threads");
        assert_eq!(
            wz_ir::print_module(&m1),
            wz_ir::print_module(&m4),
            "printed IR must be bit-identical when effects are uncached before fusion"
        );
        assert_eq!(m1, m4, "Module IR must be bit-identical between 1 and 4 threads");

        let live_call_count = |m: &Module, fid: FuncId| {
            let f = m.defined_func(fid).unwrap();
            let mut count = 0usize;
            for bi in 0..f.blocks.len() {
                for iid in f.block_insts(wz_ir::BlockId::from_usize(bi)) {
                    if f.insts[iid.index()].op == Opcode::Call {
                        count += 1;
                    }
                }
            }
            count
        };
        assert_eq!(
            live_call_count(&m1, callee_fid),
            0,
            "1-thread cfg-simplify must prune the dead impure branch in callee"
        );
        assert_eq!(
            live_call_count(&m1, caller_fid),
            0,
            "1-thread dse-adce must eliminate dead call after cfg-simplify prunes impure branch"
        );
        assert_eq!(
            live_call_count(&m4, caller_fid),
            0,
            "4-thread dse-adce must eliminate dead call after cfg-simplify prunes impure branch"
        );
    }

    #[test]
    fn parallel_six_newly_unlocked_passes_match_sequential() {
        use wz_ir::{ICmpPred, InstFlags, Opcode, Signature};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let ro_callee = mb.declare_function(
            "ro_helper",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let tail_target = mb.declare_function(
            "tail_callee",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let tail_caller = mb.declare_function(
            "tail_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let licm_fn = mb.declare_function(
            "licm_with_ro_call",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let cold_panic = mb.declare_extern(
            "core::panicking::panic",
            Signature::new(Vec::new(), Vec::new(), CallingConv::C),
        );

        {
            let mut fb = mb.build_function(ro_callee);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let one = fb.const_int(TypeId::I64, 1);
            let out = fb.add(fb.param(0), one);
            fb.ret(&[out]);
            fb.finish();
        }
        {
            let mut fb = mb.build_function(tail_target);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let two = fb.const_int(TypeId::I64, 2);
            let out = fb.add(fb.param(0), two);
            fb.ret(&[out]);
            fb.finish();
        }
        {
            let mut fb = mb.build_function(tail_caller);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let r = fb.call(tail_target, &[fb.param(0)], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        {
            let mut fb = mb.build_function(licm_fn);
            let [ph, hdr, body, exit] = std::array::from_fn(|_| fb.create_block());
            let (p, n) = (fb.param(0), fb.param(1));
            fb.switch_to_block(ph);
            let [zero, one] = [0u128, 1].map(|v| fb.const_int(TypeId::I64, v));
            let enter = fb.icmp(ICmpPred::Slt, zero, n);
            fb.branch(enter, hdr, exit);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let (acc_phi, acc) = fb.phi(TypeId::I64, &[(ph, zero)]);
            fb.jump(body);

            fb.switch_to_block(body);
            let inv = fb.load(p, TypeId::I64, 8);
            let helper_v = fb.call(ro_callee, &[i], TypeId::I64, None, None).unwrap();
            let step_sum = fb.add(inv, helper_v);
            let next_acc = fb.add(acc, step_sum);
            let next_i = fb.add(i, one);
            let cont = fb.icmp(ICmpPred::Slt, next_i, n);
            fb.add_phi_incoming(i_phi, body, next_i);
            fb.add_phi_incoming(acc_phi, body, next_acc);
            fb.branch(cont, hdr, exit);

            fb.switch_to_block(exit);
            let (_, total) = fb.phi(TypeId::I64, &[(ph, zero), (body, next_acc)]);
            fb.ret(&[total]);
            fb.finish();
        }

        // Pad to 48 functions and >= 2048 instructions so all 6 passes execute in parallel.
        for i in 0..44usize {
            let fid = mb.declare_function(
                format!("pad_six_{i}"),
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let cold_bb = fb.create_block();
            let ok_bb = fb.create_block();
            fb.switch_to_block(entry);
            let mut acc = fb.param(0);
            let b = fb.param(1);
            for step in 0..16usize {
                let c = fb.const_int(TypeId::I64, ((i * 13) + (step * 5) + 1) as u128);
                let t = fb.add(acc, c);
                acc = fb.binop(Opcode::Xor, InstFlags::NONE, t, b);
            }
            let z = fb.const_int(TypeId::I64, 0);
            let is_bad = fb.icmp(ICmpPred::Eq, b, z);
            fb.branch(is_bad, cold_bb, ok_bb);

            fb.switch_to_block(cold_bb);
            let _ = fb.call(cold_panic, &[], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(ok_bb);
            fb.ret(&[acc]);
            fb.finish();
        }

        let base = mb.finish();
        assert!(base.functions.len() >= 32);
        let total_insts: usize = base.functions.iter().map(|f| f.insts.len()).sum();
        assert!(total_insts >= 2048);

        let build_pipe = |threads: usize| {
            let mut cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target)
                .with_threads(threads);
            cfg.verify_each = false;
            let mut pipe = OptPipeline::empty(cfg);
            pipe.add_function_pass(crate::passes::TailRecPass);
            pipe.add_function_pass(crate::passes::LicmPass);
            pipe.add_function_pass(crate::passes::HeapOptPass);
            pipe.add_function_pass(crate::passes::PrefixScanPass);
            pipe.add_function_pass(crate::passes::ByteReductionsPass);
            pipe.add_function_pass(crate::passes::ScanUnrollPass);
            pipe
        };

        let mut m1 = base.clone();
        let s1 = build_pipe(1).run_module(&mut m1, None).unwrap();
        wz_ir::verify_module(&m1).unwrap();

        let mut m4 = base.clone();
        let s4 = build_pipe(4).run_module(&mut m4, None).unwrap();
        wz_ir::verify_module(&m4).unwrap();

        assert_eq!(s1, s4);
        assert_eq!(m1, m4, "parallel execution of all 6 newly unlocked passes must match 1-thread");

        // Confirm `tail_rec` actually marked `TailCall` in parallel mode.
        let tc = m4.defined_func(tail_caller).unwrap();
        let has_tail_call = (0..tc.blocks.len()).any(|bi| {
            tc.block_insts(wz_ir::BlockId::from_usize(bi))
                .any(|iid| tc.insts[iid.index()].op == Opcode::TailCall)
        });
        assert!(has_tail_call, "parallel TailRecPass must mark TailCall using precomputed func_sigs");
    }

    #[test]
    fn arm64_o3_omits_multiversion_and_trailing_gvn_dirty_gates_clean_functions() {
        let arm64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let x86 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();

        let arm_pipe = OptPipeline::for_level(OptLevel::Aggressive, arm64);
        let x86_pipe = OptPipeline::for_level(OptLevel::Aggressive, x86);

        let has_multiversion = |pipe: &OptPipeline| {
            pipe.stages.iter().any(|s| match s {
                PipelineStage::Module(p) | PipelineStage::ModuleThenCleanup { pass: p, .. } => {
                    p.name() == "multiversion-x86"
                }
                _ => false,
            })
        };
        assert!(
            !has_multiversion(&arm_pipe),
            "ARM64 -O3 pipeline must omit MultiversionX86Pass"
        );
        assert!(
            has_multiversion(&x86_pipe),
            "x86-64 -O3 pipeline must retain MultiversionX86Pass"
        );

        let has_dirty_gated_trailing_gvn = arm_pipe.stages.iter().any(|s| match s {
            PipelineStage::FunctionThenCleanup { pass, cleanup } => {
                pass.name() == "instcombine"
                    && cleanup.iter().any(|p| p.name() == "gvn")
            }
            _ => false,
        });
        assert!(
            has_dirty_gated_trailing_gvn,
            "-O3 pipeline must dirty-gate trailing GvnPass behind InstCombinePass"
        );
    }

    #[test]
    fn post_lto_pipeline_skips_early_canon_and_retains_hot_passes() {
        let arm64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let full = OptPipeline::for_level(OptLevel::Aggressive, arm64);
        let post = OptPipeline::for_post_lto(OptLevel::Aggressive, arm64);

        assert!(
            post.stages.len() < full.stages.len(),
            "post-LTO pipeline must skip duplicate early canonicalization"
        );
        let inline_rounds = post
            .stages
            .iter()
            .filter(|s| matches!(
                s,
                PipelineStage::Module(p) | PipelineStage::ModuleThenCleanup { pass: p, .. }
                if p.name() == "inline"
            ))
            .count();
        assert_eq!(
            inline_rounds, 3,
            "post-LTO -O3 must run post-import inline, conditional post-ConstSpecialize inline, and conditional post-HotFastPathSplit inline"
        );

        let has_switch_lut_cleanup = post.stages.iter().any(|s| match s {
            PipelineStage::ModuleThenCleanup { pass, cleanup, .. } => {
                pass.name() == "switch-lut"
                    && cleanup.len() == 2
                    && cleanup[0].name() == "cfg-simplify"
                    && cleanup[1].name() == "dse-adce"
            }
            _ => false,
        });
        assert!(has_switch_lut_cleanup, "SwitchLutPass must dirty-gate late CfgSimplify+DseAdce");

        let invoke_before_switch_lut = post.stages.windows(2).any(|w| {
            matches!(
                (&w[0], &w[1]),
                (
                    PipelineStage::Module(p0),
                    PipelineStage::ModuleThenCleanup { pass: p1, .. }
                ) if p0.name() == "invoke-to-call" && p1.name() == "switch-lut"
            )
        });
        assert!(
            invoke_before_switch_lut,
            "post-LTO late pipeline must run InvokeToCallPass immediately before SwitchLutPass"
        );

        for pass_name in ["prefix-scan", "fill-memset", "instcombine"] {
            let has_gvn_cleanup = post.stages.iter().any(|s| match s {
                PipelineStage::FunctionThenCleanup { pass, cleanup } => {
                    pass.name() == pass_name && cleanup.iter().any(|p| p.name() == "gvn")
                }
                _ => false,
            });
            assert!(has_gvn_cleanup, "{pass_name} must dirty-gate GvnPass under -O3");
        }
    }

    #[test]
    fn materialize_cold_blocks_marks_unlikely_and_panic_blocks_cold() {
        use wz_ir::{ICmpPred, Signature};

        let arm64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(arm64);
        let panic_fn = mb.declare_extern(
            "core::panicking::panic",
            Signature::new(Vec::new(), Vec::new(), CallingConv::C),
        );
        let fid = mb.declare_function(
            "hot_and_cold",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (entry, cold_bb, hot_bb);
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            entry = fb.create_block();
            cold_bb = fb.create_block();
            hot_bb = fb.create_block();

            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let is_bad = fb.icmp(ICmpPred::Eq, x, zero);
            fb.set_branch_weight(entry, 1, 2000);
            fb.branch(is_bad, cold_bb, hot_bb);

            fb.switch_to_block(cold_bb);
            let _ = fb.call(panic_fn, &[], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(hot_bb);
            let one = fb.const_int(TypeId::I64, 1);
            let out = fb.add(x, one);
            fb.ret(&[out]);
            fb.finish();
        }
        let mut m = mb.finish();
        assert!(!m.defined_func(fid).unwrap().blocks[cold_bb.index()].cold);

        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, arm64));
        pipe.add_function_pass(MaterializeColdBlocksPass);
        pipe.run_module(&mut m, None).unwrap();
        wz_ir::verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        assert!(!f.blocks[entry.index()].cold, "entry block must remain hot");
        assert!(!f.blocks[hot_bb.index()].cold, "hot path block must remain non-cold");
        assert!(
            f.blocks[cold_bb.index()].cold,
            "cold panic/unlikely block must be materialized onto Block::cold"
        );
    }

    #[test]
    fn inline_threshold_tightens_aggressive_default_and_preserves_hot() {
        let arm64 = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let tm = TargetCostModel::from_target(arm64);
        assert_eq!(tm.inline_threshold(OptLevel::Aggressive, Tier::Default, 650), 150);
        assert_eq!(tm.inline_threshold(OptLevel::Aggressive, Tier::Hot, 650), 550);
        assert_eq!(tm.inline_threshold(OptLevel::Default, Tier::Default, 220), 110);
        assert_eq!(tm.inline_threshold(OptLevel::Default, Tier::Hot, 220), 220);
    }

    #[test]
    fn clean_pass_tracking_skips_redundant_runs_and_invalidates_on_effects_or_mutation() {
        struct CountingPass {
            name: &'static str,
            return_preserved: PreservedAnalyses,
            calls: Arc<Mutex<usize>>,
        }
        impl FunctionPass for CountingPass {
            fn name(&self) -> &'static str {
                self.name
            }
            fn run(
                &self,
                _func: &mut Function,
                _module: Option<&Module>,
                _cfg: &OptPipelineConfig,
                _analyses: &mut FunctionAnalysisCache,
            ) -> Result<PreservedAnalyses, String> {
                *self.calls.lock().unwrap() += 1;
                Ok(self.return_preserved)
            }
        }
        struct InvalidateEffectsModPass;
        impl ModulePass for InvalidateEffectsModPass {
            fn name(&self) -> &'static str {
                "inv-effects"
            }
            fn run(
                &self,
                _module: &mut Module,
                _cfg: &OptPipelineConfig,
                _analyses: &mut AnalysisCache,
                _wfc6: Option<&ContentCache>,
            ) -> Result<PreservedAnalyses, String> {
                // Preserves per-function caches (function untouched) while invalidating EFFECTS.
                Ok(PreservedAnalyses::CALL_GRAPH.union(PreservedAnalyses::FUNC_CACHES_MANAGED))
            }
        }

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function("f", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p0 = fb.param(0);
            fb.ret(&[p0]);
            fb.finish();
        }
        let mut m = mb.finish();

        let ic_calls = Arc::new(Mutex::new(0usize));
        let dse_calls = Arc::new(Mutex::new(0usize));
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        // 1. Run instcombine (clean) + dse-adce (clean).
        pipe.add_function_pass(CountingPass {
            name: "instcombine",
            return_preserved: PreservedAnalyses::ALL,
            calls: Arc::clone(&ic_calls),
        });
        pipe.add_function_pass(CountingPass {
            name: "dse-adce",
            return_preserved: PreservedAnalyses::ALL,
            calls: Arc::clone(&dse_calls),
        });
        // 2. Repeat both immediately -> BOTH must be skipped!
        pipe.add_function_pass(CountingPass {
            name: "instcombine",
            return_preserved: PreservedAnalyses::ALL,
            calls: Arc::clone(&ic_calls),
        });
        pipe.add_function_pass(CountingPass {
            name: "dse-adce",
            return_preserved: PreservedAnalyses::ALL,
            calls: Arc::clone(&dse_calls),
        });
        // 3. ModulePass invalidates EFFECTS only (function untouched) -> dse-adce re-runs, instcombine stays skipped!
        pipe.add_module_pass(InvalidateEffectsModPass);
        pipe.add_function_pass(CountingPass {
            name: "instcombine",
            return_preserved: PreservedAnalyses::ALL,
            calls: Arc::clone(&ic_calls),
        });
        pipe.add_function_pass(CountingPass {
            name: "dse-adce",
            return_preserved: PreservedAnalyses::ALL,
            calls: Arc::clone(&dse_calls),
        });
        // 4. Another pass mutates the function -> instcombine MUST re-run!
        pipe.add_function_pass(CountingPass {
            name: "reassoc",
            return_preserved: PreservedAnalyses::CFG_ONLY,
            calls: Arc::new(Mutex::new(0)),
        });
        pipe.add_function_pass(CountingPass {
            name: "instcombine",
            return_preserved: PreservedAnalyses::ALL,
            calls: Arc::clone(&ic_calls),
        });

        pipe.run_module(&mut m, None).unwrap();
        assert_eq!(
            *ic_calls.lock().unwrap(),
            2,
            "instcombine should run initially, skip repeats + effects invalidation, and re-run after mutation"
        );
        assert_eq!(
            *dse_calls.lock().unwrap(),
            2,
            "dse-adce should run initially, skip repeat, and re-run after EFFECTS invalidation"
        );
    }
}
