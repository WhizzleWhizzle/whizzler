//! Clean-room size- and speed-aware SSA optimizer (`wz-opt`) over `wz-ir`.
//!
//! Implements `v2/docs/specs/06-wz-opt.md`: composable [`OptPipeline`] with
//! [`PreservedAnalyses`], core CFG/dominator/loop/SCEV/alias/call-graph analyses,
//! `-Os`/`-Oz` size discipline (switch/equality LUTs, pre-late bisimulation ICF,
//! centralized [`allow_loop_expansion`]), `cold_tier` O3 auto-tiering, standard
//! SSA passes, Tier C Whizzler behavioral specs, and differential interpreter fuzzing.

pub mod analysis;
pub mod fuzz;
pub mod passes;
pub mod pipeline;

pub use wz_target::OptLevel;

/// Returns `true` when the optimization level prioritizes code size (`-Os` / `-Oz`).
#[inline]
pub const fn optimize_for_size(level: OptLevel) -> bool {
    matches!(level, OptLevel::Size | OptLevel::MinSize)
}

pub use analysis::{
    AliasResult, BackedgeTakenCount, CallGraph, CallSite, CfgInfo, ColdTierMap, DomTree,
    EffectKind, EscapeKind, FnEffectSummary, FunctionAnalysis, LoopForest, LoopId, LoopInfo,
    ModuleAnalysis, PostDomTree, Scev, ScevAnalysis, Tier, WrapFlags,
};
pub use fuzz::{DiffCheckError, diff_check_module, diff_check_pass, diff_check_pipeline};
pub use pipeline::{
    AnalysisCache, FunctionPass, ModulePass, OptError, OptPipeline, OptPipelineConfig,
    PassStats, PreservedAnalyses, TargetCostModel, allow_loop_expansion,
};
