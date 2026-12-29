//! Core compiler analyses for `wz-opt` (`06-wz-opt.md` §2 & §3.9).

pub mod alias;
pub mod alias_scope;
pub mod callgraph;
pub mod cfg;
pub mod dom;
pub(crate) mod func_features;
pub mod loops;
pub mod scev;

pub use alias::{
    AliasResult, AllocatorKind, EffectKind, EscapeKind, FnEffectSummary, alias, alias_with_module,
    classify_allocator_symbol, classify_callee_allocator, classify_inst_effect,
    compute_escape_map, compute_module_effects, ptr_base_noescape_slot, ptr_base_slot,
    ptr_is_heap_alloc, ptr_is_stack_slot,
};
pub use alias_scope::{alias_scope_valid_mask_for_loop, scoped_noalias, scoped_noalias_with_mask};
pub(crate) use alias::{PtrDecomp, compute_escape_map_with_live, decompose_ptr};
pub use callgraph::{CallGraph, CallSite, ColdTierMap, Tier};
pub use cfg::CfgInfo;
pub use dom::{DomTree, PostDomTree};
pub use loops::{LoopForest, LoopId, LoopInfo};
pub use scev::{BackedgeTakenCount, Scev, ScevAnalysis, WrapFlags};

/// Marker trait for function-scoped analyses.
pub trait FunctionAnalysis {}
/// Marker trait for module-scoped analyses.
pub trait ModuleAnalysis {}

impl FunctionAnalysis for CfgInfo {}
impl FunctionAnalysis for DomTree {}
impl FunctionAnalysis for PostDomTree {}
impl FunctionAnalysis for LoopForest {}
impl FunctionAnalysis for ScevAnalysis {}
impl FunctionAnalysis for ColdTierMap {}
impl ModuleAnalysis for CallGraph {}
