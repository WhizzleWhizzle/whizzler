//! Release-only Pre-Inline Hot-Fast-Path Splitting (`HotFastPathSplitPass`).
//!
//! Outlines non-panic cold or heavy fallback subregions (e.g., `Vec::resize`
//! growth slow paths, cache-refresh fallbacks, rare option/enum arms) into
//! `Linkage::Internal`, `cold` + `no_inline` helpers before `InlinePass` so
//! hot fast paths shrink below inlining thresholds and shed cold register
//! pressure without escaping non-escaped local `StackSlot`s.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallData, CallTarget, FuncId, Function, FunctionMeta, ICmpPred, Inst, InstFlags, InstId,
    Linkage, Module, Opcode, RegionKind, Signature, SlotId, SwitchData, TypeId, ValueFlags,
    ValueId, Visibility, verify_function,
};
use wz_runtime::ContentCache;
use wz_target::{CallingConv, OptLevel};

use crate::analysis::alias::{EscapeAndOrigins, compute_escape_map_and_origins};
use crate::analysis::{
    CfgInfo, ColdTierMap, DomTree, EscapeKind, FnEffectSummary, LoopForest, PostDomTree, Tier,
};
use crate::passes::cfg_simplify::prune_dead_blocks_and_eh_pads;
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, operand_pool_span, replace_terminator_target,
};
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PreservedAnalyses};

/// Maximum cold regions outlined out of any single caller function.
const MAX_SPLITS_PER_FN: usize = 4;
/// Maximum total cold regions outlined across one module run (guards release compile time).
const MAX_TOTAL_SPLITS: usize = 192;
/// Minimum basic block count for a function to be eligible for hot-fast-path splitting.
const MIN_CALLER_BLOCKS: usize = 4;
/// Minimum live instruction count for a function to be eligible for hot-fast-path splitting.
const MIN_CALLER_LIVE_INSTS: usize = 60;
/// Maximum live-in SSA arguments forwarded to an outlined cold helper.
/// Raised to 16 so multi-slice fallback arms (e.g. two slice pairs + scratch pointers + hoisted
/// struct fields + metadata) outline cleanly; argument marshaling executes only inside the
/// out-of-line trampoline block.
const MAX_LIVE_IN: usize = 16;
/// Minimum non-meta (non-const, non-lifetime) instructions in any outlined region.
const MIN_REGION_SUBSTANTIVE_INSTS: usize = 6;
/// Minimum live instructions for a heavy fallback arm opposite a lighter fast path.
const HEAVY_FALLBACK_MIN_INSTS: usize = 24;
/// Minimum caller live instructions for criterion (c) large-caller heavy-arm splitting.
const LARGE_CALLER_MIN_INSTS: usize = 120;
/// Minimum live instructions in a branch arm under criterion (c).
const LARGE_CALLER_REGION_MIN_INSTS: usize = 32;
/// Minimum net instructions saved in the caller under criterion (c).
const LARGE_CALLER_MIN_NET_SAVED: usize = 20;

/// Pre-inline `-O3` module pass outlining cold/heavy fallback regions into
/// internal `cold` + `no_inline` helpers.
pub struct HotFastPathSplitPass;

impl ModulePass for HotFastPathSplitPass {
    fn name(&self) -> &'static str {
        "hot-fast-path-split"
    }

    fn run(
        &self,
        module: &mut Module,
        cfg: &OptPipelineConfig,
        analyses: &mut AnalysisCache,
        _wfc6_cache: Option<&ContentCache>,
    ) -> Result<PreservedAnalyses, String> {
        run_hot_split(module, cfg, analyses, false)
    }
}

pub(crate) fn run_hot_split(
    module: &mut Module,
    cfg: &OptPipelineConfig,
    analyses: &mut AnalysisCache,
    skip_small_sret: bool,
) -> Result<PreservedAnalyses, String> {
    let pgo_use = cfg.pgo_mode == crate::pipeline::PgoMode::Use;
    if crate::optimize_for_size(cfg.level) || module.functions.is_empty()
        || !(cfg.level == OptLevel::Aggressive || (cfg.level == OptLevel::Default && pgo_use))
    {
        return Ok(PreservedAnalyses::ALL);
    }

    let mut candidate_fids: Vec<FuncId> = Vec::new();
    for func in &module.functions {
        if func_passes_fast_gate(func) {
            candidate_fids.push(func.id);
        }
    }
    if candidate_fids.is_empty() {
        return Ok(PreservedAnalyses::ALL);
    }

    let mut cold_or_noreturn: FxHashSet<FuncId> =
        (*analyses.cold_or_noreturn_arc(module)).clone();
    let effects = analyses.effects_arc(module);
    let mut used_names: Option<FxHashSet<String>> = None;
    let mut total_splits = 0usize;
    let mut changed = false;

    for caller_id in candidate_fids {
        if total_splits >= MAX_TOTAL_SPLITS {
            break;
        }
        // Only -O3 has another splitting pass after inlining.
        if skip_small_sret && cfg.level == OptLevel::Aggressive
            && module
                .defined_func(caller_id)
                .is_some_and(|f| super::hot_split_sig::should_defer_pre_inline_sret(f, &cold_or_noreturn))
        {
            continue;
        }
        let mut splits_in_fn = 0usize;
        while splits_in_fn < MAX_SPLITS_PER_FN && total_splits < MAX_TOTAL_SPLITS {
            let Some(mut plan) = select_best_split_candidate(
                module,
                caller_id,
                &cold_or_noreturn,
                Some(effects.as_ref()),
            ) else {
                break;
            };
            let names = used_names.get_or_insert_with(|| collect_cold_symbol_names(module));
            let new_fid = apply_split_plan(module, caller_id, &mut plan, names);
            if plan.is_cold {
                cold_or_noreturn.insert(new_fid);
            }
            splits_in_fn += 1;
            total_splits += 1;
            changed = true;
        }
    }

    if changed {
        debug_assert!(
            verify_cold_fragment_invariants(module).is_ok(),
            "hot-fast-path-split violated .cold single-parent invariant: {:?}",
            verify_cold_fragment_invariants(module)
        );
        Ok(PreservedAnalyses::NONE)
    } else {
        Ok(PreservedAnalyses::ALL)
    }
}

/// Extracts the owning parent symbol prefix of an outlined cold fragment (`foo.__wz_cold_0`
/// or `foo.cold`), returning `None` for ordinary non-fragment functions.
#[inline]
pub(crate) fn cold_fragment_parent(name: &str) -> Option<&str> {
    if let Some((parent, _)) = name.rsplit_once(".__wz_cold_") {
        return Some(parent);
    }
    name.strip_suffix(".cold")
}

/// Verifies the single-parent `.cold` fragment invariants across `module`:
/// 1. Every `.cold` / `.__wz_cold_` fragment has `no_inline == true`,
///    `address_significant == false`, and `Linkage::Internal | Linkage::Private`.
/// 2. No `.cold` fragment has its address taken (`AddrOfGlobal` or static `DataReloc`).
/// 3. Every `.cold` fragment has at most one distinct calling parent function, and when
///    named `<parent>.__wz_cold_<n>` its sole caller's name matches `<parent>`.
pub(crate) fn verify_cold_fragment_invariants(module: &Module) -> Result<(), String> {
    let mut cold_fids: FxHashMap<FuncId, (String, String)> = FxHashMap::default();
    for func in &module.functions {
        let Some(parent) = cold_fragment_parent(&func.name) else {
            continue;
        };
        if !func.meta.no_inline {
            return Err(format!(
                "cold fragment `{}` must have `no_inline = true`",
                func.name
            ));
        }
        if func.meta.address_significant {
            return Err(format!(
                "cold fragment `{}` must be non-address-significant",
                func.name
            ));
        }
        if !matches!(func.meta.linkage, Linkage::Internal | Linkage::Private) {
            return Err(format!(
                "cold fragment `{}` must have Internal/Private linkage, got {:?}",
                func.name, func.meta.linkage
            ));
        }
        cold_fids.insert(func.id, (func.name.clone(), parent.to_owned()));
    }
    if cold_fids.is_empty() {
        return Ok(());
    }

    for obj in &module.data_objects {
        for rel in &obj.relocs {
            if let wz_ir::GlobalRef::Func(fid) = rel.target
                && let Some((name, _)) = cold_fids.get(&fid)
            {
                return Err(format!(
                    "cold fragment `{name}` must not be referenced by data relocation in `{}`",
                    obj.name
                ));
            }
        }
    }

    let mut callers_of: FxHashMap<FuncId, FxHashSet<FuncId>> = FxHashMap::default();
    for caller in &module.functions {
        for bi in 0..caller.blocks.len() {
            for iid in caller.block_insts(BlockId::from_usize(bi)) {
                let inst = &caller.insts[iid.index()];
                match inst.op {
                    Opcode::Call | Opcode::Invoke | Opcode::TailCall => {
                        if let Some(cd) = caller.aux_calls.get(inst.aux as usize)
                            && let CallTarget::Direct(callee) = cd.target
                            && cold_fids.contains_key(&callee)
                        {
                            callers_of.entry(callee).or_default().insert(caller.id);
                        }
                    }
                    Opcode::AddrOfGlobal if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) => {
                        if let Some(&raw) = caller.inst_raw_operands(inst).first() {
                            let fid = FuncId::new(raw);
                            if let Some((name, _)) = cold_fids.get(&fid) {
                                return Err(format!(
                                    "cold fragment `{name}` must not have its address taken in `{}`",
                                    caller.name
                                ));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    for (fid, (name, parent_prefix)) in &cold_fids {
        if let Some(callers) = callers_of.get(fid) {
            if callers.len() > 1 {
                return Err(format!(
                    "cold fragment `{name}` violates single-parent invariant ({} distinct callers)",
                    callers.len()
                ));
            }
            if let Some(&sole_caller) = callers.iter().next()
                && let Some(cname) = module.func_name(sole_caller)
                && cname != parent_prefix
            {
                return Err(format!(
                    "cold fragment `{name}` called by `{cname}` instead of owning parent `{parent_prefix}`"
                ));
            }
        }
    }
    Ok(())
}

/// Fast O(I) pre-scan rejecting functions ineligible for hot-fast-path splitting.
fn func_passes_fast_gate(func: &Function) -> bool {
    if func.meta.cold
        || func.meta.calling_conv == CallingConv::Naked
        || func.blocks.len() < MIN_CALLER_BLOCKS
        || func.sig.returns.len() > 4
        || func.sig.call_result_type().is_none()
        || cold_fragment_parent(&func.name).is_some()
    {
        return false;
    }
    if func
        .regions
        .iter()
        .any(|r| matches!(r.kind, RegionKind::EhScope { .. }))
    {
        return false;
    }

    let mut live_insts = 0usize;
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            live_insts += 1;
            let inst = func.insts[iid.index()];
            if is_eh_opcode(inst.op) {
                return false;
            }
            if matches!(
                inst.op,
                Opcode::Call | Opcode::IndirectCall | Opcode::TailCall | Opcode::Invoke
            ) && func
                .aux_calls
                .get(inst.aux as usize)
                .is_some_and(|cd| cd.funclet.is_some())
            {
                return false;
            }
        }
    }

    let min_insts = if func.pgo_entry_count.is_some() {
        20
    } else {
        MIN_CALLER_LIVE_INSTS
    };
    live_insts >= min_insts
}

#[inline]
fn is_eh_opcode(op: Opcode) -> bool {
    op.is_eh_pad()
        || matches!(
            op,
            Opcode::Invoke | Opcode::Resume | Opcode::CatchRet | Opcode::CleanupRet
        )
}

#[inline]
pub(super) fn is_abi_safe_type(ty: TypeId) -> bool {
    ty.is_valid() && (ty.is_int() || ty.is_ptr() || matches!(ty, TypeId::F32 | TypeId::F64))
}

#[inline]
pub(super) fn is_remat_const_or_global_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt
            | Opcode::ConstFloat
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::ConstPoison
            | Opcode::ConstVec
            | Opcode::AddrOfGlobal
    )
}

#[inline]
fn is_cold_or_growth_callee(
    module: &Module,
    fid: FuncId,
    cold_or_noreturn: &FxHashSet<FuncId>,
) -> bool {
    if cold_or_noreturn.contains(&fid) {
        return true;
    }
    let Some(name) = module.func_name(fid) else {
        return false;
    };
    // Never classify general heap allocation (`__rust_alloc`, `__rust_alloc_zeroed`, `malloc`,
    // `calloc`, `RawVec::allocate`) as cold: hot loops construct `Vec`s that `HeapOptPass`
    // hoists or stack-promotes. Match only explicit reallocation/growth slow-path helpers and
    // allocation failure/overflow traps.
    if name.contains("handle_alloc_error") || name.contains("capacity_overflow") {
        return true;
    }
    if name.contains("grow_one")
        || name.contains("grow_amortized")
        || name.contains("grow_exact")
        || name.contains("finish_grow")
        || name.contains("do_reserve_and_handle")
        || name.contains("reserve_for_push")
        || name.contains("push_slow")
    {
        return true;
    }
    let is_raw_vec = name.contains("RawVec") || name.contains("raw_vec");
    if is_raw_vec && name.contains("grow") {
        return true;
    }
    let is_vec = name.contains("3Vec") || name.contains("Vec<") || name.contains("vec::");
    is_vec && (name.contains("grow") || name.contains("push_slow"))
}

/// How an outlined region exits back to (or returns from) the caller.
#[derive(Clone, Debug)]
enum ExitMode {
    /// Region ends in `Return` (and optionally `Unreachable`/`Trap`) with no CFG edge to outside.
    TailReturn,
    /// Region has no outside CFG edge and no `Return` (ends only in `Unreachable`/`Trap` or loop).
    NoReturn,
    /// Region exits exclusively to a single outside continuation block `merge_bb`.
    SingleExit {
        merge_bb: BlockId,
        /// Optional single live-out return type & per-exit-block values feeding `merge_bb` `Phi`s.
        live_out: Option<LiveOutSpec>,
        /// For every `Phi` instruction in `merge_bb`, how its `R`-incoming edges rewrite to `tramp_bb`.
        phi_updates: Vec<(InstId, PhiMergeAction)>,
    },
}

#[derive(Clone, Debug)]
struct LiveOutSpec {
    ty: TypeId,
    /// Map from exiting block `u ∈ R` to the `ValueId` returned by `u`.
    exit_vals: FxHashMap<BlockId, ValueId>,
}

#[derive(Clone, Debug)]
enum PhiMergeAction {
    /// All exiting edges from `R` carried the same value defined outside `R`.
    PassThrough(ValueId),
    /// Uses the single scalar/ptr return value produced by calling the outlined helper.
    UseCallResult,
}

/// Complete, verified outlining plan for one dominated single-entry region `R`.
#[derive(Clone, Debug)]
struct SplitPlan {
    entry_bb: BlockId,
    /// Blocks in `R` ordered in RPO (with `entry_bb` at index `0`).
    region_blocks: Vec<BlockId>,
    /// Dense membership bitmap (`in_region[bb.index()]`).
    in_region: Vec<bool>,
    /// Outside predecessors of `entry_bb` whose terminators will redirect to `tramp_bb`.
    outside_preds: Vec<BlockId>,
    /// Ordered live-in SSA values passed as arguments to the outlined helper.
    live_in: Vec<ValueId>,
    /// Values defined outside `R` that are rematerialized in `helper`'s `bb0`
    /// (`Const*`, `AddrOfGlobal`, and `R`-local `AddrOfSlot`).
    remat_vals: Vec<ValueId>,
    /// `StackSlot`s exclusively used inside `R`, cloned locally into the outlined helper.
    r_local_slots: Vec<SlotId>,
    /// Exit transfer mode (`TailReturn`, `NoReturn`, or `SingleExit`).
    exit_mode: ExitMode,
    /// Shared void-return tail exit blocks cloned into the outlined `TailReturn` helper.
    cloned_tail_exits: Vec<BlockId>,
    /// `true` iff `R` is genuinely cold (explicit `ColdTierMap::Cold`, `block.cold`,
    /// `branch_weights < 1:10`, or unconditionally hits a cold/noreturn/growth slow-path callee).
    /// Heuristic fallback splits keep `is_cold = false` so `helper` gets `no_inline = true`
    /// without poisoning its own loops as `Tier::Cold`.
    is_cold: bool,
    /// Ranking score (higher is better; prefers larger net savings & explicitly cold regions).
    score: usize,
}

/// Precomputed per-function O(B + I) tables enabling fast candidate evaluation.
struct FnPrecomp {
    caller_live_insts: usize,
    cfg: CfgInfo,
    dom: DomTree,
    loops: LoopForest,
    cold_tiers: ColdTierMap,
    escape_info: EscapeAndOrigins,
    /// Defining block of each `ValueId` (`BlockId::INVALID` for params/unlinked).
    val_def_block: Vec<BlockId>,
    /// Per-slot deduplicated list of blocks containing any non-`AddrOfSlot` touch of that slot
    /// (`LifetimeStart`, `LifetimeEnd`, or any instruction using a value derived from the slot).
    slot_touch_blocks: Vec<Vec<BlockId>>,
    /// Per-slot list of blocks whose VERY FIRST non-`AddrOfSlot` touch of that slot is
    /// `Opcode::LifetimeStart`. Used to prove loop-local slots have a dominating `LifetimeStart`
    /// before any read/write in `R`.
    slot_ls_first_blocks: Vec<Vec<BlockId>>,
    /// Per-slot deduplicated list of blocks containing a non-constant (dynamic) `PtrOffset`
    /// on a pointer derived from that slot (meaning `SroaMem2RegPass` cannot scalarize it).
    slot_dyn_offset_blocks: Vec<Vec<BlockId>>,
    /// Per-block flag: block directly calls a cold/noreturn/growth slow-path callee.
    block_has_cold_call: Vec<bool>,
    /// Values used in unreachable blocks (empty when all blocks are reachable).
    unreachable_used_vals: FxHashSet<ValueId>,
    /// Bottom-up dominator-subtree aggregates (indexed by `BlockId::index()`).
    subtree_insts: Vec<usize>,
    subtree_substantive: Vec<usize>,
    subtree_has_forbidden: Vec<bool>,
    subtree_call_blocks: Vec<u32>,
    subtree_has_cold_call: Vec<bool>,
    subtree_has_return: Vec<bool>,
    subtree_max_loop_depth: Vec<u16>,
}

impl FnPrecomp {
    fn compute(
        module: &Module,
        func: &Function,
        cold_or_noreturn: &FxHashSet<FuncId>,
        effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    ) -> Option<Self> {
        let n_blocks = func.blocks.len();
        if n_blocks < MIN_CALLER_BLOCKS {
            return None;
        }

        let cfg = CfgInfo::compute(func);
        let dom = DomTree::compute(func, &cfg);
        let pdom = PostDomTree::compute(func, &cfg);
        let loops = LoopForest::compute(func, &cfg, &dom);
        let cold_tiers = ColdTierMap::compute_with_cold_set(
            func,
            Some(module),
            Some(cold_or_noreturn),
            &cfg,
            &pdom,
            &loops,
        );
        let escape_info = compute_escape_map_and_origins(func, effects);

        let mut caller_live_insts = 0usize;
        let mut block_insts = vec![0usize; n_blocks];
        let mut block_substantive = vec![0usize; n_blocks];
        let mut block_has_forbidden = vec![false; n_blocks];
        let mut block_call_blocks = vec![0u32; n_blocks];
        let mut block_has_cold_call = vec![false; n_blocks];
        let mut block_ends_return = vec![false; n_blocks];
        let mut val_def_block = vec![BlockId::INVALID; func.values.len()];

        let n_slots = func.slots.len();
        let mut slot_touch_blocks: Vec<Vec<BlockId>> = vec![Vec::new(); n_slots];
        let mut slot_last_bb: Vec<BlockId> = vec![BlockId::INVALID; n_slots];
        let mut slot_ls_first_blocks: Vec<Vec<BlockId>> = vec![Vec::new(); n_slots];
        let mut slot_dyn_offset_blocks: Vec<Vec<BlockId>> = vec![Vec::new(); n_slots];
        let mut slot_dyn_off_last_bb: Vec<BlockId> = vec![BlockId::INVALID; n_slots];

        let has_unreachable = cfg.rpo().len() < n_blocks;
        let mut unreachable_used_vals: FxHashSet<ValueId> = FxHashSet::default();

        for bi in 0..n_blocks {
            let bb = BlockId::from_usize(bi);
            let is_reach = cfg.is_reachable(bb);
            for iid in func.block_insts(bb) {
                caller_live_insts += 1;
                block_insts[bi] += 1;
                let inst = func.insts[iid.index()];
                if inst.result.is_valid() && inst.result.index() < val_def_block.len() {
                    val_def_block[inst.result.index()] = bb;
                }
                if !matches!(
                    inst.op,
                    Opcode::ConstInt
                        | Opcode::ConstFloat
                        | Opcode::ConstZero
                        | Opcode::ConstUndef
                        | Opcode::ConstPoison
                        | Opcode::ConstVec
                        | Opcode::LifetimeStart
                        | Opcode::LifetimeEnd
                ) {
                    block_substantive[bi] += 1;
                }
                if is_eh_opcode(inst.op) || matches!(inst.op, Opcode::TailCall | Opcode::InlineAsm | Opcode::InlineAsmBr)
                {
                    block_has_forbidden[bi] = true;
                }
                if matches!(inst.op, Opcode::Call | Opcode::IndirectCall | Opcode::Invoke) {
                    block_call_blocks[bi] = 1;
                    if let Some(cd) = func.aux_calls.get(inst.aux as usize) {
                        if cd.funclet.is_some() {
                            block_has_forbidden[bi] = true;
                        }
                        if inst.op == Opcode::Call
                            && let CallTarget::Direct(callee) = cd.target
                            && is_cold_or_growth_callee(module, callee, cold_or_noreturn)
                        {
                            block_has_cold_call[bi] = true;
                        }
                    }
                }
                if n_slots > 0 {
                    match inst.op {
                        Opcode::LifetimeStart => {
                            if let Some(&raw_s) = func.inst_raw_operands(&inst).first() {
                                let si = SlotId::new(raw_s).index();
                                if si < n_slots && slot_last_bb[si] != bb {
                                    slot_last_bb[si] = bb;
                                    slot_touch_blocks[si].push(bb);
                                    // Very first touch of `slot` in `bb` is `LifetimeStart`.
                                    slot_ls_first_blocks[si].push(bb);
                                }
                            }
                        }
                        Opcode::LifetimeEnd => {
                            if let Some(&raw_s) = func.inst_raw_operands(&inst).first() {
                                let si = SlotId::new(raw_s).index();
                                if si < n_slots && slot_last_bb[si] != bb {
                                    slot_last_bb[si] = bb;
                                    slot_touch_blocks[si].push(bb);
                                }
                            }
                        }
                        Opcode::AddrOfSlot => {
                            // `AddrOfSlot` itself does not touch memory or prevent `R`-locality;
                            // any instruction using its result will record `bb` below.
                        }
                        _ => {
                            if inst.op == Opcode::PtrOffset {
                                let ops = func.inst_raw_operands(&inst);
                                if ops.len() >= 2 {
                                    let base = ValueId::new(ops[0]);
                                    let off = ValueId::new(ops[1]);
                                    let is_const_off = off.is_valid()
                                        && off.index() < func.values.len()
                                        && !func.values[off.index()]
                                            .flags
                                            .contains(ValueFlags::IS_PARAM)
                                        && matches!(
                                            func.insts[func.values[off.index()].def as usize].op,
                                            Opcode::ConstInt | Opcode::ConstZero
                                        );
                                    if !is_const_off && base.is_valid() {
                                        escape_info.val_slots.for_each_slot(base.index(), |slot| {
                                            let si = slot.index();
                                            if si < n_slots && slot_dyn_off_last_bb[si] != bb {
                                                slot_dyn_off_last_bb[si] = bb;
                                                slot_dyn_offset_blocks[si].push(bb);
                                            }
                                        });
                                    }
                                }
                            }
                            for_each_inst_value_use(func, &inst, |v| {
                                if v.is_valid() {
                                    escape_info.val_slots.for_each_slot(v.index(), |slot| {
                                        let si = slot.index();
                                        if si < n_slots && slot_last_bb[si] != bb {
                                            slot_last_bb[si] = bb;
                                            slot_touch_blocks[si].push(bb);
                                        }
                                    });
                                }
                            });
                        }
                    }
                }
                if has_unreachable && !is_reach {
                    for_each_inst_value_use(func, &inst, |v| {
                        if v.is_valid() {
                            unreachable_used_vals.insert(v);
                        }
                    });
                }
            }
            let last = func.blocks[bi].last_inst;
            if last.is_valid() && func.insts[last.index()].op == Opcode::Return {
                block_ends_return[bi] = true;
            }
        }

        let min_caller_insts = if func.pgo_entry_count.is_some() {
            20
        } else {
            MIN_CALLER_LIVE_INSTS
        };
        if caller_live_insts < min_caller_insts {
            return None;
        }

        // Bottom-up dominator-subtree aggregation in reverse RPO (O(B)).
        let mut subtree_insts = block_insts;
        let mut subtree_substantive = block_substantive;
        let mut subtree_has_forbidden = block_has_forbidden;
        let mut subtree_call_blocks = block_call_blocks;
        let mut subtree_has_cold_call = block_has_cold_call.clone();
        let mut subtree_has_return = block_ends_return;
        let mut subtree_max_loop_depth: Vec<u16> = (0..n_blocks)
            .map(|bi| loops.loop_depth(BlockId::from_usize(bi)))
            .collect();

        for &bb in cfg.rpo().iter().rev() {
            let bi = bb.index();
            for &child in dom.children(bb) {
                let ci = child.index();
                subtree_insts[bi] = subtree_insts[bi].saturating_add(subtree_insts[ci]);
                subtree_substantive[bi] =
                    subtree_substantive[bi].saturating_add(subtree_substantive[ci]);
                subtree_has_forbidden[bi] |= subtree_has_forbidden[ci];
                subtree_call_blocks[bi] = subtree_call_blocks[bi].saturating_add(subtree_call_blocks[ci]);
                subtree_has_cold_call[bi] |= subtree_has_cold_call[ci];
                subtree_has_return[bi] |= subtree_has_return[ci];
                subtree_max_loop_depth[bi] =
                    subtree_max_loop_depth[bi].max(subtree_max_loop_depth[ci]);
            }
        }

        Some(Self {
            caller_live_insts,
            cfg,
            dom,
            loops,
            cold_tiers,
            escape_info,
            val_def_block,
            slot_touch_blocks,
            slot_ls_first_blocks,
            slot_dyn_offset_blocks,
            block_has_cold_call,
            unreachable_used_vals,
            subtree_insts,
            subtree_substantive,
            subtree_has_forbidden,
            subtree_call_blocks,
            subtree_has_cold_call,
            subtree_has_return,
            subtree_max_loop_depth,
        })
    }
}

/// Evaluates all candidate branch/switch target subregions in `caller_id` and returns
/// the highest-scoring legal [`SplitPlan`], if any.
fn select_best_split_candidate(
    module: &Module,
    caller_id: FuncId,
    cold_or_noreturn: &FxHashSet<FuncId>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) -> Option<SplitPlan> {
    let func = module.defined_func(caller_id)?;
    let pre = FnPrecomp::compute(module, func, cold_or_noreturn, effects)?;

    // Collect distinct candidate `entry_bb` targets of reachable `Branch` / `Switch` blocks.
    let n_blocks = func.blocks.len();
    let mut seen_entry = vec![false; n_blocks];
    let mut entries: Vec<BlockId> = Vec::new();
    for &pred in pre.cfg.rpo() {
        let last = func.blocks[pred.index()].last_inst;
        if last.is_invalid() {
            continue;
        }
        let term = func.insts[last.index()];
        match term.op {
            Opcode::Branch => {
                let ops = func.inst_raw_operands(&term);
                if ops.len() >= 3 {
                    let t = BlockId::new(ops[1]);
                    let e = BlockId::new(ops[2]);
                    if t != e {
                        for cand in [t, e] {
                            if cand.is_valid()
                                && cand != BlockId::new(0)
                                && cand.index() < n_blocks
                                && pre.cfg.is_reachable(cand)
                                && !seen_entry[cand.index()]
                            {
                                seen_entry[cand.index()] = true;
                                entries.push(cand);
                            }
                        }
                    }
                }
            }
            Opcode::Switch => {
                let succs = pre.cfg.succs(pred);
                if succs.len() >= 2 {
                    for &cand in succs {
                        if cand.is_valid()
                            && cand != BlockId::new(0)
                            && cand.index() < n_blocks
                            && pre.cfg.is_reachable(cand)
                            && !seen_entry[cand.index()]
                        {
                            seen_entry[cand.index()] = true;
                            entries.push(cand);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    let mut best: Option<SplitPlan> = None;
    for entry_bb in entries {
        if let Some(plan) = evaluate_candidate(func, &pre, entry_bb)
            && best.as_ref().is_none_or(|b| plan.score > b.score)
        {
            best = Some(plan);
        }
    }
    best
}

/// Returns `Some((edge_weight, other_weight))` if `pred` terminates in a non-degenerate
/// `Branch` with `branch_weights` attached and `target` is one of its two successors.
fn branch_weight_for_edge(func: &Function, pred: BlockId, target: BlockId) -> Option<(u64, u64)> {
    let (tw, fw) = func.branch_weight(pred)?;
    let last = func.blocks[pred.index()].last_inst;
    if last.is_invalid() {
        return None;
    }
    let term = func.insts[last.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let ops = func.inst_raw_operands(&term);
    if ops.len() < 3 {
        return None;
    }
    let then_bb = BlockId::new(ops[1]);
    let else_bb = BlockId::new(ops[2]);
    if then_bb == else_bb {
        return None;
    }
    if then_bb == target {
        Some((u64::from(tw), u64::from(fw)))
    } else if else_bb == target {
        Some((u64::from(fw), u64::from(tw)))
    } else {
        None
    }
}

/// Returns `true` when `pred` enters `target` because a value is not all ones.
///
/// All ones is a marker that ordinary values never hold (a dangling `rc::Weak`, "not found"),
/// so the arm for every other value is the usual path.
fn is_not_all_ones_edge(func: &Function, pred: BlockId, target: BlockId) -> bool {
    let term = func.insts[func.blocks[pred.index()].last_inst.index()];
    if term.op != Opcode::Branch {
        return false;
    }
    let ops = func.inst_raw_operands(&term);
    let (then_bb, else_bb) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
    if then_bb == else_bb {
        return false;
    }
    let Some(cmp) = func
        .value_meta(ValueId::new(ops[0]))
        .filter(|meta| !meta.flags.contains(ValueFlags::IS_PARAM))
        .and_then(|meta| func.insts.get(meta.def as usize))
    else {
        return false;
    };
    let usual = match (cmp.op, ICmpPred::from_u16(cmp.aux)) {
        (Opcode::ICmp, Some(ICmpPred::Ne)) => then_bb,
        (Opcode::ICmp, Some(ICmpPred::Eq)) => else_bb,
        _ => return false,
    };
    usual == target
        && func.inst_raw_operands(cmp).iter().take(2).any(|&operand| {
            const_int_of(func, ValueId::new(operand))
                .is_some_and(|(value, bits)| bits == 64 && value as u64 == u64::MAX)
        })
}

/// Evaluates whether the dominated single-entry region `R = D(entry_bb)` is profitable
/// and 100% safe to outline.
fn evaluate_candidate(func: &Function, pre: &FnPrecomp, entry_bb: BlockId) -> Option<SplitPlan> {
    let ei = entry_bb.index();
    let region_insts = pre.subtree_insts[ei];
    let region_substantive = pre.subtree_substantive[ei];

    // O(1) fast rejections using precomputed dominator-subtree summaries.
    let enables_leaf = pre.subtree_call_blocks[ei] > 0
        && pre.subtree_call_blocks[ei] == pre.subtree_call_blocks[0];
    let (min_insts, min_sub, _) = super::hot_split_sig::cold_region_thresholds(enables_leaf);
    if region_insts < min_insts || region_substantive < min_sub || pre.subtree_has_forbidden[ei] {
        return None;
    }

    // Collect `R = D(entry_bb)` via iterative walk of `dom.children` (O(|R|)).
    let n_blocks = func.blocks.len();
    let mut in_region = vec![false; n_blocks];
    let mut region_blocks: Vec<BlockId> = Vec::new();
    let mut stack = vec![entry_bb];
    while let Some(b) = stack.pop() {
        let bi = b.index();
        if !in_region[bi] {
            in_region[bi] = true;
            region_blocks.push(b);
            for &ch in pre.dom.children(b) {
                stack.push(ch);
            }
        }
    }

    // Order `region_blocks` deterministically in RPO (`entry_bb` is always first).
    region_blocks.sort_by_key(|&b| pre.cfg.rpo_index(b).unwrap_or(usize::MAX));
    debug_assert_eq!(region_blocks.first().copied(), Some(entry_bb));

    // Verify predecessors:
    // - Every `b ∈ R \ {entry_bb}` must have ALL predecessors (even unreachable ones) in `R`.
    // - Every predecessor of `entry_bb` must be reachable; outside preds are collected.
    let mut outside_preds: Vec<BlockId> = Vec::new();
    for &b in &region_blocks {
        for &p in pre.cfg.preds(b) {
            if !pre.cfg.is_reachable(p) {
                return None;
            }
            if !in_region[p.index()] {
                if b != entry_bb {
                    return None;
                }
                outside_preds.push(p);
            }
        }
    }
    if outside_preds.is_empty() {
        return None;
    }

    // If `entry_bb` has multiple outside preds, disallow `Phi`s in `entry_bb` (since all
    // outside preds will redirect to a single trampoline block and `helper_bb0`).
    let entry_has_phi = func
        .blocks[ei]
        .first_inst
        .is_valid()
        && func.insts[func.blocks[ei].first_inst.index()].op == Opcode::Phi;
    if outside_preds.len() > 1 && entry_has_phi {
        return None;
    }

    // Every outside predecessor must be a non-degenerate `Branch` or `Switch` (so `R` is
    // genuinely conditional, not an unconditional continuation block).
    for &p in &outside_preds {
        let last = func.blocks[p.index()].last_inst;
        if last.is_invalid() {
            return None;
        }
        let term = func.insts[last.index()];
        match term.op {
            Opcode::Branch => {
                let ops = func.inst_raw_operands(&term);
                if ops.len() < 3 || ops[1] == ops[2] {
                    return None;
                }
            }
            Opcode::Switch => {
                if pre.cfg.succs(p).len() < 2 {
                    return None;
                }
            }
            _ => return None,
        }
    }

    // Compute outside exit targets `exits(R)` and exiting blocks inside `R`.
    let mut exits: Vec<BlockId> = Vec::new();
    let mut exit_bbs: Vec<BlockId> = Vec::new();
    for &b in &region_blocks {
        let mut is_exiting = false;
        for &s in pre.cfg.succs(b) {
            if !in_region[s.index()] {
                is_exiting = true;
                if !exits.contains(&s) {
                    exits.push(s);
                }
            }
        }
        if is_exiting {
            exit_bbs.push(b);
        }
    }
    let (merge_bb, has_return, cloned_tail_exits) = if exits.len() > 1 {
        if exits.len() <= 3
            && !pre.subtree_has_return[ei]
            && func.sig.returns.is_empty()
            && exits.iter().all(|&ex| super::hot_split_sig::is_clonable_void_ret_tail(func, ex, &in_region))
        {
            (None, true, exits)
        } else {
            return None;
        }
    } else if exits.len() == 1
        && !pre.subtree_has_return[ei]
        && func.sig.returns.is_empty()
        && !super::hot_split_sig::is_trivial_void_ret_merge(func, exits[0])
        && super::hot_split_sig::is_clonable_void_ret_tail(func, exits[0], &in_region)
    {
        (None, true, exits)
    } else {
        (exits.first().copied(), pre.subtree_has_return[ei], Vec::new())
    };
    if merge_bb.is_some() && has_return { return None; }
    if merge_bb.is_none() && has_return
        && (func.sig.call_result_type().is_none() || !func.sig.returns.iter().all(|&ty| is_abi_safe_type(ty)))
    {
        return None;
    }

    // Check coldness & profitability criteria (100% general-purpose).
    let extra_tramp_insts = if merge_bb.is_none() && has_return && func.sig.returns.len() >= 2 {
        func.sig.returns.len()
    } else {
        0
    };
    let trampoline_cost = 2 + extra_tramp_insts;
    let merge_is_void_ret = merge_bb.is_some_and(|m| super::hot_split_sig::is_pure_void_return_block(func, m));
    let leaf_tail = enables_leaf && ((merge_bb.is_none() && has_return) || merge_is_void_ret);
    let (req_insts, req_sub, req_saved) = super::hot_split_sig::cold_region_thresholds(leaf_tail);
    let net_saved = region_insts.saturating_sub(trampoline_cost);
    if region_insts < req_insts || region_substantive < req_sub || net_saved < req_saved {
        return None;
    }

    let pred_max_loop_depth = outside_preds
        .iter()
        .map(|&p| pre.loops.loop_depth(p))
        .max()
        .unwrap_or(0);

    let cold_class = classify_cold_or_heavy(
        func, pre, entry_bb, &outside_preds, &in_region, merge_bb,
        pred_max_loop_depth, region_insts, net_saved, leaf_tail, has_return,
    )?;

    // Analyze `merge_bb` `Phi` nodes and live-out values (for `SingleExit`).
    let exit_mode = if let Some(mbb) = merge_bb {
        analyze_single_exit_phis(func, pre, mbb, &in_region, &exit_bbs)?
    } else if has_return {
        ExitMode::TailReturn
    } else {
        ExitMode::NoReturn
    };

    // Guard against unreachable blocks referencing values defined inside `R`.
    if !pre.unreachable_used_vals.is_empty() {
        for &b in &region_blocks {
            for iid in func.block_insts(b) {
                let res = func.insts[iid.index()].result;
                if res.is_valid() && pre.unreachable_used_vals.contains(&res) {
                    return None;
                }
            }
        }
    }

    let (live_in, remat_vals, r_local_slots) = analyze_live_in_and_slots(
        func, pre, &region_blocks, &in_region, pred_max_loop_depth, &exit_mode, &cloned_tail_exits,
    )?;
    if live_in.len() > MAX_LIVE_IN { return None; }
    // Keep inlinable helpers from heuristically escaping `&Struct` params into `no_inline` splits
    // (tail-return SRet splits stay allowed: `tramp_bb` is cold and lowers to a sibling tail call).
    if !cold_class.is_cold && pre.caller_live_insts <= 1200
        && !(matches!(exit_mode, ExitMode::TailReturn) && func.sig.sret_index().is_some())
        && live_in.iter().any(|&v| func.value_meta(v).is_some_and(|m| m.flags.contains(ValueFlags::IS_PARAM) && m.ty == TypeId::PTR))
    {
        return None;
    }
    let score = net_saved.saturating_mul(4) + cold_class.bonus;

    Some(SplitPlan {
        entry_bb,
        region_blocks,
        in_region,
        outside_preds,
        live_in,
        remat_vals,
        r_local_slots,
        exit_mode,
        cloned_tail_exits,
        is_cold: cold_class.is_cold,
        score,
    })
}

/// Classification outcome from [`classify_cold_or_heavy`].
#[derive(Copy, Clone, Debug)]
struct ColdClassification {
    /// Priority bonus added to the split ranking score.
    bonus: usize,
    /// `true` iff `R` is genuinely cold (explicit `ColdTierMap::Cold`, `block.cold`,
    /// `branch_weights < 1:10`, or unconditionally hits a cold/noreturn/growth slow-path callee).
    is_cold: bool,
}

/// Returns `true` iff every normal (non-trapping) path through `R` from `entry_bb`
/// must execute at least one block with `block_has_cold_call` (e.g. `RawVec::grow*`,
/// `handle_alloc_error`, `meta.cold`, or `noreturn` callee).
///
/// Prevents hot loops containing cold bounds-check `panic_bounds_check` sub-blocks
/// from falsely qualifying as cold/growth regions.
fn region_always_hits_cold_call(
    func: &Function,
    pre: &FnPrecomp,
    entry_bb: BlockId,
    in_region: &[bool],
) -> bool {
    if !pre.subtree_has_cold_call[entry_bb.index()] {
        return false;
    }
    let mut visited = vec![false; func.blocks.len()];
    let mut stack = vec![entry_bb];
    let mut saw_cold_call = false;
    while let Some(b) = stack.pop() {
        let bi = b.index();
        if visited[bi] {
            continue;
        }
        visited[bi] = true;
        if pre.block_has_cold_call[bi] {
            saw_cold_call = true;
            // This path has executed a cold/growth call; no need to walk past it.
            continue;
        }
        let last = func.blocks[bi].last_inst;
        if last.is_valid() {
            match func.insts[last.index()].op {
                Opcode::Return => return false,
                Opcode::Unreachable | Opcode::Trap => continue,
                _ => {}
            }
        }
        for &s in pre.cfg.succs(b) {
            if !in_region[s.index()] {
                return false;
            }
            if !visited[s.index()] {
                stack.push(s);
            }
        }
    }
    saw_cold_call
}

/// Returns `true` if `sib` (a sibling successor of conditional branch/switch `pred`)
/// is a trivial bypass (`merge_bb`, loop `break`/`continue`/`return`, or tiny `< 6`
/// substantive-instruction trampoline block).
fn is_trivial_bypass_sibling(
    pre: &FnPrecomp,
    pred: BlockId,
    sib: BlockId,
    merge_bb: Option<BlockId>,
) -> bool {
    if Some(sib) == merge_bb {
        return true;
    }
    if let Some(pred_lid) = pre.loops.block_loop[pred.index()] {
        // Exiting `pred`'s loop (`break` / `return`) or jumping straight to loop header (`continue`).
        if pre.loops.block_loop[sib.index()] != Some(pred_lid) {
            return true;
        }
        if sib == pre.loops.loops[pred_lid.index()].header {
            return true;
        }
    }
    pre.subtree_substantive[sib.index()] < MIN_REGION_SUBSTANTIVE_INSTS
}

/// Classifies whether `R` qualifies as cold/heavy under criteria (a), (b), or (c) while
/// protecting hot fast paths, hot loop bodies, loop-bypass guards (`if i == j { continue; }`),
/// and main loops after trivial guards.
#[allow(clippy::too_many_arguments)]
fn classify_cold_or_heavy(
    func: &Function,
    pre: &FnPrecomp,
    entry_bb: BlockId,
    outside_preds: &[BlockId],
    in_region: &[bool],
    merge_bb: Option<BlockId>,
    pred_max_loop_depth: u16,
    region_insts: usize,
    net_saved: usize,
    leaf_tail: bool,
    has_return: bool,
) -> Option<ColdClassification> {
    let ei = entry_bb.index();

    // Ironclad guard 1: never outline a branch target explicitly weighted as the LIKELY arm.
    for &p in outside_preds {
        if let Some((ew, ow)) = branch_weight_for_edge(func, p, entry_bb)
            && ew > ow
        {
            return None;
        }
    }

    if outside_preds
        .iter()
        .any(|&p| is_not_all_ones_edge(func, p, entry_bb))
    {
        return None;
    }

    // Ironclad guard 2: never outline a natural loop's own body edge from its loop header
    // (where `pred == L.header`, `entry_bb ∈ L`, and the sibling is outside `L`).
    if outside_preds.len() == 1 {
        let p = outside_preds[0];
        if let Some(lid) = pre.loops.block_loop[p.index()]
            && pre.loops.loops[lid.index()].header == p
            && pre.loops.block_loop[ei] == Some(lid)
        {
            let term = func.insts[func.blocks[p.index()].last_inst.index()];
            if term.op == Opcode::Branch {
                let ops = func.inst_raw_operands(&term);
                let sib = if BlockId::new(ops[1]) == entry_bb {
                    BlockId::new(ops[2])
                } else {
                    BlockId::new(ops[1])
                };
                if pre.loops.block_loop[sib.index()] != Some(lid) {
                    return None;
                }
            }
        }
    }

    // Inspect controlling branch sibling (when `outside_preds` is a single `Branch`).
    let single_branch_sibling: Option<BlockId> = if outside_preds.len() == 1 {
        let p = outside_preds[0];
        let term = func.insts[func.blocks[p.index()].last_inst.index()];
        if term.op == Opcode::Branch {
            let ops = func.inst_raw_operands(&term);
            let t = BlockId::new(ops[1]);
            let e = BlockId::new(ops[2]);
            Some(if t == entry_bb { e } else { t })
        } else {
            None
        }
    } else {
        None
    };

    let entry_is_tier_cold =
        pre.cold_tiers.tier(entry_bb) == Tier::Cold || func.blocks[ei].cold;

    // Ironclad guard 3: if the sibling arm of a 2-way branch is `Tier::Cold` (e.g. a panic
    // bounds-check arm or a previously outlined cold trampoline) and `entry_bb` is NOT cold,
    // then `entry_bb` is the HOT path!
    if let Some(sib) = single_branch_sibling {
        let sib_cold = pre.cold_tiers.tier(sib) == Tier::Cold || func.blocks[sib.index()].cold;
        if sib_cold && !entry_is_tier_cold {
            return None;
        }
    }

    // PGO-guided guard & criterion: NEVER outline a PGO-hot edge, and classify PGO-proven
    // cold edges (`0` count or `< 5%` of pred total) directly as Criterion (a) cold.
    if func.pgo_entry_count.is_some() && !func.pgo_edge_counts.is_empty() {
        let mut all_pgo_cold = !outside_preds.is_empty();
        for &p in outside_preds {
            let pred_total: u64 = func
                .pgo_edge_counts
                .iter()
                .filter(|&&(s, _, _)| s == p)
                .map(|&(_, _, c)| c)
                .fold(0u64, u64::saturating_add);
            if let Some(ec) = func.pgo_edge_count(p, entry_bb) {
                let is_cold_edge = pred_total > 0 && (ec == 0 || ec.saturating_mul(20) < pred_total);
                if ec >= crate::passes::pgo_util::PGO_HOT_BLOCK_THRESHOLD && !is_cold_edge {
                    return None;
                }
                if !is_cold_edge {
                    all_pgo_cold = false;
                }
            } else {
                all_pgo_cold = false;
            }
        }
        if all_pgo_cold {
            return Some(ColdClassification {
                bonus: 1200,
                is_cold: true,
            });
        }
    }

    // Criterion (a): explicitly cold via `ColdTierMap`, `block.cold`, or `branch_weights < 1:10`.
    let all_preds_unlikely_weight = outside_preds.iter().all(|&p| {
        branch_weight_for_edge(func, p, entry_bb)
            .is_some_and(|(ew, ow)| ew.saturating_mul(10) < ow)
    });
    if entry_is_tier_cold || all_preds_unlikely_weight {
        return Some(ColdClassification {
            bonus: 1000,
            is_cold: true,
        });
    }

    // Criterion (b1): every normal (non-trapping) path through loop-free `R` executes a cold/growth
    // callee (`RawVec::grow*`, `handle_alloc_error`). Never mark a loop cold via a post-loop `#[cold]` exit.
    let region_has_inner_loop = pre.subtree_max_loop_depth[ei] > pred_max_loop_depth;
    if !region_has_inner_loop && region_always_hits_cold_call(func, pre, entry_bb, in_region) {
        return Some(ColdClassification {
            bonus: 800,
            is_cold: true,
        });
    }
    let region_has_call_or_loop = pre.subtree_call_blocks[ei] > 0 || region_has_inner_loop;

    // Safe `Switch` default fallback: `>= 2` non-bypass case targets, and either `>= 4`
    // explicit cases or loop-free `default` at least 2x heavier than every fast case arm.
    let is_switch_default_safe = outside_preds.len() == 1 && {
        let p = outside_preds[0];
        let term = func.insts[func.blocks[p.index()].last_inst.index()];
        if term.op == Opcode::Switch && func.inst_raw_operands(&term).get(1).copied() == Some(entry_bb.raw())
            && let Some(sw) = func.aux_switches.get(term.aux as usize) && sw.cases.len() >= 2
        {
            let (mut non_bypass_cases, mut max_case_insts) = (Vec::new(), 0usize);
            for &(_, tgt) in &sw.cases {
                if tgt != entry_bb && !is_trivial_bypass_sibling(pre, p, tgt, merge_bb) && !non_bypass_cases.contains(&tgt) {
                    max_case_insts = max_case_insts.max(pre.subtree_insts[tgt.index()]);
                    non_bypass_cases.push(tgt);
                }
            }
            !region_has_inner_loop && non_bypass_cases.len() >= 2 && (sw.cases.len() >= 4 || max_case_insts.saturating_mul(2) <= region_insts)
        } else { false }
    };

    // Safe chained-`match` multi-predecessor fallback (e.g. `match (a, b) { (1,1) => f1, (1,2) => f2, _ => fb }`):
    // - Zero outside preds may have a trivial bypass sibling (excludes `if c1 || c2 { <hot loop> }`
    //   skipping straight to `continue`/`latch`).
    // - Must oppose either `>= 2` distinct non-pred non-bypass fast-path subtrees OR a fast-path
    //   subtree containing a real inner loop (excludes `if c1 || c2 { <hot loop> } else { small }`).
    let is_multi_pred_fallback_safe = outside_preds.len() >= 2 && {
        let mut any_bypass = false;
        let mut distinct_fast_sibs: Vec<BlockId> = Vec::new();
        let mut any_fast_sib_has_loop = false;
        for &p in outside_preds {
            for &s in pre.cfg.succs(p) {
                if s == entry_bb {
                    continue;
                }
                if is_trivial_bypass_sibling(pre, p, s, merge_bb) {
                    any_bypass = true;
                    break;
                }
                if !outside_preds.contains(&s) && !distinct_fast_sibs.contains(&s) {
                    if pre.subtree_max_loop_depth[s.index()] > pred_max_loop_depth {
                        any_fast_sib_has_loop = true;
                    }
                    distinct_fast_sibs.push(s);
                }
            }
            if any_bypass {
                break;
            }
        }
        !any_bypass && (distinct_fast_sibs.len() >= 2 || any_fast_sib_has_loop)
    };

    let (sib_is_bypass, sib_is_direct_merge, sib_insts, sib_has_inner_loop) =
        match single_branch_sibling {
            Some(sib) => {
                let p = outside_preds[0];
                let direct_merge = Some(sib) == merge_bb;
                let bypass = is_trivial_bypass_sibling(pre, p, sib, merge_bb);
                if bypass {
                    (true, direct_merge, 0usize, false)
                } else {
                    (
                        false,
                        false,
                        pre.subtree_insts[sib.index()],
                        pre.subtree_max_loop_depth[sib.index()] > pred_max_loop_depth,
                    )
                }
            }
            None => (false, false, usize::MAX, false),
        };

    // Protect main work/loops sitting after a trivial `< 4`-inst early-return guard
    // (e.g. `if slice.is_empty() { return 0; } for x in slice { ... }`).
    let sib_is_trivial_early_return = single_branch_sibling.is_some_and(|sib| {
        Some(sib) != merge_bb
            && pre.subtree_insts[sib.index()] < 4
            && pre.subtree_has_return[sib.index()]
    });
    if sib_is_trivial_early_return && merge_bb.is_none() {
        return None;
    }
    if leaf_tail && (is_switch_default_safe || is_multi_pred_fallback_safe) {
        return Some(ColdClassification { bonus: 700, is_cold: true });
    }
    if pred_max_loop_depth == 0 && super::hot_split_sig::is_post_loop_heavy_tail_fallback(func, &pre.cfg, &pre.dom, &pre.loops, outside_preds, entry_bb, merge_bb, has_return, region_insts, region_has_inner_loop, pre.subtree_call_blocks[ei] > 0, pre.subtree_call_blocks[ei] == pre.subtree_call_blocks[0], &pre.subtree_insts, &pre.subtree_max_loop_depth) {
        return Some(ColdClassification { bonus: 650, is_cold: !region_has_inner_loop });
    }
    // Criterion (b2): heavy loop/call fallback (`>= 24` insts) opposite lighter fast path(s).
    if region_insts >= HEAVY_FALLBACK_MIN_INSTS && region_has_call_or_loop {
        if pred_max_loop_depth > 0 {
            let strong_in_loop_fallback = is_multi_pred_fallback_safe || is_switch_default_safe || (!sib_is_bypass && single_branch_sibling.is_some() && sib_insts >= MIN_REGION_SUBSTANTIVE_INSTS && if region_has_inner_loop { sib_has_inner_loop && sib_insts.saturating_mul(2) <= region_insts } else { pre.subtree_call_blocks[ei] > 0 && region_insts >= 48 && sib_insts.saturating_mul(3) <= region_insts });
            if strong_in_loop_fallback { return Some(ColdClassification { bonus: 500, is_cold: false }); }
        } else {
            let outside_loop_fallback = is_multi_pred_fallback_safe || is_switch_default_safe || (region_insts >= 160 && ((sib_is_direct_merge && !region_has_inner_loop) || (!sib_is_bypass && single_branch_sibling.is_some() && sib_insts >= MIN_REGION_SUBSTANTIVE_INSTS && (!region_has_inner_loop || sib_has_inner_loop) && sib_insts.saturating_mul(8) <= region_insts)));
            if outside_loop_fallback { return Some(ColdClassification { bonus: 500, is_cold: false }); }
        }
    }

    // Criterion (c): heavy non-trivial branch arm (`>= 32` insts, saving `>= 20` net insts)
    // inside a large caller (`> 120` live insts), shrinking it toward/below `InlinePass` budgets.
    if pre.caller_live_insts > LARGE_CALLER_MIN_INSTS
        && region_insts >= LARGE_CALLER_REGION_MIN_INSTS
        && net_saved >= LARGE_CALLER_MIN_NET_SAVED
    {
        if pred_max_loop_depth > 0 {
            // Inside a loop: NEVER allow 1-sided loop-bypass guards (`!sib_is_bypass` gates ALL
            // single-pred in-loop splits, especially when `R` contains an inner loop!).
            let safe_in_loop = is_multi_pred_fallback_safe
                || is_switch_default_safe
                || (!sib_is_bypass
                    && single_branch_sibling.is_some()
                    && sib_insts >= MIN_REGION_SUBSTANTIVE_INSTS
                    && (!region_has_inner_loop || sib_has_inner_loop)
                    && sib_insts.saturating_mul(2) <= region_insts);
            if safe_in_loop {
                return Some(ColdClassification {
                    bonus: 200,
                    is_cold: false,
                });
            }
        } else {
            let safe_outside_loop = is_multi_pred_fallback_safe
                || is_switch_default_safe
                || (region_insts >= 160
                    && ((sib_is_direct_merge && !region_has_inner_loop)
                        || (!sib_is_bypass
                            && single_branch_sibling.is_some()
                            && sib_insts >= MIN_REGION_SUBSTANTIVE_INSTS
                            && (!region_has_inner_loop || sib_has_inner_loop)
                            && sib_insts.saturating_mul(8) <= region_insts)));
            if safe_outside_loop {
                return Some(ColdClassification {
                    bonus: 200,
                    is_cold: false,
                });
            }
        }
    }

    None
}

/// Analyzes all `Phi` nodes in `merge_bb` for a single-exit region `R`.
///
/// Supports `0` (void) or `1` scalar/ptr live-out value (sharing across multiple `Phi`s
/// if they have the exact same per-exit-block incoming values).
fn analyze_single_exit_phis(
    func: &Function,
    pre: &FnPrecomp,
    merge_bb: BlockId,
    in_region: &[bool],
    exit_bbs: &[BlockId],
) -> Option<ExitMode> {
    let mut phi_updates: Vec<(InstId, PhiMergeAction)> = Vec::new();
    let mut unique_live_out: Option<(TypeId, Vec<(BlockId, ValueId)>)> = None;

    let mut cur = func.blocks[merge_bb.index()].first_inst;
    while cur.is_valid() && func.insts[cur.index()].op == Opcode::Phi {
        let next = func.inst_links[cur.index()].next;
        let inst = func.insts[cur.index()];
        let phi_ty = func.value_type(inst.result)?;

        let mut pattern: Vec<(BlockId, ValueId)> = Vec::with_capacity(exit_bbs.len());
        func.for_each_phi_incoming(&inst, |pred, val| {
            if pred.is_valid() && pred.index() < in_region.len() && in_region[pred.index()] {
                pattern.push((pred, val));
            }
        });
        if pattern.len() != exit_bbs.len() {
            return None;
        }
        pattern.sort_by_key(|&(b, _)| b);

        // Check if every exit from `R` supplies the exact same value defined OUTSIDE `R`.
        let first_val = pattern[0].1;
        let first_def_bb = pre
            .val_def_block
            .get(first_val.index())
            .copied()
            .unwrap_or(BlockId::INVALID);
        let first_is_outside = first_def_bb.is_invalid() || !in_region[first_def_bb.index()];
        let all_same_outside =
            first_is_outside && pattern.iter().all(|&(_, v)| v == first_val);

        if all_same_outside {
            phi_updates.push((cur, PhiMergeAction::PassThrough(first_val)));
        } else {
            if !is_abi_safe_type(phi_ty) {
                return None;
            }
            match &unique_live_out {
                None => {
                    unique_live_out = Some((phi_ty, pattern));
                }
                Some((existing_ty, existing_pat)) => {
                    if *existing_ty != phi_ty || *existing_pat != pattern {
                        // More than 1 distinct live-out value: skip cleanly.
                        return None;
                    }
                }
            }
            phi_updates.push((cur, PhiMergeAction::UseCallResult));
        }

        cur = next;
    }

    let live_out = unique_live_out.map(|(ty, pat)| {
        let mut exit_vals = FxHashMap::default();
        for (b, v) in pat {
            exit_vals.insert(b, v);
        }
        LiveOutSpec { ty, exit_vals }
    });

    Some(ExitMode::SingleExit {
        merge_bb,
        live_out,
        phi_updates,
    })
}

/// Computes `live_in`, rematerializable values (`Const*`, `AddrOfGlobal`, `R`-local `AddrOfSlot`),
/// and `R`-local `StackSlot`s while enforcing:
/// 1. Soundness for loop-carried slots: when `pred_max_loop_depth > 0`, a slot is cloneable
///    into `helper`'s stack frame ONLY if it has a `LifetimeStart` inside `R` dominating every
///    touch of that slot in `R` (so cross-iteration state can never be destroyed!).
/// 2. Soundness for `GlobalEscape` slots in `SingleExit` regions: never clone a globally-escaped
///    slot without a `LifetimeEnd` inside `R` (prevents dangling pointers into `helper`'s frame).
/// 3. Preservation of `SroaMem2RegPass` / `HeapOptPass`: protect SROA-promotable shared `NoEscape`
///    slots (`size <= 64` with constant-only offsets outside `R`), while safely allowing shared
///    non-SROA-promotable slots (dynamic `PtrOffset` outside `R`, `size > 64`, or `ArgEscape`/
///    `GlobalEscape`) as `live_in` pointers into `caller`'s still-live stack frame.
fn analyze_live_in_and_slots(
    func: &Function,
    pre: &FnPrecomp,
    region_blocks: &[BlockId],
    in_region: &[bool],
    pred_max_loop_depth: u16,
    exit_mode: &ExitMode,
    cloned_tail_exits: &[BlockId],
) -> Option<(Vec<ValueId>, Vec<ValueId>, Vec<SlotId>)> {
    let n_slots = func.slots.len();
    let is_single_exit = matches!(exit_mode, ExitMode::SingleExit { .. });

    // Helper: is `slot` soundly cloneable as an `R`-local slot inside `helper`'s stack frame?
    let is_slot_r_local = |slot: SlotId| -> bool {
        let si = slot.index();
        if si >= n_slots {
            return false;
        }
        if !pre.slot_touch_blocks[si]
            .iter()
            .all(|&bb| in_region[bb.index()])
        {
            return false;
        }
        // Soundness guard for loops: if `R` lies inside a loop (`pred_max_loop_depth > 0`),
        // cloning a slot without a dominating `LifetimeStart` inside `R` would destroy state
        // carried across iterations of the enclosing loop.
        if pred_max_loop_depth > 0 {
            let touches = &pre.slot_touch_blocks[si];
            let has_dom_lifetime_start = !touches.is_empty()
                && pre.slot_ls_first_blocks[si].iter().any(|&ls_bb| {
                    in_region[ls_bb.index()]
                        && touches.iter().all(|&tb| pre.dom.dominates(ls_bb, tb))
                });
            if !has_dom_lifetime_start {
                return false;
            }
        }
        // Soundness guard for `SingleExit`: never clone a globally-escaped slot into
        // `helper`'s stack frame — keep it in `caller`'s live frame so any stored pointer
        // stays valid after `helper` returns to `merge_bb`.
        !(is_single_exit && pre.escape_info.escapes[si] == EscapeKind::GlobalEscape)
    };

    let mut r_local_slots_set: FxHashSet<SlotId> = FxHashSet::default();
    let mut remat_set: FxHashSet<ValueId> = FxHashSet::default();
    let mut remat_vals: Vec<ValueId> = Vec::new();
    let mut live_in_set: FxHashSet<ValueId> = FxHashSet::default();
    let mut live_in: Vec<ValueId> = Vec::new();

    // Pass A: Validate direct stack-slot instructions inside `R` (`AddrOfSlot`,
    // `LifetimeStart`, `LifetimeEnd`) — only legal if the referenced slot is cloneable `R`-local.
    for &bb in region_blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd
            ) {
                let raw_s = *func.inst_raw_operands(&inst).first()?;
                let slot = SlotId::new(raw_s);
                if !is_slot_r_local(slot) {
                    return None;
                }
                r_local_slots_set.insert(slot);
            }
        }
    }

    // Pass B: Classify every external value `v` used inside `R` (either by an instruction in `R`
    // or returned on a `SingleExit` edge into `merge_bb`).
    let mut classify_external_val = |v: ValueId| -> bool {
        if !v.is_valid() || v.index() >= func.values.len() {
            return false;
        }
        let def_bb = pre.val_def_block[v.index()];
        if def_bb.is_valid() && in_region[def_bb.index()] {
            return true; // Defined inside `R`.
        }
        if remat_set.contains(&v) || live_in_set.contains(&v) {
            return true;
        }

        let meta = func.values[v.index()];
        if !meta.flags.contains(ValueFlags::IS_PARAM) {
            let def_inst = func.insts[meta.def as usize];
            if is_remat_const_or_global_op(def_inst.op) {
                remat_set.insert(v);
                remat_vals.push(v);
                return true;
            }
            if def_inst.op == Opcode::AddrOfSlot {
                let Some(&raw_s) = func.inst_raw_operands(&def_inst).first() else {
                    return false;
                };
                let slot = SlotId::new(raw_s);
                if is_slot_r_local(slot) {
                    // Clone this `R`-local slot directly into the outlined helper!
                    r_local_slots_set.insert(slot);
                    remat_set.insert(v);
                    remat_vals.push(v);
                    return true;
                }
            }
        }

        // Genuine live-in SSA argument: verify ABI-safe type and stack-slot safety.
        if !is_abi_safe_type(meta.ty) {
            return false;
        }
        if n_slots > 0 {
            let mut reject_slot = false;
            pre.escape_info.val_slots.for_each_slot(v.index(), |slot| {
                let si = slot.index();
                if si < n_slots {
                    // Never pass an external derived pointer to a slot that is also being
                    // cloned as `R`-local (would split caller vs helper storage).
                    if is_slot_r_local(slot) {
                        reject_slot = true;
                        return;
                    }
                    // Protect SROA/HeapOpt-promotable shared `NoEscape` slots (and loop-touched
                    // `ArgEscape` slots that post-split `InlinePass` can promote to `NoEscape`).
                    let protect_escape = pre.escape_info.escapes[si] == EscapeKind::NoEscape
                        || (pre.escape_info.escapes[si] == EscapeKind::ArgEscape
                            && pre.slot_touch_blocks[si]
                                .iter()
                                .any(|&bb| !in_region[bb.index()] && pre.loops.loop_depth(bb) > 0));
                    if protect_escape {
                        let non_sroa = func.slots[si].size > 64
                            || pre.slot_dyn_offset_blocks[si].iter().any(|&bb| !in_region[bb.index()]);
                        if !non_sroa { reject_slot = true; }
                    }
                }
            });
            if reject_slot {
                return false;
            }
        }

        live_in_set.insert(v);
        live_in.push(v);
        true
    };

    for &bb in region_blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            let mut ok = true;
            for_each_inst_value_use(func, &inst, |v| {
                if ok && !classify_external_val(v) {
                    ok = false;
                }
            });
            if !ok {
                return None;
            }
        }
    }

    if !cloned_tail_exits.is_empty()
        && !super::hot_split_sig::for_each_cloned_tail_use(func, cloned_tail_exits, in_region, &mut classify_external_val)
    {
        return None;
    }

    // If a `SingleExit` live-out `Phi` passes an external value on one of `R`'s exit edges,
    // the helper's synthesized `Return(v)` will read `v`, so classify it too.
    if let ExitMode::SingleExit {
        live_out: Some(spec),
        ..
    } = exit_mode
    {
        let mut exit_keys: Vec<BlockId> = spec.exit_vals.keys().copied().collect();
        exit_keys.sort_unstable();
        for k in exit_keys {
            let v = spec.exit_vals[&k];
            if !classify_external_val(v) {
                return None;
            }
        }
    }

    let mut r_local_slots: Vec<SlotId> = r_local_slots_set.into_iter().collect();
    r_local_slots.sort_unstable();

    Some((live_in, remat_vals, r_local_slots))
}

/// Snapshots existing `.__wz_cold_` symbol names in `module` so fresh helper names never collide.
pub(super) fn collect_cold_symbol_names(module: &Module) -> FxHashSet<String> {
    let mut used = FxHashSet::default();
    for f in &module.functions {
        if f.name.contains(".__wz_cold_") {
            used.insert(f.name.clone());
        }
    }
    for e in &module.extern_funcs {
        if e.name.contains(".__wz_cold_") {
            used.insert(e.name.clone());
        }
    }
    for a in &module.aliases {
        if a.name.contains(".__wz_cold_") {
            used.insert(a.name.clone());
        }
    }
    for d in &module.data_objects {
        if d.name.contains(".__wz_cold_") {
            used.insert(d.name.clone());
        }
    }
    used
}

/// Outlines `plan` into a new internal `cold`+`no_inline` helper function, rewires
/// `caller_id` through a single cold trampoline block, compacts dead blocks & aux tables,
/// and returns the new helper's [`FuncId`].
fn apply_split_plan(
    module: &mut Module,
    caller_id: FuncId,
    plan: &mut SplitPlan,
    used_names: &mut FxHashSet<String>,
) -> FuncId {
    let (fresh_name, helper_sig, helper_meta) = {
        let caller = module.defined_func(caller_id).unwrap();
        let base_name = caller.name.as_str();
        let mut split_idx = 0usize;
        let mut name = format!("{base_name}.__wz_cold_{split_idx}");
        while !used_names.insert(name.clone()) {
            split_idx += 1;
            name = format!("{base_name}.__wz_cold_{split_idx}");
        }
        let (void_ret_merge, live_out_ty) = match &plan.exit_mode {
            ExitMode::SingleExit { merge_bb, live_out, phi_updates } => (
                (live_out.is_none() && phi_updates.is_empty()).then_some(*merge_bb),
                live_out.as_ref().map(|s| s.ty),
            ),
            _ => (None, None),
        };
        let sig = super::hot_split_sig::build_helper_signature_and_order(
            caller,
            matches!(plan.exit_mode, ExitMode::TailReturn),
            void_ret_merge,
            live_out_ty,
            &mut plan.live_in,
        );
        let mut meta = FunctionMeta::new(caller.meta.target_features);
        meta.opt_level = caller.meta.opt_level;
        meta.calling_conv = CallingConv::Rust;
        meta.cold = plan.is_cold;
        meta.no_inline = true;
        meta.inline_hint = false;
        meta.always_inline = false;
        meta.personality = None;
        meta.linkage = Linkage::Internal;
        meta.visibility = Visibility::Default;
        meta.address_significant = false;
        meta.pin_identity = false;
        (name, sig, meta)
    };

    // 2. Build the outlined helper function body from `caller`.
    let (mut helper, helper_block_map, helper_bb0) = {
        let caller = module.defined_func(caller_id).unwrap();
        build_outlined_helper(caller, plan, &fresh_name, &helper_sig, &helper_meta)
    };

    // 3. Rewire `caller` to call `new_fid`, propagate scaled PGO counts into `helper` & `caller`,
    //    and register the helper in `module`.
    let new_fid = module.define_function(fresh_name, helper_sig.clone(), Some(helper_meta));
    helper.id = new_fid;
    {
        let caller = module.defined_func_mut(caller_id).unwrap();
        rewire_caller(
            caller,
            &mut helper,
            &helper_block_map,
            helper_bb0,
            plan,
            new_fid,
            &helper_sig,
        );
    }
    *module.defined_func_mut(new_fid).unwrap() = helper;

    debug_assert!(
        verify_function(module, caller_id).is_ok(),
        "hot-fast-path-split produced invalid caller {}: {:?}",
        caller_id,
        verify_function(module, caller_id)
    );
    debug_assert!(
        verify_function(module, new_fid).is_ok(),
        "hot-fast-path-split produced invalid helper {}: {:?}",
        new_fid,
        verify_function(module, new_fid)
    );

    new_fid
}

/// Constructs the complete outlined helper [`Function`] by cloning `plan.region_blocks`,
/// `R`-local slots, rematerialized constants/globals/slot-addrs, and remapping every
/// `ValueId`, `BlockId`, `SlotId`, and auxiliary table entry.
fn build_outlined_helper(
    caller: &Function,
    plan: &SplitPlan,
    name: &str,
    sig: &Signature,
    meta: &FunctionMeta,
) -> (Function, FxHashMap<BlockId, BlockId>, BlockId) {
    let mut helper = Function::new(FuncId::new(0), name.to_owned(), sig.clone(), meta.clone());

    // Dedicated entry block `bb0` (guaranteed 0 predecessors and 0 Phis).
    let helper_bb0 = helper.create_block();
    helper.blocks[helper_bb0.index()].cold = plan.is_cold;

    // Map each block in `R` to a fresh block in `helper`, preserving per-block coldness
    // for heuristic fallback splits so their own loops are NOT demoted to `Tier::Cold`.
    let mut block_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for &old_bb in &plan.region_blocks {
        let new_bb = helper.create_block();
        helper.blocks[new_bb.index()].cold = plan.is_cold || caller.blocks[old_bb.index()].cold;
        block_map.insert(old_bb, new_bb);
    }
    super::hot_split_sig::alloc_cloned_tail_blocks(caller, &mut helper, &plan.cloned_tail_exits, plan.is_cold, &mut block_map);

    // Clone `R`-local `StackSlot`s.
    let mut slot_map: FxHashMap<SlotId, SlotId> = FxHashMap::default();
    for &old_slot in &plan.r_local_slots {
        let new_slot = helper.create_slot(caller.slots[old_slot.index()].clone());
        slot_map.insert(old_slot, new_slot);
    }

    // Map live-in values to `helper.params`.
    let mut val_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for (idx, &old_v) in plan.live_in.iter().enumerate() {
        val_map.insert(old_v, helper.params[idx]);
    }

    // Rematerialize `Const*`, `AddrOfGlobal`, and `R`-local `AddrOfSlot` into `helper_bb0`.
    for &old_v in &plan.remat_vals {
        let old_meta = caller.values[old_v.index()];
        let old_inst = caller.insts[old_meta.def as usize];
        let next_iid = helper.insts.len() as u32;
        let new_flags = old_meta.flags.without(ValueFlags::IS_PARAM);
        let new_v = helper.alloc_value(next_iid, old_meta.ty, new_flags);

        let new_inst = match old_inst.op {
            Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstVec => {
                let cidx = helper.aux_consts.len() as u32;
                helper
                    .aux_consts
                    .push(caller.aux_consts[old_inst.ops_start as usize]);
                Inst {
                    op: old_inst.op,
                    flags: old_inst.flags,
                    result: new_v,
                    ops_start: cidx,
                    ops_len: 0,
                    aux: old_inst.aux,
                }
            }
            Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison => Inst {
                op: old_inst.op,
                flags: old_inst.flags,
                result: new_v,
                ops_start: 0,
                ops_len: 0,
                aux: old_inst.aux,
            },
            Opcode::AddrOfGlobal => {
                let raw = caller.inst_raw_operands(&old_inst);
                let (ops_start, ops_len) = helper.push_operands(raw);
                Inst {
                    op: Opcode::AddrOfGlobal,
                    flags: old_inst.flags,
                    result: new_v,
                    ops_start,
                    ops_len,
                    aux: old_inst.aux,
                }
            }
            Opcode::AddrOfSlot => {
                let old_slot = SlotId::new(caller.inst_raw_operands(&old_inst)[0]);
                let new_slot = slot_map[&old_slot];
                let (ops_start, ops_len) = helper.push_operands(&[new_slot.raw()]);
                Inst {
                    op: Opcode::AddrOfSlot,
                    flags: old_inst.flags,
                    result: new_v,
                    ops_start,
                    ops_len,
                    aux: old_inst.aux,
                }
            }
            other => unreachable!("unexpected remat opcode {other}"),
        };
        let actual_iid = helper.append_inst(helper_bb0, new_inst);
        helper.values[new_v.index()].def = actual_iid.raw();
        val_map.insert(old_v, new_v);
    }

    // Jump from `helper_bb0` to the cloned region entry block.
    let mapped_entry = block_map[&plan.entry_bb];
    let (j_start, j_len) = helper.push_operands(&[mapped_entry.raw()]);
    helper.append_inst(
        helper_bb0,
        Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: j_start,
            ops_len: j_len,
            aux: 0,
        },
    );

    // Pass 1: Pre-allocate `ValueId`s for all instructions defined inside `R` (so sub-loop
    // `Phi` backedge operands can resolve forward references cleanly).
    for &old_bb in &plan.region_blocks {
        for iid in caller.block_insts(old_bb) {
            let inst = caller.insts[iid.index()];
            if inst.result.is_valid() {
                let old_meta = caller.values[inst.result.index()];
                let new_flags = old_meta.flags.without(ValueFlags::IS_PARAM);
                let new_v = helper.alloc_value(0, old_meta.ty, new_flags);
                val_map.insert(inst.result, new_v);
            }
        }
    }

    let merge_bb_opt = match &plan.exit_mode {
        ExitMode::SingleExit { merge_bb, .. } => Some(*merge_bb),
        ExitMode::TailReturn | ExitMode::NoReturn => None,
    };

    // Helper returning the remapped return value (if any) when exiting `R` from `old_bb`.
    let exit_ret_val_for = |old_bb: BlockId, vmap: &FxHashMap<ValueId, ValueId>| -> Option<ValueId> {
        match &plan.exit_mode {
            ExitMode::SingleExit {
                live_out: Some(spec),
                ..
            } => Some(vmap[&spec.exit_vals[&old_bb]]),
            _ => None,
        }
    };

    // Lazily created per-exit-block return blocks for conditional `Branch`/`Switch` exits to `merge_bb`.
    let mut deferred_ret_blocks: Vec<(BlockId, Option<ValueId>)> = Vec::new();

    // Pass 2: Clone every instruction in `R` into `helper`, remapping operands & aux tables.
    for &old_bb in &plan.region_blocks {
        let new_bb = block_map[&old_bb];
        let mut ret_bb_for_old: Option<BlockId> = None;

        let mut map_target_block = |tgt: BlockId, helper: &mut Function| -> BlockId {
            if Some(tgt) == merge_bb_opt {
                if let Some(rbb) = ret_bb_for_old {
                    rbb
                } else {
                    let rbb = helper.create_block();
                    helper.blocks[rbb.index()].cold =
                        plan.is_cold || caller.blocks[old_bb.index()].cold;
                    let rval = exit_ret_val_for(old_bb, &val_map);
                    deferred_ret_blocks.push((rbb, rval));
                    ret_bb_for_old = Some(rbb);
                    rbb
                }
            } else {
                block_map[&tgt]
            }
        };

        for iid in caller.block_insts(old_bb) {
            let old_inst = caller.insts[iid.index()];
            let new_res = if old_inst.result.is_valid() {
                val_map[&old_inst.result]
            } else {
                ValueId::INVALID
            };
            let ops = caller.inst_raw_operands(&old_inst);

            let cloned_inst = match old_inst.op {
                Opcode::ConstInt | Opcode::ConstFloat | Opcode::ConstVec => {
                    let cidx = helper.aux_consts.len() as u32;
                    helper
                        .aux_consts
                        .push(caller.aux_consts[old_inst.ops_start as usize]);
                    Inst {
                        op: old_inst.op,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start: cidx,
                        ops_len: 0,
                        aux: old_inst.aux,
                    }
                }
                Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::Unreachable
                | Opcode::Trap
                | Opcode::Fence => Inst {
                    op: old_inst.op,
                    flags: old_inst.flags,
                    result: new_res,
                    ops_start: 0,
                    ops_len: 0,
                    aux: old_inst.aux,
                },
                Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                    let old_slot = SlotId::new(ops[0]);
                    let new_slot = slot_map[&old_slot];
                    let (ops_start, ops_len) = helper.push_operands(&[new_slot.raw()]);
                    Inst {
                        op: old_inst.op,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: old_inst.aux,
                    }
                }
                Opcode::AddrOfGlobal => {
                    let (ops_start, ops_len) = helper.push_operands(ops);
                    Inst {
                        op: Opcode::AddrOfGlobal,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: old_inst.aux,
                    }
                }
                Opcode::Phi => {
                    let mut words = Vec::with_capacity(ops.len());
                    caller.for_each_phi_incoming(&old_inst, |pred, val| {
                        let mapped_pred = if old_bb == plan.entry_bb && !plan.in_region[pred.index()]
                        {
                            helper_bb0
                        } else {
                            block_map[&pred]
                        };
                        let mapped_val = val_map[&val];
                        words.push(mapped_pred.raw());
                        words.push(mapped_val.raw());
                    });
                    let (ops_start, ops_len) = helper.push_operands(&words);
                    Inst {
                        op: Opcode::Phi,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                Opcode::Jump => {
                    let target = BlockId::new(ops[0]);
                    if Some(target) == merge_bb_opt {
                        let (ops_start, ops_len) =
                            if let Some(rv) = exit_ret_val_for(old_bb, &val_map) {
                                helper.push_operands(&[rv.raw()])
                            } else {
                                (0, 0)
                            };
                        Inst {
                            op: Opcode::Return,
                            flags: InstFlags::NONE,
                            result: ValueId::INVALID,
                            ops_start,
                            ops_len,
                            aux: 0,
                        }
                    } else {
                        let mapped_tgt = block_map[&target];
                        let (ops_start, ops_len) = helper.push_operands(&[mapped_tgt.raw()]);
                        Inst {
                            op: Opcode::Jump,
                            flags: InstFlags::NONE,
                            result: ValueId::INVALID,
                            ops_start,
                            ops_len,
                            aux: 0,
                        }
                    }
                }
                Opcode::Branch => {
                    let cond = val_map[&ValueId::new(ops[0])];
                    let t_bb = map_target_block(BlockId::new(ops[1]), &mut helper);
                    let e_bb = map_target_block(BlockId::new(ops[2]), &mut helper);
                    if let Some((tw, fw)) = caller.branch_weight(old_bb) {
                        helper.set_branch_weight(new_bb, tw, fw);
                    }
                    let (ops_start, ops_len) =
                        helper.push_operands(&[cond.raw(), t_bb.raw(), e_bb.raw()]);
                    Inst {
                        op: Opcode::Branch,
                        flags: old_inst.flags,
                        result: ValueId::INVALID,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                Opcode::Switch => {
                    let scrut = val_map[&ValueId::new(ops[0])];
                    let def_bb = map_target_block(BlockId::new(ops[1]), &mut helper);
                    let old_sw = &caller.aux_switches[old_inst.aux as usize];
                    let mut new_cases = Vec::with_capacity(old_sw.cases.len());
                    for &(k, tgt) in &old_sw.cases {
                        new_cases.push((k, map_target_block(tgt, &mut helper)));
                    }
                    let new_aux = helper.aux_switches.len() as u16;
                    helper.aux_switches.push(SwitchData { cases: new_cases });
                    let (ops_start, ops_len) = helper.push_operands(&[scrut.raw(), def_bb.raw()]);
                    Inst {
                        op: Opcode::Switch,
                        flags: old_inst.flags,
                        result: ValueId::INVALID,
                        ops_start,
                        ops_len,
                        aux: new_aux,
                    }
                }
                Opcode::Return => {
                    let words: Vec<u32> = ops
                        .iter()
                        .map(|&raw| val_map[&ValueId::new(raw)].raw())
                        .collect();
                    let (ops_start, ops_len) = helper.push_operands(&words);
                    Inst {
                        op: Opcode::Return,
                        flags: old_inst.flags,
                        result: ValueId::INVALID,
                        ops_start,
                        ops_len,
                        aux: 0,
                    }
                }
                Opcode::Call | Opcode::IndirectCall => {
                    let words: Vec<u32> = ops
                        .iter()
                        .map(|&raw| val_map[&ValueId::new(raw)].raw())
                        .collect();
                    let new_aux = helper.aux_calls.len() as u16;
                    helper
                        .aux_calls
                        .push(caller.aux_calls[old_inst.aux as usize].clone());
                    let (ops_start, ops_len) = helper.push_operands(&words);
                    Inst {
                        op: old_inst.op,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: new_aux,
                    }
                }
                Opcode::Load | Opcode::AtomicLoad => {
                    let ptr = val_map[&ValueId::new(ops[0])];
                    let align = ops[1];
                    let (ops_start, ops_len) = helper.push_operands(&[ptr.raw(), align]);
                    Inst {
                        op: old_inst.op,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: old_inst.aux,
                    }
                }
                Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
                    let ptr = val_map[&ValueId::new(ops[0])];
                    let val = val_map[&ValueId::new(ops[1])];
                    let align = ops[2];
                    let (ops_start, ops_len) = helper.push_operands(&[ptr.raw(), val.raw(), align]);
                    Inst {
                        op: old_inst.op,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: old_inst.aux,
                    }
                }
                Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicCmpXchg
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore => {
                    let a = val_map[&ValueId::new(ops[0])];
                    let b = val_map[&ValueId::new(ops[1])];
                    let c = val_map[&ValueId::new(ops[2])];
                    let align = ops[3];
                    let (ops_start, ops_len) =
                        helper.push_operands(&[a.raw(), b.raw(), c.raw(), align]);
                    Inst {
                        op: old_inst.op,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: old_inst.aux,
                    }
                }
                Opcode::VecShuffle => {
                    let words: Vec<u32> = ops
                        .iter()
                        .map(|&raw| val_map[&ValueId::new(raw)].raw())
                        .collect();
                    let new_aux = helper.aux_shuffles.len() as u16;
                    helper
                        .aux_shuffles
                        .push(caller.aux_shuffles[old_inst.aux as usize]);
                    let (ops_start, ops_len) = helper.push_operands(&words);
                    Inst {
                        op: Opcode::VecShuffle,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: new_aux,
                    }
                }
                _ => {
                    // All remaining opcodes have pure `ValueId` operands.
                    let words: Vec<u32> = ops
                        .iter()
                        .map(|&raw| val_map[&ValueId::new(raw)].raw())
                        .collect();
                    let (ops_start, ops_len) = helper.push_operands(&words);
                    Inst {
                        op: old_inst.op,
                        flags: old_inst.flags,
                        result: new_res,
                        ops_start,
                        ops_len,
                        aux: old_inst.aux,
                    }
                }
            };

            let actual_iid = helper.append_inst(new_bb, cloned_inst);
            if new_res.is_valid() {
                helper.values[new_res.index()].def = actual_iid.raw();
            }
        }
    }

    // Populate any deferred `Return` exit blocks created for conditional exits to `merge_bb`.
    if !plan.cloned_tail_exits.is_empty() {
        super::hot_split_sig::populate_cloned_tail_blocks(caller, &mut helper, &plan.cloned_tail_exits, &plan.in_region, &block_map, &mut val_map);
    }
    for (rbb, rval) in deferred_ret_blocks {
        let (ops_start, ops_len) = if let Some(rv) = rval {
            helper.push_operands(&[rv.raw()])
        } else {
            (0, 0)
        };
        helper.append_inst(
            rbb,
            Inst {
                op: Opcode::Return,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start,
                ops_len,
                aux: 0,
            },
        );
    }

    helper.recompute_cfg();
    helper.compact_aux_tables();
    (helper, block_map, helper_bb0)
}

/// Replaces `R` in `caller` with a single cold trampoline block calling `new_fid`,
/// updates `merge_bb` `Phi` nodes, and prunes/compacts dead `R` blocks and aux tables.
fn rewire_caller(
    caller: &mut Function,
    helper: &mut Function,
    helper_block_map: &FxHashMap<BlockId, BlockId>,
    helper_bb0: BlockId,
    plan: &SplitPlan,
    new_fid: FuncId,
    helper_sig: &Signature,
) {
    let tramp_bb = caller.create_block();
    caller.blocks[tramp_bb.index()].cold = true;

    // Redirect all outside predecessors of `entry_bb` to `tramp_bb`.
    for &pred in &plan.outside_preds {
        replace_terminator_target(caller, pred, plan.entry_bb, tramp_bb);
    }

    // Emit direct `Call(new_fid, live_in...)` in `tramp_bb`.
    let call_aux = caller.aux_calls.len() as u16;
    caller.aux_calls.push(CallData {
        target: CallTarget::Direct(new_fid),
        fixed_arg_count: None,
        funclet: None,
    });
    let arg_words: Vec<u32> = plan.live_in.iter().map(|v| v.raw()).collect();
    let (arg_start, arg_len) = caller.push_operands(&arg_words);
    let ret_ty = helper_sig.call_result_type().unwrap_or(TypeId::VOID);

    let call_res = if ret_ty.is_void() {
        caller.append_inst(
            tramp_bb,
            Inst {
                op: Opcode::Call,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: arg_start,
                ops_len: arg_len,
                aux: call_aux,
            },
        );
        None
    } else {
        let next_iid = caller.insts.len() as u32;
        let res_v = caller.alloc_value(next_iid, ret_ty, ValueFlags::NONE);
        let actual_iid = caller.append_inst(
            tramp_bb,
            Inst {
                op: Opcode::Call,
                flags: InstFlags::NONE,
                result: res_v,
                ops_start: arg_start,
                ops_len: arg_len,
                aux: call_aux,
            },
        );
        caller.values[res_v.index()].def = actual_iid.raw();
        Some(res_v)
    };

    // Emit `tramp_bb` terminator and update `merge_bb` `Phi` nodes when applicable.
    match &plan.exit_mode {
        ExitMode::TailReturn => {
            let ret_vals: Vec<u32> = match helper_sig.returns.as_slice() {
                [] => Vec::new(),
                [_] => vec![call_res.unwrap().raw()],
                multi => {
                    let agg = call_res.unwrap();
                    let mut vals = Vec::with_capacity(multi.len());
                    for (idx, &elem_ty) in multi.iter().enumerate() {
                        let next_iid = caller.insts.len() as u32;
                        let ev = caller.alloc_value(next_iid, elem_ty, ValueFlags::NONE);
                        let (e_start, e_len) = caller.push_operands(&[agg.raw()]);
                        let actual_iid = caller.append_inst(
                            tramp_bb,
                            Inst {
                                op: Opcode::ExtractResult,
                                flags: InstFlags::NONE,
                                result: ev,
                                ops_start: e_start,
                                ops_len: e_len,
                                aux: idx as u16,
                            },
                        );
                        caller.values[ev.index()].def = actual_iid.raw();
                        vals.push(ev.raw());
                    }
                    vals
                }
            };
            let (r_start, r_len) = caller.push_operands(&ret_vals);
            caller.append_inst(
                tramp_bb,
                Inst {
                    op: Opcode::Return,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: r_start,
                    ops_len: r_len,
                    aux: 0,
                },
            );
        }
        ExitMode::NoReturn => {
            caller.append_inst(
                tramp_bb,
                Inst {
                    op: Opcode::Unreachable,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: 0,
                    ops_len: 0,
                    aux: 0,
                },
            );
        }
        ExitMode::SingleExit {
            merge_bb,
            phi_updates,
            ..
        } => {
            let (j_start, j_len) = caller.push_operands(&[merge_bb.raw()]);
            caller.append_inst(
                tramp_bb,
                Inst {
                    op: Opcode::Jump,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: j_start,
                    ops_len: j_len,
                    aux: 0,
                },
            );

            // Rewrite each `Phi` in `merge_bb`: strip old `R` incoming edges and add `(tramp_bb, new_v)`.
            let mut new_words: Vec<u32> = Vec::new();
            for (phi_iid, action) in phi_updates {
                new_words.clear();
                let phi_inst = caller.insts[phi_iid.index()];
                let (start, len) = operand_pool_span(caller, &phi_inst);
                let mut i = 0;
                while i + 1 < len {
                    let pred = BlockId::new(caller.operand_pool[start + i]);
                    let val = caller.operand_pool[start + i + 1];
                    if !pred.is_valid()
                        || pred.index() >= plan.in_region.len()
                        || !plan.in_region[pred.index()]
                    {
                        new_words.push(pred.raw());
                        new_words.push(val);
                    }
                    i += 2;
                }
                let tramp_val = match action {
                    PhiMergeAction::PassThrough(v) => *v,
                    PhiMergeAction::UseCallResult => call_res.unwrap(),
                };
                new_words.push(tramp_bb.raw());
                new_words.push(tramp_val.raw());
                let (ops_start, ops_len) = caller.push_operands(&new_words);
                caller.insts[phi_iid.index()].ops_start = ops_start;
                caller.insts[phi_iid.index()].ops_len = ops_len;
            }
        }
    }

    // Propagate PGO counts into `helper` & `caller` trampoline BEFORE pruning/compacting `R`.
    let merge_bb_for_pgo = match &plan.exit_mode {
        ExitMode::SingleExit { merge_bb, .. } => Some(*merge_bb),
        _ => None,
    };
    crate::passes::pgo_util::split_pgo_on_hot_outline(
        caller,
        helper,
        &plan.outside_preds,
        plan.entry_bb,
        &plan.region_blocks,
        helper_block_map,
        helper_bb0,
        tramp_bb,
        merge_bb_for_pgo,
    );

    if !plan.cloned_tail_exits.is_empty() {
        super::hot_split_sig::strip_region_tail_exit_phis(caller, &plan.cloned_tail_exits, &plan.in_region);
    }

    // Prune all now-unreachable blocks of `R`, remap remaining blocks/metadata, and compact aux tables.
    prune_dead_blocks_and_eh_pads(caller);
    caller.compact_aux_tables();
    caller.recompute_cfg();
}

#[cfg(test)]
#[path = "hot_split_tests.rs"]
mod tests;
