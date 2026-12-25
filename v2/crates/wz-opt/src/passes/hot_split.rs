//! Release-only Pre-Inline Hot-Fast-Path Splitting (`HotFastPathSplitPass`).
//!
//! Outlines non-panic cold or heavy fallback subregions (e.g., `Vec::resize`
//! growth slow paths, cache-refresh fallbacks, rare option/enum arms) into
//! `Linkage::Internal`, `cold` + `no_inline` helpers before `InlinePass` so
//! hot fast paths shrink below inlining thresholds and shed cold register
//! pressure without escaping non-escaped local `StackSlot`s.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallData, CallTarget, FuncId, Function, FunctionMeta, Inst, InstFlags, InstId,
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
    for_each_inst_value_use, operand_pool_span, replace_terminator_target,
};
use crate::pipeline::{AnalysisCache, ModulePass, OptPipelineConfig, PreservedAnalyses};

/// Maximum cold regions outlined out of any single caller function.
const MAX_SPLITS_PER_FN: usize = 4;
/// Maximum total cold regions outlined across one module run (guards release compile time).
const MAX_TOTAL_SPLITS: usize = 64;
/// Minimum basic block count for a function to be eligible for hot-fast-path splitting.
const MIN_CALLER_BLOCKS: usize = 4;
/// Minimum live instruction count for a function to be eligible for hot-fast-path splitting.
const MIN_CALLER_LIVE_INSTS: usize = 60;
/// Maximum live-in SSA arguments forwarded to an outlined cold helper.
/// Raised to 16 so multi-slice fallback arms (e.g. two slice pairs + scratch pointers + hoisted
/// struct fields + metadata) outline cleanly; argument marshaling executes only inside the
/// out-of-line trampoline block.
const MAX_LIVE_IN: usize = 16;
/// Minimum live instructions in an explicitly cold or allocator/growth region.
const MIN_COLD_REGION_INSTS: usize = 8;
/// Minimum non-meta (non-const, non-lifetime) instructions in any outlined region.
const MIN_REGION_SUBSTANTIVE_INSTS: usize = 6;
/// Minimum net instructions saved in the caller for explicitly cold / growth regions.
const MIN_COLD_NET_SAVED: usize = 6;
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
        if cfg.level != OptLevel::Aggressive || crate::optimize_for_size(cfg.level) {
            return Ok(PreservedAnalyses::ALL);
        }
        if module.functions.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Fast pre-scan: identify candidate caller FuncIds without computing heavy analyses
        // when no function passes the cheap structural gates.
        let mut candidate_fids: Vec<FuncId> = Vec::new();
        for func in &module.functions {
            if func_passes_fast_gate(func) {
                candidate_fids.push(func.id);
            }
        }
        if candidate_fids.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Lazily compute module-level cold/noreturn set and effects only when at least
        // one function passes the fast pre-scan.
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
            let mut splits_in_fn = 0usize;
            while splits_in_fn < MAX_SPLITS_PER_FN && total_splits < MAX_TOTAL_SPLITS {
                let Some(plan) = select_best_split_candidate(
                    module,
                    caller_id,
                    &cold_or_noreturn,
                    Some(effects.as_ref()),
                ) else {
                    break;
                };

                let names = used_names.get_or_insert_with(|| collect_cold_symbol_names(module));
                let new_fid = apply_split_plan(module, caller_id, &plan, names);
                if plan.is_cold {
                    cold_or_noreturn.insert(new_fid);
                }
                splits_in_fn += 1;
                total_splits += 1;
                changed = true;
            }
        }

        if changed {
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

/// Fast O(I) pre-scan rejecting functions ineligible for hot-fast-path splitting.
fn func_passes_fast_gate(func: &Function) -> bool {
    if func.meta.cold
        || func.meta.calling_conv == CallingConv::Naked
        || func.blocks.len() < MIN_CALLER_BLOCKS
        || func.sig.returns.len() > 4
        || func.sig.call_result_type().is_none()
        || func.name.contains(".__wz_cold_")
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

    live_insts >= MIN_CALLER_LIVE_INSTS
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
fn is_abi_safe_type(ty: TypeId) -> bool {
    ty.is_valid() && (ty.is_int() || ty.is_ptr() || matches!(ty, TypeId::F32 | TypeId::F64))
}

#[inline]
fn is_remat_const_or_global_op(op: Opcode) -> bool {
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
    subtree_has_call: Vec<bool>,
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
        let mut block_has_call = vec![false; n_blocks];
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
                if is_eh_opcode(inst.op) || matches!(inst.op, Opcode::TailCall | Opcode::InlineAsm)
                {
                    block_has_forbidden[bi] = true;
                }
                if matches!(inst.op, Opcode::Call | Opcode::IndirectCall) {
                    block_has_call[bi] = true;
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
                                if si < n_slots {
                                    if slot_last_bb[si] != bb {
                                        slot_last_bb[si] = bb;
                                        slot_touch_blocks[si].push(bb);
                                    }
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

        if caller_live_insts < MIN_CALLER_LIVE_INSTS {
            return None;
        }

        // Bottom-up dominator-subtree aggregation in reverse RPO (O(B)).
        let mut subtree_insts = block_insts;
        let mut subtree_substantive = block_substantive;
        let mut subtree_has_forbidden = block_has_forbidden;
        let mut subtree_has_call = block_has_call;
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
                subtree_has_call[bi] |= subtree_has_call[ci];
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
            subtree_has_call,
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

/// Evaluates whether the dominated single-entry region `R = D(entry_bb)` is profitable
/// and 100% safe to outline.
fn evaluate_candidate(func: &Function, pre: &FnPrecomp, entry_bb: BlockId) -> Option<SplitPlan> {
    let ei = entry_bb.index();
    let region_insts = pre.subtree_insts[ei];
    let region_substantive = pre.subtree_substantive[ei];

    // O(1) fast rejections using precomputed dominator-subtree summaries.
    if region_insts < MIN_COLD_REGION_INSTS
        || region_substantive < MIN_REGION_SUBSTANTIVE_INSTS
        || pre.subtree_has_forbidden[ei]
    {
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
    if exits.len() > 1 {
        return None;
    }

    let merge_bb = exits.first().copied();
    let has_return = pre.subtree_has_return[ei];
    if merge_bb.is_some() && has_return {
        // Mixed exit (both `Return` and jump to `merge_bb`): skip.
        return None;
    }
    if merge_bb.is_none() && has_return {
        // Tail-return region: verify caller return types are ABI-safe for our internal helper.
        if func.sig.call_result_type().is_none()
            || !func.sig.returns.iter().all(|&ty| is_abi_safe_type(ty))
        {
            return None;
        }
    }

    // Check coldness & profitability criteria (100% general-purpose).
    let extra_tramp_insts = if merge_bb.is_none() && has_return && func.sig.returns.len() >= 2 {
        func.sig.returns.len()
    } else {
        0
    };
    let trampoline_cost = 2 + extra_tramp_insts;
    let net_saved = region_insts.saturating_sub(trampoline_cost);
    if net_saved < MIN_COLD_NET_SAVED {
        return None;
    }

    let pred_max_loop_depth = outside_preds
        .iter()
        .map(|&p| pre.loops.loop_depth(p))
        .max()
        .unwrap_or(0);

    let cold_class = classify_cold_or_heavy(
        func,
        pre,
        entry_bb,
        &outside_preds,
        &in_region,
        merge_bb,
        pred_max_loop_depth,
        region_insts,
        net_saved,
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

    // Analyze `StackSlot` locality / escape safety, live-in values, and rematerializable values.
    let (live_in, remat_vals, r_local_slots) = analyze_live_in_and_slots(
        func,
        pre,
        &region_blocks,
        &in_region,
        pred_max_loop_depth,
        &exit_mode,
    )?;

    if live_in.len() > MAX_LIVE_IN {
        return None;
    }

    // Score prefers higher net instruction savings and explicitly cold regions.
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

    // Criterion (b1): every normal (non-trapping) path through `R` executes a cold/noreturn
    // or explicit reallocation/growth slow-path callee (`RawVec::grow*`, `handle_alloc_error`, etc.).
    if region_always_hits_cold_call(func, pre, entry_bb, in_region) {
        return Some(ColdClassification {
            bonus: 800,
            is_cold: true,
        });
    }

    // Compute loop-context and sibling-arm metrics for heuristic criteria (b2) and (c).
    let region_has_inner_loop = pre.subtree_max_loop_depth[ei] > pred_max_loop_depth;
    let region_has_call_or_loop = pre.subtree_has_call[ei] || region_has_inner_loop;

    // Safe `Switch` default fallback: `>= 2` explicit cases and `>= 2` non-bypass case targets.
    let is_switch_default_safe = outside_preds.len() == 1 && {
        let p = outside_preds[0];
        let term = func.insts[func.blocks[p.index()].last_inst.index()];
        if term.op == Opcode::Switch
            && func.inst_raw_operands(&term).get(1).copied() == Some(entry_bb.raw())
            && let Some(sw) = func.aux_switches.get(term.aux as usize)
            && sw.cases.len() >= 2
        {
            let mut non_bypass_cases: Vec<BlockId> = Vec::new();
            for &(_, tgt) in &sw.cases {
                if tgt != entry_bb
                    && !is_trivial_bypass_sibling(pre, p, tgt, merge_bb)
                    && !non_bypass_cases.contains(&tgt)
                {
                    non_bypass_cases.push(tgt);
                }
            }
            non_bypass_cases.len() >= 2
        } else {
            false
        }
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

    // Criterion (b2): heavy loop/call fallback (`>= 24` insts) opposite lighter fast path(s).
    if region_insts >= HEAVY_FALLBACK_MIN_INSTS && region_has_call_or_loop {
        if pred_max_loop_depth > 0 {
            // Inside a loop: NEVER outline opposite a trivial loop-bypass (`continue`/`break`/merge)!
            // Require either a safe multi-pred/`Switch` fallback OR a 2-sided arm where:
            // - if `R` contains an inner loop, its sibling ALSO contains a real fast-path loop
            //   and is at least 2x lighter;
            // - otherwise `R` contains a call, is `>= 48` insts, and its non-bypass sibling is 3x lighter.
            let strong_in_loop_fallback = is_multi_pred_fallback_safe
                || is_switch_default_safe
                || (!sib_is_bypass
                    && single_branch_sibling.is_some()
                    && sib_insts >= MIN_REGION_SUBSTANTIVE_INSTS
                    && if region_has_inner_loop {
                        sib_has_inner_loop && sib_insts.saturating_mul(2) <= region_insts
                    } else {
                        pre.subtree_has_call[ei]
                            && region_insts >= 48
                            && sib_insts.saturating_mul(3) <= region_insts
                    });
            if strong_in_loop_fallback {
                return Some(ColdClassification {
                    bonus: 500,
                    is_cold: false,
                });
            }
        } else {
            // Outside loops: safe multi-pred/`Switch` fallback, 1-sided non-loop slow-path guard
            // (`if slow { heavy_call(); }`), or 2-sided branch where sibling is a non-trivial
            // lighter fast path (requiring a sibling loop if `R` contains an inner loop).
            let outside_loop_fallback = is_multi_pred_fallback_safe
                || is_switch_default_safe
                || (sib_is_direct_merge && !region_has_inner_loop)
                || (!sib_is_bypass
                    && single_branch_sibling.is_some()
                    && sib_insts >= MIN_REGION_SUBSTANTIVE_INSTS
                    && (!region_has_inner_loop || sib_has_inner_loop)
                    && sib_insts.saturating_mul(2) <= region_insts);
            if outside_loop_fallback {
                return Some(ColdClassification {
                    bonus: 500,
                    is_cold: false,
                });
            }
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
                || (sib_is_direct_merge && !region_has_inner_loop)
                || (!sib_is_bypass
                    && single_branch_sibling.is_some()
                    && sib_insts >= MIN_REGION_SUBSTANTIVE_INSTS
                    && (!region_has_inner_loop || sib_has_inner_loop)
                    && sib_insts <= region_insts);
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
        if is_single_exit && pre.escape_info.escapes[si] == EscapeKind::GlobalEscape {
            return false;
        }
        true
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
                    // Protect SROA/HeapOpt-promotable `NoEscape` shared slots (`size <= 64` with
                    // only constant offsets outside `R`). Allow non-SROA-promotable shared slots
                    // (`size > 64` or already accessed via dynamic `PtrOffset` outside `R`, such
                    // as small dynamically-indexed scratch arrays) as `live_in` pointers into
                    // `caller`'s still-live stack frame.
                    if pre.escape_info.escapes[si] == EscapeKind::NoEscape {
                        let non_sroa_promotable = func.slots[si].size > 64
                            || pre.slot_dyn_offset_blocks[si]
                                .iter()
                                .any(|&bb| !in_region[bb.index()]);
                        if !non_sroa_promotable {
                            reject_slot = true;
                        }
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
fn collect_cold_symbol_names(module: &Module) -> FxHashSet<String> {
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
    plan: &SplitPlan,
    used_names: &mut FxHashSet<String>,
) -> FuncId {
    // 1. Choose a fresh unique symbol name.
    let (fresh_name, helper_sig, helper_meta) = {
        let caller = module.defined_func(caller_id).unwrap();
        let base_name = caller.name.as_str();
        let mut split_idx = 0usize;
        let mut name = format!("{base_name}.__wz_cold_{split_idx}");
        while !used_names.insert(name.clone()) {
            split_idx += 1;
            name = format!("{base_name}.__wz_cold_{split_idx}");
        }

        let param_tys: Vec<TypeId> = plan
            .live_in
            .iter()
            .map(|&v| caller.value_type(v).unwrap())
            .collect();
        let ret_tys: Vec<TypeId> = match &plan.exit_mode {
            ExitMode::TailReturn => caller.sig.returns.clone(),
            ExitMode::NoReturn => Vec::new(),
            ExitMode::SingleExit { live_out, .. } => match live_out {
                Some(spec) => vec![spec.ty],
                None => Vec::new(),
            },
        };
        let sig = Signature::new(param_tys, ret_tys, CallingConv::Rust);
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
    let mut helper = {
        let caller = module.defined_func(caller_id).unwrap();
        build_outlined_helper(caller, plan, &fresh_name, &helper_sig, &helper_meta)
    };

    // 3. Register the helper in `module`.
    let new_fid = module.define_function(fresh_name, helper_sig.clone(), Some(helper_meta));
    helper.id = new_fid;
    *module.defined_func_mut(new_fid).unwrap() = helper;

    // 4. Rewire `caller` to call `new_fid` via a single cold trampoline block and prune `R`.
    {
        let caller = module.defined_func_mut(caller_id).unwrap();
        rewire_caller(caller, plan, new_fid, &helper_sig);
    }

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
) -> Function {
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
    helper
}

/// Replaces `R` in `caller` with a single cold trampoline block calling `new_fid`,
/// updates `merge_bb` `Phi` nodes, and prunes/compacts dead `R` blocks and aux tables.
fn rewire_caller(caller: &mut Function, plan: &SplitPlan, new_fid: FuncId, helper_sig: &Signature) {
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

    // Prune all now-unreachable blocks of `R`, remap remaining blocks/metadata, and compact aux tables.
    prune_dead_blocks_and_eh_pads(caller);
    caller.compact_aux_tables();
    caller.recompute_cfg();
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallTarget, CallingConv, EhClause, FunctionMeta, ICmpPred, InterpConfig, InterpValue,
        Interpreter, Linkage, Module, ModuleBuilder, Opcode, Signature, TargetSpec, TypeId,
        verify_module,
    };
    use wz_target::OptLevel;

    use super::HotFastPathSplitPass;
    use crate::passes::InlinePass;
    use crate::pipeline::{AnalysisCache, ModulePass, OptPipeline, OptPipelineConfig};

    fn test_target() -> TargetSpec {
        TargetSpec::parse("aarch64-apple-darwin").unwrap()
    }

    fn live_inst_count(module: &Module, fid: wz_ir::FuncId) -> usize {
        let f = module.defined_func(fid).unwrap();
        (0..f.blocks.len())
            .map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)).count())
            .sum()
    }

    fn assert_same_outcome(after: &wz_ir::InterpOutcome, before: &wz_ir::InterpOutcome) {
        assert_eq!(after.status, before.status, "interpreter return status diverged");
        assert_eq!(
            after.memory_digest, before.memory_digest,
            "interpreter memory digest diverged"
        );
    }

    /// Emits `n` pure wrapping additions to build a realistic non-trivial block body.
    fn emit_arith_chain(
        fb: &mut wz_ir::FunctionBuilder<'_>,
        mut acc: wz_ir::ValueId,
        step: wz_ir::ValueId,
        n: usize,
    ) -> wz_ir::ValueId {
        for _ in 0..n {
            acc = fb.add(acc, step);
        }
        acc
    }

    #[test]
    fn single_entry_single_exit_cold_void_arm_outlines_cleanly() {
        let target = test_target();
        let mut mb = ModuleBuilder::new(target);

        // External cold growth helper (takes ptr, i64).
        let grow_fn = mb.declare_extern(
            "alloc::raw_vec::RawVec::grow_one",
            Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust),
        );

        // Function with a fast path (`len < cap`) and a cold growth slow path (`len == cap`),
        // updating a caller-passed memory slot via `ptr` parameter.
        let fid = mb.declare_function(
            "push_fast_slow",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let dst = fb.param(0);
            let len = fb.param(1);
            let cap = fb.param(2);

            let bb0 = fb.create_block();
            let check_bb = fb.create_block();
            let slow_bb = fb.create_block();
            let slow_cont = fb.create_block();
            let merge_bb = fb.create_block();

            fb.switch_to_block(bb0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c3 = fb.const_int(TypeId::I64, 3);
            let c7 = fb.const_int(TypeId::I64, 7);
            fb.jump(check_bb);

            fb.switch_to_block(check_bb);
            // Hot preamble (>20 insts so caller exceeds 60 live insts overall).
            let pre_v = emit_arith_chain(&mut fb, len, c1, 20);
            let need_grow = fb.icmp(ICmpPred::Eq, len, cap);
            fb.set_branch_weight(check_bb, 1, 2000);
            fb.branch(need_grow, slow_bb, merge_bb);

            // Cold growth region (2 blocks, >35 insts, calls `grow_one`).
            fb.switch_to_block(slow_bb);
            fb.set_block_cold(slow_bb, true);
            let g0 = emit_arith_chain(&mut fb, len, c3, 20);
            fb.call(grow_fn, &[dst, g0], TypeId::VOID, None, None);
            fb.jump(slow_cont);

            fb.switch_to_block(slow_cont);
            fb.set_block_cold(slow_cont, true);
            let g1 = emit_arith_chain(&mut fb, g0, c7, 20);
            fb.store(dst, g1, 8);
            fb.jump(merge_bb);

            fb.switch_to_block(merge_bb);
            let loaded = fb.load(dst, TypeId::I64, 8);
            let res = fb.add(pre_v, loaded);
            fb.ret(&[res]);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).unwrap();
        let insts_before = live_inst_count(&module, fid);
        assert!(insts_before >= 65);

        let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        let preserved = HotFastPathSplitPass
            .run(&mut module, &cfg_o3, &mut cache, None)
            .unwrap();
        assert_eq!(preserved, crate::pipeline::PreservedAnalyses::NONE);
        verify_module(&module).unwrap();

        let insts_after = live_inst_count(&module, fid);
        assert!(
            insts_after + 30 < insts_before,
            "expected caller to shrink substantially: before={insts_before}, after={insts_after}"
        );
        assert_eq!(module.functions.len(), 2);
        let outlined = module
            .functions
            .iter()
            .find(|f| f.name.contains(".__wz_cold_"))
            .expect("expected outlined cold helper");
        assert!(outlined.meta.cold);
        assert!(outlined.meta.no_inline);
        assert_eq!(outlined.meta.linkage, Linkage::Internal);
        assert!(!outlined.meta.address_significant);
        assert!(outlined.sig.returns.is_empty());
    }

    #[test]
    fn single_entry_single_exit_live_out_phi_preserves_semantics() {
        let target = test_target();
        let mut mb = ModuleBuilder::new(target);

        let fid = mb.declare_function(
            "compute_with_cold_fallback",
            vec![TypeId::I64, TypeId::I1, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let is_cold = fb.param(1);
            let sub_flag = fb.param(2);

            let bb0 = fb.create_block();
            let fast_bb = fb.create_block();
            let cold_entry = fb.create_block();
            let cold_a = fb.create_block();
            let cold_b = fb.create_block();
            let merge_bb = fb.create_block();

            fb.switch_to_block(bb0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let c5 = fb.const_int(TypeId::I64, 5);
            let base = emit_arith_chain(&mut fb, x, c1, 16);
            fb.set_branch_weight(bb0, 1, 2000);
            fb.branch(is_cold, cold_entry, fast_bb);

            fb.switch_to_block(fast_bb);
            let fast_val = emit_arith_chain(&mut fb, base, c1, 8);
            fb.jump(merge_bb);

            // Multi-exit-block cold region supplying DIFFERENT values to `merge_bb`'s Phi!
            fb.switch_to_block(cold_entry);
            fb.set_block_cold(cold_entry, true);
            let mid = emit_arith_chain(&mut fb, base, c2, 16);
            fb.branch(sub_flag, cold_a, cold_b);

            fb.switch_to_block(cold_a);
            fb.set_block_cold(cold_a, true);
            let val_a = emit_arith_chain(&mut fb, mid, c5, 16);
            fb.jump(merge_bb);

            fb.switch_to_block(cold_b);
            fb.set_block_cold(cold_b, true);
            let val_b = emit_arith_chain(&mut fb, mid, c1, 16);
            fb.jump(merge_bb);

            fb.switch_to_block(merge_bb);
            let (_, merged) = fb.phi(
                TypeId::I64,
                &[(fast_bb, fast_val), (cold_a, val_a), (cold_b, val_b)],
            );
            // Also verify a pass-through Phi carrying an outside value (`base`).
            let (_, pass) = fb.phi(
                TypeId::I64,
                &[(fast_bb, x), (cold_a, base), (cold_b, base)],
            );
            let out = fb.add(merged, pass);
            fb.ret(&[out]);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let inputs = [
            [
                InterpValue::i64(10),
                InterpValue::bool_val(false),
                InterpValue::bool_val(false),
            ],
            [
                InterpValue::i64(10),
                InterpValue::bool_val(true),
                InterpValue::bool_val(true),
            ],
            [
                InterpValue::i64(10),
                InterpValue::bool_val(true),
                InterpValue::bool_val(false),
            ],
        ];
        let before: Vec<_> = inputs
            .iter()
            .map(|args| {
                Interpreter::new(&module, InterpConfig::default())
                    .run(fid, args)
                    .unwrap()
            })
            .collect();

        let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        HotFastPathSplitPass
            .run(&mut module, &cfg_o3, &mut cache, None)
            .unwrap();
        verify_module(&module).unwrap();

        assert_eq!(module.functions.len(), 2);
        let outlined = module
            .functions
            .iter()
            .find(|f| f.name.contains(".__wz_cold_"))
            .expect("expected outlined helper");
        assert_eq!(outlined.sig.returns, vec![TypeId::I64]);

        for (args, expected) in inputs.iter().zip(before.iter()) {
            let after = Interpreter::new(&module, InterpConfig::default())
                .run(fid, args)
                .unwrap();
            assert_same_outcome(&after, expected);
        }
    }

    #[test]
    fn single_entry_tail_return_cold_pair_arm_outlines_and_preserves_semantics() {
        let target = test_target();
        let mut mb = ModuleBuilder::new(target);

        let fid = mb.declare_function(
            "eval_with_optional_head",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I32, TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let opt_ptr_int = fb.param(0);
            let x = fb.param(1);

            let bb0 = fb.create_block();
            let cold_head = fb.create_block();
            let cold_tail = fb.create_block();
            let fast_bb = fb.create_block();

            fb.switch_to_block(bb0);
            let zero = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c3 = fb.const_int(TypeId::I64, 3);
            let has_head = fb.icmp(ICmpPred::Ne, opt_ptr_int, zero);
            fb.set_branch_weight(bb0, 1, 2000);
            fb.branch(has_head, cold_head, fast_bb);

            // Cold tail-return arm returning a 2-value pair `(i32, i32)`.
            fb.switch_to_block(cold_head);
            fb.set_block_cold(cold_head, true);
            let a = emit_arith_chain(&mut fb, x, c3, 25);
            fb.jump(cold_tail);

            fb.switch_to_block(cold_tail);
            fb.set_block_cold(cold_tail, true);
            let b = emit_arith_chain(&mut fb, opt_ptr_int, c1, 25);
            let r0 = fb.cast(Opcode::Trunc, a, TypeId::I32);
            let r1 = fb.cast(Opcode::Trunc, b, TypeId::I32);
            fb.ret(&[r0, r1]);

            // Hot fast path.
            fb.switch_to_block(fast_bb);
            let f0 = emit_arith_chain(&mut fb, x, c1, 12);
            let fr0 = fb.cast(Opcode::Trunc, f0, TypeId::I32);
            let fr1 = fb.cast(Opcode::Trunc, x, TypeId::I32);
            fb.ret(&[fr0, fr1]);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let cases = [
            [InterpValue::i64(0), InterpValue::i64(42)],
            [InterpValue::i64(99), InterpValue::i64(42)],
        ];
        let before: Vec<_> = cases
            .iter()
            .map(|args| {
                Interpreter::new(&module, InterpConfig::default())
                    .run(fid, args)
                    .unwrap()
            })
            .collect();

        let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        HotFastPathSplitPass
            .run(&mut module, &cfg_o3, &mut cache, None)
            .unwrap();
        verify_module(&module).unwrap();

        assert_eq!(module.functions.len(), 2);
        let outlined = module
            .functions
            .iter()
            .find(|f| f.name.contains(".__wz_cold_"))
            .unwrap();
        assert_eq!(outlined.sig.returns, vec![TypeId::I32, TypeId::I32]);

        for (args, expected) in cases.iter().zip(before.iter()) {
            let after = Interpreter::new(&module, InterpConfig::default())
                .run(fid, args)
                .unwrap();
            assert_same_outcome(&after, expected);
        }
    }

    #[test]
    fn local_only_slot_clones_cleanly_while_shared_noescape_slot_is_rejected() {
        let target = test_target();

        // Case A: Region uses a local-only StackSlot (AddrOfSlot in bb0, LifetimeStart/Store/Load/LifetimeEnd in R).
        let mut mb_local = ModuleBuilder::new(target);
        let fid_local = mb_local.declare_function(
            "local_only_slot_fn",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb_local.build_function(fid_local);
            let x = fb.param(0);
            let is_cold = fb.param(1);
            let local_slot = fb.create_slot(8, 8);

            let bb0 = fb.create_block();
            let cold_bb = fb.create_block();
            let cold_bb2 = fb.create_block();
            let fast_bb = fb.create_block();
            let merge_bb = fb.create_block();

            fb.switch_to_block(bb0);
            let slot_ptr = fb.addr_of_slot(local_slot);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c4 = fb.const_int(TypeId::I64, 4);
            let pre = emit_arith_chain(&mut fb, x, c1, 15);
            fb.set_branch_weight(bb0, 1, 2000);
            fb.branch(is_cold, cold_bb, fast_bb);

            fb.switch_to_block(cold_bb);
            fb.set_block_cold(cold_bb, true);
            fb.lifetime_start(local_slot);
            let c_v = emit_arith_chain(&mut fb, pre, c4, 25);
            fb.store(slot_ptr, c_v, 8);
            fb.jump(cold_bb2);

            fb.switch_to_block(cold_bb2);
            fb.set_block_cold(cold_bb2, true);
            let loaded = fb.load(slot_ptr, TypeId::I64, 8);
            let c_v2 = emit_arith_chain(&mut fb, loaded, c1, 20);
            fb.lifetime_end(local_slot);
            fb.jump(merge_bb);

            fb.switch_to_block(fast_bb);
            let f_v = emit_arith_chain(&mut fb, pre, c1, 10);
            fb.jump(merge_bb);

            fb.switch_to_block(merge_bb);
            let (_, res) = fb.phi(TypeId::I64, &[(cold_bb2, c_v2), (fast_bb, f_v)]);
            fb.ret(&[res]);
            fb.finish();
        }
        let mut mod_local = mb_local.finish();
        verify_module(&mod_local).unwrap();

        let before_cold = Interpreter::new(&mod_local, InterpConfig::default())
            .run(fid_local, &[InterpValue::i64(7), InterpValue::bool_val(true)])
            .unwrap();
        let before_hot = Interpreter::new(&mod_local, InterpConfig::default())
            .run(fid_local, &[InterpValue::i64(7), InterpValue::bool_val(false)])
            .unwrap();

        let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        HotFastPathSplitPass
            .run(&mut mod_local, &cfg_o3, &mut cache, None)
            .unwrap();
        verify_module(&mod_local).unwrap();

        assert_eq!(mod_local.functions.len(), 2);
        let outlined = mod_local
            .functions
            .iter()
            .find(|f| f.name.contains(".__wz_cold_"))
            .unwrap();
        assert_eq!(
            outlined.slots.len(),
            1,
            "local-only StackSlot must be cloned inside outlined helper"
        );
        let after_cold = Interpreter::new(&mod_local, InterpConfig::default())
            .run(fid_local, &[InterpValue::i64(7), InterpValue::bool_val(true)])
            .unwrap();
        assert_same_outcome(&after_cold, &before_cold);
        let after_hot = Interpreter::new(&mod_local, InterpConfig::default())
            .run(fid_local, &[InterpValue::i64(7), InterpValue::bool_val(false)])
            .unwrap();
        assert_same_outcome(&after_hot, &before_hot);

        // Case B: Region touches a shared NON-ESCAPED local StackSlot (used both inside and outside R).
        // Must be REJECTED to protect SroaMem2RegPass / HeapOptPass!
        let mut mb_shared = ModuleBuilder::new(target);
        let fid_shared = mb_shared.declare_function(
            "shared_noescape_slot_fn",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb_shared.build_function(fid_shared);
            let x = fb.param(0);
            let is_cold = fb.param(1);
            let shared_slot = fb.create_slot(8, 8);

            let bb0 = fb.create_block();
            let cold_bb = fb.create_block();
            let cold_bb2 = fb.create_block();
            let merge_bb = fb.create_block();

            fb.switch_to_block(bb0);
            let slot_ptr = fb.addr_of_slot(shared_slot);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c4 = fb.const_int(TypeId::I64, 4);
            let pre = emit_arith_chain(&mut fb, x, c1, 15);
            fb.store(slot_ptr, pre, 8);
            fb.set_branch_weight(bb0, 1, 2000);
            fb.branch(is_cold, cold_bb, merge_bb);

            fb.switch_to_block(cold_bb);
            fb.set_block_cold(cold_bb, true);
            let loaded = fb.load(slot_ptr, TypeId::I64, 8);
            let c_v = emit_arith_chain(&mut fb, loaded, c4, 30);
            fb.jump(cold_bb2);

            fb.switch_to_block(cold_bb2);
            fb.set_block_cold(cold_bb2, true);
            let c_v2 = emit_arith_chain(&mut fb, c_v, c1, 20);
            fb.store(slot_ptr, c_v2, 8);
            fb.jump(merge_bb);

            fb.switch_to_block(merge_bb);
            let final_v = fb.load(slot_ptr, TypeId::I64, 8);
            fb.ret(&[final_v]);
            fb.finish();
        }
        let mut mod_shared = mb_shared.finish();
        verify_module(&mod_shared).unwrap();

        let mut cache_shared = AnalysisCache::new();
        let pres = HotFastPathSplitPass
            .run(&mut mod_shared, &cfg_o3, &mut cache_shared, None)
            .unwrap();
        assert_eq!(
            pres,
            crate::pipeline::PreservedAnalyses::ALL,
            "shared NoEscape StackSlot region must be rejected"
        );
        assert_eq!(mod_shared.functions.len(), 1);
        verify_module(&mod_shared).unwrap();
    }

    #[test]
    fn end_to_end_split_enables_inlining_of_streaming_fast_path() {
        let target = test_target();
        let mut mb = ModuleBuilder::new(target);

        // Synthetic streaming-update function (>200 live insts before split, <50 after split)
        // with a fast path and a heavy cold refresh path.
        let update_fid = mb.declare_function(
            "streaming_update",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(update_fid);
            let acc = fb.param(0);
            let needs_refresh = fb.param(1);

            let bb0 = fb.create_block();
            let fast_bb = fb.create_block();
            let refresh_1 = fb.create_block();
            let refresh_2 = fb.create_block();
            let merge_bb = fb.create_block();

            fb.switch_to_block(bb0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c3 = fb.const_int(TypeId::I64, 3);
            let c5 = fb.const_int(TypeId::I64, 5);
            fb.branch(needs_refresh, refresh_1, fast_bb);

            // Fast path: lightweight (~10 insts).
            fb.switch_to_block(fast_bb);
            let fval = emit_arith_chain(&mut fb, acc, c1, 8);
            fb.jump(merge_bb);

            // Heavy fallback refresh arm: >190 live insts (no branch_weight needed; triggers criterion (c)).
            fb.switch_to_block(refresh_1);
            let r1 = emit_arith_chain(&mut fb, acc, c3, 100);
            fb.jump(refresh_2);

            fb.switch_to_block(refresh_2);
            let r2 = emit_arith_chain(&mut fb, r1, c5, 95);
            fb.jump(merge_bb);

            fb.switch_to_block(merge_bb);
            let (_, out) = fb.phi(TypeId::I64, &[(fast_bb, fval), (refresh_2, r2)]);
            fb.ret(&[out]);
            fb.finish();
        }

        // Driver function calling `streaming_update` at Tier::Default (>150 threshold blocks 200+ inst callee
        // at 3 call sites before splitting, but inlines cleanly once shrunk to <50 insts!).
        let driver_fid = mb.declare_function(
            "driver",
            vec![TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver_fid);
            let x = fb.param(0);
            let flag = fb.param(1);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let v1 = fb
                .call(update_fid, &[x, flag], TypeId::I64, None, None)
                .unwrap();
            let v2 = fb
                .call(update_fid, &[v1, flag], TypeId::I64, None, None)
                .unwrap();
            let v3 = fb
                .call(update_fid, &[v2, flag], TypeId::I64, None, None)
                .unwrap();
            fb.ret(&[v3]);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let update_insts_before = live_inst_count(&module, update_fid);
        assert!(
            update_insts_before > 200,
            "expected >200 insts before split, got {update_insts_before}"
        );

        let before_hot = Interpreter::new(&module, InterpConfig::default())
            .run(driver_fid, &[InterpValue::i64(5), InterpValue::bool_val(false)])
            .unwrap();
        let before_cold = Interpreter::new(&module, InterpConfig::default())
            .run(driver_fid, &[InterpValue::i64(5), InterpValue::bool_val(true)])
            .unwrap();

        // Run HotFastPathSplitPass alone first to verify shrinking below <50 insts.
        let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = AnalysisCache::new();
        HotFastPathSplitPass
            .run(&mut module, &cfg_o3, &mut cache, None)
            .unwrap();
        verify_module(&module).unwrap();

        let update_insts_after = live_inst_count(&module, update_fid);
        assert!(
            update_insts_after < 50,
            "expected <50 insts after split, got {update_insts_after}"
        );

        // Now run InlinePass and confirm `streaming_update` inlines into `driver`!
        let mut pipe = OptPipeline::empty(cfg_o3);
        pipe.add_module_pass(InlinePass);
        pipe.run_module(&mut module, None).unwrap();
        verify_module(&module).unwrap();

        let driver = module.defined_func(driver_fid).unwrap();
        let calls_to_update = (0..driver.blocks.len())
            .flat_map(|bi| driver.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&iid| {
                let inst = driver.insts[iid.index()];
                inst.op == Opcode::Call
                    && driver
                        .aux_calls
                        .get(inst.aux as usize)
                        .is_some_and(|cd| cd.target == CallTarget::Direct(update_fid))
            })
            .count();
        assert_eq!(
            calls_to_update, 0,
            "expected InlinePass to inline shrunk streaming_update fast path into driver"
        );

        // Semantics must remain bit-identical on both hot and cold paths.
        let after_hot = Interpreter::new(&module, InterpConfig::default())
            .run(driver_fid, &[InterpValue::i64(5), InterpValue::bool_val(false)])
            .unwrap();
        assert_same_outcome(&after_hot, &before_hot);
        let after_cold = Interpreter::new(&module, InterpConfig::default())
            .run(driver_fid, &[InterpValue::i64(5), InterpValue::bool_val(true)])
            .unwrap();
        assert_same_outcome(&after_cold, &before_cold);
    }

    #[test]
    fn skips_non_o3_levels_eh_functions_and_hot_loop_guards() {
        let target = test_target();

        // Build a splittable module and verify OptLevel::None / Less / Default / Size / MinSize skip it.
        let build_splittable = || {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "splittable",
                vec![TypeId::I64, TypeId::I1],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let x = fb.param(0);
                let cond = fb.param(1);
                let bb0 = fb.create_block();
                let cold1 = fb.create_block();
                let cold2 = fb.create_block();
                let merge = fb.create_block();
                fb.switch_to_block(bb0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let pre = emit_arith_chain(&mut fb, x, c1, 20);
                fb.set_branch_weight(bb0, 1, 2000);
                fb.branch(cond, cold1, merge);
                fb.switch_to_block(cold1);
                fb.set_block_cold(cold1, true);
                let v1 = emit_arith_chain(&mut fb, pre, c1, 25);
                fb.jump(cold2);
                fb.switch_to_block(cold2);
                fb.set_block_cold(cold2, true);
                let v2 = emit_arith_chain(&mut fb, v1, c1, 25);
                fb.jump(merge);
                fb.switch_to_block(merge);
                let (_, res) = fb.phi(TypeId::I64, &[(bb0, pre), (cold2, v2)]);
                fb.ret(&[res]);
                fb.finish();
            }
            mb.finish()
        };

        for level in [
            OptLevel::None,
            OptLevel::Less,
            OptLevel::Default,
            OptLevel::Size,
            OptLevel::MinSize,
        ] {
            let mut m = build_splittable();
            let cfg = OptPipelineConfig::for_level(level, target);
            let mut cache = AnalysisCache::new();
            let pres = HotFastPathSplitPass
                .run(&mut m, &cfg, &mut cache, None)
                .unwrap();
            assert_eq!(
                pres,
                crate::pipeline::PreservedAnalyses::ALL,
                "must skip under {level:?}"
            );
            assert_eq!(m.functions.len(), 1);
        }

        // EH function must be skipped even at -O3.
        let mut mb_eh = ModuleBuilder::new(target);
        let pers = mb_eh.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let may_throw = mb_eh.declare_extern(
            "may_throw",
            Signature::new(vec![], vec![], CallingConv::Rust),
        );
        let mut eh_meta = FunctionMeta::new(target.features);
        eh_meta.personality = Some(pers);
        let eh_fid = mb_eh.declare_function_with_meta(
            "eh_fn",
            Signature::new(
                vec![TypeId::I64, TypeId::I1],
                vec![TypeId::I64],
                CallingConv::Rust,
            ),
            eh_meta,
        );
        {
            let mut fb = mb_eh.build_function(eh_fid);
            let x = fb.param(0);
            let cond = fb.param(1);
            let bb0 = fb.create_block();
            let cold = fb.create_block();
            let norm = fb.create_block();
            let unwind = fb.create_block();
            let merge = fb.create_block();

            fb.switch_to_block(bb0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let pre = emit_arith_chain(&mut fb, x, c1, 20);
            fb.set_branch_weight(bb0, 1, 2000);
            fb.branch(cond, cold, norm);

            fb.switch_to_block(cold);
            fb.set_block_cold(cold, true);
            let cv = emit_arith_chain(&mut fb, pre, c1, 45);
            fb.jump(merge);

            fb.switch_to_block(norm);
            fb.invoke(may_throw, &[], TypeId::VOID, merge, unwind, None, None);

            fb.switch_to_block(unwind);
            let exn_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
            let (_, exn) = fb.landingpad(exn_ty, pers, true, vec![EhClause::CatchAll]);
            fb.resume(exn);

            fb.switch_to_block(merge);
            let (_, res) = fb.phi(TypeId::I64, &[(cold, cv), (norm, pre)]);
            fb.ret(&[res]);
            fb.finish();
        }
        let mut mod_eh = mb_eh.finish();
        verify_module(&mod_eh).unwrap();
        let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache_eh = AnalysisCache::new();
        let pres = HotFastPathSplitPass
            .run(&mut mod_eh, &cfg_o3, &mut cache_eh, None)
            .unwrap();
        assert_eq!(pres, crate::pipeline::PreservedAnalyses::ALL);
        assert_eq!(mod_eh.functions.len(), 1);

        // Main loop after a trivial early-return guard (`if n == 0 { return 0; } for ...`) must NOT be outlined.
        let mut mb_loop = ModuleBuilder::new(target);
        let loop_fid = mb_loop.declare_function(
            "sum_with_empty_guard",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb_loop.build_function(loop_fid);
            let n = fb.param(0);
            let bb0 = fb.create_block();
            let empty_ret = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(bb0);
            let z = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let is_zero = fb.icmp(ICmpPred::Eq, n, z);
            fb.branch(is_zero, empty_ret, hdr);

            fb.switch_to_block(empty_ret);
            fb.ret(&[z]);

            fb.switch_to_block(hdr);
            let (ip, i) = fb.phi(TypeId::I64, &[(bb0, z)]);
            let (ap, acc) = fb.phi(TypeId::I64, &[(bb0, z)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);

            fb.switch_to_block(body);
            let next_acc = emit_arith_chain(&mut fb, acc, one, 65);
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(ip, body, next_i);
            fb.add_phi_incoming(ap, body, next_acc);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }
        let mut mod_loop = mb_loop.finish();
        verify_module(&mod_loop).unwrap();
        let mut cache_loop = AnalysisCache::new();
        let pres = HotFastPathSplitPass
            .run(&mut mod_loop, &cfg_o3, &mut cache_loop, None)
            .unwrap();
        assert_eq!(
            pres,
            crate::pipeline::PreservedAnalyses::ALL,
            "main hot loop after trivial early-return guard must NOT be outlined"
        );
        assert_eq!(mod_loop.functions.len(), 1);
    }

    #[test]
    fn protects_unannotated_one_sided_if_inside_hot_loop_while_outlining_multi_pred_fallback() {
        let target = test_target();
        let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        // Case A: Unannotated 1-sided `if` inside a hot loop (no cold signal, no inner loop)
        // must NOT be outlined (protects hot BFS/search loops).
        let mut mb_hot_if = ModuleBuilder::new(target);
        let helper_call = mb_hot_if.declare_extern(
            "regular_push",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );
        let fid_hot = mb_hot_if.declare_function(
            "hot_loop_with_if",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb_hot_if.build_function(fid_hot);
            let n = fb.param(0);
            let bb0 = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let if_then = fb.create_block();
            let latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(bb0);
            let z = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (ip, i) = fb.phi(TypeId::I64, &[(bb0, z)]);
            let (ap, acc) = fb.phi(TypeId::I64, &[(bb0, z)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, body, exit);

            fb.switch_to_block(body);
            let cond = fb.icmp(ICmpPred::Ne, i, z);
            fb.branch(cond, if_then, latch);

            fb.switch_to_block(if_then);
            let v1 = emit_arith_chain(&mut fb, acc, one, 40);
            let v2 = fb
                .call(helper_call, &[v1], TypeId::I64, None, None)
                .unwrap();
            let v3 = emit_arith_chain(&mut fb, v2, one, 25);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let (_, next_acc) = fb.phi(TypeId::I64, &[(body, acc), (if_then, v3)]);
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(ip, latch, next_i);
            fb.add_phi_incoming(ap, latch, next_acc);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }
        let mut mod_hot = mb_hot_if.finish();
        verify_module(&mod_hot).unwrap();
        let mut cache_hot = AnalysisCache::new();
        let pres = HotFastPathSplitPass
            .run(&mut mod_hot, &cfg_o3, &mut cache_hot, None)
            .unwrap();
        assert_eq!(
            pres,
            crate::pipeline::PreservedAnalyses::ALL,
            "unannotated 1-sided if inside hot loop must NOT be outlined"
        );
        assert_eq!(mod_hot.functions.len(), 1);

        // Case B: Chained `match` fallback arm (`>= 2` outside preds, inner loop, >40 insts)
        // inside an outer loop (modeled on `match (a, b) { (1, 1) => fast1, (1, 2) => fast2, _ => fallback }`)
        // MUST outline ONLY the fallback arm while keeping both fast arms inline!
        let mut mb_fb = ModuleBuilder::new(target);
        let fid_fb = mb_fb.declare_function(
            "outer_loop_with_match_fallback",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb_fb.build_function(fid_fb);
            let iters = fb.param(0);
            let tag_a = fb.param(1);
            let tag_b = fb.param(2);

            let bb0 = fb.create_block();
            let hdr = fb.create_block();
            let check_a = fb.create_block();
            let check_b1 = fb.create_block();
            let check_b2 = fb.create_block();
            let fast1 = fb.create_block();
            let fast2 = fb.create_block();
            let fb_entry = fb.create_block();
            let fb_loop = fb.create_block();
            let fb_body = fb.create_block();
            let fb_done = fb.create_block();
            let latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(bb0);
            let z = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let two = fb.const_int(TypeId::I64, 2);
            let four = fb.const_int(TypeId::I64, 4);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (ip, i) = fb.phi(TypeId::I64, &[(bb0, z)]);
            let (ap, acc) = fb.phi(TypeId::I64, &[(bb0, z)]);
            let more = fb.icmp(ICmpPred::Ult, i, iters);
            fb.branch(more, check_a, exit);

            fb.switch_to_block(check_a);
            let a_is_one = fb.icmp(ICmpPred::Eq, tag_a, one);
            fb.branch(a_is_one, check_b1, fb_entry);

            fb.switch_to_block(check_b1);
            let b_is_one = fb.icmp(ICmpPred::Eq, tag_b, one);
            fb.branch(b_is_one, fast1, check_b2);

            fb.switch_to_block(check_b2);
            let b_is_two = fb.icmp(ICmpPred::Eq, tag_b, two);
            fb.branch(b_is_two, fast2, fb_entry);

            fb.switch_to_block(fast1);
            let f1 = emit_arith_chain(&mut fb, acc, one, 6);
            fb.jump(latch);

            fb.switch_to_block(fast2);
            let f2 = emit_arith_chain(&mut fb, acc, two, 6);
            fb.jump(latch);

            // Multi-pred fallback arm (`outside_preds = [check_a, check_b2]`) with an inner loop.
            fb.switch_to_block(fb_entry);
            let init_fb = emit_arith_chain(&mut fb, acc, one, 15);
            fb.jump(fb_loop);

            fb.switch_to_block(fb_loop);
            let (kp, k) = fb.phi(TypeId::I64, &[(fb_entry, z)]);
            let (sp, sum) = fb.phi(TypeId::I64, &[(fb_entry, init_fb)]);
            let k_more = fb.icmp(ICmpPred::Ult, k, four);
            fb.branch(k_more, fb_body, fb_done);

            fb.switch_to_block(fb_body);
            let next_sum = emit_arith_chain(&mut fb, sum, two, 25);
            let next_k = fb.add(k, one);
            fb.add_phi_incoming(kp, fb_body, next_k);
            fb.add_phi_incoming(sp, fb_body, next_sum);
            fb.jump(fb_loop);

            fb.switch_to_block(fb_done);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let (_, next_acc) =
                fb.phi(TypeId::I64, &[(fast1, f1), (fast2, f2), (fb_done, sum)]);
            let next_i = fb.add(i, one);
            fb.add_phi_incoming(ip, latch, next_i);
            fb.add_phi_incoming(ap, latch, next_acc);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }
        let mut mod_fb = mb_fb.finish();
        verify_module(&mod_fb).unwrap();

        let cases = [
            [InterpValue::i64(3), InterpValue::i64(1), InterpValue::i64(1)],
            [InterpValue::i64(3), InterpValue::i64(1), InterpValue::i64(2)],
            [InterpValue::i64(3), InterpValue::i64(1), InterpValue::i64(9)],
            [InterpValue::i64(3), InterpValue::i64(0), InterpValue::i64(1)],
        ];
        let before: Vec<_> = cases
            .iter()
            .map(|args| {
                Interpreter::new(&mod_fb, InterpConfig::default())
                    .run(fid_fb, args)
                    .unwrap()
            })
            .collect();

        let mut cache_fb = AnalysisCache::new();
        let pres_fb = HotFastPathSplitPass
            .run(&mut mod_fb, &cfg_o3, &mut cache_fb, None)
            .unwrap();
        assert_eq!(pres_fb, crate::pipeline::PreservedAnalyses::NONE);
        verify_module(&mod_fb).unwrap();
        assert_eq!(mod_fb.functions.len(), 2);

        for (idx, (args, expected)) in cases.iter().zip(before.iter()).enumerate() {
            let after = Interpreter::new(&mod_fb, InterpConfig::default())
                .run(fid_fb, args)
                .unwrap();
            assert_same_outcome(&after, expected);
            if idx < 2 {
                // Both fast paths `(1, 1)` and `(1, 2)` must remain completely inline (zero extra steps).
                assert_eq!(after.steps_executed, expected.steps_executed);
            }
        }
        // Heuristic fallback helper must NOT be stamped `meta.cold = true` (preserves Tier::Hot
        // optimization for its own inner loop) while staying `meta.no_inline = true`.
        let outlined_fb = mod_fb
            .functions
            .iter()
            .find(|f| f.name.contains(".__wz_cold_"))
            .unwrap();
        assert!(!outlined_fb.meta.cold);
        assert!(outlined_fb.meta.no_inline);
    }

    #[test]
    fn levenshtein_loop_bypass_with_alloc_and_bounds_check_is_never_split() {
        // Regression test for the 6.7x `levenshtein` regression:
        // `for i in 0..n { for j in 0..n { if i == j { continue; } vec![0; m]; <DP loop with bounds check> } }`
        // Tests BOTH direct bypass (`sib == j_latch`) AND separate continue trampoline (`cont_bb -> j_latch`).
        let target = test_target();
        let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        for use_separate_continue_block in [false, true] {
            let mut mb = ModuleBuilder::new(target);
            let alloc_zeroed = mb.declare_extern(
                "__rust_alloc_zeroed",
                Signature::new(
                    vec![TypeId::I64, TypeId::I64],
                    vec![TypeId::PTR],
                    CallingConv::C,
                ),
            );
            let dealloc = mb.declare_extern(
                "__rust_dealloc",
                Signature::new(
                    vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                    vec![],
                    CallingConv::C,
                ),
            );
            let panic_bounds = mb.declare_extern(
                "core::panicking::panic_bounds_check",
                Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::Rust),
            );

            let fid = mb.declare_function(
                "levenshtein_driver",
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let n = fb.param(0);
                let m = fb.param(1);

                let bb0 = fb.create_block();
                let i_hdr = fb.create_block();
                let i_body = fb.create_block();
                let j_hdr = fb.create_block();
                let j_body = fb.create_block();
                let cont_bb = use_separate_continue_block.then(|| fb.create_block());
                let lev_entry = fb.create_block();
                let dp_hdr = fb.create_block();
                let dp_body = fb.create_block();
                let dp_ok = fb.create_block();
                let dp_panic = fb.create_block();
                let lev_done = fb.create_block();
                let j_latch = fb.create_block();
                let i_latch = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(bb0);
                let z = fb.const_int(TypeId::I64, 0);
                let one = fb.const_int(TypeId::I64, 1);
                let eight = fb.const_int(TypeId::I64, 8);
                let pre = emit_arith_chain(&mut fb, n, one, 25);
                fb.jump(i_hdr);

                fb.switch_to_block(i_hdr);
                let (ip, i) = fb.phi(TypeId::I64, &[(bb0, z)]);
                let (tp, total) = fb.phi(TypeId::I64, &[(bb0, pre)]);
                let i_more = fb.icmp(ICmpPred::Ult, i, n);
                fb.branch(i_more, i_body, exit);

                fb.switch_to_block(i_body);
                fb.jump(j_hdr);

                fb.switch_to_block(j_hdr);
                let (jp, j) = fb.phi(TypeId::I64, &[(i_body, z)]);
                let (jtp, j_total) = fb.phi(TypeId::I64, &[(i_body, total)]);
                let j_more = fb.icmp(ICmpPred::Ult, j, n);
                fb.branch(j_more, j_body, i_latch);

                fb.switch_to_block(j_body);
                let same = fb.icmp(ICmpPred::Eq, i, j);
                if let Some(cbb) = cont_bb {
                    fb.branch(same, cbb, lev_entry);
                    fb.switch_to_block(cbb);
                    fb.jump(j_latch);
                } else {
                    fb.branch(same, j_latch, lev_entry);
                }

                // Inlined `levenshtein_distance`: allocates `vec![0; m]`, runs inner DP loop
                // with slice bounds check (`panic_bounds_check`), and deallocates (>120 insts).
                fb.switch_to_block(lev_entry);
                let buf = fb
                    .call(alloc_zeroed, &[m, eight], TypeId::PTR, None, None)
                    .unwrap();
                let dp_init = emit_arith_chain(&mut fb, j_total, one, 20);
                fb.jump(dp_hdr);

                fb.switch_to_block(dp_hdr);
                let (kp, k) = fb.phi(TypeId::I64, &[(lev_entry, z)]);
                let (dp_ap, dp_acc) = fb.phi(TypeId::I64, &[(lev_entry, dp_init)]);
                let k_more = fb.icmp(ICmpPred::Ult, k, m);
                fb.branch(k_more, dp_body, lev_done);

                fb.switch_to_block(dp_body);
                let in_bounds = fb.icmp(ICmpPred::Ult, k, m);
                fb.branch(in_bounds, dp_ok, dp_panic);

                fb.switch_to_block(dp_panic);
                fb.set_block_cold(dp_panic, true);
                fb.call(panic_bounds, &[k, m], TypeId::VOID, None, None);
                fb.unreachable();

                fb.switch_to_block(dp_ok);
                let next_dp = emit_arith_chain(&mut fb, dp_acc, one, 75);
                let next_k = fb.add(k, one);
                fb.add_phi_incoming(kp, dp_ok, next_k);
                fb.add_phi_incoming(dp_ap, dp_ok, next_dp);
                fb.jump(dp_hdr);

                fb.switch_to_block(lev_done);
                fb.call(dealloc, &[buf, m, eight], TypeId::VOID, None, None);
                fb.jump(j_latch);

                fb.switch_to_block(j_latch);
                let latch_bypass_pred = cont_bb.unwrap_or(j_body);
                let (_, j_next_total) =
                    fb.phi(TypeId::I64, &[(latch_bypass_pred, j_total), (lev_done, dp_acc)]);
                let next_j = fb.add(j, one);
                fb.add_phi_incoming(jp, j_latch, next_j);
                fb.add_phi_incoming(jtp, j_latch, j_next_total);
                fb.jump(j_hdr);

                fb.switch_to_block(i_latch);
                let next_i = fb.add(i, one);
                fb.add_phi_incoming(ip, i_latch, next_i);
                fb.add_phi_incoming(tp, i_latch, j_total);
                fb.jump(i_hdr);

                fb.switch_to_block(exit);
                fb.ret(&[total]);
                fb.finish();
            }

            let mut module = mb.finish();
            verify_module(&module).unwrap();
            assert!(
                live_inst_count(&module, fid) > 130,
                "caller must exceed LARGE_CALLER_MIN_INSTS"
            );

            let mut cache = AnalysisCache::new();
            let pres = HotFastPathSplitPass
                .run(&mut module, &cfg_o3, &mut cache, None)
                .unwrap();
            assert_eq!(
                pres,
                crate::pipeline::PreservedAnalyses::ALL,
                "levenshtein hot DP loop after `if i == j {{ continue; }}` must NEVER be split (separate_continue={use_separate_continue_block})"
            );
            assert_eq!(module.functions.len(), 1);
            verify_module(&module).unwrap();
        }
    }

    #[test]
    fn loop_carried_stack_slot_without_lifetime_start_is_never_cloned() {
        // Soundness regression test: when `R` is inside a loop (`pred_max_loop_depth > 0`),
        // a `StackSlot` whose touches are all inside `R` MUST NOT be cloned into `helper`'s
        // local stack frame unless `slot` has a `LifetimeStart` inside `R` dominating every
        // touch of `slot` in `R` (and preceding all other touches in that block).
        let target = test_target();
        let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        #[derive(Copy, Clone, PartialEq, Eq)]
        enum Mode {
            /// 8B scalar slot, NO LifetimeStart -> carries state across loop iterations; must NOT clone or split.
            ScalarCarriedNoLs,
            /// 128B (>64B) buffer slot, NO LifetimeStart -> carries state across loop iterations;
            /// may outline ONLY by passing caller's slot pointer via `live_in` (0 cloned slots!).
            LargeBufCarriedNoLs,
            /// 8B scalar slot with `Load` BEFORE `LifetimeStart` in `R_entry` -> must NOT clone!
            LoadBeforeLsInEntry,
            /// 8B scalar slot with `LifetimeStart` dominating all uses in `R` -> cleanly clones!
            DominatingLsInEntry,
        }

        for mode in [
            Mode::ScalarCarriedNoLs,
            Mode::LargeBufCarriedNoLs,
            Mode::LoadBeforeLsInEntry,
            Mode::DominatingLsInEntry,
        ] {
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function(
                "loop_slot_case",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(fid);
                let n = fb.param(0);
                let slot_size = if mode == Mode::LargeBufCarriedNoLs {
                    128
                } else {
                    8
                };
                let slot = fb.create_slot(slot_size, 8);

                let bb0 = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let cold_entry = fb.create_block();
                let cold_init = fb.create_block();
                let cold_load = fb.create_block();
                let cold_tail = fb.create_block();
                let latch = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(bb0);
                let slot_ptr = fb.addr_of_slot(slot);
                let z = fb.const_int(TypeId::I64, 0);
                let one = fb.const_int(TypeId::I64, 1);
                let three = fb.const_int(TypeId::I64, 3);
                let pre = emit_arith_chain(&mut fb, n, one, 16);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (ip, i) = fb.phi(TypeId::I64, &[(bb0, z)]);
                let (ap, acc) = fb.phi(TypeId::I64, &[(bb0, pre)]);
                let more = fb.icmp(ICmpPred::Ult, i, n);
                fb.branch(more, body, exit);

                fb.switch_to_block(body);
                let take_cold = fb.icmp(ICmpPred::Ugt, i, z);
                fb.set_branch_weight(body, 1, 2000);
                fb.branch(take_cold, cold_entry, latch);

                // Cold region inside loop (`pred_max_loop_depth == 1`).
                fb.switch_to_block(cold_entry);
                fb.set_block_cold(cold_entry, true);
                let is_first = fb.icmp(ICmpPred::Eq, i, one);
                match mode {
                    Mode::ScalarCarriedNoLs | Mode::LargeBufCarriedNoLs => {
                        // On i == 1, initialize slot without reading uninit memory;
                        // on i > 1, load the value carried across iterations in `slot`!
                        fb.branch(is_first, cold_init, cold_load);
                    }
                    Mode::LoadBeforeLsInEntry => {
                        // Non-dominating `LifetimeStart` in `cold_init` only (`cold_load` reads
                        // previous iteration before any `LifetimeStart`).
                        fb.branch(is_first, cold_init, cold_load);
                    }
                    Mode::DominatingLsInEntry => {
                        fb.lifetime_start(slot);
                        fb.store(slot_ptr, acc, 8);
                        fb.branch(is_first, cold_init, cold_load);
                    }
                }

                fb.switch_to_block(cold_init);
                fb.set_block_cold(cold_init, true);
                let v_init = match mode {
                    Mode::LoadBeforeLsInEntry => {
                        fb.lifetime_start(slot);
                        acc
                    }
                    Mode::DominatingLsInEntry => fb.load(slot_ptr, TypeId::I64, 8),
                    _ => acc,
                };
                fb.jump(cold_tail);

                fb.switch_to_block(cold_load);
                fb.set_block_cold(cold_load, true);
                let v_load = fb.load(slot_ptr, TypeId::I64, 8);
                fb.jump(cold_tail);

                fb.switch_to_block(cold_tail);
                fb.set_block_cold(cold_tail, true);
                let (_, val_in) = fb.phi(TypeId::I64, &[(cold_init, v_init), (cold_load, v_load)]);
                let updated = emit_arith_chain(&mut fb, val_in, three, 45);
                fb.store(slot_ptr, updated, 8);
                if mode == Mode::DominatingLsInEntry {
                    fb.lifetime_end(slot);
                }
                fb.jump(latch);

                fb.switch_to_block(latch);
                let (_, next_acc) = fb.phi(TypeId::I64, &[(body, acc), (cold_tail, updated)]);
                let next_i = fb.add(i, one);
                fb.add_phi_incoming(ip, latch, next_i);
                fb.add_phi_incoming(ap, latch, next_acc);
                fb.jump(hdr);

                fb.switch_to_block(exit);
                fb.ret(&[acc]);
                fb.finish();
            }

            let mut module = mb.finish();
            verify_module(&module).unwrap();

            let before_interp = Interpreter::new(&module, InterpConfig::default())
                .run(fid, &[InterpValue::i64(5)])
                .unwrap();

            let mut cache = AnalysisCache::new();
            let pres = HotFastPathSplitPass
                .run(&mut module, &cfg_o3, &mut cache, None)
                .unwrap();
            verify_module(&module).unwrap();

            match mode {
                Mode::ScalarCarriedNoLs | Mode::LoadBeforeLsInEntry => {
                    assert_eq!(
                        pres,
                        crate::pipeline::PreservedAnalyses::ALL,
                        "loop-carried 8B slot without dominating LifetimeStart must NOT be cloned or split"
                    );
                    assert_eq!(module.functions.len(), 1);
                }
                Mode::LargeBufCarriedNoLs => {
                    assert_eq!(pres, crate::pipeline::PreservedAnalyses::NONE);
                    assert_eq!(module.functions.len(), 2);
                    let helper = module
                        .functions
                        .iter()
                        .find(|f| f.name.contains(".__wz_cold_"))
                        .unwrap();
                    assert_eq!(
                        helper.slots.len(),
                        0,
                        "loop-carried >64B slot without LifetimeStart must be passed by pointer, NEVER cloned"
                    );
                }
                Mode::DominatingLsInEntry => {
                    assert_eq!(pres, crate::pipeline::PreservedAnalyses::NONE);
                    assert_eq!(module.functions.len(), 2);
                    let helper = module
                        .functions
                        .iter()
                        .find(|f| f.name.contains(".__wz_cold_"))
                        .unwrap();
                    assert_eq!(
                        helper.slots.len(),
                        1,
                        "in-loop slot with dominating LifetimeStart must clone cleanly into helper"
                    );
                }
            }

            let after = Interpreter::new(&module, InterpConfig::default())
                .run(fid, &[InterpValue::i64(5)])
                .unwrap();
            assert_same_outcome(&after, &before_interp);
        }
    }

    #[test]
    fn network_update_pattern_splits_fallback_with_dyn_indexed_slots_and_preserves_fast_arms() {
        // Modeled on Stardust's `Network::update`:
        // - Two small (12B) `NoEscape` scratch arrays `added`/`removed` written via dynamic
        //   `PtrOffset` (`idx * 3`) in an outer diff loop;
        // - Outer perspective loop (`for p in 0..2`) containing `match (n_add, n_sub)`:
        //   * `(1, 1)` -> fast loop 1 (with cold bounds-check panic block)
        //   * `(1, 2)` -> fast loop 2 (with cold bounds-check panic block)
        //   * `_`      -> heavy multi-row fallback arm (`outside_preds = 2`, inner loop reading
        //                 `added`/`removed`, plus an `R`-local scratch slot with dominating
        //                 `LifetimeStart`/`LifetimeEnd`).
        // Confirms:
        // 1. ONLY the `(adds, subs)` fallback arm outlines (neither fast arm nor diff loop splits).
        // 2. The outlined helper keeps `meta.cold == false` + `meta.no_inline == true` so its
        //    own inner loop stays `Tier::Hot`, while its caller trampoline is marked `cold = true`.
        // 3. `wz_ir::interp` produces bit-identical results across all fast & fallback inputs,
        //    with zero extra steps on the `(1, 1)` and `(1, 2)` fast paths.
        let target = test_target();
        let cfg_o3 = OptPipelineConfig::for_level(OptLevel::Aggressive, target);

        let mut mb = ModuleBuilder::new(target);
        let panic_bounds = mb.declare_extern(
            "core::panicking::panic_bounds_check",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::Rust),
        );

        let fid = mb.declare_function(
            "network_update_like",
            vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let h = fb.param(0);
            let n_add = fb.param(1);
            let n_sub = fb.param(2);
            let seed = fb.param(3);

            // `added: [u8; 12]` and `removed: [u8; 12]` (`NoEscape`, dynamically indexed!).
            let added_slot = fb.create_slot(12, 1);
            let removed_slot = fb.create_slot(12, 1);
            // `R`-local scratch slot inside the fallback arm (with dominating LifetimeStart).
            let fb_scratch_slot = fb.create_slot(8, 8);

            let bb0 = fb.create_block();
            let diff_hdr = fb.create_block();
            let diff_body = fb.create_block();
            let diff_skip = fb.create_block();
            let diff_work = fb.create_block();
            let diff_done = fb.create_block();
            let persp_hdr = fb.create_block();
            let check_add = fb.create_block();
            let check_sub1 = fb.create_block();
            let check_sub2 = fb.create_block();
            let fast1_entry = fb.create_block();
            let fast1_hdr = fb.create_block();
            let fast1_body = fb.create_block();
            let fast1_ok = fb.create_block();
            let fast1_panic = fb.create_block();
            let fast1_done = fb.create_block();
            let fast2_entry = fb.create_block();
            let fast2_hdr = fb.create_block();
            let fast2_body = fb.create_block();
            let fast2_ok = fb.create_block();
            let fast2_panic = fb.create_block();
            let fast2_done = fb.create_block();
            let fb_entry = fb.create_block();
            let fb_hdr = fb.create_block();
            let fb_body = fb.create_block();
            let fb_done = fb.create_block();
            let persp_latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(bb0);
            let added_ptr = fb.addr_of_slot(added_slot);
            let removed_ptr = fb.addr_of_slot(removed_slot);
            let fb_scratch_ptr = fb.addr_of_slot(fb_scratch_slot);
            let z = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let two = fb.const_int(TypeId::I64, 2);
            let three = fb.const_int(TypeId::I64, 3);
            let four = fb.const_int(TypeId::I64, 4);
            let z8 = fb.const_int(TypeId::I8, 0);
            // Zero-initialize `added` and `removed`.
            let c12 = fb.const_int(TypeId::I64, 12);
            fb.memset(added_ptr, z8, c12, 1, false);
            fb.memset(removed_ptr, z8, c12, 1, false);
            fb.jump(diff_hdr);

            // Top diff loop: dynamically indexes `added[idx * 3]` and `removed[idx * 3]`,
            // guarded by a trivial `continue` bypass (`diff_skip`) just like `Network::update` `bb66`.
            fb.switch_to_block(diff_hdr);
            let (dp_i, di) = fb.phi(TypeId::I64, &[(bb0, z)]);
            let d_more = fb.icmp(ICmpPred::Ult, di, four);
            fb.branch(d_more, diff_body, diff_done);

            fb.switch_to_block(diff_body);
            let is_unused = fb.icmp(ICmpPred::Uge, di, four);
            fb.branch(is_unused, diff_skip, diff_work);

            fb.switch_to_block(diff_skip);
            let next_di_skip = fb.add(di, one);
            fb.add_phi_incoming(dp_i, diff_skip, next_di_skip);
            fb.jump(diff_hdr);

            fb.switch_to_block(diff_work);
            let byte_off = fb.mul(di, three);
            let add_elem = fb.ptr_offset(added_ptr, byte_off);
            let rem_elem = fb.ptr_offset(removed_ptr, byte_off);
            let v_add = fb.add(seed, di);
            let v_add8 = fb.cast(Opcode::Trunc, v_add, TypeId::I8);
            fb.store(add_elem, v_add8, 1);
            let v_rem = fb.add(v_add, one);
            let v_rem8 = fb.cast(Opcode::Trunc, v_rem, TypeId::I8);
            fb.store(rem_elem, v_rem8, 1);
            let next_di = fb.add(di, one);
            fb.add_phi_incoming(dp_i, diff_work, next_di);
            fb.jump(diff_hdr);

            fb.switch_to_block(diff_done);
            fb.jump(persp_hdr);

            // Outer perspective loop (`for p in 0..2`, depth 1).
            fb.switch_to_block(persp_hdr);
            let (pp, p) = fb.phi(TypeId::I64, &[(diff_done, z)]);
            let (ap, acc) = fb.phi(TypeId::I64, &[(diff_done, z)]);
            let p_more = fb.icmp(ICmpPred::Ult, p, two);
            fb.branch(p_more, check_add, exit);

            fb.switch_to_block(check_add);
            let add_is_1 = fb.icmp(ICmpPred::Eq, n_add, one);
            fb.branch(add_is_1, check_sub1, fb_entry);

            fb.switch_to_block(check_sub1);
            let sub_is_1 = fb.icmp(ICmpPred::Eq, n_sub, one);
            fb.branch(sub_is_1, fast1_entry, check_sub2);

            fb.switch_to_block(check_sub2);
            let sub_is_2 = fb.icmp(ICmpPred::Eq, n_sub, two);
            fb.branch(sub_is_2, fast2_entry, fb_entry);

            // Fast arm 1: `(1, 1)` loop reading `added[0]` and `removed[0]`, with cold bounds check.
            fb.switch_to_block(fast1_entry);
            let a0_b = fb.load(added_ptr, TypeId::I8, 1);
            let a0 = fb.cast(Opcode::ZExt, a0_b, TypeId::I64);
            let r0_b = fb.load(removed_ptr, TypeId::I8, 1);
            let r0 = fb.cast(Opcode::ZExt, r0_b, TypeId::I64);
            let f1_delta = fb.sub(a0, r0);
            fb.jump(fast1_hdr);

            fb.switch_to_block(fast1_hdr);
            let (f1_ip, f1_i) = fb.phi(TypeId::I64, &[(fast1_entry, z)]);
            let (f1_ap, f1_acc) = fb.phi(TypeId::I64, &[(fast1_entry, acc)]);
            let f1_more = fb.icmp(ICmpPred::Ult, f1_i, h);
            fb.branch(f1_more, fast1_body, fast1_done);

            fb.switch_to_block(fast1_body);
            let f1_inb = fb.icmp(ICmpPred::Ult, f1_i, h);
            fb.branch(f1_inb, fast1_ok, fast1_panic);

            fb.switch_to_block(fast1_panic);
            fb.set_block_cold(fast1_panic, true);
            fb.call(panic_bounds, &[f1_i, h], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(fast1_ok);
            let f1_next = fb.add(f1_acc, f1_delta);
            let f1_ni = fb.add(f1_i, one);
            fb.add_phi_incoming(f1_ip, fast1_ok, f1_ni);
            fb.add_phi_incoming(f1_ap, fast1_ok, f1_next);
            fb.jump(fast1_hdr);

            fb.switch_to_block(fast1_done);
            fb.jump(persp_latch);

            // Fast arm 2: `(1, 2)` loop reading `added[0]`, `removed[0]`, `removed[3]`, with cold bounds check.
            fb.switch_to_block(fast2_entry);
            let f2_a0_b = fb.load(added_ptr, TypeId::I8, 1);
            let f2_a0 = fb.cast(Opcode::ZExt, f2_a0_b, TypeId::I64);
            let f2_r0_b = fb.load(removed_ptr, TypeId::I8, 1);
            let f2_r0 = fb.cast(Opcode::ZExt, f2_r0_b, TypeId::I64);
            let rem1_ptr = fb.ptr_offset(removed_ptr, three);
            let f2_r1_b = fb.load(rem1_ptr, TypeId::I8, 1);
            let f2_r1 = fb.cast(Opcode::ZExt, f2_r1_b, TypeId::I64);
            let f2_d0 = fb.sub(f2_a0, f2_r0);
            let f2_delta = fb.sub(f2_d0, f2_r1);
            fb.jump(fast2_hdr);

            fb.switch_to_block(fast2_hdr);
            let (f2_ip, f2_i) = fb.phi(TypeId::I64, &[(fast2_entry, z)]);
            let (f2_ap, f2_acc) = fb.phi(TypeId::I64, &[(fast2_entry, acc)]);
            let f2_more = fb.icmp(ICmpPred::Ult, f2_i, h);
            fb.branch(f2_more, fast2_body, fast2_done);

            fb.switch_to_block(fast2_body);
            let f2_inb = fb.icmp(ICmpPred::Ult, f2_i, h);
            fb.branch(f2_inb, fast2_ok, fast2_panic);

            fb.switch_to_block(fast2_panic);
            fb.set_block_cold(fast2_panic, true);
            fb.call(panic_bounds, &[f2_i, h], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(fast2_ok);
            let f2_next = fb.add(f2_acc, f2_delta);
            let f2_ni = fb.add(f2_i, one);
            fb.add_phi_incoming(f2_ip, fast2_ok, f2_ni);
            fb.add_phi_incoming(f2_ap, fast2_ok, f2_next);
            fb.jump(fast2_hdr);

            fb.switch_to_block(fast2_done);
            fb.jump(persp_latch);

            // Multi-row fallback arm (`outside_preds = [check_add, check_sub2]`):
            // reads dynamically-indexed `added` and `removed`, uses an `R`-local scratch slot
            // with dominating `LifetimeStart`/`LifetimeEnd`, and loops over `0..n_add`.
            fb.switch_to_block(fb_entry);
            fb.lifetime_start(fb_scratch_slot);
            let fb_seed = emit_arith_chain(&mut fb, acc, one, 16);
            fb.store(fb_scratch_ptr, fb_seed, 8);
            fb.jump(fb_hdr);

            fb.switch_to_block(fb_hdr);
            let (fb_ip, fb_i) = fb.phi(TypeId::I64, &[(fb_entry, z)]);
            let fb_more = fb.icmp(ICmpPred::Ult, fb_i, n_add);
            fb.branch(fb_more, fb_body, fb_done);

            fb.switch_to_block(fb_body);
            let cur_s = fb.load(fb_scratch_ptr, TypeId::I64, 8);
            let fb_off = fb.mul(fb_i, three);
            let fb_ap = fb.ptr_offset(added_ptr, fb_off);
            let fb_rp = fb.ptr_offset(removed_ptr, fb_off);
            let fb_ab = fb.load(fb_ap, TypeId::I8, 1);
            let fb_rb = fb.load(fb_rp, TypeId::I8, 1);
            let fb_a = fb.cast(Opcode::ZExt, fb_ab, TypeId::I64);
            let fb_r = fb.cast(Opcode::ZExt, fb_rb, TypeId::I64);
            let fb_step = fb.add(fb_a, fb_r);
            let fb_tmp = fb.add(cur_s, fb_step);
            let fb_heavy = emit_arith_chain(&mut fb, fb_tmp, n_sub, 30);
            let fb_next = fb.add(fb_heavy, h);
            fb.store(fb_scratch_ptr, fb_next, 8);
            let fb_ni = fb.add(fb_i, one);
            fb.add_phi_incoming(fb_ip, fb_body, fb_ni);
            fb.jump(fb_hdr);

            fb.switch_to_block(fb_done);
            let fb_res = fb.load(fb_scratch_ptr, TypeId::I64, 8);
            fb.lifetime_end(fb_scratch_slot);
            fb.jump(persp_latch);

            fb.switch_to_block(persp_latch);
            let (_, next_acc) = fb.phi(
                TypeId::I64,
                &[(fast1_done, f1_acc), (fast2_done, f2_acc), (fb_done, fb_res)],
            );
            let next_p = fb.add(p, one);
            fb.add_phi_incoming(pp, persp_latch, next_p);
            fb.add_phi_incoming(ap, persp_latch, next_acc);
            fb.jump(persp_hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }

        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let cases = [
            // Fast path 1: `(1, 1)`
            [
                InterpValue::i64(4),
                InterpValue::i64(1),
                InterpValue::i64(1),
                InterpValue::i64(10),
            ],
            // Fast path 2: `(1, 2)`
            [
                InterpValue::i64(4),
                InterpValue::i64(1),
                InterpValue::i64(2),
                InterpValue::i64(10),
            ],
            // Fallback via pred 1 (`n_add == 2 != 1`)
            [
                InterpValue::i64(4),
                InterpValue::i64(2),
                InterpValue::i64(1),
                InterpValue::i64(10),
            ],
            // Fallback via pred 2 (`n_add == 1, n_sub == 3`)
            [
                InterpValue::i64(4),
                InterpValue::i64(1),
                InterpValue::i64(3),
                InterpValue::i64(10),
            ],
        ];
        let before: Vec<_> = cases
            .iter()
            .map(|args| {
                Interpreter::new(&module, InterpConfig::default())
                    .run(fid, args)
                    .unwrap()
            })
            .collect();

        let insts_before = live_inst_count(&module, fid);
        let mut cache = AnalysisCache::new();
        let pres = HotFastPathSplitPass
            .run(&mut module, &cfg_o3, &mut cache, None)
            .unwrap();
        assert_eq!(pres, crate::pipeline::PreservedAnalyses::NONE);
        verify_module(&module).unwrap();

        // Exactly 1 helper (the multi-row fallback arm ONLY — neither fast loop nor diff loop!).
        assert_eq!(
            module.functions.len(),
            2,
            "expected exactly 1 outlined fallback helper"
        );
        let insts_after = live_inst_count(&module, fid);
        assert!(
            insts_after + 40 < insts_before,
            "expected hot caller to shrink substantially: before={insts_before}, after={insts_after}"
        );

        let helper = module
            .functions
            .iter()
            .find(|f| f.name.contains(".__wz_cold_"))
            .expect("expected outlined fallback helper");
        assert!(!helper.meta.cold, "heuristic fallback helper must not be meta.cold");
        assert!(helper.meta.no_inline, "outlined helper must be meta.no_inline");
        assert_eq!(
            helper.slots.len(),
            1,
            "R-local scratch slot with dominating LifetimeStart must clone while added/removed pass by ptr"
        );

        // Confirm `ColdTierMap` classifies the helper's own inner loop as `Tier::Hot` (not poisoned!).
        let h_cfg = crate::analysis::CfgInfo::compute(helper);
        let h_dom = crate::analysis::DomTree::compute(helper, &h_cfg);
        let h_pdom = crate::analysis::PostDomTree::compute(helper, &h_cfg);
        let h_loops = crate::analysis::LoopForest::compute(helper, &h_cfg, &h_dom);
        let h_tiers = crate::analysis::ColdTierMap::compute(helper, Some(&module), &h_cfg, &h_pdom, &h_loops);
        assert!(
            h_tiers.tiers.contains(&crate::analysis::Tier::Hot),
            "outlined heuristic fallback helper's own inner loop must remain Tier::Hot"
        );

        // Verify bit-identical interpreter results across all fast & fallback cases,
        // and confirm ZERO extra steps on the `(1, 1)` and `(1, 2)` fast paths!
        for (idx, (args, expected)) in cases.iter().zip(before.iter()).enumerate() {
            let after = Interpreter::new(&module, InterpConfig::default())
                .run(fid, args)
                .unwrap();
            assert_same_outcome(&after, expected);
            if idx < 2 {
                assert_eq!(
                    after.steps_executed, expected.steps_executed,
                    "fast path case {idx} must stay 100% inline with zero extra steps"
                );
            }
        }
    }
}
