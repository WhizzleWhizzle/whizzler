//! Loop-invariant store sinking for [`LicmPass`](super::licm::LicmPass).
//!
//! Sinks non-volatile loop-invariant stores that are written exclusively in the
//! unique backedge latch (`latch != header`) and never read or aliased anywhere
//! inside an innermost pure/load-only loop (for example `serde_json`'s
//! whitespace-skipping loop, which updates `self.index` at `[de + 0x28]` on
//! every byte without reading it back inside the loop).
//!
//! Soundness:
//! - Only fires on safe `NO_ALIAS` parameters (`param_safe`) or `NoEscape` stack
//!   slots so no aliasing load/store can observe the deferred write inside the loop.
//! - On exits leaving from `latch` (after the store ran), the final value is
//!   written unconditionally once on the split exit edge.
//! - On exits leaving from any other loop block (e.g. `header`, where 0 backedges
//!   may have executed), a loop-carried `dirty: i1` `Phi` guards the exit writeback
//!   so zero-iteration exits perform zero memory writes (never introducing a data
//!   race on read-only paths).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, Inst, InstFlags, InstId, Module, Opcode, TypeId,
    ValueFlags, ValueId,
};

use crate::analysis::alias::{
    PtrDecomp, alias_decomposed_with_param_safe, compute_noalias_param_safe_in_blocks,
    decompose_ptr, ptr_base_noescape_slot, ptr_base_param, ptr_base_safe_noalias_param,
    ptr_base_slot,
};
use crate::analysis::{AliasResult, CfgInfo, DomTree, EscapeKind, FnEffectSummary, LoopInfo};

use super::licm::{is_ptr_loop_invariant, materialize_split_preheader};
use super::util::{
    insert_const_int_before, rename_phi_pred, replace_terminator_target,
    replace_use_in_inst, unlink_inst_clean,
};

const MAX_STORE_SINK_BLOCKS: usize = 16;

/// Returns `true` when `Memcpy`/`Memmove`/`Memset` has a small constant byte length
/// (`<= 64`) that lowers inline without clobbering caller-saved vector registers.
pub(super) fn is_small_const_memop(func: &Function, inst: &Inst) -> bool {
    let ops = func.inst_raw_operands(inst);
    let Some(&len_raw) = ops.get(2) else { return false };
    let Some(meta) = func.value_meta(ValueId::new(len_raw)) else { return false };
    if meta.flags.contains(ValueFlags::IS_PARAM) { return false; }
    let Some(def) = func.insts.get(meta.def as usize) else { return false };
    def.op == Opcode::ConstInt
        && matches!(func.aux_consts.get(def.ops_start as usize), Some(wz_ir::ConstData::Int(n)) if *n <= 64)
}

/// Returns `(has_any_call, has_hot_call)` across `blocks` (where a hot call is
/// a `Call`/`Invoke`/`IndirectCall`/`TailCall` in a non-cold block).
pub(super) fn classify_loop_calls(func: &Function, blocks: &[BlockId]) -> (bool, bool) {
    let mut has_call = false;
    for &b in blocks {
        let is_cold = func.blocks[b.index()].cold;
        for id in func.block_insts(b) {
            if matches!(
                func.insts[id.index()].op,
                Opcode::Call | Opcode::Invoke | Opcode::IndirectCall | Opcode::TailCall
            ) {
                has_call = true;
                if !is_cold {
                    return (true, true);
                }
            }
        }
    }
    (has_call, false)
}

/// Returns `true` when speculatively hoisting `inst` out of `!guaranteed` block
/// `bb` into the preheader of `lp` is profitable and unlikely to blow live-across-loop
/// register pressure or execute dead switch-arm work.
#[allow(clippy::too_many_arguments)]
pub(super) fn allow_speculative_hoist(
    func: &Function,
    dom: &DomTree,
    lp: &LoopInfo,
    bb: BlockId,
    inst: &Inst,
    loop_has_hot_call: bool,
    spec_hoisted: usize,
    ptr_bytes: u32,
) -> bool {
    if func.blocks[bb.index()].cold {
        return false;
    }
    let dom_all_latches =
        !lp.latches.is_empty() && lp.latches.iter().all(|&lb| dom.dominates(bb, lb));
    if dom_all_latches {
        return !loop_has_hot_call || spec_hoisted < 16;
    }
    if loop_has_hot_call {
        return false;
    }
    if lp.blocks.len() <= 16 {
        return spec_hoisted < 16;
    }
    if inst.op == Opcode::Load {
        return super::licm::allow_large_loop_load(func, inst, spec_hoisted, ptr_bytes);
    }
    spec_hoisted < 8
        && !matches!(
            inst.op,
            Opcode::Mul
                | Opcode::UDiv
                | Opcode::SDiv
                | Opcode::URem
                | Opcode::SRem
                | Opcode::FDiv
                | Opcode::FRem
                | Opcode::Select
        )
}

/// Returns `true` if `inst` consumes a live register/value budget when counted
/// toward speculative hoist limits.
#[inline]
pub(super) fn counts_toward_spec_budget(op: Opcode) -> bool {
    !matches!(
        op,
        Opcode::ConstInt | Opcode::ConstZero | Opcode::ConstFloat | Opcode::ConstUndef | Opcode::Bitcast
    )
}

pub(super) fn rewrite_phi_pred_pair(
    func: &mut Function,
    bb: BlockId,
    old_pred: BlockId,
    new_pred1: BlockId,
    new_pred2: BlockId,
) {
    let phis: Vec<InstId> = func
        .block_insts(bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for pid in phis {
        let inst = func.insts[pid.index()];
        let ops = func.inst_raw_operands(&inst);
        let mut words = Vec::with_capacity(ops.len() + 2);
        let mut changed = false;
        let mut i = 0;
        while i + 1 < ops.len() {
            if ops[i] == old_pred.raw() {
                changed = true;
                words.push(new_pred1.raw());
                words.push(ops[i + 1]);
                words.push(new_pred2.raw());
                words.push(ops[i + 1]);
            } else {
                words.push(ops[i]);
                words.push(ops[i + 1]);
            }
            i += 2;
        }
        if changed {
            let (ops_start, ops_len) = func.push_operands(&words);
            func.insts[pid.index()].ops_start = ops_start;
            func.insts[pid.index()].ops_len = ops_len;
        }
    }
}

/// Returns `true` when `iid` in block `bb` is a cold/rare growth barrier (e.g. `RawVec::grow_one`
/// or a block marked `cold`) so promoting read-only fields across it is strongly profitable.
pub(super) fn is_cold_barrier_inst(
    func: &Function,
    module: Option<&Module>,
    bb: BlockId,
    iid: InstId,
) -> bool {
    if func.blocks[bb.index()].cold {
        return true;
    }
    let inst = &func.insts[iid.index()];
    if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
        return false;
    }
    let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
        return false;
    };
    let CallTarget::Direct(cid) = cd.target else {
        return false;
    };
    let Some(m) = module else {
        return false;
    };
    if m.defined_func(cid)
        .is_some_and(|f| f.meta.cold || f.meta.no_inline)
    {
        return true;
    }
    let name = m.func_name(cid).unwrap_or("");
    (name.contains("RawVec") || name.contains("raw_vec") || name.contains("VecDeque"))
        && (name.contains("grow") || name.contains("reserve"))
}

/// Returns `true` if `topo` contains at least one cold `Call`/`Invoke` barrier (enabling
/// load-only cold-barrier field promotion for e.g. `Vec::cap` and `Vec::ptr`).
pub(super) fn loop_has_cold_barrier(
    func: &Function,
    module: Option<&Module>,
    topo: &[BlockId],
) -> bool {
    for &bb in topo {
        for iid in func.block_insts(bb) {
            let op = func.insts[iid.index()].op;
            if matches!(op, Opcode::Call | Opcode::Invoke)
                && is_cold_barrier_inst(func, module, bb, iid)
            {
                return true;
            }
        }
    }
    false
}

/// Returns `true` if a loop-invariant load-only field (`!has_store`, `!barriers.is_empty()`)
/// may be profitably promoted across cold barriers (`barriers.len() <= 2`, every barrier is
/// cold/grow, and at least one hot load exists outside barrier blocks).
#[allow(clippy::too_many_arguments)]
pub(super) fn allow_readonly_barrier_promote(
    func: &Function,
    module: Option<&Module>,
    topo: &[BlockId],
    barriers: &FxHashSet<InstId>,
    matching_ptrs: &FxHashSet<ValueId>,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    ptr: ValueId,
) -> bool {
    if barriers.is_empty() || barriers.len() > 2 {
        return false;
    }
    let eligible_base = ptr_base_slot(func, ptr)
        .is_some_and(|s| matches!(escapes.get(s.index()), Some(EscapeKind::NoEscape | EscapeKind::ArgEscape)))
        || ptr_base_safe_noalias_param(func, param_safe, ptr).is_some();
    if !eligible_base {
        return false;
    }
    let mut barrier_bbs: FxHashSet<BlockId> = FxHashSet::default();
    for &biid in barriers {
        let b = func.inst_links[biid.index()].block;
        if !b.is_valid() || !is_cold_barrier_inst(func, module, b, biid) {
            return false;
        }
        barrier_bbs.insert(b);
    }
    for &bb in topo {
        if func.blocks[bb.index()].cold || barrier_bbs.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Load
                && func
                    .inst_raw_operands(inst)
                    .first()
                    .is_some_and(|&r| matching_ptrs.contains(&ValueId::new(r)))
            {
                return true;
            }
        }
    }
    false
}

/// Splits any critical normal continuation edge `(invoke_bb -> normal_bb)` of a barrier
/// `Invoke` where `normal_bb` is inside `loop_blocks` and has multiple predecessors (such as
/// `if len == cap { Invoke RawVec::grow_one } -> write_elem`), inserting a cold trampoline
/// block `pad_bb` with sole predecessor `invoke_bb` so post-barrier reloads execute strictly
/// on the cold path.
pub(super) fn split_invoke_barrier_critical_edges(
    func: &mut Function,
    barriers: &FxHashSet<InstId>,
    loop_blocks: &mut FxHashSet<BlockId>,
    topo: &mut Vec<BlockId>,
    cur_cfg: &mut CfgInfo,
    cur_dom: &mut Option<DomTree>,
    cfg_changed: &mut bool,
) {
    let mut to_split: Vec<(InstId, BlockId, BlockId)> = Vec::new();
    for &biid in barriers {
        let inst = func.insts[biid.index()];
        if inst.op != Opcode::Invoke {
            continue;
        }
        let ops = func.inst_raw_operands(&inst);
        if ops.len() < 2 {
            continue;
        }
        let invoke_bb = func.inst_links[biid.index()].block;
        let normal_bb = BlockId::new(ops[0]);
        if invoke_bb.is_valid()
            && loop_blocks.contains(&normal_bb)
            && cur_cfg.preds(normal_bb).len() > 1
        {
            to_split.push((biid, invoke_bb, normal_bb));
        }
    }
    if to_split.is_empty() {
        return;
    }
    for (biid, invoke_bb, normal_bb) in to_split {
        let pad_bb = func.create_block();
        func.blocks[pad_bb.index()].cold = true;
        func.blocks[pad_bb.index()].region = func.blocks[invoke_bb.index()].region;
        let (j_start, j_len) = func.push_operands(&[normal_bb.raw()]);
        func.append_inst(
            pad_bb,
            Inst {
                op: Opcode::Jump,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: j_start,
                ops_len: j_len,
                aux: 0,
            },
        );
        let ops_start = func.insts[biid.index()].ops_start as usize;
        func.operand_pool[ops_start] = pad_bb.raw();
        rename_phi_pred(func, normal_bb, invoke_bb, pad_bb);
        loop_blocks.insert(pad_bb);
        if let Some(pos) = topo.iter().position(|&b| b == invoke_bb) {
            topo.insert(pos + 1, pad_bb);
        } else {
            topo.push(pad_bb);
        }
        *cfg_changed = true;
    }
    *cur_cfg = CfgInfo::compute(func);
    *cur_dom = Some(DomTree::compute(func, cur_cfg));
}

/// Returns `true` when `barriers` is non-empty and every in-loop `Load` of `matching_ptrs`
/// is already a post-barrier reload and every in-loop `Store` to `matching_ptrs` is already
/// a pre-barrier flush (direct or via a conditional flush block). Re-promoting such a field
/// emits identical barrier flushes/reloads while stacking duplicate Phis and `dirty` chains.
pub(super) fn only_barrier_flush_and_reload(
    func: &Function,
    cfg_info: &CfgInfo,
    loop_blocks: &FxHashSet<BlockId>,
    matching_ptrs: &FxHashSet<ValueId>,
    barriers: &FxHashSet<InstId>,
) -> bool {
    if barriers.is_empty() {
        return false;
    }
    let is_barrier_reload = |bb: BlockId, load_iid: InstId| -> bool {
        let mut cur = func.inst_links[load_iid.index()].prev;
        while cur.is_valid() {
            if barriers.contains(&cur) {
                return true;
            }
            if !matches!(
                func.insts[cur.index()].op,
                Opcode::Load | Opcode::Phi | Opcode::ConstInt | Opcode::ConstZero
                    | Opcode::PtrOffset | Opcode::Bitcast
            ) {
                return false;
            }
            cur = func.inst_links[cur.index()].prev;
        }
        let preds = cfg_info.preds(bb);
        if preds.len() == 1 {
            let last = func.blocks[preds[0].index()].last_inst;
            if last.is_valid()
                && barriers.contains(&last)
                && func.insts[last.index()].op == Opcode::Invoke
                && func
                    .inst_raw_operands(&func.insts[last.index()])
                    .first()
                    .copied()
                    == Some(bb.raw())
            {
                return true;
            }
        }
        false
    };
    let starts_with_barrier = |bb: BlockId| -> bool {
        let mut steps = 0usize;
        for iid in func.block_insts(bb) {
            if barriers.contains(&iid) {
                return true;
            }
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                continue;
            }
            if steps >= 12 {
                return false;
            }
            steps += 1;
            let ops = func.inst_raw_operands(inst);
            match inst.op {
                Opcode::Store | Opcode::Load
                    if ops
                        .first()
                        .is_some_and(|&r| matching_ptrs.contains(&ValueId::new(r))) =>
                {
                    return false;
                }
                Opcode::ConstInt
                | Opcode::ConstZero
                | Opcode::PtrOffset
                | Opcode::Bitcast
                | Opcode::Add
                | Opcode::Sub
                | Opcode::ZExt
                | Opcode::SExt
                | Opcode::Trunc
                | Opcode::Store
                | Opcode::Load
                | Opcode::ICmp
                | Opcode::Select
                | Opcode::Or
                | Opcode::And
                | Opcode::Xor
                | Opcode::Not => {}
                _ => return false,
            }
        }
        false
    };
    let is_barrier_flush = |store_iid: InstId| -> bool {
        let mut cur = func.inst_links[store_iid.index()].next;
        while cur.is_valid() {
            if barriers.contains(&cur) {
                return true;
            }
            let inst = &func.insts[cur.index()];
            if inst.op == Opcode::Jump {
                let Some(&tgt_raw) = func.inst_raw_operands(inst).first() else {
                    return false;
                };
                let tgt = BlockId::new(tgt_raw);
                return loop_blocks.contains(&tgt) && starts_with_barrier(tgt);
            }
            if !matches!(
                inst.op,
                Opcode::Store
                    | Opcode::ConstInt
                    | Opcode::ConstZero
                    | Opcode::PtrOffset
                    | Opcode::Bitcast
            ) {
                return false;
            }
            cur = func.inst_links[cur.index()].next;
        }
        false
    };

    for &bb in loop_blocks {
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.flags.contains(InstFlags::VOLATILE) {
                continue;
            }
            let ops = func.inst_raw_operands(inst);
            let hits = ops
                .first()
                .is_some_and(|&r| matching_ptrs.contains(&ValueId::new(r)));
            if !hits {
                continue;
            }
            match inst.op {
                Opcode::Load if !is_barrier_reload(bb, iid) => return false,
                Opcode::Store if !is_barrier_flush(iid) => return false,
                _ => {}
            }
        }
    }
    true
}

/// Attempts to sink a single loop-invariant store out of an innermost single-latch
/// pure/load-only loop to its exit edges.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_sink_loop_invariant_store(
    func: &mut Function,
    module: Option<&Module>,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    orig_ph: Option<(BlockId, InstId)>,
    split_branch: Option<(BlockId, InstId)>,
    loop_blocks: &FxHashSet<BlockId>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    ptr_bytes: u32,
) -> bool {
    if !lp.children.is_empty() || lp.blocks.len() > MAX_STORE_SINK_BLOCKS {
        return false;
    }
    let [latch] = *lp.latches.as_slice() else {
        return false;
    };
    if latch == lp.header {
        return false;
    }
    if orig_ph.is_none() && split_branch.is_none() {
        return false;
    }

    // Require every loop block to contain only pure instructions, non-volatile loads,
    // and non-volatile stores (no calls, invokes, asm, atomics, traps, divs, EH pads).
    let mut stores: Vec<(BlockId, InstId, ValueId, ValueId, TypeId, u64, u32)> = Vec::new();
    let mut loads: Vec<(ValueId, u64)> = Vec::new();
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op.is_eh_pad() {
                return false;
            }
            match inst.op {
                Opcode::Store => {
                    if inst.flags.contains(InstFlags::VOLATILE) || stores.len() >= 4 {
                        return false;
                    }
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() < 3 {
                        return false;
                    }
                    let ptr = ValueId::new(ops[0]);
                    let val = ValueId::new(ops[1]);
                    let align = ops[2].max(1);
                    let Some(ty) = func.value_type(val) else {
                        return false;
                    };
                    if ty.is_token() || ty.is_pair() {
                        return false;
                    }
                    let Some(sz) = ty.byte_size(ptr_bytes) else {
                        return false;
                    };
                    stores.push((bb, iid, ptr, val, ty, u64::from(sz), align));
                }
                Opcode::Load => {
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        return false;
                    }
                    let ops = func.inst_raw_operands(&inst);
                    if ops.is_empty() || !inst.result.is_valid() {
                        return false;
                    }
                    let ptr = ValueId::new(ops[0]);
                    let Some(ty) = func.value_type(inst.result) else {
                        return false;
                    };
                    let Some(sz) = ty.byte_size(ptr_bytes) else {
                        return false;
                    };
                    loads.push((ptr, u64::from(sz)));
                }
                Opcode::Call
                | Opcode::IndirectCall
                | Opcode::TailCall
                | Opcode::Invoke
                | Opcode::InlineAsm
                | Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicLoad
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg
                | Opcode::Fence
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore
                | Opcode::UDiv
                | Opcode::SDiv
                | Opcode::URem
                | Opcode::SRem
                | Opcode::FPToSI
                | Opcode::FPToUI
                | Opcode::Trap
                | Opcode::Unreachable
                | Opcode::Resume
                | Opcode::CatchSwitch
                | Opcode::CatchRet
                | Opcode::CleanupRet
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd => return false,
                _ => {}
            }
        }
    }
    if stores.is_empty() {
        return false;
    }

    // Collect distinct exit edges `(ex_src, ex_dst)` and reject blocks that target the
    // same `ex_dst` twice (would need multi-arm terminator rewriting) or EH exit targets.
    let mut exit_edges: Vec<(BlockId, BlockId)> = Vec::new();
    for &bb in &lp.blocks {
        let last = func.blocks[bb.index()].last_inst;
        if last.is_invalid() {
            return false;
        }
        let term = func.insts[last.index()];
        if !matches!(term.op, Opcode::Jump | Opcode::Branch | Opcode::Switch) {
            return false;
        }
        let mut seen_out: FxHashSet<BlockId> = FxHashSet::default();
        for succ in func.terminator_succs(&term) {
            if !loop_blocks.contains(&succ) {
                if !seen_out.insert(succ) {
                    return false;
                }
                let first = func.blocks[succ.index()].first_inst;
                if first.is_valid() {
                    let fop = func.insts[first.index()].op;
                    if fop.is_eh_pad() || fop == Opcode::CatchSwitch {
                        return false;
                    }
                }
                exit_edges.push((bb, succ));
            }
        }
    }
    if exit_edges.is_empty() {
        return false;
    }
    // Reject irreducible cycles where `latch` can jump to another in-loop block
    // without going through `lp.header` (every latch successor must be `lp.header` or an exit).
    let latch_term = func.insts[func.blocks[latch.index()].last_inst.index()];
    if func
        .terminator_succs(&latch_term)
        .into_iter()
        .any(|s| s != lp.header && loop_blocks.contains(&s))
    {
        return false;
    }

    let mut decomp_cache: FxHashMap<ValueId, PtrDecomp> = FxHashMap::default();
    let mut loop_param_safe_cache: Option<Vec<bool>> = None;
    let mut chosen: Option<(InstId, ValueId, ValueId, TypeId, u64, u32, PtrDecomp)> = None;
    let mut chosen_param_safe_local = false;
    for (idx, &(sbb, siid, sptr, sval, sty, ssz, salign)) in stores.iter().enumerate() {
        if sbb != latch {
            continue;
        }
        if !is_ptr_loop_invariant(func, sptr, loop_blocks) {
            continue;
        }
        let mut used_local_ps = false;
        let eff_param_safe: &[bool] =
            if ptr_base_safe_noalias_param(func, param_safe, sptr).is_some()
                || ptr_base_noescape_slot(func, escapes, sptr).is_some()
            {
                param_safe
            } else if ptr_base_param(func, sptr).is_some() {
                let lps = loop_param_safe_cache.get_or_insert_with(|| {
                    compute_loop_local_noalias_param_safe(func, cfg_info, lp, effects)
                });
                if ptr_base_safe_noalias_param(func, lps, sptr).is_none() {
                    continue;
                }
                used_local_ps = true;
                lps.as_slice()
            } else {
                continue;
            };
        let d_st = decomp_cache
            .entry(sptr)
            .or_insert_with(|| decompose_ptr(func, module, sptr))
            .clone();

        // Must not alias any other store in the loop.
        let disjoint_stores = stores.iter().enumerate().all(|(j, &(_, _, optr, _, _, osz, _))| {
            if j == idx {
                return true;
            }
            let d_o = decomp_cache
                .entry(optr)
                .or_insert_with(|| decompose_ptr(func, module, optr));
            alias_decomposed_with_param_safe(func, escapes, eff_param_safe, &d_st, ssz, d_o, osz)
                == AliasResult::NoAlias
        });
        if !disjoint_stores {
            continue;
        }

        // Must not alias any load in the loop.
        let disjoint_loads = loads.iter().all(|&(lptr, lsz)| {
            let d_l = decomp_cache
                .entry(lptr)
                .or_insert_with(|| decompose_ptr(func, module, lptr));
            alias_decomposed_with_param_safe(func, escapes, eff_param_safe, &d_st, ssz, d_l, lsz)
                == AliasResult::NoAlias
        });
        if !disjoint_loads {
            continue;
        }

        // Confirm `latch` has only one backedge into `lp.header` (so header Phi has 2 preds).
        let hdr_preds = cfg_info.preds(lp.header);
        if hdr_preds.len() != 2 || !hdr_preds.contains(&latch) {
            continue;
        }

        chosen_param_safe_local = used_local_ps;
        chosen = Some((siid, sptr, sval, sty, ssz, salign, d_st));
        break;
    }

    let Some((store_iid, sptr, sval, sty, ssz, salign, d_st)) = chosen else {
        return false;
    };

    // Check whether a dominating preheader store already wrote `sptr` (e.g. `discard()`
    // storing `self.index + 1` right before a digit/whitespace scan loop). When found,
    // `sptr` is already known-writable with known initial value `init_val`, so we can
    // omit the loop-carried `dirty` flag and write back `val_phi` unconditionally on
    // every exit (letting GVN coalesce `val_phi` with the induction variable).
    let init_scan_bb = orig_ph
        .map(|(b, _)| b)
        .unwrap_or_else(|| split_branch.unwrap().0);
    let eff_ps_for_init: &[bool] = if chosen_param_safe_local {
        loop_param_safe_cache.as_deref().unwrap_or(param_safe)
    } else {
        param_safe
    };
    let preheader_init = find_preheader_init_store(
        func,
        module,
        cfg_info,
        init_scan_bb,
        loop_blocks,
        sptr,
        sty,
        ssz,
        &d_st,
        escapes,
        eff_ps_for_init,
        ptr_bytes,
    );

    // Materialize a dedicated preheader if the loop entered through a `Branch`.
    let (ph, ph_term) = match orig_ph {
        Some(pair) => pair,
        None => {
            let (outside_pred, branch_iid) = split_branch.unwrap();
            let new_ph = materialize_split_preheader(func, outside_pred, branch_iid, lp.header);
            (new_ph, func.blocks[new_ph.index()].last_inst)
        }
    };

    let (dirty_phi, val_phi) = if let Some(init_val) = preheader_init {
        let existing = func
            .block_insts(lp.header)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .find_map(|iid| {
                let inst = &func.insts[iid.index()];
                if func.value_type(inst.result) != Some(sty) {
                    return None;
                }
                let inc = func.phi_incomings(inst);
                (inc.len() == 2
                    && inc.contains(&(ph, init_val))
                    && inc.contains(&(latch, sval)))
                .then_some(inst.result)
            });
        let vp = existing
            .unwrap_or_else(|| emit_phi_at_top(func, lp.header, sty, &[(ph, init_val), (latch, sval)]));
        (None, vp)
    } else {
        let false_c = insert_const_int_before(func, ph_term, TypeId::I1, 0);
        let true_c = insert_const_int_before(func, ph_term, TypeId::I1, 1);
        let zero_val = insert_const_zero_before(func, ph_term, sty);
        let dp = emit_phi_at_top(func, lp.header, TypeId::I1, &[(ph, false_c), (latch, true_c)]);
        let vp = emit_phi_at_top(func, lp.header, sty, &[(ph, zero_val), (latch, sval)]);
        (Some(dp), vp)
    };

    // Remove the in-loop store.
    unlink_inst_clean(func, store_iid);

    // Emit exit writebacks on every exiting edge.
    for (ex_src, ex_dst) in exit_edges {
        let region = func.blocks[ex_dst.index()].region;
        let cold = func.blocks[ex_dst.index()].cold;
        if let Some(dirty_phi) = dirty_phi
            && ex_src != latch
        {
            let chk_bb = func.create_block();
            let wb_bb = func.create_block();
            func.blocks[chk_bb.index()].region = region;
            func.blocks[chk_bb.index()].cold = cold;
            func.blocks[wb_bb.index()].region = region;
            func.blocks[wb_bb.index()].cold = cold;

            let (b_start, b_len) =
                func.push_operands(&[dirty_phi.raw(), wb_bb.raw(), ex_dst.raw()]);
            func.append_inst(
                chk_bb,
                Inst {
                    op: Opcode::Branch,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: b_start,
                    ops_len: b_len,
                    aux: 0,
                },
            );
            append_store_and_jump(func, wb_bb, sptr, val_phi, salign, ex_dst);
            replace_terminator_target(func, ex_src, ex_dst, chk_bb);
            split_phi_pred_into_two(func, ex_dst, ex_src, chk_bb, wb_bb);
        } else {
            let wb_val = if ex_src == latch { sval } else { val_phi };
            let wb_bb = func.create_block();
            func.blocks[wb_bb.index()].region = region;
            func.blocks[wb_bb.index()].cold = cold;
            append_store_and_jump(func, wb_bb, sptr, wb_val, salign, ex_dst);
            replace_terminator_target(func, ex_src, ex_dst, wb_bb);
            rename_phi_pred(func, ex_dst, ex_src, wb_bb);
        }
    }

    true
}

#[allow(clippy::too_many_arguments)]
fn find_preheader_init_store(
    func: &Function,
    module: Option<&Module>,
    cfg_info: &CfgInfo,
    start_bb: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
    sptr: ValueId,
    sty: TypeId,
    ssz: u64,
    d_st: &PtrDecomp,
    escapes: &[EscapeKind],
    param_safe: &[bool],
    ptr_bytes: u32,
) -> Option<ValueId> {
    let mut cur_bb = start_bb;
    for _ in 0..4 {
        if loop_blocks.contains(&cur_bb) {
            return None;
        }
        let mut cur = func.blocks[cur_bb.index()].last_inst;
        while cur.is_valid() {
            let inst = func.insts[cur.index()];
            match inst.op {
                Opcode::Store => {
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        return None;
                    }
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() < 2 {
                        return None;
                    }
                    let ptr = ValueId::new(ops[0]);
                    let val = ValueId::new(ops[1]);
                    let d_cur = decompose_ptr(func, module, ptr);
                    if (ptr == sptr
                        || (d_cur.exact_terms
                            && d_st.exact_terms
                            && d_cur.base == d_st.base
                            && d_cur.const_off == d_st.const_off
                            && d_cur.terms == d_st.terms))
                        && func.value_type(val) == Some(sty)
                    {
                        return Some(val);
                    }
                    let osz = func
                        .value_type(val)
                        .and_then(|t| t.byte_size(ptr_bytes))
                        .map(u64::from)?;
                    if alias_decomposed_with_param_safe(
                        func, escapes, param_safe, d_st, ssz, &d_cur, osz,
                    ) != AliasResult::NoAlias
                    {
                        return None;
                    }
                }
                Opcode::Call
                | Opcode::IndirectCall
                | Opcode::TailCall
                | Opcode::Invoke
                | Opcode::InlineAsm
                | Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg
                | Opcode::Fence
                | Opcode::VecMaskedStore => return None,
                _ => {}
            }
            cur = func.inst_links[cur.index()].prev;
        }
        let preds = cfg_info.preds(cur_bb);
        if preds.len() != 1 || preds[0] == cur_bb {
            break;
        }
        cur_bb = preds[0];
    }
    None
}

/// Computes `NO_ALIAS` parameter safety scanning only blocks that can reach `lp.header`
/// (plus all blocks of `lp`), so post-loop captures such as trailing `parse_number(self)`
/// or cold `error(self)` calls do not prevent sinking loop-invariant stores.
fn compute_loop_local_noalias_param_safe(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) -> Vec<bool> {
    let n_blocks = func.blocks.len();
    let mut seen = vec![false; n_blocks];
    let mut work: Vec<BlockId> = Vec::with_capacity(lp.blocks.len() + 8);
    if lp.header.index() < n_blocks {
        seen[lp.header.index()] = true;
        work.push(lp.header);
    }
    for &b in &lp.blocks {
        if b.index() < n_blocks && !seen[b.index()] {
            seen[b.index()] = true;
            work.push(b);
        }
    }
    let mut idx = 0;
    while idx < work.len() {
        let cur = work[idx];
        idx += 1;
        for &p in cfg_info.preds(cur) {
            if p.index() < n_blocks && cfg_info.is_reachable(p) && !seen[p.index()] {
                seen[p.index()] = true;
                work.push(p);
            }
        }
    }
    compute_noalias_param_safe_in_blocks(func, &work, effects)
}

fn insert_const_zero_before(func: &mut Function, before: InstId, ty: TypeId) -> ValueId {
    let est = func.insts.len() as u32;
    let vid = func.alloc_value(est, ty, ValueFlags::CONST);
    let iid = func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ConstZero,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn emit_phi_at_top(
    func: &mut Function,
    bb: BlockId,
    ty: TypeId,
    incomings: &[(BlockId, ValueId)],
) -> ValueId {
    let mut words = Vec::with_capacity(incomings.len() * 2);
    for &(pred, val) in incomings {
        words.push(pred.raw());
        words.push(val.raw());
    }
    let (ops_start, ops_len) = func.push_operands(&words);
    let est_iid = InstId::from_usize(func.insts.len());
    let vid = func.alloc_value(est_iid.raw(), ty, ValueFlags::NONE);
    let phi = Inst {
        op: Opcode::Phi,
        flags: InstFlags::NONE,
        result: vid,
        ops_start,
        ops_len,
        aux: 0,
    };
    let first = func.blocks[bb.index()].first_inst;
    let actual_iid = if first.is_valid() {
        func.insert_inst_before(first, phi)
    } else {
        func.append_inst(bb, phi)
    };
    func.values[vid.index()].def = actual_iid.raw();
    vid
}

fn append_store_and_jump(
    func: &mut Function,
    bb: BlockId,
    ptr: ValueId,
    val: ValueId,
    align: u32,
    dst: BlockId,
) {
    let (s_start, s_len) = func.push_operands(&[ptr.raw(), val.raw(), align]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Store,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: s_start,
            ops_len: s_len,
            aux: 0,
        },
    );
    let (j_start, j_len) = func.push_operands(&[dst.raw()]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: j_start,
            ops_len: j_len,
            aux: 0,
        },
    );
}

fn split_phi_pred_into_two(
    func: &mut Function,
    bb: BlockId,
    old_pred: BlockId,
    new_pred_a: BlockId,
    new_pred_b: BlockId,
) {
    let mut cur = func.blocks[bb.index()].first_inst;
    while cur.is_valid() {
        if func.insts[cur.index()].op != Opcode::Phi {
            break;
        }
        let ops = func.inst_raw_operands(&func.insts[cur.index()]).to_vec();
        let mut new_ops = Vec::with_capacity(ops.len() + 2);
        let mut i = 0;
        while i + 1 < ops.len() {
            if BlockId::new(ops[i]) == old_pred {
                new_ops.push(new_pred_a.raw());
                new_ops.push(ops[i + 1]);
                new_ops.push(new_pred_b.raw());
                new_ops.push(ops[i + 1]);
            } else {
                new_ops.push(ops[i]);
                new_ops.push(ops[i + 1]);
            }
            i += 2;
        }
        let (os, ol) = func.push_operands(&new_ops);
        func.insts[cur.index()].ops_start = os;
        func.insts[cur.index()].ops_len = ol;
        cur = func.inst_links[cur.index()].next;
    }
}

/// Checks whether `val` has any use other than a direct plain or atomic load in the loop.
pub(super) fn has_non_load_use_in_loop(
    func: &Function,
    loop_blocks: &[BlockId],
    val: ValueId,
) -> bool {
    for &b in loop_blocks {
        for iid in func.block_insts(b) {
            let inst = &func.insts[iid.index()];
            if matches!(inst.op, Opcode::Load | Opcode::AtomicLoad) {
                continue;
            }
            let mut found = false;
            crate::passes::util::for_each_inst_value_use(func, inst, |v| {
                if v == val {
                    found = true;
                }
            });
            if found {
                return true;
            }
        }
    }
    false
}

/// Constantizes outside-loop uses of a loop-header exiting `Branch(cond, t_bb, f_bb)`
/// `i1` condition when every predecessor of the post-exit merge block comes exclusively
/// from loop exit edges along which `cond` is provably `0` or `1` (e.g. `parse_decimal`
/// checking whether the loop exited via EOF vs non-digit, eliminating `cset` inside the loop).
pub(super) fn try_constantize_loop_exit_conds(
    func: &mut Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    loop_blocks: &FxHashSet<BlockId>,
) -> bool {
    let changed = sink_single_succ_branch_loads(func, cfg_info, dom, lp, loop_blocks);
    let hdr = lp.header;
    let hdr_term = func.blocks[hdr.index()].last_inst;
    if !hdr_term.is_valid() {
        return changed;
    }
    let term = func.insts[hdr_term.index()];
    if term.op != Opcode::Branch {
        return changed;
    }
    let ops = func.inst_raw_operands(&term);
    if ops.len() < 3 {
        return changed;
    }
    let (cond, t_bb, f_bb) = (
        ValueId::new(ops[0]),
        BlockId::new(ops[1]),
        BlockId::new(ops[2]),
    );
    if t_bb == f_bb || func.value_type(cond) != Some(TypeId::I1) {
        return changed;
    }
    let Some(cmeta) = func.value_meta(cond) else {
        return changed;
    };
    if cmeta.flags.contains(ValueFlags::IS_PARAM)
        || cmeta.flags.contains(ValueFlags::CONST)
    {
        return changed;
    }
    let cdef = InstId::new(cmeta.def);
    if !cdef.is_valid() || func.inst_links[cdef.index()].block != hdr {
        return changed;
    }

    let (out_bb, out_val, in_val) = match (loop_blocks.contains(&t_bb), loop_blocks.contains(&f_bb))
    {
        (true, false) => (f_bb, false, true),
        (false, true) => (t_bb, true, false),
        _ => return changed,
    };

    // Verify `cond` has NO in-loop uses other than `hdr_term`, and collect outside uses.
    let mut outside_uses: Vec<(BlockId, InstId)> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            if iid == hdr_term {
                continue;
            }
            let mut uses_cond = false;
            crate::passes::util::for_each_inst_value_use(func, &func.insts[iid.index()], |v| {
                if v == cond {
                    uses_cond = true;
                }
            });
            if uses_cond {
                if loop_blocks.contains(&bb) {
                    return changed;
                }
                outside_uses.push((bb, iid));
            }
        }
    }
    if outside_uses.is_empty() {
        return changed;
    }

    // Nearest common dominator of all outside-loop use blocks.
    let mut merge_bb = outside_uses[0].0;
    for &(ub, _) in &outside_uses[1..] {
        while !dom.dominates(merge_bb, ub) {
            let Some(idom) = dom.idom(merge_bb) else {
                return changed;
            };
            merge_bb = idom;
        }
    }
    // Walk up single-predecessor non-loop chains (e.g. `bb12` after `cbz count` ->
    // `bb8` post-exit merge) so we place the constant exit Phi at the actual merge block.
    for _ in 0..4 {
        let ps = cfg_info.preds(merge_bb);
        if ps.len() == 1 && !loop_blocks.contains(&ps[0]) {
            let p = ps[0];
            if outside_uses.iter().all(|&(ub, _)| dom.dominates(p, ub)) {
                merge_bb = p;
                continue;
            }
        }
        break;
    }
    if loop_blocks.contains(&merge_bb) {
        return changed;
    }
    // Reject if a `Phi` directly inside `merge_bb` consumes `cond` (would evaluate before our Phi).
    if outside_uses
        .iter()
        .any(|&(ub, iid)| ub == merge_bb && func.insts[iid.index()].op == Opcode::Phi)
    {
        return changed;
    }

    let preds = cfg_info.preds(merge_bb);
    if preds.is_empty() {
        return changed;
    }

    let resolve_pred_val = |start: BlockId| -> Option<bool> {
        if loop_blocks.contains(&start) {
            return if start == hdr {
                (merge_bb == out_bb).then_some(out_val)
            } else {
                Some(in_val)
            };
        }
        // Trace back up to 2 single-predecessor non-loop bridge blocks (e.g. store-sink `wb_bb`).
        let mut cur = start;
        for _ in 0..2 {
            let ps = cfg_info.preds(cur);
            if ps.len() != 1 {
                return None;
            }
            let p = ps[0];
            if loop_blocks.contains(&p) {
                return if p == hdr {
                    (cur == out_bb).then_some(out_val)
                } else {
                    Some(in_val)
                };
            }
            cur = p;
        }
        None
    };

    let mut pred_vals: Vec<(BlockId, bool)> = Vec::with_capacity(preds.len());
    for &p in preds {
        let Some(v) = resolve_pred_val(p) else {
            return changed;
        };
        pred_vals.push((p, v));
    }

    // Materialize `i1` constants in `bb0` (which dominates `merge_bb` and all predecessors).
    let entry_term = func.blocks[0].last_inst;
    if !entry_term.is_valid() {
        return changed;
    }
    let all_same = pred_vals.iter().all(|&(_, v)| v == pred_vals[0].1);
    let replacement = if all_same {
        insert_const_int_before(func, entry_term, TypeId::I1, u128::from(pred_vals[0].1))
    } else {
        let c_false = insert_const_int_before(func, entry_term, TypeId::I1, 0);
        let c_true = insert_const_int_before(func, entry_term, TypeId::I1, 1);
        let incomings: Vec<(BlockId, ValueId)> = pred_vals
            .into_iter()
            .map(|(p, v)| (p, if v { c_true } else { c_false }))
            .collect();
        emit_phi_at_top(func, merge_bb, TypeId::I1, &incomings)
    };

    for &(_, iid) in &outside_uses {
        replace_use_in_inst(func, iid, cond, replacement);
    }

    true
}

#[inline]
fn is_pure_non_writing_op(inst: &Inst) -> bool {
    match inst.op {
        Opcode::Load => !inst.flags.contains(InstFlags::VOLATILE),
        Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::ConstVec
        | Opcode::AddrOfSlot
        | Opcode::AddrOfGlobal
        | Opcode::PtrOffset
        | Opcode::Bitcast
        | Opcode::PtrToInt
        | Opcode::IntToPtr
        | Opcode::ZExt
        | Opcode::SExt
        | Opcode::Trunc
        | Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr
        | Opcode::ICmp
        | Opcode::FCmp
        | Opcode::Select
        | Opcode::ExtractResult
        | Opcode::Phi => true,
        _ => false,
    }
}

/// Sinks pure non-volatile `Load` instructions in loop blocks ending in `Branch(cond, t, f)`
/// into a single-predecessor successor (`t` or `f`) when no intervening store/call/barrier
/// exists before the branch and every live use of the loaded value is strictly dominated by
/// that successor (eliminating speculative loop-exit-only struct field loads such as
/// `aho_corasick::dfa::Builder`'s unaligned `ldur` in sparse transition scans).
fn sink_single_succ_branch_loads(
    func: &mut Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    loop_blocks: &FxHashSet<BlockId>,
) -> bool {
    let mut use_locs: Option<FxHashMap<ValueId, Vec<(BlockId, InstId)>>> = None;
    let mut changed = false;

    for &bb in &lp.blocks {
        let last = func.blocks[bb.index()].last_inst;
        if !last.is_valid() || func.insts[last.index()].op != Opcode::Branch {
            continue;
        }
        let ops = func.inst_raw_operands(&func.insts[last.index()]);
        if ops.len() < 3 {
            continue;
        }
        let (t_bb, f_bb) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
        if t_bb == f_bb {
            continue;
        }
        let is_lower_freq_succ = |s: BlockId| -> bool {
            s != bb
                && cfg_info.preds(s) == [bb]
                && (!loop_blocks.contains(&s) || !lp.latches.iter().any(|&l| dom.dominates(s, l)))
        };
        let t_sole = is_lower_freq_succ(t_bb);
        let f_sole = is_lower_freq_succ(f_bb);
        if !t_sole && !f_sole {
            continue;
        }

        let mut cands: Vec<InstId> = Vec::new();
        let mut cur = func.inst_links[last.index()].prev;
        while cur.is_valid() {
            let inst = func.insts[cur.index()];
            if !is_pure_non_writing_op(&inst) {
                break;
            }
            if inst.op == Opcode::Load && inst.result.is_valid() {
                cands.push(cur);
            }
            cur = func.inst_links[cur.index()].prev;
        }
        if cands.is_empty() {
            continue;
        }

        let uses = use_locs.get_or_insert_with(|| {
            let mut map: FxHashMap<ValueId, Vec<(BlockId, InstId)>> = FxHashMap::default();
            for bi in 0..func.blocks.len() {
                let b = BlockId::from_usize(bi);
                for iid in func.block_insts(b) {
                    let inst = func.insts[iid.index()];
                    crate::passes::util::for_each_inst_value_use(func, &inst, |v| {
                        map.entry(v).or_default().push((b, iid));
                    });
                }
            }
            map
        });

        for load_iid in cands {
            let load_inst = func.insts[load_iid.index()];
            let res = load_inst.result;
            let Some(u_list) = uses.get(&res) else {
                continue;
            };
            if u_list.is_empty() {
                continue;
            }
            let fits_succ = |succ: BlockId| -> bool {
                u_list.iter().all(|&(ub, uiid)| {
                    ub != bb
                        && dom.dominates(succ, ub)
                        && !(ub == succ && func.insts[uiid.index()].op == Opcode::Phi)
                })
            };
            let target_bb = if t_sole && fits_succ(t_bb) {
                t_bb
            } else if f_sole && fits_succ(f_bb) {
                f_bb
            } else {
                continue;
            };

            // Find first non-Phi insertion point in `target_bb`.
            let mut ins_before = func.blocks[target_bb.index()].first_inst;
            while ins_before.is_valid() && func.insts[ins_before.index()].op == Opcode::Phi {
                ins_before = func.inst_links[ins_before.index()].next;
            }
            if !ins_before.is_valid() {
                continue;
            }

            // If the load's address is a single-use `PtrOffset` in `bb`, sink it right before the load.
            let addr_v = ValueId::new(func.inst_raw_operands(&load_inst)[0]);
            let addr_iid = func.value_meta(addr_v).and_then(|m| {
                if m.flags.contains(ValueFlags::IS_PARAM) {
                    return None;
                }
                let aiid = InstId::new(m.def);
                (func.inst_links[aiid.index()].block == bb
                    && func.insts[aiid.index()].op == Opcode::PtrOffset
                    && uses.get(&addr_v).is_some_and(|au| au.len() == 1 && au[0].1 == load_iid))
                .then_some(aiid)
            });

            func.unlink_inst(load_iid);
            let moved_load = func.insert_inst_before(ins_before, load_inst);
            func.values[res.index()].def = moved_load.raw();
            if let Some(aiid) = addr_iid {
                let addr_inst = func.insts[aiid.index()];
                func.unlink_inst(aiid);
                let moved_addr = func.insert_inst_before(moved_load, addr_inst);
                func.values[addr_v.index()].def = moved_addr.raw();
            }
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod atomic_addr_tests;

#[cfg(test)]
mod tests {
    use super::super::licm::LicmPass;
    use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};
    use wz_ir::{ICmpPred, ModuleBuilder, Opcode, TypeId, ValueFlags, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn sinks_whitespace_loop_index_store_to_exits_with_dirty_guard() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "ws_store_sink",
            vec![TypeId::PTR],
            vec![TypeId::I8],
            CallingConv::Rust,
        );
        let hdr;
        let body;
        {
            let mut fb = mb.build_function(fid);
            let de = fb.param(0);
            fb.add_value_flags(de, ValueFlags::NO_ALIAS);
            let entry = fb.create_block();
            hdr = fb.create_block();
            body = fb.create_block();
            let exit_ws = fb.create_block();
            let exit_eof = fb.create_block();

            fb.switch_to_block(entry);
            let c24 = fb.const_int(TypeId::I64, 24);
            let c32 = fb.const_int(TypeId::I64, 32);
            let c40 = fb.const_int(TypeId::I64, 40);
            let p_ptr = fb.ptr_offset(de, c24);
            let p_len = fb.ptr_offset(de, c32);
            let p_idx = fb.ptr_offset(de, c40);
            let slice_ptr = fb.load(p_ptr, TypeId::PTR, 8);
            let slice_len = fb.load(p_len, TypeId::I64, 8);
            let idx0 = fb.load(p_idx, TypeId::I64, 8);
            let go = fb.icmp(ICmpPred::Ult, idx0, slice_len);
            fb.branch(go, hdr, exit_eof);

            fb.switch_to_block(hdr);
            let (idx_iid, idx_phi) = fb.phi(TypeId::I64, &[(entry, idx0)]);
            let ch_p = fb.ptr_offset(slice_ptr, idx_phi);
            let ch = fb.load(ch_p, TypeId::I8, 1);
            let sp = fb.const_int(TypeId::I8, 32);
            let is_ws = fb.icmp(ICmpPred::Eq, ch, sp);
            fb.branch(is_ws, body, exit_ws);

            fb.switch_to_block(body);
            let c1 = fb.const_int(TypeId::I64, 1);
            let idx1 = fb.add(idx_phi, c1);
            fb.store(p_idx, idx1, 8);
            let cont = fb.icmp(ICmpPred::Ult, idx1, slice_len);
            fb.add_phi_incoming(idx_iid, body, idx1);
            fb.branch(cont, hdr, exit_eof);

            fb.switch_to_block(exit_ws);
            fb.ret(&[ch]);

            fb.switch_to_block(exit_eof);
            let z = fb.const_int(TypeId::I8, 0);
            fb.ret(&[z]);
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        LicmPass.run(&mut func, Some(&m), &cfg, &mut cache).unwrap();
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).expect("IR must verify");

        let f = m.defined_func(fid).unwrap();
        let in_loop_stores = [hdr, body]
            .into_iter()
            .flat_map(|b| f.block_insts(b))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
            .count();
        assert_eq!(in_loop_stores, 0, "index store must be sunk out of the whitespace loop");
    }

    #[test]
    fn sinks_index_store_when_noalias_param_only_captured_after_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let tail_ext = mb.declare_extern(
            "parse_number_ext",
            wz_ir::Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "parse_int_store_sink",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let hdr;
        let body;
        {
            let mut fb = mb.build_function(fid);
            let de = fb.param(0);
            fb.add_value_flags(de, ValueFlags::NO_ALIAS);
            let entry = fb.create_block();
            hdr = fb.create_block();
            body = fb.create_block();
            let exit_done = fb.create_block();

            fb.switch_to_block(entry);
            let c24 = fb.const_int(TypeId::I64, 24);
            let c32 = fb.const_int(TypeId::I64, 32);
            let c40 = fb.const_int(TypeId::I64, 40);
            let p_ptr = fb.ptr_offset(de, c24);
            let p_len = fb.ptr_offset(de, c32);
            let p_idx = fb.ptr_offset(de, c40);
            let slice_ptr = fb.load(p_ptr, TypeId::PTR, 8);
            let slice_len = fb.load(p_len, TypeId::I64, 8);
            let idx0 = fb.load(p_idx, TypeId::I64, 8);
            let acc0 = fb.const_int(TypeId::I64, 0);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (idx_iid, idx_phi) = fb.phi(TypeId::I64, &[(entry, idx0)]);
            let (acc_iid, acc_phi) = fb.phi(TypeId::I64, &[(entry, acc0)]);
            let in_bounds = fb.icmp(ICmpPred::Ult, idx_phi, slice_len);
            fb.branch(in_bounds, body, exit_done);

            fb.switch_to_block(body);
            let ch_p = fb.ptr_offset(slice_ptr, idx_phi);
            let ch = fb.load(ch_p, TypeId::I8, 1);
            let ch64 = fb.cast(Opcode::ZExt, ch, TypeId::I64);
            let acc1 = fb.add(acc_phi, ch64);
            let c1 = fb.const_int(TypeId::I64, 1);
            let idx1 = fb.add(idx_phi, c1);
            fb.store(p_idx, idx1, 8);
            fb.add_phi_incoming(idx_iid, body, idx1);
            fb.add_phi_incoming(acc_iid, body, acc1);
            let c9 = fb.const_int(TypeId::I8, 9);
            let is_dig = fb.icmp(ICmpPred::Ule, ch, c9);
            fb.branch(is_dig, hdr, exit_done);

            fb.switch_to_block(exit_done);
            let (_, final_acc) = fb.phi(TypeId::I64, &[(hdr, acc_phi), (body, acc1)]);
            // Captures `de` ONLY after loop exits — must NOT block sinking the in-loop store!
            let r = fb
                .call(tail_ext, &[de, final_acc], TypeId::I64, None, None)
                .unwrap();
            fb.ret(&[r]);
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        LicmPass.run(&mut func, Some(&m), &cfg, &mut cache).unwrap();
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).expect("IR must verify");

        let f = m.defined_func(fid).unwrap();
        let in_loop_stores = [hdr, body]
            .into_iter()
            .flat_map(|b| f.block_insts(b))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
            .count();
        assert_eq!(
            in_loop_stores, 0,
            "post-loop capture of NO_ALIAS param must not block loop-local store sinking"
        );
    }

    #[test]
    fn sinks_store_unconditionally_without_dirty_guard_when_preheader_stores_ptr() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "parse_dec_no_dirty_guard",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let hdr;
        let body;
        {
            let mut fb = mb.build_function(fid);
            let de = fb.param(0);
            fb.add_value_flags(de, ValueFlags::NO_ALIAS);
            let entry = fb.create_block();
            hdr = fb.create_block();
            body = fb.create_block();
            let exit_done = fb.create_block();

            fb.switch_to_block(entry);
            let c24 = fb.const_int(TypeId::I64, 24);
            let c32 = fb.const_int(TypeId::I64, 32);
            let c40 = fb.const_int(TypeId::I64, 40);
            let c1 = fb.const_int(TypeId::I64, 1);
            let p_ptr = fb.ptr_offset(de, c24);
            let p_len = fb.ptr_offset(de, c32);
            let p_idx = fb.ptr_offset(de, c40);
            let slice_ptr = fb.load(p_ptr, TypeId::PTR, 8);
            let slice_len = fb.load(p_len, TypeId::I64, 8);
            let idx0 = fb.load(p_idx, TypeId::I64, 8);
            let idx_start = fb.add(idx0, c1);
            // Preheader store (like `StrRead::discard` before `parse_decimal` loop):
            fb.store(p_idx, idx_start, 8);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (idx_iid, idx_phi) = fb.phi(TypeId::I64, &[(entry, idx_start)]);
            let in_bounds = fb.icmp(ICmpPred::Ult, idx_phi, slice_len);
            fb.branch(in_bounds, body, exit_done);

            fb.switch_to_block(body);
            let ch_p = fb.ptr_offset(slice_ptr, idx_phi);
            let ch = fb.load(ch_p, TypeId::I8, 1);
            let idx1 = fb.add(idx_phi, c1);
            fb.store(p_idx, idx1, 8);
            fb.add_phi_incoming(idx_iid, body, idx1);
            let c9 = fb.const_int(TypeId::I8, 9);
            let is_dig = fb.icmp(ICmpPred::Ule, ch, c9);
            fb.branch(is_dig, hdr, exit_done);

            fb.switch_to_block(exit_done);
            let (_, res) = fb.phi(TypeId::I64, &[(hdr, idx_phi), (body, idx1)]);
            fb.ret(&[res]);
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        LicmPass.run(&mut func, Some(&m), &cfg, &mut cache).unwrap();
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).expect("IR must verify");

        let f = m.defined_func(fid).unwrap();
        let hdr_i1_phis = f
            .block_insts(hdr)
            .filter(|&iid| {
                f.insts[iid.index()].op == Opcode::Phi
                    && f.value_type(f.insts[iid.index()].result) == Some(TypeId::I1)
            })
            .count();
        assert_eq!(hdr_i1_phis, 0, "preheader store eliminates dirty i1 phi");
    }

    #[test]
    fn constantizes_loop_header_exit_cond_used_after_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "parse_dec_exit_cond",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let hdr;
        let merge;
        {
            let mut fb = mb.build_function(fid);
            let buf = fb.param(0);
            let len = fb.param(1);
            let entry = fb.create_block();
            hdr = fb.create_block();
            let body = fb.create_block();
            let step = fb.create_block();
            merge = fb.create_block();
            let ret_non_dig = fb.create_block();
            let ret_eof = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c9 = fb.const_int(TypeId::I8, 9);
            let c100 = fb.const_int(TypeId::I64, 100);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (idx_p, idx) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let in_bounds = fb.icmp(ICmpPred::Ult, idx, len);
            fb.branch(in_bounds, body, merge);

            fb.switch_to_block(body);
            let p = fb.ptr_offset(buf, idx);
            let b = fb.load(p, TypeId::I8, 1);
            let is_dig = fb.icmp(ICmpPred::Ule, b, c9);
            fb.branch(is_dig, step, merge);

            fb.switch_to_block(step);
            let next_idx = fb.add(idx, c1);
            fb.add_phi_incoming(idx_p, step, next_idx);
            fb.jump(hdr);

            fb.switch_to_block(merge);
            // Outside-loop use of header branch condition `in_bounds`!
            fb.branch(in_bounds, ret_non_dig, ret_eof);

            fb.switch_to_block(ret_non_dig);
            let r1 = fb.add(idx, c100);
            fb.ret(&[r1]);

            fb.switch_to_block(ret_eof);
            fb.ret(&[idx]);
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = opt.defined_func(fid).unwrap().clone();
        LicmPass.run(&mut func, Some(&opt), &cfg, &mut cache).unwrap();
        *opt.defined_func_mut(fid).unwrap() = func;
        verify_module(&opt).unwrap();

        // Confirm header `in_bounds` is no longer referenced in `merge`.
        let f = opt.defined_func(fid).unwrap();
        let hdr_term = f.insts[f.blocks[hdr.index()].last_inst.index()];
        let in_bounds = wz_ir::ValueId::new(f.inst_raw_operands(&hdr_term)[0]);
        let merge_term = f.insts[f.blocks[merge.index()].last_inst.index()];
        assert_ne!(
            wz_ir::ValueId::new(f.inst_raw_operands(&merge_term)[0]),
            in_bounds,
            "header exit condition must be replaced by a constant exit Phi in merge block"
        );
    }

    #[test]
    fn licm_barrier_field_promotion_is_idempotent() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let ext = mb.declare_extern(
            "opaque_barrier",
            wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );
        let fid = mb.declare_function(
            "barrier_loop",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let p = fb.param(0);
            let n = fb.param(1);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let slow = fb.create_block();
            let join = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c16 = fb.const_int(TypeId::I64, 16);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (ip, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let cur = fb.load(p, TypeId::I64, 8);
            let big = fb.icmp(ICmpPred::Uge, cur, c16);
            fb.branch(big, slow, join);

            fb.switch_to_block(slow);
            let _r = fb.call(ext, &[cur], TypeId::I64, None, None);
            fb.jump(join);

            fb.switch_to_block(join);
            let cur2 = fb.load(p, TypeId::I64, 8);
            let next_v = fb.add(cur2, c1);
            fb.store(p, next_v, 8);
            let next_i = fb.add(i, c1);
            fb.add_phi_incoming(ip, join, next_i);
            let more = fb.icmp(ICmpPred::Ult, next_i, n);
            fb.branch(more, hdr, exit);

            fb.switch_to_block(exit);
            let out = fb.load(p, TypeId::I64, 8);
            fb.ret(&[out]);
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        let p1 = LicmPass.run(&mut func, Some(&m), &cfg, &mut cache).unwrap();
        assert_ne!(p1, crate::pipeline::PreservedAnalyses::ALL, "first run should promote field");
        let blocks_after_1 = func.blocks.len();
        let p2 = LicmPass.run(&mut func, Some(&m), &cfg, &mut cache).unwrap();
        assert_eq!(
            p2,
            crate::pipeline::PreservedAnalyses::ALL,
            "second LicmPass run must NOT re-promote its own barrier flush+reload"
        );
        assert_eq!(func.blocks.len(), blocks_after_1);
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).unwrap();
    }

    #[test]
    fn speculative_hoist_skips_switch_arm_in_hot_call_loop_but_hoists_spine() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let ext = mb.declare_extern(
            "iter_next",
            wz_ir::Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );
        let fid = mb.declare_function(
            "switch_call_loop",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (ph, spine, arm_a, arm_b);
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            let k = fb.param(1);
            ph = fb.create_block();
            let hdr = fb.create_block();
            spine = fb.create_block();
            arm_a = fb.create_block();
            arm_b = fb.create_block();
            let latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c7 = fb.const_int(TypeId::I64, 7);
            let c13 = fb.const_int(TypeId::I64, 13);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (ip, i) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (ap, acc) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let more = fb.icmp(ICmpPred::Ult, i, n);
            fb.branch(more, spine, exit);

            fb.switch_to_block(spine);
            // Loop-invariant Mul on the loop spine (dominates latch): SHOULD hoist!
            let spine_mul = fb.mul(k, c7);
            let tag = fb.call(ext, &[i], TypeId::I64, None, None).unwrap();
            let is_a = fb.icmp(ICmpPred::Eq, tag, c0);
            fb.branch(is_a, arm_a, arm_b);

            fb.switch_to_block(arm_a);
            // Loop-invariant Mul inside a conditional arm in a hot-call loop: MUST NOT hoist!
            let arm_mul = fb.mul(k, c13);
            let acc_a = fb.add(acc, arm_mul);
            fb.jump(latch);

            fb.switch_to_block(arm_b);
            let acc_b = fb.add(acc, spine_mul);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let (_, acc_next) = fb.phi(TypeId::I64, &[(arm_a, acc_a), (arm_b, acc_b)]);
            let i_next = fb.add(i, c1);
            fb.add_phi_incoming(ip, latch, i_next);
            fb.add_phi_incoming(ap, latch, acc_next);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        LicmPass.run(&mut func, Some(&m), &cfg, &mut cache).unwrap();

        let ph_muls = func
            .block_insts(ph)
            .filter(|id| func.insts[id.index()].op == Opcode::Mul)
            .count();
        let spine_muls = func
            .block_insts(spine)
            .filter(|id| func.insts[id.index()].op == Opcode::Mul)
            .count();
        let arm_a_muls = func
            .block_insts(arm_a)
            .filter(|id| func.insts[id.index()].op == Opcode::Mul)
            .count();
        assert_eq!(ph_muls, 1, "only the latch-dominating spine Mul should hoist to preheader");
        assert_eq!(spine_muls, 0, "spine Mul should have hoisted out of spine");
        assert_eq!(arm_a_muls, 1, "conditional arm Mul in hot-call loop must NOT hoist");
        let _ = arm_b;
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).unwrap();
    }

    #[test]
    fn sinks_exit_only_load_past_loop_branch() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "sparse_scan_sink_load",
            vec![TypeId::PTR, TypeId::I64, TypeId::I8],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        let (hdr, exit_found);
        {
            let mut fb = mb.build_function(fid);
            let (base, n, key) = (fb.param(0), fb.param(1), fb.param(2));
            let entry = fb.create_block();
            hdr = fb.create_block();
            let latch = fb.create_block();
            exit_found = fb.create_block();
            let exit_miss = fb.create_block();
            fb.switch_to_block(entry);
            let (c0, c1, c5) = (
                fb.const_int(TypeId::I64, 0),
                fb.const_int(TypeId::I64, 1),
                fb.const_int(TypeId::I64, 5),
            );
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (ip, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let off = fb.mul(i, c5);
            let ep = fb.ptr_offset(base, off);
            let tag = fb.load(ep, TypeId::I8, 1);
            let val_p = fb.ptr_offset(ep, c1);
            let val = fb.load(val_p, TypeId::I32, 1);
            let hit = fb.icmp(ICmpPred::Eq, tag, key);
            fb.branch(hit, exit_found, latch);
            fb.switch_to_block(latch);
            let inext = fb.add(i, c1);
            fb.add_phi_incoming(ip, latch, inext);
            let more = fb.icmp(ICmpPred::Ult, inext, n);
            fb.branch(more, hdr, exit_miss);
            fb.switch_to_block(exit_found);
            fb.ret(&[val]);
            fb.switch_to_block(exit_miss);
            let z = fb.const_int(TypeId::I32, 0);
            fb.ret(&[z]);
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(fid).unwrap().clone();
        LicmPass.run(&mut func, Some(&m), &cfg, &mut cache).unwrap();
        let hdr_loads = func
            .block_insts(hdr)
            .filter(|id| func.insts[id.index()].op == Opcode::Load)
            .count();
        let exit_loads = func
            .block_insts(exit_found)
            .filter(|id| func.insts[id.index()].op == Opcode::Load)
            .count();
        assert_eq!(hdr_loads, 1, "only tag load should stay in loop header");
        assert_eq!(exit_loads, 1, "exit-only unaligned payload load must sink to exit_found");
        *m.defined_func_mut(fid).unwrap() = func;
        verify_module(&m).unwrap();
    }
}
