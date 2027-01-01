//! `-O3` Non-Escaping Scalar Binary Heap to Branchless 4-ary (Quad) Heap Promotion (`QuadHeapPass`).
//!
//! Recognizes a non-escaping 1-based scalar `i64` binary min-heap or max-heap whose every
//! read/write belongs to:
//! - heap initialization (`size = 0` or `size = 1; heap[1] = x`),
//! - 1-based binary pop + sift-down (`key = heap[1]; tail = heap[size]; size -= 1; ...`),
//! - 1-based binary push + sift-up (`size += 1; k = size; while k > 1 && heap[k>>1] > val ...`).
//!
//! Because a scalar `i64` heap stores only totally-ordered keys (equal keys have identical
//! bit representations), replacing the internal tree layout from 2-ary (`2j`/`k>>1`) to
//! 4-ary (`4j-2..4j+1`/`(k+2)>>2`) extracts the exact same sequence of elements on every
//! execution while halving tree depth, removing inner-loop bounds checks and redundant child
//! reloads, and exposing 4-wide `ldp` + branchless `csel` child selection.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, Function, ICmpPred, InstFlags, InstId, Module, Opcode, TypeId, ValueFlags,
    ValueId,
};
use wz_target::OptLevel;

use crate::analysis::{
    AllocatorKind, CfgInfo, DomTree, EffectKind, classify_callee_allocator, classify_inst_effect,
};
use crate::passes::cfg_simplify::prune_dead_blocks_and_eh_pads;
use crate::passes::heap_buf::{
    LocalAllocRoot, call_arg_slice, collect_live_insts, extract_mul_by_8,
    find_local_i64_alloc_roots, inst_uses_any, invert_pred, is_dealloc_only_vec_drop_glue,
    slot_and_const_offset, swap_pred,
};
use crate::passes::util::{const_int_of, for_each_inst_value_use};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
};

#[path = "quad_heap_rewrite.rs"]
mod rewrite;

#[cfg(test)]
#[path = "quad_heap_tests.rs"]
mod tests;

/// Promotes non-escaping 1-based scalar binary heaps into branchless 4-ary (quad) heaps.
pub struct QuadHeapPass;

impl FunctionPass for QuadHeapPass {
    fn name(&self) -> &'static str {
        "quad-heap"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        _analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level != OptLevel::Aggressive || crate::optimize_for_size(cfg.level) {
            return Ok(PreservedAnalyses::ALL);
        }
        let Some(module) = module else {
            return Ok(PreservedAnalyses::ALL);
        };
        if func.blocks.len() < 6 || func.aux_calls.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        // Fast O(aux_calls) + O(I) gate: require at least one alloc, one `lshr _, 1`, and one `shl _, 1`.
        let has_alloc = func.aux_calls.iter().any(|cd| {
            matches!(
                cd.target,
                CallTarget::Direct(cid)
                    if matches!(
                        classify_callee_allocator(module, cid),
                        Some(AllocatorKind::Alloc | AllocatorKind::AllocZeroed)
                    )
            )
        });
        if !has_alloc {
            return Ok(PreservedAnalyses::ALL);
        }
        let live = collect_live_insts(func);
        let (mut has_lshr1, mut has_shl1) = (false, false);
        for &iid in &live {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            if ops.len() >= 2 && const_int_of(func, ValueId::new(ops[1])).map(|(c, _)| c) == Some(1)
            {
                if inst.op == Opcode::LShr {
                    has_lshr1 = true;
                } else if inst.op == Opcode::Shl {
                    has_shl1 = true;
                }
                if has_lshr1 && has_shl1 {
                    break;
                }
            }
        }
        if !has_lshr1 || !has_shl1 {
            return Ok(PreservedAnalyses::ALL);
        }

        if promote_quad_heaps(func, module) {
            func.recompute_cfg();
            prune_dead_blocks_and_eh_pads(func);
            func.recompute_cfg();
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum HeapOrder {
    UMin,
    SMin,
    UMax,
    SMax,
}

impl HeapOrder {
    /// Predicate `better(a, b)` that is true iff `a` should sit closer to the root than `b`.
    fn better_pred(self) -> ICmpPred {
        match self {
            Self::UMin => ICmpPred::Ult,
            Self::SMin => ICmpPred::Slt,
            Self::UMax => ICmpPred::Ugt,
            Self::SMax => ICmpPred::Sgt,
        }
    }

    /// Predicate `done(tail, best_child)` that is true iff `tail` can stop above `best_child`.
    fn done_pred(self) -> ICmpPred {
        match self {
            Self::UMin => ICmpPred::Ule,
            Self::SMin => ICmpPred::Sle,
            Self::UMax => ICmpPred::Uge,
            Self::SMax => ICmpPred::Sge,
        }
    }

    /// Predicate `parent_worse(parent, val)` that is true iff `val` must sift above `parent`.
    fn parent_worse_pred(self) -> ICmpPred {
        match self {
            Self::UMin => ICmpPred::Ugt,
            Self::SMin => ICmpPred::Sgt,
            Self::UMax => ICmpPred::Ult,
            Self::SMax => ICmpPred::Slt,
        }
    }
}

/// Element access on a candidate heap buffer (`index` is element index, not byte offset).
#[derive(Clone, Debug)]
struct HeapAccess {
    iid: InstId,
    bb: BlockId,
    is_store: bool,
    idx: ValueId,
    const_idx: Option<u64>,
}

struct PopSite {
    pop_entry_bb: BlockId,
    size_before: ValueId,
    size_after: ValueId,
    tail: ValueId,
    order: HeapOrder,
    done_store_bb: BlockId,
    done_store_iid: InstId,
    old_internal_bbs: FxHashSet<BlockId>,
    owned_accesses: FxHashSet<InstId>,
}

struct PushSite {
    entry_pred_bb: BlockId,
    size_before: ValueId,
    size_new: ValueId,
    val: ValueId,
    order: HeapOrder,
    done_store_bb: BlockId,
    done_store_iid: InstId,
    /// Optional cold bounds-check panic block cloned for the hoisted `size_new < cap_val` check,
    /// along with the `k_final` value originally passed to `panic_bounds_check`.
    hoist_panic: Option<(BlockId, ValueId)>,
    old_internal_bbs: FxHashSet<BlockId>,
    owned_accesses: FxHashSet<InstId>,
}

/// Extracts element index `idx` from a `PtrOffset(heap_base, byte_off)`.
fn extract_heap_elem_idx(func: &Function, byte_off: ValueId) -> Option<(ValueId, Option<u64>)> {
    if let Some((c, _)) = const_int_of(func, byte_off) {
        if c % 8 == 0 && c / 8 <= u64::MAX as u128 {
            return Some((byte_off, Some((c / 8) as u64)));
        }
        return None;
    }
    let (idx, _) = extract_mul_by_8(func, byte_off)?;
    let ci = const_int_of(func, idx).and_then(|(c, _)| u64::try_from(c).ok());
    Some((idx, ci))
}

/// Checks if a block is a cold bounds-check panic sink (`unreachable` or cold `invoke ... to unreach`).
fn is_cold_panic_block(func: &Function, bb: BlockId) -> bool {
    if !func.blocks[bb.index()].cold {
        return false;
    }
    let last = func.blocks[bb.index()].last_inst;
    if !last.is_valid() {
        return false;
    }
    let term = func.insts[last.index()];
    match term.op {
        Opcode::Unreachable | Opcode::Trap => true,
        Opcode::Invoke => {
            let ops = func.inst_raw_operands(&term);
            ops.first().is_some_and(|&n| {
                let nbb = BlockId::new(n);
                let first = func.blocks[nbb.index()].first_inst;
                first.is_valid() && func.insts[first.index()].op == Opcode::Unreachable
            })
        }
        _ => false,
    }
}

/// Checks whether `bb` has no side effects (only pure ops / phis / terminator).
fn block_is_side_effect_free(func: &Function, bb: BlockId) -> bool {
    for iid in func.block_insts(bb) {
        let inst = &func.insts[iid.index()];
        if inst.op.is_terminator() || inst.op == Opcode::Phi {
            continue;
        }
        if classify_inst_effect(func, inst, None) > EffectKind::ReadOnly {
            return false;
        }
    }
    true
}

/// If `bb` ends in a bounds check `icmp.ult idx, cap_val` branching to `(ok_bb, cold_panic_bb)`
/// with no side effects in `bb`, returns `Some((ok_bb, cold_panic_bb))`.
fn match_bounds_check_block(
    func: &Function,
    bb: BlockId,
    expected_idx: ValueId,
    cap_val: ValueId,
) -> Option<(BlockId, BlockId)> {
    if !block_is_side_effect_free(func, bb) {
        return None;
    }
    let last = func.blocks[bb.index()].last_inst;
    if !last.is_valid() || func.insts[last.index()].op != Opcode::Branch {
        return None;
    }
    let bops = func.inst_raw_operands(&func.insts[last.index()]);
    if bops.len() < 3 {
        return None;
    }
    let cond = ValueId::new(bops[0]);
    let t_bb = BlockId::new(bops[1]);
    let f_bb = BlockId::new(bops[2]);
    let (lhs, rhs, pred) = match_icmp(func, cond)?;
    let (ok_bb, panic_bb) = match pred {
        ICmpPred::Ult if lhs == expected_idx && rhs == cap_val => (t_bb, f_bb),
        ICmpPred::Ugt if rhs == expected_idx && lhs == cap_val => (t_bb, f_bb),
        ICmpPred::Uge if lhs == expected_idx && rhs == cap_val => (f_bb, t_bb),
        ICmpPred::Ule if rhs == expected_idx && lhs == cap_val => (f_bb, t_bb),
        _ => return None,
    };
    if is_cold_panic_block(func, panic_bb) {
        Some((ok_bb, panic_bb))
    } else {
        None
    }
}

/// Unpacks `ICmp` into `(lhs, rhs, pred)`.
fn match_icmp(func: &Function, v: ValueId) -> Option<(ValueId, ValueId, ICmpPred)> {
    let meta = func
        .value_meta(v)
        .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op != Opcode::ICmp {
        return None;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return None;
    }
    Some((
        ValueId::new(ops[0]),
        ValueId::new(ops[1]),
        ICmpPred::from_u16(inst.aux)?,
    ))
}

/// Checks if `cond == on_true` means `a cmp b` for a `HeapOrder::better_pred`, returning the order.
fn match_better_order(func: &Function, cond: ValueId, a: ValueId, b: ValueId) -> Option<HeapOrder> {
    let (lhs, rhs, pred) = match_icmp(func, cond)?;
    for order in [HeapOrder::UMin, HeapOrder::SMin, HeapOrder::UMax, HeapOrder::SMax] {
        let p = order.better_pred();
        if lhs == a && rhs == b && pred == p {
            return Some(order);
        }
        if lhs == b && rhs == a && pred == swap_pred(p) {
            return Some(order);
        }
    }
    None
}

/// Checks if `cond` tests `tail <= best` (for `order.done_pred()`), returning `Some(true)` if
/// true-edge exits (done), `Some(false)` if false-edge exits.
fn match_done_cmp(
    func: &Function,
    cond: ValueId,
    tail: ValueId,
    best: ValueId,
    order: HeapOrder,
) -> Option<bool> {
    let (lhs, rhs, pred) = match_icmp(func, cond)?;
    let dp = order.done_pred();
    if lhs == tail && rhs == best {
        if pred == dp {
            return Some(true);
        }
        if pred == invert_pred(dp) {
            return Some(false);
        }
    }
    if lhs == best && rhs == tail {
        if pred == swap_pred(dp) {
            return Some(true);
        }
        if pred == invert_pred(swap_pred(dp)) {
            return Some(false);
        }
    }
    None
}

/// Checks if `cond` tests `parent` worse than `val` (so sift-up continues), returning
/// `Some((order, true_continues))`.
fn match_parent_worse_cmp(
    func: &Function,
    cond: ValueId,
    parent: ValueId,
    val: ValueId,
) -> Option<(HeapOrder, bool)> {
    let (lhs, rhs, pred) = match_icmp(func, cond)?;
    for order in [HeapOrder::UMin, HeapOrder::SMin, HeapOrder::UMax, HeapOrder::SMax] {
        let pw = order.parent_worse_pred();
        if lhs == parent && rhs == val {
            if pred == pw {
                return Some((order, true));
            }
            if pred == invert_pred(pw) {
                return Some((order, false));
            }
        }
        if lhs == val && rhs == parent {
            if pred == swap_pred(pw) {
                return Some((order, true));
            }
            if pred == invert_pred(swap_pred(pw)) {
                return Some((order, false));
            }
        }
    }
    None
}

/// Checks if `v` is `a + c` (or `c + a`) for constant `c`.
fn match_add_const(func: &Function, v: ValueId, c_want: u128) -> Option<ValueId> {
    let meta = func
        .value_meta(v)
        .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op != Opcode::Add {
        return None;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return None;
    }
    let a = ValueId::new(ops[0]);
    let b = ValueId::new(ops[1]);
    if const_int_of(func, b).map(|(c, _)| c) == Some(c_want) {
        Some(a)
    } else if const_int_of(func, a).map(|(c, _)| c) == Some(c_want) {
        Some(b)
    } else {
        None
    }
}

/// Checks if `v` is `a - c` for constant `c`.
fn match_sub_const(func: &Function, v: ValueId, c_want: u128) -> Option<ValueId> {
    let meta = func
        .value_meta(v)
        .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op != Opcode::Sub {
        return None;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() >= 2 && const_int_of(func, ValueId::new(ops[1])).map(|(c, _)| c) == Some(c_want) {
        Some(ValueId::new(ops[0]))
    } else {
        None
    }
}

/// Checks if `v` is `a << 1` or `a + a` or `a * 2`.
fn match_mul2(func: &Function, v: ValueId) -> Option<ValueId> {
    let meta = func
        .value_meta(v)
        .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
    let inst = func.insts.get(meta.def as usize)?;
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return None;
    }
    let a = ValueId::new(ops[0]);
    let b = ValueId::new(ops[1]);
    match inst.op {
        Opcode::Shl if const_int_of(func, b).map(|(c, _)| c) == Some(1) => Some(a),
        Opcode::Add if a == b => Some(a),
        Opcode::Mul if const_int_of(func, b).map(|(c, _)| c) == Some(2) => Some(a),
        Opcode::Mul if const_int_of(func, a).map(|(c, _)| c) == Some(2) => Some(b),
        _ => None,
    }
}

/// Checks if `v` is `a >> 1` (logical unsigned right shift by 1).
fn match_lshr1(func: &Function, v: ValueId) -> Option<ValueId> {
    let meta = func
        .value_meta(v)
        .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
    let inst = func.insts.get(meta.def as usize)?;
    let ops = func.inst_raw_operands(inst);
    if inst.op == Opcode::LShr
        && ops.len() >= 2
        && const_int_of(func, ValueId::new(ops[1])).map(|(c, _)| c) == Some(1)
    {
        Some(ValueId::new(ops[0]))
    } else {
        None
    }
}

/// Checks if `cond` tests `lhs <=u rhs`, returning `Some(true_means_le)`.
fn match_ule_cmp(func: &Function, cond: ValueId, lhs: ValueId, rhs: ValueId) -> Option<bool> {
    let (a, b, pred) = match_icmp(func, cond)?;
    match pred {
        ICmpPred::Ule if a == lhs && b == rhs => Some(true),
        ICmpPred::Uge if a == rhs && b == lhs => Some(true),
        ICmpPred::Ugt if a == lhs && b == rhs => Some(false),
        ICmpPred::Ult if a == rhs && b == lhs => Some(false),
        _ => None,
    }
}

/// Checks if `cond` tests `v >u 1` (equivalently `v >=u 2`), returning `Some(true_means_gt1)`.
fn match_ugt1_cmp(func: &Function, cond: ValueId, v: ValueId) -> Option<bool> {
    let (a, b, pred) = match_icmp(func, cond)?;
    let ca = const_int_of(func, a).map(|(c, _)| c);
    let cb = const_int_of(func, b).map(|(c, _)| c);
    match pred {
        ICmpPred::Ugt if a == v && cb == Some(1) => Some(true),
        ICmpPred::Uge if a == v && cb == Some(2) => Some(true),
        ICmpPred::Ult if ca == Some(1) && b == v => Some(true),
        ICmpPred::Ule if ca == Some(2) && b == v => Some(true),
        ICmpPred::Ule if a == v && cb == Some(1) => Some(false),
        ICmpPred::Ult if a == v && cb == Some(2) => Some(false),
        ICmpPred::Uge if ca == Some(1) && b == v => Some(false),
        ICmpPred::Ugt if ca == Some(2) && b == v => Some(false),
        _ => None,
    }
}

/// Checks if `cond` tests `lhs <u rhs`, returning `Some(true_means_lt)`.
fn match_ult_cmp(func: &Function, cond: ValueId, lhs: ValueId, rhs: ValueId) -> Option<bool> {
    let (a, b, pred) = match_icmp(func, cond)?;
    match pred {
        ICmpPred::Ult if a == lhs && b == rhs => Some(true),
        ICmpPred::Ugt if a == rhs && b == lhs => Some(true),
        ICmpPred::Uge if a == lhs && b == rhs => Some(false),
        ICmpPred::Ule if a == rhs && b == lhs => Some(false),
        _ => None,
    }
}

/// Verifies `bb` is dominated by an `icmp.ult idx, cap_val` (on the taken branch edge).
fn is_dominated_by_ult(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    bb: BlockId,
    idx: ValueId,
    cap_val: ValueId,
) -> bool {
    let mut cur = bb;
    for _ in 0..16 {
        let Some(idom) = dom.idom(cur) else { break };
        if idom == cur {
            break;
        }
        let single_entry = !cfg.preds(cur).is_empty()
            && cfg
                .preds(cur)
                .iter()
                .all(|&p| p == idom || dom.dominates(cur, p));
        if single_entry {
            let last = func.blocks[idom.index()].last_inst;
            if last.is_valid() && func.insts[last.index()].op == Opcode::Branch {
                let bops = func.inst_raw_operands(&func.insts[last.index()]);
                if bops.len() >= 3 {
                    let cond = ValueId::new(bops[0]);
                    let t_bb = BlockId::new(bops[1]);
                    let f_bb = BlockId::new(bops[2]);
                    if t_bb != f_bb
                        && (cur == t_bb || cur == f_bb)
                        && let Some(t_lt) = match_ult_cmp(func, cond, idx, cap_val)
                        && ((cur == t_bb && t_lt) || (cur == f_bb && !t_lt))
                    {
                        return true;
                    }
                }
            }
        }
        cur = idom;
    }
    false
}

/// Verifies `bb` is dominated by `size != 0` / `size >= 1` (or every incoming of `size` is >= 1).
fn is_proven_nonzero_at(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    bb: BlockId,
    size: ValueId,
) -> bool {
    if const_int_of(func, size).is_some_and(|(c, _)| c >= 1) {
        return true;
    }
    // Check dominating `size != 0` or `size > 0` or `size >= 1`.
    let mut cur = bb;
    for _ in 0..16 {
        let Some(idom) = dom.idom(cur) else { break };
        if idom == cur {
            break;
        }
        let single_entry = !cfg.preds(cur).is_empty()
            && cfg
                .preds(cur)
                .iter()
                .all(|&p| p == idom || dom.dominates(cur, p));
        if single_entry {
            let last = func.blocks[idom.index()].last_inst;
            if last.is_valid() && func.insts[last.index()].op == Opcode::Branch {
                let bops = func.inst_raw_operands(&func.insts[last.index()]);
                if bops.len() >= 3 {
                    let cond = ValueId::new(bops[0]);
                    let t_bb = BlockId::new(bops[1]);
                    let f_bb = BlockId::new(bops[2]);
                    if t_bb != f_bb
                        && (cur == t_bb || cur == f_bb)
                        && let Some((a, b, pred)) = match_icmp(func, cond)
                    {
                        let ca = const_int_of(func, a).map(|(c, _)| c);
                        let cb = const_int_of(func, b).map(|(c, _)| c);
                        let eff = if cur == t_bb { pred } else { invert_pred(pred) };
                        let nz = match eff {
                            ICmpPred::Ne | ICmpPred::Ugt if a == size && cb == Some(0) => true,
                            ICmpPred::Ne | ICmpPred::Ult if ca == Some(0) && b == size => true,
                            ICmpPred::Uge if a == size && cb == Some(1) => true,
                            ICmpPred::Ule if ca == Some(1) && b == size => true,
                            _ => false,
                        };
                        if nz {
                            return true;
                        }
                    }
                }
            }
        }
        cur = idom;
    }
    // Also check if `size` is a Phi in a dominating header whose every incoming edge guarantees >= 1.
    if let Some(meta) = func
        .value_meta(size)
        .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))
        && let Some(inst) = func.insts.get(meta.def as usize)
        && inst.op == Opcode::Phi
    {
        let phi_bb = func.inst_links[meta.def as usize].block;
        if dom.dominates(phi_bb, bb) {
            let incs = func.phi_incomings(inst);
            if !incs.is_empty()
                && incs.into_iter().all(|(pred_bb, inc_v)| {
                    if const_int_of(func, inc_v).is_some_and(|(c, _)| c >= 1) {
                        return true;
                    }
                    // Check if `pred_bb` branches to `phi_bb` on `inc_v != 0` / `inc_v > 0`.
                    let last = func.blocks[pred_bb.index()].last_inst;
                    if !last.is_valid() || func.insts[last.index()].op != Opcode::Branch {
                        return false;
                    }
                    let bops = func.inst_raw_operands(&func.insts[last.index()]);
                    if bops.len() < 3 {
                        return false;
                    }
                    let t_bb = BlockId::new(bops[1]);
                    let f_bb = BlockId::new(bops[2]);
                    if t_bb == f_bb || (phi_bb != t_bb && phi_bb != f_bb) {
                        return false;
                    }
                    let Some((a, b, pred)) = match_icmp(func, ValueId::new(bops[0])) else {
                        return false;
                    };
                    let ca = const_int_of(func, a).map(|(c, _)| c);
                    let cb = const_int_of(func, b).map(|(c, _)| c);
                    let eff = if phi_bb == t_bb { pred } else { invert_pred(pred) };
                    matches!(
                        eff,
                        ICmpPred::Ne | ICmpPred::Ugt if a == inc_v && cb == Some(0)
                    ) || matches!(
                        eff,
                        ICmpPred::Ne | ICmpPred::Ult if ca == Some(0) && b == inc_v
                    ) || matches!(eff, ICmpPred::Uge if a == inc_v && cb == Some(1))
                })
            {
                return true;
            }
        }
    }
    false
}

/// Checks if a buffer is strictly non-escaping and collects all element `Load`/`Store` accesses.
fn collect_heap_accesses(
    func: &Function,
    module: &Module,
    live: &[InstId],
    root: &LocalAllocRoot,
) -> Option<Vec<HeapAccess>> {
    let mut elem_ptr_idx: FxHashMap<ValueId, (ValueId, Option<u64>)> = FxHashMap::default();
    for &iid in live {
        let inst = func.insts[iid.index()];
        if inst.result.is_valid() && root.wrapper_vals.contains(&inst.result) {
            continue;
        }
        if !inst_uses_any(func, &inst, |v| root.wrapper_vals.contains(&v)) {
            continue;
        }
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::PtrOffset if ops.len() >= 2 && ValueId::new(ops[0]) == root.base_ptr => {
                let idx_info = extract_heap_elem_idx(func, ValueId::new(ops[1]))?;
                if !inst.result.is_valid() {
                    return None;
                }
                elem_ptr_idx.insert(inst.result, idx_info);
            }
            Opcode::ICmp => {
                if ops.len() < 2 {
                    return None;
                }
                let a = ValueId::new(ops[0]);
                let b = ValueId::new(ops[1]);
                let other = if root.wrapper_vals.contains(&a) { b } else { a };
                let ok_null = const_int_of(func, other).is_some()
                    || func
                        .value_meta(other)
                        .and_then(|m| func.insts.get(m.def as usize))
                        .is_some_and(|i| i.op == Opcode::ConstZero);
                let ok_slot = root.promoted_slot.is_some()
                    && slot_and_const_offset(func, other)
                        .is_some_and(|(s, off)| off == 0 && Some(s) == root.promoted_slot);
                if !ok_null && !ok_slot {
                    return None;
                }
            }
            Opcode::Call | Opcode::Invoke => {
                let cd = func.aux_calls.get(inst.aux as usize)?;
                let CallTarget::Direct(cid) = cd.target else {
                    return None;
                };
                if classify_callee_allocator(module, cid) == Some(AllocatorKind::Dealloc)
                    && call_arg_slice(func, &inst).first().copied() == Some(root.base_ptr.raw())
                {
                    continue;
                }
                return None;
            }
            Opcode::Store if ops.len() >= 2 => {
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if val != root.base_ptr || root.wrapper_vals.contains(&dst) {
                    return None;
                }
                if !is_dealloc_only_slot_store(func, module, live, dst) {
                    return None;
                }
            }
            _ => return None,
        }
    }

    if elem_ptr_idx.is_empty() {
        return None;
    }

    let mut accesses = Vec::new();
    for &iid in live {
        let inst = func.insts[iid.index()];
        if inst.result.is_valid() && elem_ptr_idx.contains_key(&inst.result) {
            continue;
        }
        if !inst_uses_any(func, &inst, |v| elem_ptr_idx.contains_key(&v)) {
            continue;
        }
        let bb = func.inst_links[iid.index()].block;
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Load
                if !ops.is_empty()
                    && !inst.flags.contains(InstFlags::VOLATILE)
                    && func.value_type(inst.result) == Some(TypeId::I64) =>
            {
                let (idx, const_idx) = *elem_ptr_idx.get(&ValueId::new(ops[0]))?;
                accesses.push(HeapAccess {
                    iid,
                    bb,
                    is_store: false,
                    idx,
                    const_idx,
                });
            }
            Opcode::Store
                if ops.len() >= 2
                    && !inst.flags.contains(InstFlags::VOLATILE)
                    && func.value_type(ValueId::new(ops[1])) == Some(TypeId::I64) =>
            {
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if elem_ptr_idx.contains_key(&val) {
                    return None;
                }
                let (idx, const_idx) = *elem_ptr_idx.get(&dst)?;
                accesses.push(HeapAccess {
                    iid,
                    bb,
                    is_store: true,
                    idx,
                    const_idx,
                });
            }
            _ => return None,
        }
    }
    Some(accesses)
}

fn is_dealloc_only_slot_store(
    func: &Function,
    module: &Module,
    live: &[InstId],
    dst_ptr: ValueId,
) -> bool {
    let Some((slot, _)) = slot_and_const_offset(func, dst_ptr) else {
        return false;
    };
    let mut slot_ptrs: FxHashSet<ValueId> = FxHashSet::default();
    let mut progress = true;
    while progress {
        progress = false;
        for &iid in live {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() || slot_ptrs.contains(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            let m = (inst.op == Opcode::AddrOfSlot && ops.first().copied() == Some(slot.raw()))
                || (matches!(inst.op, Opcode::PtrOffset | Opcode::Bitcast)
                    && ops
                        .first()
                        .is_some_and(|&w| slot_ptrs.contains(&ValueId::new(w))));
            if m {
                slot_ptrs.insert(inst.result);
                progress = true;
            }
        }
    }
    let mut saw_drop = false;
    for &iid in live {
        let inst = func.insts[iid.index()];
        if inst.result.is_valid() && slot_ptrs.contains(&inst.result) {
            continue;
        }
        if !inst_uses_any(func, &inst, |u| slot_ptrs.contains(&u)) {
            continue;
        }
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Store if ops.len() >= 2 => {
                if !slot_ptrs.contains(&ValueId::new(ops[0]))
                    || slot_ptrs.contains(&ValueId::new(ops[1]))
                {
                    return false;
                }
            }
            Opcode::Call | Opcode::Invoke => {
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(cid) = cd.target else {
                    return false;
                };
                if !is_dealloc_only_vec_drop_glue(module, cid) {
                    return false;
                }
                saw_drop = true;
            }
            Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
            _ => return false,
        }
    }
    saw_drop
}

/// Resolves a pure forwarding block `bb` (only Phis + Jump) to its target, returning
/// `(target_bb, incoming_edge_bb_into_target, value_at_target)`.
fn resolve_forward_to_merge(
    func: &Function,
    src_bb: BlockId,
    mid_bb: BlockId,
    val_from_src: ValueId,
    visited: &mut FxHashSet<BlockId>,
) -> Option<(BlockId, BlockId, ValueId)> {
    // Check if `mid_bb` only contains optional Phis and a single `Jump(target)`.
    let mut cur_pred = src_bb;
    let mut cur_bb = mid_bb;
    let mut cur_val = val_from_src;
    for _ in 0..3 {
        let last = func.blocks[cur_bb.index()].last_inst;
        if !last.is_valid() || func.insts[last.index()].op != Opcode::Jump {
            return Some((cur_bb, cur_pred, cur_val));
        }
        let mut only_phis = true;
        let mut next_val = cur_val;
        for iid in func.block_insts(cur_bb) {
            if iid == last {
                continue;
            }
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Phi {
                only_phis = false;
                break;
            }
            if func
                .phi_incomings(&inst)
                .into_iter()
                .any(|(p, v)| p == cur_pred && v == cur_val)
            {
                next_val = inst.result;
            }
        }
        if !only_phis {
            return Some((cur_bb, cur_pred, cur_val));
        }
        visited.insert(cur_bb);
        let target = BlockId::new(func.inst_raw_operands(&func.insts[last.index()])[0]);
        cur_pred = cur_bb;
        cur_bb = target;
        cur_val = next_val;
    }
    Some((cur_bb, cur_pred, cur_val))
}

/// Checks if `phi_val` in `bb` equals `want_val` coming from predecessor `pred_bb`.
fn phi_takes(func: &Function, bb: BlockId, phi_val: ValueId, pred_bb: BlockId, want_val: ValueId) -> bool {
    if phi_val == want_val {
        return true;
    }
    let Some(meta) = func
        .value_meta(phi_val)
        .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))
    else {
        return false;
    };
    let iid = InstId::new(meta.def);
    if func.inst_links[iid.index()].block != bb || func.insts[iid.index()].op != Opcode::Phi {
        return false;
    }
    func.phi_incomings(&func.insts[iid.index()])
        .into_iter()
        .any(|(p, v)| p == pred_bb && v == want_val)
}

/// Matches a 1-based binary sift-up (`PushSite`) rooted at an `LShr(k_phi, 1)` instruction.
fn match_push_site(
    func: &Function,
    access_by_iid: &FxHashMap<InstId, &HeapAccess>,
    cap_val: ValueId,
    lshr_iid: InstId,
) -> Option<PushSite> {
    let lshr_inst = func.insts[lshr_iid.index()];
    let up_hdr = func.inst_links[lshr_iid.index()].block;
    let p_val = lshr_inst.result;
    let k_phi = match_lshr1(func, p_val)?;

    // `k_phi` must be a 2-incoming Phi in `up_hdr`: `[entry_pred: size_new], [latch_bb: p_val]`.
    let k_meta = func
        .value_meta(k_phi)
        .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))?;
    let k_iid = InstId::new(k_meta.def);
    if func.inst_links[k_iid.index()].block != up_hdr || func.insts[k_iid.index()].op != Opcode::Phi
    {
        return None;
    }
    let incs = func.phi_incomings(&func.insts[k_iid.index()]);
    if incs.len() != 2 {
        return None;
    }
    let (entry_pred_bb, size_new, latch_bb) = if incs[0].1 == p_val {
        (incs[1].0, incs[1].1, incs[0].0)
    } else if incs[1].1 == p_val {
        (incs[0].0, incs[0].1, incs[1].0)
    } else {
        return None;
    };
    let size_before = match_add_const(func, size_new, 1)?;

    // `entry_pred_bb` must branch on `size_new > 1` -> `(up_hdr, skip_from_entry)`.
    let ep_last = func.blocks[entry_pred_bb.index()].last_inst;
    if !ep_last.is_valid() || func.insts[ep_last.index()].op != Opcode::Branch {
        return None;
    }
    let ep_ops = func.inst_raw_operands(&func.insts[ep_last.index()]);
    let gt1_true = match_ugt1_cmp(func, ValueId::new(ep_ops[0]), size_new)?;
    let (enter_bb, skip_from_entry) = if gt1_true {
        (BlockId::new(ep_ops[1]), BlockId::new(ep_ops[2]))
    } else {
        (BlockId::new(ep_ops[2]), BlockId::new(ep_ops[1]))
    };
    if enter_bb != up_hdr {
        return None;
    }

    let mut internal_bbs: FxHashSet<BlockId> = FxHashSet::default();
    let mut owned_accesses: FxHashSet<InstId> = FxHashSet::default();
    internal_bbs.insert(up_hdr);

    // Optional bounds check `p_val < cap_val` at end of `up_hdr`.
    let load_bb = if let Some((ok_bb, panic_bb)) = match_bounds_check_block(func, up_hdr, p_val, cap_val)
    {
        internal_bbs.insert(panic_bb);
        internal_bbs.insert(ok_bb);
        ok_bb
    } else {
        up_hdr
    };

    // Find `hp = load heap[p_val]` in `load_bb`.
    let mut hp_load: Option<(InstId, ValueId)> = None;
    for iid in func.block_insts(load_bb) {
        if let Some(acc) = access_by_iid.get(&iid)
            && !acc.is_store
            && acc.idx == p_val
        {
            hp_load = Some((iid, func.insts[iid.index()].result));
            break;
        }
    }
    let (hp_iid, hp_val) = hp_load?;
    owned_accesses.insert(hp_iid);

    // `load_bb` must branch on `parent_worse(hp_val, val)` -> `(to_latch_bb, break_bb)`.
    let ld_last = func.blocks[load_bb.index()].last_inst;
    if !ld_last.is_valid() || func.insts[ld_last.index()].op != Opcode::Branch {
        return None;
    }
    let ld_ops = func.inst_raw_operands(&func.insts[ld_last.index()]);
    let cond = ValueId::new(ld_ops[0]);
    let (ca, cb, _) = match_icmp(func, cond)?;
    let val = if ca == hp_val {
        cb
    } else if cb == hp_val {
        ca
    } else {
        return None;
    };
    let (order, true_cont) = match_parent_worse_cmp(func, cond, hp_val, val)?;
    let (to_latch_bb, break_bb) = if true_cont {
        (BlockId::new(ld_ops[1]), BlockId::new(ld_ops[2]))
    } else {
        (BlockId::new(ld_ops[2]), BlockId::new(ld_ops[1]))
    };

    // Optional bounds check `k_phi < cap_val` between `load_bb` and `latch_bb`.
    let checked_latch = if to_latch_bb == latch_bb {
        latch_bb
    } else if let Some((ok_bb, panic_bb)) =
        match_bounds_check_block(func, to_latch_bb, k_phi, cap_val)
    {
        internal_bbs.insert(to_latch_bb);
        internal_bbs.insert(panic_bb);
        ok_bb
    } else {
        return None;
    };
    if checked_latch != latch_bb {
        return None;
    }
    internal_bbs.insert(latch_bb);

    // `latch_bb` must contain `store heap[k_phi], hp_val` and branch on `p_val > 1` -> `(up_hdr, exit_root)`.
    let mut latch_store_iid: Option<InstId> = None;
    for iid in func.block_insts(latch_bb) {
        if let Some(acc) = access_by_iid.get(&iid)
            && acc.is_store
            && acc.idx == k_phi
            && func.inst_raw_operands(&func.insts[iid.index()]).get(1).copied()
                == Some(hp_val.raw())
        {
            latch_store_iid = Some(iid);
            break;
        }
    }
    owned_accesses.insert(latch_store_iid?);

    let lt_last = func.blocks[latch_bb.index()].last_inst;
    if !lt_last.is_valid() || func.insts[lt_last.index()].op != Opcode::Branch {
        return None;
    }
    let lt_ops = func.inst_raw_operands(&func.insts[lt_last.index()]);
    let p_gt1_true = match_ugt1_cmp(func, ValueId::new(lt_ops[0]), p_val)?;
    let (back_bb, exit_root) = if p_gt1_true {
        (BlockId::new(lt_ops[1]), BlockId::new(lt_ops[2]))
    } else {
        (BlockId::new(lt_ops[2]), BlockId::new(lt_ops[1]))
    };
    if back_bb != up_hdr {
        return None;
    }

    // All three exits (`skip_from_entry`, `break_bb`, `exit_root`) must converge to `done_merge_bb`.
    let (m1, p1, v1) =
        resolve_forward_to_merge(func, entry_pred_bb, skip_from_entry, size_new, &mut internal_bbs)?;
    let (m2, p2, v2) =
        resolve_forward_to_merge(func, load_bb, break_bb, k_phi, &mut internal_bbs)?;
    let (m3, p3, v3) =
        resolve_forward_to_merge(func, latch_bb, exit_root, p_val, &mut internal_bbs)?;
    if m1 != m2 || m2 != m3 {
        return None;
    }
    let done_merge_bb = m1;
    internal_bbs.insert(done_merge_bb);

    // Find `k_final` Phi in `done_merge_bb` merging `(p1: v1)`, `(p2: v2)`, `(p3: v3)`.
    let mut k_final: Option<ValueId> = None;
    for iid in func.block_insts(done_merge_bb) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        if phi_takes(func, done_merge_bb, inst.result, p1, v1)
            && phi_takes(func, done_merge_bb, inst.result, p2, v2)
            && phi_takes(func, done_merge_bb, inst.result, p3, v3)
        {
            k_final = Some(inst.result);
            break;
        }
    }
    let k_final = k_final?;

    // Optional bounds check `k_final < cap_val` in `done_merge_bb` before final store.
    let (done_store_bb, hoist_panic) =
        if let Some((ok_bb, panic_bb)) = match_bounds_check_block(func, done_merge_bb, k_final, cap_val)
        {
            internal_bbs.insert(panic_bb);
            (ok_bb, Some((panic_bb, k_final)))
        } else {
            (done_merge_bb, None)
        };

    // Find final `store heap[k_final], val` in `done_store_bb` (must be first side effect).
    let mut done_store_iid: Option<InstId> = None;
    for iid in func.block_insts(done_store_bb) {
        let inst = &func.insts[iid.index()];
        if let Some(acc) = access_by_iid.get(&iid)
            && acc.is_store
            && acc.idx == k_final
            && func.inst_raw_operands(inst).get(1).copied() == Some(val.raw())
        {
            done_store_iid = Some(iid);
            break;
        }
        if inst.op != Opcode::Phi && classify_inst_effect(func, inst, None) > EffectKind::ReadOnly {
            return None;
        }
    }
    let done_store_iid = done_store_iid?;
    owned_accesses.insert(done_store_iid);

    // Verify no unexpected side effects inside internal blocks (excluding `owned_accesses` & panic blocks).
    if !verify_region_clean(func, &internal_bbs, &owned_accesses, Some(done_store_bb), done_store_iid) {
        return None;
    }

    Some(PushSite {
        entry_pred_bb,
        size_before,
        size_new,
        val,
        order,
        done_store_bb,
        done_store_iid,
        hoist_panic,
        old_internal_bbs: internal_bbs,
        owned_accesses,
    })
}

/// Matches a 1-based binary pop + sift-down (`PopSite`) rooted at a `Load(heap[1])` + `Load(heap[size])`.
fn match_pop_site(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    access_by_iid: &FxHashMap<InstId, &HeapAccess>,
    cap_val: ValueId,
    pop_entry_bb: BlockId,
) -> Option<PopSite> {
    // Find `key = load heap[1]` and `tail = load heap[size_before]` in `pop_entry_bb`.
    let mut key_iid: Option<InstId> = None;
    let mut tail_load: Option<(InstId, ValueId, ValueId)> = None;
    for iid in func.block_insts(pop_entry_bb) {
        let Some(acc) = access_by_iid.get(&iid) else {
            continue;
        };
        if acc.is_store {
            continue;
        }
        if acc.const_idx == Some(1) {
            key_iid = Some(iid);
        } else {
            tail_load = Some((iid, acc.idx, func.insts[iid.index()].result));
        }
    }
    let key_iid = key_iid?;
    let (tail_iid, size_before, tail_val) = tail_load?;

    // Check `pop_entry_bb` ends in `br (2 <= size_after), down_hdr, skip_bb` where `size_after = size_before - 1`.
    let pe_last = func.blocks[pop_entry_bb.index()].last_inst;
    if !pe_last.is_valid() || func.insts[pe_last.index()].op != Opcode::Branch {
        return None;
    }
    let pe_ops = func.inst_raw_operands(&func.insts[pe_last.index()]);
    let cond = ValueId::new(pe_ops[0]);
    let (ca, cb, _) = match_icmp(func, cond)?;
    let size_after = if match_sub_const(func, ca, 1) == Some(size_before) {
        ca
    } else if match_sub_const(func, cb, 1) == Some(size_before) {
        cb
    } else {
        return None;
    };
    let gt1_true = match_ugt1_cmp(func, cond, size_after)?;
    let (down_hdr, skip_from_entry) = if gt1_true {
        (BlockId::new(pe_ops[1]), BlockId::new(pe_ops[2]))
    } else {
        (BlockId::new(pe_ops[2]), BlockId::new(pe_ops[1]))
    };

    let mut internal_bbs: FxHashSet<BlockId> = FxHashSet::default();
    let mut owned_accesses: FxHashSet<InstId> = FxHashSet::default();
    owned_accesses.insert(key_iid);
    owned_accesses.insert(tail_iid);
    internal_bbs.insert(down_hdr);

    // Find `j_phi` (from `[pop_entry_bb: 1], [latch_bb: c_best]`) and `c_val` (either Phi `[pop_entry_bb: 2], [latch_bb: c_best*2]` or `j_phi * 2`).
    let mut j_phi_info: Option<(ValueId, BlockId, ValueId)> = None;
    let mut c_phi_val: Option<ValueId> = None;
    for iid in func.block_insts(down_hdr) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let incs = func.phi_incomings(&inst);
        if incs.len() != 2 {
            continue;
        }
        let (other_bb, other_v, init_v) = if incs[0].0 == pop_entry_bb {
            (incs[1].0, incs[1].1, incs[0].1)
        } else if incs[1].0 == pop_entry_bb {
            (incs[0].0, incs[0].1, incs[1].1)
        } else {
            continue;
        };
        if const_int_of(func, init_v).map(|(c, _)| c) == Some(1) {
            j_phi_info = Some((inst.result, other_bb, other_v));
        } else if const_int_of(func, init_v).map(|(c, _)| c) == Some(2) {
            c_phi_val = Some(inst.result);
        }
    }
    let (j_phi, latch_bb, c_best_from_latch) = j_phi_info?;
    let c_val = if let Some(cv) = c_phi_val {
        cv
    } else {
        // Look for `c = j_phi * 2` inside `down_hdr`.
        let mut found = None;
        for iid in func.block_insts(down_hdr) {
            let r = func.insts[iid.index()].result;
            if r.is_valid() && match_mul2(func, r) == Some(j_phi) {
                found = Some(r);
                break;
            }
        }
        found?
    };

    // `down_hdr` must branch on `c_val < size_after` -> `(cmp_children_bb, no_right_bb)`.
    let dh_last = func.blocks[down_hdr.index()].last_inst;
    if !dh_last.is_valid() || func.insts[dh_last.index()].op != Opcode::Branch {
        return None;
    }
    let dh_ops = func.inst_raw_operands(&func.insts[dh_last.index()]);
    let c_lt_size = match_ult_cmp(func, ValueId::new(dh_ops[0]), c_val, size_after)?;
    let (cmp_children_bb, no_right_bb) = if c_lt_size {
        (BlockId::new(dh_ops[1]), BlockId::new(dh_ops[2]))
    } else {
        (BlockId::new(dh_ops[2]), BlockId::new(dh_ops[1]))
    };
    internal_bbs.insert(cmp_children_bb);

    // In `cmp_children_bb`: loads `heap[c+1]` and `heap[c]`, selects `c_best_sel = select(better(h1, h0), c+1, c)`.
    let mut h0_load: Option<(InstId, ValueId)> = None;
    let mut h1_load: Option<(InstId, ValueId, ValueId)> = None;
    let mut sel_info: Option<(ValueId, HeapOrder)> = None;
    for iid in func.block_insts(cmp_children_bb) {
        if let Some(acc) = access_by_iid.get(&iid)
            && !acc.is_store
        {
            if acc.idx == c_val {
                h0_load = Some((iid, func.insts[iid.index()].result));
            } else if match_add_const(func, acc.idx, 1) == Some(c_val) {
                h1_load = Some((iid, acc.idx, func.insts[iid.index()].result));
            }
        }
    }
    let (h0_iid, h0_val) = h0_load?;
    let (h1_iid, c_plus_1, h1_val) = h1_load?;
    owned_accesses.insert(h0_iid);
    owned_accesses.insert(h1_iid);

    for iid in func.block_insts(cmp_children_bb) {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Select {
            let ops = func.inst_raw_operands(&inst);
            if ops.len() >= 3
                && ValueId::new(ops[1]) == c_plus_1
                && ValueId::new(ops[2]) == c_val
                && let Some(ord) = match_better_order(func, ValueId::new(ops[0]), h1_val, h0_val)
            {
                sel_info = Some((inst.result, ord));
                break;
            }
        }
    }
    let (c_best_sel, order) = sel_info?;

    // Both `cmp_children_bb` and `no_right_bb` must converge to `c_merge_bb` with `c_best == c_best_from_latch`.
    let (cm1, cp1, cv1) = resolve_forward_to_merge(
        func,
        down_hdr,
        no_right_bb,
        c_val,
        &mut internal_bbs,
    )?;
    let cmp_last = func.blocks[cmp_children_bb.index()].last_inst;
    if !cmp_last.is_valid() || func.insts[cmp_last.index()].op != Opcode::Jump {
        return None;
    }
    let cm2 = BlockId::new(func.inst_raw_operands(&func.insts[cmp_last.index()])[0]);
    if cm1 != cm2 {
        return None;
    }
    let c_merge_bb = cm1;
    internal_bbs.insert(c_merge_bb);
    if !phi_takes(func, c_merge_bb, c_best_from_latch, cp1, cv1)
        || !phi_takes(func, c_merge_bb, c_best_from_latch, cmp_children_bb, c_best_sel)
    {
        return None;
    }
    let c_best = c_best_from_latch;

    // Optional bounds check `c_best < cap_val` in `c_merge_bb`.
    let mut had_inner_bounds_check = false;
    let best_load_bb = if let Some((ok_bb, panic_bb)) =
        match_bounds_check_block(func, c_merge_bb, c_best, cap_val)
    {
        had_inner_bounds_check = true;
        internal_bbs.insert(panic_bb);
        internal_bbs.insert(ok_bb);
        ok_bb
    } else {
        c_merge_bb
    };

    // Load `h_best = load heap[c_best]` in `best_load_bb` and branch on `done(tail, h_best)`.
    let mut hbest_load: Option<(InstId, ValueId)> = None;
    for iid in func.block_insts(best_load_bb) {
        if let Some(acc) = access_by_iid.get(&iid)
            && !acc.is_store
            && acc.idx == c_best
        {
            hbest_load = Some((iid, func.insts[iid.index()].result));
            break;
        }
    }
    let (hbest_iid, hbest_val) = hbest_load?;
    owned_accesses.insert(hbest_iid);

    let bl_last = func.blocks[best_load_bb.index()].last_inst;
    if !bl_last.is_valid() || func.insts[bl_last.index()].op != Opcode::Branch {
        return None;
    }
    let bl_ops = func.inst_raw_operands(&func.insts[bl_last.index()]);
    let true_breaks = match_done_cmp(func, ValueId::new(bl_ops[0]), tail_val, hbest_val, order)?;
    let (break_bb, to_latch_bb) = if true_breaks {
        (BlockId::new(bl_ops[1]), BlockId::new(bl_ops[2]))
    } else {
        (BlockId::new(bl_ops[2]), BlockId::new(bl_ops[1]))
    };

    // Optional bounds check `j_phi < cap_val` before `latch_bb`.
    let checked_latch = if to_latch_bb == latch_bb {
        latch_bb
    } else if let Some((ok_bb, panic_bb)) =
        match_bounds_check_block(func, to_latch_bb, j_phi, cap_val)
    {
        had_inner_bounds_check = true;
        internal_bbs.insert(to_latch_bb);
        internal_bbs.insert(panic_bb);
        ok_bb
    } else {
        return None;
    };
    if checked_latch != latch_bb {
        return None;
    }
    internal_bbs.insert(latch_bb);

    // `latch_bb` stores `heap[j_phi] = hbest_val` and branches on `c_best * 2 <= size_after` -> `(down_hdr, exit_moved)`.
    let mut latch_store_iid: Option<InstId> = None;
    for iid in func.block_insts(latch_bb) {
        if let Some(acc) = access_by_iid.get(&iid)
            && acc.is_store
            && acc.idx == j_phi
            && func.inst_raw_operands(&func.insts[iid.index()]).get(1).copied()
                == Some(hbest_val.raw())
        {
            latch_store_iid = Some(iid);
            break;
        }
    }
    owned_accesses.insert(latch_store_iid?);

    let lt_last = func.blocks[latch_bb.index()].last_inst;
    if !lt_last.is_valid() || func.insts[lt_last.index()].op != Opcode::Branch {
        return None;
    }
    let lt_ops = func.inst_raw_operands(&func.insts[lt_last.index()]);
    let lt_cond = ValueId::new(lt_ops[0]);
    let (lca, lcb, _) = match_icmp(func, lt_cond)?;
    let next_c = if match_mul2(func, lca) == Some(c_best) {
        lca
    } else if match_mul2(func, lcb) == Some(c_best) {
        lcb
    } else {
        return None;
    };
    let le_true = match_ule_cmp(func, lt_cond, next_c, size_after)?;
    let (back_bb, exit_moved) = if le_true {
        (BlockId::new(lt_ops[1]), BlockId::new(lt_ops[2]))
    } else {
        (BlockId::new(lt_ops[2]), BlockId::new(lt_ops[1]))
    };
    if back_bb != down_hdr {
        return None;
    }

    // All three exits (`skip_from_entry`, `break_bb`, `exit_moved`) must converge to `done_merge_bb`.
    let (m1, p1, v1) = resolve_forward_to_merge(
        func,
        pop_entry_bb,
        skip_from_entry,
        ValueId::INVALID,
        &mut internal_bbs,
    )?;
    let (m2, p2, v2) =
        resolve_forward_to_merge(func, best_load_bb, break_bb, j_phi, &mut internal_bbs)?;
    let (m3, p3, v3) =
        resolve_forward_to_merge(func, latch_bb, exit_moved, c_best, &mut internal_bbs)?;
    if m1 != m2 || m2 != m3 {
        return None;
    }
    let done_merge_bb = m1;
    internal_bbs.insert(done_merge_bb);

    // Find `j_final` Phi in `done_merge_bb` merging `1` (from `pop_entry_bb`), `j_phi` (from `break_bb`), and `c_best` (from `latch_bb`).
    let mut j_final: Option<ValueId> = None;
    for iid in func.block_insts(done_merge_bb) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let ok_break = phi_takes(func, done_merge_bb, inst.result, p2, v2);
        let ok_moved = phi_takes(func, done_merge_bb, inst.result, p3, v3);
        let ok_skip = if v1.is_valid() {
            phi_takes(func, done_merge_bb, inst.result, p1, v1)
        } else {
            // Skip path carried constant 1 through an intermediate phi (`bb68: [bb66: 1], [bb78: c_best]`).
            func.phi_incomings(&inst).into_iter().any(|(p, v)| {
                p == p1
                    && (const_int_of(func, v).map(|(c, _)| c) == Some(1)
                        || func.value_meta(v).is_some_and(|m| {
                            !m.flags.contains(ValueFlags::IS_PARAM)
                                && func.insts[m.def as usize].op == Opcode::Phi
                                && func
                                    .phi_incomings(&func.insts[m.def as usize])
                                    .into_iter()
                                    .any(|(pp, pv)| {
                                        pp == pop_entry_bb
                                            && const_int_of(func, pv).map(|(c, _)| c) == Some(1)
                                    })
                        }))
            })
        };
        if ok_break && ok_moved && ok_skip {
            j_final = Some(inst.result);
            break;
        }
    }
    let j_final = j_final?;

    // Optional bounds check `j_final < cap_val` before final store.
    let done_store_bb = if let Some((ok_bb, panic_bb)) =
        match_bounds_check_block(func, done_merge_bb, j_final, cap_val)
    {
        had_inner_bounds_check = true;
        internal_bbs.insert(panic_bb);
        ok_bb
    } else {
        done_merge_bb
    };

    // If we eliminate inner bounds checks, verify `size_before < cap_val` and `size_before >= 1`
    // both dominate `pop_entry_bb` (so `1 <= idx <= size_after < cap_val` always holds).
    if had_inner_bounds_check
        && (!is_dominated_by_ult(func, cfg, dom, pop_entry_bb, size_before, cap_val)
            || !is_proven_nonzero_at(func, cfg, dom, pop_entry_bb, size_before))
    {
        return None;
    }

    // Find final `store heap[j_final], tail_val` in `done_store_bb` (must be first side effect).
    let mut done_store_iid: Option<InstId> = None;
    for iid in func.block_insts(done_store_bb) {
        let inst = &func.insts[iid.index()];
        if let Some(acc) = access_by_iid.get(&iid)
            && acc.is_store
            && acc.idx == j_final
            && func.inst_raw_operands(inst).get(1).copied() == Some(tail_val.raw())
        {
            done_store_iid = Some(iid);
            break;
        }
        if inst.op != Opcode::Phi && classify_inst_effect(func, inst, None) > EffectKind::ReadOnly {
            return None;
        }
    }
    let done_store_iid = done_store_iid?;
    owned_accesses.insert(done_store_iid);

    if !verify_region_clean(func, &internal_bbs, &owned_accesses, Some(done_store_bb), done_store_iid) {
        return None;
    }

    Some(PopSite {
        pop_entry_bb,
        size_before,
        size_after,
        tail: tail_val,
        order,
        done_store_bb,
        done_store_iid,
        old_internal_bbs: internal_bbs,
        owned_accesses,
    })
}

/// Verifies:
/// 1. No instruction inside `internal_bbs` (other than `owned_accesses` and cold panic blocks)
///    has memory write or call side effects.
/// 2. No value defined inside `internal_bbs` (excluding `done_store_bb` instructions after
///    `done_store_iid`) has any live use outside `internal_bbs`.
fn verify_region_clean(
    func: &Function,
    internal_bbs: &FxHashSet<BlockId>,
    owned_accesses: &FxHashSet<InstId>,
    done_store_bb: Option<BlockId>,
    done_store_iid: InstId,
) -> bool {
    let mut internal_defs: FxHashSet<ValueId> = FxHashSet::default();
    for &bb in internal_bbs {
        let is_panic = is_cold_panic_block(func, bb);
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.result.is_valid() {
                internal_defs.insert(inst.result);
            }
            if Some(bb) == done_store_bb && iid == done_store_iid {
                // Instructions after `done_store_iid` in `done_store_bb` are split into `post_bb`
                // and stay live; do not treat them as internal definitions or forbidden side effects.
                break;
            }
            if is_panic || owned_accesses.contains(&iid) || inst.op.is_terminator() || inst.op == Opcode::Phi
            {
                continue;
            }
            if classify_inst_effect(func, inst, None) > EffectKind::ReadOnly {
                return false;
            }
        }
    }
    // Check live uses outside `internal_bbs` (and in `done_store_bb` after `done_store_iid`).
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if internal_bbs.contains(&bb) && Some(bb) != done_store_bb {
            continue;
        }
        let mut past_store = done_store_bb != Some(bb);
        for iid in func.block_insts(bb) {
            if Some(bb) == done_store_bb && iid == done_store_iid {
                past_store = true;
                continue;
            }
            if !past_store {
                continue;
            }
            let inst = &func.insts[iid.index()];
            let mut escapes = false;
            for_each_inst_value_use(func, inst, |v| {
                if internal_defs.contains(&v) {
                    escapes = true;
                }
            });
            if escapes {
                return false;
            }
        }
    }
    true
}

/// Validates that the `size` SSA web across all pops and pushes is closed under:
/// `0`, `1` (matching an init `store heap[1], x`), `pop.size_after`, `push.size_new`, `Phi`, `Select`.
fn verify_size_web_closed(
    func: &Function,
    pops: &[PopSite],
    pushes: &[PushSite],
    has_init1: bool,
) -> bool {
    let mut allowed_updates: FxHashSet<ValueId> = FxHashSet::default();
    let mut worklist: Vec<ValueId> = Vec::new();
    for p in pops {
        allowed_updates.insert(p.size_after);
        worklist.push(p.size_before);
    }
    for p in pushes {
        allowed_updates.insert(p.size_new);
        worklist.push(p.size_before);
    }
    let mut visited: FxHashSet<ValueId> = FxHashSet::default();
    while let Some(v) = worklist.pop() {
        if !visited.insert(v) || allowed_updates.contains(&v) {
            continue;
        }
        if let Some((c, _)) = const_int_of(func, v) {
            if c == 0 || (c == 1 && has_init1) {
                continue;
            }
            return false;
        }
        let Some(meta) = func
            .value_meta(v)
            .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))
        else {
            return false;
        };
        let inst = &func.insts[meta.def as usize];
        match inst.op {
            Opcode::Phi => {
                let incs = func.phi_incomings(inst);
                if incs.is_empty() {
                    return false;
                }
                for (_, iv) in incs {
                    worklist.push(iv);
                }
            }
            Opcode::Select => {
                let ops = func.inst_raw_operands(inst);
                if ops.len() < 3 {
                    return false;
                }
                worklist.push(ValueId::new(ops[1]));
                worklist.push(ValueId::new(ops[2]));
            }
            _ => return false,
        }
    }
    true
}

/// Checks that `cap_val` cannot cause `j * 4` or `size + 2` to overflow `u64`
/// (true whenever `byte_sz = cap_val * 8` was overflow-checked or `cap_val <= isize::MAX / 8`).
fn cap_is_overflow_safe(func: &Function, root: &LocalAllocRoot) -> bool {
    if root.mul8_checked {
        return true;
    }
    if const_int_of(func, root.n_val).is_some_and(|(c, _)| c <= (1u128 << 59)) {
        return true;
    }
    false
}

/// Attempts to find and promote eligible non-escaping scalar binary heaps in `func`.
fn promote_quad_heaps(func: &mut Function, module: &Module) -> bool {
    let cfg = CfgInfo::compute(func);
    let dom = DomTree::compute(func, &cfg);
    let live = collect_live_insts(func);
    let roots = find_local_i64_alloc_roots(func, module, &live);
    if roots.is_empty() {
        return false;
    }

    for root in roots {
        if !cap_is_overflow_safe(func, &root) {
            continue;
        }
        let Some(accesses) = collect_heap_accesses(func, module, &live, &root) else {
            continue;
        };
        if accesses.len() < 6 {
            continue;
        }
        let access_by_iid: FxHashMap<InstId, &HeapAccess> =
            accesses.iter().map(|a| (a.iid, a)).collect();

        // Match all PushSites (`LShr(_, 1)`) and PopSites (`load heap[1]` + `load heap[size]`).
        let mut pushes = Vec::new();
        for &iid in &live {
            if func.insts[iid.index()].op == Opcode::LShr
                && let Some(ps) = match_push_site(func, &access_by_iid, root.n_val, iid)
            {
                pushes.push(ps);
            }
        }
        if pushes.is_empty() {
            continue;
        }

        let mut pop_candidate_bbs: FxHashSet<BlockId> = FxHashSet::default();
        for acc in &accesses {
            if !acc.is_store && acc.const_idx == Some(1) {
                pop_candidate_bbs.insert(acc.bb);
            }
        }
        let mut pops = Vec::new();
        for bb in pop_candidate_bbs {
            if let Some(ps) = match_pop_site(func, &cfg, &dom, &access_by_iid, root.n_val, bb) {
                pops.push(ps);
            }
        }
        if pops.is_empty() {
            continue;
        }

        // All pops and pushes must agree on the exact same `HeapOrder`.
        let order = pops[0].order;
        if pops.iter().any(|p| p.order != order) || pushes.iter().any(|p| p.order != order) {
            continue;
        }

        // Every heap access in `func` must belong to a matched PopSite, PushSite, or `store heap[1]`.
        let mut claimed: FxHashSet<InstId> = FxHashSet::default();
        let mut overlap = false;
        for p in &pops {
            for &iid in &p.owned_accesses {
                if !claimed.insert(iid) {
                    overlap = true;
                }
            }
        }
        for p in &pushes {
            for &iid in &p.owned_accesses {
                if !claimed.insert(iid) {
                    overlap = true;
                }
            }
        }
        if overlap {
            continue;
        }

        let mut all_accounted = true;
        let mut has_init1 = false;
        for acc in &accesses {
            if claimed.contains(&acc.iid) {
                continue;
            }
            if acc.is_store && acc.const_idx == Some(1) {
                has_init1 = true;
            } else {
                all_accounted = false;
                break;
            }
        }
        if !all_accounted {
            continue;
        }

        // Verify the `size` SSA web is closed (no arbitrary unvalidated size mutation).
        if !verify_size_web_closed(func, &pops, &pushes, has_init1) {
            continue;
        }

        // Rewrite all PopSites and PushSites for this heap to 4-ary layout!
        let heap_base = root.base_ptr;
        let cap_val = root.n_val;
        for pop in pops {
            rewrite::rewrite_pop_to_quad(func, heap_base, pop);
        }
        for push in pushes {
            rewrite::rewrite_push_to_quad(func, heap_base, cap_val, push);
        }
        return true;
    }
    false
}
