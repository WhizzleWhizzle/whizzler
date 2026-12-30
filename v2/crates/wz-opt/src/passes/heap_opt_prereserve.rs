//! Counted-loop `Vec::new()` / `String::new()` pre-reservation (`HeapOptPass` step 3A3).
//!
//! Recognizes local 24-byte `Vec<T>` / `String` slots (`{0: cap, 8: ptr, 16: len}`) that are:
//! 1. Initialized empty (`cap = 0, ptr = dangling(align), len = 0`) strictly before a counted
//!    loop `lp` (either `0..N`, countdown `N..0`, or slice pointer `start..end` with constant
//!    element stride `S`, including strength-reduced multipliers such as `n * 72`),
//! 2. Never mutated or escaped between initialization and loop entry,
//! 3. Unconditionally pushed to at least once on every non-exiting iteration of `lp` (proven via
//!    a loop-internal CFG cut check over `push_bbs`), with a single verified element layout
//!    `(elem_size, elem_align)` and no `cap` observation outside push/drop checks.
//!
//! Inserts a bounded guarded `___rust_alloc(N * elem_size, elem_align)` (`0 < N <= MAX_ELEMS`,
//! byte cap `<= 64 KiB`, overflow-free) in a dedicated preheader before `lp`, falling back
//! transparently to the untouched empty `Vec` on `N == 0`, `N > MAX_ELEMS`, or null allocation,
//! and keeping all original `RawVec::grow_one` guards and unwind/drop paths intact.

use std::collections::VecDeque;

use super::super::*;
use super::candidates::SlotTouches;
use super::{VecPreheader, extract_drop_glue_dealloc_spec};

const MAX_PRERESERVE_BYTES: u128 = 64 * 1024;
const MAX_COND_PRERESERVE_BYTES: u128 = 8 * 1024;
const MAX_PRERESERVE_ELEM_SIZE: u128 = 4096;
const MAX_PRERESERVE_SLOTS_PER_FUNC: usize = 4;

#[derive(Clone, Copy, Debug)]
enum TripCount {
    /// Existing dominating `I64` trip count `N`.
    Existing(ValueId),
    /// `(PtrToInt(end) - PtrToInt(start)) >> shift` when `end >u start`, else `0`.
    PtrDiffPow2 {
        start: ValueId,
        end: ValueId,
        shift: u32,
    },
}

#[inline]
fn value_dominates(func: &Function, dom: &DomTree, v: ValueId, bb: BlockId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let def_bb = func.inst_links[meta.def as usize].block;
    def_bb.is_valid() && dom.dominates(def_bb, bb)
}

/// Decomposes a non-negative linear expression `v = base * coeff` (`coeff >= 1`)
/// built from `Mul(x, c)`, `Shl(x, s)`, `Add(k1*x, k2*x)`, `Sub(k1*x, k2*x)`.
fn extract_linear_coeff(func: &Function, v: ValueId, depth: u8) -> Option<(ValueId, u128)> {
    if depth >= 6 {
        return Some((v, 1));
    }
    let Some(meta) = func.value_meta(v) else {
        return Some((v, 1));
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return Some((v, 1));
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Shl if ops.len() >= 2 => {
            if let Some((s, _)) = const_int_of(func, ValueId::new(ops[1]))
                && s <= 20
            {
                let (base, c) = extract_linear_coeff(func, ValueId::new(ops[0]), depth + 1)?;
                return c.checked_shl(s as u32).map(|k| (base, k));
            }
            Some((v, 1))
        }
        Opcode::Mul if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if let Some((k, _)) = const_int_of(func, b)
                && k > 0
            {
                let (base, c) = extract_linear_coeff(func, a, depth + 1)?;
                return c.checked_mul(k).map(|m| (base, m));
            }
            if let Some((k, _)) = const_int_of(func, a)
                && k > 0
            {
                let (base, c) = extract_linear_coeff(func, b, depth + 1)?;
                return c.checked_mul(k).map(|m| (base, m));
            }
            Some((v, 1))
        }
        Opcode::Add if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if let (Some((ba, ca)), Some((bb, cb))) = (
                extract_linear_coeff(func, a, depth + 1),
                extract_linear_coeff(func, b, depth + 1),
            ) && ba == bb
            {
                return ca.checked_add(cb).map(|k| (ba, k));
            }
            Some((v, 1))
        }
        Opcode::Sub if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if let (Some((ba, ca)), Some((bb, cb))) = (
                extract_linear_coeff(func, a, depth + 1),
                extract_linear_coeff(func, b, depth + 1),
            ) && ba == bb
                && ca > cb
            {
                return Some((ba, ca - cb));
            }
            Some((v, 1))
        }
        _ => Some((v, 1)),
    }
}

/// Finds an existing Rust global-allocator `___rust_alloc(i64, i64) -> ptr` in `module`.
fn find_rust_alloc_callee(module: &Module, summary: Option<&HeapOptSummary>) -> Option<FuncId> {
    let matches_rust_alloc = |fid: FuncId| -> bool {
        if classify_callee_allocator(module, fid) != Some(AllocatorKind::Alloc) {
            return false;
        }
        let name = module.func_name(fid).unwrap_or("");
        if !name.contains("rust_alloc") || name.contains("zeroed") {
            return false;
        }
        let sig = if let Some(f) = module.defined_func(fid) {
            &f.sig
        } else if let Some(ef) = module.extern_func(fid) {
            &ef.sig
        } else {
            return false;
        };
        !sig.variadic
            && sig.params.as_slice() == [TypeId::I64, TypeId::I64]
            && sig.returns.as_slice() == [TypeId::PTR]
    };
    if let Some(s) = summary {
        let mut best: Option<FuncId> = None;
        for &cid in &s.alloc_callees {
            if matches_rust_alloc(cid) {
                best = Some(best.map_or(cid, |prev| if cid.raw() < prev.raw() { cid } else { prev }));
            }
        }
        return best;
    }
    for ef in &module.extern_funcs {
        if matches_rust_alloc(ef.id) {
            return Some(ef.id);
        }
    }
    for f in &module.functions {
        if matches_rust_alloc(f.id) {
            return Some(f.id);
        }
    }
    None
}

fn find_loop_preheader_entry(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<(VecPreheader, BlockId)> {
    if let Some(ph) = lp.preheader
        && let last = func.blocks[ph.index()].last_inst
        && last.is_valid()
        && func.insts[last.index()].op == Opcode::Jump
        && func.inst_raw_operands(&func.insts[last.index()]).first().copied()
            == Some(lp.header.raw())
    {
        return Some((VecPreheader::Existing(ph), ph));
    }
    let mut outside_preds = cfg_info
        .preds(lp.header)
        .iter()
        .copied()
        .filter(|p| !loop_blocks.contains(p));
    let pred = outside_preds.next()?;
    if outside_preds.next().is_some() {
        return None;
    }
    let last = func.blocks[pred.index()].last_inst;
    if !last.is_valid()
        || !matches!(
            func.insts[last.index()].op,
            Opcode::Jump | Opcode::Branch | Opcode::Switch
        )
    {
        return None;
    }
    let term = func.insts[last.index()];
    if func
        .terminator_succs(&term)
        .into_iter()
        .filter(|&s| s == lp.header)
        .count()
        != 1
    {
        return None;
    }
    Some((
        VecPreheader::SplitEdge {
            pred,
            header: lp.header,
        },
        pred,
    ))
}

/// Checks if `end_ptr` is `PtrOffset(start_ptr, byte_off)` where `byte_off == n * stride`
/// (with `n: I64` dominating `pre_pred`).
fn match_slice_end_count(
    func: &Function,
    dom: &DomTree,
    start_ptr: ValueId,
    end_ptr: ValueId,
    stride: u128,
    pre_pred: BlockId,
) -> Option<TripCount> {
    if let Some(emeta) = func.value_meta(end_ptr)
        && !emeta.flags.contains(ValueFlags::IS_PARAM)
    {
        let einst = func.insts[emeta.def as usize];
        let eops = func.inst_raw_operands(&einst);
        if einst.op == Opcode::PtrOffset
            && eops.len() >= 2
            && ValueId::new(eops[0]) == start_ptr
            && let Some((base, coeff)) = extract_linear_coeff(func, ValueId::new(eops[1]), 0)
            && coeff == stride
            && func.value_type(base) == Some(TypeId::I64)
            && value_dominates(func, dom, base, pre_pred)
        {
            return Some(TripCount::Existing(base));
        }
    }
    if stride.is_power_of_two()
        && value_dominates(func, dom, start_ptr, pre_pred)
        && value_dominates(func, dom, end_ptr, pre_pred)
    {
        return Some(TripCount::PtrDiffPow2 {
            start: start_ptr,
            end: end_ptr,
            shift: stride.trailing_zeros(),
        });
    }
    None
}

/// Extracts an exact dominating trip count for a standard Rust counted loop:
/// - Slice pointer loop (`start_ptr..end_ptr`, step `+const_stride`),
/// - Index loop (`0..N`, step `+1`), or
/// - Countdown loop (`N..0`, step `-1`).
fn extract_loop_trip_count(
    func: &Function,
    dom: &DomTree,
    lp: &LoopInfo,
    loop_blocks: &FxHashSet<BlockId>,
    pre_pred: BlockId,
) -> Option<TripCount> {
    if lp.latches.is_empty() || lp.latches.len() > 2 {
        return None;
    }
    let hdr = lp.header;
    let hdr_last = func.blocks[hdr.index()].last_inst;
    if !hdr_last.is_valid() {
        return None;
    }

    // Collect candidate exit checks: `(cond_val, cont_on_true, is_top_tested)`.
    let mut checks: Vec<(ValueId, bool, bool)> = Vec::with_capacity(2);
    let hti = func.insts[hdr_last.index()];
    if hti.op == Opcode::Branch {
        let hops = func.inst_raw_operands(&hti);
        if hops.len() >= 3 {
            let (t_bb, f_bb) = (BlockId::new(hops[1]), BlockId::new(hops[2]));
            if loop_blocks.contains(&t_bb) && !loop_blocks.contains(&f_bb) {
                checks.push((ValueId::new(hops[0]), true, true));
            } else if loop_blocks.contains(&f_bb) && !loop_blocks.contains(&t_bb) {
                checks.push((ValueId::new(hops[0]), false, true));
            }
        }
    }
    if lp.latches.len() == 1 {
        let latch = lp.latches[0];
        let latch_last = func.blocks[latch.index()].last_inst;
        if latch_last.is_valid() {
            let lti = func.insts[latch_last.index()];
            if lti.op == Opcode::Branch {
                let lops = func.inst_raw_operands(&lti);
                if lops.len() >= 3 {
                    let (t_bb, f_bb) = (BlockId::new(lops[1]), BlockId::new(lops[2]));
                    if t_bb == hdr && !loop_blocks.contains(&f_bb) {
                        checks.push((ValueId::new(lops[0]), true, false));
                    } else if f_bb == hdr && !loop_blocks.contains(&t_bb) {
                        checks.push((ValueId::new(lops[0]), false, false));
                    }
                }
            }
        }
    }
    if checks.is_empty() {
        return None;
    }

    // Collect header PHIs `(phi_val, init_v, back_v)` where `pre_pred` supplies `init_v`
    // and every latch in `lp.latches` supplies the identical `back_v` (handling both
    // single-latch loops and 2-latch early-`continue` loops such as `service::circuit_breaker`).
    let mut hdr_phis: Vec<(ValueId, ValueId, ValueId)> = Vec::new();
    let expected_pairs = 1 + lp.latches.len();
    for iid in func.block_insts(hdr) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let ops = func.inst_raw_operands(&inst);
        if ops.len() != expected_pairs * 2 {
            continue;
        }
        let mut init_opt: Option<ValueId> = None;
        let mut back_opt: Option<ValueId> = None;
        let mut matched_latches = 0usize;
        let mut valid = true;
        for chunk in ops.as_chunks::<2>().0 {
            let pred = BlockId::new(chunk[0]);
            let val = ValueId::new(chunk[1]);
            if pred == pre_pred {
                if init_opt.is_some() {
                    valid = false;
                    break;
                }
                init_opt = Some(val);
            } else if lp.latches.contains(&pred) {
                if let Some(prev) = back_opt {
                    if prev != val {
                        valid = false;
                        break;
                    }
                } else {
                    back_opt = Some(val);
                }
                matched_latches += 1;
            } else {
                valid = false;
                break;
            }
        }
        if valid
            && matched_latches == lp.latches.len()
            && let (Some(init_v), Some(back_v)) = (init_opt, back_opt)
        {
            hdr_phis.push((inst.result, init_v, back_v));
        }
    }

    for (cond, cont_on_true, is_top) in checks {
        let Some(cmeta) = func.value_meta(cond) else {
            continue;
        };
        if cmeta.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let cinst = func.insts[cmeta.def as usize];
        if cinst.op != Opcode::ICmp {
            continue;
        }
        let Some(raw_pred) = ICmpPred::from_u16(cinst.aux) else {
            continue;
        };
        let cops = func.inst_raw_operands(&cinst);
        if cops.len() < 2 {
            continue;
        }
        let (lhs, rhs) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        // Normalize predicate to mean "continue while `a <pred> b`".
        let cont_pred = if cont_on_true {
            raw_pred
        } else {
            match raw_pred {
                ICmpPred::Eq => ICmpPred::Ne,
                ICmpPred::Ne => ICmpPred::Eq,
                ICmpPred::Ult => ICmpPred::Uge,
                ICmpPred::Ule => ICmpPred::Ugt,
                ICmpPred::Ugt => ICmpPred::Ule,
                ICmpPred::Uge => ICmpPred::Ult,
                ICmpPred::Slt => ICmpPred::Sge,
                ICmpPred::Sle => ICmpPred::Sgt,
                ICmpPred::Sgt => ICmpPred::Sle,
                ICmpPred::Sge => ICmpPred::Slt,
            }
        };

        for &(phi_val, init_v, back_v) in &hdr_phis {
            let tested = if is_top { phi_val } else { back_v };
            let (bound, norm_pred) = if lhs == tested {
                (rhs, cont_pred)
            } else if rhs == tested {
                let swapped = match cont_pred {
                    ICmpPred::Ult => ICmpPred::Ugt,
                    ICmpPred::Ule => ICmpPred::Uge,
                    ICmpPred::Ugt => ICmpPred::Ult,
                    ICmpPred::Uge => ICmpPred::Ule,
                    ICmpPred::Slt => ICmpPred::Sgt,
                    ICmpPred::Sle => ICmpPred::Sge,
                    ICmpPred::Sgt => ICmpPred::Slt,
                    ICmpPred::Sge => ICmpPred::Sle,
                    other => other,
                };
                (lhs, swapped)
            } else {
                continue;
            };

            let Some(bmeta) = func.value_meta(back_v) else {
                continue;
            };
            if bmeta.flags.contains(ValueFlags::IS_PARAM) {
                continue;
            }
            let binst = func.insts[bmeta.def as usize];
            let bops = func.inst_raw_operands(&binst);

            // Pattern 1: Pointer slice loop `back_v = PtrOffset(phi_val, const_stride)`.
            if binst.op == Opcode::PtrOffset
                && bops.len() >= 2
                && ValueId::new(bops[0]) == phi_val
                && matches!(norm_pred, ICmpPred::Ne | ICmpPred::Ult)
                && let Some((stride, _)) = const_int_of(func, ValueId::new(bops[1]))
                && stride > 0
                && stride <= 4096
                && let Some(tc) = match_slice_end_count(func, dom, init_v, bound, stride, pre_pred)
            {
                return Some(tc);
            }

            // Pattern 2: Count-up integer index `0..N` (`back_v = Add(phi_val, 1)`).
            if func.value_type(phi_val) == Some(TypeId::I64)
                && binst.op == Opcode::Add
                && bops.len() >= 2
                && matches!(norm_pred, ICmpPred::Ne | ICmpPred::Ult)
                && const_int_of(func, init_v).is_some_and(|(c, _)| c == 0)
                && value_dominates(func, dom, bound, pre_pred)
            {
                let (a, b) = (ValueId::new(bops[0]), ValueId::new(bops[1]));
                let step_ok = (a == phi_val && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
                    || (b == phi_val && const_int_of(func, a).is_some_and(|(c, _)| c == 1));
                if step_ok {
                    return Some(TripCount::Existing(bound));
                }
            }

            // Pattern 3: Countdown integer index `N..0` (`back_v = Sub(phi_val, 1)`).
            if func.value_type(phi_val) == Some(TypeId::I64)
                && matches!(binst.op, Opcode::Sub | Opcode::Add)
                && bops.len() >= 2
                && matches!(norm_pred, ICmpPred::Ne | ICmpPred::Ugt)
                && const_int_of(func, bound).is_some_and(|(c, _)| c == 0)
                && value_dominates(func, dom, init_v, pre_pred)
            {
                let (a, b) = (ValueId::new(bops[0]), ValueId::new(bops[1]));
                let step_ok = (binst.op == Opcode::Sub
                    && a == phi_val
                    && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
                    || (binst.op == Opcode::Add
                        && ((a == phi_val
                            && const_int_of(func, b).is_some_and(|(c, _)| c == u64::MAX as u128))
                            || (b == phi_val
                                && const_int_of(func, a)
                                    .is_some_and(|(c, _)| c == u64::MAX as u128))));
                if step_ok {
                    return Some(TripCount::Existing(init_v));
                }
            }
        }
    }
    None
}

fn is_raw_vec_grow_callee(
    module: &Module,
    summary: Option<&HeapOptSummary>,
    cid: FuncId,
) -> bool {
    if check_raw_vec_grow_one(module, summary, cid)
        || heap_opt_ext::is_known_cold_raw_vec_grow_extern(module, cid)
    {
        return true;
    }
    let name = module.func_name(cid).unwrap_or("");
    (name.contains("RawVec") || name.contains("raw_vec"))
        && (name.contains("grow_one")
            || name.contains("reserve_for_push")
            || name.contains("do_reserve_and_handle"))
}

/// Proves that every non-exiting iteration through `lp` (from `lp.header` back to `lp.header`)
/// visits at least one block in `push_bbs`.
fn every_iteration_hits_push(
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    loop_blocks: &FxHashSet<BlockId>,
    push_bbs: &FxHashSet<BlockId>,
) -> bool {
    if push_bbs.is_empty() {
        return false;
    }
    if push_bbs.contains(&lp.header) {
        return true;
    }
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut q: VecDeque<BlockId> = VecDeque::new();
    visited.insert(lp.header);
    q.push_back(lp.header);
    while let Some(bb) = q.pop_front() {
        for &succ in cfg_info.succs(bb) {
            if succ == lp.header {
                // Reached backedge without visiting any push block!
                return false;
            }
            if !loop_blocks.contains(&succ) || push_bbs.contains(&succ) {
                continue;
            }
            if visited.insert(succ) {
                q.push_back(succ);
            }
        }
    }
    true
}

/// Pre-reserves local 24-byte `Vec::new()` / `String::new()` slots pushed unconditionally
/// inside counted loops, eliminating `0 -> 4 -> 8 -> ... -> N` realloc cascades.
pub(super) fn prereserve_counted_loop_vecs(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
) -> bool {
    let Some(alloc_fid) = find_rust_alloc_callee(module, summary) else {
        return false;
    };
    if func.aux_calls.len() + MAX_PRERESERVE_SLOTS_PER_FUNC >= u16::MAX as usize {
        return false;
    }
    let live_insts = collect_live_insts(func);
    let touches = SlotTouches::of(func);

    for lp in &loops.loops {
        if lp.blocks.len() > 64
            || lp
                .blocks
                .iter()
                .any(|&b| func.blocks[b.index()].region.is_valid())
        {
            continue;
        }
        let slots = touches.vecs_passed_in(func, &lp.blocks);
        if slots.is_empty() {
            continue;
        }
        let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
        let Some((preheader, pre_pred)) =
            find_loop_preheader_entry(func, cfg_info, lp, &loop_blocks)
        else {
            continue;
        };
        let Some(trip) = extract_loop_trip_count(func, dom, lp, &loop_blocks, pre_pred) else {
            continue;
        };

        for slot in slots {
            if try_prereserve_slot(
                func,
                module,
                summary,
                cfg_info,
                dom,
                lp,
                &loop_blocks,
                &preheader,
                alloc_fid,
                trip,
                slot,
                &live_insts,
            ) {
                return true;
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn try_prereserve_slot(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    loop_blocks: &FxHashSet<BlockId>,
    preheader: &VecPreheader,
    alloc_fid: FuncId,
    trip: TripCount,
    slot: SlotId,
    live_insts: &[InstId],
) -> bool {
    // 1. Collect all constant-offset pointers into `slot` ({0: cap, 8: ptr, 16: len}).
    let mut ptr_off: FxHashMap<ValueId, u64> = FxHashMap::default();
    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::AddrOfSlot
            && inst.result.is_valid()
            && func.inst_raw_operands(&inst).first().copied() == Some(slot.raw())
        {
            ptr_off.insert(inst.result, 0);
        }
    }
    if ptr_off.is_empty() {
        return false;
    }
    let mut progress = true;
    while progress {
        progress = false;
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if inst.result.is_invalid() || ptr_off.contains_key(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if inst.op == Opcode::PtrOffset
                && ops.len() >= 2
                && let Some(&boff) = ptr_off.get(&ValueId::new(ops[0]))
            {
                let Some((delta, _)) = const_int_of(func, ValueId::new(ops[1])) else {
                    return false;
                };
                let Some(noff) = u64::try_from(delta).ok().and_then(|d| boff.checked_add(d)) else {
                    return false;
                };
                if !matches!(noff, 0 | 8 | 16) {
                    return false;
                }
                ptr_off.insert(inst.result, noff);
                progress = true;
            }
        }
    }

    // 2. Scan all uses of `slot`: locate the sole empty initialization before `lp`,
    //    verify all in-loop uses are `Vec::push`, and verify no pre-loop interference or `cap` leak.
    let mut cap_stores: Vec<(BlockId, InstId, u128)> = Vec::new();
    let mut ptr_stores: Vec<(BlockId, InstId, ValueId)> = Vec::new();
    let mut init_len_zero: Vec<(BlockId, InstId)> = Vec::new();
    let mut init_memsets: Vec<(BlockId, InstId)> = Vec::new();
    let mut outside_other_uses: Vec<(BlockId, InstId)> = Vec::new();
    let mut cap_loads_in_loop: FxHashSet<ValueId> = FxHashSet::default();
    let mut cap_loads_outside: FxHashSet<ValueId> = FxHashSet::default();
    let mut ptr_loads_in_loop: FxHashSet<ValueId> = FxHashSet::default();
    let mut len_loads_in_loop: FxHashSet<ValueId> = FxHashSet::default();
    let mut len_stores_in_loop: Vec<(BlockId, ValueId)> = Vec::new();
    let mut grow_calls_in_loop = 0usize;
    let mut drop_glues: Vec<FuncId> = Vec::new();

    for &iid in live_insts {
        let bb = func.inst_links[iid.index()].block;
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
            continue;
        }
        if !inst_uses_any(func, &inst, |u| ptr_off.contains_key(&u)) {
            continue;
        }
        if inst.op == Opcode::PtrOffset && ptr_off.contains_key(&inst.result) {
            continue;
        }

        if loop_blocks.contains(&bb) {
            match inst.op {
                Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() => {
                    let Some(&off) = ptr_off.get(&ValueId::new(ops[0])) else {
                        return false;
                    };
                    if !inst.result.is_valid() {
                        return false;
                    }
                    match (off, func.value_type(inst.result)) {
                        (0, Some(TypeId::I64)) => {
                            cap_loads_in_loop.insert(inst.result);
                        }
                        (8, Some(TypeId::PTR)) => {
                            ptr_loads_in_loop.insert(inst.result);
                        }
                        (16, Some(TypeId::I64)) => {
                            len_loads_in_loop.insert(inst.result);
                        }
                        _ => return false,
                    }
                }
                Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 => {
                    let dst = ValueId::new(ops[0]);
                    let val = ValueId::new(ops[1]);
                    if ptr_off.contains_key(&val)
                        || ptr_off.get(&dst) != Some(&16)
                        || func.value_type(val) != Some(TypeId::I64)
                    {
                        return false;
                    }
                    len_stores_in_loop.push((bb, val));
                }
                Opcode::Call | Opcode::Invoke => {
                    let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                        return false;
                    };
                    let CallTarget::Direct(cid) = cd.target else {
                        return false;
                    };
                    let args = call_arg_slice(func, &inst);
                    if args.is_empty()
                        || ptr_off.get(&ValueId::new(args[0])) != Some(&0)
                        || args[1..]
                            .iter()
                            .any(|&a| ptr_off.contains_key(&ValueId::new(a)))
                    {
                        return false;
                    }
                    if !is_raw_vec_grow_callee(module, summary, cid) {
                        return false;
                    }
                    grow_calls_in_loop += 1;
                }
                _ => return false,
            }
        } else {
            // Outside `lp`: record init stores, drop glues, and post-loop uses.
            match inst.op {
                Opcode::Memset if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 3 => {
                    if ptr_off.get(&ValueId::new(ops[0])) == Some(&0)
                        && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(b, _)| b == 0)
                        && const_int_of(func, ValueId::new(ops[2])).is_some_and(|(l, _)| l == 24)
                    {
                        init_memsets.push((bb, iid));
                    } else {
                        outside_other_uses.push((bb, iid));
                    }
                }
                Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 => {
                    let dst = ValueId::new(ops[0]);
                    let val = ValueId::new(ops[1]);
                    if ptr_off.contains_key(&val) {
                        outside_other_uses.push((bb, iid));
                        continue;
                    }
                    match ptr_off.get(&dst) {
                        Some(&0) => {
                            let Some((c, _)) = const_int_of(func, val) else {
                                return false;
                            };
                            cap_stores.push((bb, iid, c));
                        }
                        Some(&8) => {
                            ptr_stores.push((bb, iid, val));
                        }
                        Some(&16) => {
                            if const_int_of(func, val).is_some_and(|(c, _)| c == 0) {
                                init_len_zero.push((bb, iid));
                            } else {
                                outside_other_uses.push((bb, iid));
                            }
                        }
                        _ => outside_other_uses.push((bb, iid)),
                    }
                }
                Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() => {
                    if ptr_off.get(&ValueId::new(ops[0])) == Some(&0)
                        && inst.result.is_valid()
                        && func.value_type(inst.result) == Some(TypeId::I64)
                    {
                        cap_loads_outside.insert(inst.result);
                    }
                    outside_other_uses.push((bb, iid));
                }
                Opcode::Call | Opcode::Invoke => {
                    if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                        && let CallTarget::Direct(cid) = cd.target
                        && call_arg_slice(func, &inst).len() == 1
                        && ptr_off.get(&ValueId::new(call_arg_slice(func, &inst)[0])) == Some(&0)
                        && check_buffer_only_drop_glue(module, summary, cid)
                    {
                        drop_glues.push(cid);
                    }
                    outside_other_uses.push((bb, iid));
                }
                _ => outside_other_uses.push((bb, iid)),
            }
        }
    }

    if grow_calls_in_loop == 0
        || cap_stores.len() != 1
        || ptr_stores.len() != 1
        || len_stores_in_loop.is_empty()
    {
        return false;
    }
    let (init_bb, init_cap_iid, init_cap) = cap_stores[0];
    let (ptr_bb, init_ptr_iid, init_ptr_val) = ptr_stores[0];
    if init_cap != 0 || init_bb != ptr_bb || !dom.dominates(init_bb, lp.header) {
        return false;
    }
    let Some(elem_align) = const_dangling_ptr_align(func, init_ptr_val) else {
        return false;
    };
    if !elem_align.is_power_of_two() || elem_align > 64 {
        return false;
    }
    let has_zero_len = init_len_zero.iter().any(|&(b, _)| b == init_bb)
        || init_memsets.iter().any(|&(b, _)| b == init_bb);
    if !has_zero_len {
        return false;
    }

    // 3. Prove no intervening use of `slot` occurs between `init_bb` and `lp.header`.
    let mut pre_loop_bbs: FxHashSet<BlockId> = FxHashSet::default();
    let mut q: VecDeque<BlockId> = VecDeque::new();
    for &s in cfg_info.succs(init_bb) {
        if s != lp.header && !loop_blocks.contains(&s) && pre_loop_bbs.insert(s) {
            q.push_back(s);
        }
    }
    while let Some(b) = q.pop_front() {
        for &s in cfg_info.succs(b) {
            if s != lp.header && !loop_blocks.contains(&s) && pre_loop_bbs.insert(s) {
                q.push_back(s);
            }
        }
    }
    let mut init_pos: FxHashMap<InstId, usize> = FxHashMap::default();
    for (idx, iid) in func.block_insts(init_bb).enumerate() {
        init_pos.insert(iid, idx);
    }
    let first_init_pos = init_pos
        .get(&init_cap_iid)
        .copied()
        .unwrap_or(0)
        .min(init_pos.get(&init_ptr_iid).copied().unwrap_or(0));
    for &(ubb, uiid) in &outside_other_uses {
        if pre_loop_bbs.contains(&ubb) {
            return false;
        }
        if ubb == init_bb && init_pos.get(&uiid).copied().unwrap_or(usize::MAX) >= first_init_pos {
            return false;
        }
    }

    // 4. Verify `cap` is never directly observed as an exact capacity outside push/drop checks.
    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if inst_uses_any(func, &inst, |u| cap_loads_in_loop.contains(&u))
            && inst.op != Opcode::ICmp
        {
            return false;
        }
        if inst_uses_any(func, &inst, |u| cap_loads_outside.contains(&u)) {
            let ok = match inst.op {
                Opcode::ICmp => {
                    let ops = func.inst_raw_operands(&inst);
                    ops.len() >= 2
                        && matches!(
                            ICmpPred::from_u16(inst.aux),
                            Some(ICmpPred::Eq | ICmpPred::Ne)
                        )
                        && (const_int_of(func, ValueId::new(ops[0])).is_some_and(|(c, _)| c == 0)
                            || const_int_of(func, ValueId::new(ops[1]))
                                .is_some_and(|(c, _)| c == 0))
                }
                Opcode::Shl | Opcode::Mul | Opcode::Store => true,
                _ => false,
            };
            if !ok {
                return false;
            }
        }
    }

    // 5. Verify push increments (`len_new = len_old + 1`) and extract exact `elem_size`
    //    from every in-loop `PtrOffset(loaded_ptr, len * elem_size)`.
    let mut push_bbs: FxHashSet<BlockId> = FxHashSet::default();
    for &(sbb, new_len) in &len_stores_in_loop {
        let Some(meta) = func.value_meta(new_len) else {
            return false;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let sinst = func.insts[meta.def as usize];
        if sinst.op != Opcode::Add {
            return false;
        }
        let sops = func.inst_raw_operands(&sinst);
        if sops.len() < 2 {
            return false;
        }
        let (a, b) = (ValueId::new(sops[0]), ValueId::new(sops[1]));
        let inc_ok = (len_loads_in_loop.contains(&a)
            && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
            || (len_loads_in_loop.contains(&b)
                && const_int_of(func, a).is_some_and(|(c, _)| c == 1));
        if !inc_ok {
            return false;
        }
        push_bbs.insert(sbb);
    }
    let is_unconditional_push = every_iteration_hits_push(cfg_info, lp, loop_blocks, &push_bbs);
    if !is_unconditional_push
        && !push_bbs.iter().any(|&b| !func.blocks[b.index()].cold)
    {
        return false;
    }

    let mut elem_size: Option<u128> = None;
    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if !inst_uses_any(func, &inst, |u| ptr_loads_in_loop.contains(&u)) {
            continue;
        }
        let bb = func.inst_links[iid.index()].block;
        if !loop_blocks.contains(&bb) {
            return false;
        }
        let ops = func.inst_raw_operands(&inst);
        if inst.op != Opcode::PtrOffset
            || ops.len() < 2
            || !ptr_loads_in_loop.contains(&ValueId::new(ops[0]))
        {
            return false;
        }
        let Some((base, stride)) = extract_linear_coeff(func, ValueId::new(ops[1]), 0) else {
            return false;
        };
        if !len_loads_in_loop.contains(&base) || stride == 0 || stride > MAX_PRERESERVE_ELEM_SIZE {
            return false;
        }
        if let Some(prev) = elem_size {
            if prev != stride {
                return false;
            }
        } else {
            elem_size = Some(stride);
        }
    }
    let Some(elem_size) = elem_size else {
        return false;
    };
    if !elem_size.is_multiple_of(elem_align) {
        return false;
    }
    // Cross-check against any observed `buffer_only_drop_glue` layout.
    for &drop_fid in &drop_glues {
        if let Some((_, shift, drop_align)) = extract_drop_glue_dealloc_spec(module, drop_fid)
            && ((1u128 << shift) != elem_size || drop_align != elem_align)
        {
            return false;
        }
    }

    let byte_cap = if is_unconditional_push {
        MAX_PRERESERVE_BYTES
    } else {
        MAX_COND_PRERESERVE_BYTES
    };
    let max_elems = byte_cap / elem_size;
    if max_elems < 2 {
        return false;
    }

    // 6. All soundness proofs passed! Rewrite preheader with bounded guarded pre-allocation:
    //    `ph`: compute `n`; `Branch(n > 0 && n <= max_elems, alloc_bb, join_bb)`
    //    `alloc_bb`: `p = ___rust_alloc(n * elem_size, elem_align); Branch(p != null, store_bb, join_bb)`
    //    `store_bb`: `Store(slot+0, n, 8); Store(slot+8, p, 8); Jump(join_bb)`
    //    `join_bb`: `Jump(lp.header)` (preserving single-preheader Phi shape on `lp.header`).
    let ph = match *preheader {
        VecPreheader::Existing(b) => b,
        VecPreheader::SplitEdge { pred, header } => {
            let new_ph = func.create_block();
            func.blocks[new_ph.index()].cold = func.blocks[pred.index()].cold;
            func.blocks[new_ph.index()].region = func.blocks[pred.index()].region;
            replace_terminator_target(func, pred, header, new_ph);
            append_jump(func, new_ph, header);
            rename_phi_pred(func, header, pred, new_ph);
            new_ph
        }
    };
    let ph_last = func.blocks[ph.index()].last_inst;
    if !ph_last.is_valid() || func.insts[ph_last.index()].op != Opcode::Jump {
        return false;
    }
    unlink_inst_clean(func, ph_last);

    let alloc_bb = func.create_block();
    let store_bb = func.create_block();
    let join_bb = func.create_block();
    let ph_cold = func.blocks[ph.index()].cold;
    let ph_region = func.blocks[ph.index()].region;
    for b in [alloc_bb, store_bb, join_bb] {
        func.blocks[b.index()].cold = ph_cold;
        func.blocks[b.index()].region = ph_region;
    }

    let n_val = match trip {
        TripCount::Existing(v) => v,
        TripCount::PtrDiffPow2 { start, end, shift } => {
            let s_int = append_unary(func, ph, Opcode::PtrToInt, TypeId::I64, start);
            let e_int = append_unary(func, ph, Opcode::PtrToInt, TypeId::I64, end);
            let gt = append_icmp(func, ph, ICmpPred::Ugt, e_int, s_int);
            let diff = append_binop(func, ph, Opcode::Sub, TypeId::I64, e_int, s_int);
            let cnt = if shift == 0 {
                diff
            } else {
                let sh = append_const_int(func, ph, TypeId::I64, u128::from(shift));
                append_binop(func, ph, Opcode::LShr, TypeId::I64, diff, sh)
            };
            let z = append_const_int(func, ph, TypeId::I64, 0);
            let next_id = func.insts.len() as u32;
            let sel_v = func.alloc_value(next_id, TypeId::I64, ValueFlags::NONE);
            let (os, ol) = func.push_operands(&[gt.raw(), cnt.raw(), z.raw()]);
            let sid = func.append_inst(
                ph,
                Inst {
                    op: Opcode::Select,
                    flags: InstFlags::NONE,
                    result: sel_v,
                    ops_start: os,
                    ops_len: ol,
                    aux: 0,
                },
            );
            func.values[sel_v.index()].def = sid.raw();
            sel_v
        }
    };

    // Single unsigned range check: `(n - 1) <u max_elems`  <=>  `1 <= n <= max_elems`.
    let c1 = append_const_int(func, ph, TypeId::I64, 1);
    let n_minus_1 = append_binop(func, ph, Opcode::Sub, TypeId::I64, n_val, c1);
    let c_max = append_const_int(func, ph, TypeId::I64, max_elems);
    let in_range = append_icmp(func, ph, ICmpPred::Ult, n_minus_1, c_max);
    append_branch(func, ph, in_range, alloc_bb, join_bb);
    func.set_branch_weight(ph, 1000, 1);

    // `alloc_bb`: `p = ___rust_alloc(n * elem_size, elem_align); Branch(p != null, store_bb, join_bb)`.
    let bytes = if elem_size == 1 {
        n_val
    } else if elem_size.is_power_of_two() {
        let sh = append_const_int(func, alloc_bb, TypeId::I64, u128::from(elem_size.trailing_zeros()));
        append_binop(func, alloc_bb, Opcode::Shl, TypeId::I64, n_val, sh)
    } else {
        let esz = append_const_int(func, alloc_bb, TypeId::I64, elem_size);
        append_binop(func, alloc_bb, Opcode::Mul, TypeId::I64, n_val, esz)
    };
    let align_v = append_const_int(func, alloc_bb, TypeId::I64, elem_align);
    let call_aux = func.aux_calls.len() as u16;
    func.aux_calls.push(CallData {
        target: CallTarget::Direct(alloc_fid),
        fixed_arg_count: None,
        funclet: None,
    });
    let next_id = func.insts.len() as u32;
    let p_val = func.alloc_value(next_id, TypeId::PTR, ValueFlags::NONE);
    let (cos, col) = func.push_operands(&[bytes.raw(), align_v.raw()]);
    let call_iid = func.append_inst(
        alloc_bb,
        Inst {
            op: Opcode::Call,
            flags: InstFlags::NONE,
            result: p_val,
            ops_start: cos,
            ops_len: col,
            aux: call_aux,
        },
    );
    func.values[p_val.index()].def = call_iid.raw();
    let null_p = append_const_zero(func, alloc_bb, TypeId::PTR);
    let p_ok = append_icmp(func, alloc_bb, ICmpPred::Ne, p_val, null_p);
    append_branch(func, alloc_bb, p_ok, store_bb, join_bb);
    func.set_branch_weight(alloc_bb, 1000, 1);

    // `store_bb`: store `cap = n_val` at `slot+0`, `ptr = p_val` at `slot+8`.
    let s0 = append_slot_addr(func, store_bb, slot);
    let c8 = append_const_int(func, store_bb, TypeId::I64, 8);
    let s8 = append_binop(func, store_bb, Opcode::PtrOffset, TypeId::PTR, s0, c8);
    append_store(func, store_bb, s0, n_val, 8);
    append_store(func, store_bb, s8, p_val, 8);
    append_jump(func, store_bb, join_bb);

    // `join_bb`: jump to `lp.header` and update `lp.header`'s Phi predecessor `ph -> join_bb`.
    append_jump(func, join_bb, lp.header);
    rename_phi_pred(func, lp.header, ph, join_bb);
    true
}

#[cfg(test)]
mod tests {
    use super::super::super::*;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{InterpConfig, InterpValue, ModuleBuilder, Signature, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn prereserves_counted_slice_loop_vec_with_strength_reduced_stride_and_dual_push() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let alloc_fn = mb.declare_extern(
            "___rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let dealloc_fn = mb.declare_extern(
            "___rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::C,
            ),
        );
        let grow_fn = mb.declare_function(
            "alloc::raw_vec::RawVec::grow_one",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut gb = mb.build_function(grow_fn);
            let s = gb.param(0);
            let bb = gb.create_block();
            gb.switch_to_block(bb);
            let c0 = gb.const_int(TypeId::I64, 0);
            let c8 = gb.const_int(TypeId::I64, 8);
            let c4 = gb.const_int(TypeId::I64, 4);
            let c1 = gb.const_int(TypeId::I64, 1);
            let old_cap = gb.load(s, TypeId::I64, 8);
            let doubled = gb.binop(Opcode::Shl, InstFlags::NONE, old_cap, c1);
            let is_z = gb.icmp(ICmpPred::Eq, old_cap, c0);
            let new_cap = gb.select(is_z, c4, doubled);
            let new_bytes = gb.binop(Opcode::Shl, InstFlags::NONE, new_cap, c4);
            let new_ptr = gb.call(alloc_fn, &[new_bytes, c8], TypeId::PTR, None, None).unwrap();
            let old_ptr_slot = gb.ptr_offset(s, c8);
            let old_ptr = gb.load(old_ptr_slot, TypeId::PTR, 8);
            let old_bytes = gb.binop(Opcode::Shl, InstFlags::NONE, old_cap, c4);
            gb.memcpy(new_ptr, old_ptr, old_bytes, 8, false);
            gb.store(s, new_cap, 8);
            gb.store(old_ptr_slot, new_ptr, 8);
            let nz = gb.icmp(ICmpPred::Ne, old_cap, c0);
            let b_free = gb.create_block();
            let b_ret = gb.create_block();
            gb.branch(nz, b_free, b_ret);
            gb.switch_to_block(b_free);
            gb.call(dealloc_fn, &[old_ptr, old_bytes, c8], TypeId::VOID, None, None);
            gb.jump(b_ret);
            gb.switch_to_block(b_ret);
            gb.ret(&[]);
            gb.finish();
        }

        // Mirrors `service::circuit_breaker`: slice with stride 72 (`(n + (n << 3)) << 3`),
        // `Vec<(u64, u64)>` (elem_size=16, align=8), dual if/else push, returns sum of elements.
        let fid = mb.declare_function(
            "counted_vec_push_sum",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let n = b.param(0);
            let vec_slot = b.create_slot(24, 8);
            let src_buf = b.create_slot(72 * 16, 8);
            let [
                b_entry,
                b_hdr,
                b_even,
                b_odd,
                b_grow1,
                b_store1,
                b_grow2,
                b_store2,
                b_latch,
                b_done,
                b_free,
                b_ret,
            ] = std::array::from_fn(|_| b.create_block());

            b.switch_to_block(b_entry);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c3 = b.const_int(TypeId::I64, 3);
            let c4 = b.const_int(TypeId::I64, 4);
            let c8 = b.const_int(TypeId::I64, 8);
            let c16 = b.const_int(TypeId::I64, 16);
            let c72 = b.const_int(TypeId::I64, 72);
            let s0 = b.addr_of_slot(vec_slot);
            let s8 = b.ptr_offset(s0, c8);
            let s16 = b.ptr_offset(s0, c16);
            let dangling = b.cast(Opcode::IntToPtr, c8, TypeId::PTR);
            b.store(s0, c0, 8);
            b.store(s8, dangling, 8);
            b.store(s16, c0, 8);
            let start_p = b.addr_of_slot(src_buf);
            let n_shl3 = b.binop(Opcode::Shl, InstFlags::NONE, n, c3);
            let n_x9 = b.add(n, n_shl3);
            let n_x72 = b.binop(Opcode::Shl, InstFlags::NONE, n_x9, c3);
            let end_p = b.ptr_offset(start_p, n_x72);
            b.jump(b_hdr);

            b.switch_to_block(b_hdr);
            let (p_phi, cur_p) = b.phi(TypeId::PTR, &[(b_entry, start_p)]);
            let (i_phi, cur_i) = b.phi(TypeId::I64, &[(b_entry, c0)]);
            let done_cmp = b.icmp(ICmpPred::Eq, cur_p, end_p);
            let next_p = b.ptr_offset(cur_p, c72);
            let is_odd = b.binop(Opcode::And, InstFlags::NONE, cur_i, c1);
            let odd_flag = b.icmp(ICmpPred::Ne, is_odd, c0);
            let b_dispatch = b.create_block();
            b.branch(done_cmp, b_done, b_dispatch);

            b.switch_to_block(b_dispatch);
            b.branch(odd_flag, b_odd, b_even);

            b.switch_to_block(b_even);
            let len1 = b.load(s16, TypeId::I64, 8);
            let cap1 = b.load(s0, TypeId::I64, 8);
            let full1 = b.icmp(ICmpPred::Eq, len1, cap1);
            b.branch(full1, b_grow1, b_store1);
            b.switch_to_block(b_grow1);
            b.call(grow_fn, &[s0], TypeId::VOID, None, None);
            b.jump(b_store1);
            b.switch_to_block(b_store1);
            let p1 = b.load(s8, TypeId::PTR, 8);
            let off1 = b.binop(Opcode::Shl, InstFlags::NONE, len1, c4);
            let ep1 = b.ptr_offset(p1, off1);
            b.store(ep1, cur_i, 8);
            let ep1b = b.ptr_offset(ep1, c8);
            b.store(ep1b, c1, 8);
            let nlen1 = b.add(len1, c1);
            b.store(s16, nlen1, 8);
            b.jump(b_latch);

            b.switch_to_block(b_odd);
            let len2 = b.load(s16, TypeId::I64, 8);
            let cap2 = b.load(s0, TypeId::I64, 8);
            let full2 = b.icmp(ICmpPred::Eq, len2, cap2);
            b.branch(full2, b_grow2, b_store2);
            b.switch_to_block(b_grow2);
            b.call(grow_fn, &[s0], TypeId::VOID, None, None);
            b.jump(b_store2);
            b.switch_to_block(b_store2);
            let p2 = b.load(s8, TypeId::PTR, 8);
            let off2 = b.binop(Opcode::Shl, InstFlags::NONE, len2, c4);
            let ep2 = b.ptr_offset(p2, off2);
            b.store(ep2, cur_i, 8);
            let ep2b = b.ptr_offset(ep2, c8);
            b.store(ep2b, c0, 8);
            let nlen2 = b.add(len2, c1);
            b.store(s16, nlen2, 8);
            b.jump(b_latch);

            b.switch_to_block(b_latch);
            let next_i = b.add(cur_i, c1);
            b.add_phi_incoming(p_phi, b_latch, next_p);
            b.add_phi_incoming(i_phi, b_latch, next_i);
            b.jump(b_hdr);

            b.switch_to_block(b_done);
            let flen = b.load(s16, TypeId::I64, 8);
            let fcap = b.load(s0, TypeId::I64, 8);
            let fptr = b.load(s8, TypeId::PTR, 8);
            let nz = b.icmp(ICmpPred::Ne, fcap, c0);
            b.branch(nz, b_free, b_ret);

            b.switch_to_block(b_free);
            let fbytes = b.binop(Opcode::Shl, InstFlags::NONE, fcap, c4);
            b.call(dealloc_fn, &[fptr, fbytes, c8], TypeId::VOID, None, None);
            b.jump(b_ret);

            b.switch_to_block(b_ret);
            b.ret(&[flen]);
            b.finish();
        }

        let mut m = mb.finish();
        m.defined_func_mut(grow_fn).unwrap().meta.cold = true;
        verify_module(&m).unwrap();
        let before = m.clone();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(HeapOptPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        // Confirm `___rust_alloc` was inserted directly into `counted_vec_push_sum`.
        let f = m.defined_func(fid).unwrap();
        let has_alloc = f.aux_calls.iter().any(|cd| {
            matches!(cd.target, CallTarget::Direct(cid) if cid == alloc_fn)
        });
        assert!(has_alloc, "counted slice loop Vec must be pre-reserved");

        for n_val in [0i64, 1, 2, 7, 12] {
            crate::fuzz::diff_check_module(
                &before,
                &m,
                fid,
                &[InterpValue::i64(n_val)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }
}
