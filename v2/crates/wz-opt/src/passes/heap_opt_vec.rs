//! Loop-scoped 24-byte `Vec<T>` / `String` scratch buffer reuse (`HeapOptPass` step 3A2).
//!
//! Generalizes `hoist_loop_vecdeque_scratch` to standard 24-byte Rust `Vec<T>` / `String`
//! slots (`{0: cap, 8: ptr, 16: len}`) created and dropped inside a loop, supporting:
//! - **Pattern A (Empty init):** `Vec::new()` / `String::new()` (`cap = 0, ptr = dangling, len = 0`),
//!   grown via `RawVec::{grow_one, reserve, do_reserve_and_handle}` or verified nocapture methods.
//! - **Pattern B (Fixed initial alloc):** `Vec::with_capacity(K)` / `Utf8Sequences::new`
//!   (`p = ___rust_alloc(K * elem_sz, align); if p == null { oom } Store(cap, K); Store(ptr, p);
//!    Store(len, init_len)`), hoisted so iterations `1..N` reuse the existing buffer whenever
//!   `old_cap >= K` (eliminating per-iteration `malloc`, `free`, and warm-up `realloc`!).

use super::*;

#[path = "heap_opt_vec_candidates.rs"]
mod candidates;
#[path = "heap_opt_prereserve.rs"]
mod prereserve;
#[path = "heap_opt_sbo.rs"]
mod sbo;
#[path = "heap_opt_vec_ext.rs"]
mod ext;

#[derive(Clone, Debug)]
enum VecInitKind {
    /// `Vec::new()` / `String::new()` inside `init_bb`: `cap = 0, ptr = dangling(align), len = 0`.
    Empty {
        init_bb: BlockId,
        init_cap_iid: InstId,
        init_ptr_iid: InstId,
        elem_align: u128,
        init_memsets: Vec<(BlockId, InstId)>,
    },
    /// `Vec::with_capacity(K)` / `Utf8Sequences::new`:
    /// `alloc_bb: p = ___rust_alloc(alloc_bytes, align); Branch(p == null, oom_bb, ok_bb)`
    /// `ok_bb: Store(slot+0, K); Store(slot+8, p); Store(slot+16, init_len)`
    FixedAlloc {
        alloc_bb: BlockId,
        ok_bb: BlockId,
        alloc_iid: InstId,
        alloc_ptr: ValueId,
        init_cap: u128,
        init_cap_iid: InstId,
        init_ptr_iid: InstId,
        elem_align: u128,
        alloc_bytes: u128,
        oom_unwind: Option<BlockId>,
    },
}

enum VecPreheader {
    Existing(BlockId),
    SplitEdge { pred: BlockId, header: BlockId },
}

enum VecLoopExits {
    DedicatedNoPhi(BlockId),
    SplitEdges {
        edges: Vec<(BlockId, BlockId)>,
        exit_blocks: Vec<BlockId>,
    },
}

fn find_vec_loop_preheader_and_exits(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<(VecPreheader, VecLoopExits)> {
    let preheader = if let Some(ph) = lp.preheader
        && let last = func.blocks[ph.index()].last_inst
        && last.is_valid()
        && func.insts[last.index()].op == Opcode::Jump
        && func.inst_raw_operands(&func.insts[last.index()]).first().copied()
            == Some(lp.header.raw())
    {
        VecPreheader::Existing(ph)
    } else {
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
        VecPreheader::SplitEdge {
            pred,
            header: lp.header,
        }
    };

    let mut normal_exits: Vec<BlockId> = Vec::new();
    for &ex in &lp.exit_blocks {
        if !is_abnormal_exit(func, ex) {
            normal_exits.push(ex);
        }
    }
    if normal_exits.is_empty() {
        return None;
    }
    if normal_exits.len() == 1 {
        let ex = normal_exits[0];
        if cfg_info.preds(ex).iter().all(|p| loop_blocks.contains(p))
            && !func
                .block_insts(ex)
                .any(|iid| func.insts[iid.index()].op == Opcode::Phi)
        {
            return Some((preheader, VecLoopExits::DedicatedNoPhi(ex)));
        }
    }

    let normal_exit_set: FxHashSet<BlockId> = normal_exits.iter().copied().collect();
    let mut edges: Vec<(BlockId, BlockId)> = Vec::new();
    for &bb in &lp.blocks {
        let last = func.blocks[bb.index()].last_inst;
        if !last.is_valid() {
            continue;
        }
        let term = func.insts[last.index()];
        let succs = func.terminator_succs(&term);
        let mut seen_dst: FxHashSet<BlockId> = FxHashSet::default();
        for s in succs {
            if !normal_exit_set.contains(&s) {
                continue;
            }
            if !matches!(term.op, Opcode::Jump | Opcode::Branch | Opcode::Switch) {
                return None;
            }
            if !seen_dst.insert(s) {
                // Duplicate arm to the same exit block on one terminator.
                return None;
            }
            edges.push((bb, s));
        }
    }
    if edges.is_empty() || edges.len() > 12 {
        return None;
    }
    Some((
        preheader,
        VecLoopExits::SplitEdges {
            edges,
            exit_blocks: normal_exits,
        },
    ))
}

fn can_reach_loop_or_any_exit(
    cfg_info: &CfgInfo,
    start: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
    exits: &VecLoopExits,
) -> bool {
    match exits {
        VecLoopExits::DedicatedNoPhi(ex) => can_reach_loop_or_exit(cfg_info, start, loop_blocks, *ex),
        VecLoopExits::SplitEdges { exit_blocks, .. } => exit_blocks
            .iter()
            .any(|&ex| can_reach_loop_or_exit(cfg_info, start, loop_blocks, ex)),
    }
}

/// Hoists loop-local 24-byte `Vec<T>` / `String` scratch buffers out of loops so
/// one backing allocation is reused across all loop iterations and freed once on exit/unwind.
#[allow(clippy::too_many_arguments)]
pub(super) fn hoist_loop_vec_scratch(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    loops: &LoopForest,
) -> bool {
    let touches = candidates::SlotTouches::of(func);
    for lp in &loops.loops {
        let slots = touches.vecs_stored_in(func, &lp.blocks);
        if slots.is_empty() {
            continue;
        }
        let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
        let Some((preheader, exits)) =
            find_vec_loop_preheader_and_exits(func, cfg_info, lp, &loop_blocks)
        else {
            continue;
        };

        for slot in slots {
            if try_hoist_vec_slot_in_loop(
                func,
                module,
                summary,
                effects,
                cfg_info,
                dom,
                lp,
                &loop_blocks,
                &preheader,
                &exits,
                slot,
            ) {
                return true;
            }
        }
    }
    prereserve::prereserve_counted_loop_vecs(func, module, summary, cfg_info, dom, loops)
        || sbo::promote_local_vec_sbo(func, module, summary, cfg_info, dom)
}

/// Checks whether a callee taking `&mut Vec` / `&mut Utf8Sequences` at `param_idx` is a safe
/// non-capturing Vec/RawVec mutator or reader that never escapes `ptr`, never observes `cap`
/// externally, and never frees `slot` without leaving `cap == 0`.
fn is_safe_vec_slot_callee(
    module: &Module,
    summary: Option<&HeapOptSummary>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    callee_id: FuncId,
    param_idx: usize,
) -> bool {
    if check_raw_vec_grow_one(module, summary, callee_id) {
        return true;
    }
    if param_idx < 8
        && effects
            .and_then(|m| m.get(&callee_id))
            .is_some_and(|s| (s.vec_slot_safe_params & (1u8 << param_idx)) != 0)
    {
        return true;
    }
    // Common `RawVec` / `RawVecInner` reserve helpers taking `&mut RawVec` as param 0.
    let name = module.func_name(callee_id).unwrap_or("");
    if param_idx == 0
        && (name.contains("RawVec") || name.contains("raw_vec"))
        && (name.contains("grow_one")
            || name.contains("do_reserve_and_handle")
            || name.contains("reserve_for_push")
            || name.contains("reserve_exact")
            || name.contains("7reserve"))
    {
        return true;
    }
    if !check_callee_does_not_capture_param(module, summary, callee_id, param_idx) {
        return false;
    }
    let Some(callee) = module.defined_func(callee_id) else {
        return false;
    };
    if callee.blocks.is_empty()
        || callee.sig.variadic
        || matches!(
            callee.meta.linkage,
            Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
        )
    {
        return false;
    }
    let Some(&param_v) = callee.params.get(param_idx) else {
        return false;
    };
    // Verify `callee` never calls `___rust_dealloc` directly (only `RawVec` grow/realloc) and
    // never leaks `cap` (`Load(param_v + 0)`) into returns, stores to other memory, or arbitrary calls.
    let mut param_ptrs: FxHashMap<ValueId, u64> = FxHashMap::default();
    param_ptrs.insert(param_v, 0);
    let mut cap_vals: FxHashSet<ValueId> = FxHashSet::default();
    for bi in 0..callee.blocks.len() {
        for iid in callee.block_insts(BlockId::from_usize(bi)) {
            let inst = callee.insts[iid.index()];
            let ops = callee.inst_raw_operands(&inst);
            if inst.op == Opcode::PtrOffset
                && ops.len() >= 2
                && let Some(&boff) = param_ptrs.get(&ValueId::new(ops[0]))
                && let Some((d, _)) = const_int_of(callee, ValueId::new(ops[1]))
                && let Some(no) = u64::try_from(d).ok().and_then(|v| boff.checked_add(v))
                && matches!(no, 0 | 8 | 16)
            {
                param_ptrs.insert(inst.result, no);
            } else if inst.op == Opcode::Load
                && !ops.is_empty()
                && param_ptrs.get(&ValueId::new(ops[0])) == Some(&0)
                && inst.result.is_valid()
            {
                cap_vals.insert(inst.result);
            }
        }
    }
    for bi in 0..callee.blocks.len() {
        for iid in callee.block_insts(BlockId::from_usize(bi)) {
            let inst = callee.insts[iid.index()];
            if matches!(inst.op, Opcode::Call | Opcode::Invoke)
                && let Some(cd) = callee.aux_calls.get(inst.aux as usize)
            {
                match cd.target {
                    CallTarget::Direct(sub_id) => {
                        if classify_callee_allocator(module, sub_id) == Some(AllocatorKind::Dealloc)
                        {
                            return false;
                        }
                        if check_buffer_only_drop_glue(module, summary, sub_id) {
                            return false;
                        }
                        let args = call_arg_slice(callee, &inst);
                        for (ai, &raw) in args.iter().enumerate() {
                            let av = ValueId::new(raw);
                            if cap_vals.contains(&av) {
                                // Allow passing `cap` only to `RawVec` / `realloc` / `dealloc` helpers.
                                let sub_name = module.func_name(sub_id).unwrap_or("");
                                if !sub_name.contains("RawVec")
                                    && !sub_name.contains("raw_vec")
                                    && !matches!(
                                        classify_callee_allocator(module, sub_id),
                                        Some(AllocatorKind::Realloc)
                                    )
                                {
                                    return false;
                                }
                            }
                            if param_ptrs.contains_key(&av) {
                                // Only allow forwarding `param` (offset 0) to `RawVec` grow/reserve.
                                if param_ptrs.get(&av) != Some(&0) || ai != 0 {
                                    return false;
                                }
                                let sub_name = module.func_name(sub_id).unwrap_or("");
                                if !check_raw_vec_grow_one(module, summary, sub_id)
                                    && !((sub_name.contains("RawVec") || sub_name.contains("raw_vec"))
                                        && (sub_name.contains("grow")
                                            || sub_name.contains("reserve")))
                                {
                                    return false;
                                }
                            }
                        }
                    }
                    CallTarget::Indirect(_) => {
                        if inst_uses_any(callee, &inst, |u| {
                            param_ptrs.contains_key(&u) || cap_vals.contains(&u)
                        }) {
                            return false;
                        }
                    }
                }
            } else if !cap_vals.is_empty() && inst_uses_any(callee, &inst, |u| cap_vals.contains(&u)) {
                match inst.op {
                    Opcode::ICmp | Opcode::Sub | Opcode::Add | Opcode::Shl | Opcode::Mul => {}
                    _ => return false,
                }
            }
        }
    }
    true
}

/// Extracts `(dealloc_fid, elem_shift, elem_align)` from a `buffer_only_drop_glue` callee
/// (which checks `if cap != 0 { ___rust_dealloc(ptr, cap << shift, align) }`).
fn extract_drop_glue_dealloc_spec(
    module: &Module,
    drop_fid: FuncId,
) -> Option<(FuncId, u64, u128)> {
    let f = module.defined_func(drop_fid)?;
    let &p0 = f.params.first()?;
    let mut cap_loads: FxHashSet<ValueId> = FxHashSet::default();
    for bi in 0..f.blocks.len() {
        for iid in f.block_insts(BlockId::from_usize(bi)) {
            let inst = f.insts[iid.index()];
            let ops = f.inst_raw_operands(&inst);
            if inst.op == Opcode::Load
                && ops.first().copied() == Some(p0.raw())
                && inst.result.is_valid()
            {
                cap_loads.insert(inst.result);
            }
        }
    }
    for bi in 0..f.blocks.len() {
        for iid in f.block_insts(BlockId::from_usize(bi)) {
            let inst = f.insts[iid.index()];
            if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
                continue;
            }
            let Some(cd) = f.aux_calls.get(inst.aux as usize) else {
                continue;
            };
            let CallTarget::Direct(cid) = cd.target else {
                continue;
            };
            if classify_callee_allocator(module, cid) != Some(AllocatorKind::Dealloc) {
                continue;
            }
            let args = call_arg_slice(f, &inst);
            if args.len() != 3 {
                continue;
            }
            let shift = match_cap_byte_shift(f, ValueId::new(args[1]), &cap_loads)?;
            let (align, _) = const_int_of(f, ValueId::new(args[2]))?;
            if align.is_power_of_two() {
                return Some((cid, shift, align));
            }
        }
    }
    None
}

/// Checks if `val` is a direct `___rust_alloc(const_bytes, const_align)` call in `alloc_bb`
/// whose null-check branches directly to `ok_bb` (with `oom_bb` diverging) and `alloc_bb` is
/// `ok_bb`'s sole predecessor.
fn match_fixed_alloc_init(
    func: &Function,
    module: &Module,
    cfg_info: &CfgInfo,
    loop_blocks: &FxHashSet<BlockId>,
    ok_bb: BlockId,
    ptr_val: ValueId,
    exits: &VecLoopExits,
) -> Option<(BlockId, InstId, u128, u128, Option<BlockId>)> {
    let meta = func.value_meta(ptr_val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let alloc_iid = InstId::new(meta.def);
    let alloc_bb = func.inst_links[alloc_iid.index()].block;
    if !alloc_bb.is_valid() || !loop_blocks.contains(&alloc_bb) || alloc_bb == ok_bb {
        return None;
    }
    let inst = func.insts[alloc_iid.index()];
    if inst.op != Opcode::Call {
        return None;
    }
    let cd = func.aux_calls.get(inst.aux as usize)?;
    let CallTarget::Direct(cid) = cd.target else {
        return None;
    };
    if classify_callee_allocator(module, cid) != Some(AllocatorKind::Alloc) {
        return None;
    }
    let args = call_arg_slice(func, &inst);
    if args.len() != 2 {
        return None;
    }
    let (bytes, _) = const_int_of(func, ValueId::new(args[0]))?;
    let (align, _) = const_int_of(func, ValueId::new(args[1]))?;
    if bytes == 0 || !align.is_power_of_two() {
        return None;
    }
    if cfg_info.preds(ok_bb) != [alloc_bb] {
        return None;
    }
    // `alloc_bb` must end in `Branch(ptr == null, oom_bb, ok_bb)` (or `ptr != null`) with only
    // pure null-check instructions between `alloc_iid` and the terminator, and `oom_bb` diverging.
    let last = func.blocks[alloc_bb.index()].last_inst;
    if !last.is_valid() || func.insts[last.index()].op != Opcode::Branch {
        return None;
    }
    let mut cur = func.inst_links[alloc_iid.index()].next;
    while cur.is_valid() && cur != last {
        if !matches!(
            func.insts[cur.index()].op,
            Opcode::ICmp | Opcode::ConstZero | Opcode::ConstInt | Opcode::PtrToInt
        ) {
            return None;
        }
        cur = func.inst_links[cur.index()].next;
    }
    let br_ops = func.inst_raw_operands(&func.insts[last.index()]);
    if br_ops.len() < 3 {
        return None;
    }
    let (t_bb, e_bb) = (BlockId::new(br_ops[1]), BlockId::new(br_ops[2]));
    let oom_bb = if t_bb == ok_bb && e_bb != ok_bb {
        e_bb
    } else if e_bb == ok_bb && t_bb != ok_bb {
        t_bb
    } else {
        return None;
    };
    let oom_unw = ext::match_oom_diverging_block(func, cfg_info, loop_blocks, exits, oom_bb)?;
    // Ensure `ok_bb` has no Phis so splitting/inserting `buf_phi` is clean.
    let first_ok = func.blocks[ok_bb.index()].first_inst;
    if first_ok.is_valid() && func.insts[first_ok.index()].op == Opcode::Phi {
        return None;
    }
    // Ensure `alloc_ptr` is not used outside `ok_bb`'s dominated subtree (except the null check in `alloc_bb`).
    Some((alloc_bb, alloc_iid, bytes, align, oom_unw))
}

fn can_reach_block(cfg_info: &CfgInfo, start: BlockId, target: BlockId) -> bool {
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut work: Vec<BlockId> = vec![start];
    while let Some(cur) = work.pop() {
        if !visited.insert(cur) {
            continue;
        }
        if cur == target {
            return true;
        }
        for &s in cfg_info.succs(cur) {
            if !visited.contains(&s) {
                work.push(s);
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn verify_outside_inlined_deallocs(
    func: &Function,
    module: &Module,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    loop_blocks: &FxHashSet<BlockId>,
    live_insts: &[InstId],
    outside_cap_loads: &[(BlockId, ValueId)],
    outside_ptr_loads: &[(BlockId, ValueId)],
    dealloc_fid: FuncId,
    elem_shift: u64,
    elem_align: u128,
    outside_drop_bbs: &mut FxHashSet<BlockId>,
    exits: &VecLoopExits,
    guard_info: &mut ext::OutsideDeallocGuardInfo,
) -> bool {
    if outside_cap_loads.is_empty() && outside_ptr_loads.is_empty() {
        return true;
    }
    let mut cap_set: FxHashSet<ValueId> = FxHashSet::default();
    let mut ptr_set: FxHashSet<ValueId> = FxHashSet::default();
    for &(bb, v) in outside_cap_loads {
        if can_reach_block(cfg_info, bb, lp.header) {
            return false;
        }
        cap_set.insert(v);
    }
    for &(bb, v) in outside_ptr_loads {
        if can_reach_block(cfg_info, bb, lp.header) {
            return false;
        }
        ptr_set.insert(v);
    }
    let byte_vals = ext::collect_outside_derived_vals(
        func,
        cfg_info,
        lp,
        loop_blocks,
        live_insts,
        elem_shift,
        &mut cap_set,
        &mut ptr_set,
    );
    let mut zero_cmps: FxHashMap<ValueId, bool> = FxHashMap::default();
    let mut dealloc_bbs: Vec<BlockId> = Vec::new();
    for &iid in live_insts {
        let bb = func.inst_links[iid.index()].block;
        let inst = func.insts[iid.index()];
        let uses_cap = inst_uses_any(func, &inst, |u| cap_set.contains(&u));
        let uses_ptr = inst_uses_any(func, &inst, |u| ptr_set.contains(&u));
        let uses_bytes = inst_uses_any(func, &inst, |u| byte_vals.contains(&u));
        if !uses_cap && !uses_ptr && !uses_bytes {
            continue;
        }
        if loop_blocks.contains(&bb) || can_reach_block(cfg_info, bb, lp.header) {
            return false;
        }
        match inst.op {
            Opcode::ICmp if !uses_ptr => {
                let Some(nz) = ext::classify_zero_cmp(func, &inst) else {
                    return false;
                };
                if inst.result.is_valid() {
                    zero_cmps.insert(inst.result, nz);
                }
            }
            Opcode::Phi
                if (uses_cap && !uses_ptr && !uses_bytes && cap_set.contains(&inst.result))
                    || (uses_ptr && !uses_cap && !uses_bytes && ptr_set.contains(&inst.result))
                    || (uses_bytes
                        && !uses_cap
                        && !uses_ptr
                        && byte_vals.contains(&inst.result)) => {}
            Opcode::Shl | Opcode::Mul
                if uses_cap && !uses_ptr && !uses_bytes && byte_vals.contains(&inst.result) => {}
            Opcode::Call | Opcode::Invoke => {
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(cid) = cd.target else {
                    return false;
                };
                if cid != dealloc_fid
                    && classify_callee_allocator(module, cid) != Some(AllocatorKind::Dealloc)
                {
                    return false;
                }
                let args = call_arg_slice(func, &inst);
                if args.len() != 3 {
                    return false;
                }
                let p_ok = !uses_ptr || ptr_set.contains(&ValueId::new(args[0]));
                let b_arg = ValueId::new(args[1]);
                let b_ok = (!uses_bytes || byte_vals.contains(&b_arg))
                    && (!uses_cap || (elem_shift == 0 && cap_set.contains(&b_arg)));
                let a_ok = val_is_const_or_phi_of_const(func, ValueId::new(args[2]), elem_align);
                if !p_ok || !b_ok || !a_ok {
                    return false;
                }
                dealloc_bbs.push(bb);
            }
            _ => return false,
        }
    }
    ext::finalize_outside_dealloc_guards(
        func,
        cfg_info,
        live_insts,
        loop_blocks,
        exits,
        &zero_cmps,
        dealloc_bbs,
        outside_drop_bbs,
        guard_info,
    )
}

#[allow(clippy::too_many_arguments)]
fn try_hoist_vec_slot_in_loop(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    loop_blocks: &FxHashSet<BlockId>,
    preheader: &VecPreheader,
    exits: &VecLoopExits,
    slot: SlotId,
) -> bool {
    let live_insts = collect_live_insts(func);

    // 1. Collect all constant-offset pointers into `slot` ({0: cap, 8: ptr, 16: len}).
    let mut ptr_off: FxHashMap<ValueId, u64> = FxHashMap::default();
    for &iid in &live_insts {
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
        for &iid in &live_insts {
            let inst = func.insts[iid.index()];
            if inst.result.is_invalid() || ptr_off.contains_key(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if inst.op == Opcode::PtrOffset
                && ops.len() >= 2
                && let Some(&base_off) = ptr_off.get(&ValueId::new(ops[0]))
            {
                let Some((delta, _)) = const_int_of(func, ValueId::new(ops[1])) else {
                    return false;
                };
                let Some(new_off) = u64::try_from(delta).ok().and_then(|d| base_off.checked_add(d))
                else {
                    return false;
                };
                if !matches!(new_off, 0 | 8 | 16) {
                    return false;
                }
                ptr_off.insert(inst.result, new_off);
                progress = true;
            }
        }
    }

    // 2. Inspect every use of `slot` across the function.
    let mut in_loop_use_bbs: Vec<BlockId> = Vec::new();
    let mut lifetime_starts_in_loop: Vec<InstId> = Vec::new();
    let mut lifetime_ends_in_loop: Vec<InstId> = Vec::new();
    let mut ptr_loads_in_loop: FxHashSet<ValueId> = FxHashSet::default();
    let mut cap_loads_in_loop: FxHashSet<ValueId> = FxHashSet::default();
    let mut cap_stores: Vec<(BlockId, InstId, u128)> = Vec::new();
    let mut ptr_stores: Vec<(BlockId, InstId, ValueId)> = Vec::new();
    let mut init_memsets: Vec<(BlockId, InstId)> = Vec::new();
    let mut safe_slot_calls_in_loop: Vec<(BlockId, InstId)> = Vec::new();
    let mut drop_calls_in_loop: Vec<(BlockId, InstId, FuncId)> = Vec::new();
    let mut outside_drop_bbs: FxHashSet<BlockId> = FxHashSet::default();
    let mut outside_call_drop_bbs: FxHashSet<BlockId> = FxHashSet::default();
    let mut outside_cap_loads: Vec<(BlockId, ValueId)> = Vec::new();
    let mut outside_ptr_loads: Vec<(BlockId, ValueId)> = Vec::new();
    let mut has_outside_slot_reads = false;

    for &iid in &live_insts {
        let bb = func.inst_links[iid.index()].block;
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);

        if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
            if ops.first().copied() == Some(slot.raw()) {
                if !loop_blocks.contains(&bb) {
                    if inst.op == Opcode::LifetimeEnd && !can_reach_block(cfg_info, bb, lp.header) {
                        has_outside_slot_reads = true;
                        continue;
                    }
                    return false;
                }
                if inst.op == Opcode::LifetimeStart {
                    lifetime_starts_in_loop.push(iid);
                } else {
                    lifetime_ends_in_loop.push(iid);
                    in_loop_use_bbs.push(bb);
                }
            }
            continue;
        }

        if !inst_uses_any(func, &inst, |u| ptr_off.contains_key(&u)) {
            continue;
        }
        if inst.op == Opcode::PtrOffset && ptr_off.contains_key(&inst.result) {
            continue;
        }

        if !loop_blocks.contains(&bb) {
            if matches!(inst.op, Opcode::Call | Opcode::Invoke)
                && let args = call_arg_slice(func, &inst)
                && args.len() == 1
                && ptr_off.get(&ValueId::new(args[0])) == Some(&0)
                && let Some(cd) = func.aux_calls.get(inst.aux as usize)
                && let CallTarget::Direct(callee_id) = cd.target
                && check_buffer_only_drop_glue(module, summary, callee_id)
            {
                outside_drop_bbs.insert(bb);
                outside_call_drop_bbs.insert(bb);
                has_outside_slot_reads = true;
                continue;
            }
            if inst.op == Opcode::Load
                && !inst.flags.contains(InstFlags::VOLATILE)
                && !ops.is_empty()
                && inst.result.is_valid()
                && let Some(&off) = ptr_off.get(&ValueId::new(ops[0]))
            {
                match off {
                    0 if func.value_type(inst.result) == Some(TypeId::I64) => {
                        outside_cap_loads.push((bb, inst.result));
                        has_outside_slot_reads = true;
                        continue;
                    }
                    8 if func.value_type(inst.result) == Some(TypeId::PTR) => {
                        outside_ptr_loads.push((bb, inst.result));
                        has_outside_slot_reads = true;
                        continue;
                    }
                    _ => {}
                }
            }
            return false;
        }

        in_loop_use_bbs.push(bb);
        match inst.op {
            Opcode::Memset if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 3 => {
                if ptr_off.get(&ValueId::new(ops[0])) != Some(&0)
                    || const_int_of(func, ValueId::new(ops[1])).map(|(b, _)| b) != Some(0)
                    || const_int_of(func, ValueId::new(ops[2])).map(|(l, _)| l) != Some(24)
                {
                    return false;
                }
                init_memsets.push((bb, iid));
            }
            Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() => {
                let Some(&off) = ptr_off.get(&ValueId::new(ops[0])) else {
                    return false;
                };
                if !inst.result.is_valid() {
                    return false;
                }
                let ty = func.value_type(inst.result);
                match off {
                    0 => {
                        if ty != Some(TypeId::I64) {
                            return false;
                        }
                        cap_loads_in_loop.insert(inst.result);
                    }
                    8 => {
                        if ty != Some(TypeId::PTR) {
                            return false;
                        }
                        ptr_loads_in_loop.insert(inst.result);
                    }
                    16 => {
                        if ty != Some(TypeId::I64) {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 => {
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if ptr_off.contains_key(&val) {
                    return false;
                }
                let Some(&off) = ptr_off.get(&dst) else {
                    return false;
                };
                let ty = func.value_type(val);
                match off {
                    0 => {
                        if ty != Some(TypeId::I64) {
                            return false;
                        }
                        let Some((c, _)) = const_int_of(func, val) else {
                            return false;
                        };
                        cap_stores.push((bb, iid, c));
                    }
                    8 => {
                        if ty != Some(TypeId::PTR) {
                            return false;
                        }
                        ptr_stores.push((bb, iid, val));
                    }
                    16 => {
                        if ty != Some(TypeId::I64) {
                            return false;
                        }
                    }
                    _ => return false,
                }
            }
            Opcode::Call | Opcode::Invoke => {
                if inst.op == Opcode::Invoke
                    && (ops.len() < 2 || BlockId::new(ops[0]) == BlockId::new(ops[1]))
                {
                    return false;
                }
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(callee_id) = cd.target else {
                    return false;
                };
                let args = call_arg_slice(func, &inst);
                let mut slot_arg_idx: Option<usize> = None;
                for (ai, &raw) in args.iter().enumerate() {
                    if let Some(&off) = ptr_off.get(&ValueId::new(raw)) {
                        if off != 0 || slot_arg_idx.is_some() {
                            return false;
                        }
                        slot_arg_idx = Some(ai);
                    }
                }
                let Some(ai) = slot_arg_idx else {
                    return false;
                };
                if args.len() == 1
                    && ai == 0
                    && check_buffer_only_drop_glue(module, summary, callee_id)
                {
                    drop_calls_in_loop.push((bb, iid, callee_id));
                } else if is_safe_vec_slot_callee(module, summary, effects, callee_id, ai) {
                    safe_slot_calls_in_loop.push((bb, iid));
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    }

    // 3. Classify initialization pattern (Pattern A: Empty vs Pattern B: FixedAlloc).
    if cap_stores.len() != 1 || ptr_stores.len() != 1 {
        return false;
    }
    let (cap_bb, init_cap_iid, init_cap) = cap_stores[0];
    let (ptr_bb, init_ptr_iid, init_ptr_val) = ptr_stores[0];
    if cap_bb != ptr_bb {
        return false;
    }
    let init_kind = if init_cap == 0 {
        let Some(elem_align) = const_dangling_ptr_align(func, init_ptr_val) else {
            return false;
        };
        if !elem_align.is_power_of_two()
            || init_memsets.iter().any(|&(b, _)| b != cap_bb)
        {
            return false;
        }
        VecInitKind::Empty {
            init_bb: cap_bb,
            init_cap_iid,
            init_ptr_iid,
            elem_align,
            init_memsets,
        }
    } else if init_memsets.is_empty() {
        let Some((alloc_bb, alloc_iid, alloc_bytes, elem_align, oom_unwind)) =
            match_fixed_alloc_init(func, module, cfg_info, loop_blocks, cap_bb, init_ptr_val, exits)
        else {
            return false;
        };
        VecInitKind::FixedAlloc {
            alloc_bb,
            ok_bb: cap_bb,
            alloc_iid,
            alloc_ptr: init_ptr_val,
            init_cap,
            init_cap_iid,
            init_ptr_iid,
            elem_align,
            alloc_bytes,
            oom_unwind,
        }
    } else {
        return false;
    };

    let (init_dom_bb, len_reset_bb, elem_align) = match &init_kind {
        VecInitKind::Empty {
            init_bb, elem_align, ..
        } => (*init_bb, *init_bb, *elem_align),
        VecInitKind::FixedAlloc {
            alloc_bb,
            ok_bb,
            elem_align,
            ..
        } => (*alloc_bb, *ok_bb, *elem_align),
    };

    // Init must dominate every use of `slot` inside `loop_blocks`.
    if !in_loop_use_bbs
        .iter()
        .all(|&b| dom.dominates(len_reset_bb, b) || b == init_dom_bb)
    {
        return false;
    }
    if !lifetime_starts_in_loop.iter().all(|&iid| {
        let lbb = func.inst_links[iid.index()].block;
        dom.dominates(lbb, init_dom_bb) || dom.dominates(init_dom_bb, lbb)
    }) {
        return false;
    }

    // `len` (`slot + 16`) must be explicitly written in `len_reset_bb` before any read/call on `slot`.
    let mut resets_len = false;
    for iid in func.block_insts(len_reset_bb) {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Load if !ops.is_empty() => {
                if ptr_off.get(&ValueId::new(ops[0])) == Some(&16) && !resets_len {
                    return false;
                }
            }
            Opcode::Call | Opcode::Invoke => {
                let args = call_arg_slice(func, &inst);
                if args.iter().any(|&w| ptr_off.contains_key(&ValueId::new(w))) && !resets_len {
                    return false;
                }
            }
            Opcode::Store if ops.len() >= 2 && ptr_off.get(&ValueId::new(ops[0])) == Some(&16) => {
                resets_len = true;
            }
            _ => {}
        }
    }
    if !resets_len {
        return false;
    }

    // 4. Find all per-iteration deallocations (`___rust_dealloc` or `buffer_only_drop_glue(slot)`)
    //    inside `loop_blocks` and verify consistent `(dealloc_fid, elem_shift, elem_align)`.
    let mut dealloc_ptr_vals: FxHashSet<ValueId> = ptr_loads_in_loop.clone();
    if let VecInitKind::FixedAlloc { alloc_ptr, .. } = &init_kind {
        dealloc_ptr_vals.insert(*alloc_ptr);
    }
    let mut grown = true;
    while grown {
        grown = false;
        for &iid in &live_insts {
            let inst = func.insts[iid.index()];
            if inst.result.is_invalid() || dealloc_ptr_vals.contains(&inst.result) {
                continue;
            }
            if inst.op == Opcode::Phi {
                let mut any_in = false;
                let mut all_ok = true;
                for (_, inc) in func.phi_incomings(&inst) {
                    if dealloc_ptr_vals.contains(&inc) {
                        any_in = true;
                    } else if !is_const_dangling_or_null_ptr(func, inc) {
                        all_ok = false;
                        break;
                    }
                }
                if any_in && all_ok {
                    dealloc_ptr_vals.insert(inst.result);
                    grown = true;
                }
            }
        }
    }

    let mut dealloc_iids: Vec<InstId> = Vec::new();
    let mut dealloc_fid_opt: Option<FuncId> = None;
    let mut elem_shift_opt: Option<u64> = None;

    for &(_, diid, drop_fid) in &drop_calls_in_loop {
        let Some((dfid, shift, dalign)) = extract_drop_glue_dealloc_spec(module, drop_fid) else {
            return false;
        };
        if dalign != elem_align {
            return false;
        }
        if let Some(pf) = dealloc_fid_opt
            && pf != dfid
        {
            return false;
        }
        if let Some(ps) = elem_shift_opt
            && ps != shift
        {
            return false;
        }
        dealloc_fid_opt = Some(dfid);
        elem_shift_opt = Some(shift);
        dealloc_iids.push(diid);
    }

    for &iid in &live_insts {
        let bb = func.inst_links[iid.index()].block;
        if !loop_blocks.contains(&bb) {
            continue;
        }
        let inst = func.insts[iid.index()];
        if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
            continue;
        }
        let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
            continue;
        };
        let CallTarget::Direct(callee_id) = cd.target else {
            continue;
        };
        if classify_callee_allocator(module, callee_id) != Some(AllocatorKind::Dealloc) {
            continue;
        }
        let args = call_arg_slice(func, &inst);
        if args.len() != 3 || !dealloc_ptr_vals.contains(&ValueId::new(args[0])) {
            continue;
        }
        let Some(shift) = match_cap_byte_shift(func, ValueId::new(args[1]), &cap_loads_in_loop)
        else {
            return false;
        };
        if !val_is_const_or_phi_of_const(func, ValueId::new(args[2]), elem_align) {
            return false;
        }
        if let Some(pf) = dealloc_fid_opt
            && pf != callee_id
        {
            return false;
        }
        if let Some(ps) = elem_shift_opt
            && ps != shift
        {
            return false;
        }
        dealloc_fid_opt = Some(callee_id);
        elem_shift_opt = Some(shift);
        dealloc_iids.push(iid);
    }

    let (Some(dealloc_fid), Some(elem_shift)) = (dealloc_fid_opt, elem_shift_opt) else {
        return false;
    };

    // For Pattern B (`FixedAlloc`), verify `init_cap * (1 << elem_shift) == alloc_bytes`, and
    // verify `alloc_ptr` is only used inside `alloc_bb`'s null check or blocks dominated by `ok_bb`.
    if let VecInitKind::FixedAlloc {
        alloc_bb,
        ok_bb,
        alloc_ptr,
        init_cap,
        alloc_bytes,
        ..
    } = &init_kind
    {
        if (*init_cap).checked_shl(elem_shift as u32) != Some(*alloc_bytes) {
            return false;
        }
        for &iid in &live_insts {
            let ubb = func.inst_links[iid.index()].block;
            if ubb == *alloc_bb {
                continue;
            }
            if inst_uses_val(func, &func.insts[iid.index()], *alloc_ptr)
                && !dom.dominates(*ok_bb, ubb)
            {
                return false;
            }
        }
    }

    // Verify `cap` is never observed by user code outside capacity checks / dealloc / safe calls.
    let dealloc_set: FxHashSet<InstId> = dealloc_iids.iter().copied().collect();
    let safe_call_set: FxHashSet<InstId> = safe_slot_calls_in_loop.iter().map(|&(_, id)| id).collect();
    if !verify_vecdeque_cap_internal(
        func,
        &live_insts,
        &cap_loads_in_loop,
        &ptr_off,
        &ptr_loads_in_loop,
        &dealloc_set,
        &safe_call_set,
    ) {
        return false;
    }

    // Verify outside-loop `drop_glue(slot)` pads cannot re-enter `lp` or normal exits, and
    // verify any outside-loop inlined `cap != 0 -> ___rust_dealloc` guards cannot re-enter `lp`.
    for &db in &outside_call_drop_bbs {
        if can_reach_loop_or_any_exit(cfg_info, db, loop_blocks, exits) {
            return false;
        }
    }
    let mut outside_guard = ext::OutsideDeallocGuardInfo::default();
    if !verify_outside_inlined_deallocs(
        func,
        module,
        cfg_info,
        lp,
        loop_blocks,
        &live_insts,
        &outside_cap_loads,
        &outside_ptr_loads,
        dealloc_fid,
        elem_shift,
        elem_align,
        &mut outside_drop_bbs,
        exits,
        &mut outside_guard,
    ) {
        return false;
    }

    // 5. Collect unwind pads and potentially-unwinding non-Invoke calls across `loop_blocks`.
    let dealloc_bbs: FxHashSet<BlockId> = dealloc_iids
        .iter()
        .map(|&id| func.inst_links[id.index()].block)
        .collect();
    let mut live_slot_bbs: FxHashSet<BlockId> = FxHashSet::default();
    let mut live_work: Vec<BlockId> = vec![len_reset_bb];
    while let Some(cur) = live_work.pop() {
        if !live_slot_bbs.insert(cur) {
            continue;
        }
        if dealloc_bbs.contains(&cur) {
            continue;
        }
        for &s in cfg_info.succs(cur) {
            if s != lp.header && loop_blocks.contains(&s) && !live_slot_bbs.contains(&s) {
                live_work.push(s);
            }
        }
    }

    let mut extra_unwind_pads: Vec<BlockId> = Vec::new();
    let mut pad_seen: FxHashSet<BlockId> = FxHashSet::default();
    let mut pre_call_drains: Vec<InstId> = Vec::new();
    let mut drain_seen: FxHashSet<InstId> = FxHashSet::default();
    let (fixed_alloc_iid, fixed_oom_unwind) = match &init_kind {
        VecInitKind::FixedAlloc { alloc_iid, oom_unwind, .. } => (Some(*alloc_iid), *oom_unwind),
        VecInitKind::Empty { .. } => (None, None),
    };

    for &bb in loop_blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::Invoke => {
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() < 2 || BlockId::new(ops[0]) == BlockId::new(ops[1]) {
                        return false;
                    }
                    let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                        return false;
                    };
                    let is_safe_nounwind = match cd.target {
                        CallTarget::Direct(cid) => {
                            classify_callee_allocator(module, cid) == Some(AllocatorKind::Dealloc)
                                || effects.and_then(|m| m.get(&cid)).is_some_and(|s| s.nounwind)
                        }
                        _ => false,
                    };
                    if is_safe_nounwind {
                        continue;
                    }
                    let u_bb = BlockId::new(ops[1]);
                    if !u_bb.is_valid()
                        || find_cleanup_landingpad_inst(func, u_bb).is_none()
                        || can_reach_loop_or_any_exit(cfg_info, u_bb, loop_blocks, exits)
                    {
                        return false;
                    }
                    if !unwind_chain_drops_slot(func, u_bb, &outside_drop_bbs)
                        && pad_seen.insert(u_bb)
                    {
                        extra_unwind_pads.push(u_bb);
                    }
                }
                Opcode::Call => {
                    let eff = classify_inst_effect(func, &inst, effects);
                    if eff < EffectKind::MayTrap
                        || safe_call_set.contains(&iid)
                        || dealloc_set.contains(&iid)
                        || fixed_alloc_iid == Some(iid)
                    {
                        continue;
                    }
                    if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                        && let CallTarget::Direct(cid) = cd.target
                        && ext::is_proven_nounwind_direct_call(module, effects, cid)
                        && !inst_uses_any(func, &inst, |u| {
                            ptr_off.contains_key(&u) || dealloc_ptr_vals.contains(&u)
                        })
                    {
                        continue;
                    }
                    if bb == init_dom_bb || bb == len_reset_bb || pre_call_drains.len() >= 12 {
                        return false;
                    }
                    let last = func.blocks[bb.index()].last_inst;
                    let is_tail_diverging = last.is_valid()
                        && func.inst_links[iid.index()].next == last
                        && matches!(
                            func.insts[last.index()].op,
                            Opcode::Unreachable | Opcode::Trap | Opcode::Resume
                        );
                    if !is_tail_diverging && live_slot_bbs.contains(&bb) {
                        return false;
                    }
                    if drain_seen.insert(iid) {
                        pre_call_drains.push(iid);
                    }
                }
                Opcode::IndirectCall | Opcode::TailCall => {
                    if classify_inst_effect(func, &inst, effects) >= EffectKind::MayTrap {
                        return false;
                    }
                }
                Opcode::InlineAsm | Opcode::InlineAsmBr
                    if func
                        .aux_asm
                        .get(inst.aux as usize)
                        .is_none_or(|a| a.options.may_unwind) =>
                {
                    return false;
                }
                _ => {}
            }
        }
    }
    if let Some(u_bb) = fixed_oom_unwind
        && !unwind_chain_drops_slot(func, u_bb, &outside_drop_bbs)
        && pad_seen.insert(u_bb)
    {
        extra_unwind_pads.push(u_bb);
    }
    if !ext::outside_deallocs_guarded_from(cfg_info, &outside_guard, &extra_unwind_pads) {
        return false;
    }

    // 6. All soundness checks passed! Apply rewrite:
    //    (a) Initialize `slot` once at `bb0` (when extra unwind pads exist) or `preheader`.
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
    let init_before = if extra_unwind_pads.is_empty() && !has_outside_slot_reads {
        func.blocks[ph.index()].last_inst
    } else {
        func.blocks[0].first_inst
    };
    if !init_before.is_valid() {
        return false;
    }
    let ph_slot = insert_slot_addr_before(func, init_before, slot);
    insert_lifetime_before(func, init_before, Opcode::LifetimeStart, slot);
    let c0 = insert_const_int_before(func, init_before, TypeId::I64, 0);
    let c8 = insert_const_int_before(func, init_before, TypeId::I64, 8);
    let c16 = insert_const_int_before(func, init_before, TypeId::I64, 16);
    let c_align = insert_const_int_before(func, init_before, TypeId::I64, elem_align);
    let c_dangling = insert_unary_before(func, init_before, Opcode::IntToPtr, TypeId::PTR, c_align);
    let p_ptr = insert_binop_before(func, init_before, Opcode::PtrOffset, TypeId::PTR, ph_slot, c8);
    let p_len =
        insert_binop_before(func, init_before, Opcode::PtrOffset, TypeId::PTR, ph_slot, c16);
    insert_store_before(func, init_before, ph_slot, c0, 8);
    insert_store_before(func, init_before, p_ptr, c_dangling, 8);
    insert_store_before(func, init_before, p_len, c0, 8);

    //    (b) Remove per-iteration `LifetimeStart` / `LifetimeEnd`.
    for iid in lifetime_starts_in_loop {
        if func.inst_links[iid.index()].block.is_valid() {
            unlink_inst_clean(func, iid);
        }
    }
    for iid in lifetime_ends_in_loop {
        if func.inst_links[iid.index()].block.is_valid() {
            unlink_inst_clean(func, iid);
        }
    }

    //    (c) Rewrite per-iteration initialization.
    match init_kind {
        VecInitKind::Empty {
            init_cap_iid,
            init_ptr_iid,
            init_memsets,
            ..
        } => {
            for (_, iid) in init_memsets {
                if func.inst_links[iid.index()].block.is_valid() {
                    unlink_inst_clean(func, iid);
                }
            }
            unlink_inst_clean(func, init_cap_iid);
            unlink_inst_clean(func, init_ptr_iid);
        }
        VecInitKind::FixedAlloc {
            alloc_bb,
            ok_bb,
            alloc_iid,
            alloc_ptr,
            init_cap,
            init_cap_iid,
            init_ptr_iid,
            ..
        } => {
            // Split `alloc_bb` right before `alloc_iid`:
            //   `alloc_bb`: `old_cap = Load(slot+0); Branch(old_cap >= init_cap, reuse_bb, do_alloc_bb)`
            //   `reuse_bb`: `reused_ptr = Load(slot+8); Jump(ok_bb)`
            //   `do_alloc_bb`: original `alloc_iid ..= Branch(p == null, oom_bb, alloc_ok_bb)`
            //   `alloc_ok_bb`: `Store(slot+0, init_cap); Store(slot+8, p); Jump(ok_bb)`
            //   `ok_bb`: `buf_phi = Phi(reuse_bb: reused_ptr, alloc_ok_bb: p); ...`
            let do_alloc_bb = func.create_block();
            let reuse_bb = func.create_block();
            let alloc_ok_bb = func.create_block();
            func.blocks[do_alloc_bb.index()].cold = true;
            func.blocks[alloc_ok_bb.index()].cold = true;
            func.blocks[reuse_bb.index()].cold = func.blocks[alloc_bb.index()].cold;
            func.blocks[reuse_bb.index()].region = func.blocks[alloc_bb.index()].region;
            func.blocks[do_alloc_bb.index()].region = func.blocks[alloc_bb.index()].region;
            func.blocks[alloc_ok_bb.index()].region = func.blocks[alloc_bb.index()].region;

            let mut moved = Vec::new();
            let mut cur = alloc_iid;
            while cur.is_valid() {
                moved.push(cur);
                cur = func.inst_links[cur.index()].next;
            }
            for miid in moved {
                func.unlink_inst(miid);
                append_existing_inst(func, do_alloc_bb, miid);
            }
            // Retarget `do_alloc_bb`'s `ok_bb` branch target to `alloc_ok_bb`.
            replace_terminator_target(func, do_alloc_bb, ok_bb, alloc_ok_bb);
            // Rename `alloc_bb` -> `do_alloc_bb` on `oom_bb` Phis if any.
            let do_last = func.blocks[do_alloc_bb.index()].last_inst;
            if do_last.is_valid() {
                let term = func.insts[do_last.index()];
                for s in func.terminator_succs(&term) {
                    if s != alloc_ok_bb {
                        rename_phi_pred(func, s, alloc_bb, do_alloc_bb);
                    }
                }
            }

            // Build `alloc_bb` fast-path reuse check: `old_cap >= init_cap`.
            let chk_slot = append_slot_addr(func, alloc_bb, slot);
            let old_cap = append_load(func, alloc_bb, chk_slot, TypeId::I64, 8);
            let k_val = append_const_int(func, alloc_bb, TypeId::I64, init_cap);
            let has_cap = append_icmp(func, alloc_bb, ICmpPred::Uge, old_cap, k_val);
            append_branch(func, alloc_bb, has_cap, reuse_bb, do_alloc_bb);

            // Build `reuse_bb`: load existing buffer pointer.
            let r_c8 = append_const_int(func, reuse_bb, TypeId::I64, 8);
            let r_pptr =
                append_binop(func, reuse_bb, Opcode::PtrOffset, TypeId::PTR, chk_slot, r_c8);
            let reused_ptr = append_load(func, reuse_bb, r_pptr, TypeId::PTR, 8);
            append_jump(func, reuse_bb, ok_bb);

            // Build `alloc_ok_bb`: store newly allocated `(init_cap, alloc_ptr)` into `slot`.
            let a_c8 = append_const_int(func, alloc_ok_bb, TypeId::I64, 8);
            let a_pptr =
                append_binop(func, alloc_ok_bb, Opcode::PtrOffset, TypeId::PTR, chk_slot, a_c8);
            let a_k = append_const_int(func, alloc_ok_bb, TypeId::I64, init_cap);
            append_store(func, alloc_ok_bb, chk_slot, a_k, 8);
            append_store(func, alloc_ok_bb, a_pptr, alloc_ptr, 8);
            append_jump(func, alloc_ok_bb, ok_bb);

            // Unlink original `cap = init_cap` & `ptr = alloc_ptr` stores in `ok_bb`, and insert
            // `buf_phi = Phi(reuse_bb: reused_ptr, alloc_ok_bb: alloc_ptr)` at top of `ok_bb`.
            unlink_inst_clean(func, init_cap_iid);
            unlink_inst_clean(func, init_ptr_iid);
            let first_ok = func.blocks[ok_bb.index()].first_inst;
            let (phi_s, phi_l) = func.push_operands(&[
                reuse_bb.raw(),
                reused_ptr.raw(),
                alloc_ok_bb.raw(),
                alloc_ptr.raw(),
            ]);
            let buf_phi_val = func.alloc_value(func.insts.len() as u32, TypeId::PTR, ValueFlags::NONE);
            let phi_inst = Inst {
                op: Opcode::Phi,
                flags: InstFlags::NONE,
                result: buf_phi_val,
                ops_start: phi_s,
                ops_len: phi_l,
                aux: 0,
            };
            let phi_iid = if first_ok.is_valid() {
                func.insert_inst_before(first_ok, phi_inst)
            } else {
                func.append_inst(ok_bb, phi_inst)
            };
            func.values[buf_phi_val.index()].def = phi_iid.raw();

            // Rewrite all uses of `alloc_ptr` outside `do_alloc_bb` and `alloc_ok_bb` (and not
            // inside `phi_iid` itself) to `buf_phi_val`.
            for bi in 0..func.blocks.len() {
                let bb = BlockId::from_usize(bi);
                if bb == do_alloc_bb || bb == alloc_ok_bb {
                    continue;
                }
                let bi_insts: Vec<InstId> = func.block_insts(bb).collect();
                for iid in bi_insts {
                    if iid == phi_iid {
                        continue;
                    }
                    replace_use_in_inst(func, iid, alloc_ptr, buf_phi_val);
                }
            }
        }
    }

    //    (d) Neutralize per-iteration `___rust_dealloc` / `buffer_only_drop_glue(slot)`.
    for iid in dealloc_iids {
        if func.inst_links[iid.index()].block.is_valid() {
            neutralize_void_call_or_invoke(func, iid);
        }
    }

    //    (e) Emit single conditional dealloc + cap zeroing + `LifetimeEnd` on each normal exit.
    let emit_exit_cleanup = |func: &mut Function, dst_bb: BlockId| -> (BlockId, BlockId) {
        let exit_pre_bb = func.create_block();
        let exit_free_bb = func.create_block();
        let exit_done_bb = func.create_block();
        func.blocks[exit_free_bb.index()].cold = true;

        let ex_slot = append_slot_addr(func, exit_pre_bb, slot);
        let ex_cap = append_load(func, exit_pre_bb, ex_slot, TypeId::I64, 8);
        let ex_zero = append_const_int(func, exit_pre_bb, TypeId::I64, 0);
        let ex_is_zero = append_icmp(func, exit_pre_bb, ICmpPred::Eq, ex_cap, ex_zero);
        append_branch(func, exit_pre_bb, ex_is_zero, exit_done_bb, exit_free_bb);

        let f_c8 = append_const_int(func, exit_free_bb, TypeId::I64, 8);
        let f_p_ptr =
            append_binop(func, exit_free_bb, Opcode::PtrOffset, TypeId::PTR, ex_slot, f_c8);
        let f_ptr = append_load(func, exit_free_bb, f_p_ptr, TypeId::PTR, 8);
        let f_bytes = if elem_shift == 0 {
            ex_cap
        } else {
            let sh = append_const_int(func, exit_free_bb, TypeId::I64, u128::from(elem_shift));
            append_binop(func, exit_free_bb, Opcode::Shl, TypeId::I64, ex_cap, sh)
        };
        let f_align = append_const_int(func, exit_free_bb, TypeId::I64, elem_align);
        append_direct_void_call(func, exit_free_bb, dealloc_fid, &[f_ptr, f_bytes, f_align]);
        let f_zero = append_const_int(func, exit_free_bb, TypeId::I64, 0);
        append_store(func, exit_free_bb, ex_slot, f_zero, 8);
        append_jump(func, exit_free_bb, exit_done_bb);

        if !has_outside_slot_reads {
            append_lifetime(func, exit_done_bb, Opcode::LifetimeEnd, slot);
        }
        append_jump(func, exit_done_bb, dst_bb);
        (exit_pre_bb, exit_done_bb)
    };
    match exits {
        VecLoopExits::DedicatedNoPhi(exit_bb) => {
            let (exit_pre_bb, _) = emit_exit_cleanup(func, *exit_bb);
            for &src_bb in loop_blocks {
                replace_terminator_target(func, src_bb, *exit_bb, exit_pre_bb);
            }
        }
        VecLoopExits::SplitEdges { edges, .. } => {
            for &(src_bb, dst_bb) in edges {
                let (exit_pre_bb, exit_done_bb) = emit_exit_cleanup(func, dst_bb);
                replace_terminator_target(func, src_bb, dst_bb, exit_pre_bb);
                rename_phi_pred(func, dst_bb, src_bb, exit_done_bb);
            }
        }
    }

    //    (f) Emit conditional free + cap=0 on extra unwind landing pads and pre-call drains.
    for u_bb in extra_unwind_pads {
        insert_landingpad_vecdeque_free(func, u_bb, slot, elem_shift, elem_align, dealloc_fid);
    }
    for call_iid in pre_call_drains {
        insert_pre_call_vecdeque_free(func, call_iid, slot, elem_shift, elem_align, dealloc_fid);
    }

    true
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InstFlags, InterpConfig, InterpValue, ModuleBuilder, Opcode,
        Signature, TypeId, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::HeapOptPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn hoists_fixed_alloc_vec_scratch_in_loop_and_preserves_semantics() {
        // Models `for i in 0..n { let v = Utf8Sequences::new(i, i + 1); acc += v[0].0 + v[0].1; drop(v); }`
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc_fn = mb.declare_extern(
            "__rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let dealloc_fn = mb.declare_extern(
            "__rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::C,
            ),
        );
        // Cold `RawVec::grow_one` hook so step 3C cannot stack-promote the Vec, ensuring
        // step 3A2 (`hoist_loop_vec_scratch` Pattern B) is directly exercised.
        let grow_fn = mb.declare_function(
            "_RNvMs_NtCs0_5alloc7raw_vecNtB4_6RawVec8grow_one",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut gb = mb.build_function(grow_fn);
            let b0 = gb.create_block();
            gb.switch_to_block(b0);
            gb.ret(&[]);
            gb.finish();
        }
        let f_id = mb.declare_function(
            "loop_utf8_seq_scratch",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let n = b.param(0);
            let slot = b.create_slot(24, 8);
            let b_pre = b.create_block();
            let b_hdr = b.create_block();
            let b_alloc = b.create_block();
            let b_oom = b.create_block();
            let b_ok = b.create_block();
            let b_grow = b.create_block();
            let b_use = b.create_block();
            let b_free = b.create_block();
            let b_latch = b.create_block();
            let b_exit = b.create_block();

            b.switch_to_block(b_pre);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c3 = b.const_int(TypeId::I64, 3);
            let c4 = b.const_int(TypeId::I64, 4);
            let c8 = b.const_int(TypeId::I64, 8);
            let c16 = b.const_int(TypeId::I64, 16);
            let c99 = b.const_int(TypeId::I64, 99);
            let nullp = b.const_zero(TypeId::PTR);
            let has_iters = b.icmp(ICmpPred::Ugt, n, c0);
            b.branch(has_iters, b_hdr, b_exit);

            b.switch_to_block(b_hdr);
            let (ip, iv) = b.phi(TypeId::I64, &[(b_pre, c0)]);
            let (ap, acc) = b.phi(TypeId::I64, &[(b_pre, c0)]);
            b.jump(b_alloc);

            b.switch_to_block(b_alloc);
            let p = b.call(alloc_fn, &[c8, c4], TypeId::PTR, None, None).unwrap();
            let is_null = b.icmp(ICmpPred::Eq, p, nullp);
            b.branch(is_null, b_oom, b_ok);

            b.switch_to_block(b_oom);
            b.unreachable();

            b.switch_to_block(b_ok);
            let s0 = b.addr_of_slot(slot);
            let s8 = b.ptr_offset(s0, c8);
            let s16 = b.ptr_offset(s0, c16);
            let iv_w = b.cast(Opcode::Trunc, iv, TypeId::I32);
            let iv1 = b.add(iv, c1);
            let iv1_w = b.cast(Opcode::Trunc, iv1, TypeId::I32);
            b.store(p, iv_w, 4);
            let p4 = b.ptr_offset(p, c4);
            b.store(p4, iv1_w, 4);
            b.store(s0, c1, 8);
            b.store(s8, p, 8);
            b.store(s16, c1, 8);
            let need_grow = b.icmp(ICmpPred::Eq, iv, c99);
            b.branch(need_grow, b_grow, b_use);

            b.switch_to_block(b_grow);
            b.call(grow_fn, &[s0], TypeId::VOID, None, None);
            b.jump(b_use);

            b.switch_to_block(b_use);
            let lp = b.load(s8, TypeId::PTR, 8);
            let v0 = b.load(lp, TypeId::I32, 4);
            let lp4 = b.ptr_offset(lp, c4);
            let v1 = b.load(lp4, TypeId::I32, 4);
            let v0_64 = b.cast(Opcode::ZExt, v0, TypeId::I64);
            let v1_64 = b.cast(Opcode::ZExt, v1, TypeId::I64);
            let s_add = b.add(v0_64, v1_64);
            let nacc = b.add(acc, s_add);
            let cap = b.load(s0, TypeId::I64, 8);
            let cap_nz = b.icmp(ICmpPred::Ne, cap, c0);
            b.branch(cap_nz, b_free, b_latch);

            b.switch_to_block(b_free);
            let fptr = b.load(s8, TypeId::PTR, 8);
            let fbytes = b.binop(Opcode::Shl, InstFlags::NONE, cap, c3);
            b.call(dealloc_fn, &[fptr, fbytes, c4], TypeId::VOID, None, None);
            b.jump(b_latch);

            b.switch_to_block(b_latch);
            let niv = b.add(iv, c1);
            b.add_phi_incoming(ip, b_latch, niv);
            b.add_phi_incoming(ap, b_latch, nacc);
            let more = b.icmp(ICmpPred::Ult, niv, n);
            b.branch(more, b_hdr, b_exit);

            b.switch_to_block(b_exit);
            let (_, res) = b.phi(TypeId::I64, &[(b_pre, c0), (b_latch, nacc)]);
            b.ret(&[res]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let before = m.clone();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(HeapOptPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        // In-loop `__rust_dealloc` must be neutralized and a reuse check `Uge(old_cap, 1)` emitted.
        let f = m.defined_func(f_id).unwrap();
        let dealloc_calls: usize = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&iid| {
                f.insts[iid.index()].op == Opcode::Call
                    && f.aux_calls[f.insts[iid.index()].aux as usize].target
                        == wz_ir::CallTarget::Direct(dealloc_fn)
            })
            .count();
        assert_eq!(dealloc_calls, 1, "expected exactly 1 hoisted exit dealloc call");
        let has_reuse_uge = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .any(|iid| {
                let inst = f.insts[iid.index()];
                inst.op == Opcode::ICmp && ICmpPred::from_u16(inst.aux) == Some(ICmpPred::Uge)
            });
        assert!(has_reuse_uge, "expected `old_cap >= init_cap` reuse check");

        for n_val in [0i64, 1, 5, 16] {
            crate::fuzz::diff_check_module(
                &before,
                &m,
                f_id,
                &[InterpValue::i64(n_val)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }

    #[test]
    fn hoists_empty_vec_with_dedicated_nophi_exit_without_self_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let dealloc_fn = mb.declare_extern(
            "__rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::C,
            ),
        );
        let grow_fn = mb.declare_function(
            "_RNvMs_NtCs0_5alloc7raw_vecNtB4_6RawVec8grow_one",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut gb = mb.build_function(grow_fn);
            let b0 = gb.create_block();
            gb.switch_to_block(b0);
            gb.ret(&[]);
            gb.finish();
        }
        let f_id = mb.declare_function(
            "loop_empty_vec_dedicated_exit",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let n = b.param(0);
            let slot = b.create_slot(24, 8);
            let b_entry = b.create_block();
            let b_ph = b.create_block();
            let b_hdr = b.create_block();
            let b_grow = b.create_block();
            let b_free = b.create_block();
            let b_latch = b.create_block();
            let b_ded_exit = b.create_block();
            let b_done = b.create_block();

            b.switch_to_block(b_entry);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c4 = b.const_int(TypeId::I64, 4);
            let c8 = b.const_int(TypeId::I64, 8);
            let c16 = b.const_int(TypeId::I64, 16);
            let c99 = b.const_int(TypeId::I64, 99);
            let ok = b.icmp(ICmpPred::Ugt, n, c0);
            b.branch(ok, b_ph, b_done);

            b.switch_to_block(b_ph);
            b.jump(b_hdr);

            b.switch_to_block(b_hdr);
            let (ip, iv) = b.phi(TypeId::I64, &[(b_ph, c0)]);
            let s0 = b.addr_of_slot(slot);
            let s8 = b.ptr_offset(s0, c8);
            let s16 = b.ptr_offset(s0, c16);
            let dangling = b.cast(Opcode::IntToPtr, c8, TypeId::PTR);
            b.store(s0, c0, 8);
            b.store(s8, dangling, 8);
            b.store(s16, c0, 8);
            let need_grow = b.icmp(ICmpPred::Eq, iv, c99);
            b.branch(need_grow, b_grow, b_free);

            b.switch_to_block(b_grow);
            b.call(grow_fn, &[s0], TypeId::VOID, None, None);
            b.jump(b_free);

            b.switch_to_block(b_free);
            let cap = b.load(s0, TypeId::I64, 8);
            let nz = b.icmp(ICmpPred::Ne, cap, c0);
            let b_do_free = b.create_block();
            b.branch(nz, b_do_free, b_latch);

            b.switch_to_block(b_do_free);
            let fp = b.load(s8, TypeId::PTR, 8);
            let fb = b.binop(Opcode::Shl, InstFlags::NONE, cap, c4);
            b.call(dealloc_fn, &[fp, fb, c8], TypeId::VOID, None, None);
            b.jump(b_latch);

            b.switch_to_block(b_latch);
            let niv = b.add(iv, c1);
            b.add_phi_incoming(ip, b_latch, niv);
            let more = b.icmp(ICmpPred::Ult, niv, n);
            b.branch(more, b_hdr, b_ded_exit);

            b.switch_to_block(b_ded_exit);
            b.jump(b_done);

            b.switch_to_block(b_done);
            let (_, res) = b.phi(TypeId::I64, &[(b_entry, c0), (b_ded_exit, n)]);
            b.ret(&[res]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let before = m.clone();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(HeapOptPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        for n_val in [0i64, 1, 5] {
            crate::fuzz::diff_check_module(
                &before,
                &m,
                f_id,
                &[InterpValue::i64(n_val)],
                InterpConfig::default(),
            )
            .unwrap();
        }
    }

    #[test]
    fn hoists_fixed_alloc_vec_with_outside_inlined_dealloc_guard() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc_fn = mb.declare_extern(
            "__rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let dealloc_fn = mb.declare_extern(
            "__rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::C,
            ),
        );
        let oom_fn = mb.declare_extern(
            "__rust_alloc_error_handler",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::C),
        );
        let grow_fn = mb.declare_function(
            "_RNvMs_NtCs0_5alloc7raw_vecNtB4_6RawVec8grow_one",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut gb = mb.build_function(grow_fn);
            let b0 = gb.create_block();
            gb.switch_to_block(b0);
            gb.ret(&[]);
            gb.finish();
        }
        let f_id = mb.declare_function(
            "utf8_seq_like_inlined_outside_dealloc",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_id);
            let n = b.param(0);
            let slot = b.create_slot(24, 8);
            let [b_entry, b_hdr, b_oom, b_ok, b_grow, b_free, b_latch, b_early_chk, b_early_free, b_done] =
                std::array::from_fn(|_| b.create_block());

            b.switch_to_block(b_entry);
            let (c0, c1, c2, c4, c8, c16, c99) = (
                b.const_int(TypeId::I64, 0), b.const_int(TypeId::I64, 1),
                b.const_int(TypeId::I64, 2), b.const_int(TypeId::I64, 4),
                b.const_int(TypeId::I64, 8), b.const_int(TypeId::I64, 16),
                b.const_int(TypeId::I64, 99),
            );
            let null = b.const_zero(TypeId::PTR);
            let go = b.icmp(ICmpPred::Ugt, n, c0);
            b.branch(go, b_hdr, b_done);

            b.switch_to_block(b_hdr);
            let (ip, iv) = b.phi(TypeId::I64, &[(b_entry, c0)]);
            let (ap, acc) = b.phi(TypeId::I64, &[(b_entry, c0)]);
            let p = b.call(alloc_fn, &[c8, c4], TypeId::PTR, None, None).unwrap();
            let is_null = b.icmp(ICmpPred::Eq, p, null);
            b.branch(is_null, b_oom, b_ok);

            b.switch_to_block(b_oom);
            b.call(oom_fn, &[c8, c4], TypeId::VOID, None, None);
            b.unreachable();

            b.switch_to_block(b_ok);
            let s0 = b.addr_of_slot(slot);
            let s8 = b.ptr_offset(s0, c8);
            let s16 = b.ptr_offset(s0, c16);
            b.store(p, iv, 4);
            b.store(s0, c2, 8);
            b.store(s8, p, 8);
            b.store(s16, c1, 8);
            let do_grow = b.icmp(ICmpPred::Eq, iv, c99);
            b.branch(do_grow, b_grow, b_free);

            b.switch_to_block(b_grow);
            b.call(grow_fn, &[s0], TypeId::VOID, None, None);
            b.branch(do_grow, b_early_chk, b_free);

            b.switch_to_block(b_free);
            let vp = b.load(s8, TypeId::PTR, 8);
            let v = b.load(vp, TypeId::I64, 4);
            let nacc = b.add(acc, v);
            let cap = b.load(s0, TypeId::I64, 8);
            let nz = b.icmp(ICmpPred::Ne, cap, c0);
            let b_do_free = b.create_block();
            b.branch(nz, b_do_free, b_latch);

            b.switch_to_block(b_do_free);
            let fp = b.load(s8, TypeId::PTR, 8);
            let fb = b.binop(Opcode::Shl, InstFlags::NONE, cap, c2);
            b.call(dealloc_fn, &[fp, fb, c4], TypeId::VOID, None, None);
            b.jump(b_latch);

            b.switch_to_block(b_latch);
            let niv = b.add(iv, c1);
            b.add_phi_incoming(ip, b_latch, niv);
            b.add_phi_incoming(ap, b_latch, nacc);
            let more = b.icmp(ICmpPred::Ult, niv, n);
            b.branch(more, b_hdr, b_done);

            // Outside-loop inlined dealloc guard (like `Err` path in `c_unicode_class`).
            b.switch_to_block(b_early_chk);
            let ocap = b.load(s0, TypeId::I64, 8);
            let onz = b.icmp(ICmpPred::Ne, ocap, c0);
            b.branch(onz, b_early_free, b_done);

            b.switch_to_block(b_early_free);
            let ofp = b.load(s8, TypeId::PTR, 8);
            let ofb = b.binop(Opcode::Shl, InstFlags::NONE, ocap, c2);
            b.call(dealloc_fn, &[ofp, ofb, c4], TypeId::VOID, None, None);
            b.jump(b_done);

            b.switch_to_block(b_done);
            let (_, res) = b.phi(
                TypeId::I64,
                &[(b_entry, c0), (b_latch, nacc), (b_early_chk, acc), (b_early_free, acc)],
            );
            b.ret(&[res]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(HeapOptPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(f_id).unwrap();
        let has_reuse_uge = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .any(|iid| {
                let inst = f.insts[iid.index()];
                inst.op == Opcode::ICmp && ICmpPred::from_u16(inst.aux) == Some(ICmpPred::Uge)
            });
        assert!(
            has_reuse_uge,
            "Pattern B fixed-alloc loop with outside-loop inlined dealloc guard must hoist"
        );
    }
}
