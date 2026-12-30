//! Heap-to-stack promotion for small non-escaping Rust heap allocations (`___rust_alloc` /
//! `___rust_alloc_zeroed`), supporting both constant small sizes (`<= 256B`) and
//! runtime-guarded dynamic sizes (`sz <= 256 ? &stack_slot : ___rust_alloc[_zeroed](sz, al)`).

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, FuncId, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode,
    SlotId, StackSlot, TypeId, ValueFlags, ValueId,
};

use super::{
    HeapOptSummary, append_branch, append_const_int, append_existing_inst, append_icmp,
    append_jump, append_slot_addr, call_arg_slice, check_buffer_only_drop_glue,
    check_callee_does_not_capture_param, collect_live_insts, const_dangling_ptr_align,
    insert_const_int_before, insert_slot_addr_before, inst_uses_any,
    is_const_null_ptr, neutralize_void_call_or_invoke,
};
use crate::analysis::{AllocatorKind, CfgInfo, DomTree, classify_callee_allocator};
use crate::passes::cfg_simplify::prune_dead_blocks_and_eh_pads;
use crate::passes::util::{
    const_int_of, remove_phi_incoming, rename_phi_pred, replace_all_uses_with, unlink_inst_clean,
};

#[path = "heap_opt_composite.rs"]
mod composite;

const MAX_STACK_PROMOTE_BYTES: u32 = 256;
const MAX_CONST_STACK_PROMOTE_BYTES: u32 = 1024;
const MAX_STACK_PROMOTE_ALIGN: u32 = 16;
const MAX_TOTAL_PROMOTED_STACK_BYTES_PER_FUNC: u32 = 2048;

/// Returns `true` if `callee_id` is a well-known external libc/runtime function that
/// never captures its pointer argument `param_idx`.
/// Recognizes Rust stdlib `alloc::raw_vec::{RawVec, RawVecInner}` cold growth/reserve
/// helpers and `VecDeque::grow` when declared as `extern` across CGU/LTO partitions.
/// Their `&mut self` (`param 0`) is strictly non-capturing and marked `#[cold]`.
pub(super) fn is_known_cold_raw_vec_grow_extern(module: &Module, callee_id: FuncId) -> bool {
    let Some(ext) = module.extern_func(callee_id) else {
        return false;
    };
    let n = ext.name.as_str();
    if n.contains("5alloc7raw_vec")
        && (n.contains("6RawVec") || n.contains("11RawVecInner"))
        && (n.contains("8grow_one")
            || n.contains("14grow_amortized")
            || n.contains("10grow_exact")
            || n.contains("11finish_grow")
            || n.contains("16reserve_for_push")
            || n.contains("13reserve_exact")
            || n.contains("7reserve"))
    {
        return true;
    }
    n.contains("9vec_deque") && n.contains("8VecDeque") && n.contains("4grow")
}

pub(super) fn is_known_nocapture_extern(module: &Module, callee_id: FuncId, param_idx: usize) -> bool {
    if param_idx == 0 && is_known_cold_raw_vec_grow_extern(module, callee_id) {
        return true;
    }
    let Some(ext) = module.extern_func(callee_id) else {
        return false;
    };
    if crate::analysis::alias_scope::with_scoped_extern_effects(|opt| {
        opt.and_then(|map| map.get(&ext.name))
            .is_some_and(|sum| sum.nocapture_params.get(param_idx).copied().unwrap_or(false))
    }) {
        return true;
    }
    let name = ext.name.as_str().strip_prefix('_').unwrap_or(ext.name.as_str());
    match name {
        "memcmp" | "bcmp" | "memcpy" | "memmove" => param_idx <= 1,
        "memset" | "strlen" | "strnlen" | "memchr" | "memrchr" => param_idx == 0,
        _ => false,
    }
}

fn cfg_can_reach(func: &Function, cfg: &CfgInfo, start: BlockId, target: BlockId) -> bool {
    let n = func.blocks.len();
    let mut visited = vec![false; n];
    let mut q = VecDeque::new();
    for &s in cfg.succs(start) {
        if s == target {
            return true;
        }
        if s.index() < n && !visited[s.index()] {
            visited[s.index()] = true;
            q.push_back(s);
        }
    }
    while let Some(bb) = q.pop_front() {
        for &s in cfg.succs(bb) {
            if s == target {
                return true;
            }
            if s.index() < n && !visited[s.index()] {
                visited[s.index()] = true;
                q.push_back(s);
            }
        }
    }
    false
}

/// Promotes small non-escaping `___rust_alloc` / `___rust_alloc_zeroed` allocations to
/// local `StackSlot`s (directly for constant `1..=256B`, or runtime-guarded `sz <= 256`
/// for dynamic sizes with `p != &stack_slot` dealloc guards).
pub(super) fn promote_small_nonescaping_heap_allocs(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    cfg_info: &CfgInfo,
    dom: &DomTree,
) -> bool {
    // Do not inflate stack frames of huge or recursive-looking functions unnecessarily.
    let existing_stack_bytes: u32 = func
        .slots
        .iter()
        .fold(0u32, |acc, s| acc.saturating_add(s.size));
    if existing_stack_bytes >= 8192 {
        return false;
    }

    let mut promoted_bytes = 0u32;
    let mut any_changed = false;

    // Allow up to 8 promotions per invocation (bounded by MAX_TOTAL_PROMOTED_STACK_BYTES_PER_FUNC).
    for _ in 0..8 {
        if promoted_bytes >= MAX_TOTAL_PROMOTED_STACK_BYTES_PER_FUNC {
            break;
        }
        let cfg_local;
        let dom_local;
        let (cur_cfg, cur_dom) = if any_changed {
            if prune_dead_blocks_and_eh_pads(func).is_none() {
                func.recompute_cfg();
            }
            cfg_local = CfgInfo::compute(func);
            dom_local = DomTree::compute(func, &cfg_local);
            (&cfg_local, &dom_local)
        } else {
            (cfg_info, dom)
        };

        let Some(plan) = find_promotable_alloc(
            func,
            module,
            summary,
            cur_cfg,
            cur_dom,
            MAX_TOTAL_PROMOTED_STACK_BYTES_PER_FUNC - promoted_bytes,
        ) else {
            break;
        };
        promoted_bytes = promoted_bytes.saturating_add(plan.slot_size);
        apply_stack_promotion(func, plan);
        any_changed = true;
    }

    any_changed
}

struct StackPromotePlan {
    alloc_bb: BlockId,
    alloc_iid: InstId,
    is_zeroed: bool,
    const_size: Option<u32>,
    slot_size: u32,
    slot_align: u32,
    dealloc_iids: Vec<InstId>,
    /// Buffer-only `drop_glue(backed_slot)` calls where `(backed_slot, ptr_off)` holds the
    /// promoted buffer pointer (neutralized when unconditional, or guarded by
    /// `*(backed_slot + ptr_off) != &promoted_slot`).
    drop_glue_sites: Vec<(InstId, SlotId, u64, Option<u64>)>,
    /// When `true` (and `const_size.is_some()`), every `dealloc_iid` and `drop_glue_site`
    /// strictly frees only this allocation (or dangling/null) and can be neutralized without
    /// a runtime pointer check.
    unconditional_dealloc_remove: bool,
}

/// Resolves `v` through `Bitcast` / constant `PtrOffset` to `(slot, const_byte_offset)`.
fn resolve_local_slot_offset(func: &Function, mut v: ValueId) -> Option<(SlotId, u64)> {
    let mut off = 0u64;
    for _ in 0..8 {
        let meta = func.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(meta.def as usize)?;
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::AddrOfSlot if !ops.is_empty() => {
                let s = SlotId::new(ops[0]);
                let sl = func.slots.get(s.index())?;
                if sl.scalable || off.checked_add(8)? > u64::from(sl.size) {
                    return None;
                }
                return Some((s, off));
            }
            Opcode::Bitcast if !ops.is_empty() => {
                v = ValueId::new(ops[0]);
            }
            Opcode::PtrOffset if ops.len() >= 2 => {
                let (delta, _) = const_int_of(func, ValueId::new(ops[1]))?;
                let d = u64::try_from(delta).ok()?;
                off = off.checked_add(d)?;
                v = ValueId::new(ops[0]);
            }
            _ => return None,
        }
    }
    None
}

/// Collects every constant-offset pointer derived from `AddrOfSlot(slot)`.
/// Returns `None` if any `PtrOffset` has a dynamic offset or if `Phi`/`Select` mixes pointers.
fn collect_slot_const_ptrs(
    func: &Function,
    live_insts: &[InstId],
    slot: SlotId,
) -> Option<FxHashMap<ValueId, u64>> {
    let mut map: FxHashMap<ValueId, u64> = FxHashMap::default();
    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::AddrOfSlot
            && inst.result.is_valid()
            && func.inst_raw_operands(&inst).first().copied() == Some(slot.raw())
        {
            map.insert(inst.result, 0);
        }
    }
    if map.is_empty() {
        return None;
    }
    let mut progress = true;
    while progress {
        progress = false;
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if inst.result.is_invalid() || map.contains_key(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Bitcast if !ops.is_empty() => {
                    if let Some(&o) = map.get(&ValueId::new(ops[0])) {
                        map.insert(inst.result, o);
                        progress = true;
                    }
                }
                Opcode::PtrOffset if ops.len() >= 2 => {
                    if let Some(&base_o) = map.get(&ValueId::new(ops[0])) {
                        let (delta, _) = const_int_of(func, ValueId::new(ops[1]))?;
                        let new_o = u64::try_from(delta).ok()?.checked_add(base_o)?;
                        map.insert(inst.result, new_o);
                        progress = true;
                    }
                }
                Opcode::Phi => {
                    if func.phi_incomings(&inst).iter().any(|&(_, iv)| map.contains_key(&iv)) {
                        return None;
                    }
                }
                Opcode::Select
                    if ops.len() >= 3
                        && (map.contains_key(&ValueId::new(ops[1]))
                            || map.contains_key(&ValueId::new(ops[2]))) =>
                {
                    return None;
                }
                _ => {}
            }
        }
    }
    Some(map)
}

/// Returns `true` if `iid` appears strictly after `anchor` within the same basic block.
fn inst_strictly_after_in_block(func: &Function, anchor: InstId, iid: InstId) -> bool {
    let mut cur = func.inst_links[anchor.index()].next;
    while cur.is_valid() {
        if cur == iid {
            return true;
        }
        cur = func.inst_links[cur.index()].next;
    }
    false
}

/// Returns `true` if `callee_id` treats pointer parameter `param_idx` as deeply read-only and
/// non-capturing (never writes through it, never stores/returns it or any pointer loaded from
/// it, and never frees/reallocates any pointer loaded from it).
fn callee_slot_arg_readonly_nocapture(
    module: &Module,
    callee_id: FuncId,
    param_idx: usize,
    depth: u8,
) -> bool {
    if is_known_nocapture_extern(module, callee_id, param_idx) {
        if let Some(ext) = module.extern_func(callee_id) {
            let name = ext.name.as_str().strip_prefix('_').unwrap_or(ext.name.as_str());
            return matches!(name, "memcmp" | "bcmp" | "strlen" | "strnlen" | "memchr" | "memrchr");
        }
        return false;
    }
    if depth > 1 {
        return false;
    }
    let Some(callee) = module.defined_func(callee_id) else {
        return false;
    };
    if callee.params.len() <= param_idx || callee.insts.len() > 256 {
        return false;
    }
    let param_val = callee.params[param_idx];
    let mut live: Vec<InstId> = Vec::new();
    for bi in 0..callee.blocks.len() {
        live.extend(callee.block_insts(BlockId::from_usize(bi)));
    }
    let mut tracked: FxHashSet<ValueId> = FxHashSet::default();
    let mut int_nulls: FxHashSet<ValueId> = FxHashSet::default();
    tracked.insert(param_val);
    let mut progress = true;
    while progress {
        progress = false;
        for &iid in &live {
            let inst = callee.insts[iid.index()];
            if inst.result.is_invalid() {
                continue;
            }
            let ops = callee.inst_raw_operands(&inst);
            match inst.op {
                Opcode::PtrOffset | Opcode::Bitcast if !ops.is_empty() => {
                    if tracked.contains(&ValueId::new(ops[0])) && tracked.insert(inst.result) {
                        progress = true;
                    }
                }
                Opcode::Load if !ops.is_empty() => {
                    if tracked.contains(&ValueId::new(ops[0]))
                        && callee.value_type(inst.result) == Some(TypeId::PTR)
                        && tracked.insert(inst.result)
                    {
                        progress = true;
                    }
                }
                Opcode::PtrToInt if !ops.is_empty() => {
                    if tracked.contains(&ValueId::new(ops[0])) && int_nulls.insert(inst.result) {
                        progress = true;
                    }
                }
                Opcode::Phi => {
                    if callee.phi_incomings(&inst).iter().any(|&(_, iv)| tracked.contains(&iv))
                        && tracked.insert(inst.result)
                    {
                        progress = true;
                    }
                }
                Opcode::Select if ops.len() >= 3 => {
                    if (tracked.contains(&ValueId::new(ops[1]))
                        || tracked.contains(&ValueId::new(ops[2])))
                        && tracked.insert(inst.result)
                    {
                        progress = true;
                    }
                }
                _ => {}
            }
        }
    }

    for &iid in &live {
        let inst = callee.insts[iid.index()];
        let ops = callee.inst_raw_operands(&inst);
        if inst_uses_any(callee, &inst, |u| int_nulls.contains(&u)) {
            let safe_null_cmp = inst.op == Opcode::ICmp
                && ops.len() >= 2
                && matches!(ICmpPred::from_u16(inst.aux), Some(ICmpPred::Eq | ICmpPred::Ne))
                && (const_int_of(callee, ValueId::new(ops[0])).is_some_and(|(c, _)| c == 0)
                    || const_int_of(callee, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 0));
            if !safe_null_cmp {
                return false;
            }
        }
        if !inst_uses_any(callee, &inst, |u| tracked.contains(&u)) {
            continue;
        }
        match inst.op {
            Opcode::Load
            | Opcode::PtrOffset
            | Opcode::Bitcast
            | Opcode::PtrToInt
            | Opcode::ICmp
            | Opcode::Phi
            | Opcode::Select
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd => {}
            Opcode::Call | Opcode::Invoke => {
                let Some(cd) = callee.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(sub_cid) = cd.target else {
                    return false;
                };
                if sub_cid == callee_id {
                    return false;
                }
                let cargs = call_arg_slice(callee, &inst);
                for (k, &raw) in cargs.iter().enumerate() {
                    if tracked.contains(&ValueId::new(raw))
                        && !callee_slot_arg_readonly_nocapture(module, sub_cid, k, depth + 1)
                    {
                        return false;
                    }
                }
            }
            _ => return false,
        }
    }
    true
}

fn find_promotable_alloc(
    func: &Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    remaining_budget: u32,
) -> Option<StackPromotePlan> {
    let live_insts = collect_live_insts(func);

    for &alloc_iid in &live_insts {
        let alloc_bb = func.inst_links[alloc_iid.index()].block;
        if !alloc_bb.is_valid() {
            continue;
        }
        let alloc_inst = func.insts[alloc_iid.index()];
        if !matches!(alloc_inst.op, Opcode::Call | Opcode::Invoke) || alloc_inst.result.is_invalid()
        {
            continue;
        }
        if alloc_inst.op == Opcode::Invoke {
            let ops = func.inst_raw_operands(&alloc_inst);
            if ops.len() < 2 || BlockId::new(ops[0]) == BlockId::new(ops[1]) {
                continue;
            }
            let normal_bb = BlockId::new(ops[0]);
            if cfg_info.preds(normal_bb) != [alloc_bb] {
                continue;
            }
        }
        let Some(cd) = func.aux_calls.get(alloc_inst.aux as usize) else {
            continue;
        };
        let CallTarget::Direct(callee_id) = cd.target else {
            continue;
        };
        let is_zeroed = match classify_callee_allocator(module, callee_id) {
            Some(AllocatorKind::Alloc) => false,
            Some(AllocatorKind::AllocZeroed) => true,
            _ => continue,
        };
        let args = call_arg_slice(func, &alloc_inst);
        if args.len() != 2 {
            continue;
        }
        let sz_val = ValueId::new(args[0]);
        let al_val = ValueId::new(args[1]);
        if func.value_type(sz_val) != Some(TypeId::I64)
            || func.value_type(al_val) != Some(TypeId::I64)
        {
            continue;
        }
        let Some((al_raw, _)) = const_int_of(func, al_val) else {
            continue;
        };
        let Ok(slot_align) = u32::try_from(al_raw) else {
            continue;
        };
        if slot_align == 0 || !slot_align.is_power_of_two() || slot_align > MAX_STACK_PROMOTE_ALIGN
        {
            continue;
        }

        let const_size = const_int_of(func, sz_val).and_then(|(s, _)| u32::try_from(s).ok());
        let slot_size = match const_size {
            Some(0) => continue,
            Some(n) if n <= MAX_CONST_STACK_PROMOTE_BYTES => n,
            Some(_) => continue,
            None => MAX_STACK_PROMOTE_BYTES,
        };
        if slot_size > remaining_budget {
            continue;
        }

        // If `alloc_bb` is in a loop, we must guarantee no pointer or slot derived from
        // `alloc_iid` stays live across loop iterations.
        let alloc_in_loop = cfg_can_reach(func, cfg_info, alloc_bb, alloc_bb);
        let dom_root = if alloc_inst.op == Opcode::Invoke {
            BlockId::new(func.inst_raw_operands(&alloc_inst)[0])
        } else {
            alloc_bb
        };

        // 1. Forward-track all SSA pointer values derived from `alloc_inst.result`, including
        //    pointers stored into and reloaded from up to 2 local non-scalable `StackSlot`
        //    fields (e.g. `Vec`/`String`/`Box` handles whose `drop_glue` or read-only callees
        //    prevented earlier SROA promotion).
        let mut tracked_ptrs: FxHashSet<ValueId> = FxHashSet::default();
        let mut tracked_int_null_checks: FxHashSet<ValueId> = FxHashSet::default();
        let mut backed_slots: Vec<(SlotId, u64)> = Vec::new();
        let mut slot_ptr_maps: FxHashMap<SlotId, FxHashMap<ValueId, u64>> = FxHashMap::default();
        tracked_ptrs.insert(alloc_inst.result);

        let mut progress = true;
        let mut ok = true;
        while progress && ok {
            progress = false;
            for &iid in &live_insts {
                let inst = func.insts[iid.index()];
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::PtrOffset | Opcode::Bitcast if !ops.is_empty() => {
                        if inst.result.is_valid()
                            && tracked_ptrs.contains(&ValueId::new(ops[0]))
                            && tracked_ptrs.insert(inst.result)
                        {
                            progress = true;
                        }
                    }
                    Opcode::PtrToInt if !ops.is_empty() => {
                        if inst.result.is_valid()
                            && tracked_ptrs.contains(&ValueId::new(ops[0]))
                            && tracked_int_null_checks.insert(inst.result)
                        {
                            progress = true;
                        }
                    }
                    Opcode::IntToPtr if !ops.is_empty() => {
                        if inst.result.is_valid()
                            && tracked_int_null_checks.contains(&ValueId::new(ops[0]))
                            && tracked_ptrs.insert(inst.result)
                        {
                            progress = true;
                        }
                    }
                    Opcode::Phi if inst.result.is_valid() => {
                        let incs = func.phi_incomings(&inst);
                        if incs.iter().any(|&(_, v)| tracked_ptrs.contains(&v)) {
                            // Reject loop-header Phis when `alloc_bb` is in a loop (cross-iteration live!).
                            let pbb = func.inst_links[iid.index()].block;
                            if alloc_in_loop && !dom.dominates(dom_root, pbb) {
                                ok = false;
                                break;
                            }
                            if tracked_ptrs.insert(inst.result) {
                                progress = true;
                            }
                        } else if incs.iter().any(|&(_, v)| tracked_int_null_checks.contains(&v)) {
                            // Track `PtrToInt(alloc)` merged with dangling/null ints via `Phi(i64) -> IntToPtr`.
                            let pbb = func.inst_links[iid.index()].block;
                            if alloc_in_loop && !dom.dominates(dom_root, pbb) {
                                ok = false;
                                break;
                            }
                            let all_safe_int = incs.iter().all(|&(_, iv)| {
                                tracked_int_null_checks.contains(&iv)
                                    || is_const_dangling_or_zero_int(func, iv)
                            });
                            if !all_safe_int {
                                ok = false;
                                break;
                            }
                            if tracked_int_null_checks.insert(inst.result) {
                                progress = true;
                            }
                        }
                    }
                    Opcode::Select if ops.len() >= 3 && inst.result.is_valid() => {
                        let (t, f) = (ValueId::new(ops[1]), ValueId::new(ops[2]));
                        if ((tracked_ptrs.contains(&t) || tracked_ptrs.contains(&f))
                            && tracked_ptrs.insert(inst.result))
                            || ((tracked_int_null_checks.contains(&t)
                                || tracked_int_null_checks.contains(&f))
                                && (tracked_int_null_checks.contains(&t)
                                    || is_const_dangling_or_zero_int(func, t))
                                && (tracked_int_null_checks.contains(&f)
                                    || is_const_dangling_or_zero_int(func, f))
                                && tracked_int_null_checks.insert(inst.result))
                        {
                            progress = true;
                        }
                    }
                    Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 => {
                        let dst = ValueId::new(ops[0]);
                        let val = ValueId::new(ops[1]);
                        if tracked_ptrs.contains(&val)
                            && let Some((sl, off)) = resolve_local_slot_offset(func, dst)
                            && !backed_slots.contains(&(sl, off))
                        {
                            // At most one tracked pointer field per slot and 4 backed slots total.
                            if backed_slots.len() < 4
                                && !backed_slots.iter().any(|&(s, _)| s == sl)
                                && let Some(smap) = collect_slot_const_ptrs(func, &live_insts, sl)
                            {
                                backed_slots.push((sl, off));
                                slot_ptr_maps.insert(sl, smap);
                                progress = true;
                            }
                        }
                    }
                    Opcode::Load
                        if !inst.flags.contains(InstFlags::VOLATILE)
                            && !ops.is_empty()
                            && inst.result.is_valid()
                            && func.value_type(inst.result) == Some(TypeId::PTR) =>
                    {
                        let src = ValueId::new(ops[0]);
                        for &(sl, off) in &backed_slots {
                            if slot_ptr_maps
                                .get(&sl)
                                .and_then(|m| m.get(&src))
                                .copied()
                                == Some(off)
                                && tracked_ptrs.insert(inst.result)
                            {
                                progress = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if !ok {
            continue;
        }

        // 2. Verify EVERY use of `tracked_ptrs`, `tracked_int_null_checks`, and `backed_slots`
        //    is strictly non-escaping, and collect matching `___rust_dealloc` / `drop_glue` sites.
        let mut dealloc_iids: Vec<InstId> = Vec::new();
        let mut drop_glue_sites: Vec<(InstId, SlotId, u64, Option<u64>)> = Vec::new();
        let mut has_live_read_or_call = false;
        let mut escapes = false;

        for &iid in &live_insts {
            if iid == alloc_iid {
                continue;
            }
            let bb = func.inst_links[iid.index()].block;
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);

            let uses_int = inst_uses_any(func, &inst, |u| tracked_int_null_checks.contains(&u));
            if uses_int {
                if alloc_in_loop
                    && (!dom.dominates(dom_root, bb)
                        || (bb == alloc_bb && !inst_strictly_after_in_block(func, alloc_iid, iid)))
                {
                    escapes = true;
                    break;
                }
                let safe_null_cmp = inst.op == Opcode::ICmp
                    && ops.len() >= 2
                    && matches!(
                        ICmpPred::from_u16(inst.aux),
                        Some(ICmpPred::Eq | ICmpPred::Ne)
                    )
                    && (const_int_of(func, ValueId::new(ops[0])).is_some_and(|(c, _)| c == 0)
                        || const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 0));
                let safe_int_ptr_bridge = matches!(inst.op, Opcode::IntToPtr | Opcode::Phi | Opcode::Select)
                    && inst.result.is_valid()
                    && (tracked_ptrs.contains(&inst.result)
                        || tracked_int_null_checks.contains(&inst.result));
                if !safe_null_cmp && !safe_int_ptr_bridge {
                    escapes = true;
                    break;
                }
            }

            let uses_ptr = inst_uses_any(func, &inst, |u| tracked_ptrs.contains(&u));
            if uses_ptr {
                // When `alloc_bb` is in a loop, every use of a tracked pointer must be dominated
                // by `alloc_iid` so no cross-iteration lifetime overlap is possible.
                if alloc_in_loop
                    && (!dom.dominates(dom_root, bb)
                        || (bb == alloc_bb && !inst_strictly_after_in_block(func, alloc_iid, iid)))
                {
                    escapes = true;
                    break;
                }

                match inst.op {
                    Opcode::Load | Opcode::Memcpy | Opcode::Memmove => {
                        has_live_read_or_call = true;
                    }
                    Opcode::PtrOffset
                    | Opcode::Bitcast
                    | Opcode::PtrToInt
                    | Opcode::ICmp
                    | Opcode::Memset
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd => {}
                    Opcode::Phi => {
                        if !func.phi_incomings(&inst).into_iter().all(|(_, v)| {
                            tracked_ptrs.contains(&v)
                                || ptr_only_from_alloc_or_dangling(
                                    func,
                                    v,
                                    alloc_inst.result,
                                    &backed_slots,
                                    &slot_ptr_maps,
                                    0,
                                )
                        }) {
                            escapes = true;
                            break;
                        }
                    }
                    Opcode::Select if ops.len() >= 3 => {
                        let t = ValueId::new(ops[1]);
                        let f = ValueId::new(ops[2]);
                        let ok_arm = |v: ValueId| {
                            tracked_ptrs.contains(&v)
                                || ptr_only_from_alloc_or_dangling(
                                    func,
                                    v,
                                    alloc_inst.result,
                                    &backed_slots,
                                    &slot_ptr_maps,
                                    0,
                                )
                        };
                        if !ok_arm(t) || !ok_arm(f) {
                            escapes = true;
                            break;
                        }
                    }
                    Opcode::Store if ops.len() >= 2 => {
                        let dst = ValueId::new(ops[0]);
                        let val = ValueId::new(ops[1]);
                        if tracked_ptrs.contains(&val) {
                            let stored_to_backed = backed_slots.iter().any(|&(sl, off)| {
                                slot_ptr_maps
                                    .get(&sl)
                                    .and_then(|m| m.get(&dst))
                                    .copied()
                                    == Some(off)
                            });
                            if !stored_to_backed {
                                escapes = true;
                                break;
                            }
                        }
                    }
                    Opcode::Call | Opcode::Invoke => {
                        let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                            escapes = true;
                            break;
                        };
                        let CallTarget::Direct(cid) = cd.target else {
                            escapes = true;
                            break;
                        };
                        let cargs = call_arg_slice(func, &inst);
                        if classify_callee_allocator(module, cid) == Some(AllocatorKind::Dealloc)
                            && cargs.len() == 3
                            && tracked_ptrs.contains(&ValueId::new(cargs[0]))
                        {
                            if inst.op == Opcode::Invoke {
                                let iops = func.inst_raw_operands(&inst);
                                if iops.len() < 2 || BlockId::new(iops[0]) == BlockId::new(iops[1]) {
                                    escapes = true;
                                    break;
                                }
                            }
                            let dp = ValueId::new(cargs[0]);
                            if !ptr_only_from_alloc_or_dangling(
                                func,
                                dp,
                                alloc_inst.result,
                                &backed_slots,
                                &slot_ptr_maps,
                                0,
                            ) {
                                escapes = true;
                                break;
                            }
                            dealloc_iids.push(iid);
                            continue;
                        }
                        if matches!(
                            classify_callee_allocator(module, cid),
                            Some(AllocatorKind::Realloc)
                        ) {
                            escapes = true;
                            break;
                        }
                        let mut all_nocap = true;
                        for (k, &raw) in cargs.iter().enumerate() {
                            if tracked_ptrs.contains(&ValueId::new(raw))
                                && !is_known_nocapture_extern(module, cid, k)
                                && !check_callee_does_not_capture_param(module, summary, cid, k)
                            {
                                all_nocap = false;
                                break;
                            }
                        }
                        if !all_nocap {
                            escapes = true;
                            break;
                        }
                        has_live_read_or_call = true;
                    }
                    _ => {
                        escapes = true;
                        break;
                    }
                }
            }

            // Validate every use of every backed slot across the function.
            for &(sl, off) in &backed_slots {
                let smap = &slot_ptr_maps[&sl];
                if !inst_uses_any(func, &inst, |u| smap.contains_key(&u)) {
                    continue;
                }
                if matches!(inst.op, Opcode::PtrOffset | Opcode::Bitcast)
                    && inst.result.is_valid()
                    && smap.contains_key(&inst.result)
                {
                    continue;
                }
                if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
                    continue;
                }
                if alloc_in_loop
                    && (!dom.dominates(dom_root, bb)
                        || (bb == alloc_bb && !inst_strictly_after_in_block(func, alloc_iid, iid)))
                {
                    escapes = true;
                    break;
                }
                match inst.op {
                    Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() => {
                        let Some(&lo) = smap.get(&ValueId::new(ops[0])) else {
                            escapes = true;
                            break;
                        };
                        let sz = func
                            .value_type(inst.result)
                            .and_then(|t| t.byte_size(8))
                            .map(u64::from)
                            .unwrap_or(0);
                        let overlaps = sz == 0 || (lo < off + 8 && lo + sz > off);
                        if overlaps && !(lo == off && func.value_type(inst.result) == Some(TypeId::PTR)) {
                            escapes = true;
                            break;
                        }
                    }
                    Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 => {
                        let dst = ValueId::new(ops[0]);
                        let val = ValueId::new(ops[1]);
                        if smap.contains_key(&val) {
                            escapes = true;
                            break;
                        }
                        let Some(&so) = smap.get(&dst) else {
                            escapes = true;
                            break;
                        };
                        let sz = func
                            .value_type(val)
                            .and_then(|t| t.byte_size(8))
                            .map(u64::from)
                            .unwrap_or(0);
                        let overlaps = sz == 0 || (so < off + 8 && so + sz > off);
                        if overlaps
                            && !(so == off
                                && func.value_type(val) == Some(TypeId::PTR)
                                && (tracked_ptrs.contains(&val)
                                    || ptr_only_from_alloc_or_dangling(
                                        func,
                                        val,
                                        alloc_inst.result,
                                        &backed_slots,
                                        &slot_ptr_maps,
                                        0,
                                    )))
                        {
                            escapes = true;
                            break;
                        }
                    }
                    Opcode::Call | Opcode::Invoke => {
                        let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                            escapes = true;
                            break;
                        };
                        let CallTarget::Direct(cid) = cd.target else {
                            escapes = true;
                            break;
                        };
                        let cargs = call_arg_slice(func, &inst);
                        if cargs.len() == 1
                            && let Some(&call_off) = smap.get(&ValueId::new(cargs[0]))
                        {
                            let buf_only = call_off == 0 && check_buffer_only_drop_glue(module, summary, cid);
                            let comp_cap = if buf_only {
                                None
                            } else {
                                composite::find_composite_drop_cap_offset(
                                    module, cid, call_off, off, u64::from(func.slots[sl.index()].size),
                                )
                            };
                            if buf_only || comp_cap.is_some() {
                                if inst.op == Opcode::Invoke {
                                    let iops = func.inst_raw_operands(&inst);
                                    if iops.len() < 2 || BlockId::new(iops[0]) == BlockId::new(iops[1]) {
                                        escapes = true;
                                        break;
                                    }
                                }
                                if !drop_glue_sites.iter().any(|&(d, _, _, _)| d == iid) {
                                    drop_glue_sites.push((iid, sl, off, comp_cap));
                                }
                                continue;
                            }
                        }
                        let mut all_safe = true;
                        for (k, &raw) in cargs.iter().enumerate() {
                            if smap.contains_key(&ValueId::new(raw))
                                && !callee_slot_arg_readonly_nocapture(module, cid, k, 0)
                            {
                                all_safe = false;
                                break;
                            }
                        }
                        if !all_safe {
                            escapes = true;
                            break;
                        }
                        has_live_read_or_call = true;
                    }
                    _ => {
                        escapes = true;
                        break;
                    }
                }
            }
            if escapes {
                break;
            }
        }

        if !escapes && alloc_in_loop && !backed_slots.is_empty() {
            for &(sl, off) in &backed_slots {
                let smap = &slot_ptr_maps[&sl];
                let stores: Vec<_> = live_insts
                    .iter()
                    .copied()
                    .filter(|&iid| {
                        let i = func.insts[iid.index()];
                        let o = func.inst_raw_operands(&i);
                        i.op == Opcode::Store
                            && o.len() >= 2
                            && smap.get(&ValueId::new(o[0])) == Some(&off)
                    })
                    .collect();
                let [st] = stores.as_slice() else {
                    escapes = true;
                    break;
                };
                let sb = func.inst_links[st.index()].block;
                if live_insts.iter().any(|&iid| {
                    let (i, bb) = (func.insts[iid.index()], func.inst_links[iid.index()].block);
                    iid != *st
                        && matches!(i.op, Opcode::Load | Opcode::Call | Opcode::Invoke)
                        && inst_uses_any(func, &i, |u| smap.contains_key(&u))
                        && (!dom.dominates(sb, bb)
                            || (bb == sb && !inst_strictly_after_in_block(func, *st, iid)))
                }) {
                    escapes = true;
                    break;
                }
            }
        }

        if escapes
            || (dealloc_iids.is_empty() && drop_glue_sites.is_empty())
            || (!backed_slots.is_empty() && !has_live_read_or_call)
        {
            continue;
        }

        return Some(StackPromotePlan {
            alloc_bb,
            alloc_iid,
            is_zeroed,
            const_size,
            slot_size,
            slot_align,
            dealloc_iids,
            drop_glue_sites,
            unconditional_dealloc_remove: const_size.is_some(),
        });
    }

    None
}

/// Returns `true` if `v` can only evaluate to `alloc_res`, a constant dangling/null pointer,
/// a reload from a validated backed slot field, or `Phi`/`Select` combinations thereof.
fn ptr_only_from_alloc_or_dangling(
    func: &Function,
    v: ValueId,
    alloc_res: ValueId,
    backed_slots: &[(SlotId, u64)],
    slot_ptr_maps: &FxHashMap<SlotId, FxHashMap<ValueId, u64>>,
    depth: u8,
) -> bool {
    if v == alloc_res || const_dangling_ptr_align(func, v).is_some() {
        return true;
    }
    if depth >= 6 {
        return false;
    }
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(def) = func.insts.get(meta.def as usize) else {
        return false;
    };
    let ops = func.inst_raw_operands(def);
    match def.op {
        Opcode::Bitcast if !ops.is_empty() => ptr_only_from_alloc_or_dangling(
            func,
            ValueId::new(ops[0]),
            alloc_res,
            backed_slots,
            slot_ptr_maps,
            depth + 1,
        ),
        Opcode::IntToPtr if !ops.is_empty() => int_only_from_alloc_or_dangling(
            func,
            ValueId::new(ops[0]),
            alloc_res,
            backed_slots,
            slot_ptr_maps,
            depth + 1,
        ),
        Opcode::Load if !ops.is_empty() && func.value_type(v) == Some(TypeId::PTR) => {
            let src = ValueId::new(ops[0]);
            backed_slots.iter().any(|&(sl, off)| {
                slot_ptr_maps.get(&sl).and_then(|m| m.get(&src)).copied() == Some(off)
            })
        }
        Opcode::ConstZero => true,
        Opcode::Select if ops.len() >= 3 => {
            ptr_only_from_alloc_or_dangling(
                func,
                ValueId::new(ops[1]),
                alloc_res,
                backed_slots,
                slot_ptr_maps,
                depth + 1,
            ) && ptr_only_from_alloc_or_dangling(
                func,
                ValueId::new(ops[2]),
                alloc_res,
                backed_slots,
                slot_ptr_maps,
                depth + 1,
            )
        }
        Opcode::Phi => {
            let incs = func.phi_incomings(def);
            !incs.is_empty()
                && incs.into_iter().all(|(_, iv)| {
                    iv == v
                        || ptr_only_from_alloc_or_dangling(
                            func,
                            iv,
                            alloc_res,
                            backed_slots,
                            slot_ptr_maps,
                            depth + 1,
                        )
                })
        }
        _ => false,
    }
}

fn is_const_dangling_or_zero_int(func: &Function, v: ValueId) -> bool {
    const_int_of(func, v).is_some_and(|(c, _)| c == 0 || (c <= 64 && c.is_power_of_two()))
}

fn int_only_from_alloc_or_dangling(
    func: &Function,
    v: ValueId,
    alloc_res: ValueId,
    backed_slots: &[(SlotId, u64)],
    slot_ptr_maps: &FxHashMap<SlotId, FxHashMap<ValueId, u64>>,
    depth: u8,
) -> bool {
    if is_const_dangling_or_zero_int(func, v) {
        return true;
    }
    if depth >= 6 {
        return false;
    }
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(def) = func.insts.get(meta.def as usize) else {
        return false;
    };
    let ops = func.inst_raw_operands(def);
    match def.op {
        Opcode::PtrToInt if !ops.is_empty() => ptr_only_from_alloc_or_dangling(
            func,
            ValueId::new(ops[0]),
            alloc_res,
            backed_slots,
            slot_ptr_maps,
            depth + 1,
        ),
        Opcode::ConstZero => true,
        Opcode::Select if ops.len() >= 3 => {
            int_only_from_alloc_or_dangling(
                func,
                ValueId::new(ops[1]),
                alloc_res,
                backed_slots,
                slot_ptr_maps,
                depth + 1,
            ) && int_only_from_alloc_or_dangling(
                func,
                ValueId::new(ops[2]),
                alloc_res,
                backed_slots,
                slot_ptr_maps,
                depth + 1,
            )
        }
        Opcode::Phi => {
            let incs = func.phi_incomings(def);
            !incs.is_empty()
                && incs.into_iter().all(|(_, iv)| {
                    iv == v
                        || int_only_from_alloc_or_dangling(
                            func,
                            iv,
                            alloc_res,
                            backed_slots,
                            slot_ptr_maps,
                            depth + 1,
                        )
                })
        }
        _ => false,
    }
}

pub(super) fn fold_nonnull_slot_checks(func: &mut Function, slot_ptr: ValueId) {
    let live = collect_live_insts(func);
    let ptis: FxHashSet<_> = live
        .iter()
        .filter_map(|&iid| {
            let i = func.insts[iid.index()];
            (i.op == Opcode::PtrToInt
                && i.result.is_valid()
                && func.inst_raw_operands(&i).first().copied() == Some(slot_ptr.raw()))
            .then_some(i.result)
        })
        .collect();
    let mut folded = Vec::new();
    for &iid in &live {
        if !func.inst_links[iid.index()].block.is_valid() {
            continue;
        }
        let i = func.insts[iid.index()];
        if i.op != Opcode::ICmp || func.value_type(i.result) != Some(TypeId::I1) {
            continue;
        }
        let Some(pred @ (ICmpPred::Eq | ICmpPred::Ne)) = ICmpPred::from_u16(i.aux) else {
            continue;
        };
        let ops = func.inst_raw_operands(&i);
        if ops.len() < 2 {
            continue;
        }
        let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        let is_null = (a == slot_ptr && is_const_null_ptr(func, b))
            || (b == slot_ptr && is_const_null_ptr(func, a))
            || (ptis.contains(&a) && const_int_of(func, b).is_some_and(|(c, _)| c == 0))
            || (ptis.contains(&b) && const_int_of(func, a).is_some_and(|(c, _)| c == 0));
        if is_null {
            let is_true = pred == ICmpPred::Ne;
            let c = insert_const_int_before(func, iid, TypeId::I1, u128::from(is_true));
            replace_all_uses_with(func, i.result, c);
            unlink_inst_clean(func, iid);
            folded.push((c, is_true));
        }
    }
    for (cond, is_true) in folded {
        for bi in 0..func.blocks.len() {
            let (bb, last) = (BlockId::from_usize(bi), func.blocks[bi].last_inst);
            if !last.is_valid() || func.insts[last.index()].op != Opcode::Branch {
                continue;
            }
            let ops = func.inst_raw_operands(&func.insts[last.index()]);
            if ops.len() < 3 || ops[0] != cond.raw() {
                continue;
            }
            let (live_bb, dead_bb) = if is_true {
                (BlockId::new(ops[1]), BlockId::new(ops[2]))
            } else {
                (BlockId::new(ops[2]), BlockId::new(ops[1]))
            };
            let (os, ol) = func.push_operands(&[live_bb.raw()]);
            func.insts[last.index()] = Inst {
                op: Opcode::Jump,
                flags: InstFlags::NONE,
                aux: 0,
                ops_start: os,
                ops_len: ol,
                result: ValueId::INVALID,
            };
            func.branch_weights.retain(|e| e.0 != bb);
            if dead_bb != live_bb {
                remove_phi_incoming(func, dead_bb, bb);
            }
        }
    }
}

fn apply_stack_promotion(func: &mut Function, plan: StackPromotePlan) {
    let slot = func.create_slot(StackSlot::new(plan.slot_size, plan.slot_align));

    if let Some(const_sz) = plan.const_size {
        // Mode A: Unconditional constant-size stack promotion.
        let alloc_inst = func.insts[plan.alloc_iid.index()];
        let orig_res = alloc_inst.result;
        let slot_ptr = insert_slot_addr_before(func, plan.alloc_iid, slot);
        func.values[slot_ptr.index()].flags =
            func.values[slot_ptr.index()].flags.union(ValueFlags::NON_NULL);

        if plan.is_zeroed {
            let z8 = insert_const_int_before(func, plan.alloc_iid, TypeId::I8, 0);
            let sz_v = insert_const_int_before(func, plan.alloc_iid, TypeId::I64, u128::from(const_sz));
            let (ms_start, ms_len) =
                func.push_operands(&[slot_ptr.raw(), z8.raw(), sz_v.raw(), plan.slot_align]);
            func.insert_inst_before(
                plan.alloc_iid,
                Inst {
                    op: Opcode::Memset,
                    flags: InstFlags::NONE,
                    aux: 0,
                    ops_start: ms_start,
                    ops_len: ms_len,
                    result: ValueId::INVALID,
                },
            );
        }

        replace_all_uses_with(func, orig_res, slot_ptr);
        if alloc_inst.op == Opcode::Invoke {
            let ops = func.inst_raw_operands(&alloc_inst).to_vec();
            let normal_bb = BlockId::new(ops[0]);
            let unwind_bb = BlockId::new(ops[1]);
            remove_phi_incoming(func, unwind_bb, plan.alloc_bb);
            unlink_inst_clean(func, plan.alloc_iid);
            append_jump(func, plan.alloc_bb, normal_bb);
        } else {
            unlink_inst_clean(func, plan.alloc_iid);
        }
        fold_nonnull_slot_checks(func, slot_ptr);

        for diid in plan.dealloc_iids {
            if !func.inst_links[diid.index()].block.is_valid() {
                continue;
            }
            if plan.unconditional_dealloc_remove {
                neutralize_void_call_or_invoke(func, diid);
            } else {
                guard_dealloc_against_slot(func, diid, slot);
            }
        }
        for (dg_iid, bslot, boff, comp_cap) in plan.drop_glue_sites {
            if !func.inst_links[dg_iid.index()].block.is_valid() {
                continue;
            }
            if let Some(cap_off) = comp_cap {
                if plan.unconditional_dealloc_remove {
                    composite::zero_cap_before_drop(func, dg_iid, bslot, cap_off);
                } else {
                    composite::guard_cap_zero_before_drop(func, dg_iid, bslot, boff, cap_off, slot);
                }
            } else if plan.unconditional_dealloc_remove {
                neutralize_void_call_or_invoke(func, dg_iid);
            } else {
                guard_drop_glue_against_slot(func, dg_iid, bslot, boff, slot);
            }
        }
        return;
    }

    // Mode B: Runtime-guarded dynamic-size stack promotion (`sz <= 256 ? &slot : alloc`).
    let alloc_inst = func.insts[plan.alloc_iid.index()];
    let orig_res = alloc_inst.result;
    let is_invoke = alloc_inst.op == Opcode::Invoke;
    let ops = func.inst_raw_operands(&alloc_inst).to_vec();
    let (byte_size, invoke_targets) = if is_invoke {
        (
            ValueId::new(ops[2]),
            Some((BlockId::new(ops[0]), BlockId::new(ops[1]))),
        )
    } else {
        (ValueId::new(ops[0]), None)
    };

    let stack_bb = func.create_block();
    let heap_bb = func.create_block();
    let merge_bb = func.create_block();

    if let Some((normal_bb, unwind_bb)) = invoke_targets {
        rename_phi_pred(func, normal_bb, plan.alloc_bb, merge_bb);
        rename_phi_pred(func, unwind_bb, plan.alloc_bb, heap_bb);
        func.unlink_inst(plan.alloc_iid);
        let mut new_ops = ops;
        new_ops[0] = merge_bb.raw();
        let (os, ol) = func.push_operands(&new_ops);
        func.insts[plan.alloc_iid.index()].ops_start = os;
        func.insts[plan.alloc_iid.index()].ops_len = ol;
        append_existing_inst(func, heap_bb, plan.alloc_iid);
        append_jump(func, merge_bb, normal_bb);
    } else {
        for entry in &mut func.branch_weights {
            if entry.0 == plan.alloc_bb {
                entry.0 = merge_bb;
            }
        }
        let mut after = Vec::new();
        let mut cur = func.inst_links[plan.alloc_iid.index()].next;
        while cur.is_valid() {
            after.push(cur);
            cur = func.inst_links[cur.index()].next;
        }
        for iid in after {
            func.unlink_inst(iid);
            append_existing_inst(func, merge_bb, iid);
        }
        let last = func.blocks[merge_bb.index()].last_inst;
        if last.is_valid() {
            let term = func.insts[last.index()];
            let mut seen: FxHashSet<BlockId> = FxHashSet::default();
            for succ in func.terminator_succs(&term) {
                if seen.insert(succ) {
                    rename_phi_pred(func, succ, plan.alloc_bb, merge_bb);
                }
            }
        }
        func.unlink_inst(plan.alloc_iid);
        append_existing_inst(func, heap_bb, plan.alloc_iid);
        append_jump(func, heap_bb, merge_bb);
    }

    let max_c = append_const_int(
        func,
        plan.alloc_bb,
        TypeId::I64,
        u128::from(plan.slot_size),
    );
    let is_small = append_icmp(func, plan.alloc_bb, ICmpPred::Ule, byte_size, max_c);
    append_branch(func, plan.alloc_bb, is_small, stack_bb, heap_bb);

    let sp = append_slot_addr(func, stack_bb, slot);
    func.values[sp.index()].flags = func.values[sp.index()].flags.union(ValueFlags::NON_NULL);
    if plan.is_zeroed {
        let z8 = append_const_int(func, stack_bb, TypeId::I8, 0);
        let (ms_start, ms_len) =
            func.push_operands(&[sp.raw(), z8.raw(), byte_size.raw(), plan.slot_align]);
        func.append_inst(
            stack_bb,
            Inst {
                op: Opcode::Memset,
                flags: InstFlags::NONE,
                aux: 0,
                ops_start: ms_start,
                ops_len: ms_len,
                result: ValueId::INVALID,
            },
        );
    }
    append_jump(func, stack_bb, merge_bb);

    let next_iid = func.insts.len() as u32;
    let merged_vid = func.alloc_value(next_iid, TypeId::PTR, ValueFlags::NONE);
    replace_all_uses_with(func, orig_res, merged_vid);
    let (p_start, p_len) =
        func.push_operands(&[stack_bb.raw(), sp.raw(), heap_bb.raw(), orig_res.raw()]);
    let phi = Inst {
        op: Opcode::Phi,
        flags: InstFlags::NONE,
        aux: 0,
        ops_start: p_start,
        ops_len: p_len,
        result: merged_vid,
    };
    let first = func.blocks[merge_bb.index()].first_inst;
    let pid = if first.is_valid() {
        func.insert_inst_before(first, phi)
    } else {
        func.append_inst(merge_bb, phi)
    };
    func.values[merged_vid.index()].def = pid.raw();

    for diid in plan.dealloc_iids {
        if func.inst_links[diid.index()].block.is_valid() {
            guard_dealloc_against_slot(func, diid, slot);
        }
    }
    for (dg_iid, bslot, boff, comp_cap) in plan.drop_glue_sites {
        if func.inst_links[dg_iid.index()].block.is_valid() {
            if let Some(cap_off) = comp_cap {
                composite::guard_cap_zero_before_drop(func, dg_iid, bslot, boff, cap_off, slot);
            } else {
                guard_drop_glue_against_slot(func, dg_iid, bslot, boff, slot);
            }
        }
    }
}

/// Guards a buffer-only `drop_glue(&backed_slot)` with `if *(backed_slot + off) != &slot { drop_glue(...) }`.
fn guard_drop_glue_against_slot(
    func: &mut Function,
    dg_iid: InstId,
    backed_slot: SlotId,
    ptr_off: u64,
    promoted_slot: SlotId,
) {
    let dg_bb = func.inst_links[dg_iid.index()].block;
    let d_inst = func.insts[dg_iid.index()];
    let is_invoke = d_inst.op == Opcode::Invoke;
    let ops = func.inst_raw_operands(&d_inst).to_vec();
    let invoke_targets = is_invoke.then(|| (BlockId::new(ops[0]), BlockId::new(ops[1])));

    let free_bb = func.create_block();
    let after_bb = func.create_block();

    if let Some((normal_bb, unwind_bb)) = invoke_targets {
        rename_phi_pred(func, normal_bb, dg_bb, after_bb);
        rename_phi_pred(func, unwind_bb, dg_bb, free_bb);
        func.unlink_inst(dg_iid);
        let mut new_ops = ops;
        new_ops[0] = after_bb.raw();
        let (os, ol) = func.push_operands(&new_ops);
        func.insts[dg_iid.index()].ops_start = os;
        func.insts[dg_iid.index()].ops_len = ol;
        append_existing_inst(func, free_bb, dg_iid);
        append_jump(func, after_bb, normal_bb);
    } else {
        for entry in &mut func.branch_weights {
            if entry.0 == dg_bb {
                entry.0 = after_bb;
            }
        }
        let mut after = Vec::new();
        let mut cur = func.inst_links[dg_iid.index()].next;
        while cur.is_valid() {
            after.push(cur);
            cur = func.inst_links[cur.index()].next;
        }
        for iid in after {
            func.unlink_inst(iid);
            append_existing_inst(func, after_bb, iid);
        }
        let last = func.blocks[after_bb.index()].last_inst;
        if last.is_valid() {
            let term = func.insts[last.index()];
            let mut seen: FxHashSet<BlockId> = FxHashSet::default();
            for succ in func.terminator_succs(&term) {
                if seen.insert(succ) {
                    rename_phi_pred(func, succ, dg_bb, after_bb);
                }
            }
        }
        func.unlink_inst(dg_iid);
        append_existing_inst(func, free_bb, dg_iid);
        append_jump(func, free_bb, after_bb);
    }

    let base_p = append_slot_addr(func, dg_bb, backed_slot);
    let field_p = if ptr_off == 0 {
        base_p
    } else {
        let off_c = append_const_int(func, dg_bb, TypeId::I64, u128::from(ptr_off));
        let pid = func.insts.len() as u32;
        let pv = func.alloc_value(pid, TypeId::PTR, ValueFlags::NONE);
        let (os, ol) = func.push_operands(&[base_p.raw(), off_c.raw()]);
        let aiid = func.append_inst(
            dg_bb,
            Inst {
                op: Opcode::PtrOffset,
                flags: InstFlags::NONE,
                aux: 0,
                ops_start: os,
                ops_len: ol,
                result: pv,
            },
        );
        func.values[pv.index()].def = aiid.raw();
        pv
    };
    let lid = func.insts.len() as u32;
    let d_ptr = func.alloc_value(lid, TypeId::PTR, ValueFlags::NONE);
    let (los, lol) = func.push_operands(&[field_p.raw(), 8]);
    let liid = func.append_inst(
        dg_bb,
        Inst {
            op: Opcode::Load,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: los,
            ops_len: lol,
            result: d_ptr,
        },
    );
    func.values[d_ptr.index()].def = liid.raw();
    let sp = append_slot_addr(func, dg_bb, promoted_slot);
    let is_stack = append_icmp(func, dg_bb, ICmpPred::Eq, d_ptr, sp);
    append_branch(func, dg_bb, is_stack, after_bb, free_bb);
}

/// Guards `___rust_dealloc(d_ptr, d_sz, d_al)` with `if d_ptr != &slot { dealloc(...) }`.
fn guard_dealloc_against_slot(func: &mut Function, dealloc_iid: InstId, slot: SlotId) {
    let dealloc_bb = func.inst_links[dealloc_iid.index()].block;
    let d_inst = func.insts[dealloc_iid.index()];
    let is_invoke = d_inst.op == Opcode::Invoke;
    let ops = func.inst_raw_operands(&d_inst).to_vec();
    let (d_ptr, invoke_targets) = if is_invoke {
        (
            ValueId::new(ops[2]),
            Some((BlockId::new(ops[0]), BlockId::new(ops[1]))),
        )
    } else {
        (ValueId::new(ops[0]), None)
    };

    let free_bb = func.create_block();
    let after_bb = func.create_block();

    if let Some((normal_bb, unwind_bb)) = invoke_targets {
        rename_phi_pred(func, normal_bb, dealloc_bb, after_bb);
        rename_phi_pred(func, unwind_bb, dealloc_bb, free_bb);
        func.unlink_inst(dealloc_iid);
        let mut new_ops = ops;
        new_ops[0] = after_bb.raw();
        let (os, ol) = func.push_operands(&new_ops);
        func.insts[dealloc_iid.index()].ops_start = os;
        func.insts[dealloc_iid.index()].ops_len = ol;
        append_existing_inst(func, free_bb, dealloc_iid);
        append_jump(func, after_bb, normal_bb);
    } else {
        for entry in &mut func.branch_weights {
            if entry.0 == dealloc_bb {
                entry.0 = after_bb;
            }
        }
        let mut after = Vec::new();
        let mut cur = func.inst_links[dealloc_iid.index()].next;
        while cur.is_valid() {
            after.push(cur);
            cur = func.inst_links[cur.index()].next;
        }
        for iid in after {
            func.unlink_inst(iid);
            append_existing_inst(func, after_bb, iid);
        }
        let last = func.blocks[after_bb.index()].last_inst;
        if last.is_valid() {
            let term = func.insts[last.index()];
            let mut seen: FxHashSet<BlockId> = FxHashSet::default();
            for succ in func.terminator_succs(&term) {
                if seen.insert(succ) {
                    rename_phi_pred(func, succ, dealloc_bb, after_bb);
                }
            }
        }
        func.unlink_inst(dealloc_iid);
        append_existing_inst(func, free_bb, dealloc_iid);
        append_jump(func, free_bb, after_bb);
    }

    let sp = append_slot_addr(func, dealloc_bb, slot);
    let is_stack = append_icmp(func, dealloc_bb, ICmpPred::Eq, d_ptr, sp);
    append_branch(func, dealloc_bb, is_stack, after_bb, free_bb);
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ModuleBuilder, Opcode, Signature, TypeId, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::{CfgSimplifyPass, DseAdcePass, HeapOptPass, InstCombinePass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn promotes_small_const_and_dynamic_nonescaping_alloc_zeroed_to_stack() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc_z = mb.declare_extern(
            "___rust_alloc_zeroed",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let dealloc = mb.declare_extern(
            "___rust_dealloc",
            Signature::new(vec![TypeId::PTR, TypeId::I64, TypeId::I64], vec![], CallingConv::C),
        );

        // 1. Constant 64-byte non-escaping AllocZeroed -> eliminated completely.
        let f_const = mb.declare_function(
            "small_const_buf",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_const);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let v = b.param(0);
            let sz = b.const_int(TypeId::I64, 64);
            let al = b.const_int(TypeId::I64, 8);
            let p = b.call(alloc_z, &[sz, al], TypeId::PTR, None, None).unwrap();
            b.store(p, v, 8);
            let r = b.load(p, TypeId::I64, 8);
            b.call(dealloc, &[p, sz, al], TypeId::VOID, None, None);
            b.ret(&[r]);
            b.finish();
        }

        // 2. Dynamic-size non-escaping AllocZeroed -> guarded `sz <= 256 ? &slot : alloc_z`.
        let f_dyn = mb.declare_function(
            "small_dyn_buf",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f_dyn);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let sz = b.param(0);
            let v = b.param(1);
            let al = b.const_int(TypeId::I64, 8);
            let p = b.call(alloc_z, &[sz, al], TypeId::PTR, None, None).unwrap();
            b.store(p, v, 8);
            let r = b.load(p, TypeId::I64, 8);
            b.call(dealloc, &[p, sz, al], TypeId::VOID, None, None);
            b.ret(&[r]);
            b.finish();
        }

        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(HeapOptPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let fc = m.defined_func(f_const).unwrap();
        let const_calls: usize = (0..fc.blocks.len())
            .map(|bi| {
                fc.block_insts(wz_ir::BlockId::from_usize(bi))
                    .filter(|&i| matches!(fc.insts[i.index()].op, Opcode::Call | Opcode::Invoke))
                    .count()
            })
            .sum();
        assert_eq!(const_calls, 0, "constant 64B alloc+dealloc must disappear completely");

        let fd = m.defined_func(f_dyn).unwrap();
        assert!(
            fd.slots.iter().any(|s| s.size == 256 && s.align == 8),
            "dynamic small alloc must create 256B fast-path stack slot"
        );
    }

    #[test]
    fn promotes_small_alloc_passed_to_non_cold_nocapture_callee_with_summary() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc = mb.declare_extern(
            "___rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let dealloc = mb.declare_extern(
            "___rust_dealloc",
            Signature::new(vec![TypeId::PTR, TypeId::I64, TypeId::I64], vec![], CallingConv::C),
        );
        // Normal (non-cold) helper that reads from `ptr` without capturing it.
        let helper = mb.declare_function(
            "read_helper",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(helper);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p = b.param(0);
            let v = b.load(p, TypeId::I64, 8);
            b.ret(&[v]);
            b.finish();
        }
        // Caller has NO cold blocks and NO pre-existing slots (reproduces the summary bug).
        let caller = mb.declare_function(
            "use_small_heap_buf",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(caller);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let v = b.param(0);
            let sz = b.const_int(TypeId::I64, 64);
            let al = b.const_int(TypeId::I64, 8);
            let p = b.call(alloc, &[sz, al], TypeId::PTR, None, None).unwrap();
            b.store(p, v, 8);
            let r = b.call(helper, &[p], TypeId::I64, None, None).unwrap();
            b.call(dealloc, &[p, sz, al], TypeId::VOID, None, None);
            b.ret(&[r]);
            b.finish();
        }

        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let summary = super::super::HeapOptSummary::compute(&m);
        assert!(
            summary.nocapture_params.contains(&(helper, 0)),
            "HeapOptSummary must record non-cold nocapture helper params for alloc+dealloc callers"
        );
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(HeapOptPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let fc = m.defined_func(caller).unwrap();
        let alloc_dealloc_calls: usize = (0..fc.blocks.len())
            .map(|bi| {
                fc.block_insts(wz_ir::BlockId::from_usize(bi))
                    .filter(|&i| {
                        let inst = fc.insts[i.index()];
                        matches!(inst.op, Opcode::Call | Opcode::Invoke)
                            && fc.aux_calls.get(inst.aux as usize).is_some_and(|cd| {
                                matches!(cd.target, wz_ir::CallTarget::Direct(cid) if cid == alloc || cid == dealloc)
                            })
                    })
                    .count()
            })
            .sum();
        assert_eq!(alloc_dealloc_calls, 0, "64B alloc+dealloc passed to non-cold nocapture helper must stack-promote");
    }

    #[test]
    fn promotes_small_alloc_through_ptrtoint_dangling_phi_inttoptr() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc = mb.declare_extern(
            "___rust_alloc",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let dealloc = mb.declare_extern(
            "___rust_dealloc",
            Signature::new(vec![TypeId::PTR, TypeId::I64, TypeId::I64], vec![], CallingConv::C),
        );
        let f = mb.declare_function(
            "copy_bytes_ptrtoint_phi",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(f);
            let n = b.param(0);
            let v = b.param(1);
            let b0 = b.create_block();
            let b_zero = b.create_block();
            let b_alloc = b.create_block();
            let b_merge = b.create_block();
            let b_free = b.create_block();
            let b_done = b.create_block();

            b.switch_to_block(b0);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let is_zero = b.icmp(wz_ir::ICmpPred::Eq, n, c0);
            b.branch(is_zero, b_zero, b_alloc);

            b.switch_to_block(b_zero);
            b.jump(b_merge);

            b.switch_to_block(b_alloc);
            let p = b.call(alloc, &[n, c1], TypeId::PTR, None, None).unwrap();
            let pi = b.cast(Opcode::PtrToInt, p, TypeId::I64);
            b.jump(b_merge);

            b.switch_to_block(b_merge);
            let (_, mi) = b.phi(TypeId::I64, &[(b_zero, c1), (b_alloc, pi)]);
            let mp = b.cast(Opcode::IntToPtr, mi, TypeId::PTR);
            let nz = b.icmp(wz_ir::ICmpPred::Ne, n, c0);
            b.branch(nz, b_free, b_done);

            b.switch_to_block(b_free);
            b.store(mp, v, 1);
            let r = b.load(mp, TypeId::I64, 1);
            b.call(dealloc, &[mp, n, c1], TypeId::VOID, None, None);
            b.jump(b_done);

            b.switch_to_block(b_done);
            let (_, res) = b.phi(TypeId::I64, &[(b_merge, c0), (b_free, r)]);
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

        let fd = m.defined_func(f).unwrap();
        assert!(
            fd.slots.iter().any(|s| s.size == 256 && s.align == 1),
            "dynamic small alloc through ptrtoint->phi->inttoptr must stack-promote"
        );
    }

    #[test]
    fn promotes_128b_alloc_zeroed_with_oom_guard_and_rejects_escape() {
        use std::cell::RefCell;
        use rustc_hash::FxHashMap;
        use wz_ir::{
            ExternAction, ICmpPred, InterpConfig, InterpError, InterpStatus, InterpValue as Val,
            Interpreter, Pointer, ShadowMemory,
        };
        thread_local! {
            static ST: RefCell<(FxHashMap<Pointer, usize>, usize, usize)> = RefCell::default();
        }
        fn alloc_cb(mem: &mut ShadowMemory, a: &[Val]) -> Result<ExternAction, InterpError> {
            let (sz, al) = (a[0].as_u64().unwrap() as usize, a[1].as_u64().unwrap() as u32);
            let p = mem.alloc_external(&vec![0u8; sz], al, true);
            ST.with_borrow_mut(|s| {
                s.0.insert(p, sz);
                s.1 += 1;
            });
            Ok(ExternAction::Return(vec![Val::Ptr(p)]))
        }
        fn free_cb(_: &mut ShadowMemory, a: &[Val]) -> Result<ExternAction, InterpError> {
            let Val::Ptr(p) = a[0] else { panic!("ptr") };
            ST.with_borrow_mut(|s| {
                assert_eq!(a[1], Val::i64(s.0.remove(&p).unwrap() as i64));
                s.2 += 1;
            });
            Ok(ExternAction::Return(vec![]))
        }
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc_z = mb.declare_extern(
            "___rust_alloc_zeroed",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );
        let dealloc = mb.declare_extern(
            "___rust_dealloc",
            Signature::new(vec![TypeId::PTR, TypeId::I64, TypeId::I64], vec![], CallingConv::C),
        );
        let oom = mb.declare_extern(
            "handle_alloc_error",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::C),
        );
        let pers = mb.declare_extern("personality", Signature::new(vec![], vec![], CallingConv::C));
        let build = |mb: &mut ModuleBuilder, name: &str, escape: bool| {
            let params = if escape { vec![TypeId::I64, TypeId::PTR] } else { vec![TypeId::I64] };
            let fid = mb.declare_function(name, params, vec![TypeId::I64], CallingConv::Rust);
            let mut b = mb.build_function(fid);
            b.func_mut().meta.personality = Some(pers);
            let [entry, oom_bb, unreach, ok_bb, pad] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let (v, sz, al) = (
                b.param(0),
                b.const_int(TypeId::I64, 128),
                b.const_int(TypeId::I64, 8),
            );
            let p = b.call(alloc_z, &[sz, al], TypeId::PTR, None, None).unwrap();
            let null_p = b.const_zero(TypeId::PTR);
            let is_null = b.icmp(ICmpPred::Eq, p, null_p);
            b.branch(is_null, oom_bb, ok_bb);
            b.set_branch_weight(entry, 1, 2000);
            b.switch_to_block(oom_bb);
            b.invoke(oom, &[al, sz], TypeId::VOID, unreach, pad, None, None);
            b.switch_to_block(unreach);
            b.unreachable();
            b.switch_to_block(ok_bb);
            if escape {
                let ep = b.param(1);
                b.store(ep, p, 8);
            }
            let (c8, c24, c120) = (
                b.const_int(TypeId::I64, 8),
                b.const_int(TypeId::I64, 24),
                b.const_int(TypeId::I64, 120),
            );
            b.store(p, v, 8);
            let p3 = b.ptr_offset(p, c24);
            let v24 = b.add(v, c24);
            b.store(p3, v24, 8);
            let l0 = b.load(p, TypeId::I64, 8);
            let p8 = b.ptr_offset(p, c8);
            let l8 = b.load(p8, TypeId::I64, 8);
            let s0 = b.add(l0, l8);
            let l24 = b.load(p3, TypeId::I64, 8);
            let p120 = b.ptr_offset(p, c120);
            let l120 = b.load(p120, TypeId::I64, 8);
            let s1 = b.add(l24, l120);
            let out = b.add(s0, s1);
            b.call(dealloc, &[p, sz, al], TypeId::VOID, None, None);
            b.ret(&[out]);
            b.switch_to_block(pad);
            let (_, exn) = b.landingpad(TypeId::PTR, pers, true, vec![]);
            b.resume(exn);
            b.finish();
            fid
        };
        let (f_ok, f_esc) = (
            build(&mut mb, "bitmap_128b_ok", false),
            build(&mut mb, "bitmap_128b_esc", true),
        );
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let run_ok = |m: &wz_ir::Module| {
            ST.set((FxHashMap::default(), 0, 0));
            let mut vm = Interpreter::new(m, InterpConfig::default());
            vm.register_extern("___rust_alloc_zeroed", alloc_cb);
            vm.register_extern("___rust_dealloc", free_cb);
            let r = vm.run(f_ok, &[Val::i64(42)]).unwrap();
            let InterpStatus::Returned(v) = r.status else { panic!("ret") };
            let (a, f) = ST.with_borrow(|s| {
                assert!(s.0.is_empty());
                (s.1, s.2)
            });
            (v[0].as_i64().unwrap(), r.memory_digest, a, f)
        };
        let (bv, bd, ba, bf) = run_ok(&m);
        assert_eq!((bv, ba, bf), (108, 1, 1));
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(HeapOptPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let fo = m.defined_func(f_ok).unwrap();
        let live: Vec<_> = (0..fo.blocks.len())
            .flat_map(|bi| fo.block_insts(wz_ir::BlockId::from_usize(bi)))
            .collect();
        assert!(!live.iter().any(|&i| matches!(fo.insts[i.index()].op, Opcode::Call | Opcode::Invoke)));
        assert!(live.iter().any(|&i| fo.insts[i.index()].op == Opcode::Memset));
        assert!(fo.slots.iter().any(|s| s.size == 128 && s.align == 8));
        assert_eq!(run_ok(&m), (bv, bd, 0, 0));
        let fe = m.defined_func(f_esc).unwrap();
        assert!(
            (0..fe.blocks.len())
                .flat_map(|bi| fe.block_insts(wz_ir::BlockId::from_usize(bi)))
                .filter(|&i| matches!(fe.insts[i.index()].op, Opcode::Call | Opcode::Invoke))
                .count()
                >= 2
        );
    }
}
