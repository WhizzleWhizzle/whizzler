//! Mixed-width cold-call stack-slot promotion for [`HeapOptPass`](super::heap_opt::HeapOptPass)
//! and [`ColdSlotPromotePass`](super::heap_opt::ColdSlotPromotePass).
//!
//! Generalizes qword-only cold-call slot promotion to structs and enums containing
//! non-overlapping scalar fields of arbitrary widths (`I8`, `I16`, `I32`, `I64`, `PTR`,
//! `F32`, `F64`), such as `serde_json`'s `SeqAccess { de: PTR@0, first: I8@8 }`,
//! `MapAccess { de: PTR@0, first: I8@8 }`, and `Result<bool, Error> { tag: I8@0,
//! val: I8@1, err: PTR@8 }` after `HotFastPathSplitPass` outlines cold error blocks
//! taking `&mut slot` pointers.

#[path = "cold_slot_promote_words.rs"]
pub(super) mod words;

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, Function, Inst, InstFlags, InstId, Linkage, Module, Opcode, SlotId,
    StackSlot, TypeId, ValueFlags, ValueId,
};
use wz_target::Arch;

use crate::analysis::{CfgInfo, DomTree};

use super::heap_opt::{
    HeapOptSummary, append_binop, append_const_int, append_jump, append_load, append_slot_addr,
    append_store, call_arg_slice, check_buffer_only_drop_glue, check_callee_does_not_capture_param,
    check_cold_or_no_inline, check_vecdeque_grow, collect_live_insts, find_landingpad_inst,
    insert_binop_before, insert_const_int_before, insert_const_zero_before, insert_load_before,
    insert_slot_addr_before, insert_store_before, inst_uses_any,
};
use super::util::{
    batch_replace_uses, const_int_of, for_each_inst_value_use, rename_phi_pred, unlink_inst_clean,
};

const MAX_MIXED_FIELDS: usize = 16;
const MAX_MIXED_SLOT_SIZE: u32 = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FieldSpec {
    off: u64,
    ty: TypeId,
    bytes: u32,
}

#[inline]
fn scalar_field_bytes(ty: TypeId, ptr_bytes: u32) -> Option<u32> {
    match ty {
        TypeId::I8 => Some(1),
        TypeId::I16 => Some(2),
        TypeId::I32 | TypeId::F32 => Some(4),
        TypeId::I64 | TypeId::F64 => Some(8),
        TypeId::PTR => Some(ptr_bytes),
        _ => None,
    }
}

#[inline]
fn effective_field_align(slot_align: u32, off: u64, field_bytes: u32) -> u32 {
    let mut a = slot_align.max(1).min(field_bytes.max(1));
    while a > 1 && !off.is_multiple_of(u64::from(a)) {
        a /= 2;
    }
    a.max(1)
}

#[inline]
fn is_int_scalar(ty: TypeId) -> bool {
    matches!(ty, TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64)
}

/// Returns `true` if `iid` is a `Call` immediately followed (ignoring `LifetimeEnd`) by
/// `Unreachable`/`Trap`, or an `Invoke` whose normal successor immediately ends in
/// `Unreachable`/`Trap` (e.g. diverging `core::slice::index::RangeError::report(&slot)`).
fn is_diverging_call(func: &Function, iid: InstId) -> bool {
    let inst = func.insts[iid.index()];
    let mut cur = match inst.op {
        Opcode::Call => func.inst_links[iid.index()].next,
        Opcode::Invoke => {
            let ops = func.inst_raw_operands(&inst);
            let Some(&norm_raw) = ops.first() else {
                return false;
            };
            func.blocks[BlockId::new(norm_raw).index()].first_inst
        }
        _ => return false,
    };
    while cur.is_valid() {
        match func.insts[cur.index()].op {
            Opcode::LifetimeEnd => cur = func.inst_links[cur.index()].next,
            Opcode::Unreachable | Opcode::Trap => return true,
            _ => return false,
        }
    }
    false
}

#[inline]
fn same_width_cast_op(src_ty: TypeId, dst_ty: TypeId, ptr_bytes: u32) -> Option<Opcode> {
    if scalar_field_bytes(src_ty, ptr_bytes) != scalar_field_bytes(dst_ty, ptr_bytes) {
        return None;
    }
    match (src_ty, dst_ty) {
        (TypeId::PTR, TypeId::I64) if ptr_bytes == 8 => Some(Opcode::PtrToInt),
        (TypeId::I64, TypeId::PTR) if ptr_bytes == 8 => Some(Opcode::IntToPtr),
        (TypeId::I64, TypeId::F64)
        | (TypeId::F64, TypeId::I64)
        | (TypeId::I32, TypeId::F32)
        | (TypeId::F32, TypeId::I32) => Some(Opcode::Bitcast),
        _ => None,
    }
}

fn insert_unop_before(
    func: &mut Function,
    anchor: InstId,
    op: Opcode,
    dst_ty: TypeId,
    val: ValueId,
) -> ValueId {
    let next_id = func.insts.len() as u32;
    let res = func.alloc_value(next_id, dst_ty, ValueFlags::NONE);
    let (os, ol) = func.push_operands(&[val.raw()]);
    let iid = func.insert_inst_before(
        anchor,
        Inst {
            op,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

/// Rewrites 8-byte-aligned `Memcpy(dst, slot + 8*start_k, 8*count_k)` copy-outs
/// from a cold-call-promoted qword slot into scalar loads from `shadow[k]` + stores to `dst`.
pub(super) fn rewrite_qword_copy_outs(
    func: &mut Function,
    shadow: &[SlotId],
    resolved_types: &[TypeId],
    copy_outs: &[(InstId, ValueId, usize, usize, u32)],
) {
    for &(iid, dst, start_k, count_k, word_align) in copy_outs {
        for idx in 0..count_k {
            let k = start_k + idx;
            let sa = insert_slot_addr_before(func, iid, shadow[k]);
            let val = insert_load_before(func, iid, sa, resolved_types[k], 8);
            let dst_k = if idx == 0 {
                dst
            } else {
                let off_c = insert_const_int_before(func, iid, TypeId::I64, (idx * 8) as u128);
                insert_binop_before(func, iid, Opcode::PtrOffset, TypeId::PTR, dst, off_c)
            };
            insert_store_before(func, iid, dst_k, val, word_align);
        }
        unlink_inst_clean(func, iid);
    }
}

/// Computes the lowest common dominator of all reachable use blocks of a promoted slot and
/// initializes each shadow slot right before the first non-Phi/non-LandingPad instruction of
/// that dominator — skipping any shadow slot that is already unconditionally written in the
/// dominator before any load, copy-out, or cold call.
///
/// This prevents polluting `bb0` (before early-exit checks and outside loop headers) with
/// dead zero stores and spurious loop-carried Phis when a promoted slot lives in a deeper
/// branch or loop body.
#[allow(clippy::too_many_arguments)]
pub(super) fn init_shadow_slots_at_dominator(
    func: &mut Function,
    shadow: &[SlotId],
    field_ty_align: &[(TypeId, u32)],
    direct_loads: &[(InstId, usize)],
    direct_stores: &[(InstId, usize)],
    zero_memsets: &[InstId],
    copy_ins: &[(InstId, ValueId, u32)],
    copy_outs: &[(InstId, ValueId, u32)],
    cold_calls: &[(InstId, bool)],
) -> bool {
    let cfg = CfgInfo::compute(func);
    let dom = DomTree::compute(func, &cfg);
    let entry = BlockId::new(0);

    let mut lca: Option<BlockId> = None;
    let mut record_inst = |iid: InstId| {
        let bb = func.inst_links[iid.index()].block;
        if !bb.is_valid() || (bb != entry && dom.idom(bb).is_none()) {
            return;
        }
        lca = Some(match lca {
            None => bb,
            Some(mut cur) => {
                while cur != entry && !dom.dominates(cur, bb) {
                    let Some(parent) = dom.idom(cur) else {
                        cur = entry;
                        break;
                    };
                    if parent == cur {
                        cur = entry;
                        break;
                    }
                    cur = parent;
                }
                cur
            }
        });
    };

    for &(iid, _) in direct_loads {
        record_inst(iid);
    }
    for &(iid, _) in direct_stores {
        record_inst(iid);
    }
    for &iid in zero_memsets {
        record_inst(iid);
    }
    for &(iid, _, _) in copy_ins {
        record_inst(iid);
    }
    for &(iid, _, _) in copy_outs {
        record_inst(iid);
    }
    for &(iid, _) in cold_calls {
        record_inst(iid);
    }

    let lca_bb = lca.unwrap_or(entry);
    let init_anchor = func
        .block_insts(lca_bb)
        .find(|&iid| !matches!(func.insts[iid.index()].op, Opcode::Phi | Opcode::LandingPad))
        .unwrap_or(InstId::INVALID);
    if !init_anchor.is_valid() {
        return false;
    }

    let num_fields = shadow.len();
    let mut touching_bbs: FxHashSet<BlockId> = FxHashSet::default();
    let mut mark_bb = |iid: InstId| {
        let bb = func.inst_links[iid.index()].block;
        if bb.is_valid() {
            touching_bbs.insert(bb);
        }
    };
    for &(iid, _) in direct_stores { mark_bb(iid); }
    for &iid in zero_memsets { mark_bb(iid); }
    for &(iid, _, _) in copy_ins { mark_bb(iid); }
    for &(iid, _) in direct_loads { mark_bb(iid); }
    for &(iid, _, _) in copy_outs { mark_bb(iid); }
    for &(iid, _) in cold_calls { mark_bb(iid); }

    let mut inst_pos: FxHashMap<InstId, (BlockId, usize)> = FxHashMap::default();
    for &bb in &touching_bbs {
        for (idx, iid) in func.block_insts(bb).enumerate() {
            inst_pos.insert(iid, (bb, idx));
        }
    }
    let mut bb_rw: FxHashMap<BlockId, (Vec<usize>, Vec<usize>)> = FxHashMap::default();
    fn entry_rw(
        bb_rw: &mut FxHashMap<BlockId, (Vec<usize>, Vec<usize>)>,
        bb: BlockId,
        num_fields: usize,
    ) -> &mut (Vec<usize>, Vec<usize>) {
        bb_rw
            .entry(bb)
            .or_insert_with(|| (vec![usize::MAX; num_fields], vec![usize::MAX; num_fields]))
    }
    for &(iid, k) in direct_stores {
        if let Some(&(bb, pos)) = inst_pos.get(&iid) {
            let (w, _) = entry_rw(&mut bb_rw, bb, num_fields);
            w[k] = w[k].min(pos);
        }
    }
    for &iid in zero_memsets {
        if let Some(&(bb, pos)) = inst_pos.get(&iid) {
            let (w, _) = entry_rw(&mut bb_rw, bb, num_fields);
            for wk in w { *wk = (*wk).min(pos); }
        }
    }
    for &(iid, _, _) in copy_ins {
        if let Some(&(bb, pos)) = inst_pos.get(&iid) {
            let (w, _) = entry_rw(&mut bb_rw, bb, num_fields);
            for wk in w { *wk = (*wk).min(pos); }
        }
    }
    for &(iid, k) in direct_loads {
        if let Some(&(bb, pos)) = inst_pos.get(&iid) {
            let (_, r) = entry_rw(&mut bb_rw, bb, num_fields);
            r[k] = r[k].min(pos);
        }
    }
    for &(iid, _, _) in copy_outs {
        if let Some(&(bb, pos)) = inst_pos.get(&iid) {
            let (_, r) = entry_rw(&mut bb_rw, bb, num_fields);
            for rk in r { *rk = (*rk).min(pos); }
        }
    }
    for &(iid, _) in cold_calls {
        if let Some(&(bb, pos)) = inst_pos.get(&iid) {
            let (_, r) = entry_rw(&mut bb_rw, bb, num_fields);
            for rk in r { *rk = (*rk).min(pos); }
        }
    }

    let n_blocks = func.blocks.len();
    let mut visited = vec![false; n_blocks];
    let mut queue: VecDeque<BlockId> = VecDeque::new();
    for (k, &(ty, align)) in field_ty_align.iter().enumerate() {
        let mut needs_init = false;
        let lca_kills = if let Some((w, r)) = bb_rw.get(&lca_bb) {
            if r[k] != usize::MAX && r[k] <= w[k] {
                needs_init = true;
                true
            } else {
                w[k] < usize::MAX
            }
        } else {
            false
        };
        if !needs_init && !lca_kills {
            visited.fill(false);
            queue.clear();
            for &succ in cfg.succs(lca_bb) {
                if succ.index() < n_blocks && !visited[succ.index()] {
                    visited[succ.index()] = true;
                    queue.push_back(succ);
                }
            }
            while let Some(bb) = queue.pop_front() {
                if let Some((w, r)) = bb_rw.get(&bb) {
                    if r[k] != usize::MAX && r[k] <= w[k] {
                        needs_init = true;
                        break;
                    }
                    if w[k] < usize::MAX {
                        continue;
                    }
                }
                for &succ in cfg.succs(bb) {
                    if succ.index() < n_blocks && !visited[succ.index()] {
                        visited[succ.index()] = true;
                        queue.push_back(succ);
                    }
                }
            }
        }
        if !needs_init {
            continue;
        }
        let sa = insert_slot_addr_before(func, init_anchor, shadow[k]);
        let z = insert_const_zero_before(func, init_anchor, ty);
        insert_store_before(func, init_anchor, sa, z, align);
    }
    true
}

/// Returns `true` if `slot` (`ptr_offsets`) has zero non-lifetime, non-address uses after
/// `call_iid` inside `call_bb` AND zero such uses in any block reachable from `call_bb`'s
/// CFG successors (both normal and unwind). When `true`, `call_iid` needs no post-call
/// reload even if the callee writes through the pointer (e.g. cold unwind `drop_glue`).
fn slot_dead_after_call(
    func: &Function,
    cfg: &CfgInfo,
    call_iid: InstId,
    ptr_offsets: &FxHashMap<ValueId, u64>,
) -> bool {
    let uses_slot_live = |iid: InstId| -> bool {
        let inst = func.insts[iid.index()];
        if matches!(
            inst.op,
            Opcode::AddrOfSlot
                | Opcode::PtrOffset
                | Opcode::Bitcast
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd
        ) {
            return false;
        }
        inst_uses_any(func, &inst, |u| ptr_offsets.contains_key(&u))
    };

    let call_bb = func.inst_links[call_iid.index()].block;
    let mut cur = func.inst_links[call_iid.index()].next;
    while cur.is_valid() {
        if uses_slot_live(cur) {
            return false;
        }
        cur = func.inst_links[cur.index()].next;
    }

    let n = func.blocks.len();
    let mut visited = vec![false; n];
    let mut q = VecDeque::new();
    for &succ in cfg.succs(call_bb) {
        if succ.index() < n && !visited[succ.index()] {
            visited[succ.index()] = true;
            q.push_back(succ);
        }
    }
    while let Some(bb) = q.pop_front() {
        for iid in func.block_insts(bb) {
            if uses_slot_live(iid) {
                return false;
            }
        }
        for &succ in cfg.succs(bb) {
            if succ.index() < n && !visited[succ.index()] {
                visited[succ.index()] = true;
                q.push_back(succ);
            }
        }
    }
    true
}

/// Attempts to promote stack slots (`2..=128` bytes) whose only escaping uses are
/// non-capturing cold/outlined/no-inline calls and whose direct accesses are
/// non-overlapping fixed-offset scalar `Load`/`Store` ops (including `I8`/`I16`/`I32`).
pub(crate) fn promote_mixed_cold_call_slots(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    defer_inlinable_vecdeque: bool,
) -> bool {
    let initial_slots = func.slots.len();
    if initial_slots == 0 || func.aux_calls.is_empty() {
        return false;
    }
    let ptr_bytes = module.target.pointer_bytes() as u32;

    let has_cold_bb = func.blocks.iter().any(|b| {
        b.cold
            || (b.last_inst.is_valid()
                && matches!(
                    func.insts[b.last_inst.index()].op,
                    Opcode::Unreachable | Opcode::Trap
                ))
    });
    let has_cold_or_drop_callee = has_cold_bb
        || func.aux_calls.iter().any(|cd| {
            matches!(
                cd.target,
                CallTarget::Direct(cid)
                    if check_buffer_only_drop_glue(module, summary, cid)
                        || check_cold_or_no_inline(module, summary, cid)
            )
        });
    if !has_cold_or_drop_callee {
        return words::promote_word_split_call_slots(func, module, summary, defer_inlinable_vecdeque);
    }

    let is_eligible_slot = |s_idx: usize| -> bool {
        func.slots
            .get(s_idx)
            .is_some_and(|sl| !sl.scalable && sl.size >= 2 && sl.size <= MAX_MIXED_SLOT_SIZE)
    };
    let mut has_live_eligible_addr = false;
    let mut non_cold_mem_ops = 0u32;
    'prescan: for bi in 0..func.blocks.len() {
        let is_cold_bb = func.blocks[bi].cold;
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = &func.insts[iid.index()];
            match inst.op {
                Opcode::AddrOfSlot
                    if !has_live_eligible_addr
                        && inst.result.is_valid()
                        && func
                            .inst_raw_operands(inst)
                            .first()
                            .is_some_and(|&raw| is_eligible_slot(SlotId::new(raw).index())) =>
                {
                    has_live_eligible_addr = true;
                }
                Opcode::Load | Opcode::Store if !is_cold_bb && non_cold_mem_ops < 2 => {
                    non_cold_mem_ops += 1;
                }
                _ => {}
            }
            if has_live_eligible_addr && non_cold_mem_ops >= 2 {
                break 'prescan;
            }
        }
    }
    if !has_live_eligible_addr || non_cold_mem_ops < 2 {
        return false;
    }

    let num_vals = func.values.len();
    let mut val_slot: Vec<u32> = vec![u32::MAX; num_vals];
    let mut val_zero: Vec<bool> = vec![false; num_vals];
    let mut ptr_prop_insts: Vec<InstId> = Vec::new();
    let mut any_addr = false;
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::AddrOfSlot
                    if inst.result.is_valid() && inst.result.index() < num_vals =>
                {
                    if let Some(&slot_raw) = func.inst_raw_operands(&inst).first() {
                        let s_idx = SlotId::new(slot_raw).index();
                        if s_idx < initial_slots && is_eligible_slot(s_idx) {
                            val_slot[inst.result.index()] = s_idx as u32;
                            val_zero[inst.result.index()] = true;
                            any_addr = true;
                        }
                    }
                }
                Opcode::PtrOffset | Opcode::Bitcast
                    if inst.result.is_valid() && inst.result.index() < num_vals =>
                {
                    ptr_prop_insts.push(iid);
                }
                _ => {}
            }
        }
    }
    if !any_addr {
        return false;
    }

    let mut progress = true;
    let mut rounds = 0u32;
    while progress && rounds < 8 {
        progress = false;
        rounds += 1;
        for &iid in &ptr_prop_insts {
            let inst = func.insts[iid.index()];
            let dst = inst.result.index();
            if val_slot[dst] != u32::MAX {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::PtrOffset if ops.len() >= 2 => {
                    let base = ValueId::new(ops[0]).index();
                    if base < num_vals && val_slot[base] != u32::MAX {
                        val_slot[dst] = val_slot[base];
                        val_zero[dst] = val_zero[base]
                            && const_int_of(func, ValueId::new(ops[1]))
                                .is_some_and(|(d, _)| d == 0);
                        progress = true;
                    }
                }
                Opcode::Bitcast if !ops.is_empty() => {
                    let src = ValueId::new(ops[0]).index();
                    if src < num_vals && val_slot[src] != u32::MAX {
                        val_slot[dst] = val_slot[src];
                        val_zero[dst] = val_zero[src];
                        progress = true;
                    }
                }
                _ => {}
            }
        }
    }

    // Single O(I) classification sweep disqualifying any slot that escapes to a hot/capturing
    // call, non-zero-offset call, escaping store, or unsupported instruction before entering
    // per-slot promotion.
    let mut disqualified = vec![false; initial_slots];
    let mut hot_accesses = vec![0u32; initial_slots];
    let mut cold_call_sites = vec![0u32; initial_slots];
    let mut all_cold_bb_or_callee = vec![true; initial_slots];
    let mut has_phi_or_select = vec![false; initial_slots];
    for bi in 0..func.blocks.len() {
        let is_cold_bb = func.blocks[bi].cold;
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Load if !ops.is_empty() => {
                    let p = ValueId::new(ops[0]).index();
                    if p < num_vals && val_slot[p] != u32::MAX {
                        let s_idx = val_slot[p] as usize;
                        if inst.flags.contains(InstFlags::VOLATILE) {
                            disqualified[s_idx] = true;
                        } else if !is_cold_bb {
                            hot_accesses[s_idx] = hot_accesses[s_idx].saturating_add(1);
                        }
                    }
                }
                Opcode::Store if ops.len() >= 2 => {
                    let val = ValueId::new(ops[1]).index();
                    if val < num_vals && val_slot[val] != u32::MAX {
                        disqualified[val_slot[val] as usize] = true;
                    }
                    let dst = ValueId::new(ops[0]).index();
                    if dst < num_vals && val_slot[dst] != u32::MAX {
                        let s_idx = val_slot[dst] as usize;
                        if inst.flags.contains(InstFlags::VOLATILE) {
                            disqualified[s_idx] = true;
                        } else if !is_cold_bb {
                            hot_accesses[s_idx] = hot_accesses[s_idx].saturating_add(1);
                        }
                    }
                }
                Opcode::Call | Opcode::Invoke => {
                    let args = call_arg_slice(func, &inst);
                    let direct_callee = func
                        .aux_calls
                        .get(inst.aux as usize)
                        .and_then(|cd| match cd.target {
                            CallTarget::Direct(cid) => Some(cid),
                            _ => None,
                        });
                    for &a in args {
                        let ai = ValueId::new(a).index();
                        if ai < num_vals && val_slot[ai] != u32::MAX {
                            let s_idx = val_slot[ai] as usize;
                            if disqualified[s_idx] {
                                continue;
                            }
                            if !val_zero[ai] {
                                disqualified[s_idx] = true;
                                continue;
                            }
                            let Some(cid) = direct_callee else {
                                disqualified[s_idx] = true;
                                continue;
                            };
                            let diverges = is_diverging_call(func, iid);
                            let is_cold_site = is_cold_bb
                                || diverges
                                || check_buffer_only_drop_glue(module, summary, cid)
                                || check_cold_or_no_inline(module, summary, cid);
                            if !is_cold_site {
                                disqualified[s_idx] = true;
                                continue;
                            }
                            cold_call_sites[s_idx] = cold_call_sites[s_idx].saturating_add(1);
                            let callee_is_cold = summary
                                .is_some_and(|s| s.cold_defined_funcs.contains(&cid))
                                || module.defined_func(cid).is_some_and(|c| c.meta.cold);
                            if !(is_cold_bb || callee_is_cold || diverges) {
                                all_cold_bb_or_callee[s_idx] = false;
                            }
                        }
                    }
                }
                Opcode::Phi | Opcode::Select => {
                    for_each_inst_value_use(func, &inst, |u| {
                        let ui = u.index();
                        if ui < num_vals && val_slot[ui] != u32::MAX {
                            has_phi_or_select[val_slot[ui] as usize] = true;
                        }
                    });
                }
                Opcode::AddrOfSlot
                | Opcode::PtrOffset
                | Opcode::Bitcast
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd
                | Opcode::Memset
                | Opcode::Memcpy => {}
                _ => {
                    for_each_inst_value_use(func, &inst, |u| {
                        let ui = u.index();
                        if ui < num_vals && val_slot[ui] != u32::MAX {
                            disqualified[val_slot[ui] as usize] = true;
                        }
                    });
                }
            }
        }
    }

    let mut candidate_slots: Vec<usize> = Vec::new();
    for s_idx in 0..initial_slots {
        if disqualified[s_idx] {
            continue;
        }
        if !has_phi_or_select[s_idx] {
            if cold_call_sites[s_idx] == 0 {
                continue;
            }
            let threshold_ok = if all_cold_bb_or_callee[s_idx] {
                hot_accesses[s_idx] >= 2
            } else {
                hot_accesses[s_idx] >= 4 && hot_accesses[s_idx] >= 2 * cold_call_sites[s_idx]
            };
            if !threshold_ok {
                continue;
            }
        }
        candidate_slots.push(s_idx);
    }
    if candidate_slots.is_empty() {
        return words::promote_word_split_call_slots(func, module, summary, defer_inlinable_vecdeque);
    }

    let mut changed = false;
    let mut live_insts: Option<Vec<InstId>> = None;
    for s_idx in candidate_slots {
        let slot = SlotId::from_usize(s_idx);
        let live = live_insts.get_or_insert_with(|| collect_live_insts(func));
        if try_promote_mixed_cold_call_slot(
            func,
            module,
            summary,
            slot,
            ptr_bytes,
            defer_inlinable_vecdeque,
            live,
        ) {
            func.recompute_cfg();
            live_insts = None;
            changed = true;
        }
    }
    if words::promote_word_split_call_slots(func, module, summary, defer_inlinable_vecdeque) {
        changed = true;
    }
    changed
}

fn try_promote_mixed_cold_call_slot(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    slot: SlotId,
    ptr_bytes: u32,
    defer_inlinable_vecdeque: bool,
    live_insts: &[InstId],
) -> bool {
    let sl = &func.slots[slot.index()];
    if sl.size < 2 || sl.size > MAX_MIXED_SLOT_SIZE {
        return false;
    }
    let slot_size = sl.size;
    let slot_align = sl.align.max(1);

    // 1. Collect all SSA pointers derived from `slot` with exact constant byte offsets.
    let mut ptr_offsets: FxHashMap<ValueId, u64> = FxHashMap::default();
    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::AddrOfSlot
            && inst.result.is_valid()
            && func.inst_raw_operands(&inst).first().copied() == Some(slot.raw())
        {
            ptr_offsets.insert(inst.result, 0);
        }
    }
    if ptr_offsets.is_empty() {
        return false;
    }

    let mut progress = true;
    while progress {
        progress = false;
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() || ptr_offsets.contains_key(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::PtrOffset if ops.len() >= 2 => {
                    if let Some(&base_off) = ptr_offsets.get(&ValueId::new(ops[0])) {
                        let Some((delta, _)) = const_int_of(func, ValueId::new(ops[1])) else {
                            return false;
                        };
                        if delta > u128::from(slot_size)
                            || base_off.saturating_add(delta as u64) > u64::from(slot_size)
                        {
                            return false;
                        }
                        ptr_offsets.insert(inst.result, base_off + delta as u64);
                        progress = true;
                    }
                }
                Opcode::Bitcast if !ops.is_empty() => {
                    if let Some(&base_off) = ptr_offsets.get(&ValueId::new(ops[0])) {
                        if func.value_type(inst.result) != Some(TypeId::PTR) {
                            return false;
                        }
                        ptr_offsets.insert(inst.result, base_off);
                        progress = true;
                    }
                }
                Opcode::Phi => {
                    let incomings = func.phi_incomings(&inst);
                    if !incomings.is_empty() {
                        let mut uniform_off: Option<u64> = None;
                        let mut all_same = true;
                        for &(_, v) in &incomings {
                            if v == inst.result {
                                continue;
                            }
                            if let Some(&off) = ptr_offsets.get(&v) {
                                if let Some(prev) = uniform_off {
                                    if prev != off {
                                        all_same = false;
                                        break;
                                    }
                                } else {
                                    uniform_off = Some(off);
                                }
                            } else {
                                all_same = false;
                                break;
                            }
                        }
                        if all_same
                            && let Some(off) = uniform_off
                        {
                            ptr_offsets.insert(inst.result, off);
                            progress = true;
                        }
                    }
                }
                Opcode::Select if ops.len() >= 3 => {
                    if let (Some(&t_off), Some(&f_off)) = (
                        ptr_offsets.get(&ValueId::new(ops[1])),
                        ptr_offsets.get(&ValueId::new(ops[2])),
                    ) && t_off == f_off
                    {
                        ptr_offsets.insert(inst.result, t_off);
                        progress = true;
                    }
                }
                _ => {}
            }
        }
    }

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if matches!(inst.op, Opcode::Phi | Opcode::Select)
            && inst_uses_any(func, &inst, |u| ptr_offsets.contains_key(&u))
            && (!inst.result.is_valid() || !ptr_offsets.contains_key(&inst.result))
        {
            return false;
        }
    }

    // 2. Two-pass classification: first register all writes, copies, memsets, and cold calls
    //    (Pass 2a), then classify loads against the written fields (Pass 2b) so `Memcpy`-lowered
    //    `Load(I64)`s over `PTR` fields, sub-word fields (e.g. `u16` + padding), or unwritten
    //    padding bytes promote cleanly without rejecting the slot.
    let mut fields: Vec<FieldSpec> = Vec::new();
    let mut direct_loads: Vec<(InstId, usize)> = Vec::new();
    let mut cast_loads: Vec<(InstId, usize, TypeId, Opcode)> = Vec::new();
    let mut undef_loads: Vec<(InstId, TypeId)> = Vec::new();
    let mut subword_loads: Vec<(InstId, u64, TypeId, Vec<usize>)> = Vec::new();
    let mut pending_loads: Vec<(InstId, BlockId, u64, TypeId, u32)> = Vec::new();
    let mut direct_stores: Vec<(InstId, usize)> = Vec::new();
    let mut zero_memsets: Vec<InstId> = Vec::new();
    let mut copy_ins: Vec<(InstId, ValueId, u32)> = Vec::new();
    let mut copy_outs: Vec<(InstId, ValueId, u32)> = Vec::new();
    let mut cold_calls: Vec<(InstId, bool)> = Vec::new();
    let mut all_calls_in_cold_blocks = true;
    let mut hot_accesses: usize = 0;
    let mut cfg_cache: Option<CfgInfo> = None;

    let find_or_add_field = |fields: &mut Vec<FieldSpec>, off: u64, ty: TypeId| -> Option<usize> {
        let bytes = scalar_field_bytes(ty, ptr_bytes)?;
        if off.checked_add(u64::from(bytes))? > u64::from(slot_size) {
            return None;
        }
        for (idx, f) in fields.iter().enumerate() {
            if f.off == off {
                return (f.ty == ty).then_some(idx);
            }
            let f_end = f.off + u64::from(f.bytes);
            let n_end = off + u64::from(bytes);
            if off < f_end && f.off < n_end {
                return None;
            }
        }
        if fields.len() >= MAX_MIXED_FIELDS {
            return None;
        }
        let idx = fields.len();
        fields.push(FieldSpec { off, ty, bytes });
        Some(idx)
    };

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if matches!(
            inst.op,
            Opcode::AddrOfSlot | Opcode::PtrOffset | Opcode::Bitcast | Opcode::Phi | Opcode::Select
        ) && inst.result.is_valid()
            && ptr_offsets.contains_key(&inst.result)
        {
            continue;
        }
        if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd) {
            continue;
        }
        if !inst_uses_any(func, &inst, |u| ptr_offsets.contains_key(&u)) {
            continue;
        }

        let bb = func.inst_links[iid.index()].block;
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Load if !ops.is_empty() && inst.result.is_valid() => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
                let Some(&off) = ptr_offsets.get(&ValueId::new(ops[0])) else {
                    return false;
                };
                let Some(ty) = func.value_type(inst.result) else {
                    return false;
                };
                let Some(bytes) = scalar_field_bytes(ty, ptr_bytes) else {
                    return false;
                };
                if off
                    .checked_add(u64::from(bytes))
                    .is_none_or(|e| e > u64::from(slot_size))
                {
                    return false;
                }
                pending_loads.push((iid, bb, off, ty, bytes));
            }
            Opcode::Store if ops.len() >= 2 => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if ptr_offsets.contains_key(&val) {
                    return false;
                }
                let Some(&off) = ptr_offsets.get(&dst) else {
                    return false;
                };
                let Some(ty) = func.value_type(val) else {
                    return false;
                };
                let Some(k) = find_or_add_field(&mut fields, off, ty) else {
                    return false;
                };
                direct_stores.push((iid, k));
                if !func.blocks[bb.index()].cold {
                    hot_accesses += 1;
                }
            }
            Opcode::Memset if ops.len() >= 3 => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
                if ptr_offsets.get(&ValueId::new(ops[0])) != Some(&0)
                    || const_int_of(func, ValueId::new(ops[1])).map(|(b, _)| b) != Some(0)
                    || const_int_of(func, ValueId::new(ops[2])).map(|(b, _)| b)
                        != Some(u128::from(slot_size))
                {
                    return false;
                }
                zero_memsets.push(iid);
            }
            Opcode::Memcpy if ops.len() >= 4 => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return false;
                }
                let dst = ValueId::new(ops[0]);
                let src = ValueId::new(ops[1]);
                if const_int_of(func, ValueId::new(ops[2])).map(|(b, _)| b)
                    != Some(u128::from(slot_size))
                {
                    return false;
                }
                let copy_align = ops[3].clamp(1, 8);
                if ptr_offsets.get(&dst) == Some(&0) && !ptr_offsets.contains_key(&src) {
                    copy_ins.push((iid, src, copy_align));
                } else if ptr_offsets.get(&src) == Some(&0) && !ptr_offsets.contains_key(&dst) {
                    copy_outs.push((iid, dst, copy_align));
                    if !func.blocks[bb.index()].cold {
                        hot_accesses += 1;
                    }
                } else {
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
                let args = call_arg_slice(func, &inst);
                let mut found_arg: Option<usize> = None;
                for (idx, &a) in args.iter().enumerate() {
                    if let Some(&off) = ptr_offsets.get(&ValueId::new(a)) {
                        if off != 0 || found_arg.is_some() {
                            return false;
                        }
                        found_arg = Some(idx);
                    }
                }
                let Some(arg_idx) = found_arg else {
                    return false;
                };
                let diverges = is_diverging_call(func, iid);
                let callee_may_write = !check_buffer_only_drop_glue(module, summary, cid);
                let callee_is_cold = summary.is_some_and(|s| s.cold_defined_funcs.contains(&cid))
                    || module.defined_func(cid).is_some_and(|c| c.meta.cold);
                let in_cold_bb = func.blocks[bb.index()].cold;
                let is_cold_site = in_cold_bb
                    || diverges
                    || !callee_may_write
                    || check_cold_or_no_inline(module, summary, cid);
                if !is_cold_site {
                    return false;
                }
                if !(in_cold_bb || callee_is_cold || diverges) {
                    all_calls_in_cold_blocks = false;
                }
                let needs_reload = if !callee_may_write {
                    false
                } else {
                    let cfg = cfg_cache.get_or_insert_with(|| CfgInfo::compute(func));
                    !slot_dead_after_call(func, cfg, iid, &ptr_offsets)
                };
                if inst.op == Opcode::Invoke {
                    if ops.len() < 2 {
                        return false;
                    }
                    let normal_bb = BlockId::new(ops[0]);
                    let unwind_bb = BlockId::new(ops[1]);
                    if normal_bb == unwind_bb {
                        return false;
                    }
                    if needs_reload && find_landingpad_inst(func, unwind_bb).is_none() {
                        return false;
                    }
                }
                if !(diverges && !needs_reload)
                    && !check_callee_does_not_capture_param(module, summary, cid, arg_idx)
                {
                    return false;
                }
                cold_calls.push((iid, needs_reload));
            }
            _ => return false,
        }
    }

    // Pass 2b: classify every Load against the written fields.
    let stores_only_writers = zero_memsets.is_empty()
        && copy_ins.is_empty()
        && cold_calls.iter().all(|&(_, needs_reload)| !needs_reload);
    let is_little_endian = matches!(module.target.arch, Arch::AArch64 | Arch::X86_64);
    for (iid, bb, off, ty, bytes) in pending_loads {
        let end = off + u64::from(bytes);
        let mut overlaps: Vec<usize> = Vec::new();
        for (idx, f) in fields.iter().enumerate() {
            let f_end = f.off + u64::from(f.bytes);
            if off < f_end && f.off < end {
                overlaps.push(idx);
            }
        }
        if overlaps.len() == 1 && fields[overlaps[0]].off == off && fields[overlaps[0]].ty == ty {
            direct_loads.push((iid, overlaps[0]));
        } else if overlaps.len() == 1
            && fields[overlaps[0]].off == off
            && let Some(cast_op) = same_width_cast_op(fields[overlaps[0]].ty, ty, ptr_bytes)
        {
            cast_loads.push((iid, overlaps[0], ty, cast_op));
        } else if overlaps.is_empty() && !stores_only_writers {
            let Some(k) = find_or_add_field(&mut fields, off, ty) else {
                return false;
            };
            direct_loads.push((iid, k));
        } else if overlaps.is_empty() && stores_only_writers {
            undef_loads.push((iid, ty));
        } else if stores_only_writers
            && is_little_endian
            && is_int_scalar(ty)
            && overlaps.iter().all(|&idx| {
                let f = fields[idx];
                f.off >= off
                    && f.off + u64::from(f.bytes) <= end
                    && (is_int_scalar(f.ty)
                        || (f.ty == TypeId::PTR && ptr_bytes == 8 && bytes == 8))
            })
        {
            subword_loads.push((iid, off, ty, overlaps));
        } else {
            return false;
        }
        if !func.blocks[bb.index()].cold {
            hot_accesses += 1;
        }
    }

    if cold_calls.is_empty() || fields.is_empty() {
        return false;
    }
    let threshold_ok = if all_calls_in_cold_blocks {
        hot_accesses >= 2
    } else {
        hot_accesses >= 4 && hot_accesses >= 2 * cold_calls.len()
    };
    if !threshold_ok {
        return false;
    }

    // If `Memset` or `Memcpy` initializes the whole slot, require every byte of the slot to
    // be covered by tracked fields (otherwise `cold_calls` or `copy_outs` could observe
    // uninitialized bytes in untracked offsets after we unlink the `Memset`/`Memcpy`).
    let covered_bytes: u64 = fields.iter().map(|f| u64::from(f.bytes)).sum();
    if (!zero_memsets.is_empty() || !copy_ins.is_empty()) && covered_bytes != u64::from(slot_size) {
        return false;
    }
    // For `copy_outs` (`Memcpy(dst, &slot, N)`), if untracked padding bytes exist, require
    // that no cold call can write hidden bytes into `slot` before the copy-out (i.e. all cold
    // calls have `!needs_reload`, so only `direct_stores` initialize `slot`).
    if !copy_outs.is_empty()
        && covered_bytes != u64::from(slot_size)
        && cold_calls.iter().any(|&(_, needs_reload)| needs_reload)
    {
        return false;
    }

    if defer_inlinable_vecdeque
        && matches!(func.meta.linkage, Linkage::Internal | Linkage::Private)
        && !func.meta.no_inline
        && slot_size == 32
        && cold_calls.iter().any(|&(iid, _)| {
            func.aux_calls
                .get(func.insts[iid.index()].aux as usize)
                .is_some_and(|cd| {
                    matches!(cd.target, CallTarget::Direct(cid) if check_vecdeque_grow(module, summary, cid))
                })
        })
    {
        return false;
    }

    // If any writing `Invoke` unwinds to a shared landing pad with non-matching predecessors,
    // bail out conservatively so we never reload stale bytes on an unrelated unwind edge.
    for &(call_iid, may_write) in &cold_calls {
        if may_write && func.insts[call_iid.index()].op == Opcode::Invoke {
            let unwind_bb = BlockId::new(func.inst_raw_operands(&func.insts[call_iid.index()])[1]);
            let s_bbs: FxHashSet<BlockId> = cold_calls
                .iter()
                .filter(|&&(ci, mw)| mw && func.insts[ci.index()].op == Opcode::Invoke)
                .map(|&(ci, _)| func.inst_links[ci.index()].block)
                .collect();
            for bi in 0..func.blocks.len() {
                let bb = BlockId::from_usize(bi);
                let last = func.blocks[bi].last_inst;
                if last.is_valid()
                    && func.terminator_succs(&func.insts[last.index()]).contains(&unwind_bb)
                    && !s_bbs.contains(&bb)
                {
                    return false;
                }
            }
        }
    }

    // 3. Allocate one non-escaping scalar shadow slot per tracked field and zero-init at
    //    the lowest common dominator of slot uses (only for fields not already written first).
    let shadow: Vec<SlotId> = fields
        .iter()
        .map(|f| {
            func.create_slot(StackSlot {
                size: f.bytes,
                align: f.bytes.clamp(1, 8),
                addr_taken: false,
                name: None,
                scalable: false,
            })
        })
        .collect();
    let field_ty_align: Vec<(TypeId, u32)> = fields
        .iter()
        .map(|f| (f.ty, f.bytes.clamp(1, 8)))
        .collect();
    let mut all_reads: Vec<(InstId, usize)> = direct_loads.clone();
    for &(iid, k, _, _) in &cast_loads {
        all_reads.push((iid, k));
    }
    for (iid, _, _, ks) in &subword_loads {
        for &k in ks {
            all_reads.push((*iid, k));
        }
    }
    if !init_shadow_slots_at_dominator(
        func,
        &shadow,
        &field_ty_align,
        &all_reads,
        &direct_stores,
        &zero_memsets,
        &copy_ins,
        &copy_outs,
        &cold_calls,
    ) {
        return false;
    }

    // 4. Redirect all direct loads/stores/memsets/memcpys to the shadow slots.
    for (iid, k) in direct_loads {
        let f = fields[k];
        let sa = insert_slot_addr_before(func, iid, shadow[k]);
        let (os, ol) = func.push_operands(&[sa.raw(), f.bytes.clamp(1, 8)]);
        func.insts[iid.index()].ops_start = os;
        func.insts[iid.index()].ops_len = ol;
    }

    let mut replace_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for (iid, k, dst_ty, cast_op) in cast_loads {
        let old_res = func.insts[iid.index()].result;
        let f = fields[k];
        let sa = insert_slot_addr_before(func, iid, shadow[k]);
        let raw_val = insert_load_before(func, iid, sa, f.ty, f.bytes.clamp(1, 8));
        let casted = insert_unop_before(func, iid, cast_op, dst_ty, raw_val);
        replace_map.insert(old_res, casted);
        unlink_inst_clean(func, iid);
    }
    for (iid, ty) in undef_loads {
        let old_res = func.insts[iid.index()].result;
        let z = insert_const_zero_before(func, iid, ty);
        replace_map.insert(old_res, z);
        unlink_inst_clean(func, iid);
    }
    for (iid, load_off, load_ty, ks) in subword_loads {
        let old_res = func.insts[iid.index()].result;
        let mut acc: Option<ValueId> = None;
        for k in ks {
            let f = fields[k];
            let sa = insert_slot_addr_before(func, iid, shadow[k]);
            let raw_val = insert_load_before(func, iid, sa, f.ty, f.bytes.clamp(1, 8));
            let wide = if f.ty == load_ty {
                raw_val
            } else if f.ty == TypeId::PTR {
                insert_unop_before(func, iid, Opcode::PtrToInt, load_ty, raw_val)
            } else {
                insert_unop_before(func, iid, Opcode::ZExt, load_ty, raw_val)
            };
            let bit_shift = (f.off - load_off) * 8;
            let shifted = if bit_shift == 0 {
                wide
            } else {
                let sh_c = insert_const_int_before(func, iid, load_ty, u128::from(bit_shift));
                insert_binop_before(func, iid, Opcode::Shl, load_ty, wide, sh_c)
            };
            acc = Some(match acc {
                None => shifted,
                Some(prev) => insert_binop_before(func, iid, Opcode::Or, load_ty, prev, shifted),
            });
        }
        let rep = acc.unwrap_or_else(|| insert_const_zero_before(func, iid, load_ty));
        replace_map.insert(old_res, rep);
        unlink_inst_clean(func, iid);
    }
    if !replace_map.is_empty() {
        batch_replace_uses(func, &replace_map);
    }

    for (iid, k) in direct_stores {
        let f = fields[k];
        let ops = func.inst_raw_operands(&func.insts[iid.index()]).to_vec();
        let val = ops[1];
        let sa = insert_slot_addr_before(func, iid, shadow[k]);
        let (os, ol) = func.push_operands(&[sa.raw(), val, f.bytes.clamp(1, 8)]);
        func.insts[iid.index()].ops_start = os;
        func.insts[iid.index()].ops_len = ol;
    }

    for iid in zero_memsets {
        for (k, f) in fields.iter().enumerate() {
            let sa = insert_slot_addr_before(func, iid, shadow[k]);
            let z = insert_const_zero_before(func, iid, f.ty);
            insert_store_before(func, iid, sa, z, f.bytes.clamp(1, 8));
        }
        unlink_inst_clean(func, iid);
    }

    for (iid, src, copy_align) in copy_ins {
        for (k, f) in fields.iter().enumerate() {
            let src_k = if f.off == 0 {
                src
            } else {
                let off_c = insert_const_int_before(func, iid, TypeId::I64, u128::from(f.off));
                insert_binop_before(func, iid, Opcode::PtrOffset, TypeId::PTR, src, off_c)
            };
            let src_align = effective_field_align(copy_align, f.off, f.bytes);
            let val = insert_load_before(func, iid, src_k, f.ty, src_align);
            let dst_k = insert_slot_addr_before(func, iid, shadow[k]);
            insert_store_before(func, iid, dst_k, val, f.bytes.clamp(1, 8));
        }
        unlink_inst_clean(func, iid);
    }

    for (iid, dst, copy_align) in copy_outs {
        for (k, f) in fields.iter().enumerate() {
            let sa = insert_slot_addr_before(func, iid, shadow[k]);
            let val = insert_load_before(func, iid, sa, f.ty, f.bytes.clamp(1, 8));
            let dst_k = if f.off == 0 {
                dst
            } else {
                let off_c = insert_const_int_before(func, iid, TypeId::I64, u128::from(f.off));
                insert_binop_before(func, iid, Opcode::PtrOffset, TypeId::PTR, dst, off_c)
            };
            let dst_align = effective_field_align(copy_align, f.off, f.bytes);
            insert_store_before(func, iid, dst_k, val, dst_align);
        }
        unlink_inst_clean(func, iid);
    }

    // 5. Wrap each cold call/invoke with pre-call flush and (when `may_write`) post-call reload.
    let mut unwind_reloads: FxHashSet<BlockId> = FxHashSet::default();
    for (call_iid, may_write) in cold_calls {
        let base_s = insert_slot_addr_before(func, call_iid, slot);
        for (k, f) in fields.iter().enumerate() {
            let sa = insert_slot_addr_before(func, call_iid, shadow[k]);
            let val = insert_load_before(func, call_iid, sa, f.ty, f.bytes.clamp(1, 8));
            let dst_k = if f.off == 0 {
                base_s
            } else {
                let off_c = insert_const_int_before(func, call_iid, TypeId::I64, u128::from(f.off));
                insert_binop_before(func, call_iid, Opcode::PtrOffset, TypeId::PTR, base_s, off_c)
            };
            let dst_align = effective_field_align(slot_align, f.off, f.bytes);
            insert_store_before(func, call_iid, dst_k, val, dst_align);
        }

        if !may_write {
            continue;
        }

        let op = func.insts[call_iid.index()].op;
        if op == Opcode::Call {
            let next_iid = func.inst_links[call_iid.index()].next;
            if next_iid.is_valid() && func.insts[next_iid.index()].op != Opcode::Unreachable {
                let base_r = insert_slot_addr_before(func, next_iid, slot);
                for (k, f) in fields.iter().enumerate() {
                    let src_k = if f.off == 0 {
                        base_r
                    } else {
                        let off_c =
                            insert_const_int_before(func, next_iid, TypeId::I64, u128::from(f.off));
                        insert_binop_before(
                            func,
                            next_iid,
                            Opcode::PtrOffset,
                            TypeId::PTR,
                            base_r,
                            off_c,
                        )
                    };
                    let src_align = effective_field_align(slot_align, f.off, f.bytes);
                    let val = insert_load_before(func, next_iid, src_k, f.ty, src_align);
                    let sa = insert_slot_addr_before(func, next_iid, shadow[k]);
                    insert_store_before(func, next_iid, sa, val, f.bytes.clamp(1, 8));
                }
            }
        } else if op == Opcode::Invoke {
            let call_bb = func.inst_links[call_iid.index()].block;
            let mut ops = func.inst_raw_operands(&func.insts[call_iid.index()]).to_vec();
            if ops.len() < 2 {
                continue;
            }
            let normal_bb = BlockId::new(ops[0]);
            let unwind_bb = BlockId::new(ops[1]);

            let reload_bb = func.create_block();
            func.blocks[reload_bb.index()].cold = func.blocks[call_bb.index()].cold;
            func.blocks[reload_bb.index()].region = func.blocks[call_bb.index()].region;
            let base_r = append_slot_addr(func, reload_bb, slot);
            for (k, f) in fields.iter().enumerate() {
                let src_k = if f.off == 0 {
                    base_r
                } else {
                    let off_c = append_const_int(func, reload_bb, TypeId::I64, u128::from(f.off));
                    append_binop(func, reload_bb, Opcode::PtrOffset, TypeId::PTR, base_r, off_c)
                };
                let src_align = effective_field_align(slot_align, f.off, f.bytes);
                let val = append_load(func, reload_bb, src_k, f.ty, src_align);
                let sa = append_slot_addr(func, reload_bb, shadow[k]);
                append_store(func, reload_bb, sa, val, f.bytes.clamp(1, 8));
            }
            append_jump(func, reload_bb, normal_bb);

            ops[0] = reload_bb.raw();
            let (os, ol) = func.push_operands(&ops);
            func.insts[call_iid.index()].ops_start = os;
            func.insts[call_iid.index()].ops_len = ol;
            rename_phi_pred(func, normal_bb, call_bb, reload_bb);

            unwind_reloads.insert(unwind_bb);
        }
    }

    for unwind_bb in unwind_reloads {
        let Some(lp_iid) = find_landingpad_inst(func, unwind_bb) else {
            continue;
        };
        let after_lp = func.inst_links[lp_iid.index()].next;
        if !after_lp.is_valid() {
            continue;
        }
        let base_r = insert_slot_addr_before(func, after_lp, slot);
        for (k, f) in fields.iter().enumerate() {
            let src_k = if f.off == 0 {
                base_r
            } else {
                let off_c = insert_const_int_before(func, after_lp, TypeId::I64, u128::from(f.off));
                insert_binop_before(func, after_lp, Opcode::PtrOffset, TypeId::PTR, base_r, off_c)
            };
            let src_align = effective_field_align(slot_align, f.off, f.bytes);
            let val = insert_load_before(func, after_lp, src_k, f.ty, src_align);
            let sa = insert_slot_addr_before(func, after_lp, shadow[k]);
            insert_store_before(func, after_lp, sa, val, f.bytes.clamp(1, 8));
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{FunctionMeta, ICmpPred, ModuleBuilder, Signature, verify_module};
    use wz_target::{CallingConv, TargetSpec};

    #[test]
    fn promotes_seq_access_and_result_bool_slots_with_cold_error_calls() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let mut cold_meta = FunctionMeta::new(target.features);
        cold_meta.cold = true;
        cold_meta.no_inline = true;
        cold_meta.linkage = Linkage::Internal;
        let cold_err = mb.declare_function_with_meta(
            "has_next.__wz_cold_0",
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust),
            cold_meta,
        );
        {
            let mut fb = mb.build_function(cold_err);
            let sret = fb.param(0);
            let _seq = fb.param(1);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let one = fb.const_int(TypeId::I8, 1);
            fb.store(sret, one, 1);
            fb.ret(&[]);
        }

        let caller = mb.declare_function(
            "visit_seq_like",
            vec![TypeId::PTR, TypeId::I8],
            vec![TypeId::I8],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let de = fb.param(0);
            let flag = fb.param(1);
            let seq_slot = fb.create_slot(16, 8);
            let res_slot = fb.create_slot(16, 8);
            let entry = fb.create_block();
            let err_bb = fb.create_block();
            let ok_bb = fb.create_block();
            let done_bb = fb.create_block();
            fb.set_block_cold(err_bb, true);

            fb.switch_to_block(entry);
            let sp = fb.addr_of_slot(seq_slot);
            let rp = fb.addr_of_slot(res_slot);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c1 = fb.const_int(TypeId::I64, 1);
            let sp_first = fb.ptr_offset(sp, c8);
            let rp_val = fb.ptr_offset(rp, c1);
            fb.store(sp, de, 8);
            fb.store(sp_first, flag, 1);
            let zero8 = fb.const_int(TypeId::I8, 0);
            let is_err = fb.icmp(ICmpPred::Eq, flag, zero8);
            fb.branch(is_err, err_bb, ok_bb);

            fb.switch_to_block(err_bb);
            fb.call(cold_err, &[rp, sp], TypeId::VOID, None, None);
            fb.jump(done_bb);

            fb.switch_to_block(ok_bb);
            let one8 = fb.const_int(TypeId::I8, 1);
            fb.store(rp, zero8, 1);
            fb.store(rp_val, one8, 1);
            fb.jump(done_bb);

            fb.switch_to_block(done_bb);
            let tag = fb.load(rp, TypeId::I8, 1);
            let val = fb.load(rp_val, TypeId::I8, 1);
            let first = fb.load(sp_first, TypeId::I8, 1);
            let s = fb.add(tag, val);
            let r = fb.add(s, first);
            fb.ret(&[r]);
        }

        let mut m = mb.finish();
        let summary = HeapOptSummary::compute(&m);
        let orig_slots = m.defined_func(caller).unwrap().slots.len();
        let mut func = m.defined_func(caller).unwrap().clone();
        let changed = promote_mixed_cold_call_slots(&mut func, &m, Some(&summary), false);
        assert!(changed, "mixed PTR+I8 SeqAccess and I8+I8 Result slots must promote");
        assert!(func.slots.len() > orig_slots, "shadow scalar slots must be created");
        *m.defined_func_mut(caller).unwrap() = func;
        verify_module(&m).expect("promoted IR must verify cleanly");
    }

    #[test]
    fn promotes_dead_after_call_unwind_drop_and_copy_out_without_bb0_zero_init() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let ext_unlock = mb.declare_extern(
            "ext_unlock",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
        );
        let ext_work = mb.declare_extern(
            "ext_work",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
        );
        let panic_cleanup = mb.declare_extern(
            "panic_in_cleanup",
            Signature::new(vec![], vec![], CallingConv::C),
        );
        let personality = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![], CallingConv::C),
        );

        let drop_guard = mb.declare_function(
            "drop_guard_like",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(drop_guard);
            let p = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let mtx = fb.load(p, TypeId::PTR, 8);
            fb.call(ext_unlock, &[mtx], TypeId::VOID, None, None);
            fb.ret(&[]);
        }

        let caller = mb.declare_function(
            "bucket_and_guard_caller",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I8, TypeId::I16],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let (mtx, out, flag, hash) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
            // 24B struct with padding at [10..16), written via stores + copied out via Memcpy,
            // and dropped on unwind via Invoke whose unwind target is a LandingPad-less abort!
            let bucket = fb.create_slot(24, 8);
            let [entry, early_ret, body, after_work, lp_bb, lp_done, abort_bb] =
                std::array::from_fn(|_| fb.create_block());
            fb.set_block_cold(lp_bb, true);
            fb.set_block_cold(lp_done, true);
            fb.set_block_cold(abort_bb, true);

            fb.switch_to_block(entry);
            let z8 = fb.const_int(TypeId::I8, 0);
            let skip = fb.icmp(ICmpPred::Eq, flag, z8);
            fb.branch(skip, early_ret, body);

            fb.switch_to_block(early_ret);
            fb.ret(&[]);

            fb.switch_to_block(body);
            let bp = fb.addr_of_slot(bucket);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let bp8 = fb.ptr_offset(bp, c8);
            let bp16 = fb.ptr_offset(bp, c16);
            fb.store(bp, mtx, 8);
            fb.store(bp8, hash, 2);
            fb.store(bp16, mtx, 8);
            fb.invoke(ext_work, &[out], TypeId::VOID, after_work, lp_bb, None, None);

            fb.switch_to_block(after_work);
            let c24 = fb.const_int(TypeId::I64, 24);
            fb.memcpy(out, bp, c24, 8, false);
            fb.ret(&[]);

            fb.switch_to_block(lp_bb);
            let (_, exc) = fb.landingpad(TypeId::PTR, personality, true, vec![]);
            fb.invoke(drop_guard, &[bp], TypeId::VOID, lp_done, abort_bb, None, None);

            fb.switch_to_block(lp_done);
            fb.resume(exc);

            fb.switch_to_block(abort_bb);
            let _ = fb.landingpad(TypeId::PTR, personality, true, vec![]);
            fb.call(panic_cleanup, &[], TypeId::VOID, None, None);
            fb.unreachable();
        }

        let mut m = mb.finish();
        let summary = HeapOptSummary::compute(&m);
        let mut func = m.defined_func(caller).unwrap().clone();
        assert!(promote_mixed_cold_call_slots(&mut func, &m, Some(&summary), false));
        // Entry block must receive ZERO shadow-slot zero-init stores!
        let bb0_stores = func
            .block_insts(BlockId::new(0))
            .filter(|&iid| func.insts[iid.index()].op == Opcode::Store)
            .count();
        assert_eq!(bb0_stores, 0, "must not insert dead shadow-slot zero-inits in bb0");
        // Copy-out Memcpy must be lowered into field loads/stores!
        let after_mc = func
            .block_insts(BlockId::new(3))
            .filter(|&iid| func.insts[iid.index()].op == Opcode::Memcpy)
            .count();
        assert_eq!(after_mc, 0, "copy-out Memcpy must be scalarized");
        *m.defined_func_mut(caller).unwrap() = func;
        verify_module(&m).expect("promoted IR must verify cleanly");
    }

    #[test]
    fn promotes_bucket_with_memcpy_lowered_i64_loads_over_ptr_subword_and_padding() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let ext_drop_impl = mb.declare_extern(
            "ext_drop_bucket",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
        );
        let ext_grow = mb.declare_extern(
            "ext_grow_table",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
        );
        let personality = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![], CallingConv::C),
        );
        let drop_bucket = mb.declare_function(
            "drop_bucket_like",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(drop_bucket);
            let p = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let field_ptr = fb.load(p, TypeId::PTR, 8);
            fb.call(ext_drop_impl, &[field_ptr], TypeId::VOID, None, None);
            fb.ret(&[]);
        }

        let caller = mb.declare_function(
            "try_insert_entry_like",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I16],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let (name_ptr, out_bucket, hash) = (fb.param(0), fb.param(1), fb.param(2));
            // 24B Bucket: PTR @ 0, unwritten padding @ 8..16, u16 hash @ 16..18 + padding @ 18..24.
            // Lowered memcpy reads all 3 qwords as I64!
            let bucket = fb.create_slot(24, 8);
            let [entry, copy_bb, lp_bb, lp_done] = std::array::from_fn(|_| fb.create_block());
            fb.set_block_cold(lp_bb, true);
            fb.set_block_cold(lp_done, true);

            fb.switch_to_block(entry);
            let bp = fb.addr_of_slot(bucket);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let bp8 = fb.ptr_offset(bp, c8);
            let bp16 = fb.ptr_offset(bp, c16);
            fb.store(bp, name_ptr, 8);
            fb.store(bp16, hash, 2);
            fb.invoke(ext_grow, &[out_bucket], TypeId::VOID, copy_bb, lp_bb, None, None);

            fb.switch_to_block(copy_bb);
            let q0 = fb.load(bp, TypeId::I64, 8);
            let q1 = fb.load(bp8, TypeId::I64, 8);
            let q2 = fb.load(bp16, TypeId::I64, 8);
            let out8 = fb.ptr_offset(out_bucket, c8);
            let out16 = fb.ptr_offset(out_bucket, c16);
            fb.store(out_bucket, q0, 8);
            fb.store(out8, q1, 8);
            fb.store(out16, q2, 8);
            fb.ret(&[]);

            fb.switch_to_block(lp_bb);
            let (_, exc) = fb.landingpad(TypeId::PTR, personality, true, vec![]);
            fb.call(drop_bucket, &[bp], TypeId::VOID, None, None);
            fb.jump(lp_done);

            fb.switch_to_block(lp_done);
            fb.resume(exc);
        }

        let mut m = mb.finish();
        let summary = HeapOptSummary::compute(&m);
        let mut func = m.defined_func(caller).unwrap().clone();
        assert!(
            promote_mixed_cold_call_slots(&mut func, &m, Some(&summary), false),
            "Bucket with PTR@0, padding@8, u16@16 read via I64 loads must promote"
        );
        // Unwritten padding load q1 must become ConstZero, and u16->I64 load q2 must ZExt!
        let has_zext = func
            .block_insts(BlockId::new(1))
            .any(|iid| func.insts[iid.index()].op == Opcode::ZExt);
        let has_ptrtoint = func
            .block_insts(BlockId::new(1))
            .any(|iid| func.insts[iid.index()].op == Opcode::PtrToInt);
        assert!(has_zext && has_ptrtoint, "expected PtrToInt for PTR@0 and ZExt for u16@16");
        *m.defined_func_mut(caller).unwrap() = func;
        verify_module(&m).expect("promoted Bucket IR must verify cleanly");
    }

    #[test]
    fn promotes_qword_vec_slot_with_memcpy_copy_out_after_loop() {
        use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig};
        use wz_ir::{CallingConv, ICmpPred, ModuleBuilder};
        use wz_target::{OptLevel, TargetSpec};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let grow = mb.declare_function(
            "_RNvMs7_NtCs2W0zrHI5lMA_5alloc7raw_vecINtB5_6RawVecyE8grow_one",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(grow);
            let p = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let cap = fb.load(p, TypeId::I64, 8);
            let ncap = fb.add(cap, c8);
            fb.store(p, ncap, 8);
            fb.ret(&[]);
        }
        let caller = mb.declare_function(
            "push_and_move_vec",
            vec![TypeId::PTR, TypeId::I64, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        let exit;
        {
            let mut fb = mb.build_function(caller);
            let (out_slot, n, buf) = (fb.param(0), fb.param(1), fb.param(2));
            let vec_slot = fb.create_slot(24, 8);
            let [entry, hdr, slow, body, exit_bb] = std::array::from_fn(|_| fb.create_block());
            exit = exit_bb;
            fb.set_block_cold(slow, true);

            fb.switch_to_block(entry);
            let vp = fb.addr_of_slot(vec_slot);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let vp8 = fb.ptr_offset(vp, c8);
            let vp16 = fb.ptr_offset(vp, c16);
            fb.store(vp, c0, 8);
            fb.store(vp8, buf, 8);
            fb.store(vp16, c0, 8);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (ip, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let done = fb.icmp(ICmpPred::Uge, i, n);
            fb.branch(done, exit, body);

            fb.switch_to_block(body);
            let cur_len = fb.load(vp16, TypeId::I64, 8);
            let cur_cap = fb.load(vp, TypeId::I64, 8);
            let full = fb.icmp(ICmpPred::Eq, cur_len, cur_cap);
            fb.branch(full, slow, hdr);

            fb.switch_to_block(slow);
            fb.call(grow, &[vp], TypeId::VOID, None, None);
            let new_len = fb.add(cur_len, c1);
            fb.store(vp16, new_len, 8);
            let ni = fb.add(i, c1);
            fb.add_phi_incoming(ip, body, i);
            fb.add_phi_incoming(ip, slow, ni);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            // Copy-out 16B (cap, ptr) via Memcpy and 8B (len) via direct Load, mirroring `token_bucket`!
            let len_v = fb.load(vp16, TypeId::I64, 8);
            fb.memcpy(out_slot, vp, c16, 8, false);
            let out16 = fb.ptr_offset(out_slot, c16);
            fb.store(out16, len_v, 8);
            fb.ret(&[]);
        }
        let mut m = mb.finish();
        m.defined_func_mut(grow).unwrap().meta.cold = true;
        m.defined_func_mut(grow).unwrap().meta.no_inline = true;
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let mut func = m.defined_func(caller).unwrap().clone();
        let pres = super::super::heap_opt::ColdSlotPromotePass
            .run(&mut func, Some(&m), &cfg, &mut cache)
            .unwrap();
        assert_ne!(pres, crate::pipeline::PreservedAnalyses::ALL, "qword Vec slot with 16B Memcpy copy-out must promote");
        assert!(
            !func.block_insts(exit).any(|id| func.insts[id.index()].op == Opcode::Memcpy),
            "copy-out Memcpy must be scalarized to shadow loads"
        );
        *m.defined_func_mut(caller).unwrap() = func;
        verify_module(&m).unwrap();
    }

    #[test]
    fn omits_dead_zero_init_at_lca_when_every_reading_branch_writes_first() {
        use wz_ir::{CallingConv, ICmpPred, ModuleBuilder};
        use wz_target::TargetSpec;

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let cold_fn = mb.declare_function("cold_sink", vec![TypeId::PTR], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(cold_fn);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            fb.ret(&[]);
        }
        let caller = mb.declare_function(
            "dispatcher_branch_local_slot",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (entry, arm_a, arm_b, cold_bb);
        {
            let mut fb = mb.build_function(caller);
            let (tag, val) = (fb.param(0), fb.param(1));
            let slot = fb.create_slot(16, 8);
            [entry, arm_a, arm_b, cold_bb] = std::array::from_fn(|_| fb.create_block());
            fb.set_block_cold(cold_bb, true);

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let is_a = fb.icmp(ICmpPred::Eq, tag, c0);
            fb.branch(is_a, arm_a, arm_b);

            // Arm A writes field 0 & field 1 before reading/flushing.
            fb.switch_to_block(arm_a);
            let p0 = fb.addr_of_slot(slot);
            let p8 = fb.ptr_offset(p0, c8);
            fb.store(p0, val, 8);
            fb.store(p8, tag, 8);
            let do_cold = fb.icmp(ICmpPred::Eq, val, c0);
            let done_a = fb.create_block();
            fb.branch(do_cold, cold_bb, done_a);

            fb.switch_to_block(cold_bb);
            fb.call(cold_fn, &[p0], TypeId::VOID, None, None);
            fb.jump(done_a);

            fb.switch_to_block(done_a);
            let r = fb.load(p0, TypeId::I64, 8);
            fb.ret(&[r]);

            // Arm B only writes field 0 and never reads field 1, and exits cleanly.
            fb.switch_to_block(arm_b);
            let pb = fb.addr_of_slot(slot);
            fb.store(pb, val, 8);
            let rb = fb.load(pb, TypeId::I64, 8);
            fb.ret(&[rb]);
        }
        let mut m = mb.finish();
        m.defined_func_mut(cold_fn).unwrap().meta.cold = true;
        m.defined_func_mut(cold_fn).unwrap().meta.no_inline = true;
        let summary = HeapOptSummary::compute(&m);
        let mut func = m.defined_func(caller).unwrap().clone();
        assert!(promote_mixed_cold_call_slots(&mut func, &m, Some(&summary), false));
        // Entry block (lca) must have ZERO ConstZero shadow stores because every reading
        // path in Arm A writes both fields first and Arm B writes field 0 first!
        assert!(
            !func.block_insts(entry).any(|id| func.insts[id.index()].op == Opcode::ConstZero),
            "must not emit dead ConstZero shadow init in entry block"
        );
        *m.defined_func_mut(caller).unwrap() = func;
        verify_module(&m).unwrap();
    }

    #[test]
    fn promotes_range_error_slot_passed_to_diverging_extern_panic() {
        use wz_ir::{CallingConv, ICmpPred, ModuleBuilder, Signature};
        use wz_target::TargetSpec;

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let report_sig = Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust);
        let report_fn = mb.declare_extern("core_range_error_report", report_sig);
        let caller = mb.declare_function(
            "slice_range_hot",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let (start, len) = (fb.param(0), fb.param(1));
            let slot = fb.create_slot(24, 8);
            let [entry, ok_arm, err_arm, join, panic_bb, done] =
                std::array::from_fn(|_| fb.create_block());
            fb.switch_to_block(entry);
            let p0 = fb.addr_of_slot(slot);
            let (c0, c2, c4, c8, c16) = (
                fb.const_int(TypeId::I64, 0),
                fb.const_int(TypeId::I64, 2),
                fb.const_int(TypeId::I64, 4),
                fb.const_int(TypeId::I64, 8),
                fb.const_int(TypeId::I64, 16),
            );
            let end = fb.add(start, c4);
            let in_bounds = fb.icmp(ICmpPred::Ule, end, len);
            fb.branch(in_bounds, ok_arm, err_arm);

            fb.switch_to_block(ok_arm);
            let p8 = fb.ptr_offset(p0, c8);
            let p16 = fb.ptr_offset(p0, c16);
            fb.store(p0, c2, 8);
            fb.store(p8, start, 8);
            fb.store(p16, end, 8);
            fb.jump(join);

            fb.switch_to_block(err_arm);
            let pe8 = fb.ptr_offset(p0, c8);
            fb.store(p0, c0, 8);
            fb.store(pe8, end, 8);
            fb.jump(join);

            fb.switch_to_block(join);
            let tag = fb.load(p0, TypeId::I64, 8);
            let is_ok = fb.icmp(ICmpPred::Eq, tag, c2);
            fb.branch(is_ok, done, panic_bb);

            fb.switch_to_block(panic_bb);
            fb.call(report_fn, &[p0, len], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(done);
            let ps8 = fb.ptr_offset(p0, c8);
            let ps16 = fb.ptr_offset(p0, c16);
            let s = fb.load(ps8, TypeId::I64, 8);
            let e = fb.load(ps16, TypeId::I64, 8);
            let diff = fb.sub(e, s);
            fb.ret(&[diff]);
        }
        let mut m = mb.finish();
        let summary = HeapOptSummary::compute(&m);
        let mut func = m.defined_func(caller).unwrap().clone();
        assert!(promote_mixed_cold_call_slots(&mut func, &m, Some(&summary), false));
        *m.defined_func_mut(caller).unwrap() = func;
        verify_module(&m).unwrap();
    }
}
