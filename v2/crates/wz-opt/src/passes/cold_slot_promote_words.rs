//! Word-granularity stack-slot promotion for 8-byte-aligned slots with mixed
//! sub-word stores, wide word loads / `Memcpy` copy-outs, and rare non-capturing
//! helper calls (such as `toml_parser::Lexer::into_vec`'s 24-byte `Option<Token>`
//! `{ start: u64, end: u64, kind: u8, pad: [u8; 7] }` return slot).
//!
//! Promoting each 8-byte word `[8*w..8*w+8)` to a non-escaping `I64`/`PTR`/`F64`
//! shadow slot eliminates Intel 15-cycle store-to-load forwarding (STLF) stalls
//! caused by `Store(I8)` followed by `Memcpy`-scalarized `Load(I64)`, keeps the
//! hot arms entirely in registers, and allows `InstCombine` + `CfgSimplify` to
//! fold/thread enum discriminant checks once `LifetimeStart` zeroes the padding
//! bytes of sub-word-written words.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, Function, InstId, Linkage, Module, Opcode, SlotId, StackSlot, TypeId,
    ValueId,
};
use wz_target::Arch;

use crate::analysis::CfgInfo;

use super::super::heap_opt::{
    HeapOptSummary, append_binop, append_const_int, append_jump, append_load, append_slot_addr,
    append_store, call_arg_slice, check_buffer_only_drop_glue, check_callee_does_not_capture_param,
    check_cold_or_no_inline, check_vecdeque_grow, collect_live_insts, find_landingpad_inst,
    insert_binop_before, insert_const_int_before, insert_const_zero_before, insert_load_before,
    insert_slot_addr_before, insert_store_before, inst_uses_any,
};
use super::super::util::{batch_replace_uses, const_int_of, rename_phi_pred, unlink_inst_clean};
use super::{
    effective_field_align, init_shadow_slots_at_dominator, insert_unop_before, is_diverging_call,
    same_width_cast_op, scalar_field_bytes, slot_dead_after_call,
};

const MAX_WORD_SLOT_SIZE: u32 = 64;
const MAX_ESCAPE_CALLS: usize = 4;

/// Precomputes `ParamKind::SRet` parameters (ABI-guaranteed caller-owned out-buffers)
/// and `meta.cold` defined callees into `summary` while `module.functions` is intact,
/// before parallel function-pass workers `std::mem::take(&mut module.functions)`.
pub(crate) fn populate_summary_sret_and_cold(module: &Module, summary: &mut HeapOptSummary) {
    for ef in &module.extern_funcs {
        for i in 0..ef.sig.params.len() {
            if matches!(ef.sig.param_attr(i).kind, wz_ir::ParamKind::SRet) {
                summary.sret_params.insert((ef.id, i));
            }
        }
    }
    for func in &module.functions {
        if func.meta.cold {
            summary.cold_defined_funcs.insert(func.id);
        }
        for i in 0..func.sig.params.len() {
            if matches!(func.sig.param_attr(i).kind, wz_ir::ParamKind::SRet) {
                summary.sret_params.insert((func.id, i));
            }
        }
    }
}

#[derive(Clone, Copy)]
struct WordLoad {
    iid: InstId,
    word: usize,
    sub_off: u32,
    ty: TypeId,
    bytes: u32,
}

#[derive(Clone, Copy)]
struct WordStore {
    iid: InstId,
    word: usize,
    sub_off: u32,
    ty: TypeId,
    bytes: u32,
}

#[derive(Clone, Copy)]
struct WordCopy {
    iid: InstId,
    peer: ValueId,
    start_w: usize,
    count_w: usize,
    align: u32,
}

/// Promotes 8-byte-aligned slots (`8..=64B`) whose hot paths perform mixed-width
/// scalar accesses + `Memcpy` while only rarely escaping to `1..=4` direct
/// non-capturing helper calls (even if those helper calls are not marked `#[cold]`).
pub(super) fn promote_word_split_call_slots(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    defer_inlinable_vecdeque: bool,
) -> bool {
    if !matches!(module.target.arch, Arch::AArch64 | Arch::X86_64) {
        return false;
    }
    let ptr_bytes = module.target.pointer_bytes() as u32;
    if ptr_bytes != 8 {
        return false;
    }
    let initial_slots = func.slots.len();
    if initial_slots == 0 || func.aux_calls.is_empty() {
        return false;
    }

    let is_eligible = |s_idx: usize| -> bool {
        func.slots.get(s_idx).is_some_and(|sl| {
            !sl.scalable
                && sl.size >= 8
                && sl.size <= MAX_WORD_SLOT_SIZE
                && sl.size.is_multiple_of(8)
                && sl.align >= 8
        })
    };

    // Fast O(I) pre-scan: find eligible slots with `AddrOfSlot` and >= 4 non-cold mem ops.
    let mut candidate_slots: Vec<usize> = Vec::new();
    let mut seen_slot = vec![false; initial_slots];
    let mut non_cold_mem = 0u32;
    for bi in 0..func.blocks.len() {
        let is_cold = func.blocks[bi].cold;
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = &func.insts[iid.index()];
            match inst.op {
                Opcode::AddrOfSlot if inst.result.is_valid() => {
                    if let Some(&raw) = func.inst_raw_operands(inst).first() {
                        let s_idx = SlotId::new(raw).index();
                        if s_idx < initial_slots && is_eligible(s_idx) && !seen_slot[s_idx] {
                            seen_slot[s_idx] = true;
                            candidate_slots.push(s_idx);
                        }
                    }
                }
                Opcode::Load | Opcode::Store | Opcode::Memcpy if !is_cold && non_cold_mem < 4 => {
                    non_cold_mem += 1;
                }
                _ => {}
            }
        }
    }
    if candidate_slots.is_empty() || non_cold_mem < 4 {
        return false;
    }

    let mut changed = false;
    let mut live_insts: Option<Vec<InstId>> = None;
    for s_idx in candidate_slots {
        let slot = SlotId::from_usize(s_idx);
        let live = live_insts.get_or_insert_with(|| collect_live_insts(func));
        if try_promote_word_slot(func, module, summary, slot, defer_inlinable_vecdeque, live) {
            func.recompute_cfg();
            live_insts = None;
            changed = true;
        }
    }
    changed
}

fn try_promote_word_slot(
    func: &mut Function,
    module: &Module,
    summary: Option<&HeapOptSummary>,
    slot: SlotId,
    defer_inlinable_vecdeque: bool,
    live_insts: &[InstId],
) -> bool {
    let sl = &func.slots[slot.index()];
    let slot_size = sl.size;
    let slot_align = sl.align.max(8);
    let num_words = (slot_size / 8) as usize;
    if num_words == 0 || num_words > 8 {
        return false;
    }

    // 1. Collect all pointers derived from `slot` with exact constant byte offsets.
    let mut ptr_offsets: FxHashMap<ValueId, u64> = FxHashMap::default();
    let mut lifetime_starts: Vec<InstId> = Vec::new();
    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        match inst.op {
            Opcode::AddrOfSlot
                if inst.result.is_valid()
                    && func.inst_raw_operands(&inst).first().copied() == Some(slot.raw()) =>
            {
                ptr_offsets.insert(inst.result, 0);
            }
            Opcode::LifetimeStart
                if func.inst_raw_operands(&inst).first().copied() == Some(slot.raw()) =>
            {
                lifetime_starts.push(iid);
            }
            _ => {}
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
                    let mut uniform_off: Option<u64> = None;
                    let mut all_same = !incomings.is_empty();
                    for &(_, v) in &incomings {
                        if v == inst.result {
                            continue;
                        }
                        if let Some(&off) = ptr_offsets.get(&v) {
                            if uniform_off.is_some_and(|p| p != off) {
                                all_same = false;
                                break;
                            }
                            uniform_off = Some(off);
                        } else {
                            all_same = false;
                            break;
                        }
                    }
                    if all_same && let Some(off) = uniform_off {
                        ptr_offsets.insert(inst.result, off);
                        progress = true;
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

    // 2. Classify every instruction touching `slot`.
    let mut loads: Vec<WordLoad> = Vec::new();
    let mut stores: Vec<WordStore> = Vec::new();
    let mut zero_memsets: Vec<InstId> = Vec::new();
    let mut copy_ins: Vec<WordCopy> = Vec::new();
    let mut copy_outs: Vec<WordCopy> = Vec::new();
    let mut calls: Vec<(InstId, bool)> = Vec::new();
    let mut word_has_subword_store = vec![false; num_words];
    let mut word_has_subword_load = vec![false; num_words];
    let mut word_has_full_access = vec![false; num_words];
    let mut word_all_ptr = vec![true; num_words];
    let mut word_all_f64 = vec![true; num_words];
    let mut all_calls_cold = true;
    let mut hot_accesses = 0usize;
    let mut cfg_cache: Option<CfgInfo> = None;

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
                if inst.flags.contains(wz_ir::InstFlags::VOLATILE) {
                    return false;
                }
                let Some(&off) = ptr_offsets.get(&ValueId::new(ops[0])) else {
                    return false;
                };
                let Some(ty) = func.value_type(inst.result) else {
                    return false;
                };
                let Some(bytes) = scalar_field_bytes(ty, 8) else {
                    return false;
                };
                let sub_off = (off % 8) as u32;
                if off.checked_add(u64::from(bytes)).is_none_or(|e| e > u64::from(slot_size))
                    || sub_off + bytes > 8
                {
                    return false;
                }
                let word = (off / 8) as usize;
                if bytes < 8 {
                    word_has_subword_load[word] = true;
                    word_all_ptr[word] = false;
                    word_all_f64[word] = false;
                } else {
                    word_has_full_access[word] = true;
                    if ty != TypeId::PTR {
                        word_all_ptr[word] = false;
                    }
                    if ty != TypeId::F64 {
                        word_all_f64[word] = false;
                    }
                }
                loads.push(WordLoad { iid, word, sub_off, ty, bytes });
                if !func.blocks[bb.index()].cold {
                    hot_accesses += 1;
                }
            }
            Opcode::Store if ops.len() >= 2 => {
                if inst.flags.contains(wz_ir::InstFlags::VOLATILE) {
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
                let Some(bytes) = scalar_field_bytes(ty, 8) else {
                    return false;
                };
                let sub_off = (off % 8) as u32;
                if off.checked_add(u64::from(bytes)).is_none_or(|e| e > u64::from(slot_size))
                    || sub_off + bytes > 8
                {
                    return false;
                }
                let word = (off / 8) as usize;
                if bytes < 8 {
                    word_has_subword_store[word] = true;
                    word_all_ptr[word] = false;
                    word_all_f64[word] = false;
                } else {
                    word_has_full_access[word] = true;
                    if ty != TypeId::PTR {
                        word_all_ptr[word] = false;
                    }
                    if ty != TypeId::F64 {
                        word_all_f64[word] = false;
                    }
                }
                stores.push(WordStore { iid, word, sub_off, ty, bytes });
                if !func.blocks[bb.index()].cold {
                    hot_accesses += 1;
                }
            }
            Opcode::Memset if ops.len() >= 3 => {
                if inst.flags.contains(wz_ir::InstFlags::VOLATILE)
                    || ptr_offsets.get(&ValueId::new(ops[0])) != Some(&0)
                    || const_int_of(func, ValueId::new(ops[1])).map(|(b, _)| b) != Some(0)
                    || const_int_of(func, ValueId::new(ops[2])).map(|(b, _)| b)
                        != Some(u128::from(slot_size))
                {
                    return false;
                }
                zero_memsets.push(iid);
            }
            Opcode::Memcpy if ops.len() >= 4 => {
                if inst.flags.contains(wz_ir::InstFlags::VOLATILE) {
                    return false;
                }
                let dst = ValueId::new(ops[0]);
                let src = ValueId::new(ops[1]);
                let Some((len_u128, _)) = const_int_of(func, ValueId::new(ops[2])) else {
                    return false;
                };
                let Ok(len) = u64::try_from(len_u128) else {
                    return false;
                };
                if len == 0 || !len.is_multiple_of(8) {
                    return false;
                }
                let copy_align = ops[3].clamp(1, 8);
                if let Some(&off) = ptr_offsets.get(&dst)
                    && !ptr_offsets.contains_key(&src)
                    && off.is_multiple_of(8)
                    && off + len <= u64::from(slot_size)
                {
                    let start_w = (off / 8) as usize;
                    let count_w = (len / 8) as usize;
                    word_has_full_access[start_w..start_w + count_w].fill(true);
                    copy_ins.push(WordCopy { iid, peer: src, start_w, count_w, align: copy_align });
                } else if let Some(&off) = ptr_offsets.get(&src)
                    && !ptr_offsets.contains_key(&dst)
                    && off.is_multiple_of(8)
                    && off + len <= u64::from(slot_size)
                {
                    let start_w = (off / 8) as usize;
                    let count_w = (len / 8) as usize;
                    word_has_full_access[start_w..start_w + count_w].fill(true);
                    copy_outs.push(WordCopy { iid, peer: dst, start_w, count_w, align: copy_align });
                    if !func.blocks[bb.index()].cold {
                        hot_accesses += 1;
                    }
                } else {
                    return false;
                }
            }
            Opcode::Call | Opcode::Invoke => {
                if calls.len() >= MAX_ESCAPE_CALLS {
                    return false;
                }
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
                let in_cold_bb = func.blocks[bb.index()].cold;
                let is_cold_site = in_cold_bb
                    || diverges
                    || !callee_may_write
                    || check_cold_or_no_inline(module, summary, cid);
                if !is_cold_site {
                    all_calls_cold = false;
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
                // An ABI `sret` hidden return-value pointer (`ParamKind::SRet`) is a
                // caller-owned out-buffer (`noalias`, `nocapture`) by ABI definition,
                // including for cross-CGU `extern` helpers and defined callees whose
                // bodies are temporarily taken out of `module.functions` during parallel passes.
                let is_sret_param = summary
                    .is_some_and(|s| s.sret_params.contains(&(cid, arg_idx)))
                    || module
                        .extern_func(cid)
                        .is_some_and(|e| matches!(e.sig.param_attr(arg_idx).kind, wz_ir::ParamKind::SRet))
                    || module
                        .defined_func(cid)
                        .is_some_and(|f| matches!(f.sig.param_attr(arg_idx).kind, wz_ir::ParamKind::SRet));
                if !(diverges && !needs_reload)
                    && !is_sret_param
                    && !check_callee_does_not_capture_param(module, summary, cid, arg_idx)
                    && !check_callee_does_not_capture_param(module, None, cid, arg_idx)
                {
                    return false;
                }
                calls.push((iid, needs_reload));
            }
            _ => return false,
        }
    }

    let has_mixed_subword = (0..num_words).any(|w| {
        word_has_subword_store[w] && (word_has_full_access[w] || word_has_subword_load[w])
    });
    if calls.is_empty() && !has_mixed_subword {
        return false;
    }
    // Only fire when either:
    // - A slot has mixed sub-word stores + wide/subword reads (the Intel STLF stall case!), OR
    // - A slot is overwhelmingly accessed directly in hot blocks (`>= 8` and `>= 4x` rare calls)
    //   and escaped to a non-cold helper call that `promote_cold_call_slots` skipped.
    let profitable = if calls.is_empty() {
        has_mixed_subword && hot_accesses >= 2
    } else if all_calls_cold {
        has_mixed_subword && hot_accesses >= 4 && hot_accesses >= 2 * calls.len()
    } else {
        hot_accesses >= 8 && hot_accesses >= 4 * calls.len()
    };
    if !profitable {
        return false;
    }

    if defer_inlinable_vecdeque
        && matches!(func.meta.linkage, Linkage::Internal | Linkage::Private)
        && !func.meta.no_inline
        && slot_size == 32
        && calls.iter().any(|&(iid, _)| {
            func.aux_calls.get(func.insts[iid.index()].aux as usize).is_some_and(|cd| {
                matches!(cd.target, CallTarget::Direct(cid) if check_vecdeque_grow(module, summary, cid))
            })
        })
    {
        return false;
    }

    // Shared unwind-pad safety check for writing `Invoke`s.
    for &(call_iid, may_write) in &calls {
        if may_write && func.insts[call_iid.index()].op == Opcode::Invoke {
            let unwind_bb = BlockId::new(func.inst_raw_operands(&func.insts[call_iid.index()])[1]);
            let s_bbs: FxHashSet<BlockId> = calls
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

    // 3. Create one 8-byte shadow slot per word and initialize at lowest common dominator.
    let mut word_tys: Vec<TypeId> = Vec::with_capacity(num_words);
    for w in 0..num_words {
        let ty = if word_has_subword_store[w] || word_has_subword_load[w] {
            TypeId::I64
        } else if word_all_ptr[w] && word_has_full_access[w] {
            TypeId::PTR
        } else if word_all_f64[w] && word_has_full_access[w] {
            TypeId::F64
        } else {
            TypeId::I64
        };
        word_tys.push(ty);
    }

    let shadow: Vec<SlotId> = (0..num_words)
        .map(|_| {
            func.create_slot(StackSlot {
                size: 8,
                align: 8,
                addr_taken: false,
                name: None,
                scalable: false,
            })
        })
        .collect();
    let field_ty_align: Vec<(TypeId, u32)> = word_tys.iter().map(|&t| (t, 8)).collect();

    // Sub-word stores read-modify-write `shadow[w]`, so treat them as reads (not full kills!)
    // for dominator initialization.
    let mut init_reads: Vec<(InstId, usize)> = loads.iter().map(|l| (l.iid, l.word)).collect();
    let mut init_writes: Vec<(InstId, usize)> = Vec::new();
    for s in &stores {
        if s.bytes == 8 {
            init_writes.push((s.iid, s.word));
        } else {
            init_reads.push((s.iid, s.word));
        }
    }
    let copy_in_init: Vec<(InstId, ValueId, u32)> = copy_ins
        .iter()
        .filter(|c| c.start_w == 0 && c.count_w == num_words)
        .map(|c| (c.iid, c.peer, c.align))
        .collect();
    let copy_out_init: Vec<(InstId, ValueId, u32)> =
        copy_outs.iter().map(|c| (c.iid, c.peer, c.align)).collect();

    if !init_shadow_slots_at_dominator(
        func,
        &shadow,
        &field_ty_align,
        &init_reads,
        &init_writes,
        &zero_memsets,
        &copy_in_init,
        &copy_out_init,
        &calls,
    ) {
        return false;
    }

    // 4. At every `LifetimeStart(slot)`, zero-reset shadow words that receive sub-word stores.
    //    `LifetimeStart` resets all bytes of `slot` to uninitialized (`undef`), so writing `0`
    //    is a valid refinement that lets `SROA + InstCombine` fold `(0 & !mask) | val -> val`
    //    with zero loop-carried dependency on prior iterations.
    for ls_iid in lifetime_starts {
        let next_iid = func.inst_links[ls_iid.index()].next;
        if !next_iid.is_valid() {
            continue;
        }
        for w in 0..num_words {
            if word_has_subword_store[w] {
                let sa = insert_slot_addr_before(func, next_iid, shadow[w]);
                let z = insert_const_zero_before(func, next_iid, word_tys[w]);
                insert_store_before(func, next_iid, sa, z, 8);
            }
        }
    }

    // 5. Rewrite loads from `slot`.
    let mut replace_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for ld in loads {
        let wty = word_tys[ld.word];
        if ld.bytes == 8 && ld.ty == wty {
            let sa = insert_slot_addr_before(func, ld.iid, shadow[ld.word]);
            let (os, ol) = func.push_operands(&[sa.raw(), 8]);
            func.insts[ld.iid.index()].ops_start = os;
            func.insts[ld.iid.index()].ops_len = ol;
            continue;
        }
        let old_res = func.insts[ld.iid.index()].result;
        let sa = insert_slot_addr_before(func, ld.iid, shadow[ld.word]);
        let raw = insert_load_before(func, ld.iid, sa, wty, 8);
        let rep = if ld.bytes == 8 {
            if let Some(op) = same_width_cast_op(wty, ld.ty, 8) {
                insert_unop_before(func, ld.iid, op, ld.ty, raw)
            } else {
                raw
            }
        } else {
            // `wty == TypeId::I64` whenever `word_has_subword_load[w]`.
            let shifted = if ld.sub_off > 0 {
                let sh = insert_const_int_before(func, ld.iid, TypeId::I64, u128::from(ld.sub_off * 8));
                insert_binop_before(func, ld.iid, Opcode::LShr, TypeId::I64, raw, sh)
            } else {
                raw
            };
            if ld.ty == TypeId::F32 {
                let i32v = insert_unop_before(func, ld.iid, Opcode::Trunc, TypeId::I32, shifted);
                insert_unop_before(func, ld.iid, Opcode::Bitcast, TypeId::F32, i32v)
            } else {
                insert_unop_before(func, ld.iid, Opcode::Trunc, ld.ty, shifted)
            }
        };
        replace_map.insert(old_res, rep);
        unlink_inst_clean(func, ld.iid);
    }
    if !replace_map.is_empty() {
        batch_replace_uses(func, &replace_map);
    }

    // 6. Rewrite stores to `slot`.
    for st in stores {
        let wty = word_tys[st.word];
        let val = ValueId::new(func.inst_raw_operands(&func.insts[st.iid.index()])[1]);
        if st.bytes == 8 && st.ty == wty {
            let sa = insert_slot_addr_before(func, st.iid, shadow[st.word]);
            let (os, ol) = func.push_operands(&[sa.raw(), val.raw(), 8]);
            func.insts[st.iid.index()].ops_start = os;
            func.insts[st.iid.index()].ops_len = ol;
            continue;
        }
        let sa = insert_slot_addr_before(func, st.iid, shadow[st.word]);
        if st.bytes == 8 {
            let casted = if let Some(op) = same_width_cast_op(st.ty, wty, 8) {
                insert_unop_before(func, st.iid, op, wty, val)
            } else {
                val
            };
            insert_store_before(func, st.iid, sa, casted, 8);
        } else {
            // Sub-word read-modify-write on `shadow[st.word]: I64`.
            let old = insert_load_before(func, st.iid, sa, TypeId::I64, 8);
            let field_bits = st.bytes * 8;
            let field_mask = (1u64 << field_bits) - 1;
            let keep_mask = !(field_mask << (st.sub_off * 8));
            let mask_c = insert_const_int_before(func, st.iid, TypeId::I64, u128::from(keep_mask));
            let cleared = insert_binop_before(func, st.iid, Opcode::And, TypeId::I64, old, mask_c);
            let int_v = if st.ty == TypeId::F32 {
                insert_unop_before(func, st.iid, Opcode::Bitcast, TypeId::I32, val)
            } else {
                val
            };
            let wide_v = insert_unop_before(func, st.iid, Opcode::ZExt, TypeId::I64, int_v);
            let ins_v = if st.sub_off > 0 {
                let sh = insert_const_int_before(func, st.iid, TypeId::I64, u128::from(st.sub_off * 8));
                insert_binop_before(func, st.iid, Opcode::Shl, TypeId::I64, wide_v, sh)
            } else {
                wide_v
            };
            let merged = insert_binop_before(func, st.iid, Opcode::Or, TypeId::I64, cleared, ins_v);
            insert_store_before(func, st.iid, sa, merged, 8);
        }
        unlink_inst_clean(func, st.iid);
    }

    // 7. Rewrite `Memset`, `Memcpy` copy-ins, and `Memcpy` copy-outs.
    for iid in zero_memsets {
        for w in 0..num_words {
            let sa = insert_slot_addr_before(func, iid, shadow[w]);
            let z = insert_const_zero_before(func, iid, word_tys[w]);
            insert_store_before(func, iid, sa, z, 8);
        }
        unlink_inst_clean(func, iid);
    }
    for cp in copy_ins {
        for idx in 0..cp.count_w {
            let w = cp.start_w + idx;
            let src_k = if idx == 0 {
                cp.peer
            } else {
                let off_c = insert_const_int_before(func, cp.iid, TypeId::I64, (idx * 8) as u128);
                insert_binop_before(func, cp.iid, Opcode::PtrOffset, TypeId::PTR, cp.peer, off_c)
            };
            let src_align = effective_field_align(cp.align, (idx * 8) as u64, 8);
            let val = insert_load_before(func, cp.iid, src_k, word_tys[w], src_align);
            let dst_k = insert_slot_addr_before(func, cp.iid, shadow[w]);
            insert_store_before(func, cp.iid, dst_k, val, 8);
        }
        unlink_inst_clean(func, cp.iid);
    }
    for cp in copy_outs {
        for idx in 0..cp.count_w {
            let w = cp.start_w + idx;
            let sa = insert_slot_addr_before(func, cp.iid, shadow[w]);
            let val = insert_load_before(func, cp.iid, sa, word_tys[w], 8);
            let dst_k = if idx == 0 {
                cp.peer
            } else {
                let off_c = insert_const_int_before(func, cp.iid, TypeId::I64, (idx * 8) as u128);
                insert_binop_before(func, cp.iid, Opcode::PtrOffset, TypeId::PTR, cp.peer, off_c)
            };
            let dst_align = effective_field_align(cp.align, (idx * 8) as u64, 8);
            insert_store_before(func, cp.iid, dst_k, val, dst_align);
        }
        unlink_inst_clean(func, cp.iid);
    }

    // 8. Wrap each escaping call/invoke with pre-call flush and post-call reload.
    let mut unwind_reloads: FxHashSet<BlockId> = FxHashSet::default();
    for (call_iid, may_write) in calls {
        let base_s = insert_slot_addr_before(func, call_iid, slot);
        for w in 0..num_words {
            let sa = insert_slot_addr_before(func, call_iid, shadow[w]);
            let val = insert_load_before(func, call_iid, sa, word_tys[w], 8);
            let dst_k = if w == 0 {
                base_s
            } else {
                let off_c = insert_const_int_before(func, call_iid, TypeId::I64, (w * 8) as u128);
                insert_binop_before(func, call_iid, Opcode::PtrOffset, TypeId::PTR, base_s, off_c)
            };
            insert_store_before(func, call_iid, dst_k, val, effective_field_align(slot_align, (w * 8) as u64, 8));
        }

        if !may_write {
            continue;
        }
        let op = func.insts[call_iid.index()].op;
        if op == Opcode::Call {
            let next_iid = func.inst_links[call_iid.index()].next;
            if next_iid.is_valid() && func.insts[next_iid.index()].op != Opcode::Unreachable {
                let base_r = insert_slot_addr_before(func, next_iid, slot);
                for w in 0..num_words {
                    let src_k = if w == 0 {
                        base_r
                    } else {
                        let off_c = insert_const_int_before(func, next_iid, TypeId::I64, (w * 8) as u128);
                        insert_binop_before(func, next_iid, Opcode::PtrOffset, TypeId::PTR, base_r, off_c)
                    };
                    let val = insert_load_before(
                        func, next_iid, src_k, word_tys[w], effective_field_align(slot_align, (w * 8) as u64, 8),
                    );
                    let sa = insert_slot_addr_before(func, next_iid, shadow[w]);
                    insert_store_before(func, next_iid, sa, val, 8);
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
            for w in 0..num_words {
                let src_k = if w == 0 {
                    base_r
                } else {
                    let off_c = append_const_int(func, reload_bb, TypeId::I64, (w * 8) as u128);
                    append_binop(func, reload_bb, Opcode::PtrOffset, TypeId::PTR, base_r, off_c)
                };
                let val = append_load(
                    func, reload_bb, src_k, word_tys[w], effective_field_align(slot_align, (w * 8) as u64, 8),
                );
                let sa = append_slot_addr(func, reload_bb, shadow[w]);
                append_store(func, reload_bb, sa, val, 8);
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
        for w in 0..num_words {
            let src_k = if w == 0 {
                base_r
            } else {
                let off_c = insert_const_int_before(func, after_lp, TypeId::I64, (w * 8) as u128);
                insert_binop_before(func, after_lp, Opcode::PtrOffset, TypeId::PTR, base_r, off_c)
            };
            let val = insert_load_before(
                func, after_lp, src_k, word_tys[w], effective_field_align(slot_align, (w * 8) as u64, 8),
            );
            let sa = insert_slot_addr_before(func, after_lp, shadow[w]);
            insert_store_before(func, after_lp, sa, val, 8);
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        ICmpPred, InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder, Opcode,
        TypeId, verify_module,
    };
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    use super::promote_word_split_call_slots;
    use crate::passes::heap_opt::HeapOptSummary;
    use crate::passes::{CfgSimplifyPass, DseAdcePass, InstCombinePass, SroaMem2RegPass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn promotes_24b_option_token_slot_with_rare_sret_helper_and_preserves_parity() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);

        // Regular (non-cold) sret helper writing all 24 bytes including non-zero bytes 17..23.
        let helper = mb.declare_function(
            "lex_multiline",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(helper);
            let out = fb.param(0);
            let pos = fb.param(1);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let p1 = fb.ptr_offset(out, c8);
            let p2 = fb.ptr_offset(out, c16);
            let end = fb.add(pos, c8);
            let word2 = fb.const_int(TypeId::I64, 0xAB00_0000_0000_0099);
            fb.store(out, pos, 8);
            fb.store(p1, end, 8);
            fb.store(p2, word2, 8);
            fb.ret(&[]);
            fb.finish();
        }

        let caller = mb.declare_function(
            "lex_step",
            vec![TypeId::I64, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let tag = fb.param(0);
            let pos = fb.param(1);
            let dst = fb.param(2);
            let tok = fb.create_slot(24, 8);
            let entry = fb.create_block();
            let a0 = fb.create_block();
            let a1 = fb.create_block();
            let a2 = fb.create_block();
            let a3 = fb.create_block();
            let rare = fb.create_block();
            let merge = fb.create_block();

            fb.switch_to_block(entry);
            fb.lifetime_start(tok);
            let sp = fb.addr_of_slot(tok);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let sp1 = fb.ptr_offset(sp, c8);
            let sp2 = fb.ptr_offset(sp, c16);
            fb.switch(tag, rare, vec![(0, a0), (1, a1), (2, a2), (3, a3)]);

            for (bb, k, d) in [(a0, 0x20u128, 1u128), (a1, 0x27, 2), (a2, 0x0A, 3), (a3, 0x3D, 4)] {
                fb.switch_to_block(bb);
                let delta = fb.const_int(TypeId::I64, d);
                let end = fb.add(pos, delta);
                let kind = fb.const_int(TypeId::I8, k);
                fb.store(sp, pos, 8);
                fb.store(sp1, end, 8);
                fb.store(sp2, kind, 1);
                fb.jump(merge);
            }

            fb.switch_to_block(rare);
            fb.call(helper, &[sp, pos], TypeId::VOID, None, None);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let sz24 = fb.const_int(TypeId::I64, 24);
            fb.memcpy(dst, sp, sz24, 8, false);
            let w2 = fb.load(sp2, TypeId::I64, 8);
            let k8 = fb.cast(Opcode::Trunc, w2, TypeId::I8);
            let k64 = fb.cast(Opcode::ZExt, k8, TypeId::I64);
            let z = fb.const_int(TypeId::I64, 0);
            let nz = fb.icmp(ICmpPred::Ne, k64, z);
            let res = fb.select(nz, w2, z);
            fb.ret(&[res]);
            fb.finish();
        }

        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let summary = HeapOptSummary::compute(&opt);
        let mut f = opt.defined_func(caller).unwrap().clone();
        assert!(promote_word_split_call_slots(&mut f, &opt, Some(&summary), false));
        *opt.defined_func_mut(caller).unwrap() = f;
        verify_module(&opt).unwrap();

        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();

        // After promotion + SROA + InstCombine, no live Memcpy remains and hot arms write registers.
        let opt_f = opt.defined_func(caller).unwrap();
        let has_live_memcpy = (0..opt_f.blocks.len()).any(|bi| {
            opt_f
                .block_insts(wz_ir::BlockId::from_usize(bi))
                .any(|iid| opt_f.insts[iid.index()].op == Opcode::Memcpy)
        });
        assert!(!has_live_memcpy);

        for tag in 0..=5i64 {
            let mut vm_ref = Interpreter::new(&orig, InterpConfig::default()).with_zero_init_stack_slots(true);
            let mut vm_opt = Interpreter::new(&opt, InterpConfig::default()).with_zero_init_stack_slots(true);
            let p_r = vm_ref.memory_mut().alloc_external(&[0u8; 24], 8, true);
            let p_o = vm_opt.memory_mut().alloc_external(&[0u8; 24], 8, true);
            let r1 = vm_ref
                .run(caller, &[InterpValue::i64(tag), InterpValue::i64(100), InterpValue::Ptr(p_r)])
                .unwrap()
                .status;
            let r2 = vm_opt
                .run(caller, &[InterpValue::i64(tag), InterpValue::i64(100), InterpValue::Ptr(p_o)])
                .unwrap()
                .status;
            assert_eq!(r1, r2, "return mismatch on tag={tag}");
            if let InterpStatus::Returned(vs) = r2 {
                if tag == 5 {
                    assert_eq!(vs[0].as_u64(), Some(0xAB00_0000_0000_0099));
                } else if tag == 0 {
                    assert_eq!(vs[0].as_u64(), Some(0x20));
                }
            }
        }
    }

    #[test]
    fn promotes_24b_slot_with_extern_sret_callee() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let ext_sig = wz_ir::Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Win64)
            .with_param_attrs(vec![wz_ir::ParamAttrs::SRET, wz_ir::ParamAttrs::default()]);
        let ext_helper = mb.declare_extern("ext_lex_ml_string", ext_sig);
        let caller = mb.declare_function(
            "caller_ext_sret",
            vec![TypeId::I64, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(caller);
            let (tag, pos, dst) = (fb.param(0), fb.param(1), fb.param(2));
            let slot = fb.create_slot(24, 8);
            let entry = fb.create_block();
            let arms: [_; 4] = std::array::from_fn(|_| fb.create_block());
            let rare = fb.create_block();
            let merge = fb.create_block();

            fb.switch_to_block(entry);
            fb.lifetime_start(slot);
            let sp = fb.addr_of_slot(slot);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let sp1 = fb.ptr_offset(sp, c8);
            let sp2 = fb.ptr_offset(sp, c16);
            fb.switch(tag, rare, vec![(0, arms[0]), (1, arms[1]), (2, arms[2]), (3, arms[3])]);

            for (i, &arm) in arms.iter().enumerate() {
                fb.switch_to_block(arm);
                let end = fb.const_int(TypeId::I64, (i + 1) as u128);
                let end_pos = fb.add(pos, end);
                let kind = fb.const_int(TypeId::I8, (0x20 + i) as u128);
                fb.store(sp, pos, 8);
                fb.store(sp1, end_pos, 8);
                fb.store(sp2, kind, 1);
                fb.jump(merge);
            }

            fb.switch_to_block(rare);
            fb.call(ext_helper, &[sp, pos], TypeId::VOID, None, None);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let sz24 = fb.const_int(TypeId::I64, 24);
            fb.memcpy(dst, sp, sz24, 8, false);
            let w2 = fb.load(sp2, TypeId::I64, 8);
            fb.ret(&[w2]);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let summary = HeapOptSummary::compute(&m);
        let mut f = m.defined_func(caller).unwrap().clone();
        assert!(promote_word_split_call_slots(&mut f, &m, Some(&summary), false));
        *m.defined_func_mut(caller).unwrap() = f;
        verify_module(&m).unwrap();
    }

    #[test]
    fn promotes_24b_slot_with_defined_sret_callee_when_module_functions_taken() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let def_sig = wz_ir::Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Win64)
            .with_param_attrs(vec![wz_ir::ParamAttrs::SRET, wz_ir::ParamAttrs::default()]);
        let def_helper = mb.declare_function_sig("def_lex_ml_string", def_sig);
        {
            let mut fb = mb.build_function(def_helper);
            let (out_p, pos) = (fb.param(0), fb.param(1));
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let end = fb.add(pos, c1);
            let tag = fb.const_int(TypeId::I8, 0x55);
            let p1 = fb.ptr_offset(out_p, c8);
            let p2 = fb.ptr_offset(out_p, c16);
            fb.store(out_p, pos, 8);
            fb.store(p1, end, 8);
            fb.store(p2, tag, 1);
            fb.ret(&[]);
            fb.finish();
        }
        let caller = mb.declare_function(
            "caller_def_sret_parallel",
            vec![TypeId::I64, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        {
            let mut fb = mb.build_function(caller);
            let (tag, pos, dst) = (fb.param(0), fb.param(1), fb.param(2));
            let slot = fb.create_slot(24, 8);
            let entry = fb.create_block();
            let arms: [_; 4] = std::array::from_fn(|_| fb.create_block());
            let rare = fb.create_block();
            let merge = fb.create_block();

            fb.switch_to_block(entry);
            fb.lifetime_start(slot);
            let sp = fb.addr_of_slot(slot);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c16 = fb.const_int(TypeId::I64, 16);
            let sp1 = fb.ptr_offset(sp, c8);
            let sp2 = fb.ptr_offset(sp, c16);
            fb.switch(tag, rare, vec![(0, arms[0]), (1, arms[1]), (2, arms[2]), (3, arms[3])]);

            for (i, &arm) in arms.iter().enumerate() {
                fb.switch_to_block(arm);
                let end = fb.const_int(TypeId::I64, (i + 1) as u128);
                let end_pos = fb.add(pos, end);
                let kind = fb.const_int(TypeId::I8, (0x20 + i) as u128);
                fb.store(sp, pos, 8);
                fb.store(sp1, end_pos, 8);
                fb.store(sp2, kind, 1);
                fb.jump(merge);
            }

            fb.switch_to_block(rare);
            fb.call(def_helper, &[sp, pos], TypeId::VOID, None, None);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let sz24 = fb.const_int(TypeId::I64, 24);
            fb.memcpy(dst, sp, sz24, 8, false);
            let w2 = fb.load(sp2, TypeId::I64, 8);
            fb.ret(&[w2]);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let summary = HeapOptSummary::compute(&m);
        // Simulate `run_function_passes_parallel` emptying `module.functions` while workers run.
        let mut funcs = std::mem::take(&mut m.functions);
        let caller_f = funcs.iter_mut().find(|f| f.id == caller).unwrap();
        assert!(
            promote_word_split_call_slots(caller_f, &m, Some(&summary), false),
            "defined sret callee must still promote when module.functions is taken in parallel"
        );
        m.functions = funcs;
        verify_module(&m).unwrap();
    }
}
