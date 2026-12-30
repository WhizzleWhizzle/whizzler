//! Cross-block `sret`, staging-slot, and moved by-value argument `Memcpy` elision.
//!
//! Complements `sroa.rs`'s single-block forwarders by eliminating redundant copies of
//! large Rust aggregates (`Option<T>`, `Result<T, E>`, `Poll<T>`, by-value struct moves):
//! 1. **Moved by-value argument forwarding**: `Memcpy(arg_slot, src_slot, N); Call(arg_slot)`
//!    -> `Call(src_slot)` when `src_slot` is dead after the copy (and loop-safe).
//! 2. **Cross-block `sret` forwarding with field reads**:
//!    `Call/Invoke(sret=&tmp) -> Load(&tmp + off) -> Memcpy(caller_sret, &tmp, N)`
//!    -> write directly into `caller_sret`, read fields from `caller_sret`, delete `Memcpy`.
//! 3. **Cross-block `NoEscape` staging-slot forwarding**:
//!    `Memcpy(tmp, src_slot, N)` dominating `Load(&tmp + off)` / `Memcpy(dst, &tmp, N)`
//!    when `src_slot` is never mutated after the copy and `dst` does not alias `src_slot`.

#[path = "sroa_sparse_copy.rs"]
mod sparse_copy;

use std::collections::VecDeque;

use super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::forget_alias_scopes_through;

/// Returns `true` if `start` can reach `target` along at least one CFG edge.
fn cfg_can_reach(func: &Function, cfg: &CfgInfo, start: BlockId, target: BlockId) -> bool {
    let n = func.blocks.len();
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    for &succ in cfg.succs(start) {
        if succ == target {
            return true;
        }
        if succ.index() < n && !visited[succ.index()] {
            visited[succ.index()] = true;
            queue.push_back(succ);
        }
    }
    while let Some(bb) = queue.pop_front() {
        for &succ in cfg.succs(bb) {
            if succ == target {
                return true;
            }
            if succ.index() < n && !visited[succ.index()] {
                visited[succ.index()] = true;
                queue.push_back(succ);
            }
        }
    }
    false
}

/// Returns `true` if any block reachable from `start` (including `start`) ends in `Return`.
fn cfg_reaches_ret(func: &Function, cfg: &CfgInfo, start: BlockId) -> bool {
    let n = func.blocks.len();
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    if start.index() >= n {
        return true;
    }
    visited[start.index()] = true;
    queue.push_back(start);
    while let Some(bb) = queue.pop_front() {
        let last = func.blocks[bb.index()].last_inst;
        if last.is_valid() && func.insts[last.index()].op == Opcode::Return {
            return true;
        }
        for &succ in cfg.succs(bb) {
            if succ.index() < n && !visited[succ.index()] {
                visited[succ.index()] = true;
                queue.push_back(succ);
            }
        }
    }
    false
}

/// Returns `true` if `from` can reach any block in `targets` along `>= 1` CFG edges
/// without passing through `stop_bb`.
fn cfg_can_reach_any_avoiding(
    func: &Function,
    cfg: &CfgInfo,
    from: BlockId,
    targets: &FxHashSet<BlockId>,
    stop_bb: BlockId,
) -> bool {
    let n = func.blocks.len();
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    for &succ in cfg.succs(from) {
        if succ == stop_bb {
            continue;
        }
        if targets.contains(&succ) {
            return true;
        }
        if succ.index() < n && !visited[succ.index()] {
            visited[succ.index()] = true;
            queue.push_back(succ);
        }
    }
    while let Some(bb) = queue.pop_front() {
        for &succ in cfg.succs(bb) {
            if succ == stop_bb {
                continue;
            }
            if targets.contains(&succ) {
                return true;
            }
            if succ.index() < n && !visited[succ.index()] {
                visited[succ.index()] = true;
                queue.push_back(succ);
            }
        }
    }
    false
}

/// Unlinks all `LifetimeStart` / `LifetimeEnd` markers for any slot in `slots` so
/// `StackColoringPass` never reuses a slot's stack space after its live range is extended.
fn strip_slot_lifetimes(func: &mut Function, slots: &[SlotId]) {
    if slots.is_empty() {
        return;
    }
    let mut dead = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
                && let Some(&raw) = func.inst_raw_operands(&inst).first()
                && slots.contains(&SlotId::new(raw))
            {
                dead.push(iid);
            }
        }
    }
    if !dead.is_empty() {
        batch_unlink_insts_clean(func, &dead);
    }
}

/// 1. Forwards moved-from local slots directly into by-value call arguments:
///    `Memcpy(arg_slot, src_slot, size); ...; Call/Invoke(..., arg_slot, ...)`
///    -> `Call/Invoke(..., src_slot, ...)` when `arg_slot` has no other uses and
///    `src_slot` is a `NoEscape` local slot dead after the copy (and loop-safe).
pub(super) fn forward_byval_moved_arg_slots(
    func: &mut Function,
    module: Option<&Module>,
    analyses: &mut FunctionAnalysisCache,
    live_insts: &[InstId],
    escapes: &[EscapeKind],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    base_dq: &[bool],
) -> bool {
    let num_slots = func.slots.len();
    let num_vals = func.values.len();
    if num_slots < 2 || func.aux_calls.is_empty() {
        return false;
    }

    let mut val_exact_slot: Vec<Option<SlotId>> = vec![None; num_vals];
    let mut arg_dq = vec![false; num_slots];
    for (si, slot) in func.slots.iter().enumerate() {
        if slot.size == 0 || slot.scalable {
            arg_dq[si] = true;
        }
    }
    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::AddrOfSlot
            && inst.result.is_valid()
            && inst.result.index() < num_vals
            && let Some(&raw) = func.inst_raw_operands(&inst).first()
        {
            let s = SlotId::new(raw);
            if s.index() < num_slots {
                val_exact_slot[inst.result.index()] = Some(s);
            }
        }
    }

    // Track single full-slot Memcpy writes into candidate `arg_slot`s and single non-sret
    // Call/Invoke uses, plus every live non-lifetime instruction referencing any `NoEscape` slot.
    let mut arg_memcpy: Vec<Vec<(InstId, ValueId)>> = vec![Vec::new(); num_slots];
    let mut arg_call: Vec<Vec<(InstId, usize)>> = vec![Vec::new(); num_slots];
    let mut slot_uses: Vec<Vec<InstId>> = vec![Vec::new(); num_slots];
    let mut slot_lifetime_starts: Vec<Vec<InstId>> = vec![Vec::new(); num_slots];

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot => {}
            Opcode::LifetimeStart => {
                if let Some(&raw) = ops.first() {
                    let s = SlotId::new(raw);
                    if s.index() < num_slots {
                        slot_lifetime_starts[s.index()].push(iid);
                    }
                }
            }
            Opcode::LifetimeEnd => {}
            Opcode::Memcpy if ops.len() >= 4 => {
                let dst = ValueId::new(ops[0]);
                let src = ValueId::new(ops[1]);
                let len_v = ValueId::new(ops[2]);
                if let Some(info) = ptr_map.get(&dst) {
                    slot_uses[info.slot.index()].push(iid);
                }
                if let Some(info) = ptr_map.get(&src) {
                    slot_uses[info.slot.index()].push(iid);
                }
                if let Some(info) = ptr_map.get(&len_v) {
                    slot_uses[info.slot.index()].push(iid);
                    arg_dq[info.slot.index()] = true;
                }
                if let Some(s) = val_exact_slot.get(src.index()).copied().flatten() {
                    arg_dq[s.index()] = true;
                }
                if let Some(s) = val_exact_slot.get(dst.index()).copied().flatten() {
                    if !inst.flags.contains(InstFlags::VOLATILE)
                        && const_int_of(func, len_v)
                            .and_then(|(lb, _)| u32::try_from(lb).ok())
                            == Some(func.slots[s.index()].size)
                    {
                        arg_memcpy[s.index()].push((iid, src));
                    } else {
                        arg_dq[s.index()] = true;
                    }
                }
            }
            Opcode::Call | Opcode::Invoke => {
                let arg_start = if inst.op == Opcode::Invoke { 2 } else { 0 };
                let args = ops.get(arg_start..).unwrap_or(&[]);
                let cd = func.aux_calls.get(inst.aux as usize);
                let sret_idx_opt = cd.and_then(|c| match c.target {
                    CallTarget::Direct(callee) => {
                        let sig = if callee == func.id {
                            Some(&func.sig)
                        } else {
                            analyses
                                .func_sigs()
                                .and_then(|sigs| sigs.get(&callee))
                                .or_else(|| module.and_then(|m| m.func_signature(callee)))
                        };
                        sig.and_then(|s| s.sret_index())
                    }
                    CallTarget::Indirect(_) => None,
                });
                for (arg_idx, &raw) in args.iter().enumerate() {
                    let v = ValueId::new(raw);
                    if let Some(info) = ptr_map.get(&v) {
                        slot_uses[info.slot.index()].push(iid);
                    }
                    if v.is_valid()
                        && let Some(s) = val_exact_slot.get(v.index()).copied().flatten()
                    {
                        if sret_idx_opt == Some(arg_idx) {
                            arg_dq[s.index()] = true;
                        } else {
                            arg_call[s.index()].push((iid, arg_idx));
                        }
                    }
                }
                if let Some(tok) = cd.and_then(|c| c.funclet) {
                    if let Some(info) = ptr_map.get(&tok) {
                        slot_uses[info.slot.index()].push(iid);
                    }
                    if let Some(s) = val_exact_slot.get(tok.index()).copied().flatten() {
                        arg_dq[s.index()] = true;
                    }
                }
            }
            _ => {
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(info) = ptr_map.get(&v) {
                        slot_uses[info.slot.index()].push(iid);
                    }
                    if let Some(s) = val_exact_slot.get(v.index()).copied().flatten() {
                        arg_dq[s.index()] = true;
                    }
                });
            }
        }
    }

    let mut cands: Vec<(SlotId, SlotId, InstId, InstId, usize)> = Vec::new();
    for si in 0..num_slots {
        if arg_dq[si] || arg_memcpy[si].len() != 1 || arg_call[si].len() != 1 {
            continue;
        }
        let arg_slot = SlotId::from_usize(si);
        let (mc_iid, src_v) = arg_memcpy[si][0];
        let (call_iid, arg_idx) = arg_call[si][0];
        let Some(&src_info) = ptr_map.get(&src_v) else {
            continue;
        };
        if src_info.offset != 0 || src_info.slot == arg_slot {
            continue;
        }
        let src_slot = src_info.slot;
        if base_dq.get(src_slot.index()).copied().unwrap_or(true)
            || escapes.get(src_slot.index()).copied() != Some(EscapeKind::NoEscape)
            || func.slots[src_slot.index()].scalable
            || func.slots[src_slot.index()].size < func.slots[si].size
        {
            continue;
        }
        let mc_bb = func.inst_links[mc_iid.index()].block;
        let call_bb = func.inst_links[call_iid.index()].block;
        if mc_bb != call_bb {
            continue;
        }
        cands.push((arg_slot, src_slot, mc_iid, call_iid, arg_idx));
    }
    if cands.is_empty() {
        return false;
    }

    let cfg = analyses.cfg(func);
    let mut block_pos_cache: FxHashMap<BlockId, FxHashMap<InstId, usize>> = FxHashMap::default();
    let mut bb_in_cycle_cache: FxHashMap<BlockId, bool> = FxHashMap::default();
    let mut touched_slots: FxHashSet<SlotId> = FxHashSet::default();
    let mut applied: Vec<(SlotId, SlotId, InstId, InstId, usize)> = Vec::new();

    for (arg_slot, src_slot, mc_iid, call_iid, arg_idx) in cands {
        if touched_slots.contains(&arg_slot) || touched_slots.contains(&src_slot) {
            continue;
        }
        let bb = func.inst_links[call_iid.index()].block;
        let pos_map = block_pos_cache.entry(bb).or_insert_with(|| {
            func.block_insts(bb)
                .enumerate()
                .map(|(i, id)| (id, i))
                .collect()
        });
        let (Some(&mc_pos), Some(&call_pos)) = (pos_map.get(&mc_iid), pos_map.get(&call_iid))
        else {
            continue;
        };
        if mc_pos >= call_pos {
            continue;
        }
        // Every non-lifetime use of `src_slot` must be in `bb` strictly before `mc_iid`
        // (except `mc_iid` itself). This guarantees `src_slot` is dead after `mc_iid`,
        // untouched between `mc_iid` and `call_iid`, and not passed as another arg to `call_iid`.
        let mut first_src_use_pos = usize::MAX;
        let mut src_dead_after = true;
        for &u_iid in &slot_uses[src_slot.index()] {
            if u_iid == mc_iid {
                continue;
            }
            if func.inst_links[u_iid.index()].block != bb {
                src_dead_after = false;
                break;
            }
            let Some(&u_pos) = pos_map.get(&u_iid) else {
                src_dead_after = false;
                break;
            };
            if u_pos >= mc_pos {
                src_dead_after = false;
                break;
            }
            if u_pos < first_src_use_pos {
                first_src_use_pos = u_pos;
            }
        }
        if !src_dead_after {
            continue;
        }
        // Also ensure no LifetimeStart/End of `src_slot` occurs between `mc_pos` and `call_pos`,
        // and if `bb` can loop back to itself, require a `LifetimeStart(src_slot)` in `bb`
        // strictly before `first_src_use_pos` so each iteration owns a fresh slot lifetime.
        let in_cycle = *bb_in_cycle_cache
            .entry(bb)
            .or_insert_with(|| cfg_can_reach(func, cfg, bb, bb));
        if in_cycle {
            let has_fresh_start = slot_lifetime_starts[src_slot.index()].iter().any(|&ls| {
                func.inst_links[ls.index()].block == bb
                    && pos_map.get(&ls).is_some_and(|&p| p < first_src_use_pos)
            });
            if !has_fresh_start {
                continue;
            }
        }

        touched_slots.insert(arg_slot);
        touched_slots.insert(src_slot);
        applied.push((arg_slot, src_slot, mc_iid, call_iid, arg_idx));
    }

    if applied.is_empty() {
        return false;
    }

    let mut dead = Vec::with_capacity(applied.len());
    let mut strip_slots = Vec::with_capacity(applied.len() * 2);
    for (arg_slot, src_slot, mc_iid, call_iid, arg_idx) in applied {
        let req_align = func.slots[arg_slot.index()].align.max(1);
        func.slots[src_slot.index()].align = func.slots[src_slot.index()].align.max(req_align);
        func.slots[src_slot.index()].addr_taken = true;
        let new_arg = insert_addr_of_slot_before(func, call_iid, src_slot);
        let call_inst = func.insts[call_iid.index()];
        let arg_start = if call_inst.op == Opcode::Invoke { 2 } else { 0 };
        let (pool_start, pool_len) = operand_pool_span(func, &call_inst);
        let pos = arg_start + arg_idx;
        if pos < pool_len {
            func.operand_pool[pool_start + pos] = new_arg.raw();
        }
        dead.push(mc_iid);
        strip_slots.push(src_slot);
        strip_slots.push(arg_slot);
    }
    batch_unlink_insts_clean(func, &dead);
    strip_slot_lifetimes(func, &strip_slots);
    true
}

/// 2. Cross-block `sret` forwarding with field/discriminant reads:
///    `Call/Invoke(sret=&tmp) -> Load(&tmp + off) -> Memcpy(caller_sret, &tmp, N)`
///    Redirects `Call/Invoke` and all `Load`s directly to `caller_sret` and deletes the copies.
pub(super) fn forward_cross_block_sret_slots(
    func: &mut Function,
    module: Option<&Module>,
    analyses: &mut FunctionAnalysisCache,
    live_insts: &[InstId],
) -> bool {
    let Some(caller_sret_val) = func
        .sig
        .sret_index()
        .and_then(|idx| func.params.get(idx).copied())
    else {
        return false;
    };
    let num_slots = func.slots.len();
    let num_vals = func.values.len();
    if num_slots == 0 || func.aux_calls.is_empty() {
        return false;
    }

    // Trace all `PtrOffset`/`Bitcast` values derived from `caller_sret_val` and verify
    // `caller_sret` is write-only (never read, never escapes, never feeds Phi/Select).
    let mut is_sret_derived = vec![false; num_vals];
    is_sret_derived[caller_sret_val.index()] = true;
    let mut sret_write_insts: Vec<InstId> = Vec::new();
    let mut sret_safe = true;

    // Also trace exact `(slot, const_off)` for every slot (including non-NoEscape `sret` temps).
    let mut val_slot_off: Vec<Option<(SlotId, i128)>> = vec![None; num_vals];
    let mut slot_addrs: Vec<Vec<InstId>> = vec![Vec::new(); num_slots];
    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::AddrOfSlot
            && inst.result.is_valid()
            && inst.result.index() < num_vals
            && let Some(&raw) = func.inst_raw_operands(&inst).first()
        {
            let s = SlotId::new(raw);
            if s.index() < num_slots {
                val_slot_off[inst.result.index()] = Some((s, 0));
                slot_addrs[s.index()].push(iid);
            }
        }
    }
    // Fixed-point propagate PtrOffset/Bitcast for `sret_derived` and `val_slot_off` (bounded).
    for _ in 0..4 {
        let mut prog = false;
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() || inst.result.index() >= num_vals {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if inst.op == Opcode::PtrOffset && ops.len() >= 2 {
                let base = ValueId::new(ops[0]);
                if base.is_valid() && base.index() < num_vals {
                    if is_sret_derived[base.index()] && !is_sret_derived[inst.result.index()] {
                        is_sret_derived[inst.result.index()] = true;
                        prog = true;
                    }
                    if val_slot_off[inst.result.index()].is_none()
                        && let Some((s, boff)) = val_slot_off[base.index()]
                        && let Some((cb, cw)) = const_int_of(func, ValueId::new(ops[1]))
                    {
                        let off = boff.saturating_add(sign_extend_bits(cb, cw));
                        val_slot_off[inst.result.index()] = Some((s, off));
                        prog = true;
                    }
                }
            } else if inst.op == Opcode::Bitcast
                && !ops.is_empty()
                && func.value_type(inst.result) == Some(TypeId::PTR)
            {
                let base = ValueId::new(ops[0]);
                if base.is_valid() && base.index() < num_vals {
                    if is_sret_derived[base.index()] && !is_sret_derived[inst.result.index()] {
                        is_sret_derived[inst.result.index()] = true;
                        prog = true;
                    }
                    if val_slot_off[inst.result.index()].is_none()
                        && let Some(so) = val_slot_off[base.index()]
                    {
                        val_slot_off[inst.result.index()] = Some(so);
                        prog = true;
                    }
                }
            }
        }
        if !prog {
            break;
        }
    }

    let mut slot_dq = vec![false; num_slots];
    for (si, slot) in func.slots.iter().enumerate() {
        if slot.size == 0 || slot.scalable {
            slot_dq[si] = true;
        }
    }
    let mut slot_calls: Vec<Vec<(InstId, usize)>> = vec![Vec::new(); num_slots];
    let mut slot_loads: Vec<Vec<InstId>> = vec![Vec::new(); num_slots];
    let mut slot_memcpys: Vec<Vec<(InstId, u32)>> = vec![Vec::new(); num_slots];

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
            Opcode::PtrOffset | Opcode::Bitcast => {
                // Disqualify slot if derived pointer couldn't be traced (e.g. dynamic offset),
                // and mark `sret_safe = false` if a sret-derived pointer escapes into non-ptr/untracked result.
                if let Some(&raw) = ops.first() {
                    let base = ValueId::new(raw);
                    if base.is_valid() && base.index() < num_vals {
                        if is_sret_derived[base.index()]
                            && (!inst.result.is_valid()
                                || inst.result.index() >= num_vals
                                || !is_sret_derived[inst.result.index()])
                        {
                            sret_safe = false;
                        }
                        if let Some((s, _)) = val_slot_off[base.index()]
                            && (!inst.result.is_valid()
                                || inst.result.index() >= num_vals
                                || val_slot_off[inst.result.index()].is_none())
                        {
                            slot_dq[s.index()] = true;
                        }
                    }
                }
                if inst.op == Opcode::PtrOffset
                    && ops.len() >= 2
                    && is_sret_derived
                        .get(ValueId::new(ops[1]).index())
                        .copied()
                        .unwrap_or(false)
                {
                    sret_safe = false;
                }
            }
            Opcode::Load if !ops.is_empty() => {
                let p = ValueId::new(ops[0]);
                if is_sret_derived.get(p.index()).copied().unwrap_or(false) {
                    sret_safe = false;
                }
                if let Some((s, off)) = val_slot_off.get(p.index()).copied().flatten() {
                    if !inst.flags.contains(InstFlags::VOLATILE)
                        && off >= 0
                        && (off as u128) < u128::from(func.slots[s.index()].size)
                    {
                        slot_loads[s.index()].push(iid);
                    } else {
                        slot_dq[s.index()] = true;
                    }
                }
            }
            Opcode::Store if ops.len() >= 2 => {
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if is_sret_derived.get(val.index()).copied().unwrap_or(false) {
                    sret_safe = false;
                }
                if is_sret_derived.get(dst.index()).copied().unwrap_or(false) {
                    sret_write_insts.push(iid);
                }
                if let Some((s, _)) = val_slot_off.get(dst.index()).copied().flatten() {
                    slot_dq[s.index()] = true;
                }
                if let Some((s, _)) = val_slot_off.get(val.index()).copied().flatten() {
                    slot_dq[s.index()] = true;
                }
            }
            Opcode::Memset if ops.len() >= 3 => {
                let dst = ValueId::new(ops[0]);
                if is_sret_derived.get(dst.index()).copied().unwrap_or(false) {
                    sret_write_insts.push(iid);
                }
                for_each_inst_value_use(func, &inst, |v| {
                    if v != dst && is_sret_derived.get(v.index()).copied().unwrap_or(false) {
                        sret_safe = false;
                    }
                    if let Some((s, _)) = val_slot_off.get(v.index()).copied().flatten() {
                        slot_dq[s.index()] = true;
                    }
                });
            }
            Opcode::Memcpy if ops.len() >= 4 => {
                let dst = ValueId::new(ops[0]);
                let src = ValueId::new(ops[1]);
                let len_v = ValueId::new(ops[2]);
                let align = ops[3].max(1);
                if is_sret_derived.get(src.index()).copied().unwrap_or(false)
                    || is_sret_derived.get(len_v.index()).copied().unwrap_or(false)
                {
                    sret_safe = false;
                }
                if is_sret_derived.get(dst.index()).copied().unwrap_or(false) {
                    sret_write_insts.push(iid);
                }
                if let Some((s, _)) = val_slot_off.get(dst.index()).copied().flatten() {
                    slot_dq[s.index()] = true;
                }
                if let Some((s, _)) = val_slot_off.get(len_v.index()).copied().flatten() {
                    slot_dq[s.index()] = true;
                }
                if let Some((s, off)) = val_slot_off.get(src.index()).copied().flatten() {
                    if !inst.flags.contains(InstFlags::VOLATILE)
                        && off == 0
                        && dst == caller_sret_val
                        && const_int_of(func, len_v)
                            .and_then(|(lb, _)| u32::try_from(lb).ok())
                            == Some(func.slots[s.index()].size)
                    {
                        slot_memcpys[s.index()].push((iid, align));
                    } else {
                        slot_dq[s.index()] = true;
                    }
                }
            }
            Opcode::Call | Opcode::Invoke => {
                let arg_start = if inst.op == Opcode::Invoke { 2 } else { 0 };
                let args = ops.get(arg_start..).unwrap_or(&[]);
                let cd = func.aux_calls.get(inst.aux as usize);
                let sret_idx_opt = cd.and_then(|c| match c.target {
                    CallTarget::Direct(callee) => {
                        let sig = if callee == func.id {
                            Some(&func.sig)
                        } else {
                            analyses
                                .func_sigs()
                                .and_then(|sigs| sigs.get(&callee))
                                .or_else(|| module.and_then(|m| m.func_signature(callee)))
                        };
                        sig.and_then(|s| s.sret_index())
                    }
                    CallTarget::Indirect(_) => None,
                });
                if let Some(tok) = cd.and_then(|c| c.funclet) {
                    if is_sret_derived.get(tok.index()).copied().unwrap_or(false) {
                        sret_safe = false;
                    }
                    if let Some((s, _)) = val_slot_off.get(tok.index()).copied().flatten() {
                        slot_dq[s.index()] = true;
                    }
                }
                for (arg_idx, &raw) in args.iter().enumerate() {
                    let v = ValueId::new(raw);
                    if is_sret_derived.get(v.index()).copied().unwrap_or(false) {
                        if sret_idx_opt == Some(arg_idx) {
                            sret_write_insts.push(iid);
                        } else {
                            sret_safe = false;
                        }
                    }
                    if let Some((s, off)) = val_slot_off.get(v.index()).copied().flatten() {
                        if sret_idx_opt == Some(arg_idx) && off == 0 {
                            slot_calls[s.index()].push((iid, arg_idx));
                        } else {
                            slot_dq[s.index()] = true;
                        }
                    }
                }
            }
            _ => {
                for_each_inst_value_use(func, &inst, |v| {
                    if is_sret_derived.get(v.index()).copied().unwrap_or(false) {
                        sret_safe = false;
                    }
                    if let Some((s, _)) = val_slot_off.get(v.index()).copied().flatten() {
                        slot_dq[s.index()] = true;
                    }
                });
            }
        }
    }

    if !sret_safe {
        return false;
    }

    let mut cands: Vec<SlotId> = Vec::new();
    for si in 0..num_slots {
        if slot_dq[si] || slot_calls[si].len() != 1 || slot_memcpys[si].is_empty() {
            continue;
        }
        let req_align = func.slots[si].align.max(1);
        if slot_memcpys[si].iter().any(|&(_, a)| a < req_align) {
            continue;
        }
        cands.push(SlotId::from_usize(si));
    }
    if cands.is_empty() {
        return false;
    }

    // Only apply at most one candidate per pass (so multiple writes to `caller_sret` cannot
    // interfere with each other; `sroa.rs`'s 4-round loop handles chains automatically).
    let mut block_pos_cache: FxHashMap<BlockId, FxHashMap<InstId, usize>> = FxHashMap::default();
    let mut chosen: Option<SlotId> = None;

    for tmp_slot in cands {
        let si = tmp_slot.index();
        let (call_iid, _) = slot_calls[si][0];
        let call_inst = func.insts[call_iid.index()];
        let call_bb = func.inst_links[call_iid.index()].block;
        // `caller_sret_val` must not appear in any operand of `call_iid`.
        let call_ops = func.inst_raw_operands(&call_inst);
        let arg_start = if call_inst.op == Opcode::Invoke { 2 } else { 0 };
        if call_ops
            .get(arg_start..)
            .unwrap_or(&[])
            .iter()
            .any(|&w| is_sret_derived.get(ValueId::new(w).index()).copied().unwrap_or(false))
        {
            continue;
        }
        let dom_root = if call_inst.op == Opcode::Invoke {
            if call_ops.len() < 2 {
                continue;
            }
            let normal_bb = BlockId::new(call_ops[0]);
            let unwind_bb = BlockId::new(call_ops[1]);
            let cfg = analyses.cfg(func);
            if !normal_bb.is_valid()
                || !unwind_bb.is_valid()
                || normal_bb == call_bb
                || normal_bb == unwind_bb
                || cfg.preds(normal_bb) != [call_bb]
                || cfg_reaches_ret(func, cfg, unwind_bb)
            {
                continue;
            }
            normal_bb
        } else {
            call_bb
        };

        let mc_set: FxHashSet<InstId> = slot_memcpys[si].iter().map(|&(m, _)| m).collect();
        let mut use_bbs: FxHashSet<BlockId> = FxHashSet::default();
        let mut last_use_pos_in_bb: FxHashMap<BlockId, usize> = FxHashMap::default();
        let mut all_dominated = true;

        let call_pos = *block_pos_cache
            .entry(call_bb)
            .or_insert_with(|| {
                func.block_insts(call_bb)
                    .enumerate()
                    .map(|(i, id)| (id, i))
                    .collect()
            })
            .get(&call_iid)
            .unwrap_or(&usize::MAX);

        {
            let dom = analyses.dom_tree(func);
            for &u_iid in slot_loads[si]
                .iter()
                .chain(slot_memcpys[si].iter().map(|(m, _)| m))
            {
                let u_bb = func.inst_links[u_iid.index()].block;
                let u_pos = *block_pos_cache
                    .entry(u_bb)
                    .or_insert_with(|| {
                        func.block_insts(u_bb)
                            .enumerate()
                            .map(|(i, id)| (id, i))
                            .collect()
                    })
                    .get(&u_iid)
                    .unwrap_or(&0);
                if u_bb == call_bb {
                    if call_inst.op == Opcode::Invoke || u_pos <= call_pos {
                        all_dominated = false;
                        break;
                    }
                } else if !dom.dominates(dom_root, u_bb) {
                    all_dominated = false;
                    break;
                }
                use_bbs.insert(u_bb);
                last_use_pos_in_bb
                    .entry(u_bb)
                    .and_modify(|p| *p = (*p).max(u_pos))
                    .or_insert(u_pos);
            }
        }
        if !all_dominated {
            continue;
        }

        // Verify every non-`mc_iid` write to `caller_sret` is strictly dominated by `call_iid`
        // (so `call_iid` never clobbers an earlier initialization of `caller_sret` on paths
        // that skip `mc_iid`), cannot loop back to `call_bb`, and cannot execute before any use.
        let mut conflict = false;
        let has_other_use_bb = use_bbs.iter().any(|&b| b != call_bb);
        {
            let dom = analyses.dom_tree(func);
            for &w_iid in &sret_write_insts {
                if mc_set.contains(&w_iid) {
                    continue;
                }
                let w_bb = func.inst_links[w_iid.index()].block;
                let w_pos = *block_pos_cache
                    .entry(w_bb)
                    .or_insert_with(|| {
                        func.block_insts(w_bb)
                            .enumerate()
                            .map(|(i, id)| (id, i))
                            .collect()
                    })
                    .get(&w_iid)
                    .unwrap_or(&0);
                if w_bb == call_bb {
                    if call_inst.op == Opcode::Invoke
                        || w_pos <= call_pos
                        || last_use_pos_in_bb.get(&call_bb).is_some_and(|&lu| w_pos < lu)
                        || has_other_use_bb
                    {
                        conflict = true;
                        break;
                    }
                } else if !dom.dominates(dom_root, w_bb) {
                    conflict = true;
                    break;
                }
            }
        }
        if conflict {
            continue;
        }
        let cfg = analyses.cfg(func);
        for &w_iid in &sret_write_insts {
            if mc_set.contains(&w_iid) {
                continue;
            }
            let w_bb = func.inst_links[w_iid.index()].block;
            if w_bb == call_bb {
                continue;
            }
            let w_pos = block_pos_cache[&w_bb].get(&w_iid).copied().unwrap_or(0);
            if last_use_pos_in_bb.get(&w_bb).is_some_and(|&lu| w_pos < lu)
                || cfg_can_reach(func, cfg, w_bb, call_bb)
                || cfg_can_reach_any_avoiding(func, cfg, w_bb, &use_bbs, call_bb)
            {
                conflict = true;
                break;
            }
        }
        if conflict {
            continue;
        }
        chosen = Some(tmp_slot);
        break;
    }

    let Some(tmp_slot) = chosen else {
        return false;
    };
    let si = tmp_slot.index();
    let dead_mc: Vec<InstId> = slot_memcpys[si].iter().map(|&(m, _)| m).collect();
    batch_unlink_insts_clean(func, &dead_mc);

    let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_addrs: Vec<InstId> = Vec::new();
    for &addr_iid in &slot_addrs[si] {
        let res = func.insts[addr_iid.index()].result;
        if res.is_valid() {
            replacements.insert(res, caller_sret_val);
        }
        dead_addrs.push(addr_iid);
    }
    if !replacements.is_empty() {
        forget_alias_scopes_through(func, replacements.keys().copied());
        batch_replace_uses(func, &replacements);
    }
    batch_unlink_insts_clean(func, &dead_addrs);
    strip_slot_lifetimes(func, &[tmp_slot]);
    true
}

/// 3. Cross-block single-write `NoEscape` staging-slot `Memcpy` forwarding:
///    `Memcpy(tmp, src_slot, size)` dominating `Load(tmp + off)` / `Memcpy(dst, tmp, size)`
///    when `src_slot` is `NoEscape`, never modified after `w_iid`, and `dst` is `NoAlias`.
pub(super) fn forward_cross_block_staging_memcpys(
    func: &mut Function,
    analyses: &mut FunctionAnalysisCache,
    live_insts: &[InstId],
    escapes: &[EscapeKind],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    base_dq: &[bool],
) -> bool {
    let num_slots = func.slots.len();
    if num_slots < 2 {
        return sparse_copy::forward_same_block_small_memcpy_to_load(
            func, live_insts, escapes, ptr_map, base_dq,
        ) || narrow_uninit_slot_memcpys(func, live_insts, escapes, ptr_map, base_dq);
    }

    let mut dq = base_dq.to_vec();
    for (si, slot) in func.slots.iter().enumerate() {
        if slot.size == 0 || slot.scalable || escapes[si] != EscapeKind::NoEscape {
            dq[si] = true;
        }
    }

    let mut slot_addrs: Vec<Vec<InstId>> = vec![Vec::new(); num_slots];
    let mut slot_mc_writes: Vec<Vec<(InstId, ValueId, u32)>> = vec![Vec::new(); num_slots];
    let mut slot_loads: Vec<Vec<InstId>> = vec![Vec::new(); num_slots];
    let mut slot_mc_reads: Vec<Vec<(InstId, ValueId, u32)>> = vec![Vec::new(); num_slots];
    let mut slot_muts: Vec<Vec<InstId>> = vec![Vec::new(); num_slots];

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot => {
                if let Some(&raw) = ops.first() {
                    let s = SlotId::new(raw);
                    if s.index() < num_slots {
                        slot_addrs[s.index()].push(iid);
                    }
                }
            }
            Opcode::PtrOffset | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
            Opcode::Load if !ops.is_empty() => {
                let p = ValueId::new(ops[0]);
                if let Some(&info) = ptr_map.get(&p) {
                    if !inst.flags.contains(InstFlags::VOLATILE)
                        && info.offset >= 0
                        && (info.offset as u128) < u128::from(func.slots[info.slot.index()].size)
                    {
                        slot_loads[info.slot.index()].push(iid);
                    } else {
                        dq[info.slot.index()] = true;
                    }
                }
            }
            Opcode::Store if ops.len() >= 2 => {
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if let Some(&info) = ptr_map.get(&dst) {
                    dq[info.slot.index()] = true;
                    slot_muts[info.slot.index()].push(iid);
                }
                if let Some(&info) = ptr_map.get(&val) {
                    dq[info.slot.index()] = true;
                    slot_muts[info.slot.index()].push(iid);
                }
            }
            Opcode::Memcpy if ops.len() >= 4 => {
                let dst = ValueId::new(ops[0]);
                let src = ValueId::new(ops[1]);
                let len_v = ValueId::new(ops[2]);
                let align = ops[3].max(1);
                if let Some(&info) = ptr_map.get(&len_v) {
                    dq[info.slot.index()] = true;
                }
                let dst_info = ptr_map.get(&dst).copied();
                let src_info = ptr_map.get(&src).copied();
                if let Some(di) = dst_info {
                    slot_muts[di.slot.index()].push(iid);
                }
                if let (Some(di), Some(si)) = (dst_info, src_info)
                    && di.slot == si.slot
                {
                    dq[di.slot.index()] = true;
                    continue;
                }
                let len_opt = (!inst.flags.contains(InstFlags::VOLATILE))
                    .then(|| const_int_of(func, len_v).and_then(|(lb, _)| u32::try_from(lb).ok()))
                    .flatten();
                if let Some(di) = dst_info {
                    let s = di.slot.index();
                    if di.offset == 0 && len_opt == Some(func.slots[s].size) {
                        slot_mc_writes[s].push((iid, src, align));
                    } else {
                        dq[s] = true;
                    }
                }
                if let Some(si) = src_info {
                    let s = si.slot.index();
                    if si.offset == 0 && len_opt == Some(func.slots[s].size) {
                        slot_mc_reads[s].push((iid, dst, align));
                    } else {
                        dq[s] = true;
                    }
                }
            }
            _ => {
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(&info) = ptr_map.get(&v) {
                        dq[info.slot.index()] = true;
                        slot_muts[info.slot.index()].push(iid);
                    }
                });
            }
        }
    }

    let mut cands: Vec<(SlotId, SlotId, InstId, u32)> = Vec::new();
    for si in 0..num_slots {
        if dq[si] || slot_mc_writes[si].len() != 1 {
            continue;
        }
        if slot_loads[si].is_empty() && slot_mc_reads[si].is_empty() {
            continue;
        }
        let tmp_slot = SlotId::from_usize(si);
        let (w_iid, src_v, w_align) = slot_mc_writes[si][0];
        let Some(&src_info) = ptr_map.get(&src_v) else {
            continue;
        };
        if src_info.offset != 0 || src_info.slot == tmp_slot {
            continue;
        }
        let src_slot = src_info.slot;
        if base_dq.get(src_slot.index()).copied().unwrap_or(true)
            || escapes[src_slot.index()] != EscapeKind::NoEscape
            || func.slots[src_slot.index()].scalable
            || func.slots[src_slot.index()].size < func.slots[si].size
        {
            continue;
        }
        // Check every Memcpy reading `tmp_slot` writes to a destination provably disjoint
        // from `NoEscape` `src_slot` (and `tmp_slot`): since both are `NoEscape` and `!base_dq`,
        // every pointer aliasing either slot is present in `ptr_map`.
        let dsts_disjoint = slot_mc_reads[si].iter().all(|&(_, dst, _)| {
            ptr_map
                .get(&dst)
                .is_none_or(|d| d.slot != src_slot && d.slot != tmp_slot)
        });
        if !dsts_disjoint {
            continue;
        }
        cands.push((tmp_slot, src_slot, w_iid, w_align));
    }
    if cands.is_empty() {
        return forward_into_staging_subslice(func, live_insts, escapes, ptr_map, base_dq)
            || sparse_copy::forward_into_escaped_slot_subslice(
                func, live_insts, escapes, ptr_map, base_dq,
            )
            || sparse_copy::forward_same_block_small_memcpy_to_load(
                func, live_insts, escapes, ptr_map, base_dq,
            )
            || sparse_copy::forward_same_block_memcpy_chain(
                func, live_insts, escapes, ptr_map, base_dq,
            )
            || sparse_copy::narrow_lifetime_sparse_slot_memcpys(
                func, analyses, live_insts, escapes, ptr_map, base_dq,
            )
            || narrow_uninit_slot_memcpys(func, live_insts, escapes, ptr_map, base_dq);
    }

    let mut block_pos_cache: FxHashMap<BlockId, FxHashMap<InstId, usize>> = FxHashMap::default();
    let mut chosen: Option<(SlotId, SlotId, InstId, u32)> = None;

    for (tmp_slot, src_slot, w_iid, w_align) in cands {
        let si = tmp_slot.index();
        let w_bb = func.inst_links[w_iid.index()].block;
        let w_pos = *block_pos_cache
            .entry(w_bb)
            .or_insert_with(|| {
                func.block_insts(w_bb)
                    .enumerate()
                    .map(|(i, id)| (id, i))
                    .collect()
            })
            .get(&w_iid)
            .unwrap_or(&usize::MAX);

        // `w_iid` must strictly dominate every read of `tmp_slot`.
        let mut all_dom = true;
        {
            let dom = analyses.dom_tree(func);
            for &u_iid in slot_loads[si]
                .iter()
                .chain(slot_mc_reads[si].iter().map(|(m, _, _)| m))
            {
                let u_bb = func.inst_links[u_iid.index()].block;
                if u_bb == w_bb {
                    let u_pos = *block_pos_cache[&w_bb].get(&u_iid).unwrap_or(&0);
                    if u_pos <= w_pos {
                        all_dom = false;
                        break;
                    }
                } else if !dom.dominates(w_bb, u_bb) {
                    all_dom = false;
                    break;
                }
            }
        }
        if !all_dom {
            continue;
        }

        // Every mutation of `src_slot` must occur in `w_bb` strictly before `w_iid`.
        let mut src_clean = true;
        for &m_iid in &slot_muts[src_slot.index()] {
            if func.inst_links[m_iid.index()].block != w_bb {
                src_clean = false;
                break;
            }
            if block_pos_cache[&w_bb].get(&m_iid).copied().unwrap_or(usize::MAX) >= w_pos {
                src_clean = false;
                break;
            }
        }
        if !src_clean {
            continue;
        }
        // If `w_bb` is in a cycle, ensure no unwinding call precedes `w_iid` in `w_bb`.
        let cfg = analyses.cfg(func);
        if cfg_can_reach(func, cfg, w_bb, w_bb) {
            let has_call_before = func
                .block_insts(w_bb)
                .take_while(|&id| id != w_iid)
                .any(|id| matches!(func.insts[id.index()].op, Opcode::Call | Opcode::IndirectCall));
            if has_call_before {
                continue;
            }
        }
        chosen = Some((tmp_slot, src_slot, w_iid, w_align));
        break;
    }

    let Some((tmp_slot, src_slot, w_iid, w_align)) = chosen else {
        return forward_into_staging_subslice(func, live_insts, escapes, ptr_map, base_dq)
            || sparse_copy::forward_into_escaped_slot_subslice(
                func, live_insts, escapes, ptr_map, base_dq,
            )
            || sparse_copy::forward_same_block_small_memcpy_to_load(
                func, live_insts, escapes, ptr_map, base_dq,
            )
            || sparse_copy::forward_same_block_memcpy_chain(
                func, live_insts, escapes, ptr_map, base_dq,
            )
            || sparse_copy::narrow_lifetime_sparse_slot_memcpys(
                func, analyses, live_insts, escapes, ptr_map, base_dq,
            )
            || narrow_uninit_slot_memcpys(func, live_insts, escapes, ptr_map, base_dq);
    };
    let si = tmp_slot.index();
    let req_align = func.slots[si].align.max(1);
    func.slots[src_slot.index()].align = func.slots[src_slot.index()].align.max(req_align);
    let new_src = insert_addr_of_slot_before(func, w_iid, src_slot);

    for &(r_iid, _, r_align) in &slot_mc_reads[si] {
        let base_idx = func.insts[r_iid.index()].ops_start as usize;
        func.operand_pool[base_idx + 3] = w_align.min(r_align).max(1);
    }
    batch_unlink_insts_clean(func, &[w_iid]);

    let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_addrs: Vec<InstId> = Vec::new();
    for &addr_iid in &slot_addrs[si] {
        let res = func.insts[addr_iid.index()].result;
        if res.is_valid() {
            replacements.insert(res, new_src);
        }
        dead_addrs.push(addr_iid);
    }
    if !replacements.is_empty() {
        forget_alias_scopes_through(func, replacements.keys().copied());
        batch_replace_uses(func, &replacements);
    }
    batch_unlink_insts_clean(func, &dead_addrs);
    strip_slot_lifetimes(func, &[src_slot, tmp_slot]);
    true
}

/// Straight-line non-zero-offset subslice copy elision:
/// eliminates `Memcpy(dst_slot + off, src_slot, N)` (e.g. `Option::Some(big_struct)` /
/// `Result::Ok(big_struct)` construction where `big_struct` is built in `src_slot` and
/// copied once into `dst_slot + off` in the same block) by redirecting `src_slot` directly
/// to `dst_slot + off` when `src_slot` is `NoEscape`, dead after `mc_iid`, and
/// `dst_slot[off..off+N)` is untouched during `src_slot`'s live interval.
fn forward_into_staging_subslice(
    func: &mut Function,
    live_insts: &[InstId],
    escapes: &[EscapeKind],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    base_dq: &[bool],
) -> bool {
    let num_slots = func.slots.len();
    if num_slots < 2 {
        return false;
    }

    let mut slot_addrs: Vec<Vec<InstId>> = vec![Vec::new(); num_slots];
    // For each slot, every live non-addr/non-lifetime instruction that references it: `(iid, Option<(off, size)>)`
    // where `None` means unknown/whole-slot access (Call/Invoke/non-const offset/escape).
    let mut slot_accesses: Vec<Vec<(InstId, Option<(i128, u64)>)>> = vec![Vec::new(); num_slots];
    let mut cands: Vec<(InstId, SlotId, SlotId, i128, u32)> = Vec::new();

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot => {
                if let Some(&raw) = ops.first() {
                    let s = SlotId::new(raw);
                    if s.index() < num_slots {
                        slot_addrs[s.index()].push(iid);
                    }
                }
            }
            Opcode::PtrOffset | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
            Opcode::Load if !ops.is_empty() => {
                if let Some(&info) = ptr_map.get(&ValueId::new(ops[0])) {
                    let sz = func
                        .value_type(inst.result)
                        .and_then(|t| t.byte_size(8))
                        .map_or(0, u64::from);
                    let span = (sz > 0).then_some((info.offset, sz));
                    slot_accesses[info.slot.index()].push((iid, span));
                }
            }
            Opcode::Store if ops.len() >= 2 => {
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if let Some(&info) = ptr_map.get(&dst) {
                    let sz = func
                        .value_type(val)
                        .and_then(|t| t.byte_size(8))
                        .map_or(0, u64::from);
                    let span = (sz > 0).then_some((info.offset, sz));
                    slot_accesses[info.slot.index()].push((iid, span));
                }
                if let Some(&info) = ptr_map.get(&val) {
                    slot_accesses[info.slot.index()].push((iid, None));
                }
            }
            Opcode::Memcpy | Opcode::Memmove if ops.len() >= 4 => {
                let dst = ValueId::new(ops[0]);
                let src = ValueId::new(ops[1]);
                let len_v = ValueId::new(ops[2]);
                let const_len = const_int_of(func, len_v).and_then(|(lb, _)| u32::try_from(lb).ok());
                let dst_info = ptr_map.get(&dst).copied();
                let src_info = ptr_map.get(&src).copied();
                if let Some(di) = dst_info {
                    let span = const_len.map(|n| (di.offset, u64::from(n)));
                    slot_accesses[di.slot.index()].push((iid, span));
                }
                if let Some(si) = src_info {
                    let span = const_len.map(|n| (si.offset, u64::from(n)));
                    slot_accesses[si.slot.index()].push((iid, span));
                }
                if let Some(&li) = ptr_map.get(&len_v) {
                    slot_accesses[li.slot.index()].push((iid, None));
                }
                if inst.op == Opcode::Memcpy
                    && !inst.flags.contains(InstFlags::VOLATILE)
                    && let (Some(di), Some(si), Some(n)) = (dst_info, src_info, const_len)
                    && di.slot != si.slot
                    && si.offset == 0
                    && di.offset >= 0
                    && n > 0
                    && func.slots[si.slot.index()].size == n
                    && !func.slots[si.slot.index()].scalable
                    && !func.slots[di.slot.index()].scalable
                    && escapes[si.slot.index()] == EscapeKind::NoEscape
                    && matches!(escapes[di.slot.index()], EscapeKind::NoEscape | EscapeKind::ArgEscape)
                    && !base_dq[si.slot.index()]
                    && !base_dq[di.slot.index()]
                    && (di.offset as u64) + u64::from(n) <= u64::from(func.slots[di.slot.index()].size)
                    && (di.offset as u64).is_multiple_of(u64::from(func.slots[si.slot.index()].align.max(1)))
                {
                    cands.push((iid, si.slot, di.slot, di.offset, n));
                }
            }
            _ => {
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(&info) = ptr_map.get(&v) {
                        slot_accesses[info.slot.index()].push((iid, None));
                    }
                });
            }
        }
    }

    if cands.is_empty() {
        return false;
    }

    let mut block_pos_cache: FxHashMap<BlockId, FxHashMap<InstId, usize>> = FxHashMap::default();
    let mut chosen: Option<(InstId, SlotId, SlotId, i128)> = None;

    for (mc_iid, src_slot, dst_slot, dst_off, copy_len) in cands {
        let mc_bb = func.inst_links[mc_iid.index()].block;
        if !mc_bb.is_valid() {
            continue;
        }
        let pos_map = block_pos_cache.entry(mc_bb).or_insert_with(|| {
            func.block_insts(mc_bb)
                .enumerate()
                .map(|(i, id)| (id, i))
                .collect()
        });
        let Some(&mc_pos) = pos_map.get(&mc_iid) else {
            continue;
        };

        // Every accessing use of `src_slot` in the entire function must be in `mc_bb` at `<= mc_pos`.
        let mut first_src_pos = mc_pos;
        let mut src_ok = true;
        for &(acc_iid, _) in &slot_accesses[src_slot.index()] {
            if func.inst_links[acc_iid.index()].block != mc_bb {
                src_ok = false;
                break;
            }
            let Some(&p) = pos_map.get(&acc_iid) else {
                src_ok = false;
                break;
            };
            if p > mc_pos {
                src_ok = false;
                break;
            }
            if p < first_src_pos {
                first_src_pos = p;
            }
        }
        if !src_ok || first_src_pos == mc_pos {
            continue;
        }

        // Check if any Call/Invoke/Trap/InlineAsm occurs in `[first_src_pos, mc_pos)` — if so,
        // require `dst_slot` to be `NoEscape` AND have no accesses in any EH pad block.
        // For `ArgEscape` `dst_slot`, require zero calls/traps in `[first_src_pos, mc_pos)` AND
        // verify no unknown-pointer memory instruction in that span can alias `dst_slot`.
        let mut has_call_or_trap = false;
        let mut has_unknown_mem_for_arg = false;
        let dst_is_arg_escape = escapes[dst_slot.index()] == EscapeKind::ArgEscape;
        for (idx, id) in func.block_insts(mc_bb).enumerate() {
            if idx < first_src_pos || idx >= mc_pos {
                continue;
            }
            let mi = &func.insts[id.index()];
            match mi.op {
                Opcode::Call
                | Opcode::Invoke
                | Opcode::IndirectCall
                | Opcode::Trap
                | Opcode::InlineAsm
                | Opcode::InlineAsmBr => {
                    has_call_or_trap = true;
                }
                Opcode::Load
                | Opcode::Store
                | Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicLoad
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg
                    if dst_is_arg_escape =>
                {
                    let mops = func.inst_raw_operands(mi);
                    let ptr_safe = |p: ValueId| {
                        ptr_map.contains_key(&p)
                            || matches!(
                                trace_ptr_root(func, p),
                                Some(PtrRoot::Param | PtrRoot::Global | PtrRoot::Slot(_))
                            )
                    };
                    let ok = match mi.op {
                        Opcode::Load | Opcode::Store | Opcode::Memset => {
                            mops.first().is_some_and(|&r| ptr_safe(ValueId::new(r)))
                        }
                        Opcode::Memcpy | Opcode::Memmove => {
                            mops.len() >= 2
                                && ptr_safe(ValueId::new(mops[0]))
                                && ptr_safe(ValueId::new(mops[1]))
                        }
                        _ => false,
                    };
                    if !ok {
                        has_unknown_mem_for_arg = true;
                    }
                }
                _ => {}
            }
        }
        if has_unknown_mem_for_arg {
            continue;
        }
        if has_call_or_trap {
            if escapes[dst_slot.index()] != EscapeKind::NoEscape {
                continue;
            }
            let dst_used_in_eh = slot_accesses[dst_slot.index()].iter().any(|&(acc_iid, _)| {
                let abb = func.inst_links[acc_iid.index()].block;
                abb.is_valid()
                    && func.blocks[abb.index()].first_inst.is_valid()
                    && func.insts[func.blocks[abb.index()].first_inst.index()]
                        .op
                        .is_eh_pad()
            });
            if dst_used_in_eh {
                continue;
            }
        }

        // Verify no access to `dst_slot` in `mc_bb` during `[first_src_pos, mc_pos)` overlaps
        // `[dst_off, dst_off + copy_len)`, and if `dst_slot` is accessed before `first_src_pos`
        // or outside `mc_bb`, ensure no read of `dst_slot[dst_off..dst_off+copy_len)` occurs
        // in `[first_src_pos, mc_pos)`.
        let sub_lo = dst_off;
        let sub_hi = dst_off + i128::from(copy_len);
        let mut dst_ok = true;
        for &(acc_iid, span_opt) in &slot_accesses[dst_slot.index()] {
            if acc_iid == mc_iid {
                continue;
            }
            if func.inst_links[acc_iid.index()].block != mc_bb {
                continue;
            }
            let Some(&p) = pos_map.get(&acc_iid) else {
                continue;
            };
            if p >= first_src_pos && p < mc_pos {
                let overlaps = match span_opt {
                    Some((lo, sz)) => {
                        let hi = lo.saturating_add(i128::from(sz));
                        lo < sub_hi && sub_lo < hi
                    }
                    None => true,
                };
                if overlaps {
                    dst_ok = false;
                    break;
                }
            }
        }
        if !dst_ok {
            continue;
        }

        chosen = Some((mc_iid, src_slot, dst_slot, dst_off));
        break;
    }

    let Some((mc_iid, src_slot, dst_slot, dst_off)) = chosen else {
        return false;
    };
    let req_align = func.slots[src_slot.index()].align.max(1);
    func.slots[dst_slot.index()].align = func.slots[dst_slot.index()].align.max(req_align);

    let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut dead_addrs: Vec<InstId> = Vec::new();
    for &addr_iid in &slot_addrs[src_slot.index()] {
        let res = func.insts[addr_iid.index()].result;
        if res.is_valid() {
            let base = insert_addr_of_slot_before(func, addr_iid, dst_slot);
            let replacement = if dst_off == 0 {
                base
            } else {
                let off_cidx = func.aux_consts.len() as u32;
                func.aux_consts.push(wz_ir::ConstData::Int(dst_off as u128));
                let off_id = func.insts.len() as u32;
                let off_v = func.alloc_value(off_id, TypeId::I64, ValueFlags::CONST);
                func.insert_inst_before(
                    addr_iid,
                    Inst {
                        op: Opcode::ConstInt,
                        flags: InstFlags::NONE,
                        aux: 0,
                        ops_start: off_cidx,
                        ops_len: 0,
                        result: off_v,
                    },
                );
                let (po_start, po_len) = func.push_operands(&[base.raw(), off_v.raw()]);
                let po_id = func.insts.len() as u32;
                let po_v = func.alloc_value(po_id, TypeId::PTR, ValueFlags::NON_NULL);
                func.insert_inst_before(
                    addr_iid,
                    Inst {
                        op: Opcode::PtrOffset,
                        flags: InstFlags::NONE,
                        aux: 0,
                        ops_start: po_start,
                        ops_len: po_len,
                        result: po_v,
                    },
                );
                po_v
            };
            replacements.insert(res, replacement);
        }
        dead_addrs.push(addr_iid);
    }
    batch_unlink_insts_clean(func, &[mc_iid]);
    if !replacements.is_empty() {
        forget_alias_scopes_through(func, replacements.keys().copied());
        batch_replace_uses(func, &replacements);
    }
    batch_unlink_insts_clean(func, &dead_addrs);
    strip_slot_lifetimes(func, &[src_slot, dst_slot]);
    true
}

/// Narrows `Memcpy(dst, src_slot, N)` (`N >= 64`) when `src_slot` is a `NoEscape` local slot
/// whose writes across the ENTIRE function leave `>= 64` bytes unconditionally uninitialized
/// (`undef`, e.g., Rust async `Future::Unresumed` enum padding in `hyper::Server::recv_msg`).
fn narrow_uninit_slot_memcpys(
    func: &mut Function,
    live_insts: &[InstId],
    escapes: &[EscapeKind],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    base_dq: &[bool],
) -> bool {
    let num_slots = func.slots.len();
    if num_slots == 0 {
        return false;
    }

    let mut dq = base_dq.to_vec();
    for (si, slot) in func.slots.iter().enumerate() {
        if slot.size < 64 || slot.scalable || escapes[si] != EscapeKind::NoEscape {
            dq[si] = true;
        }
    }

    let mut slot_writes: Vec<Vec<(u64, u64)>> = vec![Vec::new(); num_slots];
    let mut cands: Vec<(InstId, SlotId, ValueId, ValueId, u64, u32)> = Vec::new();

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot | Opcode::PtrOffset | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
            Opcode::Load if !ops.is_empty() => {}
            Opcode::Store if ops.len() >= 2 => {
                let dst = ValueId::new(ops[0]);
                let val = ValueId::new(ops[1]);
                if let Some(&info) = ptr_map.get(&val) {
                    dq[info.slot.index()] = true;
                }
                if let Some(&info) = ptr_map.get(&dst) {
                    let s = info.slot.index();
                    let sz = func
                        .value_type(val)
                        .and_then(|t| t.byte_size(8))
                        .map_or(0, u64::from);
                    if sz > 0 && info.offset >= 0 {
                        let lo = info.offset as u64;
                        let hi = lo.saturating_add(sz).min(u64::from(func.slots[s].size));
                        slot_writes[s].push((lo, hi));
                    } else {
                        dq[s] = true;
                    }
                }
            }
            Opcode::Memset if ops.len() >= 3 => {
                let dst = ValueId::new(ops[0]);
                if let Some(&info) = ptr_map.get(&dst) {
                    let s = info.slot.index();
                    if let Some((lb, _)) = const_int_of(func, ValueId::new(ops[2]))
                        && let Ok(n) = u64::try_from(lb)
                        && info.offset >= 0
                    {
                        let lo = info.offset as u64;
                        let hi = lo.saturating_add(n).min(u64::from(func.slots[s].size));
                        slot_writes[s].push((lo, hi));
                    } else {
                        dq[s] = true;
                    }
                }
            }
            Opcode::Memcpy | Opcode::Memmove if ops.len() >= 4 => {
                let dst = ValueId::new(ops[0]);
                let src = ValueId::new(ops[1]);
                let len_v = ValueId::new(ops[2]);
                let align = ops[3].max(1);
                let const_len = const_int_of(func, len_v).and_then(|(lb, _)| u64::try_from(lb).ok());
                if let Some(&di) = ptr_map.get(&dst) {
                    let s = di.slot.index();
                    if let Some(n) = const_len && di.offset >= 0 {
                        let lo = di.offset as u64;
                        let hi = lo.saturating_add(n).min(u64::from(func.slots[s].size));
                        slot_writes[s].push((lo, hi));
                    } else {
                        dq[s] = true;
                    }
                }
                if inst.op == Opcode::Memcpy
                    && !inst.flags.contains(InstFlags::VOLATILE)
                    && let Some(&si) = ptr_map.get(&src)
                    && si.offset == 0
                    && let Some(n) = const_len
                    && n >= 64
                    && n <= u64::from(func.slots[si.slot.index()].size)
                    && !dq[si.slot.index()]
                {
                    // `si.slot` is `NoEscape` and `!base_dq`, so every pointer aliasing it is in
                    // `ptr_map`; any other `dst` (including heap pointers loaded from fields) is disjoint.
                    let disjoint = ptr_map.get(&dst).is_none_or(|d| d.slot != si.slot);
                    if disjoint {
                        cands.push((iid, si.slot, dst, src, n, align));
                    }
                }
            }
            _ => {
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some(&info) = ptr_map.get(&v) {
                        dq[info.slot.index()] = true;
                    }
                });
            }
        }
    }

    let mut rewrites: Vec<(InstId, ValueId, ValueId, u32, Vec<(u64, u64)>)> = Vec::new();
    for (mc_iid, src_slot, dst, src, copy_len, align) in cands {
        let s = src_slot.index();
        if dq[s] || slot_writes[s].is_empty() {
            continue;
        }
        let mut ivs: Vec<(u64, u64)> = slot_writes[s]
            .iter()
            .filter_map(|&(lo, hi)| {
                let c_lo = lo.min(copy_len);
                let c_hi = hi.min(copy_len);
                (c_lo < c_hi).then_some((c_lo, c_hi))
            })
            .collect();
        if ivs.is_empty() {
            continue;
        }
        ivs.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (lo, hi) in ivs {
            if let Some(last) = merged.last_mut()
                && lo <= last.1.saturating_add(16)
            {
                last.1 = last.1.max(hi);
            } else {
                merged.push((lo, hi));
            }
        }
        if merged.len() > 3 {
            continue;
        }
        let written_bytes: u64 = merged.iter().map(|&(lo, hi)| hi - lo).sum();
        if copy_len.saturating_sub(written_bytes) < 64 {
            continue;
        }
        rewrites.push((mc_iid, dst, src, align, merged));
    }

    if rewrites.is_empty() {
        return false;
    }

    let emit_ptr_off = |func: &mut Function, before: InstId, base: ValueId, off: u64| -> ValueId {
        if off == 0 {
            return base;
        }
        let cidx = func.aux_consts.len() as u32;
        func.aux_consts.push(wz_ir::ConstData::Int(u128::from(off)));
        let cid = func.insts.len() as u32;
        let cv = func.alloc_value(cid, TypeId::I64, ValueFlags::CONST);
        func.insert_inst_before(
            before,
            Inst {
                op: Opcode::ConstInt,
                flags: InstFlags::NONE,
                aux: 0,
                ops_start: cidx,
                ops_len: 0,
                result: cv,
            },
        );
        let (ps, pl) = func.push_operands(&[base.raw(), cv.raw()]);
        let pid = func.insts.len() as u32;
        let pv = func.alloc_value(pid, TypeId::PTR, ValueFlags::NON_NULL);
        func.insert_inst_before(
            before,
            Inst {
                op: Opcode::PtrOffset,
                flags: InstFlags::NONE,
                aux: 0,
                ops_start: ps,
                ops_len: pl,
                result: pv,
            },
        );
        pv
    };

    let mut dead = Vec::with_capacity(rewrites.len());
    for (mc_iid, dst, src, align, chunks) in rewrites {
        for (lo, hi) in chunks {
            let len = hi - lo;
            let chunk_align = if lo == 0 {
                align
            } else {
                let lowbit = lo & lo.wrapping_neg();
                (lowbit as u32).min(align).max(1)
            };
            let dp = emit_ptr_off(func, mc_iid, dst, lo);
            let sp = emit_ptr_off(func, mc_iid, src, lo);
            let scalar_ty = match len {
                1 => Some(TypeId::I8),
                2 => Some(TypeId::I16),
                4 => Some(TypeId::I32),
                8 => Some(TypeId::I64),
                _ => None,
            };
            if let Some(ty) = scalar_ty {
                let (ls, ll) = func.push_operands(&[sp.raw(), chunk_align]);
                let lid = func.insts.len() as u32;
                let lv = func.alloc_value(lid, ty, ValueFlags::NONE);
                func.insert_inst_before(
                    mc_iid,
                    Inst {
                        op: Opcode::Load,
                        flags: InstFlags::NONE,
                        aux: 0,
                        ops_start: ls,
                        ops_len: ll,
                        result: lv,
                    },
                );
                let (ss, sl) = func.push_operands(&[dp.raw(), lv.raw(), chunk_align]);
                func.insert_inst_before(
                    mc_iid,
                    Inst {
                        op: Opcode::Store,
                        flags: InstFlags::NONE,
                        aux: 0,
                        ops_start: ss,
                        ops_len: sl,
                        result: ValueId::INVALID,
                    },
                );
            } else {
                let cidx = func.aux_consts.len() as u32;
                func.aux_consts.push(wz_ir::ConstData::Int(u128::from(len)));
                let cid = func.insts.len() as u32;
                let lv = func.alloc_value(cid, TypeId::I64, ValueFlags::CONST);
                func.insert_inst_before(
                    mc_iid,
                    Inst {
                        op: Opcode::ConstInt,
                        flags: InstFlags::NONE,
                        aux: 0,
                        ops_start: cidx,
                        ops_len: 0,
                        result: lv,
                    },
                );
                let (ms, ml) = func.push_operands(&[dp.raw(), sp.raw(), lv.raw(), chunk_align]);
                func.insert_inst_before(
                    mc_iid,
                    Inst {
                        op: Opcode::Memcpy,
                        flags: InstFlags::NONE,
                        aux: 0,
                        ops_start: ms,
                        ops_len: ml,
                        result: ValueId::INVALID,
                    },
                );
            }
        }
        dead.push(mc_iid);
    }
    batch_unlink_insts_clean(func, &dead);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{FunctionPass, OptPipelineConfig};
    use wz_ir::{CallingConv, ModuleBuilder, ParamAttrs, ParamKind, Signature, TargetSpec};

    #[test]
    fn cross_block_sret_and_byval_arg_elision() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let mut recv_sig = Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust);
        recv_sig.param_attrs = vec![ParamAttrs {
            kind: ParamKind::SRet,
            ..ParamAttrs::PLAIN
        }];
        let recv_id = mb.declare_extern("ext_recv", recv_sig);

        let consume_id = mb.declare_extern(
            "ext_consume",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );

        // 1. Cross-block sret with discriminant load + pending/ready branches.
        let mut poll_sig = Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust);
        poll_sig.param_attrs = vec![ParamAttrs {
            kind: ParamKind::SRet,
            ..ParamAttrs::PLAIN
        }];
        let poll_id = mb.declare_function_sig("poll_recv_like", poll_sig);
        {
            let mut b = mb.build_function(poll_id);
            let bb0 = b.create_block();
            let bb_pend = b.create_block();
            let bb_ready = b.create_block();
            b.switch_to_block(bb0);
            let out = b.param(0);
            let tmp = b.create_slot(232, 8);
            let tmp_p = b.addr_of_slot(tmp);
            b.call(recv_id, &[tmp_p], TypeId::VOID, None, None);
            let c0 = b.const_int(TypeId::I64, 0);
            let tag = b.load(tmp_p, TypeId::I64, 8);
            let is_pend = b.icmp(ICmpPred::Eq, tag, c0);
            b.branch(is_pend, bb_pend, bb_ready);

            b.switch_to_block(bb_pend);
            let c1 = b.const_int(TypeId::I64, 1);
            b.store(out, c1, 8);
            b.ret(&[]);

            b.switch_to_block(bb_ready);
            let sz = b.const_int(TypeId::I64, 232);
            b.memcpy(out, tmp_p, sz, 8, false);
            b.ret(&[]);
            b.finish();
        }

        // 2. Moved by-value arg copy elision.
        let send_id = mb.declare_function("send_like", vec![TypeId::I64], vec![], CallingConv::Rust);
        {
            let mut b = mb.build_function(send_id);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let v = b.param(0);
            let src = b.create_slot(232, 8);
            let arg = b.create_slot(232, 8);
            let sp = b.addr_of_slot(src);
            b.store(sp, v, 8);
            let ap = b.addr_of_slot(arg);
            let sz = b.const_int(TypeId::I64, 232);
            b.memcpy(ap, sp, sz, 8, false);
            b.call(consume_id, &[ap], TypeId::VOID, None, None);
            b.ret(&[]);
            b.finish();
        }

        // 3. Non-zero-offset subslice copy elision (`Option::Some(big_struct)` 488B -> 496B).
        let opt_id = mb.declare_function(
            "option_some_like",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(opt_id);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let dst_out = b.param(0);
            let v = b.param(1);
            let payload = b.create_slot(488, 8);
            let staging = b.create_slot(496, 8);
            let pp = b.addr_of_slot(payload);
            b.store(pp, v, 8);
            let sp = b.addr_of_slot(staging);
            let c8 = b.const_int(TypeId::I64, 8);
            let sp8 = b.ptr_offset(sp, c8);
            let sz488 = b.const_int(TypeId::I64, 488);
            b.memcpy(sp8, pp, sz488, 8, false);
            let c1 = b.const_int(TypeId::I64, 1);
            b.store(sp, c1, 8);
            let sz496 = b.const_int(TypeId::I64, 496);
            b.memcpy(dst_out, sp, sz496, 8, false);
            b.ret(&[]);
            b.finish();
        }

        // 4. Uninitialized-padding async-Future Memcpy narrowing (488B -> 192B + 1B tag).
        let fut_id = mb.declare_function(
            "future_uninit_narrow",
            vec![TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fut_id);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let dst_out = b.param(0);
            let req_in = b.param(1);
            let fut = b.create_slot(488, 8);
            let fp = b.addr_of_slot(fut);
            let sz192 = b.const_int(TypeId::I64, 192);
            b.memcpy(fp, req_in, sz192, 8, false);
            let off480 = b.const_int(TypeId::I64, 480);
            let tag_p = b.ptr_offset(fp, off480);
            let z8 = b.const_int(TypeId::I8, 0);
            b.store(tag_p, z8, 1);
            let sz488 = b.const_int(TypeId::I64, 488);
            b.memcpy(dst_out, fp, sz488, 8, false);
            b.ret(&[]);
            b.finish();
        }

        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Aggressive, target);
        for fid in [poll_id, send_id, opt_id, fut_id] {
            let mut ac = FunctionAnalysisCache::default();
            let mut f = m.defined_func(fid).unwrap().clone();
            SroaMem2RegPass.run(&mut f, Some(&m), &cfg, &mut ac).unwrap();
            *m.defined_func_mut(fid).unwrap() = f;
        }
        wz_ir::verify_module(&m).unwrap();

        for (fid, expected) in [(poll_id, 0usize), (send_id, 0usize), (opt_id, 0usize)] {
            let f = m.defined_func(fid).unwrap();
            let memcpys: usize = (0..f.blocks.len())
                .map(|bi| {
                    f.block_insts(BlockId::from_usize(bi))
                        .filter(|&i| f.insts[i.index()].op == Opcode::Memcpy)
                        .count()
                })
                .sum();
            assert_eq!(memcpys, expected, "unexpected Memcpy count in {}", f.name);
        }
        let ff = m.defined_func(fut_id).unwrap();
        let fut_mc_lens: Vec<u128> = (0..ff.blocks.len())
            .flat_map(|bi| ff.block_insts(BlockId::from_usize(bi)))
            .filter(|&i| ff.insts[i.index()].op == Opcode::Memcpy)
            .filter_map(|i| {
                let len_v = ValueId::new(ff.inst_raw_operands(&ff.insts[i.index()])[2]);
                const_int_of(ff, len_v).map(|(n, _)| n)
            })
            .collect();
        assert_eq!(fut_mc_lens, vec![192, 192], "488B future copy should narrow to 192B + 1B store");
    }
}
