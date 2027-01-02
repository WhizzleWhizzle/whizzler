//! Cross-block `sret` destination forwarding into local stack slots (`sroa_sret_local`).
//!
//! Eliminates redundant large-struct `Memcpy` copies emitted for `let mut x = foo()?;` /
//! `let mut x = foo().unwrap();` and chained `sret` moves where the final local variable
//! `dst_slot` later escapes to calls (`ArgEscape`, e.g. `Uts46::process_innermost` 2×192B
//! `Decomposition` copies or `reqwest::RequestBuilder::build` 216B copies):
//!
//! ```text
//! bb_call: Call/Invoke foo(sret=&tmp_slot, ...)
//! bb_chk:  tag = Load(&tmp_slot + off)
//!          Branch(tag == ok, bb_ok, bb_err)
//! bb_ok:   Memcpy(&dst_slot + dst_off, &tmp_slot, sizeof(tmp_slot))
//!          ... (all other uses of `dst_slot` are strictly dominated by this `Memcpy`)
//! ```
//!
//! Redirects `Call/Invoke` and all reads of `tmp_slot` directly to `&dst_slot + dst_off`
//! and deletes the `Memcpy`.

use std::collections::VecDeque;

use super::{
    cfg_can_reach, cfg_can_reach_any_avoiding, strip_slot_lifetimes,
};
use super::super::*;
use crate::analysis::CfgInfo;
use crate::passes::util::forget_alias_scopes_through;

/// Forwards a single-`sret`-initialized local `tmp_slot` directly into its destination
/// local slot `dst_slot` when every non-copy use of `dst_slot` is strictly dominated by
/// the copy set (and loop-backedge safe).
pub(super) fn forward_cross_block_sret_to_local_slot(
    func: &mut Function,
    module: Option<&Module>,
    analyses: &mut FunctionAnalysisCache,
    live_insts: &[InstId],
    escapes: &[EscapeKind],
) -> bool {
    let num_slots = func.slots.len();
    let num_vals = func.values.len();
    if num_slots < 2 || func.aux_calls.is_empty() {
        return false;
    }

    // 1. Trace exact `(slot, const_off)` for every slot (including non-NoEscape slots).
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
    let mut changed_trace = true;
    while changed_trace {
        changed_trace = false;
        for &iid in live_insts {
            let inst = func.insts[iid.index()];
            if !inst.result.is_valid() || inst.result.index() >= num_vals {
                continue;
            }
            if val_slot_off[inst.result.index()].is_some() {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Bitcast if func.value_type(inst.result) == Some(TypeId::PTR) && ops.len() == 1 => {
                    let src = ValueId::new(ops[0]);
                    if let Some(info) = val_slot_off.get(src.index()).copied().flatten() {
                        val_slot_off[inst.result.index()] = Some(info);
                        changed_trace = true;
                    }
                }
                Opcode::PtrOffset if ops.len() >= 2 => {
                    let base = ValueId::new(ops[0]);
                    if let Some((s, off)) = val_slot_off.get(base.index()).copied().flatten()
                        && let Some((delta, _)) = const_int_of(func, ValueId::new(ops[1]))
                        && let Some(new_off) = off.checked_add(i128::from(delta as i64))
                    {
                        val_slot_off[inst.result.index()] = Some((s, new_off));
                        changed_trace = true;
                    }
                }
                _ => {}
            }
        }
    }

    // 2. Classify uses of every slot across `live_insts`.
    let mut tmp_dq = vec![false; num_slots];
    for (si, slot) in func.slots.iter().enumerate() {
        if slot.size == 0 || slot.scalable {
            tmp_dq[si] = true;
        }
    }
    let mut slot_sret_calls: Vec<Vec<(InstId, usize)>> = vec![Vec::new(); num_slots];
    let mut slot_loads: Vec<Vec<InstId>> = vec![Vec::new(); num_slots];
    // `(mc_iid, dst_slot, dst_off)`
    let mut slot_memcpys_out: Vec<Vec<(InstId, SlotId, u32)>> = vec![Vec::new(); num_slots];
    let mut slot_all_uses: Vec<Vec<InstId>> = vec![Vec::new(); num_slots];
    let mut slot_has_indirect_alias = vec![false; num_slots];
    let mut slot_lt_blocks: Vec<Vec<(BlockId, InstId)>> = vec![Vec::new(); num_slots];

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfSlot => {}
            Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                if let Some(&raw) = ops.first() {
                    let s = SlotId::new(raw);
                    if s.index() < num_slots {
                        let bb = func.inst_links[iid.index()].block;
                        if bb.is_valid() {
                            slot_lt_blocks[s.index()].push((bb, iid));
                        }
                    }
                }
            }
            Opcode::Bitcast => {
                let ptr_cast = func.value_type(inst.result) == Some(TypeId::PTR);
                for &raw in ops {
                    let v = ValueId::new(raw);
                    if let Some((s, _)) = val_slot_off.get(v.index()).copied().flatten()
                        && !ptr_cast
                    {
                        tmp_dq[s.index()] = true;
                        slot_has_indirect_alias[s.index()] = true;
                        slot_all_uses[s.index()].push(iid);
                    }
                }
            }
            Opcode::PtrOffset => {
                if let Some(&base_raw) = ops.first()
                    && let Some((s, _)) = val_slot_off.get(ValueId::new(base_raw).index()).copied().flatten()
                {
                    let traced_ok = inst.result.is_valid()
                        && val_slot_off.get(inst.result.index()).copied().flatten().is_some();
                    if !traced_ok {
                        tmp_dq[s.index()] = true;
                        slot_all_uses[s.index()].push(iid);
                    }
                }
                for &raw in ops.iter().skip(1) {
                    if let Some((s, _)) = val_slot_off.get(ValueId::new(raw).index()).copied().flatten() {
                        tmp_dq[s.index()] = true;
                        slot_has_indirect_alias[s.index()] = true;
                        slot_all_uses[s.index()].push(iid);
                    }
                }
            }
            Opcode::Load if ops.len() >= 2 => {
                let ptr = ValueId::new(ops[0]);
                if let Some((s, off)) = val_slot_off.get(ptr.index()).copied().flatten() {
                    slot_all_uses[s.index()].push(iid);
                    if inst.flags.contains(InstFlags::VOLATILE)
                        || off < 0
                        || off >= i128::from(func.slots[s.index()].size)
                    {
                        tmp_dq[s.index()] = true;
                    } else {
                        slot_loads[s.index()].push(iid);
                    }
                }
            }
            Opcode::Memcpy if ops.len() >= 4 => {
                let dst = ValueId::new(ops[0]);
                let src = ValueId::new(ops[1]);
                let len_v = ValueId::new(ops[2]);
                if let Some((s, _)) = val_slot_off.get(dst.index()).copied().flatten() {
                    slot_all_uses[s.index()].push(iid);
                    tmp_dq[s.index()] = true;
                }
                if let Some((s, _)) = val_slot_off.get(len_v.index()).copied().flatten() {
                    slot_all_uses[s.index()].push(iid);
                    tmp_dq[s.index()] = true;
                }
                if let Some((s, src_off)) = val_slot_off.get(src.index()).copied().flatten() {
                    slot_all_uses[s.index()].push(iid);
                    let src_sz = func.slots[s.index()].size;
                    if !inst.flags.contains(InstFlags::VOLATILE)
                        && src_off == 0
                        && const_int_of(func, len_v)
                            .and_then(|(lb, _)| u32::try_from(lb).ok())
                            == Some(src_sz)
                        && let Some((ds, doff)) = val_slot_off.get(dst.index()).copied().flatten()
                        && ds != s
                        && !func.slots[ds.index()].scalable
                        && let Ok(doff_u32) = u32::try_from(doff)
                        && doff_u32.checked_add(src_sz).is_some_and(|e| e <= func.slots[ds.index()].size)
                    {
                        slot_memcpys_out[s.index()].push((iid, ds, doff_u32));
                    } else {
                        tmp_dq[s.index()] = true;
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
                    if let Some((s, off)) = val_slot_off.get(v.index()).copied().flatten() {
                        slot_all_uses[s.index()].push(iid);
                        if sret_idx_opt == Some(arg_idx) && off == 0 {
                            slot_sret_calls[s.index()].push((iid, arg_idx));
                        } else {
                            tmp_dq[s.index()] = true;
                        }
                    }
                }
                if let Some(tok) = cd.and_then(|c| c.funclet)
                    && let Some((s, _)) = val_slot_off.get(tok.index()).copied().flatten()
                {
                    slot_all_uses[s.index()].push(iid);
                    tmp_dq[s.index()] = true;
                }
            }
            _ => {
                let is_indirect = matches!(
                    inst.op,
                    Opcode::Phi | Opcode::Select | Opcode::PtrToInt | Opcode::Store
                );
                for_each_inst_value_use(func, &inst, |v| {
                    if let Some((s, _)) = val_slot_off.get(v.index()).copied().flatten() {
                        slot_all_uses[s.index()].push(iid);
                        tmp_dq[s.index()] = true;
                        if is_indirect {
                            // For `Store`, only mark indirect alias when the slot pointer is the
                            // stored *value* (`ops[1]`), not the store destination (`ops[0]`).
                            let mark = if inst.op == Opcode::Store {
                                ops.get(1).copied() == Some(v.raw())
                            } else {
                                true
                            };
                            if mark {
                                slot_has_indirect_alias[s.index()] = true;
                            }
                        }
                    }
                });
            }
        }
    }

    // 3. Filter candidates whose outgoing `Memcpy`s all target the same `(dst_slot, dst_off)`.
    let mut cands: Vec<(SlotId, SlotId, u32)> = Vec::new();
    for si in 0..num_slots {
        if tmp_dq[si] || slot_sret_calls[si].len() != 1 || slot_memcpys_out[si].is_empty() {
            continue;
        }
        let (_, dst_slot, dst_off) = slot_memcpys_out[si][0];
        if slot_memcpys_out[si]
            .iter()
            .any(|&(_, ds, doff)| ds != dst_slot || doff != dst_off)
        {
            continue;
        }
        let tmp_align = func.slots[si].align.max(1);
        if dst_off > 0 && dst_off % tmp_align != 0 {
            continue;
        }
        cands.push((SlotId::from_usize(si), dst_slot, dst_off));
    }
    if cands.is_empty() {
        return false;
    }

    let mut block_pos_cache: FxHashMap<BlockId, FxHashMap<InstId, usize>> = FxHashMap::default();
    let get_pos = |func: &Function,
                   cache: &mut FxHashMap<BlockId, FxHashMap<InstId, usize>>,
                   bb: BlockId,
                   iid: InstId|
     -> usize {
        *cache
            .entry(bb)
            .or_insert_with(|| {
                func.block_insts(bb)
                    .enumerate()
                    .map(|(i, id)| (id, i))
                    .collect()
            })
            .get(&iid)
            .unwrap_or(&usize::MAX)
    };

    // Apply at most one candidate per pass (`sroa.rs`'s 4-round loop handles chains).
    let mut chosen: Option<(SlotId, SlotId, u32)> = None;
    for (tmp_slot, dst_slot, dst_off) in cands {
        let si = tmp_slot.index();
        let di = dst_slot.index();
        let (call_iid, _) = slot_sret_calls[si][0];
        let call_inst = func.insts[call_iid.index()];
        let call_bb = func.inst_links[call_iid.index()].block;
        if !call_bb.is_valid() {
            continue;
        }

        let dom_root = if call_inst.op == Opcode::Invoke {
            let call_ops = func.inst_raw_operands(&call_inst);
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
            {
                continue;
            }
            normal_bb
        } else {
            call_bb
        };

        let call_pos = get_pos(func, &mut block_pos_cache, call_bb, call_iid);
        let mc_set: FxHashSet<InstId> = slot_memcpys_out[si].iter().map(|&(m, _, _)| m).collect();

        // Check every Load and Memcpy of `tmp_slot` is strictly dominated by `call_iid`.
        let mut load_bbs: FxHashSet<BlockId> = FxHashSet::default();
        let mut last_load_pos_in_bb: FxHashMap<BlockId, usize> = FxHashMap::default();
        let mut tmp_dom_ok = true;
        {
            let dom = analyses.dom_tree(func);
            for &u_iid in slot_loads[si]
                .iter()
                .chain(slot_memcpys_out[si].iter().map(|(m, _, _)| m))
            {
                let u_bb = func.inst_links[u_iid.index()].block;
                if !u_bb.is_valid() {
                    tmp_dom_ok = false;
                    break;
                }
                let u_pos = get_pos(func, &mut block_pos_cache, u_bb, u_iid);
                if u_bb == call_bb {
                    if call_inst.op == Opcode::Invoke || u_pos <= call_pos {
                        tmp_dom_ok = false;
                        break;
                    }
                } else if !dom.dominates(dom_root, u_bb) {
                    tmp_dom_ok = false;
                    break;
                }
                if !mc_set.contains(&u_iid) {
                    load_bbs.insert(u_bb);
                    last_load_pos_in_bb
                        .entry(u_bb)
                        .and_modify(|p| *p = (*p).max(u_pos))
                        .or_insert(u_pos);
                }
            }
        }
        if !tmp_dom_ok {
            continue;
        }

        // Collect all non-`mc_set` uses of `dst_slot`.
        let mut dst_other_uses: Vec<(BlockId, InstId, usize)> = Vec::new();
        let mut mc_blocks: FxHashSet<BlockId> = FxHashSet::default();
        let mut mc_pos_in_bb: FxHashMap<BlockId, usize> = FxHashMap::default();
        for &(m_iid, _, _) in &slot_memcpys_out[si] {
            let m_bb = func.inst_links[m_iid.index()].block;
            let m_pos = get_pos(func, &mut block_pos_cache, m_bb, m_iid);
            mc_blocks.insert(m_bb);
            // If multiple memcpys somehow live in the same block, take the earliest position.
            mc_pos_in_bb
                .entry(m_bb)
                .and_modify(|p| *p = (*p).min(m_pos))
                .or_insert(m_pos);
        }

        let mut dst_ok = true;
        for &u_iid in &slot_all_uses[di] {
            if mc_set.contains(&u_iid) {
                continue;
            }
            if u_iid == call_iid {
                dst_ok = false;
                break;
            }
            let u_bb = func.inst_links[u_iid.index()].block;
            if !u_bb.is_valid() {
                dst_ok = false;
                break;
            }
            let u_pos = get_pos(func, &mut block_pos_cache, u_bb, u_iid);
            dst_other_uses.push((u_bb, u_iid, u_pos));
        }
        if !dst_ok {
            continue;
        }

        // Verify every `u_iid` in `dst_other_uses` is strictly dominated by `mc_set`:
        // 1. `u_bb` must be dominated by `dom_root` (never before `call_iid` or on `unwind_bb`).
        // 2. Starting from `bb0` without traversing past any `mc_bb` (i.e. stopping at blocks in
        //    `mc_blocks`), `u_bb` must NOT be reachable before its `mc_iid` executes!
        {
            let dom = analyses.dom_tree(func);
            for &(u_bb, _, u_pos) in &dst_other_uses {
                if u_bb == call_bb {
                    if call_inst.op == Opcode::Invoke || u_pos <= call_pos {
                        dst_ok = false;
                        break;
                    }
                } else if !dom.dominates(dom_root, u_bb) {
                    dst_ok = false;
                    break;
                }
            }
        }
        if !dst_ok {
            continue;
        }

        let cfg = analyses.cfg(func);
        // Compute blocks reachable from `bb0` without stepping OUT of `mc_blocks`.
        // Note: a block `m_bb` in `mc_blocks` itself IS reachable from `bb0` before its `mc_iid`,
        // so inside `m_bb` any use must have `u_pos > mc_pos_in_bb[m_bb]`.
        let n_blocks = func.blocks.len();
        let mut pre_mc_reach = vec![false; n_blocks];
        let mut q = VecDeque::new();
        if !func.blocks.is_empty() {
            pre_mc_reach[0] = true;
            q.push_back(BlockId::from_usize(0));
            while let Some(b) = q.pop_front() {
                if mc_blocks.contains(&b) {
                    continue;
                }
                for &succ in cfg.succs(b) {
                    if succ.index() < n_blocks && !pre_mc_reach[succ.index()] {
                        pre_mc_reach[succ.index()] = true;
                        q.push_back(succ);
                    }
                }
            }
        }
        for &(u_bb, _, u_pos) in &dst_other_uses {
            if let Some(&m_pos) = mc_pos_in_bb.get(&u_bb) {
                if u_pos <= m_pos {
                    dst_ok = false;
                    break;
                }
            } else if pre_mc_reach[u_bb.index()] {
                dst_ok = false;
                break;
            }
        }
        if !dst_ok {
            continue;
        }

        // Verify no `dst_other_uses` can reach any `tmp_slot` `Load` without re-entering `call_bb`.
        if !load_bbs.is_empty() {
            for &(u_bb, _, u_pos) in &dst_other_uses {
                if last_load_pos_in_bb.get(&u_bb).is_some_and(|&lp| u_pos < lp)
                    || cfg_can_reach_any_avoiding(func, cfg, u_bb, &load_bbs, call_bb)
                {
                    dst_ok = false;
                    break;
                }
            }
            if !dst_ok {
                continue;
            }
        }

        // Loop-backedge safety: if any `dst_other_uses` (or `mc_bb`) can reach `call_bb`,
        // ensure `dst_slot` cannot remain live/captured across the loop backedge into `call_bb`.
        let in_loop = dst_other_uses
            .iter()
            .any(|&(u_bb, _, _)| cfg_can_reach(func, cfg, u_bb, call_bb))
            || mc_blocks
                .iter()
                .any(|&m_bb| cfg_can_reach(func, cfg, m_bb, call_bb));
        if in_loop {
            let safe_in_loop = escapes.get(di).copied() == Some(EscapeKind::NoEscape)
                || (!slot_has_indirect_alias[di]
                    && backedge_killed_by_lifetime(
                        func,
                        cfg,
                        &mut block_pos_cache,
                        &dst_other_uses,
                        &slot_lt_blocks[di],
                        call_bb,
                        call_pos,
                    ));
            if !safe_in_loop {
                continue;
            }
        }

        chosen = Some((tmp_slot, dst_slot, dst_off));
        break;
    }

    let Some((tmp_slot, dst_slot, dst_off)) = chosen else {
        return false;
    };
    let si = tmp_slot.index();
    let di = dst_slot.index();
    let tmp_align = func.slots[si].align.max(1);
    func.slots[di].align = func.slots[di].align.max(tmp_align);
    func.slots[di].addr_taken = true;

    let dead_mc: Vec<InstId> = slot_memcpys_out[si].iter().map(|&(m, _, _)| m).collect();
    batch_unlink_insts_clean(func, &dead_mc);

    let mut scope_roots: Vec<ValueId> = Vec::new();
    if dst_off == 0 {
        for &addr_iid in &slot_addrs[si] {
            let res = func.insts[addr_iid.index()].result;
            if res.is_valid() {
                scope_roots.push(res);
            }
            let (os, ol) = func.push_operands(&[dst_slot.raw()]);
            let inst = &mut func.insts[addr_iid.index()];
            inst.ops_start = os;
            inst.ops_len = ol;
        }
        if !scope_roots.is_empty() {
            forget_alias_scopes_through(func, scope_roots);
        }
    } else {
        let mut replacements: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let mut dead_addrs: Vec<InstId> = Vec::new();
        for &addr_iid in &slot_addrs[si] {
            let old_res = func.insts[addr_iid.index()].result;
            if !old_res.is_valid() {
                dead_addrs.push(addr_iid);
                continue;
            }
            let base = insert_addr_of_slot_before(func, addr_iid, dst_slot);
            let c_idx = func.aux_consts.len() as u32;
            func.aux_consts.push(ConstData::Int(u128::from(dst_off)));
            let c_est = func.insts.len() as u32;
            let c_val = func.alloc_value(c_est, TypeId::I64, ValueFlags::CONST);
            let c_iid = func.insert_inst_before(
                addr_iid,
                Inst {
                    op: Opcode::ConstInt,
                    flags: InstFlags::NONE,
                    result: c_val,
                    ops_start: c_idx,
                    ops_len: 0,
                    aux: 0,
                },
            );
            func.values[c_val.index()].def = c_iid.raw();

            let p_est = func.insts.len() as u32;
            let p_val = func.alloc_value(p_est, TypeId::PTR, ValueFlags::NON_NULL);
            let (p_os, p_ol) = func.push_operands(&[base.raw(), c_val.raw()]);
            let p_iid = func.insert_inst_before(
                addr_iid,
                Inst {
                    op: Opcode::PtrOffset,
                    flags: InstFlags::NONE,
                    result: p_val,
                    ops_start: p_os,
                    ops_len: p_ol,
                    aux: 0,
                },
            );
            func.values[p_val.index()].def = p_iid.raw();
            replacements.insert(old_res, p_val);
            dead_addrs.push(addr_iid);
        }
        if !replacements.is_empty() {
            forget_alias_scopes_through(func, replacements.keys().copied());
            batch_replace_uses(func, &replacements);
        }
        batch_unlink_insts_clean(func, &dead_addrs);
    }

    strip_slot_lifetimes(func, &[tmp_slot, dst_slot]);
    true
}

/// Returns `true` if every CFG path from any use of `dst_slot` back to `call_iid` passes through
/// a `LifetimeStart(dst_slot)` or `LifetimeEnd(dst_slot)` marker (proving `dst_slot` is dead
/// across loop backedges before the next iteration of `call_iid`).
fn backedge_killed_by_lifetime(
    func: &Function,
    cfg: &CfgInfo,
    block_pos_cache: &mut FxHashMap<BlockId, FxHashMap<InstId, usize>>,
    dst_other_uses: &[(BlockId, InstId, usize)],
    lt_markers: &[(BlockId, InstId)],
    call_bb: BlockId,
    call_pos: usize,
) -> bool {
    if lt_markers.is_empty() {
        return false;
    }
    let get_pos = |cache: &mut FxHashMap<BlockId, FxHashMap<InstId, usize>>,
                   bb: BlockId,
                   iid: InstId|
     -> usize {
        *cache
            .entry(bb)
            .or_insert_with(|| {
                func.block_insts(bb)
                    .enumerate()
                    .map(|(i, id)| (id, i))
                    .collect()
            })
            .get(&iid)
            .unwrap_or(&usize::MAX)
    };

    // Quick path: a `LifetimeStart` in `call_bb` strictly before `call_iid` kills all incoming
    // paths before `call_iid` executes.
    for &(bb, iid) in lt_markers {
        if bb == call_bb
            && func.insts[iid.index()].op == Opcode::LifetimeStart
            && get_pos(block_pos_cache, bb, iid) < call_pos
        {
            return true;
        }
    }

    let mut lt_bbs: FxHashSet<BlockId> = FxHashSet::default();
    let mut max_lt_pos: FxHashMap<BlockId, usize> = FxHashMap::default();
    for &(bb, iid) in lt_markers {
        let p = get_pos(block_pos_cache, bb, iid);
        lt_bbs.insert(bb);
        max_lt_pos
            .entry(bb)
            .and_modify(|m| *m = (*m).max(p))
            .or_insert(p);
    }

    // Verify no path from any `(u_bb, u_pos)` reaches `call_bb` without visiting a lifetime marker
    // after `(u_bb, u_pos)` (or strictly before `call_pos` in `call_bb`).
    let n = func.blocks.len();
    for &(u_bb, _, u_pos) in dst_other_uses {
        // If `u_bb` has a lifetime marker strictly after `u_pos`, all paths leaving `u_bb` pass it.
        if max_lt_pos.get(&u_bb).is_some_and(|&lp| lp > u_pos) {
            continue;
        }
        let mut vis = vec![false; n];
        let mut q = VecDeque::new();
        for &s in cfg.succs(u_bb) {
            if s == call_bb {
                return false;
            }
            if s.index() < n && !vis[s.index()] && !lt_bbs.contains(&s) {
                vis[s.index()] = true;
                q.push_back(s);
            }
        }
        while let Some(b) = q.pop_front() {
            for &s in cfg.succs(b) {
                if s == call_bb {
                    return false;
                }
                if s.index() < n && !vis[s.index()] && !lt_bbs.contains(&s) {
                    vis[s.index()] = true;
                    q.push_back(s);
                }
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InstFlags, ModuleBuilder, Opcode, ParamAttrs, ParamKind, Signature,
        TypeId, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::SroaMem2RegPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn chains_sret_forwarding_into_arg_escaping_local_slot_like_uts46() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let mut sret_sig = Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Rust);
        sret_sig.param_attrs = vec![
            ParamAttrs { kind: ParamKind::SRet, ..Default::default() },
            ParamAttrs::default(),
        ];
        let init_fn = mb.declare_extern("decomposing_next", sret_sig);
        let use_fn = mb.declare_extern(
            "consume_decomp",
            Signature::new(vec![TypeId::PTR], vec![TypeId::I32], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "uts46_like",
            vec![TypeId::PTR],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let input = b.param(0);
            let s0 = b.create_slot(192, 8);
            let s1 = b.create_slot(192, 8);
            let s2 = b.create_slot(192, 8);
            let bb_entry = b.create_block();
            let bb_norm = b.create_block();
            let bb_eh = b.create_block();

            b.switch_to_block(bb_entry);
            let p0 = b.addr_of_slot(s0);
            let _ = b.invoke(init_fn, &[p0, input], TypeId::VOID, bb_norm, bb_eh, None, None);

            b.switch_to_block(bb_norm);
            let p1 = b.addr_of_slot(s1);
            let p2 = b.addr_of_slot(s2);
            let c192 = b.const_int(TypeId::I64, 192);
            b.memcpy(p1, p0, c192, 8, false);
            b.memcpy(p2, p1, c192, 8, false);
            let res = b.call(use_fn, &[p2], TypeId::I32, None, None).unwrap();
            b.ret(&[res]);

            b.switch_to_block(bb_eh);
            let (_, pad) = b.cleanup_pad(None, &[]);
            b.cleanup_ret(pad, None);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();

        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = &m.functions[0];
        let memcpys: usize = f
            .blocks
            .iter()
            .enumerate()
            .map(|(bi, _)| {
                f.block_insts(wz_ir::BlockId::from_usize(bi))
                    .filter(|&id| f.insts[id.index()].op == Opcode::Memcpy)
                    .count()
            })
            .sum();
        assert_eq!(memcpys, 0, "both 192B sret staging memcpys must be elided");
    }

    #[test]
    fn forwards_loop_sret_with_discriminant_check_when_dst_lifetime_ends_before_backedge() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let mut sret_sig = Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust);
        sret_sig.param_attrs = vec![
            ParamAttrs { kind: ParamKind::SRet, ..Default::default() },
            ParamAttrs::default(),
        ];
        let build_fn = mb.declare_extern("request_build", sret_sig);
        let use_req = mb.declare_extern(
            "use_request",
            Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust),
        );
        let panic_fn = mb.declare_extern(
            "unwrap_failed",
            Signature::new(vec![], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "http_form_loop_like",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let n = b.param(0);
            let tmp = b.create_slot(216, 8);
            let dst = b.create_slot(216, 8);
            let bb_entry = b.create_block();
            let bb_loop = b.create_block();
            let bb_ok = b.create_block();
            let bb_err = b.create_block();
            let bb_exit = b.create_block();

            b.switch_to_block(bb_entry);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c2 = b.const_int(TypeId::I64, 2);
            let c216 = b.const_int(TypeId::I64, 216);
            b.jump(bb_loop);

            b.switch_to_block(bb_loop);
            let (iv_phi, iv) = b.phi(TypeId::I64, &[(bb_entry, c0)]);
            let (acc_phi, acc) = b.phi(TypeId::I64, &[(bb_entry, c0)]);
            b.lifetime_start(tmp);
            let p_tmp = b.addr_of_slot(tmp);
            let _ = b.call(build_fn, &[p_tmp, iv], TypeId::VOID, None, None);
            let tag = b.load(p_tmp, TypeId::I64, 8);
            let is_err = b.icmp(ICmpPred::Eq, tag, c2);
            b.branch(is_err, bb_err, bb_ok);

            b.switch_to_block(bb_err);
            let _ = b.call(panic_fn, &[], TypeId::VOID, None, None);
            b.unreachable();

            b.switch_to_block(bb_ok);
            b.lifetime_start(dst);
            let p_dst = b.addr_of_slot(dst);
            b.memcpy(p_dst, p_tmp, c216, 8, false);
            b.lifetime_end(tmp);
            let v = b.call(use_req, &[p_dst], TypeId::I64, None, None).unwrap();
            b.lifetime_end(dst);
            let acc2 = b.binop(Opcode::Add, InstFlags::NONE, acc, v);
            let iv2 = b.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            b.add_phi_incoming(iv_phi, bb_ok, iv2);
            b.add_phi_incoming(acc_phi, bb_ok, acc2);
            let done = b.icmp(ICmpPred::Eq, iv2, n);
            b.branch(done, bb_exit, bb_loop);

            b.switch_to_block(bb_exit);
            b.ret(&[acc2]);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();

        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = &m.functions[0];
        let memcpys: usize = f
            .blocks
            .iter()
            .enumerate()
            .map(|(bi, _)| {
                f.block_insts(wz_ir::BlockId::from_usize(bi))
                    .filter(|&id| f.insts[id.index()].op == Opcode::Memcpy)
                    .count()
            })
            .sum();
        assert_eq!(memcpys, 0, "loop 216B sret unwrap memcpy must be elided");
    }

    #[test]
    fn rejects_local_sret_forward_when_dst_is_live_in_unwind_block() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let mut sret_sig = Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust);
        sret_sig.param_attrs = vec![ParamAttrs { kind: ParamKind::SRet, ..Default::default() }];
        let init_fn = mb.declare_extern("make_big", sret_sig);
        let drop_fn = mb.declare_extern(
            "drop_big",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function("unwind_uses_dst", vec![], vec![], CallingConv::Rust);
        {
            let mut b = mb.build_function(fid);
            let tmp = b.create_slot(128, 8);
            let dst = b.create_slot(128, 8);
            let bb_entry = b.create_block();
            let bb_norm = b.create_block();
            let bb_eh = b.create_block();

            b.switch_to_block(bb_entry);
            let p_tmp = b.addr_of_slot(tmp);
            let p_dst = b.addr_of_slot(dst);
            let _ = b.invoke(init_fn, &[p_tmp], TypeId::VOID, bb_norm, bb_eh, None, None);

            b.switch_to_block(bb_norm);
            let c128 = b.const_int(TypeId::I64, 128);
            b.memcpy(p_dst, p_tmp, c128, 8, false);
            b.ret(&[]);

            b.switch_to_block(bb_eh);
            let (_, pad) = b.cleanup_pad(None, &[]);
            let _ = b.call(drop_fn, &[p_dst], TypeId::VOID, None, Some(pad));
            b.cleanup_ret(pad, None);
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();

        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = &m.functions[0];
        let memcpys: usize = f
            .blocks
            .iter()
            .enumerate()
            .map(|(bi, _)| {
                f.block_insts(wz_ir::BlockId::from_usize(bi))
                    .filter(|&id| f.insts[id.index()].op == Opcode::Memcpy)
                    .count()
            })
            .sum();
        assert_eq!(memcpys, 1, "must NOT forward when unwind path observes dst_slot");
    }
}
