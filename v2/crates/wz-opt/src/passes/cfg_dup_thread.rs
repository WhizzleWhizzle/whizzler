//! Small side-effecting merge-block jump-threading and Phi-trampoline collapsing
//! (`cfg_dup_thread`).
//!
//! 1. `collapse_phi_jump_trampolines`: folds pure `Phi + Jump(dst)` merge trampolines into
//!    `dst` when every trampoline Phi feeds only `dst`'s Phis, exposing direct predecessor
//!    incoming values to downstream jump-threading (e.g., Tokio `coop::poll_proceed`).
//! 2. `thread_small_merge_branches`: tail-duplicates small (`<= 20`-inst) non-loop merge
//!    blocks containing local stores/pure ops (or `<= 10` insts with `<= 1` direct `Call`
//!    when all predecessors resolve) along predecessors whose `Branch` condition folds to a
//!    constant via [`super::cfg_known_bits::eval_known_bits_cond_along_pred`].

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, Function, Inst, InstId, Opcode, ValueFlags, ValueId};

use crate::analysis::{CfgInfo, DomTree};
use crate::passes::cfg_known_bits::eval_known_bits_cond_along_pred;
use crate::passes::cfg_simplify::LazyValUses;
use crate::passes::util::{replace_use_in_inst, unlink_inst_clean};

const MAX_STORE_MERGE_INSTS: usize = 20;
const MAX_CALL_MERGE_INSTS: usize = 10;
const MAX_FULL_THREAD_PREDS: usize = 4;

#[inline]
fn is_hoistable_zero_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::ConstUndef
            | Opcode::AddrOfSlot
            | Opcode::AddrOfGlobal
    )
}

#[inline]
fn is_allowed_body_op(op: Opcode, flags: wz_ir::InstFlags) -> bool {
    match op {
        Opcode::ConstInt
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstFloat
        | Opcode::AddrOfSlot
        | Opcode::AddrOfGlobal
        | Opcode::PtrOffset
        | Opcode::Bitcast
        | Opcode::Trunc
        | Opcode::ZExt
        | Opcode::SExt
        | Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Not
        | Opcode::Neg
        | Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr
        | Opcode::ICmp
        | Opcode::Select
        | Opcode::LifetimeStart
        | Opcode::LifetimeEnd => true,
        Opcode::Load | Opcode::Store => !flags.contains(wz_ir::InstFlags::VOLATILE),
        _ => false,
    }
}

fn hoist_inst_to_entry(func: &mut Function, iid: InstId) {
    let entry = BlockId::new(0);
    if func.inst_links[iid.index()].block == entry {
        return;
    }
    func.unlink_inst(iid);
    let mut cur = func.blocks[entry.index()].first_inst;
    while cur.is_valid() && func.insts[cur.index()].op == Opcode::Phi {
        cur = func.inst_links[cur.index()].next;
    }
    let inst = func.insts[iid.index()];
    // Re-link the existing InstId directly before `cur` (preserving ValueId::def == iid).
    if cur.is_valid() {
        let prev = func.inst_links[cur.index()].prev;
        func.inst_links[iid.index()].block = entry;
        func.inst_links[iid.index()].prev = prev;
        func.inst_links[iid.index()].next = cur;
        func.inst_links[cur.index()].prev = iid;
        if prev.is_valid() {
            func.inst_links[prev.index()].next = iid;
        } else {
            func.blocks[entry.index()].first_inst = iid;
        }
    } else {
        let prev = func.blocks[entry.index()].last_inst;
        func.inst_links[iid.index()].block = entry;
        func.inst_links[iid.index()].prev = prev;
        func.inst_links[iid.index()].next = InstId::INVALID;
        if prev.is_valid() {
            func.inst_links[prev.index()].next = iid;
        } else {
            func.blocks[entry.index()].first_inst = iid;
        }
        func.blocks[entry.index()].last_inst = iid;
    }
    let _ = inst;
}

fn phi_incoming_for_pred(func: &Function, phi_iid: InstId, pred: BlockId) -> Option<ValueId> {
    let inst = &func.insts[phi_iid.index()];
    let mut found = None;
    func.for_each_phi_incoming(inst, |p, v| {
        if p == pred {
            found = Some(v);
        }
    });
    found
}

fn remove_phi_pred_in_block(func: &mut Function, bb: BlockId, drop_pred: BlockId) {
    let phis: Vec<InstId> = func
        .block_insts(bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_iid in phis {
        let inst = func.insts[phi_iid.index()];
        let mut new_words = Vec::new();
        func.for_each_phi_incoming(&inst, |p, v| {
            if p != drop_pred {
                new_words.push(p.raw());
                new_words.push(v.raw());
            }
        });
        let (os, ol) = func.push_operands(&new_words);
        func.insts[phi_iid.index()].ops_start = os;
        func.insts[phi_iid.index()].ops_len = ol;
    }
}

fn update_target_phis(
    func: &mut Function,
    target_bb: BlockId,
    old_pred: BlockId,
    remove_old_pred: bool,
    additions: &[(BlockId, FxHashMap<ValueId, ValueId>)],
) {
    let phis: Vec<InstId> = func
        .block_insts(target_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_iid in phis {
        let inst = func.insts[phi_iid.index()];
        let mut old_val = None;
        let mut new_words = Vec::new();
        func.for_each_phi_incoming(&inst, |p, v| {
            if p == old_pred {
                old_val = Some(v);
                if !remove_old_pred {
                    new_words.push(p.raw());
                    new_words.push(v.raw());
                }
            } else {
                new_words.push(p.raw());
                new_words.push(v.raw());
            }
        });
        if let Some(ov) = old_val {
            for (new_pred, vmap) in additions {
                let mapped = vmap.get(&ov).copied().unwrap_or(ov);
                new_words.push(new_pred.raw());
                new_words.push(mapped.raw());
            }
        }
        let (os, ol) = func.push_operands(&new_words);
        func.insts[phi_iid.index()].ops_start = os;
        func.insts[phi_iid.index()].ops_len = ol;
    }
}

/// Collapses pure `Phi + Jump(dst)` trampoline blocks into `dst` so direct predecessors are
/// visible to jump-threading.
pub(super) fn collapse_phi_jump_trampolines(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
    shared_val_uses: &mut LazyValUses,
) -> bool {
    if func.blocks.len() < 4 {
        return false;
    }
    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
    let val_uses = shared_val_uses.get_or_build(func);

    let mut chosen: Option<(BlockId, BlockId, Vec<BlockId>, Vec<InstId>)> = None;
    for bi in 1..func.blocks.len() {
        let t = BlockId::from_usize(bi);
        if !cfg.is_reachable(t) {
            continue;
        }
        let preds = cfg.preds(t);
        if preds.len() < 2 || preds.len() > 8 {
            continue;
        }
        // Require unique Jump(t) predecessors.
        let mut pred_set: FxHashSet<BlockId> = FxHashSet::default();
        let all_jump_preds = preds.iter().all(|&p| {
            p != t
                && pred_set.insert(p)
                && func.blocks[p.index()].last_inst.is_valid()
                && func.insts[func.blocks[p.index()].last_inst.index()].op == Opcode::Jump
        });
        if !all_jump_preds {
            continue;
        }
        let last = func.blocks[t.index()].last_inst;
        if last.is_invalid() || func.insts[last.index()].op != Opcode::Jump {
            continue;
        }
        let Some(&dst_raw) = func.inst_raw_operands(&func.insts[last.index()]).first() else {
            continue;
        };
        let dst = BlockId::new(dst_raw);
        if dst == t || dst == BlockId::new(0) || dom.dominates(dst, t) {
            continue;
        }
        let dst_preds = cfg.preds(dst);
        if dst_preds.len() < 2 || preds.iter().any(|p| dst_preds.contains(p)) {
            continue;
        }
        // Verify `t` contains ONLY Phi instructions before `Jump(dst)`, and at least one Phi.
        let mut t_phis = Vec::new();
        let mut pure_phi_tramp = true;
        for iid in func.block_insts(t) {
            if iid == last {
                break;
            }
            if func.insts[iid.index()].op == Opcode::Phi {
                t_phis.push(iid);
            } else {
                pure_phi_tramp = false;
                break;
            }
        }
        if !pure_phi_tramp || t_phis.is_empty() {
            continue;
        }
        // Every Phi in `t` must be used ONLY by Phi instructions in `dst` on incoming edge `t`.
        let mut phi_uses_ok = true;
        for &phi_iid in &t_phis {
            let res = func.insts[phi_iid.index()].result;
            if !res.is_valid() {
                phi_uses_ok = false;
                break;
            }
            for &(use_bb, use_iid) in val_uses.get(res.index()).map_or(&[][..], Vec::as_slice) {
                if !cfg.is_reachable(use_bb) || func.inst_links[use_iid.index()].block != use_bb {
                    continue;
                }
                if use_bb != dst || func.insts[use_iid.index()].op != Opcode::Phi {
                    phi_uses_ok = false;
                    break;
                }
                let mut ok_edge = true;
                func.for_each_phi_incoming(&func.insts[use_iid.index()], |p, v| {
                    if v == res && p != t {
                        ok_edge = false;
                    }
                });
                if !ok_edge {
                    phi_uses_ok = false;
                    break;
                }
            }
            if !phi_uses_ok {
                break;
            }
        }
        if !phi_uses_ok {
            continue;
        }
        chosen = Some((t, dst, preds.to_vec(), t_phis));
        break;
    }

    let Some((t, dst, preds, t_phis)) = chosen else {
        return false;
    };

    // Build per-pred value map for `t`'s Phis.
    let mut additions: Vec<(BlockId, FxHashMap<ValueId, ValueId>)> = Vec::with_capacity(preds.len());
    for &p in &preds {
        let mut vmap = FxHashMap::default();
        for &phi_iid in &t_phis {
            let res = func.insts[phi_iid.index()].result;
            let Some(inc) = phi_incoming_for_pred(func, phi_iid, p) else {
                return false;
            };
            vmap.insert(res, inc);
        }
        additions.push((p, vmap));
    }

    update_target_phis(func, dst, t, true, &additions);
    for &p in &preds {
        let term = func.blocks[p.index()].last_inst;
        let (os, ol) = func.push_operands(&[dst.raw()]);
        func.insts[term.index()].ops_start = os;
        func.insts[term.index()].ops_len = ol;
    }
    for phi_iid in t_phis {
        unlink_inst_clean(func, phi_iid);
    }
    true
}

/// Computes blocks reachable from `start` without entering `barrier`.
fn reachable_without_barrier(cfg: &CfgInfo, start: BlockId, barrier: BlockId) -> FxHashSet<BlockId> {
    let mut seen = FxHashSet::default();
    if start == barrier {
        return seen;
    }
    let mut q = VecDeque::new();
    seen.insert(start);
    q.push_back(start);
    while let Some(bb) = q.pop_front() {
        for &s in cfg.succs(bb) {
            if s != barrier && seen.insert(s) {
                q.push_back(s);
            }
        }
    }
    seen
}

/// Clones `body_insts` (skipping hoisted zero-op constants) into `pred_bb` immediately before
/// `pred_bb`'s `Jump(m)`, substituting `m`'s Phis with `pred_bb`'s incoming values and
/// internal defs with freshly allocated SSA values. Returns the full substitution map.
fn clone_merge_body_into_pred(
    func: &mut Function,
    pred_bb: BlockId,
    body_insts: &[InstId],
    hoisted: &FxHashSet<InstId>,
    mut vmap: FxHashMap<ValueId, ValueId>,
) -> FxHashMap<ValueId, ValueId> {
    let pred_term = func.blocks[pred_bb.index()].last_inst;
    for &orig_iid in body_insts {
        if hoisted.contains(&orig_iid) {
            continue;
        }
        let orig = func.insts[orig_iid.index()];
        let orig_ops: Vec<u32> = func.inst_raw_operands(&orig).to_vec();
        let mut new_ops = orig_ops.clone();

        // Remap SSA value operands (skip raw non-value operands on Load/Store/Lifetime/etc.).
        match orig.op {
            Opcode::LifetimeStart | Opcode::LifetimeEnd | Opcode::AddrOfSlot | Opcode::AddrOfGlobal
            | Opcode::ConstInt | Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstFloat => {}
            Opcode::Load => {
                if let Some(slot) = new_ops.first_mut() {
                    let v = ValueId::new(*slot);
                    if let Some(&mv) = vmap.get(&v) {
                        *slot = mv.raw();
                    }
                }
            }
            Opcode::Store => {
                for slot in new_ops.iter_mut().take(2) {
                    let v = ValueId::new(*slot);
                    if let Some(&mv) = vmap.get(&v) {
                        *slot = mv.raw();
                    }
                }
            }
            _ => {
                for slot in &mut new_ops {
                    let v = ValueId::new(*slot);
                    if let Some(&mv) = vmap.get(&v) {
                        *slot = mv.raw();
                    }
                }
            }
        }

        let new_aux = if orig.op == Opcode::Call {
            let cd = func.aux_calls[orig.aux as usize].clone();
            let idx = func.aux_calls.len() as u16;
            func.aux_calls.push(cd);
            idx
        } else {
            orig.aux
        };

        let (ops_start, ops_len) = match orig.op {
            Opcode::ConstInt | Opcode::ConstFloat => (orig.ops_start, orig.ops_len),
            _ if orig_ops.is_empty() => (0, 0),
            _ => func.push_operands(&new_ops),
        };

        let new_res = if orig.result.is_valid() {
            let ty = func.values[orig.result.index()].ty;
            let flags = ValueFlags(func.values[orig.result.index()].flags.raw() & !ValueFlags::IS_PARAM.raw());
            let nv = func.alloc_value(func.insts.len() as u32, ty, flags);
            vmap.insert(orig.result, nv);
            nv
        } else {
            ValueId::INVALID
        };

        let new_iid = func.insert_inst_before(
            pred_term,
            Inst {
                op: orig.op,
                flags: orig.flags,
                result: new_res,
                ops_start,
                ops_len,
                aux: new_aux,
            },
        );
        if new_res.is_valid() {
            func.values[new_res.index()].def = new_iid.raw();
        }
    }
    vmap
}

/// Jump-threads predecessors through small side-effecting merge blocks whose `Branch`
/// condition resolves to a constant along predecessor edges via `cfg_known_bits`.
pub(super) fn thread_small_merge_branches(
    func: &mut Function,
    shared_cfg: &mut Option<CfgInfo>,
    shared_dom: &mut Option<DomTree>,
    shared_val_uses: &mut LazyValUses,
) -> bool {
    if func.blocks.len() < 4 {
        return false;
    }
    if collapse_phi_jump_trampolines(func, shared_cfg, shared_dom, shared_val_uses) {
        return true;
    }
    let cfg = shared_cfg.get_or_insert_with(|| CfgInfo::compute(func));
    let dom = shared_dom.get_or_insert_with(|| DomTree::compute(func, cfg));
    let val_uses = shared_val_uses.get_or_build(func);

    for bi in 1..func.blocks.len() {
        let m = BlockId::from_usize(bi);
        if !cfg.is_reachable(m) {
            continue;
        }
        let preds = cfg.preds(m);
        if preds.len() < 2 || preds.len() > 8 {
            continue;
        }
        // Skip loop headers and duplicate predecessor edges.
        let mut uniq_preds = FxHashSet::default();
        if preds.iter().any(|&p| p == m || dom.dominates(m, p) || !uniq_preds.insert(p)) {
            continue;
        }
        let term_iid = func.blocks[m.index()].last_inst;
        if term_iid.is_invalid() {
            continue;
        }
        let term = func.insts[term_iid.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let term_ops = func.inst_raw_operands(&term);
        if term_ops.len() < 3 {
            continue;
        }
        let cond = ValueId::new(term_ops[0]);
        let t_bb = BlockId::new(term_ops[1]);
        let f_bb = BlockId::new(term_ops[2]);
        if t_bb == f_bb
            || t_bb == m
            || f_bb == m
            || dom.dominates(t_bb, m)
            || dom.dominates(f_bb, m)
        {
            continue;
        }

        // Inspect `m`'s Phis and body instructions.
        let mut m_phis: Vec<InstId> = Vec::new();
        let mut body_insts: Vec<InstId> = Vec::new();
        let mut call_count = 0usize;
        let mut has_store = false;
        let mut body_ok = true;
        for iid in func.block_insts(m) {
            if iid == term_iid {
                break;
            }
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                m_phis.push(iid);
                continue;
            }
            body_insts.push(iid);
            if body_insts.len() > MAX_STORE_MERGE_INSTS {
                body_ok = false;
                break;
            }
            if inst.op == Opcode::Call {
                if func
                    .aux_calls
                    .get(inst.aux as usize)
                    .is_none_or(|cd| cd.funclet.is_some() || !matches!(cd.target, wz_ir::CallTarget::Direct(_)))
                {
                    body_ok = false;
                    break;
                }
                call_count += 1;
                if call_count > 1 || func.aux_calls.len() + MAX_FULL_THREAD_PREDS >= u16::MAX as usize {
                    body_ok = false;
                    break;
                }
            } else if !is_allowed_body_op(inst.op, inst.flags) {
                body_ok = false;
                break;
            }
            if inst.op == Opcode::Store {
                has_store = true;
            }
        }
        // Only handle blocks that pure merge-threading skipped (has a Store or Call).
        if !body_ok || m_phis.is_empty() || (!has_store && call_count == 0) {
            continue;
        }
        if call_count > 0 && body_insts.len() > MAX_CALL_MERGE_INSTS {
            continue;
        }

        // Verify external uses of non-Phi body instructions (only hoistable zero-op consts allowed).
        let mut hoisted: FxHashSet<InstId> = FxHashSet::default();
        let mut non_phi_ext_ok = true;
        for &iid in &body_insts {
            let res = func.insts[iid.index()].result;
            if !res.is_valid() {
                continue;
            }
            let has_ext = val_uses.get(res.index()).is_some_and(|uses| {
                uses.iter()
                    .any(|&(ubb, uiid)| ubb != m && cfg.is_reachable(ubb) && func.inst_links[uiid.index()].block == ubb)
            });
            if has_ext {
                if is_hoistable_zero_op(func.insts[iid.index()].op) {
                    hoisted.insert(iid);
                } else {
                    non_phi_ext_ok = false;
                    break;
                }
            }
        }
        if !non_phi_ext_ok {
            continue;
        }

        // Evaluate `cond` along every Jump(m) predecessor.
        let t_preds = cfg.preds(t_bb);
        let f_preds = cfg.preds(f_bb);
        let mut resolved: Vec<(BlockId, BlockId)> = Vec::new();
        for &p in preds {
            let plast = func.blocks[p.index()].last_inst;
            if plast.is_invalid() || func.insts[plast.index()].op != Opcode::Jump {
                continue;
            }
            let Some(truth) = eval_known_bits_cond_along_pred(func, m, p, cond) else {
                continue;
            };
            let dst = if truth { t_bb } else { f_bb };
            let dst_preds = if truth { t_preds } else { f_preds };
            if dst_preds.contains(&p) {
                continue;
            }
            resolved.push((p, dst));
        }
        if resolved.is_empty() {
            continue;
        }

        let is_full = resolved.len() == preds.len() && preds.len() <= MAX_FULL_THREAD_PREDS;
        if resolved.len() == preds.len() {
            let first_dst = resolved[0].1;
            if resolved.iter().all(|&(_, d)| d == first_dst) {
                // Every predecessor resolves `m`'s branch to the same target: fold in-place!
                let not_taken = if first_dst == t_bb { f_bb } else { t_bb };
                let (os, ol) = func.push_operands(&[first_dst.raw()]);
                func.insts[term_iid.index()].op = Opcode::Jump;
                func.insts[term_iid.index()].ops_start = os;
                func.insts[term_iid.index()].ops_len = ol;
                remove_phi_pred_in_block(func, not_taken, m);
                return true;
            }
        }
        if call_count > 0 && !is_full {
            continue;
        }

        // Check external uses of `m`'s Phis for SSA preservation.
        let mut used_phis: Vec<(InstId, ValueId)> = Vec::new();
        for &phi_iid in &m_phis {
            let res = func.insts[phi_iid.index()].result;
            if res.is_valid()
                && val_uses.get(res.index()).is_some_and(|uses| {
                    uses.iter().any(|&(ubb, uiid)| {
                        ubb != m && cfg.is_reachable(ubb) && func.inst_links[uiid.index()].block == ubb
                    })
                })
            {
                used_phis.push((phi_iid, res));
            }
        }

        if is_full {
            let t_list: Vec<BlockId> = resolved.iter().filter(|&&(_, d)| d == t_bb).map(|&(p, _)| p).collect();
            let f_list: Vec<BlockId> = resolved.iter().filter(|&&(_, d)| d == f_bb).map(|&(p, _)| p).collect();
            let t_sole = t_list.len() == 1 && t_preds == [m];
            let f_sole = f_list.len() == 1 && f_preds == [m];

            let mut full_phi_rewrites: Vec<(InstId, ValueId, ValueId)> = Vec::new();
            let mut full_ok = true;
            for &(phi_iid, phi_res) in &used_phis {
                for &(use_bb, use_iid) in val_uses.get(phi_res.index()).map_or(&[][..], Vec::as_slice) {
                    if use_bb == m || !cfg.is_reachable(use_bb) || func.inst_links[use_iid.index()].block != use_bb {
                        continue;
                    }
                    let use_inst = &func.insts[use_iid.index()];
                    if use_inst.op == Opcode::Phi && (use_bb == t_bb || use_bb == f_bb) {
                        // Incoming edge from `m` will be updated by `update_target_phis`.
                        let mut only_from_m = true;
                        func.for_each_phi_incoming(use_inst, |inc_p, inc_v| {
                            if inc_v == phi_res && inc_p != m {
                                only_from_m = false;
                            }
                        });
                        if only_from_m {
                            continue;
                        }
                    }
                    if t_sole
                        && dom.dominates(t_bb, use_bb)
                        && let Some(inc) = phi_incoming_for_pred(func, phi_iid, t_list[0])
                    {
                        full_phi_rewrites.push((use_iid, phi_res, inc));
                        continue;
                    }
                    if f_sole
                        && dom.dominates(f_bb, use_bb)
                        && let Some(inc) = phi_incoming_for_pred(func, phi_iid, f_list[0])
                    {
                        full_phi_rewrites.push((use_iid, phi_res, inc));
                        continue;
                    }
                    full_ok = false;
                    break;
                }
                if !full_ok {
                    break;
                }
            }
            if full_ok {
                // Apply full threading!
                for &hiid in &hoisted {
                    hoist_inst_to_entry(func, hiid);
                }
                let mut t_adds: Vec<(BlockId, FxHashMap<ValueId, ValueId>)> = Vec::new();
                let mut f_adds: Vec<(BlockId, FxHashMap<ValueId, ValueId>)> = Vec::new();
                for &(p, dst) in &resolved {
                    let mut vmap = FxHashMap::default();
                    for &phi_iid in &m_phis {
                        let res = func.insts[phi_iid.index()].result;
                        let inc = phi_incoming_for_pred(func, phi_iid, p).unwrap();
                        vmap.insert(res, inc);
                    }
                    let final_map = clone_merge_body_into_pred(func, p, &body_insts, &hoisted, vmap);
                    let pterm = func.blocks[p.index()].last_inst;
                    let (os, ol) = func.push_operands(&[dst.raw()]);
                    func.insts[pterm.index()].ops_start = os;
                    func.insts[pterm.index()].ops_len = ol;
                    if dst == t_bb {
                        t_adds.push((p, final_map));
                    } else {
                        f_adds.push((p, final_map));
                    }
                }
                for (use_iid, old_v, new_v) in full_phi_rewrites {
                    replace_use_in_inst(func, use_iid, old_v, new_v);
                }
                update_target_phis(func, t_bb, m, true, &t_adds);
                update_target_phis(func, f_bb, m, true, &f_adds);
                return true;
            }
            if call_count > 0 {
                continue;
            }
        }

        // Partial threading: filter to predecessors whose target `dst` cannot bypass `m` to
        // reach any external use of any `m`-Phi.
        let mut eff_use_bbs: FxHashSet<BlockId> = FxHashSet::default();
        for &(_, phi_res) in &used_phis {
            for &(use_bb, use_iid) in val_uses.get(phi_res.index()).map_or(&[][..], Vec::as_slice) {
                if use_bb == m || !cfg.is_reachable(use_bb) || func.inst_links[use_iid.index()].block != use_bb {
                    continue;
                }
                let use_inst = &func.insts[use_iid.index()];
                if use_inst.op == Opcode::Phi {
                    func.for_each_phi_incoming(use_inst, |inc_p, inc_v| {
                        if inc_v == phi_res {
                            eff_use_bbs.insert(inc_p);
                        }
                    });
                } else {
                    eff_use_bbs.insert(use_bb);
                }
            }
        }
        let t_safe = used_phis.is_empty() || {
            let r = reachable_without_barrier(cfg, t_bb, m);
            eff_use_bbs.iter().all(|b| !r.contains(b))
        };
        let f_safe = used_phis.is_empty() || {
            let r = reachable_without_barrier(cfg, f_bb, m);
            eff_use_bbs.iter().all(|b| !r.contains(b))
        };
        let partial: Vec<(BlockId, BlockId)> = resolved
            .into_iter()
            .filter(|&(_, dst)| if dst == t_bb { t_safe } else { f_safe })
            .collect();
        if partial.is_empty() || partial.len() == preds.len() {
            continue;
        }

        // Apply partial threading!
        for &hiid in &hoisted {
            hoist_inst_to_entry(func, hiid);
        }
        let mut t_adds: Vec<(BlockId, FxHashMap<ValueId, ValueId>)> = Vec::new();
        let mut f_adds: Vec<(BlockId, FxHashMap<ValueId, ValueId>)> = Vec::new();
        for &(p, dst) in &partial {
            let mut vmap = FxHashMap::default();
            for &phi_iid in &m_phis {
                let res = func.insts[phi_iid.index()].result;
                let inc = phi_incoming_for_pred(func, phi_iid, p).unwrap();
                vmap.insert(res, inc);
            }
            let final_map = clone_merge_body_into_pred(func, p, &body_insts, &hoisted, vmap);
            let pterm = func.blocks[p.index()].last_inst;
            let (os, ol) = func.push_operands(&[dst.raw()]);
            func.insts[pterm.index()].ops_start = os;
            func.insts[pterm.index()].ops_len = ol;
            remove_phi_pred_in_block(func, m, p);
            if dst == t_bb {
                t_adds.push((p, final_map));
            } else {
                f_adds.push((p, final_map));
            }
        }
        if !t_adds.is_empty() {
            update_target_phis(func, t_bb, m, false, &t_adds);
        }
        if !f_adds.is_empty() {
            update_target_phis(func, f_bb, m, false, &f_adds);
        }
        return true;
    }

    thread_partial_pure_const_pred(func, cfg, dom, val_uses)
}

/// Partially threads a single `Jump(m)` predecessor `p` through a tiny pure merge block `m`
/// (`<= 6` pure ops, 2 predecessors, non-header) when `m`'s branch folds along `p` to a target
/// `dst` whose sole predecessor is `m`, inserting merge Phis at `dst` for any `m`-defined values
/// consumed under `dst` (e.g. `miniz_oxide::decompress_fast` constant `0x7fff` sentinel path).
fn thread_partial_pure_const_pred(
    func: &mut Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    val_uses: &super::cfg_simplify::ValUses,
) -> bool {
    let empty_hoisted: FxHashSet<InstId> = FxHashSet::default();
    for bi in 1..func.blocks.len() {
        let m = BlockId::from_usize(bi);
        if !cfg.is_reachable(m) || func.blocks[bi].region.is_valid() {
            continue;
        }
        let preds = cfg.preds(m);
        if preds.len() != 2 || preds[0] == preds[1] || preds.iter().any(|&p| p == m || dom.dominates(m, p)) {
            continue;
        }
        let term_iid = func.blocks[bi].last_inst;
        if term_iid.is_invalid() {
            continue;
        }
        let term = func.insts[term_iid.index()];
        if term.op != Opcode::Branch {
            continue;
        }
        let tops = func.inst_raw_operands(&term);
        if tops.len() < 3 {
            continue;
        }
        let cond = ValueId::new(tops[0]);
        let t_bb = BlockId::new(tops[1]);
        let f_bb = BlockId::new(tops[2]);
        if t_bb == f_bb || t_bb == m || f_bb == m || dom.dominates(t_bb, m) || dom.dominates(f_bb, m) {
            continue;
        }
        let mut m_phis = Vec::new();
        let mut body_insts = Vec::new();
        let mut ok = true;
        for iid in func.block_insts(m) {
            if iid == term_iid {
                break;
            }
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                m_phis.push(iid);
            } else if body_insts.len() < 6
                && is_allowed_body_op(inst.op, inst.flags)
                && !matches!(inst.op, Opcode::Load | Opcode::Store | Opcode::LifetimeStart | Opcode::LifetimeEnd)
            {
                body_insts.push(iid);
            } else {
                ok = false;
                break;
            }
        }
        if !ok || m_phis.is_empty() || body_insts.is_empty() {
            continue;
        }
        // Find exactly one Jump(m) predecessor whose condition folds to a sole-pred target `dst`.
        let mut picked: Option<(BlockId, BlockId, BlockId)> = None;
        for &p in preds {
            let plast = func.blocks[p.index()].last_inst;
            if plast.is_invalid() || func.insts[plast.index()].op != Opcode::Jump {
                continue;
            }
            let Some(truth) = eval_known_bits_cond_along_pred(func, m, p, cond) else {
                continue;
            };
            let (dst, other_dst) = if truth { (t_bb, f_bb) } else { (f_bb, t_bb) };
            if cfg.preds(dst) != [m] || func.blocks[dst.index()].region != func.blocks[bi].region {
                continue;
            }
            if picked.is_some() {
                picked = None;
                break;
            }
            picked = Some((p, dst, other_dst));
        }
        let Some((p, dst, other_dst)) = picked else {
            continue;
        };
        if cfg.preds(other_dst) != [m] {
            continue;
        }
        // Collect every `m`-defined value (Phi or body inst) and verify every external use is
        // cleanly partitioned under either `dst` or `other_dst` (so a Phi in `dst` preserves SSA).
        let mut m_defs: Vec<ValueId> = Vec::new();
        for &iid in m_phis.iter().chain(body_insts.iter()) {
            let r = func.insts[iid.index()].result;
            if r.is_valid() {
                m_defs.push(r);
            }
        }
        let mut dst_rewrites: FxHashMap<ValueId, Vec<(BlockId, InstId, Option<BlockId>)>> =
            FxHashMap::default();
        let mut ssa_ok = true;
        'check: for &v in &m_defs {
            for &(ubb, uiid) in val_uses.get(v.index()).map_or(&[][..], Vec::as_slice) {
                if ubb == m || !cfg.is_reachable(ubb) || func.inst_links[uiid.index()].block != ubb {
                    continue;
                }
                let uinst = &func.insts[uiid.index()];
                if uinst.op == Opcode::Phi {
                    let mut bad = false;
                    func.for_each_phi_incoming(uinst, |inc_p, inc_v| {
                        if inc_v != v {
                            return;
                        }
                        if ubb == dst && inc_p == m {
                            // Handled directly via `update_target_phis`.
                        } else if dom.dominates(dst, inc_p) {
                            dst_rewrites.entry(v).or_default().push((ubb, uiid, Some(inc_p)));
                        } else if (ubb == other_dst && inc_p == m) || dom.dominates(other_dst, inc_p) {
                            // Stays fed by `m`.
                        } else {
                            bad = true;
                        }
                    });
                    if bad {
                        ssa_ok = false;
                        break 'check;
                    }
                } else if dom.dominates(dst, ubb) {
                    dst_rewrites.entry(v).or_default().push((ubb, uiid, None));
                } else if dom.dominates(other_dst, ubb) {
                    // Stays fed by `m`.
                } else {
                    ssa_ok = false;
                    break 'check;
                }
            }
        }
        if !ssa_ok {
            continue;
        }
        let mut vmap = FxHashMap::default();
        for &phi_iid in &m_phis {
            let res = func.insts[phi_iid.index()].result;
            let Some(inc) = phi_incoming_for_pred(func, phi_iid, p) else {
                continue;
            };
            vmap.insert(res, inc);
        }
        let final_map = clone_merge_body_into_pred(func, p, &body_insts, &empty_hoisted, vmap);
        let pterm = func.blocks[p.index()].last_inst;
        let (os, ol) = func.push_operands(&[dst.raw()]);
        func.insts[pterm.index()].ops_start = os;
        func.insts[pterm.index()].ops_len = ol;
        remove_phi_pred_in_block(func, m, p);
        update_target_phis(func, dst, m, false, &[(p, final_map.clone())]);

        // Insert merge Phis at top of `dst` for each `m`-defined value used under `dst`.
        for v in m_defs {
            let Some(rewrites) = dst_rewrites.get(&v) else {
                continue;
            };
            let cloned_v = final_map.get(&v).copied().unwrap_or(v);
            let ty = func.values[v.index()].ty;
            let merged = func.alloc_value(0, ty, ValueFlags::NONE);
            let (pos, pol) = func.push_operands(&[m.raw(), v.raw(), p.raw(), cloned_v.raw()]);
            let dst_first = func.blocks[dst.index()].first_inst;
            let piid = func.insert_inst_before(
                dst_first,
                Inst {
                    op: Opcode::Phi,
                    flags: wz_ir::InstFlags::NONE,
                    result: merged,
                    ops_start: pos,
                    ops_len: pol,
                    aux: 0,
                },
            );
            func.values[merged.index()].def = piid.raw();
            for &(_, uiid, inc_p_opt) in rewrites {
                if let Some(inc_p) = inc_p_opt {
                    let uinst = func.insts[uiid.index()];
                    let mut new_words = Vec::new();
                    func.for_each_phi_incoming(&uinst, |ip, iv| {
                        new_words.push(ip.raw());
                        new_words.push(if ip == inc_p && iv == v { merged.raw() } else { iv.raw() });
                    });
                    let (nos, nol) = func.push_operands(&new_words);
                    func.insts[uiid.index()].ops_start = nos;
                    func.insts[uiid.index()].ops_len = nol;
                } else {
                    replace_use_in_inst(func, uiid, v, merged);
                }
            }
        }
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use crate::passes::{CfgSimplifyPass, DseAdcePass, GvnPass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{BlockId, ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn threads_coop_poll_proceed_trampoline_and_store_merge() {
        // Mirrors Tokio's `coop::poll_proceed` pattern in `oneshot::Receiver::poll`:
        // bb45 (1) + bb48 ((x<<8)|(y<<16)) -> bb47 (phi trampoline) -> bb42 (phi with bb41: 2,
        // store %s65, store %s67, br trunc_i8(phi)==2 -> bb51 : bb52) -> bb52 (call) -> bb57 (br trunc_i1).
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let noop_drop = mb.declare_function(
            "noop_drop",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(noop_drop);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.ret(&[]);
            fb.finish();
        }
        let fid = mb.declare_function(
            "coop_pattern",
            vec![TypeId::I8, TypeId::I8, TypeId::I8],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let mode = fb.param(0);
            let x = fb.param(1);
            let y = fb.param(2);
            let s65 = fb.create_slot(4, 1);
            let s67 = fb.create_slot(4, 1);
            let bb0 = fb.create_block();
            let bb_check = fb.create_block();
            let bb41 = fb.create_block();
            let bb45 = fb.create_block();
            let bb48 = fb.create_block();
            let bb47 = fb.create_block();
            let bb42 = fb.create_block();
            let bb51 = fb.create_block();
            let bb52 = fb.create_block();
            let bb8 = fb.create_block();
            let bb9 = fb.create_block();

            fb.switch_to_block(bb0);
            let c2_8 = fb.const_int(TypeId::I8, 2);
            let is_err = fb.icmp(ICmpPred::Eq, mode, c2_8);
            fb.branch(is_err, bb41, bb_check);

            fb.switch_to_block(bb_check);
            let c1_8 = fb.const_int(TypeId::I8, 1);
            let is_pend = fb.icmp(ICmpPred::Eq, mode, c1_8);
            fb.branch(is_pend, bb45, bb48);

            fb.switch_to_block(bb41);
            let v246 = fb.const_int(TypeId::I32, 2);
            fb.jump(bb42);

            fb.switch_to_block(bb45);
            let v249 = fb.const_int(TypeId::I32, 1);
            fb.jump(bb47);

            fb.switch_to_block(bb48);
            let zx = fb.cast(Opcode::ZExt, x, TypeId::I32);
            let c8 = fb.const_int(TypeId::I32, 8);
            let shx = fb.binop(Opcode::Shl, InstFlags::NONE, zx, c8);
            let zy = fb.cast(Opcode::ZExt, y, TypeId::I32);
            let c16 = fb.const_int(TypeId::I32, 16);
            let shy = fb.binop(Opcode::Shl, InstFlags::NONE, zy, c16);
            let v259 = fb.binop(Opcode::Or, InstFlags::NONE, shx, shy);
            fb.jump(bb47);

            fb.switch_to_block(bb47);
            let (_, v251) = fb.phi(TypeId::I32, &[(bb45, v249), (bb48, v259)]);
            fb.jump(bb42);

            fb.switch_to_block(bb42);
            let (_, v247) = fb.phi(TypeId::I32, &[(bb47, v251), (bb41, v246)]);
            let p65 = fb.addr_of_slot(s65);
            let p67 = fb.addr_of_slot(s67);
            let v275 = fb.cast(Opcode::Trunc, v247, TypeId::I16);
            fb.store(p65, v275, 1);
            let z16 = fb.const_int(TypeId::I16, 0);
            fb.store(p67, z16, 1);
            let tag = fb.load(p65, TypeId::I8, 1);
            let is2 = fb.icmp(ICmpPred::Eq, tag, c2_8);
            fb.branch(is2, bb51, bb52);

            fb.switch_to_block(bb51);
            let z32 = fb.const_int(TypeId::I32, 0);
            fb.jump(bb9);

            fb.switch_to_block(bb52);
            fb.call(noop_drop, &[p67], TypeId::VOID, None, None);
            let bit0 = fb.cast(Opcode::Trunc, v247, TypeId::I1);
            fb.branch(bit0, bb8, bb9);

            fb.switch_to_block(bb8);
            let c99 = fb.const_int(TypeId::I32, 99);
            fb.ret(&[c99]);

            fb.switch_to_block(bb9);
            let (_, v301) = fb.phi(TypeId::I32, &[(bb52, v247), (bb51, z32)]);
            fb.ret(&[v301]);
            fb.finish();
        }

        let m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(GvnPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.add_function_pass(GvnPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        for (mode, x, y) in [(0u128, 1u128, 7u128), (1, 1, 7), (2, 1, 7)] {
            let after = crate::fuzz::diff_check_pipeline(
                &m,
                &pipe,
                fid,
                &[
                    wz_ir::InterpValue::int(mode, 8),
                    wz_ir::InterpValue::int(x, 8),
                    wz_ir::InterpValue::int(y, 8),
                ],
                wz_ir::InterpConfig::default(),
            )
            .unwrap();
            let f = after.defined_func(fid).unwrap();
            let icmps = (0..f.blocks.len())
                .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::ICmp)
                .count();
            let branches = (0..f.blocks.len())
                .flat_map(|bi| f.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| f.insts[iid.index()].op == Opcode::Branch)
                .count();
            assert_eq!(icmps, 2, "tag==2 check must fold completely once bb41/bb45/bb48 thread");
            assert_eq!(branches, 2, "both tag==2 and bit0 branches must fold completely");
        }
    }

    #[test]
    fn preserves_single_loop_latch_phi_trampoline() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "single_latch_loop",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let n = fb.param(0);
            let [entry, hdr, arm_a, arm_b, latch, exit] = std::array::from_fn(|_| fb.create_block());
            fb.switch_to_block(entry);
            let z = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi, i) = fb.phi(TypeId::I64, &[(entry, z)]);
            let (s_phi, s) = fb.phi(TypeId::I64, &[(entry, z)]);
            let done = fb.icmp(ICmpPred::Sge, i, n);
            fb.branch(done, exit, arm_a);

            fb.switch_to_block(arm_a);
            let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i, c1);
            let bit = fb.binop(Opcode::And, InstFlags::NONE, i, c1);
            let is_odd = fb.icmp(ICmpPred::Ne, bit, z);
            let s_a = fb.binop(Opcode::Add, InstFlags::NONE, s, c1);
            fb.branch(is_odd, arm_b, latch);

            fb.switch_to_block(arm_b);
            let s_b = fb.binop(Opcode::Add, InstFlags::NONE, s, c2);
            fb.jump(latch);

            fb.switch_to_block(latch);
            let (_, s_next) = fb.phi(TypeId::I64, &[(arm_a, s_a), (arm_b, s_b)]);
            fb.jump(hdr);

            fb.add_phi_incoming(i_phi, latch, i_next);
            fb.add_phi_incoming(s_phi, latch, s_next);

            fb.switch_to_block(exit);
            fb.ret(&[s]);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let f = m.defined_func_mut(fid).unwrap();
        let (mut cfg, mut dom, mut uses) = (None, None, super::LazyValUses::default());
        assert!(!super::collapse_phi_jump_trampolines(f, &mut cfg, &mut dom, &mut uses));
    }
}
