//! Rewrites little-endian 4-byte (`i32`) and 8-byte (`i64`) stack-slot byte-search loops
//! (such as `word.to_ne_bytes().iter().position(|&b| b != 0)` in `httparse`) into branchless
//! `ctz` bit-scans (`rbit + clz + lsr #3` on AArch64), eliminating the stack spill, byte loop,
//! and precomputed `slot + N` callee-saved register pressure.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, Opcode, SlotId, TypeId,
    ValueFlags, ValueId,
};
use wz_target::Arch;

use crate::analysis::{CfgInfo, DomTree, LoopInfo};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, replace_terminator_target, replace_use_in_inst,
};
use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig, PreservedAnalyses};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BytePred {
    Ne(u8),
    Eq(u8),
}

struct WordScanPlan {
    pre: BlockId,
    hdr: BlockId,
    loop_set: FxHashSet<BlockId>,
    base_ptr: ValueId,
    word_val: ValueId,
    word_ty: TypeId,
    word_bytes: u64,
    pred: BytePred,
    ptr_phi: ValueId,
    idx_phi: Option<(ValueId, TypeId)>,
    load_val: ValueId,
    match_src: BlockId,
    found_bb: BlockId,
    bound_src: BlockId,
    not_found_bb: BlockId,
    /// Direct non-Phi external uses of `(loop_val -> kind)` that must be dominated by `found_bb`.
    direct_found_uses: Vec<(InstId, ValueId)>,
    direct_not_found_uses: Vec<(InstId, ValueId)>,
    /// Downstream Phi value uses `(phi_iid, incoming_pred, old_val)` whose `incoming_pred` is
    /// dominated by `found_bb` / `not_found_bb` (e.g., `b_found -> b_join` merge Phi).
    phi_found_uses: Vec<(InstId, BlockId, ValueId)>,
    phi_not_found_uses: Vec<(InstId, BlockId, ValueId)>,
}

pub(super) fn run(
    func: &mut Function,
    cfg_opt: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if !matches!(cfg_opt.target.target.arch, Arch::AArch64 | Arch::X86_64) {
        return false;
    }
    let has_word_slot = func
        .slots
        .iter()
        .any(|s| !s.scalable && matches!(s.size, 4 | 8));
    if !has_word_slot {
        return false;
    }

    let mut any_changed = false;
    for _ in 0..16 {
        if analyses.loop_forest(func).loops.is_empty() {
            break;
        }
        let plan = {
            let (cfg, dom, loops, _) = analyses.cfg_dom_loops_cold_tiers(func, None);
            let slot_ptrs = collect_word_slot_ptrs(func);
            if slot_ptrs.is_empty() {
                break;
            }
            let mut found = None;
            for lp in &loops.loops {
                if let Some(p) = analyze_word_scan_loop(func, cfg, dom, lp, &slot_ptrs) {
                    found = Some(p);
                    break;
                }
            }
            found
        };
        let Some(plan) = plan else {
            break;
        };
        rewrite_word_scan(func, &plan);
        func.recompute_cfg();
        analyses.invalidate(PreservedAnalyses::NONE);
        any_changed = true;
    }
    any_changed
}

/// Maps SSA pointer values to `(SlotId, const_byte_offset)` for 4-byte and 8-byte slots.
fn collect_word_slot_ptrs(func: &Function) -> FxHashMap<ValueId, (SlotId, u64)> {
    let mut map: FxHashMap<ValueId, (SlotId, u64)> = FxHashMap::default();
    let mut live: Vec<InstId> = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            live.push(iid);
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::AddrOfSlot
                && inst.result.is_valid()
                && let Some(&raw_slot) = func.inst_raw_operands(&inst).first()
            {
                let slot = SlotId::new(raw_slot);
                if let Some(sl) = func.slots.get(slot.index())
                    && !sl.scalable
                    && matches!(sl.size, 4 | 8)
                {
                    map.insert(inst.result, (slot, 0));
                }
            }
        }
    }
    if map.is_empty() {
        return map;
    }
    let mut progress = true;
    while progress {
        progress = false;
        for &iid in &live {
            let inst = func.insts[iid.index()];
            if inst.result.is_invalid() || map.contains_key(&inst.result) {
                continue;
            }
            let ops = func.inst_raw_operands(&inst);
            if inst.op == Opcode::PtrOffset
                && ops.len() >= 2
                && let Some(&(slot, base_off)) = map.get(&ValueId::new(ops[0]))
                && let Some((delta, _)) = const_int_of(func, ValueId::new(ops[1]))
                && let Ok(d64) = u64::try_from(delta)
                && let Some(new_off) = base_off.checked_add(d64)
                && new_off <= u64::from(func.slots[slot.index()].size)
            {
                map.insert(inst.result, (slot, new_off));
                progress = true;
            } else if inst.op == Opcode::Bitcast
                && !ops.is_empty()
                && func.value_type(inst.result) == Some(TypeId::PTR)
                && let Some(&entry) = map.get(&ValueId::new(ops[0]))
            {
                map.insert(inst.result, entry);
                progress = true;
            }
        }
    }
    map
}

fn is_ptr_step_one(func: &Function, v: ValueId, base: ValueId) -> bool {
    let Some(m) = func.value_meta(v) else {
        return false;
    };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = func.insts.get(m.def as usize) else {
        return false;
    };
    if inst.op != Opcode::PtrOffset {
        return false;
    }
    let ops = func.inst_raw_operands(inst);
    ops.len() >= 2
        && ValueId::new(ops[0]) == base
        && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 1)
}

fn is_int_step_one(func: &Function, v: ValueId, base: ValueId) -> bool {
    let Some(m) = func.value_meta(v) else {
        return false;
    };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = func.insts.get(m.def as usize) else {
        return false;
    };
    if inst.op != Opcode::Add {
        return false;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return false;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    (a == base && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
        || (b == base && const_int_of(func, a).is_some_and(|(c, _)| c == 1))
}

fn find_dominating_word_store(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    pre: BlockId,
    slot: SlotId,
    word_ty: TypeId,
    slot_ptrs: &FxHashMap<ValueId, (SlotId, u64)>,
) -> Option<ValueId> {
    let mut cur = pre;
    for _ in 0..6 {
        let insts: Vec<InstId> = func.block_insts(cur).collect();
        for &iid in insts.iter().rev() {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) && ops.len() >= 2 => {
                    let dst = ValueId::new(ops[0]);
                    let val = ValueId::new(ops[1]);
                    if slot_ptrs.get(&dst) == Some(&(slot, 0)) {
                        if func.value_type(val) != Some(word_ty) {
                            return None;
                        }
                        // Verify `val` dominates `pre`.
                        let dom_ok = func.value_meta(val).is_some_and(|m| {
                            m.flags.contains(ValueFlags::IS_PARAM)
                                || ({
                                    let dbb = func.inst_links[m.def as usize].block;
                                    dbb.is_valid() && dom.dominates(dbb, pre)
                                })
                        });
                        return dom_ok.then_some(val);
                    }
                    // Conservative: any store to another offset of `slot` or unknown pointer kills.
                    if slot_ptrs.get(&dst).is_some_and(|&(s, _)| s == slot) {
                        return None;
                    }
                    // Disjoint stack slot stores cannot alias `slot`.
                    let disjoint_other_slot = slot_ptrs.contains_key(&dst)
                        || crate::analysis::ptr_base_slot(func, dst)
                            .is_some_and(|s| s != slot);
                    if !disjoint_other_slot {
                        return None;
                    }
                }
                Opcode::Call
                | Opcode::Invoke
                | Opcode::IndirectCall
                | Opcode::TailCall
                | Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicStore
                | Opcode::AtomicRmw
                | Opcode::AtomicCmpXchg
                | Opcode::InlineAsm
                | Opcode::InlineAsmBr => return None,
                _ => {}
            }
        }
        let preds = cfg.preds(cur);
        if preds.len() != 1 || preds[0] == cur {
            break;
        }
        cur = preds[0];
    }
    None
}

/// Decodes `cond` (peeling `Not` / `Xor(_, 1)`) as a byte comparison `b == K` or `b != K`.
fn match_byte_cmp(func: &Function, mut cond: ValueId, byte_val: ValueId) -> Option<BytePred> {
    let mut invert = false;
    for _ in 0..3 {
        let m = func.value_meta(cond)?;
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts.get(m.def as usize)?;
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::Not if !ops.is_empty() => {
                invert = !invert;
                cond = ValueId::new(ops[0]);
            }
            Opcode::Xor if ops.len() >= 2 => {
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                if const_int_of(func, b).is_some_and(|(c, _)| (c & 1) == 1) {
                    invert = !invert;
                    cond = a;
                } else if const_int_of(func, a).is_some_and(|(c, _)| (c & 1) == 1) {
                    invert = !invert;
                    cond = b;
                } else {
                    return None;
                }
            }
            Opcode::ICmp if ops.len() >= 2 => {
                let mut pred = ICmpPred::from_u16(inst.aux)?;
                if invert {
                    pred = invert_icmp(pred);
                }
                if !matches!(pred, ICmpPred::Eq | ICmpPred::Ne) {
                    return None;
                }
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                let c_val = if a == byte_val {
                    const_int_of(func, b)?.0
                } else if b == byte_val {
                    const_int_of(func, a)?.0
                } else {
                    return None;
                };
                if c_val > 255 {
                    return None;
                }
                let k = c_val as u8;
                return Some(if pred == ICmpPred::Eq {
                    BytePred::Eq(k)
                } else {
                    BytePred::Ne(k)
                });
            }
            _ => return None,
        }
    }
    None
}

#[inline]
fn invert_icmp(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Sge => ICmpPred::Slt,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Uge => ICmpPred::Ult,
    }
}

#[inline]
fn swap_icmp(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Eq,
        ICmpPred::Ne => ICmpPred::Ne,
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
    }
}

fn invert_byte_pred(p: BytePred) -> BytePred {
    match p {
        BytePred::Eq(k) => BytePred::Ne(k),
        BytePred::Ne(k) => BytePred::Eq(k),
    }
}

fn analyze_word_scan_loop(
    func: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    slot_ptrs: &FxHashMap<ValueId, (SlotId, u64)>,
) -> Option<WordScanPlan> {
    if !lp.children.is_empty() || lp.blocks.len() > 3 || lp.latches.len() != 1 {
        return None;
    }
    let hdr = lp.header;
    if hdr.index() == 0 || func.blocks[hdr.index()].region.is_valid() {
        return None;
    }
    let latch = lp.latches[0];
    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let hdr_preds = cfg.preds(hdr);
    if hdr_preds.len() != 2 {
        return None;
    }
    let pre = if hdr_preds[0] == latch && !loop_set.contains(&hdr_preds[1]) {
        hdr_preds[1]
    } else if hdr_preds[1] == latch && !loop_set.contains(&hdr_preds[0]) {
        hdr_preds[0]
    } else {
        return None;
    };
    let pre_last = func.blocks[pre.index()].last_inst;
    if !pre_last.is_valid() {
        return None;
    }
    let pre_term = func.insts[pre_last.index()];
    if !matches!(pre_term.op, Opcode::Jump | Opcode::Branch | Opcode::Switch)
        || func
            .terminator_succs(&pre_term)
            .into_iter()
            .filter(|&s| s == hdr)
            .count()
            != 1
    {
        return None;
    }

    // 1. Scan all loop blocks: allow only pure ops + a single non-volatile `I8` Load.
    let mut single_load: Option<(BlockId, InstId, ValueId, ValueId)> = None;
    let mut loop_defs: FxHashSet<ValueId> = FxHashSet::default();
    let mut exit_branches: Vec<(BlockId, ValueId, BlockId, BlockId, bool)> = Vec::new();

    for &bb in &lp.blocks {
        if func.blocks[bb.index()].region.is_valid() {
            return None;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.result.is_valid() {
                loop_defs.insert(inst.result);
            }
            match inst.op {
                Opcode::Phi => {
                    if bb != hdr {
                        return None;
                    }
                }
                Opcode::Load => {
                    if inst.flags.contains(InstFlags::VOLATILE)
                        || func.value_type(inst.result) != Some(TypeId::I8)
                        || single_load.is_some()
                    {
                        return None;
                    }
                    let ptr = ValueId::new(*func.inst_raw_operands(&inst).first()?);
                    single_load = Some((bb, iid, ptr, inst.result));
                }
                Opcode::Branch => {
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() < 3 {
                        return None;
                    }
                    let cond = ValueId::new(ops[0]);
                    let t = BlockId::new(ops[1]);
                    let e = BlockId::new(ops[2]);
                    let t_in = loop_set.contains(&t);
                    let e_in = loop_set.contains(&e);
                    if t_in != e_in {
                        // `(src_bb, cond, exit_bb, in_loop_bb, exit_when_true)`
                        if !t_in {
                            exit_branches.push((bb, cond, t, e, true));
                        } else {
                            exit_branches.push((bb, cond, e, t, false));
                        }
                    } else if !t_in && !e_in {
                        return None;
                    }
                }
                Opcode::Jump
                | Opcode::ConstInt
                | Opcode::ConstZero
                | Opcode::PtrOffset
                | Opcode::Add
                | Opcode::Sub
                | Opcode::ICmp
                | Opcode::Not
                | Opcode::Xor
                | Opcode::ZExt
                | Opcode::Trunc
                | Opcode::Bitcast => {}
                _ => return None,
            }
        }
    }

    let (_, _, load_ptr, load_val) = single_load?;
    if exit_branches.len() != 2 {
        return None;
    }

    // 2. Parse header Phis: `ptr_phi`, optional shadow `next_phi`, optional `idx_phi`.
    let mut ptr_phi_info: Option<(ValueId, SlotId, ValueId, ValueId)> = None;
    let mut next_phi_info: Option<(ValueId, SlotId, ValueId)> = None;
    let mut idx_phi_info: Option<(ValueId, TypeId, ValueId)> = None;

    for iid in func.block_insts(hdr) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let incs = func.phi_incomings(&inst);
        if incs.len() != 2 {
            return None;
        }
        let (mut pre_v, mut latch_v) = (ValueId::INVALID, ValueId::INVALID);
        for &(pb, pv) in &incs {
            if pb == pre {
                pre_v = pv;
            } else if pb == latch {
                latch_v = pv;
            } else {
                return None;
            }
        }
        if !pre_v.is_valid() || !latch_v.is_valid() {
            return None;
        }
        let pty = func.value_type(inst.result)?;
        if pty == TypeId::PTR {
            let &(slot, off) = slot_ptrs.get(&pre_v)?;
            if off == 0 && ptr_phi_info.is_none() {
                ptr_phi_info = Some((inst.result, slot, pre_v, latch_v));
            } else if off == 1 && next_phi_info.is_none() {
                next_phi_info = Some((inst.result, slot, latch_v));
            } else {
                return None;
            }
        } else if matches!(pty, TypeId::I32 | TypeId::I64)
            && idx_phi_info.is_none()
            && const_int_of(func, pre_v).is_some_and(|(c, _)| c == 0)
            && is_int_step_one(func, latch_v, inst.result)
        {
            idx_phi_info = Some((inst.result, pty, latch_v));
        } else {
            return None;
        }
    }

    let (ptr_phi, slot, base_ptr, ptr_latch_v) = ptr_phi_info?;
    if load_ptr != ptr_phi {
        return None;
    }
    let word_bytes = u64::from(func.slots[slot.index()].size);
    let word_ty = match word_bytes {
        4 => TypeId::I32,
        8 => TypeId::I64,
        _ => return None,
    };

    // Validate pointer recurrence (direct `+1` or via shadow `next_phi` starting at `slot + 1`).
    let ptr_next_val = if let Some((nphi, nslot, nlatch)) = next_phi_info {
        if nslot != slot || ptr_latch_v != nphi || !is_ptr_step_one(func, nlatch, nphi) {
            return None;
        }
        nphi
    } else if is_ptr_step_one(func, ptr_latch_v, ptr_phi) {
        ptr_latch_v
    } else {
        return None;
    };

    // 3. Identify the byte-match exit and the N-byte bound exit.
    let mut match_exit: Option<(BlockId, BlockId, BytePred)> = None;
    let mut bound_exit: Option<(BlockId, BlockId)> = None;

    for &(src_bb, cond, exit_bb, _stay_bb, exit_on_true) in &exit_branches {
        if let Some(raw_pred) = match_byte_cmp(func, cond, load_val) {
            if match_exit.is_some() {
                return None;
            }
            let pred = if exit_on_true {
                raw_pred
            } else {
                invert_byte_pred(raw_pred)
            };
            match_exit = Some((src_bb, exit_bb, pred));
            continue;
        }
        // Check loop bound comparison against `slot + word_bytes` or `idx_next == word_bytes`.
        let cm = func.value_meta(cond)?;
        if cm.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let cmp = func.insts.get(cm.def as usize)?;
        if cmp.op != Opcode::ICmp {
            return None;
        }
        let mut pred = ICmpPred::from_u16(cmp.aux)?;
        if !exit_on_true {
            pred = invert_icmp(pred);
        }
        // `pred` now holds iff exiting to `not_found_bb` (exhausted).
        let cops = func.inst_raw_operands(cmp);
        if cops.len() < 2 {
            return None;
        }
        let (a, b) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        let end_ptr_match = |lhs: ValueId, rhs: ValueId, p: ICmpPred| -> bool {
            if slot_ptrs.get(&rhs) != Some(&(slot, word_bytes)) {
                return false;
            }
            let bottom_ok = lhs == ptr_next_val && matches!(p, ICmpPred::Eq | ICmpPred::Uge);
            let top_ok = lhs == ptr_phi
                && src_bb == hdr
                && matches!(p, ICmpPred::Eq | ICmpPred::Uge);
            bottom_ok || top_ok
        };
        let idx_bound_match = |lhs: ValueId, rhs: ValueId, p: ICmpPred| -> bool {
            let Some((iphi, _, inext)) = idx_phi_info else {
                return false;
            };
            let Some((c, _)) = const_int_of(func, rhs) else {
                return false;
            };
            let bottom_ok = lhs == inext
                && c == u128::from(word_bytes)
                && matches!(p, ICmpPred::Eq | ICmpPred::Uge);
            let top_ok = lhs == iphi
                && src_bb == hdr
                && c == u128::from(word_bytes)
                && matches!(p, ICmpPred::Eq | ICmpPred::Uge);
            bottom_ok || top_ok
        };
        let is_bound = end_ptr_match(a, b, pred)
            || end_ptr_match(b, a, swap_icmp(pred))
            || idx_bound_match(a, b, pred)
            || idx_bound_match(b, a, swap_icmp(pred));
        if is_bound && bound_exit.is_none() {
            bound_exit = Some((src_bb, exit_bb));
        } else {
            return None;
        }
    }

    let (match_src, found_bb, pred) = match_exit?;
    let (bound_src, not_found_bb) = bound_exit?;
    if found_bb == not_found_bb {
        // Same target for both exits is rare; keep SSA Phi update unambiguous.
        return None;
    }

    // 4. Find the dominating `Store(slot+0, word_val)` before the loop.
    let word_val = find_dominating_word_store(func, cfg, dom, pre, slot, word_ty, slot_ptrs)?;

    // 5. Verify all external uses of loop-defined values are cleanly rewritable.
    let allowed_vals: [Option<ValueId>; 3] = [
        Some(ptr_phi),
        idx_phi_info.map(|(v, _, _)| v),
        Some(load_val),
    ];
    let found_sole_pred = cfg.preds(found_bb) == [match_src];
    let nf_sole_pred = cfg.preds(not_found_bb) == [bound_src];
    let mut direct_found_uses: Vec<(InstId, ValueId)> = Vec::new();
    let mut direct_not_found_uses: Vec<(InstId, ValueId)> = Vec::new();
    let mut phi_found_uses: Vec<(InstId, BlockId, ValueId)> = Vec::new();
    let mut phi_not_found_uses: Vec<(InstId, BlockId, ValueId)> = Vec::new();

    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            let mut ok = true;
            if inst.op == Opcode::Phi {
                for (pbb, pv) in func.phi_incomings(&inst) {
                    if !loop_defs.contains(&pv) {
                        continue;
                    }
                    if !allowed_vals.contains(&Some(pv)) {
                        return None;
                    }
                    if (bb == found_bb && pbb == match_src)
                        || (bb == not_found_bb && pbb == bound_src && pv != load_val)
                    {
                        // Rewritten together with its predecessor edge by `patch_exit_phis`.
                    } else if found_sole_pred && dom.dominates(found_bb, pbb) {
                        phi_found_uses.push((iid, pbb, pv));
                    } else if nf_sole_pred && pv != load_val && dom.dominates(not_found_bb, pbb) {
                        phi_not_found_uses.push((iid, pbb, pv));
                    } else {
                        return None;
                    }
                }
            } else {
                for_each_inst_value_use(func, &inst, |u| {
                    if !loop_defs.contains(&u) {
                        return;
                    }
                    if !allowed_vals.contains(&Some(u)) {
                        ok = false;
                        return;
                    }
                    if found_sole_pred && dom.dominates(found_bb, bb) {
                        direct_found_uses.push((iid, u));
                    } else if nf_sole_pred && u != load_val && dom.dominates(not_found_bb, bb) {
                        direct_not_found_uses.push((iid, u));
                    } else {
                        ok = false;
                    }
                });
                if !ok {
                    return None;
                }
            }
        }
    }

    Some(WordScanPlan {
        pre,
        hdr,
        loop_set,
        base_ptr,
        word_val,
        word_ty,
        word_bytes,
        pred,
        ptr_phi,
        idx_phi: idx_phi_info.map(|(v, ty, _)| (v, ty)),
        load_val,
        match_src,
        found_bb,
        bound_src,
        not_found_bb,
        direct_found_uses,
        direct_not_found_uses,
        phi_found_uses,
        phi_not_found_uses,
    })
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: TypeId, val: u128) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(val));
    let vid = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn append_unop(func: &mut Function, bb: BlockId, op: Opcode, ty: TypeId, src: ValueId) -> ValueId {
    let (s, l) = func.push_operands(&[src.raw()]);
    let vid = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
    let iid = func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: s,
            ops_len: l,
            aux: 0,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn append_binop(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    ty: TypeId,
    lhs: ValueId,
    rhs: ValueId,
) -> ValueId {
    let (s, l) = func.push_operands(&[lhs.raw(), rhs.raw()]);
    let vid = func.alloc_value(func.insts.len() as u32, ty, ValueFlags::NONE);
    let iid = func.append_inst(
        bb,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: s,
            ops_len: l,
            aux: 0,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn append_icmp(
    func: &mut Function,
    bb: BlockId,
    pred: ICmpPred,
    lhs: ValueId,
    rhs: ValueId,
) -> ValueId {
    let (s, l) = func.push_operands(&[lhs.raw(), rhs.raw()]);
    let vid = func.alloc_value(func.insts.len() as u32, TypeId::I1, ValueFlags::NONE);
    let iid = func.append_inst(
        bb,
        Inst {
            op: Opcode::ICmp,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: s,
            ops_len: l,
            aux: pred as u16,
        },
    );
    func.values[vid.index()].def = iid.raw();
    vid
}

fn append_jump(func: &mut Function, bb: BlockId, target: BlockId) {
    let (s, l) = func.push_operands(&[target.raw()]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: s,
            ops_len: l,
            aux: 0,
        },
    );
}

fn append_branch(
    func: &mut Function,
    bb: BlockId,
    cond: ValueId,
    t_bb: BlockId,
    e_bb: BlockId,
) {
    let (s, l) = func.push_operands(&[cond.raw(), t_bb.raw(), e_bb.raw()]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Branch,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start: s,
            ops_len: l,
            aux: 0,
        },
    );
}

fn splat_byte(k: u8, bytes: u64) -> u128 {
    let lo_mask: u128 = if bytes == 8 {
        0x0101_0101_0101_0101
    } else {
        0x0101_0101
    };
    u128::from(k) * lo_mask
}

fn rewrite_word_scan(func: &mut Function, p: &WordScanPlan) {
    let dispatch_bb = func.create_block();
    let found_bridge = func.create_block();
    let nf_bridge = func.create_block();
    let cold = func.blocks[p.hdr.index()].cold;
    let region = func.blocks[p.hdr.index()].region;
    for bb in [dispatch_bb, found_bridge, nf_bridge] {
        func.blocks[bb.index()].cold = cold;
        func.blocks[bb.index()].region = region;
    }

    // 1. Retarget `pre -> hdr` to `pre -> dispatch_bb`.
    replace_terminator_target(func, p.pre, p.hdr, dispatch_bb);

    // 2. Build `dispatch_bb`: compute `match_word` and branch `match_word == 0 ? nf_bridge : found_bridge`.
    let lo_mask: u128 = if p.word_bytes == 8 {
        0x0101_0101_0101_0101
    } else {
        0x0101_0101
    };
    let hi_mask: u128 = if p.word_bytes == 8 {
        0x8080_8080_8080_8080
    } else {
        0x8080_8080
    };
    let match_word = match p.pred {
        BytePred::Ne(0) => p.word_val,
        BytePred::Ne(k) => {
            let ck = append_const_int(func, dispatch_bb, p.word_ty, splat_byte(k, p.word_bytes));
            append_binop(func, dispatch_bb, Opcode::Xor, p.word_ty, p.word_val, ck)
        }
        BytePred::Eq(k) => {
            let x = if k == 0 {
                p.word_val
            } else {
                let ck =
                    append_const_int(func, dispatch_bb, p.word_ty, splat_byte(k, p.word_bytes));
                append_binop(func, dispatch_bb, Opcode::Xor, p.word_ty, p.word_val, ck)
            };
            let c_lo = append_const_int(func, dispatch_bb, p.word_ty, lo_mask);
            let c_hi = append_const_int(func, dispatch_bb, p.word_ty, hi_mask);
            let sub = append_binop(func, dispatch_bb, Opcode::Sub, p.word_ty, x, c_lo);
            let not_x = append_unop(func, dispatch_bb, Opcode::Not, p.word_ty, x);
            let a1 = append_binop(func, dispatch_bb, Opcode::And, p.word_ty, sub, not_x);
            append_binop(func, dispatch_bb, Opcode::And, p.word_ty, a1, c_hi)
        }
    };
    let c0 = append_const_int(func, dispatch_bb, p.word_ty, 0);
    let is_zero = append_icmp(func, dispatch_bb, ICmpPred::Eq, match_word, c0);
    append_branch(func, dispatch_bb, is_zero, nf_bridge, found_bridge);

    // 3. Build `found_bridge`: `idx = ctz(match_word) >> 3`, derive optional `ptr` / `byte`.
    let ctz = append_unop(func, found_bridge, Opcode::Ctz, p.word_ty, match_word);
    let c3 = append_const_int(func, found_bridge, p.word_ty, 3);
    let idx_w = append_binop(func, found_bridge, Opcode::LShr, p.word_ty, ctz, c3);

    let idx_found = p.idx_phi.map(|(_, ity)| {
        if ity == p.word_ty {
            idx_w
        } else if ity == TypeId::I64 {
            append_unop(func, found_bridge, Opcode::ZExt, TypeId::I64, idx_w)
        } else {
            append_unop(func, found_bridge, Opcode::Trunc, TypeId::I32, idx_w)
        }
    });
    let idx_i64 = if p.word_ty == TypeId::I64 {
        idx_w
    } else {
        append_unop(func, found_bridge, Opcode::ZExt, TypeId::I64, idx_w)
    };
    let ptr_found = append_binop(
        func,
        found_bridge,
        Opcode::PtrOffset,
        TypeId::PTR,
        p.base_ptr,
        idx_i64,
    );
    // Compute matched byte directly from `word_val` via shift (`(word >> (idx << 3)) as u8`)
    // so the stack slot can become completely dead even if the matched byte is used!
    let byte_found = {
        let sh = append_binop(func, found_bridge, Opcode::Shl, p.word_ty, idx_w, c3);
        let shifted = append_binop(func, found_bridge, Opcode::LShr, p.word_ty, p.word_val, sh);
        append_unop(func, found_bridge, Opcode::Trunc, TypeId::I8, shifted)
    };
    append_jump(func, found_bridge, p.found_bb);

    // 4. Build `nf_bridge`: constants `N` and `PtrOffset(base_ptr, N)` if needed.
    let idx_nf = p
        .idx_phi
        .map(|(_, ity)| append_const_int(func, nf_bridge, ity, u128::from(p.word_bytes)));
    let cn64 = append_const_int(func, nf_bridge, TypeId::I64, u128::from(p.word_bytes));
    let ptr_nf = append_binop(
        func,
        nf_bridge,
        Opcode::PtrOffset,
        TypeId::PTR,
        p.base_ptr,
        cn64,
    );
    append_jump(func, nf_bridge, p.not_found_bb);

    // 5. Rewrite Phis in `found_bb` and `not_found_bb`.
    let patch_exit_phis = |func: &mut Function,
                           exit_bb: BlockId,
                           old_pred: BlockId,
                           new_pred: BlockId,
                           repl_ptr: ValueId,
                           repl_idx: Option<ValueId>,
                           repl_byte: Option<ValueId>| {
        let phis: Vec<InstId> = func
            .block_insts(exit_bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        for phi_iid in phis {
            let inst = func.insts[phi_iid.index()];
            let start = inst.ops_start as usize;
            let len = inst.ops_len as usize;
            let mut j = 0usize;
            while j + 1 < len {
                if func.operand_pool[start + j] == old_pred.raw() {
                    func.operand_pool[start + j] = new_pred.raw();
                    let cur_v = ValueId::new(func.operand_pool[start + j + 1]);
                    if cur_v == p.ptr_phi {
                        func.operand_pool[start + j + 1] = repl_ptr.raw();
                    } else if let (Some((iphi, _)), Some(ri)) = (p.idx_phi, repl_idx)
                        && cur_v == iphi
                    {
                        func.operand_pool[start + j + 1] = ri.raw();
                    } else if let Some(rb) = repl_byte
                        && cur_v == p.load_val
                    {
                        func.operand_pool[start + j + 1] = rb.raw();
                    }
                }
                j += 2;
            }
        }
    };
    patch_exit_phis(
        func,
        p.found_bb,
        p.match_src,
        found_bridge,
        ptr_found,
        idx_found,
        Some(byte_found),
    );
    patch_exit_phis(
        func,
        p.not_found_bb,
        p.bound_src,
        nf_bridge,
        ptr_nf,
        idx_nf,
        None,
    );

    // 6. Rewrite direct dominated uses and downstream Phi incoming values outside the loop.
    let map_found = |old_v: ValueId| -> Option<ValueId> {
        if old_v == p.ptr_phi {
            Some(ptr_found)
        } else if let (Some((iphi, _)), Some(ri)) = (p.idx_phi, idx_found)
            && old_v == iphi
        {
            Some(ri)
        } else if old_v == p.load_val {
            Some(byte_found)
        } else {
            None
        }
    };
    let map_nf = |old_v: ValueId| -> Option<ValueId> {
        if old_v == p.ptr_phi {
            Some(ptr_nf)
        } else if let (Some((iphi, _)), Some(ri)) = (p.idx_phi, idx_nf)
            && old_v == iphi
        {
            Some(ri)
        } else {
            None
        }
    };
    for &(uiid, old_v) in &p.direct_found_uses {
        if let Some(new_v) = map_found(old_v) {
            replace_use_in_inst(func, uiid, old_v, new_v);
        }
    }
    for &(uiid, old_v) in &p.direct_not_found_uses {
        if let Some(new_v) = map_nf(old_v) {
            replace_use_in_inst(func, uiid, old_v, new_v);
        }
    }
    let patch_downstream_phi = |func: &mut Function, phi_iid: InstId, pred_bb: BlockId, old_v: ValueId, new_v: ValueId| {
        let inst = func.insts[phi_iid.index()];
        let start = inst.ops_start as usize;
        let len = inst.ops_len as usize;
        let mut j = 0usize;
        while j + 1 < len {
            if func.operand_pool[start + j] == pred_bb.raw()
                && func.operand_pool[start + j + 1] == old_v.raw()
            {
                func.operand_pool[start + j + 1] = new_v.raw();
            }
            j += 2;
        }
    };
    for &(phi_iid, pred_bb, old_v) in &p.phi_found_uses {
        if let Some(new_v) = map_found(old_v) {
            patch_downstream_phi(func, phi_iid, pred_bb, old_v, new_v);
        }
    }
    for &(phi_iid, pred_bb, old_v) in &p.phi_not_found_uses {
        if let Some(new_v) = map_nf(old_v) {
            patch_downstream_phi(func, phi_iid, pred_bb, old_v, new_v);
        }
    }
    // 7. Disconnect the now-unreachable loop blocks so `verify_function` sees no stale
    //    predecessor edges or Phi entries before `CfgSimplifyPass` prunes them.
    for &lbb in &p.loop_set {
        let insts: Vec<InstId> = func.block_insts(lbb).collect();
        for iid in insts {
            func.unlink_inst(iid);
        }
        func.append_inst(
            lbb,
            Inst {
                op: Opcode::Unreachable,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: 0,
                ops_len: 0,
                aux: 0,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, Opcode, TypeId,
        verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    use crate::fuzz::diff_check_module;
    use crate::passes::{CfgSimplifyPass, DseAdcePass, SmallConstLoopUnrollPass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    fn build_word_scan_module(
        target: TargetSpec,
        word_bytes: u32,
        pred: ICmpPred,
        key: u8,
        shadow_next: bool,
    ) -> (wz_ir::Module, wz_ir::FuncId) {
        let word_ty = if word_bytes == 8 {
            TypeId::I64
        } else {
            TypeId::I32
        };
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "httparse_word_scan",
            vec![word_ty],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let w = b.param(0);
            let slot = b.create_slot(word_bytes, word_bytes);
            let b_pre = b.create_block();
            let b_hdr = b.create_block();
            let b_latch = b.create_block();
            let b_found = b.create_block();
            let b_nf = b.create_block();
            let b_join = b.create_block();

            b.switch_to_block(b_pre);
            let s0 = b.addr_of_slot(slot);
            b.store(s0, w, word_bytes);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let cn = b.const_int(TypeId::I64, u128::from(word_bytes));
            let s1 = b.ptr_offset(s0, c1);
            let send = b.ptr_offset(s0, cn);
            let ck = b.const_int(TypeId::I8, u128::from(key));
            b.jump(b_hdr);

            b.switch_to_block(b_hdr);
            let (p_phi, ptr) = b.phi(TypeId::PTR, &[(b_pre, s0)]);
            let next_pair = if shadow_next {
                Some(b.phi(TypeId::PTR, &[(b_pre, s1)]))
            } else {
                None
            };
            let (i_phi, idx) = b.phi(TypeId::I64, &[(b_pre, c0)]);
            let byte = b.load(ptr, TypeId::I8, 1);
            let hit = b.icmp(pred, byte, ck);
            b.branch(hit, b_found, b_latch);

            b.switch_to_block(b_latch);
            let next_idx = b.add(idx, c1);
            let (check_ptr, next_p_for_ptr, next_p_for_shadow) =
                if let Some((_, nptr)) = next_pair {
                    let nn = b.ptr_offset(nptr, c1);
                    (nptr, nptr, Some(nn))
                } else {
                    let np = b.ptr_offset(ptr, c1);
                    (np, np, None)
                };
            b.add_phi_incoming(p_phi, b_latch, next_p_for_ptr);
            if let (Some((nphi, _)), Some(nn)) = (next_pair, next_p_for_shadow) {
                b.add_phi_incoming(nphi, b_latch, nn);
            }
            b.add_phi_incoming(i_phi, b_latch, next_idx);
            let done = b.icmp(ICmpPred::Eq, check_ptr, send);
            b.branch(done, b_nf, b_hdr);

            b.switch_to_block(b_found);
            b.jump(b_join);

            b.switch_to_block(b_nf);
            b.jump(b_join);

            b.switch_to_block(b_join);
            let (_, res) = b.phi(TypeId::I64, &[(b_found, idx), (b_nf, cn)]);
            b.ret(&[res]);
            b.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        (m, fid)
    }

    #[test]
    fn rewrites_64bit_and_32bit_word_slot_scans_to_ctz_with_exact_parity() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cases = [
            (8u32, ICmpPred::Ne, 0u8, true),
            (8u32, ICmpPred::Eq, 0u8, true),
            (8u32, ICmpPred::Eq, 0x3au8, false),
            (8u32, ICmpPred::Ne, 0xffu8, false),
            (4u32, ICmpPred::Ne, 0u8, true),
            (4u32, ICmpPred::Eq, 0u8, false),
        ];
        let vals64: [u64; 12] = [
            0,
            0x0000_0000_0000_0001,
            0x0000_0000_0000_8000,
            0x0000_0000_00ff_0000,
            0x0102_0304_0506_0708,
            0xffff_ffff_ffff_ffff,
            0x0101_0001_0101_0101,
            0x8080_8080_8080_8080,
            0x00ff_ffff_ffff_ffff,
            0x3a01_0203_0405_0607,
            0x0102_3a03_0405_0607,
            0x0000_0000_0000_003a,
        ];
        for (wb, pred, key, shadow) in cases {
            let (before, fid) = build_word_scan_module(target, wb, pred, key, shadow);
            let mut after = before.clone();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let mut pipe = OptPipeline::empty(cfg);
            pipe.add_function_pass(SmallConstLoopUnrollPass);
            pipe.add_function_pass(CfgSimplifyPass);
            pipe.add_function_pass(DseAdcePass);
            pipe.run_module(&mut after, None).unwrap();
            verify_module(&after).unwrap();

            let f = after.defined_func(fid).unwrap();
            let has_ctz = (0..f.blocks.len()).any(|bi| {
                f.block_insts(wz_ir::BlockId::from_usize(bi))
                    .any(|i| f.insts[i.index()].op == Opcode::Ctz)
            });
            let has_load = (0..f.blocks.len()).any(|bi| {
                f.block_insts(wz_ir::BlockId::from_usize(bi))
                    .any(|i| f.insts[i.index()].op == Opcode::Load)
            });
            assert!(has_ctz, "expected Ctz rewrite for ({wb}, {pred:?}, {key})");
            assert!(!has_load, "stack byte Load must be completely eliminated");

            for &v in &vals64 {
                let arg = if wb == 8 {
                    InterpValue::i64(v as i64)
                } else {
                    InterpValue::i32(v as u32 as i32)
                };
                diff_check_module(&before, &after, fid, &[arg], InterpConfig::default()).unwrap();
            }
        }
    }
}
