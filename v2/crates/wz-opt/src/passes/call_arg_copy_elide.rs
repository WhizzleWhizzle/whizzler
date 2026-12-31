//! Dead-after-call staging-slot `Memcpy` elision (`MemCpyOpt` call-arg forwarding).
//!
//! When Rust moves a non-trivial stack value (`HeaderName`, `HeaderValue`, `Bytes`, etc.)
//! into a by-value call argument, MIR frequently lowers the move as:
//! ```text
//! lifetime_start %s_tmp
//! %tmp = slot_addr %s_tmp
//! memcpy %tmp, %src, N, align A
//! invoke @callee(..., %tmp, ...) to %normal unwind %unwind
//! %normal:
//!   lifetime_end %s_tmp
//!   lifetime_end %s_src
//! ```
//! When `%s_tmp` is used exclusively by that `memcpy` and that single call argument,
//! `%s_src` has identical size and sufficient alignment, `%s_src` is not aliased by any
//! other argument or intervening operation, and `%s_src` is provably dead on BOTH normal
//! return (`lifetime_end %s_src` before any access) and unwind (e.g. drop-flag `Phi` in
//! `%unwind` skips dropping `%s_src`), we forward `%src` directly into the call/invoke
//! and delete the redundant staging `memcpy`.

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, Function, ICmpPred, InstFlags, InstId, Module, Opcode, SlotId, ValueId};

use crate::passes::util::{
    const_int_of, for_each_inst_value_use, mask_bits, replace_use_in_inst, sign_extend_bits,
    unlink_inst_clean,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
};
use wz_target::OptLevel;

const MAX_NORMAL_SCAN_BLOCKS: usize = 16;
const MAX_UNWIND_SCAN_BLOCKS: usize = 32;

/// Forwards dead-after-call staging-slot `Memcpy` arguments directly to their source slot.
#[derive(Clone, Copy, Debug, Default)]
pub struct CallArgCopyElidePass;

impl FunctionPass for CallArgCopyElidePass {
    fn name(&self) -> &'static str {
        "call-arg-copy-elide"
    }

    fn run(
        &self,
        func: &mut Function,
        _module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
            || func.slots.len() < 2
        {
            return Ok(PreservedAnalyses::ALL);
        }

        // Fast pre-scan: skip functions with no `Memcpy`.
        let mut memcpy_sites: Vec<(BlockId, InstId)> = Vec::new();
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            for iid in func.block_insts(bb) {
                if func.insts[iid.index()].op == Opcode::Memcpy {
                    memcpy_sites.push((bb, iid));
                }
            }
        }
        if memcpy_sites.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        // Map every `AddrOfSlot` value (and transitive `PtrOffset`/`Bitcast`) to its `SlotId`,
        // and collect per-slot use lists & escape flags.
        let mut val_slot: FxHashMap<ValueId, SlotId> = FxHashMap::default();
        let mut direct_slot_addr: FxHashMap<ValueId, SlotId> = FxHashMap::default();
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::AddrOfSlot
                    && inst.result.is_valid()
                    && let Some(&sraw) = func.inst_raw_operands(&inst).first()
                {
                    let s = SlotId::new(sraw);
                    if s.index() < func.slots.len() {
                        val_slot.insert(inst.result, s);
                        direct_slot_addr.insert(inst.result, s);
                    }
                }
            }
        }
        for _ in 0..4 {
            let mut added = false;
            for bi in 0..func.blocks.len() {
                for iid in func.block_insts(BlockId::from_usize(bi)) {
                    let inst = func.insts[iid.index()];
                    if matches!(inst.op, Opcode::PtrOffset | Opcode::Bitcast)
                        && inst.result.is_valid()
                        && let Some(&braw) = func.inst_raw_operands(&inst).first()
                        && let Some(&s) = val_slot.get(&ValueId::new(braw))
                        && val_slot.insert(inst.result, s).is_none()
                    {
                        added = true;
                    }
                }
            }
            if !added {
                break;
            }
        }

        // Record every instruction that references each slot (excluding LifetimeStart/End).
        let mut slot_uses: Vec<Vec<(BlockId, InstId)>> = vec![Vec::new(); func.slots.len()];
        let mut slot_lifetimes: Vec<Vec<InstId>> = vec![Vec::new(); func.slots.len()];
        let mut slot_addr_captured: Vec<bool> = vec![false; func.slots.len()];
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                let ops = func.inst_raw_operands(&inst);
                match inst.op {
                    Opcode::AddrOfSlot => {}
                    Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                        if let Some(&sraw) = ops.first() {
                            let si = SlotId::new(sraw).index();
                            if si < func.slots.len() {
                                slot_lifetimes[si].push(iid);
                            }
                        }
                    }
                    Opcode::PtrOffset | Opcode::Bitcast => {
                        for &raw in ops.iter().skip(1) {
                            if let Some(&s) = val_slot.get(&ValueId::new(raw)) {
                                slot_addr_captured[s.index()] = true;
                                slot_uses[s.index()].push((bb, iid));
                            }
                        }
                    }
                    Opcode::Store => {
                        if let Some(&praw) = ops.first()
                            && let Some(&s) = val_slot.get(&ValueId::new(praw))
                        {
                            slot_uses[s.index()].push((bb, iid));
                        }
                        if let Some(&vraw) = ops.get(1)
                            && let Some(&s) = val_slot.get(&ValueId::new(vraw))
                        {
                            slot_addr_captured[s.index()] = true;
                            slot_uses[s.index()].push((bb, iid));
                        }
                    }
                    Opcode::PtrToInt => {
                        if let Some(&raw) = ops.first()
                            && let Some(&s) = val_slot.get(&ValueId::new(raw))
                        {
                            slot_addr_captured[s.index()] = true;
                            slot_uses[s.index()].push((bb, iid));
                        }
                    }
                    _ => {
                        let mut seen = [SlotId::INVALID; 4];
                        let mut n = 0usize;
                        for_each_inst_value_use(func, &inst, |v| {
                            if let Some(&s) = val_slot.get(&v)
                                && !seen[..n].contains(&s)
                            {
                                if n < seen.len() {
                                    seen[n] = s;
                                    n += 1;
                                }
                                slot_uses[s.index()].push((bb, iid));
                            }
                        });
                    }
                }
            }
        }

        let cfg_info = analyses.cfg(func).clone();
        let mut changed = false;
        let mut consumed_srcs: FxHashSet<SlotId> = FxHashSet::default();

        for (bb, mc_iid) in memcpy_sites {
            if !cfg_info.is_reachable(bb) || func.inst_links[mc_iid.index()].block != bb {
                continue;
            }
            let mc_inst = func.insts[mc_iid.index()];
            if mc_inst.flags.contains(InstFlags::VOLATILE) {
                continue;
            }
            let mc_ops = func.inst_raw_operands(&mc_inst);
            if mc_ops.len() < 3 {
                continue;
            }
            let dst_v = ValueId::new(mc_ops[0]);
            let src_v = ValueId::new(mc_ops[1]);
            let len_v = ValueId::new(mc_ops[2]);
            let (Some(&tmp_slot), Some(&src_slot)) =
                (direct_slot_addr.get(&dst_v), direct_slot_addr.get(&src_v))
            else {
                continue;
            };
            if tmp_slot == src_slot
                || consumed_srcs.contains(&src_slot)
                || slot_addr_captured[tmp_slot.index()]
                || slot_addr_captured[src_slot.index()]
            {
                continue;
            }
            let Some((len_c, _)) = const_int_of(func, len_v) else {
                continue;
            };
            let tmp_size = func.slots[tmp_slot.index()].size;
            let tmp_align = func.slots[tmp_slot.index()].align;
            let src_size = func.slots[src_slot.index()].size;
            let src_align = func.slots[src_slot.index()].align;
            if u128::from(tmp_size) != len_c || src_size != tmp_size || src_align < tmp_align {
                continue;
            }

            // `%s_tmp` must have EXACTLY 2 non-lifetime uses in the entire function:
            // `mc_iid` (this `Memcpy`) and a single `Call`/`Invoke` in the SAME block `bb`!
            let tmp_uses = &slot_uses[tmp_slot.index()];
            if tmp_uses.len() != 2 {
                continue;
            }
            let Some(&(call_bb, call_iid)) = tmp_uses.iter().find(|&&(_, u)| u != mc_iid) else {
                continue;
            };
            if call_bb != bb {
                continue;
            }
            let call_inst = func.insts[call_iid.index()];
            if !matches!(call_inst.op, Opcode::Call | Opcode::Invoke) {
                continue;
            }
            let call_ops = func.inst_raw_operands(&call_inst);
            let arg_start = if call_inst.op == Opcode::Invoke { 2 } else { 0 };
            let mut tmp_arg_count = 0usize;
            let mut src_in_call = false;
            for &raw in call_ops.iter().skip(arg_start) {
                let v = ValueId::new(raw);
                if v == dst_v {
                    tmp_arg_count += 1;
                }
                if val_slot.get(&v) == Some(&src_slot) {
                    src_in_call = true;
                }
            }
            // Reject if `tmp_slot` is passed twice or `src_slot` is already passed to the same call.
            if tmp_arg_count != 1 || src_in_call {
                continue;
            }

            // Walk forward from `mc_iid` to `call_iid` in `bb`: no intervening instruction may
            // reference `src_slot` or `tmp_slot` (or be another call/store that could alias).
            let mut found_call = false;
            let mut safe_between = true;
            let mut cur = func.inst_links[mc_iid.index()].next;
            while cur.is_valid() {
                if cur == call_iid {
                    found_call = true;
                    break;
                }
                let inst = func.insts[cur.index()];
                match inst.op {
                    Opcode::AddrOfSlot
                    | Opcode::ConstInt
                    | Opcode::ConstZero
                    | Opcode::ConstUndef
                    | Opcode::PtrOffset
                    | Opcode::Bitcast => {}
                    Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                        if let Some(&sraw) = func.inst_raw_operands(&inst).first()
                            && (SlotId::new(sraw) == src_slot || SlotId::new(sraw) == tmp_slot)
                        {
                            safe_between = false;
                            break;
                        }
                    }
                    Opcode::Memcpy => {
                        // Allow sibling staging memcpy (e.g. copying HeaderValue right after HeaderName)
                        // as long as it doesn't write `src_slot` or `tmp_slot`.
                        let ops = func.inst_raw_operands(&inst);
                        if ops
                            .first()
                            .and_then(|&r| val_slot.get(&ValueId::new(r)))
                            .is_some_and(|&s| s == src_slot || s == tmp_slot)
                        {
                            safe_between = false;
                            break;
                        }
                    }
                    _ => {
                        safe_between = false;
                        break;
                    }
                }
                cur = func.inst_links[cur.index()].next;
            }
            if !found_call || !safe_between {
                continue;
            }

            // Verify `src_slot` is provably dead on BOTH normal continuation and unwind edge!
            let normal_dead = if call_inst.op == Opcode::Call {
                src_dead_after_inst_in_block(func, bb, call_iid, src_slot, &val_slot)
            } else {
                let normal_bb = BlockId::new(call_ops[0]);
                src_dead_from_block_start(func, normal_bb, src_slot, &val_slot)
            };
            if !normal_dead {
                continue;
            }

            if call_inst.op == Opcode::Invoke {
                let unwind_bb = BlockId::new(call_ops[1]);
                if !src_dead_along_unwind_edge(func, bb, unwind_bb, src_slot, &val_slot) {
                    continue;
                }
            }

            // All soundness checks passed! Forward `src_v` into `call_iid` and delete `mc_iid`.
            replace_use_in_inst(func, call_iid, dst_v, src_v);
            unlink_inst_clean(func, mc_iid);
            for &lt_iid in &slot_lifetimes[tmp_slot.index()] {
                if func.inst_links[lt_iid.index()].block.is_valid() {
                    unlink_inst_clean(func, lt_iid);
                }
            }
            consumed_srcs.insert(src_slot);
            changed = true;
        }

        if changed {
            Ok(PreservedAnalyses::CFG_ONLY.union(PreservedAnalyses::CALL_GRAPH))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

fn inst_touches_slot(
    func: &Function,
    iid: InstId,
    slot: SlotId,
    val_slot: &FxHashMap<ValueId, SlotId>,
) -> bool {
    let inst = func.insts[iid.index()];
    if matches!(
        inst.op,
        Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd
    ) {
        return false;
    }
    let mut hit = false;
    for_each_inst_value_use(func, &inst, |v| {
        if val_slot.get(&v) == Some(&slot) {
            hit = true;
        }
    });
    hit
}

fn is_lifetime_end_of(func: &Function, iid: InstId, slot: SlotId) -> bool {
    let inst = func.insts[iid.index()];
    inst.op == Opcode::LifetimeEnd
        && func
            .inst_raw_operands(&inst)
            .first()
            .is_some_and(|&r| SlotId::new(r) == slot)
}

/// Checks that scanning forward from immediately after `after_iid` in `bb` hits
/// `LifetimeEnd(slot)` (or `Return`/`Unreachable`) before any use of `slot`.
fn src_dead_after_inst_in_block(
    func: &Function,
    bb: BlockId,
    after_iid: InstId,
    slot: SlotId,
    val_slot: &FxHashMap<ValueId, SlotId>,
) -> bool {
    let mut cur = func.inst_links[after_iid.index()].next;
    while cur.is_valid() {
        if is_lifetime_end_of(func, cur, slot) {
            return true;
        }
        if inst_touches_slot(func, cur, slot, val_slot) {
            return false;
        }
        let next = func.inst_links[cur.index()].next;
        if next.is_invalid() {
            let term = func.insts[cur.index()];
            return match term.op {
                Opcode::Return | Opcode::Unreachable | Opcode::Trap | Opcode::Resume => true,
                Opcode::Jump => func
                    .inst_raw_operands(&term)
                    .first()
                    .is_some_and(|&t| src_dead_from_block_start(func, BlockId::new(t), slot, val_slot)),
                _ => false,
            };
        }
        cur = next;
    }
    let _ = bb;
    false
}

/// Checks that starting at `start_bb`, every forward CFG path (`Jump`, `Branch`, `Switch`,
/// and `Invoke` normal + unwind edges) hits `LifetimeEnd(slot)` or function exit before any
/// use of `slot`.
fn src_dead_from_block_start(
    func: &Function,
    start_bb: BlockId,
    slot: SlotId,
    val_slot: &FxHashMap<ValueId, SlotId>,
) -> bool {
    let mut queue: VecDeque<BlockId> = VecDeque::new();
    queue.push_back(start_bb);
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut count = 0usize;

    while let Some(cur_bb) = queue.pop_front() {
        if !visited.insert(cur_bb) {
            continue;
        }
        count += 1;
        if count > MAX_NORMAL_SCAN_BLOCKS || cur_bb.index() >= func.blocks.len() {
            return false;
        }
        let mut cur = func.blocks[cur_bb.index()].first_inst;
        let last = func.blocks[cur_bb.index()].last_inst;
        let mut killed = false;
        while cur.is_valid() {
            if is_lifetime_end_of(func, cur, slot) {
                killed = true;
                break;
            }
            if inst_touches_slot(func, cur, slot, val_slot) {
                return false;
            }
            if cur == last {
                let term = func.insts[cur.index()];
                let ops = func.inst_raw_operands(&term);
                match term.op {
                    Opcode::Return
                    | Opcode::Unreachable
                    | Opcode::Trap
                    | Opcode::Resume
                    | Opcode::TailCall => {}
                    Opcode::Jump => {
                        let Some(&t) = ops.first() else {
                            return false;
                        };
                        queue.push_back(BlockId::new(t));
                    }
                    Opcode::Branch if ops.len() >= 3 => {
                        queue.push_back(BlockId::new(ops[1]));
                        queue.push_back(BlockId::new(ops[2]));
                    }
                    Opcode::Invoke if ops.len() >= 2 => {
                        let norm = BlockId::new(ops[0]);
                        let unw = BlockId::new(ops[1]);
                        if !src_dead_along_unwind_edge(func, cur_bb, unw, slot, val_slot) {
                            return false;
                        }
                        queue.push_back(norm);
                    }
                    Opcode::Switch => {
                        let Some(sw) = func.aux_switches.get(term.aux as usize) else {
                            return false;
                        };
                        let Some(&def_bb) = ops.get(1) else {
                            return false;
                        };
                        queue.push_back(BlockId::new(def_bb));
                        for &(_, target) in &sw.cases {
                            queue.push_back(target);
                        }
                    }
                    _ => return false,
                }
                break;
            }
            cur = func.inst_links[cur.index()].next;
        }
        if !killed && last.is_invalid() {
            return false;
        }
    }
    true
}

/// Verifies that along `call_bb -> unwind_bb`, `slot` is never accessed on any reachable
/// unwind block, symbolically resolving constant drop-flag `Phi`s and `Branch`es along the edge
/// (so Rust's shared cleanup landing pads that check `drop_flag == 0` prove `slot` is untouched).
fn src_dead_along_unwind_edge(
    func: &Function,
    call_bb: BlockId,
    unwind_bb: BlockId,
    slot: SlotId,
    val_slot: &FxHashMap<ValueId, SlotId>,
) -> bool {
    type UnwindState = (BlockId, BlockId, FxHashMap<ValueId, (u128, u8)>);
    let mut queue: VecDeque<UnwindState> = VecDeque::new();
    queue.push_back((call_bb, unwind_bb, FxHashMap::default()));
    let mut visited_count = 0usize;
    let mut seen_blocks: FxHashSet<BlockId> = FxHashSet::default();

    while let Some((prev_bb, bb, mut consts)) = queue.pop_front() {
        if !seen_blocks.insert(bb) {
            continue;
        }
        visited_count += 1;
        if visited_count > MAX_UNWIND_SCAN_BLOCKS || bb.index() >= func.blocks.len() {
            return false;
        }

        let mut cur = func.blocks[bb.index()].first_inst;
        let last = func.blocks[bb.index()].last_inst;
        let mut killed = false;
        while cur.is_valid() {
            if is_lifetime_end_of(func, cur, slot) {
                killed = true;
                break;
            }
            if inst_touches_slot(func, cur, slot, val_slot) {
                return false;
            }
            let inst = func.insts[cur.index()];
            let ops = func.inst_raw_operands(&inst);
            if cur == last {
                match inst.op {
                    Opcode::Return
                    | Opcode::Resume
                    | Opcode::Unreachable
                    | Opcode::Trap
                    | Opcode::TailCall => {}
                    Opcode::Jump => {
                        if let Some(&t) = ops.first() {
                            queue.push_back((bb, BlockId::new(t), consts));
                        }
                    }
                    Opcode::Branch if ops.len() >= 3 => {
                        let cv = ValueId::new(ops[0]);
                        let t_bb = BlockId::new(ops[1]);
                        let f_bb = BlockId::new(ops[2]);
                        let eval = consts.get(&cv).copied().or_else(|| const_int_of(func, cv));
                        match eval {
                            Some((bits, _)) if (bits & 1) != 0 => {
                                queue.push_back((bb, t_bb, consts));
                            }
                            Some(_) => {
                                queue.push_back((bb, f_bb, consts));
                            }
                            None => {
                                queue.push_back((bb, t_bb, consts.clone()));
                                queue.push_back((bb, f_bb, consts));
                            }
                        }
                    }
                    Opcode::Invoke if ops.len() >= 2 => {
                        queue.push_back((bb, BlockId::new(ops[0]), consts.clone()));
                        queue.push_back((bb, BlockId::new(ops[1]), consts));
                    }
                    Opcode::Switch if ops.len() >= 2 => {
                        let kv = ValueId::new(ops[0]);
                        let def_bb = BlockId::new(ops[1]);
                        let Some(sw) = func.aux_switches.get(inst.aux as usize) else {
                            return false;
                        };
                        if let Some((k, _)) =
                            consts.get(&kv).copied().or_else(|| const_int_of(func, kv))
                        {
                            let tgt = sw
                                .cases
                                .iter()
                                .find_map(|&(ck, tb)| (ck == k).then_some(tb))
                                .unwrap_or(def_bb);
                            queue.push_back((bb, tgt, consts));
                        } else {
                            queue.push_back((bb, def_bb, consts.clone()));
                            for &(_, tb) in &sw.cases {
                                queue.push_back((bb, tb, consts.clone()));
                            }
                        }
                    }
                    _ => return false,
                }
                break;
            }
            // Track drop-flag constants through `Phi`, `Trunc`, `ZExt`, `And`, `ICmp`.
            match inst.op {
                Opcode::Phi => {
                    let mut inc = None;
                    func.for_each_phi_incoming(&inst, |p, v| {
                        if inc.is_none() && p == prev_bb {
                            inc = Some(v);
                        }
                    });
                    if let Some(iv) = inc
                        && let Some(c) = consts.get(&iv).copied().or_else(|| const_int_of(func, iv))
                    {
                        consts.insert(inst.result, c);
                    }
                }
                Opcode::Trunc | Opcode::ZExt | Opcode::SExt if !ops.is_empty() => {
                    let s = ValueId::new(ops[0]);
                    if let Some((a, aw)) = consts.get(&s).copied().or_else(|| const_int_of(func, s))
                        && let Some(dw) = func.value_type(inst.result).and_then(|t| t.int_bits())
                    {
                        let v = match inst.op {
                            Opcode::Trunc => mask_bits(a, dw),
                            Opcode::ZExt => mask_bits(mask_bits(a, aw), dw),
                            Opcode::SExt => mask_bits(sign_extend_bits(a, aw) as u128, dw),
                            _ => unreachable!(),
                        };
                        consts.insert(inst.result, (v, dw));
                    }
                }
                Opcode::And | Opcode::Or | Opcode::Xor if ops.len() >= 2 => {
                    let (l, r) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    if let (Some((a, wa)), Some((b, _))) = (
                        consts.get(&l).copied().or_else(|| const_int_of(func, l)),
                        consts.get(&r).copied().or_else(|| const_int_of(func, r)),
                    ) {
                        let v = match inst.op {
                            Opcode::And => a & b,
                            Opcode::Or => a | b,
                            Opcode::Xor => a ^ b,
                            _ => unreachable!(),
                        };
                        consts.insert(inst.result, (mask_bits(v, wa), wa));
                    }
                }
                Opcode::Not if !ops.is_empty() => {
                    let s = ValueId::new(ops[0]);
                    if let Some((a, wa)) = consts.get(&s).copied().or_else(|| const_int_of(func, s))
                    {
                        consts.insert(inst.result, (mask_bits(!a, wa), wa));
                    }
                }
                Opcode::ICmp if ops.len() >= 2 => {
                    let (l, r) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    if let Some(pred) = ICmpPred::from_u16(inst.aux)
                        && let (Some((a, wa)), Some((b, wb))) = (
                            consts.get(&l).copied().or_else(|| const_int_of(func, l)),
                            consts.get(&r).copied().or_else(|| const_int_of(func, r)),
                        )
                        && wa == wb
                    {
                        let ua = mask_bits(a, wa);
                        let ub = mask_bits(b, wb);
                        let sa = sign_extend_bits(ua, wa);
                        let sb = sign_extend_bits(ub, wb);
                        let bres = match pred {
                            ICmpPred::Eq => ua == ub,
                            ICmpPred::Ne => ua != ub,
                            ICmpPred::Ult => ua < ub,
                            ICmpPred::Ule => ua <= ub,
                            ICmpPred::Ugt => ua > ub,
                            ICmpPred::Uge => ua >= ub,
                            ICmpPred::Slt => sa < sb,
                            ICmpPred::Sle => sa <= sb,
                            ICmpPred::Sgt => sa > sb,
                            ICmpPred::Sge => sa >= sb,
                        };
                        consts.insert(inst.result, (u128::from(bres), 1));
                    }
                }
                _ => {}
            }
            cur = func.inst_links[cur.index()].next;
        }
        let _ = killed;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::CallArgCopyElidePass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{ModuleBuilder, Opcode, Signature, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn forwards_dead_after_invoke_staging_memcpy_with_drop_flag_phi() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![], CallingConv::C),
        );
        let append_fn = mb.declare_extern(
            "header_map_append",
            Signature::new(vec![TypeId::PTR, TypeId::PTR, TypeId::PTR], vec![TypeId::I1], CallingConv::Rust),
        );
        let drop_hdr = mb.declare_extern(
            "drop_header_name",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "parse_header_stage_copy",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            fb.func_mut().meta.personality = Some(pers);
            let (map_p, v) = (fb.param(0), fb.param(1));
            let s_src = fb.create_slot(32, 8);
            let s_tmp = fb.create_slot(32, 8);
            let s_val = fb.create_slot(40, 8);
            let s_val_tmp = fb.create_slot(40, 8);

            let bb0 = fb.create_block();
            let bb_ok = fb.create_block();
            let bb_lp = fb.create_block();
            let bb_drop = fb.create_block();
            let bb_res = fb.create_block();
            let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();

            fb.switch_to_block(bb0);
            fb.lifetime_start(s_src);
            fb.lifetime_start(s_val);
            let p_src = fb.addr_of_slot(s_src);
            let p_val = fb.addr_of_slot(s_val);
            fb.store(p_src, v, 8);
            fb.store(p_val, v, 8);

            fb.lifetime_start(s_tmp);
            let p_tmp = fb.addr_of_slot(s_tmp);
            let c32 = fb.const_int(TypeId::I64, 32);
            fb.memcpy(p_tmp, p_src, c32, 8, false);
            fb.lifetime_start(s_val_tmp);
            let p_val_tmp = fb.addr_of_slot(s_val_tmp);
            let c40 = fb.const_int(TypeId::I64, 40);
            fb.memcpy(p_val_tmp, p_val, c40, 8, false);
            let flag0 = fb.const_int(TypeId::I8, 0);
            let (_, res) = fb.invoke(
                append_fn,
                &[map_p, p_tmp, p_val_tmp],
                TypeId::I1,
                bb_ok,
                bb_lp,
                None,
                None,
            );

            fb.switch_to_block(bb_ok);
            fb.lifetime_end(s_val_tmp);
            fb.lifetime_end(s_tmp);
            fb.lifetime_end(s_val);
            fb.lifetime_end(s_src);
            fb.ret(&[res.unwrap()]);

            fb.switch_to_block(bb_lp);
            let (_, flag) = fb.phi(TypeId::I8, &[(bb0, flag0)]);
            let (_, lp) = fb.landingpad(lp_ty, pers, true, vec![]);
            let exn = fb.extract_result(lp, 0);
            let need_drop = fb.cast(Opcode::Trunc, flag, TypeId::I1);
            fb.branch(need_drop, bb_drop, bb_res);

            fb.switch_to_block(bb_drop);
            fb.call(drop_hdr, &[p_src], TypeId::VOID, None, None);
            fb.jump(bb_res);

            fb.switch_to_block(bb_res);
            fb.resume(exn);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CallArgCopyElidePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(fid).unwrap();
        let memcpys = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Memcpy)
            .count();
        assert_eq!(memcpys, 0, "both dead-after-invoke staging memcpys must be elided");
    }

    #[test]
    fn rejects_staging_memcpy_when_src_slot_used_after_call() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let consume = mb.declare_extern(
            "consume_byval",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "keep_live_src_copy",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let v = fb.param(0);
            let s_src = fb.create_slot(16, 8);
            let s_tmp = fb.create_slot(16, 8);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let p_src = fb.addr_of_slot(s_src);
            fb.store(p_src, v, 8);
            let p_tmp = fb.addr_of_slot(s_tmp);
            let c16 = fb.const_int(TypeId::I64, 16);
            fb.memcpy(p_tmp, p_src, c16, 8, false);
            fb.call(consume, &[p_tmp], TypeId::VOID, None, None);
            // `s_src` is still read AFTER the call, so forwarding would alias mutation!
            let out = fb.load(p_src, TypeId::I64, 8);
            fb.ret(&[out]);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(CallArgCopyElidePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let f = m.defined_func(fid).unwrap();
        let memcpys = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Memcpy)
            .count();
        assert_eq!(memcpys, 1, "must NOT elide memcpy when src_slot is still read after call");
    }
}
