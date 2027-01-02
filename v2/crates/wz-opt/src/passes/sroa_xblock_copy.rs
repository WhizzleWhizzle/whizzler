//! Dominating cross-block `Memcpy` copy-chain forwarding (`sroa_xblock_copy`).
//!
//! Generalizes `sroa_sparse_copy::forward_same_block_memcpy_chain` across clean dominating
//! CFG diamonds (such as OOM/null-check branches after `___rust_alloc` in `Box::new`,
//! `JoinSet::spawn`, and `Request`/`Response` construction):
//!
//! ```text
//! bb1: Memcpy(tmp_slot + off1, src_ptr, N)
//!      p = Call ___rust_alloc(...)
//!      Branch(p != null, bb2, oom_bb)
//! bb2: Memcpy(dst_ptr, tmp_slot + off2, M)   (off2 >= off1, off2 + M <= off1 + N)
//!   => Memcpy(dst_ptr, src_ptr + (off2 - off1), M)
//! ```
//!
//! Eliminates intermediate 160-496B stack staging copies across allocator OOM checks so
//! downstream DSE/SROA deletes `tmp_slot` and the first `Memcpy` completely.

use std::collections::VecDeque;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{BlockId, CallTarget, Function, Inst, InstFlags, InstId, Module, Opcode, SlotId, TypeId, ValueFlags, ValueId};

use super::sparse_copy::is_mem_barrier_op;
use super::super::{EscapeKind, SlotPtrInfo, batch_unlink_insts_clean, const_int_of};
use crate::analysis::{AllocatorKind, CfgInfo, DomTree, classify_callee_allocator};
use crate::pipeline::FunctionAnalysisCache;

const MAX_SCAN_BLOCKS: usize = 512;

fn is_fresh_alloc_ptr(func: &Function, module: Option<&Module>, mut v: ValueId) -> bool {
    for _ in 0..4 {
        let Some(meta) = func.value_meta(v) else {
            return false;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let Some(inst) = func.insts.get(meta.def as usize) else {
            return false;
        };
        match inst.op {
            Opcode::Bitcast | Opcode::PtrOffset => {
                let Some(&raw) = func.inst_raw_operands(inst).first() else {
                    return false;
                };
                v = ValueId::new(raw);
            }
            Opcode::Call | Opcode::Invoke => {
                let Some(m) = module else {
                    return false;
                };
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    return false;
                };
                let CallTarget::Direct(cid) = cd.target else {
                    return false;
                };
                return matches!(
                    classify_callee_allocator(m, cid),
                    Some(AllocatorKind::Alloc | AllocatorKind::AllocZeroed)
                );
            }
            _ => return false,
        }
    }
    false
}

fn is_alloc_only_call(func: &Function, module: Option<&Module>, inst: &Inst) -> bool {
    if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
        return false;
    }
    let (Some(m), Some(cd)) = (module, func.aux_calls.get(inst.aux as usize)) else {
        return false;
    };
    let CallTarget::Direct(cid) = cd.target else {
        return false;
    };
    matches!(
        classify_callee_allocator(m, cid),
        Some(AllocatorKind::Alloc | AllocatorKind::AllocZeroed)
    )
}

/// Collects uncaptured, strictly read-only `NO_ALIAS` pointer parameters along with their
/// `PtrOffset`/`Bitcast` derived-value map. Any value derived from such a parameter cannot be
/// mutated by any store or call in `func` and is disjoint from every `Memcpy` destination.
fn collect_readonly_noalias_params(
    func: &Function,
    live_insts: &[InstId],
) -> (FxHashSet<ValueId>, FxHashMap<ValueId, ValueId>) {
    let mut ro: FxHashSet<ValueId> = FxHashSet::default();
    let mut param_of: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for (idx, &p) in func.params.iter().enumerate() {
        if p.is_valid()
            && func.value_type(p) == Some(TypeId::PTR)
            && crate::analysis::alias::param_is_noalias(func, idx as u32)
        {
            ro.insert(p);
            param_of.insert(p, p);
        }
    }
    if ro.is_empty() {
        return (ro, param_of);
    }
    for _ in 0..4 {
        let mut added = false;
        for &iid in live_insts {
            let inst = &func.insts[iid.index()];
            if matches!(inst.op, Opcode::PtrOffset | Opcode::Bitcast)
                && inst.result.is_valid()
                && let Some(&raw) = func.inst_raw_operands(inst).first()
                && let Some(&root) = param_of.get(&ValueId::new(raw))
                && param_of.insert(inst.result, root).is_none()
            {
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    for &iid in live_insts {
        let inst = &func.insts[iid.index()];
        let ops = func.inst_raw_operands(inst);
        match inst.op {
            Opcode::PtrOffset | Opcode::Bitcast => {
                for &raw in ops.iter().skip(1) {
                    if let Some(&root) = param_of.get(&ValueId::new(raw)) {
                        ro.remove(&root);
                    }
                }
            }
            Opcode::Load => {
                if inst.flags.contains(InstFlags::VOLATILE)
                    && let Some(&raw) = ops.first()
                    && let Some(&root) = param_of.get(&ValueId::new(raw))
                {
                    ro.remove(&root);
                }
            }
            Opcode::Memcpy | Opcode::Memmove => {
                if let Some(&raw) = ops.first()
                    && let Some(&root) = param_of.get(&ValueId::new(raw))
                {
                    ro.remove(&root);
                }
                for &raw in ops.iter().skip(2) {
                    if let Some(&root) = param_of.get(&ValueId::new(raw)) {
                        ro.remove(&root);
                    }
                }
            }
            Opcode::ICmp => {}
            _ => {
                crate::passes::util::for_each_inst_value_use(func, inst, |v| {
                    if let Some(&root) = param_of.get(&v) {
                        ro.remove(&root);
                    }
                });
            }
        }
        if ro.is_empty() {
            break;
        }
    }
    (ro, param_of)
}

/// Returns `true` if `inst` may overwrite `tmp_slot`, or (when `src_slot` is `Some(s)`)
/// overwrite `s`, or (when `src_slot` is `None` and `src_ro_param` is `None`) perform any write
/// to non-`NoEscape`-slot memory.
#[allow(clippy::too_many_arguments)]
fn inst_may_clobber(
    func: &Function,
    module: Option<&Module>,
    inst: &Inst,
    tmp_slot: SlotId,
    src_slot: Option<SlotId>,
    src_ro_param: Option<ValueId>,
    (escapes, untraced): (&[EscapeKind], &[bool]),
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
) -> bool {
    let ops = func.inst_raw_operands(inst);
    match inst.op {
        Opcode::Store | Opcode::Memcpy | Opcode::Memmove | Opcode::Memset | Opcode::VecMaskedStore => {
            if inst.flags.contains(InstFlags::VOLATILE) {
                return true;
            }
            let Some(&dst_raw) = ops.first() else {
                return true;
            };
            let dst = ValueId::new(dst_raw);
            if let Some(info) = ptr_map.get(&dst) {
                if info.slot == tmp_slot || src_slot == Some(info.slot) {
                    return true;
                }
                if !untraced[info.slot.index()] && escapes[info.slot.index()] == EscapeKind::NoEscape {
                    return false;
                }
            }
            // Unknown stores cannot reach a fully traced uncaptured slot or a strictly read-only
            // uncaptured `NO_ALIAS` parameter.
            src_slot.is_none() && src_ro_param.is_none()
        }
        Opcode::Call | Opcode::Invoke | Opcode::IndirectCall | Opcode::TailCall => {
            // Even a nocapture call may write through its arguments.
            if (escapes[tmp_slot.index()] == EscapeKind::ArgEscape
                || src_slot.is_some_and(|s| escapes[s.index()] == EscapeKind::ArgEscape))
                && ops.iter().skip(if inst.op == Opcode::Invoke { 2 } else { 0 }).any(|&raw| {
                    ptr_map.get(&ValueId::new(raw)).is_some_and(|p| {
                        p.slot == tmp_slot || Some(p.slot) == src_slot
                    })
                })
            {
                return true;
            }
            if is_alloc_only_call(func, module, inst) {
                return false;
            }
            // Other calls may still mutate a non-slot, non-read-only-noalias source.
            src_slot.is_none() && src_ro_param.is_none()
        }
        Opcode::AtomicStore
        | Opcode::AtomicRmw
        | Opcode::AtomicCmpXchg
        | Opcode::Fence
        | Opcode::InlineAsm
        | Opcode::InlineAsmBr => true,
        Opcode::LifetimeEnd | Opcode::LifetimeStart => {
            if let Some(&raw) = ops.first() {
                let sl = SlotId::new(raw);
                if sl == tmp_slot
                    || src_slot == Some(sl)
                    || (src_slot.is_none() && src_ro_param.is_none() && untraced[sl.index()])
                {
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

/// Computes all blocks strictly between `start_bb` and `end_bb` on paths that do not re-enter
/// `start_bb` (returns `None` if any path reaching `end_bb` bypasses `start_bb` or cycles back).
fn collect_path_blocks(
    func: &Function,
    analyses: &mut FunctionAnalysisCache,
    start_bb: BlockId,
    end_bb: BlockId,
) -> Option<Vec<BlockId>> {
    let n = func.blocks.len();
    let cfg = analyses.cfg(func);
    let mut visited = vec![false; n];
    let mut q = VecDeque::new();
    let mut mid = Vec::new();
    visited[end_bb.index()] = true;
    q.push_back(end_bb);
    while let Some(bb) = q.pop_front() {
        for &p in cfg.preds(bb) {
            if p == start_bb {
                continue;
            }
            if p == end_bb {
                return None;
            }
            if p.index() < n && !visited[p.index()] {
                visited[p.index()] = true;
                mid.push(p);
                q.push_back(p);
            }
        }
    }
    let dom = analyses.dom_tree(func);
    if !mid.iter().all(|&b| dom.dominates(start_bb, b)) {
        return None;
    }
    Some(mid)
}

fn insert_ptr_offset_before(func: &mut Function, before: InstId, base: ValueId, delta: u64) -> ValueId {
    if delta == 0 {
        return base;
    }
    let c = crate::passes::util::insert_const_int_before(func, before, TypeId::I64, u128::from(delta));
    let v = func.alloc_value(func.insts.len() as u32, TypeId::PTR, ValueFlags::NONE);
    let (os, ol) = func.push_operands(&[base.raw(), c.raw()]);
    let iid = func.insert_inst_before(
        before,
        Inst {
            op: Opcode::PtrOffset,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start: os,
            ops_len: ol,
            result: v,
        },
    );
    func.values[v.index()].def = iid.raw();
    v
}

/// Forwards cross-block dominating `Memcpy(tmp, src, N)` -> `Memcpy(dst, tmp + delta, M)`
/// chains into `Memcpy(dst, src + delta, M)`.
pub(super) fn forward_cross_block_memcpy_chain(
    func: &mut Function,
    module: Option<&Module>,
    analyses: &mut FunctionAnalysisCache,
    live_insts: &[InstId],
    escapes: &[EscapeKind],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    base_dq: &[bool],
) -> bool {
    if func.blocks.len() < 2 || func.blocks.len() > MAX_SCAN_BLOCKS || func.slots.is_empty() {
        return false;
    }

    if forward_traced(func, module, analyses, live_insts, escapes, ptr_map, base_dq, false) {
        return true;
    }
    if !escapes.contains(&EscapeKind::ArgEscape)
        || live_insts.iter().filter(|i| func.insts[i.index()].op == Opcode::Memcpy).nth(1).is_none()
    {
        return false;
    }

    // The ordinary tracer excludes ArgEscape. Relax only its root selection
    // here, never the escape facts used for alias or destination checks.
    let mut roots = escapes.to_vec();
    for e in &mut roots {
        if *e == EscapeKind::ArgEscape {
            *e = EscapeKind::NoEscape;
        }
    }
    let (map, dq) = super::super::trace_slot_pointers(
        func, live_insts, &roots, &mut super::super::SroaScratch::default(),
    );
    forward_traced(func, module, analyses, live_insts, escapes, &map, &dq, true)
}

fn disqualify_untraced_aliases(
    func: &Function,
    live_insts: &[InstId],
    map: &FxHashMap<ValueId, SlotPtrInfo>,
    dq: &mut [bool],
) {
    // Require a closed set of aliases for both slots. The tracer follows
    // constant PtrOffsets and rejects dynamic ones. Reject Phi, Select,
    // Bitcast and any other derivation it doesn't follow, even before the
    // first copy. Escape analysis already rejects capturing arguments.
    for &iid in live_insts {
        let inst = &func.insts[iid.index()];
        match inst.op {
            Opcode::PtrOffset | Opcode::Load | Opcode::Memcpy | Opcode::Memmove
            | Opcode::Memset | Opcode::Call | Opcode::Invoke => continue,
            Opcode::Store => {
                let value = ValueId::new(func.inst_raw_operands(inst)[1]);
                if let Some(info) = map.get(&value) {
                    dq[info.slot.index()] = true;
                }
            }
            _ => crate::passes::util::for_each_inst_value_use(func, inst, |v| {
                if let Some(info) = map.get(&v) {
                    dq[info.slot.index()] = true;
                }
            }),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_traced(
    func: &mut Function,
    module: Option<&Module>,
    analyses: &mut FunctionAnalysisCache,
    live_insts: &[InstId],
    escapes: &[EscapeKind],
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    base_dq: &[bool],
    arg_tmp: bool,
) -> bool {
    let tmp_kind = if arg_tmp { EscapeKind::ArgEscape } else { EscapeKind::NoEscape };
    struct McWrite {
        iid: InstId,
        bb: BlockId,
        tmp_slot: SlotId,
        tmp_off: u64,
        src_val: ValueId,
        src_slot: Option<SlotId>,
        src_ro_param: Option<ValueId>,
        len: u64,
        align: u32,
    }
    struct McRead {
        iid: InstId,
        bb: BlockId,
        dst_val: ValueId,
        tmp_slot: SlotId,
        tmp_off: u64,
        len: u64,
        align: u32,
    }

    let (ro_noalias_params, param_of) = if !arg_tmp {
        collect_readonly_noalias_params(func, live_insts)
    } else {
        (FxHashSet::default(), FxHashMap::default())
    };
    let mut writes_by_slot: FxHashMap<SlotId, Vec<McWrite>> = FxHashMap::default();
    let mut reads: Vec<McRead> = Vec::new();

    for &iid in live_insts {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Memcpy || inst.flags.contains(InstFlags::VOLATILE) {
            continue;
        }
        let ops = func.inst_raw_operands(&inst);
        if ops.len() < 4 {
            continue;
        }
        let dst = ValueId::new(ops[0]);
        let src = ValueId::new(ops[1]);
        let Some((len_bits, _)) = const_int_of(func, ValueId::new(ops[2])) else {
            continue;
        };
        let Ok(len) = u64::try_from(len_bits) else {
            continue;
        };
        if len == 0 {
            continue;
        }
        let align = ops[3].max(1);
        let bb = func.inst_links[iid.index()].block;

        if let Some(di) = ptr_map.get(&dst)
            && escapes.get(di.slot.index()).copied() == Some(tmp_kind)
            && !base_dq[di.slot.index()]
            && !func.slots[di.slot.index()].scalable
            && let Ok(tmp_off) = u64::try_from(di.offset)
        {
            let src_slot = ptr_map.get(&src).and_then(|si| {
                (si.slot != di.slot
                    && (arg_tmp || escapes[si.slot.index()] == EscapeKind::NoEscape)
                    && !base_dq[si.slot.index()]
                    && !func.slots[si.slot.index()].scalable)
                    .then_some(si.slot)
            });
            // The extended path requires a fully traced stack source.
            if (arg_tmp && src_slot.is_none()) || ptr_map.get(&src).is_some_and(|si| si.slot == di.slot) {
                continue;
            }
            let src_ro_param = if src_slot.is_none() {
                param_of
                    .get(&src)
                    .copied()
                    .filter(|p| ro_noalias_params.contains(p))
            } else {
                None
            };
            writes_by_slot.entry(di.slot).or_default().push(McWrite {
                iid,
                bb,
                tmp_slot: di.slot,
                tmp_off,
                src_val: src,
                src_slot,
                src_ro_param,
                len,
                align,
            });
        }
        if let Some(si) = ptr_map.get(&src)
            && escapes.get(si.slot.index()).copied() == Some(tmp_kind)
            && !base_dq[si.slot.index()]
            && !func.slots[si.slot.index()].scalable
            && ptr_map.get(&dst).is_none_or(|di| di.slot != si.slot)
            && let Ok(tmp_off) = u64::try_from(si.offset)
        {
            reads.push(McRead {
                iid,
                bb,
                dst_val: dst,
                tmp_slot: si.slot,
                tmp_off,
                len,
                align,
            });
        }
    }

    if writes_by_slot.is_empty() || reads.is_empty() {
        return false;
    }

    // NoEscape still permits local aliases through Select, Phi and Bitcast.
    // Check once per trace, before relying on any slot being disjoint.
    let mut untraced = vec![false; escapes.len()];
    disqualify_untraced_aliases(func, live_insts, ptr_map, &mut untraced);
    let facts = (escapes, untraced.as_slice());
    let mut rewrites: Vec<(InstId, ValueId, u64, u32, Option<SlotId>)> = Vec::new();
    let mut touched_reads: FxHashSet<InstId> = FxHashSet::default();

    for r in &reads {
        if untraced[r.tmp_slot.index()] || touched_reads.contains(&r.iid) {
            continue;
        }
        let Some(ws) = writes_by_slot.get(&r.tmp_slot) else {
            continue;
        };
        let mut chosen: Option<&McWrite> = None;
        for w in ws {
            if w.bb == r.bb || w.iid == r.iid {
                continue;
            }
            if r.tmp_off < w.tmp_off {
                continue;
            }
            let delta = r.tmp_off - w.tmp_off;
            if delta.checked_add(r.len).is_none_or(|end| end > w.len) {
                continue;
            }
            // Verify `dst` is provably disjoint from `src` (required for `Memcpy` non-overlap).
            let dst_disjoint = if let Some(ss) = w.src_slot {
                !untraced[ss.index()] && ptr_map.get(&r.dst_val).is_none_or(|di| di.slot != ss)
            } else if w.src_ro_param.is_some() {
                true
            } else {
                // Non-slot `src`: require `dst` to be a fresh allocation or a `NoEscape` stack slot.
                is_fresh_alloc_ptr(func, module, r.dst_val)
                    || ptr_map.get(&r.dst_val).is_some_and(|di| {
                        !untraced[di.slot.index()] && escapes[di.slot.index()] == EscapeKind::NoEscape
                    })
            };
            if !dst_disjoint {
                continue;
            }
            {
                let dom = analyses.dom_tree(func);
                if !dom.dominates(w.bb, r.bb) {
                    continue;
                }
            }
            let Some(mid_blocks) = collect_path_blocks(func, analyses, w.bb, r.bb) else {
                continue;
            };
            // Check no clobber after `w.iid` in `w.bb`.
            let mut clobbered = false;
            let mut cur = func.inst_links[w.iid.index()].next;
            while cur.is_valid() {
                if inst_may_clobber(func, module, &func.insts[cur.index()], w.tmp_slot, w.src_slot, w.src_ro_param, facts, ptr_map) {
                    clobbered = true;
                    break;
                }
                cur = func.inst_links[cur.index()].next;
            }
            if clobbered {
                continue;
            }
            // Check no clobber in intermediate blocks.
            'mid: for &mb in &mid_blocks {
                for iid in func.block_insts(mb) {
                    if inst_may_clobber(func, module, &func.insts[iid.index()], w.tmp_slot, w.src_slot, w.src_ro_param, facts, ptr_map) {
                        clobbered = true;
                        break 'mid;
                    }
                }
            }
            if clobbered {
                continue;
            }
            // Check no clobber before `r.iid` in `r.bb`.
            for iid in func.block_insts(r.bb) {
                if iid == r.iid {
                    break;
                }
                if inst_may_clobber(func, module, &func.insts[iid.index()], w.tmp_slot, w.src_slot, w.src_ro_param, facts, ptr_map) {
                    clobbered = true;
                    break;
                }
            }
            if clobbered {
                continue;
            }
            // Prefer the most immediately dominating write if multiple dominate `r.bb`.
            if let Some(prev) = chosen {
                let dom = analyses.dom_tree(func);
                if dom.dominates(prev.bb, w.bb) {
                    chosen = Some(w);
                }
            } else {
                chosen = Some(w);
            }
        }
        if let Some(w) = chosen {
            let delta = r.tmp_off - w.tmp_off;
            let eff_align = if delta == 0 {
                w.align.min(r.align).max(1)
            } else {
                let a = w.align.min(r.align).max(1);
                if delta % u64::from(a) == 0 { a } else { 1 }
            };
            rewrites.push((r.iid, w.src_val, delta, eff_align, w.src_slot));
            touched_reads.insert(r.iid);
        }
    }

    if rewrites.is_empty() {
        return false;
    }

    let mut extend_slots: Vec<SlotId> = Vec::new();
    for (r_iid, src_val, delta, eff_align, src_slot) in rewrites {
        let new_src = insert_ptr_offset_before(func, r_iid, src_val, delta);
        let base = func.insts[r_iid.index()].ops_start as usize;
        func.operand_pool[base + 1] = new_src.raw();
        func.operand_pool[base + 3] = eff_align;
        if let Some(ss) = src_slot
            && !extend_slots.contains(&ss)
        {
            extend_slots.push(ss);
        }
    }

    // Strip `LifetimeStart`/`LifetimeEnd` on any extended `src_slot` so stack coloring
    // never aliases its frame region before the forwarded `Memcpy`.
    if !extend_slots.is_empty() {
        let mut dead = Vec::new();
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
                    && let Some(&raw) = func.inst_raw_operands(&inst).first()
                    && extend_slots.contains(&SlotId::new(raw))
                {
                    dead.push(iid);
                }
            }
        }
        if !dead.is_empty() {
            batch_unlink_insts_clean(func, &dead);
        }
    }
    true
}

/// Validates same- or cross-block moved by-value arg forwarding: `mc_bb` dominates `call_bb`,
/// no intervening instruction on any path from `mc_iid` to `call_iid` is a call/barrier or
/// aliases `src_slot`/`arg_slot`, and no use of `src_slot` (including re-entering `mc_iid`)
/// is reachable after `mc_iid` without crossing a fresh `LifetimeStart(src_slot)`.
pub(super) fn can_forward_byval_moved_arg(
    func: &Function,
    (cfg, dom): (&CfgInfo, &DomTree),
    ptr_map: &FxHashMap<ValueId, SlotPtrInfo>,
    slot_uses: &[Vec<InstId>],
    pos_cache: &mut FxHashMap<BlockId, FxHashMap<InstId, usize>>,
    (arg_slot, src_slot): (SlotId, SlotId),
    (mc_iid, call_iid): (InstId, InstId),
) -> bool {
    let (mc_bb, call_bb) = (func.inst_links[mc_iid.index()].block, func.inst_links[call_iid.index()].block);
    if !cfg.is_reachable(mc_bb) || !cfg.is_reachable(call_bb) || !dom.dominates(mc_bb, call_bb) { return false; }
    let src_uses = &slot_uses[src_slot.index()];
    if src_uses.iter().any(|&u| !matches!(
        func.insts[u.index()].op,
        Opcode::PtrOffset | Opcode::Load | Opcode::Store | Opcode::Memcpy | Opcode::Memmove
            | Opcode::Memset | Opcode::Call | Opcode::Invoke
    )) { return false; }
    let mut pos_of = |bb: BlockId, id: InstId| {
        pos_cache.entry(bb)
            .or_insert_with(|| func.block_insts(bb).enumerate().map(|(i, x)| (x, i)).collect())
            .get(&id).copied()
    };
    let (Some(mc_pos), Some(call_pos)) = (pos_of(mc_bb, mc_iid), pos_of(call_bb, call_iid)) else { return false };
    if mc_bb == call_bb && mc_pos >= call_pos { return false; }
    let check_mid_inst = |iid: InstId| -> bool {
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        if is_mem_barrier_op(inst.op) { return false; }
        match inst.op {
            Opcode::LifetimeStart | Opcode::LifetimeEnd => ops.first().is_none_or(|&r| {
                let s = SlotId::new(r);
                s != src_slot && s != arg_slot
            }),
            Opcode::Store | Opcode::Memcpy | Opcode::Memmove | Opcode::Memset => ops.first().is_some_and(|&r| {
                ptr_map.get(&ValueId::new(r)).is_some_and(|i| i.slot != src_slot && i.slot != arg_slot)
            }),
            Opcode::Load => ops.first().is_none_or(|&r| ptr_map.get(&ValueId::new(r)).is_none_or(|i| i.slot != arg_slot)),
            _ => true,
        }
    };
    if mc_bb == call_bb {
        let mut cur = func.inst_links[mc_iid.index()].next;
        while cur.is_valid() && cur != call_iid {
            if !check_mid_inst(cur) { return false; }
            cur = func.inst_links[cur.index()].next;
        }
    } else {
        let mut between: FxHashSet<BlockId> = FxHashSet::default();
        let mut work = VecDeque::from([call_bb]);
        between.insert(call_bb);
        while let Some(b) = work.pop_front() {
            if b == mc_bb { continue; }
            for &p in cfg.preds(b) {
                if cfg.is_reachable(p) && between.insert(p) { work.push_back(p); }
            }
        }
        if !between.contains(&mc_bb) { return false; }
        for &b in &between {
            let mut seen_mc = b != mc_bb;
            for iid in func.block_insts(b) {
                if b == mc_bb && iid == mc_iid { seen_mc = true; continue; }
                if b == call_bb && iid == call_iid { break; }
                if seen_mc && !check_mid_inst(iid) { return false; }
            }
        }
    }
    let src_use_set: FxHashSet<InstId> = src_uses.iter().copied().collect();
    let mut cur = func.inst_links[mc_iid.index()].next;
    while cur.is_valid() {
        let inst = func.insts[cur.index()];
        if inst.op == Opcode::LifetimeStart && func.inst_raw_operands(&inst).first().copied() == Some(src_slot.raw()) {
            return true;
        }
        if src_use_set.contains(&cur) { return false; }
        cur = func.inst_links[cur.index()].next;
    }
    let nb = func.blocks.len();
    let mut has_src_use_bb = vec![false; nb];
    for &u in src_uses {
        let ub = func.inst_links[u.index()].block;
        if ub.is_valid() && ub.index() < nb { has_src_use_bb[ub.index()] = true; }
    }
    let mut reach_vis = vec![false; nb];
    let mut rq = VecDeque::new();
    let mut hits_use_bb = false;
    for &succ in cfg.succs(mc_bb) {
        if succ.index() < nb && !reach_vis[succ.index()] {
            reach_vis[succ.index()] = true;
            if has_src_use_bb[succ.index()] { hits_use_bb = true; break; }
            rq.push_back(succ);
        }
    }
    while !hits_use_bb && let Some(b) = rq.pop_front() {
        for &succ in cfg.succs(b) {
            if succ.index() < nb && !reach_vis[succ.index()] {
                reach_vis[succ.index()] = true;
                if has_src_use_bb[succ.index()] { hits_use_bb = true; break; }
                rq.push_back(succ);
            }
        }
    }
    if !hits_use_bb { return true; }
    let mut visited = vec![false; nb];
    let mut work: VecDeque<BlockId> = VecDeque::new();
    for &succ in cfg.succs(mc_bb) {
        if succ.index() < nb && !visited[succ.index()] { visited[succ.index()] = true; work.push_back(succ); }
    }
    while let Some(b) = work.pop_front() {
        let mut killed = false;
        for iid in func.block_insts(b) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::LifetimeStart && func.inst_raw_operands(&inst).first().copied() == Some(src_slot.raw()) {
                killed = true; break;
            }
            if src_use_set.contains(&iid) { return false; }
        }
        if !killed {
            for &succ in cfg.succs(b) {
                if succ.index() < nb && !visited[succ.index()] { visited[succ.index()] = true; work.push_back(succ); }
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use crate::passes::SroaMem2RegPass;
    use crate::pipeline::{FunctionPass, OptPipelineConfig};
    use wz_ir::{ICmpPred, InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder, Opcode, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn noescape_snapshot_rejects_untraced_cleanup_stores() {
        use crate::analysis::compute_escape_map_with_live;
        use crate::passes::sroa::{SroaScratch, trace_slot_pointers};
        use wz_ir::Signature;
        for case in ["source", "staging", "unrelated"] {
            let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
            let pers = mb.declare_extern(
                "rust_eh_personality",
                Signature::new(vec![], vec![], CallingConv::C),
            );
            let call =
                mb.declare_extern("may_throw", Signature::new(vec![], vec![], CallingConv::C));
            let fid = mb.declare_function(
                "snapshot",
                vec![TypeId::PTR, TypeId::I1],
                vec![],
                CallingConv::Rust,
            );
            let mut b = mb.build_function(fid);
            b.func_mut().meta.personality = Some(pers);
            let [entry, normal, cleanup] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let (dst, flag) = (b.param(0), b.param(1));
            let [s, t, u] = std::array::from_fn(|_| b.create_slot(8, 8));
            let (src, tmp, other) = (b.addr_of_slot(s), b.addr_of_slot(t), b.addr_of_slot(u));
            let one = b.const_int(TypeId::I64, 1);
            let n = b.const_int(TypeId::I64, 8);
            b.store(src, one, 8);
            b.memcpy(tmp, src, n, 8, false);
            b.invoke(call, &[], TypeId::VOID, normal, cleanup, None, None);
            b.switch_to_block(normal);
            let ok = b.memcpy(dst, tmp, n, 8, false);
            b.ret(&[]);
            b.switch_to_block(cleanup);
            let (_, lp) = b.landingpad(TypeId::PTR, pers, true, vec![]);
            // With flag set, writing the source must leave the snapshot at 1,
            // while writing the staging slot must make the cleanup copy read 9.
            let ptr = match case {
                "source" => b.select(flag, src, other),
                "staging" => b.select(flag, tmp, other),
                _ => other,
            };
            let nine = b.const_int(TypeId::I64, 9);
            b.store(ptr, nine, 8);
            let err = b.memcpy(dst, tmp, n, 8, false);
            b.resume(lp);
            b.finish();

            let mut m = mb.finish();
            verify_module(&m).unwrap();
            let f = m.defined_func_mut(fid).unwrap();
            let (escapes, live, _) = compute_escape_map_with_live(f, None);
            assert_eq!(escapes, vec![super::EscapeKind::NoEscape; 3]);
            let (map, dq) = trace_slot_pointers(f, &live, &escapes, &mut SroaScratch::default());
            let changed = super::forward_cross_block_memcpy_chain(
                f,
                None,
                &mut Default::default(),
                &live,
                &escapes,
                &map,
                &dq,
            );
            assert_eq!(changed, case == "unrelated", "{case}");
            let expected = if changed { src } else { tmp };
            for id in [ok, err] {
                assert_eq!(
                    f.inst_raw_operands(&f.insts[id.index()])[1],
                    expected.raw(),
                    "{case}"
                );
            }
            verify_module(&m).unwrap();
        }
    }

    #[test]
    fn arg_escape_cleanup_is_safe_but_capture_and_intervening_writes_block_forwarding() {
        use crate::analysis::{EscapeKind, FnEffectSummary, compute_escape_map_with_live};
        use crate::passes::sroa::{SroaScratch, trace_slot_pointers};
        for (capture, clobber) in [(false, false), (true, false), (false, true)] {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut mb = ModuleBuilder::new(target);
            let touch = mb.declare_extern(
                "touch", wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
            );
            let save = mb.declare_extern(
                "save", wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::C),
            );
            let id = mb.declare_function(
                "chain", vec![TypeId::I1], vec![TypeId::I64], CallingConv::Rust,
            );
            let mut b = mb.build_function(id);
            let [entry, mid, cleanup, end] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let flag = b.param(0);
            let [src, tmp, dst] = std::array::from_fn(|_| b.create_slot(176, 8));
            let (sp, tp, dp) = (b.addr_of_slot(src), b.addr_of_slot(tmp), b.addr_of_slot(dst));
            let n = b.const_int(TypeId::I64, 176);
            let off = b.const_int(TypeId::I64, 8);
            let field = b.ptr_offset(tp, off);
            b.store(sp, n, 8);
            if capture {
                b.call(save, &[field], TypeId::VOID, None, None);
            }
            b.memcpy(tp, sp, n, 8, false);
            b.branch(flag, mid, cleanup);
            b.switch_to_block(cleanup);
            b.call(touch, &[tp], TypeId::VOID, None, None);
            b.ret(&[n]);
            b.switch_to_block(mid);
            if clobber {
                b.call(touch, &[field], TypeId::VOID, None, None);
            }
            b.jump(end);
            b.switch_to_block(end);
            let read = b.memcpy(dp, tp, n, 8, false);
            let result = b.load(dp, TypeId::I64, 8);
            b.ret(&[result]);
            b.finish();
            let mut m = mb.finish();
            verify_module(&m).unwrap();
            let mut effects = rustc_hash::FxHashMap::default();
            effects.insert(touch, FnEffectSummary {
                nocapture_params: vec![true], ..Default::default()
            });
            let f = m.defined_func_mut(id).unwrap();
            let (escapes, live, _) = compute_escape_map_with_live(f, Some(&effects));
            assert_eq!(escapes[tmp.index()], if capture {
                EscapeKind::GlobalEscape
            } else {
                EscapeKind::ArgEscape
            });
            let (map, dq) = trace_slot_pointers(f, &live, &escapes, &mut SroaScratch::default());
            let changed = super::forward_cross_block_memcpy_chain(
                f, None, &mut Default::default(), &live, &escapes, &map, &dq,
            );
            assert_eq!(changed, !capture && !clobber);
            let raw = f.inst_raw_operands(&f.insts[read.index()])[1];
            assert_eq!(raw, if changed { sp.raw() } else { tp.raw() });
            verify_module(&m).unwrap();
        }
    }

    #[test]
    fn forwards_cross_block_memcpy_chain_across_alloc_oom_check_and_rejects_clobber() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let alloc = mb.declare_extern(
            "___rust_alloc",
            wz_ir::Signature::new(vec![TypeId::I64, TypeId::I64], vec![TypeId::PTR], CallingConv::C),
        );

        // Positive case: `Memcpy(tmp, src_param, 64)` -> `p = ___rust_alloc(64, 8)` -> OOM check -> `Memcpy(p, tmp, 64)`.
        let pos_id = mb.declare_function("box_copy_ok", vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut b = mb.build_function(pos_id);
            let [entry, ok_bb, oom_bb] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let src = b.param(0);
            let tmp = b.create_slot(64, 8);
            let tp = b.addr_of_slot(tmp);
            let c64 = b.const_int(TypeId::I64, 64);
            let c8 = b.const_int(TypeId::I64, 8);
            let null_p = b.const_zero(TypeId::PTR);
            b.memcpy(tp, src, c64, 8, false);
            let p = b.call(alloc, &[c64, c8], TypeId::PTR, None, None).unwrap();
            let non_null = b.icmp(ICmpPred::Ne, p, null_p);
            b.branch(non_null, ok_bb, oom_bb);
            b.switch_to_block(ok_bb);
            b.memcpy(p, tp, c64, 8, false);
            let v = b.load(p, TypeId::I64, 8);
            b.ret(&[v]);
            b.switch_to_block(oom_bb);
            let z = b.const_int(TypeId::I64, 0);
            b.ret(&[z]);
            b.finish();
        }

        // Negative case: intervening store mutates `tmp` between the two `Memcpy`s -> must NOT forward.
        let neg_id = mb.declare_function("box_copy_clobbered", vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust);
        {
            let mut b = mb.build_function(neg_id);
            let [entry, ok_bb, oom_bb] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let src = b.param(0);
            let tmp = b.create_slot(64, 8);
            let tp = b.addr_of_slot(tmp);
            let c64 = b.const_int(TypeId::I64, 64);
            let c8 = b.const_int(TypeId::I64, 8);
            let c99 = b.const_int(TypeId::I64, 99);
            let null_p = b.const_zero(TypeId::PTR);
            b.memcpy(tp, src, c64, 8, false);
            let p = b.call(alloc, &[c64, c8], TypeId::PTR, None, None).unwrap();
            let non_null = b.icmp(ICmpPred::Ne, p, null_p);
            b.branch(non_null, ok_bb, oom_bb);
            b.switch_to_block(ok_bb);
            b.store(tp, c99, 8);
            b.memcpy(p, tp, c64, 8, false);
            let v = b.load(p, TypeId::I64, 8);
            b.ret(&[v]);
            b.switch_to_block(oom_bb);
            let z = b.const_int(TypeId::I64, 0);
            b.ret(&[z]);
            b.finish();
        }

        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        for fid in [pos_id, neg_id] {
            let mut ac = crate::pipeline::FunctionAnalysisCache::default();
            let mut f = after.defined_func(fid).unwrap().clone();
            SroaMem2RegPass.run(&mut f, Some(&after), &cfg, &mut ac).unwrap();
            *after.defined_func_mut(fid).unwrap() = f;
        }
        verify_module(&after).unwrap();

        // In `pos_id`, `ok_bb`'s `Memcpy` now reads directly from `param(0)` instead of `tmp`.
        let pf = after.defined_func(pos_id).unwrap();
        let ok_mc_src: Vec<_> = pf
            .block_insts(wz_ir::BlockId::new(1))
            .filter(|&i| pf.insts[i.index()].op == Opcode::Memcpy)
            .map(|i| wz_ir::ValueId::new(pf.inst_raw_operands(&pf.insts[i.index()])[1]))
            .collect();
        assert_eq!(ok_mc_src, vec![pf.params[0]]);

        // Verify bit-identical results on both positive (`42`) and negative (`99`) cases.
        for (fid, want) in [(pos_id, 42i64), (neg_id, 99i64)] {
            for mref in [&before, &after] {
                let mut interp = Interpreter::new(mref, InterpConfig::default());
                interp.register_extern("___rust_alloc", |mem, a| {
                    let sz = a[0].as_u64().unwrap() as usize;
                    let al = a[1].as_u64().unwrap() as u32;
                    let p = mem.alloc_external(&vec![0u8; sz], al, true);
                    Ok(wz_ir::ExternAction::Return(vec![InterpValue::Ptr(p)]))
                });
                let mut init = vec![0u8; 64];
                init[..8].copy_from_slice(&42u64.to_le_bytes());
                let src_p = interp.memory_mut().alloc_external(&init, 8, false);
                let out = interp.run(fid, &[InterpValue::Ptr(src_p)]).unwrap();
                assert_eq!(out.status, InterpStatus::Returned(vec![InterpValue::i64(want)]));
            }
        }
    }

    #[test]
    fn forwards_readonly_noalias_param_copy_across_reserve_call() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let reserve = mb.declare_extern(
            "vec_reserve",
            wz_ir::Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let fid = mb.declare_function(
            "push_state",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let entry = b.create_block();
            let grow = b.create_block();
            let write_bb = b.create_block();
            b.switch_to_block(entry);
            let dst = b.param(0);
            let src = b.param(1);
            let need_grow = b.param(2);
            b.func_mut().values[src.index()].flags =
                wz_ir::ValueFlags::IS_PARAM.union(wz_ir::ValueFlags::NO_ALIAS);
            let tmp = b.create_slot(32, 8);
            let tp = b.addr_of_slot(tmp);
            let c32 = b.const_int(TypeId::I64, 32);
            let z = b.const_int(TypeId::I64, 0);
            b.memcpy(tp, src, c32, 8, false);
            let cond = b.icmp(ICmpPred::Ne, need_grow, z);
            b.branch(cond, grow, write_bb);
            b.switch_to_block(grow);
            b.call(reserve, &[dst], TypeId::VOID, None, None);
            b.jump(write_bb);
            b.switch_to_block(write_bb);
            b.memcpy(dst, tp, c32, 8, false);
            let out = b.load(dst, TypeId::I64, 8);
            b.ret(&[out]);
            b.finish();
        }
        let before = mb.finish();
        verify_module(&before).unwrap();
        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut ac = crate::pipeline::FunctionAnalysisCache::default();
        let mut f = after.defined_func(fid).unwrap().clone();
        SroaMem2RegPass.run(&mut f, Some(&after), &cfg, &mut ac).unwrap();
        *after.defined_func_mut(fid).unwrap() = f;
        verify_module(&after).unwrap();
        let pf = after.defined_func(fid).unwrap();
        let wb_srcs: Vec<_> = pf
            .block_insts(wz_ir::BlockId::new(2))
            .filter(|&i| pf.insts[i.index()].op == Opcode::Memcpy)
            .map(|i| wz_ir::ValueId::new(pf.inst_raw_operands(&pf.insts[i.index()])[1]))
            .collect();
        assert_eq!(wb_srcs, vec![pf.params[1]]);
    }
}
