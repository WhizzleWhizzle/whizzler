//! No-op constant-slot guard call/invoke elision and empty cleanup `LandingPad`
//! folding helpers for [`InvokeToCallPass`](super::invoke_to_call::InvokeToCallPass).
//!
//! 1. **Constant-slot no-op guard elision:** eliminates direct `Call`/`Invoke` to defined
//!    non-interposable single-pointer void callees (such as `drop_glue<Option<Notified>>`
//!    in `Core::next_task` or `drop_glue<oneshot::Sender<T>>` in `oneshot::Sender::send`)
//!    when a non-escaping slot or a preceding store through the argument supplies
//!    the constant bytes that select a side-effect-free void return.
//! 2. **Empty cleanup landingpad folding:** converts an `Invoke` (direct or indirect) whose
//!    Itanium `LandingPad { cleanup: true, clauses: [] }` unwind edge leads through purely
//!    side-effect-free instructions directly to `Resume` of the same exception into a plain
//!    `Call`/`IndirectCall` + `Jump(normal_bb)`, letting `Core::next_task` tail-call
//!    `Inject::pop` directly with zero unwind frame.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, CallTarget, ConstData, EhAux, FuncId, Function, ICmpPred, Inst, InstFlags, InstId,
    Module, Opcode, SlotId, TypeId, ValueFlags, ValueId,
};

use crate::analysis::{CfgInfo, alias::BaseObj, decompose_ptr};
use crate::passes::cfg_simplify::prune_dead_blocks_and_eh_pads;
use crate::passes::invoke_to_call::is_interposable_linkage;
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, mask_bits, remove_phi_incoming, sign_extend_bits,
    unlink_inst_clean,
};

const MAX_GUARD_CALLEE_BLOCKS: usize = 64;
const MAX_GUARD_EVAL_BLOCKS: usize = 4;
const MAX_GUARD_EVAL_INSTS: usize = 32;
const MAX_SLOT_REACH_BLOCKS: usize = 16;
const MAX_EMPTY_CLEANUP_HOPS: usize = 6;

/// Returns `true` if `callee` is a defined non-interposable 1-ptr-arg void function whose
/// entry block starts with pure instructions + a `Load` feeding a `Branch`/`Switch`.
fn is_candidate_const_slot_noop_callee(func: &Function) -> bool {
    if is_interposable_linkage(func.meta.linkage)
        || func.sig.params.as_slice() != [TypeId::PTR]
        || !func.sig.returns.is_empty()
        || func.blocks.is_empty()
        || func.blocks.len() > MAX_GUARD_CALLEE_BLOCKS
    {
        return false;
    }
    let last = func.blocks[0].last_inst;
    if last.is_invalid() {
        return false;
    }
    let term_op = func.insts[last.index()].op;
    if !matches!(term_op, Opcode::Branch | Opcode::Switch | Opcode::Return) {
        return false;
    }
    if term_op == Opcode::Return {
        return func.blocks[0].first_inst == last;
    }
    let mut has_load = false;
    let mut count = 0usize;
    let mut cur = func.blocks[0].first_inst;
    while cur.is_valid() && cur != last {
        count += 1;
        if count > 16 {
            return false;
        }
        let inst = func.insts[cur.index()];
        match inst.op {
            Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) => has_load = true,
            Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::PtrOffset
            | Opcode::ICmp
            | Opcode::Trunc
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Not
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::Select
            | Opcode::Bitcast
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd => {}
            _ => return false,
        }
        cur = func.inst_links[cur.index()].next;
    }
    has_load
}

/// Eliminates provably no-op `Call`/`Invoke` sites targeting 1-ptr-arg void callees on
/// known constant bytes. Returns all modified `FuncId`s
/// alongside whether any `Invoke` / CFG block was modified.
pub(super) fn elide_noop_const_slot_calls(module: &mut Module) -> (Vec<FuncId>, bool) {
    let mut candidates: FxHashSet<FuncId> = FxHashSet::default();
    for f in &module.functions {
        if is_candidate_const_slot_noop_callee(f) {
            candidates.insert(f.id);
        }
    }
    if candidates.is_empty() {
        return (Vec::new(), false);
    }

    enum Action {
        DeleteCall(InstId),
        FoldInvoke(BlockId, InstId, BlockId, BlockId),
    }

    let little_endian_64 = matches!(
        module.target.arch,
        wz_target::Arch::AArch64 | wz_target::Arch::X86_64
    );
    let mut plans: Vec<(usize, Vec<Action>)> = Vec::new();
    for (fi, func) in module.functions.iter().enumerate() {
        if func.aux_calls.is_empty() {
            continue;
        }
        // Quick scan for any call/invoke to a candidate callee.
        let mut raw_sites: Vec<(BlockId, InstId, FuncId, ValueId)> = Vec::new();
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if !matches!(inst.op, Opcode::Call | Opcode::Invoke) {
                    continue;
                }
                let Some(cd) = func.aux_calls.get(inst.aux as usize) else {
                    continue;
                };
                if cd.funclet.is_some() {
                    continue;
                }
                let CallTarget::Direct(callee_id) = cd.target else {
                    continue;
                };
                if callee_id == func.id || !candidates.contains(&callee_id) {
                    continue;
                }
                let ops = func.inst_raw_operands(&inst);
                let arg_idx = if inst.op == Opcode::Invoke { 2 } else { 0 };
                if ops.len() != arg_idx + 1 {
                    continue;
                }
                raw_sites.push((bb, iid, callee_id, ValueId::new(ops[arg_idx])));
            }
        }
        if raw_sites.is_empty() {
            continue;
        }

        let safe_slots = if func.slots.is_empty() {
            FxHashSet::default()
        } else {
            compute_non_escaping_guard_slots(func, &candidates)
        };
        let mut cfg = None;
        let mut actions: Vec<Action> = Vec::new();
        for (bb, iid, callee_id, arg0) in raw_sites {
            let Some(callee) = module.defined_func(callee_id) else {
                continue;
            };
            let stored = little_endian_64
                && matches!(
                    callee.meta.linkage,
                    wz_ir::Linkage::Internal | wz_ir::Linkage::Private
                )
                && !callee.sig.variadic
                && callee.sig.param_attr(0).kind == wz_ir::ParamKind::Plain
                && preceding_store(func, iid, arg0)
                    .is_some_and(|bytes| eval_callee_noop(callee, bytes));
            if !stored && safe_slots.is_empty() {
                continue;
            }
            let cfg = cfg.get_or_insert_with(|| CfgInfo::compute(func));
            if !cfg.is_reachable(bb) {
                continue;
            }
            if !stored {
                let d = decompose_ptr(func, None, arg0);
                let BaseObj::Slot(slot) = d.base else {
                    continue;
                };
                if !d.exact_terms
                    || !d.terms.is_empty()
                    || d.const_off < 0
                    || !safe_slots.contains(&slot)
                {
                    continue;
                }
                let Ok(base_off) = usize::try_from(d.const_off) else {
                    continue;
                };
                let slot_sz = func.slots[slot.index()].size as usize;
                if slot_sz == 0 || slot_sz > 256 || base_off >= slot_sz {
                    continue;
                }
                let Some(known_bytes) =
                    reaching_const_slot_bytes(func, cfg, bb, iid, slot, slot_sz)
                else {
                    continue;
                };
                if !eval_callee_noop(callee, GuardBytes::Slot(&known_bytes[base_off..])) {
                    continue;
                }
            }
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Call {
                actions.push(Action::DeleteCall(iid));
            } else {
                let ops = func.inst_raw_operands(&inst);
                actions.push(Action::FoldInvoke(
                    bb,
                    iid,
                    BlockId::new(ops[0]),
                    BlockId::new(ops[1]),
                ));
            }
        }
        if !actions.is_empty() {
            plans.push((fi, actions));
        }
    }

    if plans.is_empty() {
        return (Vec::new(), false);
    }

    let mut modified: Vec<FuncId> = Vec::with_capacity(plans.len());
    let mut cfg_changed = false;
    for (fi, actions) in plans {
        let func = &mut module.functions[fi];
        let mut folded_invoke = false;
        for act in actions {
            match act {
                Action::DeleteCall(iid) => {
                    unlink_inst_clean(func, iid);
                }
                Action::FoldInvoke(bb, iid, normal_bb, unwind_bb) => {
                    let (os, ol) = func.push_operands(&[normal_bb.raw()]);
                    func.insts[iid.index()] = Inst {
                        op: Opcode::Jump,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start: os,
                        ops_len: ol,
                        aux: 0,
                    };
                    remove_phi_incoming(func, unwind_bb, bb);
                    folded_invoke = true;
                }
            }
        }
        if folded_invoke {
            fold_empty_cleanup_invokes(func, false);
            if prune_dead_blocks_and_eh_pads(func).is_none() {
                func.recompute_cfg();
            }
            cfg_changed = true;
        }
        modified.push(func.id);
    }
    (modified, cfg_changed)
}

/// Identifies stack slots whose addresses never escape to any instruction other than
/// `PtrOffset`, `Bitcast`, `LifetimeStart`/`LifetimeEnd`, `Load`, `Store` (as pointer),
/// `Memset` (as dst), or a single direct `Call`/`Invoke` to a candidate guard callee.
fn compute_non_escaping_guard_slots(
    func: &Function,
    candidates: &FxHashSet<FuncId>,
) -> FxHashSet<SlotId> {
    let mut val_slot: FxHashMap<ValueId, SlotId> = FxHashMap::default();
    let mut escaped: Vec<bool> = vec![false; func.slots.len()];
    let mut guard_slots = FxHashSet::default();

    // Pass 1: find direct `AddrOfSlot` definitions and propagate through `PtrOffset`/`Bitcast`.
    // Iterate until fixed point (at most 4 passes for nested `PtrOffset`).
    for _ in 0..4 {
        let mut added = false;
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                if !inst.result.is_valid() {
                    continue;
                }
                match inst.op {
                    Opcode::AddrOfSlot => {
                        let ops = func.inst_raw_operands(&inst);
                        if let Some(&sraw) = ops.first() {
                            let s = SlotId::new(sraw);
                            if s.index() < func.slots.len()
                                && val_slot.insert(inst.result, s).is_none()
                            {
                                added = true;
                            }
                        }
                    }
                    Opcode::PtrOffset | Opcode::Bitcast => {
                        let ops = func.inst_raw_operands(&inst);
                        if let Some(&base_raw) = ops.first()
                            && let Some(&s) = val_slot.get(&ValueId::new(base_raw))
                            && val_slot.insert(inst.result, s).is_none()
                        {
                            added = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !added {
            break;
        }
    }

    // Pass 2: verify every use of every tracked pointer value is non-escaping.
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                Opcode::PtrOffset | Opcode::Bitcast => {
                    // A bounded propagation may have missed a derived pointer.
                    if let Some(&raw) = ops.first()
                        && let Some(&s) = val_slot.get(&ValueId::new(raw))
                        && !val_slot.contains_key(&inst.result)
                    {
                        escaped[s.index()] = true;
                    }
                    for &raw in ops.iter().skip(1) {
                        if let Some(&s) = val_slot.get(&ValueId::new(raw)) {
                            escaped[s.index()] = true;
                        }
                    }
                }
                Opcode::Load => {
                    if inst.flags.contains(InstFlags::VOLATILE)
                        && let Some(&raw) = ops.first()
                        && let Some(&s) = val_slot.get(&ValueId::new(raw))
                    {
                        escaped[s.index()] = true;
                    }
                }
                Opcode::Store => {
                    if inst.flags.contains(InstFlags::VOLATILE)
                        && let Some(&raw) = ops.first()
                        && let Some(&s) = val_slot.get(&ValueId::new(raw))
                    {
                        escaped[s.index()] = true;
                    }
                    // Storing the slot's address as a VALUE escapes it!
                    if let Some(&vraw) = ops.get(1)
                        && let Some(&s) = val_slot.get(&ValueId::new(vraw))
                    {
                        escaped[s.index()] = true;
                    }
                }
                Opcode::Memset => {
                    for &raw in ops.iter().skip(1) {
                        if let Some(&s) = val_slot.get(&ValueId::new(raw)) {
                            escaped[s.index()] = true;
                        }
                    }
                }
                Opcode::Call | Opcode::Invoke => {
                    let is_cand = func.aux_calls.get(inst.aux as usize).is_some_and(|cd| {
                        cd.funclet.is_none()
                            && matches!(cd.target, CallTarget::Direct(cid) if candidates.contains(&cid))
                    });
                    let arg_start = if inst.op == Opcode::Invoke { 2 } else { 0 };
                    // A candidate may write or capture the pointer unless we prove
                    // this particular call is a no-op. Never exempt a second site.
                    for &raw in ops.iter().skip(arg_start) {
                        if let Some(&s) = val_slot.get(&ValueId::new(raw))
                            && (!is_cand || ops.len() != arg_start + 1 || !guard_slots.insert(s))
                        {
                            escaped[s.index()] = true;
                        }
                    }
                }
                _ => {
                    for_each_inst_value_use(func, &inst, |v| {
                        if let Some(&s) = val_slot.get(&v) {
                            escaped[s.index()] = true;
                        }
                    });
                }
            }
        }
    }

    guard_slots.retain(|s| !escaped[s.index()]);
    guard_slots
}

/// Computes the byte-level known constant state `[Option<u8>; slot_sz]` of non-escaping `slot`
/// immediately before `site_iid` in `site_bb`, walking backwards across up to
/// `MAX_SLOT_REACH_BLOCKS` blocks and intersecting across predecessor edges.
fn reaching_const_slot_bytes(
    func: &Function,
    cfg: &CfgInfo,
    site_bb: BlockId,
    site_iid: InstId,
    slot: SlotId,
    slot_sz: usize,
) -> Option<Vec<Option<u8>>> {
    let mut visited_blocks = 0usize;
    let mut memo: FxHashMap<BlockId, Vec<Option<u8>>> = FxHashMap::default();
    let mut in_stack: FxHashSet<BlockId> = FxHashSet::default();

    #[allow(clippy::too_many_arguments)]
    fn scan_block_prefix(
        func: &Function,
        cfg: &CfgInfo,
        bb: BlockId,
        stop_before: Option<InstId>,
        slot: SlotId,
        slot_sz: usize,
        visited_blocks: &mut usize,
        memo: &mut FxHashMap<BlockId, Vec<Option<u8>>>,
        in_stack: &mut FxHashSet<BlockId>,
    ) -> Vec<Option<u8>> {
        if stop_before.is_none()
            && let Some(cached) = memo.get(&bb)
        {
            return cached.clone();
        }
        // The site block stays on the stack while we scan its predecessors.
        // A backedge to it supplies no bytes from a previous call.
        if *visited_blocks >= MAX_SLOT_REACH_BLOCKS || !in_stack.insert(bb) {
            return vec![None; slot_sz];
        }
        *visited_blocks += 1;

        // Collect all writes to `slot` in `bb` up to `stop_before` (in reverse order).
        let mut bytes: Vec<Option<u8>> = vec![None; slot_sz];
        let mut written: Vec<bool> = vec![false; slot_sz];
        let mut cur = match stop_before {
            Some(iid) => func.inst_links[iid.index()].prev,
            None => func.blocks[bb.index()].last_inst,
        };
        while cur.is_valid() {
            let inst = func.insts[cur.index()];
            match inst.op {
                Opcode::LifetimeStart | Opcode::LifetimeEnd
                    if func.inst_raw_operands(&inst).first() == Some(&slot.raw()) =>
                {
                    written.fill(true);
                }
                Opcode::Store => {
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() >= 2 {
                        let d = decompose_ptr(func, None, ValueId::new(ops[0]));
                        if matches!(d.base, BaseObj::Value(_)) {
                            // A deep pointer chain may have exceeded decompose_ptr's budget.
                            written.fill(true);
                        } else if d.base == BaseObj::Slot(slot) {
                            if d.exact_terms
                                && d.terms.is_empty()
                                && d.const_off >= 0
                                && let Ok(off) = usize::try_from(d.const_off)
                                && let Some(vty) = func.value_type(ValueId::new(ops[1]))
                                && let Some(sz) = vty.byte_size(8).map(|s| s as usize)
                                && off.checked_add(sz).is_some_and(|end| end <= slot_sz)
                            {
                                let const_slice = const_value_le_bytes(func, ValueId::new(ops[1]), sz);
                                for i in 0..sz {
                                    if !written[off + i] {
                                        written[off + i] = true;
                                        bytes[off + i] = const_slice.as_ref().map(|b| b[i]);
                                    }
                                }
                            } else {
                                // Dynamic offset write to `slot`: invalidate all unwritten bytes.
                                written.fill(true);
                            }
                        }
                    }
                }
                Opcode::Memset => {
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() >= 3 {
                        let d = decompose_ptr(func, None, ValueId::new(ops[0]));
                        if matches!(d.base, BaseObj::Value(_)) {
                            written.fill(true);
                        } else if d.base == BaseObj::Slot(slot) {
                            if d.exact_terms
                                && d.terms.is_empty()
                                && d.const_off >= 0
                                && let Ok(off) = usize::try_from(d.const_off)
                                && let Some((len_c, _)) = const_int_of(func, ValueId::new(ops[2]))
                                && let Ok(len) = usize::try_from(len_c)
                                && off.checked_add(len).is_some_and(|end| end <= slot_sz)
                            {
                                let fill = const_int_of(func, ValueId::new(ops[1]))
                                    .map(|(b, _)| (b & 0xff) as u8);
                                for i in 0..len {
                                    if !written[off + i] {
                                        written[off + i] = true;
                                        bytes[off + i] = fill;
                                    }
                                }
                            } else {
                                written.fill(true);
                            }
                        }
                    }
                }
                _ => {}
            }
            if written.iter().all(|&w| w) {
                break;
            }
            cur = func.inst_links[cur.index()].prev;
        }

        if bb.index() != 0 && written.iter().any(|&w| !w) {
            let preds = cfg.preds(bb);
            let reach_preds: Vec<BlockId> =
                preds.iter().copied().filter(|&p| cfg.is_reachable(p)).collect();
            if !reach_preds.is_empty() {
                let mut acc = scan_block_prefix(
                    func,
                    cfg,
                    reach_preds[0],
                    None,
                    slot,
                    slot_sz,
                    visited_blocks,
                    memo,
                    in_stack,
                );
                for &p in &reach_preds[1..] {
                    let pb = scan_block_prefix(
                        func,
                        cfg,
                        p,
                        None,
                        slot,
                        slot_sz,
                        visited_blocks,
                        memo,
                        in_stack,
                    );
                    for i in 0..slot_sz {
                        if acc[i] != pb[i] {
                            acc[i] = None;
                        }
                    }
                }
                for i in 0..slot_sz {
                    if !written[i] {
                        bytes[i] = acc[i];
                    }
                }
            }
        }

        in_stack.remove(&bb);
        if stop_before.is_none() {
            memo.insert(bb, bytes.clone());
        }
        bytes
    }

    let res = scan_block_prefix(
        func,
        cfg,
        site_bb,
        Some(site_iid),
        slot,
        slot_sz,
        &mut visited_blocks,
        &mut memo,
        &mut in_stack,
    );
    res.iter().any(|b| b.is_some()).then_some(res)
}

fn const_value_le_bytes(func: &Function, val: ValueId, sz: usize) -> Option<[u8; 16]> {
    if sz == 0 || sz > 16 {
        return None;
    }
    let meta = func.value_meta(val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    match inst.op {
        Opcode::ConstZero => Some([0u8; 16]),
        Opcode::ConstInt => {
            let bits = meta.ty.int_bits()?;
            if usize::from(bits) != sz * 8 {
                return None;
            }
            let ConstData::Int(raw) = *func.aux_consts.get(inst.ops_start as usize)? else {
                return None;
            };
            Some(mask_bits(raw, bits).to_le_bytes())
        }
        _ => None,
    }
}

enum GuardBytes<'a> {
    Slot(&'a [Option<u8>]),
    Store {
        start: usize,
        le: [u8; 16],
        size: usize,
    },
}

impl GuardBytes<'_> {
    fn get(&self, offset: usize) -> Option<u8> {
        match self {
            Self::Slot(bytes) => *bytes.get(offset)?,
            Self::Store { start, le, size } => {
                le[..*size].get(offset.checked_sub(*start)?).copied()
            }
        }
    }
}

/// Walk only across pure SSA instructions in this block. Stop at the first
/// store even if its destination looks unrelated: it could alias the argument.
fn preceding_store(func: &Function, site: InstId, arg: ValueId) -> Option<GuardBytes<'_>> {
    let mut cur = site;
    for _ in 0..8 {
        cur = func.inst_links.get(cur.index())?.prev;
        let inst = func.insts.get(cur.index())?;
        match inst.op {
            Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::Trunc
            | Opcode::ZExt
            | Opcode::SExt
            | Opcode::Bitcast
            | Opcode::PtrOffset => continue,
            Opcode::Store if !inst.flags.contains(InstFlags::VOLATILE) => {}
            _ => return None,
        }
        let &[dst, val, ..] = func.inst_raw_operands(inst) else {
            return None;
        };
        let dst = ValueId::new(dst);
        let start = if dst == arg {
            0
        } else {
            let meta = func.value_meta(dst)?;
            if meta.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let def = func.insts.get(meta.def as usize)?;
            let &[base, offset] = func.inst_raw_operands(def) else {
                return None;
            };
            if def.op != Opcode::PtrOffset || ValueId::new(base) != arg {
                return None;
            }
            let (raw, bits) = const_int_of(func, ValueId::new(offset))?;
            usize::try_from(sign_extend_bits(raw, bits)).ok()?
        };
        let val = ValueId::new(val);
        let size = usize::from(func.value_type(val)?.int_bits()? / 8);
        let le = const_value_le_bytes(func, val, size)?;
        return Some(GuardBytes::Store { start, le, size });
    }
    None
}

/// Track offsets relative to the argument without assuming anything about
/// its numeric address or nullness. Every executed load must be fully known.
fn eval_callee_noop(callee: &Function, bytes: GuardBytes<'_>) -> bool {
    if callee.params.len() != 1 || !callee.sig.returns.is_empty() || callee.blocks.is_empty() {
        return false;
    }
    #[derive(Clone, Copy)]
    enum AbsVal {
        Int(u128, u8),
        SlotPtr(usize),
        NullPtr,
    }

    let from_store = matches!(bytes, GuardBytes::Store { .. });
    let mut env: FxHashMap<ValueId, AbsVal> = FxHashMap::default();
    env.insert(callee.params[0], AbsVal::SlotPtr(0));

    let mut cur_bb = BlockId::new(0);
    let mut prev_bb = BlockId::INVALID;
    let mut total_insts = 0usize;
    let mut visited = [BlockId::INVALID; MAX_GUARD_EVAL_BLOCKS];

    for depth in 0..MAX_GUARD_EVAL_BLOCKS {
        // Re-entry would require simultaneous PHI updates from the previous iteration.
        if visited[..depth].contains(&cur_bb) {
            return false;
        }
        visited[depth] = cur_bb;
        let mut cur = callee.blocks[cur_bb.index()].first_inst;
        let last = callee.blocks[cur_bb.index()].last_inst;
        if cur.is_invalid() || last.is_invalid() {
            return false;
        }
        // The local store proof covers only the entry guard and an immediate
        // return. Never interpret a join, a loop or any slow-path effects.
        if from_store && prev_bb.is_valid() {
            let term = &callee.insts[last.index()];
            return cur == last
                && term.op == Opcode::Return
                && callee.inst_raw_operands(term).is_empty();
        }
        while cur.is_valid() {
            total_insts += 1;
            if total_insts > MAX_GUARD_EVAL_INSTS {
                return false;
            }
            let inst = callee.insts[cur.index()];
            let ops = callee.inst_raw_operands(&inst);
            if cur == last {
                match inst.op {
                    Opcode::Return => return ops.is_empty(),
                    Opcode::Jump => {
                        let next_bb = BlockId::new(*ops.first().unwrap_or(&u32::MAX));
                        if !next_bb.is_valid() || next_bb.index() >= callee.blocks.len() {
                            return false;
                        }
                        prev_bb = cur_bb;
                        cur_bb = next_bb;
                        break;
                    }
                    Opcode::Branch if ops.len() >= 3 => {
                        let Some(AbsVal::Int(c, _)) = env.get(&ValueId::new(ops[0])).copied()
                        else {
                            return false;
                        };
                        let next_bb = BlockId::new(if (c & 1) != 0 { ops[1] } else { ops[2] });
                        if !next_bb.is_valid() || next_bb.index() >= callee.blocks.len() {
                            return false;
                        }
                        prev_bb = cur_bb;
                        cur_bb = next_bb;
                        break;
                    }
                    Opcode::Switch if ops.len() >= 2 => {
                        let Some(AbsVal::Int(k, _)) = env.get(&ValueId::new(ops[0])).copied()
                        else {
                            return false;
                        };
                        let default_bb = BlockId::new(ops[1]);
                        let Some(sw) = callee.aux_switches.get(inst.aux as usize) else {
                            return false;
                        };
                        if from_store && sw.cases.len() > MAX_GUARD_EVAL_INSTS {
                            return false;
                        }
                        let next_bb = sw
                            .cases
                            .iter()
                            .find_map(|&(ck, tb)| (ck == k).then_some(tb))
                            .unwrap_or(default_bb);
                        if !next_bb.is_valid() || next_bb.index() >= callee.blocks.len() {
                            return false;
                        }
                        prev_bb = cur_bb;
                        cur_bb = next_bb;
                        break;
                    }
                    _ => return false,
                }
            }
            match inst.op {
                Opcode::Phi => {
                    if prev_bb.is_invalid() {
                        return false;
                    }
                    let mut chosen = None;
                    callee.for_each_phi_incoming(&inst, |p, v| {
                        if chosen.is_none() && p == prev_bb {
                            chosen = Some(v);
                        }
                    });
                    if let Some(cv) = chosen
                        && let Some(&av) = env.get(&cv)
                    {
                        env.insert(inst.result, av);
                    }
                }
                Opcode::ConstInt => {
                    if let Some((c, w)) = const_int_of(callee, inst.result) {
                        env.insert(inst.result, AbsVal::Int(c, w));
                    }
                }
                Opcode::ConstZero => {
                    if let Some(ty) = callee.value_type(inst.result) {
                        if ty == TypeId::PTR {
                            env.insert(inst.result, AbsVal::NullPtr);
                        } else if let Some(w) = ty.int_bits() {
                            env.insert(inst.result, AbsVal::Int(0, w));
                        }
                    }
                }
                Opcode::PtrOffset if ops.len() >= 2 => {
                    if let (Some(AbsVal::SlotPtr(base)), Some(AbsVal::Int(off, ow))) = (
                        env.get(&ValueId::new(ops[0])).copied(),
                        env.get(&ValueId::new(ops[1])).copied(),
                    ) {
                        let signed = sign_extend_bits(off, ow);
                        if let Some(new_off) = (base as i128).checked_add(signed)
                            && let Ok(u) = usize::try_from(new_off)
                        {
                            env.insert(inst.result, AbsVal::SlotPtr(u));
                        }
                    }
                }
                Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() => {
                    let Some(AbsVal::SlotPtr(off)) = env.get(&ValueId::new(ops[0])).copied() else {
                        return false;
                    };
                    let Some(rty) = callee.value_type(inst.result) else {
                        return false;
                    };
                    let Some(sz) = rty.byte_size(8).map(|s| s as usize) else {
                        return false;
                    };
                    if sz == 0 || sz > 16 || (from_store && rty.int_bits() != Some((sz * 8) as u8))
                    {
                        return false;
                    }
                    let mut le = [0u8; 16];
                    for (i, dst) in le[..sz].iter_mut().enumerate() {
                        let Some(b) = off.checked_add(i).and_then(|at| bytes.get(at)) else {
                            return false;
                        };
                        *dst = b;
                    }
                    if rty == TypeId::PTR {
                        if le[..sz].iter().all(|&b| b == 0) {
                            env.insert(inst.result, AbsVal::NullPtr);
                        } else {
                            return false;
                        }
                    } else if let Some(bits) = rty.int_bits() {
                        let val = mask_bits(u128::from_le_bytes(le), bits);
                        env.insert(inst.result, AbsVal::Int(val, bits));
                    } else {
                        return false;
                    }
                }
                Opcode::ICmp if ops.len() >= 2 => {
                    let Some(pred) = ICmpPred::from_u16(inst.aux) else {
                        return false;
                    };
                    let lhs = env.get(&ValueId::new(ops[0])).copied();
                    let rhs = env.get(&ValueId::new(ops[1])).copied();
                    let res = match (lhs, rhs) {
                        (Some(AbsVal::NullPtr), Some(AbsVal::NullPtr)) => match pred {
                            ICmpPred::Eq => Some(true),
                            ICmpPred::Ne => Some(false),
                            _ => None,
                        },
                        (Some(AbsVal::Int(a, wa)), Some(AbsVal::Int(b, wb))) if wa == wb => {
                            let ua = mask_bits(a, wa);
                            let ub = mask_bits(b, wb);
                            let sa = sign_extend_bits(ua, wa);
                            let sb = sign_extend_bits(ub, wb);
                            Some(match pred {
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
                            })
                        }
                        _ => None,
                    };
                    if let Some(r) = res {
                        env.insert(inst.result, AbsVal::Int(u128::from(r), 1));
                    }
                }
                Opcode::ZExt | Opcode::SExt | Opcode::Trunc if !ops.is_empty() => {
                    if let Some(AbsVal::Int(a, aw)) = env.get(&ValueId::new(ops[0])).copied()
                        && let Some(dw) = callee.value_type(inst.result).and_then(|t| t.int_bits())
                    {
                        let v = match inst.op {
                            Opcode::ZExt => mask_bits(mask_bits(a, aw), dw),
                            Opcode::SExt => mask_bits(sign_extend_bits(a, aw) as u128, dw),
                            Opcode::Trunc => mask_bits(a, dw),
                            _ => unreachable!(),
                        };
                        env.insert(inst.result, AbsVal::Int(v, dw));
                    }
                }
                Opcode::And | Opcode::Or | Opcode::Xor if ops.len() >= 2 => {
                    if let (Some(AbsVal::Int(a, wa)), Some(AbsVal::Int(b, _))) = (
                        env.get(&ValueId::new(ops[0])).copied(),
                        env.get(&ValueId::new(ops[1])).copied(),
                    ) {
                        let v = match inst.op {
                            Opcode::And => a & b,
                            Opcode::Or => a | b,
                            Opcode::Xor => a ^ b,
                            _ => unreachable!(),
                        };
                        env.insert(inst.result, AbsVal::Int(mask_bits(v, wa), wa));
                    }
                }
                Opcode::Not if !ops.is_empty() => {
                    if let Some(AbsVal::Int(a, wa)) = env.get(&ValueId::new(ops[0])).copied() {
                        env.insert(inst.result, AbsVal::Int(mask_bits(!a, wa), wa));
                    }
                }
                Opcode::Bitcast => {}
                Opcode::LifetimeStart | Opcode::LifetimeEnd if !from_store => {}
                _ => return false,
            }
            cur = callee.inst_links[cur.index()].next;
        }
    }
    false
}

/// Rewrites every `Invoke` (direct or indirect) in `func` whose unwind edge enters a pure
/// empty Itanium cleanup landing pad (`is_cleanup=true, clauses=[]`) leading directly to `Resume`
/// into a plain `Call`/`IndirectCall` + `Jump(normal_bb)`.
/// When `require_nontrivial` is `true`, skips bare single-block `landingpad ptr; resume lp`
/// synthetic pads (while still folding multi-block/Phi-guarded/Rust `(ptr, i32)` extract pads).
pub(super) fn fold_empty_cleanup_invokes(func: &mut Function, require_nontrivial: bool) -> bool {
    if func.meta.personality.is_none() {
        return false;
    }
    let mut sites: Vec<(BlockId, InstId, BlockId, BlockId, bool)> = Vec::new();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        let last_iid = func.blocks[bi].last_inst;
        if last_iid.is_invalid() {
            continue;
        }
        let term = &func.insts[last_iid.index()];
        if term.op != Opcode::Invoke {
            continue;
        }
        let ops = func.inst_raw_operands(term);
        if ops.len() < 2 {
            continue;
        }
        let normal_bb = BlockId::new(ops[0]);
        let unwind_bb = BlockId::new(ops[1]);
        if !normal_bb.is_valid() || !unwind_bb.is_valid() || normal_bb == unwind_bb {
            continue;
        }
        let Some(cd) = func.aux_calls.get(term.aux as usize) else {
            continue;
        };
        if is_empty_cleanup_unwind_edge(func, bb, unwind_bb, require_nontrivial) {
            let is_indirect = matches!(cd.target, CallTarget::Indirect(_));
            sites.push((bb, last_iid, normal_bb, unwind_bb, is_indirect));
        }
    }
    if sites.is_empty() {
        return false;
    }
    for (bb, invoke_iid, normal_bb, unwind_bb, is_indirect) in sites {
        let old_inst = func.insts[invoke_iid.index()];
        let arg_words: Vec<u32> = func.inst_raw_operands(&old_inst)[2..].to_vec();
        let (call_ops_start, call_ops_len) = func.push_operands(&arg_words);
        func.insts[invoke_iid.index()] = Inst {
            op: if is_indirect {
                Opcode::IndirectCall
            } else {
                Opcode::Call
            },
            flags: old_inst.flags,
            result: old_inst.result,
            ops_start: call_ops_start,
            ops_len: call_ops_len,
            aux: old_inst.aux,
        };
        let (jmp_start, jmp_len) = func.push_operands(&[normal_bb.raw()]);
        func.append_inst(
            bb,
            Inst {
                op: Opcode::Jump,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start: jmp_start,
                ops_len: jmp_len,
                aux: 0,
            },
        );
        remove_phi_incoming(func, unwind_bb, bb);
    }
    true
}

/// Returns `true` iff unwinding along `inv_bb -> unwind_bb` enters an Itanium cleanup-only
/// `LandingPad { cleanup: true, clauses: [] }` and proceeds through purely side-effect-free
/// instructions directly to `Resume` of the same exception value.
pub(super) fn is_empty_cleanup_unwind_edge(
    func: &Function,
    inv_bb: BlockId,
    unwind_bb: BlockId,
    require_nontrivial: bool,
) -> bool {
    let mut cur_bb = unwind_bb;
    let mut prev_bb = inv_bb;
    let mut seen_lp = false;
    let mut nontrivial = false;
    let mut exn_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut consts: FxHashMap<ValueId, (u128, u8)> = FxHashMap::default();
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();

    for hop in 0..MAX_EMPTY_CLEANUP_HOPS {
        if hop > 0 {
            nontrivial = true;
        }
        if !visited.insert(cur_bb) {
            return false;
        }
        let mut cur = func.blocks[cur_bb.index()].first_inst;
        let last = func.blocks[cur_bb.index()].last_inst;
        if cur.is_invalid() || last.is_invalid() {
            return false;
        }
        let mut next_bb = BlockId::INVALID;
        while cur.is_valid() {
            let inst = func.insts[cur.index()];
            let ops = func.inst_raw_operands(&inst);
            if cur == last {
                match inst.op {
                    Opcode::Resume => {
                        return seen_lp
                            && (!require_nontrivial || nontrivial)
                            && ops
                                .first()
                                .is_some_and(|&r| exn_vals.contains(&ValueId::new(r)));
                    }
                    Opcode::Jump => {
                        let Some(&t) = ops.first() else {
                            return false;
                        };
                        next_bb = BlockId::new(t);
                        break;
                    }
                    Opcode::Branch if ops.len() >= 3 => {
                        let cond_v = ValueId::new(ops[0]);
                        let c = consts.get(&cond_v).copied().or_else(|| const_int_of(func, cond_v));
                        let Some((cb, _)) = c else {
                            return false;
                        };
                        next_bb = BlockId::new(if (cb & 1) != 0 { ops[1] } else { ops[2] });
                        break;
                    }
                    _ => return false,
                }
            }
            match inst.op {
                Opcode::Phi => {
                    let mut chosen = None;
                    func.for_each_phi_incoming(&inst, |p, v| {
                        if chosen.is_none() && p == prev_bb {
                            chosen = Some(v);
                        }
                    });
                    let Some(cv) = chosen else {
                        return false;
                    };
                    if exn_vals.contains(&cv) {
                        exn_vals.insert(inst.result);
                    } else if let Some(c) =
                        consts.get(&cv).copied().or_else(|| const_int_of(func, cv))
                    {
                        consts.insert(inst.result, c);
                    }
                }
                Opcode::LandingPad => {
                    if seen_lp || cur_bb != unwind_bb {
                        return false;
                    }
                    let Some(EhAux::LandingPad { is_cleanup: true, clauses, .. }) =
                        func.aux_eh.get(inst.aux as usize)
                    else {
                        return false;
                    };
                    if !clauses.is_empty() || !inst.result.is_valid() {
                        return false;
                    }
                    seen_lp = true;
                    exn_vals.insert(inst.result);
                }
                Opcode::ExtractResult if !ops.is_empty() => {
                    if inst.aux == 0 && exn_vals.contains(&ValueId::new(ops[0])) {
                        exn_vals.insert(inst.result);
                        nontrivial = true;
                    }
                }
                Opcode::ConstInt => {
                    if let Some(c) = const_int_of(func, inst.result) {
                        consts.insert(inst.result, c);
                    }
                }
                Opcode::ConstZero => {
                    if let Some(w) = func.value_type(inst.result).and_then(|t| t.int_bits()) {
                        consts.insert(inst.result, (0, w));
                    }
                }
                Opcode::Trunc | Opcode::ZExt | Opcode::SExt if !ops.is_empty() => {
                    let src = ValueId::new(ops[0]);
                    if let Some((a, aw)) = consts.get(&src).copied().or_else(|| const_int_of(func, src))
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
                Opcode::ICmp if ops.len() >= 2 => {
                    if let Some(pred) = ICmpPred::from_u16(inst.aux) {
                        let l = ValueId::new(ops[0]);
                        let r = ValueId::new(ops[1]);
                        if let (Some((a, wa)), Some((b, wb))) = (
                            consts.get(&l).copied().or_else(|| const_int_of(func, l)),
                            consts.get(&r).copied().or_else(|| const_int_of(func, r)),
                        ) && wa == wb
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
                }
                Opcode::Bitcast | Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                _ => return false,
            }
            cur = func.inst_links[cur.index()].next;
        }
        if !seen_lp || !next_bb.is_valid() || next_bb.index() >= func.blocks.len() {
            return false;
        }
        prev_bb = cur_bb;
        cur_bb = next_bb;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::super::invoke_to_call::InvokeToCallPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{EhClause, ICmpPred, Linkage, ModuleBuilder, Opcode, Signature, TypeId, verify_module};
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn guard_after_store_requires_a_known_return_path() {
        use wz_ir::InstFlags;

        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Case {
            Ready,
            Switch,
            Zero,
            Pending,
            Dynamic,
            Alias,
            Partial,
            WrongBase,
            Volatile,
            Weak,
            Address,
        }
        use Case::*;

        for case in [
            Ready, Switch, Zero, Pending, Dynamic, Alias, Partial, WrongBase, Volatile, Weak,
            Address,
        ] {
            let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
            let mut mb = ModuleBuilder::new(target);
            let sig = Signature::new(vec![], vec![], CallingConv::C);
            let pers = mb.declare_extern("personality", sig.clone());
            let slow = mb.declare_extern("slow", sig);
            let guard = mb.declare_function("guard", vec![TypeId::PTR], vec![], CallingConv::Rust);
            let offset = if matches!(case, Switch | Zero) {
                160
            } else {
                88
            };
            {
                let mut fb = mb.build_function(guard);
                fb.func_mut().meta.linkage = if case == Weak {
                    Linkage::WeakAny
                } else {
                    Linkage::Internal
                };
                let p = fb.param(0);
                let entry = fb.create_block();
                let done = fb.create_block();
                let work = fb.create_block();
                fb.switch_to_block(entry);
                let off = fb.const_int(TypeId::I64, offset + 1);
                let addr = fb.ptr_offset(p, off);
                let flags = if case == Volatile {
                    InstFlags::VOLATILE
                } else {
                    InstFlags::NONE
                };
                let tag = fb.load_with_flags(addr, TypeId::I8, 1, flags);
                let tag = fb.cast(Opcode::ZExt, tag, TypeId::I32);
                if matches!(case, Switch | Zero) {
                    fb.switch(tag, done, vec![(0, work), (3, work)]);
                } else {
                    let cond = if case == Address {
                        let null = fb.const_zero(TypeId::PTR);
                        fb.icmp(ICmpPred::Eq, p, null)
                    } else {
                        let three = fb.const_int(TypeId::I32, 3);
                        fb.icmp(ICmpPred::Eq, tag, three)
                    };
                    fb.branch(cond, work, done);
                }
                fb.switch_to_block(work);
                fb.call(slow, &[], TypeId::VOID, None, None);
                fb.ret(&[]);
                fb.switch_to_block(done);
                fb.ret(&[]);
                fb.finish();
            }
            let caller = mb.declare_function(
                "caller",
                vec![TypeId::PTR, TypeId::PTR, TypeId::I16],
                vec![TypeId::I1],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(caller);
                fb.func_mut().meta.personality = Some(pers);
                let (p, q, input) = (fb.param(0), fb.param(1), fb.param(2));
                let entry = fb.create_block();
                let ok = fb.create_block();
                let unwind = fb.create_block();
                fb.switch_to_block(entry);
                let off = fb.const_int(TypeId::I64, offset);
                let addr = fb.ptr_offset(if case == WrongBase { q } else { p }, off);
                let val = match case {
                    Dynamic => input,
                    Pending => fb.const_int(TypeId::I16, 0x0301),
                    Zero => fb.const_int(TypeId::I16, 1),
                    Partial => fb.const_int(TypeId::I8, 1),
                    _ => fb.const_int(TypeId::I16, 0x0100),
                };
                fb.store(addr, val, 1);
                if case == Alias {
                    fb.store(q, input, 1);
                }
                let bit = fb.cast(Opcode::Trunc, input, TypeId::I1);
                fb.invoke(guard, &[p], TypeId::VOID, ok, unwind, None, None);
                fb.switch_to_block(ok);
                if matches!(case, Switch | Zero) {
                    fb.store(addr, val, 1);
                    fb.call(guard, &[p], TypeId::VOID, None, None);
                }
                fb.ret(&[bit]);
                fb.switch_to_block(unwind);
                let (_, exn) = fb.landingpad(TypeId::PTR, pers, true, vec![]);
                fb.resume(exn);
                fb.finish();
            }
            let mut module = mb.finish();
            verify_module(&module).unwrap();
            super::elide_noop_const_slot_calls(&mut module);
            verify_module(&module).unwrap();
            let f = module.defined_func(caller).unwrap();
            let count = |op| {
                (0..f.blocks.len())
                    .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
                    .filter(|iid| f.insts[iid.index()].op == op)
                    .count()
            };
            let keep = !matches!(case, Ready | Switch);
            assert_eq!(count(Opcode::Invoke), usize::from(keep), "{case:?}");
            assert_eq!(count(Opcode::LandingPad), usize::from(keep), "{case:?}");
            assert_eq!(count(Opcode::Call), usize::from(case == Zero), "{case:?}");
            assert_eq!(
                count(Opcode::Store),
                1 + usize::from(matches!(case, Alias | Switch | Zero))
            );
            assert_eq!(count(Opcode::Trunc), 1);
        }
    }

    #[test]
    fn slot_guards_require_fresh_bytes_on_every_path() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Case {
            Mutated,
            Restarted,
            Loop,
            ResetLoop,
            Single,
        }
        use Case::*;

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let slow = mb.declare_extern("slow", Signature::new(vec![], vec![], CallingConv::C));
        let mutate = mb.declare_function("mutate", vec![TypeId::PTR], vec![], CallingConv::Rust);
        let guard = mb.declare_function("guard", vec![TypeId::PTR], vec![], CallingConv::Rust);
        for id in [mutate, guard] {
            let mut fb = mb.build_function(id);
            fb.func_mut().meta.linkage = Linkage::Internal;
            let p = fb.param(0);
            let entry = fb.create_block();
            let work = fb.create_block();
            let done = fb.create_block();
            fb.switch_to_block(entry);
            let tag = fb.load(p, TypeId::I8, 1);
            let zero = fb.const_int(TypeId::I8, 0);
            let pred = if id == mutate {
                ICmpPred::Eq
            } else {
                ICmpPred::Ne
            };
            let active = fb.icmp(pred, tag, zero);
            fb.branch(active, work, done);
            fb.switch_to_block(work);
            if id == mutate {
                let one = fb.const_int(TypeId::I8, 1);
                fb.store(p, one, 1);
            } else {
                fb.call(slow, &[], TypeId::VOID, None, None);
            }
            fb.ret(&[]);
            fb.switch_to_block(done);
            fb.ret(&[]);
            fb.finish();
        }

        let mut callers = Vec::new();
        for case in [Mutated, Restarted, Loop, ResetLoop, Single] {
            let id = mb.declare_function(
                format!("{case:?}"),
                vec![TypeId::I1],
                vec![],
                CallingConv::Rust,
            );
            let mut fb = mb.build_function(id);
            let repeat = fb.param(0);
            let slot = fb.create_slot(1, 1);
            let entry = fb.create_block();
            let check = fb.create_block();
            let exit = fb.create_block();
            fb.switch_to_block(entry);
            fb.lifetime_start(slot);
            let p = fb.addr_of_slot(slot);
            let zero = fb.const_int(TypeId::I8, 0);
            fb.store(p, zero, 1);
            if case == Restarted {
                fb.lifetime_end(slot);
                fb.lifetime_start(slot);
            }
            fb.jump(check);
            fb.switch_to_block(check);
            if case == Mutated {
                fb.call(mutate, &[p], TypeId::VOID, None, None);
            } else if case == ResetLoop {
                fb.store(p, zero, 1);
            }
            fb.call(guard, &[p], TypeId::VOID, None, None);
            if matches!(case, Loop | ResetLoop) {
                let one = fb.const_int(TypeId::I8, 1);
                fb.store(p, one, 1);
                fb.branch(repeat, check, exit);
            } else {
                fb.jump(exit);
            }
            fb.switch_to_block(exit);
            fb.lifetime_end(slot);
            fb.ret(&[]);
            fb.finish();
            callers.push((case, id, check));
        }
        let mut module = mb.finish();
        verify_module(&module).unwrap();
        super::elide_noop_const_slot_calls(&mut module);
        verify_module(&module).unwrap();
        for (case, id, check) in callers {
            let f = module.defined_func(id).unwrap();
            let calls = f
                .block_insts(check)
                .filter(|iid| f.insts[iid.index()].op == Opcode::Call)
                .count();
            let expected = match case {
                Mutated => 2,
                Restarted | Loop => 1,
                ResetLoop | Single => 0,
            };
            assert_eq!(calls, expected, "{case:?}");
        }
    }

    #[test]
    fn elides_known_null_drop_glue_and_collapses_empty_cleanup_pad() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern("rust_eh_personality", Signature::new(vec![], vec![], CallingConv::C));
        let ext_pop = mb.declare_extern("inject_pop", Signature::new(vec![TypeId::PTR], vec![TypeId::PTR], CallingConv::Rust));
        let ext_drop_slow = mb.declare_extern("raw_task_drop", Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust));
        let ext_panic_cleanup = mb.declare_extern(
            "core::panicking::panic_in_cleanup",
            Signature::new(vec![], vec![], CallingConv::Rust),
        );
        let drop_glue = mb.declare_function(
            "drop_glue_option_notified",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(drop_glue);
            fb.func_mut().meta.linkage = Linkage::Internal;
            let p = fb.param(0);
            let bb0 = fb.create_block();
            let bb_ret = fb.create_block();
            let bb_slow = fb.create_block();
            fb.switch_to_block(bb0);
            let v = fb.load(p, TypeId::PTR, 8);
            let null = fb.const_zero(TypeId::PTR);
            let is_null = fb.icmp(ICmpPred::Eq, v, null);
            fb.branch(is_null, bb_ret, bb_slow);
            fb.switch_to_block(bb_ret);
            fb.ret(&[]);
            fb.switch_to_block(bb_slow);
            fb.call(ext_drop_slow, &[v], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }

        let caller = mb.declare_function(
            "next_task_cold_shape",
            vec![TypeId::PTR],
            vec![TypeId::PTR],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            fb.func_mut().meta.personality = Some(pers);
            let q = fb.param(0);
            let s0 = fb.create_slot(8, 8);
            let bb0 = fb.create_block();
            let bb_lp = fb.create_block();
            let bb_abort = fb.create_block();
            let bb_resume = fb.create_block();
            let bb_ok = fb.create_block();
            let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();

            fb.switch_to_block(bb0);
            let sp = fb.addr_of_slot(s0);
            let null = fb.const_zero(TypeId::PTR);
            fb.store(sp, null, 8);
            let (_, popped) = fb.invoke(ext_pop, &[q], TypeId::PTR, bb_ok, bb_lp, None, None);

            fb.switch_to_block(bb_lp);
            let (_, lp) = fb.landingpad(lp_ty, pers, true, vec![]);
            let exn = fb.extract_result(lp, 0);
            fb.invoke(drop_glue, &[sp], TypeId::VOID, bb_resume, bb_abort, None, None);

            fb.switch_to_block(bb_abort);
            let _ = fb.landingpad(lp_ty, pers, false, vec![EhClause::Filter(vec![])]);
            fb.call(ext_panic_cleanup, &[], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(bb_resume);
            fb.resume(exn);

            fb.switch_to_block(bb_ok);
            fb.ret(&[popped.unwrap()]);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_module_pass(InvokeToCallPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let f = m.defined_func(caller).unwrap();
        let has_invoke = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .any(|iid| f.insts[iid.index()].op == Opcode::Invoke);
        let has_lp = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .any(|iid| f.insts[iid.index()].op == Opcode::LandingPad);
        assert!(!has_invoke, "empty cleanup invoke must collapse to plain call");
        assert!(!has_lp, "orphaned cleanup landingpad must be pruned");
        assert_eq!(f.meta.personality, None, "personality must clear once no EH pads remain");
    }

    #[test]
    fn slot_guard_rejects_loop_carried_phi_swap() {
        use super::{GuardBytes, eval_callee_noop};
        use wz_ir::InstFlags;

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let effect = mb.declare_extern("effect", Signature::new(vec![], vec![], CallingConv::C));
        let guard = mb.declare_function("guard", vec![TypeId::PTR], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(guard);
            fb.func_mut().meta.linkage = Linkage::Internal;
            let p = fb.param(0);
            let entry = fb.create_block();
            let header = fb.create_block();
            let done = fb.create_block();
            let work = fb.create_block();

            fb.switch_to_block(entry);
            let tag = fb.load(p, TypeId::I8, 1);
            let one = fb.const_int(TypeId::I8, 1);
            let two = fb.const_int(TypeId::I8, 2);
            let enter = fb.icmp(ICmpPred::Eq, tag, one);
            fb.branch(enter, header, done);

            fb.switch_to_block(header);
            let (phi_a, a) = fb.phi(TypeId::I8, &[(entry, one)]);
            let (phi_b, b) = fb.phi(TypeId::I8, &[(entry, two)]);
            fb.add_phi_incoming(phi_a, header, b);
            fb.add_phi_incoming(phi_b, header, a);
            let low = fb.binop(Opcode::And, InstFlags::NONE, b, one);
            let key = fb.binop(Opcode::Or, InstFlags::NONE, a, low);
            fb.switch(key, work, vec![(1, header), (2, done)]);

            fb.switch_to_block(work);
            fb.call(effect, &[], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.switch_to_block(done);
            fb.ret(&[]);
            fb.finish();
        }
        let module = mb.finish();
        verify_module(&module).unwrap();
        let f = module.defined_func(guard).unwrap();
        assert!(eval_callee_noop(f, GuardBytes::Slot(&[Some(0)])));
        // Parallel PHIs swap (1, 2) to (2, 1), so key 3 calls effect.
        // Sequential updates produce (2, 2) and incorrectly take the return.
        assert!(!eval_callee_noop(f, GuardBytes::Slot(&[Some(1)])));
    }

    #[test]
    fn preserves_catch_all_and_non_null_drop_glue() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern("rust_eh_personality", Signature::new(vec![], vec![], CallingConv::C));
        let ext_pop = mb.declare_extern("may_unwind", Signature::new(vec![], vec![], CallingConv::Rust));
        let ext_drop_slow = mb.declare_extern("raw_drop", Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust));
        let drop_glue = mb.declare_function(
            "drop_glue_nonnull",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(drop_glue);
            fb.func_mut().meta.linkage = Linkage::Internal;
            let p = fb.param(0);
            let bb0 = fb.create_block();
            let bb_ret = fb.create_block();
            let bb_slow = fb.create_block();
            fb.switch_to_block(bb0);
            let v = fb.load(p, TypeId::PTR, 8);
            let null = fb.const_zero(TypeId::PTR);
            let is_null = fb.icmp(ICmpPred::Eq, v, null);
            fb.branch(is_null, bb_ret, bb_slow);
            fb.switch_to_block(bb_ret);
            fb.ret(&[]);
            fb.switch_to_block(bb_slow);
            fb.call(ext_drop_slow, &[v], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }
        let caller = mb.declare_function(
            "keep_catch_and_nonnull",
            vec![TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            fb.func_mut().meta.personality = Some(pers);
            let dyn_p = fb.param(0);
            let s0 = fb.create_slot(8, 8);
            let bb0 = fb.create_block();
            let bb_lp = fb.create_block();
            let bb_ok = fb.create_block();
            let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
            fb.switch_to_block(bb0);
            let sp = fb.addr_of_slot(s0);
            fb.store(sp, dyn_p, 8);
            fb.invoke(ext_pop, &[], TypeId::VOID, bb_ok, bb_lp, None, None);
            fb.switch_to_block(bb_lp);
            let (_, lp) = fb.landingpad(lp_ty, pers, true, vec![EhClause::CatchAll]);
            let exn = fb.extract_result(lp, 0);
            fb.resume(exn);
            fb.switch_to_block(bb_ok);
            fb.call(drop_glue, &[sp], TypeId::VOID, None, None);
            fb.ret(&[]);
            fb.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_module_pass(InvokeToCallPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        let f = m.defined_func(caller).unwrap();
        let invokes = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Invoke)
            .count();
        let calls = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Call)
            .count();
        assert_eq!(invokes, 1, "catch_all landingpad must never be folded");
        assert_eq!(calls, 1, "drop_glue on dynamic non-const slot must never be elided");
    }
}
