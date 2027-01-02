//! Eligibility and frame ownership for frameless fast-path extraction.

use super::*;
use wz_ir::{EhAux, SlotId};

const MAX_INSTS: usize = 750;
pub(super) const MAX_SCAN_INSTS: usize = 1_280;

pub(super) struct Candidate {
    pub(super) can_peel: bool,
    pub(super) large_scan: bool,
}

fn slot_op(op: Opcode) -> bool {
    matches!(op, Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd)
}

fn removes_frame(op: Opcode) -> bool {
    matches!(op, Opcode::Call | Opcode::IndirectCall | Opcode::Invoke | Opcode::AddrOfSlot)
}

pub(super) const MAX_SLOT_ADDR_DEPTH: u8 = 8;

fn is_hard_slow_boundary(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Call
            | Opcode::IndirectCall
            | Opcode::Invoke
            | Opcode::LandingPad
            | Opcode::Resume
            | Opcode::CleanupPad
            | Opcode::CleanupRet
    )
}

/// Classifies SSA values that are pure rematerializable slot-address chains
/// (`AddrOfSlot(s)` followed by up to `MAX_SLOT_ADDR_DEPTH` `Bitcast(ptr->ptr)` or
/// constant-offset `PtrOffset` steps).
pub(super) struct HotSlotInfo {
    roots: Vec<Option<SlotId>>,
}

impl HotSlotInfo {
    pub(super) fn compute(f: &Function) -> Self {
        let n = f.values.len();
        if f.slots.is_empty() || n == 0 {
            return Self { roots: vec![None; n] };
        }
        let mut state = vec![0u8; n];
        let mut roots = vec![None; n];
        let mut depths = vec![0u8; n];
        let mut chain: Vec<usize> = Vec::new();
        for bi in 0..f.blocks.len() {
            for iid in f.block_insts(BlockId::from_usize(bi)) {
                let res = f.insts[iid.index()].result;
                if !res.is_valid() || res.index() >= n || state[res.index()] != 0 {
                    continue;
                }
                chain.clear();
                let mut cur = res;
                let base: Option<(SlotId, u8, bool)> = loop {
                    if !cur.is_valid() || cur.index() >= n {
                        break None;
                    }
                    let ci = cur.index();
                    match state[ci] {
                        1 | 2 => break None,
                        3 => break roots[ci].map(|s| (s, depths[ci], false)),
                        _ => {}
                    }
                    state[ci] = 2;
                    let meta = f.values[ci];
                    if meta.flags.contains(ValueFlags::IS_PARAM) {
                        chain.push(ci);
                        break None;
                    }
                    let def_idx = meta.def as usize;
                    if !f.inst_links.get(def_idx).is_some_and(|l| l.block.is_valid()) {
                        chain.push(ci);
                        break None;
                    }
                    let inst = f.insts[def_idx];
                    match inst.op {
                        Opcode::AddrOfSlot => {
                            chain.push(ci);
                            let Some(&raw) = f.inst_raw_operands(&inst).first() else {
                                break None;
                            };
                            let slot = SlotId::new(raw);
                            if slot.is_invalid() || slot.index() >= f.slots.len() {
                                break None;
                            }
                            break Some((slot, 0, true));
                        }
                        Opcode::Bitcast => {
                            chain.push(ci);
                            if meta.ty != TypeId::PTR {
                                break None;
                            }
                            let Some(&raw) = f.inst_raw_operands(&inst).first() else {
                                break None;
                            };
                            cur = ValueId::new(raw);
                        }
                        Opcode::PtrOffset => {
                            chain.push(ci);
                            let ops = f.inst_raw_operands(&inst);
                            if ops.len() < 2
                                || crate::passes::util::const_int_of(f, ValueId::new(ops[1]))
                                    .is_none()
                            {
                                break None;
                            }
                            cur = ValueId::new(ops[0]);
                        }
                        _ => {
                            chain.push(ci);
                            break None;
                        }
                    }
                };
                if let Some((slot, base_depth, includes_root)) = base {
                    let start_d = if includes_root { 0 } else { base_depth + 1 };
                    let mut ok = true;
                    for (step, &ci) in chain.iter().rev().enumerate() {
                        let d = start_d + step as u8;
                        if d > MAX_SLOT_ADDR_DEPTH {
                            ok = false;
                            break;
                        }
                        state[ci] = 3;
                        roots[ci] = Some(slot);
                        depths[ci] = d;
                    }
                    if !ok {
                        for &ci in &chain {
                            state[ci] = 1;
                            roots[ci] = None;
                        }
                    }
                } else {
                    for &ci in &chain {
                        state[ci] = 1;
                        roots[ci] = None;
                    }
                }
            }
        }
        Self { roots }
    }

    #[inline]
    pub(super) fn slot_root(&self, v: ValueId) -> Option<SlotId> {
        v.is_valid().then(|| self.roots.get(v.index()).copied().flatten()).flatten()
    }

    pub(super) fn is_pure_slot_addr_inst(&self, inst: &Inst) -> bool {
        inst.result.is_valid() && self.slot_root(inst.result).is_some()
    }

    pub(super) fn pure_slot_store_root(&self, f: &Function, inst: &Inst) -> Option<SlotId> {
        if inst.op != Opcode::Store || inst.flags.contains(InstFlags::VOLATILE) {
            return None;
        }
        let ops = f.inst_raw_operands(inst);
        if ops.len() < 3 {
            return None;
        }
        let slot = self.slot_root(ValueId::new(ops[0]))?;
        self.slot_root(ValueId::new(ops[1])).is_none().then_some(slot)
    }

    pub(super) fn is_real_slot_use(&self, f: &Function, inst: &Inst) -> bool {
        if self.is_pure_slot_addr_inst(inst) || self.pure_slot_store_root(f, inst).is_some() {
            return false;
        }
        let mut uses_slot = false;
        for_each_inst_value_use(f, inst, |u| {
            if self.slot_root(u).is_some() {
                uses_slot = true;
            }
        });
        uses_slot
    }
}

fn is_darwin_tls_call(module: &Module, f: &Function, inst: &Inst) -> bool {
    module.target.os == Os::MacOs
        && inst.op == Opcode::AddrOfGlobal
        && !inst.flags.contains(InstFlags::GLOBAL_IS_FUNC)
        && f.inst_raw_operands(inst)
            .first()
            .and_then(|&id| module.data_object(wz_ir::DataId::new(id)))
            .is_some_and(|d| d.section == wz_ir::DataSection::Tls)
}

pub(super) fn is_slow_block_inst(
    module: &Module,
    f: &Function,
    inst: &Inst,
    slot_info: &HotSlotInfo,
) -> bool {
    is_hard_slow_boundary(inst.op)
        || is_darwin_tls_call(module, f, inst)
        || slot_info.is_real_slot_use(f, inst)
}

pub(super) fn scan_candidate(module: &Module, f: &Function) -> Option<Candidate> {
    if f.meta.cold
        || f.meta.no_inline
        || f.sig.variadic
        || f.blocks.len() < 3
        || super::super::hot_split::cold_fragment_parent(&f.name).is_some()
        || !matches!(f.meta.calling_conv, CallingConv::Rust | CallingConv::C | CallingConv::Fast)
        || !f.sig.param_attrs.iter().all(|a| matches!(a.kind, ParamKind::Plain | ParamKind::SRet))
        || !f.sig.returns.iter().copied().all(super::super::hot_split::is_abi_safe_type)
        || f.slots.iter().any(|s| s.scalable)
    {
        return None;
    }

    let mut can_peel = f.meta.personality.is_none() && f.blocks.len() >= 4;
    let mut work = false;
    let limit = if f.sig.sret_index().is_some() && f.aux_calls.len() >= MIN_SCAN_CALLS {
        MAX_SCAN_INSTS
    } else {
        MAX_INSTS
    };
    let mut count = 0;
    for bi in 0..f.blocks.len() {
        for iid in f.block_insts(BlockId::from_usize(bi)) {
            count += 1;
            if count > limit {
                return None;
            }
            let inst = f.insts[iid.index()];
            match inst.op {
                Opcode::CatchSwitch
                | Opcode::CatchPad
                | Opcode::CatchRet
                | Opcode::InlineAsm
                | Opcode::InlineAsmBr
                | Opcode::SveOp => return None,
                Opcode::TailCall if f.aux_calls.get(inst.aux as usize)?.funclet.is_some() => {
                    return None;
                }
                _ => {}
            }
            let is_tls = is_darwin_tls_call(module, f, &inst);
            if bi == 0 && (is_hard_slow_boundary(inst.op) || is_tls) {
                return None;
            }
            work |= removes_frame(inst.op) || is_tls;
            if (is_hard_slow_boundary(inst.op) || is_tls || inst.op == Opcode::AddrOfSlot)
                && inst.op != Opcode::Call
            {
                can_peel = false;
            }
        }
    }
    work.then_some(Candidate { can_peel, large_scan: count > MAX_INSTS })
}

pub(super) struct HotValidation {
    pub(super) atomic: bool,
    pub(super) lifetime_starts: FxHashSet<SlotId>,
    pub(super) sunk_stores: Vec<(BlockId, SlotId, InstId)>,
}

/// Allow `LifetimeStart`/`LifetimeEnd`, pure `AddrOfSlot` chains, and non-loop `PureSlotStore`s
/// in `hot` only when every real use of those slots lies strictly outside `hot`.
pub(super) fn validate_hot(
    module: &Module,
    f: &Function,
    hot: &[bool],
    loops: &LoopForest,
    slot_info: &HotSlotInfo,
) -> Option<HotValidation> {
    let mut atomic = false;
    let mut hot_lifetime_starts = FxHashSet::default();
    let mut hot_lifetime_ends = FxHashSet::default();
    let mut sunk_stores = Vec::new();
    let mut sunk_slots = FxHashSet::default();
    for (bi, &keep) in hot.iter().enumerate() {
        if !keep {
            continue;
        }
        let bb = BlockId::from_usize(bi);
        for iid in f.block_insts(bb) {
            let inst = &f.insts[iid.index()];
            let op = inst.op;
            if is_hard_slow_boundary(op)
                || is_darwin_tls_call(module, f, inst)
                || slot_info.is_real_slot_use(f, inst)
            {
                return None;
            }
            if op == Opcode::AddrOfSlot && !slot_info.is_pure_slot_addr_inst(inst) {
                return None;
            }
            if let Some(slot) = slot_info.pure_slot_store_root(f, inst) {
                if loops.loop_depth(bb) != 0 {
                    return None;
                }
                sunk_stores.push((bb, slot, iid));
                sunk_slots.insert(slot);
            }
            if op == Opcode::LifetimeStart {
                if let Some(&raw) = f.inst_raw_operands(inst).first() {
                    hot_lifetime_starts.insert(SlotId::new(raw));
                }
            } else if op == Opcode::LifetimeEnd
                && let Some(&raw) = f.inst_raw_operands(inst).first()
            {
                hot_lifetime_ends.insert(SlotId::new(raw));
            }
            atomic |= matches!(
                op,
                Opcode::AtomicLoad | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicCmpXchg
            );
        }
    }
    // Reject if a hot block ends the lifetime of a slot before entering a slow cut (conservative).
    if hot_lifetime_ends.iter().any(|s| hot_lifetime_starts.contains(s) || sunk_slots.contains(s)) {
        // Still fine if `LifetimeEnd` only happens on a hot return path, which dominates no cut;
        // verify no slow block uses a slot whose `LifetimeEnd` lies on a block that can reach `!hot`.
        let mut can_reach_slow = vec![false; hot.len()];
        let mut work = Vec::new();
        for bi in 0..hot.len() {
            if !hot[bi] {
                continue;
            }
            let last = f.blocks[bi].last_inst;
            if last.is_valid()
                && f.terminator_succs(&f.insts[last.index()])
                    .iter()
                    .any(|&s| !hot[s.index()])
            {
                can_reach_slow[bi] = true;
                work.push(bi);
            }
        }
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); hot.len()];
        for bi in 0..hot.len() {
            let last = f.blocks[bi].last_inst;
            if last.is_valid() {
                for s in f.terminator_succs(&f.insts[last.index()]) {
                    if s.index() < hot.len() {
                        preds[s.index()].push(bi);
                    }
                }
            }
        }
        while let Some(b) = work.pop() {
            for &p in &preds[b] {
                if hot[p] && !can_reach_slow[p] {
                    can_reach_slow[p] = true;
                    work.push(p);
                }
            }
        }
        for (bi, &reaches_slow) in can_reach_slow.iter().enumerate().take(hot.len()) {
            if !reaches_slow {
                continue;
            }
            for iid in f.block_insts(BlockId::from_usize(bi)) {
                let inst = &f.insts[iid.index()];
                if inst.op == Opcode::LifetimeEnd
                    && f.inst_raw_operands(inst).first().is_some_and(|&raw| {
                        let s = SlotId::new(raw);
                        hot_lifetime_starts.contains(&s) || sunk_slots.contains(&s)
                    })
                {
                    return None;
                }
            }
        }
    }
    (atomic || hot.len() >= 4).then_some(HotValidation {
        atomic,
        lifetime_starts: hot_lifetime_starts,
        sunk_stores,
    })
}

pub(super) const MIN_SCAN_CALLS: usize = 4;

/// Only widen for a real load loop with call-heavy exits. Except for a single
/// bounded sret epilogue, all nontrivial blocks must have a single owner.
/// A slow arm may not restart the scan, even through an irreducible edge.
pub(super) fn private_scan_exits<'a>(
    f: &Function,
    hot: &[bool],
    loops: &LoopForest,
    exits: impl Iterator<Item = &'a [BlockId]>,
) -> bool {
    let scans = hot.iter().enumerate().any(|(i, &keep)| {
        let bb = BlockId::from_usize(i);
        keep && !f.blocks[i].cold && loops.loop_depth(bb) != 0
            && f.block_insts(bb).any(|id| {
                matches!(f.insts[id.index()].op, Opcode::Load | Opcode::VecMaskedLoad)
            })
    });
    if !scans {
        return false;
    }
    let mut seen = hot.to_vec();
    let mut copied_epilogue = false;
    let mut calls = 0;
    for exit in exits {
        for &bb in exit {
            let shared = std::mem::replace(&mut seen[bb.index()], true);
            if shared && hot[bb.index()] && !copied_epilogue && small_sret_return(f, bb) {
                copied_epilogue = true;
                continue;
            }
            for id in f.block_insts(bb) {
                match f.insts[id.index()].op {
                    Opcode::Phi | Opcode::LifetimeEnd | Opcode::Return => {}
                    _ if shared => return false,
                    Opcode::Call | Opcode::Invoke | Opcode::IndirectCall => calls += 1,
                    _ => {}
                }
            }
        }
    }
    calls >= MIN_SCAN_CALLS
}

pub(super) fn profitable_non_loop(
    f: &Function,
    cfg: &CfgInfo,
    hot: &[bool],
    slot_info: &HotSlotInfo,
    atomic: bool,
    cuts: usize,
    cloned: usize,
) -> bool {
    let max_cloned = if atomic && cuts == 1 { 550 } else { 384 };
    if cuts > 3 || cloned > max_cloned {
        return false;
    }
    let mut eliminated = false;
    let mut hot_cost = 0;
    let mut slow_cost = 0;
    let mut removed = 0;
    for (bi, &keep) in hot.iter().enumerate() {
        let bb = BlockId::from_usize(bi);
        if !cfg.is_reachable(bb) {
            continue;
        }
        for iid in f.block_insts(bb) {
            let inst = &f.insts[iid.index()];
            let op = inst.op;
            // A call-free enum arm alone is weak evidence for outlining most
            // variants. Count explicit labels even when they share a target.
            if keep && !atomic && op == Opcode::Switch {
                let cases = &f.aux_switches[inst.aux as usize].cases;
                let exits = cases.iter().filter(|(_, dst)| !hot[dst.index()]).count();
                if exits >= 2 && exits * 2 >= cases.len() {
                    return false;
                }
            }
            if !keep {
                removed += 1;
                eliminated |= removes_frame(op);
            } else if slot_info.is_pure_slot_addr_inst(inst) {
                eliminated |= op == Opcode::AddrOfSlot;
                continue;
            } else if slot_info.pure_slot_store_root(f, inst).is_some() {
                eliminated = true;
                slow_cost += 1;
                continue;
            }
            if matches!(
                op,
                Opcode::ConstInt
                    | Opcode::ConstFloat
                    | Opcode::ConstVec
                    | Opcode::ConstZero
                    | Opcode::ConstUndef
                    | Opcode::ConstPoison
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd
            ) {
                continue;
            }
            if keep {
                hot_cost += 1;
            } else {
                slow_cost += 1;
            }
        }
    }
    // Shared suffixes are removed only once. Cloned hot joins remain in the caller.
    let duplicate_cost = cloned.saturating_sub(removed);
    let (max_hot, min_slow) = if atomic { (64, 2) } else { (32, 4) };
    eliminated && duplicate_cost <= 24 && hot_cost <= max_hot && slow_cost >= min_slow
}

pub(super) struct RegionResources {
    slots: Vec<SlotId>,
    hoisted_lifetimes: Vec<SlotId>,
    pub(super) needs_personality: bool,
}

fn backward_reach(cfg: &CfgInfo, seeds: &[BlockId], allowed: &[bool]) -> Vec<bool> {
    let (mut seen, mut work) = (vec![false; allowed.len()], Vec::with_capacity(seeds.len()));
    for &b in seeds {
        if !seen[b.index()] {
            seen[b.index()] = true;
            work.push(b);
        }
    }
    while let Some(b) = work.pop() {
        for &p in cfg.preds(b) {
            if allowed[p.index()] && !seen[p.index()] {
                seen[p.index()] = true;
                work.push(p);
            }
        }
    }
    seen
}

/// A sibling `TailCall` destroys the helper frame. Reject if any `AddrOfSlot` (or derived
/// pointer) reaches a `TailCall` directly or escapes into memory/calls/copies/PtrToInt
/// on any block in `reach` that can reach a `TailCall`.
fn tail_may_borrow_frame(
    f: &Function,
    cfg: &CfgInfo,
    reach: &[BlockId],
    in_reach: &[bool],
    remat_vals: &[ValueId],
    slot_info: &HotSlotInfo,
    tail_bbs: &[BlockId],
) -> bool {
    if tail_bbs.is_empty() {
        return false;
    }
    let can_reach = backward_reach(cfg, tail_bbs, in_reach);
    let mut derived: FxHashSet<ValueId> = remat_vals
        .iter()
        .copied()
        .filter(|&v| slot_info.slot_root(v).is_some())
        .collect();
    let entry_t = reach[0];
    let has = |d: &FxHashSet<ValueId>, ops: &[u32], i: usize| {
        ops.get(i).is_some_and(|&w| d.contains(&ValueId::new(w)))
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &bb in reach.iter().filter(|&&b| can_reach[b.index()]) {
            for iid in f.block_insts(bb) {
                let inst = f.insts[iid.index()];
                if !inst.result.is_valid() || derived.contains(&inst.result) {
                    continue;
                }
                let ops = f.inst_raw_operands(&inst);
                let fwd = match inst.op {
                    Opcode::AddrOfSlot => true,
                    Opcode::PtrOffset => has(&derived, ops, 0),
                    Opcode::Bitcast => {
                        f.values[inst.result.index()].ty == TypeId::PTR && has(&derived, ops, 0)
                    }
                    Opcode::Select => has(&derived, ops, 1) || has(&derived, ops, 2),
                    Opcode::Phi => {
                        let mut any = false;
                        f.for_each_phi_incoming(&inst, |p, v| {
                            any |= (bb == entry_t || in_reach[p.index()]) && derived.contains(&v);
                        });
                        any
                    }
                    _ => false,
                };
                if fwd {
                    derived.insert(inst.result);
                    changed = true;
                }
            }
        }
    }
    if derived.is_empty() {
        return false;
    }
    for &bb in reach.iter().filter(|&&b| can_reach[b.index()]) {
        for iid in f.block_insts(bb) {
            let inst = f.insts[iid.index()];
            let ops = f.inst_raw_operands(&inst);
            let escapes = match inst.op {
                Opcode::AddrOfSlot
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd
                | Opcode::Phi
                | Opcode::Load
                | Opcode::AtomicLoad
                | Opcode::ICmp
                | Opcode::Prefetch => false,
                Opcode::PtrOffset => has(&derived, ops, 1),
                Opcode::Bitcast => {
                    inst.result.is_valid()
                        && f.values[inst.result.index()].ty != TypeId::PTR
                        && has(&derived, ops, 0)
                }
                Opcode::Select => has(&derived, ops, 0),
                Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => has(&derived, ops, 1),
                Opcode::AtomicCmpXchg
                | Opcode::Memset
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore => has(&derived, ops, 1) || has(&derived, ops, 2),
                _ => {
                    let mut u = false;
                    for_each_inst_value_use(f, &inst, |v| u |= derived.contains(&v));
                    u
                }
            };
            if escapes {
                return true;
            }
        }
    }
    false
}

pub(super) fn analyze_region(
    f: &Function,
    cfg: &CfgInfo,
    reach: &[BlockId],
    in_reach: &[bool],
    remat_vals: &[ValueId],
    slot_info: &HotSlotInfo,
    hot_lifetime_starts: &FxHashSet<SlotId>,
) -> Option<RegionResources> {
    // `validate_hot` forbids real uses of caller slots and calls inside `hot`, so no
    // pointer crossing from `hot` into `reach` can borrow a caller stack slot. Any
    // rematerialized `AddrOfSlot` chains from `hot` are allocated privately in the helper.
    let mut slots = Vec::new();
    let mut needs_personality = false;
    let mut tail_bbs = Vec::new();
    for &v in remat_vals {
        let meta = f.values[v.index()];
        if !meta.flags.contains(ValueFlags::IS_PARAM) {
            let inst = f.insts[meta.def as usize];
            if inst.op == Opcode::AddrOfSlot {
                let slot = SlotId::new(*f.inst_raw_operands(&inst).first()?);
                f.slots.get(slot.index())?;
                slots.push(slot);
            }
        }
    }
    for &bb in reach {
        for iid in f.block_insts(bb) {
            let inst = f.insts[iid.index()];
            let ops = f.inst_raw_operands(&inst);
            match inst.op {
                op if slot_op(op) => {
                    let slot = SlotId::new(*ops.first()?);
                    f.slots.get(slot.index())?;
                    slots.push(slot);
                }
                Opcode::Invoke => {
                    if ops.len() < 2 {
                        return None;
                    }
                    needs_personality = true;
                }
                Opcode::LandingPad => {
                    let EhAux::LandingPad { personality, .. } = f.aux_eh.get(inst.aux as usize)?
                    else {
                        return None;
                    };
                    if Some(*personality) != f.meta.personality {
                        return None;
                    }
                    needs_personality = true;
                }
                Opcode::Resume | Opcode::CleanupPad | Opcode::CleanupRet => needs_personality = true,
                Opcode::TailCall => tail_bbs.push(bb),
                _ => {}
            }
        }
    }
    if needs_personality && f.meta.personality.is_none() {
        return None;
    }
    if !slots.is_empty()
        && tail_may_borrow_frame(f, cfg, reach, in_reach, remat_vals, slot_info, &tail_bbs)
    {
        return None;
    }
    slots.sort_unstable();
    slots.dedup();
    let hoisted_lifetimes: Vec<SlotId> = slots
        .iter()
        .copied()
        .filter(|s| hot_lifetime_starts.contains(s))
        .collect();
    Some(RegionResources { slots, hoisted_lifetimes, needs_personality })
}

pub(super) fn emit_hoisted_lifetimes(
    helper: &mut Function,
    bb0: BlockId,
    resources: &RegionResources,
    slot_map: &FxHashMap<SlotId, SlotId>,
) {
    for &old_slot in &resources.hoisted_lifetimes {
        let new_slot = slot_map[&old_slot];
        let (ops_start, ops_len) = helper.push_operands(&[new_slot.raw()]);
        helper.append_inst(
            bb0,
            Inst {
                op: Opcode::LifetimeStart,
                flags: InstFlags::NONE,
                result: ValueId::INVALID,
                ops_start,
                ops_len,
                aux: 0,
            },
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn collect_sunk_stores_for_cut(
    f: &Function,
    cfg: &CfgInfo,
    dom: &DomTree,
    hot: &[bool],
    slot_info: &HotSlotInfo,
    hot_sunk_stores: &[(BlockId, SlotId, InstId)],
    t: BlockId,
    hot_preds: &[BlockId],
    reach: &[BlockId],
    remat_vals: &[ValueId],
) -> Option<Vec<InstId>> {
    if hot_sunk_stores.is_empty() {
        return Some(Vec::new());
    }
    let mut reach_slots: FxHashSet<SlotId> =
        remat_vals.iter().filter_map(|&v| slot_info.slot_root(v)).collect();
    for &bb in reach {
        for iid in f.block_insts(bb) {
            let inst = &f.insts[iid.index()];
            if inst.op == Opcode::AddrOfSlot
                && let Some(&raw) = f.inst_raw_operands(inst).first()
            {
                reach_slots.insert(SlotId::new(raw));
            }
        }
    }
    if reach_slots.is_empty() {
        return Some(Vec::new());
    }
    let hot_reaches_t = backward_reach(cfg, hot_preds, hot);
    let mut per_block: FxHashMap<BlockId, Vec<InstId>> = FxHashMap::default();
    for &(sb, slot, iid) in hot_sunk_stores {
        if !reach_slots.contains(&slot) || !hot_reaches_t[sb.index()] {
            continue;
        }
        if !dom.strictly_dominates(sb, t) {
            return None;
        }
        per_block.entry(sb).or_default().push(iid);
    }
    if per_block.is_empty() {
        return Some(Vec::new());
    }
    let (mut dom_chain, mut cur) = (Vec::new(), dom.idom(t));
    while let Some(b) = cur {
        if per_block.contains_key(&b) {
            dom_chain.push(b);
        }
        cur = dom.idom(b);
    }
    let mut ordered = Vec::new();
    for b in dom_chain.into_iter().rev() {
        if let Some(insts) = per_block.remove(&b) {
            ordered.extend(insts);
        }
    }
    per_block.is_empty().then_some(ordered)
}

pub(super) fn emit_sunk_stores(
    caller: &Function,
    helper: &mut Function,
    bb0: BlockId,
    sunk_stores: &[InstId],
    val_map: &FxHashMap<ValueId, ValueId>,
) {
    for &iid in sunk_stores {
        let old = caller.insts[iid.index()];
        let ops = caller.inst_raw_operands(&old);
        let (ptr, val) = (val_map[&ValueId::new(ops[0])], val_map[&ValueId::new(ops[1])]);
        let (ops_start, ops_len) = helper.push_operands(&[ptr.raw(), val.raw(), ops[2]]);
        helper.append_inst(
            bb0,
            Inst {
                op: Opcode::Store,
                flags: old.flags,
                result: ValueId::INVALID,
                ops_start,
                ops_len,
                aux: old.aux,
            },
        );
    }
}

pub(super) fn allocate_slots(
    caller: &Function,
    helper: &mut Function,
    resources: &RegionResources,
) -> FxHashMap<SlotId, SlotId> {
    resources.slots.iter().map(|&old| {
        let new = helper.create_slot(caller.slots[old.index()].clone());
        (old, new)
    }).collect()
}

pub(super) fn clone_special(
    caller: &Function,
    h: &mut Function,
    old: Inst,
    result: ValueId,
    values: &FxHashMap<ValueId, ValueId>,
    blocks: &FxHashMap<BlockId, BlockId>,
    slots: &FxHashMap<SlotId, SlotId>,
) -> Inst {
    let ops = caller.inst_raw_operands(&old);
    let value = |raw| values[&ValueId::new(raw)].raw();
    let mut aux = old.aux;
    let (ops_start, ops_len) = match old.op {
        Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd => {
            h.push_operands(&[slots[&SlotId::new(ops[0])].raw()])
        }
        Opcode::Call | Opcode::IndirectCall | Opcode::TailCall | Opcode::Invoke => {
            let mut words = Vec::with_capacity(ops.len());
            let args = if old.op == Opcode::Invoke {
                words.push(blocks[&BlockId::new(ops[0])].raw());
                words.push(blocks[&BlockId::new(ops[1])].raw());
                &ops[2..]
            } else {
                ops
            };
            // For indirect calls the callee pointer is the first SSA operand.
            words.extend(args.iter().copied().map(value));
            aux = h.aux_calls.len() as u16;
            let mut cd = caller.aux_calls[old.aux as usize].clone();
            cd.funclet = cd.funclet.map(|tok| values[&tok]);
            h.aux_calls.push(cd);
            h.push_operands(&words)
        }
        Opcode::LandingPad => {
            aux = h.aux_eh.len() as u16;
            h.aux_eh.push(caller.aux_eh[old.aux as usize].clone());
            (0, 0)
        }
        Opcode::CleanupPad => {
            let words: Vec<u32> = ops.iter().copied().map(value).collect();
            h.push_operands(&words)
        }
        Opcode::CleanupRet => {
            let tok = value(ops[0]);
            if old.flags.contains(InstFlags::HAS_UNWIND_DEST) {
                h.push_operands(&[tok, blocks[&BlockId::new(ops[1])].raw()])
            } else {
                h.push_operands(&[tok])
            }
        }
        Opcode::Resume => h.push_operands(&[value(ops[0])]),
        Opcode::AtomicNotify => h.push_operands(&[value(ops[0]), value(ops[1]), ops[2]]),
        Opcode::AtomicWait => {
            h.push_operands(&[value(ops[0]), value(ops[1]), value(ops[2]), ops[3]])
        }
        _ => unreachable!("unexpected special opcode {}", old.op),
    };
    Inst { result, ops_start, ops_len, aux, ..old }
}

pub(super) fn cleanup_caller(caller: &mut Function) {
    if crate::passes::cfg_simplify::prune_dead_blocks_and_eh_pads(caller).is_none() {
        caller.recompute_cfg();
    }
    // Remove dead pure slot-address chains (`AddrOfSlot` -> `PtrOffset`/`Bitcast`) and
    // orphaned `LifetimeStart`/`LifetimeEnd` markers left behind in `hot` blocks once their
    // slow-side users have been moved into cold helpers.
    loop {
        let mut used = vec![false; caller.values.len()];
        for bi in 0..caller.blocks.len() {
            for iid in caller.block_insts(BlockId::from_usize(bi)) {
                let inst = &caller.insts[iid.index()];
                for_each_inst_value_use(caller, inst, |v| {
                    if v.is_valid() && v.index() < used.len() {
                        used[v.index()] = true;
                    }
                });
            }
        }
        let mut dead = Vec::new();
        for bi in 0..caller.blocks.len() {
            for iid in caller.block_insts(BlockId::from_usize(bi)) {
                let inst = caller.insts[iid.index()];
                if matches!(inst.op, Opcode::AddrOfSlot | Opcode::Bitcast | Opcode::PtrOffset)
                    && inst.result.is_valid()
                    && !used[inst.result.index()]
                {
                    dead.push(iid);
                }
            }
        }
        if dead.is_empty() {
            break;
        }
        for iid in dead {
            caller.unlink_inst(iid);
        }
    }
    let mut live_addr_slots = FxHashSet::default();
    for bi in 0..caller.blocks.len() {
        for iid in caller.block_insts(BlockId::from_usize(bi)) {
            let inst = &caller.insts[iid.index()];
            if inst.op == Opcode::AddrOfSlot
                && let Some(&raw) = caller.inst_raw_operands(inst).first()
            {
                live_addr_slots.insert(SlotId::new(raw));
            }
        }
    }
    let mut dead_lifetimes = Vec::new();
    for bi in 0..caller.blocks.len() {
        for iid in caller.block_insts(BlockId::from_usize(bi)) {
            let inst = &caller.insts[iid.index()];
            if matches!(inst.op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
                && caller
                    .inst_raw_operands(inst)
                    .first()
                    .is_some_and(|&raw| !live_addr_slots.contains(&SlotId::new(raw)))
            {
                dead_lifetimes.push(iid);
            }
        }
    }
    for iid in dead_lifetimes {
        caller.unlink_inst(iid);
    }
    let has_slots = (0..caller.blocks.len()).any(|bi| {
        caller.block_insts(BlockId::from_usize(bi)).any(|iid| slot_op(caller.insts[iid.index()].op))
    });
    if !has_slots {
        caller.scrub_unlinked_insts(slot_op);
        caller.slots.clear();
    }
    caller.compact_aux_tables();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::hot_split::verify_cold_fragment_invariants;
    use wz_ir::{
        AtomicOrder, AtomicRmwOp, ExternAction, ExternHandler, ICmpPred, InterpConfig, InterpStatus,
        InterpValue, Interpreter, ModuleBuilder, Pointer, Signature, TargetSpec, decode_module,
        encode_module, verify_module,
    };

    fn builder() -> ModuleBuilder {
        ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap())
    }

    fn optimize(m: &Module) -> Module {
        verify_module(m).unwrap();
        verify_cold_fragment_invariants(m).unwrap();
        let mut opt = m.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, opt.target);
        FramelessFastPathSplitPass
            .run(&mut opt, &cfg, &mut AnalysisCache::new(), None)
            .unwrap();
        verify_module(&opt).unwrap();
        verify_cold_fragment_invariants(&opt).unwrap();
        let decoded = decode_module(&encode_module(&opt)).unwrap();
        verify_module(&decoded).unwrap();
        verify_cold_fragment_invariants(&decoded).unwrap();
        decoded
    }

    fn count(f: &Function, op: Opcode) -> usize {
        (0..f.blocks.len())
            .flat_map(|i| f.block_insts(BlockId::from_usize(i)))
            .filter(|iid| f.insts[iid.index()].op == op)
            .count()
    }

    fn assert_frameless(f: &Function, tails: usize) {
        for op in [Opcode::Call, Opcode::IndirectCall, Opcode::Invoke, Opcode::AddrOfSlot,
                   Opcode::LifetimeStart, Opcode::LifetimeEnd, Opcode::LandingPad, Opcode::Resume] {
            assert_eq!(count(f, op), 0, "{op}");
        }
        assert_eq!(count(f, Opcode::TailCall), tails);
        assert!(f.slots.is_empty());
        assert!(f.meta.personality.is_none());
        assert!(f.aux_eh.is_empty());
        assert_eq!(f.aux_calls.len(), tails);
    }

    fn scan_with_slow_exits(rounds: usize, shared: bool, restart: bool) -> (Module, FuncId) {
        let mut mb = builder();
        let bump = mb.declare_extern(
            "bump", Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );
        let mut sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust,
        );
        sig.param_attrs = vec![
            wz_ir::ParamAttrs::SRET, wz_ir::ParamAttrs::PLAIN, wz_ir::ParamAttrs::PLAIN,
        ];
        let id = mb.declare_function_sig("scan", sig);
        let mut fb = mb.build_function(id);
        let [entry, head, read, check, step, fast, eof, escape, body, done] =
            std::array::from_fn(|_| fb.create_block());
        let (out, bytes, len) = (fb.param(0), fb.param(1), fb.param(2));
        fb.switch_to_block(entry);
        // The short variant uses the initialized output as scratch and stays peel-eligible.
        let saved = if rounds > 16 {
            let slot = fb.create_slot(8, 8);
            fb.addr_of_slot(slot)
        } else {
            out
        };
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        fb.jump(head);
        fb.switch_to_block(head);
        let (phi, pos) = fb.phi(TypeId::I64, &[]);
        let end = fb.icmp(ICmpPred::Eq, pos, len);
        fb.branch(end, eof, read);
        fb.switch_to_block(read);
        let ptr = fb.ptr_offset(bytes, pos);
        let byte = fb.load(ptr, TypeId::I8, 1);
        let quote = fb.const_int(TypeId::I8, b'"' as u128);
        let hit = fb.icmp(ICmpPred::Eq, byte, quote);
        fb.branch(hit, fast, check);
        fb.switch_to_block(check);
        let slash = fb.const_int(TypeId::I8, b'\\' as u128);
        let special = fb.icmp(ICmpPred::Eq, byte, slash);
        fb.branch(special, escape, step);
        fb.switch_to_block(step);
        let next = fb.add(pos, one);
        fb.jump(head);
        fb.add_phi_incoming(phi, entry, zero);
        fb.add_phi_incoming(phi, step, next);
        fb.switch_to_block(fast);
        fb.store(out, pos, 8);
        fb.jump(done);
        fb.switch_to_block(eof);
        let err = fb.call(bump, &[pos], TypeId::I64, None, None).unwrap();
        fb.store(if shared { saved } else { out }, err, 8);
        fb.jump(if shared { body } else { done });
        fb.switch_to_block(escape);
        let start = fb.call(bump, &[pos], TypeId::I64, None, None).unwrap();
        fb.store(saved, start, 8);
        fb.jump(body);
        fb.switch_to_block(body);
        let mut v = fb.load(saved, TypeId::I64, 8);
        // Each block adds seven, including one call.
        for _ in 0..rounds {
            let bb = fb.create_block();
            fb.jump(bb);
            fb.switch_to_block(bb);
            for _ in 0..6 {
                v = fb.add(v, one);
            }
            v = fb.call(bump, &[v], TypeId::I64, None, None).unwrap();
        }
        if restart {
            let back = fb.create_block();
            fb.jump(back);
            fb.switch_to_block(back);
            fb.jump(head);
            fb.add_phi_incoming(phi, back, pos);
        } else {
            fb.store(out, v, 8);
            fb.jump(done);
        }
        fb.switch_to_block(done);
        fb.ret(&[]);
        fb.finish();
        (mb.finish(), id)
    }

    #[test]
    fn large_scan_exits_keep_loop_and_move_each_call_once() {
        let run = |module: &Module, id: FuncId, input: &[u8]| {
            let mut i = Interpreter::new(module, InterpConfig::default());
            i.register_extern("bump", |_, a| {
                Ok(ExternAction::Return(vec![InterpValue::i64(a[0].as_i64().unwrap() + 1)]))
            });
            let out = i.memory_mut().alloc_external(&[0xff; 8], 8, true);
            let bytes = i.memory_mut().alloc_external(input, 1, true);
            let args = [
                InterpValue::Ptr(out), InterpValue::Ptr(bytes), InterpValue::i64(input.len() as i64),
            ];
            assert_eq!(i.run(id, &args).unwrap().status, InterpStatus::Returned(vec![]));
            let result = i.memory().read_alloc_bytes(out.alloc.unwrap()).unwrap();
            i64::from_le_bytes(result.try_into().unwrap())
        };
        // 18 slow blocks alone, then a slot-backed exit over both 48 blocks and 320 insts.
        for rounds in [16, 48] {
            let (m, id) = scan_with_slow_exits(rounds, false, false);
            let opt = optimize(&m);
            let caller = opt.defined_func(id).unwrap();
            assert_frameless(caller, 2);
            assert_eq!(count(caller, Opcode::Load), 1);
            assert_eq!(count(caller, Opcode::Phi), 1);
            assert_eq!(opt.functions.len(), m.functions.len() + 2);
            let calls = opt.functions.iter().map(|f| count(f, Opcode::Call)).sum::<usize>();
            assert_eq!(calls, rounds + 2);
            let escaped = 3 + 7 * rounds as i64;
            for (s, want) in [("\"", 0), ("abc\"", 3), ("abc", 4), ("ab\\", escaped)] {
                assert_eq!(run(&m, id, s.as_bytes()), want);
                assert_eq!(run(&opt, id, s.as_bytes()), want);
            }
        }
        for (shared, restart) in [(true, false), (false, true)] {
            let (m, _) = scan_with_slow_exits(48, shared, restart);
            assert_eq!(optimize(&m), m);
        }
    }

    fn validated_scan(blocks: usize, shared_error: bool) -> (Module, FuncId) {
        let mut mb = builder();
        let bump = mb.declare_extern(
            "bump", Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );
        let utf8 = mb.declare_extern(
            "validate",
            Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );
        let mut sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::PTR], vec![], CallingConv::Rust,
        );
        sig.param_attrs = vec![wz_ir::ParamAttrs::PLAIN; 4];
        sig.param_attrs[0] = wz_ir::ParamAttrs::SRET;
        let id = mb.declare_function_sig("validated_scan", sig);
        let mut fb = mb.build_function(id);
        let [entry, head, read, check, ctrl, step, quote, ascii, test, slow, bad, done, eof, escape] =
            std::array::from_fn(|_| fb.create_block());
        let (out, bytes, len, index) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
        for bb in [slow, eof, escape] {
            fb.set_block_cold(bb, true);
        }
        let slot = fb.create_slot(8, 8);
        fb.switch_to_block(entry);
        let saved = fb.addr_of_slot(slot);
        let zero = fb.const_int(TypeId::I64, 0);
        let one = fb.const_int(TypeId::I64, 1);
        fb.jump(head);
        fb.switch_to_block(head);
        let (phi, pos) = fb.phi(TypeId::I64, &[]);
        let end = fb.icmp(ICmpPred::Eq, pos, len);
        fb.branch(end, eof, read);
        fb.switch_to_block(read);
        let ptr = fb.ptr_offset(bytes, pos);
        let byte = fb.load(ptr, TypeId::I8, 1);
        let delim = fb.const_int(TypeId::I8, b'"' as u128);
        let hit = fb.icmp(ICmpPred::Eq, byte, delim);
        fb.branch(hit, quote, check);
        fb.switch_to_block(check);
        let slash = fb.const_int(TypeId::I8, b'\\' as u128);
        let special = fb.icmp(ICmpPred::Eq, byte, slash);
        fb.branch(special, escape, ctrl);
        fb.switch_to_block(ctrl);
        let space = fb.const_int(TypeId::I8, 32);
        let control = fb.icmp(ICmpPred::Ult, byte, space);
        fb.branch(control, escape, step);
        fb.switch_to_block(step);
        let next = fb.add(pos, one);
        fb.jump(head);
        fb.add_phi_incoming(phi, entry, zero);
        fb.add_phi_incoming(phi, step, next);

        fb.switch_to_block(quote);
        let after = fb.add(pos, one);
        fb.store(index, after, 8);
        fb.jump(ascii);
        fb.switch_to_block(ascii);
        let (cursor, j) = fb.phi(TypeId::I64, &[]);
        let complete = fb.icmp(ICmpPred::Eq, j, pos);
        fb.branch(complete, done, test);
        fb.switch_to_block(test);
        let addr = fb.ptr_offset(bytes, j);
        let b = fb.load(addr, TypeId::I8, 1);
        let high = fb.const_int(TypeId::I8, 128);
        let plain = fb.icmp(ICmpPred::Ult, b, high);
        let inc = fb.add(j, one);
        fb.branch(plain, ascii, slow);
        fb.add_phi_incoming(cursor, quote, zero);
        fb.add_phi_incoming(cursor, test, inc);
        fb.switch_to_block(slow);
        let result = fb.call(utf8, &[bytes, pos], TypeId::I64, None, None).unwrap();
        fb.store(saved, result, 8);
        let n = fb.load(saved, TypeId::I64, 8);
        let ok = fb.icmp(ICmpPred::Eq, n, pos);
        fb.branch(ok, done, bad);
        fb.switch_to_block(done);
        let (_, size) = fb.phi(TypeId::I64, &[(ascii, pos), (slow, n)]);
        fb.store(out, size, 8);
        fb.ret(&[]);
        fb.switch_to_block(bad);
        let invalid = fb.const_int(TypeId::I64, 99);
        fb.store(out, invalid, 8);
        fb.ret(&[]);
        fb.switch_to_block(eof);
        let err = fb.call(bump, &[pos], TypeId::I64, None, None).unwrap();
        if shared_error {
            fb.jump(bad);
        } else {
            fb.store(out, err, 8);
            fb.ret(&[]);
        }
        fb.switch_to_block(escape);
        let mut v = pos;
        for i in 0..blocks {
            let bb = fb.create_block();
            fb.jump(bb);
            fb.switch_to_block(bb);
            for _ in 0..8 {
                v = fb.add(v, one);
            }
            if i % 5 == 0 {
                v = fb.call(bump, &[v], TypeId::I64, None, None).unwrap();
            }
        }
        fb.store(out, v, 8);
        fb.ret(&[]);
        fb.finish();
        (mb.finish(), id)
    }

    #[test]
    fn two_scans_with_shared_sret_and_large_escape_are_bit_exact() {
        let (m, id) = validated_scan(100, false);
        assert!(m.defined_func(id).unwrap().insts.len() > 800);
        let opt = optimize(&m);
        let caller = opt.defined_func(id).unwrap();
        assert_frameless(caller, 3);
        let cfg = CfgInfo::compute(caller);
        let dom = DomTree::compute(caller, &cfg);
        assert_eq!(LoopForest::compute(caller, &cfg, &dom).loops.len(), 2);
        assert_eq!(count(caller, Opcode::Load), 2);
        for op in [Opcode::Call, Opcode::Load, Opcode::Add] {
            let total = |m: &Module| m.functions.iter().map(|f| count(f, op)).sum::<usize>();
            assert_eq!(total(&m), total(&opt));
        }

        let run = |module: &Module, input: &[u8]| {
            let mut i = Interpreter::new(module, InterpConfig::default());
            i.register_extern("bump", |_, a| {
                Ok(ExternAction::Return(vec![InterpValue::i64(a[0].as_i64().unwrap() + 1)]))
            });
            i.register_extern("validate", |mem, a| {
                let InterpValue::Ptr(p) = a[0] else { panic!("expected bytes") };
                let bytes = mem.read_alloc_bytes(p.alloc.unwrap()).unwrap();
                let n = a[1].as_i64().unwrap();
                let valid = std::str::from_utf8(&bytes[..n as usize]).is_ok();
                Ok(ExternAction::Return(vec![InterpValue::i64(if valid { n } else { -1 })]))
            });
            let out = i.memory_mut().alloc_external(&[0xff; 8], 8, true);
            let bytes = i.memory_mut().alloc_external(input, 1, true);
            let index = i.memory_mut().alloc_external(&[0; 8], 8, true);
            let args = [
                InterpValue::Ptr(out), InterpValue::Ptr(bytes), InterpValue::i64(input.len() as i64),
                InterpValue::Ptr(index),
            ];
            assert_eq!(i.run(id, &args).unwrap().status, InterpStatus::Returned(vec![]));
            let read = |p: Pointer| {
                let data = i.memory().read_alloc_bytes(p.alloc.unwrap()).unwrap();
                i64::from_le_bytes(data.try_into().unwrap())
            };
            (read(out), read(index))
        };
        for (input, want) in [
            (&b"\""[..], (0, 1)), (b"abc\"", (3, 4)), (b"a\xc3\xa9\"", (3, 4)),
            (b"a\xff\"", (99, 3)), (b"abc", (4, 0)), (b"ab\\", (822, 0)),
            (b"a\n", (821, 0)),
        ] {
            assert_eq!(run(&m, input), want);
            assert_eq!(run(&opt, input), want);
        }
        // A store shared by two slow paths is not a hot return. Also test the hard cap.
        for (blocks, shared) in [(100, true), (150, false)] {
            let (m, _) = validated_scan(blocks, shared);
            assert_eq!(optimize(&m), m);
        }
    }

    fn park(fragment: bool, seh: bool) -> (Module, FuncId, FuncId) {
        let mut mb = builder();
        let pers = mb.declare_extern(
            "personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let wait = if fragment {
            let id = mb.declare_function_sig("park_timeout.__wz_cold_0", sig);
            let mut fb = mb.build_function(id);
            let meta = &mut fb.func_mut().meta;
            meta.no_inline = true;
            meta.cold = true;
            meta.linkage = wz_ir::Linkage::Internal;
            meta.address_significant = false;
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let arg = fb.param(0);
            fb.ret(&[arg]);
            fb.finish();
            id
        } else {
            mb.declare_extern("wait", sig)
        };
        let id = mb.declare_function(
            "park_timeout", vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust,
        );
        let mut fb = mb.build_function(id);
        fb.func_mut().meta.personality = Some(pers);
        let entry = fb.create_block();
        let fast = fb.create_block();
        let slow = fb.create_block();
        let normal = fb.create_block();
        let cleanup = fb.create_block();
        let _unused = fb.create_slot(1, 1);
        let slot = fb.create_slot(8, 8);
        fb.switch_to_block(entry);
        let ptr = fb.param(0);
        let state = fb.atomic_load(ptr, TypeId::I64, 8, AtomicOrder::Acquire);
        let zero = fb.const_int(TypeId::I64, 0);
        let ready = fb.icmp(ICmpPred::Eq, state, zero);
        fb.branch(ready, fast, slow);
        fb.switch_to_block(fast);
        fb.ret(&[zero]);
        fb.switch_to_block(slow);
        fb.lifetime_start(slot);
        let addr = fb.addr_of_slot(slot);
        fb.store(addr, state, 8);
        let (_, result) = fb.invoke(wait, &[state], TypeId::I64, normal, cleanup, None, None);
        fb.switch_to_block(normal);
        let saved = fb.load(addr, TypeId::I64, 8);
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, saved, result.unwrap());
        fb.lifetime_end(slot);
        fb.ret(&[sum]);
        fb.switch_to_block(cleanup);
        if seh {
            let (_, token) = fb.cleanup_pad(None, &[]);
            fb.lifetime_end(slot);
            fb.cleanup_ret(token, None);
        } else {
            let ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
            let (_, exn) = fb.landingpad(ty, pers, true, vec![]);
            fb.lifetime_end(slot);
            fb.resume(exn);
        }
        fb.finish();
        (mb.finish(), id, wait)
    }

    fn run_park(m: &Module, id: FuncId, state: i64) -> InterpStatus {
        let mut interp = Interpreter::new(m, InterpConfig::default());
        let handler: ExternHandler = |_, args| {
            if args[0].as_i64() == Some(2) {
                Ok(ExternAction::Unwind { exn_ptr: Pointer::NULL, selector: 17 })
            } else {
                Ok(ExternAction::Return(vec![InterpValue::i64(40)]))
            }
        };
        interp.register_extern("wait", handler);
        let ptr = interp.memory_mut().alloc_external(&state.to_le_bytes(), 8, true);
        interp.run(id, &[InterpValue::Ptr(ptr)]).unwrap().status
    }

    #[test]
    fn park_timeout_atomic_fast_path_slots_invoke_resume() {
        let (m, id, _) = park(false, false);
        let opt = optimize(&m);
        let caller = opt.defined_func(id).unwrap();
        assert_frameless(caller, 1);
        assert_eq!(count(caller, Opcode::AtomicLoad), 1);
        let helper = opt.defined_func(opt.find_func_by_name("park_timeout.__wz_cold_0").unwrap()).unwrap();
        assert_eq!(helper.meta.personality, m.defined_func(id).unwrap().meta.personality);
        assert_eq!(helper.slots.len(), 1);
        assert_eq!(helper.slots[0].size, 8);
        for op in [Opcode::AddrOfSlot, Opcode::LifetimeStart, Opcode::Invoke,
                   Opcode::LandingPad, Opcode::Resume] {
            assert_eq!(count(helper, op), 1);
        }
        assert_eq!(count(helper, Opcode::LifetimeEnd), 2);
        for (state, expected) in [
            (0, InterpStatus::Returned(vec![InterpValue::i64(0)])),
            (1, InterpStatus::Returned(vec![InterpValue::i64(41)])),
            (2, InterpStatus::Unwound { exn_ptr: Pointer::NULL, selector: 17 }),
        ] {
            assert_eq!(run_park(&m, id, state), expected);
            assert_eq!(run_park(&opt, id, state), expected);
        }
    }

    #[test]
    fn three_block_atomic_indirect_call() {
        let mut mb = builder();
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let wait = mb.declare_extern("wait", sig.clone());
        let id = mb.declare_function(
            "three", vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust,
        );
        let mut fb = mb.build_function(id);
        let entry = fb.create_block();
        let fast = fb.create_block();
        let slow = fb.create_block();
        fb.switch_to_block(entry);
        let ptr = fb.param(0);
        let state = fb.atomic_load(ptr, TypeId::I64, 8, AtomicOrder::Acquire);
        let zero = fb.const_int(TypeId::I64, 0);
        let ready = fb.icmp(ICmpPred::Eq, state, zero);
        let callee = fb.addr_of_func(wait);
        fb.branch(ready, fast, slow);
        fb.switch_to_block(fast);
        fb.ret(&[zero]);
        fb.switch_to_block(slow);
        let result = fb.indirect_call(callee, sig, &[state], None, None).unwrap();
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, state, result);
        fb.ret(&[sum]);
        fb.finish();
        let opt = optimize(&mb.finish());
        assert_frameless(opt.defined_func(id).unwrap(), 1);
        assert_eq!(run_park(&opt, id, 1), InterpStatus::Returned(vec![InterpValue::i64(41)]));
    }

    #[test]
    fn invoke_existing_cold_fragment_promoted() {
        let (m, id, wait) = park(true, false);
        let opt = optimize(&m);
        assert_frameless(opt.defined_func(id).unwrap(), 1);
        assert_eq!(opt.defined_func(wait).unwrap().name, "park_timeout.__wz_shared_cold_0");
        assert_eq!(run_park(&opt, id, 1), InterpStatus::Returned(vec![InterpValue::i64(2)]));
    }

    fn small(hot_slot: bool) -> (Module, FuncId) {
        let mut mb = builder();
        let fallback = mb.declare_extern(
            "fallback", Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );
        let id = mb.declare_function(
            "small", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust,
        );
        let mut fb = mb.build_function(id);
        let entry = fb.create_block();
        let fast = fb.create_block();
        let slow = fb.create_block();
        let done = fb.create_block();
        fb.switch_to_block(entry);
        let x = fb.param(0);
        if hot_slot {
            let slot = fb.create_slot(8, 8);
            let p = fb.addr_of_slot(slot);
            fb.store(p, x, 8);
        }
        let zero = fb.const_int(TypeId::I64, 0);
        let ok = fb.icmp(ICmpPred::Eq, x, zero);
        fb.branch(ok, fast, slow);
        fb.switch_to_block(fast);
        fb.ret(&[x]);
        fb.switch_to_block(slow);
        let y = fb.call(fallback, &[x], TypeId::I64, None, None).unwrap();
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, x, y);
        fb.jump(done);
        fb.switch_to_block(done);
        fb.ret(&[sum]);
        fb.finish();
        (mb.finish(), id)
    }

    #[test]
    fn non_loop_small_fast_return() {
        let (m, id) = small(false);
        let opt = optimize(&m);
        assert_frameless(opt.defined_func(id).unwrap(), 1);
        assert_eq!(opt.functions.len(), m.functions.len() + 1);
    }

    #[test]
    fn hot_slot_rejected_and_seh_cleanup_splits() {
        let (hot, _) = small(true);
        assert_eq!(optimize(&hot), hot);
        let (seh, seh_id, _) = park(false, true);
        let opt = optimize(&seh);
        assert_frameless(opt.defined_func(seh_id).unwrap(), 1);
        for state in [0, 1, 2] {
            assert_eq!(run_park(&seh, seh_id, state), run_park(&opt, seh_id, state));
        }
    }

    fn shared(unsafe_tail: bool) -> (Module, FuncId) {
        let mut mb = builder();
        let consume = mb.declare_extern(
            "consume", Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust),
        );
        let id = mb.declare_function(
            "shared", vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust,
        );
        let mut fb = mb.build_function(id);
        let entry = fb.create_block();
        let check = fb.create_block();
        let fast = fb.create_block();
        let left = fb.create_block();
        let right = fb.create_block();
        let slot = fb.create_slot(8, 8);
        fb.switch_to_block(entry);
        let x = fb.param(0);
        let zero = fb.const_int(TypeId::I64, 0);
        let neg = fb.icmp(ICmpPred::Slt, x, zero);
        fb.branch(neg, left, check);
        fb.switch_to_block(check);
        let pos = fb.icmp(ICmpPred::Sgt, x, zero);
        fb.branch(pos, right, fast);
        fb.switch_to_block(fast);
        fb.ret(&[zero]);
        for (bb, n) in [(left, 1), (right, 2)] {
            fb.switch_to_block(bb);
            let p = fb.addr_of_slot(slot);
            let c = fb.const_int(TypeId::I64, n);
            fb.store(p, c, 8);
            if unsafe_tail && bb == right {
                let alias = fb.ptr_offset(p, zero);
                fb.tail_call(consume, &[alias], None);
                continue;
            }
            let val = fb.load(p, TypeId::I64, 8);
            fb.ret(&[val]);
        }
        fb.finish();
        (mb.finish(), id)
    }

    #[test]
    fn slot_address_in_second_tail_rejects_all_cuts() {
        let (m, _) = shared(true);
        assert_eq!(optimize(&m), m);
    }

    #[test]
    fn shared_slot_distinct_cut_targets() {
        let (m, id) = shared(false);
        let opt = optimize(&m);
        assert_frameless(opt.defined_func(id).unwrap(), 2);
        assert_eq!(opt.functions.len(), 3);
        for helper in opt.functions.iter().filter(|f| f.id != id) {
            assert_eq!(helper.slots.len(), 1);
            assert_eq!(count(helper, Opcode::AddrOfSlot), 1);
        }
        for (x, result) in [(-1, 1), (0, 0), (1, 2)] {
            let mut interp = Interpreter::new(&opt, InterpConfig::default());
            let status = interp.run(id, &[InterpValue::i64(x)]).unwrap().status;
            assert_eq!(status, InterpStatus::Returned(vec![InterpValue::i64(result)]));
        }
    }

    #[test]
    fn atomic_fast_path_with_derived_param_ptr_splits_frameless() {
        let mut mb = builder();
        let wait = mb.declare_extern(
            "slow_wait",
            Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust),
        );
        let id = mb.declare_function(
            "park_derived_ptr",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(id);
        let [entry, check_to, fast, slow] = std::array::from_fn(|_| fb.create_block());
        fb.switch_to_block(entry);
        let base = fb.param(0);
        let timeout = fb.param(1);
        let off = fb.const_int(TypeId::I64, 32);
        let state_ptr = fb.ptr_offset(base, off);
        let c0 = fb.const_int(TypeId::I64, 0);
        let c2 = fb.const_int(TypeId::I64, 2);
        let cas = fb.atomic_cmpxchg(
            state_ptr, c2, c0, 8, AtomicOrder::AcqRel, AtomicOrder::Acquire, false,
        );
        let old = fb.extract_result(cas, 0);
        let was_notified = fb.icmp(ICmpPred::Eq, old, c2);
        fb.branch(was_notified, fast, check_to);

        fb.switch_to_block(check_to);
        let zero_to = fb.icmp(ICmpPred::Eq, timeout, c0);
        fb.branch(zero_to, fast, slow);

        fb.switch_to_block(fast);
        fb.ret(&[]);

        fb.switch_to_block(slow);
        let loaded_ptr = fb.load(base, TypeId::PTR, 8);
        let _ = fb.call(wait, &[state_ptr, timeout], TypeId::VOID, None, None);
        let _ = fb.call(wait, &[loaded_ptr, old], TypeId::VOID, None, None);
        fb.ret(&[]);
        fb.finish();

        let opt = optimize(&mb.finish());
        assert_frameless(opt.defined_func(id).unwrap(), 1);
    }

    #[test]
    fn park_timeout_with_bb0_hoisted_cold_slot_and_lifetime_splits_frameless() {
        let mut mb = builder();
        let wait = mb.declare_extern(
            "wait",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );
        let id = mb.declare_function(
            "park_bb0_cold_slot",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(id);
        let [entry, fast, slow] = std::array::from_fn(|_| fb.create_block());
        let slot = fb.create_slot(16, 8);
        fb.switch_to_block(entry);
        let ptr = fb.param(0);
        // Rustc commonly emits LifetimeStart + AddrOfSlot + field PtrOffset in bb0 even
        // when the slot is only read/written on the cold slow path.
        fb.lifetime_start(slot);
        let s_addr = fb.addr_of_slot(slot);
        let c8 = fb.const_int(TypeId::I64, 8);
        let s_field = fb.ptr_offset(s_addr, c8);
        let state = fb.atomic_load(ptr, TypeId::I64, 8, AtomicOrder::Acquire);
        let zero = fb.const_int(TypeId::I64, 0);
        let ready = fb.icmp(ICmpPred::Eq, state, zero);
        fb.branch(ready, fast, slow);

        fb.switch_to_block(fast);
        fb.lifetime_end(slot);
        fb.ret(&[zero]);

        fb.switch_to_block(slow);
        fb.store(s_field, state, 8);
        let res = fb.call(wait, &[state], TypeId::I64, None, None).unwrap();
        let saved = fb.load(s_field, TypeId::I64, 8);
        let sum = fb.binop(Opcode::Add, InstFlags::NONE, saved, res);
        fb.lifetime_end(slot);
        fb.ret(&[sum]);
        fb.finish();

        let m = mb.finish();
        let opt = optimize(&m);
        assert_frameless(opt.defined_func(id).unwrap(), 1);
        for (state, expected) in [
            (0, InterpStatus::Returned(vec![InterpValue::i64(0)])),
            (1, InterpStatus::Returned(vec![InterpValue::i64(41)])),
        ] {
            assert_eq!(run_park(&m, id, state), expected);
            assert_eq!(run_park(&opt, id, state), expected);
        }
    }

    #[test]
    fn non_loop_non_atomic_bb0_slot_does_not_invert_ok_path_to_cold() {
        let mut mb = builder();
        let id = mb.declare_function(
            "parse_like_bb0_slot",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(id);
        let [entry, err_ret, ok_body] = std::array::from_fn(|_| fb.create_block());
        let slot = fb.create_slot(32, 8);
        fb.switch_to_block(entry);
        let len = fb.param(0);
        fb.lifetime_start(slot);
        let p = fb.addr_of_slot(slot);
        let c36 = fb.const_int(TypeId::I64, 36);
        let bad = fb.icmp(ICmpPred::Ne, len, c36);
        fb.branch(bad, err_ret, ok_body);

        fb.switch_to_block(err_ret);
        let neg1 = fb.const_int(TypeId::I64, (-1i64) as u128);
        fb.lifetime_end(slot);
        fb.ret(&[neg1]);

        fb.switch_to_block(ok_body);
        fb.store(p, len, 8);
        let v = fb.load(p, TypeId::I64, 8);
        fb.lifetime_end(slot);
        fb.ret(&[v]);
        fb.finish();

        let m = mb.finish();
        assert_eq!(optimize(&m), m);
    }

    fn build_park_tail(escape_slot: bool) -> (Module, FuncId, FuncId) {
        let mut mb = builder();
        let lock = mb.declare_extern(
            "pt_lock",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let unlock = mb.declare_function("pt_unlock", vec![TypeId::PTR], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(unlock);
            let b = fb.create_block();
            fb.switch_to_block(b);
            let p = fb.param(0);
            let cur = fb.load(p, TypeId::I64, 8);
            let c100 = fb.const_int(TypeId::I64, 100);
            let next = fb.binop(Opcode::Add, InstFlags::NONE, cur, c100);
            fb.store(p, next, 8);
            fb.ret(&[]);
            fb.finish();
        }
        let wait = mb.declare_function(
            "pt_wait",
            vec![TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(wait);
            let b = fb.create_block();
            fb.switch_to_block(b);
            let (mp, tsp) = (fb.param(0), fb.param(1));
            let cur = fb.load(mp, TypeId::I64, 8);
            let ts = fb.load(tsp, TypeId::I64, 8);
            let c10 = fb.const_int(TypeId::I64, 10);
            let d = fb.binop(Opcode::Mul, InstFlags::NONE, ts, c10);
            let next = fb.binop(Opcode::Add, InstFlags::NONE, cur, d);
            fb.store(mp, next, 8);
            fb.ret(&[]);
            fb.finish();
        }
        let park_id = mb.declare_function(
            "park_tail",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(park_id);
            let [bb0, bb_ret, bb_slow, bb_notified, bb_wait] =
                std::array::from_fn(|_| fb.create_block());
            let ts_slot = fb.create_slot(8, 8);
            fb.switch_to_block(bb0);
            let (self_ptr, timeout) = (fb.param(0), fb.param(1));
            let c0 = fb.const_int(TypeId::I64, 0);
            let c2 = fb.const_int(TypeId::I64, 2);
            let c8 = fb.const_int(TypeId::I64, 8);
            let state_ptr = fb.ptr_offset(self_ptr, c8);
            let cas = fb.atomic_cmpxchg(
                state_ptr,
                c2,
                c0,
                8,
                AtomicOrder::AcqRel,
                AtomicOrder::Acquire,
                false,
            );
            let old = fb.extract_result(cas, 0);
            let fast_ok = fb.icmp(ICmpPred::Eq, old, c2);
            fb.branch(fast_ok, bb_ret, bb_slow);
            fb.switch_to_block(bb_ret);
            fb.ret(&[]);
            fb.switch_to_block(bb_slow);
            let m_ptr = fb.load(self_ptr, TypeId::PTR, 8);
            fb.call(lock, &[m_ptr], TypeId::VOID, None, None);
            let ts_ptr = fb.addr_of_slot(ts_slot);
            let cur = fb.atomic_load(state_ptr, TypeId::I64, 8, AtomicOrder::Acquire);
            let c1 = fb.const_int(TypeId::I64, 1);
            let is_notified = fb.icmp(ICmpPred::Eq, cur, c1);
            fb.branch(is_notified, bb_notified, bb_wait);
            fb.switch_to_block(bb_notified);
            if escape_slot {
                fb.store(self_ptr, ts_ptr, 8);
                let esc = fb.load(self_ptr, TypeId::PTR, 8);
                fb.tail_call(unlock, &[esc], None);
            } else {
                fb.tail_call(unlock, &[m_ptr], None);
            }
            fb.switch_to_block(bb_wait);
            fb.lifetime_start(ts_slot);
            fb.store(ts_ptr, timeout, 8);
            fb.call(wait, &[m_ptr, ts_ptr], TypeId::VOID, None, None);
            fb.lifetime_end(ts_slot);
            fb.call(unlock, &[m_ptr], TypeId::VOID, None, None);
            fb.jump(bb_ret);
            fb.finish();
        }
        let drv = mb.declare_function(
            "drv_park_tail",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(drv);
            let (init_st, timeout) = (fb.param(0), fb.param(1));
            let b = fb.create_block();
            fb.switch_to_block(b);
            let m_slot = fb.create_slot(8, 8);
            let s_slot = fb.create_slot(16, 8);
            let mp = fb.addr_of_slot(m_slot);
            let sp = fb.addr_of_slot(s_slot);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c8 = fb.const_int(TypeId::I64, 8);
            let stp = fb.ptr_offset(sp, c8);
            fb.store(mp, c0, 8);
            fb.store(sp, mp, 8);
            fb.store(stp, init_st, 8);
            fb.call(park_id, &[sp, timeout], TypeId::VOID, None, None);
            let fm = fb.load(mp, TypeId::I64, 8);
            fb.ret(&[fm]);
            fb.finish();
        }
        (mb.finish(), park_id, drv)
    }

    #[test]
    fn park_timeout_tail_call_non_escaping_slot_splits_and_escaping_rejected() {
        let (m, park_id, drv) = build_park_tail(false);
        let opt = optimize(&m);
        assert_frameless(opt.defined_func(park_id).unwrap(), 1);
        let helper =
            opt.defined_func(opt.find_func_by_name("park_tail.__wz_cold_0").unwrap()).unwrap();
        assert_eq!((helper.slots.len(), count(helper, Opcode::TailCall)), (1, 1));
        let run = |mdl: &Module, st: i64, to: i64| {
            let mut i = Interpreter::new(mdl, InterpConfig::default());
            i.register_extern("pt_lock", |_, _| Ok(ExternAction::Return(vec![])));
            i.run(drv, &[InterpValue::i64(st), InterpValue::i64(to)]).unwrap().status
        };
        for (st, to, expected) in [(2, 7, 0), (1, 7, 100), (0, 7, 170)] {
            let want = InterpStatus::Returned(vec![InterpValue::i64(expected)]);
            assert_eq!(run(&m, st, to), want);
            assert_eq!(run(&opt, st, to), want);
        }
        let (esc_m, _, _) = build_park_tail(true);
        assert_eq!(optimize(&esc_m), esc_m);
    }

    #[test]
    fn wake_by_ref_bb0_pure_slot_store_sinks_before_atomic_rmw() {
        let mut mb = builder();
        let notify = mb.declare_extern(
            "wake_notify",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
        );
        let wake_id = mb.declare_function(
            "wake_by_ref",
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(wake_id);
            let [entry, fast, slow] = std::array::from_fn(|_| fb.create_block());
            let slot = fb.create_slot(8, 8);
            fb.switch_to_block(entry);
            let (state_ptr, payload_ptr) = (fb.param(0), fb.param(1));
            fb.lifetime_start(slot);
            let s_ptr = fb.addr_of_slot(slot);
            let payload = fb.load(payload_ptr, TypeId::I64, 8);
            fb.store(s_ptr, payload, 8);
            let one = fb.const_int(TypeId::I64, 1);
            let zero = fb.const_int(TypeId::I64, 0);
            let prev = fb.atomic_rmw(AtomicRmwOp::Xchg, state_ptr, one, 8, AtomicOrder::AcqRel);
            let was_zero = fb.icmp(ICmpPred::Eq, prev, zero);
            fb.branch(was_zero, slow, fast);
            fb.switch_to_block(fast);
            fb.lifetime_end(slot);
            fb.ret(&[prev]);
            fb.switch_to_block(slow);
            let saved = fb.load(s_ptr, TypeId::I64, 8);
            let res = fb.call(notify, &[saved], TypeId::I64, None, None).unwrap();
            fb.lifetime_end(slot);
            fb.ret(&[res]);
            fb.finish();
        }
        let m = mb.finish();
        let opt = optimize(&m);
        let caller = opt.defined_func(wake_id).unwrap();
        assert_frameless(caller, 1);
        assert_eq!((count(caller, Opcode::Store), count(caller, Opcode::AtomicRmw)), (0, 1));
        let helper =
            opt.defined_func(opt.find_func_by_name("wake_by_ref.__wz_cold_0").unwrap()).unwrap();
        assert_eq!(
            (
                helper.slots.len(),
                count(helper, Opcode::Store),
                count(helper, Opcode::LifetimeStart),
                count(helper, Opcode::LifetimeEnd)
            ),
            (1, 1, 1, 1)
        );
        let run = |mdl: &Module, st: i64, pl: i64, alias: bool| {
            let mut i = Interpreter::new(mdl, InterpConfig::default());
            i.register_extern("wake_notify", |_, a| {
                Ok(ExternAction::Return(vec![InterpValue::i64(a[0].as_i64().unwrap() + 100)]))
            });
            let st_p = i.memory_mut().alloc_external(&st.to_le_bytes(), 8, true);
            let pl_p = if alias {
                st_p
            } else {
                i.memory_mut().alloc_external(&pl.to_le_bytes(), 8, true)
            };
            let status =
                i.run(wake_id, &[InterpValue::Ptr(st_p), InterpValue::Ptr(pl_p)]).unwrap().status;
            let bytes = i.memory().read_alloc_bytes(st_p.alloc.unwrap()).unwrap();
            (status, i64::from_le_bytes(bytes.try_into().unwrap()))
        };
        for (st, pl, alias, expected) in [(1, 42, false, 1), (0, 42, false, 142), (0, 42, true, 100)]
        {
            let want = (InterpStatus::Returned(vec![InterpValue::i64(expected)]), 1);
            assert_eq!(run(&m, st, pl, alias), want);
            assert_eq!(run(&opt, st, pl, alias), want);
        }
    }

    #[test]
    fn wake_by_ref_shared_ret_2inst_slow_block_splits_frameless() {
        let mut mb = builder();
        let notify = mb.declare_extern(
            "wake_notify_void",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let wake_id = mb.declare_function(
            "wake_by_ref_shared_ret",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(wake_id);
            let [entry, slow, ret_bb] = std::array::from_fn(|_| fb.create_block());
            let slot = fb.create_slot(8, 8);
            fb.switch_to_block(entry);
            let (state_ptr, handle) = (fb.param(0), fb.param(1));
            fb.lifetime_start(slot);
            let s_ptr = fb.addr_of_slot(slot);
            fb.store(s_ptr, handle, 8);
            let one = fb.const_int(TypeId::I8, 1);
            let zero = fb.const_int(TypeId::I8, 0);
            let prev = fb.atomic_rmw(AtomicRmwOp::Xchg, state_ptr, one, 1, AtomicOrder::Acquire);
            let was_zero = fb.icmp(ICmpPred::Eq, prev, zero);
            fb.branch(was_zero, slow, ret_bb);
            fb.switch_to_block(slow);
            fb.call(notify, &[s_ptr], TypeId::VOID, None, None);
            fb.jump(ret_bb);
            fb.switch_to_block(ret_bb);
            fb.lifetime_end(slot);
            fb.ret(&[]);
            fb.finish();
        }
        let m = mb.finish();
        let opt = optimize(&m);
        let caller = opt.defined_func(wake_id).unwrap();
        assert_frameless(caller, 1);
        assert_eq!((count(caller, Opcode::Store), count(caller, Opcode::AtomicRmw)), (0, 1));
        thread_local! {
            static HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        }
        let run = |mdl: &Module, st: u8| {
            HITS.with(|h| h.set(0));
            let mut i = Interpreter::new(mdl, InterpConfig::default());
            i.register_extern("wake_notify_void", |mem, a| {
                let InterpValue::Ptr(p) = a[0] else { panic!("ptr") };
                let b = mem.read_alloc_bytes(p.alloc.unwrap()).unwrap();
                assert_eq!(u64::from_le_bytes(b[..8].try_into().unwrap()), 0x1234);
                HITS.with(|h| h.set(h.get() + 1));
                Ok(ExternAction::Return(vec![]))
            });
            let st_p = i.memory_mut().alloc_external(&[st], 1, true);
            let st_res = i
                .run(wake_id, &[InterpValue::Ptr(st_p), InterpValue::i64(0x1234)])
                .unwrap()
                .status;
            assert_eq!(st_res, InterpStatus::Returned(vec![]));
            (i.memory().read_alloc_bytes(st_p.alloc.unwrap()).unwrap()[0], HITS.with(|h| h.get()))
        };
        assert_eq!(run(&m, 1), (1, 0));
        assert_eq!(run(&opt, 1), (1, 0));
        assert_eq!(run(&m, 0), (1, 1));
        assert_eq!(run(&opt, 0), (1, 1));
    }
}
