//! Fast `-O0` single-pass register allocator.
//!
//! Designed for compile-time speed at `-O0`: skips iterative bitset liveness (when
//! verification is not requested), live-interval construction, loop-weighted spill
//! costs, coalescing, soft-affinity sorting, live-range splitting, and spill-slot
//! interval packing.
//!
//! Strategy (home-slot-at-block-boundaries local allocator):
//! 1. One linear pre-scan classifies each vreg as either block-local (with its exact
//!    `local_last_use` inside its defining block) or cross-block (defined by a phi,
//!    used as a phi input, or used outside its defining block).
//! 2. Every cross-block vreg receives a dedicated, non-overlapping home `SpillSlot`
//!    and is stored to it immediately after its definition (or written on incoming
//!    CFG edges for phis). All live-in values at every block boundary reside in their
//!    home slots, so non-phi edge moves are eliminated and block-to-block register
//!    state starts completely empty.
//! 3. Within each block, values are kept in a fast physical-register cache (strongly
//!    preferring caller-saved registers to avoid callee-saved prologue/epilogue saves).
//!    Block-local values are spilled lazily on register pressure or `CallClobberSet`
//!    and their spill slots are recycled immediately once their `local_last_use` passes.
//! 4. Edits are emitted strictly in ascending `(InstPoint, EditPhase, seq)` order,
//!    avoiding a post-pass sort. Any malformed input or unresolvable exotic constraint
//!    fails soft (`false`) so the caller falls back to the full allocator.

use crate::env::{EnvInfo, MachineEnv};
use crate::func::MachineFunc;
use crate::liveness;
use crate::output::{AllocOutput, Edit, EditPhase, PlacedEdit, SpillSlotDesc};
use crate::parallel_move::{self, MLoc, MSrc, MoveCtx, PMove};
use crate::resolve;
use crate::types::{Block, Constraint, InstPoint, Loc, Operand, PReg, PRegSet, RegClass, SpillSlot, VReg};

const NONE: u32 = u32::MAX;
const NONE8: u8 = u8::MAX;

/// Reusable scratch buffers for the fast `-O0` single-pass register allocator.
///
/// Passing the same [`O0Scratch`] across functions in a module eliminates ~20 per-function
/// heap allocations (`Vec` alloc/free churn) while guaranteeing zero state leakage between
/// functions.
#[derive(Clone, Debug, Default)]
pub struct O0Scratch {
    def_block: Vec<u32>,
    is_phi_def: Vec<bool>,
    cross_block: Vec<bool>,
    local_last_use: Vec<u32>,
    start_block: Vec<u32>,
    end_block: Vec<u32>,
    is_remat: Vec<bool>,
    loop_span: Vec<u32>,
    home_slot: Vec<u32>,
    start_head: Vec<u32>,
    start_next: Vec<u32>,
    end_head: Vec<u32>,
    end_next: Vec<u32>,
    free_home: [Vec<u32>; RegClass::COUNT],
    slots: Vec<SpillSlotDesc>,
    free_local: [Vec<u32>; RegClass::COUNT],
    vreg_reg: Vec<u8>,
    occupied_regs: Vec<PReg>,
    pmoves: Vec<PMove>,
    tmp_edits: Vec<Edit>,
    tied_to_use: Vec<Option<usize>>,
    use_gen: Vec<u32>,
}

impl O0Scratch {
    /// Creates an empty reusable scratch buffer set.
    pub fn new() -> Self {
        Self::default()
    }
}

struct SlotAlloc<'e, 's> {
    env: &'e MachineEnv,
    slots: &'s mut Vec<SpillSlotDesc>,
    frame_cursor: u32,
    max_align: u32,
    free_local: &'s mut [Vec<u32>; RegClass::COUNT],
    emergency: [[u32; 2]; RegClass::COUNT],
}

impl<'e, 's> SlotAlloc<'e, 's> {
    fn new(
        env: &'e MachineEnv,
        slots: &'s mut Vec<SpillSlotDesc>,
        free_local: &'s mut [Vec<u32>; RegClass::COUNT],
    ) -> Self {
        slots.clear();
        for fl in free_local.iter_mut() {
            fl.clear();
        }
        Self {
            env,
            slots,
            frame_cursor: 0,
            max_align: 1,
            free_local,
            emergency: [[NONE; 2]; RegClass::COUNT],
        }
    }

    fn alloc_fresh(&mut self, class: RegClass) -> Option<u32> {
        let c = class.index();
        let size = self.env.spill_size[c];
        let align = self.env.spill_align[c];
        let off = self.frame_cursor.checked_next_multiple_of(align)?;
        let end = off.checked_add(size)?;
        if off > i32::MAX as u32 {
            return None;
        }
        let id = self.slots.len() as u32;
        self.slots.push(SpillSlotDesc {
            offset: off as i32,
            size,
            align,
            class,
        });
        self.frame_cursor = end;
        self.max_align = self.max_align.max(align);
        Some(id)
    }

    fn alloc_local(&mut self, class: RegClass) -> Option<u32> {
        if let Some(id) = self.free_local[class.index()].pop() {
            return Some(id);
        }
        self.alloc_fresh(class)
    }

    fn recycle_local(&mut self, class: RegClass, slot: u32) {
        self.free_local[class.index()].push(slot);
    }

    fn emergency_slot(&mut self, class: RegClass, idx: usize) -> Option<SpillSlot> {
        let e = self.emergency[class.index()][idx];
        if e != NONE {
            return Some(SpillSlot(e));
        }
        let id = self.alloc_fresh(class)?;
        self.emergency[class.index()][idx] = id;
        Some(SpillSlot(id))
    }

    fn finish(self, out: &mut AllocOutput) -> bool {
        let Some(frame_size) = self.frame_cursor.checked_next_multiple_of(self.env.stack_align.max(1)) else {
            return false;
        };
        std::mem::swap(&mut out.spill_slots.slots, self.slots);
        out.spill_slots.frame_size = frame_size;
        out.spill_slots.max_align = self.max_align;
        true
    }
}

struct RegFile<'a, 's> {
    alias_masks: &'a [PRegSet],
    has_aliases: bool,
    reg_vreg: [u32; PReg::NUM],
    vreg_reg: &'s mut Vec<u8>,
    occupied_mask: PRegSet,
    occupied_regs: &'s mut Vec<PReg>,
}

impl<'a, 's> RegFile<'a, 's> {
    fn new(
        alias_masks: &'a [PRegSet],
        has_aliases: bool,
        nv: usize,
        vreg_reg: &'s mut Vec<u8>,
        occupied_regs: &'s mut Vec<PReg>,
    ) -> Self {
        vreg_reg.clear();
        vreg_reg.resize(nv, NONE8);
        occupied_regs.clear();
        if occupied_regs.capacity() < 32 {
            occupied_regs.reserve(32);
        }
        Self {
            alias_masks,
            has_aliases,
            reg_vreg: [NONE; PReg::NUM],
            vreg_reg,
            occupied_mask: PRegSet::empty(),
            occupied_regs,
        }
    }

    #[inline(always)]
    fn alias(&self, p: PReg) -> PRegSet {
        self.alias_masks[p.index()]
    }

    #[inline(always)]
    fn is_free(&self, p: PReg) -> bool {
        if !self.has_aliases {
            !self.occupied_mask.contains(p)
        } else {
            !self.alias_masks[p.index()].intersects(&self.occupied_mask)
        }
    }

    #[inline]
    fn place(&mut self, v: VReg, p: PReg) {
        debug_assert!(self.is_free(p));
        debug_assert_eq!(self.vreg_reg[v.index()], NONE8);
        self.reg_vreg[p.index()] = v.0;
        self.vreg_reg[v.index()] = p.0;
        self.occupied_mask.insert(p);
        self.occupied_regs.push(p);
    }

    #[inline(always)]
    fn release_reg(&mut self, p: PReg) {
        let v = self.reg_vreg[p.index()];
        if v != NONE {
            self.reg_vreg[p.index()] = NONE;
            self.vreg_reg[v as usize] = NONE8;
            self.occupied_mask.remove(p);
        }
    }

    #[inline]
    fn release_vreg(&mut self, v: VReg) {
        let r = self.vreg_reg[v.index()];
        if r != NONE8 {
            self.reg_vreg[r as usize] = NONE;
            self.vreg_reg[v.index()] = NONE8;
            self.occupied_mask.remove(PReg(r));
        }
    }

    fn clear_block(&mut self) {
        for p in self.occupied_regs.drain(..) {
            let v = self.reg_vreg[p.index()];
            if v != NONE {
                self.reg_vreg[p.index()] = NONE;
                self.vreg_reg[v as usize] = NONE8;
            }
        }
        self.occupied_mask = PRegSet::empty();
    }
}

struct O0MoveCtx<'a, 'e, 's> {
    env: &'e MachineEnv,
    alias_masks: &'a [PRegSet],
    slots: &'a mut SlotAlloc<'e, 's>,
    protected: PRegSet,
    overflowed: bool,
}

impl MoveCtx for O0MoveCtx<'_, '_, '_> {
    fn free_reg(&mut self, class: RegClass, exclude: &PRegSet) -> Option<PReg> {
        let c = self.env.class(class);
        let forbid = exclude.union(self.protected);
        for &r in &c.scratch {
            if !self.alias_masks[r.index()].intersects(&forbid) {
                return Some(r);
            }
        }
        for &r in &c.preferred_caller_saved {
            if !self.alias_masks[r.index()].intersects(&forbid) {
                return Some(r);
            }
        }
        c.non_preferred_callee_saved
            .iter()
            .find(|&&r| !self.alias_masks[r.index()].intersects(&forbid))
            .copied()
    }

    fn emergency_slot(&mut self, class: RegClass, idx: usize) -> SpillSlot {
        match self.slots.emergency_slot(class, idx) {
            Some(s) => s,
            None => {
                self.overflowed = true;
                SpillSlot(0)
            }
        }
    }

    fn victim_reg(&self, class: RegClass) -> PReg {
        let c = self.env.class(class);
        c.preferred_caller_saved
            .first()
            .or(c.non_preferred_callee_saved.first())
            .copied()
            .unwrap_or(PReg(0))
    }

    fn alias_mask(&self, p: PReg) -> PRegSet {
        self.alias_masks[p.index()]
    }
}

fn push_edits(out: &mut AllocOutput, edits: &[Edit], point: InstPoint, phase: EditPhase) {
    for (seq, &edit) in edits.iter().enumerate() {
        out.edits.push(PlacedEdit {
            point,
            order: PlacedEdit::order_key(phase, seq as u32),
            edit,
        });
    }
}

/// Attempts fast `-O0` allocation. Returns `false` (leaving `out` cleared) if the
/// function cannot be handled and must fall back to the full allocator.
pub(crate) fn try_allocate<F: MachineFunc>(
    f: &F,
    env: &MachineEnv,
    populate_entry_locs: bool,
    out: &mut AllocOutput,
) -> bool {
    let mut scratch = O0Scratch::default();
    try_allocate_with_scratch(f, env, None, populate_entry_locs, &mut scratch, out)
}

/// Attempts fast `-O0` allocation using reusable [`O0Scratch`] buffers and optional
/// precomputed [`EnvInfo`] tables. Returns `false` (leaving `out` cleared) if the
/// function cannot be handled and must fall back to the full allocator.
pub(crate) fn try_allocate_with_scratch<F: MachineFunc>(
    f: &F,
    env: &MachineEnv,
    info: Option<&EnvInfo>,
    populate_entry_locs: bool,
    scratch: &mut O0Scratch,
    out: &mut AllocOutput,
) -> bool {
    out.clear();
    if run_inner(f, env, info, populate_entry_locs, scratch, out) {
        true
    } else {
        out.clear();
        false
    }
}

/// Runs the fast `-O0` allocator using reusable [`O0Scratch`] buffers.
///
/// Returns `false` (leaving `out` cleared) if the function cannot be handled and must
/// fall back to the full allocator.
pub fn run_with_scratch<F: MachineFunc>(
    f: &F,
    env: &MachineEnv,
    populate_entry_locs: bool,
    scratch: &mut O0Scratch,
    out: &mut AllocOutput,
) -> bool {
    try_allocate_with_scratch(f, env, None, populate_entry_locs, scratch, out)
}

#[allow(dead_code)]
fn run<F: MachineFunc>(
    f: &F,
    env: &MachineEnv,
    populate_entry_locs: bool,
    out: &mut AllocOutput,
) -> bool {
    let mut scratch = O0Scratch::default();
    run_with_scratch(f, env, populate_entry_locs, &mut scratch, out)
}

fn run_inner<F: MachineFunc>(
    f: &F,
    env: &MachineEnv,
    info: Option<&EnvInfo>,
    populate_entry_locs: bool,
    scratch: &mut O0Scratch,
    out: &mut AllocOutput,
) -> bool {
    let nb = f.num_blocks();
    let ni = f.num_insts();
    let nv = f.num_vregs();
    if nb == 0 || ni == 0 || ni >= (u32::MAX / 4) as usize || nv >= u32::MAX as usize - 1 {
        return false;
    }

    let allocatable = if let Some(ei) = info {
        ei.allocatable
    } else {
        let mut a = [PRegSet::empty(); RegClass::COUNT];
        for class in RegClass::ALL {
            a[class.index()] = env.allocatable(class);
        }
        a
    };
    let local_alias_masks: [PRegSet; PReg::NUM];
    let (alias_masks, has_aliases): (&[PRegSet], bool) = if let Some(ei) = info {
        (&ei.alias_masks, ei.has_aliases)
    } else {
        let mut m = [PRegSet::empty(); PReg::NUM];
        let mut any_alias = false;
        for (i, slot) in m.iter_mut().enumerate() {
            let p = PReg(i as u8);
            let mask = env.alias_mask(p);
            if mask != PRegSet::empty().with(p) {
                any_alias = true;
            }
            *slot = mask;
        }
        local_alias_masks = m;
        (&local_alias_masks, any_alias)
    };

    let O0Scratch {
        def_block,
        is_phi_def,
        cross_block,
        local_last_use,
        start_block,
        end_block,
        is_remat,
        loop_span,
        home_slot,
        start_head,
        start_next,
        end_head,
        end_next,
        free_home,
        slots: scratch_slots,
        free_local,
        vreg_reg,
        occupied_regs,
        pmoves,
        tmp_edits,
        tied_to_use,
        use_gen,
    } = scratch;

    // ---- Pass 1A: record defining block of every vreg & mark phi dests cross-block. ----
    def_block.clear();
    def_block.resize(nv, NONE);
    is_phi_def.clear();
    is_phi_def.resize(nv, false);
    cross_block.clear();
    cross_block.resize(nv, false);
    local_last_use.clear();
    local_last_use.resize(nv, NONE);
    start_block.clear();
    start_block.resize(nv, NONE);
    end_block.clear();
    end_block.resize(nv, 0);
    let mut expected_inst = 0u32;

    for bi in 0..nb {
        let b = Block(bi as u32);
        let range = f.block_insts(b);
        if range.is_empty() || range.start.0 != expected_inst {
            return false;
        }
        expected_inst = range.end.0;

        if bi == 0 && (!f.preds(b).is_empty() || !f.phis(b).is_empty()) {
            return false;
        }
        let phis = f.phis(b);
        if !phis.is_empty() {
            let mut min_pred = bi as u32;
            let mut max_pred = bi as u32;
            for &p in f.preds(b) {
                min_pred = min_pred.min(p.0);
                max_pred = max_pred.max(p.0);
            }
            for &v in phis {
                if v.index() >= nv || def_block[v.index()] != NONE {
                    return false;
                }
                def_block[v.index()] = bi as u32;
                is_phi_def[v.index()] = true;
                cross_block[v.index()] = true;
                start_block[v.index()] = min_pred;
                end_block[v.index()] = max_pred;
            }
        }
        for inst in range.iter() {
            for op in f.operands(inst) {
                if let Operand::Def(v, _) | Operand::EarlyClobber(v, _) = *op {
                    if v.index() >= nv || def_block[v.index()] != NONE {
                        return false;
                    }
                    def_block[v.index()] = bi as u32;
                    start_block[v.index()] = bi as u32;
                    end_block[v.index()] = bi as u32;
                }
            }
        }
    }
    if expected_inst as usize != ni {
        return false;
    }

    is_remat.clear();
    is_remat.resize(nv, false);
    for v in 0..nv {
        if !is_phi_def[v] && f.remat(VReg(v as u32)).is_some() {
            is_remat[v] = true;
        }
    }

    // ---- Pass 1B: classify cross-block uses / phi inputs & record local/block last uses. ----
    for bi in 0..nb {
        let b = Block(bi as u32);
        let range = f.block_insts(b);
        for inst in range.iter() {
            for op in f.operands(inst) {
                if let Operand::Use(v, _) = *op {
                    if v.index() >= nv || def_block[v.index()] == NONE {
                        return false;
                    }
                    if def_block[v.index()] != bi as u32 {
                        cross_block[v.index()] = true;
                        if bi as u32 > end_block[v.index()] {
                            end_block[v.index()] = bi as u32;
                        }
                    } else {
                        let slot = &mut local_last_use[v.index()];
                        if *slot == NONE || inst.0 > *slot {
                            *slot = inst.0;
                        }
                    }
                }
            }
        }
        let phis = f.phis(b);
        for (k, &p) in f.preds(b).iter().enumerate() {
            let ins = f.phi_inputs(b, k);
            if ins.len() != phis.len() {
                return false;
            }
            let p_single_succ = f.succs(p).len() == 1;
            let p_term = f.block_insts(p).last().0;
            let phi_use_blk = p.0.max(bi as u32);
            for &u in ins {
                if u.index() >= nv || def_block[u.index()] == NONE {
                    return false;
                }
                cross_block[u.index()] = true;
                if phi_use_blk > end_block[u.index()] {
                    end_block[u.index()] = phi_use_blk;
                }
                if p_single_succ && def_block[u.index()] == p.0 {
                    let slot = &mut local_last_use[u.index()];
                    if *slot == NONE || p_term > *slot {
                        *slot = p_term;
                    }
                }
            }
        }
    }

    // ---- Pass 1C: O(B + E + V) compact home-slot allocation with disjoint-lifetime reuse. ----
    // Extend `end_block` across any covering retreating edge (loops / irreducible cycles) so
    // any block where `v` can be live lies within `[start_block[v], end_block[v]]`.
    loop_span.clear();
    loop_span.extend(0..nb as u32);
    for bi in 0..nb {
        for &s in f.succs(Block(bi as u32)) {
            if s.0 <= bi as u32 && bi as u32 > loop_span[s.index()] {
                loop_span[s.index()] = bi as u32;
            }
        }
    }
    let mut cur_max = 0u32;
    for (bi, span) in loop_span.iter_mut().enumerate().take(nb) {
        cur_max = cur_max.max(*span);
        if cur_max > bi as u32 {
            *span = cur_max;
        }
    }
    for bi in (0..nb).rev() {
        let target = loop_span[bi] as usize;
        if target > bi {
            loop_span[bi] = loop_span[target];
        }
    }

    let mut slots = SlotAlloc::new(env, scratch_slots, free_local);
    home_slot.clear();
    home_slot.resize(nv, NONE);
    start_head.clear();
    start_head.resize(nb, NONE);
    start_next.clear();
    start_next.resize(nv, NONE);
    end_head.clear();
    end_head.resize(nb, NONE);
    end_next.clear();
    end_next.resize(nv, NONE);
    for v in (0..nv).rev() {
        if cross_block[v] && !is_remat[v] {
            let sb = start_block[v] as usize;
            let eb = loop_span[end_block[v] as usize] as usize;
            start_next[v] = start_head[sb];
            start_head[sb] = v as u32;
            end_next[v] = end_head[eb];
            end_head[eb] = v as u32;
        }
    }
    for fh in free_home.iter_mut() {
        fh.clear();
    }
    for bi in 0..nb {
        let mut cur = start_head[bi];
        while cur != NONE {
            let v = cur as usize;
            let class = f.vreg_class(VReg(cur));
            let s = match free_home[class.index()].pop() {
                Some(id) => id,
                None => match slots.alloc_fresh(class) {
                    Some(id) => id,
                    None => return false,
                },
            };
            home_slot[v] = s;
            cur = start_next[v];
        }
        let mut exp = end_head[bi];
        while exp != NONE {
            let v = exp as usize;
            let class = f.vreg_class(VReg(exp));
            free_home[class.index()].push(home_slot[v]);
            exp = end_next[v];
        }
    }

    // ---- Pass 2: single-pass per-block local register allocation. ----
    let mut rf = RegFile::new(alias_masks, has_aliases, nv, vreg_reg, occupied_regs);
    pmoves.clear();
    if pmoves.capacity() < 16 {
        pmoves.reserve(16);
    }
    tmp_edits.clear();
    if tmp_edits.capacity() < 16 {
        tmp_edits.reserve(16);
    }
    tied_to_use.clear();
    use_gen.clear();
    use_gen.resize(nv, 0);
    let mut cur_gen = 0u32;

    out.inst_op_start.reserve(ni + 1);

    for bi in 0..nb {
        let b = Block(bi as u32);
        let range = f.block_insts(b);
        let preds = f.preds(b);
        let succs = f.succs(b);

        // Block-head `EdgeIn` phi moves (for single-predecessor blocks whose pred branches).
        if preds.len() == 1 && f.succs(preds[0]).len() > 1 {
            let phis = f.phis(b);
            if !phis.is_empty() {
                let ins = f.phi_inputs(b, 0);
                pmoves.clear();
                for (&d, &u) in phis.iter().zip(ins) {
                    let dst_slot = home_slot[d.index()];
                    let src = if is_remat[u.index()] {
                        let Some(kind) = f.remat(u) else { return false };
                        MSrc::Remat(kind, u)
                    } else {
                        let src_slot = home_slot[u.index()];
                        if src_slot == dst_slot {
                            continue;
                        }
                        MSrc::Loc(MLoc::Slot(SpillSlot(src_slot)))
                    };
                    pmoves.push(PMove {
                        src,
                        dst: MLoc::Slot(SpillSlot(dst_slot)),
                        class: f.vreg_class(d),
                    });
                }
                if !pmoves.is_empty() {
                    tmp_edits.clear();
                    let mut mctx = O0MoveCtx {
                        env,
                        alias_masks: rf.alias_masks,
                        slots: &mut slots,
                        protected: PRegSet::empty(),
                        overflowed: false,
                    };
                    parallel_move::resolve(pmoves, &mut mctx, tmp_edits);
                    if mctx.overflowed {
                        return false;
                    }
                    push_edits(out, tmp_edits, InstPoint::use_pt(range.start), EditPhase::EdgeIn);
                }
            }
        }

        let last_inst = range.last();
        for inst in range.iter() {
            let i = inst.0;
            let ops = f.operands(inst);
            let base = out.allocs.len();
            out.inst_op_start.push(base as u32);

            // Single-successor terminator: emit `EdgeOut` phi moves right before it.
            if inst == last_inst && succs.len() == 1 {
                if !ops.is_empty() {
                    return false;
                }
                let succ = succs[0];
                let phis = f.phis(succ);
                if !phis.is_empty() {
                    let Some(k) = f.preds(succ).iter().position(|&p| p == b) else {
                        return false;
                    };
                    let ins = f.phi_inputs(succ, k);
                    pmoves.clear();
                    let mut used_reg_srcs = PRegSet::empty();
                    for (&d, &u) in phis.iter().zip(ins) {
                        let dst_slot = home_slot[d.index()];
                        let u_remat = is_remat[u.index()];
                        let src_slot = home_slot[u.index()];
                        if !u_remat && src_slot == dst_slot {
                            continue;
                        }
                        let class = f.vreg_class(d);
                        let r = rf.vreg_reg[u.index()];
                        let src = if r != NONE8 {
                            let cand = if !has_aliases {
                                used_reg_srcs.with(PReg(r))
                            } else {
                                used_reg_srcs.union(rf.alias(PReg(r)))
                            };
                            let leaves_temp = RegClass::ALL.iter().all(|&c2| {
                                let ci = c2.index();
                                if !has_aliases {
                                    env.class(c2).scratch.iter().any(|&s| !cand.contains(s))
                                        || allocatable[ci].is_empty()
                                        || !allocatable[ci].difference(cand).is_empty()
                                } else {
                                    env.class(c2)
                                        .scratch
                                        .iter()
                                        .any(|&s| !rf.alias(s).intersects(&cand))
                                        || allocatable[ci].is_empty()
                                        || allocatable[ci]
                                            .iter()
                                            .any(|q| !rf.alias(q).intersects(&cand))
                                }
                            });
                            if leaves_temp {
                                used_reg_srcs = cand;
                                MSrc::Loc(MLoc::Reg(PReg(r)))
                            } else if u_remat {
                                let Some(kind) = f.remat(u) else { return false };
                                MSrc::Remat(kind, u)
                            } else {
                                MSrc::Loc(MLoc::Slot(SpillSlot(src_slot)))
                            }
                        } else if u_remat {
                            let Some(kind) = f.remat(u) else { return false };
                            MSrc::Remat(kind, u)
                        } else {
                            MSrc::Loc(MLoc::Slot(SpillSlot(src_slot)))
                        };
                        pmoves.push(PMove {
                            src,
                            dst: MLoc::Slot(SpillSlot(dst_slot)),
                            class,
                        });
                    }
                    if !pmoves.is_empty() {
                        tmp_edits.clear();
                        let mut mctx = O0MoveCtx {
                            env,
                            alias_masks: rf.alias_masks,
                            slots: &mut slots,
                            protected: PRegSet::empty(),
                            overflowed: false,
                        };
                        parallel_move::resolve(pmoves, &mut mctx, tmp_edits);
                        if mctx.overflowed {
                            return false;
                        }
                        push_edits(out, tmp_edits, InstPoint::use_pt(inst), EditPhase::EdgeOut);
                    }
                }
                continue;
            }

            if ops.is_empty() {
                continue;
            }

            out.allocs.resize(base + ops.len(), PReg::INVALID);
            tied_to_use.clear();
            tied_to_use.resize(ops.len(), None);
            cur_gen += 1;

            // Collect `CallClobberSet`, tied links, and used vregs.
            let mut call_clobbers = PRegSet::empty();
            for (k, op) in ops.iter().enumerate() {
                match *op {
                    Operand::CallClobberSet(mask) => {
                        if !has_aliases {
                            call_clobbers = call_clobbers.union(mask);
                        } else {
                            for p in mask.iter() {
                                call_clobbers = call_clobbers.union(rf.alias(p));
                            }
                        }
                    }
                    Operand::Use(v, _) => {
                        use_gen[v.index()] = cur_gen;
                    }
                    Operand::Def(v, Constraint::Tied(t)) => {
                        if t == k || t >= ops.len() {
                            return false;
                        }
                        match ops[t] {
                            Operand::Use(u, _) if f.vreg_class(u) == f.vreg_class(v) => {
                                if tied_to_use[t].is_some() {
                                    return false;
                                }
                                tied_to_use[t] = Some(k);
                            }
                            _ => return false,
                        }
                    }
                    Operand::EarlyClobber(_, Constraint::Tied(_)) => return false,
                    _ => {}
                }
            }

            // ---- Step 1: Pin all Fixed operands. ----
            let mut use_exact_vreg = [NONE; PReg::NUM];
            let mut assigned_use_regs = PRegSet::empty();
            let mut assigned_def_regs = PRegSet::empty();
            let mut ec_regs = PRegSet::empty();

            for (k, op) in ops.iter().enumerate() {
                if let Operand::Use(v, Constraint::Fixed(p)) = *op {
                    if !allocatable[f.vreg_class(v).index()].contains(p) {
                        return false;
                    }
                    if !has_aliases {
                        let cur_u = use_exact_vreg[p.index()];
                        if cur_u != NONE && cur_u != v.0 {
                            return false;
                        }
                        use_exact_vreg[p.index()] = v.0;
                        assigned_use_regs.insert(p);
                    } else {
                        for q in rf.alias(p).iter() {
                            if q == p {
                                if use_exact_vreg[p.index()] != NONE && use_exact_vreg[p.index()] != v.0 {
                                    return false;
                                }
                            } else if use_exact_vreg[q.index()] != NONE {
                                return false;
                            }
                        }
                        use_exact_vreg[p.index()] = v.0;
                        assigned_use_regs = assigned_use_regs.union(rf.alias(p));
                    }
                    out.allocs[base + k] = p;
                } else if matches!(op, Operand::Use(_, Constraint::Tied(_))) {
                    return false;
                }
            }

            for (k, op) in ops.iter().enumerate() {
                match *op {
                    Operand::Def(v, Constraint::Fixed(p)) => {
                        if !has_aliases {
                            if !allocatable[f.vreg_class(v).index()].contains(p)
                                || assigned_def_regs.contains(p)
                            {
                                return false;
                            }
                            assigned_def_regs.insert(p);
                        } else {
                            if !allocatable[f.vreg_class(v).index()].contains(p)
                                || rf.alias(p).intersects(&assigned_def_regs)
                            {
                                return false;
                            }
                            assigned_def_regs = assigned_def_regs.union(rf.alias(p));
                        }
                        out.allocs[base + k] = p;
                    }
                    Operand::EarlyClobber(v, Constraint::Fixed(p)) => {
                        if !has_aliases {
                            if !allocatable[f.vreg_class(v).index()].contains(p)
                                || assigned_def_regs.contains(p)
                                || assigned_use_regs.contains(p)
                            {
                                return false;
                            }
                            assigned_def_regs.insert(p);
                            ec_regs.insert(p);
                        } else {
                            if !allocatable[f.vreg_class(v).index()].contains(p)
                                || rf.alias(p).intersects(&assigned_def_regs)
                                || rf.alias(p).intersects(&assigned_use_regs)
                            {
                                return false;
                            }
                            assigned_def_regs = assigned_def_regs.union(rf.alias(p));
                            ec_regs = ec_regs.union(rf.alias(p));
                        }
                        out.allocs[base + k] = p;
                    }
                    Operand::Def(_, Constraint::Tied(t)) => {
                        if let Operand::Use(_, Constraint::Fixed(p)) = ops[t] {
                            if !has_aliases {
                                if assigned_def_regs.contains(p) {
                                    return false;
                                }
                                assigned_def_regs.insert(p);
                            } else {
                                if rf.alias(p).intersects(&assigned_def_regs) {
                                    return false;
                                }
                                assigned_def_regs = assigned_def_regs.union(rf.alias(p));
                            }
                            out.allocs[base + k] = p;
                        }
                    }
                    _ => {}
                }
            }

            // Helper: check whether `r` can be assigned to a `Use(v, _)`.
            let use_reg_ok = |r: PReg, v: VReg, forbid: PRegSet, use_exact: &[u32; PReg::NUM]| -> bool {
                if !has_aliases {
                    if forbid.contains(r) {
                        return false;
                    }
                    let ue = use_exact[r.index()];
                    ue == NONE || ue == v.0
                } else {
                    let am = rf.alias(r);
                    if am.intersects(&forbid) {
                        return false;
                    }
                    for q in am.iter() {
                        if q == r {
                            if use_exact[r.index()] != NONE && use_exact[r.index()] != v.0 {
                                return false;
                            }
                        } else if use_exact[q.index()] != NONE {
                            return false;
                        }
                    }
                    true
                }
            };

            // Helper: pick best register of `class` satisfying `ok`, caller-saved first.
            let pick_reg = |class: RegClass,
                            forbid: PRegSet,
                            avoid: PRegSet,
                            prefer_dying: bool,
                            use_exact: Option<(VReg, &[u32; PReg::NUM])>|
             -> Option<PReg> {
                let cr = env.class(class);
                let pools = [&cr.preferred_caller_saved, &cr.non_preferred_callee_saved];
                for pool in pools {
                    let mut best: Option<(u8, PReg)> = None;
                    for &r in pool {
                        let valid = match use_exact {
                            Some((v, ue)) => use_reg_ok(r, v, forbid, ue),
                            None => {
                                if !has_aliases {
                                    !forbid.contains(r)
                                } else {
                                    !rf.alias(r).intersects(&forbid)
                                }
                            }
                        };
                        if !valid {
                            continue;
                        }
                        let score = if rf.is_free(r) {
                            let conflicts_avoid = !avoid.is_empty()
                                && if !has_aliases {
                                    avoid.contains(r)
                                } else {
                                    rf.alias(r).intersects(&avoid)
                                };
                            if conflicts_avoid { 2 } else { 0 }
                        } else {
                            // Inspect occupants of `alias(r)`.
                            let mut all_dying = prefer_dying;
                            let mut all_spilled = true;
                            let mut any_used_here = false;
                            if !has_aliases {
                                let w = rf.reg_vreg[r.index()];
                                if w != NONE {
                                    let wu = w as usize;
                                    if cross_block[wu] || local_last_use[wu] != i {
                                        all_dying = false;
                                    }
                                    if home_slot[wu] == NONE && !is_remat[wu] {
                                        all_spilled = false;
                                    }
                                    if use_gen[wu] == cur_gen {
                                        any_used_here = true;
                                    }
                                }
                            } else {
                                for q in rf.alias(r).iter() {
                                    let w = rf.reg_vreg[q.index()];
                                    if w == NONE {
                                        continue;
                                    }
                                    let wu = w as usize;
                                    if cross_block[wu] || local_last_use[wu] != i {
                                        all_dying = false;
                                    }
                                    if home_slot[wu] == NONE && !is_remat[wu] {
                                        all_spilled = false;
                                    }
                                    if use_gen[wu] == cur_gen {
                                        any_used_here = true;
                                    }
                                }
                            }
                            if all_dying {
                                1
                            } else if all_spilled && !any_used_here {
                                3
                            } else if !any_used_here {
                                4
                            } else if all_spilled {
                                5
                            } else {
                                6
                            }
                        };
                        if score == 0 {
                            return Some(r);
                        }
                        if best.is_none_or(|(bs, _)| score < bs) {
                            best = Some((score, r));
                        }
                    }
                    if let Some((_, r)) = best {
                        return Some(r);
                    }
                }
                None
            };

            // ---- Step 2: Assign tied `Use(v, AnyReg)` operands (and their tied `Def`s). ----
            for (k, op) in ops.iter().enumerate() {
                let Operand::Use(v, Constraint::AnyReg) = *op else { continue };
                let Some(def_k) = tied_to_use[k] else { continue };
                let forbid = ec_regs.union(assigned_def_regs);
                let cur = rf.vreg_reg[v.index()];
                let r = if cur != NONE8 && use_reg_ok(PReg(cur), v, forbid, &use_exact_vreg) {
                    PReg(cur)
                } else {
                    match pick_reg(
                        f.vreg_class(v),
                        forbid,
                        assigned_use_regs,
                        false,
                        Some((v, &use_exact_vreg)),
                    ) {
                        Some(r) => r,
                        None => return false,
                    }
                };
                out.allocs[base + k] = r;
                out.allocs[base + def_k] = r;
                use_exact_vreg[r.index()] = v.0;
                if !has_aliases {
                    assigned_use_regs.insert(r);
                    assigned_def_regs.insert(r);
                } else {
                    let am = rf.alias(r);
                    assigned_use_regs = assigned_use_regs.union(am);
                    assigned_def_regs = assigned_def_regs.union(am);
                }
            }

            // ---- Step 3: Assign untied `Use(v, AnyReg)` operands. ----
            for (k, op) in ops.iter().enumerate() {
                let Operand::Use(v, Constraint::AnyReg) = *op else { continue };
                if tied_to_use[k].is_some() {
                    continue;
                }
                // Reuse an already-assigned register for the same `v` on this instruction.
                let mut chosen = None;
                for (j, o2) in ops.iter().enumerate() {
                    if j != k
                        && matches!(*o2, Operand::Use(v2, _) if v2 == v)
                        && out.allocs[base + j].is_valid()
                    {
                        let rj = out.allocs[base + j];
                        let ok = if !has_aliases {
                            !ec_regs.contains(rj)
                        } else {
                            !rf.alias(rj).intersects(&ec_regs)
                        };
                        if ok {
                            chosen = Some(rj);
                            break;
                        }
                    }
                }
                let r = if let Some(r) = chosen {
                    r
                } else {
                    let cur = rf.vreg_reg[v.index()];
                    if cur != NONE8 && use_reg_ok(PReg(cur), v, ec_regs, &use_exact_vreg) {
                        PReg(cur)
                    } else {
                        match pick_reg(
                            f.vreg_class(v),
                            ec_regs,
                            PRegSet::empty(),
                            false,
                            Some((v, &use_exact_vreg)),
                        ) {
                            Some(r) => r,
                            None => return false,
                        }
                    }
                };
                out.allocs[base + k] = r;
                use_exact_vreg[r.index()] = v.0;
                if !has_aliases {
                    assigned_use_regs.insert(r);
                } else {
                    assigned_use_regs = assigned_use_regs.union(rf.alias(r));
                }
            }

            // ---- Step 4: Assign `EarlyClobber(v, AnyReg)` and `Def(v, AnyReg)` operands. ----
            for (k, op) in ops.iter().enumerate() {
                let Operand::EarlyClobber(v, Constraint::AnyReg) = *op else { continue };
                let forbid = assigned_use_regs.union(assigned_def_regs);
                let Some(r) = pick_reg(f.vreg_class(v), forbid, assigned_use_regs, false, None) else {
                    return false;
                };
                out.allocs[base + k] = r;
                if !has_aliases {
                    assigned_def_regs.insert(r);
                    ec_regs.insert(r);
                } else {
                    let am = rf.alias(r);
                    assigned_def_regs = assigned_def_regs.union(am);
                    ec_regs = ec_regs.union(am);
                }
            }

            let move_hint = f.is_move(inst);
            for (k, op) in ops.iter().enumerate() {
                let Operand::Def(v, Constraint::AnyReg) = *op else { continue };
                let mut chosen = None;
                if let Some((md, ms)) = move_hint
                    && md == v
                {
                    for (j, o2) in ops.iter().enumerate() {
                        if matches!(*o2, Operand::Use(u, _) if u == ms) {
                            let sr = out.allocs[base + j];
                            let free_def = if !has_aliases {
                                !assigned_def_regs.contains(sr)
                            } else {
                                !rf.alias(sr).intersects(&assigned_def_regs)
                            };
                            if sr.is_valid()
                                && free_def
                                && (cross_block[ms.index()]
                                    || local_last_use[ms.index()] == i
                                    || home_slot[ms.index()] != NONE
                                    || is_remat[ms.index()])
                            {
                                chosen = Some(sr);
                                break;
                            }
                        }
                    }
                }
                let r = match chosen {
                    Some(r) => r,
                    None => match pick_reg(f.vreg_class(v), assigned_def_regs, assigned_use_regs, true, None) {
                        Some(r) => r,
                        None => return false,
                    },
                };
                out.allocs[base + k] = r;
                if !has_aliases {
                    assigned_def_regs.insert(r);
                } else {
                    assigned_def_regs = assigned_def_regs.union(rf.alias(r));
                }
            }

            // ---- Step 5: Spill surviving unbacked values in any clobbered register. ----
            let mut clobbered_by_inst = call_clobbers.union(assigned_def_regs);
            for (k, op) in ops.iter().enumerate() {
                if let Operand::Use(v, _) = *op {
                    let dst = out.allocs[base + k];
                    if rf.vreg_reg[v.index()] != dst.0 {
                        if !has_aliases {
                            clobbered_by_inst.insert(dst);
                        } else {
                            clobbered_by_inst = clobbered_by_inst.union(rf.alias(dst));
                        }
                    }
                }
            }

            let mut trans_seq = 0u32;
            for p in rf.occupied_mask.intersection(clobbered_by_inst).iter() {
                let w = rf.reg_vreg[p.index()];
                if w == NONE {
                    continue;
                }
                let wu = w as usize;
                let survives = cross_block[wu] || (local_last_use[wu] != NONE && local_last_use[wu] > i);
                if survives && home_slot[wu] == NONE && !is_remat[wu] {
                    let class = f.vreg_class(VReg(w));
                    let Some(slot) = slots.alloc_local(class) else {
                        return false;
                    };
                    home_slot[wu] = slot;
                    out.edits.push(PlacedEdit {
                        point: InstPoint::use_pt(inst),
                        order: PlacedEdit::order_key(EditPhase::Transition, trans_seq),
                        edit: Edit::Spill {
                            src: p,
                            slot: SpillSlot(slot),
                            class,
                        },
                    });
                    trans_seq += 1;
                }
            }

            // ---- Step 6: Emit `OperandCopy` parallel moves into Use registers. ----
            pmoves.clear();
            let mut pmove_dst_regs = PRegSet::empty();
            for (k, op) in ops.iter().enumerate() {
                let Operand::Use(v, _) = *op else { continue };
                let dst = out.allocs[base + k];
                if rf.vreg_reg[v.index()] == dst.0 || pmove_dst_regs.contains(dst) {
                    continue;
                }
                let src = if rf.vreg_reg[v.index()] != NONE8 {
                    MSrc::Loc(MLoc::Reg(PReg(rf.vreg_reg[v.index()])))
                } else if is_remat[v.index()] {
                    let Some(kind) = f.remat(v) else { return false };
                    MSrc::Remat(kind, v)
                } else {
                    let s = home_slot[v.index()];
                    if s == NONE {
                        return false;
                    }
                    MSrc::Loc(MLoc::Slot(SpillSlot(s)))
                };
                pmove_dst_regs.insert(dst);
                pmoves.push(PMove {
                    src,
                    dst: MLoc::Reg(dst),
                    class: f.vreg_class(v),
                });
            }

            if !pmoves.is_empty() {
                tmp_edits.clear();
                let protected = rf.occupied_mask.union(assigned_use_regs);
                let mut mctx = O0MoveCtx {
                    env,
                    alias_masks: rf.alias_masks,
                    slots: &mut slots,
                    protected,
                    overflowed: false,
                };
                parallel_move::resolve(pmoves, &mut mctx, tmp_edits);
                if mctx.overflowed {
                    return false;
                }
                push_edits(out, tmp_edits, InstPoint::use_pt(inst), EditPhase::OperandCopy);
            }

            // ---- Step 7: Update register cache for clobbers, dead uses, and defs. ----
            for p in rf.occupied_mask.intersection(clobbered_by_inst).iter() {
                rf.release_reg(p);
            }

            let post_inst_clobbers = call_clobbers.union(assigned_def_regs);
            for (k, op) in ops.iter().enumerate() {
                let Operand::Use(v, _) = *op else { continue };
                let vu = v.index();
                if !cross_block[vu] && local_last_use[vu] == i {
                    rf.release_vreg(v);
                    if home_slot[vu] != NONE {
                        slots.recycle_local(f.vreg_class(v), home_slot[vu]);
                        home_slot[vu] = NONE;
                    }
                } else if rf.vreg_reg[vu] == NONE8 {
                    let dst = out.allocs[base + k];
                    let not_clobbered = if !has_aliases {
                        !post_inst_clobbers.contains(dst)
                    } else {
                        !rf.alias(dst).intersects(&post_inst_clobbers)
                    };
                    if not_clobbered && rf.is_free(dst) {
                        rf.place(v, dst);
                    }
                }
            }

            let mut def_spill_seq = 0u32;
            for (k, op) in ops.iter().enumerate() {
                if let Operand::Def(v, _) | Operand::EarlyClobber(v, _) = *op {
                    let r = out.allocs[base + k];
                    let vu = v.index();
                    if cross_block[vu] && !is_remat[vu] {
                        out.edits.push(PlacedEdit {
                            point: InstPoint::def_pt(inst),
                            order: PlacedEdit::order_key(EditPhase::DefSpill, def_spill_seq),
                            edit: Edit::Spill {
                                src: r,
                                slot: SpillSlot(home_slot[vu]),
                                class: f.vreg_class(v),
                            },
                        });
                        def_spill_seq += 1;
                    }
                    if local_last_use[vu] != NONE && local_last_use[vu] > i {
                        rf.place(v, r);
                    }
                }
            }
        }

        // End of block: all cross-block values are already in their home slots.
        rf.clear_block();
    }

    out.inst_op_start.push(out.allocs.len() as u32);
    if !slots.finish(out) {
        return false;
    }

    // ---- Block entry locations (populated when verification is active). ----
    out.block_entry_start.clear();
    out.block_entry_locs.clear();
    if nb == 1 || !populate_entry_locs {
        out.block_entry_start.resize(nb + 1, 0);
    } else {
        let live = liveness::compute(f);
        for (bi, head) in live.live_head.iter().enumerate().take(nb) {
            out.block_entry_start.push(out.block_entry_locs.len() as u32);
            if bi == 0 {
                continue;
            }
            for v_idx in head.iter() {
                if is_remat[v_idx] {
                    out.block_entry_locs.push((VReg(v_idx as u32), Loc::Remat));
                } else {
                    let s = home_slot[v_idx];
                    if s == NONE {
                        return false;
                    }
                    out.block_entry_locs
                        .push((VReg(v_idx as u32), Loc::Stack(SpillSlot(s))));
                }
            }
        }
        out.block_entry_start.push(out.block_entry_locs.len() as u32);
    }

    let callee_saved = info.map_or_else(|| env.callee_saved(), |ei| ei.callee_saved);
    out.clobbered_callee_saved = resolve::clobbered_callee_saved(f, callee_saved, out);
    out.stats.fast_path = true;
    true
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use crate::func::MachineFunc;
    use crate::testing::{
        TFunc, TestFunc, caller_saved_set, test_env, test_env_aliased, test_env_no_scratch,
    };
    use crate::types::Constraint::*;
    use crate::types::Operand::*;
    use crate::types::RegClass::*;
    use crate::types::{PReg, RematKind, VReg};
    use crate::{AllocOutput, MachineEnv, RegallocOptions, allocate_into};

    const P: fn(u8) -> PReg = PReg;

    fn run_o0(f: &TestFunc, env: &MachineEnv) -> AllocOutput {
        let mut out = AllocOutput::default();
        let opts = RegallocOptions {
            fast_path: false,
            fast_o0: true,
            verify: true,
            validate_input: true,
        };
        allocate_into(f, env, &opts, &mut out).unwrap_or_else(|e| panic!("o0_alloc failed: {e}"));
        assert!(out.stats.fast_path, "expected o0_alloc to handle function without fallback");
        out
    }

    fn all_envs() -> [MachineEnv; 3] {
        [test_env(), test_env_no_scratch(), test_env_aliased()]
    }

    #[test]
    fn o0_diamond_and_loop_phi_cycles() {
        for env in all_envs() {
            let mut t = TFunc::new();
            let bs: Vec<_> = [0, 0, 0, 1, 1, 0].into_iter().map(|d| t.block(d)).collect();
            let [entry, left, right, header, latch, exit] = [bs[0], bs[1], bs[2], bs[3], bs[4], bs[5]];
            let init_v: Vec<_> = [Gpr64, Gpr64, Vec128, Gpr64]
                .into_iter()
                .map(|c| t.vreg(c))
                .collect();
            let [x0, y0, z0, cond] = [init_v[0], init_v[1], init_v[2], init_v[3]];
            for &v in &[x0, y0, z0] {
                t.inst(entry, vec![Def(v, AnyReg)]);
            }
            t.inst(entry, vec![Use(x0, AnyReg), Def(cond, AnyReg)]);
            t.inst(entry, vec![Use(cond, AnyReg)]);

            let x1 = t.vreg(Gpr64);
            t.inst(left, vec![Use(x0, AnyReg), Use(y0, AnyReg), Def(x1, AnyReg)]);
            t.inst(left, vec![]);

            let x2 = t.vreg(Gpr64);
            t.inst(right, vec![Use(y0, AnyReg), Def(x2, AnyReg)]);
            t.inst(right, vec![]);

            for (from, to) in [
                (entry, left),
                (entry, right),
                (left, header),
                (right, header),
                (header, latch),
                (header, exit),
                (latch, header),
            ] {
                t.edge(from, to);
            }

            // 3-cycle + self-phi + Vec128 swap + dead phi in loop header.
            let phi_vs: Vec<_> = [Gpr64, Gpr64, Gpr64, Gpr64, Vec128, Vec128, Gpr64]
                .into_iter()
                .map(|c| t.vreg(c))
                .collect();
            let [pa, pb, pc, pself, pvec_a, pvec_b, dead_phi] = [
                phi_vs[0], phi_vs[1], phi_vs[2], phi_vs[3], phi_vs[4], phi_vs[5], phi_vs[6],
            ];
            for (dst, ins) in [
                (pa, [x1, x2, pb]),
                (pb, [y0, x0, pc]),
                (pc, [x0, y0, pa]),
                (pself, [x0, y0, pself]),
                (pvec_a, [z0, z0, pvec_b]),
                (pvec_b, [z0, z0, pvec_a]),
                (dead_phi, [x1, x2, pa]),
            ] {
                t.phi(header, dst, &ins);
            }

            let c2 = t.vreg(Gpr64);
            t.inst(header, vec![Use(pa, AnyReg), Use(pb, AnyReg), Use(pc, AnyReg), Def(c2, AnyReg)]);
            t.inst(header, vec![Use(c2, AnyReg)]);

            t.inst(latch, vec![Use(pvec_a, AnyReg), Use(pvec_b, AnyReg), Use(pself, AnyReg)]);
            t.inst(latch, vec![]);

            t.inst(exit, vec![Use(pa, Fixed(P(0))), Use(pvec_a, Fixed(P(16))), Use(pself, AnyReg)]);

            let f = t.finish();
            let out = run_o0(&f, &env);
            assert!(
                out.clobbered_callee_saved.is_empty(),
                "o0 should avoid callee-saved registers when caller-saved suffice"
            );
        }
    }

    #[test]
    fn o0_aliased_no_scratch_edge_out_preserves_all_banks() {
        // Aliased Vec128 (p16..=p19) and Vec256 (p24..=p27) with ZERO scratch registers:
        // EdgeOut has 2 live Vec128 regs + 2 live Vec256 regs (filling all 4 shared physical
        // banks!) plus an additional spilled Vec256 phi copy that needs a temporary register.
        let mut env = test_env_aliased();
        for c in &mut env.classes {
            c.scratch.clear();
        }
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let b1 = t.block(0);

        let a0 = t.vreg(Vec128);
        let a1 = t.vreg(Vec128);
        let w0 = t.vreg(Vec256);
        let w1 = t.vreg(Vec256);
        let w2 = t.vreg(Vec256);
        // Define w2 first so it gets evicted to its home slot when the 4 shared banks fill up.
        t.inst(b0, vec![Def(w2, Fixed(P(24)))]);
        t.inst(b0, vec![Def(a0, Fixed(P(16)))]);
        t.inst(b0, vec![Def(a1, Fixed(P(17)))]);
        t.inst(b0, vec![Def(w0, Fixed(P(26)))]);
        t.inst(b0, vec![Def(w1, Fixed(P(27)))]);
        // Single-successor terminator: emits EdgeOut with hot regs in p16, p17, p26, p27 + w2 on stack.
        t.inst(b0, vec![]);
        t.edge(b0, b1);

        let pa0 = t.vreg(Vec128);
        let pa1 = t.vreg(Vec128);
        let pw0 = t.vreg(Vec256);
        let pw1 = t.vreg(Vec256);
        let pw2 = t.vreg(Vec256);
        for (dst, src) in [(pa0, a0), (pa1, a1), (pw0, w0), (pw1, w1), (pw2, w2)] {
            t.phi(b1, dst, &[src]);
        }
        t.inst(b1, vec![Use(pa0, AnyReg), Use(pa1, AnyReg)]);
        t.inst(b1, vec![Use(pw0, AnyReg), Use(pw1, AnyReg), Use(pw2, AnyReg)]);

        let f = t.finish();
        run_o0(&f, &env);
    }

    #[test]
    fn o0_calls_with_live_gpr_and_vec128_values() {
        for env in all_envs() {
            let clob = caller_saved_set(&env);
            let mut t = TFunc::new();
            let b0 = t.block(0);
            let gprs: Vec<VReg> = (0..10).map(|_| t.vreg(Gpr64)).collect();
            let vecs: Vec<VReg> = (0..6).map(|_| t.vreg(Vec128)).collect();
            for &v in &gprs {
                t.inst(b0, vec![Def(v, AnyReg)]);
            }
            for &v in &vecs {
                t.inst(b0, vec![Def(v, AnyReg)]);
            }
            let r0 = t.vreg(Gpr64);
            let r1 = t.vreg(Vec128);
            t.call(
                b0,
                vec![
                    Use(gprs[0], Fixed(P(0))),
                    Use(vecs[0], Fixed(P(16))),
                    Def(r0, Fixed(P(0))),
                    Def(r1, Fixed(P(16))),
                    CallClobberSet(clob),
                ],
            );
            let r2 = t.vreg(Gpr64);
            t.call(
                b0,
                vec![
                    Use(r0, Fixed(P(0))),
                    Use(gprs[5], Fixed(P(1))),
                    Def(r2, Fixed(P(0))),
                    CallClobberSet(clob),
                ],
            );
            for chunk in gprs.chunks(3) {
                t.inst(b0, chunk.iter().map(|&v| Use(v, AnyReg)).collect());
            }
            for chunk in vecs.chunks(2) {
                t.inst(b0, chunk.iter().map(|&v| Use(v, AnyReg)).collect());
            }
            t.inst(b0, vec![Use(r2, Fixed(P(0))), Use(r1, Fixed(P(16)))]);
            let f = t.finish();
            let out = run_o0(&f, &env);
            assert!(
                out.clobbered_callee_saved.is_empty(),
                "o0 call test should avoid callee-saved regs"
            );
        }
    }

    #[test]
    fn o0_fixed_tied_early_clobber_and_duplicate_uses() {
        for env in all_envs() {
            let mut t = TFunc::new();
            let b0 = t.block(0);
            let a = t.vreg(Gpr64);
            let b = t.vreg(Gpr64);
            let c = t.vreg(Gpr64);
            let d1 = t.vreg(Gpr64);
            let d2 = t.vreg(Gpr64);
            let d3 = t.vreg(Gpr64);
            let ec1 = t.vreg(Gpr64);
            let ec2 = t.vreg(Gpr64);
            let tf = t.vreg(Gpr64);

            t.inst(b0, vec![Def(a, Fixed(P(0)))]);
            t.inst(b0, vec![Def(b, Fixed(P(1)))]);
            t.inst(b0, vec![Def(c, AnyReg)]);
            // Swap fixed uses.
            t.inst(b0, vec![Use(a, Fixed(P(1))), Use(b, Fixed(P(0)))]);
            // Same vreg in two different fixed registers.
            t.inst(b0, vec![Use(a, Fixed(P(2))), Use(a, Fixed(P(3)))]);
            // Same vreg tied twice to two distinct defs while staying live.
            t.inst(
                b0,
                vec![
                    Use(a, AnyReg),
                    Use(a, AnyReg),
                    Def(d1, Tied(0)),
                    Def(d2, Tied(1)),
                ],
            );
            // Tied to fixed use while input stays live.
            t.inst(b0, vec![Use(b, Fixed(P(0))), Def(tf, Tied(0))]);
            // EarlyClobber (AnyReg and Fixed) alongside uses.
            t.inst(
                b0,
                vec![
                    Use(d1, AnyReg),
                    Use(d2, AnyReg),
                    EarlyClobber(ec1, AnyReg),
                ],
            );
            t.inst(
                b0,
                vec![
                    Use(ec1, AnyReg),
                    Use(tf, AnyReg),
                    EarlyClobber(ec2, Fixed(P(0))),
                ],
            );
            // Move hint & final use.
            t.mov(b0, d3, c);
            t.inst(
                b0,
                vec![
                    Use(a, AnyReg),
                    Use(b, AnyReg),
                    Use(d3, AnyReg),
                    Use(ec2, Fixed(P(0))),
                ],
            );
            let f = t.finish();
            run_o0(&f, &env);
        }
    }

    #[test]
    fn o0_eh_fixed_defs_and_landing_pad() {
        for env in all_envs() {
            let clob = caller_saved_set(&env);
            let mut t = TFunc::new();
            let entry = t.block(0);
            let normal = t.block(0);
            let lpad = t.block(0);
            let merge = t.block(0);

            let x = t.vreg(Gpr64);
            let res = t.vreg(Gpr64);
            t.inst(entry, vec![Def(x, AnyReg)]);
            // Invoke-like call followed by two-way branch to normal / landing pad.
            t.call(
                entry,
                vec![
                    Use(x, Fixed(P(0))),
                    Def(res, Fixed(P(0))),
                    CallClobberSet(clob),
                ],
            );
            t.inst(entry, vec![Use(res, AnyReg)]);

            let nval = t.vreg(Gpr64);
            t.inst(normal, vec![Use(res, AnyReg), Use(x, AnyReg), Def(nval, AnyReg)]);
            t.inst(normal, vec![]);

            // EH landing pad starts with FixedDefs(x0, x1).
            let eh_ptr = t.vreg(Gpr64);
            let eh_sel = t.vreg(Gpr64);
            let lval = t.vreg(Gpr64);
            t.inst(lpad, vec![Def(eh_ptr, Fixed(P(0))), Def(eh_sel, Fixed(P(1)))]);
            t.inst(
                lpad,
                vec![Use(eh_ptr, AnyReg), Use(eh_sel, AnyReg), Use(x, AnyReg), Def(lval, AnyReg)],
            );
            t.inst(lpad, vec![]);

            t.edge(entry, normal);
            t.edge(entry, lpad);
            t.edge(normal, merge);
            t.edge(lpad, merge);

            let out_v = t.vreg(Gpr64);
            t.phi(merge, out_v, &[nval, lval]);
            t.inst(merge, vec![Use(out_v, Fixed(P(0)))]);

            let f = t.finish();
            run_o0(&f, &env);
        }
    }

    #[test]
    fn o0_aliased_vec128_and_vec256() {
        let env = test_env_aliased();
        let clob = caller_saved_set(&env);
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let b1 = t.block(0);

        let v128: Vec<VReg> = (0..6).map(|_| t.vreg(Vec128)).collect();
        let v256: Vec<VReg> = (0..6).map(|_| t.vreg(Vec256)).collect();
        for &v in &v128 {
            t.inst(b0, vec![Def(v, AnyReg)]);
        }
        for &v in &v256 {
            t.inst(b0, vec![Def(v, AnyReg)]);
        }
        t.inst(b0, vec![Use(v128[0], Fixed(P(16))), Use(v256[0], Fixed(P(25)))]);
        t.inst(b0, vec![Use(v128[0], Fixed(P(17))), Use(v256[0], Fixed(P(24)))]);
        let r = t.vreg(Vec256);
        t.call(b0, vec![Use(v256[1], Fixed(P(24))), Def(r, Fixed(P(24))), CallClobberSet(clob)]);
        t.inst(b0, vec![]);
        t.edge(b0, b1);
        for (&a, &b) in v128.iter().zip(&v256) {
            t.inst(b1, vec![Use(a, AnyReg), Use(b, AnyReg)]);
        }
        t.inst(b1, vec![Use(r, Fixed(P(24)))]);
        let f = t.finish();
        run_o0(&f, &env);
    }

    #[test]
    fn o0_high_pressure_over_64_live_vregs() {
        for env in all_envs() {
            let clob = caller_saved_set(&env);
            let mut t = TFunc::new();
            let b0 = t.block(0);
            let b1 = t.block(1);
            let b2 = t.block(1);
            let b3 = t.block(0);

            let vs: Vec<VReg> = (0..80)
                .map(|k| {
                    let class = if k % 4 == 0 { Vec128 } else { Gpr64 };
                    if k % 9 == 0 {
                        t.remat_vreg(class, RematKind::ConstInt(k as u64))
                    } else {
                        t.vreg(class)
                    }
                })
                .collect();
            for &v in &vs {
                t.inst(b0, vec![Def(v, AnyReg)]);
            }
            t.inst(b0, vec![]);
            t.edge(b0, b1);
            t.edge(b1, b2);
            t.edge(b1, b3);
            t.edge(b2, b1);

            let acc = t.vreg(Gpr64);
            let acc2 = t.vreg(Gpr64);
            t.phi(b1, acc, &[vs[1], acc2]);
            let r = t.vreg(Gpr64);
            t.call(
                b1,
                vec![Use(acc, Fixed(P(0))), Def(r, Fixed(P(0))), CallClobberSet(clob)],
            );
            t.inst(b1, vec![Use(r, AnyReg), Use(vs[2], AnyReg)]);

            t.inst(b2, vec![Use(acc, AnyReg), Use(vs[3], AnyReg), Def(acc2, Tied(0))]);
            t.inst(b2, vec![]);

            for c in vs.chunks(4) {
                t.inst(b3, c.iter().map(|&v| Use(v, AnyReg)).collect());
            }
            t.inst(b3, vec![Use(acc, Fixed(P(0)))]);
            let f = t.finish();
            run_o0(&f, &env);
        }
    }

    fn build_500_vreg_benchmark_func(env: &MachineEnv) -> TestFunc {
        let clob = caller_saved_set(env);
        let mut t = TFunc::new();
        let nblocks = 25usize;
        let blocks: Vec<_> = (0..nblocks).map(|bi| t.block(u32::from(bi % 5 == 2))).collect();
        let mut live_pool: Vec<VReg> = Vec::with_capacity(500);

        // Define 40 cross-block live values in entry block.
        for k in 0..40 {
            let v = t.vreg(if k % 5 == 0 { Vec128 } else { Gpr64 });
            t.inst(blocks[0], vec![Def(v, AnyReg)]);
            live_pool.push(v);
        }
        t.inst(blocks[0], vec![]);

        // Chain blocks with phis, local chains (~18 vregs/block -> >500 total vregs), and calls.
        let mut prev_carry = live_pool[1];
        for bi in 1..nblocks {
            t.edge(blocks[bi - 1], blocks[bi]);
            let phi_v = t.vreg(Gpr64);
            t.phi(blocks[bi], phi_v, &[prev_carry]);
            let mut cur = phi_v;
            for step in 0..18 {
                let nxt = t.vreg(Gpr64);
                let cross = live_pool[(bi * 7 + step) % live_pool.len()];
                if t.class_of(cross) == Gpr64 {
                    t.inst(blocks[bi], vec![Use(cur, AnyReg), Use(cross, AnyReg), Def(nxt, AnyReg)]);
                } else {
                    let vn = t.vreg(Vec128);
                    t.inst(blocks[bi], vec![Use(cross, AnyReg), Def(vn, AnyReg)]);
                    t.inst(blocks[bi], vec![Use(cur, AnyReg), Def(nxt, AnyReg)]);
                    t.inst(blocks[bi], vec![Use(vn, AnyReg)]);
                }
                if step == 9 {
                    let ret = t.vreg(Gpr64);
                    t.call(
                        blocks[bi],
                        vec![Use(nxt, Fixed(P(0))), Def(ret, Fixed(P(0))), CallClobberSet(clob)],
                    );
                    cur = ret;
                } else {
                    cur = nxt;
                }
            }
            prev_carry = cur;
            if bi + 1 < nblocks {
                t.inst(blocks[bi], vec![]);
            } else {
                for chunk in live_pool.chunks(4) {
                    t.inst(blocks[bi], chunk.iter().map(|&v| Use(v, AnyReg)).collect());
                }
                t.inst(blocks[bi], vec![Use(prev_carry, Fixed(P(0)))]);
            }
        }
        let f = t.finish();
        assert!(f.num_vregs() >= 500, "expected >= 500 vregs, got {}", f.num_vregs());
        f
    }

    #[test]
    fn o0_benchmark_500_vregs_faster_than_full() {
        let env = test_env();
        let f = build_500_vreg_benchmark_func(&env);

        // First verify both allocators pass strict verification.
        let mut out_o0 = AllocOutput::default();
        let mut out_full = AllocOutput::default();
        let opts_o0_verify = RegallocOptions {
            fast_path: false,
            fast_o0: true,
            verify: true,
            validate_input: true,
        };
        let opts_full_verify = RegallocOptions {
            fast_path: false,
            fast_o0: false,
            verify: true,
            validate_input: true,
        };
        allocate_into(&f, &env, &opts_o0_verify, &mut out_o0).unwrap();
        allocate_into(&f, &env, &opts_full_verify, &mut out_full).unwrap();
        assert!(out_o0.stats.fast_path);

        // Measure pure allocation time (without verifier) across multiple iterations.
        let iters = 20;
        let t0 = Instant::now();
        for _ in 0..iters {
            assert!(super::try_allocate(&f, &env, false, &mut out_o0));
        }
        let o0_dur = t0.elapsed();

        let t1 = Instant::now();
        for _ in 0..iters {
            crate::allocate_full(&f, &env, &mut out_full).unwrap();
        }
        let full_dur = t1.elapsed();

        eprintln!(
            "500-vreg ({} vregs, {} insts) x{iters}: fast_o0={:?}, full={:?}, speedup={:.2}x",
            f.num_vregs(),
            f.num_insts(),
            o0_dur,
            full_dur,
            full_dur.as_secs_f64() / o0_dur.as_secs_f64().max(1e-9),
        );
        assert!(
            o0_dur < full_dur,
            "expected fast_o0 ({o0_dur:?}) to be faster than full allocator ({full_dur:?})"
        );
    }

    #[test]
    fn o0_rematerializes_const_frame_and_sym_without_home_slots() {
        for env in all_envs() {
            let clob = caller_saved_set(&env);
            let mut t = TFunc::new();
            let b0 = t.block(0);
            let b1 = t.block(0);
            let b_else = t.block(0);
            let b2 = t.block(0);

            let c_int = t.remat_vreg(Gpr64, RematKind::ConstInt(0x1234_5678_9abc));
            let s_addr = t.remat_vreg(Gpr64, RematKind::StackSlotAddr(0));
            let g_addr = t.remat_vreg(Gpr64, RematKind::GlobalAddr(0));
            let cond = t.vreg(Gpr64);

            t.inst(b0, vec![Def(c_int, AnyReg)]);
            t.inst(b0, vec![Def(s_addr, AnyReg)]);
            t.inst(b0, vec![Def(g_addr, AnyReg)]);
            t.inst(b0, vec![Def(cond, AnyReg)]);
            t.inst(b0, vec![Use(cond, AnyReg)]);

            t.edge(b0, b1);
            t.edge(b0, b_else);
            t.edge(b1, b2);
            t.edge(b_else, b2);

            t.inst(b_else, vec![]);

            // Use all three remat values in b1 across a call (which clobbers caller-saved regs).
            let r_call = t.vreg(Gpr64);
            t.call(
                b1,
                vec![
                    Use(s_addr, Fixed(P(0))),
                    Use(g_addr, Fixed(P(1))),
                    Def(r_call, Fixed(P(0))),
                    CallClobberSet(clob),
                ],
            );
            t.inst(b1, vec![Use(c_int, AnyReg), Use(s_addr, AnyReg), Use(g_addr, AnyReg)]);
            t.inst(b1, vec![]);

            // Also pass a remat vreg as a phi input into b2!
            let phi_v = t.vreg(Gpr64);
            t.phi(b2, phi_v, &[r_call, c_int]);
            t.inst(
                b2,
                vec![
                    Use(phi_v, Fixed(P(0))),
                    Use(c_int, AnyReg),
                    Use(s_addr, AnyReg),
                    Use(g_addr, AnyReg),
                ],
            );

            let f = t.finish();
            let out = run_o0(&f, &env);

            // Remat vregs must NOT allocate home spill slots or emit bb0 DefSpill edits.
            // Only `phi_v` and `r_call` are non-remat cross-block vregs (at most 2 slots).
            assert!(
                out.spill_slots.slots.len() <= 2,
                "expected remat vregs not to consume home slots, got {} slots: {:?}",
                out.spill_slots.slots.len(),
                out.spill_slots.slots
            );
            let b0_range = f.block_insts(b0);
            let b0_spills = out
                .edits
                .iter()
                .filter(|pe| {
                    pe.point.inst().0 >= b0_range.start.0
                        && pe.point.inst().0 < b0_range.end.0
                        && matches!(pe.edit, super::Edit::Spill { .. })
                })
                .count();
            assert_eq!(b0_spills, 0, "bb0 must emit zero spills for rematerializable vregs");
            let remat_edits = out
                .edits
                .iter()
                .filter(|pe| matches!(pe.edit, super::Edit::Remat { .. }))
                .count();
            assert!(
                remat_edits >= 3,
                "expected Remat edits for ConstInt/StackSlotAddr/GlobalAddr, got {remat_edits}"
            );
        }
    }

    #[test]
    fn o0_reuses_home_slots_for_disjoint_cross_block_lifetimes() {
        for env in all_envs() {
            let mut t = TFunc::new();
            // 10 sequential blocks, each defining 4 cross-block GPRs consumed only in the next block,
            // followed by a 2-block loop to ensure loop-carried values do not alias prematurely.
            let n_chain = 10usize;
            let chain: Vec<_> = (0..n_chain).map(|_| t.block(0)).collect();
            let loop_hdr = t.block(1);
            let loop_body = t.block(1);
            let exit = t.block(0);

            let mut prev_vals: Vec<VReg> = Vec::new();
            for bi in 0..n_chain {
                let mut cur_vals = Vec::new();
                for k in 0..4 {
                    let v = t.vreg(Gpr64);
                    if prev_vals.is_empty() {
                        t.inst(chain[bi], vec![Def(v, AnyReg)]);
                    } else {
                        t.inst(chain[bi], vec![Use(prev_vals[k], AnyReg), Def(v, AnyReg)]);
                    }
                    cur_vals.push(v);
                }
                t.inst(chain[bi], vec![]);
                if bi + 1 < n_chain {
                    t.edge(chain[bi], chain[bi + 1]);
                } else {
                    t.edge(chain[bi], loop_hdr);
                }
                prev_vals = cur_vals;
            }

            t.edge(loop_hdr, loop_body);
            t.edge(loop_hdr, exit);
            t.edge(loop_body, loop_hdr);

            let acc = t.vreg(Gpr64);
            let acc_next = t.vreg(Gpr64);
            t.phi(loop_hdr, acc, &[prev_vals[0], acc_next]);
            let cond = t.vreg(Gpr64);
            t.inst(
                loop_hdr,
                vec![Use(acc, AnyReg), Use(prev_vals[1], AnyReg), Def(cond, AnyReg)],
            );
            t.inst(loop_hdr, vec![Use(cond, AnyReg)]);

            t.inst(
                loop_body,
                vec![Use(acc, AnyReg), Use(prev_vals[2], AnyReg), Def(acc_next, AnyReg)],
            );
            t.inst(loop_body, vec![]);

            t.inst(
                exit,
                vec![Use(acc, Fixed(P(0))), Use(prev_vals[3], AnyReg)],
            );

            let f = t.finish();
            let out = run_o0(&f, &env);
            // Without reuse, 10*4 + 2 = 42 cross-block vregs would allocate 42 home slots.
            // With O(N) interval reuse, at most ~10 slots are live at any block boundary.
            assert!(
                out.spill_slots.slots.len() <= 12,
                "expected disjoint cross-block vregs to reuse home slots (got {} slots)",
                out.spill_slots.slots.len()
            );
        }
    }

    #[test]
    fn o0_scratch_reuse_is_bit_identical_with_zero_state_leakage() {
        let env = test_env();
        let big = build_500_vreg_benchmark_func(&env);

        // Build a tiny function and an invalid/soft-fail function (0 blocks).
        let mut t_small = TFunc::new();
        let b0 = t_small.block(0);
        let b1 = t_small.block(0);
        let x = t_small.vreg(Gpr64);
        let y = t_small.vreg(Gpr64);
        t_small.inst(b0, vec![Def(x, AnyReg)]);
        t_small.inst(b0, vec![]);
        t_small.edge(b0, b1);
        t_small.inst(b1, vec![Use(x, AnyReg), Def(y, Fixed(P(0)))]);
        t_small.inst(b1, vec![Use(y, Fixed(P(0)))]);
        let small = t_small.finish();

        // Expected outputs with fresh scratch per call.
        let mut expected_big = AllocOutput::default();
        let mut expected_small = AllocOutput::default();
        assert!(super::run_with_scratch(&big, &env, true, &mut super::O0Scratch::new(), &mut expected_big));
        assert!(super::run_with_scratch(&small, &env, true, &mut super::O0Scratch::new(), &mut expected_small));

        // Reuse ONE O0Scratch across big -> small -> big -> small (with verify).
        let mut scratch = super::O0Scratch::new();
        let mut out = AllocOutput::default();
        let prepared = crate::PreparedEnv::new(env.clone()).unwrap();
        let opts = RegallocOptions {
            fast_path: false,
            fast_o0: true,
            verify: true,
            validate_input: true,
        };
        for _ in 0..3 {
            crate::allocate_into_prepared_with_scratch(&big, &prepared, &opts, &mut scratch, &mut out).unwrap();
            assert_eq!(out, expected_big);
            crate::allocate_into_prepared_with_scratch(&small, &prepared, &opts, &mut scratch, &mut out).unwrap();
            assert_eq!(out, expected_small);
        }
    }
}
