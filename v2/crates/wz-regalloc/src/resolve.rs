//! Turns bundle assignments into the [`AllocOutput`]: per-operand registers, ordered
//! edit groups, block-entry locations, and the packed spill-slot table.
//!
//! Spill discipline: a value with any stack fragment is stored to its group's slot
//! exactly once, right after its definition (or at the block head / on the incoming
//! edges for phi destinations). The slot then stays valid for the value's whole
//! lifetime (SSA), so register-to-stack transitions need no store and every
//! stack-to-register transition is a plain reload.

use crate::alloc::{Allocator, BState};
use crate::analysis::{Analysis, NONE, OpPlan};
use crate::env::EnvInfo;
use crate::error::RegallocError;
use crate::output::{AllocOutput, Edit, EditPhase, PlacedEdit, SpillSlotDesc};
use crate::parallel_move::{self, MLoc, MSrc, MoveCtx, PMove};
use crate::spill_pack::{self, PackItem};
use crate::types::{InstPoint, Loc, PReg, PRegSet, RegClass, SpillSlot, VReg};
use crate::MachineEnv;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Piece {
    from: u32,
    to: u32,
    loc: Loc,
}

struct SlotInfo {
    class: RegClass,
    lo: u32,
    hi: u32,
}

struct Resolver<'a> {
    a: &'a Analysis,
    al: &'a Allocator<'a>,
    info: &'a EnvInfo,
    pieces: Vec<Vec<Piece>>,
    vslot: Vec<u32>,
    lazy_spill: Vec<bool>,
    slots: Vec<SlotInfo>,
    emergency: [[u32; 2]; RegClass::COUNT],
    edits: Vec<PlacedEdit>,
    scratch_edits: Vec<Edit>,
}

struct Ctx<'r, 'a> {
    r: &'r mut Resolver<'a>,
    from: u32,
    to: u32,
}

impl MoveCtx for Ctx<'_, '_> {
    fn free_reg(&mut self, class: RegClass, exclude: &PRegSet) -> Option<PReg> {
        self.r.al.free_regs(class, self.from, self.to, exclude).first().copied()
    }
    fn emergency_slot(&mut self, class: RegClass, idx: usize) -> SpillSlot {
        let e = &mut self.r.emergency[class.index()][idx];
        if *e == NONE {
            *e = self.r.slots.len() as u32;
            self.r.slots.push(SlotInfo {
                class,
                lo: 0,
                hi: u32::MAX,
            });
        }
        SpillSlot(*e)
    }
    fn victim_reg(&self, class: RegClass) -> PReg {
        let c = class.index();
        self.r.info.caller[c].first().or(self.r.info.callee[c].first()).copied().unwrap_or(PReg(0))
    }
    fn alias_mask(&self, p: PReg) -> PRegSet {
        self.r.info.alias_masks[p.index()]
    }
}

impl<'a> Resolver<'a> {
    fn loc(&self, v: VReg, pt: u32) -> Option<Loc> {
        let ps = &self.pieces[v.index()];
        let i = ps.partition_point(|p| p.to <= pt);
        ps.get(i).filter(|p| p.from <= pt).map(|p| p.loc)
    }

    fn reg_at(&self, v: VReg, pt: u32) -> Result<PReg, RegallocError> {
        match self.loc(v, pt) {
            Some(Loc::Reg(r)) => Ok(r),
            other => Err(RegallocError::Internal(format!(
                "{v} not in a register at point {pt} (found {other:?})"
            ))),
        }
    }

    fn src(&self, v: VReg, l: Loc) -> MSrc {
        match l {
            Loc::Reg(r) => MSrc::Loc(MLoc::Reg(r)),
            Loc::Stack(s) => MSrc::Loc(MLoc::Slot(s)),
            Loc::Remat => MSrc::Remat(self.a.vregs[v.index()].remat.expect("remat piece without RematKind"), v),
        }
    }

    fn class(&self, v: VReg) -> RegClass {
        self.a.vregs[v.index()].class.unwrap_or(RegClass::Gpr64)
    }

    /// Sequentializes `moves` and appends them at `(point, phase)`. `[from, to)` is the
    /// point window used to find free temporaries.
    fn emit_group(&mut self, moves: &[PMove], point: u32, phase: EditPhase, from: u32, to: u32) {
        if moves.is_empty() {
            return;
        }
        let mut out = std::mem::take(&mut self.scratch_edits);
        out.clear();
        {
            let mut ctx = Ctx { r: self, from, to };
            parallel_move::resolve(moves, &mut ctx, &mut out);
        }
        self.push_edits(&out, point, phase);
        self.scratch_edits = out;
    }

    fn push_edits(&mut self, edits: &[Edit], point: u32, phase: EditPhase) {
        let base = self
            .edits
            .iter()
            .rev()
            .take_while(|e| e.point.0 == point && e.phase() == phase)
            .count() as u32;
        for (k, &edit) in edits.iter().enumerate() {
            let slot = match edit {
                Edit::Spill { slot, .. } | Edit::Reload { slot, .. } => Some(slot),
                _ => None,
            };
            if let Some(s) = slot {
                let si = &mut self.slots[s.index()];
                si.lo = si.lo.min(point);
                si.hi = si.hi.max(point + 1);
            }
            self.edits.push(PlacedEdit {
                point: InstPoint(point),
                order: PlacedEdit::order_key(phase, base + k as u32),
                edit,
            });
        }
    }

    /// Moves along edge `pred -> succ` (`k` = pred index of `pred` in `succ`).
    fn edge_moves(&self, pred: usize, succ: usize, k: usize) -> Vec<PMove> {
        self.edge_moves_from(self.a.block_end_pt(pred) - 1, succ, k)
    }

    /// Moves from explicit source point `pend` into `succ` (`k` = pred index into `succ`).
    fn edge_moves_from(&self, pend: u32, succ: usize, k: usize) -> Vec<PMove> {
        let a = self.a;
        let sstart = a.block_start_pt(succ);
        let mut moves = Vec::new();
        for v in a.liveness.live_in_vregs(crate::types::Block(succ as u32)) {
            let (Some(from), Some(to)) = (self.loc(v, pend), self.loc(v, sstart)) else {
                continue;
            };
            if from == to {
                continue;
            }
            match to {
                Loc::Reg(r) => {
                    moves.push(PMove {
                        src: self.src(v, from),
                        dst: MLoc::Reg(r),
                        class: self.class(v),
                    });
                }
                Loc::Stack(s) if self.lazy_spill[v.index()] && matches!(from, Loc::Reg(_)) => {
                    moves.push(PMove {
                        src: self.src(v, from),
                        dst: MLoc::Slot(s),
                        class: self.class(v),
                    });
                }
                _ => {}
            }
        }
        for &(d, u) in &a.phi_edges[succ][k] {
            let (Some(from), Some(to)) = (self.loc(u, pend), self.loc(d, sstart)) else {
                continue;
            };
            let dst = match to {
                Loc::Reg(r) => MLoc::Reg(r),
                Loc::Stack(s) => MLoc::Slot(s),
                Loc::Remat => continue,
            };
            if from != to {
                moves.push(PMove {
                    src: self.src(u, from),
                    dst,
                    class: self.class(d),
                });
            }
        }
        moves
    }

    fn spill_if_needed(&self, v: VReg, pt: u32, moves: &mut Vec<PMove>) {
        if self.lazy_spill[v.index()] {
            return;
        }
        let s = self.vslot[v.index()];
        if s != NONE
            && let Some(Loc::Reg(r)) = self.loc(v, pt)
        {
            moves.push(PMove {
                src: MSrc::Loc(MLoc::Reg(r)),
                dst: MLoc::Slot(SpillSlot(s)),
                class: self.class(v),
            });
        }
    }
}

pub(crate) fn resolve(
    env: &MachineEnv,
    info: &EnvInfo,
    a: &Analysis,
    al: &Allocator<'_>,
    fast_o0: bool,
    out: &mut AllocOutput,
) -> Result<(), RegallocError> {
    let nv = a.vregs.len();
    let nb = a.block_insts.len();
    let ni = a.block_of_inst.len();

    // ---- Pieces and spill slots. ----
    let mut pieces: Vec<Vec<Piece>> = vec![Vec::new(); nv];
    let mut group_slot = vec![NONE; al.num_groups as usize];
    let mut slots: Vec<SlotInfo> = Vec::new();
    for b in &al.bundles {
        let reg = match b.state {
            BState::Reg(p) => Some(p),
            BState::Spilled => None,
            BState::Dead => continue,
            BState::Unassigned => return Err(RegallocError::Internal("unassigned bundle".into())),
        };
        for r in &b.ranges {
            let loc = match reg {
                Some(p) => Loc::Reg(p),
                None if a.vregs[r.vreg as usize].remat.is_some() => Loc::Remat,
                None => {
                    let g = b.group as usize;
                    if group_slot[g] == NONE {
                        group_slot[g] = slots.len() as u32;
                        slots.push(SlotInfo {
                            class: b.class,
                            lo: u32::MAX,
                            hi: 0,
                        });
                    }
                    Loc::Stack(SpillSlot(group_slot[g]))
                }
            };
            pieces[r.vreg as usize].push(Piece {
                from: r.from,
                to: r.to,
                loc,
            });
        }
    }
    let mut vslot = vec![NONE; nv];
    for (v, ps) in pieces.iter_mut().enumerate() {
        ps.sort_unstable_by_key(|p| p.from);
        // Tiling check: pieces cover exactly the vreg's live ranges.
        let total: u32 = ps.iter().map(|p| p.to - p.from).sum();
        let want: u32 = a.vregs[v].ranges.iter().map(|r| r.len()).sum();
        if total != want || ps.windows(2).any(|w| w[0].to > w[1].from) {
            return Err(RegallocError::Internal(format!("pieces of v{v} do not tile its live range")));
        }
        if let Some(s) = ps.iter().find_map(|p| match p.loc {
            Loc::Stack(s) => Some(s.0),
            _ => None,
        }) {
            vslot[v] = s;
            let si = &mut slots[s as usize];
            let r = &a.vregs[v].ranges;
            si.lo = si.lo.min(r[0].from);
            si.hi = si.hi.max(r[r.len() - 1].to);
        }
    }

    let loc_of = |v: usize, pt: u32| -> Option<Loc> {
        let ps = &pieces[v];
        let i = ps.partition_point(|p| p.to <= pt);
        ps.get(i).filter(|p| p.from <= pt).map(|p| p.loc)
    };
    let mut lazy_spill = vec![false; nv];
    for v in 0..nv {
        if vslot[v] == NONE || pieces[v].is_empty() || !matches!(pieces[v][0].loc, Loc::Reg(_)) {
            continue;
        }
        let def_b = a.block_of_point(pieces[v][0].from);
        let def_depth = a.depth[def_b];
        if def_depth == 0 {
            // For depth-0 definitions, enable `lazy_spill` only when:
            // (a) every `Loc::Stack` piece lies in non-entry blocks outside `def_b`, and
            // (b) there is exactly one spill-insertion site (at depth 0, non-critical edge,
            //     or even intra-block point), so `STR [sp]` is never duplicated while hot
            //     entry/early-exit paths skip the store.
            let mut valid = true;
            let mut spill_sites = 0usize;
            for (pi, p) in pieces[v].iter().enumerate() {
                if !matches!(p.loc, Loc::Stack(_)) || p.from >= p.to {
                    continue;
                }
                let b_start = a.block_of_point(p.from);
                let b_end = a.block_of_point(p.to.saturating_sub(1));
                for b in b_start..=b_end {
                    if b == 0 || b == def_b {
                        valid = false;
                        break;
                    }
                    if b == b_start && p.from > a.block_start_pt(b) {
                        if pi == 0
                            || pieces[v][pi - 1].to != p.from
                            || !matches!(pieces[v][pi - 1].loc, Loc::Reg(_))
                            || p.from % 2 != 0
                            || a.depth[b] != 0
                        {
                            valid = false;
                            break;
                        }
                        spill_sites += 1;
                    } else {
                        if !a.liveness.live_in[b].contains(v) || a.preds[b].is_empty() {
                            valid = false;
                            break;
                        }
                        for &pred in &a.preds[b] {
                            let pred_i = pred as usize;
                            let pend = a.block_end_pt(pred_i) - 1;
                            match loc_of(v, pend) {
                                Some(Loc::Reg(_)) => {
                                    // Reject critical edges (no EdgeIn/EdgeOut insertion site).
                                    if a.preds[b].len() > 1 && a.succs[pred_i].len() > 1 {
                                        valid = false;
                                        break;
                                    }
                                    // Keep the inserted store outside loops.
                                    if a.depth[pred_i] != 0
                                        && !(a.preds[b].len() == 1 && a.depth[b] == 0)
                                    {
                                        valid = false;
                                        break;
                                    }
                                    spill_sites += 1;
                                }
                                Some(Loc::Stack(_)) => {}
                                _ => {
                                    valid = false;
                                    break;
                                }
                            }
                        }
                    }
                    if !valid || spill_sites > 1 {
                        valid = false;
                        break;
                    }
                }
                if !valid {
                    break;
                }
            }
            if valid && spill_sites == 1 {
                lazy_spill[v] = true;
            }
            continue;
        }
        let mut all_stack_colder = true;
        for p in &pieces[v] {
            if !matches!(p.loc, Loc::Stack(_)) {
                continue;
            }
            let mut b = a.block_of_point(p.from);
            let end_b = a.block_of_point(p.to.saturating_sub(1));
            while b <= end_b {
                if a.depth[b] >= def_depth {
                    all_stack_colder = false;
                    break;
                }
                b += 1;
            }
            if !all_stack_colder {
                break;
            }
        }
        if !all_stack_colder {
            continue;
        }
        // Require every intra-block `Reg -> Stack` split to land at an even instruction point.
        let valid_intra = pieces[v].windows(2).all(|w| {
            let (p1, p2) = (w[0], w[1]);
            if p1.to != p2.from
                || !matches!(p1.loc, Loc::Reg(_))
                || !matches!(p2.loc, Loc::Stack(_))
                || a.block_start_pt(a.block_of_point(p2.from)) == p2.from
            {
                return true;
            }
            p2.from % 2 == 0
        });
        if valid_intra {
            lazy_spill[v] = true;
        }
    }

    let mut rs = Resolver {
        a,
        al,
        info,
        pieces,
        vslot,
        lazy_spill,
        slots,
        emergency: [[NONE; 2]; RegClass::COUNT],
        edits: Vec::new(),
        scratch_edits: Vec::new(),
    };

    // ---- Intra-block transitions, sorted by point. ----
    let mut transitions: Vec<(u32, VReg, Loc, Loc)> = Vec::new();
    for (v, vpieces) in rs.pieces.iter().enumerate().take(nv) {
        for w in vpieces.windows(2) {
            let (p1, p2) = (w[0], w[1]);
            if p1.to != p2.from || p1.loc == p2.loc || a.block_start_pt(a.block_of_point(p2.from)) == p2.from {
                continue;
            }
            let emit_transition = match p2.loc {
                Loc::Reg(_) => true,
                Loc::Stack(_) => rs.lazy_spill[v] && matches!(p1.loc, Loc::Reg(_)),
                Loc::Remat => false,
            };
            if emit_transition {
                if p2.from % 2 != 0 {
                    return Err(RegallocError::Internal(format!("v{v}: register transition at odd point {}", p2.from)));
                }
                transitions.push((p2.from, VReg(v as u32), p1.loc, p2.loc));
            }
        }
    }
    transitions.sort_unstable();
    let mut tcur = 0;

    // ---- Operand allocations. ----
    out.inst_op_start.clear();
    out.allocs.clear();
    for i in 0..ni as u32 {
        out.inst_op_start.push(out.allocs.len() as u32);
        let plans = a.plans_of(i);
        for plan in plans {
            let r = match *plan {
                OpPlan::UseReg(v) => rs.reg_at(v, 2 * i)?,
                OpPlan::UseFixed(_, p) | OpPlan::DefFixed(_, p) | OpPlan::EcFixed(_, p) => p,
                OpPlan::UseTiedCopy(_, d) => match plans[d as usize] {
                    OpPlan::DefTiedNc(dv) => rs.reg_at(dv, 2 * i + 1)?,
                    _ => return Err(RegallocError::Internal("tied copy without tied def".into())),
                },
                OpPlan::DefReg(v) | OpPlan::DefTiedNc(v) => rs.reg_at(v, 2 * i + 1)?,
                OpPlan::EcReg(v) => rs.reg_at(v, 2 * i)?,
                OpPlan::Clobber => PReg::INVALID,
            };
            out.allocs.push(r);
        }
    }
    out.inst_op_start.push(out.allocs.len() as u32);

    // Identify pure single-predecessor, single-successor jump-only passthrough blocks where
    // `EdgeIn(pred -> bi)` and `EdgeOut(bi -> succ)` can be composed into a single direct move
    // group, eliminating intermediate reload+copy bounces.
    let mut passthrough = vec![false; nb];
    for (bi, is_passthrough) in passthrough.iter_mut().enumerate().take(nb).skip(1) {
        let (bs, be) = a.block_insts[bi];
        if be != bs + 1
            || a.preds[bi].len() != 1
            || a.succs[bi].len() != 1
            || !a.live_phis[bi].is_empty()
            || !a.plans_of(bs).is_empty()
        {
            continue;
        }
        let pred = a.preds[bi][0] as usize;
        let succ = a.succs[bi][0] as usize;
        if pred == bi || succ == bi || a.succs[pred].len() <= 1 {
            continue;
        }
        let pend = a.block_end_pt(pred) - 1;
        let bhead = a.block_start_pt(bi);
        let sstart = a.block_start_pt(succ);
        // Ensure every live-through register stays occupied in `bi` so `free_reg` at `bi`
        // cannot pick it as a cycle-breaking scratch register.
        let safe_regs = a
            .liveness
            .live_in_vregs(crate::types::Block(succ as u32))
            .all(|v| {
                match (rs.loc(v, pend), rs.loc(v, sstart)) {
                    (Some(Loc::Reg(r1)), Some(Loc::Reg(r2))) if r1 == r2 => {
                        rs.loc(v, bhead) == Some(Loc::Reg(r1))
                    }
                    _ => true,
                }
            });
        if safe_regs {
            *is_passthrough = true;
        }
    }

    // ---- Edits, in execution order. ----
    for (bi, &is_passthrough) in passthrough.iter().enumerate().take(nb) {
        let (bs, be) = a.block_insts[bi];
        let head = 2 * bs;
        let win_lo = head.saturating_sub(1);
        // Phase 0: edge into a single-predecessor block whose predecessor branches.
        if !is_passthrough && a.preds[bi].len() == 1 && a.succs[a.preds[bi][0] as usize].len() > 1 {
            let m = rs.edge_moves(a.preds[bi][0] as usize, bi, 0);
            rs.emit_group(&m, head, EditPhase::EdgeIn, win_lo, head + 1);
        }
        // Phase 1: phi destinations living in registers that also need their slot.
        let mut m = Vec::new();
        for &d in &a.live_phis[bi] {
            rs.spill_if_needed(d, head, &mut m);
        }
        rs.emit_group(&m, head, EditPhase::PhiSpill, win_lo, head + 1);

        for i in bs..be {
            let up = 2 * i;
            // Phase 2: transitions.
            let mut m = Vec::new();
            while tcur < transitions.len() && transitions[tcur].0 <= up {
                let (pt, v, from, to) = transitions[tcur];
                tcur += 1;
                if pt < up {
                    return Err(RegallocError::Internal("unplaced transition".into()));
                }
                let dst = match to {
                    Loc::Reg(r) => MLoc::Reg(r),
                    Loc::Stack(s) if rs.lazy_spill[v.index()] => MLoc::Slot(s),
                    _ => continue,
                };
                m.push(PMove {
                    src: rs.src(v, from),
                    dst,
                    class: rs.class(v),
                });
            }
            rs.emit_group(&m, up, EditPhase::Transition, up.saturating_sub(1), up + 1);
            // Phase 3: copies into fixed / tied input registers.
            let mut m: Vec<PMove> = Vec::new();
            let plans = a.plans_of(i);
            let allocs = &out.allocs[out.inst_op_start[i as usize] as usize..];
            for (k, plan) in plans.iter().enumerate() {
                let v = match *plan {
                    OpPlan::UseFixed(v, _) | OpPlan::UseTiedCopy(v, _) => v,
                    _ => continue,
                };
                let dst = MLoc::Reg(allocs[k]);
                let Some(from) = rs.loc(v, up) else {
                    return Err(RegallocError::Internal(format!("{v} not live at its use")));
                };
                let mv = PMove {
                    src: rs.src(v, from),
                    dst,
                    class: rs.class(v),
                };
                match m.iter().find(|x| x.dst == dst) {
                    Some(x) if *x == mv => {}
                    Some(_) => {
                        return Err(RegallocError::input(
                            None,
                            Some(crate::types::Inst(i)),
                            "two different values required in the same fixed register",
                        ));
                    }
                    None => m.push(mv),
                }
            }
            rs.emit_group(&m, up, EditPhase::OperandCopy, up.saturating_sub(1), up + 1);
            // Phase 4: edge out of a single-successor block (before its jump).
            if i == be - 1 && a.succs[bi].len() == 1 {
                let s = a.succs[bi][0] as usize;
                let k = a.preds[s].iter().position(|&p| p as usize == bi).unwrap_or(0);
                let m = if is_passthrough {
                    let pred = a.preds[bi][0] as usize;
                    rs.edge_moves_from(a.block_end_pt(pred) - 1, s, k)
                } else {
                    rs.edge_moves(bi, s, k)
                };
                rs.emit_group(&m, up, EditPhase::EdgeOut, up.saturating_sub(1), up + 2);
            }
            // Phase 5: copies out of fixed def registers.
            let dp = up + 1;
            let mut m = Vec::new();
            for plan in plans {
                if let OpPlan::DefFixed(v, p) | OpPlan::EcFixed(v, p) = *plan {
                    match rs.loc(v, dp) {
                        Some(Loc::Reg(r)) if r != p => m.push(PMove {
                            src: MSrc::Loc(MLoc::Reg(p)),
                            dst: MLoc::Reg(r),
                            class: rs.class(v),
                        }),
                        Some(Loc::Stack(s)) => m.push(PMove {
                            src: MSrc::Loc(MLoc::Reg(p)),
                            dst: MLoc::Slot(s),
                            class: rs.class(v),
                        }),
                        _ => {}
                    }
                }
            }
            rs.emit_group(&m, dp, EditPhase::DefCopy, dp, dp + 2);
            // Phase 6: store fresh definitions that need their slot.
            let mut m = Vec::new();
            for plan in plans {
                if let OpPlan::DefReg(v) | OpPlan::DefTiedNc(v) | OpPlan::DefFixed(v, _) | OpPlan::EcReg(v) | OpPlan::EcFixed(v, _) = *plan {
                    rs.spill_if_needed(v, dp, &mut m);
                }
            }
            rs.emit_group(&m, dp, EditPhase::DefSpill, dp, dp + 2);
        }
    }
    if tcur != transitions.len() {
        return Err(RegallocError::Internal("unplaced transitions at end".into()));
    }

    // ---- Block entry locations. ----
    out.block_entry_start.clear();
    out.block_entry_locs.clear();
    for (bi, &is_passthrough) in passthrough.iter().enumerate().take(nb) {
        out.block_entry_start.push(out.block_entry_locs.len() as u32);
        if bi == 0 {
            continue;
        }
        let head = if is_passthrough {
            a.block_end_pt(a.preds[bi][0] as usize) - 1
        } else {
            a.block_start_pt(bi)
        };
        for v in a.liveness.live_head[bi].iter() {
            let v = VReg(v as u32);
            let Some(l) = rs.loc(v, head) else {
                return Err(RegallocError::Internal(format!("{v} live-in without location")));
            };
            out.block_entry_locs.push((v, l));
            // The spill slot of a value stored at its (dominating) definition is valid
            // at every block entry where the value is live, except for phi
            // destinations of this very block (stored in the block's PhiSpill phase).
            let s = rs.vslot[v.index()];
            if s != NONE
                && !rs.lazy_spill[v.index()]
                && !matches!(l, Loc::Stack(_))
                && !a.live_phis[bi].contains(&v)
            {
                out.block_entry_locs.push((v, Loc::Stack(SpillSlot(s))));
            }
        }
    }
    out.block_entry_start.push(out.block_entry_locs.len() as u32);

    // ---- Spill-slot packing. ----
    let items: Vec<PackItem> = rs
        .slots
        .iter()
        .map(|s| PackItem {
            size: env.spill_size[s.class.index()],
            align: env.spill_align[s.class.index()],
            first: s.lo.min(s.hi),
            end: s.hi.max(s.lo.min(s.hi) + 1),
        })
        .collect();
    let (offs, frame, max_align) = if fast_o0 {
        spill_pack::pack_bump(&items, env.stack_align)
    } else {
        spill_pack::pack(&items, env.stack_align)
    };
    out.spill_slots.slots = rs
        .slots
        .iter()
        .zip(&items)
        .zip(&offs)
        .map(|((s, it), &off)| SpillSlotDesc {
            offset: off as i32,
            size: it.size,
            align: it.align,
            class: s.class,
        })
        .collect();
    out.spill_slots.frame_size = frame;
    out.spill_slots.max_align = max_align;

    rs.edits.sort_by_key(|e| (e.point, e.order));
    out.edits = std::mem::take(&mut rs.edits);
    Ok(())
}

/// Computes `clobbered_callee_saved` from the final operand allocations and edits.
pub(crate) fn clobbered_callee_saved<F: crate::MachineFunc>(f: &F, callee: PRegSet, out: &AllocOutput) -> PRegSet {
    let mut s = PRegSet::empty();
    for i in 0..f.num_insts() {
        let inst = crate::types::Inst(i as u32);
        for (op, &r) in f.operands(inst).iter().zip(out.inst_allocs(inst)) {
            if op.is_def() && callee.contains(r) {
                s.insert(r);
            }
        }
    }
    for e in &out.edits {
        if let Some(r) = e.edit.written_reg()
            && callee.contains(r)
        {
            s.insert(r);
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::ClassRegs;
    use crate::testing::{TFunc, caller_saved_set};
    use crate::types::Constraint::AnyReg;
    use crate::types::Operand::{CallClobberSet, Def, Use};
    use crate::types::RegClass::Gpr64;

    fn single_reg_env() -> MachineEnv {
        let mut env = MachineEnv::empty();
        env.classes[Gpr64.index()] = ClassRegs {
            preferred_caller_saved: vec![PReg(0)],
            non_preferred_callee_saved: Vec::new(),
            scratch: vec![PReg(8)],
        };
        env.reserved = PRegSet::empty().with(PReg(31));
        env
    }

    #[test]
    fn lazy_spill_def_depth_zero_single_cold_site_only() {
        let env = single_reg_env();
        let clob = caller_saved_set(&env);

        // Case 1: single cold branch spills `v` -> `Edit::Spill` moves out of entry `b0`
        // into `b2`'s `EdgeIn` (exactly 1 spill site total).
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let b1 = t.block(0);
        let b2 = t.block(0);
        let v = t.vreg(Gpr64);
        t.inst(b0, vec![Def(v, AnyReg)]); // i0
        t.inst(b0, vec![Use(v, AnyReg)]); // i1
        t.inst(b1, vec![Use(v, AnyReg)]); // i2 (hot path, no call)
        t.call(b2, vec![CallClobberSet(clob)]); // i3 (cold path call clobbers p0)
        t.inst(b2, vec![Use(v, AnyReg)]); // i4
        t.edge(b0, b1);
        t.edge(b0, b2);
        let f = t.finish();
        let out = crate::allocate(&f, &env).expect("single cold site allocate");
        crate::verify(&f, &env, &out).expect("single cold site verify");
        let spills: Vec<_> = out
            .edits
            .iter()
            .filter(|e| matches!(e.edit, Edit::Spill { .. }))
            .collect();
        assert_eq!(spills.len(), 1, "expected exactly 1 spill edit: {:?}", out.edits);
        assert_eq!(spills[0].point, InstPoint(6), "spill should move to b2 head: {:?}", out.edits);
        assert_eq!(spills[0].phase(), EditPhase::EdgeIn);

        // Case 2: two cold branches both require spilling `v` -> `lazy_spill` stays off so
        // `STR [sp]` is emitted once in `b0` (`DefSpill`) and never duplicated.
        let mut t2 = TFunc::new();
        let c0 = t2.block(0);
        let c1 = t2.block(0);
        let c2 = t2.block(0);
        let v2 = t2.vreg(Gpr64);
        t2.inst(c0, vec![Def(v2, AnyReg)]); // i0
        t2.inst(c0, vec![Use(v2, AnyReg)]); // i1
        t2.call(c1, vec![CallClobberSet(clob)]); // i2
        t2.inst(c1, vec![Use(v2, AnyReg)]); // i3
        t2.call(c2, vec![CallClobberSet(clob)]); // i4
        t2.inst(c2, vec![Use(v2, AnyReg)]); // i5
        t2.edge(c0, c1);
        t2.edge(c0, c2);
        let f2 = t2.finish();
        let out2 = crate::allocate(&f2, &env).expect("two cold sites allocate");
        crate::verify(&f2, &env, &out2).expect("two cold sites verify");
        let spills2: Vec<_> = out2
            .edits
            .iter()
            .filter(|e| matches!(e.edit, Edit::Spill { .. }))
            .collect();
        assert_eq!(spills2.len(), 1, "spill must never be duplicated: {:?}", out2.edits);
        assert_eq!(spills2[0].point, InstPoint(1), "spill must remain eager at def: {:?}", out2.edits);
        assert_eq!(spills2[0].phase(), EditPhase::DefSpill);
    }
}
