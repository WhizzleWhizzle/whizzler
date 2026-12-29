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
use crate::spill_sites;
use crate::types::{InstPoint, Loc, PReg, PRegSet, RegClass, SpillSlot, VReg};
use crate::MachineEnv;

fn is_def_plan(plan: OpPlan) -> bool {
    matches!(
        plan,
        OpPlan::DefReg(_)
            | OpPlan::DefTiedNc(_)
            | OpPlan::DefFixed(..)
            | OpPlan::EcReg(_)
            | OpPlan::EcFixed(..)
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Piece {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) loc: Loc,
}

struct SlotInfo {
    class: RegClass,
    lo: u32,
    hi: u32,
}

struct Resolver<'a> {
    env: &'a MachineEnv,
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
    fn victim_save(&self, reg: PReg, default: RegClass) -> (PReg, RegClass) {
        crate::env::victim_save_for(
            self.r.env,
            &self.r.info.alias_masks,
            self.r.info.has_aliases,
            reg,
            default,
        )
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
                    let src = match a.vregs[v.index()].remat {
                        Some(kind @ crate::types::RematKind::ConstInt(c))
                            if c <= 0xffff || (!c) <= 0xffff =>
                        {
                            MSrc::Remat(kind, v)
                        }
                        _ => self.src(v, from),
                    };
                    moves.push(PMove {
                        src,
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
                let src = match (to, a.vregs[u.index()].remat) {
                    (Loc::Reg(_), Some(kind @ crate::types::RematKind::ConstInt(c)))
                        if self.class(u) == self.class(d) && (c <= 0xffff || (!c) <= 0xffff) =>
                    {
                        MSrc::Remat(kind, u)
                    }
                    _ => self.src(u, from),
                };
                moves.push(PMove {
                    src,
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
            // (b) there is one spill-insertion site (at depth 0, non-critical edge, or even
            //     intra-block point), or several that together run less often than the
            //     definition, so hot entry/early-exit paths skip the store.
            let mut valid = true;
            let mut spill_sites = 0usize;
            let mut stores = 0.0f64;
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
                        stores += a.runs[b];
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
                                    stores += a.runs[pred_i].min(a.runs[b]);
                                }
                                Some(Loc::Stack(_)) => {}
                                _ => {
                                    valid = false;
                                    break;
                                }
                            }
                        }
                    }
                    if !valid || (spill_sites > 1 && stores >= a.runs[def_b]) {
                        valid = false;
                        break;
                    }
                }
                if !valid {
                    break;
                }
            }
            if valid && spill_sites > 0 {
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

    if !fast_o0 {
        demote_dead_reg_islands(a, &mut pieces, &mut vslot, &lazy_spill, &mut slots);
    }
    let sunk = if fast_o0 {
        Vec::new()
    } else {
        spill_sites::sink_spills(a, &pieces, &vslot, &mut lazy_spill)
    };

    let mut rs = Resolver {
        env,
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
        let pred_term = a.block_insts[pred].1 - 1;
        if a.plans_of(pred_term).iter().any(|&p| is_def_plan(p)) {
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
            let pred = a.preds[bi][0] as usize;
            let term = a.block_insts[pred].1 - 1;
            let term_plans = a.plans_of(term);
            if term_plans.iter().any(|&p| is_def_plan(p)) {
                let dp = 2 * term + 1;
                let needed = |v: VReg| -> bool {
                    a.liveness.live_in[bi].contains(v.index())
                        || a.phi_edges[bi][0].iter().any(|&(_, u)| u == v)
                };
                let mut def_copy = Vec::new();
                for plan in term_plans {
                    if let OpPlan::DefFixed(v, p) | OpPlan::EcFixed(v, p) = *plan
                        && needed(v)
                    {
                        match rs.loc(v, dp) {
                            Some(Loc::Reg(r)) if r != p => def_copy.push(PMove {
                                src: MSrc::Loc(MLoc::Reg(p)),
                                dst: MLoc::Reg(r),
                                class: rs.class(v),
                            }),
                            Some(Loc::Stack(s)) => def_copy.push(PMove {
                                src: MSrc::Loc(MLoc::Reg(p)),
                                dst: MLoc::Slot(s),
                                class: rs.class(v),
                            }),
                            _ => {}
                        }
                    }
                }
                rs.emit_group(&def_copy, head, EditPhase::EdgeIn, dp, dp + 1);
                let mut def_spill = Vec::new();
                for plan in term_plans {
                    if let OpPlan::DefReg(v)
                        | OpPlan::DefTiedNc(v)
                        | OpPlan::DefFixed(v, _)
                        | OpPlan::EcReg(v)
                        | OpPlan::EcFixed(v, _) = *plan
                        && a.liveness.live_in[bi].contains(v.index())
                    {
                        rs.spill_if_needed(v, dp, &mut def_spill);
                    }
                }
                rs.emit_group(&def_spill, head, EditPhase::EdgeIn, dp, dp + 1);
            }
            let m = rs.edge_moves(pred, bi, 0);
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
            // Phase 5 & Phase 6: skipped at `DefPt` of a multi-successor terminator
            // (materialized on each successor's `EdgeIn` instead).
            if !(i == be - 1 && a.succs[bi].len() > 1) {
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
    }
    if tcur != transitions.len() {
        return Err(RegallocError::Internal("unplaced transitions at end".into()));
    }

    // ---- Block entry locations. ----
    let stored_at_entry = spill_sites::stored_at_entry(a, &rs.pieces, &sunk, &passthrough);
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
            // destinations of this very block (stored in the block's PhiSpill phase). A sunk
            // spill makes it valid only where every path has stored it.
            let s = rs.vslot[v.index()];
            if s != NONE
                && (!rs.lazy_spill[v.index()] || stored_at_entry[bi].binary_search(&v).is_ok())
                && !matches!(l, Loc::Stack(_))
                && !a.live_phis[bi].contains(&v)
            {
                out.block_entry_locs.push((v, Loc::Stack(SpillSlot(s))));
            }
        }
    }
    out.block_entry_start.push(out.block_entry_locs.len() as u32);

    // ---- Spill-slot packing (3 independent banks: fixed, scalable Z, scalable P). ----
    let mut fixed_idx = Vec::new();
    let mut z_idx = Vec::new();
    let mut p_idx = Vec::new();
    for (idx, s) in rs.slots.iter().enumerate() {
        let c = s.class.index();
        if env.is_scalable[c] {
            match s.class {
                RegClass::ScalableVec => z_idx.push(idx),
                RegClass::Predicate => p_idx.push(idx),
                _ => {
                    return Err(RegallocError::Internal(format!(
                        "scalable spill bank not supported for {:?}",
                        s.class
                    )));
                }
            }
        } else {
            fixed_idx.push(idx);
        }
    }

    out.spill_slots.slots = vec![
        SpillSlotDesc {
            offset: 0,
            size: 0,
            align: 1,
            class: RegClass::Gpr64,
            is_scalable: false,
        };
        rs.slots.len()
    ];

    let pack_bank = |indices: &[usize], is_scalable: bool, stack_align: u32, dst: &mut [SpillSlotDesc]| -> (u32, u32) {
        if indices.is_empty() {
            return (0, 1);
        }
        let items: Vec<PackItem> = indices
            .iter()
            .map(|&idx| {
                let s = &rs.slots[idx];
                let c = s.class.index();
                let (size, align) = if is_scalable {
                    (env.spill_vscale_units[c], 1)
                } else {
                    (env.spill_size[c], env.spill_align[c])
                };
                let first = s.lo.min(s.hi);
                PackItem {
                    size,
                    align,
                    first,
                    end: s.hi.max(first + 1),
                }
            })
            .collect();
        let (offs, total, max_align) = if fast_o0 {
            spill_pack::pack_bump(&items, stack_align)
        } else {
            spill_pack::pack(&items, stack_align)
        };
        for ((&idx, it), &off) in indices.iter().zip(&items).zip(&offs) {
            dst[idx] = SpillSlotDesc {
                offset: off as i32,
                size: it.size,
                align: it.align,
                class: rs.slots[idx].class,
                is_scalable,
            };
        }
        (total, max_align)
    };

    let (frame, max_align) = pack_bank(&fixed_idx, false, env.stack_align, &mut out.spill_slots.slots);
    let (z_units, _) = pack_bank(&z_idx, true, 1, &mut out.spill_slots.slots);
    let (p_units, _) = pack_bank(&p_idx, true, 1, &mut out.spill_slots.slots);
    out.spill_slots.frame_size = frame;
    out.spill_slots.max_align = max_align;
    out.spill_slots.scalable_z_units = z_units;
    out.spill_slots.scalable_p_units = p_units;

    rs.edits.sort_by_key(|e| (e.point, e.order));
    if !fast_o0 && !rs.edits.is_empty() {
        peephole_edits(a, info, out, &mut rs.edits);
    }
    out.edits = std::mem::take(&mut rs.edits);
    Ok(())
}

/// Demotes unused `Loc::Reg(r)` islands and dead pass-through latch Phis of
/// non-lazy-spilled vregs back to `Loc::Stack(s)` before transition/edge-move generation.
///
/// Uses backward reachability over block-split pieces of each vreg so multi-block dead
/// chains (e.g. a sibling switch arm whose `Block A -> Block B -> bl` never reads a
/// spilled outer loop Phi) are demoted cleanly in one pass without adding any reload.
/// Also demotes a dead register-allocated `live_phis[b]` header/latch Phi directly to its
/// spill slot `s` when it has zero uses before leaving register state and `>= 2` incoming
/// edges already hold their operand in the exact same slot `s` (eliminating `ldr` + latch
/// `str` round-trips across all unchanged switch arms).
fn demote_dead_reg_islands(
    a: &Analysis,
    pieces: &mut [Vec<Piece>],
    vslot: &mut [u32],
    lazy_spill: &[bool],
    slots: &mut [SlotInfo],
) {
    let nv = a.vregs.len();
    let nb = a.block_insts.len();

    let mut def_block = vec![NONE; nv];
    // Real machine-instruction operand points per vreg (excluding synthetic phi-def/phi-use
    // weight entries in `a.vregs[v].occ`), automatically ascending in instruction order.
    let mut real_ops: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for bi in 0..nb {
        for &v in &a.live_phis[bi] {
            def_block[v.index()] = bi as u32;
        }
        let (bs, be) = a.block_insts[bi];
        for i in bs..be {
            for plan in a.plans_of(i) {
                match *plan {
                    OpPlan::UseReg(v)
                    | OpPlan::UseFixed(v, _)
                    | OpPlan::UseTiedCopy(v, _) => {
                        let pt = 2 * i;
                        let ops = &mut real_ops[v.index()];
                        if ops.last() != Some(&pt) {
                            ops.push(pt);
                        }
                    }
                    OpPlan::DefReg(v)
                    | OpPlan::DefTiedNc(v)
                    | OpPlan::DefFixed(v, _) => {
                        def_block[v.index()] = bi as u32;
                        let pt = 2 * i + 1;
                        let ops = &mut real_ops[v.index()];
                        if ops.last() != Some(&pt) {
                            ops.push(pt);
                        }
                    }
                    OpPlan::EcReg(v) | OpPlan::EcFixed(v, _) => {
                        def_block[v.index()] = bi as u32;
                        let pt = 2 * i;
                        let ops = &mut real_ops[v.index()];
                        if ops.last() != Some(&pt) {
                            ops.push(pt);
                        }
                    }
                    OpPlan::Clobber => {}
                }
            }
        }
    }

    // Track outgoing phi edges `(pred_block, dst_phi, succ_block)` for each source vreg.
    let mut phi_use_edges: Vec<Vec<(u32, VReg, u32)>> = vec![Vec::new(); nv];
    for succ in 0..nb {
        for (k, &pred) in a.preds[succ].iter().enumerate() {
            for &(d, u) in &a.phi_edges[succ][k] {
                phi_use_edges[u.index()].push((pred, d, succ as u32));
            }
        }
    }

    let sub_loc_at = |sub: &[Piece], pt: u32| -> Option<Loc> {
        let i = sub.partition_point(|p| p.to <= pt);
        sub.get(i).filter(|p| p.from <= pt).map(|p| p.loc)
    };

    // Lazily indexed map `slot -> [vregs]` so pass-through latch-Phi conflict checks run in
    // O(|vregs on slot|) instead of O(nv) per Phi.
    let mut slot_vregs: Option<Vec<Vec<usize>>> = None;

    // Run fixed-point passes so demoting a dead loop-header Phi in pass 1 unlocks
    // demoting its dead latch Phi in pass 2, which in turn unlocks demoting arm reloads.
    for _pass in 0..6 {
        let mut pass_changed = false;
        for v in 0..nv {
            if lazy_spill[v] || pieces[v].is_empty() {
                continue;
            }
            let db = def_block[v];
            let vreg = VReg(v as u32);
            let s_raw = vslot[v];

            // Pass-through single-block dead Phi with `vslot == NONE` (e.g. a 1-instruction
            // switch-loop latch Phi): if it has zero register occurrences/requirements, is
            // consumed only by outgoing Phi edges into its sole successor, has `>= 2` incoming
            // edges already in the same `SpillSlot(cand)` (zero in any different slot), and no
            // other vreg using `cand` is live during `db`, adopt `cand` directly.
            if s_raw == NONE
                && db != NONE
                && pieces[v].len() == 1
                && matches!(pieces[v][0].loc, Loc::Reg(_))
                && real_ops[v].is_empty()
                && a.vregs[v].req.is_empty()
                && a.live_phis[db as usize].contains(&vreg)
                && pieces[v][0].from == a.block_start_pt(db as usize)
                && pieces[v][0].to == a.block_end_pt(db as usize)
                && a.preds[db as usize].len() >= 2
                && a.preds[db as usize]
                    .iter()
                    .all(|&p| a.succs[p as usize].len() == 1 && p != db)
                && a.succs[db as usize].len() == 1
            {
                let dbi = db as usize;
                let succ = a.succs[dbi][0] as usize;
                let (db_start, db_end) = (a.block_start_pt(dbi), a.block_end_pt(dbi));
                if succ != dbi
                    && !a.liveness.live_in[succ].contains(v)
                    && !phi_use_edges[v].is_empty()
                {
                    let mut cand: Option<SpillSlot> = None;
                    let mut same_slot = 0usize;
                    let mut other_slot = false;
                    let mut matched = 0usize;
                    for (k, &pred) in a.preds[dbi].iter().enumerate() {
                        let pend = a.block_end_pt(pred as usize) - 1;
                        for &(d, u) in &a.phi_edges[dbi][k] {
                            if d != vreg {
                                continue;
                            }
                            matched += 1;
                            if u == vreg {
                                other_slot = true;
                                break;
                            }
                            if let Some(Loc::Stack(us)) = sub_loc_at(&pieces[u.index()], pend) {
                                match cand {
                                    None => {
                                        cand = Some(us);
                                        same_slot = 1;
                                    }
                                    Some(c) if c == us => same_slot += 1,
                                    Some(_) => other_slot = true,
                                }
                            }
                        }
                    }
                    if let Some(cs) = cand
                        && matched == a.preds[dbi].len()
                        && same_slot >= 2
                        && !other_slot
                        && slots[cs.index()].class
                            == a.vregs[v].class.unwrap_or(RegClass::Gpr64)
                    {
                        let out_ok = phi_use_edges[v].iter().all(|&(pb, dv, sb)| {
                            pb == db
                                && dv != vreg
                                && !matches!(
                                    sub_loc_at(&pieces[dv.index()], a.block_start_pt(sb as usize)),
                                    Some(Loc::Stack(os)) if os != cs
                                )
                        });
                        let sv = slot_vregs.get_or_insert_with(|| {
                            let mut by_slot = vec![Vec::new(); slots.len()];
                            for (w, &ws) in vslot.iter().enumerate() {
                                if ws != NONE && (ws as usize) < by_slot.len() {
                                    by_slot[ws as usize].push(w);
                                }
                            }
                            by_slot
                        });
                        let no_conflict = out_ok
                            && sv[cs.index()].iter().all(|&w| {
                                if w == v {
                                    return true;
                                }
                                let pw = &pieces[w];
                                let pi = pw.partition_point(|p| p.to <= db_start);
                                !pw.get(pi).is_some_and(|p| p.from < db_end)
                            });
                        if no_conflict {
                            pieces[v][0].loc = Loc::Stack(cs);
                            vslot[v] = cs.0;
                            sv[cs.index()].push(v);
                            let si = &mut slots[cs.index()];
                            si.lo = si.lo.min(db_start);
                            si.hi = si.hi.max(db_end);
                            pass_changed = true;
                            continue;
                        }
                    }
                }
            }

            if s_raw == NONE {
                continue;
            }
            let s = SpillSlot(s_raw);
            let ops = &real_ops[v];
            let req = &a.vregs[v].req;

            // Split pieces at block boundaries so each sub-piece belongs to a single block.
            let mut sub: Vec<Piece> = Vec::with_capacity(pieces[v].len() + 8);
            for &p in &pieces[v] {
                let mut cur = p.from;
                while cur < p.to {
                    let b = a.block_of_point(cur);
                    let b_end = a.block_end_pt(b);
                    let seg_end = p.to.min(b_end);
                    sub.push(Piece {
                        from: cur,
                        to: seg_end,
                        loc: p.loc,
                    });
                    cur = seg_end;
                }
            }
            let ns = sub.len();

            // Record last sub-piece index ending at `block_end_pt(b)` for each block `b`.
            let mut block_last: Vec<u32> = vec![NONE; nb];
            for (idx, p) in sub.iter().enumerate() {
                let b = a.block_of_point(p.from);
                if p.to == a.block_end_pt(b) {
                    block_last[b] = idx as u32;
                }
            }

            // Check if `v` is a dead-phi candidate in its defining block `db`:
            // all predecessors end in an unconditional edge into `db` (no critical edges),
            // zero predecessors hold the incoming operand in a *different* stack slot, and
            // either `>= 2` predecessors already hold `SpillSlot(s)` or at most 2 predecessors
            // need an edge spill (e.g. a 2-predecessor loop header whose phi only `PhiSpill`s).
            let can_demote_phi_def = if db != NONE
                && a.live_phis[db as usize].contains(&vreg)
                && a.preds[db as usize].len() >= 2
                && a.preds[db as usize]
                    .iter()
                    .all(|&p| a.succs[p as usize].len() == 1 && p != db)
            {
                let mut same_slot = 0usize;
                let mut non_same = 0usize;
                let mut other_slot = false;
                let mut matched = 0usize;
                for (k, &pred) in a.preds[db as usize].iter().enumerate() {
                    let pend = a.block_end_pt(pred as usize) - 1;
                    for &(d, u) in &a.phi_edges[db as usize][k] {
                        if d != vreg {
                            continue;
                        }
                        matched += 1;
                        let uloc = if u == vreg {
                            sub_loc_at(&sub, pend)
                        } else {
                            sub_loc_at(&pieces[u.index()], pend)
                        };
                        match uloc {
                            Some(Loc::Stack(us)) if us == s => same_slot += 1,
                            Some(Loc::Stack(_)) => other_slot = true,
                            _ => non_same += 1,
                        }
                    }
                }
                matched == a.preds[db as usize].len()
                    && !other_slot
                    && (same_slot >= 2 || non_same <= 2)
            } else {
                false
            };

            // Seed backward reachability with every `Loc::Reg(_)` sub-piece that truly
            // needs a register (has an `occ`/`req`, is a non-demotable def/phi, or feeds
            // an outgoing register-resident phi edge). Intra-block `Reg -> Reg` chains are
            // propagated by the backward BFS below only when the successor actually needs one.
            let mut needs_reg = vec![false; ns];
            let mut queue: Vec<usize> = Vec::new();
            for idx in 0..ns {
                let p = sub[idx];
                if !matches!(p.loc, Loc::Reg(_)) || p.from >= p.to {
                    continue;
                }
                let b = a.block_of_point(p.from);
                let b_end = a.block_end_pt(b);

                let is_def_or_phi = b as u32 == db || a.live_phis[b].contains(&vreg);
                let must_keep_def = is_def_or_phi
                    && !(can_demote_phi_def
                        && b as u32 == db
                        && p.from == a.block_start_pt(b));
                let has_real_op = {
                    let oi = ops.partition_point(|&pt| pt < p.from);
                    ops.get(oi).is_some_and(|&pt| pt < p.to)
                };
                let has_req = {
                    let ri = req.partition_point(|r| r.to <= p.from);
                    req.get(ri).is_some_and(|r| r.from < p.to)
                };
                let feeds_phi_reg = p.to == b_end
                    && phi_use_edges[v].iter().any(|&(pb, dv, sb)| {
                        pb == b as u32
                            && !(dv == vreg && sb == db && can_demote_phi_def)
                            && {
                                let sstart = a.block_start_pt(sb as usize);
                                let dloc = if dv == vreg {
                                    sub_loc_at(&sub, sstart)
                                } else {
                                    sub_loc_at(&pieces[dv.index()], sstart)
                                };
                                matches!(dloc, Some(Loc::Reg(_)))
                            }
                    });
                // Entry block (`b == 0`) has no predecessors, so never demote entry pieces.
                if b == 0 || must_keep_def || has_real_op || has_req || feeds_phi_reg {
                    needs_reg[idx] = true;
                    queue.push(idx);
                }
            }

            // Propagate `needs_reg` backward across any intra-block or CFG edge feeding a
            // needed `Loc::Reg(_)` sub-piece, so demoting the complement never turns a
            // register-to-register pass-through or `Move` into a `Reload`.
            while let Some(idx) = queue.pop() {
                let p = sub[idx];
                let b = a.block_of_point(p.from);
                let b_start = a.block_start_pt(b);
                if p.from > b_start {
                    if idx > 0
                        && sub[idx - 1].to == p.from
                        && matches!(sub[idx - 1].loc, Loc::Reg(_))
                        && !needs_reg[idx - 1]
                    {
                        needs_reg[idx - 1] = true;
                        queue.push(idx - 1);
                    }
                } else {
                    for &pred in &a.preds[b] {
                        let pidx = block_last[pred as usize];
                        if pidx != NONE
                            && matches!(sub[pidx as usize].loc, Loc::Reg(_))
                            && !needs_reg[pidx as usize]
                        {
                            needs_reg[pidx as usize] = true;
                            queue.push(pidx as usize);
                        }
                    }
                }
            }

            let mut any_demoted = false;
            for idx in 0..ns {
                if !needs_reg[idx] && matches!(sub[idx].loc, Loc::Reg(_)) {
                    sub[idx].loc = Loc::Stack(s);
                    any_demoted = true;
                }
            }

            if any_demoted {
                let mut merged: Vec<Piece> = Vec::with_capacity(ns);
                for p in sub {
                    if let Some(last) = merged.last_mut()
                        && last.to == p.from
                        && last.loc == p.loc
                    {
                        last.to = p.to;
                    } else {
                        merged.push(p);
                    }
                }
                pieces[v] = merged;
                pass_changed = true;
            }
        }
        if !pass_changed {
            break;
        }
    }
}

/// Post-coloring per-block reload forwarding and redundant hoisted-edge-move elision.
///
/// Tracks exact live SSA values in every physical register (respecting `info.aliases` and
/// `CallClobberSet`) and every spill slot (respecting byte-level slot overlap) using the
/// exact abstract-interpretation discipline enforced by [`crate::verify`]:
/// - `EdgeIn` on a single-predecessor block whose predecessor branches starts from the
///   predecessor's exit state, then resets to `out.entry_locs(b)` so only values guaranteed
///   across all predecessors are assumed inside the block body.
/// - Redundant `Move`/`Reload`/`Remat`/`Spill` edits whose destination already holds the
///   exact SSA value are dropped.
/// - `Reload { slot, dst, class }` whose slot value is still live in another register `r`
///   of the same `RegClass` is forwarded into a register-to-register `Move { from: r, to: dst, class }`.
fn peephole_edits(
    a: &Analysis,
    info: &EnvInfo,
    out: &AllocOutput,
    edits: &mut Vec<PlacedEdit>,
) {
    #[derive(Clone)]
    struct TrackState {
        regs: [Option<u32>; PReg::NUM],
        slots: Vec<Option<u32>>,
    }

    impl Default for TrackState {
        fn default() -> Self {
            Self {
                regs: [None; PReg::NUM],
                slots: Vec::new(),
            }
        }
    }

    let nb = a.block_insts.len();
    let num_slots = out.spill_slots.slots.len();
    let slot_overlap: Vec<Vec<u32>> = out
        .spill_slots
        .slots
        .iter()
        .enumerate()
        .map(|(i, sa)| {
            out.spill_slots
                .slots
                .iter()
                .enumerate()
                .filter(|&(j, sb)| {
                    j != i
                        && sa.is_scalable == sb.is_scalable
                        && (!sa.is_scalable || sa.class == sb.class)
                        && sa.offset < sb.offset + sb.size as i32
                        && sb.offset < sa.offset + sa.size as i32
                })
                .map(|(j, _)| j as u32)
                .collect()
        })
        .collect();

    let write_reg = |st: &mut TrackState, r: PReg, val: Option<u32>| {
        if !r.is_valid() {
            return;
        }
        for &q in &info.aliases[r.index()] {
            st.regs[q.index()] = None;
        }
        st.regs[r.index()] = val;
    };

    let write_slot = |st: &mut TrackState, s: SpillSlot, val: Option<u32>| {
        let si = s.index();
        if si >= st.slots.len() {
            return;
        }
        for &o in &slot_overlap[si] {
            st.slots[o as usize] = None;
        }
        st.slots[si] = val;
    };

    let entry_state = |bi: usize| -> TrackState {
        let mut st = TrackState {
            regs: [None; PReg::NUM],
            slots: vec![None; num_slots],
        };
        for &(v, l) in out.entry_locs(crate::types::Block(bi as u32)) {
            match l {
                Loc::Reg(r) if r.is_valid() => st.regs[r.index()] = Some(v.0),
                Loc::Stack(s) if s.index() < num_slots => st.slots[s.index()] = Some(v.0),
                _ => {}
            }
        }
        st
    };

    let process_edit = |st: &mut TrackState, mut pe: PlacedEdit, kept: &mut Vec<PlacedEdit>| {
        match pe.edit {
            Edit::Move { from, to, .. } => {
                if from == to {
                    return;
                }
                let val = if from.is_valid() {
                    st.regs[from.index()]
                } else {
                    None
                };
                if val.is_some() && to.is_valid() && st.regs[to.index()] == val {
                    return;
                }
                write_reg(st, to, val);
                kept.push(pe);
            }
            Edit::Reload { slot, dst, class } => {
                let val = st.slots.get(slot.index()).copied().flatten();
                if let Some(v) = val {
                    if dst.is_valid() && st.regs[dst.index()] == Some(v) {
                        return;
                    }
                    // Forward reload from another live register of the exact same RegClass.
                    let mut fwd = None;
                    for (ri, &cell) in st.regs.iter().enumerate() {
                        if cell == Some(v) && info.class_of[ri] == Some(class) {
                            fwd = Some(PReg(ri as u8));
                            break;
                        }
                    }
                    if let Some(src_reg) = fwd {
                        pe.edit = Edit::Move {
                            from: src_reg,
                            to: dst,
                            class,
                        };
                    }
                    write_reg(st, dst, Some(v));
                    kept.push(pe);
                } else {
                    write_reg(st, dst, None);
                    kept.push(pe);
                }
            }
            Edit::Remat { dst, vreg, .. } => {
                if dst.is_valid() && st.regs[dst.index()] == Some(vreg.0) {
                    return;
                }
                write_reg(st, dst, Some(vreg.0));
                kept.push(pe);
            }
            Edit::Spill { src, slot, .. } => {
                let val = if src.is_valid() {
                    st.regs[src.index()]
                } else {
                    None
                };
                if val.is_some()
                    && slot.index() < st.slots.len()
                    && st.slots[slot.index()] == val
                {
                    return;
                }
                write_slot(st, slot, val);
                kept.push(pe);
            }
        }
    };

    let mut exit_states: Vec<Option<TrackState>> = vec![None; nb];
    let mut kept = Vec::with_capacity(edits.len());
    let mut ei = 0usize;
    let mut clob_cur = 0usize;

    for bi in 0..nb {
        let (bs, be) = a.block_insts[bi];
        let head = 2 * bs;
        let head_edge = bi > 0
            && a.preds[bi].len() == 1
            && a.succs[a.preds[bi][0] as usize].len() > 1;
        let mut st = if head_edge {
            let pred = a.preds[bi][0] as usize;
            let mut pred_st = exit_states[pred].clone().unwrap_or_default();
            while ei < edits.len()
                && edits[ei].point.0 == head
                && edits[ei].phase() == EditPhase::EdgeIn
            {
                process_edit(&mut pred_st, edits[ei], &mut kept);
                ei += 1;
            }
            entry_state(bi)
        } else {
            entry_state(bi)
        };

        for i in bs..be {
            let up = 2 * i;
            while ei < edits.len() && edits[ei].point.0 == up {
                process_edit(&mut st, edits[ei], &mut kept);
                ei += 1;
            }
            // Apply call clobbers strictly before defs (exact `verify.rs` order).
            while clob_cur < a.call_clobbers.len() && a.call_clobbers[clob_cur].0 < i {
                clob_cur += 1;
            }
            if clob_cur < a.call_clobbers.len() && a.call_clobbers[clob_cur].0 == i {
                let mask = a.call_clobbers[clob_cur].1;
                for p in mask.iter() {
                    st.regs[p.index()] = None;
                }
            }
            let plans = a.plans_of(i);
            let allocs = out.inst_allocs(crate::types::Inst(i));
            for (plan, &r) in plans.iter().zip(allocs) {
                match *plan {
                    OpPlan::DefReg(v)
                    | OpPlan::DefTiedNc(v)
                    | OpPlan::DefFixed(v, _)
                    | OpPlan::EcReg(v)
                    | OpPlan::EcFixed(v, _) => {
                        write_reg(&mut st, r, Some(v.0));
                    }
                    _ => {}
                }
            }
            let dp = up + 1;
            while ei < edits.len() && edits[ei].point.0 == dp {
                process_edit(&mut st, edits[ei], &mut kept);
                ei += 1;
            }
        }
        exit_states[bi] = Some(st);
    }

    // Preserve any trailing edits defensively (should be empty for valid RPO blocks).
    if ei < edits.len() {
        kept.extend_from_slice(&edits[ei..]);
    }
    *edits = kept;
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

    #[test]
    fn peephole_forwards_reloads_and_elides_redundant_edge_moves_safely() {
        let mut env = MachineEnv::empty();
        env.classes[Gpr64.index()] = ClassRegs {
            preferred_caller_saved: vec![PReg(0), PReg(1), PReg(2)],
            non_preferred_callee_saved: Vec::new(),
            scratch: vec![PReg(8)],
        };
        env.reserved = PRegSet::empty().with(PReg(31));
        let info = EnvInfo::new(&env);
        let clob = caller_saved_set(&env);

        // Build a small function with 1 block and a call so we can test `peephole_edits`
        // directly on synthetic edit sequences (forwarding, elision, clobber invalidation,
        // and overlapping spill slot invalidation).
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let v0 = t.vreg(Gpr64);
        let v1 = t.vreg(Gpr64);
        t.inst(b0, vec![Def(v0, AnyReg)]); // i0
        t.inst(b0, vec![Use(v0, AnyReg)]); // i1
        t.call(b0, vec![CallClobberSet(clob)]); // i2
        t.inst(b0, vec![Def(v1, AnyReg)]); // i3
        t.inst(b0, vec![Use(v0, AnyReg), Use(v1, AnyReg)]); // i4
        let f = t.finish();
        let an = crate::analysis::analyze(&f, &info).unwrap();

        let mut out = AllocOutput {
            inst_op_start: vec![0, 1, 2, 3, 4, 6],
            allocs: vec![PReg(0), PReg(1), PReg::INVALID, PReg(2), PReg(0), PReg(2)],
            block_entry_start: vec![0, 0],
            ..AllocOutput::default()
        };
        out.spill_slots.slots = vec![
            SpillSlotDesc { offset: 0, size: 8, align: 8, class: Gpr64, is_scalable: false },
            SpillSlotDesc { offset: 0, size: 8, align: 8, class: Gpr64, is_scalable: false }, // overlaps ss0!
        ];
        out.spill_slots.frame_size = 16;
        out.spill_slots.max_align = 8;

        let mut edits = vec![
            // DefSpill after i0: spill p0 -> ss0
            PlacedEdit {
                point: InstPoint::def_pt(crate::types::Inst(0)),
                order: PlacedEdit::order_key(EditPhase::DefSpill, 0),
                edit: Edit::Spill { src: PReg(0), slot: SpillSlot(0), class: Gpr64 },
            },
            // Redundant reload before i1 into p0 (already holds v0) -> must be DROPPED
            PlacedEdit {
                point: InstPoint::use_pt(crate::types::Inst(1)),
                order: PlacedEdit::order_key(EditPhase::Transition, 0),
                edit: Edit::Reload { slot: SpillSlot(0), dst: PReg(0), class: Gpr64 },
            },
            // Reload before i1 into p1 while p0 still holds v0 -> must FORWARD to Move(p0 -> p1)
            PlacedEdit {
                point: InstPoint::use_pt(crate::types::Inst(1)),
                order: PlacedEdit::order_key(EditPhase::OperandCopy, 0),
                edit: Edit::Reload { slot: SpillSlot(0), dst: PReg(1), class: Gpr64 },
            },
            // After call i2 (clobbers p0/p1/p2), reload ss0 -> p0 MUST remain Reload
            PlacedEdit {
                point: InstPoint::use_pt(crate::types::Inst(4)),
                order: PlacedEdit::order_key(EditPhase::Transition, 0),
                edit: Edit::Reload { slot: SpillSlot(0), dst: PReg(0), class: Gpr64 },
            },
        ];

        peephole_edits(&an, &info, &out, &mut edits);
        assert_eq!(edits.len(), 3, "redundant reload should be dropped: {edits:?}");
        assert!(matches!(edits[0].edit, Edit::Spill { src: PReg(0), slot: SpillSlot(0), .. }));
        assert_eq!(
            edits[1].edit,
            Edit::Move { from: PReg(0), to: PReg(1), class: Gpr64 },
            "live slot reload should forward to register Move"
        );
        assert_eq!(
            edits[2].edit,
            Edit::Reload { slot: SpillSlot(0), dst: PReg(0), class: Gpr64 },
            "post-call reload must NOT forward across CallClobberSet"
        );
        out.edits = edits;
        crate::verify(&f, &env, &out).expect("peepholed output must verify");
    }

    #[test]
    fn demote_dead_reg_islands_adopts_latch_phi_slot_and_avoids_arm_reloads() {
        let env = single_reg_env();
        let info = EnvInfo::new(&env);
        let clob = caller_saved_set(&env);

        let mut t = TFunc::new();
        let entry = t.block(0);
        let hdr = t.block(1);
        let arm1 = t.block(1);
        let arm2 = t.block(1);
        let latch = t.block(1);
        let exit = t.block(0);

        let v_init = t.vreg(Gpr64);
        let phi_hdr = t.vreg(Gpr64);
        let phi_latch = t.vreg(Gpr64);
        let u1 = t.vreg(Gpr64);
        let u2 = t.vreg(Gpr64);

        t.inst(entry, vec![Def(v_init, AnyReg)]);
        t.inst(entry, vec![]);
        t.call(hdr, vec![CallClobberSet(clob)]);
        t.inst(hdr, vec![]);
        t.inst(arm1, vec![Def(u1, AnyReg)]);
        t.inst(arm1, vec![Use(u1, AnyReg)]);
        t.inst(arm1, vec![]);
        t.inst(arm2, vec![Def(u2, AnyReg)]);
        t.inst(arm2, vec![Use(u2, AnyReg)]);
        t.inst(arm2, vec![]);
        t.inst(latch, vec![]);
        t.inst(exit, vec![Use(phi_hdr, AnyReg)]);

        t.edge(entry, hdr);
        t.edge(hdr, arm1);
        t.edge(hdr, arm2);
        t.edge(hdr, exit);
        t.edge(arm1, latch);
        t.edge(arm2, latch);
        t.edge(latch, hdr);

        t.phi(hdr, phi_hdr, &[v_init, phi_latch]);
        t.phi(latch, phi_latch, &[phi_hdr, phi_hdr]);

        let f = t.finish();
        let an = crate::analysis::analyze(&f, &info).unwrap();

        // Direct unit check on `demote_dead_reg_islands`: `phi_hdr` lives in `SpillSlot(0)`
        // across `hdr..arm2` and `exit` (not in `latch`), while pass-through `phi_latch`
        // starts in `Loc::Reg(PReg(0))` with `vslot == NONE` -> must adopt `SpillSlot(0)`.
        let mut pieces: Vec<Vec<Piece>> = vec![Vec::new(); an.vregs.len()];
        pieces[phi_hdr.index()].push(Piece {
            from: an.block_start_pt(hdr.index()),
            to: an.block_end_pt(arm2.index()),
            loc: Loc::Stack(SpillSlot(0)),
        });
        pieces[phi_hdr.index()].push(Piece {
            from: an.block_start_pt(exit.index()),
            to: an.block_end_pt(exit.index()),
            loc: Loc::Stack(SpillSlot(0)),
        });
        pieces[phi_latch.index()].push(Piece {
            from: an.block_start_pt(latch.index()),
            to: an.block_end_pt(latch.index()),
            loc: Loc::Reg(PReg(0)),
        });
        let mut vslot = vec![NONE; an.vregs.len()];
        vslot[phi_hdr.index()] = 0;
        let lazy_spill = vec![false; an.vregs.len()];
        let mut slots = vec![SlotInfo {
            class: Gpr64,
            lo: an.block_start_pt(hdr.index()),
            hi: an.block_end_pt(arm2.index()),
        }];

        demote_dead_reg_islands(&an, &mut pieces, &mut vslot, &lazy_spill, &mut slots);
        assert_eq!(
            vslot[phi_latch.index()],
            0,
            "pass-through dead latch Phi must adopt shared incoming SpillSlot(0)"
        );
        assert_eq!(
            pieces[phi_latch.index()][0].loc,
            Loc::Stack(SpillSlot(0)),
            "latch Phi piece must be demoted to Loc::Stack(SpillSlot(0))"
        );

        // Full allocator + verifier end-to-end check on the same diamond loop CFG.
        let out = crate::allocate(&f, &env).expect("diamond loop allocate");
        crate::verify(&f, &env, &out).expect("diamond loop verify");
    }
}
