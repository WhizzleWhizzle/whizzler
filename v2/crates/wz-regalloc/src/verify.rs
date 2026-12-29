//! Mandatory post-allocation verifier (spec 05 §4).
//!
//! Abstract interpretation over physical locations: every register (respecting
//! `alias_mask`) and every spill slot (respecting byte overlap between slots) holds
//! either a known SSA value or a poison marker. Each block starts from its declared
//! entry locations ([`AllocOutput::entry_locs`]); every CFG edge is checked to deliver
//! exactly those locations (with phi destinations receiving the edge's phi input).
//! Within a block, edits and instructions are executed in order and every `Use` must
//! read the expected value from its assigned register.

use std::fmt::Write as _;

use crate::env::MachineEnv;
use crate::error::{RegallocVerifyError, VerifyErrorKind};
use crate::func::MachineFunc;
use crate::liveness;
use crate::output::{AllocOutput, Edit, EditPhase};
use crate::types::{Block, Constraint, Inst, InstPoint, Loc, Operand, PReg, PRegSet, RegClass, SpillSlot, VReg};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cell {
    Undef,
    Val(u32),
    /// Killed by a clobber set at this point.
    Clobbered(u32),
    /// Bytes overwritten through an overlapping slot at this point.
    Overwritten(u32),
    /// Snapshot of a strictly wider aliased register saved to a spill slot while a
    /// narrower aliased sub-register held `Val(val)` (e.g. saving SVE `z7` while `v7`
    /// holds a live `Vec128`). Reloading the exact `(wide, wide_class)` restores `sub`.
    SavedAlias {
        wide: PReg,
        wide_class: RegClass,
        sub: PReg,
        val: u32,
    },
}

fn class_contains(wide: RegClass, narrow: RegClass) -> bool {
    match (wide, narrow) {
        (a, b) if a == b => true,
        (RegClass::ScalableVec, RegClass::Vec128) => true,
        (RegClass::Vec512, RegClass::Vec256 | RegClass::Vec128) => true,
        (RegClass::Vec256, RegClass::Vec128) => true,
        _ => false,
    }
}

#[derive(Clone)]
struct State {
    regs: [Cell; PReg::NUM],
    slots: Vec<Cell>,
}

struct V<'a, F: MachineFunc> {
    f: &'a F,
    env: &'a MachineEnv,
    out: &'a AllocOutput,
    alias: Vec<PRegSet>,
    class_of: [Option<RegClass>; PReg::NUM],
    callee: PRegSet,
    slot_overlap: Vec<Vec<u32>>,
}

fn err(kind: VerifyErrorKind, message: impl Into<String>) -> RegallocVerifyError {
    RegallocVerifyError {
        kind,
        block: None,
        point: None,
        expected: None,
        found: None,
        location: None,
        message: message.into(),
        trace: String::new(),
    }
}

fn cell_vreg(c: Cell) -> Option<VReg> {
    match c {
        Cell::Val(v) => Some(VReg(v)),
        _ => None,
    }
}

impl<'a, F: MachineFunc> V<'a, F> {
    fn trace(&self, b: Block) -> String {
        let mut s = String::new();
        let r = self.f.block_insts(b);
        let _ = writeln!(s, "block {} (preds {:?}, succs {:?}):", b.0, self.f.preds(b), self.f.succs(b));
        for (v, l) in self.out.entry_locs(b) {
            let _ = writeln!(s, "  entry {v} in {l}");
        }
        for i in r.iter() {
            for e in self.out.edits_at(InstPoint::use_pt(i)) {
                let _ = writeln!(s, "    [{:?}] {}", e.phase(), e.edit);
            }
            let _ = write!(s, "  i{}:", i.0);
            for (op, a) in self.f.operands(i).iter().zip(self.out.inst_allocs(i)) {
                let _ = write!(s, " {op:?}={a}");
            }
            let _ = writeln!(s);
            for e in self.out.edits_at(InstPoint::def_pt(i)) {
                let _ = writeln!(s, "    [{:?}] {}", e.phase(), e.edit);
            }
        }
        s
    }

    fn fail(&self, mut e: RegallocVerifyError, b: Block, point: Option<InstPoint>) -> RegallocVerifyError {
        e.block = Some(b);
        e.point = point;
        e.trace = self.trace(b);
        e
    }

    fn write_reg(&self, st: &mut State, r: PReg, c: Cell) -> Result<(), RegallocVerifyError> {
        if !r.is_valid() {
            return Err(err(VerifyErrorKind::MalformedOutput, "write to invalid register"));
        }
        for q in self.alias[r.index()].iter() {
            st.regs[q.index()] = Cell::Undef;
        }
        st.regs[r.index()] = c;
        if self.callee.contains(r) && !self.out.clobbered_callee_saved.contains(r) {
            let mut e = err(VerifyErrorKind::CalleeSavedNotReported, "callee-saved register written");
            e.location = Some(Loc::Reg(r));
            return Err(e);
        }
        Ok(())
    }

    fn write_slot(&self, st: &mut State, s: SpillSlot, c: Cell, pt: u32) {
        for &o in &self.slot_overlap[s.index()] {
            st.slots[o as usize] = Cell::Overwritten(pt);
        }
        st.slots[s.index()] = c;
    }

    fn slot_ok(&self, s: SpillSlot) -> Result<(), RegallocVerifyError> {
        if s.index() >= self.out.spill_slots.slots.len() {
            return Err(err(VerifyErrorKind::MalformedOutput, format!("{s} out of range")));
        }
        Ok(())
    }

    fn apply_edit(&self, st: &mut State, e: &Edit, pt: u32) -> Result<(), RegallocVerifyError> {
        match *e {
            Edit::Move { from, to, .. } => {
                if !from.is_valid() {
                    return Err(err(VerifyErrorKind::MalformedOutput, "move from invalid register"));
                }
                let c = st.regs[from.index()];
                self.write_reg(st, to, c)
            }
            Edit::Spill { src, slot, class } => {
                self.slot_ok(slot)?;
                if !src.is_valid() {
                    return Err(err(VerifyErrorKind::MalformedOutput, "spill from invalid register"));
                }
                let mut c = st.regs[src.index()];
                if !matches!(c, Cell::Val(_)) && self.out.spill_slots.slots[slot.index()].class == class {
                    for q in self.alias[src.index()].iter() {
                        if q != src
                            && let Cell::Val(v) = st.regs[q.index()]
                            && let Some(qc) = self.class_of[q.index()]
                            && class_contains(class, qc)
                        {
                            c = Cell::SavedAlias {
                                wide: src,
                                wide_class: class,
                                sub: q,
                                val: v,
                            };
                            break;
                        }
                    }
                }
                self.write_slot(st, slot, c, pt);
                Ok(())
            }
            Edit::Reload { slot, dst, class } => {
                self.slot_ok(slot)?;
                let c = st.slots[slot.index()];
                if let Cell::SavedAlias {
                    wide,
                    wide_class,
                    sub,
                    val,
                } = c
                {
                    if dst == wide && class == wide_class {
                        self.write_reg(st, dst, Cell::Undef)?;
                        st.regs[sub.index()] = Cell::Val(val);
                        return Ok(());
                    }
                    return self.write_reg(st, dst, Cell::Undef);
                }
                self.write_reg(st, dst, c)
            }
            Edit::Remat { kind, dst, vreg, class } => {
                if vreg.index() >= self.f.num_vregs() || self.f.remat(vreg) != Some(kind) || self.f.vreg_class(vreg) != class {
                    let mut x = err(VerifyErrorKind::RematMismatch, "remat does not match the value's RematKind");
                    x.expected = Some(vreg);
                    return Err(x);
                }
                self.write_reg(st, dst, Cell::Val(vreg.0))
            }
        }
    }

    fn check_read(&self, c: Cell, want: VReg, loc: Loc) -> Result<(), RegallocVerifyError> {
        if c == Cell::Val(want.0) {
            return Ok(());
        }
        let (kind, msg) = match c {
            Cell::Clobbered(p) => (VerifyErrorKind::CallClobbered, format!("value clobbered by call at {}", InstPoint(p))),
            Cell::Overwritten(p) => (
                VerifyErrorKind::SpillSlotOverlap,
                format!("slot bytes overwritten by an overlapping slot at {}", InstPoint(p)),
            ),
            _ => (VerifyErrorKind::UseMismatch, "location does not hold the expected value".to_string()),
        };
        let mut e = err(kind, msg);
        e.expected = Some(want);
        e.found = cell_vreg(c);
        e.location = Some(loc);
        Err(e)
    }

    fn read(&self, st: &State, loc: Loc) -> Cell {
        match loc {
            Loc::Reg(r) if r.is_valid() => st.regs[r.index()],
            Loc::Stack(s) if s.index() < st.slots.len() => st.slots[s.index()],
            _ => Cell::Undef,
        }
    }

    fn entry_state(&self, b: Block) -> State {
        let mut st = State {
            regs: [Cell::Undef; PReg::NUM],
            slots: vec![Cell::Undef; self.out.spill_slots.slots.len()],
        };
        for &(v, l) in self.out.entry_locs(b) {
            match l {
                Loc::Reg(r) => st.regs[r.index()] = Cell::Val(v.0),
                Loc::Stack(s) => st.slots[s.index()] = Cell::Val(v.0),
                Loc::Remat => {}
            }
        }
        st
    }

    /// Checks that `st` (state along edge `pred -> succ`) delivers `succ`'s entry locations.
    fn check_edge(&self, pred: Block, succ: Block, st: &State) -> Result<(), RegallocVerifyError> {
        let k = self.f.preds(succ).iter().position(|&p| p == pred).unwrap_or(0);
        let phis = self.f.phis(succ);
        let ins = self.f.phi_inputs(succ, k);
        for &(v, l) in self.out.entry_locs(succ) {
            let want = phis.iter().position(|&d| d == v).map_or(v, |j| ins[j]);
            if l == Loc::Remat {
                if self.f.remat(v).is_none() {
                    let mut e = err(VerifyErrorKind::EntryDeclMismatch, "Remat entry location for a non-rematerializable value");
                    e.expected = Some(v);
                    return Err(self.fail(e, succ, None));
                }
                continue;
            }
            if let Err(mut e) = self.check_read(self.read(st, l), want, l) {
                e.kind = match e.kind {
                    VerifyErrorKind::UseMismatch => VerifyErrorKind::BlockBoundary,
                    k => k,
                };
                e.message = format!("edge b{} -> b{}: {} (entry value {v})", pred.0, succ.0, e.message);
                return Err(self.fail(e, succ, Some(InstPoint::use_pt(self.f.block_insts(succ).start))));
            }
        }
        Ok(())
    }

    fn static_checks(&self, b: Block, i: Inst) -> Result<(), RegallocVerifyError> {
        let ops = self.f.operands(i);
        let allocs = self.out.inst_allocs(i);
        let pt = Some(InstPoint::use_pt(i));
        let mut defs = PRegSet::empty();
        let mut uses = PRegSet::empty();
        for (op, &r) in ops.iter().zip(allocs) {
            if op.is_use() {
                uses = uses.union(self.alias[r.index().min(PReg::NUM - 1)]);
            }
        }
        for (k, (op, &r)) in ops.iter().zip(allocs).enumerate() {
            let (v, c) = match *op {
                Operand::CallClobberSet(_) => {
                    if r != PReg::INVALID {
                        return Err(self.fail(err(VerifyErrorKind::MalformedOutput, "clobber operand has a register"), b, pt));
                    }
                    continue;
                }
                Operand::Use(v, c) | Operand::Def(v, c) | Operand::EarlyClobber(v, c) => (v, c),
            };
            if !r.is_valid() || !self.env.allocatable(self.f.vreg_class(v)).contains(r) {
                let mut e = err(VerifyErrorKind::BadRegister, format!("operand {k} assigned {r}, not an allocatable register of its class"));
                e.expected = Some(v);
                e.location = Some(Loc::Reg(r));
                return Err(self.fail(e, b, pt));
            }
            match c {
                Constraint::Fixed(p) if p != r => {
                    let mut e = err(VerifyErrorKind::FixedConstraint, format!("operand {k} must be {p}, got {r}"));
                    e.expected = Some(v);
                    e.location = Some(Loc::Reg(r));
                    return Err(self.fail(e, b, pt));
                }
                Constraint::Tied(t) if allocs.get(t) != Some(&r) => {
                    let mut e = err(VerifyErrorKind::TiedConstraint, format!("operand {k} tied to operand {t} but registers differ"));
                    e.expected = Some(v);
                    e.location = Some(Loc::Reg(r));
                    return Err(self.fail(e, b, pt));
                }
                _ => {}
            }
            if op.is_def() {
                if defs.intersects(&self.alias[r.index()]) {
                    let e = err(VerifyErrorKind::BadRegister, format!("two defs share {r}"));
                    return Err(self.fail(e, b, pt));
                }
                defs = defs.union(self.alias[r.index()]);
            }
            if matches!(op, Operand::EarlyClobber(..)) && uses.intersects(&self.alias[r.index()]) {
                let mut e = err(VerifyErrorKind::EarlyClobber, format!("early-clobber def in {r} overlaps a use"));
                e.expected = Some(v);
                e.location = Some(Loc::Reg(r));
                return Err(self.fail(e, b, pt));
            }
        }
        Ok(())
    }

    fn exec_inst(&self, st: &mut State, b: Block, i: Inst) -> Result<(), RegallocVerifyError> {
        let ops = self.f.operands(i);
        let allocs = self.out.inst_allocs(i);
        for (op, &r) in ops.iter().zip(allocs) {
            if let Operand::Use(v, _) = *op {
                self.check_read(st.regs[r.index()], v, Loc::Reg(r))
                    .map_err(|e| self.fail(e, b, Some(InstPoint::use_pt(i))))?;
            }
        }
        for op in ops {
            if let Operand::CallClobberSet(mask) = *op {
                for p in mask.iter() {
                    st.regs[p.index()] = Cell::Clobbered(2 * i.0 + 1);
                }
            }
        }
        for (op, &r) in ops.iter().zip(allocs) {
            if let Operand::Def(v, _) | Operand::EarlyClobber(v, _) = *op {
                self.write_reg(st, r, Cell::Val(v.0))
                    .map_err(|e| self.fail(e, b, Some(InstPoint::def_pt(i))))?;
            }
        }
        Ok(())
    }
}

/// Verifies `out` against `f` and `env` (spec 05 §4). Returns the first violation.
pub fn verify<F: MachineFunc>(f: &F, env: &MachineEnv, out: &AllocOutput) -> Result<(), RegallocVerifyError> {
    let nb = f.num_blocks();
    let ni = f.num_insts();
    // ---- Shape. ----
    if out.inst_op_start.len() != ni + 1 || out.block_entry_start.len() != nb + 1 {
        return Err(err(VerifyErrorKind::MalformedOutput, "table lengths do not match the function"));
    }
    for i in 0..ni {
        let (s, e) = (out.inst_op_start[i] as usize, out.inst_op_start[i + 1] as usize);
        if e < s || e > out.allocs.len() || e - s != f.operands(Inst(i as u32)).len() {
            return Err(err(VerifyErrorKind::MalformedOutput, format!("operand allocation count mismatch at inst {i}")));
        }
    }
    if out.inst_op_start[ni] as usize != out.allocs.len() {
        return Err(err(VerifyErrorKind::MalformedOutput, "trailing operand allocations"));
    }
    if out.edits.windows(2).any(|w| (w[0].point, w[0].order) >= (w[1].point, w[1].order))
        || out.edits.last().is_some_and(|e| e.point.0 as usize >= 2 * ni)
    {
        return Err(err(VerifyErrorKind::MalformedOutput, "edits not strictly sorted by (point, order) or out of range"));
    }
    // ---- Spill slots. ----
    let t = &out.spill_slots;
    if !t.frame_size.is_multiple_of(env.stack_align.max(1)) {
        return Err(err(VerifyErrorKind::BadSpillSlot, "frame size not stack-aligned"));
    }
    for (k, s) in t.slots.iter().enumerate() {
        let c = s.class.index();
        if s.is_scalable {
            let bank_units = match s.class {
                RegClass::ScalableVec => t.scalable_z_units,
                RegClass::Predicate => t.scalable_p_units,
                _ => {
                    return Err(err(
                        VerifyErrorKind::BadSpillSlot,
                        format!("slot ss{k} marked scalable for non-scalable class {:?}", s.class),
                    ));
                }
            };
            if !env.is_scalable[c]
                || s.offset < 0
                || s.size != env.spill_vscale_units[c]
                || s.align != 1
                || s.offset as u64 + u64::from(s.size) > u64::from(bank_units)
            {
                return Err(err(
                    VerifyErrorKind::BadSpillSlot,
                    format!("scalable slot ss{k} is misaligned, mis-sized or outside its scalable bank"),
                ));
            }
        } else if env.is_scalable[c]
            || s.offset < 0
            || s.size != env.spill_size[c]
            || s.align != env.spill_align[c]
            || !(s.offset as u32).is_multiple_of(s.align)
            || s.offset as u64 + u64::from(s.size) > u64::from(t.frame_size)
            || s.align > t.max_align
        {
            return Err(err(VerifyErrorKind::BadSpillSlot, format!("slot ss{k} is misaligned, mis-sized or outside the frame")));
        }
    }
    let slot_overlap = t
        .slots
        .iter()
        .enumerate()
        .map(|(i, a)| {
            t.slots
                .iter()
                .enumerate()
                .filter(|&(j, b)| {
                    j != i
                        && a.is_scalable == b.is_scalable
                        && (!a.is_scalable || a.class == b.class)
                        && a.offset < b.offset + b.size as i32
                        && b.offset < a.offset + a.size as i32
                })
                .map(|(j, _)| j as u32)
                .collect()
        })
        .collect();
    let alias = (0..PReg::NUM).map(|p| env.alias_mask(PReg(p as u8))).collect();
    let mut class_of = [None; PReg::NUM];
    for class in RegClass::ALL {
        let c = env.class(class);
        for &r in c
            .preferred_caller_saved
            .iter()
            .chain(&c.non_preferred_callee_saved)
            .chain(&c.scratch)
        {
            if r.is_valid() {
                class_of[r.index()] = Some(class);
            }
        }
    }
    let v = V {
        f,
        env,
        out,
        alias,
        class_of,
        callee: env.callee_saved(),
        slot_overlap,
    };

    // ---- Declared entry locations must match liveness exactly. ----
    let live = liveness::compute(f);
    for (bi, head) in live.live_head.iter().enumerate().take(nb) {
        let b = Block(bi as u32);
        let decl = out.entry_locs(b);
        let want: Vec<VReg> = if bi == 0 {
            Vec::new()
        } else {
            head.iter().map(|x| VReg(x as u32)).collect()
        };
        let mut got: Vec<VReg> = decl.iter().map(|d| d.0).collect();
        let sorted = decl.windows(2).all(|w| w[0] < w[1]);
        got.dedup();
        if !sorted || got != want {
            let e = err(VerifyErrorKind::EntryDeclMismatch, "declared entry locations differ from the live-in set");
            return Err(v.fail(e, b, None));
        }
        for &(_, l) in decl {
            let ok = match l {
                Loc::Reg(r) => r.is_valid(),
                Loc::Stack(s) => s.index() < t.slots.len(),
                Loc::Remat => true,
            };
            if !ok {
                return Err(v.fail(err(VerifyErrorKind::MalformedOutput, "bad entry location"), b, None));
            }
        }
    }

    // ---- Per-block abstract execution. ----
    let mut exit: Vec<Option<State>> = vec![None; nb];
    let mut head_edge = vec![false; nb];
    for bi in 0..nb {
        let b = Block(bi as u32);
        let r = f.block_insts(b);
        let preds = f.preds(b);
        let head = 2 * r.start.0;
        let mut ei = out.edits.partition_point(|e| e.point.0 < head);
        let mut st = if bi == 0 {
            v.entry_state(b)
        } else if preds.len() == 1 && f.succs(preds[0]).len() > 1 {
            head_edge[bi] = true;
            let Some(mut st) = exit[preds[0].index()].clone() else {
                return Err(err(VerifyErrorKind::MalformedOutput, "single predecessor not processed before its successor"));
            };
            while ei < out.edits.len() && out.edits[ei].point.0 == head && out.edits[ei].phase() == EditPhase::EdgeIn {
                v.apply_edit(&mut st, &out.edits[ei].edit, head)
                    .map_err(|e| v.fail(e, b, Some(InstPoint(head))))?;
                ei += 1;
            }
            v.check_edge(preds[0], b, &st)?;
            v.entry_state(b)
        } else {
            v.entry_state(b)
        };
        for i in r.iter() {
            v.static_checks(b, i)?;
            let up = 2 * i.0;
            while ei < out.edits.len() && out.edits[ei].point.0 == up {
                if out.edits[ei].phase() == EditPhase::EdgeIn && !head_edge[bi] {
                    return Err(v.fail(err(VerifyErrorKind::MalformedOutput, "EdgeIn edit in a block without a branching predecessor"), b, Some(InstPoint(up))));
                }
                v.apply_edit(&mut st, &out.edits[ei].edit, up).map_err(|e| v.fail(e, b, Some(InstPoint(up))))?;
                ei += 1;
            }
            v.exec_inst(&mut st, b, i)?;
            while ei < out.edits.len() && out.edits[ei].point.0 == up + 1 {
                if i == r.last() && f.succs(b).len() > 1 {
                    return Err(v.fail(
                        err(
                            VerifyErrorKind::MalformedOutput,
                            "edits are not permitted at DefPt of a multi-successor terminator",
                        ),
                        b,
                        Some(InstPoint(up + 1)),
                    ));
                }
                v.apply_edit(&mut st, &out.edits[ei].edit, up + 1)
                    .map_err(|e| v.fail(e, b, Some(InstPoint(up + 1))))?;
                ei += 1;
            }
        }
        exit[bi] = Some(st);
    }
    for (bi, &head) in head_edge.iter().enumerate().skip(1) {
        if head {
            continue;
        }
        let b = Block(bi as u32);
        for &p in f.preds(b) {
            let st = exit[p.index()].as_ref().expect("all blocks processed");
            v.check_edge(p, b, st)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::ClassRegs;
    use crate::output::{PlacedEdit, SpillSlotDesc};
    use crate::testing::TFunc;
    use crate::types::Constraint::Fixed;
    use crate::types::Operand::{Def, Use};
    use crate::types::RegClass::{ScalableVec, Vec128};

    #[test]
    fn aliased_wider_victim_save_reload_preserves_live_vec128_and_rejects_narrow_over_wide() {
        let mut env = MachineEnv::empty();
        env.classes[Vec128.index()] = ClassRegs {
            preferred_caller_saved: vec![PReg(16), PReg(17)],
            non_preferred_callee_saved: vec![],
            scratch: vec![],
        };
        env.classes[ScalableVec.index()] = ClassRegs {
            preferred_caller_saved: vec![PReg(32), PReg(33)],
            non_preferred_callee_saved: vec![],
            scratch: vec![],
        };
        env.aliases.push((PReg(32), PRegSet::empty().with(PReg(16))));
        env.aliases.push((PReg(33), PRegSet::empty().with(PReg(17))));
        env.is_scalable[ScalableVec.index()] = true;
        env.spill_vscale_units[ScalableVec.index()] = 1;
        env.validate().unwrap();

        // Case 1: v0 (Vec128) is live in p16 (v0); an edit group spills z0 (p32, ScalableVec)
        // to emergency Z slot ss0, clobbers p16 (v0) via a Vec128 move from p17, and reloads
        // z0 (p32, ScalableVec) from ss0. `v0` in p16 must still be live afterward!
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let v_live = t.vreg(Vec128);
        let v_other = t.vreg(Vec128);
        t.inst(b0, vec![Def(v_live, Fixed(PReg(16))), Def(v_other, Fixed(PReg(17)))]);
        t.inst(b0, vec![Use(v_live, Fixed(PReg(16))), Use(v_other, Fixed(PReg(17)))]);
        let f = t.finish();

        let mut out = AllocOutput {
            inst_op_start: vec![0, 2, 4],
            allocs: vec![PReg(16), PReg(17), PReg(16), PReg(17)],
            block_entry_start: vec![0, 0],
            ..AllocOutput::default()
        };
        out.spill_slots.slots = vec![SpillSlotDesc {
            offset: 0,
            size: 1,
            align: 1,
            class: ScalableVec,
            is_scalable: true,
        }];
        out.spill_slots.scalable_z_units = 1;
        out.spill_slots.max_align = 1;
        out.edits = vec![
            PlacedEdit {
                point: InstPoint::use_pt(Inst(1)),
                order: PlacedEdit::order_key(EditPhase::Transition, 0),
                edit: Edit::Spill {
                    src: PReg(32),
                    slot: SpillSlot(0),
                    class: ScalableVec,
                },
            },
            PlacedEdit {
                point: InstPoint::use_pt(Inst(1)),
                order: PlacedEdit::order_key(EditPhase::Transition, 1),
                edit: Edit::Move {
                    from: PReg(17),
                    to: PReg(16),
                    class: Vec128,
                },
            },
            PlacedEdit {
                point: InstPoint::use_pt(Inst(1)),
                order: PlacedEdit::order_key(EditPhase::Transition, 2),
                edit: Edit::Reload {
                    slot: SpillSlot(0),
                    dst: PReg(32),
                    class: ScalableVec,
                },
            },
        ];
        verify(&f, &env, &out).expect("wider ScalableVec save/reload must preserve aliased live Vec128");

        // Negative: reloading ss0 into z1 (p33) instead of z0 (p32) must NOT restore p16!
        let mut bad_dst = out.clone();
        bad_dst.edits[2].edit = Edit::Reload {
            slot: SpillSlot(0),
            dst: PReg(33),
            class: ScalableVec,
        };
        assert_eq!(verify(&f, &env, &bad_dst).unwrap_err().kind, VerifyErrorKind::UseMismatch);

        // Case 2 (negative): z0 (ScalableVec) is live in p32; saving/reloading ONLY v0 (p16, Vec128)
        // zeroes upper lanes and MUST fail verification!
        let mut t2 = TFunc::new();
        let b0 = t2.block(0);
        let z_live = t2.vreg(ScalableVec);
        let v_tmp = t2.vreg(Vec128);
        t2.inst(b0, vec![Def(z_live, Fixed(PReg(32))), Def(v_tmp, Fixed(PReg(17)))]);
        t2.inst(b0, vec![Use(z_live, Fixed(PReg(32))), Use(v_tmp, Fixed(PReg(17)))]);
        let f2 = t2.finish();

        let mut out2 = AllocOutput {
            inst_op_start: vec![0, 2, 4],
            allocs: vec![PReg(32), PReg(17), PReg(32), PReg(17)],
            block_entry_start: vec![0, 0],
            ..AllocOutput::default()
        };
        out2.spill_slots.slots = vec![SpillSlotDesc {
            offset: 0,
            size: 16,
            align: 16,
            class: Vec128,
            is_scalable: false,
        }];
        out2.spill_slots.frame_size = 16;
        out2.spill_slots.max_align = 16;
        out2.edits = vec![
            PlacedEdit {
                point: InstPoint::use_pt(Inst(1)),
                order: PlacedEdit::order_key(EditPhase::Transition, 0),
                edit: Edit::Spill {
                    src: PReg(16),
                    slot: SpillSlot(0),
                    class: Vec128,
                },
            },
            PlacedEdit {
                point: InstPoint::use_pt(Inst(1)),
                order: PlacedEdit::order_key(EditPhase::Transition, 1),
                edit: Edit::Move {
                    from: PReg(17),
                    to: PReg(16),
                    class: Vec128,
                },
            },
            PlacedEdit {
                point: InstPoint::use_pt(Inst(1)),
                order: PlacedEdit::order_key(EditPhase::Transition, 2),
                edit: Edit::Reload {
                    slot: SpillSlot(0),
                    dst: PReg(16),
                    class: Vec128,
                },
            },
        ];
        assert_eq!(verify(&f2, &env, &out2).unwrap_err().kind, VerifyErrorKind::UseMismatch);
    }
}
