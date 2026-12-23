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
use crate::types::{Block, Constraint, Inst, InstPoint, Loc, Operand, PReg, PRegSet, SpillSlot, VReg};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cell {
    Undef,
    Val(u32),
    /// Killed by a clobber set at this point.
    Clobbered(u32),
    /// Bytes overwritten through an overlapping slot at this point.
    Overwritten(u32),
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
            Edit::Spill { src, slot, .. } => {
                self.slot_ok(slot)?;
                if !src.is_valid() {
                    return Err(err(VerifyErrorKind::MalformedOutput, "spill from invalid register"));
                }
                let c = st.regs[src.index()];
                self.write_slot(st, slot, c, pt);
                Ok(())
            }
            Edit::Reload { slot, dst, .. } => {
                self.slot_ok(slot)?;
                let c = st.slots[slot.index()];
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
                    for q in self.alias[p.index()].iter() {
                        st.regs[q.index()] = Cell::Clobbered(2 * i.0 + 1);
                    }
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
        if s.offset < 0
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
                .filter(|&(j, b)| j != i && a.offset < b.offset + b.size as i32 && b.offset < a.offset + a.size as i32)
                .map(|(j, _)| j as u32)
                .collect()
        })
        .collect();
    let alias = (0..PReg::NUM).map(|p| env.alias_mask(PReg(p as u8))).collect();
    let v = V {
        f,
        env,
        out,
        alias,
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
