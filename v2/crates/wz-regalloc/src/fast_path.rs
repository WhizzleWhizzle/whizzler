//! Zero-heap leaf allocator (spec 05 §2).
//!
//! Eligible functions: one block (no predecessors, successors or phis), no calls or
//! clobber sets, at most 64 vregs. All working state lives in fixed-size arrays on the
//! stack; output is written into caller-provided [`AllocOutput`] vectors (which perform
//! no allocation once they have enough capacity). Any situation that would need a
//! spill or an awkward fixed-register shuffle aborts immediately (`false`) and the
//! caller falls back to the full allocator.

use crate::env::MachineEnv;
use crate::func::MachineFunc;
use crate::output::{AllocOutput, Edit, EditPhase, PlacedEdit};
use crate::types::{Block, Constraint, Inst, InstPoint, Operand, PReg, PRegSet, RegClass, VReg};

const NONE8: u8 = u8::MAX;
const NO_USE: u16 = u16::MAX;
const MAX_VREGS: usize = 64;

struct State<'e> {
    env: &'e MachineEnv,
    vreg_to_preg: [u8; MAX_VREGS],
    occupant: [u8; PReg::NUM],
}

impl State<'_> {
    fn is_free(&self, p: PReg) -> bool {
        self.env.alias_mask(p).iter().all(|q| self.occupant[q.index()] == NONE8)
    }

    /// Some vreg occupying `p` or an alias of it.
    fn occupant_of(&self, p: PReg) -> Option<u8> {
        self.env
            .alias_mask(p)
            .iter()
            .map(|q| self.occupant[q.index()])
            .find(|&o| o != NONE8)
    }

    fn place(&mut self, v: VReg, p: PReg) {
        self.vreg_to_preg[v.index()] = p.0;
        self.occupant[p.index()] = v.0 as u8;
    }

    fn release(&mut self, v: VReg) {
        let r = self.vreg_to_preg[v.index()];
        if r != NONE8 {
            self.occupant[r as usize] = NONE8;
            self.vreg_to_preg[v.index()] = NONE8;
        }
    }

    /// First free register of `class` not overlapping `exclude`: `prefer`s first, then
    /// caller-saved, then callee-saved.
    fn pick(&self, class: RegClass, prefer: &[u8], exclude: PRegSet) -> Option<PReg> {
        let c = self.env.class(class);
        let alloc = self.env.allocatable(class);
        prefer
            .iter()
            .filter(|&&p| p != NONE8)
            .map(|&p| PReg(p))
            .filter(|p| alloc.contains(*p))
            .chain(c.preferred_caller_saved.iter().copied())
            .chain(c.non_preferred_callee_saved.iter().copied())
            .find(|&p| !self.env.alias_mask(p).intersects(&exclude) && self.is_free(p))
    }
}

fn push_move(out: &mut AllocOutput, i: u32, seq: &mut u32, from: PReg, to: PReg, class: RegClass) {
    out.edits.push(PlacedEdit {
        point: InstPoint::use_pt(Inst(i)),
        order: PlacedEdit::order_key(EditPhase::Transition, *seq),
        edit: Edit::Move { from, to, class },
    });
    *seq += 1;
}

/// Attempts the fast path. On `false`, `out` is left cleared and the caller must run
/// the full allocator.
pub fn try_allocate<F: MachineFunc>(f: &F, env: &MachineEnv, out: &mut AllocOutput) -> bool {
    out.clear();
    if run(f, env, out) {
        true
    } else {
        out.clear();
        false
    }
}

fn run<F: MachineFunc>(f: &F, env: &MachineEnv, out: &mut AllocOutput) -> bool {
    let b = Block(0);
    if f.num_blocks() != 1 || f.num_vregs() > MAX_VREGS || f.num_insts() >= NO_USE as usize {
        return false;
    }
    if !f.preds(b).is_empty() || !f.succs(b).is_empty() || !f.phis(b).is_empty() {
        return false;
    }
    let range = f.block_insts(b);
    let n = range.len();
    if range.start.0 != 0 || n != f.num_insts() || n == 0 {
        return false;
    }
    let callee = env.callee_saved();

    // ---- Backward scan: last uses and fixed-register hints. ----
    let mut last_use = [NO_USE; MAX_VREGS];
    let mut hint = [NONE8; MAX_VREGS];
    for i in (0..n).rev() {
        let inst = Inst(i as u32);
        if f.is_call(inst) {
            return false;
        }
        let ops = f.operands(inst);
        for op in ops {
            match *op {
                Operand::CallClobberSet(_) => return false,
                Operand::Use(v, c) => {
                    if v.index() >= MAX_VREGS {
                        return false;
                    }
                    if last_use[v.index()] == NO_USE {
                        last_use[v.index()] = i as u16;
                    }
                    if let Constraint::Fixed(p) = c {
                        hint[v.index()] = p.0;
                    }
                }
                Operand::Def(v, _) | Operand::EarlyClobber(v, _) => {
                    if v.index() >= MAX_VREGS {
                        return false;
                    }
                }
            }
        }
        for op in ops {
            if let Operand::Def(v, Constraint::Tied(t)) = *op
                && let Some(Operand::Use(u, _)) = ops.get(t)
                && hint[v.index()] != NONE8
                && last_use[u.index()] == i as u16
            {
                hint[u.index()] = hint[v.index()];
            }
        }
        if let Some((d, s)) = f.is_move(inst)
            && d.index() < MAX_VREGS
            && s.index() < MAX_VREGS
            && hint[d.index()] != NONE8
            && last_use[s.index()] == i as u16
        {
            hint[s.index()] = hint[d.index()];
        }
    }

    // ---- Forward scan. ----
    let mut st = State {
        env,
        vreg_to_preg: [NONE8; MAX_VREGS],
        occupant: [NONE8; PReg::NUM],
    };
    let mut defined = 0u64;
    let mut clobbered = PRegSet::empty();
    for i in 0..n as u32 {
        let inst = Inst(i);
        let ops = f.operands(inst);
        let base = out.allocs.len();
        out.inst_op_start.push(base as u32);
        for _ in ops {
            out.allocs.push(PReg::INVALID);
        }
        let mut seq = 0u32;

        // Validate and collect fixed registers.
        let mut fixed_use = PRegSet::empty();
        let mut fixed_def = PRegSet::empty();
        let mut ec_fixed = PRegSet::empty();
        for (k, op) in ops.iter().enumerate() {
            match *op {
                Operand::Use(v, c) => {
                    if defined & (1 << v.index()) == 0 {
                        return false;
                    }
                    if let Constraint::Fixed(p) = c {
                        if !env.allocatable(f.vreg_class(v)).contains(p) {
                            return false;
                        }
                        // Two different vregs (or one vreg in two registers) fixed here.
                        for o in ops {
                            if let Operand::Use(w, Constraint::Fixed(q)) = *o
                                && ((w != v && env.alias_mask(p).contains(q)) || (w == v && q != p))
                            {
                                return false;
                            }
                        }
                        fixed_use.insert(p);
                    } else if matches!(c, Constraint::Tied(_)) {
                        return false;
                    }
                }
                Operand::Def(v, c) | Operand::EarlyClobber(v, c) => {
                    if defined & (1 << v.index()) != 0 {
                        return false;
                    }
                    let class = f.vreg_class(v);
                    let fixed = match c {
                        Constraint::AnyReg => None,
                        Constraint::Fixed(p) => Some(p),
                        Constraint::Tied(t) => {
                            if matches!(op, Operand::EarlyClobber(..)) || t == k {
                                return false;
                            }
                            match ops.get(t) {
                                Some(Operand::Use(u, cu)) if f.vreg_class(*u) == class => match *cu {
                                    Constraint::Fixed(p) => Some(p),
                                    Constraint::AnyReg => None,
                                    Constraint::Tied(_) => return false,
                                },
                                _ => return false,
                            }
                        }
                    };
                    if let Some(p) = fixed {
                        if !env.allocatable(class).contains(p) || env.alias_mask(p).intersects(&fixed_def) {
                            return false;
                        }
                        fixed_def = fixed_def.union(env.alias_mask(p));
                        if matches!(op, Operand::EarlyClobber(..)) {
                            ec_fixed = ec_fixed.union(env.alias_mask(p));
                        }
                    }
                }
                Operand::CallClobberSet(_) => return false,
            }
        }
        let uses_fixed_on = |w: u8, p: PReg| {
            ops.iter().any(|o| {
                matches!(*o, Operand::Use(x, Constraint::Fixed(q)) if x.0 == u32::from(w) && env.alias_mask(p).contains(q))
            })
        };
        let pinned = fixed_use.union(fixed_def);

        // Step A: vacate fixed-def targets whose occupant must survive (or that are
        // early-clobbered and therefore may not share with any use).
        for p in fixed_def.iter() {
            while let Some(w) = st.occupant_of(p) {
                let must_move = last_use[w as usize] as u32 > i || ec_fixed.contains(p);
                if !must_move {
                    break;
                }
                if uses_fixed_on(w, p) {
                    return false;
                }
                let wv = VReg(u32::from(w));
                let class = f.vreg_class(wv);
                let Some(to) = st.pick(class, &[], pinned) else { return false };
                let from = PReg(st.vreg_to_preg[w as usize]);
                st.release(wv);
                st.place(wv, to);
                push_move(out, i, &mut seq, from, to, class);
            }
        }

        // Step B: fixed uses (rehome the vreg into its fixed register).
        for op in ops {
            let Operand::Use(v, Constraint::Fixed(p)) = *op else { continue };
            if (fixed_def.contains(p) && last_use[v.index()] as u32 > i) || ec_fixed.contains(p) {
                return false;
            }
            if st.vreg_to_preg[v.index()] == p.0 {
                continue;
            }
            while let Some(w) = st.occupant_of(p) {
                if u32::from(w) == v.0 {
                    break;
                }
                let wv = VReg(u32::from(w));
                let class = f.vreg_class(wv);
                let Some(to) = st.pick(class, &[], pinned) else { return false };
                let from = PReg(st.vreg_to_preg[w as usize]);
                st.release(wv);
                st.place(wv, to);
                push_move(out, i, &mut seq, from, to, class);
            }
            let from = PReg(st.vreg_to_preg[v.index()]);
            st.release(v);
            st.place(v, p);
            push_move(out, i, &mut seq, from, p, f.vreg_class(v));
        }

        // Step C: use allocations.
        let mut use_regs = PRegSet::empty();
        for (k, op) in ops.iter().enumerate() {
            if let Operand::Use(v, _) = *op {
                let r = PReg(st.vreg_to_preg[v.index()]);
                out.allocs[base + k] = r;
                use_regs = use_regs.union(env.alias_mask(r));
            }
        }
        let busy = use_regs.union(pinned);

        // Step D: early-clobber defs, before any use is released.
        for (k, op) in ops.iter().enumerate() {
            let Operand::EarlyClobber(v, c) = *op else { continue };
            let class = f.vreg_class(v);
            let r = match c {
                Constraint::Fixed(p) if st.is_free(p) && !use_regs.intersects(&env.alias_mask(p)) => p,
                Constraint::Fixed(_) => return false,
                _ => match st.pick(class, &[hint[v.index()]], busy) {
                    Some(r) => r,
                    None => return false,
                },
            };
            st.place(v, r);
            out.allocs[base + k] = r;
        }

        // Step E: release values whose last use is this instruction.
        for op in ops {
            if let Operand::Use(v, _) = *op
                && last_use[v.index()] as u32 == i
            {
                st.release(v);
            }
        }

        // Step F: defs — tied, then fixed, then free.
        for pass in 0..3 {
            for (k, op) in ops.iter().enumerate() {
                let Operand::Def(v, c) = *op else { continue };
                let class = f.vreg_class(v);
                let tied_fixed = match c {
                    Constraint::Tied(t) => match ops[t] {
                        Operand::Use(_, Constraint::Fixed(p)) => Some(p),
                        _ => None,
                    },
                    _ => None,
                };
                let r = match (pass, c, tied_fixed) {
                    (0, Constraint::Tied(t), None) => {
                        let Operand::Use(u, _) = ops[t] else { return false };
                        let r = out.allocs[base + t];
                        if last_use[u.index()] as u32 == i && st.is_free(r) && !fixed_def.intersects(&env.alias_mask(r)) {
                            r
                        } else {
                            let Some(f2) = st.pick(class, &[], busy) else { return false };
                            push_move(out, i, &mut seq, r, f2, class);
                            out.allocs[base + t] = f2;
                            f2
                        }
                    }
                    (1, Constraint::Fixed(p), _) | (1, Constraint::Tied(_), Some(p)) => {
                        if !st.is_free(p) {
                            return false;
                        }
                        p
                    }
                    (2, Constraint::AnyReg, _) => {
                        let mut prefer = [hint[v.index()], NONE8];
                        if let Some((d, s)) = f.is_move(inst)
                            && d == v
                        {
                            prefer[1] = out.allocs[base + ops.iter().position(|o| *o == Operand::Use(s, Constraint::AnyReg)).unwrap_or(k)].0;
                        }
                        match st.pick(class, &prefer, PRegSet::empty()) {
                            Some(r) => r,
                            None => return false,
                        }
                    }
                    _ => continue,
                };
                st.place(v, r);
                out.allocs[base + k] = r;
            }
        }

        // Dead defs free their register right away; record definitions and clobbers.
        for (k, op) in ops.iter().enumerate() {
            if let Operand::Def(v, _) | Operand::EarlyClobber(v, _) = *op {
                defined |= 1 << v.index();
                let r = out.allocs[base + k];
                if callee.contains(r) {
                    clobbered.insert(r);
                }
                if last_use[v.index()] == NO_USE {
                    st.release(v);
                }
            }
        }
    }
    for e in &out.edits {
        if let Some(r) = e.edit.written_reg()
            && callee.contains(r)
        {
            clobbered.insert(r);
        }
    }
    out.inst_op_start.push(out.allocs.len() as u32);
    out.block_entry_start.push(0);
    out.block_entry_start.push(0);
    out.clobbered_callee_saved = clobbered;
    out.stats.fast_path = true;
    true
}
