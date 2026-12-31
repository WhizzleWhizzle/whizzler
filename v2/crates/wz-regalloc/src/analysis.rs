//! Operand planning, live-interval construction, spill-weight occurrences and fixed
//! register reservations (spec 05 §3.1).
//!
//! Operand model: `Fixed` operands never force a whole live range into one register.
//! Instead the fixed register is *reserved* for exactly the operand's program point(s)
//! (owned by the operand's vreg) and a copy is inserted between the vreg's current
//! location and the fixed register. A vreg whose bundle happens to sit in that register
//! needs no copy (the owner is exempt from its own reservation). Tied defs whose input
//! dies at the instruction are coalesced with the input; otherwise the def's range
//! starts at `UsePt` (like an early clobber) and the input is copied into the def's
//! register before the instruction.

use crate::env::EnvInfo;
use crate::error::RegallocError;
use crate::frequency;
use crate::func::MachineFunc;
use crate::liveness::{self, Liveness};
use crate::types::{Block, Constraint, Inst, Operand, PReg, RegClass, RematKind, VReg};

pub(crate) const NONE: u32 = u32::MAX;

/// Allocation plan for one operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OpPlan {
    /// Register use; reads the vreg's own register at `UsePt`.
    UseReg(VReg),
    /// Fixed use: copied into the fixed register at `UsePt`.
    UseFixed(VReg, PReg),
    /// Input of a non-coalesced tied def (operand index of the def): copied into the
    /// def's register at `UsePt`.
    UseTiedCopy(VReg, u16),
    /// Register def (AnyReg, or tied def coalesced with its dying input).
    DefReg(VReg),
    /// Tied def not coalesced with its input: live from `UsePt`.
    DefTiedNc(VReg),
    /// Fixed def: copied out of the fixed register at `DefPt`.
    DefFixed(VReg, PReg),
    /// Early-clobber register def.
    EcReg(VReg),
    /// Early-clobber fixed def.
    EcFixed(VReg, PReg),
    /// Clobber set.
    Clobber,
}

/// Half-open program-point range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Range {
    pub from: u32,
    pub to: u32,
}

impl Range {
    pub const fn new(from: u32, to: u32) -> Self {
        Self { from, to }
    }
    pub const fn len(self) -> u32 {
        self.to - self.from
    }
}

/// A fixed-register reservation. `owner == NONE` for call clobbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Reservation {
    pub reg: PReg,
    pub range: Range,
    pub owner: u32,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct VInfo {
    pub class: Option<RegClass>,
    /// Sorted, disjoint, non-adjacent live ranges.
    pub ranges: Vec<Range>,
    /// Sorted sub-ranges where the value must be in a register (own register).
    pub req: Vec<Range>,
    /// `(point, weight)` operand occurrences, sorted by point.
    pub occ: Vec<(u32, u64)>,
    /// Fixed register from the highest-priority block among this vreg's operands.
    pub hint: Option<PReg>,
    /// Block priority of `hint` (0 for a cold hint or no hint).
    pub hint_weight: u64,
    pub remat: Option<RematKind>,
    pub cheap_recompute: bool,
}

pub(crate) struct Analysis {
    pub block_insts: Vec<(u32, u32)>,
    pub block_of_inst: Vec<u32>,
    pub depth: Vec<u32>,
    pub cold: Vec<bool>,
    /// Copy of [`MachineFunc::may_sink_spills`].
    pub sink_spills: bool,
    pub liveness: Liveness,
    pub op_start: Vec<u32>,
    pub plans: Vec<OpPlan>,
    pub vregs: Vec<VInfo>,
    pub reservations: Vec<Reservation>,
    /// Instructions with a clobber set or flagged `is_call`, ascending.
    pub calls: Vec<u32>,
    /// A class shares `calls` until the first mask that preserves a caller-saved register.
    full_calls: [Option<Vec<u32>>; RegClass::COUNT],
    /// Exact `(inst, mask)` for instructions carrying an `Operand::CallClobberSet`, ascending.
    pub call_clobbers: Vec<(u32, crate::types::PRegSet)>,
    /// Coalesced tied pairs `(input, def)`.
    pub tied_pairs: Vec<(VReg, VReg, u32)>,
    pub preds: Vec<Vec<u32>>,
    pub succs: Vec<Vec<u32>>,
    /// `phi_edges[b][k]`: `(phi_dest, input)` for every *live* phi of `b` along the edge
    /// from `preds[b][k]`.
    pub phi_edges: Vec<Vec<Vec<(VReg, VReg)>>>,
    /// Live phi destinations of each block.
    pub live_phis: Vec<Vec<VReg>>,
    /// Copy hints `(dst, src, inst)`.
    pub moves: Vec<(VReg, VReg, u32)>,
    /// Zero-extending copy hints `(dst, src, inst)`.
    pub zext_moves: Vec<(VReg, VReg, u32)>,
    /// Per-block occurrence divisor for switch/dispatch-loop arms (`1` outside dispatch arms).
    pub dispatch_arm_div: Vec<u64>,
    /// `true` for loop blocks with `>= 4` successors (switch/dispatch loop headers).
    pub is_dispatch_header: Vec<bool>,
    /// Estimated runs of each block per call of the function.
    pub runs: Vec<f64>,
}

impl Analysis {
    pub fn full_calls(&self, class: RegClass) -> &[u32] {
        self.full_calls[class.index()].as_deref().unwrap_or(&self.calls)
    }

    pub fn block_start_pt(&self, b: usize) -> u32 {
        self.block_insts[b].0 * 2
    }
    pub fn block_end_pt(&self, b: usize) -> u32 {
        self.block_insts[b].1 * 2
    }
    pub fn plans_of(&self, inst: u32) -> &[OpPlan] {
        &self.plans[self.op_start[inst as usize] as usize..self.op_start[inst as usize + 1] as usize]
    }
    pub fn block_of_point(&self, p: u32) -> usize {
        self.block_of_inst[(p / 2) as usize] as usize
    }
}

/// Priority for hints and coalescing. Cold occurrences still cost one unit.
pub(crate) fn block_weight(depth: u32, cold: bool) -> u64 {
    if cold { 0 } else { 10u64.pow(depth.min(6)) }
}

pub(crate) fn analyze<F: MachineFunc>(f: &F, info: &EnvInfo) -> Result<Analysis, RegallocError> {
    let nb = f.num_blocks();
    let ni = f.num_insts();
    let nv = f.num_vregs();
    let liveness = liveness::compute(f);
    if !liveness.live_in[0].is_empty() {
        let v = liveness.live_in[0].iter().next().unwrap_or(0);
        return Err(RegallocError::input(
            Some(Block(0)),
            None,
            format!("v{v} is used without a dominating definition"),
        ));
    }

    let mut block_insts = Vec::with_capacity(nb);
    let mut block_of_inst = vec![0u32; ni];
    let mut depth = Vec::with_capacity(nb);
    let mut cold = Vec::with_capacity(nb);
    for bi in 0..nb {
        let b = Block(bi as u32);
        let r = f.block_insts(b);
        block_insts.push((r.start.0, r.end.0));
        for i in r.start.0..r.end.0 {
            block_of_inst[i as usize] = bi as u32;
        }
        let is_cold = f.is_cold(b);
        cold.push(is_cold);
        depth.push(if is_cold { 0 } else { f.loop_depth(b) });
    }

    let mut op_start = Vec::with_capacity(ni + 1);
    let mut total = 0u32;
    for i in 0..ni {
        op_start.push(total);
        total += f.operands(Inst(i as u32)).len() as u32;
    }
    op_start.push(total);
    let mut plans = vec![OpPlan::Clobber; total as usize];

    // ---- Backward interval construction (also decides tied plans). ----
    let mut rev_ranges: Vec<Vec<Range>> = vec![Vec::new(); nv];
    let mut cur_end = vec![NONE; nv];
    let mut tied_pairs = Vec::new();
    let mut claimed: Vec<VReg> = Vec::new();
    for bi in (0..nb).rev() {
        let (bs, be) = block_insts[bi];
        let mut live = liveness.live_out[bi].clone();
        for v in live.iter() {
            cur_end[v] = be * 2;
        }
        for i in (bs..be).rev() {
            let ops = f.operands(Inst(i));
            let base = op_start[i as usize] as usize;
            claimed.clear();
            for (k, op) in ops.iter().enumerate() {
                let (v, plan, start) = match *op {
                    Operand::Def(v, Constraint::AnyReg) => (v, OpPlan::DefReg(v), 2 * i + 1),
                    Operand::Def(v, Constraint::Fixed(p)) => (v, OpPlan::DefFixed(v, p), 2 * i + 1),
                    Operand::Def(v, Constraint::Tied(t)) => {
                        let Operand::Use(u, cu) = ops[t] else {
                            return Err(RegallocError::input(None, Some(Inst(i)), "bad tied operand"));
                        };
                        if let Constraint::Fixed(p) = cu {
                            (v, OpPlan::DefFixed(v, p), 2 * i + 1)
                        } else if !live.contains(u.index()) && !claimed.contains(&u) {
                            claimed.push(u);
                            plans[base + t] = OpPlan::UseReg(u);
                            tied_pairs.push((u, v, i));
                            (v, OpPlan::DefReg(v), 2 * i + 1)
                        } else {
                            plans[base + t] = OpPlan::UseTiedCopy(u, k as u16);
                            (v, OpPlan::DefTiedNc(v), 2 * i)
                        }
                    }
                    Operand::EarlyClobber(v, Constraint::Fixed(p)) => (v, OpPlan::EcFixed(v, p), 2 * i),
                    Operand::EarlyClobber(v, _) => (v, OpPlan::EcReg(v), 2 * i),
                    _ => continue,
                };
                plans[base + k] = plan;
                let vi = v.index();
                if cur_end[vi] != NONE {
                    rev_ranges[vi].push(Range::new(start, cur_end[vi]));
                    cur_end[vi] = NONE;
                } else if !matches!(plan, OpPlan::DefFixed(..) | OpPlan::EcFixed(..)) {
                    rev_ranges[vi].push(Range::new(start, 2 * i + 2));
                }
                live.remove(vi);
            }
            for (k, op) in ops.iter().enumerate() {
                match *op {
                    Operand::Use(u, c) => {
                        let slot = &mut plans[base + k];
                        if !matches!(*slot, OpPlan::UseReg(_) | OpPlan::UseTiedCopy(..)) {
                            *slot = match c {
                                Constraint::Fixed(p) => OpPlan::UseFixed(u, p),
                                _ => OpPlan::UseReg(u),
                            };
                        }
                        if !live.contains(u.index()) {
                            live.insert(u.index());
                            cur_end[u.index()] = 2 * i + 1;
                        }
                    }
                    Operand::CallClobberSet(_) => plans[base + k] = OpPlan::Clobber,
                    _ => {}
                }
            }
        }
        let b = Block(bi as u32);
        for &v in f.phis(b) {
            if live.contains(v.index()) {
                rev_ranges[v.index()].push(Range::new(bs * 2, cur_end[v.index()]));
                cur_end[v.index()] = NONE;
                live.remove(v.index());
            }
        }
        for v in live.iter() {
            rev_ranges[v].push(Range::new(bs * 2, cur_end[v]));
            cur_end[v] = NONE;
        }
        debug_assert!(live == liveness.live_in[bi]);
    }

    let mut vregs: Vec<VInfo> = (0..nv)
        .map(|v| {
            let mut ranges: Vec<Range> = Vec::with_capacity(rev_ranges[v].len());
            for r in rev_ranges[v].iter().rev() {
                match ranges.last_mut() {
                    Some(last) if last.to == r.from => last.to = r.to,
                    _ => ranges.push(*r),
                }
            }
            VInfo {
                class: Some(f.vreg_class(VReg(v as u32))),
                ranges,
                remat: f.remat(VReg(v as u32)),
                cheap_recompute: f.is_cheap_recompute(VReg(v as u32)),
                ..Default::default()
            }
        })
        .collect();

    // ---- Forward pass: occurrences, required ranges, hints, reservations, calls. ----
    let mut reservations = Vec::new();
    let mut calls = Vec::new();
    let mut full_calls: [Option<Vec<u32>>; RegClass::COUNT] = Default::default();
    let callers = info.allocatable.map(|regs| regs.difference(info.callee_saved));
    let mut call_clobbers = Vec::new();
    for i in 0..ni as u32 {
        let bi = block_of_inst[i as usize] as usize;
        let w = block_weight(depth[bi], cold[bi]);
        let base = op_start[i as usize] as usize;
        let ops = f.operands(Inst(i));
        let mut fixed_def_regs = crate::types::PRegSet::empty();
        let mut has_mask = false;
        for &plan in &plans[base..base + ops.len()] {
            let (v, point, units, req, fixed) = match plan {
                OpPlan::UseReg(v) => (v, 2 * i, 2, Some(Range::new(2 * i, 2 * i + 1)), None),
                OpPlan::UseFixed(v, p) => (v, 2 * i, 3, None, Some((p, Range::new(2 * i, 2 * i + 1)))),
                OpPlan::UseTiedCopy(v, _) => (v, 2 * i, 2, None, None),
                OpPlan::DefReg(v) => (v, 2 * i + 1, 2, Some(Range::new(2 * i + 1, 2 * i + 2)), None),
                OpPlan::DefTiedNc(v) => (v, 2 * i + 1, 2, Some(Range::new(2 * i, 2 * i + 2)), None),
                OpPlan::DefFixed(v, p) => (v, 2 * i + 1, 3, None, Some((p, Range::new(2 * i + 1, 2 * i + 2)))),
                OpPlan::EcReg(v) => (v, 2 * i, 2, Some(Range::new(2 * i, 2 * i + 2)), None),
                OpPlan::EcFixed(v, p) => (v, 2 * i, 3, None, Some((p, Range::new(2 * i, 2 * i + 2)))),
                OpPlan::Clobber => {
                    has_mask = true;
                    continue;
                }
            };
            let vi = &mut vregs[v.index()];
            if !vi.ranges.is_empty() {
                vi.occ.push((point, (w * units).max(1)));
            }
            if let Some(r) = req
                && vi.req.last() != Some(&r)
            {
                vi.req.push(r);
            }
            if let Some((p, r)) = fixed {
                if vi.hint.is_none() || w > vi.hint_weight {
                    vi.hint = Some(p);
                    vi.hint_weight = w;
                }
                reservations.push(Reservation {
                    reg: p,
                    range: r,
                    owner: v.0,
                });
                if r.to == 2 * i + 2 {
                    fixed_def_regs = fixed_def_regs.union(info.alias_masks[p.index()]);
                }
            }
        }
        let mut inst_clobber_mask = crate::types::PRegSet::empty();
        for op in ops {
            if let Operand::CallClobberSet(mask) = *op {
                inst_clobber_mask = inst_clobber_mask.union(mask);
                for p in mask.iter() {
                    if info.class_of[p.index()].is_none() || fixed_def_regs.contains(p) {
                        continue;
                    }
                    reservations.push(Reservation {
                        reg: p,
                        range: Range::new(2 * i + 1, 2 * i + 2),
                        owner: NONE,
                    });
                }
            }
        }
        if !inst_clobber_mask.is_empty() {
            call_clobbers.push((i, inst_clobber_mask));
        }
        if has_mask || f.is_call(Inst(i)) {
            // Keep flag-only calls conservative. Use the union of explicit masks, including
            // registers whose clobber reservations were subsumed by fixed definitions.
            for (filtered, regs) in full_calls.iter_mut().zip(&callers) {
                if has_mask && !regs.difference(inst_clobber_mask).is_empty() {
                    filtered.get_or_insert_with(|| calls.clone());
                } else if let Some(list) = filtered {
                    list.push(i);
                }
            }
            calls.push(i);
        }
    }
    // Phi occurrences.
    for bi in 0..nb {
        let b = Block(bi as u32);
        for (k, &p) in f.preds(b).iter().enumerate() {
            let pw = (block_weight(depth[p.index()], cold[p.index()]) * 2).max(1);
            let pt = block_insts[p.index()].1 * 2 - 1;
            for (&d, &u) in f.phis(b).iter().zip(f.phi_inputs(b, k)) {
                if !vregs[d.index()].ranges.is_empty() {
                    vregs[u.index()].occ.push((pt, pw));
                }
            }
        }
        let sw = (block_weight(depth[bi], cold[bi]) * 2).max(1);
        for &d in f.phis(b) {
            if !vregs[d.index()].ranges.is_empty() {
                vregs[d.index()].occ.push((block_insts[bi].0 * 2, sw));
            }
        }
    }
    for v in &mut vregs {
        v.occ.sort_unstable();
    }

    let mut preds = Vec::with_capacity(nb);
    let mut succs = Vec::with_capacity(nb);
    let mut phi_edges = Vec::with_capacity(nb);
    let mut live_phis = Vec::with_capacity(nb);
    for bi in 0..nb {
        let b = Block(bi as u32);
        preds.push(f.preds(b).iter().map(|p| p.0).collect::<Vec<_>>());
        succs.push(f.succs(b).iter().map(|p| p.0).collect::<Vec<_>>());
        let live: Vec<VReg> = f
            .phis(b)
            .iter()
            .copied()
            .filter(|d| !vregs[d.index()].ranges.is_empty())
            .collect();
        let edges = (0..f.preds(b).len())
            .map(|k| {
                f.phis(b)
                    .iter()
                    .zip(f.phi_inputs(b, k))
                    .filter(|(d, _)| !vregs[d.index()].ranges.is_empty())
                    .map(|(&d, &u)| (d, u))
                    .collect()
            })
            .collect();
        phi_edges.push(edges);
        live_phis.push(live);
    }
    let moves = (0..ni as u32)
        .filter_map(|i| f.is_move(Inst(i)).map(|(d, s)| (d, s, i)))
        .collect();
    let zext_moves = (0..ni as u32)
        .filter_map(|i| f.is_zext_move(Inst(i)).map(|(d, s)| (d, s, i)))
        .collect();

    // Identify wide switch/dispatch loops (`depth > 0 && succs.len() >= 4`) and mark
    // single-predecessor arm subtrees so live-through dispatch state outranks per-arm temps.
    let mut is_dispatch_header = vec![false; nb];
    let mut dispatch_arm_div = vec![1u64; nb];
    for bi in 0..nb {
        if depth[bi] > 0 && succs[bi].len() >= 4 {
            is_dispatch_header[bi] = true;
            let div = (succs[bi].len() as u64).min(16);
            let mut stack: Vec<usize> = Vec::new();
            for &s in &succs[bi] {
                let si = s as usize;
                if si != bi
                    && depth[si] == depth[bi]
                    && preds[si].len() == 1
                    && dispatch_arm_div[si] < div
                {
                    dispatch_arm_div[si] = div;
                    stack.push(si);
                }
            }
            while let Some(cur) = stack.pop() {
                for &ns in &succs[cur] {
                    let ni_b = ns as usize;
                    if ni_b != bi
                        && !is_dispatch_header[ni_b]
                        && depth[ni_b] == depth[bi]
                        && preds[ni_b].len() == 1
                        && dispatch_arm_div[ni_b] < div
                    {
                        dispatch_arm_div[ni_b] = div;
                        stack.push(ni_b);
                    }
                }
            }
        }
    }

    let cold: Vec<bool> = (0..nb).map(|bi| f.is_cold(Block(bi as u32))).collect();
    let runs = frequency::estimate(&succs, &preds, &depth, &cold);

    Ok(Analysis {
        block_insts,
        block_of_inst,
        depth,
        cold,
        sink_spills: f.may_sink_spills(),
        liveness,
        op_start,
        plans,
        vregs,
        reservations,
        calls,
        full_calls,
        call_clobbers,
        tied_pairs,
        preds,
        succs,
        phi_edges,
        live_phis,
        moves,
        zext_moves,
        dispatch_arm_div,
        is_dispatch_header,
        runs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{TFunc, caller_saved_set, test_env};
    use crate::types::Constraint::{AnyReg, Fixed, Tied};
    use crate::types::Operand::{CallClobberSet, Def, EarlyClobber, Use};
    use crate::types::RegClass::Gpr64;

    fn analyze_t(f: &crate::testing::TestFunc) -> Analysis {
        let env = test_env();
        analyze(f, &EnvInfo::new(&env)).unwrap()
    }

    fn r(from: u32, to: u32) -> Range {
        Range::new(from, to)
    }

    #[test]
    fn straight_line_intervals() {
        let mut t = TFunc::new();
        let b = t.block(0);
        let a = t.vreg(Gpr64);
        let c = t.vreg(Gpr64);
        let d = t.vreg(Gpr64);
        let e = t.vreg(Gpr64);
        let dead = t.vreg(Gpr64);
        let dead_fixed = t.vreg(Gpr64);
        t.inst(b, vec![Def(a, AnyReg)]); // i0
        t.inst(b, vec![Use(a, AnyReg), EarlyClobber(c, AnyReg)]); // i1
        t.inst(b, vec![Use(a, AnyReg), Use(c, AnyReg), Def(d, Tied(1))]); // i2: c dies -> coalesced
        t.inst(b, vec![Use(a, AnyReg), Def(e, Tied(0)), Def(dead, AnyReg), Def(dead_fixed, Fixed(PReg(3)))]); // i3: a lives -> not coalesced
        t.inst(b, vec![Use(a, AnyReg), Use(d, AnyReg), Use(e, AnyReg)]); // i4
        let f = t.finish();
        let an = analyze_t(&f);
        assert_eq!(an.vregs[a.index()].ranges, vec![r(1, 9)]);
        assert_eq!(an.vregs[c.index()].ranges, vec![r(2, 5)], "early clobber starts at UsePt");
        assert_eq!(an.vregs[d.index()].ranges, vec![r(5, 9)]);
        assert_eq!(an.vregs[e.index()].ranges, vec![r(6, 9)], "non-coalesced tied def starts at UsePt");
        assert_eq!(an.vregs[dead.index()].ranges, vec![r(7, 8)]);
        assert!(an.vregs[dead_fixed.index()].ranges.is_empty());
        assert_eq!(an.tied_pairs, vec![(c, d, 2)]);
        assert_eq!(an.plans_of(3)[0], OpPlan::UseTiedCopy(a, 1));
        assert_eq!(an.plans_of(3)[1], OpPlan::DefTiedNc(e));
        // Required-register sub-ranges.
        assert_eq!(an.vregs[c.index()].req, vec![r(2, 4), r(4, 5)]);
        assert_eq!(an.vregs[e.index()].req, vec![r(6, 8), r(8, 9)]);
    }

    #[test]
    fn loop_intervals_cover_the_whole_loop() {
        // b0: def x ; b1 (loop): use x ; br b2/b3 ; b2: jump b1 ; b3: ret
        let mut t = TFunc::new();
        let b0 = t.block(0);
        let b1 = t.block(1);
        let b2 = t.block(1);
        let b3 = t.block(0);
        let x = t.vreg(Gpr64);
        let y = t.vreg(Gpr64);
        t.inst(b0, vec![Def(x, AnyReg)]); // i0
        t.inst(b0, vec![Def(y, AnyReg)]); // i1
        t.inst(b0, vec![]); // i2
        t.inst(b1, vec![Use(x, AnyReg)]); // i3
        t.inst(b2, vec![]); // i4
        t.inst(b3, vec![Use(y, AnyReg)]); // i5
        t.edge(b0, b1);
        t.edge(b1, b2);
        t.edge(b1, b3);
        t.edge(b2, b1);
        let an = analyze_t(&t.finish());
        // x is live around the back edge: through b1 and b2 entirely.
        assert_eq!(an.vregs[x.index()].ranges, vec![r(1, 10)]);
        assert_eq!(an.vregs[y.index()].ranges, vec![r(3, 11)]);
        assert_eq!(an.depth, vec![0, 1, 1, 0]);
        // Occurrence weights scale with 10^depth.
        assert_eq!(an.vregs[x.index()].occ, vec![(1, 2), (6, 20)]);
    }

    #[test]
    fn reservations_for_fixed_operands_and_clobbers() {
        let env = test_env();
        let clob = caller_saved_set(&env);
        let mut t = TFunc::new();
        let b = t.block(0);
        let a = t.vreg(Gpr64);
        let ret = t.vreg(Gpr64);
        t.inst(b, vec![Def(a, Fixed(PReg(1)))]); // i0
        t.call(b, vec![Use(a, Fixed(PReg(0))), Def(ret, Fixed(PReg(0))), CallClobberSet(clob)]); // i1
        t.inst(b, vec![Use(ret, AnyReg)]); // i2
        let an = analyze_t(&t.finish());
        let res = |reg: u8| -> Vec<(u32, u32, u32)> {
            an.reservations
                .iter()
                .filter(|x| x.reg == PReg(reg))
                .map(|x| (x.range.from, x.range.to, x.owner))
                .collect()
        };
        assert_eq!(res(1), vec![(1, 2, a.0), (3, 4, NONE)]);
        // p0: fixed use of a at UsePt(1), fixed def of ret at DefPt(1); the clobber of p0
        // is subsumed by the fixed def.
        assert_eq!(res(0), vec![(2, 3, a.0), (3, 4, ret.0)]);
        // Call clobbers occupy [DefPt, DefPt + 1) on every other caller-saved register.
        for p in 2..=5 {
            assert_eq!(res(p), vec![(3, 4, NONE)]);
        }
        assert!(res(6).is_empty(), "callee-saved registers are not clobbered");
        assert_eq!(an.calls, vec![1]);
    }
}
