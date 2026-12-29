//! Chooses where a value that lives partly on the stack is stored to its spill slot.
//!
//! Storing once, right after the definition, is always correct, but a value defined on a hot path
//! and spilled only on rare ones pays for the store every time. When the places where the value
//! moves from a register to the stack run less often than the definition, it is stored there
//! instead. Stores the slot does not need, because every path already made one, are removed by
//! declaring the slot valid at the block entries concerned.

use crate::analysis::{Analysis, NONE};
use crate::resolve::Piece;
use crate::types::{Loc, VReg};

const MAX_SITES: usize = 24;
const LOOP_ITERATIONS: f64 = 10.0;
const COLD_EDGE_WEIGHT: f64 = 0.02;
const LOOP_EXIT_WEIGHT: f64 = 0.1;
const MAX_FREQUENCY: f64 = 1e9;
/// Sinking must save at least this share of the stores at the definition.
const MAX_REMAINING_SHARE: f64 = 0.75;

/// Marks further values in `lazy` whose spill moves away from their definition and returns them.
pub(crate) fn sink_spills(
    a: &Analysis,
    pieces: &[Vec<Piece>],
    vslot: &[u32],
    lazy: &mut [bool],
) -> Vec<VReg> {
    let mut sunk = Vec::new();
    if !a.sink_spills || vslot.iter().all(|&s| s == NONE) {
        return sunk;
    }
    let frequencies = block_frequencies(a);
    let mut slot = SlotState::new(a.block_insts.len());
    for v in 0..pieces.len() {
        if vslot[v] == NONE || lazy[v] || !matches!(pieces[v].first(), Some(Piece { loc: Loc::Reg(_), .. })) {
            continue;
        }
        slot.compute(a, v, &pieces[v], &[]);
        let at_definition = frequencies[slot.def_block];
        let limit = at_definition * MAX_REMAINING_SHARE;
        if store_cost(a, v, &pieces[v], &slot, &frequencies).is_some_and(|cost| cost < limit) {
            lazy[v] = true;
            sunk.push(VReg(v as u32));
        }
    }
    sunk
}

/// Lists, for each block, the `sunk` values whose slot is written on every path to its entry.
pub(crate) fn stored_at_entry(
    a: &Analysis,
    pieces: &[Vec<Piece>],
    sunk: &[VReg],
    passthrough: &[bool],
) -> Vec<Vec<VReg>> {
    let mut stored = vec![Vec::new(); a.block_insts.len()];
    let mut slot = SlotState::new(a.block_insts.len());
    for &v in sunk {
        slot.compute(a, v.index(), &pieces[v.index()], passthrough);
        for &b in &slot.live_blocks {
            if slot.valid_in[b] {
                stored[b].push(v);
            }
        }
    }
    stored
}

fn loc_at(pieces: &[Piece], point: u32) -> Option<Loc> {
    let i = pieces.partition_point(|p| p.to <= point);
    pieces.get(i).filter(|p| p.from <= point).map(|p| p.loc)
}

fn blocks_of(a: &Analysis, piece: Piece) -> core::ops::RangeInclusive<usize> {
    a.block_of_point(piece.from)..=a.block_of_point(piece.to - 1)
}

/// Relative execution counts from loop depth and coldness, with even odds at other branches.
fn block_frequencies(a: &Analysis) -> Vec<f64> {
    let edge_weight = |from: usize, to: usize| {
        if a.cold[to] && !a.cold[from] {
            COLD_EDGE_WEIGHT
        } else if a.depth[to] < a.depth[from] {
            LOOP_EXIT_WEIGHT
        } else {
            1.0
        }
    };
    let mut frequencies = vec![1.0f64; a.block_insts.len()];
    for b in 1..frequencies.len() {
        let mut frequency = 0.0;
        let mut is_loop_header = false;
        for &pred in &a.preds[b] {
            let pred = pred as usize;
            if pred >= b {
                is_loop_header = true;
                continue;
            }
            let total: f64 = a.succs[pred].iter().map(|&s| edge_weight(pred, s as usize)).sum();
            frequency += frequencies[pred] * edge_weight(pred, b) / total;
        }
        if is_loop_header {
            frequency *= LOOP_ITERATIONS;
        }
        frequencies[b] = frequency.min(MAX_FREQUENCY);
    }
    frequencies
}

/// Where the slot of one value holds that value, if it is stored on every register-to-stack move.
struct SlotState {
    def_block: usize,
    live_blocks: Vec<usize>,
    valid_in: Vec<bool>,
    valid_out: Vec<bool>,
    on_stack: Vec<bool>,
}

impl SlotState {
    fn new(num_blocks: usize) -> Self {
        Self {
            def_block: 0,
            live_blocks: Vec::new(),
            valid_in: vec![false; num_blocks],
            valid_out: vec![false; num_blocks],
            on_stack: vec![false; num_blocks],
        }
    }

    /// `passthrough` blocks move their live values straight from predecessor to successor, so
    /// they write the slot only if the value is on the stack in the successor.
    fn compute(&mut self, a: &Analysis, v: usize, pieces: &[Piece], passthrough: &[bool]) {
        for &b in &self.live_blocks {
            self.valid_in[b] = false;
            self.valid_out[b] = false;
            self.on_stack[b] = false;
        }
        self.live_blocks.clear();
        self.def_block = a.block_of_point(pieces[0].from);
        for &piece in pieces {
            for b in blocks_of(a, piece) {
                if self.live_blocks.last() != Some(&b) {
                    self.live_blocks.push(b);
                }
                self.on_stack[b] |= match passthrough.get(b) {
                    Some(true) => {
                        let succ_start = a.block_start_pt(a.succs[b][0] as usize);
                        matches!(loc_at(pieces, succ_start), Some(Loc::Stack(_)))
                    }
                    _ => matches!(piece.loc, Loc::Stack(_)),
                };
            }
        }
        for &b in &self.live_blocks {
            self.valid_in[b] = b != self.def_block && a.liveness.live_in[b].contains(v);
            self.valid_out[b] = self.valid_in[b] || self.on_stack[b];
        }
        loop {
            let mut changed = false;
            for &b in &self.live_blocks {
                if self.valid_in[b] && !a.preds[b].iter().all(|&p| self.valid_out[p as usize]) {
                    self.valid_in[b] = false;
                    self.valid_out[b] = self.on_stack[b];
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }
}

/// Expected number of stores if `v` is stored on every register-to-stack move that finds its slot
/// not yet written, or `None` if one of them has no place for a store or there are too many.
fn store_cost(
    a: &Analysis,
    v: usize,
    pieces: &[Piece],
    slot: &SlotState,
    frequencies: &[f64],
) -> Option<f64> {
    let mut cost = 0.0;
    let mut sites = 0usize;
    for (i, &piece) in pieces.iter().enumerate() {
        if !matches!(piece.loc, Loc::Stack(_)) {
            continue;
        }
        for b in blocks_of(a, piece) {
            let start = a.block_start_pt(b);
            if piece.from > start {
                let before = pieces[..i].last().filter(|p| p.to == piece.from)?;
                match before.loc {
                    Loc::Stack(_) => continue,
                    Loc::Reg(_) if piece.from % 2 == 0 => {}
                    _ => return None,
                }
                let stored_before = slot.valid_in[b]
                    || pieces[..i]
                        .iter()
                        .rev()
                        .take_while(|p| p.to > start)
                        .any(|p| matches!(p.loc, Loc::Stack(_)));
                if !stored_before {
                    cost += frequencies[b];
                    sites += 1;
                }
                continue;
            }
            if !a.liveness.live_in[b].contains(v) || a.preds[b].is_empty() {
                return None;
            }
            for &pred in &a.preds[b] {
                let pred = pred as usize;
                match loc_at(pieces, a.block_end_pt(pred) - 1)? {
                    Loc::Stack(_) => {}
                    Loc::Reg(_) => {
                        let leaves_by_jump = a.succs[pred].len() == 1;
                        if !leaves_by_jump && a.preds[b].len() > 1 {
                            return None;
                        }
                        if !slot.valid_out[pred] {
                            cost += frequencies[if leaves_by_jump { pred } else { b }];
                            sites += 1;
                        }
                    }
                    Loc::Remat => return None,
                }
            }
        }
        if sites > MAX_SITES {
            return None;
        }
    }
    Some(cost)
}

#[cfg(test)]
mod tests {
    use crate::env::{ClassRegs, MachineEnv};
    use crate::output::Edit;
    use crate::testing::{TFunc, caller_saved_set};
    use crate::types::Constraint::AnyReg;
    use crate::types::Operand::{CallClobberSet, Def, Use};
    use crate::types::RegClass::Gpr64;
    use crate::types::{Block, PReg, VReg};

    fn one_register() -> MachineEnv {
        let mut env = MachineEnv::empty();
        env.classes[Gpr64.index()] = ClassRegs {
            preferred_caller_saved: vec![PReg(0)],
            non_preferred_callee_saved: Vec::new(),
            scratch: vec![PReg(8)],
        };
        env
    }

    /// A loop whose header defines a value and dispatches to `ARMS` arms that meet in a latch.
    struct Dispatch {
        env: MachineEnv,
        func: TFunc,
        header: Block,
        arms: [Block; ARMS],
        latch: Block,
        value: VReg,
    }

    const ARMS: usize = 4;

    impl Dispatch {
        fn new() -> Self {
            let mut func = TFunc::new();
            let entry = func.block(0);
            let header = func.block(1);
            let arms = [(); ARMS].map(|()| func.block(1));
            let latch = func.block(1);
            let back = func.block(1);
            let exit = func.block(0);
            let value = func.vreg(Gpr64);
            func.inst(entry, vec![]);
            func.inst(header, vec![Def(value, AnyReg)]);
            func.inst(header, vec![]);
            func.edge(entry, header);
            for arm in arms {
                func.inst(arm, vec![Use(value, AnyReg)]);
                func.edge(header, arm);
                func.edge(arm, latch);
            }
            func.edge(latch, back);
            func.edge(latch, exit);
            func.edge(back, header);
            func.inst(back, vec![]);
            func.inst(exit, vec![]);
            Self { env: one_register(), func, header, arms, latch, value }
        }

        fn call_and_use(&mut self, block: Block) {
            let clobbers = CallClobberSet(caller_saved_set(&self.env));
            self.func.call(block, vec![clobbers]);
            self.func.inst(block, vec![Use(self.value, AnyReg)]);
        }

        fn spill_blocks(mut self) -> Vec<Block> {
            for block in self.arms.into_iter().chain([self.latch]) {
                self.func.inst(block, vec![]);
            }
            let func = self.func.finish();
            let out = crate::allocate(&func, &self.env).unwrap();
            crate::verify(&func, &self.env, &out).unwrap();
            out.edits
                .iter()
                .filter(|e| matches!(e.edit, Edit::Spill { .. }))
                .map(|e| func.inst_block(e.point.inst()))
                .collect()
        }
    }

    #[test]
    fn a_spill_needed_in_one_arm_moves_there() {
        let mut d = Dispatch::new();
        d.call_and_use(d.arms[2]);
        let arm = d.arms[2];
        assert_eq!(d.spill_blocks(), [arm]);
    }

    #[test]
    fn a_second_call_does_not_store_again() {
        let mut d = Dispatch::new();
        d.call_and_use(d.arms[2]);
        d.call_and_use(d.arms[2]);
        let arm = d.arms[2];
        assert_eq!(d.spill_blocks(), [arm]);
    }

    #[test]
    fn a_spill_needed_on_most_paths_stays_at_the_definition() {
        let mut d = Dispatch::new();
        for arm in d.arms {
            d.call_and_use(arm);
        }
        let header = d.header;
        assert_eq!(d.spill_blocks(), [header]);
    }

    #[test]
    fn a_spill_after_the_arms_meet_stays_at_the_definition() {
        let mut d = Dispatch::new();
        d.call_and_use(d.latch);
        let header = d.header;
        assert_eq!(d.spill_blocks(), [header]);
    }

    #[test]
    fn spills_stay_at_the_definition_when_size_matters() {
        let mut d = Dispatch::new();
        d.func.spill_at_definitions();
        d.call_and_use(d.arms[2]);
        let header = d.header;
        assert_eq!(d.spill_blocks(), [header]);
    }
}
