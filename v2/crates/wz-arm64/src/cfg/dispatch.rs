use wz_ir::{BlockId, CallTarget, Function, Inst, Opcode};

use super::MBlockInfo;

const MAX_BLOCKS: usize = 512;
const CALL_COST: u32 = 24;
const LOAD_COST: u32 = 3;
const INLINE_ARM_COST: u32 = 24;
const TRIVIAL_ARM_COST: u32 = 1;
const UNREACHED: u32 = u32::MAX;
const ONLY_WAY_ON: (u32, u32) = (63, 1);
const PREFERRED: (u32, u32) = (40, 24);

pub(super) struct DispatchPaths {
    cost: Vec<u32>,
    to_dispatch: Vec<u32>,
    returns: Vec<bool>,
    calls: Vec<bool>,
    dispatches: Vec<bool>,
}

fn terminator(f: &Function, bb: BlockId) -> &Inst {
    &f.insts[f.blocks[bb.index()].last_inst.index()]
}

pub(super) fn dispatches(f: &Function, bb: BlockId) -> bool {
    let last = terminator(f, bb);
    last.op == Opcode::TailCall
        && matches!(
            f.aux_calls[last.aux as usize].target,
            CallTarget::Indirect(_)
        )
}

pub(super) fn tail_calls(f: &Function, bb: BlockId) -> bool {
    terminator(f, bb).op == Opcode::TailCall
}

pub(super) fn returns(f: &Function, bb: BlockId) -> bool {
    terminator(f, bb).op == Opcode::Return
}

fn is_call(op: Opcode) -> bool {
    matches!(op, Opcode::Call | Opcode::IndirectCall | Opcode::Invoke)
}

fn landing(blocks: &[MBlockInfo], cost: &[u32], mut b: u32) -> u32 {
    for _ in 0..blocks.len() {
        match blocks[b as usize].succs.as_slice() {
            &[next] if cost[b as usize] == 0 => b = next,
            _ => break,
        }
    }
    b
}

fn block_cost(f: &Function, bb: BlockId) -> u32 {
    f.block_insts(bb)
        .map(|inst| match f.insts[inst.index()].op {
            Opcode::Phi
            | Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::Jump
            | Opcode::Trunc
            | Opcode::ZExt => 0,
            Opcode::Load => LOAD_COST,
            op if is_call(op) => CALL_COST,
            _ => 1,
        })
        .sum()
}

impl DispatchPaths {
    pub(super) fn find(f: &Function, blocks: &[MBlockInfo]) -> Option<Self> {
        if blocks.len() > MAX_BLOCKS
            || !blocks
                .iter()
                .any(|b| b.ir.is_some_and(|ir| dispatches(f, ir)))
        {
            return None;
        }
        let cost = blocks
            .iter()
            .map(|b| b.ir.map_or(0, |ir| block_cost(f, ir)))
            .collect();
        let mut paths = Self {
            cost,
            to_dispatch: Vec::new(),
            dispatches: blocks
                .iter()
                .map(|b| b.ir.is_some_and(|ir| dispatches(f, ir)))
                .collect(),
            returns: blocks
                .iter()
                .map(|b| b.ir.is_some_and(|ir| returns(f, ir)))
                .collect(),
            calls: blocks
                .iter()
                .map(|b| {
                    b.ir.is_some_and(|ir| {
                        f.block_insts(ir)
                            .any(|inst| is_call(f.insts[inst.index()].op))
                    })
                })
                .collect(),
        };
        paths.to_dispatch = paths.costs_to(blocks, |b| paths.dispatches[b]);
        Some(paths)
    }

    fn costs_to(&self, blocks: &[MBlockInfo], is_goal: impl Fn(usize) -> bool) -> Vec<u32> {
        let mut costs: Vec<u32> = (0..blocks.len())
            .map(|b| if is_goal(b) { self.cost[b] } else { UNREACHED })
            .collect();
        let mut changed = true;
        while changed {
            changed = false;
            for b in (0..blocks.len()).rev() {
                let onward = blocks[b].succs.iter().map(|&s| costs[s as usize]).min();
                let through = onward.unwrap_or(UNREACHED).saturating_add(self.cost[b]);
                if through < costs[b] {
                    costs[b] = through;
                    changed = true;
                }
            }
        }
        costs
    }

    fn is_slow_detour(&self, blocks: &[MBlockInfo], arm: u32, join: u32) -> bool {
        let mut seen = vec![false; blocks.len()];
        seen[join as usize] = true;
        seen[arm as usize] = true;
        let mut work = vec![arm as usize];
        while let Some(b) = work.pop() {
            if self.returns[b] || self.calls[b] || blocks[b].loop_depth > 0 {
                return true;
            }
            for &s in &blocks[b].succs {
                if !std::mem::replace(&mut seen[s as usize], true) {
                    work.push(s as usize);
                }
            }
        }
        false
    }

    /// Whether `arm` only leads to a place that other tests give up to as well, although `other`
    /// can dispatch without it.
    fn gives_up(&self, blocks: &[MBlockInfo], arm: u32, other: u32) -> bool {
        let mut fallback = arm;
        while blocks[fallback as usize].preds.len() == 1 {
            let &[next] = blocks[fallback as usize].succs.as_slice() else {
                return false;
            };
            fallback = next;
        }
        if fallback == other || self.to_dispatch[fallback as usize] == UNREACHED {
            return false;
        }
        let mut seen = vec![false; blocks.len()];
        seen[fallback as usize] = true;
        seen[other as usize] = true;
        let mut work = vec![other as usize];
        while let Some(b) = work.pop() {
            if self.dispatches[b] {
                return true;
            }
            for &s in &blocks[b].succs {
                let s = s as usize;
                if !blocks[s].cold && !std::mem::replace(&mut seen[s], true) {
                    work.push(s);
                }
            }
        }
        false
    }

    fn prefers_then(&self, blocks: &[MBlockInfo], then: u32, other: u32) -> Option<bool> {
        let then = landing(blocks, &self.cost, then);
        let other = landing(blocks, &self.cost, other);
        if then == other {
            return None;
        }
        match (
            self.gives_up(blocks, then, other),
            self.gives_up(blocks, other, then),
        ) {
            (true, false) => return Some(false),
            (false, true) => return Some(true),
            _ => {}
        }
        let to_then = self.costs_to(blocks, |b| b == then as usize);
        let to_other = self.costs_to(blocks, |b| b == other as usize);
        let then_joins = to_other[then as usize] != UNREACHED;
        let other_joins = to_then[other as usize] != UNREACHED;
        let stays_inline = |arm: u32, join: u32, to_join: &[u32]| {
            to_join[arm as usize] - self.cost[join as usize] <= INLINE_ARM_COST
                && !self.is_slow_detour(blocks, arm, join)
        };
        match (then_joins, other_joins) {
            (true, true) => None,
            (true, false) => Some(stays_inline(then, other, &to_other)),
            (false, true) => Some(!stays_inline(other, then, &to_then)),
            (false, false) => {
                let trivial = |arm: u32| self.cost[arm as usize] <= TRIVIAL_ARM_COST;
                let (a, b) = (
                    self.to_dispatch[then as usize],
                    self.to_dispatch[other as usize],
                );
                match (trivial(then), trivial(other)) {
                    (true, false) => Some(false),
                    (false, true) => Some(true),
                    _ => (a != b).then_some(a < b),
                }
            }
        }
    }

    pub(super) fn jump_weight(&self, blocks: &[MBlockInfo], from: usize) -> Option<(u32, u32)> {
        let &[to] = blocks[from].succs.as_slice() else {
            return None;
        };
        (blocks[from].loop_depth == 0
            && blocks[to as usize].loop_depth == 0
            && self.to_dispatch[to as usize] != UNREACHED)
            .then_some((to, PREFERRED.0))
    }

    /// Weighs the two arms, taking `guess` unless its likelier arm never dispatches and the
    /// other one does.
    pub(super) fn branch_weights(
        &self,
        blocks: &[MBlockInfo],
        then: u32,
        other: u32,
        guess: Option<(u32, u32)>,
    ) -> Option<(u32, u32)> {
        let flip =
            |first: bool, (hot, cold): (u32, u32)| if first { (hot, cold) } else { (cold, hot) };
        match (
            self.to_dispatch[then as usize] != UNREACHED,
            self.to_dispatch[other as usize] != UNREACHED,
        ) {
            (true, true) => guess.or_else(|| {
                self.prefers_then(blocks, then, other)
                    .map(|first| flip(first, PREFERRED))
            }),
            (false, false) => guess,
            (then_goes_on, _) => guess
                .filter(|&(then_weight, other_weight)| (then_weight > other_weight) == then_goes_on)
                .or_else(|| Some(flip(then_goes_on, ONLY_WAY_ON))),
        }
    }
}

#[cfg(test)]
#[path = "dispatch_tests.rs"]
mod tests;
