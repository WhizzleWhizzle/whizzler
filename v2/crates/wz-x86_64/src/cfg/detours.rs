//! Branch arms that are less likely than their sibling although no weight says so.
//!
//! Two shapes are recognised:
//! - a short test that either joins the sibling's path again or goes to a cold block, such as
//!   the "was it the last reference" check next to a plain decrement;
//! - in a function that dispatches through an indirect tail call, a block that only leaves the
//!   dispatch chain for a slow path, by returning or by a direct tail call.

use wz_ir::{BlockId, Function, Opcode};

use super::MBlockInfo;
use super::dispatch::{dispatches, returns, tail_calls};

const SHORT_TEST: usize = 4;
const MAX_HOPS: usize = 8;

/// What [`Detours::find`] learned about the machine blocks of one function.
pub(super) struct Detours {
    avoided_arm: Vec<Option<u32>>,
    is_detour: Vec<bool>,
}

impl Detours {
    /// Looks at every two-way branch that has no explicit weights.
    pub(super) fn find(
        f: &Function,
        blocks: &[MBlockInfo],
        has_weights: impl Fn(BlockId) -> bool,
    ) -> Self {
        let in_dispatch_chain = blocks
            .iter()
            .any(|b| b.ir.is_some_and(|ir| dispatches(f, ir)));
        let avoided_arm: Vec<Option<u32>> = blocks
            .iter()
            .map(|block| {
                let is_open = block
                    .ir
                    .is_some_and(|ir| branches(f, ir) && !has_weights(ir));
                match block.succs.as_slice() {
                    &[a, b] if is_open => less_likely_arm(f, blocks, a, b, in_dispatch_chain),
                    _ => None,
                }
            })
            .collect();
        let is_detour = blocks_behind(blocks, &avoided_arm);
        Self {
            avoided_arm,
            is_detour,
        }
    }

    pub(super) fn avoids(&self, from: usize, to: usize) -> bool {
        self.avoided_arm[from] == Some(to as u32)
    }

    pub(super) fn decides(&self, from: u32) -> bool {
        self.avoided_arm[from as usize].is_some()
    }

    /// Whether every way into `block` takes a less likely arm or comes from a cold block.
    pub(super) fn contains(&self, block: usize) -> bool {
        self.is_detour[block]
    }
}

fn blocks_behind(blocks: &[MBlockInfo], avoided_arm: &[Option<u32>]) -> Vec<bool> {
    let mut is_detour = vec![false; blocks.len()];
    for b in 1..blocks.len() {
        is_detour[b] =
            blocks[b].preds.iter().map(|&p| p as usize).all(|p| {
                p < b && (is_detour[p] || blocks[p].cold || avoided_arm[p] == Some(b as u32))
            });
    }
    is_detour
}

fn less_likely_arm(
    f: &Function,
    blocks: &[MBlockInfo],
    a: u32,
    b: u32,
    in_dispatch_chain: bool,
) -> Option<u32> {
    let leaves = |arm: u32| in_dispatch_chain && leaves_dispatch_chain(f, blocks, arm);
    match (leaves(a), leaves(b)) {
        (true, false) => Some(a),
        (false, true) => Some(b),
        _ if joins_or_turns_cold(f, blocks, a, b) => Some(a),
        _ if joins_or_turns_cold(f, blocks, b, a) => Some(b),
        _ => None,
    }
}

fn branches(f: &Function, block: BlockId) -> bool {
    let last = f.blocks[block.index()].last_inst;
    last.is_valid() && f.insts[last.index()].op == Opcode::Branch
}

fn only_jumps(f: &Function, block: &MBlockInfo) -> bool {
    block.ir.is_none_or(|ir| {
        let first = f.blocks[ir.index()].first_inst;
        first.is_valid() && f.insts[first.index()].op == Opcode::Jump
    })
}

/// Follows edge splits and blocks that only jump on, up to [`MAX_HOPS`] of them.
fn landing(f: &Function, blocks: &[MBlockInfo], mut b: u32) -> u32 {
    for _ in 0..MAX_HOPS {
        let block = &blocks[b as usize];
        if !only_jumps(f, block) || block.succs.is_empty() {
            break;
        }
        b = block.succs[0];
    }
    b
}

fn leaves_dispatch_chain(f: &Function, blocks: &[MBlockInfo], arm: u32) -> bool {
    blocks[landing(f, blocks, arm) as usize]
        .ir
        .is_some_and(|ir| returns(f, ir) || (tail_calls(f, ir) && !dispatches(f, ir)))
}

fn joins_or_turns_cold(f: &Function, blocks: &[MBlockInfo], test: u32, sibling: u32) -> bool {
    let (test, sibling) = (&blocks[test as usize], &blocks[sibling as usize]);
    let (&[a, b], &[after_sibling]) = (test.succs.as_slice(), sibling.succs.as_slice()) else {
        return false;
    };
    let is_short = test
        .ir
        .is_some_and(|ir| f.block_insts(ir).nth(SHORT_TEST).is_none());
    if !is_short || test.preds.len() != 1 || sibling.preds.len() != 1 || sibling.cold {
        return false;
    }
    let joined = landing(f, blocks, after_sibling);
    let is_cold = |arm: u32| blocks[arm as usize].cold;
    let joins = |arm: u32| !is_cold(arm) && landing(f, blocks, arm) == joined;
    (is_cold(a) && joins(b)) || (is_cold(b) && joins(a))
}
