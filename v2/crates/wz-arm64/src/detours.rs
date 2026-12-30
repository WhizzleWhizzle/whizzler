//! Branch arms that are less likely than their sibling although nothing says so.
//!
//! Two shapes are recognised:
//! - a short test that either joins the sibling's path again or goes to a cold block, such as
//!   the "was it the last reference" check next to a plain decrement;
//! - in a function that dispatches through an indirect tail call, a block that only leaves the
//!   dispatch chain for a slow path, by returning or by a direct tail call.

use wz_ir::{CallTarget, Function, Opcode};

use crate::cfg::MBlockInfo;

const SHORT_TEST: usize = 4;

/// What [`find`] learned about the machine blocks of one function.
pub(crate) struct Detours {
    /// The less likely successor of each block.
    avoided: Vec<Option<u32>>,
    /// Blocks that are only reached through a less likely edge.
    pub(crate) blocks: Vec<bool>,
}

impl Detours {
    pub(crate) fn avoids(&self, from: u32, to: u32) -> bool {
        self.avoided[from as usize] == Some(to)
    }

    pub(crate) fn decides(&self, from: u32) -> bool {
        self.avoided[from as usize].is_some()
    }
}

fn last_op(f: &Function, block: &MBlockInfo) -> Option<(Opcode, bool)> {
    let last = f.blocks[block.ir?.index()].last_inst;
    if !last.is_valid() {
        return None;
    }
    let inst = &f.insts[last.index()];
    let direct = inst.op == Opcode::TailCall
        && f.aux_calls
            .get(inst.aux as usize)
            .is_some_and(|call| matches!(call.target, CallTarget::Direct(_)));
    Some((inst.op, direct))
}

/// Follows edge splits and blocks that only jump on.
fn landing(f: &Function, blocks: &[MBlockInfo], mut b: u32) -> u32 {
    for _ in 0..blocks.len() {
        let block = &blocks[b as usize];
        let empty = block.ir.is_none_or(|ir| {
            let block = &f.blocks[ir.index()];
            block.first_inst == block.last_inst
        });
        if !empty || block.succs.len() != 1 {
            break;
        }
        b = block.succs[0];
    }
    b
}

fn leaves_dispatch(f: &Function, block: &MBlockInfo) -> bool {
    block.succs.is_empty()
        && match last_op(f, block) {
            Some((Opcode::TailCall, direct)) => direct,
            Some((Opcode::Return, _)) => true,
            _ => false,
        }
}

fn joins_or_turns_cold(f: &Function, blocks: &[MBlockInfo], test: u32, sibling: u32) -> bool {
    let (block, sibling) = (&blocks[test as usize], &blocks[sibling as usize]);
    let (&[a, b], &[joined]) = (block.succs.as_slice(), sibling.succs.as_slice()) else {
        return false;
    };
    let short = block
        .ir
        .is_some_and(|ir| f.block_insts(ir).take(SHORT_TEST + 1).count() <= SHORT_TEST);
    if !short || block.preds.len() != 1 || sibling.preds.len() != 1 || sibling.cold {
        return false;
    }
    let joined = landing(f, blocks, joined);
    let is_cold = |b: u32| blocks[b as usize].cold;
    let joins = |b: u32| !is_cold(b) && landing(f, blocks, b) == joined;
    (is_cold(a) && joins(b)) || (is_cold(b) && joins(a))
}

/// Finds the less likely arms among the two-way branches whose machine block `is_open`.
pub(crate) fn find(
    f: &Function,
    blocks: &[MBlockInfo],
    is_open: impl Fn(&MBlockInfo) -> bool,
) -> Detours {
    let dispatches = blocks
        .iter()
        .any(|b| matches!(last_op(f, b), Some((Opcode::TailCall, false))));
    let mut avoided = vec![None; blocks.len()];
    for (u, block) in blocks.iter().enumerate() {
        let &[a, b] = block.succs.as_slice() else {
            continue;
        };
        if a == b || !is_open(block) || !matches!(last_op(f, block), Some((Opcode::Branch, _))) {
            continue;
        }
        let leaves =
            |s: u32| dispatches && leaves_dispatch(f, &blocks[landing(f, blocks, s) as usize]);
        avoided[u] = match (leaves(a), leaves(b)) {
            (true, false) => Some(a),
            (false, true) => Some(b),
            (true, true) => None,
            (false, false) if joins_or_turns_cold(f, blocks, a, b) => Some(a),
            (false, false) if joins_or_turns_cold(f, blocks, b, a) => Some(b),
            (false, false) => None,
        };
    }

    let mut unlikely = vec![false; blocks.len()];
    for b in 1..blocks.len() {
        let mut preds = blocks[b].preds.iter().copied().peekable();
        unlikely[b] = preds.peek().is_some()
            && preds.all(|p| {
                (p as usize) < b
                    && (unlikely[p as usize]
                        || blocks[p as usize].cold
                        || avoided[p as usize] == Some(b as u32))
            });
    }
    Detours {
        avoided,
        blocks: unlikely,
    }
}

#[cfg(test)]
#[path = "detours_tests.rs"]
mod tests;
