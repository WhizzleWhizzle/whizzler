//! Which calls lie on the path a function normally takes.

use wz_ir::{BlockId, Function, Opcode};

use crate::analysis::Tier;

/// Whether the call in `bb`, which has the given tier, is worth a small callee's body.
///
/// All blocks of a cold function are cold, but such a function still runs, and a call it makes on
/// every run costs it a frame. Its other calls stay calls.
pub(super) fn is_on_main_path(func: &Function, bb: BlockId, tier: Option<Tier>) -> bool {
    if func.meta.cold {
        runs_on_every_call(func, bb)
    } else {
        tier != Some(Tier::Cold)
    }
}

/// Whether `bb` is reached from the entry without any branch.
fn runs_on_every_call(func: &Function, bb: BlockId) -> bool {
    let mut current = BlockId::new(0);
    for _ in 0..func.blocks.len() {
        if current == bb {
            return true;
        }
        let last = func.blocks[current.index()].last_inst;
        if last.is_invalid() {
            return false;
        }
        let jump = func.insts[last.index()];
        if jump.op != Opcode::Jump {
            return false;
        }
        current = BlockId::new(func.inst_raw_operands(&jump)[0]);
    }
    false
}

#[cfg(test)]
#[path = "main_path_tests.rs"]
mod tests;
