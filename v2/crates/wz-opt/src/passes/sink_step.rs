//! Steps a loop counter where the loop ends instead of where it starts.
//!
//! `next = i + 1` computed ahead of the last use of `i` keeps both alive, so they need two
//! registers and a copy on the way back to the header. Stepping in the latch lets them share one,
//! and leaves the latch with nothing but the compare and the branch.

use wz_ir::{BlockId, Function, InstId, InstLink, Module, Opcode, ValueId};
use wz_target::OptLevel;

use crate::analysis::{CfgInfo, LoopForest, LoopInfo};
use crate::passes::util::{const_int_of, for_each_inst_value_use};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

/// Moves the steps of loop counters that are only needed in the latch into the latch.
#[derive(Copy, Clone, Debug, Default)]
pub struct SinkStepPass;

impl FunctionPass for SinkStepPass {
    fn name(&self) -> &'static str {
        "sink-step"
    }

    fn run(
        &self,
        func: &mut Function,
        _module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if matches!(cfg.level, OptLevel::None | OptLevel::Less) {
            return Ok(PreservedAnalyses::ALL);
        }
        let (flow, _, forest) = analyses.cfg_dom_loops(func);
        if forest.loops.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        let steps: Vec<(InstId, BlockId)> = forest
            .loops
            .iter()
            .filter_map(|natural| only_latch(natural).map(|latch| (natural, latch)))
            .flat_map(|(natural, latch)| movable_steps(func, flow, forest, natural, latch))
            .collect();
        for &(step, latch) in &steps {
            move_to_top(func, step, latch);
        }
        Ok(if steps.is_empty() {
            PreservedAnalyses::ALL
        } else {
            PreservedAnalyses::CFG
        })
    }
}

fn only_latch(natural: &LoopInfo) -> Option<BlockId> {
    match natural.latches[..] {
        [latch] if latch != natural.header => Some(latch),
        _ => None,
    }
}

/// Steps of `natural`'s counters that sit in an earlier block of the same loop although only
/// `latch` and the counter itself use them.
fn movable_steps(
    func: &Function,
    flow: &CfgInfo,
    forest: &LoopForest,
    natural: &LoopInfo,
    latch: BlockId,
) -> Vec<(InstId, BlockId)> {
    if forest.block_loop[latch.index()] != Some(natural.id) {
        return Vec::new();
    }
    func.block_insts(natural.header)
        .map_while(|iid| {
            let phi = func.insts[iid.index()];
            (phi.op == Opcode::Phi).then_some(phi)
        })
        .filter_map(|phi| {
            let mut next = None;
            func.for_each_phi_incoming(&phi, |from, value| {
                if from == latch {
                    next = Some(value);
                }
            });
            let step = step_of(func, phi.result, next?)?;
            let home = func.inst_links[step.index()].block;
            (home != latch
                && forest.block_loop[home.index()] == Some(natural.id)
                && used_only_in(func, flow, next?, latch, phi.result))
            .then_some((step, latch))
        })
        .collect()
}

/// The instruction that makes `next` from `counter` and a constant.
fn step_of(func: &Function, counter: ValueId, next: ValueId) -> Option<InstId> {
    let meta = func.value_meta(next)?;
    let iid = InstId::new(meta.def);
    let inst = func.insts.get(iid.index())?;
    let ops = func.inst_raw_operands(inst);
    let steps = inst.result == next
        && matches!(inst.op, Opcode::Add | Opcode::Sub | Opcode::PtrOffset)
        && func.inst_links[iid.index()].block.is_valid()
        && ValueId::new(ops[0]) == counter
        && const_int_of(func, ValueId::new(ops[1])).is_some();
    steps.then_some(iid)
}

fn used_only_in(
    func: &Function,
    flow: &CfgInfo,
    value: ValueId,
    latch: BlockId,
    counter: ValueId,
) -> bool {
    flow.rpo().iter().filter(|&&block| block != latch).all(|&block| {
        func.block_insts(block).all(|iid| {
            let inst = func.insts[iid.index()];
            let mut used = false;
            for_each_inst_value_use(func, &inst, |v| used |= v == value);
            !used || inst.result == counter
        })
    }) && !func
        .block_insts(latch)
        .any(|iid| func.insts[iid.index()].op == Opcode::Phi && uses(func, iid, value))
}

fn uses(func: &Function, iid: InstId, value: ValueId) -> bool {
    let mut used = false;
    for_each_inst_value_use(func, &func.insts[iid.index()], |v| used |= v == value);
    used
}

fn move_to_top(func: &mut Function, step: InstId, block: BlockId) {
    let Some(before) = crate::passes::util::first_non_phi_inst(func, block) else {
        return;
    };
    func.unlink_inst(step);
    let prev = func.inst_links[before.index()].prev;
    func.inst_links[step.index()] = InstLink { prev, next: before, block };
    func.inst_links[before.index()].prev = step;
    if prev.is_valid() {
        func.inst_links[prev.index()].next = step;
    } else {
        func.blocks[block.index()].first_inst = step;
    }
}

#[cfg(test)]
#[path = "sink_step_tests.rs"]
mod tests;
