//! Late pass materializing `ColdTierMap` cold classifications onto `Block::cold`.

use wz_ir::{BlockId, Function, Module, Opcode, RegionKind};

use crate::analysis::Tier;
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
};

/// Late pass that materializes `ColdTierMap` cold classifications onto `func.blocks[b].cold`
/// so native backend CFG layout (`wz-arm64` / `wz-x86`) sinks panic/error/unlikely blocks
/// out of hot fallthrough paths.
#[derive(Copy, Clone, Debug, Default)]
pub struct MaterializeColdBlocksPass;

impl FunctionPass for MaterializeColdBlocksPass {
    fn name(&self) -> &'static str {
        "materialize-cold-blocks"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !cfg.cold_tier_enabled
            || !cfg.level.is_optimized()
            || crate::analysis::callgraph::has_cold_body(func)
            || func.blocks.len() <= 1
        {
            return Ok(PreservedAnalyses::ALL);
        }
        if !has_cold_tier_trigger(func) {
            return Ok(PreservedAnalyses::ALL);
        }
        let tiers = analyses.cold_tiers(func, module).tiers.clone();
        let mut changed = false;
        for (bi, &tier) in tiers.iter().enumerate().skip(1) {
            if tier == Tier::Cold && !func.blocks[bi].cold {
                func.blocks[bi].cold = true;
                changed = true;
            }
        }
        if changed {
            Ok(PreservedAnalyses::CFG_ONLY
                .union(PreservedAnalyses::CALL_GRAPH)
                .union(PreservedAnalyses::EFFECTS)
                .union(PreservedAnalyses::COLD_TIER))
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

/// Zero-allocation pre-scan matching `ColdTierMap::compute_with_cold_set`: returns `false`
/// only when no block can possibly be classified `Tier::Cold` (no cold/EH metadata, no
/// calls/traps/unreachable/EH ops, no branch weights, and every block reachable from `bb0`).
fn has_cold_tier_trigger(func: &Function) -> bool {
    let n = func.blocks.len();
    for bi in 0..n {
        let bb = BlockId::from_usize(bi);
        let blk = &func.blocks[bi];
        if blk.cold || func.branch_weight(bb).is_some() {
            return true;
        }
        let mut region = blk.region;
        for _ in 0..64 {
            if region.is_invalid() {
                break;
            }
            let Some(reg) = func.regions.get(region.index()) else {
                break;
            };
            if matches!(reg.kind, RegionKind::Cold | RegionKind::EhScope { .. }) {
                return true;
            }
            if reg.parent == region {
                break;
            }
            region = reg.parent;
        }
        for iid in func.block_insts(bb) {
            let inst = &func.insts[iid.index()];
            if inst.op.is_eh_pad()
                || matches!(
                    inst.op,
                    Opcode::Resume
                        | Opcode::CatchRet
                        | Opcode::CleanupRet
                        | Opcode::Trap
                        | Opcode::Unreachable
                        | Opcode::Invoke
                        | Opcode::CatchSwitch
                        | Opcode::Call
                        | Opcode::TailCall
                )
            {
                return true;
            }
            if matches!(inst.op, Opcode::InlineAsm | Opcode::InlineAsmBr)
                && func
                    .aux_asm
                    .get(inst.aux as usize)
                    .is_some_and(|a| a.options.noreturn)
            {
                return true;
            }
        }
    }
    if n > 64 {
        return true;
    }
    // Verify all blocks are reachable from `bb0` without allocating (otherwise `ColdTierMap`
    // marks unreachable blocks `Tier::Cold`).
    let mut seen: u64 = 1;
    let mut queue = [0usize; 64];
    let mut head = 0usize;
    let mut tail = 1usize;
    while head < tail {
        let bi = queue[head];
        head += 1;
        let last = func.blocks[bi].last_inst;
        if last.is_invalid() {
            continue;
        }
        let term = &func.insts[last.index()];
        let ops = func.inst_raw_operands(term);
        let mut visit = |raw: u32| {
            let t = BlockId::new(raw);
            if t.is_valid() && t.index() < n {
                let bit = 1u64 << t.index();
                if (seen & bit) == 0 {
                    seen |= bit;
                    queue[tail] = t.index();
                    tail += 1;
                }
            }
        };
        match term.op {
            Opcode::Jump => {
                if let Some(&t) = ops.first() {
                    visit(t);
                }
            }
            Opcode::Branch => {
                if let Some(&t) = ops.get(1) {
                    visit(t);
                }
                if let Some(&e) = ops.get(2) {
                    visit(e);
                }
            }
            Opcode::Switch => {
                if let Some(&def) = ops.get(1) {
                    visit(def);
                }
                if let Some(sw) = func.aux_switches.get(term.aux as usize) {
                    for &(_, target) in &sw.cases {
                        visit(target.raw());
                    }
                }
            }
            _ => {}
        }
    }
    (seen.count_ones() as usize) != n
}
