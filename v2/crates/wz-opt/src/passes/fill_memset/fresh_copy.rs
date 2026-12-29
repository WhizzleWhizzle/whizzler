//! Byte copies into a fresh allocation, found while the allocation is still visible.

use super::copy::{allocates_memory, drop_dead_null_exits, lower_copy_loops};
use super::*;
use crate::passes::{CfgSimplifyPass, DseAdcePass};
use wz_ir::CallTarget;

/// Lowers byte copy loops that fill a new allocation to `Memcpy` before link-time optimisation.
///
/// With a custom `#[global_allocator]`, link-time inlining replaces the allocator call by the
/// allocator's body, and with it goes the fact that the result overlaps nothing. The IR is not
/// cleaned up this early, so the loops are searched for in a simplified copy of the function,
/// which replaces the original only when a copy loop was lowered.
#[derive(Copy, Clone, Debug, Default)]
pub struct FreshCopyPass;

impl FunctionPass for FreshCopyPass {
    fn name(&self) -> &'static str {
        "fresh-copy"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if !module.is_some_and(|module| copies_bytes_after_allocating(func, module))
            || !crate::pipeline::cfg_has_rpo_back_edge(analyses.cfg(func))
        {
            return Ok(PreservedAnalyses::ALL);
        }
        let mut cleaned = func.clone();
        CfgSimplifyPass.run(&mut cleaned, module, cfg, &mut FunctionAnalysisCache::default())?;
        DseAdcePass.run(&mut cleaned, module, cfg, &mut FunctionAnalysisCache::default())?;
        let mut cleaned_analyses = FunctionAnalysisCache::default();
        let ptr_bytes = cfg.target.target.pointer_bytes() as u32;
        if drop_dead_null_exits(&mut cleaned, &mut cleaned_analyses, ptr_bytes) {
            cleaned_analyses.invalidate(PreservedAnalyses::NONE);
        }
        if !lower_copy_loops(&mut cleaned, module, &mut cleaned_analyses) {
            return Ok(PreservedAnalyses::ALL);
        }
        *func = cleaned;
        Ok(PreservedAnalyses::NONE)
    }
}

/// Whether `func` calls an allocator and also loads and stores single bytes.
fn copies_bytes_after_allocating(func: &Function, module: &Module) -> bool {
    let allocates = func.aux_calls.iter().any(|call| {
        matches!(call.target, CallTarget::Direct(callee) if allocates_memory(module, callee))
    });
    allocates && {
        let mut insts = (0..func.blocks.len())
            .flat_map(|bi| func.block_insts(BlockId::from_usize(bi)))
            .map(|iid| &func.insts[iid.index()]);
        insts.any(|inst| {
            inst.op == Opcode::Load && func.value_type(inst.result) == Some(TypeId::I8)
        })
    }
}

#[cfg(test)]
#[path = "fresh_copy_tests.rs"]
mod tests;
