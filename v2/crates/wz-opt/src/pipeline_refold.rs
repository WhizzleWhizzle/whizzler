//! A second value-numbering round for functions whose control flow the first round reduced.

use wz_ir::{Function, Module};

use super::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};
use crate::passes::{CfgSimplifyPass, GvnPass};

/// Runs [`GvnPass`], and again after [`CfgSimplifyPass`] when it folded a branch.
///
/// Folding a branch can leave a merge block with one live predecessor. Loads behind that merge
/// only see the memory state from before it once the dead edge is gone, as with the strong
/// count that dropping a value reads again after an inlined destructor turned out to be dead.
pub(super) struct RefoldGvnPass;

impl FunctionPass for RefoldGvnPass {
    fn name(&self) -> &'static str {
        GvnPass.name()
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        let first = GvnPass.run(func, module, cfg, analyses)?;
        if first.contains(PreservedAnalyses::CFG) {
            return Ok(first);
        }
        analyses.invalidate(first.union(PreservedAnalyses::EFFECTS));
        for pass in [&CfgSimplifyPass as &dyn FunctionPass, &GvnPass] {
            let preserved = pass.run(func, module, cfg, analyses)?;
            analyses.invalidate(preserved.union(PreservedAnalyses::EFFECTS));
        }
        analyses.fixpoint_reached = false;
        Ok(PreservedAnalyses::NONE)
    }
}

#[cfg(test)]
#[path = "pipeline_refold_tests.rs"]
mod tests;
