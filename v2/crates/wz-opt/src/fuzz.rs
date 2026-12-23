//! Pass- and pipeline-level differential reference-interpreter harness (`06-wz-opt.md` §1.2, §6).

use std::fmt;

use wz_ir::{
    FuncId, InterpConfig, InterpError, InterpOutcome, InterpStatus, InterpValue, Interpreter,
    Module,
};

use crate::pipeline::{
    FunctionPass, OptError, OptPipeline, OptPipelineConfig, FunctionAnalysisCache,
};

/// Mismatch detected when comparing unoptimized vs. optimized IR on `wz-ir`'s reference interpreter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiffCheckError {
    Opt(OptError),
    BeforeInterp(String),
    AfterInterp(String),
    StatusMismatch {
        before: InterpStatus,
        after: InterpStatus,
    },
    MemoryDigestMismatch {
        before: [u8; 32],
        after: [u8; 32],
    },
}

impl fmt::Display for DiffCheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Opt(e) => write!(f, "optimization error: {e}"),
            Self::BeforeInterp(e) => write!(f, "pre-opt interpreter error: {e}"),
            Self::AfterInterp(e) => write!(f, "post-opt interpreter error: {e}"),
            Self::StatusMismatch { before, after } => {
                write!(f, "interpreter status mismatch: before={before:?}, after={after:?}")
            }
            Self::MemoryDigestMismatch { before, after } => {
                write!(
                    f,
                    "memory digest mismatch: before={before:02x?}, after={after:02x?}"
                )
            }
        }
    }
}

impl std::error::Error for DiffCheckError {}

fn compare_outcomes(
    before: Result<InterpOutcome, InterpError>,
    after: Result<InterpOutcome, InterpError>,
) -> Result<(), DiffCheckError> {
    match (before, after) {
        (Ok(b), Ok(a)) => {
            if b.status != a.status {
                return Err(DiffCheckError::StatusMismatch {
                    before: b.status,
                    after: a.status,
                });
            }
            if b.memory_digest != a.memory_digest {
                return Err(DiffCheckError::MemoryDigestMismatch {
                    before: b.memory_digest,
                    after: a.memory_digest,
                });
            }
            Ok(())
        }
        // If pre-opt hit UB / OutOfFuel, optimizer is allowed to transform arbitrarily
        // (except crashing verification, which is already checked before interp).
        (Err(_), _) => Ok(()),
        // Defined pre-opt execution must NEVER turn into UB / interpreter error post-opt.
        (Ok(_), Err(e)) => Err(DiffCheckError::AfterInterp(e.to_string())),
    }
}

/// Resolves the post-optimization [`FuncId`] corresponding to `entry` in `before`,
/// accounting for `FuncId` compaction or zero-byte `FuncAlias` creation by passes like ICF.
fn resolve_after_entry(before: &Module, after: &Module, entry: FuncId) -> FuncId {
    let Some(before_fn) = before.defined_func(entry) else {
        return entry;
    };
    if let Some(after_fn) = after.defined_func(entry)
        && after_fn.name == before_fn.name
    {
        return entry;
    }
    if let Some(after_fn) = after.functions.iter().find(|f| f.name == before_fn.name) {
        return after_fn.id;
    }
    if let Some(alias) = after.aliases.iter().find(|a| a.name == before_fn.name) {
        return alias.target;
    }
    entry
}

/// Evaluates `entry(args)` on `before` and `after` modules and asserts semantic equivalence.
pub fn diff_check_module(
    before: &Module,
    after: &Module,
    entry: FuncId,
    args: &[InterpValue],
    config: InterpConfig,
) -> Result<(), DiffCheckError> {
    let mut interp_before = Interpreter::new(before, config);
    let out_before = interp_before.run(entry, args);

    let after_entry = resolve_after_entry(before, after, entry);
    let mut interp_after = Interpreter::new(after, config);
    let out_after = interp_after.run(after_entry, args);

    compare_outcomes(out_before, out_after)
}

/// Clones `module`, runs an isolated [`FunctionPass`] on every defined function with
/// `verify_each = true`, and asserts bit-identical interpreter results for `entry(args)`.
pub fn diff_check_pass(
    module: &Module,
    pass: &dyn FunctionPass,
    entry: FuncId,
    args: &[InterpValue],
    mut cfg: OptPipelineConfig,
    interp_cfg: InterpConfig,
) -> Result<Module, DiffCheckError> {
    cfg.verify_each = true;
    let mut after = module.clone();
    let fids: Vec<FuncId> = after.functions.iter().map(|f| f.id).collect();
    for fid in fids {
        let mut fcache = FunctionAnalysisCache::new();
        OptPipeline::run_single_function_pass(pass, &mut after, fid, &cfg, &mut fcache)
            .map_err(DiffCheckError::Opt)?;
    }
    diff_check_module(module, &after, entry, args, interp_cfg)?;
    Ok(after)
}

/// Clones `module`, runs `pipeline` over it, and asserts bit-identical interpreter results.
pub fn diff_check_pipeline(
    module: &Module,
    pipeline: &OptPipeline,
    entry: FuncId,
    args: &[InterpValue],
    interp_cfg: InterpConfig,
) -> Result<Module, DiffCheckError> {
    let mut after = module.clone();
    pipeline
        .run_module(&mut after, None)
        .map_err(DiffCheckError::Opt)?;
    diff_check_module(module, &after, entry, args, interp_cfg)?;
    Ok(after)
}
