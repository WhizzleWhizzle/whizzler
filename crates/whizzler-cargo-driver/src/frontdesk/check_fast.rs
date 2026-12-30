//! Front-end fast-path hook for warm targeted `whizzler check` and dirty-crate
//! `whizzler clippy`.

use crate::hotedit::analysis::Analysis;
use crate::seams::{BuildPlan, Ctx, RunCode};

/// Attempts the warm targeted-check (`whizzlerd-v2`) or dirty-crate `clippy-driver`
/// fast path before spawning Cargo.
/// Returns `Some(code)` when handled directly (`RunCode::OK` on clean pass or a
/// non-zero code when a real compiler/Clippy error was caught in a body-only edit),
/// or `None` to fall back transparently to full Cargo.
pub(super) fn try_fast_check(ctx: &Ctx, plan: &BuildPlan, trial: &Analysis) -> Option<RunCode> {
    trial.try_fast(ctx, plan)
}
