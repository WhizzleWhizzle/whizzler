//! `wz-regalloc`: the target-independent SSA register allocator of Whizzler v2
//! (spec 05 Part I).
//!
//! Backends describe their registers with a [`MachineEnv`], expose each function through
//! the [`MachineFunc`] trait, and call [`allocate`] (or [`allocate_into`] to reuse output
//! buffers). The result, [`AllocOutput`], gives a physical register for every operand,
//! an ordered stream of [`Edit`]s keyed by `(InstPoint, order)`, the declared location
//! of every live-in value at each block entry, a packed [`SpillSlotTable`], and the set
//! of callee-saved registers that the prologue must preserve.
//!
//! Pipeline:
//! 1. **Fast path** (§2): single-block leaf functions with at most 64 vregs and no calls
//!    are allocated in one forward scan with zero heap allocation; anything needing a
//!    spill falls back immediately.
//! 2. **Full allocator** (§3): bitset liveness → live intervals with fixed-register
//!    reservations and call clobbers → loop-weighted spill costs → tied/phi/copy
//!    coalescing into bundles → priority queue with eviction, call/loop/conflict
//!    splitting and spilling into `+INF` minimal bundles → parallel-move resolution with
//!    scratch / emergency-slot cycle breaking → dual-hole spill-slot packing.
//! 3. **Verifier** (§4): runs automatically in debug builds, in all tests, when
//!    `WZ_VERIFY_REGALLOC=1`, or when [`RegallocOptions::verify`] is set.
//!
//! Edit semantics: an edit at `UsePt(i)` executes before instruction `i`; one at
//! `DefPt(i)` executes after it. Edits at the same point execute in ascending `order`.
//! Moves between different `RegClass`es never occur. Scratch registers from the
//! `MachineEnv` may appear in edits but never hold a value across an instruction.

mod alloc;
mod analysis;
mod call_holes;
mod env;
mod error;
mod fast_path;
mod frequency;
mod func;
mod liveness;
mod o0_alloc;
mod o0_slots;
mod output;
mod parallel_move;
mod resolve;
mod spill_pack;
mod spill_sites;
pub mod testing;
mod types;
mod verify;

use std::sync::OnceLock;

pub use env::{ClassRegs, MachineEnv};
pub use error::{RegallocError, RegallocVerifyError, VerifyErrorKind};
pub use func::MachineFunc;
pub use o0_alloc::O0Scratch;
pub use output::{AllocOutput, AllocStats, Edit, EditPhase, PlacedEdit, SpillSlotDesc, SpillSlotTable};
pub use types::{
    Block, Constraint, Inst, InstPoint, InstRange, Loc, Operand, PReg, PRegSet, PRegSetIter, RegClass, RematKind,
    SpillSlot, VReg,
};
pub use verify::verify;

/// Allocation options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegallocOptions {
    /// Try the zero-heap leaf fast path first (default `true`).
    pub fast_path: bool,
    /// Use the fast single-pass `-O0` allocator (default `false`).
    ///
    /// Skips iterative bitset liveness (when verification is disabled), loop-weighted
    /// spill costs, coalescing, soft-affinity sorting, live-range splitting, and
    /// spill-slot interval packing. Falls back to the full allocator if an unhandled
    /// constraint occurs. Note that `AllocOutput::block_entry_locs` is populated only
    /// when `opts.verify || verify_enabled()`.
    pub fast_o0: bool,
    /// Force verification even in release builds (`verify_each`).
    pub verify: bool,
    /// Validate `MachineFunc` structural invariants before running the full allocator
    /// (default `true`; trusted compiler backends may set this to `false` in release builds).
    pub validate_input: bool,
}

impl Default for RegallocOptions {
    fn default() -> Self {
        Self {
            fast_path: true,
            fast_o0: false,
            verify: false,
            validate_input: true,
        }
    }
}

fn verify_regalloc_env() -> bool {
    static FROM_ENV: OnceLock<bool> = OnceLock::new();
    *FROM_ENV.get_or_init(|| {
        std::env::var_os("WHIZZLER_VERIFY_REGALLOC").is_some_and(|v| v == "1")
            || std::env::var_os("WZ_VERIFY_REGALLOC").is_some_and(|v| v == "1")
    })
}

/// Returns `true` if the verifier runs automatically: debug builds, or
/// `WHIZZLER_VERIFY_REGALLOC=1` / `WZ_VERIFY_REGALLOC=1` in the environment (read once per process).
pub fn verify_enabled() -> bool {
    cfg!(debug_assertions) || verify_regalloc_env()
}

/// Allocates registers for `func` with default options.
pub fn allocate<F: MachineFunc>(func: &F, env: &MachineEnv) -> Result<AllocOutput, RegallocError> {
    let mut out = AllocOutput::default();
    allocate_into(func, env, &RegallocOptions::default(), &mut out)?;
    Ok(out)
}

/// Validated, precomputed register environment reusable across all functions in a module.
#[derive(Clone, Debug)]
pub struct PreparedEnv {
    env: MachineEnv,
    info: env::EnvInfo,
}

impl PreparedEnv {
    /// Validates `env` once and precomputes per-register lookup tables.
    pub fn new(env: MachineEnv) -> Result<Self, RegallocError> {
        env.validate()?;
        let info = env::EnvInfo::new(&env);
        Ok(Self { env, info })
    }

    /// Underlying [`MachineEnv`].
    #[inline]
    pub fn env(&self) -> &MachineEnv {
        &self.env
    }
}

/// Allocates registers for `func` into `out` using a pre-validated [`PreparedEnv`],
/// avoiding redundant per-function `env.validate()` and `EnvInfo::new()` allocations.
pub fn allocate_into_prepared<F: MachineFunc>(
    func: &F,
    prepared: &PreparedEnv,
    opts: &RegallocOptions,
    out: &mut AllocOutput,
) -> Result<(), RegallocError> {
    let mut scratch = O0Scratch::default();
    allocate_into_prepared_with_scratch(func, prepared, opts, &mut scratch, out)
}

/// Allocates registers for `func` into `out` using a pre-validated [`PreparedEnv`] and
/// reusable [`O0Scratch`] buffers to avoid per-function heap allocations at `-O0`.
pub fn allocate_into_prepared_with_scratch<F: MachineFunc>(
    func: &F,
    prepared: &PreparedEnv,
    opts: &RegallocOptions,
    scratch: &mut O0Scratch,
    out: &mut AllocOutput,
) -> Result<(), RegallocError> {
    let verify_now = opts.verify || verify_enabled();
    let handled = (opts.fast_path && fast_path::try_allocate(func, &prepared.env, out))
        || (opts.fast_o0 && {
            if opts.validate_input || verify_now {
                func::validate(func, &prepared.env)?;
            }
            o0_alloc::try_allocate_with_scratch(
                func,
                &prepared.env,
                Some(&prepared.info),
                verify_now,
                scratch,
                out,
            )
        });
    if !handled {
        allocate_full_with_info(
            func,
            &prepared.env,
            &prepared.info,
            opts.validate_input || verify_now,
            opts.fast_o0,
            out,
        )?;
    }
    if verify_now {
        verify(func, &prepared.env, out)?;
    }
    Ok(())
}

/// Allocates registers for `func` into `out`, reusing its buffers.
pub fn allocate_into<F: MachineFunc>(
    func: &F,
    env: &MachineEnv,
    opts: &RegallocOptions,
    out: &mut AllocOutput,
) -> Result<(), RegallocError> {
    env.validate()?;
    let do_verify = opts.verify || verify_enabled();
    let handled = (opts.fast_path && fast_path::try_allocate(func, env, out))
        || (opts.fast_o0 && {
            if opts.validate_input || do_verify {
                func::validate(func, env)?;
            }
            o0_alloc::try_allocate(func, env, do_verify, out)
        });
    if !handled {
        let info = env::EnvInfo::new(env);
        allocate_full_with_info(
            func,
            env,
            &info,
            opts.validate_input || do_verify,
            opts.fast_o0,
            out,
        )?;
    }
    if do_verify {
        verify(func, env, out)?;
    }
    Ok(())
}

/// Runs only the zero-heap fast path (§2), without verification. Returns `false` (with
/// `out` cleared) if the function is ineligible or needs the full allocator. Performs no
/// heap allocation when `out`'s vectors already have sufficient capacity.
pub fn try_fast_path<F: MachineFunc>(func: &F, env: &MachineEnv, out: &mut AllocOutput) -> bool {
    fast_path::try_allocate(func, env, out)
}

/// Runs only the full allocator (§3), without verification.
pub fn allocate_full<F: MachineFunc>(func: &F, env: &MachineEnv, out: &mut AllocOutput) -> Result<(), RegallocError> {
    env.validate()?;
    let info = env::EnvInfo::new(env);
    allocate_full_with_info(func, env, &info, true, false, out)
}

fn allocate_full_with_info<F: MachineFunc>(
    func: &F,
    env: &MachineEnv,
    info: &env::EnvInfo,
    validate_func: bool,
    fast_o0: bool,
    out: &mut AllocOutput,
) -> Result<(), RegallocError> {
    if validate_func || cfg!(debug_assertions) || verify_regalloc_env() {
        func::validate(func, env)?;
    }
    let a = analysis::analyze(func, info)?;
    let mut al = alloc::Allocator::new_with_options(&a, info, fast_o0)?;
    al.run()?;
    out.clear();
    resolve::resolve(env, info, &a, &al, fast_o0, out)?;
    out.clobbered_callee_saved = resolve::clobbered_callee_saved(func, info.callee_saved, out);
    out.stats = al.stats;
    Ok(())
}
