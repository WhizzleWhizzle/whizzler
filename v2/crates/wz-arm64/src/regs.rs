//! Physical register numbering shared with `wz-regalloc` and the Apple ARM64
//! register environment (spec 05 §5).
//!
//! `PReg` ids: general registers `x0..=x30` map to `0..=30`; SIMD/FP registers
//! `v0..=v31` map to `32..=63`. `sp`/`xzr` are never allocated and have no id.
//!
//! Allocation policy (`aarch64-apple-darwin`):
//! - `x0..=x15`: caller-saved, allocatable.
//! - `x16`: allocator scratch (parallel-move cycles, memory-to-memory moves);
//!   never holds a value across an instruction.
//! - `x17`: emission scratch (large frame offsets, constants inside pseudo
//!   instructions); never allocated and never used by allocator edits.
//! - `x18`: platform register, never touched. `x29`/`x30`: frame pointer / link.
//! - `x19..=x28`: callee-saved.
//! - `v0..=v7`, `v16..=v30`: caller-saved; `v31` is the allocator's FP scratch.
//! - `v8..=v15`: callee-saved for their low 64 bits only. This backend only keeps
//!   scalar (`<= 64`-bit) values in vector registers (SIMD vectors fail closed),
//!   so it treats them as callee-saved and preserves `d8..=d15` in the prologue.

use wz_regalloc::{ClassRegs, MachineEnv, PReg, PRegSet, RegClass};
use wz_target::Os;

use crate::enc::{Gpr, VReg};

/// Allocator scratch GPR.
pub const SCRATCH_ALLOC: Gpr = Gpr::IP0;
/// Emission scratch GPR (exclusive to this crate's pseudo-instruction expansion).
pub const SCRATCH_EMIT: Gpr = Gpr::IP1;

/// First `PReg` id of the vector bank.
pub const VEC_BASE: u8 = 32;

/// `PReg` of `xN`.
pub const fn px(n: u8) -> PReg {
    PReg(n)
}

/// `PReg` of `vN`.
pub const fn pv(n: u8) -> PReg {
    PReg(VEC_BASE + n)
}

/// Whether `p` is a vector register.
pub const fn is_vec(p: PReg) -> bool {
    p.0 >= VEC_BASE && p.0 < VEC_BASE + 32
}

/// The general register of a GPR `PReg`.
pub fn gpr(p: PReg) -> Gpr {
    debug_assert!(p.0 <= 30, "not a general register: {p}");
    Gpr::new(p.0)
}

/// The vector register of a vector `PReg`.
pub fn vreg(p: PReg) -> VReg {
    debug_assert!(is_vec(p), "not a vector register: {p}");
    VReg::new(p.0 - VEC_BASE)
}

/// Argument GPRs `x0..=x7`.
pub const ARG_GPRS: [PReg; 8] = [px(0), px(1), px(2), px(3), px(4), px(5), px(6), px(7)];
/// Argument FP registers `v0..=v7`.
pub const ARG_FPRS: [PReg; 8] = [pv(0), pv(1), pv(2), pv(3), pv(4), pv(5), pv(6), pv(7)];
/// Indirect-result register `x8`.
pub const SRET_REG: PReg = px(8);

/// Callee-saved GPR pairs in compact-unwind order.
pub const CSR_GPR_PAIRS: [(u8, u8); 5] = [(19, 20), (21, 22), (23, 24), (25, 26), (27, 28)];
/// Callee-saved FP pairs in compact-unwind order (`d8..=d15`).
pub const CSR_FPR_PAIRS: [(u8, u8); 4] = [(8, 9), (10, 11), (12, 13), (14, 15)];

/// Consecutive caller-saved vector register pair reserved as fixed operands for
/// 2-register `tbl` shuffles (`{v28.16b, v29.16b}`).
pub const VEC_TBL2_LO: PReg = pv(28);
pub const VEC_TBL2_HI: PReg = pv(29);

/// Returns `true` if `p` is an AAPCS64 callee-saved register (`x19..=x28`, `d8..=d15`, `x29`, `x30`).
pub const fn is_callee_saved(p: PReg) -> bool {
    (p.0 >= 19 && p.0 <= 30) || (p.0 >= VEC_BASE + 8 && p.0 <= VEC_BASE + 15)
}

/// Builds the Apple ARM64 allocation environment (`x18` strictly reserved).
pub fn apple_env() -> MachineEnv {
    env_for_os(Os::MacOs)
}

/// Builds the AArch64 allocation environment for `os`.
///
/// - On macOS (`AppleAapcs64`) and Windows ARM64, `x18` is platform-reserved and never allocated.
/// - On Linux (`Aapcs64`), `x18` is an allocatable caller-saved register (spec 05 §5).
pub fn env_for_os(os: Os) -> MachineEnv {
    let mut env = MachineEnv::empty();
    env.stack_align = 16;
    // Temporaries first, argument registers last (they are mostly pinned by calls).
    let mut gpr_caller: Vec<PReg> = (9..=15).map(px).collect();
    if os == Os::Linux {
        gpr_caller.push(px(18));
    }
    gpr_caller.push(px(8));
    gpr_caller.extend((0..=7).rev().map(px));
    env.classes[RegClass::Gpr64.index()] = ClassRegs {
        preferred_caller_saved: gpr_caller,
        non_preferred_callee_saved: (19..=28).map(px).collect(),
        scratch: vec![px(16)],
    };
    let mut vec_caller: Vec<PReg> = (16..=30).map(pv).collect();
    vec_caller.extend((0..=7).rev().map(pv));
    env.classes[RegClass::Vec128.index()] = ClassRegs {
        preferred_caller_saved: vec_caller,
        non_preferred_callee_saved: (8..=15).map(pv).collect(),
        scratch: vec![pv(31)],
    };
    env.reserved = match os {
        Os::Linux => PRegSet::from_slice(&[px(17), px(29), px(30)]),
        Os::MacOs | Os::Windows => PRegSet::from_slice(&[px(17), px(18), px(29), px(30)]),
    };
    env
}

/// Registers clobbered by a call under the Apple / Windows ARM64 convention
/// (allocatable ones only; `x16`/`x17`/`x18`/`x30` are never allocated).
pub fn call_clobbers() -> PRegSet {
    call_clobbers_for_os(Os::MacOs)
}

/// Registers clobbered by a call under the AArch64 ABI for `os`.
pub fn call_clobbers_for_os(os: Os) -> PRegSet {
    let mut s = PRegSet::empty();
    for n in 0..=15 {
        s.insert(px(n));
    }
    if os == Os::Linux {
        s.insert(px(18));
    }
    for n in 0..=7 {
        s.insert(pv(n));
    }
    for n in 16..=30 {
        s.insert(pv(n));
    }
    s
}

/// Registers clobbered by the Darwin thread-local-variable accessor
/// (`x0`, `x8`, `x16`, `x17`, `x30`; only the allocatable ones are listed).
pub fn tlv_clobbers() -> PRegSet {
    PRegSet::from_slice(&[px(0), px(8)])
}
