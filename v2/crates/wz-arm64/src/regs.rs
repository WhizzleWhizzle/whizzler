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
//! - `x18`: platform register, or a temporary on Linux other than Android.
//! - `x29`/`x30`: frame pointer / link.
//! - `x19..=x28`: callee-saved.
//! - `v0..=v7`, `v16..=v30`: caller-saved; `v31` is the allocator's FP scratch.
//! - `v8..=v15`: callee-saved for their low 64 bits only. This backend only keeps
//!   scalar (`<= 64`-bit) values in vector registers (SIMD vectors fail closed),
//!   so it treats them as callee-saved and preserves `d8..=d15` in the prologue.

use wz_regalloc::{ClassRegs, MachineEnv, PReg, PRegSet, RegClass};
use wz_target::{CallingConv, Os};

use crate::enc::sve::{PRegSve, ZReg};
use crate::enc::{Gpr, VReg};

/// Allocator scratch GPR.
pub const SCRATCH_ALLOC: Gpr = Gpr::IP0;
/// Emission scratch GPR (exclusive to this crate's pseudo-instruction expansion).
pub const SCRATCH_EMIT: Gpr = Gpr::IP1;

/// First `PReg` id of the 128-bit vector bank (`v0..=v31` -> `32..=63`).
pub const VEC_BASE: u8 = 32;
/// First `PReg` id of the SVE scalable vector bank (`z0..=z31` -> `64..=95`).
pub const SVE_Z_BASE: u8 = 64;
/// First `PReg` id of the SVE predicate bank (`p0..=p15` -> `96..=111`).
pub const SVE_P_BASE: u8 = 96;
/// `PReg` id of the SVE First-Fault Register (`ffr` -> `112`).
pub const SVE_FFR_ID: u8 = 112;

/// `PReg` of `xN`.
pub const fn px(n: u8) -> PReg {
    PReg(n)
}

/// `PReg` of `vN`.
pub const fn pv(n: u8) -> PReg {
    PReg(VEC_BASE + n)
}

/// `PReg` of SVE scalable vector register `zN` (`n` in `0..=31`).
pub const fn pz(n: u8) -> PReg {
    debug_assert!(n <= 31, "SVE Z register index out of range");
    PReg(SVE_Z_BASE + n)
}

/// `PReg` of SVE predicate register `pN` (`n` in `0..=15`).
pub const fn pp(n: u8) -> PReg {
    debug_assert!(n <= 15, "SVE predicate register index out of range");
    PReg(SVE_P_BASE + n)
}

/// `PReg` of the SVE First-Fault Register (`ffr`).
pub const fn pffr() -> PReg {
    PReg(SVE_FFR_ID)
}

/// Whether `p` is a 128-bit vector register (`v0..=v31`).
pub const fn is_vec(p: PReg) -> bool {
    p.0 >= VEC_BASE && p.0 < VEC_BASE + 32
}

/// Whether `p` is an SVE scalable vector register (`z0..=z31`).
pub const fn is_sve_z(p: PReg) -> bool {
    p.0 >= SVE_Z_BASE && p.0 < SVE_Z_BASE + 32
}

/// Whether `p` is an SVE predicate register (`p0..=p15`).
pub const fn is_sve_p(p: PReg) -> bool {
    p.0 >= SVE_P_BASE && p.0 < SVE_P_BASE + 16
}

/// Whether `p` is the SVE First-Fault Register (`ffr`).
pub const fn is_sve_ffr(p: PReg) -> bool {
    p.0 == SVE_FFR_ID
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

/// The SVE scalable vector register [`ZReg`] of a `z0..=z31` `PReg`.
pub fn zreg(p: PReg) -> ZReg {
    debug_assert!(is_sve_z(p), "not an SVE Z register: {p}");
    ZReg::new(p.0 - SVE_Z_BASE)
}

/// The SVE predicate register [`PRegSve`] of a `p0..=p15` `PReg`.
pub fn preg(p: PReg) -> PRegSve {
    debug_assert!(is_sve_p(p), "not an SVE predicate register: {p}");
    PRegSve::new(p.0 - SVE_P_BASE)
}

/// SVE PCS callee-saved Z registers (`z8..=z23`).
pub const CSR_SVE_Z: [u8; 16] = [8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23];
/// SVE PCS callee-saved predicate registers (`p4..=p15`; `p15` is reserved as scratch).
pub const CSR_SVE_P: [u8; 12] = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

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

const STD_CSR_GPRS: [u8; 10] = [19, 20, 21, 22, 23, 24, 25, 26, 27, 28];
const EXT_CSR_GPRS: [u8; 17] = [
    19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 9, 10, 11, 12, 13, 14, 15,
];
const STD_CSR_VREGS: [u8; 8] = [8, 9, 10, 11, 12, 13, 14, 15];
const ALL_CSR_VREGS: [u8; 32] = [
    8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
    0, 1, 2, 3, 4, 5, 6, 7,
];

/// GP argument registers of `CallingConv::PreserveNone`, in LLVM's order. Registers an ordinary
/// call preserves come first, so arguments survive one without being saved.
pub const PRESERVE_NONE_ARG_GPRS: [PReg; 24] = [
    px(20), px(21), px(22), px(23), px(24), px(25), px(26), px(27), px(28),
    px(0), px(1), px(2), px(3), px(4), px(5), px(6), px(7),
    px(10), px(11), px(12), px(13), px(14), px(9), px(15),
];

/// The registers of [`PRESERVE_NONE_ARG_GPRS`] that carry arguments on `os`.
pub const fn preserve_none_arg_gprs(os: Os) -> &'static [PReg] {
    match os {
        // `__chkstk` takes the frame size in `x15`.
        Os::Windows => PRESERVE_NONE_ARG_GPRS.split_at(23).0,
        _ => &PRESERVE_NONE_ARG_GPRS,
    }
}

/// Callee-saved GPR numbers for `cc` (excluding `x29`/`x30`, which are managed by the frame record).
pub const fn callee_saved_gprs_for_cc(cc: CallingConv) -> &'static [u8] {
    match cc {
        CallingConv::PreserveMost | CallingConv::Cold | CallingConv::PreserveAll => &EXT_CSR_GPRS,
        CallingConv::PreserveNone => &[],
        _ => &STD_CSR_GPRS,
    }
}

/// Callee-saved SIMD/FP register numbers for `cc`.
pub const fn callee_saved_vregs_for_cc(cc: CallingConv) -> &'static [u8] {
    match cc {
        CallingConv::PreserveAll => &ALL_CSR_VREGS,
        CallingConv::PreserveNone => &[],
        _ => &STD_CSR_VREGS,
    }
}

/// Returns `true` when `cc` preserves full 128-bit `q` vector registers rather than 64-bit `d` lows.
pub const fn callee_saved_vregs_are_128bit(cc: CallingConv) -> bool {
    matches!(cc, CallingConv::Cold | CallingConv::PreserveAll)
}

/// Exact set of callee-saved physical GPR and SIMD/FP registers for `cc`.
pub fn callee_saved_reg_set_for_cc(cc: CallingConv) -> PRegSet {
    let mut s = PRegSet::empty();
    for &g in callee_saved_gprs_for_cc(cc) {
        s.insert(px(g));
    }
    for &v in callee_saved_vregs_for_cc(cc) {
        s.insert(pv(v));
    }
    s
}

/// Builds the AArch64 allocation environment for a `cc` function on `os`. `x18_free` hands out
/// `x18` as one more temporary; see [`wz_target::TargetSpec::reserves_x18`].
pub fn env_for_function(os: Os, cc: CallingConv, x18_free: bool) -> MachineEnv {
    let mut env = env_for_os_and_cc(os, cc);
    if x18_free {
        env.reserved.remove(px(18));
        let gprs = &mut env.classes[RegClass::Gpr64.index()].preferred_caller_saved;
        let before_x8 = gprs.iter().position(|&r| r == px(8)).unwrap_or(gprs.len());
        gprs.insert(before_x8, px(18));
    }
    env
}

/// Builds the AArch64 allocation environment for `(os, cc)` with `x18` reserved.
pub fn env_for_os_and_cc(os: Os, cc: CallingConv) -> MachineEnv {
    if cc == CallingConv::PreserveNone {
        let mut env = env_for_os(os);
        for class in [RegClass::Gpr64, RegClass::Vec128] {
            let regs = &mut env.classes[class.index()];
            let unsaved = std::mem::take(&mut regs.non_preferred_callee_saved);
            regs.preferred_caller_saved.extend(unsaved);
        }
        return env;
    }
    if !matches!(
        cc,
        CallingConv::PreserveMost | CallingConv::Cold | CallingConv::PreserveAll
    ) {
        return env_for_os(os);
    }
    let mut env = MachineEnv::empty();
    env.stack_align = 16;
    let mut gpr_caller = Vec::new();
    gpr_caller.push(px(8));
    gpr_caller.extend((0..=7).rev().map(px));
    let mut gpr_callee: Vec<PReg> = (19..=28).map(px).collect();
    gpr_callee.extend((9..=15).map(px));
    env.classes[RegClass::Gpr64.index()] = ClassRegs {
        preferred_caller_saved: gpr_caller,
        non_preferred_callee_saved: gpr_callee,
        scratch: vec![px(16)],
    };
    if cc == CallingConv::PreserveAll {
        let mut vec_callee: Vec<PReg> = (8..=15).map(pv).collect();
        vec_callee.extend((16..=30).map(pv));
        vec_callee.extend((0..=7).rev().map(pv));
        env.classes[RegClass::Vec128.index()] = ClassRegs {
            preferred_caller_saved: Vec::new(),
            non_preferred_callee_saved: vec_callee,
            scratch: vec![pv(31)],
        };
    } else {
        let mut vec_caller: Vec<PReg> = (4..=7).rev().map(pv).collect();
        vec_caller.extend((16..=30).map(pv));
        vec_caller.extend((0..=3).rev().map(pv));
        env.classes[RegClass::Vec128.index()] = ClassRegs {
            preferred_caller_saved: vec_caller,
            non_preferred_callee_saved: (8..=15).map(pv).collect(),
            scratch: vec![pv(31)],
        };
    }
    env.reserved = PRegSet::from_slice(&[px(17), px(18), px(29), px(30)]);
    env
}

/// Registers clobbered by a call under `cc` on Darwin / Windows ARM64.
pub fn caller_clobbers_for_cc(cc: CallingConv) -> PRegSet {
    caller_clobbers_for_os_and_cc(Os::MacOs, cc)
}

/// Registers clobbered by a call under `(os, cc)`.
///
/// Note: for `CallingConv::PreserveAll`, no vector registers are clobbered by default;
/// call sites insert the call's actual return registers into the clobber set.
pub fn caller_clobbers_for_os_and_cc(os: Os, cc: CallingConv) -> PRegSet {
    match cc {
        CallingConv::PreserveMost | CallingConv::Cold => {
            let mut s = PRegSet::empty();
            for n in 0..=8 {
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
        CallingConv::PreserveAll => {
            let mut s = PRegSet::empty();
            for n in 0..=8 {
                s.insert(px(n));
            }
            if os == Os::Linux {
                s.insert(px(18));
            }
            s
        }
        CallingConv::PreserveNone => {
            call_clobbers_for_os(os).union(callee_saved_reg_set_for_cc(CallingConv::C))
        }
        _ => call_clobbers_for_os(os),
    }
}

/// Consecutive caller-saved vector register pair reserved as fixed operands for
/// 2-register `tbl` shuffles (`{v28.16b, v29.16b}`).
pub const VEC_TBL2_LO: PReg = pv(28);
pub const VEC_TBL2_HI: PReg = pv(29);

/// Base physical register index for consecutive 2..=4 vector tuples (`v24..=v27`)
/// used by NEON interleaving structure loads/stores (`ld2`/`ld3`/`ld4`/`st2`/`st3`/`st4`).
pub const VEC_STRUCT_BASE: u8 = 24;

/// Low-16 caller-saved vector register reserved for halfword `VecIndexed` (`H4`/`H8`,
/// which architecturally requires `rm.hw() < 16`).
pub const VEC_INDEXED_H_REG: PReg = pv(7);

/// Returns `true` if `p` is an AAPCS64 callee-saved register (`x19..=x28`, `d8..=d15`, `x29`, `x30`).
pub const fn is_callee_saved(p: PReg) -> bool {
    (p.0 >= 19 && p.0 <= 30) || (p.0 >= VEC_BASE + 8 && p.0 <= VEC_BASE + 15)
}

/// Builds the Apple ARM64 allocation environment (`x18` strictly reserved).
pub fn apple_env() -> MachineEnv {
    env_for_os(Os::MacOs)
}

/// Builds the AArch64 allocation environment for `os` with `x18` reserved, which is right
/// everywhere; [`env_for_function`] frees it where the target allows.
pub fn env_for_os(_os: Os) -> MachineEnv {
    let mut env = MachineEnv::empty();
    env.stack_align = 16;
    // Temporaries first, argument registers last (they are mostly pinned by calls).
    let mut gpr_caller: Vec<PReg> = (9..=15).map(px).collect();
    gpr_caller.push(px(8));
    gpr_caller.extend((0..=7).rev().map(px));
    env.classes[RegClass::Gpr64.index()] = ClassRegs {
        preferred_caller_saved: gpr_caller,
        non_preferred_callee_saved: (19..=28).map(px).collect(),
        scratch: vec![px(16)],
    };
    // Prefer caller-saved `v4..=v7` (< 16, rarely used for call arguments) before
    // `v16..=v30` so halfword NEON indexed-element ops (`v0..=v15` only) fuse cleanly
    // while keeping `v0..=v3` last to avoid clobbering primary FP argument registers.
    let mut vec_caller: Vec<PReg> = (4..=7).rev().map(pv).collect();
    vec_caller.extend((16..=30).map(pv));
    vec_caller.extend((0..=3).rev().map(pv));
    env.classes[RegClass::Vec128.index()] = ClassRegs {
        preferred_caller_saved: vec_caller,
        non_preferred_callee_saved: (8..=15).map(pv).collect(),
        scratch: vec![pv(31)],
    };
    env.reserved = PRegSet::from_slice(&[px(17), px(18), px(29), px(30)]);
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

/// Builds the AArch64 SVE allocation environment for `os`.
///
/// Unlike [`env_for_os`] (which keeps `has_aliases = false` for zero overhead on
/// non-SVE functions), this environment enables:
/// - `RegClass::ScalableVec`: `z0..=z30` allocatable (`z0..=z7`, `z24..=z30` caller-saved;
///   `z8..=z23` SVE PCS callee-saved), `z31` reserved as scratch matching `pv(31)`,
///   spilling into the scalable Z bank (`1 × VL` per slot).
/// - `RegClass::Predicate`: `p0..=p14` allocatable (`p0..=p3` caller-saved,
///   `p4..=p14` SVE PCS callee-saved), `p15` scratch, spilling into the scalable P bank
///   (`1 × PL` per slot).
/// - `pffr()` (`PReg(112)`) in `reserved`.
/// - Bidirectional `pz(n) <-> pv(n)` aliases for `n = 0..=31` (`has_aliases = true`),
///   since architectural `vN` is the low 128 bits of `zN`.
pub fn arm64_sve_env(os: Os) -> MachineEnv {
    arm64_sve_env_for_function(os, CallingConv::C, false)
}

/// Builds the AArch64 SVE allocation environment for `(os, cc)`; `x18_free` as in
/// [`env_for_function`].
pub fn arm64_sve_env_for_function(os: Os, cc: CallingConv, x18_free: bool) -> MachineEnv {
    let mut env = env_for_function(os, cc, x18_free);

    // Scalable Z bank: prefer caller-saved `z24..=z30`, then argument regs `z7..=z0`.
    // `z8..=z23` are SVE PCS callee-saved; `z31` is scratch (aliases `pv(31)` scratch).
    let mut z_caller: Vec<PReg> = (24..=30).map(pz).collect();
    z_caller.extend((0..=7).rev().map(pz));
    env.classes[RegClass::ScalableVec.index()] = ClassRegs {
        preferred_caller_saved: z_caller,
        non_preferred_callee_saved: (8..=23).map(pz).collect(),
        scratch: vec![pz(31)],
    };
    env.is_scalable[RegClass::ScalableVec.index()] = true;
    env.spill_vscale_units[RegClass::ScalableVec.index()] = 1;

    // Scalable P bank: `p0..=p3` caller-saved, `p4..=p14` callee-saved, `p15` scratch.
    env.classes[RegClass::Predicate.index()] = ClassRegs {
        preferred_caller_saved: (0..=3).rev().map(pp).collect(),
        non_preferred_callee_saved: (4..=14).map(pp).collect(),
        scratch: vec![pp(15)],
    };
    env.is_scalable[RegClass::Predicate.index()] = true;
    env.spill_vscale_units[RegClass::Predicate.index()] = 1;

    // FFR is strictly reserved (never allocated by regalloc).
    env.reserved.insert(pffr());

    // Architectural overlap: `vN` is the low 128 bits of `zN` for all `n = 0..=31`.
    env.aliases.reserve(32);
    for n in 0..=31u8 {
        env.aliases.push((pz(n), PRegSet::empty().with(pv(n))));
    }

    env
}

/// Registers clobbered by a call under the AArch64 SVE PCS for `os`
/// (preserves `z8..=z23` and `p4..=p15`; clobbers `z0..=z7`, `z24..=z30`, `p0..=p3`,
/// `v0..=v7`, `v16..=v30`, and caller-saved GPRs).
pub fn sve_call_clobbers_for_os(os: Os) -> PRegSet {
    let mut s = call_clobbers_for_os(os);
    for n in 0..=7 {
        s.insert(pz(n));
    }
    for n in 24..=30 {
        s.insert(pz(n));
    }
    for n in 0..=3 {
        s.insert(pp(n));
    }
    s
}

/// Registers clobbered by a base-AAPCS64 call from an SVE function:
/// base-PCS callees only preserve `d8..=d15` (low 64 bits), so ALL `z0..=z30` and
/// `p0..=p14` are clobbered across a non-SVE call.
pub fn sve_base_pcs_call_clobbers_for_os(os: Os) -> PRegSet {
    sve_base_pcs_call_clobbers_for_os_and_cc(os, CallingConv::C)
}

/// Registers clobbered by a base-PCS call with calling convention `cc` from an SVE function.
pub fn sve_base_pcs_call_clobbers_for_os_and_cc(os: Os, cc: CallingConv) -> PRegSet {
    let mut s = caller_clobbers_for_os_and_cc(os, cc);
    for n in 0..=30 {
        s.insert(pz(n));
    }
    for n in 0..=14 {
        s.insert(pp(n));
    }
    s
}

/// Registers clobbered by Linux ELF64 AArch64 `TLSDESC` dynamic TLS access.
///
/// Per the AArch64 TLSDESC ABI, the resolver call (`blr x1`) clobbers only
/// `x0`, `x30` (`lr`), and `NZCV`; the emitted sequence also uses `x1` for
/// the resolver pointer and `mrs x1, tpidr_el0`. All other GPRs (`x2..=x29`)
/// and all SIMD/FP registers (`v0..=v31`) are preserved.
pub fn tlsdesc_clobbers() -> PRegSet {
    PRegSet::from_slice(&[px(0), px(1)])
}
