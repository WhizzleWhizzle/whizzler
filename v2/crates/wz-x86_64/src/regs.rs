//! x86-64 physical register numbering, aliasing, allocation environments, and
//! call-clobber masks for `wz-regalloc` (`07-wz-x86_64.md` §2.1 & §4).
//!
//! Compact `PReg` space (`0..120 <= PReg::NUM = 128`):
//! - `0..16`:   `Gpr64`     (`PReg(gpr.enc())`: `rax..r15`)
//! - `16..48`:  `Vec128`    (`PReg(16 + n)`:    `xmm0..xmm31`)
//! - `48..80`:  `Vec256`    (`PReg(48 + n)`:    `ymm0..ymm31`)
//! - `80..112`: `Vec512`    (`PReg(80 + n)`:    `zmm0..zmm31`)
//! - `112..120`: `Predicate` (`PReg(112 + k)`:  `k0..k7`)
//!
//! Bank `n` (`0..32`) mutually aliases `{xmmN, ymmN, zmmN}` via
//! [`MachineEnv::aliases`], ensuring `wz-regalloc` never assigns overlapping
//! widths of the same physical vector register simultaneously.

use wz_regalloc::{ClassRegs, MachineEnv, PReg, PRegSet, RegClass};
use wz_target::{CallingConv, TargetSpec, X86_64Features};

use crate::abi::AbiKind;
use crate::enc::regs::{Gpr, KReg, VecReg, VecWidth};

/// Base `PReg` id of `Gpr64` (`0..16`).
pub const GPR_BASE: u8 = 0;
/// Base `PReg` id of `Vec128` (`16..48`, `xmm0..xmm31`).
pub const XMM_BASE: u8 = 16;
/// Base `PReg` id of `Vec256` (`48..80`, `ymm0..ymm31`).
pub const YMM_BASE: u8 = 48;
/// Base `PReg` id of `Vec512` (`80..112`, `zmm0..zmm31`).
pub const ZMM_BASE: u8 = 80;
/// Base `PReg` id of `Predicate` (`112..120`, `k0..k7`).
pub const KREG_BASE: u8 = 112;
/// Total physical register IDs assigned by the x86-64 backend (`120 <= 128`).
pub const TOTAL_PREGS: u8 = 120;

/// Allocator scratch GPR (used transiently for parallel-move cycle breaking).
pub const SCRATCH_GPR_ALLOC: Gpr = Gpr::R11;
/// Emission scratch GPR (shares `r11` with `SCRATCH_GPR_ALLOC`; never overlaps instruction emission).
pub const SCRATCH_GPR_EMIT: Gpr = Gpr::R11;
/// Allocator scratch vector bank index (`xmm15` / `ymm15` / `zmm15`).
pub const SCRATCH_VEC_IDX: u8 = 15;
/// Allocator scratch AVX-512 opmask register (`k7`).
pub const SCRATCH_KREG: KReg = KReg::K7;

/// Win64 positional integer argument registers (`rcx`, `rdx`, `r8`, `r9`).
pub const WIN64_ARG_GPRS: [Gpr; 4] = [Gpr::Rcx, Gpr::Rdx, Gpr::R8, Gpr::R9];
/// Win64 positional FP/vector argument register indices (`xmm0..xmm3`).
pub const WIN64_ARG_XMM_IDXS: [u8; 4] = [0, 1, 2, 3];
/// Microsoft x64 `__vectorcall` FP/vector argument register indices (`xmm0..xmm5`).
pub const VECTORCALL_ARG_XMM_IDXS: [u8; 6] = [0, 1, 2, 3, 4, 5];

/// System V AMD64 integer argument registers (`rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9`).
pub const SYSV64_ARG_GPRS: [Gpr; 6] = [Gpr::Rdi, Gpr::Rsi, Gpr::Rdx, Gpr::Rcx, Gpr::R8, Gpr::R9];
/// `CallingConv::PreserveNone` argument registers for integers of 32 bits and more, in LLVM's
/// order. Code between a function's entry and its calls keeps the last two elsewhere, see
/// [`arg_vreg_home`].
pub const PRESERVE_NONE_ARG_GPRS: [Gpr; 12] = [
    Gpr::R12,
    Gpr::R13,
    Gpr::R14,
    Gpr::R15,
    Gpr::Rdi,
    Gpr::Rsi,
    Gpr::Rdx,
    Gpr::Rcx,
    Gpr::R8,
    Gpr::R9,
    Gpr::R11,
    Gpr::Rax,
];

/// The register that holds the argument passed in `reg` right after function entry and right
/// before a call. `r11` is scratch and `rax` holds the target of an indirect tail call, so
/// `CallingConv::PreserveNone` moves them to and from two registers it passes nothing in.
pub fn arg_vreg_home(cc: CallingConv, reg: PReg) -> PReg {
    match gpr_of(reg) {
        Some(Gpr::R11) if cc == CallingConv::PreserveNone => preg_gpr(Gpr::R10),
        Some(Gpr::Rax) if cc == CallingConv::PreserveNone => preg_gpr(Gpr::Rbx),
        _ => reg,
    }
}

/// System V AMD64 FP/vector argument register indices (`xmm0..xmm7`).
pub const SYSV64_ARG_XMM_IDXS: [u8; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

/// Win64 non-volatile GPRs (`rbx`, `rbp`, `rdi`, `rsi`, `r12..r15`).
pub const WIN64_CALLEE_SAVED_GPRS: [Gpr; 8] = [
    Gpr::Rbx,
    Gpr::Rbp,
    Gpr::Rdi,
    Gpr::Rsi,
    Gpr::R12,
    Gpr::R13,
    Gpr::R14,
    Gpr::R15,
];
/// Win64 non-volatile 128-bit XMM register indices (`xmm6..xmm15`).
pub const WIN64_CALLEE_SAVED_XMM_IDXS: [u8; 10] = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// System V AMD64 non-volatile GPRs (`rbx`, `rbp`, `r12..r15`).
pub const SYSV64_CALLEE_SAVED_GPRS: [Gpr; 6] = [
    Gpr::Rbx,
    Gpr::Rbp,
    Gpr::R12,
    Gpr::R13,
    Gpr::R14,
    Gpr::R15,
];

/// `CallingConv::Cold` non-volatile GPRs (all GPRs except `rax`, `rsp`, `r10`, `r11`).
pub const COLD_CALLEE_SAVED_GPRS: [Gpr; 12] = [
    Gpr::Rbx,
    Gpr::Rbp,
    Gpr::Rcx,
    Gpr::Rdx,
    Gpr::Rsi,
    Gpr::Rdi,
    Gpr::R8,
    Gpr::R9,
    Gpr::R12,
    Gpr::R13,
    Gpr::R14,
    Gpr::R15,
];

/// `CallingConv::PreserveAll` non-volatile GPRs (all GPRs except `rax`, `rsp`, `r11`).
pub const PRESERVE_ALL_CALLEE_SAVED_GPRS: [Gpr; 13] = [
    Gpr::Rbx,
    Gpr::Rbp,
    Gpr::Rcx,
    Gpr::Rdx,
    Gpr::Rsi,
    Gpr::Rdi,
    Gpr::R8,
    Gpr::R9,
    Gpr::R10,
    Gpr::R12,
    Gpr::R13,
    Gpr::R14,
    Gpr::R15,
];

/// `CallingConv::PreserveMost` non-volatile GPRs. LLVM's callers count on `rax` too when it
/// returns nothing; ours do not.
pub const PRESERVE_MOST_CALLEE_SAVED_GPRS: [Gpr; 14] = [
    Gpr::Rax,
    Gpr::Rbx,
    Gpr::Rbp,
    Gpr::Rcx,
    Gpr::Rdx,
    Gpr::Rsi,
    Gpr::Rdi,
    Gpr::R8,
    Gpr::R9,
    Gpr::R10,
    Gpr::R12,
    Gpr::R13,
    Gpr::R14,
    Gpr::R15,
];

/// All 16 low-bank 128-bit XMM register indices (`xmm0..xmm15`), preserved by
/// `CallingConv::Cold` and `CallingConv::PreserveAll`.
pub const ALL_CALLEE_SAVED_XMM_IDXS: [u8; 16] =
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Returns the non-volatile GPRs (including `rbp`) for a function compiled with `(abi, cc)`.
///
/// Exact complement of [`call_clobbers`] on GPRs (excluding `rsp`), except that a
/// `CallingConv::PreserveMost` callee saves more than its callers here rely on.
#[inline]
pub const fn callee_saved_gprs(abi: AbiKind, cc: CallingConv) -> &'static [Gpr] {
    match cc {
        CallingConv::Cold => &COLD_CALLEE_SAVED_GPRS,
        CallingConv::PreserveMost => &PRESERVE_MOST_CALLEE_SAVED_GPRS,
        CallingConv::PreserveAll => &PRESERVE_ALL_CALLEE_SAVED_GPRS,
        CallingConv::Win64 | CallingConv::Vectorcall | CallingConv::EfiApi => {
            &WIN64_CALLEE_SAVED_GPRS
        }
        CallingConv::SysV64 => &SYSV64_CALLEE_SAVED_GPRS,
        CallingConv::PreserveNone => &[Gpr::Rbp],
        _ => match abi {
            AbiKind::Win64 => &WIN64_CALLEE_SAVED_GPRS,
            AbiKind::SysV64 => &SYSV64_CALLEE_SAVED_GPRS,
        },
    }
}

/// Returns the non-volatile low-128-bit XMM register indices for a function compiled with `(abi, cc)`.
///
/// Exact complement of [`call_clobbers`] on `xmm0..=xmm15`, with the same exception.
#[inline]
pub const fn callee_saved_xmm_idxs(abi: AbiKind, cc: CallingConv) -> &'static [u8] {
    match cc {
        CallingConv::Cold | CallingConv::PreserveAll => &ALL_CALLEE_SAVED_XMM_IDXS,
        CallingConv::PreserveNone => &[],
        CallingConv::Win64 | CallingConv::Vectorcall | CallingConv::EfiApi => {
            &WIN64_CALLEE_SAVED_XMM_IDXS
        }
        CallingConv::SysV64 => &[],
        _ => match abi {
            AbiKind::Win64 => &WIN64_CALLEE_SAVED_XMM_IDXS,
            AbiKind::SysV64 => &[],
        },
    }
}

/// Returns the exact [`PRegSet`] of physical registers (`Gpr64` and low-128-bit `Vec128`)
/// that a callee with `(abi, cc)` must preserve across calls.
pub fn callee_saved_reg_set(abi: AbiKind, cc: CallingConv) -> PRegSet {
    let mut set = PRegSet::empty();
    for &g in callee_saved_gprs(abi, cc) {
        set.insert(preg_gpr(g));
    }
    for &n in callee_saved_xmm_idxs(abi, cc) {
        set.insert(preg_xmm(n));
    }
    set
}

/// Converts a general-purpose register to its `wz-regalloc` [`PReg`].
#[inline]
pub const fn preg_gpr(gpr: Gpr) -> PReg {
    PReg(GPR_BASE + gpr.enc())
}

/// Extracts the [`Gpr`] if `p` belongs to the `Gpr64` bank (`0..16`).
#[inline]
pub const fn gpr_of(p: PReg) -> Option<Gpr> {
    if p.0 < 16 {
        Gpr::from_enc(p.0)
    } else {
        None
    }
}

/// Converts an `xmmN` register index (`0..32`) to its [`PReg`] (`16..48`).
#[inline]
pub const fn preg_xmm(n: u8) -> PReg {
    debug_assert!(n < 32);
    PReg(XMM_BASE + n)
}

/// Converts a `ymmN` register index (`0..32`) to its [`PReg`] (`48..80`).
#[inline]
pub const fn preg_ymm(n: u8) -> PReg {
    debug_assert!(n < 32);
    PReg(YMM_BASE + n)
}

/// Converts a `zmmN` register index (`0..32`) to its [`PReg`] (`80..112`).
#[inline]
pub const fn preg_zmm(n: u8) -> PReg {
    debug_assert!(n < 32);
    PReg(ZMM_BASE + n)
}

/// Converts a vector register index (`0..32`) and width to its [`PReg`].
#[inline]
pub const fn preg_vec(n: u8, width: VecWidth) -> PReg {
    match width {
        VecWidth::V128 => preg_xmm(n),
        VecWidth::V256 => preg_ymm(n),
        VecWidth::V512 => preg_zmm(n),
    }
}

/// Converts an AVX-512 opmask register `k0..k7` to its [`PReg`] (`112..120`).
#[inline]
pub const fn preg_k(k: KReg) -> PReg {
    PReg(KREG_BASE + k.enc())
}

/// Extracts `(VecReg, VecWidth)` if `p` belongs to `Vec128`, `Vec256`, or `Vec512`.
#[inline]
pub const fn vec_reg_of(p: PReg) -> Option<(VecReg, VecWidth)> {
    match p.0 {
        XMM_BASE..YMM_BASE => Some((VecReg::new(p.0 - XMM_BASE), VecWidth::V128)),
        YMM_BASE..ZMM_BASE => Some((VecReg::new(p.0 - YMM_BASE), VecWidth::V256)),
        ZMM_BASE..KREG_BASE => Some((VecReg::new(p.0 - ZMM_BASE), VecWidth::V512)),
        _ => None,
    }
}

/// Extracts the [`KReg`] if `p` belongs to the `Predicate` bank (`112..120`).
#[inline]
pub const fn kreg_of(p: PReg) -> Option<KReg> {
    match p.0 {
        KREG_BASE..TOTAL_PREGS => KReg::from_enc(p.0 - KREG_BASE),
        _ => None,
    }
}

/// Returns the [`RegClass`] of any valid x86-64 [`PReg`].
#[inline]
pub const fn preg_class(p: PReg) -> Option<RegClass> {
    if p.0 < XMM_BASE {
        Some(RegClass::Gpr64)
    } else if p.0 < YMM_BASE {
        Some(RegClass::Vec128)
    } else if p.0 < ZMM_BASE {
        Some(RegClass::Vec256)
    } else if p.0 < KREG_BASE {
        Some(RegClass::Vec512)
    } else if p.0 < TOTAL_PREGS {
        Some(RegClass::Predicate)
    } else {
        None
    }
}

/// Populates symmetric `{xmmN, ymmN, zmmN}` alias masks for all 32 vector banks.
fn populate_vector_aliases(env: &mut MachineEnv) {
    env.aliases.reserve(32 * 3);
    for n in 0..32u8 {
        let x = preg_xmm(n);
        let y = preg_ymm(n);
        let z = preg_zmm(n);
        let bank = PRegSet::empty().with(x).with(y).with(z);
        env.aliases.push((x, bank));
        env.aliases.push((y, bank));
        env.aliases.push((z, bank));
    }
}

/// Builds the Microsoft x64 (`Win64`) [`MachineEnv`] for `wz-regalloc`.
///
/// - Reserves `rsp` (always), `r10` (emission scratch), `k0` (EVEX unmasked sentinel),
///   and `rbp` when `reserve_fp` is set.
/// - Assigns `r11` as `Gpr64` allocator scratch, `xmm15`/`ymm15`/`zmm15` as vector
///   allocator scratch (gated by AVX / AVX-512F), and `k7` as `Predicate` scratch.
/// - Marks `rbx`, `rdi`, `rsi`, `r12..r15` (and `rbp` if `!reserve_fp`) plus
///   `xmm6..xmm14` (and their overlapping `ymm6..ymm14`/`zmm6..zmm14` views so dirtying
///   them triggers Win64 `xmm6..xmm14` prologue preservation) as callee-saved.
///   Note: `xmm15` is reserved as vector scratch; prologue/epilogue emission saves
///   `xmm15` whenever allocator edits touch it.
pub fn win64_env(features: X86_64Features, reserve_fp: bool) -> MachineEnv {
    let mut env = MachineEnv::empty();
    env.stack_align = 16;

    // GPR64: caller-saved in reverse argument order (preferring r10, then high arg slots).
    let gpr_caller = vec![
        preg_gpr(Gpr::R10),
        preg_gpr(Gpr::R9),
        preg_gpr(Gpr::R8),
        preg_gpr(Gpr::Rdx),
        preg_gpr(Gpr::Rcx),
        preg_gpr(Gpr::Rax),
    ];
    let mut gpr_callee = vec![
        preg_gpr(Gpr::Rbx),
        preg_gpr(Gpr::R12),
        preg_gpr(Gpr::R13),
        preg_gpr(Gpr::R14),
        preg_gpr(Gpr::R15),
        preg_gpr(Gpr::Rsi),
        preg_gpr(Gpr::Rdi),
    ];
    if !reserve_fp {
        gpr_callee.push(preg_gpr(Gpr::Rbp));
    }
    env.classes[RegClass::Gpr64.index()] = ClassRegs {
        preferred_caller_saved: gpr_caller,
        non_preferred_callee_saved: gpr_callee,
        scratch: vec![preg_gpr(SCRATCH_GPR_ALLOC)],
    };

    let has_avx = features.supports_avx();
    let has_avx512 = features.supports_avx512();

    // Vec128: xmm0..xmm5 caller-saved, xmm6..xmm14 callee-saved, xmm15 scratch.
    // Keep 128-bit and 256-bit register pools in low-16 (`0..15`): scalar FP and
    // V128/V256 emitters use SSE/VEX encodings (many of which have no EVEX form
    // without AVX-512BW/DQ or at all). Full 32-bank EVEX allocation is enabled on
    // `RegClass::Vec512` (`zmm0..14`, `zmm16..31`).
    let xmm_caller: Vec<PReg> = (0..=5u8).rev().map(preg_xmm).collect();
    let xmm_callee: Vec<PReg> = (6..=14u8).map(preg_xmm).collect();
    env.classes[RegClass::Vec128.index()] = ClassRegs {
        preferred_caller_saved: xmm_caller,
        non_preferred_callee_saved: xmm_callee,
        scratch: vec![preg_xmm(SCRATCH_VEC_IDX)],
    };

    // Vec256: gated by AVX (OSXSAVE + XCR0[2:1] + AVX); kept in ymm0..ymm14 (VEX-safe).
    if has_avx {
        let ymm_caller: Vec<PReg> = (0..=5u8).rev().map(preg_ymm).collect();
        // Writing ymm6..ymm14 modifies the low 128-bit callee-saved xmm6..xmm14 on Win64.
        let ymm_callee: Vec<PReg> = (6..=14u8).map(preg_ymm).collect();
        env.classes[RegClass::Vec256.index()] = ClassRegs {
            preferred_caller_saved: ymm_caller,
            non_preferred_callee_saved: ymm_callee,
            scratch: vec![preg_ymm(SCRATCH_VEC_IDX)],
        };
    }

    // Vec512 + Predicate: gated by AVX-512F (OSXSAVE + XCR0[7,6,5,2,1] + AVX512F).
    if has_avx512 {
        let mut zmm_caller: Vec<PReg> = (0..=5u8).rev().map(preg_zmm).collect();
        zmm_caller.extend((16..32u8).map(preg_zmm));
        // Writing zmm6..zmm14 modifies the low 128-bit callee-saved xmm6..xmm14 on Win64.
        let zmm_callee: Vec<PReg> = (6..=14u8).map(preg_zmm).collect();
        env.classes[RegClass::Vec512.index()] = ClassRegs {
            preferred_caller_saved: zmm_caller,
            non_preferred_callee_saved: zmm_callee,
            scratch: vec![preg_zmm(SCRATCH_VEC_IDX)],
        };

        env.classes[RegClass::Predicate.index()] = ClassRegs {
            preferred_caller_saved: [
                KReg::K1,
                KReg::K2,
                KReg::K3,
                KReg::K4,
                KReg::K5,
                KReg::K6,
            ]
            .into_iter()
            .map(preg_k)
            .collect(),
            non_preferred_callee_saved: Vec::new(),
            scratch: vec![preg_k(SCRATCH_KREG)],
        };
    }

    env.reserved = PRegSet::empty()
        .with(preg_gpr(Gpr::Rsp))
        .with(preg_k(KReg::K0));
    if reserve_fp {
        env.reserved.insert(preg_gpr(Gpr::Rbp));
    }

    populate_vector_aliases(&mut env);
    env
}

/// Builds the System V AMD64 (`SysV64`) [`MachineEnv`] for `wz-regalloc`.
///
/// - Reserves `rsp` (always), `r10` (emission scratch), `k0` (EVEX unmasked sentinel),
///   and `rbp` when `reserve_fp` is set.
/// - Assigns `r11` as `Gpr64` allocator scratch, `xmm15`/`ymm15`/`zmm15` as vector
///   allocator scratch, and `k7` as `Predicate` scratch.
/// - Marks `rbx`, `r12..r15` (and `rbp` if `!reserve_fp`) as callee-saved; all
///   vector and opmask registers are caller-saved under SysV64.
pub fn sysv64_env(features: X86_64Features, reserve_fp: bool) -> MachineEnv {
    let mut env = MachineEnv::empty();
    env.stack_align = 16;

    // GPR64: caller-saved in reverse argument order (preferring r10, then high arg slots).
    let gpr_caller = vec![
        preg_gpr(Gpr::R10),
        preg_gpr(Gpr::R9),
        preg_gpr(Gpr::R8),
        preg_gpr(Gpr::Rcx),
        preg_gpr(Gpr::Rdx),
        preg_gpr(Gpr::Rsi),
        preg_gpr(Gpr::Rdi),
        preg_gpr(Gpr::Rax),
    ];
    let mut gpr_callee = vec![
        preg_gpr(Gpr::Rbx),
        preg_gpr(Gpr::R12),
        preg_gpr(Gpr::R13),
        preg_gpr(Gpr::R14),
        preg_gpr(Gpr::R15),
    ];
    if !reserve_fp {
        gpr_callee.push(preg_gpr(Gpr::Rbp));
    }
    env.classes[RegClass::Gpr64.index()] = ClassRegs {
        preferred_caller_saved: gpr_caller,
        non_preferred_callee_saved: gpr_callee,
        scratch: vec![preg_gpr(SCRATCH_GPR_ALLOC)],
    };

    let has_avx = features.supports_avx();
    let has_avx512 = features.supports_avx512();

    // Vec128: xmm8..xmm14 preferred first (not arg regs), then xmm7..xmm0 (low-16 SSE/VEX-safe).
    let mut xmm_caller: Vec<PReg> = (8..=14u8).rev().map(preg_xmm).collect();
    xmm_caller.extend((0..=7u8).rev().map(preg_xmm));
    env.classes[RegClass::Vec128.index()] = ClassRegs {
        preferred_caller_saved: xmm_caller,
        non_preferred_callee_saved: Vec::new(),
        scratch: vec![preg_xmm(SCRATCH_VEC_IDX)],
    };

    if has_avx {
        let mut ymm_caller: Vec<PReg> = (8..=14u8).rev().map(preg_ymm).collect();
        ymm_caller.extend((0..=7u8).rev().map(preg_ymm));
        env.classes[RegClass::Vec256.index()] = ClassRegs {
            preferred_caller_saved: ymm_caller,
            non_preferred_callee_saved: Vec::new(),
            scratch: vec![preg_ymm(SCRATCH_VEC_IDX)],
        };
    }

    if has_avx512 {
        let mut zmm_caller: Vec<PReg> = (8..=14u8).rev().map(preg_zmm).collect();
        zmm_caller.extend((16..32u8).map(preg_zmm));
        zmm_caller.extend((0..=7u8).rev().map(preg_zmm));
        env.classes[RegClass::Vec512.index()] = ClassRegs {
            preferred_caller_saved: zmm_caller,
            non_preferred_callee_saved: Vec::new(),
            scratch: vec![preg_zmm(SCRATCH_VEC_IDX)],
        };

        env.classes[RegClass::Predicate.index()] = ClassRegs {
            preferred_caller_saved: [
                KReg::K1,
                KReg::K2,
                KReg::K3,
                KReg::K4,
                KReg::K5,
                KReg::K6,
            ]
            .into_iter()
            .map(preg_k)
            .collect(),
            non_preferred_callee_saved: Vec::new(),
            scratch: vec![preg_k(SCRATCH_KREG)],
        };
    }

    env.reserved = PRegSet::empty()
        .with(preg_gpr(Gpr::Rsp))
        .with(preg_k(KReg::K0));
    if reserve_fp {
        env.reserved.insert(preg_gpr(Gpr::Rbp));
    }

    populate_vector_aliases(&mut env);
    env
}

/// Builds the exact [`MachineEnv`] for a function definition with `(abi, cc, features, reserve_fp)`.
///
/// Standard `Win64`/`SysV64` conventions delegate directly to [`win64_env`]/[`sysv64_env`].
/// `CallingConv::{Cold, PreserveMost, PreserveAll}` mark every non-clobbered GPR (and
/// `xmm0..=xmm14` + overlapping `ymm`/`zmm` views for `Cold`/`PreserveAll`) as callee-saved
/// so `wz-regalloc` and [`crate::frame::FrameLayout`] agree 100% with [`call_clobbers`].
pub fn env_for_func(
    abi: AbiKind,
    cc: CallingConv,
    features: X86_64Features,
    reserve_fp: bool,
) -> MachineEnv {
    match cc {
        CallingConv::Cold
        | CallingConv::PreserveMost
        | CallingConv::PreserveAll
        | CallingConv::PreserveNone => {}
        CallingConv::Win64 | CallingConv::Vectorcall | CallingConv::EfiApi => {
            return win64_env(features, reserve_fp);
        }
        CallingConv::SysV64 => return sysv64_env(features, reserve_fp),
        _ => {
            return match abi {
                AbiKind::Win64 => win64_env(features, reserve_fp),
                AbiKind::SysV64 => sysv64_env(features, reserve_fp),
            };
        }
    }

    let mut env = MachineEnv::empty();
    env.stack_align = 16;

    let (mut gpr_caller, mut gpr_callee) = match cc {
        CallingConv::Cold => (
            vec![preg_gpr(Gpr::R10), preg_gpr(Gpr::Rax)],
            vec![
                preg_gpr(Gpr::Rbx),
                preg_gpr(Gpr::R12),
                preg_gpr(Gpr::R13),
                preg_gpr(Gpr::R14),
                preg_gpr(Gpr::R15),
                preg_gpr(Gpr::R9),
                preg_gpr(Gpr::R8),
                preg_gpr(Gpr::Rdx),
                preg_gpr(Gpr::Rcx),
                preg_gpr(Gpr::Rsi),
                preg_gpr(Gpr::Rdi),
            ],
        ),
        CallingConv::PreserveMost | CallingConv::PreserveAll => (
            vec![preg_gpr(Gpr::Rax)],
            vec![
                preg_gpr(Gpr::R10),
                preg_gpr(Gpr::Rbx),
                preg_gpr(Gpr::R12),
                preg_gpr(Gpr::R13),
                preg_gpr(Gpr::R14),
                preg_gpr(Gpr::R15),
                preg_gpr(Gpr::R9),
                preg_gpr(Gpr::R8),
                preg_gpr(Gpr::Rdx),
                preg_gpr(Gpr::Rcx),
                preg_gpr(Gpr::Rsi),
                preg_gpr(Gpr::Rdi),
            ],
        ),
        CallingConv::PreserveNone => (
            [Gpr::R10, Gpr::Rbx]
                .into_iter()
                .chain(PRESERVE_NONE_ARG_GPRS[..10].iter().rev().copied())
                .chain([Gpr::Rax])
                .map(preg_gpr)
                .collect(),
            Vec::new(),
        ),
        _ => unreachable!(),
    };
    if cc == CallingConv::PreserveMost {
        gpr_callee.append(&mut gpr_caller);
    }
    if !reserve_fp {
        gpr_callee.push(preg_gpr(Gpr::Rbp));
    }
    env.classes[RegClass::Gpr64.index()] = ClassRegs {
        preferred_caller_saved: gpr_caller,
        non_preferred_callee_saved: gpr_callee,
        scratch: vec![preg_gpr(SCRATCH_GPR_ALLOC)],
    };

    let has_avx = features.supports_avx();
    let has_avx512 = features.supports_avx512();
    let preserves_xmm = matches!(cc, CallingConv::Cold | CallingConv::PreserveAll);

    if preserves_xmm {
        let mut xmm_callee: Vec<PReg> = (8..=14u8).rev().map(preg_xmm).collect();
        xmm_callee.extend((0..=7u8).rev().map(preg_xmm));
        env.classes[RegClass::Vec128.index()] = ClassRegs {
            preferred_caller_saved: Vec::new(),
            non_preferred_callee_saved: xmm_callee,
            scratch: vec![preg_xmm(SCRATCH_VEC_IDX)],
        };

        if has_avx {
            let mut ymm_callee: Vec<PReg> = (8..=14u8).rev().map(preg_ymm).collect();
            ymm_callee.extend((0..=7u8).rev().map(preg_ymm));
            env.classes[RegClass::Vec256.index()] = ClassRegs {
                preferred_caller_saved: Vec::new(),
                non_preferred_callee_saved: ymm_callee,
                scratch: vec![preg_ymm(SCRATCH_VEC_IDX)],
            };
        }

        if has_avx512 {
            let zmm_caller: Vec<PReg> = (16..32u8).map(preg_zmm).collect();
            let mut zmm_callee: Vec<PReg> = (8..=14u8).rev().map(preg_zmm).collect();
            zmm_callee.extend((0..=7u8).rev().map(preg_zmm));
            env.classes[RegClass::Vec512.index()] = ClassRegs {
                preferred_caller_saved: zmm_caller,
                non_preferred_callee_saved: zmm_callee,
                scratch: vec![preg_zmm(SCRATCH_VEC_IDX)],
            };
        }
    } else {
        // Vectors as the platform's own convention has them, except that nothing survives
        // `PreserveNone`.
        let platform = match (abi, cc) {
            (AbiKind::Win64, CallingConv::PreserveMost) => win64_env(features, reserve_fp),
            _ => sysv64_env(features, reserve_fp),
        };
        for class in [RegClass::Vec128, RegClass::Vec256, RegClass::Vec512] {
            env.classes[class.index()] = platform.classes[class.index()].clone();
        }
    }

    if has_avx512 {
        env.classes[RegClass::Predicate.index()] = ClassRegs {
            preferred_caller_saved: [
                KReg::K1,
                KReg::K2,
                KReg::K3,
                KReg::K4,
                KReg::K5,
                KReg::K6,
            ]
            .into_iter()
            .map(preg_k)
            .collect(),
            non_preferred_callee_saved: Vec::new(),
            scratch: vec![preg_k(SCRATCH_KREG)],
        };
    }

    env.reserved = PRegSet::empty()
        .with(preg_gpr(Gpr::Rsp))
        .with(preg_k(KReg::K0));
    if reserve_fp {
        env.reserved.insert(preg_gpr(Gpr::Rbp));
    }

    populate_vector_aliases(&mut env);
    env
}
fn insert_all_vec_clobbers(set: &mut PRegSet, features: X86_64Features) {
    let has_avx = features.supports_avx();
    let has_avx512 = features.supports_avx512();
    let has_avx512vl = has_avx512 && features.avx512vl;

    for n in 0..16u8 {
        set.insert(preg_xmm(n));
    }
    if has_avx512vl {
        for n in 16..32u8 {
            set.insert(preg_xmm(n));
        }
    }
    if has_avx {
        for n in 0..16u8 {
            set.insert(preg_ymm(n));
        }
        if has_avx512vl {
            for n in 16..32u8 {
                set.insert(preg_ymm(n));
            }
        }
    }
    if has_avx512 {
        for n in 0..32u8 {
            set.insert(preg_zmm(n));
        }
        for k in KReg::ALL {
            set.insert(preg_k(k));
        }
    }
}

/// Inserts Win64 vector/opmask call clobbers:
/// - `xmm0..xmm5` (and `xmm16..xmm31` under AVX-512VL) are always volatile.
/// - `xmm6..xmm15` low 128 bits are preserved across Win64 calls, while upper
///   `ymm6..ymm15` / `zmm6..zmm15` bits and all `k0..k7` opmasks are volatile
///   whenever AVX / AVX-512F is active.
fn insert_win64_vec_clobbers(set: &mut PRegSet, features: X86_64Features) {
    let has_avx = features.supports_avx();
    let has_avx512 = features.supports_avx512();
    let has_avx512vl = has_avx512 && features.avx512vl;

    for n in 0..6u8 {
        set.insert(preg_xmm(n));
    }
    if has_avx512vl {
        for n in 16..32u8 {
            set.insert(preg_xmm(n));
        }
    }
    if has_avx {
        // Upper 128 bits of all YMM registers are volatile on Win64.
        for n in 0..16u8 {
            set.insert(preg_ymm(n));
        }
        if has_avx512vl {
            for n in 16..32u8 {
                set.insert(preg_ymm(n));
            }
        }
    }
    if has_avx512 {
        for n in 0..32u8 {
            set.insert(preg_zmm(n));
        }
        for k in KReg::ALL {
            set.insert(preg_k(k));
        }
    }
}

/// Computes the exact set of physical registers clobbered across a call under `cc`.
///
/// For platform-generic conventions (`C`, `Rust`, `Fast`, `Tail`), this uses the
/// conservative System V AMD64 superset; use [`call_clobbers_for_target`] when a
/// concrete [`TargetSpec`] is available so `C`/`Rust`/`Fast`/`Tail` on Windows
/// resolve to `Win64`.
pub fn call_clobbers(cc: CallingConv, features: X86_64Features) -> PRegSet {
    let mut set = PRegSet::empty();
    match cc {
        CallingConv::Win64 | CallingConv::Vectorcall | CallingConv::EfiApi => {
            for g in [
                Gpr::Rax,
                Gpr::Rcx,
                Gpr::Rdx,
                Gpr::R8,
                Gpr::R9,
                Gpr::R10,
                Gpr::R11,
            ] {
                set.insert(preg_gpr(g));
            }
            insert_win64_vec_clobbers(&mut set, features);
        }
        CallingConv::SysV64
        | CallingConv::C
        | CallingConv::Rust
        | CallingConv::Fast
        | CallingConv::Tail
        | CallingConv::Naked
        | CallingConv::Aapcs64
        | CallingConv::AppleAapcs64
        | CallingConv::Wasm => {
            for g in [
                Gpr::Rax,
                Gpr::Rcx,
                Gpr::Rdx,
                Gpr::Rsi,
                Gpr::Rdi,
                Gpr::R8,
                Gpr::R9,
                Gpr::R10,
                Gpr::R11,
            ] {
                set.insert(preg_gpr(g));
            }
            insert_all_vec_clobbers(&mut set, features);
        }
        CallingConv::Cold => {
            // Cold convention preserves all GPRs except rax (return) and r10/r11 (scratch),
            // and preserves xmm0..xmm15 (clobbering upper YMM/ZMM/EVEX state if enabled).
            for g in [Gpr::Rax, Gpr::R10, Gpr::R11] {
                set.insert(preg_gpr(g));
            }
            let has_avx = features.supports_avx();
            let has_avx512 = features.supports_avx512();
            if has_avx512 && features.avx512vl {
                for n in 16..32u8 {
                    set.insert(preg_xmm(n));
                }
            }
            if has_avx {
                for n in 0..16u8 {
                    set.insert(preg_ymm(n));
                }
                if has_avx512 && features.avx512vl {
                    for n in 16..32u8 {
                        set.insert(preg_ymm(n));
                    }
                }
            }
            if has_avx512 {
                for n in 0..32u8 {
                    set.insert(preg_zmm(n));
                }
                for k in KReg::ALL {
                    set.insert(preg_k(k));
                }
            }
        }
        CallingConv::PreserveNone => {
            for g in Gpr::ALL {
                if !matches!(g, Gpr::Rsp | Gpr::Rbp) {
                    set.insert(preg_gpr(g));
                }
            }
            insert_all_vec_clobbers(&mut set, features);
        }
        CallingConv::PreserveMost => {
            // Preserves all GPRs except rax/r11; all vector and opmask registers are caller-saved.
            set.insert(preg_gpr(Gpr::Rax));
            set.insert(preg_gpr(Gpr::R11));
            insert_all_vec_clobbers(&mut set, features);
        }
        CallingConv::PreserveAll => {
            // Preserves all GPRs except rax/r11 and preserves xmm0..xmm15.
            set.insert(preg_gpr(Gpr::Rax));
            set.insert(preg_gpr(Gpr::R11));
            let has_avx = features.supports_avx();
            let has_avx512 = features.supports_avx512();
            if has_avx512 && features.avx512vl {
                for n in 16..32u8 {
                    set.insert(preg_xmm(n));
                }
            }
            if has_avx {
                for n in 0..16u8 {
                    set.insert(preg_ymm(n));
                }
                if has_avx512 && features.avx512vl {
                    for n in 16..32u8 {
                        set.insert(preg_ymm(n));
                    }
                }
            }
            if has_avx512 {
                for n in 0..32u8 {
                    set.insert(preg_zmm(n));
                }
                for k in KReg::ALL {
                    set.insert(preg_k(k));
                }
            }
        }
    }
    set
}

/// Resolves platform-dependent calling conventions (`C`, `Rust`, `Fast`, `Tail`)
/// against `target` before computing the call-clobber register set.
pub fn call_clobbers_for_target(
    target: &TargetSpec,
    cc: CallingConv,
    features: X86_64Features,
) -> PRegSet {
    let resolved = match cc {
        CallingConv::C | CallingConv::Rust | CallingConv::Fast | CallingConv::Tail => {
            target.default_c_call_conv()
        }
        other => other,
    };
    call_clobbers(resolved, features)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preg_mapping_roundtrips() {
        for g in Gpr::ALL {
            let p = preg_gpr(g);
            assert!(p.0 < 16);
            assert_eq!(gpr_of(p), Some(g));
            assert_eq!(vec_reg_of(p), None);
            assert_eq!(kreg_of(p), None);
            assert_eq!(preg_class(p), Some(RegClass::Gpr64));
        }

        for n in 0..32u8 {
            let x = preg_xmm(n);
            let y = preg_ymm(n);
            let z = preg_zmm(n);
            assert_eq!(x.0, 16 + n);
            assert_eq!(y.0, 48 + n);
            assert_eq!(z.0, 80 + n);
            assert_eq!(vec_reg_of(x), Some((VecReg::new(n), VecWidth::V128)));
            assert_eq!(vec_reg_of(y), Some((VecReg::new(n), VecWidth::V256)));
            assert_eq!(vec_reg_of(z), Some((VecReg::new(n), VecWidth::V512)));
            assert_eq!(gpr_of(x), None);
            assert_eq!(kreg_of(z), None);
        }

        for k in KReg::ALL {
            let p = preg_k(k);
            assert_eq!(p.0, 112 + k.enc());
            assert_eq!(kreg_of(p), Some(k));
            assert_eq!(preg_class(p), Some(RegClass::Predicate));
        }
        assert!(usize::from(TOTAL_PREGS) <= PReg::NUM);
    }

    #[test]
    fn env_validate_across_feature_matrix() {
        let configs = [
            X86_64Features::baseline(),
            X86_64Features::x86_64_v2(),
            X86_64Features::x86_64_v3(),
            X86_64Features::x86_64_v4(),
            X86_64Features {
                avx512f: true,
                avx512vl: false,
                ..X86_64Features::x86_64_v3()
            },
        ];

        for features in configs {
            for reserve_fp in [false, true] {
                let w = win64_env(features, reserve_fp);
                assert!(w.validate().is_ok(), "win64_env invalid for {features:?}");
                assert!(w.reserved.contains(preg_gpr(Gpr::Rsp)));
                assert_eq!(w.reserved.contains(preg_gpr(Gpr::Rbp)), reserve_fp);
                assert!(w.reserved.contains(preg_k(KReg::K0)));

                let s = sysv64_env(features, reserve_fp);
                assert!(s.validate().is_ok(), "sysv64_env invalid for {features:?}");
                assert!(s.reserved.contains(preg_gpr(Gpr::Rsp)));
                assert_eq!(s.reserved.contains(preg_gpr(Gpr::Rbp)), reserve_fp);
                assert!(s.reserved.contains(preg_k(KReg::K0)));

                // Feature gating checks.
                assert_eq!(
                    !w.allocatable(RegClass::Vec256).is_empty(),
                    features.supports_avx()
                );
                assert_eq!(
                    !w.allocatable(RegClass::Vec512).is_empty(),
                    features.supports_avx512()
                );
                assert_eq!(
                    !w.allocatable(RegClass::Predicate).is_empty(),
                    features.supports_avx512()
                );
                // Vec128 / Vec256 stay in low-16 so SSE/VEX emitters never get >= 16;
                // Vec512 exposes the full 31-register EVEX bank (zmm0..14, zmm16..31).
                assert!(!w.allocatable(RegClass::Vec128).contains(preg_xmm(16)));
                assert!(!s.allocatable(RegClass::Vec256).contains(preg_ymm(20)));
                assert_eq!(
                    w.allocatable(RegClass::Vec512).contains(preg_zmm(16)),
                    features.supports_avx512()
                );
                assert_eq!(
                    s.allocatable(RegClass::Vec512).contains(preg_zmm(20)),
                    features.supports_avx512()
                );
                assert!(!w.allocatable(RegClass::Predicate).contains(preg_k(KReg::K0)));
                assert!(!s.allocatable(RegClass::Predicate).contains(preg_k(KReg::K0)));
            }
        }
    }

    #[test]
    fn alias_mask_symmetry_for_vector_banks() {
        let env = sysv64_env(X86_64Features::x86_64_v4(), true);
        let x3 = preg_xmm(3);
        let y3 = preg_ymm(3);
        let z3 = preg_zmm(3);
        let expected = PRegSet::from_slice(&[x3, y3, z3]);

        assert_eq!(env.alias_mask(x3), expected);
        assert_eq!(env.alias_mask(y3), expected);
        assert_eq!(env.alias_mask(z3), expected);
        assert!(!env.alias_mask(x3).contains(preg_xmm(4)));
        assert_eq!(
            env.alias_mask(preg_gpr(Gpr::Rax)),
            PRegSet::from_slice(&[preg_gpr(Gpr::Rax)])
        );
    }

    #[test]
    fn callee_saved_and_call_clobber_contracts() {
        let base = X86_64Features::baseline();
        let w_env = win64_env(base, false);
        let w_cs = w_env.callee_saved();
        for g in WIN64_CALLEE_SAVED_GPRS {
            assert!(w_cs.contains(preg_gpr(g)), "missing win64 csr {g}");
        }
        for n in 6..=14u8 {
            assert!(w_cs.contains(preg_xmm(n)), "missing win64 csr xmm{n}");
        }
        assert!(!w_cs.contains(preg_xmm(5)));

        let w_clob = call_clobbers(CallingConv::Win64, base);
        assert!(w_clob.contains(preg_gpr(Gpr::Rcx)));
        assert!(!w_clob.contains(preg_gpr(Gpr::Rdi)));
        assert!(!w_clob.contains(preg_gpr(Gpr::Rsi)));
        assert!(w_clob.contains(preg_xmm(5)));
        assert!(!w_clob.contains(preg_xmm(6)));

        let s_env = sysv64_env(base, false);
        let s_cs = s_env.callee_saved();
        for g in SYSV64_CALLEE_SAVED_GPRS {
            assert!(s_cs.contains(preg_gpr(g)), "missing sysv64 csr {g}");
        }
        assert!(!s_cs.contains(preg_gpr(Gpr::Rdi)));
        assert!(!s_cs.contains(preg_xmm(6)));

        let s_clob = call_clobbers(CallingConv::SysV64, base);
        assert!(s_clob.contains(preg_gpr(Gpr::Rdi)));
        assert!(s_clob.contains(preg_gpr(Gpr::Rsi)));
        assert!(s_clob.contains(preg_xmm(6)));
        assert!(!s_clob.contains(preg_gpr(Gpr::Rbx)));

        let pm = call_clobbers(CallingConv::PreserveMost, base);
        assert!(!pm.contains(preg_gpr(Gpr::Rdi)));
        assert!(pm.contains(preg_xmm(0)));

        let pa = call_clobbers(CallingConv::PreserveAll, base);
        assert!(!pa.contains(preg_gpr(Gpr::Rdi)));
        assert!(!pa.contains(preg_xmm(0)));
    }

    #[test]
    fn env_for_func_validates_and_matches_call_clobbers_complement() {
        let base = X86_64Features::baseline();
        let configs = [
            base,
            X86_64Features::x86_64_v2(),
            X86_64Features::x86_64_v3(),
            X86_64Features::x86_64_v4(),
        ];
        let targets = [
            (
                AbiKind::SysV64,
                TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap(),
            ),
            (
                AbiKind::Win64,
                TargetSpec::parse("x86_64-pc-windows-msvc").unwrap(),
            ),
        ];
        let ccs = [
            CallingConv::C,
            CallingConv::Rust,
            CallingConv::Win64,
            CallingConv::Vectorcall,
            CallingConv::EfiApi,
            CallingConv::SysV64,
            CallingConv::Cold,
            CallingConv::PreserveMost,
            CallingConv::PreserveAll,
            CallingConv::PreserveNone,
        ];

        for (default_abi, target) in targets {
            for cc in ccs {
                let abi = AbiKind::from_target_and_cc(&target, cc).unwrap();
                let clob = call_clobbers_for_target(&target, cc, base);
                let cs = callee_saved_reg_set(abi, cc);

                // Every non-RSP GPR is either call-clobbered or callee-saved, never both/neither.
                for g in Gpr::ALL {
                    if g == Gpr::Rsp {
                        assert!(!cs.contains(preg_gpr(g)));
                        continue;
                    }
                    let p = preg_gpr(g);
                    if cc == CallingConv::PreserveMost && g == Gpr::Rax {
                        assert!(cs.contains(p) && clob.contains(p));
                        continue;
                    }
                    assert_eq!(
                        cs.contains(p),
                        !clob.contains(p),
                        "GPR {g} mismatch between callee_saved and call_clobbers for ({abi:?}, {cc:?})"
                    );
                }
                // Every low-16 XMM register is either call-clobbered or callee-saved.
                for n in 0..16u8 {
                    let p = preg_xmm(n);
                    if cc == CallingConv::PreserveMost {
                        assert!(clob.contains(p));
                        assert_eq!(cs.contains(p), abi == AbiKind::Win64 && n >= 6);
                        continue;
                    }
                    assert_eq!(
                        cs.contains(p),
                        !clob.contains(p),
                        "xmm{n} mismatch between callee_saved and call_clobbers for ({abi:?}, {cc:?})"
                    );
                }

                // `env_for_func` must validate across every feature tier and `reserve_fp`,
                // and expose the exact callee-saved set to regalloc.
                for features in configs {
                    for reserve_fp in [false, true] {
                        let env = env_for_func(abi, cc, features, reserve_fp);
                        assert!(
                            env.validate().is_ok(),
                            "env_for_func invalid for ({abi:?}, {cc:?}, {features:?}, fp={reserve_fp})"
                        );
                        let env_cs = env.callee_saved();
                        for g in Gpr::ALL {
                            if g == Gpr::Rsp || g == SCRATCH_GPR_ALLOC || (reserve_fp && g == Gpr::Rbp) {
                                continue;
                            }
                            let p = preg_gpr(g);
                            assert_eq!(
                                env_cs.contains(p),
                                cs.contains(p),
                                "env GPR {g} callee-saved mismatch for ({abi:?}, {cc:?}, fp={reserve_fp})"
                            );
                        }
                        for n in 0..15u8 {
                            let p = preg_xmm(n);
                            assert_eq!(
                                env_cs.contains(p),
                                cs.contains(p),
                                "env xmm{n} callee-saved mismatch for ({abi:?}, {cc:?})"
                            );
                        }
                    }
                }
            }
            // Standard C on each platform must stay bit-identical to `win64_env` / `sysv64_env`.
            assert_eq!(
                env_for_func(default_abi, CallingConv::C, base, false),
                match default_abi {
                    AbiKind::Win64 => win64_env(base, false),
                    AbiKind::SysV64 => sysv64_env(base, false),
                }
            );
        }
    }
}
