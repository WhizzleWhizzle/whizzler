//! Multi-OS x86-64 ABI lowering: Microsoft x64 (`Win64`) and System V AMD64
//! (`SysV64`) (`07-wz-x86_64.md` §4).
//!
//! - **Win64** (`x86_64-pc-windows-msvc` / `CallingConv::Win64`):
//!   - Positional register slots `0..=3`: integer/ptr/indirect in `rcx, rdx, r8, r9`,
//!     FP/SIMD in `xmm0..xmm3` (each parameter consumes ONE positional slot).
//!   - Variadic FP mirroring: anonymous floating-point arguments in slots `0..=3`
//!     record `mirror_gpr: Some(rcx/rdx/r8/r9)` so call lowering populates BOTH
//!     `xmm{i}` and the matching integer register.
//!   - Mandatory 32-byte shadow home space `[rsp..rsp+32)` at every call site;
//!     outgoing stack arguments start at `[rsp + 32]`.
//!   - `sret` pointer occupies its positional slot (normally `rcx`) and is returned in `rax`.
//!   - `__chkstk` stack-probing threshold: `4096` bytes (`>= 1` Windows guard page).
//! - **SysV64** (`x86_64-unknown-linux-*`, `x86_64-apple-darwin`, `CallingConv::SysV64`):
//!   - Independent integer (`rdi, rsi, rdx, rcx, r8, r9`) and FP/vector (`xmm0..xmm7`) pools.
//!   - Variadic calls set `al` = count of `xmm` argument registers (`0..=8`).
//!   - Returns in `(rax, rdx)` / `(xmm0, xmm1)` (or mixed `(rax, xmm0)`).
//!   - 128-byte red zone eligible for leaf functions with no dynamic allocas or inline asm.

use core::fmt;

use wz_ir::{AbiExt, ParamAttrs, ParamKind, Signature, TypeId, VecWidth as IrVecWidth};
use wz_regalloc::{PReg, PRegSet};
use wz_target::{Arch, CallingConv, TargetSpec, X86_64Features};

use crate::enc::regs::{Gpr, VecWidth};
use crate::regs::{
    PRESERVE_NONE_ARG_GPRS, SYSV64_ARG_GPRS, SYSV64_ARG_XMM_IDXS, VECTORCALL_ARG_XMM_IDXS, WIN64_ARG_GPRS,
    WIN64_ARG_XMM_IDXS, call_clobbers_for_target, preg_gpr, preg_vec, preg_xmm, vec_reg_of,
};

/// Required stack alignment in bytes at every call boundary (`rsp % 16 == 0` before `call`).
pub const STACK_ALIGN: u32 = 16;
/// Mandatory Win64 shadow home space above the outgoing call return address (`32` bytes).
pub const WIN64_SHADOW_SPACE: u32 = 32;
/// Win64 static frame allocation threshold triggering `__chkstk` page probing (`4096` bytes).
pub const WIN64_CHKSTK_THRESHOLD: u32 = 4096;
/// System V AMD64 red zone size below `rsp` for eligible leaf functions (`128` bytes).
pub const SYSV64_RED_ZONE_SIZE: u32 = 128;

/// Error returned when ABI planning encounters an unsupported calling convention or type.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AbiError {
    pub message: String,
}

impl AbiError {
    #[inline]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for AbiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for AbiError {}

/// Concrete x86-64 ABI family.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum AbiKind {
    /// Microsoft x64 ABI (Windows PE/COFF).
    Win64,
    /// System V AMD64 ABI (Linux ELF64 & Intel macOS Mach-O).
    SysV64,
}

impl AbiKind {
    /// Resolves the concrete x86-64 ABI from `(target, cc)`.
    ///
    /// Fails closed on ARM64-only calling conventions (`Aapcs64`, `AppleAapcs64`)
    /// or non-x86-64 targets when resolving platform-default conventions.
    pub fn from_target_and_cc(target: &TargetSpec, cc: CallingConv) -> Result<Self, AbiError> {
        match cc {
            // LLVM uses the System V layout past the convention's own registers, also on Windows.
            CallingConv::PreserveNone if target.arch == Arch::X86_64 => Ok(Self::SysV64),
            CallingConv::Win64 | CallingConv::Vectorcall | CallingConv::EfiApi => Ok(Self::Win64),
            CallingConv::SysV64 => Ok(Self::SysV64),
            CallingConv::C
            | CallingConv::Rust
            | CallingConv::Fast
            | CallingConv::Tail
            | CallingConv::PreserveNone
            | CallingConv::Cold
            | CallingConv::PreserveMost
            | CallingConv::PreserveAll
            | CallingConv::Naked => {
                if target.arch != Arch::X86_64 {
                    return Err(AbiError::new(format!(
                        "wz-x86_64: cannot resolve {cc} for non-x86-64 target {target}"
                    )));
                }
                match target.default_c_call_conv() {
                    CallingConv::Win64 => Ok(Self::Win64),
                    CallingConv::SysV64 => Ok(Self::SysV64),
                    other => Err(AbiError::new(format!(
                        "wz-x86_64: unexpected default calling convention {other} for {target}"
                    ))),
                }
            }
            CallingConv::Aapcs64 | CallingConv::AppleAapcs64 | CallingConv::Wasm => {
                Err(AbiError::new(format!(
                    "wz-x86_64: unsupported non-x86-64 calling convention {cc}"
                )))
            }
        }
    }

    /// Returns the mandatory outgoing call shadow-space size in bytes (`32` on Win64, `0` on SysV64).
    #[inline]
    pub const fn shadow_space_bytes(self) -> u32 {
        match self {
            Self::Win64 => WIN64_SHADOW_SPACE,
            Self::SysV64 => 0,
        }
    }
}

/// Physical location assigned to one part of a parameter or call argument.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum ArgLoc {
    /// Value passed directly in physical register `PReg`.
    Reg(PReg),
    /// Value passed on the stack at byte offset `off` relative to caller `rsp` at the call site.
    ///
    /// On Win64, stack arguments begin at offset `32` (above the 32-byte shadow home space).
    /// On SysV64, stack arguments begin at offset `0`.
    Stack(i32),
    /// Value (or `sret` destination) passed indirectly via pointer in physical register `PReg`.
    Indirect(PReg),
    /// Indirect pointer stored on the stack at caller `[rsp + off]` (Win64 positional slot `>= 4`).
    IndirectStack(i32),
}

/// Complete ABI assignment for one IR parameter / call argument.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ArgSlot {
    /// Machine locations for each part of the argument (`1` for scalars/vectors/indirect, `2` for split `i128`/pairs).
    pub locs: Vec<ArgLoc>,
    /// On Win64 variadic calls, floating-point arguments in positional slots `0..=3`
    /// MUST also be copied into the corresponding integer register (`rcx`/`rdx`/`r8`/`r9`).
    pub mirror_gpr: Option<Gpr>,
    /// Narrow-integer extension contract (`None` / `Zext` / `Sext`).
    pub ext: AbiExt,
    /// Parameter passing kind (`Plain` / `SRet` / `ByVal`).
    pub kind: ParamKind,
    /// Argument size in bytes.
    pub size: u32,
    /// Argument alignment in bytes.
    pub align: u32,
}

/// Return value location layout.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RetLoc {
    /// No return value (`void`).
    Void,
    /// Returned directly in one or two registers (e.g. `[rax]`, `[rax, rdx]`, `[xmm0]`, `[xmm0, xmm1]`).
    Regs(Vec<PReg>),
    /// Returned indirectly through the hidden `sret` pointer parameter (which is also returned in `rax`).
    Indirect {
        /// Parameter index carrying `ParamKind::SRet`.
        sret_param_index: usize,
        /// Physical register delivering the `sret` pointer on entry (`rcx` on Win64, `rdi` on SysV64).
        sret_in_reg: PReg,
        /// Physical register returning the `sret` pointer on exit (`rax`).
        sret_out_reg: PReg,
    },
}

/// Complete ABI layout for a call site.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CallAbiLayout {
    pub abi: AbiKind,
    pub calling_conv: CallingConv,
    pub args: Vec<ArgSlot>,
    pub ret: RetLoc,
    /// Total outgoing stack argument area in bytes (16-byte aligned; `>= 32` on Win64).
    pub outgoing_arg_bytes: u32,
    /// Bytes of that area the callee releases as it returns (`CallingConv::Tail`).
    pub callee_pop_bytes: u32,
    /// Shadow home space included at `[rsp..rsp+shadow_space_bytes)`.
    pub shadow_space_bytes: u32,
    /// For SysV64 variadic calls, the number of `xmm` argument registers (`0..=8`) to load into `al`.
    pub al_xmm_count: Option<u8>,
    /// Physical registers clobbered across the call.
    pub clobbers: PRegSet,
}

/// Complete ABI layout for a function definition.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FuncAbiLayout {
    pub abi: AbiKind,
    pub calling_conv: CallingConv,
    pub params: Vec<ArgSlot>,
    pub ret: RetLoc,
    /// Incoming stack argument area consumed above the return address (and Win64 shadow space).
    pub incoming_stack_bytes: u32,
    /// Bytes of that area this function releases as it returns (`CallingConv::Tail`).
    pub callee_pop_bytes: u32,
    /// Shadow home space provided by the caller (`32` on Win64, `0` on SysV64).
    pub shadow_space_bytes: u32,
    /// Maximum red zone available (`128` on SysV64, `0` on Win64; gated per function by [`sysv64_red_zone_eligible`]).
    pub max_red_zone_bytes: u32,
    /// Stack probing threshold (`Some(4096)` on Win64, `None` on SysV64).
    pub chkstk_threshold: Option<u32>,
    /// `true` if this function has a C-variadic signature (`...`).
    pub is_variadic: bool,
    /// Number of fixed GP registers (SysV64 `0..=6`) or positional slots (Win64 `0..=4`) used.
    pub fixed_gp_count: u8,
    /// Number of fixed XMM registers used on SysV64 (`0..=8`; `0` on Win64).
    pub fixed_xmm_count: u8,
    /// Exact unrounded incoming stack byte offset where the first overflow variadic argument begins.
    pub fixed_stack_offset: u32,
}

/// Machine-level ABI part classification of an IR scalar or vector type.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum AbiPart {
    Gpr,
    Fp(u32),
    Vec(VecWidth),
}

fn ir_vec_width(w: IrVecWidth) -> VecWidth {
    match w {
        IrVecWidth::V128 => VecWidth::V128,
        IrVecWidth::V256 => VecWidth::V256,
        IrVecWidth::V512 => VecWidth::V512,
    }
}

fn classify_type(ty: TypeId) -> Result<(Vec<AbiPart>, u32, u32), AbiError> {
    match ty {
        TypeId::VOID => Ok((Vec::new(), 0, 1)),
        TypeId::I1 | TypeId::I8 => Ok((vec![AbiPart::Gpr], 1, 1)),
        TypeId::I16 => Ok((vec![AbiPart::Gpr], 2, 2)),
        TypeId::I32 => Ok((vec![AbiPart::Gpr], 4, 4)),
        TypeId::I64 | TypeId::PTR => Ok((vec![AbiPart::Gpr], 8, 8)),
        TypeId::I128 => Ok((vec![AbiPart::Gpr, AbiPart::Gpr], 16, 16)),
        TypeId::F16 => Ok((vec![AbiPart::Fp(2)], 2, 2)),
        TypeId::F32 => Ok((vec![AbiPart::Fp(4)], 4, 4)),
        TypeId::F64 => Ok((vec![AbiPart::Fp(8)], 8, 8)),
        TypeId::F128 => Ok((vec![AbiPart::Vec(VecWidth::V128)], 16, 16)),
        other => {
            if let Some((w, _, _)) = other.vec_info() {
                let vw = ir_vec_width(w);
                let bytes = vw.bytes();
                Ok((vec![AbiPart::Vec(vw)], bytes, bytes))
            } else if let Some((a, b)) = other.pair_elements() {
                let (mut pa, sa, aa) = classify_type(a)?;
                let (pb, sb, ab) = classify_type(b)?;
                pa.extend(pb);
                let align = aa.max(ab);
                let size = sa.next_multiple_of(ab) + sb;
                Ok((pa, size, align))
            } else if let Some((elem, count)) = other.multi_elements() {
                let (pe, se, ae) = classify_type(elem)?;
                let mut parts = Vec::with_capacity(pe.len() * usize::from(count));
                for _ in 0..count {
                    parts.extend_from_slice(&pe);
                }
                let stride = se.next_multiple_of(ae);
                Ok((parts, stride * u32::from(count), ae))
            } else {
                Err(AbiError::new(format!("wz-x86_64: unsupported ABI type {other}")))
            }
        }
    }
}

fn align_up_i32(off: i32, align: u32) -> i32 {
    let a = align.max(1) as i32;
    let rem = off % a;
    if rem == 0 { off } else { off + (a - rem) }
}

type Win64ArgsPlan = (Vec<ArgSlot>, u32, u8, u32, Option<(usize, PReg)>);
type SysV64ArgsPlan = (Vec<ArgSlot>, u32, u8, u8, u32, Option<(usize, PReg)>);

/// Returns `true` when `sig` returns scalar `f128` directly on Win64 without an explicit `SRet`
/// parameter (Win64 passes an implicit `sret` pointer in `rcx`, returned in `rax`).
#[inline]
pub fn win64_implicit_f128_sret(sig: &Signature) -> bool {
    sig.returns.as_slice() == [TypeId::F128]
        && !sig.param_attrs.iter().any(|a| a.kind == ParamKind::SRet)
}

/// Plans Win64 positional arguments (`rcx/rdx/r8/r9`, `xmm0..xmm3`, stack starting at `[rsp + 32]`).
fn plan_win64_args(
    sig: &Signature,
    arg_tys: &[TypeId],
    fixed: usize,
) -> Result<Win64ArgsPlan, AbiError> {
    let mut slot: usize = 0;
    let mut stack_off: i32 = WIN64_SHADOW_SPACE as i32;
    let mut args = Vec::with_capacity(arg_tys.len());
    let mut sret_info: Option<(usize, PReg)> = None;

    if win64_implicit_f128_sret(sig) {
        let r = preg_gpr(WIN64_ARG_GPRS[0]);
        slot = 1;
        sret_info = Some((usize::MAX, r));
    }

    for (i, &ty) in arg_tys.iter().enumerate() {
        let attr = if i < sig.params.len() {
            sig.param_attr(i)
        } else {
            Default::default()
        };
        let is_variadic_arg = sig.variadic && i >= fixed;

        // Hidden indirect return pointer (`sret`).
        if attr.kind == ParamKind::SRet {
            let loc = if slot < 4 {
                let r = preg_gpr(WIN64_ARG_GPRS[slot]);
                slot += 1;
                sret_info = Some((i, r));
                ArgLoc::Indirect(r)
            } else {
                let off = align_up_i32(stack_off, 8);
                stack_off = off + 8;
                ArgLoc::IndirectStack(off)
            };
            args.push(ArgSlot {
                locs: vec![loc],
                mirror_gpr: None,
                ext: attr.ext,
                kind: attr.kind,
                size: 8,
                align: 8,
            });
            continue;
        }

        // By-value aggregate (`byval(size, align)`): Win64 passes sizes 1/2/4/8 in a GPR slot
        // and all other sizes indirectly via pointer to a caller-owned copy.
        if let ParamKind::ByVal { size, align } = attr.kind {
            let by_reg_val = matches!(size, 1 | 2 | 4 | 8);
            let loc = if slot < 4 {
                let r = preg_gpr(WIN64_ARG_GPRS[slot]);
                slot += 1;
                if by_reg_val {
                    ArgLoc::Reg(r)
                } else {
                    ArgLoc::Indirect(r)
                }
            } else {
                let off = align_up_i32(stack_off, 8);
                stack_off = off + 8;
                if by_reg_val {
                    ArgLoc::Stack(off)
                } else {
                    ArgLoc::IndirectStack(off)
                }
            };
            args.push(ArgSlot {
                locs: vec![loc],
                mirror_gpr: None,
                ext: attr.ext,
                kind: attr.kind,
                size,
                align,
            });
            continue;
        }

        // Win64 passes `f128` (`__float128`) indirectly via pointer in positional slot (`rcx..r9` / stack).
        if ty == TypeId::F128 {
            let loc = if slot < 4 {
                let r = preg_gpr(WIN64_ARG_GPRS[slot]);
                slot += 1;
                ArgLoc::Indirect(r)
            } else {
                let off = align_up_i32(stack_off, 8);
                stack_off = off + 8;
                ArgLoc::IndirectStack(off)
            };
            args.push(ArgSlot {
                locs: vec![loc],
                mirror_gpr: None,
                ext: attr.ext,
                kind: attr.kind,
                size: 16,
                align: 16,
            });
            continue;
        }

        let (parts, size, align) = classify_type(ty)?;
        match parts.as_slice() {
            [] => {
                args.push(ArgSlot {
                    locs: Vec::new(),
                    mirror_gpr: None,
                    ext: attr.ext,
                    kind: attr.kind,
                    size: 0,
                    align: 1,
                });
            }
            [AbiPart::Gpr] => {
                let loc = if slot < 4 {
                    let r = preg_gpr(WIN64_ARG_GPRS[slot]);
                    slot += 1;
                    ArgLoc::Reg(r)
                } else {
                    let off = align_up_i32(stack_off, 8);
                    stack_off = off + 8;
                    ArgLoc::Stack(off)
                };
                args.push(ArgSlot {
                    locs: vec![loc],
                    mirror_gpr: None,
                    ext: attr.ext,
                    kind: attr.kind,
                    size,
                    align,
                });
            }
            [AbiPart::Fp(_)] => {
                let (loc, mirror_gpr) = if slot < 4 {
                    let r = preg_xmm(WIN64_ARG_XMM_IDXS[slot]);
                    let mirror = if is_variadic_arg {
                        Some(WIN64_ARG_GPRS[slot])
                    } else {
                        None
                    };
                    slot += 1;
                    (ArgLoc::Reg(r), mirror)
                } else {
                    let off = align_up_i32(stack_off, 8);
                    stack_off = off + 8;
                    (ArgLoc::Stack(off), None)
                };
                args.push(ArgSlot {
                    locs: vec![loc],
                    mirror_gpr,
                    ext: attr.ext,
                    kind: attr.kind,
                    size,
                    align,
                });
            }
            [AbiPart::Vec(vw)] => {
                let (loc, mirror_gpr) = if slot < 4 {
                    let r = preg_vec(WIN64_ARG_XMM_IDXS[slot], *vw);
                    let mirror = if is_variadic_arg && *vw == VecWidth::V128 {
                        Some(WIN64_ARG_GPRS[slot])
                    } else {
                        None
                    };
                    slot += 1;
                    (ArgLoc::Reg(r), mirror)
                } else {
                    let slot_align = vw.bytes().max(8);
                    let off = align_up_i32(stack_off, slot_align);
                    stack_off = off + vw.bytes() as i32;
                    (ArgLoc::Stack(off), None)
                };
                args.push(ArgSlot {
                    locs: vec![loc],
                    mirror_gpr,
                    ext: attr.ext,
                    kind: attr.kind,
                    size,
                    align,
                });
            }
            // LLVM passes the halves of an `i128` under `Tail` as two separate integers.
            [AbiPart::Gpr, AbiPart::Gpr] if sig.calling_conv != CallingConv::Tail => {
                // i128 or 2-GPR pair: pass in 2 consecutive positional GPR slots when available,
                // otherwise place both 64-bit halves contiguously on the stack (never split reg/stack).
                let locs = if slot + 2 <= 4 {
                    let r0 = preg_gpr(WIN64_ARG_GPRS[slot]);
                    let r1 = preg_gpr(WIN64_ARG_GPRS[slot + 1]);
                    slot += 2;
                    vec![ArgLoc::Reg(r0), ArgLoc::Reg(r1)]
                } else {
                    slot = 4;
                    let off = align_up_i32(stack_off, 16);
                    stack_off = off + 16;
                    vec![ArgLoc::Stack(off), ArgLoc::Stack(off + 8)]
                };
                args.push(ArgSlot {
                    locs,
                    mirror_gpr: None,
                    ext: attr.ext,
                    kind: attr.kind,
                    size,
                    align,
                });
            }
            multi => {
                let mut locs = Vec::with_capacity(multi.len());
                for part in multi {
                    let loc = match *part {
                        AbiPart::Gpr => {
                            if slot < 4 {
                                let r = preg_gpr(WIN64_ARG_GPRS[slot]);
                                slot += 1;
                                ArgLoc::Reg(r)
                            } else {
                                let off = align_up_i32(stack_off, 8);
                                stack_off = off + 8;
                                ArgLoc::Stack(off)
                            }
                        }
                        AbiPart::Fp(_) => {
                            if slot < 4 {
                                let r = preg_xmm(WIN64_ARG_XMM_IDXS[slot]);
                                slot += 1;
                                ArgLoc::Reg(r)
                            } else {
                                let off = align_up_i32(stack_off, 8);
                                stack_off = off + 8;
                                ArgLoc::Stack(off)
                            }
                        }
                        AbiPart::Vec(vw) => {
                            if slot < 4 {
                                let r = preg_vec(WIN64_ARG_XMM_IDXS[slot], vw);
                                slot += 1;
                                ArgLoc::Reg(r)
                            } else {
                                let off = align_up_i32(stack_off, vw.bytes().max(8));
                                stack_off = off + vw.bytes() as i32;
                                ArgLoc::Stack(off)
                            }
                        }
                    };
                    locs.push(loc);
                }
                args.push(ArgSlot {
                    locs,
                    mirror_gpr: None,
                    ext: attr.ext,
                    kind: attr.kind,
                    size,
                    align,
                });
            }
        }
    }

    let raw_stack_off = stack_off as u32;
    let outgoing = raw_stack_off
        .max(WIN64_SHADOW_SPACE)
        .next_multiple_of(STACK_ALIGN);
    Ok((args, outgoing, slot.min(4) as u8, raw_stack_off, sret_info))
}

/// Plans Microsoft x64 `__vectorcall` arguments:
/// - Pass 1 (positional): integer/pointer/`sret`/`byval` at slots `0..4` use `rcx, rdx, r8, r9`;
///   scalar FP (`f16`/`f32`/`f64`) and SIMD vectors (`V128`/`V256`/`V512`, passed directly by value)
///   at slots `0..6` use `xmm0..xmm5` (`ymm`/`zmm`), reserving 8-byte shadow stack slots for
///   positions `4` and `5` above the 32-byte Win64 home space.
/// - Pass 2 (HVA): homogeneous FP/vector aggregates (`2..=4` elements) receive remaining unused
///   vector registers from `xmm0..xmm5` in ascending order, or spill to stack if insufficient remain.
fn plan_vectorcall_args(
    sig: &Signature,
    arg_tys: &[TypeId],
    fixed: usize,
) -> Result<Win64ArgsPlan, AbiError> {
    let mut slot: usize = 0;
    let mut used_xmm = [false; 6];
    let mut stack_off: i32 = WIN64_SHADOW_SPACE as i32;
    let mut slots: Vec<Option<ArgSlot>> = vec![None; arg_tys.len()];
    let mut deferred_hvas: Vec<(usize, Vec<AbiPart>, u32, u32, ParamAttrs)> = Vec::new();
    let mut sret_info: Option<(usize, PReg)> = None;

    for (i, &ty) in arg_tys.iter().enumerate() {
        let attr = if i < sig.params.len() {
            sig.param_attr(i)
        } else {
            Default::default()
        };
        let is_variadic_arg = sig.variadic && i >= fixed;

        if attr.kind == ParamKind::SRet {
            let loc = if slot < 4 {
                let r = preg_gpr(WIN64_ARG_GPRS[slot]);
                sret_info = Some((i, r));
                ArgLoc::Indirect(r)
            } else {
                let off = align_up_i32(stack_off, 8);
                stack_off = off + 8;
                ArgLoc::IndirectStack(off)
            };
            slot += 1;
            slots[i] = Some(ArgSlot {
                locs: vec![loc],
                mirror_gpr: None,
                ext: attr.ext,
                kind: attr.kind,
                size: 8,
                align: 8,
            });
            continue;
        }

        if let ParamKind::ByVal { size, align } = attr.kind {
            let by_reg_val = matches!(size, 1 | 2 | 4 | 8);
            let loc = if slot < 4 {
                let r = preg_gpr(WIN64_ARG_GPRS[slot]);
                if by_reg_val {
                    ArgLoc::Reg(r)
                } else {
                    ArgLoc::Indirect(r)
                }
            } else {
                let off = align_up_i32(stack_off, 8);
                stack_off = off + 8;
                if by_reg_val {
                    ArgLoc::Stack(off)
                } else {
                    ArgLoc::IndirectStack(off)
                }
            };
            slot += 1;
            slots[i] = Some(ArgSlot {
                locs: vec![loc],
                mirror_gpr: None,
                ext: attr.ext,
                kind: attr.kind,
                size,
                align,
            });
            continue;
        }

        let (parts, size, align) = classify_type(ty)?;
        match parts.as_slice() {
            [] => {
                slots[i] = Some(ArgSlot {
                    locs: Vec::new(),
                    mirror_gpr: None,
                    ext: attr.ext,
                    kind: attr.kind,
                    size: 0,
                    align: 1,
                });
            }
            [AbiPart::Gpr] => {
                let loc = if slot < 4 {
                    ArgLoc::Reg(preg_gpr(WIN64_ARG_GPRS[slot]))
                } else {
                    let off = align_up_i32(stack_off, 8);
                    stack_off = off + 8;
                    ArgLoc::Stack(off)
                };
                slot += 1;
                slots[i] = Some(ArgSlot {
                    locs: vec![loc],
                    mirror_gpr: None,
                    ext: attr.ext,
                    kind: attr.kind,
                    size,
                    align,
                });
            }
            [AbiPart::Fp(_)] => {
                let (loc, mirror_gpr) = if slot < VECTORCALL_ARG_XMM_IDXS.len() {
                    let xidx = VECTORCALL_ARG_XMM_IDXS[slot];
                    used_xmm[slot] = true;
                    let mirror = if is_variadic_arg && slot < 4 {
                        Some(WIN64_ARG_GPRS[slot])
                    } else {
                        None
                    };
                    if slot >= 4 {
                        stack_off = align_up_i32(stack_off, 8) + 8;
                    }
                    (ArgLoc::Reg(preg_xmm(xidx)), mirror)
                } else {
                    let off = align_up_i32(stack_off, 8);
                    stack_off = off + 8;
                    (ArgLoc::Stack(off), None)
                };
                slot += 1;
                slots[i] = Some(ArgSlot {
                    locs: vec![loc],
                    mirror_gpr,
                    ext: attr.ext,
                    kind: attr.kind,
                    size,
                    align,
                });
            }
            [AbiPart::Vec(vw)] => {
                let (loc, mirror_gpr) = if slot < VECTORCALL_ARG_XMM_IDXS.len() {
                    let xidx = VECTORCALL_ARG_XMM_IDXS[slot];
                    used_xmm[slot] = true;
                    let mirror = if is_variadic_arg && slot < 4 && *vw == VecWidth::V128 {
                        Some(WIN64_ARG_GPRS[slot])
                    } else {
                        None
                    };
                    if slot >= 4 {
                        stack_off = align_up_i32(stack_off, 8) + 8;
                    }
                    (ArgLoc::Reg(preg_vec(xidx, *vw)), mirror)
                } else {
                    let slot_align = vw.bytes().max(8);
                    let off = align_up_i32(stack_off, slot_align);
                    stack_off = off + vw.bytes() as i32;
                    (ArgLoc::Stack(off), None)
                };
                slot += 1;
                slots[i] = Some(ArgSlot {
                    locs: vec![loc],
                    mirror_gpr,
                    ext: attr.ext,
                    kind: attr.kind,
                    size,
                    align,
                });
            }
            [AbiPart::Gpr, AbiPart::Gpr] => {
                let locs = if slot + 2 <= 4 {
                    let r0 = preg_gpr(WIN64_ARG_GPRS[slot]);
                    let r1 = preg_gpr(WIN64_ARG_GPRS[slot + 1]);
                    slot += 2;
                    vec![ArgLoc::Reg(r0), ArgLoc::Reg(r1)]
                } else {
                    slot = (slot + 2).max(4);
                    let off = align_up_i32(stack_off, 16);
                    stack_off = off + 16;
                    vec![ArgLoc::Stack(off), ArgLoc::Stack(off + 8)]
                };
                slots[i] = Some(ArgSlot {
                    locs,
                    mirror_gpr: None,
                    ext: attr.ext,
                    kind: attr.kind,
                    size,
                    align,
                });
            }
            multi
                if (2..=4).contains(&multi.len())
                    && multi
                        .iter()
                        .all(|p| matches!(p, AbiPart::Fp(_) | AbiPart::Vec(_))) =>
            {
                // Homogeneous vector/FP aggregate (HVA): consumes one positional slot in Pass 1
                // and receives unused `xmm0..xmm5` registers in ascending order in Pass 2.
                if slot >= 4 {
                    stack_off = align_up_i32(stack_off, 8) + 8;
                }
                slot += 1;
                deferred_hvas.push((i, parts, size, align, attr));
            }
            multi => {
                let mut locs = Vec::with_capacity(multi.len());
                for part in multi {
                    let loc = match *part {
                        AbiPart::Gpr => {
                            if slot < 4 {
                                let r = preg_gpr(WIN64_ARG_GPRS[slot]);
                                slot += 1;
                                ArgLoc::Reg(r)
                            } else {
                                slot += 1;
                                let off = align_up_i32(stack_off, 8);
                                stack_off = off + 8;
                                ArgLoc::Stack(off)
                            }
                        }
                        AbiPart::Fp(_) => {
                            if slot < VECTORCALL_ARG_XMM_IDXS.len() {
                                let xidx = VECTORCALL_ARG_XMM_IDXS[slot];
                                used_xmm[slot] = true;
                                if slot >= 4 {
                                    stack_off = align_up_i32(stack_off, 8) + 8;
                                }
                                slot += 1;
                                ArgLoc::Reg(preg_xmm(xidx))
                            } else {
                                slot += 1;
                                let off = align_up_i32(stack_off, 8);
                                stack_off = off + 8;
                                ArgLoc::Stack(off)
                            }
                        }
                        AbiPart::Vec(vw) => {
                            if slot < VECTORCALL_ARG_XMM_IDXS.len() {
                                let xidx = VECTORCALL_ARG_XMM_IDXS[slot];
                                used_xmm[slot] = true;
                                if slot >= 4 {
                                    stack_off = align_up_i32(stack_off, 8) + 8;
                                }
                                slot += 1;
                                ArgLoc::Reg(preg_vec(xidx, vw))
                            } else {
                                slot += 1;
                                let off = align_up_i32(stack_off, vw.bytes().max(8));
                                stack_off = off + vw.bytes() as i32;
                                ArgLoc::Stack(off)
                            }
                        }
                    };
                    locs.push(loc);
                }
                slots[i] = Some(ArgSlot {
                    locs,
                    mirror_gpr: None,
                    ext: attr.ext,
                    kind: attr.kind,
                    size,
                    align,
                });
            }
        }
    }

    // Pass 2: assign remaining unused vector registers (`xmm0..xmm5`) to deferred HVAs.
    for (i, parts, size, align, attr) in deferred_hvas {
        let free: Vec<usize> = (0..VECTORCALL_ARG_XMM_IDXS.len())
            .filter(|&k| !used_xmm[k])
            .collect();
        let locs = if free.len() >= parts.len() {
            let mut out = Vec::with_capacity(parts.len());
            for (part, &k) in parts.iter().zip(free.iter()) {
                used_xmm[k] = true;
                let xidx = VECTORCALL_ARG_XMM_IDXS[k];
                match *part {
                    AbiPart::Fp(_) => out.push(ArgLoc::Reg(preg_xmm(xidx))),
                    AbiPart::Vec(vw) => out.push(ArgLoc::Reg(preg_vec(xidx, vw))),
                    AbiPart::Gpr => unreachable!("HVA contains only FP/vector parts"),
                }
            }
            out
        } else {
            let mut off = align_up_i32(stack_off, align.max(8));
            let mut out = Vec::with_capacity(parts.len());
            for part in &parts {
                let step = match *part {
                    AbiPart::Gpr | AbiPart::Fp(_) => 8,
                    AbiPart::Vec(vw) => vw.bytes() as i32,
                };
                out.push(ArgLoc::Stack(off));
                off += step;
            }
            stack_off = off;
            out
        };
        slots[i] = Some(ArgSlot {
            locs,
            mirror_gpr: None,
            ext: attr.ext,
            kind: attr.kind,
            size,
            align,
        });
    }

    let args = slots
        .into_iter()
        .map(|s| s.expect("every vectorcall arg assigned"))
        .collect();
    let outgoing = (stack_off as u32)
        .max(WIN64_SHADOW_SPACE)
        .next_multiple_of(STACK_ALIGN);
    Ok((args, outgoing, slot.min(4) as u8, stack_off as u32, sret_info))
}

/// The integer argument registers of a System V call that are still free.
struct GprPool {
    preserve_none: bool,
    taken: PRegSet,
}

impl GprPool {
    fn new(cc: CallingConv) -> Self {
        Self { preserve_none: cc == CallingConv::PreserveNone, taken: PRegSet::empty() }
    }

    fn count(&self) -> usize {
        self.taken.iter().count()
    }

    fn first_free(&self, from: &[Gpr]) -> Option<PReg> {
        from.iter().map(|&g| preg_gpr(g)).find(|&r| !self.taken.contains(r))
    }

    /// The register for an integer of type `ty`; `None` puts it on the stack. Under
    /// `PreserveNone` integers below 32 bits fall through to LLVM's System V rules.
    fn take(&mut self, ty: TypeId) -> Option<PReg> {
        let wide = self.preserve_none && !matches!(ty, TypeId::I1 | TypeId::I8 | TypeId::I16);
        let reg = self.first_free(if wide { &PRESERVE_NONE_ARG_GPRS } else { &SYSV64_ARG_GPRS });
        if let Some(r) = reg {
            self.taken.insert(r);
        }
        reg
    }

    /// Registers for the halves of an `i128`. Under `PreserveNone` they need not be neighbours,
    /// and the high half alone may be left for the stack; LLVM crashes on that signature.
    fn take_halves(&mut self) -> [Option<PReg>; 2] {
        if !self.preserve_none && self.count() + 2 > SYSV64_ARG_GPRS.len() {
            return [None, None];
        }
        [self.take(TypeId::I64), self.take(TypeId::I64)]
    }
}

/// Plans System V AMD64 arguments (independent `rdi..r9` and `xmm0..xmm7` pools, stack starting at `0`).
fn plan_sysv64_args(
    sig: &Signature,
    arg_tys: &[TypeId],
) -> Result<SysV64ArgsPlan, AbiError> {
    let mut gprs = GprPool::new(sig.calling_conv);
    let mut nxmm: usize = 0;
    let mut stack_off: i32 = 0;
    let mut args = Vec::with_capacity(arg_tys.len());
    let mut sret_info: Option<(usize, PReg)> = None;

    for (i, &ty) in arg_tys.iter().enumerate() {
        let attr = if i < sig.params.len() {
            sig.param_attr(i)
        } else {
            Default::default()
        };

        if attr.kind == ParamKind::SRet {
            let loc = if let Some(r) = gprs.take(TypeId::PTR) {
                sret_info = Some((i, r));
                ArgLoc::Indirect(r)
            } else {
                let off = align_up_i32(stack_off, 8);
                stack_off = off + 8;
                ArgLoc::IndirectStack(off)
            };
            args.push(ArgSlot {
                locs: vec![loc],
                mirror_gpr: None,
                ext: attr.ext,
                kind: attr.kind,
                size: 8,
                align: 8,
            });
            continue;
        }

        if let ParamKind::ByVal { size, align } = attr.kind {
            let off = align_up_i32(stack_off, align.max(8));
            stack_off = off + size.next_multiple_of(8) as i32;
            args.push(ArgSlot {
                locs: vec![ArgLoc::Stack(off)],
                mirror_gpr: None,
                ext: attr.ext,
                kind: attr.kind,
                size,
                align,
            });
            continue;
        }

        let (parts, size, align) = classify_type(ty)?;
        match parts.as_slice() {
            [] => {
                args.push(ArgSlot {
                    locs: Vec::new(),
                    mirror_gpr: None,
                    ext: attr.ext,
                    kind: attr.kind,
                    size: 0,
                    align: 1,
                });
            }
            [AbiPart::Gpr] => {
                let loc = if let Some(r) = gprs.take(ty) {
                    ArgLoc::Reg(r)
                } else {
                    let off = align_up_i32(stack_off, 8);
                    stack_off = off + 8;
                    ArgLoc::Stack(off)
                };
                args.push(ArgSlot {
                    locs: vec![loc],
                    mirror_gpr: None,
                    ext: attr.ext,
                    kind: attr.kind,
                    size,
                    align,
                });
            }
            [AbiPart::Fp(_)] => {
                let loc = if nxmm < SYSV64_ARG_XMM_IDXS.len() {
                    let r = preg_xmm(SYSV64_ARG_XMM_IDXS[nxmm]);
                    nxmm += 1;
                    ArgLoc::Reg(r)
                } else {
                    let off = align_up_i32(stack_off, 8);
                    stack_off = off + 8;
                    ArgLoc::Stack(off)
                };
                args.push(ArgSlot {
                    locs: vec![loc],
                    mirror_gpr: None,
                    ext: attr.ext,
                    kind: attr.kind,
                    size,
                    align,
                });
            }
            [AbiPart::Vec(vw)] => {
                let loc = if nxmm < SYSV64_ARG_XMM_IDXS.len() {
                    let r = preg_vec(SYSV64_ARG_XMM_IDXS[nxmm], *vw);
                    nxmm += 1;
                    ArgLoc::Reg(r)
                } else {
                    let off = align_up_i32(stack_off, vw.bytes().max(8));
                    stack_off = off + vw.bytes() as i32;
                    ArgLoc::Stack(off)
                };
                args.push(ArgSlot {
                    locs: vec![loc],
                    mirror_gpr: None,
                    ext: attr.ext,
                    kind: attr.kind,
                    size,
                    align,
                });
            }
            [AbiPart::Gpr, AbiPart::Gpr] => {
                // SysV64 passes i128 in two consecutive integer registers if >= 2 remain;
                // otherwise the entire 16-byte value goes on the stack 16-byte aligned.
                let locs = match gprs.take_halves() {
                    [Some(r0), Some(r1)] => vec![ArgLoc::Reg(r0), ArgLoc::Reg(r1)],
                    [Some(r0), None] => {
                        let off = align_up_i32(stack_off, 8);
                        stack_off = off + 8;
                        vec![ArgLoc::Reg(r0), ArgLoc::Stack(off)]
                    }
                    _ => {
                        let off = align_up_i32(stack_off, 16);
                        stack_off = off + 16;
                        vec![ArgLoc::Stack(off), ArgLoc::Stack(off + 8)]
                    }
                };
                args.push(ArgSlot {
                    locs,
                    mirror_gpr: None,
                    ext: attr.ext,
                    kind: attr.kind,
                    size,
                    align,
                });
            }
            _ if sig.calling_conv == CallingConv::PreserveNone => {
                return Err(AbiError::new("wz-x86_64: unsupported preserve_none aggregate argument"));
            }
            multi => {
                // Check whole-argument register availability before consuming pools (SysV64 rule).
                let need_gpr = multi.iter().filter(|p| matches!(p, AbiPart::Gpr)).count();
                let need_xmm = multi.len() - need_gpr;
                let mut locs = Vec::with_capacity(multi.len());
                if gprs.count() + need_gpr <= SYSV64_ARG_GPRS.len()
                    && nxmm + need_xmm <= SYSV64_ARG_XMM_IDXS.len()
                {
                    for part in multi {
                        match *part {
                            AbiPart::Gpr => {
                                locs.extend(gprs.take(TypeId::I64).map(ArgLoc::Reg));
                            }
                            AbiPart::Fp(_) => {
                                locs.push(ArgLoc::Reg(preg_xmm(SYSV64_ARG_XMM_IDXS[nxmm])));
                                nxmm += 1;
                            }
                            AbiPart::Vec(vw) => {
                                locs.push(ArgLoc::Reg(preg_vec(SYSV64_ARG_XMM_IDXS[nxmm], vw)));
                                nxmm += 1;
                            }
                        }
                    }
                } else {
                    let mut off = align_up_i32(stack_off, align.max(8));
                    for part in multi {
                        let step = match *part {
                            AbiPart::Gpr | AbiPart::Fp(_) => 8,
                            AbiPart::Vec(vw) => vw.bytes() as i32,
                        };
                        locs.push(ArgLoc::Stack(off));
                        off += step;
                    }
                    stack_off = off;
                }
                args.push(ArgSlot {
                    locs,
                    mirror_gpr: None,
                    ext: attr.ext,
                    kind: attr.kind,
                    size,
                    align,
                });
            }
        }
    }

    let raw_stack_off = stack_off as u32;
    let outgoing = raw_stack_off.next_multiple_of(STACK_ALIGN);
    Ok((args, outgoing, gprs.count().min(6) as u8, nxmm.min(8) as u8, raw_stack_off, sret_info))
}

/// Plans return value register(s) for `sig` under `abi`.
fn plan_ret(
    abi: AbiKind,
    sig: &Signature,
    sret_info: Option<(usize, PReg)>,
) -> Result<RetLoc, AbiError> {
    if abi == AbiKind::Win64 && win64_implicit_f128_sret(sig) {
        let (sret_param_index, sret_in_reg) =
            sret_info.unwrap_or((usize::MAX, preg_gpr(Gpr::Rcx)));
        return Ok(RetLoc::Indirect {
            sret_param_index,
            sret_in_reg,
            sret_out_reg: preg_gpr(Gpr::Rax),
        });
    }
    if sig.returns.is_empty() {
        if let Some((sret_param_index, sret_in_reg)) = sret_info {
            return Ok(RetLoc::Indirect {
                sret_param_index,
                sret_in_reg,
                sret_out_reg: preg_gpr(Gpr::Rax),
            });
        }
        return Ok(RetLoc::Void);
    }

    let mut all_parts = Vec::new();
    for &ty in &sig.returns {
        let (parts, _, _) = classify_type(ty)?;
        all_parts.extend(parts);
    }
    if all_parts.is_empty() {
        return Ok(RetLoc::Void);
    }

    let mut ngpr = 0usize;
    let mut nxmm = 0usize;
    let max_xmm_rets = if sig.calling_conv == CallingConv::Vectorcall {
        4
    } else {
        2
    };
    let gpr_rets = [preg_gpr(Gpr::Rax), preg_gpr(Gpr::Rdx)];
    let mut regs = Vec::with_capacity(all_parts.len());

    for part in all_parts {
        match part {
            AbiPart::Gpr => {
                if ngpr >= gpr_rets.len() {
                    return Err(AbiError::new(format!(
                        "wz-x86_64: {abi:?} return exceeds 2 integer return registers (use sret)"
                    )));
                }
                regs.push(gpr_rets[ngpr]);
                ngpr += 1;
            }
            AbiPart::Fp(_) => {
                if nxmm >= max_xmm_rets {
                    return Err(AbiError::new(format!(
                        "wz-x86_64: {abi:?} return exceeds {max_xmm_rets} FP return registers (use sret)"
                    )));
                }
                regs.push(preg_xmm(nxmm as u8));
                nxmm += 1;
            }
            AbiPart::Vec(vw) => {
                if nxmm >= max_xmm_rets {
                    return Err(AbiError::new(format!(
                        "wz-x86_64: {abi:?} return exceeds {max_xmm_rets} vector return registers (use sret)"
                    )));
                }
                regs.push(preg_vec(nxmm as u8, vw));
                nxmm += 1;
            }
        }
    }

    Ok(RetLoc::Regs(regs))
}

/// Refuses variadic signatures of conventions that have no layout for them.
fn check_not_variadic(sig: &Signature) -> Result<(), AbiError> {
    let cc = sig.calling_conv;
    if sig.variadic && matches!(cc, CallingConv::Tail | CallingConv::PreserveNone) {
        return Err(AbiError::new(format!("wz-x86_64: unsupported {cc} variadic arguments")));
    }
    Ok(())
}

/// Stack bytes a `CallingConv::Tail` callee pops on return, as LLVM does: its arguments, on
/// Windows with the shadow space, plus what keeps the stack 16-byte aligned with the return
/// address below them. LLVM's callers round over-aligned arguments up further and so expect more
/// than its callees pop; this is what the callees do.
fn callee_pop_bytes(sig: &Signature, arg_bytes: u32) -> Result<u32, AbiError> {
    if sig.calling_conv != CallingConv::Tail {
        return Ok(0);
    }
    let pop = (arg_bytes + 8).next_multiple_of(16) - 8;
    if pop > u32::from(u16::MAX) {
        return Err(AbiError::new("wz-x86_64: unsupported tail argument area over 64 KiB"));
    }
    Ok(pop)
}

/// Computes the complete call-site ABI layout for `sig` and concrete argument types `arg_tys`.
///
/// For variadic calls, `fixed_arg_count` marks the number of fixed parameters (defaults
/// to `sig.params.len()`).
pub fn plan_call_abi(
    target: &TargetSpec,
    sig: &Signature,
    arg_tys: &[TypeId],
    fixed_arg_count: Option<usize>,
    features: X86_64Features,
) -> Result<CallAbiLayout, AbiError> {
    let abi = AbiKind::from_target_and_cc(target, sig.calling_conv)?;
    check_not_variadic(sig)?;
    let fixed = fixed_arg_count.unwrap_or(sig.params.len());
    let clobber_cc = if sig.calling_conv == CallingConv::Naked {
        target.default_c_call_conv()
    } else {
        sig.calling_conv
    };
    let mut clobbers = call_clobbers_for_target(target, clobber_cc, features);
    let add_ret_clobbers = |set: &mut PRegSet, ret: &RetLoc| {
        if let RetLoc::Regs(regs) = ret {
            for &p in regs {
                set.insert(p);
                if let Some((vr, _)) = vec_reg_of(p) {
                    set.insert(preg_xmm(vr.enc()));
                }
            }
        }
    };

    match abi {
        AbiKind::Win64 => {
            let (args, outgoing_arg_bytes, _, raw_stack_off, sret_info) =
                if sig.calling_conv == CallingConv::Vectorcall {
                    plan_vectorcall_args(sig, arg_tys, fixed)?
                } else {
                    plan_win64_args(sig, arg_tys, fixed)?
                };
            let callee_pop_bytes = callee_pop_bytes(sig, raw_stack_off)?;
            let ret = plan_ret(abi, sig, sret_info)?;
            add_ret_clobbers(&mut clobbers, &ret);
            Ok(CallAbiLayout {
                abi,
                calling_conv: sig.calling_conv,
                args,
                ret,
                outgoing_arg_bytes: outgoing_arg_bytes.max(callee_pop_bytes.next_multiple_of(16)),
                callee_pop_bytes,
                shadow_space_bytes: WIN64_SHADOW_SPACE,
                al_xmm_count: None,
                clobbers,
            })
        }
        AbiKind::SysV64 => {
            let (args, outgoing_arg_bytes, _, nxmm, raw_stack_off, sret_info) =
                plan_sysv64_args(sig, arg_tys)?;
            let callee_pop_bytes = callee_pop_bytes(sig, raw_stack_off)?;
            let ret = plan_ret(abi, sig, sret_info)?;
            add_ret_clobbers(&mut clobbers, &ret);
            let al_xmm_count = if sig.variadic { Some(nxmm) } else { None };
            Ok(CallAbiLayout {
                abi,
                calling_conv: sig.calling_conv,
                args,
                ret,
                outgoing_arg_bytes: outgoing_arg_bytes.max(callee_pop_bytes.next_multiple_of(16)),
                callee_pop_bytes,
                shadow_space_bytes: 0,
                al_xmm_count,
                clobbers,
            })
        }
    }
}

/// Computes the function-definition ABI layout for `sig`.
pub fn plan_func_abi(target: &TargetSpec, sig: &Signature) -> Result<FuncAbiLayout, AbiError> {
    let abi = AbiKind::from_target_and_cc(target, sig.calling_conv)?;
    check_not_variadic(sig)?;
    let is_naked = sig.calling_conv == CallingConv::Naked;
    match abi {
        AbiKind::Win64 => {
            let (params, outgoing, fixed_slots, raw_stack_off, sret_info) =
                if sig.calling_conv == CallingConv::Vectorcall {
                    plan_vectorcall_args(sig, &sig.params, sig.params.len())?
                } else {
                    plan_win64_args(sig, &sig.params, sig.params.len())?
                };
            let callee_pop_bytes = callee_pop_bytes(sig, raw_stack_off)?;
            let outgoing = outgoing.max(callee_pop_bytes.next_multiple_of(16));
            let ret = plan_ret(abi, sig, sret_info)?;
            Ok(FuncAbiLayout {
                abi,
                calling_conv: sig.calling_conv,
                params,
                ret,
                incoming_stack_bytes: outgoing.saturating_sub(WIN64_SHADOW_SPACE),
                callee_pop_bytes,
                shadow_space_bytes: WIN64_SHADOW_SPACE,
                max_red_zone_bytes: 0,
                chkstk_threshold: if is_naked {
                    None
                } else {
                    Some(WIN64_CHKSTK_THRESHOLD)
                },
                is_variadic: sig.variadic,
                fixed_gp_count: fixed_slots,
                fixed_xmm_count: 0,
                fixed_stack_offset: raw_stack_off,
            })
        }
        AbiKind::SysV64 => {
            let (params, incoming_stack_bytes, ngpr, nxmm, raw_stack_off, sret_info) =
                plan_sysv64_args(sig, &sig.params)?;
            let callee_pop_bytes = callee_pop_bytes(sig, raw_stack_off)?;
            let ret = plan_ret(abi, sig, sret_info)?;
            Ok(FuncAbiLayout {
                abi,
                calling_conv: sig.calling_conv,
                params,
                ret,
                incoming_stack_bytes: incoming_stack_bytes.max(callee_pop_bytes.next_multiple_of(16)),
                callee_pop_bytes,
                shadow_space_bytes: 0,
                max_red_zone_bytes: if is_naked { 0 } else { SYSV64_RED_ZONE_SIZE },
                chkstk_threshold: None,
                is_variadic: sig.variadic,
                fixed_gp_count: ngpr,
                fixed_xmm_count: nxmm,
                fixed_stack_offset: raw_stack_off,
            })
        }
    }
}

/// Returns `true` if a function is eligible to use the System V AMD64 128-byte red zone.
///
/// Per `07-wz-x86_64.md` §4.1: requires SysV64 ABI, zero outgoing calls, no dynamic
/// stack allocations, no inline assembly stack clobbers, and red zone not disabled.
#[inline]
pub const fn sysv64_red_zone_eligible(
    abi: AbiKind,
    call_count: usize,
    has_dynamic_alloca: bool,
    has_inline_asm: bool,
    no_red_zone: bool,
) -> bool {
    matches!(abi, AbiKind::SysV64)
        && call_count == 0
        && !has_dynamic_alloca
        && !has_inline_asm
        && !no_red_zone
}

/// Returns `true` if a Win64 static frame allocation requires a `__chkstk` guard-page probe.
#[inline]
pub const fn needs_win64_chkstk(abi: AbiKind, static_frame_bytes: u32) -> bool {
    matches!(abi, AbiKind::Win64) && static_frame_bytes >= WIN64_CHKSTK_THRESHOLD
}

/// Translates a caller-side `[rsp + out_off]` stack argument offset into the callee-side
/// offset from entry `rsp` (`out_off + 8`, skipping the return address) or established `rbp`
/// (`out_off + 16`, skipping saved `rbp` + return address).
#[inline]
pub const fn callee_stack_arg_offset(out_off: i32, relative_to_rbp: bool) -> i32 {
    if relative_to_rbp {
        out_off + 16
    } else {
        out_off + 8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn win_target() -> TargetSpec {
        TargetSpec::parse("x86_64-pc-windows-msvc").unwrap()
    }

    fn linux_target() -> TargetSpec {
        TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap()
    }

    #[test]
    fn win64_positional_slot_assignment() {
        // (i64, f64, i64) -> (rcx, xmm1, r8): each param consumes ONE positional slot!
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::F64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Win64,
        );
        let layout = plan_func_abi(&win_target(), &sig).unwrap();
        assert_eq!(layout.abi, AbiKind::Win64);
        assert_eq!(layout.shadow_space_bytes, 32);
        assert_eq!(layout.chkstk_threshold, Some(4096));
        assert_eq!(layout.params[0].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::Rcx))]);
        assert_eq!(layout.params[1].locs, vec![ArgLoc::Reg(preg_xmm(1))]);
        assert_eq!(layout.params[2].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::R8))]);
        assert_eq!(layout.ret, RetLoc::Regs(vec![preg_gpr(Gpr::Rax)]));
    }

    #[test]
    fn win64_variadic_fp_mirroring() {
        let mut sig = Signature::new(vec![TypeId::PTR], vec![TypeId::I32], CallingConv::Win64);
        sig.variadic = true;
        let arg_tys = [TypeId::PTR, TypeId::F64, TypeId::I64, TypeId::F32];
        let call = plan_call_abi(
            &win_target(),
            &sig,
            &arg_tys,
            Some(1),
            X86_64Features::baseline(),
        )
        .unwrap();

        // Slot 0: fixed ptr in rcx (no mirror).
        assert_eq!(call.args[0].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::Rcx))]);
        assert_eq!(call.args[0].mirror_gpr, None);
        // Slot 1: variadic f64 in xmm1 AND mirrored in rdx!
        assert_eq!(call.args[1].locs, vec![ArgLoc::Reg(preg_xmm(1))]);
        assert_eq!(call.args[1].mirror_gpr, Some(Gpr::Rdx));
        // Slot 2: variadic i64 in r8 (no mirror).
        assert_eq!(call.args[2].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::R8))]);
        assert_eq!(call.args[2].mirror_gpr, None);
        // Slot 3: variadic f32 in xmm3 AND mirrored in r9!
        assert_eq!(call.args[3].locs, vec![ArgLoc::Reg(preg_xmm(3))]);
        assert_eq!(call.args[3].mirror_gpr, Some(Gpr::R9));
        assert_eq!(call.al_xmm_count, None);
    }

    #[test]
    fn win64_stack_args_above_32b_shadow_space() {
        let sig = Signature::new(
            vec![
                TypeId::I64,
                TypeId::I64,
                TypeId::I64,
                TypeId::I64,
                TypeId::I64,
                TypeId::F64,
            ],
            vec![],
            CallingConv::C,
        );
        let call = plan_call_abi(
            &win_target(),
            &sig,
            &sig.params,
            None,
            X86_64Features::baseline(),
        )
        .unwrap();

        assert_eq!(call.args[0].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::Rcx))]);
        assert_eq!(call.args[1].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::Rdx))]);
        assert_eq!(call.args[2].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::R8))]);
        assert_eq!(call.args[3].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::R9))]);
        // Stack args begin at [rsp + 32], strictly above the 32-byte shadow home space.
        assert_eq!(call.args[4].locs, vec![ArgLoc::Stack(32)]);
        assert_eq!(call.args[5].locs, vec![ArgLoc::Stack(40)]);
        assert_eq!(call.outgoing_arg_bytes, 48);
        assert_eq!(callee_stack_arg_offset(32, false), 40);
        assert_eq!(callee_stack_arg_offset(32, true), 48);
        assert!(needs_win64_chkstk(AbiKind::Win64, 4096));
        assert!(!needs_win64_chkstk(AbiKind::Win64, 4088));
        assert!(!needs_win64_chkstk(AbiKind::SysV64, 8192));
    }

    #[test]
    fn win64_sret_in_rcx_returned_in_rax() {
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::F64],
            vec![],
            CallingConv::Win64,
        )
        .with_param_attrs(vec![ParamAttrs::SRET, ParamAttrs::PLAIN, ParamAttrs::PLAIN]);

        let layout = plan_func_abi(&win_target(), &sig).unwrap();
        assert_eq!(
            layout.params[0].locs,
            vec![ArgLoc::Indirect(preg_gpr(Gpr::Rcx))]
        );
        assert_eq!(layout.params[1].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::Rdx))]);
        assert_eq!(layout.params[2].locs, vec![ArgLoc::Reg(preg_xmm(2))]);
        assert_eq!(
            layout.ret,
            RetLoc::Indirect {
                sret_param_index: 0,
                sret_in_reg: preg_gpr(Gpr::Rcx),
                sret_out_reg: preg_gpr(Gpr::Rax),
            }
        );
    }

    #[test]
    fn sysv64_independent_pools_variadic_and_red_zone() {
        // (i64, f64, i64) -> (rdi, xmm0, rsi) under SysV64!
        let mut sig = Signature::new(
            vec![TypeId::I64, TypeId::F64, TypeId::I64],
            vec![TypeId::I128],
            CallingConv::SysV64,
        );
        sig.variadic = true;
        let call = plan_call_abi(
            &linux_target(),
            &sig,
            &sig.params,
            Some(3),
            X86_64Features::baseline(),
        )
        .unwrap();

        assert_eq!(call.abi, AbiKind::SysV64);
        assert_eq!(call.args[0].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::Rdi))]);
        assert_eq!(call.args[1].locs, vec![ArgLoc::Reg(preg_xmm(0))]);
        assert_eq!(call.args[2].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::Rsi))]);
        assert_eq!(call.al_xmm_count, Some(1));
        assert_eq!(call.shadow_space_bytes, 0);
        assert_eq!(
            call.ret,
            RetLoc::Regs(vec![preg_gpr(Gpr::Rax), preg_gpr(Gpr::Rdx)])
        );

        assert!(sysv64_red_zone_eligible(
            AbiKind::SysV64,
            0,
            false,
            false,
            false
        ));
        assert!(!sysv64_red_zone_eligible(
            AbiKind::SysV64,
            1,
            false,
            false,
            false
        ));
        assert!(!sysv64_red_zone_eligible(
            AbiKind::SysV64,
            0,
            true,
            false,
            false
        ));
        assert!(!sysv64_red_zone_eligible(
            AbiKind::SysV64,
            0,
            false,
            true,
            false
        ));
        assert!(!sysv64_red_zone_eligible(
            AbiKind::Win64,
            0,
            false,
            false,
            false
        ));
    }

    #[test]
    fn arm64_cc_fails_closed() {
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64);
        assert!(plan_func_abi(&linux_target(), &sig).is_err());
    }

    #[test]
    fn naked_cc_uses_default_c_abi_for_calls_and_disables_frame_features() {
        let feats = X86_64Features::baseline();
        for target in [win_target(), linux_target()] {
            let sig_naked = Signature::new(
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Naked,
            );
            let sig_c = Signature::new(
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::C,
            );
            let call_naked =
                plan_call_abi(&target, &sig_naked, &sig_naked.params, None, feats).unwrap();
            let call_c = plan_call_abi(&target, &sig_c, &sig_c.params, None, feats).unwrap();
            assert_eq!(call_naked.abi, call_c.abi);
            assert_eq!(call_naked.args, call_c.args);
            assert_eq!(call_naked.ret, call_c.ret);
            assert_eq!(call_naked.outgoing_arg_bytes, call_c.outgoing_arg_bytes);
            assert_eq!(call_naked.shadow_space_bytes, call_c.shadow_space_bytes);
            assert_eq!(call_naked.clobbers, call_c.clobbers);

            let func_naked = plan_func_abi(&target, &sig_naked).unwrap();
            assert_eq!(func_naked.abi, call_c.abi);
            assert_eq!(func_naked.calling_conv, CallingConv::Naked);
            assert_eq!(func_naked.max_red_zone_bytes, 0);
            assert_eq!(func_naked.chkstk_threshold, None);
        }
    }

    #[test]
    fn scalar_f16_win64_and_sysv64_abi() {
        let feats = X86_64Features::baseline();

        // Win64: 6 f16 params -> xmm0..xmm3 (positional slots 0..3), then 8-byte stack slots [rsp+32], [rsp+40];
        // return in xmm0; size = 2, align = 2.
        let sig_win = Signature::new(
            vec![
                TypeId::F16,
                TypeId::I64,
                TypeId::F16,
                TypeId::F16,
                TypeId::F16,
                TypeId::F16,
            ],
            vec![TypeId::F16],
            CallingConv::Win64,
        );
        let win_func = plan_func_abi(&win_target(), &sig_win).unwrap();
        assert_eq!(win_func.params[0].locs, vec![ArgLoc::Reg(preg_xmm(0))]);
        assert_eq!(win_func.params[0].size, 2);
        assert_eq!(win_func.params[0].align, 2);
        assert_eq!(
            win_func.params[1].locs,
            vec![ArgLoc::Reg(preg_gpr(Gpr::Rdx))]
        );
        assert_eq!(win_func.params[2].locs, vec![ArgLoc::Reg(preg_xmm(2))]);
        assert_eq!(win_func.params[3].locs, vec![ArgLoc::Reg(preg_xmm(3))]);
        assert_eq!(win_func.params[4].locs, vec![ArgLoc::Stack(32)]);
        assert_eq!(win_func.params[5].locs, vec![ArgLoc::Stack(40)]);
        assert_eq!(win_func.ret, RetLoc::Regs(vec![preg_xmm(0)]));

        // Win64 variadic f16 mirrors into matching positional GPR.
        let mut sig_win_va = Signature::new(vec![TypeId::PTR], vec![TypeId::F16], CallingConv::Win64);
        sig_win_va.variadic = true;
        let win_va = plan_call_abi(
            &win_target(),
            &sig_win_va,
            &[TypeId::PTR, TypeId::F16],
            Some(1),
            feats,
        )
        .unwrap();
        assert_eq!(win_va.args[1].locs, vec![ArgLoc::Reg(preg_xmm(1))]);
        assert_eq!(win_va.args[1].mirror_gpr, Some(Gpr::Rdx));
        assert_eq!(win_va.ret, RetLoc::Regs(vec![preg_xmm(0)]));

        // SysV64: independent GPR (`rdi..r9`) and XMM (`xmm0..xmm7`) pools; 9th f16 spills to [rsp+0].
        let mut sysv_params = vec![TypeId::I64];
        sysv_params.extend([TypeId::F16; 9]);
        let mut sig_sysv = Signature::new(sysv_params, vec![TypeId::F16], CallingConv::SysV64);
        sig_sysv.variadic = true;
        let sysv_call = plan_call_abi(
            &linux_target(),
            &sig_sysv,
            &sig_sysv.params,
            Some(10),
            feats,
        )
        .unwrap();
        assert_eq!(
            sysv_call.args[0].locs,
            vec![ArgLoc::Reg(preg_gpr(Gpr::Rdi))]
        );
        for k in 0..8 {
            assert_eq!(
                sysv_call.args[k + 1].locs,
                vec![ArgLoc::Reg(preg_xmm(k as u8))]
            );
            assert_eq!(sysv_call.args[k + 1].size, 2);
            assert_eq!(sysv_call.args[k + 1].align, 2);
        }
        assert_eq!(sysv_call.args[9].locs, vec![ArgLoc::Stack(0)]);
        assert_eq!(sysv_call.al_xmm_count, Some(8));
        assert_eq!(sysv_call.ret, RetLoc::Regs(vec![preg_xmm(0)]));

        // Pair returns with f16: `(f16, f16)` -> `[xmm0, xmm1]`, `(i64, f16)` -> `[rax, xmm0]`.
        let pair_ff = TypeId::pair(TypeId::F16, TypeId::F16).unwrap();
        let pair_if = TypeId::pair(TypeId::I64, TypeId::F16).unwrap();
        for target in [win_target(), linux_target()] {
            let s_ff = Signature::new(vec![pair_ff], vec![pair_ff], CallingConv::C);
            let l_ff = plan_func_abi(&target, &s_ff).unwrap();
            assert_eq!(l_ff.ret, RetLoc::Regs(vec![preg_xmm(0), preg_xmm(1)]));

            let s_if = Signature::new(vec![pair_if], vec![pair_if], CallingConv::C);
            let l_if = plan_func_abi(&target, &s_if).unwrap();
            assert_eq!(
                l_if.ret,
                RetLoc::Regs(vec![preg_gpr(Gpr::Rax), preg_xmm(0)])
            );
        }
    }

    #[test]
    fn vectorcall_and_efiapi_x86_64_abi_layouts() {
        let feats = X86_64Features::x86_64_v3();

        // EfiApi always maps to Win64 even when targeting Linux ELF.
        for target in [win_target(), linux_target()] {
            let sig = Signature::new(
                vec![TypeId::I64, TypeId::F64, TypeId::I64, TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::EfiApi,
            );
            let layout = plan_func_abi(&target, &sig).unwrap();
            assert_eq!(layout.abi, AbiKind::Win64);
            assert_eq!(layout.shadow_space_bytes, 32);
            assert_eq!(layout.max_red_zone_bytes, 0);
            assert_eq!(layout.chkstk_threshold, Some(4096));
            assert_eq!(layout.params[0].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::Rcx))]);
            assert_eq!(layout.params[1].locs, vec![ArgLoc::Reg(preg_xmm(1))]);
            assert_eq!(layout.params[2].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::R8))]);
            assert_eq!(layout.params[3].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::R9))]);
            assert_eq!(layout.params[4].locs, vec![ArgLoc::Stack(32)]);
        }

        // Vectorcall: 6 scalar/SIMD args pass directly in xmm0..xmm5 / ymm0..ymm5.
        let sig6 = Signature::new(
            vec![
                TypeId::F64,
                TypeId::V128_F32,
                TypeId::V256_F64,
                TypeId::F32,
                TypeId::V128_I32,
                TypeId::V256_I32,
                TypeId::I64,
            ],
            vec![TypeId::V256_F64],
            CallingConv::Vectorcall,
        );
        let call6 = plan_call_abi(&win_target(), &sig6, &sig6.params, None, feats).unwrap();
        assert_eq!(call6.abi, AbiKind::Win64);
        assert_eq!(call6.shadow_space_bytes, 32);
        assert_eq!(call6.args[0].locs, vec![ArgLoc::Reg(preg_xmm(0))]);
        assert_eq!(call6.args[1].locs, vec![ArgLoc::Reg(preg_vec(1, VecWidth::V128))]);
        assert_eq!(call6.args[2].locs, vec![ArgLoc::Reg(preg_vec(2, VecWidth::V256))]);
        assert_eq!(call6.args[3].locs, vec![ArgLoc::Reg(preg_xmm(3))]);
        assert_eq!(call6.args[4].locs, vec![ArgLoc::Reg(preg_vec(4, VecWidth::V128))]);
        assert_eq!(call6.args[5].locs, vec![ArgLoc::Reg(preg_vec(5, VecWidth::V256))]);
        // Positions 4 and 5 reserve 8-byte shadow slots at [rsp+32] and [rsp+40]; pos 6 -> [rsp+48].
        assert_eq!(call6.args[6].locs, vec![ArgLoc::Stack(48)]);
        assert_eq!(call6.ret, RetLoc::Regs(vec![preg_vec(0, VecWidth::V256)]));

        // Vectorcall HVA Pass 2: `(i64, (V128, V128), i64, i64, i64)` -> rcx, [xmm0, xmm1], r8, r9, [rsp+32].
        let hva2 = TypeId::pair(TypeId::V128_F32, TypeId::V128_F32).unwrap();
        let sig_hva = Signature::new(
            vec![TypeId::I64, hva2, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![hva2],
            CallingConv::Vectorcall,
        );
        let layout_hva = plan_func_abi(&win_target(), &sig_hva).unwrap();
        assert_eq!(layout_hva.params[0].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::Rcx))]);
        assert_eq!(
            layout_hva.params[1].locs,
            vec![
                ArgLoc::Reg(preg_vec(0, VecWidth::V128)),
                ArgLoc::Reg(preg_vec(1, VecWidth::V128)),
            ]
        );
        assert_eq!(layout_hva.params[2].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::R8))]);
        assert_eq!(layout_hva.params[3].locs, vec![ArgLoc::Reg(preg_gpr(Gpr::R9))]);
        assert_eq!(layout_hva.params[4].locs, vec![ArgLoc::Stack(32)]);
        assert_eq!(
            layout_hva.ret,
            RetLoc::Regs(vec![
                preg_vec(0, VecWidth::V128),
                preg_vec(1, VecWidth::V128),
            ])
        );
    }
}
