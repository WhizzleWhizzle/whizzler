//! Apple ARM64 calling convention (AAPCS64 with Darwin deviations) for
//! `CallingConv::{AppleAapcs64, Aapcs64, C, Rust, Cold, Fast}`:
//!
//! - Integer/pointer parts in `x0..=x7`, `f32`/`f64` in `v0..=v7`, then stack.
//! - `i128` occupies an even/odd register pair (NGRN rounded up to even) or a
//!   16-byte-aligned stack slot; it is never split between registers and stack.
//! - Darwin packs stack arguments to their natural size and alignment (an `i8`
//!   takes one byte), unlike the 8-byte slots of generic AAPCS64.
//! - Variadic (anonymous) arguments always go on the stack in 8-byte slots.
//! - `sret` pointers travel in `x8` and do not consume `x0`.
//! - `byval(size, align)` pointers are passed as ordinary pointers to a
//!   caller-owned copy (the caller makes the copy; spec 04 §4.1).
//! - Narrow integers are extended to 32 bits by the caller (params) / callee
//!   (returns) according to `zext`/`sext`.
//! - Up to eight integer and eight FP return parts (`x0..`, `v0..`).

use wz_ir::{ParamKind, Signature, TypeId, VecWidth};
use wz_regalloc::PReg;
use wz_target::{CallingConv, Os};

use crate::CodegenError;
use crate::enc::FpSize;
use crate::regs::{ARG_FPRS, ARG_GPRS, SRET_REG};

/// Register class of one machine part of an IR value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// 64-bit general register (holds `i1..=i64`, `ptr`, or one half of `i128`).
    Gpr,
    /// Scalar FP register.
    Fp(FpSize),
    /// Full 128-bit vector register (`q`): SIMD `V128` values and `f128`.
    Vec,
}

/// The machine parts of a value of type `ty`.
pub fn type_parts(ty: TypeId) -> Result<Vec<Part>, CodegenError> {
    Ok(match ty {
        TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::PTR => vec![Part::Gpr],
        TypeId::I128 => vec![Part::Gpr, Part::Gpr],
        TypeId::F16 => vec![Part::Fp(FpSize::H)],
        TypeId::F32 => vec![Part::Fp(FpSize::S)],
        TypeId::F64 => vec![Part::Fp(FpSize::D)],
        TypeId::VOID => Vec::new(),
        t => {
            if let Some((a, b)) = t.pair_elements() {
                let mut v = type_parts(a)?;
                v.extend(type_parts(b)?);
                v
            } else if let Some((elem, count)) = t.multi_elements() {
                let ep = type_parts(elem)?;
                let mut v = Vec::with_capacity(ep.len() * usize::from(count));
                for _ in 0..count {
                    v.extend_from_slice(&ep);
                }
                v
            } else if let Some((width, _lane, _)) = t.vec_info() {
                match width {
                    VecWidth::V128 => vec![Part::Vec],
                    VecWidth::V256 => vec![Part::Vec; 2],
                    VecWidth::V512 => vec![Part::Vec; 4],
                }
            } else {
                return Err(CodegenError::unsupported(&format!("type {t}")));
            }
        }
    })
}

/// Natural (size, align) of a scalar part list on the stack.
fn stack_size_align(ty: TypeId) -> (u32, u32) {
    match ty {
        TypeId::I1 | TypeId::I8 => (1, 1),
        TypeId::I16 | TypeId::F16 => (2, 2),
        TypeId::I32 | TypeId::F32 => (4, 4),
        TypeId::I128 => (16, 16),
        _ => (8, 8),
    }
}

/// Where one part of an argument lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArgLoc {
    Reg(PReg),
    /// Byte offset in the stack-argument area and access size.
    Stack { off: u32, size: u32 },
}

/// Argument assignment for one call / function.
#[derive(Clone, Debug, Default)]
pub struct ArgPlan {
    /// Per IR argument, per part.
    pub args: Vec<Vec<ArgLoc>>,
    /// Bytes of stack-argument area used (rounded up to 16).
    pub stack_size: u32,
}

/// Fails closed on calling conventions this backend does not implement.
pub fn check_cc(cc: CallingConv) -> Result<(), CodegenError> {
    match cc {
        CallingConv::C
        | CallingConv::Rust
        | CallingConv::AppleAapcs64
        | CallingConv::Aapcs64
        | CallingConv::Cold
        | CallingConv::Fast
        | CallingConv::Tail
        | CallingConv::PreserveMost
        | CallingConv::Naked => Ok(()),
        other => Err(CodegenError::unsupported(&format!("calling convention {}", other.as_str()))),
    }
}

/// Assigns locations to `arg_tys` under the Apple ARM64 convention.
pub fn plan_args(sig: &Signature, arg_tys: &[TypeId], fixed: usize) -> Result<ArgPlan, CodegenError> {
    plan_args_for_os(Os::MacOs, sig, arg_tys, fixed)
}

/// Assigns locations to `arg_tys` (all arguments of a call, or all parameters of a
/// definition) for the target `os`. Arguments at index `>= fixed` are variadic.
pub fn plan_args_for_os(
    os: Os,
    sig: &Signature,
    arg_tys: &[TypeId],
    fixed: usize,
) -> Result<ArgPlan, CodegenError> {
    check_cc(sig.calling_conv)?;
    let darwin_abi = os == Os::MacOs || sig.calling_conv == CallingConv::AppleAapcs64;
    let mut ngrn = 0usize;
    let mut nsrn = 0usize;
    let mut off = 0u32;
    let mut args = Vec::with_capacity(arg_tys.len());
    for (i, &ty) in arg_tys.iter().enumerate() {
        let parts = type_parts(ty)?;
        let attr = if i < sig.params.len() { sig.param_attr(i) } else { Default::default() };
        if i < fixed && attr.kind == ParamKind::SRet {
            args.push(vec![ArgLoc::Reg(SRET_REG)]);
            continue;
        }
        if i >= fixed && darwin_abi {
            // Darwin variadic: stack, 8-byte slots (16-byte aligned for i128 and
            // 128-bit vector / f128 values).
            let wide = ty == TypeId::I128 || parts.contains(&Part::Vec);
            let (size, align) = if wide { (16, 16) } else { (8, 8) };
            off = off.next_multiple_of(align);
            let mut locs = Vec::new();
            let mut at = off;
            for p in &parts {
                let sz = if *p == Part::Vec { 16 } else { 8 };
                locs.push(ArgLoc::Stack { off: at, size: sz });
                at += sz;
            }
            off = (off + size).max(at);
            args.push(locs);
            continue;
        }
        match parts.as_slice() {
            [Part::Gpr] => {
                if ngrn < 8 {
                    args.push(vec![ArgLoc::Reg(ARG_GPRS[ngrn])]);
                    ngrn += 1;
                } else if darwin_abi {
                    let (size, align) = stack_size_align(ty);
                    off = off.next_multiple_of(align);
                    args.push(vec![ArgLoc::Stack { off, size }]);
                    off += size;
                } else {
                    // Standard AAPCS64 (Linux / Windows): 8-byte stack slots.
                    off = off.next_multiple_of(8);
                    args.push(vec![ArgLoc::Stack { off, size: 8 }]);
                    off += 8;
                }
            }
            [Part::Gpr, Part::Gpr] if ty == TypeId::I128 => {
                let even = ngrn.next_multiple_of(2);
                if even + 2 <= 8 {
                    args.push(vec![ArgLoc::Reg(ARG_GPRS[even]), ArgLoc::Reg(ARG_GPRS[even + 1])]);
                    ngrn = even + 2;
                } else {
                    ngrn = 8;
                    off = off.next_multiple_of(16);
                    args.push(vec![ArgLoc::Stack { off, size: 8 }, ArgLoc::Stack { off: off + 8, size: 8 }]);
                    off += 16;
                }
            }
            [Part::Fp(s)] => {
                if os == Os::Windows && (sig.variadic || i >= fixed) {
                    return Err(CodegenError::unsupported(
                        "Windows ARM64 variadic FP/vector argument",
                    ));
                }
                if nsrn < 8 {
                    args.push(vec![ArgLoc::Reg(ARG_FPRS[nsrn])]);
                    nsrn += 1;
                } else {
                    let size = match s {
                        FpSize::H => 2,
                        FpSize::S => 4,
                        FpSize::D => 8,
                    };
                    if darwin_abi {
                        off = off.next_multiple_of(size);
                        args.push(vec![ArgLoc::Stack { off, size }]);
                        off += size;
                    } else {
                        off = off.next_multiple_of(8);
                        args.push(vec![ArgLoc::Stack { off, size }]);
                        off += 8;
                    }
                }
            }
            ps if !ps.is_empty() && ps.iter().all(|p| *p == Part::Vec) => {
                if os == Os::Windows && (sig.variadic || i >= fixed) {
                    return Err(CodegenError::unsupported(
                        "Windows ARM64 variadic FP/vector argument",
                    ));
                }
                let chunks = ps.len();
                if nsrn + chunks <= 8 {
                    let mut locs = Vec::with_capacity(chunks);
                    for k in 0..chunks {
                        locs.push(ArgLoc::Reg(ARG_FPRS[nsrn + k]));
                    }
                    nsrn += chunks;
                    args.push(locs);
                } else {
                    nsrn = 8;
                    off = off.next_multiple_of(16);
                    let mut locs = Vec::with_capacity(chunks);
                    for k in 0..chunks {
                        locs.push(ArgLoc::Stack {
                            off: off + (k as u32) * 16,
                            size: 16,
                        });
                    }
                    off += (chunks as u32) * 16;
                    args.push(locs);
                }
            }
            _ => {
                return Err(CodegenError::unsupported(&format!("argument of type {ty}")));
            }
        }
    }
    Ok(ArgPlan {
        args,
        stack_size: off.next_multiple_of(16),
    })
}

/// Return registers for each return value (per part).
pub fn plan_rets(ret_tys: &[TypeId]) -> Result<Vec<Vec<PReg>>, CodegenError> {
    let mut ng = 0usize;
    let mut nf = 0usize;
    let mut out = Vec::with_capacity(ret_tys.len());
    for &ty in ret_tys {
        let mut regs = Vec::new();
        for p in type_parts(ty)? {
            match p {
                Part::Gpr => {
                    if ng >= 8 {
                        return Err(CodegenError::unsupported("more than 8 integer return registers"));
                    }
                    regs.push(ARG_GPRS[ng]);
                    ng += 1;
                }
                Part::Fp(_) | Part::Vec => {
                    if nf >= 8 {
                        return Err(CodegenError::unsupported("more than 8 FP return registers"));
                    }
                    regs.push(ARG_FPRS[nf]);
                    nf += 1;
                }
            }
        }
        out.push(regs);
    }
    Ok(out)
}
