//! Apple ARM64 calling convention (AAPCS64 with Darwin deviations) for
//! `CallingConv::{AppleAapcs64, Aapcs64, EfiApi, C, Rust, Cold, Fast}`:
//!
//! - Integer/pointer parts in `x0..=x7`, `f32`/`f64` in `v0..=v7`, then stack.
//! - `i128` occupies two consecutive registers, starting at an even one except on
//!   Darwin, or a 16-byte-aligned stack slot; it is never split between the two.
//! - A `ParamKind::Block` aggregate that no longer fits in the registers left goes to the
//!   stack whole, and no later argument takes those registers.
//! - Darwin packs stack arguments to their natural size and alignment (an `i8`
//!   takes one byte), unlike the 8-byte slots of generic AAPCS64.
//! - Variadic (anonymous) arguments always go on the stack in 8-byte slots.
//! - `sret` pointers travel in `x8` and do not consume `x0`.
//! - `byval(size, align)` pointers are passed as ordinary pointers to a
//!   caller-owned copy (the caller makes the copy; spec 04 §4.1).
//! - Narrow integers are extended to 32 bits by the caller (params) / callee
//!   (returns) according to `zext`/`sext`.
//! - Up to eight integer and eight FP return parts (`x0..`, `v0..`).
//!
//! `CallingConv::PreserveNone` differs in all of this; see [`plan_preserve_none`].

use wz_ir::{ParamAttrs, ParamKind, Signature, TypeId, VecWidth};
use wz_regalloc::{PReg, PRegSet};
use wz_target::{CallingConv, Os};

use crate::CodegenError;
use crate::enc::FpSize;
use crate::regs::{ARG_FPRS, ARG_GPRS, SRET_REG, preserve_none_arg_gprs, pp, pz};

/// Register class of one machine part of an IR value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// 64-bit general register (holds `i1..=i64`, `ptr`, or one half of `i128`).
    Gpr,
    /// Scalar FP register.
    Fp(FpSize),
    /// Full 128-bit vector register (`q`): SIMD `V128` values and `f128`.
    Vec,
    /// Scalable SVE vector register (`z0..=z31`, passed/returned in `z0..=z7`).
    ScalableVec,
    /// Scalable SVE predicate register (`p0..=p15`, passed/returned in `p0..=p3`).
    Predicate,
}

/// The machine parts of a value of type `ty`.
pub fn type_parts(ty: TypeId) -> Result<Vec<Part>, CodegenError> {
    Ok(match ty {
        TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::PTR => vec![Part::Gpr],
        TypeId::I128 => vec![Part::Gpr, Part::Gpr],
        TypeId::F16 => vec![Part::Fp(FpSize::H)],
        TypeId::F32 => vec![Part::Fp(FpSize::S)],
        TypeId::F64 => vec![Part::Fp(FpSize::D)],
        TypeId::F128 => vec![Part::Vec],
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
            } else if t.is_scalable_vec() {
                vec![Part::ScalableVec]
            } else if t.is_pred() {
                vec![Part::Predicate]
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
        TypeId::I128 | TypeId::F128 => (16, 16),
        _ => (8, 8),
    }
}

/// The number of parameters from `i` on that form one `ParamKind::Block` aggregate, or 0 for a
/// parameter that travels alone.
fn block_len(sig: &Signature, parts: &[Part], i: usize) -> usize {
    let kinds = sig.param_attrs.iter().skip(i).map(|a| a.kind);
    let more = kinds.clone().take_while(|k| *k == ParamKind::Block { last: false }).count();
    let ended = kinds.clone().nth(more) == Some(ParamKind::Block { last: true });
    let len = more + usize::from(ended);
    if parts.len() == 1 && len > 1 { len } else { 0 }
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
    /// Number of GP argument registers consumed (`0..=8`, more for `PreserveNone`).
    pub ngrn: u8,
    /// Number of SIMD/FP argument registers consumed (`0..=8`).
    pub nsrn: u8,
    /// Exact unrounded byte offset where the next stack argument would begin.
    pub raw_stack_off: u32,
}

/// Fails closed on calling conventions this backend does not implement.
pub fn check_cc(cc: CallingConv) -> Result<(), CodegenError> {
    match cc {
        CallingConv::C
        | CallingConv::Rust
        | CallingConv::AppleAapcs64
        | CallingConv::Aapcs64
        | CallingConv::EfiApi
        | CallingConv::Cold
        | CallingConv::Fast
        | CallingConv::Tail
        | CallingConv::PreserveMost
        | CallingConv::PreserveAll
        | CallingConv::PreserveNone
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
    // UEFI AArch64 (`EfiApi`) always uses standard AAPCS64 (never AppleAapcs64 even on macOS).
    let is_efiapi = sig.calling_conv == CallingConv::EfiApi;
    if sig.calling_conv == CallingConv::PreserveNone {
        return plan_preserve_none(os, sig, arg_tys);
    }
    let darwin_abi =
        !is_efiapi && (os == Os::MacOs || sig.calling_conv == CallingConv::AppleAapcs64);
    let arg_gprs = &ARG_GPRS;
    let mut ngrn = 0usize;
    let mut nsrn = 0usize;
    let mut nprn = 0usize;
    let mut off = 0u32;
    let mut args = Vec::with_capacity(arg_tys.len());
    let mut block_end = 0usize;
    for (i, &ty) in arg_tys.iter().enumerate() {
        if i < args.len() {
            continue;
        }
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
        let block = if i < block_end { 0 } else { block_len(sig, &parts, i) };
        if block > 0 {
            let in_gprs = parts == [Part::Gpr] || (!is_efiapi && os == Os::Windows && sig.variadic);
            let next = if in_gprs { &mut ngrn } else { &mut nsrn };
            if *next + block > 8 {
                *next = 8;
                let bytes = |ty: TypeId| ty.byte_size(8).unwrap_or(8);
                let unit = bytes(ty);
                off = off.next_multiple_of(if darwin_abi { unit } else { unit.max(8) });
                for &ty in &arg_tys[i..i + block] {
                    args.push(vec![ArgLoc::Stack { off, size: bytes(ty) }]);
                    off += unit.max(bytes(ty));
                }
                continue;
            }
            block_end = i + block;
        }
        match parts.as_slice() {
            [Part::Gpr] => {
                if ngrn < arg_gprs.len() {
                    args.push(vec![ArgLoc::Reg(arg_gprs[ngrn])]);
                    ngrn += 1;
                } else if darwin_abi {
                    let (size, align) = stack_size_align(ty);
                    off = off.next_multiple_of(align);
                    args.push(vec![ArgLoc::Stack { off, size }]);
                    off += size;
                } else {
                    // Standard AAPCS64 (Linux / Windows): 8-byte stack slots, of which LLVM
                    // writes and reads only the bytes of a named argument's own type.
                    off = off.next_multiple_of(8);
                    let size = if i < fixed { stack_size_align(ty).0 } else { 8 };
                    args.push(vec![ArgLoc::Stack { off, size }]);
                    off += 8;
                }
            }
            [Part::Gpr, Part::Gpr] if ty == TypeId::I128 => {
                let first = if darwin_abi { ngrn } else { ngrn.next_multiple_of(2) };
                if first + 2 <= arg_gprs.len() {
                    args.push(vec![ArgLoc::Reg(arg_gprs[first]), ArgLoc::Reg(arg_gprs[first + 1])]);
                    ngrn = first + 2;
                } else {
                    ngrn = arg_gprs.len();
                    off = off.next_multiple_of(16);
                    args.push(vec![ArgLoc::Stack { off, size: 8 }, ArgLoc::Stack { off: off + 8, size: 8 }]);
                    off += 16;
                }
            }
            [Part::Fp(s)] => {
                if !is_efiapi && os == Os::Windows && (sig.variadic || i >= fixed) {
                    // Microsoft ARM64 ABI: in variadic calls, all floating-point arguments are
                    // passed in GPRs `x0..=x7` (or 8-byte stack slots), never `v0..=v7`.
                    if ngrn < arg_gprs.len() {
                        args.push(vec![ArgLoc::Reg(arg_gprs[ngrn])]);
                        ngrn += 1;
                    } else {
                        off = off.next_multiple_of(8);
                        args.push(vec![ArgLoc::Stack { off, size: 8 }]);
                        off += 8;
                    }
                    continue;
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
                if !is_efiapi && os == Os::Windows && (sig.variadic || i >= fixed) {
                    // Microsoft ARM64 ABI: variadic 128-bit vector and f128 arguments use
                    // consecutive 8-byte integer slots (`x0..=x7` and/or 8-byte stack slots).
                    let slots = ps.len() * 2;
                    let mut locs = Vec::with_capacity(slots);
                    for _ in 0..slots {
                        if ngrn < arg_gprs.len() {
                            locs.push(ArgLoc::Reg(arg_gprs[ngrn]));
                            ngrn += 1;
                        } else {
                            off = off.next_multiple_of(8);
                            locs.push(ArgLoc::Stack { off, size: 8 });
                            off += 8;
                        }
                    }
                    args.push(locs);
                    continue;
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
            [Part::ScalableVec] => {
                if nsrn < 8 {
                    args.push(vec![ArgLoc::Reg(pz(nsrn as u8))]);
                    nsrn += 1;
                } else {
                    return Err(CodegenError::unsupported(
                        "more than 8 scalable SVE vector arguments",
                    ));
                }
            }
            [Part::Predicate] => {
                if nprn < 4 {
                    args.push(vec![ArgLoc::Reg(pp(nprn as u8))]);
                    nprn += 1;
                } else {
                    return Err(CodegenError::unsupported(
                        "more than 4 scalable SVE predicate arguments",
                    ));
                }
            }
            _ => {
                return Err(CodegenError::unsupported(&format!("argument of type {ty}")));
            }
        }
    }
    let by_stack = |a: &ParamAttrs| matches!(a.kind, ParamKind::ByVal { size, .. } if size > 0);
    if sig.calling_conv == CallingConv::Tail && (off > 0 || sig.param_attrs.iter().any(by_stack)) {
        // LLVM's `tailcc` callee pops its stack arguments, and finds `byval` ones there; ours
        // would do neither.
        return Err(CodegenError::unsupported("`tail` stack arguments"));
    }
    Ok(ArgPlan {
        args,
        stack_size: off.next_multiple_of(16),
        ngrn: ngrn.min(8) as u8,
        nsrn: nsrn.min(8) as u8,
        raw_stack_off: off,
    })
}

/// Assigns `CallingConv::PreserveNone` arguments. Integers of 32 bits and more take the first
/// free register of [`preserve_none_arg_gprs`], narrower ones the first free of `x0..=x7`, as
/// they fall through to LLVM's AAPCS64 rules. An `i128` is two integers, which may straddle
/// registers and stack, `sret` is an ordinary argument, and stack slots are 8 bytes on every OS.
fn plan_preserve_none(os: Os, sig: &Signature, arg_tys: &[TypeId]) -> Result<ArgPlan, CodegenError> {
    if sig.variadic {
        return Err(CodegenError::unsupported("variadic `preserve_none` function"));
    }
    let mut taken = PRegSet::empty();
    let mut take = |from: &[PReg]| {
        let free = from.iter().copied().find(|&r| !taken.contains(r));
        free.inspect(|&r| taken.insert(r))
    };
    let mut off = 0u32;
    let mut stack = |align: u32, size: u32| {
        let at = off.next_multiple_of(align);
        off = at + align.max(8);
        ArgLoc::Stack { off: at, size }
    };
    let mut args = Vec::with_capacity(arg_tys.len());
    for &ty in arg_tys {
        args.push(match type_parts(ty)?.as_slice() {
            [Part::Gpr] => {
                let narrow = matches!(ty, TypeId::I1 | TypeId::I8 | TypeId::I16);
                let from = if narrow { &ARG_GPRS[..] } else { preserve_none_arg_gprs(os) };
                vec![take(from).map_or_else(|| stack(8, stack_size_align(ty).0), ArgLoc::Reg)]
            }
            [Part::Gpr, Part::Gpr] if ty == TypeId::I128 => {
                let from = preserve_none_arg_gprs(os);
                match (take(from), take(from)) {
                    (Some(lo), Some(hi)) => vec![ArgLoc::Reg(lo), ArgLoc::Reg(hi)],
                    (Some(lo), None) => vec![ArgLoc::Reg(lo), stack(8, 8)],
                    _ => {
                        let ArgLoc::Stack { off, .. } = stack(16, 16) else { unreachable!() };
                        [off, off + 8].map(|off| ArgLoc::Stack { off, size: 8 }).to_vec()
                    }
                }
            }
            &[Part::Fp(size)] => {
                let bytes = match size {
                    FpSize::H => 2,
                    FpSize::S => 4,
                    FpSize::D => 8,
                };
                vec![take(&ARG_FPRS).map_or_else(|| stack(8, bytes), ArgLoc::Reg)]
            }
            [Part::Vec] => vec![take(&ARG_FPRS).map_or_else(|| stack(16, 16), ArgLoc::Reg)],
            _ => return Err(CodegenError::unsupported(&format!("`preserve_none` argument of type {ty}"))),
        });
    }
    Ok(ArgPlan { args, stack_size: off.next_multiple_of(16), ngrn: 0, nsrn: 0, raw_stack_off: off })
}

/// Return registers for each return value (per part).
pub fn plan_rets(ret_tys: &[TypeId]) -> Result<Vec<Vec<PReg>>, CodegenError> {
    let mut ng = 0usize;
    let mut nf = 0usize;
    let mut np = 0usize;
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
                Part::ScalableVec => {
                    if nf >= 8 {
                        return Err(CodegenError::unsupported("more than 8 SVE Z return registers"));
                    }
                    regs.push(pz(nf as u8));
                    nf += 1;
                }
                Part::Predicate => {
                    if np >= 4 {
                        return Err(CodegenError::unsupported(
                            "more than 4 SVE predicate return registers",
                        ));
                    }
                    regs.push(pp(np as u8));
                    np += 1;
                }
            }
        }
        out.push(regs);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn efiapi_maps_to_standard_aapcs64_even_on_macos() {
        let params = vec![
            TypeId::I64,
            TypeId::I64,
            TypeId::I64,
            TypeId::I64,
            TypeId::I64,
            TypeId::I64,
            TypeId::I64,
            TypeId::I64,
            TypeId::I8,
            TypeId::I16,
        ];
        let sig = Signature::new(params.clone(), vec![TypeId::I64], CallingConv::EfiApi);
        for os in [Os::MacOs, Os::Linux, Os::Windows] {
            let plan = plan_args_for_os(os, &sig, &params, params.len()).unwrap();
            // Standard AAPCS64: 9th and 10th integer args use 8-byte stack slots (not Darwin packed 1B/2B).
            assert_eq!(plan.args[8], vec![ArgLoc::Stack { off: 0, size: 1 }]);
            assert_eq!(plan.args[9], vec![ArgLoc::Stack { off: 8, size: 2 }]);
            assert_eq!(plan.stack_size, 16);
        }

        // Variadic EfiApi uses register passing even on macOS (never Darwin stack-only variadics).
        let mut va_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::EfiApi);
        va_sig.variadic = true;
        let va_plan = plan_args_for_os(
            Os::MacOs,
            &va_sig,
            &[TypeId::I64, TypeId::I64, TypeId::F64],
            1,
        )
        .unwrap();
        assert_eq!(va_plan.args[1], vec![ArgLoc::Reg(ARG_GPRS[1])]);
        assert_eq!(va_plan.args[2], vec![ArgLoc::Reg(ARG_FPRS[0])]);

        // Vectorcall is x86-64-only and must fail closed on AArch64.
        assert!(check_cc(CallingConv::Vectorcall).is_err());
    }
}
