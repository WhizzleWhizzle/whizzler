//! Toolchain-isolated compatibility layer for `rustc 1.102.0-nightly (8eb778d04 2026-11-12)`.
//!
//! All `rustc_*` enum translations into `wz-target` and `wz-ir` live here so
//! future nightly bumps touch a single boundary.

use rustc_abi::{CanonAbi, X86Call};
use rustc_attr_ir::Linkage as RustcLinkage;
use rustc_codegen_ssa::common::{AtomicRmwBinOp, IntPredicate, RealPredicate};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrs;
use rustc_middle::mono::Visibility as RustcVisibility;
use rustc_middle::ty::AtomicOrdering;
use rustc_session::Session;
use rustc_session::config::OptLevel as RustcOptLevel;
use rustc_span::Symbol;
use rustc_structures::CrateType;
use rustc_target::spec::{Arch as RustcArch, Env as RustcEnv, Os as RustcOs, Target};
use wz_ir::{AtomicOrder, AtomicRmwOp, FCmpPred, ICmpPred, Linkage, Visibility};
use wz_target::{
    Abi, Arch, Arm64Features, CallingConv, CpuFeatures, OptLevel, Os, TargetSpec, X86_64Features,
};

/// Returns the names of every crate type in `crate_types` other than `rlib`
/// (`rustc_structures::CrateType` is not re-exported by `rustc_session` on this
/// toolchain, so the dependency is isolated here).
pub fn non_rlib_crate_types(crate_types: &[CrateType]) -> Vec<String> {
    crate_types
        .iter()
        .filter(|ct| **ct != CrateType::Rlib)
        .map(|ct| format!("{ct:?}"))
        .collect()
}

/// Translates a `rustc` [`Target`] into the authoritative [`wz_target::TargetSpec`].
pub fn target_spec_from_rustc(target: &Target) -> TargetSpec {
    let arch = match target.arch {
        RustcArch::AArch64 => Arch::AArch64,
        RustcArch::X86_64 => Arch::X86_64,
        _ => {
            if target.pointer_width == 64 && target.llvm_target.starts_with("aarch64") {
                Arch::AArch64
            } else {
                Arch::X86_64
            }
        }
    };
    let os = match target.os {
        RustcOs::MacOs | RustcOs::IOs | RustcOs::TvOs | RustcOs::WatchOs | RustcOs::VisionOs => {
            Os::MacOs
        }
        RustcOs::Windows => Os::Windows,
        _ => Os::Linux,
    };
    let abi = match os {
        Os::MacOs => Abi::Default,
        Os::Windows => Abi::Msvc,
        Os::Linux => match target.env {
            RustcEnv::Musl => Abi::Musl,
            _ => Abi::Gnu,
        },
    };
    TargetSpec::from_parts(arch, os, abi)
        .unwrap_or_else(|_| TargetSpec::from_parts(Arch::AArch64, Os::MacOs, Abi::Default).unwrap())
}

/// Convenience helper extracting [`TargetSpec`] from a `rustc` [`Session`].
pub fn target_spec_from_sess(sess: &Session) -> TargetSpec {
    let mut spec = target_spec_from_rustc(&sess.target);
    if !sess.internal_target_features.is_empty() {
        spec.features = cpu_features_from_symbols(
            spec.arch,
            sess.internal_target_features.iter().map(Symbol::as_str),
        );
    }
    spec
}

/// Parses a `wz_target::TargetSpec` from an architecture string and platform hints
/// (used in worker paths that only have [`rustc_codegen_ssa::back::write::CodegenContext`]).
pub fn target_spec_from_cgcx(
    arch_name: &str,
    is_like_darwin: bool,
    is_pe_coff: bool,
) -> TargetSpec {
    let arch = match arch_name {
        "aarch64" | "arm64" => Arch::AArch64,
        _ => Arch::X86_64,
    };
    let (os, abi) = if is_like_darwin {
        (Os::MacOs, Abi::Default)
    } else if is_pe_coff {
        (Os::Windows, Abi::Msvc)
    } else {
        (Os::Linux, Abi::Gnu)
    };
    TargetSpec::from_parts(arch, os, abi)
        .unwrap_or_else(|_| TargetSpec::from_parts(Arch::AArch64, Os::MacOs, Abi::Default).unwrap())
}

/// Maps `rustc` `-C opt-level` to authoritative [`wz_target::OptLevel`].
pub fn opt_level_from_rustc(opt: RustcOptLevel) -> OptLevel {
    match opt {
        RustcOptLevel::No => OptLevel::None,
        RustcOptLevel::Less => OptLevel::Less,
        RustcOptLevel::More => OptLevel::Default,
        RustcOptLevel::Aggressive => OptLevel::Aggressive,
        RustcOptLevel::Size => OptLevel::Size,
        RustcOptLevel::SizeMin => OptLevel::MinSize,
    }
}

/// Maps a `rustc_abi::CanonAbi` to the authoritative [`wz_target::CallingConv`].
pub fn calling_conv_from_canon_abi(conv: CanonAbi, target: &TargetSpec) -> CallingConv {
    match conv {
        CanonAbi::C => target.default_c_call_conv(),
        CanonAbi::Rust => CallingConv::Rust,
        CanonAbi::RustCold => CallingConv::Cold,
        CanonAbi::RustTail => CallingConv::Tail,
        CanonAbi::RustPreserveNone => CallingConv::PreserveMost,
        CanonAbi::Custom => CallingConv::Naked,
        CanonAbi::X86(X86Call::SysV64) => CallingConv::SysV64,
        CanonAbi::X86(X86Call::Win64) => CallingConv::Win64,
        CanonAbi::X86(X86Call::Fastcall | X86Call::Vectorcall) => CallingConv::Fast,
        CanonAbi::Interrupt(_) => CallingConv::PreserveAll,
        CanonAbi::Arm(_) | CanonAbi::Swift | CanonAbi::GpuKernel | CanonAbi::X86(_) => {
            target.default_c_call_conv()
        }
    }
}

/// Maps rustc target-feature names onto architecture-typed [`wz_target::CpuFeatures`].
pub fn cpu_features_from_symbols<'a>(
    arch: Arch,
    features: impl IntoIterator<Item = &'a str>,
) -> CpuFeatures {
    match arch {
        Arch::AArch64 => {
            let mut f = Arm64Features::default();
            for raw in features {
                if let Some(neg) = raw.strip_prefix('-') {
                    match neg {
                        "neon" | "asimd" | "fp-armv8" => {
                            f.neon = false;
                            f.dotprod = false;
                            f.fp16 = false;
                            f.sha2 = false;
                        }
                        "dotprod" => f.dotprod = false,
                        "lse" => f.lse = false,
                        "fp16" | "fullfp16" => f.fp16 = false,
                        "crc" => f.crc = false,
                        "sha2" => f.sha2 = false,
                        "rcpc" => f.rcpc = false,
                        _ => {}
                    }
                    continue;
                }
                let name = raw.strip_prefix('+').unwrap_or(raw);
                match name {
                    "neon" | "asimd" | "fp-armv8" => f.neon = true,
                    "dotprod" => {
                        f.neon = true;
                        f.dotprod = true;
                    }
                    "lse" => f.lse = true,
                    "fp16" | "fullfp16" | "fhm" => {
                        f.neon = true;
                        f.fp16 = true;
                    }
                    "crc" => f.crc = true,
                    "sha2" | "sha3" => {
                        f.neon = true;
                        f.sha2 = true;
                    }
                    "rcpc" | "rcpc2" => f.rcpc = true,
                    "v8.1a" | "v8.2a" => {
                        f.neon = true;
                        f.crc = true;
                        f.lse = true;
                    }
                    "v8.3a" => {
                        f.neon = true;
                        f.crc = true;
                        f.lse = true;
                        f.rcpc = true;
                    }
                    "v8.4a" | "v8.5a" | "v8.6a" | "v8.7a" | "v9a" => {
                        f.neon = true;
                        f.crc = true;
                        f.lse = true;
                        f.rcpc = true;
                        f.dotprod = true;
                    }
                    _ => {}
                }
            }
            CpuFeatures::AArch64(f)
        }
        Arch::X86_64 => {
            let mut f = X86_64Features::default();
            for raw in features {
                if let Some(neg) = raw.strip_prefix('-') {
                    match neg {
                        "sse3" => {
                            f.sse3 = false;
                            f.ssse3 = false;
                            f.sse41 = false;
                            f.sse42 = false;
                            clear_avx_dependents(&mut f);
                        }
                        "ssse3" => {
                            f.ssse3 = false;
                            f.sse41 = false;
                            f.sse42 = false;
                            clear_avx_dependents(&mut f);
                        }
                        "sse4.1" | "sse41" => {
                            f.sse41 = false;
                            f.sse42 = false;
                            clear_avx_dependents(&mut f);
                        }
                        "sse4.2" | "sse42" => {
                            f.sse42 = false;
                            clear_avx_dependents(&mut f);
                        }
                        "popcnt" => f.popcnt = false,
                        "bmi1" => f.bmi1 = false,
                        "bmi2" => f.bmi2 = false,
                        "lzcnt" => f.lzcnt = false,
                        "f16c" => f.f16c = false,
                        "xsave" | "xsaveopt" | "xsavec" | "xsaves" | "xgetbv" => {
                            f.xsave_xgetbv = false;
                            clear_avx_dependents(&mut f);
                        }
                        "avx" => clear_avx_dependents(&mut f),
                        "avx2" => {
                            f.avx2 = false;
                            clear_avx512_dependents(&mut f);
                        }
                        "fma" => f.fma = false,
                        "avx512f" => clear_avx512_dependents(&mut f),
                        "avx512bw" => f.avx512bw = false,
                        "avx512dq" => f.avx512dq = false,
                        "avx512vl" => f.avx512vl = false,
                        "avx512vbmi" => f.avx512vbmi = false,
                        "avx512vpopcntdq" => f.avx512vpopcntdq = false,
                        _ => {}
                    }
                    continue;
                }
                let name = raw.strip_prefix('+').unwrap_or(raw);
                match name {
                    "sse3" => f.sse3 = true,
                    "ssse3" => {
                        f.sse3 = true;
                        f.ssse3 = true;
                    }
                    "sse4.1" | "sse41" => {
                        f.sse3 = true;
                        f.ssse3 = true;
                        f.sse41 = true;
                    }
                    "sse4.2" | "sse42" => {
                        f.sse3 = true;
                        f.ssse3 = true;
                        f.sse41 = true;
                        f.sse42 = true;
                    }
                    "popcnt" => f.popcnt = true,
                    "bmi1" => f.bmi1 = true,
                    "bmi2" => f.bmi2 = true,
                    "lzcnt" => f.lzcnt = true,
                    "f16c" => f.f16c = true,
                    "avx" => {
                        enable_avx_prereqs(&mut f);
                    }
                    "avx2" => {
                        enable_avx_prereqs(&mut f);
                        f.avx2 = true;
                    }
                    "fma" => {
                        enable_avx_prereqs(&mut f);
                        f.fma = true;
                    }
                    "avx512f" => {
                        enable_avx512_prereqs(&mut f);
                    }
                    "avx512bw" => {
                        enable_avx512_prereqs(&mut f);
                        f.avx512bw = true;
                    }
                    "avx512dq" => {
                        enable_avx512_prereqs(&mut f);
                        f.avx512dq = true;
                    }
                    "avx512vl" => {
                        enable_avx512_prereqs(&mut f);
                        f.avx512vl = true;
                    }
                    "avx512vbmi" => {
                        enable_avx512_prereqs(&mut f);
                        f.avx512vbmi = true;
                    }
                    "avx512vpopcntdq" => {
                        enable_avx512_prereqs(&mut f);
                        f.avx512vpopcntdq = true;
                    }
                    "xsave" | "xsaveopt" | "xsavec" | "xsaves" | "xgetbv" => {
                        f.xsave_xgetbv = true;
                    }
                    _ => {}
                }
            }
            CpuFeatures::X86_64(f)
        }
    }
}

fn enable_avx_prereqs(f: &mut X86_64Features) {
    f.sse3 = true;
    f.ssse3 = true;
    f.sse41 = true;
    f.sse42 = true;
    f.avx = true;
    f.xsave_xgetbv = true;
}

fn enable_avx512_prereqs(f: &mut X86_64Features) {
    enable_avx_prereqs(f);
    f.avx2 = true;
    f.fma = true;
    f.avx512f = true;
}

fn clear_avx_dependents(f: &mut X86_64Features) {
    f.avx = false;
    f.avx2 = false;
    f.fma = false;
    f.f16c = false;
    clear_avx512_dependents(f);
}

fn clear_avx512_dependents(f: &mut X86_64Features) {
    f.avx512f = false;
    f.avx512bw = false;
    f.avx512dq = false;
    f.avx512vl = false;
    f.avx512vbmi = false;
    f.avx512vpopcntdq = false;
}

/// Computes effective function [`CpuFeatures`] from the session's enabled target
/// features (falling back to `target.features` when `internal_target_features` is
/// empty) unioned with per-function `#[target_feature]` attributes.
pub fn effective_fn_features(
    target: &TargetSpec,
    sess: &Session,
    fn_attrs: Option<&CodegenFnAttrs>,
) -> CpuFeatures {
    let mut merged = if !sess.internal_target_features.is_empty() {
        cpu_features_from_symbols(
            target.arch,
            sess.internal_target_features.iter().map(Symbol::as_str),
        )
    } else {
        target.features
    };
    if let Some(attrs) = fn_attrs {
        let attr_feats = cpu_features_from_symbols(
            target.arch,
            attrs.target_features.iter().map(|tf| tf.name.as_str()),
        );
        merged = merged
            .union(&attr_feats)
            .expect("same-arch instance target_feature attributes");
    }
    merged
}

/// Checks whether a rustc feature name is enabled in the architectural target baseline
/// (before `-C target-cpu` expansion and `-C target-feature` overrides).
pub fn target_base_has_feature(target: &Target, feature: &str) -> bool {
    let spec = target_spec_from_rustc(target);
    match (spec.arch, feature) {
        (Arch::AArch64, "neon" | "fp-armv8") => true,
        (Arch::X86_64, "sse" | "sse2" | "fxsr" | "x87") => true,
        _ => {
            // Also honor features explicitly listed in `target.options.features` with `+`.
            target
                .options
                .features
                .split(',')
                .any(|item| item.trim().strip_prefix('+') == Some(feature))
        }
    }
}

/// Translates `rustc` [`RustcLinkage`] to [`wz_ir::Linkage`].
pub fn linkage_from_rustc(linkage: RustcLinkage) -> Linkage {
    match linkage {
        RustcLinkage::External => Linkage::External,
        RustcLinkage::Internal => Linkage::Internal,
        RustcLinkage::AvailableExternally => Linkage::AvailableExternally,
        RustcLinkage::LinkOnceAny => Linkage::LinkOnceAny,
        RustcLinkage::LinkOnceODR => Linkage::LinkOnceOdr,
        RustcLinkage::WeakAny => Linkage::WeakAny,
        RustcLinkage::WeakODR => Linkage::WeakOdr,
        RustcLinkage::ExternalWeak => Linkage::WeakAny,
    }
}

/// Translates `rustc` [`RustcVisibility`] to [`wz_ir::Visibility`].
pub fn visibility_from_rustc(vis: RustcVisibility) -> Visibility {
    match vis {
        RustcVisibility::Default => Visibility::Default,
        RustcVisibility::Hidden => Visibility::Hidden,
        RustcVisibility::Protected => Visibility::Protected,
    }
}

/// Translates `rustc` [`AtomicOrdering`] to [`wz_ir::AtomicOrder`].
pub fn atomic_order_from_rustc(order: AtomicOrdering) -> AtomicOrder {
    match order {
        AtomicOrdering::Relaxed => AtomicOrder::Relaxed,
        AtomicOrdering::Acquire => AtomicOrder::Acquire,
        AtomicOrdering::Release => AtomicOrder::Release,
        AtomicOrdering::AcqRel => AtomicOrder::AcqRel,
        AtomicOrdering::SeqCst => AtomicOrder::SeqCst,
    }
}

/// Translates `rustc_codegen_ssa` [`IntPredicate`] to [`wz_ir::ICmpPred`].
pub fn icmp_pred_from_rustc(pred: IntPredicate) -> ICmpPred {
    match pred {
        IntPredicate::IntEQ => ICmpPred::Eq,
        IntPredicate::IntNE => ICmpPred::Ne,
        IntPredicate::IntUGT => ICmpPred::Ugt,
        IntPredicate::IntUGE => ICmpPred::Uge,
        IntPredicate::IntULT => ICmpPred::Ult,
        IntPredicate::IntULE => ICmpPred::Ule,
        IntPredicate::IntSGT => ICmpPred::Sgt,
        IntPredicate::IntSGE => ICmpPred::Sge,
        IntPredicate::IntSLT => ICmpPred::Slt,
        IntPredicate::IntSLE => ICmpPred::Sle,
    }
}

/// Translates `rustc_codegen_ssa` [`RealPredicate`] to an optional [`wz_ir::FCmpPred`]
/// (`None` for constant `RealPredicateFalse` / `RealPredicateTrue`).
pub fn fcmp_pred_from_rustc(pred: RealPredicate) -> Result<FCmpPred, bool> {
    match pred {
        RealPredicate::RealPredicateFalse => Err(false),
        RealPredicate::RealPredicateTrue => Err(true),
        RealPredicate::RealOEQ => Ok(FCmpPred::Oeq),
        RealPredicate::RealOGT => Ok(FCmpPred::Ogt),
        RealPredicate::RealOGE => Ok(FCmpPred::Oge),
        RealPredicate::RealOLT => Ok(FCmpPred::Olt),
        RealPredicate::RealOLE => Ok(FCmpPred::Ole),
        RealPredicate::RealONE => Ok(FCmpPred::One),
        RealPredicate::RealORD => Ok(FCmpPred::Ord),
        RealPredicate::RealUNO => Ok(FCmpPred::Uno),
        RealPredicate::RealUEQ => Ok(FCmpPred::Ueq),
        RealPredicate::RealUGT => Ok(FCmpPred::Ugt),
        RealPredicate::RealUGE => Ok(FCmpPred::Uge),
        RealPredicate::RealULT => Ok(FCmpPred::Ult),
        RealPredicate::RealULE => Ok(FCmpPred::Ule),
        RealPredicate::RealUNE => Ok(FCmpPred::Une),
    }
}

/// Translates `rustc_codegen_ssa` [`AtomicRmwBinOp`] to [`wz_ir::AtomicRmwOp`].
pub fn atomic_rmw_op_from_rustc(op: AtomicRmwBinOp) -> AtomicRmwOp {
    match op {
        AtomicRmwBinOp::AtomicXchg => AtomicRmwOp::Xchg,
        AtomicRmwBinOp::AtomicAdd => AtomicRmwOp::Add,
        AtomicRmwBinOp::AtomicSub => AtomicRmwOp::Sub,
        AtomicRmwBinOp::AtomicAnd => AtomicRmwOp::And,
        AtomicRmwBinOp::AtomicNand => AtomicRmwOp::Nand,
        AtomicRmwBinOp::AtomicOr => AtomicRmwOp::Or,
        AtomicRmwBinOp::AtomicXor => AtomicRmwOp::Xor,
        AtomicRmwBinOp::AtomicMax => AtomicRmwOp::Max,
        AtomicRmwBinOp::AtomicMin => AtomicRmwOp::Min,
        AtomicRmwBinOp::AtomicUMax => AtomicRmwOp::UMax,
        AtomicRmwBinOp::AtomicUMin => AtomicRmwOp::UMin,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_features_from_symbols_aarch64_negative_overrides_and_implications() {
        let CpuFeatures::AArch64(generic) = cpu_features_from_symbols(Arch::AArch64, ["neon"])
        else {
            panic!("expected AArch64 features");
        };
        assert!(generic.neon);
        assert!(
            !generic.dotprod
                && !generic.lse
                && !generic.fp16
                && !generic.crc
                && !generic.sha2
                && !generic.rcpc
        );

        let CpuFeatures::AArch64(disabled) = cpu_features_from_symbols(
            Arch::AArch64,
            [
                "+neon", "+lse", "+dotprod", "+fp16", "+crc", "+sha2", "+rcpc", "-lse", "-dotprod",
                "-rcpc",
            ],
        ) else {
            panic!("expected AArch64 features");
        };
        assert!(disabled.neon && disabled.fp16 && disabled.crc && disabled.sha2);
        assert!(!disabled.lse && !disabled.dotprod && !disabled.rcpc);

        // Disabling `neon` clears NEON-dependent features (`dotprod`, `fp16`, `sha2`)
        // while keeping scalar extensions (`lse`, `crc`, `rcpc`).
        let CpuFeatures::AArch64(no_neon) = cpu_features_from_symbols(
            Arch::AArch64,
            [
                "+neon", "+lse", "+dotprod", "+fp16", "+crc", "+sha2", "+rcpc", "-neon",
            ],
        ) else {
            panic!("expected AArch64 features");
        };
        assert!(!no_neon.neon && !no_neon.dotprod && !no_neon.fp16 && !no_neon.sha2);
        assert!(no_neon.lse && no_neon.crc && no_neon.rcpc);

        // Negative-then-positive ordering obeys strict left-to-right semantics.
        let CpuFeatures::AArch64(re_enabled) =
            cpu_features_from_symbols(Arch::AArch64, ["-neon", "+sha3", "+fhm", "+rcpc2"])
        else {
            panic!("expected AArch64 features");
        };
        assert!(re_enabled.neon && re_enabled.sha2 && re_enabled.fp16 && re_enabled.rcpc);
        assert!(!re_enabled.lse && !re_enabled.dotprod && !re_enabled.crc);

        let CpuFeatures::AArch64(v84) =
            cpu_features_from_symbols(Arch::AArch64, ["+v8.4a", "-dotprod"])
        else {
            panic!("expected AArch64 features");
        };
        assert!(v84.neon && v84.crc && v84.lse && v84.rcpc && !v84.dotprod);
    }
}
