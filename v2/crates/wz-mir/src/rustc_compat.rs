//! Toolchain-isolated compatibility layer for `rustc 1.102.0-nightly (8eb778d04 2026-11-12)`.
//!
//! All `rustc_*` enum translations into `wz-target` and `wz-ir` live here so
//! future nightly bumps touch a single boundary.

use std::path::PathBuf;

use rustc_abi::{Align, CanonAbi, X86Call};
use rustc_attr_ir::Linkage as RustcLinkage;
use rustc_codegen_ssa::common::{AtomicRmwBinOp, IntPredicate, RealPredicate};
use rustc_codegen_ssa::{CompiledModule, ModuleKind};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrs;
use rustc_middle::mono::Visibility as RustcVisibility;
use rustc_middle::ty::{self, AtomicOrdering, TyCtxt};
use rustc_session::Session;
use rustc_session::config::OptLevel as RustcOptLevel;
use rustc_span::Symbol;
#[cfg(wz_has_rustc_structures)]
pub use rustc_structures::CrateType;
#[cfg(not(wz_has_rustc_structures))]
pub use rustc_session::config::CrateType;
#[cfg(wz_has_codegen_backend_init)]
pub type BackendInitSession = rustc_session::EarlySession;
#[cfg(not(wz_has_codegen_backend_init))]
pub type BackendInitSession = rustc_session::Session;
#[cfg(wz_has_borrowed_incr_comp)]
pub type ThinLtoIncrCompSession = rustc_session::BorrowedIncrCompSession;
#[cfg(not(wz_has_borrowed_incr_comp))]
pub type ThinLtoIncrCompSession = rustc_session::IncrCompSession;
use rustc_target::spec::{Arch as RustcArch, Env as RustcEnv, Os as RustcOs, Target};
use wz_ir::{AtomicOrder, AtomicRmwOp, FCmpPred, ICmpPred, Linkage, Visibility};
use wz_target::{
    Abi, Arch, Arm64Features, CallingConv, CpuFeatures, OptLevel, Os, TargetSpec, WasmFeatures,
    X86_64Features,
};

/// 4-byte alignment constant portable across `rustc 1.99..1.102+` (`Align::FOUR` was added in 1.101).
pub const ALIGN_4: Align = match Align::from_bytes(4) {
    Ok(a) => a,
    Err(_) => panic!("4 is a valid alignment"),
};

/// Normalizes `layout.align` (`Align` on 1.101+, `AbiAlign` on 1.99–1.100) to `Align`.
#[cfg(wz_rustc_1_101_plus)]
#[inline]
pub const fn layout_align(align: Align) -> Align {
    align
}

/// Normalizes `layout.align` (`AbiAlign` on 1.99–1.100) to `Align`.
#[cfg(not(wz_rustc_1_101_plus))]
#[inline]
pub const fn layout_align(align: rustc_abi::AbiAlign) -> Align {
    align.abi
}

/// Extracts a scalar leaf integer from a `ty::Const` across `1.99..1.102+`.
pub fn const_try_to_leaf<'tcx>(c: ty::Const<'tcx>) -> Option<ty::ScalarInt> {
    #[cfg(wz_rustc_1_101_plus)]
    {
        c.try_to_value().map(|vt| vt.to_leaf())
    }
    #[cfg(not(wz_rustc_1_101_plus))]
    {
        match c.kind() {
            ty::ConstKind::Value(v) => v.try_to_leaf(),
            _ => None,
        }
    }
}

/// Extracts a branch slice from a `ty::Const` across `1.99..1.102+`.
pub fn const_to_branch<'tcx>(c: ty::Const<'tcx>) -> &'tcx [ty::Const<'tcx>] {
    #[cfg(wz_rustc_1_101_plus)]
    {
        c.to_branch()
    }
    #[cfg(not(wz_rustc_1_101_plus))]
    {
        match c.kind() {
            ty::ConstKind::Value(v) => v.to_branch(),
            other => panic!("expected ConstKind::Value for to_branch, got {other:?}"),
        }
    }
}

/// Extracts a `Vec<u32>` from a const-generic array/valtree across `1.99..1.102+`.
pub fn const_try_to_u32_branch<'tcx>(c: ty::Const<'tcx>) -> Option<Vec<u32>> {
    #[cfg(wz_rustc_1_101_plus)]
    {
        let valtree = c.try_to_value()?;
        let branch = valtree.to_branch();
        Some(branch.iter().map(|leaf| leaf.to_leaf().to_u32()).collect())
    }
    #[cfg(not(wz_rustc_1_101_plus))]
    {
        match c.kind() {
            ty::ConstKind::Value(v) => {
                let branch = v.try_to_branch()?;
                let mut out = Vec::with_capacity(branch.len());
                for elem in branch {
                    let leaf = const_try_to_leaf(*elem)?;
                    out.push(leaf.to_u32());
                }
                Some(out)
            }
            _ => None,
        }
    }
}

/// Extracts a `usize` value from a `ty::Const` across `1.99..1.102+`.
pub fn const_try_to_target_usize<'tcx>(c: ty::Const<'tcx>, tcx: TyCtxt<'tcx>) -> Option<u64> {
    #[cfg(wz_rustc_1_101_plus)]
    {
        c.try_to_target_usize(tcx)
    }
    #[cfg(not(wz_rustc_1_101_plus))]
    {
        match c.kind() {
            ty::ConstKind::Value(v) => v.try_to_target_usize(tcx),
            _ => None,
        }
    }
}

/// Constructs a `CompiledModule` across `1.99..1.102+` (1.99 includes `links_from_incr_cache`).
#[allow(clippy::too_many_arguments)]
pub fn make_compiled_module(
    name: String,
    kind: ModuleKind,
    object: Option<PathBuf>,
    dwarf_object: Option<PathBuf>,
    bytecode: Option<PathBuf>,
    assembly: Option<PathBuf>,
    llvm_ir: Option<PathBuf>,
) -> CompiledModule {
    CompiledModule {
        name,
        kind,
        object,
        dwarf_object,
        bytecode,
        assembly,
        llvm_ir,
        global_asm_object: None,
        #[cfg(wz_rustc_1_99)]
        links_from_incr_cache: Vec::new(),
    }
}

/// Returns the recommended codegen worker stack size across `1.99..1.102+`.
pub fn recommended_stack_size(sess: &Session) -> usize {
    #[cfg(wz_rustc_1_101_plus)]
    {
        sess.opts.recommended_stack_size
    }
    #[cfg(not(wz_rustc_1_101_plus))]
    {
        let _ = sess;
        8 * 1024 * 1024
    }
}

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

/// Invokes `<WzCodegenBackend as WriteBackendMethods>::target_machine_factory`
/// across the supported two-, three- and four-argument signatures.
pub(crate) fn invoke_target_machine_factory(
    backend: &crate::driver::WzCodegenBackend,
    sess: &Session,
) -> rustc_codegen_ssa::back::write::TargetMachineFactoryFn<crate::driver::WzCodegenBackend> {
    use rustc_codegen_ssa::traits::WriteBackendMethods;
    #[cfg(wz_rustc_1_102_plus)]
    {
        <crate::driver::WzCodegenBackend as WriteBackendMethods>::target_machine_factory(
            backend, sess,
        )
    }
    #[cfg(any(wz_rustc_1_100, wz_rustc_1_101))]
    {
        <crate::driver::WzCodegenBackend as WriteBackendMethods>::target_machine_factory(
            backend,
            sess,
            sess.opts.optimize,
        )
    }
    #[cfg(wz_rustc_1_99)]
    {
        <crate::driver::WzCodegenBackend as WriteBackendMethods>::target_machine_factory(
            backend,
            sess,
            sess.opts.optimize,
            &[],
        )
    }
}

/// Translates a `rustc` [`Target`] into the authoritative [`wz_target::TargetSpec`].
pub fn target_spec_from_rustc(target: &Target) -> TargetSpec {
    let arch = match target.arch {
        RustcArch::AArch64 => Arch::AArch64,
        RustcArch::X86_64 => Arch::X86_64,
        RustcArch::Wasm32 => Arch::Wasm32,
        _ => {
            if target.pointer_width == 32 && target.llvm_target.starts_with("wasm32") {
                Arch::Wasm32
            } else if target.pointer_width == 64 && target.llvm_target.starts_with("aarch64") {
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
        RustcOs::Wasi => Os::Wasi,
        RustcOs::Unknown if arch == Arch::Wasm32 => Os::Unknown,
        _ => {
            if arch == Arch::Wasm32 {
                Os::Unknown
            } else {
                Os::Linux
            }
        }
    };
    let abi = match os {
        Os::MacOs | Os::Unknown => Abi::Default,
        Os::Windows => match target.env {
            RustcEnv::Gnu => Abi::Gnu,
            _ => Abi::Msvc,
        },
        Os::Wasi => Abi::WasiP1,
        Os::Linux => match target.env {
            _ if matches!(target.os, RustcOs::Android | RustcOs::Fuchsia) => Abi::Android,
            RustcEnv::Ohos => Abi::Android,
            RustcEnv::Musl => Abi::Musl,
            _ => Abi::Gnu,
        },
    };
    TargetSpec::from_parts(arch, os, abi)
        .unwrap_or_else(|_| TargetSpec::from_parts(Arch::AArch64, Os::MacOs, Abi::Default).unwrap())
}

/// Reserves `x18` on a Linux target when the session asks for it (`-Zfixed-x18`).
pub fn honor_fixed_x18(mut spec: TargetSpec, sess: &Session) -> TargetSpec {
    let asked = sess.opts.unstable_opts.fixed_x18
        || sess.internal_target_features.iter().any(|f| f.as_str() == "reserve-x18");
    if asked && spec.arch == Arch::AArch64 && spec.os == Os::Linux {
        spec.abi = Abi::Android;
    }
    spec
}

/// Convenience helper extracting [`TargetSpec`] from a `rustc` [`Session`].
pub fn target_spec_from_sess(sess: &Session) -> TargetSpec {
    let mut spec = honor_fixed_x18(target_spec_from_rustc(&sess.target), sess);
    if !sess.internal_target_features.is_empty() {
        spec.features = cpu_features_from_symbols(
            spec.arch,
            sess.internal_target_features.iter().map(Symbol::as_str),
        );
    }
    spec
}

/// Parses a `wz_target::TargetSpec` from an architecture string, platform hints,
/// and optional target triple (used in worker paths that only have
/// [`rustc_codegen_ssa::back::write::CodegenContext`]).
pub fn target_spec_from_cgcx(
    arch_name: &str,
    is_like_darwin: bool,
    is_pe_coff: bool,
    target_triple: Option<&str>,
) -> TargetSpec {
    let arch = match arch_name {
        "aarch64" | "arm64" => Arch::AArch64,
        "wasm32" => Arch::Wasm32,
        _ => Arch::X86_64,
    };
    let has_env = |predicate: fn(&str) -> bool| {
        target_triple.is_some_and(|triple| triple.split('-').any(predicate))
    };
    let (os, abi) = if arch == Arch::Wasm32 {
        if has_env(|p| {
            p.as_bytes()
                .get(..4)
                .is_some_and(|b| b.eq_ignore_ascii_case(b"wasi"))
        }) {
            (Os::Wasi, Abi::WasiP1)
        } else {
            (Os::Unknown, Abi::Default)
        }
    } else if is_like_darwin {
        (Os::MacOs, Abi::Default)
    } else if is_pe_coff {
        if has_env(|p| p.eq_ignore_ascii_case("gnu") || p.eq_ignore_ascii_case("gnullvm")) {
            (Os::Windows, Abi::Gnu)
        } else {
            (Os::Windows, Abi::Msvc)
        }
    } else if has_env(|p| ["android", "fuchsia", "ohos"].iter().any(|e| p.eq_ignore_ascii_case(e))) {
        (Os::Linux, Abi::Android)
    } else if has_env(|p| {
        p.as_bytes()
            .get(..4)
            .is_some_and(|b| b.eq_ignore_ascii_case(b"musl"))
    }) {
        (Os::Linux, Abi::Musl)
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

/// Translates a per-function `#[optimize(speed|size|none)]` attribute against `sess_opt`.
pub fn opt_level_from_attr(
    sess_opt: OptLevel,
    attr: rustc_attr_ir::OptimizeAttr,
) -> OptLevel {
    match attr {
        rustc_attr_ir::OptimizeAttr::Default => sess_opt,
        rustc_attr_ir::OptimizeAttr::Speed => OptLevel::Aggressive,
        rustc_attr_ir::OptimizeAttr::Size => OptLevel::Size,
        rustc_attr_ir::OptimizeAttr::DoNotOptimize => OptLevel::None,
    }
}

/// Computes the effective per-function [`OptLevel`] by overlaying `#[optimize(...)]`
/// from `fn_attrs` onto the session optimization level `sess_opt`.
pub fn effective_fn_opt_level(
    sess_opt: OptLevel,
    fn_attrs: Option<&CodegenFnAttrs>,
) -> OptLevel {
    match fn_attrs {
        Some(attrs) => opt_level_from_attr(sess_opt, attrs.optimize),
        None => sess_opt,
    }
}

/// Maps a `rustc_abi::CanonAbi` to the authoritative [`wz_target::CallingConv`].
///
/// Note: `rustc_target::spec::AbiMap` canonicalizes `extern "efiapi"` before
/// reaching `CanonAbi` (`CanonAbi::X86(X86Call::Win64)` on `x86_64`,
/// `CanonAbi::C` on `aarch64`), so `CanonAbi` has no separate `EfiApi` variant.
pub fn calling_conv_from_canon_abi(conv: CanonAbi, target: &TargetSpec) -> CallingConv {
    match conv {
        CanonAbi::C => target.default_c_call_conv(),
        CanonAbi::Rust => CallingConv::Rust,
        CanonAbi::RustCold if target.arch == Arch::Wasm32 => CallingConv::Cold,
        CanonAbi::RustCold => CallingConv::PreserveMost,
        CanonAbi::RustTail => CallingConv::Tail,
        CanonAbi::RustPreserveNone if target.arch == Arch::Wasm32 => target.default_c_call_conv(),
        CanonAbi::RustPreserveNone => CallingConv::PreserveNone,
        CanonAbi::Custom => CallingConv::Naked,
        CanonAbi::X86(X86Call::SysV64) => CallingConv::SysV64,
        CanonAbi::X86(X86Call::Win64) => CallingConv::Win64,
        CanonAbi::X86(X86Call::Vectorcall) => CallingConv::Vectorcall,
        CanonAbi::X86(X86Call::Stdcall | X86Call::Fastcall | X86Call::Thiscall) => {
            if target.os == Os::Windows {
                CallingConv::Win64
            } else {
                target.default_c_call_conv()
            }
        }
        CanonAbi::Interrupt(_) => CallingConv::PreserveAll,
        CanonAbi::Arm(_) | CanonAbi::Swift | CanonAbi::GpuKernel => target.default_c_call_conv(),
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
                        "lse2" => f.lse2 = false,
                        "fp16" | "fullfp16" => f.fp16 = false,
                        "crc" => f.crc = false,
                        "sha2" => f.sha2 = false,
                        "rcpc" => f.rcpc = false,
                        "sve" => {
                            f.sve = false;
                            f.sve2 = false;
                            f.f32mm = false;
                            f.f64mm = false;
                            f.sve2_aes = false;
                            f.sve2_sm4 = false;
                            f.sve2_sha3 = false;
                            f.sve2_bitperm = false;
                        }
                        "sve2" => {
                            f.sve2 = false;
                            f.sve2_aes = false;
                            f.sve2_sm4 = false;
                            f.sve2_sha3 = false;
                            f.sve2_bitperm = false;
                        }
                        "f32mm" => f.f32mm = false,
                        "f64mm" => f.f64mm = false,
                        "i8mm" => f.i8mm = false,
                        "sve2-aes" | "sve2_aes" => f.sve2_aes = false,
                        "sve2-sm4" | "sve2_sm4" => f.sve2_sm4 = false,
                        "sve2-sha3" | "sve2_sha3" => f.sve2_sha3 = false,
                        "sve2-bitperm" | "sve2_bitperm" => f.sve2_bitperm = false,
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
                    "lse2" => f.lse2 = true,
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
                    "sve" => {
                        f.neon = true;
                        f.fp16 = true;
                        f.sve = true;
                    }
                    "sve2" => {
                        f.neon = true;
                        f.fp16 = true;
                        f.sve = true;
                        f.sve2 = true;
                    }
                    "f32mm" => {
                        f.neon = true;
                        f.fp16 = true;
                        f.sve = true;
                        f.f32mm = true;
                    }
                    "f64mm" => {
                        f.neon = true;
                        f.fp16 = true;
                        f.sve = true;
                        f.f64mm = true;
                    }
                    "i8mm" => {
                        f.neon = true;
                        f.i8mm = true;
                    }
                    "sve2-aes" | "sve2_aes" => {
                        f.neon = true;
                        f.fp16 = true;
                        f.sve = true;
                        f.sve2 = true;
                        f.sve2_aes = true;
                    }
                    "sve2-sm4" | "sve2_sm4" => {
                        f.neon = true;
                        f.fp16 = true;
                        f.sve = true;
                        f.sve2 = true;
                        f.sve2_sm4 = true;
                    }
                    "sve2-sha3" | "sve2_sha3" => {
                        f.neon = true;
                        f.fp16 = true;
                        f.sve = true;
                        f.sve2 = true;
                        f.sve2_sha3 = true;
                    }
                    "sve2-bitperm" | "sve2_bitperm" => {
                        f.neon = true;
                        f.fp16 = true;
                        f.sve = true;
                        f.sve2 = true;
                        f.sve2_bitperm = true;
                    }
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
                    "v8.4a" | "v8.5a" | "v8.6a" | "v8.7a" => {
                        f.neon = true;
                        f.crc = true;
                        f.lse = true;
                        f.lse2 = true;
                        f.rcpc = true;
                        f.dotprod = true;
                    }
                    "v9a" | "v9.1a" | "v9.2a" => {
                        f.lse2 = true;
                        f.neon = true;
                        f.fp16 = true;
                        f.crc = true;
                        f.lse = true;
                        f.rcpc = true;
                        f.dotprod = true;
                        f.sve = true;
                        f.sve2 = true;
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
                        "cmpxchg16b" | "cx16" => f.cx16 = false,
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
                            f.avx_vnni = false;
                            f.avx_ifma = false;
                            clear_avx512_dependents(&mut f);
                        }
                        "avxvnni" | "avx_vnni" => f.avx_vnni = false,
                        "avxifma" | "avx_ifma" => f.avx_ifma = false,
                        "fma" => f.fma = false,
                        "avx512f" => clear_avx512_dependents(&mut f),
                        "avx512bw" => f.avx512bw = false,
                        "avx512dq" => f.avx512dq = false,
                        "avx512vl" => f.avx512vl = false,
                        "avx512vbmi" => f.avx512vbmi = false,
                        "avx512vbmi2" => f.avx512_vbmi2 = false,
                        "avx512vnni" => f.avx512_vnni = false,
                        "avx512ifma" => f.avx512_ifma = false,
                        "avx512bf16" => f.avx512_bf16 = false,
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
                    "cmpxchg16b" | "cx16" => f.cx16 = true,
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
                    "avxvnni" | "avx_vnni" => {
                        enable_avx_prereqs(&mut f);
                        f.avx2 = true;
                        f.avx_vnni = true;
                    }
                    "avxifma" | "avx_ifma" => {
                        enable_avx_prereqs(&mut f);
                        f.avx2 = true;
                        f.avx_ifma = true;
                    }
                    "avxvnniint8" | "avxvnniint16" | "avxneconvert" => {
                        enable_avx_prereqs(&mut f);
                        f.avx2 = true;
                    }
                    "fma" => {
                        enable_avx_prereqs(&mut f);
                        f.fma = true;
                    }
                    "avx512f" | "avx512cd" | "avx512vp2intersect" => {
                        enable_avx512_prereqs(&mut f);
                    }
                    "avx512ifma" => {
                        enable_avx512_prereqs(&mut f);
                        f.avx512_ifma = true;
                    }
                    "avx512bw" | "avx512bitalg" => {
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
                        f.avx512bw = true;
                        f.avx512vbmi = true;
                    }
                    "avx512vbmi2" => {
                        enable_avx512_prereqs(&mut f);
                        f.avx512bw = true;
                        f.avx512_vbmi2 = true;
                    }
                    "avx512vnni" => {
                        enable_avx512_prereqs(&mut f);
                        f.avx512_vnni = true;
                    }
                    "avx512bf16" => {
                        enable_avx512_prereqs(&mut f);
                        f.avx512bw = true;
                        f.avx512_bf16 = true;
                    }
                    "avx512vpopcntdq" => {
                        enable_avx512_prereqs(&mut f);
                        f.avx512vpopcntdq = true;
                    }
                    "avx512fp16" | "amx-avx512" => {
                        enable_avx512_prereqs(&mut f);
                        f.avx512bw = true;
                        f.avx512dq = true;
                        f.avx512vl = true;
                        f.f16c = true;
                    }
                    "avx10.1" | "avx10.2" => {
                        enable_avx512_prereqs(&mut f);
                        f.avx512bw = true;
                        f.avx512dq = true;
                        f.avx512vl = true;
                        f.avx512vbmi = true;
                        f.avx512_vbmi2 = true;
                        f.avx512_vnni = true;
                        f.avx512_ifma = true;
                        f.avx512_bf16 = true;
                        f.avx512vpopcntdq = true;
                        f.f16c = true;
                    }
                    "xsave" | "xsaveopt" | "xsavec" | "xsaves" | "xgetbv" | "amx-tile"
                    | "amx-bf16" | "amx-int8" | "amx-fp16" | "amx-complex" | "amx-fp8"
                    | "amx-movrs" => {
                        f.xsave_xgetbv = true;
                    }
                    _ => {}
                }
            }
            CpuFeatures::X86_64(f)
        }
        Arch::Wasm32 => {
            let mut f = WasmFeatures::baseline();
            for raw in features {
                if let Some(neg) = raw.strip_prefix('-') {
                    match neg {
                        "simd128" => {
                            f.simd128 = false;
                            f.relaxed_simd = false;
                        }
                        "bulk-memory" | "bulk_memory" => f.bulk_memory = false,
                        "sign-ext" | "sign_ext" => f.sign_ext = false,
                        "nontrapping-fptoint" | "nontrapping_fptoint" => {
                            f.nontrapping_fptoint = false
                        }
                        "mutable-globals" | "mutable_globals" => f.mutable_globals = false,
                        "multivalue" => f.multivalue = false,
                        "reference-types" | "reference_types" => f.reference_types = false,
                        "tail-call" | "tail_call" => f.tail_call = false,
                        "relaxed-simd" | "relaxed_simd" => f.relaxed_simd = false,
                        "atomics" => f.atomics = false,
                        "exception-handling" | "exception_handling" => {
                            f.exception_handling = false
                        }
                        _ => {}
                    }
                    continue;
                }
                let name = raw.strip_prefix('+').unwrap_or(raw);
                match name {
                    "simd128" => f.simd128 = true,
                    "bulk-memory" | "bulk_memory" => f.bulk_memory = true,
                    "sign-ext" | "sign_ext" => f.sign_ext = true,
                    "nontrapping-fptoint" | "nontrapping_fptoint" => f.nontrapping_fptoint = true,
                    "mutable-globals" | "mutable_globals" => f.mutable_globals = true,
                    "multivalue" => f.multivalue = true,
                    "reference-types" | "reference_types" => f.reference_types = true,
                    "tail-call" | "tail_call" => f.tail_call = true,
                    "relaxed-simd" | "relaxed_simd" => {
                        f.simd128 = true;
                        f.relaxed_simd = true;
                    }
                    "atomics" => f.atomics = true,
                    "exception-handling" | "exception_handling" => f.exception_handling = true,
                    _ => {}
                }
            }
            CpuFeatures::Wasm32(f)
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
    f.avx_vnni = false;
    f.avx_ifma = false;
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
    f.avx512_vbmi2 = false;
    f.avx512_vnni = false;
    f.avx512_ifma = false;
    f.avx512_bf16 = false;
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
        (
            Arch::Wasm32,
            "mutable-globals" | "sign-ext" | "nontrapping-fptoint" | "bulk-memory" | "multivalue",
        ) => true,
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
        #[cfg(not(wz_rustc_1_101_plus))]
        RustcLinkage::Common => Linkage::Common,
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

/// Returns `true` for standard panic / assert / abort / OOM symbol names whose
/// call blocks should be marked `cold` during MIR lowering.
pub(crate) fn is_cold_or_panic_symbol(name: &str) -> bool {
    if name.contains("panic")
        && (name.contains("panicking")
            || name.contains("panic_bounds_check")
            || name.contains("panic_fmt")
            || name.contains("panic_const")
            || name.contains("panic_nounwind")
            || name.contains("panic_in_cleanup")
            || name.contains("rust_panic")
            || name == "__rust_start_panic")
    {
        return true;
    }
    if name.contains("fail")
        && (name.contains("slice_index_fail")
            || name.contains("slice_end_index_len_fail")
            || name.contains("slice_start_index_len_fail")
            || name.contains("unwrap_failed")
            || name.contains("expect_failed"))
    {
        return true;
    }
    name.contains("begin_unwind")
        || name.contains("capacity_overflow")
        || name.contains("unreachable_default_msg")
        || name.contains("drop_slow")
        || name.contains("handle_alloc_error")
        || ((name.contains("raw_vec") || name.contains("RawVec")) && name.contains("handle_error"))
        || matches!(name, "abort" | "_abort")
}

/// Returns the active working directory of an incremental compilation session across `1.99`–`1.102+`.
#[inline]
pub fn tcx_incr_comp_working_dir(tcx: rustc_middle::ty::TyCtxt<'_>) -> Option<std::path::PathBuf> {
    let incr_sess = tcx.incr_comp_session?;
    #[cfg(wz_rustc_1_100_plus)]
    {
        Some(incr_sess.new_session_directory.to_path_buf())
    }
    #[cfg(not(wz_rustc_1_100_plus))]
    {
        Some(incr_sess.session_directory.to_path_buf())
    }
}

/// Invokes the `rustc_driver` compiler entrypoint across `1.99`–`1.102+`.
#[inline]
pub fn run_rustc_driver_with_callbacks(
    args: &[String],
    callbacks: &mut (dyn rustc_driver::Callbacks + Send),
) {
    #[cfg(wz_rustc_1_101_plus)]
    rustc_driver::compiler_entrypoint(args, callbacks);
    #[cfg(not(wz_rustc_1_101_plus))]
    rustc_driver::run_compiler(args, callbacks);
}

pub fn wasm_import_binding<'tcx>(tcx: TyCtxt<'tcx>, instance: ty::Instance<'tcx>) -> Option<String> {
    let id = instance.def_id();
    if !tcx.sess.target.is_like_wasm || !tcx.is_foreign_item(id) {
        return None;
    }
    let namespace = tcx.wasm_import_module_map(id.krate).get(&id)?;
    let field = tcx.codegen_fn_attrs(id).symbol_name.unwrap_or_else(|| tcx.item_name(id));
    Some(format!("{namespace}\0{field}"))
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

    #[test]
    fn effective_fn_opt_level_translates_optimize_attr_variants() {
        use rustc_attr_ir::OptimizeAttr;
        for sess in [
            OptLevel::None,
            OptLevel::Less,
            OptLevel::Default,
            OptLevel::Aggressive,
            OptLevel::Size,
            OptLevel::MinSize,
        ] {
            assert_eq!(opt_level_from_attr(sess, OptimizeAttr::Default), sess);
            assert_eq!(
                opt_level_from_attr(sess, OptimizeAttr::Speed),
                OptLevel::Aggressive
            );
            assert_eq!(opt_level_from_attr(sess, OptimizeAttr::Size), OptLevel::Size);
            assert_eq!(
                opt_level_from_attr(sess, OptimizeAttr::DoNotOptimize),
                OptLevel::None
            );
            assert_eq!(effective_fn_opt_level(sess, None), sess);
        }
    }

    #[test]
    fn cpu_features_from_symbols_x86_ifma_positive_negative_and_avx10() {
        let CpuFeatures::X86_64(avx_ifma) = cpu_features_from_symbols(Arch::X86_64, ["+avxifma"])
        else {
            panic!("expected x86_64 features");
        };
        assert!(avx_ifma.avx_ifma && avx_ifma.avx2 && !avx_ifma.avx512_ifma && !avx_ifma.avx512f);

        let CpuFeatures::X86_64(evex_ifma) =
            cpu_features_from_symbols(Arch::X86_64, ["+avx512ifma", "+avx512vl"])
        else {
            panic!("expected x86_64 features");
        };
        assert!(evex_ifma.avx512_ifma && evex_ifma.avx512f && evex_ifma.avx512vl && !evex_ifma.avx_ifma);

        let CpuFeatures::X86_64(cleared) = cpu_features_from_symbols(
            Arch::X86_64,
            ["+avx512ifma", "+avxifma", "-avx512f"],
        ) else {
            panic!("expected x86_64 features");
        };
        assert!(!cleared.avx512f && !cleared.avx512_ifma && cleared.avx_ifma);

        let CpuFeatures::X86_64(no_avx) =
            cpu_features_from_symbols(Arch::X86_64, ["+avxifma", "-avx"])
        else {
            panic!("expected x86_64 features");
        };
        assert!(!no_avx.avx && !no_avx.avx_ifma);

        let CpuFeatures::X86_64(avx10) =
            cpu_features_from_symbols(Arch::X86_64, ["+avx10.1", "-avx512ifma"])
        else {
            panic!("expected x86_64 features");
        };
        assert!(avx10.avx512f && avx10.avx512vl && avx10.avx512_vnni && !avx10.avx512_ifma);
    }

    #[test]
    fn cpu_features_from_symbols_x86_cmpxchg16b_positive_negative_and_v2() {
        let CpuFeatures::X86_64(base) = cpu_features_from_symbols(Arch::X86_64, ["sse3"]) else {
            panic!("expected x86_64 features");
        };
        assert!(!base.cx16);

        for sym in ["+cmpxchg16b", "cmpxchg16b", "+cx16", "cx16"] {
            let CpuFeatures::X86_64(enabled) = cpu_features_from_symbols(Arch::X86_64, [sym])
            else {
                panic!("expected x86_64 features");
            };
            assert!(enabled.cx16, "expected cx16=true for {sym}");
        }

        let CpuFeatures::X86_64(disabled) =
            cpu_features_from_symbols(Arch::X86_64, ["+cmpxchg16b", "-cmpxchg16b"])
        else {
            panic!("expected x86_64 features");
        };
        assert!(!disabled.cx16);

        let CpuFeatures::X86_64(disabled_alias) =
            cpu_features_from_symbols(Arch::X86_64, ["+cx16", "-cx16"])
        else {
            panic!("expected x86_64 features");
        };
        assert!(!disabled_alias.cx16);

        let CpuFeatures::X86_64(re_enabled) =
            cpu_features_from_symbols(Arch::X86_64, ["-cmpxchg16b", "+cmpxchg16b"])
        else {
            panic!("expected x86_64 features");
        };
        assert!(re_enabled.cx16);

        for cpu in ["x86-64-v2", "x86-64-v3", "x86-64-v4"] {
            let expanded = crate::driver::expand_x86_64_target_cpu(cpu);
            let CpuFeatures::X86_64(v) =
                cpu_features_from_symbols(Arch::X86_64, expanded.iter().copied())
            else {
                panic!("expected x86_64 features");
            };
            assert!(v.cx16, "expected cx16=true for {cpu}");
        }
    }

    #[test]
    fn target_spec_from_rustc_and_cgcx_preserve_windows_gnu_and_linux_musl_abis() {
        use rustc_target::spec::TargetTuple;

        let win_gnu_x86 =
            target_spec_from_rustc(&Target::expect_builtin(&TargetTuple::from_tuple(
                "x86_64-pc-windows-gnu",
            )));
        assert_eq!((win_gnu_x86.arch, win_gnu_x86.os, win_gnu_x86.abi), (Arch::X86_64, Os::Windows, Abi::Gnu));

        // Builtin x86_64 & ARM64 MinGW/gnullvm targets map to `(Os::Windows, Abi::Gnu)`
        // and route through GCC SEH (`uses_gcc_seh() == true`, `uses_msvc_seh() == false`).
        let win_gnullvm_x86 =
            target_spec_from_rustc(&Target::expect_builtin(&TargetTuple::from_tuple(
                "x86_64-pc-windows-gnullvm",
            )));
        assert_eq!(
            (win_gnullvm_x86.arch, win_gnullvm_x86.os, win_gnullvm_x86.abi),
            (Arch::X86_64, Os::Windows, Abi::Gnu)
        );
        assert!(win_gnu_x86.uses_gcc_seh() && !win_gnu_x86.uses_msvc_seh());
        assert!(win_gnullvm_x86.uses_gcc_seh() && !win_gnullvm_x86.uses_msvc_seh());

        // Builtin ARM64 MinGW target (`aarch64-pc-windows-gnullvm`) uses `Env::Gnu`
        // and `llvm_target = "aarch64-pc-windows-gnu"`.
        let win_gnu_arm =
            target_spec_from_rustc(&Target::expect_builtin(&TargetTuple::from_tuple(
                "aarch64-pc-windows-gnullvm",
            )));
        assert_eq!((win_gnu_arm.arch, win_gnu_arm.os, win_gnu_arm.abi), (Arch::AArch64, Os::Windows, Abi::Gnu));
        assert!(win_gnu_arm.uses_gcc_seh() && !win_gnu_arm.uses_msvc_seh());

        let win_msvc_x86 =
            target_spec_from_rustc(&Target::expect_builtin(&TargetTuple::from_tuple(
                "x86_64-pc-windows-msvc",
            )));
        assert_eq!((win_msvc_x86.arch, win_msvc_x86.os, win_msvc_x86.abi), (Arch::X86_64, Os::Windows, Abi::Msvc));
        assert!(win_msvc_x86.uses_msvc_seh() && !win_msvc_x86.uses_gcc_seh());

        assert!(crate::driver::X86_64Emitter::supports(&win_gnu_x86));
        assert!(crate::driver::X86_64Emitter::supports(&win_gnullvm_x86));
        assert!(crate::driver::Arm64Emitter::supports(&win_gnu_arm));

        let linux_musl_x86 =
            target_spec_from_rustc(&Target::expect_builtin(&TargetTuple::from_tuple(
                "x86_64-unknown-linux-musl",
            )));
        assert_eq!((linux_musl_x86.arch, linux_musl_x86.os, linux_musl_x86.abi), (Arch::X86_64, Os::Linux, Abi::Musl));

        let linux_musl_arm =
            target_spec_from_rustc(&Target::expect_builtin(&TargetTuple::from_tuple(
                "aarch64-unknown-linux-musl",
            )));
        assert_eq!((linux_musl_arm.arch, linux_musl_arm.os, linux_musl_arm.abi), (Arch::AArch64, Os::Linux, Abi::Musl));

        // Verify `target_spec_from_cgcx` preserves the same ABIs across all triples.
        let cgcx_cases = [
            ("x86_64", false, true, Some("x86_64-pc-windows-gnu"), Arch::X86_64, Os::Windows, Abi::Gnu),
            ("x86_64", false, true, Some("x86_64-pc-windows-gnullvm"), Arch::X86_64, Os::Windows, Abi::Gnu),
            ("aarch64", false, true, Some("aarch64-pc-windows-gnu"), Arch::AArch64, Os::Windows, Abi::Gnu),
            ("aarch64", false, true, Some("aarch64-pc-windows-gnullvm"), Arch::AArch64, Os::Windows, Abi::Gnu),
            ("x86_64", false, true, Some("x86_64-pc-windows-msvc"), Arch::X86_64, Os::Windows, Abi::Msvc),
            ("x86_64", false, true, None, Arch::X86_64, Os::Windows, Abi::Msvc),
            ("x86_64", false, false, Some("x86_64-unknown-linux-musl"), Arch::X86_64, Os::Linux, Abi::Musl),
            ("aarch64", false, false, Some("aarch64-unknown-linux-musl"), Arch::AArch64, Os::Linux, Abi::Musl),
            ("aarch64", false, false, Some("aarch64-linux-android"), Arch::AArch64, Os::Linux, Abi::Android),
            ("aarch64", false, false, Some("aarch64-unknown-linux-ohos"), Arch::AArch64, Os::Linux, Abi::Android),
            ("x86_64", false, false, Some("x86_64-unknown-linux-gnu"), Arch::X86_64, Os::Linux, Abi::Gnu),
            ("aarch64", true, false, Some("aarch64-apple-darwin"), Arch::AArch64, Os::MacOs, Abi::Default),
            ("wasm32", false, false, Some("wasm32-wasip1"), Arch::Wasm32, Os::Wasi, Abi::WasiP1),
        ];
        for (arch_s, darwin, pe, triple, exp_arch, exp_os, exp_abi) in cgcx_cases {
            let spec = target_spec_from_cgcx(arch_s, darwin, pe, triple);
            assert_eq!(
                (spec.arch, spec.os, spec.abi),
                (exp_arch, exp_os, exp_abi),
                "target_spec_from_cgcx mismatch for {triple:?}"
            );
        }
    }

    #[test]
    fn only_platforms_that_own_x18_reserve_it() {
        use rustc_target::spec::TargetTuple;
        for (triple, reserved) in [
            ("aarch64-unknown-linux-gnu", false),
            ("aarch64-unknown-linux-musl", false),
            ("aarch64-linux-android", true),
            ("aarch64-unknown-linux-ohos", true),
            ("aarch64-unknown-fuchsia", true),
            ("aarch64-apple-darwin", true),
            ("aarch64-apple-ios", true),
            ("aarch64-pc-windows-msvc", true),
        ] {
            let target = Target::expect_builtin(&TargetTuple::from_tuple(triple));
            assert_eq!(target_spec_from_rustc(&target).reserves_x18(), reserved, "{triple}");
        }
    }

    #[test]
    fn rust_only_abis_map_to_the_conventions_llvm_uses() {
        for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc", "aarch64-apple-darwin"] {
            let target = TargetSpec::parse(triple).unwrap();
            let none = calling_conv_from_canon_abi(CanonAbi::RustPreserveNone, &target);
            let tail = calling_conv_from_canon_abi(CanonAbi::RustTail, &target);
            let cold = calling_conv_from_canon_abi(CanonAbi::RustCold, &target);
            assert_eq!((none, tail), (CallingConv::PreserveNone, CallingConv::Tail), "{triple}");
            assert_eq!(cold, CallingConv::PreserveMost, "{triple}");
        }
    }

    #[test]
    fn calling_conv_from_canon_abi_maps_windows_vectorcall_legacy_x86_and_efiapi() {
        let win_msvc_x64 = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let win_gnu_x64 = TargetSpec::parse("x86_64-pc-windows-gnu").unwrap();
        let win_msvc_arm = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
        let lin_x64 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mac_arm = TargetSpec::parse("aarch64-apple-darwin").unwrap();

        // `Vectorcall` maps directly to `CallingConv::Vectorcall` (never `CallingConv::Fast`).
        for target in [&win_msvc_x64, &win_gnu_x64, &lin_x64] {
            assert_eq!(
                calling_conv_from_canon_abi(CanonAbi::X86(X86Call::Vectorcall), target),
                CallingConv::Vectorcall
            );
        }

        // Legacy x86 Windows ABIs (`stdcall`, `fastcall`, `thiscall`) map to `Win64` on Windows
        // and the target's default C ABI elsewhere — never `CallingConv::Fast`.
        for x86_cc in [X86Call::Stdcall, X86Call::Fastcall, X86Call::Thiscall] {
            assert_eq!(
                calling_conv_from_canon_abi(CanonAbi::X86(x86_cc), &win_msvc_x64),
                CallingConv::Win64
            );
            assert_eq!(
                calling_conv_from_canon_abi(CanonAbi::X86(x86_cc), &win_gnu_x64),
                CallingConv::Win64
            );
            assert_eq!(
                calling_conv_from_canon_abi(CanonAbi::X86(x86_cc), &lin_x64),
                CallingConv::SysV64
            );
            assert_eq!(
                calling_conv_from_canon_abi(CanonAbi::X86(x86_cc), &mac_arm),
                CallingConv::AppleAapcs64
            );
        }

        // `extern "efiapi"` is canonicalized by rustc to `X86(Win64)` on x86_64 and `C` on aarch64.
        assert_eq!(
            calling_conv_from_canon_abi(CanonAbi::X86(X86Call::Win64), &win_msvc_x64),
            CallingConv::Win64
        );
        assert_eq!(
            calling_conv_from_canon_abi(CanonAbi::X86(X86Call::Win64), &lin_x64),
            CallingConv::Win64
        );
        assert_eq!(
            calling_conv_from_canon_abi(CanonAbi::C, &win_msvc_arm),
            CallingConv::Aapcs64
        );
        assert_eq!(
            calling_conv_from_canon_abi(CanonAbi::X86(X86Call::SysV64), &win_msvc_x64),
            CallingConv::SysV64
        );
    }

    #[test]
    fn arm64_v9_features_and_explicit_disables() {
        for arch in ["+v9a", "+v9.1a", "+v9.2a"] {
            let CpuFeatures::AArch64(on) = cpu_features_from_symbols(Arch::AArch64, [arch]) else {
                panic!("expected aarch64 features");
            };
            assert!(on.fp16 && on.sve && on.sve2 && on.lse2, "{arch}");
            let CpuFeatures::AArch64(off) =
                cpu_features_from_symbols(Arch::AArch64, [arch, "-lse2", "-sve"])
            else {
                panic!("expected aarch64 features");
            };
            assert!(!off.lse2 && !off.sve && !off.sve2, "{arch}");
        }
    }

    #[test]
    fn arm64_lse2_feature_parsing_and_named_cpu_expansion() {
        let CpuFeatures::AArch64(base) =
            cpu_features_from_symbols(Arch::AArch64, std::iter::empty::<&str>())
        else {
            panic!("expected aarch64 features");
        };
        assert!(!base.lse2);

        let CpuFeatures::AArch64(enabled) = cpu_features_from_symbols(Arch::AArch64, ["+lse2"])
        else {
            panic!("expected aarch64 features");
        };
        assert!(enabled.lse2);

        let CpuFeatures::AArch64(disabled) =
            cpu_features_from_symbols(Arch::AArch64, ["+lse2", "-lse2"])
        else {
            panic!("expected aarch64 features");
        };
        assert!(!disabled.lse2);

        let CpuFeatures::AArch64(v84) = cpu_features_from_symbols(Arch::AArch64, ["+v8.4a"])
        else {
            panic!("expected aarch64 features");
        };
        assert!(v84.lse2);

        let CpuFeatures::AArch64(v84_off) =
            cpu_features_from_symbols(Arch::AArch64, ["+v8.4a", "-lse2"])
        else {
            panic!("expected aarch64 features");
        };
        assert!(!v84_off.lse2);

        for cpu in ["apple-m1", "apple-a18", "neoverse-v2", "cortex-x4", "oryon-1", "grace", "ampere1b"] {
            let expanded = crate::driver::expand_aarch64_target_cpu(cpu);
            let CpuFeatures::AArch64(f) =
                cpu_features_from_symbols(Arch::AArch64, expanded.iter().copied())
            else {
                panic!("expected aarch64 features");
            };
            assert!(f.lse2, "expected lse2=true for {cpu}");
        }
    }
}
