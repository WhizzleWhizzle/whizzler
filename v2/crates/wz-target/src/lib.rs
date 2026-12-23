//! Target architecture, OS/ABI, calling convention, optimization level, and CPU
//! feature definitions for the clean-room Whizzler v2 compiler pipeline.
//!
//! This crate is a zero-dependency leaf crate modeled directly from public
//! target triple, ABI (System V AMD64, Microsoft x64, ARM AAPCS64, Apple ARM64),
//! object-format (Mach-O, ELF, COFF), and ISA feature specifications.

use std::fmt;
use std::str::FromStr;

/// Supported 64-bit target CPU architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Arch {
    /// 64-bit ARM (AArch64 / ARMv8-A and newer).
    AArch64,
    /// 64-bit x86 (AMD64 / Intel 64).
    X86_64,
}

impl Arch {
    /// Returns the canonical Rust target-triple architecture name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AArch64 => "aarch64",
            Self::X86_64 => "x86_64",
        }
    }

    /// Returns pointer width in bytes.
    pub const fn pointer_bytes(self) -> usize {
        match self {
            Self::AArch64 | Self::X86_64 => 8,
        }
    }

    /// Returns pointer width in bits.
    pub const fn pointer_bits(self) -> usize {
        self.pointer_bytes() * 8
    }

    /// Parses a canonical architecture component from a target triple.
    pub fn parse(s: &str) -> Result<Self, TargetParseError> {
        match s {
            "aarch64" => Ok(Self::AArch64),
            "x86_64" => Ok(Self::X86_64),
            other => Err(TargetParseError::UnknownArch(other.to_owned())),
        }
    }
}

impl fmt::Display for Arch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Arch {
    type Err = TargetParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Supported target operating systems.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Os {
    /// Apple macOS (`darwin`).
    MacOs,
    /// Linux (`linux`).
    Linux,
    /// Microsoft Windows (`windows`).
    Windows,
}

impl Os {
    /// Returns the canonical Rust target-triple OS component.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MacOs => "darwin",
            Self::Linux => "linux",
            Self::Windows => "windows",
        }
    }

    /// Returns the canonical vendor component associated with this OS.
    pub const fn canonical_vendor(self) -> &'static str {
        match self {
            Self::MacOs => "apple",
            Self::Linux => "unknown",
            Self::Windows => "pc",
        }
    }
}

impl fmt::Display for Os {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Target environment / C library ABI variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Abi {
    /// Platform default ABI (used by targets with no fourth triple component, such as macOS).
    Default,
    /// GNU toolchain / glibc ABI (`gnu`).
    Gnu,
    /// musl libc ABI (`musl`).
    Musl,
    /// Microsoft Visual C++ ABI (`msvc`).
    Msvc,
}

impl Abi {
    /// Returns the canonical fourth target-triple component, or `""` for `Abi::Default`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "",
            Self::Gnu => "gnu",
            Self::Musl => "musl",
            Self::Msvc => "msvc",
        }
    }
}

impl fmt::Display for Abi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Native object file container format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ObjectFormat {
    /// Apple Mach-O object format.
    MachO,
    /// Executable and Linkable Format (ELF).
    Elf,
    /// Windows PE/COFF object format.
    Coff,
}

impl ObjectFormat {
    /// Returns a human-readable lowercase format identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MachO => "mach-o",
            Self::Elf => "elf",
            Self::Coff => "coff",
        }
    }
}

impl fmt::Display for ObjectFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Function calling convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CallingConv {
    /// Target's default C calling convention (resolved via `TargetSpec::default_c_call_conv`).
    C,
    /// Rust ABI calling convention (target-optimized register passing and layout rules).
    Rust,
    /// System V AMD64 ABI (`rdi, rsi, rdx, rcx, r8, r9`, 128-byte red zone).
    SysV64,
    /// Microsoft x64 ABI (`rcx, rdx, r8, r9`, 32-byte home space, no red zone).
    Win64,
    /// Standard ARM64 Procedure Call Standard (`x0..x7`, no red zone).
    Aapcs64,
    /// Apple ARM64 ABI variant (`x0..x7`, variadic args on stack, packed sub-word stack args, `x18` reserved).
    AppleAapcs64,
    /// Internal fast calling convention for non-exported functions.
    Fast,
    /// Callee-popped / guaranteed tail-call convention.
    Tail,
    /// Cold-path calling convention that preserves more registers in the callee.
    Cold,
    /// Callee preserves most general-purpose registers so call sites stay compact.
    PreserveMost,
    /// Callee preserves nearly all general-purpose and vector registers across calls.
    PreserveAll,
    /// Naked function with no compiler-generated prologue or epilogue.
    Naked,
}

impl CallingConv {
    /// Returns a short display identifier for this calling convention.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::C => "c",
            Self::Rust => "rust",
            Self::SysV64 => "sysv64",
            Self::Win64 => "win64",
            Self::Aapcs64 => "aapcs64",
            Self::AppleAapcs64 => "apple-aapcs64",
            Self::Fast => "fast",
            Self::Tail => "tail",
            Self::Cold => "cold",
            Self::PreserveMost => "preserve-most",
            Self::PreserveAll => "preserve-all",
            Self::Naked => "naked",
        }
    }

    /// Resolves `CallingConv::C` to the concrete platform ABI for `target`.
    pub const fn resolve_for(self, target: &TargetSpec) -> Self {
        match self {
            Self::C => target.default_c_call_conv(),
            concrete => concrete,
        }
    }
}

impl fmt::Display for CallingConv {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Compiler optimization level (`-O0`, `-O1`, `-O2`, `-O3`, `-Os`, `-Oz`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum OptLevel {
    /// `-O0`: no optimizations; prioritize compile speed and debuggability.
    None,
    /// `-O1`: lightweight local optimizations.
    Less,
    /// `-O2`: balanced speed and code size optimizations.
    #[default]
    Default,
    /// `-O3`: aggressive speed optimizations including speculative unrolling.
    Aggressive,
    /// `-Os`: optimize for code size while keeping fast non-expanding optimizations.
    Size,
    /// `-Oz`: aggressively minimize code size.
    MinSize,
}

/// Error returned when parsing an invalid optimization level string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptLevelParseError {
    input: String,
}

impl fmt::Display for OptLevelParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid optimization level: {:?}", self.input)
    }
}

impl std::error::Error for OptLevelParseError {}

impl OptLevel {
    /// Returns `true` for size-focused levels (`-Os` and `-Oz`).
    pub const fn optimize_for_size(self) -> bool {
        matches!(self, Self::Size | Self::MinSize)
    }

    /// Returns `true` when wide SIMD vectorization is permitted (`-O2` and `-O3`).
    ///
    /// Size-focused levels (`-Os`, `-Oz`) disable wide vectorization because
    /// prologue/epilogue and scalar-tail handling increases binary size.
    pub const fn allows_wide_vectorization(self) -> bool {
        matches!(self, Self::Default | Self::Aggressive)
    }

    /// Returns `true` when code-expanding speculative loop unrolling is permitted (`-O3`).
    pub const fn allows_speculative_unrolling(self) -> bool {
        matches!(self, Self::Aggressive)
    }

    /// Returns `true` if any optimization pass should run (everything except `-O0`).
    pub const fn is_optimized(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Returns the short `rustc -C opt-level=<val>` value (`"0"`, `"1"`, `"2"`, `"3"`, `"s"`, `"z"`).
    pub const fn rustc_flag(self) -> &'static str {
        match self {
            Self::None => "0",
            Self::Less => "1",
            Self::Default => "2",
            Self::Aggressive => "3",
            Self::Size => "s",
            Self::MinSize => "z",
        }
    }

    /// Returns the canonical `-O*` flag representation.
    pub const fn as_flag(self) -> &'static str {
        match self {
            Self::None => "-O0",
            Self::Less => "-O1",
            Self::Default => "-O2",
            Self::Aggressive => "-O3",
            Self::Size => "-Os",
            Self::MinSize => "-Oz",
        }
    }

    /// Parses an optimization level from `-O*`, `O*`, rustc (`0`..`3`, `s`, `z`),
    /// or descriptive names (`none`, `less`, `default`, `aggressive`, `size`, `minsize`).
    pub fn parse(s: &str) -> Result<Self, OptLevelParseError> {
        let trimmed = s.trim();
        let normalized = trimmed.to_ascii_lowercase();
        match normalized.as_str() {
            "0" | "o0" | "-o0" | "none" => Ok(Self::None),
            "1" | "o1" | "-o1" | "less" => Ok(Self::Less),
            "2" | "o2" | "-o2" | "default" => Ok(Self::Default),
            "3" | "o3" | "-o3" | "aggressive" => Ok(Self::Aggressive),
            "s" | "os" | "-os" | "size" => Ok(Self::Size),
            "z" | "oz" | "-oz" | "minsize" | "min-size" | "min_size" => Ok(Self::MinSize),
            _ => Err(OptLevelParseError {
                input: s.to_owned(),
            }),
        }
    }
}

impl fmt::Display for OptLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_flag())
    }
}

impl FromStr for OptLevel {
    type Err = OptLevelParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Ordered SIMD vector register width tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SimdWidth {
    /// No SIMD vectorization (scalar operations only).
    Scalar,
    /// 128-bit SIMD vectors (SSE2 / NEON).
    V128,
    /// 256-bit SIMD vectors (AVX2).
    V256,
    /// 512-bit SIMD vectors (AVX-512).
    V512,
}

impl SimdWidth {
    /// Returns the vector width in bytes (`0` for `Scalar`).
    pub const fn bytes(self) -> usize {
        match self {
            Self::Scalar => 0,
            Self::V128 => 16,
            Self::V256 => 32,
            Self::V512 => 64,
        }
    }

    /// Returns the vector width in bits (`0` for `Scalar`).
    pub const fn bits(self) -> usize {
        self.bytes() * 8
    }

    /// Returns a short lowercase name for this SIMD width tier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::V128 => "v128",
            Self::V256 => "v256",
            Self::V512 => "v512",
        }
    }
}

impl fmt::Display for SimdWidth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// AArch64 ISA feature flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Arm64Features {
    /// ARMv8 Advanced SIMD (NEON) 128-bit vector instructions.
    pub neon: bool,
    /// Dot-product instructions (`SDOT` / `UDOT`, FEAT_DotProd).
    pub dotprod: bool,
    /// Large System Extensions atomic instructions (`LDADD`, `CAS`, etc., FEAT_LSE).
    pub lse: bool,
    /// Half-precision floating-point arithmetic (`FEAT_FP16`).
    pub fp16: bool,
    /// CRC32 acceleration instructions (`FEAT_CRC32`).
    pub crc: bool,
    /// SHA-2 cryptographic instructions (`FEAT_SHA256`).
    pub sha2: bool,
    /// Release-Consistent Processor-Consistent load-acquire instructions (`LDAPR`, FEAT_LRCPC).
    pub rcpc: bool,
}

impl Arm64Features {
    /// Baseline ARMv8.0-A feature set (Advanced SIMD / NEON is mandatory in ARMv8-A).
    pub const fn baseline() -> Self {
        Self {
            neon: true,
            dotprod: false,
            lse: false,
            fp16: false,
            crc: false,
            sha2: false,
            rcpc: false,
        }
    }

    /// Apple Silicon (`aarch64-apple-darwin`, M1 / ARMv8.4-A+) guaranteed baseline features.
    pub const fn apple_silicon() -> Self {
        Self {
            neon: true,
            dotprod: true,
            lse: true,
            fp16: true,
            crc: true,
            sha2: true,
            rcpc: true,
        }
    }

    /// Returns `true` if every feature enabled in `self` is also enabled in `superset`.
    pub const fn is_subset_of(&self, superset: &Self) -> bool {
        let Self {
            neon,
            dotprod,
            lse,
            fp16,
            crc,
            sha2,
            rcpc,
        } = *self;
        (!neon || superset.neon)
            && (!dotprod || superset.dotprod)
            && (!lse || superset.lse)
            && (!fp16 || superset.fp16)
            && (!crc || superset.crc)
            && (!sha2 || superset.sha2)
            && (!rcpc || superset.rcpc)
    }

    /// Returns a feature set containing every feature enabled in either `self` or `other`.
    pub const fn union(&self, other: &Self) -> Self {
        let Self {
            neon,
            dotprod,
            lse,
            fp16,
            crc,
            sha2,
            rcpc,
        } = *self;
        Self {
            neon: neon || other.neon,
            dotprod: dotprod || other.dotprod,
            lse: lse || other.lse,
            fp16: fp16 || other.fp16,
            crc: crc || other.crc,
            sha2: sha2 || other.sha2,
            rcpc: rcpc || other.rcpc,
        }
    }

    /// Returns a feature set containing only features enabled in both `self` and `other`.
    pub const fn intersection(&self, other: &Self) -> Self {
        let Self {
            neon,
            dotprod,
            lse,
            fp16,
            crc,
            sha2,
            rcpc,
        } = *self;
        Self {
            neon: neon && other.neon,
            dotprod: dotprod && other.dotprod,
            lse: lse && other.lse,
            fp16: fp16 && other.fp16,
            crc: crc && other.crc,
            sha2: sha2 && other.sha2,
            rcpc: rcpc && other.rcpc,
        }
    }

    /// Returns the widest SIMD register tier usable with these features.
    pub const fn max_simd_width(self) -> SimdWidth {
        if self.neon {
            SimdWidth::V128
        } else {
            SimdWidth::Scalar
        }
    }

    /// Probes dynamic AArch64 host CPU features when compiled on AArch64.
    ///
    /// On non-AArch64 hosts this returns [`Self::baseline`].
    pub fn detect_host() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                neon: std::arch::is_aarch64_feature_detected!("neon"),
                dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
                lse: std::arch::is_aarch64_feature_detected!("lse"),
                fp16: std::arch::is_aarch64_feature_detected!("fp16"),
                crc: std::arch::is_aarch64_feature_detected!("crc"),
                sha2: std::arch::is_aarch64_feature_detected!("sha2"),
                rcpc: std::arch::is_aarch64_feature_detected!("rcpc"),
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            Self::baseline()
        }
    }
}

/// x86-64 ISA feature flags.
///
/// Note that SSE2 (128-bit `XMM` registers) is an architectural baseline of all
/// x86-64 processors and does not require `XSAVE`/`XGETBV` state gating.
/// Executing 256-bit AVX/AVX2 or 512-bit AVX-512 instructions safely requires
/// OS-enabled vector context switching (`OSXSAVE` + `XGETBV` XCR0 checks),
/// tracked here via [`Self::xsave_xgetbv`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct X86_64Features {
    /// SSE3 (`ADDSUBPS`, `HADDPS`, `LDDQU`, etc.).
    pub sse3: bool,
    /// Supplemental SSE3 (`PSHUFB`, `PALIGNR`, `PHADDW`, etc.).
    pub ssse3: bool,
    /// SSE4.1 (`PBLENDVB`, `PMULLD`, `ROUNDPS`/`ROUNDPD`, etc.).
    pub sse41: bool,
    /// SSE4.2 (`CRC32`, `PCMPGTQ`, string compare instructions).
    pub sse42: bool,
    /// `POPCNT` population count instruction.
    pub popcnt: bool,
    /// Bit Manipulation Instruction Set 1 (`ANDN`, `BLSI`, `TZCNT`, etc.).
    pub bmi1: bool,
    /// Bit Manipulation Instruction Set 2 (`BZHI`, `MULX`, `PDEP`, `PEXT`, `SHLX`/`SHRX`/`SARX`).
    pub bmi2: bool,
    /// Leading zero count (`LZCNT`).
    pub lzcnt: bool,
    /// 16-bit floating-point conversion instructions (`VCVTPH2PS` / `VCVTPS2PH`).
    pub f16c: bool,
    /// Advanced Vector Extensions (256-bit floating-point `YMM` operations).
    pub avx: bool,
    /// Advanced Vector Extensions 2 (256-bit integer `YMM` operations).
    pub avx2: bool,
    /// 3-operand Fused Multiply-Add (`FMA3`).
    pub fma: bool,
    /// AVX-512 Foundation (512-bit `ZMM` registers and opmask registers `k0`..`k7`).
    pub avx512f: bool,
    /// AVX-512 Byte and Word instructions.
    pub avx512bw: bool,
    /// AVX-512 Doubleword and Quadword instructions.
    pub avx512dq: bool,
    /// AVX-512 Vector Length extensions (128-bit / 256-bit EVEX encoding).
    pub avx512vl: bool,
    /// AVX-512 Vector Byte Manipulation Instructions (`VPERMB`, `VPMULTISHIFTQB`).
    pub avx512vbmi: bool,
    /// AVX-512 Vector Population Count (`VPOPCNTD` / `VPOPCNTQ`).
    pub avx512vpopcntdq: bool,
    /// OS-enabled `XSAVE`/`OSXSAVE` and `XGETBV` extended register save-state support.
    ///
    /// Required to gate dynamic AVX/AVX2 (`YMM`) and AVX-512 (`ZMM`/opmask) execution.
    pub xsave_xgetbv: bool,
}

impl X86_64Features {
    /// Baseline x86-64-v1 feature set (SSE2 architectural baseline only).
    pub const fn baseline() -> Self {
        Self {
            sse3: false,
            ssse3: false,
            sse41: false,
            sse42: false,
            popcnt: false,
            bmi1: false,
            bmi2: false,
            lzcnt: false,
            f16c: false,
            avx: false,
            avx2: false,
            fma: false,
            avx512f: false,
            avx512bw: false,
            avx512dq: false,
            avx512vl: false,
            avx512vbmi: false,
            avx512vpopcntdq: false,
            xsave_xgetbv: false,
        }
    }

    /// `SSE3` + `SSSE3` + `SSE4.1` feature set (portable tier-2 subset without `POPCNT`/`SSE4.2`,
    /// supported by both Rosetta 2 and Docker `linux/amd64` VMs).
    pub const fn sse41_ssse3() -> Self {
        Self {
            sse3: true,
            ssse3: true,
            sse41: true,
            ..Self::baseline()
        }
    }

    /// x86-64-v2 microarchitecture level (`SSE3`, `SSSE3`, `SSE4.1`, `SSE4.2`, `POPCNT`).
    pub const fn x86_64_v2() -> Self {
        Self {
            sse3: true,
            ssse3: true,
            sse41: true,
            sse42: true,
            popcnt: true,
            ..Self::baseline()
        }
    }

    /// x86-64-v3 microarchitecture level (v2 + `AVX`, `AVX2`, `BMI1`, `BMI2`, `F16C`, `FMA`, `LZCNT` + OS XSAVE).
    pub const fn x86_64_v3() -> Self {
        Self {
            bmi1: true,
            bmi2: true,
            lzcnt: true,
            f16c: true,
            avx: true,
            avx2: true,
            fma: true,
            xsave_xgetbv: true,
            ..Self::x86_64_v2()
        }
    }

    /// x86-64-v4 microarchitecture level (v3 + `AVX-512F`, `AVX-512BW`, `AVX-512DQ`, `AVX-512VL` + OS XSAVE).
    pub const fn x86_64_v4() -> Self {
        Self {
            avx512f: true,
            avx512bw: true,
            avx512dq: true,
            avx512vl: true,
            ..Self::x86_64_v3()
        }
    }

    /// Returns `true` if every feature enabled in `self` is also enabled in `superset`.
    pub const fn is_subset_of(&self, superset: &Self) -> bool {
        let Self {
            sse3,
            ssse3,
            sse41,
            sse42,
            popcnt,
            bmi1,
            bmi2,
            lzcnt,
            f16c,
            avx,
            avx2,
            fma,
            avx512f,
            avx512bw,
            avx512dq,
            avx512vl,
            avx512vbmi,
            avx512vpopcntdq,
            xsave_xgetbv,
        } = *self;
        (!sse3 || superset.sse3)
            && (!ssse3 || superset.ssse3)
            && (!sse41 || superset.sse41)
            && (!sse42 || superset.sse42)
            && (!popcnt || superset.popcnt)
            && (!bmi1 || superset.bmi1)
            && (!bmi2 || superset.bmi2)
            && (!lzcnt || superset.lzcnt)
            && (!f16c || superset.f16c)
            && (!avx || superset.avx)
            && (!avx2 || superset.avx2)
            && (!fma || superset.fma)
            && (!avx512f || superset.avx512f)
            && (!avx512bw || superset.avx512bw)
            && (!avx512dq || superset.avx512dq)
            && (!avx512vl || superset.avx512vl)
            && (!avx512vbmi || superset.avx512vbmi)
            && (!avx512vpopcntdq || superset.avx512vpopcntdq)
            && (!xsave_xgetbv || superset.xsave_xgetbv)
    }

    /// Returns a feature set containing every feature enabled in either `self` or `other`.
    pub const fn union(&self, other: &Self) -> Self {
        let Self {
            sse3,
            ssse3,
            sse41,
            sse42,
            popcnt,
            bmi1,
            bmi2,
            lzcnt,
            f16c,
            avx,
            avx2,
            fma,
            avx512f,
            avx512bw,
            avx512dq,
            avx512vl,
            avx512vbmi,
            avx512vpopcntdq,
            xsave_xgetbv,
        } = *self;
        Self {
            sse3: sse3 || other.sse3,
            ssse3: ssse3 || other.ssse3,
            sse41: sse41 || other.sse41,
            sse42: sse42 || other.sse42,
            popcnt: popcnt || other.popcnt,
            bmi1: bmi1 || other.bmi1,
            bmi2: bmi2 || other.bmi2,
            lzcnt: lzcnt || other.lzcnt,
            f16c: f16c || other.f16c,
            avx: avx || other.avx,
            avx2: avx2 || other.avx2,
            fma: fma || other.fma,
            avx512f: avx512f || other.avx512f,
            avx512bw: avx512bw || other.avx512bw,
            avx512dq: avx512dq || other.avx512dq,
            avx512vl: avx512vl || other.avx512vl,
            avx512vbmi: avx512vbmi || other.avx512vbmi,
            avx512vpopcntdq: avx512vpopcntdq || other.avx512vpopcntdq,
            xsave_xgetbv: xsave_xgetbv || other.xsave_xgetbv,
        }
    }

    /// Returns a feature set containing only features enabled in both `self` and `other`.
    pub const fn intersection(&self, other: &Self) -> Self {
        let Self {
            sse3,
            ssse3,
            sse41,
            sse42,
            popcnt,
            bmi1,
            bmi2,
            lzcnt,
            f16c,
            avx,
            avx2,
            fma,
            avx512f,
            avx512bw,
            avx512dq,
            avx512vl,
            avx512vbmi,
            avx512vpopcntdq,
            xsave_xgetbv,
        } = *self;
        Self {
            sse3: sse3 && other.sse3,
            ssse3: ssse3 && other.ssse3,
            sse41: sse41 && other.sse41,
            sse42: sse42 && other.sse42,
            popcnt: popcnt && other.popcnt,
            bmi1: bmi1 && other.bmi1,
            bmi2: bmi2 && other.bmi2,
            lzcnt: lzcnt && other.lzcnt,
            f16c: f16c && other.f16c,
            avx: avx && other.avx,
            avx2: avx2 && other.avx2,
            fma: fma && other.fma,
            avx512f: avx512f && other.avx512f,
            avx512bw: avx512bw && other.avx512bw,
            avx512dq: avx512dq && other.avx512dq,
            avx512vl: avx512vl && other.avx512vl,
            avx512vbmi: avx512vbmi && other.avx512vbmi,
            avx512vpopcntdq: avx512vpopcntdq && other.avx512vpopcntdq,
            xsave_xgetbv: xsave_xgetbv && other.xsave_xgetbv,
        }
    }

    /// Returns `true` if `SSE3`, `SSSE3`, and `SSE4.1` are all supported.
    pub const fn supports_sse41_ssse3(self) -> bool {
        self.sse3 && self.ssse3 && self.sse41
    }

    /// Returns `true` if AVX is supported by both CPU and OS save-state (`xsave_xgetbv`).
    pub const fn supports_avx(self) -> bool {
        self.xsave_xgetbv && self.avx
    }

    /// Returns `true` if AVX2 (256-bit integer + FP SIMD) is supported by both CPU and OS save-state.
    pub const fn supports_avx2(self) -> bool {
        self.xsave_xgetbv && self.avx2
    }

    /// Returns `true` if AVX-512 Foundation (512-bit ZMM SIMD) is supported by both CPU and OS save-state.
    pub const fn supports_avx512(self) -> bool {
        self.xsave_xgetbv && self.avx512f
    }

    /// Returns `true` if core AVX-512 (`F`, `BW`, `VL`) is supported by both CPU and OS save-state.
    pub const fn supports_avx512_full(self) -> bool {
        self.xsave_xgetbv && self.avx512f && self.avx512bw && self.avx512vl
    }

    /// Returns the widest SIMD register tier usable with these features.
    ///
    /// Both AVX-512 (`V512`) and AVX2 (`V256`) require `xsave_xgetbv` (OS save-state gating);
    /// otherwise x86-64 safely falls back to its architectural SSE2 baseline (`V128`).
    pub const fn max_simd_width(self) -> SimdWidth {
        if self.supports_avx512() {
            SimdWidth::V512
        } else if self.supports_avx2() {
            SimdWidth::V256
        } else {
            SimdWidth::V128
        }
    }

    /// Probes dynamic x86-64 host CPU features when compiled on x86-64.
    ///
    /// Note that `std::arch::is_x86_feature_detected!` validates `OSXSAVE` and
    /// `XGETBV` XCR0 register-state bits internally for `"avx"`, `"avx2"`, and
    /// `"avx512*"` queries. On non-x86-64 hosts this returns [`Self::baseline`].
    pub fn detect_host() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let avx = std::arch::is_x86_feature_detected!("avx");
            let avx2 = std::arch::is_x86_feature_detected!("avx2");
            let avx512f = std::arch::is_x86_feature_detected!("avx512f");
            Self {
                sse3: std::arch::is_x86_feature_detected!("sse3"),
                ssse3: std::arch::is_x86_feature_detected!("ssse3"),
                sse41: std::arch::is_x86_feature_detected!("sse4.1"),
                sse42: std::arch::is_x86_feature_detected!("sse4.2"),
                popcnt: std::arch::is_x86_feature_detected!("popcnt"),
                bmi1: std::arch::is_x86_feature_detected!("bmi1"),
                bmi2: std::arch::is_x86_feature_detected!("bmi2"),
                lzcnt: std::arch::is_x86_feature_detected!("lzcnt"),
                f16c: std::arch::is_x86_feature_detected!("f16c"),
                avx,
                avx2,
                fma: std::arch::is_x86_feature_detected!("fma"),
                avx512f,
                avx512bw: std::arch::is_x86_feature_detected!("avx512bw"),
                avx512dq: std::arch::is_x86_feature_detected!("avx512dq"),
                avx512vl: std::arch::is_x86_feature_detected!("avx512vl"),
                avx512vbmi: std::arch::is_x86_feature_detected!("avx512vbmi"),
                avx512vpopcntdq: std::arch::is_x86_feature_detected!("avx512vpopcntdq"),
                xsave_xgetbv: avx || avx2 || avx512f,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self::baseline()
        }
    }
}

/// Architecture-tagged CPU feature configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuFeatures {
    /// Feature flags for AArch64 targets.
    AArch64(Arm64Features),
    /// Feature flags for x86-64 targets.
    X86_64(X86_64Features),
}

impl CpuFeatures {
    /// Returns the baseline CPU features guaranteed by the `(arch, os)` target platform.
    pub const fn baseline_for(arch: Arch, os: Os) -> Self {
        match (arch, os) {
            (Arch::AArch64, Os::MacOs) => Self::AArch64(Arm64Features::apple_silicon()),
            (Arch::AArch64, Os::Linux | Os::Windows) => Self::AArch64(Arm64Features::baseline()),
            (Arch::X86_64, _) => Self::X86_64(X86_64Features::baseline()),
        }
    }

    /// Returns the architecture associated with this feature set.
    pub const fn arch(self) -> Arch {
        match self {
            Self::AArch64(_) => Arch::AArch64,
            Self::X86_64(_) => Arch::X86_64,
        }
    }

    /// Returns `true` if `self` and `superset` share the same architecture and every
    /// feature enabled in `self` is also enabled in `superset`.
    ///
    /// Returns `false` when architectures differ.
    pub const fn is_subset_of(&self, superset: &Self) -> bool {
        match (self, superset) {
            (Self::AArch64(a), Self::AArch64(b)) => a.is_subset_of(b),
            (Self::X86_64(a), Self::X86_64(b)) => a.is_subset_of(b),
            _ => false,
        }
    }

    /// Returns the union of two same-architecture feature sets, or `None` on mismatch.
    pub const fn union(&self, other: &Self) -> Option<Self> {
        match (self, other) {
            (Self::AArch64(a), Self::AArch64(b)) => Some(Self::AArch64(a.union(b))),
            (Self::X86_64(a), Self::X86_64(b)) => Some(Self::X86_64(a.union(b))),
            _ => None,
        }
    }

    /// Returns the intersection of two same-architecture feature sets, or `None` on mismatch.
    pub const fn intersection(&self, other: &Self) -> Option<Self> {
        match (self, other) {
            (Self::AArch64(a), Self::AArch64(b)) => Some(Self::AArch64(a.intersection(b))),
            (Self::X86_64(a), Self::X86_64(b)) => Some(Self::X86_64(a.intersection(b))),
            _ => None,
        }
    }

    /// Returns the widest usable SIMD register width for this feature set.
    pub const fn max_simd_width(self) -> SimdWidth {
        match self {
            Self::AArch64(f) => f.max_simd_width(),
            Self::X86_64(f) => f.max_simd_width(),
        }
    }
}

/// Errors produced while parsing or constructing a [`TargetSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetParseError {
    /// Triple did not contain 3 (`arch-vendor-os`) or 4 (`arch-vendor-os-abi`) components.
    InvalidFormat(String),
    /// Unsupported or unknown CPU architecture component.
    UnknownArch(String),
    /// Unsupported or mismatched vendor component for the specified OS.
    InvalidVendor { vendor: String, os: Os },
    /// Unsupported or unknown operating system component.
    UnknownOs(String),
    /// Unsupported or invalid ABI/environment component for the specified OS.
    InvalidAbi { abi: String, os: Os },
    /// Attempted to attach CPU features for a different architecture than the target.
    FeatureArchMismatch { expected: Arch, actual: Arch },
}

impl fmt::Display for TargetParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidFormat(s) => write!(f, "invalid target triple format: {s:?}"),
            Self::UnknownArch(a) => write!(f, "unsupported target architecture: {a:?}"),
            Self::InvalidVendor { vendor, os } => {
                write!(f, "invalid vendor {vendor:?} for target OS {os}")
            }
            Self::UnknownOs(os) => write!(f, "unsupported target OS: {os:?}"),
            Self::InvalidAbi { abi, os } => {
                write!(f, "invalid ABI {abi:?} for target OS {os}")
            }
            Self::FeatureArchMismatch { expected, actual } => write!(
                f,
                "CPU features architecture mismatch: expected {expected}, got {actual}"
            ),
        }
    }
}

impl std::error::Error for TargetParseError {}

/// Complete target platform specification used throughout the Whizzler v2 pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TargetSpec {
    /// Target CPU architecture.
    pub arch: Arch,
    /// Target operating system.
    pub os: Os,
    /// Target environment / C library ABI.
    pub abi: Abi,
    /// Target CPU feature flags (defaults to the platform baseline).
    pub features: CpuFeatures,
}

impl TargetSpec {
    /// Constructs a validated `TargetSpec` with baseline CPU features for `(arch, os)`.
    pub fn from_parts(arch: Arch, os: Os, abi: Abi) -> Result<Self, TargetParseError> {
        let valid_abi = match os {
            Os::MacOs => matches!(abi, Abi::Default),
            Os::Linux => matches!(abi, Abi::Gnu | Abi::Musl),
            Os::Windows => matches!(abi, Abi::Msvc | Abi::Gnu),
        };
        if !valid_abi {
            return Err(TargetParseError::InvalidAbi {
                abi: abi.as_str().to_owned(),
                os,
            });
        }
        Ok(Self {
            arch,
            os,
            abi,
            features: CpuFeatures::baseline_for(arch, os),
        })
    }

    /// Attaches custom CPU features after verifying the feature architecture matches `self.arch`.
    pub fn with_features(mut self, features: CpuFeatures) -> Result<Self, TargetParseError> {
        if features.arch() != self.arch {
            return Err(TargetParseError::FeatureArchMismatch {
                expected: self.arch,
                actual: features.arch(),
            });
        }
        self.features = features;
        Ok(self)
    }

    /// Parses a canonical Rust target triple (for example `aarch64-apple-darwin`,
    /// `aarch64-unknown-linux-gnu`, `aarch64-unknown-linux-musl`, `aarch64-pc-windows-msvc`,
    /// `x86_64-unknown-linux-gnu`, `x86_64-unknown-linux-musl`, `x86_64-apple-darwin`,
    /// `x86_64-pc-windows-msvc`).
    pub fn parse(triple: &str) -> Result<Self, TargetParseError> {
        let parts: Vec<&str> = triple.split('-').collect();
        if parts.len() != 3 && parts.len() != 4 {
            return Err(TargetParseError::InvalidFormat(triple.to_owned()));
        }
        if parts.iter().any(|p| p.is_empty()) {
            return Err(TargetParseError::InvalidFormat(triple.to_owned()));
        }

        let arch = Arch::parse(parts[0])?;
        let vendor = parts[1];
        let os = match parts[2] {
            "darwin" => Os::MacOs,
            "linux" => Os::Linux,
            "windows" => Os::Windows,
            other => return Err(TargetParseError::UnknownOs(other.to_owned())),
        };

        let expected_vendor = os.canonical_vendor();
        if vendor != expected_vendor {
            return Err(TargetParseError::InvalidVendor {
                vendor: vendor.to_owned(),
                os,
            });
        }

        let abi = match (os, parts.get(3).copied()) {
            (Os::MacOs, None) => Abi::Default,
            (Os::MacOs, Some(extra)) => {
                return Err(TargetParseError::InvalidAbi {
                    abi: extra.to_owned(),
                    os,
                });
            }
            (Os::Linux, Some("gnu")) => Abi::Gnu,
            (Os::Linux, Some("musl")) => Abi::Musl,
            (Os::Linux, Some(other)) => {
                return Err(TargetParseError::InvalidAbi {
                    abi: other.to_owned(),
                    os,
                });
            }
            (Os::Linux, None) => {
                return Err(TargetParseError::InvalidAbi {
                    abi: String::new(),
                    os,
                });
            }
            (Os::Windows, Some("msvc")) => Abi::Msvc,
            (Os::Windows, Some("gnu")) => Abi::Gnu,
            (Os::Windows, Some(other)) => {
                return Err(TargetParseError::InvalidAbi {
                    abi: other.to_owned(),
                    os,
                });
            }
            (Os::Windows, None) => {
                return Err(TargetParseError::InvalidAbi {
                    abi: String::new(),
                    os,
                });
            }
        };

        Self::from_parts(arch, os, abi)
    }

    /// Returns the compile-time host target specification with platform baseline CPU features.
    pub const fn host() -> Self {
        #[cfg(target_arch = "aarch64")]
        let arch = Arch::AArch64;
        #[cfg(target_arch = "x86_64")]
        let arch = Arch::X86_64;
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        compile_error!("wz-target only supports aarch64 and x86_64 hosts");

        #[cfg(target_os = "macos")]
        let (os, abi) = (Os::MacOs, Abi::Default);
        #[cfg(all(target_os = "linux", target_env = "musl"))]
        let (os, abi) = (Os::Linux, Abi::Musl);
        #[cfg(all(target_os = "linux", not(target_env = "musl")))]
        let (os, abi) = (Os::Linux, Abi::Gnu);
        #[cfg(all(target_os = "windows", target_env = "gnu"))]
        let (os, abi) = (Os::Windows, Abi::Gnu);
        #[cfg(all(target_os = "windows", not(target_env = "gnu")))]
        let (os, abi) = (Os::Windows, Abi::Msvc);
        #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
        compile_error!("wz-target only supports macOS, Linux, and Windows hosts");

        Self {
            arch,
            os,
            abi,
            features: CpuFeatures::baseline_for(arch, os),
        }
    }

    /// Returns the object container format for this target.
    pub const fn object_format(&self) -> ObjectFormat {
        match self.os {
            Os::MacOs => ObjectFormat::MachO,
            Os::Linux => ObjectFormat::Elf,
            Os::Windows => ObjectFormat::Coff,
        }
    }

    /// Returns the concrete C ABI calling convention for this target.
    pub const fn default_c_call_conv(&self) -> CallingConv {
        match (self.arch, self.os) {
            (Arch::AArch64, Os::MacOs) => CallingConv::AppleAapcs64,
            (Arch::AArch64, Os::Linux | Os::Windows) => CallingConv::Aapcs64,
            (Arch::X86_64, Os::Windows) => CallingConv::Win64,
            (Arch::X86_64, Os::Linux | Os::MacOs) => CallingConv::SysV64,
        }
    }

    /// Returns the pointer width in bytes (`8` for all supported 64-bit targets).
    pub const fn pointer_bytes(&self) -> usize {
        self.arch.pointer_bytes()
    }

    /// Returns the pointer width in bits (`64` for all supported 64-bit targets).
    pub const fn pointer_bits(&self) -> usize {
        self.arch.pointer_bits()
    }

    /// Returns the required stack pointer alignment in bytes at call boundaries (`16`).
    pub const fn stack_alignment(&self) -> usize {
        match self.arch {
            Arch::AArch64 | Arch::X86_64 => 16,
        }
    }

    /// Returns the ABI-guaranteed red-zone size below SP in bytes (`128` on SysV64 and Apple ARM64, `0` elsewhere).
    pub const fn red_zone_bytes(&self) -> usize {
        match self.default_c_call_conv() {
            CallingConv::SysV64 | CallingConv::AppleAapcs64 => 128,
            _ => 0,
        }
    }

    /// Returns `true` if the target uses Windows SEH (`.pdata` / `.xdata`) unwind tables.
    pub const fn uses_seh(&self) -> bool {
        matches!(self.os, Os::Windows)
    }

    /// Returns `true` if the target uses Apple Mach-O `__compact_unwind` tables.
    pub const fn uses_compact_unwind(&self) -> bool {
        matches!(self.os, Os::MacOs)
    }

    /// Returns `true` if the target emits DWARF `.eh_frame` / `__eh_frame` unwind tables.
    ///
    /// ELF targets use `.eh_frame` directly, and Mach-O targets emit `__eh_frame`
    /// as a DWARF fallback alongside `__compact_unwind` for frames that cannot be
    /// encoded compactly.
    pub const fn uses_eh_frame(&self) -> bool {
        matches!(self.os, Os::Linux | Os::MacOs)
    }

    /// Returns the leading linker symbol prefix (`"_"` on Mach-O, `""` on ELF and 64-bit COFF).
    pub const fn symbol_prefix(&self) -> &'static str {
        match self.object_format() {
            ObjectFormat::MachO => "_",
            ObjectFormat::Elf | ObjectFormat::Coff => "",
        }
    }

    /// Returns the widest usable SIMD vector width permitted by this target's CPU features.
    pub const fn max_simd_width(&self) -> SimdWidth {
        self.features.max_simd_width()
    }
}

impl fmt::Display for TargetSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let vendor = self.os.canonical_vendor();
        match self.abi {
            Abi::Default => write!(f, "{}-{}-{}", self.arch, vendor, self.os),
            abi => write!(f, "{}-{}-{}-{}", self.arch, vendor, self.os, abi),
        }
    }
}

impl FromStr for TargetSpec {
    type Err = TargetParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CANONICAL_TRIPLES: [&str; 8] = [
        "aarch64-apple-darwin",
        "aarch64-unknown-linux-gnu",
        "aarch64-unknown-linux-musl",
        "aarch64-pc-windows-msvc",
        "x86_64-unknown-linux-gnu",
        "x86_64-unknown-linux-musl",
        "x86_64-apple-darwin",
        "x86_64-pc-windows-msvc",
    ];

    #[test]
    fn canonical_triple_round_trips() {
        for triple in CANONICAL_TRIPLES {
            let parsed = TargetSpec::parse(triple)
                .unwrap_or_else(|err| panic!("failed to parse {triple}: {err}"));
            assert_eq!(parsed.to_string(), triple);
            let via_from_str: TargetSpec = triple.parse().expect("FromStr should match parse");
            assert_eq!(via_from_str, parsed);
        }
    }

    #[test]
    fn host_target_round_trips() {
        let host = TargetSpec::host();
        let triple = host.to_string();
        let reparsed = TargetSpec::parse(&triple).expect("host triple should parse");
        assert_eq!(reparsed, host);
        assert_eq!(host.pointer_bytes(), 8);
        assert_eq!(host.stack_alignment(), 16);
    }

    #[test]
    fn rejects_invalid_triples() {
        let invalid = [
            "",
            "aarch64",
            "aarch64-apple",
            "aarch64-apple-darwin-gnu",
            "aarch64-unknown-darwin",
            "aarch64-unknown-linux",
            "aarch64-unknown-linux-msvc",
            "aarch64-pc-linux-gnu",
            "x86_64-pc-windows",
            "x86_64-pc-windows-musl",
            "x86_64-unknown-windows-msvc",
            "riscv64-unknown-linux-gnu",
            "x86_64-unknown-freebsd-gnu",
            "x86_64--linux-gnu",
            "x86_64-unknown-linux-gnu-extra",
        ];
        for bad in invalid {
            assert!(
                TargetSpec::parse(bad).is_err(),
                "expected invalid triple {bad:?} to fail"
            );
        }
    }

    #[test]
    fn abi_object_format_and_unwind_derivation() {
        let mac_arm = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        assert_eq!(mac_arm.arch, Arch::AArch64);
        assert_eq!(mac_arm.os, Os::MacOs);
        assert_eq!(mac_arm.abi, Abi::Default);
        assert_eq!(mac_arm.object_format(), ObjectFormat::MachO);
        assert_eq!(mac_arm.default_c_call_conv(), CallingConv::AppleAapcs64);
        assert_eq!(CallingConv::C.resolve_for(&mac_arm), CallingConv::AppleAapcs64);
        assert_eq!(mac_arm.pointer_bytes(), 8);
        assert_eq!(mac_arm.stack_alignment(), 16);
        assert_eq!(mac_arm.red_zone_bytes(), 128);
        assert!(!mac_arm.uses_seh());
        assert!(mac_arm.uses_compact_unwind());
        assert!(mac_arm.uses_eh_frame());
        assert_eq!(mac_arm.symbol_prefix(), "_");

        let mac_x64 = TargetSpec::parse("x86_64-apple-darwin").unwrap();
        assert_eq!(mac_x64.object_format(), ObjectFormat::MachO);
        assert_eq!(mac_x64.default_c_call_conv(), CallingConv::SysV64);
        assert_eq!(mac_x64.symbol_prefix(), "_");
        assert!(mac_x64.uses_compact_unwind());
        assert!(mac_x64.uses_eh_frame());
        assert!(!mac_x64.uses_seh());

        let linux_x64 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        assert_eq!(linux_x64.object_format(), ObjectFormat::Elf);
        assert_eq!(linux_x64.default_c_call_conv(), CallingConv::SysV64);
        assert_eq!(linux_x64.red_zone_bytes(), 128);
        assert!(!linux_x64.uses_seh());
        assert!(!linux_x64.uses_compact_unwind());
        assert!(linux_x64.uses_eh_frame());
        assert_eq!(linux_x64.symbol_prefix(), "");

        let linux_arm_musl = TargetSpec::parse("aarch64-unknown-linux-musl").unwrap();
        assert_eq!(linux_arm_musl.abi, Abi::Musl);
        assert_eq!(linux_arm_musl.object_format(), ObjectFormat::Elf);
        assert_eq!(linux_arm_musl.default_c_call_conv(), CallingConv::Aapcs64);
        assert_eq!(linux_arm_musl.red_zone_bytes(), 0);
        assert!(linux_arm_musl.uses_eh_frame());
        assert!(!linux_arm_musl.uses_compact_unwind());
        assert!(!linux_arm_musl.uses_seh());
        assert_eq!(linux_arm_musl.symbol_prefix(), "");

        let win_x64 = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        assert_eq!(win_x64.object_format(), ObjectFormat::Coff);
        assert_eq!(win_x64.default_c_call_conv(), CallingConv::Win64);
        assert_eq!(win_x64.red_zone_bytes(), 0);
        assert!(win_x64.uses_seh());
        assert!(!win_x64.uses_compact_unwind());
        assert!(!win_x64.uses_eh_frame());
        assert_eq!(win_x64.symbol_prefix(), "");

        let win_arm = TargetSpec::parse("aarch64-pc-windows-msvc").unwrap();
        assert_eq!(win_arm.object_format(), ObjectFormat::Coff);
        assert_eq!(win_arm.default_c_call_conv(), CallingConv::Aapcs64);
        assert!(win_arm.uses_seh());
        assert!(!win_arm.uses_compact_unwind());
        assert!(!win_arm.uses_eh_frame());
        assert_eq!(win_arm.symbol_prefix(), "");
    }

    #[test]
    fn opt_level_flags_and_parsing() {
        let levels = [
            (OptLevel::None, "-O0", "0", false, false, false),
            (OptLevel::Less, "-O1", "1", false, false, false),
            (OptLevel::Default, "-O2", "2", false, true, false),
            (OptLevel::Aggressive, "-O3", "3", false, true, true),
            (OptLevel::Size, "-Os", "s", true, false, false),
            (OptLevel::MinSize, "-Oz", "z", true, false, false),
        ];

        for (level, flag, rustc_val, for_size, wide_vec, spec_unroll) in levels {
            assert_eq!(level.to_string(), flag);
            assert_eq!(level.rustc_flag(), rustc_val);
            assert_eq!(level.optimize_for_size(), for_size);
            assert_eq!(level.allows_wide_vectorization(), wide_vec);
            assert_eq!(level.allows_speculative_unrolling(), spec_unroll);
            assert_eq!(OptLevel::parse(flag).unwrap(), level);
            assert_eq!(OptLevel::parse(rustc_val).unwrap(), level);
            assert_eq!(flag.parse::<OptLevel>().unwrap(), level);
        }

        assert_eq!(OptLevel::parse("none").unwrap(), OptLevel::None);
        assert_eq!(OptLevel::parse("O2").unwrap(), OptLevel::Default);
        assert_eq!(OptLevel::parse("-Os").unwrap(), OptLevel::Size);
        assert_eq!(OptLevel::parse("min-size").unwrap(), OptLevel::MinSize);
        assert!(OptLevel::parse("-O4").is_err());
        assert!(OptLevel::parse("fast").is_err());
        assert!(OptLevel::parse("").is_err());
    }

    #[test]
    fn simd_width_ordering_and_sizes() {
        assert!(SimdWidth::Scalar < SimdWidth::V128);
        assert!(SimdWidth::V128 < SimdWidth::V256);
        assert!(SimdWidth::V256 < SimdWidth::V512);

        assert_eq!(SimdWidth::Scalar.bytes(), 0);
        assert_eq!(SimdWidth::Scalar.bits(), 0);
        assert_eq!(SimdWidth::V128.bytes(), 16);
        assert_eq!(SimdWidth::V128.bits(), 128);
        assert_eq!(SimdWidth::V256.bytes(), 32);
        assert_eq!(SimdWidth::V256.bits(), 256);
        assert_eq!(SimdWidth::V512.bytes(), 64);
        assert_eq!(SimdWidth::V512.bits(), 512);
    }

    #[test]
    fn cpu_features_and_xsave_gating() {
        // Arm64 baselines
        let arm_baseline = Arm64Features::baseline();
        assert!(arm_baseline.neon);
        assert!(!arm_baseline.lse);
        assert_eq!(arm_baseline.max_simd_width(), SimdWidth::V128);

        let arm_no_neon = Arm64Features::default();
        assert_eq!(arm_no_neon.max_simd_width(), SimdWidth::Scalar);

        let mac_arm = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        assert_eq!(
            mac_arm.features,
            CpuFeatures::AArch64(Arm64Features::apple_silicon())
        );
        assert_eq!(mac_arm.max_simd_width(), SimdWidth::V128);

        // x86-64 baseline (SSE2 architectural)
        let x64_base = X86_64Features::baseline();
        assert_eq!(x64_base.max_simd_width(), SimdWidth::V128);
        assert!(!x64_base.supports_avx2());
        assert!(!x64_base.supports_avx512());

        // AVX2 / AVX-512 WITHOUT xsave_xgetbv must stay gated at V128
        let ungated = X86_64Features {
            avx: true,
            avx2: true,
            avx512f: true,
            avx512bw: true,
            avx512vl: true,
            xsave_xgetbv: false,
            ..X86_64Features::baseline()
        };
        assert!(!ungated.supports_avx());
        assert!(!ungated.supports_avx2());
        assert!(!ungated.supports_avx512());
        assert_eq!(ungated.max_simd_width(), SimdWidth::V128);

        // AVX2 WITH xsave_xgetbv -> V256
        let v3 = X86_64Features::x86_64_v3();
        assert!(v3.supports_avx2());
        assert!(!v3.supports_avx512());
        assert_eq!(v3.max_simd_width(), SimdWidth::V256);

        // AVX-512 WITH xsave_xgetbv -> V512
        let v4 = X86_64Features::x86_64_v4();
        assert!(v4.supports_avx512());
        assert!(v4.supports_avx512_full());
        assert_eq!(v4.max_simd_width(), SimdWidth::V512);

        // Mismatched feature arch must be rejected
        let linux_x64 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        assert!(
            linux_x64
                .with_features(CpuFeatures::AArch64(Arm64Features::baseline()))
                .is_err()
        );
        let linux_x64_v3 = linux_x64
            .with_features(CpuFeatures::X86_64(X86_64Features::x86_64_v3()))
            .unwrap();
        assert_eq!(linux_x64_v3.max_simd_width(), SimdWidth::V256);
    }

    #[test]
    fn calling_conv_variants_display_debug_and_resolution() {
        let linux_x64 = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let win_x64 = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let linux_arm = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
        let mac_arm = TargetSpec::parse("aarch64-apple-darwin").unwrap();

        let all_variants = [
            (CallingConv::C, "c", "C"),
            (CallingConv::Rust, "rust", "Rust"),
            (CallingConv::SysV64, "sysv64", "SysV64"),
            (CallingConv::Win64, "win64", "Win64"),
            (CallingConv::Aapcs64, "aapcs64", "Aapcs64"),
            (CallingConv::AppleAapcs64, "apple-aapcs64", "AppleAapcs64"),
            (CallingConv::Fast, "fast", "Fast"),
            (CallingConv::Tail, "tail", "Tail"),
            (CallingConv::Cold, "cold", "Cold"),
            (CallingConv::PreserveMost, "preserve-most", "PreserveMost"),
            (CallingConv::PreserveAll, "preserve-all", "PreserveAll"),
            (CallingConv::Naked, "naked", "Naked"),
        ];

        for (cc, expected_display, expected_debug) in all_variants {
            assert_eq!(cc.as_str(), expected_display);
            assert_eq!(cc.to_string(), expected_display);
            assert_eq!(format!("{cc:?}"), expected_debug);
            if cc != CallingConv::C {
                assert_eq!(cc.resolve_for(&linux_x64), cc);
                assert_eq!(cc.resolve_for(&win_x64), cc);
                assert_eq!(cc.resolve_for(&linux_arm), cc);
                assert_eq!(cc.resolve_for(&mac_arm), cc);
            }
        }

        assert_eq!(CallingConv::C.resolve_for(&linux_x64), CallingConv::SysV64);
        assert_eq!(CallingConv::C.resolve_for(&win_x64), CallingConv::Win64);
        assert_eq!(CallingConv::C.resolve_for(&linux_arm), CallingConv::Aapcs64);
        assert_eq!(
            CallingConv::C.resolve_for(&mac_arm),
            CallingConv::AppleAapcs64
        );
    }

    #[test]
    fn arm64_features_rcpc_and_set_algebra() {
        let empty = Arm64Features::default();
        let base = Arm64Features::baseline();
        let apple = Arm64Features::apple_silicon();

        assert!(!empty.rcpc);
        assert!(!base.rcpc);
        assert!(apple.rcpc);
        assert!(apple.neon && apple.dotprod && apple.lse && apple.fp16 && apple.crc && apple.sha2);

        // Monotonicity & reflexivity
        assert!(empty.is_subset_of(&empty));
        assert!(empty.is_subset_of(&base));
        assert!(base.is_subset_of(&base));
        assert!(base.is_subset_of(&apple));
        assert!(apple.is_subset_of(&apple));
        assert!(!base.is_subset_of(&empty));
        assert!(!apple.is_subset_of(&base));

        // Every single Arm64 flag is checked by is_subset_of / union / intersection
        let single_flags = [
            Arm64Features { neon: true, ..empty },
            Arm64Features { dotprod: true, ..empty },
            Arm64Features { lse: true, ..empty },
            Arm64Features { fp16: true, ..empty },
            Arm64Features { crc: true, ..empty },
            Arm64Features { sha2: true, ..empty },
            Arm64Features { rcpc: true, ..empty },
        ];
        let mut combined = empty;
        for flag in single_flags {
            assert!(!flag.is_subset_of(&empty));
            assert!(flag.is_subset_of(&apple));
            assert_eq!(flag.intersection(&empty), empty);
            assert_eq!(flag.union(&empty), flag);
            assert_eq!(empty.union(&flag), flag);
            assert_eq!(flag.intersection(&apple), flag);
            combined = combined.union(&flag);
        }
        assert_eq!(combined, apple);

        // Disjoint union & intersection
        let a = Arm64Features {
            neon: true,
            lse: true,
            rcpc: true,
            ..empty
        };
        let b = Arm64Features {
            neon: true,
            crc: true,
            sha2: true,
            ..empty
        };
        assert!(!a.is_subset_of(&b));
        assert!(!b.is_subset_of(&a));
        let u = a.union(&b);
        let inter = a.intersection(&b);
        assert_eq!(u, b.union(&a));
        assert_eq!(inter, b.intersection(&a));
        assert_eq!(
            inter,
            Arm64Features {
                neon: true,
                ..empty
            }
        );
        assert!(a.is_subset_of(&u));
        assert!(b.is_subset_of(&u));
        assert!(inter.is_subset_of(&a));
        assert!(inter.is_subset_of(&b));

        // Host probing succeeds cleanly
        let host_arm = Arm64Features::detect_host();
        assert!(host_arm.is_subset_of(&host_arm));
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            assert!(Arm64Features::apple_silicon().is_subset_of(&host_arm));
        }
    }

    #[test]
    fn x86_64_feature_levels_and_set_algebra() {
        let v1 = X86_64Features::baseline();
        let v2 = X86_64Features::x86_64_v2();
        let v3 = X86_64Features::x86_64_v3();
        let v4 = X86_64Features::x86_64_v4();

        // v1: all flags false
        assert_eq!(v1, X86_64Features::default());

        // v2: SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT
        assert!(v2.sse3 && v2.ssse3 && v2.sse41 && v2.sse42 && v2.popcnt);
        assert!(!v2.f16c && !v2.avx && !v2.avx2 && !v2.bmi1 && !v2.xsave_xgetbv);

        // v3: v2 + BMI1, BMI2, LZCNT, F16C, AVX, AVX2, FMA, XSAVE/XGETBV
        assert!(v3.sse3 && v3.ssse3 && v3.sse41 && v3.sse42 && v3.popcnt);
        assert!(v3.bmi1 && v3.bmi2 && v3.lzcnt && v3.f16c && v3.avx && v3.avx2 && v3.fma);
        assert!(v3.xsave_xgetbv);
        assert!(!v3.avx512f && !v3.avx512bw && !v3.avx512dq && !v3.avx512vl);
        assert!(!v3.avx512vbmi && !v3.avx512vpopcntdq);

        // v4: v3 + AVX512F, AVX512BW, AVX512DQ, AVX512VL (not VBMI / VPOPCNTDQ)
        assert!(v4.avx512f && v4.avx512bw && v4.avx512dq && v4.avx512vl);
        assert!(!v4.avx512vbmi && !v4.avx512vpopcntdq);

        // Strict inclusion chain: v1 < v2 < v3 < v4
        assert!(v1.is_subset_of(&v2));
        assert!(v2.is_subset_of(&v3));
        assert!(v3.is_subset_of(&v4));
        assert!(v1.is_subset_of(&v4));
        assert!(!v2.is_subset_of(&v1));
        assert!(!v3.is_subset_of(&v2));
        assert!(!v4.is_subset_of(&v3));
        assert_eq!(v2.union(&v3), v3);
        assert_eq!(v2.intersection(&v3), v2);
        assert_eq!(v3.union(&v4), v4);
        assert_eq!(v3.intersection(&v4), v3);

        // Every individual x86-64 flag is tracked accurately by is_subset_of / union / intersection
        let all_single_flags = [
            X86_64Features { sse3: true, ..v1 },
            X86_64Features { ssse3: true, ..v1 },
            X86_64Features { sse41: true, ..v1 },
            X86_64Features { sse42: true, ..v1 },
            X86_64Features { popcnt: true, ..v1 },
            X86_64Features { bmi1: true, ..v1 },
            X86_64Features { bmi2: true, ..v1 },
            X86_64Features { lzcnt: true, ..v1 },
            X86_64Features { f16c: true, ..v1 },
            X86_64Features { avx: true, ..v1 },
            X86_64Features { avx2: true, ..v1 },
            X86_64Features { fma: true, ..v1 },
            X86_64Features { avx512f: true, ..v1 },
            X86_64Features { avx512bw: true, ..v1 },
            X86_64Features { avx512dq: true, ..v1 },
            X86_64Features { avx512vl: true, ..v1 },
            X86_64Features { avx512vbmi: true, ..v1 },
            X86_64Features { avx512vpopcntdq: true, ..v1 },
            X86_64Features { xsave_xgetbv: true, ..v1 },
        ];
        let mut all_enabled = v1;
        for flag in all_single_flags {
            assert!(!flag.is_subset_of(&v1));
            assert_eq!(flag.intersection(&v1), v1);
            assert_eq!(flag.union(&v1), flag);
            all_enabled = all_enabled.union(&flag);
        }
        assert!(v4.is_subset_of(&all_enabled));
        assert!(!all_enabled.is_subset_of(&v4));
        assert_eq!(all_enabled.intersection(&v4), v4);
        assert!(all_enabled.avx512vbmi && all_enabled.avx512vpopcntdq);

        // Partial overlap
        let with_vbmi = X86_64Features {
            avx512vbmi: true,
            ..v4
        };
        let with_vpopcnt = X86_64Features {
            avx512vpopcntdq: true,
            ..v4
        };
        assert!(!with_vbmi.is_subset_of(&with_vpopcnt));
        assert!(!with_vpopcnt.is_subset_of(&with_vbmi));
        assert_eq!(with_vbmi.intersection(&with_vpopcnt), v4);
        assert_eq!(with_vbmi.union(&with_vpopcnt), all_enabled);

        // Host probing succeeds cleanly
        let host_x64 = X86_64Features::detect_host();
        assert!(host_x64.is_subset_of(&host_x64));
    }

    #[test]
    fn cpu_features_set_operations_and_arch_mismatch() {
        let arm_base = CpuFeatures::AArch64(Arm64Features::baseline());
        let arm_apple = CpuFeatures::AArch64(Arm64Features::apple_silicon());
        let x64_v2 = CpuFeatures::X86_64(X86_64Features::x86_64_v2());
        let x64_v4 = CpuFeatures::X86_64(X86_64Features::x86_64_v4());

        // Same-arch AArch64
        assert!(arm_base.is_subset_of(&arm_apple));
        assert!(!arm_apple.is_subset_of(&arm_base));
        assert_eq!(arm_base.union(&arm_apple), Some(arm_apple));
        assert_eq!(arm_base.intersection(&arm_apple), Some(arm_base));

        // Same-arch x86-64
        assert!(x64_v2.is_subset_of(&x64_v4));
        assert!(!x64_v4.is_subset_of(&x64_v2));
        assert_eq!(x64_v2.union(&x64_v4), Some(x64_v4));
        assert_eq!(x64_v2.intersection(&x64_v4), Some(x64_v2));

        // Mismatched architectures: is_subset_of -> false, union/intersection -> None
        assert!(!arm_base.is_subset_of(&x64_v4));
        assert!(!x64_v2.is_subset_of(&arm_apple));
        assert_eq!(arm_base.union(&x64_v2), None);
        assert_eq!(x64_v4.union(&arm_apple), None);
        assert_eq!(arm_base.intersection(&x64_v4), None);
        assert_eq!(x64_v2.intersection(&arm_base), None);

        // Even empty default feature sets of different architectures are incompatible
        let arm_empty = CpuFeatures::AArch64(Arm64Features::default());
        let x64_empty = CpuFeatures::X86_64(X86_64Features::default());
        assert!(!arm_empty.is_subset_of(&x64_empty));
        assert!(!x64_empty.is_subset_of(&arm_empty));
        assert_eq!(arm_empty.union(&x64_empty), None);
        assert_eq!(arm_empty.intersection(&x64_empty), None);
    }

    #[test]
    fn x86_64_sse41_ssse3_tier2_preset() {
        let base = X86_64Features::baseline();
        let t2 = X86_64Features::sse41_ssse3();
        let v2 = X86_64Features::x86_64_v2();
        let v3 = X86_64Features::x86_64_v3();

        assert!(!base.supports_sse41_ssse3());
        assert!(t2.supports_sse41_ssse3());
        assert!(t2.sse3 && t2.ssse3 && t2.sse41);
        assert!(!t2.sse42 && !t2.popcnt && !t2.avx && !t2.avx2 && !t2.xsave_xgetbv);
        assert_eq!(t2.max_simd_width(), SimdWidth::V128);
        assert!(base.is_subset_of(&t2));
        assert!(t2.is_subset_of(&v2));
        assert!(t2.is_subset_of(&v3));
        assert!(!v2.is_subset_of(&t2));
    }
}
