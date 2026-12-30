//! Target architecture, OS/ABI, calling convention, optimization level, and CPU
//! feature definitions for the clean-room Whizzler v2 compiler pipeline.
//!
//! This crate is a zero-dependency leaf crate modeled directly from public
//! target triple, ABI (System V AMD64, Microsoft x64, ARM AAPCS64, Apple ARM64),
//! object-format (Mach-O, ELF, COFF), and ISA feature specifications.

use std::fmt;
use std::str::FromStr;

/// Supported target CPU architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Arch {
    /// 64-bit ARM (AArch64 / ARMv8-A and newer).
    AArch64,
    /// 64-bit x86 (AMD64 / Intel 64).
    X86_64,
    /// 32-bit WebAssembly (`wasm32`).
    Wasm32,
}

impl Arch {
    /// Returns the canonical Rust target-triple architecture name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AArch64 => "aarch64",
            Self::X86_64 => "x86_64",
            Self::Wasm32 => "wasm32",
        }
    }

    /// Returns pointer width in bytes.
    pub const fn pointer_bytes(self) -> usize {
        match self {
            Self::AArch64 | Self::X86_64 => 8,
            Self::Wasm32 => 4,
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
            "wasm32" => Ok(Self::Wasm32),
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
    /// WebAssembly System Interface (`wasi`).
    Wasi,
    /// Freestanding / unknown OS (e.g. `wasm32-unknown-unknown`).
    Unknown,
}

impl Os {
    /// Returns the canonical Rust target-triple OS component.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MacOs => "darwin",
            Self::Linux => "linux",
            Self::Windows => "windows",
            Self::Wasi => "wasi",
            Self::Unknown => "unknown",
        }
    }

    /// Returns the canonical vendor component associated with this OS.
    pub const fn canonical_vendor(self) -> &'static str {
        match self {
            Self::MacOs => "apple",
            Self::Linux | Self::Wasi | Self::Unknown => "unknown",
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
    /// Android's bionic (`android`). Also stands for the other Linux-like targets that keep
    /// `x18` for the platform on AArch64.
    Android,
    /// Microsoft Visual C++ ABI (`msvc`).
    Msvc,
    /// WASI Preview 1 ABI (`wasip1`).
    WasiP1,
}

impl Abi {
    /// Returns the canonical fourth target-triple component, or `""` for `Abi::Default`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "",
            Self::Gnu => "gnu",
            Self::Musl => "musl",
            Self::Android => "android",
            Self::Msvc => "msvc",
            Self::WasiP1 => "wasip1",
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
    /// WebAssembly relocatable object format (`tool-conventions` Linking v2).
    Wasm,
}

impl ObjectFormat {
    /// Returns a human-readable lowercase format identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MachO => "mach-o",
            Self::Elf => "elf",
            Self::Coff => "coff",
            Self::Wasm => "wasm",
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
    /// Callee preserves only the frame record, and arguments start in the registers other
    /// calls preserve, so a chain of tail calls never saves or restores anything.
    PreserveNone,
    /// Naked function with no compiler-generated prologue or epilogue.
    Naked,
    /// WebAssembly C/basic ABI calling convention.
    Wasm,
    /// Microsoft x64 `__vectorcall` calling convention (`xmm0..xmm5` vector/HVA args, `xmm0..xmm3` returns).
    Vectorcall,
    /// UEFI calling convention (`Win64` on x86-64, `Aapcs64` on AArch64).
    EfiApi,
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
            Self::PreserveNone => "preserve-none",
            Self::Naked => "naked",
            Self::Wasm => "wasm",
            Self::Vectorcall => "vectorcall",
            Self::EfiApi => "efiapi",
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
    /// Scalable Vector Extension (`FEAT_SVE`).
    pub sve: bool,
    /// Scalable Vector Extension 2 (`FEAT_SVE2`).
    pub sve2: bool,
    /// SVE single-precision floating-point matrix multiply (`FEAT_F32MM`).
    pub f32mm: bool,
    /// SVE double-precision floating-point matrix multiply (`FEAT_F64MM`).
    pub f64mm: bool,
    /// Int8 matrix multiply-accumulate (`FEAT_I8MM`).
    pub i8mm: bool,
    /// SVE2 AES cryptographic extension (`FEAT_SVE_AES`).
    pub sve2_aes: bool,
    /// SVE2 SM4 cryptographic extension (`FEAT_SVE_SM4`).
    pub sve2_sm4: bool,
    /// SVE2 SHA3 cryptographic extension (`FEAT_SVE_SHA3`).
    pub sve2_sha3: bool,
    /// SVE2 bit permutation extension (`FEAT_SVE_BitPerm`).
    pub sve2_bitperm: bool,
    /// Large System Extensions 2 single-copy atomic 16-byte loads/stores (`LDP`/`STP`, FEAT_LSE2).
    pub lse2: bool,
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
            sve: false,
            sve2: false,
            f32mm: false,
            f64mm: false,
            i8mm: false,
            sve2_aes: false,
            sve2_sm4: false,
            sve2_sha3: false,
            sve2_bitperm: false,
            lse2: false,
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
            sve: false,
            sve2: false,
            f32mm: false,
            f64mm: false,
            i8mm: false,
            sve2_aes: false,
            sve2_sm4: false,
            sve2_sha3: false,
            sve2_bitperm: false,
            lse2: true,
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
            sve,
            sve2,
            f32mm,
            f64mm,
            i8mm,
            sve2_aes,
            sve2_sm4,
            sve2_sha3,
            sve2_bitperm,
            lse2,
        } = *self;
        (!neon || superset.neon)
            && (!dotprod || superset.dotprod)
            && (!lse || superset.lse)
            && (!fp16 || superset.fp16)
            && (!crc || superset.crc)
            && (!sha2 || superset.sha2)
            && (!rcpc || superset.rcpc)
            && (!sve || superset.sve)
            && (!sve2 || superset.sve2)
            && (!f32mm || superset.f32mm)
            && (!f64mm || superset.f64mm)
            && (!i8mm || superset.i8mm)
            && (!sve2_aes || superset.sve2_aes)
            && (!sve2_sm4 || superset.sve2_sm4)
            && (!sve2_sha3 || superset.sve2_sha3)
            && (!sve2_bitperm || superset.sve2_bitperm)
            && (!lse2 || superset.lse2)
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
            sve,
            sve2,
            f32mm,
            f64mm,
            i8mm,
            sve2_aes,
            sve2_sm4,
            sve2_sha3,
            sve2_bitperm,
            lse2,
        } = *self;
        Self {
            neon: neon || other.neon,
            dotprod: dotprod || other.dotprod,
            lse: lse || other.lse,
            fp16: fp16 || other.fp16,
            crc: crc || other.crc,
            sha2: sha2 || other.sha2,
            rcpc: rcpc || other.rcpc,
            sve: sve || other.sve,
            sve2: sve2 || other.sve2,
            f32mm: f32mm || other.f32mm,
            f64mm: f64mm || other.f64mm,
            i8mm: i8mm || other.i8mm,
            sve2_aes: sve2_aes || other.sve2_aes,
            sve2_sm4: sve2_sm4 || other.sve2_sm4,
            sve2_sha3: sve2_sha3 || other.sve2_sha3,
            sve2_bitperm: sve2_bitperm || other.sve2_bitperm,
            lse2: lse2 || other.lse2,
        }
    }

    /// Returns a feature set containing only features enabled in both `self` or `other`.
    pub const fn intersection(&self, other: &Self) -> Self {
        let Self {
            neon,
            dotprod,
            lse,
            fp16,
            crc,
            sha2,
            rcpc,
            sve,
            sve2,
            f32mm,
            f64mm,
            i8mm,
            sve2_aes,
            sve2_sm4,
            sve2_sha3,
            sve2_bitperm,
            lse2,
        } = *self;
        Self {
            neon: neon && other.neon,
            dotprod: dotprod && other.dotprod,
            lse: lse && other.lse,
            fp16: fp16 && other.fp16,
            crc: crc && other.crc,
            sha2: sha2 && other.sha2,
            rcpc: rcpc && other.rcpc,
            sve: sve && other.sve,
            sve2: sve2 && other.sve2,
            f32mm: f32mm && other.f32mm,
            f64mm: f64mm && other.f64mm,
            i8mm: i8mm && other.i8mm,
            sve2_aes: sve2_aes && other.sve2_aes,
            sve2_sm4: sve2_sm4 && other.sve2_sm4,
            sve2_sha3: sve2_sha3 && other.sve2_sha3,
            sve2_bitperm: sve2_bitperm && other.sve2_bitperm,
            lse2: lse2 && other.lse2,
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
                sve: std::arch::is_aarch64_feature_detected!("sve"),
                sve2: std::arch::is_aarch64_feature_detected!("sve2"),
                f32mm: std::arch::is_aarch64_feature_detected!("f32mm"),
                f64mm: std::arch::is_aarch64_feature_detected!("f64mm"),
                i8mm: std::arch::is_aarch64_feature_detected!("i8mm"),
                sve2_aes: std::arch::is_aarch64_feature_detected!("sve2-aes"),
                sve2_sm4: std::arch::is_aarch64_feature_detected!("sve2-sm4"),
                sve2_sha3: std::arch::is_aarch64_feature_detected!("sve2-sha3"),
                sve2_bitperm: std::arch::is_aarch64_feature_detected!("sve2-bitperm"),
                lse2: std::arch::is_aarch64_feature_detected!("lse2"),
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
    /// AVX-VNNI (VEX-encoded 128/256-bit `VPDPBUSD`, `VPDPWSSD`).
    pub avx_vnni: bool,
    /// AVX-512 Vector Neural Network Instructions (`VPDPBUSD`, `VPDPWSSD`).
    pub avx512_vnni: bool,
    /// AVX-512 BFloat16 dot product and conversions (`VDPBF16PS`, `VCVTNEPS2BF16`).
    pub avx512_bf16: bool,
    /// AVX-512 Vector Byte Manipulation Instructions 2 (`VPCOMPRESSB/W`, `VPSHLD/VPSHRD`).
    pub avx512_vbmi2: bool,
    /// AVX-IFMA (VEX-encoded 128/256-bit `VPMADD52LUQ`, `VPMADD52HUQ`).
    pub avx_ifma: bool,
    /// AVX-512 Integer Fused Multiply-Add (`VPMADD52LUQ`, `VPMADD52HUQ`).
    pub avx512_ifma: bool,
    /// 16-byte compare-and-swap (`CMPXCHG16B`, x86-64-v2 baseline).
    pub cx16: bool,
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
            avx_vnni: false,
            avx512_vnni: false,
            avx512_bf16: false,
            avx512_vbmi2: false,
            avx_ifma: false,
            avx512_ifma: false,
            cx16: false,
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
            cx16: true,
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
            avx_vnni,
            avx512_vnni,
            avx512_bf16,
            avx512_vbmi2,
            avx_ifma,
            avx512_ifma,
            cx16,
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
            && (!avx_vnni || superset.avx_vnni)
            && (!avx512_vnni || superset.avx512_vnni)
            && (!avx512_bf16 || superset.avx512_bf16)
            && (!avx512_vbmi2 || superset.avx512_vbmi2)
            && (!avx_ifma || superset.avx_ifma)
            && (!avx512_ifma || superset.avx512_ifma)
            && (!cx16 || superset.cx16)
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
            avx_vnni,
            avx512_vnni,
            avx512_bf16,
            avx512_vbmi2,
            avx_ifma,
            avx512_ifma,
            cx16,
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
            avx_vnni: avx_vnni || other.avx_vnni,
            avx512_vnni: avx512_vnni || other.avx512_vnni,
            avx512_bf16: avx512_bf16 || other.avx512_bf16,
            avx512_vbmi2: avx512_vbmi2 || other.avx512_vbmi2,
            avx_ifma: avx_ifma || other.avx_ifma,
            avx512_ifma: avx512_ifma || other.avx512_ifma,
            cx16: cx16 || other.cx16,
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
            avx_vnni,
            avx512_vnni,
            avx512_bf16,
            avx512_vbmi2,
            avx_ifma,
            avx512_ifma,
            cx16,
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
            avx_vnni: avx_vnni && other.avx_vnni,
            avx512_vnni: avx512_vnni && other.avx512_vnni,
            avx512_bf16: avx512_bf16 && other.avx512_bf16,
            avx512_vbmi2: avx512_vbmi2 && other.avx512_vbmi2,
            avx_ifma: avx_ifma && other.avx_ifma,
            avx512_ifma: avx512_ifma && other.avx512_ifma,
            cx16: cx16 && other.cx16,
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

    /// Returns `true` if VEX AVX-VNNI is supported by both CPU and OS save-state.
    pub const fn supports_avx_vnni(self) -> bool {
        self.supports_avx2() && self.avx_vnni
    }

    /// Returns `true` if EVEX AVX-512 VNNI is supported by both CPU and OS save-state.
    pub const fn supports_avx512_vnni(self) -> bool {
        self.supports_avx512() && self.avx512_vnni
    }

    /// Returns `true` if AVX-512 BF16 is supported by both CPU and OS save-state.
    pub const fn supports_avx512_bf16(self) -> bool {
        self.supports_avx512() && self.avx512_bf16
    }

    /// Returns `true` if AVX-512 VBMI2 is supported by both CPU and OS save-state.
    pub const fn supports_avx512_vbmi2(self) -> bool {
        self.supports_avx512() && self.avx512_vbmi2
    }

    /// Returns `true` if VEX AVX-IFMA is supported by both CPU and OS save-state.
    pub const fn supports_avx_ifma(self) -> bool {
        self.supports_avx2() && self.avx_ifma
    }

    /// Returns `true` if EVEX AVX-512 IFMA is supported by both CPU and OS save-state.
    pub const fn supports_avx512_ifma(self) -> bool {
        self.supports_avx512() && self.avx512_ifma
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
                avx_vnni: avx2 && std::arch::is_x86_feature_detected!("avxvnni"),
                avx512_vnni: avx512f && std::arch::is_x86_feature_detected!("avx512vnni"),
                avx512_bf16: avx512f && std::arch::is_x86_feature_detected!("avx512bf16"),
                avx512_vbmi2: avx512f && std::arch::is_x86_feature_detected!("avx512vbmi2"),
                avx_ifma: avx2 && std::arch::is_x86_feature_detected!("avxifma"),
                avx512_ifma: avx512f && std::arch::is_x86_feature_detected!("avx512ifma"),
                cx16: std::arch::is_x86_feature_detected!("cmpxchg16b"),
                xsave_xgetbv: avx || avx2 || avx512f,
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self::baseline()
        }
    }
}

/// WebAssembly ISA feature flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct WasmFeatures {
    /// Fixed-width 128-bit SIMD (`v128`).
    pub simd128: bool,
    /// Bulk memory operations (`memory.copy`, `memory.fill`, `memory.init`).
    pub bulk_memory: bool,
    /// Sign-extension operators (`i32.extend8_s`, `i32.extend16_s`, `i64.extend8_s`, `i64.extend16_s`, `i64.extend32_s`).
    pub sign_ext: bool,
    /// Non-trapping float-to-int saturating conversions (`i32.trunc_sat_f32_s`, etc.).
    pub nontrapping_fptoint: bool,
    /// Imported/exported mutable globals (required for `env.__stack_pointer`).
    pub mutable_globals: bool,
    /// Multi-value function returns and block types.
    pub multivalue: bool,
    /// Reference types (`funcref`, `externref`, multiple tables).
    pub reference_types: bool,
    /// Proper tail calls (`return_call`, `return_call_indirect`).
    pub tail_call: bool,
    /// Relaxed SIMD instructions (`relaxed-simd`).
    pub relaxed_simd: bool,
    /// Shared-memory atomic operations (`threads` / `atomics`).
    pub atomics: bool,
    /// Native WebAssembly exception handling (`exception-handling`).
    pub exception_handling: bool,
}

impl WasmFeatures {
    /// Baseline WebAssembly feature set for modern `wasm32-wasip1` / `wasm32-unknown-unknown`.
    pub const fn baseline() -> Self {
        Self {
            simd128: false,
            bulk_memory: true,
            sign_ext: true,
            nontrapping_fptoint: true,
            mutable_globals: true,
            multivalue: true,
            reference_types: false,
            tail_call: false,
            relaxed_simd: false,
            atomics: false,
            exception_handling: false,
        }
    }

    /// Returns `true` if every feature enabled in `self` is also enabled in `superset`.
    pub const fn is_subset_of(&self, superset: &Self) -> bool {
        let Self {
            simd128,
            bulk_memory,
            sign_ext,
            nontrapping_fptoint,
            mutable_globals,
            multivalue,
            reference_types,
            tail_call,
            relaxed_simd,
            atomics,
            exception_handling,
        } = *self;
        (!simd128 || superset.simd128)
            && (!bulk_memory || superset.bulk_memory)
            && (!sign_ext || superset.sign_ext)
            && (!nontrapping_fptoint || superset.nontrapping_fptoint)
            && (!mutable_globals || superset.mutable_globals)
            && (!multivalue || superset.multivalue)
            && (!reference_types || superset.reference_types)
            && (!tail_call || superset.tail_call)
            && (!relaxed_simd || superset.relaxed_simd)
            && (!atomics || superset.atomics)
            && (!exception_handling || superset.exception_handling)
    }

    /// Returns a feature set containing every feature enabled in either `self` or `other`.
    pub const fn union(&self, other: &Self) -> Self {
        let Self {
            simd128,
            bulk_memory,
            sign_ext,
            nontrapping_fptoint,
            mutable_globals,
            multivalue,
            reference_types,
            tail_call,
            relaxed_simd,
            atomics,
            exception_handling,
        } = *self;
        Self {
            simd128: simd128 || other.simd128,
            bulk_memory: bulk_memory || other.bulk_memory,
            sign_ext: sign_ext || other.sign_ext,
            nontrapping_fptoint: nontrapping_fptoint || other.nontrapping_fptoint,
            mutable_globals: mutable_globals || other.mutable_globals,
            multivalue: multivalue || other.multivalue,
            reference_types: reference_types || other.reference_types,
            tail_call: tail_call || other.tail_call,
            relaxed_simd: relaxed_simd || other.relaxed_simd,
            atomics: atomics || other.atomics,
            exception_handling: exception_handling || other.exception_handling,
        }
    }

    /// Returns a feature set containing only features enabled in both `self` and `other`.
    pub const fn intersection(&self, other: &Self) -> Self {
        let Self {
            simd128,
            bulk_memory,
            sign_ext,
            nontrapping_fptoint,
            mutable_globals,
            multivalue,
            reference_types,
            tail_call,
            relaxed_simd,
            atomics,
            exception_handling,
        } = *self;
        Self {
            simd128: simd128 && other.simd128,
            bulk_memory: bulk_memory && other.bulk_memory,
            sign_ext: sign_ext && other.sign_ext,
            nontrapping_fptoint: nontrapping_fptoint && other.nontrapping_fptoint,
            mutable_globals: mutable_globals && other.mutable_globals,
            multivalue: multivalue && other.multivalue,
            reference_types: reference_types && other.reference_types,
            tail_call: tail_call && other.tail_call,
            relaxed_simd: relaxed_simd && other.relaxed_simd,
            atomics: atomics && other.atomics,
            exception_handling: exception_handling && other.exception_handling,
        }
    }

    /// Returns the widest SIMD register tier usable with these features.
    pub const fn max_simd_width(self) -> SimdWidth {
        if self.simd128 {
            SimdWidth::V128
        } else {
            SimdWidth::Scalar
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
    /// Feature flags for 32-bit WebAssembly targets.
    Wasm32(WasmFeatures),
}

impl CpuFeatures {
    /// Returns the baseline CPU features guaranteed by the `(arch, os)` target platform.
    pub const fn baseline_for(arch: Arch, os: Os) -> Self {
        match (arch, os) {
            (Arch::AArch64, Os::MacOs) => Self::AArch64(Arm64Features::apple_silicon()),
            (Arch::AArch64, _) => Self::AArch64(Arm64Features::baseline()),
            (Arch::X86_64, _) => Self::X86_64(X86_64Features::baseline()),
            (Arch::Wasm32, _) => Self::Wasm32(WasmFeatures::baseline()),
        }
    }

    /// Returns the architecture associated with this feature set.
    pub const fn arch(self) -> Arch {
        match self {
            Self::AArch64(_) => Arch::AArch64,
            Self::X86_64(_) => Arch::X86_64,
            Self::Wasm32(_) => Arch::Wasm32,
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
            (Self::Wasm32(a), Self::Wasm32(b)) => a.is_subset_of(b),
            _ => false,
        }
    }

    /// Returns the union of two same-architecture feature sets, or `None` on mismatch.
    pub const fn union(&self, other: &Self) -> Option<Self> {
        match (self, other) {
            (Self::AArch64(a), Self::AArch64(b)) => Some(Self::AArch64(a.union(b))),
            (Self::X86_64(a), Self::X86_64(b)) => Some(Self::X86_64(a.union(b))),
            (Self::Wasm32(a), Self::Wasm32(b)) => Some(Self::Wasm32(a.union(b))),
            _ => None,
        }
    }

    /// Returns the intersection of two same-architecture feature sets, or `None` on mismatch.
    pub const fn intersection(&self, other: &Self) -> Option<Self> {
        match (self, other) {
            (Self::AArch64(a), Self::AArch64(b)) => Some(Self::AArch64(a.intersection(b))),
            (Self::X86_64(a), Self::X86_64(b)) => Some(Self::X86_64(a.intersection(b))),
            (Self::Wasm32(a), Self::Wasm32(b)) => Some(Self::Wasm32(a.intersection(b))),
            _ => None,
        }
    }

    /// Returns the widest usable SIMD register width for this feature set.
    pub const fn max_simd_width(self) -> SimdWidth {
        match self {
            Self::AArch64(f) => f.max_simd_width(),
            Self::X86_64(f) => f.max_simd_width(),
            Self::Wasm32(f) => f.max_simd_width(),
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
        let valid_combo = matches!(
            (arch, os, abi),
            (Arch::AArch64 | Arch::X86_64, Os::MacOs, Abi::Default)
                | (Arch::AArch64 | Arch::X86_64, Os::Linux, Abi::Gnu | Abi::Musl | Abi::Android)
                | (Arch::AArch64 | Arch::X86_64, Os::Windows, Abi::Msvc | Abi::Gnu)
                | (Arch::Wasm32, Os::Wasi, Abi::WasiP1)
                | (Arch::Wasm32, Os::Unknown, Abi::Default)
        );
        if !valid_combo {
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
    /// `x86_64-pc-windows-msvc`, `wasm32-wasip1`, `wasm32-unknown-unknown`).
    pub fn parse(triple: &str) -> Result<Self, TargetParseError> {
        let parts: Vec<&str> = triple.split('-').collect();
        if parts.iter().any(|p| p.is_empty()) {
            return Err(TargetParseError::InvalidFormat(triple.to_owned()));
        }

        // 2-part canonical WASI triple: `wasm32-wasip1`
        if parts.len() == 2 {
            let arch = Arch::parse(parts[0])?;
            if arch == Arch::Wasm32 && parts[1] == "wasip1" {
                return Self::from_parts(Arch::Wasm32, Os::Wasi, Abi::WasiP1);
            }
            return Err(TargetParseError::InvalidFormat(triple.to_owned()));
        }

        if parts.len() != 3 && parts.len() != 4 {
            return Err(TargetParseError::InvalidFormat(triple.to_owned()));
        }

        let arch = Arch::parse(parts[0])?;
        let vendor = parts[1];

        // Android triples carry no vendor: `aarch64-linux-android`.
        if parts[1..] == ["linux", "android"] {
            return Self::from_parts(arch, Os::Linux, Abi::Android);
        }

        // 3-part Wasm triples: `wasm32-unknown-unknown` and `wasm32-unknown-wasip1`
        if arch == Arch::Wasm32 && parts.len() == 3 {
            if vendor != "unknown" {
                let os = match parts[2] {
                    "wasip1" | "wasi" => Os::Wasi,
                    _ => Os::Unknown,
                };
                return Err(TargetParseError::InvalidVendor {
                    vendor: vendor.to_owned(),
                    os,
                });
            }
            return match parts[2] {
                "unknown" => Self::from_parts(Arch::Wasm32, Os::Unknown, Abi::Default),
                "wasip1" => Self::from_parts(Arch::Wasm32, Os::Wasi, Abi::WasiP1),
                other => Err(TargetParseError::UnknownOs(other.to_owned())),
            };
        }

        let os = match parts[2] {
            "darwin" => Os::MacOs,
            "linux" => Os::Linux,
            "windows" => Os::Windows,
            "wasi" => Os::Wasi,
            "unknown" => Os::Unknown,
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
            (Os::Linux, Some("android")) => Abi::Android,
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
            (Os::Windows, Some("gnu" | "gnullvm")) => Abi::Gnu,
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
            (Os::Wasi, Some("wasip1")) => Abi::WasiP1,
            (Os::Wasi, Some(other)) => {
                return Err(TargetParseError::InvalidAbi {
                    abi: other.to_owned(),
                    os,
                });
            }
            (Os::Wasi, None) => {
                return Err(TargetParseError::InvalidAbi {
                    abi: String::new(),
                    os,
                });
            }
            (Os::Unknown, None) => Abi::Default,
            (Os::Unknown, Some(extra)) => {
                return Err(TargetParseError::InvalidAbi {
                    abi: extra.to_owned(),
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
            Os::Wasi | Os::Unknown => ObjectFormat::Wasm,
        }
    }

    /// Returns the concrete C ABI calling convention for this target.
    pub const fn default_c_call_conv(&self) -> CallingConv {
        match (self.arch, self.os) {
            (Arch::AArch64, Os::MacOs) => CallingConv::AppleAapcs64,
            (Arch::AArch64, _) => CallingConv::Aapcs64,
            (Arch::X86_64, Os::Windows) => CallingConv::Win64,
            (Arch::X86_64, _) => CallingConv::SysV64,
            (Arch::Wasm32, _) => CallingConv::Wasm,
        }
    }

    /// Returns the pointer width in bytes (`8` for 64-bit targets, `4` for `wasm32`).
    pub const fn pointer_bytes(&self) -> usize {
        self.arch.pointer_bytes()
    }

    /// Returns the pointer width in bits (`64` for 64-bit targets, `32` for `wasm32`).
    pub const fn pointer_bits(&self) -> usize {
        self.arch.pointer_bits()
    }

    /// Returns the required stack pointer alignment in bytes at call boundaries (`16`).
    pub const fn stack_alignment(&self) -> usize {
        match self.arch {
            Arch::AArch64 | Arch::X86_64 | Arch::Wasm32 => 16,
        }
    }

    /// Returns the ABI-guaranteed red-zone size below SP in bytes (`128` on SysV64 and Apple ARM64, `0` elsewhere).
    pub const fn red_zone_bytes(&self) -> usize {
        match self.default_c_call_conv() {
            CallingConv::SysV64 | CallingConv::AppleAapcs64 => 128,
            _ => 0,
        }
    }

    /// Whether AArch64 code must leave `x18` alone: Apple and Windows keep thread state in it,
    /// Android its shadow call stack. Elsewhere it is an ordinary temporary.
    pub const fn reserves_x18(&self) -> bool {
        !matches!((self.os, self.abi), (Os::Linux, Abi::Gnu | Abi::Musl))
    }

    /// Returns `true` if the target uses Windows SEH (`.pdata` / `.xdata`) unwind tables.
    pub const fn uses_seh(&self) -> bool {
        matches!(self.os, Os::Windows)
    }

    /// Returns `true` if the target uses MSVC C++ SEH (`__CxxFrameHandler3` funclets + `FuncInfo`).
    pub const fn uses_msvc_seh(&self) -> bool {
        matches!((self.os, self.abi), (Os::Windows, Abi::Msvc))
    }

    /// Returns `true` if the target uses MinGW/GCC SEH (`__gcc_personality_seh0` + Itanium LSDA in `.xdata`).
    pub const fn uses_gcc_seh(&self) -> bool {
        matches!((self.os, self.abi), (Os::Windows, Abi::Gnu))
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

    /// Returns the leading linker symbol prefix (`"_"` on Mach-O, `""` on ELF, COFF, and Wasm).
    pub const fn symbol_prefix(&self) -> &'static str {
        match self.object_format() {
            ObjectFormat::MachO => "_",
            ObjectFormat::Elf | ObjectFormat::Coff | ObjectFormat::Wasm => "",
        }
    }

    /// Returns the widest usable SIMD vector width permitted by this target's CPU features.
    pub const fn max_simd_width(&self) -> SimdWidth {
        self.features.max_simd_width()
    }

    /// Returns `true` if the target's system C math library reliably provides full
    /// binary128 (`*f128` / `__addtf3`) support (Linux GNU / glibc).
    pub const fn has_reliable_f128_math(&self) -> bool {
        matches!((self.os, self.abi), (Os::Linux, Abi::Gnu))
    }
}

impl fmt::Display for TargetSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.arch == Arch::Wasm32 && self.os == Os::Wasi && self.abi == Abi::WasiP1 {
            return f.write_str("wasm32-wasip1");
        }
        let vendor = self.os.canonical_vendor();
        match self.abi {
            Abi::Default => write!(f, "{}-{}-{}", self.arch, vendor, self.os),
            Abi::Android => write!(f, "{}-{}-{}", self.arch, self.os, self.abi),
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
mod tests;
