//! Format-neutral object file input model for `wz-obj`.
//!
//! All backends (ELF64, Mach-O 64, PE/COFF 64) consume this target-neutral
//! representation after pre-emission validation and optional ICF / read-only
//! data folding.

use std::fmt;

use wz_target::{Arch, ObjectFormat, TargetSpec};

/// Standard MSVC C++ exception handling `FuncInfo` magic number (`0x19930522`).
pub const MSVC_EH_MAGIC_NUMBER: u32 = 0x1993_0522;

/// Apple ARM64 compact unwind mode: frameless leaf or stack-immediate frame.
pub const UNWIND_ARM64_MODE_FRAMELESS: u32 = 0x0200_0000;
/// Apple ARM64 compact unwind mode: fall back to DWARF `__TEXT,__eh_frame` FDE.
pub const UNWIND_ARM64_MODE_DWARF: u32 = 0x0300_0000;
/// Apple ARM64 compact unwind mode: standard FP/LR frame.
pub const UNWIND_ARM64_MODE_FRAME: u32 = 0x0400_0000;
/// Apple ARM64 compact unwind mode mask.
pub const UNWIND_ARM64_MODE_MASK: u32 = 0x0f00_0000;

/// Apple x86-64 compact unwind mode: standard RBP frame.
pub const UNWIND_X86_64_MODE_RBP_FRAME: u32 = 0x0100_0000;
/// Apple x86-64 compact unwind mode: frameless with immediate stack size.
pub const UNWIND_X86_64_MODE_STACK_IMMD: u32 = 0x0200_0000;
/// Apple x86-64 compact unwind mode: frameless with indirect stack size.
pub const UNWIND_X86_64_MODE_STACK_IND: u32 = 0x0300_0000;
/// Apple x86-64 compact unwind mode: fall back to DWARF `__TEXT,__eh_frame` FDE.
pub const UNWIND_X86_64_MODE_DWARF: u32 = 0x0400_0000;
/// Apple x86-64 compact unwind mode mask.
pub const UNWIND_X86_64_MODE_MASK: u32 = 0x0f00_0000;

/// Apple compact unwind flag indicating an LSDA pointer is present.
pub const UNWIND_HAS_LSDA: u32 = 0x4000_0000;

/// Errors returned by pre-emission validation or format encoding.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ObjectError {
    /// The target argument passed to [`crate::write_object`] did not match `module.target`.
    TargetMismatch { expected: String, actual: String },
    /// A symbol had an empty name (or empty after stripping leading `\x01`).
    EmptySymbolName { symbol: ObjSymbolId },
    /// A symbol name contained invalid characters (such as interior NUL bytes).
    InvalidSymbolName {
        symbol: ObjSymbolId,
        name: String,
        reason: String,
    },
    /// The same [`ObjSymbolId`] appeared more than once across functions, data, and externs.
    DuplicateSymbolId { symbol: ObjSymbolId },
    /// Two declarations resolved to the same linker symbol name.
    DuplicateSymbolName { name: String },
    /// A relocation, personality, handler, or unwind entry referenced an undeclared symbol ID.
    UnresolvedSymbol { symbol: ObjSymbolId, context: String },
    /// A symbol used a linkage variant invalid for its declaration context.
    InvalidLinkage {
        symbol: ObjSymbolId,
        linkage: Linkage,
        reason: String,
    },
    /// A symbol combined an incompatible linkage and visibility (e.g., `Local` + `Protected`).
    InvalidVisibility {
        symbol: ObjSymbolId,
        linkage: Linkage,
        visibility: Visibility,
    },
    /// `weak_import` was set on a non-external symbol.
    InvalidWeakImport {
        symbol: ObjSymbolId,
        linkage: Linkage,
    },
    /// A symbol's [`SymbolKind`] did not match its [`SectionKind`].
    InvalidSectionForSymbolKind {
        symbol: ObjSymbolId,
        kind: SymbolKind,
        section: SectionKind,
    },
    /// Alignment was zero, not a power of two, or exceeded format limits.
    InvalidAlignment {
        symbol: ObjSymbolId,
        align: u32,
        reason: String,
    },
    /// A BSS / zero-fill object contained initialized bytes or relocations.
    InvalidBssPayload {
        symbol: ObjSymbolId,
        bytes_len: usize,
        relocs_len: usize,
    },
    /// A BSS / zero-fill object or section exceeded format or safety size limits.
    InvalidBssSize {
        symbol: ObjSymbolId,
        size: u64,
        reason: String,
    },
    /// A literal pool item had an invalid byte size for its fixed-width literal section.
    InvalidLiteralSize {
        symbol: ObjSymbolId,
        section: SectionKind,
        bytes_len: usize,
    },
    /// A relocation footprint `[offset, offset + width)` overflowed or exceeded payload length.
    RelocationOutOfBounds {
        symbol: ObjSymbolId,
        offset: u32,
        width: u32,
        payload_len: usize,
    },
    /// A relocation offset did not meet architecture alignment requirements.
    RelocationMisaligned {
        symbol: ObjSymbolId,
        offset: u32,
        required_align: u32,
        kind: RelocKind,
    },
    /// A relocation kind is unsupported for the target architecture or object format.
    UnsupportedRelocation {
        symbol: ObjSymbolId,
        kind: RelocKind,
        target: String,
    },
    /// A relocation addend was out of range or unsupported for the target format.
    InvalidRelocationAddend {
        symbol: ObjSymbolId,
        kind: RelocKind,
        addend: i64,
        reason: String,
    },
    /// A paired relocation constraint (such as Mach-O `Subtractor64` + `Abs64`) was violated.
    InvalidRelocationPairing {
        symbol: ObjSymbolId,
        offset: u32,
        reason: String,
    },
    /// An unwind descriptor was structurally invalid for the target.
    InvalidUnwindRecord {
        symbol: ObjSymbolId,
        reason: String,
    },
    /// Debug metadata failed validation (e.g., duplicate type IDs or out-of-range offsets).
    InvalidDebugInfo { reason: String },
    /// A custom section name or section override was empty or exceeded format limits.
    InvalidSectionName {
        symbol: ObjSymbolId,
        section: String,
        reason: String,
    },
    /// Underlying format emission failed.
    EmitError(String),
}

/// Alias matching the specification document name (`ObjError`).
pub type ObjError = ObjectError;

impl fmt::Display for ObjectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TargetMismatch { expected, actual } => {
                write!(
                    f,
                    "target mismatch: write_object expected {expected}, module has {actual}"
                )
            }
            Self::EmptySymbolName { symbol } => {
                write!(f, "symbol {:?} has an empty linker name", symbol)
            }
            Self::InvalidSymbolName {
                symbol,
                name,
                reason,
            } => {
                write!(f, "invalid symbol name {:?} for {:?}: {reason}", name, symbol)
            }
            Self::DuplicateSymbolId { symbol } => {
                write!(f, "duplicate symbol id {:?}", symbol)
            }
            Self::DuplicateSymbolName { name } => {
                write!(f, "duplicate symbol name {:?}", name)
            }
            Self::UnresolvedSymbol { symbol, context } => {
                write!(f, "unresolved symbol {:?} referenced by {context}", symbol)
            }
            Self::InvalidLinkage {
                symbol,
                linkage,
                reason,
            } => {
                write!(
                    f,
                    "invalid linkage {:?} for symbol {:?}: {reason}",
                    linkage, symbol
                )
            }
            Self::InvalidVisibility {
                symbol,
                linkage,
                visibility,
            } => {
                write!(
                    f,
                    "invalid visibility {:?} for {:?} symbol {:?}",
                    visibility, linkage, symbol
                )
            }
            Self::InvalidWeakImport { symbol, linkage } => {
                write!(
                    f,
                    "weak_import is only valid for external symbols, not {:?} on {:?}",
                    linkage, symbol
                )
            }
            Self::InvalidSectionForSymbolKind {
                symbol,
                kind,
                section,
            } => {
                write!(
                    f,
                    "symbol {:?} of kind {:?} cannot be placed in section {:?}",
                    symbol, kind, section
                )
            }
            Self::InvalidAlignment {
                symbol,
                align,
                reason,
            } => {
                write!(
                    f,
                    "invalid alignment {align} for symbol {:?}: {reason}",
                    symbol
                )
            }
            Self::InvalidBssPayload {
                symbol,
                bytes_len,
                relocs_len,
            } => {
                write!(
                    f,
                    "BSS symbol {:?} must have empty bytes and relocs (got {bytes_len} bytes, {relocs_len} relocs)",
                    symbol
                )
            }
            Self::InvalidBssSize {
                symbol,
                size,
                reason,
            } => {
                write!(
                    f,
                    "invalid BSS size {size} for symbol {:?}: {reason}",
                    symbol
                )
            }
            Self::InvalidLiteralSize {
                symbol,
                section,
                bytes_len,
            } => {
                write!(
                    f,
                    "literal pool symbol {:?} in {:?} has invalid size {bytes_len}",
                    symbol, section
                )
            }
            Self::RelocationOutOfBounds {
                symbol,
                offset,
                width,
                payload_len,
            } => {
                write!(
                    f,
                    "relocation at offset {offset} with width {width} exceeds payload length {payload_len} in {:?}",
                    symbol
                )
            }
            Self::RelocationMisaligned {
                symbol,
                offset,
                required_align,
                kind,
            } => {
                write!(
                    f,
                    "relocation {:?} at offset {offset} in {:?} requires {required_align}-byte alignment",
                    kind, symbol
                )
            }
            Self::UnsupportedRelocation {
                symbol,
                kind,
                target,
            } => {
                write!(
                    f,
                    "relocation {:?} in {:?} is unsupported for target {target}",
                    kind, symbol
                )
            }
            Self::InvalidRelocationAddend {
                symbol,
                kind,
                addend,
                reason,
            } => {
                write!(
                    f,
                    "invalid addend {addend} for relocation {:?} in {:?}: {reason}",
                    kind, symbol
                )
            }
            Self::InvalidRelocationPairing {
                symbol,
                offset,
                reason,
            } => {
                write!(
                    f,
                    "invalid relocation pairing at offset {offset} in {:?}: {reason}",
                    symbol
                )
            }
            Self::InvalidUnwindRecord { symbol, reason } => {
                write!(f, "invalid unwind record for {:?}: {reason}", symbol)
            }
            Self::InvalidDebugInfo { reason } => {
                write!(f, "invalid debug info: {reason}")
            }
            Self::InvalidSectionName {
                symbol,
                section,
                reason,
            } => {
                write!(
                    f,
                    "invalid section name {:?} for {:?}: {reason}",
                    section, symbol
                )
            }
            Self::EmitError(msg) => write!(f, "object emission error: {msg}"),
        }
    }
}

impl std::error::Error for ObjectError {}

/// Debug format selection for object emission.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum DebugFormat {
    /// Suppress all debug sections even if [`ObjectModule::debug_info`] is `Some`.
    None,
    /// Emit DWARF debug sections (`.debug_*` / `__DWARF,__debug_*`).
    Dwarf,
    /// Emit Microsoft CodeView sections (`.debug$S` / `.debug$T`) on PE/COFF.
    CodeView,
    /// Select CodeView on Windows MSVC (or when `debug_info.emit_codeview` is set on COFF),
    /// and DWARF on ELF, Mach-O, and Windows GNU.
    #[default]
    Auto,
}

/// Code generation and container emission options.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct ObjectOptions {
    /// Emit platform unwind tables (`.eh_frame`, `__LD,__compact_unwind`, `.pdata`/`.xdata`).
    pub unwind_info: bool,
    /// Enable safe identical code folding (ICF) for non-address-significant functions.
    pub fold_identical: bool,
    /// Enable deduplication of immutable read-only data and literal pool constants.
    pub fold_rodata: bool,
    /// Enable non-cyclic `DataRelRo` folding (Tarjan SCC rounds) when `fold_rodata` is set.
    /// Defaults to `true` in [`ObjectOptions::default`]; `WzTargetMachine::emit_options` sets
    /// this to `opt_level.is_optimized()` so `-O0` runs only the fast `Rodata`-only pass.
    pub fold_relro: bool,
    /// Place `cold == true` functions into dedicated cold text sections.
    pub cold_section_split: bool,
    /// Emit `.llvm_addrsig` on ELF64 listing address-significant symbol indices.
    pub emit_addrsig: bool,
    /// Emit per-symbol sections for linker GC: budgeted PE/COFF COMDAT sections
    /// (`NoDuplicates` for non-weak functions and eligible data) for `link.exe /OPT:REF`,
    /// and ELF64 per-symbol `.text.<sym>` / `<section>.<sym>` sections for `--gc-sections`.
    pub emit_per_symbol_comdats: bool,
    /// Rewrite `Linkage::Local` user functions to linker-private `l_` names on Mach-O
    /// when debug info is disabled (for `-C strip=symbols`) so `ld64` strips them from
    /// `__LINKEDIT`. Defaults to `false` so backtraces and delta patching retain local
    /// function symbols.
    pub strip_local_symbols: bool,
    /// Debug section format selection.
    pub debug_format: DebugFormat,
    /// Optional Mach-O `LC_BUILD_VERSION` minimum OS version `(major, minor, patch)`.
    /// Defaults to `None` -> macOS `12.0.0` (`0x000c_0000`).
    pub macho_min_os: Option<(u16, u8, u8)>,
    /// Optional Mach-O `LC_BUILD_VERSION` SDK version `(major, minor, patch)`.
    /// Defaults to `None` -> macOS `12.0.0` (`0x000c_0000`).
    pub macho_sdk: Option<(u16, u8, u8)>,
    pub macho_platform: Option<u32>,
}

impl Default for ObjectOptions {
    fn default() -> Self {
        Self {
            unwind_info: true,
            fold_identical: false,
            fold_rodata: false,
            fold_relro: true,
            cold_section_split: false,
            emit_addrsig: true,
            emit_per_symbol_comdats: false,
            strip_local_symbols: false,
            debug_format: DebugFormat::Auto,
            macho_min_os: None,
            macho_sdk: None,
            macho_platform: None,
        }
    }
}

/// A zero-copy symbol alias or interior entry point bound to `(section, target_offset + offset)`
/// of a defined canonical function or data object (e.g., from pre-late bisimulation ICF or
/// `global_asm!` `.alt_entry` / interior labels).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct SymbolAlias {
    pub symbol: SymbolDecl,
    pub target: ObjSymbolId,
    pub offset: u64,
    pub alt_entry: bool,
}

/// Complete relocatable object module to validate and serialize.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ObjectModule {
    /// Target triple and platform ABI specification.
    pub target: TargetSpec,
    /// Default emission options for [`crate::emit_object`].
    pub options: ObjectOptions,
    /// Defined machine-code functions.
    pub functions: Vec<DefinedFunction>,
    /// Zero-byte function symbol aliases pointing to defined functions in [`Self::functions`].
    pub function_aliases: Vec<SymbolAlias>,
    /// Defined static data, constants, literals, BSS, and TLS objects.
    pub data: Vec<DataObject>,
    /// Zero-byte data symbol aliases pointing to defined objects in [`Self::data`].
    pub data_aliases: Vec<SymbolAlias>,
    /// Externally defined symbol declarations referenced by relocations or unwind records.
    pub extern_symbols: Vec<SymbolDecl>,
    /// Optional compilation-unit debug metadata.
    pub debug_info: Option<DebugInfo>,
    /// Optional default unwinding personality symbol (e.g., `rust_eh_personality`).
    pub personality: Option<ObjSymbolId>,
    /// Symbols marked `#[used]` whose containing sections must be retained by linker GC
    /// (e.g., `SHF_GNU_RETAIN` on ELF).
    pub retained_symbols: Vec<ObjSymbolId>,
    /// Symbols marked `dllexport` whose COFF `.drectve` section must emit `/EXPORT:<name>` (or `,DATA`).
    pub dllexport_symbols: Vec<ObjSymbolId>,
    /// Optional non-alloc `.wzir` (`__WZIR,__wzir` on Mach-O) payload holding a serialized
    /// `WZLT` v1 envelope for cross-crate LTO or lazy `.rlib` materialization.
    pub embedded_wzir: Option<Vec<u8>>,
}

impl ObjectModule {
    /// Creates an empty [`ObjectModule`] targeting `target` with default [`ObjectOptions`].
    pub fn new(target: TargetSpec) -> Self {
        Self {
            target,
            options: ObjectOptions::default(),
            functions: Vec::new(),
            function_aliases: Vec::new(),
            data: Vec::new(),
            data_aliases: Vec::new(),
            extern_symbols: Vec::new(),
            debug_info: None,
            personality: None,
            retained_symbols: Vec::new(),
            dllexport_symbols: Vec::new(),
            embedded_wzir: None,
        }
    }
}

/// Dense module-local symbol identifier.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ObjSymbolId(pub u32);

/// Symbol linkage binding.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum Linkage {
    Local,
    Global,
    Weak,
    Common,
    External,
    ExternalWeak,
}

/// Symbol visibility across shared object boundaries.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum Visibility {
    Default,
    Hidden,
    Protected,
}

/// Semantic symbol category.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum SymbolKind {
    Function,
    Data,
    Tls,
}

/// Declaration metadata for a defined or external symbol.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct SymbolDecl {
    pub id: ObjSymbolId,
    pub name: String,
    pub linkage: Linkage,
    pub visibility: Visibility,
    pub kind: SymbolKind,
    pub weak_import: bool,
    /// If `true`, bypass Mach-O leading `_` mangling. Names beginning with `\x01`
    /// also suppress leading `_` mangling with the `\x01` sentinel stripped.
    pub verbatim_name: bool,
}

impl SymbolDecl {
    /// Returns the stripped symbol name (removing a leading `\x01` sentinel if present)
    /// and whether Mach-O leading `_` prefixing should be bypassed.
    pub fn raw_name_and_verbatim(&self) -> (&str, bool) {
        if let Some(stripped) = self.name.strip_prefix('\x01') {
            (stripped, true)
        } else {
            (&self.name, self.verbatim_name)
        }
    }

    /// Computes the exact emitted linker symbol name for `format`.
    pub fn linker_name(&self, format: ObjectFormat) -> String {
        let (raw, verbatim) = self.raw_name_and_verbatim();
        match format {
            ObjectFormat::MachO if !verbatim => {
                let mut out = String::with_capacity(raw.len() + 1);
                out.push('_');
                out.push_str(raw);
                out
            }
            _ => raw.to_owned(),
        }
    }
}

/// Logical section placement kind.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum SectionKind {
    Text,
    TextCold,
    Rodata,
    RodataCString,
    Literal4,
    Literal8,
    Literal16,
    Data,
    DataRelRo,
    Bss,
    TlsData,
    TlsBss,
    InitArray,
    FiniArray,
    Custom(String),
}

impl SectionKind {
    /// Returns `true` if this section holds zero-initialized (`NOBITS`/`S_ZEROFILL`) storage.
    pub const fn is_bss(&self) -> bool {
        matches!(self, Self::Bss | Self::TlsBss)
    }

    /// Returns `true` if this section is an immutable constant / literal section eligible
    /// for `fold_rodata`.
    pub const fn is_foldable_rodata(&self) -> bool {
        matches!(
            self,
            Self::Rodata
                | Self::RodataCString
                | Self::Literal4
                | Self::Literal8
                | Self::Literal16
                | Self::DataRelRo
        )
    }

    /// Returns the fixed item width in bytes for literal pool sections (`4`, `8`, or `16`).
    pub const fn literal_width(&self) -> Option<usize> {
        match self {
            Self::Literal4 => Some(4),
            Self::Literal8 => Some(8),
            Self::Literal16 => Some(16),
            _ => None,
        }
    }

    /// Canonical sort rank matching Section 3.4 of the `wz-obj` specification.
    pub const fn canonical_rank(&self) -> u8 {
        match self {
            Self::Text => 0,
            Self::TextCold => 1,
            Self::Literal4 => 2,
            Self::Literal8 => 3,
            Self::Literal16 => 4,
            Self::RodataCString => 5,
            Self::Rodata => 6,
            Self::DataRelRo => 7,
            Self::Data => 8,
            Self::Bss => 9,
            Self::TlsData => 10,
            Self::TlsBss => 11,
            Self::InitArray => 12,
            Self::FiniArray => 13,
            Self::Custom(_) => 14,
        }
    }
}

/// A defined executable function.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DefinedFunction {
    pub symbol: SymbolDecl,
    pub bytes: Vec<u8>,
    pub align: u32,
    pub relocs: Vec<Relocation>,
    pub unwind: Option<UnwindRecord>,
    pub cold: bool,
    pub address_significant: bool,
    pub comdat: Option<String>,
    pub section_override: Option<String>,
    pub line_entries: Vec<LineEntry>,
    pub local_vars: Vec<DebugVariable>,
}

/// A defined static data, constant, literal, BSS, or TLS object.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DataObject {
    pub symbol: SymbolDecl,
    pub section: SectionKind,
    pub bytes: Vec<u8>,
    /// Uninitialized zero-fill length for `Bss` / `TlsBss`. `bytes` and `relocs` must be empty when `> 0`.
    pub zero_fill_len: u64,
    pub align: u32,
    pub relocs: Vec<Relocation>,
    pub address_significant: bool,
    pub comdat: Option<String>,
    pub section_override: Option<String>,
}

/// Relocation applied within a function or data payload.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct Relocation {
    pub offset: u32,
    pub symbol: ObjSymbolId,
    pub kind: RelocKind,
    /// Addend semantics:
    /// - Absolute (`Abs64`, `Abs32`, `Abs32Signed`, `CoffAddr64`, `CoffAddr32Nb`, `CoffSecRel`):
    ///   byte offset added to target symbol address.
    /// - AArch64 (`Arm64Branch26`, `Arm64Call26`, `Arm64Page21`, `Arm64PageOff12*`, TLS):
    ///   byte offset added to target symbol (emitted via `r_addend` on ELF or `ARM64_RELOC_ADDEND` on Mach-O).
    /// - x86-64 `CallRel32`, `GotPcRel32`, `GotPcRelX32`, `GotLoadPcRel32`, `TlsGdX86`, `TlsLdX86`,
    ///   `TlsIeX86`, `TlsTlvX86`, `PcRel32Off1..5`, `CoffRel32`, `CoffRel32Off1..5`:
    ///   semantic target offset (`0` for direct call/load); ELF backends apply the SysV `-4` (or `-5..-9`) PC bias automatically.
    /// - `PcRel32`:
    ///   raw PC-relative addend relative to the relocation site (`S + A - P`), e.g. `-4` for x86-64 RIP-relative
    ///   with no trailing immediate bytes, or `0` for data-section PC-relative tables and AArch64 `R_AARCH64_PREL32`.
    pub addend: i64,
}

/// Format-neutral relocation kinds across ELF64, Mach-O 64, and PE/COFF 64.
///
/// Note: `Subtractor64` is deliberately ordered before `Abs64` so that canonical
/// `(offset, kind)` sorting keeps Mach-O `SUBTRACTOR` immediately preceding its
/// paired `UNSIGNED` relocation at the same offset.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum RelocKind {
    // Absolute & Mach-O subtractor
    Subtractor64,
    Abs64,
    Abs32,
    Abs32Signed,

    // x86-64 PC-relative / Call / GOT / TLS
    PcRel32,
    PcRel64,
    PcRel32Off1,
    PcRel32Off2,
    PcRel32Off3,
    PcRel32Off4,
    PcRel32Off5,
    CallRel32,
    GotPcRel32,
    GotPcRelX32,
    GotLoadPcRel32,
    TlsGdX86,
    TlsLdX86,
    Dtpoff32X86,
    TlsIeX86,
    TlsLeX86,
    TlsLe64X86,
    TlsTlvX86,

    // AArch64 Branch / Page / GOT / TLS
    Arm64Branch26,
    Arm64Call26,
    Arm64Page21,
    Arm64PageOff12,
    Arm64PageOff12LdSt1,
    Arm64PageOff12LdSt2,
    Arm64PageOff12LdSt4,
    Arm64PageOff12LdSt8,
    Arm64PageOff12LdSt16,
    Arm64GotLoadPage21,
    Arm64GotLoadPageOff12,
    Arm64PointerToGot,
    Arm64TlsGdPage21,
    Arm64TlsGdPageOff12,
    Arm64TlsGdAddLo12,
    Arm64TlsGdCall,
    Arm64TlsLdPage21,
    Arm64TlsLdPageOff12,
    Arm64TlsLdDtpoffHi12,
    Arm64TlsLdDtpoffLo12,
    Arm64TlsIePage21,
    Arm64TlsIePageOff12,
    Arm64TlsLeHi12,
    Arm64TlsLeLo12,
    Arm64TlvpLoadPage21,
    Arm64TlvpLoadPageOff12,

    // PE/COFF specific
    CoffRel32,
    CoffRel32Off1,
    CoffRel32Off2,
    CoffRel32Off3,
    CoffRel32Off4,
    CoffRel32Off5,
    CoffAddr64,
    CoffAddr32Nb,
    CoffSecRel,
    CoffSection,
    CoffArm64Branch26,
    CoffArm64PageBaseRel21,
    CoffArm64PageOffset12A,
    CoffArm64PageOffset12L,
    CoffArm64SecRelHigh12A,
    CoffArm64SecRelLow12A,
    CoffArm64SecRelLow12L,
}

impl RelocKind {
    /// Returns the byte width patched by this relocation in the payload.
    pub const fn byte_width(self) -> u32 {
        match self {
            Self::Subtractor64
            | Self::Abs64
            | Self::PcRel64
            | Self::TlsLe64X86
            | Self::CoffAddr64 => 8,
            Self::CoffSection => 2,
            Self::Abs32
            | Self::Abs32Signed
            | Self::PcRel32
            | Self::PcRel32Off1
            | Self::PcRel32Off2
            | Self::PcRel32Off3
            | Self::PcRel32Off4
            | Self::PcRel32Off5
            | Self::CallRel32
            | Self::GotPcRel32
            | Self::GotPcRelX32
            | Self::GotLoadPcRel32
            | Self::TlsGdX86
            | Self::TlsLdX86
            | Self::Dtpoff32X86
            | Self::TlsIeX86
            | Self::TlsLeX86
            | Self::TlsTlvX86
            | Self::Arm64Branch26
            | Self::Arm64Call26
            | Self::Arm64Page21
            | Self::Arm64PageOff12
            | Self::Arm64PageOff12LdSt1
            | Self::Arm64PageOff12LdSt2
            | Self::Arm64PageOff12LdSt4
            | Self::Arm64PageOff12LdSt8
            | Self::Arm64PageOff12LdSt16
            | Self::Arm64GotLoadPage21
            | Self::Arm64GotLoadPageOff12
            | Self::Arm64PointerToGot
            | Self::Arm64TlsGdPage21
            | Self::Arm64TlsGdPageOff12
            | Self::Arm64TlsGdAddLo12
            | Self::Arm64TlsGdCall
            | Self::Arm64TlsLdPage21
            | Self::Arm64TlsLdPageOff12
            | Self::Arm64TlsLdDtpoffHi12
            | Self::Arm64TlsLdDtpoffLo12
            | Self::Arm64TlsIePage21
            | Self::Arm64TlsIePageOff12
            | Self::Arm64TlsLeHi12
            | Self::Arm64TlsLeLo12
            | Self::Arm64TlvpLoadPage21
            | Self::Arm64TlvpLoadPageOff12
            | Self::CoffRel32
            | Self::CoffRel32Off1
            | Self::CoffRel32Off2
            | Self::CoffRel32Off3
            | Self::CoffRel32Off4
            | Self::CoffRel32Off5
            | Self::CoffAddr32Nb
            | Self::CoffSecRel
            | Self::CoffArm64Branch26
            | Self::CoffArm64PageBaseRel21
            | Self::CoffArm64PageOffset12A
            | Self::CoffArm64PageOffset12L
            | Self::CoffArm64SecRelLow12A
            | Self::CoffArm64SecRelHigh12A
            | Self::CoffArm64SecRelLow12L => 4,
        }
    }

    /// Returns `true` if this relocation targets a 4-byte aligned AArch64 instruction word.
    pub const fn requires_arm64_align4(self) -> bool {
        matches!(
            self,
            Self::Arm64Branch26
                | Self::Arm64Call26
                | Self::Arm64Page21
                | Self::Arm64PageOff12
                | Self::Arm64PageOff12LdSt1
                | Self::Arm64PageOff12LdSt2
                | Self::Arm64PageOff12LdSt4
                | Self::Arm64PageOff12LdSt8
                | Self::Arm64PageOff12LdSt16
                | Self::Arm64GotLoadPage21
                | Self::Arm64GotLoadPageOff12
                | Self::Arm64TlsGdPage21
                | Self::Arm64TlsGdPageOff12
                | Self::Arm64TlsGdAddLo12
                | Self::Arm64TlsGdCall
                | Self::Arm64TlsLdPage21
                | Self::Arm64TlsLdPageOff12
                | Self::Arm64TlsLdDtpoffHi12
                | Self::Arm64TlsLdDtpoffLo12
                | Self::Arm64TlsIePage21
                | Self::Arm64TlsIePageOff12
                | Self::Arm64TlsLeHi12
                | Self::Arm64TlsLeLo12
                | Self::Arm64TlvpLoadPage21
                | Self::Arm64TlvpLoadPageOff12
                | Self::CoffArm64Branch26
                | Self::CoffArm64PageBaseRel21
                | Self::CoffArm64PageOffset12A
                | Self::CoffArm64PageOffset12L
                | Self::CoffArm64SecRelLow12A
                | Self::CoffArm64SecRelHigh12A
                | Self::CoffArm64SecRelLow12L
        )
    }

    /// Checks whether this relocation kind is supported for `(format, arch)`.
    pub const fn is_supported_on(self, format: ObjectFormat, arch: Arch) -> bool {
        match (format, arch) {
            (ObjectFormat::Elf, Arch::AArch64) => matches!(
                self,
                Self::Abs64
                    | Self::Abs32
                    | Self::PcRel32
                    | Self::PcRel64
                    | Self::Arm64Branch26
                    | Self::Arm64Call26
                    | Self::Arm64Page21
                    | Self::Arm64PageOff12
                    | Self::Arm64PageOff12LdSt1
                    | Self::Arm64PageOff12LdSt2
                    | Self::Arm64PageOff12LdSt4
                    | Self::Arm64PageOff12LdSt8
                    | Self::Arm64PageOff12LdSt16
                    | Self::Arm64GotLoadPage21
                    | Self::Arm64GotLoadPageOff12
                    | Self::Arm64TlsGdPage21
                    | Self::Arm64TlsGdPageOff12
                    | Self::Arm64TlsGdAddLo12
                    | Self::Arm64TlsGdCall
                    | Self::Arm64TlsLdPage21
                    | Self::Arm64TlsLdPageOff12
                    | Self::Arm64TlsLdDtpoffHi12
                    | Self::Arm64TlsLdDtpoffLo12
                    | Self::Arm64TlsIePage21
                    | Self::Arm64TlsIePageOff12
                    | Self::Arm64TlsLeHi12
                    | Self::Arm64TlsLeLo12
            ),
            (ObjectFormat::Elf, Arch::X86_64) => matches!(
                self,
                Self::Abs64
                    | Self::Abs32
                    | Self::Abs32Signed
                    | Self::PcRel32
                    | Self::PcRel64
                    | Self::PcRel32Off1
                    | Self::PcRel32Off2
                    | Self::PcRel32Off3
                    | Self::PcRel32Off4
                    | Self::PcRel32Off5
                    | Self::CallRel32
                    | Self::GotPcRel32
                    | Self::GotPcRelX32
                    | Self::GotLoadPcRel32
                    | Self::TlsGdX86
                    | Self::TlsLdX86
                    | Self::Dtpoff32X86
                    | Self::TlsIeX86
                    | Self::TlsLeX86
                    | Self::TlsLe64X86
            ),
            (ObjectFormat::MachO, Arch::AArch64) => matches!(
                self,
                Self::Subtractor64
                    | Self::Abs64
                    | Self::Abs32
                    | Self::PcRel32
                    | Self::Arm64Branch26
                    | Self::Arm64Call26
                    | Self::Arm64Page21
                    | Self::Arm64PageOff12
                    | Self::Arm64PageOff12LdSt1
                    | Self::Arm64PageOff12LdSt2
                    | Self::Arm64PageOff12LdSt4
                    | Self::Arm64PageOff12LdSt8
                    | Self::Arm64PageOff12LdSt16
                    | Self::Arm64GotLoadPage21
                    | Self::Arm64GotLoadPageOff12
                    | Self::Arm64PointerToGot
                    | Self::Arm64TlvpLoadPage21
                    | Self::Arm64TlvpLoadPageOff12
            ),
            (ObjectFormat::MachO, Arch::X86_64) => matches!(
                self,
                Self::Subtractor64
                    | Self::Abs64
                    | Self::Abs32
                    | Self::PcRel32
                    | Self::PcRel32Off1
                    | Self::PcRel32Off2
                    | Self::PcRel32Off4
                    | Self::CallRel32
                    | Self::GotPcRel32
                    | Self::GotLoadPcRel32
                    | Self::TlsTlvX86
            ),
            (ObjectFormat::Coff, Arch::X86_64) => matches!(
                self,
                Self::Abs64
                    | Self::Abs32
                    | Self::PcRel32
                    | Self::PcRel32Off1
                    | Self::PcRel32Off2
                    | Self::PcRel32Off3
                    | Self::PcRel32Off4
                    | Self::PcRel32Off5
                    | Self::CallRel32
                    | Self::CoffRel32
                    | Self::CoffRel32Off1
                    | Self::CoffRel32Off2
                    | Self::CoffRel32Off3
                    | Self::CoffRel32Off4
                    | Self::CoffRel32Off5
                    | Self::CoffAddr64
                    | Self::CoffAddr32Nb
                    | Self::CoffSecRel
                    | Self::CoffSection
            ),
            (ObjectFormat::Coff, Arch::AArch64) => matches!(
                self,
                Self::Abs64
                    | Self::Abs32
                    | Self::PcRel32
                    | Self::Arm64Branch26
                    | Self::Arm64Call26
                    | Self::Arm64Page21
                    | Self::Arm64PageOff12
                    | Self::Arm64PageOff12LdSt1
                    | Self::Arm64PageOff12LdSt2
                    | Self::Arm64PageOff12LdSt4
                    | Self::Arm64PageOff12LdSt8
                    | Self::Arm64PageOff12LdSt16
                    | Self::CoffRel32
                    | Self::CoffAddr64
                    | Self::CoffAddr32Nb
                    | Self::CoffSecRel
                    | Self::CoffSection
                    | Self::CoffArm64Branch26
                    | Self::CoffArm64PageBaseRel21
                    | Self::CoffArm64PageOffset12A
                    | Self::CoffArm64PageOffset12L
                    | Self::CoffArm64SecRelLow12A
                    | Self::CoffArm64SecRelHigh12A
                    | Self::CoffArm64SecRelLow12L
            ),
            (ObjectFormat::Wasm, _) | (_, Arch::Wasm32) => false,
        }
    }
}

/// DWARF Call Frame Information (CFI) instruction.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum CfiOp {
    /// Advance location counter by `u32` bytes (`DW_CFA_advance_loc*`).
    AdvanceLoc(u32),
    /// Define CFA as `reg + offset` (`DW_CFA_def_cfa`).
    DefCfa { reg: u16, offset: u64 },
    /// Change CFA base register keeping offset (`DW_CFA_def_cfa_register`).
    DefCfaRegister(u16),
    /// Change CFA offset keeping base register (`DW_CFA_def_cfa_offset`).
    DefCfaOffset(u64),
    /// Register saved at `CFA + offset` (signed byte offset, typically negative multiples of 8).
    Offset { reg: u16, offset: i64 },
    /// Restore register rule to CIE initial state (`DW_CFA_restore`).
    Restore(u16),
    /// Push current register rules onto stack (`DW_CFA_remember_state`).
    RememberState,
    /// Pop register rules from stack (`DW_CFA_restore_state`).
    RestoreState,
    /// Register retains caller's value (`DW_CFA_same_value`).
    SameValue(u16),
    /// Register value is undefined (`DW_CFA_undefined`).
    Undefined(u16),
    /// Register saved in another register (`DW_CFA_register`).
    Register { reg: u16, target_reg: u16 },
    /// Toggle AArch64 pointer authentication state (`DW_CFA_AARCH64_negate_ra_state`).
    NegateRaState,
    /// The unwinder looks this function up at the exact return address, not the call before it
    /// (`.cfi_signal_frame`). It writes no instruction; it adds `S` to the CIE augmentation.
    SignalFrame,
    /// Define CFA via arbitrary DWARF location expression (`DW_CFA_def_cfa_expression`, e.g. SVE `VG`).
    DefCfaExpression(Vec<u8>),
    /// Register saved at address computed by DWARF expression (`DW_CFA_expression`, e.g. SVE `z`/`p`).
    Expression { reg: u16, expr: Vec<u8> },
    /// Register value computed by DWARF expression (`DW_CFA_val_expression`).
    ValExpression { reg: u16, expr: Vec<u8> },
    /// Raw CFI bytecode emitted by `.cfi_escape`.
    Escape(Vec<u8>),
}

/// Call-site entry within an Itanium C++/Rust exception table (`.gcc_except_table`).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct ItaniumCallSite {
    pub start: u32,
    pub length: u32,
    pub landing_pad: u32,
    /// 1-based byte offset into the action table, or `0` for a cleanup-only landing pad.
    pub action: u32,
}

/// Action table entry within an Itanium LSDA.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct ItaniumAction {
    /// `0` for cleanup, `> 0` for 1-based index into `type_table`,
    /// `< 0` for `-(offset) - 1` byte offset into `filter_table`.
    pub type_filter: i32,
    /// Signed byte displacement to next action entry (`0` = end of chain).
    pub next_disp: i32,
}

/// Itanium Exception Handling Language-Specific Data Area (LSDA).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct ItaniumLsda {
    pub call_sites: Vec<ItaniumCallSite>,
    pub actions: Vec<ItaniumAction>,
    /// Type-info symbols referenced by positive action `type_filter` values (`None` = catch-all).
    pub type_table: Vec<Option<ObjSymbolId>>,
    /// Exception-specification / filter table appended immediately after `TTypeBase`,
    /// encoded as `0`-terminated sequences of ULEB128 1-based `type_table` indices.
    pub filter_table: Vec<u8>,
}

/// Windows x64 `UNWIND_CODE` operation descriptor.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum Win64UnwindCode {
    PushNonVol {
        prolog_offset: u8,
        reg: u8,
    },
    AllocLarge {
        prolog_offset: u8,
        size: u32,
    },
    AllocSmall {
        prolog_offset: u8,
        size: u32,
    },
    SetFpReg {
        prolog_offset: u8,
    },
    SaveNonVol {
        prolog_offset: u8,
        reg: u8,
        stack_offset: u32,
    },
    SaveNonVolFar {
        prolog_offset: u8,
        reg: u8,
        stack_offset: u32,
    },
    SaveXmm128 {
        prolog_offset: u8,
        reg: u8,
        stack_offset: u32,
    },
    SaveXmm128Far {
        prolog_offset: u8,
        reg: u8,
        stack_offset: u32,
    },
    PushMachFrame {
        prolog_offset: u8,
        error_code: bool,
    },
}

impl Win64UnwindCode {
    /// Returns the prolog byte offset for descending sort ordering.
    pub const fn prolog_offset(&self) -> u8 {
        match self {
            Self::PushNonVol { prolog_offset, .. }
            | Self::AllocLarge { prolog_offset, .. }
            | Self::AllocSmall { prolog_offset, .. }
            | Self::SetFpReg { prolog_offset }
            | Self::SaveNonVol { prolog_offset, .. }
            | Self::SaveNonVolFar { prolog_offset, .. }
            | Self::SaveXmm128 { prolog_offset, .. }
            | Self::SaveXmm128Far { prolog_offset, .. }
            | Self::PushMachFrame { prolog_offset, .. } => *prolog_offset,
        }
    }
}

/// Windows ARM64 epilog scope descriptor for extended `.xdata` unwind records.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct WinArm64EpilogScope {
    /// Byte offset of epilog start relative to function start (must be a multiple of 4).
    pub start_offset: u32,
    /// Starting byte index in `unwind_codes`.
    pub start_index: u16,
}

/// Windows ARM64 unwind payload (either 32-bit packed `.pdata` or extended `.xdata`).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum WinArm64UnwindData {
    /// Compact 32-bit packed unwind word stored directly in `.pdata` word 2.
    Packed(u32),
    /// Extended `.xdata` record with ARM64 unwind code bytes and optional epilog scopes.
    Extended {
        epilog_in_header: bool,
        epilog_scopes: Vec<WinArm64EpilogScope>,
        unwind_codes: Vec<u8>,
    },
}

/// MSVC `__CxxFrameHandler3` `UnwindMapEntry` (state transition + optional cleanup funclet).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct MsvcUnwindMapEntry {
    pub to_state: i32,
    pub action: Option<ObjSymbolId>,
}

/// MSVC `__CxxFrameHandler3` `HandlerType` catch descriptor.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct MsvcHandlerType {
    pub adjectives: u32,
    pub type_desc: Option<ObjSymbolId>,
    pub catch_obj_disp: i32,
    pub catch_handler: ObjSymbolId,
    pub disp_frame: u32,
}

/// MSVC `__CxxFrameHandler3` `TryBlockMapEntry` descriptor.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct MsvcTryBlockMapEntry {
    pub try_low: i32,
    pub try_high: i32,
    pub catch_high: i32,
    pub handlers: Vec<MsvcHandlerType>,
}

/// MSVC `__CxxFrameHandler3` `IPtoStateMapEntry` descriptor.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct MsvcIpToStateEntry {
    pub ip_offset: u32,
    pub state: i32,
}

/// MSVC `__CxxFrameHandler3` `FuncInfo` LSDA descriptor emitted into `.xdata`.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct MsvcSehFuncInfo {
    /// Magic number (defaults to [`MSVC_EH_MAGIC_NUMBER`] = `0x19930522`).
    pub magic_number: u32,
    pub max_state: i32,
    pub unwind_map: Vec<MsvcUnwindMapEntry>,
    pub try_blocks: Vec<MsvcTryBlockMapEntry>,
    pub ip_to_state: Vec<MsvcIpToStateEntry>,
    pub disp_unwind_help: i32,
    pub eh_flags: u32,
}

impl Default for MsvcSehFuncInfo {
    fn default() -> Self {
        Self {
            magic_number: MSVC_EH_MAGIC_NUMBER,
            max_state: 0,
            unwind_map: Vec::new(),
            try_blocks: Vec::new(),
            ip_to_state: Vec::new(),
            disp_unwind_help: 0,
            eh_flags: 0,
        }
    }
}

/// Per-function platform unwind metadata.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum UnwindRecord {
    /// DWARF Call Frame Information (`.eh_frame` on ELF, fallback `__eh_frame` on Mach-O).
    DwarfCfi {
        cfi_ops: Vec<CfiOp>,
        lsda: Option<ItaniumLsda>,
        personality: Option<ObjSymbolId>,
    },
    /// Apple Mach-O `__LD,__compact_unwind` with optional DWARF `__TEXT,__eh_frame` fallback.
    MachoCompact {
        encoding: u32,
        fallback_cfi: Option<Vec<CfiOp>>,
        lsda: Option<ItaniumLsda>,
        personality: Option<ObjSymbolId>,
    },
    /// Windows x86-64 `.pdata` + `.xdata` unwind descriptor with optional chained info or MSVC SEH.
    Win64Unwind {
        /// Byte offset from function entry where the `.pdata` `RUNTIME_FUNCTION` range begins
        /// (`0` for standard functions; `> 0` for shrink-wrapped functions whose `[0..begin_offset)`
        /// entry fast path is a frameless leaf).
        begin_offset: u32,
        prolog_size: u8,
        frame_reg: u8,
        frame_offset: u8,
        codes: Vec<Win64UnwindCode>,
        handler: Option<ObjSymbolId>,
        /// Set `UNW_FLAG_EHANDLER` (`0x01`) for exception dispatch. When both `eh_handler` and
        /// `unwind_handler` are `false` and `seh_func_info` is `Some(...)`, flags are derived
        /// from `seh_func_info` (`try_blocks` / `unwind_map`).
        eh_handler: bool,
        /// Set `UNW_FLAG_UHANDLER` (`0x02`) for stack unwinding / termination cleanup.
        unwind_handler: bool,
        seh_func_info: Option<MsvcSehFuncInfo>,
        chained_parent: Option<ObjSymbolId>,
    },
    /// Windows AArch64 `.pdata` + `.xdata` unwind descriptor with optional MSVC SEH.
    WinArm64Unwind {
        packed_or_xdata: WinArm64UnwindData,
        handler: Option<ObjSymbolId>,
        seh_func_info: Option<MsvcSehFuncInfo>,
    },
    /// Windows GNU / `gnullvm` `.pdata` + `.xdata` unwind descriptor with GCC SEH
    /// (`__gcc_personality_seh0`) and an Itanium DWARF LSDA stored inline in `.xdata`.
    CoffGccSeh {
        base: CoffGccUnwindBase,
        handler: Option<ObjSymbolId>,
        lsda: Option<ItaniumLsda>,
    },
}

/// Base Windows `.pdata`/`.xdata` frame unwind descriptor for [`UnwindRecord::CoffGccSeh`].
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum CoffGccUnwindBase {
    Win64 {
        prolog_size: u8,
        frame_reg: u8,
        frame_offset: u8,
        codes: Vec<Win64UnwindCode>,
    },
    WinArm64(WinArm64UnwindData),
}

/// DWARF format version selection.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash)]
pub enum DwarfVersion {
    V4,
    #[default]
    V5,
}

/// Source file entry for DWARF `.debug_line` and CodeView `DEBUG_S_FILECHKSMS`.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct DebugFile {
    pub path: String,
    pub directory: Option<String>,
    pub md5: Option<[u8; 16]>,
}

/// Dense identifier for a debug type descriptor in [`DebugInfo::types`].
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct DebugTypeId(pub u32);

/// Base primitive type encoding matching DWARF `DW_ATE_*` and CodeView built-ins.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum DebugBaseEncoding {
    Signed,
    Unsigned,
    Float,
    Boolean,
    Char,
    Utf,
}

/// Field descriptor within a [`DebugType::Struct`].
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct DebugMember {
    pub name: String,
    pub type_id: DebugTypeId,
    pub byte_offset: u32,
}

/// Enumerator descriptor within a [`DebugType::Enum`].
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct DebugEnumVariant {
    pub name: String,
    pub value: i64,
}

/// Format-neutral debug type descriptor lowered into DWARF DIEs and CodeView `.debug$T`.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum DebugType {
    Primitive {
        id: DebugTypeId,
        name: String,
        byte_size: u32,
        encoding: DebugBaseEncoding,
    },
    Pointer {
        id: DebugTypeId,
        pointee: Option<DebugTypeId>,
        name: Option<String>,
    },
    Reference {
        id: DebugTypeId,
        referent: DebugTypeId,
        mutable: bool,
    },
    Slice {
        id: DebugTypeId,
        name: String,
        elem: DebugTypeId,
    },
    Array {
        id: DebugTypeId,
        elem: DebugTypeId,
        count: u64,
    },
    Struct {
        id: DebugTypeId,
        name: String,
        byte_size: u32,
        members: Vec<DebugMember>,
    },
    Enum {
        id: DebugTypeId,
        name: String,
        byte_size: u32,
        variants: Vec<DebugEnumVariant>,
    },
    Function {
        id: DebugTypeId,
        return_type: Option<DebugTypeId>,
        params: Vec<DebugTypeId>,
    },
}

impl DebugType {
    /// Returns the [`DebugTypeId`] of this type descriptor.
    pub const fn id(&self) -> DebugTypeId {
        match self {
            Self::Primitive { id, .. }
            | Self::Pointer { id, .. }
            | Self::Reference { id, .. }
            | Self::Slice { id, .. }
            | Self::Array { id, .. }
            | Self::Struct { id, .. }
            | Self::Enum { id, .. }
            | Self::Function { id, .. } => *id,
        }
    }
}

/// Source line mapping at a function-relative code offset.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct LineEntry {
    pub code_offset: u32,
    /// 0-based index into [`DebugInfo::files`] (or `0` for `main_file` when `files` is empty).
    pub file_id: u32,
    pub line: u32,
    pub column: u32,
    pub is_stmt: bool,
}

/// Machine location of a local variable or function parameter.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum DebugLocation {
    Register(u16),
    FrameOffset(i32),
    StackOffset(i32),
    ConstInt(i64),
}

/// Local variable or formal parameter debug descriptor.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct DebugVariable {
    pub name: String,
    pub is_param: bool,
    pub type_id: DebugTypeId,
    pub location: DebugLocation,
    pub scope_start: u32,
    pub scope_end: u32,
}

/// Compilation-unit debug metadata for DWARF and/or CodeView emission.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DebugInfo {
    pub producer: String,
    pub comp_dir: String,
    pub main_file: String,
    pub files: Vec<DebugFile>,
    pub dwarf_version: DwarfVersion,
    pub emit_codeview: bool,
    pub types: Vec<DebugType>,
}
