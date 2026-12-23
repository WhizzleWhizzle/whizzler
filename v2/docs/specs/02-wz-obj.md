# Whizzler v2 — `wz-obj` Clean-Room Object Writer Specification

## 1. Purpose, Dependency Boundary & Core Guarantees

`wz-obj` is Whizzler v2's clean-room relocatable object file writer. It transforms target-encoded machine code, static data, relocations, unwind tables, and debug information into standards-compliant relocatable object files for:
- **ELF64** (`aarch64`, `x86_64`)
- **Mach-O 64-bit** (`aarch64`, `x86_64`)
- **PE/COFF 64-bit** (`x86_64`, `aarch64`)

### Strict Dependency Boundary
- `wz-obj` MUST depend **ONLY** on `wz-target` (workspace internal) and the audited **`object`** crate (plus `blake3` for deterministic ICF/rodata content fingerprinting).
- `wz-obj` MUST NOT depend on `wz-ir`, `wz-arm64`, `wz-x86_64`, `rustc_private`, or any legacy crate.

### Determinism Guarantee
Given an identical `ObjectModule`, `wz-obj` MUST emit bit-for-bit identical bytes across OS hosts, runs, CPU architectures, and HashMap randomization seeds. All timestamps are fixed to `0`, and all internal collections iterate in canonical deterministic order.

---

## 2. Format-Neutral Input Model

### 2.1 Module & Options

```rust
pub struct ObjectOptions {
    pub unwind_info: bool,
    pub fold_identical: bool,
    pub fold_rodata: bool,
    pub cold_section_split: bool,
}

pub struct ObjectModule {
    pub target: wz_target::TargetSpec,
    pub options: ObjectOptions,
    pub functions: Vec<DefinedFunction>,
    pub data: Vec<DataObject>,
    pub extern_symbols: Vec<SymbolDecl>,
    pub debug_info: Option<DebugInfo>,
    pub personality: Option<ObjSymbolId>,
}
```

### 2.2 Symbols, Linkage, Visibility & Sections

```rust
#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ObjSymbolId(pub u32);

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Linkage {
    Local,
    Global,
    Weak,
    Common,
    External,
    ExternalWeak,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Visibility {
    Default,
    Hidden,
    Protected,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum SymbolKind {
    Function,
    Data,
    Tls,
}

pub struct SymbolDecl {
    pub id: ObjSymbolId,
    pub name: String,
    pub linkage: Linkage,
    pub visibility: Visibility,
    pub kind: SymbolKind,
    pub weak_import: bool,
    pub verbatim_name: bool, // if true, bypass Mach-O leading '_' mangling
}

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
```

### 2.3 Functions, Data Objects & Relocations

```rust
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

pub struct DataObject {
    pub symbol: SymbolDecl,
    pub section: SectionKind,
    pub bytes: Vec<u8>,
    pub zero_fill_len: u64, // used for Bss / TlsBss; bytes must be empty when > 0
    pub align: u32,
    pub relocs: Vec<Relocation>,
    pub address_significant: bool,
    pub comdat: Option<String>,
    pub section_override: Option<String>,
}

pub struct Relocation {
    pub offset: u32,
    pub symbol: ObjSymbolId,
    pub kind: RelocKind,
    pub addend: i64,
}
```

#### Format-Neutral `RelocKind`
Covers every relocation required across ELF64, Mach-O 64, and PE/COFF 64 on AArch64 and x86-64:
- **Absolute**: `Abs64`, `Abs32`, `Subtractor64`
- **x86-64 PC-relative / Call / GOT / TLS**: `PcRel32`, `CallRel32` (PLT32 / Mach-O BRANCH), `GotPcRel32`, `GotLoadPcRel32`, `TlsGdX86`, `TlsIeX86`, `TlsLeX86`, `TlsTlvX86`
- **AArch64 Branch / Page / GOT / TLS**: `Arm64Branch26`, `Arm64Call26`, `Arm64Page21`, `Arm64PageOff12`, `Arm64PageOff12LdSt1`, `Arm64PageOff12LdSt2`, `Arm64PageOff12LdSt4`, `Arm64PageOff12LdSt8`, `Arm64PageOff12LdSt16`, `Arm64GotLoadPage21`, `Arm64GotLoadPageOff12`, `Arm64TlsGdPage21`, `Arm64TlsGdPageOff12`, `Arm64TlsIePage21`, `Arm64TlsIePageOff12`, `Arm64TlsLeHi12`, `Arm64TlsLeLo12`, `Arm64TlvpLoadPage21`, `Arm64TlvpLoadPageOff12`
- **PE/COFF Specific**: `CoffRel32`, `CoffAddr64`, `CoffAddr32Nb`, `CoffSecRel`, `CoffSection`, `CoffArm64Branch26`, `CoffArm64PageBaseRel21`, `CoffArm64PageOffset12A`, `CoffArm64PageOffset12L`

### 2.4 Unwind & Debug Records

- **`UnwindRecord`**:
  - `DwarfCfi { cfi_ops: Vec<CfiOp>, lsda: Option<ItaniumLsda>, personality: Option<ObjSymbolId> }`
  - `MachoCompact { encoding: u32, fallback_cfi: Option<Vec<CfiOp>>, lsda: Option<ItaniumLsda>, personality: Option<ObjSymbolId> }`
  - `Win64Unwind { prolog_size: u8, frame_reg: u8, frame_offset: u8, codes: Vec<Win64UnwindCode>, handler: Option<ObjSymbolId>, seh_func_info: Option<MsvcSehFuncInfo> }`
  - `WinArm64Unwind { packed_or_xdata: WinArm64UnwindData, handler: Option<ObjSymbolId>, seh_func_info: Option<MsvcSehFuncInfo> }`
- **`DebugInfo`**:
  - Compilation unit metadata: `producer`, `comp_dir`, `main_file`, `files: Vec<DebugFile>`, `dwarf_version: DwarfVersion` (`V4` | `V5`), `emit_codeview: bool`.
  - `types: Vec<DebugType>` (primitives, pointers, references, slices, structs, enums, arrays, function signatures).
  - Per-function `LineEntry { code_offset: u32, file_id: u32, line: u32, column: u32, is_stmt: bool }` and `DebugVariable { name, is_param, type_id, location: DebugLocation, scope_start, scope_end }`.

---

## 3. Pre-Emission Validation & Deterministic Ordering

Before calling into `object::write`, `wz-obj` executes a strict validator returning `Result<Vec<u8>, ObjError>`:

1. **Symbol Table Integrity**:
   - Every `ObjSymbolId` is unique across `functions`, `data`, and `extern_symbols`.
   - Every relocation `symbol` and `personality` / `lsda` target resolves to a declared `ObjSymbolId`.
   - Duplicate defined non-weak symbol names are rejected.
   - `External` / `ExternalWeak` symbols appear only in `extern_symbols`; defined objects cannot have external linkage.
   - `Local` symbols cannot carry `Protected` visibility; `SymbolKind::Tls` data must target `TlsData` or `TlsBss`.
   - `weak_import == true` is valid only for `External` / `ExternalWeak` symbols.
2. **Alignment & Payload Bounds**:
   - Every `align` is a non-zero power of two (`align.is_power_of_two()`).
   - For BSS (`zero_fill_len > 0`), `bytes` and `relocs` MUST be empty.
3. **Relocation Offset & Range Checks**:
   - Every relocation's byte footprint `[offset, offset + reloc_width(kind))` MUST lie strictly within `0..bytes.len()`.
   - Architecture-specific alignment checks (e.g., AArch64 instruction relocations MUST satisfy `offset % 4 == 0`).
   - Format compatibility check: rejects COFF-only relocations on ELF/Mach-O, Mach-O TLV relocations on ELF, etc.
4. **Canonical Deterministic Sorting**:
   - Sections are emitted in deterministic canonical order: text, cold text, literal pools, rodata, data.rel.ro, data, bss, tls, init/fini arrays, unwind tables, debug sections, addrsig.
   - Defined functions/data within each section are ordered deterministically by canonical symbol name (or explicit layout index); external symbols are sorted lexicographically by name; relocations within each symbol are sorted ascending by `(offset, kind)`.

---

## 4. Identical-Function & Rodata Folding

Controlled by `ObjectOptions { fold_identical, fold_rodata, .. }`:

- **Content Fingerprinting**: computes a 32-byte BLAKE3 hash over `(section_kind, cold, align, bytes, normalized_relocations, unwind_fingerprint)`.
- **`fold_identical` (Safe ICF)**:
  - Eligible functions sharing an identical content fingerprint MAY be merged into a single canonical function definition ONLY when pointer-identity semantics are preserved:
    - If two functions are both `address_significant == true`, they MUST NOT be folded together (distinct function pointers must compare unequal in Rust).
    - A function with `address_significant == false` MAY fold into any identical canonical function (whether that canonical function is address-significant or not).
  - All intra-module relocations referencing a folded local symbol are rewritten to the canonical symbol (or, for exported/weak folded symbols, emitted as an alias / jump-stub according to platform linker rules).
- **`fold_rodata`**:
  - Deduplicates identical immutable objects in `Rodata`, `RodataCString`, `Literal4`, `Literal8`, and `Literal16` respecting alignment and address-significance constraints, rewriting intra-module relocations cleanly to the surviving canonical object.
- **Address-Significance Preservation**:
  - Every symbol with `address_significant == true` is preserved distinctly and recorded in `.llvm_addrsig` on ELF64 so downstream linkers (`lld --icf=safe`) likewise honor Rust's function-pointer identity semantics.

---

## 5. Format-Specific Emission Specifications

### 5.1 ELF64 (`aarch64` & `x86_64`)

- **Container**: `ELFCLASS64`, `ELFDATA2LSB`, `ET_REL`, explicit `RELA` relocations, `.note.GNU-stack` (`SHT_PROGBITS`, flags `0`) marking non-executable stack.
- **Relocation Mappings**:
  - **x86-64**:
    - `CallRel32` -> `R_X86_64_PLT32` (addend adjusted by `-4` per SysV psABI)
    - `PcRel32` -> `R_X86_64_PC32`
    - `GotPcRel32` -> `R_X86_64_GOTPCREL`, `GotLoadPcRel32` -> `R_X86_64_REX_GOTPCRELX` / `R_X86_64_GOTPCRELX`
    - `Abs64` -> `R_X86_64_64`, `Abs32` -> `R_X86_64_32`
    - TLS: `TlsGdX86` -> `R_X86_64_TLSGD`, `TlsIeX86` -> `R_X86_64_GOTTPOFF`, `TlsLeX86` -> `R_X86_64_TPOFF32`
  - **AArch64**:
    - `Arm64Branch26` -> `R_AARCH64_JUMP26`, `Arm64Call26` -> `R_AARCH64_CALL26`
    - `Arm64Page21` -> `R_AARCH64_ADR_PREL_PG_HI21`
    - `Arm64PageOff12` -> `R_AARCH64_ADD_ABS_LO12_NC`
    - `Arm64PageOff12LdSt{1,2,4,8,16}` -> `R_AARCH64_LDST{8,16,32,64,128}_ABS_LO12_NC`
    - `Arm64GotLoadPage21` -> `R_AARCH64_ADR_GOT_PAGE`, `Arm64GotLoadPageOff12` -> `R_AARCH64_LD64_GOT_LO12_NC`
    - TLS: `IE` (`R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21` / `R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC`), `LE` (`R_AARCH64_TLSLE_ADD_TPREL_HI12` / `R_AARCH64_TLSLE_ADD_TPREL_LO12_NC`), `GD` (`R_AARCH64_TLSDESC_ADR_PAGE21` / `R_AARCH64_TLSDESC_LD64_LO12` / `R_AARCH64_TLSDESC_ADD_LO12` / `R_AARCH64_TLSDESC_CALL`)
    - `Abs64` -> `R_AARCH64_ABS64`, `PcRel32` -> `R_AARCH64_PREL32`
- **Cold Section Splitting**: when `options.cold_section_split` is `true` and `func.cold` is `true`, emit the function into `.text.unlikely.<symbol>` (and normal functions into `.text.<symbol>` when per-function sections are active, enabling `--gc-sections`).
- **Unwind (`.eh_frame` & LSDA)**:
  - When `options.unwind_info` is `true`, emit `.eh_frame` containing canonical CIEs (augmentation `"zR"` or `"zPLR"` when personality/LSDA is present, `DW_EH_PE_pcrel | DW_EH_PE_sdata4` pointer encodings) and per-function FDEs.
  - Emit Itanium call-site/action/type tables into `.gcc_except_table.<symbol>`.
- **Address Significance**: emit `.llvm_addrsig` (`SHT_LLVM_ADDRSIG`, `SHF_EXCLUDE`) containing ULEB128 symbol-table indices of all address-significant symbols.
- **DWARF v4/v5 Debug Info**: emit `.debug_info`, `.debug_abbrev`, `.debug_str`, `.debug_line` (supporting both DWARF v4 and v5 headers/file tables), `.debug_ranges` (v4) / `.debug_rnglists` (v5), plus `DW_TAG_subprogram`, `DW_TAG_formal_parameter`, `DW_TAG_variable`, and type DIEs.

### 5.2 Mach-O 64-bit (`aarch64` & `x86_64`)

- **Container**: `MH_MAGIC_64`, `MH_OBJECT`, `MH_SUBSECTIONS_VIA_SYMBOLS` set (every independently dead-strippable function/data item starts at a symbol boundary; internal local labels use `L` prefix where appropriate). Standard Mach-O leading `_` prefix applied automatically unless `verbatim_name == true`.
- **Relocation Mappings**:
  - **ARM64**: `ARM64_RELOC_BRANCH26`, `ARM64_RELOC_PAGE21`, `ARM64_RELOC_PAGEOFF12`, `ARM64_RELOC_GOT_LOAD_PAGE21`, `ARM64_RELOC_GOT_LOAD_PAGEOFF12`, `ARM64_RELOC_TLVP_LOAD_PAGE21`, `ARM64_RELOC_TLVP_LOAD_PAGEOFF12`, `ARM64_RELOC_UNSIGNED`, `ARM64_RELOC_SUBTRACTOR`, plus paired `ARM64_RELOC_ADDEND` whenever `addend != 0` on branch/page/pageoff relocations.
  - **x86-64**: `X86_64_RELOC_BRANCH`, `X86_64_RELOC_SIGNED` (and `SIGNED_1/2/4` when RIP-relative instruction has trailing immediate bytes), `X86_64_RELOC_GOT_LOAD`, `X86_64_RELOC_TLV`, `X86_64_RELOC_UNSIGNED`, `X86_64_RELOC_SUBTRACTOR`.
- **Constant Pools & Cold Code**:
  - `__TEXT,__literal4` (`S_4BYTE_LITERALS`, align 4)
  - `__TEXT,__literal8` (`S_8BYTE_LITERALS`, align 8)
  - `__TEXT,__literal16` (`S_16BYTE_LITERALS`, align 16)
  - `__TEXT,__cstring` (`S_CSTRING_LITERALS`)
  - `__TEXT,__text_cold` when `options.cold_section_split && func.cold`.
- **Unwind (`__LD,__compact_unwind` + DWARF Fallback)**:
  - Emit 32-byte `__LD,__compact_unwind` entries per function (`start` reloc, `length: u32`, `compact_encoding: u32`, optional `personality` reloc, optional `lsda` reloc pointing to `__TEXT,__gcc_except_tab`).
  - Whenever a function frame cannot be encoded in compact unwind (e.g., stack frame exceeds compact bitfield or uses dynamic stack allocation), emit a `__TEXT,__eh_frame` FDE and set the compact entry's mode to `UNWIND_ARM64_MODE_DWARF` / `UNWIND_X86_64_MODE_DWARF`.
- **Debug Info**: emit `__DWARF` segment sections (`__debug_info`, `__debug_abbrev`, `__debug_str`, `__debug_line`, `__debug_ranges`) with full line tables and local variable/parameter/type DIEs.

### 5.3 PE/COFF 64-bit (`x86_64` & `aarch64`)

- **Container**: `IMAGE_FILE_MACHINE_AMD64` or `IMAGE_FILE_MACHINE_ARM64`, COMDAT sections (`IMAGE_COMDAT_SELECT_ANY` / `NODUPLICATES`) for weak/inline definitions, standard `.text`, `.rdata`, `.data`, `.bss`, `.tls$` sections.
- **Relocation Mappings**:
  - **x86-64**: `IMAGE_REL_AMD64_REL32`, `IMAGE_REL_AMD64_ADDR64`, `IMAGE_REL_AMD64_ADDR32NB`, `IMAGE_REL_AMD64_SECREL`, `IMAGE_REL_AMD64_SECTION`.
  - **AArch64**: `IMAGE_REL_ARM64_BRANCH26`, `IMAGE_REL_ARM64_PAGEBASE_REL21`, `IMAGE_REL_ARM64_PAGEOFFSET_12A`, `IMAGE_REL_ARM64_PAGEOFFSET_12L`, `IMAGE_REL_ARM64_ADDR64`, `IMAGE_REL_ARM64_ADDR32NB`, `IMAGE_REL_ARM64_SECREL`, `IMAGE_REL_ARM64_SECTION`.
- **Unwind (`.pdata` & `.xdata`)**:
  - **x86-64**: emit 12-byte `RUNTIME_FUNCTION` records in `.pdata` (`BeginAddress`, `EndAddress`, `UnwindInfoAddress` via `ADDR32NB` relocations) paired with 4-byte-aligned `.xdata` `UNWIND_INFO` structures (`Version=1`, `Flags`, `SizeOfProlog`, `CountOfCodes`, `FrameRegister`, `FrameOffset`, `UNWIND_CODE` entries in descending prolog-offset order).
  - **AArch64**: emit 8-byte `.pdata` records referencing either packed unwind data or `.xdata` extended unwind records per the Microsoft ARM64 Exception Handling ABI.
- **Windows MSVC `__CxxFrameHandler3` SEH Funclet Tables & LSDA**:
  - For functions participating in MSVC C++/Rust SEH unwinding, set `UNW_FLAG_EHANDLER | UNW_FLAG_UHANDLER` in `.xdata`, append the `ADDR32NB` relocation to `__CxxFrameHandler3`, and emit the `FuncInfo` LSDA structure (`magicNumber = 0x19930522`, `maxState`, `pUnwindMap`, `nTryBlocks`, `pTryBlockMap`, `nIPMapEntries`, `pIPtoStateMap`, `dispUnwindHelp`, `EHFlags`) along with `UnwindMapEntry`, `TryBlockMapEntry`, `HandlerType`, and `IPtoStateMapEntry` records referencing outlined catch/cleanup funclet symbols via `ADDR32NB`.
- **Debug Info (CodeView + DWARF)**:
  - **CodeView**: emit `.debug$S` (`CV_SIGNATURE_C13` with `DEBUG_S_STRINGTABLE`, `DEBUG_S_FILECHKSMS`, `DEBUG_S_LINES`, and `DEBUG_S_SYMBOLS` containing `S_OBJNAME`, `S_COMPILE3`, `S_GPROC32_ID`/`S_LPROC32_ID`, `S_LOCAL`, `S_DEFRANGE_REGISTER`, `S_DEFRANGE_FRAMEPOINTER_REL`, `S_PROC_ID_END`) and `.debug$T` (`CV_SIGNATURE_C13` type stream for primitives, pointers, structs, `LF_PROCEDURE`, `LF_FUNC_ID`).
  - **DWARF**: optionally emit `.debug_info`, `.debug_abbrev`, `.debug_str`, `.debug_line`, `.debug_ranges` using `SECREL` / `SECTION` relocations for GNU/MinGW PE targets.

---

## 6. Verification Criteria

Every change to `wz-obj` MUST satisfy all four verification layers:

1. **Round-Trip Parsing**: every unit-test object emitted for ELF64 (AArch64 & x86-64), Mach-O 64 (AArch64 & x86-64), and PE/COFF 64 (x86-64 & AArch64) parses cleanly via `object::File::parse(&bytes)`, asserting exact section names/flags, symbol bindings/visibilities, relocation targets/addends, and unwind/debug section presence.
2. **Real System Linker & Execution Tests**: emit valid native machine code objects (functions calling libc/each other, accessing rodata/TLS/globals), link them into real executables via the host system linker (`cc` / `ld64` / `ld.lld` / `lld-link`), execute them, and assert exact exit codes/stdout.
3. **Cross-Frame Panic Unwinding**: emit multi-frame objects containing real `.eh_frame` (ELF), `__LD,__compact_unwind` (Mach-O), or `.pdata`/`.xdata` + `__CxxFrameHandler3` SEH tables (PE64); link with Rust/C++ runtime unwinding, trigger an exception across emitted frames, and verify landing pads/cleanups run and stack unwinding succeeds without crashing.
4. **Determinism, Folding & Snapshot Tests**:
   - Assert repeated emissions produce identical BLAKE3 digests.
   - Verify `fold_identical` merges non-address-significant duplicates while preserving distinct addresses for address-significant functions, and verify `fold_rodata` deduplicates identical literal/rodata constants.
   - Maintain golden symbol/relocation/unwind snapshot tests across all 6 target/format combinations plus negative validation tests verifying out-of-bounds relocations, bad alignments, and invalid symbol bindings fail cleanly with `Err(ObjError)`.
