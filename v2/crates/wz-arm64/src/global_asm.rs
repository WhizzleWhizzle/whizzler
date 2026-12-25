//! Clean-room pure-Rust AArch64 module-level `global_asm!` assembler.
//!
//! Assembles standard AArch64 `.text` functions and static data sections (Mach-O, ELF,
//! COFF) directly into [`GlobalAsmOutput`] (`GlobalAsmFunction` + `GlobalAsmData` +
//! `GlobalAsmExtern`) via [`crate::enc::Assembler`] and the instruction parser in
//! [`crate::isel::asm`], without invoking LLVM or an external assembler. Any unsupported
//! directive, section, or instruction fails closed with [`CodegenError::unsupported`].

use wz_ir::{FuncEntry, Module};
use wz_obj::{
    Linkage as ObjLinkage, ObjSymbolId, RelocKind as ObjRelocKind, Relocation,
    SectionKind as ObjSectionKind, Visibility as ObjVisibility,
};
use wz_target::ObjectFormat;

use crate::enc::{
    A64Inst, AddrMode, Assembler, CcmpRhs, Cond, Gpr, Label, LogicImmOp, RelocKind, Size, SymRef,
    VReg as PhysVReg, materialize_imm64,
};
use crate::isel::asm::{
    parse_cond_code, parse_fixed_asm_statement, parse_fixed_gpr, split_asm_operands,
};
use crate::vcode::{AsmDataReg, AsmFpr, AsmGpr, AsmMemOff, AsmRhs, AsmStep, AsmUnOp, MemOp};
use crate::{CodegenError, FxHashMap, FxHashSet};

/// Maximum byte count accepted by a single `.zero` / `.space` / `.skip` directive in an
/// initialized data section (16 MiB).
const MAX_INIT_ZERO_FILL: u64 = 16 * 1024 * 1024;

/// One function symbol assembled from a module-level `global_asm!` block.
#[derive(Clone, Debug)]
pub struct GlobalAsmFunction {
    /// Symbol id: either the existing `extern_funcs` [`SymRef`] when the assembly defines
    /// a symbol already declared via `extern "C"` in the same module, or a fresh id
    /// allocated from `next_sym`.
    pub sym: SymRef,
    /// Exact linker symbol name as written in the assembly (e.g. `_swap_registers` on
    /// Mach-O, `swap_registers` on ELF/COFF). Always emitted with `verbatim_name: true`.
    pub name: String,
    /// Object linkage (`.globl`/`.global` -> `Global`, `.weak` -> `Weak`, else `Local`).
    pub linkage: ObjLinkage,
    /// Object visibility (`.private_extern`/`.hidden` -> `Hidden`, else `Default`).
    pub visibility: ObjVisibility,
    /// Optional explicit section override (e.g. `.text.__rust_probestack`).
    pub section_override: Option<String>,
    /// Encoded AArch64 machine code.
    pub bytes: Vec<u8>,
    /// Required byte alignment (power of two, `>= 4`).
    pub align: u32,
    /// Relocations against module or external symbols.
    pub relocs: Vec<Relocation>,
}

/// One static data object (or zero-byte section anchor) assembled from a module-level
/// `global_asm!` block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalAsmData {
    /// Fresh or reused symbol id.
    pub sym: SymRef,
    /// Exact linker symbol name (`verbatim_name: true`). Anonymous data chunks receive a
    /// unique local symbol name (`l__wz_gasm_data_N` on Mach-O, `.L__wz_gasm_data_N` on
    /// ELF/COFF).
    pub name: String,
    /// Object linkage (`.globl`/`.global` -> `Global`, `.weak` -> `Weak`, else `Local`).
    pub linkage: ObjLinkage,
    /// Object visibility (`.private_extern`/`.hidden` -> `Hidden`, else `Default`).
    pub visibility: ObjVisibility,
    /// Target object section kind (`Rodata`, `Data`, `Bss`, `TlsData`, `TlsBss`, etc.).
    pub section: ObjSectionKind,
    /// Optional explicit section override string passed verbatim to `wz-obj`
    /// (e.g. `"__DATA,__ctor_force,regular,no_dead_strip"` on Mach-O or
    /// `"_data_link_section_..."` on ELF).
    pub section_override: Option<String>,
    /// Initialized payload bytes (empty for BSS or zero-byte anchor sections).
    pub bytes: Vec<u8>,
    /// Uninitialized zero-fill length for BSS sections (`0` for non-BSS).
    pub zero_fill_len: u64,
    /// Required byte alignment (power of two, `>= 1`).
    pub align: u32,
    /// Relocations applied to `bytes` (e.g. `Abs64` / `Abs32` from `.quad` / `.long`).
    pub relocs: Vec<Relocation>,
    /// Whether the symbol/section must be retained (`N_NO_DEAD_STRIP` +
    /// `S_ATTR_NO_DEAD_STRIP` on Mach-O, `SHF_GNU_RETAIN` on ELF).
    pub retained: bool,
}

/// An external symbol referenced solely by `global_asm!` (not already declared by IR).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlobalAsmExtern {
    pub sym: SymRef,
    /// Exact linker symbol name as written in the assembly (`verbatim_name: true`).
    pub name: String,
    /// Whether `.weak` / `.weak_reference` marked this undefined reference weak.
    pub weak_import: bool,
}

/// Complete assembled output of all `module.global_asm` blocks.
#[derive(Clone, Debug, Default)]
pub struct GlobalAsmOutput {
    /// Assembled `.text` and custom executable-section functions.
    pub functions: Vec<GlobalAsmFunction>,
    /// Assembled static data objects and zero-byte section anchors.
    pub data: Vec<GlobalAsmData>,
    /// Additional undefined external symbols referenced solely by `global_asm!`.
    pub externs: Vec<GlobalAsmExtern>,
    /// Existing IR symbol IDs marked `.weak` / `.weak_reference` (without being defined
    /// in `global_asm!`) so the object driver can set `weak_import = true` on them.
    pub weak_extern_syms: Vec<SymRef>,
}

#[derive(Clone, Debug)]
enum FuncStmt {
    NumericLabel(u32),
    LocalLabel(String),
    Branch {
        cond: Option<Cond>,
        target: BranchTarget,
    },
    Bl {
        target: BranchTarget,
    },
    Cbz {
        size: Size,
        nonzero: bool,
        rt: Gpr,
        target: BranchTarget,
    },
    Adr {
        rd: Gpr,
        target: BranchTarget,
    },
    Step(AsmStep),
    Align(u32),
}

#[derive(Clone, Debug)]
enum BranchTarget {
    Numeric { num: u32, forward: bool },
    Symbol(String),
}

#[derive(Clone, Debug)]
struct RawFunc {
    name: String,
    align: u32,
    section_override: Option<String>,
    stmts: Vec<FuncStmt>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SectionState {
    Text {
        override_spec: Option<String>,
    },
    Data {
        kind: ObjSectionKind,
        override_spec: Option<String>,
        retained: bool,
        emit_empty_anchor: bool,
    },
    Ignored,
}

impl SectionState {
    fn default_align(&self) -> u32 {
        match self {
            Self::Text { .. } => 4,
            Self::Data { .. } | Self::Ignored => 1,
        }
    }

    fn is_text(&self) -> bool {
        matches!(self, Self::Text { .. })
    }

    fn is_data(&self) -> bool {
        matches!(self, Self::Data { .. })
    }
}

#[derive(Clone, Debug)]
enum DataExpr {
    Int(i128),
    Symbol { name: String, addend: i64 },
}

#[derive(Clone, Debug)]
enum DataItem {
    Bytes(Vec<u8>),
    Zero { count: u64, fill: u8 },
    Align { align: u32, fill: u8, max_skip: Option<u32> },
    Reloc32 { sym: String, addend: i64 },
    Reloc64 { sym: String, addend: i64 },
}

#[derive(Clone, Debug)]
struct RawData {
    /// `None` for anonymous chunks / section anchors (assigned a unique local symbol name).
    name: Option<String>,
    section: ObjSectionKind,
    section_override: Option<String>,
    align: u32,
    retained: bool,
    allow_empty: bool,
    items: Vec<DataItem>,
}

/// Strips `/* ... */` block comments and `// ...` line comments while preserving string
/// literals (`"..."`) and newlines (so statement boundaries remain intact).
fn strip_asm_comments(src: &str) -> Result<String, CodegenError> {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut in_string = false;
    while i < bytes.len() {
        if in_string {
            let b = bytes[i];
            if b == b'\\' && i + 1 < bytes.len() {
                out.push(b as char);
                out.push(bytes[i + 1] as char);
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if bytes[i] == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            if !closed {
                return Err(CodegenError::unsupported(
                    "global_asm unterminated block comment",
                ));
            }
            out.push(' ');
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    Ok(out)
}

/// Splits a single comment-stripped line on `;` outside quotes.
fn split_semicolons(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut in_string = false;
    let mut start = 0usize;
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if in_string {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        match bytes[i] {
            b'"' => in_string = true,
            b';' => {
                out.push(&line[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    out.push(&line[start..]);
    out
}

fn is_valid_symbol_name(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$'))
}

fn is_local_label_name(name: &str, obj_fmt: ObjectFormat) -> bool {
    name.starts_with(".L")
        || (obj_fmt == ObjectFormat::MachO && (name.starts_with("LBB") || name.starts_with("Ltmp")))
}

fn parse_numeric_label_ref(tok: &str) -> Option<(u32, bool)> {
    let t = tok.trim();
    if let Some(num) = t.strip_suffix('f').or_else(|| t.strip_suffix('F'))
        && !num.is_empty()
        && num.bytes().all(|b| b.is_ascii_digit())
    {
        return num.parse().ok().map(|n| (n, true));
    }
    if let Some(num) = t.strip_suffix('b').or_else(|| t.strip_suffix('B'))
        && !num.is_empty()
        && num.bytes().all(|b| b.is_ascii_digit())
    {
        return num.parse().ok().map(|n| (n, false));
    }
    None
}

fn parse_branch_target(tok: &str) -> Result<BranchTarget, CodegenError> {
    let t = tok.trim();
    if let Some((num, forward)) = parse_numeric_label_ref(t) {
        return Ok(BranchTarget::Numeric { num, forward });
    }
    if is_valid_symbol_name(t) {
        return Ok(BranchTarget::Symbol(t.to_owned()));
    }
    Err(CodegenError::unsupported(&format!(
        "global_asm branch target `{tok}`"
    )))
}

fn parse_u32_imm(tok: &str) -> Option<u32> {
    let t = tok.trim().trim_start_matches('#');
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else if let Some(bin) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B")) {
        u32::from_str_radix(bin, 2).ok()
    } else if let Some(oct) = t.strip_prefix("0o").or_else(|| t.strip_prefix("0O")) {
        u32::from_str_radix(oct, 8).ok()
    } else {
        t.parse::<u32>().ok()
    }
}

fn parse_i128_imm(tok: &str) -> Option<i128> {
    let t = tok.trim();
    if t.is_empty() {
        return None;
    }
    let (neg, rest) = if let Some(r) = t.strip_prefix('-') {
        (true, r.trim())
    } else if let Some(r) = t.strip_prefix('+') {
        (false, r.trim())
    } else {
        (false, t)
    };
    let mag: u128 = if let Some(hex) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
        u128::from_str_radix(hex, 16).ok()?
    } else if let Some(bin) = rest.strip_prefix("0b").or_else(|| rest.strip_prefix("0B")) {
        u128::from_str_radix(bin, 2).ok()?
    } else if let Some(oct) = rest.strip_prefix("0o").or_else(|| rest.strip_prefix("0O")) {
        u128::from_str_radix(oct, 8).ok()?
    } else {
        rest.parse::<u128>().ok()?
    };
    if neg {
        if mag == (i128::MAX as u128) + 1 {
            Some(i128::MIN)
        } else {
            i128::try_from(mag).ok().map(|v| -v)
        }
    } else {
        i128::try_from(mag).ok()
    }
}

fn split_csv_respecting_quotes(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut in_string = false;
    let mut start = 0usize;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if in_string {
            if bytes[i] == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        match bytes[i] {
            b'"' => in_string = true,
            b',' => {
                out.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    out.push(&s[start..]);
    out
}

fn unquote_token(tok: &str) -> &str {
    let t = tok.trim();
    t.strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(t)
}

fn parse_asm_string_literal(tok: &str) -> Result<Vec<u8>, CodegenError> {
    let t = tok.trim();
    let inner = t
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .ok_or_else(|| {
            CodegenError::unsupported(&format!("global_asm string literal `{tok}`"))
        })?;
    let bytes = inner.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'\\' {
            out.push(bytes[i]);
            i += 1;
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            return Err(CodegenError::unsupported(
                "global_asm unterminated escape in string literal",
            ));
        }
        match bytes[i] {
            b'n' => {
                out.push(b'\n');
                i += 1;
            }
            b'r' => {
                out.push(b'\r');
                i += 1;
            }
            b't' => {
                out.push(b'\t');
                i += 1;
            }
            b'\\' => {
                out.push(b'\\');
                i += 1;
            }
            b'"' => {
                out.push(b'"');
                i += 1;
            }
            b'\'' => {
                out.push(b'\'');
                i += 1;
            }
            b'a' => {
                out.push(0x07);
                i += 1;
            }
            b'b' => {
                out.push(0x08);
                i += 1;
            }
            b'f' => {
                out.push(0x0c);
                i += 1;
            }
            b'v' => {
                out.push(0x0b);
                i += 1;
            }
            b'x' => {
                i += 1;
                let start = i;
                while i < bytes.len() && i - start < 2 && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                }
                if i == start {
                    return Err(CodegenError::unsupported(
                        "global_asm invalid \\x escape in string literal",
                    ));
                }
                let val = u8::from_str_radix(&inner[start..i], 16).map_err(|_| {
                    CodegenError::unsupported("global_asm invalid \\x escape in string literal")
                })?;
                out.push(val);
            }
            b'0'..=b'7' => {
                let start = i;
                let mut val = 0u32;
                while i < bytes.len() && i - start < 3 && (b'0'..=b'7').contains(&bytes[i]) {
                    val = val * 8 + u32::from(bytes[i] - b'0');
                    i += 1;
                }
                if val > 255 {
                    return Err(CodegenError::unsupported(
                        "global_asm octal escape out of byte range",
                    ));
                }
                out.push(val as u8);
            }
            other => {
                return Err(CodegenError::unsupported(&format!(
                    "global_asm string escape `\\{}`",
                    other as char
                )));
            }
        }
    }
    Ok(out)
}

fn parse_data_expr(tok: &str) -> Result<DataExpr, CodegenError> {
    let t = tok.trim();
    if t.is_empty() {
        return Err(CodegenError::unsupported("global_asm empty data operand"));
    }
    if let Some(v) = parse_i128_imm(t) {
        return Ok(DataExpr::Int(v));
    }
    // Check `sym + imm` or `sym - imm`.
    if let Some(op_idx) = t.find(['+', '-']) {
        let lhs = t[..op_idx].trim();
        let rhs = t[op_idx..].trim();
        if is_valid_symbol_name(lhs)
            && !lhs.bytes().all(|b| b.is_ascii_digit())
            && let Some(off) = parse_i128_imm(rhs)
            && let Ok(addend) = i64::try_from(off)
        {
            return Ok(DataExpr::Symbol {
                name: lhs.to_owned(),
                addend,
            });
        }
        return Err(CodegenError::unsupported(&format!(
            "global_asm data expression `{t}`"
        )));
    }
    if is_valid_symbol_name(t) {
        return Ok(DataExpr::Symbol {
            name: t.to_owned(),
            addend: 0,
        });
    }
    Err(CodegenError::unsupported(&format!(
        "global_asm data operand `{t}`"
    )))
}

const MACHO_VALID_SECTION_TYPES: &[&str] = &[
    "regular",
    "zerofill",
    "cstring_literals",
    "4byte_literals",
    "8byte_literals",
    "16byte_literals",
    "literal_pointers",
    "non_lazy_symbol_pointers",
    "lazy_symbol_pointers",
    "symbol_stubs",
    "mod_init_funcs",
    "mod_term_funcs",
    "coalesced",
    "gb_zerofill",
    "interposing",
    "dtrace_dof",
    "lazy_dylib_symbol_pointers",
    "thread_local_regular",
    "thread_local_zerofill",
    "thread_local_variables",
    "thread_local_variable_pointers",
    "thread_local_init_function_pointers",
];

const MACHO_VALID_SECTION_ATTRS: &[&str] = &[
    "pure_instructions",
    "no_toc",
    "strip_static_syms",
    "no_dead_strip",
    "live_support",
    "self_modifying_code",
    "debug",
    "some_instructions",
    "ext_reloc",
    "loc_reloc",
];

fn parse_section_spec(arg: &str, obj_fmt: ObjectFormat) -> Result<SectionState, CodegenError> {
    let raw_parts = split_csv_respecting_quotes(arg);
    let first = unquote_token(raw_parts.first().copied().unwrap_or(""));
    if first.is_empty() {
        return Err(CodegenError::unsupported("global_asm empty section name"));
    }
    if first == ".note.GNU-stack" {
        return Ok(SectionState::Ignored);
    }

    if obj_fmt == ObjectFormat::MachO {
        if raw_parts.len() == 1 {
            return match first {
                ".text" => Ok(SectionState::Text {
                    override_spec: None,
                }),
                ".rodata" => Ok(SectionState::Data {
                    kind: ObjSectionKind::Rodata,
                    override_spec: None,
                    retained: false,
                    emit_empty_anchor: false,
                }),
                ".data" => Ok(SectionState::Data {
                    kind: ObjSectionKind::Data,
                    override_spec: None,
                    retained: false,
                    emit_empty_anchor: false,
                }),
                ".bss" => Ok(SectionState::Data {
                    kind: ObjSectionKind::Bss,
                    override_spec: None,
                    retained: false,
                    emit_empty_anchor: false,
                }),
                _ => Err(CodegenError::unsupported(&format!(
                    "global_asm Mach-O section `{arg}`"
                ))),
            };
        }
        if raw_parts.len() > 4 {
            return Err(CodegenError::unsupported(&format!(
                "global_asm Mach-O section `{arg}` has too many components"
            )));
        }
        let seg = first;
        let sect = unquote_token(raw_parts[1]);
        if seg.is_empty() || sect.is_empty() || seg.len() > 16 || sect.len() > 16 {
            return Err(CodegenError::unsupported(&format!(
                "global_asm Mach-O section `{arg}`"
            )));
        }
        let ty = raw_parts.get(2).map(|s| s.trim()).filter(|s| !s.is_empty());
        let attrs = raw_parts.get(3).map(|s| s.trim()).filter(|s| !s.is_empty());

        if let Some(ty_str) = ty
            && !MACHO_VALID_SECTION_TYPES.contains(&ty_str)
        {
            return Err(CodegenError::unsupported(&format!(
                "global_asm Mach-O section type `{ty_str}` in `{arg}`"
            )));
        }

        let mut retained = false;
        let mut has_inst_attr = false;
        if let Some(attrs_str) = attrs {
            for attr in attrs_str.split('+').map(str::trim).filter(|s| !s.is_empty()) {
                if !MACHO_VALID_SECTION_ATTRS.contains(&attr) {
                    return Err(CodegenError::unsupported(&format!(
                        "global_asm Mach-O section attribute `{attr}` in `{arg}`"
                    )));
                }
                if attr == "no_dead_strip" {
                    retained = true;
                }
                if matches!(attr, "pure_instructions" | "some_instructions") {
                    has_inst_attr = true;
                }
            }
        }

        let mut normalized = format!("{seg},{sect}");
        if let Some(ty_str) = ty {
            normalized.push(',');
            normalized.push_str(ty_str);
            if let Some(attrs_str) = attrs {
                normalized.push(',');
                normalized.push_str(attrs_str);
            }
        } else if attrs.is_some() {
            return Err(CodegenError::unsupported(&format!(
                "global_asm Mach-O section `{arg}` has attributes without section type"
            )));
        }

        let is_std_text = seg == "__TEXT" && sect == "__text";
        if is_std_text || has_inst_attr {
            let override_spec = if is_std_text && !retained {
                None
            } else {
                Some(normalized)
            };
            return Ok(SectionState::Text { override_spec });
        }

        let is_zerofill = matches!(
            ty,
            Some("zerofill" | "gb_zerofill" | "thread_local_zerofill")
        );
        if is_zerofill {
            let kind = if ty == Some("thread_local_zerofill") {
                ObjSectionKind::TlsBss
            } else {
                ObjSectionKind::Bss
            };
            return Ok(SectionState::Data {
                kind,
                override_spec: Some(normalized),
                retained,
                emit_empty_anchor: false,
            });
        }

        let kind = match ty {
            Some("thread_local_regular") => ObjSectionKind::TlsData,
            Some("mod_init_funcs") => ObjSectionKind::InitArray,
            Some("mod_term_funcs") => ObjSectionKind::FiniArray,
            _ if seg == "__TEXT" || seg == "__DATA_CONST" => ObjSectionKind::Rodata,
            _ => ObjSectionKind::Data,
        };
        return Ok(SectionState::Data {
            kind,
            override_spec: Some(normalized),
            retained,
            emit_empty_anchor: retained,
        });
    }

    // ELF / COFF section specification: `name[,"flags"[,%type|@type[,unique,N]]]`
    if first.starts_with(".note.") {
        return Err(CodegenError::unsupported(&format!(
            "global_asm section `{arg}`"
        )));
    }
    let flags = raw_parts
        .get(1)
        .map(|s| unquote_token(s))
        .unwrap_or("");
    let raw_ty = raw_parts.get(2).map(|s| s.trim()).unwrap_or("");
    let ty = raw_ty
        .strip_prefix('%')
        .or_else(|| raw_ty.strip_prefix('@'))
        .unwrap_or(raw_ty);
    if !ty.is_empty() && !matches!(ty, "progbits" | "nobits" | "init_array" | "fini_array") {
        return Err(CodegenError::unsupported(&format!(
            "global_asm section type `{raw_ty}` in `{arg}`"
        )));
    }
    if flags.contains('G') {
        return Err(CodegenError::unsupported(&format!(
            "global_asm COMDAT group section `{arg}`"
        )));
    }

    // Validate optional trailing arguments beyond type (e.g. `,unique,4026531840` or merge entsize).
    if raw_parts.len() > 3 {
        let mut idx = 3usize;
        if flags.contains('M') && idx < raw_parts.len() && parse_i128_imm(raw_parts[idx]).is_some()
        {
            idx += 1;
        }
        if idx < raw_parts.len() {
            if raw_parts[idx].trim() == "unique"
                && idx + 2 == raw_parts.len()
                && parse_i128_imm(raw_parts[idx + 1]).is_some_and(|v| v >= 0)
            {
                // Valid GNU/LLVM unique section ID (used by `link-section` anchors).
            } else {
                return Err(CodegenError::unsupported(&format!(
                    "global_asm section `{arg}`"
                )));
            }
        }
    }

    let is_exec = flags.contains('x') || first == ".text" || first.starts_with(".text.");
    let is_write = flags.contains('w')
        || first == ".data"
        || first.starts_with(".data.")
        || first == ".bss"
        || first.starts_with(".bss.");
    let is_nobits = ty == "nobits" || first == ".bss" || first.starts_with(".bss.");
    let is_tls = flags.contains('T') || first == ".tdata" || first == ".tbss";
    let retained = flags.contains('R');
    let is_init_array =
        ty == "init_array" || first == ".init_array" || first.starts_with(".init_array.");
    let is_fini_array =
        ty == "fini_array" || first == ".fini_array" || first.starts_with(".fini_array.");

    if is_exec {
        let override_spec = if first == ".text" {
            None
        } else {
            Some(first.to_owned())
        };
        return Ok(SectionState::Text { override_spec });
    }
    if is_nobits {
        let kind = if is_tls {
            ObjSectionKind::TlsBss
        } else {
            ObjSectionKind::Bss
        };
        let override_spec = if first == ".bss" || first == ".tbss" {
            None
        } else {
            Some(first.to_owned())
        };
        return Ok(SectionState::Data {
            kind,
            override_spec,
            retained,
            emit_empty_anchor: false,
        });
    }

    let kind = if is_init_array {
        ObjSectionKind::InitArray
    } else if is_fini_array {
        ObjSectionKind::FiniArray
    } else if is_tls {
        ObjSectionKind::TlsData
    } else if is_write {
        ObjSectionKind::Data
    } else {
        ObjSectionKind::Rodata
    };
    let is_std = matches!(
        first,
        ".rodata" | ".data" | ".tdata" | ".init_array" | ".fini_array"
    );
    let override_spec = if is_std { None } else { Some(first.to_owned()) };
    let emit_empty_anchor = retained || (override_spec.is_some() && flags.contains('a'));
    Ok(SectionState::Data {
        kind,
        override_spec,
        retained,
        emit_empty_anchor,
    })
}

fn linker_name_for_ir(name: &str, obj_fmt: ObjectFormat) -> String {
    if let Some(stripped) = name.strip_prefix('\x01') {
        stripped.to_owned()
    } else if obj_fmt == ObjectFormat::MachO {
        let mut s = String::with_capacity(name.len() + 1);
        s.push('_');
        s.push_str(name);
        s
    } else {
        name.to_owned()
    }
}

fn parse_inst_stmt(stmt: &str) -> Result<FuncStmt, CodegenError> {
    let mut split = stmt.splitn(2, |c: char| c.is_ascii_whitespace());
    let mnemonic = split.next().unwrap_or("").to_ascii_lowercase();
    let rest = split.next().unwrap_or("").trim();
    let ops = if rest.is_empty() {
        Vec::new()
    } else {
        split_asm_operands(rest)
    };

    if mnemonic == "b" && ops.len() == 1 {
        return Ok(FuncStmt::Branch {
            cond: None,
            target: parse_branch_target(ops[0])?,
        });
    }
    if mnemonic == "bl" && ops.len() == 1 {
        return Ok(FuncStmt::Bl {
            target: parse_branch_target(ops[0])?,
        });
    }
    if ops.len() == 1
        && let Some(cond_s) = mnemonic.strip_prefix("b.").or_else(|| {
            (mnemonic.len() == 3 && mnemonic.starts_with('b')).then_some(&mnemonic[1..])
        })
        && let Some(cond) = parse_cond_code(cond_s)
    {
        return Ok(FuncStmt::Branch {
            cond: Some(cond),
            target: parse_branch_target(ops[0])?,
        });
    }
    if matches!(mnemonic.as_str(), "cbz" | "cbnz") && ops.len() == 2 {
        let (rt, size) = parse_fixed_gpr(ops[0])?;
        return Ok(FuncStmt::Cbz {
            size,
            nonzero: mnemonic == "cbnz",
            rt,
            target: parse_branch_target(ops[1])?,
        });
    }
    if mnemonic == "adr" && ops.len() == 2 {
        let (rd, size) = parse_fixed_gpr(ops[0])?;
        if size != Size::X {
            return Err(CodegenError::unsupported(
                "global_asm `adr` requires 64-bit destination register",
            ));
        }
        return Ok(FuncStmt::Adr {
            rd,
            target: parse_branch_target(ops[1])?,
        });
    }

    let step = parse_fixed_asm_statement(stmt)?;
    Ok(FuncStmt::Step(step))
}

fn fixed_gpr(r: AsmGpr) -> Result<Gpr, CodegenError> {
    match r {
        AsmGpr::Fixed(g) => Ok(g),
        AsmGpr::Op(_) => Err(CodegenError::unsupported(
            "global_asm placeholder GPR operand",
        )),
    }
}

fn fixed_fpr(r: AsmFpr) -> Result<PhysVReg, CodegenError> {
    match r {
        AsmFpr::Fixed(v) => Ok(v),
        AsmFpr::Op(_) => Err(CodegenError::unsupported(
            "global_asm placeholder vector operand",
        )),
    }
}

fn direct_addr_mode(bytes: i64, offset: i64) -> Result<AddrMode, CodegenError> {
    if offset >= 0 && offset % bytes == 0 && (offset / bytes) <= 4095 {
        Ok(AddrMode::Scaled(offset as u32))
    } else if (-256..=255).contains(&offset) {
        Ok(AddrMode::Unscaled(offset as i16))
    } else {
        Err(CodegenError::unsupported(&format!(
            "global_asm memory offset `{offset}` out of direct addressing range"
        )))
    }
}

fn emit_fixed_step(a: &mut Assembler, step: &AsmStep) -> Result<(), CodegenError> {
    match *step {
        AsmStep::Raw(inst) => a.emit(inst),
        AsmStep::RawVec3 {
            base_word,
            rd,
            rn,
            rm,
            rm_low16,
        } => {
            let rd = fixed_fpr(rd)?.hw();
            let rn = fixed_fpr(rn)?.hw();
            let rm = fixed_fpr(rm)?.hw();
            if rm_low16 && rm >= 16 {
                return Err(CodegenError::unsupported(
                    "global_asm indexed .h operand requires v0..v15",
                ));
            }
            a.emit(A64Inst::RawWord(base_word | (rm << 16) | (rn << 5) | rd));
        }
        AsmStep::Mrs { rt, reg } => a.emit(A64Inst::Mrs {
            rt: fixed_gpr(rt)?,
            reg,
        }),
        AsmStep::Msr { reg, rt } => a.emit(A64Inst::Msr {
            reg,
            rt: fixed_gpr(rt)?,
        }),
        AsmStep::Mov { size, rd, src } => {
            let rd = fixed_gpr(rd)?;
            match src {
                AsmRhs::Reg(rn) => a.emit(A64Inst::mov(size, rd, fixed_gpr(rn)?)),
                AsmRhs::Imm(v) => {
                    for inst in materialize_imm64(rd, v, size).iter() {
                        a.emit(*inst);
                    }
                }
            }
        }
        AsmStep::UnOp { op, size, rd, rn } => {
            let rd = fixed_gpr(rd)?;
            let rn = fixed_gpr(rn)?;
            let inst = match op {
                AsmUnOp::Mvn => A64Inst::mvn(size, rd, rn),
                AsmUnOp::Neg => A64Inst::neg(size, rd, rn),
                AsmUnOp::Rbit => A64Inst::DataProc1 {
                    op: crate::enc::DataProc1Op::Rbit,
                    size,
                    rd,
                    rn,
                },
                AsmUnOp::Rev => A64Inst::DataProc1 {
                    op: crate::enc::DataProc1Op::Rev,
                    size,
                    rd,
                    rn,
                },
                AsmUnOp::Rev16 => A64Inst::DataProc1 {
                    op: crate::enc::DataProc1Op::Rev16,
                    size,
                    rd,
                    rn,
                },
                AsmUnOp::Rev32 => A64Inst::DataProc1 {
                    op: crate::enc::DataProc1Op::Rev32,
                    size,
                    rd,
                    rn,
                },
                AsmUnOp::Clz => A64Inst::DataProc1 {
                    op: crate::enc::DataProc1Op::Clz,
                    size,
                    rd,
                    rn,
                },
            };
            a.emit(inst);
        }
        AsmStep::DataProc2(op, size, rd, rn, rm) => a.emit(A64Inst::DataProc2 {
            op,
            size,
            rd: fixed_gpr(rd)?,
            rn: fixed_gpr(rn)?,
            rm: fixed_gpr(rm)?,
        }),
        AsmStep::AddSub {
            op,
            size,
            rd,
            rn,
            rhs,
        } => {
            let rd = fixed_gpr(rd)?;
            let rn = fixed_gpr(rn)?;
            let inst = match rhs {
                AsmRhs::Reg(rm) => A64Inst::add_reg(op, size, rd, rn, fixed_gpr(rm)?),
                AsmRhs::Imm(v) => {
                    let (imm12, lsl12) = if v < 4096 {
                        (v as u16, false)
                    } else {
                        ((v >> 12) as u16, true)
                    };
                    A64Inst::AddSubImm {
                        op,
                        size,
                        rd,
                        rn,
                        imm12,
                        lsl12,
                    }
                }
            };
            a.emit(inst);
        }
        AsmStep::Logic {
            op,
            size,
            rd,
            rn,
            rhs,
        } => {
            let rd = fixed_gpr(rd)?;
            let rn = fixed_gpr(rn)?;
            let inst = match rhs {
                AsmRhs::Reg(rm) => A64Inst::logic(op, size, rd, rn, fixed_gpr(rm)?),
                AsmRhs::Imm(v) => {
                    let imm_op = match op {
                        crate::enc::LogicOp::And => LogicImmOp::And,
                        crate::enc::LogicOp::Orr => LogicImmOp::Orr,
                        crate::enc::LogicOp::Eor => LogicImmOp::Eor,
                        crate::enc::LogicOp::Ands => LogicImmOp::Ands,
                        _ => {
                            return Err(CodegenError::unsupported(
                                "global_asm inverted logic immediate",
                            ));
                        }
                    };
                    A64Inst::logic_imm(imm_op, size, rd, rn, v).ok_or_else(|| {
                        CodegenError::unsupported("global_asm non-encodable logic immediate")
                    })?
                }
            };
            a.emit(inst);
        }
        AsmStep::Shift {
            shift,
            size,
            rd,
            rn,
            rhs,
        } => {
            let rd = fixed_gpr(rd)?;
            let rn = fixed_gpr(rn)?;
            let inst = match rhs {
                AsmRhs::Reg(rm) => A64Inst::DataProc2 {
                    op: match shift {
                        crate::enc::Shift::Lsl => crate::enc::DataProc2Op::Lslv,
                        crate::enc::Shift::Lsr => crate::enc::DataProc2Op::Lsrv,
                        crate::enc::Shift::Asr => crate::enc::DataProc2Op::Asrv,
                        crate::enc::Shift::Ror => crate::enc::DataProc2Op::Rorv,
                    },
                    size,
                    rd,
                    rn,
                    rm: fixed_gpr(rm)?,
                },
                AsmRhs::Imm(amt) => {
                    let bits = match size {
                        Size::W => 32u8,
                        Size::X => 64u8,
                    };
                    let n = (amt as u8) & (bits - 1);
                    match shift {
                        crate::enc::Shift::Lsl => A64Inst::lsl_imm(size, rd, rn, n),
                        crate::enc::Shift::Lsr => A64Inst::lsr_imm(size, rd, rn, n),
                        crate::enc::Shift::Asr => A64Inst::asr_imm(size, rd, rn, n),
                        crate::enc::Shift::Ror => A64Inst::Extr {
                            size,
                            rd,
                            rn,
                            rm: rn,
                            lsb: n,
                        },
                    }
                }
            };
            a.emit(inst);
        }
        AsmStep::Cmp {
            is_cmn,
            size,
            rn,
            rhs,
        } => {
            let rn = fixed_gpr(rn)?;
            let op = if is_cmn {
                crate::enc::AddSubOp::Adds
            } else {
                crate::enc::AddSubOp::Subs
            };
            let inst = match rhs {
                AsmRhs::Reg(rm) => A64Inst::add_reg(op, size, Gpr::ZR, rn, fixed_gpr(rm)?),
                AsmRhs::Imm(v) => {
                    let (imm12, lsl12) = if v < 4096 {
                        (v as u16, false)
                    } else {
                        ((v >> 12) as u16, true)
                    };
                    A64Inst::AddSubImm {
                        op,
                        size,
                        rd: Gpr::ZR,
                        rn,
                        imm12,
                        lsl12,
                    }
                }
            };
            a.emit(inst);
        }
        AsmStep::Tst { size, rn, rhs } => {
            let rn = fixed_gpr(rn)?;
            let inst = match rhs {
                AsmRhs::Reg(rm) => A64Inst::tst(size, rn, fixed_gpr(rm)?),
                AsmRhs::Imm(v) => A64Inst::logic_imm(LogicImmOp::Ands, size, Gpr::ZR, rn, v)
                    .ok_or_else(|| {
                        CodegenError::unsupported("global_asm non-encodable tst immediate")
                    })?,
            };
            a.emit(inst);
        }
        AsmStep::LdSt {
            load,
            op,
            rt,
            rn,
            off,
        } => {
            let rn = fixed_gpr(rn)?;
            let mode = match off {
                AsmMemOff::Imm(offset) => direct_addr_mode(i64::from(op.bytes()), offset)?,
                AsmMemOff::Reg {
                    rm,
                    extend,
                    shifted,
                } => AddrMode::Reg {
                    rm: fixed_gpr(rm)?,
                    extend,
                    shifted,
                },
            };
            match (op, rt) {
                (MemOp::Int(iop), AsmDataReg::Gpr(g)) => {
                    a.emit(A64Inst::ldst(iop, fixed_gpr(g)?, rn, mode));
                }
                (MemOp::Fp(fsz), AsmDataReg::Fpr(f)) => {
                    a.emit(A64Inst::LoadStoreFp {
                        load,
                        size: fsz,
                        rt: fixed_fpr(f)?,
                        rn,
                        mode,
                    });
                }
                _ => {
                    return Err(CodegenError::unsupported(
                        "global_asm load/store operand class mismatch",
                    ));
                }
            }
        }
        AsmStep::Prfm {
            prfop,
            rn,
            off,
            unscaled,
        } => {
            let rn = fixed_gpr(rn)?;
            let mode = match off {
                AsmMemOff::Imm(offset) if unscaled && (-256..=255).contains(&offset) => {
                    AddrMode::Unscaled(offset as i16)
                }
                AsmMemOff::Imm(offset) => direct_addr_mode(8, offset)?,
                AsmMemOff::Reg {
                    rm,
                    extend,
                    shifted,
                } => AddrMode::Reg {
                    rm: fixed_gpr(rm)?,
                    extend,
                    shifted,
                },
            };
            a.emit(A64Inst::Prfm { prfop, rn, mode });
        }
        AsmStep::VMov { rd, rn } => a.emit(A64Inst::vmov(fixed_fpr(rd)?, fixed_fpr(rn)?)),
        AsmStep::VecBin(op, arr, rd, rn, rm) => {
            a.emit(A64Inst::vec(
                op,
                arr,
                fixed_fpr(rd)?,
                fixed_fpr(rn)?,
                fixed_fpr(rm)?,
            ));
        }
        AsmStep::VecIndexed(op, arr, rd, rn, rm, index) => {
            a.emit(A64Inst::VecIndexed {
                op,
                arr,
                rd: fixed_fpr(rd)?,
                rn: fixed_fpr(rn)?,
                rm: fixed_fpr(rm)?,
                index,
            });
        }
        AsmStep::VecDupElem(arr, rd, rn, index) => {
            a.emit(A64Inst::VecDupElement {
                arr,
                rd: fixed_fpr(rd)?,
                rn: fixed_fpr(rn)?,
                index,
            });
        }
        AsmStep::VecUn(op, arr, rd, rn) => {
            a.emit(A64Inst::vec_un(op, arr, fixed_fpr(rd)?, fixed_fpr(rn)?));
        }
        AsmStep::VecShiftImm(op, arr, rd, rn, shift) => a.emit(A64Inst::VecShiftImm {
            op,
            arr,
            rd: fixed_fpr(rd)?,
            rn: fixed_fpr(rn)?,
            shift,
        }),
        AsmStep::Crypto2(op, rd, rn) => a.emit(A64Inst::Crypto2 {
            op,
            rd: fixed_fpr(rd)?,
            rn: fixed_fpr(rn)?,
        }),
        AsmStep::Crypto3(op, rd, rn, rm) => a.emit(A64Inst::Crypto3 {
            op,
            rd: fixed_fpr(rd)?,
            rn: fixed_fpr(rn)?,
            rm: fixed_fpr(rm)?,
        }),
        AsmStep::FpUnary { op, size, rd, rn } => a.emit(A64Inst::FpUnary {
            op,
            size,
            rd: fixed_fpr(rd)?,
            rn: fixed_fpr(rn)?,
        }),
        AsmStep::FpBinary {
            op,
            size,
            rd,
            rn,
            rm,
        } => a.emit(A64Inst::FpBinary {
            op,
            size,
            rd: fixed_fpr(rd)?,
            rn: fixed_fpr(rn)?,
            rm: fixed_fpr(rm)?,
        }),
        AsmStep::FpTernary(op, size, rd, rn, rm, ra) => a.emit(A64Inst::FpTernary {
            op,
            size,
            rd: fixed_fpr(rd)?,
            rn: fixed_fpr(rn)?,
            rm: fixed_fpr(rm)?,
            ra: fixed_fpr(ra)?,
        }),
        AsmStep::FpCvt { from, to, rd, rn } => a.emit(A64Inst::FpCvt {
            from,
            to,
            rd: fixed_fpr(rd)?,
            rn: fixed_fpr(rn)?,
        }),
        AsmStep::CondSelect {
            op,
            size,
            rd,
            rn,
            rm,
            cond,
        } => a.emit(A64Inst::CondSelect {
            op,
            size,
            rd: fixed_gpr(rd)?,
            rn: fixed_gpr(rn)?,
            rm: fixed_gpr(rm)?,
            cond,
        }),
        AsmStep::CondCompare(op, size, rn, rhs, nzcv, cond) => {
            let rhs = match rhs {
                AsmRhs::Reg(rm) => CcmpRhs::Reg(fixed_gpr(rm)?),
                AsmRhs::Imm(v) => CcmpRhs::Imm(v as u8),
            };
            a.emit(A64Inst::CondCompare {
                op,
                size,
                rn: fixed_gpr(rn)?,
                rhs,
                nzcv,
                cond,
            });
        }
        AsmStep::AddSubCarry {
            op,
            size,
            rd,
            rn,
            rm,
        } => a.emit(A64Inst::AddSubCarry {
            op,
            size,
            rd: fixed_gpr(rd)?,
            rn: fixed_gpr(rn)?,
            rm: fixed_gpr(rm)?,
        }),
        AsmStep::LoadAcquire { size, rt, rn } => a.emit(A64Inst::LoadAcquire {
            size,
            rt: fixed_gpr(rt)?,
            rn: fixed_gpr(rn)?,
        }),
        AsmStep::StoreRelease { size, rt, rn } => a.emit(A64Inst::StoreRelease {
            size,
            rt: fixed_gpr(rt)?,
            rn: fixed_gpr(rn)?,
        }),
        AsmStep::LoadStorePair {
            op,
            rt,
            rt2,
            rn,
            mode,
            offset,
        } => a.emit(A64Inst::LoadStorePair {
            op,
            rt: fixed_gpr(rt)?,
            rt2: fixed_gpr(rt2)?,
            rn: fixed_gpr(rn)?,
            mode,
            offset,
        }),
        AsmStep::LoadStorePairFp {
            load,
            size,
            rt,
            rt2,
            rn,
            mode,
            offset,
        } => a.emit(A64Inst::LoadStorePairFp {
            load,
            size,
            rt: fixed_fpr(rt)?,
            rt2: fixed_fpr(rt2)?,
            rn: fixed_gpr(rn)?,
            mode,
            offset,
        }),
        AsmStep::SysCache { base_word, rt } => {
            let rt = fixed_gpr(rt)?;
            let rt_bits = if rt.is_zr() { 31u32 } else { rt.hw() };
            a.emit(A64Inst::RawWord(base_word | rt_bits));
        }
        AsmStep::LoadExclusive {
            acquire,
            size,
            rt,
            rn,
        } => a.emit(A64Inst::LoadExclusive {
            acquire,
            size,
            rt: fixed_gpr(rt)?,
            rn: fixed_gpr(rn)?,
        }),
        AsmStep::StoreExclusive {
            release,
            size,
            rs,
            rt,
            rn,
        } => a.emit(A64Inst::StoreExclusive {
            release,
            size,
            rs: fixed_gpr(rs)?,
            rt: fixed_gpr(rt)?,
            rn: fixed_gpr(rn)?,
        }),
        AsmStep::LoadExclusivePair {
            acquire,
            size,
            rt,
            rt2,
            rn,
        } => a.emit(A64Inst::LoadExclusivePair {
            acquire,
            size,
            rt: fixed_gpr(rt)?,
            rt2: fixed_gpr(rt2)?,
            rn: fixed_gpr(rn)?,
        }),
        AsmStep::StoreExclusivePair {
            release,
            size,
            rs,
            rt,
            rt2,
            rn,
        } => a.emit(A64Inst::StoreExclusivePair {
            release,
            size,
            rs: fixed_gpr(rs)?,
            rt: fixed_gpr(rt)?,
            rt2: fixed_gpr(rt2)?,
            rn: fixed_gpr(rn)?,
        }),
        AsmStep::Cas(size, acquire, release, rs, rt, rn) => a.emit(A64Inst::Cas {
            size,
            acquire,
            release,
            rs: fixed_gpr(rs)?,
            rt: fixed_gpr(rt)?,
            rn: fixed_gpr(rn)?,
        }),
        AsmStep::Casp(size, acquire, release, rs, rt, rn) => a.emit(A64Inst::Casp {
            size,
            acquire,
            release,
            rs: fixed_gpr(rs)?,
            rt: fixed_gpr(rt)?,
            rn: fixed_gpr(rn)?,
        }),
        AsmStep::LoadStorePairOrdered { load, rt, rt2, rn } => {
            a.emit(A64Inst::LoadStorePairOrdered {
                load,
                rt: fixed_gpr(rt)?,
                rt2: fixed_gpr(rt2)?,
                rn: fixed_gpr(rn)?,
            });
        }
        AsmStep::AtomicPair128(op, acquire, release, rt, rt2, rn) => {
            a.emit(A64Inst::AtomicPair128 {
                op,
                acquire,
                release,
                rt: fixed_gpr(rt)?,
                rt2: fixed_gpr(rt2)?,
                rn: fixed_gpr(rn)?,
            });
        }
        AsmStep::Ret(rn) => a.emit(A64Inst::Ret { rn: fixed_gpr(rn)? }),
        AsmStep::Br(rn) => a.emit(A64Inst::Br { rn: fixed_gpr(rn)? }),
        AsmStep::Blr(rn) => a.emit(A64Inst::Blr { rn: fixed_gpr(rn)? }),
        AsmStep::Label(_)
        | AsmStep::Branch { .. }
        | AsmStep::Bl { .. }
        | AsmStep::Cbz { .. }
        | AsmStep::Adr { .. } => {
            return Err(CodegenError::unsupported("global_asm internal control step"));
        }
    }
    Ok(())
}

/// Assembles all non-empty `module.global_asm` blocks into AArch64 functions and any
/// additional external symbols referenced solely by `global_asm!`.
///
/// For full output including assembled data objects and weak extern symbols, see
/// [`assemble_global_asm_full`].
pub(crate) fn assemble_global_asm(
    module: &Module,
    func_syms: &[SymRef],
    data_syms: &[SymRef],
    next_sym: &mut u32,
) -> Result<(Vec<GlobalAsmFunction>, Vec<GlobalAsmExtern>), CodegenError> {
    let out = assemble_global_asm_full(module, func_syms, data_syms, next_sym)?;
    Ok((out.functions, out.externs))
}

/// Assembles all non-empty `module.global_asm` blocks into AArch64 functions, static data
/// objects (including custom sections pushed via `.pushsection`), external symbols, and
/// weak-extern markers for existing IR symbols.
pub fn assemble_global_asm_full(
    module: &Module,
    func_syms: &[SymRef],
    data_syms: &[SymRef],
    next_sym: &mut u32,
) -> Result<GlobalAsmOutput, CodegenError> {
    if module.global_asm.iter().all(|s| s.trim().is_empty()) {
        return Ok(GlobalAsmOutput::default());
    }

    let obj_fmt = module.target.object_format();
    let mut globals: FxHashSet<String> = FxHashSet::default();
    let mut weaks: FxHashSet<String> = FxHashSet::default();
    let mut weak_order: Vec<String> = Vec::new();
    let mut hiddens: FxHashSet<String> = FxHashSet::default();
    let mut retained_syms: FxHashSet<String> = FxHashSet::default();
    let mut raw_funcs: Vec<RawFunc> = Vec::new();
    let mut raw_data: Vec<RawData> = Vec::new();
    let mut current_func: Option<RawFunc> = None;
    let mut current_data: Option<RawData> = None;
    let mut current_section = SectionState::Text {
        override_spec: None,
    };
    let mut prev_section = SectionState::Text {
        override_spec: None,
    };
    let mut section_stack: Vec<(SectionState, SectionState)> = Vec::new();
    let mut section_had_items = false;
    let mut pending_align: u32 = current_section.default_align();

    let finish_items = |current_func: &mut Option<RawFunc>,
                        current_data: &mut Option<RawData>,
                        raw_funcs: &mut Vec<RawFunc>,
                        raw_data: &mut Vec<RawData>| {
        if let Some(f) = current_func.take() {
            raw_funcs.push(f);
        }
        if let Some(d) = current_data.take() {
            raw_data.push(d);
        }
    };

    let leave_section = |current_section: &SectionState,
                         section_had_items: bool,
                         current_func: &mut Option<RawFunc>,
                         current_data: &mut Option<RawData>,
                         raw_funcs: &mut Vec<RawFunc>,
                         raw_data: &mut Vec<RawData>| {
        finish_items(current_func, current_data, raw_funcs, raw_data);
        if !section_had_items
            && let SectionState::Data {
                kind,
                override_spec,
                retained,
                emit_empty_anchor: true,
            } = current_section
        {
            raw_data.push(RawData {
                name: None,
                section: kind.clone(),
                section_override: override_spec.clone(),
                align: 1,
                retained: *retained,
                allow_empty: true,
                items: Vec::new(),
            });
        }
    };

    fn ensure_current_data<'a>(
        current_data: &'a mut Option<RawData>,
        current_section: &SectionState,
        pending_align: &mut u32,
        section_had_items: &mut bool,
    ) -> Result<&'a mut RawData, CodegenError> {
        let SectionState::Data {
            kind,
            override_spec,
            retained,
            ..
        } = current_section
        else {
            return Err(CodegenError::unsupported(
                "global_asm data directive outside a data section",
            ));
        };
        *section_had_items = true;
        if current_data.is_none() {
            *current_data = Some(RawData {
                name: None,
                section: kind.clone(),
                section_override: override_spec.clone(),
                align: (*pending_align).max(1),
                retained: *retained,
                allow_empty: false,
                items: Vec::new(),
            });
            *pending_align = 1;
        }
        Ok(current_data.as_mut().unwrap())
    }

    for block in &module.global_asm {
        let stripped = strip_asm_comments(block)?;
        for raw_line in stripped.lines() {
            let trimmed_line = raw_line.trim();
            if trimmed_line.is_empty() || trimmed_line.starts_with('#') {
                continue;
            }
            for raw_stmt in split_semicolons(trimmed_line) {
                let mut stmt = raw_stmt.trim();
                if stmt.is_empty() {
                    continue;
                }

                // Consume one or more leading labels on the same statement (`foo: ret`).
                loop {
                    let Some(colon) = stmt.find(':') else {
                        break;
                    };
                    let head = stmt[..colon].trim();
                    if head.is_empty()
                        || head.contains(char::is_whitespace)
                        || head.starts_with('"')
                    {
                        break;
                    }
                    // Numeric local label (`1:`)
                    if head.bytes().all(|b| b.is_ascii_digit()) {
                        let num: u32 = head.parse().map_err(|_| {
                            CodegenError::unsupported(&format!("global_asm numeric label `{head}`"))
                        })?;
                        if !current_section.is_text() {
                            return Err(CodegenError::unsupported(
                                "global_asm numeric label outside .text section",
                            ));
                        }
                        let Some(cur) = current_func.as_mut() else {
                            return Err(CodegenError::unsupported(
                                "global_asm numeric label before any function symbol",
                            ));
                        };
                        cur.stmts.push(FuncStmt::NumericLabel(num));
                        stmt = stmt[colon + 1..].trim();
                        continue;
                    }
                    if !is_valid_symbol_name(head) {
                        break;
                    }
                    match &current_section {
                        SectionState::Text { override_spec } => {
                            section_had_items = true;
                            if is_local_label_name(head, obj_fmt)
                                && !globals.contains(head)
                                && !weaks.contains(head)
                                && let Some(cur) = current_func.as_mut()
                            {
                                cur.stmts.push(FuncStmt::LocalLabel(head.to_owned()));
                            } else {
                                finish_items(
                                    &mut current_func,
                                    &mut current_data,
                                    &mut raw_funcs,
                                    &mut raw_data,
                                );
                                current_func = Some(RawFunc {
                                    name: head.to_owned(),
                                    align: pending_align.max(4),
                                    section_override: override_spec.clone(),
                                    stmts: Vec::new(),
                                });
                                pending_align = 4;
                            }
                        }
                        SectionState::Data {
                            kind,
                            override_spec,
                            retained,
                            ..
                        } => {
                            section_had_items = true;
                            finish_items(
                                &mut current_func,
                                &mut current_data,
                                &mut raw_funcs,
                                &mut raw_data,
                            );
                            current_data = Some(RawData {
                                name: Some(head.to_owned()),
                                section: kind.clone(),
                                section_override: override_spec.clone(),
                                align: pending_align.max(1),
                                retained: *retained,
                                allow_empty: false,
                                items: Vec::new(),
                            });
                            pending_align = 1;
                        }
                        SectionState::Ignored => {
                            return Err(CodegenError::unsupported(&format!(
                                "global_asm label `{head}` inside ignored section"
                            )));
                        }
                    }
                    stmt = stmt[colon + 1..].trim();
                    if stmt.is_empty() {
                        break;
                    }
                }
                if stmt.is_empty() {
                    continue;
                }

                // Directives (start with `.`, except `.inst` which is an encoded instruction).
                if stmt.starts_with('.') {
                    let mut sp = stmt.splitn(2, |c: char| c.is_ascii_whitespace());
                    let dir = sp.next().unwrap_or("").to_ascii_lowercase();
                    let arg = sp.next().unwrap_or("").trim();
                    match dir.as_str() {
                        ".inst" => {
                            if !current_section.is_text() {
                                return Err(CodegenError::unsupported(
                                    "global_asm `.inst` outside .text section",
                                ));
                            }
                            let Some(cur) = current_func.as_mut() else {
                                return Err(CodegenError::unsupported(
                                    "global_asm `.inst` before any function symbol",
                                ));
                            };
                            cur.stmts.push(parse_inst_stmt(stmt)?);
                        }
                        ".text" => {
                            leave_section(
                                &current_section,
                                section_had_items,
                                &mut current_func,
                                &mut current_data,
                                &mut raw_funcs,
                                &mut raw_data,
                            );
                            prev_section = current_section;
                            current_section = SectionState::Text {
                                override_spec: None,
                            };
                            section_had_items = false;
                            pending_align = current_section.default_align();
                        }
                        ".data" | ".rodata" | ".bss" | ".const" | ".const_data" => {
                            leave_section(
                                &current_section,
                                section_had_items,
                                &mut current_func,
                                &mut current_data,
                                &mut raw_funcs,
                                &mut raw_data,
                            );
                            let kind = match dir.as_str() {
                                ".rodata" | ".const" => ObjSectionKind::Rodata,
                                ".const_data" => ObjSectionKind::DataRelRo,
                                ".bss" => ObjSectionKind::Bss,
                                _ => ObjSectionKind::Data,
                            };
                            prev_section = current_section;
                            current_section = SectionState::Data {
                                kind,
                                override_spec: None,
                                retained: false,
                                emit_empty_anchor: false,
                            };
                            section_had_items = false;
                            pending_align = current_section.default_align();
                        }
                        ".section" => {
                            leave_section(
                                &current_section,
                                section_had_items,
                                &mut current_func,
                                &mut current_data,
                                &mut raw_funcs,
                                &mut raw_data,
                            );
                            let next_sec = parse_section_spec(arg, obj_fmt)?;
                            prev_section = current_section;
                            current_section = next_sec;
                            section_had_items = false;
                            pending_align = current_section.default_align();
                        }
                        ".pushsection" => {
                            leave_section(
                                &current_section,
                                section_had_items,
                                &mut current_func,
                                &mut current_data,
                                &mut raw_funcs,
                                &mut raw_data,
                            );
                            let next_sec = parse_section_spec(arg, obj_fmt)?;
                            section_stack.push((current_section.clone(), prev_section.clone()));
                            prev_section = current_section;
                            current_section = next_sec;
                            section_had_items = false;
                            pending_align = current_section.default_align();
                        }
                        ".popsection" => {
                            leave_section(
                                &current_section,
                                section_had_items,
                                &mut current_func,
                                &mut current_data,
                                &mut raw_funcs,
                                &mut raw_data,
                            );
                            let Some((saved_cur, saved_prev)) = section_stack.pop() else {
                                return Err(CodegenError::unsupported(
                                    "global_asm `.popsection` with empty section stack",
                                ));
                            };
                            current_section = saved_cur;
                            prev_section = saved_prev;
                            section_had_items = false;
                            pending_align = current_section.default_align();
                        }
                        ".previous" => {
                            leave_section(
                                &current_section,
                                section_had_items,
                                &mut current_func,
                                &mut current_data,
                                &mut raw_funcs,
                                &mut raw_data,
                            );
                            std::mem::swap(&mut current_section, &mut prev_section);
                            section_had_items = false;
                            pending_align = current_section.default_align();
                        }
                        ".globl" | ".global" => {
                            for sym in arg.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                                if !is_valid_symbol_name(sym) {
                                    return Err(CodegenError::unsupported(&format!(
                                        "global_asm `.globl` symbol `{sym}`"
                                    )));
                                }
                                globals.insert(sym.to_owned());
                            }
                        }
                        ".weak" | ".weak_definition" | ".weak_reference" => {
                            for sym in arg.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                                if !is_valid_symbol_name(sym) {
                                    return Err(CodegenError::unsupported(&format!(
                                        "global_asm `{dir}` symbol `{sym}`"
                                    )));
                                }
                                if weaks.insert(sym.to_owned()) {
                                    weak_order.push(sym.to_owned());
                                }
                            }
                        }
                        ".private_extern" | ".hidden" => {
                            for sym in arg.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                                if !is_valid_symbol_name(sym) {
                                    return Err(CodegenError::unsupported(&format!(
                                        "global_asm visibility symbol `{sym}`"
                                    )));
                                }
                                hiddens.insert(sym.to_owned());
                            }
                        }
                        ".no_dead_strip" => {
                            for sym in arg.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                                if !is_valid_symbol_name(sym) {
                                    return Err(CodegenError::unsupported(&format!(
                                        "global_asm `.no_dead_strip` symbol `{sym}`"
                                    )));
                                }
                                retained_syms.insert(sym.to_owned());
                            }
                        }
                        ".local" => {}
                        ".align" | ".p2align" | ".balign" => {
                            let parts = split_csv_respecting_quotes(arg);
                            let first = parts.first().copied().unwrap_or("").trim();
                            let raw_align = parse_u32_imm(first).ok_or_else(|| {
                                CodegenError::unsupported(&format!(
                                    "global_asm `{dir}` argument `{arg}`"
                                ))
                            })?;
                            let bytes = if dir == ".balign" {
                                if !raw_align.is_power_of_two() || raw_align > 4096 {
                                    return Err(CodegenError::unsupported(&format!(
                                        "global_asm `.balign {raw_align}` must be a power of two <= 4096"
                                    )));
                                }
                                raw_align
                            } else {
                                if raw_align > 12 {
                                    return Err(CodegenError::unsupported(&format!(
                                        "global_asm `{dir} {raw_align}` exceeds 4096-byte alignment"
                                    )));
                                }
                                1u32 << raw_align
                            };
                            let fill = match parts.get(1).map(|s| s.trim()).filter(|s| !s.is_empty())
                            {
                                Some(f_str) => {
                                    let v = parse_i128_imm(f_str).ok_or_else(|| {
                                        CodegenError::unsupported(&format!(
                                            "global_asm `{dir}` fill `{f_str}`"
                                        ))
                                    })?;
                                    (v as i64 & 0xff) as u8
                                }
                                None => 0u8,
                            };
                            let max_skip =
                                match parts.get(2).map(|s| s.trim()).filter(|s| !s.is_empty()) {
                                    Some(m_str) => Some(parse_u32_imm(m_str).ok_or_else(|| {
                                        CodegenError::unsupported(&format!(
                                            "global_asm `{dir}` max_skip `{m_str}`"
                                        ))
                                    })?),
                                    None => None,
                                };

                            if current_section.is_data() {
                                if let Some(cur) = current_data.as_mut() {
                                    cur.align = cur.align.max(bytes);
                                    if !cur.items.is_empty() {
                                        cur.items.push(DataItem::Align {
                                            align: bytes,
                                            fill,
                                            max_skip,
                                        });
                                    }
                                } else {
                                    pending_align = pending_align.max(bytes);
                                }
                            } else if current_section.is_text() {
                                let text_bytes = bytes.max(4);
                                if let Some(cur) = current_func.as_mut() {
                                    if cur.stmts.is_empty() {
                                        cur.align = cur.align.max(text_bytes);
                                    } else {
                                        cur.stmts.push(FuncStmt::Align(text_bytes));
                                    }
                                } else {
                                    pending_align = pending_align.max(text_bytes);
                                }
                            }
                        }
                        ".byte" => {
                            let cur = ensure_current_data(
                                &mut current_data,
                                &current_section,
                                &mut pending_align,
                                &mut section_had_items,
                            )?;
                            if cur.section.is_bss() {
                                return Err(CodegenError::unsupported(
                                    "global_asm `.byte` inside BSS/zerofill section",
                                ));
                            }
                            let ops = split_csv_respecting_quotes(arg);
                            if ops.iter().all(|o| o.trim().is_empty()) {
                                return Err(CodegenError::unsupported(
                                    "global_asm `.byte` missing operand",
                                ));
                            }
                            let mut out = Vec::with_capacity(ops.len());
                            for op in ops {
                                let v = parse_i128_imm(op).ok_or_else(|| {
                                    CodegenError::unsupported(&format!(
                                        "global_asm `.byte` operand `{op}`"
                                    ))
                                })?;
                                out.push((v as i64 & 0xff) as u8);
                            }
                            cur.items.push(DataItem::Bytes(out));
                        }
                        ".2byte" | ".short" | ".hword" | ".value" => {
                            let cur = ensure_current_data(
                                &mut current_data,
                                &current_section,
                                &mut pending_align,
                                &mut section_had_items,
                            )?;
                            if cur.section.is_bss() {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `{dir}` inside BSS/zerofill section"
                                )));
                            }
                            let ops = split_csv_respecting_quotes(arg);
                            if ops.iter().all(|o| o.trim().is_empty()) {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `{dir}` missing operand"
                                )));
                            }
                            let mut out = Vec::with_capacity(ops.len() * 2);
                            for op in ops {
                                let v = parse_i128_imm(op).ok_or_else(|| {
                                    CodegenError::unsupported(&format!(
                                        "global_asm `{dir}` operand `{op}`"
                                    ))
                                })?;
                                out.extend_from_slice(&(v as u16).to_le_bytes());
                            }
                            cur.items.push(DataItem::Bytes(out));
                        }
                        ".4byte" | ".long" | ".word" | ".int" => {
                            let cur = ensure_current_data(
                                &mut current_data,
                                &current_section,
                                &mut pending_align,
                                &mut section_had_items,
                            )?;
                            if cur.section.is_bss() {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `{dir}` inside BSS/zerofill section"
                                )));
                            }
                            let ops = split_csv_respecting_quotes(arg);
                            if ops.iter().all(|o| o.trim().is_empty()) {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `{dir}` missing operand"
                                )));
                            }
                            for op in ops {
                                match parse_data_expr(op)? {
                                    DataExpr::Int(v) => {
                                        cur.items.push(DataItem::Bytes(
                                            (v as u32).to_le_bytes().to_vec(),
                                        ));
                                    }
                                    DataExpr::Symbol { name, addend } => {
                                        cur.items.push(DataItem::Reloc32 { sym: name, addend });
                                    }
                                }
                            }
                        }
                        ".8byte" | ".quad" | ".xword" => {
                            let cur = ensure_current_data(
                                &mut current_data,
                                &current_section,
                                &mut pending_align,
                                &mut section_had_items,
                            )?;
                            if cur.section.is_bss() {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `{dir}` inside BSS/zerofill section"
                                )));
                            }
                            let ops = split_csv_respecting_quotes(arg);
                            if ops.iter().all(|o| o.trim().is_empty()) {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `{dir}` missing operand"
                                )));
                            }
                            for op in ops {
                                match parse_data_expr(op)? {
                                    DataExpr::Int(v) => {
                                        cur.items.push(DataItem::Bytes(
                                            (v as u64).to_le_bytes().to_vec(),
                                        ));
                                    }
                                    DataExpr::Symbol { name, addend } => {
                                        cur.items.push(DataItem::Reloc64 { sym: name, addend });
                                    }
                                }
                            }
                        }
                        ".zero" | ".space" | ".skip" => {
                            let cur = ensure_current_data(
                                &mut current_data,
                                &current_section,
                                &mut pending_align,
                                &mut section_had_items,
                            )?;
                            let parts = split_csv_respecting_quotes(arg);
                            let count_raw = parse_i128_imm(parts.first().copied().unwrap_or(""))
                                .ok_or_else(|| {
                                    CodegenError::unsupported(&format!(
                                        "global_asm `{dir}` size `{arg}`"
                                    ))
                                })?;
                            let count = u64::try_from(count_raw).map_err(|_| {
                                CodegenError::unsupported(&format!(
                                    "global_asm `{dir}` negative size `{arg}`"
                                ))
                            })?;
                            let fill = match parts.get(1).map(|s| s.trim()).filter(|s| !s.is_empty())
                            {
                                Some(f_str) => {
                                    let v = parse_i128_imm(f_str).ok_or_else(|| {
                                        CodegenError::unsupported(&format!(
                                            "global_asm `{dir}` fill `{f_str}`"
                                        ))
                                    })?;
                                    (v as i64 & 0xff) as u8
                                }
                                None => 0u8,
                            };
                            if cur.section.is_bss() && fill != 0 {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `{dir}` non-zero fill inside BSS/zerofill section"
                                )));
                            }
                            if !cur.section.is_bss() && count > MAX_INIT_ZERO_FILL {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `{dir} {count}` exceeds {MAX_INIT_ZERO_FILL}-byte cap"
                                )));
                            }
                            cur.items.push(DataItem::Zero { count, fill });
                        }
                        ".ascii" | ".asciz" | ".string" => {
                            let cur = ensure_current_data(
                                &mut current_data,
                                &current_section,
                                &mut pending_align,
                                &mut section_had_items,
                            )?;
                            if cur.section.is_bss() {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `{dir}` inside BSS/zerofill section"
                                )));
                            }
                            let nul = dir != ".ascii";
                            let ops = split_csv_respecting_quotes(arg);
                            if ops.iter().all(|o| o.trim().is_empty()) {
                                return Err(CodegenError::unsupported(&format!(
                                    "global_asm `{dir}` missing string operand"
                                )));
                            }
                            let mut out = Vec::new();
                            for op in ops {
                                out.extend_from_slice(&parse_asm_string_literal(op)?);
                                if nul {
                                    out.push(0);
                                }
                            }
                            cur.items.push(DataItem::Bytes(out));
                        }
                        ".type"
                        | ".size"
                        | ".subsections_via_symbols"
                        | ".ident"
                        | ".file"
                        | ".loc"
                        | ".arch"
                        | ".cpu"
                        | ".fpu"
                        | ".cfi_startproc"
                        | ".cfi_endproc"
                        | ".cfi_def_cfa"
                        | ".cfi_def_cfa_offset"
                        | ".cfi_def_cfa_register"
                        | ".cfi_offset"
                        | ".cfi_restore"
                        | ".cfi_rel_offset"
                        | ".cfi_adjust_cfa_offset"
                        | ".cfi_remember_state"
                        | ".cfi_restore_state"
                        | ".cfi_undefined"
                        | ".cfi_same_value"
                        | ".seh_proc"
                        | ".seh_endproc"
                        | ".seh_endprologue"
                        | ".seh_save_reg"
                        | ".seh_save_reg_x"
                        | ".seh_save_regp"
                        | ".seh_save_regp_x"
                        | ".seh_save_freg"
                        | ".seh_save_fregp"
                        | ".seh_save_fplr"
                        | ".seh_save_fplr_x"
                        | ".seh_set_fp"
                        | ".seh_stackalloc"
                        | ".seh_add_fp"
                        | ".seh_nop" => {}
                        _ => {
                            return Err(CodegenError::unsupported(&format!(
                                "global_asm directive `{dir}`"
                            )));
                        }
                    }
                    continue;
                }

                if !current_section.is_text() {
                    return Err(CodegenError::unsupported(&format!(
                        "global_asm instruction outside .text section: `{stmt}`"
                    )));
                }
                let Some(cur) = current_func.as_mut() else {
                    return Err(CodegenError::unsupported(&format!(
                        "global_asm instruction before any function symbol: `{stmt}`"
                    )));
                };
                cur.stmts.push(parse_inst_stmt(stmt)?);
            }
        }
    }
    leave_section(
        &current_section,
        section_had_items,
        &mut current_func,
        &mut current_data,
        &mut raw_funcs,
        &mut raw_data,
    );

    if raw_funcs.is_empty() && raw_data.is_empty() && weak_order.is_empty() {
        return Ok(GlobalAsmOutput::default());
    }

    // Build lookup map of existing IR linker symbol names -> SymRef so global_asm
    // definitions reuse any matching `extern_funcs` SymRef and symbol references resolve cleanly.
    let mut existing_extern_fn_syms: FxHashMap<String, SymRef> = FxHashMap::default();
    let mut all_syms: FxHashMap<String, SymRef> = FxHashMap::default();
    for (idx, entry) in module.func_index.iter().enumerate() {
        let sym = func_syms[idx];
        match *entry {
            FuncEntry::Extern(ei) => {
                let lname = linker_name_for_ir(&module.extern_funcs[ei as usize].name, obj_fmt);
                existing_extern_fn_syms.entry(lname.clone()).or_insert(sym);
                all_syms.entry(lname).or_insert(sym);
            }
            FuncEntry::Defined(fi) => {
                let lname = linker_name_for_ir(&module.functions[fi as usize].name, obj_fmt);
                all_syms.entry(lname).or_insert(sym);
            }
        }
    }
    for (idx, d) in module.data_objects.iter().enumerate() {
        let lname = linker_name_for_ir(&d.name, obj_fmt);
        all_syms.entry(lname).or_insert(data_syms[idx]);
    }

    // Assign SymRefs to every top-level global_asm function and data item before assembling
    // bodies so inter-symbol references inside the same global_asm block resolve cleanly.
    let mut seen_defined: FxHashSet<String> = FxHashSet::default();
    let mut assigned_fn_syms: Vec<SymRef> = Vec::with_capacity(raw_funcs.len());
    for rf in &raw_funcs {
        if !seen_defined.insert(rf.name.clone()) {
            return Err(CodegenError::unsupported(&format!(
                "global_asm duplicate symbol `{}`",
                rf.name
            )));
        }
        let sym = if let Some(&ext_sym) = existing_extern_fn_syms.get(&rf.name) {
            ext_sym
        } else {
            let id = SymRef(*next_sym);
            *next_sym += 1;
            id
        };
        all_syms.insert(rf.name.clone(), sym);
        assigned_fn_syms.push(sym);
    }

    let mut synth_data_idx = 0u32;
    let mut assigned_data_syms: Vec<(SymRef, String)> = Vec::with_capacity(raw_data.len());
    for rd in &raw_data {
        let name = if let Some(ref explicit) = rd.name {
            if !seen_defined.insert(explicit.clone()) {
                return Err(CodegenError::unsupported(&format!(
                    "global_asm duplicate symbol `{explicit}`"
                )));
            }
            explicit.clone()
        } else {
            let prefix = if obj_fmt == ObjectFormat::MachO {
                if rd.allow_empty && rd.items.is_empty() {
                    "l__wz_gasm_anchor_"
                } else {
                    "l__wz_gasm_data_"
                }
            } else if rd.allow_empty && rd.items.is_empty() {
                ".L__wz_gasm_anchor_"
            } else {
                ".L__wz_gasm_data_"
            };
            loop {
                let candidate = format!("{prefix}{synth_data_idx}");
                synth_data_idx += 1;
                if !all_syms.contains_key(&candidate) && seen_defined.insert(candidate.clone()) {
                    break candidate;
                }
            }
        };
        let sym = SymRef(*next_sym);
        *next_sym += 1;
        all_syms.insert(name.clone(), sym);
        assigned_data_syms.push((sym, name));
    }

    let mut extra_externs: Vec<GlobalAsmExtern> = Vec::new();
    let resolve_symbol = |sym_name: &str,
                          all_syms: &mut FxHashMap<String, SymRef>,
                          next_sym: &mut u32,
                          extra_externs: &mut Vec<GlobalAsmExtern>|
     -> SymRef {
        if let Some(&sym) = all_syms.get(sym_name) {
            return sym;
        }
        let sym = SymRef(*next_sym);
        *next_sym += 1;
        all_syms.insert(sym_name.to_owned(), sym);
        extra_externs.push(GlobalAsmExtern {
            sym,
            name: sym_name.to_owned(),
            weak_import: weaks.contains(sym_name),
        });
        sym
    };

    let mut out_funcs = Vec::with_capacity(raw_funcs.len());
    for (rf, sym) in raw_funcs.into_iter().zip(assigned_fn_syms) {
        if !rf.stmts.iter().any(|s| {
            matches!(
                s,
                FuncStmt::Step(_)
                    | FuncStmt::Branch { .. }
                    | FuncStmt::Bl { .. }
                    | FuncStmt::Cbz { .. }
                    | FuncStmt::Adr { .. }
            )
        }) {
            return Err(CodegenError::unsupported(&format!(
                "global_asm empty function symbol `{}`",
                rf.name
            )));
        }

        let mut a = Assembler::new();
        // Pre-allocate Assembler labels for all numeric and local labels in this function.
        let mut numeric_defs: Vec<(u32, usize, Label)> = Vec::new();
        let mut local_defs: FxHashMap<String, Label> = FxHashMap::default();
        for (idx, st) in rf.stmts.iter().enumerate() {
            match st {
                FuncStmt::NumericLabel(num) => {
                    numeric_defs.push((*num, idx, a.new_label()));
                }
                FuncStmt::LocalLabel(name) => {
                    if local_defs.contains_key(name) {
                        return Err(CodegenError::unsupported(&format!(
                            "global_asm duplicate local label `{name}` in `{}`",
                            rf.name
                        )));
                    }
                    local_defs.insert(name.clone(), a.new_label());
                }
                _ => {}
            }
        }

        let find_numeric = |num: u32, forward: bool, pos: usize| -> Result<Label, CodegenError> {
            let found = if forward {
                numeric_defs
                    .iter()
                    .find(|&&(n, p, _)| n == num && p > pos)
                    .map(|&(_, _, l)| l)
            } else {
                numeric_defs
                    .iter()
                    .rev()
                    .find(|&&(n, p, _)| n == num && p < pos)
                    .map(|&(_, _, l)| l)
            };
            found.ok_or_else(|| {
                let dir = if forward { 'f' } else { 'b' };
                CodegenError::unsupported(&format!(
                    "global_asm undefined numeric label `{num}{dir}` in `{}`",
                    rf.name
                ))
            })
        };

        let mut num_cursor = 0usize;
        for (idx, st) in rf.stmts.iter().enumerate() {
            match st {
                FuncStmt::NumericLabel(_) => {
                    let (_, _, lbl) = numeric_defs[num_cursor];
                    num_cursor += 1;
                    a.bind(lbl);
                }
                FuncStmt::LocalLabel(name) => {
                    a.bind(local_defs[name]);
                }
                FuncStmt::Align(align) => {
                    a.align(*align);
                }
                FuncStmt::Branch { cond, target } => match target {
                    BranchTarget::Numeric { num, forward } => {
                        let lbl = find_numeric(*num, *forward, idx)?;
                        match cond {
                            Some(c) => a.b_cond(*c, lbl),
                            None => a.b(lbl),
                        }
                    }
                    BranchTarget::Symbol(name) => {
                        if let Some(&lbl) = local_defs.get(name) {
                            match cond {
                                Some(c) => a.b_cond(*c, lbl),
                                None => a.b(lbl),
                            }
                        } else if cond.is_none() {
                            let target_sym =
                                resolve_symbol(name, &mut all_syms, next_sym, &mut extra_externs);
                            a.emit_reloc(
                                A64Inst::B { offset: 0 },
                                RelocKind::Branch26,
                                target_sym,
                                0,
                            );
                        } else {
                            return Err(CodegenError::unsupported(&format!(
                                "global_asm conditional branch to external symbol `{name}`"
                            )));
                        }
                    }
                },
                FuncStmt::Bl { target } => match target {
                    BranchTarget::Numeric { num, forward } => {
                        let lbl = find_numeric(*num, *forward, idx)?;
                        a.bl(lbl);
                    }
                    BranchTarget::Symbol(name) => {
                        if let Some(&lbl) = local_defs.get(name) {
                            a.bl(lbl);
                        } else {
                            let target_sym =
                                resolve_symbol(name, &mut all_syms, next_sym, &mut extra_externs);
                            a.emit_reloc(
                                A64Inst::Bl { offset: 0 },
                                RelocKind::Call26,
                                target_sym,
                                0,
                            );
                        }
                    }
                },
                FuncStmt::Cbz {
                    size,
                    nonzero,
                    rt,
                    target,
                } => {
                    let lbl = match target {
                        BranchTarget::Numeric { num, forward } => {
                            find_numeric(*num, *forward, idx)?
                        }
                        BranchTarget::Symbol(name) => *local_defs.get(name).ok_or_else(|| {
                            CodegenError::unsupported(&format!(
                                "global_asm cbz/cbnz to non-local symbol `{name}`"
                            ))
                        })?,
                    };
                    if *nonzero {
                        a.cbnz(*size, *rt, lbl);
                    } else {
                        a.cbz(*size, *rt, lbl);
                    }
                }
                FuncStmt::Adr { rd, target } => {
                    let lbl = match target {
                        BranchTarget::Numeric { num, forward } => {
                            find_numeric(*num, *forward, idx)?
                        }
                        BranchTarget::Symbol(name) => *local_defs.get(name).ok_or_else(|| {
                            CodegenError::unsupported(&format!(
                                "global_asm `adr` to non-local symbol `{name}`"
                            ))
                        })?,
                    };
                    a.adr(*rd, lbl);
                }
                FuncStmt::Step(step) => {
                    emit_fixed_step(&mut a, step)?;
                }
            }
        }

        let assembled = a.finish().map_err(|e| {
            CodegenError::new(format!("wz-arm64: global_asm `{}` failed: {e}", rf.name))
        })?;
        let linkage = if weaks.contains(&rf.name) {
            ObjLinkage::Weak
        } else if globals.contains(&rf.name) {
            ObjLinkage::Global
        } else {
            ObjLinkage::Local
        };
        let visibility = if linkage == ObjLinkage::Local {
            ObjVisibility::Default
        } else if hiddens.contains(&rf.name) {
            ObjVisibility::Hidden
        } else {
            ObjVisibility::Default
        };
        let relocs = assembled.obj_relocs_for(obj_fmt);
        let align = rf.align.max(assembled.align);
        out_funcs.push(GlobalAsmFunction {
            sym,
            name: rf.name,
            linkage,
            visibility,
            section_override: rf.section_override,
            bytes: assembled.code,
            align,
            relocs,
        });
    }

    let mut out_data = Vec::with_capacity(raw_data.len());
    for (rd, (sym, name)) in raw_data.into_iter().zip(assigned_data_syms) {
        if rd.items.is_empty() && !rd.allow_empty {
            return Err(CodegenError::unsupported(&format!(
                "global_asm empty data symbol `{name}`"
            )));
        }

        let is_bss = rd.section.is_bss();
        let mut bytes: Vec<u8> = Vec::new();
        let mut zero_fill_len: u64 = 0;
        let mut relocs: Vec<Relocation> = Vec::new();
        let mut align = rd.align.max(1);

        for item in rd.items {
            match item {
                DataItem::Bytes(b) => {
                    bytes.extend_from_slice(&b);
                }
                DataItem::Zero { count, fill } => {
                    if is_bss {
                        zero_fill_len = zero_fill_len.checked_add(count).ok_or_else(|| {
                            CodegenError::unsupported("global_asm BSS size overflow")
                        })?;
                    } else {
                        let new_len = bytes.len().checked_add(count as usize).ok_or_else(|| {
                            CodegenError::unsupported("global_asm data section size overflow")
                        })?;
                        if new_len as u64 > MAX_INIT_ZERO_FILL {
                            return Err(CodegenError::unsupported(
                                "global_asm initialized data exceeds size cap",
                            ));
                        }
                        bytes.resize(new_len, fill);
                    }
                }
                DataItem::Align {
                    align: a,
                    fill,
                    max_skip,
                } => {
                    let cur_len = if is_bss {
                        zero_fill_len
                    } else {
                        bytes.len() as u64
                    };
                    let mask = u64::from(a - 1);
                    let rem = cur_len & mask;
                    let pad = if rem == 0 { 0 } else { u64::from(a) - rem };
                    if max_skip.is_none_or(|m| pad <= u64::from(m)) {
                        align = align.max(a);
                        if is_bss {
                            zero_fill_len = zero_fill_len.checked_add(pad).ok_or_else(|| {
                                CodegenError::unsupported("global_asm BSS align overflow")
                            })?;
                        } else if pad > 0 {
                            bytes.resize(bytes.len() + pad as usize, fill);
                        }
                    }
                }
                DataItem::Reloc32 {
                    sym: target_name,
                    addend,
                } => {
                    let offset = u32::try_from(bytes.len()).map_err(|_| {
                        CodegenError::unsupported("global_asm data relocation offset overflow")
                    })?;
                    let target_sym =
                        resolve_symbol(&target_name, &mut all_syms, next_sym, &mut extra_externs);
                    bytes.extend_from_slice(&0u32.to_le_bytes());
                    relocs.push(Relocation {
                        offset,
                        symbol: ObjSymbolId(target_sym.0),
                        kind: ObjRelocKind::Abs32,
                        addend,
                    });
                }
                DataItem::Reloc64 {
                    sym: target_name,
                    addend,
                } => {
                    let offset = u32::try_from(bytes.len()).map_err(|_| {
                        CodegenError::unsupported("global_asm data relocation offset overflow")
                    })?;
                    let target_sym =
                        resolve_symbol(&target_name, &mut all_syms, next_sym, &mut extra_externs);
                    bytes.extend_from_slice(&0u64.to_le_bytes());
                    relocs.push(Relocation {
                        offset,
                        symbol: ObjSymbolId(target_sym.0),
                        kind: ObjRelocKind::Abs64,
                        addend,
                    });
                }
            }
        }

        let linkage = if rd.name.is_none() {
            ObjLinkage::Local
        } else if weaks.contains(&name) {
            ObjLinkage::Weak
        } else if globals.contains(&name) {
            ObjLinkage::Global
        } else {
            ObjLinkage::Local
        };
        let visibility = if linkage == ObjLinkage::Local {
            ObjVisibility::Default
        } else if hiddens.contains(&name) {
            ObjVisibility::Hidden
        } else {
            ObjVisibility::Default
        };
        let retained = rd.retained || retained_syms.contains(&name);

        out_data.push(GlobalAsmData {
            sym,
            name,
            linkage,
            visibility,
            section: rd.section,
            section_override: rd.section_override,
            bytes,
            zero_fill_len,
            align,
            relocs,
            retained,
        });
    }

    // Any `.weak` / `.weak_reference` symbol that was not defined inside `global_asm!`
    // marks an undefined external reference weak (e.g. `link-section` ELF `__start_`/`__stop_`).
    let mut weak_extern_syms: Vec<SymRef> = Vec::new();
    let mut seen_weak_extern_syms: FxHashSet<u32> = FxHashSet::default();
    for sym_name in weak_order {
        if seen_defined.contains(&sym_name) {
            continue;
        }
        if let Some(&existing_sym) = all_syms.get(&sym_name) {
            if let Some(ext) = extra_externs.iter_mut().find(|e| e.sym == existing_sym) {
                ext.weak_import = true;
            } else if seen_weak_extern_syms.insert(existing_sym.0) {
                weak_extern_syms.push(existing_sym);
            }
        } else {
            let sym = SymRef(*next_sym);
            *next_sym += 1;
            all_syms.insert(sym_name.clone(), sym);
            extra_externs.push(GlobalAsmExtern {
                sym,
                name: sym_name,
                weak_import: true,
            });
        }
    }

    Ok(GlobalAsmOutput {
        functions: out_funcs,
        data: out_data,
        externs: extra_externs,
        weak_extern_syms,
    })
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, Module, Signature, TypeId};
    use wz_obj::{Linkage as ObjLinkage, Visibility as ObjVisibility};
    use wz_target::TargetSpec;

    use crate::{ModuleCtx, compile_module};

    const GENERATOR_MACHO_ASM: &str = r#"
.text
.globl _prefetch
.align 2
_prefetch:
    prfm pldl1keep, [x0]
    ret

.text
.globl _bootstrap_green_task
.align 2
_bootstrap_green_task:
    mov x0, x19  // arg0
    mov x1, x20  // arg1
    mov x30, #0  // clear LR
    ret x21

.text
.globl _swap_registers
.align 2
_swap_registers:
    stp x19, x29, [x0, #0]
    mov x2, sp
    stp x30, x2, [x0, #16]
    stp x20, x21, [x0, #32]
    stp x22, x23, [x0, #48]
    stp x24, x25, [x0, #64]
    stp x26, x27, [x0, #80]
    str x28, [x0, #96]
    stp d8,  d9,  [x0, #112]
    stp d10, d11, [x0, #128]
    stp d12, d13, [x0, #144]
    stp d14, d15, [x0, #160]
    ldp x19, x29, [x1, #0]
    ldp x20, x21, [x1, #32]
    ldp x22, x23, [x1, #48]
    ldp x24, x25, [x1, #64]
    ldp x26, x27, [x1, #80]
    ldr x28, [x1, #96]
    ldr x2, [x1, #24]
    ldr x30, [x1, #16]
    mov sp, x2
    ldp d8,  d9,  [x1, #112]
    ldp d10, d11, [x1, #128]
    ldp d12, d13, [x1, #144]
    ldp d14, d15, [x1, #160]
    br x30
"#;

    const GENERATOR_ELF_ASM: &str = r#"
.text
.globl prefetch
.type prefetch,@function
.align 2
prefetch:
    prfm pldl1keep, [x0]
    ret
.size prefetch,.-prefetch

/* Mark that we don't need executable stack. */
.section .note.GNU-stack,"",%progbits
"#;

    #[test]
    fn assembles_generator_macho_global_asm_and_reuses_extern_sym() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::AppleAapcs64,
        );
        let swap_ext = m.declare_extern_func("swap_registers", sig);
        m.global_asm.push(GENERATOR_MACHO_ASM.to_owned());

        let func_syms = [crate::enc::SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module(&m, &ctx).expect("global_asm must assemble cleanly");
        assert_eq!(compiled.global_asm_functions.len(), 3);

        let prefetch = &compiled.global_asm_functions[0];
        assert_eq!(prefetch.name, "_prefetch");
        assert_eq!(prefetch.linkage, ObjLinkage::Global);
        assert_eq!(prefetch.visibility, ObjVisibility::Default);
        let pf_words: Vec<u32> = prefetch
            .bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(pf_words, vec![0xf980_0000, 0xd65f_03c0]);

        let bootstrap = &compiled.global_asm_functions[1];
        assert_eq!(bootstrap.name, "_bootstrap_green_task");
        let bs_words: Vec<u32> = bootstrap
            .bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(bs_words.len(), 4);
        assert_eq!(bs_words[3], 0xd65f_02a0); // ret x21

        let swap = &compiled.global_asm_functions[2];
        assert_eq!(swap.name, "_swap_registers");
        assert_eq!(
            swap.sym,
            func_syms[swap_ext.index()],
            "matching extern_func declaration must reuse its exact SymRef"
        );
        let sw_words: Vec<u32> = swap
            .bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(sw_words.len(), 26);
        assert!(sw_words.contains(&0x6d07_2408)); // stp d8, d9, [x0, #112]
        assert!(sw_words.contains(&0x6d4a_3c2e)); // ldp d14, d15, [x1, #160]
        assert_eq!(*sw_words.last().unwrap(), 0xd61f_03c0); // br x30
    }

    #[test]
    fn assembles_generator_elf_global_asm_with_gnu_stack_note() {
        let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
        let mut m = Module::new(target);
        m.global_asm.push(GENERATOR_ELF_ASM.to_owned());
        let ctx = ModuleCtx {
            func_syms: &[],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 0,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module(&m, &ctx).expect("ELF global_asm must assemble cleanly");
        assert_eq!(compiled.global_asm_functions.len(), 1);
        assert_eq!(compiled.global_asm_functions[0].name, "prefetch");
    }

    #[test]
    fn assembles_ctor_macho_pushsection_and_roundtrips_through_wz_obj() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _, SectionFlags};
        use wz_ir::DataSection;
        use wz_obj::{
            DataObject as ObjDataObject, ObjSymbolId, ObjectModule, ObjectOptions,
            RelocKind as ObjRelocKind, SectionKind as ObjSectionKind, SymbolDecl, SymbolKind,
            write_object,
        };

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target.clone());
        let anchor_id = m.add_data_object("ctor_ap_1_0_15", 8, DataSection::Data, Vec::new());
        // Two `#[ctor]` registrations in the same CGU (mirrors `opendal@0.60.0`).
        let ctor_block = concat!(
            ".pushsection __DATA,__ctor_force,regular,no_dead_strip\n",
            ".p2align 3\n",
            ".quad _ctor_ap_1_0_15\n",
            ".popsection\n",
        );
        m.global_asm.push(ctor_block.to_owned());
        m.global_asm.push(ctor_block.to_owned());

        let data_syms = [crate::enc::SymRef(1)];
        let mut next_sym = 2u32;
        let out = super::assemble_global_asm_full(&m, &[], &data_syms, &mut next_sym)
            .expect("ctor Mach-O .pushsection global_asm must assemble cleanly");

        assert!(out.functions.is_empty());
        assert!(out.externs.is_empty());
        assert!(out.weak_extern_syms.is_empty());
        assert_eq!(out.data.len(), 2);

        for (i, d) in out.data.iter().enumerate() {
            assert_eq!(d.name, format!("l__wz_gasm_data_{i}"));
            assert_eq!(d.linkage, ObjLinkage::Local);
            assert_eq!(d.section, ObjSectionKind::Data);
            assert_eq!(
                d.section_override.as_deref(),
                Some("__DATA,__ctor_force,regular,no_dead_strip")
            );
            assert_eq!(d.align, 8);
            assert_eq!(d.bytes, vec![0u8; 8]);
            assert!(d.retained);
            assert_eq!(d.relocs.len(), 1);
            assert_eq!(d.relocs[0].offset, 0);
            assert_eq!(d.relocs[0].symbol, ObjSymbolId(data_syms[anchor_id.index()].0));
            assert_eq!(d.relocs[0].kind, ObjRelocKind::Abs64);
            assert_eq!(d.relocs[0].addend, 0);
        }

        // Round-trip through `wz-obj` to confirm Mach-O section flags and relocations.
        let mut obj = ObjectModule::new(target.clone());
        obj.extern_symbols.push(SymbolDecl {
            id: ObjSymbolId(data_syms[0].0),
            name: "ctor_ap_1_0_15".to_owned(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Data,
            weak_import: false,
            verbatim_name: false,
        });
        for gd in out.data {
            if gd.retained {
                obj.retained_symbols.push(ObjSymbolId(gd.sym.0));
            }
            obj.data.push(ObjDataObject {
                symbol: SymbolDecl {
                    id: ObjSymbolId(gd.sym.0),
                    name: gd.name,
                    linkage: gd.linkage,
                    visibility: gd.visibility,
                    kind: SymbolKind::Data,
                    weak_import: false,
                    verbatim_name: true,
                },
                section: gd.section,
                bytes: gd.bytes,
                zero_fill_len: gd.zero_fill_len,
                align: gd.align,
                relocs: gd.relocs,
                address_significant: true,
                comdat: None,
                section_override: gd.section_override,
            });
        }
        let bytes = write_object(&target, &obj, &ObjectOptions::default())
            .expect("Mach-O wz-obj emission must succeed");
        let parsed = object::File::parse(&*bytes).expect("Mach-O must parse");
        let sec = parsed
            .sections()
            .find(|s| s.name() == Ok("__ctor_force") && s.segment_name() == Ok(Some("__DATA")))
            .expect("__DATA,__ctor_force section must exist");
        assert_eq!(sec.size(), 16);
        assert_eq!(sec.align(), 8);
        if let SectionFlags::MachO { flags } = sec.flags() {
            assert_ne!(flags & object::macho::S_ATTR_NO_DEAD_STRIP, 0);
        } else {
            panic!("expected Mach-O section flags");
        }
        let relocs: Vec<_> = sec.relocations().collect();
        assert_eq!(relocs.len(), 2);
        let mut reloc_offsets: Vec<u64> = relocs.iter().map(|(off, _)| *off).collect();
        reloc_offsets.sort_unstable();
        assert_eq!(reloc_offsets, vec![0, 8]);
        for (_, r) in relocs {
            let object::RelocationTarget::Symbol(sym_idx) = r.target() else {
                panic!("expected symbol relocation target");
            };
            let sym = parsed.symbol_by_index(sym_idx).unwrap();
            assert_eq!(sym.name(), Ok("_ctor_ap_1_0_15"));
        }
    }

    #[test]
    fn assembles_link_section_elf_weak_anchor_and_roundtrips_through_wz_obj() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _, SectionFlags};
        use wz_ir::DataSection;
        use wz_obj::{
            DataObject as ObjDataObject, ObjSymbolId, ObjectModule, ObjectOptions,
            SectionKind as ObjSectionKind, SymbolDecl, SymbolKind, write_object,
        };

        let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
        let mut m = Module::new(target.clone());
        let start_id = m.add_data_object(
            "__start__data_link_section_ctor",
            1,
            DataSection::Rodata,
            Vec::new(),
        );
        m.global_asm.push(concat!(
            ".weak __start__data_link_section_ctor\n",
            ".weak __stop__data_link_section_ctor\n",
            ".pushsection _data_link_section_ctor,\"aR\",%progbits,unique,4026531840\n",
            ".popsection\n",
        ).to_owned());

        let data_syms = [crate::enc::SymRef(1)];
        let mut next_sym = 2u32;
        let out = super::assemble_global_asm_full(&m, &[], &data_syms, &mut next_sym)
            .expect("link-section ELF .pushsection must assemble cleanly");

        assert!(out.functions.is_empty());
        assert_eq!(out.weak_extern_syms, vec![data_syms[start_id.index()]]);
        assert_eq!(out.externs.len(), 1);
        assert_eq!(out.externs[0].name, "__stop__data_link_section_ctor");
        assert!(out.externs[0].weak_import);
        assert_eq!(out.data.len(), 1);
        let anchor = &out.data[0];
        assert_eq!(anchor.section, ObjSectionKind::Rodata);
        assert_eq!(
            anchor.section_override.as_deref(),
            Some("_data_link_section_ctor")
        );
        assert!(anchor.bytes.is_empty());
        assert!(anchor.retained);

        let mut obj = ObjectModule::new(target.clone());
        obj.extern_symbols.push(SymbolDecl {
            id: ObjSymbolId(data_syms[0].0),
            name: "__start__data_link_section_ctor".to_owned(),
            linkage: ObjLinkage::External,
            visibility: ObjVisibility::Default,
            kind: SymbolKind::Data,
            weak_import: true,
            verbatim_name: true,
        });
        for ext in out.externs {
            obj.extern_symbols.push(SymbolDecl {
                id: ObjSymbolId(ext.sym.0),
                name: ext.name,
                linkage: ObjLinkage::External,
                visibility: ObjVisibility::Default,
                kind: SymbolKind::Data,
                weak_import: ext.weak_import,
                verbatim_name: true,
            });
        }
        for gd in out.data {
            if gd.retained {
                obj.retained_symbols.push(ObjSymbolId(gd.sym.0));
            }
            obj.data.push(ObjDataObject {
                symbol: SymbolDecl {
                    id: ObjSymbolId(gd.sym.0),
                    name: gd.name,
                    linkage: gd.linkage,
                    visibility: gd.visibility,
                    kind: SymbolKind::Data,
                    weak_import: false,
                    verbatim_name: true,
                },
                section: gd.section,
                bytes: gd.bytes,
                zero_fill_len: gd.zero_fill_len,
                align: gd.align,
                relocs: gd.relocs,
                address_significant: false,
                comdat: None,
                section_override: gd.section_override,
            });
        }
        let bytes = write_object(&target, &obj, &ObjectOptions::default())
            .expect("ELF wz-obj emission must succeed");
        let parsed = object::File::parse(&*bytes).expect("ELF must parse");
        let sec = parsed
            .sections()
            .find(|s| s.name() == Ok("_data_link_section_ctor"))
            .expect("anchor section must exist in ELF");
        assert_eq!(sec.size(), 0);
        if let SectionFlags::Elf { sh_flags } = sec.flags() {
            assert_ne!(sh_flags & u64::from(object::elf::SHF_ALLOC), 0);
            assert_ne!(sh_flags & u64::from(object::elf::SHF_GNU_RETAIN), 0);
            assert_eq!(sh_flags & u64::from(object::elf::SHF_WRITE), 0);
        } else {
            panic!("expected ELF section flags");
        }
        let start_sym = parsed
            .symbols()
            .find(|s| s.name() == Ok("__start__data_link_section_ctor"))
            .expect("__start_ symbol must exist");
        assert!(start_sym.is_weak());
        let stop_sym = parsed
            .symbols()
            .find(|s| s.name() == Ok("__stop__data_link_section_ctor"))
            .expect("__stop_ symbol must exist");
        assert!(stop_sym.is_weak());
    }

    #[test]
    fn assembles_nested_pushsection_popsection_previous_and_data_directives() {
        use wz_obj::{RelocKind as ObjRelocKind, SectionKind as ObjSectionKind};

        let target = TargetSpec::parse("aarch64-unknown-linux-gnu").unwrap();
        let mut m = Module::new(target);
        m.global_asm.push(
            r#"
.pushsection .text.__rust_probestack,"ax",%progbits
.globl __rust_probestack
.hidden __rust_probestack
__rust_probestack:
    ret
.pushsection .rodata
.p2align 3
.globl my_blob
my_blob:
    .byte 0x11, 0x22
    .2byte 0x4433
    .4byte ext_target + 4
    .8byte ext_target - 8
    .asciz "hi\n"
    .p2align 3, 0xff
    .zero 4, 0xaa
.popsection
.globl __rust_probestack_2
__rust_probestack_2:
    nop
    ret
.popsection

.bss
.p2align 4
zero_buf:
    .zero 32
.previous
after_prev_fn:
    ret
"#
            .to_owned(),
        );

        let mut next_sym = 0u32;
        let out = super::assemble_global_asm_full(&m, &[], &[], &mut next_sym)
            .expect("nested pushsection/popsection/previous/data must assemble cleanly");

        // `__rust_probestack` and `__rust_probestack_2` (both in `.text.__rust_probestack`)
        // plus `after_prev_fn` (restored to `.text` via `.previous`).
        assert_eq!(out.functions.len(), 3);
        assert_eq!(out.functions[0].name, "__rust_probestack");
        assert_eq!(
            out.functions[0].section_override.as_deref(),
            Some(".text.__rust_probestack")
        );
        assert_eq!(out.functions[0].linkage, ObjLinkage::Global);
        assert_eq!(out.functions[0].visibility, ObjVisibility::Hidden);
        assert_eq!(out.functions[1].name, "__rust_probestack_2");
        assert_eq!(
            out.functions[1].section_override.as_deref(),
            Some(".text.__rust_probestack")
        );
        assert_eq!(out.functions[2].name, "after_prev_fn");
        assert_eq!(out.functions[2].section_override, None);

        assert_eq!(out.data.len(), 2);
        let blob = &out.data[0];
        assert_eq!(blob.name, "my_blob");
        assert_eq!(blob.linkage, ObjLinkage::Global);
        assert_eq!(blob.section, ObjSectionKind::Rodata);
        assert_eq!(blob.align, 8);
        // 0x11, 0x22 (2) + 0x33, 0x44 (2) + reloc32 (4) + reloc64 (8) + "hi\n\0" (4)
        // + pad to 8 with 0xff (4 bytes) + 4 bytes of 0xaa = 28 bytes.
        assert_eq!(
            blob.bytes,
            vec![
                0x11, 0x22, 0x33, 0x44, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, b'h', b'i', b'\n', 0,
                0xff, 0xff, 0xff, 0xff, 0xaa, 0xaa, 0xaa, 0xaa
            ]
        );
        assert_eq!(blob.relocs.len(), 2);
        assert_eq!(blob.relocs[0].offset, 4);
        assert_eq!(blob.relocs[0].kind, ObjRelocKind::Abs32);
        assert_eq!(blob.relocs[0].addend, 4);
        assert_eq!(blob.relocs[1].offset, 8);
        assert_eq!(blob.relocs[1].kind, ObjRelocKind::Abs64);
        assert_eq!(blob.relocs[1].addend, -8);

        let bss = &out.data[1];
        assert_eq!(bss.name, "zero_buf");
        assert_eq!(bss.section, ObjSectionKind::Bss);
        assert!(bss.bytes.is_empty());
        assert_eq!(bss.zero_fill_len, 32);
        assert_eq!(bss.align, 16);
    }

    #[test]
    fn assembles_data_directive_in_data_section_and_fails_closed_on_invalid_directives() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

        let mut ok_mod = Module::new(target.clone());
        ok_mod.global_asm.push(".data\n.quad 42\n".to_owned());
        let mut next_sym = 0u32;
        let out = super::assemble_global_asm_full(&ok_mod, &[], &[], &mut next_sym)
            .expect(".data + .quad 42 must assemble cleanly");
        assert_eq!(out.data.len(), 1);
        assert_eq!(out.data[0].bytes, 42u64.to_le_bytes().to_vec());

        // `.popsection` with empty stack fails closed.
        let mut bad_pop = Module::new(target.clone());
        bad_pop.global_asm.push(".popsection\n".to_owned());
        assert!(super::assemble_global_asm_full(&bad_pop, &[], &[], &mut 0).is_err());

        // Unknown directive fails closed.
        let mut bad_dir = Module::new(target.clone());
        bad_dir.global_asm.push(".incbin \"foo.bin\"\n".to_owned());
        assert!(super::assemble_global_asm_full(&bad_dir, &[], &[], &mut 0).is_err());

        // Data directive in `.text` fails closed.
        let mut bad_text_data = Module::new(target.clone());
        bad_text_data.global_asm.push(".text\n.quad 42\n".to_owned());
        assert!(super::assemble_global_asm_full(&bad_text_data, &[], &[], &mut 0).is_err());

        // Non-zero fill in `.bss` fails closed.
        let mut bad_bss = Module::new(target);
        bad_bss.global_asm.push(".bss\n.zero 8, 1\n".to_owned());
        assert!(super::assemble_global_asm_full(&bad_bss, &[], &[], &mut 0).is_err());
    }
}
