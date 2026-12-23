//! Deferred native-code symbol scanner for `WZLT` v1 `SymbolSummary` records and embedded
//! ELF64, Mach-O 64-bit, and PE/COFF 64-bit object files.

use std::collections::BTreeSet;
use std::fmt;

use crate::lto_envelope::{LtoEnvelopeError, LtoEnvelopeRef, RecordKind, is_wzlt_v1};

/// Canonical Whizzler v2 prefix identifying deferred native-code stub/marker symbols.
pub const DEFERRED_SYMBOL_PREFIX: &str = "__wz_deferred_";

const SUMMARY_MAGIC: [u8; 4] = *b"WZSY";
const SUMMARY_VERSION_1: u16 = 1;
const SUMMARY_HEADER_SIZE: usize = 12; // magic(4) + ver(2) + reserved(2) + count(4)
const SUMMARY_ENTRY_MIN_SIZE: usize = 6; // kind(1) + vis(1) + name_len(4)

/// Linkage binding of a defined symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SymbolBinding {
    Global,
    Weak,
    Local,
}

/// Visibility of a defined symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SymbolVisibility {
    Default,
    Hidden,
    Protected,
}

/// Metadata for a defined symbol extracted from a summary or native object file.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DefinedSymbol {
    pub name: String,
    pub binding: SymbolBinding,
    pub visibility: SymbolVisibility,
}

/// Symbol inventory extracted from a `WZLT` v1 bundle or native object file without
/// deserializing full IR bodies or running codegen eagerly.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SymbolInventory {
    /// Defined global/weak symbols and their visibility.
    pub defined: Vec<DefinedSymbol>,
    /// Undefined external symbol references required at link time.
    pub undefined: Vec<String>,
    /// Symbols whose addresses are taken / significant across CGU boundaries.
    pub address_significant: Vec<String>,
    /// Symbols referenced from inline assembly blocks.
    pub inline_asm_refs: Vec<String>,
}

impl SymbolInventory {
    /// Merges another inventory into `self`, deduplicating entries while preserving order.
    pub fn extend_from(&mut self, other: SymbolInventory) {
        let mut seen_defined: BTreeSet<(String, u8, u8)> = self
            .defined
            .iter()
            .map(|d| (d.name.clone(), binding_code(d.binding), vis_code(d.visibility)))
            .collect();
        for sym in other.defined {
            if seen_defined.insert((
                sym.name.clone(),
                binding_code(sym.binding),
                vis_code(sym.visibility),
            )) {
                self.defined.push(sym);
            }
        }

        merge_unique_strings(&mut self.undefined, other.undefined);
        merge_unique_strings(&mut self.address_significant, other.address_significant);
        merge_unique_strings(&mut self.inline_asm_refs, other.inline_asm_refs);
    }

    /// Returns the first deferred native-code symbol present in this inventory (if any).
    pub fn first_deferred_symbol(&self) -> Option<String> {
        for sym in &self.defined {
            if let Some(norm) = normalize_deferred_name(&sym.name) {
                return Some(norm.to_owned());
            }
        }
        for name in self
            .undefined
            .iter()
            .chain(self.address_significant.iter())
            .chain(self.inline_asm_refs.iter())
        {
            if let Some(norm) = normalize_deferred_name(name) {
                return Some(norm.to_owned());
            }
        }
        None
    }

    /// Returns all deferred native-code symbols present in this inventory, deduplicated.
    pub fn all_deferred_symbols(&self) -> Vec<String> {
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        for name in self
            .defined
            .iter()
            .map(|s| s.name.as_str())
            .chain(self.undefined.iter().map(String::as_str))
            .chain(self.address_significant.iter().map(String::as_str))
            .chain(self.inline_asm_refs.iter().map(String::as_str))
        {
            if let Some(norm) = normalize_deferred_name(name)
                && seen.insert(norm.to_owned())
            {
                out.push(norm.to_owned());
            }
        }
        out
    }
}

fn merge_unique_strings(dst: &mut Vec<String>, src: Vec<String>) {
    let mut seen: BTreeSet<String> = dst.iter().cloned().collect();
    for s in src {
        if seen.insert(s.clone()) {
            dst.push(s);
        }
    }
}

/// Errors produced when scanning `WZLT` envelopes, `SymbolSummary` records, or native objects.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeferredSymbolError {
    Envelope(LtoEnvelopeError),
    MalformedSummary(String),
    MalformedObject { format: &'static str, detail: String },
    UnsupportedFormat,
}

impl fmt::Display for DeferredSymbolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Envelope(err) => write!(f, "WZLT envelope error: {err}"),
            Self::MalformedSummary(msg) => write!(f, "malformed WZSY symbol summary: {msg}"),
            Self::MalformedObject { format, detail } => {
                write!(f, "malformed {format} object: {detail}")
            }
            Self::UnsupportedFormat => {
                write!(
                    f,
                    "unrecognized binary format (expected WZLT v1, ELF64, Mach-O 64, or COFF 64)"
                )
            }
        }
    }
}

impl std::error::Error for DeferredSymbolError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Envelope(err) => Some(err),
            _ => None,
        }
    }
}

impl From<LtoEnvelopeError> for DeferredSymbolError {
    fn from(value: LtoEnvelopeError) -> Self {
        Self::Envelope(value)
    }
}

/// Returns `true` if `name` matches [`DEFERRED_SYMBOL_PREFIX`] (accounting for Mach-O's
/// leading `_` C symbol prefix).
pub fn is_deferred_native_code_symbol(name: &str) -> bool {
    normalize_deferred_name(name).is_some()
}

fn normalize_deferred_name(name: &str) -> Option<&str> {
    if name.starts_with(DEFERRED_SYMBOL_PREFIX) {
        return Some(name);
    }
    if let Some(stripped) = name.strip_prefix('_')
        && stripped.starts_with(DEFERRED_SYMBOL_PREFIX)
    {
        return Some(stripped);
    }
    None
}

/// Scans a `WZLT` v1 envelope or native object file (ELF64 / Mach-O 64 / COFF 64) and returns
/// the first deferred native-code symbol matching [`DEFERRED_SYMBOL_PREFIX`], if present.
pub fn find_deferred_native_code_symbol(
    bytes: &[u8],
) -> Result<Option<String>, DeferredSymbolError> {
    let inventory = scan_symbols(bytes)?;
    Ok(inventory.first_deferred_symbol())
}

/// Scans a `WZLT` v1 envelope or native object file and returns all deferred native-code symbols.
pub fn find_all_deferred_native_code_symbols(
    bytes: &[u8],
) -> Result<Vec<String>, DeferredSymbolError> {
    let inventory = scan_symbols(bytes)?;
    Ok(inventory.all_deferred_symbols())
}

/// Inspects a `WZLT` v1 envelope or native object file (ELF64 / Mach-O 64 / COFF 64) and
/// extracts its complete [`SymbolInventory`].
pub fn scan_symbols(bytes: &[u8]) -> Result<SymbolInventory, DeferredSymbolError> {
    if is_wzlt_v1(bytes) {
        let env = LtoEnvelopeRef::decode(bytes)?;
        let mut total = SymbolInventory::default();
        for rec in env.records_of_kind(RecordKind::SymbolSummary) {
            total.extend_from(decode_symbol_summary(rec.payload)?);
        }
        for rec in env.records_of_kind(RecordKind::NativeObjectFallback) {
            total.extend_from(scan_native_object(rec.payload)?);
        }
        return Ok(total);
    }

    scan_native_object(bytes)
}

fn scan_native_object(bytes: &[u8]) -> Result<SymbolInventory, DeferredSymbolError> {
    if bytes.len() >= 4 && &bytes[0..4] == b"\x7fELF" {
        return scan_elf64(bytes);
    }
    if bytes.len() >= 4 {
        let magic_le = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if magic_le == 0xFEED_FACF || magic_le == 0xCFFA_EDFE {
            return scan_macho64(bytes);
        }
    }
    if bytes.len() >= 20 {
        let machine = u16::from_le_bytes([bytes[0], bytes[1]]);
        if machine == 0x8664 || machine == 0xAA64 {
            return scan_coff64(bytes);
        }
    }
    Err(DeferredSymbolError::UnsupportedFormat)
}

const KIND_DEFINED_GLOBAL: u8 = 1;
const KIND_DEFINED_WEAK: u8 = 2;
const KIND_UNDEFINED_EXTERN: u8 = 3;
const KIND_ADDR_SIGNIFICANT: u8 = 4;
const KIND_INLINE_ASM_REF: u8 = 5;
const KIND_DEFINED_LOCAL: u8 = 6;

const fn binding_code(b: SymbolBinding) -> u8 {
    match b {
        SymbolBinding::Global => 0,
        SymbolBinding::Weak => 1,
        SymbolBinding::Local => 2,
    }
}

const fn vis_code(v: SymbolVisibility) -> u8 {
    match v {
        SymbolVisibility::Default => 0,
        SymbolVisibility::Hidden => 1,
        SymbolVisibility::Protected => 2,
    }
}

const fn decode_vis(code: u8) -> Option<SymbolVisibility> {
    match code {
        0 => Some(SymbolVisibility::Default),
        1 => Some(SymbolVisibility::Hidden),
        2 => Some(SymbolVisibility::Protected),
        _ => None,
    }
}

/// Encodes a [`SymbolInventory`] into the canonical `WZSY` v1 binary payload for
/// `RecordKind::SymbolSummary`.
pub fn encode_symbol_summary(inv: &SymbolInventory) -> Vec<u8> {
    let total_entries = inv.defined.len()
        + inv.undefined.len()
        + inv.address_significant.len()
        + inv.inline_asm_refs.len();
    let count = u32::try_from(total_entries).unwrap_or(u32::MAX);

    let mut out = Vec::with_capacity(SUMMARY_HEADER_SIZE + total_entries * 24);
    out.extend_from_slice(&SUMMARY_MAGIC);
    out.extend_from_slice(&SUMMARY_VERSION_1.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());

    for sym in &inv.defined {
        let kind = match sym.binding {
            SymbolBinding::Global => KIND_DEFINED_GLOBAL,
            SymbolBinding::Weak => KIND_DEFINED_WEAK,
            SymbolBinding::Local => KIND_DEFINED_LOCAL,
        };
        push_summary_entry(&mut out, kind, vis_code(sym.visibility), &sym.name);
    }
    for name in &inv.undefined {
        push_summary_entry(&mut out, KIND_UNDEFINED_EXTERN, 0, name);
    }
    for name in &inv.address_significant {
        push_summary_entry(&mut out, KIND_ADDR_SIGNIFICANT, 0, name);
    }
    for name in &inv.inline_asm_refs {
        push_summary_entry(&mut out, KIND_INLINE_ASM_REF, 0, name);
    }
    out
}

fn push_summary_entry(out: &mut Vec<u8>, kind: u8, vis: u8, name: &str) {
    out.push(kind);
    out.push(vis);
    out.extend_from_slice(&(name.len() as u32).to_le_bytes());
    out.extend_from_slice(name.as_bytes());
}

/// Decodes a `WZSY` v1 `RecordKind::SymbolSummary` payload with strict bounds checking.
pub fn decode_symbol_summary(bytes: &[u8]) -> Result<SymbolInventory, DeferredSymbolError> {
    if bytes.len() < SUMMARY_HEADER_SIZE {
        return Err(DeferredSymbolError::MalformedSummary(format!(
            "summary too short: {} bytes",
            bytes.len()
        )));
    }
    if bytes[0..4] != SUMMARY_MAGIC {
        return Err(DeferredSymbolError::MalformedSummary(
            "invalid WZSY magic".into(),
        ));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != SUMMARY_VERSION_1 {
        return Err(DeferredSymbolError::MalformedSummary(format!(
            "unsupported summary version {version}"
        )));
    }
    let count = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let body = &bytes[SUMMARY_HEADER_SIZE..];
    if (count as usize) > body.len() / SUMMARY_ENTRY_MIN_SIZE {
        return Err(DeferredSymbolError::MalformedSummary(format!(
            "entry count {count} exceeds payload capacity"
        )));
    }

    let mut inv = SymbolInventory::default();
    let mut cursor = 0usize;

    for idx in 0..count {
        if body.len().saturating_sub(cursor) < SUMMARY_ENTRY_MIN_SIZE {
            return Err(DeferredSymbolError::MalformedSummary(format!(
                "truncated entry header at index {idx}"
            )));
        }
        let header_end = cursor
            .checked_add(SUMMARY_ENTRY_MIN_SIZE)
            .filter(|&e| e <= body.len())
            .ok_or_else(|| {
                DeferredSymbolError::MalformedSummary(format!(
                    "truncated entry header at index {idx}"
                ))
            })?;
        let header = &body[cursor..header_end];
        let kind = header[0];
        let vis_raw = header[1];
        let name_len = u32::from_le_bytes([header[2], header[3], header[4], header[5]]) as usize;
        cursor = header_end;

        let end = cursor.checked_add(name_len).filter(|&e| e <= body.len()).ok_or_else(|| {
            DeferredSymbolError::MalformedSummary(format!(
                "entry {idx} name length {name_len} exceeds remaining bytes"
            ))
        })?;
        let name = std::str::from_utf8(&body[cursor..end])
            .map_err(|_| {
                DeferredSymbolError::MalformedSummary(format!("entry {idx} has invalid UTF-8 name"))
            })?
            .to_owned();
        cursor = end;

        match kind {
            KIND_DEFINED_GLOBAL | KIND_DEFINED_WEAK | KIND_DEFINED_LOCAL => {
                let visibility = decode_vis(vis_raw).ok_or_else(|| {
                    DeferredSymbolError::MalformedSummary(format!(
                        "entry {idx} has invalid visibility {vis_raw}"
                    ))
                })?;
                let binding = match kind {
                    KIND_DEFINED_GLOBAL => SymbolBinding::Global,
                    KIND_DEFINED_WEAK => SymbolBinding::Weak,
                    _ => SymbolBinding::Local,
                };
                inv.defined.push(DefinedSymbol {
                    name,
                    binding,
                    visibility,
                });
            }
            KIND_UNDEFINED_EXTERN => inv.undefined.push(name),
            KIND_ADDR_SIGNIFICANT => inv.address_significant.push(name),
            KIND_INLINE_ASM_REF => inv.inline_asm_refs.push(name),
            other => {
                return Err(DeferredSymbolError::MalformedSummary(format!(
                    "entry {idx} has unknown symbol kind {other}"
                )));
            }
        }
    }

    if cursor != body.len() {
        return Err(DeferredSymbolError::MalformedSummary(format!(
            "trailing unparsed bytes: consumed {cursor} of {}",
            body.len()
        )));
    }

    Ok(inv)
}

// ---------------------------------------------------------------------------
// Native object scanners (pure-Rust, bounds-checked, zero unsafe)
// ---------------------------------------------------------------------------

fn read_u16(bytes: &[u8], off: usize, le: bool) -> Option<u16> {
    let slice: [u8; 2] = bytes.get(off..off.checked_add(2)?)?.try_into().ok()?;
    Some(if le {
        u16::from_le_bytes(slice)
    } else {
        u16::from_be_bytes(slice)
    })
}

fn read_u32(bytes: &[u8], off: usize, le: bool) -> Option<u32> {
    let slice: [u8; 4] = bytes.get(off..off.checked_add(4)?)?.try_into().ok()?;
    Some(if le {
        u32::from_le_bytes(slice)
    } else {
        u32::from_be_bytes(slice)
    })
}

fn read_u64(bytes: &[u8], off: usize, le: bool) -> Option<u64> {
    let slice: [u8; 8] = bytes.get(off..off.checked_add(8)?)?.try_into().ok()?;
    Some(if le {
        u64::from_le_bytes(slice)
    } else {
        u64::from_be_bytes(slice)
    })
}

fn read_cstr(strtab: &[u8], offset: usize) -> Option<&str> {
    let tail = strtab.get(offset..)?;
    let nul = tail.iter().position(|&b| b == 0)?;
    std::str::from_utf8(&tail[..nul]).ok()
}

fn scan_elf64(bytes: &[u8]) -> Result<SymbolInventory, DeferredSymbolError> {
    const FMT: &str = "ELF64";
    let err = |detail: &str| DeferredSymbolError::MalformedObject {
        format: FMT,
        detail: detail.to_owned(),
    };

    if bytes.len() < 64 {
        return Err(err("header shorter than 64 bytes"));
    }
    if bytes[4] != 2 {
        return Err(err("expected ELFCLASS64 (ei_class == 2)"));
    }
    let le = match bytes[5] {
        1 => true,
        2 => false,
        _ => return Err(err("invalid ELF data encoding")),
    };

    let e_shoff = usize::try_from(read_u64(bytes, 40, le).ok_or_else(|| err("missing e_shoff"))?)
        .map_err(|_| err("e_shoff overflow"))?;
    let e_shentsize = usize::from(read_u16(bytes, 58, le).ok_or_else(|| err("missing e_shentsize"))?);
    let e_shnum = usize::from(read_u16(bytes, 60, le).ok_or_else(|| err("missing e_shnum"))?);

    if e_shnum == 0 || e_shoff == 0 {
        return Ok(SymbolInventory::default());
    }
    if e_shentsize < 64 {
        return Err(err("e_shentsize smaller than Elf64_Shdr (64)"));
    }
    let sh_total = e_shnum
        .checked_mul(e_shentsize)
        .and_then(|n| e_shoff.checked_add(n))
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| err("section header table out of bounds"))?;

    let mut inv = SymbolInventory::default();
    for sh_idx in 0..e_shnum {
        let sh = sh_idx
            .checked_mul(e_shentsize)
            .and_then(|delta| e_shoff.checked_add(delta))
            .ok_or_else(|| err("section header offset overflow"))?;
        let sh_end = sh
            .checked_add(64)
            .filter(|&e| e <= sh_total)
            .ok_or_else(|| err("section header out of bounds"))?;
        let shdr = &bytes[sh..sh_end];
        let sh_type = read_u32(shdr, 4, le).ok_or_else(|| err("sh_type"))?;
        // SHT_SYMTAB = 2
        if sh_type != 2 {
            continue;
        }
        let sh_offset =
            usize::try_from(read_u64(shdr, 24, le).ok_or_else(|| err("sh_offset"))?)
                .map_err(|_| err("sh_offset overflow"))?;
        let sh_size = usize::try_from(read_u64(shdr, 32, le).ok_or_else(|| err("sh_size"))?)
            .map_err(|_| err("sh_size overflow"))?;
        let sh_link = read_u32(shdr, 40, le).ok_or_else(|| err("sh_link"))? as usize;
        let sh_entsize =
            usize::try_from(read_u64(shdr, 56, le).ok_or_else(|| err("sh_entsize"))?)
                .map_err(|_| err("sh_entsize overflow"))?;

        let entsize = if sh_entsize == 0 { 24 } else { sh_entsize };
        if entsize < 24 {
            return Err(err("SHT_SYMTAB sh_entsize < 24"));
        }
        let sym_end = sh_offset
            .checked_add(sh_size)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| err("symtab out of bounds"))?;
        if sh_link >= e_shnum {
            return Err(err("symtab sh_link out of section header range"));
        }

        let str_sh = sh_link
            .checked_mul(e_shentsize)
            .and_then(|delta| e_shoff.checked_add(delta))
            .ok_or_else(|| err("strtab section header offset overflow"))?;
        let str_sh_end = str_sh
            .checked_add(64)
            .filter(|&e| e <= sh_total)
            .ok_or_else(|| err("strtab section header out of bounds"))?;
        let str_shdr = &bytes[str_sh..str_sh_end];
        let str_off =
            usize::try_from(read_u64(str_shdr, 24, le).ok_or_else(|| err("str sh_offset"))?)
                .map_err(|_| err("str sh_offset overflow"))?;
        let str_size =
            usize::try_from(read_u64(str_shdr, 32, le).ok_or_else(|| err("str sh_size"))?)
                .map_err(|_| err("str sh_size overflow"))?;
        let str_end = str_off
            .checked_add(str_size)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| err("strtab out of bounds"))?;
        let strtab = &bytes[str_off..str_end];

        let mut sym_off = sh_offset;
        while sym_off
            .checked_add(entsize)
            .is_some_and(|next| next <= sym_end)
        {
            let sym_entry_end = sym_off
                .checked_add(24)
                .filter(|&e| e <= sym_end)
                .ok_or_else(|| err("symbol entry out of bounds"))?;
            let sym = &bytes[sym_off..sym_entry_end];
            let st_name = read_u32(sym, 0, le).ok_or_else(|| err("st_name"))? as usize;
            let st_info = sym[4];
            let st_other = sym[5];
            let st_shndx = read_u16(sym, 6, le).ok_or_else(|| err("st_shndx"))?;
            let Some(next_off) = sym_off.checked_add(entsize) else {
                break;
            };
            sym_off = next_off;

            if st_name == 0 {
                continue;
            }
            let Some(name) = read_cstr(strtab, st_name) else {
                continue;
            };
            if name.is_empty() {
                continue;
            }

            let bind = st_info >> 4;
            let vis = match st_other & 0x3 {
                2 => SymbolVisibility::Hidden,
                3 => SymbolVisibility::Protected,
                _ => SymbolVisibility::Default,
            };

            if st_shndx == 0 {
                // SHN_UNDEF: record global/weak undefined external references.
                if bind == 1 || bind == 2 {
                    inv.undefined.push(name.to_owned());
                }
            } else {
                match bind {
                    1 => inv.defined.push(DefinedSymbol {
                        name: name.to_owned(),
                        binding: SymbolBinding::Global,
                        visibility: vis,
                    }),
                    2 => inv.defined.push(DefinedSymbol {
                        name: name.to_owned(),
                        binding: SymbolBinding::Weak,
                        visibility: vis,
                    }),
                    _ => {}
                }
            }
        }
    }

    Ok(inv)
}

fn scan_macho64(bytes: &[u8]) -> Result<SymbolInventory, DeferredSymbolError> {
    const FMT: &str = "Mach-O 64";
    let err = |detail: &str| DeferredSymbolError::MalformedObject {
        format: FMT,
        detail: detail.to_owned(),
    };

    if bytes.len() < 32 {
        return Err(err("mach_header_64 shorter than 32 bytes"));
    }
    let magic_le = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let le = match magic_le {
        0xFEED_FACF => true,
        0xCFFA_EDFE => false,
        _ => return Err(err("invalid Mach-O 64 magic")),
    };

    let ncmds = read_u32(bytes, 16, le).ok_or_else(|| err("missing ncmds"))?;
    let sizeofcmds =
        read_u32(bytes, 20, le).ok_or_else(|| err("missing sizeofcmds"))? as usize;
    let cmds_end = 32usize
        .checked_add(sizeofcmds)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| err("load commands exceed file length"))?;

    let mut inv = SymbolInventory::default();
    let mut cursor = 32usize;

    for _ in 0..ncmds {
        if cmds_end.saturating_sub(cursor) < 8 {
            return Err(err("truncated load command header"));
        }
        let cmd_hdr_end = cursor
            .checked_add(8)
            .filter(|&e| e <= cmds_end)
            .ok_or_else(|| err("truncated load command header"))?;
        let cmd_hdr = &bytes[cursor..cmd_hdr_end];
        let cmd = read_u32(cmd_hdr, 0, le).ok_or_else(|| err("cmd"))?;
        let cmdsize = read_u32(cmd_hdr, 4, le).ok_or_else(|| err("cmdsize"))? as usize;
        let Some(next_cursor) = cursor.checked_add(cmdsize).filter(|&e| e <= cmds_end) else {
            return Err(err("invalid load command size"));
        };
        if cmdsize < 8 {
            return Err(err("invalid load command size"));
        }

        // LC_SYMTAB = 0x2 (24 bytes)
        if cmd == 0x2 {
            if cmdsize < 24 {
                return Err(err("LC_SYMTAB command shorter than 24 bytes"));
            }
            let lc = &bytes[cursor..next_cursor];
            let symoff = read_u32(lc, 8, le).ok_or_else(|| err("symoff"))? as usize;
            let nsyms = read_u32(lc, 12, le).ok_or_else(|| err("nsyms"))? as usize;
            let stroff = read_u32(lc, 16, le).ok_or_else(|| err("stroff"))? as usize;
            let strsize = read_u32(lc, 20, le).ok_or_else(|| err("strsize"))? as usize;

            let sym_end = nsyms
                .checked_mul(16)
                .and_then(|n| symoff.checked_add(n))
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| err("nlist_64 table out of bounds"))?;
            let str_end = stroff
                .checked_add(strsize)
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| err("Mach-O string table out of bounds"))?;
            let strtab = &bytes[stroff..str_end];

            let mut off = symoff;
            while off.checked_add(16).is_some_and(|next| next <= sym_end) {
                let Some(next_off) = off.checked_add(16) else {
                    break;
                };
                let nlist = &bytes[off..next_off];
                let n_strx = read_u32(nlist, 0, le).ok_or_else(|| err("n_strx"))? as usize;
                let n_type = nlist[4];
                let n_desc = read_u16(nlist, 6, le).ok_or_else(|| err("n_desc"))?;
                off = next_off;

                // Skip STAB debug symbols (N_STAB = 0xE0).
                if (n_type & 0xE0) != 0 || n_strx == 0 {
                    continue;
                }
                let Some(name) = read_cstr(strtab, n_strx) else {
                    continue;
                };
                if name.is_empty() {
                    continue;
                }

                let is_ext = (n_type & 0x01) != 0; // N_EXT
                let is_pext = (n_type & 0x10) != 0; // N_PEXT (private external -> hidden)
                let sym_type = n_type & 0x0E; // N_TYPE mask

                if !is_ext {
                    continue;
                }

                if sym_type == 0x00 {
                    // N_UNDF
                    inv.undefined.push(name.to_owned());
                } else if sym_type == 0x0E || sym_type == 0x02 {
                    // N_SECT (0x0E) or N_ABS (0x02)
                    let is_weak = (n_desc & 0x0080) != 0; // N_WEAK_DEF
                    inv.defined.push(DefinedSymbol {
                        name: name.to_owned(),
                        binding: if is_weak {
                            SymbolBinding::Weak
                        } else {
                            SymbolBinding::Global
                        },
                        visibility: if is_pext {
                            SymbolVisibility::Hidden
                        } else {
                            SymbolVisibility::Default
                        },
                    });
                }
            }
        }

        cursor = next_cursor;
    }

    Ok(inv)
}

fn scan_coff64(bytes: &[u8]) -> Result<SymbolInventory, DeferredSymbolError> {
    const FMT: &str = "PE/COFF 64";
    let err = |detail: &str| DeferredSymbolError::MalformedObject {
        format: FMT,
        detail: detail.to_owned(),
    };

    if bytes.len() < 20 {
        return Err(err("COFF header shorter than 20 bytes"));
    }
    let sym_ptr = read_u32(bytes, 8, true).ok_or_else(|| err("PointerToSymbolTable"))? as usize;
    let num_syms = read_u32(bytes, 12, true).ok_or_else(|| err("NumberOfSymbols"))? as usize;

    if sym_ptr == 0 || num_syms == 0 {
        return Ok(SymbolInventory::default());
    }

    let sym_table_size = num_syms
        .checked_mul(18)
        .ok_or_else(|| err("symbol table size overflow"))?;
    let strtab_off = sym_ptr
        .checked_add(sym_table_size)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| err("COFF symbol table out of bounds"))?;

    let strtab = if bytes.len().saturating_sub(strtab_off) >= 4 {
        let declared_size =
            read_u32(bytes, strtab_off, true).ok_or_else(|| err("string table size"))? as usize;
        if declared_size < 4 {
            return Err(err("COFF string table size < 4"));
        }
        let end = strtab_off
            .checked_add(declared_size)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| err("COFF string table out of bounds"))?;
        &bytes[strtab_off..end]
    } else {
        &[][..]
    };

    let mut inv = SymbolInventory::default();
    let mut i = 0usize;
    while i < num_syms {
        let off = i
            .checked_mul(18)
            .and_then(|delta| sym_ptr.checked_add(delta))
            .ok_or_else(|| err("COFF symbol offset overflow"))?;
        let entry_end = off
            .checked_add(18)
            .filter(|&e| e <= strtab_off)
            .ok_or_else(|| err("COFF symbol entry out of bounds"))?;
        let entry: &[u8; 18] = bytes[off..entry_end]
            .try_into()
            .map_err(|_| err("COFF symbol entry length mismatch"))?;
        let first4 = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
        let name: Option<String> = if first4 == 0 {
            let str_off = u32::from_le_bytes([entry[4], entry[5], entry[6], entry[7]]) as usize;
            read_cstr(strtab, str_off).map(str::to_owned)
        } else {
            let raw = &entry[0..8];
            let end = raw.iter().position(|&b| b == 0).unwrap_or(8);
            std::str::from_utf8(&raw[..end]).ok().map(str::to_owned)
        };

        let value = u32::from_le_bytes([entry[8], entry[9], entry[10], entry[11]]);
        let section_number = i16::from_le_bytes([entry[12], entry[13]]);
        let storage_class = entry[16];
        let num_aux = usize::from(entry[17]);

        i = i
            .checked_add(1)
            .and_then(|n| n.checked_add(num_aux))
            .ok_or_else(|| err("aux symbol index overflow"))?;
        if i > num_syms {
            return Err(err("auxiliary symbol count exceeds NumberOfSymbols"));
        }

        let Some(name) = name.filter(|s| !s.is_empty()) else {
            continue;
        };

        // IMAGE_SYM_CLASS_EXTERNAL = 2, IMAGE_SYM_CLASS_WEAK_EXTERNAL = 105
        match storage_class {
            2 => {
                if section_number == 0 && value == 0 {
                    inv.undefined.push(name);
                } else if section_number > 0 || (section_number == 0 && value > 0) {
                    inv.defined.push(DefinedSymbol {
                        name,
                        binding: SymbolBinding::Global,
                        visibility: SymbolVisibility::Default,
                    });
                }
            }
            105 => {
                inv.defined.push(DefinedSymbol {
                    name,
                    binding: SymbolBinding::Weak,
                    visibility: SymbolVisibility::Default,
                });
            }
            _ => {}
        }
    }

    Ok(inv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lto_envelope::LtoEnvelopeBuilder;

    fn build_minimal_elf64(defined_name: &str, undef_name: &str) -> Vec<u8> {
        // Layout:
        //   0..64: Elf64_Ehdr
        //  64..64+192: 3 section headers (NULL, .symtab, .strtab)
        // 256..256+72: 3 Elf64_Sym entries (NULL, defined, undef)
        // 328..: .strtab
        let mut strtab = vec![0u8];
        let def_off = strtab.len() as u32;
        strtab.extend_from_slice(defined_name.as_bytes());
        strtab.push(0);
        let undef_off = strtab.len() as u32;
        strtab.extend_from_slice(undef_name.as_bytes());
        strtab.push(0);

        let symtab_off = 256u64;
        let symtab_size = 3 * 24u64;
        let strtab_off = symtab_off + symtab_size;

        let mut buf = vec![0u8; strtab_off as usize + strtab.len()];
        // ELF64 LE header
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // ELFCLASS64
        buf[5] = 1; // ELFDATA2LSB
        buf[6] = 1; // EV_CURRENT
        buf[40..48].copy_from_slice(&64u64.to_le_bytes()); // e_shoff
        buf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        buf[60..62].copy_from_slice(&3u16.to_le_bytes()); // e_shnum

        // Section 1: SHT_SYMTAB (type 2), sh_link = 2
        let sh1 = 64 + 64;
        buf[sh1 + 4..sh1 + 8].copy_from_slice(&2u32.to_le_bytes());
        buf[sh1 + 24..sh1 + 32].copy_from_slice(&symtab_off.to_le_bytes());
        buf[sh1 + 32..sh1 + 40].copy_from_slice(&symtab_size.to_le_bytes());
        buf[sh1 + 40..sh1 + 44].copy_from_slice(&2u32.to_le_bytes());
        buf[sh1 + 56..sh1 + 64].copy_from_slice(&24u64.to_le_bytes());

        // Section 2: SHT_STRTAB (type 3)
        let sh2 = 64 + 128;
        buf[sh2 + 4..sh2 + 8].copy_from_slice(&3u32.to_le_bytes());
        buf[sh2 + 24..sh2 + 32].copy_from_slice(&strtab_off.to_le_bytes());
        buf[sh2 + 32..sh2 + 40].copy_from_slice(&(strtab.len() as u64).to_le_bytes());

        // Sym 1: defined global hidden
        let s1 = symtab_off as usize + 24;
        buf[s1..s1 + 4].copy_from_slice(&def_off.to_le_bytes());
        buf[s1 + 4] = (1 << 4) | 2; // STB_GLOBAL | STT_FUNC
        buf[s1 + 5] = 2; // STV_HIDDEN
        buf[s1 + 6..s1 + 8].copy_from_slice(&1u16.to_le_bytes());

        // Sym 2: undefined global
        let s2 = symtab_off as usize + 48;
        buf[s2..s2 + 4].copy_from_slice(&undef_off.to_le_bytes());
        buf[s2 + 4] = 1 << 4; // STB_GLOBAL
        buf[s2 + 6..s2 + 8].copy_from_slice(&0u16.to_le_bytes());

        buf[strtab_off as usize..].copy_from_slice(&strtab);
        buf
    }

    fn build_minimal_macho64(defined_name: &str, undef_name: &str) -> Vec<u8> {
        let mut strtab = vec![0u8];
        let def_off = strtab.len() as u32;
        strtab.extend_from_slice(defined_name.as_bytes());
        strtab.push(0);
        let undef_off = strtab.len() as u32;
        strtab.extend_from_slice(undef_name.as_bytes());
        strtab.push(0);

        let symoff = 32 + 24u32;
        let stroff = symoff + 2 * 16;

        let mut buf = Vec::new();
        // mach_header_64 (32 bytes)
        buf.extend_from_slice(&0xFEED_FACFu32.to_le_bytes());
        buf.extend_from_slice(&0x0100_000Cu32.to_le_bytes()); // ARM64
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // MH_OBJECT
        buf.extend_from_slice(&1u32.to_le_bytes()); // ncmds = 1
        buf.extend_from_slice(&24u32.to_le_bytes()); // sizeofcmds = 24
        buf.extend_from_slice(&0u32.to_le_bytes()); // flags
        buf.extend_from_slice(&0u32.to_le_bytes()); // reserved

        // LC_SYMTAB (24 bytes)
        buf.extend_from_slice(&0x2u32.to_le_bytes());
        buf.extend_from_slice(&24u32.to_le_bytes());
        buf.extend_from_slice(&symoff.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&stroff.to_le_bytes());
        buf.extend_from_slice(&(strtab.len() as u32).to_le_bytes());

        // nlist_64 #0: defined weak external
        buf.extend_from_slice(&def_off.to_le_bytes());
        buf.push(0x0E | 0x01); // N_SECT | N_EXT
        buf.push(1);
        buf.extend_from_slice(&0x0080u16.to_le_bytes()); // N_WEAK_DEF
        buf.extend_from_slice(&0u64.to_le_bytes());

        // nlist_64 #1: undefined external
        buf.extend_from_slice(&undef_off.to_le_bytes());
        buf.push(0x01); // N_UNDF | N_EXT
        buf.push(0);
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        buf.extend_from_slice(&strtab);
        buf
    }

    fn build_minimal_coff64(defined_name: &str, undef_name: &str) -> Vec<u8> {
        let mut strtab = Vec::new();
        strtab.extend_from_slice(&0u32.to_le_bytes()); // placeholder for size
        let def_off = strtab.len() as u32;
        strtab.extend_from_slice(defined_name.as_bytes());
        strtab.push(0);
        let undef_off = strtab.len() as u32;
        strtab.extend_from_slice(undef_name.as_bytes());
        strtab.push(0);
        let strtab_len = strtab.len() as u32;
        strtab[0..4].copy_from_slice(&strtab_len.to_le_bytes());

        let mut buf = Vec::new();
        // COFF header (20 bytes)
        buf.extend_from_slice(&0x8664u16.to_le_bytes()); // AMD64
        buf.extend_from_slice(&1u16.to_le_bytes()); // NumberOfSections
        buf.extend_from_slice(&0u32.to_le_bytes()); // TimeDateStamp
        buf.extend_from_slice(&20u32.to_le_bytes()); // PointerToSymbolTable
        buf.extend_from_slice(&2u32.to_le_bytes()); // NumberOfSymbols
        buf.extend_from_slice(&0u16.to_le_bytes()); // SizeOfOptionalHeader
        buf.extend_from_slice(&0u16.to_le_bytes()); // Characteristics

        // Sym 0: defined external in section 1
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&def_off.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // Value
        buf.extend_from_slice(&1i16.to_le_bytes()); // SectionNumber
        buf.extend_from_slice(&0u16.to_le_bytes()); // Type
        buf.push(2); // IMAGE_SYM_CLASS_EXTERNAL
        buf.push(0); // NumberOfAuxSymbols

        // Sym 1: undefined external
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&undef_off.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&0i16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.push(2);
        buf.push(0);

        buf.extend_from_slice(&strtab);
        buf
    }

    #[test]
    fn symbol_summary_and_wzlt_envelope_roundtrip() {
        let inv = SymbolInventory {
            defined: vec![
                DefinedSymbol {
                    name: format!("{DEFERRED_SYMBOL_PREFIX}cgu0"),
                    binding: SymbolBinding::Global,
                    visibility: SymbolVisibility::Default,
                },
                DefinedSymbol {
                    name: "helper_weak".into(),
                    binding: SymbolBinding::Weak,
                    visibility: SymbolVisibility::Hidden,
                },
            ],
            undefined: vec!["external_printf".into()],
            address_significant: vec!["vtable_fn".into()],
            inline_asm_refs: vec!["asm_trampoline".into()],
        };

        let summary_bytes = encode_symbol_summary(&inv);
        let decoded = decode_symbol_summary(&summary_bytes).unwrap();
        assert_eq!(decoded, inv);

        let mut env = LtoEnvelopeBuilder::new();
        env.add_record(RecordKind::SymbolSummary, 0, summary_bytes);
        let packed = env.encode().unwrap();

        assert_eq!(
            find_deferred_native_code_symbol(&packed).unwrap(),
            Some(format!("{DEFERRED_SYMBOL_PREFIX}cgu0"))
        );
        assert_eq!(scan_symbols(&packed).unwrap(), inv);
    }

    #[test]
    fn scans_elf64_macho64_and_coff64_objects_and_embedded_fallbacks() {
        let elf_sym = format!("{DEFERRED_SYMBOL_PREFIX}elf_unit");
        let elf = build_minimal_elf64(&elf_sym, "libc_puts");
        let elf_inv = scan_symbols(&elf).unwrap();
        assert_eq!(elf_inv.defined.len(), 1);
        assert_eq!(elf_inv.defined[0].visibility, SymbolVisibility::Hidden);
        assert_eq!(elf_inv.undefined, vec!["libc_puts"]);
        assert_eq!(
            find_deferred_native_code_symbol(&elf).unwrap(),
            Some(elf_sym)
        );

        // Mach-O adds leading underscore `_`, which scanner normalizes cleanly.
        let macho_sym = format!("_{DEFERRED_SYMBOL_PREFIX}macho_unit");
        let macho = build_minimal_macho64(&macho_sym, "_malloc");
        let macho_inv = scan_symbols(&macho).unwrap();
        assert_eq!(macho_inv.defined[0].binding, SymbolBinding::Weak);
        assert_eq!(macho_inv.undefined, vec!["_malloc"]);
        assert_eq!(
            find_deferred_native_code_symbol(&macho).unwrap(),
            Some(format!("{DEFERRED_SYMBOL_PREFIX}macho_unit"))
        );

        let coff_sym = format!("{DEFERRED_SYMBOL_PREFIX}coff_unit");
        let coff = build_minimal_coff64(&coff_sym, "ExitProcess");
        let coff_inv = scan_symbols(&coff).unwrap();
        assert_eq!(coff_inv.defined[0].name, coff_sym);
        assert_eq!(coff_inv.undefined, vec!["ExitProcess"]);

        // Embedded NativeObjectFallback inside a WZLT v1 envelope.
        let mut env = LtoEnvelopeBuilder::new();
        env.add_record(RecordKind::NativeObjectFallback, 0, coff);
        let packed = env.encode().unwrap();
        assert_eq!(
            find_deferred_native_code_symbol(&packed).unwrap(),
            Some(coff_sym)
        );
    }

    #[test]
    fn elf64_crafted_u64_max_sh_entsize_with_empty_symtab_returns_empty_without_panic() {
        // Layout: 64-byte Ehdr + 3 * 64-byte Shdrs (NULL, SHT_SYMTAB, SHT_STRTAB) + 1-byte strtab.
        let mut buf = vec![0u8; 64 + 3 * 64 + 1];
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2; // ELFCLASS64
        buf[5] = 1; // ELFDATA2LSB
        buf[6] = 1; // EV_CURRENT
        buf[40..48].copy_from_slice(&64u64.to_le_bytes()); // e_shoff
        buf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
        buf[60..62].copy_from_slice(&3u16.to_le_bytes()); // e_shnum

        // Section 1: SHT_SYMTAB with sh_offset > 0, sh_size = 0, sh_entsize = u64::MAX
        let sh1 = 64 + 64;
        buf[sh1 + 4..sh1 + 8].copy_from_slice(&2u32.to_le_bytes()); // SHT_SYMTAB
        buf[sh1 + 24..sh1 + 32].copy_from_slice(&256u64.to_le_bytes()); // sh_offset > 0
        buf[sh1 + 32..sh1 + 40].copy_from_slice(&0u64.to_le_bytes()); // sh_size = 0
        buf[sh1 + 40..sh1 + 44].copy_from_slice(&2u32.to_le_bytes()); // sh_link = 2
        buf[sh1 + 56..sh1 + 64].copy_from_slice(&u64::MAX.to_le_bytes()); // sh_entsize = u64::MAX

        // Section 2: SHT_STRTAB pointing at the 1-byte NUL tail at offset 256
        let sh2 = 64 + 128;
        buf[sh2 + 4..sh2 + 8].copy_from_slice(&3u32.to_le_bytes()); // SHT_STRTAB
        buf[sh2 + 24..sh2 + 32].copy_from_slice(&256u64.to_le_bytes()); // sh_offset
        buf[sh2 + 32..sh2 + 40].copy_from_slice(&1u64.to_le_bytes()); // sh_size

        assert_eq!(scan_symbols(&buf).unwrap(), SymbolInventory::default());

        // Also test sh_offset exactly at EOF (buf.len()) with sh_size = 0 and sh_entsize = u64::MAX.
        let eof = buf.len() as u64;
        buf[sh1 + 24..sh1 + 32].copy_from_slice(&eof.to_le_bytes());
        assert_eq!(scan_symbols(&buf).unwrap(), SymbolInventory::default());
    }

    #[test]
    fn coff64_crafted_overflowing_and_eof_strtab_offsets_do_not_panic() {
        // Case 1: PointerToSymbolTable near u32::MAX (overflows / OOB symtab & strtab offset).
        let mut oob_sym_ptr = vec![0u8; 20];
        oob_sym_ptr[0..2].copy_from_slice(&0x8664u16.to_le_bytes()); // AMD64
        oob_sym_ptr[8..12].copy_from_slice(&u32::MAX.to_le_bytes()); // PointerToSymbolTable
        oob_sym_ptr[12..16].copy_from_slice(&1u32.to_le_bytes()); // NumberOfSymbols
        assert!(matches!(
            scan_symbols(&oob_sym_ptr),
            Err(DeferredSymbolError::MalformedObject {
                format: "PE/COFF 64",
                ..
            })
        ));

        // Case 2: strtab_off near EOF (fewer than 4 trailing bytes) + symbol with str_off = u32::MAX.
        let mut eof_strtab = Vec::new();
        eof_strtab.extend_from_slice(&0x8664u16.to_le_bytes()); // AMD64
        eof_strtab.extend_from_slice(&1u16.to_le_bytes()); // NumberOfSections
        eof_strtab.extend_from_slice(&0u32.to_le_bytes()); // TimeDateStamp
        eof_strtab.extend_from_slice(&20u32.to_le_bytes()); // PointerToSymbolTable
        eof_strtab.extend_from_slice(&1u32.to_le_bytes()); // NumberOfSymbols
        eof_strtab.extend_from_slice(&0u16.to_le_bytes()); // SizeOfOptionalHeader
        eof_strtab.extend_from_slice(&0u16.to_le_bytes()); // Characteristics
        // 18-byte symbol referencing strtab offset u32::MAX
        eof_strtab.extend_from_slice(&0u32.to_le_bytes()); // zeroes -> long name in strtab
        eof_strtab.extend_from_slice(&u32::MAX.to_le_bytes()); // overflowing / OOB str_off
        eof_strtab.extend_from_slice(&0u32.to_le_bytes()); // Value
        eof_strtab.extend_from_slice(&1i16.to_le_bytes()); // SectionNumber
        eof_strtab.extend_from_slice(&0u16.to_le_bytes()); // Type
        eof_strtab.push(2); // IMAGE_SYM_CLASS_EXTERNAL
        eof_strtab.push(0); // NumberOfAuxSymbols
        // Only 2 bytes after symbol table (< 4-byte strtab size header).
        eof_strtab.extend_from_slice(&[0xFF, 0xFF]);
        assert_eq!(
            scan_symbols(&eof_strtab).unwrap(),
            SymbolInventory::default()
        );

        // Case 3: strtab_off has 4 bytes, declared string table size = u32::MAX (overflows / OOB).
        let mut huge_strtab = eof_strtab[..38].to_vec();
        huge_strtab.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            scan_symbols(&huge_strtab),
            Err(DeferredSymbolError::MalformedObject {
                format: "PE/COFF 64",
                ..
            })
        ));
    }

    #[test]
    fn macho64_crafted_overflowing_load_command_and_symtab_do_not_panic() {
        // Mach-O 64 with cmdsize = u32::MAX (must not overflow cursor + cmdsize).
        let mut buf = Vec::new();
        buf.extend_from_slice(&0xFEED_FACFu32.to_le_bytes()); // MH_MAGIC_64
        buf.extend_from_slice(&0x0100_000Cu32.to_le_bytes()); // ARM64
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // MH_OBJECT
        buf.extend_from_slice(&1u32.to_le_bytes()); // ncmds = 1
        buf.extend_from_slice(&8u32.to_le_bytes()); // sizeofcmds = 8
        buf.extend_from_slice(&0u32.to_le_bytes()); // flags
        buf.extend_from_slice(&0u32.to_le_bytes()); // reserved
        // Load command header with cmdsize = u32::MAX
        buf.extend_from_slice(&0x2u32.to_le_bytes()); // LC_SYMTAB
        buf.extend_from_slice(&u32::MAX.to_le_bytes()); // cmdsize
        assert!(matches!(
            scan_symbols(&buf),
            Err(DeferredSymbolError::MalformedObject {
                format: "Mach-O 64",
                ..
            })
        ));
    }
}
