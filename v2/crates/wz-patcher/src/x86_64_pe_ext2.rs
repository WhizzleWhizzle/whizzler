//! Additional PE32+ (Windows x86-64) delta patcher hardening helpers:
//! - Unified COFF & COFF BigObj (`CoffBigFile`) parser (`ParsedCoffObj`)
//! - Control Flow Guard (`GuardCF`) fail-closed detection
//! - `IMAGE_FILE_DLL` & PE Export Address Table (`IMAGE_DIRECTORY_ENTRY_EXPORT`) indexing
//! - `/MAP` object-file provenance normalization & duplicate local disambiguation
//! - Identical-content `.rdata` COMDAT redefinition reuse vs mismatch rejection
//! - `require_unwind` non-leaf `.pdata`/`.xdata` enforcement & strict section alignment validation

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Deref;
use std::path::Path;

use object::pe;
use object::read::coff::{CoffBigFile, CoffFile};
use object::{
    Object as _, ObjectSection as _, ObjectSymbol as _, RelocationFlags, RelocationTarget,
    SectionIndex, SymbolIndex, SymbolKind,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::PatchError;
use crate::x86_64_pe::{
    PE_SYMIDX_ENTRY_LEN, PE_SYMIDX_HEADER_LEN, PE_SYMIDX_MAGIC, PeBaseBinarySymbols, PeInfo,
    PeSection, SYM_FLAG_ALIASED_TEXT, SYM_FLAG_AMBIGUOUS, SYM_FLAG_IN_TEXT, SymLookup,
    TargetBucket, classify_coff_section, fnv1a_64, read_le_u16, read_le_u32, write_atomic,
};
use crate::x86_64_pe_ext::{
    BaseRelocState, ComdatDedupPlan, PeFuncSpan, PeIatTable, apply_coff_x86_64_reloc,
    parse_pe_iat_from_file,
};

const IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE: u16 = 0x0040;
const LOAD_CONFIG_GUARD_FLAGS_OFF: usize = 144;
const LOAD_CONFIG_MIN_GUARD_CF_SIZE: usize = 148;
const MAX_PE_EXPORTS: usize = 262_144;

// ---------------------------------------------------------------------------
// Unified COFF & COFF BigObj (`CoffBigFile`) Wrapper
// ---------------------------------------------------------------------------

/// Parsed COFF object supporting both standard COFF (`IMAGE_FILE_HEADER`,
/// `<= 65,279` sections) and COFF BigObj (`ANON_OBJECT_HEADER_BIGOBJ`,
/// `> 65,279` sections).
#[derive(Debug)]
pub(crate) struct ParsedCoffObj<'a>(object::File<'a>);

impl<'a> ParsedCoffObj<'a> {
    pub(crate) fn parse(bytes: &'a [u8]) -> Result<Self, String> {
        let is_bigobj = bytes.len() >= 28
            && bytes[0..6] == [0x00, 0x00, 0xFF, 0xFF, 0x02, 0x00]
            && bytes[12..28] == pe::ANON_OBJECT_HEADER_BIGOBJ_CLASS_ID.0;
        if is_bigobj {
            CoffBigFile::parse(bytes)
                .map(|c| Self(object::File::CoffBig(c)))
                .map_err(|e| format!("invalid COFF BigObj: {e}"))
        } else {
            CoffFile::parse(bytes)
                .map(|c| Self(object::File::Coff(c)))
                .map_err(|e| format!("invalid COFF object: {e}"))
        }
    }
}

impl<'a> Deref for ParsedCoffObj<'a> {
    type Target = object::File<'a>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

// ---------------------------------------------------------------------------
// Control Flow Guard (`GuardCF`) Fail-Closed Detection
// ---------------------------------------------------------------------------

/// Inspect `OptionalHeader.DllCharacteristics` (`IMAGE_DLLCHARACTERISTICS_GUARD_CF`)
/// and the PE Load Config Directory (`IMAGE_DIRECTORY_ENTRY_LOAD_CONFIG`)
/// `GuardFlags` (`IMAGE_GUARD_CF_INSTRUMENTED`) to determine whether GuardCF is
/// active on the base PE image.
pub(crate) fn is_pe_guard_cf_active(
    pe: &PeInfo,
    exe_file: &mut fs::File,
    file_len: usize,
) -> Result<bool, PatchError> {
    if (pe.dll_characteristics & pe::IMAGE_DLLCHARACTERISTICS_GUARD_CF) == 0 {
        return Ok(false);
    }
    if pe.load_config_rva == 0 || pe.load_config_size == 0 {
        return Ok(false);
    }
    let Some(lc_off) = pe.rva_to_file_off(pe.load_config_rva) else {
        return Err(PatchError::format(
            "PE has IMAGE_DLLCHARACTERISTICS_GUARD_CF set but Load Config Directory RVA is unmapped",
        ));
    };
    if lc_off.checked_add(4).is_none_or(|end| end > file_len) {
        return Err(PatchError::format(
            "PE Load Config Directory header exceeds file bounds",
        ));
    }
    let mut size_buf = [0u8; 4];
    exe_file
        .seek(SeekFrom::Start(lc_off as u64))
        .and_then(|_| exe_file.read_exact(&mut size_buf))
        .map_err(|e| PatchError::io("read PE Load Config Directory size", e))?;
    let declared_size = u32::from_le_bytes(size_buf) as usize;
    let effective_size = declared_size.min(pe.load_config_size as usize);
    if effective_size < LOAD_CONFIG_MIN_GUARD_CF_SIZE {
        return Ok(false);
    }
    let flags_off = lc_off
        .checked_add(LOAD_CONFIG_GUARD_FLAGS_OFF)
        .ok_or_else(|| PatchError::format("PE Load Config GuardFlags offset overflow"))?;
    if flags_off.checked_add(4).is_none_or(|end| end > file_len) {
        return Err(PatchError::format(
            "PE Load Config GuardFlags exceeds file bounds",
        ));
    }
    let mut flags_buf = [0u8; 4];
    exe_file
        .seek(SeekFrom::Start(flags_off as u64))
        .and_then(|_| exe_file.read_exact(&mut flags_buf))
        .map_err(|e| PatchError::io("read PE Load Config GuardFlags", e))?;
    let guard_flags = u32::from_le_bytes(flags_buf);
    Ok((guard_flags & pe::IMAGE_GUARD_CF_INSTRUMENTED) != 0)
}

/// Fail closed with `Err(PatchError)` when GuardCF is active on the base PE and
/// the delta patch introduces trampoline targets in `.wztxt` (outside the base
/// `GuardCFFunctionTable`) or new indirect call targets (`ADDR64`/`ADDR32`
/// function pointers in delta sections).
pub(crate) fn ensure_pe_guard_cf_safe(
    pe: &PeInfo,
    exe_file: &mut fs::File,
    file_len: usize,
    coffs: &[ParsedCoffObj<'_>],
    skipped_sections: &FxHashSet<(usize, SectionIndex)>,
    trampoline_specs: &[(String, PeFuncSpan, SymLookup)],
) -> Result<(), PatchError> {
    if !is_pe_guard_cf_active(pe, exe_file, file_len)? {
        return Ok(());
    }
    if !trampoline_specs.is_empty() {
        return Err(PatchError::format(
            "base PE has Control Flow Guard (GuardCF) enabled (IMAGE_DLLCHARACTERISTICS_GUARD_CF | IMAGE_GUARD_CF_INSTRUMENTED); patching introduces trampoline targets in .wztxt outside the base GuardCF table",
        ));
    }
    for (obj_idx, cf) in coffs.iter().enumerate() {
        for sec in cf.sections() {
            if skipped_sections.contains(&(obj_idx, sec.index())) {
                continue;
            }
            let Ok(Some(bucket)) = classify_coff_section(&sec) else {
                continue;
            };
            if !matches!(bucket, TargetBucket::Text | TargetBucket::Data) {
                continue;
            }
            for (_off, rel) in sec.relocations() {
                if let RelocationFlags::Coff { typ } = rel.flags()
                    && matches!(typ, pe::IMAGE_REL_AMD64_ADDR64 | pe::IMAGE_REL_AMD64_ADDR32)
                {
                    return Err(PatchError::format(
                        "base PE has Control Flow Guard (GuardCF) enabled; delta object introduces new indirect address-taken targets",
                    ));
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// PE Export Address Table (`IMAGE_DIRECTORY_ENTRY_EXPORT`) Indexing
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub(crate) struct PeExportSymbol {
    pub(crate) rva: u32,
    pub(crate) slot_size: u32,
    pub(crate) in_text: bool,
    pub(crate) aliased_text: bool,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PeExportTable {
    pub(crate) by_name: FxHashMap<String, PeExportSymbol>,
}

impl PeExportTable {
    pub(crate) fn lookup(&self, name: &str) -> Option<PeExportSymbol> {
        self.by_name.get(name).copied()
    }

    pub(crate) fn lookup_as_sym(&self, name: &str) -> Option<SymLookup> {
        let sym = self.by_name.get(name)?;
        let mut flags = 0u16;
        if sym.in_text {
            flags |= SYM_FLAG_IN_TEXT;
        }
        if sym.aliased_text {
            flags |= SYM_FLAG_ALIASED_TEXT;
        }
        Some(SymLookup::from_parts(sym.rva, sym.slot_size, flags))
    }

    pub(crate) fn contains_bytes(&self, name: &[u8]) -> bool {
        std::str::from_utf8(name).is_ok_and(|s| self.by_name.contains_key(s))
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.by_name.is_empty()
    }
}

trait ExportReader {
    fn read_bytes(&mut self, file_off: usize, len: usize) -> Option<Vec<u8>>;
    fn read_cstr(&mut self, file_off: usize, max_len: usize) -> Option<String>;
}

struct SliceExportReader<'a> {
    buf: &'a [u8],
}

impl ExportReader for SliceExportReader<'_> {
    fn read_bytes(&mut self, file_off: usize, len: usize) -> Option<Vec<u8>> {
        let end = file_off.checked_add(len)?;
        self.buf.get(file_off..end).map(|s| s.to_vec())
    }

    fn read_cstr(&mut self, file_off: usize, max_len: usize) -> Option<String> {
        let slice = self.buf.get(file_off..)?;
        let capped = &slice[..slice.len().min(max_len)];
        let nul = capped.iter().position(|&b| b == 0)?;
        std::str::from_utf8(&capped[..nul]).ok().map(str::to_owned)
    }
}

/// Architecture-neutral PE section span metadata shared by x86-64 and ARM64 PE32+.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PeSectionSpan {
    pub(crate) name: [u8; 8],
    pub(crate) virtual_size: u32,
    pub(crate) virtual_address: u32,
    pub(crate) size_of_raw_data: u32,
    pub(crate) pointer_to_raw_data: u32,
}

impl PeSectionSpan {
    pub(crate) fn name_str(&self) -> &str {
        let end = self.name.iter().position(|&b| b == 0).unwrap_or(8);
        std::str::from_utf8(&self.name[..end]).unwrap_or("")
    }

    pub(crate) fn rva_to_file_off(&self, rva: u32) -> Option<usize> {
        let span = self.virtual_size.max(self.size_of_raw_data);
        if rva >= self.virtual_address && rva < self.virtual_address.saturating_add(span) {
            let delta = rva - self.virtual_address;
            if delta < self.size_of_raw_data {
                return Some((self.pointer_to_raw_data + delta) as usize);
            }
        }
        None
    }
}

impl From<&PeSection> for PeSectionSpan {
    fn from(s: &PeSection) -> Self {
        Self {
            name: s.name,
            virtual_size: s.virtual_size,
            virtual_address: s.virtual_address,
            size_of_raw_data: s.size_of_raw_data,
            pointer_to_raw_data: s.pointer_to_raw_data,
        }
    }
}

struct FileExportReader<'a> {
    file: &'a mut fs::File,
    file_len: usize,
    sections: &'a [PeSectionSpan],
    cache: FxHashMap<usize, Vec<u8>>,
}

impl FileExportReader<'_> {
    fn load_section(&mut self, file_off: usize) -> Option<(usize, usize)> {
        let (idx, sec) = self.sections.iter().enumerate().find(|(_, s)| {
            let start = s.pointer_to_raw_data as usize;
            let end = start.saturating_add(s.size_of_raw_data as usize);
            (start..end).contains(&file_off) && end <= self.file_len
        })?;
        let start = sec.pointer_to_raw_data as usize;
        if let std::collections::hash_map::Entry::Vacant(e) = self.cache.entry(idx) {
            let mut data = vec![0u8; sec.size_of_raw_data as usize];
            if self
                .file
                .seek(SeekFrom::Start(start as u64))
                .and_then(|_| self.file.read_exact(&mut data))
                .is_err()
            {
                return None;
            }
            e.insert(data);
        }
        Some((idx, start))
    }
}

impl ExportReader for FileExportReader<'_> {
    fn read_bytes(&mut self, file_off: usize, len: usize) -> Option<Vec<u8>> {
        let (idx, start) = self.load_section(file_off)?;
        let rel = file_off - start;
        let end = rel.checked_add(len)?;
        self.cache.get(&idx)?.get(rel..end).map(|s| s.to_vec())
    }

    fn read_cstr(&mut self, file_off: usize, max_len: usize) -> Option<String> {
        let (idx, start) = self.load_section(file_off)?;
        let rel = file_off - start;
        let slice = self.cache.get(&idx)?.get(rel..)?;
        let capped = &slice[..slice.len().min(max_len)];
        let nul = capped.iter().position(|&b| b == 0)?;
        std::str::from_utf8(&capped[..nul]).ok().map(str::to_owned)
    }
}

fn parse_pe_exports_raw_with_reader(
    export_rva: u32,
    export_size: u32,
    sections: &[PeSectionSpan],
    reader: &mut impl ExportReader,
) -> PeExportTable {
    let rva_to_off = |rva: u32| sections.iter().find_map(|s| s.rva_to_file_off(rva));
    let mut table = PeExportTable::default();
    if export_rva == 0 || export_size < 40 {
        return table;
    }
    let Some(dir_off) = rva_to_off(export_rva) else {
        return table;
    };
    let Some(dir_bytes) = reader.read_bytes(dir_off, 40) else {
        return table;
    };
    let Ok(num_functions) = read_le_u32(&dir_bytes, 20) else {
        return table;
    };
    let Ok(num_names) = read_le_u32(&dir_bytes, 24) else {
        return table;
    };
    let Ok(addr_of_funcs) = read_le_u32(&dir_bytes, 28) else {
        return table;
    };
    let Ok(addr_of_names) = read_le_u32(&dir_bytes, 32) else {
        return table;
    };
    let Ok(addr_of_ords) = read_le_u32(&dir_bytes, 36) else {
        return table;
    };

    let count = (num_names as usize).min(MAX_PE_EXPORTS);
    if count == 0 || num_functions == 0 {
        return table;
    }
    let Some(names_off) = rva_to_off(addr_of_names) else {
        return table;
    };
    let Some(ords_off) = rva_to_off(addr_of_ords) else {
        return table;
    };
    let Some(funcs_off) = rva_to_off(addr_of_funcs) else {
        return table;
    };
    let Some(names_tbl) = reader.read_bytes(names_off, count * 4) else {
        return table;
    };
    let Some(ords_tbl) = reader.read_bytes(ords_off, count * 2) else {
        return table;
    };
    let func_count_capped = (num_functions as usize).min(MAX_PE_EXPORTS);
    let Some(funcs_tbl) = reader.read_bytes(funcs_off, func_count_capped * 4) else {
        return table;
    };

    let export_end = export_rva.saturating_add(export_size);
    let mut raw_pairs: Vec<(String, u32)> = Vec::with_capacity(count);
    for i in 0..count {
        let Ok(name_rva) = read_le_u32(&names_tbl, i * 4) else {
            break;
        };
        let Ok(ord_idx) = read_le_u16(&ords_tbl, i * 2) else {
            break;
        };
        if (ord_idx as usize) >= func_count_capped {
            continue;
        }
        let Ok(func_rva) = read_le_u32(&funcs_tbl, (ord_idx as usize) * 4) else {
            continue;
        };
        // Skip empty slots and forwarder RVAs pointing inside the export directory itself.
        if func_rva == 0 || (func_rva >= export_rva && func_rva < export_end) {
            continue;
        }
        let Some(name_off) = rva_to_off(name_rva) else {
            continue;
        };
        let Some(name) = reader.read_cstr(name_off, 1024) else {
            continue;
        };
        if !name.is_empty() {
            raw_pairs.push((name, func_rva));
        }
    }

    let text_bounds = sections
        .iter()
        .find(|s| {
            let end = s.name.iter().position(|&b| b == 0).unwrap_or(8);
            &s.name[..end] == b".text"
        })
        .map(|t| {
            (
                t.virtual_address,
                t.virtual_address
                    .saturating_add(t.virtual_size.max(t.size_of_raw_data)),
            )
        });
    let mut text_rva_counts: FxHashMap<u32, u32> = FxHashMap::default();
    let mut text_rvas: Vec<u32> = Vec::new();
    let mut seen_pair: FxHashSet<(&str, u32)> = FxHashSet::default();
    for (name, rva) in &raw_pairs {
        if !seen_pair.insert((name.as_str(), *rva)) {
            continue;
        }
        if let Some((ts, te)) = text_bounds
            && *rva >= ts
            && *rva < te
        {
            *text_rva_counts.entry(*rva).or_insert(0) += 1;
            text_rvas.push(*rva);
        }
    }
    text_rvas.sort_unstable();
    text_rvas.dedup();

    for (name, rva) in raw_pairs {
        let (in_text, aliased_text, slot_size) = if let Some((ts, te)) = text_bounds
            && rva >= ts
            && rva < te
        {
            let aliased = text_rva_counts.get(&rva).copied().unwrap_or(0) > 1;
            let next_rva = match text_rvas.binary_search(&rva) {
                Ok(idx) if idx + 1 < text_rvas.len() => text_rvas[idx + 1],
                _ => te,
            };
            (true, aliased, next_rva.saturating_sub(rva))
        } else {
            (false, false, 0)
        };
        table.by_name.entry(name).or_insert(PeExportSymbol {
            rva,
            slot_size,
            in_text,
            aliased_text,
        });
    }
    table
}

/// Parse `IMAGE_DIRECTORY_ENTRY_EXPORT` directly from an in-memory PE32+ image.
pub(crate) fn parse_pe_exports_from_bytes(pe: &PeInfo, buf: &[u8]) -> PeExportTable {
    let spans: Vec<PeSectionSpan> = pe.sections.iter().map(PeSectionSpan::from).collect();
    parse_pe_exports_from_bytes_spans(pe.export_rva, pe.export_size, &spans, buf)
}

/// Architecture-neutral export table parser for in-memory PE32+ images.
pub(crate) fn parse_pe_exports_from_bytes_spans(
    export_rva: u32,
    export_size: u32,
    sections: &[PeSectionSpan],
    buf: &[u8],
) -> PeExportTable {
    let mut reader = SliceExportReader { buf };
    parse_pe_exports_raw_with_reader(export_rva, export_size, sections, &mut reader)
}

/// Parse `IMAGE_DIRECTORY_ENTRY_EXPORT` lazily from an open PE32+ file.
pub(crate) fn parse_pe_exports_from_file(
    pe: &PeInfo,
    file: &mut fs::File,
    file_len: usize,
) -> PeExportTable {
    let spans: Vec<PeSectionSpan> = pe.sections.iter().map(PeSectionSpan::from).collect();
    parse_pe_exports_from_file_spans(pe.export_rva, pe.export_size, &spans, file, file_len)
}

/// Architecture-neutral lazy export table parser for open PE32+ files.
pub(crate) fn parse_pe_exports_from_file_spans(
    export_rva: u32,
    export_size: u32,
    sections: &[PeSectionSpan],
    file: &mut fs::File,
    file_len: usize,
) -> PeExportTable {
    let mut reader = FileExportReader {
        file,
        file_len,
        sections,
        cache: FxHashMap::default(),
    };
    parse_pe_exports_raw_with_reader(export_rva, export_size, sections, &mut reader)
}

/// Resolve a base PE symbol from `WZPESYM1` (with `/MAP` object provenance
/// disambiguation) falling back to the PE Export Address Table when absent.
/// Returns ambiguous `SymLookup` entries intact so callers can fail closed.
pub(crate) fn lookup_pe_base_sym_raw(
    symidx: Option<&PeBaseBinarySymbols>,
    exports_cache: &mut Option<PeExportTable>,
    pe: &PeInfo,
    exe_file: &mut fs::File,
    file_len: usize,
    name: &str,
    obj_stem: Option<&str>,
) -> Option<SymLookup> {
    if let Some(idx) = symidx
        && let Some(sym) = idx.lookup_raw_with_provenance(name, obj_stem)
    {
        return Some(sym);
    }
    if pe.export_rva == 0 || pe.export_size == 0 {
        return None;
    }
    let exports = exports_cache.get_or_insert_with(|| parse_pe_exports_from_file(pe, exe_file, file_len));
    exports.lookup_as_sym(name)
}

/// Non-ambiguous variant of [`lookup_pe_base_sym_raw`].
pub(crate) fn lookup_pe_base_sym(
    symidx: Option<&PeBaseBinarySymbols>,
    exports_cache: &mut Option<PeExportTable>,
    pe: &PeInfo,
    exe_file: &mut fs::File,
    file_len: usize,
    name: &str,
    obj_stem: Option<&str>,
) -> Option<SymLookup> {
    lookup_pe_base_sym_raw(symidx, exports_cache, pe, exe_file, file_len, name, obj_stem)
        .filter(|s| !s.ambiguous())
}

// ---------------------------------------------------------------------------
// `/MAP` Object-File Provenance Normalization
// ---------------------------------------------------------------------------

/// Normalize an object-file provenance string (from MSVC `link.exe` `lib:foo.obj`,
/// `lld-link` `foo.rlib(bar.o)`, or a filesystem path `C:\dir\foo.obj`) into a
/// lowercase filename stem (e.g. `"foo"` or `"bar"`).
pub(crate) fn normalize_obj_provenance_str(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || (trimmed.starts_with('<') && trimmed.ends_with('>')) {
        return None;
    }
    // Extract archive member inside `lib.rlib(member.obj)` if present.
    let member = if let Some(open) = trimmed.rfind('(')
        && trimmed.ends_with(')')
        && open + 1 < trimmed.len() - 1
    {
        &trimmed[open + 1..trimmed.len() - 1]
    } else {
        // Handle `lib:obj.obj` while preserving Windows drive prefixes like `C:\dir\obj.obj`.
        let without_drive = if trimmed.len() >= 3
            && trimmed.as_bytes()[0].is_ascii_alphabetic()
            && trimmed.as_bytes()[1] == b':'
            && matches!(trimmed.as_bytes()[2], b'\\' | b'/')
        {
            &trimmed[2..]
        } else {
            trimmed
        };
        if let Some((_, rhs)) = without_drive.rsplit_once(':') {
            rhs
        } else {
            without_drive
        }
    };
    let basename = member.rsplit(['/', '\\']).next().unwrap_or(member).trim();
    if basename.is_empty() || (basename.starts_with('<') && basename.ends_with('>')) {
        return None;
    }
    let lower = basename.to_ascii_lowercase();
    let stem = lower
        .strip_suffix(".obj")
        .or_else(|| lower.strip_suffix(".o"))
        .unwrap_or(&lower);
    if stem.is_empty() {
        None
    } else {
        Some(stem.to_string())
    }
}

/// Parse the trailing provenance column from an MSVC `link.exe` / `lld-link`
/// `/MAP` symbol line (tokens following the hexadecimal virtual address).
pub(crate) fn parse_map_provenance_stem<'a>(
    tokens: impl Iterator<Item = &'a str>,
) -> Option<String> {
    let mut candidate: Option<&'a str> = None;
    for tok in tokens {
        if matches!(tok, "f" | "i" | "l") {
            continue;
        }
        candidate = Some(tok);
    }
    candidate.and_then(normalize_obj_provenance_str)
}

/// Normalize a delta `.obj` path into its lowercase filename stem for `/MAP`
/// provenance disambiguation.
pub(crate) fn normalize_obj_path_stem(path: &Path) -> Option<String> {
    path.to_str().and_then(normalize_obj_provenance_str)
}

#[derive(Debug, Clone)]
pub(crate) struct MapSymbol {
    pub(crate) name: String,
    pub(crate) rva: u32,
    pub(crate) provenance: Option<String>,
}

/// Parse an MSVC `link.exe` / `lld-link` `/MAP` file into `(preferred_base, symbols)`,
/// preserving trailing object-file provenance stems (`lib:obj.obj`, `foo.obj`, etc.).
pub(crate) fn parse_msvc_map(text: &str, fallback_base: u64) -> Result<(u64, Vec<MapSymbol>), String> {
    let mut preferred_base = fallback_base;
    let mut symbols: Vec<MapSymbol> = Vec::new();
    let mut in_symbols = false;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("Preferred load address is") {
            if let Ok(base) = u64::from_str_radix(rest.trim(), 16) {
                preferred_base = base;
            }
            continue;
        }
        if (line.starts_with("Address") && line.contains("Publics by Value"))
            || line == "Static symbols"
        {
            in_symbols = true;
            continue;
        }
        if line.starts_with("entry point at") || line.starts_with("Start") {
            continue;
        }
        if !in_symbols {
            continue;
        }

        // Format: `0001:00000130       symbol_name      0000000140001130 f   obj`
        let mut parts = line.split_whitespace();
        let Some(sec_off) = parts.next() else {
            continue;
        };
        let Some((sec_hex, _off_hex)) = sec_off.split_once(':') else {
            continue;
        };
        if sec_hex.len() != 4 {
            continue;
        }
        let Ok(sec_num) = u16::from_str_radix(sec_hex, 16) else {
            continue;
        };
        if sec_num == 0 {
            continue;
        }
        let Some(name) = parts.next() else { continue };
        if name.is_empty() || name.starts_with('.') {
            continue;
        }
        let Some(addr_hex) = parts.next() else {
            continue;
        };
        let Ok(va) = u64::from_str_radix(addr_hex, 16) else {
            continue;
        };
        if va < preferred_base {
            continue;
        }
        let Ok(rva) = u32::try_from(va - preferred_base) else {
            continue;
        };
        let provenance = parse_map_provenance_stem(parts);
        symbols.push(MapSymbol {
            name: name.to_string(),
            rva,
            provenance,
        });
    }

    if symbols.is_empty() {
        return Err("no symbols parsed from /MAP file".into());
    }
    Ok((preferred_base, symbols))
}

/// Write a self-contained sorted-by-hash `WZPESYM1` symbol index from `symbols`,
/// preserving `"{name}\0{obj_stem}"` provenance entries for ambiguous duplicates.
pub(crate) fn write_pe_symbol_index(
    pe: &PeInfo,
    symbols: &[MapSymbol],
    symidx_path: &Path,
) -> Result<(), String> {
    let text = pe
        .text_section()
        .ok_or_else(|| "PE binary has no .text section".to_string())?;
    let text_start = text.virtual_address;
    let text_end = text_start.saturating_add(text.virtual_size.max(text.size_of_raw_data));
    write_pe_symbol_index_parts(pe.image_base, text_start, text_end, symbols, symidx_path)
}

/// Architecture-neutral `WZPESYM1` symbol index writer shared by x86-64 and ARM64 PE32+.
pub(crate) fn write_pe_symbol_index_parts(
    image_base: u64,
    text_start: u32,
    text_end: u32,
    symbols: &[MapSymbol],
    symidx_path: &Path,
) -> Result<(), String> {

    enum NameRva {
        Unique(u32),
        Ambiguous,
    }
    let mut distinct_pairs: HashSet<(&str, u32)> = HashSet::with_capacity(symbols.len());
    let mut by_name: HashMap<&str, NameRva> = HashMap::with_capacity(symbols.len());
    let mut by_name_prov: HashMap<(&str, &str), NameRva> = HashMap::new();
    for s in symbols {
        if let Some(ref stem) = s.provenance {
            match by_name_prov.get_mut(&(s.name.as_str(), stem.as_str())) {
                None => {
                    by_name_prov.insert((s.name.as_str(), stem.as_str()), NameRva::Unique(s.rva));
                }
                Some(NameRva::Unique(prev)) if *prev == s.rva => {}
                Some(slot) => {
                    *slot = NameRva::Ambiguous;
                }
            }
        }
        if !distinct_pairs.insert((s.name.as_str(), s.rva)) {
            continue;
        }
        match by_name.get_mut(s.name.as_str()) {
            None => {
                by_name.insert(s.name.as_str(), NameRva::Unique(s.rva));
            }
            Some(slot) => {
                *slot = NameRva::Ambiguous;
            }
        }
    }

    let mut text_rva_counts: FxHashMap<u32, u32> = FxHashMap::default();
    let mut all_text_rvas: Vec<u32> = Vec::new();
    for &(_, rva) in &distinct_pairs {
        if rva >= text_start && rva < text_end {
            *text_rva_counts.entry(rva).or_insert(0) += 1;
            all_text_rvas.push(rva);
        }
    }
    all_text_rvas.sort_unstable();
    all_text_rvas.dedup();

    struct RawEntry {
        hash: u64,
        str_off: u32,
        str_len: u16,
        flags: u16,
        rva: u32,
        slot_size: u32,
    }

    let encode_rva_meta = |rva: u32| -> (u32, u16, u32) {
        let in_text = rva >= text_start && rva < text_end;
        let mut flags = 0u16;
        let slot_size = if in_text {
            flags |= SYM_FLAG_IN_TEXT;
            if text_rva_counts.get(&rva).copied().unwrap_or(0) > 1 {
                flags |= SYM_FLAG_ALIASED_TEXT;
            }
            let next_rva = match all_text_rvas.binary_search(&rva) {
                Ok(idx) if idx + 1 < all_text_rvas.len() => all_text_rvas[idx + 1],
                _ => text_end,
            };
            next_rva.saturating_sub(rva)
        } else {
            0
        };
        (rva, flags, slot_size)
    };

    let mut strtab: Vec<u8> = Vec::with_capacity(by_name.len() * 48);
    let mut entries: Vec<RawEntry> = Vec::with_capacity(by_name.len());

    let mut push_entry = |key_bytes: &[u8], slot: &NameRva| -> Result<(), String> {
        let str_len = u16::try_from(key_bytes.len())
            .map_err(|_| format!("PE symbol name exceeds u16::MAX bytes ({}B)", key_bytes.len()))?;
        let str_off = u32::try_from(strtab.len())
            .map_err(|_| "PE symbol string table exceeds 4 GiB".to_string())?;
        strtab.extend_from_slice(key_bytes);
        let (rva, flags, slot_size) = match *slot {
            NameRva::Ambiguous => (0, SYM_FLAG_AMBIGUOUS, 0),
            NameRva::Unique(rva) => encode_rva_meta(rva),
        };
        entries.push(RawEntry {
            hash: fnv1a_64(key_bytes),
            str_off,
            str_len,
            flags,
            rva,
            slot_size,
        });
        Ok(())
    };

    let mut ambiguous_names: FxHashSet<&str> = FxHashSet::default();
    for (name, slot) in &by_name {
        if matches!(slot, NameRva::Ambiguous) {
            ambiguous_names.insert(*name);
        }
        push_entry(name.as_bytes(), slot)?;
    }
    for ((name, stem), slot) in &by_name_prov {
        if !ambiguous_names.contains(name) || matches!(slot, NameRva::Ambiguous) {
            continue;
        }
        let mut key = Vec::with_capacity(name.len() + 1 + stem.len());
        key.extend_from_slice(name.as_bytes());
        key.push(0);
        key.extend_from_slice(stem.as_bytes());
        push_entry(&key, slot)?;
    }

    entries.sort_unstable_by_key(|e| e.hash);
    let count = u32::try_from(entries.len()).map_err(|_| "symbol table too large".to_string())?;
    let strtab_off = (PE_SYMIDX_HEADER_LEN + entries.len() * PE_SYMIDX_ENTRY_LEN) as u64;

    let mut out = Vec::with_capacity(strtab_off as usize + strtab.len());
    out.extend_from_slice(PE_SYMIDX_MAGIC);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&image_base.to_le_bytes());
    out.extend_from_slice(&strtab_off.to_le_bytes());
    for e in &entries {
        out.extend_from_slice(&e.hash.to_le_bytes());
        out.extend_from_slice(&e.str_off.to_le_bytes());
        out.extend_from_slice(&e.str_len.to_le_bytes());
        out.extend_from_slice(&e.flags.to_le_bytes());
        out.extend_from_slice(&e.rva.to_le_bytes());
        out.extend_from_slice(&e.slot_size.to_le_bytes());
    }
    out.extend_from_slice(&strtab);
    write_atomic(symidx_path, &out).map_err(|e| format!("write {}: {e}", symidx_path.display()))
}

// ---------------------------------------------------------------------------
// Strict COFF Section Alignment & Safe Identical-Content `.rdata` Reuse
// ---------------------------------------------------------------------------

/// Validate COFF section alignment against `pe.section_alignment`, failing
/// closed instead of silently clamping alignments greater than `SectionAlignment`.
pub(crate) fn validate_coff_section_align(
    sec: &object::Section<'_, '_>,
    bucket: TargetBucket,
    section_alignment: u32,
) -> Result<usize, String> {
    let raw_align = sec.align();
    let sec_name = sec.name().unwrap_or("<unnamed>");
    if raw_align != 0 && !raw_align.is_power_of_two() {
        return Err(format!(
            "COFF section `{sec_name}` has non-power-of-two alignment {raw_align}"
        ));
    }
    if raw_align > section_alignment as u64 {
        return Err(format!(
            "COFF section `{sec_name}` alignment {raw_align} exceeds PE SectionAlignment {section_alignment}"
        ));
    }
    let min_align: usize = match bucket {
        TargetBucket::Text => 16,
        TargetBucket::Data => 1,
        TargetBucket::Xdata => 4,
        TargetBucket::Pdata => 4,
    };
    let eff = (raw_align as usize).max(min_align);
    if eff > section_alignment as usize {
        return Err(format!(
            "COFF section `{sec_name}` alignment {eff} exceeds PE SectionAlignment {section_alignment}"
        ));
    }
    Ok(eff)
}

/// Reused identical-content base PE `.rdata` symbols and single-symbol sections.
#[derive(Debug, Default)]
pub(crate) struct ReusedRdataPlan {
    /// `(obj_idx, sym_idx) -> base_rva` for reused `.rdata` symbols (and section symbols of reused sections).
    pub(crate) reused_syms: FxHashMap<(usize, SymbolIndex), u32>,
    /// `name -> base_rva` for reused global/weak `.rdata` symbols.
    pub(crate) reused_globals: FxHashMap<String, u32>,
    /// `(obj_idx, sec_idx) -> base_rva` for `.rdata` sections completely covered by identical base bytes.
    pub(crate) reused_secs: FxHashMap<(usize, SectionIndex), u32>,
}

/// Up-front fail-closed validation of all non-skipped COFF sections (`.tls`,
/// mutable `.data`/`.bss`, custom sections, malformed `.pdata`, `align > SectionAlignment`)
/// AND safe identical-content `.rdata` redefinition detection:
///
/// When a delta `.rdata` symbol already exists in the base PE, compare its
/// relocated bytes and base-relocation footprint against the base PE at that RVA.
/// If strictly identical, record it in [`ReusedRdataPlan`] to reuse the existing
/// base RVA; otherwise fail closed with a clear redefinition error.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_coff_sections_and_rdata_reuse(
    pe: &PeInfo,
    coffs: &[ParsedCoffObj<'_>],
    obj_stems: &[Option<String>],
    dedup: &ComdatDedupPlan,
    symidx: Option<&PeBaseBinarySymbols>,
    exports_cache: &mut Option<PeExportTable>,
    iat_cache: &mut Option<PeIatTable>,
    base_relocs: &BaseRelocState,
    exe_file: &mut fs::File,
    file_len: usize,
) -> Result<Result<ReusedRdataPlan, String>, PatchError> {
    let mut plan = ReusedRdataPlan::default();
    let dynamic_base = (pe.dll_characteristics & IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE) != 0;

    for (obj_idx, cf) in coffs.iter().enumerate() {
        let obj_stem = obj_stems.get(obj_idx).and_then(|s| s.as_deref());
        let mut rdata_secs: Vec<SectionIndex> = Vec::new();
        for sec in cf.sections() {
            if dedup.skipped_sections.contains(&(obj_idx, sec.index())) {
                continue;
            }
            let bucket = match classify_coff_section(&sec) {
                Ok(Some(b)) => b,
                Ok(None) => continue,
                Err(reason) => return Ok(Err(reason)),
            };
            if let Err(reason) = validate_coff_section_align(&sec, bucket, pe.section_alignment) {
                return Ok(Err(reason));
            }
            if bucket == TargetBucket::Pdata {
                let raw_len = sec.data().map_or(0, <[u8]>::len);
                let sec_len = (sec.size() as usize).max(raw_len);
                if !sec_len.is_multiple_of(12) {
                    return Ok(Err(format!(
                        "delta .pdata section size ({sec_len}) is not a multiple of 12"
                    )));
                }
            } else if bucket == TargetBucket::Data {
                rdata_secs.push(sec.index());
            }
        }

        for sec_idx in rdata_secs {
            let Ok(sec) = cf.section_by_index(sec_idx) else {
                continue;
            };
            let raw_data = sec.data().unwrap_or(&[]);
            let sec_len = (sec.size() as usize).max(raw_data.len());
            if sec_len == 0 {
                continue;
            }
            let mut full_sec_bytes = vec![0u8; sec_len];
            let copy_len = raw_data.len().min(sec_len);
            full_sec_bytes[..copy_len].copy_from_slice(&raw_data[..copy_len]);

            struct DataSymDef {
                off: usize,
                sym_idx: SymbolIndex,
                name: String,
                is_global_or_weak: bool,
            }
            let mut defs: Vec<DataSymDef> = Vec::new();
            let mut sec_syms: Vec<SymbolIndex> = Vec::new();
            for sym in cf.symbols() {
                if sym.section_index() != Some(sec_idx) {
                    continue;
                }
                if sym.kind() == SymbolKind::Section {
                    sec_syms.push(sym.index());
                    continue;
                }
                if sym.kind() == SymbolKind::File
                    || dedup.skipped_symbols.contains(&(obj_idx, sym.index()))
                {
                    continue;
                }
                let Ok(name) = sym.name() else { continue };
                if name.is_empty() {
                    continue;
                }
                defs.push(DataSymDef {
                    off: sym.address() as usize,
                    sym_idx: sym.index(),
                    name: name.to_string(),
                    is_global_or_weak: sym.is_global() || sym.is_weak(),
                });
            }
            defs.sort_by_key(|d| d.off);

            let mut section_reused_base: Option<u32> = None;
            let mut all_defs_reused_at_sec_base = !defs.is_empty();

            for (i, def) in defs.iter().enumerate() {
                if !def.is_global_or_weak {
                    all_defs_reused_at_sec_base = false;
                    continue;
                }
                let base_sym = match lookup_pe_base_sym_raw(
                    symidx,
                    exports_cache,
                    pe,
                    exe_file,
                    file_len,
                    &def.name,
                    obj_stem,
                ) {
                    Some(s) if s.ambiguous() => {
                        return Ok(Err(format!(
                            "delta object redefines exported .rdata symbol `{}` (ambiguous in base PE)",
                            def.name
                        )));
                    }
                    other => other,
                };
                let Some(base_sym) = base_sym else {
                    all_defs_reused_at_sec_base = false;
                    continue;
                };

                let start = def.off;
                let end = defs[i + 1..]
                    .iter()
                    .find(|d| d.off > start)
                    .map_or(sec_len, |d| d.off);
                if end <= start || end > sec_len {
                    return Ok(Err(format!(
                        "delta object redefines exported .rdata symbol `{}` with invalid span",
                        def.name
                    )));
                }
                let span_len = end - start;
                let Some(base_file_off) = pe.rva_to_file_off(base_sym.rva) else {
                    return Ok(Err(format!(
                        "delta object redefines exported .rdata symbol `{}` at unmapped base RVA {:#x}",
                        def.name, base_sym.rva
                    )));
                };
                if base_file_off
                    .checked_add(span_len)
                    .is_none_or(|e| e > file_len)
                {
                    return Ok(Err(format!(
                        "delta object redefines exported .rdata symbol `{}` exceeding base file bounds",
                        def.name
                    )));
                }

                // Resolve relocations inside [start..end) against base PE to compare final bytes.
                let mut candidate_bytes = full_sec_bytes[start..end].to_vec();
                let mut delta_dir64_rvas: FxHashSet<u32> = FxHashSet::default();
                let mut reloc_ok = true;
                for (rel_off, rel) in sec.relocations() {
                    let abs_off = rel_off as usize;
                    if !(start..end).contains(&abs_off) {
                        continue;
                    }
                    let patch_off = abs_off - start;
                    let patch_rva = base_sym.rva.wrapping_add(patch_off as u32);
                    let RelocationFlags::Coff { typ: r_type } = rel.flags() else {
                        reloc_ok = false;
                        break;
                    };
                    if r_type == pe::IMAGE_REL_AMD64_ABSOLUTE {
                        continue;
                    }
                    let RelocationTarget::Symbol(tgt_idx) = rel.target() else {
                        reloc_ok = false;
                        break;
                    };
                    let Ok(tgt_sym) = cf.symbol_by_index(tgt_idx) else {
                        reloc_ok = false;
                        break;
                    };
                    let target_rva = if tgt_sym.section_index() == Some(sec_idx) {
                        let t_off = tgt_sym.address() as usize;
                        if (start..end).contains(&t_off) {
                            base_sym.rva.wrapping_add((t_off - start) as u32)
                        } else {
                            reloc_ok = false;
                            break;
                        }
                    } else if tgt_sym.section_index().is_some() {
                        reloc_ok = false;
                        break;
                    } else {
                        let Ok(tname) = tgt_sym.name() else {
                            reloc_ok = false;
                            break;
                        };
                        if let Some(s) = lookup_pe_base_sym(
                            symidx,
                            exports_cache,
                            pe,
                            exe_file,
                            file_len,
                            tname,
                            obj_stem,
                        ) {
                            s.rva
                        } else {
                            let iat = iat_cache.get_or_insert_with(|| {
                                parse_pe_iat_from_file(pe, exe_file, file_len)
                            });
                            if let Some(irva) = iat.lookup_imp(tname) {
                                irva
                            } else {
                                reloc_ok = false;
                                break;
                            }
                        }
                    };
                    let mut tmp_dir64 = Vec::new();
                    if apply_coff_x86_64_reloc(
                        pe,
                        &mut candidate_bytes,
                        patch_off,
                        patch_rva,
                        r_type,
                        target_rva,
                        false,
                        &mut tmp_dir64,
                    )
                    .is_err()
                    {
                        reloc_ok = false;
                        break;
                    }
                    delta_dir64_rvas.extend(tmp_dir64);
                }

                let span_end_rva = base_sym.rva.saturating_add(span_len as u32);
                let base_reloc_count =
                    base_relocs.count_relocs_in_range(base_sym.rva, span_end_rva);
                let relocs_match = if dynamic_base {
                    base_reloc_count == delta_dir64_rvas.len()
                        && delta_dir64_rvas
                            .iter()
                            .all(|&r| base_relocs.has_reloc_at(r))
                } else {
                    base_reloc_count == 0
                };

                if !reloc_ok || !relocs_match {
                    return Ok(Err(format!(
                        "delta object redefines exported .rdata symbol `{}` with incompatible relocations",
                        def.name
                    )));
                }

                let mut base_bytes = vec![0u8; span_len];
                exe_file
                    .seek(SeekFrom::Start(base_file_off as u64))
                    .and_then(|_| exe_file.read_exact(&mut base_bytes))
                    .map_err(|e| PatchError::io("read base .rdata symbol bytes", e))?;
                if base_bytes != candidate_bytes {
                    return Ok(Err(format!(
                        "delta object redefines exported .rdata symbol `{}` with differing content",
                        def.name
                    )));
                }

                plan.reused_syms.insert((obj_idx, def.sym_idx), base_sym.rva);
                plan.reused_globals.insert(def.name.clone(), base_sym.rva);
                if def.off == 0 && span_len == sec_len {
                    match section_reused_base {
                        None => section_reused_base = Some(base_sym.rva),
                        Some(prev) if prev != base_sym.rva => all_defs_reused_at_sec_base = false,
                        Some(_) => {}
                    }
                } else {
                    all_defs_reused_at_sec_base = false;
                }
            }

            if all_defs_reused_at_sec_base && let Some(sec_base_rva) = section_reused_base {
                plan.reused_secs.insert((obj_idx, sec_idx), sec_base_rva);
                for ssym in sec_syms {
                    plan.reused_syms.insert((obj_idx, ssym), sec_base_rva);
                }
            }
        }
    }

    Ok(Ok(plan))
}

// ---------------------------------------------------------------------------
// Win64 `require_unwind` Enforcement
// ---------------------------------------------------------------------------

/// Detect whether an x86-64 function body performs non-leaf operations (stack
/// pointer adjustments, `push` saves, `enter`, frame-pointer setup, or `call`)
/// that require a Win64 `.pdata`/`.xdata` `RUNTIME_FUNCTION` entry.
pub(crate) fn is_win64_non_leaf_code(code: &[u8], reloc_offsets_in_func: &[usize]) -> bool {
    // 1. Check any relocation site preceded by `CALL rel32` (`E8`) or `CALL [rip+disp32]` (`FF 15`).
    for &off in reloc_offsets_in_func {
        if off >= 1 && code.get(off - 1) == Some(&0xE8) {
            return true;
        }
        if off >= 2 && code.get(off - 2..off) == Some(&[0xFF, 0x15]) {
            return true;
        }
    }

    // 2. Walk standard x86-64 prologue instructions (skipping NOPs, `endbr64`, and
    //    volatile home-space argument spills `mov [rsp+disp8], rcx/rdx/r8/r9`).
    let mut i = 0usize;
    while i < code.len() {
        let rest = &code[i..];
        // NOP (`90`), `66 90`, `endbr64` (`F3 0F 1E FA`)
        if rest[0] == 0x90 {
            i += 1;
            continue;
        }
        if rest.starts_with(&[0x66, 0x90]) {
            i += 2;
            continue;
        }
        if rest.starts_with(&[0xF3, 0x0F, 0x1E, 0xFA]) {
            i += 4;
            continue;
        }
        // Volatile shadow-space saves: `mov [rsp+disp8], rcx/rdx/r8/r9` (5 bytes)
        if rest.len() >= 5
            && matches!(
                &rest[0..4],
                [0x48, 0x89, 0x4C, 0x24]
                    | [0x48, 0x89, 0x54, 0x24]
                    | [0x4C, 0x89, 0x44, 0x24]
                    | [0x4C, 0x89, 0x4C, 0x24]
            )
        {
            i += 5;
            continue;
        }
        // `push r64` (`50..=57`) or `push r8..r15` (`41 50..=57`)
        if (0x50..=0x57).contains(&rest[0]) {
            return true;
        }
        if rest.len() >= 2 && rest[0] == 0x41 && (0x50..=0x57).contains(&rest[1]) {
            return true;
        }
        // `sub rsp, imm8` (`48 83 EC ..`) / `sub rsp, imm32` (`48 81 EC ..`)
        if rest.starts_with(&[0x48, 0x83, 0xEC]) || rest.starts_with(&[0x48, 0x81, 0xEC]) {
            return true;
        }
        // `and rsp, imm8` (`48 83 E4 ..`)
        if rest.starts_with(&[0x48, 0x83, 0xE4]) {
            return true;
        }
        // `lea rsp, [rsp+disp8/32]` (`48 8D 64 24 ..` / `48 8D A4 24 ..`)
        if rest.starts_with(&[0x48, 0x8D, 0x64, 0x24])
            || rest.starts_with(&[0x48, 0x8D, 0xA4, 0x24])
        {
            return true;
        }
        // `mov rbp, rsp` (`48 89 E5` / `48 8B EC`)
        if rest.starts_with(&[0x48, 0x89, 0xE5]) || rest.starts_with(&[0x48, 0x8B, 0xEC]) {
            return true;
        }
        // `enter imm16, imm8` (`C8`)
        if rest[0] == 0xC8 {
            return true;
        }
        // Immediate `call rel32` (`E8`) or `call [rip+disp32]` (`FF 15`) or `call r/m64` (`FF D0..D7`)
        if rest[0] == 0xE8
            || rest.starts_with(&[0xFF, 0x15])
            || (rest.len() >= 2 && rest[0] == 0xFF && (0xD0..=0xD7).contains(&rest[1]))
        {
            return true;
        }
        break;
    }
    false
}

/// Check whether a delta function span has a valid 12-byte `.pdata` entry (with
/// an UnwindInfo relocation at entry offset `+8`) in its COFF object.
fn has_delta_pdata_coverage(
    coffs: &[ParsedCoffObj<'_>],
    skipped_sections: &FxHashSet<(usize, SectionIndex)>,
    span: &PeFuncSpan,
) -> bool {
    let cf = &coffs[span.obj_idx];
    for sec in cf.sections() {
        if skipped_sections.contains(&(span.obj_idx, sec.index())) {
            continue;
        }
        let Ok(Some(TargetBucket::Pdata)) = classify_coff_section(&sec) else {
            continue;
        };
        let raw_data = sec.data().unwrap_or(&[]);
        let sec_len = (sec.size() as usize).max(raw_data.len());
        let entry_count = sec_len / 12;
        for entry_idx in 0..entry_count {
            let entry_off = entry_idx * 12;
            let mut targets_func = false;
            let mut has_unwind_ref = false;
            for (rel_off, rel) in sec.relocations() {
                let off = rel_off as usize;
                if !(entry_off..entry_off + 12).contains(&off) {
                    continue;
                }
                let rel_in_entry = off - entry_off;
                if rel_in_entry == 0 {
                    if let RelocationTarget::Symbol(sym_idx) = rel.target()
                        && let Ok(sym) = cf.symbol_by_index(sym_idx)
                    {
                        if sym_idx == span.sym_idx {
                            targets_func = true;
                        } else if sym.section_index() == Some(span.sec_idx) {
                            let inline = raw_data
                                .get(off..off + 4)
                                .map_or(0u32, |b| u32::from_le_bytes(b.try_into().unwrap()));
                            let eff_off = (sym.address() as usize).wrapping_add(inline as usize);
                            if eff_off == span.off_in_sec {
                                targets_func = true;
                            }
                        } else if sym.name().is_ok_and(|n| n == span.name) {
                            targets_func = true;
                        }
                    }
                } else if rel_in_entry == 8 {
                    has_unwind_ref = true;
                }
            }
            if targets_func && has_unwind_ref {
                return true;
            }
        }
    }
    false
}

/// When `PePatchOptions::require_unwind == true`, ensure every patched non-leaf
/// function (both trampolined and in-place) carries valid `.pdata`/`.xdata`
/// unwind metadata.
pub(crate) fn verify_pe_require_unwind(
    coffs: &[ParsedCoffObj<'_>],
    skipped_sections: &FxHashSet<(usize, SectionIndex)>,
    trampoline_specs: &[(String, PeFuncSpan, SymLookup)],
    in_place_spans: &[PeFuncSpan],
) -> Result<(), String> {
    let all_spans = trampoline_specs
        .iter()
        .map(|(_, sp, _)| sp)
        .chain(in_place_spans.iter());
    for span in all_spans {
        if has_delta_pdata_coverage(coffs, skipped_sections, span) {
            continue;
        }
        let cf = &coffs[span.obj_idx];
        let Ok(sec) = cf.section_by_index(span.sec_idx) else {
            continue;
        };
        let raw_data = sec.data().unwrap_or(&[]);
        let end = span.off_in_sec.saturating_add(span.len).min(raw_data.len());
        if span.off_in_sec >= end {
            continue;
        }
        let code = &raw_data[span.off_in_sec..end];
        let reloc_offs: Vec<usize> = sec
            .relocations()
            .filter_map(|(off, _)| {
                let a = off as usize;
                (span.off_in_sec..end)
                    .contains(&a)
                    .then(|| a - span.off_in_sec)
            })
            .collect();
        if is_win64_non_leaf_code(code, &reloc_offs) {
            return Err(format!(
                "function `{}` is non-leaf and missing .pdata/.xdata unwind metadata (require_unwind=true)",
                span.name
            ));
        }
    }
    Ok(())
}
