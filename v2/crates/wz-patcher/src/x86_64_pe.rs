//! In-place PE32+ (Windows x86-64) executable binary patcher.
//!
//! Mirror of [`crate::arm64_macho`] (ARM64 Mach-O) for `x86_64-pc-windows-msvc`:
//! - Base preparation ([`prepare_patchable_pe_base`]) indexes symbols from the
//!   linker's `/MAP` output into a self-contained sorted-hash `.prepared.symidx`
//!   (`WZPESYM1`) and appends four slack sections at the end of the PE image
//!   without shifting any existing section RVA:
//!   - `.wztxt` (1 MiB, `RX`): patched function code
//!   - `.wzdat` (256 KiB, `RW`): patched read-only constants, vtables, and `.xdata`
//!   - `.wzrel` (`orig_reloc + 64 KiB`, `R|DISCARDABLE`): copy of original
//!     `.reloc` plus slack for new `IMAGE_REL_BASED_DIR64` base-relocation
//!     blocks so patched binaries remain 100% ASLR (`DYNAMIC_BASE`) compatible.
//!   - `.wzpda` (`orig_pdata + 64 KiB`, `R`): copy of original `.pdata`
//!     `RUNTIME_FUNCTION` table plus slack for patched `.wztxt` unwind entries
//!     so Win64 `panic=unwind` / `RtlLookupFunctionEntry` unwinds cleanly.
//! - Patching ([`patch_pe_amd64_with_roots`]) loads delta COFF `.obj` files,
//!   places their code/rdata/xdata into `.wztxt`/`.wzdat`, resolves x86-64 COFF
//!   relocations (`REL32`, `REL32_1..5`, `ADDR64`, `ADDR32NB`, `SECREL`),
//!   appends sorted `.pdata` entries into `.wzpda` (updating `EXCEPTION` dir),
//!   writes 5-byte `E9 rel32` jump trampolines at each modified root entry
//!   point in `.text`, and updates `BASERELOC` when new `ADDR64` relocations
//!   are present.
//!
//! Strictly fail-closed: Authenticode-signed executables, unresolved symbols,
//! aliased root addresses, slots smaller than 5 bytes, mutable `.data`/`.bss`,
//! redefined exported `.rdata` statics, custom sections, TLS definitions, slack
//! exhaustion, or unsupported relocations return [`PatchOutcome::Fallback`].

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use object::pe;
use object::read::coff::CoffFile;
use object::{
    Object as _, ObjectSection as _, ObjectSymbol as _, RelocationFlags, SectionKind, SymbolKind,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::PatchError;
use crate::arm64_macho::{PatchOutcome, PatchReport};

pub const PE_PATCH_TEXT_SIZE: usize = 1024 * 1024; // 1 MiB RX slack
pub const PE_PATCH_DATA_SIZE: usize = 256 * 1024; // 256 KiB RW slack
pub const PE_PATCH_RELOC_SLACK: usize = 64 * 1024; // 64 KiB DIR64 base-reloc slack
pub const PE_PATCH_PDATA_SLACK: usize = 64 * 1024; // 64 KiB RUNTIME_FUNCTION (.pdata) slack

pub(crate) const WZTXT_NAME: [u8; 8] = *b".wztxt\0\0";
const WZDAT_NAME: [u8; 8] = *b".wzdat\0\0";
const WZREL_NAME: [u8; 8] = *b".wzrel\0\0";
const WZPDA_NAME: [u8; 8] = *b".wzpda\0\0";

const PE_SYMIDX_MAGIC: &[u8; 8] = b"WZPESYM1";
const PE_SYMIDX_HEADER_LEN: usize = 32;
const PE_SYMIDX_ENTRY_LEN: usize = 24;

const SYM_FLAG_IN_TEXT: u16 = 1 << 0;
const SYM_FLAG_ALIASED_TEXT: u16 = 1 << 1;

const IMAGE_SCN_CNT_CODE: u32 = 0x0000_0020;
const IMAGE_SCN_CNT_INITIALIZED_DATA: u32 = 0x0000_0040;
const IMAGE_SCN_MEM_DISCARDABLE: u32 = 0x0200_0000;
const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const IMAGE_SCN_MEM_READ: u32 = 0x4000_0000;
const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

const IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE: u16 = 0x0040;
const IMAGE_REL_BASED_DIR64: u16 = 10;

// ---------------------------------------------------------------------------
// Little-endian & hashing helpers
// ---------------------------------------------------------------------------

#[inline]
fn read_le_u16(buf: &[u8], off: usize) -> Result<u16, String> {
    let b: [u8; 2] = buf
        .get(off..off + 2)
        .ok_or_else(|| format!("out-of-bounds u16 read at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u16::from_le_bytes(b))
}

#[inline]
fn read_le_u32(buf: &[u8], off: usize) -> Result<u32, String> {
    let b: [u8; 4] = buf
        .get(off..off + 4)
        .ok_or_else(|| format!("out-of-bounds u32 read at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u32::from_le_bytes(b))
}

#[inline]
fn read_le_u64(buf: &[u8], off: usize) -> Result<u64, String> {
    let b: [u8; 8] = buf
        .get(off..off + 8)
        .ok_or_else(|| format!("out-of-bounds u64 read at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u64::from_le_bytes(b))
}

#[inline]
fn write_le_u16(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn write_le_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn align_up_u32(v: u32, align: u32) -> u32 {
    if align <= 1 {
        return v;
    }
    let mask = align - 1;
    (v + mask) & !mask
}

#[inline]
fn align_up_usize(v: usize, align: usize) -> usize {
    if align <= 1 {
        return v;
    }
    let mask = align - 1;
    (v + mask) & !mask
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    wz_runtime::fnv1a64(bytes)
}

fn file_source_stamp(path: &Path) -> Option<String> {
    let meta = fs::metadata(path).ok()?;
    let mtime_nanos = meta
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_nanos();
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Some(format!(
            "{}:{}:{}:{}",
            meta.dev(),
            meta.ino(),
            meta.len(),
            mtime_nanos
        ))
    }
    #[cfg(not(unix))]
    {
        Some(format!("{}:{}", meta.len(), mtime_nanos))
    }
}

fn write_atomic(dest: &Path, payload: &[u8]) -> std::io::Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

    if let Some(dir) = dest.parent()
        && !dir.as_os_str().is_empty()
    {
        let _ = fs::create_dir_all(dir);
    }
    let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut staged = dest.as_os_str().to_os_string();
    staged.push(format!(".wzstage-{}-{seq}", std::process::id()));
    let staged_path = std::path::PathBuf::from(staged);
    if let Err(err) = fs::write(&staged_path, payload) {
        let _ = fs::remove_file(&staged_path);
        return Err(err);
    }
    match fs::rename(&staged_path, dest) {
        Ok(()) => Ok(()),
        Err(err) => {
            let _ = fs::remove_file(&staged_path);
            Err(err)
        }
    }
}

// ---------------------------------------------------------------------------
// PE32+ Header & Section Table Representation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct PeSection {
    pub(crate) name: [u8; 8],
    pub(crate) virtual_size: u32,
    pub(crate) virtual_address: u32,
    pub(crate) size_of_raw_data: u32,
    pub(crate) pointer_to_raw_data: u32,
    _characteristics: u32,
}

impl PeSection {
    fn name_str(&self) -> &str {
        let end = self.name.iter().position(|&b| b == 0).unwrap_or(8);
        std::str::from_utf8(&self.name[..end]).unwrap_or("")
    }

    fn rva_to_file_off(&self, rva: u32) -> Option<usize> {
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

#[derive(Debug, Clone)]
pub(crate) struct PeInfo {
    file_hdr_off: usize,
    opt_hdr_off: usize,
    sec_table_off: usize,
    data_dir_off: usize,
    num_data_dirs: usize,
    num_sections: u16,
    pub(crate) image_base: u64,
    section_alignment: u32,
    file_alignment: u32,
    size_of_headers: u32,
    dll_characteristics: u16,
    security_size: u32,
    exception_rva: u32,
    exception_size: u32,
    basereloc_rva: u32,
    basereloc_size: u32,
    debug_rva: u32,
    debug_size: u32,
    sections: Vec<PeSection>,
}

impl PeInfo {
    pub(crate) fn parse(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 0x40 || &buf[0..2] != b"MZ" {
            return Err("not a PE executable (missing MZ signature)".into());
        }
        let pe_off = read_le_u32(buf, 0x3c)? as usize;
        if pe_off + 24 > buf.len() || &buf[pe_off..pe_off + 4] != b"PE\0\0" {
            return Err("invalid PE signature".into());
        }
        let file_hdr_off = pe_off + 4;
        let machine = read_le_u16(buf, file_hdr_off)?;
        if machine != pe::IMAGE_FILE_MACHINE_AMD64 {
            return Err(format!("not AMD64 PE (machine {machine:#x})"));
        }
        let num_sections = read_le_u16(buf, file_hdr_off + 2)?;
        let size_of_opt = read_le_u16(buf, file_hdr_off + 16)? as usize;
        let opt_hdr_off = file_hdr_off + 20;
        if size_of_opt < 112 || opt_hdr_off + size_of_opt > buf.len() {
            return Err("truncated PE optional header".into());
        }
        let magic = read_le_u16(buf, opt_hdr_off)?;
        if magic != pe::IMAGE_NT_OPTIONAL_HDR64_MAGIC {
            return Err(format!("not PE32+ (optional magic {magic:#x})"));
        }
        let image_base = read_le_u64(buf, opt_hdr_off + 24)?;
        let section_alignment = read_le_u32(buf, opt_hdr_off + 32)?;
        let file_alignment = read_le_u32(buf, opt_hdr_off + 36)?;
        if !section_alignment.is_power_of_two()
            || !file_alignment.is_power_of_two()
            || file_alignment == 0
        {
            return Err("invalid PE section/file alignment".into());
        }
        let size_of_headers = read_le_u32(buf, opt_hdr_off + 60)?;
        let dll_characteristics = read_le_u16(buf, opt_hdr_off + 70)?;
        let num_data_dirs = read_le_u32(buf, opt_hdr_off + 108)? as usize;
        let data_dir_off = opt_hdr_off + 112;
        if data_dir_off + num_data_dirs.saturating_mul(8) > opt_hdr_off + size_of_opt {
            return Err("PE data directories exceed optional header".into());
        }

        let dir_entry = |idx: usize| -> Result<(u32, u32), String> {
            if idx >= num_data_dirs {
                return Ok((0, 0));
            }
            let o = data_dir_off + idx * 8;
            Ok((read_le_u32(buf, o)?, read_le_u32(buf, o + 4)?))
        };
        let (exception_rva, exception_size) = dir_entry(pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION)?;
        let (_, security_size) = dir_entry(pe::IMAGE_DIRECTORY_ENTRY_SECURITY)?;
        let (basereloc_rva, basereloc_size) = dir_entry(pe::IMAGE_DIRECTORY_ENTRY_BASERELOC)?;
        let (debug_rva, debug_size) = dir_entry(pe::IMAGE_DIRECTORY_ENTRY_DEBUG)?;

        let sec_table_off = opt_hdr_off + size_of_opt;
        let table_end = sec_table_off + (num_sections as usize) * 40;
        if table_end > buf.len() {
            return Err("PE section table exceeds file size".into());
        }
        let mut sections = Vec::with_capacity(num_sections as usize);
        for i in 0..(num_sections as usize) {
            let o = sec_table_off + i * 40;
            let mut name = [0u8; 8];
            name.copy_from_slice(&buf[o..o + 8]);
            sections.push(PeSection {
                name,
                virtual_size: read_le_u32(buf, o + 8)?,
                virtual_address: read_le_u32(buf, o + 12)?,
                size_of_raw_data: read_le_u32(buf, o + 16)?,
                pointer_to_raw_data: read_le_u32(buf, o + 20)?,
                _characteristics: read_le_u32(buf, o + 36)?,
            });
        }
        Ok(Self {
            file_hdr_off,
            opt_hdr_off,
            sec_table_off,
            data_dir_off,
            num_data_dirs,
            num_sections,
            image_base,
            section_alignment,
            file_alignment,
            size_of_headers,
            dll_characteristics,
            security_size,
            exception_rva,
            exception_size,
            basereloc_rva,
            basereloc_size,
            debug_rva,
            debug_size,
            sections,
        })
    }

    pub(crate) fn find_section(&self, name: &[u8; 8]) -> Option<&PeSection> {
        self.sections.iter().find(|s| &s.name == name)
    }

    fn text_section(&self) -> Option<&PeSection> {
        self.sections.iter().find(|s| s.name_str() == ".text")
    }

    fn rva_to_file_off(&self, rva: u32) -> Option<usize> {
        self.sections.iter().find_map(|s| s.rva_to_file_off(rva))
    }

    fn section_containing_rva(&self, rva: u32) -> Option<&PeSection> {
        self.sections.iter().find(|s| {
            let span = s.virtual_size.max(s.size_of_raw_data);
            rva >= s.virtual_address && rva < s.virtual_address.saturating_add(span)
        })
    }
}

// ---------------------------------------------------------------------------
// MSVC / lld-link `/MAP` Parser + Compact `WZPESYM1` Binary Symbol Index
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct MapSymbol {
    name: String,
    rva: u32,
}

/// Parse an MSVC `link.exe` / `lld-link` `/MAP` file into `(preferred_base, symbols)`.
fn parse_msvc_map(text: &str, fallback_base: u64) -> Result<(u64, Vec<MapSymbol>), String> {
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
        symbols.push(MapSymbol {
            name: name.to_string(),
            rva,
        });
    }

    if symbols.is_empty() {
        return Err("no symbols parsed from /MAP file".into());
    }
    Ok((preferred_base, symbols))
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct SymLookup {
    pub(crate) rva: u32,
    pub(crate) slot_size: u32,
    flags: u16,
}

impl SymLookup {
    pub(crate) fn in_text(self) -> bool {
        (self.flags & SYM_FLAG_IN_TEXT) != 0
    }

    pub(crate) fn aliased_text(self) -> bool {
        (self.flags & SYM_FLAG_ALIASED_TEXT) != 0
    }
}

/// Write a self-contained sorted-by-hash `WZPESYM1` symbol index from `symbols`.
fn write_pe_symbol_index(
    pe: &PeInfo,
    symbols: &[MapSymbol],
    symidx_path: &Path,
) -> Result<(), String> {
    let text = pe
        .text_section()
        .ok_or_else(|| "PE binary has no .text section".to_string())?;
    let text_start = text.virtual_address;
    let text_end = text_start.saturating_add(text.virtual_size.max(text.size_of_raw_data));

    // Collect all distinct (name, rva) pairs first so duplicate-named static symbols at
    // different `.text` RVAs still bound preceding `.text` slot sizes and mark aliases,
    // then exclude ambiguous multi-RVA names from the lookup index (fail closed).
    enum NameRva {
        Unique(u32),
        Ambiguous,
    }
    let mut distinct_pairs: HashSet<(&str, u32)> = HashSet::with_capacity(symbols.len());
    let mut by_name: HashMap<&str, NameRva> = HashMap::with_capacity(symbols.len());
    for s in symbols {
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

    let mut strtab: Vec<u8> = Vec::with_capacity(by_name.len() * 48);
    let mut entries: Vec<RawEntry> = Vec::with_capacity(by_name.len());

    for (name, slot) in by_name {
        let NameRva::Unique(rva) = slot else { continue };
        let nb = name.as_bytes();
        let Ok(str_len) = u16::try_from(nb.len()) else {
            continue;
        };
        let Ok(str_off) = u32::try_from(strtab.len()) else {
            break;
        };
        strtab.extend_from_slice(nb);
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
        entries.push(RawEntry {
            hash: fnv1a_64(nb),
            str_off,
            str_len,
            flags,
            rva,
            slot_size,
        });
    }

    entries.sort_unstable_by_key(|e| e.hash);
    let count = u32::try_from(entries.len()).map_err(|_| "symbol table too large".to_string())?;
    let strtab_off = (PE_SYMIDX_HEADER_LEN + entries.len() * PE_SYMIDX_ENTRY_LEN) as u64;

    let mut out = Vec::with_capacity(strtab_off as usize + strtab.len());
    out.extend_from_slice(PE_SYMIDX_MAGIC);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&pe.image_base.to_le_bytes());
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

#[cfg(windows)]
fn read_exact_at(file: &fs::File, mut offset: u64, mut buf: &mut [u8]) -> bool {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) | Err(_) => return false,
            Ok(n) => {
                offset += n as u64;
                buf = &mut buf[n..];
            }
        }
    }
    true
}

#[cfg(unix)]
fn read_exact_at(file: &fs::File, mut offset: u64, mut buf: &mut [u8]) -> bool {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        match file.read_at(buf, offset) {
            Ok(0) | Err(_) => return false,
            Ok(n) => {
                offset += n as u64;
                buf = &mut buf[n..];
            }
        }
    }
    true
}

/// Self-contained O(K log N) symbol lookup table backed by positional reads on a `WZPESYM1` file.
pub struct PeBaseBinarySymbols {
    file: fs::File,
    file_len: u64,
    count: usize,
    strtab_off: u64,
}

impl PeBaseBinarySymbols {
    pub fn open(symidx_path: &Path) -> Option<Self> {
        let file = fs::File::open(symidx_path).ok()?;
        let file_len = file.metadata().ok()?.len();
        if file_len < PE_SYMIDX_HEADER_LEN as u64 {
            return None;
        }
        let mut hdr = [0u8; PE_SYMIDX_HEADER_LEN];
        if !read_exact_at(&file, 0, &mut hdr) || &hdr[0..8] != PE_SYMIDX_MAGIC {
            return None;
        }
        let version = u32::from_le_bytes(hdr[8..12].try_into().ok()?);
        let count = u32::from_le_bytes(hdr[12..16].try_into().ok()?) as usize;
        let strtab_off = u64::from_le_bytes(hdr[24..32].try_into().ok()?);
        let expected_strtab = (PE_SYMIDX_HEADER_LEN as u64)
            .checked_add((count as u64).checked_mul(PE_SYMIDX_ENTRY_LEN as u64)?)?;
        if version != 1 || strtab_off != expected_strtab || strtab_off > file_len {
            return None;
        }
        Some(Self {
            file,
            file_len,
            count,
            strtab_off,
        })
    }

    fn read_entry(&self, idx: usize) -> Option<[u8; PE_SYMIDX_ENTRY_LEN]> {
        let off = (PE_SYMIDX_HEADER_LEN as u64) + (idx as u64) * (PE_SYMIDX_ENTRY_LEN as u64);
        let mut rec = [0u8; PE_SYMIDX_ENTRY_LEN];
        read_exact_at(&self.file, off, &mut rec).then_some(rec)
    }

    pub(crate) fn lookup_bytes(&self, sym_bytes: &[u8]) -> Option<SymLookup> {
        let target_h = fnv1a_64(sym_bytes);
        let mut lo = 0usize;
        let mut hi = self.count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let rec = self.read_entry(mid)?;
            let h = u64::from_le_bytes(rec[0..8].try_into().unwrap());
            if h < target_h {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let mut name_buf = Vec::new();
        let mut i = lo;
        while i < self.count {
            let rec = self.read_entry(i)?;
            let h = u64::from_le_bytes(rec[0..8].try_into().unwrap());
            if h != target_h {
                break;
            }
            let s_off = u32::from_le_bytes(rec[8..12].try_into().unwrap()) as u64;
            let s_len = u16::from_le_bytes(rec[12..14].try_into().unwrap()) as usize;
            if s_len == sym_bytes.len() {
                let abs_off = self.strtab_off.checked_add(s_off)?;
                if abs_off.checked_add(s_len as u64)? <= self.file_len {
                    name_buf.resize(s_len, 0);
                    if read_exact_at(&self.file, abs_off, &mut name_buf) && name_buf == sym_bytes {
                        let flags = u16::from_le_bytes(rec[14..16].try_into().unwrap());
                        let rva = u32::from_le_bytes(rec[16..20].try_into().unwrap());
                        let slot_size = u32::from_le_bytes(rec[20..24].try_into().unwrap());
                        return Some(SymLookup {
                            rva,
                            slot_size,
                            flags,
                        });
                    }
                }
            }
            i += 1;
        }
        None
    }

    /// Return indices into `names` whose symbols exist in this PE executable.
    pub fn present_indices(&self, names: &[&[u8]]) -> FxHashSet<usize> {
        let mut present = FxHashSet::default();
        for (idx, &sym) in names.iter().enumerate() {
            if self.lookup_bytes(sym).is_some() {
                present.insert(idx);
            }
        }
        present
    }
}

// ---------------------------------------------------------------------------
// Base Binary Preparation (`.wztxt`, `.wzdat`, `.wzrel` + `.prepared.symidx`)
// ---------------------------------------------------------------------------

fn encode_section_header(
    name: [u8; 8],
    virtual_size: u32,
    virtual_address: u32,
    size_of_raw_data: u32,
    pointer_to_raw_data: u32,
    characteristics: u32,
) -> [u8; 40] {
    let mut hdr = [0u8; 40];
    hdr[0..8].copy_from_slice(&name);
    write_le_u32(&mut hdr, 8, virtual_size);
    write_le_u32(&mut hdr, 12, virtual_address);
    write_le_u32(&mut hdr, 16, size_of_raw_data);
    write_le_u32(&mut hdr, 20, pointer_to_raw_data);
    write_le_u32(&mut hdr, 36, characteristics);
    hdr
}

/// Prepare a patchable PE64 base binary (`dst_prepared`) along with its
/// `.prepared.symidx` symbol index and `.prepared.src` stamp from a freshly
/// linked executable (`src_exe`) and its linker `/MAP` file (`map_path`).
pub fn prepare_patchable_pe_base(
    src_exe: &Path,
    map_path: &Path,
    dst_prepared: &Path,
) -> Result<bool, PatchError> {
    let Some(stamp_before) = file_source_stamp(src_exe) else {
        return Ok(false);
    };
    let Ok(map_text) = fs::read_to_string(map_path) else {
        return Ok(false);
    };
    let mut buf =
        fs::read(src_exe).map_err(|e| PatchError::io(format!("read {}", src_exe.display()), e))?;
    let Ok(pe) = PeInfo::parse(&buf) else {
        return Ok(false);
    };
    if pe.security_size != 0 || pe.text_section().is_none() {
        return Ok(false);
    }

    let Ok((preferred_base, symbols)) = parse_msvc_map(&map_text, pe.image_base) else {
        return Ok(false);
    };
    if preferred_base != pe.image_base {
        return Ok(false);
    }

    // Extract original `.reloc` and `.pdata` bytes before mutating headers so
    // `.wzrel` and `.wzpda` hold contiguous copies followed by slack.
    let orig_reloc_bytes: Vec<u8> = if pe.basereloc_size > 0 && pe.basereloc_rva > 0 {
        let Some(off) = pe.rva_to_file_off(pe.basereloc_rva) else {
            return Ok(false);
        };
        let end = off.saturating_add(pe.basereloc_size as usize);
        if end > buf.len() {
            return Ok(false);
        }
        buf[off..end].to_vec()
    } else {
        Vec::new()
    };
    let orig_pdata_bytes: Vec<u8> = if pe.exception_size > 0 && pe.exception_rva > 0 {
        if !pe.exception_size.is_multiple_of(12) {
            return Ok(false);
        }
        let Some(off) = pe.rva_to_file_off(pe.exception_rva) else {
            return Ok(false);
        };
        let end = off.saturating_add(pe.exception_size as usize);
        if end > buf.len() {
            return Ok(false);
        }
        buf[off..end].to_vec()
    } else {
        Vec::new()
    };

    // Reserve room for 4 new 40-byte section headers (160 bytes) before the first section.
    let need_hdr_bytes = 4 * 40usize;
    let sec_table_end = pe.sec_table_off + (pe.num_sections as usize) * 40;
    let first_raw = pe
        .sections
        .iter()
        .filter(|s| s.pointer_to_raw_data > 0)
        .map(|s| s.pointer_to_raw_data as usize)
        .min()
        .unwrap_or(pe.size_of_headers as usize);
    let slack = first_raw.saturating_sub(sec_table_end);
    if slack < need_hdr_bytes {
        let shift = align_up_usize(need_hdr_bytes - slack, pe.file_alignment as usize);
        let shift_u32 = u32::try_from(shift).map_err(|_| PatchError::format("PE shift overflow"))?;
        let mut shifted = Vec::with_capacity(buf.len() + shift);
        shifted.extend_from_slice(&buf[..first_raw]);
        shifted.resize(first_raw + shift, 0);
        shifted.extend_from_slice(&buf[first_raw..]);
        buf = shifted;

        // Update SizeOfHeaders and every section's PointerToRawData.
        let new_hdr_sz = align_up_u32((sec_table_end + need_hdr_bytes) as u32, pe.file_alignment)
            .max(pe.size_of_headers + shift_u32);
        write_le_u32(&mut buf, pe.opt_hdr_off + 60, new_hdr_sz);
        for i in 0..(pe.num_sections as usize) {
            let off = pe.sec_table_off + i * 40;
            let raw = read_le_u32(&buf, off + 20).map_err(PatchError::format)?;
            if raw > 0 {
                write_le_u32(&mut buf, off + 20, raw + shift_u32);
            }
        }
        // Adjust IMAGE_DEBUG_DIRECTORY.PointerToRawData entries if present.
        if pe.debug_rva > 0
            && pe.debug_size >= 28
            && let Some(dbg_off) = pe.rva_to_file_off(pe.debug_rva)
        {
            let dbg_off = dbg_off + shift;
            let count = (pe.debug_size as usize) / 28;
            for i in 0..count {
                let entry_off = dbg_off + i * 28;
                if entry_off + 28 <= buf.len() {
                    let raw_ptr =
                        read_le_u32(&buf, entry_off + 24).map_err(PatchError::format)?;
                    if raw_ptr > 0 {
                        write_le_u32(&mut buf, entry_off + 24, raw_ptr + shift_u32);
                    }
                }
            }
        }
    }

    // Re-parse after any header shift.
    let pe = PeInfo::parse(&buf).map_err(PatchError::format)?;
    let max_rva_end = pe
        .sections
        .iter()
        .map(|s| {
            s.virtual_address
                .saturating_add(s.virtual_size.max(s.size_of_raw_data))
        })
        .max()
        .unwrap_or(pe.section_alignment);
    let wztxt_rva = align_up_u32(max_rva_end, pe.section_alignment);
    let wztxt_size = PE_PATCH_TEXT_SIZE as u32;
    let wzdat_rva = align_up_u32(wztxt_rva + wztxt_size, pe.section_alignment);
    let wzdat_size = PE_PATCH_DATA_SIZE as u32;
    let wzrel_rva = align_up_u32(wzdat_rva + wzdat_size, pe.section_alignment);
    let wzrel_size = align_up_u32(
        (orig_reloc_bytes.len() + PE_PATCH_RELOC_SLACK) as u32,
        pe.file_alignment,
    );
    let wzpda_rva = align_up_u32(wzrel_rva + wzrel_size, pe.section_alignment);
    let wzpda_size = align_up_u32(
        (orig_pdata_bytes.len() + PE_PATCH_PDATA_SLACK) as u32,
        pe.file_alignment,
    );

    let padded_len = align_up_usize(buf.len(), pe.file_alignment as usize);
    buf.resize(padded_len, 0);

    let wztxt_raw = u32::try_from(buf.len()).map_err(|_| PatchError::format("PE too large"))?;
    buf.resize(buf.len() + PE_PATCH_TEXT_SIZE, 0xCC); // int3 padding in executable slack

    let wzdat_raw = u32::try_from(buf.len()).map_err(|_| PatchError::format("PE too large"))?;
    buf.resize(buf.len() + PE_PATCH_DATA_SIZE, 0);

    let wzrel_raw = u32::try_from(buf.len()).map_err(|_| PatchError::format("PE too large"))?;
    buf.extend_from_slice(&orig_reloc_bytes);
    buf.resize(wzrel_raw as usize + wzrel_size as usize, 0);

    let wzpda_raw = u32::try_from(buf.len()).map_err(|_| PatchError::format("PE too large"))?;
    buf.extend_from_slice(&orig_pdata_bytes);
    buf.resize(wzpda_raw as usize + wzpda_size as usize, 0);

    let new_hdrs = [
        encode_section_header(
            WZTXT_NAME,
            wztxt_size,
            wztxt_rva,
            wztxt_size,
            wztxt_raw,
            IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
        ),
        encode_section_header(
            WZDAT_NAME,
            wzdat_size,
            wzdat_rva,
            wzdat_size,
            wzdat_raw,
            IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
        ),
        encode_section_header(
            WZREL_NAME,
            wzrel_size,
            wzrel_rva,
            wzrel_size,
            wzrel_raw,
            IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_DISCARDABLE,
        ),
        encode_section_header(
            WZPDA_NAME,
            wzpda_size,
            wzpda_rva,
            wzpda_size,
            wzpda_raw,
            IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ,
        ),
    ];

    let append_hdr_off = pe.sec_table_off + (pe.num_sections as usize) * 40;
    for (idx, hdr) in new_hdrs.iter().enumerate() {
        let o = append_hdr_off + idx * 40;
        buf[o..o + 40].copy_from_slice(hdr);
    }

    let new_num_sections = pe.num_sections + 4;
    let new_size_of_image = align_up_u32(wzpda_rva + wzpda_size, pe.section_alignment);
    write_le_u16(&mut buf, pe.file_hdr_off + 2, new_num_sections);
    write_le_u32(&mut buf, pe.opt_hdr_off + 56, new_size_of_image);
    write_le_u32(&mut buf, pe.opt_hdr_off + 64, 0); // CheckSum = 0 (valid for user-mode EXEs)

    let symidx_path = dst_prepared.with_extension("prepared.symidx");
    write_pe_symbol_index(&pe, &symbols, &symidx_path).map_err(PatchError::new)?;
    write_atomic(dst_prepared, &buf)
        .map_err(|e| PatchError::io(format!("write {}", dst_prepared.display()), e))?;

    // Guard against concurrent full link overwriting `src_exe` during background prep.
    if file_source_stamp(src_exe).as_deref() != Some(stamp_before.as_str()) {
        let _ = fs::remove_file(dst_prepared);
        let _ = fs::remove_file(&symidx_path);
        return Ok(false);
    }
    let stamp_path = dst_prepared.with_extension("prepared.src");
    let _ = write_atomic(&stamp_path, format!("{stamp_before}\n").as_bytes());
    Ok(true)
}

// ---------------------------------------------------------------------------
// Delta COFF `.obj` Placement, Relocation & Sparse In-Place PE Patching
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TargetBucket {
    Text,
    Data,
    Xdata,
    Pdata,
}

struct PlacedSection {
    obj_idx: usize,
    sec_idx: object::SectionIndex,
    bucket: TargetBucket,
    offset_in_bucket: usize,
    rva: u32,
    len: usize,
}

fn is_standard_section(name: &str, prefix: &str) -> bool {
    name == prefix || name.strip_prefix(prefix).is_some_and(|rest| rest.starts_with('$'))
}

fn classify_coff_section(
    sec: &object::read::coff::CoffSection<'_, '_>,
) -> Result<Option<TargetBucket>, String> {
    let name = sec.name().unwrap_or("");
    let raw_len = sec.data().map_or(0, <[u8]>::len);
    let sec_len = (sec.size() as usize).max(raw_len);
    // Skip metadata/linker-directive sections that do not carry executable or data bytes.
    if name.starts_with(".debug")
        || name.starts_with(".drectve")
        || name.starts_with(".llvm")
        || name.starts_with(".chks64")
        || name == ".sxdata"
    {
        return Ok(None);
    }
    if name.starts_with(".tls")
        || sec.kind() == SectionKind::Tls
        || sec.kind() == SectionKind::UninitializedTls
    {
        return Err(format!("delta object defines TLS section `{name}`"));
    }
    if is_standard_section(name, ".pdata") {
        return Ok((sec_len > 0).then_some(TargetBucket::Pdata));
    }
    if is_standard_section(name, ".xdata") {
        return Ok((sec_len > 0).then_some(TargetBucket::Xdata));
    }
    if is_standard_section(name, ".data")
        || is_standard_section(name, ".bss")
        || matches!(
            sec.kind(),
            SectionKind::Data | SectionKind::UninitializedData
        )
    {
        if sec_len > 0 {
            return Err(format!(
                "delta object defines mutable data/bss section `{name}`"
            ));
        }
        return Ok(None);
    }
    if is_standard_section(name, ".text") {
        return Ok(Some(TargetBucket::Text));
    }
    if is_standard_section(name, ".rdata") || is_standard_section(name, ".rodata") {
        return Ok(Some(TargetBucket::Data));
    }
    if sec_len > 0 {
        return Err(format!("delta object defines unsupported section `{name}`"));
    }
    Ok(None)
}

fn encode_dir64_base_relocs(rvas: &[u32]) -> Vec<u8> {
    if rvas.is_empty() {
        return Vec::new();
    }
    let mut sorted = rvas.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut pages: BTreeMap<u32, Vec<u16>> = BTreeMap::new();
    for rva in sorted {
        let page = rva & !0xFFF;
        let off = (rva & 0xFFF) as u16;
        pages
            .entry(page)
            .or_default()
            .push((IMAGE_REL_BASED_DIR64 << 12) | off);
    }
    let mut out = Vec::new();
    for (page_rva, mut entries) in pages {
        if !entries.len().is_multiple_of(2) {
            entries.push(0); // IMAGE_REL_BASED_ABSOLUTE padding to 4-byte boundary
        }
        let block_size = (8 + entries.len() * 2) as u32;
        out.extend_from_slice(&page_rva.to_le_bytes());
        out.extend_from_slice(&block_size.to_le_bytes());
        for e in entries {
            out.extend_from_slice(&e.to_le_bytes());
        }
    }
    out
}

/// Options controlling PE32+ x86-64 trampoline patching.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PePatchOptions {
    /// When `true`, emit 14-byte indirect absolute trampolines
    /// (`FF 25 00 00 00 00 <u64 target_va>`, with an `IMAGE_REL_BASED_DIR64`
    /// base relocation for ASLR safety) even when the displacement fits in
    /// signed 32 bits. Requires `slot_size >= 14`.
    pub wide_trampolines: bool,
}

/// Encoded x86-64 PE32+ entry trampoline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeTrampoline {
    /// Machine-code bytes (`5B` `E9 rel32` or `14B` `FF 25 00 00 00 00 <u64 target_va>`).
    pub bytes: Vec<u8>,
    /// RVA of the embedded 8-byte absolute VA slot (`from_rva + 6`) when a
    /// 14-byte wide trampoline is emitted; requires `IMAGE_REL_BASED_DIR64`
    /// when `IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE` is set.
    pub dir64_reloc_rva: Option<u32>,
}

/// Encode a PE32+ x86-64 entry trampoline from `from_rva` to `to_rva`:
/// - 5-byte `E9 rel32` when `!force_wide` and displacement fits in `i32` (`slot_size >= 5`).
/// - 14-byte `FF 25 00 00 00 00 <u64 (image_base + to_rva)>` when `force_wide` is set
///   or displacement exceeds ±2 GiB (`slot_size >= 14`), returning `dir64_reloc_rva = Some(from_rva + 6)`
///   for ASLR (`DYNAMIC_BASE`) safety.
pub fn encode_pe_x86_64_trampoline(
    image_base: u64,
    from_rva: u32,
    to_rva: u32,
    slot_size: u32,
    force_wide: bool,
) -> Result<PeTrampoline, String> {
    let disp = (to_rva as i64) - ((from_rva as i64) + 5);
    if !force_wide && let Ok(disp32) = i32::try_from(disp) {
        if slot_size < 5 {
            return Err(format!(
                "slot too small for 5-byte trampoline ({slot_size}B)"
            ));
        }
        let mut jmp = vec![0xE9u8, 0, 0, 0, 0];
        jmp[1..5].copy_from_slice(&disp32.to_le_bytes());
        return Ok(PeTrampoline {
            bytes: jmp,
            dir64_reloc_rva: None,
        });
    }
    if slot_size < 14 {
        return Err(format!(
            "slot too small for 14-byte wide trampoline ({slot_size}B)"
        ));
    }
    let target_va = image_base
        .checked_add(to_rva as u64)
        .ok_or_else(|| "PE wide trampoline target VA overflow".to_string())?;
    let slot_rva = from_rva
        .checked_add(6)
        .ok_or_else(|| "PE wide trampoline DIR64 relocation RVA overflow".to_string())?;
    let mut bytes = Vec::with_capacity(14);
    bytes.extend_from_slice(&[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
    bytes.extend_from_slice(&target_va.to_le_bytes());
    Ok(PeTrampoline {
        bytes,
        dir64_reloc_rva: Some(slot_rva),
    })
}

/// Patch a prepared PE64 executable (`exe_path`) in-place with one or more
/// COFF x86-64 delta `.obj` files (`obj_paths`), redirecting `required_roots`
/// via 5-byte `E9 rel32` (or 14-byte wide ASLR-relocated when displacement
/// exceeds ±2 GiB) trampolines into `.wztxt`.
pub fn patch_pe_amd64_with_roots(
    exe_path: &Path,
    obj_paths: &[&Path],
    required_roots: &[&str],
    symidx_path: &Path,
) -> Result<PatchOutcome, PatchError> {
    patch_pe_amd64_with_options(
        exe_path,
        obj_paths,
        required_roots,
        symidx_path,
        PePatchOptions::default(),
    )
}

/// Variant of [`patch_pe_amd64_with_roots`] with explicit [`PePatchOptions`]
/// (e.g., forced 14-byte wide indirect trampolines with DIR64 ASLR relocations).
pub fn patch_pe_amd64_with_options(
    exe_path: &Path,
    obj_paths: &[&Path],
    required_roots: &[&str],
    symidx_path: &Path,
    options: PePatchOptions,
) -> Result<PatchOutcome, PatchError> {
    if obj_paths.is_empty() {
        return Ok(PatchOutcome::Fallback("no delta objects provided".into()));
    }
    let Some(symidx) = PeBaseBinarySymbols::open(symidx_path) else {
        return Ok(PatchOutcome::Fallback(format!(
            "missing or invalid PE symbol index {}",
            symidx_path.display()
        )));
    };

    // Read only the PE headers (first 64 KiB) to parse sections & directories in <0.1ms.
    let mut exe_file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(exe_path)
        .map_err(|e| PatchError::io(format!("open {}", exe_path.display()), e))?;
    let file_len = exe_file
        .metadata()
        .map_err(|e| PatchError::io(format!("stat {}", exe_path.display()), e))?
        .len() as usize;
    let hdr_len = file_len.min(64 * 1024);
    let mut hdr_buf = vec![0u8; hdr_len];
    exe_file
        .read_exact(&mut hdr_buf)
        .map_err(|e| PatchError::io(format!("read PE headers {}", exe_path.display()), e))?;

    let pe = match PeInfo::parse(&hdr_buf) {
        Ok(p) => p,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };
    if pe.security_size != 0 {
        return Ok(PatchOutcome::Fallback(
            "Authenticode-signed PE cannot be patched in place".into(),
        ));
    }
    let Some(text_sec) = pe.text_section().cloned() else {
        return Ok(PatchOutcome::Fallback("PE has no .text section".into()));
    };
    let (Some(wztxt), Some(wzdat), Some(wzrel), Some(wzpda)) = (
        pe.find_section(&WZTXT_NAME).cloned(),
        pe.find_section(&WZDAT_NAME).cloned(),
        pe.find_section(&WZREL_NAME).cloned(),
        pe.find_section(&WZPDA_NAME).cloned(),
    ) else {
        return Ok(PatchOutcome::Fallback(
            "PE is not prepared with .wztxt/.wzdat/.wzrel/.wzpda".into(),
        ));
    };

    // Read all delta COFF objects into memory.
    let mut obj_buffers: Vec<Vec<u8>> = Vec::with_capacity(obj_paths.len());
    for p in obj_paths {
        let bytes = fs::read(p)
            .map_err(|e| PatchError::io(format!("read delta object {}", p.display()), e))?;
        obj_buffers.push(bytes);
    }

    let mut coffs: Vec<CoffFile<'_>> = Vec::with_capacity(obj_buffers.len());
    for (idx, bytes) in obj_buffers.iter().enumerate() {
        let cf = match CoffFile::parse(bytes.as_slice()) {
            Ok(c) => c,
            Err(e) => {
                return Ok(PatchOutcome::Fallback(format!(
                    "invalid COFF obj #{idx}: {e}"
                )));
            }
        };
        if cf.architecture() != object::Architecture::X86_64 {
            return Ok(PatchOutcome::Fallback("COFF object is not x86_64".into()));
        }
        coffs.push(cf);
    }

    // Phase 1: Place all code/rdata/xdata/pdata sections from every delta object.
    let mut text_buf: Vec<u8> = Vec::new();
    let mut data_buf: Vec<u8> = Vec::new();
    let mut pdata_buf: Vec<u8> = Vec::new();
    let mut placed_sections: Vec<PlacedSection> = Vec::new();
    let mut section_rvas: FxHashMap<(usize, object::SectionIndex), (TargetBucket, usize, u32)> =
        FxHashMap::default();

    for (obj_idx, cf) in coffs.iter().enumerate() {
        for sec in cf.sections() {
            let bucket = match classify_coff_section(&sec) {
                Ok(Some(b)) => b,
                Ok(None) => continue,
                Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
            };
            let align = match bucket {
                TargetBucket::Text => (sec.align() as usize).clamp(16, 4096),
                TargetBucket::Data => (sec.align() as usize).clamp(1, 4096),
                TargetBucket::Xdata => (sec.align() as usize).clamp(4, 4096),
                TargetBucket::Pdata => 4,
            };
            let raw_data = sec.data().unwrap_or(&[]);
            let sec_len = (sec.size() as usize).max(raw_data.len());
            if sec_len == 0 {
                continue;
            }
            let (offset_in_bucket, rva) = match bucket {
                TargetBucket::Text => {
                    let off = align_up_usize(text_buf.len(), align);
                    if off + sec_len > wztxt.size_of_raw_data as usize {
                        return Ok(PatchOutcome::Fallback(
                            "delta code exceeds .wztxt slack".into(),
                        ));
                    }
                    text_buf.resize(off, 0xCC);
                    text_buf.extend_from_slice(raw_data);
                    if sec_len > raw_data.len() {
                        text_buf.resize(off + sec_len, 0xCC);
                    }
                    (off, wztxt.virtual_address + off as u32)
                }
                TargetBucket::Data | TargetBucket::Xdata => {
                    let off = align_up_usize(data_buf.len(), align);
                    if off + sec_len > wzdat.size_of_raw_data as usize {
                        return Ok(PatchOutcome::Fallback(
                            "delta data exceeds .wzdat slack".into(),
                        ));
                    }
                    data_buf.resize(off, 0);
                    data_buf.extend_from_slice(raw_data);
                    if sec_len > raw_data.len() {
                        data_buf.resize(off + sec_len, 0);
                    }
                    (off, wzdat.virtual_address + off as u32)
                }
                TargetBucket::Pdata => {
                    if !sec_len.is_multiple_of(12) {
                        return Ok(PatchOutcome::Fallback(format!(
                            "delta .pdata section size ({sec_len}) is not a multiple of 12"
                        )));
                    }
                    let off = pdata_buf.len();
                    pdata_buf.extend_from_slice(raw_data);
                    if sec_len > raw_data.len() {
                        pdata_buf.resize(off + sec_len, 0);
                    }
                    (
                        off,
                        wzpda
                            .virtual_address
                            .wrapping_add(pe.exception_size)
                            .wrapping_add(off as u32),
                    )
                }
            };
            placed_sections.push(PlacedSection {
                obj_idx,
                sec_idx: sec.index(),
                bucket,
                offset_in_bucket,
                rva,
                len: sec_len,
            });
            section_rvas.insert((obj_idx, sec.index()), (bucket, offset_in_bucket, rva));
        }
    }

    // Phase 2: Index defined symbols (per-object local + cross-object global).
    let mut local_sym_rvas: FxHashMap<(usize, object::SymbolIndex), u32> = FxHashMap::default();
    let mut global_def_rvas: FxHashMap<String, (u32, TargetBucket)> = FxHashMap::default();
    let mut external_code_defs: Vec<(String, u32)> = Vec::new();

    for (obj_idx, cf) in coffs.iter().enumerate() {
        for sym in cf.symbols() {
            let Some(sec_idx) = sym.section_index() else {
                continue;
            };
            let Some(&(bucket, _, sec_rva)) = section_rvas.get(&(obj_idx, sec_idx)) else {
                continue;
            };
            let sym_rva = sec_rva.wrapping_add(sym.address() as u32);
            local_sym_rvas.insert((obj_idx, sym.index()), sym_rva);
            if let Ok(name) = sym.name()
                && !name.is_empty()
                && sym.kind() != SymbolKind::Section
                && sym.kind() != SymbolKind::File
                && sym.is_global()
            {
                if bucket == TargetBucket::Data && symidx.lookup_bytes(name.as_bytes()).is_some() {
                    return Ok(PatchOutcome::Fallback(format!(
                        "delta object redefines exported .rdata symbol `{name}`"
                    )));
                }
                global_def_rvas
                    .entry(name.to_string())
                    .or_insert((sym_rva, bucket));
                if bucket == TargetBucket::Text {
                    external_code_defs.push((name.to_string(), sym_rva));
                }
            }
        }
    }

    // Phase 3: Determine root functions to trampoline and verify every root exists in `.text`.
    let min_slot_size: u32 = if options.wide_trampolines { 14 } else { 5 };
    let mut roots_to_patch: Vec<(String, u32, SymLookup)> = Vec::new();
    let mut seen_roots: FxHashSet<String> = FxHashSet::default();

    for &root_name in required_roots {
        if !seen_roots.insert(root_name.to_string()) {
            continue;
        }
        let Some(&(new_rva, bucket)) = global_def_rvas.get(root_name) else {
            return Ok(PatchOutcome::Fallback(format!(
                "required root `{root_name}` not defined in delta object"
            )));
        };
        if bucket != TargetBucket::Text {
            return Ok(PatchOutcome::Fallback(format!(
                "required root `{root_name}` is not in executable section"
            )));
        }
        let Some(base_sym) = symidx.lookup_bytes(root_name.as_bytes()) else {
            return Ok(PatchOutcome::Fallback(format!(
                "required root `{root_name}` not found in base PE symbol index"
            )));
        };
        if !base_sym.in_text() {
            return Ok(PatchOutcome::Fallback(format!(
                "required root `{root_name}` is not in base .text"
            )));
        }
        if base_sym.aliased_text() {
            return Ok(PatchOutcome::Fallback(format!(
                "required root `{root_name}` shares .text RVA with another symbol"
            )));
        }
        if base_sym.slot_size < min_slot_size {
            return Ok(PatchOutcome::Fallback(format!(
                "required root `{root_name}` slot too small for {min_slot_size}-byte trampoline ({}B)",
                base_sym.slot_size
            )));
        }
        roots_to_patch.push((root_name.to_string(), new_rva, base_sym));
    }

    for (name, new_rva) in external_code_defs {
        if !seen_roots.insert(name.clone()) {
            continue;
        }
        if let Some(base_sym) = symidx.lookup_bytes(name.as_bytes())
            && base_sym.in_text()
        {
            if base_sym.aliased_text() || base_sym.slot_size < min_slot_size {
                return Ok(PatchOutcome::Fallback(format!(
                    "root `{name}` cannot be trampolined safely (aliased={}, slot={}B, need>={min_slot_size}B)",
                    base_sym.aliased_text(),
                    base_sym.slot_size
                )));
            }
            roots_to_patch.push((name, new_rva, base_sym));
        }
    }
    if roots_to_patch.is_empty() {
        return Ok(PatchOutcome::Fallback(
            "no matching base .text roots to patch".into(),
        ));
    }

    // Phase 4: Apply COFF x86-64 relocations inside `.wztxt`, `.wzdat`, and `.pdata`.
    let mut new_dir64_rvas: Vec<u32> = Vec::new();
    for placed in &placed_sections {
        let cf = &coffs[placed.obj_idx];
        let Ok(sec) = cf.section_by_index(placed.sec_idx) else {
            continue;
        };
        let target_slice = match placed.bucket {
            TargetBucket::Text => {
                &mut text_buf[placed.offset_in_bucket..placed.offset_in_bucket + placed.len]
            }
            TargetBucket::Data | TargetBucket::Xdata => {
                &mut data_buf[placed.offset_in_bucket..placed.offset_in_bucket + placed.len]
            }
            TargetBucket::Pdata => {
                &mut pdata_buf[placed.offset_in_bucket..placed.offset_in_bucket + placed.len]
            }
        };

        for (rel_off, rel) in sec.relocations() {
            let patch_off = rel_off as usize;
            let patch_rva = placed.rva.wrapping_add(rel_off as u32);

            let r_type = match rel.flags() {
                RelocationFlags::Coff { typ } => typ,
                other => {
                    return Ok(PatchOutcome::Fallback(format!(
                        "unexpected non-COFF relocation {other:?}"
                    )));
                }
            };
            if r_type == pe::IMAGE_REL_AMD64_ABSOLUTE {
                continue;
            }

            let target_sym_idx = match rel.target() {
                object::RelocationTarget::Symbol(idx) => idx,
                other => {
                    return Ok(PatchOutcome::Fallback(format!(
                        "unsupported relocation target {other:?}"
                    )));
                }
            };
            let target_rva =
                if let Some(&local_rva) = local_sym_rvas.get(&(placed.obj_idx, target_sym_idx)) {
                    local_rva
                } else {
                    let Ok(sym) = cf.symbol_by_index(target_sym_idx) else {
                        return Ok(PatchOutcome::Fallback(
                            "relocation references invalid symbol index".into(),
                        ));
                    };
                    let Ok(name) = sym.name() else {
                        return Ok(PatchOutcome::Fallback(
                            "relocation references unnamed symbol".into(),
                        ));
                    };
                    if let Some(&(rva, _)) = global_def_rvas.get(name) {
                        rva
                    } else if let Some(base_sym) = symidx.lookup_bytes(name.as_bytes()) {
                        base_sym.rva
                    } else {
                        return Ok(PatchOutcome::Fallback(format!("unresolved symbol `{name}`")));
                    }
                };

            match r_type {
                pe::IMAGE_REL_AMD64_REL32
                | pe::IMAGE_REL_AMD64_REL32_1
                | pe::IMAGE_REL_AMD64_REL32_2
                | pe::IMAGE_REL_AMD64_REL32_3
                | pe::IMAGE_REL_AMD64_REL32_4
                | pe::IMAGE_REL_AMD64_REL32_5 => {
                    if patch_off + 4 > target_slice.len() {
                        return Ok(PatchOutcome::Fallback(
                            "REL32 relocation out of section bounds".into(),
                        ));
                    }
                    let inline_addend = i32::from_le_bytes(
                        target_slice[patch_off..patch_off + 4].try_into().unwrap(),
                    ) as i64;
                    let extra = (r_type - pe::IMAGE_REL_AMD64_REL32) as i64;
                    let disp =
                        (target_rva as i64) - ((patch_rva as i64) + 4 + extra) + inline_addend;
                    let Ok(disp32) = i32::try_from(disp) else {
                        return Ok(PatchOutcome::Fallback(format!(
                            "REL32 displacement out of range: {disp}"
                        )));
                    };
                    target_slice[patch_off..patch_off + 4].copy_from_slice(&disp32.to_le_bytes());
                }
                pe::IMAGE_REL_AMD64_ADDR64 => {
                    if placed.bucket == TargetBucket::Pdata {
                        return Ok(PatchOutcome::Fallback(
                            "unexpected ADDR64 relocation in .pdata".into(),
                        ));
                    }
                    if patch_off + 8 > target_slice.len() {
                        return Ok(PatchOutcome::Fallback(
                            "ADDR64 relocation out of section bounds".into(),
                        ));
                    }
                    let inline_addend = u64::from_le_bytes(
                        target_slice[patch_off..patch_off + 8].try_into().unwrap(),
                    );
                    let va = pe
                        .image_base
                        .wrapping_add(target_rva as u64)
                        .wrapping_add(inline_addend);
                    target_slice[patch_off..patch_off + 8].copy_from_slice(&va.to_le_bytes());
                    new_dir64_rvas.push(patch_rva);
                }
                pe::IMAGE_REL_AMD64_ADDR32NB => {
                    if patch_off + 4 > target_slice.len() {
                        return Ok(PatchOutcome::Fallback(
                            "ADDR32NB relocation out of section bounds".into(),
                        ));
                    }
                    let inline_addend = i32::from_le_bytes(
                        target_slice[patch_off..patch_off + 4].try_into().unwrap(),
                    ) as i64;
                    let val = (target_rva as i64 + inline_addend) as u32;
                    target_slice[patch_off..patch_off + 4].copy_from_slice(&val.to_le_bytes());
                }
                pe::IMAGE_REL_AMD64_SECREL => {
                    if patch_off + 4 > target_slice.len() {
                        return Ok(PatchOutcome::Fallback(
                            "SECREL relocation out of section bounds".into(),
                        ));
                    }
                    let Some(owner_sec) = pe.section_containing_rva(target_rva) else {
                        return Ok(PatchOutcome::Fallback(format!(
                            "SECREL target RVA {target_rva:#x} not inside any PE section"
                        )));
                    };
                    let inline_addend = i32::from_le_bytes(
                        target_slice[patch_off..patch_off + 4].try_into().unwrap(),
                    ) as i64;
                    let secrel =
                        ((target_rva - owner_sec.virtual_address) as i64 + inline_addend) as u32;
                    target_slice[patch_off..patch_off + 4].copy_from_slice(&secrel.to_le_bytes());
                }
                other => {
                    return Ok(PatchOutcome::Fallback(format!(
                        "unsupported COFF x86-64 relocation type {other:#x}"
                    )));
                }
            }
        }
    }

    // Phase 5: Compute all entry trampolines (5B `E9 rel32` or 14B wide `FF 25 00 00 00 00 <va64>`)
    // before encoding ASLR DIR64 base relocations so wide trampolines register their 8B target slots.
    let mut trampolines: Vec<(u64, Vec<u8>)> = Vec::with_capacity(roots_to_patch.len());
    for (name, new_rva, base_sym) in &roots_to_patch {
        let Some(file_off) = text_sec.rva_to_file_off(base_sym.rva) else {
            return Ok(PatchOutcome::Fallback(format!(
                "root `{name}` RVA {:#x} outside .text raw data",
                base_sym.rva
            )));
        };
        let tramp = match encode_pe_x86_64_trampoline(
            pe.image_base,
            base_sym.rva,
            *new_rva,
            base_sym.slot_size,
            options.wide_trampolines,
        ) {
            Ok(t) => t,
            Err(reason) => return Ok(PatchOutcome::Fallback(format!("root `{name}` {reason}"))),
        };
        let rel_in_text = base_sym.rva - text_sec.virtual_address;
        if file_off
            .checked_add(tramp.bytes.len())
            .is_none_or(|end| end > file_len)
            || rel_in_text
                .checked_add(tramp.bytes.len() as u32)
                .is_none_or(|end| end > text_sec.size_of_raw_data)
        {
            return Ok(PatchOutcome::Fallback(format!(
                "root `{name}` trampoline out of .text / file bounds"
            )));
        }
        if let Some(dir64_rva) = tramp.dir64_reloc_rva {
            new_dir64_rvas.push(dir64_rva);
        }
        trampolines.push((file_off as u64, tramp.bytes));
    }

    // Phase 5b: Prepare ASLR DIR64 base-relocation extension if any ADDR64 or wide-trampoline
    // slots were emitted.
    let needs_basereloc_update = !new_dir64_rvas.is_empty()
        && (pe.dll_characteristics & IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE) != 0;
    let extra_reloc_bytes = if needs_basereloc_update {
        let encoded = encode_dir64_base_relocs(&new_dir64_rvas);
        let new_total = (pe.basereloc_size as usize) + encoded.len();
        if new_total > wzrel.size_of_raw_data as usize {
            return Ok(PatchOutcome::Fallback(
                "DIR64 base relocations exceed .wzrel slack".into(),
            ));
        }
        if pe::IMAGE_DIRECTORY_ENTRY_BASERELOC >= pe.num_data_dirs {
            return Ok(PatchOutcome::Fallback(
                "PE has no BASERELOC data directory slot".into(),
            ));
        }
        encoded
    } else {
        Vec::new()
    };

    // Phase 6: Validate and sort new Win64 `.pdata` RUNTIME_FUNCTION entries for `.wztxt`.
    let sorted_pdata_bytes = if !pdata_buf.is_empty() {
        if !pe.exception_size.is_multiple_of(12) {
            return Ok(PatchOutcome::Fallback(
                "base PE EXCEPTION directory size is not a multiple of 12".into(),
            ));
        }
        if pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION >= pe.num_data_dirs {
            return Ok(PatchOutcome::Fallback(
                "PE has no EXCEPTION data directory slot".into(),
            ));
        }
        let mut entries: Vec<(u32, u32, u32)> = pdata_buf
            .as_chunks::<12>()
            .0
            .iter()
            .map(|c| {
                (
                    u32::from_le_bytes(c[0..4].try_into().unwrap()),
                    u32::from_le_bytes(c[4..8].try_into().unwrap()),
                    u32::from_le_bytes(c[8..12].try_into().unwrap()),
                )
            })
            .collect();
        entries.sort_unstable_by_key(|&(begin, _, _)| begin);
        let wztxt_start = wztxt.virtual_address;
        let wztxt_end = wztxt
            .virtual_address
            .saturating_add(wztxt.size_of_raw_data);
        let mut prev_end = 0u32;
        if pe.exception_size >= 12 {
            let last_off = (wzpda.pointer_to_raw_data + pe.exception_size - 12) as u64;
            let mut last_raw = [0u8; 12];
            exe_file
                .seek(SeekFrom::Start(last_off))
                .and_then(|_| exe_file.read_exact(&mut last_raw))
                .map_err(|e| PatchError::io("read last .wzpda entry", e))?;
            prev_end = u32::from_le_bytes(last_raw[4..8].try_into().unwrap());
        }
        for &(begin, end, _unwind) in &entries {
            if begin >= end || begin < wztxt_start || end > wztxt_end || begin < prev_end {
                return Ok(PatchOutcome::Fallback(format!(
                    "invalid or unsorted .pdata RUNTIME_FUNCTION [{begin:#x}..{end:#x}) after {prev_end:#x}"
                )));
            }
            prev_end = end;
        }
        let mut out = Vec::with_capacity(entries.len() * 12);
        for (begin, end, unwind) in entries {
            out.extend_from_slice(&begin.to_le_bytes());
            out.extend_from_slice(&end.to_le_bytes());
            out.extend_from_slice(&unwind.to_le_bytes());
        }
        if (pe.exception_size as usize) + out.len() > wzpda.size_of_raw_data as usize {
            return Ok(PatchOutcome::Fallback(
                "delta .pdata entries exceed .wzpda slack".into(),
            ));
        }
        out
    } else {
        Vec::new()
    };

    // Phase 7: Sparse in-place writes to `exe_path` (only touched slack bytes + 5B trampolines).
    if !text_buf.is_empty() {
        exe_file
            .seek(SeekFrom::Start(wztxt.pointer_to_raw_data as u64))
            .and_then(|_| exe_file.write_all(&text_buf))
            .map_err(|e| PatchError::io("write .wztxt", e))?;
    }
    if !data_buf.is_empty() {
        exe_file
            .seek(SeekFrom::Start(wzdat.pointer_to_raw_data as u64))
            .and_then(|_| exe_file.write_all(&data_buf))
            .map_err(|e| PatchError::io("write .wzdat", e))?;
    }
    if needs_basereloc_update && !extra_reloc_bytes.is_empty() {
        let write_off = (wzrel.pointer_to_raw_data + pe.basereloc_size) as u64;
        exe_file
            .seek(SeekFrom::Start(write_off))
            .and_then(|_| exe_file.write_all(&extra_reloc_bytes))
            .map_err(|e| PatchError::io("write .wzrel", e))?;
        let dir_off = (pe.data_dir_off + pe::IMAGE_DIRECTORY_ENTRY_BASERELOC * 8) as u64;
        let mut dir_bytes = [0u8; 8];
        write_le_u32(&mut dir_bytes, 0, wzrel.virtual_address);
        write_le_u32(
            &mut dir_bytes,
            4,
            pe.basereloc_size + extra_reloc_bytes.len() as u32,
        );
        exe_file
            .seek(SeekFrom::Start(dir_off))
            .and_then(|_| exe_file.write_all(&dir_bytes))
            .map_err(|e| PatchError::io("update BASERELOC dir", e))?;
    }
    if !sorted_pdata_bytes.is_empty() {
        let write_off = (wzpda.pointer_to_raw_data + pe.exception_size) as u64;
        exe_file
            .seek(SeekFrom::Start(write_off))
            .and_then(|_| exe_file.write_all(&sorted_pdata_bytes))
            .map_err(|e| PatchError::io("write .wzpda", e))?;
        let dir_off = (pe.data_dir_off + pe::IMAGE_DIRECTORY_ENTRY_EXCEPTION * 8) as u64;
        let mut dir_bytes = [0u8; 8];
        write_le_u32(&mut dir_bytes, 0, wzpda.virtual_address);
        write_le_u32(
            &mut dir_bytes,
            4,
            pe.exception_size + sorted_pdata_bytes.len() as u32,
        );
        exe_file
            .seek(SeekFrom::Start(dir_off))
            .and_then(|_| exe_file.write_all(&dir_bytes))
            .map_err(|e| PatchError::io("update EXCEPTION dir", e))?;
    }
    for (file_off, jmp) in &trampolines {
        exe_file
            .seek(SeekFrom::Start(*file_off))
            .and_then(|_| exe_file.write_all(jmp))
            .map_err(|e| PatchError::io(format!("write trampoline at {file_off:#x}"), e))?;
    }
    exe_file
        .flush()
        .map_err(|e| PatchError::io(format!("flush {}", exe_path.display()), e))?;

    Ok(PatchOutcome::Patched(PatchReport {
        functions_unchanged: 0,
        functions_patched_in_place: 0,
        functions_trampolined: trampolines.len(),
        patch_segment_bytes: (text_buf.len() + data_buf.len()) as u64,
        code_signature_updated: false,
    }))
}

#[cfg(test)]
pub(crate) fn make_synthetic_pe64(text_bytes: &[u8]) -> Vec<u8> {
    let mut buf = vec![0u8; 0x400]; // Headers padded to 0x400 (plenty of slack)
    buf[0..2].copy_from_slice(b"MZ");
    write_le_u32(&mut buf, 0x3c, 0x80); // e_lfanew = 0x80
    buf[0x80..0x84].copy_from_slice(b"PE\0\0");
    let fh = 0x84;
    write_le_u16(&mut buf, fh, pe::IMAGE_FILE_MACHINE_AMD64);
    write_le_u16(&mut buf, fh + 2, 2); // 2 sections: .text, .reloc
    write_le_u16(&mut buf, fh + 16, 240); // SizeOfOptionalHeader (112 + 16*8)
    let oh = fh + 20;
    write_le_u16(&mut buf, oh, pe::IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    buf[oh + 24..oh + 32].copy_from_slice(&0x0000_0001_4000_0000u64.to_le_bytes());
    write_le_u32(&mut buf, oh + 32, 0x1000); // SectionAlignment
    write_le_u32(&mut buf, oh + 36, 0x200); // FileAlignment
    write_le_u32(&mut buf, oh + 56, 0x3000); // SizeOfImage
    write_le_u32(&mut buf, oh + 60, 0x400); // SizeOfHeaders
    write_le_u16(&mut buf, oh + 70, IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE);
    write_le_u32(&mut buf, oh + 108, 16); // NumberOfRvaAndSizes
    // BASERELOC data directory (index 5): RVA 0x2000, Size 12 (one empty/abs block)
    let reloc_dir = oh + 112 + pe::IMAGE_DIRECTORY_ENTRY_BASERELOC * 8;
    write_le_u32(&mut buf, reloc_dir, 0x2000);
    write_le_u32(&mut buf, reloc_dir + 4, 12);

    let st = oh + 240;
    let text_hdr = encode_section_header(
        *b".text\0\0\0",
        text_bytes.len() as u32,
        0x1000,
        0x200,
        0x400,
        IMAGE_SCN_CNT_CODE | IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
    );
    let reloc_hdr = encode_section_header(
        *b".reloc\0\0",
        12,
        0x2000,
        0x200,
        0x600,
        IMAGE_SCN_CNT_INITIALIZED_DATA | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_DISCARDABLE,
    );
    buf[st..st + 40].copy_from_slice(&text_hdr);
    buf[st + 40..st + 80].copy_from_slice(&reloc_hdr);

    // .text raw data at 0x400..0x600
    buf.resize(0x800, 0);
    buf[0x400..0x400 + text_bytes.len()].copy_from_slice(text_bytes);
    // .reloc raw data at 0x600: one valid 12-byte base relocation block
    write_le_u32(&mut buf, 0x600, 0x1000);
    write_le_u32(&mut buf, 0x604, 12);
    write_le_u16(&mut buf, 0x608, 0);
    write_le_u16(&mut buf, 0x60a, 0);
    buf
}

#[cfg(test)]
mod tests {
    use super::*;
    use object::write::{Object, Relocation as WriteReloc, StandardSection, Symbol, SymbolSection};
    use object::{
        Architecture, BinaryFormat, Endianness, RelocationEncoding, RelocationKind, SymbolFlags,
        SymbolScope,
    };

    #[test]
    fn parses_real_msvc_map_format() {
        let map = r#"
 main

 Timestamp is 6b217e5d

 Preferred load address is 0000000140000000

 Address         Publics by Value              Rva+Base               Lib:Object

 0000:00000000       __AbsoluteZero             0000000000000000     <absolute>
 0001:00000010       my_public_fn               0000000140001010 f   app.obj
 0002:00000000       __imp_GetLastError         0000000140017000     kernel32:KERNEL32.dll

 Static symbols

 0001:00000040       _RNvCseS14_4main6helper    0000000140001040 f   app.obj
"#;
        let (base, syms) = parse_msvc_map(map, 0).unwrap();
        assert_eq!(base, 0x1_4000_0000);
        assert_eq!(syms.len(), 3);
        assert!(
            syms.iter()
                .any(|s| s.name == "my_public_fn" && s.rva == 0x1010)
        );
        assert!(
            syms.iter()
                .any(|s| s.name == "__imp_GetLastError" && s.rva == 0x17000)
        );
        assert!(
            syms.iter()
                .any(|s| s.name == "_RNvCseS14_4main6helper" && s.rva == 0x1040)
        );
    }

    #[test]
    fn prepares_pe64_and_patches_delta_coff_with_trampoline_and_dir64_reloc() {
        let dir = std::env::temp_dir().join(format!("wz-pe-patch-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let src_exe = dir.join("base.prev");
        let map_path = dir.join("base.map");
        let prep_exe = dir.join("base.prev.prepared");
        let work_exe = dir.join("work.exe");
        let delta_obj = dir.join("delta.o");

        // Two functions in `.text`: `target_fn` at RVA 0x1000 (16 bytes), `base_callee` at RVA 0x1010 (16 bytes).
        let text = [0x90u8; 32];
        fs::write(&src_exe, make_synthetic_pe64(&text)).unwrap();
        fs::write(
            &map_path,
            " Preferred load address is 0000000140000000\n\
             Address         Publics by Value              Rva+Base               Lib:Object\n\
             0001:00000000       target_fn                  0000000140001000 f   app.obj\n\
             0001:00000010       base_callee                0000000140001010 f   app.obj\n",
        )
        .unwrap();

        assert!(prepare_patchable_pe_base(&src_exe, &map_path, &prep_exe).unwrap());
        let symidx_path = prep_exe.with_extension("prepared.symidx");
        assert!(symidx_path.is_file());

        // Verify `PeBaseBinarySymbols` presence check.
        let base_syms = PeBaseBinarySymbols::open(&symidx_path).unwrap();
        let hits = base_syms.present_indices(&[b"target_fn", b"missing_fn", b"base_callee"]);
        assert_eq!(hits.len(), 2);
        assert!(hits.contains(&0));
        assert!(hits.contains(&2));

        // Build a synthetic delta COFF `.obj` defining `target_fn` (calling `base_callee` via REL32)
        // and a `.rdata` vtable holding an ADDR64 pointer to `target_fn`.
        let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
        let text_sec = obj.section_id(StandardSection::Text);
        let rdata_sec = obj.section_id(StandardSection::ReadOnlyData);
        let callee_sym = obj.add_symbol(Symbol {
            name: b"base_callee".to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        // `e8 00 00 00 00 c3` (`call base_callee; ret`)
        let fn_off = obj.append_section_data(text_sec, &[0xE8, 0, 0, 0, 0, 0xC3], 16);
        let fn_sym = obj.add_symbol(Symbol {
            name: b"target_fn".to_vec(),
            value: fn_off,
            size: 6,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(text_sec),
            flags: SymbolFlags::None,
        });
        obj.add_relocation(
            text_sec,
            WriteReloc {
                offset: fn_off + 1,
                symbol: callee_sym,
                addend: -4,
                flags: RelocationFlags::Generic {
                    kind: RelocationKind::Relative,
                    encoding: RelocationEncoding::Generic,
                    size: 32,
                },
            },
        )
        .unwrap();
        let vt_off = obj.append_section_data(rdata_sec, &[0u8; 8], 8);
        obj.add_relocation(
            rdata_sec,
            WriteReloc {
                offset: vt_off,
                symbol: fn_sym,
                addend: 0,
                flags: RelocationFlags::Generic {
                    kind: RelocationKind::Absolute,
                    encoding: RelocationEncoding::Generic,
                    size: 64,
                },
            },
        )
        .unwrap();
        fs::write(&delta_obj, obj.write().unwrap()).unwrap();

        fs::copy(&prep_exe, &work_exe).unwrap();
        let outcome = patch_pe_amd64_with_roots(
            &work_exe,
            &[delta_obj.as_path()],
            &["target_fn"],
            &symidx_path,
        )
        .unwrap();
        match outcome {
            PatchOutcome::Patched(rep) => {
                assert_eq!(rep.functions_trampolined, 1);
                assert!(rep.patch_segment_bytes >= 14);
            }
            PatchOutcome::Fallback(why) => panic!("unexpected fallback: {why}"),
        }

        // Verify the patched PE: valid headers, E9 trampoline at .text+0, REL32 call target, ADDR64 + BASERELOC.
        let patched = fs::read(&work_exe).unwrap();
        let pe = PeInfo::parse(&patched).unwrap();
        let wztxt = pe.find_section(&WZTXT_NAME).unwrap();
        let wzdat = pe.find_section(&WZDAT_NAME).unwrap();
        let wzrel = pe.find_section(&WZREL_NAME).unwrap();

        // Check 5-byte E9 trampoline at .text offset 0x400 -> wztxt.virtual_address
        assert_eq!(patched[0x400], 0xE9);
        let tramp_disp = i32::from_le_bytes(patched[0x401..0x405].try_into().unwrap());
        assert_eq!(
            (0x1000i64 + 5 + tramp_disp as i64) as u32,
            wztxt.virtual_address
        );

        // Check call displacement inside .wztxt points to `base_callee` (RVA 0x1010)
        let wztxt_off = wztxt.pointer_to_raw_data as usize;
        assert_eq!(patched[wztxt_off], 0xE8);
        let call_disp =
            i32::from_le_bytes(patched[wztxt_off + 1..wztxt_off + 5].try_into().unwrap());
        assert_eq!(
            (wztxt.virtual_address as i64 + 5 + call_disp as i64) as u32,
            0x1010
        );

        // Check ADDR64 pointer in .wzdat holds `image_base + wztxt.virtual_address`
        let wzdat_off = wzdat.pointer_to_raw_data as usize;
        let vt_va = u64::from_le_bytes(patched[wzdat_off..wzdat_off + 8].try_into().unwrap());
        assert_eq!(vt_va, pe.image_base + wztxt.virtual_address as u64);

        // Check BASERELOC directory now points to `.wzrel` with extended size (12 original + 12 new DIR64 block).
        assert_eq!(pe.basereloc_rva, wzrel.virtual_address);
        assert_eq!(pe.basereloc_size, 24);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_short_slot_and_unresolved_symbol_fail_closed() {
        let dir = std::env::temp_dir().join(format!("wz-pe-patch-fail-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let src_exe = dir.join("base.prev");
        let map_path = dir.join("base.map");
        let prep_exe = dir.join("base.prev.prepared");
        let work_exe = dir.join("work.exe");
        let delta_obj = dir.join("delta.o");

        // `tiny_fn` has only 3 bytes before `next_fn` (< 5-byte trampoline).
        fs::write(&src_exe, make_synthetic_pe64(&[0xC3; 16])).unwrap();
        fs::write(
            &map_path,
            " Preferred load address is 0000000140000000\n\
             Address         Publics by Value              Rva+Base               Lib:Object\n\
             0001:00000000       tiny_fn                    0000000140001000 f   app.obj\n\
             0001:00000003       next_fn                    0000000140001003 f   app.obj\n",
        )
        .unwrap();
        assert!(prepare_patchable_pe_base(&src_exe, &map_path, &prep_exe).unwrap());
        let symidx_path = prep_exe.with_extension("prepared.symidx");

        let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
        let text_sec = obj.section_id(StandardSection::Text);
        let fn_off = obj.append_section_data(text_sec, &[0xC3], 16);
        obj.add_symbol(Symbol {
            name: b"tiny_fn".to_vec(),
            value: fn_off,
            size: 1,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(text_sec),
            flags: SymbolFlags::None,
        });
        fs::write(&delta_obj, obj.write().unwrap()).unwrap();

        fs::copy(&prep_exe, &work_exe).unwrap();
        let outcome =
            patch_pe_amd64_with_roots(&work_exe, &[delta_obj.as_path()], &["tiny_fn"], &symidx_path)
                .unwrap();
        assert!(matches!(outcome, PatchOutcome::Fallback(msg) if msg.contains("slot too small")));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn mixed_delta_and_nondelta_objects_both_trampoline_and_emit_pdata() {
        let dir = std::env::temp_dir().join(format!("wz-pe-mixed-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let src_exe = dir.join("base.prev");
        let map_path = dir.join("base.map");
        let prep_exe = dir.join("base.prev.prepared");
        let work_exe = dir.join("work.exe");
        let delta_obj = dir.join("delta.o");
        let other_obj = dir.join("other.o");

        fs::write(&src_exe, make_synthetic_pe64(&[0x90; 64])).unwrap();
        fs::write(
            &map_path,
            " Preferred load address is 0000000140000000\n\
             Address         Publics by Value              Rva+Base               Lib:Object\n\
             0001:00000000       delta_fn                   0000000140001000 f   a.obj\n\
             0001:00000010       other_fn                   0000000140001010 f   b.obj\n\
             0001:00000020       tail_fn                    0000000140001020 f   b.obj\n",
        )
        .unwrap();
        assert!(prepare_patchable_pe_base(&src_exe, &map_path, &prep_exe).unwrap());
        let symidx_path = prep_exe.with_extension("prepared.symidx");

        // Object 1: delta_fn with `.pdata` + `.xdata`
        let mut obj1 = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
        let text1 = obj1.section_id(StandardSection::Text);
        let xdata1 = obj1.add_section(vec![], b".xdata".to_vec(), SectionKind::ReadOnlyData);
        let pdata1 = obj1.add_section(vec![], b".pdata".to_vec(), SectionKind::ReadOnlyData);
        let fn1_off = obj1.append_section_data(
            text1,
            &[0x48, 0x83, 0xEC, 0x28, 0x48, 0x83, 0xC4, 0x28, 0xC3],
            16,
        );
        let fn1_sym = obj1.add_symbol(Symbol {
            name: b"delta_fn".to_vec(),
            value: fn1_off,
            size: 9,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(text1),
            flags: SymbolFlags::None,
        });
        let x1_off = obj1.append_section_data(
            xdata1,
            &[0x01, 0x04, 0x01, 0x00, 0x04, 0x42, 0x00, 0x00],
            4,
        );
        let x1_sym = obj1.add_symbol(Symbol {
            name: b"$unwind$delta_fn".to_vec(),
            value: x1_off,
            size: 8,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(xdata1),
            flags: SymbolFlags::None,
        });
        let p1_off =
            obj1.append_section_data(pdata1, &[0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0], 4);
        for (rel_off, sym) in [
            (p1_off, fn1_sym),
            (p1_off + 4, fn1_sym),
            (p1_off + 8, x1_sym),
        ] {
            obj1.add_relocation(
                pdata1,
                WriteReloc {
                    offset: rel_off,
                    symbol: sym,
                    addend: 0,
                    flags: RelocationFlags::Coff {
                        typ: pe::IMAGE_REL_AMD64_ADDR32NB,
                    },
                },
            )
            .unwrap();
        }
        fs::write(&delta_obj, obj1.write().unwrap()).unwrap();

        // Object 2: non-delta object editing `other_fn`
        let mut obj2 = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
        let text2 = obj2.section_id(StandardSection::Text);
        let fn2_off = obj2.append_section_data(text2, &[0xB8, 42, 0, 0, 0, 0xC3], 16);
        obj2.add_symbol(Symbol {
            name: b"other_fn".to_vec(),
            value: fn2_off,
            size: 6,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(text2),
            flags: SymbolFlags::None,
        });
        fs::write(&other_obj, obj2.write().unwrap()).unwrap();

        fs::copy(&prep_exe, &work_exe).unwrap();
        let outcome = patch_pe_amd64_with_roots(
            &work_exe,
            &[delta_obj.as_path(), other_obj.as_path()],
            &["delta_fn"],
            &symidx_path,
        )
        .unwrap();
        match outcome {
            PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 2),
            PatchOutcome::Fallback(why) => panic!("unexpected fallback: {why}"),
        }

        let patched = fs::read(&work_exe).unwrap();
        let pe = PeInfo::parse(&patched).unwrap();
        let wztxt = pe.find_section(&WZTXT_NAME).unwrap();
        let wzpda = pe.find_section(&WZPDA_NAME).unwrap();
        // Both `delta_fn` (0x400) and `other_fn` (0x410) must be trampolined.
        assert_eq!(patched[0x400], 0xE9);
        assert_eq!(patched[0x410], 0xE9);
        // EXCEPTION directory points to `.wzpda` with 1 sorted RUNTIME_FUNCTION entry (12 B).
        assert_eq!(pe.exception_rva, wzpda.virtual_address);
        assert_eq!(pe.exception_size, 12);
        let pda_off = wzpda.pointer_to_raw_data as usize;
        let rf_begin = u32::from_le_bytes(patched[pda_off..pda_off + 4].try_into().unwrap());
        let rf_end = u32::from_le_bytes(patched[pda_off + 4..pda_off + 8].try_into().unwrap());
        assert_eq!(rf_begin, wztxt.virtual_address);
        assert_eq!(rf_end, wztxt.virtual_address + 9);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_mutable_data_custom_sections_and_redefined_rdata_statics() {
        let dir = std::env::temp_dir().join(format!("wz-pe-sec-fail-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let src_exe = dir.join("base.prev");
        let map_path = dir.join("base.map");
        let prep_exe = dir.join("base.prev.prepared");
        let work_exe = dir.join("work.exe");

        fs::write(&src_exe, make_synthetic_pe64(&[0x90; 32])).unwrap();
        fs::write(
            &map_path,
            " Preferred load address is 0000000140000000\n\
             Address         Publics by Value              Rva+Base               Lib:Object\n\
             0001:00000000       target_fn                  0000000140001000 f   a.obj\n\
             0001:00000010       tail_fn                    0000000140001010 f   a.obj\n\
             0002:00000000       EXPORTED_CONST             0000000140002000     a.obj\n",
        )
        .unwrap();
        assert!(prepare_patchable_pe_base(&src_exe, &map_path, &prep_exe).unwrap());
        let symidx_path = prep_exe.with_extension("prepared.symidx");

        // Case 1: mutable `.data` section must fail closed.
        let obj_data = dir.join("data.o");
        let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
        let text = obj.section_id(StandardSection::Text);
        let data = obj.section_id(StandardSection::Data);
        let off = obj.append_section_data(text, &[0xC3], 16);
        obj.add_symbol(Symbol {
            name: b"target_fn".to_vec(),
            value: off,
            size: 1,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(text),
            flags: SymbolFlags::None,
        });
        obj.append_section_data(data, &[1, 2, 3, 4], 4);
        fs::write(&obj_data, obj.write().unwrap()).unwrap();
        fs::copy(&prep_exe, &work_exe).unwrap();
        let out = patch_pe_amd64_with_roots(
            &work_exe,
            &[obj_data.as_path()],
            &["target_fn"],
            &symidx_path,
        )
        .unwrap();
        assert!(matches!(out, PatchOutcome::Fallback(m) if m.contains("mutable data/bss")));

        // Case 2: custom section (`.CRT$XCU`) must fail closed.
        let obj_crt = dir.join("crt.o");
        let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
        let text = obj.section_id(StandardSection::Text);
        let crt = obj.add_section(vec![], b".CRT$XCU".to_vec(), SectionKind::ReadOnlyData);
        let off = obj.append_section_data(text, &[0xC3], 16);
        obj.add_symbol(Symbol {
            name: b"target_fn".to_vec(),
            value: off,
            size: 1,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(text),
            flags: SymbolFlags::None,
        });
        obj.append_section_data(crt, &[0u8; 8], 8);
        fs::write(&obj_crt, obj.write().unwrap()).unwrap();
        fs::copy(&prep_exe, &work_exe).unwrap();
        let out = patch_pe_amd64_with_roots(
            &work_exe,
            &[obj_crt.as_path()],
            &["target_fn"],
            &symidx_path,
        )
        .unwrap();
        assert!(matches!(out, PatchOutcome::Fallback(m) if m.contains("unsupported section")));

        // Case 3: redefining an exported `.rdata` symbol present in base PE must fail closed.
        let obj_rdata = dir.join("rdata.o");
        let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
        let text = obj.section_id(StandardSection::Text);
        let rdata = obj.section_id(StandardSection::ReadOnlyData);
        let off = obj.append_section_data(text, &[0xC3], 16);
        obj.add_symbol(Symbol {
            name: b"target_fn".to_vec(),
            value: off,
            size: 1,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(text),
            flags: SymbolFlags::None,
        });
        let r_off = obj.append_section_data(rdata, &[2, 0, 0, 0], 4);
        obj.add_symbol(Symbol {
            name: b"EXPORTED_CONST".to_vec(),
            value: r_off,
            size: 4,
            kind: SymbolKind::Data,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(rdata),
            flags: SymbolFlags::None,
        });
        fs::write(&obj_rdata, obj.write().unwrap()).unwrap();
        fs::copy(&prep_exe, &work_exe).unwrap();
        let out = patch_pe_amd64_with_roots(
            &work_exe,
            &[obj_rdata.as_path()],
            &["target_fn"],
            &symidx_path,
        )
        .unwrap();
        assert!(matches!(out, PatchOutcome::Fallback(m) if m.contains("exported .rdata symbol")));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn duplicate_named_static_symbols_bound_slots_and_are_excluded() {
        let dir = std::env::temp_dir().join(format!("wz-pe-dupstat-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let src_exe = dir.join("base.prev");
        let map_path = dir.join("base.map");
        let prep_exe = dir.join("base.prev.prepared");

        fs::write(&src_exe, make_synthetic_pe64(&[0x90; 64])).unwrap();
        // `dup_static` appears twice at 0x1000 and 0x1013; `short_fn` at 0x1010 has only 3 bytes
        // before the second `dup_static` (0x1013).
        fs::write(
            &map_path,
            " Preferred load address is 0000000140000000\n\
             Address         Publics by Value              Rva+Base               Lib:Object\n\
             0001:00000010       short_fn                   0000000140001010 f   a.obj\n\
             Static symbols\n\
             0001:00000000       dup_static                 0000000140001000 f   a.obj\n\
             0001:00000013       dup_static                 0000000140001013 f   b.obj\n",
        )
        .unwrap();
        assert!(prepare_patchable_pe_base(&src_exe, &map_path, &prep_exe).unwrap());
        let symidx_path = prep_exe.with_extension("prepared.symidx");
        let symidx = PeBaseBinarySymbols::open(&symidx_path).unwrap();

        // Ambiguous duplicate-named static symbol must NOT be indexed.
        assert!(symidx.lookup_bytes(b"dup_static").is_none());
        // `short_fn` slot size must be bounded by 0x1013 - 0x1010 = 3 bytes (not inflated!).
        let short_sym = symidx.lookup_bytes(b"short_fn").unwrap();
        assert_eq!(short_sym.slot_size, 3);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn encodes_5b_rel32_and_14b_wide_pe_trampolines_with_aslr_reloc_and_bounds() {
        let base = 0x0000_0001_4000_0000u64;

        // 1. Standard 5-byte `E9 rel32` when displacement fits i32 and !force_wide.
        let near = encode_pe_x86_64_trampoline(base, 0x1000, 0x3000, 5, false).unwrap();
        assert_eq!(near.bytes.len(), 5);
        assert_eq!(near.bytes[0], 0xE9);
        assert_eq!(
            i32::from_le_bytes(near.bytes[1..5].try_into().unwrap()),
            0x3000 - (0x1000 + 5)
        );
        assert_eq!(near.dir64_reloc_rva, None);
        assert!(encode_pe_x86_64_trampoline(base, 0x1000, 0x3000, 4, false).is_err());

        // 2. Explicit wide mode forces 14-byte `FF 25 00 00 00 00 <u64 target_va>` + DIR64 reloc.
        let forced = encode_pe_x86_64_trampoline(base, 0x1000, 0x3000, 14, true).unwrap();
        assert_eq!(forced.bytes.len(), 14);
        assert_eq!(&forced.bytes[0..6], &[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
        assert_eq!(
            u64::from_le_bytes(forced.bytes[6..14].try_into().unwrap()),
            base + 0x3000
        );
        assert_eq!(forced.dir64_reloc_rva, Some(0x1006));
        assert!(encode_pe_x86_64_trampoline(base, 0x1000, 0x3000, 13, true).is_err());

        // 3. Displacement > ±2 GiB (> i32::MAX) automatically upgrades to 14B wide trampoline.
        let far = encode_pe_x86_64_trampoline(base, 0x1000, 0x8000_2000, 16, false).unwrap();
        assert_eq!(far.bytes.len(), 14);
        assert_eq!(&far.bytes[0..6], &[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
        assert_eq!(
            u64::from_le_bytes(far.bytes[6..14].try_into().unwrap()),
            base + 0x8000_2000
        );
        assert_eq!(far.dir64_reloc_rva, Some(0x1006));
        assert!(encode_pe_x86_64_trampoline(base, 0x1000, 0x8000_2000, 13, false).is_err());
    }

    #[test]
    fn patches_pe64_with_14b_wide_trampoline_and_aslr_dir64_relocation() {
        let dir = std::env::temp_dir().join(format!("wz-pe-wide-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let src_exe = dir.join("base.prev");
        let map_path = dir.join("base.map");
        let prep_exe = dir.join("base.prev.prepared");
        let work_exe = dir.join("work.exe");
        let delta_obj = dir.join("delta.o");

        // `wide_fn` at RVA 0x1000 (16B slot), `short_fn` at RVA 0x1010 (10B slot), `tail_fn` at RVA 0x101A.
        fs::write(&src_exe, make_synthetic_pe64(&[0x90; 64])).unwrap();
        fs::write(
            &map_path,
            " Preferred load address is 0000000140000000\n\
             Address         Publics by Value              Rva+Base               Lib:Object\n\
             0001:00000000       wide_fn                    0000000140001000 f   app.obj\n\
             0001:00000010       short_fn                   0000000140001010 f   app.obj\n\
             0001:0000001A       tail_fn                    000000014000101A f   app.obj\n",
        )
        .unwrap();
        assert!(prepare_patchable_pe_base(&src_exe, &map_path, &prep_exe).unwrap());
        let symidx_path = prep_exe.with_extension("prepared.symidx");

        // Delta object defining `wide_fn`.
        let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
        let text_sec = obj.section_id(StandardSection::Text);
        let fn_off = obj.append_section_data(text_sec, &[0xB8, 99, 0, 0, 0, 0xC3], 16);
        obj.add_symbol(Symbol {
            name: b"wide_fn".to_vec(),
            value: fn_off,
            size: 6,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(text_sec),
            flags: SymbolFlags::None,
        });
        fs::write(&delta_obj, obj.write().unwrap()).unwrap();

        fs::copy(&prep_exe, &work_exe).unwrap();
        let out = patch_pe_amd64_with_options(
            &work_exe,
            &[delta_obj.as_path()],
            &["wide_fn"],
            &symidx_path,
            PePatchOptions {
                wide_trampolines: true,
            },
        )
        .unwrap();
        match out {
            PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
            PatchOutcome::Fallback(why) => panic!("unexpected fallback: {why}"),
        }

        let patched = fs::read(&work_exe).unwrap();
        let pe = PeInfo::parse(&patched).unwrap();
        let wztxt = pe.find_section(&WZTXT_NAME).unwrap();
        let wzrel = pe.find_section(&WZREL_NAME).unwrap();

        // Verify 14-byte indirect absolute trampoline at `.text+0` (file offset 0x400).
        assert_eq!(&patched[0x400..0x406], &[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
        let target_va = u64::from_le_bytes(patched[0x406..0x40E].try_into().unwrap());
        assert_eq!(target_va, pe.image_base + wztxt.virtual_address as u64);

        // Verify ASLR DIR64 base relocation block appended in `.wzrel` covers RVA 0x1006!
        assert_eq!(pe.basereloc_rva, wzrel.virtual_address);
        assert_eq!(pe.basereloc_size, 24); // 12B orig + 12B new block
        let new_blk = wzrel.pointer_to_raw_data as usize + 12;
        assert_eq!(read_le_u32(&patched, new_blk).unwrap(), 0x1000); // PageRVA
        assert_eq!(read_le_u32(&patched, new_blk + 4).unwrap(), 12); // BlockSize
        assert_eq!(
            read_le_u16(&patched, new_blk + 8).unwrap(),
            (IMAGE_REL_BASED_DIR64 << 12) | 0x006
        );

        // Now verify fail-closed rejection when `short_fn` (10B slot < 14B) is patched in wide mode.
        let mut obj2 = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);
        let text2 = obj2.section_id(StandardSection::Text);
        let fn2_off = obj2.append_section_data(text2, &[0xC3], 16);
        obj2.add_symbol(Symbol {
            name: b"short_fn".to_vec(),
            value: fn2_off,
            size: 1,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(text2),
            flags: SymbolFlags::None,
        });
        let delta2 = dir.join("delta2.o");
        fs::write(&delta2, obj2.write().unwrap()).unwrap();
        fs::copy(&prep_exe, &work_exe).unwrap();
        let orig = fs::read(&work_exe).unwrap();
        let out2 = patch_pe_amd64_with_options(
            &work_exe,
            &[delta2.as_path()],
            &["short_fn"],
            &symidx_path,
            PePatchOptions {
                wide_trampolines: true,
            },
        )
        .unwrap();
        assert!(
            matches!(out2, PatchOutcome::Fallback(ref m) if m.contains("14-byte")),
            "{out2:?}"
        );
        assert_eq!(fs::read(&work_exe).unwrap(), orig);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pe_patcher_packs_align1_rdata_and_handles_comdat_static_and_drectve() {
        let dir = std::env::temp_dir().join(format!(
            "wz-pe-comdat-rdata-align-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let src_exe = dir.join("base.exe");
        let map_path = dir.join("base.map");
        let prep_exe = dir.join("base.prev.prepared");
        let work_exe = dir.join("work.exe");
        let delta_obj = dir.join("delta.o");

        fs::write(&src_exe, make_synthetic_pe64(&[0x90; 64])).unwrap();
        fs::write(
            &map_path,
            " Preferred load address is 0000000140000000\n\
             Address         Publics by Value              Rva+Base               Lib:Object\n\
             0001:00000000       root_fn                    0000000140001000 f   app.obj\n\
             0001:00000010       tail_fn                    0000000140001010 f   app.obj\n",
        )
        .unwrap();
        assert!(prepare_patchable_pe_base(&src_exe, &map_path, &prep_exe).unwrap());
        let symidx_path = prep_exe.with_extension("prepared.symidx");

        // Build a COFF object mimicking per-symbol NoDuplicates COMDAT output:
        // - `.text$mn` with GLOBAL leader `root_fn` (zero `.pdata` leaf)
        // - `.rdata$r` with two 1-byte align-1 constants (`LOCAL` STATIC leaders)
        // - `.drectve` linker directive section (must be skipped cleanly)
        let mut obj = Object::new(BinaryFormat::Coff, Architecture::X86_64, Endianness::Little);

        let text_sec = obj.add_section(Vec::new(), b".text$mn".to_vec(), object::SectionKind::Text);
        obj.section_symbol(text_sec);
        let root_sym = obj.add_symbol(Symbol {
            name: b"root_fn".to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        obj.add_symbol_data(root_sym, text_sec, &[0xC3], 16);
        obj.add_comdat(object::write::Comdat {
            kind: object::ComdatKind::NoDuplicates,
            symbol: root_sym,
            sections: vec![text_sec],
        });

        for (name, byte) in [(b"loc_a".as_slice(), b'A'), (b"loc_b".as_slice(), b'B')] {
            let rsec = obj.add_section(
                Vec::new(),
                b".rdata$r".to_vec(),
                object::SectionKind::ReadOnlyData,
            );
            obj.section_symbol(rsec);
            let rsym = obj.add_symbol(Symbol {
                name: name.to_vec(),
                value: 0,
                size: 0,
                kind: SymbolKind::Data,
                scope: SymbolScope::Compilation,
                weak: false,
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            });
            obj.add_symbol_data(rsym, rsec, &[byte], 1);
            obj.add_comdat(object::write::Comdat {
                kind: object::ComdatKind::NoDuplicates,
                symbol: rsym,
                sections: vec![rsec],
            });
        }

        let drectve =
            obj.add_section(Vec::new(), b".drectve".to_vec(), object::SectionKind::Linker);
        obj.append_section_data(drectve, b" /INCLUDE:root_fn", 1);

        fs::write(&delta_obj, obj.write().unwrap()).unwrap();
        fs::copy(&prep_exe, &work_exe).unwrap();

        let out = patch_pe_amd64_with_options(
            &work_exe,
            &[delta_obj.as_path()],
            &["root_fn"],
            &symidx_path,
            PePatchOptions::default(),
        )
        .unwrap();
        match out {
            PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
            PatchOutcome::Fallback(why) => panic!("unexpected fallback: {why}"),
        }

        // Verify the two 1-byte align-1 `.rdata$r` sections were packed tightly at offsets 0 and 1
        // (NOT inflated to 16-byte alignment padding).
        let patched = fs::read(&work_exe).unwrap();
        let pe = PeInfo::parse(&patched).unwrap();
        let wzdat = pe.find_section(&WZDAT_NAME).unwrap();
        let base = wzdat.pointer_to_raw_data as usize;
        assert_eq!(&patched[base..base + 2], b"AB");

        let _ = fs::remove_dir_all(&dir);
    }
}
