//! Stat-validated zero-copy metadata loader (`CachingMetadataLoader`) backed by
//! `wz_runtime::RmetaCache` for fast daemon & incremental `.rlib`/`.dylib` reads.

use std::path::Path;
use std::sync::{Arc, OnceLock};

use rustc_codegen_ssa::back::metadata::DefaultMetadataLoader;
use rustc_data_structures::owned_slice::{OwnedSlice, try_slice_owned};
use rustc_data_structures::sync::IntoDynSyncSend;
use rustc_metadata::creader::MetadataLoader;
use rustc_metadata::fs::METADATA_FILENAME;
use rustc_target::spec::Target;

use wz_runtime::rmeta_cache::{RmetaCache, RmetaCacheStats};

static GLOBAL_RMETA_CACHE: OnceLock<Arc<RmetaCache>> = OnceLock::new();

/// Returns the process-wide shared `RmetaCache` instance.
pub fn global_rmeta_cache() -> Arc<RmetaCache> {
    Arc::clone(GLOBAL_RMETA_CACHE.get_or_init(|| Arc::new(RmetaCache::new())))
}

/// Clears all entries from the process-wide `RmetaCache` (called by daemon reset).
pub fn clear_global_rmeta_cache() {
    if let Some(cache) = GLOBAL_RMETA_CACHE.get() {
        cache.clear();
    }
}

/// Metadata loader that maps `.rlib` and `.dylib`/`.so` files via `wz_runtime::RmetaCache`
/// (stat-validated `mmap` + bounded LRU) and slices out `lib.rmeta` / `.rmeta` / `.rustc`
/// zero-copy into `OwnedSlice`. Falls back cleanly to `DefaultMetadataLoader` for AIX or
/// exotic container formats.
#[derive(Clone)]
pub struct CachingMetadataLoader {
    cache: IntoDynSyncSend<Arc<RmetaCache>>,
}

impl std::fmt::Debug for CachingMetadataLoader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachingMetadataLoader")
            .field("stats", &self.stats())
            .finish()
    }
}

impl CachingMetadataLoader {
    pub fn new(cache: Arc<RmetaCache>) -> Self {
        Self {
            cache: IntoDynSyncSend(cache),
        }
    }

    pub fn global() -> Self {
        Self::new(global_rmeta_cache())
    }

    pub fn stats(&self) -> RmetaCacheStats {
        self.cache.0.stats()
    }
}

impl Default for CachingMetadataLoader {
    fn default() -> Self {
        Self::global()
    }
}

impl MetadataLoader for CachingMetadataLoader {
    fn get_rlib_metadata(&self, target: &Target, path: &Path) -> Result<OwnedSlice, String> {
        if target.is_like_aix {
            return DefaultMetadataLoader.get_rlib_metadata(target, path);
        }
        let slice = match self.cache.0.get_or_load(path) {
            Ok(s) => s,
            Err(_) => return DefaultMetadataLoader.get_rlib_metadata(target, path),
        };
        match try_slice_owned(slice, |bytes| extract_rlib_metadata_slice(path, bytes)) {
            Ok(owned) => Ok(owned),
            Err(_) => DefaultMetadataLoader.get_rlib_metadata(target, path),
        }
    }

    fn get_dylib_metadata(&self, target: &Target, path: &Path) -> Result<OwnedSlice, String> {
        if target.is_like_aix {
            return DefaultMetadataLoader.get_dylib_metadata(target, path);
        }
        let slice = match self.cache.0.get_or_load(path) {
            Ok(s) => s,
            Err(_) => return DefaultMetadataLoader.get_dylib_metadata(target, path),
        };
        match try_slice_owned(slice, |bytes| find_object_section(bytes, ".rustc")) {
            Ok(owned) => Ok(owned),
            Err(_) => DefaultMetadataLoader.get_dylib_metadata(target, path),
        }
    }
}

/// Extracts the `lib.rmeta` member from a standard Unix/BSD/GNU `ar` archive,
/// then unwraps any embedded `.rmeta` object section if the member is an object file.
pub fn extract_rlib_metadata_slice<'a>(path: &Path, archive: &'a [u8]) -> Result<&'a [u8], String> {
    let member = find_ar_member(archive, METADATA_FILENAME.as_bytes()).ok_or_else(|| {
        format!(
            "metadata member `{METADATA_FILENAME}` not found in `{}`",
            path.display()
        )
    })?;
    // If the member is an ELF/Mach-O/COFF object wrapping a `.rmeta` section, extract it;
    // otherwise treat the member bytes directly as raw metadata (matching rustc's behavior).
    if let Ok(sec) = find_object_section(member, ".rmeta") {
        Ok(sec)
    } else if !looks_like_object_file(member) {
        Ok(member)
    } else {
        Err(format!(
            "object member `{METADATA_FILENAME}` in `{}` missing `.rmeta` section",
            path.display()
        ))
    }
}

fn looks_like_object_file(bytes: &[u8]) -> bool {
    if bytes.len() >= 4
        && (bytes.starts_with(b"\x7fELF")
            || bytes.starts_with(&0xFEED_FACFu32.to_le_bytes())
            || bytes.starts_with(&0xFEED_FACFu32.to_be_bytes())
            || bytes.starts_with(&0xCAFE_BABEu32.to_be_bytes()))
    {
        return true;
    }
    if bytes.len() >= 20 && is_coff_machine(read_u16_le(bytes, 0).unwrap_or(0)) {
        return true;
    }
    bytes.len() >= 64 && bytes.starts_with(b"MZ")
}

fn is_coff_machine(machine: u16) -> bool {
    matches!(machine, 0x8664 | 0xAA64 | 0x014C | 0x01C4)
}

/// Pure-Rust zero-copy `ar` archive member lookup supporting standard, BSD `#1/N`,
/// and GNU `//` string-table member names.
pub fn find_ar_member<'a>(bytes: &'a [u8], target_name: &[u8]) -> Option<&'a [u8]> {
    const AR_MAGIC: &[u8] = b"!<arch>\n";
    const AR_HDR_LEN: usize = 60;
    if !bytes.starts_with(AR_MAGIC) {
        return None;
    }
    let mut pos = AR_MAGIC.len();
    let mut gnu_strtab: Option<&'a [u8]> = None;

    while let Some(data_start) = pos.checked_add(AR_HDR_LEN) {
        let Some(hdr) = bytes.get(pos..data_start) else {
            break;
        };
        if hdr.get(58..60) != Some(b"`\n") {
            return None;
        }
        let raw_name = hdr.get(0..16)?;
        let size_str = std::str::from_utf8(hdr.get(48..58)?).ok()?.trim();
        let member_size = size_str.parse::<usize>().ok()?;
        let data_end = data_start.checked_add(member_size)?;
        let mut payload = bytes.get(data_start..data_end)?;
        let next_pos = data_end.checked_add(data_end & 1);

        // Resolve member name across BSD extended, GNU long-name table, and standard formats.
        let resolved_name: &[u8] = if raw_name.starts_with(b"//") {
            gnu_strtab = Some(payload);
            pos = next_pos?;
            continue;
        } else if raw_name.starts_with(b"#1/") {
            let name_len = std::str::from_utf8(raw_name.get(3..)?)
                .ok()?
                .trim()
                .parse::<usize>()
                .ok()?;
            if name_len > payload.len() {
                return None;
            }
            let (name_bytes, rest) = payload.split_at(name_len);
            payload = rest;
            trim_nulls(name_bytes)
        } else if raw_name.starts_with(b"/") && raw_name.get(1).is_some_and(u8::is_ascii_digit) {
            let off = std::str::from_utf8(raw_name.get(1..)?)
                .ok()?
                .trim()
                .parse::<usize>()
                .ok()?;
            if let Some(rest) = gnu_strtab.and_then(|tab| tab.get(off..)) {
                let end = rest
                    .iter()
                    .position(|&b| b == b'/' || b == b'\n' || b == 0)
                    .unwrap_or(rest.len());
                rest.get(..end).unwrap_or(b"")
            } else {
                b""
            }
        } else {
            let trimmed = trim_spaces(raw_name);
            trimmed.strip_suffix(b"/").unwrap_or(trimmed)
        };

        if resolved_name == target_name {
            return Some(payload);
        }
        pos = next_pos?;
    }
    None
}

fn trim_spaces(mut s: &[u8]) -> &[u8] {
    while let Some(prefix) = s.strip_suffix(b" ") {
        s = prefix;
    }
    s
}

fn trim_nulls(mut s: &[u8]) -> &[u8] {
    while let Some(prefix) = s.strip_suffix(&[0]) {
        s = prefix;
    }
    s
}

/// Pure-Rust zero-copy section finder supporting ELF64 (LE), Mach-O 64 (LE), and COFF/PE (LE).
pub fn find_object_section<'a>(bytes: &'a [u8], section_name: &str) -> Result<&'a [u8], String> {
    if bytes.len() >= 64
        && bytes.get(0..4) == Some(b"\x7fELF".as_slice())
        && bytes.get(4) == Some(&2)
        && bytes.get(5) == Some(&1)
    {
        return find_elf64_le_section(bytes, section_name);
    }
    if bytes.len() >= 32 && bytes.get(0..4) == Some(0xFEED_FACFu32.to_le_bytes().as_slice()) {
        return find_macho64_le_section(bytes, section_name);
    }
    if bytes.len() >= 64 && bytes.starts_with(b"MZ") {
        let pe_off = u32_to_usize(
            read_u32_le(bytes, 0x3C).ok_or("truncated PE e_lfanew")?,
            "PE e_lfanew",
        )?;
        let pe_sig_end = pe_off.checked_add(4).ok_or("PE header offset overflow")?;
        if bytes.get(pe_off..pe_sig_end) == Some(b"PE\0\0".as_slice()) {
            return find_coff_section_at(bytes, pe_sig_end, section_name, true);
        }
    }
    if bytes.len() >= 20 && is_coff_machine(read_u16_le(bytes, 0).unwrap_or(0)) {
        return find_coff_section_at(bytes, 0, section_name, false);
    }
    Err(format!(
        "unsupported object header for section `{section_name}`"
    ))
}

fn find_coff_section_at<'a>(
    bytes: &'a [u8],
    coff_off: usize,
    section_name: &str,
    is_pe_image: bool,
) -> Result<&'a [u8], String> {
    const COFF_HDR_LEN: usize = 20;
    const COFF_SHDR_LEN: usize = 40;

    let hdr_end = coff_off
        .checked_add(COFF_HDR_LEN)
        .ok_or("COFF header end overflow")?;
    let hdr = bytes
        .get(coff_off..hdr_end)
        .ok_or("truncated COFF file header")?;
    let num_sections = usize::from(read_u16_le(hdr, 2).ok_or("truncated COFF NumberOfSections")?);
    let symtab_off = u32_to_usize(
        read_u32_le(hdr, 8).ok_or("truncated COFF PointerToSymbolTable")?,
        "COFF PointerToSymbolTable",
    )?;
    let num_syms = u32_to_usize(
        read_u32_le(hdr, 12).ok_or("truncated COFF NumberOfSymbols")?,
        "COFF NumberOfSymbols",
    )?;
    let opt_hdr_size =
        usize::from(read_u16_le(hdr, 16).ok_or("truncated COFF SizeOfOptionalHeader")?);

    let sh_start = hdr_end
        .checked_add(opt_hdr_size)
        .ok_or("COFF section table start overflow")?;
    let strtab_off = if symtab_off != 0 {
        num_syms
            .checked_mul(18)
            .and_then(|sz| symtab_off.checked_add(sz))
    } else {
        None
    };

    for i in 0..num_sections {
        let sh_off = i
            .checked_mul(COFF_SHDR_LEN)
            .and_then(|d| sh_start.checked_add(d))
            .ok_or("COFF section header offset overflow")?;
        let sh_end = sh_off
            .checked_add(COFF_SHDR_LEN)
            .ok_or("COFF section header end overflow")?;
        let sh = bytes
            .get(sh_off..sh_end)
            .ok_or("COFF section header out of bounds")?;
        let raw_name = &sh[0..8];
        let resolved = if raw_name[0] == b'/' {
            let off_str = std::str::from_utf8(trim_nulls(&raw_name[1..])).unwrap_or("");
            if let (Ok(off), Some(base)) = (off_str.parse::<usize>(), strtab_off) {
                if let Some(rest) = base.checked_add(off).and_then(|p| bytes.get(p..)) {
                    let nul = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
                    &rest[..nul]
                } else {
                    b""
                }
            } else {
                b""
            }
        } else {
            let nul = raw_name.iter().position(|&b| b == 0).unwrap_or(8);
            &raw_name[..nul]
        };

        if resolved == section_name.as_bytes() {
            let virtual_size = u32_to_usize(
                read_u32_le(sh, 8).ok_or("truncated COFF VirtualSize")?,
                "COFF VirtualSize",
            )?;
            let raw_size = u32_to_usize(
                read_u32_le(sh, 16).ok_or("truncated COFF SizeOfRawData")?,
                "COFF SizeOfRawData",
            )?;
            let raw_ptr = u32_to_usize(
                read_u32_le(sh, 20).ok_or("truncated COFF PointerToRawData")?,
                "COFF PointerToRawData",
            )?;
            let size = if is_pe_image && virtual_size != 0 && virtual_size < raw_size {
                virtual_size
            } else {
                raw_size
            };
            let end = raw_ptr
                .checked_add(size)
                .ok_or("COFF section data range overflow")?;
            return bytes
                .get(raw_ptr..end)
                .ok_or_else(|| format!("COFF section `{section_name}` out of bounds"));
        }
    }
    Err(format!("COFF section `{section_name}` not found"))
}

fn read_u16_le(b: &[u8], off: usize) -> Option<u16> {
    let end = off.checked_add(2)?;
    let s = b.get(off..end)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(b: &[u8], off: usize) -> Option<u32> {
    let end = off.checked_add(4)?;
    let s = b.get(off..end)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(b: &[u8], off: usize) -> Option<u64> {
    let end = off.checked_add(8)?;
    let s = b.get(off..end)?;
    Some(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn u64_to_usize(val: u64, what: &str) -> Result<usize, String> {
    usize::try_from(val).map_err(|_| format!("{what} exceeds addressable usize range"))
}

fn u32_to_usize(val: u32, what: &str) -> Result<usize, String> {
    usize::try_from(val).map_err(|_| format!("{what} exceeds addressable usize range"))
}

fn find_elf64_le_section<'a>(bytes: &'a [u8], section_name: &str) -> Result<&'a [u8], String> {
    const ELF64_SHDR_MIN_LEN: usize = 64;

    let e_shoff = u64_to_usize(
        read_u64_le(bytes, 40).ok_or("truncated ELF64 e_shoff")?,
        "ELF64 e_shoff",
    )?;
    let e_shentsize = usize::from(read_u16_le(bytes, 58).ok_or("truncated ELF64 e_shentsize")?);
    let e_shnum = usize::from(read_u16_le(bytes, 60).ok_or("truncated ELF64 e_shnum")?);
    let e_shstrndx = usize::from(read_u16_le(bytes, 62).ok_or("truncated ELF64 e_shstrndx")?);
    if e_shentsize < ELF64_SHDR_MIN_LEN || e_shnum == 0 || e_shstrndx >= e_shnum {
        return Err("invalid ELF64 section header table".to_string());
    }

    let sh_table_bytes = e_shnum
        .checked_mul(e_shentsize)
        .ok_or("ELF64 section header table size overflow")?;
    let sh_table_end = e_shoff
        .checked_add(sh_table_bytes)
        .ok_or("ELF64 section header table offset overflow")?;
    if sh_table_end > bytes.len() {
        return Err("ELF64 section header table out of bounds".to_string());
    }

    let shstr_hdr_off = e_shstrndx
        .checked_mul(e_shentsize)
        .and_then(|delta| e_shoff.checked_add(delta))
        .ok_or("ELF64 shstrtab header offset overflow")?;
    let shstr_hdr_end = shstr_hdr_off
        .checked_add(ELF64_SHDR_MIN_LEN)
        .ok_or("ELF64 shstrtab header end overflow")?;
    let shstr_hdr = bytes
        .get(shstr_hdr_off..shstr_hdr_end)
        .ok_or("ELF64 shstrtab header out of bounds")?;
    let shstr_off = u64_to_usize(
        read_u64_le(shstr_hdr, 24).ok_or("truncated ELF64 shstr off")?,
        "ELF64 shstr off",
    )?;
    let shstr_size = u64_to_usize(
        read_u64_le(shstr_hdr, 32).ok_or("truncated ELF64 shstr size")?,
        "ELF64 shstr size",
    )?;
    let shstr_end = shstr_off
        .checked_add(shstr_size)
        .ok_or("ELF64 shstrtab range overflow")?;
    let shstr = bytes
        .get(shstr_off..shstr_end)
        .ok_or("ELF64 shstrtab out of bounds")?;

    for i in 0..e_shnum {
        let hdr_off = i
            .checked_mul(e_shentsize)
            .and_then(|delta| e_shoff.checked_add(delta))
            .ok_or("ELF64 section header offset overflow")?;
        let hdr_end = hdr_off
            .checked_add(ELF64_SHDR_MIN_LEN)
            .ok_or("ELF64 section header end overflow")?;
        let hdr = bytes
            .get(hdr_off..hdr_end)
            .ok_or("ELF64 section header out of bounds")?;
        let sh_name = u32_to_usize(
            read_u32_le(hdr, 0).ok_or("truncated ELF64 sh_name")?,
            "ELF64 sh_name",
        )?;
        let sh_offset = u64_to_usize(
            read_u64_le(hdr, 24).ok_or("truncated ELF64 sh_offset")?,
            "ELF64 sh_offset",
        )?;
        let sh_size = u64_to_usize(
            read_u64_le(hdr, 32).ok_or("truncated ELF64 sh_size")?,
            "ELF64 sh_size",
        )?;
        if let Some(tail) = shstr.get(sh_name..) {
            let nul = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
            if tail.get(..nul) == Some(section_name.as_bytes()) {
                let end = sh_offset
                    .checked_add(sh_size)
                    .ok_or("ELF64 section range overflow")?;
                return bytes
                    .get(sh_offset..end)
                    .ok_or_else(|| format!("ELF64 section `{section_name}` out of bounds"));
            }
        }
    }
    Err(format!("ELF64 section `{section_name}` not found"))
}

fn find_macho64_le_section<'a>(bytes: &'a [u8], section_name: &str) -> Result<&'a [u8], String> {
    const LC_SEGMENT_64: u32 = 0x19;
    const MACHO64_HDR_LEN: usize = 32;
    const LC_MIN_LEN: usize = 8;
    const SEG64_HDR_LEN: usize = 72;
    const SECT64_LEN: usize = 80;

    let ncmds = u32_to_usize(
        read_u32_le(bytes, 16).ok_or("truncated Mach-O ncmds")?,
        "Mach-O ncmds",
    )?;
    let max_cmds = bytes.len().saturating_sub(MACHO64_HDR_LEN) / LC_MIN_LEN;
    if ncmds > max_cmds {
        return Err("Mach-O ncmds exceeds file size".to_string());
    }

    let mut off = MACHO64_HDR_LEN;
    let alt_name = section_name.strip_prefix('.').unwrap_or(section_name);
    let macho_prefixed = format!("__{alt_name}");

    for _ in 0..ncmds {
        let lc_hdr_end = off
            .checked_add(LC_MIN_LEN)
            .ok_or("Mach-O load command header offset overflow")?;
        let lc_hdr = bytes
            .get(off..lc_hdr_end)
            .ok_or("truncated Mach-O load command header")?;
        let cmd = read_u32_le(lc_hdr, 0).ok_or("truncated Mach-O lc")?;
        let cmdsize = u32_to_usize(
            read_u32_le(lc_hdr, 4).ok_or("truncated Mach-O cmdsize")?,
            "Mach-O cmdsize",
        )?;
        if cmdsize < LC_MIN_LEN {
            return Err("invalid Mach-O load command size".to_string());
        }
        let lc_end = off
            .checked_add(cmdsize)
            .ok_or("Mach-O load command size overflow")?;
        let lc = bytes
            .get(off..lc_end)
            .ok_or("truncated Mach-O load command")?;

        if cmd == LC_SEGMENT_64 && lc.len() >= SEG64_HDR_LEN {
            let nsects = u32_to_usize(
                read_u32_le(lc, 64).ok_or("truncated Mach-O nsects")?,
                "Mach-O nsects",
            )?;
            let max_sects = lc.len().saturating_sub(SEG64_HDR_LEN) / SECT64_LEN;
            if nsects > max_sects {
                return Err("Mach-O nsects exceeds segment load command".to_string());
            }
            let mut sect_off = SEG64_HDR_LEN;
            for _ in 0..nsects {
                let sect_end = sect_off
                    .checked_add(SECT64_LEN)
                    .ok_or("Mach-O section offset overflow")?;
                let sect = lc
                    .get(sect_off..sect_end)
                    .ok_or("truncated Mach-O section_64")?;
                let sectname = trim_nulls(sect.get(0..16).ok_or("truncated Mach-O sectname")?);
                if sectname == section_name.as_bytes() || sectname == macho_prefixed.as_bytes() {
                    let size = u64_to_usize(
                        read_u64_le(sect, 40).ok_or("truncated Mach-O sect size")?,
                        "Mach-O sect size",
                    )?;
                    let file_off = u32_to_usize(
                        read_u32_le(sect, 48).ok_or("truncated Mach-O sect off")?,
                        "Mach-O sect off",
                    )?;
                    let end = file_off
                        .checked_add(size)
                        .ok_or("Mach-O section range overflow")?;
                    return bytes
                        .get(file_off..end)
                        .ok_or_else(|| format!("Mach-O section `{section_name}` out of bounds"));
                }
                sect_off = sect_end;
            }
        }
        off = lc_end;
    }
    Err(format!("Mach-O 64 section `{section_name}` not found"))
}
