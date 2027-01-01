//! In-place Mach-O ARM64 executable binary patcher.
//!
//! When only a small set of `.o` files changed during a dev rebuild while
//! dependency `.rlib`s are unchanged, running `ld64` from scratch re-reads and
//! re-links hundreds of megabytes of unchanged inputs.
//!
//! This module patches the previously linked Mach-O ARM64 executable directly:
//! - Functions whose new machine code fits inside their existing `__TEXT,__text`
//!   slot are overwritten in-place (zero binary growth, zero `__LINKEDIT` shift).
//! - Functions that grew (or reference updated local read-only constants/strings)
//!   are placed in a 16 KiB page-aligned `__WHIZZLER_P` executable segment
//!   inserted before `__LINKEDIT`, with a 4-byte ARM64 `B` (or 12-byte PC-relative)
//!   trampoline written at the original function entry point.
//! - On macOS, the ad-hoc `LC_CODE_SIGNATURE` is updated incrementally via
//!   `wz_runtime::hash::Sha256Hasher` (or refreshed via `/usr/bin/codesign` when
//!   inserting new segments) so Apple Silicon AMFI accepts the patched executable
//!   immediately.
//!
//! Everything is strictly **fail-closed**: any unsupported relocation, unresolved
//! external symbol, new exported symbol, or changed mutable data layout returns
//! [`PatchOutcome::Fallback`] without modifying the binary so the caller can
//! fall back transparently to the system linker.

use std::path::Path;
use std::process::Command;

use object::macho;

mod demand;
mod inputs;
pub(crate) mod tls;
mod unwind;
mod unwind_slack;
pub use inputs::{
    MachoArm64PatchOptions, has_driver_unwind_record, has_driver_unwind_records,
    patch_driver_delta, patch_driver_delta_with_demand, patch_macho_arm64_with_options,
};
use inputs::{collect_needed_symbols, verify_required_roots};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::PatchError;
#[cfg(unix)]
use crate::code_signature;
pub use crate::symbols::BaseBinarySymbols;

const PAGE_SIZE: u64 = 0x4000; // 16 KiB on Apple Silicon (arm64)
/// Pre-reserved `__WHIZZLER_P` size (1 MiB) and `__WHIZZLER_D` size (256 KiB)
/// for `prepare_patchable_base` so subsequent edits (including functions with
/// `__DATA,__const` pointer tables) never shift `__LINKEDIT` or change file size.
pub const PREPARED_PATCH_SEG_SIZE: usize = 1024 * 1024;
pub const PREPARED_DATA_SEG_SIZE: usize = 256 * 1024;
const ARM64_NOP: u32 = 0xD503_201F;
pub(crate) const PATCH_SEGNAME: [u8; 16] = *b"__WHIZZLER_P\0\0\0\0";
pub(crate) const PATCH_SECTNAME: [u8; 16] = *b"__patch\0\0\0\0\0\0\0\0\0";
pub(crate) const PATCH_DATA_SEGNAME: [u8; 16] = *b"__WHIZZLER_D\0\0\0\0";
pub(crate) const PATCH_DATA_SECTNAME: [u8; 16] = *b"__const\0\0\0\0\0\0\0\0\0";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchReport {
    pub functions_unchanged: usize,
    pub functions_patched_in_place: usize,
    pub functions_trampolined: usize,
    pub patch_segment_bytes: u64,
    pub code_signature_updated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatchOutcome {
    Patched(PatchReport),
    Fallback(String),
}

// ---------------------------------------------------------------------------
// Little-endian binary helpers
// ---------------------------------------------------------------------------

#[inline]
fn read_le_u32(buf: &[u8], off: usize) -> Result<u32, String> {
    let bytes: [u8; 4] = buf
        .get(off..off + 4)
        .ok_or_else(|| format!("out-of-bounds u32 read at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u32::from_le_bytes(bytes))
}

#[inline]
fn read_le_u64(buf: &[u8], off: usize) -> Result<u64, String> {
    let bytes: [u8; 8] = buf
        .get(off..off + 8)
        .ok_or_else(|| format!("out-of-bounds u64 read at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u64::from_le_bytes(bytes))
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
fn write_le_u64(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn align_up(v: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    (v + align - 1) & !(align - 1)
}

fn cstr_from_fixed(bytes: &[u8]) -> &str {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end]).unwrap_or("")
}

fn cstr_at(buf: &[u8], off: usize) -> &str {
    std::str::from_utf8(cstr_bytes_at(buf, off)).unwrap_or("")
}

#[inline]
pub(crate) fn cstr_bytes_at(buf: &[u8], off: usize) -> &[u8] {
    let Some(slice) = buf.get(off..) else {
        return b"";
    };
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    &slice[..end]
}

// ---------------------------------------------------------------------------
// Mach-O ARM64 executable representation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SegInfo {
    name: String,
    vmaddr: u64,
    fileoff: u64,
    filesize: u64,
}

#[derive(Debug, Clone)]
struct SectInfo {
    segname: String,
    sectname: String,
    addr: u64,
    size: u64,
    offset: u32,
    flags: u32,
    reserved1: u32,
    reserved2: u32,
}

#[derive(Debug, Clone)]
struct TextSlot {
    vmaddr: u64,
    fileoff: usize,
    slot_size: usize,
    /// Only the prepared index verifies that a text address has no aliases.
    #[cfg_attr(not(unix), allow(dead_code))]
    indexed_unique: bool,
}

struct ExeInfo {
    ncmds: u32,
    sizeofcmds: u32,
    first_section_fileoff: u64,
    text_vmaddr: u64,
    segments: Vec<SegInfo>,
    linkedit_idx: usize,
    existing_patch_seg_idx: Option<usize>,
    /// Defined non-STAB symbols -> vmaddr.
    sym_addrs: FxHashMap<String, u64>,
    /// Defined symbols in `__TEXT,__text` -> (vmaddr, fileoff, slot_size).
    text_slots: FxHashMap<String, TextSlot>,
    /// Indirectly bound `__TEXT,__stubs` symbols -> stub vmaddr.
    stub_addrs: FxHashMap<String, u64>,
    /// Indirectly bound `__got` (`S_NON_LAZY_SYMBOL_POINTERS`) symbols -> GOT slot vmaddr.
    got_addrs: FxHashMap<String, u64>,
    /// Indirectly bound `__thread_ptrs` (`S_THREAD_LOCAL_VARIABLE_POINTERS`) symbols (`None` = ambiguous).
    tlvp_addrs: FxHashMap<String, Option<u64>>,
    /// Unambiguous non-weak local `__thread_vars` (`S_THREAD_LOCAL_VARIABLES`) descriptors (`None` = ambiguous).
    tlv_var_addrs: FxHashMap<String, Option<u64>>,
}

pub(crate) const SYMIDX_MAGIC: &[u8; 8] = b"WZSYMIDX";
pub(crate) const SYMIDX_VERSION: u32 = 4;
pub(crate) const SYMIDX_HEADER_LEN: usize = 80;
pub(crate) const SYMIDX_ENTRY_LEN: usize = 32;
pub(crate) const SYMIDX_FLAG_IN_TEXT: u32 = 1 << 0;
pub(crate) const SYMIDX_FLAG_ALIASED_TEXT: u32 = 1 << 1;

#[inline]
pub(crate) fn fnv1a_64(bytes: &[u8]) -> u64 {
    wz_runtime::fnv1a64(bytes)
}

/// Write a compact sorted-by-hash symbol index beside a prepared executable so
/// subsequent mmap patches resolve `needed_syms` in O(K log N) (<1ms) instead
/// of scanning millions of `LC_SYMTAB` entries on every edit.
pub(crate) fn write_symbol_index_for_binary(
    buf: &[u8],
    signed_file_size: u64,
    symidx_path: &Path,
) -> Result<(), String> {
    if buf.len() < 32 || read_le_u32(buf, 0)? != macho::MH_MAGIC_64 {
        return Err("not 64-bit Mach-O".into());
    }
    let ncmds = read_le_u32(buf, 16)?;
    let mut sections: Vec<(String, String, u64, u64, u32)> = Vec::new();
    let mut symoff = 0usize;
    let mut nsyms = 0usize;
    let mut stroff = 0usize;
    let mut strsize = 0usize;
    let mut pos = 32usize;
    for _ in 0..ncmds {
        let cmd = read_le_u32(buf, pos)?;
        let cmdsize = read_le_u32(buf, pos + 4)? as usize;
        if cmd == macho::LC_SEGMENT_64 {
            let nsects = read_le_u32(buf, pos + 64)?;
            let mut spos = pos + 72;
            for _ in 0..nsects {
                let sectname = cstr_from_fixed(&buf[spos..spos + 16]).to_string();
                let segname = cstr_from_fixed(&buf[spos + 16..spos + 32]).to_string();
                let addr = read_le_u64(buf, spos + 32)?;
                let size = read_le_u64(buf, spos + 40)?;
                let flags = read_le_u32(buf, spos + 64)?;
                sections.push((segname, sectname, addr, size, flags));
                spos += 80;
            }
        } else if cmd == macho::LC_SYMTAB {
            symoff = read_le_u32(buf, pos + 8)? as usize;
            nsyms = read_le_u32(buf, pos + 12)? as usize;
            stroff = read_le_u32(buf, pos + 16)? as usize;
            strsize = read_le_u32(buf, pos + 20)? as usize;
        }
        pos += cmdsize;
    }
    let text_idx = sections
        .iter()
        .position(|(seg, sect, ..)| seg == "__TEXT" && sect == "__text")
        .ok_or_else(|| "no __TEXT,__text".to_string())?;
    let text_addr = sections[text_idx].2;
    let text_end = text_addr + sections[text_idx].3;
    let text_sect_num = (text_idx + 1) as u8;
    if nsyms == 0 || symoff + nsyms * 16 > buf.len() || stroff + strsize > buf.len() {
        return Err("invalid LC_SYMTAB".into());
    }

    let mut all_text_addrs: Vec<u64> = Vec::new();
    // Map each `__TEXT,__text` address to `Some(first_name)` when uniquely named, or
    // `None` once two distinct non-empty symbol names share that address (aliased).
    let mut text_addr_owner: FxHashMap<u64, Option<&[u8]>> = FxHashMap::default();
    let mut raw_entries: Vec<(u64, u32, u32, bool, bool, u64)> = Vec::new();
    for i in 0..nsyms {
        let off = symoff + i * 16;
        let n_type = buf[off + 4];
        if (n_type & macho::N_STAB) != 0 || (n_type & macho::N_TYPE) != macho::N_SECT {
            continue;
        }
        let n_sect = buf[off + 5];
        let n_desc = u16::from_le_bytes([buf[off + 6], buf[off + 7]]);
        let n_value = u64::from_le_bytes(buf[off + 8..off + 16].try_into().unwrap());
        let in_text = n_sect == text_sect_num && n_value >= text_addr && n_value < text_end;
        if in_text {
            all_text_addrs.push(n_value);
        }
        let n_strx = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        let Some(name_bytes) = tls::strtab_cstr_bytes(buf, stroff, strsize, n_strx as usize) else {
            continue;
        };
        if name_bytes.is_empty() {
            continue;
        }
        if in_text {
            text_addr_owner
                .entry(n_value)
                .and_modify(|owner| {
                    if let Some(first) = *owner
                        && first != name_bytes
                    {
                        *owner = None;
                    }
                })
                .or_insert(Some(name_bytes));
        }
        let is_tlv_var = !in_text
            && (n_desc & macho::N_WEAK_DEF) == 0
            && n_sect > 0
            && sections
                .get((n_sect - 1) as usize)
                .is_some_and(|s| tls::is_valid_tlv_descriptor_parts(s.4, s.2, s.3, n_value));
        raw_entries.push((fnv1a_64(name_bytes), n_strx, i as u32, in_text, is_tlv_var, n_value));
    }
    all_text_addrs.sort_unstable();
    all_text_addrs.dedup();
    raw_entries.sort_unstable_by_key(|&(h, ..)| h);

    let digest = tls::symtab_digest(buf, symoff, nsyms, stroff, strsize)
        .ok_or_else(|| "invalid LC_SYMTAB".to_string())?;
    let mut out = Vec::with_capacity(SYMIDX_HEADER_LEN + raw_entries.len() * SYMIDX_ENTRY_LEN);
    out.extend_from_slice(SYMIDX_MAGIC);
    out.extend_from_slice(&SYMIDX_VERSION.to_le_bytes());
    out.extend_from_slice(&(raw_entries.len() as u32).to_le_bytes());
    out.extend_from_slice(&signed_file_size.to_le_bytes());
    out.extend_from_slice(&(symoff as u64).to_le_bytes());
    out.extend_from_slice(&(nsyms as u64).to_le_bytes());
    out.extend_from_slice(&(stroff as u64).to_le_bytes());
    out.extend_from_slice(&digest);
    for (h, n_strx, sym_idx, in_text, is_tlv_var, n_value) in raw_entries {
        let mut flags = if is_tlv_var { tls::SYMIDX_FLAG_TLV_VAR } else { 0u32 };
        let slot_size: u32 = if in_text {
            flags |= SYMIDX_FLAG_IN_TEXT;
            if matches!(text_addr_owner.get(&n_value), Some(None)) {
                flags |= SYMIDX_FLAG_ALIASED_TEXT;
            }
            let next_addr = match all_text_addrs.binary_search(&n_value) {
                Ok(idx) if idx + 1 < all_text_addrs.len() => all_text_addrs[idx + 1],
                _ => text_end,
            };
            (next_addr - n_value).min(u32::MAX as u64) as u32
        } else {
            0
        };
        out.extend_from_slice(&h.to_le_bytes());
        out.extend_from_slice(&n_strx.to_le_bytes());
        out.extend_from_slice(&slot_size.to_le_bytes());
        out.extend_from_slice(&n_value.to_le_bytes());
        out.extend_from_slice(&flags.to_le_bytes());
        out.extend_from_slice(&sym_idx.to_le_bytes());
    }
    let tmp = symidx_path.with_extension(format!("symidx.tmp-{}", std::process::id()));
    if std::fs::write(&tmp, &out).is_ok() {
        let _ = std::fs::rename(&tmp, symidx_path);
    } else {
        let _ = std::fs::remove_file(&tmp);
    }
    Ok(())
}

/// Try to resolve `needed_syms` via a prebuilt `.symidx` mmap file in O(K log N).
/// Returns `true` if the index header matched this binary and resolved all lookups.
#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn lookup_needed_via_symbol_index(
    buf: &[u8],
    symidx_path: &Path,
    symoff: usize,
    nsyms: usize,
    stroff: usize,
    strsize: usize,
    text_addr: u64,
    text_offset: u32,
    sections: &[SectInfo],
    filter: &FxHashSet<&[u8]>,
    sym_addrs: &mut FxHashMap<String, u64>,
    text_slots: &mut FxHashMap<String, TextSlot>,
    tlv_var_addrs: &mut FxHashMap<String, Option<u64>>,
) -> bool {
    let Ok(idx_mmap) = MmapRo::open(symidx_path) else {
        return false;
    };
    let idx = idx_mmap.as_slice();
    if idx.len() < SYMIDX_HEADER_LEN || &idx[0..8] != SYMIDX_MAGIC {
        return false;
    }
    let version = u32::from_le_bytes(idx[8..12].try_into().unwrap());
    let count = u32::from_le_bytes(idx[12..16].try_into().unwrap()) as usize;
    let bin_size = u64::from_le_bytes(idx[16..24].try_into().unwrap()) as usize;
    let idx_symoff = u64::from_le_bytes(idx[24..32].try_into().unwrap()) as usize;
    let idx_nsyms = u64::from_le_bytes(idx[32..40].try_into().unwrap()) as usize;
    let idx_stroff = u64::from_le_bytes(idx[40..48].try_into().unwrap()) as usize;
    let expected_len = count
        .checked_mul(SYMIDX_ENTRY_LEN)
        .and_then(|n| SYMIDX_HEADER_LEN.checked_add(n));
    let Some(digest) = tls::symtab_digest(buf, symoff, nsyms, stroff, strsize) else {
        return false;
    };
    if version != SYMIDX_VERSION
        || bin_size != buf.len()
        || idx_symoff != symoff
        || idx_nsyms != nsyms
        || idx_stroff != stroff
        || expected_len != Some(idx.len())
        || &idx[48..80] != digest.as_slice()
    {
        return false;
    }
    let entries = &idx[SYMIDX_HEADER_LEN..];
    let entry_hash = |i: usize| -> u64 {
        let o = i * SYMIDX_ENTRY_LEN;
        u64::from_le_bytes(entries[o..o + 8].try_into().unwrap())
    };
    for &sym_bytes in filter {
        let target_h = fnv1a_64(sym_bytes);
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if entry_hash(mid) < target_h {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let mut i = lo;
        while i < count && entry_hash(i) == target_h {
            let o = i * SYMIDX_ENTRY_LEN;
            let n_strx = u32::from_le_bytes(entries[o + 8..o + 12].try_into().unwrap()) as usize;
            if tls::strtab_cstr_bytes(buf, stroff, strsize, n_strx) == Some(sym_bytes) {
                let slot_size =
                    u32::from_le_bytes(entries[o + 12..o + 16].try_into().unwrap()) as usize;
                let n_value = u64::from_le_bytes(entries[o + 16..o + 24].try_into().unwrap());
                let flags = u32::from_le_bytes(entries[o + 24..o + 28].try_into().unwrap());
                let sym_idx = u32::from_le_bytes(entries[o + 28..o + 32].try_into().unwrap()) as usize;
                let is_tlv_var = (flags & tls::SYMIDX_FLAG_TLV_VAR) != 0;
                if is_tlv_var && !tls::verify_symidx_tlv_entry(buf, symoff, nsyms, sections, sym_idx, n_strx, n_value) {
                    sym_addrs.clear(); text_slots.clear(); tlv_var_addrs.clear();
                    return false;
                }
                if let Ok(name_str) = std::str::from_utf8(sym_bytes) {
                    let name = name_str.to_string();
                    let distinct =
                        tls::record_sym(sym_addrs, tlv_var_addrs, name.clone(), n_value, is_tlv_var);
                    if !distinct && let Some(slot) = text_slots.get_mut(&name) {
                        slot.indexed_unique = false;
                    }
                    if (flags & SYMIDX_FLAG_IN_TEXT) != 0 && slot_size > 0 {
                        let Some(slot) = TextSlot::indexed(text_addr, text_offset, n_value,
                            slot_size, distinct && flags == SYMIDX_FLAG_IN_TEXT, buf.len()) else {
                            sym_addrs.clear(); text_slots.clear(); tlv_var_addrs.clear();
                            return false;
                        };
                        text_slots.insert(name, slot);
                    }
                }
            }
            i += 1;
        }
    }
    true
}

fn parse_executable(buf: &[u8]) -> Result<ExeInfo, String> {
    parse_executable_needed(buf, None, None)
}

/// Parse Mach-O executable headers and symbol tables. When `needed_syms` is `Some`,
/// only symbols in `needed_syms` allocate `String`s (avoiding ~500k heap allocations
/// on large debug binaries while still computing exact `text_slots` sizes via sorted `u64`s).
fn parse_executable_needed(
    buf: &[u8],
    needed_syms: Option<&FxHashSet<&[u8]>>,
    symidx_path: Option<&Path>,
) -> Result<ExeInfo, String> {
    if buf.len() < 32 {
        return Err("binary too small for mach_header_64".into());
    }
    let magic = read_le_u32(buf, 0)?;
    if magic != macho::MH_MAGIC_64 {
        return Err(format!("not a 64-bit little-endian Mach-O (magic {magic:#x})"));
    }
    let cputype = read_le_u32(buf, 4)?;
    if cputype != macho::CPU_TYPE_ARM64 {
        return Err(format!("not ARM64 Mach-O (cputype {cputype:#x})"));
    }
    let filetype = read_le_u32(buf, 12)?;
    if filetype != macho::MH_EXECUTE {
        return Err(format!("not an executable Mach-O (filetype {filetype:#x})"));
    }
    let ncmds = read_le_u32(buf, 16)?;
    let sizeofcmds = read_le_u32(buf, 20)?;
    if 32 + sizeofcmds as usize > buf.len() {
        return Err("load commands exceed file size".into());
    }

    let mut segments = Vec::new();
    let mut sections: Vec<SectInfo> = Vec::new();
    let mut first_section_fileoff = u64::MAX;
    let mut symoff = 0usize;
    let mut nsyms = 0usize;
    let mut stroff = 0usize;
    let mut strsize = 0usize;
    let mut indirectsymoff = 0usize;
    let mut nindirectsyms = 0usize;

    let mut pos = 32usize;
    for _ in 0..ncmds {
        let cmd = read_le_u32(buf, pos)?;
        let cmdsize = read_le_u32(buf, pos + 4)? as usize;
        if cmdsize < 8 || pos + cmdsize > 32 + sizeofcmds as usize {
            return Err(format!("invalid load command size {cmdsize} at {pos:#x}"));
        }
        match cmd {
            macho::LC_SEGMENT_64 => {
                if cmdsize < 72 {
                    return Err("truncated LC_SEGMENT_64".into());
                }
                let name = cstr_from_fixed(&buf[pos + 8..pos + 24]).to_string();
                let vmaddr = read_le_u64(buf, pos + 24)?;
                let fileoff = read_le_u64(buf, pos + 40)?;
                let filesize = read_le_u64(buf, pos + 48)?;
                let nsects = read_le_u32(buf, pos + 64)?;
                segments.push(SegInfo {
                    name,
                    vmaddr,
                    fileoff,
                    filesize,
                });
                let mut spos = pos + 72;
                for _ in 0..nsects {
                    if spos + 80 > pos + cmdsize {
                        return Err("truncated section_64".into());
                    }
                    let sectname = cstr_from_fixed(&buf[spos..spos + 16]).to_string();
                    let segname = cstr_from_fixed(&buf[spos + 16..spos + 32]).to_string();
                    let addr = read_le_u64(buf, spos + 32)?;
                    let size = read_le_u64(buf, spos + 40)?;
                    let offset = read_le_u32(buf, spos + 48)?;
                    let flags = read_le_u32(buf, spos + 64)?;
                    let reserved1 = read_le_u32(buf, spos + 68)?;
                    let reserved2 = read_le_u32(buf, spos + 72)?;
                    if offset != 0 && (offset as u64) < first_section_fileoff {
                        first_section_fileoff = offset as u64;
                    }
                    sections.push(SectInfo {
                        segname,
                        sectname,
                        addr,
                        size,
                        offset,
                        flags,
                        reserved1,
                        reserved2,
                    });
                    spos += 80;
                }
            }
            macho::LC_SYMTAB => {
                symoff = read_le_u32(buf, pos + 8)? as usize;
                nsyms = read_le_u32(buf, pos + 12)? as usize;
                stroff = read_le_u32(buf, pos + 16)? as usize;
                strsize = read_le_u32(buf, pos + 20)? as usize;
            }
            macho::LC_DYSYMTAB => {
                indirectsymoff = read_le_u32(buf, pos + 56)? as usize;
                nindirectsyms = read_le_u32(buf, pos + 60)? as usize;
            }
            _ => {}
        }
        pos += cmdsize;
    }

    let linkedit_idx = segments
        .iter()
        .position(|s| s.name == "__LINKEDIT")
        .ok_or_else(|| "executable has no __LINKEDIT segment".to_string())?;
    let existing_patch_seg_idx = segments.iter().position(|s| s.name == "__WHIZZLER_P");

    let text_sect_idx = sections
        .iter()
        .position(|s| s.segname == "__TEXT" && s.sectname == "__text")
        .ok_or_else(|| "executable has no __TEXT,__text section".to_string())?;
    let text_sect = &sections[text_sect_idx];
    let text_sect_num = (text_sect_idx + 1) as u8;

    let mut sym_addrs = FxHashMap::default();
    let mut text_slots = FxHashMap::default();
    let mut tlv_var_addrs: FxHashMap<String, Option<u64>> = FxHashMap::default();
    let text_end = text_sect.addr + text_sect.size;

    if nsyms > 0 && symoff + nsyms * 16 <= buf.len() && stroff + strsize <= buf.len() {
        #[cfg(unix)]
        let used_symidx = if let (Some(filter), Some(idx_path)) = (needed_syms, symidx_path) {
            lookup_needed_via_symbol_index(
                buf, idx_path, symoff, nsyms, stroff, strsize, text_sect.addr, text_sect.offset,
                &sections, filter, &mut sym_addrs, &mut text_slots, &mut tlv_var_addrs,
            )
        } else {
            false
        };
        #[cfg(not(unix))]
        let used_symidx = {
            let _ = symidx_path;
            false
        };

        if used_symidx {
            // Resolved in O(K log N) via prebuilt `.symidx`.
        } else if let Some(filter) = needed_syms
            && nsyms >= 32_768
        {
            let mut first_ok = [false; 256];
            for &s in filter {
                if let Some(&b) = s.first() {
                    first_ok[b as usize] = true;
                }
            }
            let nthreads = std::thread::available_parallelism()
                .map(|n| n.get().clamp(1, 8))
                .unwrap_or(4);
            let chunk = nsyms.div_ceil(nthreads);

            type SymScanPartial = (Vec<(String, u64, bool)>, Vec<(u64, String)>);
            let sections_ref = &sections;
            let partials: Vec<SymScanPartial> = std::thread::scope(|s| {
                let handles: Vec<_> = (0..nthreads)
                    .map(|tid| {
                        let start = tid * chunk;
                        let end = (start + chunk).min(nsyms);
                        let first_ok = &first_ok;
                        s.spawn(move || {
                            let mut local_syms = Vec::new();
                            let mut local_text = Vec::new();
                            for i in start..end {
                                let off = symoff + i * 16;
                                let n_type = buf[off + 4];
                                if (n_type & macho::N_STAB) != 0
                                    || (n_type & macho::N_TYPE) != macho::N_SECT
                                {
                                    continue;
                                }
                                let n_strx =
                                    u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
                                        as usize;
                                if n_strx >= strsize {
                                    continue;
                                }
                                let first = buf[stroff + n_strx];
                                if first == 0 || !first_ok[first as usize] {
                                    continue;
                                }
                                let Some(name_bytes) = tls::strtab_cstr_bytes(buf, stroff, strsize, n_strx) else {
                                    continue;
                                };
                                if !filter.contains(name_bytes) {
                                    continue;
                                }
                                let n_sect = buf[off + 5];
                                let n_desc = u16::from_le_bytes([buf[off + 6], buf[off + 7]]);
                                let n_value =
                                    u64::from_le_bytes(buf[off + 8..off + 16].try_into().unwrap());
                                let in_text = n_sect == text_sect_num
                                    && n_value >= text_sect.addr
                                    && n_value < text_end;
                                let is_tlv_var = !in_text
                                    && tls::is_tlv_var_sect_sym(sections_ref, n_sect, n_desc, n_value);
                                if let Ok(name_str) = std::str::from_utf8(name_bytes) {
                                    let name = name_str.to_string();
                                    local_syms.push((name.clone(), n_value, is_tlv_var));
                                    if in_text {
                                        local_text.push((n_value, name));
                                    }
                                }
                            }
                            (local_syms, local_text)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            let mut kept_text_syms: Vec<(u64, String)> = Vec::new();
            for (local_syms, local_text) in partials {
                for (name, addr, is_tlv_var) in local_syms {
                    tls::record_sym(&mut sym_addrs, &mut tlv_var_addrs, name, addr, is_tlv_var);
                }
                kept_text_syms.extend(local_text);
            }

            if !kept_text_syms.is_empty() {
                let target_addrs: Vec<u64> = kept_text_syms.iter().map(|(a, _)| *a).collect();
                let next_per_thread: Vec<Vec<u64>> = std::thread::scope(|s| {
                    let handles: Vec<_> = (0..nthreads)
                        .map(|tid| {
                            let start = tid * chunk;
                            let end = (start + chunk).min(nsyms);
                            let targets = &target_addrs;
                            s.spawn(move || {
                                let mut nexts = vec![text_end; targets.len()];
                                for i in start..end {
                                    let off = symoff + i * 16;
                                    let n_type = buf[off + 4];
                                    if (n_type & macho::N_STAB) != 0
                                        || (n_type & macho::N_TYPE) != macho::N_SECT
                                    {
                                        continue;
                                    }
                                    if buf[off + 5] != text_sect_num {
                                        continue;
                                    }
                                    let n_value = u64::from_le_bytes(
                                        buf[off + 8..off + 16].try_into().unwrap(),
                                    );
                                    if n_value < text_sect.addr || n_value >= text_end {
                                        continue;
                                    }
                                    for (j, &t) in targets.iter().enumerate() {
                                        if n_value > t && n_value < nexts[j] {
                                            nexts[j] = n_value;
                                        }
                                    }
                                }
                                nexts
                            })
                        })
                        .collect();
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let mut merged_next = vec![text_end; target_addrs.len()];
                for v in next_per_thread {
                    for (j, val) in v.into_iter().enumerate() {
                        if val < merged_next[j] {
                            merged_next[j] = val;
                        }
                    }
                }
                for ((addr, name), next_addr) in kept_text_syms.into_iter().zip(merged_next) {
                    let slot_size = (next_addr - addr) as usize;
                    let fileoff = text_sect.offset as usize + (addr - text_sect.addr) as usize;
                    text_slots.insert(
                        name,
                        TextSlot {
                            vmaddr: addr,
                            fileoff,
                            slot_size,
                            indexed_unique: false,
                        },
                    );
                }
            }
        } else {
            let mut all_text_addrs: Vec<u64> = Vec::new();
            let mut kept_text_syms: Vec<(u64, String)> = Vec::new();
            for i in 0..nsyms {
                let off = symoff + i * 16;
                let n_type = buf[off + 4];
                if (n_type & macho::N_STAB) != 0 || (n_type & macho::N_TYPE) != macho::N_SECT {
                    continue;
                }
                let n_sect = buf[off + 5];
                let n_desc = u16::from_le_bytes([buf[off + 6], buf[off + 7]]);
                let n_value = read_le_u64(buf, off + 8)?;
                let in_text =
                    n_sect == text_sect_num && n_value >= text_sect.addr && n_value < text_end;
                if in_text {
                    all_text_addrs.push(n_value);
                }
                let n_strx = read_le_u32(buf, off)? as usize;
                let Some(name_bytes) = tls::strtab_cstr_bytes(buf, stroff, strsize, n_strx) else {
                    continue;
                };
                if name_bytes.is_empty() {
                    continue;
                }
                if let Some(filter) = needed_syms
                    && !filter.contains(name_bytes)
                {
                    continue;
                }
                if let Ok(name_str) = std::str::from_utf8(name_bytes) {
                    let name = name_str.to_string();
                    let is_tlv_var =
                        !in_text && tls::is_tlv_var_sect_sym(&sections, n_sect, n_desc, n_value);
                    tls::record_sym(&mut sym_addrs, &mut tlv_var_addrs, name.clone(), n_value, is_tlv_var);
                    if in_text {
                        kept_text_syms.push((n_value, name));
                    }
                }
            }

            all_text_addrs.sort_unstable();
            all_text_addrs.dedup();
            for (addr, name) in kept_text_syms {
                let next_addr = match all_text_addrs.binary_search(&addr) {
                    Ok(idx) if idx + 1 < all_text_addrs.len() => all_text_addrs[idx + 1],
                    _ => text_end,
                };
                let slot_size = (next_addr - addr) as usize;
                let fileoff = text_sect.offset as usize + (addr - text_sect.addr) as usize;
                text_slots.insert(
                    name,
                    TextSlot {
                        vmaddr: addr,
                        fileoff,
                        slot_size,
                        indexed_unique: false,
                    },
                );
            }
        }
    }

    let skip_indirect = needed_syms.is_some_and(|filter| {
        !filter.is_empty()
            && filter
                .iter()
                .all(|s| std::str::from_utf8(s).is_ok_and(|n| sym_addrs.contains_key(n)))
    });
    let indirect = tls::parse_indirect_addrs(
        buf, &sections, symoff, nsyms, stroff, strsize, indirectsymoff, nindirectsyms,
        needed_syms, skip_indirect,
    )?;

    let text_vmaddr = segments
        .iter()
        .find(|s| s.name == "__TEXT")
        .map(|s| s.vmaddr)
        .ok_or_else(|| "executable has no __TEXT segment".to_string())?;

    Ok(ExeInfo {
        ncmds,
        sizeofcmds,
        first_section_fileoff,
        text_vmaddr,
        segments,
        linkedit_idx,
        existing_patch_seg_idx,
        sym_addrs,
        text_slots,
        stub_addrs: indirect.stub_addrs,
        got_addrs: indirect.got_addrs,
        tlvp_addrs: indirect.tlvp_addrs,
        tlv_var_addrs,
    })
}

// ---------------------------------------------------------------------------
// Relocatable `.o` Mach-O ARM64 parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ObjReloc {
    offset: usize,
    r_type: u8,
    r_length: u8,
    r_pcrel: bool,
    target: ObjRelocTarget,
    addend: i64,
}

#[derive(Debug, Clone)]
enum ObjRelocTarget {
    Symbol(String),
    LocalRodata { sect_idx: usize, offset: usize },
    LocalConstData { sect_idx: usize, offset: usize },
    LocalText(String),
}

#[derive(Debug, Clone)]
struct ObjFunc {
    name: String,
    is_external: bool,
    code: Vec<u8>,
    relocs: Vec<ObjReloc>,
    uses_local_rodata: bool,
    uses_local_const_data: bool,
}

#[derive(Debug, Clone)]
struct ObjRodataSect {
    sect_idx: usize,
    bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
struct DataReloc {
    offset: usize,
    target: ObjRelocTarget,
    addend: i64,
}

#[derive(Debug, Clone)]
struct ObjConstDataSect {
    sect_idx: usize,
    bytes: Vec<u8>,
    relocs: Vec<DataReloc>,
}

struct ParsedObject {
    unwind: Option<unwind::ObjUnwindTable>,
    funcs: Vec<ObjFunc>,
    rodata_sects: Vec<ObjRodataSect>,
    const_data_sects: Vec<ObjConstDataSect>,
}

fn is_rodata_section(segname: &str, sectname: &str) -> bool {
    segname == "__TEXT"
        && matches!(
            sectname,
            "__const" | "__cstring" | "__literal4" | "__literal8" | "__literal16"
        )
}

fn is_const_data_section(segname: &str, sectname: &str) -> bool {
    (segname == "__DATA" || segname == "__DATA_CONST") && sectname == "__const"
}

fn is_ignorable_section(segname: &str, sectname: &str) -> bool {
    // `__gcc_except_tab` (LSDA) is handled by `unwind::ObjUnwindTable` and never dropped.
    segname == "__DWARF"
        || sectname == "__compact_unwind"
        || sectname == "__eh_frame"
        || sectname == "__llvm_addrsig"
        || sectname == "__addrsig"
        || sectname == "__cg_profile"
}

fn parse_object_file(buf: &[u8], require_unwind: bool) -> Result<ParsedObject, String> {
    if buf.len() < 32 {
        return Err("object file too small".into());
    }
    if read_le_u32(buf, 0)? != macho::MH_MAGIC_64 {
        return Err("object file is not 64-bit Mach-O".into());
    }
    if read_le_u32(buf, 4)? != macho::CPU_TYPE_ARM64 {
        return Err("object file is not ARM64".into());
    }
    if read_le_u32(buf, 12)? != macho::MH_OBJECT {
        return Err("input is not a relocatable Mach-O object".into());
    }

    let ncmds = read_le_u32(buf, 16)?;
    let _sizeofcmds = read_le_u32(buf, 20)?;
    let mut sections: Vec<(String, String, u64, u64, usize, usize, usize)> = Vec::new();
    let mut symoff = 0usize;
    let mut nsyms = 0usize;
    let mut stroff = 0usize;
    let mut strsize = 0usize;

    let mut pos = 32usize;
    for _ in 0..ncmds {
        let cmd = read_le_u32(buf, pos)?;
        let cmdsize = read_le_u32(buf, pos + 4)? as usize;
        match cmd {
            macho::LC_SEGMENT_64 => {
                let nsects = read_le_u32(buf, pos + 64)?;
                let mut spos = pos + 72;
                for _ in 0..nsects {
                    let sectname = cstr_from_fixed(&buf[spos..spos + 16]).to_string();
                    let segname = cstr_from_fixed(&buf[spos + 16..spos + 32]).to_string();
                    let addr = read_le_u64(buf, spos + 32)?;
                    let size = read_le_u64(buf, spos + 40)?;
                    let offset = read_le_u32(buf, spos + 48)? as usize;
                    let reloff = read_le_u32(buf, spos + 56)? as usize;
                    let nreloc = read_le_u32(buf, spos + 60)? as usize;
                    sections.push((segname, sectname, addr, size, offset, reloff, nreloc));
                    spos += 80;
                }
            }
            macho::LC_SYMTAB => {
                symoff = read_le_u32(buf, pos + 8)? as usize;
                nsyms = read_le_u32(buf, pos + 12)? as usize;
                stroff = read_le_u32(buf, pos + 16)? as usize;
                strsize = read_le_u32(buf, pos + 20)? as usize;
            }
            _ => {}
        }
        pos += cmdsize;
    }

    struct ObjSym {
        name: String,
        n_type: u8,
        n_sect: u8,
        n_value: u64,
    }
    if nsyms > 0 && nsyms.checked_mul(16).and_then(|n| symoff.checked_add(n)).is_none_or(|e| e > buf.len()) {
        return Err("object LC_SYMTAB out of bounds".into());
    }
    let mut syms = Vec::with_capacity(nsyms);
    for i in 0..nsyms {
        let off = symoff + i * 16;
        let n_strx = read_le_u32(buf, off)? as usize;
        let n_type = buf[off + 4];
        let n_sect = buf[off + 5];
        let n_value = read_le_u64(buf, off + 8)?;
        let name = if (n_type & macho::N_STAB) == 0 {
            let bytes = tls::strtab_cstr_bytes(buf, stroff, strsize, n_strx)
                .ok_or_else(|| format!("object symbol {i} has invalid string offset {n_strx:#x}"))?;
            std::str::from_utf8(bytes)
                .map_err(|_| format!("object symbol {i} has non-UTF-8 name"))?
                .to_string()
        } else {
            String::new()
        };
        syms.push(ObjSym {
            name,
            n_type,
            n_sect,
            n_value,
        });
    }

    let has_except_tab = sections
        .iter()
        .any(|(seg, sect, _, sz, ..)| seg == "__TEXT" && sect == "__gcc_except_tab" && *sz > 0);
    let mut text_sect_idx: Option<usize> = None;
    let mut rodata_sects = Vec::new();
    let mut const_data_indices: Vec<usize> = Vec::new();
    for (idx, (seg, sect, _addr, size, offset, _reloff, nreloc)) in sections.iter().enumerate() {
        if seg == "__TEXT" && sect == "__text" {
            if text_sect_idx.replace(idx).is_some() {
                return Err("object file has multiple __TEXT,__text sections".into());
            }
        } else if is_rodata_section(seg, sect) {
            if *nreloc > 0 {
                return Err(format!("read-only section {seg},{sect} has relocations"));
            }
            let bytes = buf
                .get(*offset..*offset + *size as usize)
                .ok_or_else(|| format!("rodata section {seg},{sect} out of bounds"))?
                .to_vec();
            rodata_sects.push(ObjRodataSect {
                sect_idx: idx,
                bytes,
            });
        } else if is_const_data_section(seg, sect) {
            if *size > 0 {
                const_data_indices.push(idx);
            }
        } else if is_ignorable_section(seg, sect)
            || (seg == "__TEXT" && sect == "__gcc_except_tab")
        {
            // Unwind metadata (`__compact_unwind`/`__eh_frame`/`__gcc_except_tab`) is parsed below.
        } else if *size > 0 {
            return Err(format!(
                "unsupported non-empty section {seg},{sect} ({size} bytes)"
            ));
        }
    }

    let Some(text_idx) = text_sect_idx else {
        return Ok(ParsedObject {
            unwind: None,
            funcs: Vec::new(),
            rodata_sects,
            const_data_sects: Vec::new(),
        });
    };
    let (_, _, text_addr, text_size, text_off, text_reloff, text_nreloc) = sections[text_idx];
    let text_bytes = buf
        .get(text_off..text_off + text_size as usize)
        .ok_or_else(|| "__TEXT,__text out of bounds".to_string())?;
    let text_sect_num = (text_idx + 1) as u8;

    let mut text_defs: Vec<(usize, String, bool)> = Vec::new();
    for s in &syms {
        if (s.n_type & macho::N_STAB) == 0
            && (s.n_type & macho::N_TYPE) == macho::N_SECT
            && s.n_sect == text_sect_num
            && s.n_value >= text_addr
            && s.n_value <= text_addr + text_size
            && !s.name.is_empty()
            && !s.name.starts_with("ltmp")
            && !s.name.starts_with('L')
        {
            text_defs.push(((s.n_value - text_addr) as usize, s.name.clone(), (s.n_type & macho::N_EXT) != 0));
        }
    }
    text_defs.sort_by_key(|(off, ..)| *off);

    let mut const_data_sects = Vec::with_capacity(const_data_indices.len());
    for cidx in const_data_indices {
        let (ref cseg, ref csect, _caddr, csize, coff, creloff, cnreloc) = sections[cidx];
        let cbytes = buf
            .get(coff..coff + csize as usize)
            .ok_or_else(|| format!("const data section {cseg},{csect} out of bounds"))?
            .to_vec();
        let mut drelocs = Vec::with_capacity(cnreloc);
        for i in 0..cnreloc {
            let roff = creloff + i * 8;
            let r_address = read_le_u32(buf, roff)? as usize;
            let r_info = read_le_u32(buf, roff + 4)?;
            let r_symbolnum = (r_info & 0x00FF_FFFF) as usize;
            let r_pcrel = ((r_info >> 24) & 1) != 0;
            let r_length = ((r_info >> 25) & 3) as u8;
            let r_extern = ((r_info >> 27) & 1) != 0;
            let r_type = ((r_info >> 28) & 0xF) as u8;

            if r_type != macho::ARM64_RELOC_UNSIGNED || r_length != 3 || r_pcrel {
                return Err(format!(
                    "unsupported relocation in {cseg},{csect}: type={r_type} len={r_length} pcrel={r_pcrel}"
                ));
            }
            if (r_address & 7) != 0 || r_address + 8 > cbytes.len() {
                return Err(format!(
                    "unaligned or out-of-bounds 64-bit relocation at {r_address:#x} in {cseg},{csect}"
                ));
            }
            let inline_val = read_le_u64(&cbytes, r_address)?;
            let (target, addend) = if r_extern {
                let sym = syms.get(r_symbolnum).ok_or_else(|| {
                    format!("data reloc symbol index {r_symbolnum} out of bounds")
                })?;
                let tgt = if (sym.n_type & macho::N_TYPE) == macho::N_SECT && sym.n_sect > 0 {
                    let sidx = (sym.n_sect - 1) as usize;
                    let (ref seg, ref sect, saddr, _, _, _, _) = sections[sidx];
                    if is_rodata_section(seg, sect) {
                        ObjRelocTarget::LocalRodata {
                            sect_idx: sidx,
                            offset: (sym.n_value - saddr) as usize,
                        }
                    } else if is_const_data_section(seg, sect) {
                        ObjRelocTarget::LocalConstData {
                            sect_idx: sidx,
                            offset: (sym.n_value - saddr) as usize,
                        }
                    } else if sidx == text_idx {
                        ObjRelocTarget::LocalText(sym.name.clone())
                    } else {
                        ObjRelocTarget::Symbol(sym.name.clone())
                    }
                } else {
                    ObjRelocTarget::Symbol(sym.name.clone())
                };
                (tgt, inline_val as i64)
            } else {
                if r_symbolnum == 0 || r_symbolnum > sections.len() {
                    return Err(format!(
                        "non-extern data reloc section {r_symbolnum} out of bounds"
                    ));
                }
                let sidx = r_symbolnum - 1;
                let (ref seg, ref sect, saddr, _, _, _, _) = sections[sidx];
                if inline_val < saddr {
                    return Err(format!(
                        "non-extern data reloc value {inline_val:#x} below section {seg},{sect} addr {saddr:#x}"
                    ));
                }
                let off_in_sect = (inline_val - saddr) as usize;
                let tgt = if is_rodata_section(seg, sect) {
                    ObjRelocTarget::LocalRodata {
                        sect_idx: sidx,
                        offset: off_in_sect,
                    }
                } else if is_const_data_section(seg, sect) {
                    ObjRelocTarget::LocalConstData {
                        sect_idx: sidx,
                        offset: off_in_sect,
                    }
                } else if sidx == text_idx {
                    let fname = text_defs
                        .iter()
                        .find(|(off, ..)| *off == off_in_sect)
                        .map(|(_, name, _)| name.clone())
                        .ok_or_else(|| {
                            format!("non-extern data reloc into __text+{off_in_sect:#x} has no symbol")
                        })?;
                    ObjRelocTarget::LocalText(fname)
                } else {
                    return Err(format!(
                        "unsupported non-extern data reloc targeting {seg},{sect}"
                    ));
                };
                (tgt, 0i64)
            };
            drelocs.push(DataReloc {
                offset: r_address,
                target,
                addend,
            });
        }
        drelocs.sort_by_key(|r| r.offset);
        const_data_sects.push(ObjConstDataSect {
            sect_idx: cidx,
            bytes: cbytes,
            relocs: drelocs,
        });
    }

    struct RawReloc {
        r_addr: usize,
        r_type: u8,
        r_length: u8,
        r_pcrel: bool,
        target: ObjRelocTarget,
        addend: i64,
    }
    let mut raw_relocs: Vec<RawReloc> = Vec::new();
    let mut tlv_reloc_addrs: Vec<usize> = Vec::new();
    let mut pending_addend: Option<i64> = None;

    for i in 0..text_nreloc {
        let roff = text_reloff + i * 8;
        let r_address = read_le_u32(buf, roff)? as usize;
        let r_info = read_le_u32(buf, roff + 4)?;
        let r_symbolnum = (r_info & 0x00FF_FFFF) as usize;
        let r_pcrel = ((r_info >> 24) & 1) != 0;
        let r_length = ((r_info >> 25) & 3) as u8;
        let r_extern = ((r_info >> 27) & 1) != 0;
        let r_type = ((r_info >> 28) & 0xF) as u8;

        if r_type == macho::ARM64_RELOC_ADDEND {
            let raw = (r_symbolnum as i32) << 8 >> 8;
            pending_addend = Some(raw as i64);
            continue;
        }

        let has_addend = pending_addend.is_some();
        let addend = pending_addend.take().unwrap_or(0);

        let target = if tls::is_tlv_reloc(r_type) {
            let sym = syms.get(r_symbolnum).map(|s| (s.name.as_str(), s.n_type, s.n_value));
            let tgt = tls::validate_obj_tlv_reloc(
                r_address, text_bytes.len(), r_type, r_length, r_pcrel, r_extern, has_addend, addend, sym,
            )?;
            tlv_reloc_addrs.push(r_address);
            tgt
        } else if r_extern {
            let sym = syms
                .get(r_symbolnum)
                .ok_or_else(|| format!("reloc symbol index {r_symbolnum} out of bounds"))?;
            if (sym.n_type & macho::N_TYPE) == macho::N_SECT && sym.n_sect > 0 {
                let sidx = (sym.n_sect - 1) as usize;
                let (ref seg, ref sect, saddr, _, _, _, _) = sections[sidx];
                if is_rodata_section(seg, sect) {
                    ObjRelocTarget::LocalRodata {
                        sect_idx: sidx,
                        offset: (sym.n_value - saddr) as usize,
                    }
                } else if is_const_data_section(seg, sect) {
                    ObjRelocTarget::LocalConstData {
                        sect_idx: sidx,
                        offset: (sym.n_value - saddr) as usize,
                    }
                } else if sidx == text_idx {
                    ObjRelocTarget::LocalText(sym.name.clone())
                } else {
                    ObjRelocTarget::Symbol(sym.name.clone())
                }
            } else {
                ObjRelocTarget::Symbol(sym.name.clone())
            }
        } else {
            if r_symbolnum == 0 || r_symbolnum > sections.len() {
                return Err(format!("non-extern reloc section {r_symbolnum} out of bounds"));
            }
            let sidx = r_symbolnum - 1;
            let (ref seg, ref sect, _, _, _, _, _) = sections[sidx];
            if is_rodata_section(seg, sect) {
                ObjRelocTarget::LocalRodata {
                    sect_idx: sidx,
                    offset: 0,
                }
            } else if is_const_data_section(seg, sect) {
                ObjRelocTarget::LocalConstData {
                    sect_idx: sidx,
                    offset: 0,
                }
            } else {
                return Err(format!("unsupported non-extern reloc targeting {seg},{sect}"));
            }
        };

        raw_relocs.push(RawReloc {
            r_addr: r_address,
            r_type,
            r_length,
            r_pcrel,
            target,
            addend,
        });
    }

    let mut funcs = Vec::with_capacity(text_defs.len());
    let mut func_spans = Vec::with_capacity(text_defs.len());
    for i in 0..text_defs.len() {
        let (start, ref name, is_external) = text_defs[i];
        let mut end = text_bytes.len();
        for &(next_off, ..) in &text_defs[i + 1..] {
            if next_off > start {
                end = next_off;
                break;
            }
        }
        let code = text_bytes[start..end].to_vec();
        let mut relocs = Vec::new();
        let mut uses_local_rodata = false;
        let mut uses_local_const_data = false;
        for rr in &raw_relocs {
            if rr.r_addr >= start && rr.r_addr < end {
                if matches!(rr.target, ObjRelocTarget::LocalRodata { .. }) {
                    uses_local_rodata = true;
                }
                if matches!(rr.target, ObjRelocTarget::LocalConstData { .. }) {
                    uses_local_const_data = true;
                }
                relocs.push(ObjReloc {
                    offset: rr.r_addr - start,
                    r_type: rr.r_type,
                    r_length: rr.r_length,
                    r_pcrel: rr.r_pcrel,
                    target: rr.target.clone(),
                    addend: rr.addend,
                });
            }
        }
        func_spans.push((start, end, name.clone()));
        funcs.push(ObjFunc { name: name.clone(), is_external, code, relocs, uses_local_rodata, uses_local_const_data });
    }

    tls::verify_tlv_relocs_covered(&tlv_reloc_addrs, &func_spans)?;
    let unwind = unwind::ObjUnwindTable::parse(
        buf,
        &funcs,
        &func_spans,
        require_unwind || has_except_tab,
    )?;
    Ok(ParsedObject {
        unwind,
        funcs,
        rodata_sects,
        const_data_sects,
    })
}

// ---------------------------------------------------------------------------
// ARM64 relocation application
// ---------------------------------------------------------------------------

fn resolve_target_addr(
    target: &ObjRelocTarget,
    r_type: u8,
    addend: i64,
    exe: &ExeInfo,
    rodata_base_addrs: &FxHashMap<usize, u64>,
    const_data_base_addrs: &FxHashMap<usize, u64>,
    new_func_addrs: &FxHashMap<String, u64>,
) -> Result<u64, String> {
    if tls::is_tlv_reloc(r_type) {
        return Err("TLS relocation must be resolved via apply_tlv_reloc".into());
    }
    let base = match target {
        ObjRelocTarget::LocalRodata { sect_idx, offset } => {
            let sect_base = rodata_base_addrs
                .get(sect_idx)
                .ok_or_else(|| format!("missing placed rodata section {sect_idx}"))?;
            sect_base + (*offset as u64)
        }
        ObjRelocTarget::LocalConstData { sect_idx, offset } => {
            let sect_base = const_data_base_addrs
                .get(sect_idx)
                .ok_or_else(|| format!("missing placed const data section {sect_idx}"))?;
            sect_base + (*offset as u64)
        }
        ObjRelocTarget::LocalText(name) => new_func_addrs
            .get(name)
            .or_else(|| exe.sym_addrs.get(name))
            .copied()
            .ok_or_else(|| format!("unresolved local text symbol `{name}`"))?,
        ObjRelocTarget::Symbol(name) => match r_type {
            macho::ARM64_RELOC_GOT_LOAD_PAGE21 | macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12 => exe
                .got_addrs
                .get(name)
                .or_else(|| new_func_addrs.get(name))
                .or_else(|| exe.sym_addrs.get(name))
                .copied()
                .ok_or_else(|| format!("unresolved GOT symbol `{name}`"))?,
            macho::ARM64_RELOC_BRANCH26 | macho::ARM64_RELOC_UNSIGNED => new_func_addrs
                .get(name)
                .or_else(|| exe.sym_addrs.get(name))
                .or_else(|| exe.stub_addrs.get(name))
                .copied()
                .ok_or_else(|| format!("unresolved symbol `{name}`"))?,
            _ => new_func_addrs
                .get(name)
                .or_else(|| exe.sym_addrs.get(name))
                .copied()
                .ok_or_else(|| format!("unresolved symbol `{name}`"))?,
        },
    };
    let signed = (base as i128) + (addend as i128);
    if signed < 0 {
        return Err(format!("negative relocated address {signed}"));
    }
    Ok(signed as u64)
}

/// Encode a 12-byte PC-relative ARM64 jump (`ADRP X16, page; ADD X16, X16, pageoff; BR X16`)
/// reaching any target within ±4 GiB with zero dyld rebases (100% ASLR-safe).
fn encode_pc_relative_jump_x16(from_addr: u64, to_addr: u64) -> Result<[u8; 12], String> {
    if (to_addr & 3) != 0 {
        return Err(format!("unaligned PC-relative jump target {to_addr:#x}"));
    }
    let target_page = (to_addr & !0xFFF) as i128;
    let pc_page = (from_addr & !0xFFF) as i128;
    let page_delta = (target_page - pc_page) >> 12;
    if !(-(1 << 20)..(1 << 20)).contains(&page_delta) {
        return Err(format!(
            "PC-relative jump target out of ±4 GiB range ({page_delta} pages)"
        ));
    }
    let imm = (page_delta as u32) & 0x001F_FFFF;
    let immlo = (imm & 3) << 29;
    let immhi = ((imm >> 2) & 0x7_FFFF) << 5;
    let adrp_x16 = 0x9000_0010u32 | immlo | immhi; // ADRP X16, #page_delta
    let page_off = (to_addr & 0xFFF) as u32;
    let add_x16 = 0x9100_0210u32 | (page_off << 10); // ADD X16, X16, #page_off
    let br_x16 = 0xD61F_0200u32; // BR X16
    let mut out = [0u8; 12];
    out[0..4].copy_from_slice(&adrp_x16.to_le_bytes());
    out[4..8].copy_from_slice(&add_x16.to_le_bytes());
    out[8..12].copy_from_slice(&br_x16.to_le_bytes());
    Ok(out)
}

struct BranchIslandPool<'a> {
    binary: &'a mut [u8],
    seg_fileoff: usize,
    seg_vmaddr: u64,
    cursor: usize,
    end: usize,
    islands: FxHashMap<u64, u64>,
}

impl BranchIslandPool<'_> {
    const ISLAND_SIZE: usize = 12;

    fn get_or_alloc(&mut self, target: u64) -> Result<u64, String> {
        if let Some(&addr) = self.islands.get(&target) {
            return Ok(addr);
        }
        if self.cursor + Self::ISLAND_SIZE > self.end {
            return Err("branch island pool exhausted".into());
        }
        let rel = self.cursor;
        let vmaddr = self.seg_vmaddr + rel as u64;
        let bytes = encode_pc_relative_jump_x16(vmaddr, target)?;
        self.cursor += Self::ISLAND_SIZE;
        let off = self.seg_fileoff + rel;
        self.binary[off..off + Self::ISLAND_SIZE].copy_from_slice(&bytes);
        self.islands.insert(target, vmaddr);
        Ok(vmaddr)
    }
}

/// Decode an existing `ld64` ARM64 branch island (`ADRP X16/X17; ADD X16/X17, #off; BR X16/X17`
/// or a direct `B <imm26>`) at `island_vmaddr` inside `exe_bytes`, returning its exact jump target.
fn decode_ld64_branch_island_target(
    exe_bytes: &[u8],
    exe: &ExeInfo,
    island_vmaddr: u64,
) -> Option<u64> {
    let seg = exe.segments.iter().find(|s| {
        island_vmaddr >= s.vmaddr && island_vmaddr.saturating_sub(s.vmaddr) + 4 <= s.filesize
    })?;
    let off = (seg.fileoff + (island_vmaddr - seg.vmaddr)) as usize;
    let i0 = read_le_u32(exe_bytes, off).ok()?;
    if (i0 & 0xFC00_0000) == 0x1400_0000 {
        let imm26 = (((i0 & 0x03FF_FFFF) as i32) << 6) >> 6;
        return Some((island_vmaddr as i128 + (imm26 as i128) * 4) as u64);
    }
    if island_vmaddr.saturating_sub(seg.vmaddr) + 12 > seg.filesize {
        return None;
    }
    let i1 = read_le_u32(exe_bytes, off + 4).ok()?;
    let i2 = read_le_u32(exe_bytes, off + 8).ok()?;
    if (i0 & 0x9F00_0000) != 0x9000_0000 {
        return None;
    }
    let rd = i0 & 0x1F;
    if rd != 16 && rd != 17 {
        return None;
    }
    if (i1 & 0xFFC0_0000) != 0x9100_0000 || (i1 & 0x1F) != rd || ((i1 >> 5) & 0x1F) != rd {
        return None;
    }
    if i2 != (0xD61F_0000 | (rd << 5)) {
        return None;
    }
    let immlo = (i0 >> 29) & 0x3;
    let immhi = (i0 >> 5) & 0x7_FFFF;
    let imm21 = (((immhi << 2) | immlo) as i32) << 11 >> 11;
    let page = ((island_vmaddr & !0xFFF) as i128) + ((imm21 as i128) << 12);
    let imm12 = ((i1 >> 10) & 0xFFF) as i128;
    u64::try_from(page + imm12).ok()
}

#[allow(clippy::too_many_arguments)]
fn apply_arm64_relocs(
    code: &mut [u8],
    func_vmaddr: u64,
    relocs: &[ObjReloc],
    exe: &ExeInfo,
    rodata_base_addrs: &FxHashMap<usize, u64>,
    const_data_base_addrs: &FxHashMap<usize, u64>,
    new_func_addrs: &FxHashMap<String, u64>,
    mut branch_islands: Option<&mut BranchIslandPool<'_>>,
    existing_in_place: Option<(&[u8], usize)>,
) -> Result<(), String> {
    for r in relocs {
        if r.offset + 4 > code.len() {
            return Err(format!(
                "relocation at {:#x} outside code ({})",
                r.offset,
                code.len()
            ));
        }
        if tls::is_tlv_reloc(r.r_type) {
            let pc = func_vmaddr
                .checked_add(r.offset as u64)
                .ok_or_else(|| "ARM64 TLS relocation PC overflow".to_string())?;
            let insn = read_le_u32(code, r.offset)?;
            write_le_u32(code, r.offset, tls::apply_tlv_reloc(r, pc, insn, exe)?);
            continue;
        }
        let target = resolve_target_addr(
            &r.target,
            r.r_type,
            r.addend,
            exe,
            rodata_base_addrs,
            const_data_base_addrs,
            new_func_addrs,
        )?;
        let pc = func_vmaddr + r.offset as u64;
        let insn = read_le_u32(code, r.offset)?;

        let patched = match r.r_type {
            macho::ARM64_RELOC_BRANCH26 => {
                let mut eff_target = target;
                let mut delta = (eff_target as i128) - (pc as i128);
                if (delta & 3) != 0 {
                    return Err(format!("unaligned BRANCH26 delta {delta}"));
                }
                let mut imm26 = delta >> 2;
                if !(-(1 << 25)..(1 << 25)).contains(&imm26) {
                    if let Some((exe_bytes, slot_fileoff)) = existing_in_place
                        && let Ok(existing_insn) = read_le_u32(exe_bytes, slot_fileoff + r.offset)
                        && (existing_insn & 0xFC00_0000) == (insn & 0xFC00_0000)
                    {
                        let existing_imm26 =
                            ((((existing_insn & 0x03FF_FFFF) as i32) << 6) >> 6) as i128;
                        let existing_target = (pc as i128 + existing_imm26 * 4) as u64;
                        if decode_ld64_branch_island_target(exe_bytes, exe, existing_target)
                            == Some(target)
                        {
                            imm26 = existing_imm26;
                        }
                    }
                    if !(-(1 << 25)..(1 << 25)).contains(&imm26)
                        && let Some(pool) = branch_islands.as_deref_mut()
                    {
                        eff_target = pool.get_or_alloc(target)?;
                        delta = (eff_target as i128) - (pc as i128);
                        imm26 = delta >> 2;
                    }
                    if !(-(1 << 25)..(1 << 25)).contains(&imm26) {
                        return Err(format!("BRANCH26 target out of ±128 MiB range ({delta})"));
                    }
                }
                (insn & 0xFC00_0000) | ((imm26 as u32) & 0x03FF_FFFF)
            }
            macho::ARM64_RELOC_PAGE21 | macho::ARM64_RELOC_GOT_LOAD_PAGE21 => {
                let target_page = (target & !0xFFF) as i128;
                let pc_page = (pc & !0xFFF) as i128;
                let page_delta = (target_page - pc_page) >> 12;
                if !(-(1 << 20)..(1 << 20)).contains(&page_delta) {
                    return Err(format!("PAGE21 target out of ±4 GiB range ({page_delta})"));
                }
                let imm = (page_delta as u32) & 0x001F_FFFF;
                let immlo = (imm & 3) << 29;
                let immhi = ((imm >> 2) & 0x7_FFFF) << 5;
                (insn & 0x9F00_001F) | immlo | immhi
            }
            macho::ARM64_RELOC_PAGEOFF12 | macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12 => {
                let page_off = (target & 0xFFF) as u32;
                let relaxed_got = r.r_type == macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12
                    && !matches!(&r.target, ObjRelocTarget::Symbol(name) if exe.got_addrs.contains_key(name));
                if relaxed_got {
                    if (insn & 0xFFC0_0000) != 0xF940_0000 {
                        return Err(format!(
                            "cannot relax non-LDR64 GOT_LOAD_PAGEOFF12 instruction {insn:#010x}"
                        ));
                    }
                    0x9100_0000 | (page_off << 10) | (insn & 0x0000_03FF)
                } else {
                    let shift: u32 = if (insn & 0x1F80_0000) == 0x1100_0000 {
                        0
                    } else if (insn & 0x3B00_0000) == 0x3900_0000 {
                        let size = (insn >> 30) & 3;
                        let is_fp = (insn & 0x0400_0000) != 0;
                        let opc_hi = (insn & 0x0080_0000) != 0;
                        if is_fp && size == 0 && opc_hi {
                            4
                        } else {
                            size
                        }
                    } else {
                        return Err(format!(
                            "unsupported PAGEOFF12 instruction encoding {insn:#010x}"
                        ));
                    };
                    if (page_off & ((1 << shift) - 1)) != 0 {
                        return Err(format!(
                            "unaligned PAGEOFF12 offset {page_off:#x} for shift {shift}"
                        ));
                    }
                    let imm12 = (page_off >> shift) & 0xFFF;
                    (insn & 0xFFC0_03FF) | (imm12 << 10)
                }
            }
            other => {
                return Err(format!(
                    "unsupported ARM64 relocation type {other} (len={}, pcrel={})",
                    r.r_length, r.r_pcrel
                ));
            }
        };
        write_le_u32(code, r.offset, patched);
    }
    Ok(())
}

/// Encode an ARM64 trampoline at `from_addr` jumping to `to_addr`.
fn encode_trampoline(from_addr: u64, to_addr: u64, slot_size: usize) -> Result<Vec<u8>, String> {
    let delta = (to_addr as i128) - (from_addr as i128);
    if (delta & 3) == 0 && (-(1 << 27)..(1 << 27)).contains(&delta) && slot_size >= 4 {
        let imm26 = ((delta >> 2) as u32) & 0x03FF_FFFF;
        let b_insn = 0x1400_0000 | imm26;
        return Ok(b_insn.to_le_bytes().to_vec());
    }
    if slot_size >= 12 {
        return Ok(encode_pc_relative_jump_x16(from_addr, to_addr)?.to_vec());
    }
    Err(format!(
        "function slot too small ({slot_size} bytes) for trampoline from {from_addr:#x} to {to_addr:#x}"
    ))
}

// ---------------------------------------------------------------------------
// Mach-O __WHIZZLER_P segment insertion (shifts __LINKEDIT cleanly)
// ---------------------------------------------------------------------------

struct PatchSegments {
    code_vmaddr: u64,
    code_fileoff: usize,
    code_seg_size: u64,
    data_seg: Option<(usize, u64, usize, u64)>, // (seg_idx, vmaddr, fileoff, seg_size)
}

pub(crate) fn encode_segment_command(
    segname: &[u8; 16],
    sectname: &[u8; 16],
    vmaddr: u64,
    fileoff: usize,
    seg_size: u64,
    prot: u32,
    sect_flags: u32,
) -> Vec<u8> {
    let mut cmd_bytes = vec![0u8; 72 + 80];
    write_le_u32(&mut cmd_bytes, 0, macho::LC_SEGMENT_64);
    write_le_u32(&mut cmd_bytes, 4, (72 + 80) as u32);
    cmd_bytes[8..24].copy_from_slice(segname);
    write_le_u64(&mut cmd_bytes, 24, vmaddr);
    write_le_u64(&mut cmd_bytes, 32, seg_size);
    write_le_u64(&mut cmd_bytes, 40, fileoff as u64);
    write_le_u64(&mut cmd_bytes, 48, seg_size);
    write_le_u32(&mut cmd_bytes, 56, prot);
    write_le_u32(&mut cmd_bytes, 60, prot);
    write_le_u32(&mut cmd_bytes, 64, 1);
    write_le_u32(&mut cmd_bytes, 68, 0);

    cmd_bytes[72..88].copy_from_slice(sectname);
    cmd_bytes[88..104].copy_from_slice(segname);
    write_le_u64(&mut cmd_bytes, 104, vmaddr);
    write_le_u64(&mut cmd_bytes, 112, seg_size);
    write_le_u32(&mut cmd_bytes, 120, fileoff as u32);
    write_le_u32(&mut cmd_bytes, 124, 4);
    write_le_u32(&mut cmd_bytes, 128, 0);
    write_le_u32(&mut cmd_bytes, 132, 0);
    write_le_u32(&mut cmd_bytes, 136, sect_flags);
    cmd_bytes
}

/// Shift all `__LINKEDIT`-pointing load command file offsets by `delta` bytes,
/// insert (or expand) `__WHIZZLER_P` (`R-X`) and optionally `__WHIZZLER_D` (`RW-`)
/// right before `__LINKEDIT`.
fn ensure_patch_segments(
    buf: &mut Vec<u8>,
    exe: &ExeInfo,
    needed_code_bytes: usize,
    needed_data_bytes: usize,
) -> Result<PatchSegments, String> {
    let code_seg_size = align_up(needed_code_bytes as u64, PAGE_SIZE).max(PAGE_SIZE);
    let data_seg_size = if needed_data_bytes > 0 {
        align_up(needed_data_bytes as u64, PAGE_SIZE).max(PAGE_SIZE)
    } else {
        0
    };
    let linkedit = &exe.segments[exe.linkedit_idx];

    if let Some(pidx) = exe.existing_patch_seg_idx {
        if needed_data_bytes > 0 {
            return Err(
                "cannot add __WHIZZLER_D to an already-patched binary; falling back to full link"
                    .into(),
            );
        }
        let pseg = &exe.segments[pidx];
        if (needed_code_bytes as u64) <= pseg.filesize {
            let foff = pseg.fileoff as usize;
            buf[foff..foff + pseg.filesize as usize].fill(0);
            return Ok(PatchSegments {
                code_vmaddr: pseg.vmaddr,
                code_fileoff: foff,
                code_seg_size: pseg.filesize,
                data_seg: None,
            });
        }
        return Err("existing __WHIZZLER_P segment is too small; falling back to full link".into());
    }

    let added_segs: u32 = if data_seg_size > 0 { 2 } else { 1 };
    let new_cmd_size = (72 + 80) * added_segs as usize;
    let header_end = 32 + exe.sizeofcmds as usize;
    if header_end + new_cmd_size > exe.first_section_fileoff as usize {
        return Err(format!(
            "not enough Mach-O header padding ({} bytes free, need {new_cmd_size})",
            exe.first_section_fileoff as usize - header_end
        ));
    }

    let code_vmaddr = linkedit.vmaddr;
    let code_fileoff = linkedit.fileoff as usize;
    let delta = code_seg_size + data_seg_size;

    let mut linkedit_cmd_pos: Option<usize> = None;
    let delta32 = u32::try_from(delta).map_err(|_| "patch segment delta exceeds u32")?;
    let mut pos = 32usize;
    for _ in 0..exe.ncmds {
        let cmd = read_le_u32(buf, pos)?;
        let cmdsize = read_le_u32(buf, pos + 4)? as usize;
        match cmd {
            macho::LC_SEGMENT_64 => {
                let name = cstr_from_fixed(&buf[pos + 8..pos + 24]);
                if name == "__LINKEDIT" {
                    linkedit_cmd_pos = Some(pos);
                    let vm = read_le_u64(buf, pos + 24)?.checked_add(delta).ok_or("LINKEDIT vmaddr overflow")?;
                    let fo = read_le_u64(buf, pos + 40)?.checked_add(delta).ok_or("LINKEDIT fileoff overflow")?;
                    write_le_u64(buf, pos + 24, vm);
                    write_le_u64(buf, pos + 40, fo);
                }
            }
            macho::LC_SYMTAB => {
                for field_off in [8usize, 16usize] {
                    let v = read_le_u32(buf, pos + field_off)?;
                    if v != 0 && (v as u64) >= linkedit.fileoff {
                        write_le_u32(buf, pos + field_off, v.checked_add(delta32).ok_or("LC_SYMTAB offset overflow")?);
                    }
                }
            }
            macho::LC_DYSYMTAB => {
                for field_off in [32usize, 40, 48, 56, 64, 72] {
                    let v = read_le_u32(buf, pos + field_off)?;
                    if v != 0 && (v as u64) >= linkedit.fileoff {
                        write_le_u32(buf, pos + field_off, v.checked_add(delta32).ok_or("LC_DYSYMTAB offset overflow")?);
                    }
                }
            }
            macho::LC_DYLD_INFO | macho::LC_DYLD_INFO_ONLY => {
                for field_off in [8usize, 16, 24, 32, 40] {
                    let v = read_le_u32(buf, pos + field_off)?;
                    if v != 0 && (v as u64) >= linkedit.fileoff {
                        write_le_u32(buf, pos + field_off, v.checked_add(delta32).ok_or("LC_DYLD_INFO offset overflow")?);
                    }
                }
            }
            macho::LC_CODE_SIGNATURE
            | macho::LC_SEGMENT_SPLIT_INFO
            | macho::LC_FUNCTION_STARTS
            | macho::LC_DATA_IN_CODE
            | macho::LC_DYLIB_CODE_SIGN_DRS
            | macho::LC_LINKER_OPTIMIZATION_HINT
            | macho::LC_DYLD_EXPORTS_TRIE
            | macho::LC_DYLD_CHAINED_FIXUPS => {
                let dataoff = read_le_u32(buf, pos + 8)?;
                if dataoff != 0 && (dataoff as u64) >= linkedit.fileoff {
                    write_le_u32(buf, pos + 8, dataoff.checked_add(delta32).ok_or("load command offset overflow")?);
                }
            }
            _ => {}
        }
        pos += cmdsize;
    }

    let insert_cmd_pos =
        linkedit_cmd_pos.ok_or_else(|| "missing __LINKEDIT load command".to_string())?;
    buf.copy_within(insert_cmd_pos..header_end, insert_cmd_pos + new_cmd_size);

    let p_cmd = encode_segment_command(
        &PATCH_SEGNAME, &PATCH_SECTNAME, code_vmaddr, code_fileoff, code_seg_size,
        macho::VM_PROT_READ | macho::VM_PROT_EXECUTE, macho::S_REGULAR | macho::S_ATTR_SOME_INSTRUCTIONS,
    );
    buf[insert_cmd_pos..insert_cmd_pos + 152].copy_from_slice(&p_cmd);

    let data_seg = if data_seg_size > 0 {
        let data_vmaddr = code_vmaddr.checked_add(code_seg_size).ok_or("data segment vmaddr overflow")?;
        let data_fileoff = code_fileoff.checked_add(code_seg_size as usize).ok_or("data segment fileoff overflow")?;
        let d_cmd = encode_segment_command(
            &PATCH_DATA_SEGNAME, &PATCH_DATA_SECTNAME, data_vmaddr, data_fileoff, data_seg_size,
            macho::VM_PROT_READ | macho::VM_PROT_WRITE, macho::S_REGULAR,
        );
        buf[insert_cmd_pos + 152..insert_cmd_pos + 304].copy_from_slice(&d_cmd);
        Some((exe.linkedit_idx + 1, data_vmaddr, data_fileoff, data_seg_size))
    } else {
        None
    };

    write_le_u32(buf, 16, exe.ncmds + added_segs);
    write_le_u32(buf, 20, exe.sizeofcmds + new_cmd_size as u32);

    let tail = buf.split_off(code_fileoff);
    buf.resize(code_fileoff + delta as usize, 0);
    buf.extend_from_slice(&tail);

    Ok(PatchSegments {
        code_vmaddr,
        code_fileoff,
        code_seg_size,
        data_seg,
    })
}

pub(crate) fn push_uleb128(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

/// Insert `blob` into `__LINKEDIT` immediately before `LC_CODE_SIGNATURE` (or at EOF),
/// updating `LC_CODE_SIGNATURE.dataoff` and `__LINKEDIT.filesize/vmsize`, and return
/// the file offset where `blob` was placed.
fn insert_linkedit_blob(buf: &mut Vec<u8>, blob: &[u8]) -> Result<u32, String> {
    let ncmds = read_le_u32(buf, 16)?;
    let mut linkedit_cmd_pos: Option<usize> = None;
    let mut codesig_cmd_pos: Option<usize> = None;
    let mut pos = 32usize;
    for _ in 0..ncmds {
        let cmd = read_le_u32(buf, pos)?;
        let cmdsize = read_le_u32(buf, pos + 4)? as usize;
        if cmd == macho::LC_SEGMENT_64 && cstr_from_fixed(&buf[pos + 8..pos + 24]) == "__LINKEDIT" {
            linkedit_cmd_pos = Some(pos);
        } else if cmd == macho::LC_CODE_SIGNATURE {
            codesig_cmd_pos = Some(pos);
        }
        pos += cmdsize;
    }
    let le_pos =
        linkedit_cmd_pos.ok_or_else(|| "missing __LINKEDIT during rebase insert".to_string())?;
    let le_foff = read_le_u64(buf, le_pos + 40)?;
    let le_fsize = read_le_u64(buf, le_pos + 48)?;

    let padded_len = align_up(blob.len() as u64, 16) as usize;
    let insert_off = if let Some(cs_pos) = codesig_cmd_pos {
        let cs_off = read_le_u32(buf, cs_pos + 8)? as usize;
        if cs_off == 0 || (cs_off as u64) < le_foff || cs_off > buf.len() {
            return Err("invalid LC_CODE_SIGNATURE offset".into());
        }
        write_le_u32(buf, cs_pos + 8, (cs_off + padded_len) as u32);
        cs_off
    } else {
        buf.len()
    };

    let tail = buf.split_off(insert_off);
    buf.extend_from_slice(blob);
    buf.resize(insert_off + padded_len, 0);
    buf.extend_from_slice(&tail);

    let new_fsize = le_fsize + padded_len as u64;
    write_le_u64(buf, le_pos + 48, new_fsize);
    write_le_u64(buf, le_pos + 32, align_up(new_fsize, PAGE_SIZE));
    Ok(insert_off as u32)
}

/// Write relocated 64-bit pointers into `__WHIZZLER_D` and register them with dyld
/// (supporting both `LC_DYLD_INFO_ONLY`/`LC_DYLD_INFO` and `LC_DYLD_CHAINED_FIXUPS`).
#[allow(clippy::too_many_arguments)]
fn apply_const_data_rebases(
    buf: &mut Vec<u8>,
    old_seg_count: usize,
    d_seg_idx: usize,
    d_vmaddr: u64,
    d_fileoff: usize,
    d_seg_size: u64,
    text_vmaddr: u64,
    rebases: &[(usize, u64)],
    preregister_empty_chained: bool,
) -> Result<(), String> {
    if rebases.is_empty() && !preregister_empty_chained {
        return Ok(());
    }
    let ncmds = read_le_u32(buf, 16)?;
    let mut dyld_info_pos: Option<usize> = None;
    let mut chained_fixups_pos: Option<usize> = None;
    let mut pos = 32usize;
    for _ in 0..ncmds {
        let cmd = read_le_u32(buf, pos)?;
        let cmdsize = read_le_u32(buf, pos + 4)? as usize;
        match cmd {
            macho::LC_DYLD_INFO | macho::LC_DYLD_INFO_ONLY => dyld_info_pos = Some(pos),
            macho::LC_DYLD_CHAINED_FIXUPS => chained_fixups_pos = Some(pos),
            _ => {}
        }
        pos += cmdsize;
    }

    if rebases.is_empty() && chained_fixups_pos.is_none() && dyld_info_pos.is_none() {
        return Ok(());
    }

    if let Some(di_pos) = dyld_info_pos {
        if d_seg_idx >= 16 {
            return Err(format!(
                "__WHIZZLER_D segment index {d_seg_idx} exceeds LC_DYLD_INFO limit (15)"
            ));
        }
        for &(off, target_vmaddr) in rebases {
            write_le_u64(buf, d_fileoff + off, target_vmaddr);
        }

        let old_off = read_le_u32(buf, di_pos + 8)? as usize;
        let old_size = read_le_u32(buf, di_pos + 12)? as usize;
        let mut stream = if old_off != 0 && old_size != 0 {
            let mut s = buf
                .get(old_off..old_off + old_size)
                .ok_or_else(|| "LC_DYLD_INFO rebase stream out of bounds".to_string())?
                .to_vec();
            while s.last() == Some(&0) {
                s.pop();
            }
            s
        } else {
            Vec::new()
        };
        if rebases.is_empty() && preregister_empty_chained {
            stream.push(0x00); // REBASE_OPCODE_DONE
            let exact_size = stream.len() as u32;
            stream.resize(stream.len() + 4096, 0x00);
            let new_off = insert_linkedit_blob(buf, &stream)?;
            write_le_u32(buf, di_pos + 8, new_off);
            write_le_u32(buf, di_pos + 12, exact_size);
            return Ok(());
        }

        stream.push(0x11);
        stream.push(0x20 | (d_seg_idx as u8));
        push_uleb128(&mut stream, rebases[0].0 as u64);
        let mut prev_end = rebases[0].0;
        let mut i = 0usize;
        while i < rebases.len() {
            let off = rebases[i].0;
            if i > 0 {
                if off < prev_end {
                    return Err("unsorted or overlapping const-data rebases".into());
                }
                let gap = off - prev_end;
                if gap > 0 {
                    stream.push(0x30);
                    push_uleb128(&mut stream, gap as u64);
                }
            }
            let mut run = 1usize;
            while i + run < rebases.len() && rebases[i + run].0 == off + run * 8 {
                run += 1;
            }
            if run <= 15 {
                stream.push(0x50 | (run as u8));
            } else {
                stream.push(0x60);
                push_uleb128(&mut stream, run as u64);
            }
            prev_end = off + run * 8;
            i += run;
        }
        stream.push(0x00);

        let new_size = stream.len() as u32;
        let new_off = insert_linkedit_blob(buf, &stream)?;
        write_le_u32(buf, di_pos + 8, new_off);
        write_le_u32(buf, di_pos + 12, new_size);
        return Ok(());
    }

    if let Some(cf_pos) = chained_fixups_pos {
        const DYLD_CHAINED_PTR_64_OFFSET: u16 = 6;
        const DYLD_CHAINED_PTR_START_NONE: u16 = 0xFFFF;
        let page_count = (d_seg_size / PAGE_SIZE) as usize;
        if page_count > u16::MAX as usize {
            return Err("__WHIZZLER_D exceeds chained fixups page_count limit".into());
        }

        let mut page_starts = vec![DYLD_CHAINED_PTR_START_NONE; page_count];
        let mut i = 0usize;
        while i < rebases.len() {
            let page = rebases[i].0 / (PAGE_SIZE as usize);
            if page >= page_count {
                return Err("rebase offset exceeds __WHIZZLER_D segment size".into());
            }
            page_starts[page] = (rebases[i].0 % (PAGE_SIZE as usize)) as u16;
            let mut j = i;
            while j < rebases.len() && (rebases[j].0 / (PAGE_SIZE as usize)) == page {
                j += 1;
            }
            for k in i..j {
                let (off, target_vmaddr) = rebases[k];
                if target_vmaddr < text_vmaddr {
                    return Err(format!(
                        "rebase target {target_vmaddr:#x} below __TEXT {text_vmaddr:#x}"
                    ));
                }
                let target_off = target_vmaddr - text_vmaddr;
                if target_off >= (1u64 << 36) {
                    return Err(format!(
                        "rebase target offset {target_off:#x} exceeds 36-bit chained ptr"
                    ));
                }
                let next_units = if k + 1 < j {
                    let delta = rebases[k + 1].0 - off;
                    if (delta & 3) != 0 || (delta / 4) > 0xFFF {
                        return Err(format!("chained fixup delta {delta} out of range"));
                    }
                    (delta / 4) as u64
                } else {
                    0u64
                };
                let word = (target_off & 0x000F_FFFF_FFFF) | ((next_units & 0xFFF) << 51);
                write_le_u64(buf, d_fileoff + off, word);
            }
            i = j;
        }

        let old_off = read_le_u32(buf, cf_pos + 8)? as usize;
        let old_size = read_le_u32(buf, cf_pos + 12)? as usize;
        let old = buf
            .get(old_off..old_off + old_size)
            .ok_or_else(|| "LC_DYLD_CHAINED_FIXUPS out of bounds".to_string())?
            .to_vec();
        if old.len() < 28 {
            return Err("truncated dyld_chained_fixups_header".into());
        }
        let fixups_ver = read_le_u32(&old, 0)?;
        let starts_off = read_le_u32(&old, 4)? as usize;
        let imports_off = read_le_u32(&old, 8)? as usize;
        let symbols_off = read_le_u32(&old, 12)? as usize;
        let imports_count = read_le_u32(&old, 16)?;
        let imports_format = read_le_u32(&old, 20)?;
        let symbols_format = read_le_u32(&old, 24)?;
        if fixups_ver != 0
            || starts_off >= old.len()
            || imports_off > old.len()
            || symbols_off > old.len()
        {
            return Err("unsupported dyld_chained_fixups_header layout".into());
        }
        let old_scount = read_le_u32(&old, starts_off)? as usize;
        if old_scount > old_seg_count || d_seg_idx < old_scount - 1 {
            return Err(format!("unexpected chained fixups seg_count {old_scount}"));
        }
        let new_scount = old_seg_count + 2;
        let mut out = Vec::with_capacity(old.len() + 64 + page_count * 2);
        out.resize(32, 0);
        let new_starts_off = 32usize;
        let seg_table_len = 4 + new_scount * 4;
        out.resize(new_starts_off + seg_table_len, 0);
        write_le_u32(&mut out, new_starts_off, new_scount as u32);

        for sidx in 0..old_scount {
            let rel = read_le_u32(&old, starts_off + 4 + sidx * 4)? as usize;
            if rel == 0 {
                continue;
            }
            let src = starts_off + rel;
            let sz = read_le_u32(&old, src)? as usize;
            if src + sz > old.len() {
                return Err("truncated dyld_chained_starts_in_segment".into());
            }
            let dst_rel = out.len() - new_starts_off;
            write_le_u32(&mut out, new_starts_off + 4 + sidx * 4, dst_rel as u32);
            out.extend_from_slice(&old[src..src + sz]);
            while (out.len() & 3) != 0 {
                out.push(0);
            }
        }

        let d_rel = out.len() - new_starts_off;
        write_le_u32(&mut out, new_starts_off + 4 + d_seg_idx * 4, d_rel as u32);
        let seg_struct_size = align_up((22 + page_count * 2) as u64, 4) as usize;
        let seg_pos = out.len();
        out.resize(seg_pos + seg_struct_size, 0);
        write_le_u32(&mut out, seg_pos, seg_struct_size as u32);
        write_le_u16(&mut out, seg_pos + 4, PAGE_SIZE as u16);
        write_le_u16(&mut out, seg_pos + 6, DYLD_CHAINED_PTR_64_OFFSET);
        write_le_u64(&mut out, seg_pos + 8, d_vmaddr - text_vmaddr);
        write_le_u32(&mut out, seg_pos + 16, 0);
        write_le_u16(&mut out, seg_pos + 20, page_count as u16);
        for (p, &ps) in page_starts.iter().enumerate() {
            write_le_u16(&mut out, seg_pos + 22 + p * 2, ps);
        }

        while (out.len() & 7) != 0 {
            out.push(0);
        }
        let new_imports_off = out.len();
        let tail_start = imports_off.min(symbols_off);
        let new_symbols_off = new_imports_off + (symbols_off - tail_start);
        let adj_imports_off = new_imports_off + (imports_off - tail_start);
        out.extend_from_slice(&old[tail_start..]);

        write_le_u32(&mut out, 0, fixups_ver);
        write_le_u32(&mut out, 4, new_starts_off as u32);
        write_le_u32(&mut out, 8, adj_imports_off as u32);
        write_le_u32(&mut out, 12, new_symbols_off as u32);
        write_le_u32(&mut out, 16, imports_count);
        write_le_u32(&mut out, 20, imports_format);
        write_le_u32(&mut out, 24, symbols_format);

        let new_size = out.len() as u32;
        let new_off = insert_linkedit_blob(buf, &out)?;
        write_le_u32(buf, cf_pos + 8, new_off);
        write_le_u32(buf, cf_pos + 12, new_size);
        return Ok(());
    }

    Err(
        "binary has neither LC_DYLD_INFO(_ONLY) nor LC_DYLD_CHAINED_FIXUPS for __DATA,__const rebases"
            .into(),
    )
}

// ---------------------------------------------------------------------------
// Zero-copy mmap + incremental LC_CODE_SIGNATURE fast path
// ---------------------------------------------------------------------------

#[cfg(unix)]
pub(crate) struct MmapRo {
    ptr: *const u8,
    len: usize,
    _file: std::fs::File,
}

#[cfg(unix)]
// SAFETY: `MmapRo` exposes an immutable read-only `MAP_PRIVATE` mapping backed by an owned file handle.
unsafe impl Send for MmapRo {}
#[cfg(unix)]
// SAFETY: `MmapRo` exposes only shared immutable slices `&[u8]`.
unsafe impl Sync for MmapRo {}

#[cfg(unix)]
impl MmapRo {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        use std::os::unix::io::AsRawFd;
        const PROT_READ: i32 = 0x1;
        const MAP_PRIVATE: i32 = 0x0002;
        unsafe extern "C" {
            fn mmap(
                addr: *mut core::ffi::c_void,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: i64,
            ) -> *mut core::ffi::c_void;
        }
        let file =
            std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let len = file
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len() as usize;
        if len < 32 {
            return Err("binary too small to mmap".into());
        }
        // SAFETY: fd is valid, len > 0, MAP_PRIVATE read-only mapping.
        let ptr = unsafe {
            mmap(
                core::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr as isize == -1 || ptr.is_null() {
            return Err(format!(
                "mmap {} failed: {}",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }
        Ok(Self {
            ptr: ptr.cast::<u8>(),
            len,
            _file: file,
        })
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        // SAFETY: mapping is valid for `self.len` bytes until Drop.
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }
}

#[cfg(unix)]
impl Drop for MmapRo {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
        }
        // SAFETY: `self.ptr` and `self.len` came directly from `mmap`.
        unsafe {
            munmap(self.ptr as *mut core::ffi::c_void, self.len);
        }
    }
}

fn prepared_stamp_path(dst_prepared: &Path) -> std::path::PathBuf {
    dst_prepared.with_extension("prepared.src")
}

pub(crate) fn file_source_stamp(path: &Path) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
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

/// True when `dst_prepared` and its `.prepared.symidx` exist and were built from
/// the current `src_binary` inode/size/mtime (guards against stale background
/// staging workers from an earlier full link).
pub fn prepared_base_matches_source(src_binary: &Path, dst_prepared: &Path) -> bool {
    if !dst_prepared.is_file() || !dst_prepared.with_extension("prepared.symidx").is_file() {
        return false;
    }
    let Some(curr) = file_source_stamp(src_binary) else {
        return false;
    };
    std::fs::read_to_string(prepared_stamp_path(dst_prepared))
        .ok()
        .is_some_and(|s| s.trim() == curr)
}

/// Lazily prepare a signed base executable (`dst_prepared`) containing a pre-reserved
/// 1 MiB zero-filled `__WHIZZLER_P` segment before `__LINKEDIT`.
///
/// Subsequent patches clone `dst_prepared` via APFS `clonefile` and patch in-place via
/// `MAP_SHARED` `mmap` + incremental `LC_CODE_SIGNATURE` SHA-256 page updates without
/// shifting `__LINKEDIT` or spawning `/usr/bin/codesign`.
pub fn prepare_patchable_base(src_binary: &Path, dst_prepared: &Path) -> Result<bool, PatchError> {
    let Some(stamp_before) = file_source_stamp(src_binary) else {
        return Ok(false);
    };
    let mut binary = std::fs::read(src_binary)
        .map_err(|e| PatchError::io(format!("read {}", src_binary.display()), e))?;
    let Ok(exe) = parse_executable(&binary) else {
        return Ok(false);
    };
    if exe.existing_patch_seg_idx.is_none() {
        let Ok(segs) = ensure_patch_segments(
            &mut binary,
            &exe,
            PREPARED_PATCH_SEG_SIZE,
            PREPARED_DATA_SEG_SIZE,
        ) else {
            return Ok(false);
        };
        if let Some((d_seg_idx, d_vmaddr, d_fileoff, d_seg_size)) = segs.data_seg {
            let _ = apply_const_data_rebases(
                &mut binary,
                exe.segments.len(),
                d_seg_idx,
                d_vmaddr,
                d_fileoff,
                d_seg_size,
                exe.text_vmaddr,
                &[],
                true,
            );
        }
    }

    let tmp_path = dst_prepared.with_extension(format!("preparing-{}", std::process::id()));
    std::fs::write(&tmp_path, &binary)
        .map_err(|e| PatchError::io(format!("write {}", tmp_path.display()), e))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = std::fs::metadata(src_binary) {
            let _ = std::fs::set_permissions(&tmp_path, meta.permissions());
        } else {
            let _ = std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o755));
        }
    }

    if cfg!(target_os = "macos") {
        let status = Command::new("/usr/bin/codesign")
            .args(["--force", "--sign", "-"])
            .arg(&tmp_path)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        if !matches!(status, Ok(s) if s.success()) {
            let _ = std::fs::remove_file(&tmp_path);
            return Ok(false);
        }
    }

    if file_source_stamp(src_binary).as_deref() != Some(stamp_before.as_str()) {
        let _ = std::fs::remove_file(&tmp_path);
        return Ok(false);
    }

    let stamp_path = prepared_stamp_path(dst_prepared);
    let symidx_path = dst_prepared.with_extension("prepared.symidx");
    let _ = std::fs::remove_file(&stamp_path);
    let _ = std::fs::remove_file(&symidx_path);
    std::fs::rename(&tmp_path, dst_prepared).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        PatchError::io(
            format!("rename {} -> {}", tmp_path.display(), dst_prepared.display()),
            e,
        )
    })?;
    let signed_size = std::fs::metadata(dst_prepared)
        .map(|m| m.len())
        .unwrap_or(binary.len() as u64);
    let idx_ok = write_symbol_index_for_binary(&binary, signed_size, &symidx_path).is_ok();
    if !idx_ok || file_source_stamp(src_binary).as_deref() != Some(stamp_before.as_str()) {
        let _ = std::fs::remove_file(&stamp_path);
        return Ok(false);
    }
    let tmp_stamp = stamp_path.with_extension(format!("src.tmp-{}", std::process::id()));
    if std::fs::write(&tmp_stamp, &stamp_before).is_ok()
        && std::fs::rename(&tmp_stamp, &stamp_path).is_err()
    {
        let _ = std::fs::remove_file(&tmp_stamp);
    }
    Ok(true)
}

#[cfg(unix)]
fn cow_clone_for_mmap(src: &Path, dst: &Path) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        unsafe extern "C" {
            fn clonefile(
                src: *const core::ffi::c_char,
                dst: *const core::ffi::c_char,
                flags: u32,
            ) -> i32;
        }
        if let (Ok(c_src), Ok(c_dst)) = (
            CString::new(src.as_os_str().as_bytes()),
            CString::new(dst.as_os_str().as_bytes()),
        ) {
            let _ = std::fs::remove_file(dst);
            // SAFETY: both paths are NUL-terminated C strings.
            if unsafe { clonefile(c_src.as_ptr(), c_dst.as_ptr(), 0) } == 0 {
                return Ok(());
            }
        }
    }
    let _ = std::fs::remove_file(dst);
    std::fs::copy(src, dst)
        .map(|_| ())
        .map_err(|e| format!("copy {} -> {}: {e}", src.display(), dst.display()))
}

#[cfg(unix)]
fn find_dyld_info_rebase_tail(buf: &[u8]) -> Option<(usize, usize, usize, usize)> {
    let ncmds = read_le_u32(buf, 16).ok()?;
    let mut di_pos = None;
    let mut linkedit_end = None;
    let mut next_blob_off = usize::MAX;
    let mut pos = 32usize;
    let mut blob_offs: Vec<usize> = Vec::new();
    for _ in 0..ncmds {
        let cmd = read_le_u32(buf, pos).ok()?;
        let cmdsize = read_le_u32(buf, pos + 4).ok()? as usize;
        match cmd {
            macho::LC_SEGMENT_64 => {
                if cstr_from_fixed(&buf[pos + 8..pos + 24]) == "__LINKEDIT" {
                    let foff = read_le_u64(buf, pos + 40).ok()? as usize;
                    let fsz = read_le_u64(buf, pos + 48).ok()? as usize;
                    linkedit_end = Some(foff + fsz);
                }
            }
            macho::LC_DYLD_INFO | macho::LC_DYLD_INFO_ONLY => {
                di_pos = Some(pos);
                for field in [16usize, 24, 32, 40] {
                    let o = read_le_u32(buf, pos + field).ok()? as usize;
                    if o != 0 {
                        blob_offs.push(o);
                    }
                }
            }
            macho::LC_SYMTAB => {
                for field in [8usize, 16] {
                    let o = read_le_u32(buf, pos + field).ok()? as usize;
                    if o != 0 {
                        blob_offs.push(o);
                    }
                }
            }
            macho::LC_DYSYMTAB => {
                let o = read_le_u32(buf, pos + 56).ok()? as usize;
                if o != 0 {
                    blob_offs.push(o);
                }
            }
            macho::LC_FUNCTION_STARTS | macho::LC_DATA_IN_CODE | macho::LC_CODE_SIGNATURE => {
                let o = read_le_u32(buf, pos + 8).ok()? as usize;
                if o != 0 {
                    blob_offs.push(o);
                }
            }
            _ => {}
        }
        pos += cmdsize;
    }
    let di_pos = di_pos?;
    let rebase_off = read_le_u32(buf, di_pos + 8).ok()? as usize;
    let rebase_size = read_le_u32(buf, di_pos + 12).ok()? as usize;
    if rebase_off == 0 || rebase_size == 0 || rebase_off + rebase_size > buf.len() {
        return None;
    }
    let stream_end = rebase_off + rebase_size;
    if let Some(le_end) = linkedit_end {
        next_blob_off = next_blob_off.min(le_end);
    }
    for o in blob_offs {
        if o >= stream_end {
            next_blob_off = next_blob_off.min(o);
        }
    }
    if next_blob_off <= stream_end || next_blob_off > buf.len() {
        return None;
    }
    let max_slack = (next_blob_off - stream_end).min(4096);
    if max_slack < 64 || buf[stream_end..stream_end + max_slack].iter().any(|&b| b != 0) {
        return None;
    }
    let mut stripped_size = rebase_size;
    while stripped_size > 0 && buf[rebase_off + stripped_size - 1] == 0 {
        stripped_size -= 1;
    }
    let write_off = rebase_off + stripped_size;
    let avail = (stream_end - write_off) + max_slack;
    Some((di_pos + 12, stripped_size, write_off, avail))
}

#[cfg(unix)]
fn find_patch_data_chained_page_starts(buf: &[u8], d_seg_idx: usize) -> Option<(usize, usize)> {
    const DYLD_CHAINED_PTR_64_OFFSET: u16 = 6;
    let ncmds = read_le_u32(buf, 16).ok()?;
    let mut cf_pos = None;
    let mut pos = 32usize;
    for _ in 0..ncmds {
        let cmd = read_le_u32(buf, pos).ok()?;
        let cmdsize = read_le_u32(buf, pos + 4).ok()? as usize;
        if cmd == macho::LC_DYLD_CHAINED_FIXUPS {
            cf_pos = Some(pos);
            break;
        }
        pos += cmdsize;
    }
    let cf_pos = cf_pos?;
    let cf_off = read_le_u32(buf, cf_pos + 8).ok()? as usize;
    let cf_size = read_le_u32(buf, cf_pos + 12).ok()? as usize;
    let cf = buf.get(cf_off..cf_off + cf_size)?;
    if cf.len() < 28 || read_le_u32(cf, 0).ok()? != 0 {
        return None;
    }
    let starts_off = read_le_u32(cf, 4).ok()? as usize;
    let scount = read_le_u32(cf, starts_off).ok()? as usize;
    if d_seg_idx >= scount {
        return None;
    }
    let d_rel = read_le_u32(cf, starts_off + 4 + d_seg_idx * 4).ok()? as usize;
    if d_rel == 0 {
        return None;
    }
    let seg_off = starts_off + d_rel;
    if seg_off + 22 > cf.len() {
        return None;
    }
    let ptr_fmt = u16::from_le_bytes(cf[seg_off + 6..seg_off + 8].try_into().ok()?);
    if ptr_fmt != DYLD_CHAINED_PTR_64_OFFSET {
        return None;
    }
    let page_count = u16::from_le_bytes(cf[seg_off + 20..seg_off + 22].try_into().ok()?) as usize;
    let page_starts_rel = seg_off + 22;
    if page_starts_rel + page_count * 2 > cf.len() {
        return None;
    }
    Some((cf_off + page_starts_rel, page_count))
}

fn references_new_func(func: &ObjFunc, new_func_names: &FxHashSet<&str>) -> bool {
    !new_func_names.is_empty()
        && func.relocs.iter().any(|r| match &r.target {
            ObjRelocTarget::Symbol(name) | ObjRelocTarget::LocalText(name) => {
                new_func_names.contains(name.as_str())
            }
            ObjRelocTarget::LocalRodata { .. } | ObjRelocTarget::LocalConstData { .. } => false,
        })
}

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn try_patch_mmap_in_place(
    binary_path: &Path,
    parsed_objs: &[ParsedObject],
    primary_obj_count: usize,
    required_roots: &[&str],
    needed_syms: &FxHashSet<&[u8]>,
    symidx_path: Option<&Path>,
    mutate_directly: bool,
    require_unwind: bool,
) -> Result<Option<PatchOutcome>, PatchError> {
    let Ok(mmap) = MmapRo::open(binary_path) else {
        return Ok(None);
    };

    let code_dirs = if cfg!(target_os = "macos") {
        match code_signature::parse_code_directories(mmap.as_slice()) {
            Ok(d) => d,
            Err(_) => return Ok(None),
        }
    } else {
        Vec::new()
    };

    let exe = match parse_executable_needed(mmap.as_slice(), Some(needed_syms), symidx_path) {
        Ok(info) => info,
        Err(reason) => return Ok(Some(PatchOutcome::Fallback(reason))),
    };

    if let Err(reason) = verify_required_roots(&exe, required_roots) {
        return Ok(Some(PatchOutcome::Fallback(reason)));
    }

    let strict_unwind = require_unwind
        || parsed_objs
            .iter()
            .any(|o| o.unwind.as_ref().is_some_and(|u| u.has_except_tab));
    let base_unwind = unwind_slack::BaseUnwindInfo::parse(mmap.as_slice(), &exe).ok();
    if let Err(reason) = unwind_slack::verify_objects_unwind(parsed_objs, strict_unwind) {
        return Ok(Some(PatchOutcome::Fallback(reason)));
    }
    let classified = match unwind_slack::classify_patch_targets(mmap.as_slice(), &exe, base_unwind.as_ref(), parsed_objs, primary_obj_count, required_roots, strict_unwind) {
        Ok(c) => c,
        Err(reason) => return Ok(Some(PatchOutcome::Fallback(reason))),
    };
    let (unchanged, in_place_patches, placed, in_place_lsdas) =
        (classified.unchanged, classified.in_place, classified.placed, classified.in_place_lsdas);

    if in_place_patches.is_empty() && placed.is_empty() && in_place_lsdas.is_empty() {
        return Ok(Some(PatchOutcome::Patched(PatchReport {
            functions_unchanged: unchanged,
            functions_patched_in_place: 0,
            functions_trampolined: 0,
            patch_segment_bytes: 0,
            code_signature_updated: false,
        })));
    }

    let mut patch_seg_write: Option<(usize, Vec<u8>)> = None;
    let mut data_seg_write: Option<(usize, Vec<u8>)> = None;
    let mut chained_starts_write: Option<(usize, Vec<u8>)> = None;
    let mut dyld_size_write: Option<(usize, [u8; 4])> = None;
    let mut trampolines: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut patch_segment_bytes = 0u64;
    let mut unwind_writes: Vec<(usize, Vec<u8>)> = Vec::new();

    if !placed.is_empty() || !in_place_lsdas.is_empty() {
        let Some(pidx) = exe.existing_patch_seg_idx else {
            return Ok(None);
        };
        let pseg = &exe.segments[pidx];
        let seg_vmaddr = pseg.vmaddr;
        let seg_fileoff = pseg.fileoff as usize;
        let seg_filesize = pseg.filesize as usize;

        let mut code_cursor = 0usize;
        let mut rodata_offsets: Vec<FxHashMap<usize, usize>> =
            vec![FxHashMap::default(); parsed_objs.len()];
        let (needed_rodata, needed_const_data) = inputs::required_data(
            parsed_objs, placed.iter().map(|t| (t.obj_idx, t.func_idx)),
        );
        let any_const_data = needed_const_data.iter().any(|&n| n);
        for (obj_idx, needed) in needed_rodata.iter().enumerate() {
            if *needed {
                for rsect in &parsed_objs[obj_idx].rodata_sects {
                    code_cursor = align_up(code_cursor as u64, 16) as usize;
                    rodata_offsets[obj_idx].insert(rsect.sect_idx, code_cursor);
                    code_cursor += rsect.bytes.len();
                }
            }
        }
        let mut func_offsets = Vec::with_capacity(placed.len());
        for t in &placed {
            code_cursor = align_up(code_cursor as u64, 4) as usize;
            func_offsets.push(code_cursor);
            code_cursor += parsed_objs[t.obj_idx].funcs[t.func_idx].code.len();
        }
        let max_branch_islands: usize = placed
            .iter()
            .map(|t| {
                parsed_objs[t.obj_idx].funcs[t.func_idx]
                    .relocs
                    .iter()
                    .filter(|r| r.r_type == macho::ARM64_RELOC_BRANCH26)
                    .count()
            })
            .sum();
        let island_start = align_up(code_cursor as u64, 8) as usize;
        let island_end = island_start + max_branch_islands * 16;
        if island_end > seg_filesize {
            return Ok(None);
        }

        let mut seg_buf = vec![0u8; island_end];
        let mut rodata_addrs: Vec<FxHashMap<usize, u64>> =
            vec![FxHashMap::default(); parsed_objs.len()];
        for (obj_idx, needed) in needed_rodata.iter().enumerate() {
            if *needed {
                for rsect in &parsed_objs[obj_idx].rodata_sects {
                    let rel_off = rodata_offsets[obj_idx][&rsect.sect_idx];
                    seg_buf[rel_off..rel_off + rsect.bytes.len()].copy_from_slice(&rsect.bytes);
                    let Some(addr) = seg_vmaddr.checked_add(rel_off as u64) else {
                        return Ok(Some(PatchOutcome::Fallback("patch segment vmaddr overflow".into())));
                    };
                    rodata_addrs[obj_idx].insert(rsect.sect_idx, addr);
                }
            }
        }

        let mut new_func_addrs: FxHashMap<String, u64> = FxHashMap::default();
        for (idx, t) in placed.iter().enumerate() {
            let func = &parsed_objs[t.obj_idx].funcs[t.func_idx];
            if t.trampoline_from.is_none() {
                let Some(addr) = seg_vmaddr.checked_add(func_offsets[idx] as u64) else {
                    return Ok(Some(PatchOutcome::Fallback("patch segment vmaddr overflow".into())));
                };
                if t.obj_idx < primary_obj_count {
                    new_func_addrs.insert(func.name.clone(), addr);
                } else {
                    new_func_addrs.entry(func.name.clone()).or_insert(addr);
                }
            }
        }

        let mut const_data_addrs: Vec<FxHashMap<usize, u64>> =
            vec![FxHashMap::default(); parsed_objs.len()];
        if any_const_data {
            let Some(d_seg_idx) = exe.segments.iter().position(|s| s.name == "__WHIZZLER_D") else {
                return Ok(None);
            };
            let dseg = &exe.segments[d_seg_idx];
            let d_vmaddr = dseg.vmaddr;
            let d_fileoff = dseg.fileoff as usize;
            let d_filesize = dseg.filesize as usize;
            let chained_info = find_patch_data_chained_page_starts(mmap.as_slice(), d_seg_idx);
            let dyld_tail = if chained_info.is_none() {
                find_dyld_info_rebase_tail(mmap.as_slice())
            } else {
                None
            };
            if chained_info.is_none() && (dyld_tail.is_none() || d_seg_idx >= 16) {
                return Ok(None);
            }

            let mut data_cursor = 0usize;
            let mut const_data_offsets: Vec<FxHashMap<usize, usize>> =
                vec![FxHashMap::default(); parsed_objs.len()];
            for (obj_idx, needed) in needed_const_data.iter().enumerate() {
                if *needed {
                    for csect in &parsed_objs[obj_idx].const_data_sects {
                        data_cursor = align_up(data_cursor as u64, 16) as usize;
                        const_data_offsets[obj_idx].insert(csect.sect_idx, data_cursor);
                        data_cursor += csect.bytes.len();
                    }
                }
            }
            if data_cursor > d_filesize {
                return Ok(None);
            }

            let mut data_buf = vec![0u8; data_cursor];
            for (obj_idx, needed) in needed_const_data.iter().enumerate() {
                if *needed {
                    for csect in &parsed_objs[obj_idx].const_data_sects {
                        let rel_off = const_data_offsets[obj_idx][&csect.sect_idx];
                        data_buf[rel_off..rel_off + csect.bytes.len()].copy_from_slice(&csect.bytes);
                        let Some(addr) = d_vmaddr.checked_add(rel_off as u64) else {
                            return Ok(Some(PatchOutcome::Fallback("data segment vmaddr overflow".into())));
                        };
                        const_data_addrs[obj_idx].insert(csect.sect_idx, addr);
                    }
                }
            }

            let mut rebases: Vec<(usize, u64)> = Vec::new();
            for (obj_idx, needed) in needed_const_data.iter().enumerate() {
                if !*needed {
                    continue;
                }
                for csect in &parsed_objs[obj_idx].const_data_sects {
                    let sect_rel_off = const_data_offsets[obj_idx][&csect.sect_idx];
                    for dr in &csect.relocs {
                        let target_addr = match resolve_target_addr(
                            &dr.target,
                            macho::ARM64_RELOC_UNSIGNED,
                            dr.addend,
                            &exe,
                            &rodata_addrs[obj_idx],
                            &const_data_addrs[obj_idx],
                            &new_func_addrs,
                        ) {
                            Ok(a) => a,
                            Err(reason) => {
                                return Ok(Some(PatchOutcome::Fallback(format!(
                                    "__DATA,__const: {reason}"
                                ))));
                            }
                        };
                        rebases.push((sect_rel_off + dr.offset, target_addr));
                    }
                }
            }
            rebases.sort_by_key(|(off, _)| *off);

            if let Some((page_starts_fileoff, cf_page_count)) = chained_info {
                if data_cursor.div_ceil(PAGE_SIZE as usize) > cf_page_count {
                    return Ok(None);
                }
                const DYLD_CHAINED_PTR_START_NONE: u16 = 0xFFFF;
                let mut page_starts = vec![DYLD_CHAINED_PTR_START_NONE; cf_page_count];
                let mut i = 0usize;
                while i < rebases.len() {
                    let page = rebases[i].0 / (PAGE_SIZE as usize);
                    if page >= cf_page_count {
                        return Ok(None);
                    }
                    page_starts[page] = (rebases[i].0 % (PAGE_SIZE as usize)) as u16;
                    let mut j = i;
                    while j < rebases.len() && (rebases[j].0 / (PAGE_SIZE as usize)) == page {
                        j += 1;
                    }
                    for k in i..j {
                        let (off, target_vmaddr) = rebases[k];
                        if target_vmaddr < exe.text_vmaddr {
                            return Ok(Some(PatchOutcome::Fallback(format!(
                                "rebase target {target_vmaddr:#x} below __TEXT {:#x}",
                                exe.text_vmaddr
                            ))));
                        }
                        let target_off = target_vmaddr - exe.text_vmaddr;
                        if target_off >= (1u64 << 36) {
                            return Ok(Some(PatchOutcome::Fallback(format!(
                                "rebase target offset {target_off:#x} exceeds 36-bit chained ptr"
                            ))));
                        }
                        let next_units = if k + 1 < j {
                            let delta = rebases[k + 1].0 - off;
                            if (delta & 3) != 0 || (delta / 4) > 0xFFF {
                                return Ok(Some(PatchOutcome::Fallback(format!(
                                    "chained fixup delta {delta} out of range"
                                ))));
                            }
                            (delta / 4) as u64
                        } else {
                            0u64
                        };
                        let word = (target_off & 0x000F_FFFF_FFFF) | ((next_units & 0xFFF) << 51);
                        write_le_u64(&mut data_buf, off, word);
                    }
                    i = j;
                }
                let mut page_starts_bytes = Vec::with_capacity(cf_page_count * 2);
                for ps in page_starts {
                    page_starts_bytes.extend_from_slice(&ps.to_le_bytes());
                }
                chained_starts_write = Some((page_starts_fileoff, page_starts_bytes));
            } else if let Some((di_size_off, stripped_size, tail_fileoff, tail_cap)) = dyld_tail {
                let mut ops = Vec::with_capacity(rebases.len() * 12 + 4);
                if !rebases.is_empty() {
                    ops.push(0x10 | 1);
                    for &(off, target_vmaddr) in &rebases {
                        write_le_u64(&mut data_buf, off, target_vmaddr);
                        ops.push(0x20 | (d_seg_idx as u8));
                        push_uleb128(&mut ops, off as u64);
                        ops.push(0x50 | 1);
                    }
                }
                ops.push(0x00);
                if ops.len() > tail_cap {
                    return Ok(None);
                }
                let new_rebase_size = (stripped_size + ops.len()) as u32;
                dyld_size_write = Some((di_size_off, new_rebase_size.to_le_bytes()));
                chained_starts_write = Some((tail_fileoff, ops));
            }
            if !data_buf.is_empty() {
                data_seg_write = Some((d_fileoff, data_buf));
            }
        }

        let mut island_pool = BranchIslandPool {
            binary: &mut seg_buf,
            seg_fileoff: 0,
            seg_vmaddr,
            cursor: island_start,
            end: island_end,
            islands: FxHashMap::default(),
        };

        let mut slack_funcs: Vec<unwind_slack::SlackFuncUnwind> = Vec::with_capacity(placed.len());
        for (idx, t) in placed.iter().enumerate() {
            let func = &parsed_objs[t.obj_idx].funcs[t.func_idx];
            let rel_off = func_offsets[idx];
            let Some(new_vmaddr) = seg_vmaddr.checked_add(rel_off as u64) else {
                return Ok(Some(PatchOutcome::Fallback("patch segment vmaddr overflow".into())));
            };
            let mut relocated = func.code.clone();
            if let Err(reason) = apply_arm64_relocs(
                &mut relocated, new_vmaddr, &func.relocs, &exe,
                &rodata_addrs[t.obj_idx], &const_data_addrs[t.obj_idx], &new_func_addrs,
                Some(&mut island_pool), None,
            ) {
                return Ok(Some(PatchOutcome::Fallback(format!("{}: {reason}", func.name))));
            }
            island_pool.binary[rel_off..rel_off + relocated.len()].copy_from_slice(&relocated);
            slack_funcs.push(unwind_slack::SlackFuncUnwind {
                func_vmaddr: new_vmaddr,
                func_len: relocated.len() as u32,
                obj_idx: t.obj_idx,
                func_idx: t.func_idx,
            });
            if let Some((old_vmaddr, old_fileoff, old_slot_size)) = t.trampoline_from {
                let tramp = match encode_trampoline(old_vmaddr, new_vmaddr, old_slot_size) {
                    Ok(b) => b,
                    Err(reason) => return Ok(Some(PatchOutcome::Fallback(reason))),
                };
                trampolines.push((old_fileoff, tramp));
            }
        }
        let tail_off = align_up(island_pool.cursor as u64, 8) as usize;
        drop(island_pool);
        if tail_off > seg_filesize {
            return Ok(None);
        }
        seg_buf.resize(tail_off, 0);
        let Some(uw_vmaddr) = seg_vmaddr.checked_add(tail_off as u64) else {
            return Ok(Some(PatchOutcome::Fallback("patch segment vmaddr overflow".into())));
        };
        let uw_out = match unwind_slack::emit_slack_unwind_tables(
            base_unwind.as_ref(), &exe, mmap.as_slice(), uw_vmaddr, seg_filesize - tail_off,
            &slack_funcs, &in_place_lsdas, parsed_objs, strict_unwind,
        ) {
            Ok(out) => out,
            Err(reason) => return Ok(Some(PatchOutcome::Fallback(reason))),
        };
        seg_buf.extend_from_slice(&uw_out.payload);
        unwind_writes = uw_out.file_patches;
        patch_segment_bytes = align_up(seg_buf.len() as u64, PAGE_SIZE).min(pseg.filesize);
        patch_seg_write = Some((seg_fileoff, seg_buf));
    }

    drop(mmap);
    struct RemoveOnDrop(std::path::PathBuf, bool);
    impl Drop for RemoveOnDrop {
        fn drop(&mut self) {
            if self.1 {
                let _ = std::fs::remove_file(&self.0);
            }
        }
    }
    let (write_path, mut guard) = if mutate_directly {
        (
            binary_path.to_path_buf(),
            RemoveOnDrop(std::path::PathBuf::new(), false),
        )
    } else {
        let tmp_path = binary_path.with_extension(format!("wz-mmap-{}", std::process::id()));
        if cow_clone_for_mmap(binary_path, &tmp_path).is_err() {
            return Ok(None);
        }
        (tmp_path.clone(), RemoveOnDrop(tmp_path, true))
    };

    use std::os::unix::fs::FileExt;
    let out_file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&write_path)
        .map_err(|e| PatchError::io(format!("open {}", write_path.display()), e))?;

    let mut dirty_ranges: Vec<(usize, usize)> = Vec::new();
    for p in &in_place_patches {
        out_file
            .write_all_at(&p.bytes, p.fileoff as u64)
            .map_err(|e| PatchError::io("pwrite in-place", e))?;
        dirty_ranges.push((p.fileoff, p.bytes.len()));
    }
    if let Some((seg_off, seg_bytes)) = patch_seg_write {
        out_file
            .write_all_at(&seg_bytes, seg_off as u64)
            .map_err(|e| PatchError::io("pwrite __WHIZZLER_P", e))?;
        dirty_ranges.push((seg_off, seg_bytes.len()));
    }
    if let Some((d_off, d_bytes)) = data_seg_write {
        out_file
            .write_all_at(&d_bytes, d_off as u64)
            .map_err(|e| PatchError::io("pwrite __WHIZZLER_D", e))?;
        dirty_ranges.push((d_off, d_bytes.len()));
    }
    if let Some((cf_off, cf_bytes)) = chained_starts_write {
        out_file
            .write_all_at(&cf_bytes, cf_off as u64)
            .map_err(|e| PatchError::io("pwrite chained page_starts", e))?;
        dirty_ranges.push((cf_off, cf_bytes.len()));
    }
    if let Some((sz_off, sz_bytes)) = dyld_size_write {
        out_file
            .write_all_at(&sz_bytes, sz_off as u64)
            .map_err(|e| PatchError::io("pwrite dyld rebase_size", e))?;
        dirty_ranges.push((sz_off, sz_bytes.len()));
    }
    let trampolined_count = trampolines.len();
    for (off, bytes) in trampolines.into_iter().chain(unwind_writes) {
        out_file
            .write_all_at(&bytes, off as u64)
            .map_err(|e| PatchError::io("pwrite patch/unwind", e))?;
        dirty_ranges.push((off, bytes.len()));
    }

    let mut code_signature_updated = false;
    if cfg!(target_os = "macos") {
        if let Err(reason) =
            code_signature::update_dirty_pages_file(&out_file, &code_dirs, &dirty_ranges)
        {
            return Ok(Some(PatchOutcome::Fallback(reason)));
        }
        code_signature_updated = true;
    }

    drop(out_file);
    if !mutate_directly {
        std::fs::rename(&write_path, binary_path).map_err(|e| {
            PatchError::io(
                format!("rename {} -> {}", write_path.display(), binary_path.display()),
                e,
            )
        })?;
    }
    guard.1 = false;

    Ok(Some(PatchOutcome::Patched(PatchReport {
        functions_unchanged: unchanged,
        functions_patched_in_place: in_place_patches.len(),
        functions_trampolined: trampolined_count,
        patch_segment_bytes,
        code_signature_updated,
    })))
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

/// Attempt to patch `binary_path` in-place using `changed_objects`.
///
/// Never leaves `binary_path` partially written: all work happens in memory,
/// and the file is written + re-signed only after every function and relocation
/// succeeds.
pub fn patch_macho_arm64(
    binary_path: &Path,
    changed_objects: &[&Path],
) -> Result<PatchOutcome, PatchError> {
    patch_macho_arm64_with_roots(binary_path, changed_objects, &[])
}

/// [`patch_macho_arm64`], failing closed when a function in `required_roots`
/// (the functions a delta object replaces, with or without the Mach-O `_`
/// prefix) has no slot in the executable's `__TEXT,__text`.
pub fn patch_macho_arm64_with_roots(
    binary_path: &Path,
    changed_objects: &[&Path],
    required_roots: &[&str],
) -> Result<PatchOutcome, PatchError> {
    patch_macho_arm64_with_roots_and_symbol_index(
        binary_path,
        changed_objects,
        required_roots,
        None,
        false,
    )
}

pub fn patch_macho_arm64_with_roots_and_symbol_index(
    binary_path: &Path,
    changed_objects: &[&Path],
    required_roots: &[&str],
    symidx_path: Option<&Path>,
    mutate_directly: bool,
) -> Result<PatchOutcome, PatchError> {
    patch_inner(binary_path, changed_objects, &[], required_roots, symidx_path, mutate_directly, false)
}

fn patch_inner(
    binary_path: &Path,
    changed_objects: &[&Path],
    demand_objects: &[crate::DemandObject<'_>],
    required_roots: &[&str],
    symidx_path: Option<&Path>,
    mutate_directly: bool,
    require_unwind: bool,
) -> Result<PatchOutcome, PatchError> {
    let primary_obj_count = changed_objects.len();
    let parsed_objs = match inputs::read_objects_with_demand(changed_objects, demand_objects, require_unwind) {
        Ok(objects) => objects,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };
    let alt_roots: Vec<String> = required_roots.iter().filter(|r| !r.is_empty() && !r.starts_with('_')).map(|r| format!("_{r}")).collect();
    let needed_syms = collect_needed_symbols(&parsed_objs, required_roots, &alt_roots);

    #[cfg(unix)]
    if let Some(outcome) = try_patch_mmap_in_place(binary_path, &parsed_objs, primary_obj_count, required_roots, &needed_syms, symidx_path, mutate_directly, require_unwind)? {
        return Ok(outcome);
    }
    #[cfg(not(unix))]
    let _ = mutate_directly;

    let mut binary = std::fs::read(binary_path).map_err(|e| PatchError::io(format!("read {}", binary_path.display()), e))?;
    let exe = match parse_executable_needed(&binary, Some(&needed_syms), symidx_path) {
        Ok(info) => info,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };
    if let Err(reason) = verify_required_roots(&exe, required_roots) { return Ok(PatchOutcome::Fallback(reason)); }

    let strict_unwind = require_unwind || parsed_objs.iter().any(|o| o.unwind.as_ref().is_some_and(|u| u.has_except_tab));
    let base_unwind = unwind_slack::BaseUnwindInfo::parse(&binary, &exe).ok();
    if let Err(reason) = unwind_slack::verify_objects_unwind(&parsed_objs, strict_unwind) { return Ok(PatchOutcome::Fallback(reason)); }
    let classified = match unwind_slack::classify_patch_targets(&binary, &exe, base_unwind.as_ref(), &parsed_objs, primary_obj_count, required_roots, strict_unwind) {
        Ok(c) => c,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };
    let (unchanged, in_place_patches, placed, in_place_lsdas) =
        (classified.unchanged, classified.in_place, classified.placed, classified.in_place_lsdas);

    for p in &in_place_patches {
        binary[p.fileoff..p.fileoff + p.bytes.len()].copy_from_slice(&p.bytes);
    }

    let mut patch_segment_bytes = 0u64;
    let mut trampolined_count = 0usize;
    if !placed.is_empty() || !in_place_lsdas.is_empty() {
        let mut code_cursor = 0usize;
        let mut data_cursor = 0usize;
        let mut rodata_offsets: Vec<FxHashMap<usize, usize>> =
            vec![FxHashMap::default(); parsed_objs.len()];
        let mut const_data_offsets: Vec<FxHashMap<usize, usize>> =
            vec![FxHashMap::default(); parsed_objs.len()];
        let (needed_rodata, needed_const_data) = inputs::required_data(
            &parsed_objs, placed.iter().map(|t| (t.obj_idx, t.func_idx)),
        );
        for (obj_idx, needed) in needed_rodata.iter().enumerate() {
            if *needed {
                for rsect in &parsed_objs[obj_idx].rodata_sects {
                    code_cursor = align_up(code_cursor as u64, 16) as usize;
                    rodata_offsets[obj_idx].insert(rsect.sect_idx, code_cursor);
                    code_cursor += rsect.bytes.len();
                }
            }
        }
        for (obj_idx, needed) in needed_const_data.iter().enumerate() {
            if *needed {
                for csect in &parsed_objs[obj_idx].const_data_sects {
                    data_cursor = align_up(data_cursor as u64, 16) as usize;
                    const_data_offsets[obj_idx].insert(csect.sect_idx, data_cursor);
                    data_cursor += csect.bytes.len();
                }
            }
        }
        let mut func_offsets = Vec::with_capacity(placed.len());
        for t in &placed {
            code_cursor = align_up(code_cursor as u64, 4) as usize;
            func_offsets.push(code_cursor);
            code_cursor += parsed_objs[t.obj_idx].funcs[t.func_idx].code.len();
        }
        // Reserve 12-byte PC-relative ARM64 branch islands for BRANCH26 targets > ±128 MiB away.
        let max_branch_islands: usize = placed
            .iter()
            .map(|t| {
                parsed_objs[t.obj_idx].funcs[t.func_idx]
                    .relocs
                    .iter()
                    .filter(|r| r.r_type == macho::ARM64_RELOC_BRANCH26)
                    .count()
            })
            .sum();
        let island_start = align_up(code_cursor as u64, 4) as usize;
        let island_end = island_start + max_branch_islands * BranchIslandPool::ISLAND_SIZE;
        let unwind_est = unwind_slack::estimate_slack_unwind_bytes(
            base_unwind.as_ref(),
            &parsed_objs,
            placed.len(),
            in_place_lsdas.len(),
        );
        code_cursor = align_up(island_end as u64, 8) as usize + unwind_est;

        let segs = match ensure_patch_segments(&mut binary, &exe, code_cursor, data_cursor) {
            Ok(v) => v,
            Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
        };
        patch_segment_bytes = segs.code_seg_size + segs.data_seg.map_or(0, |d| d.3);

        let mut rodata_addrs: Vec<FxHashMap<usize, u64>> =
            vec![FxHashMap::default(); parsed_objs.len()];
        for (obj_idx, needed) in needed_rodata.iter().enumerate() {
            if *needed {
                for rsect in &parsed_objs[obj_idx].rodata_sects {
                    let rel_off = rodata_offsets[obj_idx][&rsect.sect_idx];
                    binary[segs.code_fileoff + rel_off..segs.code_fileoff + rel_off + rsect.bytes.len()]
                        .copy_from_slice(&rsect.bytes);
                    let Some(addr) = segs.code_vmaddr.checked_add(rel_off as u64) else {
                        return Ok(PatchOutcome::Fallback("patch segment vmaddr overflow".into()));
                    };
                    rodata_addrs[obj_idx].insert(rsect.sect_idx, addr);
                }
            }
        }

        let mut const_data_addrs: Vec<FxHashMap<usize, u64>> =
            vec![FxHashMap::default(); parsed_objs.len()];
        if let Some((_, d_vmaddr, d_fileoff, _)) = segs.data_seg {
            for (obj_idx, needed) in needed_const_data.iter().enumerate() {
                if *needed {
                    for csect in &parsed_objs[obj_idx].const_data_sects {
                        let rel_off = const_data_offsets[obj_idx][&csect.sect_idx];
                        binary[d_fileoff + rel_off..d_fileoff + rel_off + csect.bytes.len()]
                            .copy_from_slice(&csect.bytes);
                        let Some(addr) = d_vmaddr.checked_add(rel_off as u64) else {
                            return Ok(PatchOutcome::Fallback("data segment vmaddr overflow".into()));
                        };
                        const_data_addrs[obj_idx].insert(csect.sect_idx, addr);
                    }
                }
            }
        }

        let mut new_func_addrs: FxHashMap<String, u64> = FxHashMap::default();
        for (idx, t) in placed.iter().enumerate() {
            let func = &parsed_objs[t.obj_idx].funcs[t.func_idx];
            if t.trampoline_from.is_none() {
                let Some(addr) = segs.code_vmaddr.checked_add(func_offsets[idx] as u64) else {
                    return Ok(PatchOutcome::Fallback("patch segment vmaddr overflow".into()));
                };
                if t.obj_idx < primary_obj_count {
                    new_func_addrs.insert(func.name.clone(), addr);
                } else {
                    new_func_addrs.entry(func.name.clone()).or_insert(addr);
                }
            }
        }

        if let Some((d_seg_idx, d_vmaddr, d_fileoff, d_seg_size)) = segs.data_seg {
            let mut rebases: Vec<(usize, u64)> = Vec::new();
            for (obj_idx, needed) in needed_const_data.iter().enumerate() {
                if !*needed {
                    continue;
                }
                for csect in &parsed_objs[obj_idx].const_data_sects {
                    let sect_rel_off = const_data_offsets[obj_idx][&csect.sect_idx];
                    for dr in &csect.relocs {
                        let target_addr = match resolve_target_addr(
                            &dr.target,
                            macho::ARM64_RELOC_UNSIGNED,
                            dr.addend,
                            &exe,
                            &rodata_addrs[obj_idx],
                            &const_data_addrs[obj_idx],
                            &new_func_addrs,
                        ) {
                            Ok(a) => a,
                            Err(reason) => {
                                return Ok(PatchOutcome::Fallback(format!(
                                    "__DATA,__const: {reason}"
                                )));
                            }
                        };
                        rebases.push((sect_rel_off + dr.offset, target_addr));
                    }
                }
            }
            rebases.sort_by_key(|(off, _)| *off);
            if let Err(reason) = apply_const_data_rebases(
                &mut binary,
                exe.segments.len(),
                d_seg_idx,
                d_vmaddr,
                d_fileoff,
                d_seg_size,
                exe.text_vmaddr,
                &rebases,
                false,
            ) {
                return Ok(PatchOutcome::Fallback(reason));
            }
        }

        let mut island_pool = BranchIslandPool {
            binary: &mut binary,
            seg_fileoff: segs.code_fileoff,
            seg_vmaddr: segs.code_vmaddr,
            cursor: island_start,
            end: island_end,
            islands: FxHashMap::default(),
        };
        let mut slack_funcs: Vec<unwind_slack::SlackFuncUnwind> = Vec::with_capacity(placed.len());
        for (idx, t) in placed.iter().enumerate() {
            let func = &parsed_objs[t.obj_idx].funcs[t.func_idx];
            let rel_off = func_offsets[idx];
            let Some(new_vmaddr) = segs.code_vmaddr.checked_add(rel_off as u64) else {
                return Ok(PatchOutcome::Fallback("patch segment vmaddr overflow".into()));
            };
            let mut relocated = func.code.clone();
            if let Err(reason) = apply_arm64_relocs(
                &mut relocated, new_vmaddr, &func.relocs, &exe,
                &rodata_addrs[t.obj_idx], &const_data_addrs[t.obj_idx], &new_func_addrs,
                Some(&mut island_pool), None,
            ) {
                return Ok(PatchOutcome::Fallback(format!("{}: {reason}", func.name)));
            }
            island_pool.binary
                [segs.code_fileoff + rel_off..segs.code_fileoff + rel_off + relocated.len()]
                .copy_from_slice(&relocated);
            slack_funcs.push(unwind_slack::SlackFuncUnwind {
                func_vmaddr: new_vmaddr,
                func_len: relocated.len() as u32,
                obj_idx: t.obj_idx,
                func_idx: t.func_idx,
            });
            if let Some((old_vmaddr, old_fileoff, old_slot_size)) = t.trampoline_from {
                let tramp = match encode_trampoline(old_vmaddr, new_vmaddr, old_slot_size) {
                    Ok(b) => b,
                    Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
                };
                island_pool.binary[old_fileoff..old_fileoff + tramp.len()].copy_from_slice(&tramp);
                trampolined_count += 1;
            }
        }
        let tail_off = align_up(island_pool.cursor as u64, 8) as usize;
        drop(island_pool);
        let Some(uw_vmaddr) = segs.code_vmaddr.checked_add(tail_off as u64) else {
            return Ok(PatchOutcome::Fallback("patch segment vmaddr overflow".into()));
        };
        let uw_out = match unwind_slack::emit_slack_unwind_tables(
            base_unwind.as_ref(), &exe, &binary, uw_vmaddr,
            (segs.code_seg_size as usize).saturating_sub(tail_off),
            &slack_funcs, &in_place_lsdas, &parsed_objs, strict_unwind,
        ) {
            Ok(out) => out,
            Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
        };
        let dst_off = segs.code_fileoff + tail_off;
        binary[dst_off..dst_off + uw_out.payload.len()].copy_from_slice(&uw_out.payload);
        for (foff, bytes) in uw_out.file_patches {
            binary[foff..foff + bytes.len()].copy_from_slice(&bytes);
        }
    }

    let tmp_path = binary_path.with_extension("wz-patching");
    std::fs::write(&tmp_path, &binary)
        .map_err(|e| PatchError::io(format!("write {}", tmp_path.display()), e))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = std::fs::metadata(binary_path) {
            let _ = std::fs::set_permissions(&tmp_path, meta.permissions());
        } else {
            let _ = std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o755));
        }
    }

    let mut code_signature_updated = false;
    if cfg!(target_os = "macos") {
        let status = Command::new("/usr/bin/codesign")
            .args(["--force", "--sign", "-"])
            .arg(&tmp_path)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        match status {
            Ok(s) if s.success() => code_signature_updated = true,
            _ => {
                let _ = std::fs::remove_file(&tmp_path);
                return Ok(PatchOutcome::Fallback(
                    "codesign --force --sign - failed".into(),
                ));
            }
        }
    }

    std::fs::rename(&tmp_path, binary_path).map_err(|e| {
        PatchError::io(
            format!("rename {} -> {}", tmp_path.display(), binary_path.display()),
            e,
        )
    })?;

    Ok(PatchOutcome::Patched(PatchReport {
        functions_unchanged: unchanged,
        functions_patched_in_place: in_place_patches.len(),
        functions_trampolined: trampolined_count,
        patch_segment_bytes,
        code_signature_updated,
    }))
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("wz-patch-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn run_ok(cmd: &mut Command) -> String {
        let out = cmd.output().expect("spawn command");
        assert!(
            out.status.success(),
            "command failed: {:?}\nstdout: {}\nstderr: {}",
            cmd,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        String::from_utf8_lossy(&out.stdout).to_string()
    }

    #[test]
    fn patches_function_in_place_and_executes() {
        let dir = temp_dir("inplace");
        let main_c = dir.join("main.c");
        let helper_c = dir.join("helper.c");
        let main_o = dir.join("main.o");
        let helper_o = dir.join("helper.o");
        let bin = dir.join("app");

        std::fs::write(
            &main_c,
            "#include <stdio.h>\nint compute(int x);\nint main(void) { printf(\"%d\\n\", compute(20)); return 0; }\n",
        )
        .unwrap();
        std::fs::write(&helper_c, "int compute(int x) { return x + 1; }\n").unwrap();

        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&main_c).arg("-o").arg(&main_o));
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));
        run_ok(
            Command::new("cc")
                .arg("-Wl,-headerpad,0x200")
                .arg(&main_o)
                .arg(&helper_o)
                .arg("-o")
                .arg(&bin),
        );
        assert_eq!(run_ok(&mut Command::new(&bin)).trim(), "21");

        std::fs::write(&helper_c, "int compute(int x) { return x + 22; }\n").unwrap();
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));

        let outcome = patch_macho_arm64(&bin, &[helper_o.as_path()]).unwrap();
        match outcome {
            PatchOutcome::Patched(r) => {
                assert_eq!(r.functions_patched_in_place, 1);
                assert_eq!(r.functions_trampolined, 0);
                assert_eq!(r.patch_segment_bytes, 0);
                assert!(r.code_signature_updated);
            }
            PatchOutcome::Fallback(reason) => panic!("expected Patched, got Fallback: {reason}"),
        }
        assert_eq!(run_ok(&mut Command::new(&bin)).trim(), "42");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn patches_growing_function_with_trampoline_and_cstring() {
        let dir = temp_dir("trampoline");
        let main_c = dir.join("main.c");
        let helper_c = dir.join("helper.c");
        let main_o = dir.join("main.o");
        let helper_o = dir.join("helper.o");
        let bin = dir.join("app");

        std::fs::write(
            &main_c,
            "#include <stdio.h>\nint greet(int x);\nint main(void) { int r = greet(7); printf(\"%d\\n\", r); return 0; }\n",
        )
        .unwrap();
        std::fs::write(
            &helper_c,
            "#include <stdio.h>\nint greet(int x) { puts(\"v1\"); return x + 1; }\n",
        )
        .unwrap();

        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&main_c).arg("-o").arg(&main_o));
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));
        run_ok(
            Command::new("cc")
                .arg("-Wl,-headerpad,0x200")
                .arg(&main_o)
                .arg(&helper_o)
                .arg("-o")
                .arg(&bin),
        );
        assert_eq!(run_ok(&mut Command::new(&bin)), "v1\n8\n");

        std::fs::write(
            &helper_c,
            "#include <stdio.h>\nint greet(int x) {\n  int a = x * 2;\n  int b = a + 3;\n  int c = b * 4;\n  puts(\"hello-from-patched-segment\");\n  return c + x;\n}\n",
        )
        .unwrap();
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));

        let outcome = patch_macho_arm64(&bin, &[helper_o.as_path()]).unwrap();
        match outcome {
            PatchOutcome::Patched(r) => {
                assert_eq!(r.functions_trampolined, 1);
                assert!(r.patch_segment_bytes >= PAGE_SIZE);
                assert!(r.code_signature_updated);
            }
            PatchOutcome::Fallback(reason) => panic!("expected Patched, got Fallback: {reason}"),
        }
        assert_eq!(
            run_ok(&mut Command::new(&bin)),
            "hello-from-patched-segment\n75\n"
        );

        std::fs::write(
            &helper_c,
            "#include <stdio.h>\nint greet(int x) {\n  puts(\"patched-twice\");\n  return x * 10;\n}\n",
        )
        .unwrap();
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));
        let outcome2 = patch_macho_arm64(&bin, &[helper_o.as_path()]).unwrap();
        assert!(matches!(outcome2, PatchOutcome::Patched(_)));
        assert_eq!(run_ok(&mut Command::new(&bin)), "patched-twice\n70\n");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fails_closed_when_new_symbol_added() {
        let dir = temp_dir("fallback");
        let main_c = dir.join("main.c");
        let helper_c = dir.join("helper.c");
        let main_o = dir.join("main.o");
        let helper_o = dir.join("helper.o");
        let bin = dir.join("app");

        std::fs::write(
            &main_c,
            "int compute(int x);\nint main(void) { return compute(1) - 2; }\n",
        )
        .unwrap();
        std::fs::write(&helper_c, "int compute(int x) { return x + 1; }\n").unwrap();

        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&main_c).arg("-o").arg(&main_o));
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));
        run_ok(
            Command::new("cc")
                .arg("-Wl,-headerpad,0x200")
                .arg(&main_o)
                .arg(&helper_o)
                .arg("-o")
                .arg(&bin),
        );

        std::fs::write(
            &helper_c,
            "extern int nonexistent_external_fn(int x);\nint compute(int x) { return nonexistent_external_fn(x); }\n",
        )
        .unwrap();
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));

        let outcome = patch_macho_arm64(&bin, &[helper_o.as_path()]).unwrap();
        assert!(matches!(outcome, PatchOutcome::Fallback(_)), "got {outcome:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn required_roots_pass_when_present_and_fail_closed_when_missing() {
        let dir = temp_dir("roots");
        let main_c = dir.join("main.c");
        let helper_c = dir.join("helper.c");
        let main_o = dir.join("main.o");
        let helper_o = dir.join("helper.o");
        let bin = dir.join("app");

        std::fs::write(
            &main_c,
            "#include <stdio.h>\nint compute(int x);\nint main(void) { printf(\"%d\\n\", compute(20)); return 0; }\n",
        )
        .unwrap();
        std::fs::write(&helper_c, "int compute(int x) { return x + 1; }\n").unwrap();
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&main_c).arg("-o").arg(&main_o));
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));
        run_ok(
            Command::new("cc")
                .arg("-Wl,-headerpad,0x200")
                .arg(&main_o)
                .arg(&helper_o)
                .arg("-o")
                .arg(&bin),
        );
        std::fs::write(&helper_c, "int compute(int x) { return x + 22; }\n").unwrap();
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));

        let before = std::fs::read(&bin).unwrap();
        let outcome = patch_macho_arm64_with_roots(
            &bin,
            &[helper_o.as_path()],
            &["compute", "missing_root"],
        )
        .unwrap();
        match outcome {
            PatchOutcome::Fallback(reason) => assert!(reason.contains("`missing_root`"), "{reason}"),
            PatchOutcome::Patched(_) => panic!("expected Fallback for a missing required root"),
        }
        assert_eq!(std::fs::read(&bin).unwrap(), before);
        assert_eq!(run_ok(&mut Command::new(&bin)).trim(), "21");

        let outcome =
            patch_macho_arm64_with_roots(&bin, &[helper_o.as_path()], &["compute", "_compute", ""])
                .unwrap();
        match outcome {
            PatchOutcome::Patched(r) => assert_eq!(r.functions_patched_in_place, 1),
            PatchOutcome::Fallback(reason) => panic!("expected Patched, got Fallback: {reason}"),
        }
        assert_eq!(run_ok(&mut Command::new(&bin)).trim(), "42");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prepared_mmap_patch_updates_codesign_incrementally_and_passes_strict_verify() {
        let dir = temp_dir("mmap-codesign");
        let main_c = dir.join("main.c");
        let helper_c = dir.join("helper.c");
        let main_o = dir.join("main.o");
        let helper_o = dir.join("helper.o");
        let bin = dir.join("app");
        let prep = dir.join("app.prepared");
        let patched = dir.join("app.patched");

        std::fs::write(
            &main_c,
            "#include <stdio.h>\nconst char* msg(void);\nint main(void) { puts(msg()); return 0; }\n",
        )
        .unwrap();
        std::fs::write(&helper_c, "const char* msg(void) { return \"v1\"; }\n").unwrap();
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&main_c).arg("-o").arg(&main_o));
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));
        run_ok(
            Command::new("cc")
                .arg("-Wl,-headerpad,0x200")
                .arg(&main_o)
                .arg(&helper_o)
                .arg("-o")
                .arg(&bin),
        );
        assert_eq!(run_ok(&mut Command::new(&bin)).trim(), "v1");

        assert!(prepare_patchable_base(&bin, &prep).unwrap());
        let prep_len = std::fs::metadata(&prep).unwrap().len();

        std::fs::write(
            &helper_c,
            "const char* msg(void) { return \"v2-mmap-incremental-codesign-verified\"; }\n",
        )
        .unwrap();
        run_ok(Command::new("cc").args(["-O0", "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));

        std::fs::copy(&prep, &patched).unwrap();
        let outcome = patch_macho_arm64_with_roots(&patched, &[helper_o.as_path()], &["msg"]).unwrap();
        match outcome {
            PatchOutcome::Patched(r) => {
                assert_eq!(r.functions_trampolined, 1);
                assert!(r.code_signature_updated);
            }
            PatchOutcome::Fallback(reason) => panic!("expected mmap Patched, got Fallback: {reason}"),
        }
        assert_eq!(std::fs::metadata(&patched).unwrap().len(), prep_len);
        run_ok(Command::new("/usr/bin/codesign").args(["--verify", "--strict"]).arg(&patched));
        assert_eq!(
            run_ok(&mut Command::new(&patched)).trim(),
            "v2-mmap-incremental-codesign-verified"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn patches_const_data_pointer_tables_for_both_dyld_info_and_chained_fixups() {
        for (tag, minos) in [
            ("dyldinfo", "-mmacosx-version-min=11.0"),
            ("chained", "-mmacosx-version-min=14.0"),
        ] {
            let dir = temp_dir(&format!("constdata-{tag}"));
            let main_c = dir.join("main.c");
            let helper_c = dir.join("helper.c");
            let main_o = dir.join("main.o");
            let helper_o = dir.join("helper.o");
            let bin = dir.join("app");

            std::fs::write(
                &main_c,
                "#include <stdio.h>\nconst char* lookup(int idx);\nint main(void) { printf(\"%s|%s\\n\", lookup(0), lookup(1)); return 0; }\n",
            )
            .unwrap();
            std::fs::write(
                &helper_c,
                "static const char* const TABLE[2] = { \"orig-a\", \"orig-b\" };\nconst char* lookup(int idx) { return TABLE[idx & 1]; }\n",
            )
            .unwrap();

            run_ok(Command::new("cc").args(["-O0", minos, "-c"]).arg(&main_c).arg("-o").arg(&main_o));
            run_ok(Command::new("cc").args(["-O0", minos, "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));
            run_ok(
                Command::new("cc")
                    .args([minos, "-Wl,-headerpad,0x200"])
                    .arg(&main_o)
                    .arg(&helper_o)
                    .arg("-o")
                    .arg(&bin),
            );
            assert_eq!(run_ok(&mut Command::new(&bin)).trim(), "orig-a|orig-b");

            // Exercise the prepared path with *only* indirect references to string data.
            let prep = dir.join("app.prepared");
            assert!(prepare_patchable_base(&bin, &prep).unwrap());
            let len = std::fs::metadata(&prep).unwrap().len();
            std::fs::write(
                &helper_c,
                "static const char* const TABLE[2] = { \"indirect-alpha\", \"indirect-beta\" };\n\
                 const char* lookup(int idx) { return TABLE[idx & 1]; }\n",
            ).unwrap();
            run_ok(Command::new("cc").args(["-O0", minos, "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));
            let obj = parse_object_file(&std::fs::read(&helper_o).unwrap(), false).unwrap();
            assert!(obj.funcs.iter().all(|f| !f.uses_local_rodata));
            assert!(obj.funcs.iter().any(|f| f.uses_local_const_data));
            let outcome = patch_macho_arm64_with_roots(&prep, &[&helper_o], &["lookup"]).unwrap();
            assert!(matches!(outcome, PatchOutcome::Patched(_)), "{tag}: {outcome:?}");
            assert_eq!(std::fs::metadata(&prep).unwrap().len(), len);
            run_ok(Command::new("/usr/bin/codesign").args(["--verify", "--strict"]).arg(&prep));
            assert_eq!(run_ok(&mut Command::new(&prep)).trim(), "indirect-alpha|indirect-beta");

            std::fs::write(
                &helper_c,
                "static const char* v2_tag(void) { return \"fn-v2\"; }\n\
                 static const char* (*const FN_PTR)(void) = v2_tag;\n\
                 static const char* const TABLE[2] = { \"patched-alpha-longer\", \"patched-beta-longer\" };\n\
                 const char* lookup(int idx) { return idx == 0 ? TABLE[0] : FN_PTR(); }\n",
            )
            .unwrap();
            run_ok(Command::new("cc").args(["-O0", minos, "-c"]).arg(&helper_c).arg("-o").arg(&helper_o));

            let outcome = patch_macho_arm64(&bin, &[helper_o.as_path()]).unwrap();
            match outcome {
                PatchOutcome::Patched(r) => {
                    assert_eq!(r.functions_trampolined, 1, "tag={tag}");
                    assert!(
                        r.patch_segment_bytes >= 2 * PAGE_SIZE,
                        "tag={tag} seg={}",
                        r.patch_segment_bytes
                    );
                    assert!(r.code_signature_updated, "tag={tag}");
                }
                PatchOutcome::Fallback(reason) => {
                    panic!("tag={tag}: expected Patched, got Fallback: {reason}")
                }
            }
            assert_eq!(
                run_ok(&mut Command::new(&bin)).trim(),
                "patched-alpha-longer|fn-v2"
            );
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn pc_relative_branch_island_and_trampoline_encoding() {
        for (from, to) in [
            (0x1_09a5_1234u64, 0x1_0000_0458u64),
            (0x1_0000_0458u64, 0x1_09a5_1234u64),
            (0x1_0000_0000u64, 0x1_ffff_fffcu64),
        ] {
            let bytes = encode_pc_relative_jump_x16(from, to).expect("within ±4 GiB");
            let adrp = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
            let add = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
            let br = u32::from_le_bytes(bytes[8..12].try_into().unwrap());

            assert_eq!(adrp & 0x9F00_001F, 0x9000_0010, "ADRP X16");
            assert_eq!(add & 0xFFC0_03FF, 0x9100_0210, "ADD X16, X16, #imm12");
            assert_eq!(br, 0xD61F_0200, "BR X16");

            let slide = 0x0000_0002_489c_0000u64;
            let immlo = (adrp >> 29) & 3;
            let immhi = (adrp >> 5) & 0x7_FFFF;
            let raw_imm21 = (immhi << 2) | immlo;
            let signed_pages = (((raw_imm21 as i32) << 11) >> 11) as i64;
            let page_off = ((add >> 10) & 0xFFF) as u64;
            let computed =
                (((from + slide) & !0xFFF) as i64 + (signed_pages << 12)) as u64 + page_off;
            assert_eq!(computed, to + slide, "ASLR-slid target mismatch");

            let tramp = encode_trampoline(from, to, 12).expect("12-byte trampoline");
            assert_eq!(tramp.as_slice(), &bytes);
            assert!(
                encode_trampoline(from, to, 8).is_err(),
                "fail closed when slot < 12B"
            );
        }

        assert!(encode_pc_relative_jump_x16(0x1_0000_0000, 0x2_0000_0000).is_err());
    }

    #[test]
    fn prepared_base_stamp_rejects_stale_prepared_after_source_replacement() {
        let dir = std::env::temp_dir().join(format!("wz-prep-stamp-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");
        let symidx = prep.with_extension("prepared.symidx");
        let stamp = prepared_stamp_path(&prep);

        std::fs::write(&src, b"v1-binary").unwrap();
        std::fs::write(&prep, b"prepared-v1").unwrap();
        std::fs::write(&symidx, b"symidx-v1").unwrap();
        let s1 = file_source_stamp(&src).unwrap();
        std::fs::write(&stamp, &s1).unwrap();
        assert!(prepared_base_matches_source(&src, &prep));

        let src_new = dir.join("app.prev.new");
        std::fs::write(&src_new, b"v2-binary-longer").unwrap();
        std::fs::rename(&src_new, &src).unwrap();
        assert!(!prepared_base_matches_source(&src, &prep));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
