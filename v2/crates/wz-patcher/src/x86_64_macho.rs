//! Clean-room Intel macOS (`x86_64-apple-darwin`) Mach-O 64 non-leaf binary patcher.
//!
//! Mirrors [`crate::arm64_macho`] and [`crate::x86_64_elf`] for `MH_MAGIC_64` /
//! `CPU_TYPE_X86_64` (`0x0100_0007`) Mach-O executables:
//! - Base preparation ([`prepare_patchable_macho_x86_64_base`]) inserts 4 KiB
//!   page-aligned `__WHIZZLER_P` (`R-X`, `0xCC`-filled) and `__WHIZZLER_D`
//!   (`RW-`, zero-filled) slack segments before `__LINKEDIT`, shifting all
//!   `__LINKEDIT`-pointing load commands cleanly and writing `.prepared.symidx`
//!   + `.prepared.src` metadata.
//! - Patching ([`patch_macho_x86_64`] / [`patch_macho_x86_64_with_roots`])
//!   supports **both leaf and non-leaf** functions via 5-byte `E9 rel32` entry
//!   detours (verifying `slot_size >= 5` and non-aliased entry symbols), full
//!   x86-64 Mach-O relocations (`X86_64_RELOC_UNSIGNED`, `X86_64_RELOC_SIGNED`,
//!   `SIGNED_1/2/4`, `X86_64_RELOC_BRANCH`, `X86_64_RELOC_GOT_LOAD` with safe
//!   `MOV` -> `LEA` relaxation, `X86_64_RELOC_GOT`, paired
//!   `X86_64_RELOC_SUBTRACTOR`/`UNSIGNED`, and `X86_64_RELOC_TLV`),
//!   `__DATA,__const` dyld rebases, and `__TEXT,__eh_frame` DWARF unwind
//!   CIE/FDE preservation & relocation.
//!
//! Strictly fail-closed: missing roots, aliased entry addresses, slots `< 5`
//! bytes, unresolved external symbols, unpaired `SUBTRACTOR` relocations,
//! text-section `UNSIGNED` relocations, mutable `__DATA,__data`/`__bss`,
//! malformed `__eh_frame`, or slack exhaustion return [`PatchOutcome::Fallback`]
//! without modifying the target binary.

use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use object::macho;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::PatchError;
use crate::arm64_macho::{
    PATCH_DATA_SECTNAME, PATCH_DATA_SEGNAME, PATCH_SECTNAME, PATCH_SEGNAME, PatchOutcome,
    PatchReport, cstr_bytes_at, encode_segment_command, file_source_stamp, push_uleb128,
    write_symbol_index_for_binary,
};
#[cfg(unix)]
use crate::code_signature;
pub use crate::eh_frame::EhFrameDeltaInfo;
use crate::eh_frame::{
    DW_EH_PE_PCREL, EH_FRAME_TRAILER_LEN, ParsedEhFrame, decode_fde_pc_begin_vaddr,
    parse_eh_frame, patch_fde_cie_ptr, patch_fde_pc_begin,
};

const X86_64_PAGE_SIZE: u64 = 0x1000; // 4 KiB on x86_64-apple-darwin

/// Default RX slack capacity reserved in `__WHIZZLER_P` (1 MiB).
pub const MACHO_X86_64_PATCH_SEG_SIZE: usize = 1024 * 1024;
/// Default RW slack capacity reserved in `__WHIZZLER_D` (256 KiB).
pub const MACHO_X86_64_DATA_SEG_SIZE: usize = 256 * 1024;

// ---------------------------------------------------------------------------
// Little-endian & alignment helpers
// ---------------------------------------------------------------------------

#[inline]
fn read_le_u32(buf: &[u8], off: usize) -> Result<u32, String> {
    let b: [u8; 4] = buf
        .get(off..off + 4)
        .ok_or_else(|| format!("Mach-O x86-64 out-of-bounds u32 read at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u32::from_le_bytes(b))
}

#[inline]
fn read_le_i32(buf: &[u8], off: usize) -> Result<i32, String> {
    Ok(read_le_u32(buf, off)? as i32)
}

#[inline]
fn read_le_u64(buf: &[u8], off: usize) -> Result<u64, String> {
    let b: [u8; 8] = buf
        .get(off..off + 8)
        .ok_or_else(|| format!("Mach-O x86-64 out-of-bounds u64 read at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u64::from_le_bytes(b))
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
fn align_up_u64(v: u64, align: u64) -> u64 {
    if align <= 1 {
        return v;
    }
    debug_assert!(align.is_power_of_two());
    (v + align - 1) & !(align - 1)
}

#[inline]
fn align_up_usize(v: usize, align: usize) -> usize {
    if align <= 1 {
        return v;
    }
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

static MACHO_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn write_atomic_exec(path: &Path, bytes: &[u8], perm_source: Option<&Path>) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let seq = MACHO_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = Path::new(&format!(
        "{}.tmp-{}-{seq}",
        path.display(),
        std::process::id()
    ))
    .to_path_buf();
    fs::write(&tmp, bytes)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Some(src) = perm_source {
            if let Ok(meta) = fs::metadata(src) {
                let _ = fs::set_permissions(&tmp, meta.permissions());
            } else {
                let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o755));
            }
        }
    }
    #[cfg(not(unix))]
    let _ = perm_source;
    fs::rename(&tmp, path).inspect_err(|_| {
        let _ = fs::remove_file(&tmp);
    })
}

// ---------------------------------------------------------------------------
// Mach-O x86-64 Executable Representation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct MachOSegInfo {
    name: String,
    vmaddr: u64,
    fileoff: u64,
    filesize: u64,
}

#[derive(Debug, Clone)]
struct MachOSectInfo {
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
struct MachOTextSlot {
    vmaddr: u64,
    fileoff: usize,
    slot_size: usize,
    aliased: bool,
}

struct MachOX86ExeInfo {
    ncmds: u32,
    sizeofcmds: u32,
    first_section_fileoff: u64,
    segments: Vec<MachOSegInfo>,
    linkedit_idx: usize,
    patch_seg_idx: Option<usize>,
    data_seg_idx: Option<usize>,
    has_code_signature: bool,
    sym_addrs: FxHashMap<String, u64>,
    text_slots: FxHashMap<String, MachOTextSlot>,
    stub_addrs: FxHashMap<String, u64>,
    got_addrs: FxHashMap<String, u64>,
    tlv_ptr_addrs: FxHashMap<String, u64>,
    tlv_var_addrs: FxHashMap<String, u64>,
}

fn parse_function_starts(
    buf: &[u8],
    dataoff: usize,
    datasize: usize,
    text_seg_vmaddr: u64,
) -> Result<Vec<u64>, String> {
    let slice = buf
        .get(dataoff..dataoff.saturating_add(datasize))
        .ok_or_else(|| "LC_FUNCTION_STARTS out of file bounds".to_string())?;
    let mut out = Vec::new();
    let mut addr = text_seg_vmaddr;
    let mut cur = 0usize;
    while cur < slice.len() {
        let mut delta = 0u64;
        let mut shift = 0u32;
        let mut finished = false;
        for _ in 0..10 {
            if cur >= slice.len() {
                return Err("truncated ULEB128 in LC_FUNCTION_STARTS".into());
            }
            let b = slice[cur];
            cur += 1;
            let low = (b & 0x7F) as u64;
            if shift == 63 && low > 1 {
                return Err("ULEB128 overflow in LC_FUNCTION_STARTS".into());
            }
            delta |= low << shift;
            if (b & 0x80) == 0 {
                finished = true;
                break;
            }
            shift += 7;
        }
        if !finished {
            return Err("ULEB128 too long in LC_FUNCTION_STARTS".into());
        }
        if delta == 0 {
            break;
        }
        addr = addr
            .checked_add(delta)
            .ok_or_else(|| "LC_FUNCTION_STARTS address overflow".to_string())?;
        out.push(addr);
    }
    Ok(out)
}

fn parse_macho_x86_64_exe(buf: &[u8]) -> Result<MachOX86ExeInfo, String> {
    if buf.len() < 32 {
        return Err("binary too small for mach_header_64".into());
    }
    let magic = read_le_u32(buf, 0)?;
    if magic != macho::MH_MAGIC_64 {
        return Err(format!("not a 64-bit little-endian Mach-O (magic {magic:#x})"));
    }
    let cputype = read_le_u32(buf, 4)?;
    if cputype != macho::CPU_TYPE_X86_64 {
        return Err(format!("not x86-64 Mach-O (cputype {cputype:#x})"));
    }
    let filetype = read_le_u32(buf, 12)?;
    if filetype != macho::MH_EXECUTE {
        return Err(format!("not an executable Mach-O (filetype {filetype:#x})"));
    }
    let ncmds = read_le_u32(buf, 16)?;
    let sizeofcmds = read_le_u32(buf, 20)?;
    if 32usize
        .checked_add(sizeofcmds as usize)
        .is_none_or(|end| end > buf.len())
    {
        return Err("Mach-O load commands exceed file size".into());
    }

    let mut segments = Vec::new();
    let mut sections: Vec<MachOSectInfo> = Vec::new();
    let mut first_section_fileoff = u64::MAX;
    let mut symoff = 0usize;
    let mut nsyms = 0usize;
    let mut stroff = 0usize;
    let mut strsize = 0usize;
    let mut indirectsymoff = 0usize;
    let mut nindirectsyms = 0usize;
    let mut func_starts_range: Option<(usize, usize)> = None;
    let mut has_code_signature = false;

    let mut pos = 32usize;
    for _ in 0..ncmds {
        if pos + 8 > 32 + sizeofcmds as usize {
            return Err("truncated Mach-O load command".into());
        }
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
                segments.push(MachOSegInfo {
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
                    sections.push(MachOSectInfo {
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
            macho::LC_SYMTAB if cmdsize >= 24 => {
                symoff = read_le_u32(buf, pos + 8)? as usize;
                nsyms = read_le_u32(buf, pos + 12)? as usize;
                stroff = read_le_u32(buf, pos + 16)? as usize;
                strsize = read_le_u32(buf, pos + 20)? as usize;
            }
            macho::LC_DYSYMTAB if cmdsize >= 64 => {
                indirectsymoff = read_le_u32(buf, pos + 56)? as usize;
                nindirectsyms = read_le_u32(buf, pos + 60)? as usize;
            }
            macho::LC_FUNCTION_STARTS if cmdsize >= 16 => {
                let dataoff = read_le_u32(buf, pos + 8)? as usize;
                let datasize = read_le_u32(buf, pos + 12)? as usize;
                if datasize > 0 {
                    func_starts_range = Some((dataoff, datasize));
                }
            }
            macho::LC_CODE_SIGNATURE => {
                has_code_signature = true;
            }
            _ => {}
        }
        pos += cmdsize;
    }

    let linkedit_idx = segments
        .iter()
        .position(|s| s.name == "__LINKEDIT")
        .ok_or_else(|| "executable has no __LINKEDIT segment".to_string())?;
    let patch_seg_idx = segments.iter().position(|s| s.name == "__WHIZZLER_P");
    let data_seg_idx = segments.iter().position(|s| s.name == "__WHIZZLER_D");
    for idx in [patch_seg_idx, data_seg_idx].into_iter().flatten() {
        let seg = &segments[idx];
        if !seg
            .fileoff
            .checked_add(seg.filesize)
            .is_some_and(|end| end <= buf.len() as u64)
        {
            return Err(format!(
                "{} segment file range ({:#x} + {:#x}) exceeds binary size ({:#x})",
                seg.name,
                seg.fileoff,
                seg.filesize,
                buf.len()
            ));
        }
        if seg.vmaddr.checked_add(seg.filesize).is_none() {
            return Err(format!("{} segment vmaddr overflow", seg.name));
        }
    }
    let text_vmaddr = segments
        .iter()
        .find(|s| s.name == "__TEXT")
        .map(|s| s.vmaddr)
        .ok_or_else(|| "executable has no __TEXT segment".to_string())?;

    let text_sect_idx = sections
        .iter()
        .position(|s| s.segname == "__TEXT" && s.sectname == "__text")
        .ok_or_else(|| "executable has no __TEXT,__text section".to_string())?;
    let text_sect = &sections[text_sect_idx];
    let text_sect_num = (text_sect_idx + 1) as u8;
    let text_end = text_sect
        .addr
        .checked_add(text_sect.size)
        .ok_or_else(|| "__TEXT,__text address overflow".to_string())?;
    if (text_sect.offset as usize)
        .checked_add(text_sect.size as usize)
        .is_none_or(|end| end > buf.len())
    {
        return Err("__TEXT,__text out of file bounds".into());
    }

    // Track section ordinals for `S_THREAD_LOCAL_VARIABLES` so local TLV descriptors are identified.
    let tlv_var_sect_nums: FxHashSet<u8> = sections
        .iter()
        .enumerate()
        .filter(|(_, s)| (s.flags & macho::SECTION_TYPE) == macho::S_THREAD_LOCAL_VARIABLES)
        .map(|(idx, _)| (idx + 1) as u8)
        .collect();

    let mut sym_addrs: FxHashMap<String, u64> = FxHashMap::default();
    let mut tlv_var_addrs: FxHashMap<String, u64> = FxHashMap::default();
    let mut text_slots: FxHashMap<String, MachOTextSlot> = FxHashMap::default();
    let mut boundary_addrs: Vec<u64> = Vec::new();
    if let Some((foff, fsz)) = func_starts_range {
        for addr in parse_function_starts(buf, foff, fsz, text_vmaddr)? {
            if addr >= text_sect.addr && addr < text_end {
                boundary_addrs.push(addr);
            }
        }
    }

    if nsyms > 0
        && symoff.saturating_add(nsyms.saturating_mul(16)) <= buf.len()
        && stroff.saturating_add(strsize) <= buf.len()
    {
        let mut text_defs: Vec<(String, u64)> = Vec::new();
        let mut text_addr_names: FxHashMap<u64, FxHashSet<String>> = FxHashMap::default();
        for i in 0..nsyms {
            let off = symoff + i * 16;
            let n_type = buf[off + 4];
            if (n_type & macho::N_STAB) != 0 || (n_type & macho::N_TYPE) != macho::N_SECT {
                continue;
            }
            let n_sect = buf[off + 5];
            let n_value = read_le_u64(buf, off + 8)?;
            let n_strx = read_le_u32(buf, off)? as usize;
            if n_strx >= strsize {
                continue;
            }
            let name = cstr_at(buf, stroff + n_strx);
            if name.is_empty() {
                continue;
            }
            sym_addrs.entry(name.to_string()).or_insert(n_value);
            if tlv_var_sect_nums.contains(&n_sect) {
                tlv_var_addrs.entry(name.to_string()).or_insert(n_value);
            }
            if n_sect == text_sect_num && n_value >= text_sect.addr && n_value < text_end {
                boundary_addrs.push(n_value);
                if text_addr_names
                    .entry(n_value)
                    .or_default()
                    .insert(name.to_string())
                {
                    text_defs.push((name.to_string(), n_value));
                }
            }
        }
        boundary_addrs.sort_unstable();
        boundary_addrs.dedup();
        for (name, vmaddr) in text_defs {
            let next_addr = match boundary_addrs.binary_search(&vmaddr) {
                Ok(idx) if idx + 1 < boundary_addrs.len() => boundary_addrs[idx + 1],
                _ => text_end,
            };
            let slot_size = next_addr.saturating_sub(vmaddr) as usize;
            let fileoff = (text_sect.offset as usize) + (vmaddr - text_sect.addr) as usize;
            let aliased = text_addr_names
                .get(&vmaddr)
                .is_some_and(|names| names.len() > 1);
            text_slots.insert(
                name,
                MachOTextSlot {
                    vmaddr,
                    fileoff,
                    slot_size,
                    aliased,
                },
            );
        }
    }

    // Parse indirect symbol pointers: stubs, GOT slots, and TLV pointer slots.
    let mut stub_addrs = FxHashMap::default();
    let mut got_addrs = FxHashMap::default();
    let mut tlv_ptr_addrs = FxHashMap::default();
    if nindirectsyms > 0
        && indirectsymoff.saturating_add(nindirectsyms.saturating_mul(4)) <= buf.len()
        && symoff.saturating_add(nsyms.saturating_mul(16)) <= buf.len()
        && stroff.saturating_add(strsize) <= buf.len()
    {
        let sym_name_at = |sym_idx: usize| -> Option<String> {
            if sym_idx >= nsyms {
                return None;
            }
            let n_strx = read_le_u32(buf, symoff + sym_idx * 16).ok()? as usize;
            if n_strx >= strsize {
                return None;
            }
            let s = cstr_at(buf, stroff + n_strx);
            (!s.is_empty()).then(|| s.to_string())
        };
        for sect in &sections {
            let stype = sect.flags & macho::SECTION_TYPE;
            let (stride, dest): (u64, &mut FxHashMap<String, u64>) =
                if stype == macho::S_SYMBOL_STUBS && sect.reserved2 > 0 {
                    (sect.reserved2 as u64, &mut stub_addrs)
                } else if stype == macho::S_NON_LAZY_SYMBOL_POINTERS {
                    (8, &mut got_addrs)
                } else if stype == macho::S_THREAD_LOCAL_VARIABLE_POINTERS {
                    (8, &mut tlv_ptr_addrs)
                } else {
                    continue;
                };
            let count = (sect.size / stride) as usize;
            let start = sect.reserved1 as usize;
            for i in 0..count {
                if start + i >= nindirectsyms {
                    break;
                }
                let sym_idx = read_le_u32(buf, indirectsymoff + (start + i) * 4)? as usize;
                if let Some(name) = sym_name_at(sym_idx) {
                    dest.entry(name).or_insert(sect.addr + (i as u64) * stride);
                }
            }
        }
    }

    Ok(MachOX86ExeInfo {
        ncmds,
        sizeofcmds,
        first_section_fileoff,
        segments,
        linkedit_idx,
        patch_seg_idx,
        data_seg_idx,
        has_code_signature,
        sym_addrs,
        text_slots,
        stub_addrs,
        got_addrs,
        tlv_ptr_addrs,
        tlv_var_addrs,
    })
}

// ---------------------------------------------------------------------------
// Base Binary Preparation (`__WHIZZLER_P` / `__WHIZZLER_D` + `.prepared.symidx`)
// ---------------------------------------------------------------------------

fn insert_macho_x86_64_slack_segments(
    buf: &mut Vec<u8>,
    exe: &MachOX86ExeInfo,
    patch_seg_size: usize,
    data_seg_size: usize,
) -> Result<(), String> {
    if exe.patch_seg_idx.is_some() {
        return Ok(());
    }
    let code_seg_size = align_up_u64(patch_seg_size as u64, X86_64_PAGE_SIZE).max(X86_64_PAGE_SIZE);
    let data_seg_size_aligned = if data_seg_size > 0 {
        align_up_u64(data_seg_size as u64, X86_64_PAGE_SIZE).max(X86_64_PAGE_SIZE)
    } else {
        0
    };
    let linkedit = &exe.segments[exe.linkedit_idx];

    let added_segs: u32 = if data_seg_size_aligned > 0 { 2 } else { 1 };
    let new_cmd_size = (72 + 80) * added_segs as usize;
    let header_end = 32 + exe.sizeofcmds as usize;
    if header_end + new_cmd_size > exe.first_section_fileoff as usize {
        return Err(format!(
            "not enough Mach-O header padding ({} bytes free, need {new_cmd_size})",
            (exe.first_section_fileoff as usize).saturating_sub(header_end)
        ));
    }

    let code_vmaddr = linkedit.vmaddr;
    let code_fileoff = linkedit.fileoff as usize;
    let delta = code_seg_size + data_seg_size_aligned;

    let mut linkedit_cmd_pos: Option<usize> = None;
    let mut pos = 32usize;
    for _ in 0..exe.ncmds {
        let cmd = read_le_u32(buf, pos)?;
        let cmdsize = read_le_u32(buf, pos + 4)? as usize;
        match cmd {
            macho::LC_SEGMENT_64 => {
                if cstr_from_fixed(&buf[pos + 8..pos + 24]) == "__LINKEDIT" {
                    linkedit_cmd_pos = Some(pos);
                    let vm = read_le_u64(buf, pos + 24)?;
                    let fo = read_le_u64(buf, pos + 40)?;
                    write_le_u64(buf, pos + 24, vm + delta);
                    write_le_u64(buf, pos + 40, fo + delta);
                }
            }
            macho::LC_SYMTAB => {
                for field_off in [8usize, 16usize] {
                    let v = read_le_u32(buf, pos + field_off)?;
                    if v != 0 && (v as u64) >= linkedit.fileoff {
                        write_le_u32(buf, pos + field_off, v + delta as u32);
                    }
                }
            }
            macho::LC_DYSYMTAB => {
                for field_off in [32usize, 40, 48, 56, 64, 72] {
                    let v = read_le_u32(buf, pos + field_off)?;
                    if v != 0 && (v as u64) >= linkedit.fileoff {
                        write_le_u32(buf, pos + field_off, v + delta as u32);
                    }
                }
            }
            macho::LC_DYLD_INFO | macho::LC_DYLD_INFO_ONLY => {
                for field_off in [8usize, 16, 24, 32, 40] {
                    let v = read_le_u32(buf, pos + field_off)?;
                    if v != 0 && (v as u64) >= linkedit.fileoff {
                        write_le_u32(buf, pos + field_off, v + delta as u32);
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
                    write_le_u32(buf, pos + 8, dataoff + delta as u32);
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
        &PATCH_SEGNAME,
        &PATCH_SECTNAME,
        code_vmaddr,
        code_fileoff,
        code_seg_size,
        macho::VM_PROT_READ | macho::VM_PROT_EXECUTE,
        macho::S_REGULAR | macho::S_ATTR_SOME_INSTRUCTIONS,
    );
    buf[insert_cmd_pos..insert_cmd_pos + 152].copy_from_slice(&p_cmd);

    if data_seg_size_aligned > 0 {
        let data_vmaddr = code_vmaddr + code_seg_size;
        let data_fileoff = code_fileoff + code_seg_size as usize;
        let d_cmd = encode_segment_command(
            &PATCH_DATA_SEGNAME,
            &PATCH_DATA_SECTNAME,
            data_vmaddr,
            data_fileoff,
            data_seg_size_aligned,
            macho::VM_PROT_READ | macho::VM_PROT_WRITE,
            macho::S_REGULAR,
        );
        buf[insert_cmd_pos + 152..insert_cmd_pos + 304].copy_from_slice(&d_cmd);
    }

    write_le_u32(buf, 16, exe.ncmds + added_segs);
    write_le_u32(buf, 20, exe.sizeofcmds + new_cmd_size as u32);

    let tail = buf.split_off(code_fileoff);
    buf.resize(code_fileoff + code_seg_size as usize, 0xCC);
    buf.resize(code_fileoff + delta as usize, 0);
    buf.extend_from_slice(&tail);

    Ok(())
}

/// Prepare a patchable Intel macOS (`x86_64-apple-darwin`) Mach-O 64 base
/// executable (`dst_prepared`) with default 1 MiB `__WHIZZLER_P` (`R-X`) and
/// 256 KiB `__WHIZZLER_D` (`RW-`) slack segments, `.prepared.symidx`, and
/// `.prepared.src` stamp matching [`crate::prepared_base_matches_source`].
pub fn prepare_patchable_macho_x86_64_base(
    src_binary: &Path,
    dst_prepared: &Path,
) -> Result<bool, PatchError> {
    prepare_patchable_macho_x86_64_base_with_sizes(
        src_binary,
        dst_prepared,
        MACHO_X86_64_PATCH_SEG_SIZE,
        MACHO_X86_64_DATA_SEG_SIZE,
    )
}

/// Variant of [`prepare_patchable_macho_x86_64_base`] with explicit
/// `__WHIZZLER_P` and `__WHIZZLER_D` slack sizes (rounded up to 4 KiB pages).
pub fn prepare_patchable_macho_x86_64_base_with_sizes(
    src_binary: &Path,
    dst_prepared: &Path,
    patch_seg_size: usize,
    data_seg_size: usize,
) -> Result<bool, PatchError> {
    let Some(stamp_before) = file_source_stamp(src_binary) else {
        return Ok(false);
    };
    let mut binary = fs::read(src_binary)
        .map_err(|e| PatchError::io(format!("read {}", src_binary.display()), e))?;
    let Ok(exe) = parse_macho_x86_64_exe(&binary) else {
        return Ok(false);
    };
    if exe.patch_seg_idx.is_none()
        && insert_macho_x86_64_slack_segments(&mut binary, &exe, patch_seg_size, data_seg_size)
            .is_err()
    {
        return Ok(false);
    }

    let tmp_path = dst_prepared.with_extension(format!(
        "preparing-{}-{}",
        std::process::id(),
        MACHO_TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    if let Some(parent) = tmp_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(&tmp_path, &binary)
        .map_err(|e| PatchError::io(format!("write {}", tmp_path.display()), e))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(src_binary) {
            let _ = fs::set_permissions(&tmp_path, meta.permissions());
        } else {
            let _ = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o755));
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
            let _ = fs::remove_file(&tmp_path);
            return Ok(false);
        }
    }

    if file_source_stamp(src_binary).as_deref() != Some(stamp_before.as_str()) {
        let _ = fs::remove_file(&tmp_path);
        return Ok(false);
    }

    let stamp_path = dst_prepared.with_extension("prepared.src");
    let symidx_path = dst_prepared.with_extension("prepared.symidx");
    let _ = fs::remove_file(&stamp_path);
    let _ = fs::remove_file(&symidx_path);
    fs::rename(&tmp_path, dst_prepared).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        PatchError::io(
            format!("rename {} -> {}", tmp_path.display(), dst_prepared.display()),
            e,
        )
    })?;
    let signed_size = fs::metadata(dst_prepared)
        .map(|m| m.len())
        .unwrap_or(binary.len() as u64);
    let idx_ok = write_symbol_index_for_binary(&binary, signed_size, &symidx_path).is_ok();
    if !idx_ok || file_source_stamp(src_binary).as_deref() != Some(stamp_before.as_str()) {
        let _ = fs::remove_file(&stamp_path);
        return Ok(false);
    }
    let _ = write_atomic_exec(&stamp_path, format!("{stamp_before}\n").as_bytes(), None);
    Ok(true)
}

// ---------------------------------------------------------------------------
// Relocatable Mach-O x86-64 `.o` Parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum MachOObjRelocTarget {
    Symbol(String),
    LocalRodata { sect_idx: usize, offset: usize },
    LocalConstData { sect_idx: usize, offset: usize },
    LocalText { func_name: String, offset: usize },
    LocalEhFrame { offset: usize },
}

#[derive(Debug, Clone)]
enum MachOObjRelocKind {
    Single {
        r_type: u8,
        r_length: u8,
        r_pcrel: bool,
        target: MachOObjRelocTarget,
        addend: i64,
    },
    /// Paired `X86_64_RELOC_SUBTRACTOR` + `X86_64_RELOC_UNSIGNED` at the same offset:
    /// evaluates `(add_target - sub_target) + addend` (100% PIC, ASLR-safe).
    SubtractorPair {
        r_length: u8,
        add_target: MachOObjRelocTarget,
        sub_target: MachOObjRelocTarget,
        addend: i64,
    },
}

#[derive(Debug, Clone)]
struct MachOObjReloc {
    offset: usize,
    kind: MachOObjRelocKind,
}

#[derive(Debug, Clone)]
struct MachOObjFunc {
    name: String,
    code: Vec<u8>,
    relocs: Vec<MachOObjReloc>,
    uses_local_rodata: bool,
    uses_local_const_data: bool,
}

#[derive(Debug, Clone)]
struct MachOObjRodataSect {
    sect_idx: usize,
    align: usize,
    bytes: Vec<u8>,
    relocs: Vec<MachOObjReloc>,
}

#[derive(Debug, Clone)]
struct MachOObjConstDataSect {
    sect_idx: usize,
    align: usize,
    bytes: Vec<u8>,
    relocs: Vec<MachOObjReloc>,
}

struct MachOObjEhFrame {
    sec_addr: u64,
    parsed: ParsedEhFrame,
    relocs: Vec<MachOObjReloc>,
    /// Text section object address range + sorted function `(start_off, end_off, name)`
    /// for resolving implicit Mach-O PC-relative FDE `pc_begin` offsets.
    text_sec_addr: u64,
    text_func_ranges: Vec<(usize, usize, String)>,
}

struct ParsedMachOX86Object {
    funcs: Vec<MachOObjFunc>,
    rodata_sects: Vec<MachOObjRodataSect>,
    const_data_sects: Vec<MachOObjConstDataSect>,
    eh_frame: Option<MachOObjEhFrame>,
}

fn is_rodata_macho_section(segname: &str, sectname: &str) -> bool {
    segname == "__TEXT"
        && matches!(
            sectname,
            "__const" | "__cstring" | "__literal4" | "__literal8" | "__literal16"
        )
}

fn is_const_data_macho_section(segname: &str, sectname: &str) -> bool {
    (segname == "__DATA" || segname == "__DATA_CONST") && sectname == "__const"
}

fn is_ignorable_macho_section(segname: &str, sectname: &str) -> bool {
    segname == "__DWARF"
        || sectname == "__compact_unwind"
        || sectname == "__llvm_addrsig"
        || sectname == "__cg_profile"
}

#[derive(Clone)]
struct RawObjSect {
    segname: String,
    sectname: String,
    addr: u64,
    size: u64,
    offset: usize,
    align: usize,
    reloff: usize,
    nreloc: usize,
}

#[derive(Clone)]
struct RawObjSym {
    name: String,
    n_type: u8,
    n_sect: u8,
    n_desc: u16,
    n_value: u64,
}

fn trailing_imm_for_signed_reloc(r_type: u8) -> u64 {
    match r_type {
        macho::X86_64_RELOC_SIGNED_1 => 1,
        macho::X86_64_RELOC_SIGNED_2 => 2,
        macho::X86_64_RELOC_SIGNED_4 => 4,
        _ => 0,
    }
}

#[allow(clippy::too_many_arguments)]
fn parse_macho_section_relocs(
    buf: &[u8],
    sect: &RawObjSect,
    sect_bytes: &[u8],
    sections: &[RawObjSect],
    syms: &[RawObjSym],
    text_idx: usize,
    eh_frame_idx: Option<usize>,
    text_func_ranges: &[(usize, usize, String)],
    allow_unsigned_standalone: bool,
) -> Result<Vec<MachOObjReloc>, String> {
    let text_addr = sections[text_idx].addr;
    let resolve_sym_target = |sym_idx: usize| -> Result<MachOObjRelocTarget, String> {
        let sym = syms
            .get(sym_idx)
            .ok_or_else(|| format!("Mach-O reloc symbol index {sym_idx} out of bounds"))?;
        if (sym.n_type & macho::N_TYPE) == macho::N_SECT && sym.n_sect > 0 {
            let sidx = (sym.n_sect - 1) as usize;
            let Some(tsec) = sections.get(sidx) else {
                return Err(format!("symbol section ordinal {} out of bounds", sym.n_sect));
            };
            if is_rodata_macho_section(&tsec.segname, &tsec.sectname) {
                let off = sym
                    .n_value
                    .checked_sub(tsec.addr)
                    .ok_or_else(|| "rodata symbol below section base".to_string())?
                    as usize;
                return Ok(MachOObjRelocTarget::LocalRodata {
                    sect_idx: sidx,
                    offset: off,
                });
            }
            if is_const_data_macho_section(&tsec.segname, &tsec.sectname) {
                let off = sym
                    .n_value
                    .checked_sub(tsec.addr)
                    .ok_or_else(|| "const data symbol below section base".to_string())?
                    as usize;
                return Ok(MachOObjRelocTarget::LocalConstData {
                    sect_idx: sidx,
                    offset: off,
                });
            }
            if Some(sidx) == eh_frame_idx {
                let off = sym
                    .n_value
                    .checked_sub(tsec.addr)
                    .ok_or_else(|| "__eh_frame symbol below section base".to_string())?;
                if off > tsec.size {
                    return Err("__eh_frame symbol offset exceeds section size".into());
                }
                return Ok(MachOObjRelocTarget::LocalEhFrame {
                    offset: off as usize,
                });
            }
            if sidx == text_idx {
                let text_off = sym
                    .n_value
                    .checked_sub(text_addr)
                    .ok_or_else(|| "text symbol below __text base".to_string())?
                    as usize;
                if let Some((f_start, _, f_name)) = text_func_ranges
                    .iter()
                    .find(|&&(s, e, _)| text_off >= s && text_off < e)
                {
                    return Ok(MachOObjRelocTarget::LocalText {
                        func_name: f_name.clone(),
                        offset: text_off - *f_start,
                    });
                }
                return Ok(MachOObjRelocTarget::LocalText {
                    func_name: sym.name.clone(),
                    offset: 0,
                });
            }
        }
        if sym.name.is_empty() {
            return Err("Mach-O relocation references unnamed symbol".into());
        }
        Ok(MachOObjRelocTarget::Symbol(sym.name.clone()))
    };

    let resolve_non_extern_target = |sect_ordinal: usize,
                                     target_obj_addr: u64|
     -> Result<MachOObjRelocTarget, String> {
        if sect_ordinal == 0 || sect_ordinal > sections.len() {
            return Err(format!(
                "non-extern Mach-O reloc section {sect_ordinal} out of bounds"
            ));
        }
        let sidx = sect_ordinal - 1;
        let tsec = &sections[sidx];
        let off = target_obj_addr.checked_sub(tsec.addr).ok_or_else(|| {
            format!(
                "non-extern reloc target {target_obj_addr:#x} below section {},{} addr {:#x}",
                tsec.segname, tsec.sectname, tsec.addr
            )
        })? as usize;
        if is_rodata_macho_section(&tsec.segname, &tsec.sectname) {
            Ok(MachOObjRelocTarget::LocalRodata {
                sect_idx: sidx,
                offset: off,
            })
        } else if is_const_data_macho_section(&tsec.segname, &tsec.sectname) {
            Ok(MachOObjRelocTarget::LocalConstData {
                sect_idx: sidx,
                offset: off,
            })
        } else if Some(sidx) == eh_frame_idx {
            if (off as u64) > tsec.size {
                return Err("non-extern reloc into __eh_frame exceeds section size".into());
            }
            Ok(MachOObjRelocTarget::LocalEhFrame { offset: off })
        } else if sidx == text_idx {
            let Some((f_start, _, f_name)) = text_func_ranges
                .iter()
                .find(|&&(s, e, _)| off >= s && off < e)
            else {
                return Err(format!(
                    "non-extern reloc into __text+{off:#x} does not fall inside any function"
                ));
            };
            Ok(MachOObjRelocTarget::LocalText {
                func_name: f_name.clone(),
                offset: off - *f_start,
            })
        } else {
            Err(format!(
                "unsupported non-extern Mach-O reloc targeting {},{}",
                tsec.segname, tsec.sectname
            ))
        }
    };

    let rel_end = sect
        .reloff
        .checked_add(sect.nreloc.saturating_mul(8))
        .ok_or_else(|| "Mach-O relocation table overflow".to_string())?;
    if rel_end > buf.len() {
        return Err(format!(
            "Mach-O relocation table for {},{} out of bounds",
            sect.segname, sect.sectname
        ));
    }

    let mut out = Vec::with_capacity(sect.nreloc);
    let mut i = 0usize;
    while i < sect.nreloc {
        let roff = sect.reloff + i * 8;
        let r_address = read_le_u32(buf, roff)? as usize;
        let r_info = read_le_u32(buf, roff + 4)?;
        let r_symbolnum = (r_info & 0x00FF_FFFF) as usize;
        let r_pcrel = ((r_info >> 24) & 1) != 0;
        let r_length = ((r_info >> 25) & 3) as u8;
        let r_extern = ((r_info >> 27) & 1) != 0;
        let r_type = ((r_info >> 28) & 0xF) as u8;
        let width = 1usize << r_length;

        if r_address
            .checked_add(width)
            .is_none_or(|end| end > sect_bytes.len())
        {
            return Err(format!(
                "Mach-O relocation at {r_address:#x} (len={width}) out of {},{} bounds ({})",
                sect.segname,
                sect.sectname,
                sect_bytes.len()
            ));
        }

        if r_type == macho::X86_64_RELOC_SUBTRACTOR {
            if !r_extern {
                return Err("non-extern X86_64_RELOC_SUBTRACTOR is unsupported".into());
            }
            if i + 1 >= sect.nreloc {
                return Err("unpaired X86_64_RELOC_SUBTRACTOR at end of relocation table".into());
            }
            let next_off = sect.reloff + (i + 1) * 8;
            let next_addr = read_le_u32(buf, next_off)? as usize;
            let next_info = read_le_u32(buf, next_off + 4)?;
            let next_sym = (next_info & 0x00FF_FFFF) as usize;
            let next_pcrel = ((next_info >> 24) & 1) != 0;
            let next_len = ((next_info >> 25) & 3) as u8;
            let next_extern = ((next_info >> 27) & 1) != 0;
            let next_type = ((next_info >> 28) & 0xF) as u8;
            if next_type != macho::X86_64_RELOC_UNSIGNED
                || next_addr != r_address
                || next_len != r_length
                || next_pcrel
                || !next_extern
            {
                return Err(format!(
                    "X86_64_RELOC_SUBTRACTOR at {r_address:#x} not followed by matching X86_64_RELOC_UNSIGNED"
                ));
            }
            if !matches!(r_length, 2 | 3) {
                return Err(format!(
                    "unsupported X86_64_RELOC_SUBTRACTOR length {r_length}"
                ));
            }
            let sub_target = resolve_sym_target(r_symbolnum)?;
            let add_target = resolve_sym_target(next_sym)?;
            let inline_addend = if r_length == 2 {
                read_le_i32(sect_bytes, r_address)? as i64
            } else {
                read_le_u64(sect_bytes, r_address)? as i64
            };
            out.push(MachOObjReloc {
                offset: r_address,
                kind: MachOObjRelocKind::SubtractorPair {
                    r_length,
                    add_target,
                    sub_target,
                    addend: inline_addend,
                },
            });
            i += 2;
            continue;
        }

        if r_type == macho::X86_64_RELOC_UNSIGNED && !allow_unsigned_standalone {
            return Err(format!(
                "standalone X86_64_RELOC_UNSIGNED at {r_address:#x} in {},{} is unsupported (PIE)",
                sect.segname, sect.sectname
            ));
        }

        let (target, addend) = if r_extern {
            let tgt = resolve_sym_target(r_symbolnum)?;
            let inline_addend = match r_length {
                2 => read_le_i32(sect_bytes, r_address)? as i64,
                3 => read_le_u64(sect_bytes, r_address)? as i64,
                other => {
                    return Err(format!(
                        "unsupported x86-64 Mach-O relocation length {other} (type={r_type})"
                    ));
                }
            };
            (tgt, inline_addend)
        } else {
            let target_obj_addr = if r_pcrel {
                if r_length != 2 {
                    return Err(format!(
                        "unsupported non-extern PC-relative relocation length {r_length}"
                    ));
                }
                let disp = read_le_i32(sect_bytes, r_address)? as i128;
                let trailing = trailing_imm_for_signed_reloc(r_type) as i128;
                let next_pc = (sect.addr as i128) + (r_address as i128) + 4 + trailing;
                u64::try_from(next_pc + disp).map_err(|_| {
                    format!("non-extern PC-relative reloc at {r_address:#x} underflows address")
                })?
            } else {
                match r_length {
                    3 => read_le_u64(sect_bytes, r_address)?,
                    2 => read_le_u32(sect_bytes, r_address)? as u64,
                    other => {
                        return Err(format!(
                            "unsupported non-extern absolute relocation length {other}"
                        ));
                    }
                }
            };
            (resolve_non_extern_target(r_symbolnum, target_obj_addr)?, 0)
        };

        out.push(MachOObjReloc {
            offset: r_address,
            kind: MachOObjRelocKind::Single {
                r_type,
                r_length,
                r_pcrel,
                target,
                addend,
            },
        });
        i += 1;
    }

    Ok(out)
}

fn parse_macho_x86_64_object(buf: &[u8]) -> Result<ParsedMachOX86Object, String> {
    if buf.len() < 32 {
        return Err("Mach-O object file too small".into());
    }
    if read_le_u32(buf, 0)? != macho::MH_MAGIC_64 {
        return Err("object file is not 64-bit Mach-O".into());
    }
    if read_le_u32(buf, 4)? != macho::CPU_TYPE_X86_64 {
        return Err("object file is not x86-64 Mach-O".into());
    }
    if read_le_u32(buf, 12)? != macho::MH_OBJECT {
        return Err("input is not a relocatable Mach-O object".into());
    }
    let ncmds = read_le_u32(buf, 16)?;
    let sizeofcmds = read_le_u32(buf, 20)? as usize;
    if 32usize
        .checked_add(sizeofcmds)
        .is_none_or(|end| end > buf.len())
    {
        return Err("Mach-O object load commands exceed file size".into());
    }

    let mut sections: Vec<RawObjSect> = Vec::new();
    let mut symoff = 0usize;
    let mut nsyms = 0usize;
    let mut stroff = 0usize;
    let mut strsize = 0usize;

    let mut pos = 32usize;
    for _ in 0..ncmds {
        if pos + 8 > 32 + sizeofcmds {
            return Err("truncated Mach-O object load command".into());
        }
        let cmd = read_le_u32(buf, pos)?;
        let cmdsize = read_le_u32(buf, pos + 4)? as usize;
        if cmdsize < 8 || pos + cmdsize > 32 + sizeofcmds {
            return Err("invalid Mach-O object load command size".into());
        }
        match cmd {
            macho::LC_SEGMENT_64 => {
                if cmdsize < 72 {
                    return Err("truncated LC_SEGMENT_64 in Mach-O object".into());
                }
                let nsects = read_le_u32(buf, pos + 64)?;
                let mut spos = pos + 72;
                for _ in 0..nsects {
                    if spos + 80 > pos + cmdsize {
                        return Err("truncated section_64 in Mach-O object".into());
                    }
                    let sectname = cstr_from_fixed(&buf[spos..spos + 16]).to_string();
                    let segname = cstr_from_fixed(&buf[spos + 16..spos + 32]).to_string();
                    let addr = read_le_u64(buf, spos + 32)?;
                    let size = read_le_u64(buf, spos + 40)?;
                    let offset = read_le_u32(buf, spos + 48)? as usize;
                    let align_pow = read_le_u32(buf, spos + 52)?;
                    if align_pow > 12 {
                        return Err(format!(
                            "unsupported section alignment 2^{align_pow} in {segname},{sectname}"
                        ));
                    }
                    let reloff = read_le_u32(buf, spos + 56)? as usize;
                    let nreloc = read_le_u32(buf, spos + 60)? as usize;
                    sections.push(RawObjSect {
                        segname,
                        sectname,
                        addr,
                        size,
                        offset,
                        align: 1usize << align_pow,
                        reloff,
                        nreloc,
                    });
                    spos += 80;
                }
            }
            macho::LC_SYMTAB if cmdsize >= 24 => {
                symoff = read_le_u32(buf, pos + 8)? as usize;
                nsyms = read_le_u32(buf, pos + 12)? as usize;
                stroff = read_le_u32(buf, pos + 16)? as usize;
                strsize = read_le_u32(buf, pos + 20)? as usize;
            }
            _ => {}
        }
        pos += cmdsize;
    }

    if symoff.saturating_add(nsyms.saturating_mul(16)) > buf.len()
        || stroff.saturating_add(strsize) > buf.len()
    {
        return Err("Mach-O object LC_SYMTAB out of bounds".into());
    }

    let mut syms = Vec::with_capacity(nsyms);
    for i in 0..nsyms {
        let off = symoff + i * 16;
        let n_strx = read_le_u32(buf, off)? as usize;
        let n_type = buf[off + 4];
        let n_sect = buf[off + 5];
        let n_desc = u16::from_le_bytes(buf[off + 6..off + 8].try_into().unwrap());
        let n_value = read_le_u64(buf, off + 8)?;
        let name = if n_strx < strsize {
            cstr_at(buf, stroff + n_strx).to_string()
        } else {
            String::new()
        };
        syms.push(RawObjSym {
            name,
            n_type,
            n_sect,
            n_desc,
            n_value,
        });
    }

    let mut text_sect_idx: Option<usize> = None;
    let mut rodata_indices: Vec<usize> = Vec::new();
    let mut const_data_indices: Vec<usize> = Vec::new();
    let mut eh_frame_idx: Option<usize> = None;

    for (idx, s) in sections.iter().enumerate() {
        if s.segname == "__TEXT" && s.sectname == "__text" {
            text_sect_idx = Some(idx);
        } else if s.segname == "__TEXT" && s.sectname == "__eh_frame" {
            if s.size > 0 {
                if eh_frame_idx.is_some() {
                    return Err("delta Mach-O object defines multiple __eh_frame sections".into());
                }
                eh_frame_idx = Some(idx);
            }
        } else if is_rodata_macho_section(&s.segname, &s.sectname) {
            if s.size > 0 {
                rodata_indices.push(idx);
            }
        } else if is_const_data_macho_section(&s.segname, &s.sectname) {
            if s.size > 0 {
                const_data_indices.push(idx);
            }
        } else if is_ignorable_macho_section(&s.segname, &s.sectname) {
            // Ignorable debug / compact unwind metadata.
        } else if s.size > 0 {
            return Err(format!(
                "delta Mach-O object defines unsupported non-empty section {},{} ({} bytes)",
                s.segname, s.sectname, s.size
            ));
        }
    }

    let Some(text_idx) = text_sect_idx else {
        return Ok(ParsedMachOX86Object {
            funcs: Vec::new(),
            rodata_sects: Vec::new(),
            const_data_sects: Vec::new(),
            eh_frame: None,
        });
    };

    let text_sec = &sections[text_idx];
    let text_bytes = buf
        .get(text_sec.offset..text_sec.offset.saturating_add(text_sec.size as usize))
        .ok_or_else(|| "__TEXT,__text out of bounds".to_string())?;
    let text_sect_num = (text_idx + 1) as u8;

    let mut text_defs: Vec<(usize, String)> = Vec::new();
    for s in &syms {
        if (s.n_type & macho::N_STAB) == 0
            && (s.n_type & macho::N_TYPE) == macho::N_SECT
            && s.n_sect == text_sect_num
            && s.n_value >= text_sec.addr
            && s.n_value < text_sec.addr + text_sec.size
            && !s.name.is_empty()
            && !s.name.starts_with("ltmp")
            && !s.name.starts_with('L')
        {
            if (s.n_desc & macho::N_WEAK_DEF) != 0 {
                return Err(format!(
                    "unsupported weak function `{}` in Mach-O delta object",
                    s.name
                ));
            }
            text_defs.push(((s.n_value - text_sec.addr) as usize, s.name.clone()));
        }
    }
    text_defs.sort_by_key(|(off, _)| *off);

    let mut text_func_ranges: Vec<(usize, usize, String)> = Vec::with_capacity(text_defs.len());
    for i in 0..text_defs.len() {
        let (start, ref name) = text_defs[i];
        let end = text_defs[i + 1..]
            .iter()
            .find(|(o, _)| *o > start)
            .map_or(text_bytes.len(), |(o, _)| *o);
        if end <= start || end > text_bytes.len() {
            return Err(format!("invalid code range for `{name}`"));
        }
        text_func_ranges.push((start, end, name.clone()));
    }

    // Parse rodata sections (allowing PIC SUBTRACTOR+UNSIGNED relocations, e.g., jump tables).
    let mut rodata_sects = Vec::with_capacity(rodata_indices.len());
    for ridx in rodata_indices {
        let rsec = &sections[ridx];
        let rbytes = buf
            .get(rsec.offset..rsec.offset.saturating_add(rsec.size as usize))
            .ok_or_else(|| format!("rodata {},{} out of bounds", rsec.segname, rsec.sectname))?
            .to_vec();
        let relocs = parse_macho_section_relocs(
            buf,
            rsec,
            &rbytes,
            &sections,
            &syms,
            text_idx,
            eh_frame_idx,
            &text_func_ranges,
            false,
        )?;
        rodata_sects.push(MachOObjRodataSect {
            sect_idx: ridx,
            align: rsec.align.max(8),
            bytes: rbytes,
            relocs,
        });
    }

    // Parse relocatable const data sections (`__DATA,__const` / `__DATA_CONST,__const`).
    let mut const_data_sects = Vec::with_capacity(const_data_indices.len());
    for cidx in const_data_indices {
        let csec = &sections[cidx];
        let cbytes = buf
            .get(csec.offset..csec.offset.saturating_add(csec.size as usize))
            .ok_or_else(|| {
                format!("const data {},{} out of bounds", csec.segname, csec.sectname)
            })?
            .to_vec();
        let relocs = parse_macho_section_relocs(
            buf,
            csec,
            &cbytes,
            &sections,
            &syms,
            text_idx,
            eh_frame_idx,
            &text_func_ranges,
            true,
        )?;
        const_data_sects.push(MachOObjConstDataSect {
            sect_idx: cidx,
            align: csec.align.max(8),
            bytes: cbytes,
            relocs,
        });
    }

    // Parse `__TEXT,__text` relocations and split per function.
    let raw_text_relocs = parse_macho_section_relocs(
        buf,
        text_sec,
        text_bytes,
        &sections,
        &syms,
        text_idx,
        eh_frame_idx,
        &text_func_ranges,
        false,
    )?;

    let target_uses_rodata = |t: &MachOObjRelocTarget| matches!(t, MachOObjRelocTarget::LocalRodata { .. });
    let target_uses_const = |t: &MachOObjRelocTarget| matches!(t, MachOObjRelocTarget::LocalConstData { .. });

    let mut funcs = Vec::with_capacity(text_func_ranges.len());
    for &(start, end, ref name) in &text_func_ranges {
        let code = text_bytes[start..end].to_vec();
        let mut relocs = Vec::new();
        let mut uses_local_rodata = false;
        let mut uses_local_const_data = false;
        for r in &raw_text_relocs {
            if r.offset >= start && r.offset < end {
                match &r.kind {
                    MachOObjRelocKind::Single { target, .. } => {
                        uses_local_rodata |= target_uses_rodata(target);
                        uses_local_const_data |= target_uses_const(target);
                    }
                    MachOObjRelocKind::SubtractorPair {
                        add_target,
                        sub_target,
                        ..
                    } => {
                        uses_local_rodata |=
                            target_uses_rodata(add_target) || target_uses_rodata(sub_target);
                        uses_local_const_data |=
                            target_uses_const(add_target) || target_uses_const(sub_target);
                    }
                }
                relocs.push(MachOObjReloc {
                    offset: r.offset - start,
                    kind: r.kind.clone(),
                });
            }
        }
        funcs.push(MachOObjFunc {
            name: name.clone(),
            code,
            relocs,
            uses_local_rodata,
            uses_local_const_data,
        });
    }

    // Parse `__TEXT,__eh_frame` (bounded, checked).
    let eh_frame = if let Some(eidx) = eh_frame_idx {
        let esec = &sections[eidx];
        let ebytes = buf
            .get(esec.offset..esec.offset.saturating_add(esec.size as usize))
            .ok_or_else(|| "__TEXT,__eh_frame out of bounds".to_string())?;
        let parsed = parse_eh_frame(ebytes)?;
        let relocs = parse_macho_section_relocs(
            buf,
            esec,
            ebytes,
            &sections,
            &syms,
            text_idx,
            eh_frame_idx,
            &text_func_ranges,
            false,
        )?;
        validate_macho_eh_frame_relocs(&parsed, &relocs)?;
        Some(MachOObjEhFrame {
            sec_addr: esec.addr,
            parsed,
            relocs,
            text_sec_addr: text_sec.addr,
            text_func_ranges,
        })
    } else {
        None
    };

    Ok(ParsedMachOX86Object {
        funcs,
        rodata_sects,
        const_data_sects,
        eh_frame,
    })
}

// ---------------------------------------------------------------------------
// x86-64 Mach-O Relocation Resolution & Application
// ---------------------------------------------------------------------------

fn resolve_macho_target(
    target: &MachOObjRelocTarget,
    r_type: Option<u8>,
    exe: &MachOX86ExeInfo,
    rodata_addrs: &FxHashMap<usize, u64>,
    const_data_addrs: &FxHashMap<usize, u64>,
    placed_func_addrs: &FxHashMap<String, u64>,
    all_patched_func_vaddrs: &FxHashMap<String, u64>,
) -> Result<(u64, bool), String> {
    match target {
        MachOObjRelocTarget::LocalRodata { sect_idx, offset } => {
            let base = rodata_addrs
                .get(sect_idx)
                .ok_or_else(|| format!("missing placed rodata section {sect_idx}"))?;
            let addr = base
                .checked_add(*offset as u64)
                .ok_or_else(|| "local rodata address overflow".to_string())?;
            let relax = matches!(r_type, Some(macho::X86_64_RELOC_GOT_LOAD));
            Ok((addr, relax))
        }
        MachOObjRelocTarget::LocalConstData { sect_idx, offset } => {
            let base = const_data_addrs
                .get(sect_idx)
                .ok_or_else(|| format!("missing placed const data section {sect_idx}"))?;
            let addr = base
                .checked_add(*offset as u64)
                .ok_or_else(|| "local const data address overflow".to_string())?;
            let relax = matches!(r_type, Some(macho::X86_64_RELOC_GOT_LOAD));
            Ok((addr, relax))
        }
        MachOObjRelocTarget::LocalText { func_name, offset } => {
            // Interior labels (`offset > 0`, e.g., jump-table targets or intra-function labels)
            // MUST resolve inside the relocated function body (`all_patched_func_vaddrs`), whereas
            // function-entry references (`offset == 0`) keep canonical trampoline semantics.
            let base = if *offset > 0 {
                all_patched_func_vaddrs
                    .get(func_name)
                    .or_else(|| placed_func_addrs.get(func_name))
                    .or_else(|| exe.sym_addrs.get(func_name))
            } else {
                placed_func_addrs
                    .get(func_name)
                    .or_else(|| exe.sym_addrs.get(func_name))
            }
            .copied()
            .ok_or_else(|| format!("unresolved local text symbol `{func_name}`"))?;
            let addr = base
                .checked_add(*offset as u64)
                .ok_or_else(|| "local text relocation address overflow".to_string())?;
            let relax = matches!(r_type, Some(macho::X86_64_RELOC_GOT_LOAD));
            Ok((addr, relax))
        }
        MachOObjRelocTarget::LocalEhFrame { .. } => {
            Err("unsupported relocation targeting __TEXT,__eh_frame".into())
        }
        MachOObjRelocTarget::Symbol(name) => match r_type {
            Some(macho::X86_64_RELOC_GOT_LOAD) => {
                if let Some(&got) = exe.got_addrs.get(name) {
                    Ok((got, false))
                } else if let Some(&direct) =
                    placed_func_addrs.get(name).or_else(|| exe.sym_addrs.get(name))
                {
                    // Safe MOV -> LEA relaxation for locally defined symbol.
                    Ok((direct, true))
                } else {
                    Err(format!("unresolved GOT_LOAD symbol `{name}`"))
                }
            }
            Some(macho::X86_64_RELOC_GOT) => exe
                .got_addrs
                .get(name)
                .copied()
                .map(|a| (a, false))
                .ok_or_else(|| format!("unresolved GOT symbol `{name}`")),
            Some(macho::X86_64_RELOC_TLV) => {
                if let Some(&tlv_ptr) = exe.tlv_ptr_addrs.get(name) {
                    Ok((tlv_ptr, false))
                } else if let Some(&tlv_var) = exe.tlv_var_addrs.get(name) {
                    // Local image TLV descriptor: relax `mov rdi, [rip+sym@TLVP]` -> `lea rdi, [rip+sym]`.
                    Ok((tlv_var, true))
                } else {
                    Err(format!("unresolved TLV symbol `{name}`"))
                }
            }
            Some(macho::X86_64_RELOC_BRANCH) => placed_func_addrs
                .get(name)
                .or_else(|| exe.sym_addrs.get(name))
                .or_else(|| exe.stub_addrs.get(name))
                .copied()
                .map(|a| (a, false))
                .ok_or_else(|| format!("unresolved branch/call symbol `{name}`")),
            _ => placed_func_addrs
                .get(name)
                .or_else(|| exe.sym_addrs.get(name))
                .or_else(|| exe.stub_addrs.get(name))
                .copied()
                .map(|a| (a, false))
                .ok_or_else(|| format!("unresolved symbol `{name}`")),
        },
    }
}

fn relax_mov_to_lea_at(bytes: &mut [u8], disp_off: usize, reloc_label: &str) -> Result<(), String> {
    if disp_off < 2 || bytes[disp_off - 2] != 0x8B || (bytes[disp_off - 1] & 0xC7) != 0x05 {
        return Err(format!(
            "cannot relax {reloc_label} instruction at {disp_off:#x} that is not MOV reg, [rip+disp32]"
        ));
    }
    bytes[disp_off - 2] = 0x8D;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_x86_64_macho_relocs(
    bytes: &mut [u8],
    base_vmaddr: u64,
    relocs: &[MachOObjReloc],
    exe: &MachOX86ExeInfo,
    rodata_addrs: &FxHashMap<usize, u64>,
    const_data_addrs: &FxHashMap<usize, u64>,
    placed_func_addrs: &FxHashMap<String, u64>,
    all_patched_func_vaddrs: &FxHashMap<String, u64>,
    mut out_rebases: Option<&mut Vec<(usize, u64)>>,
    rebase_base_off: usize,
) -> Result<(), String> {
    for r in relocs {
        match &r.kind {
            MachOObjRelocKind::SubtractorPair {
                r_length,
                add_target,
                sub_target,
                addend,
            } => {
                let (add_addr, _) = resolve_macho_target(
                    add_target,
                    None,
                    exe,
                    rodata_addrs,
                    const_data_addrs,
                    placed_func_addrs,
                    all_patched_func_vaddrs,
                )?;
                let (sub_addr, _) = resolve_macho_target(
                    sub_target,
                    None,
                    exe,
                    rodata_addrs,
                    const_data_addrs,
                    placed_func_addrs,
                    all_patched_func_vaddrs,
                )?;
                let diff = (add_addr as i128) - (sub_addr as i128) + (*addend as i128);
                match *r_length {
                    2 => {
                        if r.offset.checked_add(4).is_none_or(|e| e > bytes.len()) {
                            return Err("SUBTRACTOR 32-bit relocation out of bounds".into());
                        }
                        let v = i32::try_from(diff)
                            .map_err(|_| format!("SUBTRACTOR 32-bit overflow: {diff}"))?;
                        bytes[r.offset..r.offset + 4].copy_from_slice(&v.to_le_bytes());
                    }
                    3 => {
                        if r.offset.checked_add(8).is_none_or(|e| e > bytes.len()) {
                            return Err("SUBTRACTOR 64-bit relocation out of bounds".into());
                        }
                        let v = i64::try_from(diff)
                            .map_err(|_| format!("SUBTRACTOR 64-bit overflow: {diff}"))?;
                        bytes[r.offset..r.offset + 8].copy_from_slice(&v.to_le_bytes());
                    }
                    other => {
                        return Err(format!("unsupported SUBTRACTOR length {other}"));
                    }
                }
            }
            MachOObjRelocKind::Single {
                r_type,
                r_length,
                r_pcrel,
                target,
                addend,
            } => {
                let (target_addr, relax_to_lea) = resolve_macho_target(
                    target,
                    Some(*r_type),
                    exe,
                    rodata_addrs,
                    const_data_addrs,
                    placed_func_addrs,
                    all_patched_func_vaddrs,
                )?;
                let p = base_vmaddr
                    .checked_add(r.offset as u64)
                    .ok_or_else(|| "Mach-O relocation vmaddr overflow".to_string())?;

                match *r_type {
                    macho::X86_64_RELOC_BRANCH
                    | macho::X86_64_RELOC_SIGNED
                    | macho::X86_64_RELOC_SIGNED_1
                    | macho::X86_64_RELOC_SIGNED_2
                    | macho::X86_64_RELOC_SIGNED_4 => {
                        if !*r_pcrel || *r_length != 2 {
                            return Err(format!(
                                "invalid Mach-O pcrel relocation flags (type={r_type}, len={r_length}, pcrel={r_pcrel})"
                            ));
                        }
                        if r.offset.checked_add(4).is_none_or(|e| e > bytes.len()) {
                            return Err("Mach-O SIGNED/BRANCH relocation out of bounds".into());
                        }
                        let trailing = trailing_imm_for_signed_reloc(*r_type) as i128;
                        let disp = (target_addr as i128) + (*addend as i128)
                            - ((p as i128) + 4 + trailing);
                        let disp32 = i32::try_from(disp).map_err(|_| {
                            format!("Mach-O SIGNED/BRANCH displacement overflow: {disp}")
                        })?;
                        bytes[r.offset..r.offset + 4].copy_from_slice(&disp32.to_le_bytes());
                    }
                    macho::X86_64_RELOC_GOT_LOAD | macho::X86_64_RELOC_GOT => {
                        if !*r_pcrel || *r_length != 2 {
                            return Err(format!(
                                "invalid Mach-O GOT relocation flags (type={r_type}, len={r_length}, pcrel={r_pcrel})"
                            ));
                        }
                        if r.offset.checked_add(4).is_none_or(|e| e > bytes.len()) {
                            return Err("Mach-O GOT relocation out of bounds".into());
                        }
                        if relax_to_lea {
                            relax_mov_to_lea_at(bytes, r.offset, "X86_64_RELOC_GOT_LOAD")?;
                        }
                        let disp = (target_addr as i128) + (*addend as i128) - ((p as i128) + 4);
                        let disp32 = i32::try_from(disp)
                            .map_err(|_| format!("Mach-O GOT displacement overflow: {disp}"))?;
                        bytes[r.offset..r.offset + 4].copy_from_slice(&disp32.to_le_bytes());
                    }
                    macho::X86_64_RELOC_TLV => {
                        if !*r_pcrel || *r_length != 2 {
                            return Err(format!(
                                "invalid Mach-O TLV relocation flags (len={r_length}, pcrel={r_pcrel})"
                            ));
                        }
                        if r.offset.checked_add(4).is_none_or(|e| e > bytes.len()) {
                            return Err("Mach-O TLV relocation out of bounds".into());
                        }
                        if relax_to_lea {
                            relax_mov_to_lea_at(bytes, r.offset, "X86_64_RELOC_TLV")?;
                        }
                        let disp = (target_addr as i128) + (*addend as i128) - ((p as i128) + 4);
                        let disp32 = i32::try_from(disp)
                            .map_err(|_| format!("Mach-O TLV displacement overflow: {disp}"))?;
                        bytes[r.offset..r.offset + 4].copy_from_slice(&disp32.to_le_bytes());
                    }
                    macho::X86_64_RELOC_UNSIGNED => {
                        let Some(rebases) = out_rebases.as_deref_mut() else {
                            return Err("X86_64_RELOC_UNSIGNED requires a dyld-rebased data segment".into());
                        };
                        if *r_pcrel || *r_length != 3 || (r.offset & 7) != 0 {
                            return Err(format!(
                                "unsupported X86_64_RELOC_UNSIGNED (len={r_length}, pcrel={r_pcrel}, off={:#x})",
                                r.offset
                            ));
                        }
                        if r.offset.checked_add(8).is_none_or(|e| e > bytes.len()) {
                            return Err("X86_64_RELOC_UNSIGNED out of bounds".into());
                        }
                        let val_signed = (target_addr as i128) + (*addend as i128);
                        let val64 = u64::try_from(val_signed).map_err(|_| {
                            format!("X86_64_RELOC_UNSIGNED address overflow: {val_signed}")
                        })?;
                        bytes[r.offset..r.offset + 8].copy_from_slice(&val64.to_le_bytes());
                        rebases.push((rebase_base_off + r.offset, val64));
                    }
                    other => {
                        return Err(format!("unsupported x86-64 Mach-O relocation type {other}"));
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Dyld Rebase Registration for `__WHIZZLER_D` (`LC_DYLD_INFO(_ONLY)`)
// ---------------------------------------------------------------------------

fn insert_linkedit_blob_x86(buf: &mut Vec<u8>, blob: &[u8]) -> Result<u32, String> {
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

    let padded_len = align_up_u64(blob.len() as u64, 16) as usize;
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
    write_le_u64(buf, le_pos + 32, align_up_u64(new_fsize, X86_64_PAGE_SIZE));
    Ok(insert_off as u32)
}

fn skip_dyld_uleb128(slice: &[u8], cur: &mut usize) -> Result<(), String> {
    let mut shift = 0u32;
    for _ in 0..10 {
        let Some(&b) = slice.get(*cur) else {
            return Err("truncated ULEB128 in LC_DYLD_INFO rebase stream".into());
        };
        *cur += 1;
        if shift == 63 && (b & 0x7F) > 1 {
            return Err("ULEB128 overflow in LC_DYLD_INFO rebase stream".into());
        }
        if (b & 0x80) == 0 {
            return Ok(());
        }
        shift += 7;
    }
    Err("ULEB128 exceeds 10 bytes in LC_DYLD_INFO rebase stream".into())
}

/// Decode a Mach-O `LC_DYLD_INFO(_ONLY)` rebase bytecode stream and return the
/// exact byte offset of `REBASE_OPCODE_DONE (0x00)` (or `slice.len()` if the
/// stream ends cleanly on an opcode boundary without a trailing `DONE`),
/// failing closed on any unknown opcode or malformed/truncated ULEB128 operand.
fn find_dyld_rebase_done_offset(slice: &[u8]) -> Result<usize, String> {
    let mut cur = 0usize;
    while cur < slice.len() {
        let op_off = cur;
        let byte = slice[cur];
        cur += 1;
        let opcode = byte & macho::REBASE_OPCODE_MASK;
        let imm = byte & macho::REBASE_IMMEDIATE_MASK;
        match opcode {
            macho::REBASE_OPCODE_DONE => {
                if imm != 0 {
                    return Err(format!(
                        "malformed REBASE_OPCODE_DONE byte {byte:#x} at {op_off:#x}"
                    ));
                }
                return Ok(op_off);
            }
            macho::REBASE_OPCODE_SET_TYPE_IMM
            | macho::REBASE_OPCODE_ADD_ADDR_IMM_SCALED
            | macho::REBASE_OPCODE_DO_REBASE_IMM_TIMES => {}
            macho::REBASE_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB
            | macho::REBASE_OPCODE_ADD_ADDR_ULEB
            | macho::REBASE_OPCODE_DO_REBASE_ULEB_TIMES
            | macho::REBASE_OPCODE_DO_REBASE_ADD_ADDR_ULEB => {
                skip_dyld_uleb128(slice, &mut cur)?;
            }
            macho::REBASE_OPCODE_DO_REBASE_ULEB_TIMES_SKIPPING_ULEB => {
                skip_dyld_uleb128(slice, &mut cur)?;
                skip_dyld_uleb128(slice, &mut cur)?;
            }
            _ => {
                return Err(format!(
                    "unknown LC_DYLD_INFO rebase opcode {byte:#x} at {op_off:#x}"
                ));
            }
        }
    }
    Ok(slice.len())
}

fn append_dyld_info_rebases(
    buf: &mut Vec<u8>,
    d_seg_idx: usize,
    rebases: &[(usize, u64)],
) -> Result<(), String> {
    if rebases.is_empty() {
        return Ok(());
    }
    let ncmds = read_le_u32(buf, 16)?;
    let mut dyld_info_pos: Option<usize> = None;
    let mut pos = 32usize;
    for _ in 0..ncmds {
        let cmd = read_le_u32(buf, pos)?;
        let cmdsize = read_le_u32(buf, pos + 4)? as usize;
        if cmd == macho::LC_DYLD_INFO || cmd == macho::LC_DYLD_INFO_ONLY {
            dyld_info_pos = Some(pos);
            break;
        }
        pos += cmdsize;
    }
    let Some(di_pos) = dyld_info_pos else {
        return Err(
            "Mach-O binary has no LC_DYLD_INFO(_ONLY) for __WHIZZLER_D pointer rebases".into(),
        );
    };
    if d_seg_idx >= 16 {
        return Err(format!(
            "__WHIZZLER_D segment index {d_seg_idx} exceeds LC_DYLD_INFO limit (15)"
        ));
    }

    let mut sorted = rebases.to_vec();
    sorted.sort_unstable_by_key(|&(off, _)| off);

    let old_off = read_le_u32(buf, di_pos + 8)? as usize;
    let old_size = read_le_u32(buf, di_pos + 12)? as usize;
    let mut stream = if old_off != 0 && old_size != 0 {
        let old_slice = old_off
            .checked_add(old_size)
            .and_then(|end| buf.get(old_off..end))
            .ok_or_else(|| "LC_DYLD_INFO rebase stream out of bounds".to_string())?;
        let done_off = find_dyld_rebase_done_offset(old_slice)?;
        old_slice[..done_off].to_vec()
    } else {
        Vec::new()
    };

    stream.push(0x11); // REBASE_OPCODE_SET_TYPE_IMM | REBASE_TYPE_POINTER
    stream.push(0x20 | (d_seg_idx as u8)); // REBASE_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB
    push_uleb128(&mut stream, sorted[0].0 as u64);
    let mut prev_end = sorted[0].0;
    let mut i = 0usize;
    while i < sorted.len() {
        let off = sorted[i].0;
        if i > 0 {
            if off < prev_end {
                return Err("overlapping __WHIZZLER_D rebase offsets".into());
            }
            let gap = off - prev_end;
            if gap > 0 {
                stream.push(0x30); // REBASE_OPCODE_ADD_ADDR_ULEB
                push_uleb128(&mut stream, gap as u64);
            }
        }
        let mut run = 1usize;
        while i + run < sorted.len() && sorted[i + run].0 == off + run * 8 {
            run += 1;
        }
        if run <= 15 {
            stream.push(0x50 | (run as u8)); // REBASE_OPCODE_DO_REBASE_IMM_TIMES
        } else {
            stream.push(0x60); // REBASE_OPCODE_DO_REBASE_ULEB_TIMES
            push_uleb128(&mut stream, run as u64);
        }
        prev_end = off + run * 8;
        i += run;
    }
    stream.push(0x00); // REBASE_OPCODE_DONE

    let new_size = stream.len() as u32;
    let new_off = insert_linkedit_blob_x86(buf, &stream)?;
    write_le_u32(buf, di_pos + 8, new_off);
    write_le_u32(buf, di_pos + 12, new_size);
    Ok(())
}

// ---------------------------------------------------------------------------
// `__TEXT,__eh_frame` Relocation & Metadata Inspection
// ---------------------------------------------------------------------------

/// Read the relocated `__eh_frame` delta descriptor stored at the tail of
/// `__WHIZZLER_P` in a patched Mach-O x86-64 binary, if present.
pub fn read_macho_eh_frame_delta(binary: &[u8]) -> Result<Option<EhFrameDeltaInfo>, String> {
    let exe = parse_macho_x86_64_exe(binary)?;
    let Some(pidx) = exe.patch_seg_idx else {
        return Ok(None);
    };
    let pseg = &exe.segments[pidx];
    EhFrameDeltaInfo::decode_trailer(binary, pseg.vmaddr, pseg.fileoff, pseg.filesize)
}

fn validate_macho_eh_frame_relocs(
    parsed: &ParsedEhFrame,
    relocs: &[MachOObjReloc],
) -> Result<(), String> {
    for cie in &parsed.cies {
        if let Some(rel) = relocs
            .iter()
            .find(|r| r.offset >= cie.start && r.offset < cie.end)
        {
            return Err(format!(
                "__eh_frame CIE at {:#x} contains unsupported relocation at {:#x}",
                cie.start, rel.offset
            ));
        }
    }
    for fde in &parsed.fdes {
        let mut pc_begin_relocs = 0usize;
        for rel in relocs {
            if rel.offset >= fde.start && rel.offset < fde.end {
                if rel.offset != fde.pc_begin_off {
                    return Err(format!(
                        "__eh_frame FDE at {:#x} contains unsupported non-pc_begin relocation at {:#x}",
                        fde.start, rel.offset
                    ));
                }
                pc_begin_relocs += 1;
                if pc_begin_relocs > 1 {
                    return Err(format!(
                        "__eh_frame FDE at {:#x} has multiple relocations at pc_begin {:#x}",
                        fde.start, fde.pc_begin_off
                    ));
                }
            }
        }
    }
    Ok(())
}

fn build_relocated_macho_eh_frame(
    parsed_objs: &[ParsedMachOX86Object],
    eh_base_vmaddr: u64,
    patched_func_vaddrs: &FxHashMap<String, u64>,
) -> Result<Option<(Vec<u8>, u32, u32)>, String> {
    let mut eh_out = Vec::new();
    let mut cie_count = 0u32;
    let mut fde_count = 0u32;

    for pobj in parsed_objs {
        let Some(ref eh) = pobj.eh_frame else {
            continue;
        };
        validate_macho_eh_frame_relocs(&eh.parsed, &eh.relocs)?;
        let mut emitted_cie_off: FxHashMap<usize, usize> = FxHashMap::default();
        for fde in &eh.parsed.fdes {
            // Identify target function either via explicit Mach-O relocation at `fde.pc_begin_off`
            // OR via implicit Mach-O PC-relative section-to-section delta (`eh_sec_addr + off + raw`).
            let (func_name, intra_off): (String, i64) =
                if let Some(rel) = eh.relocs.iter().find(|r| r.offset == fde.pc_begin_off) {
                    match &rel.kind {
                        MachOObjRelocKind::Single {
                            target: MachOObjRelocTarget::LocalText { func_name, offset },
                            addend,
                            ..
                        } => {
                            let intra = i64::try_from(*offset)
                                .ok()
                                .and_then(|o| o.checked_add(*addend))
                                .ok_or_else(|| {
                                    format!(
                                        "__eh_frame FDE at {:#x} pc_begin offset overflow",
                                        fde.start
                                    )
                                })?;
                            (func_name.clone(), intra)
                        }
                        MachOObjRelocKind::Single {
                            target: MachOObjRelocTarget::Symbol(name),
                            addend,
                            ..
                        } => (name.clone(), *addend),
                        MachOObjRelocKind::SubtractorPair {
                            add_target,
                            sub_target,
                            addend,
                            ..
                        } => {
                            let (func_name, add_off) = match add_target {
                                MachOObjRelocTarget::LocalText { func_name, offset } => {
                                    (func_name.clone(), *offset)
                                }
                                MachOObjRelocTarget::Symbol(name) => (name.clone(), 0usize),
                                _ => {
                                    return Err(format!(
                                        "__eh_frame FDE at {:#x} targets unsupported non-function symbol",
                                        fde.start
                                    ));
                                }
                            };
                            let sub_off = match sub_target {
                                MachOObjRelocTarget::LocalEhFrame { offset } => *offset,
                                _ => {
                                    return Err(format!(
                                        "__eh_frame FDE at {:#x} SUBTRACTOR target is not in __eh_frame",
                                        fde.start
                                    ));
                                }
                            };
                            // `SUBTRACTOR(sub_target) + UNSIGNED(add_target) + addend` produces
                            // `addr(add_target) - (eh_vaddr + sub_off) + addend`; interpreted as a
                            // PC-relative `pc_begin` at `eh_vaddr + pc_begin_off`, the target is
                            // `addr(func) + add_off + addend + (pc_begin_off - sub_off)`.
                            let pc_minus_sub = (fde.pc_begin_off as i128) - (sub_off as i128);
                            let intra_i128 = (add_off as i128)
                                .checked_add(*addend as i128)
                                .and_then(|v| v.checked_add(pc_minus_sub))
                                .ok_or_else(|| {
                                    format!(
                                        "__eh_frame FDE at {:#x} pc_begin offset overflow",
                                        fde.start
                                    )
                                })?;
                            let intra = i64::try_from(intra_i128).map_err(|_| {
                                format!(
                                    "__eh_frame FDE at {:#x} pc_begin offset overflows i64: {intra_i128}",
                                    fde.start
                                )
                            })?;
                            (func_name, intra)
                        }
                        _ => {
                            return Err(format!(
                                "__eh_frame FDE at {:#x} targets unsupported non-function symbol",
                                fde.start
                            ));
                        }
                    }
                } else {
                    if (fde.fde_encoding & 0x70) != DW_EH_PE_PCREL {
                        return Err(format!(
                            "__eh_frame FDE at {:#x} has non-pcrel encoding without relocation",
                            fde.start
                        ));
                    }
                    let orig_target = decode_fde_pc_begin_vaddr(fde, eh.sec_addr)?;
                    let Some(text_rel) = orig_target.checked_sub(eh.text_sec_addr) else {
                        return Err(format!(
                            "__eh_frame FDE at {:#x} pc_begin {orig_target:#x} below __text {:#x}",
                            fde.start, eh.text_sec_addr
                        ));
                    };
                    let text_off = text_rel as usize;
                    let Some((f_start, _, f_name)) = eh
                        .text_func_ranges
                        .iter()
                        .find(|&&(s, e, _)| text_off >= s && text_off < e)
                    else {
                        return Err(format!(
                            "__eh_frame FDE at {:#x} pc_begin __text+{text_off:#x} matches no function",
                            fde.start
                        ));
                    };
                    (f_name.clone(), (text_off - *f_start) as i64)
                };

            let Some(&new_func_vaddr) = patched_func_vaddrs.get(&func_name) else {
                continue;
            };

            let new_cie_off = if let Some(&off) = emitted_cie_off.get(&fde.cie_idx) {
                off
            } else {
                let cie = &eh.parsed.cies[fde.cie_idx];
                let off = eh_out.len();
                eh_out.extend_from_slice(&cie.bytes);
                emitted_cie_off.insert(fde.cie_idx, off);
                cie_count += 1;
                off
            };

            let new_fde_off = eh_out.len();
            let fde_vaddr = eh_base_vmaddr + new_fde_off as u64;
            let mut fde_bytes = fde.bytes.clone();
            patch_fde_cie_ptr(
                &mut fde_bytes,
                fde.cie_ptr_off - fde.start,
                fde.is_dwarf64,
                new_fde_off,
                new_cie_off,
            )?;

            let target_signed = (new_func_vaddr as i128) + (intra_off as i128);
            let target_vaddr = u64::try_from(target_signed).map_err(|_| {
                format!("__eh_frame FDE target address underflow: {target_signed}")
            })?;
            let rel_pc_off = fde.pc_begin_off - fde.start;
            let pc_begin_vaddr = fde_vaddr + rel_pc_off as u64;
            // Mach-O x86-64 binaries are PIE; require PC-relative FDE encoding.
            patch_fde_pc_begin(
                &mut fde_bytes,
                rel_pc_off,
                fde.pc_width,
                fde.fde_encoding,
                pc_begin_vaddr,
                target_vaddr,
                true,
            )?;

            eh_out.extend_from_slice(&fde_bytes);
            fde_count += 1;
        }
    }

    if fde_count == 0 {
        return Ok(None);
    }
    eh_out.extend_from_slice(&0u32.to_le_bytes()); // 4-byte zero terminator
    Ok(Some((eh_out, cie_count, fde_count)))
}

// ---------------------------------------------------------------------------
// Entry Trampoline & Top-Level Patching
// ---------------------------------------------------------------------------

fn encode_macho_x86_64_detour(
    from_vmaddr: u64,
    to_vmaddr: u64,
    slot_size: usize,
) -> Result<[u8; 5], String> {
    if slot_size < 5 {
        return Err(format!(
            "function slot too small ({slot_size}B) for 5-byte jmp rel32 detour"
        ));
    }
    let disp = (to_vmaddr as i128) - ((from_vmaddr as i128) + 5);
    let disp32 = i32::try_from(disp).map_err(|_| {
        format!(
            "detour from {from_vmaddr:#x} to {to_vmaddr:#x} exceeds ±2 GiB range ({disp})"
        )
    })?;
    let mut out = [0xE9u8, 0, 0, 0, 0];
    out[1..5].copy_from_slice(&disp32.to_le_bytes());
    Ok(out)
}

fn macho_func_refs_new_func(func: &MachOObjFunc, new_func_names: &FxHashSet<&str>) -> bool {
    if new_func_names.is_empty() {
        return false;
    }
    let matches_new = |t: &MachOObjRelocTarget| match t {
        MachOObjRelocTarget::Symbol(n) | MachOObjRelocTarget::LocalText { func_name: n, .. } => {
            new_func_names.contains(n.as_str())
        }
        _ => false,
    };
    func.relocs.iter().any(|r| match &r.kind {
        MachOObjRelocKind::Single { target, .. } => matches_new(target),
        MachOObjRelocKind::SubtractorPair {
            add_target,
            sub_target,
            ..
        } => matches_new(add_target) || matches_new(sub_target),
    })
}

fn resolve_macho_root_name(
    root: &str,
    exe: &MachOX86ExeInfo,
    delta_defined: &FxHashSet<&str>,
) -> Option<String> {
    let (stripped, verbatim) = crate::parse_symbol_name(root);
    if stripped.is_empty() {
        return None;
    }
    if exe.text_slots.contains_key(stripped) || delta_defined.contains(stripped) {
        return Some(stripped.to_string());
    }
    if !verbatim {
        if let Some(no_under) = stripped.strip_prefix('_')
            && (exe.text_slots.contains_key(no_under) || delta_defined.contains(no_under))
        {
            return Some(no_under.to_string());
        }
        let prefixed = format!("_{stripped}");
        if exe.text_slots.contains_key(&prefixed) || delta_defined.contains(prefixed.as_str()) {
            return Some(prefixed);
        }
    }
    None
}

/// Patch an Intel macOS (`x86_64-apple-darwin`) Mach-O 64 executable
/// (`binary_path`) using one or more delta Mach-O `.o` objects (`changed_objects`).
pub fn patch_macho_x86_64(
    binary_path: &Path,
    changed_objects: &[&Path],
) -> Result<PatchOutcome, PatchError> {
    patch_macho_x86_64_with_roots(binary_path, changed_objects, &[])
}

/// Variant of [`patch_macho_x86_64`] that verifies every non-empty symbol in
/// `required_roots` exists in base `__TEXT,__text`, is non-aliased, and is
/// defined by `changed_objects`, failing closed without touching `binary_path`.
pub fn patch_macho_x86_64_with_roots(
    binary_path: &Path,
    changed_objects: &[&Path],
    required_roots: &[&str],
) -> Result<PatchOutcome, PatchError> {
    if changed_objects.is_empty() {
        return Ok(PatchOutcome::Fallback("no changed object files".into()));
    }

    let mut parsed_objs = Vec::with_capacity(changed_objects.len());
    for obj_path in changed_objects {
        let obj_bytes = match fs::read(obj_path) {
            Ok(b) => b,
            Err(e) => {
                return Ok(PatchOutcome::Fallback(format!(
                    "read {}: {e}",
                    obj_path.display()
                )));
            }
        };
        match parse_macho_x86_64_object(&obj_bytes) {
            Ok(p) => parsed_objs.push(p),
            Err(reason) => {
                return Ok(PatchOutcome::Fallback(format!(
                    "{}: {reason}",
                    obj_path.display()
                )));
            }
        }
    }

    let mut binary = fs::read(binary_path)
        .map_err(|e| PatchError::io(format!("read {}", binary_path.display()), e))?;
    let exe = match parse_macho_x86_64_exe(&binary) {
        Ok(e) => e,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };

    // Index all delta-defined functions and reject duplicates.
    let mut delta_defined: FxHashSet<&str> = FxHashSet::default();
    for obj in &parsed_objs {
        for f in &obj.funcs {
            if !delta_defined.insert(f.name.as_str()) {
                return Ok(PatchOutcome::Fallback(format!(
                    "duplicate function definition `{}` across Mach-O delta objects",
                    f.name
                )));
            }
        }
    }

    for &root in required_roots {
        if root.is_empty() {
            continue;
        }
        let Some(resolved) = resolve_macho_root_name(root, &exe, &delta_defined) else {
            return Ok(PatchOutcome::Fallback(format!(
                "required delta root `{root}` not found in Mach-O __TEXT,__text"
            )));
        };
        let Some(slot) = exe.text_slots.get(&resolved) else {
            return Ok(PatchOutcome::Fallback(format!(
                "required delta root `{root}` not found in Mach-O __TEXT,__text"
            )));
        };
        if slot.aliased {
            return Ok(PatchOutcome::Fallback(format!(
                "required delta root `{root}` shares __TEXT,__text address with another symbol"
            )));
        }
        if !delta_defined.contains(resolved.as_str()) {
            return Ok(PatchOutcome::Fallback(format!(
                "required delta root `{root}` not defined in Mach-O delta object"
            )));
        }
    }

    let new_func_names: FxHashSet<&str> = parsed_objs
        .iter()
        .flat_map(|o| o.funcs.iter())
        .filter(|f| !exe.text_slots.contains_key(&f.name))
        .map(|f| f.name.as_str())
        .collect();

    // Track which functions have an FDE in delta `__eh_frame` so non-leaf functions
    // with updated unwind records get placed in `__WHIZZLER_P` with relocated FDEs.
    let mut funcs_with_delta_eh: FxHashSet<String> = FxHashSet::default();
    for pobj in &parsed_objs {
        if let Some(ref eh) = pobj.eh_frame {
            for fde in &eh.parsed.fdes {
                if let Some(rel) = eh.relocs.iter().find(|r| r.offset == fde.pc_begin_off) {
                    match &rel.kind {
                        MachOObjRelocKind::Single {
                            target: MachOObjRelocTarget::LocalText { func_name, .. },
                            ..
                        }
                        | MachOObjRelocKind::Single {
                            target: MachOObjRelocTarget::Symbol(func_name),
                            ..
                        }
                        | MachOObjRelocKind::SubtractorPair {
                            add_target: MachOObjRelocTarget::LocalText { func_name, .. },
                            ..
                        }
                        | MachOObjRelocKind::SubtractorPair {
                            add_target: MachOObjRelocTarget::Symbol(func_name),
                            ..
                        } => {
                            funcs_with_delta_eh.insert(func_name.clone());
                        }
                        _ => {}
                    }
                } else if (fde.fde_encoding & 0x70) == DW_EH_PE_PCREL
                    && let Ok(orig_target) = decode_fde_pc_begin_vaddr(fde, eh.sec_addr)
                    && let Some(text_rel) = orig_target.checked_sub(eh.text_sec_addr)
                {
                    let text_off = text_rel as usize;
                    if let Some((_, _, f_name)) = eh
                        .text_func_ranges
                        .iter()
                        .find(|&&(s, e, _)| text_off >= s && text_off < e)
                    {
                        funcs_with_delta_eh.insert(f_name.clone());
                    }
                }
            }
        }
    }

    struct PendingInPlace {
        name: String,
        vmaddr: u64,
        fileoff: usize,
        slot_size: usize,
        bytes: Vec<u8>,
    }
    struct PendingPlaced {
        obj_idx: usize,
        func_idx: usize,
        detour_from: Option<(u64, usize, usize)>,
    }

    let mut unchanged = 0usize;
    let mut in_place_patches: Vec<PendingInPlace> = Vec::new();
    let mut placed: Vec<PendingPlaced> = Vec::new();
    let empty_secs = FxHashMap::default();
    let empty_funcs = FxHashMap::default();

    for (obj_idx, pobj) in parsed_objs.iter().enumerate() {
        for (func_idx, func) in pobj.funcs.iter().enumerate() {
            let Some(slot) = exe.text_slots.get(&func.name) else {
                placed.push(PendingPlaced {
                    obj_idx,
                    func_idx,
                    detour_from: None,
                });
                continue;
            };
            if slot.aliased {
                return Ok(PatchOutcome::Fallback(format!(
                    "function `{}` shares __TEXT,__text address with another symbol",
                    func.name
                )));
            }
            if !func.uses_local_rodata
                && !func.uses_local_const_data
                && !macho_func_refs_new_func(func, &new_func_names)
                && !funcs_with_delta_eh.contains(&func.name)
                && func.code.len() <= slot.slot_size
            {
                let mut relocated = func.code.clone();
                match apply_x86_64_macho_relocs(
                    &mut relocated,
                    slot.vmaddr,
                    &func.relocs,
                    &exe,
                    &empty_secs,
                    &empty_secs,
                    &empty_funcs,
                    &empty_funcs,
                    None,
                    0,
                ) {
                    Ok(()) => {
                        let existing = &binary[slot.fileoff..slot.fileoff + relocated.len()];
                        if existing == relocated.as_slice() {
                            unchanged += 1;
                            continue;
                        }
                        in_place_patches.push(PendingInPlace {
                            name: func.name.clone(),
                            vmaddr: slot.vmaddr,
                            fileoff: slot.fileoff,
                            slot_size: slot.slot_size,
                            bytes: relocated,
                        });
                        continue;
                    }
                    Err(reason) => {
                        return Ok(PatchOutcome::Fallback(format!("{}: {reason}", func.name)));
                    }
                }
            }
            placed.push(PendingPlaced {
                obj_idx,
                func_idx,
                detour_from: Some((slot.vmaddr, slot.fileoff, slot.slot_size)),
            });
        }
    }

    if in_place_patches.is_empty() && placed.is_empty() && unchanged == 0 {
        return Ok(PatchOutcome::Fallback(
            "no matching Mach-O x86-64 functions to patch".into(),
        ));
    }

    let has_any_eh_frame = parsed_objs.iter().any(|o| o.eh_frame.is_some());
    let mut patch_seg_write: Option<(usize, Vec<u8>)> = None;
    let mut data_seg_write: Option<(usize, Vec<u8>)> = None;
    let mut eh_trailer_write: Option<(usize, [u8; EH_FRAME_TRAILER_LEN])> = None;
    let mut detours: Vec<(usize, [u8; 5])> = Vec::new();
    let mut data_rebases: Vec<(usize, u64)> = Vec::new();
    let mut patch_segment_bytes = 0u64;

    if !placed.is_empty() || (has_any_eh_frame && !in_place_patches.is_empty()) {
        let Some(pidx) = exe.patch_seg_idx else {
            return Ok(PatchOutcome::Fallback(
                "Mach-O x86-64 binary is not prepared with __WHIZZLER_P slack segment".into(),
            ));
        };
        let pseg = &exe.segments[pidx];
        let patch_vmaddr = pseg.vmaddr;
        let patch_fileoff = pseg.fileoff as usize;
        let patch_cap = pseg.filesize as usize;

        let mut need_rodata: Vec<bool> = vec![false; parsed_objs.len()];
        let mut need_const_data: Vec<bool> = vec![false; parsed_objs.len()];
        for p in &placed {
            let f = &parsed_objs[p.obj_idx].funcs[p.func_idx];
            if f.uses_local_rodata {
                need_rodata[p.obj_idx] = true;
            }
            if f.uses_local_const_data {
                need_const_data[p.obj_idx] = true;
            }
        }

        let mut patch_buf: Vec<u8> = Vec::new();
        let mut data_buf: Vec<u8> = Vec::new();
        let mut rodata_addrs: Vec<FxHashMap<usize, u64>> =
            vec![FxHashMap::default(); parsed_objs.len()];
        let mut const_data_addrs: Vec<FxHashMap<usize, u64>> =
            vec![FxHashMap::default(); parsed_objs.len()];
        let mut placed_rodata: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut placed_const_data: Vec<(usize, usize, usize, u64)> = Vec::new();

        // Lay out rodata into `__WHIZZLER_P` and `__DATA,__const` into `__WHIZZLER_D`.
        for obj_idx in 0..parsed_objs.len() {
            if need_rodata[obj_idx] {
                for (r_idx, rsect) in parsed_objs[obj_idx].rodata_sects.iter().enumerate() {
                    let off = align_up_usize(patch_buf.len(), rsect.align.max(16));
                    if off
                        .checked_add(rsect.bytes.len())
                        .is_none_or(|end| end > patch_cap)
                    {
                        return Ok(PatchOutcome::Fallback(
                            "delta rodata exceeds __WHIZZLER_P slack capacity".into(),
                        ));
                    }
                    patch_buf.resize(off, 0xCC);
                    patch_buf.extend_from_slice(&rsect.bytes);
                    let vmaddr = patch_vmaddr + off as u64;
                    rodata_addrs[obj_idx].insert(rsect.sect_idx, vmaddr);
                    placed_rodata.push((obj_idx, r_idx, off, vmaddr));
                }
            }
            if need_const_data[obj_idx] && !parsed_objs[obj_idx].const_data_sects.is_empty() {
                let Some(didx) = exe.data_seg_idx else {
                    return Ok(PatchOutcome::Fallback(
                        "Mach-O x86-64 binary is not prepared with __WHIZZLER_D slack segment"
                            .into(),
                    ));
                };
                let dseg = &exe.segments[didx];
                let data_vmaddr = dseg.vmaddr;
                let data_cap = dseg.filesize as usize;
                for (c_idx, csect) in parsed_objs[obj_idx].const_data_sects.iter().enumerate() {
                    let off = align_up_usize(data_buf.len(), csect.align.max(8));
                    if off
                        .checked_add(csect.bytes.len())
                        .is_none_or(|end| end > data_cap)
                    {
                        return Ok(PatchOutcome::Fallback(
                            "delta __DATA,__const exceeds __WHIZZLER_D slack capacity".into(),
                        ));
                    }
                    data_buf.resize(off, 0);
                    data_buf.extend_from_slice(&csect.bytes);
                    let vmaddr = data_vmaddr + off as u64;
                    const_data_addrs[obj_idx].insert(csect.sect_idx, vmaddr);
                    placed_const_data.push((obj_idx, c_idx, off, vmaddr));
                }
            }
        }

        // Lay out all placed functions in `__WHIZZLER_P` aligned to 16 bytes.
        let mut func_offsets: Vec<usize> = Vec::with_capacity(placed.len());
        let mut placed_func_addrs: FxHashMap<String, u64> = FxHashMap::default();
        let mut all_patched_func_vaddrs: FxHashMap<String, u64> = FxHashMap::default();
        for p in &in_place_patches {
            all_patched_func_vaddrs.insert(p.name.clone(), p.vmaddr);
        }
        for p in &placed {
            let func = &parsed_objs[p.obj_idx].funcs[p.func_idx];
            let off = align_up_usize(patch_buf.len(), 16);
            if off
                .checked_add(func.code.len())
                .is_none_or(|end| end > patch_cap)
            {
                return Ok(PatchOutcome::Fallback(
                    "delta code exceeds __WHIZZLER_P slack capacity".into(),
                ));
            }
            patch_buf.resize(off, 0xCC);
            patch_buf.extend_from_slice(&func.code);
            func_offsets.push(off);
            let vmaddr = patch_vmaddr + off as u64;
            all_patched_func_vaddrs.insert(func.name.clone(), vmaddr);
            if p.detour_from.is_none() {
                placed_func_addrs.insert(func.name.clone(), vmaddr);
            }
        }

        // Apply PIC relocations inside rodata sections (e.g., SUBTRACTOR jump tables).
        for &(obj_idx, r_idx, off, vmaddr) in &placed_rodata {
            let rsect = &parsed_objs[obj_idx].rodata_sects[r_idx];
            if rsect.relocs.is_empty() {
                continue;
            }
            let slice = &mut patch_buf[off..off + rsect.bytes.len()];
            if let Err(reason) = apply_x86_64_macho_relocs(
                slice,
                vmaddr,
                &rsect.relocs,
                &exe,
                &rodata_addrs[obj_idx],
                &const_data_addrs[obj_idx],
                &placed_func_addrs,
                &all_patched_func_vaddrs,
                None,
                0,
            ) {
                return Ok(PatchOutcome::Fallback(format!("rodata section: {reason}")));
            }
        }

        // Apply relocations inside `__WHIZZLER_D` (`__DATA,__const`) sections.
        for &(obj_idx, c_idx, off, vmaddr) in &placed_const_data {
            let csect = &parsed_objs[obj_idx].const_data_sects[c_idx];
            let slice = &mut data_buf[off..off + csect.bytes.len()];
            if let Err(reason) = apply_x86_64_macho_relocs(
                slice,
                vmaddr,
                &csect.relocs,
                &exe,
                &rodata_addrs[obj_idx],
                &const_data_addrs[obj_idx],
                &placed_func_addrs,
                &all_patched_func_vaddrs,
                Some(&mut data_rebases),
                off,
            ) {
                return Ok(PatchOutcome::Fallback(format!(
                    "const data section: {reason}"
                )));
            }
        }

        // Apply relocations inside every placed function and compute 5-byte `E9 rel32` detours.
        for (idx, p) in placed.iter().enumerate() {
            let func = &parsed_objs[p.obj_idx].funcs[p.func_idx];
            let off = func_offsets[idx];
            let new_vmaddr = patch_vmaddr + off as u64;
            let slice = &mut patch_buf[off..off + func.code.len()];
            if let Err(reason) = apply_x86_64_macho_relocs(
                slice,
                new_vmaddr,
                &func.relocs,
                &exe,
                &rodata_addrs[p.obj_idx],
                &const_data_addrs[p.obj_idx],
                &placed_func_addrs,
                &all_patched_func_vaddrs,
                None,
                0,
            ) {
                return Ok(PatchOutcome::Fallback(format!("{}: {reason}", func.name)));
            }
            if let Some((old_vmaddr, old_fileoff, old_slot_size)) = p.detour_from {
                let jmp = match encode_macho_x86_64_detour(old_vmaddr, new_vmaddr, old_slot_size) {
                    Ok(j) => j,
                    Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
                };
                detours.push((old_fileoff, jmp));
            }
        }

        // Preserve & relocate `__TEXT,__eh_frame` CIE/FDE records into `__WHIZZLER_P`.
        if has_any_eh_frame {
            let eh_start_off = align_up_usize(patch_buf.len(), 8);
            let eh_base_vmaddr = patch_vmaddr + eh_start_off as u64;
            match build_relocated_macho_eh_frame(
                &parsed_objs,
                eh_base_vmaddr,
                &all_patched_func_vaddrs,
            ) {
                Ok(Some((eh_bytes, cie_count, fde_count))) => {
                    let needed_end = eh_start_off
                        .checked_add(eh_bytes.len())
                        .and_then(|v| v.checked_add(EH_FRAME_TRAILER_LEN));
                    if needed_end.is_none_or(|end| end > patch_cap) {
                        return Ok(PatchOutcome::Fallback(
                            "delta __eh_frame exceeds __WHIZZLER_P slack capacity".into(),
                        ));
                    }
                    patch_buf.resize(eh_start_off, 0xCC);
                    patch_buf.extend_from_slice(&eh_bytes);
                    let info = EhFrameDeltaInfo {
                        vaddr: eh_base_vmaddr,
                        fileoff: (patch_fileoff + eh_start_off) as u64,
                        byte_len: eh_bytes.len() as u64,
                        cie_count,
                        fde_count,
                    };
                    eh_trailer_write = Some((
                        patch_fileoff + patch_cap - EH_FRAME_TRAILER_LEN,
                        info.encode_trailer(),
                    ));
                }
                Ok(None) => {}
                Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
            }
        }

        patch_segment_bytes = (patch_buf.len() + data_buf.len()) as u64;
        if !patch_buf.is_empty() {
            patch_seg_write = Some((patch_fileoff, patch_buf));
        }
        if !data_buf.is_empty()
            && let Some(didx) = exe.data_seg_idx
        {
            data_seg_write = Some((exe.segments[didx].fileoff as usize, data_buf));
        }
    }

    // Validate dyld rebase registration in a cloned staging buffer if `__WHIZZLER_D` rebases exist.
    let mut needs_full_resign = false;
    if !data_rebases.is_empty() {
        let Some(didx) = exe.data_seg_idx else {
            return Ok(PatchOutcome::Fallback(
                "missing __WHIZZLER_D segment for const-data rebases".into(),
            ));
        };
        if let Err(reason) = append_dyld_info_rebases(&mut binary, didx, &data_rebases) {
            return Ok(PatchOutcome::Fallback(reason));
        }
        needs_full_resign = exe.has_code_signature;
    }

    // Commit all validated writes into `binary`.
    #[cfg(unix)]
    let mut dirty_ranges: Vec<(usize, usize)> = Vec::new();
    for p in &in_place_patches {
        binary[p.fileoff..p.fileoff + p.bytes.len()].copy_from_slice(&p.bytes);
        let tail_start = p.fileoff + p.bytes.len();
        let tail_end = p.fileoff + p.slot_size;
        if tail_start < tail_end {
            binary[tail_start..tail_end].fill(0xCC);
        }
        #[cfg(unix)]
        dirty_ranges.push((p.fileoff, p.slot_size));
    }
    if let Some((off, seg_bytes)) = patch_seg_write {
        binary[off..off + seg_bytes.len()].copy_from_slice(&seg_bytes);
        #[cfg(unix)]
        dirty_ranges.push((off, seg_bytes.len()));
    }
    if let Some((off, seg_bytes)) = data_seg_write {
        binary[off..off + seg_bytes.len()].copy_from_slice(&seg_bytes);
        #[cfg(unix)]
        dirty_ranges.push((off, seg_bytes.len()));
    }
    if let Some((off, trailer)) = eh_trailer_write {
        binary[off..off + trailer.len()].copy_from_slice(&trailer);
        #[cfg(unix)]
        dirty_ranges.push((off, trailer.len()));
    }
    let trampolined_count = detours.len();
    for (off, jmp) in &detours {
        binary[*off..*off + jmp.len()].copy_from_slice(jmp);
        #[cfg(unix)]
        dirty_ranges.push((*off, jmp.len()));
    }

    #[cfg(unix)]
    let mut code_signature_updated = false;
    #[cfg(not(unix))]
    let code_signature_updated = false;
    let did_modify = !in_place_patches.is_empty() || trampolined_count > 0 || patch_segment_bytes > 0;
    if did_modify {
        #[cfg(not(unix))]
        if exe.has_code_signature {
            let _ = needs_full_resign;
            return Err(PatchError::signature(
                "Mach-O code signature update requires a Unix host",
            ));
        }
        write_atomic_exec(binary_path, &binary, Some(binary_path))
            .map_err(|e| PatchError::io(format!("write {}", binary_path.display()), e))?;

        #[cfg(unix)]
        if exe.has_code_signature {
            if !needs_full_resign {
                if let Ok(dirs) = code_signature::parse_code_directories(&binary) {
                    let file = fs::OpenOptions::new()
                        .read(true)
                        .write(true)
                        .open(binary_path)
                        .map_err(|e| PatchError::io("open for codesig update", e))?;
                    code_signature::update_dirty_pages_file(&file, &dirs, &dirty_ranges)
                        .map_err(PatchError::signature)?;
                    code_signature_updated = true;
                } else if cfg!(target_os = "macos") {
                    needs_full_resign = true;
                } else {
                    return Err(PatchError::signature(
                        "unable to incrementally update non-ad-hoc Mach-O code signature",
                    ));
                }
            }
            if needs_full_resign {
                if cfg!(target_os = "macos") {
                    let status = Command::new("/usr/bin/codesign")
                        .args(["--force", "--sign", "-"])
                        .arg(binary_path)
                        .status()
                        .map_err(|e| PatchError::io("run /usr/bin/codesign", e))?;
                    if !status.success() {
                        return Err(PatchError::signature("/usr/bin/codesign failed"));
                    }
                    code_signature_updated = true;
                } else {
                    return Err(PatchError::signature(
                        "full Mach-O code re-signing requires macOS",
                    ));
                }
            }
        }
    }

    Ok(PatchOutcome::Patched(PatchReport {
        functions_unchanged: unchanged,
        functions_patched_in_place: in_place_patches.len(),
        functions_trampolined: trampolined_count,
        patch_segment_bytes,
        code_signature_updated,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BaseBinarySymbols, prepared_base_matches_source};
    use object::write::{Object, Relocation as WriteReloc, StandardSection, Symbol, SymbolSection};
    use object::{
        Architecture, BinaryFormat, Endianness, Object as _, ObjectSection as _, RelocationFlags,
        SectionKind, SymbolFlags, SymbolKind, SymbolScope,
    };

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("wz-macho-x86-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    struct SyntheticMachOX86Spec<'a> {
        text_bytes: &'a [u8],
        /// `(name, offset_in_text)`
        text_symbols: &'a [(&'a str, u64)],
        /// Dynamic function imports exposed in `__TEXT,__stubs` (6B stub each) & `__DATA,__got` (8B each)
        dynamic_imports: &'a [&'a str],
        /// External TLV pointer imports in `__DATA,__thread_ptrs`
        tlv_ptr_imports: &'a [&'a str],
        /// Local TLV descriptors defined in `__DATA,__thread_vars`
        tlv_local_vars: &'a [&'a str],
        /// Extra defined read-only symbols in `__TEXT,__const`
        rodata_symbols: &'a [(&'a str, &'a [u8])],
    }

    /// Build a realistic synthetic 64-bit little-endian `CPU_TYPE_X86_64` Mach-O executable
    /// with `__PAGEZERO`, `__TEXT` (`__text`, `__stubs`, `__const`), `__DATA` (`__got`,
    /// `__thread_ptrs`, `__thread_vars`), `__LINKEDIT`, `LC_DYLD_INFO_ONLY`, `LC_SYMTAB`,
    /// `LC_DYSYMTAB`, and `LC_FUNCTION_STARTS`.
    fn build_synthetic_macho_x86_64(spec: &SyntheticMachOX86Spec<'_>) -> Vec<u8> {
        let text_seg_vmaddr: u64 = 0x0000_0001_0000_0000;
        let text_off: u32 = 0x1000;
        let stubs_off: u32 = 0x1800;
        let ro_off: u32 = 0x1C00;
        let data_seg_vmaddr: u64 = text_seg_vmaddr + 0x2000;
        let data_seg_fileoff: u64 = 0x2000;
        let got_off: u32 = 0x2000;
        let tlv_ptrs_off: u32 = 0x2400;
        let tlv_vars_off: u32 = 0x2800;
        let linkedit_vmaddr: u64 = text_seg_vmaddr + 0x3000;
        let linkedit_fileoff: u64 = 0x3000;

        let mut buf = vec![0u8; linkedit_fileoff as usize];

        // Fill `__TEXT,__text`
        assert!(spec.text_bytes.len() <= 0x800);
        buf[text_off as usize..text_off as usize + spec.text_bytes.len()]
            .copy_from_slice(spec.text_bytes);

        // Fill `__TEXT,__const`
        let mut ro_cursor = 0usize;
        let mut ro_sym_addrs: Vec<(&str, u64)> = Vec::new();
        for &(name, data) in spec.rodata_symbols {
            ro_cursor = align_up_usize(ro_cursor, 8);
            buf[ro_off as usize + ro_cursor..ro_off as usize + ro_cursor + data.len()]
                .copy_from_slice(data);
            ro_sym_addrs.push((name, text_seg_vmaddr + ro_off as u64 + ro_cursor as u64));
            ro_cursor += data.len();
        }
        let ro_size = ro_cursor.max(16) as u64;
        let stubs_size = (spec.dynamic_imports.len() * 6).max(6) as u64;
        let got_size = (spec.dynamic_imports.len() * 8).max(8) as u64;
        let tlv_ptrs_size = (spec.tlv_ptr_imports.len() * 8).max(8) as u64;
        let tlv_vars_size = (spec.tlv_local_vars.len() * 24).max(24) as u64;

        // Build `__LINKEDIT`: rebase stream (1B `0x00`), function_starts, symtab, indirectsymtab, strtab.
        let rebase_off = buf.len() as u32;
        buf.push(0x00); // REBASE_OPCODE_DONE
        let rebase_size = 1u32;

        while (buf.len() & 7) != 0 {
            buf.push(0);
        }
        let func_starts_off = buf.len() as u32;
        let mut sorted_starts: Vec<u64> = spec
            .text_symbols
            .iter()
            .map(|&(_, off)| text_off as u64 + off)
            .collect();
        sorted_starts.sort_unstable();
        sorted_starts.dedup();
        let mut prev_start = 0u64;
        for s in sorted_starts {
            push_uleb128(&mut buf, s - prev_start);
            prev_start = s;
        }
        buf.push(0); // terminator
        let func_starts_size = (buf.len() as u32) - func_starts_off;

        // Build string table + nlist_64 table.
        // Sections (1-based ordinals):
        // 1: __TEXT,__text
        // 2: __TEXT,__stubs
        // 3: __TEXT,__const
        // 4: __DATA,__got
        // 5: __DATA,__thread_ptrs
        // 6: __DATA,__thread_vars
        let mut strtab = vec![0u8];
        let mut nlists: Vec<[u8; 16]> = Vec::new();
        let mut add_sym = |name: &str, n_type: u8, n_sect: u8, n_value: u64| -> u32 {
            let idx = nlists.len() as u32;
            let strx = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            let mut rec = [0u8; 16];
            write_le_u32(&mut rec, 0, strx);
            rec[4] = n_type;
            rec[5] = n_sect;
            write_le_u64(&mut rec, 8, n_value);
            nlists.push(rec);
            idx
        };

        for &(name, off) in spec.text_symbols {
            add_sym(
                name,
                macho::N_SECT | macho::N_EXT,
                1,
                text_seg_vmaddr + text_off as u64 + off,
            );
        }
        for &(name, vmaddr) in &ro_sym_addrs {
            add_sym(name, macho::N_SECT | macho::N_EXT, 3, vmaddr);
        }
        for (i, &name) in spec.tlv_local_vars.iter().enumerate() {
            add_sym(
                name,
                macho::N_SECT | macho::N_EXT,
                6,
                text_seg_vmaddr + tlv_vars_off as u64 + (i * 24) as u64,
            );
        }
        let mut dyn_sym_indices = Vec::new();
        for &name in spec.dynamic_imports {
            dyn_sym_indices.push(add_sym(name, macho::N_UNDF | macho::N_EXT, 0, 0));
        }
        let mut tlv_ptr_sym_indices = Vec::new();
        for &name in spec.tlv_ptr_imports {
            tlv_ptr_sym_indices.push(add_sym(name, macho::N_UNDF | macho::N_EXT, 0, 0));
        }

        // Indirect symbol table layout: [stubs..., got..., tlv_ptrs...]
        let mut indirect_syms: Vec<u32> = Vec::new();
        let stubs_indirect_idx = indirect_syms.len() as u32;
        indirect_syms.extend_from_slice(&dyn_sym_indices);
        let got_indirect_idx = indirect_syms.len() as u32;
        indirect_syms.extend_from_slice(&dyn_sym_indices);
        let tlv_indirect_idx = indirect_syms.len() as u32;
        indirect_syms.extend_from_slice(&tlv_ptr_sym_indices);

        while (buf.len() & 7) != 0 {
            buf.push(0);
        }
        let symoff = buf.len() as u32;
        let nsyms = nlists.len() as u32;
        for rec in &nlists {
            buf.extend_from_slice(rec);
        }
        let indirectsymoff = buf.len() as u32;
        let nindirectsyms = indirect_syms.len() as u32;
        for idx in &indirect_syms {
            buf.extend_from_slice(&idx.to_le_bytes());
        }
        let stroff = buf.len() as u32;
        let strsize = strtab.len() as u32;
        buf.extend_from_slice(&strtab);

        let linkedit_filesize = (buf.len() as u64) - linkedit_fileoff;
        let linkedit_vmsize = align_up_u64(linkedit_filesize, X86_64_PAGE_SIZE);

        // Encode load commands at offset 32.
        let mut cmds: Vec<u8> = Vec::new();
        let mut ncmds = 0u32;

        // 1. __PAGEZERO
        let mut pz = vec![0u8; 72];
        write_le_u32(&mut pz, 0, macho::LC_SEGMENT_64);
        write_le_u32(&mut pz, 4, 72);
        pz[8..18].copy_from_slice(b"__PAGEZERO");
        write_le_u64(&mut pz, 32, text_seg_vmaddr);
        cmds.extend_from_slice(&pz);
        ncmds += 1;

        let encode_sect = |sectname: &str,
                           segname: &str,
                           addr: u64,
                           size: u64,
                           offset: u32,
                           flags: u32,
                           reserved1: u32,
                           reserved2: u32|
         -> [u8; 80] {
            let mut s = [0u8; 80];
            s[0..sectname.len()].copy_from_slice(sectname.as_bytes());
            s[16..16 + segname.len()].copy_from_slice(segname.as_bytes());
            write_le_u64(&mut s, 32, addr);
            write_le_u64(&mut s, 40, size);
            write_le_u32(&mut s, 48, offset);
            write_le_u32(&mut s, 52, 4);
            write_le_u32(&mut s, 64, flags);
            write_le_u32(&mut s, 68, reserved1);
            write_le_u32(&mut s, 72, reserved2);
            s
        };

        // 2. __TEXT (3 sections: __text, __stubs, __const)
        let mut text_seg = vec![0u8; 72];
        write_le_u32(&mut text_seg, 0, macho::LC_SEGMENT_64);
        write_le_u32(&mut text_seg, 4, 72 + 3 * 80);
        text_seg[8..14].copy_from_slice(b"__TEXT");
        write_le_u64(&mut text_seg, 24, text_seg_vmaddr);
        write_le_u64(&mut text_seg, 32, 0x2000);
        write_le_u64(&mut text_seg, 40, 0);
        write_le_u64(&mut text_seg, 48, 0x2000);
        write_le_u32(&mut text_seg, 56, macho::VM_PROT_READ | macho::VM_PROT_EXECUTE);
        write_le_u32(&mut text_seg, 60, macho::VM_PROT_READ | macho::VM_PROT_EXECUTE);
        write_le_u32(&mut text_seg, 64, 3);
        cmds.extend_from_slice(&text_seg);
        cmds.extend_from_slice(&encode_sect(
            "__text",
            "__TEXT",
            text_seg_vmaddr + text_off as u64,
            spec.text_bytes.len() as u64,
            text_off,
            macho::S_REGULAR | macho::S_ATTR_PURE_INSTRUCTIONS | macho::S_ATTR_SOME_INSTRUCTIONS,
            0,
            0,
        ));
        cmds.extend_from_slice(&encode_sect(
            "__stubs",
            "__TEXT",
            text_seg_vmaddr + stubs_off as u64,
            stubs_size,
            stubs_off,
            macho::S_SYMBOL_STUBS | macho::S_ATTR_PURE_INSTRUCTIONS,
            stubs_indirect_idx,
            6,
        ));
        cmds.extend_from_slice(&encode_sect(
            "__const",
            "__TEXT",
            text_seg_vmaddr + ro_off as u64,
            ro_size,
            ro_off,
            macho::S_REGULAR,
            0,
            0,
        ));
        ncmds += 1;

        // 3. __DATA (3 sections: __got, __thread_ptrs, __thread_vars)
        let mut data_seg = vec![0u8; 72];
        write_le_u32(&mut data_seg, 0, macho::LC_SEGMENT_64);
        write_le_u32(&mut data_seg, 4, 72 + 3 * 80);
        data_seg[8..14].copy_from_slice(b"__DATA");
        write_le_u64(&mut data_seg, 24, data_seg_vmaddr);
        write_le_u64(&mut data_seg, 32, 0x1000);
        write_le_u64(&mut data_seg, 40, data_seg_fileoff);
        write_le_u64(&mut data_seg, 48, 0x1000);
        write_le_u32(&mut data_seg, 56, macho::VM_PROT_READ | macho::VM_PROT_WRITE);
        write_le_u32(&mut data_seg, 60, macho::VM_PROT_READ | macho::VM_PROT_WRITE);
        write_le_u32(&mut data_seg, 64, 3);
        cmds.extend_from_slice(&data_seg);
        cmds.extend_from_slice(&encode_sect(
            "__got",
            "__DATA",
            text_seg_vmaddr + got_off as u64,
            got_size,
            got_off,
            macho::S_NON_LAZY_SYMBOL_POINTERS,
            got_indirect_idx,
            0,
        ));
        cmds.extend_from_slice(&encode_sect(
            "__thread_ptrs",
            "__DATA",
            text_seg_vmaddr + tlv_ptrs_off as u64,
            tlv_ptrs_size,
            tlv_ptrs_off,
            macho::S_THREAD_LOCAL_VARIABLE_POINTERS,
            tlv_indirect_idx,
            0,
        ));
        cmds.extend_from_slice(&encode_sect(
            "__thread_vars",
            "__DATA",
            text_seg_vmaddr + tlv_vars_off as u64,
            tlv_vars_size,
            tlv_vars_off,
            macho::S_THREAD_LOCAL_VARIABLES,
            0,
            0,
        ));
        ncmds += 1;

        // 4. __LINKEDIT
        let mut le = vec![0u8; 72];
        write_le_u32(&mut le, 0, macho::LC_SEGMENT_64);
        write_le_u32(&mut le, 4, 72);
        le[8..18].copy_from_slice(b"__LINKEDIT");
        write_le_u64(&mut le, 24, linkedit_vmaddr);
        write_le_u64(&mut le, 32, linkedit_vmsize);
        write_le_u64(&mut le, 40, linkedit_fileoff);
        write_le_u64(&mut le, 48, linkedit_filesize);
        write_le_u32(&mut le, 56, macho::VM_PROT_READ);
        write_le_u32(&mut le, 60, macho::VM_PROT_READ);
        cmds.extend_from_slice(&le);
        ncmds += 1;

        // 5. LC_DYLD_INFO_ONLY
        let mut di = vec![0u8; 48];
        write_le_u32(&mut di, 0, macho::LC_DYLD_INFO_ONLY);
        write_le_u32(&mut di, 4, 48);
        write_le_u32(&mut di, 8, rebase_off);
        write_le_u32(&mut di, 12, rebase_size);
        cmds.extend_from_slice(&di);
        ncmds += 1;

        // 6. LC_SYMTAB
        let mut st = vec![0u8; 24];
        write_le_u32(&mut st, 0, macho::LC_SYMTAB);
        write_le_u32(&mut st, 4, 24);
        write_le_u32(&mut st, 8, symoff);
        write_le_u32(&mut st, 12, nsyms);
        write_le_u32(&mut st, 16, stroff);
        write_le_u32(&mut st, 20, strsize);
        cmds.extend_from_slice(&st);
        ncmds += 1;

        // 7. LC_DYSYMTAB
        let mut dst = vec![0u8; 80];
        write_le_u32(&mut dst, 0, macho::LC_DYSYMTAB);
        write_le_u32(&mut dst, 4, 80);
        write_le_u32(&mut dst, 56, indirectsymoff);
        write_le_u32(&mut dst, 60, nindirectsyms);
        cmds.extend_from_slice(&dst);
        ncmds += 1;

        // 8. LC_FUNCTION_STARTS
        let mut fs_cmd = vec![0u8; 16];
        write_le_u32(&mut fs_cmd, 0, macho::LC_FUNCTION_STARTS);
        write_le_u32(&mut fs_cmd, 4, 16);
        write_le_u32(&mut fs_cmd, 8, func_starts_off);
        write_le_u32(&mut fs_cmd, 12, func_starts_size);
        cmds.extend_from_slice(&fs_cmd);
        ncmds += 1;

        assert!(32 + cmds.len() + 304 <= text_off as usize);

        // Write mach_header_64
        write_le_u32(&mut buf, 0, macho::MH_MAGIC_64);
        write_le_u32(&mut buf, 4, macho::CPU_TYPE_X86_64);
        write_le_u32(&mut buf, 8, macho::CPU_SUBTYPE_X86_64_ALL);
        write_le_u32(&mut buf, 12, macho::MH_EXECUTE);
        write_le_u32(&mut buf, 16, ncmds);
        write_le_u32(&mut buf, 20, cmds.len() as u32);
        write_le_u32(&mut buf, 24, macho::MH_PIE);
        buf[32..32 + cmds.len()].copy_from_slice(&cmds);

        buf
    }

    #[test]
    fn prepares_macho_x86_64_base_and_patches_leaf_inplace_idempotently() {
        let dir = temp_dir("prep-leaf");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");
        let work = dir.join("app");
        let delta_o = dir.join("delta.o");

        let mut text = [0x90u8; 48];
        text[0..6].copy_from_slice(&[0xB8, 1, 0, 0, 0, 0xC3]);
        let raw = build_synthetic_macho_x86_64(&SyntheticMachOX86Spec {
            text_bytes: &text,
            text_symbols: &[("_leaf_fn", 0), ("_other_fn", 16)],
            dynamic_imports: &["_puts"],
            tlv_ptr_imports: &[],
            tlv_local_vars: &[],
            rodata_symbols: &[("_BASE_VAL", b"hello\0")],
        });
        fs::write(&src, &raw).unwrap();

        assert!(prepare_patchable_macho_x86_64_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());
        assert!(prepared_base_matches_source(&src, &prep));

        let prep_bytes = fs::read(&prep).unwrap();
        let parsed = object::File::parse(prep_bytes.as_slice()).unwrap();
        assert_eq!(parsed.architecture(), Architecture::X86_64);
        assert!(parsed.section_by_name("__patch").is_some());

        let base_syms = BaseBinarySymbols::open(&prep).unwrap();
        assert!(base_syms.has_slack_segment());
        assert_eq!(base_syms.slack_capacity(), 0x4000);
        assert!(base_syms.contains("leaf_fn"));

        // Leaf delta `.o`: `mov eax, 42; ret` (6B <= 16B slot -> in-place patch!)
        let mut obj = Object::new(BinaryFormat::MachO, Architecture::X86_64, Endianness::Little);
        let text_sec = obj.section_id(StandardSection::Text);
        let new_code = [0xB8, 42, 0, 0, 0, 0xC3];
        let fn_off = obj.append_section_data(text_sec, &new_code, 16);
        obj.add_symbol(Symbol {
            name: b"leaf_fn".to_vec(),
            value: fn_off,
            size: new_code.len() as u64,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(text_sec),
            flags: SymbolFlags::None,
        });
        fs::write(&delta_o, obj.write().unwrap()).unwrap();

        fs::copy(&prep, &work).unwrap();
        let out = patch_macho_x86_64_with_roots(&work, &[delta_o.as_path()], &["leaf_fn"]).unwrap();
        match out {
            PatchOutcome::Patched(rep) => {
                assert_eq!(rep.functions_patched_in_place, 1);
                assert_eq!(rep.functions_trampolined, 0);
                assert_eq!(rep.patch_segment_bytes, 0);
            }
            PatchOutcome::Fallback(why) => panic!("unexpected fallback: {why}"),
        }
        let patched = fs::read(&work).unwrap();
        assert_eq!(&patched[0x1000..0x1006], &new_code);
        assert!(patched[0x1006..0x1010].iter().all(|&b| b == 0xCC));

        // Second identical patch reports `functions_unchanged == 1`.
        let out2 =
            patch_macho_x86_64_with_roots(&work, &[delta_o.as_path()], &["leaf_fn"]).unwrap();
        assert!(
            matches!(out2, PatchOutcome::Patched(ref r) if r.functions_unchanged == 1 && r.functions_patched_in_place == 0),
            "{out2:?}"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn patches_nonleaf_macho_x86_64_with_all_relocations_dyld_rebases_and_eh_frame() {
        use crate::eh_frame::{
            DW_EH_PE_PCREL, DW_EH_PE_SDATA4, build_minimal_eh_frame_cie_fde,
            decode_fde_pc_begin_vaddr,
        };

        let dir = temp_dir("nonleaf-all-relocs");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");
        let work = dir.join("app");
        let delta_o = dir.join("delta.o");

        let raw = build_synthetic_macho_x86_64(&SyntheticMachOX86Spec {
            text_bytes: &[0x90; 64],
            text_symbols: &[
                ("_nonleaf_fn", 0),
                ("_base_callee", 16),
                ("_tail_fn", 32),
            ],
            dynamic_imports: &["_puts"],
            tlv_ptr_imports: &["_ext_tls"],
            tlv_local_vars: &["_local_tls"],
            rodata_symbols: &[("_BASE_CONST", b"base-data\0")],
        });
        fs::write(&src, &raw).unwrap();
        assert!(prepare_patchable_macho_x86_64_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());
        fs::copy(&prep, &work).unwrap();

        // Build Mach-O x86-64 delta `.o` exercising:
        // - Non-leaf prologue (`push rbp; mov rbp, rsp; sub rsp, 0x10`)
        // - X86_64_RELOC_SIGNED -> local `__TEXT,__cstring`
        // - X86_64_RELOC_BRANCH -> `_puts` (`__stubs`), `_base_callee`, and new `_helper_fn`
        // - X86_64_RELOC_GOT_LOAD -> `_puts` (GOT hit) AND `_BASE_CONST` (MOV->LEA relaxation!)
        // - X86_64_RELOC_GOT -> `_puts` (non-relaxable `cmp [rip+disp], rax`)
        // - X86_64_RELOC_TLV -> `_ext_tls` (`__thread_ptrs` MOV) AND `_local_tls` (`__thread_vars` MOV->LEA!)
        // - X86_64_RELOC_SUBTRACTOR + UNSIGNED in `__TEXT,__const` (PIC jump table entry `_helper_fn - _nonleaf_fn`)
        // - X86_64_RELOC_UNSIGNED in `__DATA,__const` (`_base_callee` -> `__WHIZZLER_D` + dyld rebase!)
        // - `__TEXT,__eh_frame` with CIE + FDE relocated to placed `_nonleaf_fn` in `__WHIZZLER_P`!
        let mut obj = Object::new(BinaryFormat::MachO, Architecture::X86_64, Endianness::Little);
        let text_sec = obj.section_id(StandardSection::Text);
        let cstr_sec = obj.add_section(
            b"__TEXT".to_vec(),
            b"__cstring".to_vec(),
            SectionKind::ReadOnlyString,
        );
        let ro_const_sec = obj.add_section(
            b"__TEXT".to_vec(),
            b"__const".to_vec(),
            SectionKind::ReadOnlyData,
        );
        let data_const_sec = obj.add_section(
            b"__DATA".to_vec(),
            b"__const".to_vec(),
            SectionKind::ReadOnlyDataWithRel,
        );
        let eh_sec = obj.add_section(
            b"__TEXT".to_vec(),
            b"__eh_frame".to_vec(),
            SectionKind::ReadOnlyData,
        );

        let str_off = obj.append_section_data(cstr_sec, b"macos-x86-patch\0", 16);
        let str_sym = obj.add_symbol(Symbol {
            name: b"l_.str".to_vec(),
            value: str_off,
            size: 16,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(cstr_sec),
            flags: SymbolFlags::None,
        });

        let puts_sym = obj.add_symbol(Symbol {
            name: b"puts".to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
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
        let base_const_sym = obj.add_symbol(Symbol {
            name: b"BASE_CONST".to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Data,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        let ext_tls_sym = obj.add_symbol(Symbol {
            name: b"ext_tls".to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Tls,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        let local_tls_sym = obj.add_symbol(Symbol {
            name: b"local_tls".to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Tls,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });

        // Instruction layout of `_nonleaf_fn` (78 bytes):
        //  0..8:   55 48 89 E5 48 83 EC 10   push rbp; mov rbp, rsp; sub rsp, 16
        //  8..15:  48 8D 3D 00 00 00 00      lea rdi, [rip + l_.str]          (SIGNED at +11)
        // 15..20:  E8 00 00 00 00            call _puts                       (BRANCH at +16)
        // 20..25:  E8 00 00 00 00            call _base_callee                (BRANCH at +21)
        // 25..30:  E8 00 00 00 00            call _helper_fn                  (BRANCH at +26)
        // 30..37:  48 8B 05 00 00 00 00      mov rax, [rip + _puts@GOTPCREL]  (GOT_LOAD at +33)
        // 37..44:  48 8B 0D 00 00 00 00      mov rcx, [rip + _BASE_CONST@GOT] (GOT_LOAD -> LEA at +40)
        // 44..51:  48 39 05 00 00 00 00      cmp [rip + _puts@GOT], rax       (GOT at +47)
        // 51..58:  48 8B 3D 00 00 00 00      mov rdi, [rip + _ext_tls@TLVP]   (TLV at +54)
        // 58..65:  48 8B 35 00 00 00 00      mov rsi, [rip + _local_tls@TLVP] (TLV -> LEA at +61)
        // 65..72:  48 8D 15 00 00 00 00      lea rdx, [rip + l_jt]            (SIGNED at +68)
        // 72..79:  48 8D 1D 00 00 00 00      lea rbx, [rip + l_vtable]        (SIGNED at +75)
        // 79..85:  48 83 C4 10 5D C3         add rsp, 16; pop rbp; ret
        let fn_code: [u8; 85] = [
            0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 0x10,
            0x48, 0x8D, 0x3D, 0, 0, 0, 0,
            0xE8, 0, 0, 0, 0,
            0xE8, 0, 0, 0, 0,
            0xE8, 0, 0, 0, 0,
            0x48, 0x8B, 0x05, 0, 0, 0, 0,
            0x48, 0x8B, 0x0D, 0, 0, 0, 0,
            0x48, 0x39, 0x05, 0, 0, 0, 0,
            0x48, 0x8B, 0x3D, 0, 0, 0, 0,
            0x48, 0x8B, 0x35, 0, 0, 0, 0,
            0x48, 0x8D, 0x15, 0, 0, 0, 0,
            0x48, 0x8D, 0x1D, 0, 0, 0, 0,
            0x48, 0x83, 0xC4, 0x10, 0x5D, 0xC3,
        ];
        let fn_off = obj.append_section_data(text_sec, &fn_code, 16);
        let fn_sym = obj.add_symbol(Symbol {
            name: b"nonleaf_fn".to_vec(),
            value: fn_off,
            size: fn_code.len() as u64,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(text_sec),
            flags: SymbolFlags::None,
        });

        let helper_code = [0xB8, 7, 0, 0, 0, 0xC3];
        let helper_off = obj.append_section_data(text_sec, &helper_code, 16);
        let helper_sym = obj.add_symbol(Symbol {
            name: b"helper_fn".to_vec(),
            value: helper_off,
            size: helper_code.len() as u64,
            kind: SymbolKind::Text,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(text_sec),
            flags: SymbolFlags::None,
        });

        // PIC jump-table entry in `__TEXT,__const`: `(_helper_fn - _base_callee)` via SUBTRACTOR+UNSIGNED.
        let jt_off = obj.append_section_data(ro_const_sec, &[0u8; 4], 4);
        let jt_sym = obj.add_symbol(Symbol {
            name: b"l_jt".to_vec(),
            value: jt_off,
            size: 4,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(ro_const_sec),
            flags: SymbolFlags::None,
        });
        obj.add_relocation(
            ro_const_sec,
            WriteReloc {
                offset: jt_off,
                symbol: callee_sym,
                addend: 0,
                flags: RelocationFlags::MachO {
                    r_type: macho::X86_64_RELOC_SUBTRACTOR,
                    r_pcrel: false,
                    r_length: 2,
                },
            },
        )
        .unwrap();
        obj.add_relocation(
            ro_const_sec,
            WriteReloc {
                offset: jt_off,
                symbol: helper_sym,
                addend: 0,
                flags: RelocationFlags::MachO {
                    r_type: macho::X86_64_RELOC_UNSIGNED,
                    r_pcrel: false,
                    r_length: 2,
                },
            },
        )
        .unwrap();

        // Dyld-rebased pointer in `__DATA,__const`: `dq _base_callee` via UNSIGNED.
        let vt_off = obj.append_section_data(data_const_sec, &[0u8; 8], 8);
        let vt_sym = obj.add_symbol(Symbol {
            name: b"l_vtable".to_vec(),
            value: vt_off,
            size: 8,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(data_const_sec),
            flags: SymbolFlags::None,
        });
        obj.add_relocation(
            data_const_sec,
            WriteReloc {
                offset: vt_off,
                symbol: callee_sym,
                addend: 0,
                flags: RelocationFlags::MachO {
                    r_type: macho::X86_64_RELOC_UNSIGNED,
                    r_pcrel: false,
                    r_length: 3,
                },
            },
        )
        .unwrap();

        let text_rels = [
            (fn_off + 11, str_sym, macho::X86_64_RELOC_SIGNED),
            (fn_off + 16, puts_sym, macho::X86_64_RELOC_BRANCH),
            (fn_off + 21, callee_sym, macho::X86_64_RELOC_BRANCH),
            (fn_off + 26, helper_sym, macho::X86_64_RELOC_BRANCH),
            (fn_off + 33, puts_sym, macho::X86_64_RELOC_GOT_LOAD),
            (fn_off + 40, base_const_sym, macho::X86_64_RELOC_GOT_LOAD),
            (fn_off + 47, puts_sym, macho::X86_64_RELOC_GOT),
            (fn_off + 54, ext_tls_sym, macho::X86_64_RELOC_TLV),
            (fn_off + 61, local_tls_sym, macho::X86_64_RELOC_TLV),
            (fn_off + 68, jt_sym, macho::X86_64_RELOC_SIGNED),
            (fn_off + 75, vt_sym, macho::X86_64_RELOC_SIGNED),
        ];
        for (offset, symbol, r_type) in text_rels {
            obj.add_relocation(
                text_sec,
                WriteReloc {
                    offset,
                    symbol,
                    // `object::write` adds +4 for 4-byte Mach-O PC-relative relocs, so -4 writes 0 inline.
                    addend: -4,
                    flags: RelocationFlags::MachO {
                        r_type,
                        r_pcrel: true,
                        r_length: 2,
                    },
                },
            )
            .unwrap();
        }

        // `__TEXT,__eh_frame` with CIE + FDE linked via `X86_64_RELOC_SIGNED` to `_nonleaf_fn`.
        let (eh_bytes, pc_begin_off) =
            build_minimal_eh_frame_cie_fde(DW_EH_PE_PCREL | DW_EH_PE_SDATA4, 0, fn_code.len() as u64);
        let eh_off = obj.append_section_data(eh_sec, &eh_bytes, 8);
        obj.add_relocation(
            eh_sec,
            WriteReloc {
                offset: eh_off + pc_begin_off as u64,
                symbol: fn_sym,
                addend: -4,
                flags: RelocationFlags::MachO {
                    r_type: macho::X86_64_RELOC_SIGNED,
                    r_pcrel: true,
                    r_length: 2,
                },
            },
        )
        .unwrap();

        fs::write(&delta_o, obj.write().unwrap()).unwrap();

        let out = patch_macho_x86_64_with_roots(&work, &[delta_o.as_path()], &["nonleaf_fn"]).unwrap();
        match out {
            PatchOutcome::Patched(rep) => {
                assert_eq!(rep.functions_trampolined, 1);
                assert!(rep.patch_segment_bytes >= fn_code.len() as u64 + eh_bytes.len() as u64);
            }
            PatchOutcome::Fallback(why) => panic!("unexpected fallback: {why}"),
        }

        let patched = fs::read(&work).unwrap();
        let exe = parse_macho_x86_64_exe(&patched).unwrap();
        let pseg = &exe.segments[exe.patch_seg_idx.unwrap()];
        let dseg = &exe.segments[exe.data_seg_idx.unwrap()];

        // 1. Verify 5-byte `E9 rel32` detour at `__TEXT,__text` (fileoff 0x1000).
        assert_eq!(patched[0x1000], 0xE9);
        let detour_disp = read_le_i32(&patched, 0x1001).unwrap();
        let fn_vmaddr = (0x1_0000_1000i64 + 5 + detour_disp as i64) as u64;
        assert!(fn_vmaddr >= pseg.vmaddr && fn_vmaddr < pseg.vmaddr + pseg.filesize);
        let fn_foff = pseg.fileoff as usize + (fn_vmaddr - pseg.vmaddr) as usize;
        let code = &patched[fn_foff..fn_foff + fn_code.len()];

        // 2. Verify `X86_64_RELOC_SIGNED` -> `"macos-x86-patch\0"`.
        let str_disp = read_le_i32(code, 11).unwrap();
        let str_vmaddr = ((fn_vmaddr + 15) as i64 + str_disp as i64) as u64;
        let str_foff = pseg.fileoff as usize + (str_vmaddr - pseg.vmaddr) as usize;
        assert_eq!(&patched[str_foff..str_foff + 16], b"macos-x86-patch\0");

        // 3. Verify `X86_64_RELOC_BRANCH` -> `_puts` (`__stubs` at 0x1_0000_1800), `_base_callee` (0x1_0000_1010), and `_helper_fn`.
        assert_eq!(
            ((fn_vmaddr + 20) as i64 + read_le_i32(code, 16).unwrap() as i64) as u64,
            0x1_0000_1800
        );
        assert_eq!(
            ((fn_vmaddr + 25) as i64 + read_le_i32(code, 21).unwrap() as i64) as u64,
            0x1_0000_1010
        );
        let helper_vmaddr =
            ((fn_vmaddr + 30) as i64 + read_le_i32(code, 26).unwrap() as i64) as u64;
        let helper_foff = pseg.fileoff as usize + (helper_vmaddr - pseg.vmaddr) as usize;
        assert_eq!(&patched[helper_foff..helper_foff + 6], &helper_code);

        // 4. Verify `X86_64_RELOC_GOT_LOAD`: `_puts` stays MOV (0x8B -> 0x1_0000_2000), `_BASE_CONST` relaxes to LEA (0x8D -> 0x1_0000_1C00).
        assert_eq!(code[31], 0x8B);
        assert_eq!(
            ((fn_vmaddr + 37) as i64 + read_le_i32(code, 33).unwrap() as i64) as u64,
            0x1_0000_2000
        );
        assert_eq!(code[38], 0x8D, "expected GOT_LOAD MOV->LEA relaxation");
        assert_eq!(
            ((fn_vmaddr + 44) as i64 + read_le_i32(code, 40).unwrap() as i64) as u64,
            0x1_0000_1C00
        );

        // 5. Verify `X86_64_RELOC_GOT` -> `_puts` GOT slot (0x1_0000_2000).
        assert_eq!(
            ((fn_vmaddr + 51) as i64 + read_le_i32(code, 47).unwrap() as i64) as u64,
            0x1_0000_2000
        );

        // 6. Verify `X86_64_RELOC_TLV`: `_ext_tls` keeps MOV (0x8B -> __thread_ptrs 0x1_0000_2400),
        //    `_local_tls` relaxes MOV -> LEA (0x8D -> __thread_vars 0x1_0000_2800).
        assert_eq!(code[52], 0x8B);
        assert_eq!(
            ((fn_vmaddr + 58) as i64 + read_le_i32(code, 54).unwrap() as i64) as u64,
            0x1_0000_2400
        );
        assert_eq!(code[59], 0x8D, "expected local TLV MOV->LEA relaxation");
        assert_eq!(
            ((fn_vmaddr + 65) as i64 + read_le_i32(code, 61).unwrap() as i64) as u64,
            0x1_0000_2800
        );

        // 7. Verify `X86_64_RELOC_SUBTRACTOR` + `UNSIGNED` jump-table entry equals `helper_vmaddr - 0x1_0000_1010`.
        let jt_vmaddr = ((fn_vmaddr + 72) as i64 + read_le_i32(code, 68).unwrap() as i64) as u64;
        let jt_foff = pseg.fileoff as usize + (jt_vmaddr - pseg.vmaddr) as usize;
        let jt_diff = read_le_i32(&patched, jt_foff).unwrap() as i64;
        assert_eq!(jt_diff, (helper_vmaddr as i64) - 0x1_0000_1010i64);

        // 8. Verify `__DATA,__const` `X86_64_RELOC_UNSIGNED` pointer in `__WHIZZLER_D` holds `0x1_0000_1010`.
        let vt_vmaddr = ((fn_vmaddr + 79) as i64 + read_le_i32(code, 75).unwrap() as i64) as u64;
        assert_eq!(vt_vmaddr, dseg.vmaddr);
        let vt_ptr = read_le_u64(&patched, dseg.fileoff as usize).unwrap();
        assert_eq!(vt_ptr, 0x1_0000_1010);

        // 9. Verify relocated `__eh_frame` delta metadata & FDE pc_begin == `fn_vmaddr`!
        let eh_info = read_macho_eh_frame_delta(&patched)
            .unwrap()
            .expect("expected relocated Mach-O __eh_frame delta");
        assert_eq!(eh_info.cie_count, 1);
        assert_eq!(eh_info.fde_count, 1);
        let eh_slice =
            &patched[eh_info.fileoff as usize..eh_info.fileoff as usize + eh_info.byte_len as usize];
        let reparsed = parse_eh_frame(eh_slice).unwrap();
        assert_eq!(reparsed.cies.len(), 1);
        assert_eq!(reparsed.fdes.len(), 1);
        let decoded_pc = decode_fde_pc_begin_vaddr(&reparsed.fdes[0], eh_info.vaddr).unwrap();
        assert_eq!(decoded_pc, fn_vmaddr);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fails_closed_on_short_slot_aliased_unresolved_mutable_and_malformed_eh_frame() {
        let dir = temp_dir("failclosed");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");
        let work = dir.join("app");
        let delta_o = dir.join("delta.o");

        let raw = build_synthetic_macho_x86_64(&SyntheticMachOX86Spec {
            text_bytes: &[0x90; 64],
            text_symbols: &[
                ("_tiny_fn", 0),
                ("_normal_fn", 3), // `_tiny_fn` has only 3 bytes (< 5B detour)!
                ("_alias_a", 24),
                ("_alias_b", 24),
            ],
            dynamic_imports: &[],
            tlv_ptr_imports: &[],
            tlv_local_vars: &[],
            rodata_symbols: &[],
        });
        fs::write(&src, &raw).unwrap();
        assert!(prepare_patchable_macho_x86_64_base_with_sizes(&src, &prep, 0x1000, 0x1000).unwrap());
        fs::copy(&prep, &work).unwrap();
        let orig = fs::read(&work).unwrap();

        // 1. Short `< 5B` slot needing detour must fail closed without touching binary.
        {
            let mut obj =
                Object::new(BinaryFormat::MachO, Architecture::X86_64, Endianness::Little);
            let text_sec = obj.section_id(StandardSection::Text);
            let off = obj.append_section_data(text_sec, &[0x55, 0x48, 0x89, 0xE5, 0x5D, 0xC3], 16);
            obj.add_symbol(Symbol {
                name: b"tiny_fn".to_vec(),
                value: off,
                size: 6,
                kind: SymbolKind::Text,
                scope: SymbolScope::Linkage,
                weak: false,
                section: SymbolSection::Section(text_sec),
                flags: SymbolFlags::None,
            });
            fs::write(&delta_o, obj.write().unwrap()).unwrap();
            let out = patch_macho_x86_64_with_roots(&work, &[delta_o.as_path()], &["tiny_fn"]).unwrap();
            assert!(matches!(out, PatchOutcome::Fallback(ref m) if m.contains("too small")), "{out:?}");
            assert_eq!(fs::read(&work).unwrap(), orig);
        }

        // 2. Aliased entry symbol must fail closed.
        {
            let mut obj =
                Object::new(BinaryFormat::MachO, Architecture::X86_64, Endianness::Little);
            let text_sec = obj.section_id(StandardSection::Text);
            let off = obj.append_section_data(text_sec, &[0xC3], 16);
            obj.add_symbol(Symbol {
                name: b"alias_a".to_vec(),
                value: off,
                size: 1,
                kind: SymbolKind::Text,
                scope: SymbolScope::Linkage,
                weak: false,
                section: SymbolSection::Section(text_sec),
                flags: SymbolFlags::None,
            });
            fs::write(&delta_o, obj.write().unwrap()).unwrap();
            let out = patch_macho_x86_64_with_roots(&work, &[delta_o.as_path()], &["alias_a"]).unwrap();
            assert!(
                matches!(out, PatchOutcome::Fallback(ref m) if m.contains("shares __TEXT,__text")),
                "{out:?}"
            );
            assert_eq!(fs::read(&work).unwrap(), orig);
        }

        // 3. Unresolved external symbol must fail closed.
        {
            let mut obj =
                Object::new(BinaryFormat::MachO, Architecture::X86_64, Endianness::Little);
            let text_sec = obj.section_id(StandardSection::Text);
            let ghost = obj.add_symbol(Symbol {
                name: b"ghost_fn".to_vec(),
                value: 0,
                size: 0,
                kind: SymbolKind::Text,
                scope: SymbolScope::Dynamic,
                weak: false,
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            });
            let off = obj.append_section_data(text_sec, &[0xE8, 0, 0, 0, 0, 0xC3], 16);
            obj.add_symbol(Symbol {
                name: b"normal_fn".to_vec(),
                value: off,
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
                    offset: off + 1,
                    symbol: ghost,
                    addend: 0,
                    flags: RelocationFlags::MachO {
                        r_type: macho::X86_64_RELOC_BRANCH,
                        r_pcrel: true,
                        r_length: 2,
                    },
                },
            )
            .unwrap();
            fs::write(&delta_o, obj.write().unwrap()).unwrap();
            let out =
                patch_macho_x86_64_with_roots(&work, &[delta_o.as_path()], &["normal_fn"]).unwrap();
            assert!(matches!(out, PatchOutcome::Fallback(ref m) if m.contains("unresolved")), "{out:?}");
            assert_eq!(fs::read(&work).unwrap(), orig);
        }

        // 4. Mutable `__DATA,__data` section must fail closed.
        {
            let mut obj =
                Object::new(BinaryFormat::MachO, Architecture::X86_64, Endianness::Little);
            let text_sec = obj.section_id(StandardSection::Text);
            let data_sec = obj.section_id(StandardSection::Data);
            let off = obj.append_section_data(text_sec, &[0xC3], 16);
            obj.add_symbol(Symbol {
                name: b"normal_fn".to_vec(),
                value: off,
                size: 1,
                kind: SymbolKind::Text,
                scope: SymbolScope::Linkage,
                weak: false,
                section: SymbolSection::Section(text_sec),
                flags: SymbolFlags::None,
            });
            obj.append_section_data(data_sec, &[1, 2, 3, 4], 4);
            fs::write(&delta_o, obj.write().unwrap()).unwrap();
            let out =
                patch_macho_x86_64_with_roots(&work, &[delta_o.as_path()], &["normal_fn"]).unwrap();
            assert!(
                matches!(out, PatchOutcome::Fallback(ref m) if m.contains("unsupported non-empty section")),
                "{out:?}"
            );
            assert_eq!(fs::read(&work).unwrap(), orig);
        }

        // 5. Malformed `__TEXT,__eh_frame` must fail closed without panicking.
        {
            let mut obj =
                Object::new(BinaryFormat::MachO, Architecture::X86_64, Endianness::Little);
            let text_sec = obj.section_id(StandardSection::Text);
            let eh_sec = obj.add_section(
                b"__TEXT".to_vec(),
                b"__eh_frame".to_vec(),
                SectionKind::ReadOnlyData,
            );
            let off = obj.append_section_data(text_sec, &[0x90; 24], 16);
            obj.add_symbol(Symbol {
                name: b"normal_fn".to_vec(),
                value: off,
                size: 24,
                kind: SymbolKind::Text,
                scope: SymbolScope::Linkage,
                weak: false,
                section: SymbolSection::Section(text_sec),
                flags: SymbolFlags::None,
            });
            obj.append_section_data(eh_sec, &[0x40, 0x00, 0x00, 0x00, 0x00, 0x00], 8);
            fs::write(&delta_o, obj.write().unwrap()).unwrap();
            let out =
                patch_macho_x86_64_with_roots(&work, &[delta_o.as_path()], &["normal_fn"]).unwrap();
            assert!(matches!(out, PatchOutcome::Fallback(ref m) if m.contains(".eh_frame")), "{out:?}");
            assert_eq!(fs::read(&work).unwrap(), orig);
        }

        // 6. Unpaired `X86_64_RELOC_SUBTRACTOR` and standalone `X86_64_RELOC_UNSIGNED` in `__text` fail closed.
        for (r_type, expected_msg) in [
            (macho::X86_64_RELOC_SUBTRACTOR, "unpaired"),
            (macho::X86_64_RELOC_UNSIGNED, "standalone X86_64_RELOC_UNSIGNED"),
        ] {
            let mut obj =
                Object::new(BinaryFormat::MachO, Architecture::X86_64, Endianness::Little);
            let text_sec = obj.section_id(StandardSection::Text);
            let other = obj.add_symbol(Symbol {
                name: b"tiny_fn".to_vec(),
                value: 0,
                size: 0,
                kind: SymbolKind::Text,
                scope: SymbolScope::Dynamic,
                weak: false,
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            });
            let off = obj.append_section_data(text_sec, &[0x90; 16], 16);
            obj.add_symbol(Symbol {
                name: b"normal_fn".to_vec(),
                value: off,
                size: 16,
                kind: SymbolKind::Text,
                scope: SymbolScope::Linkage,
                weak: false,
                section: SymbolSection::Section(text_sec),
                flags: SymbolFlags::None,
            });
            obj.add_relocation(
                text_sec,
                WriteReloc {
                    offset: off,
                    symbol: other,
                    addend: 0,
                    flags: RelocationFlags::MachO {
                        r_type,
                        r_pcrel: false,
                        r_length: 3,
                    },
                },
            )
            .unwrap();
            fs::write(&delta_o, obj.write().unwrap()).unwrap();
            let out =
                patch_macho_x86_64_with_roots(&work, &[delta_o.as_path()], &["normal_fn"]).unwrap();
            assert!(
                matches!(out, PatchOutcome::Fallback(ref m) if m.contains(expected_msg)),
                "r_type={r_type} expected `{expected_msg}`, got {out:?}"
            );
            assert_eq!(fs::read(&work).unwrap(), orig);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn relocates_implicit_pcrel64_macho_eh_frame_and_signed1_trailing_imm() {
        use crate::eh_frame::{
            DW_EH_PE_PCREL, DW_EH_PE_SDATA8, build_minimal_eh_frame_cie_fde,
            decode_fde_pc_begin_vaddr,
        };

        let dir = temp_dir("implicit-eh-signed1");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");
        let work = dir.join("app");
        let delta_o = dir.join("delta.o");

        let raw = build_synthetic_macho_x86_64(&SyntheticMachOX86Spec {
            text_bytes: &[0x90; 48],
            text_symbols: &[("_frame_fn", 0), ("_tail_fn", 16)],
            dynamic_imports: &[],
            tlv_ptr_imports: &[],
            tlv_local_vars: &[],
            rodata_symbols: &[("_FLAG_BYTE", b"\x01\0\0\0\0\0\0\0")],
        });
        fs::write(&src, &raw).unwrap();
        assert!(prepare_patchable_macho_x86_64_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());
        fs::copy(&prep, &work).unwrap();

        // Build Mach-O `.o` with `cmp byte ptr [rip + _FLAG_BYTE], 0x2A` (X86_64_RELOC_SIGNED_1)
        // and an implicit PC-relative 8-byte `__TEXT,__eh_frame` (no relocations in `__eh_frame`,
        // mirroring real Apple clang/rustc output).
        let mut obj = Object::new(BinaryFormat::MachO, Architecture::X86_64, Endianness::Little);
        let text_sec = obj.section_id(StandardSection::Text);
        let eh_sec = obj.add_section(
            b"__TEXT".to_vec(),
            b"__eh_frame".to_vec(),
            SectionKind::ReadOnlyData,
        );
        let flag_sym = obj.add_symbol(Symbol {
            name: b"FLAG_BYTE".to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Data,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        // `push rbp; mov rbp, rsp; cmp byte ptr [rip + disp32], 0x2A; pop rbp; ret` (13B)
        // Note: `80 3D <disp32> 2A` -> disp32 at offset +6, trailing imm8 (0x2A) at offset +10, next_rip at +11.
        let fn_code: [u8; 13] = [
            0x55, 0x48, 0x89, 0xE5, 0x80, 0x3D, 0, 0, 0, 0, 0x2A, 0x5D, 0xC3,
        ];
        let fn_off = obj.append_section_data(text_sec, &fn_code, 16);
        obj.add_symbol(Symbol {
            name: b"frame_fn".to_vec(),
            value: fn_off,
            size: fn_code.len() as u64,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(text_sec),
            flags: SymbolFlags::None,
        });
        obj.add_relocation(
            text_sec,
            WriteReloc {
                offset: fn_off + 6,
                symbol: flag_sym,
                addend: -5, // `object::write` adds +4+1 for SIGNED_1, so -5 writes 0 inline
                flags: RelocationFlags::MachO {
                    r_type: macho::X86_64_RELOC_SIGNED_1,
                    r_pcrel: true,
                    r_length: 2,
                },
            },
        )
        .unwrap();

        // First write placeholder `__eh_frame` so `object` assigns exact section addresses,
        // then patch the implicit PC-relative `pc_begin` delta (`text_addr - (eh_addr + pc_begin_off)`).
        let (eh_template, pc_begin_off) =
            build_minimal_eh_frame_cie_fde(DW_EH_PE_PCREL | DW_EH_PE_SDATA8, 0, fn_code.len() as u64);
        obj.append_section_data(eh_sec, &eh_template, 8);
        let mut obj_bytes = obj.write().unwrap();

        // Locate `__text` and `__eh_frame` section addresses/offsets in the written Mach-O `.o`.
        let (text_addr, eh_addr, eh_foff) = {
            let parsed = object::File::parse(obj_bytes.as_slice()).unwrap();
            let t = parsed.section_by_name("__text").unwrap();
            let e = parsed.section_by_name("__eh_frame").unwrap();
            (t.address(), e.address(), e.file_range().unwrap().0 as usize)
        };
        let implicit_delta =
            (text_addr as i64) - ((eh_addr as i64) + (pc_begin_off as i64));
        obj_bytes[eh_foff + pc_begin_off..eh_foff + pc_begin_off + 8]
            .copy_from_slice(&implicit_delta.to_le_bytes());
        fs::write(&delta_o, &obj_bytes).unwrap();

        let out = patch_macho_x86_64(&work, &[delta_o.as_path()]).unwrap();
        assert!(
            matches!(out, PatchOutcome::Patched(ref r) if r.functions_trampolined == 1),
            "{out:?}"
        );

        let patched = fs::read(&work).unwrap();
        let exe = parse_macho_x86_64_exe(&patched).unwrap();
        let pseg = &exe.segments[exe.patch_seg_idx.unwrap()];

        // Verify detour + `SIGNED_1` displacement (next_rip = fn_vmaddr + 6 + 4 + 1 = fn_vmaddr + 11 -> 0x1_0000_1C00).
        assert_eq!(patched[0x1000], 0xE9);
        let fn_vmaddr = (0x1_0000_1000i64 + 5 + read_le_i32(&patched, 0x1001).unwrap() as i64) as u64;
        let fn_foff = pseg.fileoff as usize + (fn_vmaddr - pseg.vmaddr) as usize;
        let disp = read_le_i32(&patched, fn_foff + 6).unwrap();
        assert_eq!(
            ((fn_vmaddr + 11) as i64 + disp as i64) as u64,
            0x1_0000_1C00,
            "SIGNED_1 must account for trailing 1-byte immediate"
        );

        // Verify implicit PC-relative 8-byte `__eh_frame` FDE was relocated to `fn_vmaddr`!
        let eh_info = read_macho_eh_frame_delta(&patched)
            .unwrap()
            .expect("expected relocated implicit __eh_frame delta");
        assert_eq!(eh_info.cie_count, 1);
        assert_eq!(eh_info.fde_count, 1);
        let eh_slice =
            &patched[eh_info.fileoff as usize..eh_info.fileoff as usize + eh_info.byte_len as usize];
        let reparsed = parse_eh_frame(eh_slice).unwrap();
        let decoded_pc = decode_fde_pc_begin_vaddr(&reparsed.fdes[0], eh_info.vaddr).unwrap();
        assert_eq!(decoded_pc, fn_vmaddr);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn eh_frame_subtractor_pair_wz_obj_format_resolves_exact_pc_begin() {
        use crate::eh_frame::{
            DW_EH_PE_PCREL, DW_EH_PE_SDATA8, build_minimal_eh_frame_cie_fde,
            decode_fde_pc_begin_vaddr,
        };
        use object::write::Mangling;

        let dir = temp_dir("eh-subtractor-wz-obj");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");
        let work = dir.join("app");
        let delta_o = dir.join("delta.o");

        let raw = build_synthetic_macho_x86_64(&SyntheticMachOX86Spec {
            text_bytes: &[0x90; 48],
            text_symbols: &[("_frame_fn", 0), ("_other_fn", 16)],
            dynamic_imports: &[],
            tlv_ptr_imports: &[],
            tlv_local_vars: &[],
            rodata_symbols: &[],
        });
        fs::write(&src, &raw).unwrap();
        assert!(prepare_patchable_macho_x86_64_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());
        fs::copy(&prep, &work).unwrap();

        // Exact `wz-obj` Mach-O `__eh_frame` convention:
        // `L_wz_eh_frame_begin` at offset 0 of `__eh_frame`, paired
        // `SUBTRACTOR(L_wz_eh_frame_begin) + UNSIGNED(func)` with inline `addend = -pc_begin_off`.
        let fn_code: [u8; 10] = [0x55, 0x48, 0x89, 0xE5, 0xB8, 0x2A, 0, 0, 0x5D, 0xC3];
        let (eh_bytes, pc_begin_off) =
            build_minimal_eh_frame_cie_fde(DW_EH_PE_PCREL | DW_EH_PE_SDATA8, 0, fn_code.len() as u64);
        assert!(pc_begin_off > 0, "FDE pc_begin must be at non-zero __eh_frame offset");

        {
            let mut obj =
                Object::new(BinaryFormat::MachO, Architecture::X86_64, Endianness::Little);
            let text_sec = obj.section_id(StandardSection::Text);
            let eh_sec = obj.add_section(
                b"__TEXT".to_vec(),
                b"__eh_frame".to_vec(),
                SectionKind::ReadOnlyData,
            );
            let fn_off = obj.append_section_data(text_sec, &fn_code, 16);
            let fn_sym = obj.add_symbol(Symbol {
                name: b"frame_fn".to_vec(),
                value: fn_off,
                size: fn_code.len() as u64,
                kind: SymbolKind::Text,
                scope: SymbolScope::Linkage,
                weak: false,
                section: SymbolSection::Section(text_sec),
                flags: SymbolFlags::None,
            });
            obj.set_mangling(Mangling::None);
            let eh_anchor = obj.add_symbol(Symbol {
                name: b"L_wz_eh_frame_begin".to_vec(),
                value: 0,
                size: 0,
                kind: SymbolKind::Data,
                scope: SymbolScope::Compilation,
                weak: false,
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            });
            obj.set_mangling(Mangling::MachO);
            let eh_off = obj.add_symbol_data(eh_anchor, eh_sec, &eh_bytes, 8);
            assert_eq!(eh_off, 0);

            obj.add_relocation(
                eh_sec,
                WriteReloc {
                    offset: pc_begin_off as u64,
                    symbol: eh_anchor,
                    addend: 0,
                    flags: RelocationFlags::MachO {
                        r_type: macho::X86_64_RELOC_SUBTRACTOR,
                        r_pcrel: false,
                        r_length: 3,
                    },
                },
            )
            .unwrap();
            obj.add_relocation(
                eh_sec,
                WriteReloc {
                    offset: pc_begin_off as u64,
                    symbol: fn_sym,
                    addend: -(pc_begin_off as i64),
                    flags: RelocationFlags::MachO {
                        r_type: macho::X86_64_RELOC_UNSIGNED,
                        r_pcrel: false,
                        r_length: 3,
                    },
                },
            )
            .unwrap();
            fs::write(&delta_o, obj.write().unwrap()).unwrap();

            let out =
                patch_macho_x86_64_with_roots(&work, &[delta_o.as_path()], &["frame_fn"]).unwrap();
            assert!(
                matches!(out, PatchOutcome::Patched(ref r) if r.functions_trampolined == 1),
                "{out:?}"
            );

            let patched = fs::read(&work).unwrap();
            assert_eq!(patched[0x1000], 0xE9);
            let new_func_vaddr =
                (0x1_0000_1000i64 + 5 + read_le_i32(&patched, 0x1001).unwrap() as i64) as u64;
            let eh_info = read_macho_eh_frame_delta(&patched)
                .unwrap()
                .expect("expected relocated Mach-O __eh_frame delta");
            let eh_slice = &patched
                [eh_info.fileoff as usize..eh_info.fileoff as usize + eh_info.byte_len as usize];
            let reparsed = parse_eh_frame(eh_slice).unwrap();
            let decoded_pc = decode_fde_pc_begin_vaddr(&reparsed.fdes[0], eh_info.vaddr).unwrap();
            assert_eq!(
                decoded_pc, new_func_vaddr,
                "SubtractorPair pc_begin must equal new_func_vaddr exactly (not shifted by -pc_begin_off)"
            );
        }

        // Negative case: SubtractorPair whose `sub_target` is NOT in `__eh_frame` must fail closed.
        {
            fs::copy(&prep, &work).unwrap();
            let orig = fs::read(&work).unwrap();
            let mut obj =
                Object::new(BinaryFormat::MachO, Architecture::X86_64, Endianness::Little);
            let text_sec = obj.section_id(StandardSection::Text);
            let eh_sec = obj.add_section(
                b"__TEXT".to_vec(),
                b"__eh_frame".to_vec(),
                SectionKind::ReadOnlyData,
            );
            let fn_off = obj.append_section_data(text_sec, &fn_code, 16);
            let fn_sym = obj.add_symbol(Symbol {
                name: b"frame_fn".to_vec(),
                value: fn_off,
                size: fn_code.len() as u64,
                kind: SymbolKind::Text,
                scope: SymbolScope::Linkage,
                weak: false,
                section: SymbolSection::Section(text_sec),
                flags: SymbolFlags::None,
            });
            obj.append_section_data(eh_sec, &eh_bytes, 8);
            obj.add_relocation(
                eh_sec,
                WriteReloc {
                    offset: pc_begin_off as u64,
                    symbol: fn_sym,
                    addend: 0,
                    flags: RelocationFlags::MachO {
                        r_type: macho::X86_64_RELOC_SUBTRACTOR,
                        r_pcrel: false,
                        r_length: 3,
                    },
                },
            )
            .unwrap();
            obj.add_relocation(
                eh_sec,
                WriteReloc {
                    offset: pc_begin_off as u64,
                    symbol: fn_sym,
                    addend: 0,
                    flags: RelocationFlags::MachO {
                        r_type: macho::X86_64_RELOC_UNSIGNED,
                        r_pcrel: false,
                        r_length: 3,
                    },
                },
            )
            .unwrap();
            fs::write(&delta_o, obj.write().unwrap()).unwrap();

            let out =
                patch_macho_x86_64_with_roots(&work, &[delta_o.as_path()], &["frame_fn"]).unwrap();
            assert!(
                matches!(out, PatchOutcome::Fallback(ref m) if m.contains("SUBTRACTOR target is not in __eh_frame")),
                "{out:?}"
            );
            assert_eq!(fs::read(&work).unwrap(), orig);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn eh_frame_non_pc_begin_relocs_and_gcc_except_tab_fail_closed() {
        use crate::eh_frame::{DW_EH_PE_PCREL, DW_EH_PE_SDATA4, DW_EH_PE_SDATA8};
        use object::write::Mangling;

        let dir = temp_dir("eh-non-pc-begin-failclosed");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");
        let work = dir.join("app");
        let delta_o = dir.join("delta.o");

        let raw = build_synthetic_macho_x86_64(&SyntheticMachOX86Spec {
            text_bytes: &[0x90; 48],
            text_symbols: &[("_eh_fn", 0), ("_other_fn", 16)],
            dynamic_imports: &["_rust_eh_personality"],
            tlv_ptr_imports: &[],
            tlv_local_vars: &[],
            rodata_symbols: &[],
        });
        fs::write(&src, &raw).unwrap();
        assert!(prepare_patchable_macho_x86_64_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());
        fs::copy(&prep, &work).unwrap();
        let orig = fs::read(&work).unwrap();

        let fn_code: [u8; 8] = [0x55, 0x48, 0x89, 0xE5, 0x90, 0x90, 0x5D, 0xC3];

        // Helper: build CIE ("zPLR\0", personality enc = PCREL|SDATA4, lsda enc = PCREL|SDATA8,
        // fde enc = PCREL|SDATA8) + FDE with both pc_begin and lsda fields, returning
        // `(eh_bytes, pers_off, pc_begin_off, lsda_off)`.
        let build_eh_with_pers_and_lsda = || -> (Vec<u8>, usize, usize, usize) {
            let mut buf = Vec::new();
            // CIE
            let cie_len_pos = buf.len();
            buf.extend_from_slice(&0u32.to_le_bytes());
            let cie_body_start = buf.len();
            buf.extend_from_slice(&0u32.to_le_bytes()); // cie_id = 0
            buf.push(1); // version 1
            buf.extend_from_slice(b"zPLR\0");
            buf.push(1); // code align
            buf.push(0x78); // data align = -8 (SLEB128)
            buf.push(16); // ret reg (rip)
            // Augmentation data: pers_enc(1) + pers_ptr(4) + lsda_enc(1) + fde_enc(1) = 7 bytes
            buf.push(7);
            buf.push(0x80 | DW_EH_PE_PCREL | DW_EH_PE_SDATA4); // DW_EH_PE_INDIRECT | PCREL | SDATA4
            let pers_off = buf.len();
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.push(DW_EH_PE_PCREL | DW_EH_PE_SDATA8); // lsda_enc
            buf.push(DW_EH_PE_PCREL | DW_EH_PE_SDATA8); // fde_enc
            while (buf.len() & 7) != 0 {
                buf.push(0); // DW_CFA_nop
            }
            let cie_body_len = (buf.len() - cie_body_start) as u32;
            buf[cie_len_pos..cie_len_pos + 4].copy_from_slice(&cie_body_len.to_le_bytes());

            // FDE
            let fde_len_pos = buf.len();
            buf.extend_from_slice(&0u32.to_le_bytes());
            let fde_body_start = buf.len();
            let cie_ptr = fde_body_start as u32; // back to CIE at 0
            buf.extend_from_slice(&cie_ptr.to_le_bytes());
            let pc_begin_off = buf.len();
            buf.extend_from_slice(&0u64.to_le_bytes()); // pc_begin
            buf.extend_from_slice(&(fn_code.len() as u64).to_le_bytes()); // pc_range
            buf.push(8); // aug_len = 8 (LSDA pointer)
            let lsda_off = buf.len();
            buf.extend_from_slice(&0u64.to_le_bytes()); // LSDA pointer
            while (buf.len() & 7) != 0 {
                buf.push(0);
            }
            let fde_body_len = (buf.len() - fde_body_start) as u32;
            buf[fde_len_pos..fde_len_pos + 4].copy_from_slice(&fde_body_len.to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes()); // terminator
            (buf, pers_off, pc_begin_off, lsda_off)
        };

        let (eh_bytes, pers_off, pc_begin_off, lsda_off) = build_eh_with_pers_and_lsda();

        // 1. CIE personality `X86_64_RELOC_GOT` relocation must fail closed.
        {
            let mut obj =
                Object::new(BinaryFormat::MachO, Architecture::X86_64, Endianness::Little);
            let text_sec = obj.section_id(StandardSection::Text);
            let eh_sec = obj.add_section(
                b"__TEXT".to_vec(),
                b"__eh_frame".to_vec(),
                SectionKind::ReadOnlyData,
            );
            let fn_off = obj.append_section_data(text_sec, &fn_code, 16);
            let fn_sym = obj.add_symbol(Symbol {
                name: b"eh_fn".to_vec(),
                value: fn_off,
                size: fn_code.len() as u64,
                kind: SymbolKind::Text,
                scope: SymbolScope::Linkage,
                weak: false,
                section: SymbolSection::Section(text_sec),
                flags: SymbolFlags::None,
            });
            let pers_sym = obj.add_symbol(Symbol {
                name: b"rust_eh_personality".to_vec(),
                value: 0,
                size: 0,
                kind: SymbolKind::Text,
                scope: SymbolScope::Dynamic,
                weak: false,
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            });
            obj.set_mangling(Mangling::None);
            let eh_anchor = obj.add_symbol(Symbol {
                name: b"L_wz_eh_frame_begin".to_vec(),
                value: 0,
                size: 0,
                kind: SymbolKind::Data,
                scope: SymbolScope::Compilation,
                weak: false,
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            });
            obj.set_mangling(Mangling::MachO);
            obj.add_symbol_data(eh_anchor, eh_sec, &eh_bytes, 8);
            // Add in descending offset order (`pc_begin_off` > `pers_off`), SUBTRACTOR before UNSIGNED.
            obj.add_relocation(
                eh_sec,
                WriteReloc {
                    offset: pc_begin_off as u64,
                    symbol: eh_anchor,
                    addend: 0,
                    flags: RelocationFlags::MachO {
                        r_type: macho::X86_64_RELOC_SUBTRACTOR,
                        r_pcrel: false,
                        r_length: 3,
                    },
                },
            )
            .unwrap();
            obj.add_relocation(
                eh_sec,
                WriteReloc {
                    offset: pc_begin_off as u64,
                    symbol: fn_sym,
                    addend: -(pc_begin_off as i64),
                    flags: RelocationFlags::MachO {
                        r_type: macho::X86_64_RELOC_UNSIGNED,
                        r_pcrel: false,
                        r_length: 3,
                    },
                },
            )
            .unwrap();
            // CIE personality GOT relocation
            obj.add_relocation(
                eh_sec,
                WriteReloc {
                    offset: pers_off as u64,
                    symbol: pers_sym,
                    addend: 0,
                    flags: RelocationFlags::MachO {
                        r_type: macho::X86_64_RELOC_GOT,
                        r_pcrel: true,
                        r_length: 2,
                    },
                },
            )
            .unwrap();
            fs::write(&delta_o, obj.write().unwrap()).unwrap();

            let out = patch_macho_x86_64_with_roots(&work, &[delta_o.as_path()], &["eh_fn"]).unwrap();
            assert!(
                matches!(out, PatchOutcome::Fallback(ref m) if m.contains("CIE") && m.contains("unsupported relocation")),
                "{out:?}"
            );
            assert_eq!(fs::read(&work).unwrap(), orig);
        }

        // 2. FDE LSDA `SUBTRACTOR+UNSIGNED` relocation at `lsda_off != pc_begin_off` must fail closed.
        {
            let mut obj =
                Object::new(BinaryFormat::MachO, Architecture::X86_64, Endianness::Little);
            let text_sec = obj.section_id(StandardSection::Text);
            let ro_sec = obj.add_section(
                b"__TEXT".to_vec(),
                b"__const".to_vec(),
                SectionKind::ReadOnlyData,
            );
            let eh_sec = obj.add_section(
                b"__TEXT".to_vec(),
                b"__eh_frame".to_vec(),
                SectionKind::ReadOnlyData,
            );
            let fn_off = obj.append_section_data(text_sec, &fn_code, 16);
            let fn_sym = obj.add_symbol(Symbol {
                name: b"eh_fn".to_vec(),
                value: fn_off,
                size: fn_code.len() as u64,
                kind: SymbolKind::Text,
                scope: SymbolScope::Linkage,
                weak: false,
                section: SymbolSection::Section(text_sec),
                flags: SymbolFlags::None,
            });
            let fake_lsda_off = obj.append_section_data(ro_sec, &[0xFF, 0xFF, 0x00, 0x00], 4);
            let fake_lsda_sym = obj.add_symbol(Symbol {
                name: b"l_lsda_0".to_vec(),
                value: fake_lsda_off,
                size: 4,
                kind: SymbolKind::Data,
                scope: SymbolScope::Compilation,
                weak: false,
                section: SymbolSection::Section(ro_sec),
                flags: SymbolFlags::None,
            });
            obj.set_mangling(Mangling::None);
            let eh_anchor = obj.add_symbol(Symbol {
                name: b"L_wz_eh_frame_begin".to_vec(),
                value: 0,
                size: 0,
                kind: SymbolKind::Data,
                scope: SymbolScope::Compilation,
                weak: false,
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            });
            obj.set_mangling(Mangling::MachO);
            obj.add_symbol_data(eh_anchor, eh_sec, &eh_bytes, 8);
            // Add in descending offset order (`lsda_off` > `pc_begin_off`), SUBTRACTOR before UNSIGNED.
            obj.add_relocation(
                eh_sec,
                WriteReloc {
                    offset: lsda_off as u64,
                    symbol: eh_anchor,
                    addend: 0,
                    flags: RelocationFlags::MachO {
                        r_type: macho::X86_64_RELOC_SUBTRACTOR,
                        r_pcrel: false,
                        r_length: 3,
                    },
                },
            )
            .unwrap();
            obj.add_relocation(
                eh_sec,
                WriteReloc {
                    offset: lsda_off as u64,
                    symbol: fake_lsda_sym,
                    addend: -(lsda_off as i64),
                    flags: RelocationFlags::MachO {
                        r_type: macho::X86_64_RELOC_UNSIGNED,
                        r_pcrel: false,
                        r_length: 3,
                    },
                },
            )
            .unwrap();
            // Valid FDE pc_begin SubtractorPair
            obj.add_relocation(
                eh_sec,
                WriteReloc {
                    offset: pc_begin_off as u64,
                    symbol: eh_anchor,
                    addend: 0,
                    flags: RelocationFlags::MachO {
                        r_type: macho::X86_64_RELOC_SUBTRACTOR,
                        r_pcrel: false,
                        r_length: 3,
                    },
                },
            )
            .unwrap();
            obj.add_relocation(
                eh_sec,
                WriteReloc {
                    offset: pc_begin_off as u64,
                    symbol: fn_sym,
                    addend: -(pc_begin_off as i64),
                    flags: RelocationFlags::MachO {
                        r_type: macho::X86_64_RELOC_UNSIGNED,
                        r_pcrel: false,
                        r_length: 3,
                    },
                },
            )
            .unwrap();
            fs::write(&delta_o, obj.write().unwrap()).unwrap();

            let out = patch_macho_x86_64_with_roots(&work, &[delta_o.as_path()], &["eh_fn"]).unwrap();
            assert!(
                matches!(out, PatchOutcome::Fallback(ref m) if m.contains("non-pc_begin relocation")),
                "{out:?}"
            );
            assert_eq!(fs::read(&work).unwrap(), orig);
        }

        // 3. Non-empty `__TEXT,__gcc_except_tab` section must fail closed (not be silently dropped).
        {
            let mut obj =
                Object::new(BinaryFormat::MachO, Architecture::X86_64, Endianness::Little);
            let text_sec = obj.section_id(StandardSection::Text);
            let lsda_sec = obj.add_section(
                b"__TEXT".to_vec(),
                b"__gcc_except_tab".to_vec(),
                SectionKind::ReadOnlyData,
            );
            let fn_off = obj.append_section_data(text_sec, &fn_code, 16);
            obj.add_symbol(Symbol {
                name: b"eh_fn".to_vec(),
                value: fn_off,
                size: fn_code.len() as u64,
                kind: SymbolKind::Text,
                scope: SymbolScope::Linkage,
                weak: false,
                section: SymbolSection::Section(text_sec),
                flags: SymbolFlags::None,
            });
            obj.append_section_data(lsda_sec, &[0xFF, 0xFF, 0x00, 0x01], 4);
            fs::write(&delta_o, obj.write().unwrap()).unwrap();

            let out = patch_macho_x86_64_with_roots(&work, &[delta_o.as_path()], &["eh_fn"]).unwrap();
            assert!(
                matches!(out, PatchOutcome::Fallback(ref m) if m.contains("__gcc_except_tab")),
                "{out:?}"
            );
            assert_eq!(fs::read(&work).unwrap(), orig);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn interior_local_text_reloc_on_trampolined_func_targets_whizzler_p() {
        use object::write::Mangling;

        let dir = temp_dir("interior-local-text");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");
        let work = dir.join("app");
        let delta_o = dir.join("delta.o");

        let raw = build_synthetic_macho_x86_64(&SyntheticMachOX86Spec {
            text_bytes: &[0x90; 48],
            text_symbols: &[("_foo", 0), ("_bar", 16)],
            dynamic_imports: &[],
            tlv_ptr_imports: &[],
            tlv_local_vars: &[],
            rodata_symbols: &[],
        });
        fs::write(&src, &raw).unwrap();
        assert!(prepare_patchable_macho_x86_64_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());
        fs::copy(&prep, &work).unwrap();

        // Build trampolined `_foo` (32 bytes > 16B slot) with:
        // - interior label `L_foo_interior` at `_foo + 0x10`
        // - `lea rax, [rip + L_foo_interior]` (`SIGNED` at +3 -> must target `new_foo + 0x10`!)
        // - `lea rdx, [rip + l_jt]` (`SIGNED` at +10)
        // - `lea rcx, [rip + l_fnptr]` (`SIGNED` at +20, after interior label at +16)
        // - PIC jump table entry in `__TEXT,__const`: `L_foo_interior - l_jt` (must use `new_foo + 0x10`!)
        // - Canonical function pointer in `__DATA,__const`: `dq _foo` (offset == 0 -> must keep `old_foo`!)
        let mut obj = Object::new(BinaryFormat::MachO, Architecture::X86_64, Endianness::Little);
        let text_sec = obj.section_id(StandardSection::Text);
        let ro_const_sec = obj.add_section(
            b"__TEXT".to_vec(),
            b"__const".to_vec(),
            SectionKind::ReadOnlyData,
        );
        let data_const_sec = obj.add_section(
            b"__DATA".to_vec(),
            b"__const".to_vec(),
            SectionKind::ReadOnlyDataWithRel,
        );

        //  0..7:   48 8D 05 00 00 00 00   lea rax, [rip + L_foo_interior] (SIGNED at +3)
        //  7..14:  48 8D 15 00 00 00 00   lea rdx, [rip + l_jt]           (SIGNED at +10)
        // 14..16:  90 90                  nop; nop
        // 16..17:  90                     L_foo_interior (offset 0x10!)
        // 17..24:  48 8D 0D 00 00 00 00   lea rcx, [rip + l_fnptr]        (SIGNED at +20)
        // 24..29:  E8 00 00 00 00         call _foo                       (BRANCH at +25, offset 0 -> old_foo)
        // 29..32:  90 90 C3               nop; nop; ret
        let fn_code: [u8; 32] = [
            0x48, 0x8D, 0x05, 0, 0, 0, 0,
            0x48, 0x8D, 0x15, 0, 0, 0, 0,
            0x90, 0x90,
            0x90,
            0x48, 0x8D, 0x0D, 0, 0, 0, 0,
            0xE8, 0, 0, 0, 0,
            0x90, 0x90, 0xC3,
        ];
        let fn_off = obj.append_section_data(text_sec, &fn_code, 16);
        let foo_sym = obj.add_symbol(Symbol {
            name: b"foo".to_vec(),
            value: fn_off,
            size: fn_code.len() as u64,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(text_sec),
            flags: SymbolFlags::None,
        });
        obj.set_mangling(Mangling::None);
        let interior_sym = obj.add_symbol(Symbol {
            name: b"L_foo_interior".to_vec(),
            value: fn_off + 0x10,
            size: 0,
            kind: SymbolKind::Text,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(text_sec),
            flags: SymbolFlags::None,
        });
        obj.set_mangling(Mangling::MachO);

        // PIC jump table entry in `__TEXT,__const`: `L_foo_interior - l_jt`
        let jt_off = obj.append_section_data(ro_const_sec, &[0u8; 4], 4);
        let jt_sym = obj.add_symbol(Symbol {
            name: b"l_jt".to_vec(),
            value: jt_off,
            size: 4,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(ro_const_sec),
            flags: SymbolFlags::None,
        });
        obj.add_relocation(
            ro_const_sec,
            WriteReloc {
                offset: jt_off,
                symbol: jt_sym,
                addend: 0,
                flags: RelocationFlags::MachO {
                    r_type: macho::X86_64_RELOC_SUBTRACTOR,
                    r_pcrel: false,
                    r_length: 2,
                },
            },
        )
        .unwrap();
        obj.add_relocation(
            ro_const_sec,
            WriteReloc {
                offset: jt_off,
                symbol: interior_sym,
                addend: 0,
                flags: RelocationFlags::MachO {
                    r_type: macho::X86_64_RELOC_UNSIGNED,
                    r_pcrel: false,
                    r_length: 2,
                },
            },
        )
        .unwrap();

        // Canonical function pointer `dq _foo` (offset == 0) in `__DATA,__const`.
        let fnptr_off = obj.append_section_data(data_const_sec, &[0u8; 8], 8);
        let fnptr_sym = obj.add_symbol(Symbol {
            name: b"l_fnptr".to_vec(),
            value: fnptr_off,
            size: 8,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(data_const_sec),
            flags: SymbolFlags::None,
        });
        obj.add_relocation(
            data_const_sec,
            WriteReloc {
                offset: fnptr_off,
                symbol: foo_sym,
                addend: 0,
                flags: RelocationFlags::MachO {
                    r_type: macho::X86_64_RELOC_UNSIGNED,
                    r_pcrel: false,
                    r_length: 3,
                },
            },
        )
        .unwrap();

        for (offset, symbol, r_type) in [
            (fn_off + 3, interior_sym, macho::X86_64_RELOC_SIGNED),
            (fn_off + 10, jt_sym, macho::X86_64_RELOC_SIGNED),
            (fn_off + 20, fnptr_sym, macho::X86_64_RELOC_SIGNED),
            (fn_off + 25, foo_sym, macho::X86_64_RELOC_BRANCH),
        ] {
            obj.add_relocation(
                text_sec,
                WriteReloc {
                    offset,
                    symbol,
                    addend: -4,
                    flags: RelocationFlags::MachO {
                        r_type,
                        r_pcrel: true,
                        r_length: 2,
                    },
                },
            )
            .unwrap();
        }
        fs::write(&delta_o, obj.write().unwrap()).unwrap();

        let out = patch_macho_x86_64_with_roots(&work, &[delta_o.as_path()], &["foo"]).unwrap();
        assert!(
            matches!(out, PatchOutcome::Patched(ref r) if r.functions_trampolined == 1),
            "{out:?}"
        );

        let patched = fs::read(&work).unwrap();
        let exe = parse_macho_x86_64_exe(&patched).unwrap();
        let pseg = &exe.segments[exe.patch_seg_idx.unwrap()];
        let dseg = &exe.segments[exe.data_seg_idx.unwrap()];

        let old_foo: u64 = 0x1_0000_1000;
        assert_eq!(patched[0x1000], 0xE9);
        let new_foo = (old_foo as i64 + 5 + read_le_i32(&patched, 0x1001).unwrap() as i64) as u64;
        assert!(new_foo >= pseg.vmaddr && new_foo < pseg.vmaddr + pseg.filesize);
        let foo_foff = pseg.fileoff as usize + (new_foo - pseg.vmaddr) as usize;
        let code = &patched[foo_foff..foo_foff + fn_code.len()];

        // 1. Direct `SIGNED` relocation to interior label `_foo + 0x10` targets `new_foo + 0x10`.
        let lea_target = ((new_foo + 7) as i64 + read_le_i32(code, 3).unwrap() as i64) as u64;
        assert_eq!(
            lea_target,
            new_foo + 0x10,
            "interior LocalText reloc in code must resolve to new_foo + 0x10 in __WHIZZLER_P"
        );

        // 2. PIC jump-table entry `L_foo_interior - l_jt` resolves to `(new_foo + 0x10) - jt_vmaddr`.
        let jt_vmaddr = ((new_foo + 14) as i64 + read_le_i32(code, 10).unwrap() as i64) as u64;
        let jt_foff = pseg.fileoff as usize + (jt_vmaddr - pseg.vmaddr) as usize;
        let jt_entry = read_le_i32(&patched, jt_foff).unwrap() as i64;
        assert_eq!(
            (jt_vmaddr as i64 + jt_entry) as u64,
            new_foo + 0x10,
            "interior LocalText reloc in jump table must resolve to new_foo + 0x10 in __WHIZZLER_P"
        );

        // 3. Canonical `offset == 0` references keep `old_foo` (recursive call & function pointer).
        let call_target = ((new_foo + 29) as i64 + read_le_i32(code, 25).unwrap() as i64) as u64;
        assert_eq!(call_target, old_foo, "recursive call (offset == 0) preserves trampoline");
        let fnptr_val = read_le_u64(&patched, dseg.fileoff as usize).unwrap();
        assert_eq!(fnptr_val, old_foo, "function pointer (offset == 0) preserves canonical address");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn truncated_slack_segments_and_dyld_rebase_zero_uleb_immediate() {
        let dir = temp_dir("slack-bounds-rebase-uleb");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");
        let work = dir.join("app");
        let delta_o = dir.join("delta.o");

        let raw = build_synthetic_macho_x86_64(&SyntheticMachOX86Spec {
            text_bytes: &[0x90; 48],
            text_symbols: &[("_fn_a", 0), ("_fn_b", 16)],
            dynamic_imports: &[],
            tlv_ptr_imports: &[],
            tlv_local_vars: &[],
            rodata_symbols: &[],
        });
        fs::write(&src, &raw).unwrap();
        assert!(prepare_patchable_macho_x86_64_base_with_sizes(&src, &prep, 0x2000, 0x1000).unwrap());

        // Build a delta `.o` using `__DATA,__const` with an `UNSIGNED` pointer to trigger
        // `__WHIZZLER_P`, `__WHIZZLER_D`, and `append_dyld_info_rebases`.
        let mut obj = Object::new(BinaryFormat::MachO, Architecture::X86_64, Endianness::Little);
        let text_sec = obj.section_id(StandardSection::Text);
        let data_const_sec = obj.add_section(
            b"__DATA".to_vec(),
            b"__const".to_vec(),
            SectionKind::ReadOnlyDataWithRel,
        );
        let fn_b_sym = obj.add_symbol(Symbol {
            name: b"fn_b".to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        let vt_off = obj.append_section_data(data_const_sec, &[0u8; 8], 8);
        let vt_sym = obj.add_symbol(Symbol {
            name: b"l_ptr".to_vec(),
            value: vt_off,
            size: 8,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(data_const_sec),
            flags: SymbolFlags::None,
        });
        obj.add_relocation(
            data_const_sec,
            WriteReloc {
                offset: vt_off,
                symbol: fn_b_sym,
                addend: 0,
                flags: RelocationFlags::MachO {
                    r_type: macho::X86_64_RELOC_UNSIGNED,
                    r_pcrel: false,
                    r_length: 3,
                },
            },
        )
        .unwrap();
        let fn_code: [u8; 8] = [0x48, 0x8D, 0x05, 0, 0, 0, 0, 0xC3];
        let fn_off = obj.append_section_data(text_sec, &fn_code, 16);
        obj.add_symbol(Symbol {
            name: b"fn_a".to_vec(),
            value: fn_off,
            size: fn_code.len() as u64,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(text_sec),
            flags: SymbolFlags::None,
        });
        obj.add_relocation(
            text_sec,
            WriteReloc {
                offset: fn_off + 3,
                symbol: vt_sym,
                addend: -4,
                flags: RelocationFlags::MachO {
                    r_type: macho::X86_64_RELOC_SIGNED,
                    r_pcrel: true,
                    r_length: 2,
                },
            },
        )
        .unwrap();
        fs::write(&delta_o, obj.write().unwrap()).unwrap();

        let prep_bytes = fs::read(&prep).unwrap();
        let prep_exe = parse_macho_x86_64_exe(&prep_bytes).unwrap();
        let pseg = &prep_exe.segments[prep_exe.patch_seg_idx.unwrap()];
        let dseg = &prep_exe.segments[prep_exe.data_seg_idx.unwrap()];

        // 1. Truncated `__WHIZZLER_P` must fail closed without panicking.
        {
            let truncated = &prep_bytes[..(pseg.fileoff + 0x100) as usize];
            fs::write(&work, truncated).unwrap();
            let out = patch_macho_x86_64(&work, &[delta_o.as_path()]).unwrap();
            assert!(
                matches!(out, PatchOutcome::Fallback(ref m) if m.contains("__WHIZZLER_P") && m.contains("exceeds binary size")),
                "{out:?}"
            );
        }

        // 2. Truncated `__WHIZZLER_D` must fail closed without panicking.
        {
            let truncated = &prep_bytes[..(dseg.fileoff + 0x100) as usize];
            fs::write(&work, truncated).unwrap();
            let out = patch_macho_x86_64(&work, &[delta_o.as_path()]).unwrap();
            assert!(
                matches!(out, PatchOutcome::Fallback(ref m) if m.contains("__WHIZZLER_D") && m.contains("exceeds binary size")),
                "{out:?}"
            );
        }

        // Helper to locate `LC_DYLD_INFO_ONLY` load command position in a Mach-O buffer.
        let find_dyld_info = |buf: &[u8]| -> usize {
            let ncmds = read_le_u32(buf, 16).unwrap();
            let mut pos = 32usize;
            for _ in 0..ncmds {
                let cmd = read_le_u32(buf, pos).unwrap();
                let cmdsize = read_le_u32(buf, pos + 4).unwrap() as usize;
                if cmd == macho::LC_DYLD_INFO || cmd == macho::LC_DYLD_INFO_ONLY {
                    return pos;
                }
                pos += cmdsize;
            }
            panic!("missing LC_DYLD_INFO_ONLY");
        };

        // 3. Rebase bytecode ending with a `0x00` ULEB immediate right before `REBASE_OPCODE_DONE`
        //    must preserve the `0x00` immediate byte instead of popping it!
        {
            let mut bin = prep_bytes.clone();
            // Stream:
            //   0x11: SET_TYPE_IMM(POINTER)
            //   0x22, 0x00: SET_SEGMENT_AND_OFFSET_ULEB(seg=2, offset=0)
            //   0x70, 0x00: DO_REBASE_ADD_ADDR_ULEB(add=0x00)  <-- trailing 0x00 ULEB immediate!
            //   0x00, 0x00: REBASE_OPCODE_DONE + 1B zero alignment pad
            let custom_rebase: &[u8] = &[0x11, 0x22, 0x00, 0x70, 0x00, 0x00, 0x00];
            let new_rebase_off = insert_linkedit_blob_x86(&mut bin, custom_rebase).unwrap();
            let di_pos = find_dyld_info(&bin);
            write_le_u32(&mut bin, di_pos + 8, new_rebase_off);
            write_le_u32(&mut bin, di_pos + 12, custom_rebase.len() as u32);
            fs::write(&work, &bin).unwrap();

            let out = patch_macho_x86_64(&work, &[delta_o.as_path()]).unwrap();
            assert!(
                matches!(out, PatchOutcome::Patched(ref r) if r.functions_trampolined == 1),
                "{out:?}"
            );

            let patched = fs::read(&work).unwrap();
            let di_pos = find_dyld_info(&patched);
            let r_off = read_le_u32(&patched, di_pos + 8).unwrap() as usize;
            let r_size = read_le_u32(&patched, di_pos + 12).unwrap() as usize;
            let r_stream = &patched[r_off..r_off + r_size];
            let d_seg_idx = prep_exe.data_seg_idx.unwrap() as u8;
            let expected: Vec<u8> = vec![
                0x11,
                0x22,
                0x00,
                0x70,
                0x00, // preserved 0x00 ULEB immediate!
                0x11,
                0x20 | d_seg_idx,
                0x00,
                0x51,
                0x00, // REBASE_OPCODE_DONE
            ];
            assert_eq!(
                r_stream,
                expected.as_slice(),
                "0x00 ULEB immediate before REBASE_OPCODE_DONE must be preserved verbatim"
            );
        }

        // 4. Malformed / truncated dyld rebase streams must fail closed cleanly.
        assert!(find_dyld_rebase_done_offset(&[0x11, 0x22]).is_err());
        assert!(find_dyld_rebase_done_offset(&[0x11, 0x22, 0x80]).is_err());
        assert!(find_dyld_rebase_done_offset(&[0x11, 0x90, 0x00]).is_err());
        assert!(find_dyld_rebase_done_offset(&[0x01]).is_err());
        assert_eq!(
            find_dyld_rebase_done_offset(&[0x11, 0x22, 0x00, 0x80, 0x02, 0x00, 0x00]).unwrap(),
            6
        );
        {
            let mut bin = prep_bytes.clone();
            let bad_rebase: &[u8] = &[0x11, 0x22, 0x80]; // truncated ULEB128
            let bad_off = insert_linkedit_blob_x86(&mut bin, bad_rebase).unwrap();
            let di_pos = find_dyld_info(&bin);
            write_le_u32(&mut bin, di_pos + 8, bad_off);
            write_le_u32(&mut bin, di_pos + 12, bad_rebase.len() as u32);
            fs::write(&work, &bin).unwrap();
            let orig = bin.clone();

            let out = patch_macho_x86_64(&work, &[delta_o.as_path()]).unwrap();
            assert!(
                matches!(out, PatchOutcome::Fallback(ref m) if m.contains("truncated ULEB128")),
                "{out:?}"
            );
            assert_eq!(fs::read(&work).unwrap(), orig);
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
