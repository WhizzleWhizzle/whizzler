//! Multi-format base binary symbol index and Wave 1 fail-closed symbol/bundle
//! verification contract (`BaseBinarySymbols`, `SymbolVerifyReport`,
//! `verify_patchable_symbols`, `verify_patchable_bundle`).
//!
//! Supports Mach-O 64 (ARM64 & x86-64), ELF64 (x86-64 & AArch64), and PE32+
//! (x86-64 & ARM64 with `WZPESYM1` symbol index) executables without copying
//! large executables on Unix.

use std::fs;
use std::path::{Path, PathBuf};

use object::macho;
use rustc_hash::{FxHashMap, FxHashSet};
use wz_target::{Arch, ObjectFormat};

use crate::PatchError;
use crate::aarch64_pe::parse_pe_any_for_symbols;
#[cfg(unix)]
use crate::arm64_macho::{
    MmapRo, SYMIDX_ENTRY_LEN, SYMIDX_FLAG_ALIASED_TEXT, SYMIDX_FLAG_IN_TEXT, SYMIDX_HEADER_LEN,
    SYMIDX_MAGIC, SYMIDX_VERSION, fnv1a_64,
};
use crate::arm64_macho::tls::strtab_cstr_bytes;
use crate::jit_patch_bundle::parse_jit_patch_bundle;
use crate::patch_error::strip_verbatim_prefix;
use crate::x86_64_elf::Elf64Info;
use crate::x86_64_elf_ext::{ElfSymIdx, parse_elf64_with_symidx};
use crate::x86_64_pe::{PeBaseBinarySymbols, PeInfo, WZTXT_NAME};
use crate::x86_64_pe_ext::{PeIatTable, parse_pe_iat_from_bytes};
use crate::x86_64_pe_ext2::{
    PeExportTable, normalize_obj_provenance_str, parse_pe_exports_from_bytes,
};

#[derive(Debug, Clone, Copy)]
struct SymbolRecord {
    address: u64,
    st_size: Option<u64>,
    slot_size: Option<u64>,
    in_text: bool,
    aliased_text: bool,
}

enum BinaryBacking {
    #[cfg(unix)]
    Mmap(MmapRo),
    Owned(Vec<u8>),
}

impl BinaryBacking {
    fn as_slice(&self) -> &[u8] {
        match self {
            #[cfg(unix)]
            Self::Mmap(m) => m.as_slice(),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

struct MachOIndex {
    backing: BinaryBacking,
    arch: Arch,
    symoff: usize,
    nsyms: usize,
    stroff: usize,
    strsize: usize,
    text_sect_num: u8,
    text_addr: u64,
    text_end: u64,
    has_slack_segment: bool,
    slack_capacity: usize,
    #[cfg(unix)]
    idx_mmap: Option<(MmapRo, usize)>,
    extern_addrs: FxHashMap<String, u64>,
}

struct ElfIndex {
    arch: Arch,
    info: Elf64Info,
    symidx: Option<ElfSymIdx>,
}

struct PeIndex {
    arch: Arch,
    image_base: u64,
    is_dll: bool,
    has_slack_segment: bool,
    slack_capacity: usize,
    symidx: Option<PeBaseBinarySymbols>,
    exports: PeExportTable,
    iat_imports: PeIatTable,
}

enum BaseInner {
    MachO(MachOIndex),
    Elf(ElfIndex),
    Pe(PeIndex),
}

/// Multi-format base executable symbol and slack-segment query handle used by
/// `wz-mir` delta compilation and pre-patch verification.
pub struct BaseBinarySymbols {
    inner: BaseInner,
}

/// Result of validating dirty symbols (and optional external relocation targets)
/// against a prepared base binary prior to in-place binary patching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolVerifyReport {
    /// Whether the base binary contains a prepared executable slack segment.
    pub has_slack_segment: bool,
    /// Byte capacity of the prepared executable slack segment (`0` if absent).
    pub slack_capacity: usize,
    /// Dirty symbols present in the base binary with a patchable text slot.
    pub present: Vec<String>,
    /// Dirty symbols absent from the base binary.
    pub missing: Vec<String>,
    /// Present symbols or bundle constraints that cannot be safely patched,
    /// stored as `(symbol_name, reason)` pairs (non-text symbol, aliased entry
    /// address, undersized trampoline slot, or bundle payload exceeding slack
    /// capacity).
    pub unpatchable: Vec<(String, String)>,
    /// External relocation targets required by a patch bundle that do not
    /// resolve in the base binary's static/dynamic symbol tables, stubs, or GOT.
    pub unresolved_externs: Vec<String>,
}

impl SymbolVerifyReport {
    /// Returns `true` iff the base binary has a slack segment and every dirty
    /// symbol and external dependency can be patched cleanly without falling
    /// back to a full link.
    pub fn is_patchable(&self) -> bool {
        self.has_slack_segment
            && self.missing.is_empty()
            && self.unpatchable.is_empty()
            && self.unresolved_externs.is_empty()
    }
}

#[inline]
fn read_le_u32(buf: &[u8], off: usize) -> Result<u32, PatchError> {
    let b: [u8; 4] = buf
        .get(off..off + 4)
        .ok_or_else(|| PatchError::format(format!("out-of-bounds u32 read at {off:#x}")))?
        .try_into()
        .unwrap();
    Ok(u32::from_le_bytes(b))
}

#[inline]
fn read_le_u64(buf: &[u8], off: usize) -> Result<u64, PatchError> {
    let b: [u8; 8] = buf
        .get(off..off + 8)
        .ok_or_else(|| PatchError::format(format!("out-of-bounds u64 read at {off:#x}")))?
        .try_into()
        .unwrap();
    Ok(u64::from_le_bytes(b))
}

fn cstr_from_fixed(bytes: &[u8]) -> &str {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end]).unwrap_or("")
}

impl MachOIndex {
    fn from_backing(backing: BinaryBacking, symidx_path: Option<&Path>) -> Result<Self, PatchError> {
        let buf = backing.as_slice();
        if buf.len() < 32 || read_le_u32(buf, 0)? != macho::MH_MAGIC_64 {
            return Err(PatchError::format("not a 64-bit little-endian Mach-O"));
        }
        let cputype = read_le_u32(buf, 4)?;
        let arch = match cputype {
            macho::CPU_TYPE_ARM64 => Arch::AArch64,
            macho::CPU_TYPE_X86_64 => Arch::X86_64,
            other => {
                return Err(PatchError::unsupported_target(format!(
                    "Mach-O cputype {other:#x}"
                )));
            }
        };
        let ncmds = read_le_u32(buf, 16)? as usize;
        let sizeofcmds = read_le_u32(buf, 20)? as usize;
        if 32 + sizeofcmds > buf.len() {
            return Err(PatchError::format("Mach-O load commands exceed file size"));
        }

        let mut symoff = 0usize;
        let mut nsyms = 0usize;
        let mut stroff = 0usize;
        let mut strsize = 0usize;
        let mut indirectsymoff = 0usize;
        let mut nindirectsyms = 0usize;
        let mut has_slack_segment = false;
        let mut slack_capacity = 0usize;

        struct SectRec {
            segname: String,
            sectname: String,
            addr: u64,
            size: u64,
            flags: u32,
            reserved1: u32,
            reserved2: u32,
        }
        let mut sections: Vec<SectRec> = Vec::new();

        let mut pos = 32usize;
        for _ in 0..ncmds {
            if pos + 8 > 32 + sizeofcmds {
                return Err(PatchError::format("truncated Mach-O load command"));
            }
            let cmd = read_le_u32(buf, pos)?;
            let cmdsize = read_le_u32(buf, pos + 4)? as usize;
            if cmdsize < 8 || pos + cmdsize > 32 + sizeofcmds {
                return Err(PatchError::format("invalid Mach-O load command size"));
            }
            match cmd {
                macho::LC_SEGMENT_64 => {
                    if cmdsize < 72 {
                        return Err(PatchError::format("truncated LC_SEGMENT_64"));
                    }
                    let segname = cstr_from_fixed(&buf[pos + 8..pos + 24]);
                    let filesize = read_le_u64(buf, pos + 48)?;
                    if segname == "__WHIZZLER_P" {
                        has_slack_segment = true;
                        slack_capacity = filesize as usize;
                    }
                    let nsects = read_le_u32(buf, pos + 64)? as usize;
                    let mut spos = pos + 72;
                    for _ in 0..nsects {
                        if spos + 80 > pos + cmdsize {
                            return Err(PatchError::format("truncated Mach-O section_64"));
                        }
                        sections.push(SectRec {
                            sectname: cstr_from_fixed(&buf[spos..spos + 16]).to_string(),
                            segname: cstr_from_fixed(&buf[spos + 16..spos + 32]).to_string(),
                            addr: read_le_u64(buf, spos + 32)?,
                            size: read_le_u64(buf, spos + 40)?,
                            flags: read_le_u32(buf, spos + 64)?,
                            reserved1: read_le_u32(buf, spos + 68)?,
                            reserved2: read_le_u32(buf, spos + 72)?,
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
                _ => {}
            }
            pos += cmdsize;
        }

        if symoff.saturating_add(nsyms.saturating_mul(16)) > buf.len()
            || stroff.saturating_add(strsize) > buf.len()
        {
            return Err(PatchError::format("Mach-O LC_SYMTAB out of bounds"));
        }

        let (text_sect_num, text_addr, text_end) = sections
            .iter()
            .enumerate()
            .find(|(_, s)| s.segname == "__TEXT" && s.sectname == "__text")
            .map(|(idx, s)| ((idx + 1) as u8, s.addr, s.addr.saturating_add(s.size)))
            .unwrap_or((0, 0, 0));

        // Parse indirect stubs, GOT slots, and validated TLV pointer slots so `contains_extern`
        // resolves dynamically linked symbols consistently with the target Mach-O patcher.
        let mut extern_addrs: FxHashMap<String, u64> = FxHashMap::default();
        if arch == Arch::AArch64 {
            let mut tlvp_addrs: FxHashMap<String, Option<u64>> = FxHashMap::default();
            for sect in &sections {
                if (sect.flags & macho::SECTION_TYPE) == macho::S_THREAD_LOCAL_VARIABLE_POINTERS {
                    crate::arm64_macho::tls::parse_tlvp_section_into(
                        buf,
                        &sect.segname,
                        &sect.sectname,
                        sect.addr,
                        sect.size,
                        sect.reserved1,
                        symoff,
                        nsyms,
                        stroff,
                        strsize,
                        indirectsymoff,
                        nindirectsyms,
                        None,
                        |n_sect, n_value| {
                            n_sect > 0
                                && sections.get((n_sect - 1) as usize).is_some_and(|s| {
                                    crate::arm64_macho::tls::is_valid_tlv_descriptor_parts(
                                        s.flags, s.addr, s.size, n_value,
                                    )
                                })
                        },
                        &mut tlvp_addrs,
                    )
                    .map_err(PatchError::format)?;
                }
            }
            for (name, slot) in tlvp_addrs {
                if let Some(addr) = slot {
                    extern_addrs.entry(name).or_insert(addr);
                }
            }
        }
        if nindirectsyms > 0
            && nindirectsyms
                .checked_mul(4)
                .and_then(|n| indirectsymoff.checked_add(n))
                .is_some_and(|end| end <= buf.len())
        {
            for sect in &sections {
                let stype = sect.flags & macho::SECTION_TYPE;
                let (stride, count) = if stype == macho::S_SYMBOL_STUBS && sect.reserved2 > 0 {
                    let s = sect.reserved2 as u64;
                    let Ok(c) = usize::try_from(sect.size / s) else { continue };
                    (s, c)
                } else if stype == macho::S_NON_LAZY_SYMBOL_POINTERS
                    || (arch != Arch::AArch64
                        && stype == macho::S_THREAD_LOCAL_VARIABLE_POINTERS
                        && (sect.addr & 7) == 0)
                {
                    let Ok(c) = usize::try_from(sect.size / 8) else { continue };
                    (8u64, c)
                } else {
                    continue;
                };
                let start = sect.reserved1 as usize;
                for i in 0..count {
                    let Some(idx) = start.checked_add(i).filter(|&x| x < nindirectsyms) else {
                        break;
                    };
                    let Ok(raw_idx) = read_le_u32(buf, indirectsymoff + idx * 4) else {
                        break;
                    };
                    if (raw_idx & (macho::INDIRECT_SYMBOL_LOCAL | macho::INDIRECT_SYMBOL_ABS)) != 0 {
                        continue;
                    }
                    let sym_idx = raw_idx as usize;
                    if sym_idx >= nsyms {
                        continue;
                    }
                    if (buf[symoff + sym_idx * 16 + 4] & macho::N_STAB) != 0 {
                        continue;
                    }
                    let Ok(n_strx) = read_le_u32(buf, symoff + sym_idx * 16) else {
                        continue;
                    };
                    let Some(nb) = strtab_cstr_bytes(buf, stroff, strsize, n_strx as usize) else {
                        continue;
                    };
                    if !nb.is_empty()
                        && let Ok(name) = std::str::from_utf8(nb)
                        && let Some(addr) = (i as u64)
                            .checked_mul(stride)
                            .and_then(|off| sect.addr.checked_add(off))
                    {
                        extern_addrs.entry(name.to_string()).or_insert(addr);
                    }
                }
            }
        }

        #[cfg(unix)]
        let idx_mmap = symidx_path.and_then(|p| {
            let m = MmapRo::open(p).ok()?;
            let idx = m.as_slice();
            if idx.len() < SYMIDX_HEADER_LEN || &idx[0..8] != SYMIDX_MAGIC {
                return None;
            }
            let version = u32::from_le_bytes(idx[8..12].try_into().ok()?);
            let count = u32::from_le_bytes(idx[12..16].try_into().ok()?) as usize;
            let bin_size = u64::from_le_bytes(idx[16..24].try_into().ok()?) as usize;
            let idx_symoff = u64::from_le_bytes(idx[24..32].try_into().ok()?) as usize;
            let idx_nsyms = u64::from_le_bytes(idx[32..40].try_into().ok()?) as usize;
            let idx_stroff = u64::from_le_bytes(idx[40..48].try_into().ok()?) as usize;
            let expected_len = count
                .checked_mul(SYMIDX_ENTRY_LEN)
                .and_then(|n| SYMIDX_HEADER_LEN.checked_add(n));
            let digest =
                crate::arm64_macho::tls::symtab_digest(buf, symoff, nsyms, stroff, strsize)?;
            if version == SYMIDX_VERSION
                && bin_size == buf.len()
                && idx_symoff == symoff
                && idx_nsyms == nsyms
                && idx_stroff == stroff
                && expected_len == Some(idx.len())
                && &idx[48..80] == digest.as_slice()
            {
                Some((m, count))
            } else {
                None
            }
        });
        #[cfg(not(unix))]
        let _ = symidx_path;

        Ok(Self {
            backing,
            arch,
            symoff,
            nsyms,
            stroff,
            strsize,
            text_sect_num,
            text_addr,
            text_end,
            has_slack_segment,
            slack_capacity,
            #[cfg(unix)]
            idx_mmap,
            extern_addrs,
        })
    }

    fn lookup_raw(&self, sym_bytes: &[u8]) -> Option<SymbolRecord> {
        let buf = self.backing.as_slice();
        #[cfg(unix)]
        if let Some((ref idx_mmap, count)) = self.idx_mmap {
            let entries = &idx_mmap.as_slice()[SYMIDX_HEADER_LEN..];
            let entry_hash = |i: usize| -> u64 {
                let o = i * SYMIDX_ENTRY_LEN;
                u64::from_le_bytes(entries[o..o + 8].try_into().unwrap())
            };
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
                let n_strx =
                    u32::from_le_bytes(entries[o + 8..o + 12].try_into().unwrap()) as usize;
                if strtab_cstr_bytes(buf, self.stroff, self.strsize, n_strx) == Some(sym_bytes) {
                    let slot_size =
                        u32::from_le_bytes(entries[o + 12..o + 16].try_into().unwrap()) as u64;
                    let n_value = u64::from_le_bytes(entries[o + 16..o + 24].try_into().unwrap());
                    let flags = u32::from_le_bytes(entries[o + 24..o + 28].try_into().unwrap());
                    let in_text = (flags & SYMIDX_FLAG_IN_TEXT) != 0;
                    let aliased_text = (flags & SYMIDX_FLAG_ALIASED_TEXT) != 0;
                    return Some(SymbolRecord {
                        address: n_value,
                        st_size: in_text.then_some(slot_size),
                        slot_size: in_text.then_some(slot_size),
                        in_text,
                        aliased_text,
                    });
                }
                i += 1;
            }
            return None;
        }

        // Direct zero-copy scan of `LC_SYMTAB`.
        let mut found: Option<(u64, bool)> = None;
        for i in 0..self.nsyms {
            let off = self.symoff + i * 16;
            let n_type = buf[off + 4];
            if (n_type & macho::N_STAB) != 0 || (n_type & macho::N_TYPE) != macho::N_SECT {
                continue;
            }
            let n_strx = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
            if strtab_cstr_bytes(buf, self.stroff, self.strsize, n_strx) == Some(sym_bytes) {
                let n_sect = buf[off + 5];
                let n_value = u64::from_le_bytes(buf[off + 8..off + 16].try_into().unwrap());
                let in_text = self.text_sect_num != 0
                    && n_sect == self.text_sect_num
                    && n_value >= self.text_addr
                    && n_value < self.text_end;
                found = Some((n_value, in_text));
                break;
            }
        }
        let (addr, in_text) = found?;
        if !in_text {
            return Some(SymbolRecord {
                address: addr,
                st_size: None,
                slot_size: None,
                in_text: false,
                aliased_text: false,
            });
        }

        // Single zero-allocation pass over text addresses to determine slot bound & alias status.
        let mut next_addr = self.text_end;
        let mut same_addr_other_names = 0usize;
        for i in 0..self.nsyms {
            let off = self.symoff + i * 16;
            let n_type = buf[off + 4];
            if (n_type & macho::N_STAB) != 0 || (n_type & macho::N_TYPE) != macho::N_SECT {
                continue;
            }
            if buf[off + 5] != self.text_sect_num {
                continue;
            }
            let n_value = u64::from_le_bytes(buf[off + 8..off + 16].try_into().unwrap());
            if n_value > addr && n_value < next_addr {
                next_addr = n_value;
            } else if n_value == addr {
                let n_strx = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
                if strtab_cstr_bytes(buf, self.stroff, self.strsize, n_strx)
                    .is_some_and(|nb| !nb.is_empty() && nb != sym_bytes)
                {
                    same_addr_other_names += 1;
                }
            }
        }
        let slot = next_addr.saturating_sub(addr);
        Some(SymbolRecord {
            address: addr,
            st_size: Some(slot),
            slot_size: Some(slot),
            in_text: true,
            aliased_text: same_addr_other_names > 0,
        })
    }

    fn lookup(&self, name: &str) -> Option<SymbolRecord> {
        let (stripped, verbatim) = strip_verbatim_prefix(name);
        if stripped.is_empty() {
            return None;
        }
        if let Some(rec) = self.lookup_raw(stripped.as_bytes()) {
            return Some(rec);
        }
        if !verbatim {
            if let Some(no_under) = stripped.strip_prefix('_') {
                return self.lookup_raw(no_under.as_bytes());
            }
            let prefixed = format!("_{stripped}");
            return self.lookup_raw(prefixed.as_bytes());
        }
        None
    }

    fn contains_extern(&self, name: &str) -> bool {
        if self.lookup(name).is_some() {
            return true;
        }
        let (stripped, verbatim) = strip_verbatim_prefix(name);
        if self.extern_addrs.contains_key(stripped) {
            return true;
        }
        if !verbatim {
            if let Some(no_under) = stripped.strip_prefix('_') {
                return self.extern_addrs.contains_key(no_under);
            }
            return self.extern_addrs.contains_key(&format!("_{stripped}"));
        }
        false
    }

    fn present_indices(&self, macho_names: &[&[u8]]) -> FxHashSet<usize> {
        let mut present = FxHashSet::default();
        if macho_names.is_empty() {
            return present;
        }
        let buf = self.backing.as_slice();
        #[cfg(unix)]
        if let Some((ref idx_mmap, count)) = self.idx_mmap {
            let entries = &idx_mmap.as_slice()[SYMIDX_HEADER_LEN..];
            let entry_hash = |i: usize| -> u64 {
                let o = i * SYMIDX_ENTRY_LEN;
                u64::from_le_bytes(entries[o..o + 8].try_into().unwrap())
            };
            for (cand_idx, &sym_bytes) in macho_names.iter().enumerate() {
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
                    let n_strx =
                        u32::from_le_bytes(entries[o + 8..o + 12].try_into().unwrap()) as usize;
                    if strtab_cstr_bytes(buf, self.stroff, self.strsize, n_strx) == Some(sym_bytes) {
                        present.insert(cand_idx);
                        break;
                    }
                    i += 1;
                }
            }
            return present;
        }

        let mut lookup: FxHashMap<&[u8], usize> = FxHashMap::default();
        let mut first_ok = [false; 256];
        for (idx, &name) in macho_names.iter().enumerate() {
            if let Some(&b) = name.first() {
                first_ok[b as usize] = true;
                lookup.insert(name, idx);
            }
        }
        for i in 0..self.nsyms {
            let off = self.symoff + i * 16;
            let n_type = buf[off + 4];
            if (n_type & macho::N_STAB) != 0 || (n_type & macho::N_TYPE) != macho::N_SECT {
                continue;
            }
            let n_strx = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
            if n_strx >= self.strsize {
                continue;
            }
            let first = buf[self.stroff + n_strx];
            if first == 0 || !first_ok[first as usize] {
                continue;
            }
            let Some(name_bytes) = strtab_cstr_bytes(buf, self.stroff, self.strsize, n_strx) else {
                continue;
            };
            if let Some(&idx) = lookup.get(name_bytes) {
                present.insert(idx);
            }
        }
        present
    }
}

impl ElfIndex {
    fn from_bytes_with_symidx(
        buf: &[u8],
        binary_path: Option<&Path>,
        symidx_path: Option<&Path>,
    ) -> Result<Self, PatchError> {
        let (info, symidx) =
            parse_elf64_with_symidx(buf, false, binary_path, symidx_path, None)
                .map_err(PatchError::format)?;
        let arch = match info.e_machine {
            object::elf::EM_X86_64 => Arch::X86_64,
            object::elf::EM_AARCH64 => Arch::AArch64,
            other => {
                return Err(PatchError::unsupported_target(format!(
                    "ELF e_machine {other}"
                )));
            }
        };
        Ok(Self { arch, info, symidx })
    }

    fn lookup(&self, name: &str) -> Option<SymbolRecord> {
        let (stripped, _) = strip_verbatim_prefix(name);
        if stripped.is_empty() {
            return None;
        }
        if let Some(ref symidx) = self.symidx {
            let entry = symidx.lookup(stripped.as_bytes())?;
            if entry.ambiguous() {
                return None;
            }
            let in_text = entry.in_text();
            return Some(SymbolRecord {
                address: entry.vaddr,
                st_size: (entry.st_size > 0).then_some(entry.st_size as u64),
                slot_size: in_text.then_some(entry.slot_size as u64),
                in_text,
                aliased_text: entry.aliased_text(),
            });
        }
        if self.info.ambiguous_syms.contains(stripped) {
            return None;
        }
        if let Some(slot) = self.info.text_slots.get(stripped) {
            return Some(SymbolRecord {
                address: slot.vaddr,
                st_size: (slot.st_size > 0).then_some(slot.st_size),
                slot_size: Some(slot.slot_size as u64),
                in_text: true,
                aliased_text: slot.aliased,
            });
        }
        self.info
            .sym_addrs
            .get(stripped)
            .map(|&(vaddr, st_size)| SymbolRecord {
                address: vaddr,
                st_size: (st_size > 0).then_some(st_size),
                slot_size: None,
                in_text: false,
                aliased_text: false,
            })
    }

    fn contains_extern(&self, name: &str) -> bool {
        let (stripped, _) = strip_verbatim_prefix(name);
        self.lookup(name).is_some()
            || self.info.plt_addrs.contains_key(stripped)
            || self.info.got_addrs.contains_key(stripped)
    }

    fn present_indices(&self, names: &[&[u8]]) -> FxHashSet<usize> {
        let mut out = FxHashSet::default();
        for (idx, &raw) in names.iter().enumerate() {
            let in_defs = if let Some(ref symidx) = self.symidx {
                symidx.lookup(raw).is_some_and(|e| !e.ambiguous())
            } else {
                std::str::from_utf8(raw).is_ok_and(|name| {
                    !self.info.ambiguous_syms.contains(name)
                        && self.info.sym_addrs.contains_key(name)
                })
            };
            let in_dyn = std::str::from_utf8(raw).is_ok_and(|name| {
                self.info.plt_addrs.contains_key(name) || self.info.got_addrs.contains_key(name)
            });
            if in_defs || in_dyn {
                out.insert(idx);
            }
        }
        out
    }
}

impl PeIndex {
    fn open(binary_bytes: &[u8], binary_path: Option<&Path>, symidx_path: Option<&Path>) -> Result<Self, PatchError> {
        let (arch, image_base, is_dll, has_slack_segment, slack_capacity, exports, iat_imports) =
            match PeInfo::parse(binary_bytes) {
                Ok(pe) => {
                    let wztxt = pe.find_section(&WZTXT_NAME);
                    let has_slack = wztxt.is_some();
                    let slack_cap = wztxt.map_or(0, |s| s.size_of_raw_data as usize);
                    let exports = parse_pe_exports_from_bytes(&pe, binary_bytes);
                    let iat_imports = parse_pe_iat_from_bytes(&pe, binary_bytes);
                    (
                        Arch::X86_64,
                        pe.image_base,
                        pe.is_dll(),
                        has_slack,
                        slack_cap,
                        exports,
                        iat_imports,
                    )
                }
                Err(_) => {
                    let parsed = parse_pe_any_for_symbols(binary_bytes)?;
                    (
                        parsed.arch,
                        parsed.image_base,
                        parsed.is_dll,
                        parsed.has_slack_segment,
                        parsed.slack_capacity,
                        parsed.exports,
                        parsed.iat_imports,
                    )
                }
            };

        let symidx = symidx_path
            .and_then(PeBaseBinarySymbols::open)
            .or_else(|| {
                let p = binary_path?;
                let candidate = p.with_extension("prepared.symidx");
                PeBaseBinarySymbols::open(&candidate).or_else(|| {
                    let alt = PathBuf::from(format!("{}.symidx", p.display()));
                    PeBaseBinarySymbols::open(&alt)
                })
            });

        Ok(Self {
            arch,
            image_base,
            is_dll,
            has_slack_segment,
            slack_capacity,
            symidx,
            exports,
            iat_imports,
        })
    }

    fn lookup_with_provenance(&self, name: &str, obj_stem: Option<&str>) -> Option<SymbolRecord> {
        let (stripped, _) = strip_verbatim_prefix(name);
        if let Some(ref symidx) = self.symidx
            && let Some(raw) = symidx.lookup_raw_with_provenance(stripped, obj_stem)
        {
            if raw.ambiguous() {
                return None;
            }
            let in_text = raw.in_text();
            return Some(SymbolRecord {
                address: self.image_base.wrapping_add(raw.rva as u64),
                st_size: in_text.then_some(raw.slot_size as u64),
                slot_size: in_text.then_some(raw.slot_size as u64),
                in_text,
                aliased_text: raw.aliased_text(),
            });
        }
        if let Some(exp) = self.exports.lookup(stripped) {
            return Some(SymbolRecord {
                address: self.image_base.wrapping_add(exp.rva as u64),
                st_size: exp.in_text.then_some(exp.slot_size as u64),
                slot_size: exp.in_text.then_some(exp.slot_size as u64),
                in_text: exp.in_text,
                aliased_text: exp.aliased_text,
            });
        }
        let rva = self.iat_imports.lookup_any(stripped)?;
        Some(SymbolRecord {
            address: self.image_base.wrapping_add(rva as u64),
            st_size: None,
            slot_size: None,
            in_text: false,
            aliased_text: false,
        })
    }

    fn lookup(&self, name: &str) -> Option<SymbolRecord> {
        self.lookup_with_provenance(name, None)
    }

    fn present_indices(&self, names: &[&[u8]]) -> FxHashSet<usize> {
        let mut out = self
            .symidx
            .as_ref()
            .map_or_else(FxHashSet::default, |s| s.present_indices(names));
        for (idx, &raw) in names.iter().enumerate() {
            if self.exports.contains_bytes(raw) || self.iat_imports.contains_bytes(raw) {
                out.insert(idx);
            }
        }
        out
    }
}

impl BaseBinarySymbols {
    /// Opens an existing linked Mach-O 64, ELF64, or PE32+ executable and
    /// inspects its symbols and slack segment metadata.
    ///
    /// Automatically uses a sibling `.prepared.symidx` sidecar when present.
    pub fn open(path: &Path) -> Result<Self, PatchError> {
        let auto_symidx = path.with_extension("prepared.symidx");
        let symidx_opt = auto_symidx.is_file().then_some(auto_symidx.as_path());
        Self::open_with_symidx(path, symidx_opt)
    }

    /// Opens an executable with an optional explicit symbol-index sidecar path.
    pub fn open_with_symidx(
        binary_path: &Path,
        symidx_path: Option<&Path>,
    ) -> Result<Self, PatchError> {
        let header = {
            let mut f = fs::File::open(binary_path)
                .map_err(|e| PatchError::io(format!("open {}", binary_path.display()), e))?;
            use std::io::Read as _;
            let mut magic = [0u8; 4];
            f.read_exact(&mut magic)
                .map_err(|e| PatchError::io(format!("read magic {}", binary_path.display()), e))?;
            magic
        };

        if header == macho::MH_MAGIC_64.to_le_bytes() {
            #[cfg(unix)]
            let backing = BinaryBacking::Mmap(
                MmapRo::open(binary_path).map_err(PatchError::format)?,
            );
            #[cfg(not(unix))]
            let backing = BinaryBacking::Owned(
                fs::read(binary_path)
                    .map_err(|e| PatchError::io(format!("read {}", binary_path.display()), e))?,
            );
            return Ok(Self {
                inner: BaseInner::MachO(MachOIndex::from_backing(backing, symidx_path)?),
            });
        }
        if &header == b"\x7fELF" {
            #[cfg(unix)]
            let mmap = MmapRo::open(binary_path).map_err(PatchError::format)?;
            #[cfg(unix)]
            let bytes = mmap.as_slice();
            #[cfg(not(unix))]
            let owned = fs::read(binary_path)
                .map_err(|e| PatchError::io(format!("read {}", binary_path.display()), e))?;
            #[cfg(not(unix))]
            let bytes = owned.as_slice();
            return Ok(Self {
                inner: BaseInner::Elf(ElfIndex::from_bytes_with_symidx(
                    bytes,
                    Some(binary_path),
                    symidx_path,
                )?),
            });
        }
        if &header[0..2] == b"MZ" {
            let bytes = fs::read(binary_path)
                .map_err(|e| PatchError::io(format!("read {}", binary_path.display()), e))?;
            return Ok(Self {
                inner: BaseInner::Pe(PeIndex::open(&bytes, Some(binary_path), symidx_path)?),
            });
        }
        Err(PatchError::unsupported_target(format!(
            "unrecognized binary header {header:?} in {}",
            binary_path.display()
        )))
    }

    /// Parses an in-memory Mach-O 64, ELF64, or PE32+ binary image.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, PatchError> {
        if bytes.len() < 4 {
            return Err(PatchError::format("binary shorter than 4 bytes"));
        }
        let magic: [u8; 4] = bytes[0..4].try_into().unwrap();
        if magic == macho::MH_MAGIC_64.to_le_bytes() {
            return Ok(Self {
                inner: BaseInner::MachO(MachOIndex::from_backing(
                    BinaryBacking::Owned(bytes),
                    None,
                )?),
            });
        }
        if &magic == b"\x7fELF" {
            return Ok(Self {
                inner: BaseInner::Elf(ElfIndex::from_bytes_with_symidx(&bytes, None, None)?),
            });
        }
        if &magic[0..2] == b"MZ" {
            return Ok(Self {
                inner: BaseInner::Pe(PeIndex::open(&bytes, None, None)?),
            });
        }
        Err(PatchError::unsupported_target(format!(
            "unrecognized binary header {magic:?}"
        )))
    }

    /// Native object container format of this base binary.
    pub fn format(&self) -> ObjectFormat {
        match &self.inner {
            BaseInner::MachO(_) => ObjectFormat::MachO,
            BaseInner::Elf(_) => ObjectFormat::Elf,
            BaseInner::Pe(_) => ObjectFormat::Coff,
        }
    }

    /// CPU architecture of this base binary.
    pub fn arch(&self) -> Arch {
        match &self.inner {
            BaseInner::MachO(m) => m.arch,
            BaseInner::Elf(e) => e.arch,
            BaseInner::Pe(p) => p.arch,
        }
    }

    /// Minimum entry trampoline byte size for this binary's architecture
    /// (`4` bytes for ARM64 `B imm26`; `5` bytes for x86-64 `JMP rel32`).
    pub fn min_trampoline_bytes(&self) -> usize {
        match self.arch() {
            Arch::AArch64 => 4,
            Arch::X86_64 => 5,
            Arch::Wasm32 => 0,
        }
    }

    /// Whether the base binary has a prepared executable slack segment
    /// (`__WHIZZLER_P`, `.wz.patch`, or `.wztxt`).
    pub fn has_slack_segment(&self) -> bool {
        match &self.inner {
            BaseInner::MachO(m) => m.has_slack_segment,
            BaseInner::Elf(e) => e.info.wz_patch_section().is_some(),
            BaseInner::Pe(p) => p.has_slack_segment,
        }
    }

    /// Byte capacity of the prepared executable slack segment (`0` if absent).
    pub fn slack_capacity(&self) -> usize {
        match &self.inner {
            BaseInner::MachO(m) => m.slack_capacity,
            BaseInner::Elf(e) => e
                .info
                .wz_patch_section()
                .map_or(0, |s| s.sh_size as usize),
            BaseInner::Pe(p) => p.slack_capacity,
        }
    }

    fn lookup_record(&self, name: &str) -> Option<SymbolRecord> {
        match &self.inner {
            BaseInner::MachO(m) => m.lookup(name),
            BaseInner::Elf(e) => e.lookup(name),
            BaseInner::Pe(p) => p.lookup(name),
        }
    }

    /// Returns `true` if `name` is defined in the base binary.
    pub fn contains(&self, name: &str) -> bool {
        self.lookup_record(name).is_some()
    }

    /// Returns `true` if `name` can be resolved as an external relocation target
    /// (defined symbol, PLT/Mach-O stub, or GOT slot).
    pub fn contains_extern(&self, name: &str) -> bool {
        match &self.inner {
            BaseInner::MachO(m) => m.contains_extern(name),
            BaseInner::Elf(e) => e.contains_extern(name),
            BaseInner::Pe(p) => p.lookup(name).is_some(),
        }
    }

    /// Returns `true` if the base binary is a PE32+ DLL (`IMAGE_FILE_DLL`).
    pub fn is_dll(&self) -> bool {
        matches!(&self.inner, BaseInner::Pe(p) if p.is_dll)
    }

    /// Returns the virtual address of `name` if defined in the base binary.
    pub fn address_of(&self, name: &str) -> Option<u64> {
        self.lookup_record(name).map(|r| r.address)
    }

    /// Returns the virtual address of `name`, using `/MAP` object-file provenance
    /// (`obj_provenance`, e.g. `"a.obj"` or `"lib:a.obj"`) to disambiguate duplicate
    /// static symbols in PE32+ binaries when available.
    pub fn address_of_with_provenance(&self, name: &str, obj_provenance: &str) -> Option<u64> {
        match &self.inner {
            BaseInner::Pe(p) => {
                let stem = normalize_obj_provenance_str(obj_provenance);
                p.lookup_with_provenance(name, stem.as_deref())
                    .map(|r| r.address)
            }
            _ => self.address_of(name),
        }
    }

    /// Returns the known symbol byte size of `name`, if available.
    pub fn size_of(&self, name: &str) -> Option<u64> {
        self.lookup_record(name).and_then(|r| r.st_size)
    }

    /// Returns the available executable text slot size for `name`, if `name`
    /// is defined in the executable text section.
    pub fn slot_size_of(&self, name: &str) -> Option<u64> {
        self.lookup_record(name).and_then(|r| r.slot_size)
    }

    /// Returns `true` if `name` is defined inside the executable text section.
    pub fn is_text_symbol(&self, name: &str) -> bool {
        self.lookup_record(name).is_some_and(|r| r.in_text)
    }

    /// Returns `true` if `name` shares its text entry address with another symbol.
    pub fn is_aliased_text(&self, name: &str) -> bool {
        self.lookup_record(name).is_some_and(|r| r.aliased_text)
    }

    /// Returns the subset of indices into `symbol_names` whose exact byte names
    /// are defined in this base binary.
    pub fn present_indices(&self, symbol_names: &[&[u8]]) -> FxHashSet<usize> {
        match &self.inner {
            BaseInner::MachO(m) => m.present_indices(symbol_names),
            BaseInner::Elf(e) => e.present_indices(symbol_names),
            BaseInner::Pe(p) => p.present_indices(symbol_names),
        }
    }
}

/// Validates whether every symbol in `dirty_symbols` and every external
/// relocation target in `required_externs` can be safely hot-patched against
/// `base`, enforcing a minimum trampoline slot size of `min_trampoline_bytes`
/// (`4` on ARM64; `5` or `14` wide-detour on x86-64).
pub fn verify_patchable_symbols(
    base: &BaseBinarySymbols,
    dirty_symbols: &[&str],
    required_externs: &[&str],
    min_trampoline_bytes: usize,
) -> SymbolVerifyReport {
    let has_slack_segment = base.has_slack_segment();
    let slack_capacity = base.slack_capacity();
    let min_trampoline = min_trampoline_bytes as u64;

    let mut present = Vec::new();
    let mut missing = Vec::new();
    let mut unpatchable = Vec::new();
    let mut unresolved_externs = Vec::new();

    for &sym in dirty_symbols {
        let Some(rec) = base.lookup_record(sym) else {
            missing.push(sym.to_string());
            continue;
        };
        if !rec.in_text {
            unpatchable.push((
                sym.to_string(),
                "not in executable text section".to_string(),
            ));
            continue;
        }
        if rec.aliased_text {
            unpatchable.push((sym.to_string(), "aliased entry address".to_string()));
            continue;
        }
        if let Some(slot_sz) = rec.slot_size
            && slot_sz < min_trampoline
        {
            unpatchable.push((
                sym.to_string(),
                format!("slot size {slot_sz}B < {min_trampoline}B minimum trampoline"),
            ));
            continue;
        }
        present.push(sym.to_string());
    }

    for &ext in required_externs {
        if !base.contains_extern(ext) {
            unresolved_externs.push(ext.to_string());
        }
    }

    SymbolVerifyReport {
        has_slack_segment,
        slack_capacity,
        present,
        missing,
        unpatchable,
        unresolved_externs,
    }
}

/// Parses a serialized `WJ1\0` JIT hotpatch bundle and validates all defined
/// functions, external relocation targets, minimum trampoline slot size
/// (`min_trampoline_bytes`), and aligned slack footprint against `base`.
///
/// Returns `Err(PatchError)` if `bundle` is malformed, or `Ok(report)` where
/// `report.is_patchable()` indicates whether patching can proceed safely.
pub fn verify_patchable_bundle(
    base: &BaseBinarySymbols,
    bundle: &[u8],
    min_trampoline_bytes: usize,
) -> Result<SymbolVerifyReport, PatchError> {
    let parsed = parse_jit_patch_bundle(bundle)?;

    let defined_names: Vec<&str> = parsed.functions.iter().map(|f| f.name).collect();
    let defined_set: FxHashSet<&str> = defined_names.iter().copied().collect();
    let required_externs: Vec<&str> = parsed
        .external_symbols
        .iter()
        .copied()
        .filter(|ext| !defined_set.contains(ext))
        .collect();

    let mut report =
        verify_patchable_symbols(base, &defined_names, &required_externs, min_trampoline_bytes);

    let footprint = parsed
        .aligned_footprint()
        .ok_or_else(|| PatchError::format("WJ1 bundle aligned footprint overflow"))?;
    if report.has_slack_segment && footprint > report.slack_capacity {
        report.unpatchable.push((
            "<bundle>".to_string(),
            format!(
                "bundle footprint ({footprint}B) exceeds slack capacity ({}B)",
                report.slack_capacity
            ),
        ));
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit_patch_bundle::{
        JitData, JitFunction, JitFunctionRelocation, JitRelocationKind, JitRelocationTarget,
        build_jit_patch_bundle,
    };
    use crate::x86_64_elf::{
        SyntheticElfSpec, build_synthetic_elf64, prepare_patchable_elf_base_with_sizes,
    };

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("wz-symverify-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn verify_patchable_symbols_reports_present_missing_unpatchable_externs_and_wide_detour() {
        let dir = temp_dir("elf-syms");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");

        let raw = build_synthetic_elf64(&SyntheticElfSpec {
            is_pie: true,
            pad_after_phdr: 0,
            text_bytes: &[0x90; 64],
            text_symbols: &[
                ("good_fn", 0, 16),
                ("tiny_fn", 16, 3),
                ("medium_fn", 20, 8),
                ("alias_a", 28, 16),
                ("alias_b", 28, 16),
            ],
            dynamic_imports: &["puts"],
            rodata_symbols: &[("CONST_DATA", b"abc\0")],
        });
        fs::write(&src, &raw).unwrap();

        // 1. Unprepared binary -> `has_slack_segment == false` -> `is_patchable() == false`.
        let unprep_base = BaseBinarySymbols::open(&src).unwrap();
        assert_eq!(unprep_base.format(), ObjectFormat::Elf);
        assert_eq!(unprep_base.arch(), Arch::X86_64);
        assert!(!unprep_base.has_slack_segment());
        assert_eq!(unprep_base.slack_capacity(), 0);
        let rep_unprep = verify_patchable_symbols(
            &unprep_base,
            &["good_fn"],
            &["puts"],
            unprep_base.min_trampoline_bytes(),
        );
        assert!(!rep_unprep.has_slack_segment);
        assert_eq!(rep_unprep.present, vec!["good_fn"]);
        assert!(rep_unprep.unresolved_externs.is_empty());
        assert!(!rep_unprep.is_patchable());

        // 2. Prepared binary -> `has_slack_segment == true`, exact capacity.
        assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x1000).unwrap());
        let base = BaseBinarySymbols::open(&prep).unwrap();
        assert!(base.has_slack_segment());
        assert_eq!(base.slack_capacity(), 0x4000);
        assert_eq!(base.address_of("good_fn"), Some(0x1000));
        assert_eq!(base.size_of("good_fn"), Some(16));
        assert!(base.contains_extern("puts"));
        assert!(!base.contains("puts")); // dynamic import is not a patchable local def

        // All valid dirty symbols + present static/dynamic externs -> patchable.
        let ok_rep = verify_patchable_symbols(
            &base,
            &["good_fn", "medium_fn"],
            &["puts", "CONST_DATA"],
            base.min_trampoline_bytes(),
        );
        assert!(ok_rep.is_patchable(), "got {ok_rep:?}");
        assert_eq!(ok_rep.present, vec!["good_fn", "medium_fn"]);
        assert!(ok_rep.missing.is_empty());
        assert!(ok_rep.unpatchable.is_empty());
        assert!(ok_rep.unresolved_externs.is_empty());

        // Missing required extern fails closed with `unresolved_externs` populated.
        let missing_ext = verify_patchable_symbols(
            &base,
            &["good_fn"],
            &["puts", "missing_extern_fn"],
            base.min_trampoline_bytes(),
        );
        assert!(!missing_ext.is_patchable());
        assert_eq!(missing_ext.present, vec!["good_fn"]);
        assert_eq!(missing_ext.unresolved_externs, vec!["missing_extern_fn"]);

        // Wide detour (`min_trampoline_bytes = 14`): 8-byte `medium_fn` fails while
        // 16-byte `good_fn` passes, recording `(symbol, reason)` in `unpatchable`.
        let wide = verify_patchable_symbols(&base, &["good_fn", "medium_fn"], &["puts"], 14);
        assert!(!wide.is_patchable());
        assert_eq!(wide.present, vec!["good_fn"]);
        assert_eq!(wide.unpatchable.len(), 1);
        assert_eq!(wide.unpatchable[0].0, "medium_fn");
        assert!(
            wide.unpatchable[0].1.contains("8B < 14B"),
            "unexpected reason: {}",
            wide.unpatchable[0].1
        );

        // Mixed valid, missing, undersized slot, aliased, non-text data symbol, and missing extern.
        let mixed = verify_patchable_symbols(
            &base,
            &["good_fn", "no_such_fn", "tiny_fn", "alias_a", "CONST_DATA"],
            &["puts", "ghost_ext"],
            base.min_trampoline_bytes(),
        );
        assert!(!mixed.is_patchable());
        assert_eq!(mixed.present, vec!["good_fn"]);
        assert_eq!(mixed.missing, vec!["no_such_fn"]);
        assert_eq!(mixed.unresolved_externs, vec!["ghost_ext"]);
        assert_eq!(mixed.unpatchable.len(), 3);
        assert_eq!(mixed.unpatchable[0].0, "tiny_fn");
        assert!(mixed.unpatchable[0].1.contains("3B < 5B"));
        assert_eq!(mixed.unpatchable[1].0, "alias_a");
        assert!(mixed.unpatchable[1].1.contains("aliased"));
        assert_eq!(mixed.unpatchable[2].0, "CONST_DATA");
        assert!(mixed.unpatchable[2].1.contains("text"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_patchable_bundle_checks_symbols_externs_trampoline_slack_and_malformed_input() {
        let dir = temp_dir("elf-bundle");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");

        let raw = build_synthetic_elf64(&SyntheticElfSpec {
            is_pie: true,
            pad_after_phdr: 0,
            text_bytes: &[0x90; 48],
            text_symbols: &[("compute", 0, 16), ("helper", 16, 8), ("tail_fn", 24, 16)],
            dynamic_imports: &["puts"],
            rodata_symbols: &[("TABLE", b"01234567")],
        });
        fs::write(&src, &raw).unwrap();
        assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x1000, 0x1000).unwrap());

        let base = BaseBinarySymbols::open(&prep).unwrap();
        let unprep = BaseBinarySymbols::open(&src).unwrap();

        // 1. Valid bundle referencing base defined `helper`, dynamic `puts`, and local data.
        let valid_bundle = build_jit_patch_bundle(
            &[JitFunction {
                name: "compute",
                exported: true,
                code: &[0xE8, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0xC3],
                relocations: vec![
                    JitFunctionRelocation {
                        offset: 1,
                        kind: JitRelocationKind::X86_64Plt32,
                        target: JitRelocationTarget::External("puts"),
                        addend: -4,
                    },
                    JitFunctionRelocation {
                        offset: 6,
                        kind: JitRelocationKind::X86_64Plt32,
                        target: JitRelocationTarget::External("helper"),
                        addend: -4,
                    },
                ],
            }],
            &[JitData {
                alignment: 16,
                bytes: b"hello-world\0",
                relocations: vec![],
            }],
        );
        let rep =
            verify_patchable_bundle(&base, &valid_bundle, base.min_trampoline_bytes()).unwrap();
        assert!(rep.is_patchable(), "expected patchable, got {rep:?}");
        assert_eq!(rep.present, vec!["compute"]);
        assert!(rep.unresolved_externs.is_empty());

        // Wide detour (`min_trampoline_bytes = 14`) accepts 16B `compute` and rejects 8B `helper`.
        let rep_wide_ok = verify_patchable_bundle(&base, &valid_bundle, 14).unwrap();
        assert!(rep_wide_ok.is_patchable(), "got {rep_wide_ok:?}");

        let helper_bundle = build_jit_patch_bundle(
            &[JitFunction {
                name: "helper",
                exported: true,
                code: &[0xC3],
                relocations: vec![],
            }],
            &[],
        );
        assert!(verify_patchable_bundle(&base, &helper_bundle, 5).unwrap().is_patchable());
        let rep_wide_short = verify_patchable_bundle(&base, &helper_bundle, 14).unwrap();
        assert!(!rep_wide_short.is_patchable());
        assert_eq!(rep_wide_short.unpatchable.len(), 1);
        assert_eq!(rep_wide_short.unpatchable[0].0, "helper");
        assert!(rep_wide_short.unpatchable[0].1.contains("8B < 14B"));

        // Same valid bundle against unprepared base -> not patchable (missing slack segment).
        let rep_unprep =
            verify_patchable_bundle(&unprep, &valid_bundle, unprep.min_trampoline_bytes()).unwrap();
        assert!(!rep_unprep.is_patchable());
        assert!(!rep_unprep.has_slack_segment);

        // 2. Unresolved external relocation target -> fails closed.
        let unresolved_bundle = build_jit_patch_bundle(
            &[JitFunction {
                name: "compute",
                exported: true,
                code: &[0xE8, 0, 0, 0, 0, 0xC3],
                relocations: vec![JitFunctionRelocation {
                    offset: 1,
                    kind: JitRelocationKind::X86_64Plt32,
                    target: JitRelocationTarget::External("nonexistent_extern"),
                    addend: -4,
                }],
            }],
            &[],
        );
        let rep_ext =
            verify_patchable_bundle(&base, &unresolved_bundle, base.min_trampoline_bytes())
                .unwrap();
        assert!(!rep_ext.is_patchable());
        assert_eq!(rep_ext.unresolved_externs, vec!["nonexistent_extern"]);

        // 3. Missing defined function -> fails closed.
        let missing_fn_bundle = build_jit_patch_bundle(
            &[JitFunction {
                name: "brand_new_fn",
                exported: true,
                code: &[0xC3],
                relocations: vec![],
            }],
            &[],
        );
        let rep_miss =
            verify_patchable_bundle(&base, &missing_fn_bundle, base.min_trampoline_bytes())
                .unwrap();
        assert!(!rep_miss.is_patchable());
        assert_eq!(rep_miss.missing, vec!["brand_new_fn"]);

        // 4. Oversized bundle exceeding 4 KiB slack capacity -> unpatchable.
        let huge_code = vec![0x90u8; 0x1500];
        let huge_bundle = build_jit_patch_bundle(
            &[JitFunction {
                name: "compute",
                exported: true,
                code: &huge_code,
                relocations: vec![],
            }],
            &[],
        );
        let rep_huge =
            verify_patchable_bundle(&base, &huge_bundle, base.min_trampoline_bytes()).unwrap();
        assert!(!rep_huge.is_patchable());
        assert!(
            rep_huge
                .unpatchable
                .iter()
                .any(|(sym, reason)| sym == "<bundle>" && reason.contains("exceeds slack capacity"))
        );

        // 5. Malformed bundle -> returns `Err(PatchError::Format(_))`.
        assert!(matches!(
            verify_patchable_bundle(&base, b"NOT_WJ1", 5),
            Err(PatchError::Format(_))
        ));
        assert!(matches!(
            verify_patchable_bundle(&base, &valid_bundle[..valid_bundle.len() - 3], 5),
            Err(PatchError::Format(_))
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_patchable_symbols_on_prepared_pe32_plus() {
        let dir = temp_dir("pe64");
        let src = dir.join("app.prev");
        let map = dir.join("app.map");
        let prep = dir.join("app.prev.prepared");

        fs::write(&src, crate::x86_64_pe::make_synthetic_pe64(&[0x90; 48])).unwrap();
        fs::write(
            &map,
            " Preferred load address is 0000000140000000\n\
             Address         Publics by Value              Rva+Base               Lib:Object\n\
             0001:00000000       target_fn                  0000000140001000 f   app.obj\n\
             0001:00000010       tiny_fn                    0000000140001010 f   app.obj\n\
             0001:00000013       callee_fn                  0000000140001013 f   app.obj\n",
        )
        .unwrap();
        assert!(crate::x86_64_pe::prepare_patchable_pe_base(&src, &map, &prep).unwrap());

        let base = BaseBinarySymbols::open(&prep).unwrap();
        assert_eq!(base.format(), ObjectFormat::Coff);
        assert_eq!(base.arch(), Arch::X86_64);
        assert!(base.has_slack_segment());
        assert_eq!(base.slack_capacity(), crate::x86_64_pe::PE_PATCH_TEXT_SIZE);
        assert_eq!(base.address_of("target_fn"), Some(0x1_4000_1000));

        let ok = verify_patchable_symbols(
            &base,
            &["target_fn", "callee_fn"],
            &[],
            base.min_trampoline_bytes(),
        );
        assert!(ok.is_patchable(), "got {ok:?}");

        let bad = verify_patchable_symbols(
            &base,
            &["target_fn", "tiny_fn", "ghost_fn"],
            &[],
            base.min_trampoline_bytes(),
        );
        assert!(!bad.is_patchable());
        assert_eq!(bad.present, vec!["target_fn"]);
        assert_eq!(bad.missing, vec!["ghost_fn"]);
        assert_eq!(bad.unpatchable.len(), 1);
        assert_eq!(bad.unpatchable[0].0, "tiny_fn");
        assert!(bad.unpatchable[0].1.contains("3B < 5B"));

        let _ = fs::remove_dir_all(&dir);
    }

    fn build_synthetic_prepared_arm64_macho(text_syms: &[(&str, u64)]) -> Vec<u8> {
        let mut strtab = vec![0u8];
        let mut symtab = Vec::new();
        for &(name, addr) in text_syms {
            let n_strx = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            symtab.extend_from_slice(&n_strx.to_le_bytes());
            symtab.push(macho::N_SECT | macho::N_EXT); // n_type
            symtab.push(1); // n_sect = __TEXT,__text
            symtab.extend_from_slice(&0u16.to_le_bytes()); // n_desc
            symtab.extend_from_slice(&addr.to_le_bytes()); // n_value
        }

        let text_cmd_size = 72u32 + 80u32;
        let patch_cmd_size = 72u32;
        let symtab_cmd_size = 24u32;
        let sizeofcmds = text_cmd_size + patch_cmd_size + symtab_cmd_size;

        let symoff = 0x6000u32;
        let stroff = symoff + (symtab.len() as u32);
        let total_len = (stroff as usize) + strtab.len();
        let mut buf = vec![0u8; total_len];

        // mach_header_64
        buf[0..4].copy_from_slice(&macho::MH_MAGIC_64.to_le_bytes());
        buf[4..8].copy_from_slice(&macho::CPU_TYPE_ARM64.to_le_bytes());
        buf[12..16].copy_from_slice(&macho::MH_EXECUTE.to_le_bytes());
        buf[16..20].copy_from_slice(&3u32.to_le_bytes()); // ncmds
        buf[20..24].copy_from_slice(&sizeofcmds.to_le_bytes());

        // LC_SEGMENT_64 __TEXT + __text section
        let mut pos = 32usize;
        buf[pos..pos + 4].copy_from_slice(&macho::LC_SEGMENT_64.to_le_bytes());
        buf[pos + 4..pos + 8].copy_from_slice(&text_cmd_size.to_le_bytes());
        buf[pos + 8..pos + 14].copy_from_slice(b"__TEXT");
        buf[pos + 24..pos + 32].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
        buf[pos + 32..pos + 40].copy_from_slice(&0x2000u64.to_le_bytes());
        buf[pos + 40..pos + 48].copy_from_slice(&0u64.to_le_bytes());
        buf[pos + 48..pos + 56].copy_from_slice(&0x2000u64.to_le_bytes());
        buf[pos + 64..pos + 68].copy_from_slice(&1u32.to_le_bytes()); // nsects
        let spos = pos + 72;
        buf[spos..spos + 6].copy_from_slice(b"__text");
        buf[spos + 16..spos + 22].copy_from_slice(b"__TEXT");
        buf[spos + 32..spos + 40].copy_from_slice(&0x1_0000_1000u64.to_le_bytes());
        buf[spos + 40..spos + 48].copy_from_slice(&0x100u64.to_le_bytes());
        buf[spos + 48..spos + 52].copy_from_slice(&0x1000u32.to_le_bytes());
        pos += text_cmd_size as usize;

        // LC_SEGMENT_64 __WHIZZLER_P
        buf[pos..pos + 4].copy_from_slice(&macho::LC_SEGMENT_64.to_le_bytes());
        buf[pos + 4..pos + 8].copy_from_slice(&patch_cmd_size.to_le_bytes());
        buf[pos + 8..pos + 20].copy_from_slice(b"__WHIZZLER_P");
        buf[pos + 24..pos + 32].copy_from_slice(&0x1_0000_2000u64.to_le_bytes());
        buf[pos + 32..pos + 40].copy_from_slice(&0x4000u64.to_le_bytes());
        buf[pos + 40..pos + 48].copy_from_slice(&0x2000u64.to_le_bytes());
        buf[pos + 48..pos + 56].copy_from_slice(&0x4000u64.to_le_bytes());
        pos += patch_cmd_size as usize;

        // LC_SYMTAB
        buf[pos..pos + 4].copy_from_slice(&macho::LC_SYMTAB.to_le_bytes());
        buf[pos + 4..pos + 8].copy_from_slice(&symtab_cmd_size.to_le_bytes());
        buf[pos + 8..pos + 12].copy_from_slice(&symoff.to_le_bytes());
        buf[pos + 12..pos + 16].copy_from_slice(&(text_syms.len() as u32).to_le_bytes());
        buf[pos + 16..pos + 20].copy_from_slice(&stroff.to_le_bytes());
        buf[pos + 20..pos + 24].copy_from_slice(&(strtab.len() as u32).to_le_bytes());

        buf[symoff as usize..symoff as usize + symtab.len()].copy_from_slice(&symtab);
        buf[stroff as usize..stroff as usize + strtab.len()].copy_from_slice(&strtab);
        buf
    }

    #[test]
    fn prepared_macho_symidx_detects_aliased_text_symbols_and_fails_closed() {
        let dir = temp_dir("macho-alias-synth");
        let prep = dir.join("app.prepared");
        let symidx = prep.with_extension("prepared.symidx");

        let macho_bytes = build_synthetic_prepared_arm64_macho(&[
            ("_unique_fn", 0x1_0000_1000),
            ("_alias_a", 0x1_0000_1020),
            ("_alias_b", 0x1_0000_1020),
            ("_dup_same_name", 0x1_0000_1040),
            ("_dup_same_name", 0x1_0000_1040),
        ]);
        fs::write(&prep, &macho_bytes).unwrap();
        crate::arm64_macho::write_symbol_index_for_binary(
            &macho_bytes,
            macho_bytes.len() as u64,
            &symidx,
        )
        .unwrap();
        assert!(symidx.is_file());

        let base = BaseBinarySymbols::open(&prep).unwrap();
        #[cfg(unix)]
        assert!(
            matches!(base.inner, BaseInner::MachO(ref m) if m.idx_mmap.is_some()),
            "expected prepared Mach-O to use mmap WZSYMIDX sidecar"
        );
        assert!(base.has_slack_segment());
        assert!(!base.is_aliased_text("unique_fn"));
        assert!(!base.is_aliased_text("dup_same_name"));
        assert!(base.is_aliased_text("alias_a"));
        assert!(base.is_aliased_text("alias_b"));

        let rep = verify_patchable_symbols(
            &base,
            &["unique_fn", "dup_same_name", "alias_a"],
            &[],
            base.min_trampoline_bytes(),
        );
        assert!(!rep.is_patchable(), "aliased symbol must fail closed: {rep:?}");
        assert_eq!(rep.present, vec!["unique_fn", "dup_same_name"]);
        assert_eq!(rep.unpatchable.len(), 1);
        assert_eq!(rep.unpatchable[0].0, "alias_a");
        assert!(rep.unpatchable[0].1.contains("aliased"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn verify_patchable_symbols_and_bundle_on_real_arm64_macho() {
        use std::process::Command;

        let dir = temp_dir("macho-arm64");
        let main_c = dir.join("main.c");
        let bin = dir.join("app");
        let prep = dir.join("app.prepared");
        fs::write(
            &main_c,
            concat!(
                "#include <stdio.h>\n",
                "__attribute__((noinline)) int compute(int x) { puts(\"hi\"); return x + 1; }\n",
                "__asm__(\n",
                "  \".text\\n\"\n",
                "  \".p2align 2\\n\"\n",
                "  \".globl _alias_a\\n\"\n",
                "  \".globl _alias_b\\n\"\n",
                "  \"_alias_a:\\n\"\n",
                "  \"_alias_b:\\n\"\n",
                "  \"  mov w0, #42\\n\"\n",
                "  \"  ret\\n\"\n",
                ");\n",
                "extern int alias_a(void);\n",
                "extern int alias_b(void);\n",
                "int main(void) { return compute(5) - 6 + alias_a() - alias_b(); }\n",
            ),
        )
        .unwrap();
        let status = Command::new("cc")
            .args(["-O0", "-Wl,-headerpad,0x200"])
            .arg(&main_c)
            .arg("-o")
            .arg(&bin)
            .status()
            .unwrap();
        assert!(status.success());

        let unprep = BaseBinarySymbols::open(&bin).unwrap();
        assert_eq!(unprep.format(), ObjectFormat::MachO);
        assert_eq!(unprep.arch(), Arch::AArch64);
        assert!(!unprep.has_slack_segment());
        assert!(unprep.contains("compute"));
        assert!(unprep.contains("_compute"));
        assert!(unprep.contains_extern("puts"));
        assert!(unprep.is_aliased_text("alias_a"));
        assert!(unprep.is_aliased_text("alias_b"));

        assert!(crate::arm64_macho::prepare_patchable_base(&bin, &prep).unwrap());
        let base = BaseBinarySymbols::open(&prep).unwrap();
        assert!(
            matches!(base.inner, BaseInner::MachO(ref m) if m.idx_mmap.is_some()),
            "expected prepared ARM64 Mach-O to use WZSYMIDX sidecar"
        );
        assert!(base.has_slack_segment());
        assert!(base.slack_capacity() >= crate::arm64_macho::PREPARED_PATCH_SEG_SIZE);
        assert!(!base.is_aliased_text("compute"));
        assert!(base.is_aliased_text("alias_a"));
        assert!(base.is_aliased_text("alias_b"));

        // Aliased symbol on prepared Mach-O must fail closed.
        let alias_rep = verify_patchable_symbols(
            &base,
            &["compute", "alias_a"],
            &["puts"],
            base.min_trampoline_bytes(),
        );
        assert!(!alias_rep.is_patchable(), "got {alias_rep:?}");
        assert_eq!(alias_rep.present, vec!["compute"]);
        assert_eq!(alias_rep.unpatchable.len(), 1);
        assert_eq!(alias_rep.unpatchable[0].0, "alias_a");
        assert!(alias_rep.unpatchable[0].1.contains("aliased"));

        let bundle = build_jit_patch_bundle(
            &[JitFunction {
                name: "compute",
                exported: true,
                code: &[0x00, 0x00, 0x00, 0x94, 0xC0, 0x03, 0x5F, 0xD6],
                relocations: vec![JitFunctionRelocation {
                    offset: 0,
                    kind: JitRelocationKind::Arm64Call26,
                    target: JitRelocationTarget::External("puts"),
                    addend: 0,
                }],
            }],
            &[],
        );
        let rep = verify_patchable_bundle(&base, &bundle, base.min_trampoline_bytes()).unwrap();
        assert!(rep.is_patchable(), "got {rep:?}");
        assert_eq!(rep.present, vec!["compute"]);

        let _ = fs::remove_dir_all(&dir);
    }
}
