//! Extended Linux ELF64 x86-64 delta patcher helpers:
//! - Extended section headers (`SHN_XINDEX`) & `SHT_SYMTAB_SHNDX` parsing
//! - Dynamic `sh_entsize` PLT stride parsing (`.plt`, `.plt.sec`, `.plt.got`)
//! - `WZELFSY1` sorted-hash symbol index builder and O(K log N) sidecar / `.wz.symidx` reader
//! - Multi-object ELF `SHT_GROUP` (`GRP_COMDAT`) & `STB_WEAK` deduplication
//! - PIE (`ET_DYN`) `PT_DYNAMIC` `DT_RELA` / `DT_RELASZ` / `DT_RELACOUNT` updates with
//!   `R_X86_64_RELATIVE` entries and PIE wide indirect trampolines
//! - `GOTPCRELX` / `REX_GOTPCRELX` relaxation (`MOV`, `CALL`, `JMP`, `CMP`/ALU)
//! - Base ELF `PT_TLS` / `STT_TLS` / `.rela.dyn` TLS metadata parser and x86-64 TLS relocation
//!   resolver (`TPOFF32`, `GOTTPOFF`, `TLSGD` GD->LE, `TLSLD` LD->LE, `DTPOFF32`, `DTPOFF64`)
//! - On-demand & prepared ELF64 `.wz.patch` / `.wz.data` `PT_LOAD` segment insertion

use std::fs;
use std::path::{Path, PathBuf};

use object::read::elf::ElfFile64;
use object::{
    Endianness, Object as _, ObjectComdat as _, ObjectSymbol as _, SectionIndex, SymbolIndex,
    SymbolKind, elf,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::arm64_macho::fnv1a_64;
use crate::x86_64_elf::{
    ELF_PAGE_SIZE, ELF_SYM_FLAG_ALIASED_TEXT, ELF_SYM_FLAG_AMBIGUOUS, ELF_SYM_FLAG_IN_TEXT,
    ELF_SYMIDX_ENTRY_LEN, ELF_SYMIDX_HEADER_LEN, ELF_SYMIDX_MAGIC, ELF64_EHDR_SIZE,
    ELF64_PHDR_SIZE, ELF64_RELA_SIZE, ELF64_SHDR_SIZE, ELF64_SYM_SIZE, Elf64Info, ElfPhdr, ElfShdr,
    ElfTextSlot, WZ_DATA_SECTION, WZ_PATCH_SECTION, WZ_SYMIDX_SECTION, align_up_u64,
    align_up_usize, cstr_at, encode_indirect_rip_stub, encode_wide_absolute_stub,
    encode_x86_64_trampoline_with_mode, read_le_u16, read_le_u32, read_le_u64, write_le_u16,
    write_le_u64,
};

const PT_DYNAMIC: u32 = 2;
const PT_INTERP: u32 = 3;
const PT_TLS: u32 = 7;
const DT_NULL: u64 = 0;
const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_RELAENT: u64 = 9;
const DT_RELACOUNT: u64 = 0x6fff_fff9;
const R_X86_64_RELATIVE: u32 = 8;
const R_X86_64_DTPMOD64: u32 = 16;
const R_X86_64_DTPOFF64: u32 = 17;
const R_X86_64_TPOFF64: u32 = 18;

pub(crate) type ElfGotPltMaps = (FxHashMap<String, u64>, FxHashMap<String, u64>);

// ---------------------------------------------------------------------------
// Extended Section Headers (`SHN_XINDEX`) & `SHT_SYMTAB_SHNDX` Helpers
// ---------------------------------------------------------------------------

/// Parse ELF64 section headers and `.shstrtab` index, handling `e_shnum == 0`
/// (`shdr[0].sh_size`) and `e_shstrndx == SHN_XINDEX` (`shdr[0].sh_link`).
pub(crate) fn parse_elf64_shdrs_and_shstrndx(buf: &[u8]) -> Result<(Vec<ElfShdr>, usize), String> {
    let e_shoff = read_le_u64(buf, 40)?;
    let e_shentsize = read_le_u16(buf, 58)? as usize;
    let e_shnum_raw = read_le_u16(buf, 60)?;
    let e_shstrndx_raw = read_le_u16(buf, 62)?;

    if e_shoff == 0 || e_shentsize != ELF64_SHDR_SIZE {
        return Err("ELF64 missing or non-standard section headers".into());
    }
    let shoff_usize = usize::try_from(e_shoff)
        .map_err(|_| "ELF64 e_shoff overflows usize".to_string())?;
    if shoff_usize.checked_add(ELF64_SHDR_SIZE).is_none_or(|e| e > buf.len()) {
        return Err("ELF64 section header 0 out of bounds".into());
    }
    let shdr0 = ElfShdr::parse(buf, shoff_usize)?;
    let shnum: usize = if e_shnum_raw == 0 {
        usize::try_from(shdr0.sh_size)
            .map_err(|_| "ELF64 extended shdr[0].sh_size overflows usize".to_string())?
    } else {
        e_shnum_raw as usize
    };
    if shnum == 0 {
        return Err("ELF64 missing section headers (shnum == 0)".into());
    }
    let shstrndx: usize = if e_shstrndx_raw == elf::SHN_XINDEX {
        shdr0.sh_link as usize
    } else {
        e_shstrndx_raw as usize
    };
    let sh_table_bytes = shnum
        .checked_mul(ELF64_SHDR_SIZE)
        .ok_or_else(|| "ELF64 section header table size overflow".to_string())?;
    let sh_end = shoff_usize
        .checked_add(sh_table_bytes)
        .ok_or_else(|| "ELF64 section header table overflow".to_string())?;
    if sh_end > buf.len() {
        return Err("ELF64 section header table out of bounds".into());
    }
    if shstrndx >= shnum {
        return Err("ELF64 invalid e_shstrndx".into());
    }

    let mut shdrs = Vec::with_capacity(shnum);
    shdrs.push(shdr0);
    for i in 1..shnum {
        shdrs.push(ElfShdr::parse(buf, shoff_usize + i * ELF64_SHDR_SIZE)?);
    }

    let shstr_off = usize::try_from(shdrs[shstrndx].sh_offset)
        .map_err(|_| "ELF64 .shstrtab offset overflows usize".to_string())?;
    let shstr_size = usize::try_from(shdrs[shstrndx].sh_size)
        .map_err(|_| "ELF64 .shstrtab size overflows usize".to_string())?;
    if shstr_off.checked_add(shstr_size).is_none_or(|e| e > buf.len()) {
        return Err("ELF64 .shstrtab out of bounds".into());
    }
    let shstr_slice = &buf[shstr_off..shstr_off + shstr_size];
    for sh in &mut shdrs {
        if (sh.sh_name as usize) < shstr_slice.len() {
            sh.name = cstr_at(shstr_slice, sh.sh_name as usize).to_string();
        }
    }
    Ok((shdrs, shstrndx))
}

/// Locate an optional `SHT_SYMTAB_SHNDX` extended section-index table linked to
/// symbol table section `symtab_idx`.
pub(crate) fn find_symtab_shndx_table<'a>(
    buf: &'a [u8],
    shdrs: &[ElfShdr],
    symtab_idx: usize,
) -> Result<Option<&'a [u8]>, String> {
    let Some(sh) = shdrs
        .iter()
        .find(|s| s.sh_type == elf::SHT_SYMTAB_SHNDX && (s.sh_link as usize) == symtab_idx)
    else {
        return Ok(None);
    };
    let off = usize::try_from(sh.sh_offset)
        .map_err(|_| "SHT_SYMTAB_SHNDX offset overflows usize".to_string())?;
    let sz = usize::try_from(sh.sh_size)
        .map_err(|_| "SHT_SYMTAB_SHNDX size overflows usize".to_string())?;
    let end = off
        .checked_add(sz)
        .ok_or_else(|| "SHT_SYMTAB_SHNDX end overflow".to_string())?;
    if end > buf.len() {
        return Err("SHT_SYMTAB_SHNDX exceeds ELF binary bounds".into());
    }
    Ok(Some(&buf[off..end]))
}

/// Resolve a symbol's 16-bit `st_shndx`, consulting `SHT_SYMTAB_SHNDX` when
/// `raw_shndx == SHN_XINDEX`.
pub(crate) fn resolve_sym_shndx(
    raw_shndx: u16,
    sym_idx: usize,
    shndx_table: Option<&[u8]>,
) -> Result<u32, String> {
    if raw_shndx != elf::SHN_XINDEX {
        return Ok(raw_shndx as u32);
    }
    let table = shndx_table.ok_or_else(|| {
        format!("ELF64 symbol #{sym_idx} uses SHN_XINDEX without SHT_SYMTAB_SHNDX")
    })?;
    let byte_off = sym_idx
        .checked_mul(4)
        .ok_or_else(|| "SHT_SYMTAB_SHNDX index overflow".to_string())?;
    read_le_u32(table, byte_off)
}

/// Parse GOT slots (`.rela.dyn` / `.rela.plt`) and verified PLT stubs
/// (`.plt` / `.plt.sec`) from an ELF64 executable/PIE.
pub(crate) fn parse_elf_got_and_plt(
    buf: &[u8],
    e_machine: u16,
    shdrs: &[ElfShdr],
) -> Result<ElfGotPltMaps, String> {
    let mut got_addrs: FxHashMap<String, u64> = FxHashMap::default();
    let mut plt_addrs: FxHashMap<String, u64> = FxHashMap::default();
    let mut jump_slots: Vec<(String, u64)> = Vec::new();

    for sh in shdrs {
        if sh.sh_type != elf::SHT_RELA {
            continue;
        }
        let sym_shndx = sh.sh_link as usize;
        if sym_shndx >= shdrs.len() {
            continue;
        }
        let sym_sh = &shdrs[sym_shndx];
        if sym_sh.sh_type != elf::SHT_DYNSYM && sym_sh.sh_type != elf::SHT_SYMTAB {
            continue;
        }
        let str_shndx = sym_sh.sh_link as usize;
        if str_shndx >= shdrs.len() {
            continue;
        }
        let str_sh = &shdrs[str_shndx];
        let str_off = str_sh.sh_offset as usize;
        let str_sz = str_sh.sh_size as usize;
        let sym_off = sym_sh.sh_offset as usize;
        let sym_sz = sym_sh.sh_size as usize;
        let sym_entsize = if sym_sh.sh_entsize == 0 {
            ELF64_SYM_SIZE
        } else {
            sym_sh.sh_entsize as usize
        };
        let rela_off = sh.sh_offset as usize;
        let rela_sz = sh.sh_size as usize;
        let rela_entsize = if sh.sh_entsize == 0 {
            ELF64_RELA_SIZE
        } else {
            sh.sh_entsize as usize
        };
        if str_off.saturating_add(str_sz) > buf.len()
            || sym_off.saturating_add(sym_sz) > buf.len()
            || rela_off.saturating_add(rela_sz) > buf.len()
            || sym_entsize < ELF64_SYM_SIZE
            || rela_entsize < ELF64_RELA_SIZE
        {
            continue;
        }
        let str_slice = &buf[str_off..str_off + str_sz];
        let sym_count = sym_sz / sym_entsize;
        let rela_count = rela_sz / rela_entsize;
        for i in 0..rela_count {
            let ro = rela_off + i * rela_entsize;
            let r_offset = read_le_u64(buf, ro)?;
            let r_info = read_le_u64(buf, ro + 8)?;
            let r_type = (r_info & 0xFFFF_FFFF) as u32;
            let r_sym = (r_info >> 32) as usize;
            if r_sym == 0 || r_sym >= sym_count {
                continue;
            }
            let so = sym_off + r_sym * sym_entsize;
            let st_name = read_le_u32(buf, so)? as usize;
            if st_name >= str_slice.len() {
                continue;
            }
            let name = cstr_at(str_slice, st_name);
            if name.is_empty() {
                continue;
            }
            if e_machine == elf::EM_X86_64 {
                if r_type == elf::R_X86_64_GLOB_DAT || r_type == elf::R_X86_64_JUMP_SLOT {
                    got_addrs.entry(name.to_string()).or_insert(r_offset);
                }
                if r_type == elf::R_X86_64_JUMP_SLOT {
                    jump_slots.push((name.to_string(), r_offset));
                }
            } else if e_machine == elf::EM_AARCH64
                && (r_type == elf::R_AARCH64_GLOB_DAT || r_type == elf::R_AARCH64_JUMP_SLOT)
            {
                got_addrs.entry(name.to_string()).or_insert(r_offset);
                if r_type == elf::R_AARCH64_JUMP_SLOT {
                    jump_slots.push((name.to_string(), r_offset));
                }
            }
        }
    }

    if e_machine == elf::EM_X86_64 && (!jump_slots.is_empty() || !got_addrs.is_empty()) {
        let mut got_to_name: FxHashMap<u64, &str> = FxHashMap::default();
        for (name, got) in &jump_slots {
            got_to_name.entry(*got).or_insert(name.as_str());
        }
        for (name, &got) in &got_addrs {
            got_to_name.entry(got).or_insert(name.as_str());
        }
        for plt_name in [".plt.sec", ".plt", ".plt.got"] {
            if let Some(plt_sh) = shdrs.iter().find(|s| s.name == plt_name) {
                let off = plt_sh.sh_offset as usize;
                let sz = plt_sh.sh_size as usize;
                if off.saturating_add(sz) > buf.len() {
                    continue;
                }
                let stride = if plt_sh.sh_entsize == 0 {
                    16usize
                } else {
                    let s = usize::try_from(plt_sh.sh_entsize)
                        .map_err(|_| format!("{plt_name} sh_entsize overflows usize"))?;
                    if !s.is_power_of_two() || !(8..=256).contains(&s) {
                        return Err(format!("invalid {plt_name} sh_entsize {s}"));
                    }
                    s
                };
                let slice = &buf[off..off + sz];
                let mut cur = 0usize;
                while cur + 6 <= slice.len() {
                    let stub_vaddr = plt_sh.sh_addr + cur as u64;
                    let jmp_pos = if cur + 10 <= slice.len()
                        && slice[cur..cur + 4] == [0xF3, 0x0F, 0x1E, 0xFA]
                        && slice[cur + 4] == 0xFF
                        && slice[cur + 5] == 0x25
                    {
                        Some(cur + 4)
                    } else if cur + 7 <= slice.len()
                        && slice[cur] == 0xF2
                        && slice[cur + 1] == 0xFF
                        && slice[cur + 2] == 0x25
                    {
                        Some(cur + 1)
                    } else if slice[cur] == 0xFF && slice[cur + 1] == 0x25 {
                        Some(cur)
                    } else {
                        None
                    };
                    if let Some(jp) = jmp_pos {
                        let disp =
                            i32::from_le_bytes(slice[jp + 2..jp + 6].try_into().unwrap()) as i64;
                        let next_rip = plt_sh.sh_addr + (jp + 6) as u64;
                        if let Ok(target_got) = u64::try_from((next_rip as i128) + (disp as i128))
                            && let Some(&sym_name) = got_to_name.get(&target_got)
                        {
                            plt_addrs.entry(sym_name.to_string()).or_insert(stub_vaddr);
                        }
                    }
                    cur += stride;
                }
            }
        }
    } else if e_machine == elf::EM_AARCH64 && (!jump_slots.is_empty() || !got_addrs.is_empty()) {
        crate::aarch64_elf_reloc::parse_aarch64_plt_stubs(
            buf,
            shdrs,
            &jump_slots,
            &got_addrs,
            &mut plt_addrs,
        )?;
    }

    Ok((got_addrs, plt_addrs))
}

// ---------------------------------------------------------------------------
// `WZELFSY1` Compact Sorted-Hash Symbol Index Builder & O(K log N) Reader
// ---------------------------------------------------------------------------

/// Build a `WZELFSY1` sorted-by-hash binary symbol index from parsed `Elf64Info`.
pub(crate) fn build_elf_symbol_index(info: &Elf64Info) -> Result<Vec<u8>, String> {
    struct RawEntry {
        hash: u64,
        str_off: u32,
        str_len: u16,
        flags: u16,
        vaddr: u64,
        st_size: u32,
        slot_size: u32,
    }

    let total_syms = info.sym_addrs.len() + info.ambiguous_syms.len();
    let mut strtab: Vec<u8> = Vec::with_capacity(total_syms * 32);
    let mut entries: Vec<RawEntry> = Vec::with_capacity(total_syms);

    let mut sorted_names: Vec<&String> = info.sym_addrs.keys().collect();
    sorted_names.sort_unstable();

    for name in sorted_names {
        let &(vaddr, st_size) = &info.sym_addrs[name];
        let nb = name.as_bytes();
        let Ok(str_len) = u16::try_from(nb.len()) else {
            continue;
        };
        let Ok(str_off) = u32::try_from(strtab.len()) else {
            break;
        };
        strtab.extend_from_slice(nb);
        let mut flags = 0u16;
        let slot_size = if let Some(slot) = info.text_slots.get(name) {
            flags |= ELF_SYM_FLAG_IN_TEXT;
            if slot.aliased {
                flags |= ELF_SYM_FLAG_ALIASED_TEXT;
            }
            slot.slot_size.min(u32::MAX as usize) as u32
        } else {
            0
        };
        entries.push(RawEntry {
            hash: fnv1a_64(nb),
            str_off,
            str_len,
            flags,
            vaddr,
            st_size: st_size.min(u32::MAX as u64) as u32,
            slot_size,
        });
    }

    let mut sorted_ambig: Vec<&String> = info.ambiguous_syms.iter().collect();
    sorted_ambig.sort_unstable();
    for name in sorted_ambig {
        if info.sym_addrs.contains_key(name) {
            continue;
        }
        let nb = name.as_bytes();
        let Ok(str_len) = u16::try_from(nb.len()) else {
            continue;
        };
        let Ok(str_off) = u32::try_from(strtab.len()) else {
            break;
        };
        strtab.extend_from_slice(nb);
        entries.push(RawEntry {
            hash: fnv1a_64(nb),
            str_off,
            str_len,
            flags: ELF_SYM_FLAG_AMBIGUOUS,
            vaddr: 0,
            st_size: 0,
            slot_size: 0,
        });
    }

    entries.sort_unstable_by_key(|e| e.hash);
    let count = u32::try_from(entries.len())
        .map_err(|_| "ELF symbol index exceeds u32 count".to_string())?;
    let strtab_off = (ELF_SYMIDX_HEADER_LEN + entries.len() * ELF_SYMIDX_ENTRY_LEN) as u64;
    let text_vaddr = info.text_section().sh_addr;

    let mut out = Vec::with_capacity(strtab_off as usize + strtab.len());
    out.extend_from_slice(ELF_SYMIDX_MAGIC);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&text_vaddr.to_le_bytes());
    out.extend_from_slice(&strtab_off.to_le_bytes());
    for e in &entries {
        out.extend_from_slice(&e.hash.to_le_bytes());
        out.extend_from_slice(&e.str_off.to_le_bytes());
        out.extend_from_slice(&e.str_len.to_le_bytes());
        out.extend_from_slice(&e.flags.to_le_bytes());
        out.extend_from_slice(&e.vaddr.to_le_bytes());
        out.extend_from_slice(&e.st_size.to_le_bytes());
        out.extend_from_slice(&e.slot_size.to_le_bytes());
    }
    out.extend_from_slice(&strtab);
    Ok(out)
}

/// Decoded record from a `WZELFSY1` symbol index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ElfSymIdxEntry {
    pub(crate) vaddr: u64,
    pub(crate) st_size: u32,
    pub(crate) slot_size: u32,
    pub(crate) flags: u16,
}

impl ElfSymIdxEntry {
    pub(crate) fn in_text(self) -> bool {
        (self.flags & ELF_SYM_FLAG_IN_TEXT) != 0
    }

    pub(crate) fn aliased_text(self) -> bool {
        (self.flags & ELF_SYM_FLAG_ALIASED_TEXT) != 0
    }

    pub(crate) fn ambiguous(self) -> bool {
        (self.flags & ELF_SYM_FLAG_AMBIGUOUS) != 0
    }
}

/// O(log N) binary-search reader for `WZELFSY1` sidecar files or embedded
/// `.wz.symidx` sections.
#[derive(Debug, Clone)]
pub(crate) struct ElfSymIdx {
    bytes: Vec<u8>,
    count: usize,
    strtab_off: usize,
}

impl ElfSymIdx {
    pub(crate) fn parse(bytes: Vec<u8>, expected_text_vaddr: Option<u64>) -> Option<Self> {
        if bytes.len() < ELF_SYMIDX_HEADER_LEN || &bytes[0..8] != ELF_SYMIDX_MAGIC {
            return None;
        }
        let version = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
        let count = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
        let text_vaddr = u64::from_le_bytes(bytes[16..24].try_into().ok()?);
        let strtab_off_u64 = u64::from_le_bytes(bytes[24..32].try_into().ok()?);
        if version != 1 {
            return None;
        }
        if expected_text_vaddr.is_some_and(|expected| expected != text_vaddr) {
            return None;
        }
        let expected_strtab = (ELF_SYMIDX_HEADER_LEN as u64)
            .checked_add((count as u64).checked_mul(ELF_SYMIDX_ENTRY_LEN as u64)?)?;
        if strtab_off_u64 != expected_strtab || (strtab_off_u64 as usize) > bytes.len() {
            return None;
        }
        Some(Self {
            bytes,
            count,
            strtab_off: strtab_off_u64 as usize,
        })
    }

    pub(crate) fn open(path: &Path, expected_text_vaddr: Option<u64>) -> Option<Self> {
        let bytes = fs::read(path).ok()?;
        Self::parse(bytes, expected_text_vaddr)
    }

    fn entry_hash(&self, idx: usize) -> u64 {
        let off = ELF_SYMIDX_HEADER_LEN + idx * ELF_SYMIDX_ENTRY_LEN;
        u64::from_le_bytes(self.bytes[off..off + 8].try_into().unwrap())
    }

    pub(crate) fn lookup(&self, name: &[u8]) -> Option<ElfSymIdxEntry> {
        if self.count == 0 || name.is_empty() {
            return None;
        }
        let target_h = fnv1a_64(name);
        let mut lo = 0usize;
        let mut hi = self.count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.entry_hash(mid) < target_h {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let mut i = lo;
        while i < self.count && self.entry_hash(i) == target_h {
            let off = ELF_SYMIDX_HEADER_LEN + i * ELF_SYMIDX_ENTRY_LEN;
            let s_off = u32::from_le_bytes(self.bytes[off + 8..off + 12].try_into().unwrap())
                as usize;
            let s_len = u16::from_le_bytes(self.bytes[off + 12..off + 14].try_into().unwrap())
                as usize;
            if s_len == name.len()
                && let Some(abs_off) = self.strtab_off.checked_add(s_off)
                && let Some(abs_end) = abs_off.checked_add(s_len)
                && abs_end <= self.bytes.len()
                && &self.bytes[abs_off..abs_end] == name
            {
                let flags = u16::from_le_bytes(self.bytes[off + 14..off + 16].try_into().unwrap());
                let vaddr = u64::from_le_bytes(self.bytes[off + 16..off + 24].try_into().unwrap());
                let st_size =
                    u32::from_le_bytes(self.bytes[off + 24..off + 28].try_into().unwrap());
                let slot_size =
                    u32::from_le_bytes(self.bytes[off + 28..off + 32].try_into().unwrap());
                return Some(ElfSymIdxEntry {
                    vaddr,
                    st_size,
                    slot_size,
                    flags,
                });
            }
            i += 1;
        }
        None
    }

    /// Locate a validated `WZELFSY1` index from an explicit sidecar path,
    /// sibling `.prepared.symidx` / `<binary>.symidx` sidecar, or embedded
    /// `.wz.symidx` section inside `binary`.
    pub(crate) fn load_for_binary(
        binary_path: Option<&Path>,
        binary: &[u8],
        shdrs: &[ElfShdr],
        text_vaddr: u64,
        explicit_symidx: Option<&Path>,
    ) -> Option<Self> {
        let embedded_slice = shdrs.iter().find(|s| s.name == WZ_SYMIDX_SECTION).and_then(|s| {
            let off = s.sh_offset as usize;
            let sz = s.sh_size as usize;
            let end = off.checked_add(sz)?;
            binary.get(off..end)
        });
        let embedded_hdr = embedded_slice.and_then(|s| s.get(0..ELF_SYMIDX_HEADER_LEN));

        let try_sidecar = |path: &Path| -> Option<Self> {
            let idx = Self::open(path, Some(text_vaddr))?;
            // If an embedded `.wz.symidx` section also exists, guard against stale sidecars.
            if let Some(ehdr) = embedded_hdr
                && idx.bytes.get(0..ELF_SYMIDX_HEADER_LEN) != Some(ehdr)
            {
                return None;
            }
            Some(idx)
        };

        if let Some(p) = explicit_symidx
            && let Some(idx) = try_sidecar(p)
        {
            return Some(idx);
        }
        if let Some(bp) = binary_path {
            let prep_symidx = bp.with_extension("prepared.symidx");
            if let Some(idx) = try_sidecar(&prep_symidx) {
                return Some(idx);
            }
            let alt_symidx = PathBuf::from(format!("{}.symidx", bp.display()));
            if let Some(idx) = try_sidecar(&alt_symidx) {
                return Some(idx);
            }
        }
        embedded_slice.and_then(|s| Self::parse(s.to_vec(), Some(text_vaddr)))
    }
}

/// Parse an ELF64 binary using an O(K log N) `WZELFSY1` sidecar or embedded
/// `.wz.symidx` section when available, avoiding a full `.symtab` scan.
/// Seamlessly falls back to [`Elf64Info::parse`] when no valid `WZELFSY1` index
/// exists.
pub(crate) fn parse_elf64_with_symidx(
    buf: &[u8],
    require_x86_64: bool,
    binary_path: Option<&Path>,
    explicit_symidx: Option<&Path>,
    needed_names: Option<&FxHashSet<String>>,
) -> Result<(Elf64Info, Option<ElfSymIdx>), String> {
    let mut info = Elf64Info::parse_headers_and_plt_got(buf, require_x86_64)?;
    let text = info.text_section().clone();
    if let Some(symidx) = ElfSymIdx::load_for_binary(
        binary_path,
        buf,
        &info.shdrs,
        text.sh_addr,
        explicit_symidx,
    ) {
        if let Some(needed) = needed_names {
            let text_vaddr = text.sh_addr;
            let text_end = text.sh_addr.saturating_add(text.sh_size);
            let text_fileoff = text.sh_offset as usize;
            for name in needed {
                if let Some(entry) = symidx.lookup(name.as_bytes()) {
                    if entry.ambiguous() {
                        info.ambiguous_syms.insert(name.clone());
                        continue;
                    }
                    info.sym_addrs
                        .insert(name.clone(), (entry.vaddr, entry.st_size as u64));
                    if entry.in_text() && (text_vaddr..text_end).contains(&entry.vaddr) {
                        let fileoff = text_fileoff + (entry.vaddr - text_vaddr) as usize;
                        info.text_slots.insert(
                            name.clone(),
                            ElfTextSlot {
                                vaddr: entry.vaddr,
                                fileoff,
                                st_size: entry.st_size as u64,
                                slot_size: entry.slot_size as usize,
                                aliased: entry.aliased_text(),
                            },
                        );
                    }
                }
            }
        }
        return Ok((info, Some(symidx)));
    }
    if info.e_machine == elf::EM_AARCH64 {
        let full = crate::aarch64_elf_reloc::parse_aarch64_elf_info(buf)?;
        return Ok((full, None));
    }
    let full = Elf64Info::parse(buf, require_x86_64)?;
    Ok((full, None))
}

// ---------------------------------------------------------------------------
// PIE (`ET_DYN`) `PT_DYNAMIC` `DT_RELA` / `R_X86_64_RELATIVE` Updater
// ---------------------------------------------------------------------------

pub(crate) fn vaddr_to_fileoff(phdrs: &[ElfPhdr], vaddr: u64, size: u64) -> Option<usize> {
    for p in phdrs {
        if p.p_type != elf::PT_LOAD {
            continue;
        }
        let seg_end = p.p_vaddr.checked_add(p.p_filesz)?;
        let req_end = vaddr.checked_add(size)?;
        if vaddr >= p.p_vaddr && req_end <= seg_end {
            let fileoff = p.p_offset.checked_add(vaddr - p.p_vaddr)?;
            return usize::try_from(fileoff).ok();
        }
    }
    None
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PieDynamicRela {
    pub(crate) dt_rela_val_off: usize,
    pub(crate) dt_relasz_val_off: usize,
    pub(crate) dt_relacount_val_off: Option<usize>,
    pub(crate) existing_rela_vaddr: u64,
    pub(crate) existing_rela_sz: u64,
}

/// Inspect a PIE (`ET_DYN`) binary's `PT_DYNAMIC` table to locate updatable
/// `DT_RELA`, `DT_RELASZ`, and optional `DT_RELACOUNT` entries.
pub(crate) fn inspect_pie_dynamic_rela(
    buf: &[u8],
    phdrs: &[ElfPhdr],
) -> Result<Option<PieDynamicRela>, String> {
    let Some(dyn_phdr) = phdrs.iter().find(|p| p.p_type == PT_DYNAMIC) else {
        return Ok(None);
    };
    let dyn_off = usize::try_from(dyn_phdr.p_offset)
        .map_err(|_| "PT_DYNAMIC offset overflows usize".to_string())?;
    let dyn_sz = usize::try_from(dyn_phdr.p_filesz)
        .map_err(|_| "PT_DYNAMIC filesz overflows usize".to_string())?;
    if dyn_off.checked_add(dyn_sz).is_none_or(|end| end > buf.len()) {
        return Err("PT_DYNAMIC exceeds ELF binary bounds".into());
    }

    let mut dt_rela_val_off: Option<usize> = None;
    let mut existing_rela_vaddr: u64 = 0;
    let mut dt_relasz_val_off: Option<usize> = None;
    let mut existing_rela_sz: u64 = 0;
    let mut dt_relacount_val_off: Option<usize> = None;

    let mut pos = 0usize;
    while pos + 16 <= dyn_sz {
        let entry_off = dyn_off + pos;
        let d_tag = read_le_u64(buf, entry_off)?;
        let d_val = read_le_u64(buf, entry_off + 8)?;
        if d_tag == DT_NULL {
            break;
        }
        match d_tag {
            DT_RELA => {
                dt_rela_val_off = Some(entry_off + 8);
                existing_rela_vaddr = d_val;
            }
            DT_RELASZ => {
                dt_relasz_val_off = Some(entry_off + 8);
                existing_rela_sz = d_val;
            }
            DT_RELAENT => {
                if d_val != ELF64_RELA_SIZE as u64 {
                    return Err(format!("unsupported DT_RELAENT size {d_val}"));
                }
            }
            DT_RELACOUNT => {
                dt_relacount_val_off = Some(entry_off + 8);
            }
            _ => {}
        }
        pos += 16;
    }

    let (Some(rela_off), Some(relasz_off)) = (dt_rela_val_off, dt_relasz_val_off) else {
        return Ok(None);
    };
    if !existing_rela_sz.is_multiple_of(ELF64_RELA_SIZE as u64) {
        return Err(format!(
            "PT_DYNAMIC DT_RELASZ ({existing_rela_sz}) is not a multiple of 24"
        ));
    }
    Ok(Some(PieDynamicRela {
        dt_rela_val_off: rela_off,
        dt_relasz_val_off: relasz_off,
        dt_relacount_val_off,
        existing_rela_vaddr,
        existing_rela_sz,
    }))
}

/// Return the byte size of an existing `PT_DYNAMIC` `DT_RELA` table on PIE
/// binaries (`0` if absent), used during `prepare_patchable_elf_base_with_sizes`
/// to ensure `.wz.data` has capacity to host a relocated `.rela.dyn` copy + slack.
pub(crate) fn existing_dt_rela_size(buf: &[u8], phdrs: &[ElfPhdr]) -> u64 {
    inspect_pie_dynamic_rela(buf, phdrs)
        .ok()
        .flatten()
        .map_or(0, |d| d.existing_rela_sz)
}

/// Prepared `.rela.dyn` payload and `PT_DYNAMIC` patch offsets for PIE `R_X86_64_64` relocations.
pub(crate) struct PieRelaPatchPlan {
    pub(crate) rela_bytes: Vec<u8>,
    pub(crate) dt_rela_val_off: usize,
    pub(crate) dt_relasz_val_off: usize,
    pub(crate) dt_relacount_val_off: Option<usize>,
    pub(crate) total_relacount: u64,
}

/// Returns `true` if a prior patch already relocated `DT_RELA` into `.wz.data`.
pub(crate) fn dt_rela_lives_in_wz_data(binary: &[u8], exe: &Elf64Info) -> bool {
    let Some(wz_data) = exe.wz_data_section() else {
        return false;
    };
    let Ok(Some(dyn_rela)) = inspect_pie_dynamic_rela(binary, &exe.phdrs) else {
        return false;
    };
    let start = wz_data.sh_addr;
    let end = start.saturating_add(wz_data.sh_size);
    (start..end).contains(&dyn_rela.existing_rela_vaddr)
}

/// Build an updated `.rela.dyn` table merging surviving base relocations with
/// `new_relatives` (`(r_offset, r_addend)`), placing ALL `R_X86_64_RELATIVE`
/// entries contiguously at the front to satisfy glibc `ld.so`'s `DT_RELACOUNT`
/// invariant.
pub(crate) fn build_pie_rela_patch(
    binary: &[u8],
    exe: &Elf64Info,
    new_relatives: &[(u64, u64)],
) -> Result<PieRelaPatchPlan, String> {
    let dyn_rela = inspect_pie_dynamic_rela(binary, &exe.phdrs)?.ok_or_else(|| {
        "PIE binary lacks updatable PT_DYNAMIC DT_RELA for R_X86_64_64 relocation".to_string()
    })?;

    let wz_patch_range = exe
        .wz_patch_section()
        .map(|s| (s.sh_addr, s.sh_addr.saturating_add(s.sh_size)));
    let wz_data_range = exe
        .wz_data_section()
        .map(|s| (s.sh_addr, s.sh_addr.saturating_add(s.sh_size)));
    let in_wz_slack = |vaddr: u64| -> bool {
        wz_patch_range.is_some_and(|(s, e)| (s..e).contains(&vaddr))
            || wz_data_range.is_some_and(|(s, e)| (s..e).contains(&vaddr))
    };

    let rel_type = if exe.e_machine == elf::EM_AARCH64 {
        elf::R_AARCH64_RELATIVE
    } else {
        R_X86_64_RELATIVE
    };
    let mut base_relatives: Vec<[u8; ELF64_RELA_SIZE]> = Vec::new();
    let mut base_others: Vec<[u8; ELF64_RELA_SIZE]> = Vec::new();

    if dyn_rela.existing_rela_sz > 0 {
        let rela_fileoff =
            vaddr_to_fileoff(&exe.phdrs, dyn_rela.existing_rela_vaddr, dyn_rela.existing_rela_sz)
                .ok_or_else(|| {
                    "PIE DT_RELA virtual address not covered by any PT_LOAD".to_string()
                })?;
        let rela_sz = dyn_rela.existing_rela_sz as usize;
        if rela_fileoff
            .checked_add(rela_sz)
            .is_none_or(|end| end > binary.len())
        {
            return Err("PIE DT_RELA table exceeds binary file bounds".into());
        }
        let existing_slice = &binary[rela_fileoff..rela_fileoff + rela_sz];
        for chunk in existing_slice.as_chunks::<ELF64_RELA_SIZE>().0 {
            let r_offset = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
            let r_info = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
            let r_type = (r_info & 0xFFFF_FFFF) as u32;
            if r_type == rel_type {
                if in_wz_slack(r_offset) {
                    continue; // Strip stale delta RELATIVE entry from any prior patch.
                }
                base_relatives.push(*chunk);
            } else {
                base_others.push(*chunk);
            }
        }
    }

    let total_relacount = (base_relatives.len() + new_relatives.len()) as u64;
    let total_entries = base_relatives.len() + new_relatives.len() + base_others.len();
    let mut rela_bytes = Vec::with_capacity(total_entries * ELF64_RELA_SIZE);
    for rec in &base_relatives {
        rela_bytes.extend_from_slice(rec);
    }
    for &(r_offset, r_addend) in new_relatives {
        let mut rec = [0u8; ELF64_RELA_SIZE];
        write_le_u64(&mut rec, 0, r_offset);
        write_le_u64(&mut rec, 8, rel_type as u64);
        write_le_u64(&mut rec, 16, r_addend);
        rela_bytes.extend_from_slice(&rec);
    }
    for rec in &base_others {
        rela_bytes.extend_from_slice(rec);
    }

    Ok(PieRelaPatchPlan {
        rela_bytes,
        dt_rela_val_off: dyn_rela.dt_rela_val_off,
        dt_relasz_val_off: dyn_rela.dt_relasz_val_off,
        dt_relacount_val_off: dyn_rela.dt_relacount_val_off,
        total_relacount,
    })
}

/// Apply the `PT_DYNAMIC` `DT_RELA` / `DT_RELASZ` / `DT_RELACOUNT` updates to `binary`.
pub(crate) fn commit_pie_rela_dynamic_entries(
    binary: &mut [u8],
    plan: &PieRelaPatchPlan,
    new_rela_vaddr: u64,
) {
    write_le_u64(binary, plan.dt_rela_val_off, new_rela_vaddr);
    write_le_u64(binary, plan.dt_relasz_val_off, plan.rela_bytes.len() as u64);
    if let Some(count_off) = plan.dt_relacount_val_off {
        write_le_u64(binary, count_off, plan.total_relacount);
    }
}

// ---------------------------------------------------------------------------
// Linux ELF64 x86-64 TLS Metadata & Relocation Resolution
// ---------------------------------------------------------------------------

/// Returns `true` if `r_type` is a supported x86-64 ELF TLS relocation.
pub(crate) fn is_elf_tls_reloc(r_type: u32) -> bool {
    matches!(
        r_type,
        elf::R_X86_64_TLSGD
            | elf::R_X86_64_TLSLD
            | elf::R_X86_64_DTPOFF32
            | R_X86_64_DTPOFF64
            | elf::R_X86_64_GOTTPOFF
            | elf::R_X86_64_TPOFF32
    )
}

/// Parsed base ELF `PT_TLS`, `STT_TLS`, and dynamic TLS GOT metadata.
#[derive(Debug, Default)]
pub(crate) struct ElfTlsInfo {
    /// Variant II static TLS block offset from TP (`align_up(memsz + misalign, align) - misalign`).
    pub(crate) tls_tcb_offset: Option<u64>,
    /// Defined base `STT_TLS` symbol name -> byte offset within `PT_TLS`.
    pub(crate) tls_sym_offsets: FxHashMap<String, u64>,
    /// `STT_TLS` symbol names appearing at multiple distinct offsets in base ELF (fail closed).
    pub(crate) ambiguous_tls_syms: FxHashSet<String>,
    /// Existing base `.rela.dyn` `R_X86_64_TPOFF64` GOT slot by symbol name.
    pub(crate) gottpoff_slots: FxHashMap<String, u64>,
    /// Existing base `.rela.dyn` unnamed (`r_sym == 0`) `R_X86_64_TPOFF64` GOT slot by `r_addend`.
    pub(crate) gottpoff_by_tpoff: FxHashMap<i64, u64>,
    /// Existing base `.rela.dyn` `R_X86_64_DTPMOD64` (+ `DTPOFF64`) GOT slot for `TLSGD`.
    pub(crate) tls_gd_slots: FxHashMap<String, u64>,
    /// Existing base `.rela.dyn` unnamed `R_X86_64_DTPMOD64` GOT slot for `TLSLD`.
    pub(crate) tls_ld_slot: Option<u64>,
}

/// Parse `PT_TLS`, `STT_TLS` symbols, and base TLS GOT relocations from an ELF64 binary.
pub(crate) fn parse_elf_tls_info(buf: &[u8], exe: &Elf64Info) -> Result<ElfTlsInfo, String> {
    let mut info = ElfTlsInfo::default();

    if let Some(pt_tls) = exe.phdrs.iter().find(|p| p.p_type == PT_TLS) {
        if pt_tls.p_filesz > pt_tls.p_memsz {
            return Err(format!(
                "invalid PT_TLS segment: p_filesz ({:#x}) > p_memsz ({:#x})",
                pt_tls.p_filesz, pt_tls.p_memsz
            ));
        }
        let align = pt_tls.p_align.max(1);
        if !align.is_power_of_two() {
            return Err(format!("invalid non-power-of-two PT_TLS p_align {align}"));
        }
        // Variant II (x86-64): static TLS block starts at `TP - tcb_offset` with
        // `(TP - tcb_offset) % align == p_vaddr % align` and `tcb_offset >= p_memsz`.
        let misalign = pt_tls.p_vaddr & (align - 1);
        let padded = pt_tls
            .p_memsz
            .checked_add(misalign)
            .ok_or_else(|| "PT_TLS size + misalignment overflow".to_string())?;
        let tcb_offset = align_up_u64(padded, align) - misalign;
        info.tls_tcb_offset = Some(tcb_offset);
    }

    for sym_sh_type in [elf::SHT_SYMTAB, elf::SHT_DYNSYM] {
        for (sh_idx, sh) in exe.shdrs.iter().enumerate() {
            if sh.sh_type != sym_sh_type {
                continue;
            }
            let str_idx = sh.sh_link as usize;
            if str_idx >= exe.shdrs.len() {
                continue;
            }
            let shndx_table = find_symtab_shndx_table(buf, &exe.shdrs, sh_idx)?;
            let str_sh = &exe.shdrs[str_idx];
            let str_off = str_sh.sh_offset as usize;
            let str_sz = str_sh.sh_size as usize;
            let sym_off = sh.sh_offset as usize;
            let sym_sz = sh.sh_size as usize;
            let entsize = if sh.sh_entsize == 0 {
                ELF64_SYM_SIZE
            } else {
                sh.sh_entsize as usize
            };
            if str_off.saturating_add(str_sz) > buf.len()
                || sym_off.saturating_add(sym_sz) > buf.len()
                || entsize < ELF64_SYM_SIZE
            {
                continue;
            }
            let str_slice = &buf[str_off..str_off + str_sz];
            let count = sym_sz / entsize;
            for i in 0..count {
                let o = sym_off + i * entsize;
                let st_name = read_le_u32(buf, o)? as usize;
                let st_info = buf[o + 4];
                let raw_shndx = read_le_u16(buf, o + 6)?;
                let st_value = read_le_u64(buf, o + 8)?;
                let st_type = st_info & 0x0F;
                if st_type != elf::STT_TLS || st_name >= str_slice.len() {
                    continue;
                }
                let resolved_shndx = resolve_sym_shndx(raw_shndx, i, shndx_table)?;
                if resolved_shndx == elf::SHN_UNDEF as u32 {
                    continue;
                }
                let name = cstr_at(str_slice, st_name);
                if name.is_empty() {
                    continue;
                }
                if let Some(&prev) = info.tls_sym_offsets.get(name) {
                    if prev != st_value {
                        info.ambiguous_tls_syms.insert(name.to_string());
                    }
                } else {
                    info.tls_sym_offsets.insert(name.to_string(), st_value);
                }
            }
        }
    }
    for ambig in &info.ambiguous_tls_syms {
        info.tls_sym_offsets.remove(ambig);
    }

    let mut dtpmod_by_sym: FxHashMap<String, u64> = FxHashMap::default();
    let mut dtpoff_by_sym: FxHashMap<String, u64> = FxHashMap::default();
    for sh in &exe.shdrs {
        if sh.sh_type != elf::SHT_RELA {
            continue;
        }
        let sym_shndx = sh.sh_link as usize;
        if sym_shndx >= exe.shdrs.len() {
            continue;
        }
        let sym_sh = &exe.shdrs[sym_shndx];
        if sym_sh.sh_type != elf::SHT_DYNSYM && sym_sh.sh_type != elf::SHT_SYMTAB {
            continue;
        }
        let str_shndx = sym_sh.sh_link as usize;
        if str_shndx >= exe.shdrs.len() {
            continue;
        }
        let str_sh = &exe.shdrs[str_shndx];
        let str_off = str_sh.sh_offset as usize;
        let str_sz = str_sh.sh_size as usize;
        let sym_off = sym_sh.sh_offset as usize;
        let sym_sz = sym_sh.sh_size as usize;
        let sym_entsize = if sym_sh.sh_entsize == 0 {
            ELF64_SYM_SIZE
        } else {
            sym_sh.sh_entsize as usize
        };
        let rela_off = sh.sh_offset as usize;
        let rela_sz = sh.sh_size as usize;
        let rela_entsize = if sh.sh_entsize == 0 {
            ELF64_RELA_SIZE
        } else {
            sh.sh_entsize as usize
        };
        if str_off.saturating_add(str_sz) > buf.len()
            || sym_off.saturating_add(sym_sz) > buf.len()
            || rela_off.saturating_add(rela_sz) > buf.len()
            || sym_entsize < ELF64_SYM_SIZE
            || rela_entsize < ELF64_RELA_SIZE
        {
            continue;
        }
        let str_slice = &buf[str_off..str_off + str_sz];
        let sym_count = sym_sz / sym_entsize;
        let rela_count = rela_sz / rela_entsize;
        for i in 0..rela_count {
            let ro = rela_off + i * rela_entsize;
            let r_offset = read_le_u64(buf, ro)?;
            let r_info = read_le_u64(buf, ro + 8)?;
            let r_addend = read_le_u64(buf, ro + 16)? as i64;
            let r_type = (r_info & 0xFFFF_FFFF) as u32;
            let r_sym = (r_info >> 32) as usize;

            let sym_name = if r_sym > 0 && r_sym < sym_count {
                let so = sym_off + r_sym * sym_entsize;
                let st_name = read_le_u32(buf, so)? as usize;
                (st_name < str_slice.len()).then(|| cstr_at(str_slice, st_name))
            } else {
                None
            };

            match r_type {
                R_X86_64_TPOFF64 => {
                    if let Some(name) = sym_name.filter(|s| !s.is_empty()) {
                        info.gottpoff_slots.entry(name.to_string()).or_insert(r_offset);
                    } else {
                        info.gottpoff_by_tpoff.entry(r_addend).or_insert(r_offset);
                    }
                }
                R_X86_64_DTPMOD64 => {
                    if let Some(name) = sym_name.filter(|s| !s.is_empty()) {
                        dtpmod_by_sym.entry(name.to_string()).or_insert(r_offset);
                    } else {
                        info.tls_ld_slot.get_or_insert(r_offset);
                    }
                }
                R_X86_64_DTPOFF64 => {
                    if let Some(name) = sym_name.filter(|s| !s.is_empty()) {
                        dtpoff_by_sym.entry(name.to_string()).or_insert(r_offset);
                    }
                }
                _ => {}
            }
        }
    }

    for (sym, mod_got) in dtpmod_by_sym {
        let paired_ok = dtpoff_by_sym
            .get(&sym)
            .is_none_or(|&off_got| off_got == mod_got.wrapping_add(8));
        if paired_ok {
            info.tls_gd_slots.insert(sym, mod_got);
        }
    }
    Ok(info)
}

/// Apply a Linux ELF64 x86-64 TLS relocation (`TPOFF32`, `GOTTPOFF`, `TLSGD`,
/// `TLSLD`, `DTPOFF32`, `DTPOFF64`) targeting an existing base `PT_TLS` / GOT TLS symbol.
///
/// Returns `Ok(Some(skip_reloc_off))` when GD->LE or LD->LE relaxation rewrote the paired
/// `call __tls_get_addr` instruction so the caller must skip the relocation at `skip_reloc_off`.
pub(crate) fn apply_elf_tls_reloc(
    bytes: &mut [u8],
    base_vaddr: u64,
    offset: usize,
    r_type: u32,
    sym_name: &str,
    addend: i64,
    tls: &ElfTlsInfo,
) -> Result<Option<usize>, String> {
    let width = if r_type == R_X86_64_DTPOFF64 { 8 } else { 4 };
    if offset.checked_add(width).is_none_or(|end| end > bytes.len()) {
        return Err("TLS relocation out of bounds".into());
    }
    if !sym_name.is_empty() && tls.ambiguous_tls_syms.contains(sym_name) {
        return Err(format!(
            "ambiguous duplicate base TLS symbol `{sym_name}` (multiple distinct TLS offsets)"
        ));
    }
    let compute_tpoff = || -> Result<i64, String> {
        let tcb = tls.tls_tcb_offset.ok_or_else(|| {
            format!("base ELF has no PT_TLS segment for TLS symbol `{sym_name}`")
        })?;
        let sym_off = *tls.tls_sym_offsets.get(sym_name).ok_or_else(|| {
            format!("unresolved base TLS symbol `{sym_name}` (not in base PT_TLS)")
        })?;
        Ok((sym_off as i64) - (tcb as i64))
    };

    match r_type {
        elf::R_X86_64_TPOFF32 => {
            let tpoff = compute_tpoff()?;
            let val = (tpoff as i128) + (addend as i128);
            let Ok(val32) = i32::try_from(val) else {
                return Err(format!("R_X86_64_TPOFF32 overflow for `{sym_name}`: {val}"));
            };
            bytes[offset..offset + 4].copy_from_slice(&val32.to_le_bytes());
            Ok(None)
        }
        elf::R_X86_64_DTPOFF32 => {
            // When the base executable has no LD GOT slot, TLSLD relaxes LD->LE (`mov %fs:0, %rax`),
            // so DTPOFF32 resolves relative to TP (`tpoff`), matching GNU ld / lld.
            let base_off = if tls.tls_ld_slot.is_none() {
                compute_tpoff()? as i128
            } else {
                if tls.tls_tcb_offset.is_none() {
                    return Err(format!(
                        "base ELF has no PT_TLS segment for DTPOFF32 symbol `{sym_name}`"
                    ));
                }
                let sym_off = *tls.tls_sym_offsets.get(sym_name).ok_or_else(|| {
                    format!("unresolved base TLS symbol `{sym_name}` for R_X86_64_DTPOFF32")
                })?;
                sym_off as i128
            };
            let val = base_off + (addend as i128);
            let Ok(val32) = i32::try_from(val) else {
                return Err(format!("R_X86_64_DTPOFF32 overflow for `{sym_name}`: {val}"));
            };
            bytes[offset..offset + 4].copy_from_slice(&val32.to_le_bytes());
            Ok(None)
        }
        R_X86_64_DTPOFF64 => {
            let base_off = if tls.tls_ld_slot.is_none() {
                compute_tpoff()? as i128
            } else {
                if tls.tls_tcb_offset.is_none() {
                    return Err(format!(
                        "base ELF has no PT_TLS segment for DTPOFF64 symbol `{sym_name}`"
                    ));
                }
                let sym_off = *tls.tls_sym_offsets.get(sym_name).ok_or_else(|| {
                    format!("unresolved base TLS symbol `{sym_name}` for R_X86_64_DTPOFF64")
                })?;
                sym_off as i128
            };
            let val = base_off + (addend as i128);
            let Ok(val64) = i64::try_from(val) else {
                return Err(format!("R_X86_64_DTPOFF64 overflow for `{sym_name}`: {val}"));
            };
            bytes[offset..offset + 8].copy_from_slice(&val64.to_le_bytes());
            Ok(None)
        }
        elf::R_X86_64_GOTTPOFF => {
            let existing_got = tls.gottpoff_slots.get(sym_name).copied().or_else(|| {
                compute_tpoff()
                    .ok()
                    .and_then(|tp| tls.gottpoff_by_tpoff.get(&tp).copied())
            });
            if let Some(got_vaddr) = existing_got {
                let p = base_vaddr
                    .checked_add(offset as u64)
                    .ok_or_else(|| "R_X86_64_GOTTPOFF vaddr overflow".to_string())?;
                let val = (got_vaddr as i128) + (addend as i128) - (p as i128);
                let Ok(disp32) = i32::try_from(val) else {
                    return Err(format!("R_X86_64_GOTTPOFF displacement overflow: {val}"));
                };
                bytes[offset..offset + 4].copy_from_slice(&disp32.to_le_bytes());
                return Ok(None);
            }
            // No existing GOT `TPOFF64` slot: perform Initial-Exec -> Local-Exec relaxation
            // for known base `STT_TLS` symbols (fixed link-time TPOFF in main executable/PIE).
            let tpoff = compute_tpoff()?;
            if offset < 3 || addend != -4 {
                return Err(format!(
                    "cannot relax R_X86_64_GOTTPOFF for `{sym_name}` (offset={offset}, addend={addend})"
                ));
            }
            let rex = bytes[offset - 3];
            let op = bytes[offset - 2];
            let modrm = bytes[offset - 1];
            if (rex & 0xF8) != 0x48 || (modrm & 0xC7) != 0x05 {
                return Err(format!(
                    "cannot relax R_X86_64_GOTTPOFF opcode {rex:#x} {op:#x} {modrm:#x} for `{sym_name}`"
                ));
            }
            let reg = (modrm >> 3) & 0x07;
            let rex_r = (rex >> 2) & 1;
            let Ok(tpoff32) = i32::try_from(tpoff) else {
                return Err(format!("R_X86_64_GOTTPOFF tpoff overflow: {tpoff}"));
            };
            match op {
                0x8B => {
                    // `mov r64, [rip + disp32]` -> `mov r64, imm32` (sign-extended)
                    bytes[offset - 3] = 0x48 | rex_r;
                    bytes[offset - 2] = 0xC7;
                    bytes[offset - 1] = 0xC0 | reg;
                    bytes[offset..offset + 4].copy_from_slice(&tpoff32.to_le_bytes());
                    Ok(None)
                }
                0x03 => {
                    // `add r64, [rip + disp32]` -> `add r64, imm32` (sign-extended)
                    bytes[offset - 3] = 0x48 | rex_r;
                    bytes[offset - 2] = 0x81;
                    bytes[offset - 1] = 0xC0 | reg;
                    bytes[offset..offset + 4].copy_from_slice(&tpoff32.to_le_bytes());
                    Ok(None)
                }
                _ => Err(format!(
                    "cannot relax R_X86_64_GOTTPOFF instruction opcode {op:#x} for `{sym_name}`"
                )),
            }
        }
        elf::R_X86_64_TLSGD => {
            if let Some(&got_vaddr) = tls.tls_gd_slots.get(sym_name) {
                let p = base_vaddr
                    .checked_add(offset as u64)
                    .ok_or_else(|| "R_X86_64_TLSGD vaddr overflow".to_string())?;
                let val = (got_vaddr as i128) + (addend as i128) - (p as i128);
                let Ok(disp32) = i32::try_from(val) else {
                    return Err(format!("R_X86_64_TLSGD displacement overflow: {val}"));
                };
                bytes[offset..offset + 4].copy_from_slice(&disp32.to_le_bytes());
                return Ok(None);
            }
            // No base GD GOT slot: perform General-Dynamic -> Local-Exec relaxation when
            // `sym_name` is defined in the base executable's `PT_TLS`.
            let tpoff = compute_tpoff()?;
            let Ok(tpoff32) = i32::try_from(tpoff) else {
                return Err(format!("R_X86_64_TLSGD tpoff overflow: {tpoff}"));
            };
            if offset < 4 || addend != -4 || bytes[offset - 4..offset] != [0x66, 0x48, 0x8D, 0x3D] {
                return Err(format!(
                    "cannot relax R_X86_64_TLSGD sequence for `{sym_name}`"
                ));
            }
            // Standard 16-byte GD sequences:
            //   `66 48 8d 3d <disp32> 66 66 48 e8 <call32>`
            //   `66 48 8d 3d <disp32> 66 48 ff 15 <call32>`
            // -> `64 48 8b 04 25 00 00 00 00 48 8d 80 <tpoff32>` (`mov %fs:0, %rax; lea tpoff(%rax), %rax`)
            if offset + 12 <= bytes.len()
                && (bytes[offset + 4..offset + 8] == [0x66, 0x66, 0x48, 0xE8]
                    || bytes[offset + 4..offset + 8] == [0x66, 0x48, 0xFF, 0x15])
            {
                let mut seq = [
                    0x64, 0x48, 0x8B, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, 0x48, 0x8D, 0x80, 0, 0,
                    0, 0,
                ];
                seq[12..16].copy_from_slice(&tpoff32.to_le_bytes());
                bytes[offset - 4..offset + 12].copy_from_slice(&seq);
                return Ok(Some(offset + 8));
            }
            // 15-byte `-fno-plt` GD sequence:
            //   `66 48 8d 3d <disp32> (66|48) ff 15 <call32>`
            // -> `64 48 8b 04 25 00 00 00 00 48 05 <tpoff32>` (`mov %fs:0, %rax; add $tpoff, %rax`)
            if offset + 11 <= bytes.len()
                && (bytes[offset + 4..offset + 7] == [0x66, 0xFF, 0x15]
                    || bytes[offset + 4..offset + 7] == [0x48, 0xFF, 0x15])
            {
                let mut seq = [
                    0x64, 0x48, 0x8B, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, 0x48, 0x05, 0, 0, 0, 0,
                ];
                seq[11..15].copy_from_slice(&tpoff32.to_le_bytes());
                bytes[offset - 4..offset + 11].copy_from_slice(&seq);
                return Ok(Some(offset + 7));
            }
            Err(format!(
                "unrecognized R_X86_64_TLSGD call sequence for `{sym_name}`"
            ))
        }
        elf::R_X86_64_TLSLD => {
            if !sym_name.is_empty()
                && sym_name != "_TLS_MODULE_BASE_"
                && !tls.tls_sym_offsets.contains_key(sym_name)
            {
                return Err(format!(
                    "unresolved base TLS symbol `{sym_name}` for R_X86_64_TLSLD"
                ));
            }
            if let Some(got_vaddr) = tls.tls_ld_slot {
                let p = base_vaddr
                    .checked_add(offset as u64)
                    .ok_or_else(|| "R_X86_64_TLSLD vaddr overflow".to_string())?;
                let val = (got_vaddr as i128) + (addend as i128) - (p as i128);
                let Ok(disp32) = i32::try_from(val) else {
                    return Err(format!("R_X86_64_TLSLD displacement overflow: {val}"));
                };
                bytes[offset..offset + 4].copy_from_slice(&disp32.to_le_bytes());
                return Ok(None);
            }
            // No base LD GOT slot: perform Local-Dynamic -> Local-Exec relaxation when `PT_TLS` exists.
            if tls.tls_tcb_offset.is_none() {
                return Err(format!(
                    "base ELF has no PT_TLS segment for TLSLD symbol `{sym_name}`"
                ));
            }
            if offset < 3 || addend != -4 || bytes[offset - 3..offset] != [0x48, 0x8D, 0x3D] {
                return Err(format!(
                    "cannot relax R_X86_64_TLSLD sequence for `{sym_name}`"
                ));
            }
            // Standard 12-byte LD sequence: `48 8d 3d <disp32> e8 <call32>`
            // -> `66 66 66 64 48 8b 04 25 00 00 00 00` (`mov %fs:0, %rax`)
            if offset + 9 <= bytes.len() && bytes[offset + 4] == 0xE8 {
                let seq = [
                    0x66, 0x66, 0x66, 0x64, 0x48, 0x8B, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00,
                ];
                bytes[offset - 3..offset + 9].copy_from_slice(&seq);
                return Ok(Some(offset + 5));
            }
            // 13-byte `-fno-plt` LD sequence: `48 8d 3d <disp32> ff 15 <call32>`
            if offset + 10 <= bytes.len() && bytes[offset + 4..offset + 6] == [0xFF, 0x15] {
                let seq = [
                    0x66, 0x66, 0x66, 0x64, 0x48, 0x8B, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, 0x90,
                ];
                bytes[offset - 3..offset + 10].copy_from_slice(&seq);
                return Ok(Some(offset + 6));
            }
            Err(format!(
                "unrecognized R_X86_64_TLSLD call sequence for `{sym_name}`"
            ))
        }
        other => Err(format!("unsupported ELF64 TLS relocation type {other}")),
    }
}

// ---------------------------------------------------------------------------
// `GOTPCRELX` / `REX_GOTPCRELX` Relaxation (`MOV`, `CALL`, `JMP`, `CMP`/ALU)
// ---------------------------------------------------------------------------

/// Relax a `R_X86_64_GOTPCRELX` / `R_X86_64_REX_GOTPCRELX` instruction in-place when
/// the base binary has no GOT slot for a locally defined symbol:
/// - `MOV r, [rip+disp]` (`0x8B`) -> `LEA r, [rip+disp]` (`0x8D`)
/// - `CALL *[rip+disp]` (`FF 15`) -> `67 E8 <rel32>` (`addr32 call rel32`)
/// - `JMP *[rip+disp]` (`FF 25`) -> `E9 <rel32> 90` (`jmp rel32; nop`)
/// - Non-PIE `ADD`/`OR`/`ADC`/`SBB`/`AND`/`SUB`/`XOR`/`CMP`/`TEST` -> immediate form (`0x81`/`0xF7`)
pub(crate) fn apply_gotpcrelx_relaxation(
    bytes: &mut [u8],
    offset: usize,
    p: u64,
    target_addr: u64,
    addend: i64,
    r_type: u32,
    is_pie: bool,
) -> Result<(), String> {
    if offset < 2 {
        return Err("GOTPCRELX relaxation instruction prefix out of bounds".into());
    }
    let op = bytes[offset - 2];
    let modrm = bytes[offset - 1];

    // 1. `mov r, [rip + disp32]` -> `lea r, [rip + disp32]`
    if op == 0x8B && (modrm & 0xC7) == 0x05 {
        bytes[offset - 2] = 0x8D;
        let val = (target_addr as i128) + (addend as i128) - (p as i128);
        let disp32 =
            i32::try_from(val).map_err(|_| format!("GOTPCRELX MOV->LEA overflow: {val}"))?;
        bytes[offset..offset + 4].copy_from_slice(&disp32.to_le_bytes());
        return Ok(());
    }

    // 2. `call *foo@GOTPCREL(%rip)` (`ff 15 <disp32>`) -> `67 e8 <rel32>`
    if op == 0xFF && modrm == 0x15 && addend == -4 {
        let val = (target_addr as i128) + (addend as i128) - (p as i128);
        let disp32 =
            i32::try_from(val).map_err(|_| format!("GOTPCRELX CALL displacement overflow: {val}"))?;
        bytes[offset - 2] = 0x67;
        bytes[offset - 1] = 0xE8;
        bytes[offset..offset + 4].copy_from_slice(&disp32.to_le_bytes());
        return Ok(());
    }

    // 3. `jmp *foo@GOTPCREL(%rip)` (`ff 25 <disp32>`) -> `e9 <rel32> 90`
    if op == 0xFF && modrm == 0x25 && addend == -4 {
        let val = (target_addr as i128) + (addend as i128) - (p as i128) + 1;
        let disp32 =
            i32::try_from(val).map_err(|_| format!("GOTPCRELX JMP displacement overflow: {val}"))?;
        bytes[offset - 2] = 0xE9;
        bytes[offset - 1..offset + 3].copy_from_slice(&disp32.to_le_bytes());
        bytes[offset + 3] = 0x90;
        return Ok(());
    }

    // 4. `ADD`/`OR`/`ADC`/`SBB`/`AND`/`SUB`/`XOR`/`CMP`/`TEST` -> immediate form (non-PIE only).
    let alu_map: Option<(u8, u8)> = match op {
        0x03 => Some((0x81, 0xC0)), // ADD /0
        0x0B => Some((0x81, 0xC8)), // OR  /1
        0x13 => Some((0x81, 0xD0)), // ADC /2
        0x1B => Some((0x81, 0xD8)), // SBB /3
        0x23 => Some((0x81, 0xE0)), // AND /4
        0x2B => Some((0x81, 0xE8)), // SUB /5
        0x33 => Some((0x81, 0xF0)), // XOR /6
        0x3B => Some((0x81, 0xF8)), // CMP /7
        0x85 => Some((0xF7, 0xC0)), // TEST /0
        _ => None,
    };
    if let Some((new_op, modrm_base)) = alu_map
        && (modrm & 0xC7) == 0x05
        && addend == -4
    {
        if is_pie {
            return Err(format!(
                "cannot relax GOTPCRELX ALU/CMP opcode {op:#x} to immediate in PIE binary"
            ));
        }
        let reg = (modrm >> 3) & 0x07;
        let is_64bit = if r_type == elf::R_X86_64_REX_GOTPCRELX {
            if offset < 3 || (bytes[offset - 3] & 0xF0) != 0x40 {
                return Err("REX_GOTPCRELX ALU/CMP instruction missing REX prefix".into());
            }
            let rex = bytes[offset - 3];
            let rex_w = rex & 0x08;
            let rex_r = (rex >> 2) & 0x01;
            bytes[offset - 3] = 0x40 | rex_w | rex_r;
            rex_w != 0
        } else {
            false
        };
        let imm32_bytes = if is_64bit {
            let imm = i32::try_from(target_addr as i64).map_err(|_| {
                format!("GOTPCRELX ALU/CMP immediate {target_addr:#x} exceeds signed 32-bit range")
            })?;
            imm.to_le_bytes()
        } else {
            let imm = u32::try_from(target_addr).map_err(|_| {
                format!("GOTPCRELX ALU/CMP immediate {target_addr:#x} exceeds 32-bit range")
            })?;
            imm.to_le_bytes()
        };
        bytes[offset - 2] = new_op;
        bytes[offset - 1] = modrm_base | reg;
        bytes[offset..offset + 4].copy_from_slice(&imm32_bytes);
        return Ok(());
    }

    Err(format!(
        "cannot relax GOTPCRELX instruction opcode {op:#x} modrm {modrm:#x}"
    ))
}

// ---------------------------------------------------------------------------
// Multi-Object ELF `SHT_GROUP` (`GRP_COMDAT`) & `STB_WEAK` Deduplication
// ---------------------------------------------------------------------------

/// Result of cross-object ELF64 COMDAT group and `STB_WEAK` symbol deduplication.
#[derive(Debug, Default)]
pub(crate) struct ElfDedupPlan {
    pub(crate) skipped_sections: FxHashSet<(usize, SectionIndex)>,
    pub(crate) skipped_symbols: FxHashSet<(usize, SymbolIndex)>,
    /// Primary global/weak symbol name defined in a skipped COMDAT section (used to
    /// redirect section-relative relocations referencing a skipped COMDAT section).
    pub(crate) skipped_sec_leaders: FxHashMap<(usize, SectionIndex), String>,
}

/// Deduplicate `SHT_GROUP` (`GRP_COMDAT`) section groups and `STB_WEAK` symbol
/// definitions across multiple delta ELF64 `.o` objects.
pub(crate) fn plan_elf_comdat_and_weak_dedup(
    objs: &[ElfFile64<'_, Endianness>],
) -> ElfDedupPlan {
    let mut plan = ElfDedupPlan::default();

    // 1. Deduplicate `SHT_GROUP` (`GRP_COMDAT`) groups: first group with a given signature wins.
    let mut seen_groups: FxHashSet<String> = FxHashSet::default();
    for (obj_idx, obj) in objs.iter().enumerate() {
        for comdat in obj.comdats() {
            let Ok(group_name) = comdat.name() else {
                continue;
            };
            if group_name.is_empty() {
                continue;
            }
            if seen_groups.insert(group_name.to_string()) {
                continue;
            }
            let member_secs: Vec<SectionIndex> = comdat.sections().collect();
            for &sec_idx in &member_secs {
                plan.skipped_sections.insert((obj_idx, sec_idx));
                plan.skipped_sec_leaders
                    .entry((obj_idx, sec_idx))
                    .or_insert_with(|| group_name.to_string());
            }
            for sym in obj.symbols() {
                let Some(sec_idx) = sym.section_index() else {
                    continue;
                };
                if !plan.skipped_sections.contains(&(obj_idx, sec_idx)) {
                    continue;
                }
                if sym.kind() == SymbolKind::Section || sym.kind() == SymbolKind::File {
                    continue;
                }
                plan.skipped_symbols.insert((obj_idx, sym.index()));
                if (sym.is_global() || sym.is_weak())
                    && let Ok(sname) = sym.name()
                    && !sname.is_empty()
                {
                    plan.skipped_sec_leaders
                        .insert((obj_idx, sec_idx), sname.to_string());
                }
            }
        }
    }

    // 2. Deduplicate `STB_WEAK` definitions (strong overrides weak; first weak wins ties).
    struct Candidate {
        obj_idx: usize,
        sec_idx: SectionIndex,
        sym_idx: SymbolIndex,
        is_strong: bool,
        sole_in_sec: bool,
    }
    let mut by_name: FxHashMap<String, Vec<Candidate>> = FxHashMap::default();
    for (obj_idx, obj) in objs.iter().enumerate() {
        let mut sec_def_counts: FxHashMap<SectionIndex, usize> = FxHashMap::default();
        for sym in obj.symbols() {
            let Some(sec_idx) = sym.section_index() else {
                continue;
            };
            if plan.skipped_sections.contains(&(obj_idx, sec_idx))
                || plan.skipped_symbols.contains(&(obj_idx, sym.index()))
                || !sym.is_definition()
                || sym.kind() == SymbolKind::Section
                || sym.kind() == SymbolKind::File
            {
                continue;
            }
            if let Ok(name) = sym.name()
                && !name.is_empty()
                && !name.starts_with(".L")
            {
                *sec_def_counts.entry(sec_idx).or_insert(0) += 1;
            }
        }
        for sym in obj.symbols() {
            let Some(sec_idx) = sym.section_index() else {
                continue;
            };
            if plan.skipped_sections.contains(&(obj_idx, sec_idx))
                || plan.skipped_symbols.contains(&(obj_idx, sym.index()))
                || !sym.is_definition()
                || sym.kind() == SymbolKind::Section
                || sym.kind() == SymbolKind::File
                || (!sym.is_global() && !sym.is_weak())
            {
                continue;
            }
            let Ok(name) = sym.name() else { continue };
            if name.is_empty() || name.starts_with(".L") {
                continue;
            }
            let sole_in_sec = sec_def_counts.get(&sec_idx).copied().unwrap_or(0) == 1;
            by_name.entry(name.to_string()).or_default().push(Candidate {
                obj_idx,
                sec_idx,
                sym_idx: sym.index(),
                is_strong: !sym.is_weak(),
                sole_in_sec,
            });
        }
    }

    for (name, cands) in by_name {
        if cands.len() <= 1 || cands.iter().all(|c| c.is_strong) {
            continue;
        }
        let winner_idx = cands.iter().position(|c| c.is_strong).unwrap_or(0);
        for (idx, cand) in cands.iter().enumerate() {
            if idx == winner_idx {
                continue;
            }
            plan.skipped_symbols.insert((cand.obj_idx, cand.sym_idx));
            if cand.sole_in_sec {
                plan.skipped_sections.insert((cand.obj_idx, cand.sec_idx));
                plan.skipped_sec_leaders
                    .insert((cand.obj_idx, cand.sec_idx), name.clone());
            }
        }
    }

    plan
}

// ---------------------------------------------------------------------------
// Shared Prepared & On-Demand ELF64 `.wz.patch` / `.wz.data` Insertion
// ---------------------------------------------------------------------------

/// Append page-aligned `.wz.patch` (RX) and `.wz.data` (RW) `PT_LOAD` segments
/// (plus optional `.wz.symidx` metadata section) to an unprepared ELF64 image.
///
/// Uses in-place program-header table slack when available, or relocates the
/// program-header table into the new RX `PT_LOAD` when safe. When `on_demand`
/// is `true`, fails closed if no safe PHDR slot exists (e.g., dynamically linked
/// binary lacking both in-place PHDR slack and a `PT_PHDR` entry).
pub(crate) fn append_elf_slack_segments(
    buf: &mut Vec<u8>,
    info: &Elf64Info,
    patch_text_size: usize,
    patch_data_size: usize,
    symidx_bytes: Option<&[u8]>,
    on_demand: bool,
) -> Result<(), String> {
    if info.wz_patch_shndx.is_some() || info.wz_data_shndx.is_some() {
        return Err("ELF64 binary already contains partial .wz.patch/.wz.data slack".into());
    }
    let last_load_idx = info
        .phdrs
        .iter()
        .rposition(|p| p.p_type == elf::PT_LOAD)
        .ok_or_else(|| "ELF64 binary has no PT_LOAD segment for .wz.patch insertion".to_string())?;
    let mut max_vaddr_end = ELF_PAGE_SIZE;
    for p in info.phdrs.iter().filter(|p| p.p_type == elf::PT_LOAD) {
        let seg_end = p
            .p_vaddr
            .checked_add(p.p_memsz)
            .ok_or_else(|| "ELF64 PT_LOAD vaddr + memsz overflow".to_string())?;
        let aligned = seg_end
            .checked_add(ELF_PAGE_SIZE - 1)
            .map(|v| v & !(ELF_PAGE_SIZE - 1))
            .ok_or_else(|| "ELF64 aligned PT_LOAD vaddr overflow".to_string())?;
        max_vaddr_end = max_vaddr_end.max(aligned);
    }

    let new_phnum_usize = (info.e_phnum as usize) + 2;
    let new_phnum = u16::try_from(new_phnum_usize).map_err(|_| {
        "ELF64 binary is not prepared with .wz.patch slack segment (e_phnum overflow)".to_string()
    })?;
    let new_ph_bytes = (new_phnum_usize * ELF64_PHDR_SIZE) as u64;
    let old_ph_end = info.e_phoff + (info.e_phnum as u64) * (ELF64_PHDR_SIZE as u64);
    let new_ph_end_inplace = info.e_phoff + new_ph_bytes;

    let can_expand_phdr_in_place = {
        let no_section_overlap = info.shdrs.iter().all(|s| {
            s.sh_type == elf::SHT_NULL
                || s.sh_type == elf::SHT_NOBITS
                || s.sh_offset < info.e_phoff
                || s.sh_offset >= new_ph_end_inplace
        });
        let zero_padding = (new_ph_end_inplace as usize) <= buf.len()
            && buf[old_ph_end as usize..new_ph_end_inplace as usize]
                .iter()
                .all(|&b| b == 0);
        let covered_by_load = info.phdrs.iter().any(|p| {
            p.p_type == elf::PT_LOAD
                && info.e_phoff >= p.p_offset
                && new_ph_end_inplace <= p.p_offset.saturating_add(p.p_filesz)
        });
        no_section_overlap && zero_padding && covered_by_load
    };

    if on_demand && !can_expand_phdr_in_place {
        let has_pt_phdr = info.phdrs.iter().any(|p| p.p_type == elf::PT_PHDR);
        let is_dynamic = info
            .phdrs
            .iter()
            .any(|p| p.p_type == PT_INTERP || p.p_type == PT_DYNAMIC);
        if (!has_pt_phdr && is_dynamic) || info.e_phoff < ELF64_EHDR_SIZE as u64 {
            return Err(
                "ELF64 binary is not prepared with .wz.patch slack segment and has no safe PHDR slot for on-demand insertion"
                    .into(),
            );
        }
    }

    let extra_eh_hdr_sz = info
        .phdrs
        .iter()
        .find(|p| p.p_type == elf::PT_GNU_EH_FRAME)
        .map_or(0, |p| p.p_filesz);
    let patch_code_size = align_up_u64(
        (patch_text_size as u64).saturating_add(extra_eh_hdr_sz),
        ELF_PAGE_SIZE,
    )
    .max(ELF_PAGE_SIZE);
    let extra_rela_sz = if info.e_type == elf::ET_DYN {
        existing_dt_rela_size(buf, &info.phdrs)
    } else {
        0
    };
    let data_seg_size = align_up_u64(
        (patch_data_size as u64).saturating_add(extra_rela_sz),
        ELF_PAGE_SIZE,
    )
    .max(ELF_PAGE_SIZE);

    let append_base = align_up_u64(buf.len() as u64, ELF_PAGE_SIZE);
    let patch_seg_fileoff = append_base;
    let patch_seg_vaddr = max_vaddr_end;

    let (new_phoff, phdr_reserved) = if can_expand_phdr_in_place {
        (info.e_phoff, 0u64)
    } else {
        (patch_seg_fileoff, align_up_u64(new_ph_bytes, ELF_PAGE_SIZE))
    };

    let patch_sec_fileoff = patch_seg_fileoff + phdr_reserved;
    let patch_sec_vaddr = patch_seg_vaddr + phdr_reserved;
    let patch_seg_size = align_up_u64(phdr_reserved + patch_code_size, ELF_PAGE_SIZE);

    let data_seg_fileoff = patch_seg_fileoff + patch_seg_size;
    let data_seg_vaddr = patch_seg_vaddr + patch_seg_size;

    let mut new_phdrs = info.phdrs.clone();
    for p in &mut new_phdrs {
        if p.p_type == elf::PT_PHDR {
            if !can_expand_phdr_in_place {
                p.p_offset = patch_seg_fileoff;
                p.p_vaddr = patch_seg_vaddr;
                p.p_paddr = patch_seg_vaddr;
            }
            p.p_filesz = new_ph_bytes;
            p.p_memsz = new_ph_bytes;
        }
    }
    let rx_load = ElfPhdr {
        p_type: elf::PT_LOAD,
        p_flags: elf::PF_R | elf::PF_X,
        p_offset: patch_seg_fileoff,
        p_vaddr: patch_seg_vaddr,
        p_paddr: patch_seg_vaddr,
        p_filesz: patch_seg_size,
        p_memsz: patch_seg_size,
        p_align: ELF_PAGE_SIZE,
    };
    let rw_load = ElfPhdr {
        p_type: elf::PT_LOAD,
        p_flags: elf::PF_R | elf::PF_W,
        p_offset: data_seg_fileoff,
        p_vaddr: data_seg_vaddr,
        p_paddr: data_seg_vaddr,
        p_filesz: data_seg_size,
        p_memsz: data_seg_size,
        p_align: ELF_PAGE_SIZE,
    };
    new_phdrs.insert(last_load_idx + 1, rw_load);
    new_phdrs.insert(last_load_idx + 1, rx_load);

    buf.resize(patch_sec_fileoff as usize, 0);
    buf.resize((patch_seg_fileoff + patch_seg_size) as usize, 0xCC);
    buf.resize((data_seg_fileoff + data_seg_size) as usize, 0);

    for (idx, phdr) in new_phdrs.iter().enumerate() {
        let o = (new_phoff as usize) + idx * ELF64_PHDR_SIZE;
        buf[o..o + ELF64_PHDR_SIZE].copy_from_slice(&phdr.encode());
    }

    let symidx_loc = if let Some(sbytes) = symidx_bytes {
        let off = align_up_usize(buf.len(), 8);
        buf.resize(off, 0);
        buf.extend_from_slice(sbytes);
        Some((off as u64, sbytes.len() as u64))
    } else {
        None
    };

    let shstr_idx = info.shstrndx;
    let orig_shstr_off = info.shdrs[shstr_idx].sh_offset as usize;
    let orig_shstr_sz = info.shdrs[shstr_idx].sh_size as usize;
    let mut new_shstrtab = buf[orig_shstr_off..orig_shstr_off + orig_shstr_sz].to_vec();
    if new_shstrtab.last() != Some(&0) {
        new_shstrtab.push(0);
    }
    let patch_name_off = new_shstrtab.len() as u32;
    new_shstrtab.extend_from_slice(WZ_PATCH_SECTION.as_bytes());
    new_shstrtab.push(0);
    let data_name_off = new_shstrtab.len() as u32;
    new_shstrtab.extend_from_slice(WZ_DATA_SECTION.as_bytes());
    new_shstrtab.push(0);
    let symidx_name_off = if symidx_loc.is_some() {
        let off = new_shstrtab.len() as u32;
        new_shstrtab.extend_from_slice(WZ_SYMIDX_SECTION.as_bytes());
        new_shstrtab.push(0);
        Some(off)
    } else {
        None
    };

    let new_shstr_fileoff = buf.len() as u64;
    let new_shstr_size = new_shstrtab.len() as u64;
    buf.extend_from_slice(&new_shstrtab);

    let mut new_shdrs = info.shdrs.clone();
    new_shdrs[shstr_idx].sh_offset = new_shstr_fileoff;
    new_shdrs[shstr_idx].sh_size = new_shstr_size;

    new_shdrs.push(ElfShdr {
        name: WZ_PATCH_SECTION.to_string(),
        sh_name: patch_name_off,
        sh_type: elf::SHT_PROGBITS,
        sh_flags: (elf::SHF_ALLOC | elf::SHF_EXECINSTR) as u64,
        sh_addr: patch_sec_vaddr,
        sh_offset: patch_sec_fileoff,
        sh_size: patch_code_size,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: ELF_PAGE_SIZE,
        sh_entsize: 0,
    });
    new_shdrs.push(ElfShdr {
        name: WZ_DATA_SECTION.to_string(),
        sh_name: data_name_off,
        sh_type: elf::SHT_PROGBITS,
        sh_flags: (elf::SHF_ALLOC | elf::SHF_WRITE) as u64,
        sh_addr: data_seg_vaddr,
        sh_offset: data_seg_fileoff,
        sh_size: data_seg_size,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: ELF_PAGE_SIZE,
        sh_entsize: 0,
    });
    if let (Some((s_off, s_len)), Some(s_name)) = (symidx_loc, symidx_name_off) {
        new_shdrs.push(ElfShdr {
            name: WZ_SYMIDX_SECTION.to_string(),
            sh_name: s_name,
            sh_type: elf::SHT_PROGBITS,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: s_off,
            sh_size: s_len,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 8,
            sh_entsize: 0,
        });
    }

    let (e_shnum_field, e_shstrndx_field) = if new_shdrs.len() >= elf::SHN_LORESERVE as usize {
        new_shdrs[0].sh_size = new_shdrs.len() as u64;
        let shstr_field = if shstr_idx >= elf::SHN_LORESERVE as usize {
            new_shdrs[0].sh_link = shstr_idx as u32;
            elf::SHN_XINDEX
        } else {
            new_shdrs[0].sh_link = 0;
            shstr_idx as u16
        };
        (0u16, shstr_field)
    } else {
        new_shdrs[0].sh_size = 0;
        new_shdrs[0].sh_link = 0;
        (new_shdrs.len() as u16, shstr_idx as u16)
    };

    let new_shoff = align_up_usize(buf.len(), 8);
    buf.resize(new_shoff, 0);
    for shdr in &new_shdrs {
        buf.extend_from_slice(&shdr.encode());
    }

    write_le_u64(buf, 32, new_phoff);
    write_le_u64(buf, 40, new_shoff as u64);
    write_le_u16(buf, 56, new_phnum);
    write_le_u16(buf, 60, e_shnum_field);
    write_le_u16(buf, 62, e_shstrndx_field);
    Ok(())
}

// ---------------------------------------------------------------------------
// PIE & Non-PIE Wide Trampoline Encoder (Wiring `encode_indirect_rip_stub`)
// ---------------------------------------------------------------------------

/// Encode an x86-64 entry trampoline at `old_vaddr` jumping to `new_vaddr`:
/// - 5-byte `E9 rel32` when `!wide_mode` and displacement fits in `i32` (`slot_size >= 5`).
/// - Non-PIE wide: 14-byte `FF 25 00 00 00 00 <u64 target>` (`slot_size >= 14`).
/// - PIE wide (`> ±2 GiB` or `wide_mode`):
///   1. Preferred: 6-byte `FF 25 <disp32>` ([`encode_indirect_rip_stub`]) pointing to a fresh
///      8-byte `R_X86_64_RELATIVE`-relocated pointer slot in `.wz.data` (`slot_size >= 6`).
///   2. Fallback when `.wz.data` is unreachable (`> ±2 GiB`) and `slot_size >= 14`:
///      14-byte in-slot `FF 25 00 00 00 00 <u64 target>` with an `R_X86_64_RELATIVE` entry
///      at `old_vaddr + 6`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_elf_trampoline_for_patch(
    old_vaddr: u64,
    new_vaddr: u64,
    old_slot_size: usize,
    is_pie: bool,
    wide_mode: bool,
    wz_data: Option<(u64, usize)>,
    data_buf: &mut Vec<u8>,
    pie_relatives: &mut Vec<(u64, u64)>,
) -> Result<Vec<u8>, String> {
    if old_slot_size < 5 {
        return Err(format!(
            "function slot too small ({old_slot_size}B) for trampoline"
        ));
    }
    if let Ok(tramp) =
        encode_x86_64_trampoline_with_mode(old_vaddr, new_vaddr, old_slot_size, is_pie, wide_mode)
    {
        return Ok(tramp);
    }
    if !is_pie {
        return encode_x86_64_trampoline_with_mode(
            old_vaddr,
            new_vaddr,
            old_slot_size,
            false,
            wide_mode,
        );
    }
    // PIE wide path: first try 6-byte `encode_indirect_rip_stub` via an 8-byte slot in `.wz.data`.
    if old_slot_size >= 6
        && let Some((wz_data_vaddr, wz_data_cap)) = wz_data
    {
        let slot_off = align_up_usize(data_buf.len(), 8);
        if slot_off
            .checked_add(8)
            .is_some_and(|end| end <= wz_data_cap)
        {
            let ptr_slot_vaddr = wz_data_vaddr + slot_off as u64;
            if let Ok(stub) = encode_indirect_rip_stub(old_vaddr, ptr_slot_vaddr) {
                data_buf.resize(slot_off, 0);
                data_buf.extend_from_slice(&new_vaddr.to_le_bytes());
                pie_relatives.push((ptr_slot_vaddr, new_vaddr));
                return Ok(stub.to_vec());
            }
        }
    }
    // Secondary PIE wide path: 14-byte in-slot `ff 25 00 00 00 00 <u64>` + `R_X86_64_RELATIVE`.
    if old_slot_size >= 14 {
        let reloc_vaddr = old_vaddr
            .checked_add(6)
            .ok_or_else(|| "PIE wide trampoline reloc vaddr overflow".to_string())?;
        pie_relatives.push((reloc_vaddr, new_vaddr));
        return Ok(encode_wide_absolute_stub(new_vaddr).to_vec());
    }
    Err(format!(
        "function slot too small ({old_slot_size}B) for PIE wide trampoline from {old_vaddr:#x} to {new_vaddr:#x}"
    ))
}
