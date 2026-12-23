//! Clean-room Linux ELF64 x86-64 slack-segment and trampoline binary patcher.
//!
//! Supports full non-leaf function hot-patching on ELF64 x86-64 executables and
//! PIE binaries (`ET_EXEC` and `ET_DYN` with non-zero entry point):
//! - Base preparation ([`prepare_patchable_elf_base`]) appends page-aligned
//!   `PT_LOAD` slack segments without moving any existing `PT_LOAD` virtual
//!   address or file offset:
//!   - `.wz.patch` (default 1 MiB, `PF_R | PF_X`, filled with `0xCC` `int3`):
//!     patched function machine code and reloc-free read-only constants
//!   - `.wz.data` (default 256 KiB, `PF_R | PF_W`, zero-filled):
//!     relocatable read-only/pointer data for fixed-base `ET_EXEC` binaries
//!   - `.wz.symidx` (non-`SHF_ALLOC` metadata section + `.prepared.symidx`
//!     sidecar): sorted-by-hash `WZELFSY1` symbol index for O(K log N) lookups
//! - Patching ([`patch_elf_x86_64`] / [`patch_elf_x86_64_with_roots`]) parses
//!   delta ELF64 relocatable `.o` objects:
//!   - Functions that fit in their existing `.text` slot without local rodata
//!     or newly synthesized helpers are overwritten in-place (or skipped when
//!     byte-identical).
//!   - Growing functions, functions referencing local `.rodata`, and newly
//!     defined helpers are placed into `.wz.patch`, with 5-byte `E9 rel32`
//!     entry trampolines (or 14-byte indirect `jmp [rip+0]` for `ET_EXEC`
//!     beyond ±2 GiB) written at each replaced `.text` entry point.
//!   - Resolves `R_X86_64_PC32`, `R_X86_64_PLT32`, `R_X86_64_GOTPCREL`,
//!     `R_X86_64_GOTPCRELX`, `R_X86_64_REX_GOTPCRELX` (with safe `MOV` -> `LEA`
//!     relaxation for defined symbols), and (`ET_EXEC` only) `R_X86_64_64`,
//!     `R_X86_64_32`, `R_X86_64_32S`.
//!
//! Strictly fail-closed: any missing root, aliased entry address, undersized
//! trampoline slot, unresolved external symbol, mutable `.data`/`.bss`/TLS or
//! unknown custom section, unsupported relocation (including `R_X86_64_64` in
//! PIE), or slack exhaustion returns [`PatchOutcome::Fallback`] without
//! modifying the target binary.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use object::elf;
use object::read::elf::ElfFile64;
use object::{
    Architecture, Endianness, Object as _, ObjectKind, ObjectSection as _, ObjectSymbol as _,
    RelocationFlags, RelocationTarget, SectionIndex, SectionKind, SymbolKind,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::PatchError;
use crate::arm64_macho::{PatchOutcome, PatchReport, file_source_stamp, fnv1a_64};
pub use crate::eh_frame::EhFrameDeltaInfo;
use crate::eh_frame::{
    DW_EH_PE_ABSPTR, DW_EH_PE_PCREL, EH_FRAME_TRAILER_LEN, ParsedEhFrame, parse_eh_frame,
    patch_fde_cie_ptr, patch_fde_pc_begin,
};

const ELF_PAGE_SIZE: u64 = 0x1000;
const ELF64_EHDR_SIZE: usize = 64;
const ELF64_PHDR_SIZE: usize = 56;
const ELF64_SHDR_SIZE: usize = 64;
const ELF64_SYM_SIZE: usize = 24;
const ELF64_RELA_SIZE: usize = 24;

/// Default RX slack capacity reserved in `.wz.patch` (1 MiB).
pub const ELF_PATCH_TEXT_SIZE: usize = 1024 * 1024;
/// Default RW slack capacity reserved in `.wz.data` (256 KiB).
pub const ELF_PATCH_DATA_SIZE: usize = 256 * 1024;

pub(crate) const WZ_PATCH_SECTION: &str = ".wz.patch";
pub(crate) const WZ_DATA_SECTION: &str = ".wz.data";
pub(crate) const WZ_SYMIDX_SECTION: &str = ".wz.symidx";

pub(crate) const ELF_SYMIDX_MAGIC: &[u8; 8] = b"WZELFSY1";
pub(crate) const ELF_SYMIDX_HEADER_LEN: usize = 32;
pub(crate) const ELF_SYMIDX_ENTRY_LEN: usize = 32;

pub(crate) const ELF_SYM_FLAG_IN_TEXT: u16 = 1 << 0;
pub(crate) const ELF_SYM_FLAG_ALIASED_TEXT: u16 = 1 << 1;

// ---------------------------------------------------------------------------
// Little-endian binary helpers
// ---------------------------------------------------------------------------

#[inline]
fn read_le_u16(buf: &[u8], off: usize) -> Result<u16, String> {
    let b: [u8; 2] = buf
        .get(off..off + 2)
        .ok_or_else(|| format!("ELF64 out-of-bounds u16 read at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u16::from_le_bytes(b))
}

#[inline]
fn read_le_u32(buf: &[u8], off: usize) -> Result<u32, String> {
    let b: [u8; 4] = buf
        .get(off..off + 4)
        .ok_or_else(|| format!("ELF64 out-of-bounds u32 read at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u32::from_le_bytes(b))
}

#[inline]
fn read_le_u64(buf: &[u8], off: usize) -> Result<u64, String> {
    let b: [u8; 8] = buf
        .get(off..off + 8)
        .ok_or_else(|| format!("ELF64 out-of-bounds u64 read at {off:#x}"))?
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
fn write_le_u64(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn align_up_u64(v: u64, align: u64) -> u64 {
    if align <= 1 {
        return v;
    }
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    (v + mask) & !mask
}

#[inline]
fn align_up_usize(v: usize, align: usize) -> usize {
    if align <= 1 {
        return v;
    }
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    (v + mask) & !mask
}

fn cstr_at(buf: &[u8], off: usize) -> &str {
    let Some(slice) = buf.get(off..) else {
        return "";
    };
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    std::str::from_utf8(&slice[..end]).unwrap_or("")
}

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn write_atomic_exec(path: &Path, bytes: &[u8], perm_source: Option<&Path>) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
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
// Raw ELF64 Program Header / Section Header / Symbol Table Parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) struct ElfPhdr {
    pub(crate) p_type: u32,
    pub(crate) p_flags: u32,
    pub(crate) p_offset: u64,
    pub(crate) p_vaddr: u64,
    pub(crate) p_paddr: u64,
    pub(crate) p_filesz: u64,
    pub(crate) p_memsz: u64,
    pub(crate) p_align: u64,
}

impl ElfPhdr {
    fn parse(buf: &[u8], off: usize) -> Result<Self, String> {
        Ok(Self {
            p_type: read_le_u32(buf, off)?,
            p_flags: read_le_u32(buf, off + 4)?,
            p_offset: read_le_u64(buf, off + 8)?,
            p_vaddr: read_le_u64(buf, off + 16)?,
            p_paddr: read_le_u64(buf, off + 24)?,
            p_filesz: read_le_u64(buf, off + 32)?,
            p_memsz: read_le_u64(buf, off + 40)?,
            p_align: read_le_u64(buf, off + 48)?,
        })
    }

    fn encode(&self) -> [u8; ELF64_PHDR_SIZE] {
        let mut out = [0u8; ELF64_PHDR_SIZE];
        write_le_u32(&mut out, 0, self.p_type);
        write_le_u32(&mut out, 4, self.p_flags);
        write_le_u64(&mut out, 8, self.p_offset);
        write_le_u64(&mut out, 16, self.p_vaddr);
        write_le_u64(&mut out, 24, self.p_paddr);
        write_le_u64(&mut out, 32, self.p_filesz);
        write_le_u64(&mut out, 40, self.p_memsz);
        write_le_u64(&mut out, 48, self.p_align);
        out
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ElfShdr {
    pub(crate) name: String,
    pub(crate) sh_name: u32,
    pub(crate) sh_type: u32,
    pub(crate) sh_flags: u64,
    pub(crate) sh_addr: u64,
    pub(crate) sh_offset: u64,
    pub(crate) sh_size: u64,
    pub(crate) sh_link: u32,
    pub(crate) sh_info: u32,
    pub(crate) sh_addralign: u64,
    pub(crate) sh_entsize: u64,
}

impl ElfShdr {
    fn parse(buf: &[u8], off: usize) -> Result<Self, String> {
        Ok(Self {
            name: String::new(),
            sh_name: read_le_u32(buf, off)?,
            sh_type: read_le_u32(buf, off + 4)?,
            sh_flags: read_le_u64(buf, off + 8)?,
            sh_addr: read_le_u64(buf, off + 16)?,
            sh_offset: read_le_u64(buf, off + 24)?,
            sh_size: read_le_u64(buf, off + 32)?,
            sh_link: read_le_u32(buf, off + 40)?,
            sh_info: read_le_u32(buf, off + 44)?,
            sh_addralign: read_le_u64(buf, off + 48)?,
            sh_entsize: read_le_u64(buf, off + 56)?,
        })
    }

    fn encode(&self) -> [u8; ELF64_SHDR_SIZE] {
        let mut out = [0u8; ELF64_SHDR_SIZE];
        write_le_u32(&mut out, 0, self.sh_name);
        write_le_u32(&mut out, 4, self.sh_type);
        write_le_u64(&mut out, 8, self.sh_flags);
        write_le_u64(&mut out, 16, self.sh_addr);
        write_le_u64(&mut out, 24, self.sh_offset);
        write_le_u64(&mut out, 32, self.sh_size);
        write_le_u32(&mut out, 40, self.sh_link);
        write_le_u32(&mut out, 44, self.sh_info);
        write_le_u64(&mut out, 48, self.sh_addralign);
        write_le_u64(&mut out, 56, self.sh_entsize);
        out
    }
}

#[derive(Debug, Clone)]
pub(crate) struct ElfTextSlot {
    pub(crate) vaddr: u64,
    pub(crate) fileoff: usize,
    pub(crate) st_size: u64,
    pub(crate) slot_size: usize,
    pub(crate) aliased: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct Elf64Info {
    pub(crate) e_type: u16,
    pub(crate) e_machine: u16,
    pub(crate) e_phoff: u64,
    pub(crate) e_phnum: u16,
    pub(crate) e_shstrndx: u16,
    pub(crate) phdrs: Vec<ElfPhdr>,
    pub(crate) shdrs: Vec<ElfShdr>,
    pub(crate) text_shndx: usize,
    pub(crate) wz_patch_shndx: Option<usize>,
    pub(crate) wz_data_shndx: Option<usize>,
    /// Defined non-file/non-section symbols -> (vaddr, st_size).
    pub(crate) sym_addrs: FxHashMap<String, (u64, u64)>,
    /// Defined `.text` symbols -> exact slot metadata.
    pub(crate) text_slots: FxHashMap<String, ElfTextSlot>,
    /// Verified PLT stubs for dynamic symbols -> stub vaddr.
    pub(crate) plt_addrs: FxHashMap<String, u64>,
    /// GOT slot addresses for dynamic/global symbols -> GOT entry vaddr.
    pub(crate) got_addrs: FxHashMap<String, u64>,
}

impl Elf64Info {
    /// Parse an ELF64 executable/PIE (accepting either `EM_X86_64` or `EM_AARCH64`
    /// when `require_x86_64` is `false`, so [`crate::BaseBinarySymbols`] can inspect
    /// both Linux architectures).
    pub(crate) fn parse(buf: &[u8], require_x86_64: bool) -> Result<Self, String> {
        if buf.len() < ELF64_EHDR_SIZE {
            return Err("ELF64 binary shorter than 64-byte header".into());
        }
        if &buf[0..4] != b"\x7fELF" {
            return Err("missing ELF magic".into());
        }
        if buf[4] != elf::ELFCLASS64 || buf[5] != elf::ELFDATA2LSB {
            return Err("expected 64-bit little-endian ELF".into());
        }
        let e_type = read_le_u16(buf, 16)?;
        let e_machine = read_le_u16(buf, 18)?;
        if require_x86_64 {
            if e_machine != elf::EM_X86_64 {
                return Err(format!("not x86-64 ELF (e_machine={e_machine})"));
            }
        } else if e_machine != elf::EM_X86_64 && e_machine != elf::EM_AARCH64 {
            return Err(format!("unsupported ELF architecture (e_machine={e_machine})"));
        }
        let e_entry = read_le_u64(buf, 24)?;
        if !(e_type == elf::ET_EXEC || (e_type == elf::ET_DYN && e_entry != 0)) {
            return Err(format!(
                "expected ELF executable or PIE (e_type={e_type}, e_entry={e_entry:#x})"
            ));
        }
        let e_phoff = read_le_u64(buf, 32)?;
        let e_shoff = read_le_u64(buf, 40)?;
        let e_phentsize = read_le_u16(buf, 54)? as usize;
        let e_phnum = read_le_u16(buf, 56)?;
        let e_shentsize = read_le_u16(buf, 58)? as usize;
        let e_shnum = read_le_u16(buf, 60)?;
        let e_shstrndx = read_le_u16(buf, 62)?;

        if e_phnum == 0 || e_phentsize != ELF64_PHDR_SIZE {
            return Err("ELF64 missing or non-standard program headers".into());
        }
        let ph_end = (e_phoff as usize)
            .checked_add((e_phnum as usize) * ELF64_PHDR_SIZE)
            .ok_or_else(|| "ELF64 program header table overflow".to_string())?;
        if ph_end > buf.len() {
            return Err("ELF64 program header table out of bounds".into());
        }
        let mut phdrs = Vec::with_capacity(e_phnum as usize);
        for i in 0..(e_phnum as usize) {
            phdrs.push(ElfPhdr::parse(buf, e_phoff as usize + i * ELF64_PHDR_SIZE)?);
        }

        if e_shoff == 0 || e_shnum == 0 || e_shentsize != ELF64_SHDR_SIZE {
            return Err("ELF64 missing or non-standard section headers".into());
        }
        let sh_end = (e_shoff as usize)
            .checked_add((e_shnum as usize) * ELF64_SHDR_SIZE)
            .ok_or_else(|| "ELF64 section header table overflow".to_string())?;
        if sh_end > buf.len() {
            return Err("ELF64 section header table out of bounds".into());
        }
        if (e_shstrndx as usize) >= (e_shnum as usize) {
            return Err("ELF64 invalid e_shstrndx".into());
        }
        let mut shdrs = Vec::with_capacity(e_shnum as usize);
        for i in 0..(e_shnum as usize) {
            shdrs.push(ElfShdr::parse(buf, e_shoff as usize + i * ELF64_SHDR_SIZE)?);
        }
        let shstr_off = shdrs[e_shstrndx as usize].sh_offset as usize;
        let shstr_size = shdrs[e_shstrndx as usize].sh_size as usize;
        if shstr_off.saturating_add(shstr_size) > buf.len() {
            return Err("ELF64 .shstrtab out of bounds".into());
        }
        let shstr_slice = &buf[shstr_off..shstr_off + shstr_size];
        for sh in &mut shdrs {
            if (sh.sh_name as usize) < shstr_slice.len() {
                sh.name = cstr_at(shstr_slice, sh.sh_name as usize).to_string();
            }
        }

        let text_shndx = shdrs
            .iter()
            .position(|s| {
                s.name == ".text"
                    && s.sh_type == elf::SHT_PROGBITS
                    && (s.sh_flags & (elf::SHF_EXECINSTR as u64)) != 0
            })
            .ok_or_else(|| "ELF64 binary has no executable .text section".to_string())?;
        let text = &shdrs[text_shndx];
        if (text.sh_offset as usize).saturating_add(text.sh_size as usize) > buf.len() {
            return Err("ELF64 .text section out of file bounds".into());
        }

        let wz_patch_shndx = shdrs.iter().position(|s| {
            s.name == WZ_PATCH_SECTION
                && s.sh_type == elf::SHT_PROGBITS
                && (s.sh_flags & (elf::SHF_EXECINSTR as u64)) != 0
                && (s.sh_offset as usize).saturating_add(s.sh_size as usize) <= buf.len()
                && phdrs.iter().any(|p| {
                    p.p_type == elf::PT_LOAD
                        && (p.p_flags & (elf::PF_R | elf::PF_X)) == (elf::PF_R | elf::PF_X)
                        && s.sh_addr >= p.p_vaddr
                        && s.sh_addr.saturating_add(s.sh_size) <= p.p_vaddr.saturating_add(p.p_filesz)
                })
        });
        let wz_data_shndx = shdrs.iter().position(|s| {
            s.name == WZ_DATA_SECTION
                && s.sh_type == elf::SHT_PROGBITS
                && (s.sh_flags & (elf::SHF_WRITE as u64)) != 0
                && (s.sh_offset as usize).saturating_add(s.sh_size as usize) <= buf.len()
                && phdrs.iter().any(|p| {
                    p.p_type == elf::PT_LOAD
                        && (p.p_flags & (elf::PF_R | elf::PF_W)) == (elf::PF_R | elf::PF_W)
                        && s.sh_addr >= p.p_vaddr
                        && s.sh_addr.saturating_add(s.sh_size) <= p.p_vaddr.saturating_add(p.p_filesz)
                })
        });

        let text_vaddr = text.sh_addr;
        let text_end = text.sh_addr.saturating_add(text.sh_size);
        let text_fileoff = text.sh_offset as usize;

        // Parse `.symtab` (primary) and defined symbols in `.dynsym` (fallback / dynamic defs).
        let mut sym_addrs: FxHashMap<String, (u64, u64)> = FxHashMap::default();
        let mut text_defs: Vec<(String, u64, u64)> = Vec::new();
        let mut seen_text_pairs: FxHashSet<(String, u64)> = FxHashSet::default();

        for sym_sh_type in [elf::SHT_SYMTAB, elf::SHT_DYNSYM] {
            for sh in &shdrs {
                if sh.sh_type != sym_sh_type {
                    continue;
                }
                let str_idx = sh.sh_link as usize;
                if str_idx >= shdrs.len() {
                    continue;
                }
                let str_sh = &shdrs[str_idx];
                let str_off = str_sh.sh_offset as usize;
                let str_sz = str_sh.sh_size as usize;
                if str_off.saturating_add(str_sz) > buf.len() {
                    continue;
                }
                let str_slice = &buf[str_off..str_off + str_sz];
                let sym_off = sh.sh_offset as usize;
                let sym_sz = sh.sh_size as usize;
                let entsize = if sh.sh_entsize == 0 {
                    ELF64_SYM_SIZE
                } else {
                    sh.sh_entsize as usize
                };
                if entsize < ELF64_SYM_SIZE || sym_off.saturating_add(sym_sz) > buf.len() {
                    continue;
                }
                let count = sym_sz / entsize;
                for i in 0..count {
                    let o = sym_off + i * entsize;
                    let st_name = read_le_u32(buf, o)? as usize;
                    let st_info = buf[o + 4];
                    let st_shndx = read_le_u16(buf, o + 6)?;
                    let st_value = read_le_u64(buf, o + 8)?;
                    let st_size = read_le_u64(buf, o + 16)?;
                    let st_type = st_info & 0x0F;
                    if st_shndx == elf::SHN_UNDEF
                        || st_type == elf::STT_FILE
                        || st_type == elf::STT_SECTION
                    {
                        continue;
                    }
                    if st_name >= str_slice.len() {
                        continue;
                    }
                    let name = cstr_at(str_slice, st_name);
                    if name.is_empty() {
                        continue;
                    }
                    sym_addrs
                        .entry(name.to_string())
                        .or_insert((st_value, st_size));
                    let in_text = (st_shndx as usize == text_shndx)
                        && st_value >= text_vaddr
                        && st_value < text_end;
                    if in_text && seen_text_pairs.insert((name.to_string(), st_value)) {
                        text_defs.push((name.to_string(), st_value, st_size));
                    }
                }
            }
        }

        // Compute text slot bounds and detect aliased addresses (two distinct names at one vaddr).
        let mut addr_counts: FxHashMap<u64, usize> = FxHashMap::default();
        let mut unique_addrs: Vec<u64> = Vec::with_capacity(text_defs.len());
        for (_, vaddr, _) in &text_defs {
            *addr_counts.entry(*vaddr).or_insert(0) += 1;
            unique_addrs.push(*vaddr);
        }
        unique_addrs.sort_unstable();
        unique_addrs.dedup();

        let mut text_slots: FxHashMap<String, ElfTextSlot> = FxHashMap::default();
        for (name, vaddr, st_size) in text_defs {
            let next_addr = match unique_addrs.binary_search(&vaddr) {
                Ok(idx) if idx + 1 < unique_addrs.len() => unique_addrs[idx + 1],
                _ => text_end,
            };
            let gap = next_addr.saturating_sub(vaddr);
            let effective_slot = if st_size > 0 { st_size.min(gap) } else { gap };
            let fileoff = text_fileoff + (vaddr - text_vaddr) as usize;
            let aliased = addr_counts.get(&vaddr).copied().unwrap_or(0) > 1;
            text_slots.insert(
                name,
                ElfTextSlot {
                    vaddr,
                    fileoff,
                    st_size,
                    slot_size: effective_slot as usize,
                    aliased,
                },
            );
        }

        // Parse GOT slots (`.rela.dyn` / `.rela.plt`) and verified PLT stubs (`.plt` / `.plt.sec`).
        let mut got_addrs: FxHashMap<String, u64> = FxHashMap::default();
        let mut plt_addrs: FxHashMap<String, u64> = FxHashMap::default();
        let mut jump_slots: Vec<(String, u64)> = Vec::new();

        for sh in &shdrs {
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
                }
            }
        }

        // Verify x86-64 PLT stubs by decoding `jmp [rip + disp32]` (with optional `endbr64`)
        // against the exact `R_X86_64_JUMP_SLOT` GOT address.
        if e_machine == elf::EM_X86_64 && !jump_slots.is_empty() {
            let got_to_name: FxHashMap<u64, &str> = jump_slots
                .iter()
                .map(|(name, got)| (*got, name.as_str()))
                .collect();
            for plt_name in [".plt.sec", ".plt"] {
                if let Some(plt_sh) = shdrs.iter().find(|s| s.name == plt_name) {
                    let off = plt_sh.sh_offset as usize;
                    let sz = plt_sh.sh_size as usize;
                    if off.saturating_add(sz) > buf.len() {
                        continue;
                    }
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
                        } else if slice[cur] == 0xFF && slice[cur + 1] == 0x25 {
                            Some(cur)
                        } else {
                            None
                        };
                        if let Some(jp) = jmp_pos {
                            let disp = i32::from_le_bytes(
                                slice[jp + 2..jp + 6].try_into().unwrap(),
                            ) as i64;
                            let next_rip = plt_sh.sh_addr + (jp + 6) as u64;
                            if let Ok(target_got) = u64::try_from((next_rip as i128) + (disp as i128))
                                && let Some(&sym_name) = got_to_name.get(&target_got)
                            {
                                plt_addrs.entry(sym_name.to_string()).or_insert(stub_vaddr);
                            }
                        }
                        cur += 16;
                    }
                }
            }
        }

        Ok(Self {
            e_type,
            e_machine,
            e_phoff,
            e_phnum,
            e_shstrndx,
            phdrs,
            shdrs,
            text_shndx,
            wz_patch_shndx,
            wz_data_shndx,
            sym_addrs,
            text_slots,
            plt_addrs,
            got_addrs,
        })
    }

    pub(crate) fn text_section(&self) -> &ElfShdr {
        &self.shdrs[self.text_shndx]
    }

    pub(crate) fn wz_patch_section(&self) -> Option<&ElfShdr> {
        self.wz_patch_shndx.map(|idx| &self.shdrs[idx])
    }

    pub(crate) fn wz_data_section(&self) -> Option<&ElfShdr> {
        self.wz_data_shndx.map(|idx| &self.shdrs[idx])
    }
}

// ---------------------------------------------------------------------------
// `WZELFSY1` Compact Sorted-Hash Symbol Index Builder
// ---------------------------------------------------------------------------

fn build_elf_symbol_index(info: &Elf64Info) -> Result<Vec<u8>, String> {
    struct RawEntry {
        hash: u64,
        str_off: u32,
        str_len: u16,
        flags: u16,
        vaddr: u64,
        st_size: u32,
        slot_size: u32,
    }

    let mut strtab: Vec<u8> = Vec::with_capacity(info.sym_addrs.len() * 32);
    let mut entries: Vec<RawEntry> = Vec::with_capacity(info.sym_addrs.len());

    // Deterministic order before hash sort.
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

    entries.sort_unstable_by_key(|e| e.hash);
    let count =
        u32::try_from(entries.len()).map_err(|_| "ELF symbol index exceeds u32 count".to_string())?;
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

// ---------------------------------------------------------------------------
// Base Binary Preparation (`.wz.patch`, `.wz.data`, `.wz.symidx` + `PT_LOAD`)
// ---------------------------------------------------------------------------

/// Prepare a patchable ELF64 x86-64 base executable (`dst_prepared`) with the
/// default 1 MiB `.wz.patch` RX segment, 256 KiB `.wz.data` RW segment, and
/// `.wz.symidx` (`WZELFSY1`) symbol index metadata (plus `.prepared.symidx` and
/// `.prepared.src` stamp matching [`crate::prepared_base_matches_source`]).
pub fn prepare_patchable_elf_base(
    src_binary: &Path,
    dst_prepared: &Path,
) -> Result<bool, PatchError> {
    prepare_patchable_elf_base_with_sizes(
        src_binary,
        dst_prepared,
        ELF_PATCH_TEXT_SIZE,
        ELF_PATCH_DATA_SIZE,
    )
}

/// Variant of [`prepare_patchable_elf_base`] with explicit `.wz.patch` and
/// `.wz.data` slack sizes (rounded up to 4 KiB page boundaries).
pub fn prepare_patchable_elf_base_with_sizes(
    src_binary: &Path,
    dst_prepared: &Path,
    patch_text_size: usize,
    patch_data_size: usize,
) -> Result<bool, PatchError> {
    let Some(stamp_before) = file_source_stamp(src_binary) else {
        return Ok(false);
    };
    let mut buf = fs::read(src_binary)
        .map_err(|e| PatchError::io(format!("read {}", src_binary.display()), e))?;
    let Ok(info) = Elf64Info::parse(&buf, true) else {
        return Ok(false);
    };
    if info.wz_patch_shndx.is_some() || info.wz_data_shndx.is_some() {
        // Already prepared: refresh symidx + stamp cleanly.
        let symidx_bytes = build_elf_symbol_index(&info).map_err(PatchError::format)?;
        let symidx_path = dst_prepared.with_extension("prepared.symidx");
        write_atomic_exec(dst_prepared, &buf, Some(src_binary))
            .map_err(|e| PatchError::io(format!("write {}", dst_prepared.display()), e))?;
        write_atomic_exec(&symidx_path, &symidx_bytes, None)
            .map_err(|e| PatchError::io(format!("write {}", symidx_path.display()), e))?;
        if file_source_stamp(src_binary).as_deref() != Some(stamp_before.as_str()) {
            let _ = fs::remove_file(dst_prepared);
            let _ = fs::remove_file(&symidx_path);
            return Ok(false);
        }
        let stamp_path = dst_prepared.with_extension("prepared.src");
        let _ = write_atomic_exec(&stamp_path, format!("{stamp_before}\n").as_bytes(), None);
        return Ok(true);
    }

    let Some(last_load_idx) = info
        .phdrs
        .iter()
        .rposition(|p| p.p_type == elf::PT_LOAD)
    else {
        return Ok(false);
    };
    let max_vaddr_end = info
        .phdrs
        .iter()
        .filter(|p| p.p_type == elf::PT_LOAD)
        .map(|p| align_up_u64(p.p_vaddr.saturating_add(p.p_memsz), ELF_PAGE_SIZE))
        .max()
        .unwrap_or(ELF_PAGE_SIZE);

    let new_phnum_usize = (info.e_phnum as usize) + 2;
    let Ok(new_phnum) = u16::try_from(new_phnum_usize) else {
        return Ok(false);
    };
    let new_ph_bytes = (new_phnum_usize * ELF64_PHDR_SIZE) as u64;
    let old_ph_end = info.e_phoff + (info.e_phnum as u64) * (ELF64_PHDR_SIZE as u64);
    let new_ph_end_inplace = info.e_phoff + new_ph_bytes;

    // Determine whether 2 new PHDR entries fit cleanly right after the existing PHDR table.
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

    let patch_code_size = align_up_u64(patch_text_size as u64, ELF_PAGE_SIZE).max(ELF_PAGE_SIZE);
    let data_seg_size = align_up_u64(patch_data_size as u64, ELF_PAGE_SIZE).max(ELF_PAGE_SIZE);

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

    // Build the updated program header table: insert the 2 new PT_LOADs immediately after
    // the last existing PT_LOAD so all PT_LOADs remain contiguous and strictly ascending.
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

    // Grow file to hold `.wz.patch` (filled with `0xCC`) and `.wz.data` (zero-filled).
    buf.resize(patch_sec_fileoff as usize, 0);
    buf.resize((patch_seg_fileoff + patch_seg_size) as usize, 0xCC);
    buf.resize((data_seg_fileoff + data_seg_size) as usize, 0);

    // Serialize program header table at `new_phoff`.
    for (idx, phdr) in new_phdrs.iter().enumerate() {
        let o = (new_phoff as usize) + idx * ELF64_PHDR_SIZE;
        buf[o..o + ELF64_PHDR_SIZE].copy_from_slice(&phdr.encode());
    }

    // Build `.wz.symidx` (`WZELFSY1`) payload and append after `.wz.data` (non-SHF_ALLOC).
    let symidx_bytes = build_elf_symbol_index(&info).map_err(PatchError::format)?;
    let symidx_fileoff = align_up_usize(buf.len(), 8);
    buf.resize(symidx_fileoff, 0);
    buf.extend_from_slice(&symidx_bytes);

    // Append extended `.shstrtab` containing original names + `.wz.patch`, `.wz.data`, `.wz.symidx`.
    let shstr_idx = info.e_shstrndx as usize;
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
    let symidx_name_off = new_shstrtab.len() as u32;
    new_shstrtab.extend_from_slice(WZ_SYMIDX_SECTION.as_bytes());
    new_shstrtab.push(0);

    let new_shstr_fileoff = buf.len() as u64;
    let new_shstr_size = new_shstrtab.len() as u64;
    buf.extend_from_slice(&new_shstrtab);

    // Append updated section header table (8-byte aligned).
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
    new_shdrs.push(ElfShdr {
        name: WZ_SYMIDX_SECTION.to_string(),
        sh_name: symidx_name_off,
        sh_type: elf::SHT_PROGBITS,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: symidx_fileoff as u64,
        sh_size: symidx_bytes.len() as u64,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 8,
        sh_entsize: 0,
    });

    let Ok(new_shnum) = u16::try_from(new_shdrs.len()) else {
        return Ok(false);
    };
    let new_shoff = align_up_usize(buf.len(), 8);
    buf.resize(new_shoff, 0);
    for shdr in &new_shdrs {
        buf.extend_from_slice(&shdr.encode());
    }

    // Update ELF64 header fields (`e_phoff`, `e_shoff`, `e_phnum`, `e_shnum`).
    write_le_u64(&mut buf, 32, new_phoff);
    write_le_u64(&mut buf, 40, new_shoff as u64);
    write_le_u16(&mut buf, 56, new_phnum);
    write_le_u16(&mut buf, 60, new_shnum);

    // Write prepared binary + `.prepared.symidx` + `.prepared.src` atomically.
    let symidx_path = dst_prepared.with_extension("prepared.symidx");
    write_atomic_exec(dst_prepared, &buf, Some(src_binary))
        .map_err(|e| PatchError::io(format!("write {}", dst_prepared.display()), e))?;
    write_atomic_exec(&symidx_path, &symidx_bytes, None)
        .map_err(|e| PatchError::io(format!("write {}", symidx_path.display()), e))?;

    if file_source_stamp(src_binary).as_deref() != Some(stamp_before.as_str()) {
        let _ = fs::remove_file(dst_prepared);
        let _ = fs::remove_file(&symidx_path);
        return Ok(false);
    }
    let stamp_path = dst_prepared.with_extension("prepared.src");
    let _ = write_atomic_exec(&stamp_path, format!("{stamp_before}\n").as_bytes(), None);
    Ok(true)
}

// ---------------------------------------------------------------------------
// Delta ELF64 `.o` Parsing, Relocation & Trampoline Patching
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum ElfObjRelocTarget {
    Symbol(String),
    LocalSection { sec_idx: SectionIndex, offset: usize },
}

#[derive(Debug, Clone)]
struct ElfObjReloc {
    offset: usize,
    r_type: u32,
    target: ElfObjRelocTarget,
    addend: i64,
}

#[derive(Debug, Clone)]
struct ElfObjFunc {
    name: String,
    code: Vec<u8>,
    align: usize,
    relocs: Vec<ElfObjReloc>,
    uses_local_data: bool,
}

#[derive(Debug, Clone)]
struct ElfObjDataSect {
    sec_idx: SectionIndex,
    align: usize,
    bytes: Vec<u8>,
    relocs: Vec<ElfObjReloc>,
}

#[derive(Debug, Clone)]
enum ElfEhRelocTarget {
    FuncName(String),
    Symbol(String),
    LocalSection { sec_idx: SectionIndex, offset: usize },
}

#[derive(Debug, Clone)]
struct ElfEhReloc {
    offset: usize,
    r_type: u32,
    target: ElfEhRelocTarget,
    addend: i64,
}

struct ElfObjEhFrame {
    parsed: ParsedEhFrame,
    relocs: Vec<ElfEhReloc>,
}

struct ParsedElfObject {
    funcs: Vec<ElfObjFunc>,
    rodata_sects: Vec<ElfObjDataSect>,
    relro_sects: Vec<ElfObjDataSect>,
    eh_frame: Option<ElfObjEhFrame>,
}

fn is_ignorable_elf_section(name: &str, kind: SectionKind) -> bool {
    matches!(
        kind,
        SectionKind::Debug | SectionKind::DebugString | SectionKind::Metadata | SectionKind::Linker
    ) || name.starts_with(".debug")
        || name.starts_with(".note")
        || name.starts_with(".comment")
        || name == ".eh_frame_hdr"
        || name.starts_with(".rela.")
        || name == ".llvm_addrsig"
        || name == ".shstrtab"
        || name == ".symtab"
        || name == ".strtab"
        || name == ".group"
}

fn is_rodata_elf_section(name: &str, kind: SectionKind) -> bool {
    name == ".rodata"
        || name.starts_with(".rodata.")
        || matches!(
            kind,
            SectionKind::ReadOnlyData | SectionKind::ReadOnlyString
        )
}

fn is_relro_elf_section(name: &str, kind: SectionKind) -> bool {
    name == ".data.rel.ro"
        || name.starts_with(".data.rel.ro.")
        || kind == SectionKind::ReadOnlyDataWithRel
}

fn parse_section_align(raw_align: u64, min_align: usize, sec_name: &str) -> Result<usize, String> {
    if raw_align != 0 && !raw_align.is_power_of_two() {
        return Err(format!(
            "invalid non-power-of-two sh_addralign {raw_align} in section `{sec_name}`"
        ));
    }
    if raw_align > ELF_PAGE_SIZE {
        return Err(format!(
            "unsupported sh_addralign {raw_align} (> {ELF_PAGE_SIZE}) in section `{sec_name}`"
        ));
    }
    Ok((raw_align as usize).max(min_align))
}

fn parse_delta_elf_object(buf: &[u8]) -> Result<ParsedElfObject, String> {
    let obj = ElfFile64::<Endianness>::parse(buf).map_err(|e| format!("invalid ELF64 .o: {e}"))?;
    if obj.architecture() != Architecture::X86_64
        || obj.endianness() != Endianness::Little
        || obj.kind() != ObjectKind::Relocatable
    {
        return Err("delta object is not a little-endian x86-64 ELF64 relocatable".into());
    }

    let mut text_sections: Vec<SectionIndex> = Vec::new();
    let mut rodata_indices: FxHashSet<SectionIndex> = FxHashSet::default();
    let mut relro_indices: FxHashSet<SectionIndex> = FxHashSet::default();
    let mut eh_frame_idx: Option<SectionIndex> = None;

    for sec in obj.sections() {
        let name = sec.name().unwrap_or("");
        let kind = sec.kind();
        let data = sec.data().unwrap_or(&[]);
        let sec_len = (sec.size() as usize).max(data.len());
        if name.is_empty() && sec_len == 0 {
            continue;
        }
        if name == ".eh_frame" {
            if sec_len > 0 {
                if eh_frame_idx.is_some() {
                    return Err("delta ELF object defines multiple .eh_frame sections".into());
                }
                eh_frame_idx = Some(sec.index());
            }
            continue;
        }
        if is_ignorable_elf_section(name, kind) {
            continue;
        }
        if kind == SectionKind::Tls
            || kind == SectionKind::UninitializedTls
            || name.starts_with(".tdata")
            || name.starts_with(".tbss")
        {
            return Err(format!("delta ELF object defines TLS section `{name}`"));
        }
        if kind == SectionKind::Text || name == ".text" || name.starts_with(".text.") {
            if sec_len > 0 {
                text_sections.push(sec.index());
            }
            continue;
        }
        if is_relro_elf_section(name, kind) {
            if sec_len > 0 {
                relro_indices.insert(sec.index());
            }
            continue;
        }
        if is_rodata_elf_section(name, kind) {
            if sec_len > 0 {
                rodata_indices.insert(sec.index());
            }
            continue;
        }
        if matches!(kind, SectionKind::Data | SectionKind::UninitializedData)
            || name == ".data"
            || name.starts_with(".data.")
            || name == ".bss"
            || name.starts_with(".bss.")
        {
            if sec_len > 0 {
                return Err(format!(
                    "delta ELF object defines mutable data/bss section `{name}`"
                ));
            }
            continue;
        }
        if sec_len > 0 {
            return Err(format!(
                "delta ELF object defines unsupported section `{name}`"
            ));
        }
    }

    let resolve_reloc_target =
        |target: RelocationTarget| -> Result<(ElfObjRelocTarget, bool), String> {
            match target {
                RelocationTarget::Symbol(sym_idx) => {
                    let sym = obj
                        .symbol_by_index(sym_idx)
                        .map_err(|e| format!("invalid relocation symbol index: {e}"))?;
                    if let Some(sec_idx) = sym.section_index() {
                        if rodata_indices.contains(&sec_idx) || relro_indices.contains(&sec_idx) {
                            return Ok((
                                ElfObjRelocTarget::LocalSection {
                                    sec_idx,
                                    offset: sym.address() as usize,
                                },
                                true,
                            ));
                        }
                        if sym.kind() == SymbolKind::Section {
                            return Err(format!(
                                "unsupported section-relative relocation into section index {:?}",
                                sec_idx
                            ));
                        }
                    }
                    let name = sym
                        .name()
                        .map_err(|e| format!("unnamed relocation symbol: {e}"))?;
                    if name.is_empty() {
                        return Err("relocation references empty symbol name".into());
                    }
                    Ok((ElfObjRelocTarget::Symbol(name.to_string()), false))
                }
                RelocationTarget::Section(sec_idx) => {
                    if rodata_indices.contains(&sec_idx) || relro_indices.contains(&sec_idx) {
                        Ok((ElfObjRelocTarget::LocalSection { sec_idx, offset: 0 }, true))
                    } else {
                        Err(format!(
                            "unsupported relocation targeting section {:?}",
                            sec_idx
                        ))
                    }
                }
                other => Err(format!("unsupported ELF relocation target {other:?}")),
            }
        };

    let mut rodata_sects = Vec::new();
    let mut relro_sects = Vec::new();
    for sec in obj.sections() {
        let is_ro = rodata_indices.contains(&sec.index());
        let is_relro = relro_indices.contains(&sec.index());
        if !is_ro && !is_relro {
            continue;
        }
        let bytes = sec
            .data()
            .map_err(|e| format!("read section data: {e}"))?
            .to_vec();
        let sec_name = sec.name().unwrap_or("<unnamed>");
        let align = parse_section_align(sec.align(), 1, sec_name)?;
        let mut relocs = Vec::new();
        for (off, rel) in sec.relocations() {
            let r_type = match rel.flags() {
                RelocationFlags::Elf { r_type } => r_type,
                other => return Err(format!("unexpected non-ELF relocation {other:?}")),
            };
            let offset = usize::try_from(off)
                .map_err(|_| "relocation offset overflows usize".to_string())?;
            let (target, _) = resolve_reloc_target(rel.target())?;
            relocs.push(ElfObjReloc {
                offset,
                r_type,
                target,
                addend: rel.addend(),
            });
        }
        if is_ro && relocs.is_empty() {
            rodata_sects.push(ElfObjDataSect {
                sec_idx: sec.index(),
                align,
                bytes,
                relocs,
            });
        } else {
            relro_sects.push(ElfObjDataSect {
                sec_idx: sec.index(),
                align,
                bytes,
                relocs,
            });
        }
    }

    let mut funcs = Vec::new();
    let mut text_func_ranges: FxHashMap<SectionIndex, Vec<(usize, usize, String)>> =
        FxHashMap::default();
    for text_idx in &text_sections {
        let text_idx = *text_idx;
        let sec = obj
            .section_by_index(text_idx)
            .map_err(|e| format!("read text section: {e}"))?;
        let text_bytes = sec
            .data()
            .map_err(|e| format!("read text bytes: {e}"))?;
        let sec_name = sec.name().unwrap_or(".text");
        let sec_align = parse_section_align(sec.align(), 16, sec_name)?;

        let mut defs: Vec<(usize, usize, String)> = Vec::new();
        for sym in obj.symbols() {
            if sym.section_index() != Some(text_idx) || !sym.is_definition() {
                continue;
            }
            if sym.kind() == SymbolKind::Section || sym.kind() == SymbolKind::File {
                continue;
            }
            let Ok(name) = sym.name() else { continue };
            if name.is_empty() || name.starts_with(".L") {
                continue;
            }
            if sym.is_weak() {
                return Err(format!("unsupported weak function `{name}` in delta object"));
            }
            let start = sym.address() as usize;
            if start > text_bytes.len() {
                return Err(format!("function `{name}` offset exceeds text section"));
            }
            defs.push((start, sym.size() as usize, name.to_string()));
        }
        defs.sort_by_key(|(off, _, _)| *off);

        let mut sec_relocs: Vec<(usize, u32, ElfObjRelocTarget, i64, bool)> = Vec::new();
        for (off, rel) in sec.relocations() {
            let r_type = match rel.flags() {
                RelocationFlags::Elf { r_type } => r_type,
                other => return Err(format!("unexpected non-ELF relocation {other:?}")),
            };
            let offset = usize::try_from(off)
                .map_err(|_| "relocation offset overflows usize".to_string())?;
            let (target, is_local_data) = resolve_reloc_target(rel.target())?;
            sec_relocs.push((offset, r_type, target, rel.addend(), is_local_data));
        }

        let mut ranges_for_sec = Vec::with_capacity(defs.len());
        for i in 0..defs.len() {
            let (start, sym_size, ref name) = defs[i];
            let next_start = defs[i + 1..]
                .iter()
                .find(|(o, _, _)| *o > start)
                .map_or(text_bytes.len(), |(o, _, _)| *o);
            let end = if sym_size > 0 {
                start.saturating_add(sym_size).min(next_start)
            } else {
                next_start
            };
            if end <= start || end > text_bytes.len() {
                return Err(format!("invalid code range for `{name}`"));
            }
            let code = text_bytes[start..end].to_vec();
            let mut relocs = Vec::new();
            let mut uses_local_data = false;
            for &(r_off, r_type, ref tgt, addend, is_local_data) in &sec_relocs {
                if r_off >= start && r_off < end {
                    if is_local_data {
                        uses_local_data = true;
                    }
                    relocs.push(ElfObjReloc {
                        offset: r_off - start,
                        r_type,
                        target: tgt.clone(),
                        addend,
                    });
                }
            }
            ranges_for_sec.push((start, end, name.clone()));
            funcs.push(ElfObjFunc {
                name: name.clone(),
                code,
                align: sec_align,
                relocs,
                uses_local_data,
            });
        }
        text_func_ranges.insert(text_idx, ranges_for_sec);
    }

    let eh_frame = if let Some(eh_idx) = eh_frame_idx {
        let sec = obj
            .section_by_index(eh_idx)
            .map_err(|e| format!("read .eh_frame section: {e}"))?;
        let eh_bytes = sec
            .data()
            .map_err(|e| format!("read .eh_frame bytes: {e}"))?;
        let parsed = parse_eh_frame(eh_bytes)?;
        let mut relocs = Vec::new();
        for (off, rel) in sec.relocations() {
            let r_type = match rel.flags() {
                RelocationFlags::Elf { r_type } => r_type,
                other => return Err(format!("unexpected non-ELF .eh_frame relocation {other:?}")),
            };
            let offset = usize::try_from(off)
                .map_err(|_| ".eh_frame relocation offset overflows usize".to_string())?;
            let addend = rel.addend();
            let (target, eff_addend) = match rel.target() {
                RelocationTarget::Symbol(sym_idx) => {
                    let sym = obj
                        .symbol_by_index(sym_idx)
                        .map_err(|e| format!("invalid .eh_frame reloc symbol index: {e}"))?;
                    if let Some(sec_idx) = sym.section_index() {
                        if let Some(ranges) = text_func_ranges.get(&sec_idx) {
                            let raw_off = (sym.address() as i128) + (addend as i128);
                            let text_off = usize::try_from(raw_off).map_err(|_| {
                                format!(".eh_frame text relocation offset out of range: {raw_off}")
                            })?;
                            if let Some((f_start, _, f_name)) =
                                ranges.iter().find(|&&(s, e, _)| text_off >= s && text_off < e)
                            {
                                (
                                    ElfEhRelocTarget::FuncName(f_name.clone()),
                                    (text_off - *f_start) as i64,
                                )
                            } else {
                                return Err(format!(
                                    ".eh_frame relocation at {offset:#x} targets .text+{text_off:#x} outside any defined function"
                                ));
                            }
                        } else if rodata_indices.contains(&sec_idx)
                            || relro_indices.contains(&sec_idx)
                        {
                            (
                                ElfEhRelocTarget::LocalSection {
                                    sec_idx,
                                    offset: sym.address() as usize,
                                },
                                addend,
                            )
                        } else if sym.kind() == SymbolKind::Section {
                            return Err(format!(
                                "unsupported .eh_frame section relocation into {:?}",
                                sec_idx
                            ));
                        } else {
                            let name = sym
                                .name()
                                .map_err(|e| format!("unnamed .eh_frame reloc symbol: {e}"))?;
                            if name.is_empty() {
                                return Err(".eh_frame relocation references empty symbol name".into());
                            }
                            (ElfEhRelocTarget::Symbol(name.to_string()), addend)
                        }
                    } else {
                        let name = sym
                            .name()
                            .map_err(|e| format!("unnamed .eh_frame reloc symbol: {e}"))?;
                        if name.is_empty() {
                            return Err(".eh_frame relocation references empty symbol name".into());
                        }
                        (ElfEhRelocTarget::Symbol(name.to_string()), addend)
                    }
                }
                RelocationTarget::Section(sec_idx) => {
                    if let Some(ranges) = text_func_ranges.get(&sec_idx) {
                        let text_off = usize::try_from(addend).map_err(|_| {
                            format!(".eh_frame section relocation offset out of range: {addend}")
                        })?;
                        if let Some((f_start, _, f_name)) =
                            ranges.iter().find(|&&(s, e, _)| text_off >= s && text_off < e)
                        {
                            (
                                ElfEhRelocTarget::FuncName(f_name.clone()),
                                (text_off - *f_start) as i64,
                            )
                        } else {
                            return Err(format!(
                                ".eh_frame section relocation at {offset:#x} targets .text+{text_off:#x} outside any defined function"
                            ));
                        }
                    } else if rodata_indices.contains(&sec_idx)
                        || relro_indices.contains(&sec_idx)
                    {
                        (ElfEhRelocTarget::LocalSection { sec_idx, offset: 0 }, addend)
                    } else {
                        return Err(format!(
                            "unsupported .eh_frame relocation targeting section {:?}",
                            sec_idx
                        ));
                    }
                }
                other => {
                    return Err(format!("unsupported .eh_frame relocation target {other:?}"));
                }
            };
            relocs.push(ElfEhReloc {
                offset,
                r_type,
                target,
                addend: eff_addend,
            });
        }
        Some(ElfObjEhFrame { parsed, relocs })
    } else {
        None
    };

    Ok(ParsedElfObject {
        funcs,
        rodata_sects,
        relro_sects,
        eh_frame,
    })
}

fn resolve_elf_symbol(
    target: &ElfObjRelocTarget,
    r_type: u32,
    exe: &Elf64Info,
    local_sec_addrs: &FxHashMap<SectionIndex, u64>,
    placed_func_addrs: &FxHashMap<String, u64>,
) -> Result<(u64, bool), String> {
    match target {
        ElfObjRelocTarget::LocalSection { sec_idx, offset } => {
            let base = local_sec_addrs
                .get(sec_idx)
                .ok_or_else(|| format!("missing placed local section {:?}", sec_idx))?;
            let addr = base
                .checked_add(*offset as u64)
                .ok_or_else(|| "local section relocation address overflow".to_string())?;
            Ok((addr, false))
        }
        ElfObjRelocTarget::Symbol(name) => match r_type {
            elf::R_X86_64_GOTPCREL | elf::R_X86_64_GOTPCRELX | elf::R_X86_64_REX_GOTPCRELX => {
                if let Some(&got_addr) = exe.got_addrs.get(name) {
                    Ok((got_addr, false))
                } else if r_type != elf::R_X86_64_GOTPCREL {
                    // Allow safe MOV -> LEA relaxation when target is locally defined.
                    let direct = placed_func_addrs
                        .get(name)
                        .copied()
                        .or_else(|| exe.sym_addrs.get(name).map(|&(a, _)| a))
                        .ok_or_else(|| format!("unresolved GOT symbol `{name}`"))?;
                    Ok((direct, true))
                } else {
                    Err(format!("unresolved GOT symbol `{name}`"))
                }
            }
            elf::R_X86_64_PLT32 => {
                let addr = placed_func_addrs
                    .get(name)
                    .copied()
                    .or_else(|| exe.sym_addrs.get(name).map(|&(a, _)| a))
                    .or_else(|| exe.plt_addrs.get(name).copied())
                    .ok_or_else(|| format!("unresolved PLT/call symbol `{name}`"))?;
                Ok((addr, false))
            }
            _ => {
                let addr = placed_func_addrs
                    .get(name)
                    .copied()
                    .or_else(|| exe.sym_addrs.get(name).map(|&(a, _)| a))
                    .or_else(|| exe.plt_addrs.get(name).copied())
                    .ok_or_else(|| format!("unresolved symbol `{name}`"))?;
                Ok((addr, false))
            }
        },
    }
}

fn apply_x86_64_elf_relocs(
    bytes: &mut [u8],
    base_vaddr: u64,
    relocs: &[ElfObjReloc],
    exe: &Elf64Info,
    local_sec_addrs: &FxHashMap<SectionIndex, u64>,
    placed_func_addrs: &FxHashMap<String, u64>,
) -> Result<(), String> {
    let is_pie = exe.e_type == elf::ET_DYN;
    for r in relocs {
        if r.r_type == elf::R_X86_64_NONE {
            continue;
        }
        let (target_addr, relax_got_to_lea) =
            resolve_elf_symbol(&r.target, r.r_type, exe, local_sec_addrs, placed_func_addrs)?;
        match r.r_type {
            elf::R_X86_64_PC32 | elf::R_X86_64_PLT32 => {
                if r.offset.checked_add(4).is_none_or(|end| end > bytes.len()) {
                    return Err("PC32/PLT32 relocation out of bounds".into());
                }
                let p = base_vaddr
                    .checked_add(r.offset as u64)
                    .ok_or_else(|| "PC32/PLT32 relocation virtual address overflow".to_string())?;
                let val = (target_addr as i128) + (r.addend as i128) - (p as i128);
                let Ok(disp32) = i32::try_from(val) else {
                    return Err(format!("PC32/PLT32 displacement overflow: {val}"));
                };
                bytes[r.offset..r.offset + 4].copy_from_slice(&disp32.to_le_bytes());
            }
            elf::R_X86_64_GOTPCREL | elf::R_X86_64_GOTPCRELX | elf::R_X86_64_REX_GOTPCRELX => {
                if r.offset.checked_add(4).is_none_or(|end| end > bytes.len()) {
                    return Err("GOTPCREL relocation out of bounds".into());
                }
                let p = base_vaddr
                    .checked_add(r.offset as u64)
                    .ok_or_else(|| "GOTPCREL relocation virtual address overflow".to_string())?;
                if relax_got_to_lea {
                    // Relax `mov r64, [rip + disp32]` (opcode 0x8B + ModRM [rip+disp32])
                    // to `lea r64, [rip + disp32]` (opcode 0x8D).
                    if r.offset < 2
                        || bytes[r.offset - 2] != 0x8B
                        || (bytes[r.offset - 1] & 0xC7) != 0x05
                    {
                        return Err(
                            "cannot relax GOTPCRELX instruction that is not MOV reg, [rip+disp32]"
                                .into(),
                        );
                    }
                    bytes[r.offset - 2] = 0x8D;
                }
                let val = (target_addr as i128) + (r.addend as i128) - (p as i128);
                let Ok(disp32) = i32::try_from(val) else {
                    return Err(format!("GOTPCREL displacement overflow: {val}"));
                };
                bytes[r.offset..r.offset + 4].copy_from_slice(&disp32.to_le_bytes());
            }
            elf::R_X86_64_64 => {
                if is_pie {
                    return Err(
                        "R_X86_64_64 absolute relocation unsupported in PIE without dynamic reloc update"
                            .into(),
                    );
                }
                if r.offset.checked_add(8).is_none_or(|end| end > bytes.len()) {
                    return Err("R_X86_64_64 relocation out of bounds".into());
                }
                let val = (target_addr as i128) + (r.addend as i128);
                let Ok(val64) = u64::try_from(val) else {
                    return Err(format!("R_X86_64_64 address overflow: {val}"));
                };
                bytes[r.offset..r.offset + 8].copy_from_slice(&val64.to_le_bytes());
            }
            elf::R_X86_64_32 => {
                if is_pie {
                    return Err("R_X86_64_32 absolute relocation unsupported in PIE".into());
                }
                if r.offset.checked_add(4).is_none_or(|end| end > bytes.len()) {
                    return Err("R_X86_64_32 relocation out of bounds".into());
                }
                let val = (target_addr as i128) + (r.addend as i128);
                let Ok(val32) = u32::try_from(val) else {
                    return Err(format!("R_X86_64_32 address overflow: {val}"));
                };
                bytes[r.offset..r.offset + 4].copy_from_slice(&val32.to_le_bytes());
            }
            elf::R_X86_64_32S => {
                if is_pie {
                    return Err("R_X86_64_32S absolute relocation unsupported in PIE".into());
                }
                if r.offset.checked_add(4).is_none_or(|end| end > bytes.len()) {
                    return Err("R_X86_64_32S relocation out of bounds".into());
                }
                let val = (target_addr as i128) + (r.addend as i128);
                let Ok(val32) = i32::try_from(val) else {
                    return Err(format!("R_X86_64_32S address overflow: {val}"));
                };
                bytes[r.offset..r.offset + 4].copy_from_slice(&val32.to_le_bytes());
            }
            other => {
                return Err(format!("unsupported ELF64 x86-64 relocation type {other}"));
            }
        }
    }
    Ok(())
}

/// Options controlling ELF64 x86-64 trampoline patching.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ElfPatchOptions {
    /// When `true`, emit 14-byte indirect absolute trampolines
    /// (`FF 25 00 00 00 00 <u64 target>`) for non-PIE (`ET_EXEC`) binaries even
    /// when displacement fits in `i32` (requires `slot_size >= 14`; fails closed
    /// on PIE `ET_DYN` where embedded absolute addresses are not ASLR-safe).
    pub wide_mode: bool,
}

/// Encode a 14-byte x86-64 indirect absolute jump stub (`jmp qword ptr [rip + 0]; dq target64`).
/// Suitable for non-PIE (`ET_EXEC`) binaries with `slot_size >= 14`.
pub fn encode_wide_absolute_stub(to_vaddr: u64) -> [u8; 14] {
    let mut out = [0u8; 14];
    out[0..6].copy_from_slice(&[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
    out[6..14].copy_from_slice(&to_vaddr.to_le_bytes());
    out
}

/// Encode a 6-byte PIE/ASLR-safe indirect RIP-relative jump stub
/// (`jmp qword ptr [rip + disp32]`) targeting a 64-bit pointer slot at
/// `ptr_slot_vaddr` (e.g., a GOT slot or rebased pointer entry inside a slack
/// segment within ±2 GiB of `stub_vaddr`).
pub fn encode_indirect_rip_stub(stub_vaddr: u64, ptr_slot_vaddr: u64) -> Result<[u8; 6], String> {
    let disp = (ptr_slot_vaddr as i128) - ((stub_vaddr as i128) + 6);
    let disp32 = i32::try_from(disp).map_err(|_| {
        format!(
            "indirect RIP-relative stub from {stub_vaddr:#x} to slot {ptr_slot_vaddr:#x} exceeds ±2 GiB ({disp})"
        )
    })?;
    let mut out = [0xFF, 0x25, 0, 0, 0, 0];
    out[2..6].copy_from_slice(&disp32.to_le_bytes());
    Ok(out)
}

/// Encode an x86-64 entry trampoline at `from_vaddr` jumping to `to_vaddr`:
/// - 5-byte `E9 rel32` when `!force_wide`, displacement fits in `i32`, and `slot_size >= 5` (ASLR/PIE safe).
/// - 14-byte `FF 25 00 00 00 00 <u64 target>` for non-PIE (`ET_EXEC`) when `force_wide` is set
///   or displacement exceeds ±2 GiB and `slot_size >= 14`.
pub fn encode_x86_64_trampoline_with_mode(
    from_vaddr: u64,
    to_vaddr: u64,
    slot_size: usize,
    is_pie: bool,
    force_wide: bool,
) -> Result<Vec<u8>, String> {
    let disp = (to_vaddr as i128) - ((from_vaddr as i128) + 5);
    if !force_wide && let Ok(disp32) = i32::try_from(disp) {
        if slot_size < 5 {
            return Err(format!(
                "function slot too small ({slot_size}B) for 5-byte jmp rel32 trampoline"
            ));
        }
        let mut out = vec![0xE9u8, 0, 0, 0, 0];
        out[1..5].copy_from_slice(&disp32.to_le_bytes());
        return Ok(out);
    }
    if !is_pie && slot_size >= 14 {
        return Ok(encode_wide_absolute_stub(to_vaddr).to_vec());
    }
    Err(format!(
        "trampoline from {from_vaddr:#x} to {to_vaddr:#x} cannot be encoded (slot={slot_size}B, pie={is_pie}, wide={force_wide})"
    ))
}

/// Encode an x86-64 entry trampoline at `from_vaddr` jumping to `to_vaddr`:
/// - 5-byte `E9 rel32` when displacement fits in signed 32 bits and `slot_size >= 5` (ASLR/PIE safe).
/// - 14-byte `FF 25 00 00 00 00 <u64 target>` for non-PIE (`ET_EXEC`) beyond ±2 GiB when `slot_size >= 14`.
pub fn encode_x86_64_trampoline(
    from_vaddr: u64,
    to_vaddr: u64,
    slot_size: usize,
    is_pie: bool,
) -> Result<Vec<u8>, String> {
    encode_x86_64_trampoline_with_mode(from_vaddr, to_vaddr, slot_size, is_pie, false)
}

/// Read the relocated `.eh_frame` delta metadata recorded in a patched ELF64
/// binary's `.wz.patch` slack segment, if present.
pub fn read_elf_eh_frame_delta(binary: &[u8]) -> Result<Option<EhFrameDeltaInfo>, String> {
    let exe = Elf64Info::parse(binary, true)?;
    let Some(wz_patch) = exe.wz_patch_section() else {
        return Ok(None);
    };
    EhFrameDeltaInfo::decode_trailer(binary, wz_patch.sh_addr, wz_patch.sh_offset, wz_patch.sh_size)
}

fn apply_extra_elf_eh_reloc(
    record: &mut [u8],
    rel_off: usize,
    record_vaddr: u64,
    reloc: &ElfEhReloc,
    exe: &Elf64Info,
    local_sec_addrs: &FxHashMap<SectionIndex, u64>,
    patched_func_vaddrs: &FxHashMap<String, u64>,
) -> Result<(), String> {
    let is_pie = exe.e_type == elf::ET_DYN;
    let target_vaddr = match &reloc.target {
        ElfEhRelocTarget::FuncName(name) => patched_func_vaddrs
            .get(name)
            .copied()
            .or_else(|| exe.sym_addrs.get(name).map(|&(a, _)| a))
            .ok_or_else(|| format!(".eh_frame unresolved function `{name}`"))?,
        ElfEhRelocTarget::LocalSection { sec_idx, offset } => local_sec_addrs
            .get(sec_idx)
            .copied()
            .and_then(|b| b.checked_add(*offset as u64))
            .ok_or_else(|| format!(".eh_frame unresolved local section {:?}", sec_idx))?,
        ElfEhRelocTarget::Symbol(name) => {
            if matches!(
                reloc.r_type,
                elf::R_X86_64_GOTPCREL | elf::R_X86_64_GOTPCRELX | elf::R_X86_64_REX_GOTPCRELX
            ) {
                exe.got_addrs
                    .get(name)
                    .copied()
                    .ok_or_else(|| format!(".eh_frame unresolved GOT symbol `{name}`"))?
            } else {
                patched_func_vaddrs
                    .get(name)
                    .copied()
                    .or_else(|| exe.sym_addrs.get(name).map(|&(a, _)| a))
                    .or_else(|| exe.plt_addrs.get(name).copied())
                    .ok_or_else(|| format!(".eh_frame unresolved symbol `{name}`"))?
            }
        }
    };
    let p = record_vaddr
        .checked_add(rel_off as u64)
        .ok_or_else(|| ".eh_frame relocation vaddr overflow".to_string())?;
    match reloc.r_type {
        elf::R_X86_64_NONE => Ok(()),
        elf::R_X86_64_PC32
        | elf::R_X86_64_PLT32
        | elf::R_X86_64_GOTPCREL
        | elf::R_X86_64_GOTPCRELX
        | elf::R_X86_64_REX_GOTPCRELX => {
            if rel_off.checked_add(4).is_none_or(|end| end > record.len()) {
                return Err(".eh_frame PC32 relocation out of record bounds".into());
            }
            let val = (target_vaddr as i128) + (reloc.addend as i128) - (p as i128);
            let disp32 =
                i32::try_from(val).map_err(|_| format!(".eh_frame PC32 overflow: {val}"))?;
            record[rel_off..rel_off + 4].copy_from_slice(&disp32.to_le_bytes());
            Ok(())
        }
        elf::R_X86_64_PC64 => {
            if rel_off.checked_add(8).is_none_or(|end| end > record.len()) {
                return Err(".eh_frame PC64 relocation out of record bounds".into());
            }
            let val = (target_vaddr as i128) + (reloc.addend as i128) - (p as i128);
            let disp64 =
                i64::try_from(val).map_err(|_| format!(".eh_frame PC64 overflow: {val}"))?;
            record[rel_off..rel_off + 8].copy_from_slice(&disp64.to_le_bytes());
            Ok(())
        }
        elf::R_X86_64_64 => {
            if is_pie {
                return Err(".eh_frame R_X86_64_64 relocation unsupported in PIE".into());
            }
            if rel_off.checked_add(8).is_none_or(|end| end > record.len()) {
                return Err(".eh_frame R_X86_64_64 relocation out of record bounds".into());
            }
            let val = (target_vaddr as i128) + (reloc.addend as i128);
            let val64 = u64::try_from(val)
                .map_err(|_| format!(".eh_frame R_X86_64_64 overflow: {val}"))?;
            record[rel_off..rel_off + 8].copy_from_slice(&val64.to_le_bytes());
            Ok(())
        }
        other => Err(format!(
            "unsupported ELF64 .eh_frame relocation type {other}"
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_relocated_elf_eh_frame(
    parsed_objs: &[ParsedElfObject],
    eh_base_vaddr: u64,
    exe: &Elf64Info,
    local_sec_addrs: &[FxHashMap<SectionIndex, u64>],
    patched_func_vaddrs: &FxHashMap<String, u64>,
    is_pie: bool,
) -> Result<Option<(Vec<u8>, u32, u32)>, String> {
    let mut eh_out: Vec<u8> = Vec::new();
    let mut cie_count = 0u32;
    let mut fde_count = 0u32;

    for (obj_idx, pobj) in parsed_objs.iter().enumerate() {
        let Some(ref eh) = pobj.eh_frame else {
            continue;
        };
        let mut emitted_cie_off: FxHashMap<usize, usize> = FxHashMap::default();
        for fde in &eh.parsed.fdes {
            let Some(pc_reloc) = eh.relocs.iter().find(|r| r.offset == fde.pc_begin_off) else {
                return Err(format!(
                    ".eh_frame FDE at {:#x} missing pc_begin relocation in .rela.eh_frame",
                    fde.start
                ));
            };
            let func_name = match &pc_reloc.target {
                ElfEhRelocTarget::FuncName(name) | ElfEhRelocTarget::Symbol(name) => name.as_str(),
                ElfEhRelocTarget::LocalSection { .. } => {
                    return Err(format!(
                        ".eh_frame FDE at {:#x} pc_begin targets non-function section",
                        fde.start
                    ));
                }
            };
            let Some(&new_func_vaddr) = patched_func_vaddrs.get(func_name) else {
                continue;
            };

            let new_cie_off = if let Some(&off) = emitted_cie_off.get(&fde.cie_idx) {
                off
            } else {
                let cie = &eh.parsed.cies[fde.cie_idx];
                let off = eh_out.len();
                let cie_vaddr = eh_base_vaddr + off as u64;
                let mut cie_bytes = cie.bytes.clone();
                for r in &eh.relocs {
                    if r.offset >= cie.start && r.offset < cie.end {
                        apply_extra_elf_eh_reloc(
                            &mut cie_bytes,
                            r.offset - cie.start,
                            cie_vaddr,
                            r,
                            exe,
                            &local_sec_addrs[obj_idx],
                            patched_func_vaddrs,
                        )?;
                    }
                }
                eh_out.extend_from_slice(&cie_bytes);
                emitted_cie_off.insert(fde.cie_idx, off);
                cie_count += 1;
                off
            };

            let new_fde_off = eh_out.len();
            let fde_vaddr = eh_base_vaddr + new_fde_off as u64;
            let mut fde_bytes = fde.bytes.clone();
            patch_fde_cie_ptr(
                &mut fde_bytes,
                fde.cie_ptr_off - fde.start,
                fde.is_dwarf64,
                new_fde_off,
                new_cie_off,
            )?;

            // Validate relocation type matches the CIE's FDE pointer encoding.
            let app = fde.fde_encoding & 0x70;
            match (pc_reloc.r_type, app) {
                (elf::R_X86_64_PC32 | elf::R_X86_64_PC64, DW_EH_PE_PCREL)
                | (elf::R_X86_64_64 | elf::R_X86_64_32 | elf::R_X86_64_32S, DW_EH_PE_ABSPTR) => {}
                (rt, _) => {
                    return Err(format!(
                        ".eh_frame FDE pc_begin relocation type {rt} incompatible with CIE encoding {:#x}",
                        fde.fde_encoding
                    ));
                }
            }
            let target_signed = (new_func_vaddr as i128) + (pc_reloc.addend as i128);
            let target_vaddr = u64::try_from(target_signed).map_err(|_| {
                format!(".eh_frame FDE pc_begin target underflow: {target_signed}")
            })?;
            let rel_pc_off = fde.pc_begin_off - fde.start;
            let pc_begin_vaddr = fde_vaddr + rel_pc_off as u64;
            patch_fde_pc_begin(
                &mut fde_bytes,
                rel_pc_off,
                fde.pc_width,
                fde.fde_encoding,
                pc_begin_vaddr,
                target_vaddr,
                is_pie,
            )?;

            for r in &eh.relocs {
                if r.offset >= fde.start && r.offset < fde.end && r.offset != fde.pc_begin_off {
                    apply_extra_elf_eh_reloc(
                        &mut fde_bytes,
                        r.offset - fde.start,
                        fde_vaddr,
                        r,
                        exe,
                        &local_sec_addrs[obj_idx],
                        patched_func_vaddrs,
                    )?;
                }
            }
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

fn elf_func_refs_new_func(func: &ElfObjFunc, new_func_names: &FxHashSet<&str>) -> bool {
    !new_func_names.is_empty()
        && func.relocs.iter().any(|r| match &r.target {
            ElfObjRelocTarget::Symbol(name) => new_func_names.contains(name.as_str()),
            ElfObjRelocTarget::LocalSection { .. } => false,
        })
}

/// Patch an ELF64 x86-64 executable or PIE binary (`binary_path`) using one or
/// more delta ELF64 `.o` objects (`changed_objects`).
pub fn patch_elf_x86_64(
    binary_path: &Path,
    changed_objects: &[&Path],
) -> Result<PatchOutcome, PatchError> {
    patch_elf_x86_64_with_roots(binary_path, changed_objects, &[])
}

/// Variant of [`patch_elf_x86_64`] that enforces every non-empty symbol in
/// `required_roots` exists in the base binary's `.text` and is defined by the
/// delta objects, failing closed without touching `binary_path` otherwise.
pub fn patch_elf_x86_64_with_roots(
    binary_path: &Path,
    changed_objects: &[&Path],
    required_roots: &[&str],
) -> Result<PatchOutcome, PatchError> {
    patch_elf_x86_64_with_options(
        binary_path,
        changed_objects,
        required_roots,
        ElfPatchOptions::default(),
    )
}

/// Variant of [`patch_elf_x86_64_with_roots`] with explicit [`ElfPatchOptions`]
/// (e.g., forced 14-byte wide-mode trampolines on `ET_EXEC`).
pub fn patch_elf_x86_64_with_options(
    binary_path: &Path,
    changed_objects: &[&Path],
    required_roots: &[&str],
    options: ElfPatchOptions,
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
        match parse_delta_elf_object(&obj_bytes) {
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
    let exe = match Elf64Info::parse(&binary, true) {
        Ok(info) => info,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };

    // Index all functions defined by delta objects.
    let mut delta_defined_names: FxHashSet<&str> = FxHashSet::default();
    for obj in &parsed_objs {
        for func in &obj.funcs {
            if !delta_defined_names.insert(func.name.as_str()) {
                return Ok(PatchOutcome::Fallback(format!(
                    "duplicate function definition `{}` across delta objects",
                    func.name
                )));
            }
        }
    }

    for &root in required_roots {
        if root.is_empty() {
            continue;
        }
        let Some(slot) = exe.text_slots.get(root) else {
            return Ok(PatchOutcome::Fallback(format!(
                "required delta root `{root}` not found in ELF64 .text"
            )));
        };
        if slot.aliased {
            return Ok(PatchOutcome::Fallback(format!(
                "required delta root `{root}` shares .text address with another symbol"
            )));
        }
        if !delta_defined_names.contains(root) {
            return Ok(PatchOutcome::Fallback(format!(
                "required delta root `{root}` not defined in delta object"
            )));
        }
    }

    let new_func_names: FxHashSet<&str> = parsed_objs
        .iter()
        .flat_map(|o| o.funcs.iter())
        .filter(|f| !exe.text_slots.contains_key(&f.name))
        .map(|f| f.name.as_str())
        .collect();

    struct PendingInPlace {
        name: String,
        vaddr: u64,
        fileoff: usize,
        slot_size: usize,
        bytes: Vec<u8>,
    }
    struct PendingPlaced {
        obj_idx: usize,
        func_idx: usize,
        trampoline_from: Option<(u64, usize, usize)>,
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
                    trampoline_from: None,
                });
                continue;
            };
            if slot.aliased {
                return Ok(PatchOutcome::Fallback(format!(
                    "function `{}` shares .text address with another symbol",
                    func.name
                )));
            }

            if !options.wide_mode
                && !func.uses_local_data
                && !elf_func_refs_new_func(func, &new_func_names)
                && func.code.len() <= slot.slot_size
            {
                let mut relocated = func.code.clone();
                match apply_x86_64_elf_relocs(
                    &mut relocated,
                    slot.vaddr,
                    &func.relocs,
                    &exe,
                    &empty_secs,
                    &empty_funcs,
                ) {
                    Ok(()) => {
                        let existing = &binary[slot.fileoff..slot.fileoff + relocated.len()];
                        if existing == relocated.as_slice() {
                            unchanged += 1;
                            continue;
                        }
                        in_place_patches.push(PendingInPlace {
                            name: func.name.clone(),
                            vaddr: slot.vaddr,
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
                trampoline_from: Some((slot.vaddr, slot.fileoff, slot.slot_size)),
            });
        }
    }

    if in_place_patches.is_empty() && placed.is_empty() && unchanged == 0 {
        return Ok(PatchOutcome::Fallback(
            "no matching ELF64 functions to patch".into(),
        ));
    }

    // Prepare `.wz.patch` + `.wz.data` + `.eh_frame` delta + trampolines completely in memory
    // before mutating `binary`.
    let has_any_eh_frame = parsed_objs.iter().any(|o| o.eh_frame.is_some());
    let mut patch_seg_write: Option<(usize, Vec<u8>)> = None;
    let mut data_seg_write: Option<(usize, Vec<u8>)> = None;
    let mut eh_trailer_write: Option<(usize, [u8; EH_FRAME_TRAILER_LEN])> = None;
    let mut trampolines: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut patch_segment_bytes = 0u64;

    if !placed.is_empty() || (has_any_eh_frame && !in_place_patches.is_empty()) {
        let Some(wz_patch) = exe.wz_patch_section() else {
            return Ok(PatchOutcome::Fallback(
                "ELF64 binary is not prepared with .wz.patch slack segment".into(),
            ));
        };
        let patch_vaddr = wz_patch.sh_addr;
        let patch_fileoff = wz_patch.sh_offset as usize;
        let patch_cap = wz_patch.sh_size as usize;

        let mut needed_objs: Vec<bool> = vec![false; parsed_objs.len()];
        for p in &placed {
            if parsed_objs[p.obj_idx].funcs[p.func_idx].uses_local_data {
                needed_objs[p.obj_idx] = true;
            }
        }

        let mut patch_buf: Vec<u8> = Vec::new();
        let mut data_buf: Vec<u8> = Vec::new();
        let mut local_sec_addrs: Vec<FxHashMap<SectionIndex, u64>> =
            vec![FxHashMap::default(); parsed_objs.len()];
        let mut placed_relro: Vec<(usize, usize, usize, u64)> = Vec::new(); // (obj_idx, relro_idx, off_in_data, vaddr)

        // Lay out reloc-free `.rodata` into `.wz.patch` and `.data.rel.ro` into `.wz.data`.
        for (obj_idx, &needed) in needed_objs.iter().enumerate() {
            if !needed {
                continue;
            }
            for rsect in &parsed_objs[obj_idx].rodata_sects {
                let off = align_up_usize(patch_buf.len(), rsect.align.max(16));
                if off
                    .checked_add(rsect.bytes.len())
                    .is_none_or(|end| end > patch_cap)
                {
                    return Ok(PatchOutcome::Fallback(
                        "delta .rodata exceeds .wz.patch slack capacity".into(),
                    ));
                }
                patch_buf.resize(off, 0xCC);
                patch_buf.extend_from_slice(&rsect.bytes);
                local_sec_addrs[obj_idx].insert(rsect.sec_idx, patch_vaddr + off as u64);
            }
            if !parsed_objs[obj_idx].relro_sects.is_empty() {
                let Some(wz_data) = exe.wz_data_section() else {
                    return Ok(PatchOutcome::Fallback(
                        "ELF64 binary is not prepared with .wz.data slack segment".into(),
                    ));
                };
                let data_vaddr = wz_data.sh_addr;
                let data_cap = wz_data.sh_size as usize;
                for (r_idx, dsect) in parsed_objs[obj_idx].relro_sects.iter().enumerate() {
                    let off = align_up_usize(data_buf.len(), dsect.align.max(8));
                    if off
                        .checked_add(dsect.bytes.len())
                        .is_none_or(|end| end > data_cap)
                    {
                        return Ok(PatchOutcome::Fallback(
                            "delta relocatable data exceeds .wz.data slack capacity".into(),
                        ));
                    }
                    data_buf.resize(off, 0);
                    data_buf.extend_from_slice(&dsect.bytes);
                    let vaddr = data_vaddr + off as u64;
                    local_sec_addrs[obj_idx].insert(dsect.sec_idx, vaddr);
                    placed_relro.push((obj_idx, r_idx, off, vaddr));
                }
            }
        }

        // Lay out all placed functions in `.wz.patch` aligned to 16 bytes.
        let mut func_offsets: Vec<usize> = Vec::with_capacity(placed.len());
        let mut placed_func_addrs: FxHashMap<String, u64> = FxHashMap::default();
        let mut all_patched_func_vaddrs: FxHashMap<String, u64> = FxHashMap::default();
        for p in &in_place_patches {
            all_patched_func_vaddrs.insert(p.name.clone(), p.vaddr);
        }
        for p in &placed {
            let func = &parsed_objs[p.obj_idx].funcs[p.func_idx];
            let off = align_up_usize(patch_buf.len(), func.align.max(16));
            if off
                .checked_add(func.code.len())
                .is_none_or(|end| end > patch_cap)
            {
                return Ok(PatchOutcome::Fallback(
                    "delta code exceeds .wz.patch slack capacity".into(),
                ));
            }
            patch_buf.resize(off, 0xCC);
            patch_buf.extend_from_slice(&func.code);
            func_offsets.push(off);
            let vaddr = patch_vaddr + off as u64;
            all_patched_func_vaddrs.insert(func.name.clone(), vaddr);
            if p.trampoline_from.is_none() {
                placed_func_addrs.insert(func.name.clone(), vaddr);
            }
        }

        // Resolve relocations inside `.wz.data` sections.
        for &(obj_idx, r_idx, off, vaddr) in &placed_relro {
            let dsect = &parsed_objs[obj_idx].relro_sects[r_idx];
            let slice = &mut data_buf[off..off + dsect.bytes.len()];
            if let Err(reason) = apply_x86_64_elf_relocs(
                slice,
                vaddr,
                &dsect.relocs,
                &exe,
                &local_sec_addrs[obj_idx],
                &placed_func_addrs,
            ) {
                return Ok(PatchOutcome::Fallback(format!(
                    "relocatable data section: {reason}"
                )));
            }
        }

        // Resolve relocations for every placed function and compute entry trampolines.
        let is_pie = exe.e_type == elf::ET_DYN;
        for (idx, p) in placed.iter().enumerate() {
            let func = &parsed_objs[p.obj_idx].funcs[p.func_idx];
            let off = func_offsets[idx];
            let new_vaddr = patch_vaddr + off as u64;
            let slice = &mut patch_buf[off..off + func.code.len()];
            if let Err(reason) = apply_x86_64_elf_relocs(
                slice,
                new_vaddr,
                &func.relocs,
                &exe,
                &local_sec_addrs[p.obj_idx],
                &placed_func_addrs,
            ) {
                return Ok(PatchOutcome::Fallback(format!("{}: {reason}", func.name)));
            }
            if let Some((old_vaddr, old_fileoff, old_slot_size)) = p.trampoline_from {
                let tramp = match encode_x86_64_trampoline_with_mode(
                    old_vaddr,
                    new_vaddr,
                    old_slot_size,
                    is_pie,
                    options.wide_mode,
                ) {
                    Ok(t) => t,
                    Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
                };
                trampolines.push((old_fileoff, tramp));
            }
        }

        // Relocate delta `.eh_frame` CIE/FDE records (if present) and append into `.wz.patch`.
        if has_any_eh_frame {
            let eh_start_off = align_up_usize(patch_buf.len(), 8);
            let eh_base_vaddr = patch_vaddr + eh_start_off as u64;
            match build_relocated_elf_eh_frame(
                &parsed_objs,
                eh_base_vaddr,
                &exe,
                &local_sec_addrs,
                &all_patched_func_vaddrs,
                is_pie,
            ) {
                Ok(Some((eh_bytes, cie_count, fde_count))) => {
                    let needed_end = eh_start_off
                        .checked_add(eh_bytes.len())
                        .and_then(|v| v.checked_add(EH_FRAME_TRAILER_LEN));
                    if needed_end.is_none_or(|end| end > patch_cap) {
                        return Ok(PatchOutcome::Fallback(
                            "delta .eh_frame exceeds .wz.patch slack capacity".into(),
                        ));
                    }
                    patch_buf.resize(eh_start_off, 0xCC);
                    patch_buf.extend_from_slice(&eh_bytes);
                    let info = EhFrameDeltaInfo {
                        vaddr: eh_base_vaddr,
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
            && let Some(wz_data) = exe.wz_data_section()
        {
            data_seg_write = Some((wz_data.sh_offset as usize, data_buf));
        }
    }

    // All checks and relocations succeeded; commit modifications to buffer and write atomically.
    for p in &in_place_patches {
        binary[p.fileoff..p.fileoff + p.bytes.len()].copy_from_slice(&p.bytes);
        let tail_start = p.fileoff + p.bytes.len();
        let tail_end = p.fileoff + p.slot_size;
        if tail_start < tail_end {
            binary[tail_start..tail_end].fill(0xCC);
        }
    }
    if let Some((off, seg_bytes)) = patch_seg_write {
        binary[off..off + seg_bytes.len()].copy_from_slice(&seg_bytes);
    }
    if let Some((off, seg_bytes)) = data_seg_write {
        binary[off..off + seg_bytes.len()].copy_from_slice(&seg_bytes);
    }
    if let Some((off, trailer)) = eh_trailer_write {
        binary[off..off + trailer.len()].copy_from_slice(&trailer);
    }
    let trampolined_count = trampolines.len();
    for (off, tramp) in trampolines {
        binary[off..off + tramp.len()].copy_from_slice(&tramp);
    }

    if !in_place_patches.is_empty() || trampolined_count > 0 || patch_segment_bytes > 0 {
        write_atomic_exec(binary_path, &binary, Some(binary_path))
            .map_err(|e| PatchError::io(format!("write {}", binary_path.display()), e))?;
    }

    Ok(PatchOutcome::Patched(PatchReport {
        functions_unchanged: unchanged,
        functions_patched_in_place: in_place_patches.len(),
        functions_trampolined: trampolined_count,
        patch_segment_bytes,
        code_signature_updated: false,
    }))
}

/// Helper exposed for tests across modules (`x86_64_elf` and `symbols`) to construct
/// realistic synthetic ELF64 x86-64 executables / PIEs with valid `Ehdr64`, `Phdr64`,
/// `Shdr64`, `.text`, `.plt`, `.got`, `.rela.plt`, `.dynsym`, `.dynstr`, `.symtab`,
/// `.strtab`, and `.shstrtab`.
#[cfg(test)]
pub(crate) struct SyntheticElfSpec<'a> {
    pub(crate) is_pie: bool,
    pub(crate) pad_after_phdr: usize,
    pub(crate) text_bytes: &'a [u8],
    /// `(name, offset_in_text, st_size)`
    pub(crate) text_symbols: &'a [(&'a str, u64, u64)],
    /// `(name, got_offset_index)` for dynamic PLT/GOT symbols
    pub(crate) dynamic_imports: &'a [&'a str],
    /// Extra defined data symbol names placed in a `.rodata` section
    pub(crate) rodata_symbols: &'a [(&'a str, &'a [u8])],
}

#[cfg(test)]
pub(crate) fn build_synthetic_elf64(spec: &SyntheticElfSpec<'_>) -> Vec<u8> {
    let base_vaddr: u64 = if spec.is_pie { 0 } else { 0x40_0000 };
    let text_vaddr = base_vaddr + 0x1000;
    let plt_vaddr = base_vaddr + 0x2000;
    let rodata_vaddr = base_vaddr + 0x3000;
    let got_vaddr = base_vaddr + 0x4000;

    // 4 program headers: PT_PHDR, PT_LOAD (hdr+text+plt+rodata RX), PT_LOAD (got RW), PT_GNU_STACK
    let phnum: u16 = 4;
    let phoff: u64 = 64;
    let ph_bytes = (phnum as usize) * ELF64_PHDR_SIZE;
    let _after_ph = (phoff as usize) + ph_bytes + spec.pad_after_phdr;

    // Layout:
    // Page 0 (0x0000..0x1000): ELF header + PHDR table (+ optional padding; if pad_after_phdr == 0, put a dummy note right after phdr so in-place expansion is blocked!)
    // Page 1 (0x1000..0x2000): .text
    // Page 2 (0x2000..0x3000): .plt (16B per dynamic import)
    // Page 3 (0x3000..0x4000): .rodata
    // Page 4 (0x4000..0x5000): .got (8B per dynamic import)
    let mut buf = vec![0u8; 0x5000];

    // Write dummy non-zero marker right after PHDRs when pad_after_phdr == 0 to force PHDR relocation.
    let marker_off = (phoff as usize) + ph_bytes + spec.pad_after_phdr;
    if spec.pad_after_phdr == 0 && marker_off + 16 < 0x1000 {
        buf[marker_off..marker_off + 4].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    }

    // .text at 0x1000
    assert!(spec.text_bytes.len() <= 0x1000);
    buf[0x1000..0x1000 + spec.text_bytes.len()].copy_from_slice(spec.text_bytes);

    // .plt at 0x2000: each stub is `endbr64; jmp qword ptr [rip + disp32]` (16-byte stride)
    for (i, _) in spec.dynamic_imports.iter().enumerate() {
        let stub_off = 0x2000 + i * 16;
        let stub_vaddr = plt_vaddr + (i * 16) as u64;
        let target_got = got_vaddr + (i * 8) as u64;
        let next_rip = stub_vaddr + 10;
        let disp = (target_got as i64 - next_rip as i64) as i32;
        buf[stub_off..stub_off + 4].copy_from_slice(&[0xF3, 0x0F, 0x1E, 0xFA]); // endbr64
        buf[stub_off + 4] = 0xFF;
        buf[stub_off + 5] = 0x25;
        buf[stub_off + 6..stub_off + 10].copy_from_slice(&disp.to_le_bytes());
    }
    let plt_size = (spec.dynamic_imports.len() * 16).max(16) as u64;

    // .rodata at 0x3000
    let mut ro_cursor = 0usize;
    let mut ro_sym_addrs: Vec<(&str, u64, u64)> = Vec::new();
    for &(name, data) in spec.rodata_symbols {
        ro_cursor = align_up_usize(ro_cursor, 8);
        buf[0x3000 + ro_cursor..0x3000 + ro_cursor + data.len()].copy_from_slice(data);
        ro_sym_addrs.push((name, rodata_vaddr + ro_cursor as u64, data.len() as u64));
        ro_cursor += data.len();
    }
    let rodata_size = ro_cursor.max(16) as u64;
    let got_size = (spec.dynamic_imports.len() * 8).max(8) as u64;

    // Build .dynstr, .dynsym, .rela.plt, .strtab, .symtab, .shstrtab after 0x5000.
    let mut dynstr = vec![0u8];
    let mut dynsym = vec![0u8; ELF64_SYM_SIZE]; // STN_UNDEF
    let mut rela_plt = Vec::new();
    for (i, &name) in spec.dynamic_imports.iter().enumerate() {
        let name_off = dynstr.len() as u32;
        dynstr.extend_from_slice(name.as_bytes());
        dynstr.push(0);
        let mut sym = [0u8; ELF64_SYM_SIZE];
        write_le_u32(&mut sym, 0, name_off);
        sym[4] = (elf::STB_GLOBAL << 4) | elf::STT_FUNC;
        write_le_u16(&mut sym, 6, elf::SHN_UNDEF);
        dynsym.extend_from_slice(&sym);

        let sym_idx = (i + 1) as u64;
        let r_offset = got_vaddr + (i * 8) as u64;
        let r_info = (sym_idx << 32) | (elf::R_X86_64_JUMP_SLOT as u64);
        let mut rela = [0u8; ELF64_RELA_SIZE];
        write_le_u64(&mut rela, 0, r_offset);
        write_le_u64(&mut rela, 8, r_info);
        write_le_u64(&mut rela, 16, 0);
        rela_plt.extend_from_slice(&rela);
    }

    let mut strtab = vec![0u8];
    let mut symtab = vec![0u8; ELF64_SYM_SIZE]; // STN_UNDEF
    // Section indices:
    // 0: NULL, 1: .text, 2: .plt, 3: .rodata, 4: .got, 5: .dynsym, 6: .dynstr,
    // 7: .rela.plt, 8: .symtab, 9: .strtab, 10: .shstrtab
    for &(name, off, sz) in spec.text_symbols {
        let name_off = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        let mut sym = [0u8; ELF64_SYM_SIZE];
        write_le_u32(&mut sym, 0, name_off);
        sym[4] = (elf::STB_GLOBAL << 4) | elf::STT_FUNC;
        write_le_u16(&mut sym, 6, 1); // .text
        write_le_u64(&mut sym, 8, text_vaddr + off);
        write_le_u64(&mut sym, 16, sz);
        symtab.extend_from_slice(&sym);
    }
    for &(name, vaddr, sz) in &ro_sym_addrs {
        let name_off = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        let mut sym = [0u8; ELF64_SYM_SIZE];
        write_le_u32(&mut sym, 0, name_off);
        sym[4] = (elf::STB_GLOBAL << 4) | elf::STT_OBJECT;
        write_le_u16(&mut sym, 6, 3); // .rodata
        write_le_u64(&mut sym, 8, vaddr);
        write_le_u64(&mut sym, 16, sz);
        symtab.extend_from_slice(&sym);
    }

    let mut shstrtab = vec![0u8];
    let mut add_shname = |s: &str| -> u32 {
        let off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(s.as_bytes());
        shstrtab.push(0);
        off
    };
    let n_text = add_shname(".text");
    let n_plt = add_shname(".plt");
    let n_rodata = add_shname(".rodata");
    let n_got = add_shname(".got");
    let n_dynsym = add_shname(".dynsym");
    let n_dynstr = add_shname(".dynstr");
    let n_rela_plt = add_shname(".rela.plt");
    let n_symtab = add_shname(".symtab");
    let n_strtab = add_shname(".strtab");
    let n_shstrtab = add_shname(".shstrtab");

    let dynsym_off = align_up_usize(buf.len(), 8);
    buf.resize(dynsym_off, 0);
    buf.extend_from_slice(&dynsym);

    let dynstr_off = buf.len();
    buf.extend_from_slice(&dynstr);

    let rela_plt_off = align_up_usize(buf.len(), 8);
    buf.resize(rela_plt_off, 0);
    buf.extend_from_slice(&rela_plt);

    let symtab_off = align_up_usize(buf.len(), 8);
    buf.resize(symtab_off, 0);
    buf.extend_from_slice(&symtab);

    let strtab_off = buf.len();
    buf.extend_from_slice(&strtab);

    let shstrtab_off = buf.len();
    buf.extend_from_slice(&shstrtab);

    let shdrs = [
        ElfShdr {
            name: String::new(),
            sh_name: 0,
            sh_type: elf::SHT_NULL,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: 0,
            sh_size: 0,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 0,
            sh_entsize: 0,
        },
        ElfShdr {
            name: ".text".into(),
            sh_name: n_text,
            sh_type: elf::SHT_PROGBITS,
            sh_flags: (elf::SHF_ALLOC | elf::SHF_EXECINSTR) as u64,
            sh_addr: text_vaddr,
            sh_offset: 0x1000,
            sh_size: spec.text_bytes.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 16,
            sh_entsize: 0,
        },
        ElfShdr {
            name: ".plt".into(),
            sh_name: n_plt,
            sh_type: elf::SHT_PROGBITS,
            sh_flags: (elf::SHF_ALLOC | elf::SHF_EXECINSTR) as u64,
            sh_addr: plt_vaddr,
            sh_offset: 0x2000,
            sh_size: plt_size,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 16,
            sh_entsize: 16,
        },
        ElfShdr {
            name: ".rodata".into(),
            sh_name: n_rodata,
            sh_type: elf::SHT_PROGBITS,
            sh_flags: elf::SHF_ALLOC as u64,
            sh_addr: rodata_vaddr,
            sh_offset: 0x3000,
            sh_size: rodata_size,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 8,
            sh_entsize: 0,
        },
        ElfShdr {
            name: ".got".into(),
            sh_name: n_got,
            sh_type: elf::SHT_PROGBITS,
            sh_flags: (elf::SHF_ALLOC | elf::SHF_WRITE) as u64,
            sh_addr: got_vaddr,
            sh_offset: 0x4000,
            sh_size: got_size,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 8,
            sh_entsize: 8,
        },
        ElfShdr {
            name: ".dynsym".into(),
            sh_name: n_dynsym,
            sh_type: elf::SHT_DYNSYM,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: dynsym_off as u64,
            sh_size: dynsym.len() as u64,
            sh_link: 6, // .dynstr
            sh_info: 1,
            sh_addralign: 8,
            sh_entsize: ELF64_SYM_SIZE as u64,
        },
        ElfShdr {
            name: ".dynstr".into(),
            sh_name: n_dynstr,
            sh_type: elf::SHT_STRTAB,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: dynstr_off as u64,
            sh_size: dynstr.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
        },
        ElfShdr {
            name: ".rela.plt".into(),
            sh_name: n_rela_plt,
            sh_type: elf::SHT_RELA,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: rela_plt_off as u64,
            sh_size: rela_plt.len() as u64,
            sh_link: 5, // .dynsym
            sh_info: 2, // .plt
            sh_addralign: 8,
            sh_entsize: ELF64_RELA_SIZE as u64,
        },
        ElfShdr {
            name: ".symtab".into(),
            sh_name: n_symtab,
            sh_type: elf::SHT_SYMTAB,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: symtab_off as u64,
            sh_size: symtab.len() as u64,
            sh_link: 9, // .strtab
            sh_info: 1,
            sh_addralign: 8,
            sh_entsize: ELF64_SYM_SIZE as u64,
        },
        ElfShdr {
            name: ".strtab".into(),
            sh_name: n_strtab,
            sh_type: elf::SHT_STRTAB,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: strtab_off as u64,
            sh_size: strtab.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
        },
        ElfShdr {
            name: ".shstrtab".into(),
            sh_name: n_shstrtab,
            sh_type: elf::SHT_STRTAB,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: shstrtab_off as u64,
            sh_size: shstrtab.len() as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
        },
    ];

    let shoff = align_up_usize(buf.len(), 8);
    buf.resize(shoff, 0);
    for sh in &shdrs {
        buf.extend_from_slice(&sh.encode());
    }

    // Write ELF64 header
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = elf::ELFCLASS64;
    buf[5] = elf::ELFDATA2LSB;
    buf[6] = 1; // EV_CURRENT
    write_le_u16(&mut buf, 16, if spec.is_pie { elf::ET_DYN } else { elf::ET_EXEC });
    write_le_u16(&mut buf, 18, elf::EM_X86_64);
    write_le_u32(&mut buf, 20, 1); // EV_CURRENT
    write_le_u64(&mut buf, 24, text_vaddr); // e_entry
    write_le_u64(&mut buf, 32, phoff);
    write_le_u64(&mut buf, 40, shoff as u64);
    write_le_u16(&mut buf, 52, ELF64_EHDR_SIZE as u16);
    write_le_u16(&mut buf, 54, ELF64_PHDR_SIZE as u16);
    write_le_u16(&mut buf, 56, phnum);
    write_le_u16(&mut buf, 58, ELF64_SHDR_SIZE as u16);
    write_le_u16(&mut buf, 60, shdrs.len() as u16);
    write_le_u16(&mut buf, 62, 10); // .shstrtab

    // Write Program Headers
    let phdrs = [
        ElfPhdr {
            p_type: elf::PT_PHDR,
            p_flags: elf::PF_R,
            p_offset: phoff,
            p_vaddr: base_vaddr + phoff,
            p_paddr: base_vaddr + phoff,
            p_filesz: ph_bytes as u64,
            p_memsz: ph_bytes as u64,
            p_align: 8,
        },
        ElfPhdr {
            p_type: elf::PT_LOAD,
            p_flags: elf::PF_R | elf::PF_X,
            p_offset: 0,
            p_vaddr: base_vaddr,
            p_paddr: base_vaddr,
            p_filesz: 0x4000,
            p_memsz: 0x4000,
            p_align: ELF_PAGE_SIZE,
        },
        ElfPhdr {
            p_type: elf::PT_LOAD,
            p_flags: elf::PF_R | elf::PF_W,
            p_offset: 0x4000,
            p_vaddr: got_vaddr,
            p_paddr: got_vaddr,
            p_filesz: 0x1000,
            p_memsz: 0x1000,
            p_align: ELF_PAGE_SIZE,
        },
        ElfPhdr {
            p_type: elf::PT_GNU_STACK,
            p_flags: elf::PF_R | elf::PF_W,
            p_offset: 0,
            p_vaddr: 0,
            p_paddr: 0,
            p_filesz: 0,
            p_memsz: 0,
            p_align: 16,
        },
    ];
    for (i, p) in phdrs.iter().enumerate() {
        let o = (phoff as usize) + i * ELF64_PHDR_SIZE;
        buf[o..o + ELF64_PHDR_SIZE].copy_from_slice(&p.encode());
    }
    buf
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prepared_base_matches_source;
    use object::write::{Object, Relocation as WriteReloc, StandardSection, Symbol, SymbolSection};
    use object::{BinaryFormat, SymbolFlags, SymbolScope};

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("wz-elf64-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn prepares_elf64_both_inplace_and_relocated_phdrs_with_valid_pt_load_invariants() {
        for (tag, is_pie, pad) in [
            ("pie-reloc-phdr", true, 0usize),
            ("exec-inplace-phdr", false, 256usize),
        ] {
            let dir = temp_dir(tag);
            let src = dir.join("app.prev");
            let prep = dir.join("app.prev.prepared");

            let raw = build_synthetic_elf64(&SyntheticElfSpec {
                is_pie,
                pad_after_phdr: pad,
                text_bytes: &[0x90; 64],
                text_symbols: &[("target_fn", 0, 16), ("helper_fn", 16, 16)],
                dynamic_imports: &["puts"],
                rodata_symbols: &[("BASE_MSG", b"hello\0")],
            });
            fs::write(&src, &raw).unwrap();

            assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());
            assert!(prepared_base_matches_source(&src, &prep));

            let prepared_bytes = fs::read(&prep).unwrap();
            // Must parse cleanly via `object::File::parse`.
            let parsed = object::File::parse(prepared_bytes.as_slice()).unwrap();
            assert_eq!(parsed.architecture(), Architecture::X86_64);
            assert!(parsed.section_by_name(WZ_PATCH_SECTION).is_some());
            assert!(parsed.section_by_name(WZ_DATA_SECTION).is_some());
            assert!(parsed.section_by_name(WZ_SYMIDX_SECTION).is_some());

            // Verify ELF64 PT_LOAD invariants: ascending vaddr, page congruence, non-overlapping.
            let info = Elf64Info::parse(&prepared_bytes, true).unwrap();
            let loads: Vec<&ElfPhdr> = info
                .phdrs
                .iter()
                .filter(|p| p.p_type == elf::PT_LOAD)
                .collect();
            assert_eq!(loads.len(), 4, "tag={tag}");
            for w in loads.windows(2) {
                assert!(
                    w[0].p_vaddr + w[0].p_memsz <= w[1].p_vaddr,
                    "overlapping or unsorted PT_LOADs in {tag}"
                );
            }
            for p in &loads {
                assert_eq!(p.p_offset % p.p_align, p.p_vaddr % p.p_align);
            }
            // Verify PT_PHDR points to active e_phoff and is covered by a PT_LOAD.
            let pt_phdr = info
                .phdrs
                .iter()
                .find(|p| p.p_type == elf::PT_PHDR)
                .unwrap();
            assert_eq!(pt_phdr.p_offset, info.e_phoff);
            assert_eq!(pt_phdr.p_filesz, (info.e_phnum as u64) * (ELF64_PHDR_SIZE as u64));
            assert!(loads.iter().any(|l| {
                pt_phdr.p_vaddr >= l.p_vaddr
                    && pt_phdr.p_vaddr + pt_phdr.p_memsz <= l.p_vaddr + l.p_filesz
            }));

            // Verify `.wz.patch` is page-aligned, filled with `0xCC`, and `.wz.symidx` starts with `WZELFSY1`.
            let wz_patch = info.wz_patch_section().unwrap();
            assert_eq!(wz_patch.sh_size, 0x4000);
            assert_eq!(
                wz_patch.sh_addr % ELF_PAGE_SIZE,
                0,
                "tag={tag}: .wz.patch sh_addr must be 4 KiB aligned"
            );
            assert_eq!(
                wz_patch.sh_offset % ELF_PAGE_SIZE,
                0,
                "tag={tag}: .wz.patch sh_offset must be 4 KiB aligned"
            );
            assert_eq!(wz_patch.sh_addralign, ELF_PAGE_SIZE);
            let p_off = wz_patch.sh_offset as usize;
            assert!(prepared_bytes[p_off..p_off + 64].iter().all(|&b| b == 0xCC));
            let symidx_sh = info
                .shdrs
                .iter()
                .find(|s| s.name == WZ_SYMIDX_SECTION)
                .unwrap();
            let s_off = symidx_sh.sh_offset as usize;
            assert_eq!(&prepared_bytes[s_off..s_off + 8], ELF_SYMIDX_MAGIC);

            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn patches_inplace_and_skips_unchanged_functions() {
        let dir = temp_dir("inplace");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");
        let work = dir.join("app");
        let delta_o = dir.join("delta.o");

        let mut text = [0x90u8; 32];
        // Original `target_fn` at offset 0: `mov eax, 1; ret` (6 bytes)
        text[0..6].copy_from_slice(&[0xB8, 1, 0, 0, 0, 0xC3]);
        let raw = build_synthetic_elf64(&SyntheticElfSpec {
            is_pie: true,
            pad_after_phdr: 0,
            text_bytes: &text,
            text_symbols: &[("target_fn", 0, 16), ("callee_fn", 16, 16)],
            dynamic_imports: &[],
            rodata_symbols: &[],
        });
        fs::write(&src, &raw).unwrap();
        assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());
        fs::copy(&prep, &work).unwrap();

        // Build delta `.o`: `mov eax, 42; ret` (6 bytes <= 16B slot -> in-place patch!)
        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let text_sec = obj.section_id(StandardSection::Text);
        let new_code = [0xB8, 42, 0, 0, 0, 0xC3];
        let fn_off = obj.append_section_data(text_sec, &new_code, 16);
        obj.add_symbol(Symbol {
            name: b"target_fn".to_vec(),
            value: fn_off,
            size: new_code.len() as u64,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(text_sec),
            flags: SymbolFlags::None,
        });
        fs::write(&delta_o, obj.write().unwrap()).unwrap();

        let out = patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["target_fn"]).unwrap();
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

        // Re-applying identical code reports `functions_unchanged == 1`.
        let out2 =
            patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["target_fn"]).unwrap();
        match out2 {
            PatchOutcome::Patched(rep) => {
                assert_eq!(rep.functions_unchanged, 1);
                assert_eq!(rep.functions_patched_in_place, 0);
            }
            PatchOutcome::Fallback(why) => panic!("unexpected fallback: {why}"),
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn patches_growing_nonleaf_function_with_trampoline_rodata_plt_got_and_new_helper() {
        let dir = temp_dir("trampoline");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");
        let work = dir.join("app");
        let delta_o = dir.join("delta.o");

        let raw = build_synthetic_elf64(&SyntheticElfSpec {
            is_pie: true,
            pad_after_phdr: 0,
            text_bytes: &[0x90; 48],
            text_symbols: &[
                ("target_fn", 0, 16),
                ("base_callee", 16, 16),
                ("tail_fn", 32, 16),
            ],
            dynamic_imports: &["puts"],
            rodata_symbols: &[("BASE_CONST", b"base-const\0")],
        });
        fs::write(&src, &raw).unwrap();
        assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());
        fs::copy(&prep, &work).unwrap();

        // Build a growing non-leaf `target_fn` (36 bytes > 16B slot):
        //   0..7:   48 8D 3D 00 00 00 00  lea rdi, [rip + local_msg]  (R_X86_64_PC32, addend=-4)
        //   7..12:  E8 00 00 00 00        call puts@PLT               (R_X86_64_PLT32, addend=-4)
        //  12..17:  E8 00 00 00 00        call base_callee            (R_X86_64_PLT32, addend=-4)
        //  17..22:  E8 00 00 00 00        call new_helper             (R_X86_64_PLT32, addend=-4)
        //  22..29:  48 8B 05 00 00 00 00  mov rax, [rip + puts@GOT]   (R_X86_64_GOTPCREL, addend=-4)
        //  29..36:  48 8B 0D 00 00 00 00  mov rcx, [rip + BASE_CONST] (R_X86_64_REX_GOTPCRELX -> relax to LEA!)
        //  36:      C3                    ret
        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let text_sec = obj.section_id(StandardSection::Text);
        let ro_sec = obj.section_id(StandardSection::ReadOnlyData);

        let ro_off = obj.append_section_data(ro_sec, b"patched-string!\0", 16);
        let ro_sym = obj.add_symbol(Symbol {
            name: b".Lstr0".to_vec(),
            value: ro_off,
            size: 16,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(ro_sec),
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

        let fn_code: [u8; 37] = [
            0x48, 0x8D, 0x3D, 0, 0, 0, 0, // lea rdi, [rip + disp]
            0xE8, 0, 0, 0, 0, // call puts
            0xE8, 0, 0, 0, 0, // call base_callee
            0xE8, 0, 0, 0, 0, // call new_helper
            0x48, 0x8B, 0x05, 0, 0, 0, 0, // mov rax, [rip + puts@GOTPCREL]
            0x48, 0x8B, 0x0D, 0, 0, 0, 0, // mov rcx, [rip + BASE_CONST@REX_GOTPCRELX]
            0xC3, // ret
        ];
        let target_off = obj.append_section_data(text_sec, &fn_code, 16);
        obj.add_symbol(Symbol {
            name: b"target_fn".to_vec(),
            value: target_off,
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
            name: b"new_helper".to_vec(),
            value: helper_off,
            size: helper_code.len() as u64,
            kind: SymbolKind::Text,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(text_sec),
            flags: SymbolFlags::None,
        });

        let rels = [
            (target_off + 3, ro_sym, elf::R_X86_64_PC32, -4i64),
            (target_off + 8, puts_sym, elf::R_X86_64_PLT32, -4),
            (target_off + 13, callee_sym, elf::R_X86_64_PLT32, -4),
            (target_off + 18, helper_sym, elf::R_X86_64_PLT32, -4),
            (target_off + 25, puts_sym, elf::R_X86_64_GOTPCREL, -4),
            (
                target_off + 32,
                base_const_sym,
                elf::R_X86_64_REX_GOTPCRELX,
                -4,
            ),
        ];
        for (offset, symbol, r_type, addend) in rels {
            obj.add_relocation(
                text_sec,
                WriteReloc {
                    offset,
                    symbol,
                    addend,
                    flags: RelocationFlags::Elf { r_type },
                },
            )
            .unwrap();
        }
        fs::write(&delta_o, obj.write().unwrap()).unwrap();

        let out = patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["target_fn"]).unwrap();
        match out {
            PatchOutcome::Patched(rep) => {
                assert_eq!(rep.functions_trampolined, 1);
                assert!(rep.patch_segment_bytes >= 50);
            }
            PatchOutcome::Fallback(why) => panic!("unexpected fallback: {why}"),
        }

        // Verify trampoline + all 6 relocations in the patched binary!
        let patched = fs::read(&work).unwrap();
        let info = Elf64Info::parse(&patched, true).unwrap();
        let wz_patch = info.wz_patch_section().unwrap();

        // 1. Trampoline at `.text+0` (vaddr 0x1000, fileoff 0x1000)
        assert_eq!(patched[0x1000], 0xE9);
        let tramp_disp = i32::from_le_bytes(patched[0x1001..0x1005].try_into().unwrap());
        let target_fn_new_vaddr = (0x1000i64 + 5 + tramp_disp as i64) as u64;
        assert!(target_fn_new_vaddr >= wz_patch.sh_addr);
        assert!(target_fn_new_vaddr < wz_patch.sh_addr + wz_patch.sh_size);

        let fn_fileoff =
            wz_patch.sh_offset as usize + (target_fn_new_vaddr - wz_patch.sh_addr) as usize;
        let code = &patched[fn_fileoff..fn_fileoff + fn_code.len()];

        // 2. RIP-relative `.rodata` load points to `"patched-string!\0"` inside `.wz.patch`
        let ro_disp = i32::from_le_bytes(code[3..7].try_into().unwrap());
        let ro_target_vaddr = ((target_fn_new_vaddr + 7) as i64 + ro_disp as i64) as u64;
        let ro_fileoff =
            wz_patch.sh_offset as usize + (ro_target_vaddr - wz_patch.sh_addr) as usize;
        assert_eq!(&patched[ro_fileoff..ro_fileoff + 16], b"patched-string!\0");

        // 3. `call puts` resolves to `.plt` stub at vaddr 0x2000
        let puts_disp = i32::from_le_bytes(code[8..12].try_into().unwrap());
        assert_eq!(((target_fn_new_vaddr + 12) as i64 + puts_disp as i64) as u64, 0x2000);

        // 4. `call base_callee` resolves to vaddr 0x1010
        let callee_disp = i32::from_le_bytes(code[13..17].try_into().unwrap());
        assert_eq!(
            ((target_fn_new_vaddr + 17) as i64 + callee_disp as i64) as u64,
            0x1010
        );

        // 5. `call new_helper` resolves to placed `new_helper` bytes inside `.wz.patch`
        let helper_disp = i32::from_le_bytes(code[18..22].try_into().unwrap());
        let helper_vaddr = ((target_fn_new_vaddr + 22) as i64 + helper_disp as i64) as u64;
        let helper_fileoff =
            wz_patch.sh_offset as usize + (helper_vaddr - wz_patch.sh_addr) as usize;
        assert_eq!(&patched[helper_fileoff..helper_fileoff + 6], &helper_code);

        // 6. `mov rax, [rip + puts@GOTPCREL]` resolves to `.got` slot at vaddr 0x4000
        let got_disp = i32::from_le_bytes(code[25..29].try_into().unwrap());
        assert_eq!(((target_fn_new_vaddr + 29) as i64 + got_disp as i64) as u64, 0x4000);

        // 7. `REX_GOTPCRELX` on locally defined `BASE_CONST` relaxed `0x8B` -> `0x8D` (LEA) pointing to 0x3000
        assert_eq!(code[30], 0x8D, "expected MOV->LEA GOT relaxation");
        let const_disp = i32::from_le_bytes(code[32..36].try_into().unwrap());
        assert_eq!(
            ((target_fn_new_vaddr + 36) as i64 + const_disp as i64) as u64,
            0x3000
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fails_closed_on_missing_root_short_slot_aliased_unresolved_mutable_and_unprepared() {
        let dir = temp_dir("failclosed");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");
        let work = dir.join("app");
        let delta_o = dir.join("delta.o");

        let raw = build_synthetic_elf64(&SyntheticElfSpec {
            is_pie: true,
            pad_after_phdr: 0,
            text_bytes: &[0x90; 64],
            text_symbols: &[
                ("tiny_fn", 0, 3),
                ("normal_fn", 3, 16),
                ("alias_a", 20, 16),
                ("alias_b", 20, 16),
            ],
            dynamic_imports: &[],
            rodata_symbols: &[],
        });
        fs::write(&src, &raw).unwrap();
        assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x1000, 0x1000).unwrap());

        // Helper to build a single-function delta ELF `.o`.
        let write_fn_obj = |name: &str, code: &[u8], extra_data: Option<&[u8]>, ext_call: Option<&str>, abs64: bool| {
            let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
            let text_sec = obj.section_id(StandardSection::Text);
            let off = obj.append_section_data(text_sec, code, 16);
            obj.add_symbol(Symbol {
                name: name.as_bytes().to_vec(),
                value: off,
                size: code.len() as u64,
                kind: SymbolKind::Text,
                scope: SymbolScope::Linkage,
                weak: false,
                section: SymbolSection::Section(text_sec),
                flags: SymbolFlags::None,
            });
            if let Some(d) = extra_data {
                let data_sec = obj.section_id(StandardSection::Data);
                obj.append_section_data(data_sec, d, 8);
            }
            if let Some(callee) = ext_call {
                let sym = obj.add_symbol(Symbol {
                    name: callee.as_bytes().to_vec(),
                    value: 0,
                    size: 0,
                    kind: SymbolKind::Text,
                    scope: SymbolScope::Dynamic,
                    weak: false,
                    section: SymbolSection::Undefined,
                    flags: SymbolFlags::None,
                });
                obj.add_relocation(
                    text_sec,
                    WriteReloc {
                        offset: off + 1,
                        symbol: sym,
                        addend: -4,
                        flags: RelocationFlags::Elf {
                            r_type: if abs64 {
                                elf::R_X86_64_64
                            } else {
                                elf::R_X86_64_PLT32
                            },
                        },
                    },
                )
                .unwrap();
            }
            fs::write(&delta_o, obj.write().unwrap()).unwrap();
        };

        // 1. Short slot (< 5B) needing trampoline must fail closed without touching binary.
        fs::copy(&prep, &work).unwrap();
        let orig = fs::read(&work).unwrap();
        write_fn_obj("tiny_fn", &[0x90; 12], None, None, false);
        let out = patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["tiny_fn"]).unwrap();
        assert!(matches!(out, PatchOutcome::Fallback(ref m) if m.contains("too small")), "{out:?}");
        assert_eq!(fs::read(&work).unwrap(), orig);

        // 2. Aliased function address must fail closed.
        write_fn_obj("alias_a", &[0xC3], None, None, false);
        let out = patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["alias_a"]).unwrap();
        assert!(matches!(out, PatchOutcome::Fallback(ref m) if m.contains("shares .text address")), "{out:?}");
        assert_eq!(fs::read(&work).unwrap(), orig);

        // 3. Missing required root must fail closed.
        write_fn_obj("normal_fn", &[0xC3], None, None, false);
        let out = patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["no_such_fn"]).unwrap();
        assert!(matches!(out, PatchOutcome::Fallback(ref m) if m.contains("not found")), "{out:?}");
        assert_eq!(fs::read(&work).unwrap(), orig);

        // 4. Unresolved external symbol must fail closed.
        write_fn_obj("normal_fn", &[0xE8, 0, 0, 0, 0, 0xC3], None, Some("ghost_fn"), false);
        let out = patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["normal_fn"]).unwrap();
        assert!(matches!(out, PatchOutcome::Fallback(ref m) if m.contains("unresolved")), "{out:?}");
        assert_eq!(fs::read(&work).unwrap(), orig);

        // 5. Mutable `.data` section in delta object must fail closed.
        write_fn_obj("normal_fn", &[0xC3], Some(&[1, 2, 3, 4]), None, false);
        let out = patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["normal_fn"]).unwrap();
        assert!(matches!(out, PatchOutcome::Fallback(ref m) if m.contains("mutable data")), "{out:?}");
        assert_eq!(fs::read(&work).unwrap(), orig);

        // 6. `R_X86_64_64` in PIE must fail closed.
        write_fn_obj("normal_fn", &[0x48, 0, 0, 0, 0, 0, 0, 0, 0, 0xC3], None, Some("tiny_fn"), true);
        let out = patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["normal_fn"]).unwrap();
        assert!(matches!(out, PatchOutcome::Fallback(ref m) if m.contains("PIE")), "{out:?}");
        assert_eq!(fs::read(&work).unwrap(), orig);

        // 7. Growing function against UNPREPARED ELF (no `.wz.patch`) must fail closed.
        let unprep = dir.join("unprepared");
        fs::write(&unprep, &raw).unwrap();
        write_fn_obj("normal_fn", &[0x90; 32], None, None, false);
        let out = patch_elf_x86_64_with_roots(&unprep, &[delta_o.as_path()], &["normal_fn"]).unwrap();
        assert!(matches!(out, PatchOutcome::Fallback(ref m) if m.contains(".wz.patch")), "{out:?}");
        assert_eq!(fs::read(&unprep).unwrap(), raw);

        // 8. Slack capacity overflow must fail closed.
        write_fn_obj("normal_fn", &[0x90; 0x2000], None, None, false);
        let out = patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["normal_fn"]).unwrap();
        assert!(matches!(out, PatchOutcome::Fallback(ref m) if m.contains("slack capacity")), "{out:?}");
        assert_eq!(fs::read(&work).unwrap(), orig);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn encodes_far_trampoline_for_et_exec_and_rejects_for_pie() {
        // Beyond ±2 GiB displacement: ET_EXEC with >= 14B slot emits `ff 25 00 00 00 00 <target64>`.
        let from = 0x0040_1000u64;
        let to = 0x0001_4000_1000u64;
        let far = encode_x86_64_trampoline(from, to, 14, false).expect("ET_EXEC far trampoline");
        assert_eq!(far.len(), 14);
        assert_eq!(&far[0..6], &[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
        assert_eq!(u64::from_le_bytes(far[6..14].try_into().unwrap()), to);

        // Fails closed for PIE (absolute address is not ASLR-safe) and for slots < 14B.
        assert!(encode_x86_64_trampoline(from, to, 14, true).is_err());
        assert!(encode_x86_64_trampoline(from, to, 13, false).is_err());
    }

    #[test]
    fn patches_et_exec_with_relocatable_data_in_wz_data() {
        let dir = temp_dir("exec-relro");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");
        let work = dir.join("app");
        let delta_o = dir.join("delta.o");

        let raw = build_synthetic_elf64(&SyntheticElfSpec {
            is_pie: false,
            pad_after_phdr: 256,
            text_bytes: &[0x90; 32],
            text_symbols: &[("target_fn", 0, 16), ("callee_fn", 16, 16)],
            dynamic_imports: &[],
            rodata_symbols: &[],
        });
        fs::write(&src, &raw).unwrap();
        assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());
        fs::copy(&prep, &work).unwrap();

        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let text_sec = obj.section_id(StandardSection::Text);
        let relro_sec = obj.add_section(
            vec![],
            b".data.rel.ro".to_vec(),
            SectionKind::ReadOnlyDataWithRel,
        );
        let callee_sym = obj.add_symbol(Symbol {
            name: b"callee_fn".to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        let vt_off = obj.append_section_data(relro_sec, &[0u8; 8], 8);
        let vt_sym = obj.add_symbol(Symbol {
            name: b".Lvtable".to_vec(),
            value: vt_off,
            size: 8,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(relro_sec),
            flags: SymbolFlags::None,
        });
        obj.add_relocation(
            relro_sec,
            WriteReloc {
                offset: vt_off,
                symbol: callee_sym,
                addend: 0,
                flags: RelocationFlags::Elf {
                    r_type: elf::R_X86_64_64,
                },
            },
        )
        .unwrap();

        // `lea rax, [rip + .Lvtable]; ret`
        let fn_code = [0x48, 0x8D, 0x05, 0, 0, 0, 0, 0xC3];
        let fn_off = obj.append_section_data(text_sec, &fn_code, 16);
        obj.add_symbol(Symbol {
            name: b"target_fn".to_vec(),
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
                flags: RelocationFlags::Elf {
                    r_type: elf::R_X86_64_PC32,
                },
            },
        )
        .unwrap();
        fs::write(&delta_o, obj.write().unwrap()).unwrap();

        let out = patch_elf_x86_64(&work, &[delta_o.as_path()]).unwrap();
        match out {
            PatchOutcome::Patched(rep) => assert_eq!(rep.functions_trampolined, 1),
            PatchOutcome::Fallback(why) => panic!("unexpected fallback: {why}"),
        }

        let patched = fs::read(&work).unwrap();
        let info = Elf64Info::parse(&patched, true).unwrap();
        let wz_data = info.wz_data_section().unwrap();
        let d_off = wz_data.sh_offset as usize;
        // `.data.rel.ro` pointer holds `callee_fn` absolute vaddr (0x40_1010).
        let ptr_val = u64::from_le_bytes(patched[d_off..d_off + 8].try_into().unwrap());
        assert_eq!(ptr_val, 0x40_1010);

        let _ = fs::remove_dir_all(&dir);
    }

    fn find_elf64_shdr_offset(obj_bytes: &[u8], target_name: &str) -> usize {
        let e_shoff = read_le_u64(obj_bytes, 40).unwrap() as usize;
        let e_shentsize = read_le_u16(obj_bytes, 58).unwrap() as usize;
        let e_shnum = read_le_u16(obj_bytes, 60).unwrap() as usize;
        let e_shstrndx = read_le_u16(obj_bytes, 62).unwrap() as usize;
        let shstr_hdr = e_shoff + e_shstrndx * e_shentsize;
        let shstr_off = read_le_u64(obj_bytes, shstr_hdr + 24).unwrap() as usize;
        let shstr_sz = read_le_u64(obj_bytes, shstr_hdr + 32).unwrap() as usize;
        let shstr = &obj_bytes[shstr_off..shstr_off + shstr_sz];
        for i in 0..e_shnum {
            let hdr_off = e_shoff + i * e_shentsize;
            let sh_name = read_le_u32(obj_bytes, hdr_off).unwrap() as usize;
            if cstr_at(shstr, sh_name) == target_name {
                return hdr_off;
            }
        }
        panic!("section `{target_name}` not found in synthetic ELF64 object");
    }

    #[test]
    fn relocated_phdrs_page_align_wz_patch_and_honor_256b_rodata_alignment() {
        let dir = temp_dir("reloc-phdr-align256");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");
        let work = dir.join("app");
        let delta_o = dir.join("delta.o");

        // `pad_after_phdr: 0` forces PHDR relocation into the new RX `PT_LOAD`.
        let raw = build_synthetic_elf64(&SyntheticElfSpec {
            is_pie: true,
            pad_after_phdr: 0,
            text_bytes: &[0x90; 48],
            text_symbols: &[("target_fn", 0, 16), ("callee_fn", 16, 16)],
            dynamic_imports: &[],
            rodata_symbols: &[],
        });
        fs::write(&src, &raw).unwrap();
        assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());

        let prep_bytes = fs::read(&prep).unwrap();
        let prep_info = Elf64Info::parse(&prep_bytes, true).unwrap();
        assert_ne!(
            prep_info.e_phoff, 64,
            "expected PHDR table to relocate into new PT_LOAD"
        );
        let wz_patch_before = prep_info.wz_patch_section().unwrap();
        assert_eq!(wz_patch_before.sh_addr % ELF_PAGE_SIZE, 0);
        assert_eq!(wz_patch_before.sh_offset % ELF_PAGE_SIZE, 0);
        fs::copy(&prep, &work).unwrap();

        // Build a delta `.o` with a small `.rodata.small` (17B) followed by a 256-byte-aligned
        // `.rodata.aligned256` section, both referenced by `target_fn`.
        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let text_sec = obj.section_id(StandardSection::Text);
        let ro_small = obj.add_section(
            vec![],
            b".rodata.small".to_vec(),
            SectionKind::ReadOnlyData,
        );
        let ro_256 = obj.add_section(
            vec![],
            b".rodata.aligned256".to_vec(),
            SectionKind::ReadOnlyData,
        );

        let small_off = obj.append_section_data(ro_small, b"small-prefix-123\0", 16);
        let small_sym = obj.add_symbol(Symbol {
            name: b".Lsmall".to_vec(),
            value: small_off,
            size: 17,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(ro_small),
            flags: SymbolFlags::None,
        });

        let payload_256 = b"ALIGNED-256-DATA";
        let big_off = obj.append_section_data(ro_256, payload_256, 256);
        let big_sym = obj.add_symbol(Symbol {
            name: b".Laligned256".to_vec(),
            value: big_off,
            size: payload_256.len() as u64,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(ro_256),
            flags: SymbolFlags::None,
        });

        // `lea rsi, [rip + .Lsmall]; lea rax, [rip + .Laligned256]; ret` (15 bytes)
        let fn_code: [u8; 15] = [
            0x48, 0x8D, 0x35, 0, 0, 0, 0, // lea rsi, [rip + disp32]
            0x48, 0x8D, 0x05, 0, 0, 0, 0, // lea rax, [rip + disp32]
            0xC3, // ret
        ];
        let fn_off = obj.append_section_data(text_sec, &fn_code, 16);
        obj.add_symbol(Symbol {
            name: b"target_fn".to_vec(),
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
                symbol: small_sym,
                addend: -4,
                flags: RelocationFlags::Elf {
                    r_type: elf::R_X86_64_PC32,
                },
            },
        )
        .unwrap();
        obj.add_relocation(
            text_sec,
            WriteReloc {
                offset: fn_off + 10,
                symbol: big_sym,
                addend: -4,
                flags: RelocationFlags::Elf {
                    r_type: elf::R_X86_64_PC32,
                },
            },
        )
        .unwrap();
        fs::write(&delta_o, obj.write().unwrap()).unwrap();

        let out = patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["target_fn"]).unwrap();
        assert!(
            matches!(out, PatchOutcome::Patched(ref rep) if rep.functions_trampolined == 1),
            "{out:?}"
        );

        let patched = fs::read(&work).unwrap();
        let info = Elf64Info::parse(&patched, true).unwrap();
        let wz_patch = info.wz_patch_section().unwrap();
        assert_eq!(wz_patch.sh_addr % ELF_PAGE_SIZE, 0);

        // Follow entry trampoline at `.text+0` to placed `target_fn` inside `.wz.patch`.
        assert_eq!(patched[0x1000], 0xE9);
        let tramp_disp = i32::from_le_bytes(patched[0x1001..0x1005].try_into().unwrap());
        let fn_vaddr = (0x1000i64 + 5 + tramp_disp as i64) as u64;
        let fn_fileoff = wz_patch.sh_offset as usize + (fn_vaddr - wz_patch.sh_addr) as usize;
        let code = &patched[fn_fileoff..fn_fileoff + fn_code.len()];

        // Decode `lea rax, [rip + .Laligned256]` and verify exact 256-byte VA alignment + payload.
        let ro256_disp = i32::from_le_bytes(code[10..14].try_into().unwrap());
        let ro256_vaddr = ((fn_vaddr + 14) as i64 + ro256_disp as i64) as u64;
        assert_eq!(
            ro256_vaddr % 256,
            0,
            "256B-aligned delta .rodata landed at misaligned vaddr {ro256_vaddr:#x}"
        );
        let ro256_fileoff =
            wz_patch.sh_offset as usize + (ro256_vaddr - wz_patch.sh_addr) as usize;
        assert_eq!(
            &patched[ro256_fileoff..ro256_fileoff + payload_256.len()],
            payload_256
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_malformed_delta_object_with_non_power_of_two_sh_addralign_without_panicking() {
        let dir = temp_dir("bad-sh-addralign");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");
        let work = dir.join("app");
        let delta_o = dir.join("delta.o");

        let raw = build_synthetic_elf64(&SyntheticElfSpec {
            is_pie: true,
            pad_after_phdr: 0,
            text_bytes: &[0x90; 48],
            text_symbols: &[("target_fn", 0, 16), ("callee_fn", 16, 16)],
            dynamic_imports: &[],
            rodata_symbols: &[],
        });
        fs::write(&src, &raw).unwrap();
        assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());
        fs::copy(&prep, &work).unwrap();
        let orig = fs::read(&work).unwrap();

        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let text_sec = obj.section_id(StandardSection::Text);
        let ro_sec = obj.section_id(StandardSection::ReadOnlyData);
        let ro_off = obj.append_section_data(ro_sec, b"hello\0", 8);
        let ro_sym = obj.add_symbol(Symbol {
            name: b".Lmsg".to_vec(),
            value: ro_off,
            size: 6,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(ro_sec),
            flags: SymbolFlags::None,
        });
        let fn_code = [0x48, 0x8D, 0x05, 0, 0, 0, 0, 0xC3];
        let fn_off = obj.append_section_data(text_sec, &fn_code, 16);
        obj.add_symbol(Symbol {
            name: b"target_fn".to_vec(),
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
                symbol: ro_sym,
                addend: -4,
                flags: RelocationFlags::Elf {
                    r_type: elf::R_X86_64_PC32,
                },
            },
        )
        .unwrap();
        let valid_obj = obj.write().unwrap();

        for (sec_name, bad_align) in [(".rodata", 3u64), (".text", 3u64), (".text", 24u64)] {
            let mut bad_obj = valid_obj.clone();
            let sh_off = find_elf64_shdr_offset(&bad_obj, sec_name);
            write_le_u64(&mut bad_obj, sh_off + 48, bad_align);

            let parse_err = parse_delta_elf_object(&bad_obj)
                .err()
                .expect("malformed sh_addralign must fail cleanly");
            assert!(
                parse_err.contains("sh_addralign"),
                "unexpected error for {sec_name}={bad_align}: {parse_err}"
            );

            fs::write(&delta_o, &bad_obj).unwrap();
            let out =
                patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["target_fn"]).unwrap();
            assert!(
                matches!(out, PatchOutcome::Fallback(ref m) if m.contains("sh_addralign")),
                "expected clean fallback for {sec_name}={bad_align}, got {out:?}"
            );
            assert_eq!(fs::read(&work).unwrap(), orig);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_out_of_bounds_and_overflowing_data_reloc_offsets_without_panicking() {
        let dir = temp_dir("bad-reloc-off");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");
        let work = dir.join("app");
        let delta_o = dir.join("delta.o");

        let raw = build_synthetic_elf64(&SyntheticElfSpec {
            is_pie: false,
            pad_after_phdr: 256,
            text_bytes: &[0x90; 32],
            text_symbols: &[("target_fn", 0, 16), ("callee_fn", 16, 16)],
            dynamic_imports: &["puts"],
            rodata_symbols: &[],
        });
        fs::write(&src, &raw).unwrap();
        assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());
        fs::copy(&prep, &work).unwrap();
        let orig = fs::read(&work).unwrap();

        // 1. Direct unit checks against overflowing & out-of-bounds offsets in `apply_x86_64_elf_relocs`.
        let exe = Elf64Info::parse(&orig, true).unwrap();
        let empty_secs = FxHashMap::default();
        let empty_funcs = FxHashMap::default();
        let mut scratch = [0u8; 8];
        for (r_type, sym_name, bad_offset) in [
            (elf::R_X86_64_PC32, "callee_fn", usize::MAX - 1),
            (elf::R_X86_64_PC32, "callee_fn", 6),
            (elf::R_X86_64_GOTPCREL, "puts", usize::MAX),
            (elf::R_X86_64_GOTPCREL, "puts", 6),
            (elf::R_X86_64_64, "callee_fn", usize::MAX - 3),
            (elf::R_X86_64_64, "callee_fn", 4),
            (elf::R_X86_64_32, "callee_fn", usize::MAX - 2),
            (elf::R_X86_64_32S, "callee_fn", usize::MAX - 2),
        ] {
            let reloc = ElfObjReloc {
                offset: bad_offset,
                r_type,
                target: ElfObjRelocTarget::Symbol(sym_name.to_string()),
                addend: 0,
            };
            let err = apply_x86_64_elf_relocs(
                &mut scratch,
                0x40_5000,
                &[reloc],
                &exe,
                &empty_secs,
                &empty_funcs,
            )
            .expect_err("out-of-bounds / overflowing relocation must fail cleanly");
            assert!(
                err.contains("out of bounds"),
                "expected out-of-bounds error for r_type={r_type}, offset={bad_offset:#x}: {err}"
            );
        }

        // 2. End-to-end crafted `.o` with overflowing and out-of-bounds `.rela.data.rel.ro` offsets.
        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let text_sec = obj.section_id(StandardSection::Text);
        let relro_sec = obj.add_section(
            vec![],
            b".data.rel.ro".to_vec(),
            SectionKind::ReadOnlyDataWithRel,
        );
        let callee_sym = obj.add_symbol(Symbol {
            name: b"callee_fn".to_vec(),
            value: 0,
            size: 0,
            kind: SymbolKind::Text,
            scope: SymbolScope::Dynamic,
            weak: false,
            section: SymbolSection::Undefined,
            flags: SymbolFlags::None,
        });
        let vt_off = obj.append_section_data(relro_sec, &[0u8; 8], 8);
        let vt_sym = obj.add_symbol(Symbol {
            name: b".Lvtable".to_vec(),
            value: vt_off,
            size: 8,
            kind: SymbolKind::Data,
            scope: SymbolScope::Compilation,
            weak: false,
            section: SymbolSection::Section(relro_sec),
            flags: SymbolFlags::None,
        });
        obj.add_relocation(
            relro_sec,
            WriteReloc {
                offset: vt_off,
                symbol: callee_sym,
                addend: 0,
                flags: RelocationFlags::Elf {
                    r_type: elf::R_X86_64_64,
                },
            },
        )
        .unwrap();
        let fn_code = [0x48, 0x8D, 0x05, 0, 0, 0, 0, 0xC3];
        let fn_off = obj.append_section_data(text_sec, &fn_code, 16);
        obj.add_symbol(Symbol {
            name: b"target_fn".to_vec(),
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
                flags: RelocationFlags::Elf {
                    r_type: elf::R_X86_64_PC32,
                },
            },
        )
        .unwrap();
        let valid_obj = obj.write().unwrap();

        let rela_hdr = find_elf64_shdr_offset(&valid_obj, ".rela.data.rel.ro");
        let rela_fileoff = read_le_u64(&valid_obj, rela_hdr + 24).unwrap() as usize;

        for crafted_offset in [u64::MAX - 3, 4u64] {
            let mut bad_obj = valid_obj.clone();
            write_le_u64(&mut bad_obj, rela_fileoff, crafted_offset);
            fs::write(&delta_o, &bad_obj).unwrap();

            let out = patch_elf_x86_64(&work, &[delta_o.as_path()]).unwrap();
            assert!(
                matches!(out, PatchOutcome::Fallback(ref m) if m.contains("out of bounds")),
                "expected clean out-of-bounds fallback for r_offset={crafted_offset:#x}, got {out:?}"
            );
            assert_eq!(fs::read(&work).unwrap(), orig);
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn encodes_wide_mode_and_pie_indirect_rip_stubs_with_bounds_and_aslr_checks() {
        // Explicit wide mode forces 14B indirect absolute stub on ET_EXEC even when displacement fits i32.
        let from = 0x40_1000u64;
        let near_to = 0x40_5000u64;
        let near = encode_x86_64_trampoline_with_mode(from, near_to, 16, false, false).unwrap();
        assert_eq!(near.len(), 5);
        assert_eq!(near[0], 0xE9);

        let wide = encode_x86_64_trampoline_with_mode(from, near_to, 14, false, true).unwrap();
        assert_eq!(wide.len(), 14);
        assert_eq!(&wide[0..6], &[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
        assert_eq!(u64::from_le_bytes(wide[6..14].try_into().unwrap()), near_to);

        // Rejects forced wide mode on PIE (ASLR unsafe) and undersized <14B slots.
        assert!(encode_x86_64_trampoline_with_mode(from, near_to, 16, true, true).is_err());
        assert!(encode_x86_64_trampoline_with_mode(from, near_to, 13, false, true).is_err());

        // PIE-safe 6-byte indirect RIP-relative stub targeting a pointer slot in slack/GOT.
        let stub = encode_indirect_rip_stub(0x5000, 0x9000).unwrap();
        assert_eq!(&stub[0..2], &[0xFF, 0x25]);
        let disp = i32::from_le_bytes(stub[2..6].try_into().unwrap());
        assert_eq!((0x5000i64 + 6 + disp as i64) as u64, 0x9000);
        // Out-of-range >2 GiB slot fails closed.
        assert!(encode_indirect_rip_stub(0x5000, 0x1_0000_5000).is_err());

        // End-to-end wide-mode patch on ET_EXEC writes 14B stub at `.text` entry.
        let dir = temp_dir("wide-mode");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");
        let work = dir.join("app");
        let delta_o = dir.join("delta.o");

        let raw = build_synthetic_elf64(&SyntheticElfSpec {
            is_pie: false,
            pad_after_phdr: 256,
            text_bytes: &[0x90; 48],
            text_symbols: &[("wide_fn", 0, 16), ("tail_fn", 16, 16)],
            dynamic_imports: &[],
            rodata_symbols: &[],
        });
        fs::write(&src, &raw).unwrap();
        assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());
        fs::copy(&prep, &work).unwrap();

        let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let text_sec = obj.section_id(StandardSection::Text);
        let fn_code = [0xB8, 77, 0, 0, 0, 0xC3];
        let fn_off = obj.append_section_data(text_sec, &fn_code, 16);
        obj.add_symbol(Symbol {
            name: b"wide_fn".to_vec(),
            value: fn_off,
            size: fn_code.len() as u64,
            kind: SymbolKind::Text,
            scope: SymbolScope::Linkage,
            weak: false,
            section: SymbolSection::Section(text_sec),
            flags: SymbolFlags::None,
        });
        fs::write(&delta_o, obj.write().unwrap()).unwrap();

        let out = patch_elf_x86_64_with_options(
            &work,
            &[delta_o.as_path()],
            &["wide_fn"],
            ElfPatchOptions { wide_mode: true },
        )
        .unwrap();
        assert!(matches!(out, PatchOutcome::Patched(ref r) if r.functions_trampolined == 1));
        let patched = fs::read(&work).unwrap();
        let info = Elf64Info::parse(&patched, true).unwrap();
        let wz_patch = info.wz_patch_section().unwrap();
        assert_eq!(&patched[0x1000..0x1006], &[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00]);
        let dst = u64::from_le_bytes(patched[0x1006..0x100E].try_into().unwrap());
        assert_eq!(dst, wz_patch.sh_addr);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn relocates_elf64_eh_frame_fde_pc_begin_for_nonleaf_patched_function() {
        use crate::eh_frame::{
            DW_EH_PE_PCREL, DW_EH_PE_SDATA4, build_minimal_eh_frame_cie_fde,
            decode_fde_pc_begin_vaddr,
        };

        for (tag, use_section_reloc) in [("sym-reloc", false), ("text-sec-reloc", true)] {
            let dir = temp_dir(&format!("eh-frame-{tag}"));
            let src = dir.join("app.prev");
            let prep = dir.join("app.prev.prepared");
            let work = dir.join("app");
            let delta_o = dir.join("delta.o");

            let raw = build_synthetic_elf64(&SyntheticElfSpec {
                is_pie: true,
                pad_after_phdr: 0,
                text_bytes: &[0x90; 48],
                text_symbols: &[("nonleaf_fn", 0, 16), ("callee_fn", 16, 16)],
                dynamic_imports: &[],
                rodata_symbols: &[],
            });
            fs::write(&src, &raw).unwrap();
            assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());
            fs::copy(&prep, &work).unwrap();

            // Non-leaf function (20 bytes > 16B slot so it is placed into `.wz.patch`):
            // `push rbp; mov rbp, rsp; sub rsp, 16; call callee_fn; add rsp, 16; pop rbp; ret`
            let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
            let text_sec = obj.section_id(StandardSection::Text);
            let eh_sec = obj.add_section(vec![], b".eh_frame".to_vec(), SectionKind::ReadOnlyData);
            let callee_sym = obj.add_symbol(Symbol {
                name: b"callee_fn".to_vec(),
                value: 0,
                size: 0,
                kind: SymbolKind::Text,
                scope: SymbolScope::Dynamic,
                weak: false,
                section: SymbolSection::Undefined,
                flags: SymbolFlags::None,
            });
            // Put a 16-byte dummy prefix function first when testing `.text` section+addend relocation.
            if use_section_reloc {
                let dummy_off = obj.append_section_data(text_sec, &[0x90; 16], 16);
                obj.add_symbol(Symbol {
                    name: b"helper_prefix".to_vec(),
                    value: dummy_off,
                    size: 16,
                    kind: SymbolKind::Text,
                    scope: SymbolScope::Compilation,
                    weak: false,
                    section: SymbolSection::Section(text_sec),
                    flags: SymbolFlags::None,
                });
            }
            let fn_code: [u8; 18] = [
                0x55, // push rbp
                0x48, 0x89, 0xE5, // mov rbp, rsp
                0x48, 0x83, 0xEC, 0x10, // sub rsp, 16
                0xE8, 0, 0, 0, 0, // call callee_fn
                0x48, 0x83, 0xC4, 0x10, // add rsp, 16
                0xC3, // ret (simplified epilogue)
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
            obj.add_relocation(
                text_sec,
                WriteReloc {
                    offset: fn_off + 9,
                    symbol: callee_sym,
                    addend: -4,
                    flags: RelocationFlags::Elf {
                        r_type: elf::R_X86_64_PLT32,
                    },
                },
            )
            .unwrap();

            let (eh_bytes, pc_begin_off) =
                build_minimal_eh_frame_cie_fde(DW_EH_PE_PCREL | DW_EH_PE_SDATA4, 0, fn_code.len() as u64);
            let eh_off = obj.append_section_data(eh_sec, &eh_bytes, 8);
            let (rel_sym, rel_addend) = if use_section_reloc {
                (obj.section_symbol(text_sec), fn_off as i64)
            } else {
                (fn_sym, 0)
            };
            obj.add_relocation(
                eh_sec,
                WriteReloc {
                    offset: eh_off + pc_begin_off as u64,
                    symbol: rel_sym,
                    addend: rel_addend,
                    flags: RelocationFlags::Elf {
                        r_type: elf::R_X86_64_PC32,
                    },
                },
            )
            .unwrap();
            fs::write(&delta_o, obj.write().unwrap()).unwrap();

            let out =
                patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["nonleaf_fn"]).unwrap();
            match out {
                PatchOutcome::Patched(rep) => {
                    assert_eq!(rep.functions_trampolined, 1);
                    assert!(rep.patch_segment_bytes >= fn_code.len() as u64 + eh_bytes.len() as u64);
                }
                PatchOutcome::Fallback(why) => panic!("tag={tag} unexpected fallback: {why}"),
            }

            let patched = fs::read(&work).unwrap();
            // Follow entry trampoline at `.text+0` to get exact placed slack vaddr.
            assert_eq!(patched[0x1000], 0xE9);
            let disp = i32::from_le_bytes(patched[0x1001..0x1005].try_into().unwrap());
            let placed_fn_vaddr = (0x1000i64 + 5 + disp as i64) as u64;

            // Read back relocated `.eh_frame` delta metadata & verify FDE pc_begin == placed_fn_vaddr!
            let eh_info = read_elf_eh_frame_delta(&patched)
                .unwrap()
                .expect("expected relocated .eh_frame delta");
            assert_eq!(eh_info.cie_count, 1);
            assert_eq!(eh_info.fde_count, 1);
            assert_eq!(eh_info.byte_len as usize, eh_bytes.len());

            let foff = eh_info.fileoff as usize;
            let relocated_slice = &patched[foff..foff + eh_info.byte_len as usize];
            let reparsed = parse_eh_frame(relocated_slice).unwrap();
            assert_eq!(reparsed.cies.len(), 1);
            assert_eq!(reparsed.fdes.len(), 1);
            let decoded_pc = decode_fde_pc_begin_vaddr(&reparsed.fdes[0], eh_info.vaddr).unwrap();
            assert_eq!(
                decoded_pc, placed_fn_vaddr,
                "tag={tag}: relocated FDE pc_begin must point to placed slack function vaddr"
            );

            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn rejects_malformed_and_truncated_elf64_eh_frame_cleanly_without_panicking() {
        let dir = temp_dir("eh-frame-bad");
        let src = dir.join("app.prev");
        let prep = dir.join("app.prev.prepared");
        let work = dir.join("app");
        let delta_o = dir.join("delta.o");

        let raw = build_synthetic_elf64(&SyntheticElfSpec {
            is_pie: true,
            pad_after_phdr: 0,
            text_bytes: &[0x90; 32],
            text_symbols: &[("target_fn", 0, 16), ("tail_fn", 16, 16)],
            dynamic_imports: &[],
            rodata_symbols: &[],
        });
        fs::write(&src, &raw).unwrap();
        assert!(prepare_patchable_elf_base_with_sizes(&src, &prep, 0x4000, 0x2000).unwrap());
        fs::copy(&prep, &work).unwrap();
        let orig = fs::read(&work).unwrap();

        let bad_cases: [(&str, Vec<u8>); 4] = [
            ("truncated-len", vec![0x10, 0x00]),
            ("record-past-eof", vec![0x40, 0x00, 0x00, 0x00, 0, 0, 0, 0]),
            (
                "invalid-cie-backptr",
                vec![
                    0x10, 0x00, 0x00, 0x00, // length = 16
                    0x7F, 0x00, 0x00, 0x00, // bogus backward CIE ptr > offset
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                ],
            ),
            (
                "unterminated-cie-aug",
                vec![
                    0x08, 0x00, 0x00, 0x00, // length = 8
                    0x00, 0x00, 0x00, 0x00, // CIE ID = 0
                    0x01, b'z', b'R', b'x', // no NUL terminator
                ],
            ),
        ];

        for (label, bad_eh) in bad_cases {
            let mut obj = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
            let text_sec = obj.section_id(StandardSection::Text);
            let eh_sec = obj.add_section(vec![], b".eh_frame".to_vec(), SectionKind::ReadOnlyData);
            let fn_off = obj.append_section_data(text_sec, &[0x90; 20], 16);
            obj.add_symbol(Symbol {
                name: b"target_fn".to_vec(),
                value: fn_off,
                size: 20,
                kind: SymbolKind::Text,
                scope: SymbolScope::Linkage,
                weak: false,
                section: SymbolSection::Section(text_sec),
                flags: SymbolFlags::None,
            });
            obj.append_section_data(eh_sec, &bad_eh, 8);
            fs::write(&delta_o, obj.write().unwrap()).unwrap();

            let out =
                patch_elf_x86_64_with_roots(&work, &[delta_o.as_path()], &["target_fn"]).unwrap();
            assert!(
                matches!(out, PatchOutcome::Fallback(ref m) if m.contains(".eh_frame")),
                "case `{label}` must fail closed cleanly, got {out:?}"
            );
            assert_eq!(fs::read(&work).unwrap(), orig);
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
