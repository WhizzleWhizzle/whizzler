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
use object::read::elf::{ElfFile64, SectionHeader as _};
use object::{
    Architecture, Endianness, Object as _, ObjectKind, ObjectSection as _, ObjectSymbol as _,
    RelocationFlags, RelocationTarget, SectionIndex, SectionKind, SymbolKind,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::PatchError;
use crate::arm64_macho::{PatchOutcome, PatchReport, file_source_stamp};
pub use crate::eh_frame::EhFrameDeltaInfo;
use crate::eh_frame::{EH_FRAME_TRAILER_LEN, ParsedEhFrame, verify_elf_require_unwind};
use crate::elf_demand::{BaseElfSymbols, DemandObject, ElfDemandFilter, compute_elf_demand_filter};
use crate::x86_64_elf_eh::{
    build_per_obj_func_maps, build_per_obj_new_func_names, build_relocated_elf_eh_frame,
    check_delta_func_uniqueness, commit_pt_gnu_eh_frame_phdr, encode_eh_frame_hdr,
    fde_unwind_matches_base, merge_eh_frame_hdr_entries, parse_base_eh_frame_hdr,
    parse_delta_elf_eh_frame,
};
use crate::x86_64_elf_ext::{
    ElfDedupPlan, ElfTlsInfo, PieRelaPatchPlan, append_elf_slack_segments, apply_elf_tls_reloc,
    apply_gotpcrelx_relaxation, build_elf_symbol_index, build_pie_rela_patch,
    commit_pie_rela_dynamic_entries, dt_rela_lives_in_wz_data, encode_elf_trampoline_for_patch,
    find_symtab_shndx_table, is_elf_tls_reloc, parse_elf_got_and_plt, parse_elf_tls_info,
    parse_elf64_shdrs_and_shstrndx, parse_elf64_with_symidx, plan_elf_comdat_and_weak_dedup,
    resolve_sym_shndx,
};

pub(crate) const ELF_PAGE_SIZE: u64 = 0x1000;
pub(crate) const ELF64_EHDR_SIZE: usize = 64;
pub(crate) const ELF64_PHDR_SIZE: usize = 56;
pub(crate) const ELF64_SHDR_SIZE: usize = 64;
pub(crate) const ELF64_SYM_SIZE: usize = 24;
pub(crate) const ELF64_RELA_SIZE: usize = 24;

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
pub(crate) const ELF_SYM_FLAG_AMBIGUOUS: u16 = 1 << 2;

// ---------------------------------------------------------------------------
// Little-endian binary helpers
// ---------------------------------------------------------------------------

#[inline]
pub(crate) fn read_le_u16(buf: &[u8], off: usize) -> Result<u16, String> {
    let b: [u8; 2] = buf
        .get(off..off + 2)
        .ok_or_else(|| format!("ELF64 out-of-bounds u16 read at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u16::from_le_bytes(b))
}

#[inline]
pub(crate) fn read_le_u32(buf: &[u8], off: usize) -> Result<u32, String> {
    let b: [u8; 4] = buf
        .get(off..off + 4)
        .ok_or_else(|| format!("ELF64 out-of-bounds u32 read at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u32::from_le_bytes(b))
}

#[inline]
pub(crate) fn read_le_u64(buf: &[u8], off: usize) -> Result<u64, String> {
    let b: [u8; 8] = buf
        .get(off..off + 8)
        .ok_or_else(|| format!("ELF64 out-of-bounds u64 read at {off:#x}"))?
        .try_into()
        .unwrap();
    Ok(u64::from_le_bytes(b))
}

#[inline]
pub(crate) fn write_le_u16(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

#[inline]
fn write_le_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

#[inline]
pub(crate) fn write_le_u64(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

#[inline]
pub(crate) fn align_up_u64(v: u64, align: u64) -> u64 {
    if align <= 1 {
        return v;
    }
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    (v + mask) & !mask
}

#[inline]
pub(crate) fn align_up_usize(v: usize, align: usize) -> usize {
    if align <= 1 {
        return v;
    }
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    (v + mask) & !mask
}

pub(crate) fn cstr_at(buf: &[u8], off: usize) -> &str {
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
    pub(crate) fn parse(buf: &[u8], off: usize) -> Result<Self, String> {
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

    pub(crate) fn encode(&self) -> [u8; ELF64_PHDR_SIZE] {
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
    pub(crate) fn parse(buf: &[u8], off: usize) -> Result<Self, String> {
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

    pub(crate) fn encode(&self) -> [u8; ELF64_SHDR_SIZE] {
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
    pub(crate) shstrndx: usize,
    pub(crate) phdrs: Vec<ElfPhdr>,
    pub(crate) shdrs: Vec<ElfShdr>,
    pub(crate) text_shndx: usize,
    pub(crate) wz_patch_shndx: Option<usize>,
    pub(crate) wz_data_shndx: Option<usize>,
    /// Defined non-file/non-section symbols -> (vaddr, st_size).
    pub(crate) sym_addrs: FxHashMap<String, (u64, u64)>,
    /// Symbol names appearing at multiple distinct addresses in `.symtab`/`.dynsym`.
    pub(crate) ambiguous_syms: FxHashSet<String>,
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
        Self::parse_inner(buf, require_x86_64, true)
    }

    pub(crate) fn parse_headers_and_plt_got(
        buf: &[u8],
        require_x86_64: bool,
    ) -> Result<Self, String> {
        Self::parse_inner(buf, require_x86_64, false)
    }

    fn parse_inner(buf: &[u8], require_x86_64: bool, scan_symtab: bool) -> Result<Self, String> {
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
        let e_phentsize = read_le_u16(buf, 54)? as usize;
        let e_phnum = read_le_u16(buf, 56)?;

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

        let (shdrs, shstrndx) = parse_elf64_shdrs_and_shstrndx(buf)?;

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

        // Parse `.symtab` (primary) and defined symbols in `.dynsym` (fallback / dynamic defs),
        // unless skipped in favor of an O(K log N) `WZELFSY1` sidecar / `.wz.symidx` lookup.
        let mut sym_addrs: FxHashMap<String, (u64, u64)> = FxHashMap::default();
        let mut ambiguous_syms: FxHashSet<String> = FxHashSet::default();
        let mut text_defs: Vec<(String, u64, u64)> = Vec::new();
        let mut seen_text_pairs: FxHashSet<(String, u64)> = FxHashSet::default();

        if scan_symtab {
            for sym_sh_type in [elf::SHT_SYMTAB, elf::SHT_DYNSYM] {
                for (sh_idx, sh) in shdrs.iter().enumerate() {
                    if sh.sh_type != sym_sh_type {
                        continue;
                    }
                    let str_idx = sh.sh_link as usize;
                    if str_idx >= shdrs.len() {
                        continue;
                    }
                    let shndx_table = find_symtab_shndx_table(buf, &shdrs, sh_idx)?;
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
                        let raw_shndx = read_le_u16(buf, o + 6)?;
                        let st_value = read_le_u64(buf, o + 8)?;
                        let st_size = read_le_u64(buf, o + 16)?;
                        let st_type = st_info & 0x0F;
                        if st_type == elf::STT_FILE || st_type == elf::STT_SECTION {
                            continue;
                        }
                        let st_shndx = resolve_sym_shndx(raw_shndx, i, shndx_table)?;
                        if st_shndx == elf::SHN_UNDEF as u32 || st_name >= str_slice.len() {
                            continue;
                        }
                        let name = cstr_at(str_slice, st_name);
                        if name.is_empty() {
                            continue;
                        }
                        if let Some(&(prev_val, prev_sz)) = sym_addrs.get(name) {
                            if prev_val != st_value {
                                ambiguous_syms.insert(name.to_string());
                            } else if st_size > prev_sz {
                                sym_addrs.insert(name.to_string(), (st_value, st_size));
                            }
                        } else if !ambiguous_syms.contains(name) {
                            sym_addrs.insert(name.to_string(), (st_value, st_size));
                        }
                        let in_text = (st_shndx as usize == text_shndx)
                            && st_value >= text_vaddr
                            && st_value < text_end;
                        if in_text && seen_text_pairs.insert((name.to_string(), st_value)) {
                            text_defs.push((name.to_string(), st_value, st_size));
                        }
                    }
                }
            }
            for ambig in &ambiguous_syms {
                sym_addrs.remove(ambig);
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
            if ambiguous_syms.contains(&name) {
                continue;
            }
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

        let (got_addrs, plt_addrs) = parse_elf_got_and_plt(buf, e_machine, &shdrs)?;

        Ok(Self {
            e_type,
            e_machine,
            e_phoff,
            e_phnum,
            shstrndx,
            phdrs,
            shdrs,
            text_shndx,
            wz_patch_shndx,
            wz_data_shndx,
            sym_addrs,
            ambiguous_syms,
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

    let symidx_bytes = build_elf_symbol_index(&info).map_err(PatchError::format)?;
    if append_elf_slack_segments(
        &mut buf,
        &info,
        patch_text_size,
        patch_data_size,
        Some(&symidx_bytes),
        false,
    )
    .is_err()
    {
        return Ok(false);
    }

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
    LocalText { func_name: String, func_offset: usize },
}

#[derive(Debug, Clone)]
struct ElfObjReloc {
    offset: usize,
    r_type: u32,
    target: ElfObjRelocTarget,
    addend: i64,
}

#[derive(Debug, Clone)]
struct ElfObjFunc { name: String, is_external: bool, code: Vec<u8>, align: usize, relocs: Vec<ElfObjReloc>, uses_local_data: bool }

#[derive(Debug, Clone)]
struct ElfObjDataSect {
    sec_idx: SectionIndex,
    align: usize,
    bytes: Vec<u8>,
    relocs: Vec<ElfObjReloc>,
    defined_syms: Vec<(String, usize)>,
}

#[derive(Debug, Clone)]
pub(crate) enum ElfEhRelocTarget {
    FuncName(String),
    Symbol(String),
    LocalSection { sec_idx: SectionIndex, offset: usize },
    SkippedComdat,
}

#[derive(Debug, Clone)]
pub(crate) struct ElfEhReloc {
    pub(crate) offset: usize,
    pub(crate) r_type: u32,
    pub(crate) target: ElfEhRelocTarget,
    pub(crate) addend: i64,
}

pub(crate) struct ElfObjEhFrame {
    pub(crate) parsed: ParsedEhFrame,
    pub(crate) relocs: Vec<ElfEhReloc>,
}

pub(crate) struct ParsedElfObject {
    funcs: Vec<ElfObjFunc>,
    rodata_sects: Vec<ElfObjDataSect>,
    relro_sects: Vec<ElfObjDataSect>,
    pub(crate) eh_frame: Option<ElfObjEhFrame>,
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
        || name.starts_with(".data.rel.ro.") || name.starts_with(".data.DW.ref.")
        || name == ".gcc_except_table"
        || name.starts_with(".gcc_except_table.")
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

#[cfg(test)]
fn parse_delta_elf_object(buf: &[u8]) -> Result<ParsedElfObject, String> {
    let obj = ElfFile64::<Endianness>::parse(buf).map_err(|e| format!("invalid ELF64 .o: {e}"))?;
    parse_delta_elf_object_with_dedup(0, &obj, &ElfDedupPlan::default(), None)
}

fn parse_delta_elf_object_with_dedup(
    obj_idx: usize,
    obj: &ElfFile64<'_, Endianness>,
    dedup: &ElfDedupPlan,
    demand_filter: Option<&ElfDemandFilter>,
) -> Result<ParsedElfObject, String> {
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
        if dedup.skipped_sections.contains(&(obj_idx, sec.index()))
            || demand_filter.is_some_and(|df| !df.keeps_section(sec.index()))
        {
            continue;
        }
        if sec.elf_section_header().sh_type(Endianness::Little) == elf::SHT_GROUP {
            continue;
        }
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

    // Collect function boundary ranges across all non-skipped `.text*` sections BEFORE
    // resolving relocations so jump tables and local `.text` labels resolve via `LocalText`.
    let mut text_func_ranges: FxHashMap<SectionIndex, Vec<(usize, usize, String)>> =
        FxHashMap::default();
    let mut text_func_names: FxHashSet<String> = FxHashSet::default();
    let mut text_func_external: FxHashMap<String, bool> = FxHashMap::default();
    let mut text_sec_aligns: FxHashMap<SectionIndex, usize> = FxHashMap::default();
    for &text_idx in &text_sections {
        let sec = obj
            .section_by_index(text_idx)
            .map_err(|e| format!("read text section: {e}"))?;
        let text_bytes = sec
            .data()
            .map_err(|e| format!("read text bytes: {e}"))?;
        let sec_name = sec.name().unwrap_or(".text");
        text_sec_aligns.insert(text_idx, parse_section_align(sec.align(), 16, sec_name)?);

        let mut defs: Vec<(usize, usize, String, bool)> = Vec::new();
        for sym in obj.symbols() {
            if sym.section_index() != Some(text_idx)
                || !sym.is_definition()
                || dedup.skipped_symbols.contains(&(obj_idx, sym.index()))
                || sym.kind() == SymbolKind::Section
                || sym.kind() == SymbolKind::File
                || sym.kind() == SymbolKind::Label
            {
                continue;
            }
            let Ok(name) = sym.name() else { continue };
            if name.is_empty() || name.starts_with(".L") {
                continue;
            }
            let start = sym.address() as usize;
            if start > text_bytes.len() {
                return Err(format!("function `{name}` offset exceeds text section"));
            }
            defs.push((start, sym.size() as usize, name.to_string(), sym.is_global() || sym.is_weak()));
        }
        defs.sort_by_key(|(off, _, _, _)| *off);

        let mut ranges_for_sec = Vec::with_capacity(defs.len());
        for i in 0..defs.len() {
            let (start, sym_size, ref name, is_ext) = defs[i];
            let next_start = defs[i + 1..]
                .iter()
                .find(|(o, _, _, _)| *o > start)
                .map_or(text_bytes.len(), |(o, _, _, _)| *o);
            let end = if sym_size > 0 {
                start.saturating_add(sym_size).min(next_start)
            } else {
                next_start
            };
            if end <= start || end > text_bytes.len() {
                return Err(format!("invalid code range for `{name}`"));
            }
            if demand_filter.is_some_and(|df| !df.keeps_func(name)) {
                continue;
            }
            text_func_names.insert(name.clone());
            text_func_external.insert(name.clone(), is_ext);
            ranges_for_sec.push((start, end, name.clone()));
        }
        text_func_ranges.insert(text_idx, ranges_for_sec);
    }

    let resolve_local_text = |sec_idx: SectionIndex,
                              sym_off: Option<usize>,
                              addend: i64,
                              r_type: u32,
                              in_text_code: bool|
     -> Result<(ElfObjRelocTarget, i64), String> {
        let ranges = text_func_ranges.get(&sec_idx).ok_or_else(|| {
            format!("missing .text function ranges for section {:?}", sec_idx)
        })?;
        if ranges.is_empty() {
            return Err(format!(
                "section-relative .text relocation into section {:?} with no defined functions",
                sec_idx
            ));
        }
        if let Some(off) = sym_off {
            let found = ranges
                .iter()
                .find(|&&(s, e, _)| off >= s && off < e)
                .or_else(|| ranges.iter().find(|&&(s, e, _)| off >= s && off <= e));
            if let Some((f_start, _, f_name)) = found {
                return Ok((
                    ElfObjRelocTarget::LocalText {
                        func_name: f_name.clone(),
                        func_offset: off - *f_start,
                    },
                    addend,
                ));
            }
            return Err(format!(
                "local .text label offset {off:#x} falls outside any defined function"
            ));
        }
        // Section-symbol relocation: single-function sections resolve directly even for large
        // jump-table / PC-relative addends; multi-function sections probe the target offset.
        if ranges.len() == 1 {
            let (f_start, _, ref f_name) = ranges[0];
            return Ok((
                ElfObjRelocTarget::LocalText {
                    func_name: f_name.clone(),
                    func_offset: 0,
                },
                addend - (f_start as i64),
            ));
        }
        let primary_probe =
            if in_text_code && matches!(r_type, elf::R_X86_64_PC32 | elf::R_X86_64_PLT32) {
                addend.saturating_add(4)
            } else {
                addend
            };
        for probe in [primary_probe, addend] {
            if let Ok(off) = usize::try_from(probe)
                && let Some((f_start, _, f_name)) = ranges
                    .iter()
                    .find(|&&(s, e, _)| off >= s && off < e)
                    .or_else(|| ranges.iter().find(|&&(s, e, _)| off >= s && off <= e))
            {
                return Ok((
                    ElfObjRelocTarget::LocalText {
                        func_name: f_name.clone(),
                        func_offset: off - *f_start,
                    },
                    addend - probe,
                ));
            }
        }
        Err(format!(
            "section-relative .text relocation addend {addend} outside any defined function"
        ))
    };

    let resolve_reloc_target = |target: RelocationTarget,
                                r_type: u32,
                                addend: i64,
                                in_text_code: bool|
     -> Result<(ElfObjRelocTarget, i64, bool), String> {
        match target {
            RelocationTarget::Symbol(sym_idx) => {
                let sym = obj
                    .symbol_by_index(sym_idx)
                    .map_err(|e| format!("invalid relocation symbol index: {e}"))?;
                if let Some(sec_idx) = sym.section_index() {
                    if dedup.skipped_sections.contains(&(obj_idx, sec_idx)) {
                        let name = if sym.kind() != SymbolKind::Section {
                            sym.name().unwrap_or("").to_string()
                        } else {
                            String::new()
                        };
                        let resolved = if !name.is_empty() {
                            name
                        } else {
                            dedup
                                .skipped_sec_leaders
                                .get(&(obj_idx, sec_idx))
                                .cloned()
                                .ok_or_else(|| {
                                    format!(
                                        "relocation references skipped COMDAT section {:?} without leader symbol",
                                        sec_idx
                                    )
                                })?
                        };
                        return Ok((ElfObjRelocTarget::Symbol(resolved), addend, false));
                    }
                    if rodata_indices.contains(&sec_idx) || relro_indices.contains(&sec_idx) {
                        return Ok((
                            ElfObjRelocTarget::LocalSection {
                                sec_idx,
                                offset: sym.address() as usize,
                            },
                            addend,
                            true,
                        ));
                    }
                    if text_func_ranges.contains_key(&sec_idx) {
                        let sym_name = sym.name().unwrap_or("");
                        if sym.kind() == SymbolKind::Section {
                            let (t, a) =
                                resolve_local_text(sec_idx, None, addend, r_type, in_text_code)?;
                            return Ok((t, a, false));
                        }
                        if sym_name.is_empty()
                            || sym_name.starts_with(".L")
                            || !text_func_names.contains(sym_name)
                        {
                            let (t, a) = resolve_local_text(
                                sec_idx,
                                Some(sym.address() as usize),
                                addend,
                                r_type,
                                in_text_code,
                            )?;
                            return Ok((t, a, false));
                        }
                    } else if sym.kind() == SymbolKind::Section {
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
                Ok((ElfObjRelocTarget::Symbol(name.to_string()), addend, false))
            }
            RelocationTarget::Section(sec_idx) => {
                if dedup.skipped_sections.contains(&(obj_idx, sec_idx)) {
                    let leader = dedup
                        .skipped_sec_leaders
                        .get(&(obj_idx, sec_idx))
                        .cloned()
                        .ok_or_else(|| {
                            format!(
                                "relocation targets skipped COMDAT section {:?} without leader symbol",
                                sec_idx
                            )
                        })?;
                    return Ok((ElfObjRelocTarget::Symbol(leader), addend, false));
                }
                if rodata_indices.contains(&sec_idx) || relro_indices.contains(&sec_idx) {
                    Ok((
                        ElfObjRelocTarget::LocalSection { sec_idx, offset: 0 },
                        addend,
                        true,
                    ))
                } else if text_func_ranges.contains_key(&sec_idx) {
                    let (t, a) = resolve_local_text(sec_idx, None, addend, r_type, in_text_code)?;
                    Ok((t, a, false))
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

    // Index global/weak symbols defined in non-skipped rodata/relro sections (for COMDAT cross-object refs).
    let mut data_sec_syms: FxHashMap<SectionIndex, Vec<(String, usize)>> = FxHashMap::default();
    for sym in obj.symbols() {
        let Some(sec_idx) = sym.section_index() else {
            continue;
        };
        if !(rodata_indices.contains(&sec_idx) || relro_indices.contains(&sec_idx))
            || !sym.is_definition()
            || dedup.skipped_symbols.contains(&(obj_idx, sym.index()))
            || sym.kind() == SymbolKind::Section
            || sym.kind() == SymbolKind::File
            || (!sym.is_global() && !sym.is_weak())
        {
            continue;
        }
        if let Ok(name) = sym.name()
            && !name.is_empty()
            && !name.starts_with(".L")
        {
            data_sec_syms
                .entry(sec_idx)
                .or_default()
                .push((name.to_string(), sym.address() as usize));
        }
    }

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
            let (target, eff_addend, _) =
                resolve_reloc_target(rel.target(), r_type, rel.addend(), false)?;
            relocs.push(ElfObjReloc {
                offset,
                r_type,
                target,
                addend: eff_addend,
            });
        }
        let defined_syms = data_sec_syms.remove(&sec.index()).unwrap_or_default();
        if is_ro && relocs.is_empty() {
            rodata_sects.push(ElfObjDataSect {
                sec_idx: sec.index(),
                align,
                bytes,
                relocs,
                defined_syms,
            });
        } else {
            relro_sects.push(ElfObjDataSect {
                sec_idx: sec.index(),
                align,
                bytes,
                relocs,
                defined_syms,
            });
        }
    }

    let mut funcs = Vec::new();
    for &text_idx in &text_sections {
        let sec = obj
            .section_by_index(text_idx)
            .map_err(|e| format!("read text section: {e}"))?;
        let text_bytes = sec
            .data()
            .map_err(|e| format!("read text bytes: {e}"))?;
        let sec_align = text_sec_aligns[&text_idx];

        let sec_ranges = &text_func_ranges[&text_idx];
        let mut sec_relocs: Vec<(usize, u32, ElfObjRelocTarget, i64, bool)> = Vec::new();
        for (off, rel) in sec.relocations() {
            let offset = usize::try_from(off)
                .map_err(|_| "relocation offset overflows usize".to_string())?;
            if demand_filter.is_some()
                && !sec_ranges.iter().any(|&(s, e, _)| offset >= s && offset < e)
            {
                continue;
            }
            let r_type = match rel.flags() {
                RelocationFlags::Elf { r_type } => r_type,
                other => return Err(format!("unexpected non-ELF relocation {other:?}")),
            };
            let (target, eff_addend, is_local_data) =
                resolve_reloc_target(rel.target(), r_type, rel.addend(), true)?;
            sec_relocs.push((offset, r_type, target, eff_addend, is_local_data));
        }

        for &(start, end, ref name) in &text_func_ranges[&text_idx] {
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
            funcs.push(ElfObjFunc { name: name.clone(), is_external: text_func_external.get(name).copied().unwrap_or(true), code, align: sec_align, relocs, uses_local_data });
        }
    }

    let eh_frame = if let Some(eh_idx) = eh_frame_idx {
        Some(parse_delta_elf_eh_frame(
            obj_idx, obj, eh_idx, dedup, &text_func_ranges, &rodata_indices, &relro_indices, demand_filter,
        )?)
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
    all_patched_func_vaddrs: &FxHashMap<String, u64>,
    placed_data_addrs: &FxHashMap<String, u64>,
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
        ElfObjRelocTarget::LocalText {
            func_name,
            func_offset,
        } => {
            let base = all_patched_func_vaddrs
                .get(func_name)
                .copied()
                .or_else(|| placed_func_addrs.get(func_name).copied())
                .or_else(|| {
                    if exe.ambiguous_syms.contains(func_name) {
                        None
                    } else {
                        exe.sym_addrs.get(func_name).map(|&(a, _)| a)
                    }
                })
                .ok_or_else(|| format!("unresolved local .text function `{func_name}`"))?;
            let addr = base
                .checked_add(*func_offset as u64)
                .ok_or_else(|| "local .text relocation address overflow".to_string())?;
            Ok((addr, false))
        }
        ElfObjRelocTarget::Symbol(name) => {
            if !placed_func_addrs.contains_key(name)
                && !placed_data_addrs.contains_key(name)
                && exe.ambiguous_syms.contains(name)
            {
                return Err(format!(
                    "ambiguous duplicate base symbol `{name}` (multiple distinct addresses)"
                ));
            }
            match r_type {
                elf::R_X86_64_GOTPCREL | elf::R_X86_64_GOTPCRELX | elf::R_X86_64_REX_GOTPCRELX => {
                    if let Some(&got_addr) = exe.got_addrs.get(name) {
                        Ok((got_addr, false))
                    } else if r_type != elf::R_X86_64_GOTPCREL {
                        let direct = placed_func_addrs
                            .get(name)
                            .copied()
                            .or_else(|| placed_data_addrs.get(name).copied())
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
                        .or_else(|| placed_data_addrs.get(name).copied())
                        .or_else(|| exe.sym_addrs.get(name).map(|&(a, _)| a))
                        .or_else(|| exe.plt_addrs.get(name).copied())
                        .ok_or_else(|| format!("unresolved symbol `{name}`"))?;
                    Ok((addr, false))
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_x86_64_elf_relocs(
    bytes: &mut [u8],
    base_vaddr: u64,
    relocs: &[ElfObjReloc],
    exe: &Elf64Info,
    local_sec_addrs: &FxHashMap<SectionIndex, u64>,
    placed_func_addrs: &FxHashMap<String, u64>,
    all_patched_func_vaddrs: &FxHashMap<String, u64>,
    placed_data_addrs: &FxHashMap<String, u64>,
    tls: Option<&ElfTlsInfo>,
    mut pie_relatives: Option<&mut Vec<(u64, u64)>>,
) -> Result<(), String> {
    let is_pie = exe.e_type == elf::ET_DYN;
    let has_tls = relocs.iter().any(|r| is_elf_tls_reloc(r.r_type));
    let mut order: Vec<usize> = (0..relocs.len()).collect();
    if has_tls {
        order.sort_by_key(|&i| relocs[i].offset);
    }
    let mut skip_offsets: FxHashSet<usize> = FxHashSet::default();

    for idx in order {
        let r = &relocs[idx];
        if r.r_type == elf::R_X86_64_NONE || skip_offsets.contains(&r.offset) {
            continue;
        }
        if is_elf_tls_reloc(r.r_type) {
            let sym_name = match &r.target {
                ElfObjRelocTarget::Symbol(name) => name.as_str(),
                ElfObjRelocTarget::LocalSection { .. } | ElfObjRelocTarget::LocalText { .. } => {
                    return Err("TLS relocation targeting local section is unsupported".into());
                }
            };
            let tls_info = tls.ok_or_else(|| "base ELF TLS metadata unavailable".to_string())?;
            if let Some(skip_off) = apply_elf_tls_reloc(
                bytes,
                base_vaddr,
                r.offset,
                r.r_type,
                sym_name,
                r.addend,
                tls_info,
            )? {
                skip_offsets.insert(skip_off);
            }
            continue;
        }
        let (target_addr, relax_got) = resolve_elf_symbol(
            &r.target,
            r.r_type,
            exe,
            local_sec_addrs,
            placed_func_addrs,
            all_patched_func_vaddrs,
            placed_data_addrs,
        )?;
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
                if relax_got {
                    apply_gotpcrelx_relaxation(
                        bytes,
                        r.offset,
                        p,
                        target_addr,
                        r.addend,
                        r.r_type,
                        is_pie,
                    )?;
                } else {
                    let val = (target_addr as i128) + (r.addend as i128) - (p as i128);
                    let Ok(disp32) = i32::try_from(val) else {
                        return Err(format!("GOTPCREL displacement overflow: {val}"));
                    };
                    bytes[r.offset..r.offset + 4].copy_from_slice(&disp32.to_le_bytes());
                }
            }
            elf::R_X86_64_64 => {
                if r.offset.checked_add(8).is_none_or(|end| end > bytes.len()) {
                    return Err("R_X86_64_64 relocation out of bounds".into());
                }
                let val = (target_addr as i128) + (r.addend as i128);
                let Ok(val64) = u64::try_from(val) else {
                    return Err(format!("R_X86_64_64 address overflow: {val}"));
                };
                if is_pie {
                    let Some(rel_out) = pie_relatives.as_deref_mut() else {
                        return Err(
                            "R_X86_64_64 absolute relocation unsupported in PIE without dynamic reloc update"
                                .into(),
                        );
                    };
                    let p = base_vaddr.checked_add(r.offset as u64).ok_or_else(|| {
                        "R_X86_64_64 relocation virtual address overflow".to_string()
                    })?;
                    rel_out.push((p, val64));
                }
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

/// Options controlling ELF64 trampoline patching.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ElfPatchOptions {
    /// Emit 14-byte indirect trampolines on `ET_EXEC` (or PIE `.wz.data` slots).
    pub wide_mode: bool,
    /// Fail closed unless delta objects/functions carry `.eh_frame` (and base `PT_GNU_EH_FRAME` when placed).
    pub require_unwind: bool,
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

fn elf_func_refs_new_func(func: &ElfObjFunc, new_func_names: &FxHashSet<&str>) -> bool {
    !new_func_names.is_empty()
        && func.relocs.iter().any(|r| match &r.target {
            ElfObjRelocTarget::Symbol(name) => new_func_names.contains(name.as_str()),
            ElfObjRelocTarget::LocalText { func_name, .. } => {
                new_func_names.contains(func_name.as_str())
            }
            ElfObjRelocTarget::LocalSection { .. } => false,
        })
}

/// Patch an ELF64 x86-64 executable or PIE binary with delta `.o` objects.
pub fn patch_elf_x86_64(binary_path: &Path, changed_objects: &[&Path]) -> Result<PatchOutcome, PatchError> {
    patch_elf_x86_64_with_roots(binary_path, changed_objects, &[])
}

/// Patch with explicit `required_roots` verification (fails closed if any root is missing).
pub fn patch_elf_x86_64_with_roots(
    binary_path: &Path,
    changed_objects: &[&Path],
    required_roots: &[&str],
) -> Result<PatchOutcome, PatchError> {
    patch_elf_x86_64_with_options(binary_path, changed_objects, required_roots, ElfPatchOptions::default())
}

/// Variant of [`patch_elf_x86_64_with_roots`] with explicit [`ElfPatchOptions`]
/// (e.g., forced wide trampolines on `ET_EXEC` or PIE).
pub fn patch_elf_x86_64_with_options(
    binary_path: &Path,
    changed_objects: &[&Path],
    required_roots: &[&str],
    options: ElfPatchOptions,
) -> Result<PatchOutcome, PatchError> {
    patch_elf_x86_64_with_demand(binary_path, changed_objects, &[], required_roots, options)
}

pub fn patch_elf_x86_64_with_demand(
    binary_path: &Path,
    changed_objects: &[&Path],
    demand_objects: &[DemandObject<'_>],
    required_roots: &[&str],
    options: ElfPatchOptions,
) -> Result<PatchOutcome, PatchError> {
    if changed_objects.is_empty() {
        return Ok(PatchOutcome::Fallback("no changed object files".into()));
    }
    let primary_obj_count = changed_objects.len();
    let mut obj_buffers: Vec<Vec<u8>> = Vec::with_capacity(primary_obj_count);
    for obj_path in changed_objects {
        match fs::read(obj_path) {
            Ok(b) => obj_buffers.push(b),
            Err(e) => return Ok(PatchOutcome::Fallback(format!("read {}: {e}", obj_path.display()))),
        }
    }
    let mut elf_files: Vec<ElfFile64<'_, Endianness>> = Vec::with_capacity(primary_obj_count + demand_objects.len());
    for (idx, buf) in obj_buffers.iter().enumerate() {
        match ElfFile64::<Endianness>::parse(buf.as_slice()) {
            Ok(ef) => elf_files.push(ef),
            Err(e) => return Ok(PatchOutcome::Fallback(format!("{}: invalid ELF64 .o: {e}", changed_objects[idx].display()))),
        }
    }
    let mut binary = fs::read(binary_path)
        .map_err(|e| PatchError::io(format!("read {}", binary_path.display()), e))?;
    let mut demand_filters: Vec<Option<ElfDemandFilter>> = vec![None; primary_obj_count];
    let base_syms = if demand_objects.is_empty() {
        BaseElfSymbols::Empty
    } else {
        BaseElfSymbols::load(Some(binary_path), &binary, None, true)
    };
    for dobj in demand_objects {
        let ef = match ElfFile64::<Endianness>::parse(dobj.bytes) {
            Ok(ef) => ef,
            Err(e) => return Ok(PatchOutcome::Fallback(format!("{}: invalid ELF64 .o: {e}", dobj.label))),
        };
        let filter = match compute_elf_demand_filter(&ef, dobj.requested_syms, &base_syms) {
            Ok(f) => f,
            Err(reason) => return Ok(PatchOutcome::Fallback(format!("{}: {reason}", dobj.label))),
        };
        elf_files.push(ef);
        demand_filters.push(Some(filter));
    }
    let dedup = plan_elf_comdat_and_weak_dedup(&elf_files);
    let mut parsed_objs = Vec::with_capacity(elf_files.len());
    for (idx, ef) in elf_files.iter().enumerate() {
        let label = if idx < primary_obj_count {
            changed_objects[idx].display().to_string()
        } else {
            demand_objects[idx - primary_obj_count].label.to_string()
        };
        match parse_delta_elf_object_with_dedup(idx, ef, &dedup, demand_filters[idx].as_ref()) {
            Ok(p) => parsed_objs.push(p),
            Err(reason) => return Ok(PatchOutcome::Fallback(format!("{label}: {reason}"))),
        }
    }

    // Collect every symbol name needed by delta objects & roots so `WZELFSY1` sidecar /
    // `.wz.symidx` lookup resolves them in O(K log N) without scanning `.symtab`.
    let mut needed_names: FxHashSet<String> = FxHashSet::default();
    let mut has_any_tls_reloc = false;
    let mut cross_obj_data_refs: FxHashSet<String> = FxHashSet::default();
    for &root in required_roots {
        if !root.is_empty() {
            needed_names.insert(root.to_string());
        }
    }
    for obj in &parsed_objs {
        for f in &obj.funcs {
            needed_names.insert(f.name.clone());
            for r in &f.relocs {
                if is_elf_tls_reloc(r.r_type) {
                    has_any_tls_reloc = true;
                }
                match &r.target {
                    ElfObjRelocTarget::Symbol(name) => {
                        needed_names.insert(name.clone());
                        cross_obj_data_refs.insert(name.clone());
                    }
                    ElfObjRelocTarget::LocalText { func_name, .. } => {
                        needed_names.insert(func_name.clone());
                    }
                    ElfObjRelocTarget::LocalSection { .. } => {}
                }
            }
        }
        for s in obj.rodata_sects.iter().chain(obj.relro_sects.iter()) {
            for r in &s.relocs {
                if is_elf_tls_reloc(r.r_type) {
                    has_any_tls_reloc = true;
                }
                match &r.target {
                    ElfObjRelocTarget::Symbol(name) => {
                        needed_names.insert(name.clone());
                        cross_obj_data_refs.insert(name.clone());
                    }
                    ElfObjRelocTarget::LocalText { func_name, .. } => {
                        needed_names.insert(func_name.clone());
                    }
                    ElfObjRelocTarget::LocalSection { .. } => {}
                }
            }
        }
        if let Some(ref eh) = obj.eh_frame {
            for r in &eh.relocs {
                match &r.target {
                    ElfEhRelocTarget::FuncName(n) => { needed_names.insert(n.clone()); }
                    ElfEhRelocTarget::Symbol(n) => { needed_names.insert(n.clone()); cross_obj_data_refs.insert(n.clone()); }
                    ElfEhRelocTarget::LocalSection { .. } | ElfEhRelocTarget::SkippedComdat => {}
                }
            }
        }
    }
    let (mut exe, _symidx) =
        match parse_elf64_with_symidx(&binary, true, Some(binary_path), None, Some(&needed_names)) {
            Ok(parsed) => parsed,
            Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
        };
    let tls_info: Option<ElfTlsInfo> = if has_any_tls_reloc {
        match parse_elf_tls_info(&binary, &exe) {
            Ok(t) => Some(t),
            Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
        }
    } else {
        None
    };
    let mut base_eh_hdr = match parse_base_eh_frame_hdr(&binary, &exe) {
        Ok(h) => h,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };

    // Index functions & cross-object data symbols; scope driver `STB_LOCAL` private helpers per object.
    let driver_delta = required_roots.iter().any(|r| !r.is_empty());
    let is_private_helper = |f: &ElfObjFunc| {
        driver_delta && !f.is_external && !required_roots.contains(&f.name.as_str())
    };
    let (delta_defined_names, skipped_demand) = match check_delta_func_uniqueness(
        &parsed_objs, primary_obj_count, |o| o.funcs.as_slice(), |f| f.name.as_str(), is_private_helper,
    ) {
        Ok(res) => res,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };
    let delta_data_sym_names: FxHashSet<&str> = parsed_objs.iter()
        .flat_map(|o| o.rodata_sects.iter().chain(o.relro_sects.iter()))
        .flat_map(|s| s.defined_syms.iter().map(|(d, _)| d.as_str())).collect();

    for &root in required_roots {
        if root.is_empty() { continue; }
        if exe.ambiguous_syms.contains(root) {
            return Ok(PatchOutcome::Fallback(format!(
                "required delta root `{root}` is ambiguous across multiple distinct base ELF addresses"
            )));
        }
        let Some(slot) = exe.text_slots.get(root) else {
            return Ok(PatchOutcome::Fallback(format!("required delta root `{root}` not found in ELF64 .text")));
        };
        if slot.aliased {
            return Ok(PatchOutcome::Fallback(format!("required delta root `{root}` shares .text address with another symbol")));
        }
        if !delta_defined_names.contains(root) {
            return Ok(PatchOutcome::Fallback(format!("required delta root `{root}` not defined in delta object")));
        }
    }

    let obj_new_func_names = build_per_obj_new_func_names(
        &parsed_objs, |o| o.funcs.as_slice(), |f| f.name.as_str(), is_private_helper, |n| exe.text_slots.contains_key(n),
    );

    struct PendingInPlace {
        obj_idx: usize,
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
    let empty_data = FxHashMap::default();

    for (obj_idx, pobj) in parsed_objs.iter().enumerate() {
        let is_demand = obj_idx >= primary_obj_count;
        for (func_idx, func) in pobj.funcs.iter().enumerate() {
            if is_demand && skipped_demand.contains(&(obj_idx, func_idx)) { continue; }
            if is_private_helper(func) {
                placed.push(PendingPlaced { obj_idx, func_idx, trampoline_from: None });
                continue;
            }
            if is_demand {
                if !exe.text_slots.contains_key(&func.name) && !exe.ambiguous_syms.contains(&func.name) {
                    placed.push(PendingPlaced { obj_idx, func_idx, trampoline_from: None });
                }
                continue;
            }
            if exe.ambiguous_syms.contains(&func.name) {
                return Ok(PatchOutcome::Fallback(format!(
                    "function `{}` is ambiguous across multiple distinct base ELF addresses",
                    func.name
                )));
            }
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

            let is_pie = exe.e_type == elf::ET_DYN;
            let has_pie_abs64 =
                is_pie && func.relocs.iter().any(|r| r.r_type == elf::R_X86_64_64);
            let refs_delta_data = func.relocs.iter().any(|r| {
                matches!(&r.target, ElfObjRelocTarget::Symbol(n) if delta_data_sym_names.contains(n.as_str()))
            });
            if !options.wide_mode
                && !has_pie_abs64
                && !func.uses_local_data
                && !refs_delta_data
                && !elf_func_refs_new_func(func, &obj_new_func_names[obj_idx])
                && func.code.len() <= slot.slot_size
            {
                let mut relocated = func.code.clone();
                let mut self_vaddr = FxHashMap::default();
                self_vaddr.insert(func.name.clone(), slot.vaddr);
                match apply_x86_64_elf_relocs(
                    &mut relocated,
                    slot.vaddr,
                    &func.relocs,
                    &exe,
                    &empty_secs,
                    &empty_funcs,
                    &self_vaddr,
                    &empty_data,
                    tls_info.as_ref(),
                    None,
                ) {
                    Ok(()) => {
                        let unwind_ok = fde_unwind_matches_base(
                            &binary,
                            &exe,
                            base_eh_hdr.as_ref(),
                            pobj,
                            &func.name,
                            slot.vaddr,
                        );
                        let existing = &binary[slot.fileoff..slot.fileoff + relocated.len()];
                        if existing == relocated.as_slice() && unwind_ok {
                            unchanged += 1;
                            continue;
                        }
                        if unwind_ok {
                            in_place_patches.push(PendingInPlace {
                                obj_idx,
                                name: func.name.clone(),
                                vaddr: slot.vaddr,
                                fileoff: slot.fileoff,
                                slot_size: slot.slot_size,
                                bytes: relocated,
                            });
                            continue;
                        }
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
        return Ok(PatchOutcome::Fallback("no matching ELF64 functions to patch".into()));
    }
    if options.require_unwind {
        let patched: Vec<(usize, &str)> = in_place_patches.iter().map(|p| (p.obj_idx, p.name.as_str()))
            .chain(placed.iter().map(|p| (p.obj_idx, parsed_objs[p.obj_idx].funcs[p.func_idx].name.as_str())))
            .collect();
        if let Err(why) = verify_elf_require_unwind(
            parsed_objs.iter().map(|o| (!o.funcs.is_empty(), o.eh_frame.as_ref())),
            &patched, !placed.is_empty(), base_eh_hdr.is_some(),
        ) {
            return Ok(PatchOutcome::Fallback(why));
        }
    }
    // Prepare `.wz.patch` + `.wz.data` + `.eh_frame` / `PT_GNU_EH_FRAME` + trampolines in memory.
    let has_any_eh_frame = parsed_objs.iter().any(|o| o.eh_frame.is_some());
    let needs_eh_hdr_reset = base_eh_hdr.as_ref().is_some_and(|h| h.had_prior_delta);
    let mut patch_seg_write: Option<(usize, Vec<u8>)> = None;
    let mut data_seg_write: Option<(usize, Vec<u8>)> = None;
    let mut eh_trailer_write: Option<(usize, [u8; EH_FRAME_TRAILER_LEN])> = None;
    let mut eh_hdr_phdr_update: Option<(usize, u64, u64, u64)> = None;
    let mut pie_rela_commit: Option<(PieRelaPatchPlan, u64)> = None;
    let mut trampolines: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut patch_segment_bytes = 0u64;

    if !placed.is_empty() || needs_eh_hdr_reset {
        // Support on-demand `.wz.patch`/`.wz.data` `PT_LOAD` insertion on unprepared ELF binaries.
        if exe.wz_patch_section().is_none() {
            let est_code: usize = parsed_objs
                .iter()
                .map(|o| {
                    o.funcs.iter().map(|f| f.code.len() + 64).sum::<usize>()
                        + o.rodata_sects
                            .iter()
                            .map(|s| s.bytes.len() + s.align.max(16))
                            .sum::<usize>()
                })
                .sum();
            let est_eh: usize = base_eh_hdr
                .as_ref()
                .map_or(0, |h| h.base_entries.len() * 8 + 64)
                + parsed_objs.iter().map(|o| o.funcs.len() * 64).sum::<usize>()
                + 0x4000;
            let est_data: usize = parsed_objs
                .iter()
                .flat_map(|o| o.relro_sects.iter())
                .map(|s| s.bytes.len() + s.align.max(16))
                .sum::<usize>()
                + placed.len() * 16
                + 0x4000;
            if let Err(reason) = append_elf_slack_segments(
                &mut binary,
                &exe,
                est_code.saturating_add(est_eh).max(ELF_PAGE_SIZE as usize),
                est_data.max(ELF_PAGE_SIZE as usize),
                None,
                true,
            ) {
                return Ok(PatchOutcome::Fallback(reason));
            }
            let refreshed = match Elf64Info::parse_headers_and_plt_got(&binary, true) {
                Ok(r) => r,
                Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
            };
            exe.e_phoff = refreshed.e_phoff;
            exe.e_phnum = refreshed.e_phnum;
            exe.shstrndx = refreshed.shstrndx;
            exe.phdrs = refreshed.phdrs;
            exe.shdrs = refreshed.shdrs;
            exe.wz_patch_shndx = refreshed.wz_patch_shndx;
            exe.wz_data_shndx = refreshed.wz_data_shndx;
            base_eh_hdr = match parse_base_eh_frame_hdr(&binary, &exe) {
                Ok(h) => h,
                Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
            };
        }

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
        for (obj_idx, pobj) in parsed_objs.iter().enumerate() {
            if pobj.eh_frame.as_ref().is_some_and(|eh| {
                eh.relocs
                    .iter()
                    .any(|r| matches!(r.target, ElfEhRelocTarget::LocalSection { .. }))
            }) || pobj
                .rodata_sects
                .iter()
                .chain(pobj.relro_sects.iter())
                .any(|s| s.defined_syms.iter().any(|(n, _)| cross_obj_data_refs.contains(n)))
            {
                needed_objs[obj_idx] = true;
            }
        }

        let mut patch_buf: Vec<u8> = Vec::new();
        let mut data_buf: Vec<u8> = Vec::new();
        let mut local_sec_addrs: Vec<FxHashMap<SectionIndex, u64>> =
            vec![FxHashMap::default(); parsed_objs.len()];
        let mut placed_data_addrs: FxHashMap<String, u64> = FxHashMap::default();
        let mut placed_relro: Vec<(usize, usize, usize, u64)> = Vec::new();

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
                let vaddr = patch_vaddr + off as u64;
                local_sec_addrs[obj_idx].insert(rsect.sec_idx, vaddr);
                for (sname, soff) in &rsect.defined_syms {
                    placed_data_addrs.insert(sname.clone(), vaddr + *soff as u64);
                }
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
                    for (sname, soff) in &dsect.defined_syms {
                        placed_data_addrs.insert(sname.clone(), vaddr + *soff as u64);
                    }
                    placed_relro.push((obj_idx, r_idx, off, vaddr));
                }
            }
        }

        // Lay out all placed functions in `.wz.patch` aligned to 16 bytes.
        let mut func_offsets: Vec<usize> = Vec::with_capacity(placed.len());
        let mut shared_placed_func_addrs: FxHashMap<String, u64> = FxHashMap::default();
        let mut shared_all_patched_vaddrs: FxHashMap<String, u64> = FxHashMap::default();
        let mut private_func_vaddrs: Vec<FxHashMap<String, u64>> = vec![FxHashMap::default(); parsed_objs.len()];
        let mut replaced_in_place_vaddrs: FxHashSet<u64> = FxHashSet::default();
        for p in &in_place_patches {
            shared_all_patched_vaddrs.insert(p.name.clone(), p.vaddr);
            replaced_in_place_vaddrs.insert(p.vaddr);
        }
        for p in &placed {
            let func = &parsed_objs[p.obj_idx].funcs[p.func_idx];
            let off = align_up_usize(patch_buf.len(), func.align.max(16));
            if off.checked_add(func.code.len()).is_none_or(|end| end > patch_cap) {
                return Ok(PatchOutcome::Fallback("delta code exceeds .wz.patch slack capacity".into()));
            }
            patch_buf.resize(off, 0xCC);
            patch_buf.extend_from_slice(&func.code);
            func_offsets.push(off);
            let vaddr = patch_vaddr + off as u64;
            if is_private_helper(func) {
                private_func_vaddrs[p.obj_idx].insert(func.name.clone(), vaddr);
            } else {
                shared_all_patched_vaddrs.insert(func.name.clone(), vaddr);
                if p.trampoline_from.is_none() { shared_placed_func_addrs.insert(func.name.clone(), vaddr); }
            }
        }
        let (per_obj_placed_func_addrs, per_obj_all_patched_vaddrs) = build_per_obj_func_maps(
            &shared_placed_func_addrs, &shared_all_patched_vaddrs, &private_func_vaddrs,
        );

        // Resolve relocations inside `.wz.data` sections (including `.gcc_except_table` & jump tables).
        let is_pie = exe.e_type == elf::ET_DYN;
        let mut pie_relatives: Vec<(u64, u64)> = Vec::new();
        for &(obj_idx, r_idx, off, vaddr) in &placed_relro {
            let dsect = &parsed_objs[obj_idx].relro_sects[r_idx];
            let slice = &mut data_buf[off..off + dsect.bytes.len()];
            if let Err(reason) = apply_x86_64_elf_relocs(
                slice, vaddr, &dsect.relocs, &exe, &local_sec_addrs[obj_idx],
                &per_obj_all_patched_vaddrs[obj_idx], &per_obj_all_patched_vaddrs[obj_idx],
                &placed_data_addrs, tls_info.as_ref(), is_pie.then_some(&mut pie_relatives),
            ) {
                return Ok(PatchOutcome::Fallback(format!("relocatable data section: {reason}")));
            }
        }

        // Resolve relocations for every placed function and compute entry trampolines.
        let wz_data_bounds = exe.wz_data_section().map(|s| (s.sh_addr, s.sh_size as usize));
        for (idx, p) in placed.iter().enumerate() {
            let func = &parsed_objs[p.obj_idx].funcs[p.func_idx];
            let off = func_offsets[idx];
            let new_vaddr = patch_vaddr + off as u64;
            let slice = &mut patch_buf[off..off + func.code.len()];
            if let Err(reason) = apply_x86_64_elf_relocs(
                slice, new_vaddr, &func.relocs, &exe, &local_sec_addrs[p.obj_idx],
                &per_obj_placed_func_addrs[p.obj_idx], &per_obj_all_patched_vaddrs[p.obj_idx],
                &placed_data_addrs, tls_info.as_ref(), is_pie.then_some(&mut pie_relatives),
            ) {
                return Ok(PatchOutcome::Fallback(format!("{}: {reason}", func.name)));
            }
            if let Some((old_vaddr, old_fileoff, old_slot_size)) = p.trampoline_from {
                let tramp = match encode_elf_trampoline_for_patch(
                    old_vaddr, new_vaddr, old_slot_size, is_pie, options.wide_mode,
                    wz_data_bounds, &mut data_buf, &mut pie_relatives,
                ) {
                    Ok(t) => t,
                    Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
                };
                trampolines.push((old_fileoff, tramp));
            }
        }

        // Relocate delta `.eh_frame` CIE/FDE records (if present) and rebuild live `.eh_frame_hdr`.
        let mut emitted_eh_vaddr: Option<u64> = None;
        let mut new_fde_entries: Vec<(u64, u64)> = Vec::new();
        if has_any_eh_frame {
            let eh_start_off = align_up_usize(patch_buf.len(), 8);
            let eh_base_vaddr = patch_vaddr + eh_start_off as u64;
            match build_relocated_elf_eh_frame(
                &parsed_objs, eh_base_vaddr, &exe, &local_sec_addrs,
                &per_obj_all_patched_vaddrs, &placed_data_addrs, is_pie, is_pie.then_some(&mut pie_relatives),
            ) {
                Ok(Some(rel_eh)) => {
                    let needed_end = eh_start_off
                        .checked_add(rel_eh.bytes.len())
                        .and_then(|v| v.checked_add(EH_FRAME_TRAILER_LEN));
                    if needed_end.is_none_or(|end| end > patch_cap) {
                        return Ok(PatchOutcome::Fallback(
                            "delta .eh_frame exceeds .wz.patch slack capacity".into(),
                        ));
                    }
                    patch_buf.resize(eh_start_off, 0xCC);
                    patch_buf.extend_from_slice(&rel_eh.bytes);
                    let info = EhFrameDeltaInfo {
                        vaddr: eh_base_vaddr,
                        fileoff: (patch_fileoff + eh_start_off) as u64,
                        byte_len: rel_eh.bytes.len() as u64,
                        cie_count: rel_eh.cie_count,
                        fde_count: rel_eh.fde_count,
                    };
                    eh_trailer_write = Some((
                        patch_fileoff + patch_cap - EH_FRAME_TRAILER_LEN,
                        info.encode_trailer(),
                    ));
                    emitted_eh_vaddr = Some(eh_base_vaddr);
                    new_fde_entries = rel_eh.fde_entries;
                }
                Ok(None) => {}
                Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
            }
        }

        if let Some(ref base_hdr) = base_eh_hdr
            && (!new_fde_entries.is_empty() || base_hdr.had_prior_delta)
        {
            let merged = merge_eh_frame_hdr_entries(
                &base_hdr.base_entries,
                &new_fde_entries,
                &replaced_in_place_vaddrs,
            );
            let hdr_off = align_up_usize(patch_buf.len(), 4);
            let hdr_vaddr = patch_vaddr + hdr_off as u64;
            let eh_ptr_target = emitted_eh_vaddr.unwrap_or(base_hdr.base_eh_frame_vaddr);
            let hdr_bytes = match encode_eh_frame_hdr(hdr_vaddr, eh_ptr_target, &merged) {
                Ok(b) => b,
                Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
            };
            let needed_end = hdr_off
                .checked_add(hdr_bytes.len())
                .and_then(|v| v.checked_add(EH_FRAME_TRAILER_LEN));
            if needed_end.is_none_or(|end| end > patch_cap) {
                return Ok(PatchOutcome::Fallback(
                    "rebuilt .eh_frame_hdr exceeds .wz.patch slack capacity".into(),
                ));
            }
            patch_buf.resize(hdr_off, 0xCC);
            patch_buf.extend_from_slice(&hdr_bytes);
            eh_hdr_phdr_update = Some((
                base_hdr.phdr_idx,
                (patch_fileoff + hdr_off) as u64,
                hdr_vaddr,
                hdr_bytes.len() as u64,
            ));
        }

        // Update PIE (`ET_DYN`) `DT_RELA` / `DT_RELASZ` / `DT_RELACOUNT` in `.wz.data`
        // whenever `R_X86_64_64` or PIE wide trampolines emitted `R_X86_64_RELATIVE` entries.
        if is_pie && (!pie_relatives.is_empty() || dt_rela_lives_in_wz_data(&binary, &exe)) {
            let Some(wz_data) = exe.wz_data_section() else {
                return Ok(PatchOutcome::Fallback(
                    "PIE binary is not prepared with .wz.data for DT_RELA update".into(),
                ));
            };
            let plan = match build_pie_rela_patch(&binary, &exe, &pie_relatives) {
                Ok(p) => p,
                Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
            };
            let rela_off = align_up_usize(data_buf.len(), 8);
            if rela_off
                .checked_add(plan.rela_bytes.len())
                .is_none_or(|end| end > wz_data.sh_size as usize)
            {
                return Ok(PatchOutcome::Fallback(
                    "PIE .rela.dyn update exceeds .wz.data slack capacity".into(),
                ));
            }
            data_buf.resize(rela_off, 0);
            data_buf.extend_from_slice(&plan.rela_bytes);
            pie_rela_commit = Some((plan, wz_data.sh_addr + rela_off as u64));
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
    if let Some((plan, new_rela_vaddr)) = pie_rela_commit {
        commit_pie_rela_dynamic_entries(&mut binary, &plan, new_rela_vaddr);
    }
    if let Some((phdr_idx, foff, vaddr, sz)) = eh_hdr_phdr_update {
        commit_pt_gnu_eh_frame_phdr(&mut binary, exe.e_phoff, phdr_idx, foff, vaddr, sz);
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

        // 7. Growing function against UNPREPARED ELF with no safe PHDR slot must fail closed.
        let unprep = dir.join("unprepared");
        let mut unprep_raw = raw.clone();
        write_le_u32(&mut unprep_raw, 64, 3); // Replace PT_PHDR with PT_INTERP (no PHDR slack & no PT_PHDR)
        fs::write(&unprep, &unprep_raw).unwrap();
        write_fn_obj("normal_fn", &[0x90; 32], None, None, false);
        let out = patch_elf_x86_64_with_roots(&unprep, &[delta_o.as_path()], &["normal_fn"]).unwrap();
        assert!(matches!(out, PatchOutcome::Fallback(ref m) if m.contains(".wz.patch")), "{out:?}");
        assert_eq!(fs::read(&unprep).unwrap(), unprep_raw);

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
                &empty_funcs,
                &empty_funcs,
                None,
                None,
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
            ElfPatchOptions { wide_mode: true, ..Default::default() },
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
            let reparsed = crate::eh_frame::parse_eh_frame(relocated_slice).unwrap();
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
