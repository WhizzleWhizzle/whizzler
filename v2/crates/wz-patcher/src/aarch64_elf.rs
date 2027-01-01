//! Clean-room Linux ELF64 AArch64 (`EM_AARCH64`) slack-segment and trampoline
//! binary patcher.
//!
//! Mirror of [`crate::x86_64_elf`] for `aarch64-unknown-linux-{gnu,musl}`:
//! - Multi-page-size support (**4 KiB, 16 KiB, and 64 KiB**): derives the
//!   segment alignment `page_size` from the base binary's `PT_LOAD` program
//!   headers and preserves `p_offset % page_size == p_vaddr % page_size` for
//!   every appended `.wz.patch` (`PF_R | PF_X`) and `.wz.data` (`PF_R | PF_W`)
//!   `PT_LOAD` segment.
//! - Base preparation ([`prepare_patchable_elf_aarch64_base`]) appends
//!   page-aligned `.wz.patch`, `.wz.data`, and `.wz.symidx` (`WZELFSY1`)
//!   without shifting any existing `PT_LOAD` segment, relocating the program
//!   header table into `.wz.patch` when in-place PHDR slack is unavailable,
//!   and writing `.prepared.symidx` + `.prepared.src`.
//! - Delta patching ([`patch_elf_aarch64`] / [`patch_elf_aarch64_with_options`]):
//!   - Direct in-place overwrite when a 4-byte-aligned function fits in its
//!     base `.text` slot with matching `.eh_frame` unwind metadata (padding
//!     trailing bytes with `NOP = 0xD503_201F`).
//!   - 4-byte near `B imm26` trampolines (`|delta| < 128 MiB`) and 12-byte
//!     pure-`.text` `ADRP X16, slot; LDR X16, [X16, #:lo12:slot]; BR X16` wide
//!     trampolines via `.wz.data` pointer slots (emitting `R_AARCH64_RELATIVE`
//!     in `PT_DYNAMIC` `DT_RELA` on PIE binaries) or 16-byte non-PIE literal
//!     pool stubs (`LDR X16, #8; BR X16; .quad`).
//!   - Full AArch64 ELF64 relocations (`CALL26`, `JUMP26`, `ADR_PREL_PG_HI21`,
//!     `ADR_PREL_LO21`, `ADD_ABS_LO12_NC`, `LDST{8,16,32,64,128}_ABS_LO12_NC`,
//!     `ADR_GOT_PAGE`/`LD64_GOT_LO12_NC` with base GOT lookup, `ADRP+ADD`
//!     relaxation, or `.wz.data` GOT slot allocation, `ABS64`/`ABS32`/
//!     `PREL32`/`PREL64`, and Variant I TLS `TLSLE`/`TLSIE`/`TLSDESC` GD->LE).
//!   - Multi-object `SHT_GROUP` (`GRP_COMDAT`) & `STB_WEAK` deduplication and
//!     live `PT_GNU_EH_FRAME` / `.eh_frame_hdr` v1 + `.gcc_except_table`
//!     unwinding parity.

use std::fs;
use std::path::Path;

use object::elf;
use object::read::elf::{ElfFile64, SectionHeader as _};
use object::{
    Architecture, Endianness, Object as _, ObjectKind, ObjectSection as _, ObjectSymbol as _,
    RelocationFlags, RelocationTarget, SectionIndex, SectionKind, SymbolKind,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::PatchError;
pub use crate::aarch64_elf_reloc::{
    encode_aarch64_indirect_slot_trampoline, encode_aarch64_near_trampoline,
    encode_aarch64_wide_literal_trampoline,
};
#[cfg(unix)]
use crate::aarch64_elf_reloc::commit_aarch64_elf_pwrite;
use crate::aarch64_elf_reloc::{
    AArch64ElfTlsInfo, AArch64GotPool, AArch64ObjReloc, AArch64RelocTarget, AArch64VeneerPool,
    ARM64_BRK0, ARM64_NOP, ElfBinarySource, apply_aarch64_elf_relocs, elf_segment_page_size,
    encode_aarch64_elf_trampoline_for_patch, fill_arm64_word, is_aarch64_elf_tls_reloc,
    is_aarch64_mapping_symbol, is_ignorable_elf_section, is_relro_elf_section,
    is_rodata_elf_section, parse_aarch64_elf_info, parse_aarch64_elf_tls_info, parse_section_align,
    resize_with_arm64_word, write_atomic_exec,
};
use crate::arm64_macho::{PatchOutcome, PatchReport, file_source_stamp};
pub use crate::eh_frame::EhFrameDeltaInfo;
use crate::eh_frame::{EH_FRAME_TRAILER_LEN, verify_elf_require_unwind};
use crate::elf_demand::{BaseElfSymbols, DemandObject, ElfDemandFilter, compute_elf_demand_filter};
pub use crate::x86_64_elf::{ELF_PATCH_DATA_SIZE, ELF_PATCH_TEXT_SIZE, ElfPatchOptions};
use crate::x86_64_elf::{
    ELF64_EHDR_SIZE, ELF64_PHDR_SIZE, Elf64Info, ElfEhRelocTarget, ElfObjEhFrame, ElfPhdr, ElfShdr,
    WZ_DATA_SECTION, WZ_PATCH_SECTION, WZ_SYMIDX_SECTION, align_up_u64, align_up_usize,
    write_le_u16, write_le_u64,
};
use crate::x86_64_elf_eh::{
    build_per_obj_func_maps, build_per_obj_new_func_names, build_relocated_elf_eh_frame_slices,
    check_delta_func_uniqueness, commit_pt_gnu_eh_frame_phdr, encode_eh_frame_hdr,
    fde_unwind_matches_base_eh, merge_eh_frame_hdr_entries, parse_base_eh_frame_hdr,
    parse_delta_elf_eh_frame,
};
use crate::x86_64_elf_ext::{
    ElfDedupPlan, PieRelaPatchPlan, build_elf_symbol_index, build_pie_rela_patch,
    commit_pie_rela_dynamic_entries, dt_rela_lives_in_wz_data, existing_dt_rela_size,
    parse_elf64_with_symidx, plan_elf_comdat_and_weak_dedup,
};

/// Options controlling ELF64 AArch64 trampoline patching.
pub type ElfArm64PatchOptions = ElfPatchOptions;

const PT_DYNAMIC: u32 = 2;
const PT_INTERP: u32 = 3;

// ---------------------------------------------------------------------------
// Multi-Page-Size `.wz.patch` / `.wz.data` `PT_LOAD` Insertion
// ---------------------------------------------------------------------------

/// Append page-aligned `.wz.patch` (`PF_R | PF_X`) and `.wz.data` (`PF_R | PF_W`)
/// `PT_LOAD` segments (plus optional `.wz.symidx`) honoring the binary's derived
/// `page_size` (4 KiB, 16 KiB, or 64 KiB) so `p_offset % page_size == p_vaddr % page_size`.
fn append_aarch64_elf_slack_segments(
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
    let page_size = elf_segment_page_size(&info.phdrs)?;
    let last_load_idx = info
        .phdrs
        .iter()
        .rposition(|p| p.p_type == elf::PT_LOAD)
        .ok_or_else(|| "ELF64 binary has no PT_LOAD segment for .wz.patch insertion".to_string())?;

    let mut max_vaddr_end = page_size;
    for p in info.phdrs.iter().filter(|p| p.p_type == elf::PT_LOAD) {
        let seg_end = p
            .p_vaddr
            .checked_add(p.p_memsz)
            .ok_or_else(|| "ELF64 PT_LOAD vaddr + memsz overflow".to_string())?;
        let aligned = seg_end
            .checked_add(page_size - 1)
            .map(|v| v & !(page_size - 1))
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
        page_size,
    )
    .max(page_size);
    let extra_rela_sz = if info.e_type == elf::ET_DYN {
        existing_dt_rela_size(buf, &info.phdrs)
    } else {
        0
    };
    let data_seg_size =
        align_up_u64((patch_data_size as u64).saturating_add(extra_rela_sz), page_size)
            .max(page_size);

    let append_base = align_up_u64(buf.len() as u64, page_size);
    let patch_seg_fileoff = append_base;
    let patch_seg_vaddr = max_vaddr_end;

    let (new_phoff, phdr_reserved) = if can_expand_phdr_in_place {
        (info.e_phoff, 0u64)
    } else {
        (patch_seg_fileoff, align_up_u64(new_ph_bytes, page_size))
    };

    let patch_sec_fileoff = patch_seg_fileoff + phdr_reserved;
    let patch_sec_vaddr = patch_seg_vaddr + phdr_reserved;
    let patch_seg_size = align_up_u64(phdr_reserved + patch_code_size, page_size);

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
        p_align: page_size,
    };
    let rw_load = ElfPhdr {
        p_type: elf::PT_LOAD,
        p_flags: elf::PF_R | elf::PF_W,
        p_offset: data_seg_fileoff,
        p_vaddr: data_seg_vaddr,
        p_paddr: data_seg_vaddr,
        p_filesz: data_seg_size,
        p_memsz: data_seg_size,
        p_align: page_size,
    };
    new_phdrs.insert(last_load_idx + 1, rw_load);
    new_phdrs.insert(last_load_idx + 1, rx_load);

    buf.resize(patch_sec_fileoff as usize, 0);
    resize_with_arm64_word(buf, (patch_seg_fileoff + patch_seg_size) as usize, ARM64_BRK0);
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
        sh_addralign: page_size,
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
        sh_addralign: page_size,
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
// Base Binary Preparation
// ---------------------------------------------------------------------------

/// Prepare a patchable ELF64 AArch64 base executable (`dst_prepared`) with the
/// default 1 MiB `.wz.patch` RX segment, 256 KiB `.wz.data` RW segment, and
/// `.wz.symidx` (`WZELFSY1`) symbol index metadata (plus `.prepared.symidx` and
/// `.prepared.src` stamp matching [`crate::prepared_base_matches_source`]).
pub fn prepare_patchable_elf_aarch64_base(
    src_binary: &Path,
    dst_prepared: &Path,
) -> Result<bool, PatchError> {
    prepare_patchable_elf_aarch64_base_with_sizes(
        src_binary,
        dst_prepared,
        ELF_PATCH_TEXT_SIZE,
        ELF_PATCH_DATA_SIZE,
    )
}

/// Prepare a patchable ELF64 AArch64 base executable (`dst_prepared`) with the
/// default 1 MiB `.wz.patch` RX segment, 256 KiB `.wz.data` RW segment, and
/// `.prepared.symidx` (`WZELFSY1`) sidecar only (omitting the duplicate embedded
/// `.wz.symidx` section so large prepared binaries avoid extra disk I/O).
pub fn prepare_patchable_elf_aarch64_base_sidecar(
    src_binary: &Path,
    dst_prepared: &Path,
) -> Result<bool, PatchError> {
    prepare_patchable_elf_aarch64_base_impl(
        src_binary,
        dst_prepared,
        ELF_PATCH_TEXT_SIZE,
        ELF_PATCH_DATA_SIZE,
        false,
    )
}

/// Variant of [`prepare_patchable_elf_aarch64_base`] with explicit `.wz.patch`
/// and `.wz.data` slack sizes (rounded up to the binary's `PT_LOAD` page size:
/// 4 KiB, 16 KiB, or 64 KiB).
pub fn prepare_patchable_elf_aarch64_base_with_sizes(
    src_binary: &Path,
    dst_prepared: &Path,
    patch_text_size: usize,
    patch_data_size: usize,
) -> Result<bool, PatchError> {
    prepare_patchable_elf_aarch64_base_impl(
        src_binary,
        dst_prepared,
        patch_text_size,
        patch_data_size,
        true,
    )
}

fn prepare_patchable_elf_aarch64_base_impl(
    src_binary: &Path,
    dst_prepared: &Path,
    patch_text_size: usize,
    patch_data_size: usize,
    embed_symidx: bool,
) -> Result<bool, PatchError> {
    let Some(stamp_before) = file_source_stamp(src_binary) else {
        return Ok(false);
    };
    let mut buf = fs::read(src_binary)
        .map_err(|e| PatchError::io(format!("read {}", src_binary.display()), e))?;
    let Ok(info) = parse_aarch64_elf_info(&buf) else {
        return Ok(false);
    };

    let symidx_bytes = build_elf_symbol_index(&info).map_err(PatchError::format)?;
    let symidx_path = dst_prepared.with_extension("prepared.symidx");
    if info.wz_patch_shndx.is_none() && info.wz_data_shndx.is_none() {
        if append_aarch64_elf_slack_segments(
            &mut buf,
            &info,
            patch_text_size,
            patch_data_size,
            embed_symidx.then_some(symidx_bytes.as_slice()),
            false,
        )
        .is_err()
        {
            return Ok(false);
        }
    } else if info.wz_patch_shndx.is_none() || info.wz_data_shndx.is_none() {
        return Ok(false);
    }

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
// Delta ELF64 AArch64 `.o` Parsing
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct AArch64ObjFunc {
    name: String,
    is_external: bool,
    code: Vec<u8>,
    align: usize,
    relocs: Vec<AArch64ObjReloc>,
    uses_local_data: bool,
}

#[derive(Debug, Clone)]
struct AArch64ObjDataSect {
    sec_idx: SectionIndex,
    align: usize,
    bytes: Vec<u8>,
    relocs: Vec<AArch64ObjReloc>,
    defined_syms: Vec<(String, usize)>,
}

struct ParsedAArch64ElfObject {
    funcs: Vec<AArch64ObjFunc>,
    rodata_sects: Vec<AArch64ObjDataSect>,
    relro_sects: Vec<AArch64ObjDataSect>,
    eh_frame: Option<ElfObjEhFrame>,
}

fn parse_delta_aarch64_object_with_dedup(
    obj_idx: usize,
    obj: &ElfFile64<'_, Endianness>,
    dedup: &ElfDedupPlan,
    max_page_size: u64,
    demand_filter: Option<&ElfDemandFilter>,
) -> Result<ParsedAArch64ElfObject, String> {
    if obj.architecture() != Architecture::Aarch64
        || obj.endianness() != Endianness::Little
        || obj.kind() != ObjectKind::Relocatable
    {
        return Err("delta object is not a little-endian AArch64 ELF64 relocatable".into());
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
        text_sec_aligns.insert(
            text_idx,
            parse_section_align(sec.align(), 4, max_page_size, sec_name)?,
        );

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
            // Skip AArch64 mapping symbols (`$x`, `$d`, `$x.*`, `$d.*`) and local `.L` labels.
            if name.is_empty() || name.starts_with(".L") || is_aarch64_mapping_symbol(name) {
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
                              addend: i64|
     -> Result<(AArch64RelocTarget, i64), String> {
        let ranges = text_func_ranges
            .get(&sec_idx)
            .ok_or_else(|| format!("missing .text function ranges for section {:?}", sec_idx))?;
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
                    AArch64RelocTarget::LocalText {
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
        if ranges.len() == 1 {
            let (f_start, _, ref f_name) = ranges[0];
            return Ok((
                AArch64RelocTarget::LocalText {
                    func_name: f_name.clone(),
                    func_offset: 0,
                },
                addend - (f_start as i64),
            ));
        }
        if let Ok(off) = usize::try_from(addend)
            && let Some((f_start, _, f_name)) = ranges
                .iter()
                .find(|&&(s, e, _)| off >= s && off < e)
                .or_else(|| ranges.iter().find(|&&(s, e, _)| off >= s && off <= e))
        {
            return Ok((
                AArch64RelocTarget::LocalText {
                    func_name: f_name.clone(),
                    func_offset: off - *f_start,
                },
                0,
            ));
        }
        Err(format!(
            "section-relative .text relocation addend {addend} outside any defined function"
        ))
    };

    let resolve_reloc_target =
        |target: RelocationTarget, addend: i64| -> Result<(AArch64RelocTarget, i64, bool), String> {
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
                            return Ok((AArch64RelocTarget::Symbol(resolved), addend, false));
                        }
                        if rodata_indices.contains(&sec_idx) || relro_indices.contains(&sec_idx) {
                            return Ok((
                                AArch64RelocTarget::LocalSection {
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
                                let (t, a) = resolve_local_text(sec_idx, None, addend)?;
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
                    Ok((AArch64RelocTarget::Symbol(name.to_string()), addend, false))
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
                        return Ok((AArch64RelocTarget::Symbol(leader), addend, false));
                    }
                    if rodata_indices.contains(&sec_idx) || relro_indices.contains(&sec_idx) {
                        Ok((
                            AArch64RelocTarget::LocalSection { sec_idx, offset: 0 },
                            addend,
                            true,
                        ))
                    } else if text_func_ranges.contains_key(&sec_idx) {
                        let (t, a) = resolve_local_text(sec_idx, None, addend)?;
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
        let align = parse_section_align(sec.align(), 1, max_page_size, sec_name)?;
        let mut relocs = Vec::new();
        for (off, rel) in sec.relocations() {
            let r_type = match rel.flags() {
                RelocationFlags::Elf { r_type } => r_type,
                other => return Err(format!("unexpected non-ELF relocation {other:?}")),
            };
            let offset = usize::try_from(off)
                .map_err(|_| "relocation offset overflows usize".to_string())?;
            let (target, eff_addend, _) = resolve_reloc_target(rel.target(), rel.addend())?;
            relocs.push(AArch64ObjReloc {
                offset,
                r_type,
                target,
                addend: eff_addend,
            });
        }
        let defined_syms = data_sec_syms.remove(&sec.index()).unwrap_or_default();
        if is_ro && relocs.is_empty() {
            rodata_sects.push(AArch64ObjDataSect {
                sec_idx: sec.index(),
                align,
                bytes,
                relocs,
                defined_syms,
            });
        } else {
            relro_sects.push(AArch64ObjDataSect {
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
        let mut sec_relocs: Vec<(usize, u32, AArch64RelocTarget, i64, bool)> = Vec::new();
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
                resolve_reloc_target(rel.target(), rel.addend())?;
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
                    relocs.push(AArch64ObjReloc {
                        offset: r_off - start,
                        r_type,
                        target: tgt.clone(),
                        addend,
                    });
                }
            }
            funcs.push(AArch64ObjFunc {
                name: name.clone(),
                is_external: text_func_external.get(name).copied().unwrap_or(true),
                code,
                align: sec_align,
                relocs,
                uses_local_data,
            });
        }
    }

    let eh_frame = if let Some(eh_idx) = eh_frame_idx {
        Some(parse_delta_elf_eh_frame(
            obj_idx,
            obj,
            eh_idx,
            dedup,
            &text_func_ranges,
            &rodata_indices,
            &relro_indices,
            demand_filter,
        )?)
    } else {
        None
    };

    Ok(ParsedAArch64ElfObject {
        funcs,
        rodata_sects,
        relro_sects,
        eh_frame,
    })
}

fn func_refs_new_func(func: &AArch64ObjFunc, new_func_names: &FxHashSet<&str>) -> bool {
    !new_func_names.is_empty()
        && func.relocs.iter().any(|r| match &r.target {
            AArch64RelocTarget::Symbol(name) => new_func_names.contains(name.as_str()),
            AArch64RelocTarget::LocalText { func_name, .. } => {
                new_func_names.contains(func_name.as_str())
            }
            AArch64RelocTarget::LocalSection { .. } => false,
        })
}

// ---------------------------------------------------------------------------
// Public Patching Entry Points
// ---------------------------------------------------------------------------

/// Read the relocated `.eh_frame` delta metadata recorded in a patched AArch64
/// ELF64 binary's `.wz.patch` slack segment, if present.
pub fn read_elf_aarch64_eh_frame_delta(binary: &[u8]) -> Result<Option<EhFrameDeltaInfo>, String> {
    let exe = Elf64Info::parse(binary, false)?;
    if exe.e_machine != elf::EM_AARCH64 {
        return Err(format!("not AArch64 ELF (e_machine={})", exe.e_machine));
    }
    let Some(wz_patch) = exe.wz_patch_section() else {
        return Ok(None);
    };
    EhFrameDeltaInfo::decode_trailer(binary, wz_patch.sh_addr, wz_patch.sh_offset, wz_patch.sh_size)
}

/// Patch an ELF64 AArch64 executable or PIE binary (`binary_path`) using one or
/// more delta ELF64 AArch64 `.o` objects (`changed_objects`).
pub fn patch_elf_aarch64(
    binary_path: &Path,
    changed_objects: &[&Path],
) -> Result<PatchOutcome, PatchError> {
    patch_elf_aarch64_with_roots(binary_path, changed_objects, &[])
}

/// Variant of [`patch_elf_aarch64`] that verifies every non-empty symbol in
/// `required_roots` exists in base `.text` and is defined by the delta objects.
pub fn patch_elf_aarch64_with_roots(
    binary_path: &Path,
    changed_objects: &[&Path],
    required_roots: &[&str],
) -> Result<PatchOutcome, PatchError> {
    patch_elf_aarch64_with_options(
        binary_path,
        changed_objects,
        required_roots,
        ElfPatchOptions::default(),
    )
}

/// Variant of [`patch_elf_aarch64_with_roots`] with explicit [`ElfPatchOptions`]
/// (e.g. forced wide trampolines on `ET_EXEC` or PIE).
pub fn patch_elf_aarch64_with_options(
    binary_path: &Path,
    changed_objects: &[&Path],
    required_roots: &[&str],
    options: ElfPatchOptions,
) -> Result<PatchOutcome, PatchError> {
    patch_elf_aarch64_into(
        binary_path,
        binary_path,
        changed_objects,
        required_roots,
        None,
        options,
    )
}

/// Patch `src_binary` into `dst_binary` in a single read + write pass, using an
/// optional explicit `WZELFSY1` sidecar index (`explicit_symidx`) to avoid
/// pre-copying large prepared ELF images on non-CoW filesystems.
pub fn patch_elf_aarch64_into(
    src_binary: &Path,
    dst_binary: &Path,
    changed_objects: &[&Path],
    required_roots: &[&str],
    explicit_symidx: Option<&Path>,
    options: ElfPatchOptions,
) -> Result<PatchOutcome, PatchError> {
    patch_elf_aarch64_into_with_demand(
        src_binary, dst_binary, changed_objects, &[], required_roots, explicit_symidx, options,
    )
}

/// Variant of [`patch_elf_aarch64_into`] that also accepts on-demand archive members
/// (`demand_objects`) pulled from unchanged linked `.rlib`s, keeping ONLY their
/// transitively reachable read-only/text subgraph for symbols absent from base `.text`.
pub fn patch_elf_aarch64_into_with_demand(
    src_binary: &Path,
    dst_binary: &Path,
    changed_objects: &[&Path],
    demand_objects: &[DemandObject<'_>],
    required_roots: &[&str],
    explicit_symidx: Option<&Path>,
    options: ElfPatchOptions,
) -> Result<PatchOutcome, PatchError> {
    if changed_objects.is_empty() {
        return Ok(PatchOutcome::Fallback("no changed object files".into()));
    }

    let writing_new_dst = src_binary != dst_binary;
    let mut binary = ElfBinarySource::open(src_binary, writing_new_dst)?;

    // Inspect ELF headers first to confirm `EM_AARCH64` and derive segment page size.
    let header_probe = match Elf64Info::parse_headers_and_plt_got(binary.as_slice(), false) {
        Ok(info) => info,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };
    if header_probe.e_machine != elf::EM_AARCH64 {
        return Ok(PatchOutcome::Fallback(format!(
            "not AArch64 ELF (e_machine={})",
            header_probe.e_machine
        )));
    }
    let page_size = match elf_segment_page_size(&header_probe.phdrs) {
        Ok(ps) => ps,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };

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
    let mut demand_filters: Vec<Option<ElfDemandFilter>> = vec![None; primary_obj_count];
    let base_syms = if demand_objects.is_empty() {
        BaseElfSymbols::Empty
    } else {
        BaseElfSymbols::load(Some(src_binary), binary.as_slice(), explicit_symidx, false)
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
        match parse_delta_aarch64_object_with_dedup(idx, ef, &dedup, page_size, demand_filters[idx].as_ref()) {
            Ok(p) => parsed_objs.push(p),
            Err(reason) => return Ok(PatchOutcome::Fallback(format!("{label}: {reason}"))),
        }
    }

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
                if is_aarch64_elf_tls_reloc(r.r_type) {
                    has_any_tls_reloc = true;
                }
                match &r.target {
                    AArch64RelocTarget::Symbol(name) => {
                        needed_names.insert(name.clone());
                        cross_obj_data_refs.insert(name.clone());
                    }
                    AArch64RelocTarget::LocalText { func_name, .. } => {
                        needed_names.insert(func_name.clone());
                    }
                    AArch64RelocTarget::LocalSection { .. } => {}
                }
            }
        }
        for s in obj.rodata_sects.iter().chain(obj.relro_sects.iter()) {
            for r in &s.relocs {
                if is_aarch64_elf_tls_reloc(r.r_type) {
                    has_any_tls_reloc = true;
                }
                match &r.target {
                    AArch64RelocTarget::Symbol(name) => {
                        needed_names.insert(name.clone());
                        cross_obj_data_refs.insert(name.clone());
                    }
                    AArch64RelocTarget::LocalText { func_name, .. } => {
                        needed_names.insert(func_name.clone());
                    }
                    AArch64RelocTarget::LocalSection { .. } => {}
                }
            }
        }
        if let Some(ref eh) = obj.eh_frame {
            for r in &eh.relocs {
                match &r.target {
                    ElfEhRelocTarget::FuncName(n) => {
                        needed_names.insert(n.clone());
                    }
                    ElfEhRelocTarget::Symbol(n) => {
                        needed_names.insert(n.clone());
                        cross_obj_data_refs.insert(n.clone());
                    }
                    ElfEhRelocTarget::LocalSection { .. } | ElfEhRelocTarget::SkippedComdat => {}
                }
            }
        }
    }

    let (mut exe, _symidx) = match parse_elf64_with_symidx(
        binary.as_slice(),
        false,
        Some(src_binary),
        explicit_symidx,
        Some(&needed_names),
    ) {
        Ok(parsed) => parsed,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };
    if exe.e_machine != elf::EM_AARCH64 {
        return Ok(PatchOutcome::Fallback(format!(
            "not AArch64 ELF (e_machine={})",
            exe.e_machine
        )));
    }
    let tls_info: Option<AArch64ElfTlsInfo> = if has_any_tls_reloc {
        match parse_aarch64_elf_tls_info(binary.as_slice(), &exe) {
            Ok(t) => Some(t),
            Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
        }
    } else {
        None
    };
    let mut base_eh_hdr = match parse_base_eh_frame_hdr(binary.as_slice(), &exe) {
        Ok(h) => h,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };

    // Non-root `STB_LOCAL` helpers (bundled generic monomorphizations/closures) belong
    // exclusively to their own delta object; scope them per object so multi-crate splices
    // never reject shared internal helpers or collide across objects.
    let driver_delta = required_roots.iter().any(|r| !r.is_empty());
    let is_private_helper = |f: &AArch64ObjFunc| {
        driver_delta && !f.is_external && !required_roots.contains(&f.name.as_str())
    };
    let (delta_defined_names, skipped_demand) = match check_delta_func_uniqueness(
        &parsed_objs,
        primary_obj_count,
        |o| o.funcs.as_slice(),
        |f| f.name.as_str(),
        is_private_helper,
    ) {
        Ok(res) => res,
        Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
    };
    let delta_data_sym_names: FxHashSet<&str> = parsed_objs
        .iter()
        .flat_map(|o| o.rodata_sects.iter().chain(o.relro_sects.iter()))
        .flat_map(|s| s.defined_syms.iter().map(|(d, _)| d.as_str()))
        .collect();

    for &root in required_roots {
        if root.is_empty() {
            continue;
        }
        if exe.ambiguous_syms.contains(root) {
            return Ok(PatchOutcome::Fallback(format!(
                "required delta root `{root}` is ambiguous across multiple distinct base ELF addresses"
            )));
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

    let obj_new_func_names = build_per_obj_new_func_names(
        &parsed_objs,
        |o| o.funcs.as_slice(),
        |f| f.name.as_str(),
        is_private_helper,
        |name| exe.text_slots.contains_key(name),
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
            if is_demand && skipped_demand.contains(&(obj_idx, func_idx)) {
                continue;
            }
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
                is_pie && func.relocs.iter().any(|r| r.r_type == elf::R_AARCH64_ABS64);
            let refs_delta_data = func.relocs.iter().any(|r| {
                matches!(&r.target, AArch64RelocTarget::Symbol(n) if delta_data_sym_names.contains(n.as_str()))
            });
            let aligned_in_place = (slot.vaddr & 3) == 0
                && func.code.len().is_multiple_of(4)
                && slot.slot_size.is_multiple_of(4);
            if !options.wide_mode
                && !has_pie_abs64
                && !func.uses_local_data
                && !refs_delta_data
                && !func_refs_new_func(func, &obj_new_func_names[obj_idx])
                && aligned_in_place
                && func.code.len() <= slot.slot_size
            {
                let mut relocated = func.code.clone();
                let mut self_vaddr = FxHashMap::default();
                self_vaddr.insert(func.name.clone(), slot.vaddr);
                match apply_aarch64_elf_relocs(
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
                    None,
                    None,
                ) {
                    Ok(()) => {
                        let unwind_ok = fde_unwind_matches_base_eh(
                            binary.as_slice(),
                            &exe,
                            base_eh_hdr.as_ref(),
                            pobj.eh_frame.as_ref(),
                            &func.name,
                            slot.vaddr,
                        );
                        let existing = &binary.as_slice()[slot.fileoff..slot.fileoff + relocated.len()];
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
                    Err(reason)
                        if reason.contains("GOT pool unavailable")
                            || reason.contains("veneer pool unavailable") =>
                    {
                        // Promote to `.wz.patch` placement where `.wz.data` GOT and `.wz.patch` veneer pools are available.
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
            "no matching ELF64 AArch64 functions to patch".into(),
        ));
    }
    if options.require_unwind {
        let patched: Vec<(usize, &str)> = in_place_patches
            .iter()
            .map(|p| (p.obj_idx, p.name.as_str()))
            .chain(placed.iter().map(|p| {
                (p.obj_idx, parsed_objs[p.obj_idx].funcs[p.func_idx].name.as_str())
            }))
            .collect();
        if let Err(why) = verify_elf_require_unwind(
            parsed_objs.iter().map(|o| (!o.funcs.is_empty(), o.eh_frame.as_ref())),
            &patched,
            !placed.is_empty(),
            base_eh_hdr.is_some(),
        ) {
            return Ok(PatchOutcome::Fallback(why));
        }
    }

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
                + (page_size as usize);
            let est_data: usize = parsed_objs
                .iter()
                .flat_map(|o| o.relro_sects.iter())
                .map(|s| s.bytes.len() + s.align.max(16))
                .sum::<usize>()
                + placed.len() * 32
                + (page_size as usize);
            if let Err(reason) = append_aarch64_elf_slack_segments(
                binary.make_owned(),
                &exe,
                est_code.saturating_add(est_eh).max(page_size as usize),
                est_data.max(page_size as usize),
                None,
                true,
            ) {
                return Ok(PatchOutcome::Fallback(reason));
            }
            let refreshed = match Elf64Info::parse_headers_and_plt_got(binary.as_slice(), false) {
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
            base_eh_hdr = match parse_base_eh_frame_hdr(binary.as_slice(), &exe) {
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
                resize_with_arm64_word(&mut patch_buf, off, ARM64_BRK0);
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

        let mut func_offsets: Vec<usize> = Vec::with_capacity(placed.len());
        let mut shared_placed_func_addrs: FxHashMap<String, u64> = FxHashMap::default();
        let mut shared_all_patched_vaddrs: FxHashMap<String, u64> = FxHashMap::default();
        let mut private_func_vaddrs: Vec<FxHashMap<String, u64>> =
            vec![FxHashMap::default(); parsed_objs.len()];
        let mut replaced_in_place_vaddrs: FxHashSet<u64> = FxHashSet::default();
        for p in &in_place_patches {
            shared_all_patched_vaddrs.insert(p.name.clone(), p.vaddr);
            replaced_in_place_vaddrs.insert(p.vaddr);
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
            resize_with_arm64_word(&mut patch_buf, off, ARM64_BRK0);
            patch_buf.extend_from_slice(&func.code);
            func_offsets.push(off);
            let vaddr = patch_vaddr + off as u64;
            if is_private_helper(func) {
                private_func_vaddrs[p.obj_idx].insert(func.name.clone(), vaddr);
            } else {
                shared_all_patched_vaddrs.insert(func.name.clone(), vaddr);
                if p.trampoline_from.is_none() {
                    shared_placed_func_addrs.insert(func.name.clone(), vaddr);
                }
            }
        }
        let (per_obj_placed_func_addrs, per_obj_all_patched_vaddrs) = build_per_obj_func_maps(
            &shared_placed_func_addrs,
            &shared_all_patched_vaddrs,
            &private_func_vaddrs,
        );

        let is_pie = exe.e_type == elf::ET_DYN;
        let mut pie_relatives: Vec<(u64, u64)> = Vec::new();
        for &(obj_idx, r_idx, off, vaddr) in &placed_relro {
            let dsect = &parsed_objs[obj_idx].relro_sects[r_idx];
            let slice = &mut data_buf[off..off + dsect.bytes.len()];
            if let Err(reason) = apply_aarch64_elf_relocs(
                slice,
                vaddr,
                &dsect.relocs,
                &exe,
                &local_sec_addrs[obj_idx],
                &per_obj_all_patched_vaddrs[obj_idx],
                &per_obj_all_patched_vaddrs[obj_idx],
                &placed_data_addrs,
                tls_info.as_ref(),
                None,
                None,
                is_pie.then_some(&mut pie_relatives),
            ) {
                return Ok(PatchOutcome::Fallback(format!(
                    "relocatable data section: {reason}"
                )));
            }
        }

        let wz_data_bounds = exe
            .wz_data_section()
            .map(|s| (s.sh_addr, s.sh_size as usize));
        let mut got_slot_cache: FxHashMap<u64, u64> = FxHashMap::default();
        let veneer_start_off = align_up_usize(patch_buf.len(), 4);
        let veneer_base_vaddr = patch_vaddr + veneer_start_off as u64;
        let max_veneer_bytes = patch_cap.saturating_sub(veneer_start_off);
        let mut veneer_buf: Vec<u8> = Vec::new();
        let mut veneer_entries: FxHashMap<u64, u64> = FxHashMap::default();
        for (idx, p) in placed.iter().enumerate() {
            let func = &parsed_objs[p.obj_idx].funcs[p.func_idx];
            let off = func_offsets[idx];
            let new_vaddr = patch_vaddr + off as u64;
            let slice = &mut patch_buf[off..off + func.code.len()];
            let mut vpool = AArch64VeneerPool {
                veneer_base_vaddr,
                max_veneer_bytes,
                buf: &mut veneer_buf,
                entries: std::mem::take(&mut veneer_entries),
            };
            let reloc_res = if let Some((wz_data_vaddr, wz_data_cap)) = wz_data_bounds {
                let mut fn_pie_relatives: Vec<(u64, u64)> = Vec::new();
                let (res, slots) = {
                    let mut pool = AArch64GotPool {
                        wz_data_vaddr,
                        wz_data_cap,
                        data_buf: &mut data_buf,
                        is_pie,
                        pie_relatives: &mut pie_relatives,
                        slots: std::mem::take(&mut got_slot_cache),
                    };
                    let res = apply_aarch64_elf_relocs(
                        slice,
                        new_vaddr,
                        &func.relocs,
                        &exe,
                        &local_sec_addrs[p.obj_idx],
                        &per_obj_placed_func_addrs[p.obj_idx],
                        &per_obj_all_patched_vaddrs[p.obj_idx],
                        &placed_data_addrs,
                        tls_info.as_ref(),
                        Some(&mut pool),
                        Some(&mut vpool),
                        is_pie.then_some(&mut fn_pie_relatives),
                    );
                    (res, pool.slots)
                };
                got_slot_cache = slots;
                pie_relatives.extend(fn_pie_relatives);
                res
            } else {
                apply_aarch64_elf_relocs(
                    slice,
                    new_vaddr,
                    &func.relocs,
                    &exe,
                    &local_sec_addrs[p.obj_idx],
                    &per_obj_placed_func_addrs[p.obj_idx],
                    &per_obj_all_patched_vaddrs[p.obj_idx],
                    &placed_data_addrs,
                    tls_info.as_ref(),
                    None,
                    Some(&mut vpool),
                    is_pie.then_some(&mut pie_relatives),
                )
            };
            veneer_entries = vpool.entries;
            if let Err(reason) = reloc_res {
                return Ok(PatchOutcome::Fallback(format!("{}: {reason}", func.name)));
            }
            if let Some((old_vaddr, old_fileoff, old_slot_size)) = p.trampoline_from {
                let tramp = match encode_aarch64_elf_trampoline_for_patch(
                    old_vaddr,
                    new_vaddr,
                    old_slot_size,
                    is_pie,
                    options.wide_mode,
                    wz_data_bounds,
                    &mut data_buf,
                    &mut pie_relatives,
                ) {
                    Ok(t) => t,
                    Err(reason) => return Ok(PatchOutcome::Fallback(reason)),
                };
                trampolines.push((old_fileoff, tramp));
            }
        }
        if !veneer_buf.is_empty() {
            resize_with_arm64_word(&mut patch_buf, veneer_start_off, ARM64_BRK0);
            patch_buf.extend_from_slice(&veneer_buf);
        }

        let mut emitted_eh_vaddr: Option<u64> = None;
        let mut new_fde_entries: Vec<(u64, u64)> = Vec::new();
        if has_any_eh_frame {
            let eh_start_off = align_up_usize(patch_buf.len(), 8);
            let eh_base_vaddr = patch_vaddr + eh_start_off as u64;
            let eh_slices: Vec<Option<&ElfObjEhFrame>> =
                parsed_objs.iter().map(|o| o.eh_frame.as_ref()).collect();
            match build_relocated_elf_eh_frame_slices(
                &eh_slices,
                eh_base_vaddr,
                &exe,
                &local_sec_addrs,
                &per_obj_all_patched_vaddrs,
                &placed_data_addrs,
                is_pie,
                is_pie.then_some(&mut pie_relatives),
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
                    resize_with_arm64_word(&mut patch_buf, eh_start_off, ARM64_BRK0);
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
            resize_with_arm64_word(&mut patch_buf, hdr_off, ARM64_BRK0);
            patch_buf.extend_from_slice(&hdr_bytes);
            eh_hdr_phdr_update = Some((
                base_hdr.phdr_idx,
                (patch_fileoff + hdr_off) as u64,
                hdr_vaddr,
                hdr_bytes.len() as u64,
            ));
        }

        if is_pie && (!pie_relatives.is_empty() || dt_rela_lives_in_wz_data(binary.as_slice(), &exe)) {
            let Some(wz_data) = exe.wz_data_section() else {
                return Ok(PatchOutcome::Fallback(
                    "PIE binary is not prepared with .wz.data for DT_RELA update".into(),
                ));
            };
            let plan = match build_pie_rela_patch(binary.as_slice(), &exe, &pie_relatives) {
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

    let trampolined_count = trampolines.len();
    match binary {
        #[cfg(unix)]
        ElfBinarySource::Mmap(mmap) => {
            drop(mmap);
            let ip_slices: Vec<(usize, usize, &[u8])> = in_place_patches
                .iter()
                .map(|p| (p.fileoff, p.slot_size, p.bytes.as_slice()))
                .collect();
            let tr_slices: Vec<(usize, &[u8])> =
                trampolines.iter().map(|(o, b)| (*o, b.as_slice())).collect();
            commit_aarch64_elf_pwrite(
                src_binary,
                dst_binary,
                &ip_slices,
                patch_seg_write.as_ref().map(|(o, b)| (*o, b.as_slice())),
                data_seg_write.as_ref().map(|(o, b)| (*o, b.as_slice())),
                pie_rela_commit.as_ref().map(|(p, v)| (p, *v)),
                eh_hdr_phdr_update.map(|(i, f, v, s)| (exe.e_phoff, i, f, v, s)),
                eh_trailer_write.as_ref().map(|(o, b)| (*o, b.as_slice())),
                &tr_slices,
            )?;
        }
        ElfBinarySource::Owned(mut buf) => {
            for p in &in_place_patches {
                buf[p.fileoff..p.fileoff + p.bytes.len()].copy_from_slice(&p.bytes);
                let tail_start = p.fileoff + p.bytes.len();
                let tail_end = p.fileoff + p.slot_size;
                if tail_start < tail_end {
                    fill_arm64_word(&mut buf[tail_start..tail_end], ARM64_NOP);
                }
            }
            if let Some((off, seg_bytes)) = patch_seg_write {
                buf[off..off + seg_bytes.len()].copy_from_slice(&seg_bytes);
            }
            if let Some((off, seg_bytes)) = data_seg_write {
                buf[off..off + seg_bytes.len()].copy_from_slice(&seg_bytes);
            }
            if let Some((plan, new_rela_vaddr)) = pie_rela_commit {
                commit_pie_rela_dynamic_entries(&mut buf, &plan, new_rela_vaddr);
            }
            if let Some((phdr_idx, foff, vaddr, sz)) = eh_hdr_phdr_update {
                commit_pt_gnu_eh_frame_phdr(&mut buf, exe.e_phoff, phdr_idx, foff, vaddr, sz);
            }
            if let Some((off, trailer)) = eh_trailer_write {
                buf[off..off + trailer.len()].copy_from_slice(&trailer);
            }
            for (off, tramp) in trampolines {
                buf[off..off + tramp.len()].copy_from_slice(&tramp);
            }
            if writing_new_dst
                || !in_place_patches.is_empty()
                || trampolined_count > 0
                || patch_segment_bytes > 0
            {
                if writing_new_dst {
                    fs::write(dst_binary, &buf)
                        .map_err(|e| PatchError::io(format!("write {}", dst_binary.display()), e))?;
                } else {
                    write_atomic_exec(dst_binary, &buf, Some(src_binary))
                        .map_err(|e| PatchError::io(format!("write {}", dst_binary.display()), e))?;
                }
            }
        }
    }

    Ok(PatchOutcome::Patched(PatchReport {
        functions_unchanged: unchanged,
        functions_patched_in_place: in_place_patches.len(),
        functions_trampolined: trampolined_count,
        patch_segment_bytes,
        code_signature_updated: false,
    }))
}
