//! Range-safe Mach-O 64 (ARM64) and ELF64 (`x86_64` / `aarch64`) relocation
//! application for Phase 1 in-memory live-patch slabs.

use object::{
    Architecture, BinaryFormat, Object as _, ObjectSection as _, ObjectSymbol as _,
    RelocationFlags, RelocationTarget, SectionIndex, SymbolIndex, elf, macho,
};
use rustc_hash::FxHashMap;

use super::slab::{GotPool, VeneerPool};
use super::symbols::{BaseSymbolResolver, SymbolLookup};
use crate::live_verify::normalize_symbol;

pub(super) struct RelocCtx<'a> {
    pub(super) file: &'a object::File<'a>,
    pub(super) format: BinaryFormat,
    pub(super) arch: Architecture,
    pub(super) slab_base: usize,
    pub(super) section_offsets: &'a FxHashMap<SectionIndex, usize>,
    pub(super) local_sym_addrs: &'a FxHashMap<SymbolIndex, usize>,
    pub(super) resolver: &'a BaseSymbolResolver,
}

impl RelocCtx<'_> {
    fn resolve_target(&self, target: RelocationTarget) -> Result<(usize, bool), String> {
        match target {
            RelocationTarget::Symbol(sym_idx) => {
                if let Some(&addr) = self.local_sym_addrs.get(&sym_idx) {
                    return Ok((addr, false));
                }
                let sym = self
                    .file
                    .symbol_by_index(sym_idx)
                    .map_err(|e| format!("invalid relocation symbol {sym_idx:?}: {e}"))?;
                let name = sym
                    .name()
                    .map_err(|e| format!("invalid relocation symbol name: {e}"))?;
                // ELF `DW.ref.<sym>` indirect pointers point to a slab-local 8-byte slot
                // holding `<sym>`'s runtime address.
                if let Some(inner) = name.strip_prefix("DW.ref.") {
                    let addr = self.resolve_external(inner)?;
                    return Ok((addr, true));
                }
                let addr = self.resolve_external(name)?;
                Ok((addr, false))
            }
            RelocationTarget::Section(sec_idx) => {
                let off = self
                    .section_offsets
                    .get(&sec_idx)
                    .ok_or_else(|| format!("relocation targets unmapped section {sec_idx:?}"))?;
                Ok((self.slab_base + *off, false))
            }
            other => Err(format!("unsupported relocation target {other:?}")),
        }
    }

    fn resolve_external(&self, raw_name: &str) -> Result<usize, String> {
        match self.resolver.resolve(raw_name, self.format) {
            SymbolLookup::Found(addr) => Ok(addr),
            SymbolLookup::Ambiguous(sym) => {
                Err(format!("ambiguous base symbol `{sym}` during relocation"))
            }
            SymbolLookup::Missing(sym) => {
                Err(format!("missing external symbol `{sym}` during relocation"))
            }
        }
    }
}

/// Applies all relocations for one mapped section inside `slab_mem`.
pub(super) fn apply_section_relocations(
    ctx: &RelocCtx<'_>,
    sec_idx: SectionIndex,
    sec_off: usize,
    slab_mem: &mut [u8],
    got: &mut GotPool,
    veneers: &mut VeneerPool,
) -> Result<(), String> {
    let sec = ctx
        .file
        .section_by_index(sec_idx)
        .map_err(|e| format!("section {sec_idx:?} missing: {e}"))?;
    let sec_name = sec.name().unwrap_or("");
    let relocs: Vec<(u64, object::Relocation)> = sec.relocations().collect();

    match (ctx.format, ctx.arch) {
        (BinaryFormat::MachO, Architecture::Aarch64) => {
            apply_macho_arm64(ctx, sec_name, sec_off, &relocs, slab_mem, got, veneers)
        }
        (BinaryFormat::Elf, Architecture::X86_64) => {
            apply_elf_x86_64(ctx, sec_name, sec_off, &relocs, slab_mem, got, veneers)
        }
        (BinaryFormat::Elf, Architecture::Aarch64) => {
            apply_elf_arm64(ctx, sec_name, sec_off, &relocs, slab_mem, got, veneers)
        }
        (fmt, arch) => Err(format!("unsupported live-loader relocation target {fmt:?}/{arch:?}")),
    }
}

fn apply_macho_arm64(
    ctx: &RelocCtx<'_>,
    sec_name: &str,
    sec_off: usize,
    relocs: &[(u64, object::Relocation)],
    slab_mem: &mut [u8],
    got: &mut GotPool,
    veneers: &mut VeneerPool,
) -> Result<(), String> {
    // Pre-collect paired `ARM64_RELOC_SUBTRACTOR` and `ARM64_RELOC_ADDEND` entries by
    // offset so relocation application is independent of Mach-O reverse/file iteration order.
    let mut subtractor_at: FxHashMap<u64, usize> = FxHashMap::default();
    let mut addend_at: FxHashMap<u64, i64> = FxHashMap::default();

    for &(offset, ref reloc) in relocs {
        let RelocationFlags::MachO { r_type, .. } = reloc.flags() else {
            return Err(format!("unexpected non-MachO relocation in {sec_name}"));
        };
        if r_type == macho::ARM64_RELOC_ADDEND {
            addend_at.insert(offset, reloc.addend());
        } else if r_type == macho::ARM64_RELOC_SUBTRACTOR {
            let (sub_addr, _) = ctx.resolve_target(reloc.target())?;
            subtractor_at.insert(offset, sub_addr);
        }
    }

    for &(offset, ref reloc) in relocs {
        let RelocationFlags::MachO {
            r_type,
            r_pcrel: _,
            r_length,
        } = reloc.flags()
        else {
            return Err(format!("unexpected non-MachO relocation in {sec_name}"));
        };

        if r_type == macho::ARM64_RELOC_ADDEND || r_type == macho::ARM64_RELOC_SUBTRACTOR {
            continue;
        }

        let addend = addend_at
            .get(&offset)
            .copied()
            .unwrap_or_else(|| reloc.addend());

        let site_off = sec_off
            .checked_add(offset as usize)
            .ok_or_else(|| "relocation offset overflow".to_owned())?;
        let site_va = ctx.slab_base + site_off;

        let (mut target_addr, is_dw_ref) = ctx.resolve_target(reloc.target())?;
        if is_dw_ref {
            target_addr = got.get_or_insert(ctx.slab_base, slab_mem, target_addr)?;
        }

        match r_type {
            macho::ARM64_RELOC_TLVP_LOAD_PAGE21 | macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12 => {
                return Err(format!("unsupported Mach-O ARM64 TLS relocation in {sec_name}"));
            }
            macho::ARM64_RELOC_UNSIGNED => {
                let sub = subtractor_at.get(&offset).copied().unwrap_or(0) as i128;
                if r_length == 3 {
                    let existing = i64::from_le_bytes(
                        slab_mem[site_off..site_off + 8].try_into().unwrap(),
                    ) as i128;
                    let val = (target_addr as i128) - sub + existing + (addend as i128);
                    slab_mem[site_off..site_off + 8].copy_from_slice(&(val as u64).to_le_bytes());
                } else if r_length == 2 {
                    let existing = i32::from_le_bytes(
                        slab_mem[site_off..site_off + 4].try_into().unwrap(),
                    ) as i128;
                    let val = (target_addr as i128) - sub + existing + (addend as i128);
                    slab_mem[site_off..site_off + 4].copy_from_slice(&(val as u32).to_le_bytes());
                } else {
                    return Err(format!("unsupported Mach-O UNSIGNED length {r_length}"));
                }
            }
            macho::ARM64_RELOC_BRANCH26 => {
                let full_target = (target_addr as i128 + addend as i128) as usize;
                let dest = if arm64_branch26_in_range(site_va, full_target) {
                    full_target
                } else {
                    veneers.get_or_insert(ctx.slab_base, slab_mem, full_target)?
                };
                patch_arm64_branch26(slab_mem, site_off, site_va, dest)?;
            }
            macho::ARM64_RELOC_PAGE21 => {
                let full_target = (target_addr as i128 + addend as i128) as usize;
                patch_arm64_adrp(slab_mem, site_off, site_va, full_target)?;
            }
            macho::ARM64_RELOC_PAGEOFF12 => {
                let full_target = (target_addr as i128 + addend as i128) as usize;
                patch_arm64_pageoff12(slab_mem, site_off, full_target)?;
            }
            macho::ARM64_RELOC_GOT_LOAD_PAGE21 => {
                let got_va = got.get_or_insert(ctx.slab_base, slab_mem, target_addr)?;
                patch_arm64_adrp(slab_mem, site_off, site_va, got_va)?;
            }
            macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12 => {
                let got_va = got.get_or_insert(ctx.slab_base, slab_mem, target_addr)?;
                patch_arm64_pageoff12(slab_mem, site_off, got_va)?;
            }
            macho::ARM64_RELOC_POINTER_TO_GOT => {
                let got_va = got.get_or_insert(ctx.slab_base, slab_mem, target_addr)?;
                let delta = (got_va as i128) - (site_va as i128) + (addend as i128);
                let disp = i32::try_from(delta)
                    .map_err(|_| format!("POINTER_TO_GOT out of 32-bit range ({delta:#x})"))?;
                slab_mem[site_off..site_off + 4].copy_from_slice(&disp.to_le_bytes());
            }
            other => {
                return Err(format!(
                    "unsupported Mach-O ARM64 relocation {other} at {sec_name}+{offset:#x}"
                ));
            }
        }
    }
    Ok(())
}

fn apply_elf_x86_64(
    ctx: &RelocCtx<'_>,
    sec_name: &str,
    sec_off: usize,
    relocs: &[(u64, object::Relocation)],
    slab_mem: &mut [u8],
    got: &mut GotPool,
    veneers: &mut VeneerPool,
) -> Result<(), String> {
    for &(offset, ref reloc) in relocs {
        let RelocationFlags::Elf { r_type } = reloc.flags() else {
            return Err(format!("unexpected non-ELF relocation in {sec_name}"));
        };
        let addend = reloc.addend();
        let site_off = sec_off
            .checked_add(offset as usize)
            .ok_or_else(|| "relocation offset overflow".to_owned())?;
        let site_va = ctx.slab_base + site_off;
        let (mut target_addr, is_dw_ref) = ctx.resolve_target(reloc.target())?;
        if is_dw_ref {
            target_addr = got.get_or_insert(ctx.slab_base, slab_mem, target_addr)?;
        }

        match r_type {
            elf::R_X86_64_TLSGD
            | elf::R_X86_64_TLSLD
            | elf::R_X86_64_DTPOFF32
            | elf::R_X86_64_GOTTPOFF
            | elf::R_X86_64_TPOFF32
            | elf::R_X86_64_TPOFF64
            | elf::R_X86_64_DTPMOD64
            | elf::R_X86_64_DTPOFF64 => {
                return Err(format!("unsupported ELF x86-64 TLS relocation in {sec_name}"));
            }
            elf::R_X86_64_64 => {
                let val = (target_addr as i128 + addend as i128) as u64;
                slab_mem[site_off..site_off + 8].copy_from_slice(&val.to_le_bytes());
            }
            elf::R_X86_64_PC64 => {
                let val = (target_addr as i128 + addend as i128 - site_va as i128) as i64;
                slab_mem[site_off..site_off + 8].copy_from_slice(&val.to_le_bytes());
            }
            elf::R_X86_64_32 => {
                let val = u32::try_from(target_addr as i128 + addend as i128)
                    .map_err(|_| format!("R_X86_64_32 overflow at {sec_name}+{offset:#x}"))?;
                slab_mem[site_off..site_off + 4].copy_from_slice(&val.to_le_bytes());
            }
            elf::R_X86_64_32S => {
                let val = i32::try_from(target_addr as i128 + addend as i128)
                    .map_err(|_| format!("R_X86_64_32S overflow at {sec_name}+{offset:#x}"))?;
                slab_mem[site_off..site_off + 4].copy_from_slice(&val.to_le_bytes());
            }
            elf::R_X86_64_PLT32 | elf::R_X86_64_PC32 => {
                let delta = (target_addr as i128) + (addend as i128) - (site_va as i128);
                let disp = if let Ok(d) = i32::try_from(delta) {
                    d
                } else if r_type == elf::R_X86_64_PLT32 || is_x86_call_or_jmp(slab_mem, site_off) {
                    // Out of ±2 GiB range: route through a slab-local 14-byte absolute veneer.
                    let veneer_va = veneers.get_or_insert(ctx.slab_base, slab_mem, target_addr)?;
                    let vdelta = (veneer_va as i128) + (addend as i128) - (site_va as i128);
                    i32::try_from(vdelta)
                        .map_err(|_| format!("x86-64 veneer displacement overflow ({vdelta:#x})"))?
                } else {
                    return Err(format!(
                        "R_X86_64_PC32 out of ±2 GiB range for non-call at {sec_name}+{offset:#x}"
                    ));
                };
                slab_mem[site_off..site_off + 4].copy_from_slice(&disp.to_le_bytes());
            }
            elf::R_X86_64_GOTPCREL | elf::R_X86_64_GOTPCRELX | elf::R_X86_64_REX_GOTPCRELX => {
                let got_va = got.get_or_insert(ctx.slab_base, slab_mem, target_addr)?;
                let delta = (got_va as i128) + (addend as i128) - (site_va as i128);
                let disp = i32::try_from(delta)
                    .map_err(|_| format!("GOTPCREL displacement overflow ({delta:#x})"))?;
                slab_mem[site_off..site_off + 4].copy_from_slice(&disp.to_le_bytes());
            }
            other => {
                return Err(format!(
                    "unsupported ELF x86-64 relocation {other} at {sec_name}+{offset:#x}"
                ));
            }
        }
    }
    Ok(())
}

fn apply_elf_arm64(
    ctx: &RelocCtx<'_>,
    sec_name: &str,
    sec_off: usize,
    relocs: &[(u64, object::Relocation)],
    slab_mem: &mut [u8],
    got: &mut GotPool,
    veneers: &mut VeneerPool,
) -> Result<(), String> {
    for &(offset, ref reloc) in relocs {
        let RelocationFlags::Elf { r_type } = reloc.flags() else {
            return Err(format!("unexpected non-ELF relocation in {sec_name}"));
        };
        let addend = reloc.addend();
        let site_off = sec_off
            .checked_add(offset as usize)
            .ok_or_else(|| "relocation offset overflow".to_owned())?;
        let site_va = ctx.slab_base + site_off;
        let (mut target_addr, is_dw_ref) = ctx.resolve_target(reloc.target())?;
        if is_dw_ref {
            target_addr = got.get_or_insert(ctx.slab_base, slab_mem, target_addr)?;
        }

        match r_type {
            elf::R_AARCH64_ABS64 => {
                let val = (target_addr as i128 + addend as i128) as u64;
                slab_mem[site_off..site_off + 8].copy_from_slice(&val.to_le_bytes());
            }
            elf::R_AARCH64_PREL32 => {
                let delta = (target_addr as i128) + (addend as i128) - (site_va as i128);
                let disp = i32::try_from(delta)
                    .map_err(|_| format!("R_AARCH64_PREL32 overflow at {sec_name}+{offset:#x}"))?;
                slab_mem[site_off..site_off + 4].copy_from_slice(&disp.to_le_bytes());
            }
            elf::R_AARCH64_PREL64 => {
                let delta = (target_addr as i128) + (addend as i128) - (site_va as i128);
                slab_mem[site_off..site_off + 8].copy_from_slice(&(delta as i64).to_le_bytes());
            }
            elf::R_AARCH64_CALL26 | elf::R_AARCH64_JUMP26 => {
                let full_target = (target_addr as i128 + addend as i128) as usize;
                let dest = if arm64_branch26_in_range(site_va, full_target) {
                    full_target
                } else {
                    veneers.get_or_insert(ctx.slab_base, slab_mem, full_target)?
                };
                patch_arm64_branch26(slab_mem, site_off, site_va, dest)?;
            }
            elf::R_AARCH64_ADR_PREL_PG_HI21 => {
                let full_target = (target_addr as i128 + addend as i128) as usize;
                patch_arm64_adrp(slab_mem, site_off, site_va, full_target)?;
            }
            elf::R_AARCH64_ADD_ABS_LO12_NC
            | elf::R_AARCH64_LDST8_ABS_LO12_NC
            | elf::R_AARCH64_LDST16_ABS_LO12_NC
            | elf::R_AARCH64_LDST32_ABS_LO12_NC
            | elf::R_AARCH64_LDST64_ABS_LO12_NC
            | elf::R_AARCH64_LDST128_ABS_LO12_NC => {
                let full_target = (target_addr as i128 + addend as i128) as usize;
                patch_arm64_pageoff12(slab_mem, site_off, full_target)?;
            }
            elf::R_AARCH64_ADR_GOT_PAGE => {
                let got_va = got.get_or_insert(ctx.slab_base, slab_mem, target_addr)?;
                patch_arm64_adrp(slab_mem, site_off, site_va, got_va)?;
            }
            elf::R_AARCH64_LD64_GOT_LO12_NC => {
                let got_va = got.get_or_insert(ctx.slab_base, slab_mem, target_addr)?;
                patch_arm64_pageoff12(slab_mem, site_off, got_va)?;
            }
            other => {
                return Err(format!(
                    "unsupported ELF AArch64 relocation {other} at {sec_name}+{offset:#x}"
                ));
            }
        }
    }
    Ok(())
}

fn is_x86_call_or_jmp(slab_mem: &[u8], site_off: usize) -> bool {
    site_off >= 1 && matches!(slab_mem[site_off - 1], 0xE8 | 0xE9)
}

pub(super) fn arm64_branch26_in_range(from_va: usize, to_va: usize) -> bool {
    if (to_va & 3) != 0 {
        return false;
    }
    let delta = (to_va as i128 - from_va as i128) >> 2;
    (-(1i128 << 25)..(1i128 << 25)).contains(&delta)
}

fn patch_arm64_branch26(
    slab_mem: &mut [u8],
    site_off: usize,
    site_va: usize,
    target_va: usize,
) -> Result<(), String> {
    if !arm64_branch26_in_range(site_va, target_va) {
        return Err(format!(
            "ARM64 branch26 target {target_va:#x} out of ±128 MiB from {site_va:#x}"
        ));
    }
    let delta_words = ((target_va as i128 - site_va as i128) >> 2) as u32;
    let insn = u32::from_le_bytes(slab_mem[site_off..site_off + 4].try_into().unwrap());
    let patched = (insn & 0xFC00_0000) | (delta_words & 0x03FF_FFFF);
    slab_mem[site_off..site_off + 4].copy_from_slice(&patched.to_le_bytes());
    Ok(())
}

fn patch_arm64_adrp(
    slab_mem: &mut [u8],
    site_off: usize,
    site_va: usize,
    target_va: usize,
) -> Result<(), String> {
    let target_page = (target_va & !0xFFF) as i128;
    let pc_page = (site_va & !0xFFF) as i128;
    let page_delta = (target_page - pc_page) >> 12;
    if !(-(1i128 << 20)..(1i128 << 20)).contains(&page_delta) {
        return Err(format!(
            "ARM64 ADRP target {target_va:#x} out of ±4 GiB from {site_va:#x}"
        ));
    }
    let imm = (page_delta as u32) & 0x001F_FFFF;
    let immlo = (imm & 3) << 29;
    let immhi = ((imm >> 2) & 0x7_FFFF) << 5;
    let insn = u32::from_le_bytes(slab_mem[site_off..site_off + 4].try_into().unwrap());
    let patched = (insn & 0x9F00_001F) | immlo | immhi;
    slab_mem[site_off..site_off + 4].copy_from_slice(&patched.to_le_bytes());
    Ok(())
}

fn patch_arm64_pageoff12(
    slab_mem: &mut [u8],
    site_off: usize,
    target_va: usize,
) -> Result<(), String> {
    let insn = u32::from_le_bytes(slab_mem[site_off..site_off + 4].try_into().unwrap());
    let page_off = (target_va & 0xFFF) as u32;
    // Detect LDR/STR unsigned-offset (bits[29:27] == 0b111 && bits[25:24] == 0b01) vs ADD.
    let is_ldst = ((insn >> 27) & 0b111) == 0b111 && ((insn >> 24) & 0b11) == 0b01;
    let shift = if is_ldst {
        let size = (insn >> 30) & 0b11;
        let is_simd = ((insn >> 26) & 1) == 1;
        let opc_hi = (insn >> 23) & 1;
        if is_simd && size == 0 && opc_hi == 1 {
            4u32 // 128-bit Q-register load/store
        } else {
            size
        }
    } else {
        0u32
    };
    if (page_off & ((1u32 << shift) - 1)) != 0 {
        return Err(format!(
            "ARM64 pageoff12 target {target_va:#x} misaligned for shift {shift}"
        ));
    }
    let scaled = (page_off >> shift) & 0xFFF;
    let patched = (insn & !(0xFFF << 10)) | (scaled << 10);
    slab_mem[site_off..site_off + 4].copy_from_slice(&patched.to_le_bytes());
    Ok(())
}

/// Helper to normalize symbol lookup keys across object formats.
#[allow(dead_code)]
pub(super) fn normalized_defined_name(raw: &str, fmt: BinaryFormat) -> String {
    normalize_symbol(raw, fmt)
}
