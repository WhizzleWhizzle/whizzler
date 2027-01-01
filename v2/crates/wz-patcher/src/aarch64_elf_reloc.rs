//! Linux ELF64 AArch64 (`EM_AARCH64`) low-level relocation, trampoline, `.plt`,
//! and Variant I TLS helpers supporting [`crate::aarch64_elf`].

use std::fs;
use std::path::Path;

use object::{SectionIndex, elf};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::PatchError;
use crate::x86_64_elf::{
    ELF64_RELA_SIZE, ELF64_SYM_SIZE, Elf64Info, ElfPhdr, ElfShdr, ElfTextSlot, align_up_u64,
    align_up_usize, cstr_at, read_le_u16, read_le_u32, read_le_u64,
};
#[cfg(unix)]
use crate::x86_64_elf_ext::PieRelaPatchPlan;
use crate::x86_64_elf_ext::{find_symtab_shndx_table, resolve_sym_shndx};

/// Read-only `mmap` (Unix) or owned `Vec<u8>` backing for `patch_elf_aarch64_into`,
/// avoiding a full 500+ MiB heap read/copy when patching prepared ELF binaries into a
/// separate destination file.
pub(crate) enum ElfBinarySource {
    Owned(Vec<u8>),
    #[cfg(unix)]
    Mmap(crate::arm64_macho::MmapRo),
}

impl ElfBinarySource {
    pub(crate) fn open(src: &Path, prefer_mmap: bool) -> Result<Self, PatchError> {
        #[cfg(unix)]
        if prefer_mmap
            && let Ok(m) = crate::arm64_macho::MmapRo::open(src)
        {
            return Ok(Self::Mmap(m));
        }
        #[cfg(not(unix))]
        let _ = prefer_mmap;
        fs::read(src)
            .map(Self::Owned)
            .map_err(|e| PatchError::io(format!("read {}", src.display()), e))
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
            #[cfg(unix)]
            Self::Mmap(m) => m.as_slice(),
        }
    }

    pub(crate) fn make_owned(&mut self) -> &mut Vec<u8> {
        if !matches!(self, Self::Owned(_)) {
            let v = self.as_slice().to_vec();
            *self = Self::Owned(v);
        }
        match self {
            Self::Owned(v) => v,
            #[cfg(unix)]
            Self::Mmap(_) => unreachable!(),
        }
    }
}

/// Copy `src_binary` -> `dst_binary` via kernel `FICLONE` / `copy_file_range` (`fs::copy`)
/// and `pwrite` only the modified ELF slices so large binaries avoid userspace bounce I/O.
#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_aarch64_elf_pwrite(
    src_binary: &Path,
    dst_binary: &Path,
    in_place_patches: &[(usize, usize, &[u8])],
    patch_seg_write: Option<(usize, &[u8])>,
    data_seg_write: Option<(usize, &[u8])>,
    pie_rela_commit: Option<(&PieRelaPatchPlan, u64)>,
    eh_hdr_phdr_update: Option<(u64, usize, u64, u64, u64)>,
    eh_trailer_write: Option<(usize, &[u8])>,
    trampolines: &[(usize, &[u8])],
) -> Result<(), PatchError> {
    use std::os::unix::fs::FileExt;
    if let Some(parent) = dst_binary.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::remove_file(dst_binary);
    fs::copy(src_binary, dst_binary).map_err(|e| {
        PatchError::io(
            format!("copy {} -> {}", src_binary.display(), dst_binary.display()),
            e,
        )
    })?;
    let res = (|| -> std::io::Result<()> {
        let out = fs::OpenOptions::new().read(true).write(true).open(dst_binary)?;
        for &(fileoff, slot_size, bytes) in in_place_patches {
            out.write_all_at(bytes, fileoff as u64)?;
            let tail_start = fileoff + bytes.len();
            let tail_end = fileoff + slot_size;
            if tail_start < tail_end {
                let mut pad = vec![0u8; tail_end - tail_start];
                fill_arm64_word(&mut pad, ARM64_NOP);
                out.write_all_at(&pad, tail_start as u64)?;
            }
        }
        if let Some((off, seg_bytes)) = patch_seg_write {
            out.write_all_at(seg_bytes, off as u64)?;
        }
        if let Some((off, seg_bytes)) = data_seg_write {
            out.write_all_at(seg_bytes, off as u64)?;
        }
        if let Some((plan, new_rela_vaddr)) = pie_rela_commit {
            out.write_all_at(&new_rela_vaddr.to_le_bytes(), plan.dt_rela_val_off as u64)?;
            out.write_all_at(
                &(plan.rela_bytes.len() as u64).to_le_bytes(),
                plan.dt_relasz_val_off as u64,
            )?;
            if let Some(count_off) = plan.dt_relacount_val_off {
                out.write_all_at(&plan.total_relacount.to_le_bytes(), count_off as u64)?;
            }
        }
        if let Some((e_phoff, phdr_idx, foff, vaddr, sz)) = eh_hdr_phdr_update {
            let off = (e_phoff as usize) + phdr_idx * crate::x86_64_elf::ELF64_PHDR_SIZE;
            let mut ph = [0u8; 48];
            ph[0..8].copy_from_slice(&foff.to_le_bytes());
            ph[8..16].copy_from_slice(&vaddr.to_le_bytes());
            ph[16..24].copy_from_slice(&vaddr.to_le_bytes());
            ph[24..32].copy_from_slice(&sz.to_le_bytes());
            ph[32..40].copy_from_slice(&sz.to_le_bytes());
            ph[40..48].copy_from_slice(&4u64.to_le_bytes());
            out.write_all_at(&ph, (off + 8) as u64)?;
        }
        if let Some((off, trailer)) = eh_trailer_write {
            out.write_all_at(trailer, off as u64)?;
        }
        for &(off, tramp) in trampolines {
            out.write_all_at(tramp, off as u64)?;
        }
        Ok(())
    })();
    if let Err(e) = res {
        let _ = fs::remove_file(dst_binary);
        return Err(PatchError::io(format!("pwrite {}", dst_binary.display()), e));
    }
    Ok(())
}

/// AArch64 `NOP` instruction (`0xD503_201F`).
pub(crate) const ARM64_NOP: u32 = 0xD503_201F;
/// AArch64 `BRK #0` trap instruction (`0xD420_0000`), used as executable slack fill.
pub(crate) const ARM64_BRK0: u32 = 0xD420_0000;
const ARM64_BTI_C: u32 = 0xD503_245F;
const PT_TLS: u32 = 7;
/// AArch64 ELF Variant I Thread Control Block size (`2 * sizeof(void*)`).
const AARCH64_TCB_SIZE: u64 = 16;

/// Returns `true` if `name` is an ELF for ARM64 mapping symbol (`$x`, `$d`,
/// `$x.*`, `$d.*`) emitted by assemblers/linkers to delimit code vs literal
/// pools inside `.text`. Mapping symbols must not count as function aliases or
/// truncate function slot bounds.
pub(crate) fn is_aarch64_mapping_symbol(name: &str) -> bool {
    name == "$x" || name == "$d" || name.starts_with("$x.") || name.starts_with("$d.")
}

/// Parse an ELF64 AArch64 (`EM_AARCH64`) binary's full headers, `.plt`/`.got`,
/// and `.symtab`/`.dynsym` (with `SHT_SYMTAB_SHNDX` / `SHN_XINDEX`), skipping
/// AArch64 `$x`/`$d` mapping symbols so they never alias real functions or
/// truncate `.text` slot sizes.
pub(crate) fn parse_aarch64_elf_info(buf: &[u8]) -> Result<Elf64Info, String> {
    let mut info = Elf64Info::parse_headers_and_plt_got(buf, false)?;
    if info.e_machine != elf::EM_AARCH64 {
        return Err(format!(
            "not AArch64 ELF (e_machine={}, expected {})",
            info.e_machine,
            elf::EM_AARCH64
        ));
    }

    let text = info.text_section();
    let text_vaddr = text.sh_addr;
    let text_end = text.sh_addr.saturating_add(text.sh_size);
    let text_fileoff = text.sh_offset as usize;
    let text_shndx = info.text_shndx;

    let mut sym_addrs: FxHashMap<String, (u64, u64)> = FxHashMap::default();
    let mut ambiguous_syms: FxHashSet<String> = FxHashSet::default();
    let mut text_defs: Vec<(String, u64, u64)> = Vec::new();
    let mut seen_text_pairs: FxHashSet<(String, u64)> = FxHashSet::default();

    for sym_sh_type in [elf::SHT_SYMTAB, elf::SHT_DYNSYM] {
        for (sh_idx, sh) in info.shdrs.iter().enumerate() {
            if sh.sh_type != sym_sh_type {
                continue;
            }
            let str_idx = sh.sh_link as usize;
            if str_idx >= info.shdrs.len() {
                continue;
            }
            let shndx_table = find_symtab_shndx_table(buf, &info.shdrs, sh_idx)?;
            let str_sh = &info.shdrs[str_idx];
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
                if name.is_empty() || is_aarch64_mapping_symbol(name) {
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

    info.sym_addrs = sym_addrs;
    info.ambiguous_syms = ambiguous_syms;
    info.text_slots = text_slots;
    Ok(info)
}

// ---------------------------------------------------------------------------
// Multi-Page-Size & Instruction Fill Helpers
// ---------------------------------------------------------------------------

/// Derive the ELF64 binary's segment alignment page size from the maximum
/// `p_align` across `PT_LOAD` segments (clamped to valid power-of-two `>= 4096`,
/// supporting 4 KiB, 16 KiB, and 64 KiB AArch64 Linux kernels).
pub(crate) fn elf_segment_page_size(phdrs: &[ElfPhdr]) -> Result<u64, String> {
    let mut max_align = 4096u64;
    for p in phdrs.iter().filter(|p| p.p_type == elf::PT_LOAD) {
        if p.p_align > 1 && !p.p_align.is_power_of_two() {
            return Err(format!(
                "invalid non-power-of-two PT_LOAD p_align {}",
                p.p_align
            ));
        }
        if p.p_align > max_align {
            max_align = p.p_align;
        }
    }
    if max_align > 64 * 1024 * 1024 {
        return Err(format!("unsupported PT_LOAD p_align {max_align:#x}"));
    }
    Ok(max_align)
}

/// Fill `slice` with repeating little-endian 32-bit AArch64 instruction words.
pub(crate) fn fill_arm64_word(slice: &mut [u8], word: u32) {
    let pattern = word.to_le_bytes();
    let (chunks, rem) = slice.as_chunks_mut::<4>();
    for c in chunks {
        *c = pattern;
    }
    if !rem.is_empty() {
        rem.fill(0);
    }
}

/// Resize `buf` up to `new_len`, padding newly added bytes with repeating
/// little-endian 32-bit AArch64 instruction words (`word`).
pub(crate) fn resize_with_arm64_word(buf: &mut Vec<u8>, new_len: usize, word: u32) {
    if new_len <= buf.len() {
        buf.truncate(new_len);
        return;
    }
    let old_len = buf.len();
    buf.resize(new_len, 0);
    fill_arm64_word(&mut buf[old_len..new_len], word);
}

// ---------------------------------------------------------------------------
// AArch64 `.plt` / `.plt.sec` / `.plt.got` Stub Parser
// ---------------------------------------------------------------------------

/// Parse AArch64 ELF `.plt` / `.plt.sec` / `.plt.got` stubs (handling 32-byte
/// PLT0 headers, variable `sh_entsize`, optional `BTI c` landing pads, and
/// both `ADRP+LDR+ADD+BR` and `ADRP+LDR+BR` forms) and map dynamic symbol names
/// to their verified PLT stub virtual addresses.
pub(crate) fn parse_aarch64_plt_stubs(
    buf: &[u8],
    shdrs: &[ElfShdr],
    jump_slots: &[(String, u64)],
    got_addrs: &FxHashMap<String, u64>,
    plt_addrs: &mut FxHashMap<String, u64>,
) -> Result<(), String> {
    let mut got_to_name: FxHashMap<u64, &str> = FxHashMap::default();
    for (name, got) in jump_slots {
        got_to_name.entry(*got).or_insert(name.as_str());
    }
    for (name, &got) in got_addrs {
        got_to_name.entry(got).or_insert(name.as_str());
    }
    if got_to_name.is_empty() {
        return Ok(());
    }

    for plt_name in [".plt.sec", ".plt", ".plt.got"] {
        let Some(plt_sh) = shdrs.iter().find(|s| s.name == plt_name) else {
            continue;
        };
        let off = plt_sh.sh_offset as usize;
        let sz = plt_sh.sh_size as usize;
        if off.saturating_add(sz) > buf.len() {
            continue;
        }
        if plt_sh.sh_entsize != 0 {
            let s = usize::try_from(plt_sh.sh_entsize)
                .map_err(|_| format!("{plt_name} sh_entsize overflows usize"))?;
            if !s.is_multiple_of(4) || !(4..=256).contains(&s) {
                return Err(format!("invalid AArch64 {plt_name} sh_entsize {s}"));
            }
        }
        let slice = &buf[off..off + sz];
        let mut cur = 0usize;
        while cur + 12 <= slice.len() {
            let i0 = u32::from_le_bytes(slice[cur..cur + 4].try_into().unwrap());
            // Match `ADRP X16/X17, #page_delta`: op=1, bits[28:24]=10000, Rd in {16, 17}.
            if (i0 & 0x9F00_001E) == 0x9000_0010 {
                let rd = i0 & 0x1F;
                let i1 = u32::from_le_bytes(slice[cur + 4..cur + 8].try_into().unwrap());
                // Match 64-bit unsigned-offset `LDR Xt, [Xn, #imm12*8]` with Xn == rd, Xt in {16, 17}.
                let is_ldr_x = (i1 & 0xFFC0_0000) == 0xF940_0000
                    && ((i1 >> 5) & 0x1F) == rd
                    && matches!(i1 & 0x1F, 16 | 17);
                if is_ldr_x {
                    let rt = i1 & 0x1F;
                    let expected_br = 0xD61F_0000u32 | (rt << 5);
                    let i2 = u32::from_le_bytes(slice[cur + 8..cur + 12].try_into().unwrap());
                    let is_add_br = cur + 16 <= slice.len()
                        && (i2 & 0xFFC0_03FF) == (0x9100_0000 | (rd << 5) | rd)
                        && u32::from_le_bytes(slice[cur + 12..cur + 16].try_into().unwrap())
                            == expected_br;
                    if i2 == expected_br || is_add_br {
                        let adrp_vaddr = plt_sh.sh_addr + cur as u64;
                        let imm21 = (((i0 >> 5) & 0x7_FFFF) << 2) | ((i0 >> 29) & 0x3);
                        let page_delta = (((imm21 as i32) << 11) >> 11) as i128;
                        let target_page = ((adrp_vaddr & !0xFFF) as i128) + (page_delta << 12);
                        let ldr_off = (((i1 >> 10) & 0xFFF) as i128) * 8;
                        if let Ok(target_got) = u64::try_from(target_page + ldr_off)
                            && let Some(&sym_name) = got_to_name.get(&target_got)
                        {
                            let stub_off = if cur >= 4
                                && u32::from_le_bytes(slice[cur - 4..cur].try_into().unwrap())
                                    == ARM64_BTI_C
                            {
                                cur - 4
                            } else {
                                cur
                            };
                            plt_addrs
                                .entry(sym_name.to_string())
                                .or_insert(plt_sh.sh_addr + stub_off as u64);
                        }
                    }
                }
            }
            cur += 4;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// AArch64 Trampoline Encoders (Near 4B `B`, 12B `ADRP+LDR+BR`, 16B Literal)
// ---------------------------------------------------------------------------

pub(crate) fn encode_adrp_insn(rd: u32, pc_vaddr: u64, target_vaddr: u64) -> Result<u32, String> {
    let target_page = (target_vaddr & !0xFFF) as i128;
    let pc_page = (pc_vaddr & !0xFFF) as i128;
    let page_delta = (target_page - pc_page) >> 12;
    if !(-(1i128 << 20)..(1i128 << 20)).contains(&page_delta) {
        return Err(format!(
            "ADRP page delta out of ±4 GiB range ({page_delta} pages) from {pc_vaddr:#x} to {target_vaddr:#x}"
        ));
    }
    let imm21 = (page_delta as u32) & 0x001F_FFFF;
    let immlo = (imm21 & 3) << 29;
    let immhi = ((imm21 >> 2) & 0x7_FFFF) << 5;
    Ok(0x9000_0000 | immlo | immhi | (rd & 0x1F))
}

/// Encode a 4-byte AArch64 near unconditional branch (`B imm26`) for targets
/// within `±128 MiB` on a 4-byte boundary.
pub fn encode_aarch64_near_trampoline(from_vaddr: u64, to_vaddr: u64) -> Result<[u8; 4], String> {
    let delta = (to_vaddr as i128) - (from_vaddr as i128);
    if (delta & 3) != 0 {
        return Err(format!(
            "unaligned AArch64 branch target {to_vaddr:#x} from {from_vaddr:#x}"
        ));
    }
    if !(-(1i128 << 27)..(1i128 << 27)).contains(&delta) {
        return Err(format!(
            "AArch64 B imm26 displacement {delta} exceeds ±128 MiB"
        ));
    }
    let imm26 = ((delta >> 2) as u32) & 0x03FF_FFFF;
    Ok((0x1400_0000u32 | imm26).to_le_bytes())
}

/// Encode a 16-byte non-PIE AArch64 literal-pool indirect jump:
/// `LDR X16, #8` (`0x5800_0050`), `BR X16` (`0xD61F_0200`), `.quad to_vaddr`.
pub fn encode_aarch64_wide_literal_trampoline(to_vaddr: u64) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&0x5800_0050u32.to_le_bytes()); // LDR X16, #8
    out[4..8].copy_from_slice(&0xD61F_0200u32.to_le_bytes()); // BR X16
    out[8..16].copy_from_slice(&to_vaddr.to_le_bytes());
    out
}

/// Encode a 12-byte pure-`.text` AArch64 indirect jump via an 8-byte aligned
/// pointer slot (`slot_vaddr`) within `±4 GiB`:
/// `ADRP X16, slot; LDR X16, [X16, #:lo12:slot]; BR X16`.
pub fn encode_aarch64_indirect_slot_trampoline(
    from_vaddr: u64,
    slot_vaddr: u64,
) -> Result<[u8; 12], String> {
    if (slot_vaddr & 7) != 0 {
        return Err(format!(
            "AArch64 indirect trampoline pointer slot {slot_vaddr:#x} is not 8-byte aligned"
        ));
    }
    let adrp_x16 = encode_adrp_insn(16, from_vaddr, slot_vaddr)?;
    let imm12 = ((slot_vaddr & 0xFFF) >> 3) as u32;
    let ldr_x16 = 0xF940_0210u32 | (imm12 << 10); // LDR X16, [X16, #:lo12:slot]
    let br_x16 = 0xD61F_0200u32; // BR X16
    let mut out = [0u8; 12];
    out[0..4].copy_from_slice(&adrp_x16.to_le_bytes());
    out[4..8].copy_from_slice(&ldr_x16.to_le_bytes());
    out[8..12].copy_from_slice(&br_x16.to_le_bytes());
    Ok(out)
}

/// Encode a 12-byte PC-relative AArch64 jump (`ADRP X16, target; ADD X16, X16, #:lo12:target; BR X16`)
/// reaching any 4-byte-aligned target within `±4 GiB` without relocations.
pub(crate) fn encode_aarch64_pc_rel_trampoline(
    from_vaddr: u64,
    to_vaddr: u64,
) -> Result<[u8; 12], String> {
    if (to_vaddr & 3) != 0 {
        return Err(format!(
            "unaligned AArch64 PC-relative jump target {to_vaddr:#x}"
        ));
    }
    let adrp_x16 = encode_adrp_insn(16, from_vaddr, to_vaddr)?;
    let page_off = (to_vaddr & 0xFFF) as u32;
    let add_x16 = 0x9100_0210u32 | (page_off << 10);
    let br_x16 = 0xD61F_0200u32;
    let mut out = [0u8; 12];
    out[0..4].copy_from_slice(&adrp_x16.to_le_bytes());
    out[4..8].copy_from_slice(&add_x16.to_le_bytes());
    out[8..12].copy_from_slice(&br_x16.to_le_bytes());
    Ok(out)
}

/// Encode an AArch64 ELF entry trampoline at `old_vaddr` targeting `new_vaddr`:
/// - Near (`!wide_mode` and `|delta| < 128 MiB`, `slot_size >= 4`): 4-byte `B imm26`.
/// - Wide (`wide_mode` or `|delta| >= 128 MiB`):
///   1. Preferred (both PIE and non-PIE, keeps `.text` pure/immutable): 12-byte
///      `ADRP X16, slot; LDR X16, [X16, #:lo12:slot]; BR X16` targeting a fresh
///      8-byte slot in `.wz.data` (with `R_AARCH64_RELATIVE` emitted on PIE).
///   2. Non-PIE fallback (`slot_size >= 16`): 16-byte `LDR X16, #8; BR X16; .quad target`.
///   3. Direct PC-relative fallback (`slot_size >= 12`, `|delta| < 4 GiB`):
///      12-byte `ADRP X16, target; ADD X16, X16, #:lo12:target; BR X16`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_aarch64_elf_trampoline_for_patch(
    old_vaddr: u64,
    new_vaddr: u64,
    old_slot_size: usize,
    is_pie: bool,
    wide_mode: bool,
    wz_data: Option<(u64, usize)>,
    data_buf: &mut Vec<u8>,
    pie_relatives: &mut Vec<(u64, u64)>,
) -> Result<Vec<u8>, String> {
    if old_slot_size < 4 {
        return Err(format!(
            "function slot too small ({old_slot_size}B) for AArch64 trampoline"
        ));
    }
    if (old_vaddr & 3) != 0 || (new_vaddr & 3) != 0 {
        return Err(format!(
            "unaligned AArch64 trampoline endpoints ({old_vaddr:#x} -> {new_vaddr:#x})"
        ));
    }
    if !wide_mode && let Ok(near) = encode_aarch64_near_trampoline(old_vaddr, new_vaddr) {
        return Ok(near.to_vec());
    }

    // Wide path 1: 12-byte `ADRP + LDR + BR` through a `.wz.data` 8-byte slot (PIE & non-PIE).
    if old_slot_size >= 12
        && let Some((wz_data_vaddr, wz_data_cap)) = wz_data
    {
        let slot_off = align_up_usize(data_buf.len(), 8);
        if slot_off
            .checked_add(8)
            .is_some_and(|end| end <= wz_data_cap)
        {
            let slot_vaddr = wz_data_vaddr + slot_off as u64;
            if let Ok(stub) = encode_aarch64_indirect_slot_trampoline(old_vaddr, slot_vaddr) {
                data_buf.resize(slot_off, 0);
                data_buf.extend_from_slice(&new_vaddr.to_le_bytes());
                if is_pie {
                    pie_relatives.push((slot_vaddr, new_vaddr));
                }
                return Ok(stub.to_vec());
            }
        }
    }

    // Wide path 2: Non-PIE 16-byte literal pool (`LDR X16, #8; BR X16; .quad target`).
    if !is_pie && old_slot_size >= 16 {
        return Ok(encode_aarch64_wide_literal_trampoline(new_vaddr).to_vec());
    }

    // Wide path 3: Direct 12-byte PC-relative (`ADRP + ADD + BR`, ±4 GiB, ASLR-safe).
    if old_slot_size >= 12
        && let Ok(stub) = encode_aarch64_pc_rel_trampoline(old_vaddr, new_vaddr)
    {
        return Ok(stub.to_vec());
    }

    Err(format!(
        "function slot too small ({old_slot_size}B) for AArch64 wide trampoline from {old_vaddr:#x} to {new_vaddr:#x}"
    ))
}

// ---------------------------------------------------------------------------
// AArch64 ELF Variant I TLS Metadata & Relocation Resolution
// ---------------------------------------------------------------------------

/// Returns `true` if `r_type` is a supported AArch64 ELF TLS relocation.
pub(crate) fn is_aarch64_elf_tls_reloc(r_type: u32) -> bool {
    matches!(
        r_type,
        elf::R_AARCH64_TLSLE_ADD_TPREL_HI12
            | elf::R_AARCH64_TLSLE_ADD_TPREL_LO12
            | elf::R_AARCH64_TLSLE_ADD_TPREL_LO12_NC
            | elf::R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21
            | elf::R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC
            | elf::R_AARCH64_TLSDESC_ADR_PAGE21
            | elf::R_AARCH64_TLSDESC_LD64_LO12
            | elf::R_AARCH64_TLSDESC_ADD_LO12
            | elf::R_AARCH64_TLSDESC_CALL
    )
}

/// Parsed base AArch64 ELF `PT_TLS` (Variant I), `STT_TLS`, and dynamic TLS GOT metadata.
#[derive(Debug, Default)]
pub(crate) struct AArch64ElfTlsInfo {
    /// Variant I static TLS block offset from `TPIDR_EL0` (`align_up(16, p_align)` when
    /// `p_vaddr % p_align == 0`, honoring TCB size = 16 bytes).
    pub(crate) tls_block_offset: Option<u64>,
    /// Defined base `STT_TLS` symbol name -> byte offset within `PT_TLS`.
    pub(crate) tls_sym_offsets: FxHashMap<String, u64>,
    /// `STT_TLS` symbol names appearing at multiple distinct offsets (fail closed).
    pub(crate) ambiguous_tls_syms: FxHashSet<String>,
    /// Existing base `.rela.dyn` `R_AARCH64_TLS_TPREL` GOT slot by symbol name.
    pub(crate) gottpoff_slots: FxHashMap<String, u64>,
    /// Existing base `.rela.dyn` unnamed `R_AARCH64_TLS_TPREL` GOT slot by `r_addend`.
    pub(crate) gottpoff_by_tpoff: FxHashMap<i64, u64>,
    /// Existing base `.rela.dyn` `R_AARCH64_TLSDESC` GOT descriptor slot by symbol name.
    pub(crate) tlsdesc_slots: FxHashMap<String, u64>,
}

/// Parse Variant I `PT_TLS`, `STT_TLS` symbols, and base TLS GOT relocations
/// (`R_AARCH64_TLS_TPREL`, `R_AARCH64_TLSDESC`) from an AArch64 ELF64 binary.
pub(crate) fn parse_aarch64_elf_tls_info(
    buf: &[u8],
    exe: &Elf64Info,
) -> Result<AArch64ElfTlsInfo, String> {
    let mut info = AArch64ElfTlsInfo::default();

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
        // AArch64 Variant I: TCB is 16 bytes at TP, followed by module 1's TLS block
        // at the smallest offset >= 16 congruent to `p_vaddr (mod p_align)`.
        let rem = pt_tls.p_vaddr & (align - 1);
        let block_off = if AARCH64_TCB_SIZE <= rem {
            rem
        } else {
            rem.checked_add(align_up_u64(AARCH64_TCB_SIZE - rem, align))
                .ok_or_else(|| "PT_TLS Variant I block offset overflow".to_string())?
        };
        info.tls_block_offset = Some(block_off);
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
                elf::R_AARCH64_TLS_TPREL => {
                    if let Some(name) = sym_name.filter(|s| !s.is_empty()) {
                        info.gottpoff_slots
                            .entry(name.to_string())
                            .or_insert(r_offset);
                    } else {
                        info.gottpoff_by_tpoff.entry(r_addend).or_insert(r_offset);
                    }
                }
                elf::R_AARCH64_TLSDESC => {
                    if let Some(name) = sym_name.filter(|s| !s.is_empty()) {
                        info.tlsdesc_slots
                            .entry(name.to_string())
                            .or_insert(r_offset);
                    }
                }
                _ => {}
            }
        }
    }

    Ok(info)
}

fn patch_adrp_at(bytes: &mut [u8], offset: usize, pc_vaddr: u64, target_vaddr: u64) -> Result<(), String> {
    let insn = read_le_u32(bytes, offset)?;
    let rd = insn & 0x1F;
    let encoded = encode_adrp_insn(rd, pc_vaddr, target_vaddr)?;
    let patched = (insn & 0x9F00_001F) | (encoded & !0x9F00_001F);
    bytes[offset..offset + 4].copy_from_slice(&patched.to_le_bytes());
    Ok(())
}

/// Apply an AArch64 ELF64 TLS relocation (`TLSLE`, `TLSIE` with IE->LE relaxation,
/// and `TLSDESC` with GD->LE relaxation to `MOVZ/MOVK x0, #tpoff`).
pub(crate) fn apply_aarch64_elf_tls_reloc(
    bytes: &mut [u8],
    base_vaddr: u64,
    offset: usize,
    r_type: u32,
    sym_name: &str,
    addend: i64,
    tls: &AArch64ElfTlsInfo,
) -> Result<(), String> {
    if offset.checked_add(4).is_none_or(|end| end > bytes.len()) {
        return Err("AArch64 TLS relocation out of bounds".into());
    }
    if !sym_name.is_empty() && tls.ambiguous_tls_syms.contains(sym_name) {
        return Err(format!(
            "ambiguous duplicate base TLS symbol `{sym_name}` (multiple distinct TLS offsets)"
        ));
    }
    let compute_tpoff = || -> Result<u64, String> {
        let block = tls.tls_block_offset.ok_or_else(|| {
            format!("base ELF has no PT_TLS segment for TLS symbol `{sym_name}`")
        })?;
        let sym_off = *tls.tls_sym_offsets.get(sym_name).ok_or_else(|| {
            format!("unresolved base TLS symbol `{sym_name}` (not in base PT_TLS)")
        })?;
        let raw = (block as i128) + (sym_off as i128) + (addend as i128);
        u64::try_from(raw)
            .map_err(|_| format!("AArch64 Variant I tpoff underflow for `{sym_name}`: {raw}"))
    };
    let p = base_vaddr
        .checked_add(offset as u64)
        .ok_or_else(|| "AArch64 TLS relocation vaddr overflow".to_string())?;
    let insn = read_le_u32(bytes, offset)?;

    match r_type {
        elf::R_AARCH64_TLSLE_ADD_TPREL_HI12 => {
            let tpoff = compute_tpoff()?;
            if tpoff > 0x00FF_FFFF {
                return Err(format!(
                    "R_AARCH64_TLSLE_ADD_TPREL_HI12 overflow for `{sym_name}`: {tpoff:#x}"
                ));
            }
            let imm12 = ((tpoff >> 12) & 0xFFF) as u32;
            let patched = (insn & 0xFFC0_03FF) | (imm12 << 10) | 0x0040_0000;
            bytes[offset..offset + 4].copy_from_slice(&patched.to_le_bytes());
            Ok(())
        }
        elf::R_AARCH64_TLSLE_ADD_TPREL_LO12 | elf::R_AARCH64_TLSLE_ADD_TPREL_LO12_NC => {
            let tpoff = compute_tpoff()?;
            if r_type == elf::R_AARCH64_TLSLE_ADD_TPREL_LO12 && tpoff >= 0x1000 {
                return Err(format!(
                    "R_AARCH64_TLSLE_ADD_TPREL_LO12 overflow for `{sym_name}`: {tpoff:#x}"
                ));
            }
            let imm12 = (tpoff & 0xFFF) as u32;
            let patched = (insn & 0xFFC0_03FF) | (imm12 << 10);
            bytes[offset..offset + 4].copy_from_slice(&patched.to_le_bytes());
            Ok(())
        }
        elf::R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21 => {
            let existing_got = tls.gottpoff_slots.get(sym_name).copied().or_else(|| {
                compute_tpoff()
                    .ok()
                    .and_then(|tp| i64::try_from(tp).ok())
                    .and_then(|tp| tls.gottpoff_by_tpoff.get(&tp).copied())
            });
            if let Some(got_vaddr) = existing_got {
                return patch_adrp_at(bytes, offset, p, got_vaddr);
            }
            // IE -> LE relaxation: `ADRP Xd, ...` -> `MOVZ Xd, #hi16(tpoff), lsl #16`
            let tpoff = compute_tpoff()?;
            let tpoff32 = u32::try_from(tpoff).map_err(|_| {
                format!("R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21 tpoff overflow: {tpoff:#x}")
            })?;
            let rd = insn & 0x1F;
            let hi16 = (tpoff32 >> 16) & 0xFFFF;
            let movz = 0xD2A0_0000u32 | (hi16 << 5) | rd;
            bytes[offset..offset + 4].copy_from_slice(&movz.to_le_bytes());
            Ok(())
        }
        elf::R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC => {
            let existing_got = tls.gottpoff_slots.get(sym_name).copied().or_else(|| {
                compute_tpoff()
                    .ok()
                    .and_then(|tp| i64::try_from(tp).ok())
                    .and_then(|tp| tls.gottpoff_by_tpoff.get(&tp).copied())
            });
            if let Some(got_vaddr) = existing_got {
                if (got_vaddr & 7) != 0 {
                    return Err(format!(
                        "misaligned GOTTPREL slot {got_vaddr:#x} for `{sym_name}`"
                    ));
                }
                let imm12 = ((got_vaddr & 0xFFF) >> 3) as u32;
                let patched = (insn & 0xFFC0_03FF) | (imm12 << 10);
                bytes[offset..offset + 4].copy_from_slice(&patched.to_le_bytes());
                return Ok(());
            }
            // IE -> LE relaxation: `LDR Xt, [Xt, #0]` -> `MOVK Xt, #lo16(tpoff)`
            let rn = (insn >> 5) & 0x1F;
            let rt = insn & 0x1F;
            if (insn & 0xFFC0_0000) != 0xF940_0000 || rn != rt {
                return Err(format!(
                    "cannot relax R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC insn {insn:#x} for `{sym_name}`"
                ));
            }
            let tpoff = compute_tpoff()?;
            let tpoff32 = u32::try_from(tpoff).map_err(|_| {
                format!("R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC tpoff overflow: {tpoff:#x}")
            })?;
            let lo16 = tpoff32 & 0xFFFF;
            let movk = 0xF280_0000u32 | (lo16 << 5) | rt;
            bytes[offset..offset + 4].copy_from_slice(&movk.to_le_bytes());
            Ok(())
        }
        elf::R_AARCH64_TLSDESC_ADR_PAGE21 => {
            if let Some(&got_vaddr) = tls.tlsdesc_slots.get(sym_name) {
                return patch_adrp_at(bytes, offset, p, got_vaddr);
            }
            // TLSDESC GD -> LE relaxation: `ADRP` -> `NOP`
            let _ = compute_tpoff()?;
            bytes[offset..offset + 4].copy_from_slice(&ARM64_NOP.to_le_bytes());
            Ok(())
        }
        elf::R_AARCH64_TLSDESC_LD64_LO12 => {
            if let Some(&got_vaddr) = tls.tlsdesc_slots.get(sym_name) {
                if (got_vaddr & 7) != 0 {
                    return Err(format!(
                        "misaligned TLSDESC GOT slot {got_vaddr:#x} for `{sym_name}`"
                    ));
                }
                let imm12 = ((got_vaddr & 0xFFF) >> 3) as u32;
                let patched = (insn & 0xFFC0_03FF) | (imm12 << 10);
                bytes[offset..offset + 4].copy_from_slice(&patched.to_le_bytes());
                return Ok(());
            }
            // TLSDESC GD -> LE relaxation: `LDR` -> `NOP`
            let _ = compute_tpoff()?;
            bytes[offset..offset + 4].copy_from_slice(&ARM64_NOP.to_le_bytes());
            Ok(())
        }
        elf::R_AARCH64_TLSDESC_ADD_LO12 => {
            if let Some(&got_vaddr) = tls.tlsdesc_slots.get(sym_name) {
                let imm12 = (got_vaddr & 0xFFF) as u32;
                let patched = (insn & 0xFFC0_03FF) | (imm12 << 10);
                bytes[offset..offset + 4].copy_from_slice(&patched.to_le_bytes());
                return Ok(());
            }
            // TLSDESC GD -> LE relaxation: `ADD` -> `MOVZ X0, #hi16(tpoff), lsl #16`
            let tpoff = compute_tpoff()?;
            let tpoff32 = u32::try_from(tpoff).map_err(|_| {
                format!("R_AARCH64_TLSDESC_ADD_LO12 tpoff overflow: {tpoff:#x}")
            })?;
            let hi16 = (tpoff32 >> 16) & 0xFFFF;
            let movz_x0 = 0xD2A0_0000u32 | (hi16 << 5);
            bytes[offset..offset + 4].copy_from_slice(&movz_x0.to_le_bytes());
            Ok(())
        }
        elf::R_AARCH64_TLSDESC_CALL => {
            if tls.tlsdesc_slots.contains_key(sym_name) {
                return Ok(()); // Keep `BLR Xn` intact for live base TLSDESC slot.
            }
            // TLSDESC GD -> LE relaxation: `BLR` -> `MOVK X0, #lo16(tpoff)`
            let tpoff = compute_tpoff()?;
            let tpoff32 = u32::try_from(tpoff)
                .map_err(|_| format!("R_AARCH64_TLSDESC_CALL tpoff overflow: {tpoff:#x}"))?;
            let lo16 = tpoff32 & 0xFFFF;
            let movk_x0 = 0xF280_0000u32 | (lo16 << 5);
            bytes[offset..offset + 4].copy_from_slice(&movk_x0.to_le_bytes());
            Ok(())
        }
        other => Err(format!("unsupported AArch64 ELF TLS relocation type {other}")),
    }
}

// ---------------------------------------------------------------------------
// AArch64 ELF64 Relocation Targets, GOT Pool & Applicator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub(crate) enum AArch64RelocTarget {
    Symbol(String),
    LocalSection { sec_idx: SectionIndex, offset: usize },
    LocalText { func_name: String, func_offset: usize },
}

#[derive(Debug, Clone)]
pub(crate) struct AArch64ObjReloc {
    pub(crate) offset: usize,
    pub(crate) r_type: u32,
    pub(crate) target: AArch64RelocTarget,
    pub(crate) addend: i64,
}

/// Optional `.wz.data` GOT slot allocator used when a delta function references
/// a symbol via `ADR_GOT_PAGE`/`LD64_GOT_LO12_NC` that lacks a base GOT slot
/// and cannot be relaxed directly (e.g., `> ±4 GiB` or non-`LDR` access).
pub(crate) struct AArch64GotPool<'a> {
    pub(crate) wz_data_vaddr: u64,
    pub(crate) wz_data_cap: usize,
    pub(crate) data_buf: &'a mut Vec<u8>,
    pub(crate) is_pie: bool,
    pub(crate) pie_relatives: &'a mut Vec<(u64, u64)>,
    pub(crate) slots: FxHashMap<u64, u64>,
}

impl AArch64GotPool<'_> {
    fn get_or_alloc(&mut self, sym_name: &str, target_vaddr: u64) -> Result<u64, String> {
        if let Some(&existing) = self.slots.get(&target_vaddr) {
            return Ok(existing);
        }
        let off = align_up_usize(self.data_buf.len(), 8);
        if off.checked_add(8).is_none_or(|end| end > self.wz_data_cap) {
            return Err(format!(
                "allocated GOT slot for `{sym_name}` exceeds .wz.data slack capacity"
            ));
        }
        self.data_buf.resize(off, 0);
        self.data_buf.extend_from_slice(&target_vaddr.to_le_bytes());
        let slot_vaddr = self.wz_data_vaddr + off as u64;
        if self.is_pie {
            self.pie_relatives.push((slot_vaddr, target_vaddr));
        }
        self.slots.insert(target_vaddr, slot_vaddr);
        Ok(slot_vaddr)
    }
}

/// Optional `.wz.patch` long-branch veneer allocator (`ADRP X16; ADD X16; BR X16`,
/// 12 bytes, ±4 GiB, ASLR/PIE-safe) for `CALL26`/`JUMP26` targets beyond ±128 MiB.
pub(crate) struct AArch64VeneerPool<'a> {
    pub(crate) veneer_base_vaddr: u64,
    pub(crate) max_veneer_bytes: usize,
    pub(crate) buf: &'a mut Vec<u8>,
    pub(crate) entries: FxHashMap<u64, u64>,
}

impl AArch64VeneerPool<'_> {
    fn get_or_alloc(&mut self, target_vaddr: u64) -> Result<u64, String> {
        if let Some(&existing) = self.entries.get(&target_vaddr) {
            return Ok(existing);
        }
        let off = self.buf.len();
        if off
            .checked_add(12)
            .is_none_or(|end| end > self.max_veneer_bytes)
        {
            return Err("AArch64 branch veneer exceeds .wz.patch slack capacity".into());
        }
        let veneer_vaddr = self
            .veneer_base_vaddr
            .checked_add(off as u64)
            .ok_or_else(|| "AArch64 veneer vaddr overflow".to_string())?;
        let stub = encode_aarch64_pc_rel_trampoline(veneer_vaddr, target_vaddr)?;
        self.buf.extend_from_slice(&stub);
        self.entries.insert(target_vaddr, veneer_vaddr);
        Ok(veneer_vaddr)
    }
}

#[derive(Debug, Clone, Copy)]
enum GotStrategy {
    ExistingSlot(u64),
    RelaxDirect(u64),
    AllocSlot(u64),
}

fn resolve_direct_target(
    target: &AArch64RelocTarget,
    r_type: u32,
    exe: &Elf64Info,
    local_sec_addrs: &FxHashMap<SectionIndex, u64>,
    placed_func_addrs: &FxHashMap<String, u64>,
    all_patched_func_vaddrs: &FxHashMap<String, u64>,
    placed_data_addrs: &FxHashMap<String, u64>,
) -> Result<u64, String> {
    match target {
        AArch64RelocTarget::LocalSection { sec_idx, offset } => {
            let base = local_sec_addrs
                .get(sec_idx)
                .ok_or_else(|| format!("missing placed local section {:?}", sec_idx))?;
            base.checked_add(*offset as u64)
                .ok_or_else(|| "local section relocation address overflow".to_string())
        }
        AArch64RelocTarget::LocalText {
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
            base.checked_add(*func_offset as u64)
                .ok_or_else(|| "local .text relocation address overflow".to_string())
        }
        AArch64RelocTarget::Symbol(name) => {
            if !placed_func_addrs.contains_key(name)
                && !placed_data_addrs.contains_key(name)
                && exe.ambiguous_syms.contains(name)
            {
                return Err(format!(
                    "ambiguous duplicate base symbol `{name}` (multiple distinct addresses)"
                ));
            }
            match r_type {
                elf::R_AARCH64_CALL26 | elf::R_AARCH64_JUMP26 => placed_func_addrs
                    .get(name)
                    .copied()
                    .or_else(|| exe.sym_addrs.get(name).map(|&(a, _)| a))
                    .or_else(|| exe.plt_addrs.get(name).copied())
                    .ok_or_else(|| format!("unresolved AArch64 call/jump symbol `{name}`")),
                _ => placed_func_addrs
                    .get(name)
                    .copied()
                    .or_else(|| placed_data_addrs.get(name).copied())
                    .or_else(|| exe.sym_addrs.get(name).map(|&(a, _)| a))
                    .or_else(|| exe.plt_addrs.get(name).copied())
                    .ok_or_else(|| format!("unresolved symbol `{name}`")),
            }
        }
    }
}

/// Apply all AArch64 ELF64 relocations inside `bytes` mapped at `base_vaddr`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_aarch64_elf_relocs(
    bytes: &mut [u8],
    base_vaddr: u64,
    relocs: &[AArch64ObjReloc],
    exe: &Elf64Info,
    local_sec_addrs: &FxHashMap<SectionIndex, u64>,
    placed_func_addrs: &FxHashMap<String, u64>,
    all_patched_func_vaddrs: &FxHashMap<String, u64>,
    placed_data_addrs: &FxHashMap<String, u64>,
    tls: Option<&AArch64ElfTlsInfo>,
    mut got_pool: Option<&mut AArch64GotPool<'_>>,
    mut veneer_pool: Option<&mut AArch64VeneerPool<'_>>,
    mut pie_relatives: Option<&mut Vec<(u64, u64)>>,
) -> Result<(), String> {
    let is_pie = exe.e_type == elf::ET_DYN;

    // Pre-plan GOT strategies per referenced symbol so `ADR_GOT_PAGE` and
    // `LD64_GOT_LO12_NC` pairs always select the exact same resolution mode.
    let mut got_strategies: FxHashMap<String, GotStrategy> = FxHashMap::default();
    let mut got_sym_can_relax: FxHashMap<&str, bool> = FxHashMap::default();
    for r in relocs {
        if !matches!(
            r.r_type,
            elf::R_AARCH64_ADR_GOT_PAGE | elf::R_AARCH64_LD64_GOT_LO12_NC
        ) {
            continue;
        }
        let AArch64RelocTarget::Symbol(ref name) = r.target else {
            return Err("AArch64 GOT relocation targeting local section is unsupported".into());
        };
        let entry = got_sym_can_relax.entry(name.as_str()).or_insert(true);
        if r.addend != 0 {
            *entry = false;
        }
        if r.r_type == elf::R_AARCH64_LD64_GOT_LO12_NC {
            let ok_ldr = r.offset + 4 <= bytes.len()
                && (read_le_u32(bytes, r.offset)? & 0xFFC0_0000) == 0xF940_0000;
            if !ok_ldr {
                *entry = false;
            }
        }
    }
    for (sym_name, can_relax_op) in got_sym_can_relax {
        if !placed_func_addrs.contains_key(sym_name)
            && !placed_data_addrs.contains_key(sym_name)
            && exe.ambiguous_syms.contains(sym_name)
        {
            return Err(format!(
                "ambiguous duplicate base GOT symbol `{sym_name}`"
            ));
        }
        if let Some(&got_vaddr) = exe.got_addrs.get(sym_name) {
            got_strategies.insert(sym_name.to_string(), GotStrategy::ExistingSlot(got_vaddr));
            continue;
        }
        let direct_def = placed_func_addrs
            .get(sym_name)
            .copied()
            .or_else(|| placed_data_addrs.get(sym_name).copied())
            .or_else(|| exe.sym_addrs.get(sym_name).map(|&(a, _)| a));
        if can_relax_op
            && let Some(direct_vaddr) = direct_def
            && relocs.iter().all(|r| {
                if r.r_type == elf::R_AARCH64_ADR_GOT_PAGE
                    && matches!(&r.target, AArch64RelocTarget::Symbol(n) if n == sym_name)
                {
                    let p = base_vaddr.wrapping_add(r.offset as u64);
                    let page_delta =
                        (((direct_vaddr & !0xFFF) as i128) - ((p & !0xFFF) as i128)) >> 12;
                    (-(1i128 << 20)..(1i128 << 20)).contains(&page_delta)
                } else {
                    true
                }
            })
        {
            got_strategies.insert(sym_name.to_string(), GotStrategy::RelaxDirect(direct_vaddr));
            continue;
        }
        let target_for_slot = direct_def
            .or_else(|| exe.plt_addrs.get(sym_name).copied())
            .ok_or_else(|| format!("unresolved GOT symbol `{sym_name}`"))?;
        let Some(pool) = got_pool.as_deref_mut() else {
            return Err(format!(
                "unresolved GOT symbol `{sym_name}` (no base GOT slot and .wz.data GOT pool unavailable)"
            ));
        };
        let slot_vaddr = pool.get_or_alloc(sym_name, target_for_slot)?;
        got_strategies.insert(sym_name.to_string(), GotStrategy::AllocSlot(slot_vaddr));
    }

    for r in relocs {
        if r.r_type == elf::R_AARCH64_NONE {
            continue;
        }
        if is_aarch64_elf_tls_reloc(r.r_type) {
            let sym_name = match &r.target {
                AArch64RelocTarget::Symbol(name) => name.as_str(),
                AArch64RelocTarget::LocalSection { .. } | AArch64RelocTarget::LocalText { .. } => {
                    return Err("AArch64 TLS relocation targeting local section is unsupported".into());
                }
            };
            let tls_info = tls.ok_or_else(|| "base ELF TLS metadata unavailable".to_string())?;
            apply_aarch64_elf_tls_reloc(
                bytes,
                base_vaddr,
                r.offset,
                r.r_type,
                sym_name,
                r.addend,
                tls_info,
            )?;
            continue;
        }

        let p = base_vaddr
            .checked_add(r.offset as u64)
            .ok_or_else(|| "AArch64 relocation vaddr overflow".to_string())?;

        match r.r_type {
            elf::R_AARCH64_ADR_GOT_PAGE => {
                if r.offset.checked_add(4).is_none_or(|end| end > bytes.len()) {
                    return Err("R_AARCH64_ADR_GOT_PAGE out of bounds".into());
                }
                let AArch64RelocTarget::Symbol(ref name) = r.target else {
                    return Err("R_AARCH64_ADR_GOT_PAGE non-symbol target".into());
                };
                let target_vaddr = match got_strategies.get(name).copied() {
                    Some(GotStrategy::ExistingSlot(v))
                    | Some(GotStrategy::RelaxDirect(v))
                    | Some(GotStrategy::AllocSlot(v)) => v,
                    None => return Err(format!("unresolved GOT symbol `{name}`")),
                };
                patch_adrp_at(bytes, r.offset, p, target_vaddr)?;
            }
            elf::R_AARCH64_LD64_GOT_LO12_NC => {
                if r.offset.checked_add(4).is_none_or(|end| end > bytes.len()) {
                    return Err("R_AARCH64_LD64_GOT_LO12_NC out of bounds".into());
                }
                let AArch64RelocTarget::Symbol(ref name) = r.target else {
                    return Err("R_AARCH64_LD64_GOT_LO12_NC non-symbol target".into());
                };
                let insn = read_le_u32(bytes, r.offset)?;
                match got_strategies.get(name).copied() {
                    Some(GotStrategy::ExistingSlot(slot_vaddr))
                    | Some(GotStrategy::AllocSlot(slot_vaddr)) => {
                        if (slot_vaddr & 7) != 0 {
                            return Err(format!(
                                "misaligned GOT slot {slot_vaddr:#x} for `{name}`"
                            ));
                        }
                        let imm12 = ((slot_vaddr & 0xFFF) >> 3) as u32;
                        let patched = (insn & 0xFFC0_03FF) | (imm12 << 10);
                        bytes[r.offset..r.offset + 4].copy_from_slice(&patched.to_le_bytes());
                    }
                    Some(GotStrategy::RelaxDirect(direct_vaddr)) => {
                        // Relax `LDR Xt, [Xn, #0]` -> `ADD Xt, Xn, #:lo12:direct_vaddr`.
                        let rn = (insn >> 5) & 0x1F;
                        let rt = insn & 0x1F;
                        let imm12 = (direct_vaddr & 0xFFF) as u32;
                        let add = 0x9100_0000u32 | (imm12 << 10) | (rn << 5) | rt;
                        bytes[r.offset..r.offset + 4].copy_from_slice(&add.to_le_bytes());
                    }
                    None => return Err(format!("unresolved GOT symbol `{name}`")),
                }
            }
            elf::R_AARCH64_CALL26 | elf::R_AARCH64_JUMP26 => {
                if r.offset.checked_add(4).is_none_or(|end| end > bytes.len()) {
                    return Err("R_AARCH64_CALL26/JUMP26 out of bounds".into());
                }
                let s = resolve_direct_target(
                    &r.target,
                    r.r_type,
                    exe,
                    local_sec_addrs,
                    placed_func_addrs,
                    all_patched_func_vaddrs,
                    placed_data_addrs,
                )?;
                let target_signed = (s as i128) + (r.addend as i128);
                let mut delta = target_signed - (p as i128);
                if (delta & 3) != 0 {
                    return Err(format!("CALL26/JUMP26 misaligned delta {delta}"));
                }
                if !(-(1i128 << 27)..(1i128 << 27)).contains(&delta) {
                    let target_vaddr = u64::try_from(target_signed)
                        .map_err(|_| format!("CALL26/JUMP26 target underflow: {target_signed}"))?;
                    let Some(vpool) = veneer_pool.as_deref_mut() else {
                        return Err(format!(
                            "CALL26/JUMP26 displacement {delta} exceeds ±128 MiB (veneer pool unavailable)"
                        ));
                    };
                    let veneer_vaddr = vpool.get_or_alloc(target_vaddr)?;
                    delta = (veneer_vaddr as i128) - (p as i128);
                    if (delta & 3) != 0 || !(-(1i128 << 27)..(1i128 << 27)).contains(&delta) {
                        return Err(format!(
                            "CALL26/JUMP26 veneer displacement {delta} exceeds ±128 MiB"
                        ));
                    }
                }
                let insn = read_le_u32(bytes, r.offset)?;
                let imm26 = ((delta >> 2) as u32) & 0x03FF_FFFF;
                let patched = (insn & 0xFC00_0000) | imm26;
                bytes[r.offset..r.offset + 4].copy_from_slice(&patched.to_le_bytes());
            }
            elf::R_AARCH64_ADR_PREL_PG_HI21 | elf::R_AARCH64_ADR_PREL_PG_HI21_NC => {
                if r.offset.checked_add(4).is_none_or(|end| end > bytes.len()) {
                    return Err("R_AARCH64_ADR_PREL_PG_HI21 out of bounds".into());
                }
                let s = resolve_direct_target(
                    &r.target,
                    r.r_type,
                    exe,
                    local_sec_addrs,
                    placed_func_addrs,
                    all_patched_func_vaddrs,
                    placed_data_addrs,
                )?;
                let target_vaddr = u64::try_from((s as i128) + (r.addend as i128))
                    .map_err(|_| "ADR_PREL_PG_HI21 target overflow".to_string())?;
                if r.r_type == elf::R_AARCH64_ADR_PREL_PG_HI21 {
                    patch_adrp_at(bytes, r.offset, p, target_vaddr)?;
                } else {
                    let insn = read_le_u32(bytes, r.offset)?;
                    let page_delta =
                        (((target_vaddr & !0xFFF) as i128) - ((p & !0xFFF) as i128)) >> 12;
                    let imm21 = (page_delta as u32) & 0x001F_FFFF;
                    let immlo = (imm21 & 3) << 29;
                    let immhi = ((imm21 >> 2) & 0x7_FFFF) << 5;
                    let patched = (insn & 0x9F00_001F) | immlo | immhi;
                    bytes[r.offset..r.offset + 4].copy_from_slice(&patched.to_le_bytes());
                }
            }
            elf::R_AARCH64_ADR_PREL_LO21 => {
                if r.offset.checked_add(4).is_none_or(|end| end > bytes.len()) {
                    return Err("R_AARCH64_ADR_PREL_LO21 out of bounds".into());
                }
                let s = resolve_direct_target(
                    &r.target,
                    r.r_type,
                    exe,
                    local_sec_addrs,
                    placed_func_addrs,
                    all_patched_func_vaddrs,
                    placed_data_addrs,
                )?;
                let delta = (s as i128) + (r.addend as i128) - (p as i128);
                if !(-(1i128 << 20)..(1i128 << 20)).contains(&delta) {
                    return Err(format!("R_AARCH64_ADR_PREL_LO21 overflow: {delta}"));
                }
                let insn = read_le_u32(bytes, r.offset)?;
                let imm21 = (delta as u32) & 0x001F_FFFF;
                let immlo = (imm21 & 3) << 29;
                let immhi = ((imm21 >> 2) & 0x7_FFFF) << 5;
                let patched = (insn & 0x9F00_001F) | immlo | immhi;
                bytes[r.offset..r.offset + 4].copy_from_slice(&patched.to_le_bytes());
            }
            elf::R_AARCH64_ADD_ABS_LO12_NC => {
                if r.offset.checked_add(4).is_none_or(|end| end > bytes.len()) {
                    return Err("R_AARCH64_ADD_ABS_LO12_NC out of bounds".into());
                }
                let s = resolve_direct_target(
                    &r.target,
                    r.r_type,
                    exe,
                    local_sec_addrs,
                    placed_func_addrs,
                    all_patched_func_vaddrs,
                    placed_data_addrs,
                )?;
                let target = ((s as i128) + (r.addend as i128)) as u64;
                let insn = read_le_u32(bytes, r.offset)?;
                let imm12 = (target & 0xFFF) as u32;
                let patched = (insn & 0xFFC0_03FF) | (imm12 << 10);
                bytes[r.offset..r.offset + 4].copy_from_slice(&patched.to_le_bytes());
            }
            elf::R_AARCH64_LDST8_ABS_LO12_NC
            | elf::R_AARCH64_LDST16_ABS_LO12_NC
            | elf::R_AARCH64_LDST32_ABS_LO12_NC
            | elf::R_AARCH64_LDST64_ABS_LO12_NC
            | elf::R_AARCH64_LDST128_ABS_LO12_NC => {
                if r.offset.checked_add(4).is_none_or(|end| end > bytes.len()) {
                    return Err("R_AARCH64_LDST*_ABS_LO12_NC out of bounds".into());
                }
                let shift: u32 = match r.r_type {
                    elf::R_AARCH64_LDST8_ABS_LO12_NC => 0,
                    elf::R_AARCH64_LDST16_ABS_LO12_NC => 1,
                    elf::R_AARCH64_LDST32_ABS_LO12_NC => 2,
                    elf::R_AARCH64_LDST64_ABS_LO12_NC => 3,
                    elf::R_AARCH64_LDST128_ABS_LO12_NC => 4,
                    _ => unreachable!(),
                };
                let s = resolve_direct_target(
                    &r.target,
                    r.r_type,
                    exe,
                    local_sec_addrs,
                    placed_func_addrs,
                    all_patched_func_vaddrs,
                    placed_data_addrs,
                )?;
                let target = ((s as i128) + (r.addend as i128)) as u64;
                let align_mask = (1u64 << shift) - 1;
                if (target & align_mask) != 0 {
                    return Err(format!(
                        "misaligned LDST target {target:#x} for shift {shift}"
                    ));
                }
                let insn = read_le_u32(bytes, r.offset)?;
                let imm12 = ((target & 0xFFF) >> shift) as u32;
                let patched = (insn & 0xFFC0_03FF) | (imm12 << 10);
                bytes[r.offset..r.offset + 4].copy_from_slice(&patched.to_le_bytes());
            }
            elf::R_AARCH64_ABS64 => {
                if r.offset.checked_add(8).is_none_or(|end| end > bytes.len()) {
                    return Err("R_AARCH64_ABS64 out of bounds".into());
                }
                let s = resolve_direct_target(
                    &r.target,
                    r.r_type,
                    exe,
                    local_sec_addrs,
                    placed_func_addrs,
                    all_patched_func_vaddrs,
                    placed_data_addrs,
                )?;
                let val64 = u64::try_from((s as i128) + (r.addend as i128))
                    .map_err(|_| "R_AARCH64_ABS64 address overflow".to_string())?;
                if is_pie {
                    let Some(rel_out) = pie_relatives.as_deref_mut() else {
                        return Err(
                            "R_AARCH64_ABS64 relocation unsupported in PIE without dynamic reloc update"
                                .into(),
                        );
                    };
                    rel_out.push((p, val64));
                }
                bytes[r.offset..r.offset + 8].copy_from_slice(&val64.to_le_bytes());
            }
            elf::R_AARCH64_ABS32 => {
                if is_pie {
                    return Err("R_AARCH64_ABS32 absolute relocation unsupported in PIE".into());
                }
                if r.offset.checked_add(4).is_none_or(|end| end > bytes.len()) {
                    return Err("R_AARCH64_ABS32 out of bounds".into());
                }
                let s = resolve_direct_target(
                    &r.target,
                    r.r_type,
                    exe,
                    local_sec_addrs,
                    placed_func_addrs,
                    all_patched_func_vaddrs,
                    placed_data_addrs,
                )?;
                let val = (s as i128) + (r.addend as i128);
                if val < -(1i128 << 31) || val > (u32::MAX as i128) {
                    return Err(format!("R_AARCH64_ABS32 overflow: {val}"));
                }
                bytes[r.offset..r.offset + 4].copy_from_slice(&(val as u32).to_le_bytes());
            }
            elf::R_AARCH64_PREL32 => {
                if r.offset.checked_add(4).is_none_or(|end| end > bytes.len()) {
                    return Err("R_AARCH64_PREL32 out of bounds".into());
                }
                let s = resolve_direct_target(
                    &r.target,
                    r.r_type,
                    exe,
                    local_sec_addrs,
                    placed_func_addrs,
                    all_patched_func_vaddrs,
                    placed_data_addrs,
                )?;
                let val = (s as i128) + (r.addend as i128) - (p as i128);
                let disp32 =
                    i32::try_from(val).map_err(|_| format!("R_AARCH64_PREL32 overflow: {val}"))?;
                bytes[r.offset..r.offset + 4].copy_from_slice(&disp32.to_le_bytes());
            }
            elf::R_AARCH64_PREL64 => {
                if r.offset.checked_add(8).is_none_or(|end| end > bytes.len()) {
                    return Err("R_AARCH64_PREL64 out of bounds".into());
                }
                let s = resolve_direct_target(
                    &r.target,
                    r.r_type,
                    exe,
                    local_sec_addrs,
                    placed_func_addrs,
                    all_patched_func_vaddrs,
                    placed_data_addrs,
                )?;
                let val = (s as i128) + (r.addend as i128) - (p as i128);
                let disp64 =
                    i64::try_from(val).map_err(|_| format!("R_AARCH64_PREL64 overflow: {val}"))?;
                bytes[r.offset..r.offset + 8].copy_from_slice(&disp64.to_le_bytes());
            }
            other => {
                return Err(format!("unsupported ELF64 AArch64 relocation type {other}"));
            }
        }
    }
    Ok(())
}

static ATOMIC_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn write_atomic_exec(
    path: &std::path::Path,
    bytes: &[u8],
    perm_source: Option<&std::path::Path>,
) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = std::path::PathBuf::from(format!(
        "{}.tmp-{}-{seq}",
        path.display(),
        std::process::id()
    ));
    std::fs::write(&tmp, bytes)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Some(src) = perm_source {
            if let Ok(meta) = std::fs::metadata(src) {
                let _ = std::fs::set_permissions(&tmp, meta.permissions());
            } else {
                let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755));
            }
        }
    }
    #[cfg(not(unix))]
    let _ = perm_source;
    std::fs::rename(&tmp, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&tmp);
    })
}

pub(crate) fn is_ignorable_elf_section(name: &str, kind: object::SectionKind) -> bool {
    matches!(
        kind,
        object::SectionKind::Debug
            | object::SectionKind::DebugString
            | object::SectionKind::Metadata
            | object::SectionKind::Linker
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

pub(crate) fn is_rodata_elf_section(name: &str, kind: object::SectionKind) -> bool {
    name == ".rodata"
        || name.starts_with(".rodata.")
        || matches!(
            kind,
            object::SectionKind::ReadOnlyData | object::SectionKind::ReadOnlyString
        )
}

pub(crate) fn is_relro_elf_section(name: &str, kind: object::SectionKind) -> bool {
    name == ".data.rel.ro"
        || name.starts_with(".data.rel.ro.")
        || name.starts_with(".data.DW.ref.")
        || name == ".gcc_except_table"
        || name.starts_with(".gcc_except_table.")
        || kind == object::SectionKind::ReadOnlyDataWithRel
}

pub(crate) fn parse_section_align(
    raw_align: u64,
    min_align: usize,
    max_align: u64,
    sec_name: &str,
) -> Result<usize, String> {
    if raw_align != 0 && !raw_align.is_power_of_two() {
        return Err(format!(
            "invalid non-power-of-two sh_addralign {raw_align} in section `{sec_name}`"
        ));
    }
    if raw_align > max_align {
        return Err(format!(
            "unsupported sh_addralign {raw_align} (> {max_align}) in section `{sec_name}`"
        ));
    }
    Ok((raw_align as usize).max(min_align))
}
