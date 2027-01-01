//! Live Linux ELF64 `PT_GNU_EH_FRAME` / `.eh_frame_hdr` v1 parsing, in-place FDE/LSDA
//! unwind comparison, relocated `.eh_frame` emission, and sorted `.eh_frame_hdr` rebuilding.

use object::read::elf::ElfFile64;
use object::{
    Endianness, Object as _, ObjectSection as _, ObjectSymbol as _, RelocationFlags,
    RelocationTarget, SectionIndex, SymbolKind, elf,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::eh_frame::{
    DW_EH_PE_ABSPTR, DW_EH_PE_OMIT, DW_EH_PE_PCREL, DW_EH_PE_SDATA2, DW_EH_PE_SDATA4,
    DW_EH_PE_SDATA8, DW_EH_PE_SLEB128, DW_EH_PE_UDATA2, DW_EH_PE_UDATA4, DW_EH_PE_UDATA8,
    DW_EH_PE_ULEB128, eh_pe_fixed_width, parse_eh_frame, patch_fde_cie_ptr, patch_fde_pc_begin,
};
use crate::x86_64_elf::{
    ELF64_PHDR_SIZE, Elf64Info, ElfEhReloc, ElfEhRelocTarget, ElfObjEhFrame, ParsedElfObject,
    read_le_u32, read_le_u64, write_le_u64,
};
use crate::x86_64_elf_ext::{ElfDedupPlan, vaddr_to_fileoff};

pub(crate) const DW_EH_PE_DATAREL: u8 = 0x30;
const DW_EH_PE_INDIRECT: u8 = 0x80;

/// Parsed base binary `PT_GNU_EH_FRAME` / `.eh_frame_hdr` v1 state (with any prior
/// `.wz.patch` delta entries stripped for idempotent sequential re-patching).
#[derive(Debug, Clone)]
pub(crate) struct BaseEhFrameHdr {
    /// Index of the `PT_GNU_EH_FRAME` entry inside `Elf64Info::phdrs`.
    pub(crate) phdr_idx: usize,
    /// Virtual address of the base `.eh_frame` section (for fallback `eh_frame_ptr`).
    pub(crate) base_eh_frame_vaddr: u64,
    /// Surviving base `(initial_loc_vaddr, fde_vaddr)` pairs sorted by `initial_loc_vaddr`.
    pub(crate) base_entries: Vec<(u64, u64)>,
    /// True if a prior patch already moved `PT_GNU_EH_FRAME` or added entries in `.wz.patch`.
    pub(crate) had_prior_delta: bool,
}

/// Output of relocating delta `.eh_frame` CIE/FDE records into `.wz.patch`.
#[derive(Debug, Clone)]
pub(crate) struct RelocatedEhFrame {
    pub(crate) bytes: Vec<u8>,
    pub(crate) cie_count: u32,
    pub(crate) fde_count: u32,
    /// Emitted `(initial_loc_vaddr, fde_vaddr)` pairs for `.eh_frame_hdr` table merging.
    pub(crate) fde_entries: Vec<(u64, u64)>,
}

fn read_uleb128_bounded(buf: &[u8], cur: &mut usize, limit: usize) -> Result<u64, String> {
    let mut out = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        if *cur >= limit {
            return Err(".eh_frame_hdr truncated ULEB128".into());
        }
        let b = buf[*cur];
        *cur += 1;
        let low = (b & 0x7F) as u64;
        if shift == 63 && low > 1 {
            return Err(".eh_frame_hdr ULEB128 overflow".into());
        }
        out |= low << shift;
        if (b & 0x80) == 0 {
            return Ok(out);
        }
        shift += 7;
    }
    Err(".eh_frame_hdr ULEB128 exceeds 10 bytes".into())
}

fn read_sleb128_bounded(buf: &[u8], cur: &mut usize, limit: usize) -> Result<i64, String> {
    let mut out = 0i64;
    let mut shift = 0u32;
    for _ in 0..10 {
        if *cur >= limit {
            return Err(".eh_frame_hdr truncated SLEB128".into());
        }
        let b = buf[*cur];
        *cur += 1;
        out |= ((b & 0x7F) as i64) << shift;
        shift += 7;
        if (b & 0x80) == 0 {
            if shift < 64 && (b & 0x40) != 0 {
                out |= !0i64 << shift;
            }
            return Ok(out);
        }
    }
    Err(".eh_frame_hdr SLEB128 exceeds 10 bytes".into())
}

fn read_eh_pe_ptr(
    buf: &[u8],
    cur: &mut usize,
    hdr_vaddr: u64,
    enc: u8,
) -> Result<Option<u64>, String> {
    if enc == DW_EH_PE_OMIT {
        return Ok(None);
    }
    if (enc & DW_EH_PE_INDIRECT) != 0 {
        return Err(format!(
            ".eh_frame_hdr unsupported indirect encoding {enc:#x}"
        ));
    }
    let field_vaddr = hdr_vaddr
        .checked_add(*cur as u64)
        .ok_or_else(|| ".eh_frame_hdr field vaddr overflow".to_string())?;
    let limit = buf.len();
    let app = enc & 0x70;
    let raw_signed: i128 = match enc & 0x0F {
        DW_EH_PE_ABSPTR | DW_EH_PE_UDATA8 => {
            if *cur + 8 > limit {
                return Err(".eh_frame_hdr truncated 8-byte pointer".into());
            }
            let v = u64::from_le_bytes(buf[*cur..*cur + 8].try_into().unwrap());
            *cur += 8;
            if app == DW_EH_PE_ABSPTR {
                v as i128
            } else {
                (v as i64) as i128
            }
        }
        DW_EH_PE_SDATA8 => {
            if *cur + 8 > limit {
                return Err(".eh_frame_hdr truncated sdata8".into());
            }
            let v = i64::from_le_bytes(buf[*cur..*cur + 8].try_into().unwrap());
            *cur += 8;
            v as i128
        }
        DW_EH_PE_UDATA4 => {
            if *cur + 4 > limit {
                return Err(".eh_frame_hdr truncated udata4".into());
            }
            let v = u32::from_le_bytes(buf[*cur..*cur + 4].try_into().unwrap());
            *cur += 4;
            v as i128
        }
        DW_EH_PE_SDATA4 => {
            if *cur + 4 > limit {
                return Err(".eh_frame_hdr truncated sdata4".into());
            }
            let v = i32::from_le_bytes(buf[*cur..*cur + 4].try_into().unwrap());
            *cur += 4;
            v as i128
        }
        DW_EH_PE_UDATA2 => {
            if *cur + 2 > limit {
                return Err(".eh_frame_hdr truncated udata2".into());
            }
            let v = u16::from_le_bytes(buf[*cur..*cur + 2].try_into().unwrap());
            *cur += 2;
            v as i128
        }
        DW_EH_PE_SDATA2 => {
            if *cur + 2 > limit {
                return Err(".eh_frame_hdr truncated sdata2".into());
            }
            let v = i16::from_le_bytes(buf[*cur..*cur + 2].try_into().unwrap());
            *cur += 2;
            v as i128
        }
        DW_EH_PE_ULEB128 => read_uleb128_bounded(buf, cur, limit)? as i128,
        DW_EH_PE_SLEB128 => read_sleb128_bounded(buf, cur, limit)? as i128,
        other => {
            return Err(format!(
                ".eh_frame_hdr unsupported value encoding {other:#x} (enc={enc:#x})"
            ));
        }
    };

    let resolved: i128 = match app {
        DW_EH_PE_ABSPTR => raw_signed,
        DW_EH_PE_PCREL => (field_vaddr as i128) + raw_signed,
        DW_EH_PE_DATAREL => (hdr_vaddr as i128) + raw_signed,
        other => {
            return Err(format!(
                ".eh_frame_hdr unsupported application {other:#x} (enc={enc:#x})"
            ));
        }
    };
    let addr = u64::try_from(resolved)
        .map_err(|_| format!(".eh_frame_hdr decoded out-of-range address {resolved}"))?;
    Ok(Some(addr))
}

/// Parse the base binary's `PT_GNU_EH_FRAME` (`.eh_frame_hdr` v1) program header
/// and binary-search table, stripping any prior `.wz.patch` delta entries.
pub(crate) fn parse_base_eh_frame_hdr(
    buf: &[u8],
    exe: &Elf64Info,
) -> Result<Option<BaseEhFrameHdr>, String> {
    let Some(phdr_idx) = exe
        .phdrs
        .iter()
        .position(|p| p.p_type == elf::PT_GNU_EH_FRAME)
    else {
        return Ok(None);
    };
    let phdr = &exe.phdrs[phdr_idx];
    if phdr.p_filesz < 4 {
        return Err("PT_GNU_EH_FRAME shorter than 4-byte .eh_frame_hdr header".into());
    }
    let off = usize::try_from(phdr.p_offset)
        .map_err(|_| "PT_GNU_EH_FRAME p_offset overflows usize".to_string())?;
    let sz = usize::try_from(phdr.p_filesz)
        .map_err(|_| "PT_GNU_EH_FRAME p_filesz overflows usize".to_string())?;
    let Some(slice) = buf.get(off..off.saturating_add(sz)) else {
        return Err("PT_GNU_EH_FRAME exceeds ELF binary bounds".into());
    };

    let version = slice[0];
    if version != 1 {
        return Err(format!("unsupported .eh_frame_hdr version {version}"));
    }
    let eh_frame_ptr_enc = slice[1];
    let fde_count_enc = slice[2];
    let table_enc = slice[3];

    let wz_patch_range = exe
        .wz_patch_section()
        .map(|s| (s.sh_addr, s.sh_addr.saturating_add(s.sh_size)));
    let in_wz_patch =
        |vaddr: u64| -> bool { wz_patch_range.is_some_and(|(s, e)| (s..e).contains(&vaddr)) };

    let mut had_prior_delta = in_wz_patch(phdr.p_vaddr);
    let mut cur = 4usize;
    let eh_frame_ptr = read_eh_pe_ptr(slice, &mut cur, phdr.p_vaddr, eh_frame_ptr_enc)?;
    let fde_count = read_eh_pe_ptr(slice, &mut cur, phdr.p_vaddr, fde_count_enc)?.unwrap_or(0);

    let mut base_entries: Vec<(u64, u64)> = Vec::new();
    if table_enc != DW_EH_PE_OMIT && fde_count > 0 {
        let count_usize = usize::try_from(fde_count)
            .map_err(|_| ".eh_frame_hdr fde_count overflows usize".to_string())?;
        let remaining = slice.len().saturating_sub(cur);
        if count_usize.saturating_mul(2) > remaining {
            return Err(format!(
                ".eh_frame_hdr fde_count ({count_usize}) exceeds remaining bytes ({remaining})"
            ));
        }
        base_entries.reserve(count_usize);
        for _ in 0..count_usize {
            let loc = read_eh_pe_ptr(slice, &mut cur, phdr.p_vaddr, table_enc)?
                .ok_or_else(|| ".eh_frame_hdr missing initial_location".to_string())?;
            let fde = read_eh_pe_ptr(slice, &mut cur, phdr.p_vaddr, table_enc)?
                .ok_or_else(|| ".eh_frame_hdr missing fde_ptr".to_string())?;
            if in_wz_patch(loc) || in_wz_patch(fde) {
                had_prior_delta = true;
            } else {
                base_entries.push((loc, fde));
            }
        }
    }
    base_entries.sort_unstable_by_key(|&(loc, _)| loc);

    let base_eh_frame_vaddr = exe
        .shdrs
        .iter()
        .find(|s| s.name == ".eh_frame" && s.sh_addr != 0)
        .map(|s| s.sh_addr)
        .or_else(|| eh_frame_ptr.filter(|&p| !in_wz_patch(p)))
        .unwrap_or(0);

    Ok(Some(BaseEhFrameHdr {
        phdr_idx,
        base_eh_frame_vaddr,
        base_entries,
        had_prior_delta,
    }))
}

/// Merge surviving base `.eh_frame_hdr` entries with newly emitted delta FDE entries,
/// dropping any base entry replaced in-place while preserving trampoline entry unwind
/// records, sorted strictly ascending by `initial_loc`.
pub(crate) fn merge_eh_frame_hdr_entries(
    base_entries: &[(u64, u64)],
    new_entries: &[(u64, u64)],
    replaced_in_place_vaddrs: &FxHashSet<u64>,
) -> Vec<(u64, u64)> {
    let new_locs: FxHashSet<u64> = new_entries.iter().map(|&(loc, _)| loc).collect();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(base_entries.len() + new_entries.len());
    for &(loc, fde) in base_entries {
        if replaced_in_place_vaddrs.contains(&loc) || new_locs.contains(&loc) {
            continue;
        }
        merged.push((loc, fde));
    }
    merged.extend_from_slice(new_entries);
    merged.sort_unstable_by_key(|&(loc, _)| loc);
    // Deduplicate identical initial_loc if any (keep last, which is deterministic).
    merged.dedup_by_key(|e| e.0);
    merged
}

/// Encode a fresh `.eh_frame_hdr` v1 binary-search table at `hdr_vaddr` using
/// `DW_EH_PE_pcrel | DW_EH_PE_sdata4` for `eh_frame_ptr`, `DW_EH_PE_udata4` for
/// `fde_count`, and `DW_EH_PE_datarel | DW_EH_PE_sdata4` for every `(initial_loc, fde_ptr)`.
pub(crate) fn encode_eh_frame_hdr(
    hdr_vaddr: u64,
    eh_frame_vaddr: u64,
    sorted_entries: &[(u64, u64)],
) -> Result<Vec<u8>, String> {
    let fde_count = u32::try_from(sorted_entries.len())
        .map_err(|_| ".eh_frame_hdr entry count overflows u32".to_string())?;
    let eh_ptr_delta = (eh_frame_vaddr as i128) - ((hdr_vaddr + 4) as i128);
    let eh_ptr_rel = i32::try_from(eh_ptr_delta).map_err(|_| {
        format!(".eh_frame_hdr eh_frame_ptr pcrel32 overflow: {eh_ptr_delta}")
    })?;

    let mut out = Vec::with_capacity(12 + sorted_entries.len() * 8);
    out.push(1); // version = 1
    out.push(DW_EH_PE_PCREL | DW_EH_PE_SDATA4);
    out.push(DW_EH_PE_UDATA4);
    out.push(DW_EH_PE_DATAREL | DW_EH_PE_SDATA4);
    out.extend_from_slice(&eh_ptr_rel.to_le_bytes());
    out.extend_from_slice(&fde_count.to_le_bytes());

    let mut prev_loc: Option<u64> = None;
    for &(loc, fde) in sorted_entries {
        if let Some(prev) = prev_loc
            && loc < prev
        {
            return Err(".eh_frame_hdr entries are not sorted by initial_loc".into());
        }
        prev_loc = Some(loc);
        let loc_rel = i32::try_from((loc as i128) - (hdr_vaddr as i128)).map_err(|_| {
            format!(".eh_frame_hdr initial_loc datarel32 overflow for {loc:#x} from {hdr_vaddr:#x}")
        })?;
        let fde_rel = i32::try_from((fde as i128) - (hdr_vaddr as i128)).map_err(|_| {
            format!(".eh_frame_hdr fde_ptr datarel32 overflow for {fde:#x} from {hdr_vaddr:#x}")
        })?;
        out.extend_from_slice(&loc_rel.to_le_bytes());
        out.extend_from_slice(&fde_rel.to_le_bytes());
    }
    Ok(out)
}

/// Update the `PT_GNU_EH_FRAME` program header in `binary` to point at the rebuilt
/// `.eh_frame_hdr` inside `.wz.patch`.
pub(crate) fn commit_pt_gnu_eh_frame_phdr(
    binary: &mut [u8],
    e_phoff: u64,
    phdr_idx: usize,
    file_off: u64,
    vaddr: u64,
    size: u64,
) {
    let off = (e_phoff as usize) + phdr_idx * ELF64_PHDR_SIZE;
    write_le_u64(binary, off + 8, file_off); // p_offset
    write_le_u64(binary, off + 16, vaddr); // p_vaddr
    write_le_u64(binary, off + 24, vaddr); // p_paddr
    write_le_u64(binary, off + 32, size); // p_filesz
    write_le_u64(binary, off + 40, size); // p_memsz
    write_le_u64(binary, off + 48, 4); // p_align
}

// ---------------------------------------------------------------------------
// O(1) Normalized CIE + FDE Unwind Signature Extraction for In-Place Checks
// ---------------------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
struct NormalizedUnwindSig {
    cie_version: u8,
    code_align: u64,
    data_align: i64,
    ret_reg: u64,
    has_personality: bool,
    has_lsda: bool,
    cie_cfa: Vec<u8>,
    pc_range: u64,
    fde_cfa: Vec<u8>,
}

fn strip_trailing_cfa_nops(bytes: &[u8]) -> Vec<u8> {
    let mut end = bytes.len();
    while end > 0 && bytes[end - 1] == 0 {
        end -= 1;
    }
    bytes[..end].to_vec()
}

fn parse_record_bounds(buf: &[u8], start: usize) -> Option<(bool, usize, usize, usize)> {
    if start + 4 > buf.len() {
        return None;
    }
    let len32 = read_le_u32(buf, start).ok()?;
    if len32 == 0 {
        return None;
    }
    let (is_dwarf64, hdr_size, body_len) = if len32 == 0xFFFF_FFFF {
        let len64 = read_le_u64(buf, start + 4).ok()?;
        (true, 12usize, usize::try_from(len64).ok()?)
    } else {
        (false, 4usize, len32 as usize)
    };
    let end = start.checked_add(hdr_size)?.checked_add(body_len)?;
    if end > buf.len() {
        return None;
    }
    Some((is_dwarf64, hdr_size, start + hdr_size, end))
}

fn extract_unwind_sig_from_cie_fde_slices(
    cie_bytes: &[u8],
    fde_bytes: &[u8],
    delta_fde_has_lsda_reloc: bool,
) -> Option<NormalizedUnwindSig> {
    // Parse CIE record.
    let (cie_64, _, cie_id_off, cie_end) = parse_record_bounds(cie_bytes, 0)?;
    let cie_id_sz = if cie_64 { 8 } else { 4 };
    let mut cur = cie_id_off + cie_id_sz;
    if cur >= cie_end {
        return None;
    }
    let cie_version = cie_bytes[cur];
    cur += 1;
    let nul_rel = cie_bytes[cur..cie_end].iter().position(|&b| b == 0)?;
    let aug = &cie_bytes[cur..cur + nul_rel];
    cur += nul_rel + 1;
    if cie_version >= 4 {
        if cur + 2 > cie_end {
            return None;
        }
        cur += 2;
    }
    let code_align = read_uleb128_bounded(cie_bytes, &mut cur, cie_end).ok()?;
    let data_align = read_sleb128_bounded(cie_bytes, &mut cur, cie_end).ok()?;
    let ret_reg = if cie_version == 1 {
        if cur >= cie_end {
            return None;
        }
        let r = cie_bytes[cur] as u64;
        cur += 1;
        r
    } else {
        read_uleb128_bounded(cie_bytes, &mut cur, cie_end).ok()?
    };

    let mut fde_encoding = DW_EH_PE_ABSPTR;
    let mut lsda_encoding = DW_EH_PE_OMIT;
    let mut has_personality = false;
    let has_z = aug.first() == Some(&b'z');
    if has_z {
        let aug_len = usize::try_from(read_uleb128_bounded(cie_bytes, &mut cur, cie_end).ok()?).ok()?;
        let aug_end = cur.checked_add(aug_len)?;
        if aug_end > cie_end {
            return None;
        }
        let mut acur = cur;
        for &ch in &aug[1..] {
            match ch {
                b'R' => {
                    if acur >= aug_end {
                        return None;
                    }
                    fde_encoding = cie_bytes[acur];
                    acur += 1;
                }
                b'L' => {
                    if acur >= aug_end {
                        return None;
                    }
                    lsda_encoding = cie_bytes[acur];
                    acur += 1;
                }
                b'P' => {
                    has_personality = true;
                    if acur >= aug_end {
                        return None;
                    }
                    let penc = cie_bytes[acur];
                    acur += 1;
                    let w = eh_pe_fixed_width(penc).ok()?;
                    acur = acur.checked_add(w)?;
                    if acur > aug_end {
                        return None;
                    }
                }
                b'S' => {}
                _ => return None,
            }
        }
        cur = aug_end;
    }
    let cie_cfa = strip_trailing_cfa_nops(&cie_bytes[cur..cie_end]);

    // Parse FDE record.
    let (fde_64, _, fde_id_off, fde_end) = parse_record_bounds(fde_bytes, 0)?;
    let fde_id_sz = if fde_64 { 8 } else { 4 };
    let pc_width = eh_pe_fixed_width(fde_encoding).ok()?;
    let mut fcur = fde_id_off + fde_id_sz + pc_width;
    if fcur + pc_width > fde_end {
        return None;
    }
    let pc_range = match pc_width {
        2 => u16::from_le_bytes(fde_bytes[fcur..fcur + 2].try_into().unwrap()) as u64,
        4 => u32::from_le_bytes(fde_bytes[fcur..fcur + 4].try_into().unwrap()) as u64,
        8 => u64::from_le_bytes(fde_bytes[fcur..fcur + 8].try_into().unwrap()),
        _ => return None,
    };
    fcur += pc_width;

    let mut has_lsda = delta_fde_has_lsda_reloc;
    if has_z {
        let fde_aug_len =
            usize::try_from(read_uleb128_bounded(fde_bytes, &mut fcur, fde_end).ok()?).ok()?;
        let fde_aug_end = fcur.checked_add(fde_aug_len)?;
        if fde_aug_end > fde_end {
            return None;
        }
        if lsda_encoding != DW_EH_PE_OMIT && fde_aug_len > 0 {
            let lsda_slice = &fde_bytes[fcur..fde_aug_end];
            if lsda_slice.iter().any(|&b| b != 0) {
                has_lsda = true;
            }
        }
        fcur = fde_aug_end;
    }
    let fde_cfa = strip_trailing_cfa_nops(&fde_bytes[fcur..fde_end]);

    Some(NormalizedUnwindSig {
        cie_version,
        code_align,
        data_align,
        ret_reg,
        has_personality,
        has_lsda,
        cie_cfa,
        pc_range,
        fde_cfa,
    })
}

fn find_base_fde_vaddr(
    binary: &[u8],
    exe: &Elf64Info,
    base_eh_hdr: Option<&BaseEhFrameHdr>,
    func_vaddr: u64,
) -> Option<u64> {
    if let Some(hdr) = base_eh_hdr {
        if let Ok(idx) = hdr
            .base_entries
            .binary_search_by_key(&func_vaddr, |&(loc, _)| loc)
        {
            return Some(hdr.base_entries[idx].1);
        }
        return None;
    }
    // Fallback when `PT_GNU_EH_FRAME` is absent: inspect base `.eh_frame` section if present.
    let eh_sh = exe
        .shdrs
        .iter()
        .find(|s| s.name == ".eh_frame" && s.sh_size > 0 && s.sh_addr != 0)?;
    let off = usize::try_from(eh_sh.sh_offset).ok()?;
    let sz = usize::try_from(eh_sh.sh_size).ok()?;
    let slice = binary.get(off..off.checked_add(sz)?)?;
    let parsed = parse_eh_frame(slice).ok()?;
    for fde in &parsed.fdes {
        if crate::eh_frame::decode_fde_pc_begin_vaddr(fde, eh_sh.sh_addr).ok() == Some(func_vaddr) {
            return Some(eh_sh.sh_addr.wrapping_add(fde.start as u64));
        }
    }
    None
}

fn extract_base_unwind_sig(
    binary: &[u8],
    exe: &Elf64Info,
    fde_vaddr: u64,
) -> Option<NormalizedUnwindSig> {
    let fde_off = vaddr_to_fileoff(&exe.phdrs, fde_vaddr, 8)?;
    let (fde_64, _, fde_id_off, fde_end) = parse_record_bounds(binary, fde_off)?;
    let cie_back = if fde_64 {
        usize::try_from(read_le_u64(binary, fde_id_off).ok()?).ok()?
    } else {
        read_le_u32(binary, fde_id_off).ok()? as usize
    };
    if cie_back == 0 {
        return None;
    }
    let cie_off = fde_id_off.checked_sub(cie_back)?;
    let (_, _, _, cie_end) = parse_record_bounds(binary, cie_off)?;
    extract_unwind_sig_from_cie_fde_slices(&binary[cie_off..cie_end], &binary[fde_off..fde_end], false)
}

/// Check whether an in-place candidate function's unwind/LSDA metadata is verified
/// identical to the base binary's existing `.eh_frame` FDE.
///
/// Returns `false` whenever the delta FDE/LSDA differs from base, adds/removes unwind,
/// carries a non-empty LSDA (conservatively routed through `.wz.patch` + `PT_GNU_EH_FRAME`),
/// or cannot be verified identical.
pub(crate) fn fde_unwind_matches_base(
    binary: &[u8],
    exe: &Elf64Info,
    base_eh_hdr: Option<&BaseEhFrameHdr>,
    pobj: &ParsedElfObject,
    func_name: &str,
    base_vaddr: u64,
) -> bool {
    fde_unwind_matches_base_eh(
        binary,
        exe,
        base_eh_hdr,
        pobj.eh_frame.as_ref(),
        func_name,
        base_vaddr,
    )
}

/// Architecture-neutral variant of [`fde_unwind_matches_base`] operating directly on
/// an optional parsed `.eh_frame` section (shared by x86-64 and AArch64 ELF patchers).
pub(crate) fn fde_unwind_matches_base_eh(
    binary: &[u8],
    exe: &Elf64Info,
    base_eh_hdr: Option<&BaseEhFrameHdr>,
    eh_frame: Option<&ElfObjEhFrame>,
    func_name: &str,
    base_vaddr: u64,
) -> bool {
    let delta_fde = eh_frame.and_then(|eh| {
        eh.parsed.fdes.iter().find_map(|fde| {
            let pc_reloc = eh.relocs.iter().find(|r| r.offset == fde.pc_begin_off)?;
            let target_name = match &pc_reloc.target {
                ElfEhRelocTarget::FuncName(n) | ElfEhRelocTarget::Symbol(n) => n.as_str(),
                ElfEhRelocTarget::LocalSection { .. } | ElfEhRelocTarget::SkippedComdat => {
                    return None;
                }
            };
            if target_name == func_name {
                let has_extra_reloc = eh.relocs.iter().any(|r| {
                    r.offset >= fde.start && r.offset < fde.end && r.offset != fde.pc_begin_off
                });
                Some((&eh.parsed.cies[fde.cie_idx], fde, has_extra_reloc))
            } else {
                None
            }
        })
    });

    let base_fde_vaddr = find_base_fde_vaddr(binary, exe, base_eh_hdr, base_vaddr);

    match (delta_fde, base_fde_vaddr) {
        (None, None) => true,
        (Some(_), None) | (None, Some(_)) => false,
        (Some((delta_cie, delta_fde, has_lsda_reloc)), Some(base_fde_va)) => {
            // Any function carrying a delta LSDA relocation must be routed through `.wz.patch`
            // so the relocated `.gcc_except_table` + FDE are registered in `PT_GNU_EH_FRAME`.
            if has_lsda_reloc {
                return false;
            }
            let Some(delta_sig) =
                extract_unwind_sig_from_cie_fde_slices(&delta_cie.bytes, &delta_fde.bytes, false)
            else {
                return false;
            };
            if delta_sig.has_lsda {
                return false;
            }
            let Some(base_sig) = extract_base_unwind_sig(binary, exe, base_fde_va) else {
                return false;
            };
            delta_sig == base_sig
        }
    }
}

// ---------------------------------------------------------------------------
// Relocated Delta `.eh_frame` Builder
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn apply_extra_elf_eh_reloc(
    record: &mut [u8],
    rel_off: usize,
    record_vaddr: u64,
    reloc: &ElfEhReloc,
    exe: &Elf64Info,
    local_sec_addrs: &FxHashMap<SectionIndex, u64>,
    patched_func_vaddrs: &FxHashMap<String, u64>,
    placed_data_addrs: &FxHashMap<String, u64>,
    pie_relatives: Option<&mut Vec<(u64, u64)>>,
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
            if !patched_func_vaddrs.contains_key(name)
                && !placed_data_addrs.contains_key(name)
                && exe.ambiguous_syms.contains(name)
            {
                return Err(format!(
                    ".eh_frame relocation references ambiguous duplicate base symbol `{name}`"
                ));
            }
            let is_x86_got = exe.e_machine == elf::EM_X86_64
                && matches!(
                    reloc.r_type,
                    elf::R_X86_64_GOTPCREL | elf::R_X86_64_GOTPCRELX | elf::R_X86_64_REX_GOTPCRELX
                );
            if is_x86_got {
                exe.got_addrs
                    .get(name)
                    .copied()
                    .ok_or_else(|| format!(".eh_frame unresolved GOT symbol `{name}`"))?
            } else {
                patched_func_vaddrs
                    .get(name)
                    .copied()
                    .or_else(|| placed_data_addrs.get(name).copied())
                    .or_else(|| exe.sym_addrs.get(name).map(|&(a, _)| a))
                    .or_else(|| exe.plt_addrs.get(name).copied())
                    .or_else(|| exe.got_addrs.get(name).copied())
                    .ok_or_else(|| format!(".eh_frame unresolved symbol `{name}`"))?
            }
        }
        ElfEhRelocTarget::SkippedComdat => {
            return Err(".eh_frame extra relocation references skipped COMDAT section".into());
        }
    };
    let p = record_vaddr
        .checked_add(rel_off as u64)
        .ok_or_else(|| ".eh_frame relocation vaddr overflow".to_string())?;
    match (exe.e_machine, reloc.r_type) {
        (elf::EM_X86_64, elf::R_X86_64_NONE) | (elf::EM_AARCH64, elf::R_AARCH64_NONE) => Ok(()),
        (
            elf::EM_X86_64,
            elf::R_X86_64_PC32
            | elf::R_X86_64_PLT32
            | elf::R_X86_64_GOTPCREL
            | elf::R_X86_64_GOTPCRELX
            | elf::R_X86_64_REX_GOTPCRELX,
        )
        | (elf::EM_AARCH64, elf::R_AARCH64_PREL32) => {
            if rel_off.checked_add(4).is_none_or(|end| end > record.len()) {
                return Err(".eh_frame PC32 relocation out of record bounds".into());
            }
            let val = (target_vaddr as i128) + (reloc.addend as i128) - (p as i128);
            let disp32 =
                i32::try_from(val).map_err(|_| format!(".eh_frame PC32 overflow: {val}"))?;
            record[rel_off..rel_off + 4].copy_from_slice(&disp32.to_le_bytes());
            Ok(())
        }
        (elf::EM_X86_64, elf::R_X86_64_PC64) | (elf::EM_AARCH64, elf::R_AARCH64_PREL64) => {
            if rel_off.checked_add(8).is_none_or(|end| end > record.len()) {
                return Err(".eh_frame PC64 relocation out of record bounds".into());
            }
            let val = (target_vaddr as i128) + (reloc.addend as i128) - (p as i128);
            let disp64 =
                i64::try_from(val).map_err(|_| format!(".eh_frame PC64 overflow: {val}"))?;
            record[rel_off..rel_off + 8].copy_from_slice(&disp64.to_le_bytes());
            Ok(())
        }
        (elf::EM_X86_64, elf::R_X86_64_64) | (elf::EM_AARCH64, elf::R_AARCH64_ABS64) => {
            if rel_off.checked_add(8).is_none_or(|end| end > record.len()) {
                return Err(".eh_frame ABS64 relocation out of record bounds".into());
            }
            let val = (target_vaddr as i128) + (reloc.addend as i128);
            let val64 = u64::try_from(val)
                .map_err(|_| format!(".eh_frame ABS64 overflow: {val}"))?;
            if is_pie {
                let Some(rel_out) = pie_relatives else {
                    return Err(".eh_frame ABS64 relocation unsupported in PIE".into());
                };
                rel_out.push((p, val64));
            }
            record[rel_off..rel_off + 8].copy_from_slice(&val64.to_le_bytes());
            Ok(())
        }
        (elf::EM_AARCH64, elf::R_AARCH64_ABS32) => {
            if is_pie {
                return Err(".eh_frame R_AARCH64_ABS32 relocation unsupported in PIE".into());
            }
            if rel_off.checked_add(4).is_none_or(|end| end > record.len()) {
                return Err(".eh_frame R_AARCH64_ABS32 relocation out of record bounds".into());
            }
            let val = (target_vaddr as i128) + (reloc.addend as i128);
            let val32 = u32::try_from(val)
                .map_err(|_| format!(".eh_frame R_AARCH64_ABS32 overflow: {val}"))?;
            record[rel_off..rel_off + 4].copy_from_slice(&val32.to_le_bytes());
            Ok(())
        }
        (_, other) => Err(format!(
            "unsupported ELF64 .eh_frame relocation type {other}"
        )),
    }
}

/// Validate delta function uniqueness: non-private functions must be globally unique
/// across primary delta objects (`obj_idx < primary_obj_count`), while driver-delta
/// `STB_LOCAL` private helpers are scoped per object. Any non-private function from an
/// on-demand archive member (`obj_idx >= primary_obj_count`) that duplicates a primary
/// delta or earlier demand definition is returned in the skipped `(obj_idx, func_idx)` set
/// so primary deltas always take precedence over baseline archive code.
pub(crate) type DeltaUniqueness<'a> = (FxHashSet<&'a str>, FxHashSet<(usize, usize)>);
pub(crate) type PerObjFuncAddrMaps = (Vec<FxHashMap<String, u64>>, Vec<FxHashMap<String, u64>>);

pub(crate) fn check_delta_func_uniqueness<'a, O, F: 'a>(
    parsed_objs: &'a [O],
    primary_obj_count: usize,
    funcs_of: impl Fn(&'a O) -> &'a [F],
    name_of: impl Fn(&'a F) -> &'a str,
    is_private: impl Fn(&'a F) -> bool,
) -> Result<DeltaUniqueness<'a>, String> {
    let mut delta_defined_names: FxHashSet<&'a str> = FxHashSet::default();
    let mut demand_claimed_names: FxHashSet<&'a str> = FxHashSet::default();
    let mut skipped_demand: FxHashSet<(usize, usize)> = FxHashSet::default();
    for (obj_idx, obj) in parsed_objs.iter().enumerate() {
        let mut obj_private_names: FxHashSet<&'a str> = FxHashSet::default();
        for (func_idx, func) in funcs_of(obj).iter().enumerate() {
            let name = name_of(func);
            if is_private(func) {
                if !obj_private_names.insert(name) {
                    return Err(format!("duplicate function definition `{name}` in delta object"));
                }
            } else if obj_idx < primary_obj_count {
                if !delta_defined_names.insert(name) {
                    return Err(format!(
                        "duplicate function definition `{name}` across delta objects"
                    ));
                }
            } else if delta_defined_names.contains(name) || !demand_claimed_names.insert(name) {
                skipped_demand.insert((obj_idx, func_idx));
            }
        }
    }
    Ok((delta_defined_names, skipped_demand))
}

/// Build per-object sets of new/private function names (shared new non-private functions
/// union each object's own private helpers) for in-place eligibility checks.
pub(crate) fn build_per_obj_new_func_names<'a, O, F: 'a>(
    parsed_objs: &'a [O],
    funcs_of: impl Fn(&'a O) -> &'a [F],
    name_of: impl Fn(&'a F) -> &'a str,
    is_private: impl Fn(&'a F) -> bool,
    in_base_text: impl Fn(&'a str) -> bool,
) -> Vec<FxHashSet<&'a str>> {
    let shared: FxHashSet<&'a str> = parsed_objs
        .iter()
        .flat_map(|o| funcs_of(o).iter())
        .filter(|f| !is_private(f) && !in_base_text(name_of(f)))
        .map(&name_of)
        .collect();
    parsed_objs
        .iter()
        .map(|o| {
            let mut set = shared.clone();
            for f in funcs_of(o) {
                if is_private(f) {
                    set.insert(name_of(f));
                }
            }
            set
        })
        .collect()
}

/// Overlay each object's private-helper vaddrs onto the shared placed and patched maps
/// so relocations and `.eh_frame` FDEs in object `i` resolve only object `i`'s private helpers.
pub(crate) fn build_per_obj_func_maps(
    shared_placed: &FxHashMap<String, u64>,
    shared_all_patched: &FxHashMap<String, u64>,
    private_per_obj: &[FxHashMap<String, u64>],
) -> PerObjFuncAddrMaps {
    let mut placed = Vec::with_capacity(private_per_obj.len());
    let mut all = Vec::with_capacity(private_per_obj.len());
    for priv_map in private_per_obj {
        let mut p = shared_placed.clone();
        p.extend(priv_map.iter().map(|(k, &v)| (k.clone(), v)));
        let mut a = shared_all_patched.clone();
        a.extend(priv_map.iter().map(|(k, &v)| (k.clone(), v)));
        placed.push(p);
        all.push(a);
    }
    (placed, all)
}

/// Relocate all delta `.eh_frame` CIE and FDE records targeting placed/patched functions,
/// returning the relocated `.eh_frame` bytes and `(initial_loc, fde_vaddr)` pairs for
/// `.eh_frame_hdr` rebuilding.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_relocated_elf_eh_frame(
    parsed_objs: &[ParsedElfObject],
    eh_base_vaddr: u64,
    exe: &Elf64Info,
    local_sec_addrs: &[FxHashMap<SectionIndex, u64>],
    patched_func_vaddrs_per_obj: &[FxHashMap<String, u64>],
    placed_data_addrs: &FxHashMap<String, u64>,
    is_pie: bool,
    pie_relatives: Option<&mut Vec<(u64, u64)>>,
) -> Result<Option<RelocatedEhFrame>, String> {
    let eh_frames: Vec<Option<&ElfObjEhFrame>> =
        parsed_objs.iter().map(|o| o.eh_frame.as_ref()).collect();
    build_relocated_elf_eh_frame_slices(
        &eh_frames,
        eh_base_vaddr,
        exe,
        local_sec_addrs,
        patched_func_vaddrs_per_obj,
        placed_data_addrs,
        is_pie,
        pie_relatives,
    )
}

/// Architecture-neutral variant of [`build_relocated_elf_eh_frame`] shared by
/// x86-64 and AArch64 ELF64 patchers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_relocated_elf_eh_frame_slices(
    eh_frames: &[Option<&ElfObjEhFrame>],
    eh_base_vaddr: u64,
    exe: &Elf64Info,
    local_sec_addrs: &[FxHashMap<SectionIndex, u64>],
    patched_func_vaddrs_per_obj: &[FxHashMap<String, u64>],
    placed_data_addrs: &FxHashMap<String, u64>,
    is_pie: bool,
    mut pie_relatives: Option<&mut Vec<(u64, u64)>>,
) -> Result<Option<RelocatedEhFrame>, String> {
    let mut eh_out: Vec<u8> = Vec::new();
    let mut cie_count = 0u32;
    let mut fde_count = 0u32;
    let mut fde_entries: Vec<(u64, u64)> = Vec::new();

    for (obj_idx, eh_opt) in eh_frames.iter().enumerate() {
        let Some(eh) = *eh_opt else {
            continue;
        };
        let patched_func_vaddrs = &patched_func_vaddrs_per_obj[obj_idx];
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
                ElfEhRelocTarget::SkippedComdat => continue,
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
                            placed_data_addrs,
                            pie_relatives.as_deref_mut(),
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

            let app = fde.fde_encoding & 0x70;
            match (exe.e_machine, pc_reloc.r_type, app) {
                (elf::EM_X86_64, elf::R_X86_64_PC32 | elf::R_X86_64_PC64, DW_EH_PE_PCREL)
                | (
                    elf::EM_X86_64,
                    elf::R_X86_64_64 | elf::R_X86_64_32 | elf::R_X86_64_32S,
                    DW_EH_PE_ABSPTR,
                )
                | (elf::EM_AARCH64, elf::R_AARCH64_PREL32 | elf::R_AARCH64_PREL64, DW_EH_PE_PCREL)
                | (
                    elf::EM_AARCH64,
                    elf::R_AARCH64_ABS64 | elf::R_AARCH64_ABS32,
                    DW_EH_PE_ABSPTR,
                ) => {}
                (_, rt, _) => {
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
                        placed_data_addrs,
                        pie_relatives.as_deref_mut(),
                    )?;
                }
            }
            eh_out.extend_from_slice(&fde_bytes);
            fde_entries.push((target_vaddr, fde_vaddr));
            fde_count += 1;
        }
    }

    if fde_count == 0 {
        return Ok(None);
    }
    eh_out.extend_from_slice(&0u32.to_le_bytes()); // 4-byte zero terminator
    Ok(Some(RelocatedEhFrame {
        bytes: eh_out,
        cie_count,
        fde_count,
        fde_entries,
    }))
}

/// Parse a delta ELF64 object's `.eh_frame` section and its `.rela.eh_frame` relocations,
/// resolving `.text` function targets, local `.rodata`/`.gcc_except_table` sections,
/// external symbols, and skipped COMDAT group entries.
#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_delta_elf_eh_frame(
    obj_idx: usize,
    obj: &ElfFile64<'_, Endianness>,
    eh_idx: SectionIndex,
    dedup: &ElfDedupPlan,
    text_func_ranges: &FxHashMap<SectionIndex, Vec<(usize, usize, String)>>,
    rodata_indices: &FxHashSet<SectionIndex>,
    relro_indices: &FxHashSet<SectionIndex>,
    demand_filter: Option<&crate::elf_demand::ElfDemandFilter>,
) -> Result<ElfObjEhFrame, String> {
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
        let is_fde_pc_begin = parsed.fdes.iter().any(|fde| fde.pc_begin_off == offset);
        let (target, eff_addend) = match rel.target() {
            RelocationTarget::Symbol(sym_idx) => {
                let sym = obj
                    .symbol_by_index(sym_idx)
                    .map_err(|e| format!("invalid .eh_frame reloc symbol index: {e}"))?;
                let skipped_sym = dedup.skipped_symbols.contains(&(obj_idx, sym_idx));
                let skipped_sec = sym
                    .section_index()
                    .is_some_and(|sec_idx| dedup.skipped_sections.contains(&(obj_idx, sec_idx)));
                if skipped_sym || skipped_sec {
                    if is_fde_pc_begin {
                        (ElfEhRelocTarget::SkippedComdat, 0)
                    } else {
                        let name = if sym.kind() != SymbolKind::Section {
                            sym.name().unwrap_or("").to_string()
                        } else {
                            String::new()
                        };
                        let resolved = if !name.is_empty() {
                            Some(name)
                        } else {
                            sym.section_index().and_then(|sec_idx| {
                                dedup.skipped_sec_leaders.get(&(obj_idx, sec_idx)).cloned()
                            })
                        };
                        if let Some(leader) = resolved {
                            (ElfEhRelocTarget::Symbol(leader), addend)
                        } else {
                            (ElfEhRelocTarget::SkippedComdat, 0)
                        }
                    }
                } else if let Some(sec_idx) = sym.section_index() {
                    if demand_filter.is_some_and(|df| !df.keeps_section(sec_idx)) {
                        if !is_fde_pc_begin && sym.kind() != SymbolKind::Section {
                            let name = sym.name().unwrap_or("");
                            if !name.is_empty() {
                                (ElfEhRelocTarget::Symbol(name.to_string()), addend)
                            } else {
                                (ElfEhRelocTarget::SkippedComdat, 0)
                            }
                        } else {
                            (ElfEhRelocTarget::SkippedComdat, 0)
                        }
                    } else if let Some(ranges) = text_func_ranges.get(&sec_idx) {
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
                        } else if demand_filter.is_some() {
                            if !is_fde_pc_begin && sym.kind() != SymbolKind::Section {
                                let name = sym.name().unwrap_or("");
                                if !name.is_empty() {
                                    (ElfEhRelocTarget::Symbol(name.to_string()), addend)
                                } else {
                                    (ElfEhRelocTarget::SkippedComdat, 0)
                                }
                            } else {
                                (ElfEhRelocTarget::SkippedComdat, 0)
                            }
                        } else {
                            return Err(format!(
                                ".eh_frame relocation at {offset:#x} targets .text+{text_off:#x} outside any defined function"
                            ));
                        }
                    } else if rodata_indices.contains(&sec_idx) || relro_indices.contains(&sec_idx) {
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
                if dedup.skipped_sections.contains(&(obj_idx, sec_idx)) {
                    if !is_fde_pc_begin
                        && let Some(leader) = dedup.skipped_sec_leaders.get(&(obj_idx, sec_idx))
                    {
                        (ElfEhRelocTarget::Symbol(leader.clone()), addend)
                    } else {
                        (ElfEhRelocTarget::SkippedComdat, 0)
                    }
                } else if demand_filter.is_some_and(|df| !df.keeps_section(sec_idx)) {
                    (ElfEhRelocTarget::SkippedComdat, 0)
                } else if let Some(ranges) = text_func_ranges.get(&sec_idx) {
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
                    } else if demand_filter.is_some() {
                        (ElfEhRelocTarget::SkippedComdat, 0)
                    } else {
                        return Err(format!(
                            ".eh_frame section relocation at {offset:#x} targets .text+{text_off:#x} outside any defined function"
                        ));
                    }
                } else if rodata_indices.contains(&sec_idx) || relro_indices.contains(&sec_idx) {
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
    Ok(ElfObjEhFrame { parsed, relocs })
}
