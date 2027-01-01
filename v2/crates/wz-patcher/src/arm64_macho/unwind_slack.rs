//! Zero-shift, ASLR-safe Apple Silicon (`aarch64-apple-darwin`) `__TEXT,__unwind_info`
//! slack publisher for multi-root, size-changing, and LSDA-changing Mach-O hot patches.
//!
//! Apple's `libunwind` resolves every offset in `__TEXT,__unwind_info` relative to
//! `__TEXT` (`dso_base`) or `__TEXT,__unwind_info` (`unwindSectionStart`). Because
//! `__WHIZZLER_P` shares the executable's ASLR slide, placing new LSDA blobs, a sorted
//! slack LSDA index, an explicit regular gap page, chunked regular second-level pages,
//! and an extended first-level index inside `__WHIZZLER_P` requires only an in-place
//! 28-byte header update (or 4-byte in-place LSDA offset update) in `__TEXT,__unwind_info`.

use object::macho;
use rustc_hash::{FxHashMap, FxHashSet};

use super::unwind::{
    ARM64_DWARF, HAS_LSDA, LinkedEntry, MODE_MASK, PERSONALITY_MASK, is_plain_compact_frame,
    linked_entry_with_index,
};
use super::{
    ARM64_NOP, ExeInfo, ObjFunc, ParsedObject, TextSlot, apply_arm64_relocs, cstr_at,
    cstr_from_fixed, read_le_u32, read_le_u64, references_new_func,
};

const UNWIND_SECOND_LEVEL_REGULAR: u32 = 2;
const MAX_REGULAR_ENTRIES_PER_PAGE: usize = 511; // 8B header + 511*8B = 4096B
const INDIRECT_SYMBOL_LOCAL: u32 = 0x8000_0000;
const INDIRECT_SYMBOL_ABS: u32 = 0x4000_0000;

#[derive(Debug, Clone, Copy)]
struct FirstLevelEntry {
    func_off: u32,
    second_level_off: u32,
    lsda_off: u32,
}

#[derive(Debug, Clone)]
struct BasePersonality {
    index_1based: u32,
    got_off: u32,
    slot_vmaddr: u64,
    resolved_addr: Option<u64>,
    resolved_name: Option<String>,
}

pub(super) struct BaseUnwindInfo {
    vmaddr: u64,
    fileoff: usize,
    size: usize,
    header_prefix: [u32; 5],
    orig_entries: Vec<FirstLevelEntry>,
    had_prior_slack: bool,
    personalities: Vec<BasePersonality>,
}

pub(super) struct PendingInPlace {
    pub(super) fileoff: usize,
    pub(super) bytes: Vec<u8>,
}

pub(super) struct PendingPlaced {
    pub(super) obj_idx: usize,
    pub(super) func_idx: usize,
    pub(super) trampoline_from: Option<(u64, usize, usize)>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct InPlaceLsdaPatch {
    lsda_entry_fileoff: usize,
    obj_idx: usize,
    lsda_off: usize,
}

pub(super) struct ClassifiedTargets {
    pub(super) unchanged: usize,
    pub(super) in_place: Vec<PendingInPlace>,
    pub(super) placed: Vec<PendingPlaced>,
    pub(super) in_place_lsdas: Vec<InPlaceLsdaPatch>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct SlackFuncUnwind {
    pub(super) func_vmaddr: u64,
    pub(super) func_len: u32,
    pub(super) obj_idx: usize,
    pub(super) func_idx: usize,
}

pub(super) struct SlackUnwindOutput {
    pub(super) payload: Vec<u8>,
    pub(super) file_patches: Vec<(usize, Vec<u8>)>,
}

fn vaddr_to_slice<'a>(buf: &'a [u8], exe: &ExeInfo, vaddr: u64, len: usize) -> Option<&'a [u8]> {
    for seg in &exe.segments {
        if vaddr >= seg.vmaddr {
            let rel = vaddr - seg.vmaddr;
            if rel.checked_add(len as u64).is_some_and(|e| e <= seg.filesize) {
                let foff = usize::try_from(seg.fileoff.checked_add(rel)?).ok()?;
                return buf.get(foff..foff.checked_add(len)?);
            }
        }
    }
    None
}

fn read_uleb128(buf: &[u8], cur: &mut usize) -> Option<u64> {
    let mut out = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let b = *buf.get(*cur)?;
        *cur += 1;
        let low = (b & 0x7F) as u64;
        if shift == 63 && low > 1 {
            return None;
        }
        out |= low << shift;
        if (b & 0x80) == 0 {
            return Some(out);
        }
        shift += 7;
    }
    None
}

fn skip_sleb128(buf: &[u8], cur: &mut usize) -> Option<()> {
    for _ in 0..10 {
        let b = *buf.get(*cur)?;
        *cur += 1;
        if (b & 0x80) == 0 {
            return Some(());
        }
    }
    None
}

enum ChainedSlot {
    Rebase(u64),
    Bind(String),
}

fn resolve_chained_slot(
    buf: &[u8],
    exe: &ExeInfo,
    cf_off: usize,
    cf_size: usize,
    slot_vmaddr: u64,
) -> Option<ChainedSlot> {
    let cf = buf.get(cf_off..cf_off.checked_add(cf_size)?)?;
    if cf.len() < 28 || read_le_u32(cf, 0).ok()? != 0 {
        return None;
    }
    let starts_off = read_le_u32(cf, 4).ok()? as usize;
    let imports_off = read_le_u32(cf, 8).ok()? as usize;
    let symbols_off = read_le_u32(cf, 12).ok()? as usize;
    let imports_count = read_le_u32(cf, 16).ok()? as usize;
    let imports_format = read_le_u32(cf, 20).ok()?;
    let symbols_format = read_le_u32(cf, 24).ok()?;
    if symbols_format != 0 || starts_off + 4 > cf.len() {
        return None;
    }
    let seg_count = read_le_u32(cf, starts_off).ok()? as usize;
    let seg_idx = exe.segments.iter().position(|s| {
        slot_vmaddr >= s.vmaddr && slot_vmaddr - s.vmaddr + 8 <= s.filesize
    })?;
    if seg_idx >= seg_count {
        return None;
    }
    let seg_rel = read_le_u32(cf, starts_off + 4 + seg_idx * 4).ok()? as usize;
    if seg_rel == 0 {
        return None;
    }
    let soff = starts_off.checked_add(seg_rel)?;
    if soff + 22 > cf.len() {
        return None;
    }
    let page_size = u16::from_le_bytes(cf[soff + 4..soff + 6].try_into().ok()?) as usize;
    let ptr_fmt = u16::from_le_bytes(cf[soff + 6..soff + 8].try_into().ok()?);
    let page_count = u16::from_le_bytes(cf[soff + 20..soff + 22].try_into().ok()?) as usize;
    if page_size == 0 || soff + 22 + page_count * 2 > cf.len() {
        return None;
    }
    let seg = &exe.segments[seg_idx];
    let rel_in_seg = usize::try_from(slot_vmaddr - seg.vmaddr).ok()?;
    let page = rel_in_seg / page_size;
    let target_in_page = rel_in_seg % page_size;
    if page >= page_count {
        return None;
    }
    let ps = u16::from_le_bytes(cf[soff + 22 + page * 2..soff + 24 + page * 2].try_into().ok()?);
    if ps == 0xFFFF || (ps & 0x8000) != 0 {
        return None;
    }
    let import_name = |ordinal: usize| -> Option<String> {
        if ordinal >= imports_count {
            return None;
        }
        let name_off = match imports_format {
            1 => (read_le_u32(cf, imports_off.checked_add(ordinal * 4)?).ok()? >> 9) as usize,
            2 => (read_le_u32(cf, imports_off.checked_add(ordinal * 8)?).ok()? >> 9) as usize,
            3 => (read_le_u64(cf, imports_off.checked_add(ordinal * 16)?).ok()? >> 32) as usize,
            _ => return None,
        };
        let s = cstr_at(cf, symbols_off.checked_add(name_off)?);
        (!s.is_empty()).then(|| s.to_string())
    };

    let page_fileoff = usize::try_from(seg.fileoff).ok()?.checked_add(page * page_size)?;
    let mut cur = ps as usize;
    for _ in 0..page_size {
        if cur + 8 > page_size {
            break;
        }
        let word = read_le_u64(buf, page_fileoff.checked_add(cur)?).ok()?;
        let (next_bytes, decoded) = match ptr_fmt {
            2 | 6 => {
                let bind = (word >> 63) != 0;
                let next = (((word >> 51) & 0xFFF) as usize) * 4;
                let val = if bind {
                    import_name((word & 0x00FF_FFFF) as usize).map(ChainedSlot::Bind)
                } else {
                    let target = word & 0x000F_FFFF_FFFF;
                    Some(ChainedSlot::Rebase(if ptr_fmt == 6 {
                        exe.text_vmaddr.checked_add(target)?
                    } else {
                        target
                    }))
                };
                (next, val)
            }
            1 | 7 | 12 => {
                let auth = (word >> 63) != 0;
                let bind = ((word >> 62) & 1) != 0;
                let next = (((word >> 51) & 0x7FF) as usize) * 8;
                let val = if bind {
                    let ord = if ptr_fmt == 12 { word & 0x00FF_FFFF } else { word & 0xFFFF };
                    import_name(ord as usize).map(ChainedSlot::Bind)
                } else if auth {
                    Some(ChainedSlot::Rebase(exe.text_vmaddr.checked_add(word & 0xFFFF_FFFF)?))
                } else {
                    let target = word & 0x07FF_FFFF_FFFF;
                    Some(ChainedSlot::Rebase(if ptr_fmt == 1 {
                        target
                    } else {
                        exe.text_vmaddr.checked_add(target)?
                    }))
                };
                (next, val)
            }
            _ => return None,
        };
        if cur == target_in_page {
            return decoded;
        }
        if next_bytes == 0 {
            break;
        }
        cur = cur.checked_add(next_bytes)?;
    }
    None
}

fn resolve_dyld_bind_slot(
    stream: &[u8],
    target_seg_idx: usize,
    target_seg_off: u64,
) -> Option<String> {
    let mut cur = 0usize;
    let mut seg_idx = 0usize;
    let mut seg_off = 0u64;
    let mut sym_name = "";
    while cur < stream.len() {
        let b = stream[cur];
        cur += 1;
        let op = b & 0xF0;
        let imm = b & 0x0F;
        match op {
            0x00 => break,
            0x10 | 0x30 | 0x50 => {}
            0x20 => {
                read_uleb128(stream, &mut cur)?;
            }
            0x40 => {
                let nul = stream[cur..].iter().position(|&x| x == 0)?;
                sym_name = std::str::from_utf8(&stream[cur..cur + nul]).unwrap_or("");
                cur += nul + 1;
            }
            0x60 => skip_sleb128(stream, &mut cur)?,
            0x70 => {
                seg_idx = imm as usize;
                seg_off = read_uleb128(stream, &mut cur)?;
            }
            0x80 => seg_off = seg_off.wrapping_add(read_uleb128(stream, &mut cur)?),
            0x90 | 0xA0 | 0xB0 => {
                if seg_idx == target_seg_idx && seg_off == target_seg_off && !sym_name.is_empty() {
                    return Some(sym_name.to_string());
                }
                let extra = match op {
                    0xA0 => read_uleb128(stream, &mut cur)?,
                    0xB0 => (imm as u64) * 8,
                    _ => 0,
                };
                seg_off = seg_off.wrapping_add(8).wrapping_add(extra);
            }
            0xC0 => {
                let count = read_uleb128(stream, &mut cur)?;
                let skip = read_uleb128(stream, &mut cur)?;
                let step = 8u64.checked_add(skip)?;
                if seg_idx == target_seg_idx
                    && count > 0
                    && !sym_name.is_empty()
                    && target_seg_off >= seg_off
                    && (target_seg_off - seg_off).is_multiple_of(step)
                    && (target_seg_off - seg_off) / step < count
                {
                    return Some(sym_name.to_string());
                }
                seg_off = seg_off.wrapping_add(count.wrapping_mul(step));
            }
            _ => break,
        }
    }
    None
}

impl BaseUnwindInfo {
    pub(super) fn parse(buf: &[u8], exe: &ExeInfo) -> Result<Self, String> {
        let mut uw_sect: Option<(u64, usize, usize)> = None;
        let mut got_sects: Vec<(u64, u64, u32)> = Vec::new();
        let (mut symoff, mut nsyms, mut stroff, mut strsize) = (0usize, 0usize, 0usize, 0usize);
        let (mut ind_off, mut n_ind) = (0usize, 0usize);
        let mut chained: Option<(usize, usize)> = None;
        let mut dyld_binds: Vec<(usize, usize)> = Vec::new();

        let mut pos = 32usize;
        for _ in 0..exe.ncmds {
            let cmd = read_le_u32(buf, pos)?;
            let cmdsize = read_le_u32(buf, pos + 4)? as usize;
            match cmd {
                macho::LC_SEGMENT_64 => {
                    let nsects = read_le_u32(buf, pos + 64)?;
                    let mut spos = pos + 72;
                    for _ in 0..nsects {
                        let sect = cstr_from_fixed(&buf[spos..spos + 16]);
                        let seg = cstr_from_fixed(&buf[spos + 16..spos + 32]);
                        let addr = read_le_u64(buf, spos + 32)?;
                        let size = read_le_u64(buf, spos + 40)?;
                        let offset = read_le_u32(buf, spos + 48)? as usize;
                        let flags = read_le_u32(buf, spos + 64)?;
                        let reserved1 = read_le_u32(buf, spos + 68)?;
                        if seg == "__TEXT" && sect == "__unwind_info" {
                            uw_sect = Some((addr, offset, size as usize));
                        } else if (flags & macho::SECTION_TYPE) == macho::S_NON_LAZY_SYMBOL_POINTERS
                        {
                            got_sects.push((addr, size, reserved1));
                        }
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
                    ind_off = read_le_u32(buf, pos + 56)? as usize;
                    n_ind = read_le_u32(buf, pos + 60)? as usize;
                }
                macho::LC_DYLD_CHAINED_FIXUPS => {
                    let off = read_le_u32(buf, pos + 8)? as usize;
                    let sz = read_le_u32(buf, pos + 12)? as usize;
                    if off != 0 && sz >= 28 {
                        chained = Some((off, sz));
                    }
                }
                macho::LC_DYLD_INFO | macho::LC_DYLD_INFO_ONLY => {
                    for (o_pos, s_pos) in [(16usize, 20usize), (24, 28)] {
                        let off = read_le_u32(buf, pos + o_pos)? as usize;
                        let sz = read_le_u32(buf, pos + s_pos)? as usize;
                        if off != 0 && sz != 0 {
                            dyld_binds.push((off, sz));
                        }
                    }
                }
                _ => {}
            }
            pos += cmdsize;
        }

        let (vmaddr, fileoff, size) =
            uw_sect.ok_or_else(|| "executable lacks __TEXT,__unwind_info".to_string())?;
        if size < 28 || fileoff.checked_add(size).is_none_or(|e| e > buf.len()) || vmaddr < exe.text_vmaddr {
            return Err("__TEXT,__unwind_info header out of bounds".into());
        }
        let mut header_prefix = [0u32; 5];
        for (i, slot) in header_prefix.iter_mut().enumerate() {
            *slot = read_le_u32(buf, fileoff + i * 4)?;
        }
        if header_prefix[0] != 1 {
            return Err(format!("unsupported __TEXT,__unwind_info version {}", header_prefix[0]));
        }
        let pers_off = header_prefix[3] as usize;
        let pers_cnt = header_prefix[4] as usize;
        let index_off = read_le_u32(buf, fileoff + 20)? as usize;
        let index_cnt = read_le_u32(buf, fileoff + 24)? as usize;
        if pers_cnt > 3
            || pers_off.checked_add(pers_cnt * 4).is_none_or(|e| e > size)
            || index_cnt < 2
        {
            return Err("invalid __TEXT,__unwind_info personality or index bounds".into());
        }
        let idx_bytes_len = index_cnt
            .checked_mul(12)
            .ok_or_else(|| "__unwind_info index size overflow".to_string())?;
        let idx_va = vmaddr
            .checked_add(index_off as u64)
            .ok_or_else(|| "__unwind_info index vaddr overflow".to_string())?;
        let idx_slice = vaddr_to_slice(buf, exe, idx_va, idx_bytes_len)
            .ok_or_else(|| "__unwind_info first-level index out of bounds".to_string())?;
        let mut raw_entries: Vec<FirstLevelEntry> = Vec::with_capacity(index_cnt);
        for i in 0..index_cnt {
            let e = FirstLevelEntry {
                func_off: read_le_u32(idx_slice, i * 12)?,
                second_level_off: read_le_u32(idx_slice, i * 12 + 4)?,
                lsda_off: read_le_u32(idx_slice, i * 12 + 8)?,
            };
            if let Some(prev) = raw_entries.last()
                && e.func_off <= prev.func_off
            {
                return Err("__unwind_info first-level index is not strictly ascending".into());
            }
            raw_entries.push(e);
        }
        if raw_entries.last().is_none_or(|e| e.second_level_off != 0) {
            return Err("__unwind_info missing terminal sentinel entry".into());
        }

        let (orig_entries, had_prior_slack) = if let Some(gap_idx) = raw_entries
            .iter()
            .position(|e| (e.second_level_off as usize) >= size)
        {
            if gap_idx == 0 {
                return Err("__unwind_info has no base entries before slack".into());
            }
            let mut base = raw_entries[..gap_idx].to_vec();
            base.push(FirstLevelEntry {
                func_off: raw_entries[gap_idx].func_off,
                second_level_off: 0,
                lsda_off: raw_entries[gap_idx].lsda_off,
            });
            (base, true)
        } else {
            (raw_entries, index_off >= size)
        };

        let mut personalities = Vec::with_capacity(pers_cnt);
        for i in 0..pers_cnt {
            let got_off = read_le_u32(buf, fileoff + pers_off + i * 4)?;
            let slot_vmaddr = exe
                .text_vmaddr
                .checked_add(got_off as u64)
                .ok_or_else(|| "personality GOT offset overflow".to_string())?;
            let mut resolved_addr = None;
            let mut resolved_name = None;

            // 1. LC_DYSYMTAB indirect symbol table for __got slots.
            if n_ind > 0 && ind_off + n_ind * 4 <= buf.len() && symoff + nsyms * 16 <= buf.len() {
                for &(gaddr, gsize, r1) in &got_sects {
                    if slot_vmaddr >= gaddr
                        && slot_vmaddr + 8 <= gaddr + gsize
                        && (slot_vmaddr - gaddr).is_multiple_of(8)
                    {
                        let k = ((slot_vmaddr - gaddr) / 8) as usize;
                        if let Some(ii) = (r1 as usize).checked_add(k)
                            && ii < n_ind
                        {
                            let sidx = read_le_u32(buf, ind_off + ii * 4)?;
                            if (sidx & (INDIRECT_SYMBOL_LOCAL | INDIRECT_SYMBOL_ABS)) == 0
                                && (sidx as usize) < nsyms
                            {
                                let noff = symoff + (sidx as usize) * 16;
                                let strx = read_le_u32(buf, noff)? as usize;
                                if let Some(nm) =
                                    super::tls::strtab_cstr_bytes(buf, stroff, strsize, strx)
                                        .and_then(|b| std::str::from_utf8(b).ok())
                                    && !nm.is_empty()
                                {
                                    resolved_name = Some(nm.to_string());
                                }
                                if (buf[noff + 4] & macho::N_TYPE) == macho::N_SECT {
                                    resolved_addr = Some(read_le_u64(buf, noff + 8)?);
                                }
                            }
                        }
                    }
                }
            }

            // 2. LC_DYLD_CHAINED_FIXUPS rebase / bind decoding.
            let mut claimed_by_chained = false;
            if let Some((cf_off, cf_size)) = chained
                && let Some(slot) = resolve_chained_slot(buf, exe, cf_off, cf_size, slot_vmaddr)
            {
                claimed_by_chained = true;
                match slot {
                    ChainedSlot::Rebase(va) => resolved_addr = Some(va),
                    ChainedSlot::Bind(nm) => resolved_name = Some(nm),
                }
            }

            // 3. LC_DYLD_INFO(_ONLY) bind / weak_bind stream lookup.
            if resolved_name.is_none()
                && !dyld_binds.is_empty()
                && let Some(sidx) = exe.segments.iter().position(|s| {
                    slot_vmaddr >= s.vmaddr && slot_vmaddr - s.vmaddr + 8 <= s.filesize
                })
            {
                let seg_off = slot_vmaddr - exe.segments[sidx].vmaddr;
                for &(boff, bsz) in &dyld_binds {
                    if let Some(slice) = buf.get(boff..boff.saturating_add(bsz))
                        && let Some(nm) = resolve_dyld_bind_slot(slice, sidx, seg_off)
                    {
                        resolved_name = Some(nm);
                        break;
                    }
                }
            }

            // 4. Raw 64-bit pointer slot (classic non-chained local rebase).
            if !claimed_by_chained
                && resolved_addr.is_none()
                && resolved_name.is_none()
                && let Some(raw_bytes) = vaddr_to_slice(buf, exe, slot_vmaddr, 8)
            {
                let raw = read_le_u64(raw_bytes, 0)?;
                if raw != 0 {
                    resolved_addr = Some(raw);
                }
            }

            personalities.push(BasePersonality {
                index_1based: (i + 1) as u32,
                got_off,
                slot_vmaddr,
                resolved_addr,
                resolved_name,
            });
        }

        Ok(Self {
            vmaddr,
            fileoff,
            size,
            header_prefix,
            orig_entries,
            had_prior_slack,
            personalities,
        })
    }

    fn match_personality(&self, exe: &ExeInfo, pers_name: &str) -> Option<&BasePersonality> {
        let sym_va = exe.sym_addrs.get(pers_name).copied();
        let got_va = exe.got_addrs.get(pers_name).copied();
        self.personalities.iter().find(|p| {
            p.resolved_name.as_deref() == Some(pers_name)
                || (sym_va.is_some() && p.resolved_addr == sym_va)
                || (got_va.is_some() && Some(p.slot_vmaddr) == got_va)
        })
    }

    fn lookup_linked_entry(&self, buf: &[u8], slot: &TextSlot, base: u64) -> Option<LinkedEntry> {
        let info = buf.get(self.fileoff..self.fileoff + self.size)?;
        let rows: Vec<(u32, u32, u32)> = self
            .orig_entries
            .iter()
            .map(|e| (e.func_off, e.second_level_off, e.lsda_off))
            .collect();
        linked_entry_with_index(info, &rows, slot, base)
    }
}

pub(super) fn verify_objects_unwind(
    parsed_objs: &[ParsedObject],
    strict_unwind: bool,
) -> Result<(), String> {
    if !strict_unwind {
        return Ok(());
    }
    for (idx, obj) in parsed_objs.iter().enumerate() {
        if obj.funcs.is_empty() {
            continue;
        }
        let Some(ut) = &obj.unwind else {
            return Err(format!(
                "require_unwind: delta Mach-O object #{idx} lacks __LD,__compact_unwind"
            ));
        };
        for func in &obj.funcs {
            let ranges = ut.covers_func(func)?;
            for r in ranges {
                if (r.encoding & MODE_MASK) == ARM64_DWARF || r.dwarf_fde_idx.is_some() {
                    return Err(format!(
                        "require_unwind: `{}` uses ARM64_DWARF unwind unsupported in slack",
                        func.name
                    ));
                }
            }
        }
    }
    Ok(())
}

enum InPlaceUnwindStatus {
    Identical,
    UpdateLsda { lsda_entry_fileoff: usize, lsda_off: usize },
    NeedsSlack,
}

fn check_in_place_unwind(
    binary: &[u8],
    exe: &ExeInfo,
    base_unwind: Option<&BaseUnwindInfo>,
    obj: &ParsedObject,
    func: &ObjFunc,
    slot: &TextSlot,
    strict_unwind: bool,
) -> InPlaceUnwindStatus {
    let Some(ut) = &obj.unwind else {
        return if strict_unwind {
            InPlaceUnwindStatus::NeedsSlack
        } else {
            InPlaceUnwindStatus::Identical
        };
    };
    let Ok(ranges) = ut.covers_func(func) else {
        return if strict_unwind {
            InPlaceUnwindStatus::NeedsSlack
        } else {
            InPlaceUnwindStatus::Identical
        };
    };
    if ranges.len() != 1 || (ranges[0].encoding & MODE_MASK) == ARM64_DWARF {
        return InPlaceUnwindStatus::NeedsSlack;
    }
    let range = &ranges[0];
    let Some(base) = base_unwind else {
        return if strict_unwind {
            InPlaceUnwindStatus::NeedsSlack
        } else {
            InPlaceUnwindStatus::Identical
        };
    };
    let Some(linked) = base.lookup_linked_entry(binary, slot, exe.text_vmaddr) else {
        return InPlaceUnwindStatus::NeedsSlack;
    };
    if linked.encoding != range.encoding {
        return InPlaceUnwindStatus::NeedsSlack;
    }
    if let Some(ref pname) = range.personality {
        let Some(p) = base.match_personality(exe, pname) else {
            return InPlaceUnwindStatus::NeedsSlack;
        };
        if linked.personality_index != p.index_1based || linked.personality_off != p.got_off {
            return InPlaceUnwindStatus::NeedsSlack;
        }
    } else if linked.personality_index != 0 {
        return InPlaceUnwindStatus::NeedsSlack;
    }
    if let Some(lsda_off) = range.lsda_off {
        let Some(new_lsda) = ut.lsda_bytes(lsda_off) else {
            return InPlaceUnwindStatus::NeedsSlack;
        };
        let Some(rel_off) = linked.lsda_entry_rel_off else {
            return InPlaceUnwindStatus::NeedsSlack;
        };
        if !linked.exact_start {
            return InPlaceUnwindStatus::NeedsSlack;
        }
        let existing_va = exe.text_vmaddr.checked_add(linked.lsda_off as u64);
        if let Some(va) = existing_va
            && vaddr_to_slice(binary, exe, va, new_lsda.len()) == Some(new_lsda)
        {
            return InPlaceUnwindStatus::Identical;
        }
        let entry_foff = base.fileoff + rel_off;
        if entry_foff + 8 <= binary.len() {
            return InPlaceUnwindStatus::UpdateLsda {
                lsda_entry_fileoff: entry_foff,
                lsda_off,
            };
        }
        return InPlaceUnwindStatus::NeedsSlack;
    }
    if linked.lsda_entry_rel_off.is_some()
        || (!is_plain_compact_frame(range.encoding) && !linked.exact_start)
    {
        return InPlaceUnwindStatus::NeedsSlack;
    }
    InPlaceUnwindStatus::Identical
}

fn pad_in_place_nops(mut relocated: Vec<u8>, slot_size: usize, fileoff: usize, bin_len: usize) -> Vec<u8> {
    if relocated.len() < slot_size
        && (slot_size - relocated.len()).is_multiple_of(4)
        && fileoff.checked_add(slot_size).is_some_and(|e| e <= bin_len)
    {
        while relocated.len() + 4 <= slot_size {
            relocated.extend_from_slice(&ARM64_NOP.to_le_bytes());
        }
    }
    relocated
}

fn is_required_root_name(name: &str, required_roots: &[&str]) -> bool {
    required_roots.iter().any(|&r| {
        !r.is_empty()
            && (name == r
                || name.strip_prefix('_') == Some(r)
                || r.strip_prefix('_') == Some(name))
    })
}

pub(super) fn classify_patch_targets(
    binary: &[u8],
    exe: &ExeInfo,
    base_unwind: Option<&BaseUnwindInfo>,
    parsed_objs: &[ParsedObject],
    primary_obj_count: usize,
    required_roots: &[&str],
    strict_unwind: bool,
) -> Result<ClassifiedTargets, String> {
    if strict_unwind && base_unwind.is_none() {
        return Err("require_unwind: base executable lacks valid __TEXT,__unwind_info".into());
    }
    // In a driver delta (`!required_roots.is_empty()`), non-root `Linkage::Internal`
    // functions (closures, bundled generics, drop/vtable shims) belong exclusively to
    // the delta object's roots. Place them privately in `__WHIZZLER_P` without ever
    // trampolining over same-named base symbols (which may be unrelated 4-byte slots).
    let driver_delta = required_roots.iter().any(|r| !r.is_empty());
    let is_private_helper = |f: &ObjFunc| {
        driver_delta && !f.is_external && !is_required_root_name(&f.name, required_roots)
    };
    let primary_global_names: FxHashSet<&str> = parsed_objs[..primary_obj_count]
        .iter()
        .flat_map(|o| o.funcs.iter())
        .filter(|f| !is_private_helper(f))
        .map(|f| f.name.as_str())
        .collect();
    let new_func_names: FxHashSet<&str> = parsed_objs
        .iter()
        .flat_map(|obj| obj.funcs.iter())
        .filter(|f| is_private_helper(f) || !exe.text_slots.contains_key(&f.name))
        .map(|f| f.name.as_str())
        .collect();

    let mut unchanged = 0usize;
    let mut in_place = Vec::new();
    let mut placed = Vec::new();
    let mut in_place_lsdas = Vec::new();
    let empty_rodata = FxHashMap::default();
    let empty_new_funcs = FxHashMap::default();
    let mut demand_claimed: FxHashSet<&str> = FxHashSet::default();

    for (obj_idx, obj) in parsed_objs.iter().enumerate() {
        let is_demand = obj_idx >= primary_obj_count;
        for (func_idx, func) in obj.funcs.iter().enumerate() {
            if is_private_helper(func) {
                placed.push(PendingPlaced {
                    obj_idx,
                    func_idx,
                    trampoline_from: None,
                });
                continue;
            }
            if is_demand {
                if !primary_global_names.contains(func.name.as_str())
                    && !exe.text_slots.contains_key(&func.name)
                    && demand_claimed.insert(func.name.as_str())
                {
                    placed.push(PendingPlaced {
                        obj_idx,
                        func_idx,
                        trampoline_from: None,
                    });
                }
                continue;
            }
            let Some(slot) = exe.text_slots.get(&func.name) else {
                placed.push(PendingPlaced {
                    obj_idx,
                    func_idx,
                    trampoline_from: None,
                });
                continue;
            };
            if !func.uses_local_rodata
                && !func.uses_local_const_data
                && !references_new_func(func, &new_func_names)
                && func.code.len() <= slot.slot_size
            {
                let mut relocated = func.code.clone();
                match apply_arm64_relocs(
                    &mut relocated,
                    slot.vmaddr,
                    &func.relocs,
                    exe,
                    &empty_rodata,
                    &empty_rodata,
                    &empty_new_funcs,
                    None,
                    Some((binary, slot.fileoff)),
                ) {
                    Ok(()) => {
                        let code_identical = binary
                            .get(slot.fileoff..slot.fileoff + relocated.len())
                            .is_some_and(|ex| ex == relocated.as_slice());
                        match check_in_place_unwind(
                            binary,
                            exe,
                            base_unwind,
                            obj,
                            func,
                            slot,
                            strict_unwind,
                        ) {
                            InPlaceUnwindStatus::Identical => {
                                if code_identical {
                                    unchanged += 1;
                                } else {
                                    in_place.push(PendingInPlace {
                                        fileoff: slot.fileoff,
                                        bytes: pad_in_place_nops(
                                            relocated,
                                            slot.slot_size,
                                            slot.fileoff,
                                            binary.len(),
                                        ),
                                    });
                                }
                                continue;
                            }
                            InPlaceUnwindStatus::UpdateLsda {
                                lsda_entry_fileoff,
                                lsda_off,
                            } => {
                                in_place_lsdas.push(InPlaceLsdaPatch {
                                    lsda_entry_fileoff,
                                    obj_idx,
                                    lsda_off,
                                });
                                if code_identical {
                                    unchanged += 1;
                                } else {
                                    in_place.push(PendingInPlace {
                                        fileoff: slot.fileoff,
                                        bytes: pad_in_place_nops(
                                            relocated,
                                            slot.slot_size,
                                            slot.fileoff,
                                            binary.len(),
                                        ),
                                    });
                                }
                                continue;
                            }
                            InPlaceUnwindStatus::NeedsSlack => {}
                        }
                    }
                    Err(reason)
                        if reason.contains("out of ±128 MiB range")
                            || reason.contains("out of range") => {}
                    Err(reason) => return Err(format!("{}: {reason}", func.name)),
                }
            }
            placed.push(PendingPlaced {
                obj_idx,
                func_idx,
                trampoline_from: Some((slot.vmaddr, slot.fileoff, slot.slot_size)),
            });
        }
    }

    Ok(ClassifiedTargets {
        unchanged,
        in_place,
        placed,
        in_place_lsdas,
    })
}

pub(super) fn estimate_slack_unwind_bytes(
    base_unwind: Option<&BaseUnwindInfo>,
    parsed_objs: &[ParsedObject],
    placed_count: usize,
    in_place_lsda_count: usize,
) -> usize {
    if placed_count == 0 && in_place_lsda_count == 0 {
        return 0;
    }
    let lsda_est: usize = parsed_objs
        .iter()
        .filter_map(|o| o.unwind.as_ref())
        .map(|u| u.lsda_section.len() + u.lsda_atom_bounds.len() * 8 + 16)
        .sum::<usize>()
        + in_place_lsda_count * 16;
    let ranges_est: usize = parsed_objs
        .iter()
        .filter_map(|o| o.unwind.as_ref())
        .map(|u| u.by_func.values().map(Vec::len).sum::<usize>())
        .sum::<usize>()
        .max(placed_count);
    let pages = ranges_est.div_ceil(MAX_REGULAR_ENTRIES_PER_PAGE).max(1);
    let base_idx = base_unwind.map_or(0, |b| b.orig_entries.len());
    lsda_est
        + ranges_est * 8
        + 16
        + pages * 16
        + ranges_est * 8
        + (base_idx + pages + 2) * 12
        + 256
}

fn sec_off_u32(slack_vmaddr: u64, unwind_vmaddr: u64, rel: usize) -> Result<u32, String> {
    let va = slack_vmaddr
        .checked_add(rel as u64)
        .ok_or_else(|| "slack unwind vaddr overflow".to_string())?;
    let diff = va
        .checked_sub(unwind_vmaddr)
        .ok_or_else(|| "slack unwind below __TEXT,__unwind_info".to_string())?;
    u32::try_from(diff).map_err(|_| format!("slack unwind section offset {diff:#x} overflows u32"))
}

fn align_vec(buf: &mut Vec<u8>, align: usize) {
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
}

fn encode_header_28(prefix: &[u32; 5], index_off: u32, index_count: u32) -> Vec<u8> {
    let mut hdr = Vec::with_capacity(28);
    for &w in prefix {
        hdr.extend_from_slice(&w.to_le_bytes());
    }
    hdr.extend_from_slice(&index_off.to_le_bytes());
    hdr.extend_from_slice(&index_count.to_le_bytes());
    hdr
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_slack_unwind_tables(
    base_unwind: Option<&BaseUnwindInfo>,
    exe: &ExeInfo,
    binary: &[u8],
    slack_vmaddr: u64,
    slack_cap: usize,
    slack_funcs: &[SlackFuncUnwind],
    in_place_lsdas: &[InPlaceLsdaPatch],
    parsed_objs: &[ParsedObject],
    strict_unwind: bool,
) -> Result<SlackUnwindOutput, String> {
    if slack_funcs.is_empty() && in_place_lsdas.is_empty() {
        return Ok(SlackUnwindOutput {
            payload: Vec::new(),
            file_patches: Vec::new(),
        });
    }
    let Some(base) = base_unwind else {
        if strict_unwind || !in_place_lsdas.is_empty() {
            return Err("require_unwind: missing base __TEXT,__unwind_info".into());
        }
        return Ok(SlackUnwindOutput {
            payload: Vec::new(),
            file_patches: Vec::new(),
        });
    };

    struct BuiltEntry {
        func_off: u32,
        end_off: u32,
        encoding: u32,
        lsda_src: Option<(usize, usize)>,
    }
    let mut built: Vec<BuiltEntry> = Vec::with_capacity(slack_funcs.len());
    for sf in slack_funcs {
        let obj = &parsed_objs[sf.obj_idx];
        let func = &obj.funcs[sf.func_idx];
        let Some(ut) = &obj.unwind else {
            if strict_unwind {
                return Err(format!(
                    "require_unwind: placed `{}` lacks __LD,__compact_unwind",
                    func.name
                ));
            }
            return Ok(SlackUnwindOutput {
                payload: Vec::new(),
                file_patches: Vec::new(),
            });
        };
        let ranges = match ut.covers_func(func) {
            Ok(r) => r,
            Err(e) if strict_unwind => return Err(e),
            Err(_) => {
                return Ok(SlackUnwindOutput {
                    payload: Vec::new(),
                    file_patches: Vec::new(),
                });
            }
        };
        for r in ranges {
            if (r.encoding & MODE_MASK) == ARM64_DWARF || r.dwarf_fde_idx.is_some() {
                if strict_unwind {
                    return Err(format!(
                        "require_unwind: `{}` uses unsupported ARM64_DWARF unwind mode",
                        func.name
                    ));
                }
                return Ok(SlackUnwindOutput {
                    payload: Vec::new(),
                    file_patches: Vec::new(),
                });
            }
            if r.offset_in_func.checked_add(r.len).is_none_or(|e| e > sf.func_len as usize) {
                return Err(format!("unwind range for `{}` exceeds placed code length", func.name));
            }
            let r_va = sf
                .func_vmaddr
                .checked_add(r.offset_in_func as u64)
                .ok_or_else(|| "slack func vaddr overflow".to_string())?;
            let r_end = r_va
                .checked_add(r.len as u64)
                .ok_or_else(|| "slack func end overflow".to_string())?;
            let func_off = u32::try_from(
                r_va.checked_sub(exe.text_vmaddr)
                    .ok_or_else(|| "slack func below __TEXT".to_string())?,
            )
            .map_err(|_| "slack functionOffset overflows u32".to_string())?;
            let end_off = u32::try_from(
                r_end
                    .checked_sub(exe.text_vmaddr)
                    .ok_or_else(|| "slack func end below __TEXT".to_string())?,
            )
            .map_err(|_| "slack functionEnd overflows u32".to_string())?;

            let mut full_enc = r.encoding & !PERSONALITY_MASK;
            if let Some(ref pname) = r.personality {
                let Some(p) = base.match_personality(exe, pname) else {
                    return Err(format!(
                        "unwind personality `{pname}` not registered in base __TEXT,__unwind_info"
                    ));
                };
                full_enc |= (p.index_1based & 3) << 28;
            }
            if let Some(loff) = r.lsda_off
                && (ut.lsda_bytes(loff).is_none()
                    || (full_enc & HAS_LSDA) == 0
                    || (full_enc & PERSONALITY_MASK) == 0)
            {
                return Err(format!("invalid LSDA/personality metadata for `{}`", func.name));
            }
            built.push(BuiltEntry {
                func_off,
                end_off,
                encoding: full_enc,
                lsda_src: r.lsda_off.map(|o| (sf.obj_idx, o)),
            });
        }
    }
    built.sort_unstable_by_key(|e| e.func_off);
    for w in built.windows(2) {
        if w[0].func_off >= w[1].func_off || w[0].end_off > w[1].func_off {
            return Err("overlapping slack unwind ranges".into());
        }
    }

    let mut payload = Vec::new();
    let mut file_patches: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut lsda_offsets: FxHashMap<(usize, usize), u32> = FxHashMap::default();
    let mut alloc_lsda = |obj_idx: usize, lsda_off: usize, payload: &mut Vec<u8>| -> Result<u32, String> {
        if let Some(&cached) = lsda_offsets.get(&(obj_idx, lsda_off)) {
            return Ok(cached);
        }
        let bytes = parsed_objs[obj_idx]
            .unwind
            .as_ref()
            .and_then(|u| u.lsda_bytes(lsda_off))
            .ok_or_else(|| format!("missing LSDA bytes at {lsda_off:#x}"))?;
        align_vec(payload, 8);
        let rel = payload.len();
        let va = slack_vmaddr
            .checked_add(rel as u64)
            .ok_or_else(|| "slack LSDA vaddr overflow".to_string())?;
        let text_off = u32::try_from(
            va.checked_sub(exe.text_vmaddr)
                .ok_or_else(|| "slack LSDA below __TEXT".to_string())?,
        )
        .map_err(|_| "slack LSDA offset overflows u32".to_string())?;
        payload.extend_from_slice(bytes);
        lsda_offsets.insert((obj_idx, lsda_off), text_off);
        Ok(text_off)
    };

    for ipl in in_place_lsdas {
        if ipl.lsda_entry_fileoff + 8 > binary.len() {
            return Err("in-place LSDA descriptor file offset out of bounds".into());
        }
        let new_off = alloc_lsda(ipl.obj_idx, ipl.lsda_off, &mut payload)?;
        file_patches.push((ipl.lsda_entry_fileoff + 4, new_off.to_le_bytes().to_vec()));
    }

    let mut slack_lsdas: Vec<(u32, u32)> = Vec::new();
    for entry in &built {
        if let Some((oidx, loff)) = entry.lsda_src {
            let lsda_text_off = alloc_lsda(oidx, loff, &mut payload)?;
            slack_lsdas.push((entry.func_off, lsda_text_off));
        }
    }

    if built.is_empty() {
        if base.had_prior_slack {
            align_vec(&mut payload, 4);
            let idx_off = sec_off_u32(slack_vmaddr, base.vmaddr, payload.len())?;
            for e in &base.orig_entries {
                payload.extend_from_slice(&e.func_off.to_le_bytes());
                payload.extend_from_slice(&e.second_level_off.to_le_bytes());
                payload.extend_from_slice(&e.lsda_off.to_le_bytes());
            }
            file_patches.push((
                base.fileoff,
                encode_header_28(&base.header_prefix, idx_off, base.orig_entries.len() as u32),
            ));
        }
        if payload.len() > slack_cap {
            return Err("in-place LSDA slack payload exceeds __WHIZZLER_P capacity".into());
        }
        return Ok(SlackUnwindOutput { payload, file_patches });
    }

    let orig_sentinel = *base
        .orig_entries
        .last()
        .ok_or_else(|| "empty base __unwind_info first-level index".to_string())?;
    if built[0].func_off <= orig_sentinel.func_off {
        return Err(format!(
            "slack functionOffset {:#x} does not follow base sentinel {:#x}",
            built[0].func_off, orig_sentinel.func_off
        ));
    }

    // 1. Sorted slack LSDA index array.
    align_vec(&mut payload, 4);
    let slack_lsda_start_off = sec_off_u32(slack_vmaddr, base.vmaddr, payload.len())?;
    for &(fn_off, lsda_off) in &slack_lsdas {
        payload.extend_from_slice(&fn_off.to_le_bytes());
        payload.extend_from_slice(&lsda_off.to_le_bytes());
    }
    let slack_lsda_end_off = sec_off_u32(slack_vmaddr, base.vmaddr, payload.len())?;

    // 2. Explicit regular gap page covering [orig_sentinel.func_off, built[0].func_off).
    align_vec(&mut payload, 4);
    let gap_page_off = sec_off_u32(slack_vmaddr, base.vmaddr, payload.len())?;
    payload.extend_from_slice(&UNWIND_SECOND_LEVEL_REGULAR.to_le_bytes());
    payload.extend_from_slice(&8u16.to_le_bytes());
    payload.extend_from_slice(&1u16.to_le_bytes());
    payload.extend_from_slice(&orig_sentinel.func_off.to_le_bytes());
    payload.extend_from_slice(&0u32.to_le_bytes());

    // 3. Chunked regular second-level pages for slack functions.
    let mut lsda_cursor = 0usize;
    let mut slack_first_level = Vec::new();
    for chunk in built.chunks(MAX_REGULAR_ENTRIES_PER_PAGE) {
        align_vec(&mut payload, 4);
        let page_off = sec_off_u32(slack_vmaddr, base.vmaddr, payload.len())?;
        let page_lsda_off = slack_lsda_start_off
            .checked_add((lsda_cursor * 8) as u32)
            .ok_or_else(|| "slack LSDA index offset overflow".to_string())?;
        payload.extend_from_slice(&UNWIND_SECOND_LEVEL_REGULAR.to_le_bytes());
        payload.extend_from_slice(&8u16.to_le_bytes());
        payload.extend_from_slice(&(chunk.len() as u16).to_le_bytes());
        for entry in chunk {
            payload.extend_from_slice(&entry.func_off.to_le_bytes());
            payload.extend_from_slice(&entry.encoding.to_le_bytes());
            if entry.lsda_src.is_some() {
                if slack_lsdas.get(lsda_cursor).map(|x| x.0) != Some(entry.func_off) {
                    return Err("slack LSDA cursor desynchronized".into());
                }
                lsda_cursor += 1;
            }
        }
        slack_first_level.push(FirstLevelEntry {
            func_off: chunk[0].func_off,
            second_level_off: page_off,
            lsda_off: page_lsda_off,
        });
    }
    if lsda_cursor != slack_lsdas.len() {
        return Err("unused slack LSDA index entries".into());
    }

    // 4. Extended first-level index table (base pages + gap + slack pages + new sentinel).
    align_vec(&mut payload, 4);
    let new_index_off = sec_off_u32(slack_vmaddr, base.vmaddr, payload.len())?;
    let mut all_first = Vec::with_capacity(base.orig_entries.len() + slack_first_level.len() + 1);
    all_first.extend_from_slice(&base.orig_entries[..base.orig_entries.len() - 1]);
    all_first.push(FirstLevelEntry {
        func_off: orig_sentinel.func_off,
        second_level_off: gap_page_off,
        lsda_off: orig_sentinel.lsda_off,
    });
    all_first.extend_from_slice(&slack_first_level);
    let final_end_off = built.last().map_or(orig_sentinel.func_off, |e| e.end_off);
    all_first.push(FirstLevelEntry {
        func_off: final_end_off,
        second_level_off: 0,
        lsda_off: slack_lsda_end_off,
    });
    for w in all_first.windows(2) {
        if w[0].func_off >= w[1].func_off {
            return Err("rebuilt __unwind_info first-level index not strictly ascending".into());
        }
    }
    for e in &all_first {
        payload.extend_from_slice(&e.func_off.to_le_bytes());
        payload.extend_from_slice(&e.second_level_off.to_le_bytes());
        payload.extend_from_slice(&e.lsda_off.to_le_bytes());
    }

    if payload.len() > slack_cap {
        return Err(format!(
            "slack unwind tables ({}B) exceed __WHIZZLER_P capacity ({slack_cap}B)",
            payload.len()
        ));
    }
    let _ = sec_off_u32(slack_vmaddr, base.vmaddr, payload.len())?;
    let new_index_count = u32::try_from(all_first.len())
        .map_err(|_| "first-level index count overflows u32".to_string())?;
    file_patches.push((
        base.fileoff,
        encode_header_28(&base.header_prefix, new_index_off, new_index_count),
    ));

    Ok(SlackUnwindOutput { payload, file_patches })
}
