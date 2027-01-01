//! On-demand archive member (`.rcgu.o`) reachability filtering for ARM64 Mach-O.
//!
//! Extracts ONLY the transitively reachable functions, read-only data sections, and
//! referenced `__DATA,__const` atom relocations starting from `requested_syms` inside
//! an archive member pulled from a linked `.rlib`, failing closed if any reachable
//! reference touches mutable `__DATA,__data`, `__DATA,__bss`, or local TLV definitions.

use std::collections::VecDeque;

use object::macho;
use rustc_hash::{FxHashMap, FxHashSet};

use super::{
    DataReloc, ObjConstDataSect, ObjFunc, ObjReloc, ObjRelocTarget, ObjRodataSect, ParsedObject,
    cstr_from_fixed, is_const_data_section, is_ignorable_section, is_rodata_section, read_le_u32,
    read_le_u64, tls, unwind,
};

const MAX_DEMAND_FUNCS: usize = 64;

/// Parse an on-demand Mach-O ARM64 archive member, retaining ONLY functions and
/// read-only / `__DATA,__const` atom relocations transitively reachable from
/// `requested_syms`.
pub(super) fn parse_demand_object_file(
    buf: &[u8],
    requested_syms: &[&str],
    require_unwind: bool,
) -> Result<ParsedObject, String> {
    if requested_syms.is_empty() {
        return Err("demand archive object has no requested symbols".into());
    }
    if buf.len() < 32
        || read_le_u32(buf, 0)? != macho::MH_MAGIC_64
        || read_le_u32(buf, 4)? != macho::CPU_TYPE_ARM64
        || read_le_u32(buf, 12)? != macho::MH_OBJECT
    {
        return Err("demand archive member is not an ARM64 Mach-O relocatable object".into());
    }

    let ncmds = read_le_u32(buf, 16)?;
    let mut sections: Vec<(String, String, u64, u64, usize, usize, usize)> = Vec::new();
    let (mut symoff, mut nsyms, mut stroff, mut strsize) = (0usize, 0usize, 0usize, 0usize);
    let mut pos = 32usize;
    for _ in 0..ncmds {
        let cmd = read_le_u32(buf, pos)?;
        let cmdsize = read_le_u32(buf, pos + 4)? as usize;
        match cmd {
            macho::LC_SEGMENT_64 => {
                let nsects = read_le_u32(buf, pos + 64)?;
                let mut spos = pos + 72;
                for _ in 0..nsects {
                    let sectname = cstr_from_fixed(&buf[spos..spos + 16]).to_string();
                    let segname = cstr_from_fixed(&buf[spos + 16..spos + 32]).to_string();
                    let addr = read_le_u64(buf, spos + 32)?;
                    let size = read_le_u64(buf, spos + 40)?;
                    let offset = read_le_u32(buf, spos + 48)? as usize;
                    let reloff = read_le_u32(buf, spos + 56)? as usize;
                    let nreloc = read_le_u32(buf, spos + 60)? as usize;
                    sections.push((segname, sectname, addr, size, offset, reloff, nreloc));
                    spos += 80;
                }
            }
            macho::LC_SYMTAB => {
                symoff = read_le_u32(buf, pos + 8)? as usize;
                nsyms = read_le_u32(buf, pos + 12)? as usize;
                stroff = read_le_u32(buf, pos + 16)? as usize;
                strsize = read_le_u32(buf, pos + 20)? as usize;
            }
            _ => {}
        }
        pos += cmdsize;
    }

    struct ObjSym {
        name: String,
        n_type: u8,
        n_sect: u8,
        n_value: u64,
    }
    if nsyms > 0 && nsyms.checked_mul(16).and_then(|n| symoff.checked_add(n)).is_none_or(|e| e > buf.len()) {
        return Err("demand object LC_SYMTAB out of bounds".into());
    }
    let mut syms = Vec::with_capacity(nsyms);
    for i in 0..nsyms {
        let off = symoff + i * 16;
        let n_strx = read_le_u32(buf, off)? as usize;
        let n_type = buf[off + 4];
        let n_sect = buf[off + 5];
        let n_value = read_le_u64(buf, off + 8)?;
        let name = if (n_type & macho::N_STAB) == 0 {
            let bytes = tls::strtab_cstr_bytes(buf, stroff, strsize, n_strx)
                .ok_or_else(|| format!("demand object symbol {i} invalid strx {n_strx:#x}"))?;
            std::str::from_utf8(bytes)
                .map_err(|_| format!("demand object symbol {i} non-UTF-8 name"))?
                .to_string()
        } else {
            String::new()
        };
        syms.push(ObjSym { name, n_type, n_sect, n_value });
    }

    let has_except_tab = sections
        .iter()
        .any(|(seg, sect, _, sz, ..)| seg == "__TEXT" && sect == "__gcc_except_tab" && *sz > 0);
    let mut text_sect_idx: Option<usize> = None;
    let mut rodata_indices: FxHashSet<usize> = FxHashSet::default();
    let mut const_data_indices: FxHashSet<usize> = FxHashSet::default();
    let mut forbidden_sects: FxHashSet<usize> = FxHashSet::default();

    for (idx, (seg, sect, _addr, size, _offset, _reloff, nreloc)) in sections.iter().enumerate() {
        if seg == "__TEXT" && sect == "__text" {
            if text_sect_idx.replace(idx).is_some() {
                return Err("demand object has multiple __TEXT,__text sections".into());
            }
        } else if is_rodata_section(seg, sect) {
            if *nreloc > 0 {
                forbidden_sects.insert(idx);
            } else {
                rodata_indices.insert(idx);
            }
        } else if is_const_data_section(seg, sect) {
            if *size > 0 {
                const_data_indices.insert(idx);
            }
        } else if is_ignorable_section(seg, sect)
            || (seg == "__TEXT" && sect == "__gcc_except_tab")
            || *size == 0
        {
            // Ignored or handled by ObjUnwindTable.
        } else {
            forbidden_sects.insert(idx);
        }
    }

    let Some(text_idx) = text_sect_idx else {
        return Err("demand archive member lacks __TEXT,__text".into());
    };
    let (_, _, text_addr, text_size, text_off, text_reloff, text_nreloc) = sections[text_idx];
    let text_bytes = buf
        .get(text_off..text_off + text_size as usize)
        .ok_or_else(|| "demand __TEXT,__text out of bounds".to_string())?;
    let text_sect_num = (text_idx + 1) as u8;

    let mut text_defs: Vec<(usize, String, bool)> = Vec::new();
    for s in &syms {
        if (s.n_type & macho::N_STAB) == 0
            && (s.n_type & macho::N_TYPE) == macho::N_SECT
            && s.n_sect == text_sect_num
            && s.n_value >= text_addr
            && s.n_value <= text_addr + text_size
            && !s.name.is_empty()
            && !s.name.starts_with("ltmp")
            && !s.name.starts_with('L')
        {
            text_defs.push(((s.n_value - text_addr) as usize, s.name.clone(), (s.n_type & macho::N_EXT) != 0));
        }
    }
    text_defs.sort_by_key(|(off, ..)| *off);

    let mut func_spans: Vec<(usize, usize, String, bool)> = Vec::with_capacity(text_defs.len());
    let mut name_to_fidx: FxHashMap<String, usize> = FxHashMap::default();
    for i in 0..text_defs.len() {
        let (start, ref name, is_ext) = text_defs[i];
        let end = text_defs[i + 1..]
            .iter()
            .find(|(o, ..)| *o > start)
            .map_or(text_bytes.len(), |(o, ..)| *o);
        let fidx = func_spans.len();
        name_to_fidx.entry(name.clone()).or_insert(fidx);
        func_spans.push((start, end, name.clone(), is_ext));
    }

    // Seed BFS from requested symbols (with or without leading Mach-O `_`).
    let mut kept_fidxs: FxHashSet<usize> = FxHashSet::default();
    let mut func_queue: VecDeque<usize> = VecDeque::new();
    for &req in requested_syms {
        if req.is_empty() {
            continue;
        }
        let hit = name_to_fidx
            .get(req)
            .copied()
            .or_else(|| name_to_fidx.get(&format!("_{req}")).copied())
            .or_else(|| req.strip_prefix('_').and_then(|s| name_to_fidx.get(s).copied()));
        if let Some(fi) = hit
            && kept_fidxs.insert(fi)
        {
            func_queue.push_back(fi);
        }
    }
    if func_queue.is_empty() {
        return Err("requested symbol(s) not defined in Mach-O demand archive member".into());
    }

    // Pre-collect sorted symbol atom boundaries for each `__DATA,__const` section.
    let mut const_atoms: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    for &cidx in &const_data_indices {
        let csect_num = (cidx + 1) as u8;
        let caddr = sections[cidx].2;
        let csize = sections[cidx].3 as usize;
        let mut offs = vec![0usize];
        for s in &syms {
            if (s.n_type & macho::N_STAB) == 0
                && (s.n_type & macho::N_TYPE) == macho::N_SECT
                && s.n_sect == csect_num
                && s.n_value >= caddr
                && s.n_value < caddr + csize as u64
            {
                offs.push((s.n_value - caddr) as usize);
            }
        }
        offs.sort_unstable();
        offs.dedup();
        offs.push(csize);
        const_atoms.insert(cidx, offs);
    }

    let atom_range_for = |cidx: usize, off: usize| -> Option<(usize, usize)> {
        let bounds = const_atoms.get(&cidx)?;
        let idx = match bounds.binary_search(&off) {
            Ok(i) => i.min(bounds.len().saturating_sub(2)),
            Err(i) => i.saturating_sub(1),
        };
        Some((bounds[idx], bounds[idx + 1]))
    };

    // Helper: decode raw relocations of `__TEXT,__text` once (rejecting forbidden only when reached!).
    struct RawTextReloc {
        r_addr: usize,
        r_type: u8,
        r_length: u8,
        r_pcrel: bool,
        target: Result<ObjRelocTarget, String>,
        addend: i64,
        is_tlv: bool,
    }
    let mut raw_text_relocs: Vec<RawTextReloc> = Vec::with_capacity(text_nreloc);
    let mut pending_addend: Option<i64> = None;
    for i in 0..text_nreloc {
        let roff = text_reloff + i * 8;
        let r_address = read_le_u32(buf, roff)? as usize;
        let r_info = read_le_u32(buf, roff + 4)?;
        let r_symbolnum = (r_info & 0x00FF_FFFF) as usize;
        let r_pcrel = ((r_info >> 24) & 1) != 0;
        let r_length = ((r_info >> 25) & 3) as u8;
        let r_extern = ((r_info >> 27) & 1) != 0;
        let r_type = ((r_info >> 28) & 0xF) as u8;
        if r_type == macho::ARM64_RELOC_ADDEND {
            pending_addend = Some((((r_symbolnum as i32) << 8) >> 8) as i64);
            continue;
        }
        let has_addend = pending_addend.is_some();
        let addend = pending_addend.take().unwrap_or(0);
        let is_tlv = tls::is_tlv_reloc(r_type);
        let target = if is_tlv {
            let sym = syms.get(r_symbolnum).map(|s| (s.name.as_str(), s.n_type, s.n_value));
            tls::validate_obj_tlv_reloc(
                r_address, text_bytes.len(), r_type, r_length, r_pcrel, r_extern, has_addend, addend, sym,
            )
        } else if r_extern {
            syms.get(r_symbolnum)
                .ok_or_else(|| format!("demand reloc symbol {r_symbolnum} out of bounds"))
                .and_then(|sym| {
                    if (sym.n_type & macho::N_TYPE) == macho::N_SECT && sym.n_sect > 0 {
                        let sidx = (sym.n_sect - 1) as usize;
                        if forbidden_sects.contains(&sidx) {
                            let (ref seg, ref sect, ..) = sections[sidx];
                            return Err(format!("demand archive symbol reaches unsupported section {seg},{sect}"));
                        }
                        let (_, _, saddr, ..) = sections[sidx];
                        if rodata_indices.contains(&sidx) {
                            Ok(ObjRelocTarget::LocalRodata { sect_idx: sidx, offset: (sym.n_value - saddr) as usize })
                        } else if const_data_indices.contains(&sidx) {
                            Ok(ObjRelocTarget::LocalConstData { sect_idx: sidx, offset: (sym.n_value - saddr) as usize })
                        } else if sidx == text_idx {
                            Ok(ObjRelocTarget::LocalText(sym.name.clone()))
                        } else {
                            Ok(ObjRelocTarget::Symbol(sym.name.clone()))
                        }
                    } else {
                        Ok(ObjRelocTarget::Symbol(sym.name.clone()))
                    }
                })
        } else if r_symbolnum == 0 || r_symbolnum > sections.len() {
            Err(format!("demand non-extern reloc section {r_symbolnum} out of bounds"))
        } else {
            let sidx = r_symbolnum - 1;
            if forbidden_sects.contains(&sidx) {
                let (ref seg, ref sect, ..) = sections[sidx];
                Err(format!("demand archive symbol reaches unsupported section {seg},{sect}"))
            } else if rodata_indices.contains(&sidx) {
                Ok(ObjRelocTarget::LocalRodata { sect_idx: sidx, offset: 0 })
            } else if const_data_indices.contains(&sidx) {
                Ok(ObjRelocTarget::LocalConstData { sect_idx: sidx, offset: 0 })
            } else {
                let (ref seg, ref sect, ..) = sections[sidx];
                Err(format!("demand non-extern reloc targeting {seg},{sect}"))
            }
        };
        raw_text_relocs.push(RawTextReloc { r_addr: r_address, r_type, r_length, r_pcrel, target, addend, is_tlv });
    }

    // BFS over kept functions and kept `__DATA,__const` atoms.
    let mut kept_rodata: FxHashSet<usize> = FxHashSet::default();
    let mut kept_const_atoms: FxHashMap<usize, FxHashSet<(usize, usize)>> = FxHashMap::default();
    let mut atom_queue: VecDeque<(usize, usize, usize)> = VecDeque::new();

    let enqueue_target = |tgt: &ObjRelocTarget,
                          kept_fidxs: &mut FxHashSet<usize>,
                          func_queue: &mut VecDeque<usize>,
                          kept_rodata: &mut FxHashSet<usize>,
                          kept_const_atoms: &mut FxHashMap<usize, FxHashSet<(usize, usize)>>,
                          atom_queue: &mut VecDeque<(usize, usize, usize)>|
     -> Result<(), String> {
        match tgt {
            ObjRelocTarget::LocalRodata { sect_idx, .. } => {
                kept_rodata.insert(*sect_idx);
            }
            ObjRelocTarget::LocalConstData { sect_idx, offset } => {
                if let Some((as_, ae)) = atom_range_for(*sect_idx, *offset)
                    && kept_const_atoms.entry(*sect_idx).or_default().insert((as_, ae))
                {
                    atom_queue.push_back((*sect_idx, as_, ae));
                }
            }
            ObjRelocTarget::LocalText(name) | ObjRelocTarget::Symbol(name) => {
                if let Some(&fi) = name_to_fidx.get(name)
                    && kept_fidxs.insert(fi)
                {
                    if kept_fidxs.len() > MAX_DEMAND_FUNCS {
                        return Err("demand Mach-O archive reachable functions exceed safety cap".into());
                    }
                    func_queue.push_back(fi);
                }
            }
        }
        Ok(())
    };

    // Map each kept `__DATA,__const` section to its decoded relocations inside kept atoms.
    let mut kept_const_relocs: FxHashMap<usize, Vec<DataReloc>> = FxHashMap::default();

    while !func_queue.is_empty() || !atom_queue.is_empty() {
        while let Some(fi) = func_queue.pop_front() {
            let (start, end, ..) = func_spans[fi];
            for rr in &raw_text_relocs {
                if rr.r_addr >= start && rr.r_addr < end {
                    let tgt = rr.target.as_ref().map_err(Clone::clone)?;
                    enqueue_target(
                        tgt,
                        &mut kept_fidxs,
                        &mut func_queue,
                        &mut kept_rodata,
                        &mut kept_const_atoms,
                        &mut atom_queue,
                    )?;
                }
            }
        }
        while let Some((cidx, as_, ae)) = atom_queue.pop_front() {
            let (ref cseg, ref csect, _caddr, csize, coff, creloff, cnreloc) = sections[cidx];
            let cbytes = buf
                .get(coff..coff + csize as usize)
                .ok_or_else(|| format!("demand const data {cseg},{csect} out of bounds"))?;
            for i in 0..cnreloc {
                let roff = creloff + i * 8;
                let r_address = read_le_u32(buf, roff)? as usize;
                if r_address < as_ || r_address >= ae {
                    continue;
                }
                let r_info = read_le_u32(buf, roff + 4)?;
                let r_symbolnum = (r_info & 0x00FF_FFFF) as usize;
                let r_pcrel = ((r_info >> 24) & 1) != 0;
                let r_length = ((r_info >> 25) & 3) as u8;
                let r_extern = ((r_info >> 27) & 1) != 0;
                let r_type = ((r_info >> 28) & 0xF) as u8;
                if r_type != macho::ARM64_RELOC_UNSIGNED || r_length != 3 || r_pcrel {
                    return Err(format!("demand unsupported data reloc in {cseg},{csect}"));
                }
                if (r_address & 7) != 0 || r_address + 8 > cbytes.len() {
                    return Err(format!("demand unaligned data reloc at {r_address:#x}"));
                }
                let inline_val = read_le_u64(cbytes, r_address)?;
                let (tgt, addend) = if r_extern {
                    let sym = syms
                        .get(r_symbolnum)
                        .ok_or_else(|| format!("demand data reloc symbol {r_symbolnum} out of bounds"))?;
                    let tgt = if (sym.n_type & macho::N_TYPE) == macho::N_SECT && sym.n_sect > 0 {
                        let sidx = (sym.n_sect - 1) as usize;
                        if forbidden_sects.contains(&sidx) {
                            let (ref seg, ref sect, ..) = sections[sidx];
                            return Err(format!("demand const data reaches unsupported section {seg},{sect}"));
                        }
                        let (_, _, saddr, ..) = sections[sidx];
                        if rodata_indices.contains(&sidx) {
                            ObjRelocTarget::LocalRodata { sect_idx: sidx, offset: (sym.n_value - saddr) as usize }
                        } else if const_data_indices.contains(&sidx) {
                            ObjRelocTarget::LocalConstData { sect_idx: sidx, offset: (sym.n_value - saddr) as usize }
                        } else if sidx == text_idx {
                            ObjRelocTarget::LocalText(sym.name.clone())
                        } else {
                            ObjRelocTarget::Symbol(sym.name.clone())
                        }
                    } else {
                        ObjRelocTarget::Symbol(sym.name.clone())
                    };
                    (tgt, inline_val as i64)
                } else {
                    if r_symbolnum == 0 || r_symbolnum > sections.len() {
                        return Err(format!("demand non-extern data reloc section {r_symbolnum} out of bounds"));
                    }
                    let sidx = r_symbolnum - 1;
                    if forbidden_sects.contains(&sidx) {
                        let (ref seg, ref sect, ..) = sections[sidx];
                        return Err(format!("demand const data reaches unsupported section {seg},{sect}"));
                    }
                    let (ref seg, ref sect, saddr, ..) = sections[sidx];
                    if inline_val < saddr {
                        return Err(format!("demand data reloc below section {seg},{sect}"));
                    }
                    let off_in_sect = (inline_val - saddr) as usize;
                    let tgt = if rodata_indices.contains(&sidx) {
                        ObjRelocTarget::LocalRodata { sect_idx: sidx, offset: off_in_sect }
                    } else if const_data_indices.contains(&sidx) {
                        ObjRelocTarget::LocalConstData { sect_idx: sidx, offset: off_in_sect }
                    } else if sidx == text_idx {
                        let fname = text_defs
                            .iter()
                            .find(|(o, ..)| *o == off_in_sect)
                            .map(|(_, n, _)| n.clone())
                            .ok_or_else(|| format!("demand data reloc into __text+{off_in_sect:#x} has no symbol"))?;
                        ObjRelocTarget::LocalText(fname)
                    } else {
                        return Err(format!("demand unsupported data reloc targeting {seg},{sect}"));
                    };
                    (tgt, 0i64)
                };
                enqueue_target(
                    &tgt,
                    &mut kept_fidxs,
                    &mut func_queue,
                    &mut kept_rodata,
                    &mut kept_const_atoms,
                    &mut atom_queue,
                )?;
                kept_const_relocs.entry(cidx).or_default().push(DataReloc { offset: r_address, target: tgt, addend });
            }
        }
    }

    let mut ordered_fidxs: Vec<usize> = kept_fidxs.into_iter().collect();
    ordered_fidxs.sort_unstable();
    let mut funcs = Vec::with_capacity(ordered_fidxs.len());
    let mut kept_spans = Vec::with_capacity(ordered_fidxs.len());
    let mut tlv_addrs = Vec::new();
    for fi in ordered_fidxs {
        let (start, end, ref name, is_external) = func_spans[fi];
        let code = text_bytes[start..end].to_vec();
        let mut relocs = Vec::new();
        let mut uses_local_rodata = false;
        let mut uses_local_const_data = false;
        for rr in &raw_text_relocs {
            if rr.r_addr >= start && rr.r_addr < end {
                let target = rr.target.as_ref().map_err(Clone::clone)?.clone();
                if rr.is_tlv {
                    tlv_addrs.push(rr.r_addr);
                }
                if matches!(target, ObjRelocTarget::LocalRodata { .. }) {
                    uses_local_rodata = true;
                }
                if matches!(target, ObjRelocTarget::LocalConstData { .. }) {
                    uses_local_const_data = true;
                }
                relocs.push(ObjReloc {
                    offset: rr.r_addr - start,
                    r_type: rr.r_type,
                    r_length: rr.r_length,
                    r_pcrel: rr.r_pcrel,
                    target,
                    addend: rr.addend,
                });
            }
        }
        kept_spans.push((start, end, name.clone()));
        funcs.push(ObjFunc { name: name.clone(), is_external, code, relocs, uses_local_rodata, uses_local_const_data });
    }
    tls::verify_tlv_relocs_covered(&tlv_addrs, &kept_spans)?;

    let mut ordered_ro: Vec<usize> = kept_rodata.into_iter().collect();
    ordered_ro.sort_unstable();
    let mut rodata_sects = Vec::with_capacity(ordered_ro.len());
    for idx in ordered_ro {
        let (_, _, _, size, offset, ..) = sections[idx];
        let bytes = buf
            .get(offset..offset + size as usize)
            .ok_or_else(|| format!("demand rodata section {idx} out of bounds"))?
            .to_vec();
        rodata_sects.push(ObjRodataSect { sect_idx: idx, bytes });
    }

    let mut ordered_const: Vec<usize> = kept_const_atoms.keys().copied().collect();
    ordered_const.sort_unstable();
    let mut const_data_sects = Vec::with_capacity(ordered_const.len());
    for cidx in ordered_const {
        let (_, _, _, size, offset, ..) = sections[cidx];
        let bytes = buf
            .get(offset..offset + size as usize)
            .ok_or_else(|| format!("demand const data section {cidx} out of bounds"))?
            .to_vec();
        let mut relocs = kept_const_relocs.remove(&cidx).unwrap_or_default();
        relocs.sort_by_key(|r| r.offset);
        const_data_sects.push(ObjConstDataSect { sect_idx: cidx, bytes, relocs });
    }

    let unwind = unwind::ObjUnwindTable::parse_demand(buf, &funcs, &kept_spans, require_unwind || has_except_tab)?;
    Ok(ParsedObject { unwind, funcs, rodata_sects, const_data_sects })
}
