//! On-demand archive member (`.rcgu.o`) reachability filtering for ELF64 (AArch64 & x86-64).
//!
//! When a delta `.o` adds a call to a symbol that was dead-stripped from the base
//! executable but lives in a linked `.rlib`, the containing `.rcgu.o` CGU typically
//! holds hundreds of unrelated functions and constants. This module performs a strict,
//! fail-closed BFS from the requested symbol(s) inside that `.rcgu.o` and retains ONLY
//! the transitively reachable functions, read-only/relro sections, and `.eh_frame`
//! dependencies — rejecting immediately if any reachable edge touches mutable `.data`,
//! `.bss`, or TLS sections.

use std::collections::VecDeque;

use object::elf;
use object::read::elf::{ElfFile64, SectionHeader as _};
use object::{
    Endianness, Object as _, ObjectSection as _, ObjectSymbol as _, RelocationTarget, SectionIndex,
    SectionKind, SymbolKind,
};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::aarch64_elf_reloc::is_aarch64_mapping_symbol;
use crate::eh_frame::parse_eh_frame;

/// Maximum reachable functions retained from a single on-demand archive member.
const MAX_DEMAND_FUNCS: usize = 64;
/// Maximum reachable sections retained from a single on-demand archive member.
const MAX_DEMAND_SECTIONS: usize = 512;

/// An on-demand archive member (`.rcgu.o`) pulled from an unchanged linked `.rlib`
/// to satisfy dead-stripped symbol references from a delta object.
#[derive(Debug, Clone, Copy)]
pub struct DemandObject<'a> {
    pub label: &'a str,
    pub bytes: &'a [u8],
    pub requested_syms: &'a [&'a str],
}

/// Reachable subset of sections and `.text` function names within a demand ELF64 `.o`.
#[derive(Debug, Clone)]
pub(crate) struct ElfDemandFilter {
    pub(crate) kept_sections: FxHashSet<SectionIndex>,
    pub(crate) kept_funcs: FxHashSet<String>,
}

impl ElfDemandFilter {
    pub(crate) fn keeps_section(&self, sec: SectionIndex) -> bool {
        self.kept_sections.contains(&sec)
    }

    pub(crate) fn keeps_func(&self, name: &str) -> bool {
        self.kept_funcs.contains(name)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DemandSecClass {
    Text,
    Rodata,
    Relro,
    EhFrame,
    Ignorable,
    Forbidden,
}

fn classify_elf_section(name: &str, kind: SectionKind, sec_len: usize) -> DemandSecClass {
    if name.is_empty() && sec_len == 0 {
        return DemandSecClass::Ignorable;
    }
    if name == ".eh_frame" {
        return if sec_len > 0 { DemandSecClass::EhFrame } else { DemandSecClass::Ignorable };
    }
    if matches!(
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
    {
        return DemandSecClass::Ignorable;
    }
    if kind == SectionKind::Tls
        || kind == SectionKind::UninitializedTls
        || name.starts_with(".tdata")
        || name.starts_with(".tbss")
    {
        return DemandSecClass::Forbidden;
    }
    if kind == SectionKind::Text || name == ".text" || name.starts_with(".text.") {
        return if sec_len > 0 { DemandSecClass::Text } else { DemandSecClass::Ignorable };
    }
    if name == ".data.rel.ro"
        || name.starts_with(".data.rel.ro.")
        || name.starts_with(".data.DW.ref.")
        || name == ".gcc_except_table"
        || name.starts_with(".gcc_except_table.")
        || kind == SectionKind::ReadOnlyDataWithRel
    {
        return if sec_len > 0 { DemandSecClass::Relro } else { DemandSecClass::Ignorable };
    }
    if name == ".rodata"
        || name.starts_with(".rodata.")
        || matches!(kind, SectionKind::ReadOnlyData | SectionKind::ReadOnlyString)
    {
        return if sec_len > 0 { DemandSecClass::Rodata } else { DemandSecClass::Ignorable };
    }
    if sec_len > 0 {
        DemandSecClass::Forbidden
    } else {
        DemandSecClass::Ignorable
    }
}

use crate::x86_64_elf::Elf64Info;
use crate::x86_64_elf_ext::ElfSymIdx;

/// Fast base-executable symbol oracle used by [`compute_elf_demand_filter`] to
/// stop demand BFS traversal at global/weak symbols already unambiguously
/// defined in the base ELF executable (so demand functions bind directly to
/// live base functions and their initialized `.data`/`.bss` globals rather than
/// pulling them from an `.rlib` member).
pub(crate) enum BaseElfSymbols {
    SymIdx(ElfSymIdx),
    Full(FxHashSet<String>),
    Empty,
}

impl BaseElfSymbols {
    pub(crate) fn load(
        binary_path: Option<&std::path::Path>,
        binary: &[u8],
        explicit_symidx: Option<&std::path::Path>,
        require_x86_64: bool,
    ) -> Self {
        let Ok(hdr) = Elf64Info::parse_headers_and_plt_got(binary, require_x86_64) else {
            return Self::Empty;
        };
        let text_vaddr = hdr.text_section().sh_addr;
        if let Some(idx) = ElfSymIdx::load_for_binary(binary_path, binary, &hdr.shdrs, text_vaddr, explicit_symidx) {
            return Self::SymIdx(idx);
        }
        let Ok(full) = Elf64Info::parse(binary, require_x86_64) else {
            return Self::Empty;
        };
        let names = full
            .sym_addrs
            .keys()
            .filter(|k| !full.ambiguous_syms.contains(*k))
            .cloned()
            .collect();
        Self::Full(names)
    }

    pub(crate) fn contains_unambiguous(&self, name: &str) -> bool {
        match self {
            Self::SymIdx(idx) => idx.lookup(name.as_bytes()).is_some_and(|e| !e.ambiguous()),
            Self::Full(set) => set.contains(name),
            Self::Empty => false,
        }
    }
}

/// Compute the minimal transitively reachable `(kept_sections, kept_funcs)` subgraph
/// inside `obj` starting from `requested_syms`. Fails closed on any reachable mutable
/// data/BSS/TLS section or if none of `requested_syms` are defined in `obj`.
pub(crate) fn compute_elf_demand_filter(
    obj: &ElfFile64<'_, Endianness>,
    requested_syms: &[&str],
    base_syms: &BaseElfSymbols,
) -> Result<ElfDemandFilter, String> {
    if requested_syms.is_empty() {
        return Err("demand archive object has no requested symbols".into());
    }

    let mut sec_classes: FxHashMap<SectionIndex, (DemandSecClass, String)> = FxHashMap::default();
    let mut text_sections: Vec<SectionIndex> = Vec::new();
    let mut eh_frame_idx: Option<SectionIndex> = None;

    for sec in obj.sections() {
        if sec.elf_section_header().sh_type(Endianness::Little) == elf::SHT_GROUP {
            sec_classes.insert(sec.index(), (DemandSecClass::Ignorable, ".group".into()));
            continue;
        }
        let name = sec.name().unwrap_or("");
        let data = sec.data().unwrap_or(&[]);
        let sec_len = (sec.size() as usize).max(data.len());
        let cls = classify_elf_section(name, sec.kind(), sec_len);
        if cls == DemandSecClass::Text {
            text_sections.push(sec.index());
        } else if cls == DemandSecClass::EhFrame {
            eh_frame_idx = Some(sec.index());
        }
        sec_classes.insert(sec.index(), (cls, name.to_string()));
    }

    // Build per-section `.text` function ranges `(start, end, name)` and symbol -> location map.
    let mut text_func_ranges: FxHashMap<SectionIndex, Vec<(usize, usize, String)>> =
        FxHashMap::default();
    type TextSpan = (usize, usize, String);
    let mut sym_defs: FxHashMap<String, (SectionIndex, Option<TextSpan>)> =
        FxHashMap::default();

    for &tidx in &text_sections {
        let Ok(sec) = obj.section_by_index(tidx) else { continue };
        let tlen = sec.data().map_or(sec.size() as usize, |d| d.len());
        let mut defs: Vec<(usize, usize, String)> = Vec::new();
        for sym in obj.symbols() {
            if sym.section_index() != Some(tidx)
                || !sym.is_definition()
                || matches!(sym.kind(), SymbolKind::Section | SymbolKind::File | SymbolKind::Label)
            {
                continue;
            }
            let Ok(name) = sym.name() else { continue };
            if name.is_empty() || name.starts_with(".L") || is_aarch64_mapping_symbol(name) {
                continue;
            }
            let start = sym.address() as usize;
            if start <= tlen {
                defs.push((start, sym.size() as usize, name.to_string()));
            }
        }
        defs.sort_by_key(|(off, ..)| *off);
        let mut ranges = Vec::with_capacity(defs.len());
        for i in 0..defs.len() {
            let (start, sz, ref name) = defs[i];
            let next = defs[i + 1..]
                .iter()
                .find(|(o, ..)| *o > start)
                .map_or(tlen, |(o, ..)| *o);
            let end = if sz > 0 { start.saturating_add(sz).min(next) } else { next };
            if end > start && end <= tlen {
                ranges.push((start, end, name.clone()));
                sym_defs
                    .entry(name.clone())
                    .or_insert((tidx, Some((start, end, name.clone()))));
            }
        }
        text_func_ranges.insert(tidx, ranges);
    }

    for sym in obj.symbols() {
        let Some(sidx) = sym.section_index() else { continue };
        if !sym.is_definition() || matches!(sym.kind(), SymbolKind::Section | SymbolKind::File) {
            continue;
        }
        let Ok(name) = sym.name() else { continue };
        if name.is_empty() || name.starts_with(".L") || is_aarch64_mapping_symbol(name) {
            continue;
        }
        if !text_func_ranges.contains_key(&sidx) {
            sym_defs.entry(name.to_string()).or_insert((sidx, None));
        }
    }

    let find_text_func = |sec_idx: SectionIndex, off: usize| -> Option<(usize, usize, String)> {
        let ranges = text_func_ranges.get(&sec_idx)?;
        ranges
            .iter()
            .find(|&&(s, e, _)| off >= s && off < e)
            .or_else(|| ranges.iter().find(|&&(s, e, _)| off >= s && off <= e))
            .cloned()
    };

    let mut kept_sections: FxHashSet<SectionIndex> = FxHashSet::default();
    let mut kept_funcs: FxHashSet<String> = FxHashSet::default();
    let mut visited_work: FxHashSet<(SectionIndex, Option<(usize, usize)>)> = FxHashSet::default();
    let mut queue: VecDeque<(SectionIndex, Option<(usize, usize)>)> = VecDeque::new();

    let enqueue_item = |sec_idx: SectionIndex,
                        func_span: Option<(usize, usize, String)>,
                        sec_classes: &FxHashMap<SectionIndex, (DemandSecClass, String)>,
                        kept_sections: &mut FxHashSet<SectionIndex>,
                        kept_funcs: &mut FxHashSet<String>,
                        visited_work: &mut FxHashSet<(SectionIndex, Option<(usize, usize)>)>,
                        queue: &mut VecDeque<(SectionIndex, Option<(usize, usize)>)>|
     -> Result<(), String> {
        let (cls, sec_name) = sec_classes
            .get(&sec_idx)
            .ok_or_else(|| format!("demand archive references unknown section {:?}", sec_idx))?;
        match cls {
            DemandSecClass::Forbidden => {
                return Err(format!(
                    "demand archive symbol reaches unsupported mutable/TLS section `{sec_name}`"
                ));
            }
            DemandSecClass::Ignorable | DemandSecClass::EhFrame => return Ok(()),
            DemandSecClass::Text | DemandSecClass::Rodata | DemandSecClass::Relro => {}
        }
        kept_sections.insert(sec_idx);
        let range_opt = if let Some((s, e, fname)) = func_span {
            kept_funcs.insert(fname);
            Some((s, e))
        } else {
            None
        };
        if kept_funcs.len() > MAX_DEMAND_FUNCS || kept_sections.len() > MAX_DEMAND_SECTIONS {
            return Err("demand archive reachable subgraph exceeds safety cap".into());
        }
        if visited_work.insert((sec_idx, range_opt)) {
            queue.push_back((sec_idx, range_opt));
        }
        Ok(())
    };

    let mut matched_any = false;
    for &req in requested_syms {
        if req.is_empty() {
            continue;
        }
        let found = sym_defs
            .get(req)
            .or_else(|| req.strip_prefix('_').and_then(|s| sym_defs.get(s)))
            .cloned();
        if let Some((sidx, fspan)) = found {
            matched_any = true;
            enqueue_item(
                sidx,
                fspan,
                &sec_classes,
                &mut kept_sections,
                &mut kept_funcs,
                &mut visited_work,
                &mut queue,
            )?;
        }
    }
    if !matched_any {
        return Err("requested symbol(s) not defined in demand archive member".into());
    }

    let drain_bfs = |queue: &mut VecDeque<(SectionIndex, Option<(usize, usize)>)>,
                     kept_sections: &mut FxHashSet<SectionIndex>,
                     kept_funcs: &mut FxHashSet<String>,
                     visited_work: &mut FxHashSet<(SectionIndex, Option<(usize, usize)>)>|
     -> Result<(), String> {
        while let Some((sec_idx, range_opt)) = queue.pop_front() {
            let Ok(sec) = obj.section_by_index(sec_idx) else { continue };
            for (off_u64, rel) in sec.relocations() {
                let off = off_u64 as usize;
                if let Some((rs, re)) = range_opt
                    && (off < rs || off >= re)
                {
                    continue;
                }
                match rel.target() {
                    RelocationTarget::Symbol(sym_idx) => {
                        let sym = obj
                            .symbol_by_index(sym_idx)
                            .map_err(|e| format!("invalid demand reloc symbol: {e}"))?;
                        // Stop BFS at global/weak symbols already unambiguously
                        // linked into the base ELF executable so demand code binds
                        // directly to live base functions (and their live globals).
                        if sym.kind() != SymbolKind::Section
                            && (sym.is_global() || sym.is_weak())
                            && let Ok(sname) = sym.name()
                            && !sname.is_empty()
                            && !sname.starts_with(".L")
                            && base_syms.contains_unambiguous(sname)
                        {
                            continue;
                        }
                        if let Some(tsec) = sym.section_index() {
                            if text_func_ranges.contains_key(&tsec) {
                                let raw_off = if sym.kind() == SymbolKind::Section {
                                    rel.addend()
                                } else {
                                    sym.address() as i64
                                };
                                let fspan = usize::try_from(raw_off)
                                    .ok()
                                    .and_then(|o| find_text_func(tsec, o))
                                    .or_else(|| {
                                        text_func_ranges
                                            .get(&tsec)
                                            .filter(|v| v.len() == 1)
                                            .map(|v| v[0].clone())
                                    });
                                let Some(fspan) = fspan else {
                                    return Err(format!(
                                        "demand archive .text relocation outside defined function in {:?}",
                                        tsec
                                    ));
                                };
                                enqueue_item(
                                    tsec,
                                    Some(fspan),
                                    &sec_classes,
                                    kept_sections,
                                    kept_funcs,
                                    visited_work,
                                    queue,
                                )?;
                            } else {
                                enqueue_item(
                                    tsec,
                                    None,
                                    &sec_classes,
                                    kept_sections,
                                    kept_funcs,
                                    visited_work,
                                    queue,
                                )?;
                            }
                        } else if let Ok(name) = sym.name()
                            && let Some((tsec, fspan)) = sym_defs.get(name).cloned()
                        {
                            enqueue_item(
                                tsec,
                                fspan,
                                &sec_classes,
                                kept_sections,
                                kept_funcs,
                                visited_work,
                                queue,
                            )?;
                        }
                    }
                    RelocationTarget::Section(tsec) => {
                        if text_func_ranges.contains_key(&tsec) {
                            let fspan = usize::try_from(rel.addend())
                                .ok()
                                .and_then(|o| find_text_func(tsec, o))
                                .or_else(|| {
                                    text_func_ranges
                                        .get(&tsec)
                                        .filter(|v| v.len() == 1)
                                        .map(|v| v[0].clone())
                                });
                            let Some(fspan) = fspan else {
                                return Err(format!(
                                    "demand archive section relocation into {:?} outside defined function",
                                    tsec
                                ));
                            };
                            enqueue_item(
                                tsec,
                                Some(fspan),
                                &sec_classes,
                                kept_sections,
                                kept_funcs,
                                visited_work,
                                queue,
                            )?;
                        } else {
                            enqueue_item(
                                tsec,
                                None,
                                &sec_classes,
                                kept_sections,
                                kept_funcs,
                                visited_work,
                                queue,
                            )?;
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    };

    drain_bfs(&mut queue, &mut kept_sections, &mut kept_funcs, &mut visited_work)?;

    // Retain `.eh_frame` plus any local LSDA / `DW.ref.*` sections referenced by kept FDEs/CIEs.
    if let Some(eh_idx) = eh_frame_idx
        && let Ok(eh_sec) = obj.section_by_index(eh_idx)
        && let Ok(eh_bytes) = eh_sec.data()
        && let Ok(parsed_eh) = parse_eh_frame(eh_bytes)
    {
        let rels: Vec<(usize, RelocationTarget, i64)> = eh_sec
            .relocations()
            .map(|(o, r)| (o as usize, r.target(), r.addend()))
            .collect();
        let mut kept_cies: FxHashSet<usize> = FxHashSet::default();
        let mut kept_fdes: Vec<(usize, usize)> = Vec::new();

        for fde in &parsed_eh.fdes {
            let Some(&(_, tgt, addend)) = rels.iter().find(|&&(o, ..)| o == fde.pc_begin_off) else {
                continue;
            };
            let target_fname = match tgt {
                RelocationTarget::Symbol(sidx) => obj.symbol_by_index(sidx).ok().and_then(|sym| {
                    let tsec = sym.section_index()?;
                    let raw = (sym.address() as i128) + (addend as i128);
                    usize::try_from(raw).ok().and_then(|o| find_text_func(tsec, o)).map(|(_, _, n)| n)
                }),
                RelocationTarget::Section(tsec) => usize::try_from(addend)
                    .ok()
                    .and_then(|o| find_text_func(tsec, o))
                    .map(|(_, _, n)| n),
                _ => None,
            };
            if target_fname.as_deref().is_some_and(|n| kept_funcs.contains(n)) {
                kept_cies.insert(fde.cie_idx);
                kept_fdes.push((fde.start, fde.end));
            }
        }
        if !kept_fdes.is_empty() {
            kept_sections.insert(eh_idx);
            let mut ranges = kept_fdes;
            for cie_idx in kept_cies {
                let cie = &parsed_eh.cies[cie_idx];
                ranges.push((cie.start, cie.end));
            }
            for &(off, tgt, _) in &rels {
                if !ranges.iter().any(|&(s, e)| off >= s && off < e) {
                    continue;
                }
                let local_sec = match tgt {
                    RelocationTarget::Symbol(sidx) => {
                        obj.symbol_by_index(sidx).ok().and_then(|s| s.section_index())
                    }
                    RelocationTarget::Section(tsec) => Some(tsec),
                    _ => None,
                };
                if let Some(tsec) = local_sec
                    && !text_func_ranges.contains_key(&tsec)
                {
                    enqueue_item(
                        tsec,
                        None,
                        &sec_classes,
                        &mut kept_sections,
                        &mut kept_funcs,
                        &mut visited_work,
                        &mut queue,
                    )?;
                }
            }
            drain_bfs(&mut queue, &mut kept_sections, &mut kept_funcs, &mut visited_work)?;
        }
    }

    Ok(ElfDemandFilter { kept_sections, kept_funcs })
}
