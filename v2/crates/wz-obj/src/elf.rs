//! Clean-room ELF64 relocatable object backend (`aarch64` & `x86_64`) built on
//! `object::write::elf::Writer`.

use std::collections::BTreeMap;

use object::elf;
use object::endian::Endianness;
use object::write::StringId;
use object::write::elf::{FileHeader, Rel, SectionHeader, SectionIndex, Sym, SymbolIndex, Writer};
use rustc_hash::FxHashMap;
use wz_target::{Arch, ObjectFormat, TargetSpec};

use crate::dwarf::{DwarfRelocTarget, DwarfSectionKind, build_dwarf};
use crate::eh_frame::{EhRelocTarget, FdeInput, build_eh_frame, build_itanium_lsda};
use crate::fold::PreparedModule;
use crate::leb128::write_uleb128;
use crate::model::{
    DebugFormat, Linkage, ObjSymbolId, ObjectError, ObjectOptions, RelocKind, SectionKind,
    SymbolDecl, SymbolKind, UnwindRecord, Visibility,
};

/// LLVM ELF extension section type for address-significance tables (`.llvm_addrsig`).
pub const SHT_LLVM_ADDRSIG: u32 = 0x6fff_4c03;

struct ElfReloc {
    offset: u64,
    sym_idx: usize, // index into `symbols` Vec
    r_type: u32,
    addend: i64,
}

struct ElfSection {
    name: Vec<u8>,
    sh_type: u32,
    sh_flags: u64,
    align: u64,
    sh_entsize: u64,
    size: u64,
    data: Vec<u8>,
    relocs: Vec<ElfReloc>,
    section_sym_idx: Option<usize>,
}

impl ElfSection {
    fn new(name: Vec<u8>, sh_type: u32, sh_flags: u64, align: u64, sh_entsize: u64) -> Self {
        Self {
            name,
            sh_type,
            sh_flags,
            align,
            sh_entsize,
            size: 0,
            data: Vec::new(),
            relocs: Vec::new(),
            section_sym_idx: None,
        }
    }

    fn append_bytes(&mut self, bytes: &[u8], align: u64) -> Result<u64, ObjectError> {
        if align > self.align {
            self.align = align;
        }
        let align_usize = usize::try_from(align)
            .map_err(|_| ObjectError::EmitError(format!("ELF alignment {align} overflows usize")))?;
        let rem = self.data.len() & (align_usize - 1);
        if rem != 0 {
            let pad = align_usize - rem;
            let padded_len = self.data.len().checked_add(pad).ok_or_else(|| {
                ObjectError::EmitError("ELF section alignment padding overflow".into())
            })?;
            self.data.resize(padded_len, 0);
        }
        let off = self.data.len() as u64;
        self.data.extend_from_slice(bytes);
        self.size = self.data.len() as u64;
        Ok(off)
    }

    fn append_bss(&mut self, len: u64, align: u64) -> Result<u64, ObjectError> {
        if align > self.align {
            self.align = align;
        }
        let mask = align - 1;
        let aligned_off = if (self.size & mask) != 0 {
            let rounded = self
                .size
                .checked_add(mask)
                .ok_or_else(|| ObjectError::EmitError("ELF BSS section alignment overflow".into()))?;
            rounded & !mask
        } else {
            self.size
        };
        let new_size = aligned_off
            .checked_add(len)
            .ok_or_else(|| ObjectError::EmitError("ELF BSS section size overflow".into()))?;
        self.size = new_size;
        Ok(aligned_off)
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum ElfSymSection {
    Undefined,
    Common,
    Section(usize),
}

struct ElfSymbol {
    name: Vec<u8>,
    is_local: bool,
    st_info: u8,
    st_other: u8,
    section: ElfSymSection,
    st_value: u64,
    st_size: u64,
    is_section_sym: bool,
    address_significant: bool,
}

struct ComdatGroup {
    signature_sym_idx: usize,
    section_indices: Vec<usize>,
}

/// Emits a complete ELF64 relocatable object file for `target`.
pub(crate) fn emit_elf(
    target: &TargetSpec,
    module: &PreparedModule<'_>,
    options: &ObjectOptions,
) -> Result<Vec<u8>, ObjectError> {
    let arch = target.arch;
    let mut sections: Vec<ElfSection> = Vec::new();
    let mut symbols: Vec<ElfSymbol> = Vec::new();
    let mut sym_id_to_idx: FxHashMap<ObjSymbolId, usize> = FxHashMap::default();
    let mut standard_sections: FxHashMap<Vec<u8>, usize> = FxHashMap::default();
    let mut comdat_groups: BTreeMap<String, ComdatGroup> = BTreeMap::new();

    // Helper: get or create a shared named section (non-COMDAT).
    let get_or_create_section = |sections: &mut Vec<ElfSection>,
                                 map: &mut FxHashMap<Vec<u8>, usize>,
                                 name: &[u8],
                                 sh_type: u32,
                                 sh_flags: u64,
                                 align: u64,
                                 sh_entsize: u64|
     -> usize {
        if let Some(&idx) = map.get(name) {
            return idx;
        }
        let idx = sections.len();
        sections.push(ElfSection::new(
            name.to_vec(),
            sh_type,
            sh_flags,
            align,
            sh_entsize,
        ));
        map.insert(name.to_vec(), idx);
        idx
    };

    // Helper: ensure a section has an STT_SECTION symbol and return its symbol index.
    let ensure_section_sym = |sections: &mut [ElfSection],
                              symbols: &mut Vec<ElfSymbol>,
                              sec_idx: usize|
     -> usize {
        if let Some(sym_idx) = sections[sec_idx].section_sym_idx {
            return sym_idx;
        }
        let sym_idx = symbols.len();
        symbols.push(ElfSymbol {
            name: Vec::new(),
            is_local: true,
            st_info: (elf::STB_LOCAL << 4) | elf::STT_SECTION,
            st_other: elf::STV_DEFAULT,
            section: ElfSymSection::Section(sec_idx),
            st_value: 0,
            st_size: 0,
            is_section_sym: true,
            address_significant: false,
        });
        sections[sec_idx].section_sym_idx = Some(sym_idx);
        sym_idx
    };

    // 1. Emit defined functions.
    const SHF_GNU_RETAIN: u64 = 0x0020_0000;
    let retained_set: rustc_hash::FxHashSet<ObjSymbolId> =
        module.retained_symbols.iter().copied().collect();
    let mut func_placements: FxHashMap<ObjSymbolId, (usize, u64, u64)> = FxHashMap::default();
    for func in module.functions.iter() {
        let linker_name = func.symbol.linker_name(ObjectFormat::Elf);
        let mut sh_flags = u64::from(elf::SHF_ALLOC | elf::SHF_EXECINSTR);
        if retained_set.contains(&func.symbol.id) {
            sh_flags |= SHF_GNU_RETAIN;
        }
        let sec_idx = if let Some(ref group_name) = func.comdat {
            sh_flags |= u64::from(elf::SHF_GROUP);
            let sec_name = func
                .section_override
                .clone()
                .unwrap_or_else(|| format!(".text.{linker_name}"));
            let idx = sections.len();
            sections.push(ElfSection::new(
                sec_name.into_bytes(),
                elf::SHT_PROGBITS,
                sh_flags,
                u64::from(func.align),
                0,
            ));
            let _ = group_name; // attached below after symbol creation
            idx
        } else if let Some(ref sec_name) = func.section_override {
            let idx = get_or_create_section(
                &mut sections,
                &mut standard_sections,
                sec_name.as_bytes(),
                elf::SHT_PROGBITS,
                sh_flags,
                u64::from(func.align),
                0,
            );
            sections[idx].sh_flags |= sh_flags & SHF_GNU_RETAIN;
            idx
        } else if options.cold_section_split && func.cold {
            let cold_name = format!(".text.unlikely.{linker_name}");
            let idx = sections.len();
            sections.push(ElfSection::new(
                cold_name.into_bytes(),
                elf::SHT_PROGBITS,
                sh_flags,
                u64::from(func.align),
                0,
            ));
            idx
        } else {
            get_or_create_section(
                &mut sections,
                &mut standard_sections,
                b".text",
                elf::SHT_PROGBITS,
                sh_flags,
                u64::from(func.align),
                0,
            )
        };

        let offset = sections[sec_idx].append_bytes(&func.bytes, u64::from(func.align))?;
        let size = func.bytes.len() as u64;
        let sym_idx = push_defined_symbol(
            &mut symbols,
            &func.symbol,
            ElfSymSection::Section(sec_idx),
            offset,
            size,
            func.address_significant,
        );
        sym_id_to_idx.insert(func.symbol.id, sym_idx);
        func_placements.insert(func.symbol.id, (sec_idx, offset, size));

        if let Some(ref group_name) = func.comdat {
            comdat_groups
                .entry(group_name.clone())
                .or_insert_with(|| ComdatGroup {
                    signature_sym_idx: sym_idx,
                    section_indices: Vec::new(),
                })
                .section_indices
                .push(sec_idx);
        }
    }

    // Emit function aliases from safe ICF (zero duplicate bytes!).
    for alias in module.function_aliases.iter() {
        let &(sec_idx, offset, size) = func_placements.get(&alias.target).ok_or_else(|| {
            ObjectError::EmitError(format!("missing target placement for alias {:?}", alias.target))
        })?;
        let sym_idx = push_defined_symbol(
            &mut symbols,
            &alias.symbol,
            ElfSymSection::Section(sec_idx),
            offset,
            size,
            false,
        );
        sym_id_to_idx.insert(alias.symbol.id, sym_idx);
    }

    // 2. Emit defined data objects.
    let mut data_placements: FxHashMap<ObjSymbolId, (usize, u64, u64)> = FxHashMap::default();
    for obj in module.data.iter() {
        if obj.symbol.linkage == Linkage::Common {
            let sym_idx = push_common_symbol(
                &mut symbols,
                &obj.symbol,
                u64::from(obj.align),
                obj.zero_fill_len,
                obj.address_significant,
            );
            sym_id_to_idx.insert(obj.symbol.id, sym_idx);
            continue;
        }

        let linker_name = obj.symbol.linker_name(ObjectFormat::Elf);
        let (default_name, sh_type, mut sh_flags, sh_entsize) =
            elf_data_section_spec(&obj.section, !obj.relocs.is_empty());
        if retained_set.contains(&obj.symbol.id) {
            sh_flags |= SHF_GNU_RETAIN;
        }

        let sec_idx = if obj.comdat.is_some() {
            sh_flags |= u64::from(elf::SHF_GROUP);
            let sec_name = obj
                .section_override
                .clone()
                .unwrap_or_else(|| format!("{default_name}.{linker_name}"));
            let idx = sections.len();
            sections.push(ElfSection::new(
                sec_name.into_bytes(),
                sh_type,
                sh_flags,
                u64::from(obj.align),
                sh_entsize,
            ));
            idx
        } else {
            let sec_name = obj
                .section_override
                .as_deref()
                .unwrap_or(default_name.as_str());
            let idx = get_or_create_section(
                &mut sections,
                &mut standard_sections,
                sec_name.as_bytes(),
                sh_type,
                sh_flags,
                u64::from(obj.align),
                sh_entsize,
            );
            sections[idx].sh_flags |= sh_flags & SHF_GNU_RETAIN;
            idx
        };

        let (offset, size) = if obj.section.is_bss() {
            let off = sections[sec_idx].append_bss(obj.zero_fill_len, u64::from(obj.align))?;
            (off, obj.zero_fill_len)
        } else {
            let off = sections[sec_idx].append_bytes(&obj.bytes, u64::from(obj.align))?;
            (off, obj.bytes.len() as u64)
        };

        let sym_idx = push_defined_symbol(
            &mut symbols,
            &obj.symbol,
            ElfSymSection::Section(sec_idx),
            offset,
            size,
            obj.address_significant,
        );
        sym_id_to_idx.insert(obj.symbol.id, sym_idx);
        data_placements.insert(obj.symbol.id, (sec_idx, offset, size));

        if let Some(ref group_name) = obj.comdat {
            comdat_groups
                .entry(group_name.clone())
                .or_insert_with(|| ComdatGroup {
                    signature_sym_idx: sym_idx,
                    section_indices: Vec::new(),
                })
                .section_indices
                .push(sec_idx);
        }
    }

    // Emit data aliases from fold_rodata.
    for alias in module.data_aliases.iter() {
        let &(sec_idx, offset, size) = data_placements.get(&alias.target).ok_or_else(|| {
            ObjectError::EmitError(format!(
                "missing target placement for data alias {:?}",
                alias.target
            ))
        })?;
        let sym_idx = push_defined_symbol(
            &mut symbols,
            &alias.symbol,
            ElfSymSection::Section(sec_idx),
            offset,
            size,
            false,
        );
        sym_id_to_idx.insert(alias.symbol.id, sym_idx);
    }

    // 3. Emit external symbol declarations.
    for ext in module.extern_symbols.iter() {
        let sym_idx = push_extern_symbol(&mut symbols, ext);
        sym_id_to_idx.insert(ext.id, sym_idx);
    }

    // 4. Attach relocations for functions and data.
    for func in module.functions.iter() {
        let &(sec_idx, base_off, _) = func_placements.get(&func.symbol.id).ok_or_else(|| {
            ObjectError::EmitError(format!("missing function placement {:?}", func.symbol.id))
        })?;
        for reloc in &func.relocs {
            let target_sym = resolve_sym(&sym_id_to_idx, reloc.symbol)?;
            let (r_type, r_addend) =
                map_elf_reloc(func.symbol.id, arch, reloc.kind, reloc.addend)?;
            let abs_off = base_off.checked_add(u64::from(reloc.offset)).ok_or_else(|| {
                ObjectError::EmitError("ELF function relocation offset overflow".into())
            })?;
            sections[sec_idx].relocs.push(ElfReloc {
                offset: abs_off,
                sym_idx: target_sym,
                r_type,
                addend: r_addend,
            });
        }
    }

    for obj in module.data.iter() {
        if obj.relocs.is_empty() {
            continue;
        }
        let &(sec_idx, base_off, _) = data_placements.get(&obj.symbol.id).ok_or_else(|| {
            ObjectError::EmitError(format!("missing data placement {:?}", obj.symbol.id))
        })?;
        for reloc in &obj.relocs {
            let target_sym = resolve_sym(&sym_id_to_idx, reloc.symbol)?;
            let (r_type, r_addend) =
                map_elf_reloc(obj.symbol.id, arch, reloc.kind, reloc.addend)?;
            let abs_off = base_off.checked_add(u64::from(reloc.offset)).ok_or_else(|| {
                ObjectError::EmitError("ELF data relocation offset overflow".into())
            })?;
            sections[sec_idx].relocs.push(ElfReloc {
                offset: abs_off,
                sym_idx: target_sym,
                r_type,
                addend: r_addend,
            });
        }
    }

    // 5. Emit `.gcc_except_table.*` LSDAs and `.eh_frame` when `options.unwind_info` is enabled.
    if options.unwind_info {
        let mut lsda_sec_syms: Vec<usize> = Vec::new();
        let mut fde_inputs: Vec<FdeInput<'_>> = Vec::new();
        let pcrel32_type = match arch {
            Arch::AArch64 => elf::R_AARCH64_PREL32,
            Arch::X86_64 => elf::R_X86_64_PC32,
        };

        for func in module.functions.iter() {
            if let Some(UnwindRecord::DwarfCfi {
                cfi_ops,
                lsda,
                personality,
            }) = func.unwind.as_ref()
            {
                let lsda_index = if let Some(lsda_data) = lsda {
                    let built = build_itanium_lsda(lsda_data, ObjectFormat::Elf);
                    let sec_name = format!(
                        ".gcc_except_table.{}",
                        func.symbol.linker_name(ObjectFormat::Elf)
                    );
                    let sec_idx = sections.len();
                    let mut sec = ElfSection::new(
                        sec_name.into_bytes(),
                        elf::SHT_PROGBITS,
                        u64::from(elf::SHF_ALLOC),
                        4,
                        0,
                    );
                    sec.append_bytes(&built.bytes, 4)?;
                    for r in built.relocs {
                        if let EhRelocTarget::Symbol(sym_id) = r.target {
                            let target_sym = resolve_sym(&sym_id_to_idx, sym_id)?;
                            sec.relocs.push(ElfReloc {
                                offset: u64::from(r.offset),
                                sym_idx: target_sym,
                                r_type: pcrel32_type,
                                addend: r.addend,
                            });
                        }
                    }
                    sections.push(sec);
                    let sec_sym = ensure_section_sym(&mut sections, &mut symbols, sec_idx);
                    let idx = lsda_sec_syms.len();
                    lsda_sec_syms.push(sec_sym);
                    Some(idx)
                } else {
                    None
                };

                let effective_pers = (*personality).or(module.personality);
                fde_inputs.push(FdeInput {
                    func_symbol: func.symbol.id,
                    func_len: func.bytes.len() as u32,
                    cfi_ops,
                    personality: effective_pers,
                    lsda_index,
                });
            }
        }

        if !fde_inputs.is_empty() {
            let built_eh = build_eh_frame(arch, ObjectFormat::Elf, &fde_inputs);
            let mut eh_sec = ElfSection::new(
                b".eh_frame".to_vec(),
                elf::SHT_PROGBITS,
                u64::from(elf::SHF_ALLOC),
                8,
                0,
            );
            eh_sec.append_bytes(&built_eh.bytes, 8)?;
            for r in built_eh.relocs {
                let target_sym = match r.target {
                    EhRelocTarget::Symbol(sym_id) => resolve_sym(&sym_id_to_idx, sym_id)?,
                    EhRelocTarget::Lsda(lsda_idx) => lsda_sec_syms[lsda_idx],
                };
                eh_sec.relocs.push(ElfReloc {
                    offset: u64::from(r.offset),
                    sym_idx: target_sym,
                    r_type: pcrel32_type,
                    addend: r.addend,
                });
            }
            sections.push(eh_sec);
        }
    }

    // 6. Emit DWARF debug sections if enabled.
    let emit_dwarf = matches!(options.debug_format, DebugFormat::Dwarf | DebugFormat::Auto);
    if emit_dwarf && let Some(debug_info) = module.debug_info {
        let built_dwarf = build_dwarf(arch, ObjectFormat::Elf, debug_info, &module.functions, None);
        let mut dwarf_sec_syms: FxHashMap<DwarfSectionKind, usize> = FxHashMap::default();
        let mut dwarf_sec_indices: Vec<usize> = Vec::with_capacity(built_dwarf.sections.len());

        // Pass 1: create sections and section symbols.
        for dsec in &built_dwarf.sections {
            let (sh_flags, sh_entsize) = if dsec.kind == DwarfSectionKind::Str {
                (u64::from(elf::SHF_MERGE | elf::SHF_STRINGS), 1)
            } else {
                (0, 0)
            };
            let sec_idx = sections.len();
            let mut sec = ElfSection::new(
                dsec.kind.elf_coff_name().to_vec(),
                elf::SHT_PROGBITS,
                sh_flags,
                1,
                sh_entsize,
            );
            sec.append_bytes(&dsec.bytes, 1)?;
            sections.push(sec);
            let sym_idx = ensure_section_sym(&mut sections, &mut symbols, sec_idx);
            dwarf_sec_syms.insert(dsec.kind, sym_idx);
            dwarf_sec_indices.push(sec_idx);
        }

        // Pass 2: attach DWARF relocations.
        let (abs64_type, abs32_type) = match arch {
            Arch::AArch64 => (elf::R_AARCH64_ABS64, elf::R_AARCH64_ABS32),
            Arch::X86_64 => (elf::R_X86_64_64, elf::R_X86_64_32),
        };
        for (dsec, sec_idx) in built_dwarf.sections.into_iter().zip(dwarf_sec_indices) {
            for r in dsec.relocs {
                let (sym_idx, r_type, addend) = match r.target {
                    DwarfRelocTarget::CodeAddress { symbol, addend } => {
                        (resolve_sym(&sym_id_to_idx, symbol)?, abs64_type, addend)
                    }
                    DwarfRelocTarget::DebugOffset { section, offset } => {
                        let target_sym = *dwarf_sec_syms.get(&section).ok_or_else(|| {
                            ObjectError::EmitError(format!(
                                "missing DWARF section symbol for {section:?}"
                            ))
                        })?;
                        (target_sym, abs32_type, i64::from(offset))
                    }
                };
                sections[sec_idx].relocs.push(ElfReloc {
                    offset: u64::from(r.offset),
                    sym_idx,
                    r_type,
                    addend,
                });
            }
        }
    }

    // 7. Always emit `.note.GNU-stack` (non-executable stack marker).
    sections.push(ElfSection::new(
        b".note.GNU-stack".to_vec(),
        elf::SHT_PROGBITS,
        0,
        1,
        0,
    ));

    // 7b. Optional non-alloc `.wzir` section (`SHT_PROGBITS | SHF_EXCLUDE`) discarded at link time.
    if let Some(wzir) = module.embedded_wzir
        && !wzir.is_empty()
    {
        let mut wzir_sec = ElfSection::new(
            b".wzir".to_vec(),
            elf::SHT_PROGBITS,
            u64::from(elf::SHF_EXCLUDE),
            1,
            0,
        );
        wzir_sec.append_bytes(wzir, 1)?;
        sections.push(wzir_sec);
    }

    // 8. Serialize via `object::write::elf::Writer` (two-phase reserve & write).
    let rela_names: Vec<Vec<u8>> = sections
        .iter()
        .map(|s| {
            if s.relocs.is_empty() {
                Vec::new()
            } else {
                let mut name = Vec::with_capacity(5 + s.name.len());
                name.extend_from_slice(b".rela");
                name.extend_from_slice(&s.name);
                name
            }
        })
        .collect();

    let mut out = Vec::new();
    let mut writer = Writer::new(Endianness::Little, true, &mut out);
    writer.reserve_file_header();

    // Reserve COMDAT `.group` sections.
    let comdat_list: Vec<&ComdatGroup> = comdat_groups.values().collect();
    let mut comdat_layout: Vec<(usize, StringId)> = Vec::with_capacity(comdat_list.len());
    for group in &comdat_list {
        writer.reserve_section_index();
        let offset = writer.reserve_comdat(group.section_indices.len());
        let str_id = writer.add_section_name(b".group");
        comdat_layout.push((offset, str_id));
    }

    // Reserve standard/custom/unwind/debug sections.
    struct SecLayout {
        index: SectionIndex,
        offset: usize,
        str_id: StringId,
        reloc_offset: usize,
        reloc_str_id: Option<StringId>,
    }
    let mut sec_layouts: Vec<SecLayout> = Vec::with_capacity(sections.len());
    for (sec, rela_name) in sections.iter().zip(rela_names.iter()) {
        let index = writer.reserve_section_index();
        let offset = if sec.sh_type == elf::SHT_NOBITS {
            writer.reserved_len()
        } else {
            writer.reserve(sec.data.len(), sec.align as usize)
        };
        let str_id = writer.add_section_name(&sec.name);
        let reloc_str_id = if !sec.relocs.is_empty() {
            writer.reserve_section_index();
            Some(writer.add_section_name(rela_name))
        } else {
            None
        };
        sec_layouts.push(SecLayout {
            index,
            offset,
            str_id,
            reloc_offset: 0,
            reloc_str_id,
        });
    }

    // Reserve symbol indices (ELF invariant: all STB_LOCAL symbols precede STB_GLOBAL/STB_WEAK).
    let mut sym_indices: Vec<SymbolIndex> = vec![SymbolIndex(0); symbols.len()];
    let mut sym_str_ids: Vec<Option<StringId>> = vec![None; symbols.len()];
    writer.reserve_null_symbol_index();
    for (idx, sym) in symbols.iter().enumerate() {
        if sym.is_local {
            let sh = match sym.section {
                ElfSymSection::Section(s) => Some(sec_layouts[s].index),
                _ => None,
            };
            sym_indices[idx] = writer.reserve_symbol_index(sh);
        }
    }
    let symtab_num_local = writer.symbol_count();
    for (idx, sym) in symbols.iter().enumerate() {
        if !sym.is_local {
            let sh = match sym.section {
                ElfSymSection::Section(s) => Some(sec_layouts[s].index),
                _ => None,
            };
            sym_indices[idx] = writer.reserve_symbol_index(sh);
        }
    }
    for (idx, sym) in symbols.iter().enumerate() {
        if !sym.is_section_sym && !sym.name.is_empty() {
            sym_str_ids[idx] = Some(writer.add_string(&sym.name));
        }
    }

    // Build and reserve `.llvm_addrsig` now that exact `.symtab` indices are known!
    let mut addrsig_bytes = Vec::new();
    let addrsig_layout = if options.emit_addrsig {
        let mut sig_indices: Vec<u32> = symbols
            .iter()
            .enumerate()
            .filter(|(_, s)| s.address_significant)
            .map(|(i, _)| sym_indices[i].0)
            .collect();
        sig_indices.sort_unstable();
        sig_indices.dedup();
        for sym_idx in sig_indices {
            write_uleb128(&mut addrsig_bytes, u64::from(sym_idx));
        }
        let sec_idx = writer.reserve_section_index();
        let offset = writer.reserve(addrsig_bytes.len(), 1);
        let str_id = writer.add_section_name(b".llvm_addrsig");
        Some((sec_idx, offset, str_id))
    } else {
        None
    };

    // Reserve symtab, symtab_shndx, strtab, relocations, shstrtab, and section headers.
    writer.reserve_symtab_section_index();
    writer.reserve_symtab();
    if writer.symtab_shndx_needed() {
        writer.reserve_symtab_shndx_section_index();
    }
    writer.reserve_symtab_shndx();
    writer.reserve_strtab_section_index();
    writer.reserve_strtab();

    for (idx, sec) in sections.iter().enumerate() {
        if !sec.relocs.is_empty() {
            sec_layouts[idx].reloc_offset = writer.reserve_relocations(sec.relocs.len(), true);
        }
    }

    writer.reserve_shstrtab_section_index();
    writer.reserve_shstrtab();
    writer.reserve_section_headers();

    // Phase 2: Write binary output.
    let e_machine = match arch {
        Arch::AArch64 => elf::EM_AARCH64,
        Arch::X86_64 => elf::EM_X86_64,
    };
    let os_abi = if sections.iter().any(|s| (s.sh_flags & SHF_GNU_RETAIN) != 0) {
        elf::ELFOSABI_GNU
    } else {
        elf::ELFOSABI_NONE
    };
    writer
        .write_file_header(&FileHeader {
            os_abi,
            abi_version: 0,
            e_type: elf::ET_REL,
            e_machine,
            e_entry: 0,
            e_flags: 0,
        })
        .map_err(|e| ObjectError::EmitError(e.to_string()))?;

    for group in &comdat_list {
        writer.write_comdat_header();
        for &sec_idx in &group.section_indices {
            writer.write_comdat_entry(sec_layouts[sec_idx].index);
        }
    }

    for sec in &sections {
        if sec.sh_type != elf::SHT_NOBITS {
            writer.write_align(sec.align as usize);
            writer.write(&sec.data);
        }
    }

    if addrsig_layout.is_some() {
        writer.write(&addrsig_bytes);
    }

    // Write `.symtab`.
    writer.write_null_symbol();
    let write_one_sym = |writer: &mut Writer<'_>, idx: usize, sym: &ElfSymbol| {
        let (st_shndx, section) = match sym.section {
            ElfSymSection::Undefined => (elf::SHN_UNDEF, None),
            ElfSymSection::Common => (elf::SHN_COMMON, None),
            ElfSymSection::Section(s) => (0, Some(sec_layouts[s].index)),
        };
        writer.write_symbol(&Sym {
            name: sym_str_ids[idx],
            section,
            st_info: sym.st_info,
            st_other: sym.st_other,
            st_shndx,
            st_value: sym.st_value,
            st_size: sym.st_size,
        });
    };
    for (idx, sym) in symbols.iter().enumerate() {
        if sym.is_local {
            write_one_sym(&mut writer, idx, sym);
        }
    }
    for (idx, sym) in symbols.iter().enumerate() {
        if !sym.is_local {
            write_one_sym(&mut writer, idx, sym);
        }
    }
    writer.write_symtab_shndx();
    writer.write_strtab();

    // Write `.rela.*` sections.
    for sec in &sections {
        if !sec.relocs.is_empty() {
            writer.write_align_relocation();
            for r in &sec.relocs {
                writer.write_relocation(
                    true,
                    &Rel {
                        r_offset: r.offset,
                        r_sym: sym_indices[r.sym_idx].0,
                        r_type: r.r_type,
                        r_addend: r.addend,
                    },
                );
            }
        }
    }

    writer.write_shstrtab();

    // Write section headers.
    writer.write_null_section_header();
    let symtab_index = writer.symtab_index();
    for (group, &(offset, str_id)) in comdat_list.iter().zip(comdat_layout.iter()) {
        writer.write_comdat_section_header(
            str_id,
            symtab_index,
            sym_indices[group.signature_sym_idx],
            offset,
            group.section_indices.len(),
        );
    }
    for (idx, sec) in sections.iter().enumerate() {
        let layout = &sec_layouts[idx];
        writer.write_section_header(&SectionHeader {
            name: Some(layout.str_id),
            sh_type: sec.sh_type,
            sh_flags: sec.sh_flags,
            sh_addr: 0,
            sh_offset: layout.offset as u64,
            sh_size: sec.size,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: sec.align,
            sh_entsize: sec.sh_entsize,
        });
        if let Some(reloc_str_id) = layout.reloc_str_id {
            writer.write_relocation_section_header(
                reloc_str_id,
                layout.index,
                symtab_index,
                layout.reloc_offset,
                sec.relocs.len(),
                true,
            );
        }
    }

    if let Some((_, offset, str_id)) = addrsig_layout {
        writer.write_section_header(&SectionHeader {
            name: Some(str_id),
            sh_type: SHT_LLVM_ADDRSIG,
            sh_flags: u64::from(elf::SHF_EXCLUDE),
            sh_addr: 0,
            sh_offset: offset as u64,
            sh_size: addrsig_bytes.len() as u64,
            sh_link: symtab_index.0,
            sh_info: 0,
            sh_addralign: 1,
            sh_entsize: 0,
        });
    }

    writer.write_symtab_section_header(symtab_num_local);
    writer.write_symtab_shndx_section_header();
    writer.write_strtab_section_header();
    writer.write_shstrtab_section_header();

    Ok(out)
}

fn push_defined_symbol(
    symbols: &mut Vec<ElfSymbol>,
    decl: &SymbolDecl,
    section: ElfSymSection,
    st_value: u64,
    st_size: u64,
    address_significant: bool,
) -> usize {
    let st_bind = match decl.linkage {
        Linkage::Local => elf::STB_LOCAL,
        Linkage::Weak => elf::STB_WEAK,
        _ => elf::STB_GLOBAL,
    };
    let st_type = match decl.kind {
        SymbolKind::Function => elf::STT_FUNC,
        SymbolKind::Data => elf::STT_OBJECT,
        SymbolKind::Tls => elf::STT_TLS,
    };
    let st_other = map_elf_visibility(decl.visibility);
    let idx = symbols.len();
    symbols.push(ElfSymbol {
        name: decl.linker_name(ObjectFormat::Elf).into_bytes(),
        is_local: st_bind == elf::STB_LOCAL,
        st_info: (st_bind << 4) | st_type,
        st_other,
        section,
        st_value,
        st_size,
        is_section_sym: false,
        address_significant,
    });
    idx
}

fn push_common_symbol(
    symbols: &mut Vec<ElfSymbol>,
    decl: &SymbolDecl,
    align: u64,
    size: u64,
    address_significant: bool,
) -> usize {
    let st_other = map_elf_visibility(decl.visibility);
    let idx = symbols.len();
    symbols.push(ElfSymbol {
        name: decl.linker_name(ObjectFormat::Elf).into_bytes(),
        is_local: false,
        st_info: (elf::STB_GLOBAL << 4) | elf::STT_COMMON,
        st_other,
        section: ElfSymSection::Common,
        st_value: align,
        st_size: size,
        is_section_sym: false,
        address_significant,
    });
    idx
}

fn push_extern_symbol(symbols: &mut Vec<ElfSymbol>, decl: &SymbolDecl) -> usize {
    let st_bind = if decl.linkage == Linkage::ExternalWeak || decl.weak_import {
        elf::STB_WEAK
    } else {
        elf::STB_GLOBAL
    };
    let st_type = match decl.kind {
        SymbolKind::Tls => elf::STT_TLS,
        SymbolKind::Function | SymbolKind::Data => elf::STT_NOTYPE,
    };
    let st_other = map_elf_visibility(decl.visibility);
    let idx = symbols.len();
    symbols.push(ElfSymbol {
        name: decl.linker_name(ObjectFormat::Elf).into_bytes(),
        is_local: false,
        st_info: (st_bind << 4) | st_type,
        st_other,
        section: ElfSymSection::Undefined,
        st_value: 0,
        st_size: 0,
        is_section_sym: false,
        address_significant: false,
    });
    idx
}

fn map_elf_visibility(vis: Visibility) -> u8 {
    match vis {
        Visibility::Default => elf::STV_DEFAULT,
        Visibility::Hidden => elf::STV_HIDDEN,
        Visibility::Protected => elf::STV_PROTECTED,
    }
}

fn elf_data_section_spec(section: &SectionKind, has_relocs: bool) -> (String, u32, u64, u64) {
    match section {
        SectionKind::Rodata => (".rodata".into(), elf::SHT_PROGBITS, u64::from(elf::SHF_ALLOC), 0),
        SectionKind::RodataCString if !has_relocs => (
            ".rodata.str1.1".into(),
            elf::SHT_PROGBITS,
            u64::from(elf::SHF_ALLOC | elf::SHF_MERGE | elf::SHF_STRINGS),
            1,
        ),
        SectionKind::Literal4 if !has_relocs => (
            ".rodata.cst4".into(),
            elf::SHT_PROGBITS,
            u64::from(elf::SHF_ALLOC | elf::SHF_MERGE),
            4,
        ),
        SectionKind::Literal8 if !has_relocs => (
            ".rodata.cst8".into(),
            elf::SHT_PROGBITS,
            u64::from(elf::SHF_ALLOC | elf::SHF_MERGE),
            8,
        ),
        SectionKind::Literal16 if !has_relocs => (
            ".rodata.cst16".into(),
            elf::SHT_PROGBITS,
            u64::from(elf::SHF_ALLOC | elf::SHF_MERGE),
            16,
        ),
        SectionKind::RodataCString
        | SectionKind::Literal4
        | SectionKind::Literal8
        | SectionKind::Literal16 => (
            ".rodata".into(),
            elf::SHT_PROGBITS,
            u64::from(elf::SHF_ALLOC),
            0,
        ),
        SectionKind::DataRelRo => (
            ".data.rel.ro".into(),
            elf::SHT_PROGBITS,
            u64::from(elf::SHF_ALLOC | elf::SHF_WRITE),
            0,
        ),
        SectionKind::Data => (
            ".data".into(),
            elf::SHT_PROGBITS,
            u64::from(elf::SHF_ALLOC | elf::SHF_WRITE),
            0,
        ),
        SectionKind::Bss => (
            ".bss".into(),
            elf::SHT_NOBITS,
            u64::from(elf::SHF_ALLOC | elf::SHF_WRITE),
            0,
        ),
        SectionKind::TlsData => (
            ".tdata".into(),
            elf::SHT_PROGBITS,
            u64::from(elf::SHF_ALLOC | elf::SHF_WRITE | elf::SHF_TLS),
            0,
        ),
        SectionKind::TlsBss => (
            ".tbss".into(),
            elf::SHT_NOBITS,
            u64::from(elf::SHF_ALLOC | elf::SHF_WRITE | elf::SHF_TLS),
            0,
        ),
        SectionKind::InitArray => (
            ".init_array".into(),
            elf::SHT_INIT_ARRAY,
            u64::from(elf::SHF_ALLOC | elf::SHF_WRITE),
            0,
        ),
        SectionKind::FiniArray => (
            ".fini_array".into(),
            elf::SHT_FINI_ARRAY,
            u64::from(elf::SHF_ALLOC | elf::SHF_WRITE),
            0,
        ),
        SectionKind::Custom(name) => (
            name.clone(),
            elf::SHT_PROGBITS,
            u64::from(elf::SHF_ALLOC | elf::SHF_WRITE),
            0,
        ),
        SectionKind::Text | SectionKind::TextCold => (
            ".text".into(),
            elf::SHT_PROGBITS,
            u64::from(elf::SHF_ALLOC | elf::SHF_EXECINSTR),
            0,
        ),
    }
}

fn resolve_sym(
    map: &FxHashMap<ObjSymbolId, usize>,
    id: ObjSymbolId,
) -> Result<usize, ObjectError> {
    map.get(&id).copied().ok_or_else(|| {
        ObjectError::UnresolvedSymbol {
            symbol: id,
            context: "ELF relocation emission".into(),
        }
    })
}

fn map_elf_reloc(
    owner: ObjSymbolId,
    arch: Arch,
    kind: RelocKind,
    addend: i64,
) -> Result<(u32, i64), ObjectError> {
    let sub_bias = |bias: i64| -> Result<i64, ObjectError> {
        addend.checked_sub(bias).ok_or_else(|| {
            ObjectError::InvalidRelocationAddend {
                symbol: owner,
                kind,
                addend,
                reason: format!("addend underflows when subtracting ELF PC-relative bias {bias}"),
            }
        })
    };

    let pair = match (arch, kind) {
        // AArch64 ELF64 relocations
        (Arch::AArch64, RelocKind::Abs64) => (elf::R_AARCH64_ABS64, addend),
        (Arch::AArch64, RelocKind::Abs32) => (elf::R_AARCH64_ABS32, addend),
        (Arch::AArch64, RelocKind::PcRel32) => (elf::R_AARCH64_PREL32, addend),
        (Arch::AArch64, RelocKind::Arm64Branch26) => (elf::R_AARCH64_JUMP26, addend),
        (Arch::AArch64, RelocKind::Arm64Call26) => (elf::R_AARCH64_CALL26, addend),
        (Arch::AArch64, RelocKind::Arm64Page21) => (elf::R_AARCH64_ADR_PREL_PG_HI21, addend),
        (Arch::AArch64, RelocKind::Arm64PageOff12) => (elf::R_AARCH64_ADD_ABS_LO12_NC, addend),
        (Arch::AArch64, RelocKind::Arm64PageOff12LdSt1) => {
            (elf::R_AARCH64_LDST8_ABS_LO12_NC, addend)
        }
        (Arch::AArch64, RelocKind::Arm64PageOff12LdSt2) => {
            (elf::R_AARCH64_LDST16_ABS_LO12_NC, addend)
        }
        (Arch::AArch64, RelocKind::Arm64PageOff12LdSt4) => {
            (elf::R_AARCH64_LDST32_ABS_LO12_NC, addend)
        }
        (Arch::AArch64, RelocKind::Arm64PageOff12LdSt8) => {
            (elf::R_AARCH64_LDST64_ABS_LO12_NC, addend)
        }
        (Arch::AArch64, RelocKind::Arm64PageOff12LdSt16) => {
            (elf::R_AARCH64_LDST128_ABS_LO12_NC, addend)
        }
        (Arch::AArch64, RelocKind::Arm64GotLoadPage21) => (elf::R_AARCH64_ADR_GOT_PAGE, addend),
        (Arch::AArch64, RelocKind::Arm64GotLoadPageOff12) => {
            (elf::R_AARCH64_LD64_GOT_LO12_NC, addend)
        }
        (Arch::AArch64, RelocKind::Arm64TlsGdPage21) => {
            (elf::R_AARCH64_TLSDESC_ADR_PAGE21, addend)
        }
        (Arch::AArch64, RelocKind::Arm64TlsGdPageOff12) => {
            (elf::R_AARCH64_TLSDESC_LD64_LO12, addend)
        }
        (Arch::AArch64, RelocKind::Arm64TlsGdAddLo12) => {
            (elf::R_AARCH64_TLSDESC_ADD_LO12, addend)
        }
        (Arch::AArch64, RelocKind::Arm64TlsGdCall) => (elf::R_AARCH64_TLSDESC_CALL, addend),
        (Arch::AArch64, RelocKind::Arm64TlsIePage21) => {
            (elf::R_AARCH64_TLSIE_ADR_GOTTPREL_PAGE21, addend)
        }
        (Arch::AArch64, RelocKind::Arm64TlsIePageOff12) => {
            (elf::R_AARCH64_TLSIE_LD64_GOTTPREL_LO12_NC, addend)
        }
        (Arch::AArch64, RelocKind::Arm64TlsLeHi12) => {
            (elf::R_AARCH64_TLSLE_ADD_TPREL_HI12, addend)
        }
        (Arch::AArch64, RelocKind::Arm64TlsLeLo12) => {
            (elf::R_AARCH64_TLSLE_ADD_TPREL_LO12_NC, addend)
        }

        // x86-64 ELF64 relocations
        (Arch::X86_64, RelocKind::Abs64) => (elf::R_X86_64_64, addend),
        (Arch::X86_64, RelocKind::Abs32) => (elf::R_X86_64_32, addend),
        (Arch::X86_64, RelocKind::Abs32Signed) => (elf::R_X86_64_32S, addend),
        (Arch::X86_64, RelocKind::PcRel32) => (elf::R_X86_64_PC32, addend),
        (Arch::X86_64, RelocKind::PcRel32Off1) => (elf::R_X86_64_PC32, sub_bias(5)?),
        (Arch::X86_64, RelocKind::PcRel32Off2) => (elf::R_X86_64_PC32, sub_bias(6)?),
        (Arch::X86_64, RelocKind::PcRel32Off3) => (elf::R_X86_64_PC32, sub_bias(7)?),
        (Arch::X86_64, RelocKind::PcRel32Off4) => (elf::R_X86_64_PC32, sub_bias(8)?),
        (Arch::X86_64, RelocKind::PcRel32Off5) => (elf::R_X86_64_PC32, sub_bias(9)?),
        (Arch::X86_64, RelocKind::CallRel32) => (elf::R_X86_64_PLT32, sub_bias(4)?),
        (Arch::X86_64, RelocKind::GotPcRel32) => (elf::R_X86_64_GOTPCREL, sub_bias(4)?),
        (Arch::X86_64, RelocKind::GotPcRelX32) => (elf::R_X86_64_GOTPCRELX, sub_bias(4)?),
        (Arch::X86_64, RelocKind::GotLoadPcRel32) => (elf::R_X86_64_REX_GOTPCRELX, sub_bias(4)?),
        (Arch::X86_64, RelocKind::TlsGdX86) => (elf::R_X86_64_TLSGD, sub_bias(4)?),
        (Arch::X86_64, RelocKind::TlsIeX86) => (elf::R_X86_64_GOTTPOFF, sub_bias(4)?),
        (Arch::X86_64, RelocKind::TlsLeX86) => (elf::R_X86_64_TPOFF32, addend),

        _ => {
            return Err(ObjectError::EmitError(format!(
                "unsupported ELF relocation {kind:?} on {arch}"
            )));
        }
    };
    Ok(pair)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elf_section_append_bss_detects_size_and_align_overflow() {
        let mut sec = ElfSection::new(
            b".bss".to_vec(),
            elf::SHT_NOBITS,
            u64::from(elf::SHF_ALLOC | elf::SHF_WRITE),
            1,
            0,
        );
        assert_eq!(sec.append_bss(u64::MAX - 4, 1).unwrap(), 0);
        // Alignment rounding overflow: (u64::MAX - 4) aligned to 16 overflows u64.
        assert!(sec.append_bss(1, 16).is_err());
        // Direct size addition overflow: (u64::MAX - 4) + 8 overflows u64.
        assert!(sec.append_bss(8, 1).is_err());
    }
}
