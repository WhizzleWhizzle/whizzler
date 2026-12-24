//! Clean-room Mach-O 64-bit relocatable object backend (`aarch64` & `x86_64`)
//! built on `object::write::Object`.

use std::cmp::Reverse;

use object::endian::Endianness;
use object::macho;
use object::write::{
    MachOBuildVersion, Mangling, Object, Relocation as ObjReloc, SectionId, StandardSection,
    Symbol, SymbolId, SymbolSection,
};
use object::{
    Architecture, BinaryFormat, RelocationFlags, SectionFlags, SectionKind as ObjSectionKind,
    SymbolFlags, SymbolKind as ObjSymbolKind, SymbolScope,
};
use rustc_hash::{FxHashMap, FxHashSet};
use wz_target::{Arch, ObjectFormat, TargetSpec};

use crate::dwarf::{DwarfRelocTarget, build_dwarf};
use crate::eh_frame::{
    EhRelocKind, EhRelocTarget, FdeInput, build_eh_frame, build_itanium_lsda,
};
use crate::fold::PreparedModule;
use crate::model::{
    DebugFormat, Linkage, ObjSymbolId, ObjectError, ObjectOptions, RelocKind, SectionKind,
    SymbolDecl, SymbolKind, UNWIND_ARM64_MODE_DWARF, UNWIND_ARM64_MODE_MASK, UNWIND_HAS_LSDA,
    UNWIND_X86_64_MODE_DWARF, UNWIND_X86_64_MODE_MASK, UnwindRecord, Visibility,
};

const DEFAULT_MACHO_VERSION: u32 = 0x000c_0000; // macOS 12.0.0

#[inline]
const fn pack_macho_version(ver: (u16, u8, u8)) -> u32 {
    ((ver.0 as u32) << 16) | ((ver.1 as u32) << 8) | (ver.2 as u32)
}

/// Pending relocation queued per section so we can emit all Mach-O relocations
/// in descending offset order with `(SUBTRACTOR, UNSIGNED)` pairs preserved.
struct PendingMachoReloc {
    offset: u64,
    subtractor_first: bool,
    reloc: ObjReloc,
}

/// Emits a complete Mach-O 64-bit relocatable object file for `target`.
pub(crate) fn emit_macho(
    target: &TargetSpec,
    module: &PreparedModule<'_>,
    options: &ObjectOptions,
) -> Result<Vec<u8>, ObjectError> {
    let arch = target.arch;
    let obj_arch = match arch {
        Arch::AArch64 => Architecture::Aarch64,
        Arch::X86_64 => Architecture::X86_64,
    };

    let mut obj = Object::new(BinaryFormat::MachO, obj_arch, Endianness::Little);
    obj.set_subsections_via_symbols();
    let mut build_ver = MachOBuildVersion::default();
    build_ver.platform = macho::PLATFORM_MACOS;
    build_ver.minos = options
        .macho_min_os
        .map_or(DEFAULT_MACHO_VERSION, pack_macho_version);
    build_ver.sdk = options
        .macho_sdk
        .map_or(DEFAULT_MACHO_VERSION, pack_macho_version);
    obj.set_macho_build_version(build_ver);

    let mut sym_map: FxHashMap<ObjSymbolId, SymbolId> = FxHashMap::default();
    let mut custom_sections: FxHashMap<(Vec<u8>, Vec<u8>), SectionId> = FxHashMap::default();
    let mut pending_relocs: FxHashMap<SectionId, Vec<PendingMachoReloc>> = FxHashMap::default();

    let mut cold_text_sec: Option<SectionId> = None;
    let mut lit4_sec: Option<SectionId> = None;
    let mut lit8_sec: Option<SectionId> = None;
    let mut lit16_sec: Option<SectionId> = None;
    let mut init_sec: Option<SectionId> = None;
    let mut fini_sec: Option<SectionId> = None;

    let retained_set: FxHashSet<ObjSymbolId> = module.retained_symbols.iter().copied().collect();

    // 1. Emit defined functions.
    let mut func_placements: FxHashMap<ObjSymbolId, (SectionId, u64, u64)> = FxHashMap::default();
    for func in module.functions.iter() {
        let retained = retained_set.contains(&func.symbol.id);
        let sec_id = if let Some(ref ov) = func.section_override {
            let sid = get_or_create_custom_section(
                &mut obj,
                &mut custom_sections,
                ov,
                b"__TEXT",
                ObjSectionKind::Text,
                None,
            );
            if retained {
                mark_macho_section_no_dead_strip(&mut obj, sid, ObjSectionKind::Text);
            }
            sid
        } else if options.cold_section_split && func.cold {
            *cold_text_sec.get_or_insert_with(|| {
                obj.add_section(
                    b"__TEXT".to_vec(),
                    b"__text_cold".to_vec(),
                    ObjSectionKind::Text,
                )
            })
        } else {
            obj.section_id(StandardSection::Text)
        };

        let sym_id = add_macho_symbol(&mut obj, &func.symbol, false, retained);
        let offset = obj.add_symbol_data(sym_id, sec_id, &func.bytes, u64::from(func.align));
        let size = obj.symbol(sym_id).size;
        sym_map.insert(func.symbol.id, sym_id);
        func_placements.insert(func.symbol.id, (sec_id, offset, size));
    }

    // Emit function aliases from safe ICF at the exact surviving offset.
    for alias in module.function_aliases.iter() {
        let &(sec_id, offset, size) = func_placements.get(&alias.target).ok_or_else(|| {
            ObjectError::EmitError(format!(
                "missing target placement for Mach-O function alias {:?}",
                alias.target
            ))
        })?;
        let retained = retained_set.contains(&alias.symbol.id);
        let sym_id = add_macho_symbol(&mut obj, &alias.symbol, false, retained);
        obj.set_symbol_data(sym_id, sec_id, offset, size);
        sym_map.insert(alias.symbol.id, sym_id);
    }

    // 2. Emit defined data objects.
    let mut data_placements: FxHashMap<ObjSymbolId, (SectionId, u64, u64)> = FxHashMap::default();
    let mut bss_sizes: FxHashMap<SectionId, u64> = FxHashMap::default();
    for data in module.data.iter() {
        let retained = retained_set.contains(&data.symbol.id);
        if data.symbol.linkage == Linkage::Common {
            let sym_id = add_macho_common_symbol(
                &mut obj,
                &data.symbol,
                data.zero_fill_len,
                u64::from(data.align),
                retained,
            );
            sym_map.insert(data.symbol.id, sym_id);
            continue;
        }

        let sec_id = if let Some(ref ov) = data.section_override {
            let kind = if data.section.is_bss() {
                ObjSectionKind::UninitializedData
            } else {
                ObjSectionKind::Data
            };
            let sid = get_or_create_custom_section(
                &mut obj,
                &mut custom_sections,
                ov,
                b"__DATA",
                kind,
                None,
            );
            if retained {
                mark_macho_section_no_dead_strip(&mut obj, sid, kind);
            }
            sid
        } else {
            match &data.section {
                SectionKind::Literal4 => *lit4_sec.get_or_insert_with(|| {
                    let id = obj.add_section(
                        b"__TEXT".to_vec(),
                        b"__literal4".to_vec(),
                        ObjSectionKind::ReadOnlyData,
                    );
                    obj.section_mut(id).flags = SectionFlags::MachO {
                        flags: macho::S_4BYTE_LITERALS,
                    };
                    id
                }),
                SectionKind::Literal8 => *lit8_sec.get_or_insert_with(|| {
                    let id = obj.add_section(
                        b"__TEXT".to_vec(),
                        b"__literal8".to_vec(),
                        ObjSectionKind::ReadOnlyData,
                    );
                    obj.section_mut(id).flags = SectionFlags::MachO {
                        flags: macho::S_8BYTE_LITERALS,
                    };
                    id
                }),
                SectionKind::Literal16 => *lit16_sec.get_or_insert_with(|| {
                    let id = obj.add_section(
                        b"__TEXT".to_vec(),
                        b"__literal16".to_vec(),
                        ObjSectionKind::ReadOnlyData,
                    );
                    obj.section_mut(id).flags = SectionFlags::MachO {
                        flags: macho::S_16BYTE_LITERALS,
                    };
                    id
                }),
                SectionKind::RodataCString => obj.section_id(StandardSection::ReadOnlyString),
                SectionKind::Rodata => obj.section_id(StandardSection::ReadOnlyData),
                SectionKind::DataRelRo => obj.section_id(StandardSection::ReadOnlyDataWithRel),
                SectionKind::Data => obj.section_id(StandardSection::Data),
                SectionKind::Bss => obj.section_id(StandardSection::UninitializedData),
                SectionKind::TlsData => obj.section_id(StandardSection::Tls),
                SectionKind::TlsBss => obj.section_id(StandardSection::UninitializedTls),
                SectionKind::InitArray => *init_sec.get_or_insert_with(|| {
                    let id = obj.add_section(
                        b"__DATA".to_vec(),
                        b"__mod_init_func".to_vec(),
                        ObjSectionKind::Data,
                    );
                    obj.section_mut(id).flags = SectionFlags::MachO {
                        flags: macho::S_MOD_INIT_FUNC_POINTERS,
                    };
                    id
                }),
                SectionKind::FiniArray => *fini_sec.get_or_insert_with(|| {
                    let id = obj.add_section(
                        b"__DATA".to_vec(),
                        b"__mod_term_func".to_vec(),
                        ObjSectionKind::Data,
                    );
                    obj.section_mut(id).flags = SectionFlags::MachO {
                        flags: macho::S_MOD_TERM_FUNC_POINTERS,
                    };
                    id
                }),
                SectionKind::Custom(name) => {
                    let sid = get_or_create_custom_section(
                        &mut obj,
                        &mut custom_sections,
                        name,
                        b"__DATA",
                        ObjSectionKind::Data,
                        None,
                    );
                    if retained {
                        mark_macho_section_no_dead_strip(&mut obj, sid, ObjSectionKind::Data);
                    }
                    sid
                }
                SectionKind::Text | SectionKind::TextCold => obj.section_id(StandardSection::Text),
            }
        };

        let sym_id = add_macho_symbol(&mut obj, &data.symbol, false, retained);
        let offset = if data.section.is_bss() {
            let effective_len = if data.zero_fill_len == 0 {
                1
            } else {
                data.zero_fill_len
            };
            let align_u64 = u64::from(data.align);
            let cur = bss_sizes.entry(sec_id).or_insert(0);
            let mask = align_u64 - 1;
            let aligned = if (*cur & mask) != 0 {
                cur.checked_add(mask)
                    .ok_or_else(|| ObjectError::EmitError("Mach-O BSS alignment overflow".into()))?
                    & !mask
            } else {
                *cur
            };
            *cur = aligned
                .checked_add(effective_len)
                .ok_or_else(|| ObjectError::EmitError("Mach-O BSS size overflow".into()))?;
            obj.add_symbol_bss(sym_id, sec_id, data.zero_fill_len, align_u64)
        } else {
            obj.add_symbol_data(sym_id, sec_id, &data.bytes, u64::from(data.align))
        };
        let size = obj.symbol(sym_id).size;
        sym_map.insert(data.symbol.id, sym_id);
        data_placements.insert(data.symbol.id, (sec_id, offset, size));
    }

    // Emit data aliases from fold_rodata.
    for alias in module.data_aliases.iter() {
        let &(sec_id, offset, size) = data_placements.get(&alias.target).ok_or_else(|| {
            ObjectError::EmitError(format!(
                "missing target placement for Mach-O data alias {:?}",
                alias.target
            ))
        })?;
        let retained = retained_set.contains(&alias.symbol.id);
        let sym_id = add_macho_symbol(&mut obj, &alias.symbol, false, retained);
        obj.set_symbol_data(sym_id, sec_id, offset, size);
        sym_map.insert(alias.symbol.id, sym_id);
    }

    // 3. Emit external symbol declarations.
    for ext in module.extern_symbols.iter() {
        let sym_id = add_macho_symbol(&mut obj, ext, true, false);
        sym_map.insert(ext.id, sym_id);
    }

    // 4. Queue relocations for functions and data.
    for func in module.functions.iter() {
        let &(sec_id, base_off, _) = func_placements.get(&func.symbol.id).ok_or_else(|| {
            ObjectError::EmitError(format!("missing function placement {:?}", func.symbol.id))
        })?;
        for reloc in &func.relocs {
            let target_sym = resolve_sym(&sym_map, reloc.symbol)?;
            let (flags, adj_addend) =
                map_macho_reloc(func.symbol.id, arch, reloc.kind, reloc.addend)?;
            let abs_off = base_off.checked_add(u64::from(reloc.offset)).ok_or_else(|| {
                ObjectError::EmitError("Mach-O function relocation offset overflow".into())
            })?;
            pending_relocs
                .entry(sec_id)
                .or_default()
                .push(PendingMachoReloc {
                    offset: abs_off,
                    subtractor_first: reloc.kind == RelocKind::Subtractor64,
                    reloc: ObjReloc {
                        offset: abs_off,
                        symbol: target_sym,
                        addend: adj_addend,
                        flags,
                    },
                });
        }
    }

    for data in module.data.iter() {
        if data.relocs.is_empty() {
            continue;
        }
        let &(sec_id, base_off, _) = data_placements.get(&data.symbol.id).ok_or_else(|| {
            ObjectError::EmitError(format!("missing data placement {:?}", data.symbol.id))
        })?;
        for reloc in &data.relocs {
            let target_sym = resolve_sym(&sym_map, reloc.symbol)?;
            let (flags, adj_addend) =
                map_macho_reloc(data.symbol.id, arch, reloc.kind, reloc.addend)?;
            let abs_off = base_off.checked_add(u64::from(reloc.offset)).ok_or_else(|| {
                ObjectError::EmitError("Mach-O data relocation offset overflow".into())
            })?;
            pending_relocs
                .entry(sec_id)
                .or_default()
                .push(PendingMachoReloc {
                    offset: abs_off,
                    subtractor_first: reloc.kind == RelocKind::Subtractor64,
                    reloc: ObjReloc {
                        offset: abs_off,
                        symbol: target_sym,
                        addend: adj_addend,
                        flags,
                    },
                });
        }
    }

    // 5. Emit Mach-O unwind tables (`__LD,__compact_unwind` + DWARF `__TEXT,__eh_frame` fallback
    //    + `__TEXT,__gcc_except_tab` LSDAs).
    if options.unwind_info {
        emit_macho_unwind(arch, module, &mut obj, &sym_map, &mut pending_relocs)?;
    }

    // 6. Emit `__DWARF` debug sections if enabled.
    let emit_dwarf = matches!(options.debug_format, DebugFormat::Dwarf | DebugFormat::Auto);
    if emit_dwarf && let Some(debug_info) = module.debug_info {
        let single_text_range = compute_single_text_range(&module.functions, &func_placements);
        let built_dwarf = build_dwarf(
            arch,
            ObjectFormat::MachO,
            debug_info,
            &module.functions,
            single_text_range,
        );
        let unsigned64_flags = macho_unsigned64_flags(arch);
        for dsec in built_dwarf.sections {
            let sec_id = obj.add_section(
                b"__DWARF".to_vec(),
                dsec.kind.macho_name().to_vec(),
                ObjSectionKind::Debug,
            );
            obj.append_section_data(sec_id, &dsec.bytes, 1);
            for r in dsec.relocs {
                if let DwarfRelocTarget::CodeAddress { symbol, addend } = r.target {
                    let (target_sym, reloc_addend) =
                        if let Some(&(func_sec_id, func_off, _)) = func_placements.get(&symbol) {
                            // Mach-O `__DWARF` addresses must use section-relative (`r_extern = 0`)
                            // relocations so `object::write::macho` bakes each function's in-object
                            // VM address directly into `__debug_info`/`__debug_line`/`__debug_ranges`
                            // for `dsymutil` and `N_OSO` backtrace readers.
                            (
                                obj.section_symbol(func_sec_id),
                                (func_off as i64).wrapping_add(addend),
                            )
                        } else {
                            (resolve_sym(&sym_map, symbol)?, addend)
                        };
                    let off = u64::from(r.offset);
                    pending_relocs
                        .entry(sec_id)
                        .or_default()
                        .push(PendingMachoReloc {
                            offset: off,
                            subtractor_first: false,
                            reloc: ObjReloc {
                                offset: off,
                                symbol: target_sym,
                                addend: reloc_addend,
                                flags: unsigned64_flags,
                            },
                        });
                }
            }
        }
    }

    // 6b. Optional link-discarded `__WZIR,__wzir` section (`S_ATTR_DEBUG`).
    if let Some(wzir) = module.embedded_wzir
        && !wzir.is_empty()
    {
        let wzir_sec = obj.add_section(
            b"__WZIR".to_vec(),
            b"__wzir".to_vec(),
            ObjSectionKind::Debug,
        );
        obj.section_mut(wzir_sec).flags = SectionFlags::MachO {
            flags: macho::S_ATTR_DEBUG,
        };
        obj.append_section_data(wzir_sec, wzir, 1);
    }

    // 7. Flush all queued relocations in descending offset order (with SUBTRACTOR before UNSIGNED
    //    at identical offsets) so `object::write::macho` preserves our exact pairing!
    if !pending_relocs.is_empty() {
        let mut section_ids: Vec<SectionId> = pending_relocs.keys().copied().collect();
        section_ids.sort_unstable();
        for sec_id in section_ids {
            if let Some(mut list) = pending_relocs.remove(&sec_id) {
                if list.len() > 1
                    && !list.windows(2).all(|w| {
                        (Reverse(w[0].offset), !w[0].subtractor_first)
                            <= (Reverse(w[1].offset), !w[1].subtractor_first)
                    })
                {
                    list.sort_by_key(|item| (Reverse(item.offset), !item.subtractor_first));
                }
                for item in list {
                    obj.add_relocation(sec_id, item.reloc)
                        .map_err(|e| ObjectError::EmitError(e.to_string()))?;
                }
            }
        }
    }

    obj.write()
        .map_err(|e| ObjectError::EmitError(e.to_string()))
}

fn emit_macho_unwind(
    arch: Arch,
    module: &PreparedModule<'_>,
    obj: &mut Object<'_>,
    sym_map: &FxHashMap<ObjSymbolId, SymbolId>,
    pending_relocs: &mut FxHashMap<SectionId, Vec<PendingMachoReloc>>,
) -> Result<(), ObjectError> {
    let (dwarf_mode, mode_mask) = match arch {
        Arch::AArch64 => (UNWIND_ARM64_MODE_DWARF, UNWIND_ARM64_MODE_MASK),
        Arch::X86_64 => (UNWIND_X86_64_MODE_DWARF, UNWIND_X86_64_MODE_MASK),
    };
    let unsigned64_flags = macho_unsigned64_flags(arch);
    let sub64_flags = macho_subtractor64_flags(arch);
    let got_pcrel32_flags = match arch {
        Arch::AArch64 => RelocationFlags::MachO {
            r_type: macho::ARM64_RELOC_POINTER_TO_GOT,
            r_pcrel: true,
            r_length: 2,
        },
        Arch::X86_64 => RelocationFlags::MachO {
            r_type: macho::X86_64_RELOC_GOT,
            r_pcrel: true,
            r_length: 2,
        },
    };

    struct CompactEntryPlan {
        func_sym: SymbolId,
        func_len: u32,
        encoding: u32,
        fde_slot: Option<usize>,
        personality: Option<SymbolId>,
        lsda_sym: Option<SymbolId>,
    }

    let mut compact_plans: Vec<CompactEntryPlan> = Vec::new();
    let mut fde_inputs: Vec<FdeInput<'_>> = Vec::new();
    let mut lsda_syms: Vec<SymbolId> = Vec::new();
    let mut lsda_sec: Option<SectionId> = None;

    for (func_idx, func) in module.functions.iter().enumerate() {
        let Some(ref unwind) = func.unwind else {
            continue;
        };
        let func_sym = resolve_sym(sym_map, func.symbol.id)?;

        let (base_encoding, needs_dwarf, cfi_ops, lsda_opt, pers_opt) = match unwind {
            UnwindRecord::MachoCompact {
                encoding,
                fallback_cfi,
                lsda,
                personality,
            } => {
                let is_dwarf_mode =
                    (*encoding & mode_mask) == dwarf_mode || (*encoding == 0 && fallback_cfi.is_some());
                let pers = if lsda.is_some() {
                    (*personality).or(module.personality)
                } else {
                    *personality
                };
                (
                    *encoding,
                    is_dwarf_mode,
                    fallback_cfi.as_deref().unwrap_or(&[]),
                    lsda.as_ref(),
                    pers,
                )
            }
            UnwindRecord::DwarfCfi {
                cfi_ops,
                lsda,
                personality,
            } => {
                let pers = if lsda.is_some() {
                    (*personality).or(module.personality)
                } else {
                    *personality
                };
                (dwarf_mode, true, cfi_ops.as_slice(), lsda.as_ref(), pers)
            }
            _ => continue,
        };

        let (lsda_index, lsda_sym) = if let Some(lsda_data) = lsda_opt {
            let sec_id = *lsda_sec.get_or_insert_with(|| {
                obj.add_section(
                    b"__TEXT".to_vec(),
                    b"__gcc_except_tab".to_vec(),
                    ObjSectionKind::ReadOnlyData,
                )
            });
            let built = build_itanium_lsda(lsda_data, ObjectFormat::MachO);
            let label_name = format!("l_wz_lsda_{func_idx}");
            let lsym = add_macho_local_label(obj, &label_name);
            let lsda_align = if built.relocs.is_empty()
                && lsda_data.type_table.is_empty()
                && lsda_data.filter_table.is_empty()
            {
                1
            } else {
                4
            };
            let base_off = obj.add_symbol_data(lsym, sec_id, &built.bytes, lsda_align);
            for r in built.relocs {
                if let EhRelocTarget::Symbol(sym_id) = r.target {
                    let target_sym = resolve_sym(sym_map, sym_id)?;
                    let abs_off = base_off.checked_add(u64::from(r.offset)).ok_or_else(|| {
                        ObjectError::EmitError("Mach-O LSDA relocation offset overflow".into())
                    })?;
                    // `object::write::Object::macho_adjust_addend` adds `+4` for x86-64
                    // `r_pcrel = true`, writing the required `+4` implicit addend for
                    // `DW_EH_PE_INDIRECT | DW_EH_PE_PCREL | DW_EH_PE_SDATA4` when passed `r.addend` (`0`).
                    let adj_addend = match arch {
                        Arch::X86_64 => r.addend,
                        Arch::AArch64 => 0,
                    };
                    pending_relocs
                        .entry(sec_id)
                        .or_default()
                        .push(PendingMachoReloc {
                            offset: abs_off,
                            subtractor_first: false,
                            reloc: ObjReloc {
                                offset: abs_off,
                                symbol: target_sym,
                                addend: adj_addend,
                                flags: got_pcrel32_flags,
                            },
                        });
                }
            }
            let idx = lsda_syms.len();
            lsda_syms.push(lsym);
            (Some(idx), Some(lsym))
        } else {
            (None, None)
        };

        let fde_slot = if needs_dwarf {
            let slot = fde_inputs.len();
            fde_inputs.push(FdeInput {
                func_symbol: func.symbol.id,
                func_len: func.bytes.len() as u32,
                cfi_ops,
                personality: pers_opt,
                lsda_index,
            });
            Some(slot)
        } else {
            None
        };

        let pers_sym = match pers_opt {
            Some(p) => Some(resolve_sym(sym_map, p)?),
            None => None,
        };

        let mut final_enc = base_encoding;
        if lsda_sym.is_some() {
            final_enc |= UNWIND_HAS_LSDA;
        }
        compact_plans.push(CompactEntryPlan {
            func_sym,
            func_len: func.bytes.len() as u32,
            encoding: final_enc,
            fde_slot,
            personality: pers_sym,
            lsda_sym,
        });
    }

    // Emit `__TEXT,__eh_frame` if any function required DWARF fallback.
    let fde_offsets = if !fde_inputs.is_empty() {
        let built_eh = build_eh_frame(arch, ObjectFormat::MachO, &fde_inputs);
        let eh_sec = obj.add_section(
            b"__TEXT".to_vec(),
            b"__eh_frame".to_vec(),
            ObjSectionKind::ReadOnlyData,
        );
        let eh_anchor = add_macho_local_label(obj, "l_wz_eh_frame_begin");
        obj.add_symbol_data(eh_anchor, eh_sec, &built_eh.bytes, 8);

        for r in built_eh.relocs {
            let target_sym = match r.target {
                EhRelocTarget::Symbol(sym_id) => resolve_sym(sym_map, sym_id)?,
                EhRelocTarget::Lsda(lsda_idx) => lsda_syms[lsda_idx],
            };
            let off = u64::from(r.offset);
            match r.kind {
                EhRelocKind::MachoPcRel64Sub => {
                    pending_relocs
                        .entry(eh_sec)
                        .or_default()
                        .push(PendingMachoReloc {
                            offset: off,
                            subtractor_first: true,
                            reloc: ObjReloc {
                                offset: off,
                                symbol: eh_anchor,
                                addend: 0,
                                flags: sub64_flags,
                            },
                        });
                    pending_relocs
                        .entry(eh_sec)
                        .or_default()
                        .push(PendingMachoReloc {
                            offset: off,
                            subtractor_first: false,
                            reloc: ObjReloc {
                                offset: off,
                                symbol: target_sym,
                                addend: r.addend,
                                flags: unsigned64_flags,
                            },
                        });
                }
                EhRelocKind::MachoGotPcRel32 => {
                    // `object::write::Object::macho_adjust_addend` adds `+4` for x86-64
                    // `r_pcrel = true`, producing the required `+4` implicit addend for
                    // `DW_EH_PE_INDIRECT | DW_EH_PE_PCREL | DW_EH_PE_SDATA4`.
                    let adj_addend = match arch {
                        Arch::X86_64 => r.addend,
                        Arch::AArch64 => 0,
                    };
                    pending_relocs
                        .entry(eh_sec)
                        .or_default()
                        .push(PendingMachoReloc {
                            offset: off,
                            subtractor_first: false,
                            reloc: ObjReloc {
                                offset: off,
                                symbol: target_sym,
                                addend: adj_addend,
                                flags: got_pcrel32_flags,
                            },
                        });
                }
                EhRelocKind::PcRel32 => {
                    return Err(ObjectError::EmitError(
                        "unexpected ELF PcRel32 in Mach-O __eh_frame".into(),
                    ));
                }
            }
        }
        built_eh.fde_offsets
    } else {
        Vec::new()
    };

    // Emit 32-byte `__LD,__compact_unwind` entries.
    if !compact_plans.is_empty() {
        let cu_sec = obj.add_section(
            b"__LD".to_vec(),
            b"__compact_unwind".to_vec(),
            ObjSectionKind::ReadOnlyData,
        );
        obj.section_mut(cu_sec).flags = SectionFlags::MachO {
            flags: macho::S_ATTR_DEBUG,
        };

        for plan in compact_plans {
            let encoding = if let Some(slot) = plan.fde_slot {
                let fde_off = fde_offsets[slot];
                if fde_off > 0x00ff_ffff {
                    return Err(ObjectError::EmitError(format!(
                        "Mach-O compact unwind DWARF FDE offset 0x{fde_off:x} exceeds 24-bit maximum 0xffffff"
                    )));
                }
                (plan.encoding & !mode_mask & !0x00ff_ffff) | dwarf_mode | fde_off
            } else {
                plan.encoding
            };

            let mut entry = [0u8; 32];
            entry[8..12].copy_from_slice(&plan.func_len.to_le_bytes());
            entry[12..16].copy_from_slice(&encoding.to_le_bytes());
            let entry_off = obj.append_section_data(cu_sec, &entry, 8);

            // 0..8: start pointer
            pending_relocs
                .entry(cu_sec)
                .or_default()
                .push(PendingMachoReloc {
                    offset: entry_off,
                    subtractor_first: false,
                    reloc: ObjReloc {
                        offset: entry_off,
                        symbol: plan.func_sym,
                        addend: 0,
                        flags: unsigned64_flags,
                    },
                });

            // 16..24: optional personality pointer
            if let Some(pers_sym) = plan.personality {
                pending_relocs
                    .entry(cu_sec)
                    .or_default()
                    .push(PendingMachoReloc {
                        offset: entry_off + 16,
                        subtractor_first: false,
                        reloc: ObjReloc {
                            offset: entry_off + 16,
                            symbol: pers_sym,
                            addend: 0,
                            flags: unsigned64_flags,
                        },
                    });
            }

            // 24..32: optional LSDA pointer
            if let Some(lsda_sym) = plan.lsda_sym {
                pending_relocs
                    .entry(cu_sec)
                    .or_default()
                    .push(PendingMachoReloc {
                        offset: entry_off + 24,
                        subtractor_first: false,
                        reloc: ObjReloc {
                            offset: entry_off + 24,
                            symbol: lsda_sym,
                            addend: 0,
                            flags: unsigned64_flags,
                        },
                    });
            }
        }
    }

    Ok(())
}

fn add_macho_symbol(
    obj: &mut Object<'_>,
    decl: &SymbolDecl,
    is_extern: bool,
    retained: bool,
) -> SymbolId {
    let (raw, verbatim) = decl.raw_name_and_verbatim();
    let kind = match decl.kind {
        SymbolKind::Function => ObjSymbolKind::Text,
        SymbolKind::Data => ObjSymbolKind::Data,
        SymbolKind::Tls => ObjSymbolKind::Tls,
    };
    let scope = if is_extern {
        SymbolScope::Dynamic
    } else {
        match (decl.linkage, decl.visibility) {
            (Linkage::Local, _) => SymbolScope::Compilation,
            (_, Visibility::Hidden) => SymbolScope::Linkage,
            _ => SymbolScope::Dynamic,
        }
    };
    let weak = matches!(decl.linkage, Linkage::Weak | Linkage::ExternalWeak) || decl.weak_import;
    let flags = if retained {
        let mut n_desc = macho::N_NO_DEAD_STRIP;
        if weak {
            n_desc |= if is_extern {
                macho::N_WEAK_REF
            } else {
                macho::N_WEAK_DEF
            };
        }
        SymbolFlags::MachO { n_desc }
    } else {
        SymbolFlags::None
    };

    let (emitted_name, suppress_mangling) = if let Some(private_name) =
        macho_local_private_name(decl, is_extern, retained, raw, verbatim)
    {
        (private_name, true)
    } else {
        (raw.as_bytes().to_vec(), verbatim)
    };

    if suppress_mangling {
        obj.set_mangling(Mangling::None);
    }
    let sym_id = obj.add_symbol(Symbol {
        name: emitted_name,
        value: 0,
        size: 0,
        kind,
        scope,
        weak,
        section: SymbolSection::Undefined,
        flags,
    });
    if suppress_mangling {
        obj.set_mangling(Mangling::MachO);
    }
    sym_id
}

/// Returns `true` if `raw` matches a compiler-generated `alloc<digits>` or
/// `alloc_<hex>` anonymous constant symbol (and NOT user-defined statics like
/// `alloc_count` or `allocator`).
fn is_compiler_alloc_name(raw: &str) -> bool {
    let Some(rest) = raw.strip_prefix("alloc") else {
        return false;
    };
    if rest.is_empty() {
        return false;
    }
    if rest.bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    rest.strip_prefix('_')
        .is_some_and(|hex| hex.len() >= 8 && hex.bytes().all(|b| b.is_ascii_hexdigit()))
}

/// For compiler-internal / anonymous `Linkage::Local` data symbols on Mach-O,
/// emit a linker-private `l_`-prefixed name without leading `_` so `ld64` splits
/// atoms under `MH_SUBSECTIONS_VIA_SYMBOLS` while stripping the symbol from the
/// final binary's `__LINKEDIT` symbol table.
pub(crate) fn macho_local_private_name(
    decl: &SymbolDecl,
    is_extern: bool,
    retained: bool,
    raw: &str,
    verbatim: bool,
) -> Option<Vec<u8>> {
    if is_extern || retained || verbatim || decl.linkage != Linkage::Local || decl.kind != SymbolKind::Data {
        return None;
    }
    if raw.starts_with("l_") {
        return Some(raw.as_bytes().to_vec());
    }
    if let Some(rest) = raw.strip_prefix("L_") {
        let mut out = Vec::with_capacity(2 + rest.len());
        out.extend_from_slice(b"l_");
        out.extend_from_slice(rest.as_bytes());
        return Some(out);
    }
    if raw.starts_with("__wz_")
        || raw.starts_with("anon.")
        || raw.starts_with(".L")
        || raw.starts_with(".str")
        || is_compiler_alloc_name(raw)
    {
        let mut out = Vec::with_capacity(2 + raw.len());
        out.extend_from_slice(b"l_");
        out.extend_from_slice(raw.as_bytes());
        return Some(out);
    }
    None
}

/// Zero-allocation canonical key `(prefix_tag, suffix)` for the exact Mach-O
/// symbol name emitted by `add_macho_symbol`, shared with `validate.rs` so
/// collisions with linker-private `l_` rewrites are rejected cleanly.
///
/// Prefix tags: `0` = raw, `1` = leading `_` stripped, `2` = leading `l_` stripped.
pub(crate) fn macho_emitted_name_key(
    decl: &SymbolDecl,
    is_extern: bool,
    retained: bool,
) -> (u8, &str) {
    let (raw, verbatim) = decl.raw_name_and_verbatim();
    if !is_extern && !retained && !verbatim && decl.linkage == Linkage::Local && decl.kind == SymbolKind::Data {
        if let Some(rest) = raw.strip_prefix("l_") {
            return (2, rest);
        }
        if let Some(rest) = raw.strip_prefix("L_") {
            return (2, rest);
        }
        if raw.starts_with("__wz_")
            || raw.starts_with("anon.")
            || raw.starts_with(".L")
            || raw.starts_with(".str")
            || is_compiler_alloc_name(raw)
        {
            return (2, raw);
        }
    }
    if !verbatim {
        (1, raw)
    } else if let Some(rest) = raw.strip_prefix('_') {
        (1, rest)
    } else if let Some(rest) = raw.strip_prefix("l_") {
        (2, rest)
    } else {
        (0, raw)
    }
}

/// Returns `Some((first_func_sym, total_bytes))` when all non-empty functions
/// reside in a single Mach-O text section, allowing `DW_TAG_compile_unit` to
/// emit `DW_AT_low_pc` + `DW_AT_high_pc` and omit `__DWARF,__debug_ranges`.
fn compute_single_text_range(
    functions: &[crate::model::DefinedFunction],
    placements: &FxHashMap<ObjSymbolId, (SectionId, u64, u64)>,
) -> Option<(ObjSymbolId, u32)> {
    let mut shared_sec: Option<SectionId> = None;
    let mut min_off = u64::MAX;
    let mut first_sym: Option<ObjSymbolId> = None;
    let mut max_end = 0u64;

    for func in functions {
        if func.bytes.is_empty() {
            continue;
        }
        let &(sec_id, off, size) = placements.get(&func.symbol.id)?;
        match shared_sec {
            None => shared_sec = Some(sec_id),
            Some(s) if s != sec_id => return None,
            _ => {}
        }
        if off < min_off {
            min_off = off;
            first_sym = Some(func.symbol.id);
        }
        max_end = max_end.max(off.saturating_add(size));
    }

    let first = first_sym?;
    let total = u32::try_from(max_end.checked_sub(min_off)?).ok()?;
    Some((first, total))
}

fn add_macho_common_symbol(
    obj: &mut Object<'_>,
    decl: &SymbolDecl,
    size: u64,
    align: u64,
    retained: bool,
) -> SymbolId {
    let (raw, verbatim) = decl.raw_name_and_verbatim();
    let scope = match decl.visibility {
        Visibility::Hidden => SymbolScope::Linkage,
        _ => SymbolScope::Dynamic,
    };
    let flags = if retained {
        SymbolFlags::MachO {
            n_desc: macho::N_NO_DEAD_STRIP,
        }
    } else {
        SymbolFlags::None
    };
    if verbatim {
        obj.set_mangling(Mangling::None);
    }
    let sym_id = obj.add_common_symbol(
        Symbol {
            name: raw.as_bytes().to_vec(),
            value: 0,
            size: 0,
            kind: ObjSymbolKind::Data,
            scope,
            weak: false,
            section: SymbolSection::Undefined,
            flags,
        },
        size,
        align,
    );
    if verbatim {
        obj.set_mangling(Mangling::MachO);
    }
    sym_id
}

fn mark_macho_section_no_dead_strip(
    obj: &mut Object<'_>,
    sec_id: SectionId,
    kind: ObjSectionKind,
) {
    let sec = obj.section_mut(sec_id);
    let base = match sec.flags {
        SectionFlags::MachO { flags } => flags,
        _ => match kind {
            ObjSectionKind::Text => macho::S_ATTR_PURE_INSTRUCTIONS | macho::S_ATTR_SOME_INSTRUCTIONS,
            ObjSectionKind::UninitializedData => macho::S_ZEROFILL,
            _ => macho::S_REGULAR,
        },
    };
    sec.flags = SectionFlags::MachO {
        flags: base | macho::S_ATTR_NO_DEAD_STRIP,
    };
}

fn add_macho_local_label(obj: &mut Object<'_>, label: &str) -> SymbolId {
    obj.set_mangling(Mangling::None);
    let id = obj.add_symbol(Symbol {
        name: label.as_bytes().to_vec(),
        value: 0,
        size: 0,
        kind: ObjSymbolKind::Data,
        scope: SymbolScope::Compilation,
        weak: false,
        section: SymbolSection::Undefined,
        flags: SymbolFlags::None,
    });
    obj.set_mangling(Mangling::MachO);
    id
}

fn get_or_create_custom_section(
    obj: &mut Object<'_>,
    map: &mut FxHashMap<(Vec<u8>, Vec<u8>), SectionId>,
    spec: &str,
    default_seg: &[u8],
    kind: ObjSectionKind,
    explicit_flags: Option<u32>,
) -> SectionId {
    let default_seg_str = std::str::from_utf8(default_seg).unwrap_or("__DATA");
    let (seg, sect, parsed_flags) =
        match crate::validate::parse_macho_section_spec(spec, default_seg_str) {
            Ok((s, n, f)) => (s.as_bytes().to_vec(), n.as_bytes().to_vec(), f),
            Err(_) => match spec.split_once(',') {
                Some((s, n)) => (s.as_bytes().to_vec(), n.as_bytes().to_vec(), None),
                None => (default_seg.to_vec(), spec.as_bytes().to_vec(), None),
            },
        };
    let key = (seg.clone(), sect.clone());
    if let Some(&id) = map.get(&key) {
        return id;
    }
    let id = obj.add_section(seg, sect, kind);
    if let Some(flags) = explicit_flags.or(parsed_flags) {
        obj.section_mut(id).flags = SectionFlags::MachO { flags };
    }
    map.insert(key, id);
    id
}

fn resolve_sym(
    map: &FxHashMap<ObjSymbolId, SymbolId>,
    id: ObjSymbolId,
) -> Result<SymbolId, ObjectError> {
    map.get(&id).copied().ok_or_else(|| {
        ObjectError::UnresolvedSymbol {
            symbol: id,
            context: "Mach-O relocation emission".into(),
        }
    })
}

fn macho_unsigned64_flags(arch: Arch) -> RelocationFlags {
    match arch {
        Arch::AArch64 => RelocationFlags::MachO {
            r_type: macho::ARM64_RELOC_UNSIGNED,
            r_pcrel: false,
            r_length: 3,
        },
        Arch::X86_64 => RelocationFlags::MachO {
            r_type: macho::X86_64_RELOC_UNSIGNED,
            r_pcrel: false,
            r_length: 3,
        },
    }
}

fn macho_subtractor64_flags(arch: Arch) -> RelocationFlags {
    match arch {
        Arch::AArch64 => RelocationFlags::MachO {
            r_type: macho::ARM64_RELOC_SUBTRACTOR,
            r_pcrel: false,
            r_length: 3,
        },
        Arch::X86_64 => RelocationFlags::MachO {
            r_type: macho::X86_64_RELOC_SUBTRACTOR,
            r_pcrel: false,
            r_length: 3,
        },
    }
}

fn map_macho_reloc(
    owner: ObjSymbolId,
    arch: Arch,
    kind: RelocKind,
    addend: i64,
) -> Result<(RelocationFlags, i64), ObjectError> {
    let sub_bias = |bias: i64| -> Result<i64, ObjectError> {
        addend.checked_sub(bias).ok_or_else(|| {
            ObjectError::InvalidRelocationAddend {
                symbol: owner,
                kind,
                addend,
                reason: format!("addend underflows when subtracting Mach-O PC-relative bias {bias}"),
            }
        })
    };

    let mapped = match (arch, kind) {
        // ARM64 Mach-O relocations
        (Arch::AArch64, RelocKind::Subtractor64) => (
            RelocationFlags::MachO {
                r_type: macho::ARM64_RELOC_SUBTRACTOR,
                r_pcrel: false,
                r_length: 3,
            },
            0,
        ),
        (Arch::AArch64, RelocKind::Abs64) => (
            RelocationFlags::MachO {
                r_type: macho::ARM64_RELOC_UNSIGNED,
                r_pcrel: false,
                r_length: 3,
            },
            addend,
        ),
        (Arch::AArch64, RelocKind::Abs32) => (
            RelocationFlags::MachO {
                r_type: macho::ARM64_RELOC_UNSIGNED,
                r_pcrel: false,
                r_length: 2,
            },
            addend,
        ),
        (Arch::AArch64, RelocKind::Arm64Branch26 | RelocKind::Arm64Call26) => (
            RelocationFlags::MachO {
                r_type: macho::ARM64_RELOC_BRANCH26,
                r_pcrel: true,
                r_length: 2,
            },
            addend,
        ),
        (Arch::AArch64, RelocKind::Arm64Page21) => (
            RelocationFlags::MachO {
                r_type: macho::ARM64_RELOC_PAGE21,
                r_pcrel: true,
                r_length: 2,
            },
            addend,
        ),
        (
            Arch::AArch64,
            RelocKind::Arm64PageOff12
            | RelocKind::Arm64PageOff12LdSt1
            | RelocKind::Arm64PageOff12LdSt2
            | RelocKind::Arm64PageOff12LdSt4
            | RelocKind::Arm64PageOff12LdSt8
            | RelocKind::Arm64PageOff12LdSt16,
        ) => (
            RelocationFlags::MachO {
                r_type: macho::ARM64_RELOC_PAGEOFF12,
                r_pcrel: false,
                r_length: 2,
            },
            addend,
        ),
        (Arch::AArch64, RelocKind::Arm64GotLoadPage21) => (
            RelocationFlags::MachO {
                r_type: macho::ARM64_RELOC_GOT_LOAD_PAGE21,
                r_pcrel: true,
                r_length: 2,
            },
            0,
        ),
        (Arch::AArch64, RelocKind::Arm64GotLoadPageOff12) => (
            RelocationFlags::MachO {
                r_type: macho::ARM64_RELOC_GOT_LOAD_PAGEOFF12,
                r_pcrel: false,
                r_length: 2,
            },
            0,
        ),
        (Arch::AArch64, RelocKind::Arm64PointerToGot) => (
            RelocationFlags::MachO {
                r_type: macho::ARM64_RELOC_POINTER_TO_GOT,
                r_pcrel: true,
                r_length: 2,
            },
            0,
        ),
        (Arch::AArch64, RelocKind::Arm64TlvpLoadPage21) => (
            RelocationFlags::MachO {
                r_type: macho::ARM64_RELOC_TLVP_LOAD_PAGE21,
                r_pcrel: true,
                r_length: 2,
            },
            0,
        ),
        (Arch::AArch64, RelocKind::Arm64TlvpLoadPageOff12) => (
            RelocationFlags::MachO {
                r_type: macho::ARM64_RELOC_TLVP_LOAD_PAGEOFF12,
                r_pcrel: false,
                r_length: 2,
            },
            0,
        ),

        // x86-64 Mach-O relocations
        // Note: `object::write::macho_adjust_addend` adds +4/+5/+6/+8 for r_pcrel=true,
        // so semantic PC-relative relocs subtract that bias so implicit disp32 = `addend`.
        (Arch::X86_64, RelocKind::Subtractor64) => (
            RelocationFlags::MachO {
                r_type: macho::X86_64_RELOC_SUBTRACTOR,
                r_pcrel: false,
                r_length: 3,
            },
            0,
        ),
        (Arch::X86_64, RelocKind::Abs64) => (
            RelocationFlags::MachO {
                r_type: macho::X86_64_RELOC_UNSIGNED,
                r_pcrel: false,
                r_length: 3,
            },
            addend,
        ),
        (Arch::X86_64, RelocKind::Abs32) => (
            RelocationFlags::MachO {
                r_type: macho::X86_64_RELOC_UNSIGNED,
                r_pcrel: false,
                r_length: 2,
            },
            addend,
        ),
        (Arch::X86_64, RelocKind::PcRel32) => (
            RelocationFlags::MachO {
                r_type: macho::X86_64_RELOC_SIGNED,
                r_pcrel: true,
                r_length: 2,
            },
            addend,
        ),
        (Arch::X86_64, RelocKind::PcRel32Off1) => (
            RelocationFlags::MachO {
                r_type: macho::X86_64_RELOC_SIGNED_1,
                r_pcrel: true,
                r_length: 2,
            },
            sub_bias(5)?,
        ),
        (Arch::X86_64, RelocKind::PcRel32Off2) => (
            RelocationFlags::MachO {
                r_type: macho::X86_64_RELOC_SIGNED_2,
                r_pcrel: true,
                r_length: 2,
            },
            sub_bias(6)?,
        ),
        (Arch::X86_64, RelocKind::PcRel32Off4) => (
            RelocationFlags::MachO {
                r_type: macho::X86_64_RELOC_SIGNED_4,
                r_pcrel: true,
                r_length: 2,
            },
            sub_bias(8)?,
        ),
        (Arch::X86_64, RelocKind::CallRel32) => (
            RelocationFlags::MachO {
                r_type: macho::X86_64_RELOC_BRANCH,
                r_pcrel: true,
                r_length: 2,
            },
            sub_bias(4)?,
        ),
        (Arch::X86_64, RelocKind::GotPcRel32) => (
            RelocationFlags::MachO {
                r_type: macho::X86_64_RELOC_GOT,
                r_pcrel: true,
                r_length: 2,
            },
            sub_bias(4)?,
        ),
        (Arch::X86_64, RelocKind::GotLoadPcRel32) => (
            RelocationFlags::MachO {
                r_type: macho::X86_64_RELOC_GOT_LOAD,
                r_pcrel: true,
                r_length: 2,
            },
            sub_bias(4)?,
        ),
        (Arch::X86_64, RelocKind::TlsTlvX86) => (
            RelocationFlags::MachO {
                r_type: macho::X86_64_RELOC_TLV,
                r_pcrel: true,
                r_length: 2,
            },
            sub_bias(4)?,
        ),

        _ => {
            return Err(ObjectError::EmitError(format!(
                "unsupported Mach-O relocation {kind:?} on {arch}"
            )));
        }
    };
    Ok(mapped)
}

#[cfg(test)]
mod tests {
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
    use wz_target::TargetSpec;

    use crate::model::{
        DataObject, DebugFile, DebugFormat, DebugInfo, DefinedFunction, DwarfVersion,
        ItaniumCallSite, ItaniumLsda, LineEntry, Linkage, ObjSymbolId, ObjectModule, ObjectOptions,
        SectionKind, SymbolDecl, SymbolKind, UNWIND_ARM64_MODE_FRAME, UNWIND_HAS_LSDA,
        UnwindRecord, Visibility,
    };
    use crate::write_object;

    fn decl(id: u32, name: &str, linkage: Linkage, kind: SymbolKind) -> SymbolDecl {
        SymbolDecl {
            id: ObjSymbolId(id),
            name: name.to_owned(),
            linkage,
            visibility: Visibility::Default,
            kind,
            weak_import: false,
            verbatim_name: false,
        }
    }

    #[test]
    fn arm64_macho_compact_unwind_with_lsda_emits_zero_eh_frame_and_private_labels() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut module = ObjectModule::new(target);

        module.extern_symbols.push(decl(
            100,
            "rust_eh_personality",
            Linkage::External,
            SymbolKind::Function,
        ));
        module.functions.push(DefinedFunction {
            symbol: decl(1, "fn_with_lsda", Linkage::Global, SymbolKind::Function),
            bytes: vec![0xc0, 0x03, 0x5f, 0xd6, 0xc0, 0x03, 0x5f, 0xd6],
            align: 4,
            relocs: Vec::new(),
            unwind: Some(UnwindRecord::MachoCompact {
                encoding: UNWIND_ARM64_MODE_FRAME | UNWIND_HAS_LSDA,
                fallback_cfi: None,
                lsda: Some(ItaniumLsda {
                    call_sites: vec![ItaniumCallSite {
                        start: 0,
                        length: 4,
                        landing_pad: 4,
                        action: 0,
                    }],
                    actions: Vec::new(),
                    type_table: Vec::new(),
                    filter_table: Vec::new(),
                }),
                personality: Some(ObjSymbolId(100)),
            }),
            cold: false,
            address_significant: true,
            comdat: None,
            section_override: None,
            line_entries: vec![
                LineEntry {
                    code_offset: 0,
                    file_id: 0,
                    line: 10,
                    column: 1,
                    is_stmt: true,
                },
                LineEntry {
                    code_offset: 4,
                    file_id: 0,
                    line: 11,
                    column: 1,
                    is_stmt: true,
                },
            ],
            local_vars: Vec::new(),
        });

        // Compiler-internal local data symbols should be emitted with `l_` / `L_` (no leading `_`).
        module.data.push(DataObject {
            symbol: decl(10, "__wz_rodata_0", Linkage::Local, SymbolKind::Data),
            section: SectionKind::Rodata,
            bytes: vec![1, 2, 3, 4],
            zero_fill_len: 0,
            align: 4,
            relocs: Vec::new(),
            address_significant: false,
            comdat: None,
            section_override: None,
        });
        module.data.push(DataObject {
            symbol: decl(11, "anon.42", Linkage::Local, SymbolKind::Data),
            section: SectionKind::Rodata,
            bytes: vec![5, 6, 7, 8],
            zero_fill_len: 0,
            align: 4,
            relocs: Vec::new(),
            address_significant: false,
            comdat: None,
            section_override: None,
        });
        module.data.push(DataObject {
            symbol: decl(12, "L_custom_const", Linkage::Local, SymbolKind::Data),
            section: SectionKind::Rodata,
            bytes: vec![9, 10, 11, 12],
            zero_fill_len: 0,
            align: 4,
            relocs: Vec::new(),
            address_significant: false,
            comdat: None,
            section_override: None,
        });

        module.debug_info = Some(DebugInfo {
            producer: "whizzler-v2-test".to_owned(),
            comp_dir: "/tmp".to_owned(),
            main_file: "test.rs".to_owned(),
            files: vec![DebugFile {
                path: "test.rs".to_owned(),
                directory: Some("/tmp".to_owned()),
                md5: None,
            }],
            dwarf_version: DwarfVersion::V4,
            emit_codeview: false,
            types: Vec::new(),
        });

        let opts = ObjectOptions {
            unwind_info: true,
            fold_identical: false,
            fold_rodata: false,
            debug_format: DebugFormat::Dwarf,
            ..ObjectOptions::default()
        };
        let bytes = write_object(&target, &module, &opts).expect("Mach-O emit failed");
        let parsed = object::File::parse(bytes.as_slice()).expect("Mach-O parse failed");

        // 1. Zero __TEXT,__eh_frame emitted; compact unwind carries UNWIND_ARM64_MODE_FRAME | UNWIND_HAS_LSDA.
        assert!(
            parsed.section_by_name("__eh_frame").is_none(),
            "compact unwind with LSDA must not emit __eh_frame"
        );
        assert!(parsed.section_by_name("__gcc_except_tab").is_some());
        let cu = parsed
            .section_by_name("__compact_unwind")
            .expect("missing __compact_unwind");
        let cu_data = cu.data().unwrap();
        assert_eq!(cu_data.len(), 32);
        let enc = u32::from_le_bytes(cu_data[12..16].try_into().unwrap());
        assert_eq!(enc, UNWIND_ARM64_MODE_FRAME | UNWIND_HAS_LSDA);
        // Compact unwind entry must have 3 relocs: func (0), personality (16), lsda (24).
        let cu_reloc_offsets: Vec<u64> = cu.relocations().map(|(off, _)| off).collect();
        assert!(cu_reloc_offsets.contains(&0));
        assert!(cu_reloc_offsets.contains(&16));
        assert!(cu_reloc_offsets.contains(&24));

        // 2. LSDA label and local internal data symbols have no leading `_`.
        let sym_names: Vec<&str> = parsed
            .symbols()
            .filter_map(|s| s.name().ok())
            .collect();
        assert!(sym_names.contains(&"l_wz_lsda_0"), "missing l_wz_lsda_0: {sym_names:?}");
        assert!(!sym_names.contains(&"_l_wz_lsda_0"));
        assert!(sym_names.contains(&"l___wz_rodata_0"), "missing l___wz_rodata_0: {sym_names:?}");
        assert!(!sym_names.contains(&"___wz_rodata_0"));
        assert!(sym_names.contains(&"l_anon.42"), "missing l_anon.42: {sym_names:?}");
        assert!(sym_names.contains(&"l_custom_const"), "missing l_custom_const: {sym_names:?}");

        // 3. Single contiguous __text section omits __debug_ranges.
        assert!(parsed.section_by_name("__debug_ranges").is_none());
        assert!(parsed.section_by_name("__debug_info").is_some());
        assert!(parsed.section_by_name("__debug_line").is_some());

        // 4. On macOS, verify the emitted Mach-O DWARF passes `dwarfdump --verify`.
        #[cfg(target_os = "macos")]
        {
            let tmp = std::env::temp_dir().join(format!(
                "wz_obj_step3_verify_{}.o",
                std::process::id()
            ));
            std::fs::write(&tmp, &bytes).expect("failed to write temp .o");
            let out = std::process::Command::new("dwarfdump")
                .arg("--verify")
                .arg(&tmp)
                .output()
                .expect("failed to invoke dwarfdump");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "dwarfdump --verify failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn macho_cleanup_lsda_uses_1byte_align_and_linker_private_eh_frame_label() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let make_func = |id: u32, name: &str, cs_start: u32, has_type_table: bool, dwarf: bool| {
            let lsda = ItaniumLsda {
                call_sites: vec![ItaniumCallSite {
                    start: cs_start,
                    length: 4,
                    landing_pad: 4,
                    action: if has_type_table { 1 } else { 0 },
                }],
                actions: if has_type_table {
                    vec![crate::model::ItaniumAction {
                        type_filter: 1,
                        next_disp: 0,
                    }]
                } else {
                    Vec::new()
                },
                type_table: if has_type_table {
                    vec![Some(ObjSymbolId(101))]
                } else {
                    Vec::new()
                },
                filter_table: Vec::new(),
            };
            let unwind = if dwarf {
                UnwindRecord::DwarfCfi {
                    cfi_ops: Vec::new(),
                    lsda: Some(lsda),
                    personality: Some(ObjSymbolId(100)),
                }
            } else {
                UnwindRecord::MachoCompact {
                    encoding: UNWIND_ARM64_MODE_FRAME | UNWIND_HAS_LSDA,
                    fallback_cfi: None,
                    lsda: Some(lsda),
                    personality: Some(ObjSymbolId(100)),
                }
            };
            DefinedFunction {
                symbol: decl(id, name, Linkage::Global, SymbolKind::Function),
                bytes: [0xc0, 0x03, 0x5f, 0xd6].repeat(36),
                align: 4,
                relocs: Vec::new(),
                unwind: Some(unwind),
                cold: false,
                address_significant: true,
                comdat: None,
                section_override: None,
                line_entries: Vec::new(),
                local_vars: Vec::new(),
            }
        };

        let opts = ObjectOptions {
            unwind_info: true,
            fold_identical: false,
            fold_rodata: false,
            debug_format: DebugFormat::None,
            ..ObjectOptions::default()
        };

        // Two cleanup-only LSDAs (9 bytes + 8 bytes) must pack to 17 bytes (align 1), not 20.
        let mut cleanup_mod = ObjectModule::new(target);
        cleanup_mod.extern_symbols.push(decl(
            100,
            "rust_eh_personality",
            Linkage::External,
            SymbolKind::Function,
        ));
        cleanup_mod.functions.push(make_func(1, "f_cleanup_9b", 128, false, false));
        cleanup_mod.functions.push(make_func(2, "f_cleanup_8b", 0, false, false));
        let cleanup_bytes = write_object(&target, &cleanup_mod, &opts).expect("cleanup Mach-O emit");
        let cleanup_parsed = object::File::parse(cleanup_bytes.as_slice()).expect("parse cleanup");
        let except_tab = cleanup_parsed
            .section_by_name("__gcc_except_tab")
            .expect("missing __gcc_except_tab");
        assert_eq!(
            except_tab.data().unwrap().len(),
            17,
            "cleanup-only LSDAs must pack with 1-byte alignment (9 + 8 = 17)"
        );
        let cleanup_syms: Vec<&str> = cleanup_parsed
            .symbols()
            .filter_map(|s| s.name().ok())
            .collect();
        assert!(cleanup_syms.contains(&"l_wz_lsda_0"));
        assert!(cleanup_syms.contains(&"l_wz_lsda_1"));
        assert!(!cleanup_syms.contains(&"L_wz_lsda_0"));

        // Non-empty type table keeps 4-byte alignment, and DWARF fallback uses `l_wz_eh_frame_begin`.
        let mut tt_mod = ObjectModule::new(target);
        tt_mod.extern_symbols.push(decl(
            100,
            "rust_eh_personality",
            Linkage::External,
            SymbolKind::Function,
        ));
        tt_mod.extern_symbols.push(decl(
            101,
            "catch_type_info",
            Linkage::External,
            SymbolKind::Data,
        ));
        tt_mod.functions.push(make_func(1, "a_cleanup_9b", 128, false, false));
        tt_mod.functions.push(make_func(2, "z_catch_tt", 0, true, true));
        let tt_bytes = write_object(&target, &tt_mod, &opts).expect("catch Mach-O emit");
        let tt_parsed = object::File::parse(tt_bytes.as_slice()).expect("parse catch");
        let tt_except = tt_parsed
            .section_by_name("__gcc_except_tab")
            .expect("missing __gcc_except_tab");
        let lsda1_off = tt_parsed
            .symbols()
            .find(|s| s.name().ok() == Some("l_wz_lsda_1"))
            .expect("missing l_wz_lsda_1")
            .address()
            - tt_except.address();
        assert_eq!(
            lsda1_off,
            12,
            "LSDA with type_table/reloc must stay 4-byte aligned after 9-byte cleanup LSDA"
        );
        assert!(
            tt_except.data().unwrap().len() > 12,
            "catch LSDA payload must follow 4-byte aligned offset 12"
        );
        let tt_syms: Vec<&str> = tt_parsed.symbols().filter_map(|s| s.name().ok()).collect();
        assert!(tt_syms.contains(&"l_wz_eh_frame_begin"), "missing l_wz_eh_frame_begin: {tt_syms:?}");
        assert!(!tt_syms.contains(&"L_wz_eh_frame_begin"));
        assert!(!tt_syms.contains(&"_l_wz_eh_frame_begin"));
    }
}
