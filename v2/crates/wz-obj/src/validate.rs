//! Strict fail-closed pre-emission validation for [`ObjectModule`].
//!
//! Every malformed symbol table, out-of-bounds or misaligned relocation,
//! invalid alignment, incompatible format/arch relocation, or broken unwind /
//! debug reference is rejected cleanly with [`ObjectError`] before any binary
//! writer executes.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_target::{Arch, ObjectFormat, TargetSpec};

use crate::model::{
    CfiOp, CoffGccUnwindBase, DataObject, DebugFormat, DebugInfo, DebugType, DebugTypeId,
    DefinedFunction, ItaniumLsda, Linkage, MsvcSehFuncInfo, ObjSymbolId, ObjectError, ObjectModule,
    ObjectOptions, RelocKind, Relocation, SectionKind, SymbolDecl, SymbolKind, UnwindRecord,
    Visibility, Win64UnwindCode,
};

/// Maximum alignment permitted on ELF64 and Mach-O 64 (1 MiB).
const MAX_ELF_MACHO_ALIGN: u32 = 1 << 20;

/// Maximum zero-fill allocation materialized into PE/COFF `.tls$` for `SectionKind::TlsBss` (64 MiB).
pub(crate) const MAX_COFF_TLS_BSS_BYTES: u64 = 64 * 1024 * 1024;

/// Maximum 64-bit BSS object or cumulative section size on ELF64 and Mach-O 64 (128 TiB).
const MAX_64BIT_BSS_BYTES: u64 = 1u64 << 47;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct SectionLayoutKind {
    is_code: bool,
    is_bss: bool,
    is_tls: bool,
}

/// Validates `module` against `target` and `options`.
pub(crate) fn validate_module(
    target: &TargetSpec,
    module: &ObjectModule,
    options: &ObjectOptions,
) -> Result<(), ObjectError> {
    if module.target != *target {
        return Err(ObjectError::TargetMismatch {
            expected: target.to_string(),
            actual: module.target.to_string(),
        });
    }

    let format = target.object_format();
    let arch = target.arch;

    if format == ObjectFormat::Wasm || arch == Arch::Wasm32 {
        return Err(ObjectError::EmitError(
            "ObjectFormat::Wasm is emitted by `wz-wasm`, not `wz-obj`".into(),
        ));
    }

    if options.debug_format == DebugFormat::CodeView && format != ObjectFormat::Coff {
        return Err(ObjectError::InvalidDebugInfo {
            reason: format!("CodeView debug format is only supported on PE/COFF, not {format}"),
        });
    }

    // 1. Collect and validate all symbol declarations and unique IDs / linker names.
    let mut declared_ids: FxHashSet<ObjSymbolId> = FxHashSet::default();
    let mut defined_funcs: FxHashMap<ObjSymbolId, &DefinedFunction> = FxHashMap::default();
    let mut seen_names: FxHashSet<(u8, &str)> = FxHashSet::default();
    let retained_set: FxHashSet<ObjSymbolId> = module.retained_symbols.iter().copied().collect();
    let emit_debug = matches!(options.debug_format, DebugFormat::Dwarf | DebugFormat::Auto);
    let strip_local_symbols = options.strip_local_symbols;
    let mut reserved_l_names: FxHashSet<&str> = FxHashSet::default();
    if format == ObjectFormat::MachO {
        for func in &module.functions {
            crate::macho::record_macho_reserved_l_name(
                &func.symbol,
                false,
                retained_set.contains(&func.symbol.id),
                &mut reserved_l_names,
            );
        }
        for alias in &module.function_aliases {
            crate::macho::record_macho_reserved_l_name(
                &alias.symbol,
                false,
                retained_set.contains(&alias.symbol.id),
                &mut reserved_l_names,
            );
        }
        for data in &module.data {
            crate::macho::record_macho_reserved_l_name(
                &data.symbol,
                false,
                retained_set.contains(&data.symbol.id),
                &mut reserved_l_names,
            );
        }
        for alias in &module.data_aliases {
            crate::macho::record_macho_reserved_l_name(
                &alias.symbol,
                false,
                retained_set.contains(&alias.symbol.id),
                &mut reserved_l_names,
            );
        }
        for ext in &module.extern_symbols {
            crate::macho::record_macho_reserved_l_name(ext, true, false, &mut reserved_l_names);
        }
    }

    for func in &module.functions {
        validate_symbol_common(
            &func.symbol,
            format,
            false,
            retained_set.contains(&func.symbol.id),
            emit_debug,
            strip_local_symbols,
            func.address_significant,
            &reserved_l_names,
            &mut declared_ids,
            &mut seen_names,
        )?;
        if func.symbol.kind != SymbolKind::Function {
            return Err(ObjectError::InvalidSectionForSymbolKind {
                symbol: func.symbol.id,
                kind: func.symbol.kind,
                section: if func.cold {
                    SectionKind::TextCold
                } else {
                    SectionKind::Text
                },
            });
        }
        match func.symbol.linkage {
            Linkage::Local | Linkage::Global | Linkage::Weak => {}
            other => {
                return Err(ObjectError::InvalidLinkage {
                    symbol: func.symbol.id,
                    linkage: other,
                    reason: "defined functions must have Local, Global, or Weak linkage".into(),
                });
            }
        }
        defined_funcs.insert(func.symbol.id, func);
    }

    for alias in &module.function_aliases {
        validate_symbol_common(
            &alias.symbol,
            format,
            false,
            retained_set.contains(&alias.symbol.id),
            emit_debug,
            strip_local_symbols,
            true,
            &reserved_l_names,
            &mut declared_ids,
            &mut seen_names,
        )?;
        if alias.symbol.kind != SymbolKind::Function {
            return Err(ObjectError::InvalidSectionForSymbolKind {
                symbol: alias.symbol.id,
                kind: alias.symbol.kind,
                section: SectionKind::Text,
            });
        }
        match alias.symbol.linkage {
            Linkage::Local | Linkage::Global | Linkage::Weak => {}
            other => {
                return Err(ObjectError::InvalidLinkage {
                    symbol: alias.symbol.id,
                    linkage: other,
                    reason: "function aliases must have Local, Global, or Weak linkage".into(),
                });
            }
        }
        if defined_funcs.get(&alias.target).is_none_or(|f| alias.offset > f.bytes.len() as u64) {
            return Err(ObjectError::UnresolvedSymbol {
                symbol: alias.target,
                context: format!("function alias {:?} target", alias.symbol.name),
            });
        }
    }

    let mut defined_data: FxHashMap<ObjSymbolId, &DataObject> = FxHashMap::default();
    for data in &module.data {
        validate_symbol_common(
            &data.symbol,
            format,
            false,
            retained_set.contains(&data.symbol.id),
            emit_debug,
            strip_local_symbols,
            data.address_significant,
            &reserved_l_names,
            &mut declared_ids,
            &mut seen_names,
        )?;
        validate_data_symbol_and_section(data, format)?;
        defined_data.insert(data.symbol.id, data);
    }

    for alias in &module.data_aliases {
        validate_symbol_common(
            &alias.symbol,
            format,
            false,
            retained_set.contains(&alias.symbol.id),
            emit_debug,
            strip_local_symbols,
            true,
            &reserved_l_names,
            &mut declared_ids,
            &mut seen_names,
        )?;
        if !matches!(alias.symbol.kind, SymbolKind::Data | SymbolKind::Tls) {
            return Err(ObjectError::InvalidSectionForSymbolKind {
                symbol: alias.symbol.id,
                kind: alias.symbol.kind,
                section: SectionKind::Data,
            });
        }
        match alias.symbol.linkage {
            Linkage::Local | Linkage::Global | Linkage::Weak => {}
            other => {
                return Err(ObjectError::InvalidLinkage {
                    symbol: alias.symbol.id,
                    linkage: other,
                    reason: "data aliases must have Local, Global, or Weak linkage".into(),
                });
            }
        }
        if !defined_data.contains_key(&alias.target) {
            return Err(ObjectError::UnresolvedSymbol {
                symbol: alias.target,
                context: format!("data alias {:?} target", alias.symbol.name),
            });
        }
    }

    for ext in &module.extern_symbols {
        validate_symbol_common(
            ext,
            format,
            true,
            false,
            emit_debug,
            strip_local_symbols,
            true,
            &reserved_l_names,
            &mut declared_ids,
            &mut seen_names,
        )?;
        match ext.linkage {
            Linkage::External | Linkage::ExternalWeak => {}
            other => {
                return Err(ObjectError::InvalidLinkage {
                    symbol: ext.id,
                    linkage: other,
                    reason: "extern_symbols entries must have External or ExternalWeak linkage"
                        .into(),
                });
            }
        }
    }

    if let Some(personality) = module.personality
        && !declared_ids.contains(&personality)
    {
        return Err(ObjectError::UnresolvedSymbol {
            symbol: personality,
            context: "module.personality".into(),
        });
    }

    validate_symbol_references(module)?;

    // 2. Validate defined functions: alignments, section overrides, relocations, unwind records.
    let mut explicit_sections: FxHashMap<&str, SectionLayoutKind> = FxHashMap::default();
    let mut macho_explicit_sections: FxHashMap<(&str, &str), SectionLayoutKind> =
        FxHashMap::default();
    let mut elf_shared_sections: FxHashMap<String, SectionLayoutKind> = FxHashMap::default();

    for func in &module.functions {
        validate_alignment(func.symbol.id, func.align, format)?;
        if u32::try_from(func.bytes.len()).is_err() {
            return Err(ObjectError::EmitError(format!(
                "function {:?} byte length {} exceeds u32::MAX",
                func.symbol.name,
                func.bytes.len()
            )));
        }
        if let Some(ref comdat) = func.comdat
            && comdat.contains('\0')
        {
            return Err(ObjectError::InvalidSectionName {
                symbol: func.symbol.id,
                section: comdat.clone(),
                reason: "COMDAT group name must not contain interior NUL bytes".into(),
            });
        }
        let fn_kind = SectionLayoutKind {
            is_code: true,
            is_bss: false,
            is_tls: false,
        };
        if let Some(ref sec) = func.section_override {
            validate_section_name(func.symbol.id, sec, format)?;
            record_section_kind(
                &mut explicit_sections,
                sec.as_str(),
                func.symbol.id,
                sec,
                fn_kind,
            )?;
            if format == ObjectFormat::MachO {
                let norm = normalize_macho_section(sec, "__TEXT");
                record_section_kind(
                    &mut macho_explicit_sections,
                    norm,
                    func.symbol.id,
                    sec,
                    fn_kind,
                )?;
            }
        }
        if format == ObjectFormat::Elf && func.comdat.is_none() {
            if let Some(ref sec) = func.section_override {
                record_section_kind(
                    &mut elf_shared_sections,
                    sec.clone(),
                    func.symbol.id,
                    sec,
                    fn_kind,
                )?;
            } else if !(options.cold_section_split && func.cold) {
                record_section_kind(
                    &mut elf_shared_sections,
                    ".text".to_owned(),
                    func.symbol.id,
                    ".text",
                    fn_kind,
                )?;
            }
        }
        validate_relocations(
            func.symbol.id,
            &func.relocs,
            func.bytes.len(),
            format,
            arch,
            target,
        )?;
        if let Some(ref unwind) = func.unwind {
            validate_unwind(
                func,
                unwind,
                format,
                arch,
                module.personality,
                &declared_ids,
                &defined_funcs,
            )?;
        }
        for var in &func.local_vars {
            check_no_nul(&var.name, "DebugVariable name")?;
        }
    }

    // 3. Validate defined data objects: alignments, BSS/literal bounds, section overrides, relocs.
    let mut bss_section_sizes: FxHashMap<String, u64> = FxHashMap::default();
    let mut total_coff_tls_bss: u64 = 0;
    let mut total_macho_bss: u64 = 0;

    for data in &module.data {
        validate_alignment(data.symbol.id, data.align, format)?;
        if let Some(ref comdat) = data.comdat
            && comdat.contains('\0')
        {
            return Err(ObjectError::InvalidSectionName {
                symbol: data.symbol.id,
                section: comdat.clone(),
                reason: "COMDAT group name must not contain interior NUL bytes".into(),
            });
        }
        if let Some(ref sec) = data.section_override {
            validate_section_name(data.symbol.id, sec, format)?;
        }
        if let SectionKind::Custom(ref sec) = data.section {
            validate_section_name(data.symbol.id, sec, format)?;
        }
        validate_data_payload(data, format)?;

        if data.symbol.linkage == Linkage::Common && format == ObjectFormat::MachO {
            let effective_len = if data.zero_fill_len == 0 {
                1
            } else {
                data.zero_fill_len
            };
            total_macho_bss = total_macho_bss
                .checked_add(effective_len)
                .ok_or_else(|| ObjectError::InvalidBssSize {
                    symbol: data.symbol.id,
                    size: data.zero_fill_len,
                    reason: "cumulative Mach-O BSS/Common size overflow".into(),
                })?;
            if total_macho_bss > MAX_64BIT_BSS_BYTES {
                return Err(ObjectError::InvalidBssSize {
                    symbol: data.symbol.id,
                    size: total_macho_bss,
                    reason: format!(
                        "cumulative Mach-O BSS/Common size exceeds {MAX_64BIT_BSS_BYTES}-byte cap"
                    ),
                });
            }
        }

        if data.symbol.linkage != Linkage::Common {
            let data_kind = SectionLayoutKind {
                is_code: false,
                is_bss: data.section.is_bss(),
                is_tls: matches!(data.section, SectionKind::TlsData | SectionKind::TlsBss),
            };
            let explicit_name = data.section_override.as_deref().or(match &data.section {
                SectionKind::Custom(name) => Some(name.as_str()),
                _ => None,
            });
            if let Some(sec) = explicit_name {
                record_section_kind(&mut explicit_sections, sec, data.symbol.id, sec, data_kind)?;
                if format == ObjectFormat::MachO {
                    let norm = normalize_macho_section(sec, "__DATA");
                    record_section_kind(
                        &mut macho_explicit_sections,
                        norm,
                        data.symbol.id,
                        sec,
                        data_kind,
                    )?;
                }
            }
            if format == ObjectFormat::Elf && data.comdat.is_none() {
                let elf_name = explicit_name
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| default_elf_data_section_name(&data.section, !data.relocs.is_empty()));
                record_section_kind(
                    &mut elf_shared_sections,
                    elf_name.clone(),
                    data.symbol.id,
                    &elf_name,
                    data_kind,
                )?;
            }

            if data.section.is_bss() {
                let bss_key = if let Some(ref ov) = data.section_override {
                    if format == ObjectFormat::MachO {
                        let (seg, sect) = normalize_macho_section(ov, "__DATA");
                        format!("{seg},{sect}")
                    } else {
                        ov.clone()
                    }
                } else if data.section == SectionKind::TlsBss {
                    ".tbss".to_owned()
                } else {
                    ".bss".to_owned()
                };
                let align_u64 = u64::from(data.align);
                let mask = align_u64 - 1;
                let effective_len = if format == ObjectFormat::MachO && data.zero_fill_len == 0 {
                    1
                } else {
                    data.zero_fill_len
                };
                let cur = bss_section_sizes.entry(bss_key).or_insert(0);
                let aligned = if (*cur & mask) != 0 {
                    cur.checked_add(mask).ok_or_else(|| ObjectError::InvalidBssSize {
                        symbol: data.symbol.id,
                        size: data.zero_fill_len,
                        reason: "BSS section alignment offset overflow".into(),
                    })? & !mask
                } else {
                    *cur
                };
                let new_size =
                    aligned
                        .checked_add(effective_len)
                        .ok_or_else(|| ObjectError::InvalidBssSize {
                            symbol: data.symbol.id,
                            size: data.zero_fill_len,
                            reason: "cumulative BSS section size overflow".into(),
                        })?;

                match format {
                    ObjectFormat::Coff => {
                        if data.section == SectionKind::TlsBss {
                            total_coff_tls_bss = total_coff_tls_bss
                                .checked_add(data.zero_fill_len)
                                .ok_or_else(|| ObjectError::InvalidBssSize {
                                    symbol: data.symbol.id,
                                    size: data.zero_fill_len,
                                    reason: "cumulative COFF TlsBss size overflow".into(),
                                })?;
                            if total_coff_tls_bss > MAX_COFF_TLS_BSS_BYTES {
                                return Err(ObjectError::InvalidBssSize {
                                    symbol: data.symbol.id,
                                    size: total_coff_tls_bss,
                                    reason: format!(
                                        "cumulative COFF TlsBss size exceeds {MAX_COFF_TLS_BSS_BYTES}-byte cap"
                                    ),
                                });
                            }
                        } else if new_size > u64::from(u32::MAX) {
                            return Err(ObjectError::InvalidBssSize {
                                symbol: data.symbol.id,
                                size: new_size,
                                reason: "cumulative COFF BSS section size exceeds u32::MAX".into(),
                            });
                        }
                    }
                    ObjectFormat::Elf => {
                        if new_size > MAX_64BIT_BSS_BYTES {
                            return Err(ObjectError::InvalidBssSize {
                                symbol: data.symbol.id,
                                size: new_size,
                                reason: format!(
                                    "cumulative ELF BSS section size exceeds {MAX_64BIT_BSS_BYTES}-byte cap"
                                ),
                            });
                        }
                    }
                    ObjectFormat::MachO => {
                        total_macho_bss = total_macho_bss
                            .checked_add(new_size - *cur)
                            .ok_or_else(|| ObjectError::InvalidBssSize {
                                symbol: data.symbol.id,
                                size: data.zero_fill_len,
                                reason: "cumulative Mach-O BSS size overflow".into(),
                            })?;
                        if new_size > MAX_64BIT_BSS_BYTES || total_macho_bss > MAX_64BIT_BSS_BYTES {
                            return Err(ObjectError::InvalidBssSize {
                                symbol: data.symbol.id,
                                size: new_size,
                                reason: format!(
                                    "cumulative Mach-O BSS section size exceeds {MAX_64BIT_BSS_BYTES}-byte cap"
                                ),
                            });
                        }
                    }
                    ObjectFormat::Wasm => {
                        return Err(ObjectError::EmitError(
                            "ObjectFormat::Wasm is emitted by `wz-wasm`, not `wz-obj`".into(),
                        ));
                    }
                }
                *cur = new_size;
            }
        }

        validate_relocations(
            data.symbol.id,
            &data.relocs,
            data.bytes.len(),
            format,
            arch,
            target,
        )?;
    }

    // 4. Validate debug info if present.
    if let Some(ref debug_info) = module.debug_info {
        validate_debug_info(debug_info, &module.functions)?;
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_symbol_common<'a>(
    sym: &'a SymbolDecl,
    format: ObjectFormat,
    is_extern: bool,
    retained: bool,
    emit_debug: bool,
    strip_local_symbols: bool,
    address_significant: bool,
    reserved_l_names: &FxHashSet<&str>,
    declared_ids: &mut FxHashSet<ObjSymbolId>,
    seen_names: &mut FxHashSet<(u8, &'a str)>,
) -> Result<(), ObjectError> {
    if !declared_ids.insert(sym.id) {
        return Err(ObjectError::DuplicateSymbolId { symbol: sym.id });
    }

    if sym.name.contains('\0') {
        return Err(ObjectError::InvalidSymbolName {
            symbol: sym.id,
            name: sym.name.clone(),
            reason: "symbol name must not contain interior NUL bytes".into(),
        });
    }

    let (raw, _) = sym.raw_name_and_verbatim();
    if raw.is_empty() {
        return Err(ObjectError::EmptySymbolName { symbol: sym.id });
    }

    let name_key = if format == ObjectFormat::MachO {
        crate::macho::macho_emitted_name_key(
            sym,
            is_extern,
            retained,
            emit_debug,
            strip_local_symbols,
            address_significant,
            reserved_l_names,
        )
    } else {
        (0, raw)
    };
    if !seen_names.insert(name_key) {
        let emitted = if format == ObjectFormat::MachO {
            crate::macho::macho_emitted_name_from_key(name_key)
        } else {
            sym.linker_name(format)
        };
        return Err(ObjectError::DuplicateSymbolName { name: emitted });
    }

    if sym.linkage == Linkage::Local && sym.visibility == Visibility::Protected {
        return Err(ObjectError::InvalidVisibility {
            symbol: sym.id,
            linkage: sym.linkage,
            visibility: sym.visibility,
        });
    }

    if sym.weak_import && !matches!(sym.linkage, Linkage::External | Linkage::ExternalWeak) {
        return Err(ObjectError::InvalidWeakImport {
            symbol: sym.id,
            linkage: sym.linkage,
        });
    }

    Ok(())
}

fn validate_data_symbol_and_section(
    data: &DataObject,
    _format: ObjectFormat,
) -> Result<(), ObjectError> {
    match data.symbol.linkage {
        Linkage::Local | Linkage::Global | Linkage::Weak | Linkage::Common => {}
        other => {
            return Err(ObjectError::InvalidLinkage {
                symbol: data.symbol.id,
                linkage: other,
                reason: "defined data objects must have Local, Global, Weak, or Common linkage"
                    .into(),
            });
        }
    }

    if data.symbol.kind == SymbolKind::Function {
        return Err(ObjectError::InvalidSectionForSymbolKind {
            symbol: data.symbol.id,
            kind: data.symbol.kind,
            section: data.section.clone(),
        });
    }

    if matches!(data.section, SectionKind::Text | SectionKind::TextCold) {
        return Err(ObjectError::InvalidSectionForSymbolKind {
            symbol: data.symbol.id,
            kind: data.symbol.kind,
            section: data.section.clone(),
        });
    }

    let is_tls_section = matches!(data.section, SectionKind::TlsData | SectionKind::TlsBss);
    let is_custom = matches!(data.section, SectionKind::Custom(_));
    if data.symbol.kind == SymbolKind::Tls && !is_tls_section && !is_custom {
        return Err(ObjectError::InvalidSectionForSymbolKind {
            symbol: data.symbol.id,
            kind: data.symbol.kind,
            section: data.section.clone(),
        });
    }
    if is_tls_section && data.symbol.kind != SymbolKind::Tls {
        return Err(ObjectError::InvalidSectionForSymbolKind {
            symbol: data.symbol.id,
            kind: data.symbol.kind,
            section: data.section.clone(),
        });
    }

    if data.symbol.linkage == Linkage::Common && data.section != SectionKind::Bss {
        return Err(ObjectError::InvalidSectionForSymbolKind {
            symbol: data.symbol.id,
            kind: data.symbol.kind,
            section: data.section.clone(),
        });
    }

    Ok(())
}

fn validate_data_payload(data: &DataObject, format: ObjectFormat) -> Result<(), ObjectError> {
    if u32::try_from(data.bytes.len()).is_err() {
        return Err(ObjectError::EmitError(format!(
            "data object {:?} byte length {} exceeds u32::MAX",
            data.symbol.name,
            data.bytes.len()
        )));
    }

    if data.zero_fill_len > 0 && !data.section.is_bss() {
        return Err(ObjectError::InvalidSectionForSymbolKind {
            symbol: data.symbol.id,
            kind: data.symbol.kind,
            section: data.section.clone(),
        });
    }

    if (data.section.is_bss() || data.zero_fill_len > 0)
        && (!data.bytes.is_empty() || !data.relocs.is_empty())
    {
        return Err(ObjectError::InvalidBssPayload {
            symbol: data.symbol.id,
            bytes_len: data.bytes.len(),
            relocs_len: data.relocs.len(),
        });
    }

    if data.section.is_bss() {
        match format {
            ObjectFormat::Coff => {
                if data.section == SectionKind::TlsBss && data.zero_fill_len > MAX_COFF_TLS_BSS_BYTES
                {
                    return Err(ObjectError::InvalidBssSize {
                        symbol: data.symbol.id,
                        size: data.zero_fill_len,
                        reason: format!(
                            "COFF TlsBss zero_fill_len exceeds {MAX_COFF_TLS_BSS_BYTES}-byte cap"
                        ),
                    });
                }
                if data.zero_fill_len > u64::from(u32::MAX) {
                    return Err(ObjectError::InvalidBssSize {
                        symbol: data.symbol.id,
                        size: data.zero_fill_len,
                        reason: "COFF BSS/Common zero_fill_len cannot exceed u32::MAX".into(),
                    });
                }
            }
            ObjectFormat::Elf | ObjectFormat::MachO => {
                if data.zero_fill_len > MAX_64BIT_BSS_BYTES {
                    return Err(ObjectError::InvalidBssSize {
                        symbol: data.symbol.id,
                        size: data.zero_fill_len,
                        reason: format!(
                            "{format} BSS zero_fill_len exceeds {MAX_64BIT_BSS_BYTES}-byte cap"
                        ),
                    });
                }
            }
            ObjectFormat::Wasm => {
                return Err(ObjectError::EmitError(
                    "ObjectFormat::Wasm is emitted by `wz-wasm`, not `wz-obj`".into(),
                ));
            }
        }
    }

    if let Some(lit_width) = data.section.literal_width()
        && (data.bytes.is_empty() || !data.bytes.len().is_multiple_of(lit_width))
    {
        return Err(ObjectError::InvalidLiteralSize {
            symbol: data.symbol.id,
            section: data.section.clone(),
            bytes_len: data.bytes.len(),
        });
    }

    Ok(())
}

fn validate_alignment(
    symbol: ObjSymbolId,
    align: u32,
    format: ObjectFormat,
) -> Result<(), ObjectError> {
    if !align.is_power_of_two() {
        return Err(ObjectError::InvalidAlignment {
            symbol,
            align,
            reason: "alignment must be a non-zero power of two".into(),
        });
    }
    if format == ObjectFormat::Coff && align > 8192 {
        return Err(ObjectError::InvalidAlignment {
            symbol,
            align,
            reason: "COFF section alignment cannot exceed 8192 bytes".into(),
        });
    }
    if matches!(format, ObjectFormat::Elf | ObjectFormat::MachO) && align > MAX_ELF_MACHO_ALIGN {
        return Err(ObjectError::InvalidAlignment {
            symbol,
            align,
            reason: format!(
                "{format} section alignment cannot exceed {MAX_ELF_MACHO_ALIGN} bytes (1 MiB)"
            ),
        });
    }
    Ok(())
}

const MACHO_SECTION_TYPES: &[(&str, u32)] = &[
    ("regular", object::macho::S_REGULAR),
    ("zerofill", object::macho::S_ZEROFILL),
    ("cstring_literals", object::macho::S_CSTRING_LITERALS),
    ("4byte_literals", object::macho::S_4BYTE_LITERALS),
    ("8byte_literals", object::macho::S_8BYTE_LITERALS),
    ("16byte_literals", object::macho::S_16BYTE_LITERALS),
    ("literal_pointers", object::macho::S_LITERAL_POINTERS),
    ("non_lazy_symbol_pointers", object::macho::S_NON_LAZY_SYMBOL_POINTERS),
    ("lazy_symbol_pointers", object::macho::S_LAZY_SYMBOL_POINTERS),
    ("symbol_stubs", object::macho::S_SYMBOL_STUBS),
    ("mod_init_funcs", object::macho::S_MOD_INIT_FUNC_POINTERS),
    ("mod_term_funcs", object::macho::S_MOD_TERM_FUNC_POINTERS),
    ("coalesced", object::macho::S_COALESCED),
    ("gb_zerofill", object::macho::S_GB_ZEROFILL),
    ("interposing", object::macho::S_INTERPOSING),
    ("dtrace_dof", object::macho::S_DTRACE_DOF),
    ("lazy_dylib_symbol_pointers", object::macho::S_LAZY_DYLIB_SYMBOL_POINTERS),
    ("thread_local_regular", object::macho::S_THREAD_LOCAL_REGULAR),
    ("thread_local_zerofill", object::macho::S_THREAD_LOCAL_ZEROFILL),
    ("thread_local_variables", object::macho::S_THREAD_LOCAL_VARIABLES),
    ("thread_local_variable_pointers", object::macho::S_THREAD_LOCAL_VARIABLE_POINTERS),
    (
        "thread_local_init_function_pointers",
        object::macho::S_THREAD_LOCAL_INIT_FUNCTION_POINTERS,
    ),
];

const MACHO_SECTION_ATTRS: &[(&str, u32)] = &[
    ("pure_instructions", object::macho::S_ATTR_PURE_INSTRUCTIONS),
    ("no_toc", object::macho::S_ATTR_NO_TOC),
    ("strip_static_syms", object::macho::S_ATTR_STRIP_STATIC_SYMS),
    ("no_dead_strip", object::macho::S_ATTR_NO_DEAD_STRIP),
    ("live_support", object::macho::S_ATTR_LIVE_SUPPORT),
    ("self_modifying_code", object::macho::S_ATTR_SELF_MODIFYING_CODE),
    ("debug", object::macho::S_ATTR_DEBUG),
    ("some_instructions", object::macho::S_ATTR_SOME_INSTRUCTIONS),
    ("ext_reloc", object::macho::S_ATTR_EXT_RELOC),
    ("loc_reloc", object::macho::S_ATTR_LOC_RELOC),
];

/// Startup and shutdown pointers only run from a section of their own type, which
/// `#[link_section = "__DATA,__mod_init_func"]` leaves out.
fn implied_macho_section_type(section: &str) -> Option<u32> {
    match section {
        "__mod_init_func" => Some(object::macho::S_MOD_INIT_FUNC_POINTERS),
        "__mod_term_func" => Some(object::macho::S_MOD_TERM_FUNC_POINTERS),
        _ => None,
    }
}

/// Parses a Mach-O section specifier `section` or `segment,section[,type[,attr1+attr2...]]`
/// into `(segment, section, optional_macho_flags)`.
pub(crate) fn parse_macho_section_spec<'a>(
    spec: &'a str,
    default_seg: &'a str,
) -> Result<(&'a str, &'a str, Option<u32>), &'static str> {
    let mut parts = spec.split(',');
    let first = parts.next().unwrap_or("");
    let Some(second) = parts.next() else {
        if first.is_empty() {
            return Err("section name must not be empty");
        }
        if first.len() > 16 {
            return Err("Mach-O section name cannot exceed 16 bytes");
        }
        return Ok((default_seg, first, None));
    };

    let seg = first.trim();
    let sect = second.trim();
    if seg.is_empty() || sect.is_empty() {
        return Err("Mach-O segment and section names must both be non-empty");
    }
    if seg.len() > 16 || sect.len() > 16 {
        return Err("Mach-O segment and section names cannot exceed 16 bytes");
    }

    let Some(ty_str) = parts.next() else {
        return Ok((seg, sect, implied_macho_section_type(sect)));
    };
    let ty_key = ty_str.trim();
    let Some(&(_, ty_flags)) = MACHO_SECTION_TYPES.iter().find(|&&(k, _)| k == ty_key) else {
        return Err("unknown Mach-O section type in section specification");
    };

    let mut attr_flags: u32 = 0;
    if let Some(attrs_str) = parts.next() {
        for attr in attrs_str.split('+').map(str::trim).filter(|s| !s.is_empty()) {
            let Some(&(_, bit)) = MACHO_SECTION_ATTRS.iter().find(|&&(k, _)| k == attr) else {
                return Err("unknown Mach-O section attribute in section specification");
            };
            attr_flags |= bit;
        }
    }

    if parts.next().is_some() {
        return Err("Mach-O section specification has too many comma-separated components");
    }

    Ok((seg, sect, Some(ty_flags | attr_flags)))
}

fn validate_section_name(
    symbol: ObjSymbolId,
    section: &str,
    format: ObjectFormat,
) -> Result<(), ObjectError> {
    if section.is_empty() {
        return Err(ObjectError::InvalidSectionName {
            symbol,
            section: section.to_owned(),
            reason: "section name must not be empty".into(),
        });
    }
    if section.contains('\0') {
        return Err(ObjectError::InvalidSectionName {
            symbol,
            section: section.to_owned(),
            reason: "section name must not contain interior NUL bytes".into(),
        });
    }
    if format == ObjectFormat::MachO
        && let Err(reason) = parse_macho_section_spec(section, "__DATA")
    {
        return Err(ObjectError::InvalidSectionName {
            symbol,
            section: section.to_owned(),
            reason: reason.into(),
        });
    }
    Ok(())
}

fn normalize_macho_section<'a>(spec: &'a str, default_seg: &'a str) -> (&'a str, &'a str) {
    match parse_macho_section_spec(spec, default_seg) {
        Ok((seg, sect, _)) => (seg, sect),
        Err(_) => match spec.split_once(',') {
            Some((seg, sect)) => (seg, sect),
            None => (default_seg, spec),
        },
    }
}

fn default_elf_data_section_name(section: &SectionKind, has_relocs: bool) -> String {
    match section {
        SectionKind::Rodata => ".rodata".into(),
        SectionKind::RodataCString if !has_relocs => ".rodata.str1.1".into(),
        SectionKind::Literal4 if !has_relocs => ".rodata.cst4".into(),
        SectionKind::Literal8 if !has_relocs => ".rodata.cst8".into(),
        SectionKind::Literal16 if !has_relocs => ".rodata.cst16".into(),
        SectionKind::RodataCString
        | SectionKind::Literal4
        | SectionKind::Literal8
        | SectionKind::Literal16 => ".rodata".into(),
        SectionKind::DataRelRo => ".data.rel.ro".into(),
        SectionKind::Data => ".data".into(),
        SectionKind::Bss => ".bss".into(),
        SectionKind::TlsData => ".tdata".into(),
        SectionKind::TlsBss => ".tbss".into(),
        SectionKind::InitArray => ".init_array".into(),
        SectionKind::FiniArray => ".fini_array".into(),
        SectionKind::Custom(name) => name.clone(),
        SectionKind::Text | SectionKind::TextCold => ".text".into(),
    }
}

fn record_section_kind<K: Eq + std::hash::Hash>(
    map: &mut FxHashMap<K, SectionLayoutKind>,
    key: K,
    symbol: ObjSymbolId,
    section_label: &str,
    kind: SectionLayoutKind,
) -> Result<(), ObjectError> {
    if let Some(&existing) = map.get(&key) {
        if existing.is_code != kind.is_code {
            return Err(ObjectError::InvalidSectionName {
                symbol,
                section: section_label.to_owned(),
                reason: "section cannot mix executable functions and data objects".into(),
            });
        }
        if existing.is_bss != kind.is_bss {
            return Err(ObjectError::InvalidSectionName {
                symbol,
                section: section_label.to_owned(),
                reason: "section cannot mix BSS (zero-fill) and initialized data".into(),
            });
        }
        if existing.is_tls != kind.is_tls {
            return Err(ObjectError::InvalidSectionName {
                symbol,
                section: section_label.to_owned(),
                reason: "section cannot mix TLS and non-TLS objects".into(),
            });
        }
    } else {
        map.insert(key, kind);
    }
    Ok(())
}

fn validate_relocations(
    owner: ObjSymbolId,
    relocs: &[Relocation],
    payload_len: usize,
    format: ObjectFormat,
    arch: Arch,
    target: &TargetSpec,
) -> Result<(), ObjectError> {
    let mut subtractor_counts: FxHashMap<u32, usize> = FxHashMap::default();
    let mut abs64_counts: FxHashMap<u32, usize> = FxHashMap::default();

    for reloc in relocs {
        if !reloc.kind.is_supported_on(format, arch) {
            return Err(ObjectError::UnsupportedRelocation {
                symbol: owner,
                kind: reloc.kind,
                target: target.to_string(),
            });
        }

        if arch == Arch::AArch64 && reloc.kind.requires_arm64_align4() && reloc.offset % 4 != 0 {
            return Err(ObjectError::RelocationMisaligned {
                symbol: owner,
                offset: reloc.offset,
                required_align: 4,
                kind: reloc.kind,
            });
        }

        let width = reloc.kind.byte_width();
        let end = u64::from(reloc.offset)
            .checked_add(u64::from(width))
            .ok_or(ObjectError::RelocationOutOfBounds {
                symbol: owner,
                offset: reloc.offset,
                width,
                payload_len,
            })?;
        if end > payload_len as u64 {
            return Err(ObjectError::RelocationOutOfBounds {
                symbol: owner,
                offset: reloc.offset,
                width,
                payload_len,
            });
        }

        validate_reloc_addend(owner, reloc, format, arch)?;

        if format == ObjectFormat::MachO {
            if reloc.kind == RelocKind::Subtractor64 {
                *subtractor_counts.entry(reloc.offset).or_insert(0) += 1;
            } else if reloc.kind == RelocKind::Abs64 {
                *abs64_counts.entry(reloc.offset).or_insert(0) += 1;
            }
        }
    }

    if format == ObjectFormat::MachO {
        for (&offset, &sub_count) in &subtractor_counts {
            let abs_count = abs64_counts.get(&offset).copied().unwrap_or(0);
            if sub_count != 1 || abs_count != 1 {
                return Err(ObjectError::InvalidRelocationPairing {
                    symbol: owner,
                    offset,
                    reason: format!(
                        "Mach-O Subtractor64 requires exactly one paired Abs64 at the same offset (got {sub_count} Subtractor64, {abs_count} Abs64)"
                    ),
                });
            }
        }
    }

    Ok(())
}

fn validate_reloc_addend(
    owner: ObjSymbolId,
    reloc: &Relocation,
    format: ObjectFormat,
    arch: Arch,
) -> Result<(), ObjectError> {
    let check_sub_bias = |bias: i64, label: &str| -> Result<(), ObjectError> {
        if reloc.addend.checked_sub(bias).is_none() {
            return Err(ObjectError::InvalidRelocationAddend {
                symbol: owner,
                kind: reloc.kind,
                addend: reloc.addend,
                reason: format!("addend underflows when subtracting {label} bias {bias}"),
            });
        }
        Ok(())
    };

    let check_i32_implicit = |implicit: Option<i64>, label: &str| -> Result<(), ObjectError> {
        if implicit.and_then(|v| i32::try_from(v).ok()).is_none() {
            return Err(ObjectError::InvalidRelocationAddend {
                symbol: owner,
                kind: reloc.kind,
                addend: reloc.addend,
                reason: format!("{label} implicit 32-bit addend must fit in signed i32"),
            });
        }
        Ok(())
    };

    match (format, arch, reloc.kind) {
        // ELF x86-64 PC-relative bias checks (prevent `addend - bias` underflow).
        (ObjectFormat::Elf, Arch::X86_64, RelocKind::PcRel32Off1) => check_sub_bias(5, "ELF")?,
        (ObjectFormat::Elf, Arch::X86_64, RelocKind::PcRel32Off2) => check_sub_bias(6, "ELF")?,
        (ObjectFormat::Elf, Arch::X86_64, RelocKind::PcRel32Off3) => check_sub_bias(7, "ELF")?,
        (ObjectFormat::Elf, Arch::X86_64, RelocKind::PcRel32Off4) => check_sub_bias(8, "ELF")?,
        (ObjectFormat::Elf, Arch::X86_64, RelocKind::PcRel32Off5) => check_sub_bias(9, "ELF")?,
        (
            ObjectFormat::Elf,
            Arch::X86_64,
            RelocKind::CallRel32 | RelocKind::GotPcRel32 | RelocKind::GotPcRelX32
            | RelocKind::GotLoadPcRel32 | RelocKind::TlsGdX86 | RelocKind::TlsLdX86 | RelocKind::TlsIeX86,
        ) => check_sub_bias(4, "ELF")?,
        (ObjectFormat::Elf, Arch::AArch64, RelocKind::Arm64TlsGdCall) if reloc.addend != 0 => {
            return Err(ObjectError::InvalidRelocationAddend {
                symbol: owner, kind: reloc.kind, addend: reloc.addend,
                reason: "ELF Arm64TlsGdCall (TLSDESC_CALL) requires zero addend".to_owned(),
            });
        }

        // Mach-O ARM64 addend bounds.
        (
            ObjectFormat::MachO,
            Arch::AArch64,
            RelocKind::Arm64Branch26
            | RelocKind::Arm64Call26
            | RelocKind::Arm64Page21
            | RelocKind::Arm64PageOff12
            | RelocKind::Arm64PageOff12LdSt1
            | RelocKind::Arm64PageOff12LdSt2
            | RelocKind::Arm64PageOff12LdSt4
            | RelocKind::Arm64PageOff12LdSt8
            | RelocKind::Arm64PageOff12LdSt16,
        ) => {
            const MIN_ADDEND: i64 = -(1 << 23);
            const MAX_ADDEND: i64 = (1 << 23) - 1;
            if reloc.addend < MIN_ADDEND || reloc.addend > MAX_ADDEND {
                return Err(ObjectError::InvalidRelocationAddend {
                    symbol: owner,
                    kind: reloc.kind,
                    addend: reloc.addend,
                    reason: "ARM64_RELOC_ADDEND requires signed 24-bit addend".into(),
                });
            }
        }
        (
            ObjectFormat::MachO,
            Arch::AArch64,
            RelocKind::Arm64GotLoadPage21
            | RelocKind::Arm64GotLoadPageOff12
            | RelocKind::Arm64PointerToGot
            | RelocKind::Arm64TlvpLoadPage21
            | RelocKind::Arm64TlvpLoadPageOff12,
        ) if reloc.addend != 0 => {
            return Err(ObjectError::InvalidRelocationAddend {
                symbol: owner,
                kind: reloc.kind,
                addend: reloc.addend,
                reason: "Mach-O ARM64 GOT/TLVP relocation does not accept a non-zero addend".into(),
            });
        }
        (ObjectFormat::MachO, _, RelocKind::Subtractor64) if reloc.addend != 0 => {
            return Err(ObjectError::InvalidRelocationAddend {
                symbol: owner,
                kind: reloc.kind,
                addend: reloc.addend,
                reason: "place addend on the paired Abs64 relocation, not Subtractor64".into(),
            });
        }
        (ObjectFormat::MachO, _, RelocKind::Abs32) => {
            check_i32_implicit(Some(reloc.addend), "Mach-O Abs32")?;
        }
        (ObjectFormat::MachO, Arch::AArch64, RelocKind::PcRel32) => {
            check_i32_implicit(
                reloc.addend.checked_sub(i64::from(reloc.offset)),
                "Mach-O ARM64 PcRel32",
            )?;
        }
        (ObjectFormat::MachO, Arch::X86_64, RelocKind::PcRel32) => {
            check_i32_implicit(reloc.addend.checked_add(4), "Mach-O x86-64 PcRel32")?;
        }
        (ObjectFormat::MachO, Arch::X86_64, RelocKind::PcRel32Off1) => {
            check_sub_bias(5, "Mach-O")?;
            check_i32_implicit(Some(reloc.addend), "Mach-O x86-64 PcRel32Off1")?;
        }
        (ObjectFormat::MachO, Arch::X86_64, RelocKind::PcRel32Off2) => {
            check_sub_bias(6, "Mach-O")?;
            check_i32_implicit(Some(reloc.addend), "Mach-O x86-64 PcRel32Off2")?;
        }
        (ObjectFormat::MachO, Arch::X86_64, RelocKind::PcRel32Off4) => {
            check_sub_bias(8, "Mach-O")?;
            check_i32_implicit(Some(reloc.addend), "Mach-O x86-64 PcRel32Off4")?;
        }
        (
            ObjectFormat::MachO,
            Arch::X86_64,
            RelocKind::CallRel32
            | RelocKind::GotPcRel32
            | RelocKind::GotLoadPcRel32
            | RelocKind::TlsTlvX86,
        ) => {
            check_sub_bias(4, "Mach-O")?;
            check_i32_implicit(Some(reloc.addend), "Mach-O x86-64 PC-relative")?;
        }

        // PE/COFF addend bounds.
        (ObjectFormat::Coff, Arch::AArch64, kind)
            if kind.requires_arm64_align4() =>
        {
            crate::coff_arm64_unwind::validate_coff_arm64_reloc_addend(owner, kind, reloc.addend)?;
        }
        (ObjectFormat::Coff, _, RelocKind::CoffSection) if reloc.addend != 0 => {
            return Err(ObjectError::InvalidRelocationAddend {
                symbol: owner,
                kind: reloc.kind,
                addend: reloc.addend,
                reason: "COFF section-index relocation requires zero addend".into(),
            });
        }
        (
            ObjectFormat::Coff,
            _,
            RelocKind::Abs32 | RelocKind::CoffAddr32Nb | RelocKind::CoffSecRel,
        ) => {
            check_i32_implicit(Some(reloc.addend), "COFF 32-bit")?;
        }
        (ObjectFormat::Coff, _, RelocKind::PcRel32) => {
            check_i32_implicit(reloc.addend.checked_add(4), "COFF PcRel32")?;
        }
        (ObjectFormat::Coff, _, RelocKind::CallRel32 | RelocKind::CoffRel32) => {
            check_sub_bias(4, "COFF")?;
            check_i32_implicit(Some(reloc.addend), "COFF REL32")?;
        }
        (ObjectFormat::Coff, Arch::X86_64, RelocKind::PcRel32Off1 | RelocKind::CoffRel32Off1) => {
            check_sub_bias(5, "COFF")?;
            check_i32_implicit(Some(reloc.addend), "COFF REL32_1")?;
        }
        (ObjectFormat::Coff, Arch::X86_64, RelocKind::PcRel32Off2 | RelocKind::CoffRel32Off2) => {
            check_sub_bias(6, "COFF")?;
            check_i32_implicit(Some(reloc.addend), "COFF REL32_2")?;
        }
        (ObjectFormat::Coff, Arch::X86_64, RelocKind::PcRel32Off3 | RelocKind::CoffRel32Off3) => {
            check_sub_bias(7, "COFF")?;
            check_i32_implicit(Some(reloc.addend), "COFF REL32_3")?;
        }
        (ObjectFormat::Coff, Arch::X86_64, RelocKind::PcRel32Off4 | RelocKind::CoffRel32Off4) => {
            check_sub_bias(8, "COFF")?;
            check_i32_implicit(Some(reloc.addend), "COFF REL32_4")?;
        }
        (ObjectFormat::Coff, Arch::X86_64, RelocKind::PcRel32Off5 | RelocKind::CoffRel32Off5) => {
            check_sub_bias(9, "COFF")?;
            check_i32_implicit(Some(reloc.addend), "COFF REL32_5")?;
        }
        _ => {}
    }
    Ok(())
}

/// Validates every symbol reference across relocations (called separately so symbol resolution
/// errors are also checked for every function and data relocation).
pub(crate) fn validate_symbol_references(module: &ObjectModule) -> Result<(), ObjectError> {
    let mut declared_ids: FxHashSet<ObjSymbolId> = FxHashSet::default();
    for f in &module.functions {
        declared_ids.insert(f.symbol.id);
    }
    for a in &module.function_aliases {
        declared_ids.insert(a.symbol.id);
    }
    for d in &module.data {
        declared_ids.insert(d.symbol.id);
    }
    for a in &module.data_aliases {
        declared_ids.insert(a.symbol.id);
    }
    for e in &module.extern_symbols {
        declared_ids.insert(e.id);
    }

    for func in &module.functions {
        for reloc in &func.relocs {
            if !declared_ids.contains(&reloc.symbol) {
                return Err(ObjectError::UnresolvedSymbol {
                    symbol: reloc.symbol,
                    context: format!("relocation in function {:?}", func.symbol.name),
                });
            }
        }
    }
    for data in &module.data {
        for reloc in &data.relocs {
            if !declared_ids.contains(&reloc.symbol) {
                return Err(ObjectError::UnresolvedSymbol {
                    symbol: reloc.symbol,
                    context: format!("relocation in data {:?}", data.symbol.name),
                });
            }
        }
    }
    Ok(())
}

fn validate_unwind(
    func: &DefinedFunction,
    unwind: &UnwindRecord,
    format: ObjectFormat,
    arch: Arch,
    module_personality: Option<ObjSymbolId>,
    declared_ids: &FxHashSet<ObjSymbolId>,
    defined_funcs: &FxHashMap<ObjSymbolId, &DefinedFunction>,
) -> Result<(), ObjectError> {
    let owner = func.symbol.id;
    let code_len = func.bytes.len() as u64;

    match (format, arch, unwind) {
        (
            ObjectFormat::Elf,
            _,
            UnwindRecord::DwarfCfi {
                cfi_ops,
                lsda,
                personality,
            },
        ) => {
            validate_cfi_ops(owner, cfi_ops)?;
            if let Some(p) = personality
                && !declared_ids.contains(p)
            {
                return Err(ObjectError::UnresolvedSymbol {
                    symbol: *p,
                    context: format!("DWARF CFI personality in {:?}", func.symbol.name),
                });
            }
            if let Some(lsda) = lsda {
                if (*personality).or(module_personality).is_none() {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: "Itanium LSDA requires an effective personality routine (per-function or module.personality)".into(),
                    });
                }
                validate_itanium_lsda(owner, code_len, lsda, declared_ids)?;
            }
        }
        (
            ObjectFormat::MachO,
            _,
            UnwindRecord::DwarfCfi {
                cfi_ops,
                lsda,
                personality,
            },
        ) => {
            validate_cfi_ops(owner, cfi_ops)?;
            if let Some(p) = personality
                && !declared_ids.contains(p)
            {
                return Err(ObjectError::UnresolvedSymbol {
                    symbol: *p,
                    context: format!("Mach-O unwind personality in {:?}", func.symbol.name),
                });
            }
            if let Some(lsda) = lsda {
                if (*personality).or(module_personality).is_none() {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: "Itanium LSDA requires an effective personality routine (per-function or module.personality)".into(),
                    });
                }
                validate_itanium_lsda(owner, code_len, lsda, declared_ids)?;
            }
        }
        (
            ObjectFormat::MachO,
            _,
            UnwindRecord::MachoCompact {
                fallback_cfi,
                lsda,
                personality,
                ..
            },
        ) => {
            if let Some(ops) = fallback_cfi {
                validate_cfi_ops(owner, ops)?;
            }
            if let Some(p) = personality
                && !declared_ids.contains(p)
            {
                return Err(ObjectError::UnresolvedSymbol {
                    symbol: *p,
                    context: format!("Mach-O unwind personality in {:?}", func.symbol.name),
                });
            }
            if let Some(lsda) = lsda {
                if (*personality).or(module_personality).is_none() {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: "Itanium LSDA requires an effective personality routine (per-function or module.personality)".into(),
                    });
                }
                validate_itanium_lsda(owner, code_len, lsda, declared_ids)?;
            }
        }
        (
            ObjectFormat::Coff,
            Arch::X86_64,
            UnwindRecord::Win64Unwind {
                begin_offset,
                frame_reg,
                frame_offset,
                codes,
                handler,
                eh_handler,
                unwind_handler,
                seh_func_info,
                chained_parent,
                ..
            },
        ) => {
            if *begin_offset > 0
                && (*begin_offset as usize >= func.bytes.len() || chained_parent.is_some() || seh_func_info.is_some())
            {
                return Err(ObjectError::InvalidUnwindRecord { symbol: owner, reason: format!("Win64 begin_offset {begin_offset} invalid for len {} or incompatible with SEH/chained unwind", func.bytes.len()) });
            }
            if *frame_reg > 15 {
                return Err(ObjectError::InvalidUnwindRecord { symbol: owner, reason: format!("Win64 frame_reg {frame_reg} exceeds 4-bit range 0..=15") });
            }
            if *frame_offset > 15 {
                return Err(ObjectError::InvalidUnwindRecord { symbol: owner, reason: format!("Win64 frame_offset {frame_offset} exceeds 4-bit scaled range 0..=15") });
            }
            if chained_parent.is_some()
                && (handler.is_some() || seh_func_info.is_some() || *eh_handler || *unwind_handler)
            {
                return Err(ObjectError::InvalidUnwindRecord {
                    symbol: owner,
                    reason: "Win64 UNW_FLAG_CHAININFO cannot be combined with an exception handler"
                        .into(),
                });
            }
            let effective_handler = if seh_func_info.is_some() {
                (*handler).or(module_personality)
            } else {
                *handler
            };
            if (*eh_handler || *unwind_handler) && effective_handler.is_none() {
                return Err(ObjectError::InvalidUnwindRecord {
                    symbol: owner,
                    reason: "Win64 UNW_FLAG_EHANDLER/UNW_FLAG_UHANDLER requires a handler symbol"
                        .into(),
                });
            }
            if handler.is_some() && seh_func_info.is_none() && !*eh_handler && !*unwind_handler {
                return Err(ObjectError::InvalidUnwindRecord {
                    symbol: owner,
                    reason: "Win64 handler requires eh_handler and/or unwind_handler flag".into(),
                });
            }
            if seh_func_info.is_some() && effective_handler.is_none() {
                return Err(ObjectError::InvalidUnwindRecord {
                    symbol: owner,
                    reason: "Win64 MSVC SEH FuncInfo requires a handler or module.personality"
                        .into(),
                });
            }
            if let Some(parent_id) = chained_parent {
                if *parent_id == owner {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: "Win64 chained_parent cannot reference itself".into(),
                    });
                }
                let Some(parent_fn) = defined_funcs.get(parent_id) else {
                    return Err(ObjectError::UnresolvedSymbol {
                        symbol: *parent_id,
                        context: format!("Win64 chained_parent in {:?}", func.symbol.name),
                    });
                };
                match parent_fn.unwind.as_ref() {
                    Some(UnwindRecord::Win64Unwind {
                        chained_parent: None,
                        ..
                    }) => {}
                    Some(UnwindRecord::Win64Unwind {
                        chained_parent: Some(_),
                        ..
                    }) => {
                        return Err(ObjectError::InvalidUnwindRecord {
                            symbol: owner,
                            reason: format!(
                                "Win64 chained_parent {:?} cannot target another chained unwind record (chains-to-chains and cycles are forbidden)",
                                parent_id
                            ),
                        });
                    }
                    _ => {
                        return Err(ObjectError::InvalidUnwindRecord {
                            symbol: owner,
                            reason: format!(
                                "Win64 chained_parent {:?} must target a defined function with Win64Unwind",
                                parent_id
                            ),
                        });
                    }
                }
            }
            if let Some(h) = handler
                && !declared_ids.contains(h)
            {
                return Err(ObjectError::UnresolvedSymbol {
                    symbol: *h,
                    context: format!("Win64 exception handler in {:?}", func.symbol.name),
                });
            }
            if let Some(seh) = seh_func_info {
                validate_msvc_seh(owner, code_len, seh, declared_ids)?;
            }
            validate_win64_codes(owner, codes)?;
        }
        (
            ObjectFormat::Coff,
            Arch::AArch64,
            UnwindRecord::WinArm64Unwind {
                packed_or_xdata,
                handler,
                seh_func_info,
            },
        ) => {
            crate::coff_arm64_unwind::validate_win_arm64_unwind_data(
                owner,
                code_len,
                packed_or_xdata,
            )?;
            if let Some(h) = handler
                && !declared_ids.contains(h)
            {
                return Err(ObjectError::UnresolvedSymbol {
                    symbol: *h,
                    context: format!("WinArm64 exception handler in {:?}", func.symbol.name),
                });
            }
            if let Some(seh) = seh_func_info {
                if (*handler).or(module_personality).is_none() {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: "WinArm64 MSVC SEH FuncInfo requires a handler or module.personality"
                            .into(),
                    });
                }
                validate_msvc_seh(owner, code_len, seh, declared_ids)?;
            }
        }
        (
            ObjectFormat::Coff,
            arch @ (Arch::X86_64 | Arch::AArch64),
            UnwindRecord::CoffGccSeh { base, handler, lsda },
        ) => {
            match (arch, base) {
                (
                    Arch::X86_64,
                    CoffGccUnwindBase::Win64 {
                        frame_reg,
                        frame_offset,
                        codes,
                        ..
                    },
                ) => {
                    if *frame_reg > 15 {
                        return Err(ObjectError::InvalidUnwindRecord {
                            symbol: owner,
                            reason: format!("Win64 frame_reg {frame_reg} exceeds 4-bit range 0..=15"),
                        });
                    }
                    if *frame_offset > 15 {
                        return Err(ObjectError::InvalidUnwindRecord {
                            symbol: owner,
                            reason: format!("Win64 frame_offset {frame_offset} exceeds 4-bit scaled range 0..=15"),
                        });
                    }
                    validate_win64_codes(owner, codes)?;
                }
                (Arch::AArch64, CoffGccUnwindBase::WinArm64(packed_or_xdata)) => {
                    crate::coff_arm64_unwind::validate_win_arm64_unwind_data(
                        owner,
                        code_len,
                        packed_or_xdata,
                    )?;
                }
                _ => {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: format!("CoffGccSeh base variant is incompatible with {format}/{arch}"),
                    });
                }
            }
            if let Some(h) = handler
                && !declared_ids.contains(h)
            {
                return Err(ObjectError::UnresolvedSymbol {
                    symbol: *h,
                    context: format!("COFF GCC SEH handler in {:?}", func.symbol.name),
                });
            }
            if let Some(lsda) = lsda {
                if (*handler).or(module_personality).is_none() {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: "CoffGccSeh Itanium LSDA requires a handler or module.personality"
                            .into(),
                    });
                }
                validate_itanium_lsda(owner, code_len, lsda, declared_ids)?;
            }
        }
        _ => {
            return Err(ObjectError::InvalidUnwindRecord {
                symbol: owner,
                reason: format!("unwind record variant is incompatible with {format}/{arch}"),
            });
        }
    }

    Ok(())
}

fn validate_cfi_ops(owner: ObjSymbolId, cfi_ops: &[CfiOp]) -> Result<(), ObjectError> {
    for op in cfi_ops {
        if let CfiOp::Offset { reg, offset } = *op
            && (offset > 0 || offset % 8 != 0)
        {
            return Err(ObjectError::InvalidUnwindRecord {
                symbol: owner,
                reason: format!(
                    "CfiOp::Offset for reg {reg} has offset {offset}; must be <= 0 and a multiple of 8 (data alignment factor -8)"
                ),
            });
        }
    }
    Ok(())
}

fn validate_win64_codes(owner: ObjSymbolId, codes: &[Win64UnwindCode]) -> Result<(), ObjectError> {
    let mut total_slots: usize = 0;
    for code in codes {
        let slots = match *code {
            Win64UnwindCode::PushNonVol { reg, .. } => {
                if reg > 15 {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: format!("Win64 PushNonVol register {reg} out of range 0..=15"),
                    });
                }
                1
            }
            Win64UnwindCode::AllocSmall { size, .. } => {
                if !(8..=128).contains(&size) || !size.is_multiple_of(8) {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: format!(
                            "Win64 AllocSmall size {size} must be a multiple of 8 in 8..=128"
                        ),
                    });
                }
                1
            }
            Win64UnwindCode::AllocLarge { size, .. } => {
                if size < 8 || !size.is_multiple_of(8) {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: format!("Win64 AllocLarge size {size} must be a multiple of 8 >= 8"),
                    });
                }
                if size <= 512 * 1024 - 8 { 2 } else { 3 }
            }
            Win64UnwindCode::SetFpReg { .. } | Win64UnwindCode::PushMachFrame { .. } => 1,
            Win64UnwindCode::SaveNonVol {
                reg, stack_offset, ..
            } => {
                if reg > 15 || !stack_offset.is_multiple_of(8) || stack_offset / 8 > u32::from(u16::MAX)
                {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: format!(
                            "Win64 SaveNonVol invalid reg {reg} or stack_offset {stack_offset}"
                        ),
                    });
                }
                2
            }
            Win64UnwindCode::SaveNonVolFar {
                reg, stack_offset, ..
            } => {
                if reg > 15 || !stack_offset.is_multiple_of(8) {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: format!(
                            "Win64 SaveNonVolFar invalid reg {reg} or stack_offset {stack_offset}"
                        ),
                    });
                }
                3
            }
            Win64UnwindCode::SaveXmm128 {
                reg, stack_offset, ..
            } => {
                if reg > 15
                    || !stack_offset.is_multiple_of(16)
                    || stack_offset / 16 > u32::from(u16::MAX)
                {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: format!(
                            "Win64 SaveXmm128 invalid reg {reg} or stack_offset {stack_offset}"
                        ),
                    });
                }
                2
            }
            Win64UnwindCode::SaveXmm128Far {
                reg, stack_offset, ..
            } => {
                if reg > 15 || !stack_offset.is_multiple_of(16) {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: format!(
                            "Win64 SaveXmm128Far invalid reg {reg} or stack_offset {stack_offset}"
                        ),
                    });
                }
                3
            }
        };
        total_slots = total_slots.saturating_add(slots);
    }
    if total_slots > usize::from(u8::MAX) {
        return Err(ObjectError::InvalidUnwindRecord {
            symbol: owner,
            reason: format!("Win64 unwind code slot count {total_slots} exceeds 255"),
        });
    }
    Ok(())
}

fn validate_itanium_lsda(
    owner: ObjSymbolId,
    code_len: u64,
    lsda: &ItaniumLsda,
    declared_ids: &FxHashSet<ObjSymbolId>,
) -> Result<(), ObjectError> {
    for cs in &lsda.call_sites {
        let end = u64::from(cs.start).checked_add(u64::from(cs.length));
        if end.is_none_or(|e| e > code_len) || u64::from(cs.landing_pad) > code_len {
            return Err(ObjectError::InvalidUnwindRecord {
                symbol: owner,
                reason: format!(
                    "Itanium LSDA call site ({}..+{}) or landing pad {} exceeds function length {code_len}",
                    cs.start, cs.length, cs.landing_pad
                ),
            });
        }
    }
    for entry in &lsda.type_table {
        if let Some(sym) = entry
            && !declared_ids.contains(sym)
        {
            return Err(ObjectError::UnresolvedSymbol {
                symbol: *sym,
                context: format!("Itanium LSDA type_table in {:?}", owner),
            });
        }
    }
    for action in &lsda.actions {
        if action.type_filter < 0 {
            let mut cursor = (-(i64::from(action.type_filter)) - 1) as usize;
            if cursor >= lsda.filter_table.len() {
                return Err(ObjectError::InvalidUnwindRecord {
                    symbol: owner,
                    reason: format!(
                        "Itanium LSDA filter offset {} out of bounds for filter_table length {}",
                        cursor,
                        lsda.filter_table.len()
                    ),
                });
            }
            loop {
                let mut val: u64 = 0;
                let mut shift = 0u32;
                let mut done = false;
                while cursor < lsda.filter_table.len() {
                    let b = lsda.filter_table[cursor];
                    cursor += 1;
                    if shift >= 64 {
                        return Err(ObjectError::InvalidUnwindRecord {
                            symbol: owner,
                            reason: "Itanium LSDA filter_table ULEB128 overflow".into(),
                        });
                    }
                    val |= u64::from(b & 0x7f) << shift;
                    if (b & 0x80) == 0 {
                        done = true;
                        break;
                    }
                    shift += 7;
                }
                if !done {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: "Itanium LSDA filter_table truncated ULEB128 entry".into(),
                    });
                }
                if val == 0 {
                    break;
                }
                if val > lsda.type_table.len() as u64 {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: format!(
                            "Itanium LSDA filter_table type index {} exceeds type_table length {}",
                            val,
                            lsda.type_table.len()
                        ),
                    });
                }
                if cursor >= lsda.filter_table.len() {
                    return Err(ObjectError::InvalidUnwindRecord {
                        symbol: owner,
                        reason: "Itanium LSDA filter_table missing 0 terminator".into(),
                    });
                }
            }
        }
    }
    Ok(())
}

fn validate_msvc_seh(
    owner: ObjSymbolId,
    code_len: u64,
    seh: &MsvcSehFuncInfo,
    declared_ids: &FxHashSet<ObjSymbolId>,
) -> Result<(), ObjectError> {
    for entry in &seh.unwind_map {
        if let Some(action) = entry.action
            && !declared_ids.contains(&action)
        {
            return Err(ObjectError::UnresolvedSymbol {
                symbol: action,
                context: format!("MSVC SEH UnwindMapEntry in {:?}", owner),
            });
        }
    }
    for tb in &seh.try_blocks {
        for h in &tb.handlers {
            if let Some(td) = h.type_desc
                && !declared_ids.contains(&td)
            {
                return Err(ObjectError::UnresolvedSymbol {
                    symbol: td,
                    context: format!("MSVC SEH HandlerType type_desc in {:?}", owner),
                });
            }
            if !declared_ids.contains(&h.catch_handler) {
                return Err(ObjectError::UnresolvedSymbol {
                    symbol: h.catch_handler,
                    context: format!("MSVC SEH HandlerType catch_handler in {:?}", owner),
                });
            }
        }
    }
    for ip in &seh.ip_to_state {
        if u64::from(ip.ip_offset) > code_len {
            return Err(ObjectError::InvalidUnwindRecord {
                symbol: owner,
                reason: format!(
                    "MSVC SEH ip_offset {} exceeds function length {code_len}",
                    ip.ip_offset
                ),
            });
        }
    }
    Ok(())
}

fn check_no_nul(s: &str, context: &str) -> Result<(), ObjectError> {
    if s.contains('\0') {
        return Err(ObjectError::InvalidDebugInfo {
            reason: format!("{context} must not contain interior NUL bytes"),
        });
    }
    Ok(())
}

fn validate_debug_info(
    debug_info: &DebugInfo,
    functions: &[DefinedFunction],
) -> Result<(), ObjectError> {
    check_no_nul(&debug_info.producer, "DebugInfo.producer")?;
    check_no_nul(&debug_info.comp_dir, "DebugInfo.comp_dir")?;
    check_no_nul(&debug_info.main_file, "DebugInfo.main_file")?;
    for f in &debug_info.files {
        check_no_nul(&f.path, "DebugFile.path")?;
        if let Some(ref dir) = f.directory {
            check_no_nul(dir, "DebugFile.directory")?;
        }
    }

    let mut type_ids: FxHashSet<DebugTypeId> = FxHashSet::default();
    for ty in &debug_info.types {
        if !type_ids.insert(ty.id()) {
            return Err(ObjectError::InvalidDebugInfo {
                reason: format!("duplicate DebugTypeId {:?}", ty.id()),
            });
        }
    }

    let check_type = |tid: DebugTypeId, ctx: &str| -> Result<(), ObjectError> {
        if !type_ids.contains(&tid) {
            return Err(ObjectError::InvalidDebugInfo {
                reason: format!("unresolved DebugTypeId {:?} referenced by {ctx}", tid),
            });
        }
        Ok(())
    };

    for ty in &debug_info.types {
        match ty {
            DebugType::Primitive { name, .. } => {
                check_no_nul(name, "DebugType::Primitive name")?;
            }
            DebugType::Pointer { pointee, name, .. } => {
                if let Some(n) = name {
                    check_no_nul(n, "DebugType::Pointer name")?;
                }
                if let Some(p) = pointee {
                    check_type(*p, "Pointer")?;
                }
            }
            DebugType::Reference { referent, .. } => check_type(*referent, "Reference")?,
            DebugType::Slice { name, elem, .. } => {
                check_no_nul(name, "DebugType::Slice name")?;
                check_type(*elem, "Slice")?;
            }
            DebugType::Array { elem, .. } => check_type(*elem, "Array")?,
            DebugType::Struct { name, members, .. } => {
                check_no_nul(name, "DebugType::Struct name")?;
                for m in members {
                    check_no_nul(&m.name, "DebugMember.name")?;
                    check_type(m.type_id, "Struct member")?;
                }
            }
            DebugType::Enum { name, variants, .. } => {
                check_no_nul(name, "DebugType::Enum name")?;
                for v in variants {
                    check_no_nul(&v.name, "DebugEnumVariant.name")?;
                }
            }
            DebugType::Function {
                return_type,
                params,
                ..
            } => {
                if let Some(rt) = return_type {
                    check_type(*rt, "Function return_type")?;
                }
                for p in params {
                    check_type(*p, "Function param")?;
                }
            }
        }
    }

    let num_files = debug_info.files.len().max(1) as u64;
    for func in functions {
        let code_len = func.bytes.len() as u32;
        for entry in &func.line_entries {
            if entry.code_offset > code_len {
                return Err(ObjectError::InvalidDebugInfo {
                    reason: format!(
                        "line entry offset {} exceeds function {:?} length {code_len}",
                        entry.code_offset, func.symbol.name
                    ),
                });
            }
            if u64::from(entry.file_id) >= num_files {
                return Err(ObjectError::InvalidDebugInfo {
                    reason: format!(
                        "line entry file_id {} out of range (have {num_files} files)",
                        entry.file_id
                    ),
                });
            }
        }
        for var in &func.local_vars {
            check_no_nul(&var.name, "DebugVariable.name")?;
            check_type(var.type_id, &format!("local var {:?}", var.name))?;
            if var.scope_start > var.scope_end || var.scope_end > code_len {
                return Err(ObjectError::InvalidDebugInfo {
                    reason: format!(
                        "local var {:?} scope {}..{} invalid for function length {code_len}",
                        var.name, var.scope_start, var.scope_end
                    ),
                });
            }
        }
    }

    Ok(())
}

#[cfg(test)]
#[path = "validate_tests.rs"]
mod tests;

#[cfg(test)]
mod section_type_tests {
    use super::parse_macho_section_spec;
    use object::macho::{S_MOD_INIT_FUNC_POINTERS, S_REGULAR};

    #[test]
    fn startup_pointers_get_their_section_type_without_naming_it() {
        let flags = |spec| parse_macho_section_spec(spec, "__DATA").unwrap().2;

        assert_eq!(flags("__DATA,__mod_init_func"), Some(S_MOD_INIT_FUNC_POINTERS));
        assert_eq!(flags("__DATA,__mod_init_func,regular"), Some(S_REGULAR));
        assert_eq!(flags("__DATA,__custom"), None);
    }
}
