//! Deterministic canonical ordering, read-only data deduplication (`fold_rodata`),
//! and safe identical code folding (`fold_identical`).

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::BTreeMap;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_target::{ObjectFormat, TargetSpec};

use crate::model::{
    CfiOp, DataObject, DebugInfo, DefinedFunction, ItaniumLsda, Linkage, MsvcSehFuncInfo,
    ObjSymbolId, ObjectModule, ObjectOptions, SectionKind, SymbolAlias, SymbolDecl, UnwindRecord,
    Win64UnwindCode, WinArm64UnwindData,
};

/// Canonically ordered, post-folding module ready for format-specific emission.
#[derive(Clone, Debug)]
pub(crate) struct PreparedModule<'a> {
    pub functions: Cow<'a, [DefinedFunction]>,
    pub function_aliases: Cow<'a, [SymbolAlias]>,
    pub data: Cow<'a, [DataObject]>,
    pub data_aliases: Cow<'a, [SymbolAlias]>,
    pub extern_symbols: Cow<'a, [SymbolDecl]>,
    pub debug_info: Option<&'a DebugInfo>,
    pub personality: Option<ObjSymbolId>,
    pub retained_symbols: &'a [ObjSymbolId],
    pub embedded_wzir: Option<&'a [u8]>,
}

/// Canonicalizes symbol/section/relocation order and applies `fold_rodata` and
/// `fold_identical` according to `options`.
pub(crate) fn prepare_module<'a>(
    target: &TargetSpec,
    module: &'a ObjectModule,
    options: &ObjectOptions,
) -> PreparedModule<'a> {
    let format = target.object_format();

    if !options.fold_rodata && !options.fold_identical {
        let functions = if is_functions_canonically_sorted(&module.functions, options, format) {
            Cow::Borrowed(module.functions.as_slice())
        } else {
            let mut fns = module.functions.clone();
            canonicalize_functions(&mut fns, options, format);
            Cow::Owned(fns)
        };
        let data = if is_data_canonically_sorted(&module.data, format) {
            Cow::Borrowed(module.data.as_slice())
        } else {
            let mut objs = module.data.clone();
            canonicalize_data(&mut objs, format);
            Cow::Owned(objs)
        };
        let extern_symbols = if is_externs_canonically_sorted(&module.extern_symbols, format) {
            Cow::Borrowed(module.extern_symbols.as_slice())
        } else {
            let mut exts = module.extern_symbols.clone();
            exts.sort_by(|a, b| cmp_linker_name(a, b, format).then_with(|| a.id.cmp(&b.id)));
            Cow::Owned(exts)
        };
        let data_aliases = if is_aliases_canonically_sorted(&module.data_aliases, format) {
            Cow::Borrowed(module.data_aliases.as_slice())
        } else {
            let mut aliases = module.data_aliases.clone();
            aliases.sort_by(|a, b| {
                cmp_linker_name(&a.symbol, &b.symbol, format)
                    .then_with(|| a.symbol.id.cmp(&b.symbol.id))
            });
            Cow::Owned(aliases)
        };
        let function_aliases = if is_aliases_canonically_sorted(&module.function_aliases, format) {
            Cow::Borrowed(module.function_aliases.as_slice())
        } else {
            let mut aliases = module.function_aliases.clone();
            aliases.sort_by(|a, b| {
                cmp_linker_name(&a.symbol, &b.symbol, format)
                    .then_with(|| a.symbol.id.cmp(&b.symbol.id))
            });
            Cow::Owned(aliases)
        };

        return PreparedModule {
            functions,
            function_aliases,
            data,
            data_aliases,
            extern_symbols,
            debug_info: module.debug_info.as_ref(),
            personality: module.personality,
            retained_symbols: &module.retained_symbols,
            embedded_wzir: module.embedded_wzir.as_deref(),
        };
    }

    let mut functions = module.functions.clone();
    let mut data = module.data.clone();
    let mut extern_symbols = module.extern_symbols.clone();
    let mut personality = module.personality;

    // 1 & 2. Canonicalize internal vectors and top-level deterministic ordering.
    canonicalize_functions(&mut functions, options, format);
    canonicalize_data(&mut data, format);
    extern_symbols.sort_by(|a, b| {
        cmp_linker_name(a, b, format).then_with(|| a.id.cmp(&b.id))
    });

    let mut data_aliases = module.data_aliases.clone();
    let mut function_aliases = module.function_aliases.clone();

    // 3. Optional read-only data / literal pool folding (runs BEFORE ICF so functions
    //    referencing deduplicated constants become identical and eligible for ICF!).
    if options.fold_rodata {
        let mut remap: FxHashMap<ObjSymbolId, ObjSymbolId> = FxHashMap::default();
        let mut groups: BTreeMap<[u8; 32], Vec<usize>> = BTreeMap::new();

        for (idx, obj) in data.iter().enumerate() {
            if obj.section.is_foldable_rodata()
                && obj.section_override.is_none()
                && obj.comdat.is_none()
                && obj.zero_fill_len == 0
                && obj.symbol.linkage != Linkage::Common
                && obj.symbol.linkage != Linkage::Weak
            {
                let fp = fingerprint_data(obj);
                groups.entry(fp).or_default().push(idx);
            }
        }

        let mut removed = vec![false; data.len()];
        let mut data_alias_target_remap: FxHashMap<ObjSymbolId, ObjSymbolId> = FxHashMap::default();
        for indices in groups.values() {
            if indices.len() <= 1 {
                continue;
            }
            let canonical_idx = indices
                .iter()
                .copied()
                .find(|&i| data[i].address_significant)
                .or_else(|| {
                    indices
                        .iter()
                        .copied()
                        .find(|&i| data[i].symbol.linkage == Linkage::Global)
                })
                .unwrap_or(indices[0]);
            let canonical_id = data[canonical_idx].symbol.id;

            for &idx in indices {
                if idx == canonical_idx || data[idx].address_significant {
                    continue;
                }
                // On Mach-O, ld64 forbids multiple non-local symbols at the same offset
                // in fixed-width literal sections (__literal4/__literal8/__literal16).
                if format == ObjectFormat::MachO
                    && data[idx].section.literal_width().is_some()
                    && data[idx].symbol.linkage != Linkage::Local
                {
                    continue;
                }

                removed[idx] = true;
                data_alias_target_remap.insert(data[idx].symbol.id, canonical_id);
                if data[idx].symbol.linkage == Linkage::Local {
                    remap.insert(data[idx].symbol.id, canonical_id);
                } else {
                    data_aliases.push(SymbolAlias {
                        symbol: data[idx].symbol.clone(),
                        target: canonical_id,
                    });
                }
            }
        }

        if removed.iter().any(|&r| r) {
            let mut keep_iter = removed.into_iter();
            data.retain(|_| !keep_iter.next().unwrap_or(false));
            if !data_alias_target_remap.is_empty() {
                for alias in &mut data_aliases {
                    alias.target = resolve_remap(&data_alias_target_remap, alias.target);
                }
            }
            if !remap.is_empty() {
                apply_symbol_remap(&remap, &mut functions, &mut data, &mut personality);
            }
        }
    }

    // 4. Optional Safe Identical Code Folding (ICF).
    if options.fold_identical {
        // Functions referenced as a Win64 `UNW_FLAG_CHAININFO` parent must never be
        // removed or folded into a `SymbolAlias`, so `.xdata` emission always has
        // their exact parent length and parent `.xdata` offset.
        let mut chained_parents: FxHashSet<ObjSymbolId> = FxHashSet::default();
        for func in &functions {
            if let Some(UnwindRecord::Win64Unwind {
                chained_parent: Some(parent_id),
                ..
            }) = func.unwind
            {
                chained_parents.insert(parent_id);
            }
        }

        let mut remap: FxHashMap<ObjSymbolId, ObjSymbolId> = FxHashMap::default();
        let mut groups: BTreeMap<[u8; 32], Vec<usize>> = BTreeMap::new();

        for (idx, func) in functions.iter().enumerate() {
            if func.section_override.is_none()
                && func.comdat.is_none()
                && !func.bytes.is_empty()
                && func.symbol.linkage != Linkage::Weak
            {
                let fp = fingerprint_function(func, options);
                groups.entry(fp).or_default().push(idx);
            }
        }

        let mut removed = vec![false; functions.len()];
        let mut alias_target_remap: FxHashMap<ObjSymbolId, ObjSymbolId> = FxHashMap::default();
        for indices in groups.values() {
            if indices.len() <= 1 {
                continue;
            }
            let canonical_idx = indices
                .iter()
                .copied()
                .find(|&i| functions[i].address_significant)
                .or_else(|| {
                    indices
                        .iter()
                        .copied()
                        .find(|&i| chained_parents.contains(&functions[i].symbol.id))
                })
                .or_else(|| {
                    indices
                        .iter()
                        .copied()
                        .find(|&i| functions[i].symbol.linkage == Linkage::Global)
                })
                .unwrap_or(indices[0]);
            let canonical_id = functions[canonical_idx].symbol.id;

            for &idx in indices {
                if idx == canonical_idx
                    || functions[idx].address_significant
                    || chained_parents.contains(&functions[idx].symbol.id)
                {
                    continue;
                }
                removed[idx] = true;
                alias_target_remap.insert(functions[idx].symbol.id, canonical_id);
                if functions[idx].symbol.linkage == Linkage::Local {
                    remap.insert(functions[idx].symbol.id, canonical_id);
                } else {
                    function_aliases.push(SymbolAlias {
                        symbol: functions[idx].symbol.clone(),
                        target: canonical_id,
                    });
                }
            }
        }

        if removed.iter().any(|&r| r) {
            let mut keep_iter = removed.into_iter();
            functions.retain(|_| !keep_iter.next().unwrap_or(false));
            if !alias_target_remap.is_empty() {
                for alias in &mut function_aliases {
                    alias.target = resolve_remap(&alias_target_remap, alias.target);
                }
            }
            if !remap.is_empty() {
                apply_symbol_remap(&remap, &mut functions, &mut data, &mut personality);
            }
        }
    }

    data_aliases.sort_by(|a, b| {
        cmp_linker_name(&a.symbol, &b.symbol, format).then_with(|| a.symbol.id.cmp(&b.symbol.id))
    });
    function_aliases.sort_by(|a, b| {
        cmp_linker_name(&a.symbol, &b.symbol, format).then_with(|| a.symbol.id.cmp(&b.symbol.id))
    });

    PreparedModule {
        functions: Cow::Owned(functions),
        function_aliases: Cow::Owned(function_aliases),
        data: Cow::Owned(data),
        data_aliases: Cow::Owned(data_aliases),
        extern_symbols: Cow::Owned(extern_symbols),
        debug_info: module.debug_info.as_ref(),
        personality,
        retained_symbols: &module.retained_symbols,
        embedded_wzir: module.embedded_wzir.as_deref(),
    }
}

/// Zero-allocation lexicographical comparison of `a.linker_name(format)` vs `b.linker_name(format)`.
#[inline]
fn cmp_linker_name(a: &SymbolDecl, b: &SymbolDecl, format: ObjectFormat) -> Ordering {
    let (raw_a, verb_a) = a.raw_name_and_verbatim();
    let (raw_b, verb_b) = b.raw_name_and_verbatim();
    let pref_a = format == ObjectFormat::MachO && !verb_a;
    let pref_b = format == ObjectFormat::MachO && !verb_b;
    match (pref_a, pref_b) {
        (true, true) | (false, false) => raw_a.cmp(raw_b),
        (true, false) => std::iter::once(b'_').chain(raw_a.bytes()).cmp(raw_b.bytes()),
        (false, true) => raw_a.bytes().cmp(std::iter::once(b'_').chain(raw_b.bytes())),
    }
}

#[inline]
fn cmp_function(
    a: &DefinedFunction,
    b: &DefinedFunction,
    options: &ObjectOptions,
    format: ObjectFormat,
) -> Ordering {
    let rank_a = if options.cold_section_split && a.cold {
        SectionKind::TextCold.canonical_rank()
    } else {
        SectionKind::Text.canonical_rank()
    };
    let rank_b = if options.cold_section_split && b.cold {
        SectionKind::TextCold.canonical_rank()
    } else {
        SectionKind::Text.canonical_rank()
    };
    rank_a
        .cmp(&rank_b)
        .then_with(|| {
            a.section_override
                .as_deref()
                .unwrap_or("")
                .cmp(b.section_override.as_deref().unwrap_or(""))
        })
        .then_with(|| cmp_linker_name(&a.symbol, &b.symbol, format))
        .then_with(|| a.symbol.id.cmp(&b.symbol.id))
}

#[inline]
fn cmp_data(a: &DataObject, b: &DataObject, format: ObjectFormat) -> Ordering {
    a.section
        .canonical_rank()
        .cmp(&b.section.canonical_rank())
        .then_with(|| custom_section_str(&a.section).cmp(custom_section_str(&b.section)))
        .then_with(|| {
            a.section_override
                .as_deref()
                .unwrap_or("")
                .cmp(b.section_override.as_deref().unwrap_or(""))
        })
        .then_with(|| cmp_linker_name(&a.symbol, &b.symbol, format))
        .then_with(|| a.symbol.id.cmp(&b.symbol.id))
}

#[inline]
fn is_relocs_sorted(relocs: &[crate::model::Relocation]) -> bool {
    relocs.windows(2).all(|w| {
        (w[0].offset, w[0].kind, w[0].symbol, w[0].addend)
            <= (w[1].offset, w[1].kind, w[1].symbol, w[1].addend)
    })
}

fn is_functions_canonically_sorted(
    functions: &[DefinedFunction],
    options: &ObjectOptions,
    format: ObjectFormat,
) -> bool {
    functions.windows(2).all(|w| cmp_function(&w[0], &w[1], options, format) != Ordering::Greater)
        && functions.iter().all(|func| {
            is_relocs_sorted(&func.relocs)
                && func.line_entries.windows(2).all(|w| {
                    (w[0].code_offset, w[0].file_id, w[0].line, w[0].column, w[0].is_stmt)
                        <= (w[1].code_offset, w[1].file_id, w[1].line, w[1].column, w[1].is_stmt)
                })
                && func.local_vars.windows(2).all(|w| {
                    (w[0].scope_start, w[0].scope_end, w[0].is_param, w[0].name.as_str())
                        <= (w[1].scope_start, w[1].scope_end, w[1].is_param, w[1].name.as_str())
                })
        })
}

fn is_data_canonically_sorted(data: &[DataObject], format: ObjectFormat) -> bool {
    data.windows(2).all(|w| cmp_data(&w[0], &w[1], format) != Ordering::Greater)
        && data.iter().all(|obj| is_relocs_sorted(&obj.relocs))
}

fn is_externs_canonically_sorted(externs: &[SymbolDecl], format: ObjectFormat) -> bool {
    externs.windows(2).all(|w| {
        cmp_linker_name(&w[0], &w[1], format).then_with(|| w[0].id.cmp(&w[1].id))
            != Ordering::Greater
    })
}

fn is_aliases_canonically_sorted(aliases: &[SymbolAlias], format: ObjectFormat) -> bool {
    aliases.windows(2).all(|w| {
        cmp_linker_name(&w[0].symbol, &w[1].symbol, format)
            .then_with(|| w[0].symbol.id.cmp(&w[1].symbol.id))
            != Ordering::Greater
    })
}

fn canonicalize_functions(
    functions: &mut [DefinedFunction],
    options: &ObjectOptions,
    format: ObjectFormat,
) {
    for func in functions.iter_mut() {
        sort_relocs(&mut func.relocs);
        func.line_entries
            .sort_by_key(|e| (e.code_offset, e.file_id, e.line, e.column, e.is_stmt));
        func.local_vars.sort_by(|a, b| {
            (a.scope_start, a.scope_end, a.is_param, a.name.as_str()).cmp(&(
                b.scope_start,
                b.scope_end,
                b.is_param,
                b.name.as_str(),
            ))
        });
    }
    functions.sort_by(|a, b| cmp_function(a, b, options, format));
}

fn canonicalize_data(data: &mut [DataObject], format: ObjectFormat) {
    for obj in data.iter_mut() {
        sort_relocs(&mut obj.relocs);
    }
    data.sort_by(|a, b| cmp_data(a, b, format));
}

fn sort_relocs(relocs: &mut [crate::model::Relocation]) {
    relocs.sort_by_key(|r| (r.offset, r.kind, r.symbol, r.addend));
}

fn custom_section_str(section: &SectionKind) -> &str {
    match section {
        SectionKind::Custom(name) => name.as_str(),
        _ => "",
    }
}

fn resolve_remap(remap: &FxHashMap<ObjSymbolId, ObjSymbolId>, mut id: ObjSymbolId) -> ObjSymbolId {
    for _ in 0..8 {
        match remap.get(&id) {
            Some(&next) if next != id => id = next,
            _ => break,
        }
    }
    id
}

fn apply_symbol_remap(
    remap: &FxHashMap<ObjSymbolId, ObjSymbolId>,
    functions: &mut [DefinedFunction],
    data: &mut [DataObject],
    personality: &mut Option<ObjSymbolId>,
) {
    if let Some(p) = personality {
        *p = resolve_remap(remap, *p);
    }

    for func in functions {
        for r in &mut func.relocs {
            r.symbol = resolve_remap(remap, r.symbol);
        }
        sort_relocs(&mut func.relocs);
        if let Some(ref mut unwind) = func.unwind {
            remap_unwind(remap, unwind);
        }
    }

    for obj in data {
        for r in &mut obj.relocs {
            r.symbol = resolve_remap(remap, r.symbol);
        }
        sort_relocs(&mut obj.relocs);
    }
}

fn remap_unwind(remap: &FxHashMap<ObjSymbolId, ObjSymbolId>, unwind: &mut UnwindRecord) {
    match unwind {
        UnwindRecord::DwarfCfi {
            lsda, personality, ..
        }
        | UnwindRecord::MachoCompact {
            lsda, personality, ..
        } => {
            if let Some(p) = personality {
                *p = resolve_remap(remap, *p);
            }
            if let Some(lsda) = lsda {
                for sym in lsda.type_table.iter_mut().flatten() {
                    *sym = resolve_remap(remap, *sym);
                }
            }
        }
        UnwindRecord::Win64Unwind {
            handler,
            seh_func_info,
            chained_parent,
            ..
        } => {
            if let Some(h) = handler {
                *h = resolve_remap(remap, *h);
            }
            if let Some(parent) = chained_parent {
                *parent = resolve_remap(remap, *parent);
            }
            if let Some(seh) = seh_func_info {
                remap_seh(remap, seh);
            }
        }
        UnwindRecord::WinArm64Unwind {
            handler,
            seh_func_info,
            ..
        } => {
            if let Some(h) = handler {
                *h = resolve_remap(remap, *h);
            }
            if let Some(seh) = seh_func_info {
                remap_seh(remap, seh);
            }
        }
    }
}

fn remap_seh(remap: &FxHashMap<ObjSymbolId, ObjSymbolId>, seh: &mut MsvcSehFuncInfo) {
    for entry in &mut seh.unwind_map {
        if let Some(action) = &mut entry.action {
            *action = resolve_remap(remap, *action);
        }
    }
    for tb in &mut seh.try_blocks {
        for h in &mut tb.handlers {
            if let Some(td) = &mut h.type_desc {
                *td = resolve_remap(remap, *td);
            }
            h.catch_handler = resolve_remap(remap, h.catch_handler);
        }
    }
}

fn fingerprint_data(obj: &DataObject) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"WZ_RODATA_V1");
    h.update(&[obj.section.canonical_rank()]);
    h.update(&obj.align.to_le_bytes());
    h.update(&(obj.bytes.len() as u64).to_le_bytes());
    h.update(&obj.bytes);
    h.update(&(obj.relocs.len() as u64).to_le_bytes());
    for r in &obj.relocs {
        h.update(&r.offset.to_le_bytes());
        h.update(&(r.kind as u32).to_le_bytes());
        let sym_key = if r.symbol == obj.symbol.id {
            u64::MAX
        } else {
            u64::from(r.symbol.0)
        };
        h.update(&sym_key.to_le_bytes());
        h.update(&r.addend.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

fn fingerprint_function(func: &DefinedFunction, options: &ObjectOptions) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"WZ_ICF_V1");
    h.update(&[u8::from(options.cold_section_split && func.cold)]);
    h.update(&func.align.to_le_bytes());
    h.update(&(func.bytes.len() as u64).to_le_bytes());
    h.update(&func.bytes);
    h.update(&(func.relocs.len() as u64).to_le_bytes());
    for r in &func.relocs {
        h.update(&r.offset.to_le_bytes());
        h.update(&(r.kind as u32).to_le_bytes());
        let sym_key = if r.symbol == func.symbol.id {
            u64::MAX
        } else {
            u64::from(r.symbol.0)
        };
        h.update(&sym_key.to_le_bytes());
        h.update(&r.addend.to_le_bytes());
    }
    if options.unwind_info {
        hash_opt_unwind(&mut h, func.unwind.as_ref(), func.symbol.id);
    }
    *h.finalize().as_bytes()
}

fn hash_opt_sym(h: &mut blake3::Hasher, sym: Option<ObjSymbolId>, self_id: ObjSymbolId) {
    match sym {
        None => {
            h.update(&[0]);
        }
        Some(id) => {
            h.update(&[1]);
            let key = if id == self_id { u64::MAX } else { u64::from(id.0) };
            h.update(&key.to_le_bytes());
        }
    }
}

fn hash_cfi_ops(h: &mut blake3::Hasher, ops: &[CfiOp]) {
    h.update(&(ops.len() as u64).to_le_bytes());
    for op in ops {
        match *op {
            CfiOp::AdvanceLoc(d) => {
                h.update(&[1]);
                h.update(&d.to_le_bytes());
            }
            CfiOp::DefCfa { reg, offset } => {
                h.update(&[2]);
                h.update(&reg.to_le_bytes());
                h.update(&offset.to_le_bytes());
            }
            CfiOp::DefCfaRegister(reg) => {
                h.update(&[3]);
                h.update(&reg.to_le_bytes());
            }
            CfiOp::DefCfaOffset(offset) => {
                h.update(&[4]);
                h.update(&offset.to_le_bytes());
            }
            CfiOp::Offset { reg, offset } => {
                h.update(&[5]);
                h.update(&reg.to_le_bytes());
                h.update(&offset.to_le_bytes());
            }
            CfiOp::Restore(reg) => {
                h.update(&[6]);
                h.update(&reg.to_le_bytes());
            }
            CfiOp::RememberState => {
                h.update(&[7]);
            }
            CfiOp::RestoreState => {
                h.update(&[8]);
            }
            CfiOp::SameValue(reg) => {
                h.update(&[9]);
                h.update(&reg.to_le_bytes());
            }
            CfiOp::Undefined(reg) => {
                h.update(&[10]);
                h.update(&reg.to_le_bytes());
            }
            CfiOp::Register { reg, target_reg } => {
                h.update(&[11]);
                h.update(&reg.to_le_bytes());
                h.update(&target_reg.to_le_bytes());
            }
            CfiOp::NegateRaState => {
                h.update(&[12]);
            }
        };
    }
}

fn hash_itanium_lsda(h: &mut blake3::Hasher, lsda: Option<&ItaniumLsda>, self_id: ObjSymbolId) {
    match lsda {
        None => {
            h.update(&[0]);
        }
        Some(l) => {
            h.update(&[1]);
            h.update(&(l.call_sites.len() as u64).to_le_bytes());
            for cs in &l.call_sites {
                h.update(&cs.start.to_le_bytes());
                h.update(&cs.length.to_le_bytes());
                h.update(&cs.landing_pad.to_le_bytes());
                h.update(&cs.action.to_le_bytes());
            }
            h.update(&(l.actions.len() as u64).to_le_bytes());
            for act in &l.actions {
                h.update(&act.type_filter.to_le_bytes());
                h.update(&act.next_disp.to_le_bytes());
            }
            h.update(&(l.type_table.len() as u64).to_le_bytes());
            for entry in &l.type_table {
                hash_opt_sym(h, *entry, self_id);
            }
            h.update(&(l.filter_table.len() as u64).to_le_bytes());
            h.update(&l.filter_table);
        }
    }
}

fn hash_msvc_seh(h: &mut blake3::Hasher, seh: Option<&MsvcSehFuncInfo>, self_id: ObjSymbolId) {
    match seh {
        None => {
            h.update(&[0]);
        }
        Some(s) => {
            h.update(&[1]);
            h.update(&s.magic_number.to_le_bytes());
            h.update(&s.max_state.to_le_bytes());
            h.update(&s.disp_unwind_help.to_le_bytes());
            h.update(&s.eh_flags.to_le_bytes());
            h.update(&(s.unwind_map.len() as u64).to_le_bytes());
            for u in &s.unwind_map {
                h.update(&u.to_state.to_le_bytes());
                hash_opt_sym(h, u.action, self_id);
            }
            h.update(&(s.try_blocks.len() as u64).to_le_bytes());
            for tb in &s.try_blocks {
                h.update(&tb.try_low.to_le_bytes());
                h.update(&tb.try_high.to_le_bytes());
                h.update(&tb.catch_high.to_le_bytes());
                h.update(&(tb.handlers.len() as u64).to_le_bytes());
                for handler in &tb.handlers {
                    h.update(&handler.adjectives.to_le_bytes());
                    hash_opt_sym(h, handler.type_desc, self_id);
                    h.update(&handler.catch_obj_disp.to_le_bytes());
                    hash_opt_sym(h, Some(handler.catch_handler), self_id);
                    h.update(&handler.disp_frame.to_le_bytes());
                }
            }
            h.update(&(s.ip_to_state.len() as u64).to_le_bytes());
            for ip in &s.ip_to_state {
                h.update(&ip.ip_offset.to_le_bytes());
                h.update(&ip.state.to_le_bytes());
            }
        }
    }
}

fn hash_opt_unwind(h: &mut blake3::Hasher, unwind: Option<&UnwindRecord>, self_id: ObjSymbolId) {
    match unwind {
        None => {
            h.update(&[0]);
        }
        Some(UnwindRecord::DwarfCfi {
            cfi_ops,
            lsda,
            personality,
        }) => {
            h.update(&[1]);
            hash_cfi_ops(h, cfi_ops);
            hash_itanium_lsda(h, lsda.as_ref(), self_id);
            hash_opt_sym(h, *personality, self_id);
        }
        Some(UnwindRecord::MachoCompact {
            encoding,
            fallback_cfi,
            lsda,
            personality,
        }) => {
            h.update(&[2]);
            h.update(&encoding.to_le_bytes());
            match fallback_cfi {
                None => {
                    h.update(&[0]);
                }
                Some(ops) => {
                    h.update(&[1]);
                    hash_cfi_ops(h, ops);
                }
            }
            hash_itanium_lsda(h, lsda.as_ref(), self_id);
            hash_opt_sym(h, *personality, self_id);
        }
        Some(UnwindRecord::Win64Unwind {
            prolog_size,
            frame_reg,
            frame_offset,
            codes,
            handler,
            eh_handler,
            unwind_handler,
            seh_func_info,
            chained_parent,
        }) => {
            h.update(&[
                3,
                *prolog_size,
                *frame_reg,
                *frame_offset,
                u8::from(*eh_handler),
                u8::from(*unwind_handler),
            ]);
            h.update(&(codes.len() as u64).to_le_bytes());
            for code in codes {
                match *code {
                    Win64UnwindCode::PushNonVol { prolog_offset, reg } => {
                        h.update(&[1, prolog_offset, reg]);
                    }
                    Win64UnwindCode::AllocLarge {
                        prolog_offset,
                        size,
                    } => {
                        h.update(&[2, prolog_offset]);
                        h.update(&size.to_le_bytes());
                    }
                    Win64UnwindCode::AllocSmall {
                        prolog_offset,
                        size,
                    } => {
                        h.update(&[3, prolog_offset]);
                        h.update(&size.to_le_bytes());
                    }
                    Win64UnwindCode::SetFpReg { prolog_offset } => {
                        h.update(&[4, prolog_offset]);
                    }
                    Win64UnwindCode::SaveNonVol {
                        prolog_offset,
                        reg,
                        stack_offset,
                    } => {
                        h.update(&[5, prolog_offset, reg]);
                        h.update(&stack_offset.to_le_bytes());
                    }
                    Win64UnwindCode::SaveNonVolFar {
                        prolog_offset,
                        reg,
                        stack_offset,
                    } => {
                        h.update(&[6, prolog_offset, reg]);
                        h.update(&stack_offset.to_le_bytes());
                    }
                    Win64UnwindCode::SaveXmm128 {
                        prolog_offset,
                        reg,
                        stack_offset,
                    } => {
                        h.update(&[7, prolog_offset, reg]);
                        h.update(&stack_offset.to_le_bytes());
                    }
                    Win64UnwindCode::SaveXmm128Far {
                        prolog_offset,
                        reg,
                        stack_offset,
                    } => {
                        h.update(&[8, prolog_offset, reg]);
                        h.update(&stack_offset.to_le_bytes());
                    }
                    Win64UnwindCode::PushMachFrame {
                        prolog_offset,
                        error_code,
                    } => {
                        h.update(&[9, prolog_offset, u8::from(error_code)]);
                    }
                }
            }
            hash_opt_sym(h, *handler, self_id);
            hash_msvc_seh(h, seh_func_info.as_ref(), self_id);
            hash_opt_sym(h, *chained_parent, self_id);
        }
        Some(UnwindRecord::WinArm64Unwind {
            packed_or_xdata,
            handler,
            seh_func_info,
        }) => {
            h.update(&[4]);
            match packed_or_xdata {
                WinArm64UnwindData::Packed(w) => {
                    h.update(&[0]);
                    h.update(&w.to_le_bytes());
                }
                WinArm64UnwindData::Extended {
                    epilog_in_header,
                    epilog_scopes,
                    unwind_codes,
                } => {
                    h.update(&[1, u8::from(*epilog_in_header)]);
                    h.update(&(epilog_scopes.len() as u64).to_le_bytes());
                    for s in epilog_scopes {
                        h.update(&s.start_offset.to_le_bytes());
                        h.update(&s.start_index.to_le_bytes());
                    }
                    h.update(&(unwind_codes.len() as u64).to_le_bytes());
                    h.update(unwind_codes);
                }
            }
            hash_opt_sym(h, *handler, self_id);
            hash_msvc_seh(h, seh_func_info.as_ref(), self_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{DebugFormat, SymbolKind, Visibility};

    #[test]
    fn prepare_module_borrows_without_cloning_when_folding_disabled() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut module = ObjectModule::new(target);
        module.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(1),
                name: "my_fn".to_owned(),
                linkage: Linkage::Global,
                visibility: Visibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: vec![0xc0, 0x03, 0x5f, 0xd6],
            align: 4,
            relocs: Vec::new(),
            unwind: None,
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });
        module.data.push(DataObject {
            symbol: SymbolDecl {
                id: ObjSymbolId(2),
                name: "__wz_rodata_0".to_owned(),
                linkage: Linkage::Local,
                visibility: Visibility::Default,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            },
            section: SectionKind::Rodata,
            bytes: vec![1, 2, 3, 4],
            zero_fill_len: 0,
            align: 4,
            relocs: Vec::new(),
            address_significant: false,
            comdat: None,
            section_override: None,
        });
        module.embedded_wzir = Some(vec![10, 20, 30]);

        let opts = ObjectOptions {
            fold_rodata: false,
            fold_identical: false,
            debug_format: DebugFormat::Auto,
            ..ObjectOptions::default()
        };
        let prepared = prepare_module(&target, &module, &opts);
        assert!(matches!(prepared.functions, Cow::Borrowed(_)));
        assert!(matches!(prepared.data, Cow::Borrowed(_)));
        assert!(matches!(prepared.extern_symbols, Cow::Borrowed(_)));
        assert_eq!(prepared.functions.as_ptr(), module.functions.as_ptr());
        assert_eq!(prepared.data.as_ptr(), module.data.as_ptr());
        assert_eq!(
            prepared.embedded_wzir.unwrap().as_ptr(),
            module.embedded_wzir.as_ref().unwrap().as_ptr()
        );
    }

    #[test]
    fn prepare_module_sorts_unsorted_functions_and_line_entries_when_folding_disabled() {
        use crate::model::LineEntry;

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut module = ObjectModule::new(target);
        // Push functions out of canonical name order, and line_entries out of code_offset order.
        module.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(1),
                name: "zeta_fn".to_owned(),
                linkage: Linkage::Global,
                visibility: Visibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: vec![0xc0, 0x03, 0x5f, 0xd6, 0xc0, 0x03, 0x5f, 0xd6],
            align: 4,
            relocs: Vec::new(),
            unwind: None,
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: None,
            line_entries: vec![
                LineEntry { code_offset: 4, file_id: 0, line: 20, column: 1, is_stmt: true },
                LineEntry { code_offset: 0, file_id: 0, line: 10, column: 1, is_stmt: true },
            ],
            local_vars: Vec::new(),
        });
        module.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(2),
                name: "alpha_fn".to_owned(),
                linkage: Linkage::Global,
                visibility: Visibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: vec![0xc0, 0x03, 0x5f, 0xd6],
            align: 4,
            relocs: Vec::new(),
            unwind: None,
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });

        let opts = ObjectOptions {
            fold_rodata: false,
            fold_identical: false,
            ..ObjectOptions::default()
        };
        let prepared = prepare_module(&target, &module, &opts);
        assert!(matches!(prepared.functions, Cow::Owned(_)));
        assert_eq!(prepared.functions[0].symbol.name, "alpha_fn");
        assert_eq!(prepared.functions[1].symbol.name, "zeta_fn");
        assert_eq!(prepared.functions[1].line_entries[0].code_offset, 0);
        assert_eq!(prepared.functions[1].line_entries[1].code_offset, 4);
    }
}
