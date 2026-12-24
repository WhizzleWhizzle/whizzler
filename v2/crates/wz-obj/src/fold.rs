//! Deterministic canonical ordering, read-only data deduplication (`fold_rodata`),
//! and safe identical code folding (`fold_identical`).

use std::borrow::Cow;
use std::cmp::Ordering;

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

    let mut functions: Cow<'a, [DefinedFunction]> = if !options.fold_identical {
        // Avoid cloning and re-sorting `module.functions` at `-O0` when ICF is off
        // as long as per-function relocs, line tables, and local vars are already sorted.
        if is_function_internals_sorted(&module.functions) {
            Cow::Borrowed(module.functions.as_slice())
        } else {
            let mut fns = module.functions.clone();
            canonicalize_functions(&mut fns, options, format);
            Cow::Owned(fns)
        }
    } else if is_functions_canonically_sorted(&module.functions, options, format) {
        Cow::Borrowed(module.functions.as_slice())
    } else {
        let mut fns = module.functions.clone();
        canonicalize_functions(&mut fns, options, format);
        Cow::Owned(fns)
    };
    let mut data: Cow<'a, [DataObject]> = if is_data_canonically_sorted(&module.data, format) {
        Cow::Borrowed(module.data.as_slice())
    } else {
        let mut objs = module.data.clone();
        canonicalize_data(&mut objs, format);
        Cow::Owned(objs)
    };
    let extern_symbols: Cow<'a, [SymbolDecl]> =
        if is_externs_canonically_sorted(&module.extern_symbols, format) {
            Cow::Borrowed(module.extern_symbols.as_slice())
        } else {
            let mut exts = module.extern_symbols.clone();
            exts.sort_by(|a, b| cmp_linker_name(a, b, format).then_with(|| a.id.cmp(&b.id)));
            Cow::Owned(exts)
        };
    let mut personality = module.personality;

    let mut data_aliases: Cow<'a, [SymbolAlias]> = Cow::Borrowed(module.data_aliases.as_slice());
    let mut function_aliases: Cow<'a, [SymbolAlias]> =
        Cow::Borrowed(module.function_aliases.as_slice());

    // 3. Optional read-only data / literal pool folding (runs BEFORE ICF so functions
    //    referencing deduplicated constants become identical and eligible for ICF!).
    //    Pass 1 folds plain immutable rodata/literal sections and remaps references;
    //    Pass 2 (only when `options.fold_relro` is enabled) folds non-cyclic `DataRelRo`
    //    objects (e.g. `panic::Location`, vtables, and `&'static str` slice structs) in a
    //    bounded fixpoint so entries referencing folded `Rodata` strings (or earlier
    //    folded `DataRelRo`s) collapse cleanly.
    //    When `!options.fold_relro` (e.g. `-O0`), Tarjan SCC rounds are skipped completely
    //    and `module.data` is never cloned if `< 2` foldable `Rodata` entries exist.
    if options.fold_rodata {
        let has_foldable_pair = |datarelro_pass: bool| -> bool {
            let mut count = 0usize;
            let mut has_non_addr_sig = false;
            for obj in data.iter() {
                if is_foldable_data_candidate(obj, format, datarelro_pass) {
                    count += 1;
                    if !obj.address_significant {
                        has_non_addr_sig = true;
                    }
                    if count >= 2 && has_non_addr_sig {
                        return true;
                    }
                }
            }
            false
        };
        let run_rodata = has_foldable_pair(false);
        let run_relro = options.fold_relro && has_foldable_pair(true);
        if run_rodata || run_relro {
            let retained_set: FxHashSet<ObjSymbolId> =
                module.retained_symbols.iter().copied().collect();
            let mut canon_target_map: FxHashMap<ObjSymbolId, ObjSymbolId> = FxHashMap::default();
            if run_rodata {
                fold_data_pass(
                    format,
                    &retained_set,
                    false,
                    &mut canon_target_map,
                    &mut functions,
                    &mut data,
                    &mut data_aliases,
                    &mut personality,
                );
            }
            if run_relro {
                let max_relro_rounds = if options.fold_identical { 8 } else { 2 };
                for _ in 0..max_relro_rounds {
                    let changed = fold_data_pass(
                        format,
                        &retained_set,
                        true,
                        &mut canon_target_map,
                        &mut functions,
                        &mut data,
                        &mut data_aliases,
                        &mut personality,
                    );
                    if !changed {
                        break;
                    }
                }
            }
        }
    }

    // 4. Optional Safe Identical Code Folding (ICF).
    if options.fold_identical {
        // Pre-filter eligible functions by `(align, bytes.len(), relocs.len())`:
        // unique shapes can never fold, avoiding BLAKE3 hashing and map work when
        // nothing matches.
        let mut shape_buckets: FxHashMap<(u32, usize, usize), (u32, bool)> = FxHashMap::default();
        let mut has_candidate_pair = false;
        for func in functions.iter() {
            if func.section_override.is_none()
                && func.comdat.is_none()
                && !func.bytes.is_empty()
                && func.symbol.linkage != Linkage::Weak
            {
                let entry = shape_buckets
                    .entry((func.align, func.bytes.len(), func.relocs.len()))
                    .or_insert((0, false));
                entry.0 += 1;
                if !func.address_significant {
                    entry.1 = true;
                }
                if entry.0 >= 2 && entry.1 {
                    has_candidate_pair = true;
                }
            }
        }

        if has_candidate_pair {
            // Functions referenced as a Win64 `UNW_FLAG_CHAININFO` parent must never be
            // removed or folded into a `SymbolAlias`, so `.xdata` emission always has
            // their exact parent length and parent `.xdata` offset.
            let mut chained_parents: FxHashSet<ObjSymbolId> = FxHashSet::default();
            for func in functions.iter() {
                if let Some(UnwindRecord::Win64Unwind {
                    chained_parent: Some(parent_id),
                    ..
                }) = func.unwind
                {
                    chained_parents.insert(parent_id);
                }
            }

            let mut remap: FxHashMap<ObjSymbolId, ObjSymbolId> = FxHashMap::default();
            let mut groups: FxHashMap<[u8; 32], Vec<usize>> = FxHashMap::default();

            for (idx, func) in functions.iter().enumerate() {
                if func.section_override.is_none()
                    && func.comdat.is_none()
                    && !func.bytes.is_empty()
                    && func.symbol.linkage != Linkage::Weak
                    && shape_buckets
                        .get(&(func.align, func.bytes.len(), func.relocs.len()))
                        .is_some_and(|&(count, has_non_addr_sig)| count >= 2 && has_non_addr_sig)
                {
                    let fp = fingerprint_function(func, options);
                    groups.entry(fp).or_default().push(idx);
                }
            }

            let mut removed = vec![false; functions.len()];
            let mut alias_target_remap: FxHashMap<ObjSymbolId, ObjSymbolId> = FxHashMap::default();
            let mut merged_cold_updates: Vec<(usize, bool)> = Vec::new();
            let mut new_aliases: Vec<SymbolAlias> = Vec::new();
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
                let mut merged_cold = functions[canonical_idx].cold;

                for &idx in indices {
                    if idx == canonical_idx
                        || functions[idx].address_significant
                        || chained_parents.contains(&functions[idx].symbol.id)
                    {
                        continue;
                    }
                    merged_cold = merged_cold && functions[idx].cold;
                    removed[idx] = true;
                    alias_target_remap.insert(functions[idx].symbol.id, canonical_id);
                    if functions[idx].symbol.linkage == Linkage::Local {
                        remap.insert(functions[idx].symbol.id, canonical_id);
                    } else {
                        new_aliases.push(SymbolAlias {
                            symbol: functions[idx].symbol.clone(),
                            target: canonical_id,
                        });
                    }
                }
                if merged_cold != functions[canonical_idx].cold {
                    merged_cold_updates.push((canonical_idx, merged_cold));
                }
            }

            if removed.iter().any(|&r| r) {
                let mut any_cold_changed = false;
                {
                    let fns = functions.to_mut();
                    for (canon_idx, merged_cold) in merged_cold_updates {
                        if fns[canon_idx].cold != merged_cold {
                            fns[canon_idx].cold = merged_cold;
                            any_cold_changed = true;
                        }
                    }
                    let mut keep_iter = removed.into_iter();
                    fns.retain(|_| !keep_iter.next().unwrap_or(false));
                    if any_cold_changed && options.cold_section_split {
                        fns.sort_by(|a, b| cmp_function(a, b, options, format));
                    }
                }
                if !new_aliases.is_empty() {
                    function_aliases.to_mut().extend(new_aliases);
                }
                if !alias_target_remap.is_empty()
                    && function_aliases
                        .iter()
                        .any(|a| alias_target_remap.contains_key(&a.target))
                {
                    for alias in function_aliases.to_mut() {
                        alias.target = resolve_remap(&alias_target_remap, alias.target);
                    }
                }
                if !remap.is_empty() {
                    apply_symbol_remap(&remap, &mut functions, &mut data, &mut personality);
                }
            }
        }
    }

    if !is_aliases_canonically_sorted(&data_aliases, format) {
        data_aliases.to_mut().sort_by(|a, b| {
            cmp_linker_name(&a.symbol, &b.symbol, format).then_with(|| a.symbol.id.cmp(&b.symbol.id))
        });
    }
    if !is_aliases_canonically_sorted(&function_aliases, format) {
        function_aliases.to_mut().sort_by(|a, b| {
            cmp_linker_name(&a.symbol, &b.symbol, format).then_with(|| a.symbol.id.cmp(&b.symbol.id))
        });
    }

    PreparedModule {
        functions,
        function_aliases,
        data,
        data_aliases,
        extern_symbols,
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

fn is_function_internals_sorted(functions: &[DefinedFunction]) -> bool {
    functions.iter().all(|func| {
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

fn is_functions_canonically_sorted(
    functions: &[DefinedFunction],
    options: &ObjectOptions,
    format: ObjectFormat,
) -> bool {
    functions.windows(2).all(|w| cmp_function(&w[0], &w[1], options, format) != Ordering::Greater)
        && is_function_internals_sorted(functions)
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

#[inline]
fn is_foldable_data_candidate(obj: &DataObject, format: ObjectFormat, datarelro_pass: bool) -> bool {
    let sec_match = if datarelro_pass {
        obj.section == SectionKind::DataRelRo && !obj.bytes.is_empty()
    } else {
        obj.section.is_foldable_rodata() && obj.section != SectionKind::DataRelRo
    };
    let elf_preemptible = format == ObjectFormat::Elf
        && obj.symbol.linkage == Linkage::Global
        && obj.symbol.visibility == crate::model::Visibility::Default;
    sec_match
        && obj.section_override.is_none()
        && obj.comdat.is_none()
        && obj.zero_fill_len == 0
        && obj.symbol.linkage != Linkage::Common
        && obj.symbol.linkage != Linkage::Weak
        && !elf_preemptible
}

#[allow(clippy::too_many_arguments)]
fn fold_data_pass(
    format: ObjectFormat,
    retained_set: &FxHashSet<ObjSymbolId>,
    datarelro_pass: bool,
    canon_target_map: &mut FxHashMap<ObjSymbolId, ObjSymbolId>,
    functions: &mut Cow<'_, [DefinedFunction]>,
    data: &mut Cow<'_, [DataObject]>,
    data_aliases: &mut Cow<'_, [SymbolAlias]>,
    personality: &mut Option<ObjSymbolId>,
) -> bool {
    // Pre-filter candidates by `(section_rank, bytes.len(), relocs.len())`:
    // objects with a unique shape can never match, skipping Tarjan SCC, BLAKE3
    // fingerprinting, and any `data.to_mut()` clone when nothing can fold.
    let mut shape_buckets: FxHashMap<(u8, usize, usize), (u32, bool)> = FxHashMap::default();
    let mut has_candidate_pair = false;
    for obj in data.iter() {
        if is_foldable_data_candidate(obj, format, datarelro_pass) {
            let entry = shape_buckets
                .entry((obj.section.canonical_rank(), obj.bytes.len(), obj.relocs.len()))
                .or_insert((0, false));
            entry.0 += 1;
            let removable = !obj.address_significant
                && !retained_set.contains(&obj.symbol.id)
                && !(format == ObjectFormat::MachO
                    && obj.section.literal_width().is_some()
                    && obj.symbol.linkage != Linkage::Local);
            if removable {
                entry.1 = true;
            }
            if entry.0 >= 2 && entry.1 {
                has_candidate_pair = true;
            }
        }
    }
    if !has_candidate_pair {
        return false;
    }

    let cyclic = if datarelro_pass {
        find_datarelro_cycle_members(data)
    } else {
        FxHashSet::default()
    };

    let mut groups: FxHashMap<[u8; 32], Vec<usize>> = FxHashMap::default();
    for (idx, obj) in data.iter().enumerate() {
        if is_foldable_data_candidate(obj, format, datarelro_pass)
            && !(datarelro_pass && cyclic.contains(&obj.symbol.id))
            && shape_buckets
                .get(&(obj.section.canonical_rank(), obj.bytes.len(), obj.relocs.len()))
                .is_some_and(|&(count, has_removable)| count >= 2 && has_removable)
        {
            let fp = fingerprint_data(obj, canon_target_map);
            groups.entry(fp).or_default().push(idx);
        }
    }

    let mut remap: FxHashMap<ObjSymbolId, ObjSymbolId> = FxHashMap::default();
    let mut data_alias_target_remap: FxHashMap<ObjSymbolId, ObjSymbolId> = FxHashMap::default();
    let mut removed = vec![false; data.len()];
    let mut merged_align_updates: Vec<(usize, u32)> = Vec::new();
    let mut new_data_aliases: Vec<SymbolAlias> = Vec::new();

    for indices in groups.values() {
        if indices.len() <= 1 {
            continue;
        }
        // Verify exact content + relocation equality within each hash bucket.
        let mut eq_classes: Vec<Vec<usize>> = Vec::new();
        for &idx in indices {
            if let Some(cls) = eq_classes
                .iter_mut()
                .find(|c| data_fold_eq(&data[c[0]], &data[idx], canon_target_map))
            {
                cls.push(idx);
            } else {
                eq_classes.push(vec![idx]);
            }
        }
        for eq_indices in eq_classes {
            if eq_indices.len() <= 1 {
                continue;
            }
            let canonical_idx = eq_indices
                .iter()
                .copied()
                .find(|&i| data[i].address_significant)
                .or_else(|| {
                    eq_indices
                        .iter()
                        .copied()
                        .find(|&i| retained_set.contains(&data[i].symbol.id))
                })
                .or_else(|| {
                    eq_indices
                        .iter()
                        .copied()
                        .find(|&i| data[i].symbol.linkage == Linkage::Global)
                })
                .unwrap_or(eq_indices[0]);
            let canonical_id = data[canonical_idx].symbol.id;
            let mut merged_align = data[canonical_idx].align;

            for &idx in &eq_indices {
                if idx == canonical_idx
                    || data[idx].address_significant
                    || retained_set.contains(&data[idx].symbol.id)
                {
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

                merged_align = merged_align.max(data[idx].align);
                removed[idx] = true;
                data_alias_target_remap.insert(data[idx].symbol.id, canonical_id);
                // On ELF PIC, `Global` symbols with `Default` visibility are dynamically
                // interposable, so only record canonical equivalence for `Local` symbols or
                // provably non-interposable targets.
                if data[idx].symbol.linkage == Linkage::Local
                    || format != ObjectFormat::Elf
                    || (data[idx].symbol.visibility != crate::model::Visibility::Default
                        && data[canonical_idx].symbol.visibility != crate::model::Visibility::Default)
                {
                    canon_target_map.insert(data[idx].symbol.id, canonical_id);
                }
                if data[idx].symbol.linkage == Linkage::Local {
                    remap.insert(data[idx].symbol.id, canonical_id);
                } else {
                    new_data_aliases.push(SymbolAlias {
                        symbol: data[idx].symbol.clone(),
                        target: canonical_id,
                    });
                }
            }
            if merged_align != data[canonical_idx].align {
                merged_align_updates.push((canonical_idx, merged_align));
            }
        }
    }

    if !removed.iter().any(|&r| r) {
        return false;
    }
    {
        let owned_data = data.to_mut();
        for (canon_idx, merged_align) in merged_align_updates {
            owned_data[canon_idx].align = merged_align;
        }
        let mut keep_iter = removed.into_iter();
        owned_data.retain(|_| !keep_iter.next().unwrap_or(false));
    }
    if !new_data_aliases.is_empty() {
        data_aliases.to_mut().extend(new_data_aliases);
    }
    if !data_alias_target_remap.is_empty()
        && data_aliases
            .iter()
            .any(|a| data_alias_target_remap.contains_key(&a.target))
    {
        for alias in data_aliases.to_mut() {
            alias.target = resolve_remap(&data_alias_target_remap, alias.target);
        }
    }
    if !remap.is_empty() {
        apply_symbol_remap(&remap, functions, data, personality);
    }
    true
}

/// Identifies `DataRelRo` symbols participating in a multi-node relocation cycle
/// (Tarjan SCC with `scc.len() >= 2`). Self-relocations are already canonicalized
/// via `u64::MAX` / `None` and remain safe to fold.
fn find_datarelro_cycle_members(data: &[DataObject]) -> FxHashSet<ObjSymbolId> {
    let mut sym_to_node: FxHashMap<ObjSymbolId, usize> = FxHashMap::default();
    let mut node_syms: Vec<ObjSymbolId> = Vec::new();
    let mut node_data_idx: Vec<usize> = Vec::new();
    for (idx, obj) in data.iter().enumerate() {
        if obj.section == SectionKind::DataRelRo {
            let node = node_syms.len();
            sym_to_node.insert(obj.symbol.id, node);
            node_syms.push(obj.symbol.id);
            node_data_idx.push(idx);
        }
    }
    let n = node_syms.len();
    if n < 2 {
        return FxHashSet::default();
    }

    struct Tarjan<'a> {
        data: &'a [DataObject],
        sym_to_node: &'a FxHashMap<ObjSymbolId, usize>,
        node_syms: &'a [ObjSymbolId],
        node_data_idx: &'a [usize],
        index: usize,
        indices: Vec<Option<usize>>,
        lowlink: Vec<usize>,
        on_stack: Vec<bool>,
        stack: Vec<usize>,
        cyclic: FxHashSet<ObjSymbolId>,
    }

    impl Tarjan<'_> {
        fn strongconnect(&mut self, v: usize) {
            let v_idx = self.index;
            self.index += 1;
            self.indices[v] = Some(v_idx);
            self.lowlink[v] = v_idx;
            self.stack.push(v);
            self.on_stack[v] = true;

            let obj = &self.data[self.node_data_idx[v]];
            for r in &obj.relocs {
                if let Some(&w) = self.sym_to_node.get(&r.symbol) {
                    if self.indices[w].is_none() {
                        self.strongconnect(w);
                        self.lowlink[v] = self.lowlink[v].min(self.lowlink[w]);
                    } else if self.on_stack[w] {
                        self.lowlink[v] = self.lowlink[v].min(self.indices[w].unwrap());
                    }
                }
            }

            if self.lowlink[v] == v_idx {
                let mut scc = Vec::new();
                while let Some(w) = self.stack.pop() {
                    self.on_stack[w] = false;
                    scc.push(w);
                    if w == v {
                        break;
                    }
                }
                if scc.len() >= 2 {
                    for u in scc {
                        self.cyclic.insert(self.node_syms[u]);
                    }
                }
            }
        }
    }

    let mut state = Tarjan {
        data,
        sym_to_node: &sym_to_node,
        node_syms: &node_syms,
        node_data_idx: &node_data_idx,
        index: 0,
        indices: vec![None; n],
        lowlink: vec![0; n],
        on_stack: vec![false; n],
        stack: Vec::new(),
        cyclic: FxHashSet::default(),
    };
    for v in 0..n {
        if state.indices[v].is_none() {
            state.strongconnect(v);
        }
    }
    state.cyclic
}

fn data_fold_eq(
    a: &DataObject,
    b: &DataObject,
    canon_target_map: &FxHashMap<ObjSymbolId, ObjSymbolId>,
) -> bool {
    if a.section != b.section
        || a.bytes != b.bytes
        || a.relocs.len() != b.relocs.len()
    {
        return false;
    }
    if a.relocs.is_empty() {
        return true;
    }
    let norm_sym = |sym: ObjSymbolId, self_id: ObjSymbolId| -> Option<ObjSymbolId> {
        let resolved = resolve_remap(canon_target_map, sym);
        if resolved == self_id {
            None
        } else {
            Some(resolved)
        }
    };
    let mut ra: Vec<_> = a
        .relocs
        .iter()
        .map(|r| (r.offset, r.kind, r.addend, norm_sym(r.symbol, a.symbol.id)))
        .collect();
    let mut rb: Vec<_> = b
        .relocs
        .iter()
        .map(|r| (r.offset, r.kind, r.addend, norm_sym(r.symbol, b.symbol.id)))
        .collect();
    ra.sort_unstable();
    rb.sort_unstable();
    ra == rb
}

fn resolve_remap(remap: &FxHashMap<ObjSymbolId, ObjSymbolId>, mut id: ObjSymbolId) -> ObjSymbolId {
    for _ in 0..64 {
        match remap.get(&id) {
            Some(&next) if next != id => id = next,
            _ => break,
        }
    }
    id
}

fn seh_uses_any_remap(
    seh: &MsvcSehFuncInfo,
    remap: &FxHashMap<ObjSymbolId, ObjSymbolId>,
) -> bool {
    seh.unwind_map
        .iter()
        .any(|u| u.action.is_some_and(|a| remap.contains_key(&a)))
        || seh.try_blocks.iter().any(|tb| {
            tb.handlers.iter().any(|h| {
                h.type_desc.is_some_and(|td| remap.contains_key(&td))
                    || remap.contains_key(&h.catch_handler)
            })
        })
}

fn func_uses_any_remap(
    func: &DefinedFunction,
    remap: &FxHashMap<ObjSymbolId, ObjSymbolId>,
) -> bool {
    if func.relocs.iter().any(|r| remap.contains_key(&r.symbol)) {
        return true;
    }
    match &func.unwind {
        None => false,
        Some(UnwindRecord::DwarfCfi {
            lsda, personality, ..
        })
        | Some(UnwindRecord::MachoCompact {
            lsda, personality, ..
        }) => {
            personality.is_some_and(|p| remap.contains_key(&p))
                || lsda.as_ref().is_some_and(|l| {
                    l.type_table
                        .iter()
                        .flatten()
                        .any(|s| remap.contains_key(s))
                })
        }
        Some(UnwindRecord::Win64Unwind {
            handler,
            seh_func_info,
            chained_parent,
            ..
        }) => {
            handler.is_some_and(|h| remap.contains_key(&h))
                || chained_parent.is_some_and(|p| remap.contains_key(&p))
                || seh_func_info
                    .as_ref()
                    .is_some_and(|s| seh_uses_any_remap(s, remap))
        }
        Some(UnwindRecord::WinArm64Unwind {
            handler,
            seh_func_info,
            ..
        }) => {
            handler.is_some_and(|h| remap.contains_key(&h))
                || seh_func_info
                    .as_ref()
                    .is_some_and(|s| seh_uses_any_remap(s, remap))
        }
    }
}

fn apply_symbol_remap(
    remap: &FxHashMap<ObjSymbolId, ObjSymbolId>,
    functions: &mut Cow<'_, [DefinedFunction]>,
    data: &mut Cow<'_, [DataObject]>,
    personality: &mut Option<ObjSymbolId>,
) {
    if let Some(p) = personality {
        *p = resolve_remap(remap, *p);
    }

    if functions.iter().any(|f| func_uses_any_remap(f, remap)) {
        for func in functions.to_mut() {
            let mut relocs_changed = false;
            for r in &mut func.relocs {
                let next = resolve_remap(remap, r.symbol);
                if next != r.symbol {
                    r.symbol = next;
                    relocs_changed = true;
                }
            }
            if relocs_changed {
                sort_relocs(&mut func.relocs);
            }
            if let Some(ref mut unwind) = func.unwind {
                remap_unwind(remap, unwind);
            }
        }
    }

    if data
        .iter()
        .any(|obj| obj.relocs.iter().any(|r| remap.contains_key(&r.symbol)))
    {
        for obj in data.to_mut() {
            let mut relocs_changed = false;
            for r in &mut obj.relocs {
                let next = resolve_remap(remap, r.symbol);
                if next != r.symbol {
                    r.symbol = next;
                    relocs_changed = true;
                }
            }
            if relocs_changed {
                sort_relocs(&mut obj.relocs);
            }
        }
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

fn fingerprint_data(
    obj: &DataObject,
    canon_target_map: &FxHashMap<ObjSymbolId, ObjSymbolId>,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"WZ_RODATA_V1");
    h.update(&[obj.section.canonical_rank()]);
    h.update(&(obj.bytes.len() as u64).to_le_bytes());
    h.update(&obj.bytes);
    h.update(&(obj.relocs.len() as u64).to_le_bytes());
    let mut norm_relocs: Vec<(u32, u32, i64, u64)> = obj
        .relocs
        .iter()
        .map(|r| {
            let resolved = resolve_remap(canon_target_map, r.symbol);
            let sym_key = if resolved == obj.symbol.id {
                u64::MAX
            } else {
                u64::from(resolved.0)
            };
            (r.offset, r.kind as u32, r.addend, sym_key)
        })
        .collect();
    norm_relocs.sort_unstable();
    for (offset, kind, addend, sym_key) in norm_relocs {
        h.update(&offset.to_le_bytes());
        h.update(&kind.to_le_bytes());
        h.update(&sym_key.to_le_bytes());
        h.update(&addend.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

fn fingerprint_function(func: &DefinedFunction, options: &ObjectOptions) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"WZ_ICF_V1");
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

    #[test]
    fn fold_rodata_collapses_datarelro_referencing_folded_rodata_and_preserves_addr_sig_and_cycles() {
        use crate::model::{RelocKind, Relocation, SymbolKind, Visibility};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut module = ObjectModule::new(target);

        let mk_data = |id: u32,
                       name: &str,
                       section: SectionKind,
                       linkage: Linkage,
                       bytes: Vec<u8>,
                       relocs: Vec<Relocation>,
                       address_significant: bool| DataObject {
            symbol: SymbolDecl {
                id: ObjSymbolId(id),
                name: name.to_owned(),
                linkage,
                visibility: Visibility::Default,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            },
            section,
            bytes,
            zero_fill_len: 0,
            align: 8,
            relocs,
            address_significant,
            comdat: None,
            section_override: None,
        };

        // Two identical filename strings in Rodata (1 & 2 -> folded in pass 1).
        module.data.push(mk_data(
            1,
            "__wz_str_a",
            SectionKind::Rodata,
            Linkage::Local,
            b"src/main.rs".to_vec(),
            Vec::new(),
            false,
        ));
        module.data.push(mk_data(
            2,
            "__wz_str_b",
            SectionKind::Rodata,
            Linkage::Local,
            b"src/main.rs".to_vec(),
            Vec::new(),
            false,
        ));
        // Two identical Global non-addr-sig `panic::Location`-like DataRelRo entries (3 & 4)
        // referencing the two folded strings (1 & 2) -> must collapse into one in pass 2!
        let loc_rel = |sym: u32| {
            vec![Relocation {
                offset: 0,
                symbol: ObjSymbolId(sym),
                kind: RelocKind::Abs64,
                addend: 0,
            }]
        };
        module.data.push(mk_data(
            3,
            "__wz_loc_a",
            SectionKind::DataRelRo,
            Linkage::Local,
            vec![0; 16],
            loc_rel(1),
            false,
        ));
        module.data.push(mk_data(
            4,
            "__wz_loc_b",
            SectionKind::DataRelRo,
            Linkage::Local,
            vec![0; 16],
            loc_rel(2),
            false,
        ));
        // Two identical Global `DataRelRo` entries where both are `address_significant` (5 & 6)
        // -> must remain distinct!
        module.data.push(mk_data(
            5,
            "ADDR_SIG_VT_A",
            SectionKind::DataRelRo,
            Linkage::Global,
            vec![7; 16],
            loc_rel(1),
            true,
        ));
        module.data.push(mk_data(
            6,
            "ADDR_SIG_VT_B",
            SectionKind::DataRelRo,
            Linkage::Global,
            vec![7; 16],
            loc_rel(2),
            true,
        ));
        // One retained non-addr-sig `DataRelRo` matching `__wz_loc_a` (7) -> must NOT be removed!
        module.data.push(mk_data(
            7,
            "RETAINED_LOC",
            SectionKind::DataRelRo,
            Linkage::Local,
            vec![0; 16],
            loc_rel(1),
            false,
        ));
        module.retained_symbols.push(ObjSymbolId(7));
        // A 2-node `DataRelRo` cycle (8 <-> 9) and an identical 2-node cycle (10 <-> 11)
        // -> must be skipped safely without folding.
        module.data.push(mk_data(8, "cyc_a1", SectionKind::DataRelRo, Linkage::Local, vec![1; 8], loc_rel(9), false));
        module.data.push(mk_data(9, "cyc_a2", SectionKind::DataRelRo, Linkage::Local, vec![1; 8], loc_rel(8), false));
        module.data.push(mk_data(10, "cyc_b1", SectionKind::DataRelRo, Linkage::Local, vec![1; 8], loc_rel(11), false));
        module.data.push(mk_data(11, "cyc_b2", SectionKind::DataRelRo, Linkage::Local, vec![1; 8], loc_rel(10), false));

        // Add a function referencing folded `__wz_loc_b` (4) to verify reloc remapping.
        module.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(20),
                name: "user_fn".to_owned(),
                linkage: Linkage::Global,
                visibility: Visibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: vec![0xc0, 0x03, 0x5f, 0xd6],
            align: 4,
            relocs: vec![Relocation {
                offset: 0,
                symbol: ObjSymbolId(4),
                kind: RelocKind::Arm64Page21,
                addend: 0,
            }],
            unwind: None,
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });

        let opts = ObjectOptions {
            fold_rodata: true,
            fold_identical: false,
            ..ObjectOptions::default()
        };
        let prepared = prepare_module(&target, &module, &opts);
        let kept_ids: FxHashSet<u32> = prepared.data.iter().map(|d| d.symbol.id.0).collect();

        // Only one filename string survives (1).
        assert!(kept_ids.contains(&1));
        assert!(!kept_ids.contains(&2));
        // Non-addr-sig `loc_a` (3) and `loc_b` (4) fold onto retained `RETAINED_LOC` (7).
        assert!(kept_ids.contains(&7));
        assert!(!kept_ids.contains(&3));
        assert!(!kept_ids.contains(&4));
        assert_eq!(prepared.functions[0].relocs[0].symbol, ObjSymbolId(7));
        // Both address_significant vtables remain distinct.
        assert!(kept_ids.contains(&5));
        assert!(kept_ids.contains(&6));
        // All cyclic DataRelRo entries remain intact.
        for cyc_id in [8, 9, 10, 11] {
            assert!(kept_ids.contains(&cyc_id), "cyclic DataRelRo {cyc_id} must not be folded");
        }
    }

    #[test]
    fn fold_rodata_elf_keeps_local_separate_from_global_default_preemptible() {
        use crate::model::{RelocKind, Relocation, SymbolKind, Visibility};

        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut module = ObjectModule::new(target);

        let mk_data = |id: u32,
                       name: &str,
                       linkage: Linkage,
                       visibility: Visibility,
                       bytes: Vec<u8>,
                       address_significant: bool| DataObject {
            symbol: SymbolDecl {
                id: ObjSymbolId(id),
                name: name.to_owned(),
                linkage,
                visibility,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            },
            section: SectionKind::Rodata,
            bytes,
            zero_fill_len: 0,
            align: 8,
            relocs: Vec::new(),
            address_significant,
            comdat: None,
            section_override: None,
        };

        let payload = b"shared-elf-rodata-payload".to_vec();
        // Global + Default static sorts first alphabetically; must NOT absorb Local rodata on ELF.
        module.data.push(mk_data(
            1,
            "aaa_global_default_static",
            Linkage::Global,
            Visibility::Default,
            payload.clone(),
            false,
        ));
        module.data.push(mk_data(
            2,
            "local_ro_a",
            Linkage::Local,
            Visibility::Default,
            payload.clone(),
            false,
        ));
        module.data.push(mk_data(
            3,
            "local_ro_b",
            Linkage::Local,
            Visibility::Default,
            payload,
            false,
        ));

        // Function with a local PC-relative relocation to `local_ro_b` (3).
        module.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(10),
                name: "reader".to_owned(),
                linkage: Linkage::Global,
                visibility: Visibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: vec![0x48, 0x8d, 0x05, 0, 0, 0, 0, 0xc3],
            align: 4,
            relocs: vec![Relocation {
                offset: 3,
                symbol: ObjSymbolId(3),
                kind: RelocKind::PcRel32,
                addend: 0,
            }],
            unwind: None,
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });

        let opts = ObjectOptions {
            fold_rodata: true,
            fold_identical: false,
            ..ObjectOptions::default()
        };
        let prepared = prepare_module(&target, &module, &opts);
        let kept_ids: FxHashSet<u32> = prepared.data.iter().map(|d| d.symbol.id.0).collect();

        // Global + Default static stays untouched and separate from Local rodata.
        assert!(kept_ids.contains(&1));
        assert!(kept_ids.contains(&2));
        // The two Local rodata objects still fold with each other (`local_ro_b -> local_ro_a`).
        assert!(!kept_ids.contains(&3));
        assert_eq!(
            prepared.functions[0].relocs[0].symbol,
            ObjSymbolId(2),
            "ELF local PC-relative reloc must stay on local_ro_a, never preemptible Global+Default"
        );
    }

    #[test]
    fn fold_rodata_merges_across_alignments_and_upgrades_to_max_align() {
        use crate::model::{RelocKind, Relocation, SymbolKind, Visibility};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut module = ObjectModule::new(target);

        let payload = b"cross-align-payload-0123".to_vec();
        module.data.push(DataObject {
            symbol: SymbolDecl {
                id: ObjSymbolId(1),
                name: "__wz_rodata_a04".to_owned(),
                linkage: Linkage::Local,
                visibility: Visibility::Default,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            },
            section: SectionKind::Rodata,
            bytes: payload.clone(),
            zero_fill_len: 0,
            align: 4,
            relocs: Vec::new(),
            address_significant: false,
            comdat: None,
            section_override: None,
        });
        module.data.push(DataObject {
            symbol: SymbolDecl {
                id: ObjSymbolId(2),
                name: "__wz_rodata_a16".to_owned(),
                linkage: Linkage::Local,
                visibility: Visibility::Default,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            },
            section: SectionKind::Rodata,
            bytes: payload,
            zero_fill_len: 0,
            align: 16,
            relocs: Vec::new(),
            address_significant: false,
            comdat: None,
            section_override: None,
        });
        module.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(10),
                name: "reader".to_owned(),
                linkage: Linkage::Global,
                visibility: Visibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: vec![0xc0, 0x03, 0x5f, 0xd6],
            align: 4,
            relocs: vec![Relocation {
                offset: 0,
                symbol: ObjSymbolId(2),
                kind: RelocKind::Arm64Page21,
                addend: 0,
            }],
            unwind: None,
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });

        let opts = ObjectOptions {
            fold_rodata: true,
            fold_identical: false,
            ..ObjectOptions::default()
        };
        let prepared = prepare_module(&target, &module, &opts);
        assert_eq!(prepared.data.len(), 1);
        assert_eq!(prepared.data[0].symbol.id, ObjSymbolId(1));
        assert_eq!(prepared.data[0].align, 16);
        assert_eq!(prepared.functions[0].relocs[0].symbol, ObjSymbolId(1));
    }

    #[test]
    fn fold_identical_merges_cold_and_warm_functions_keeping_warm() {
        use crate::model::{RelocKind, Relocation, SymbolKind, Visibility};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut module = ObjectModule::new(target);

        let body = vec![0x00, 0x00, 0x80, 0xd2, 0xc0, 0x03, 0x5f, 0xd6];
        let mk_fn = |id: u32, name: &str, linkage: Linkage, cold: bool, bytes: Vec<u8>| {
            DefinedFunction {
                symbol: SymbolDecl {
                    id: ObjSymbolId(id),
                    name: name.to_owned(),
                    linkage,
                    visibility: Visibility::Default,
                    kind: SymbolKind::Function,
                    weak_import: false,
                    verbatim_name: false,
                },
                bytes,
                align: 4,
                relocs: Vec::new(),
                unwind: None,
                cold,
                address_significant: false,
                comdat: None,
                section_override: None,
                line_entries: Vec::new(),
                local_vars: Vec::new(),
            }
        };

        // Global cold survivor absorbs Local warm duplicate -> survivor must become non-cold
        // and be sorted into the warm text section ahead of genuinely cold functions.
        module
            .functions
            .push(mk_fn(1, "aaa_cold_global", Linkage::Global, true, body.clone()));
        module
            .functions
            .push(mk_fn(2, "zzz_warm_local", Linkage::Local, false, body));
        module.functions.push(mk_fn(
            3,
            "still_cold",
            Linkage::Global,
            true,
            vec![0x20, 0x00, 0x80, 0xd2, 0xc0, 0x03, 0x5f, 0xd6],
        ));
        module.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(4),
                name: "caller".to_owned(),
                linkage: Linkage::Global,
                visibility: Visibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: vec![0x00, 0x00, 0x00, 0x94],
            align: 4,
            relocs: vec![Relocation {
                offset: 0,
                symbol: ObjSymbolId(2),
                kind: RelocKind::Arm64Branch26,
                addend: 0,
            }],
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
            fold_identical: true,
            cold_section_split: true,
            ..ObjectOptions::default()
        };
        let prepared = prepare_module(&target, &module, &opts);
        let survivor = prepared
            .functions
            .iter()
            .find(|f| f.symbol.id == ObjSymbolId(1))
            .expect("global survivor must remain");
        assert!(!survivor.cold, "merging a warm copy must clear cold on survivor");
        assert!(prepared.functions.iter().all(|f| f.symbol.id != ObjSymbolId(2)));
        let caller = prepared
            .functions
            .iter()
            .find(|f| f.symbol.id == ObjSymbolId(4))
            .unwrap();
        assert_eq!(caller.relocs[0].symbol, ObjSymbolId(1));
        assert_eq!(
            prepared.functions.last().unwrap().symbol.id,
            ObjSymbolId(3),
            "genuinely cold function must remain sorted after warm functions"
        );
    }

    #[test]
    fn fold_rodata_at_o0_folds_two_hop_datarelro_chain() {
        use crate::model::{RelocKind, Relocation, SymbolKind, Visibility};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut module = ObjectModule::new(target);

        let mk_relro = |id: u32, name: &str, target_sym: ObjSymbolId| DataObject {
            symbol: SymbolDecl {
                id: ObjSymbolId(id),
                name: name.to_owned(),
                linkage: Linkage::Local,
                visibility: Visibility::Default,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            },
            section: SectionKind::DataRelRo,
            bytes: vec![0u8; 8],
            zero_fill_len: 0,
            align: 8,
            relocs: vec![Relocation {
                offset: 0,
                symbol: target_sym,
                kind: RelocKind::Abs64,
                addend: 0,
            }],
            address_significant: false,
            comdat: None,
            section_override: None,
        };

        // Shared leaf payload in Rodata.
        module.data.push(DataObject {
            symbol: SymbolDecl {
                id: ObjSymbolId(1),
                name: "leaf_str".to_owned(),
                linkage: Linkage::Local,
                visibility: Visibility::Default,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            },
            section: SectionKind::Rodata,
            bytes: b"file.rs".to_vec(),
            zero_fill_len: 0,
            align: 1,
            relocs: Vec::new(),
            address_significant: false,
            comdat: None,
            section_override: None,
        });
        // Hop 1 (sorted after Hop 2 so a single DataRelRo round cannot fold Hop 2!):
        // `hop1_a` (2) and `hop1_b` (3) both reference `leaf_str` (1).
        // `hop2_a` (4) references `hop1_a` (2); `hop2_b` (5) references `hop1_b` (3).
        module.data.push(mk_relro(4, "aaa_hop2_a", ObjSymbolId(2)));
        module.data.push(mk_relro(5, "aaa_hop2_b", ObjSymbolId(3)));
        module.data.push(mk_relro(2, "zzz_hop1_a", ObjSymbolId(1)));
        module.data.push(mk_relro(3, "zzz_hop1_b", ObjSymbolId(1)));
        module.functions.push(DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(6),
                name: "caller".to_owned(),
                linkage: Linkage::Global,
                visibility: Visibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: vec![0xc0, 0x03, 0x5f, 0xd6],
            align: 4,
            relocs: vec![Relocation {
                offset: 0,
                symbol: ObjSymbolId(5),
                kind: RelocKind::Arm64Page21,
                addend: 0,
            }],
            unwind: None,
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        });

        let opts = ObjectOptions {
            fold_rodata: true,
            fold_identical: false,
            ..ObjectOptions::default()
        };
        let prepared = prepare_module(&target, &module, &opts);
        let kept: FxHashSet<u32> = prepared.data.iter().map(|d| d.symbol.id.0).collect();
        // Hop 1 collapses to one entry (`2` or `3`), and Hop 2 collapses in round 2 (`4` or `5`).
        assert_eq!(
            usize::from(kept.contains(&2)) + usize::from(kept.contains(&3)),
            1,
            "hop 1 DataRelRo pair must fold"
        );
        assert_eq!(
            usize::from(kept.contains(&4)) + usize::from(kept.contains(&5)),
            1,
            "hop 2 DataRelRo pair must fold within 2 rounds at -O0"
        );
        assert!(kept.contains(&prepared.functions[0].relocs[0].symbol.0));
    }

    #[test]
    fn fold_rodata_without_fold_relro_folds_rodata_and_skips_datarelro_scc() {
        use crate::model::{RelocKind, Relocation, SymbolKind, Visibility};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut module = ObjectModule::new(target);

        let mk_ro = |id: u32, name: &str| DataObject {
            symbol: SymbolDecl {
                id: ObjSymbolId(id),
                name: name.to_owned(),
                linkage: Linkage::Local,
                visibility: Visibility::Default,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            },
            section: SectionKind::Rodata,
            bytes: b"dup-rodata".to_vec(),
            zero_fill_len: 0,
            align: 1,
            relocs: Vec::new(),
            address_significant: false,
            comdat: None,
            section_override: None,
        };
        let mk_relro = |id: u32, name: &str, target_sym: ObjSymbolId| DataObject {
            symbol: SymbolDecl {
                id: ObjSymbolId(id),
                name: name.to_owned(),
                linkage: Linkage::Local,
                visibility: Visibility::Default,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            },
            section: SectionKind::DataRelRo,
            bytes: vec![0u8; 8],
            zero_fill_len: 0,
            align: 8,
            relocs: vec![Relocation {
                offset: 0,
                symbol: target_sym,
                kind: RelocKind::Abs64,
                addend: 0,
            }],
            address_significant: false,
            comdat: None,
            section_override: None,
        };
        module.data.push(mk_ro(1, "ro_a"));
        module.data.push(mk_ro(2, "ro_b"));
        module.data.push(mk_relro(3, "relro_a", ObjSymbolId(1)));
        module.data.push(mk_relro(4, "relro_b", ObjSymbolId(2)));

        let opts = ObjectOptions {
            fold_rodata: true,
            fold_relro: false,
            fold_identical: false,
            ..ObjectOptions::default()
        };
        let prepared = prepare_module(&target, &module, &opts);
        let kept: FxHashSet<u32> = prepared.data.iter().map(|d| d.symbol.id.0).collect();
        // Plain `Rodata` still folds.
        assert_eq!(
            usize::from(kept.contains(&1)) + usize::from(kept.contains(&2)),
            1,
            "plain Rodata must still fold when fold_relro is false"
        );
        // `DataRelRo` folding (and Tarjan SCC) is skipped completely.
        assert!(kept.contains(&3) && kept.contains(&4));

        // When `< 2` foldable `Rodata` entries exist and `fold_relro` is false,
        // `prepared.data` borrows `module.data` without cloning.
        let mut sorted_only = ObjectModule::new(target);
        sorted_only.data.push(mk_relro(3, "relro_a", ObjSymbolId(1)));
        sorted_only.data.push(mk_relro(4, "relro_b", ObjSymbolId(1)));
        let borrowed = prepare_module(&target, &sorted_only, &opts);
        assert!(matches!(borrowed.data, Cow::Borrowed(_)));
    }

    #[test]
    fn fold_rodata_and_icf_borrow_without_cloning_when_nothing_matches() {
        use crate::model::{SymbolKind, Visibility};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut module = ObjectModule::new(target);
        let mk_ro = |id: u32, name: &str, bytes: &[u8]| DataObject {
            symbol: SymbolDecl {
                id: ObjSymbolId(id),
                name: name.to_owned(),
                linkage: Linkage::Local,
                visibility: Visibility::Default,
                kind: SymbolKind::Data,
                weak_import: false,
                verbatim_name: false,
            },
            section: SectionKind::Rodata,
            bytes: bytes.to_vec(),
            zero_fill_len: 0,
            align: 1,
            relocs: Vec::new(),
            address_significant: false,
            comdat: None,
            section_override: None,
        };
        // Same length + different bytes AND different lengths: both fail to fold,
        // and neither should force a clone of `module.data`.
        module.data.push(mk_ro(1, "ro_a", b"aaaa"));
        module.data.push(mk_ro(2, "ro_b", b"bbbb"));
        module.data.push(mk_ro(3, "ro_c", b"longer-unique"));

        let mk_fn = |id: u32, name: &str, bytes: &[u8]| DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(id),
                name: name.to_owned(),
                linkage: Linkage::Local,
                visibility: Visibility::Default,
                kind: SymbolKind::Function,
                weak_import: false,
                verbatim_name: false,
            },
            bytes: bytes.to_vec(),
            align: 4,
            relocs: Vec::new(),
            unwind: None,
            cold: false,
            address_significant: false,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        };
        module
            .functions
            .push(mk_fn(10, "fn_a", &[0x00, 0x00, 0x80, 0xd2, 0xc0, 0x03, 0x5f, 0xd6]));
        module
            .functions
            .push(mk_fn(11, "fn_b", &[0x20, 0x00, 0x80, 0xd2, 0xc0, 0x03, 0x5f, 0xd6]));

        // `-O0` config: fold_rodata=true, fold_relro=false, fold_identical=false
        let o0_opts = ObjectOptions {
            fold_rodata: true,
            fold_relro: false,
            fold_identical: false,
            ..ObjectOptions::default()
        };
        let o0 = prepare_module(&target, &module, &o0_opts);
        assert!(matches!(o0.data, Cow::Borrowed(_)));
        assert!(matches!(o0.functions, Cow::Borrowed(_)));
        assert!(matches!(o0.data_aliases, Cow::Borrowed(_)));
        assert_eq!(o0.data.as_ptr(), module.data.as_ptr());
        assert_eq!(o0.functions.as_ptr(), module.functions.as_ptr());

        // Full folding enabled, still zero matches -> zero clones.
        let full_opts = ObjectOptions {
            fold_rodata: true,
            fold_relro: true,
            fold_identical: true,
            ..ObjectOptions::default()
        };
        let full = prepare_module(&target, &module, &full_opts);
        assert!(matches!(full.data, Cow::Borrowed(_)));
        assert!(matches!(full.functions, Cow::Borrowed(_)));
        assert_eq!(full.data.as_ptr(), module.data.as_ptr());
        assert_eq!(full.functions.as_ptr(), module.functions.as_ptr());

        // Even when two local functions DO fold via ICF, `module.data` remains
        // borrowed when no data object references a folded function.
        module
            .functions
            .push(mk_fn(12, "fn_c", &[0x00, 0x00, 0x80, 0xd2, 0xc0, 0x03, 0x5f, 0xd6]));
        let icf = prepare_module(&target, &module, &full_opts);
        assert!(matches!(icf.functions, Cow::Owned(_)));
        assert_eq!(icf.functions.len(), 2);
        assert!(matches!(icf.data, Cow::Borrowed(_)));
        assert_eq!(icf.data.as_ptr(), module.data.as_ptr());
    }

    #[test]
    fn prepare_module_borrows_unsorted_functions_when_only_fold_rodata_is_enabled() {
        use crate::model::{LineEntry, SymbolKind, Visibility};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mk_fn = |id: u32, name: &str, line_entries: Vec<LineEntry>| DefinedFunction {
            symbol: SymbolDecl {
                id: ObjSymbolId(id),
                name: name.to_owned(),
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
            line_entries,
            local_vars: Vec::new(),
        };
        let mut module = ObjectModule::new(target);
        module.functions.push(mk_fn(1, "zeta_fn", Vec::new()));
        module.functions.push(mk_fn(2, "alpha_fn", Vec::new()));

        let opts = ObjectOptions {
            fold_rodata: true,
            fold_relro: false,
            fold_identical: false,
            ..ObjectOptions::default()
        };
        let prepared = prepare_module(&target, &module, &opts);
        assert!(matches!(prepared.functions, Cow::Borrowed(_)));
        assert_eq!(prepared.functions.as_ptr(), module.functions.as_ptr());

        // Unsorted per-function line entries still trigger canonicalization.
        let mut unsorted_lines = ObjectModule::new(target);
        unsorted_lines.functions.push(mk_fn(
            1,
            "zeta_fn",
            vec![
                LineEntry { code_offset: 4, file_id: 0, line: 2, column: 1, is_stmt: true },
                LineEntry { code_offset: 0, file_id: 0, line: 1, column: 1, is_stmt: true },
            ],
        ));
        unsorted_lines.functions.push(mk_fn(2, "alpha_fn", Vec::new()));
        let prepared_lines = prepare_module(&target, &unsorted_lines, &opts);
        assert!(matches!(prepared_lines.functions, Cow::Owned(_)));
        assert_eq!(prepared_lines.functions[0].symbol.name, "alpha_fn");
        assert_eq!(prepared_lines.functions[1].line_entries[0].code_offset, 0);
    }
}
