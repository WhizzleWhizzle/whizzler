#[allow(unused_imports)]
use std::collections::{HashMap, HashSet, VecDeque};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicUsize, Ordering};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex};

#[allow(unused_imports)]
use rustc_hash::{FxHashMap, FxHashSet};
#[allow(unused_imports)]
use wz_ir::{
    AbiExt, AsmOperandKind, BlockId, CallTarget, ConstData, DataId, DataObject, DataReloc,
    DataSection, EhAux, EhClause, ExternFunc, FuncAlias, FuncEntry, FuncId, Function,
    FunctionMeta, GlobalRef, InstFlags, Linkage, Module, Opcode, ParamKind, RegionKind, Signature,
    TypeId, ValueId, Visibility,
};
#[allow(unused_imports)]
use wz_target::{CallingConv, CpuFeatures, OptLevel};

#[allow(unused_imports)]
use crate::pre_lto::{ModuleSymbolSummary, WzModuleMeta};
#[allow(unused_imports)]
use super::*;

/// Merges multiple `wz_ir::Module`s into a single FatLTO module, resolving
/// cross-module function & data references, deduplicating external declarations,
/// and internalizing non-exported definitions.
pub fn merge_ir_modules(
    modules: &[Module],
    exported_symbols: &HashSet<String>,
) -> Result<Module, String> {
    let empty = FxHashSet::default();
    let pairs: Vec<(&Module, &FxHashSet<DataId>)> = modules.iter().map(|m| (m, &empty)).collect();
    merge_ir_modules_with_externs(&pairs, exported_symbols).map(|(m, _)| m)
}

/// Merges multiple `(Module, extern_data)` pairs into a single FatLTO module while
/// preserving truly external static data declarations (`extern_data`).
pub fn merge_ir_modules_with_externs(
    modules: &[(&Module, &FxHashSet<DataId>)],
    exported_symbols: &HashSet<String>,
) -> Result<(Module, FxHashSet<DataId>), String> {
    let Some((first, _)) = modules.first() else {
        return Err("cannot merge empty list of wz-ir modules".to_string());
    };
    let mut merged = Module::new(first.target);
    let mut merged_extern_data: FxHashSet<DataId> = FxHashSet::default();

    // Maps merged symbol names -> assigned merged FuncId / DataId.
    let mut merged_funcs_by_name: HashMap<String, FuncId> = HashMap::new();
    let mut merged_data_by_name: HashMap<String, DataId> = HashMap::new();

    // Pass 1: Collect all defined functions and data objects across all modules first
    // so cross-module references bind directly to definitions.
    // First disambiguate any colliding `Internal`/`Private` names so distinct private
    // symbols from sibling crates/CGUs never silently overwrite each other.
    let mut disambig: Vec<LtoInputModule> = modules
        .iter()
        .enumerate()
        .map(|(idx, (m, ext))| LtoInputModule {
            crate_name: format!("m{idx}"),
            is_local: false,
            ir: (*m).clone(),
            meta: WzModuleMeta::with_extern_data(format!("m{idx}"), (*ext).clone()),
        })
        .collect();
    disambiguate_internal_symbols(&mut disambig);
    let owned_refs: Vec<(&Module, &FxHashSet<DataId>)> = disambig
        .iter()
        .map(|im| (&im.ir, &im.meta.extern_data))
        .collect();
    let modules = owned_refs.as_slice();

    let mut func_remaps: Vec<Vec<FuncId>> = Vec::with_capacity(modules.len());
    let mut data_remaps: Vec<Vec<DataId>> = Vec::with_capacity(modules.len());

    // Pre-allocate defined functions and data slots.
    let mut defined_func_sources: HashMap<String, (usize, usize)> = HashMap::new();
    // Value is `(module_idx, data_idx, is_extern)`.
    let mut defined_data_sources: HashMap<String, (usize, usize, bool)> = HashMap::new();

    for (m_idx, (m, m_externs)) in modules.iter().enumerate() {
        for (fi, f) in m.functions.iter().enumerate() {
            // Keep first definition for duplicate linkonce/weak/internal symbols.
            defined_func_sources
                .entry(f.name.clone())
                .or_insert((m_idx, fi));
        }
        for (di, d) in m.data_objects.iter().enumerate() {
            let did = DataId::from_usize(di);
            let is_ext =
                m_externs.contains(&did) || d.linkage == Linkage::AvailableExternally;
            match defined_data_sources.get(&d.name) {
                None => {
                    defined_data_sources.insert(d.name.clone(), (m_idx, di, is_ext));
                }
                Some(&(_, _, prev_is_ext)) => {
                    if !is_ext && (prev_is_ext || !d.bytes.is_empty()) {
                        defined_data_sources.insert(d.name.clone(), (m_idx, di, is_ext));
                    }
                }
            }
        }
        merged.global_asm.extend(m.global_asm.iter().cloned());
    }

    // Reserve merged FuncIds for all defined functions in deterministic module order.
    for (m_idx, (m, _)) in modules.iter().enumerate() {
        for (fi, f) in m.functions.iter().enumerate() {
            if defined_func_sources.get(&f.name) == Some(&(m_idx, fi)) {
                let new_id =
                    merged.define_function(f.name.clone(), f.sig.clone(), Some(f.meta.clone()));
                merged_funcs_by_name.insert(f.name.clone(), new_id);
            }
        }
    }

    // Collect deduplicated function aliases (e.g., from pre-late bisimulation ICF) whose
    // targets are defined functions and whose names do not collide with any defined function.
    // Registering each alias name -> merged target FuncId before Pass 2 ensures external
    // declarations in sibling modules resolve directly to the canonical definition without
    // creating colliding extern declarations.
    let mut alias_sources: HashMap<String, (usize, usize)> = HashMap::new();
    for (m_idx, (m, _)) in modules.iter().enumerate() {
        for (ai, alias) in m.aliases.iter().enumerate() {
            if defined_func_sources.contains_key(&alias.name)
                || alias_sources.contains_key(&alias.name)
            {
                continue;
            }
            if let Some(target_fn) = m.defined_func(alias.target)
                && let Some(&merged_target) = merged_funcs_by_name.get(&target_fn.name)
            {
                alias_sources.insert(alias.name.clone(), (m_idx, ai));
                merged_funcs_by_name.insert(alias.name.clone(), merged_target);
            }
        }
    }

    // Reserve merged DataIds for all data objects in deterministic module order.
    for (m_idx, (m, _)) in modules.iter().enumerate() {
        for (di, d) in m.data_objects.iter().enumerate() {
            if let Some(&(src_m, src_d, is_ext)) = defined_data_sources.get(&d.name)
                && (src_m, src_d) == (m_idx, di)
            {
                let new_id = DataId::from_usize(merged.data_objects.len());
                let mut cloned = d.clone();
                cloned.id = new_id;
                cloned.relocs.clear();
                merged.data_objects.push(cloned);
                if is_ext {
                    merged_extern_data.insert(new_id);
                }
                merged_data_by_name.insert(d.name.clone(), new_id);
            }
        }
    }

    // Pass 2: Build per-module FuncId and DataId remap tables, adding any truly
    // external function declarations not satisfied by any module in the merge.
    for (m, _) in modules {
        let mut f_map = Vec::with_capacity(m.func_index.len());
        for entry in &m.func_index {
            let name = match *entry {
                FuncEntry::Defined(fi) => &m.functions[fi as usize].name,
                FuncEntry::Extern(ei) => &m.extern_funcs[ei as usize].name,
            };
            let target_id = if let Some(&existing) = merged_funcs_by_name.get(name) {
                if let FuncEntry::Extern(src_ei) = *entry
                    && let Some(ref src_mod) = m.extern_funcs[src_ei as usize].import_module
                    && let Some(FuncEntry::Extern(dst_ei)) =
                        merged.func_index.get(existing.index()).copied()
                    && merged.extern_funcs[dst_ei as usize].import_module.is_none()
                {
                    merged.extern_funcs[dst_ei as usize].import_module = Some(src_mod.clone());
                }
                existing
            } else {
                let ext = match *entry {
                    FuncEntry::Extern(ei) => &m.extern_funcs[ei as usize],
                    FuncEntry::Defined(_) => unreachable!(),
                };
                let new_id = merged.declare_extern_func(ext.name.clone(), ext.sig.clone());
                if let FuncEntry::Extern(new_ei) = merged.func_index[new_id.index()] {
                    merged.extern_funcs[new_ei as usize].linkage = ext.linkage;
                    merged.extern_funcs[new_ei as usize].visibility = ext.visibility;
                    merged.extern_funcs[new_ei as usize].import_module = ext.import_module.clone();
                }
                merged_funcs_by_name.insert(ext.name.clone(), new_id);
                new_id
            };
            f_map.push(target_id);
        }
        func_remaps.push(f_map);

        let mut d_map = Vec::with_capacity(m.data_objects.len());
        for d in &m.data_objects {
            let target_id = *merged_data_by_name
                .get(&d.name)
                .expect("every data object registered in pass 1");
            d_map.push(target_id);
        }
        data_remaps.push(d_map);
    }

    // Pass 3: Populate remapped DataObject relocations and Function bodies.
    for (m_idx, (m, _)) in modules.iter().enumerate() {
        let f_map = &func_remaps[m_idx];
        let d_map = &data_remaps[m_idx];

        for (di, d) in m.data_objects.iter().enumerate() {
            if let Some(&(src_m, src_d, _)) = defined_data_sources.get(&d.name)
                && (src_m, src_d) == (m_idx, di)
            {
                let target_id = d_map[di];
                let dst_obj: &mut DataObject = &mut merged.data_objects[target_id.index()];
                dst_obj.relocs = d
                    .relocs
                    .iter()
                    .map(|r| DataReloc {
                        offset: r.offset,
                        target: remap_global_ref(r.target, f_map, d_map),
                        addend: r.addend,
                        kind: r.kind,
                    })
                    .collect();
            }
        }

        for (fi, f) in m.functions.iter().enumerate() {
            if defined_func_sources.get(&f.name) != Some(&(m_idx, fi)) {
                continue;
            }
            let target_fid = merged_funcs_by_name[&f.name];
            let mut remapped = f.clone();
            remapped.id = target_fid;
            remapped.compact_aux_tables();
            remap_function_globals(&mut remapped, f_map, d_map);

            // Internalize non-exported definitions when an export set is provided.
            if !exported_symbols.is_empty()
                && !exported_symbols.contains(&remapped.name)
                && matches!(
                    remapped.meta.linkage,
                    Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
                )
            {
                remapped.meta.linkage = Linkage::Internal;
            }

            let dst = merged
                .defined_func_mut(target_fid)
                .expect("merged defined function exists");
            *dst = remapped;
        }

        for (ai, alias) in m.aliases.iter().enumerate() {
            if alias_sources.get(&alias.name) != Some(&(m_idx, ai)) {
                continue;
            }
            let target_fid = f_map[alias.target.index()];
            let mut linkage = alias.linkage;
            if !exported_symbols.is_empty()
                && !exported_symbols.contains(&alias.name)
                && matches!(
                    linkage,
                    Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
                )
            {
                linkage = Linkage::Internal;
            }
            merged.aliases.push(FuncAlias {
                name: alias.name.clone(),
                target: target_fid,
                linkage,
                visibility: alias.visibility,
            });
        }
    }

    Ok((merged, merged_extern_data))
}

/// Applies ThinLTO internalization to a single module given the exported symbol set.
pub fn internalize_thin_module(ir: &mut Module, exported_symbols: &HashSet<String>) {
    internalize_thin_module_with_keep(ir, exported_symbols, &HashSet::new());
}

/// Applies ThinLTO internalization while preserving both `exported_symbols` and any
/// `keep_external` symbols referenced by sibling CGU imports.
pub fn internalize_thin_module_with_keep(
    ir: &mut Module,
    exported_symbols: &HashSet<String>,
    keep_external: &HashSet<String>,
) {
    // Always re-internalize speculatively promoted `__wzs_ti_*` data objects that were
    // not actually referenced by any sibling CGU import (even when `exported_symbols` is
    // empty, since `__wzs_ti_*` symbols originated as module-private statics).
    for data in &mut ir.data_objects {
        if data.linkage == Linkage::External
            && data.name.starts_with(THIN_PROMOTED_DATA_PREFIX)
            && !exported_symbols.contains(&data.name)
            && !keep_external.contains(&data.name)
        {
            data.linkage = Linkage::Internal;
        }
    }
    for func in &mut ir.functions {
        if func.meta.linkage == Linkage::External
            && func.name.contains(THIN_PROMOTED_DATA_PREFIX)
            && !exported_symbols.contains(&func.name)
            && !keep_external.contains(&func.name)
        {
            func.meta.linkage = Linkage::Internal;
        }
    }
    if exported_symbols.is_empty() {
        return;
    }
    for func in &mut ir.functions {
        if !exported_symbols.contains(&func.name)
            && !keep_external.contains(&func.name)
            && matches!(func.meta.linkage, Linkage::LinkOnceOdr | Linkage::WeakOdr)
        {
            func.meta.linkage = Linkage::Internal;
        }
    }
    for alias in &mut ir.aliases {
        if !exported_symbols.contains(&alias.name)
            && !keep_external.contains(&alias.name)
            && matches!(alias.linkage, Linkage::LinkOnceOdr | Linkage::WeakOdr)
        {
            alias.linkage = Linkage::Internal;
        }
    }
}

/// Marks non-exported `External`, `WeakOdr`, and `LinkOnceOdr` defined symbols in a final
/// pure-executable LTO output as [`Visibility::Hidden`] (`N_PEXT` on Mach-O, `STV_HIDDEN` on
/// ELF, ignored on COFF).
///
/// Symbols keep their original linkage (`Global`/`Weak`) so the static linker still resolves
/// cross-object references from native archive members (e.g. pre-compiled `libstd` objects or
/// `compiler_builtins`), while keeping internal Rust-mangled symbols out of the Mach-O
/// `LC_DYLD_EXPORTS_TRIE` and ELF `.dynsym`.
///
/// Callers MUST invoke this **only** for `pure_exe` builds (never `dylib`/`cdylib`/`proc-macro`/
/// `rlib`/`staticlib`) and pass `public_exports` containing entry points, runtime/EH/allocator
/// symbols, and explicit C-ABI exports.
pub fn hide_non_exported_exe_symbols(
    ir: &mut Module,
    meta: &mut WzModuleMeta,
    public_exports: &HashSet<String>,
) -> usize {
    let mut exp_exports = public_exports.clone();
    expand_root_name_variants(&mut exp_exports);
    let mut used: FxHashSet<&str> = FxHashSet::default();
    for sym in &meta.used_symbols {
        used.extend(root_name_variants(sym));
    }
    let keep_default = |name: &str| {
        root_name_variants(name).any(|v| used.contains(v) || exp_exports.contains(v))
    };
    let hideable =
        |linkage: Linkage| matches!(linkage, Linkage::External | Linkage::WeakOdr | Linkage::LinkOnceOdr);

    let mut hidden_count = 0usize;
    for func in &mut ir.functions {
        if hideable(func.meta.linkage)
            && func.meta.visibility != Visibility::Hidden
            && !keep_default(&func.name)
            && !meta.dllexport_funcs.contains(&func.id)
            && !meta
                .fn_link_sections
                .get(&func.id)
                .is_some_and(|s| is_root_link_section(s))
        {
            func.meta.visibility = Visibility::Hidden;
            hidden_count += 1;
        }
    }
    for alias in &mut ir.aliases {
        if hideable(alias.linkage)
            && alias.visibility != Visibility::Hidden
            && !keep_default(&alias.name)
            && !meta.dllexport_func_aliases.contains(&alias.name)
        {
            alias.visibility = Visibility::Hidden;
            hidden_count += 1;
        }
    }
    let mut data_alias_indices: FxHashMap<DataId, usize> = FxHashMap::default();
    for (idx, &(aid, _, _, _)) in meta.data_aliases.iter().enumerate() {
        data_alias_indices.insert(aid, idx);
    }
    for (di, d) in ir.data_objects.iter_mut().enumerate() {
        let did = DataId::from_usize(di);
        if let Some(&a_idx) = data_alias_indices.get(&did) {
            let alias_link = meta.data_aliases[a_idx].2;
            let alias_vis = meta.data_aliases[a_idx].3;
            if hideable(alias_link)
                && alias_vis != Visibility::Hidden
                && !keep_default(&d.name)
                && !meta.dllexport_data.contains(&did)
            {
                meta.data_aliases[a_idx].3 = Visibility::Hidden;
                hidden_count += 1;
            }
            continue;
        }
        if meta.extern_data.contains(&did) {
            continue;
        }
        if hideable(d.linkage)
            && d.visibility != Visibility::Hidden
            && !keep_default(&d.name)
            && !meta.dllexport_data.contains(&did)
            && !meta
                .data_link_sections
                .get(&did)
                .is_some_and(|s| is_root_link_section(s))
        {
            d.visibility = Visibility::Hidden;
            hidden_count += 1;
        }
    }
    hidden_count
}

/// Applies cross-partition ThinLTO internalization to both functions and data objects,
/// internalizing `External`, `LinkOnceOdr`, and `WeakOdr` items that are neither rooted,
/// nor referenced by any sibling partition, nor marked `keep_external`.
pub fn internalize_partition_module(
    ir: &mut Module,
    meta: &WzModuleMeta,
    exported_symbols: &HashSet<String>,
    keep_external: &HashSet<String>,
    cross_partition_refs: &HashSet<String>,
) {
    let mut exp_exports = exported_symbols.clone();
    expand_root_name_variants(&mut exp_exports);
    let used: HashSet<&str> = meta.used_symbols.iter().map(String::as_str).collect();
    let keep = |name: &str| {
        used.contains(name)
            || keep_external.contains(name)
            || cross_partition_refs.contains(name)
            || exp_exports.contains(name)
    };
    let alias_ids: FxHashSet<DataId> = meta.data_aliases.iter().map(|&(aid, _, _, _)| aid).collect();
    for func in &mut ir.functions {
        if !keep(&func.name)
            && !meta.dllexport_funcs.contains(&func.id)
            && !meta
                .fn_link_sections
                .get(&func.id)
                .is_some_and(|s| is_root_link_section(s))
            && matches!(
                func.meta.linkage,
                Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
            )
        {
            func.meta.linkage = Linkage::Internal;
        }
    }
    for alias in &mut ir.aliases {
        if !keep(&alias.name)
            && !meta.dllexport_func_aliases.contains(&alias.name)
            && matches!(
                alias.linkage,
                Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
            )
        {
            alias.linkage = Linkage::Internal;
        }
    }
    for (di, d) in ir.data_objects.iter_mut().enumerate() {
        let did = DataId::from_usize(di);
        if meta.extern_data.contains(&did) && !alias_ids.contains(&did) {
            continue;
        }
        if !keep(&d.name)
            && !meta.dllexport_data.contains(&did)
            && !meta
                .data_link_sections
                .get(&did)
                .is_some_and(|s| is_root_link_section(s))
            && matches!(
                d.linkage,
                Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
            )
        {
            d.linkage = Linkage::Internal;
        }
    }
}

/// Imports planned sibling-CGU functions into `dst_ir` as `Linkage::AvailableExternally`
/// definitions so `wz-opt` can inline them across CGU boundaries; `demote_available_externally`
/// strips any remaining definitions back to extern declarations before object emission.
pub fn import_thin_functions<'a>(
    dst_ir: &mut Module,
    dst_extern_data: &mut FxHashSet<DataId>,
    dst_idx: usize,
    plan: &[(usize, String)],
    get_mod: impl Fn(usize) -> Option<(&'a Module, &'a FxHashSet<DataId>)>,
) {
    let mut empty_dst_fn = FxHashSet::default();
    let mut empty_dst_data = FxHashSet::default();
    let empty_src_fn = FxHashSet::default();
    let empty_src_data = FxHashSet::default();
    import_thin_functions_with_dll(
        dst_ir,
        dst_extern_data,
        &mut empty_dst_fn,
        &mut empty_dst_data,
        dst_idx,
        plan,
        |idx| get_mod(idx).map(|(ir, ext)| (ir, ext, &empty_src_fn, &empty_src_data)),
    );
}

/// Like [`import_thin_functions`], also propagating `dllimport` storage-class metadata
/// (`dllimport_funcs` / `dllimport_data`) from source modules onto any external function
/// or data declarations referenced by imported bodies (while dropping `dllimport` on any
/// destination extern upgraded to a local-unit `AvailableExternally` definition).
#[allow(clippy::too_many_arguments)]
pub fn import_thin_functions_with_dll<'a>(
    dst_ir: &mut Module,
    dst_extern_data: &mut FxHashSet<DataId>,
    dst_dllimport_funcs: &mut FxHashSet<FuncId>,
    dst_dllimport_data: &mut FxHashSet<DataId>,
    dst_idx: usize,
    plan: &[(usize, String)],
    get_mod: impl Fn(
        usize,
    ) -> Option<(
        &'a Module,
        &'a FxHashSet<DataId>,
        &'a FxHashSet<FuncId>,
        &'a FxHashSet<DataId>,
    )>,
) {
    if plan.is_empty() {
        return;
    }

    let mut dst_funcs_by_name: FxHashMap<String, FuncId> =
        FxHashMap::with_capacity_and_hasher(dst_ir.func_index.len(), Default::default());
    for (idx, entry) in dst_ir.func_index.iter().enumerate() {
        let name = match *entry {
            FuncEntry::Defined(fi) => &dst_ir.functions[fi as usize].name,
            FuncEntry::Extern(ei) => &dst_ir.extern_funcs[ei as usize].name,
        };
        dst_funcs_by_name.insert(name.clone(), FuncId::from_usize(idx));
    }

    let mut dst_data_by_name: FxHashMap<String, DataId> =
        FxHashMap::with_capacity_and_hasher(dst_ir.data_objects.len(), Default::default());
    for (idx, d) in dst_ir.data_objects.iter().enumerate() {
        dst_data_by_name.insert(d.name.clone(), DataId::from_usize(idx));
    }

    let mut upgraded_externs: FxHashSet<u32> = FxHashSet::default();
    let mut cloned_rodata: FxHashMap<(usize, usize), DataId> = FxHashMap::default();
    let mut cloned_funcs: FxHashMap<(usize, usize), FuncId> = FxHashMap::default();
    let mut src_fn_indices: FxHashMap<usize, FxHashMap<&'a str, usize>> = FxHashMap::default();

    for (src_idx, func_name) in plan {
        if let Some(&existing_fid) = dst_funcs_by_name.get(func_name)
            && matches!(dst_ir.func_index[existing_fid.index()], FuncEntry::Defined(_))
        {
            continue;
        }
        let Some((src_ir, src_ext_data, src_dllimport_funcs, src_dllimport_data)) =
            get_mod(*src_idx)
        else {
            continue;
        };
        let fn_index = src_fn_indices.entry(*src_idx).or_insert_with(|| {
            let mut map =
                FxHashMap::with_capacity_and_hasher(src_ir.functions.len(), Default::default());
            for (fi, f) in src_ir.functions.iter().enumerate() {
                if f.meta.linkage == Linkage::AvailableExternally {
                    continue;
                }
                map.entry(f.name.as_str()).or_insert(fi);
            }
            map
        });
        let Some(&src_fi) = fn_index.get(func_name.as_str()) else {
            continue;
        };
        let src_fn = &src_ir.functions[src_fi];

        // If `dst_ir` already declares `func_name` as extern, require exact signature match.
        let existing_extern = dst_funcs_by_name.get(func_name).copied().and_then(|fid| {
            match dst_ir.func_index[fid.index()] {
                FuncEntry::Extern(ei) => Some((fid, ei)),
                FuncEntry::Defined(_) => None,
            }
        });
        if let Some((_, ei)) = existing_extern
            && dst_ir.extern_funcs[ei as usize].sig != src_fn.sig
        {
            continue;
        }

        // Pre-allocate or reuse `target_fid` and immediately reserve its `func_index` slot
        // so helper clones/extern declarations never steal `target_fid`.
        let target_fid = match existing_extern {
            Some((fid, _)) => fid,
            None => {
                let fid = FuncId::from_usize(dst_ir.func_index.len());
                dst_ir.func_index.push(FuncEntry::Defined(u32::MAX));
                dst_funcs_by_name.insert(func_name.clone(), fid);
                fid
            }
        };

        let (direct_fids, addr_fids, ref_dids) = collect_function_global_refs(src_fn);
        let mut f_remap: HashMap<FuncId, FuncId> =
            HashMap::with_capacity(direct_fids.len() + addr_fids.len() + 1);
        f_remap.insert(src_fn.id, target_fid);
        let mut d_remap: HashMap<DataId, DataId> = HashMap::with_capacity(ref_dids.len());

        let mut ok = true;
        for sfid in addr_fids {
            if f_remap.contains_key(&sfid) {
                continue;
            }
            let Some(dfid) = resolve_global_func_ref(
                dst_ir,
                dst_dllimport_funcs,
                &mut dst_funcs_by_name,
                src_ir,
                src_dllimport_funcs,
                sfid,
            ) else {
                ok = false;
                break;
            };
            f_remap.insert(sfid, dfid);
        }
        if ok {
            for sfid in direct_fids {
                if f_remap.contains_key(&sfid) {
                    continue;
                }
                let Some(dfid) = resolve_or_clone_direct_func(
                    dst_ir,
                    dst_extern_data,
                    dst_dllimport_funcs,
                    dst_dllimport_data,
                    &mut dst_funcs_by_name,
                    &mut dst_data_by_name,
                    &mut cloned_rodata,
                    &mut cloned_funcs,
                    src_ir,
                    src_ext_data,
                    src_dllimport_funcs,
                    src_dllimport_data,
                    *src_idx,
                    dst_idx,
                    sfid,
                    0,
                ) else {
                    ok = false;
                    break;
                };
                f_remap.insert(sfid, dfid);
            }
        }
        if ok {
            for sdid in ref_dids {
                if d_remap.contains_key(&sdid) {
                    continue;
                }
                let Some(ddid) = import_or_clone_data(
                    dst_ir,
                    dst_extern_data,
                    dst_dllimport_funcs,
                    dst_dllimport_data,
                    &mut dst_funcs_by_name,
                    &mut dst_data_by_name,
                    &mut cloned_rodata,
                    src_ir,
                    src_ext_data,
                    src_dllimport_funcs,
                    src_dllimport_data,
                    *src_idx,
                    dst_idx,
                    sdid,
                    0,
                ) else {
                    ok = false;
                    break;
                };
                d_remap.insert(sdid, ddid);
            }
        }
        if !ok {
            if existing_extern.is_none()
                && matches!(dst_ir.func_index[target_fid.index()], FuncEntry::Defined(u32::MAX))
            {
                let ext_idx = dst_ir.extern_funcs.len() as u32;
                dst_ir.extern_funcs.push(wz_ir::ExternFunc {
                    id: target_fid,
                    name: src_fn.name.clone(),
                    sig: src_fn.sig.clone(),
                    linkage: Linkage::External,
                    visibility: src_fn.meta.visibility,
                    import_module: None,
                });
                dst_ir.func_index[target_fid.index()] = FuncEntry::Extern(ext_idx);
            }
            continue;
        }

        let mut remapped = src_fn.clone();
        remapped.id = target_fid;
        remapped.meta.linkage = Linkage::AvailableExternally;
        remap_function_globals_sparse(&mut remapped, &f_remap, &d_remap);

        let new_fi = dst_ir.functions.len() as u32;
        dst_ir.functions.push(remapped);
        dst_ir.func_index[target_fid.index()] = FuncEntry::Defined(new_fi);
        // Satisfied by a sibling definition inside the same LTO link unit -> never `dllimport`.
        dst_dllimport_funcs.remove(&target_fid);
        if let Some((_, old_ei)) = existing_extern {
            upgraded_externs.insert(old_ei);
        }
    }

    if !upgraded_externs.is_empty() {
        let old_externs = std::mem::take(&mut dst_ir.extern_funcs);
        let mut ei_map: Vec<Option<u32>> = vec![None; old_externs.len()];
        for (old_ei, ext) in old_externs.into_iter().enumerate() {
            if !upgraded_externs.contains(&(old_ei as u32)) {
                let new_ei = dst_ir.extern_funcs.len() as u32;
                ei_map[old_ei] = Some(new_ei);
                dst_ir.extern_funcs.push(ext);
            }
        }
        for entry in &mut dst_ir.func_index {
            if let FuncEntry::Extern(old_ei) = *entry {
                *entry = FuncEntry::Extern(
                    ei_map[old_ei as usize].expect("non-upgraded extern slot must survive"),
                );
            }
        }
    }
}

pub(super) fn resolve_global_func_ref(
    dst_ir: &mut Module,
    dst_dllimport_funcs: &mut FxHashSet<FuncId>,
    dst_funcs_by_name: &mut FxHashMap<String, FuncId>,
    src_ir: &Module,
    src_dllimport_funcs: &FxHashSet<FuncId>,
    sfid: FuncId,
) -> Option<FuncId> {
    let (sname, ssig, svis, simp, src_is_dllimport) =
        match src_ir.func_index.get(sfid.index()).copied()? {
            FuncEntry::Defined(rfi) => {
                let rf = &src_ir.functions[rfi as usize];
                if !matches!(
                    rf.meta.linkage,
                    Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
                ) {
                    return None;
                }
                (&rf.name, &rf.sig, rf.meta.visibility, None, false)
            }
            FuncEntry::Extern(rei) => {
                let ext = &src_ir.extern_funcs[rei as usize];
                (
                    &ext.name,
                    &ext.sig,
                    ext.visibility,
                    ext.import_module.as_deref(),
                    src_dllimport_funcs.contains(&sfid),
                )
            }
        };
    if let Some(&existing) = dst_funcs_by_name.get(sname) {
        if src_is_dllimport
            && matches!(dst_ir.func_index[existing.index()], FuncEntry::Extern(_))
        {
            dst_dllimport_funcs.insert(existing);
        }
        return Some(existing);
    }
    let new_fid = dst_ir.declare_extern_func(sname.clone(), ssig.clone());
    if let FuncEntry::Extern(new_ei) = dst_ir.func_index[new_fid.index()] {
        dst_ir.extern_funcs[new_ei as usize].linkage = Linkage::External;
        dst_ir.extern_funcs[new_ei as usize].visibility = svis;
        dst_ir.extern_funcs[new_ei as usize].import_module = simp.map(str::to_owned);
    }
    if src_is_dllimport {
        dst_dllimport_funcs.insert(new_fid);
    }
    dst_funcs_by_name.insert(sname.clone(), new_fid);
    Some(new_fid)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_or_clone_direct_func(
    dst_ir: &mut Module,
    dst_extern_data: &mut FxHashSet<DataId>,
    dst_dllimport_funcs: &mut FxHashSet<FuncId>,
    dst_dllimport_data: &mut FxHashSet<DataId>,
    dst_funcs_by_name: &mut FxHashMap<String, FuncId>,
    dst_data_by_name: &mut FxHashMap<String, DataId>,
    cloned_rodata: &mut FxHashMap<(usize, usize), DataId>,
    cloned_funcs: &mut FxHashMap<(usize, usize), FuncId>,
    src_ir: &Module,
    src_ext_data: &FxHashSet<DataId>,
    src_dllimport_funcs: &FxHashSet<FuncId>,
    src_dllimport_data: &FxHashSet<DataId>,
    src_idx: usize,
    dst_idx: usize,
    sfid: FuncId,
    helper_depth: usize,
) -> Option<FuncId> {
    match src_ir.func_index.get(sfid.index()).copied()? {
        FuncEntry::Defined(rfi) => {
            let rf = &src_ir.functions[rfi as usize];
            if matches!(
                rf.meta.linkage,
                Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
            ) {
                return resolve_global_func_ref(
                    dst_ir,
                    dst_dllimport_funcs,
                    dst_funcs_by_name,
                    src_ir,
                    src_dllimport_funcs,
                    sfid,
                );
            }
            if let Some(&cached) = cloned_funcs.get(&(src_idx, rfi as usize)) {
                return Some(cached);
            }
            if helper_depth >= 7 {
                return None;
            }
            // Reserve `new_fid` slot up front so self-recursive helper calls resolve cleanly.
            let new_fid = FuncId::from_usize(dst_ir.func_index.len());
            dst_ir.func_index.push(FuncEntry::Defined(u32::MAX));
            cloned_funcs.insert((src_idx, rfi as usize), new_fid);

            let (direct_fids, addr_fids, ref_dids) = collect_function_global_refs(rf);
            let mut f_remap: HashMap<FuncId, FuncId> =
                HashMap::with_capacity(direct_fids.len() + addr_fids.len() + 1);
            f_remap.insert(rf.id, new_fid);
            let mut d_remap: HashMap<DataId, DataId> = HashMap::with_capacity(ref_dids.len());

            let mut ok = true;
            for afid in addr_fids {
                if f_remap.contains_key(&afid) {
                    continue;
                }
                let Some(dfid) = resolve_global_func_ref(
                    dst_ir,
                    dst_dllimport_funcs,
                    dst_funcs_by_name,
                    src_ir,
                    src_dllimport_funcs,
                    afid,
                ) else {
                    ok = false;
                    break;
                };
                f_remap.insert(afid, dfid);
            }
            if ok {
                for dfid_src in direct_fids {
                    if f_remap.contains_key(&dfid_src) {
                        continue;
                    }
                    let Some(dfid) = resolve_or_clone_direct_func(
                        dst_ir,
                        dst_extern_data,
                        dst_dllimport_funcs,
                        dst_dllimport_data,
                        dst_funcs_by_name,
                        dst_data_by_name,
                        cloned_rodata,
                        cloned_funcs,
                        src_ir,
                        src_ext_data,
                        src_dllimport_funcs,
                        src_dllimport_data,
                        src_idx,
                        dst_idx,
                        dfid_src,
                        helper_depth + 1,
                    ) else {
                        ok = false;
                        break;
                    };
                    f_remap.insert(dfid_src, dfid);
                }
            }
            if ok {
                for sdid in ref_dids {
                    if d_remap.contains_key(&sdid) {
                        continue;
                    }
                    let Some(ddid) = import_or_clone_data(
                        dst_ir,
                        dst_extern_data,
                        dst_dllimport_funcs,
                        dst_dllimport_data,
                        dst_funcs_by_name,
                        dst_data_by_name,
                        cloned_rodata,
                        src_ir,
                        src_ext_data,
                        src_dllimport_funcs,
                        src_dllimport_data,
                        src_idx,
                        dst_idx,
                        sdid,
                        0,
                    ) else {
                        ok = false;
                        break;
                    };
                    d_remap.insert(sdid, ddid);
                }
            }
            if !ok {
                cloned_funcs.remove(&(src_idx, rfi as usize));
                let ext_idx = dst_ir.extern_funcs.len() as u32;
                dst_ir.extern_funcs.push(wz_ir::ExternFunc {
                    id: new_fid,
                    name: format!("{THIN_CLONED_FN_PREFIX}dead_{src_idx}_{dst_idx}_{rfi}"),
                    sig: rf.sig.clone(),
                    linkage: Linkage::External,
                    visibility: Visibility::Hidden,
                    import_module: None,
                });
                dst_ir.func_index[new_fid.index()] = FuncEntry::Extern(ext_idx);
                return None;
            }

            let mut remapped = rf.clone();
            remapped.id = new_fid;
            remapped.name = format!("{THIN_CLONED_FN_PREFIX}{src_idx}_{dst_idx}_{rfi}");
            remapped.meta.linkage = Linkage::Internal;
            remapped.meta.visibility = Visibility::Hidden;
            remap_function_globals_sparse(&mut remapped, &f_remap, &d_remap);

            let new_fi = dst_ir.functions.len() as u32;
            dst_ir.functions.push(remapped);
            dst_ir.func_index[new_fid.index()] = FuncEntry::Defined(new_fi);
            Some(new_fid)
        }
        FuncEntry::Extern(_) => resolve_global_func_ref(
            dst_ir,
            dst_dllimport_funcs,
            dst_funcs_by_name,
            src_ir,
            src_dllimport_funcs,
            sfid,
        ),
    }
}

/// Drops any ThinLTO-cloned internal helper (`THIN_CLONED_FN_PREFIX`) that is no longer
/// reachable from any non-clone defined function, data relocation, or symbol alias, and
/// compacts `module.func_index` / `module.functions` cleanly.
pub fn gc_unreachable_thin_clones(module: &mut Module) {
    let _ = gc_unreachable_thin_clones_with_remap(module);
}

/// Like [`gc_unreachable_thin_clones`], returning `Some(old_to_new_fid)` when `func_index`
/// was compacted (with dropped clone slots set to [`FuncId::INVALID`]) so callers can remap
/// `FuncId`-keyed side tables (`fn_link_sections`, `fn_aligns`, `dllimport_funcs`,
/// `dllexport_funcs`).
pub fn gc_unreachable_thin_clones_with_remap(module: &mut Module) -> Option<Vec<FuncId>> {
    let has_clones = module
        .functions
        .iter()
        .any(|f| f.name.starts_with(THIN_CLONED_FN_PREFIX));
    if !has_clones {
        return None;
    }

    let mut reachable: FxHashSet<FuncId> = FxHashSet::default();
    let mut work: VecDeque<FuncId> = VecDeque::new();
    let enqueue = |fid: FuncId, reachable: &mut FxHashSet<FuncId>, work: &mut VecDeque<FuncId>| {
        if reachable.insert(fid) {
            work.push_back(fid);
        }
    };

    for f in &module.functions {
        if !f.name.starts_with(THIN_CLONED_FN_PREFIX) {
            enqueue(f.id, &mut reachable, &mut work);
        }
    }
    for d in &module.data_objects {
        for r in &d.relocs {
            if let GlobalRef::Func(fid) = r.target {
                enqueue(fid, &mut reachable, &mut work);
            }
        }
    }
    for a in &module.aliases {
        enqueue(a.target, &mut reachable, &mut work);
    }

    while let Some(fid) = work.pop_front() {
        let Some(FuncEntry::Defined(fi)) = module.func_index.get(fid.index()).copied() else {
            continue;
        };
        let f = &module.functions[fi as usize];
        let (direct_fids, addr_fids, _) = collect_function_global_refs(f);
        for target in direct_fids.into_iter().chain(addr_fids) {
            enqueue(target, &mut reachable, &mut work);
        }
    }

    let drop_any = module
        .functions
        .iter()
        .any(|f| f.name.starts_with(THIN_CLONED_FN_PREFIX) && !reachable.contains(&f.id));
    if !drop_any {
        return None;
    }

    let old_len = module.func_index.len();
    let mut f_map: Vec<FuncId> = vec![FuncId::INVALID; old_len];
    let mut new_func_index: Vec<FuncEntry> = Vec::with_capacity(old_len);
    let mut new_functions: Vec<Function> = Vec::with_capacity(module.functions.len());
    let mut old_funcs: Vec<Option<Function>> =
        std::mem::take(&mut module.functions).into_iter().map(Some).collect();

    for (old_idx, entry) in module.func_index.iter().copied().enumerate() {
        match entry {
            FuncEntry::Defined(old_fi) => {
                let func = old_funcs[old_fi as usize].take().unwrap();
                if func.name.starts_with(THIN_CLONED_FN_PREFIX)
                    && !reachable.contains(&func.id)
                {
                    continue;
                }
                let new_fid = FuncId::from_usize(new_func_index.len());
                let new_fi = new_functions.len() as u32;
                f_map[old_idx] = new_fid;
                let mut f = func;
                f.id = new_fid;
                new_functions.push(f);
                new_func_index.push(FuncEntry::Defined(new_fi));
            }
            FuncEntry::Extern(ei) => {
                let new_fid = FuncId::from_usize(new_func_index.len());
                f_map[old_idx] = new_fid;
                module.extern_funcs[ei as usize].id = new_fid;
                new_func_index.push(FuncEntry::Extern(ei));
            }
        }
    }

    let d_map: Vec<DataId> = (0..module.data_objects.len())
        .map(DataId::from_usize)
        .collect();
    for f in &mut new_functions {
        remap_function_globals(f, &f_map, &d_map);
    }
    for d in &mut module.data_objects {
        for r in &mut d.relocs {
            if let GlobalRef::Func(fid) = &mut r.target {
                *fid = f_map[fid.index()];
            }
        }
    }
    for a in &mut module.aliases {
        a.target = f_map[a.target.index()];
    }
    module.functions = new_functions;
    module.func_index = new_func_index;
    Some(f_map)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn import_or_clone_data(
    dst_ir: &mut Module,
    dst_extern_data: &mut FxHashSet<DataId>,
    dst_dllimport_funcs: &mut FxHashSet<FuncId>,
    dst_dllimport_data: &mut FxHashSet<DataId>,
    dst_funcs_by_name: &mut FxHashMap<String, FuncId>,
    dst_data_by_name: &mut FxHashMap<String, DataId>,
    cloned_rodata: &mut FxHashMap<(usize, usize), DataId>,
    src_ir: &Module,
    src_ext_data: &FxHashSet<DataId>,
    src_dllimport_funcs: &FxHashSet<FuncId>,
    src_dllimport_data: &FxHashSet<DataId>,
    src_idx: usize,
    dst_idx: usize,
    sdid: DataId,
    depth: usize,
) -> Option<DataId> {
    let sd = src_ir.data_objects.get(sdid.index())?;
    let src_is_dllimport = src_ext_data.contains(&sdid) && src_dllimport_data.contains(&sdid);
    let is_global_vis = src_ext_data.contains(&sdid)
        || matches!(
            sd.linkage,
            Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
        );
    if is_global_vis {
        let base_rodata_ok = !src_is_dllimport
            && sd.section == DataSection::Rodata
            && !sd.writable
            && !sd.bytes.is_empty()
            && !is_interposable_linkage(sd.linkage);
        let preserve_plain = base_rodata_ok
            && sd.relocs.is_empty()
            && sd.bytes.len() <= MAX_CROSS_PARTITION_RODATA_BYTES;
        let ptr_bytes = src_ir.target.pointer_bytes() as u64;
        let preserve_reloc = base_rodata_ok
            && !sd.relocs.is_empty()
            && depth < 2
            && sd.bytes.len() <= MAX_CROSS_PARTITION_RODATA_RELOC_BYTES
            && sd.relocs.len() <= MAX_CROSS_PARTITION_RODATA_RELOCS
            && sd.relocs.iter().all(|r| {
                if r.kind != wz_ir::DataRelocKind::AbsPtr
                    || u64::from(r.offset).checked_add(ptr_bytes).is_none_or(|e| e > sd.bytes.len() as u64)
                {
                    return false;
                }
                match r.target {
                    GlobalRef::Func(tfid) => match src_ir.func_index.get(tfid.index()).copied() {
                        Some(FuncEntry::Defined(rfi)) => {
                            let rf = &src_ir.functions[rfi as usize];
                            matches!(rf.meta.linkage, Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr)
                                && !rf.name.is_empty()
                                && !dst_ir.aliases.iter().any(|a| a.name == rf.name)
                                && !dst_data_by_name.contains_key(&rf.name)
                                && dst_funcs_by_name.get(&rf.name).is_none_or(|&dfid| {
                                    match dst_ir.func_index.get(dfid.index()).copied() {
                                        Some(FuncEntry::Defined(dfi)) => {
                                            !is_local_linkage(dst_ir.functions[dfi as usize].meta.linkage)
                                        }
                                        Some(FuncEntry::Extern(_)) => true,
                                        None => false,
                                    }
                                })
                        }
                        Some(FuncEntry::Extern(rei)) => {
                            let ext = &src_ir.extern_funcs[rei as usize];
                            !is_interposable_linkage(ext.linkage)
                                && !is_local_linkage(ext.linkage)
                                && !ext.name.is_empty()
                                && !src_dllimport_funcs.contains(&tfid)
                                && !dst_ir.aliases.iter().any(|a| a.name == ext.name)
                                && !dst_data_by_name.contains_key(&ext.name)
                                && dst_funcs_by_name.get(&ext.name).is_none_or(|&dfid| {
                                    match dst_ir.func_index.get(dfid.index()).copied() {
                                        Some(FuncEntry::Defined(dfi)) => {
                                            !is_local_linkage(dst_ir.functions[dfi as usize].meta.linkage)
                                        }
                                        Some(FuncEntry::Extern(_)) => true,
                                        None => false,
                                    }
                                })
                        }
                        None => false,
                    },
                    GlobalRef::Data(tdid) => {
                        if tdid == sdid {
                            return false;
                        }
                        let Some(td) = src_ir.data_objects.get(tdid.index()) else {
                            return false;
                        };
                        if td.name.is_empty()
                            || td.name == sd.name
                            || td.section == DataSection::Tls
                            || src_dllimport_data.contains(&tdid)
                        {
                            return false;
                        }
                        let link_ok = if src_ext_data.contains(&tdid) {
                            !is_interposable_linkage(td.linkage) && !is_local_linkage(td.linkage)
                        } else {
                            matches!(td.linkage, Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr)
                        };
                        link_ok
                            && !dst_ir.aliases.iter().any(|a| a.name == td.name)
                            && !dst_funcs_by_name.contains_key(&td.name)
                            && dst_data_by_name.get(&td.name).is_none_or(|&ddid| {
                                dst_extern_data.contains(&ddid)
                                    || !is_local_linkage(dst_ir.data_objects[ddid.index()].linkage)
                            })
                    }
                }
            });
        let preserve_rodata = preserve_plain || preserve_reloc;
        let target_did = if let Some(&existing) = dst_data_by_name.get(&sd.name) {
            if src_is_dllimport
                && dst_extern_data.contains(&existing)
                && dst_ir
                    .data_objects
                    .get(existing.index())
                    .is_some_and(|d| d.linkage != Linkage::AvailableExternally)
            {
                dst_dllimport_data.insert(existing);
                return Some(existing);
            }
            existing
        } else {
            let new_did = DataId::from_usize(dst_ir.data_objects.len());
            let mut ext_obj = sd.clone();
            ext_obj.id = new_did;
            ext_obj.linkage = Linkage::External;
            ext_obj.bytes.clear();
            ext_obj.relocs.clear();
            dst_ir.data_objects.push(ext_obj);
            dst_extern_data.insert(new_did);
            if src_is_dllimport {
                dst_dllimport_data.insert(new_did);
            }
            dst_data_by_name.insert(sd.name.clone(), new_did);
            new_did
        };
        let can_populate = preserve_rodata
            && dst_extern_data.contains(&target_did)
            && !dst_dllimport_data.contains(&target_did)
            && dst_ir.data_objects.get(target_did.index()).is_some_and(|d| {
                d.bytes.is_empty()
                    && d.relocs.is_empty()
                    && d.linkage == Linkage::External
                    && d.section != DataSection::Tls
            });
        if can_populate {
            let mut remapped_relocs = Vec::with_capacity(sd.relocs.len());
            let mut ok = true;
            if preserve_reloc {
                for r in &sd.relocs {
                    let mapped_target = match r.target {
                        GlobalRef::Data(tdid) => import_or_clone_data(
                            dst_ir,
                            dst_extern_data,
                            dst_dllimport_funcs,
                            dst_dllimport_data,
                            dst_funcs_by_name,
                            dst_data_by_name,
                            cloned_rodata,
                            src_ir,
                            src_ext_data,
                            src_dllimport_funcs,
                            src_dllimport_data,
                            src_idx,
                            dst_idx,
                            tdid,
                            depth + 1,
                        )
                        .map(GlobalRef::Data),
                        GlobalRef::Func(tfid) => resolve_global_func_ref(
                            dst_ir,
                            dst_dllimport_funcs,
                            dst_funcs_by_name,
                            src_ir,
                            src_dllimport_funcs,
                            tfid,
                        )
                        .map(GlobalRef::Func),
                    };
                    if let Some(new_target) = mapped_target {
                        remapped_relocs.push(DataReloc::abs_ptr(r.offset, new_target, r.addend));
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && let Some(dst_obj) = dst_ir.data_objects.get_mut(target_did.index()) {
                dst_obj.bytes = sd.bytes.clone();
                dst_obj.section = DataSection::Rodata;
                dst_obj.writable = false;
                dst_obj.align = sd.align.max(1);
                dst_obj.linkage = Linkage::AvailableExternally;
                dst_obj.relocs = remapped_relocs;
            }
        }
        return Some(target_did);
    }
    if let Some(&cached_did) = cloned_rodata.get(&(src_idx, sdid.index())) {
        return Some(cached_did);
    }
    if depth > 4 || sd.section != DataSection::Rodata || sd.writable {
        return None;
    }

    let mut remapped_relocs: Vec<DataReloc> = Vec::with_capacity(sd.relocs.len());
    for r in &sd.relocs {
        let new_target = match r.target {
            GlobalRef::Data(tdid) => {
                let mapped = import_or_clone_data(
                    dst_ir,
                    dst_extern_data,
                    dst_dllimport_funcs,
                    dst_dllimport_data,
                    dst_funcs_by_name,
                    dst_data_by_name,
                    cloned_rodata,
                    src_ir,
                    src_ext_data,
                    src_dllimport_funcs,
                    src_dllimport_data,
                    src_idx,
                    dst_idx,
                    tdid,
                    depth + 1,
                )?;
                GlobalRef::Data(mapped)
            }
            GlobalRef::Func(tfid) => {
                let dfid = resolve_global_func_ref(
                    dst_ir,
                    dst_dllimport_funcs,
                    dst_funcs_by_name,
                    src_ir,
                    src_dllimport_funcs,
                    tfid,
                )?;
                GlobalRef::Func(dfid)
            }
        };
        remapped_relocs.push(DataReloc {
            offset: r.offset,
            target: new_target,
            addend: r.addend,
            kind: r.kind,
        });
    }

    let new_did = DataId::from_usize(dst_ir.data_objects.len());
    let mut ro_obj = sd.clone();
    ro_obj.id = new_did;
    ro_obj.name = format!("__wz_thin_ro_{src_idx}_{dst_idx}_{}", sdid.index());
    ro_obj.linkage = Linkage::Internal;
    ro_obj.visibility = Visibility::Hidden;
    ro_obj.relocs = remapped_relocs;
    dst_ir.data_objects.push(ro_obj);
    cloned_rodata.insert((src_idx, sdid.index()), new_did);
    Some(new_did)
}

/// Collects `(direct_call_fids, addr_fids, dids)` referenced by live instructions and metadata.
/// `direct_call_fids` excludes any function whose address is also taken (`addr_fids`), so
/// pointer-identity-sensitive callees are never cloned across CGUs.
pub(super) fn collect_function_global_refs(func: &Function) -> (Vec<FuncId>, Vec<FuncId>, Vec<DataId>) {
    let mut direct_fids: Vec<FuncId> = Vec::new();
    let mut addr_fids: Vec<FuncId> = Vec::new();
    let mut dids: Vec<DataId> = Vec::new();
    let mut seen_direct: FxHashSet<FuncId> = FxHashSet::default();
    let mut seen_addr: FxHashSet<FuncId> = FxHashSet::default();
    let mut seen_d: FxHashSet<DataId> = FxHashSet::default();

    let mut push_addr_f = |fid: FuncId| {
        if seen_addr.insert(fid) {
            addr_fids.push(fid);
        }
    };
    let mut push_d = |did: DataId| {
        if seen_d.insert(did) {
            dids.push(did);
        }
    };

    if let Some(pers) = func.meta.personality {
        push_addr_f(pers);
    }
    let mut deferred_direct: Vec<FuncId> = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::AddrOfGlobal if inst.ops_len == 1 => {
                    let raw = func.operand_pool[inst.ops_start as usize];
                    if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                        push_addr_f(FuncId::new(raw));
                    } else {
                        push_d(DataId::new(raw));
                    }
                }
                Opcode::Call | Opcode::IndirectCall | Opcode::TailCall | Opcode::Invoke => {
                    if let Some(call) = func.aux_calls.get(inst.aux as usize)
                        && let CallTarget::Direct(fid) = call.target
                    {
                        deferred_direct.push(fid);
                    }
                }
                Opcode::LandingPad | Opcode::CatchSwitch => {
                    if let Some(EhAux::LandingPad {
                        personality,
                        clauses,
                        ..
                    }) = func.aux_eh.get(inst.aux as usize)
                    {
                        push_addr_f(*personality);
                        for clause in clauses {
                            match *clause {
                                EhClause::Catch(GlobalRef::Func(fid)) => push_addr_f(fid),
                                EhClause::Catch(GlobalRef::Data(did)) => push_d(did),
                                EhClause::CatchAll => {}
                                EhClause::Filter(ref gs) => {
                                    for &g in gs {
                                        match g {
                                            GlobalRef::Func(fid) => push_addr_f(fid),
                                            GlobalRef::Data(did) => push_d(did),
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Opcode::InlineAsm | Opcode::InlineAsmBr => {
                    if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                        for op in &asm.operands {
                            if let AsmOperandKind::Sym(g) = *op {
                                match g {
                                    GlobalRef::Func(fid) => push_addr_f(fid),
                                    GlobalRef::Data(did) => push_d(did),
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    for fid in deferred_direct {
        if !seen_addr.contains(&fid) && seen_direct.insert(fid) {
            direct_fids.push(fid);
        }
    }
    (direct_fids, addr_fids, dids)
}

pub(super) fn remap_global_ref_sparse(
    g: GlobalRef,
    f_map: &HashMap<FuncId, FuncId>,
    d_map: &HashMap<DataId, DataId>,
) -> GlobalRef {
    match g {
        GlobalRef::Func(fid) => GlobalRef::Func(f_map[&fid]),
        GlobalRef::Data(did) => GlobalRef::Data(d_map[&did]),
    }
}

pub(super) fn remap_function_globals_sparse(
    func: &mut Function,
    f_map: &HashMap<FuncId, FuncId>,
    d_map: &HashMap<DataId, DataId>,
) {
    func.compact_aux_tables();
    if let Some(pers) = func.meta.personality {
        func.meta.personality = Some(f_map[&pers]);
    }
    for call in &mut func.aux_calls {
        if let CallTarget::Direct(fid) = &mut call.target {
            *fid = f_map[fid];
        }
    }
    for eh in &mut func.aux_eh {
        if let EhAux::LandingPad {
            personality,
            clauses,
            ..
        } = eh
        {
            *personality = f_map[personality];
            for clause in clauses {
                match clause {
                    EhClause::Catch(g) => *g = remap_global_ref_sparse(*g, f_map, d_map),
                    EhClause::CatchAll => {}
                    EhClause::Filter(gs) => {
                        for g in gs {
                            *g = remap_global_ref_sparse(*g, f_map, d_map);
                        }
                    }
                }
            }
        }
    }
    for asm in &mut func.aux_asm {
        for op in &mut asm.operands {
            if let AsmOperandKind::Sym(g) = op {
                *g = remap_global_ref_sparse(*g, f_map, d_map);
            }
        }
    }
    let mut addr_of_globals: Vec<(usize, bool)> = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::AddrOfGlobal && inst.ops_len == 1 {
                addr_of_globals.push((
                    inst.ops_start as usize,
                    inst.flags.contains(InstFlags::GLOBAL_IS_FUNC),
                ));
            }
        }
    }
    for (pool_idx, is_func) in addr_of_globals {
        let raw = func.operand_pool[pool_idx];
        if is_func {
            func.operand_pool[pool_idx] = f_map[&FuncId::new(raw)].raw();
        } else {
            func.operand_pool[pool_idx] = d_map[&DataId::new(raw)].raw();
        }
    }
    func.scrub_unlinked_insts(|op| op == Opcode::AddrOfGlobal);
}

pub(super) fn remap_global_ref(g: GlobalRef, f_map: &[FuncId], d_map: &[DataId]) -> GlobalRef {
    match g {
        GlobalRef::Func(fid) => GlobalRef::Func(f_map[fid.index()]),
        GlobalRef::Data(did) => GlobalRef::Data(d_map[did.index()]),
    }
}

pub(super) fn remap_function_globals(func: &mut Function, f_map: &[FuncId], d_map: &[DataId]) {
    // Remap personality function if present.
    if let Some(pers) = func.meta.personality {
        func.meta.personality = Some(f_map[pers.index()]);
    }

    // Remap direct call targets in aux_calls.
    for call in &mut func.aux_calls {
        if let CallTarget::Direct(fid) = &mut call.target {
            *fid = f_map[fid.index()];
        }
    }

    // Remap EH personality & clause globals in aux_eh.
    for eh in &mut func.aux_eh {
        if let EhAux::LandingPad {
            personality,
            clauses,
            ..
        } = eh
        {
            *personality = f_map[personality.index()];
            for clause in clauses {
                match clause {
                    EhClause::Catch(g) => *g = remap_global_ref(*g, f_map, d_map),
                    EhClause::CatchAll => {}
                    EhClause::Filter(gs) => {
                        for g in gs {
                            *g = remap_global_ref(*g, f_map, d_map);
                        }
                    }
                }
            }
        }
    }

    // Remap inline assembly symbol operands.
    for asm in &mut func.aux_asm {
        for op in &mut asm.operands {
            if let AsmOperandKind::Sym(g) = op {
                *g = remap_global_ref(*g, f_map, d_map);
            }
        }
    }

    // Remap live linked `AddrOfGlobal` instruction operands in the flat operand pool
    // (skipping detached arena entries whose global IDs may be stale after passes like ICF).
    let mut addr_of_globals: Vec<(usize, bool)> = Vec::new();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::AddrOfGlobal && inst.ops_len == 1 {
                addr_of_globals.push((
                    inst.ops_start as usize,
                    inst.flags.contains(InstFlags::GLOBAL_IS_FUNC),
                ));
            }
        }
    }
    for (pool_idx, is_func) in addr_of_globals {
        let raw = func.operand_pool[pool_idx];
        if is_func {
            func.operand_pool[pool_idx] = f_map[FuncId::new(raw).index()].raw();
        } else {
            func.operand_pool[pool_idx] = d_map[DataId::new(raw).index()].raw();
        }
    }
    func.scrub_unlinked_insts(|op| op == Opcode::AddrOfGlobal);
}

// ---------------------------------------------------------------------------
// Cross-Crate Archive Reading, Disambiguation, Reachability & GlobalDCE
// ---------------------------------------------------------------------------

/// One member extracted from a Unix/GNU/BSD/MSVC `!<arch>\n` static archive (`.rlib`/`.a`/`.lib`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArMember<'a> {
    pub name: String,
    pub bytes: &'a [u8],
}

/// Parses an `!<arch>\n` archive into its non-metadata members, handling SVR4/GNU/MSVC
/// `//` long-name tables and BSD `#1/<len>` extended filenames with strict bounds checks.
pub fn parse_ar_members(archive: &[u8]) -> Result<Vec<ArMember<'_>>, String> {
    const AR_MAGIC: &[u8; 8] = b"!<arch>\n";
    if archive.len() < AR_MAGIC.len() || &archive[..8] != AR_MAGIC {
        return Err("not a valid !<arch> static archive".to_owned());
    }
    let mut pos = AR_MAGIC.len();
    let mut long_names: &[u8] = &[];
    let mut members = Vec::new();

    while pos < archive.len() {
        let hdr_end = pos
            .checked_add(60)
            .filter(|&e| e <= archive.len())
            .ok_or_else(|| "truncated ar member header".to_owned())?;
        let hdr = &archive[pos..hdr_end];
        if &hdr[58..60] != b"`\n" {
            return Err("invalid ar member header terminator".to_owned());
        }
        let raw_name = std::str::from_utf8(&hdr[0..16])
            .map_err(|_| "non-UTF-8 ar member name".to_owned())?;
        let size_str = std::str::from_utf8(&hdr[48..58])
            .map_err(|_| "non-UTF-8 ar member size".to_owned())?
            .trim();
        let size = size_str
            .parse::<usize>()
            .map_err(|_| format!("invalid ar member size `{size_str}`"))?;
        let body_start = hdr_end;
        let body_end = body_start
            .checked_add(size)
            .filter(|&e| e <= archive.len())
            .ok_or_else(|| "truncated ar member payload".to_owned())?;
        let padded_end = body_end
            .checked_add(size & 1)
            .map(|e| e.min(archive.len()))
            .ok_or_else(|| "ar member alignment overflow".to_owned())?;
        let raw_body = &archive[body_start..body_end];
        pos = padded_end;

        let trimmed = raw_name.trim_end();
        if trimmed == "/" || trimmed == "/SYM64/" {
            continue;
        }
        if trimmed == "//" {
            long_names = raw_body;
            continue;
        }
        let (name, bytes) = if let Some(len_str) = trimmed.strip_prefix("#1/") {
            let name_len = len_str
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid BSD ar name length `{len_str}`"))?;
            if name_len > raw_body.len() {
                return Err("BSD ar extended name exceeds member payload".to_owned());
            }
            let name_bytes = &raw_body[..name_len];
            let end = name_bytes
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_bytes.len());
            let name = std::str::from_utf8(&name_bytes[..end])
                .map_err(|_| "non-UTF-8 BSD ar extended name".to_owned())?
                .to_owned();
            (name, &raw_body[name_len..])
        } else if let Some(off_str) = trimmed.strip_prefix('/') {
            let off = off_str
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("invalid ar long-name offset `{off_str}`"))?;
            let tail = long_names
                .get(off..)
                .ok_or_else(|| "ar long-name offset out of bounds".to_owned())?;
            let end = tail
                .iter()
                .position(|&b| b == 0 || b == b'\n')
                .unwrap_or(tail.len());
            let slice = tail[..end].strip_suffix(b"/").unwrap_or(&tail[..end]);
            let name = String::from_utf8_lossy(slice).into_owned();
            (name, raw_body)
        } else {
            let name = trimmed.trim_end_matches('/').to_owned();
            (name, raw_body)
        };

        if name.starts_with("__.SYMDEF") {
            continue;
        }
        members.push(ArMember { name, bytes });
    }
    Ok(members)
}

/// Returns `true` for object-file member names inside `.rlib`/`.a`/`.lib` archives.
pub fn is_object_member_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".o") || lower.ends_with(".obj")
}

/// Returns `true` for custom, constructor, destructor, or linker-retained section names
/// whose contents must always be treated as LTO reachability roots.
pub fn is_root_link_section(section: &str) -> bool {
    let s = section.trim();
    if s.is_empty() {
        return false;
    }
    let standard = matches!(
        s,
        ".text"
            | ".text$mn"
            | ".text$unlikely"
            | ".rodata"
            | ".rdata"
            | ".rdata$wzd"
            | ".data"
            | ".data.rel.ro"
            | ".bss"
            | ".tdata"
            | ".tbss"
            | ".tls$"
            | "__TEXT,__text"
            | "__TEXT,__const"
            | "__TEXT,__cstring"
            | "__DATA,__data"
            | "__DATA,__const"
            | "__DATA,__bss"
    ) || s.starts_with(".text.")
        || s.starts_with(".rodata.")
        || s.starts_with(".data.rel.ro.");
    !standard
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{
        CallingConv, DataSection, ModuleBuilder, TypeId, decode_module, encode_module,
        verify_module,
    };
    use wz_target::TargetSpec;

    fn build_module_with_detached_globals() -> (Module, FuncId, wz_ir::InstId, wz_ir::InstId) {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let d_keep = mb.add_data("d_keep", 4, DataSection::Rodata, vec![1, 2, 3, 4]);
        let d_drop = mb.add_data("d_drop", 4, DataSection::Rodata, vec![5, 6, 7, 8]);
        let f_keep = mb.declare_function("f_keep", vec![], vec![TypeId::I32], CallingConv::Rust);
        let f_drop = mb.declare_function("f_drop", vec![], vec![TypeId::I32], CallingConv::Rust);
        {
            let mut fb = mb.build_function(f_drop);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let z = fb.const_int(TypeId::I32, 0);
            fb.ret(&[z]);
            fb.finish();
        }
        {
            let mut fb = mb.build_function(f_keep);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p_keep = fb.addr_of_data(d_keep);
            let v = fb.load(p_keep, TypeId::I32, 4);
            let _dead_fn = fb.addr_of_func(f_drop);
            let _dead_data = fb.addr_of_data(d_drop);
            fb.ret(&[v]);
            fb.finish();
        }
        let mut m = mb.finish();
        let f = m.defined_func_mut(f_keep).unwrap();
        let insts: Vec<_> = f.block_insts(BlockId::new(0)).collect();
        let dead_fn_iid = insts[insts.len() - 3];
        let dead_data_iid = insts[insts.len() - 2];
        f.unlink_inst(dead_fn_iid);
        f.unlink_inst(dead_data_iid);
        (m, f_keep, dead_fn_iid, dead_data_iid)
    }

    #[test]
    fn remap_function_globals_scrubs_detached_addr_of_global_for_codec() {
        let (mut m, f_keep, dead_fn_iid, dead_data_iid) = build_module_with_detached_globals();
        let f_map = vec![FuncId::new(0), FuncId::new(0)];
        let d_map = vec![DataId::new(0), DataId::new(0)];
        // Shrink arenas so the original FuncId(1) / DataId(1) are strictly out of bounds.
        let mut func = m.defined_func(f_keep).unwrap().clone();
        func.id = FuncId::new(0);
        remap_function_globals(&mut func, &f_map, &d_map);
        m.functions = vec![func];
        m.func_index = vec![wz_ir::FuncEntry::Defined(0)];
        m.data_objects.truncate(1);

        let decoded = decode_module(&encode_module(&m))
            .expect("WZIR decode must succeed after remap_function_globals shrinks arenas");
        verify_module(&decoded).unwrap();
        let f = &decoded.functions[0];
        assert_eq!(f.insts[dead_fn_iid.index()].op, Opcode::ConstUndef);
        assert_eq!(f.insts[dead_data_iid.index()].op, Opcode::ConstUndef);
    }

    #[test]
    fn remap_function_globals_sparse_scrubs_detached_addr_of_global_for_codec() {
        let (mut m, f_keep, dead_fn_iid, dead_data_iid) = build_module_with_detached_globals();
        let mut f_map = HashMap::new();
        f_map.insert(f_keep, FuncId::new(0));
        let mut d_map = HashMap::new();
        d_map.insert(DataId::new(0), DataId::new(0));
        let mut func = m.defined_func(f_keep).unwrap().clone();
        func.id = FuncId::new(0);
        remap_function_globals_sparse(&mut func, &f_map, &d_map);
        m.functions = vec![func];
        m.func_index = vec![wz_ir::FuncEntry::Defined(0)];
        m.data_objects.truncate(1);

        let decoded = decode_module(&encode_module(&m))
            .expect("WZIR decode must succeed after remap_function_globals_sparse shrinks arenas");
        verify_module(&decoded).unwrap();
        let f = &decoded.functions[0];
        assert_eq!(f.insts[dead_fn_iid.index()].op, Opcode::ConstUndef);
        assert_eq!(f.insts[dead_data_iid.index()].op, Opcode::ConstUndef);
    }
}

