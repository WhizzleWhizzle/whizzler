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

/// Merges multiple [`LtoInputModule`]s into a single `(Module, WzModuleMeta)`,
/// disambiguating colliding `Internal`/`Private` names and preserving every side table
/// (`extern_data`, `fn_link_sections`, `data_link_sections`, `fn_aligns`, `data_aliases`,
/// `used_symbols`).
///
/// When `internalize_non_roots` is `Some(roots)`, all non-root `External`/`WeakOdr`/
/// `LinkOnceOdr` functions, aliases, and non-extern data objects are internalized.
pub fn merge_lto_modules(
    inputs: Vec<LtoInputModule>,
    internalize_non_roots: Option<&HashSet<String>>,
) -> Result<(Module, WzModuleMeta), String> {
    merge_lto_modules_inner(inputs, internalize_non_roots, false)
}

/// Merges post-late FatLTO partitions into a single whole-program `(Module, WzModuleMeta)`,
/// disambiguating any colliding local symbols created by late passes, resolving
/// `AvailableExternally` stubs/references to their canonical owners, preserving all side
/// tables (`extern_data`, `fn_link_sections`, `data_link_sections`, `fn_aligns`,
/// `data_aliases`, `used_symbols`, `global_asm`), and internalizing non-root definitions.
pub fn merge_post_late_partitions(
    partitions: Vec<(Module, WzModuleMeta)>,
    external_roots: &HashSet<String>,
) -> Result<(Module, WzModuleMeta), String> {
    const X86_V3_PROBE_NAME: &str = "__wz_x86_64_v3_probe";
    const X86_V3_STATE_NAME: &str = "__wz_x86_64_v3_state";

    let Some(target) = partitions.first().map(|(ir, _)| ir.target) else {
        return Err("cannot merge empty list of post-late partitions".to_owned());
    };
    let mut inputs: Vec<LtoInputModule> = partitions
        .into_iter()
        .enumerate()
        .filter(|(_, (ir, meta))| {
            !ir.functions.is_empty()
                || !ir.aliases.is_empty()
                || !ir.data_objects.is_empty()
                || !ir.global_asm.is_empty()
                || !meta.used_symbols.is_empty()
        })
        .map(|(idx, (ir, meta))| LtoInputModule {
            crate_name: format!("p{idx}"),
            is_local: false,
            ir,
            meta,
        })
        .collect();
    if inputs.is_empty() {
        return Ok((Module::new(target), WzModuleMeta::default()));
    }

    // Coalesce compiler-synthesized x86_64 multiversion intrinsics (`__wz_x86_64_v3_probe` /
    // `__wz_x86_64_v3_state`) across partitions before disambiguating colliding internal
    // names, so `wz-x86_64` and `BisimulationIcfPass` keep matching their exact canonical names.
    let mut promoted_x86_v3_probe = false;
    let mut promoted_x86_v3_state = false;
    for im in &mut inputs {
        for f in &mut im.ir.functions {
            if f.name == X86_V3_PROBE_NAME
                && f.meta.linkage == Linkage::Internal
                && f.sig.params.is_empty()
                && f.sig.returns.as_slice() == [TypeId::I32]
            {
                f.meta.linkage = Linkage::External;
                promoted_x86_v3_probe = true;
            }
        }
        for (di, d) in im.ir.data_objects.iter_mut().enumerate() {
            let did = DataId::from_usize(di);
            if d.name == X86_V3_STATE_NAME
                && d.linkage == Linkage::Internal
                && d.section == DataSection::Bss
                && d.bytes.len() == 4
                && d.relocs.is_empty()
                && !im.meta.extern_data.contains(&did)
            {
                d.linkage = Linkage::External;
                promoted_x86_v3_state = true;
            }
        }
    }

    disambiguate_internal_symbols_inner(&mut inputs, false);
    let (mut merged_ir, merged_meta) = merge_lto_modules_inner(inputs, Some(external_roots), true)?;
    if promoted_x86_v3_probe {
        for f in &mut merged_ir.functions {
            if f.name == X86_V3_PROBE_NAME {
                f.meta.linkage = Linkage::Internal;
                f.meta.visibility = Visibility::Hidden;
            }
        }
    }
    if promoted_x86_v3_state {
        for d in &mut merged_ir.data_objects {
            if d.name == X86_V3_STATE_NAME {
                d.linkage = Linkage::Internal;
                d.visibility = Visibility::Hidden;
            }
        }
    }
    Ok((merged_ir, merged_meta))
}

/// Counts `Opcode::Invoke` terminators in `f`, fast-skipping functions without any calls.
#[inline]
pub(super) fn count_function_invokes(f: &Function) -> usize {
    if f.aux_calls.is_empty() {
        return 0;
    }
    f.blocks
        .iter()
        .filter(|b| {
            !b.last_inst.is_invalid() && f.insts[b.last_inst.index()].op == Opcode::Invoke
        })
        .count()
}

/// Runs [`merge_post_late_partitions`] followed by a single whole-program
/// `BisimulationIcfPass` (preserving `used_symbols`, `fn_link_sections`, and `fn_aligns`)
/// and whole-program GC / re-internalization across the merged FatLTO module.
pub fn merge_and_icf_post_late_partitions(
    partitions: Vec<(Module, WzModuleMeta)>,
    external_roots: &HashSet<String>,
    ext_roots_fx: &FxHashSet<String>,
    opt_level: OptLevel,
    threads: usize,
) -> Result<(Module, WzModuleMeta), String> {
    let (mut merged_ir, mut merged_meta) = merge_post_late_partitions(partitions, external_roots)?;
    if opt_level != OptLevel::None {
        let has_meta = !merged_meta.used_symbols.is_empty()
            || !merged_meta.fn_link_sections.is_empty()
            || !merged_meta.fn_aligns.is_empty()
            || !merged_meta.dllimport_funcs.is_empty()
            || !merged_meta.dllexport_funcs.is_empty()
            || !merged_meta.dllexport_func_aliases.is_empty();
        let mut saved_sections: Vec<(String, String)> = Vec::new();
        let mut saved_aligns: Vec<(String, u32)> = Vec::new();
        let mut saved_dllexports: Vec<String> = Vec::new();
        let mut saved_dllimports: Vec<String> = Vec::new();
        let mut pinned_names: FxHashSet<String> = FxHashSet::default();
        if has_meta {
            let used_set: HashSet<&str> =
                merged_meta.used_symbols.iter().map(String::as_str).collect();
            for func in &mut merged_ir.functions {
                let mut pin = used_set.contains(func.name.as_str());
                if let Some(sec) = merged_meta.fn_link_sections.get(&func.id) {
                    saved_sections.push((func.name.clone(), sec.clone()));
                    pin = true;
                }
                if let Some(&align) = merged_meta.fn_aligns.get(&func.id) {
                    saved_aligns.push((func.name.clone(), align));
                    pin = true;
                }
                if merged_meta.dllexport_funcs.contains(&func.id) {
                    saved_dllexports.push(func.name.clone());
                    if is_local_linkage(func.meta.linkage) {
                        pin = true;
                    }
                }
                if pin && !func.meta.pin_identity {
                    func.meta.pin_identity = true;
                    pinned_names.insert(func.name.clone());
                }
            }
            for name in &merged_meta.dllexport_func_aliases {
                saved_dllexports.push(name.clone());
            }
            for &fid in &merged_meta.dllimport_funcs {
                match merged_ir.func_index.get(fid.index()).copied() {
                    Some(FuncEntry::Extern(ei)) => {
                        saved_dllimports.push(merged_ir.extern_funcs[ei as usize].name.clone());
                    }
                    Some(FuncEntry::Defined(fi))
                        if merged_ir.functions[fi as usize].meta.linkage
                            == Linkage::AvailableExternally =>
                    {
                        saved_dllimports.push(merged_ir.functions[fi as usize].name.clone());
                    }
                    _ => {}
                }
            }
        }
        let target = merged_ir.target;
        let icf_cfg =
            wz_opt::pipeline::OptPipelineConfig::for_level(opt_level, target)
                .with_threads(threads.max(1));
        let mut cache = wz_opt::pipeline::AnalysisCache::new();
        let invoke_res = {
            use wz_opt::pipeline::{
                FunctionAnalysisCache, FunctionPass, ModulePass, PreservedAnalyses,
            };
            // Track functions with `Invoke` terminators (fast-skipping call-free functions)
            // so post-`InvokeToCall` CFG/DSE/ADCE cleanup runs in parallel strictly on dirty
            // functions where at least one `Invoke` was rewritten to `Call`, eliminating dead
            // landing pads, cleanup stores, and stale LSDA/unwind metadata before
            // `BisimulationIcfPass`.
            let n_funcs = merged_ir.functions.len();
            let cleanup_workers = threads.clamp(1, 8).min(n_funcs.max(1));
            let use_par = cleanup_workers > 1 && n_funcs >= 256;
            let invoke_counts: Vec<(FuncId, usize)> = if use_par {
                let chunk_size = n_funcs.div_ceil(cleanup_workers);
                let funcs_ref = merged_ir.functions.as_slice();
                std::thread::scope(|scope| {
                    let handles: Vec<_> = funcs_ref
                        .chunks(chunk_size)
                        .map(|chunk| {
                            scope.spawn(move || {
                                chunk
                                    .iter()
                                    .map(|f| (f.id, count_function_invokes(f)))
                                    .collect::<Vec<_>>()
                            })
                        })
                        .collect();
                    let mut out = Vec::with_capacity(n_funcs);
                    for h in handles {
                        out.extend(h.join().expect("invoke count worker panicked"));
                    }
                    out
                })
            } else {
                merged_ir
                    .functions
                    .iter()
                    .map(|f| (f.id, count_function_invokes(f)))
                    .collect()
            };
            let has_any_invokes = invoke_counts.iter().any(|&(_, c)| c > 0);
            wz_opt::passes::InvokeToCallPass
                .run(&mut merged_ir, &icf_cfg, &mut cache, None)
                .and_then(|preserved| {
                    cache.invalidate_module(preserved);
                    if has_any_invokes {
                        let run_chunk = |funcs: &mut [Function], prev: &[(FuncId, usize)]| -> Result<bool, String> {
                            let mut chunk_dirty = false;
                            for (func, &(fid, prev_invokes)) in funcs.iter_mut().zip(prev.iter()) {
                                if prev_invokes == 0 || func.id != fid {
                                    continue;
                                }
                                let cur_invokes = count_function_invokes(func);
                                if cur_invokes >= prev_invokes {
                                    continue;
                                }
                                chunk_dirty = true;
                                let mut fn_cache = FunctionAnalysisCache::new();
                                let p1 = wz_opt::passes::CfgSimplifyPass.run(
                                    func,
                                    None,
                                    &icf_cfg,
                                    &mut fn_cache,
                                )?;
                                fn_cache.invalidate(p1);
                                let _p2 = wz_opt::passes::DseAdcePass.run(
                                    func,
                                    None,
                                    &icf_cfg,
                                    &mut fn_cache,
                                )?;
                            }
                            Ok(chunk_dirty)
                        };
                        let any_dirty = if use_par && merged_ir.functions.len() == invoke_counts.len() {
                            let chunk_size = merged_ir.functions.len().div_ceil(cleanup_workers);
                            let cfg_ref = &icf_cfg;
                            let prev_ref = invoke_counts.as_slice();
                            let chunk_results: Vec<Result<bool, String>> =
                                std::thread::scope(|scope| {
                                    let handles: Vec<_> = merged_ir
                                        .functions
                                        .chunks_mut(chunk_size)
                                        .zip(prev_ref.chunks(chunk_size))
                                        .map(|(f_chunk, p_chunk)| {
                                            scope.spawn(move || {
                                                let mut chunk_dirty = false;
                                                for (func, &(fid, prev_invokes)) in
                                                    f_chunk.iter_mut().zip(p_chunk.iter())
                                                {
                                                    if prev_invokes == 0 || func.id != fid {
                                                        continue;
                                                    }
                                                    let cur_invokes = count_function_invokes(func);
                                                    if cur_invokes >= prev_invokes {
                                                        continue;
                                                    }
                                                    chunk_dirty = true;
                                                    let mut fn_cache =
                                                        FunctionAnalysisCache::new();
                                                    let p1 = wz_opt::passes::CfgSimplifyPass.run(
                                                        func,
                                                        None,
                                                        cfg_ref,
                                                        &mut fn_cache,
                                                    )?;
                                                    fn_cache.invalidate(p1);
                                                    let _p2 = wz_opt::passes::DseAdcePass.run(
                                                        func,
                                                        None,
                                                        cfg_ref,
                                                        &mut fn_cache,
                                                    )?;
                                                }
                                                Ok(chunk_dirty)
                                            })
                                        })
                                        .collect();
                                    handles
                                        .into_iter()
                                        .map(|h| {
                                            h.join().expect("invoke cleanup worker panicked")
                                        })
                                        .collect()
                                });
                            let mut dirty = false;
                            for res in chunk_results {
                                dirty |= res?;
                            }
                            dirty
                        } else {
                            run_chunk(&mut merged_ir.functions, &invoke_counts)?
                        };
                        if any_dirty {
                            cache.invalidate_module(PreservedAnalyses::NONE);
                        }
                    }
                    Ok(())
                })
        };
        let icf_res = invoke_res.and_then(|()| {
            use wz_opt::pipeline::{ModulePass, PreservedAnalyses};
            // Drop dead landing-pad/drop helpers exposed by `InvokeToCallPass` + dirty
            // CFG/DSE/ADCE (and stale items from `AvailableExternally` resolution) and
            // refresh `unnamed_addr` before `BisimulationIcfPass` so newly non-address-taken
            // functions can be folded cleanly.
            let pre_icf_meta = std::mem::take(&mut merged_meta);
            let pre_icf_ir = std::mem::replace(&mut merged_ir, Module::new(target));
            let mut pre_single = [(pre_icf_ir, pre_icf_meta)];
            let (pre_dropped, pre_reint) =
                gc_and_reinternalize_partitions(&mut pre_single, ext_roots_fx);
            let pre_unnamed =
                mark_partition_non_addr_taken_unnamed_addr(&mut pre_single, ext_roots_fx);
            let [(next_ir, next_meta)] = pre_single;
            merged_ir = next_ir;
            merged_meta = next_meta;
            if pre_dropped > 0 || pre_reint > 0 || pre_unnamed > 0 {
                cache.invalidate_module(PreservedAnalyses::NONE);
            }
            wz_opt::passes::BisimulationIcfPass.run(
                &mut merged_ir,
                &icf_cfg,
                &mut cache,
                None,
            )
        });
        if has_meta {
            let mut name_to_fid: FxHashMap<&str, FuncId> =
                FxHashMap::with_capacity_and_hasher(merged_ir.functions.len(), Default::default());
            for func in &mut merged_ir.functions {
                if pinned_names.contains(func.name.as_str()) {
                    func.meta.pin_identity = false;
                }
                name_to_fid.insert(func.name.as_str(), func.id);
            }
            if !saved_sections.is_empty() {
                merged_meta.fn_link_sections.clear();
                for (name, sec) in saved_sections {
                    if let Some(&fid) = name_to_fid.get(name.as_str()) {
                        merged_meta.fn_link_sections.insert(fid, sec);
                    }
                }
            }
            if !saved_aligns.is_empty() {
                merged_meta.fn_aligns.clear();
                for (name, align) in saved_aligns {
                    if let Some(&fid) = name_to_fid.get(name.as_str()) {
                        merged_meta.fn_aligns.insert(fid, align);
                    }
                }
            }
            if !saved_dllexports.is_empty()
                || !merged_meta.dllexport_funcs.is_empty()
                || !merged_meta.dllexport_func_aliases.is_empty()
            {
                let alias_names: FxHashSet<&str> =
                    merged_ir.aliases.iter().map(|a| a.name.as_str()).collect();
                merged_meta.dllexport_funcs.clear();
                merged_meta.dllexport_func_aliases.clear();
                for name in saved_dllexports {
                    if let Some(&fid) = name_to_fid.get(name.as_str()) {
                        merged_meta.dllexport_funcs.insert(fid);
                    } else if alias_names.contains(name.as_str()) {
                        merged_meta.dllexport_func_aliases.insert(name);
                    }
                }
            }
            if !saved_dllimports.is_empty() || !merged_meta.dllimport_funcs.is_empty() {
                let mut ext_by_name: FxHashMap<&str, FuncId> = merged_ir
                    .extern_funcs
                    .iter()
                    .map(|e| (e.name.as_str(), e.id))
                    .collect();
                for f in &merged_ir.functions {
                    if f.meta.linkage == Linkage::AvailableExternally {
                        ext_by_name.entry(f.name.as_str()).or_insert(f.id);
                    }
                }
                merged_meta.dllimport_funcs.clear();
                for name in saved_dllimports {
                    if let Some(&fid) = ext_by_name.get(name.as_str()) {
                        merged_meta.dllimport_funcs.insert(fid);
                    }
                }
            }
        }
        icf_res.map_err(|e| format!("post-late FatLTO global ICF failed: {e}"))?;
    }
    let mut single = [(merged_ir, merged_meta)];
    let _ = gc_and_reinternalize_partitions(&mut single, ext_roots_fx);
    let [(final_ir, final_meta)] = single;
    Ok((final_ir, final_meta))
}

pub(super) fn merge_lto_modules_inner(
    mut inputs: Vec<LtoInputModule>,
    internalize_non_roots: Option<&HashSet<String>>,
    already_disambiguated: bool,
) -> Result<(Module, WzModuleMeta), String> {
    let Some(first) = inputs.first() else {
        return Err("cannot merge empty list of LTO modules".to_owned());
    };
    let target = first.ir.target;
    if !already_disambiguated {
        disambiguate_internal_symbols(&mut inputs);
    }

    let mut merged = Module::new(target);
    let mut merged_meta = WzModuleMeta::default();

    let exp_roots: Option<HashSet<String>> = internalize_non_roots.map(|roots| {
        let mut expanded = roots.clone();
        expand_root_name_variants(&mut expanded);
        expanded
    });
    let is_root = |name: &str| exp_roots.as_ref().is_some_and(|roots| roots.contains(name));

    let mut all_used: FxHashSet<String> = FxHashSet::default();
    let mut all_dllexport_fns: FxHashSet<String> = FxHashSet::default();
    let mut all_dllexport_data: FxHashSet<String> = FxHashSet::default();
    let mut all_dllimport_fns: FxHashSet<String> = FxHashSet::default();
    let mut all_dllimport_data: FxHashSet<String> = FxHashSet::default();
    for m in &inputs {
        for sym in &m.meta.used_symbols {
            if all_used.insert(sym.clone()) {
                merged_meta.used_symbols.push(sym.clone());
            }
        }
        for &fid in &m.meta.dllexport_funcs {
            if let Some(f) = m.ir.defined_func(fid) {
                all_dllexport_fns.insert(f.name.clone());
            }
        }
        for name in &m.meta.dllexport_func_aliases {
            all_dllexport_fns.insert(name.clone());
        }
        for &fid in &m.meta.dllimport_funcs {
            match m.ir.func_index.get(fid.index()).copied() {
                Some(FuncEntry::Extern(ei)) => {
                    all_dllimport_fns.insert(m.ir.extern_funcs[ei as usize].name.clone());
                }
                Some(FuncEntry::Defined(fi))
                    if m.ir.functions[fi as usize].meta.linkage == Linkage::AvailableExternally =>
                {
                    all_dllimport_fns.insert(m.ir.functions[fi as usize].name.clone());
                }
                _ => {}
            }
        }
        for &did in &m.meta.dllexport_data {
            if let Some(d) = m.ir.data_objects.get(did.index()) {
                all_dllexport_data.insert(d.name.clone());
            }
        }
        for &did in &m.meta.dllimport_data {
            if let Some(d) = m.ir.data_objects.get(did.index()) {
                all_dllimport_data.insert(d.name.clone());
            }
        }
    }

    let total_fn_cap: usize = inputs.iter().map(|m| m.ir.functions.len()).sum();
    let total_data_cap: usize = inputs.iter().map(|m| m.ir.data_objects.len()).sum();
    let mut merged_funcs_by_name: FxHashMap<String, FuncId> =
        FxHashMap::with_capacity_and_hasher(total_fn_cap, Default::default());
    let mut merged_data_by_name: FxHashMap<String, DataId> =
        FxHashMap::with_capacity_and_hasher(total_data_cap, Default::default());

    // Pass 1: choose canonical defining source per symbol name.
    // Function priority: (is_local_mod, is_strong_external, has_body).
    let mut defined_func_sources: FxHashMap<String, (usize, usize, (bool, bool, bool))> =
        FxHashMap::with_capacity_and_hasher(total_fn_cap, Default::default());
    // Track strongest per-function `opt_level` across ODR/duplicate definitions so linking
    // a `-Os`/`-Oz` root against a `-O3`/`#[optimize(speed)]` hot dep never downgrades it.
    let mut merged_func_opt_levels: FxHashMap<String, OptLevel> =
        FxHashMap::with_capacity_and_hasher(total_fn_cap, Default::default());
    // Data priority: (!is_ext, is_local_mod, is_strong_external, non_empty_bytes).
    let mut defined_data_sources: FxHashMap<String, (usize, usize, bool, (bool, bool, bool, bool))> =
        FxHashMap::with_capacity_and_hasher(total_data_cap, Default::default());

    for (m_idx, im) in inputs.iter().enumerate() {
        let m = &im.ir;
        let alias_linkages: FxHashMap<DataId, Linkage> = im
            .meta
            .data_aliases
            .iter()
            .map(|&(aid, _, l, _)| (aid, l))
            .collect();
        for (fi, f) in m.functions.iter().enumerate() {
            if f.meta.linkage == Linkage::AvailableExternally {
                continue;
            }
            merged_func_opt_levels
                .entry(f.name.clone())
                .and_modify(|cur| *cur = prefer_higher_opt_level(*cur, f.meta.opt_level))
                .or_insert(f.meta.opt_level);
            let prio = (
                im.is_local,
                f.meta.linkage == Linkage::External,
                !f.blocks.is_empty(),
            );
            match defined_func_sources.get(&f.name) {
                None => {
                    defined_func_sources.insert(f.name.clone(), (m_idx, fi, prio));
                }
                Some(&(_, _, prev_prio)) if prio > prev_prio => {
                    defined_func_sources.insert(f.name.clone(), (m_idx, fi, prio));
                }
                _ => {}
            }
        }
        for (di, d) in m.data_objects.iter().enumerate() {
            let did = DataId::from_usize(di);
            let is_alias = alias_linkages.contains_key(&did);
            let is_ext = (im.meta.extern_data.contains(&did) && !is_alias)
                || d.linkage == Linkage::AvailableExternally;
            let eff_link = alias_linkages.get(&did).copied().unwrap_or(d.linkage);
            let prio = (
                !is_ext,
                im.is_local,
                eff_link == Linkage::External,
                is_alias || !d.bytes.is_empty() || !d.relocs.is_empty(),
            );
            match defined_data_sources.get(&d.name) {
                None => {
                    defined_data_sources.insert(d.name.clone(), (m_idx, di, is_ext, prio));
                }
                Some(&(_, _, _, prev_prio)) if prio > prev_prio => {
                    defined_data_sources.insert(d.name.clone(), (m_idx, di, is_ext, prio));
                }
                _ => {}
            }
        }
        merged.global_asm.extend(m.global_asm.iter().cloned());
    }

    // Reserve merged FuncIds.
    merged.functions.reserve(defined_func_sources.len());
    for (m_idx, im) in inputs.iter().enumerate() {
        for (fi, f) in im.ir.functions.iter().enumerate() {
            if defined_func_sources
                .get(&f.name)
                .is_some_and(|&(sm, sfi, _)| (sm, sfi) == (m_idx, fi))
            {
                let new_id = merged.define_function(
                    String::new(),
                    Signature::new(Vec::new(), Vec::new(), f.sig.calling_conv),
                    None,
                );
                merged_funcs_by_name.insert(f.name.clone(), new_id);
                if let Some(sec) = im.meta.fn_link_sections.get(&f.id) {
                    merged_meta.fn_link_sections.insert(new_id, sec.clone());
                }
                if let Some(&align) = im.meta.fn_aligns.get(&f.id) {
                    merged_meta.fn_aligns.insert(new_id, align);
                }
                if all_dllexport_fns.contains(&f.name) {
                    merged_meta.dllexport_funcs.insert(new_id);
                }
            }
        }
    }

    // Register canonical function aliases.
    let mut alias_sources: FxHashMap<String, (usize, usize)> = FxHashMap::default();
    for (m_idx, im) in inputs.iter().enumerate() {
        for (ai, alias) in im.ir.aliases.iter().enumerate() {
            if alias.linkage == Linkage::AvailableExternally
                || defined_func_sources.contains_key(&alias.name)
                || alias_sources.contains_key(&alias.name)
            {
                continue;
            }
            if let Some(target_fn) = im.ir.defined_func(alias.target)
                && let Some(&merged_target) = merged_funcs_by_name.get(&target_fn.name)
            {
                alias_sources.insert(alias.name.clone(), (m_idx, ai));
                merged_funcs_by_name.insert(alias.name.clone(), merged_target);
            }
        }
    }

    // Reserve merged DataIds, moving `d.bytes` out instead of deep-cloning static payloads.
    let mut merged_data_alias_ids: FxHashSet<DataId> = FxHashSet::default();
    merged.data_objects.reserve(defined_data_sources.len());
    for (m_idx, im) in inputs.iter_mut().enumerate() {
        let alias_ids: FxHashSet<DataId> = im
            .meta
            .data_aliases
            .iter()
            .map(|&(aid, _, _, _)| aid)
            .collect();
        for (di, d) in im.ir.data_objects.iter_mut().enumerate() {
            if defined_data_sources
                .get(&d.name)
                .is_some_and(|&(sm, sdi, _, _)| (sm, sdi) == (m_idx, di))
            {
                let old_did = DataId::from_usize(di);
                let is_ext = defined_data_sources[&d.name].2;
                let is_alias = !is_ext && alias_ids.contains(&old_did);
                let new_id = DataId::from_usize(merged.data_objects.len());
                let mut linkage = d.linkage;
                if exp_roots.is_some()
                    && !is_ext
                    && !is_root(&d.name)
                    && !all_used.contains(&d.name)
                    && !all_dllexport_data.contains(&d.name)
                    && !im
                        .meta
                        .data_link_sections
                        .get(&old_did)
                        .is_some_and(|s| is_root_link_section(s))
                    && matches!(
                        linkage,
                        Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
                    )
                {
                    linkage = Linkage::Internal;
                }
                let moved = DataObject {
                    id: new_id,
                    name: d.name.clone(),
                    align: d.align,
                    section: d.section,
                    linkage,
                    visibility: d.visibility,
                    writable: d.writable,
                    bytes: std::mem::take(&mut d.bytes),
                    relocs: Vec::new(),
                };
                merged.data_objects.push(moved);
                if is_ext || is_alias {
                    merged_meta.extern_data.insert(new_id);
                }
                if is_alias {
                    merged_data_alias_ids.insert(new_id);
                }
                if !is_ext && all_dllexport_data.contains(&d.name) {
                    merged_meta.dllexport_data.insert(new_id);
                } else if is_ext && !is_alias && all_dllimport_data.contains(&d.name) {
                    // Only truly external data retains `dllimport`; if another module in this
                    // LTO unit defined `d.name`, `is_ext` is false so local definitions bind directly.
                    merged_meta.dllimport_data.insert(new_id);
                }
                if let Some(sec) = im.meta.data_link_sections.get(&old_did) {
                    merged_meta.data_link_sections.insert(new_id, sec.clone());
                }
                merged_data_by_name.insert(d.name.clone(), new_id);
            }
        }
    }

    // Pass 2: build per-module remap tables.
    let mut func_remaps: Vec<Vec<FuncId>> = Vec::with_capacity(inputs.len());
    let mut data_remaps: Vec<Vec<DataId>> = Vec::with_capacity(inputs.len());
    for im in &inputs {
        let m = &im.ir;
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
                let (sig, linkage, visibility, import_module) = match *entry {
                    FuncEntry::Extern(ei) => {
                        let ext = &m.extern_funcs[ei as usize];
                        (&ext.sig, ext.linkage, ext.visibility, ext.import_module.as_deref())
                    }
                    FuncEntry::Defined(fi) => {
                        let df = &m.functions[fi as usize];
                        (&df.sig, Linkage::External, df.meta.visibility, None)
                    }
                };
                let new_id = merged.declare_extern_func(name.clone(), sig.clone());
                if let FuncEntry::Extern(new_ei) = merged.func_index[new_id.index()] {
                    merged.extern_funcs[new_ei as usize].linkage = linkage;
                    merged.extern_funcs[new_ei as usize].visibility = visibility;
                    merged.extern_funcs[new_ei as usize].import_module =
                        import_module.map(str::to_owned);
                }
                // Only symbols that remain truly external across the merged LTO unit keep `dllimport`;
                // any symbol satisfied by a local definition/alias in `merged_funcs_by_name` is called directly.
                if all_dllimport_fns.contains(name) {
                    merged_meta.dllimport_funcs.insert(new_id);
                }
                merged_funcs_by_name.insert(name.clone(), new_id);
                new_id
            };
            f_map.push(target_id);
        }
        func_remaps.push(f_map);

        let mut d_map = Vec::with_capacity(m.data_objects.len());
        for d in &m.data_objects {
            d_map.push(merged_data_by_name[&d.name]);
        }
        data_remaps.push(d_map);
    }

    // Pass 3: populate remapped data relocs, data aliases, function bodies (moved in-place), and function aliases.
    for (m_idx, im) in inputs.iter_mut().enumerate() {
        let m = &mut im.ir;
        let f_map = &func_remaps[m_idx];
        let d_map = &data_remaps[m_idx];

        for (di, d) in m.data_objects.iter().enumerate() {
            if defined_data_sources
                .get(&d.name)
                .is_some_and(|&(sm, sdi, _, _)| (sm, sdi) == (m_idx, di))
            {
                let target_id = d_map[di];
                merged.data_objects[target_id.index()].relocs = d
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

        for &(alias_did, target_did, mut alias_link, alias_vis) in &im.meta.data_aliases {
            if alias_did.index() >= m.data_objects.len()
                || target_did.index() >= m.data_objects.len()
            {
                continue;
            }
            let alias_name = &m.data_objects[alias_did.index()].name;
            if !defined_data_sources
                .get(alias_name)
                .is_some_and(|&(sm, sdi, is_ext, _)| (sm, sdi) == (m_idx, alias_did.index()) && !is_ext)
            {
                continue;
            }
            let new_alias = d_map[alias_did.index()];
            let new_target = d_map[target_did.index()];
            if !merged_data_alias_ids.contains(&new_alias)
                || (merged_meta.extern_data.contains(&new_target)
                    && !merged_data_alias_ids.contains(&new_target))
            {
                continue;
            }
            if exp_roots.is_some()
                && !is_root(alias_name)
                && !all_used.contains(alias_name)
                && !all_dllexport_data.contains(alias_name)
                && matches!(
                    alias_link,
                    Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
                )
            {
                alias_link = Linkage::Internal;
            }
            merged_meta
                .data_aliases
                .push((new_alias, new_target, alias_link, alias_vis));
        }

        for (fi, f) in m.functions.iter_mut().enumerate() {
            if defined_func_sources
                .get(&f.name)
                .is_none_or(|&(sm, sfi, _)| (sm, sfi) != (m_idx, fi))
            {
                continue;
            }
            let target_fid = merged_funcs_by_name[&f.name];
            let orig_id = f.id;
            let mut remapped = std::mem::replace(
                f,
                Function::new(
                    orig_id,
                    String::new(),
                    Signature::new(Vec::new(), Vec::new(), CallingConv::C),
                    FunctionMeta::new(target.features),
                ),
            );
            remapped.id = target_fid;
            if let Some(&best_opt) = merged_func_opt_levels.get(&remapped.name)
                && remapped.meta.opt_level != OptLevel::None
            {
                remapped.meta.opt_level =
                    prefer_higher_opt_level(remapped.meta.opt_level, best_opt);
            }
            remapped.compact_aux_tables();
            remap_function_globals(&mut remapped, f_map, d_map);

            if exp_roots.is_some()
                && !is_root(&remapped.name)
                && !all_used.contains(&remapped.name)
                && !all_dllexport_fns.contains(&remapped.name)
                && !im
                    .meta
                    .fn_link_sections
                    .get(&orig_id)
                    .is_some_and(|s| is_root_link_section(s))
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
            if exp_roots.is_some()
                && !is_root(&alias.name)
                && !all_used.contains(&alias.name)
                && !all_dllexport_fns.contains(&alias.name)
                && matches!(
                    linkage,
                    Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
                )
            {
                linkage = Linkage::Internal;
            }
            if all_dllexport_fns.contains(&alias.name) {
                merged_meta.dllexport_func_aliases.insert(alias.name.clone());
            }
            merged.aliases.push(FuncAlias {
                name: alias.name.clone(),
                target: target_fid,
                linkage,
                visibility: alias.visibility,
            });
        }
    }

    Ok((merged, merged_meta))
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub(super) enum ReachItem {
    Func(usize, usize),    // (mod_idx, fi in ir.functions)
    FnAlias(usize, usize), // (mod_idx, ai in ir.aliases)
    Data(usize, usize),    // (mod_idx, di in ir.data_objects)
}

pub(super) fn root_name_variants(name: &str) -> impl Iterator<Item = &str> {
    let stripped_v = name.strip_prefix('\x01');
    let base = stripped_v.unwrap_or(name);
    let stripped_u = base.strip_prefix('_');
    let stripped_imp = base.strip_prefix("__imp_");
    [Some(name), stripped_v, stripped_u, stripped_imp]
        .into_iter()
        .flatten()
}

/// Expands `roots` in place with platform-undecorated variants (`\x01`, leading `_` on
/// Mach-O/i686, and leading `__imp_` on COFF) so `HashSet::contains` matches IR symbol names.
pub fn expand_root_name_variants(roots: &mut HashSet<String>) {
    let extras: Vec<String> = roots
        .iter()
        .flat_map(|r| root_name_variants(r).map(str::to_owned).collect::<Vec<_>>())
        .collect();
    roots.extend(extras);
}

/// Runs demand-driven cross-crate reachability starting from `external_roots`,
/// `used_symbols`, and custom/init linker sections, assigns a single canonical owner
/// for every global symbol, and compacts away all unreachable functions, data objects,
/// and empty modules.
pub fn select_reachable_modules(
    inputs: Vec<LtoInputModule>,
    external_roots: &HashSet<String>,
) -> Vec<LtoInputModule> {
    select_reachable_modules_with_dedup(inputs, external_roots, true)
}

/// Same as [`select_reachable_modules`], optionally deferring cross-module function
/// deduplication (so LTO callers can strip dead functions first, run `optimize_pre_lto`,
/// and then call [`dedup_identical_functions`] over the simplified live functions).
pub fn select_reachable_modules_with_dedup(
    inputs: Vec<LtoInputModule>,
    external_roots: &HashSet<String>,
    run_dedup: bool,
) -> Vec<LtoInputModule> {
    select_with_body_check(inputs, external_roots, run_dedup, &[])
        .expect("fully decoded input cannot contain skipped bodies")
}

/// A stale or incomplete summary must never turn a reachable definition into an
/// empty body. Return None to retry eagerly before optimizing or emitting anything.
pub(super) fn select_with_body_check(
    mut inputs: Vec<LtoInputModule>,
    external_roots: &HashSet<String>,
    run_dedup: bool,
    skipped: &[Vec<bool>],
) -> Option<Vec<LtoInputModule>> {
    if inputs.is_empty() {
        return Some(Vec::new());
    }
    // -O0 structural dedup inspects bodies before this traversal.
    debug_assert!(!run_dedup || skipped.is_empty());
    disambiguate_internal_symbols_inner(&mut inputs, run_dedup);
    super::named_functions::refer_to_functions(&mut inputs);

    // Build canonical global ownership maps.
    let mut fn_owner: FxHashMap<String, (usize, usize, (bool, bool, bool))> = FxHashMap::default();
    let mut fn_alias_owner: FxHashMap<String, (usize, usize)> = FxHashMap::default();
    let mut data_owner: FxHashMap<String, (usize, usize, (bool, bool, bool))> = FxHashMap::default();
    let mut data_alias_targets: Vec<FxHashMap<DataId, DataId>> = Vec::with_capacity(inputs.len());
    let mut data_alias_links: Vec<FxHashMap<DataId, Linkage>> = Vec::with_capacity(inputs.len());

    for (m_idx, im) in inputs.iter().enumerate() {
        let mut at = FxHashMap::default();
        let mut al = FxHashMap::default();
        for &(aid, tid, l, _) in &im.meta.data_aliases {
            at.insert(aid, tid);
            al.insert(aid, l);
        }
        for (fi, f) in im.ir.functions.iter().enumerate() {
            if is_local_linkage(f.meta.linkage) || f.meta.linkage == Linkage::AvailableExternally {
                continue;
            }
            let prio = (
                im.is_local,
                f.meta.linkage == Linkage::External,
                !f.blocks.is_empty(),
            );
            match fn_owner.get(&f.name) {
                None => {
                    fn_owner.insert(f.name.clone(), (m_idx, fi, prio));
                }
                Some(&(_, _, prev)) if prio > prev => {
                    fn_owner.insert(f.name.clone(), (m_idx, fi, prio));
                }
                _ => {}
            }
        }
        for (di, d) in im.ir.data_objects.iter().enumerate() {
            let did = DataId::from_usize(di);
            let is_alias = al.contains_key(&did);
            if is_alias
                || im.meta.extern_data.contains(&did)
                || d.linkage == Linkage::AvailableExternally
            {
                continue;
            }
            if is_local_linkage(d.linkage) {
                continue;
            }
            let prio = (
                im.is_local,
                d.linkage == Linkage::External,
                !d.bytes.is_empty() || !d.relocs.is_empty(),
            );
            match data_owner.get(&d.name) {
                None => {
                    data_owner.insert(d.name.clone(), (m_idx, di, prio));
                }
                Some(&(_, _, prev)) if prio > prev => {
                    data_owner.insert(d.name.clone(), (m_idx, di, prio));
                }
                _ => {}
            }
        }
        data_alias_targets.push(at);
        data_alias_links.push(al);
    }

    // Register real `data_alias` definitions only when their target data object is owned
    // by this exact module so `wz-obj` never emits a `SymbolAlias` targeting an extern.
    for (m_idx, im) in inputs.iter().enumerate() {
        for &(aid, tid, alias_link, _) in &im.meta.data_aliases {
            if is_local_linkage(alias_link)
                || alias_link == Linkage::AvailableExternally
                || aid.index() >= im.ir.data_objects.len()
                || tid.index() >= im.ir.data_objects.len()
            {
                continue;
            }
            let alias_name = &im.ir.data_objects[aid.index()].name;
            if data_owner.contains_key(alias_name) {
                continue;
            }
            let td = &im.ir.data_objects[tid.index()];
            let target_is_true_ext = im.meta.extern_data.contains(&tid)
                && !data_alias_links[m_idx].contains_key(&tid);
            let target_owned_here = !target_is_true_ext
                && (is_local_linkage(td.linkage)
                    || data_owner
                        .get(&td.name)
                        .is_some_and(|&(om, odi, _)| (om, odi) == (m_idx, tid.index())));
            if target_owned_here {
                let prio = (im.is_local, alias_link == Linkage::External, true);
                data_owner.insert(alias_name.clone(), (m_idx, aid.index(), prio));
            }
        }
    }

    for (m_idx, im) in inputs.iter().enumerate() {
        for (ai, alias) in im.ir.aliases.iter().enumerate() {
            if is_local_linkage(alias.linkage)
                || alias.linkage == Linkage::AvailableExternally
                || fn_owner.contains_key(&alias.name)
                || fn_alias_owner.contains_key(&alias.name)
            {
                continue;
            }
            // Only register a global function alias when its target definition is owned
            // by this exact module so `wz-obj` never sees a `SymbolAlias` pointing at an extern.
            let target_owned_here = match im.ir.func_index.get(alias.target.index()).copied() {
                Some(FuncEntry::Defined(tfi)) => {
                    let tf = &im.ir.functions[tfi as usize];
                    is_local_linkage(tf.meta.linkage)
                        || fn_owner
                            .get(&tf.name)
                            .is_some_and(|&(om, ofi, _)| (om, ofi) == (m_idx, tfi as usize))
                }
                _ => false,
            };
            if target_owned_here {
                fn_alias_owner.insert(alias.name.clone(), (m_idx, ai));
            }
        }
    }

    let mut live_funcs: Vec<FxHashSet<usize>> = vec![FxHashSet::default(); inputs.len()];
    let mut live_fn_aliases: Vec<FxHashSet<usize>> = vec![FxHashSet::default(); inputs.len()];
    let mut live_data: Vec<FxHashSet<usize>> = vec![FxHashSet::default(); inputs.len()];
    let mut queue: VecDeque<ReachItem> = VecDeque::new();

    let enqueue = |item: ReachItem,
                   live_funcs: &mut [FxHashSet<usize>],
                   live_fn_aliases: &mut [FxHashSet<usize>],
                   live_data: &mut [FxHashSet<usize>],
                   queue: &mut VecDeque<ReachItem>| {
        let added = match item {
            ReachItem::Func(m, fi) => live_funcs[m].insert(fi),
            ReachItem::FnAlias(m, ai) => live_fn_aliases[m].insert(ai),
            ReachItem::Data(m, di) => live_data[m].insert(di),
        };
        if added {
            queue.push_back(item);
        }
    };

    // Seed global roots.
    for root in external_roots {
        for cand in root_name_variants(root) {
            if let Some(&(m, fi, _)) = fn_owner.get(cand) {
                enqueue(
                    ReachItem::Func(m, fi),
                    &mut live_funcs,
                    &mut live_fn_aliases,
                    &mut live_data,
                    &mut queue,
                );
            }
            if let Some(&(m, ai)) = fn_alias_owner.get(cand) {
                enqueue(
                    ReachItem::FnAlias(m, ai),
                    &mut live_funcs,
                    &mut live_fn_aliases,
                    &mut live_data,
                    &mut queue,
                );
            }
            if let Some(&(m, di, _)) = data_owner.get(cand) {
                enqueue(
                    ReachItem::Data(m, di),
                    &mut live_funcs,
                    &mut live_fn_aliases,
                    &mut live_data,
                    &mut queue,
                );
            }
        }
    }

    // Seed per-module `used_symbols`, `dllexport_*`, custom/init linker sections, and
    // intrinsic root data sections (`InitArray`, `PgoCnt`, `PgoMeta`, matching `gc.rs`).
    for (m_idx, im) in inputs.iter().enumerate() {
        let used: HashSet<&str> = im.meta.used_symbols.iter().map(String::as_str).collect();
        if !used.is_empty()
            || !im.meta.fn_link_sections.is_empty()
            || !im.meta.dllexport_funcs.is_empty()
            || !im.meta.dllexport_func_aliases.is_empty()
        {
            for (fi, f) in im.ir.functions.iter().enumerate() {
                let sec_root = im
                    .meta
                    .fn_link_sections
                    .get(&f.id)
                    .is_some_and(|s| is_root_link_section(s));
                if used.contains(f.name.as_str())
                    || sec_root
                    || im.meta.dllexport_funcs.contains(&f.id)
                {
                    if let Some(&(om, ofi, _)) = fn_owner.get(&f.name)
                        && !is_local_linkage(f.meta.linkage)
                    {
                        enqueue(
                            ReachItem::Func(om, ofi),
                            &mut live_funcs,
                            &mut live_fn_aliases,
                            &mut live_data,
                            &mut queue,
                        );
                    } else {
                        enqueue(
                            ReachItem::Func(m_idx, fi),
                            &mut live_funcs,
                            &mut live_fn_aliases,
                            &mut live_data,
                            &mut queue,
                        );
                    }
                }
            }
            for (ai, a) in im.ir.aliases.iter().enumerate() {
                if used.contains(a.name.as_str())
                    || im.meta.dllexport_func_aliases.contains(&a.name)
                {
                    if let Some(&(om, oai)) = fn_alias_owner.get(&a.name)
                        && !is_local_linkage(a.linkage)
                    {
                        enqueue(
                            ReachItem::FnAlias(om, oai),
                            &mut live_funcs,
                            &mut live_fn_aliases,
                            &mut live_data,
                            &mut queue,
                        );
                    } else {
                        enqueue(
                            ReachItem::FnAlias(m_idx, ai),
                            &mut live_funcs,
                            &mut live_fn_aliases,
                            &mut live_data,
                            &mut queue,
                        );
                    }
                }
            }
        }
        for (di, d) in im.ir.data_objects.iter().enumerate() {
            let did = DataId::from_usize(di);
            let is_alias = data_alias_links[m_idx].contains_key(&did);
            if (im.meta.extern_data.contains(&did) && !is_alias)
                || d.linkage == Linkage::AvailableExternally
            {
                continue;
            }
            let sec_root = matches!(
                d.section,
                DataSection::InitArray | DataSection::PgoCnt | DataSection::PgoMeta
            ) || im
                .meta
                .data_link_sections
                .get(&did)
                .is_some_and(|s| is_root_link_section(s));
            if used.contains(d.name.as_str())
                || sec_root
                || im.meta.dllexport_data.contains(&did)
            {
                let eff_link = data_alias_links[m_idx]
                    .get(&did)
                    .copied()
                    .unwrap_or(d.linkage);
                if let Some(&(om, odi, _)) = data_owner.get(&d.name)
                    && !is_local_linkage(eff_link)
                {
                    enqueue(
                        ReachItem::Data(om, odi),
                        &mut live_funcs,
                        &mut live_fn_aliases,
                        &mut live_data,
                        &mut queue,
                    );
                } else {
                    enqueue(
                        ReachItem::Data(m_idx, di),
                        &mut live_funcs,
                        &mut live_fn_aliases,
                        &mut live_data,
                        &mut queue,
                    );
                }
            }
        }
    }

    // Helper: resolve a FuncId reference originating in module `m_idx`.
    let resolve_fn = |m_idx: usize,
                      fid: FuncId,
                      inputs: &[LtoInputModule],
                      live_funcs: &mut [FxHashSet<usize>],
                      live_fn_aliases: &mut [FxHashSet<usize>],
                      live_data: &mut [FxHashSet<usize>],
                      queue: &mut VecDeque<ReachItem>| {
        let m = &inputs[m_idx].ir;
        let Some(entry) = m.func_index.get(fid.index()).copied() else {
            return;
        };
        match entry {
            FuncEntry::Defined(fi) => {
                let f = &m.functions[fi as usize];
                if !is_local_linkage(f.meta.linkage)
                    && let Some(&(om, ofi, _)) = fn_owner.get(&f.name)
                {
                    enqueue(
                        ReachItem::Func(om, ofi),
                        live_funcs,
                        live_fn_aliases,
                        live_data,
                        queue,
                    );
                } else {
                    enqueue(
                        ReachItem::Func(m_idx, fi as usize),
                        live_funcs,
                        live_fn_aliases,
                        live_data,
                        queue,
                    );
                }
            }
            FuncEntry::Extern(ei) => {
                let name = &m.extern_funcs[ei as usize].name;
                if let Some(&(om, ofi, _)) = fn_owner.get(name) {
                    enqueue(
                        ReachItem::Func(om, ofi),
                        live_funcs,
                        live_fn_aliases,
                        live_data,
                        queue,
                    );
                } else if let Some(&(om, oai)) = fn_alias_owner.get(name) {
                    enqueue(
                        ReachItem::FnAlias(om, oai),
                        live_funcs,
                        live_fn_aliases,
                        live_data,
                        queue,
                    );
                }
            }
        }
    };

    // Helper: resolve a DataId reference originating in module `m_idx`.
    let resolve_data = |m_idx: usize,
                        did: DataId,
                        inputs: &[LtoInputModule],
                        live_funcs: &mut [FxHashSet<usize>],
                        live_fn_aliases: &mut [FxHashSet<usize>],
                        live_data: &mut [FxHashSet<usize>],
                        queue: &mut VecDeque<ReachItem>| {
        let im = &inputs[m_idx];
        let Some(d) = im.ir.data_objects.get(did.index()) else {
            return;
        };
        let is_alias = data_alias_links[m_idx].contains_key(&did);
        let is_ext = (im.meta.extern_data.contains(&did) && !is_alias)
            || d.linkage == Linkage::AvailableExternally;
        if is_ext {
            if let Some(&(om, odi, _)) = data_owner.get(&d.name) {
                enqueue(
                    ReachItem::Data(om, odi),
                    live_funcs,
                    live_fn_aliases,
                    live_data,
                    queue,
                );
            }
            return;
        }
        let eff_link = data_alias_links[m_idx]
            .get(&did)
            .copied()
            .unwrap_or(d.linkage);
        if !is_local_linkage(eff_link)
            && let Some(&(om, odi, _)) = data_owner.get(&d.name)
            && (om, odi) != (m_idx, did.index())
        {
            enqueue(
                ReachItem::Data(om, odi),
                live_funcs,
                live_fn_aliases,
                live_data,
                queue,
            );
            return;
        }
        enqueue(
            ReachItem::Data(m_idx, did.index()),
            live_funcs,
            live_fn_aliases,
            live_data,
            queue,
        );
    };

    while let Some(item) = queue.pop_front() {
        match item {
            ReachItem::Func(m_idx, fi) => {
                if skipped.get(m_idx).and_then(|mask| mask.get(fi)) == Some(&true) {
                    return None;
                }
                let func = &inputs[m_idx].ir.functions[fi];
                let (direct_fids, addr_fids, ref_dids) = collect_function_global_refs(func);
                for fid in direct_fids.into_iter().chain(addr_fids) {
                    resolve_fn(
                        m_idx,
                        fid,
                        &inputs,
                        &mut live_funcs,
                        &mut live_fn_aliases,
                        &mut live_data,
                        &mut queue,
                    );
                }
                for did in ref_dids {
                    resolve_data(
                        m_idx,
                        did,
                        &inputs,
                        &mut live_funcs,
                        &mut live_fn_aliases,
                        &mut live_data,
                        &mut queue,
                    );
                }
            }
            ReachItem::FnAlias(m_idx, ai) => {
                let target_fid = inputs[m_idx].ir.aliases[ai].target;
                resolve_fn(
                    m_idx,
                    target_fid,
                    &inputs,
                    &mut live_funcs,
                    &mut live_fn_aliases,
                    &mut live_data,
                    &mut queue,
                );
            }
            ReachItem::Data(m_idx, di) => {
                let did = DataId::from_usize(di);
                if let Some(&target_did) = data_alias_targets[m_idx].get(&did) {
                    resolve_data(
                        m_idx,
                        target_did,
                        &inputs,
                        &mut live_funcs,
                        &mut live_fn_aliases,
                        &mut live_data,
                        &mut queue,
                    );
                }
                let relocs: Vec<GlobalRef> = inputs[m_idx].ir.data_objects[di]
                    .relocs
                    .iter()
                    .map(|r| r.target)
                    .collect();
                for target in relocs {
                    match target {
                        GlobalRef::Func(fid) => resolve_fn(
                            m_idx,
                            fid,
                            &inputs,
                            &mut live_funcs,
                            &mut live_fn_aliases,
                            &mut live_data,
                            &mut queue,
                        ),
                        GlobalRef::Data(tdid) => resolve_data(
                            m_idx,
                            tdid,
                            &inputs,
                            &mut live_funcs,
                            &mut live_fn_aliases,
                            &mut live_data,
                            &mut queue,
                        ),
                    }
                }
            }
        }
    }

    // Compact every module to ONLY its owned live definitions (demoting non-owned global
    // references to extern declarations so partitions have zero duplicate symbols).
    let mut kept = Vec::with_capacity(inputs.len());
    for (m_idx, mut im) in inputs.into_iter().enumerate() {
        let mut owned_fns: FxHashSet<usize> = FxHashSet::default();
        for &fi in &live_funcs[m_idx] {
            let f = &im.ir.functions[fi];
            if is_local_linkage(f.meta.linkage)
                || fn_owner
                    .get(&f.name)
                    .is_some_and(|&(om, ofi, _)| (om, ofi) == (m_idx, fi))
            {
                owned_fns.insert(fi);
            }
        }
        let mut owned_fn_aliases: FxHashSet<usize> = FxHashSet::default();
        for &ai in &live_fn_aliases[m_idx] {
            let a = &im.ir.aliases[ai];
            if is_local_linkage(a.linkage)
                || fn_alias_owner.get(&a.name) == Some(&(m_idx, ai))
            {
                owned_fn_aliases.insert(ai);
            }
        }
        let mut owned_data: FxHashSet<usize> = FxHashSet::default();
        for &di in &live_data[m_idx] {
            let d = &im.ir.data_objects[di];
            let did = DataId::from_usize(di);
            let is_alias = data_alias_links[m_idx].contains_key(&did);
            if (im.meta.extern_data.contains(&did) && !is_alias)
                || d.linkage == Linkage::AvailableExternally
            {
                continue;
            }
            let eff_link = data_alias_links[m_idx]
                .get(&did)
                .copied()
                .unwrap_or(d.linkage);
            if is_local_linkage(eff_link)
                || data_owner
                    .get(&d.name)
                    .is_some_and(|&(om, odi, _)| (om, odi) == (m_idx, di))
            {
                owned_data.insert(di);
            }
        }

        if owned_fns.is_empty()
            && owned_fn_aliases.is_empty()
            && owned_data.is_empty()
            && im.ir.global_asm.is_empty()
        {
            continue;
        }
        compact_single_module(
            &mut im.ir,
            &mut im.meta,
            &owned_fns,
            &owned_fn_aliases,
            &owned_data,
        );
        if !im.ir.functions.is_empty()
            || !im.ir.aliases.is_empty()
            || !im.ir.global_asm.is_empty()
            || !im.meta.data_aliases.is_empty()
            || im.ir
                .data_objects
                .iter()
                .enumerate()
                .any(|(i, _)| !im.meta.extern_data.contains(&DataId::from_usize(i)))
        {
            kept.push(im);
        }
    }
    Some(kept)
}
