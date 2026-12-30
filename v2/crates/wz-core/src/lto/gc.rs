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

/// Module-level GlobalDCE: drops all unreachable functions, aliases, and data objects from
/// a single post-optimization `(Module, WzModuleMeta)`.
///
/// When `exact_roots` is `Some(roots)` (whole-program FatLTO), only `roots`, `used_symbols`,
/// and custom/init linker sections seed reachability. When `None` (per-partition ThinLTO),
/// every non-`Internal`/`Private` definition plus `used_symbols` and custom/init sections
/// seeds reachability.
pub fn gc_dead_module_items(
    ir: &mut Module,
    meta: &mut WzModuleMeta,
    exact_roots: Option<&HashSet<String>>,
) {
    let exp_roots: Option<HashSet<String>> = exact_roots.map(|roots| {
        let mut expanded = roots.clone();
        expand_root_name_variants(&mut expanded);
        expanded
    });
    let used: HashSet<&str> = meta.used_symbols.iter().map(String::as_str).collect();
    let is_rooted = |name: &str| -> bool {
        used.contains(name) || exp_roots.as_ref().is_some_and(|roots| roots.contains(name))
    };
    let alias_links: FxHashMap<DataId, Linkage> = meta
        .data_aliases
        .iter()
        .map(|&(aid, _, l, _)| (aid, l))
        .collect();
    let alias_targets: FxHashMap<DataId, DataId> = meta
        .data_aliases
        .iter()
        .map(|&(aid, tid, _, _)| (aid, tid))
        .collect();

    let mut live_fns: FxHashSet<usize> = FxHashSet::default();
    let mut live_aliases: FxHashSet<usize> = FxHashSet::default();
    let mut live_data: FxHashSet<usize> = FxHashSet::default();
    let mut queue: VecDeque<ReachItem> = VecDeque::new();

    for (fi, f) in ir.functions.iter().enumerate() {
        let keep = f.meta.linkage != Linkage::AvailableExternally
            && (is_rooted(&f.name)
                || meta.dllexport_funcs.contains(&f.id)
                || (exact_roots.is_none() && !is_local_linkage(f.meta.linkage))
                || meta
                    .fn_link_sections
                    .get(&f.id)
                    .is_some_and(|s| is_root_link_section(s)));
        if keep && live_fns.insert(fi) {
            queue.push_back(ReachItem::Func(0, fi));
        }
    }
    for (ai, a) in ir.aliases.iter().enumerate() {
        let keep = a.linkage != Linkage::AvailableExternally
            && (is_rooted(&a.name)
                || meta.dllexport_func_aliases.contains(&a.name)
                || (exact_roots.is_none() && !is_local_linkage(a.linkage)));
        if keep && live_aliases.insert(ai) {
            queue.push_back(ReachItem::FnAlias(0, ai));
        }
    }
    for (di, d) in ir.data_objects.iter().enumerate() {
        let did = DataId::from_usize(di);
        let is_alias = alias_links.contains_key(&did);
        if (meta.extern_data.contains(&did) && !is_alias)
            || d.linkage == Linkage::AvailableExternally
        {
            continue;
        }
        let eff_link = alias_links.get(&did).copied().unwrap_or(d.linkage);
        let keep = is_rooted(&d.name)
            || meta.dllexport_data.contains(&did)
            || (exact_roots.is_none() && !is_local_linkage(eff_link))
            || matches!(
                d.section,
                DataSection::InitArray | DataSection::PgoCnt | DataSection::PgoMeta
            )
            || meta
                .data_link_sections
                .get(&did)
                .is_some_and(|s| is_root_link_section(s));
        if keep && live_data.insert(di) {
            queue.push_back(ReachItem::Data(0, di));
        }
    }

    while let Some(item) = queue.pop_front() {
        match item {
            ReachItem::Func(_, fi) => {
                let (direct_fids, addr_fids, ref_dids) =
                    collect_function_global_refs(&ir.functions[fi]);
                for fid in direct_fids.into_iter().chain(addr_fids) {
                    if let Some(FuncEntry::Defined(tfi)) = ir.func_index.get(fid.index()).copied()
                        && live_fns.insert(tfi as usize)
                    {
                        queue.push_back(ReachItem::Func(0, tfi as usize));
                    }
                }
                for did in ref_dids {
                    let is_alias = alias_links.contains_key(&did);
                    if did.index() < ir.data_objects.len()
                        && (!meta.extern_data.contains(&did) || is_alias)
                        && live_data.insert(did.index())
                    {
                        queue.push_back(ReachItem::Data(0, did.index()));
                    }
                }
            }
            ReachItem::FnAlias(_, ai) => {
                let target_fid = ir.aliases[ai].target;
                if let Some(FuncEntry::Defined(tfi)) = ir.func_index.get(target_fid.index()).copied()
                    && live_fns.insert(tfi as usize)
                {
                    queue.push_back(ReachItem::Func(0, tfi as usize));
                }
            }
            ReachItem::Data(_, di) => {
                let did = DataId::from_usize(di);
                if let Some(&tid) = alias_targets.get(&did)
                    && tid.index() < ir.data_objects.len()
                    && (!meta.extern_data.contains(&tid) || alias_links.contains_key(&tid))
                    && live_data.insert(tid.index())
                {
                    queue.push_back(ReachItem::Data(0, tid.index()));
                }
                for r in &ir.data_objects[di].relocs {
                    match r.target {
                        GlobalRef::Func(fid) => {
                            if let Some(FuncEntry::Defined(tfi)) =
                                ir.func_index.get(fid.index()).copied()
                                && live_fns.insert(tfi as usize)
                            {
                                queue.push_back(ReachItem::Func(0, tfi as usize));
                            }
                        }
                        GlobalRef::Data(tdid) => {
                            if tdid.index() < ir.data_objects.len()
                                && (!meta.extern_data.contains(&tdid)
                                    || alias_links.contains_key(&tdid))
                                && live_data.insert(tdid.index())
                            {
                                queue.push_back(ReachItem::Data(0, tdid.index()));
                            }
                        }
                    }
                }
            }
        }
    }

    let defined_data_count = (0..ir.data_objects.len())
        .filter(|&i| {
            let did = DataId::from_usize(i);
            !meta.extern_data.contains(&did) || alias_links.contains_key(&did)
        })
        .count();
    if live_fns.len() == ir.functions.len()
        && live_aliases.len() == ir.aliases.len()
        && live_data.len() == defined_data_count
    {
        return;
    }
    compact_single_module(ir, meta, &live_fns, &live_aliases, &live_data);
}

/// Whole-program post-early reachability GC and re-internalization across `partitions`.
///
/// Drops any defined function, alias, or data object no longer reachable across all
/// partitions from `external_roots`, `used_symbols`, `fn_link_sections`,
/// `data_link_sections`, `global_asm`, and aliases, and re-internalizes
/// (`Linkage::External -> Linkage::Internal`) any promoted `__wz_sfn_`/`__wzs_`/
/// `__wzdedup_` function or `__wz_sro_`/`__wzs_`/`__wz_shrod_` data object that is
/// now referenced only inside its own defining partition.
///
/// Returns `(dropped_defs, reinternalized_defs)`.
pub fn gc_and_reinternalize_partitions(
    partitions: &mut [(Module, WzModuleMeta)],
    external_roots: &FxHashSet<String>,
) -> (usize, usize) {
    if partitions.is_empty() {
        return (0, 0);
    }
    let n = partitions.len();
    let mut exp_roots: FxHashSet<String> = FxHashSet::default();
    for r in external_roots {
        for v in root_name_variants(r) {
            exp_roots.insert(v.to_owned());
        }
    }

    let mut live_fns: Vec<FxHashSet<usize>> = (0..n).map(|_| FxHashSet::default()).collect();
    let mut live_aliases: Vec<FxHashSet<usize>> = (0..n).map(|_| FxHashSet::default()).collect();
    let mut live_data: Vec<FxHashSet<usize>> = (0..n).map(|_| FxHashSet::default()).collect();
    let mut reint_fns: Vec<(usize, usize)> = Vec::new();
    let mut reint_data: Vec<(usize, usize)> = Vec::new();

    {
        let mut all_global_asm: Vec<&str> = Vec::new();
        for (ir, _) in partitions.iter() {
            for asm in &ir.global_asm {
                all_global_asm.push(asm.as_str());
            }
        }
        let in_global_asm = |name: &str| -> bool {
            !all_global_asm.is_empty()
                && root_name_variants(name)
                    .any(|v| !v.is_empty() && all_global_asm.iter().any(|asm| asm.contains(v)))
        };

        let mut data_alias_targets: Vec<FxHashMap<DataId, DataId>> = Vec::with_capacity(n);
        let mut data_alias_links: Vec<FxHashMap<DataId, Linkage>> = Vec::with_capacity(n);
        let mut data_alias_target_ids: Vec<FxHashSet<DataId>> = Vec::with_capacity(n);
        let mut fn_alias_target_ids: Vec<FxHashSet<FuncId>> = Vec::with_capacity(n);
        let mut fn_owners: FxHashMap<&str, Vec<(usize, usize)>> = FxHashMap::default();
        let mut fn_owners_variant: FxHashMap<&str, Vec<(usize, usize)>> = FxHashMap::default();
        let mut data_owners: FxHashMap<&str, Vec<(usize, usize)>> = FxHashMap::default();
        let mut data_owners_variant: FxHashMap<&str, Vec<(usize, usize)>> = FxHashMap::default();

        for (pi, (ir, meta)) in partitions.iter().enumerate() {
            let mut at = FxHashMap::default();
            let mut al = FxHashMap::default();
            let mut at_ids = FxHashSet::default();
            for &(aid, tid, l, _) in &meta.data_aliases {
                at.insert(aid, tid);
                al.insert(aid, l);
                at_ids.insert(tid);
            }
            let fa_ids: FxHashSet<FuncId> = ir.aliases.iter().map(|a| a.target).collect();

            for (fi, f) in ir.functions.iter().enumerate() {
                if !is_local_linkage(f.meta.linkage)
                    && f.meta.linkage != Linkage::AvailableExternally
                {
                    fn_owners.entry(f.name.as_str()).or_default().push((pi, fi));
                    for v in root_name_variants(f.name.as_str()) {
                        let list = fn_owners_variant.entry(v).or_default();
                        if list.last() != Some(&(pi, fi)) {
                            list.push((pi, fi));
                        }
                    }
                }
            }
            for (di, d) in ir.data_objects.iter().enumerate() {
                let did = DataId::from_usize(di);
                let is_alias = al.contains_key(&did);
                let eff_link = al.get(&did).copied().unwrap_or(d.linkage);
                if (meta.extern_data.contains(&did) && !is_alias)
                    || d.linkage == Linkage::AvailableExternally
                    || eff_link == Linkage::AvailableExternally
                {
                    continue;
                }
                if !is_local_linkage(eff_link) {
                    data_owners
                        .entry(d.name.as_str())
                        .or_default()
                        .push((pi, di));
                    for v in root_name_variants(d.name.as_str()) {
                        let list = data_owners_variant.entry(v).or_default();
                        if list.last() != Some(&(pi, di)) {
                            list.push((pi, di));
                        }
                    }
                }
            }

            data_alias_targets.push(at);
            data_alias_links.push(al);
            data_alias_target_ids.push(at_ids);
            fn_alias_target_ids.push(fa_ids);
        }

        let mut cross_used_fns: Vec<FxHashSet<usize>> =
            (0..n).map(|_| FxHashSet::default()).collect();
        let mut cross_used_data: Vec<FxHashSet<usize>> =
            (0..n).map(|_| FxHashSet::default()).collect();
        let mut pinned_fns: Vec<FxHashSet<usize>> = (0..n).map(|_| FxHashSet::default()).collect();
        let mut pinned_data: Vec<FxHashSet<usize>> =
            (0..n).map(|_| FxHashSet::default()).collect();
        let mut queue: VecDeque<ReachItem> = VecDeque::new();

        let enqueue_fn = |pi: usize,
                          fi: usize,
                          live_fns: &mut [FxHashSet<usize>],
                          queue: &mut VecDeque<ReachItem>| {
            if live_fns[pi].insert(fi) {
                queue.push_back(ReachItem::Func(pi, fi));
            }
        };
        let enqueue_data = |pi: usize,
                            di: usize,
                            live_data: &mut [FxHashSet<usize>],
                            queue: &mut VecDeque<ReachItem>| {
            if live_data[pi].insert(di) {
                queue.push_back(ReachItem::Data(pi, di));
            }
        };

        let resolve_fn_by_name = |src_pi: usize,
                                  name: &str,
                                  mark_cross: bool,
                                  live_fns: &mut [FxHashSet<usize>],
                                  cross_used_fns: &mut [FxHashSet<usize>],
                                  queue: &mut VecDeque<ReachItem>| {
            if let Some(owners) = fn_owners.get(name) {
                for &(dst_pi, dst_fi) in owners {
                    if mark_cross && dst_pi != src_pi {
                        cross_used_fns[dst_pi].insert(dst_fi);
                    }
                    enqueue_fn(dst_pi, dst_fi, live_fns, queue);
                }
                return;
            }
            for v in root_name_variants(name) {
                if let Some(owners) = fn_owners_variant.get(v) {
                    for &(dst_pi, dst_fi) in owners {
                        if mark_cross && dst_pi != src_pi {
                            cross_used_fns[dst_pi].insert(dst_fi);
                        }
                        enqueue_fn(dst_pi, dst_fi, live_fns, queue);
                    }
                }
            }
        };

        let resolve_fn = |src_pi: usize,
                          fid: FuncId,
                          mark_cross: bool,
                          live_fns: &mut [FxHashSet<usize>],
                          cross_used_fns: &mut [FxHashSet<usize>],
                          queue: &mut VecDeque<ReachItem>| {
            let Some(entry) = partitions[src_pi].0.func_index.get(fid.index()).copied() else {
                return;
            };
            match entry {
                FuncEntry::Defined(tfi) => {
                    let tf = &partitions[src_pi].0.functions[tfi as usize];
                    if tf.meta.linkage == Linkage::AvailableExternally {
                        resolve_fn_by_name(
                            src_pi,
                            tf.name.as_str(),
                            mark_cross,
                            live_fns,
                            cross_used_fns,
                            queue,
                        );
                    } else {
                        enqueue_fn(src_pi, tfi as usize, live_fns, queue);
                    }
                }
                FuncEntry::Extern(ei) => {
                    let ext_name = partitions[src_pi].0.extern_funcs[ei as usize].name.as_str();
                    resolve_fn_by_name(
                        src_pi,
                        ext_name,
                        mark_cross,
                        live_fns,
                        cross_used_fns,
                        queue,
                    );
                }
            }
        };

        let resolve_data_by_name = |src_pi: usize,
                                    name: &str,
                                    mark_cross: bool,
                                    live_data: &mut [FxHashSet<usize>],
                                    cross_used_data: &mut [FxHashSet<usize>],
                                    queue: &mut VecDeque<ReachItem>| {
            if let Some(owners) = data_owners.get(name) {
                for &(dst_pi, dst_di) in owners {
                    if mark_cross && dst_pi != src_pi {
                        cross_used_data[dst_pi].insert(dst_di);
                    }
                    enqueue_data(dst_pi, dst_di, live_data, queue);
                }
                return;
            }
            for v in root_name_variants(name) {
                if let Some(owners) = data_owners_variant.get(v) {
                    for &(dst_pi, dst_di) in owners {
                        if mark_cross && dst_pi != src_pi {
                            cross_used_data[dst_pi].insert(dst_di);
                        }
                        enqueue_data(dst_pi, dst_di, live_data, queue);
                    }
                }
            }
        };

        let resolve_data = |src_pi: usize,
                            did: DataId,
                            mark_cross: bool,
                            live_data: &mut [FxHashSet<usize>],
                            cross_used_data: &mut [FxHashSet<usize>],
                            queue: &mut VecDeque<ReachItem>| {
            if did.index() >= partitions[src_pi].0.data_objects.len() {
                return;
            }
            let is_alias = data_alias_links[src_pi].contains_key(&did);
            let d = &partitions[src_pi].0.data_objects[did.index()];
            let eff_link = data_alias_links[src_pi]
                .get(&did)
                .copied()
                .unwrap_or(d.linkage);
            let is_ext = (partitions[src_pi].1.extern_data.contains(&did) && !is_alias)
                || d.linkage == Linkage::AvailableExternally
                || eff_link == Linkage::AvailableExternally;
            if !is_ext {
                enqueue_data(src_pi, did.index(), live_data, queue);
                return;
            }
            resolve_data_by_name(
                src_pi,
                d.name.as_str(),
                mark_cross,
                live_data,
                cross_used_data,
                queue,
            );
        };

        // 1. Seed BFS from roots, used_symbols, link_sections, global_asm, and aliases.
        for (pi, (ir, meta)) in partitions.iter().enumerate() {
            let mut used_set: FxHashSet<&str> = FxHashSet::default();
            for sym in &meta.used_symbols {
                for v in root_name_variants(sym) {
                    used_set.insert(v);
                    if let Some(owners) = fn_owners_variant.get(v) {
                        for &(opi, ofi) in owners {
                            pinned_fns[opi].insert(ofi);
                            enqueue_fn(opi, ofi, &mut live_fns, &mut queue);
                        }
                    }
                    if let Some(owners) = data_owners_variant.get(v) {
                        for &(opi, odi) in owners {
                            pinned_data[opi].insert(odi);
                            enqueue_data(opi, odi, &mut live_data, &mut queue);
                        }
                    }
                }
            }
            for (fi, f) in ir.functions.iter().enumerate() {
                if f.meta.linkage == Linkage::AvailableExternally {
                    continue;
                }
                if root_name_variants(&f.name)
                    .any(|v| exp_roots.contains(v) || used_set.contains(v))
                    || meta.dllexport_funcs.contains(&f.id)
                    || meta.fn_link_sections.contains_key(&f.id)
                    || in_global_asm(&f.name)
                    || fn_alias_target_ids[pi].contains(&f.id)
                {
                    pinned_fns[pi].insert(fi);
                    enqueue_fn(pi, fi, &mut live_fns, &mut queue);
                }
            }
            for (ai, a) in ir.aliases.iter().enumerate() {
                if a.linkage != Linkage::AvailableExternally && live_aliases[pi].insert(ai) {
                    queue.push_back(ReachItem::FnAlias(pi, ai));
                }
            }
            for (di, d) in ir.data_objects.iter().enumerate() {
                let did = DataId::from_usize(di);
                let is_alias = data_alias_links[pi].contains_key(&did);
                let eff_link = data_alias_links[pi]
                    .get(&did)
                    .copied()
                    .unwrap_or(d.linkage);
                if (meta.extern_data.contains(&did) && !is_alias)
                    || d.linkage == Linkage::AvailableExternally
                    || eff_link == Linkage::AvailableExternally
                {
                    continue;
                }
                if root_name_variants(&d.name)
                    .any(|v| exp_roots.contains(v) || used_set.contains(v))
                    || meta.dllexport_data.contains(&did)
                    || matches!(
                        d.section,
                        DataSection::InitArray | DataSection::PgoCnt | DataSection::PgoMeta
                    )
                    || meta.data_link_sections.contains_key(&did)
                    || in_global_asm(&d.name)
                    || is_alias
                    || data_alias_target_ids[pi].contains(&did)
                {
                    pinned_data[pi].insert(di);
                    enqueue_data(pi, di, &mut live_data, &mut queue);
                }
            }
        }

        // 2. Traverse full call / addr / reloc / EH / inline-asm reachability graph.
        while let Some(item) = queue.pop_front() {
            match item {
                ReachItem::Func(src_pi, src_fi) => {
                    let (direct_fids, addr_fids, ref_dids) =
                        collect_function_global_refs(&partitions[src_pi].0.functions[src_fi]);
                    for fid in direct_fids.into_iter().chain(addr_fids) {
                        resolve_fn(
                            src_pi,
                            fid,
                            true,
                            &mut live_fns,
                            &mut cross_used_fns,
                            &mut queue,
                        );
                    }
                    for did in ref_dids {
                        resolve_data(
                            src_pi,
                            did,
                            true,
                            &mut live_data,
                            &mut cross_used_data,
                            &mut queue,
                        );
                    }
                }
                ReachItem::FnAlias(src_pi, ai) => {
                    let target_fid = partitions[src_pi].0.aliases[ai].target;
                    resolve_fn(
                        src_pi,
                        target_fid,
                        true,
                        &mut live_fns,
                        &mut cross_used_fns,
                        &mut queue,
                    );
                }
                ReachItem::Data(src_pi, src_di) => {
                    let did = DataId::from_usize(src_di);
                    if let Some(&tid) = data_alias_targets[src_pi].get(&did) {
                        resolve_data(
                            src_pi,
                            tid,
                            true,
                            &mut live_data,
                            &mut cross_used_data,
                            &mut queue,
                        );
                    }
                    for r in &partitions[src_pi].0.data_objects[src_di].relocs {
                        match r.target {
                            GlobalRef::Func(fid) => {
                                resolve_fn(
                                    src_pi,
                                    fid,
                                    true,
                                    &mut live_fns,
                                    &mut cross_used_fns,
                                    &mut queue,
                                );
                            }
                            GlobalRef::Data(tdid) => {
                                resolve_data(
                                    src_pi,
                                    tdid,
                                    true,
                                    &mut live_data,
                                    &mut cross_used_data,
                                    &mut queue,
                                );
                            }
                        }
                    }
                }
            }
        }

        // 3. Identify promoted symbols referenced strictly within their defining partition.
        for (pi, (ir, meta)) in partitions.iter().enumerate() {
            for &fi in &live_fns[pi] {
                let f = &ir.functions[fi];
                if f.meta.linkage == Linkage::External
                    && (f.name.starts_with("__wz_sfn_")
                        || f.name.starts_with("__wzs_")
                        || f.name.starts_with("__wzdedup_"))
                    && !cross_used_fns[pi].contains(&fi)
                    && !pinned_fns[pi].contains(&fi)
                    && fn_owners.get(f.name.as_str()).is_none_or(|v| v.len() == 1)
                {
                    reint_fns.push((pi, fi));
                }
            }
            for &di in &live_data[pi] {
                let did = DataId::from_usize(di);
                let d = &ir.data_objects[di];
                if d.linkage == Linkage::External
                    && !meta.extern_data.contains(&did)
                    && (d.name.starts_with("__wz_sro_")
                        || d.name.starts_with("__wzs_")
                        || d.name.starts_with("__wz_shrod_"))
                    && !cross_used_data[pi].contains(&di)
                    && !pinned_data[pi].contains(&di)
                    && data_owners.get(d.name.as_str()).is_none_or(|v| v.len() == 1)
                {
                    reint_data.push((pi, di));
                }
            }
        }
    }

    let mut reint_fn_names: FxHashSet<String> = FxHashSet::default();
    let mut reint_data_names: FxHashSet<String> = FxHashSet::default();
    for &(pi, fi) in &reint_fns {
        reint_fn_names.insert(partitions[pi].0.functions[fi].name.clone());
    }
    for &(pi, di) in &reint_data {
        reint_data_names.insert(partitions[pi].0.data_objects[di].name.clone());
    }

    let reinternalized = reint_fns.len() + reint_data.len();
    for (pi, fi) in reint_fns {
        partitions[pi].0.functions[fi].meta.linkage = Linkage::Internal;
    }
    for (pi, di) in reint_data {
        partitions[pi].0.data_objects[di].linkage = Linkage::Internal;
    }

    let reint_fn_ref = &reint_fn_names;
    let reint_data_ref = &reint_data_names;
    let compact_part = |ir: &mut Module,
                        meta: &mut WzModuleMeta,
                        l_fns: &FxHashSet<usize>,
                        l_aliases: &FxHashSet<usize>,
                        l_data: &FxHashSet<usize>|
     -> usize {
        let alias_ids: FxHashSet<DataId> =
            meta.data_aliases.iter().map(|&(aid, _, _, _)| aid).collect();
        let before_fns = ir.functions.len();
        let before_aliases = ir.aliases.len();
        let before_data = (0..ir.data_objects.len())
            .filter(|&i| {
                let did = DataId::from_usize(i);
                !meta.extern_data.contains(&did) || alias_ids.contains(&did)
            })
            .count();
        let has_reint_extern_fn = !reint_fn_ref.is_empty()
            && ir
                .extern_funcs
                .iter()
                .any(|e| reint_fn_ref.contains(&e.name));
        let has_reint_extern_data = !reint_data_ref.is_empty()
            && (meta.extern_data.iter().any(|did| {
                ir.data_objects
                    .get(did.index())
                    .is_some_and(|d| reint_data_ref.contains(&d.name))
            }) || ir.data_objects.iter().any(|d| {
                d.linkage == Linkage::AvailableExternally && reint_data_ref.contains(&d.name)
            }));
        if l_fns.len() == before_fns
            && l_aliases.len() == before_aliases
            && l_data.len() == before_data
            && !has_reint_extern_fn
            && !has_reint_extern_data
        {
            return 0;
        }
        compact_single_module(ir, meta, l_fns, l_aliases, l_data);
        let after_alias_ids: FxHashSet<DataId> =
            meta.data_aliases.iter().map(|&(aid, _, _, _)| aid).collect();
        let after_data = (0..ir.data_objects.len())
            .filter(|&i| {
                let did = DataId::from_usize(i);
                !meta.extern_data.contains(&did) || after_alias_ids.contains(&did)
            })
            .count();
        before_fns.saturating_sub(ir.functions.len())
            + before_aliases.saturating_sub(ir.aliases.len())
            + before_data.saturating_sub(after_data)
    };

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8)
        .min(partitions.len())
        .max(1);
    let dropped: usize = if workers > 1 && partitions.len() >= 2 {
        let chunk_size = partitions.len().div_ceil(workers);
        std::thread::scope(|scope| {
            let handles: Vec<_> = partitions
                .chunks_mut(chunk_size)
                .enumerate()
                .map(|(ci, chunk)| {
                    let base = ci * chunk_size;
                    let lf = &live_fns[base..base + chunk.len()];
                    let la = &live_aliases[base..base + chunk.len()];
                    let ld = &live_data[base..base + chunk.len()];
                    scope.spawn(move || {
                        let mut sum = 0usize;
                        for (j, (ir, meta)) in chunk.iter_mut().enumerate() {
                            sum += compact_part(ir, meta, &lf[j], &la[j], &ld[j]);
                        }
                        sum
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("gc compact worker panicked"))
                .sum()
        })
    } else {
        let mut sum = 0usize;
        for (pi, (ir, meta)) in partitions.iter_mut().enumerate() {
            sum += compact_part(ir, meta, &live_fns[pi], &live_aliases[pi], &live_data[pi]);
        }
        sum
    };

    (dropped, reinternalized)
}

/// Compacts a single `(Module, WzModuleMeta)` in place to retain ONLY `keep_fns`,
/// `keep_aliases`, and `keep_data` as definitions; any still-referenced non-kept function
/// or data object is preserved as an external declaration so IR verification stays clean.
pub(super) fn compact_single_module(
    ir: &mut Module,
    meta: &mut WzModuleMeta,
    keep_fns: &FxHashSet<usize>,
    keep_aliases: &FxHashSet<usize>,
    keep_data: &FxHashSet<usize>,
) {
    // 1. Expand transitively referenced non-kept data/func ids (needed as extern declarations)
    //    and local alias targets inside this module.
    let mut ref_extern_data: FxHashSet<usize> = FxHashSet::default();
    let mut ref_fn_ids: FxHashSet<FuncId> = FxHashSet::default();
    let mut owned_data = keep_data.clone();
    let mut owned_fns = keep_fns.clone();
    let alias_targets: FxHashMap<DataId, DataId> = meta
        .data_aliases
        .iter()
        .map(|&(aid, tid, _, _)| (aid, tid))
        .collect();

    let mut work_fns: VecDeque<usize> = owned_fns.iter().copied().collect();
    let mut work_data: VecDeque<usize> = owned_data.iter().copied().collect();
    for &ai in keep_aliases {
        let tfid = ir.aliases[ai].target;
        ref_fn_ids.insert(tfid);
        if let Some(FuncEntry::Defined(fi)) = ir.func_index.get(tfid.index()).copied()
            && !owned_fns.contains(&(fi as usize))
        {
            // Target must be kept as extern declaration (converted below).
        }
    }

    while !work_fns.is_empty() || !work_data.is_empty() {
        while let Some(fi) = work_fns.pop_front() {
            ir.functions[fi].compact_aux_tables();
            let (direct, addr, dids) = collect_function_global_refs(&ir.functions[fi]);
            for fid in direct.into_iter().chain(addr) {
                ref_fn_ids.insert(fid);
            }
            for did in dids {
                let di = did.index();
                if di < ir.data_objects.len() && !owned_data.contains(&di) {
                    ref_extern_data.insert(di);
                }
            }
        }
        while let Some(di) = work_data.pop_front() {
            let did = DataId::from_usize(di);
            if let Some(&tid) = alias_targets.get(&did) {
                let tdi = tid.index();
                if tdi < ir.data_objects.len() && !owned_data.contains(&tdi) {
                    let is_local_def = (!meta.extern_data.contains(&tid)
                        || alias_targets.contains_key(&tid))
                        && is_local_linkage(ir.data_objects[tdi].linkage);
                    if is_local_def {
                        owned_data.insert(tdi);
                        work_data.push_back(tdi);
                    } else {
                        ref_extern_data.insert(tdi);
                    }
                }
            }
            for r in &ir.data_objects[di].relocs {
                match r.target {
                    GlobalRef::Func(fid) => {
                        ref_fn_ids.insert(fid);
                    }
                    GlobalRef::Data(tdid) => {
                        let tdi = tdid.index();
                        if tdi < ir.data_objects.len() && !owned_data.contains(&tdi) {
                            ref_extern_data.insert(tdi);
                        }
                    }
                }
            }
        }
    }

    // 2. Rebuild func_index, functions, and extern_funcs.
    let old_fn_len = ir.func_index.len();
    let mut f_map: Vec<FuncId> = vec![FuncId::new(0); old_fn_len];
    let mut new_func_index: Vec<FuncEntry> = Vec::new();
    let mut new_functions: Vec<Function> = Vec::with_capacity(owned_fns.len());
    let mut new_externs: Vec<wz_ir::ExternFunc> = Vec::new();
    let mut new_fn_secs: FxHashMap<FuncId, String> = FxHashMap::default();
    let mut new_fn_aligns: FxHashMap<FuncId, u32> = FxHashMap::default();
    let mut new_dllimport_funcs: FxHashSet<FuncId> = FxHashSet::default();
    let mut new_dllexport_funcs: FxHashSet<FuncId> = FxHashSet::default();
    let mut old_funcs: Vec<Option<Function>> =
        std::mem::take(&mut ir.functions).into_iter().map(Some).collect();
    let mut old_exts: Vec<Option<wz_ir::ExternFunc>> =
        std::mem::take(&mut ir.extern_funcs).into_iter().map(Some).collect();

    for (old_idx, entry) in ir.func_index.iter().copied().enumerate() {
        let old_fid = FuncId::from_usize(old_idx);
        match entry {
            FuncEntry::Defined(old_fi) => {
                let func = old_funcs[old_fi as usize].take().unwrap();
                if owned_fns.contains(&(old_fi as usize)) {
                    let new_fid = FuncId::from_usize(new_func_index.len());
                    let new_fi = new_functions.len() as u32;
                    f_map[old_idx] = new_fid;
                    if let Some(sec) = meta.fn_link_sections.remove(&old_fid) {
                        new_fn_secs.insert(new_fid, sec);
                    }
                    if let Some(align) = meta.fn_aligns.remove(&old_fid) {
                        new_fn_aligns.insert(new_fid, align);
                    }
                    if meta.dllexport_funcs.remove(&old_fid) {
                        new_dllexport_funcs.insert(new_fid);
                    }
                    let mut f = func;
                    f.id = new_fid;
                    new_functions.push(f);
                    new_func_index.push(FuncEntry::Defined(new_fi));
                } else if ref_fn_ids.contains(&old_fid) {
                    let new_fid = FuncId::from_usize(new_func_index.len());
                    let new_ei = new_externs.len() as u32;
                    f_map[old_idx] = new_fid;
                    if meta.dllimport_funcs.remove(&old_fid) {
                        new_dllimport_funcs.insert(new_fid);
                    }
                    new_externs.push(wz_ir::ExternFunc {
                        id: new_fid,
                        name: func.name,
                        sig: func.sig,
                        linkage: Linkage::External,
                        visibility: func.meta.visibility,
                        import_module: None,
                    });
                    new_func_index.push(FuncEntry::Extern(new_ei));
                }
            }
            FuncEntry::Extern(old_ei) => {
                let ext = old_exts[old_ei as usize].take().unwrap();
                if ref_fn_ids.contains(&old_fid) {
                    let new_fid = FuncId::from_usize(new_func_index.len());
                    let new_ei = new_externs.len() as u32;
                    f_map[old_idx] = new_fid;
                    if meta.dllimport_funcs.remove(&old_fid) {
                        new_dllimport_funcs.insert(new_fid);
                    }
                    let mut e = ext;
                    e.id = new_fid;
                    new_externs.push(e);
                    new_func_index.push(FuncEntry::Extern(new_ei));
                }
            }
        }
    }

    // 3. Rebuild data_objects, extern_data, data_link_sections, and data_aliases.
    let old_data_len = ir.data_objects.len();
    let mut d_map: Vec<DataId> = vec![DataId::new(0); old_data_len];
    let mut new_data: Vec<DataObject> = Vec::with_capacity(owned_data.len() + ref_extern_data.len());
    let mut new_extern_data: FxHashSet<DataId> = FxHashSet::default();
    let mut new_data_secs: FxHashMap<DataId, String> = FxHashMap::default();
    let mut new_dllimport_data: FxHashSet<DataId> = FxHashSet::default();
    let mut new_dllexport_data: FxHashSet<DataId> = FxHashSet::default();
    let old_data = std::mem::take(&mut ir.data_objects);

    for (di, mut d) in old_data.into_iter().enumerate() {
        let old_did = DataId::from_usize(di);
        if owned_data.contains(&di) {
            let new_did = DataId::from_usize(new_data.len());
            d_map[di] = new_did;
            d.id = new_did;
            if alias_targets.contains_key(&old_did) {
                // Keep real `data_alias` ids marked external in wz-ir per `cx.rs` / `driver.rs`.
                new_extern_data.insert(new_did);
            }
            if let Some(sec) = meta.data_link_sections.remove(&old_did) {
                new_data_secs.insert(new_did, sec);
            }
            if meta.dllexport_data.remove(&old_did) {
                new_dllexport_data.insert(new_did);
            }
            new_data.push(d);
        } else if ref_extern_data.contains(&di) {
            let new_did = DataId::from_usize(new_data.len());
            d_map[di] = new_did;
            d.id = new_did;
            // Preserve imported `AvailableExternally` immutable reloc-free `.rodata`
            // payloads across mid-LTO `gc_dead_module_items` between `early` and `late`
            // so `ScanUnrollPass` / `InstCombinePass` still see their bytes until
            // `demote_available_externally_in_place` clears them prior to emission.
            let keep_avail_rodata = d.linkage == Linkage::AvailableExternally
                && d.section == DataSection::Rodata
                && !d.writable
                && d.relocs.is_empty()
                && !d.bytes.is_empty();
            // The loader may leave an `extern_weak` static without an address.
            let is_optional = d.linkage == Linkage::WeakAny && d.bytes.is_empty();
            if !keep_avail_rodata && !is_optional {
                d.linkage = Linkage::External;
                d.bytes.clear();
                d.relocs.clear();
            }
            new_extern_data.insert(new_did);
            if meta.dllimport_data.remove(&old_did) {
                new_dllimport_data.insert(new_did);
            }
            new_data.push(d);
        }
    }

    let old_aliases = std::mem::take(&mut ir.aliases);
    let mut new_aliases = Vec::with_capacity(keep_aliases.len());
    for (ai, mut alias) in old_aliases.into_iter().enumerate() {
        if keep_aliases.contains(&ai) {
            alias.target = f_map[alias.target.index()];
            new_aliases.push(alias);
        }
    }

    let old_data_aliases = std::mem::take(&mut meta.data_aliases);
    let mut new_data_aliases = Vec::new();
    let old_alias_set: FxHashSet<DataId> =
        old_data_aliases.iter().map(|&(aid, _, _, _)| aid).collect();
    for (aid, tid, l, v) in old_data_aliases {
        if owned_data.contains(&aid.index()) && owned_data.contains(&tid.index()) {
            let na = d_map[aid.index()];
            let nt = d_map[tid.index()];
            if !new_extern_data.contains(&nt) || old_alias_set.contains(&tid) {
                new_data_aliases.push((na, nt, l, v));
            }
        }
    }

    for f in &mut new_functions {
        remap_function_globals(f, &f_map, &d_map);
    }
    for d in &mut new_data {
        for r in &mut d.relocs {
            r.target = remap_global_ref(r.target, &f_map, &d_map);
        }
    }

    ir.functions = new_functions;
    ir.extern_funcs = new_externs;
    ir.func_index = new_func_index;
    ir.data_objects = new_data;
    ir.aliases = new_aliases;

    // Keep only used_symbols that still reside in this module.
    let mut surviving: HashSet<&str> = HashSet::new();
    for f in &ir.functions {
        surviving.insert(f.name.as_str());
    }
    for a in &ir.aliases {
        surviving.insert(a.name.as_str());
    }
    let new_alias_ids: FxHashSet<DataId> =
        new_data_aliases.iter().map(|&(na, _, _, _)| na).collect();
    for (i, d) in ir.data_objects.iter().enumerate() {
        let did = DataId::from_usize(i);
        if !new_extern_data.contains(&did) || new_alias_ids.contains(&did) {
            surviving.insert(d.name.as_str());
        }
    }
    let surviving_aliases: FxHashSet<&str> = ir.aliases.iter().map(|a| a.name.as_str()).collect();
    meta.dllexport_func_aliases
        .retain(|s| surviving_aliases.contains(s.as_str()));
    meta.used_symbols.retain(|s| surviving.contains(s.as_str()));
    meta.extern_data = new_extern_data;
    meta.fn_link_sections = new_fn_secs;
    meta.data_link_sections = new_data_secs;
    meta.fn_aligns = new_fn_aligns;
    meta.data_aliases = new_data_aliases;
    meta.dllimport_funcs = new_dllimport_funcs;
    meta.dllimport_data = new_dllimport_data;
    meta.dllexport_funcs = new_dllexport_funcs;
    meta.dllexport_data = new_dllexport_data;
    let _ = &mut owned_fns;
}

/// Computes the set of symbol names defined in one partition and referenced externally
/// (as `extern_funcs` or `extern_data`) by any sibling partition.
pub fn compute_cross_partition_refs(partitions: &[(Module, WzModuleMeta)]) -> HashSet<String> {
    let mut out = HashSet::new();
    for (ir, meta) in partitions {
        for ext in &ir.extern_funcs {
            out.insert(ext.name.clone());
        }
        for &did in &meta.extern_data {
            if let Some(d) = ir.data_objects.get(did.index()) {
                out.insert(d.name.clone());
            }
        }
    }
    out
}

