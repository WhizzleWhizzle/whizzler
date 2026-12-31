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

#[path = "partition_affinity.rs"]
mod partition_affinity;
pub(super) use partition_affinity::{
    WEIGHT_COLD, WEIGHT_LOOP, WEIGHT_NORMAL, compute_block_weights,
};

#[inline]
pub(super) fn fn_inst_weight(inst_count: usize) -> usize {
    // Include per-function pass/codegen overhead (~48 inst-equivalents) plus bounded
    // superlinear scaling (at most ~2x linear for very large functions) so a single
    // giant function does not outweigh thousands of small functions during LTO packing.
    let n = inst_count.max(1);
    let capped = n.min(4096);
    n.saturating_add(48)
        .saturating_add(capped.saturating_mul(n) / 4096)
}

pub(crate) fn module_inst_weight(ir: &Module) -> usize {
    ir.functions
        .iter()
        .map(|f| fn_inst_weight(f.insts.len()))
        .sum::<usize>()
        .max(1)
}

/// Splits any module exceeding `max_funcs` or `max_insts` into balanced self-contained
/// chunks so single-CGU crates (`codegen-units=1` from `lto = true`, e.g. `just` / `bat`)
/// fan out evenly across all CPU cores in parallel partitioned ThinLTO.
///
/// Cross-chunk-referenced `Internal`/`Private` functions and data objects are renamed with
/// a compact hidden `__wzs_<m_idx>_<hash16>` symbol and promoted to `Linkage::External`
/// with `Visibility::Hidden` before calling `compact_single_module`, while function/data
/// aliases stay co-located with their targets.
pub fn split_oversized_modules(
    inputs: Vec<LtoInputModule>,
    max_funcs: usize,
    max_insts: usize,
) -> Vec<LtoInputModule> {
    let oversized_count = inputs
        .iter()
        .filter(|im| {
            im.ir.functions.len() > 1
                && (im.ir.functions.len() > max_funcs || module_inst_weight(&im.ir) > max_insts)
        })
        .count();
    if oversized_count == 0 {
        return inputs;
    }

    let mut reserved_names: FxHashSet<String> = FxHashSet::default();
    for im in &inputs {
        for f in &im.ir.functions {
            reserved_names.insert(f.name.clone());
        }
        for a in &im.ir.aliases {
            reserved_names.insert(a.name.clone());
        }
        for e in &im.ir.extern_funcs {
            reserved_names.insert(e.name.clone());
        }
        for d in &im.ir.data_objects {
            reserved_names.insert(d.name.clone());
        }
    }

    if oversized_count == 1 {
        let mut out = Vec::with_capacity(inputs.len());
        for (m_idx, im) in inputs.into_iter().enumerate() {
            out.extend(split_single_module(
                m_idx,
                im,
                max_funcs,
                max_insts,
                &reserved_names,
            ));
        }
        return out;
    }

    let n_inputs = inputs.len();
    let mut results: Vec<Option<Vec<LtoInputModule>>> = (0..n_inputs).map(|_| None).collect();
    let mut work: VecDeque<(usize, LtoInputModule)> = VecDeque::with_capacity(oversized_count);
    for (m_idx, im) in inputs.into_iter().enumerate() {
        let fn_count = im.ir.functions.len();
        if fn_count <= 1 || (fn_count <= max_funcs && module_inst_weight(&im.ir) <= max_insts) {
            results[m_idx] = Some(vec![im]);
        } else {
            work.push_back((m_idx, im));
        }
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8)
        .min(work.len())
        .max(1);
    let queue = Mutex::new(work);
    let base_reserved = &reserved_names;
    let batches: Vec<Vec<(usize, Vec<LtoInputModule>)>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers.saturating_sub(1));
        for _ in 0..workers.saturating_sub(1) {
            handles.push(scope.spawn(|| {
                let mut local = Vec::new();
                loop {
                    let next = queue.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
                    let Some((m_idx, im)) = next else {
                        break;
                    };
                    local.push((
                        m_idx,
                        split_single_module(m_idx, im, max_funcs, max_insts, base_reserved),
                    ));
                }
                local
            }));
        }
        let mut local = Vec::new();
        loop {
            let next = queue.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
            let Some((m_idx, im)) = next else {
                break;
            };
            local.push((
                m_idx,
                split_single_module(m_idx, im, max_funcs, max_insts, base_reserved),
            ));
        }
        let mut out = Vec::with_capacity(workers);
        out.push(local);
        for h in handles {
            out.push(h.join().expect("split_oversized_modules worker panicked"));
        }
        out
    });
    for batch in batches {
        for (m_idx, chunks) in batch {
            results[m_idx] = Some(chunks);
        }
    }
    let mut out = Vec::with_capacity(n_inputs);
    for chunks in results.into_iter().flatten() {
        out.extend(chunks);
    }
    out
}

pub(super) fn split_single_module(
    m_idx: usize,
    mut im: LtoInputModule,
    max_funcs: usize,
    max_insts: usize,
    base_reserved: &FxHashSet<String>,
) -> Vec<LtoInputModule> {
    let fn_count = im.ir.functions.len();
    let total_insts = module_inst_weight(&im.ir);
    if fn_count <= 1 || (fn_count <= max_funcs && total_insts <= max_insts) {
        return vec![im];
    }

    // Per-module fresh names use compact semantic tokens (`__wz_sro_` for anonymous rodata,
    // `__wz_sfn_` for Rust-mangled functions, and `__wzs_` otherwise), so distinct `m_idx`
    // values are disjoint across threads while preserving rodata/mangling classification.
    let mut local_reserved: FxHashSet<String> = FxHashSet::default();
    let mut fresh_name = |base: &str, tag: char, item_idx: usize| {
        let mut hasher = blake3::Hasher::new();
        hasher.update(base.as_bytes());
        hasher.update(&[tag as u8]);
        hasher.update(&(m_idx as u64).to_le_bytes());
        hasher.update(&(item_idx as u64).to_le_bytes());
        let hex = hasher.finalize().to_hex();
        let hash16 = &hex[..16];
        let prefix = if tag == 'd' && is_safe_anon_rodata_name(base) {
            "__wz_sro_"
        } else if tag == 'f' && is_rust_or_promoted_mangled(base) {
            "__wz_sfn_"
        } else {
            "__wzs_"
        };
        let mut cand = format!("{prefix}{m_idx:x}_{hash16}");
        let mut n = 1u32;
        while base_reserved.contains(&cand) || !local_reserved.insert(cand.clone()) {
            cand = format!("{prefix}{m_idx:x}_{hash16}_{n}");
            n += 1;
        }
        cand
    };

    let mut out = Vec::new();
    {
        let k_by_fn = fn_count.div_ceil(max_funcs.max(1));
        let k_by_inst = total_insts.div_ceil(max_insts.max(1));
        let k = k_by_fn.max(k_by_inst).clamp(2, 32).min(fn_count);

        // 1. Call-graph-affinity LPT assignment of functions weighted by superlinear cost.
        //    Co-locates direct callers and callees inside the same chunk while staying
        //    within a 15% balance margin so multi-core compile latency stays even.
        let adj = partition_affinity::build_split_call_affinity(&im.ir);
        let mut order: Vec<(usize, usize)> = im
            .ir
            .functions
            .iter()
            .enumerate()
            .map(|(fi, f)| (fi, fn_inst_weight(f.insts.len())))
            .collect();
        order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let ideal_chunk = (total_insts / k).max(1);
        let balance_cap = ideal_chunk.saturating_mul(115) / 100;
        let mut chunk_loads = vec![0usize; k];
        let mut fn_chunk = vec![0usize; fn_count];
        let mut assigned = vec![false; fn_count];
        let mut scores = vec![0usize; k];
        for (fi, w) in order {
            scores.fill(0);
            let mut has_aff = false;
            for &(nbr, ew) in &adj[fi] {
                if assigned[nbr] {
                    scores[fn_chunk[nbr]] = scores[fn_chunk[nbr]].saturating_add(ew);
                    has_aff = true;
                }
            }
            let min_load = *chunk_loads.iter().min().unwrap();
            let best = if has_aff {
                (0..k)
                    .filter(|&c| chunk_loads[c] + w <= balance_cap || chunk_loads[c] == min_load)
                    .max_by(|&a, &b| {
                        scores[a]
                            .cmp(&scores[b])
                            .then_with(|| chunk_loads[b].cmp(&chunk_loads[a]))
                            .then_with(|| b.cmp(&a))
                    })
                    .unwrap()
            } else {
                chunk_loads
                    .iter()
                    .enumerate()
                    .min_by_key(|&(c, &lw)| (lw, c))
                    .map(|(c, _)| c)
                    .unwrap()
            };
            fn_chunk[fi] = best;
            assigned[fi] = true;
            chunk_loads[best] += w;
        }

        // 2. Keep function aliases co-located with their target function.
        let mut alias_chunk = vec![0usize; im.ir.aliases.len()];
        for (ai, alias) in im.ir.aliases.iter().enumerate() {
            if let Some(FuncEntry::Defined(tfi)) = im.ir.func_index.get(alias.target.index()).copied()
            {
                alias_chunk[ai] = fn_chunk[tfi as usize];
            }
        }

        // 3. Assign non-extern data objects: keep data aliases & their targets in chunk 0,
        //    private data referenced by a single function chunk in that chunk, else chunk 0.
        let data_count = im.ir.data_objects.len();
        let mut data_alias_nodes: FxHashSet<usize> = FxHashSet::default();
        let mut data_alias_idx: FxHashMap<DataId, usize> = FxHashMap::default();
        for (idx, &(aid, tid, _, _)) in im.meta.data_aliases.iter().enumerate() {
            data_alias_nodes.insert(aid.index());
            data_alias_nodes.insert(tid.index());
            data_alias_idx.insert(aid, idx);
        }
        let mut data_chunk_mask: Vec<Option<usize>> = vec![None; data_count];
        let mut shared_data: Vec<bool> = vec![false; data_count];
        let mut cross_fn: Vec<bool> = vec![false; fn_count];
        let mut cross_data: Vec<bool> = vec![false; data_count];

        let mut mark_data_use = |di: usize, c: usize| {
            let did = DataId::from_usize(di);
            if di >= data_count
                || (im.meta.extern_data.contains(&did) && !data_alias_idx.contains_key(&did))
            {
                return;
            }
            match data_chunk_mask[di] {
                None => data_chunk_mask[di] = Some(c),
                Some(prev) if prev != c => shared_data[di] = true,
                _ => {}
            }
        };

        for (fi, func) in im.ir.functions.iter().enumerate() {
            let c = fn_chunk[fi];
            let (direct, addr, dids) = collect_function_global_refs(func);
            for fid in direct.into_iter().chain(addr) {
                if let Some(FuncEntry::Defined(tfi)) = im.ir.func_index.get(fid.index()).copied()
                    && fn_chunk[tfi as usize] != c
                {
                    cross_fn[tfi as usize] = true;
                }
            }
            for did in dids {
                mark_data_use(did.index(), c);
            }
        }

        let mut data_chunk = vec![0usize; data_count];
        let used_set: FxHashSet<String> = im.meta.used_symbols.iter().cloned().collect();
        for di in 0..data_count {
            let did = DataId::from_usize(di);
            if im.meta.extern_data.contains(&did) && !data_alias_idx.contains_key(&did) {
                continue;
            }
            let pinned_zero = data_alias_nodes.contains(&di)
                || shared_data[di]
                || used_set.contains(&im.ir.data_objects[di].name)
                || im.meta
                    .data_link_sections
                    .get(&did)
                    .is_some_and(|s| is_root_link_section(s));
            data_chunk[di] = if pinned_zero {
                0
            } else {
                data_chunk_mask[di].unwrap_or(0)
            };
        }

        // 4. Detect cross-chunk references from data relocs and function references to data.
        for (fi, func) in im.ir.functions.iter().enumerate() {
            let c = fn_chunk[fi];
            let (_, _, dids) = collect_function_global_refs(func);
            for did in dids {
                let di = did.index();
                if di < data_count
                    && (!im.meta.extern_data.contains(&did) || data_alias_idx.contains_key(&did))
                    && data_chunk[di] != c
                {
                    cross_data[di] = true;
                }
            }
        }
        for di in 0..data_count {
            let did = DataId::from_usize(di);
            if im.meta.extern_data.contains(&did) && !data_alias_idx.contains_key(&did) {
                continue;
            }
            let c = data_chunk[di];
            for r in &im.ir.data_objects[di].relocs {
                match r.target {
                    GlobalRef::Func(fid) => {
                        if let Some(FuncEntry::Defined(tfi)) =
                            im.ir.func_index.get(fid.index()).copied()
                            && fn_chunk[tfi as usize] != c
                        {
                            cross_fn[tfi as usize] = true;
                        }
                    }
                    GlobalRef::Data(tdid) => {
                        let tdi = tdid.index();
                        if tdi < data_count
                            && (!im.meta.extern_data.contains(&tdid)
                                || data_alias_idx.contains_key(&tdid))
                            && data_chunk[tdi] != c
                        {
                            cross_data[tdi] = true;
                        }
                    }
                }
            }
        }

        // 5. Promote cross-chunk Internal/Private symbols to globally unique External names.
        let mut renamed_used: FxHashMap<String, String> = FxHashMap::default();
        for (fi, f) in im.ir.functions.iter_mut().enumerate() {
            if cross_fn[fi] && is_local_linkage(f.meta.linkage) {
                let old = std::mem::take(&mut f.name);
                let new_name = fresh_name(&old, 'f', fi);
                if used_set.contains(&old) {
                    renamed_used.insert(old, new_name.clone());
                }
                f.name = new_name;
                f.meta.linkage = Linkage::External;
                f.meta.visibility = Visibility::Hidden;
            }
        }
        for (di, d) in im.ir.data_objects.iter_mut().enumerate() {
            let did = DataId::from_usize(di);
            if !cross_data[di]
                || (im.meta.extern_data.contains(&did) && !data_alias_idx.contains_key(&did))
            {
                continue;
            }
            let eff_link = data_alias_idx
                .get(&did)
                .map(|&idx| im.meta.data_aliases[idx].2)
                .unwrap_or(d.linkage);
            if is_local_linkage(eff_link) {
                let old = std::mem::take(&mut d.name);
                let new_name = fresh_name(&old, 'd', di);
                if used_set.contains(&old) {
                    renamed_used.insert(old, new_name.clone());
                }
                d.name = new_name;
                d.linkage = Linkage::External;
                d.visibility = Visibility::Hidden;
                if let Some(&idx) = data_alias_idx.get(&did) {
                    im.meta.data_aliases[idx].2 = Linkage::External;
                    im.meta.data_aliases[idx].3 = Visibility::Hidden;
                }
            }
        }
        if !renamed_used.is_empty() {
            for sym in &mut im.meta.used_symbols {
                if let Some(new_name) = renamed_used.get(sym) {
                    *sym = new_name.clone();
                }
            }
        }

        // 6. Materialize one compacted `LtoInputModule` per non-empty chunk directly in O(N)
        //    total (moving each function/alias/data object once with zero full-module clones).
        let target = im.ir.target;
        let old_func_index = std::mem::take(&mut im.ir.func_index);
        let mut old_funcs: Vec<Option<Function>> =
            std::mem::take(&mut im.ir.functions).into_iter().map(Some).collect();
        let old_exts: Vec<wz_ir::ExternFunc> = std::mem::take(&mut im.ir.extern_funcs);
        let mut old_aliases: Vec<Option<wz_ir::FuncAlias>> =
            std::mem::take(&mut im.ir.aliases).into_iter().map(Some).collect();
        let mut old_data: Vec<Option<DataObject>> =
            std::mem::take(&mut im.ir.data_objects).into_iter().map(Some).collect();
        let mut old_global_asm = Some(std::mem::take(&mut im.ir.global_asm));
        let old_fn_secs = std::mem::take(&mut im.meta.fn_link_sections);
        let old_data_secs = std::mem::take(&mut im.meta.data_link_sections);
        let old_fn_aligns = std::mem::take(&mut im.meta.fn_aligns);
        let old_data_aliases = std::mem::take(&mut im.meta.data_aliases);
        let old_used = std::mem::take(&mut im.meta.used_symbols);
        let old_ext_data = std::mem::take(&mut im.meta.extern_data);
        let old_dllimport_funcs = std::mem::take(&mut im.meta.dllimport_funcs);
        let old_dllimport_data = std::mem::take(&mut im.meta.dllimport_data);
        let old_dllexport_funcs = std::mem::take(&mut im.meta.dllexport_funcs);
        let old_dllexport_data = std::mem::take(&mut im.meta.dllexport_data);
        let old_dllexport_func_aliases = std::mem::take(&mut im.meta.dllexport_func_aliases);

        // Record metadata for external stubs without keeping full function bodies alive.
        struct FnStubMeta {
            name: String,
            sig: wz_ir::Signature,
            linkage: Linkage,
            visibility: Visibility,
            import_module: Option<String>,
        }
        let fn_stubs: Vec<FnStubMeta> = old_func_index
            .iter()
            .map(|entry| match *entry {
                FuncEntry::Defined(fi) => {
                    let f = old_funcs[fi as usize].as_ref().unwrap();
                    FnStubMeta {
                        name: f.name.clone(),
                        sig: f.sig.clone(),
                        linkage: Linkage::External,
                        visibility: f.meta.visibility,
                        import_module: None,
                    }
                }
                FuncEntry::Extern(ei) => {
                    let e = &old_exts[ei as usize];
                    FnStubMeta {
                        name: e.name.clone(),
                        sig: e.sig.clone(),
                        linkage: e.linkage,
                        visibility: e.visibility,
                        import_module: e.import_module.clone(),
                    }
                }
            })
            .collect();
        let data_stubs: Vec<(String, u32, DataSection, bool, Linkage, Visibility)> = old_data
            .iter()
            .enumerate()
            .map(|(di, opt)| {
                let d = opt.as_ref().unwrap();
                let did = DataId::from_usize(di);
                let is_def = !old_ext_data.contains(&did) || data_alias_idx.contains_key(&did);
                let stub_linkage = if is_def || d.linkage == Linkage::AvailableExternally {
                    Linkage::External
                } else {
                    d.linkage
                };
                (
                    d.name.clone(),
                    d.align,
                    d.section,
                    d.writable,
                    stub_linkage,
                    d.visibility,
                )
            })
            .collect();

        let mut chunk_fns: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut chunk_aliases: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut chunk_data: Vec<Vec<usize>> = vec![Vec::new(); k];
        for (fi, &c) in fn_chunk.iter().enumerate() {
            chunk_fns[c].push(fi);
        }
        for (ai, &c) in alias_chunk.iter().enumerate() {
            chunk_aliases[c].push(ai);
        }
        for (di, &c) in data_chunk.iter().enumerate() {
            let did = DataId::from_usize(di);
            if !old_ext_data.contains(&did) || data_alias_idx.contains_key(&did) {
                chunk_data[c].push(di);
            }
        }

        for c in 0..k {
            if chunk_fns[c].is_empty() && chunk_aliases[c].is_empty() && chunk_data[c].is_empty() {
                continue;
            }
            let mut sub_ir = Module::new(target);
            if c == 0
                && let Some(ga) = old_global_asm.take()
            {
                sub_ir.global_asm = ga;
            }
            let mut sub_meta = WzModuleMeta {
                module_name: format!("{}.s{c}", im.meta.module_name),
                ..WzModuleMeta::default()
            };
            let mut f_map: HashMap<FuncId, FuncId> = HashMap::new();
            let mut d_map: HashMap<DataId, DataId> = HashMap::new();
            let mut ref_fids: Vec<FuncId> = Vec::new();
            let mut seen_ref_fids: FxHashSet<FuncId> = FxHashSet::default();
            let mut ref_dids: Vec<DataId> = Vec::new();
            let mut seen_ref_dids: FxHashSet<DataId> = FxHashSet::default();

            let mut surviving: FxHashSet<String> = FxHashSet::default();

            // Move owned functions directly into `sub_ir`.
            for &fi in &chunk_fns[c] {
                let mut f = old_funcs[fi].take().unwrap();
                let old_fid = f.id;
                let new_fid = FuncId::from_usize(sub_ir.func_index.len());
                let new_fi = sub_ir.functions.len() as u32;
                f_map.insert(old_fid, new_fid);
                if let Some(sec) = old_fn_secs.get(&old_fid) {
                    sub_meta.fn_link_sections.insert(new_fid, sec.clone());
                }
                if let Some(&align) = old_fn_aligns.get(&old_fid) {
                    sub_meta.fn_aligns.insert(new_fid, align);
                }
                if old_dllexport_funcs.contains(&old_fid) {
                    sub_meta.dllexport_funcs.insert(new_fid);
                }
                let (direct, addr, dids) = collect_function_global_refs(&f);
                for rfid in direct.into_iter().chain(addr) {
                    if seen_ref_fids.insert(rfid) {
                        ref_fids.push(rfid);
                    }
                }
                for rdid in dids {
                    if seen_ref_dids.insert(rdid) {
                        ref_dids.push(rdid);
                    }
                }
                surviving.insert(f.name.clone());
                f.id = new_fid;
                sub_ir.functions.push(f);
                sub_ir.func_index.push(FuncEntry::Defined(new_fi));
            }

            // Move owned function aliases directly into `sub_ir`.
            for &ai in &chunk_aliases[c] {
                let a = old_aliases[ai].take().unwrap();
                if seen_ref_fids.insert(a.target) {
                    ref_fids.push(a.target);
                }
                if old_dllexport_func_aliases.contains(&a.name) {
                    sub_meta.dllexport_func_aliases.insert(a.name.clone());
                }
                surviving.insert(a.name.clone());
                sub_ir.aliases.push(a);
            }

            // Move owned data objects directly into `sub_ir`.
            for &di in &chunk_data[c] {
                let old_did = DataId::from_usize(di);
                let mut d = old_data[di].take().unwrap();
                let new_did = DataId::from_usize(sub_ir.data_objects.len());
                d.id = new_did;
                d_map.insert(old_did, new_did);
                if let Some(sec) = old_data_secs.get(&old_did) {
                    sub_meta.data_link_sections.insert(new_did, sec.clone());
                }
                if old_dllexport_data.contains(&old_did) {
                    sub_meta.dllexport_data.insert(new_did);
                }
                for r in &d.relocs {
                    match r.target {
                        GlobalRef::Func(rfid) => {
                            if seen_ref_fids.insert(rfid) {
                                ref_fids.push(rfid);
                            }
                        }
                        GlobalRef::Data(rdid) => {
                            if seen_ref_dids.insert(rdid) {
                                ref_dids.push(rdid);
                            }
                        }
                    }
                }
                surviving.insert(d.name.clone());
                sub_ir.data_objects.push(d);
            }

            // Synthesize extern declarations only for cross-chunk/external refs used by this chunk.
            for rfid in ref_fids {
                if f_map.contains_key(&rfid) {
                    continue;
                }
                let Some(stub) = fn_stubs.get(rfid.index()) else {
                    continue;
                };
                let new_fid = FuncId::from_usize(sub_ir.func_index.len());
                let new_ei = sub_ir.extern_funcs.len() as u32;
                f_map.insert(rfid, new_fid);
                sub_ir.extern_funcs.push(wz_ir::ExternFunc {
                    id: new_fid,
                    name: stub.name.clone(),
                    sig: stub.sig.clone(),
                    linkage: stub.linkage,
                    visibility: stub.visibility,
                    import_module: stub.import_module.clone(),
                });
                sub_ir.func_index.push(FuncEntry::Extern(new_ei));
                if matches!(old_func_index.get(rfid.index()), Some(FuncEntry::Extern(_)))
                    && old_dllimport_funcs.contains(&rfid)
                {
                    sub_meta.dllimport_funcs.insert(new_fid);
                }
            }
            for rdid in ref_dids {
                if d_map.contains_key(&rdid) {
                    continue;
                }
                let Some((name, align, section, writable, linkage, visibility)) =
                    data_stubs.get(rdid.index())
                else {
                    continue;
                };
                let new_did = DataId::from_usize(sub_ir.data_objects.len());
                d_map.insert(rdid, new_did);
                sub_meta.extern_data.insert(new_did);
                if old_ext_data.contains(&rdid)
                    && !data_alias_idx.contains_key(&rdid)
                    && old_dllimport_data.contains(&rdid)
                {
                    sub_meta.dllimport_data.insert(new_did);
                }
                sub_ir.data_objects.push(DataObject {
                    id: new_did,
                    name: name.clone(),
                    align: *align,
                    section: *section,
                    bytes: Vec::new(),
                    relocs: Vec::new(),
                    writable: *writable,
                    linkage: *linkage,
                    visibility: *visibility,
                });
            }

            // Remap operands, aliases, data relocs, and data_aliases sparsely.
            for f in &mut sub_ir.functions {
                remap_function_globals_sparse(f, &f_map, &d_map);
            }
            for a in &mut sub_ir.aliases {
                if let Some(&nf) = f_map.get(&a.target) {
                    a.target = nf;
                }
            }
            for d in &mut sub_ir.data_objects {
                for r in &mut d.relocs {
                    r.target = match r.target {
                        GlobalRef::Func(fid) => {
                            GlobalRef::Func(f_map.get(&fid).copied().unwrap_or(fid))
                        }
                        GlobalRef::Data(did) => {
                            GlobalRef::Data(d_map.get(&did).copied().unwrap_or(did))
                        }
                    };
                }
            }
            if c == 0 {
                for &(aid, tid, l, v) in &old_data_aliases {
                    if let (Some(&na), Some(&nt)) = (d_map.get(&aid), d_map.get(&tid)) {
                        // Keep real `data_alias` ids marked external in wz-ir per `cx.rs` / `driver.rs`.
                        sub_meta.extern_data.insert(na);
                        if !old_ext_data.contains(&tid) || data_alias_idx.contains_key(&tid) {
                            sub_meta.data_aliases.push((na, nt, l, v));
                        }
                    }
                }
            }
            for sym in &old_used {
                if surviving.contains(sym) {
                    sub_meta.used_symbols.push(sym.clone());
                }
            }

            out.push(LtoInputModule {
                crate_name: im.crate_name.clone(),
                is_local: im.is_local,
                ir: sub_ir,
                meta: sub_meta,
            });
        }
    }
    out
}

/// Greedily packs `modules` into at most `target_parts` balanced partitions, splitting
/// oversized single-CGU crates first so all cores stay busy, then weighting by IR
/// instruction count for even tail latency while keeping deterministic ordering.
pub fn partition_modules_balanced(
    modules: Vec<LtoInputModule>,
    target_parts: usize,
) -> Result<Vec<(Module, WzModuleMeta)>, String> {
    partition_modules_balanced_inner(modules, target_parts, false)
}

/// Faster counterpart of [`partition_modules_balanced`] for callers whose input modules
/// were already globally disambiguated (e.g. via [`select_reachable_modules`]).
pub fn partition_modules_balanced_disambiguated(
    modules: Vec<LtoInputModule>,
    target_parts: usize,
) -> Result<Vec<(Module, WzModuleMeta)>, String> {
    partition_modules_balanced_inner(modules, target_parts, true)
}

#[inline]
pub(super) const fn opt_level_speed_rank(level: OptLevel) -> u8 {
    match level {
        OptLevel::None => 0,
        OptLevel::MinSize => 1,
        OptLevel::Size => 2,
        OptLevel::Less => 3,
        OptLevel::Default => 4,
        OptLevel::Aggressive => 5,
    }
}

/// Returns the stronger speed-optimization level between `a` and `b`
/// (`Aggressive > Default > Less > Size > MinSize > None`).
#[inline]
pub const fn prefer_higher_opt_level(a: OptLevel, b: OptLevel) -> OptLevel {
    if opt_level_speed_rank(a) >= opt_level_speed_rank(b) {
        a
    } else {
        b
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(super) enum ModuleOptTier {
    Speed,
    Less,
    Size,
    None,
}

pub(super) fn classify_module_opt_tier(ir: &Module) -> ModuleOptTier {
    let mut speed_insts = 0usize;
    let mut size_insts = 0usize;
    let mut less_insts = 0usize;
    let mut none_insts = 0usize;
    for f in &ir.functions {
        if f.meta.linkage == Linkage::AvailableExternally {
            continue;
        }
        let w = f.insts.len().max(1);
        match f.meta.opt_level {
            OptLevel::Aggressive | OptLevel::Default => speed_insts += w,
            OptLevel::Size | OptLevel::MinSize => size_insts += w,
            OptLevel::Less => less_insts += w,
            OptLevel::None => none_insts += w,
        }
    }
    if speed_insts > 0 && speed_insts >= size_insts && speed_insts >= less_insts {
        ModuleOptTier::Speed
    } else if size_insts > 0 && size_insts >= less_insts {
        ModuleOptTier::Size
    } else if less_insts > 0 {
        ModuleOptTier::Less
    } else if none_insts > 0 {
        ModuleOptTier::None
    } else {
        ModuleOptTier::Size
    }
}

/// Returns `true` if `inputs` mixes speed-optimized (`-O2`/`-O3`/`#[optimize(speed)]`)
/// modules with size-optimized (`-Os`/`-Oz`) modules so LTO keeps them in distinct
/// optimization partitions instead of collapsing into one `-Os` FatLTO module.
pub fn has_mixed_speed_and_size_modules(inputs: &[LtoInputModule]) -> bool {
    let mut has_speed = false;
    let mut has_size = false;
    for m in inputs {
        if m.ir.functions.is_empty() {
            continue;
        }
        match classify_module_opt_tier(&m.ir) {
            ModuleOptTier::Speed => has_speed = true,
            ModuleOptTier::Size => has_size = true,
            _ => {}
        }
        if has_speed && has_size {
            return true;
        }
    }
    false
}

/// Computes the effective partition-level [`OptLevel`] for post-LTO optimization of `ir`
/// given the root session's `base_opt`.
///
/// When a `-Os`/`-Oz` (or `-O1`) root links a speed-optimized hot dependency (`-O2`/`-O3`
/// or `#[optimize(speed)]` partition), returns that partition's preserved speed [`OptLevel`]
/// so the hot dependency is never downgraded to `-Os`/`-Oz`.
pub fn effective_partition_opt_level(ir: &Module, base_opt: OptLevel) -> OptLevel {
    if !matches!(base_opt, OptLevel::Size | OptLevel::MinSize | OptLevel::Less) {
        return base_opt;
    }
    let mut speed_insts = 0usize;
    let mut non_speed_insts = 0usize;
    let mut max_speed: Option<OptLevel> = None;
    for f in &ir.functions {
        if f.meta.linkage == Linkage::AvailableExternally {
            continue;
        }
        let w = f.insts.len().max(1);
        match f.meta.opt_level {
            OptLevel::Aggressive | OptLevel::Default => {
                speed_insts += w;
                max_speed = Some(match max_speed {
                    Some(prev) => prefer_higher_opt_level(prev, f.meta.opt_level),
                    None => f.meta.opt_level,
                });
            }
            _ => {
                non_speed_insts += w;
            }
        }
    }
    if let Some(speed) = max_speed
        && speed_insts >= non_speed_insts
    {
        speed
    } else {
        base_opt
    }
}

pub(super) fn partition_modules_balanced_inner(
    modules: Vec<LtoInputModule>,
    target_parts: usize,
    already_disambiguated: bool,
) -> Result<Vec<(Module, WzModuleMeta)>, String> {
    if modules.is_empty() {
        return Ok(Vec::new());
    }
    let part_count = target_parts.max(1);
    let total_funcs: usize = modules.iter().map(|m| m.ir.functions.len()).sum();
    let total_insts: usize = modules.iter().map(|m| module_inst_weight(&m.ir)).sum();
    let split_max_funcs = (total_funcs / (part_count * 2)).clamp(200, 1000);
    let split_max_insts = (total_insts / (part_count * 2)).clamp(8000, 64000);
    let mut modules = if part_count > 1 {
        split_oversized_modules(modules, split_max_funcs, split_max_insts)
    } else {
        modules
    };
    let part_count = part_count.min(modules.len());

    // Deterministic ordering: opt tier, crate_name, largest instruction weight first.
    modules.sort_by(|a, b| {
        classify_module_opt_tier(&a.ir)
            .cmp(&classify_module_opt_tier(&b.ir))
            .then_with(|| a.crate_name.cmp(&b.crate_name))
            .then_with(|| module_inst_weight(&b.ir).cmp(&module_inst_weight(&a.ir)))
            .then_with(|| a.meta.module_name.cmp(&b.meta.module_name))
    });

    // Group contiguous same-(tier, crate_name) modules into crate buckets capped at ~0.5
    // partition share in BOTH weight and function count so oversized-split chunks and many
    // small CGUs distribute evenly instead of re-clumping into one straggler partition.
    let bucket_inst_cap = (total_insts / (part_count * 2)).max(4000);
    let bucket_func_cap = (total_funcs / (part_count * 2)).max(250);
    let mut buckets: Vec<(ModuleOptTier, usize, usize, Vec<LtoInputModule>)> = Vec::new();
    for m in modules {
        let tier = classify_module_opt_tier(&m.ir);
        let weight = module_inst_weight(&m.ir);
        let funcs = m.ir.functions.len();
        if let Some((b_tier, b_weight, b_funcs, b_vec)) = buckets.last_mut()
            && *b_tier == tier
            && b_vec[0].crate_name == m.crate_name
            && *b_weight + weight <= bucket_inst_cap
            && *b_funcs + funcs <= bucket_func_cap
        {
            *b_weight += weight;
            *b_funcs += funcs;
            b_vec.push(m);
        } else {
            buckets.push((tier, weight, funcs, vec![m]));
        }
    }

    // Check if inputs span multiple opt tiers (e.g. `-Os`/`-Oz` root + `-O3` hot dependency).
    // When homogeneous (the 99% case), run the exact single-tier greedy LPT bin packer.
    // When heterogeneous, partition each opt tier into disjoint bins so speed-optimized hot
    // dependencies are never merged into size-optimized root partitions.
    let distinct_tiers: Vec<ModuleOptTier> = {
        let mut ts: Vec<ModuleOptTier> = buckets.iter().map(|b| b.0).collect();
        ts.sort();
        ts.dedup();
        ts
    };

    let non_empty: Vec<Vec<LtoInputModule>> = if distinct_tiers.len() <= 1 {
        let actual_parts = part_count.min(buckets.len());
        let tier_buckets: Vec<(usize, usize, Vec<LtoInputModule>)> = buckets
            .into_iter()
            .map(|(_, w, fc, mods)| (w, fc, mods))
            .collect();
        pack_buckets_with_call_affinity(tier_buckets, actual_parts)
    } else {
        let total_bins = part_count.max(distinct_tiers.len()).min(buckets.len());
        let tier_weights: Vec<(ModuleOptTier, usize, usize)> = distinct_tiers
            .iter()
            .map(|&t| {
                let w: usize = buckets
                    .iter()
                    .filter(|b| b.0 == t)
                    .map(|b| b.1.max(1))
                    .sum();
                let nb = buckets.iter().filter(|b| b.0 == t).count();
                (t, w, nb)
            })
            .collect();
        let sum_w: usize = tier_weights.iter().map(|&(_, w, _)| w).sum::<usize>().max(1);
        let mut tier_alloc: Vec<(ModuleOptTier, usize)> = tier_weights
            .iter()
            .map(|&(t, w, nb)| {
                let share = ((w as u128 * total_bins as u128) / sum_w as u128) as usize;
                (t, share.clamp(1, nb))
            })
            .collect();
        // Clamp total allocated bins if rounding pushed past `total_bins`.
        while tier_alloc.iter().map(|&(_, n)| n).sum::<usize>() > total_bins {
            if let Some((_, n)) = tier_alloc
                .iter_mut()
                .filter(|(_, n)| *n > 1)
                .max_by_key(|(_, n)| *n)
            {
                *n -= 1;
            } else {
                break;
            }
        }
        let mut groups_out: Vec<Vec<LtoInputModule>> = Vec::new();
        for (tier, t_bins) in tier_alloc {
            let t_buckets: Vec<(usize, usize, Vec<LtoInputModule>)> = buckets
                .iter_mut()
                .filter(|b| b.0 == tier)
                .map(|b| (b.1, b.2, std::mem::take(&mut b.3)))
                .filter(|b| !b.2.is_empty())
                .collect();
            let k = t_bins.min(t_buckets.len()).max(1);
            groups_out.extend(pack_buckets_with_call_affinity(t_buckets, k));
        }
        groups_out
    };
    if non_empty.len() <= 1 {
        let mut out = Vec::with_capacity(non_empty.len());
        for group in non_empty {
            out.push(merge_lto_modules_inner(group, None, already_disambiguated)?);
        }
        return Ok(out);
    }

    // Merge disjoint partition bins concurrently in deterministic bin order.
    let results: Vec<Result<(Module, WzModuleMeta), String>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(non_empty.len());
        for group in non_empty {
            handles.push(scope.spawn(move || {
                merge_lto_modules_inner(group, None, already_disambiguated)
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("LTO partition merge worker panicked"))
            .collect()
    });
    let mut out = Vec::with_capacity(results.len());
    for res in results {
        out.push(res?);
    }
    Ok(out)
}

/// Packs `buckets` into `part_count` load-balanced bins using direct cross-bucket call
/// affinity so tightly calling crates/modules (e.g. `regex_syntax` + `regex_automata`,
/// `httparse` + `http` + `hyper`, `toml_parser` + `toml_edit`, `idna` + `url`) co-locate
/// in the same LTO partition while bounding per-partition weight within 18% of ideal average.
fn pack_buckets_with_call_affinity(
    mut buckets: Vec<(usize, usize, Vec<LtoInputModule>)>,
    part_count: usize,
) -> Vec<Vec<LtoInputModule>> {
    let nb = buckets.len();
    if nb == 0 {
        return Vec::new();
    }
    let k = part_count.clamp(1, nb);
    if k == 1 {
        let mut merged = Vec::new();
        for (_, _, mods) in buckets {
            merged.extend(mods);
        }
        return vec![merged];
    }

    buckets.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

    let adj = partition_affinity::build_bucket_call_affinity(&buckets);

    let total_w: usize = buckets.iter().map(|b| b.0).sum();
    let ideal = (total_w / k).max(1);
    let balance_cap = ideal.saturating_mul(118) / 100;

    let mut bins: Vec<(usize, Vec<LtoInputModule>)> =
        (0..k).map(|_| (0usize, Vec::new())).collect();
    let mut bucket_bin: Vec<Option<usize>> = vec![None; nb];
    let mut scores = vec![0usize; k];

    for (bi, (w, _, b_mods)) in buckets.into_iter().enumerate() {
        scores.fill(0);
        let mut has_aff = false;
        for &(nbr, ew) in &adj[bi] {
            if let Some(bin_idx) = bucket_bin[nbr] {
                scores[bin_idx] = scores[bin_idx].saturating_add(ew);
                has_aff = true;
            }
        }
        let min_load = bins.iter().map(|(bw, _)| *bw).min().unwrap_or(0);
        let chosen = if has_aff {
            (0..k)
                .filter(|&c| bins[c].0 + w <= balance_cap || bins[c].0 == min_load)
                .max_by(|&a, &b| {
                    scores[a]
                        .cmp(&scores[b])
                        .then_with(|| bins[b].0.cmp(&bins[a].0))
                        .then_with(|| b.cmp(&a))
                })
                .unwrap()
        } else {
            bins.iter()
                .enumerate()
                .min_by_key(|(idx, (bw, _))| (*bw, *idx))
                .map(|(idx, _)| idx)
                .unwrap()
        };
        bins[chosen].0 += w;
        bins[chosen].1.extend(b_mods);
        bucket_bin[bi] = Some(chosen);
    }

    bins.into_iter()
        .map(|(_, group)| group)
        .filter(|g| !g.is_empty())
        .collect()
}

/// Name prefix for private/internal mutable or TLS data objects speculatively promoted
/// to hidden `External` linkage so small ThinLTO-importable functions referencing them
/// can be imported across partitions/CGUs. Any promoted `__wzs_ti_*` data object not
/// actually referenced by a sibling import (`keep_external`) is re-internalized back to
/// `Linkage::Internal`.
pub const THIN_PROMOTED_DATA_PREFIX: &str = "__wzs_ti_";

struct ThinPromoteSlot<'a> {
    module_name: &'a str,
    ir: &'a mut Module,
    extern_data: &'a FxHashSet<DataId>,
    fn_link_sections: &'a FxHashMap<FuncId, String>,
    data_link_sections: &'a FxHashMap<DataId, String>,
    data_aliases: &'a [(DataId, DataId, Linkage, Visibility)],
    dllimport_data: &'a FxHashSet<DataId>,
    dllexport_data: &'a FxHashSet<DataId>,
    used_symbols: &'a mut Vec<String>,
}

/// Speculatively promotes private/internal non-`.rodata` (`Tls`, `Data`, `Bss`) statics
/// referenced by small ThinLTO-importable functions (and their directly called small
/// private helpers up to depth 3) to globally unique hidden `External` symbols
/// (`__wzs_ti_<p_idx>_<blake3_16>`).
///
/// This unblocks cross-partition ThinLTO importing of small helpers (such as Tokio's
/// `RestoreOnPending::drop` referencing private TLS `CONTEXT`) while leaving private
/// `.rodata` untouched (already cloned cleanly by `import_or_clone_data`). Any promoted
/// static not referenced by an actual sibling import (`keep_external`) is cleanly
/// re-internalized back to `Linkage::Internal` by `internalize_partition_module` /
/// `internalize_thin_module_with_keep` / `gc_and_reinternalize_partitions`.
pub fn promote_thin_importable_private_data(
    partitions: &mut [(Module, WzModuleMeta)],
) -> usize {
    if partitions.len() < 2 {
        return 0;
    }
    let mut slots: Vec<ThinPromoteSlot<'_>> = partitions
        .iter_mut()
        .map(|(ir, meta)| ThinPromoteSlot {
            module_name: meta.module_name.as_str(),
            ir,
            extern_data: &meta.extern_data,
            fn_link_sections: &meta.fn_link_sections,
            data_link_sections: &meta.data_link_sections,
            data_aliases: &meta.data_aliases,
            dllimport_data: &meta.dllimport_data,
            dllexport_data: &meta.dllexport_data,
            used_symbols: &mut meta.used_symbols,
        })
        .collect();
    promote_thin_importable_private_data_slots(&mut slots)
}

/// Companion to [`promote_thin_importable_private_data`] for `CoreThinSession` operating
/// over `CoreModule`s before building `ModuleSymbolSummary` / `WzThinData`.
pub fn promote_thin_importable_private_data_core(
    modules: &mut [crate::module::CoreModule],
) -> usize {
    if modules.len() < 2 {
        return 0;
    }
    let mut slots: Vec<ThinPromoteSlot<'_>> = modules
        .iter_mut()
        .map(|cm| ThinPromoteSlot {
            module_name: cm.name.as_str(),
            ir: &mut cm.ir,
            extern_data: &cm.extern_data,
            fn_link_sections: &cm.fn_link_sections,
            data_link_sections: &cm.data_link_sections,
            data_aliases: &cm.data_aliases,
            dllimport_data: &cm.dllimport_data,
            dllexport_data: &cm.dllexport_data,
            used_symbols: &mut cm.used_symbols,
        })
        .collect();
    promote_thin_importable_private_data_slots(&mut slots)
}

fn promote_thin_importable_private_data_slots(slots: &mut [ThinPromoteSlot<'_>]) -> usize {
    const MAX_ROOT_FN_INSTS: usize = 450;
    const MAX_HELPER_FN_INSTS: usize = 250;
    const MAX_HELPER_DEPTH: u8 = 3;
    const MAX_RODATA_RELOC_DEPTH: u8 = 4;

    if slots.len() < 2 {
        return 0;
    }

    // Collect all existing symbol names across every partition so newly promoted
    // `__wzs_ti_*` names are guaranteed collision-free.
    let mut reserved: FxHashSet<String> = FxHashSet::default();
    let mut cross_extern_data: FxHashSet<String> = FxHashSet::default();
    for slot in &*slots {
        for f in &slot.ir.functions {
            reserved.insert(f.name.clone());
        }
        for a in &slot.ir.aliases {
            reserved.insert(a.name.clone());
        }
        for e in &slot.ir.extern_funcs {
            reserved.insert(e.name.clone());
        }
        for (di, d) in slot.ir.data_objects.iter().enumerate() {
            reserved.insert(d.name.clone());
            if slot.extern_data.contains(&DataId::from_usize(di)) && !d.name.is_empty() {
                cross_extern_data.insert(d.name.clone());
            }
        }
    }

    let mut promoted_count = 0usize;

    for (p_idx, slot) in slots.iter_mut().enumerate() {
        let data_count = slot.ir.data_objects.len();
        if data_count == 0 {
            continue;
        }

        // Fast skip if this partition has no promotable local data or rodata-target funcs.
        let has_promotable_data = slot.ir.data_objects.iter().enumerate().any(|(di, d)| {
            let did = DataId::from_usize(di);
            is_local_linkage(d.linkage)
                && matches!(
                    d.section,
                    DataSection::Tls | DataSection::Data | DataSection::Bss
                )
                && !d.name.is_empty()
                && !slot.extern_data.contains(&did)
        });
        let has_promotable_fn = slot.ir.functions.iter().any(|f| {
            is_local_linkage(f.meta.linkage)
                && !f.blocks.is_empty()
                && !f.name.is_empty()
                && !slot.fn_link_sections.contains_key(&f.id)
        });
        let has_global_reloc_rodata = slot.ir.data_objects.iter().enumerate().any(|(di, d)| {
            !slot.extern_data.contains(&DataId::from_usize(di))
                && matches!(d.linkage, Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr)
                && d.section == DataSection::Rodata
                && !d.writable
                && !d.relocs.is_empty()
        });
        if !has_promotable_data && !has_promotable_fn && !has_global_reloc_rodata {
            continue;
        }

        let mut data_alias_nodes: FxHashSet<usize> = FxHashSet::default();
        for &(aid, tid, _, _) in slot.data_aliases {
            data_alias_nodes.insert(aid.index());
            data_alias_nodes.insert(tid.index());
        }

        // Multi-source BFS from qualifying importable functions (depth 0) through
        // directly called private/internal helpers (up to depth 3). Every function is
        // visited at most once at its shortest depth from a qualifying root.
        let fn_count = slot.ir.functions.len();
        let mut visited_fn = vec![false; fn_count];
        let mut fn_work: VecDeque<(usize, u8)> = VecDeque::new();
        for (fi, f) in slot.ir.functions.iter().enumerate() {
            if matches!(
                f.meta.linkage,
                Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
            ) && !f.blocks.is_empty()
                && !f.meta.cold
                && !f.meta.no_inline
                && !f.sig.variadic
                && f.meta.calling_conv != CallingConv::Naked
                && !slot.fn_link_sections.contains_key(&f.id)
                && f.insts.len() <= MAX_ROOT_FN_INSTS
            {
                visited_fn[fi] = true;
                fn_work.push_back((fi, 0));
            }
        }
        let mut ref_data = vec![false; data_count];
        let mut queued_ro = vec![false; data_count];
        let mut promote_local_rodata = vec![false; data_count];
        let mut ref_ro_fn = vec![false; fn_count];
        let mut ro_work: VecDeque<(usize, u8)> = VecDeque::new();
        let is_global_reloc_ro = |di: usize, d: &DataObject| {
            let did = DataId::from_usize(di);
            !slot.extern_data.contains(&did)
                && !data_alias_nodes.contains(&di)
                && !slot.data_link_sections.contains_key(&did)
                && matches!(d.linkage, Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr)
                && d.section == DataSection::Rodata
                && !d.writable
                && !d.bytes.is_empty()
                && !d.relocs.is_empty()
                && d.bytes.len() <= MAX_CROSS_PARTITION_RODATA_RELOC_BYTES
                && d.relocs.len() <= MAX_CROSS_PARTITION_RODATA_RELOCS
        };
        for (di, d) in slot.ir.data_objects.iter().enumerate() {
            if cross_extern_data.contains(&d.name) && is_global_reloc_ro(di, d) {
                queued_ro[di] = true;
                ro_work.push_back((di, 0));
            }
        }
        if fn_work.is_empty() && ro_work.is_empty() {
            continue;
        }
        while !fn_work.is_empty() || !ro_work.is_empty() {
            while let Some((fi, depth)) = fn_work.pop_front() {
                let (direct_fids, addr_fids, dids) =
                    collect_function_global_refs(&slot.ir.functions[fi]);
                for afid in addr_fids {
                    if let Some(FuncEntry::Defined(tfi)) =
                        slot.ir.func_index.get(afid.index()).copied()
                        && let Some(tf) = slot.ir.functions.get(tfi as usize)
                        && is_local_linkage(tf.meta.linkage)
                        && !tf.blocks.is_empty()
                        && !tf.name.is_empty()
                        && tf.meta.calling_conv != CallingConv::Naked
                        && !slot.fn_link_sections.contains_key(&tf.id)
                    {
                        ref_ro_fn[tfi as usize] = true;
                    }
                }
                for did in dids {
                    let di = did.index();
                    if di < data_count {
                        ref_data[di] = true;
                        let d = &slot.ir.data_objects[di];
                        let local_ro = is_local_linkage(d.linkage)
                            && d.section == DataSection::Rodata
                            && !d.writable
                            && !d.relocs.is_empty()
                            && !slot.extern_data.contains(&did);
                        if !queued_ro[di] && (local_ro || is_global_reloc_ro(di, d)) {
                            queued_ro[di] = true;
                            ro_work.push_back((di, 0));
                        }
                    }
                }
                if depth < MAX_HELPER_DEPTH {
                    for callee_fid in direct_fids {
                        if let Some(FuncEntry::Defined(tfi)) =
                            slot.ir.func_index.get(callee_fid.index()).copied()
                            && let Some(tf) = slot.ir.functions.get(tfi as usize)
                            && !visited_fn[tfi as usize]
                            && is_local_linkage(tf.meta.linkage)
                            && !tf.blocks.is_empty()
                            && !tf.sig.variadic
                            && tf.meta.calling_conv != CallingConv::Naked
                            && !slot.fn_link_sections.contains_key(&tf.id)
                            && tf.insts.len() <= MAX_HELPER_FN_INSTS
                        {
                            visited_fn[tfi as usize] = true;
                            fn_work.push_back((tfi as usize, depth + 1));
                        }
                    }
                }
            }
            // Follow `.rodata` relocations (up to depth 4) so private statics and private
            // reloc-target functions (e.g. `CONTEXT::__getit`) promote cleanly.
            while let Some((di, rdepth)) = ro_work.pop_front() {
                if rdepth >= MAX_RODATA_RELOC_DEPTH { continue; }
                let src_is_global =
                    !is_local_linkage(slot.ir.data_objects[di].linkage) || promote_local_rodata[di];
                for r in &slot.ir.data_objects[di].relocs {
                    if src_is_global && r.kind != wz_ir::DataRelocKind::AbsPtr { continue; }
                    match r.target {
                        GlobalRef::Data(tdid) => {
                            let tdi = tdid.index();
                            if let Some(td) = slot.ir.data_objects.get(tdi) {
                                ref_data[tdi] = true;
                                if is_local_linkage(td.linkage)
                                    && td.section == DataSection::Rodata
                                    && !td.writable
                                    && !slot.extern_data.contains(&tdid)
                                {
                                    if src_is_global
                                        && !td.bytes.is_empty()
                                        && td.bytes.len() <= MAX_CROSS_PARTITION_RODATA_RELOC_BYTES
                                    {
                                        promote_local_rodata[tdi] = true;
                                    }
                                    if !td.relocs.is_empty() && !queued_ro[tdi] {
                                        queued_ro[tdi] = true;
                                        ro_work.push_back((tdi, rdepth + 1));
                                    }
                                }
                            }
                        }
                        GlobalRef::Func(tfid) => {
                            if let Some(FuncEntry::Defined(tfi)) =
                                slot.ir.func_index.get(tfid.index()).copied()
                                && let Some(tf) = slot.ir.functions.get(tfi as usize)
                                && is_local_linkage(tf.meta.linkage)
                                && !tf.blocks.is_empty()
                                && !tf.name.is_empty()
                                && !tf.meta.cold
                                && !tf.meta.no_inline
                                && !tf.sig.variadic
                                && tf.meta.calling_conv != CallingConv::Naked
                                && !slot.fn_link_sections.contains_key(&tf.id)
                                && tf.insts.len() <= MAX_ROOT_FN_INSTS
                            {
                                let ti = tfi as usize;
                                ref_ro_fn[ti] = true;
                                if !visited_fn[ti] {
                                    visited_fn[ti] = true;
                                    fn_work.push_back((ti, 0));
                                }
                            }
                        }
                    }
                }
            }
        }

        let used_set: FxHashSet<String> = slot.used_symbols.iter().cloned().collect();
        let has_global_asm = !slot.ir.global_asm.is_empty();
        let mut renamed_used: FxHashMap<String, String> = FxHashMap::default();
        let mod_name = slot.module_name;
        let mut fresh_promoted = |old: &str, tag: u8, idx: usize| -> String {
            let mut hasher = blake3::Hasher::new();
            hasher.update(mod_name.as_bytes());
            hasher.update(&[0u8]);
            hasher.update(old.as_bytes());
            hasher.update(&[tag]);
            hasher.update(&(p_idx as u64).to_le_bytes());
            hasher.update(&(idx as u64).to_le_bytes());
            let hex = hasher.finalize().to_hex();
            let hash16 = &hex[..16];
            let make_cand = |suffix: Option<u32>| -> String {
                match (tag == b'f', suffix) {
                    (true, None) => format!("{old}.{THIN_PROMOTED_DATA_PREFIX}{p_idx:x}_{hash16}"),
                    (true, Some(n)) => {
                        format!("{old}.{THIN_PROMOTED_DATA_PREFIX}{p_idx:x}_{hash16}_{n}")
                    }
                    (false, None) => format!("{THIN_PROMOTED_DATA_PREFIX}{p_idx:x}_{hash16}"),
                    (false, Some(n)) => format!("{THIN_PROMOTED_DATA_PREFIX}{p_idx:x}_{hash16}_{n}"),
                }
            };
            let mut cand = make_cand(None);
            let mut n = 1u32;
            while !reserved.insert(cand.clone()) {
                cand = make_cand(Some(n));
                n += 1;
            }
            cand
        };

        for (di, &is_ref) in ref_data.iter().enumerate() {
            if !is_ref {
                continue;
            }
            let did = DataId::from_usize(di);
            if slot.extern_data.contains(&did)
                || data_alias_nodes.contains(&di)
                || slot.data_link_sections.contains_key(&did)
                || slot.dllimport_data.contains(&did)
                || slot.dllexport_data.contains(&did)
            {
                continue;
            }
            {
                let d = &slot.ir.data_objects[di];
                if !is_local_linkage(d.linkage)
                    || (!matches!(d.section, DataSection::Tls | DataSection::Data | DataSection::Bss)
                        && !(promote_local_rodata[di] && d.section == DataSection::Rodata && !d.writable))
                    || d.name.is_empty()
                {
                    continue;
                }
                if has_global_asm
                    && root_name_variants(&d.name).any(|v| {
                        !v.is_empty() && slot.ir.global_asm.iter().any(|asm| asm.contains(v))
                    })
                {
                    continue;
                }
            }

            let d = &mut slot.ir.data_objects[di];
            let old = std::mem::take(&mut d.name);
            let cand = fresh_promoted(&old, b'd', di);
            if used_set.contains(&old) {
                renamed_used.insert(old, cand.clone());
            }
            d.name = cand;
            d.linkage = Linkage::External;
            d.visibility = Visibility::Hidden;
            promoted_count += 1;
        }
        for (fi, &is_ref) in ref_ro_fn.iter().enumerate() {
            if !is_ref { continue; }
            {
                let f = &slot.ir.functions[fi];
                if !is_local_linkage(f.meta.linkage)
                    || f.blocks.is_empty()
                    || f.name.is_empty()
                    || f.meta.calling_conv == CallingConv::Naked
                    || slot.fn_link_sections.contains_key(&f.id)
                {
                    continue;
                }
                if has_global_asm
                    && root_name_variants(&f.name).any(|v| {
                        !v.is_empty() && slot.ir.global_asm.iter().any(|asm| asm.contains(v))
                    })
                {
                    continue;
                }
            }
            let f = &mut slot.ir.functions[fi];
            let old = std::mem::take(&mut f.name);
            let cand = fresh_promoted(&old, b'f', fi);
            if used_set.contains(&old) {
                renamed_used.insert(old, cand.clone());
            }
            f.name = cand;
            f.meta.linkage = Linkage::External;
            f.meta.visibility = Visibility::Hidden;
            promoted_count += 1;
        }

        if !renamed_used.is_empty() {
            for sym in &mut *slot.used_symbols {
                if let Some(new_name) = renamed_used.get(sym) {
                    *sym = new_name.clone();
                }
            }
        }
    }

    promoted_count
}

#[cfg(test)]
mod partition_affinity_tests {
    use super::*;
    use wz_ir::ModuleBuilder;
    use wz_target::TargetSpec;

    fn make_crate_mod(
        crate_name: &str,
        def_name: &str,
        callee: Option<&str>,
        n_calls: usize,
        pad_nops: usize,
    ) -> LtoInputModule {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let mut mb = ModuleBuilder::new(target);
        let ext = callee.map(|c| mb.declare_extern(c, sig.clone()));
        let fid = mb.declare_function_sig(def_name, sig);
        {
            let mut b = mb.build_function(fid);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let mut acc = b.param(0);
            let one = b.const_int(TypeId::I64, 1);
            for _ in 0..pad_nops {
                acc = b.binop(Opcode::Add, InstFlags::NONE, acc, one);
            }
            if let Some(eid) = ext {
                for _ in 0..n_calls {
                    acc = b.call(eid, &[acc], TypeId::I64, None, None).unwrap();
                }
            }
            b.ret(&[acc]);
            b.finish();
        }
        let mut ir = mb.finish();
        ir.functions[0].meta.linkage = Linkage::External;
        LtoInputModule {
            crate_name: crate_name.to_owned(),
            is_local: false,
            ir,
            meta: WzModuleMeta {
                module_name: format!("{crate_name}.{def_name}"),
                ..WzModuleMeta::default()
            },
        }
    }

    #[test]
    fn affinity_colocates_tightly_calling_crates() {
        // Two heavy crates A1/B1 seed bins 0 and 1; smaller crates A2 (calls A1) and
        // B2 (calls B1) must co-locate with their respective callees instead of swapping.
        let mods = vec![
            make_crate_mod("crate_a1", "fn_a1", None, 0, 220),
            make_crate_mod("crate_b1", "fn_b1", None, 0, 210),
            make_crate_mod("crate_a2", "fn_a2", Some("fn_a1"), 6, 40),
            make_crate_mod("crate_b2", "fn_b2", Some("fn_b1"), 6, 35),
        ];
        let parts = partition_modules_balanced_disambiguated(mods, 2).unwrap();
        assert_eq!(parts.len(), 2);
        let part_of = |sym: &str| {
            parts
                .iter()
                .position(|(ir, _)| ir.functions.iter().any(|f| f.name == sym))
                .unwrap()
        };
        assert_eq!(part_of("fn_a1"), part_of("fn_a2"));
        assert_eq!(part_of("fn_b1"), part_of("fn_b2"));
        assert_ne!(part_of("fn_a1"), part_of("fn_b1"));
    }
}

#[cfg(test)]
mod thin_private_data_promotion_tests {
    use super::*;
    use wz_ir::{ModuleBuilder, verify_module};
    use wz_target::TargetSpec;

    #[test]
    fn promotes_small_fn_private_tls_for_thin_import_and_reinternalizes_unused() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig_i64 = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);
        let sig_void_i64 = Signature::new(vec![], vec![TypeId::I64], CallingConv::Rust);

        let mut mb0 = ModuleBuilder::new(target);
        let ctx_did = mb0.add_data("CONTEXT", 8, DataSection::Tls, vec![0u8; 8]);
        let helper_tls_did = mb0.add_data("HELPER_TLS", 8, DataSection::Tls, vec![0u8; 8]);
        let unused_promoted_did =
            mb0.add_data("UNUSED_PROMOTED_TLS", 8, DataSection::Tls, vec![0u8; 8]);
        let huge_only_did = mb0.add_data("HUGE_ONLY_TLS", 8, DataSection::Tls, vec![0u8; 8]);
        let priv_ro_did = mb0.add_data("PRIVATE_RO", 8, DataSection::Rodata, vec![1u8; 8]);

        let helper_fid = mb0.declare_function_sig("helper_touch_tls", sig_void_i64.clone());
        {
            let mut b = mb0.build_function(helper_fid);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p = b.addr_of_data(helper_tls_did);
            let v = b.load(p, TypeId::I64, 8);
            b.ret(&[v]);
            b.finish();
        }

        let drop_fid = mb0.declare_function_sig("drop_restore", sig_i64.clone());
        {
            let mut b = mb0.build_function(drop_fid);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let val = b.param(0);
            let p_ctx = b.addr_of_data(ctx_did);
            let cur = b.load(p_ctx, TypeId::I64, 8);
            let p_ro = b.addr_of_data(priv_ro_did);
            let ro_val = b.load(p_ro, TypeId::I64, 8);
            let h_val = b.call(helper_fid, &[], TypeId::I64, None, None).unwrap();
            let sum1 = b.binop(Opcode::Add, InstFlags::NONE, cur, ro_val);
            let sum2 = b.binop(Opcode::Add, InstFlags::NONE, sum1, h_val);
            b.store(p_ctx, val, 8);
            b.ret(&[sum2]);
            b.finish();
        }

        let uncalled_fid = mb0.declare_function_sig("uncalled_small", sig_void_i64);
        {
            let mut b = mb0.build_function(uncalled_fid);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p = b.addr_of_data(unused_promoted_did);
            let v = b.load(p, TypeId::I64, 8);
            b.ret(&[v]);
            b.finish();
        }

        let huge_fid = mb0.declare_function_sig("huge_fn", sig_i64.clone());
        {
            let mut b = mb0.build_function(huge_fid);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let mut acc = b.param(0);
            let one = b.const_int(TypeId::I64, 1);
            for _ in 0..460 {
                acc = b.binop(Opcode::Add, InstFlags::NONE, acc, one);
            }
            let p = b.addr_of_data(huge_only_did);
            let v = b.load(p, TypeId::I64, 8);
            acc = b.binop(Opcode::Add, InstFlags::NONE, acc, v);
            b.ret(&[acc]);
            b.finish();
        }

        let mut ir0 = mb0.finish();
        for d in &mut ir0.data_objects {
            d.linkage = Linkage::Internal;
        }
        ir0.defined_func_mut(helper_fid).unwrap().meta.linkage = Linkage::Internal;
        ir0.defined_func_mut(drop_fid).unwrap().meta.linkage = Linkage::External;
        ir0.defined_func_mut(uncalled_fid).unwrap().meta.linkage = Linkage::External;
        ir0.defined_func_mut(huge_fid).unwrap().meta.linkage = Linkage::External;

        let mut mb1 = ModuleBuilder::new(target);
        let ext_drop = mb1.declare_extern("drop_restore", sig_i64.clone());
        let caller_fid = mb1.declare_function_sig("poll_caller", sig_i64);
        {
            let mut b = mb1.build_function(caller_fid);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let zero = b.const_int(TypeId::I64, 0);
            let res = b.call(ext_drop, &[zero], TypeId::I64, None, None).unwrap();
            b.ret(&[res]);
            b.finish();
        }
        let mut ir1 = mb1.finish();
        ir1.defined_func_mut(caller_fid).unwrap().meta.linkage = Linkage::External;

        let mut partitions = vec![
            (
                ir0,
                WzModuleMeta {
                    module_name: "tokio.p0".to_owned(),
                    ..WzModuleMeta::default()
                },
            ),
            (
                ir1,
                WzModuleMeta {
                    module_name: "app.p1".to_owned(),
                    ..WzModuleMeta::default()
                },
            ),
        ];

        let promoted = promote_thin_importable_private_data(&mut partitions);
        assert_eq!(promoted, 3);

        let ctx_obj = &partitions[0].0.data_objects[ctx_did.index()];
        assert!(ctx_obj.name.starts_with(THIN_PROMOTED_DATA_PREFIX));
        assert_eq!(ctx_obj.linkage, Linkage::External);
        assert_eq!(ctx_obj.visibility, Visibility::Hidden);
        assert_eq!(ctx_obj.section, DataSection::Tls);
        let ctx_promoted_name = ctx_obj.name.clone();

        let helper_tls_obj = &partitions[0].0.data_objects[helper_tls_did.index()];
        assert!(helper_tls_obj.name.starts_with(THIN_PROMOTED_DATA_PREFIX));
        assert_eq!(helper_tls_obj.linkage, Linkage::External);
        assert_eq!(helper_tls_obj.visibility, Visibility::Hidden);
        let helper_tls_promoted_name = helper_tls_obj.name.clone();

        let unused_obj = &partitions[0].0.data_objects[unused_promoted_did.index()];
        assert!(unused_obj.name.starts_with(THIN_PROMOTED_DATA_PREFIX));
        assert_eq!(unused_obj.linkage, Linkage::External);
        assert_eq!(unused_obj.visibility, Visibility::Hidden);
        let unused_promoted_name = unused_obj.name.clone();

        let huge_obj = &partitions[0].0.data_objects[huge_only_did.index()];
        assert_eq!(huge_obj.name, "HUGE_ONLY_TLS");
        assert_eq!(huge_obj.linkage, Linkage::Internal);

        let ro_obj = &partitions[0].0.data_objects[priv_ro_did.index()];
        assert_eq!(ro_obj.name, "PRIVATE_RO");
        assert_eq!(ro_obj.linkage, Linkage::Internal);

        let summaries: Vec<ModuleSymbolSummary> = partitions
            .iter()
            .map(|(ir, meta)| {
                ModuleSymbolSummary::from_ir_with_used(&meta.module_name, ir, &meta.used_symbols)
            })
            .collect();
        let thin_data = WzThinData::build_with_imports_budget(
            &["poll_caller".to_owned()],
            summaries,
            |idx| {
                partitions.get(idx).map(|(ir, meta)| {
                    (
                        ir,
                        &meta.extern_data,
                        &meta.fn_link_sections,
                        &meta.data_link_sections,
                    )
                })
            },
            OptLevel::Default,
            ThinImportBudget::for_opt_level(OptLevel::Default),
        );

        assert!(
            thin_data.import_plans[1]
                .iter()
                .any(|(src, name)| *src == 0 && name == "drop_restore"),
            "Partition 1 must plan to import `drop_restore` after promoting private TLS"
        );
        assert!(thin_data.keep_external.contains(&ctx_promoted_name));
        assert!(thin_data.keep_external.contains(&helper_tls_promoted_name));
        assert!(!thin_data.keep_external.contains(&unused_promoted_name));

        {
            let (left, right) = partitions.split_at_mut(1);
            let (p0_ir, p0_meta) = &left[0];
            let (p1_ir, p1_meta) = &mut right[0];
            import_thin_functions_with_dll(
                p1_ir,
                &mut p1_meta.extern_data,
                &mut p1_meta.dllimport_funcs,
                &mut p1_meta.dllimport_data,
                1,
                &thin_data.import_plans[1],
                |src_idx| {
                    (src_idx == 0).then_some((
                        p0_ir,
                        &p0_meta.extern_data,
                        &p0_meta.dllimport_funcs,
                        &p0_meta.dllimport_data,
                    ))
                },
            );
        }

        let imported_drop = partitions[1]
            .0
            .functions
            .iter()
            .find(|f| f.name == "drop_restore")
            .expect("drop_restore imported into partition 1");
        assert_eq!(imported_drop.meta.linkage, Linkage::AvailableExternally);

        for sym_name in [&ctx_promoted_name, &helper_tls_promoted_name] {
            let (di, d) = partitions[1]
                .0
                .data_objects
                .iter()
                .enumerate()
                .find(|(_, d)| d.name == *sym_name)
                .expect("promoted TLS data declaration imported into partition 1");
            assert_eq!(d.section, DataSection::Tls);
            assert_eq!(d.linkage, Linkage::External);
            assert!(d.bytes.is_empty());
            assert!(d.relocs.is_empty());
            assert!(partitions[1].1.extern_data.contains(&DataId::from_usize(di)));
        }
        verify_module(&partitions[1].0).unwrap();

        internalize_thin_module_with_keep(
            &mut partitions[0].0,
            &thin_data.exported_symbols,
            &thin_data.keep_external,
        );
        assert_eq!(
            partitions[0].0.data_objects[ctx_did.index()].linkage,
            Linkage::External
        );
        assert_eq!(
            partitions[0].0.data_objects[helper_tls_did.index()].linkage,
            Linkage::External
        );
        assert_eq!(
            partitions[0].0.data_objects[unused_promoted_did.index()].linkage,
            Linkage::Internal
        );
        verify_module(&partitions[0].0).unwrap();
    }

    #[test]
    fn promote_skips_protected_data_and_updates_used_symbols_and_core_modules() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let sig = Signature::new(vec![], vec![TypeId::I64], CallingConv::Rust);

        let mut mb0 = ModuleBuilder::new(target);
        let used_rw = mb0.add_data("USED_STATIC", 8, DataSection::Data, vec![7u8; 8]);
        let alias_id = mb0.add_data("ALIAS_STATIC", 8, DataSection::Data, Vec::new());
        let alias_target = mb0.add_data("ALIAS_TARGET", 8, DataSection::Data, vec![2u8; 8]);
        let custom_sec = mb0.add_data("CUSTOM_SEC", 8, DataSection::Data, vec![3u8; 8]);
        let init_arr = mb0.add_data("INIT_ARR", 8, DataSection::InitArray, vec![0u8; 8]);
        let dllexport_rw = mb0.add_data("DLLEXPORT_STATIC", 8, DataSection::Data, vec![4u8; 8]);
        let asm_ref = mb0.add_data("ASM_STATIC", 8, DataSection::Bss, vec![0u8; 8]);
        mb0.add_global_asm(".quad ASM_STATIC");

        let fid = mb0.declare_function_sig("small_reader", sig);
        {
            let mut b = mb0.build_function(fid);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let mut acc = b.const_int(TypeId::I64, 0);
            for did in [
                used_rw,
                alias_id,
                alias_target,
                custom_sec,
                init_arr,
                dllexport_rw,
                asm_ref,
            ] {
                let p = b.addr_of_data(did);
                let v = b.load(p, TypeId::I64, 8);
                acc = b.binop(Opcode::Add, InstFlags::NONE, acc, v);
            }
            b.ret(&[acc]);
            b.finish();
        }
        let mut ir0 = mb0.finish();
        for d in &mut ir0.data_objects {
            d.linkage = Linkage::Internal;
        }
        ir0.defined_func_mut(fid).unwrap().meta.linkage = Linkage::External;

        let mut cm0 = crate::module::CoreModule::from_ir("crate_a.cgu0".to_owned(), ir0);
        cm0.extern_data.insert(alias_id);
        cm0.data_aliases
            .push((alias_id, alias_target, Linkage::Internal, Visibility::Default));
        cm0.data_link_sections
            .insert(custom_sec, ".my_custom_sec".to_owned());
        cm0.dllexport_data.insert(dllexport_rw);
        cm0.used_symbols.push("USED_STATIC".to_owned());

        let cm1 = crate::module::CoreModule::from_ir("crate_a.cgu1".to_owned(), Module::new(target));
        let mut mods = [cm0, cm1];

        let promoted = promote_thin_importable_private_data_core(&mut mods);
        assert_eq!(promoted, 1);

        let used_obj = &mods[0].ir.data_objects[used_rw.index()];
        assert!(used_obj.name.starts_with(THIN_PROMOTED_DATA_PREFIX));
        assert_eq!(used_obj.linkage, Linkage::External);
        assert_eq!(used_obj.visibility, Visibility::Hidden);
        assert_eq!(mods[0].used_symbols, vec![used_obj.name.clone()]);

        for (did, orig_name) in [
            (alias_id, "ALIAS_STATIC"),
            (alias_target, "ALIAS_TARGET"),
            (custom_sec, "CUSTOM_SEC"),
            (init_arr, "INIT_ARR"),
            (dllexport_rw, "DLLEXPORT_STATIC"),
            (asm_ref, "ASM_STATIC"),
        ] {
            let d = &mods[0].ir.data_objects[did.index()];
            assert_eq!(d.name, orig_name);
            assert_eq!(d.linkage, Linkage::Internal);
        }
    }
}

