//! ThinLTO and FatLTO module merging and internalization over `wz-ir`.

use std::collections::{HashMap, HashSet, VecDeque};

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, BlockId, CallTarget, DataId, DataObject, DataReloc, DataSection, EhAux,
    EhClause, FuncAlias, FuncEntry, FuncId, Function, FunctionMeta, GlobalRef, InstFlags, Linkage,
    Module, Opcode, Signature, Visibility,
};
use wz_target::{CallingConv, OptLevel};

use crate::pre_lto::{ModuleSymbolSummary, WzModuleMeta};

/// Name prefix for private/internal helper functions cloned locally into a destination
/// CGU during ThinLTO cross-CGU importing; unreachable helpers are GC'd before emission.
pub const THIN_CLONED_FN_PREFIX: &str = "__wz_thin_fn_";

/// Shared ThinLTO analysis state returned by `WriteBackendMethods::run_thin_lto`.
#[derive(Debug, Clone)]
pub struct WzThinData {
    /// Exported symbols preserved across ThinLTO internalization.
    pub exported_symbols: HashSet<String>,
    /// Additional symbols kept non-internal because another CGU imports or transitively
    /// references them during ThinLTO cross-CGU inlining.
    pub keep_external: HashSet<String>,
    /// Per-module symbol summaries indexed parallel to `ThinShared::modules`.
    pub summaries: Vec<ModuleSymbolSummary>,
    /// Map from globally defined function symbol name to owning module index.
    pub symbol_owners: HashMap<String, usize>,
    /// Per-CGU import plan: `(owner_cgu_idx, func_name)` imported as `AvailableExternally`.
    pub import_plans: Vec<Vec<(usize, String)>>,
}

impl WzThinData {
    pub fn build(exported_symbols: &[String], summaries: Vec<ModuleSymbolSummary>) -> Self {
        let mut symbol_owners = HashMap::new();
        for (idx, summary) in summaries.iter().enumerate() {
            for sym in &summary.defined_funcs {
                symbol_owners.entry(sym.clone()).or_insert(idx);
            }
        }
        // Preserve any defined function (including `WeakOdr`/`LinkOnceOdr`) or alias
        // referenced as extern by a CGU that does not own it so internalization never
        // deletes cross-module callees even if ThinLTO declines to import them (e.g.
        // OptLevel::MinSize, import budget cap, no_inline, size limit, or Green CGU).
        let mut keep_external = HashSet::new();
        for (dst_idx, summary) in summaries.iter().enumerate() {
            for ext_sym in &summary.extern_funcs {
                if symbol_owners.get(ext_sym).copied() != Some(dst_idx) {
                    keep_external.insert(ext_sym.clone());
                }
            }
        }
        let n = summaries.len();
        Self {
            exported_symbols: exported_symbols.iter().cloned().collect(),
            keep_external,
            summaries,
            symbol_owners,
            import_plans: vec![Vec::new(); n],
        }
    }

    /// Builds ThinLTO metadata together with deterministic per-CGU cross-CGU import plans
    /// for functions eligible for `AvailableExternally` inlining.
    pub fn build_with_imports<'a>(
        exported_symbols: &[String],
        summaries: Vec<ModuleSymbolSummary>,
        get_mod: impl Fn(
            usize,
        ) -> Option<(
            &'a Module,
            &'a FxHashSet<DataId>,
            &'a FxHashMap<FuncId, String>,
            &'a FxHashMap<DataId, String>,
        )>,
        opt_level: OptLevel,
    ) -> Self {
        let mut data = Self::build(exported_symbols, summaries);
        if !opt_level.is_optimized() || opt_level == OptLevel::MinSize || data.summaries.len() < 2 {
            return data;
        }

        let (max_always, max_hint, max_normal, max_funcs_per_cgu, max_insts_per_cgu) =
            match opt_level {
                OptLevel::Size => (400usize, 140usize, 80usize, 64usize, 3000usize),
                OptLevel::Aggressive => (900usize, 450usize, 200usize, 320usize, 20000usize),
                _ => {
                    // In `ThinLocal` and cross-crate partitioned ThinLTO at `-O2`, keep import
                    // budgets aligned with `wz-opt`'s actual inline thresholds so hot cross-crate
                    // helpers inline across partitions without bloating compile time or `.text`.
                    (600usize, 400usize, 200usize, 192usize, 16000usize)
                }
            };

        // Pre-index defined functions by name for every in-memory CGU so planning is O(1)/lookup.
        let mut func_indices: Vec<Option<HashMap<&'a str, usize>>> =
            Vec::with_capacity(data.summaries.len());
        for idx in 0..data.summaries.len() {
            let map = get_mod(idx).map(|(ir, _, _, _)| {
                ir.functions
                    .iter()
                    .enumerate()
                    .map(|(fi, f)| (f.name.as_str(), fi))
                    .collect::<HashMap<_, _>>()
            });
            func_indices.push(map);
        }

        let max_depth = if opt_level == OptLevel::Aggressive {
            4usize
        } else {
            3usize
        };
        for dst_idx in 0..data.summaries.len() {
            // Count direct call sites in `dst_idx` so heavily called cross-CGU helpers
            // (e.g. `Vec::extend_from_slice`, `parse_whitespace`) are imported first.
            let mut call_counts: HashMap<String, usize> = HashMap::new();
            if let Some((dst_ir, _, _, _)) = get_mod(dst_idx) {
                for f in &dst_ir.functions {
                    for call in &f.aux_calls {
                        if let CallTarget::Direct(fid) = call.target
                            && let Some(FuncEntry::Extern(ei)) = dst_ir.func_index.get(fid.index())
                        {
                            *call_counts
                                .entry(dst_ir.extern_funcs[*ei as usize].name.clone())
                                .or_insert(0) += 1;
                        }
                    }
                }
            }

            let mut initial: Vec<(usize, bool, usize, String)> = Vec::new();
            for ext_sym in &data.summaries[dst_idx].extern_funcs {
                if let Some(&owner) = data.symbol_owners.get(ext_sym)
                    && owner != dst_idx
                {
                    let freq = call_counts.get(ext_sym).copied().unwrap_or(0);
                    let (hinted, eff_sz) = get_mod(owner)
                        .and_then(|(sir, _, _, _)| {
                            let fi = func_indices[owner].as_ref()?.get(ext_sym.as_str()).copied()?;
                            let sf = &sir.functions[fi];
                            Some((
                                sf.meta.always_inline || sf.meta.inline_hint,
                                count_import_insts(sf),
                            ))
                        })
                        .unwrap_or((false, usize::MAX));
                    initial.push((freq, hinted, eff_sz, ext_sym.clone()));
                }
            }
            initial.sort_by(|a, b| {
                b.0.cmp(&a.0)
                    .then(b.1.cmp(&a.1))
                    .then(a.2.cmp(&b.2))
                    .then(a.3.cmp(&b.3))
            });

            let mut queue: VecDeque<(String, usize)> =
                initial.into_iter().map(|(_, _, _, s)| (s, 0)).collect();

            let mut visited: HashSet<String> = HashSet::new();
            let mut plan: Vec<(usize, String)> = Vec::new();
            let mut budget_insts = 0usize;

            while let Some((sym_name, depth)) = queue.pop_front() {
                if plan.len() >= max_funcs_per_cgu || budget_insts >= max_insts_per_cgu {
                    break;
                }
                if !visited.insert(sym_name.clone()) {
                    continue;
                }
                let Some(&owner_idx) = data.symbol_owners.get(&sym_name) else {
                    continue;
                };
                if owner_idx == dst_idx {
                    continue;
                }
                let Some((src_ir, src_ext_data, src_fn_secs, src_data_secs)) = get_mod(owner_idx)
                else {
                    continue;
                };
                let Some(fi) = func_indices[owner_idx]
                    .as_ref()
                    .and_then(|m| m.get(sym_name.as_str()).copied())
                else {
                    continue;
                };
                let func = &src_ir.functions[fi];

                if func.blocks.is_empty()
                    || func.meta.no_inline
                    || func.sig.variadic
                    || func.meta.calling_conv == CallingConv::Naked
                    || !matches!(
                        func.meta.linkage,
                        Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
                    )
                    || src_fn_secs.contains_key(&func.id)
                {
                    continue;
                }

                let live_insts = count_import_insts(func);
                let limit = if func.meta.always_inline {
                    max_always
                } else if func.meta.inline_hint {
                    max_hint
                } else {
                    max_normal
                };
                if live_insts > limit || budget_insts + live_insts > max_insts_per_cgu {
                    continue;
                }

                // Verify every function & data reference inside `func` (plus any directly
                // called private/internal helper tree in `src_ir`) can be imported or cloned
                // cleanly into `dst_idx`.
                let mut keep_syms: Vec<String> = Vec::new();
                let mut transitive_callees: Vec<String> = Vec::new();
                let mut visited_helpers: HashSet<FuncId> = HashSet::new();
                visited_helpers.insert(func.id);
                let mut helper_insts = 0usize;
                let max_helper_insts = max_hint.saturating_mul(2);
                let refs_ok = verify_import_fn_refs(
                    src_ir,
                    src_ext_data,
                    src_fn_secs,
                    src_data_secs,
                    func,
                    &sym_name,
                    depth,
                    max_depth,
                    0,
                    max_hint,
                    max_helper_insts,
                    &mut helper_insts,
                    &mut visited_helpers,
                    &mut keep_syms,
                    &mut transitive_callees,
                );
                if !refs_ok || budget_insts + live_insts + helper_insts > max_insts_per_cgu {
                    continue;
                }

                data.keep_external.insert(sym_name.clone());
                for ks in keep_syms {
                    data.keep_external.insert(ks);
                }
                for callee in transitive_callees {
                    if let Some(&callee_owner) = data.symbol_owners.get(&callee)
                        && callee_owner != dst_idx
                    {
                        queue.push_back((callee, depth + 1));
                    }
                }
                budget_insts += live_insts + helper_insts;
                plan.push((owner_idx, sym_name));
            }

            data.import_plans[dst_idx] = plan;
        }

        data
    }
}

/// Recursively verifies that every function and data reference of `func` (including
/// directly called private/internal helper functions up to depth 6) can be imported or
/// cloned cleanly into another CGU without breaking symbol visibility or pointer identity.
#[allow(clippy::too_many_arguments)]
fn verify_import_fn_refs(
    src_ir: &Module,
    src_ext_data: &FxHashSet<DataId>,
    src_fn_secs: &FxHashMap<FuncId, String>,
    src_data_secs: &FxHashMap<DataId, String>,
    func: &Function,
    root_name: &str,
    cross_depth: usize,
    max_cross_depth: usize,
    helper_depth: usize,
    max_helper_single: usize,
    max_helper_total: usize,
    helper_insts: &mut usize,
    visited_helpers: &mut HashSet<FuncId>,
    keep_syms: &mut Vec<String>,
    transitive_callees: &mut Vec<String>,
) -> bool {
    let (direct_fids, addr_fids, ref_dids) = collect_function_global_refs(func);

    // Address-taken / EH / inline-asm function references must stay globally visible
    // (never cloned, preserving function-pointer identity across CGUs).
    for sfid in addr_fids {
        match src_ir.func_index.get(sfid.index()).copied() {
            Some(FuncEntry::Defined(rfi)) => {
                let rf = &src_ir.functions[rfi as usize];
                if !matches!(
                    rf.meta.linkage,
                    Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
                ) {
                    return false;
                }
                keep_syms.push(rf.name.clone());
            }
            Some(FuncEntry::Extern(rei)) => {
                keep_syms.push(src_ir.extern_funcs[rei as usize].name.clone());
            }
            None => return false,
        }
    }

    for sfid in direct_fids {
        match src_ir.func_index.get(sfid.index()).copied() {
            Some(FuncEntry::Defined(rfi)) => {
                let rf = &src_ir.functions[rfi as usize];
                if matches!(
                    rf.meta.linkage,
                    Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
                ) {
                    keep_syms.push(rf.name.clone());
                    if cross_depth < max_cross_depth && rf.name != root_name {
                        transitive_callees.push(rf.name.clone());
                    }
                } else {
                    // Private/internal helper called directly: clone locally into destination CGU.
                    if visited_helpers.contains(&sfid) {
                        continue;
                    }
                    if helper_depth >= 6
                        || rf.blocks.is_empty()
                        || rf.sig.variadic
                        || rf.meta.calling_conv == CallingConv::Naked
                        || src_fn_secs.contains_key(&rf.id)
                    {
                        return false;
                    }
                    let rf_insts = count_import_insts(rf);
                    if rf_insts > max_helper_single
                        || *helper_insts + rf_insts > max_helper_total
                    {
                        return false;
                    }
                    visited_helpers.insert(sfid);
                    *helper_insts += rf_insts;
                    if !verify_import_fn_refs(
                        src_ir,
                        src_ext_data,
                        src_fn_secs,
                        src_data_secs,
                        rf,
                        root_name,
                        cross_depth,
                        max_cross_depth,
                        helper_depth + 1,
                        max_helper_single,
                        max_helper_total,
                        helper_insts,
                        visited_helpers,
                        keep_syms,
                        transitive_callees,
                    ) {
                        return false;
                    }
                }
            }
            Some(FuncEntry::Extern(rei)) => {
                let ext = &src_ir.extern_funcs[rei as usize];
                keep_syms.push(ext.name.clone());
                if cross_depth < max_cross_depth && ext.name != root_name {
                    transitive_callees.push(ext.name.clone());
                }
            }
            None => return false,
        }
    }

    let mut checked_ro: HashSet<DataId> = HashSet::new();
    for sdid in ref_dids {
        if !data_ref_importable(
            src_ir,
            src_ext_data,
            src_data_secs,
            sdid,
            0,
            &mut checked_ro,
            keep_syms,
        ) {
            return false;
        }
    }
    true
}

/// Counts substantive IR instructions for ThinLTO import budgeting, skipping zero-cost
/// constants, lifetime markers, slot/global address materializations, and trivial jumps/returns.
fn count_import_insts(func: &Function) -> usize {
    let mut n = 0usize;
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            match func.insts[iid.index()].op {
                Opcode::ConstInt
                | Opcode::ConstFloat
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::ConstVec
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd
                | Opcode::Jump
                | Opcode::Return
                | Opcode::ExtractResult
                | Opcode::AddrOfSlot
                | Opcode::AddrOfGlobal => {}
                _ => n += 1,
            }
        }
    }
    n
}

/// Verifies that `sdid` (and any transitive `DataReloc` targets inside private `Rodata`,
/// such as `&core::panic::Location` pointing to a filename string literal) can be imported
/// or cloned cleanly into another CGU.
fn data_ref_importable(
    src_ir: &Module,
    src_ext_data: &FxHashSet<DataId>,
    src_data_secs: &FxHashMap<DataId, String>,
    sdid: DataId,
    depth: usize,
    visiting: &mut HashSet<DataId>,
    keep_syms: &mut Vec<String>,
) -> bool {
    let Some(sd) = src_ir.data_objects.get(sdid.index()) else {
        return false;
    };
    let is_global_vis = src_ext_data.contains(&sdid)
        || matches!(
            sd.linkage,
            Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
        );
    if is_global_vis {
        keep_syms.push(sd.name.clone());
        return true;
    }
    // Guard against cloning zero-byte data alias placeholders whose targets live elsewhere.
    if sd.bytes.is_empty() && sd.relocs.is_empty() && sd.section == DataSection::Rodata {
        return false;
    }
    if sd.section != DataSection::Rodata
        || sd.writable
        || sd.bytes.len() > 65536
        || src_data_secs.contains_key(&sdid)
    {
        return false;
    }
    if sd.relocs.is_empty() {
        return true;
    }
    if depth >= 4 || !visiting.insert(sdid) {
        return false;
    }
    for reloc in &sd.relocs {
        match reloc.target {
            GlobalRef::Data(target_did) => {
                if !data_ref_importable(
                    src_ir,
                    src_ext_data,
                    src_data_secs,
                    target_did,
                    depth + 1,
                    visiting,
                    keep_syms,
                ) {
                    visiting.remove(&sdid);
                    return false;
                }
            }
            GlobalRef::Func(target_fid) => match src_ir.func_index.get(target_fid.index()).copied()
            {
                Some(FuncEntry::Defined(rfi)) => {
                    let rf = &src_ir.functions[rfi as usize];
                    if !matches!(
                        rf.meta.linkage,
                        Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
                    ) {
                        visiting.remove(&sdid);
                        return false;
                    }
                    keep_syms.push(rf.name.clone());
                }
                Some(FuncEntry::Extern(rei)) => {
                    keep_syms.push(src_ir.extern_funcs[rei as usize].name.clone());
                }
                None => {
                    visiting.remove(&sdid);
                    return false;
                }
            },
        }
    }
    visiting.remove(&sdid);
    true
}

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
                    if (prev_is_ext && !is_ext) || (!prev_is_ext && !is_ext && !d.bytes.is_empty()) {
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
        let Some((src_ir, src_ext_data)) = get_mod(*src_idx) else {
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
                &mut dst_funcs_by_name,
                src_ir,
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
                    &mut dst_funcs_by_name,
                    &mut dst_data_by_name,
                    &mut cloned_rodata,
                    &mut cloned_funcs,
                    src_ir,
                    src_ext_data,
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
                    &mut dst_funcs_by_name,
                    &mut dst_data_by_name,
                    &mut cloned_rodata,
                    src_ir,
                    src_ext_data,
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

fn resolve_global_func_ref(
    dst_ir: &mut Module,
    dst_funcs_by_name: &mut FxHashMap<String, FuncId>,
    src_ir: &Module,
    sfid: FuncId,
) -> Option<FuncId> {
    let (sname, ssig, svis) = match src_ir.func_index.get(sfid.index()).copied()? {
        FuncEntry::Defined(rfi) => {
            let rf = &src_ir.functions[rfi as usize];
            if !matches!(
                rf.meta.linkage,
                Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
            ) {
                return None;
            }
            (&rf.name, &rf.sig, rf.meta.visibility)
        }
        FuncEntry::Extern(rei) => {
            let ext = &src_ir.extern_funcs[rei as usize];
            (&ext.name, &ext.sig, ext.visibility)
        }
    };
    if let Some(&existing) = dst_funcs_by_name.get(sname) {
        return Some(existing);
    }
    let new_fid = dst_ir.declare_extern_func(sname.clone(), ssig.clone());
    if let FuncEntry::Extern(new_ei) = dst_ir.func_index[new_fid.index()] {
        dst_ir.extern_funcs[new_ei as usize].linkage = Linkage::External;
        dst_ir.extern_funcs[new_ei as usize].visibility = svis;
    }
    dst_funcs_by_name.insert(sname.clone(), new_fid);
    Some(new_fid)
}

#[allow(clippy::too_many_arguments)]
fn resolve_or_clone_direct_func(
    dst_ir: &mut Module,
    dst_extern_data: &mut FxHashSet<DataId>,
    dst_funcs_by_name: &mut FxHashMap<String, FuncId>,
    dst_data_by_name: &mut FxHashMap<String, DataId>,
    cloned_rodata: &mut FxHashMap<(usize, usize), DataId>,
    cloned_funcs: &mut FxHashMap<(usize, usize), FuncId>,
    src_ir: &Module,
    src_ext_data: &FxHashSet<DataId>,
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
                return resolve_global_func_ref(dst_ir, dst_funcs_by_name, src_ir, sfid);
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
                let Some(dfid) =
                    resolve_global_func_ref(dst_ir, dst_funcs_by_name, src_ir, afid)
                else {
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
                        dst_funcs_by_name,
                        dst_data_by_name,
                        cloned_rodata,
                        cloned_funcs,
                        src_ir,
                        src_ext_data,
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
                        dst_funcs_by_name,
                        dst_data_by_name,
                        cloned_rodata,
                        src_ir,
                        src_ext_data,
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
        FuncEntry::Extern(_) => resolve_global_func_ref(dst_ir, dst_funcs_by_name, src_ir, sfid),
    }
}

/// Drops any ThinLTO-cloned internal helper (`THIN_CLONED_FN_PREFIX`) that is no longer
/// reachable from any non-clone defined function, data relocation, or symbol alias, and
/// compacts `module.func_index` / `module.functions` cleanly.
pub fn gc_unreachable_thin_clones(module: &mut Module) {
    let has_clones = module
        .functions
        .iter()
        .any(|f| f.name.starts_with(THIN_CLONED_FN_PREFIX));
    if !has_clones {
        return;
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
        return;
    }

    let old_len = module.func_index.len();
    let mut f_map: Vec<FuncId> = vec![FuncId::new(0); old_len];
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
}

#[allow(clippy::too_many_arguments)]
fn import_or_clone_data(
    dst_ir: &mut Module,
    dst_extern_data: &mut FxHashSet<DataId>,
    dst_funcs_by_name: &mut FxHashMap<String, FuncId>,
    dst_data_by_name: &mut FxHashMap<String, DataId>,
    cloned_rodata: &mut FxHashMap<(usize, usize), DataId>,
    src_ir: &Module,
    src_ext_data: &FxHashSet<DataId>,
    src_idx: usize,
    dst_idx: usize,
    sdid: DataId,
    depth: usize,
) -> Option<DataId> {
    let sd = src_ir.data_objects.get(sdid.index())?;
    let is_global_vis = src_ext_data.contains(&sdid)
        || matches!(
            sd.linkage,
            Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr
        );
    if is_global_vis {
        if let Some(&existing) = dst_data_by_name.get(&sd.name) {
            return Some(existing);
        }
        let new_did = DataId::from_usize(dst_ir.data_objects.len());
        let mut ext_obj = sd.clone();
        ext_obj.id = new_did;
        ext_obj.linkage = Linkage::External;
        ext_obj.bytes.clear();
        ext_obj.relocs.clear();
        dst_ir.data_objects.push(ext_obj);
        dst_extern_data.insert(new_did);
        dst_data_by_name.insert(sd.name.clone(), new_did);
        return Some(new_did);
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
                    dst_funcs_by_name,
                    dst_data_by_name,
                    cloned_rodata,
                    src_ir,
                    src_ext_data,
                    src_idx,
                    dst_idx,
                    tdid,
                    depth + 1,
                )?;
                GlobalRef::Data(mapped)
            }
            GlobalRef::Func(tfid) => {
                let dfid = resolve_global_func_ref(dst_ir, dst_funcs_by_name, src_ir, tfid)?;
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
fn collect_function_global_refs(func: &Function) -> (Vec<FuncId>, Vec<FuncId>, Vec<DataId>) {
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
                Opcode::InlineAsm => {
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

fn remap_global_ref_sparse(
    g: GlobalRef,
    f_map: &HashMap<FuncId, FuncId>,
    d_map: &HashMap<DataId, DataId>,
) -> GlobalRef {
    match g {
        GlobalRef::Func(fid) => GlobalRef::Func(f_map[&fid]),
        GlobalRef::Data(did) => GlobalRef::Data(d_map[&did]),
    }
}

fn remap_function_globals_sparse(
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
}

fn remap_global_ref(g: GlobalRef, f_map: &[FuncId], d_map: &[DataId]) -> GlobalRef {
    match g {
        GlobalRef::Func(fid) => GlobalRef::Func(f_map[fid.index()]),
        GlobalRef::Data(did) => GlobalRef::Data(d_map[did.index()]),
    }
}

fn remap_function_globals(func: &mut Function, f_map: &[FuncId], d_map: &[DataId]) {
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

/// Full module input for demand-driven cross-crate LTO or lazy `.rlib` materialization.
#[derive(Debug, Clone)]
pub struct LtoInputModule {
    pub crate_name: String,
    pub is_local: bool,
    pub ir: Module,
    pub meta: WzModuleMeta,
}

#[inline]
fn is_local_linkage(linkage: Linkage) -> bool {
    matches!(linkage, Linkage::Internal | Linkage::Private)
}

/// Renames colliding `Internal`/`Private` functions, function aliases, and non-extern
/// data objects across `inputs` so distinct private symbols from sibling crates or CGUs
/// never overwrite or alias one another during merging or cross-partition LTO.
///
/// Intra-module references remain intact because `wz-ir` encodes them by dense `FuncId` /
/// `DataId` rather than symbol name.
pub fn disambiguate_internal_symbols(inputs: &mut [LtoInputModule]) {
    // Linker symbols share one namespace across functions, aliases, and data objects.
    let mut local_counts: FxHashMap<String, usize> = FxHashMap::default();
    let mut has_global: FxHashSet<String> = FxHashSet::default();
    let mut reserved_names: FxHashSet<String> = FxHashSet::default();

    for m in inputs.iter() {
        let alias_linkages: FxHashMap<DataId, Linkage> = m
            .meta
            .data_aliases
            .iter()
            .map(|&(aid, _, l, _)| (aid, l))
            .collect();
        for f in &m.ir.functions {
            reserved_names.insert(f.name.clone());
            if is_local_linkage(f.meta.linkage) {
                *local_counts.entry(f.name.clone()).or_insert(0) += 1;
            } else {
                has_global.insert(f.name.clone());
            }
        }
        for a in &m.ir.aliases {
            reserved_names.insert(a.name.clone());
            if is_local_linkage(a.linkage) {
                *local_counts.entry(a.name.clone()).or_insert(0) += 1;
            } else {
                has_global.insert(a.name.clone());
            }
        }
        for e in &m.ir.extern_funcs {
            reserved_names.insert(e.name.clone());
        }
        for (di, d) in m.ir.data_objects.iter().enumerate() {
            let did = DataId::from_usize(di);
            reserved_names.insert(d.name.clone());
            let is_alias = alias_linkages.contains_key(&did);
            if (m.meta.extern_data.contains(&did) && !is_alias)
                || d.linkage == Linkage::AvailableExternally
            {
                continue;
            }
            let linkage = alias_linkages.get(&did).copied().unwrap_or(d.linkage);
            if is_local_linkage(linkage) {
                *local_counts.entry(d.name.clone()).or_insert(0) += 1;
            } else {
                has_global.insert(d.name.clone());
            }
        }
    }

    let make_unique = |base: &str, m_idx: usize, tag: char, item_idx: usize, used: &mut FxHashSet<String>| {
        let mut cand = format!("{base}__wzm{m_idx}_{tag}{item_idx}");
        let mut n = 1u32;
        while !used.insert(cand.clone()) {
            cand = format!("{base}__wzm{m_idx}_{tag}{item_idx}_{n}");
            n += 1;
        }
        cand
    };

    for (m_idx, m) in inputs.iter_mut().enumerate() {
        let alias_linkages: FxHashMap<DataId, Linkage> = m
            .meta
            .data_aliases
            .iter()
            .map(|&(aid, _, l, _)| (aid, l))
            .collect();
        let mut renamed_used: FxHashMap<String, String> = FxHashMap::default();
        let used_set: FxHashSet<String> = m.meta.used_symbols.iter().cloned().collect();

        for (fi, f) in m.ir.functions.iter_mut().enumerate() {
            if is_local_linkage(f.meta.linkage)
                && (local_counts.get(&f.name).copied().unwrap_or(0) > 1
                    || has_global.contains(&f.name))
            {
                let old = std::mem::take(&mut f.name);
                let new_name = make_unique(&old, m_idx, 'f', fi, &mut reserved_names);
                if used_set.contains(&old) {
                    renamed_used.insert(old, new_name.clone());
                }
                f.name = new_name;
            }
        }
        for (ai, a) in m.ir.aliases.iter_mut().enumerate() {
            if is_local_linkage(a.linkage)
                && (local_counts.get(&a.name).copied().unwrap_or(0) > 1
                    || has_global.contains(&a.name))
            {
                let old = std::mem::take(&mut a.name);
                let new_name = make_unique(&old, m_idx, 'a', ai, &mut reserved_names);
                if used_set.contains(&old) {
                    renamed_used.insert(old, new_name.clone());
                }
                a.name = new_name;
            }
        }
        for (di, d) in m.ir.data_objects.iter_mut().enumerate() {
            let did = DataId::from_usize(di);
            let is_alias = alias_linkages.contains_key(&did);
            if (m.meta.extern_data.contains(&did) && !is_alias)
                || d.linkage == Linkage::AvailableExternally
            {
                continue;
            }
            let linkage = alias_linkages.get(&did).copied().unwrap_or(d.linkage);
            if is_local_linkage(linkage)
                && (local_counts.get(&d.name).copied().unwrap_or(0) > 1
                    || has_global.contains(&d.name))
            {
                let old = std::mem::take(&mut d.name);
                let new_name = make_unique(&old, m_idx, 'd', di, &mut reserved_names);
                if used_set.contains(&old) {
                    renamed_used.insert(old, new_name.clone());
                }
                d.name = new_name;
            }
        }
        if !renamed_used.is_empty() {
            for sym in &mut m.meta.used_symbols {
                if let Some(new_name) = renamed_used.get(sym) {
                    *sym = new_name.clone();
                }
            }
        }
    }
}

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

fn merge_lto_modules_inner(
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
    for m in &inputs {
        for sym in &m.meta.used_symbols {
            if all_used.insert(sym.clone()) {
                merged_meta.used_symbols.push(sym.clone());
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
                existing
            } else {
                let (sig, linkage, visibility) = match *entry {
                    FuncEntry::Extern(ei) => {
                        let ext = &m.extern_funcs[ei as usize];
                        (&ext.sig, ext.linkage, ext.visibility)
                    }
                    FuncEntry::Defined(fi) => {
                        let df = &m.functions[fi as usize];
                        (&df.sig, Linkage::External, df.meta.visibility)
                    }
                };
                let new_id = merged.declare_extern_func(name.clone(), sig.clone());
                if let FuncEntry::Extern(new_ei) = merged.func_index[new_id.index()] {
                    merged.extern_funcs[new_ei as usize].linkage = linkage;
                    merged.extern_funcs[new_ei as usize].visibility = visibility;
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
            if !defined_func_sources
                .get(&f.name)
                .is_some_and(|&(sm, sfi, _)| (sm, sfi) == (m_idx, fi))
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
            remap_function_globals(&mut remapped, f_map, d_map);

            if exp_roots.is_some()
                && !is_root(&remapped.name)
                && !all_used.contains(&remapped.name)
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

    Ok((merged, merged_meta))
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
enum ReachItem {
    Func(usize, usize),    // (mod_idx, fi in ir.functions)
    FnAlias(usize, usize), // (mod_idx, ai in ir.aliases)
    Data(usize, usize),    // (mod_idx, di in ir.data_objects)
}

fn root_name_variants(name: &str) -> impl Iterator<Item = &str> {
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
    mut inputs: Vec<LtoInputModule>,
    external_roots: &HashSet<String>,
) -> Vec<LtoInputModule> {
    if inputs.is_empty() {
        return Vec::new();
    }
    disambiguate_internal_symbols(&mut inputs);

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

    // Seed per-module `used_symbols` and custom/init linker sections.
    for (m_idx, im) in inputs.iter().enumerate() {
        let used: HashSet<&str> = im.meta.used_symbols.iter().map(String::as_str).collect();
        if !used.is_empty() || !im.meta.fn_link_sections.is_empty() || !im.meta.data_link_sections.is_empty() {
            for (fi, f) in im.ir.functions.iter().enumerate() {
                let sec_root = im
                    .meta
                    .fn_link_sections
                    .get(&f.id)
                    .is_some_and(|s| is_root_link_section(s));
                if used.contains(f.name.as_str()) || sec_root {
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
                if used.contains(a.name.as_str()) {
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
            for (di, d) in im.ir.data_objects.iter().enumerate() {
                let did = DataId::from_usize(di);
                let is_alias = data_alias_links[m_idx].contains_key(&did);
                if (im.meta.extern_data.contains(&did) && !is_alias)
                    || d.linkage == Linkage::AvailableExternally
                {
                    continue;
                }
                let sec_root = im
                    .meta
                    .data_link_sections
                    .get(&did)
                    .is_some_and(|s| is_root_link_section(s));
                if used.contains(d.name.as_str()) || sec_root {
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
    kept
}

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
            && (is_rooted(&a.name) || (exact_roots.is_none() && !is_local_linkage(a.linkage)));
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
            || (exact_roots.is_none() && !is_local_linkage(eff_link))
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

/// Compacts a single `(Module, WzModuleMeta)` in place to retain ONLY `keep_fns`,
/// `keep_aliases`, and `keep_data` as definitions; any still-referenced non-kept function
/// or data object is preserved as an external declaration so IR verification stays clean.
fn compact_single_module(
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
                    let mut f = func;
                    f.id = new_fid;
                    new_functions.push(f);
                    new_func_index.push(FuncEntry::Defined(new_fi));
                } else if ref_fn_ids.contains(&old_fid) {
                    let new_fid = FuncId::from_usize(new_func_index.len());
                    let new_ei = new_externs.len() as u32;
                    f_map[old_idx] = new_fid;
                    new_externs.push(wz_ir::ExternFunc {
                        id: new_fid,
                        name: func.name,
                        sig: func.sig,
                        linkage: Linkage::External,
                        visibility: func.meta.visibility,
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
            new_data.push(d);
        } else if ref_extern_data.contains(&di) {
            let new_did = DataId::from_usize(new_data.len());
            d_map[di] = new_did;
            d.id = new_did;
            d.linkage = Linkage::External;
            d.bytes.clear();
            d.relocs.clear();
            new_extern_data.insert(new_did);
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
    meta.used_symbols.retain(|s| surviving.contains(s.as_str()));
    meta.extern_data = new_extern_data;
    meta.fn_link_sections = new_fn_secs;
    meta.data_link_sections = new_data_secs;
    meta.fn_aligns = new_fn_aligns;
    meta.data_aliases = new_data_aliases;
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

#[inline]
fn fn_inst_weight(inst_count: usize) -> usize {
    let n = inst_count.max(1);
    n.saturating_add(n.saturating_mul(n) / 512)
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
/// a globally unique `__wzs` suffix and promoted to `Linkage::External` before calling
/// `compact_single_module`, while function/data aliases stay co-located with their targets.
pub fn split_oversized_modules(
    inputs: Vec<LtoInputModule>,
    max_funcs: usize,
    max_insts: usize,
) -> Vec<LtoInputModule> {
    let needs_split = inputs.iter().any(|im| {
        im.ir.functions.len() > 1
            && (im.ir.functions.len() > max_funcs || module_inst_weight(&im.ir) > max_insts)
    });
    if !needs_split {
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

    let fresh_name = |base: &str, m_idx: usize, tag: char, item_idx: usize, used: &mut FxHashSet<String>| {
        let mut cand = format!("{base}__wzs{m_idx}_{tag}{item_idx}");
        let mut n = 1u32;
        while !used.insert(cand.clone()) {
            cand = format!("{base}__wzs{m_idx}_{tag}{item_idx}_{n}");
            n += 1;
        }
        cand
    };

    let mut out = Vec::with_capacity(inputs.len());
    for (m_idx, mut im) in inputs.into_iter().enumerate() {
        let fn_count = im.ir.functions.len();
        let total_insts = module_inst_weight(&im.ir);
        if fn_count <= 1 || (fn_count <= max_funcs && total_insts <= max_insts) {
            out.push(im);
            continue;
        }
        let k_by_fn = fn_count.div_ceil(max_funcs.max(1));
        let k_by_inst = total_insts.div_ceil(max_insts.max(1));
        let k = k_by_fn.max(k_by_inst).clamp(2, 32).min(fn_count);

        // 1. Greedy LPT assignment of functions weighted by superlinear cost.
        let mut order: Vec<(usize, usize)> = im
            .ir
            .functions
            .iter()
            .enumerate()
            .map(|(fi, f)| (fi, fn_inst_weight(f.insts.len())))
            .collect();
        order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut chunk_loads = vec![0usize; k];
        let mut fn_chunk = vec![0usize; fn_count];
        for (fi, w) in order {
            let best = chunk_loads
                .iter()
                .enumerate()
                .min_by_key(|&(c, &lw)| (lw, c))
                .map(|(c, _)| c)
                .unwrap();
            fn_chunk[fi] = best;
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
                let new_name = fresh_name(&old, m_idx, 'f', fi, &mut reserved_names);
                if used_set.contains(&old) {
                    renamed_used.insert(old, new_name.clone());
                }
                f.name = new_name;
                f.meta.linkage = Linkage::External;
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
                let new_name = fresh_name(&old, m_idx, 'd', di, &mut reserved_names);
                if used_set.contains(&old) {
                    renamed_used.insert(old, new_name.clone());
                }
                d.name = new_name;
                d.linkage = Linkage::External;
                if let Some(&idx) = data_alias_idx.get(&did) {
                    im.meta.data_aliases[idx].2 = Linkage::External;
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

        // Record metadata for external stubs without keeping full function bodies alive.
        struct FnStubMeta {
            name: String,
            sig: wz_ir::Signature,
            linkage: Linkage,
            visibility: Visibility,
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
                    }
                }
                FuncEntry::Extern(ei) => {
                    let e = &old_exts[ei as usize];
                    FnStubMeta {
                        name: e.name.clone(),
                        sig: e.sig.clone(),
                        linkage: e.linkage,
                        visibility: e.visibility,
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
                let stub_linkage = if is_def { Linkage::External } else { d.linkage };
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
                });
                sub_ir.func_index.push(FuncEntry::Extern(new_ei));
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

fn partition_modules_balanced_inner(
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
    let split_max_insts = (total_insts / (part_count * 2)).clamp(6000, 32000);
    let mut modules = if part_count > 1 {
        split_oversized_modules(modules, split_max_funcs, split_max_insts)
    } else {
        modules
    };
    let part_count = part_count.min(modules.len());

    // Deterministic ordering: crate_name, largest instruction weight first.
    modules.sort_by(|a, b| {
        a.crate_name
            .cmp(&b.crate_name)
            .then_with(|| module_inst_weight(&b.ir).cmp(&module_inst_weight(&a.ir)))
            .then_with(|| a.meta.module_name.cmp(&b.meta.module_name))
    });

    // Group contiguous same-crate modules into crate buckets capped at ~0.5 partition share
    // so oversized-split chunks distribute evenly instead of re-clumping into one straggler.
    let bucket_inst_cap = (total_insts / (part_count * 2)).max(4000);
    let mut buckets: Vec<(usize, Vec<LtoInputModule>)> = Vec::new();
    for m in modules {
        let weight = module_inst_weight(&m.ir);
        if let Some((b_weight, b_vec)) = buckets.last_mut()
            && b_vec[0].crate_name == m.crate_name
            && *b_weight + weight <= bucket_inst_cap
        {
            *b_weight += weight;
            b_vec.push(m);
        } else {
            buckets.push((weight, vec![m]));
        }
    }
    buckets.sort_by(|a, b| b.0.cmp(&a.0));

    let actual_parts = part_count.min(buckets.len());
    let mut bins: Vec<(usize, Vec<LtoInputModule>)> =
        (0..actual_parts).map(|_| (0usize, Vec::new())).collect();
    for (w, b_mods) in buckets {
        let lightest = bins
            .iter()
            .enumerate()
            .min_by_key(|(idx, (bw, _))| (*bw, *idx))
            .map(|(idx, _)| idx)
            .unwrap();
        bins[lightest].0 += w;
        bins[lightest].1.extend(b_mods);
    }

    let non_empty: Vec<Vec<LtoInputModule>> = bins
        .into_iter()
        .map(|(_, group)| group)
        .filter(|g| !g.is_empty())
        .collect();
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

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{FunctionBuilder, InstId, Signature, TypeId, Visibility, verify_module};
    use wz_target::TargetSpec;

    #[test]
    fn merge_ir_modules_preserves_and_resolves_function_aliases() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );

        // Module A defines `canon` and aliases `dup_alias -> canon`.
        let mut mod_a = Module::new(target);
        let canon_id = mod_a.define_function("canon", sig.clone(), None);
        {
            let f = mod_a.defined_func_mut(canon_id).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            b.ret(&[p0]);
            b.finish();
        }
        mod_a.aliases.push(FuncAlias {
            name: "dup_alias".to_owned(),
            target: canon_id,
            linkage: Linkage::External,
            visibility: Visibility::Default,
        });

        // Module B declares `dup_alias` externally and calls it.
        let mut mod_b = Module::new(target);
        let ext_alias = mod_b.declare_extern_func("dup_alias", sig.clone());
        let caller_id = mod_b.define_function("caller", sig, None);
        {
            let f = mod_b.defined_func_mut(caller_id).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            let res = b
                .call(ext_alias, &[p0], TypeId::I64, None, None)
                .expect("call returns i64");
            b.ret(&[res]);
            b.finish();
        }

        let exports: HashSet<String> = ["caller".to_owned()].into_iter().collect();
        let merged = merge_ir_modules(&[mod_a, mod_b], &exports).unwrap();
        verify_module(&merged).expect("merged module with remapped alias must verify");

        assert!(
            merged.extern_funcs.is_empty(),
            "extern declaration of alias must bind directly to canonical target"
        );
        assert_eq!(merged.aliases.len(), 1);
        assert_eq!(merged.aliases[0].name, "dup_alias");
        assert_eq!(merged.aliases[0].linkage, Linkage::Internal);
        let target_fn = merged.defined_func(merged.aliases[0].target).unwrap();
        assert_eq!(target_fn.name, "canon");
    }

    #[test]
    fn merge_ir_modules_skips_detached_addr_of_global_with_stale_fid() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );

        let mut mod_a = Module::new(target);
        let fid = mod_a.define_function("live_fn", sig, None);
        {
            let f = mod_a.defined_func_mut(fid).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            // Emit an AddrOfGlobal(GLOBAL_IS_FUNC, stale_fid) and detach it from the block
            // to simulate a stale pre-ICF arena entry whose FuncId exceeds f_map.len().
            let stale_fid = FuncId::new(999);
            let _stale_ptr = b.addr_of_func(stale_fid);
            let detached_iid = InstId::from_usize(b.func().insts.len() - 1);
            b.ret(&[p0]);
            b.func_mut().unlink_inst(detached_iid);
            b.finish();
        }

        let exports: HashSet<String> = ["live_fn".to_owned()].into_iter().collect();
        let merged = merge_ir_modules(&[mod_a], &exports)
            .expect("merge_ir_modules must ignore detached AddrOfGlobal with stale FuncId");
        verify_module(&merged).expect("merged module with detached stale AddrOfGlobal must verify");
        assert_eq!(merged.functions.len(), 1);
        assert_eq!(merged.functions[0].name, "live_fn");
    }

    #[test]
    fn thin_lto_imports_external_fn_clones_internal_helper_and_rodata_relocs_and_gcs_clones() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );

        // CGU 0 defines:
        // - private Rodata string `str_lit` and private Rodata `loc` relocating to `str_lit`
        // - internal helper `inner_helper` (reads `loc`)
        // - external `callee_ok` calling `inner_helper` directly
        // - internal `addr_only_helper` and external `callee_addr_taken` taking its address
        let mut cgu0 = Module::new(target);
        let str_did = cgu0.add_data_object("str_lit", 1, DataSection::Rodata, b"abc\0".to_vec());
        cgu0.data_objects[str_did.index()].linkage = Linkage::Internal;
        let loc_did = cgu0.add_data_object("loc_desc", 8, DataSection::Rodata, vec![0u8; 8]);
        cgu0.data_objects[loc_did.index()].linkage = Linkage::Internal;
        cgu0.data_objects[loc_did.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Data(str_did), 0));

        let inner_id = cgu0.define_function("inner_helper", sig.clone(), None);
        cgu0.defined_func_mut(inner_id).unwrap().meta.linkage = Linkage::Internal;
        {
            let f = cgu0.defined_func_mut(inner_id).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            let lp = b.addr_of_data(loc_did);
            let lp_i = b.cast(Opcode::PtrToInt, lp, TypeId::I64);
            let out = b.add(p0, lp_i);
            b.ret(&[out]);
            b.finish();
        }

        let callee_ok_id = cgu0.define_function("callee_ok", sig.clone(), None);
        {
            let f = cgu0.defined_func_mut(callee_ok_id).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            let r = b.call(inner_id, &[p0], TypeId::I64, None, None).unwrap();
            b.ret(&[r]);
            b.finish();
        }

        let addr_internal_id = cgu0.define_function("addr_internal", sig.clone(), None);
        cgu0.defined_func_mut(addr_internal_id).unwrap().meta.linkage = Linkage::Internal;
        {
            let f = cgu0.defined_func_mut(addr_internal_id).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            b.ret(&[p0]);
            b.finish();
        }

        let callee_addr_id = cgu0.define_function("callee_addr_taken", sig.clone(), None);
        {
            let f = cgu0.defined_func_mut(callee_addr_id).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let fp = b.addr_of_func(addr_internal_id);
            let out = b.cast(Opcode::PtrToInt, fp, TypeId::I64);
            b.ret(&[out]);
            b.finish();
        }

        // CGU 1 calls both `callee_ok` and `callee_addr_taken` externally.
        let mut cgu1 = Module::new(target);
        let ext_ok = cgu1.declare_extern_func("callee_ok", sig.clone());
        let ext_addr = cgu1.declare_extern_func("callee_addr_taken", sig.clone());
        let main_id = cgu1.define_function("caller_main", sig, None);
        {
            let f = cgu1.defined_func_mut(main_id).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            let r1 = b.call(ext_ok, &[p0], TypeId::I64, None, None).unwrap();
            let r2 = b.call(ext_addr, &[r1], TypeId::I64, None, None).unwrap();
            b.ret(&[r2]);
            b.finish();
        }

        let empty_ext: FxHashSet<DataId> = FxHashSet::default();
        let empty_fn_sec: FxHashMap<FuncId, String> = FxHashMap::default();
        let empty_data_sec: FxHashMap<DataId, String> = FxHashMap::default();
        let mods = [&cgu0, &cgu1];
        let summaries = vec![
            ModuleSymbolSummary::from_ir("cgu0", &cgu0),
            ModuleSymbolSummary::from_ir("cgu1", &cgu1),
        ];
        let thin = WzThinData::build_with_imports(
            &["caller_main".to_owned()],
            summaries,
            |idx| {
                mods.get(idx)
                    .map(|m| (*m, &empty_ext, &empty_fn_sec, &empty_data_sec))
            },
            OptLevel::Aggressive,
        );

        // `callee_ok` must be planned; `callee_addr_taken` must NOT be planned (address-taken internal fn),
        // yet both cross-CGU references MUST remain in `keep_external` so neither is wrongly internalized.
        assert_eq!(thin.import_plans[1], vec![(0, "callee_ok".to_owned())]);
        assert!(thin.keep_external.contains("callee_ok"));
        assert!(thin.keep_external.contains("callee_addr_taken"));

        // Verify `internalize_thin_module_with_keep` preserves unimported cross-CGU `LinkOnceOdr`
        // symbols (including at `OptLevel::MinSize`) and does not internalize when `exported_symbols` is empty.
        let mut cgu0_check = cgu0.clone();
        cgu0_check.functions.iter_mut().for_each(|f| {
            if f.name == "callee_addr_taken" {
                f.meta.linkage = Linkage::LinkOnceOdr;
            }
        });
        let thin_oz = WzThinData::build_with_imports(
            &["caller_main".to_owned()],
            vec![
                ModuleSymbolSummary::from_ir("cgu0", &cgu0_check),
                ModuleSymbolSummary::from_ir("cgu1", &cgu1),
            ],
            |idx| {
                if idx == 0 {
                    Some((&cgu0_check, &empty_ext, &empty_fn_sec, &empty_data_sec))
                } else {
                    Some((&cgu1, &empty_ext, &empty_fn_sec, &empty_data_sec))
                }
            },
            OptLevel::MinSize,
        );
        assert!(thin_oz.import_plans[1].is_empty());
        assert!(thin_oz.keep_external.contains("callee_addr_taken"));
        internalize_thin_module_with_keep(
            &mut cgu0_check,
            &thin_oz.exported_symbols,
            &thin_oz.keep_external,
        );
        assert_eq!(
            cgu0_check
                .functions
                .iter()
                .find(|f| f.name == "callee_addr_taken")
                .unwrap()
                .meta
                .linkage,
            Linkage::LinkOnceOdr,
            "unimported cross-CGU LinkOnceOdr callee must not be internalized"
        );
        internalize_thin_module_with_keep(
            &mut cgu0_check,
            &HashSet::new(),
            &thin_oz.keep_external,
        );
        assert_eq!(
            cgu0_check
                .functions
                .iter()
                .find(|f| f.name == "callee_addr_taken")
                .unwrap()
                .meta
                .linkage,
            Linkage::LinkOnceOdr,
            "empty exported_symbols must not trigger internalization even when keep_external is non-empty"
        );

        let mut dst = cgu1.clone();
        let mut dst_ext = FxHashSet::default();
        import_thin_functions(&mut dst, &mut dst_ext, 1, &thin.import_plans[1], |idx| {
            mods.get(idx).map(|m| (*m, &empty_ext))
        });
        verify_module(&dst).expect("module with imported fn + cloned helper + rodata reloc must verify");
        assert!(dst
            .functions
            .iter()
            .any(|f| f.name == "callee_ok" && f.meta.linkage == Linkage::AvailableExternally));
        assert!(dst
            .functions
            .iter()
            .any(|f| f.name.starts_with(THIN_CLONED_FN_PREFIX) && f.meta.linkage == Linkage::Internal));

        // After demoting `AvailableExternally` (`callee_ok`) without inlining, the cloned internal
        // helper becomes unreachable from `caller_main` and must be GC'd cleanly.
        let mut post_demote = dst.clone();
        let mut remaining = Vec::new();
        let mut fi_map = vec![None; post_demote.functions.len()];
        for (old_fi, func) in std::mem::take(&mut post_demote.functions).into_iter().enumerate() {
            if func.meta.linkage == Linkage::AvailableExternally {
                let ei = post_demote.extern_funcs.len() as u32;
                let fid = func.id;
                post_demote.extern_funcs.push(wz_ir::ExternFunc {
                    id: fid,
                    name: func.name,
                    sig: func.sig,
                    linkage: Linkage::External,
                    visibility: func.meta.visibility,
                });
                post_demote.func_index[fid.index()] = FuncEntry::Extern(ei);
            } else {
                fi_map[old_fi] = Some(remaining.len() as u32);
                remaining.push(func);
            }
        }
        for e in &mut post_demote.func_index {
            if let FuncEntry::Defined(old_fi) = *e
                && let Some(new_fi) = fi_map[old_fi as usize]
            {
                *e = FuncEntry::Defined(new_fi);
            }
        }
        post_demote.functions = remaining;
        gc_unreachable_thin_clones(&mut post_demote);
        verify_module(&post_demote).expect("module after gc_unreachable_thin_clones must verify");
        assert!(
            !post_demote
                .functions
                .iter()
                .any(|f| f.name.starts_with(THIN_CLONED_FN_PREFIX)),
            "unreachable cloned thin helper must be GC'd"
        );
    }

    fn push_ar_entry(out: &mut Vec<u8>, name: &str, body: &[u8]) {
        let mut hdr = [b' '; 60];
        let nb = name.as_bytes();
        hdr[..nb.len()].copy_from_slice(nb);
        let sz = body.len().to_string();
        hdr[48..48 + sz.len()].copy_from_slice(sz.as_bytes());
        hdr[58] = b'`';
        hdr[59] = b'\n';
        out.extend_from_slice(&hdr);
        out.extend_from_slice(body);
        if body.len() % 2 == 1 {
            out.push(b'\n');
        }
    }

    #[test]
    fn parse_ar_members_handles_svr4_long_names_and_bsd_extended_names() {
        let mut ar = b"!<arch>\n".to_vec();
        push_ar_entry(&mut ar, "/", b"\x00\x00\x00\x00");
        push_ar_entry(&mut ar, "//", b"very_long_member_name_one.rcgu.o/\n");
        push_ar_entry(&mut ar, "short.o/", b"OBJ1");
        push_ar_entry(&mut ar, "/0", b"OBJ2!");
        let bsd_name = b"bsd_extended_member.o\0\0\0";
        let mut bsd_body = bsd_name.to_vec();
        bsd_body.extend_from_slice(b"OBJ3");
        push_ar_entry(&mut ar, &format!("#1/{}", bsd_name.len()), &bsd_body);

        let members = parse_ar_members(&ar).expect("valid ar");
        assert_eq!(members.len(), 3);
        assert_eq!(members[0].name, "short.o");
        assert_eq!(members[0].bytes, b"OBJ1");
        assert_eq!(members[1].name, "very_long_member_name_one.rcgu.o");
        assert_eq!(members[1].bytes, b"OBJ2!");
        assert_eq!(members[2].name, "bsd_extended_member.o");
        assert_eq!(members[2].bytes, b"OBJ3");
    }

    #[test]
    fn cross_crate_disambiguation_metadata_reachability_and_dce() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );
        let void_sig = Signature::new(vec![], vec![], target.default_c_call_conv());

        // Crate A (upstream):
        // - Internal helper `dup_priv` returning p0 + 1
        // - Internal data `alloc0` = [1, 2, 3, 4]
        // - External `api_a` calling `dup_priv` and reading `alloc0`
        // - Dead external `unused_upstream`
        // - Retained init data in `.CRT$XCU` (`init_hook`) pointing to `init_fn`
        // - Duplicate WeakOdr `shared_gen`
        let mut mod_a = Module::new(target);
        let a_data = mod_a.add_data_object("alloc0", 4, DataSection::Rodata, vec![1, 2, 3, 4]);
        mod_a.data_objects[a_data.index()].linkage = Linkage::Internal;
        let a_priv = mod_a.define_function("dup_priv", sig.clone(), None);
        mod_a.defined_func_mut(a_priv).unwrap().meta.linkage = Linkage::Internal;
        {
            let f = mod_a.defined_func_mut(a_priv).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            let dp = b.addr_of_data(a_data);
            let lv = b.load(dp, TypeId::I32, 4);
            let ext = b.cast(Opcode::ZExt, lv, TypeId::I64);
            let r = b.add(p0, ext);
            b.ret(&[r]);
            b.finish();
        }
        let api_a = mod_a.define_function("api_a", sig.clone(), None);
        {
            let f = mod_a.defined_func_mut(api_a).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            let r = b.call(a_priv, &[p0], TypeId::I64, None, None).unwrap();
            b.ret(&[r]);
            b.finish();
        }
        let unused_a = mod_a.define_function("unused_upstream", sig.clone(), None);
        {
            let f = mod_a.defined_func_mut(unused_a).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            b.ret(&[p0]);
            b.finish();
        }
        let init_fn = mod_a.define_function("init_fn", void_sig.clone(), None);
        {
            let f = mod_a.defined_func_mut(init_fn).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            b.ret(&[]);
            b.finish();
        }
        let init_data = mod_a.add_data_object("init_hook", 8, DataSection::Rodata, vec![0; 8]);
        mod_a.data_objects[init_data.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Func(init_fn), 0));
        let shared_a = mod_a.define_function("shared_gen", sig.clone(), None);
        mod_a.defined_func_mut(shared_a).unwrap().meta.linkage = Linkage::WeakOdr;
        {
            let f = mod_a.defined_func_mut(shared_a).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            b.ret(&[p0]);
            b.finish();
        }
        let mut meta_a = WzModuleMeta {
            module_name: "crate_a.cgu0".to_owned(),
            used_symbols: vec!["init_hook".to_owned()],
            ..WzModuleMeta::default()
        };
        meta_a.data_link_sections.insert(init_data, ".CRT$XCU".to_owned());
        meta_a.fn_aligns.insert(api_a, 32);

        // Crate B (local):
        // - Colliding internal helper `dup_priv` and internal data `alloc0` = [9, 9, 9, 9]
        // - External `main` calling `api_a`, `dup_priv`, and `shared_gen`
        // - Duplicate WeakOdr `shared_gen`
        let mut mod_b = Module::new(target);
        let b_data = mod_b.add_data_object("alloc0", 4, DataSection::Rodata, vec![9, 9, 9, 9]);
        mod_b.data_objects[b_data.index()].linkage = Linkage::Internal;
        let b_priv = mod_b.define_function("dup_priv", sig.clone(), None);
        mod_b.defined_func_mut(b_priv).unwrap().meta.linkage = Linkage::Internal;
        {
            let f = mod_b.defined_func_mut(b_priv).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            let dp = b.addr_of_data(b_data);
            let lv = b.load(dp, TypeId::I32, 4);
            let ext = b.cast(Opcode::ZExt, lv, TypeId::I64);
            let r = b.add(p0, ext);
            b.ret(&[r]);
            b.finish();
        }
        let ext_api_a = mod_b.declare_extern_func("api_a", sig.clone());
        let shared_b = mod_b.define_function("shared_gen", sig.clone(), None);
        mod_b.defined_func_mut(shared_b).unwrap().meta.linkage = Linkage::WeakOdr;
        {
            let f = mod_b.defined_func_mut(shared_b).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            b.ret(&[p0]);
            b.finish();
        }
        let main_id = mod_b.define_function("main", sig, None);
        {
            let f = mod_b.defined_func_mut(main_id).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            let r1 = b.call(ext_api_a, &[p0], TypeId::I64, None, None).unwrap();
            let r2 = b.call(b_priv, &[r1], TypeId::I64, None, None).unwrap();
            let r3 = b.call(shared_b, &[r2], TypeId::I64, None, None).unwrap();
            b.ret(&[r3]);
            b.finish();
        }
        let meta_b = WzModuleMeta {
            module_name: "crate_b.cgu0".to_owned(),
            ..WzModuleMeta::default()
        };

        let inputs = vec![
            LtoInputModule {
                crate_name: "crate_a".to_owned(),
                is_local: false,
                ir: mod_a,
                meta: meta_a,
            },
            LtoInputModule {
                crate_name: "crate_b".to_owned(),
                is_local: true,
                ir: mod_b,
                meta: meta_b,
            },
        ];

        let roots: HashSet<String> = ["main".to_owned()].into_iter().collect();
        let reachable = select_reachable_modules(inputs, &roots);
        assert_eq!(reachable.len(), 2);

        // `unused_upstream` must be dropped before merging.
        assert!(
            reachable
                .iter()
                .all(|m| m.ir.functions.iter().all(|f| f.name != "unused_upstream")),
            "dead upstream function must be stripped by reachability"
        );
        // `init_hook` and its target `init_fn` must survive!
        assert!(
            reachable
                .iter()
                .any(|m| m.ir.functions.iter().any(|f| f.name == "init_fn"))
        );
        // Exactly one module owns `shared_gen` (local crate_b wins).
        let owners: Vec<&str> = reachable
            .iter()
            .filter(|m| m.ir.functions.iter().any(|f| f.name == "shared_gen"))
            .map(|m| m.crate_name.as_str())
            .collect();
        assert_eq!(owners, vec!["crate_b"]);

        // Merge with internalization and verify both `alloc0` payloads and metadata survive.
        let (mut merged, mut merged_meta) = merge_lto_modules(reachable, Some(&roots)).unwrap();
        verify_module(&merged).expect("merged LTO module must verify");

        let alloc_payloads: Vec<Vec<u8>> = merged
            .data_objects
            .iter()
            .filter(|d| d.name.starts_with("alloc0"))
            .map(|d| d.bytes.clone())
            .collect();
        assert_eq!(alloc_payloads.len(), 2, "colliding internal data must both survive");
        assert!(alloc_payloads.contains(&vec![1, 2, 3, 4]));
        assert!(alloc_payloads.contains(&vec![9, 9, 9, 9]));

        assert!(merged_meta.used_symbols.contains(&"init_hook".to_owned()));
        assert!(
            merged_meta
                .data_link_sections
                .values()
                .any(|s| s == ".CRT$XCU")
        );
        assert!(merged_meta.fn_aligns.values().any(|&a| a == 32));

        let api_fn = merged.functions.iter().find(|f| f.name == "api_a").unwrap();
        assert_eq!(api_fn.meta.linkage, Linkage::Internal);
        let init_fn_def = merged.functions.iter().find(|f| f.name == "init_fn").unwrap();
        assert_eq!(init_fn_def.meta.linkage, Linkage::Internal);

        // Post-opt GlobalDCE keeps `main`, `api_a`, both `dup_priv*`, `shared_gen`, `init_hook`, `init_fn`.
        gc_dead_module_items(&mut merged, &mut merged_meta, Some(&roots));
        verify_module(&merged).expect("post-DCE module must verify");
        assert!(merged.functions.iter().any(|f| f.name == "init_fn"));
        assert!(merged.functions.iter().any(|f| f.name == "api_a"));
    }

    #[test]
    fn split_oversized_module_balances_chunks_and_promotes_cross_chunk_locals() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );
        let mut ir = Module::new(target);
        let shared_data = ir.add_data_object("priv_tbl", 4, DataSection::Rodata, vec![7, 0, 0, 0]);
        ir.data_objects[shared_data.index()].linkage = Linkage::Internal;

        let helper = ir.define_function("priv_helper", sig.clone(), None);
        ir.defined_func_mut(helper).unwrap().meta.linkage = Linkage::Internal;
        {
            let f = ir.defined_func_mut(helper).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            let dp = b.addr_of_data(shared_data);
            let lv = b.load(dp, TypeId::I32, 4);
            let ext = b.cast(Opcode::ZExt, lv, TypeId::I64);
            let r = b.add(p0, ext);
            b.ret(&[r]);
            b.finish();
        }
        // Create 4 callers referencing `priv_helper` and `priv_tbl` so splitting forces cross-chunk promotion.
        for i in 0..4 {
            let cid = ir.define_function(format!("entry_{i}"), sig.clone(), None);
            let f = ir.defined_func_mut(cid).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            let r = b.call(helper, &[p0], TypeId::I64, None, None).unwrap();
            let dp = b.addr_of_data(shared_data);
            let lv = b.load(dp, TypeId::I32, 4);
            let ext = b.cast(Opcode::ZExt, lv, TypeId::I64);
            let sum = b.add(r, ext);
            b.ret(&[sum]);
            b.finish();
        }
        ir.aliases.push(wz_ir::FuncAlias {
            name: "priv_helper_alias".to_owned(),
            target: helper,
            linkage: Linkage::External,
            visibility: Visibility::Default,
        });

        let meta = WzModuleMeta {
            module_name: "giant.cgu0".to_owned(),
            used_symbols: vec!["priv_tbl".to_owned()],
            ..WzModuleMeta::default()
        };
        let chunks = split_oversized_modules(
            vec![LtoInputModule {
                crate_name: "giant".to_owned(),
                is_local: false,
                ir,
                meta,
            }],
            2,
            10_000,
        );
        assert!(chunks.len() >= 2, "expected module to split into multiple chunks");
        for ch in &chunks {
            verify_module(&ch.ir).expect("every split chunk must verify");
        }
        let (remerged, remerged_meta) = merge_lto_modules(chunks, None).unwrap();
        verify_module(&remerged).expect("re-merged split module must verify");
        assert!(remerged.functions.iter().any(|f| f.name.starts_with("priv_helper")));
        assert!(remerged.aliases.iter().any(|a| a.name == "priv_helper_alias"));
        assert!(
            remerged_meta
                .used_symbols
                .iter()
                .any(|s| s.starts_with("priv_tbl")),
            "used_symbols entry must follow renamed promoted data symbol: {:?}",
            remerged_meta.used_symbols
        );
    }

    #[test]
    fn data_alias_survives_reachability_merge_dce_and_split_with_strong_stubs() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let sig = Signature::new(
            vec![],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );
        let mut ir = Module::new(target);
        // Target data object (real local definition).
        let target_did = ir.add_data_object("alias_target", 8, DataSection::Rodata, vec![7; 8]);
        ir.data_objects[target_did.index()].linkage = Linkage::Internal;
        // Mirror `cx.rs`: alias id is in `extern_data` AND in `meta.data_aliases`.
        let alias_did = ir.add_data_object("pub_data_alias", 8, DataSection::Rodata, Vec::new());
        ir.data_objects[alias_did.index()].linkage = Linkage::WeakOdr;

        // WeakOdr helper forces `split_oversized_modules` to emit a cross-chunk stub.
        let helper_id = ir.define_function("weak_helper", sig.clone(), None);
        ir.defined_func_mut(helper_id).unwrap().meta.linkage = Linkage::WeakOdr;
        {
            let f = ir.defined_func_mut(helper_id).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p = b.addr_of_data(alias_did);
            let v = b.load(p, TypeId::I64, 8);
            b.ret(&[v]);
            b.finish();
        }
        for i in 0..4 {
            let cid = ir.define_function(format!("caller_{i}"), sig.clone(), None);
            let f = ir.defined_func_mut(cid).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let r = b.call(helper_id, &[], TypeId::I64, None, None).unwrap();
            let ap = b.addr_of_data(alias_did);
            let av = b.load(ap, TypeId::I64, 8);
            let sum = b.add(r, av);
            b.ret(&[sum]);
            b.finish();
        }

        let mut meta = WzModuleMeta {
            module_name: "alias_mod.cgu0".to_owned(),
            used_symbols: vec!["pub_data_alias".to_owned()],
            ..WzModuleMeta::default()
        };
        meta.extern_data.insert(alias_did);
        meta.data_aliases
            .push((alias_did, target_did, Linkage::WeakOdr, Visibility::Default));

        let roots: HashSet<String> = [
            "caller_0".to_owned(),
            "caller_1".to_owned(),
            "caller_2".to_owned(),
            "caller_3".to_owned(),
            "pub_data_alias".to_owned(),
        ]
        .into_iter()
        .collect();

        // 1. select_reachable_modules keeps alias, target, and `used_symbols` entry.
        let reachable = select_reachable_modules(
            vec![LtoInputModule {
                crate_name: "alias_crate".to_owned(),
                is_local: true,
                ir,
                meta,
            }],
            &roots,
        );
        assert_eq!(reachable.len(), 1);
        assert_eq!(reachable[0].meta.data_aliases.len(), 1);
        let (ra, rt, _, _) = reachable[0].meta.data_aliases[0];
        assert!(reachable[0].meta.extern_data.contains(&ra));
        assert!(!reachable[0].meta.extern_data.contains(&rt));
        assert_eq!(reachable[0].ir.data_objects[ra.index()].name, "pub_data_alias");
        assert_eq!(reachable[0].ir.data_objects[rt.index()].bytes, vec![7; 8]);
        assert!(reachable[0].meta.used_symbols.contains(&"pub_data_alias".to_owned()));

        // 2. merge_lto_modules preserves alias contract (`aid` in `extern_data`, `tid` defined).
        let (mut merged, mut merged_meta) = merge_lto_modules(reachable, Some(&roots)).unwrap();
        verify_module(&merged).expect("merged alias module must verify");
        assert_eq!(merged_meta.data_aliases.len(), 1);
        let (ma, mt, _, _) = merged_meta.data_aliases[0];
        assert!(merged_meta.extern_data.contains(&ma));
        assert!(!merged_meta.extern_data.contains(&mt));

        // 3. gc_dead_module_items keeps alias + target + used_symbols intact.
        gc_dead_module_items(&mut merged, &mut merged_meta, Some(&roots));
        verify_module(&merged).expect("post-DCE alias module must verify");
        assert_eq!(merged_meta.data_aliases.len(), 1);
        let (ga, gt, _, _) = merged_meta.data_aliases[0];
        assert!(merged_meta.extern_data.contains(&ga));
        assert!(!merged_meta.extern_data.contains(&gt));
        assert!(merged_meta.used_symbols.contains(&"pub_data_alias".to_owned()));

        // 4. split_oversized_modules preserves alias in chunk 0 and emits strong External stubs.
        let chunks = split_oversized_modules(
            vec![LtoInputModule {
                crate_name: "alias_crate".to_owned(),
                is_local: true,
                ir: merged,
                meta: merged_meta,
            }],
            2,
            10_000,
        );
        assert!(chunks.len() >= 2);
        let mut saw_alias_def = false;
        let mut saw_alias_stub = false;
        let mut saw_weak_fn_stub = false;
        for ch in &chunks {
            verify_module(&ch.ir).expect("split alias chunk must verify");
            if let Some(&(sa, st, _, _)) = ch.meta.data_aliases.first() {
                saw_alias_def = true;
                assert!(ch.meta.extern_data.contains(&sa));
                assert!(!ch.meta.extern_data.contains(&st));
                assert_eq!(ch.ir.data_objects[sa.index()].name, "pub_data_alias");
                assert_eq!(ch.ir.data_objects[st.index()].bytes, vec![7; 8]);
            } else {
                for (di, d) in ch.ir.data_objects.iter().enumerate() {
                    if d.name == "pub_data_alias" {
                        saw_alias_stub = true;
                        assert!(ch.meta.extern_data.contains(&DataId::from_usize(di)));
                        assert_eq!(d.linkage, Linkage::External);
                    }
                }
            }
            for ext in &ch.ir.extern_funcs {
                if ext.name == "weak_helper" {
                    saw_weak_fn_stub = true;
                    assert_eq!(ext.linkage, Linkage::External);
                }
            }
        }
        assert!(saw_alias_def, "chunk 0 must retain data_alias definition");
        assert!(
            saw_alias_stub || saw_weak_fn_stub,
            "expected at least one cross-chunk strong External stub"
        );
    }

    #[test]
    fn platform_prefixed_roots_survive_merge_internalize_and_dce() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );
        let mut ir = Module::new(target);
        for name in ["foo", "bar", "dead_fn"] {
            let fid = ir.define_function(name, sig.clone(), None);
            let f = ir.defined_func_mut(fid).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            b.ret(&[p0]);
            b.finish();
        }
        let meta = WzModuleMeta {
            module_name: "plat.cgu0".to_owned(),
            ..WzModuleMeta::default()
        };
        // Unexpanded Mach-O `_foo` and COFF `__imp_bar` roots.
        let raw_roots: HashSet<String> = ["_foo".to_owned(), "__imp_bar".to_owned()]
            .into_iter()
            .collect();

        // 1. merge_lto_modules keeps `foo` and `bar` External while internalizing `dead_fn`.
        let (merged, merged_meta) = merge_lto_modules(
            vec![LtoInputModule {
                crate_name: "plat".to_owned(),
                is_local: true,
                ir: ir.clone(),
                meta: meta.clone(),
            }],
            Some(&raw_roots),
        )
        .unwrap();
        assert_eq!(
            merged.functions.iter().find(|f| f.name == "foo").unwrap().meta.linkage,
            Linkage::External
        );
        assert_eq!(
            merged.functions.iter().find(|f| f.name == "bar").unwrap().meta.linkage,
            Linkage::External
        );
        assert_eq!(
            merged.functions.iter().find(|f| f.name == "dead_fn").unwrap().meta.linkage,
            Linkage::Internal
        );

        // 2. internalize_partition_module keeps `foo` and `bar` External with raw roots.
        let mut part_ir = ir;
        internalize_partition_module(&mut part_ir, &meta, &raw_roots, &HashSet::new(), &HashSet::new());
        assert_eq!(
            part_ir.functions.iter().find(|f| f.name == "foo").unwrap().meta.linkage,
            Linkage::External
        );
        assert_eq!(
            part_ir.functions.iter().find(|f| f.name == "bar").unwrap().meta.linkage,
            Linkage::External
        );
        assert_eq!(
            part_ir.functions.iter().find(|f| f.name == "dead_fn").unwrap().meta.linkage,
            Linkage::Internal
        );

        // 3. gc_dead_module_items keeps `foo` and `bar` and deletes `dead_fn`.
        let mut dce_ir = merged;
        let mut dce_meta = merged_meta;
        gc_dead_module_items(&mut dce_ir, &mut dce_meta, Some(&raw_roots));
        assert!(dce_ir.functions.iter().any(|f| f.name == "foo"));
        assert!(dce_ir.functions.iter().any(|f| f.name == "bar"));
        assert!(!dce_ir.functions.iter().any(|f| f.name == "dead_fn"));
    }
}
