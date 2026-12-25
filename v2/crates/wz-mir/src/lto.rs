//! ThinLTO and FatLTO module merging and internalization over `wz-ir`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AbiExt, AsmOperandKind, BlockId, CallTarget, ConstData, DataId, DataObject, DataReloc,
    DataSection, EhAux, EhClause, ExternFunc, FuncAlias, FuncEntry, FuncId, Function,
    FunctionMeta, GlobalRef, InstFlags, Linkage, Module, Opcode, ParamKind, RegionKind, Signature,
    TypeId, ValueId, Visibility,
};
use wz_target::{CallingConv, CpuFeatures, OptLevel};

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
    /// Symbol names provably `nounwind` globally across all participating modules/partitions.
    pub extern_nounwind: Option<Arc<FxHashSet<String>>>,
    /// Remaining uncompiled ThinLTO modules for dynamic CGU-aware concurrency leasing.
    pub remaining_modules: Arc<AtomicUsize>,
}

/// Computes the globally sound set of symbol names that are provably `nounwind`
/// across all participating module summaries.
///
/// A symbol is included ONLY if at least one module defines it and EVERY definition
/// across all participating summaries reported it in `nounwind_funcs` (excluding
/// interposable linkages `WeakAny`/`LinkOnceAny`/`Common`, local linkages,
/// `AvailableExternally`, aliases, and interposable-tainted callers).
pub fn compute_global_extern_nounwind(summaries: &[ModuleSymbolSummary]) -> FxHashSet<String> {
    let mut status: FxHashMap<&str, bool> = FxHashMap::default();
    for summary in summaries {
        let nw: FxHashSet<&str> = summary.nounwind_funcs.iter().map(String::as_str).collect();
        for sym in &summary.defined_funcs {
            let is_nw = nw.contains(sym.as_str());
            status
                .entry(sym.as_str())
                .and_modify(|all_nw| *all_nw &= is_nw)
                .or_insert(is_nw);
        }
    }
    status
        .into_iter()
        .filter_map(|(name, all_nw)| all_nw.then(|| name.to_owned()))
        .collect()
}

/// Extends [`compute_global_extern_nounwind`] with bounded monotonic fixed-point
/// propagation over in-memory modules so multi-hop cross-partition `nounwind` call
/// chains converge while preserving soundness against wire-only or conflicting definitions.
pub fn compute_global_extern_nounwind_fixed_point<'a>(
    summaries: &[ModuleSymbolSummary],
    get_ir: impl Fn(usize) -> Option<&'a Module>,
    max_rounds: usize,
) -> FxHashSet<String> {
    let mut global_nw = compute_global_extern_nounwind(summaries);
    if summaries.len() < 2 || max_rounds == 0 {
        return global_nw;
    }

    let mut def_mods: FxHashMap<&str, Vec<usize>> = FxHashMap::default();
    for (idx, summary) in summaries.iter().enumerate() {
        for sym in &summary.defined_funcs {
            let mods = def_mods.entry(sym.as_str()).or_default();
            if mods.last().copied() != Some(idx) {
                mods.push(idx);
            }
        }
    }

    let mod_has_ir: Vec<bool> = (0..summaries.len()).map(|i| get_ir(i).is_some()).collect();
    let mod_calls_extern: Vec<FxHashSet<&'a str>> = (0..summaries.len())
        .map(|i| {
            let mut set = FxHashSet::default();
            if let Some(ir) = get_ir(i) {
                for ext in &ir.extern_funcs {
                    if !wz_opt::passes::invoke_to_call::is_interposable_linkage(ext.linkage) {
                        set.insert(ext.name.as_str());
                    }
                }
            }
            set
        })
        .collect();
    let mut mod_nw_sets: Vec<FxHashSet<String>> = summaries
        .iter()
        .map(|s| s.nounwind_funcs.iter().cloned().collect())
        .collect();
    let mut newly_added: FxHashSet<String> = global_nw.clone();

    for _round in 0..max_rounds {
        if newly_added.is_empty() {
            break;
        }
        let dirty_mods: Vec<usize> = (0..summaries.len())
            .filter(|&i| {
                if !mod_has_ir[i] {
                    return false;
                }
                if mod_calls_extern[i].len() < newly_added.len() {
                    mod_calls_extern[i]
                        .iter()
                        .any(|&s| newly_added.contains(s))
                } else {
                    newly_added
                        .iter()
                        .any(|s| mod_calls_extern[i].contains(s.as_str()))
                }
            })
            .collect();
        if dirty_mods.is_empty() {
            break;
        }

        let updated: Vec<(usize, Vec<String>)> = dirty_mods
            .into_iter()
            .filter_map(|i| {
                let ir = get_ir(i)?;
                Some((
                    i,
                    crate::pre_lto::compute_module_nounwind_funcs_with_extern(
                        ir,
                        Some(&global_nw),
                    ),
                ))
            })
            .collect();

        let mut next_added: FxHashSet<String> = FxHashSet::default();
        for (i, new_list) in updated {
            for name in new_list {
                if mod_nw_sets[i].insert(name.clone())
                    && !global_nw.contains(&name)
                    && let Some(owners) = def_mods.get(name.as_str())
                    && owners.iter().all(|&oi| mod_nw_sets[oi].contains(&name))
                {
                    next_added.insert(name);
                }
            }
        }
        for name in &next_added {
            global_nw.insert(name.clone());
        }
        newly_added = next_added;
    }

    global_nw
}

/// Recomputes the globally sound `extern_nounwind` set over the actual post-promotion
/// (or post-early-opt) partition modules, plus any optional non-partitioned wire-only
/// summaries, using bounded monotonic fixed-point propagation.
pub fn recompute_partitions_extern_nounwind(
    partitions: &[(Module, WzModuleMeta)],
    extra_wire_summaries: &[ModuleSymbolSummary],
    max_rounds: usize,
) -> Option<Arc<FxHashSet<String>>> {
    if partitions.is_empty() && extra_wire_summaries.is_empty() {
        return None;
    }
    let mut summaries: Vec<ModuleSymbolSummary> = if partitions.len() >= 4 {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
            .min(partitions.len())
            .max(1);
        let chunk_size = partitions.len().div_ceil(workers);
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for chunk in partitions.chunks(chunk_size) {
                handles.push(scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|(ir, meta)| {
                            ModuleSymbolSummary::from_ir_with_used(
                                &meta.module_name,
                                ir,
                                &meta.used_symbols,
                            )
                        })
                        .collect::<Vec<_>>()
                }));
            }
            let mut out = Vec::with_capacity(partitions.len() + extra_wire_summaries.len());
            for h in handles {
                out.extend(h.join().expect("extern_nounwind summary worker panicked"));
            }
            out
        })
    } else {
        let mut out = Vec::with_capacity(partitions.len() + extra_wire_summaries.len());
        for (ir, meta) in partitions {
            out.push(ModuleSymbolSummary::from_ir_with_used(
                &meta.module_name,
                ir,
                &meta.used_symbols,
            ));
        }
        out
    };
    if !extra_wire_summaries.is_empty() {
        summaries.extend(extra_wire_summaries.iter().cloned());
    }
    let ext_nw = compute_global_extern_nounwind_fixed_point(
        &summaries,
        |idx| partitions.get(idx).map(|(ir, _)| ir),
        max_rounds,
    );
    (!ext_nw.is_empty()).then(|| Arc::new(ext_nw))
}

/// Maximum byte payload size for cross-partition immutable `.rodata` importing
/// (covers lookup tables such as `serde_json::ser::ESCAPE` and `blake3`'s 896-byte
/// `MSG_SCHEDULE`, small string literals, and compact constant tables).
pub const MAX_CROSS_PARTITION_RODATA_BYTES: usize = 2048;

/// Imports small, defined, non-interposable, reloc-free immutable `.rodata` objects
/// across ThinLTO partitions into matching extern `DataObject` declarations as
/// `Linkage::AvailableExternally` so post-LTO passes (`ScanUnrollPass`,
/// `InstCombinePass`, `ByteReductionsPass`, `GvnPass`) can inspect their constant bytes.
///
/// Any symbol with conflicting payloads or any non-rodata, writable, relocatable,
/// interposable, oversized, link-section-overridden, or data-alias definition is excluded.
/// Imported entries remain in `WzModuleMeta::extern_data` and are cleared back to empty
/// `Linkage::External` declarations by `demote_available_externally_in_place` before
/// backend object emission.
pub fn import_immutable_rodata_into_partitions(
    partitions: &mut [(Module, WzModuleMeta)],
) -> usize {
    if partitions.len() < 2 {
        return 0;
    }
    let mut rodata_map: FxHashMap<String, Option<(Vec<u8>, u32)>> = FxHashMap::default();
    for (ir, meta) in partitions.iter() {
        let alias_links: FxHashMap<DataId, Linkage> = meta
            .data_aliases
            .iter()
            .map(|&(aid, _, link, _)| (aid, link))
            .collect();
        for (di, d) in ir.data_objects.iter().enumerate() {
            let did = DataId::from_usize(di);
            let eff_link = alias_links.get(&did).copied().unwrap_or(d.linkage);
            if eff_link == Linkage::AvailableExternally || is_local_linkage(eff_link) {
                continue;
            }
            if meta.extern_data.contains(&did) {
                if alias_links.contains_key(&did) {
                    rodata_map.insert(d.name.clone(), None);
                }
                continue;
            }
            let eligible = !matches!(
                eff_link,
                Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
            ) && d.section == DataSection::Rodata
                && !d.writable
                && d.relocs.is_empty()
                && !d.bytes.is_empty()
                && d.bytes.len() <= MAX_CROSS_PARTITION_RODATA_BYTES
                && !meta.data_link_sections.contains_key(&did);
            if !eligible {
                rodata_map.insert(d.name.clone(), None);
                continue;
            }
            match rodata_map.entry(d.name.clone()) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(Some((d.bytes.clone(), d.align)));
                }
                std::collections::hash_map::Entry::Occupied(mut e) => {
                    if let Some((ref prev_bytes, ref mut prev_align)) = *e.get_mut() {
                        if prev_bytes.as_slice() == d.bytes.as_slice() {
                            *prev_align = (*prev_align).min(d.align);
                        } else {
                            *e.get_mut() = None;
                        }
                    }
                }
            }
        }
    }

    let mut imported = 0usize;
    for (dst_ir, dst_meta) in partitions.iter_mut() {
        let alias_ids: FxHashSet<DataId> = dst_meta
            .data_aliases
            .iter()
            .map(|&(aid, _, _, _)| aid)
            .collect();
        for (di, dst_obj) in dst_ir.data_objects.iter_mut().enumerate() {
            let did = DataId::from_usize(di);
            if !dst_meta.extern_data.contains(&did)
                || alias_ids.contains(&did)
                || !dst_obj.bytes.is_empty()
                || !dst_obj.relocs.is_empty()
                || dst_obj.linkage != Linkage::External
                || dst_obj.section == DataSection::Tls
                || dst_meta.data_link_sections.contains_key(&did)
            {
                continue;
            }
            if let Some(Some((src_bytes, src_align))) = rodata_map.get(&dst_obj.name) {
                dst_obj.bytes = src_bytes.clone();
                dst_obj.section = DataSection::Rodata;
                dst_obj.writable = false;
                dst_obj.align = (*src_align).max(1);
                dst_obj.linkage = Linkage::AvailableExternally;
                imported += 1;
            }
        }
    }
    imported
}

/// Import budgeting and prioritization parameters for ThinLTO cross-partition importing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThinImportBudget {
    pub max_always: usize,
    pub max_hint: usize,
    pub max_normal: usize,
    pub max_single_caller_insts: usize,
    pub max_funcs_per_cgu: usize,
    pub max_insts_per_cgu: usize,
    pub max_depth: usize,
    pub max_nounwind_rounds: usize,
    pub prioritize_single_caller: bool,
}

impl ThinImportBudget {
    /// Default budget for `Auto`/`Thin` partitioned ThinLTO (preserves compile-time parity
    /// across large multi-crate builds while extending `extern_nounwind` convergence to 6 rounds).
    pub fn for_opt_level(opt_level: OptLevel) -> Self {
        let (max_always, max_hint, max_normal, max_funcs_per_cgu, max_insts_per_cgu) =
            match opt_level {
                OptLevel::Size => (400usize, 140usize, 80usize, 64usize, 3_000usize),
                OptLevel::Aggressive => (900usize, 280usize, 135usize, 200usize, 12_000usize),
                _ => {
                    // In `ThinLocal` and cross-crate partitioned ThinLTO at `-O2`, keep import
                    // budgets monotonic (<= `-O3`) and aligned with `wz-opt`'s inline thresholds
                    // so hot cross-crate helpers inline without bloating compile time or `.text`.
                    (600usize, 240usize, 120usize, 160usize, 10_000usize)
                }
            };
        Self {
            max_always,
            max_hint,
            max_normal,
            max_single_caller_insts: max_normal,
            max_funcs_per_cgu,
            max_insts_per_cgu,
            max_depth: 3,
            max_nounwind_rounds: 6,
            prioritize_single_caller: false,
        }
    }

    /// Widened single-caller-prioritizing budget for partitioned `Fat` + `codegen-units = 1`
    /// crates (e.g. `just`, `bat`) so cross-partition single-caller helpers import into their
    /// sole calling partition, inline during `early` opt, and get deleted by post-early GC.
    pub fn for_fat_cgu1(opt_level: OptLevel) -> Self {
        if opt_level == OptLevel::Size {
            Self {
                max_always: 400,
                max_hint: 140,
                max_normal: 80,
                max_single_caller_insts: 140,
                max_funcs_per_cgu: 192,
                max_insts_per_cgu: 9_000,
                max_depth: 3,
                max_nounwind_rounds: 6,
                prioritize_single_caller: true,
            }
        } else {
            Self {
                max_always: 900,
                max_hint: 360,
                max_normal: 220,
                max_single_caller_insts: 360,
                max_funcs_per_cgu: 600,
                max_insts_per_cgu: 40_000,
                max_depth: 3,
                max_nounwind_rounds: 6,
                prioritize_single_caller: true,
            }
        }
    }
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
        let ext_nw = compute_global_extern_nounwind(&summaries);
        let extern_nounwind = (!ext_nw.is_empty()).then(|| Arc::new(ext_nw));
        let n = summaries.len();
        Self {
            exported_symbols: exported_symbols.iter().cloned().collect(),
            keep_external,
            summaries,
            symbol_owners,
            import_plans: vec![Vec::new(); n],
            extern_nounwind,
            remaining_modules: Arc::new(AtomicUsize::new(n.max(1))),
        }
    }

    /// Builds ThinLTO metadata together with deterministic per-CGU cross-CGU import plans
    /// for functions eligible for `AvailableExternally` inlining using the default budget
    /// for `opt_level`.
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
        Self::build_with_imports_budget(
            exported_symbols,
            summaries,
            get_mod,
            opt_level,
            ThinImportBudget::for_opt_level(opt_level),
        )
    }

    /// Builds ThinLTO metadata together with deterministic per-CGU cross-CGU import plans
    /// controlled by an explicit [`ThinImportBudget`].
    pub fn build_with_imports_budget<'a>(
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
        budget: ThinImportBudget,
    ) -> Self {
        let mut data = Self::build(exported_symbols, summaries);
        if !opt_level.is_optimized() || opt_level == OptLevel::MinSize || data.summaries.len() < 2 {
            return data;
        }
        let n = data.summaries.len();
        let mods: Vec<
            Option<(
                &'a Module,
                &'a FxHashSet<DataId>,
                &'a FxHashMap<FuncId, String>,
                &'a FxHashMap<DataId, String>,
            )>,
        > = (0..n).map(&get_mod).collect();
        let ext_nw = compute_global_extern_nounwind_fixed_point(
            &data.summaries,
            |idx| mods.get(idx).copied().flatten().map(|(ir, _, _, _)| ir),
            budget.max_nounwind_rounds,
        );
        data.extern_nounwind = (!ext_nw.is_empty()).then(|| Arc::new(ext_nw));

        let ThinImportBudget {
            max_always,
            max_hint,
            max_normal,
            max_single_caller_insts,
            max_funcs_per_cgu,
            max_insts_per_cgu,
            max_depth,
            prioritize_single_caller,
            ..
        } = budget;

        // Pre-index defined functions by name for every in-memory CGU so planning is O(1)/lookup.
        let mut func_indices: Vec<Option<HashMap<&'a str, usize>>> = Vec::with_capacity(n);
        for mod_opt in &mods {
            let map = mod_opt.map(|(ir, _, _, _)| {
                ir.functions
                    .iter()
                    .enumerate()
                    .map(|(fi, f)| (f.name.as_str(), fi))
                    .collect::<HashMap<_, _>>()
            });
            func_indices.push(map);
        }

        // For `Fat + cgu=1` (`prioritize_single_caller`), precompute per-symbol definition
        // multiplicity, cross-partition extern caller-partition counts, owner-local direct
        // callers, and conservatively pinned/address-taken symbols across all in-memory modules
        // so sole-caller cross-partition helpers import first and are deleted by post-early GC.
        let all_mods_in_memory = mods.iter().all(Option::is_some);
        let enable_single_caller = prioritize_single_caller && all_mods_in_memory;
        let mut def_counts: FxHashMap<&str, usize> = FxHashMap::default();
        let mut extern_caller_parts: FxHashMap<&str, usize> = FxHashMap::default();
        let mut pinned_syms: FxHashSet<String> = FxHashSet::default();
        let mut owner_local_called: FxHashSet<&'a str> = FxHashSet::default();
        let mut all_global_asm: Vec<&'a str> = Vec::new();
        if enable_single_caller {
            for exp in exported_symbols {
                for v in root_name_variants(exp) {
                    pinned_syms.insert(v.to_owned());
                }
            }
            for (p_idx, summary) in data.summaries.iter().enumerate() {
                for u in &summary.used_symbols {
                    for v in root_name_variants(u) {
                        pinned_syms.insert(v.to_owned());
                    }
                }
                let mut seen_defs: FxHashSet<&str> = FxHashSet::default();
                for sym in &summary.defined_funcs {
                    if seen_defs.insert(sym.as_str()) {
                        *def_counts.entry(sym.as_str()).or_insert(0) += 1;
                    }
                }
                let mut seen_exts: FxHashSet<&str> = FxHashSet::default();
                for ext_sym in &summary.extern_funcs {
                    if seen_exts.insert(ext_sym.as_str())
                        && data.symbol_owners.get(ext_sym).copied() != Some(p_idx)
                    {
                        *extern_caller_parts.entry(ext_sym.as_str()).or_insert(0) += 1;
                    }
                }
            }
            let mark_pinned_fid = |ir: &'a Module, fid: FuncId, pinned: &mut FxHashSet<String>| {
                let name = match ir.func_index.get(fid.index()).copied() {
                    Some(FuncEntry::Defined(fi)) => {
                        ir.functions.get(fi as usize).map(|f| f.name.as_str())
                    }
                    Some(FuncEntry::Extern(ei)) => {
                        ir.extern_funcs.get(ei as usize).map(|e| e.name.as_str())
                    }
                    None => None,
                };
                if let Some(name) = name {
                    for v in root_name_variants(name) {
                        pinned.insert(v.to_owned());
                    }
                }
            };
            for (mod_idx, mod_opt) in mods.iter().enumerate() {
                let Some((ir, _, _, _)) = *mod_opt else {
                    continue;
                };
                for asm in &ir.global_asm {
                    all_global_asm.push(asm.as_str());
                }
                for a in &ir.aliases {
                    for v in root_name_variants(&a.name) {
                        pinned_syms.insert(v.to_owned());
                    }
                    mark_pinned_fid(ir, a.target, &mut pinned_syms);
                }
                for d in &ir.data_objects {
                    for r in &d.relocs {
                        if let GlobalRef::Func(fid) = r.target {
                            mark_pinned_fid(ir, fid, &mut pinned_syms);
                        }
                    }
                }
                for f in &ir.functions {
                    if f.meta.pin_identity {
                        for v in root_name_variants(&f.name) {
                            pinned_syms.insert(v.to_owned());
                        }
                    }
                    if let Some(pers) = f.meta.personality {
                        mark_pinned_fid(ir, pers, &mut pinned_syms);
                    }
                    for bi in 0..f.blocks.len() {
                        for iid in f.block_insts(BlockId::from_usize(bi)) {
                            let inst = f.insts[iid.index()];
                            match inst.op {
                                Opcode::AddrOfGlobal
                                    if inst.ops_len == 1
                                        && inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) =>
                                {
                                    let raw = f.operand_pool[inst.ops_start as usize];
                                    mark_pinned_fid(ir, FuncId::new(raw), &mut pinned_syms);
                                }
                                Opcode::Call
                                | Opcode::IndirectCall
                                | Opcode::TailCall
                                | Opcode::Invoke => {
                                    if let Some(call) = f.aux_calls.get(inst.aux as usize)
                                        && let CallTarget::Direct(fid) = call.target
                                        && let Some(FuncEntry::Defined(tfi)) =
                                            ir.func_index.get(fid.index()).copied()
                                    {
                                        let target_name = ir.functions[tfi as usize].name.as_str();
                                        if data.symbol_owners.get(target_name).copied()
                                            == Some(mod_idx)
                                        {
                                            owner_local_called.insert(target_name);
                                        }
                                    }
                                }
                                Opcode::LandingPad | Opcode::CatchSwitch => {
                                    if let Some(EhAux::LandingPad {
                                        personality,
                                        clauses,
                                        ..
                                    }) = f.aux_eh.get(inst.aux as usize)
                                    {
                                        mark_pinned_fid(ir, *personality, &mut pinned_syms);
                                        for clause in clauses {
                                            match *clause {
                                                EhClause::Catch(GlobalRef::Func(fid)) => {
                                                    mark_pinned_fid(ir, fid, &mut pinned_syms);
                                                }
                                                EhClause::Filter(ref gs) => {
                                                    for &g in gs {
                                                        if let GlobalRef::Func(fid) = g {
                                                            mark_pinned_fid(
                                                                ir,
                                                                fid,
                                                                &mut pinned_syms,
                                                            );
                                                        }
                                                    }
                                                }
                                                _ => {}
                                            }
                                        }
                                    }
                                }
                                Opcode::InlineAsm => {
                                    if let Some(asm) = f.aux_asm.get(inst.aux as usize) {
                                        for op in &asm.operands {
                                            if let AsmOperandKind::Sym(GlobalRef::Func(fid)) = *op {
                                                mark_pinned_fid(ir, fid, &mut pinned_syms);
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }

        let mods_ref = &mods;
        let summaries_ref = &data.summaries;
        let symbol_owners_ref = &data.symbol_owners;
        let func_indices_ref = &func_indices;
        let def_counts_ref = &def_counts;
        let extern_caller_parts_ref = &extern_caller_parts;
        let pinned_syms_ref = &pinned_syms;
        let owner_local_called_ref = &owner_local_called;
        let all_global_asm_ref = &all_global_asm;

        let single_caller_tier = |sym_name: &str| -> u8 {
            if !enable_single_caller {
                return 0;
            }
            if def_counts_ref.get(sym_name).copied().unwrap_or(0) != 1 {
                return 0;
            }
            if extern_caller_parts_ref.get(sym_name).copied().unwrap_or(0) != 1 {
                return 0;
            }
            if root_name_variants(sym_name).any(|v| pinned_syms_ref.contains(v)) {
                return 0;
            }
            if !all_global_asm_ref.is_empty()
                && root_name_variants(sym_name)
                    .any(|v| !v.is_empty() && all_global_asm_ref.iter().any(|asm| asm.contains(v)))
            {
                return 0;
            }
            if owner_local_called_ref.contains(sym_name) {
                1
            } else {
                2
            }
        };

        let plan_one_dst = |dst_idx: usize| -> (Vec<(usize, String)>, Vec<String>) {
            // Count direct call sites in `dst_idx` so heavily called cross-CGU helpers
            // (e.g. `Vec::extend_from_slice`, `parse_whitespace`) are imported first.
            let mut call_counts: HashMap<String, usize> = HashMap::new();
            if let Some((dst_ir, _, _, _)) = mods_ref[dst_idx] {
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

            let mut initial: Vec<(u8, usize, bool, usize, String)> = Vec::new();
            for ext_sym in &summaries_ref[dst_idx].extern_funcs {
                if let Some(&owner) = symbol_owners_ref.get(ext_sym)
                    && owner != dst_idx
                {
                    let freq = call_counts.get(ext_sym).copied().unwrap_or(0);
                    let (always, hinted, eff_sz) = mods_ref[owner]
                        .and_then(|(sir, _, _, _)| {
                            let fi = func_indices_ref[owner]
                                .as_ref()?
                                .get(ext_sym.as_str())
                                .copied()?;
                            let sf = &sir.functions[fi];
                            Some((
                                sf.meta.always_inline,
                                sf.meta.always_inline || sf.meta.inline_hint,
                                count_import_insts(sf),
                            ))
                        })
                        .unwrap_or((false, false, usize::MAX));
                    // Priority tiers under `prioritize_single_caller`:
                    //   3 = `always_inline`
                    //   2 = sole cross-partition caller (1 def, 1 extern caller partition, no
                    //       owner-local direct caller, not exported/used/addr-taken/alias/global_asm)
                    //   1 = single extern caller partition (not pinned, has owner-local caller)
                    //   0 = multi-caller / exported / address-taken / duplicate def
                    let tier = if prioritize_single_caller && freq > 0 {
                        if always {
                            3
                        } else {
                            single_caller_tier(ext_sym)
                        }
                    } else {
                        0
                    };
                    initial.push((tier, freq, hinted, eff_sz, ext_sym.clone()));
                }
            }
            initial.sort_by(|a, b| {
                if prioritize_single_caller {
                    b.0.cmp(&a.0).then_with(|| {
                        if a.0 > 0 {
                            a.3.cmp(&b.3)
                                .then(b.1.cmp(&a.1))
                                .then(b.2.cmp(&a.2))
                                .then(a.4.cmp(&b.4))
                        } else {
                            b.1.cmp(&a.1)
                                .then(b.2.cmp(&a.2))
                                .then(a.3.cmp(&b.3))
                                .then(a.4.cmp(&b.4))
                        }
                    })
                } else {
                    b.1.cmp(&a.1)
                        .then(b.2.cmp(&a.2))
                        .then(a.3.cmp(&b.3))
                        .then(a.4.cmp(&b.4))
                }
            });

            let mut queue: VecDeque<(String, usize)> =
                initial.into_iter().map(|(_, _, _, _, s)| (s, 0)).collect();

            let mut visited: HashSet<String> = HashSet::new();
            let mut plan: Vec<(usize, String)> = Vec::new();
            let mut local_keeps: Vec<String> = Vec::new();
            let mut budget_insts = 0usize;

            while let Some((sym_name, depth)) = queue.pop_front() {
                if plan.len() >= max_funcs_per_cgu || budget_insts >= max_insts_per_cgu {
                    break;
                }
                if !visited.insert(sym_name.clone()) {
                    continue;
                }
                let Some(&owner_idx) = symbol_owners_ref.get(&sym_name) else {
                    continue;
                };
                if owner_idx == dst_idx {
                    continue;
                }
                let Some((src_ir, src_ext_data, src_fn_secs, src_data_secs)) = mods_ref[owner_idx]
                else {
                    continue;
                };
                let Some(fi) = func_indices_ref[owner_idx]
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
                let is_sole_caller = single_caller_tier(&sym_name) == 2;
                let limit = if func.meta.always_inline {
                    max_always
                } else if func.meta.inline_hint {
                    max_hint
                } else if is_sole_caller {
                    max_single_caller_insts.max(max_normal)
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

                local_keeps.push(sym_name.clone());
                local_keeps.extend(keep_syms);
                for callee in transitive_callees {
                    if let Some(&callee_owner) = symbol_owners_ref.get(&callee)
                        && callee_owner != dst_idx
                    {
                        queue.push_back((callee, depth + 1));
                    }
                }
                budget_insts += live_insts + helper_insts;
                plan.push((owner_idx, sym_name));
            }

            (plan, local_keeps)
        };

        if n >= 4 {
            let workers = std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1)
                .min(16)
                .min(n)
                .max(1);
            let next_idx = AtomicUsize::new(0);
            let batches: Vec<Vec<(usize, Vec<(usize, String)>, Vec<String>)>> =
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(workers.saturating_sub(1));
                    for _ in 0..workers.saturating_sub(1) {
                        handles.push(scope.spawn(|| {
                            let mut local = Vec::new();
                            loop {
                                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                                if idx >= n {
                                    break;
                                }
                                let (plan, keeps) = plan_one_dst(idx);
                                local.push((idx, plan, keeps));
                            }
                            local
                        }));
                    }
                    let mut local = Vec::new();
                    loop {
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= n {
                            break;
                        }
                        let (plan, keeps) = plan_one_dst(idx);
                        local.push((idx, plan, keeps));
                    }
                    let mut out = Vec::with_capacity(workers);
                    out.push(local);
                    for h in handles {
                        out.push(h.join().expect("ThinLTO import planning worker panicked"));
                    }
                    out
                });
            let mut ordered: Vec<Option<(Vec<(usize, String)>, Vec<String>)>> =
                (0..n).map(|_| None).collect();
            for batch in batches {
                for (idx, plan, keeps) in batch {
                    ordered[idx] = Some((plan, keeps));
                }
            }
            for (dst_idx, entry) in ordered.into_iter().enumerate() {
                if let Some((plan, keeps)) = entry {
                    data.import_plans[dst_idx] = plan;
                    data.keep_external.extend(keeps);
                }
            }
        } else {
            for dst_idx in 0..n {
                let (plan, keeps) = plan_one_dst(dst_idx);
                data.import_plans[dst_idx] = plan;
                data.keep_external.extend(keeps);
            }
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

#[inline]
fn is_rust_mangled(name: &str) -> bool {
    name.starts_with("_R") || name.starts_with("_ZN")
}

#[inline]
fn is_rust_or_promoted_mangled(name: &str) -> bool {
    is_rust_mangled(name)
        || name.starts_with("__wz_sfn_")
        || name.starts_with("__wzdedup_")
        || name.starts_with(THIN_CLONED_FN_PREFIX)
}

#[inline]
fn mask_int_bits(v: u128, bits: u8) -> u128 {
    if bits >= 128 {
        v
    } else {
        v & ((1u128 << bits) - 1)
    }
}

struct DedupEncoder {
    buf: Vec<u8>,
}

impl DedupEncoder {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(256),
        }
    }

    #[inline]
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    fn bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    #[inline]
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u128(&mut self, v: u128) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn str(&mut self, s: &str) {
        self.u32(s.len() as u32);
        self.buf.extend_from_slice(s.as_bytes());
    }

    fn bytes(&mut self, b: &[u8]) {
        self.u32(b.len() as u32);
        self.buf.extend_from_slice(b);
    }

    fn visibility(&mut self, vis: Visibility) {
        let tag = match vis {
            Visibility::Default => 0u8,
            Visibility::Hidden => 1,
            Visibility::Protected => 2,
        };
        self.u8(tag);
    }

    fn calling_conv(&mut self, cc: CallingConv) {
        let tag = match cc {
            CallingConv::C => 0u8,
            CallingConv::Rust => 1,
            CallingConv::SysV64 => 2,
            CallingConv::Win64 => 3,
            CallingConv::Aapcs64 => 4,
            CallingConv::AppleAapcs64 => 5,
            CallingConv::Fast => 6,
            CallingConv::Tail => 7,
            CallingConv::Cold => 8,
            CallingConv::PreserveMost => 9,
            CallingConv::PreserveAll => 10,
            CallingConv::Naked => 11,
        };
        self.u8(tag);
    }

    fn cpu_features(&mut self, feat: CpuFeatures) {
        match feat {
            CpuFeatures::AArch64(a) => {
                self.u8(0);
                self.bool(a.neon);
                self.bool(a.dotprod);
                self.bool(a.lse);
                self.bool(a.fp16);
                self.bool(a.crc);
                self.bool(a.sha2);
                self.bool(a.rcpc);
            }
            CpuFeatures::X86_64(x) => {
                self.u8(1);
                self.bool(x.sse3);
                self.bool(x.ssse3);
                self.bool(x.sse41);
                self.bool(x.sse42);
                self.bool(x.popcnt);
                self.bool(x.bmi1);
                self.bool(x.bmi2);
                self.bool(x.lzcnt);
                self.bool(x.f16c);
                self.bool(x.avx);
                self.bool(x.avx2);
                self.bool(x.fma);
                self.bool(x.avx512f);
                self.bool(x.avx512bw);
                self.bool(x.avx512dq);
                self.bool(x.avx512vl);
                self.bool(x.avx512vbmi);
                self.bool(x.avx512vpopcntdq);
                self.bool(x.xsave_xgetbv);
            }
        }
    }

    fn abi_ext(&mut self, ext: AbiExt) {
        let tag = match ext {
            AbiExt::None => 0u8,
            AbiExt::Zext => 1,
            AbiExt::Sext => 2,
        };
        self.u8(tag);
    }

    fn signature(&mut self, sig: &Signature) {
        self.calling_conv(sig.calling_conv);
        self.bool(sig.variadic);
        self.u32(sig.params.len() as u32);
        for &ty in &sig.params {
            self.u16(ty.raw());
        }
        self.u32(sig.returns.len() as u32);
        for &ty in &sig.returns {
            self.u16(ty.raw());
        }
        self.u32(sig.param_attrs.len() as u32);
        for pa in &sig.param_attrs {
            self.abi_ext(pa.ext);
            match pa.kind {
                ParamKind::Plain => self.u8(0),
                ParamKind::SRet => self.u8(1),
                ParamKind::ByVal { size, align } => {
                    self.u8(2);
                    self.u32(size);
                    self.u32(align);
                }
            }
        }
        self.u32(sig.ret_attrs.len() as u32);
        for ra in &sig.ret_attrs {
            self.abi_ext(ra.ext);
        }
    }
}

struct DedupGlobalContext<'set, 's> {
    local_func_names: &'set FxHashSet<&'s str>,
    local_data_names: &'set FxHashSet<&'s str>,
}

const DEDUP_TAG_SELF_FUNC: u8 = 0xF0;
const DEDUP_TAG_GLOBAL_FUNC: u8 = 0xF1;
const DEDUP_TAG_INDIRECT_CALL: u8 = 0xF2;
const DEDUP_TAG_GLOBAL_DATA: u8 = 0xD1;
const DEDUP_TAG_LOCAL_RODATA: u8 = 0xD2;

fn compute_block_order(func: &Function) -> Vec<BlockId> {
    let n = func.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let mut stack: Vec<(usize, Vec<BlockId>, usize)> = Vec::new();

    let push_succs = |f: &Function, bb_idx: usize| -> Vec<BlockId> {
        let last = f.blocks[bb_idx].last_inst;
        if last.is_invalid() || last.index() >= f.insts.len() {
            return Vec::new();
        }
        let mut succs = Vec::new();
        f.for_each_terminator_succ(&f.insts[last.index()], |target| {
            if target.is_valid() && target.index() < f.blocks.len() {
                succs.push(target);
            }
        });
        succs
    };

    visited[0] = true;
    stack.push((0, push_succs(func, 0), 0));
    while let Some((node, succs, next_edge)) = stack.last_mut() {
        if *next_edge < succs.len() {
            let target = succs[*next_edge].index();
            *next_edge += 1;
            if !visited[target] {
                visited[target] = true;
                let t_succs = push_succs(func, target);
                stack.push((target, t_succs, 0));
            }
        } else {
            postorder.push(BlockId::from_usize(*node));
            stack.pop();
        }
    }
    postorder.reverse();
    // Append any unreachable blocks in deterministic index order so every block is compared.
    if postorder.len() < n {
        for (bi, &seen) in visited.iter().enumerate() {
            if !seen {
                postorder.push(BlockId::from_usize(bi));
            }
        }
    }
    postorder
}

fn encode_dedup_func_ref(
    m: &LtoInputModule,
    self_fid: FuncId,
    fid: FuncId,
    ctx: &DedupGlobalContext<'_, '_>,
    allow_self: bool,
    enc: &mut DedupEncoder,
) -> Option<()> {
    if allow_self && fid == self_fid {
        enc.u8(DEDUP_TAG_SELF_FUNC);
        return Some(());
    }
    let entry = m.ir.func_index.get(fid.index()).copied()?;
    match entry {
        FuncEntry::Defined(cfi) => {
            let callee = m.ir.functions.get(cfi as usize)?;
            // Refuse to deduplicate across non-self local helper references: each module
            // could bind that name to a different private definition (and `m_dup` cannot
            // link to `m_can`'s internal helper).
            if is_local_linkage(callee.meta.linkage)
                || ctx.local_func_names.contains(callee.name.as_str())
            {
                return None;
            }
            enc.u8(DEDUP_TAG_GLOBAL_FUNC);
            enc.str(&callee.name);
            Some(())
        }
        FuncEntry::Extern(ei) => {
            let ext = m.ir.extern_funcs.get(ei as usize)?;
            if ctx.local_func_names.contains(ext.name.as_str()) {
                return None;
            }
            enc.u8(DEDUP_TAG_GLOBAL_FUNC);
            enc.str(&ext.name);
            Some(())
        }
    }
}

const DEDUP_MAX_RODATA_DEPTH: usize = 4;

fn is_safe_anon_rodata_name(name: &str) -> bool {
    name.starts_with("__wz_str_")
        || name.starts_with("__wz_rodata_")
        || name.starts_with("__wz_lut_")
        || name.starts_with("__wz_typeid_")
        || name.starts_with("__wz_vtable_")
        || name.starts_with("__wz_thin_ro_")
        || name.starts_with("__wz_sro_")
        || name.starts_with("__wz_shrod_")
}

fn is_unnamed_dedup_rodata_name(name: &str) -> bool {
    is_safe_anon_rodata_name(name) || name.starts_with("anon.") || name.starts_with(".L")
}

struct DedupRefEnv<'env, 's> {
    m: &'env LtoInputModule,
    self_fid: FuncId,
    alias_links: &'env FxHashMap<DataId, Linkage>,
    used_set: &'env FxHashSet<&'s str>,
    ctx: &'env DedupGlobalContext<'env, 's>,
    post_opt_mode: bool,
}

fn encode_dedup_data_ref(
    did: DataId,
    env: &DedupRefEnv<'_, '_>,
    depth: usize,
    visiting: &mut Vec<DataId>,
    enc: &mut DedupEncoder,
) -> Option<()> {
    let data = env.m.ir.data_objects.get(did.index())?;
    let is_alias = env.alias_links.contains_key(&did);
    let is_ext = (env.m.meta.extern_data.contains(&did) && !is_alias)
        || data.linkage == Linkage::AvailableExternally;
    if is_ext {
        if env.ctx.local_data_names.contains(data.name.as_str()) {
            return None;
        }
        enc.u8(DEDUP_TAG_GLOBAL_DATA);
        enc.str(&data.name);
        return Some(());
    }
    let eff_link = env.alias_links.get(&did).copied().unwrap_or(data.linkage);
    if is_local_linkage(eff_link) {
        // Allow local data references for immutable `.rodata` constants matched by exact
        // alignment, byte payload, and recursively canonicalized `DataReloc` targets
        // (e.g. `&'static core::panic::Location` pointing at a filename string literal).
        if is_alias
            || data.section != DataSection::Rodata
            || data.writable
            || env.m.meta.data_link_sections.contains_key(&did)
            || env.used_set.contains(data.name.as_str())
            || (env.post_opt_mode && !is_unnamed_dedup_rodata_name(&data.name))
        {
            return None;
        }
        if !data.relocs.is_empty() {
            if data.bytes.is_empty() || depth >= DEDUP_MAX_RODATA_DEPTH || visiting.contains(&did) {
                return None;
            }
            enc.u8(DEDUP_TAG_LOCAL_RODATA);
            enc.u32(data.align);
            enc.bytes(&data.bytes);
            let mut order: Vec<usize> = (0..data.relocs.len()).collect();
            order.sort_by_key(|&i| {
                let r = &data.relocs[i];
                (r.offset, r.kind as u8, r.addend)
            });
            enc.u32(order.len() as u32);
            visiting.push(did);
            for i in order {
                let r = &data.relocs[i];
                enc.u32(r.offset);
                enc.u8(r.kind as u8);
                enc.u128(r.addend as u128);
                if encode_dedup_global_ref_inner(r.target, env, depth + 1, visiting, enc).is_none()
                {
                    visiting.pop();
                    return None;
                }
            }
            visiting.pop();
            return Some(());
        }
        enc.u8(DEDUP_TAG_LOCAL_RODATA);
        enc.u32(data.align);
        enc.bytes(&data.bytes);
        enc.u32(0);
        Some(())
    } else {
        if env.ctx.local_data_names.contains(data.name.as_str()) {
            return None;
        }
        enc.u8(DEDUP_TAG_GLOBAL_DATA);
        enc.str(&data.name);
        Some(())
    }
}

fn encode_dedup_global_ref_inner(
    gref: GlobalRef,
    env: &DedupRefEnv<'_, '_>,
    depth: usize,
    visiting: &mut Vec<DataId>,
    enc: &mut DedupEncoder,
) -> Option<()> {
    match gref {
        GlobalRef::Func(fid) => {
            enc.u8(0);
            encode_dedup_func_ref(env.m, env.self_fid, fid, env.ctx, false, enc)
        }
        GlobalRef::Data(did) => {
            enc.u8(1);
            encode_dedup_data_ref(did, env, depth, visiting, enc)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_dedup_global_ref<'env, 's>(
    m: &'env LtoInputModule,
    self_fid: FuncId,
    gref: GlobalRef,
    alias_links: &'env FxHashMap<DataId, Linkage>,
    used_set: &'env FxHashSet<&'s str>,
    ctx: &'env DedupGlobalContext<'env, 's>,
    post_opt_mode: bool,
    enc: &mut DedupEncoder,
) -> Option<()> {
    let env = DedupRefEnv {
        m,
        self_fid,
        alias_links,
        used_set,
        ctx,
        post_opt_mode,
    };
    let mut visiting = Vec::new();
    encode_dedup_global_ref_inner(gref, &env, 0, &mut visiting, enc)
}

fn canonicalize_func_for_dedup<'a, 's>(
    m: &'a LtoInputModule,
    func: &'a Function,
    alias_links: &'a FxHashMap<DataId, Linkage>,
    used_set: &'a FxHashSet<&'s str>,
    ctx: &'a DedupGlobalContext<'a, 's>,
    post_opt_mode: bool,
) -> Option<Vec<u8>> {
    let mut enc = DedupEncoder::new();

    // 1. Exact signature, metadata (ignoring only `linkage` and positive inline hints),
    //    alignment, param deref, param flags.
    enc.signature(&func.sig);
    enc.calling_conv(func.meta.calling_conv);
    enc.cpu_features(func.meta.target_features);
    enc.bool(func.meta.no_inline);
    enc.visibility(func.meta.visibility);
    enc.bool(func.meta.address_significant);
    match func.meta.personality {
        None => enc.u8(0),
        Some(pers) => {
            enc.u8(1);
            encode_dedup_func_ref(m, func.id, pers, ctx, false, &mut enc)?;
        }
    }
    enc.u32(m.meta.fn_aligns.get(&func.id).copied().unwrap_or(0));
    enc.u32(func.param_deref.len() as u32);
    for &(pi, bytes, align) in &func.param_deref {
        enc.u32(pi);
        enc.u32(bytes);
        enc.u32(align);
    }
    enc.u32(func.params.len() as u32);
    for &p in &func.params {
        enc.u16(func.value_meta(p).map_or(0, |vm| vm.flags.raw()));
    }

    // 2. Deterministic RPO (+ unreachable tail) block, SSA value, and instruction numbering.
    let order = compute_block_order(func);
    let mut canon_bb: Vec<Option<u32>> = vec![None; func.blocks.len()];
    for (idx, &bb) in order.iter().enumerate() {
        canon_bb[bb.index()] = Some(idx as u32);
    }

    let mut canon_val: Vec<u32> = vec![u32::MAX; func.values.len()];
    let mut next_val: u32 = 0;
    for &p in &func.params {
        if p.is_valid() && p.index() < canon_val.len() {
            canon_val[p.index()] = next_val;
            next_val += 1;
        }
    }
    let mut canon_inst: Vec<u32> = vec![u32::MAX; func.insts.len()];
    let mut next_inst: u32 = 0;
    for &bb in &order {
        for iid in func.block_insts(bb) {
            if iid.index() < canon_inst.len() {
                canon_inst[iid.index()] = next_inst;
                next_inst += 1;
            }
            let res = func.insts[iid.index()].result;
            if res.is_valid() && res.index() < canon_val.len() {
                canon_val[res.index()] = next_val;
                next_val += 1;
            }
        }
    }

    let mut slot_remap: Vec<u32> = vec![u32::MAX; func.slots.len()];
    let mut canon_slots: Vec<(u32, u32, bool)> = Vec::new();
    let mut intern_slot = |raw_slot: u32| -> Option<u32> {
        let idx = raw_slot as usize;
        if idx >= slot_remap.len() {
            return None;
        }
        if slot_remap[idx] == u32::MAX {
            let cid = canon_slots.len() as u32;
            slot_remap[idx] = cid;
            let s = &func.slots[idx];
            canon_slots.push((s.size, s.align, s.addr_taken));
        }
        Some(slot_remap[idx])
    };

    let map_val = |raw: u32| -> u32 {
        let vid = ValueId::new(raw);
        if vid.is_valid() && vid.index() < canon_val.len() {
            canon_val[vid.index()]
        } else {
            u32::MAX
        }
    };
    let map_bb = |raw: u32| -> Option<u32> {
        let bb = BlockId::new(raw);
        canon_bb.get(bb.index()).copied().flatten()
    };

    // Canonicalize only semantic `RegionKind::EhScope` regions so non-semantic
    // `Loop`/`Cold` regions never block cross-partition function deduplication.
    let mut eh_entries: Vec<(u32, bool, usize)> = Vec::new();
    for (ri, reg) in func.regions.iter().enumerate() {
        if let RegionKind::EhScope {
            pad_inst,
            is_funclet,
        } = reg.kind
        {
            let ci = canon_inst.get(pad_inst.index()).copied().unwrap_or(u32::MAX);
            if ci == u32::MAX {
                return None;
            }
            eh_entries.push((ci, is_funclet, ri));
        }
    }
    eh_entries.sort_unstable();
    let mut eh_region_map: Vec<u32> = vec![u32::MAX; func.regions.len()];
    for (new_idx, &(_, _, orig_ri)) in eh_entries.iter().enumerate() {
        eh_region_map[orig_ri] = new_idx as u32;
    }
    let map_eh_region = |mut rid: wz_ir::RegionId| -> u32 {
        let mut steps = 0usize;
        let max_steps = func.regions.len();
        while rid.is_valid() && rid.index() < func.regions.len() && steps < max_steps {
            let mapped = eh_region_map[rid.index()];
            if mapped != u32::MAX {
                return mapped;
            }
            rid = func.regions[rid.index()].parent;
            steps += 1;
        }
        u32::MAX
    };

    // 3. Emit exact slot count, blocks, flags, and instruction sequences.
    enc.u32(func.slots.len() as u32);
    enc.u32(order.len() as u32);
    for &bb in &order {
        let blk = &func.blocks[bb.index()];
        enc.u32(map_eh_region(blk.region));

        let insts: Vec<_> = func.block_insts(bb).collect();
        enc.u32(insts.len() as u32);
        for iid in insts {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            enc.u16(inst.op as u16);
            enc.u16(inst.flags.raw());

            let res_ty = if inst.result.is_valid() {
                let ty = func.value_type(inst.result)?;
                let rflags = func.value_meta(inst.result).map_or(0, |vm| vm.flags.raw());
                enc.u16(ty.raw());
                enc.u16(rflags);
                Some(ty)
            } else {
                enc.u16(TypeId::VOID.raw());
                enc.u16(0);
                None
            };

            match inst.op {
                Opcode::ConstInt => {
                    let bits = res_ty.and_then(TypeId::int_bits).unwrap_or(128);
                    let c = match func.aux_consts.get(inst.ops_start as usize)? {
                        ConstData::Int(v) => mask_int_bits(*v, bits),
                        _ => return None,
                    };
                    enc.u128(c);
                }
                Opcode::ConstFloat => {
                    let c = match func.aux_consts.get(inst.ops_start as usize)? {
                        ConstData::Float(v) => *v,
                        _ => return None,
                    };
                    enc.u128(c);
                }
                Opcode::ConstVec => match func.aux_consts.get(inst.ops_start as usize)? {
                    ConstData::Vec { bytes, len } => {
                        let n = (*len as usize).min(64);
                        enc.bytes(&bytes[..n]);
                    }
                    _ => return None,
                },
                Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::Unreachable => {}
                Opcode::Trap | Opcode::Fence => {
                    enc.u16(inst.aux);
                }
                Opcode::Phi => {
                    let raw_incs = func.phi_incomings(&inst);
                    let mut incs: Vec<(u32, u32)> = Vec::with_capacity(raw_incs.len());
                    for (pred, val) in raw_incs {
                        let cpred = canon_bb.get(pred.index()).copied().flatten()?;
                        incs.push((cpred, map_val(val.raw())));
                    }
                    incs.sort_unstable();
                    enc.u32(incs.len() as u32);
                    for (cp, cv) in incs {
                        enc.u32(cp);
                        enc.u32(cv);
                    }
                }
                Opcode::Jump => {
                    enc.u32(map_bb(*ops.first()?)?);
                }
                Opcode::Branch => {
                    enc.u32(map_val(*ops.first()?));
                    enc.u32(map_bb(*ops.get(1)?)?);
                    enc.u32(map_bb(*ops.get(2)?)?);
                }
                Opcode::Switch => {
                    enc.u32(map_val(*ops.first()?));
                    enc.u32(map_bb(*ops.get(1)?)?);
                    let sw = func.aux_switches.get(inst.aux as usize)?;
                    let mut sorted_cases: Vec<(u128, u32)> = Vec::with_capacity(sw.cases.len());
                    for &(k, tgt) in &sw.cases {
                        sorted_cases.push((k, map_bb(tgt.raw())?));
                    }
                    sorted_cases.sort_unstable_by_key(|&(k, _)| k);
                    enc.u32(sorted_cases.len() as u32);
                    for (k, ctgt) in sorted_cases {
                        enc.u128(k);
                        enc.u32(ctgt);
                    }
                }
                Opcode::Call | Opcode::TailCall | Opcode::IndirectCall | Opcode::Invoke => {
                    let cd = func.aux_calls.get(inst.aux as usize)?;
                    match &cd.target {
                        CallTarget::Direct(callee) => {
                            let allow_self = matches!(
                                inst.op,
                                Opcode::Call | Opcode::TailCall | Opcode::Invoke
                            );
                            encode_dedup_func_ref(m, func.id, *callee, ctx, allow_self, &mut enc)?;
                        }
                        CallTarget::Indirect(sig) => {
                            enc.u8(DEDUP_TAG_INDIRECT_CALL);
                            enc.signature(sig);
                        }
                    }
                    match cd.fixed_arg_count {
                        None => enc.u8(0),
                        Some(n) => {
                            enc.u8(1);
                            enc.u16(n);
                        }
                    }
                    match cd.funclet {
                        None => enc.u8(0),
                        Some(tok) => {
                            enc.u8(1);
                            enc.u32(map_val(tok.raw()));
                        }
                    }
                    if inst.op == Opcode::Invoke {
                        enc.u32(map_bb(*ops.first()?)?);
                        enc.u32(map_bb(*ops.get(1)?)?);
                        let args = ops.get(2..)?;
                        enc.u32(args.len() as u32);
                        for &w in args {
                            enc.u32(map_val(w));
                        }
                    } else {
                        enc.u32(ops.len() as u32);
                        for &w in ops {
                            enc.u32(map_val(w));
                        }
                    }
                }
                Opcode::LandingPad => match func.aux_eh.get(inst.aux as usize)? {
                    EhAux::LandingPad {
                        personality,
                        is_cleanup,
                        clauses,
                    } => {
                        encode_dedup_func_ref(m, func.id, *personality, ctx, false, &mut enc)?;
                        enc.bool(*is_cleanup);
                        enc.u32(clauses.len() as u32);
                        for clause in clauses {
                            match clause {
                                EhClause::Catch(gref) => {
                                    enc.u8(0);
                                    encode_dedup_global_ref(
                                        m,
                                        func.id,
                                        *gref,
                                        alias_links,
                                        used_set,
                                        ctx,
                                        post_opt_mode,
                                        &mut enc,
                                    )?;
                                }
                                EhClause::CatchAll => enc.u8(1),
                                EhClause::Filter(grefs) => {
                                    enc.u8(2);
                                    enc.u32(grefs.len() as u32);
                                    for &gref in grefs {
                                        encode_dedup_global_ref(
                                            m,
                                            func.id,
                                            gref,
                                            alias_links,
                                            used_set,
                                            ctx,
                                            post_opt_mode,
                                            &mut enc,
                                        )?;
                                    }
                                }
                            }
                        }
                    }
                    _ => return None,
                },
                Opcode::CatchSwitch => match func.aux_eh.get(inst.aux as usize)? {
                    EhAux::CatchSwitch {
                        parent_pad,
                        handlers,
                        unwind_dest,
                    } => {
                        match parent_pad {
                            None => enc.u8(0),
                            Some(p) => {
                                enc.u8(1);
                                enc.u32(map_val(p.raw()));
                            }
                        }
                        enc.u32(handlers.len() as u32);
                        for &h in handlers {
                            enc.u32(map_bb(h.raw())?);
                        }
                        match unwind_dest {
                            None => enc.u8(0),
                            Some(u) => {
                                enc.u8(1);
                                enc.u32(map_bb(u.raw())?);
                            }
                        }
                    }
                    _ => return None,
                },
                Opcode::CatchRet => {
                    enc.u32(map_val(*ops.first()?));
                    enc.u32(map_bb(*ops.get(1)?)?);
                }
                Opcode::CleanupRet => {
                    enc.u32(map_val(*ops.first()?));
                    if inst.flags.contains(InstFlags::HAS_UNWIND_DEST) {
                        enc.u32(map_bb(*ops.get(1)?)?);
                    }
                }
                Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                    let cs = intern_slot(*ops.first()?)?;
                    enc.u32(cs);
                }
                Opcode::AddrOfGlobal => {
                    let raw = *ops.first()?;
                    let gref = if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                        GlobalRef::Func(FuncId::new(raw))
                    } else {
                        GlobalRef::Data(DataId::new(raw))
                    };
                    encode_dedup_global_ref(
                        m,
                        func.id,
                        gref,
                        alias_links,
                        used_set,
                        ctx,
                        post_opt_mode,
                        &mut enc,
                    )?;
                }
                Opcode::Load | Opcode::AtomicLoad => {
                    enc.u16(inst.aux);
                    enc.u32(map_val(*ops.first()?));
                    enc.u32(ops.get(1).copied().unwrap_or(0));
                }
                Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
                    enc.u16(inst.aux);
                    enc.u32(map_val(*ops.first()?));
                    enc.u32(map_val(*ops.get(1)?));
                    enc.u32(ops.get(2).copied().unwrap_or(0));
                }
                Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicCmpXchg
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore => {
                    enc.u16(inst.aux);
                    enc.u32(map_val(*ops.first()?));
                    enc.u32(map_val(*ops.get(1)?));
                    enc.u32(map_val(*ops.get(2)?));
                    enc.u32(ops.get(3).copied().unwrap_or(0));
                }
                Opcode::VecShuffle => {
                    enc.u32(map_val(*ops.first()?));
                    enc.u32(map_val(*ops.get(1)?));
                    let shuf = func.aux_shuffles.get(inst.aux as usize)?;
                    enc.bytes(shuf.as_slice());
                }
                Opcode::InlineAsm => {
                    let asm = func.aux_asm.get(inst.aux as usize)?;
                    enc.str(&asm.template);
                    enc.bool(asm.options.pure_asm);
                    enc.bool(asm.options.nomem);
                    enc.bool(asm.options.readonly);
                    enc.bool(asm.options.preserves_flags);
                    enc.bool(asm.options.noreturn);
                    enc.bool(asm.options.nostack);
                    enc.bool(asm.options.att_syntax);
                    enc.bool(asm.options.may_unwind);
                    enc.u32(asm.clobbers.len() as u32);
                    for cl in &asm.clobbers {
                        enc.str(cl);
                    }
                    enc.u32(asm.operands.len() as u32);
                    for op in &asm.operands {
                        match op {
                            AsmOperandKind::In { constraint, value } => {
                                enc.u8(0);
                                enc.str(constraint);
                                enc.u32(map_val(value.raw()));
                            }
                            AsmOperandKind::Out { constraint, ty } => {
                                enc.u8(1);
                                enc.str(constraint);
                                enc.u16(ty.raw());
                            }
                            AsmOperandKind::InOut {
                                constraint,
                                in_value,
                                out_ty,
                            } => {
                                enc.u8(2);
                                enc.str(constraint);
                                enc.u32(map_val(in_value.raw()));
                                enc.u16(out_ty.raw());
                            }
                            AsmOperandKind::LateOut { constraint, ty } => {
                                enc.u8(3);
                                enc.str(constraint);
                                enc.u16(ty.raw());
                            }
                            AsmOperandKind::InLateOut {
                                constraint,
                                in_value,
                                out_ty,
                            } => {
                                enc.u8(4);
                                enc.str(constraint);
                                enc.u32(map_val(in_value.raw()));
                                enc.u16(out_ty.raw());
                            }
                            AsmOperandKind::Sym(gref) => {
                                enc.u8(5);
                                encode_dedup_global_ref(
                                    m,
                                    func.id,
                                    *gref,
                                    alias_links,
                                    used_set,
                                    ctx,
                                    post_opt_mode,
                                    &mut enc,
                                )?;
                            }
                            AsmOperandKind::Const(c) => {
                                enc.u8(6);
                                enc.u128(*c as u128);
                            }
                        }
                    }
                }
                _ => {
                    enc.u16(inst.aux);
                    enc.u32(ops.len() as u32);
                    for &w in ops {
                        enc.u32(map_val(w));
                    }
                }
            }
        }
    }

    // 4. Canonical stack-slot descriptors in first-encounter order.
    enc.u32(canon_slots.len() as u32);
    for (size, align, addr_taken) in canon_slots {
        enc.u32(size);
        enc.u32(align);
        enc.bool(addr_taken);
    }

    // 5. Semantic EH-scope regions only (`Loop`/`Cold` regions, `branch_weights`, and
    //    `value_ranges` are excluded so identical bodies dedup cleanly; winners clear
    //    `value_ranges` and propagate non-cold status).
    enc.u32(eh_entries.len() as u32);
    for &(ci, is_funclet, orig_ri) in &eh_entries {
        enc.u32(map_eh_region(func.regions[orig_ri].parent));
        enc.u32(ci);
        enc.bool(is_funclet);
    }

    Some(enc.buf)
}

/// Strips a trailing `__wzm<digits>_f<digits>(_<digits>)?` suffix appended by
/// `disambiguate_internal_symbols` so post-optimization deduplication recognizes
/// copies of the same original Rust symbol across modules.
fn strip_wzm_suffix(name: &str) -> &str {
    let Some((prefix, rest)) = name.rsplit_once("__wzm") else {
        return name;
    };
    let mut parts = rest.split('_');
    let (Some(m_part), Some(f_part)) = (parts.next(), parts.next()) else {
        return name;
    };
    let ok_m = !m_part.is_empty() && m_part.bytes().all(|b| b.is_ascii_digit());
    let ok_f = f_part
        .strip_prefix('f')
        .is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()));
    let ok_tail = match (parts.next(), parts.next()) {
        (None, None) => true,
        (Some(n_part), None) => !n_part.is_empty() && n_part.bytes().all(|b| b.is_ascii_digit()),
        _ => false,
    };
    if ok_m && ok_f && ok_tail {
        prefix
    } else {
        name
    }
}

#[derive(Hash, PartialEq, Eq)]
enum DedupGroupKey<'a> {
    ByName(&'a str),
    PostOpt {
        params: &'a [TypeId],
        returns: &'a [TypeId],
        variadic: bool,
        calling_conv: CallingConv,
        num_blocks: usize,
        num_slots: usize,
        addr_sig_base: Option<&'a str>,
    },
}

/// Collects the global set of function symbol names whose address is taken or whose
/// identity is pinned anywhere across `mods`, plus `external_roots` and `used_symbols`.
fn collect_pinned_func_names<'a>(
    mods: impl IntoIterator<Item = (&'a Module, &'a WzModuleMeta)>,
    external_roots: &FxHashSet<String>,
) -> FxHashSet<String> {
    let mut pinned: FxHashSet<String> = FxHashSet::default();
    for root in external_roots {
        pinned.insert(root.clone());
        for var in root_name_variants(root) {
            pinned.insert(var.to_owned());
        }
    }

    let pin_fid = |ir: &Module, fid: FuncId, pinned: &mut FxHashSet<String>| {
        match ir.func_index.get(fid.index()).copied() {
            Some(FuncEntry::Defined(fi)) => {
                if let Some(f) = ir.functions.get(fi as usize) {
                    pinned.insert(f.name.clone());
                }
            }
            Some(FuncEntry::Extern(ei)) => {
                if let Some(ext) = ir.extern_funcs.get(ei as usize) {
                    pinned.insert(ext.name.clone());
                }
            }
            None => {}
        }
    };

    let mods: Vec<(&'a Module, &'a WzModuleMeta)> = mods.into_iter().collect();
    let all_global_asm: Vec<&str> = mods
        .iter()
        .flat_map(|(ir, _)| ir.global_asm.iter().map(String::as_str))
        .collect();

    for &(ir, meta) in &mods {
        for u in &meta.used_symbols {
            pinned.insert(u.clone());
            for var in root_name_variants(u) {
                pinned.insert(var.to_owned());
            }
        }
        for &fid in meta.fn_link_sections.keys() {
            pin_fid(ir, fid, &mut pinned);
        }
        for d in &ir.data_objects {
            if d.name.starts_with("__wz_vtable_")
                && is_local_linkage(d.linkage)
                && d.section == DataSection::Rodata
                && !d.writable
            {
                continue;
            }
            for r in &d.relocs {
                if let GlobalRef::Func(fid) = r.target {
                    pin_fid(ir, fid, &mut pinned);
                }
            }
        }
        for a in &ir.aliases {
            pinned.insert(a.name.clone());
            pin_fid(ir, a.target, &mut pinned);
        }
        for f in &ir.functions {
            if f.meta.pin_identity || !is_rust_or_promoted_mangled(&f.name) {
                pinned.insert(f.name.clone());
            }
            if let Some(pers) = f.meta.personality {
                pin_fid(ir, pers, &mut pinned);
            }
            if !all_global_asm.is_empty()
                && all_global_asm.iter().any(|asm| asm.contains(f.name.as_str()))
            {
                pinned.insert(f.name.clone());
            }
            for bi in 0..f.blocks.len() {
                for iid in f.block_insts(BlockId::from_usize(bi)) {
                    let inst = f.insts[iid.index()];
                    match inst.op {
                        Opcode::AddrOfGlobal
                            if inst.ops_len == 1
                                && inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) =>
                        {
                            let raw = f.operand_pool[inst.ops_start as usize];
                            pin_fid(ir, FuncId::new(raw), &mut pinned);
                        }
                        Opcode::LandingPad | Opcode::CatchSwitch => {
                            if let Some(EhAux::LandingPad {
                                personality,
                                clauses,
                                ..
                            }) = f.aux_eh.get(inst.aux as usize)
                            {
                                pin_fid(ir, *personality, &mut pinned);
                                for clause in clauses {
                                    match *clause {
                                        EhClause::Catch(GlobalRef::Func(fid)) => {
                                            pin_fid(ir, fid, &mut pinned);
                                        }
                                        EhClause::Filter(ref gs) => {
                                            for &g in gs {
                                                if let GlobalRef::Func(fid) = g {
                                                    pin_fid(ir, fid, &mut pinned);
                                                }
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        Opcode::InlineAsm => {
                            if let Some(asm) = f.aux_asm.get(inst.aux as usize) {
                                for op in &asm.operands {
                                    if let AsmOperandKind::Sym(GlobalRef::Func(fid)) = *op {
                                        pin_fid(ir, fid, &mut pinned);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    pinned
}

fn apply_non_addr_taken_unnamed_addr(ir: &mut Module, pinned: &FxHashSet<String>) -> usize {
    let mut changed = 0usize;
    for f in &mut ir.functions {
        if f.meta.address_significant
            && is_rust_or_promoted_mangled(&f.name)
            && !f.meta.pin_identity
            && !matches!(
                f.meta.linkage,
                Linkage::WeakAny
                    | Linkage::LinkOnceAny
                    | Linkage::Common
                    | Linkage::AvailableExternally
            )
            && !pinned.contains(f.name.as_str())
        {
            f.meta.address_significant = false;
            changed += 1;
        }
    }
    changed
}

/// Clears `FunctionMeta::address_significant` on every Rust-mangled defined function whose
/// address is never taken and whose identity is not pinned anywhere across `inputs` or
/// `external_roots`. Direct calls (`Call`/`TailCall`/`Invoke`) do not pin identity.
pub fn mark_non_addr_taken_functions_unnamed_addr(
    inputs: &mut [LtoInputModule],
    external_roots: &FxHashSet<String>,
) -> usize {
    let pinned =
        collect_pinned_func_names(inputs.iter().map(|m| (&m.ir, &m.meta)), external_roots);
    let mut changed = 0usize;
    for m in inputs {
        changed += apply_non_addr_taken_unnamed_addr(&mut m.ir, &pinned);
    }
    changed
}

/// Partition variant of [`mark_non_addr_taken_functions_unnamed_addr`].
pub fn mark_partition_non_addr_taken_unnamed_addr(
    partitions: &mut [(Module, WzModuleMeta)],
    external_roots: &FxHashSet<String>,
) -> usize {
    let pinned =
        collect_pinned_func_names(partitions.iter().map(|(ir, meta)| (ir, meta)), external_roots);
    let mut changed = 0usize;
    for (ir, _) in partitions {
        changed += apply_non_addr_taken_unnamed_addr(ir, &pinned);
    }
    changed
}

const DEFAULT_DEDUP_ROUNDS: usize = 6;

/// Partition variant of [`dedup_identical_functions`], wrapping/unwrapping
/// [`LtoInputModule`] via `std::mem` swaps with zero module clones.
pub fn dedup_identical_partition_functions(partitions: &mut [(Module, WzModuleMeta)]) -> usize {
    dedup_identical_partition_functions_with_max_rounds(partitions, DEFAULT_DEDUP_ROUNDS)
}

/// Partition variant of [`dedup_identical_functions`] bounded to at most `max_rounds`
/// bottom-up fixpoint rounds (useful when a whole-program post-merge ICF pass follows).
pub fn dedup_identical_partition_functions_with_max_rounds(
    partitions: &mut [(Module, WzModuleMeta)],
    max_rounds: usize,
) -> usize {
    if partitions.len() < 2 || max_rounds == 0 {
        return 0;
    }
    let placeholder_target = partitions[0].0.target;
    let mut inputs: Vec<LtoInputModule> = partitions
        .iter_mut()
        .map(|(ir, meta)| LtoInputModule {
            crate_name: String::new(),
            is_local: false,
            ir: std::mem::replace(ir, Module::new(placeholder_target)),
            meta: std::mem::take(meta),
        })
        .collect();
    let removed = dedup_identical_functions_with_max_rounds(&mut inputs, max_rounds);
    for (dst, src) in partitions.iter_mut().zip(inputs) {
        dst.0 = src.ir;
        dst.1 = src.meta;
    }
    removed
}

/// Canonicalized relocation descriptor used for sound `DataRelRo` deduplication.
#[derive(Clone, Debug, Eq, PartialEq)]
struct CanonDataReloc {
    offset: u32,
    kind: u8,
    addend: i64,
    is_data: bool,
    target_name: String,
}

fn canonicalize_rodata_relocs(
    ir: &Module,
    meta: &WzModuleMeta,
    did: DataId,
    d: &wz_ir::DataObject,
    alias_ids: &FxHashSet<DataId>,
    local_sym_names: &FxHashSet<&str>,
) -> Option<Vec<CanonDataReloc>> {
    let ptr_bytes = ir.target.pointer_bytes() as u64;
    let mut out = Vec::with_capacity(d.relocs.len());
    for r in &d.relocs {
        let end = u64::from(r.offset).checked_add(r.kind.byte_width(ptr_bytes))?;
        if end > d.bytes.len() as u64 {
            return None;
        }
        let (is_data, target_name) = match r.target {
            GlobalRef::Func(fid) => {
                let name = if let Some(ext) = ir.extern_func(fid) {
                    ext.name.as_str()
                } else if let Some(f) = ir.defined_func(fid) {
                    if is_local_linkage(f.meta.linkage)
                        || f.meta.linkage == Linkage::AvailableExternally
                    {
                        return None;
                    }
                    f.name.as_str()
                } else {
                    return None;
                };
                if name.is_empty() || local_sym_names.contains(name) {
                    return None;
                }
                (false, name.to_owned())
            }
            GlobalRef::Data(target_did) => {
                // Reject self-references and alias targets to rule out cycles and local indirections.
                if target_did == did || alias_ids.contains(&target_did) {
                    return None;
                }
                let target_d = ir.data_objects.get(target_did.index())?;
                let is_ext_decl = meta.extern_data.contains(&target_did);
                if !is_ext_decl
                    && (is_local_linkage(target_d.linkage)
                        || target_d.linkage == Linkage::AvailableExternally)
                {
                    return None;
                }
                if target_d.name.is_empty() || local_sym_names.contains(target_d.name.as_str()) {
                    return None;
                }
                (true, target_d.name.clone())
            }
        };
        out.push(CanonDataReloc {
            offset: r.offset,
            kind: r.kind as u8,
            addend: r.addend,
            is_data,
            target_name,
        });
    }
    out.sort_by(|a, b| {
        a.offset
            .cmp(&b.offset)
            .then_with(|| a.kind.cmp(&b.kind))
            .then_with(|| a.addend.cmp(&b.addend))
            .then_with(|| a.is_data.cmp(&b.is_data))
            .then_with(|| a.target_name.cmp(&b.target_name))
    });
    Some(out)
}

/// Deduplicates identical local (`Internal`/`Private`) unnamed immutable `.rodata` and
/// non-cyclic `DataRelRo` objects (`bytes.len() >= 8`) across ThinLTO partitions.
///
/// For `DataRelRo` objects (`!d.relocs.is_empty()`), only anonymous non-`address_significant`
/// names (`__wz_*` prefixes) are eligible and every relocation must target a canonical
/// non-local external/global symbol (never a local unpromoted symbol, alias, or self-ref),
/// guaranteeing zero cycles and exact link-time identity.
///
/// The first partition's copy is promoted to a unique hidden `External` symbol
/// `__wz_shrod_{hash16}` with `align = max_align`, while at most one matching copy in
/// each other partition is rewritten into an `AvailableExternally` declaration (bytes
/// and relocs kept intact for `late` optimization, inserted into `extern_data`, and
/// demoted to an empty `External` reference before object emission).
pub fn dedup_cross_partition_rodata(partitions: &mut [(Module, WzModuleMeta)]) -> usize {
    if partitions.len() < 2 {
        return 0;
    }
    struct RodataCandidate {
        pi: usize,
        di: usize,
        len: usize,
        digest: [u8; 32],
        canon_relocs: Vec<CanonDataReloc>,
    }

    let (promoted, replaced): (
        Vec<(usize, usize, String, u32)>,
        Vec<(usize, usize, String, u32)>,
    ) = {
        let parts_ref: &[(Module, WzModuleMeta)] = &*partitions;
        // Only `__wz_shrod_*` names are synthesized here, so unrelated symbols can never
        // collide. Populate `local_sym_names` lazily only when a `DataRelRo` candidate exists.
        let mut reserved_names: FxHashSet<&str> = FxHashSet::default();
        let mut need_local_sym_names = false;
        for (ir, meta) in parts_ref.iter() {
            for f in &ir.functions {
                if f.name.starts_with("__wz_shrod_") {
                    reserved_names.insert(f.name.as_str());
                }
            }
            for a in &ir.aliases {
                if a.name.starts_with("__wz_shrod_") {
                    reserved_names.insert(a.name.as_str());
                }
            }
            for e in &ir.extern_funcs {
                if e.name.starts_with("__wz_shrod_") {
                    reserved_names.insert(e.name.as_str());
                }
            }
            for (di, d) in ir.data_objects.iter().enumerate() {
                if d.name.starts_with("__wz_shrod_") {
                    reserved_names.insert(d.name.as_str());
                }
                if !need_local_sym_names
                    && !d.relocs.is_empty()
                    && is_local_linkage(d.linkage)
                    && !d.writable
                    && d.section == DataSection::Rodata
                    && d.bytes.len() >= 8
                    && is_safe_anon_rodata_name(&d.name)
                    && !meta.extern_data.contains(&DataId::from_usize(di))
                {
                    need_local_sym_names = true;
                }
            }
        }
        let mut local_sym_names: FxHashSet<&str> = FxHashSet::default();
        if need_local_sym_names {
            for (ir, meta) in parts_ref.iter() {
                let alias_links: FxHashMap<DataId, Linkage> = meta
                    .data_aliases
                    .iter()
                    .map(|&(aid, _, l, _)| (aid, l))
                    .collect();
                for f in &ir.functions {
                    if is_local_linkage(f.meta.linkage) {
                        local_sym_names.insert(f.name.as_str());
                    }
                }
                for a in &ir.aliases {
                    if is_local_linkage(a.linkage) {
                        local_sym_names.insert(a.name.as_str());
                    }
                }
                for (di, d) in ir.data_objects.iter().enumerate() {
                    let did = DataId::from_usize(di);
                    let is_alias = alias_links.contains_key(&did);
                    if meta.extern_data.contains(&did) && !is_alias {
                        continue;
                    }
                    let eff_link = alias_links.get(&did).copied().unwrap_or(d.linkage);
                    if is_local_linkage(eff_link) {
                        local_sym_names.insert(d.name.as_str());
                    }
                }
            }
        }

        let local_sym_ref = &local_sym_names;
        let collect_part = |pi: usize| -> Vec<RodataCandidate> {
            let (ir, meta) = &parts_ref[pi];
            let mut alias_ids: FxHashSet<DataId> = FxHashSet::default();
            for &(aid, tid, _, _) in &meta.data_aliases {
                alias_ids.insert(aid);
                alias_ids.insert(tid);
            }
            let used_set: FxHashSet<&str> = meta.used_symbols.iter().map(String::as_str).collect();
            let has_global_asm = !ir.global_asm.is_empty();
            let mut cands: Vec<RodataCandidate> = Vec::new();
            for (di, d) in ir.data_objects.iter().enumerate() {
                let did = DataId::from_usize(di);
                let has_relocs = !d.relocs.is_empty();
                let name_ok = if has_relocs {
                    is_safe_anon_rodata_name(&d.name)
                } else {
                    is_unnamed_dedup_rodata_name(&d.name)
                };
                if !is_local_linkage(d.linkage)
                    || d.writable
                    || d.section != DataSection::Rodata
                    || d.bytes.len() < 8
                    || meta.extern_data.contains(&did)
                    || alias_ids.contains(&did)
                    || used_set.contains(d.name.as_str())
                    || meta.data_link_sections.contains_key(&did)
                    || !name_ok
                    || (has_global_asm
                        && ir.global_asm.iter().any(|asm| asm.contains(d.name.as_str())))
                {
                    continue;
                }
                let canon_relocs = if has_relocs {
                    let Some(cr) = canonicalize_rodata_relocs(
                        ir,
                        meta,
                        did,
                        d,
                        &alias_ids,
                        local_sym_ref,
                    ) else {
                        continue;
                    };
                    cr
                } else {
                    Vec::new()
                };
                let digest = if canon_relocs.is_empty() {
                    *blake3::hash(&d.bytes).as_bytes()
                } else {
                    let mut h = blake3::Hasher::new();
                    h.update(&[1u8]);
                    h.update(&(d.bytes.len() as u64).to_le_bytes());
                    h.update(&d.bytes);
                    h.update(&(canon_relocs.len() as u64).to_le_bytes());
                    for r in &canon_relocs {
                        h.update(&r.offset.to_le_bytes());
                        h.update(&[r.kind, u8::from(r.is_data)]);
                        h.update(&r.addend.to_le_bytes());
                        h.update(&(r.target_name.len() as u64).to_le_bytes());
                        h.update(r.target_name.as_bytes());
                    }
                    *h.finalize().as_bytes()
                };
                cands.push(RodataCandidate {
                    pi,
                    di,
                    len: d.bytes.len(),
                    digest,
                    canon_relocs,
                });
            }
            cands
        };

        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
            .min(parts_ref.len())
            .max(1);
        let chunk_size = parts_ref.len().div_ceil(workers);
        let collect_part_ref = &collect_part;
        let part_batches: Vec<Vec<RodataCandidate>> = if workers >= 2 {
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for chunk_start in (0..parts_ref.len()).step_by(chunk_size) {
                    let chunk_end = (chunk_start + chunk_size).min(parts_ref.len());
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::new();
                        for pi in chunk_start..chunk_end {
                            local.extend(collect_part_ref(pi));
                        }
                        local
                    }));
                }
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    out.push(h.join().expect("rodata dedup hash worker panicked"));
                }
                out
            })
        } else {
            vec![(0..parts_ref.len()).flat_map(collect_part_ref).collect()]
        };

        let mut hash_groups: FxHashMap<(usize, [u8; 32]), Vec<(usize, usize, Vec<CanonDataReloc>)>> =
            FxHashMap::default();
        let mut group_order: Vec<(usize, [u8; 32])> = Vec::new();
        for batch in part_batches {
            for c in batch {
                let key = (c.len, c.digest);
                if let Some(members) = hash_groups.get_mut(&key) {
                    members.push((c.pi, c.di, c.canon_relocs));
                } else {
                    hash_groups.insert(key, vec![(c.pi, c.di, c.canon_relocs)]);
                    group_order.push(key);
                }
            }
        }

        let mut allocated_names: FxHashSet<String> = FxHashSet::default();
        let mut promoted: Vec<(usize, usize, String, u32)> = Vec::new();
        let mut replaced: Vec<(usize, usize, String, u32)> = Vec::new();
        for key in group_order {
            let members = &hash_groups[&key];
            if members.len() < 2 {
                continue;
            }
            // Group strictly by exact bytes and canonicalized relocs so a hash collision
            // could never merge distinct payloads or relocation targets.
            let mut exact_clusters: Vec<Vec<(usize, usize, usize)>> = Vec::new();
            for (mi, (pi, di, relocs)) in members.iter().enumerate() {
                let bytes = parts_ref[*pi].0.data_objects[*di].bytes.as_slice();
                if let Some(cluster) = exact_clusters.iter_mut().find(|c| {
                    let (p0, d0, m0) = c[0];
                    parts_ref[p0].0.data_objects[d0].bytes.as_slice() == bytes
                        && members[m0].2 == *relocs
                }) {
                    cluster.push((*pi, *di, mi));
                } else {
                    exact_clusters.push(vec![(*pi, *di, mi)]);
                }
            }

            let digest_hex = blake3::Hash::from_bytes(key.1).to_hex();
            let hex16 = &digest_hex[..16];
            for cluster in exact_clusters {
                let (p_can, d_can, _) = cluster[0];
                if !cluster.iter().any(|&(pi, _, _)| pi != p_can) {
                    continue;
                }
                let max_align = cluster
                    .iter()
                    .map(|&(pi, di, _)| parts_ref[pi].0.data_objects[di].align)
                    .max()
                    .unwrap_or(1)
                    .max(1);
                let mut cand = format!("__wz_shrod_{hex16}");
                let mut suffix = 1u32;
                while reserved_names.contains(cand.as_str())
                    || allocated_names.contains(cand.as_str())
                {
                    cand = format!("__wz_shrod_{hex16}_{suffix}");
                    suffix += 1;
                }
                allocated_names.insert(cand.clone());
                promoted.push((p_can, d_can, cand.clone(), max_align));
                let mut redirected_parts: FxHashSet<usize> = FxHashSet::default();
                for &(pi, di, _) in &cluster[1..] {
                    if pi == p_can || !redirected_parts.insert(pi) {
                        continue;
                    }
                    replaced.push((pi, di, cand.clone(), max_align));
                }
            }
        }
        (promoted, replaced)
    };

    for (p_can, d_can, canon_name, max_align) in promoted {
        let obj = &mut partitions[p_can].0.data_objects[d_can];
        obj.name = canon_name;
        obj.linkage = Linkage::External;
        obj.visibility = Visibility::Hidden;
        obj.align = max_align;
    }
    let deduped = replaced.len();
    for (pi, di, canon_name, max_align) in replaced {
        let obj = &mut partitions[pi].0.data_objects[di];
        obj.name = canon_name;
        obj.linkage = Linkage::AvailableExternally;
        obj.visibility = Visibility::Hidden;
        obj.section = DataSection::Rodata;
        obj.writable = false;
        obj.align = max_align;
        partitions[pi].1.extern_data.insert(DataId::from_usize(di));
    }
    deduped
}

/// Cross-module structural deduplication of identical post-optimization
/// `Internal`/`Private` Rust-mangled functions (including `__wzm`-disambiguated
/// copies and identical non-`address_significant` monomorphizations such as
/// `RawVec::drop`, `Vec::drop`, `drop_glue`, and `fmt` helpers).
///
/// Returns the total number of duplicate definitions replaced by `ExternFunc`
/// declarations targeting a single promoted `External` canonical symbol.
pub fn dedup_identical_functions(inputs: &mut [LtoInputModule]) -> usize {
    dedup_identical_functions_with_max_rounds(inputs, DEFAULT_DEDUP_ROUNDS)
}

fn dedup_identical_functions_with_max_rounds(
    inputs: &mut [LtoInputModule],
    max_rounds: usize,
) -> usize {
    if inputs.len() < 2 || max_rounds == 0 {
        return 0;
    }
    // `dedup_rust_locals_inner` only synthesizes `__wzdedup_*` names, so symbols
    // without that prefix can never collide and do not need to be cloned.
    let mut reserved_names: FxHashSet<String> = FxHashSet::default();
    for m in inputs.iter() {
        for f in &m.ir.functions {
            if f.name.starts_with("__wzdedup_") {
                reserved_names.insert(f.name.clone());
            }
        }
        for a in &m.ir.aliases {
            if a.name.starts_with("__wzdedup_") {
                reserved_names.insert(a.name.clone());
            }
        }
        for e in &m.ir.extern_funcs {
            if e.name.starts_with("__wzdedup_") {
                reserved_names.insert(e.name.clone());
            }
        }
        for d in &m.ir.data_objects {
            if d.name.starts_with("__wzdedup_") {
                reserved_names.insert(d.name.clone());
            }
        }
    }
    dedup_rust_locals_inner(inputs, &mut reserved_names, true, max_rounds)
}

/// Deduplicates structurally identical `Internal`/`Private` Rust-mangled monomorphizations
/// across `inputs` before remaining non-identical collisions are disambiguated.
///
/// The canonical copy is promoted to hidden `Linkage::External` under a compact
/// `__wzdedup_<hash16>` symbol name, and each identical duplicate is rewritten in place
/// into an `ExternFunc` referencing that symbol (keeping its `FuncId` slot stable so
/// intra-module references require no rewriting).
fn dedup_internal_rust_symbols(
    inputs: &mut [LtoInputModule],
    reserved_names: &mut FxHashSet<String>,
) {
    let _ = dedup_rust_locals_inner(inputs, reserved_names, false, DEFAULT_DEDUP_ROUNDS);
}

fn dedup_rust_locals_inner(
    inputs: &mut [LtoInputModule],
    reserved_names: &mut FxHashSet<String>,
    post_opt_mode: bool,
    max_rounds: usize,
) -> usize {
    if inputs.len() < 2 || max_rounds == 0 {
        return 0;
    }

    const PARALLEL_GROUP_THRESHOLD: usize = 16;

    // Precompute per-module invariants that do not own symbol `String`s.
    let mut mod_alias_links: Vec<FxHashMap<DataId, Linkage>> = Vec::with_capacity(inputs.len());
    let mut mod_alias_fn_targets: Vec<FxHashSet<FuncId>> = Vec::with_capacity(inputs.len());

    for m in inputs.iter() {
        let alias_links: FxHashMap<DataId, Linkage> = m
            .meta
            .data_aliases
            .iter()
            .map(|&(aid, _, l, _)| (aid, l))
            .collect();
        let alias_fn_targets: FxHashSet<FuncId> = m.ir.aliases.iter().map(|a| a.target).collect();
        mod_alias_links.push(alias_links);
        mod_alias_fn_targets.push(alias_fn_targets);
    }

    let mut total_removed = 0usize;

    // Run up to `max_rounds` bottom-up fixpoint rounds so promoting leaf helpers in earlier
    // rounds unblocks callers referencing them in later rounds.
    for _round in 0..max_rounds {
        let mut promoted: Vec<((usize, usize), String)> = Vec::new();
        let mut warm_winners: FxHashSet<(usize, usize)> = FxHashSet::default();
        let mut removed: FxHashMap<usize, FxHashMap<usize, String>> = FxHashMap::default();
        {
            let mut rust_local_counts: FxHashMap<&str, usize> = FxHashMap::default();
            if !post_opt_mode {
                for m in inputs.iter() {
                    for f in &m.ir.functions {
                        if is_local_linkage(f.meta.linkage)
                            && is_rust_or_promoted_mangled(&f.name)
                        {
                            *rust_local_counts.entry(f.name.as_str()).or_insert(0) += 1;
                        }
                    }
                }
                if !rust_local_counts.values().any(|&c| c >= 2) {
                    break;
                }
            }

            let mut groups: FxHashMap<DedupGroupKey<'_>, Vec<(usize, usize)>> = FxHashMap::default();
            let mut group_order: Vec<DedupGroupKey<'_>> = Vec::new();
            let mut mod_used_sets: Vec<FxHashSet<&str>> = Vec::with_capacity(inputs.len());

            for (m_idx, m) in inputs.iter().enumerate() {
                let used_set: FxHashSet<&str> =
                    m.meta.used_symbols.iter().map(String::as_str).collect();
                let has_global_asm = !m.ir.global_asm.is_empty();
                for (fi, f) in m.ir.functions.iter().enumerate() {
                    if !is_local_linkage(f.meta.linkage)
                        || !is_rust_or_promoted_mangled(&f.name)
                        || (!post_opt_mode
                            && rust_local_counts.get(f.name.as_str()).copied().unwrap_or(0) < 2)
                        || f.blocks.is_empty()
                        || used_set.contains(f.name.as_str())
                        || m.meta.fn_link_sections.contains_key(&f.id)
                        || mod_alias_fn_targets[m_idx].contains(&f.id)
                        || (has_global_asm
                            && m.ir
                                .global_asm
                                .iter()
                                .any(|asm| asm.contains(f.name.as_str())))
                    {
                        continue;
                    }
                    let key = if post_opt_mode {
                        DedupGroupKey::PostOpt {
                            params: f.sig.params.as_slice(),
                            returns: f.sig.returns.as_slice(),
                            variadic: f.sig.variadic,
                            calling_conv: f.sig.calling_conv,
                            num_blocks: f.blocks.len(),
                            num_slots: f.slots.len(),
                            addr_sig_base: f
                                .meta
                                .address_significant
                                .then(|| strip_wzm_suffix(&f.name)),
                        }
                    } else {
                        DedupGroupKey::ByName(f.name.as_str())
                    };
                    if let Some(entry) = groups.get_mut(&key) {
                        entry.push((m_idx, fi));
                    } else {
                        groups.insert(
                            if post_opt_mode {
                                DedupGroupKey::PostOpt {
                                    params: f.sig.params.as_slice(),
                                    returns: f.sig.returns.as_slice(),
                                    variadic: f.sig.variadic,
                                    calling_conv: f.sig.calling_conv,
                                    num_blocks: f.blocks.len(),
                                    num_slots: f.slots.len(),
                                    addr_sig_base: f
                                        .meta
                                        .address_significant
                                        .then(|| strip_wzm_suffix(&f.name)),
                                }
                            } else {
                                DedupGroupKey::ByName(f.name.as_str())
                            },
                            vec![(m_idx, fi)],
                        );
                        group_order.push(key);
                    }
                }
                mod_used_sets.push(used_set);
            }

            let colliding_groups: Vec<&[(usize, usize)]> = group_order
                .iter()
                .filter_map(|key| {
                    let members = groups[key].as_slice();
                    (members.len() >= 2).then_some(members)
                })
                .collect();
            if colliding_groups.is_empty() {
                break;
            }

            // Build `&str`-borrowed local name tables only for modules participating in a
            // colliding group, avoiding every symbol `String` clone during discovery.
            let mut active_mods = vec![false; inputs.len()];
            for &members in &colliding_groups {
                for &(m_idx, _) in members {
                    active_mods[m_idx] = true;
                }
            }
            let mut mod_local_data_names: Vec<FxHashSet<&str>> = Vec::with_capacity(inputs.len());
            let mut mod_local_func_names: Vec<FxHashSet<&str>> = Vec::with_capacity(inputs.len());
            for (m_idx, m) in inputs.iter().enumerate() {
                if !active_mods[m_idx] {
                    mod_local_data_names.push(FxHashSet::default());
                    mod_local_func_names.push(FxHashSet::default());
                    continue;
                }
                let mut local_data_names: FxHashSet<&str> = FxHashSet::default();
                for (di, d) in m.ir.data_objects.iter().enumerate() {
                    let did = DataId::from_usize(di);
                    let is_alias = mod_alias_links[m_idx].contains_key(&did);
                    if (m.meta.extern_data.contains(&did) && !is_alias)
                        || d.linkage == Linkage::AvailableExternally
                    {
                        continue;
                    }
                    let eff_link = mod_alias_links[m_idx]
                        .get(&did)
                        .copied()
                        .unwrap_or(d.linkage);
                    if is_local_linkage(eff_link) {
                        local_data_names.insert(d.name.as_str());
                    }
                }
                let mut local_func_names: FxHashSet<&str> = FxHashSet::default();
                for f in &m.ir.functions {
                    if is_local_linkage(f.meta.linkage) {
                        local_func_names.insert(f.name.as_str());
                    }
                }
                mod_local_data_names.push(local_data_names);
                mod_local_func_names.push(local_func_names);
            }

            let mod_ctxs: Vec<DedupGlobalContext<'_, '_>> = (0..inputs.len())
                .map(|m_idx| DedupGlobalContext {
                    local_func_names: &mod_local_func_names[m_idx],
                    local_data_names: &mod_local_data_names[m_idx],
                })
                .collect();

            type GroupCanonKeys = Vec<Option<Vec<u8>>>;
            let canon_group = |members: &[(usize, usize)]| -> GroupCanonKeys {
                members
                    .iter()
                    .map(|&(m_idx, fi)| {
                        let m = &inputs[m_idx];
                        let f = &m.ir.functions[fi];
                        canonicalize_func_for_dedup(
                            m,
                            f,
                            &mod_alias_links[m_idx],
                            &mod_used_sets[m_idx],
                            &mod_ctxs[m_idx],
                            post_opt_mode,
                        )
                    })
                    .collect()
            };

            let mut all_keys: Vec<Option<GroupCanonKeys>> = vec![None; colliding_groups.len()];
            if colliding_groups.len() >= PARALLEL_GROUP_THRESHOLD {
                let workers = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .min(8)
                    .min(colliding_groups.len() / 4)
                    .max(1);
                let next_gi = AtomicUsize::new(0);
                let groups_ref = colliding_groups.as_slice();
                let batches: Vec<Vec<(usize, GroupCanonKeys)>> = std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(workers.saturating_sub(1));
                    for _ in 0..workers.saturating_sub(1) {
                        handles.push(scope.spawn(|| {
                            let mut local = Vec::new();
                            loop {
                                let gi = next_gi.fetch_add(1, Ordering::Relaxed);
                                if gi >= groups_ref.len() {
                                    break;
                                }
                                local.push((gi, canon_group(groups_ref[gi])));
                            }
                            local
                        }));
                    }
                    let mut local = Vec::new();
                    loop {
                        let gi = next_gi.fetch_add(1, Ordering::Relaxed);
                        if gi >= groups_ref.len() {
                            break;
                        }
                        local.push((gi, canon_group(groups_ref[gi])));
                    }
                    let mut out = Vec::with_capacity(workers);
                    out.push(local);
                    for h in handles {
                        out.push(h.join().expect("dedup canonicalize worker panicked"));
                    }
                    out
                });
                for batch in batches {
                    for (gi, keys) in batch {
                        all_keys[gi] = Some(keys);
                    }
                }
            } else {
                for (gi, &members) in colliding_groups.iter().enumerate() {
                    all_keys[gi] = Some(canon_group(members));
                }
            }

            for (gi, &members) in colliding_groups.iter().enumerate() {
                let keys = all_keys[gi].take().expect("canonical keys computed");
                let mut seen_canon: FxHashMap<
                    Vec<u8>,
                    (usize, usize, Option<String>, FxHashSet<usize>),
                > = FxHashMap::default();
                for (&(m_idx, fi), opt_key) in members.iter().zip(keys) {
                    let Some(canon_key) = opt_key else {
                        continue;
                    };
                    match seen_canon.get_mut(&canon_key) {
                        None => {
                            seen_canon.insert(canon_key, (m_idx, fi, None, FxHashSet::default()));
                        }
                        Some((m_can, fi_can, opt_name, redirected_mods)) => {
                            // Never rewrite a same-module duplicate into an ExternFunc pointing to
                            // the same module's promoted symbol, and emit at most one ExternFunc
                            // per `(module, canonical_name)` so `wz-obj` never synthesizes `__wzdup`.
                            // Intra-module duplicates are folded by `BisimulationIcfPass`.
                            if m_idx == *m_can || !redirected_mods.insert(m_idx) {
                                continue;
                            }
                            let canon_name = match opt_name {
                                Some(existing) => existing.clone(),
                                None => {
                                    let raw_name = &inputs[*m_can].ir.functions[*fi_can].name;
                                    let base = if post_opt_mode {
                                        strip_wzm_suffix(raw_name)
                                    } else {
                                        raw_name.as_str()
                                    };
                                    let mut hasher = blake3::Hasher::new();
                                    hasher.update(base.as_bytes());
                                    hasher.update(&(*m_can as u64).to_le_bytes());
                                    hasher.update(&(*fi_can as u64).to_le_bytes());
                                    let hex = hasher.finalize().to_hex();
                                    let hash16 = &hex[..16];
                                    let mut cand = format!("__wzdedup_{hash16}");
                                    let mut n = 1u32;
                                    while !reserved_names.insert(cand.clone()) {
                                        cand = format!("__wzdedup_{hash16}_{n}");
                                        n += 1;
                                    }
                                    promoted.push(((*m_can, *fi_can), cand.clone()));
                                    *opt_name = Some(cand.clone());
                                    cand
                                }
                            };
                            if !inputs[m_idx].ir.functions[fi].meta.cold {
                                warm_winners.insert((*m_can, *fi_can));
                            }
                            removed.entry(m_idx).or_default().insert(fi, canon_name);
                        }
                    }
                }
            }
        }

        if removed.is_empty() {
            break;
        }

        for ((m_can, fi_can), canon_name) in promoted {
            let f = &mut inputs[m_can].ir.functions[fi_can];
            f.name = canon_name;
            f.meta.linkage = Linkage::External;
            f.meta.visibility = wz_ir::Visibility::Hidden;
            // Clear value ranges (matching `BisimulationIcfPass`) and preserve non-cold
            // status whenever any merged duplicate was warm.
            f.value_ranges.clear();
            if warm_winners.contains(&(m_can, fi_can)) {
                f.meta.cold = false;
            }
        }

        for (m_idx, mut removed_map) in removed {
            total_removed += removed_map.len();
            let m = &mut inputs[m_idx];
            let old_functions = std::mem::take(&mut m.ir.functions);
            let mut new_functions = Vec::with_capacity(old_functions.len() - removed_map.len());
            let mut fi_remap: Vec<Option<u32>> = vec![None; old_functions.len()];
            for (fi, func) in old_functions.into_iter().enumerate() {
                if let Some(canon_name) = removed_map.remove(&fi) {
                    let old_fid = func.id;
                    let ei = m.ir.extern_funcs.len() as u32;
                    m.ir.extern_funcs.push(ExternFunc {
                        id: old_fid,
                        name: canon_name,
                        sig: func.sig,
                        linkage: Linkage::External,
                        visibility: wz_ir::Visibility::Hidden,
                    });
                    m.ir.func_index[old_fid.index()] = FuncEntry::Extern(ei);
                    m.meta.fn_aligns.remove(&old_fid);
                    m.meta.fn_link_sections.remove(&old_fid);
                } else {
                    let new_fi = new_functions.len() as u32;
                    fi_remap[fi] = Some(new_fi);
                    new_functions.push(func);
                }
            }
            for entry in &mut m.ir.func_index {
                if let FuncEntry::Defined(old_fi) = *entry {
                    *entry = FuncEntry::Defined(
                        fi_remap[old_fi as usize].expect("non-removed defined function must remain"),
                    );
                }
            }
            m.ir.functions = new_functions;
        }
    }

    total_removed
}

/// Renames colliding `Internal`/`Private` functions, function aliases, and non-extern
/// data objects across `inputs` so distinct private symbols from sibling crates or CGUs
/// never overwrite or alias one another during merging or cross-partition LTO.
///
/// Structurally identical Rust-mangled `Internal`/`Private` monomorphizations are first
/// deduplicated to a single promoted `External` definition so downstream optimization,
/// codegen, and linking avoid redundant copies.
///
/// Intra-module references remain intact because `wz-ir` encodes them by dense `FuncId` /
/// `DataId` rather than symbol name.
pub fn disambiguate_internal_symbols(inputs: &mut [LtoInputModule]) {
    disambiguate_internal_symbols_inner(inputs, true);
}

fn disambiguate_internal_symbols_inner(inputs: &mut [LtoInputModule], run_dedup: bool) {
    // Only `__wzdedup_*` (Phase 0 dedup) and `*__wzm*` (disambiguation) names are
    // synthesized here, so unrelated symbols can never collide and need not be cloned.
    let mut reserved_names: FxHashSet<String> = FxHashSet::default();
    let is_reserved = |name: &str| name.starts_with("__wzdedup_") || name.contains("__wzm");
    for m in inputs.iter() {
        for f in &m.ir.functions {
            if is_reserved(&f.name) {
                reserved_names.insert(f.name.clone());
            }
        }
        for a in &m.ir.aliases {
            if is_reserved(&a.name) {
                reserved_names.insert(a.name.clone());
            }
        }
        for e in &m.ir.extern_funcs {
            if is_reserved(&e.name) {
                reserved_names.insert(e.name.clone());
            }
        }
        for d in &m.ir.data_objects {
            if is_reserved(&d.name) {
                reserved_names.insert(d.name.clone());
            }
        }
    }

    // Phase 0: Cross-module structural deduplication of identical Rust-mangled locals.
    if run_dedup {
        dedup_internal_rust_symbols(inputs, &mut reserved_names);
    }

    let mut local_counts: FxHashMap<String, usize> = FxHashMap::default();
    let mut has_global: FxHashSet<String> = FxHashSet::default();

    for m in inputs.iter() {
        let alias_linkages: FxHashMap<DataId, Linkage> = m
            .meta
            .data_aliases
            .iter()
            .map(|&(aid, _, l, _)| (aid, l))
            .collect();
        for f in &m.ir.functions {
            if is_local_linkage(f.meta.linkage) {
                *local_counts.entry(f.name.clone()).or_insert(0) += 1;
            } else {
                has_global.insert(f.name.clone());
            }
        }
        for a in &m.ir.aliases {
            if is_local_linkage(a.linkage) {
                *local_counts.entry(a.name.clone()).or_insert(0) += 1;
            } else {
                has_global.insert(a.name.clone());
            }
        }
        // Record external function/data references as global names so an unrelated
        // module's local symbol of the same name is renamed before merging.
        for e in &m.ir.extern_funcs {
            has_global.insert(e.name.clone());
        }
        for (di, d) in m.ir.data_objects.iter().enumerate() {
            let did = DataId::from_usize(di);
            let is_alias = alias_linkages.contains_key(&did);
            if (m.meta.extern_data.contains(&did) && !is_alias)
                || d.linkage == Linkage::AvailableExternally
            {
                has_global.insert(d.name.clone());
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
fn count_function_invokes(f: &Function) -> usize {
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
            || !merged_meta.fn_aligns.is_empty();
        let mut saved_sections: Vec<(String, String)> = Vec::new();
        let mut saved_aligns: Vec<(String, u32)> = Vec::new();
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
                if pin && !func.meta.pin_identity {
                    func.meta.pin_identity = true;
                    pinned_names.insert(func.name.clone());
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
        }
        icf_res.map_err(|e| format!("post-late FatLTO global ICF failed: {e}"))?;
    }
    let mut single = [(merged_ir, merged_meta)];
    let _ = gc_and_reinternalize_partitions(&mut single, ext_roots_fx);
    let [(final_ir, final_meta)] = single;
    Ok((final_ir, final_meta))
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
            remapped.compact_aux_tables();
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
    inputs: Vec<LtoInputModule>,
    external_roots: &HashSet<String>,
) -> Vec<LtoInputModule> {
    select_reachable_modules_with_dedup(inputs, external_roots, true)
}

/// Same as [`select_reachable_modules`], optionally deferring cross-module function
/// deduplication (so LTO callers can strip dead functions first, run `optimize_pre_lto`,
/// and then call [`dedup_identical_functions`] over the simplified live functions).
pub fn select_reachable_modules_with_dedup(
    mut inputs: Vec<LtoInputModule>,
    external_roots: &HashSet<String>,
    run_dedup: bool,
) -> Vec<LtoInputModule> {
    if inputs.is_empty() {
        return Vec::new();
    }
    disambiguate_internal_symbols_inner(&mut inputs, run_dedup);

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

    let mut dropped = 0usize;
    for (pi, (ir, meta)) in partitions.iter_mut().enumerate() {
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
        let has_reint_extern_fn = !reint_fn_names.is_empty()
            && ir
                .extern_funcs
                .iter()
                .any(|e| reint_fn_names.contains(&e.name));
        let has_reint_extern_data = !reint_data_names.is_empty()
            && (meta.extern_data.iter().any(|did| {
                ir.data_objects
                    .get(did.index())
                    .is_some_and(|d| reint_data_names.contains(&d.name))
            }) || ir.data_objects.iter().any(|d| {
                d.linkage == Linkage::AvailableExternally && reint_data_names.contains(&d.name)
            }));
        if live_fns[pi].len() == before_fns
            && live_aliases[pi].len() == before_aliases
            && live_data[pi].len() == before_data
            && !has_reint_extern_fn
            && !has_reint_extern_data
        {
            continue;
        }
        compact_single_module(ir, meta, &live_fns[pi], &live_aliases[pi], &live_data[pi]);
        let after_alias_ids: FxHashSet<DataId> =
            meta.data_aliases.iter().map(|&(aid, _, _, _)| aid).collect();
        let after_data = (0..ir.data_objects.len())
            .filter(|&i| {
                let did = DataId::from_usize(i);
                !meta.extern_data.contains(&did) || after_alias_ids.contains(&did)
            })
            .count();
        dropped += before_fns.saturating_sub(ir.functions.len())
            + before_aliases.saturating_sub(ir.aliases.len())
            + before_data.saturating_sub(after_data);
    }

    (dropped, reinternalized)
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
            // Preserve imported `AvailableExternally` immutable reloc-free `.rodata`
            // payloads across mid-LTO `gc_dead_module_items` between `early` and `late`
            // so `ScanUnrollPass` / `InstCombinePass` still see their bytes until
            // `demote_available_externally_in_place` clears them prior to emission.
            let keep_avail_rodata = d.linkage == Linkage::AvailableExternally
                && d.section == DataSection::Rodata
                && !d.writable
                && d.relocs.is_empty()
                && !d.bytes.is_empty();
            if !keep_avail_rodata {
                d.linkage = Linkage::External;
                d.bytes.clear();
                d.relocs.clear();
            }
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

fn split_single_module(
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
    let split_max_insts = (total_insts / (part_count * 2)).clamp(8000, 64000);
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
    // in BOTH weight and function count so oversized-split chunks and many small CGUs
    // distribute evenly instead of re-clumping into one straggler partition.
    let bucket_inst_cap = (total_insts / (part_count * 2)).max(4000);
    let bucket_func_cap = (total_funcs / (part_count * 2)).max(250);
    let mut buckets: Vec<(usize, usize, Vec<LtoInputModule>)> = Vec::new();
    for m in modules {
        let weight = module_inst_weight(&m.ir);
        let funcs = m.ir.functions.len();
        if let Some((b_weight, b_funcs, b_vec)) = buckets.last_mut()
            && b_vec[0].crate_name == m.crate_name
            && *b_weight + weight <= bucket_inst_cap
            && *b_funcs + funcs <= bucket_func_cap
        {
            *b_weight += weight;
            *b_funcs += funcs;
            b_vec.push(m);
        } else {
            buckets.push((weight, funcs, vec![m]));
        }
    }
    buckets.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

    let actual_parts = part_count.min(buckets.len());
    let mut bins: Vec<(usize, Vec<LtoInputModule>)> =
        (0..actual_parts).map(|_| (0usize, Vec::new())).collect();
    for (w, _, b_mods) in buckets {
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
        assert!(remerged.functions.iter().any(|f| f.name.starts_with("__wzs_")));
        assert!(remerged.aliases.iter().any(|a| a.name == "priv_helper_alias"));
        assert!(
            remerged_meta
                .used_symbols
                .iter()
                .any(|s| s.starts_with("__wzs_")),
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

    fn make_add_const_module(
        target: TargetSpec,
        crate_name: &str,
        fn_name: &str,
        addend: u128,
        entry_name: &str,
    ) -> LtoInputModule {
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );
        let mut ir = Module::new(target);
        let fid = ir.define_function(fn_name, sig.clone(), None);
        ir.defined_func_mut(fid).unwrap().meta.linkage = Linkage::Internal;
        {
            let f = ir.defined_func_mut(fid).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            let c = b.const_int(TypeId::I64, addend);
            let sum = b.add(p0, c);
            b.ret(&[sum]);
            b.finish();
        }
        let eid = ir.define_function(entry_name, sig, None);
        {
            let f = ir.defined_func_mut(eid).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            let r = b.call(fid, &[p0], TypeId::I64, None, None).unwrap();
            b.ret(&[r]);
            b.finish();
        }
        LtoInputModule {
            crate_name: crate_name.to_owned(),
            is_local: false,
            ir,
            meta: WzModuleMeta {
                module_name: format!("{crate_name}.cgu0"),
                ..WzModuleMeta::default()
            },
        }
    }

    #[test]
    fn dedup_identical_rust_mangled_internals_survive_reachability_merge_and_split() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let sym = "_RNvCs123_test4same";
        let m0 = make_add_const_module(target, "c0", sym, 42, "entry0");
        let m1 = make_add_const_module(target, "c1", sym, 42, "entry1");

        // 1. Direct disambiguation deduplicates to 1 promoted External def + 1 ExternFunc.
        let mut disambig = vec![m0.clone(), m1.clone()];
        disambiguate_internal_symbols(&mut disambig);
        for im in &disambig {
            verify_module(&im.ir).expect("deduplicated module must verify");
        }
        let def_m0 = disambig[0]
            .ir
            .functions
            .iter()
            .find(|f| f.name.starts_with("__wzdedup_"))
            .expect("canonical copy must be promoted with compact __wzdedup_ name");
        assert_eq!(def_m0.meta.linkage, Linkage::External);
        assert_eq!(def_m0.meta.visibility, Visibility::Hidden);
        let canon_name = def_m0.name.clone();
        assert_eq!(canon_name.len(), "__wzdedup_".len() + 16);
        assert!(
            disambig[1].ir.functions.iter().all(|f| f.name != sym && f.name != canon_name),
            "duplicate body must be removed from m1"
        );
        assert!(
            disambig[1]
                .ir
                .extern_funcs
                .iter()
                .any(|e| e.name == canon_name && e.linkage == Linkage::External),
            "m1 must hold an External declaration targeting canonical copy"
        );

        // 2. Reachability rooted ONLY at `entry1` pulls in m0's promoted canonical copy!
        let roots: HashSet<String> = ["entry1".to_owned()].into_iter().collect();
        let reachable = select_reachable_modules(vec![m0.clone(), m1.clone()], &roots);
        assert_eq!(reachable.len(), 2);
        let (merged, _) = merge_lto_modules(reachable, Some(&roots)).unwrap();
        verify_module(&merged).expect("merged deduplicated LTO module must verify");
        assert_eq!(
            merged
                .functions
                .iter()
                .filter(|f| f.name.starts_with("__wzdedup_"))
                .count(),
            1,
            "merged LTO module must contain exactly one copy of deduplicated symbol"
        );
        assert!(merged.functions.iter().all(|f| !f.name.contains(sym)));
        assert!(merged.extern_funcs.is_empty());

        // 3. Survives split_oversized_modules and merge_ir_modules cleanly.
        let chunks = split_oversized_modules(disambig, 1, 10_000);
        for ch in &chunks {
            verify_module(&ch.ir).expect("split chunk must verify");
        }
        let ir_merged = merge_ir_modules(&[m0.ir, m1.ir], &roots).unwrap();
        verify_module(&ir_merged).expect("merge_ir_modules result must verify");
        assert_eq!(
            ir_merged
                .functions
                .iter()
                .filter(|f| f.name.starts_with("__wzdedup_"))
                .count(),
            1
        );
        assert!(ir_merged.extern_funcs.is_empty());
    }

    #[test]
    fn dedup_self_recursive_rust_mangled_internals() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );
        let sym = "_RNvCs123_test9countdown";

        let make_mod = |crate_name: &str, entry_name: &str| {
            let mut ir = Module::new(target);
            let fid = ir.define_function(sym, sig.clone(), None);
            ir.defined_func_mut(fid).unwrap().meta.linkage = Linkage::Internal;
            {
                let f = ir.defined_func_mut(fid).unwrap();
                let mut b = FunctionBuilder::new(f);
                let entry = b.create_block();
                let base = b.create_block();
                let rec = b.create_block();
                b.switch_to_block(entry);
                let p0 = b.param(0);
                let zero = b.const_int(TypeId::I64, 0);
                let is_zero = b.icmp(wz_ir::ICmpPred::Eq, p0, zero);
                b.branch(is_zero, base, rec);
                b.switch_to_block(base);
                b.ret(&[zero]);
                b.switch_to_block(rec);
                let one = b.const_int(TypeId::I64, 1);
                let nm1 = b.sub(p0, one);
                let r = b.call(fid, &[nm1], TypeId::I64, None, None).unwrap();
                b.ret(&[r]);
                b.finish();
            }
            let eid = ir.define_function(entry_name, sig.clone(), None);
            {
                let f = ir.defined_func_mut(eid).unwrap();
                let mut b = FunctionBuilder::new(f);
                let bb = b.create_block();
                b.switch_to_block(bb);
                let p0 = b.param(0);
                let r = b.call(fid, &[p0], TypeId::I64, None, None).unwrap();
                b.ret(&[r]);
                b.finish();
            }
            LtoInputModule {
                crate_name: crate_name.to_owned(),
                is_local: false,
                ir,
                meta: WzModuleMeta {
                    module_name: format!("{crate_name}.cgu0"),
                    ..WzModuleMeta::default()
                },
            }
        };

        let mut inputs = vec![make_mod("c0", "e0"), make_mod("c1", "e1")];
        disambiguate_internal_symbols(&mut inputs);
        verify_module(&inputs[0].ir).unwrap();
        verify_module(&inputs[1].ir).unwrap();
        assert_eq!(inputs[0].ir.functions.len(), 2);
        assert_eq!(inputs[1].ir.functions.len(), 1);
        assert_eq!(inputs[1].ir.extern_funcs.len(), 1);
        assert!(inputs[0].ir.functions[0].name.starts_with("__wzdedup_"));
        assert_eq!(inputs[0].ir.functions[0].meta.visibility, Visibility::Hidden);
        assert_eq!(inputs[1].ir.extern_funcs[0].name, inputs[0].ir.functions[0].name);
        let merged = merge_ir_modules(&[inputs[0].ir.clone(), inputs[1].ir.clone()], &HashSet::new()).unwrap();
        verify_module(&merged).unwrap();
        assert!(merged.extern_funcs.is_empty());
    }

    #[test]
    fn dedup_refuses_different_bodies_colliding_locals_and_exclusions() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );

        // A: Different bodies (+1 vs +2) + third copy matching copy 0 must keep copy 2 distinct.
        {
            let sym = "_RNvCs123_test4diff";
            let mut inputs = vec![
                make_add_const_module(target, "c0", sym, 1, "e0"),
                make_add_const_module(target, "c1", sym, 2, "e1"),
                make_add_const_module(target, "c2", sym, 1, "e2"),
            ];
            disambiguate_internal_symbols(&mut inputs);
            for im in &inputs {
                verify_module(&im.ir).unwrap();
            }
            assert_eq!(inputs[0].ir.functions.len(), 2);
            assert_eq!(inputs[1].ir.functions.len(), 2, "non-identical copy must NOT merge");
            assert_eq!(inputs[2].ir.functions.len(), 1, "identical copy 2 must merge into copy 0");
            assert_eq!(inputs[1].ir.extern_funcs.len(), 0);
            assert_eq!(inputs[2].ir.extern_funcs.len(), 1);
            assert_ne!(inputs[0].ir.functions[0].name, inputs[1].ir.functions[0].name);
        }

        // B: Referencing colliding Internal helper function must refuse to merge.
        {
            let sym = "_RNvCs123_test8use_help";
            let make_mod = |crate_name: &str| {
                let mut ir = Module::new(target);
                let h = ir.define_function("priv_help", sig.clone(), None);
                ir.defined_func_mut(h).unwrap().meta.linkage = Linkage::Internal;
                {
                    let f = ir.defined_func_mut(h).unwrap();
                    let mut b = FunctionBuilder::new(f);
                    let bb = b.create_block();
                    b.switch_to_block(bb);
                    let p0 = b.param(0);
                    b.ret(&[p0]);
                    b.finish();
                }
                let fid = ir.define_function(sym, sig.clone(), None);
                ir.defined_func_mut(fid).unwrap().meta.linkage = Linkage::Internal;
                {
                    let f = ir.defined_func_mut(fid).unwrap();
                    let mut b = FunctionBuilder::new(f);
                    let bb = b.create_block();
                    b.switch_to_block(bb);
                    let p0 = b.param(0);
                    let r = b.call(h, &[p0], TypeId::I64, None, None).unwrap();
                    b.ret(&[r]);
                    b.finish();
                }
                LtoInputModule {
                    crate_name: crate_name.to_owned(),
                    is_local: false,
                    ir,
                    meta: WzModuleMeta {
                        module_name: format!("{crate_name}.cgu0"),
                        ..WzModuleMeta::default()
                    },
                }
            };
            let mut inputs = vec![make_mod("c0"), make_mod("c1")];
            disambiguate_internal_symbols(&mut inputs);
            assert_eq!(inputs[0].ir.functions.len(), 2);
            assert_eq!(inputs[1].ir.functions.len(), 2);
            assert!(inputs[1].ir.extern_funcs.is_empty());
            assert_ne!(inputs[0].ir.functions[1].name, inputs[1].ir.functions[1].name);
        }

        // C: Referencing colliding writable Internal DataObject must refuse to merge.
        {
            let sym = "_RNvCs123_test8use_data";
            let make_mod = |crate_name: &str, section: DataSection, bytes: Vec<u8>| {
                let mut ir = Module::new(target);
                let did = ir.add_data_object("local_buf", 4, section, bytes);
                ir.data_objects[did.index()].linkage = Linkage::Internal;
                let fid = ir.define_function(sym, sig.clone(), None);
                ir.defined_func_mut(fid).unwrap().meta.linkage = Linkage::Internal;
                {
                    let f = ir.defined_func_mut(fid).unwrap();
                    let mut b = FunctionBuilder::new(f);
                    let bb = b.create_block();
                    b.switch_to_block(bb);
                    let p0 = b.param(0);
                    let dp = b.addr_of_data(did);
                    let lv = b.load(dp, TypeId::I32, 4);
                    let ext = b.cast(Opcode::ZExt, lv, TypeId::I64);
                    let sum = b.add(p0, ext);
                    b.ret(&[sum]);
                    b.finish();
                }
                LtoInputModule {
                    crate_name: crate_name.to_owned(),
                    is_local: false,
                    ir,
                    meta: WzModuleMeta {
                        module_name: format!("{crate_name}.cgu0"),
                        ..WzModuleMeta::default()
                    },
                }
            };
            // Writable DataObject with identical bytes -> MUST NOT merge.
            let mut w_inputs = vec![
                make_mod("c0", DataSection::Data, vec![1, 2, 3, 4]),
                make_mod("c1", DataSection::Data, vec![1, 2, 3, 4]),
            ];
            disambiguate_internal_symbols(&mut w_inputs);
            assert_eq!(w_inputs[0].ir.functions.len(), 1);
            assert_eq!(w_inputs[1].ir.functions.len(), 1);
            assert!(w_inputs[1].ir.extern_funcs.is_empty());
            assert_ne!(w_inputs[0].ir.functions[0].name, w_inputs[1].ir.functions[0].name);

            // Immutable Rodata with DIFFERENT bytes -> MUST NOT merge.
            let mut ro_inputs = vec![
                make_mod("c0", DataSection::Rodata, vec![1, 2, 3, 4]),
                make_mod("c1", DataSection::Rodata, vec![9, 9, 9, 9]),
            ];
            disambiguate_internal_symbols(&mut ro_inputs);
            assert_eq!(ro_inputs[0].ir.functions.len(), 1);
            assert_eq!(ro_inputs[1].ir.functions.len(), 1);
            assert!(ro_inputs[1].ir.extern_funcs.is_empty());
            assert_ne!(ro_inputs[0].ir.functions[0].name, ro_inputs[1].ir.functions[0].name);
        }

        // D: `used_symbols`, `fn_link_sections`, `global_asm`, and `FuncAlias` target prevent dedup.
        {
            let sym = "_RNvCs123_test8excluded";
            let mut m0 = make_add_const_module(target, "c0", sym, 5, "e0");
            let mut m1 = make_add_const_module(target, "c1", sym, 5, "e1");
            let mut m2 = make_add_const_module(target, "c2", sym, 5, "e2");
            let mut m3 = make_add_const_module(target, "c3", sym, 5, "e3");
            m0.meta.used_symbols.push(sym.to_owned());
            let f1_id = m1.ir.functions[0].id;
            m1.meta.fn_link_sections.insert(f1_id, ".text.custom".to_owned());
            m2.ir.global_asm.push(format!(".quad {sym}"));
            let f3_id = m3.ir.functions[0].id;
            m3.ir.add_alias("ali_ext", f3_id, Linkage::External, Visibility::Default);
            let mut inputs = vec![m0, m1, m2, m3];
            disambiguate_internal_symbols(&mut inputs);
            for im in &inputs {
                assert_eq!(im.ir.functions.len(), 2);
                assert!(im.ir.extern_funcs.is_empty());
            }
        }
    }

    #[test]
    fn dedup_refuses_non_rust_mangled_c_static_functions() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut inputs = vec![
            make_add_const_module(target, "c0", "helper", 9, "entry0"),
            make_add_const_module(target, "c1", "helper", 9, "entry1"),
        ];
        disambiguate_internal_symbols(&mut inputs);
        for im in &inputs {
            verify_module(&im.ir).expect("module with disambiguated C static must verify");
            assert_eq!(im.ir.functions.len(), 2);
            assert!(im.ir.extern_funcs.is_empty());
        }
        assert_ne!(inputs[0].ir.functions[0].name, inputs[1].ir.functions[0].name);
    }

    #[test]
    fn dedup_recursive_rodata_location_relocs() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );
        let sym = "_RNvCs123_test8loc_same";
        let make_loc_mod = |crate_name: &str, file_bytes: &[u8]| {
            let mut ir = Module::new(target);
            let file_did = ir.add_data_object(
                "local_file_str",
                1,
                DataSection::Rodata,
                file_bytes.to_vec(),
            );
            ir.data_objects[file_did.index()].linkage = Linkage::Internal;
            let loc_did = ir.add_data_object(
                "local_panic_loc",
                8,
                DataSection::Rodata,
                vec![0, 0, 0, 0, 0, 0, 0, 0, 42, 0, 0, 0, 7, 0, 0, 0],
            );
            ir.data_objects[loc_did.index()].linkage = Linkage::Internal;
            ir.data_objects[loc_did.index()].relocs.push(DataReloc {
                offset: 0,
                target: GlobalRef::Data(file_did),
                addend: 0,
                kind: wz_ir::DataRelocKind::AbsPtr,
            });
            let fid = ir.define_function(sym, sig.clone(), None);
            ir.defined_func_mut(fid).unwrap().meta.linkage = Linkage::Internal;
            {
                let f = ir.defined_func_mut(fid).unwrap();
                let mut b = FunctionBuilder::new(f);
                let bb = b.create_block();
                b.switch_to_block(bb);
                let p0 = b.param(0);
                let lp = b.addr_of_data(loc_did);
                let line = b.load(lp, TypeId::I64, 8);
                let sum = b.add(p0, line);
                b.ret(&[sum]);
                b.finish();
            }
            LtoInputModule {
                crate_name: crate_name.to_owned(),
                is_local: false,
                ir,
                meta: WzModuleMeta {
                    module_name: format!("{crate_name}.cgu0"),
                    ..WzModuleMeta::default()
                },
            }
        };

        // Positive case: identical filename target bytes -> dedup to 1 canonical `__wzdedup*`.
        let mut same_inputs = vec![
            make_loc_mod("c0", b"core/src/option.rs"),
            make_loc_mod("c1", b"core/src/option.rs"),
        ];
        disambiguate_internal_symbols(&mut same_inputs);
        for im in &same_inputs {
            verify_module(&im.ir).expect("deduped module must verify");
        }
        assert_eq!(same_inputs[0].ir.functions.len(), 1);
        assert_eq!(same_inputs[1].ir.functions.len(), 0);
        assert_eq!(same_inputs[1].ir.extern_funcs.len(), 1);
        assert!(same_inputs[0].ir.functions[0].name.contains("__wzdedup"));
        assert_eq!(
            same_inputs[0].ir.functions[0].name,
            same_inputs[1].ir.extern_funcs[0].name
        );

        // Negative case: different filename target bytes -> MUST NOT dedup.
        let mut diff_inputs = vec![
            make_loc_mod("c0", b"core/src/option.rs"),
            make_loc_mod("c1", b"core/src/result.rs"),
        ];
        disambiguate_internal_symbols(&mut diff_inputs);
        for im in &diff_inputs {
            verify_module(&im.ir).expect("non-deduped module must verify");
        }
        assert_eq!(diff_inputs[0].ir.functions.len(), 1);
        assert_eq!(diff_inputs[1].ir.functions.len(), 1);
        assert!(diff_inputs[1].ir.extern_funcs.is_empty());
        assert_ne!(
            diff_inputs[0].ir.functions[0].name,
            diff_inputs[1].ir.functions[0].name
        );
    }

    #[test]
    fn dedup_multi_round_nested_rust_mangled_helpers() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );
        let helper_sym = "_RNvCs123_test6helper";
        let outer_sym = "_RNvCs123_test5outer";
        let make_nested_mod = |crate_name: &str, entry_name: &str| {
            let mut ir = Module::new(target);
            let h = ir.define_function(helper_sym, sig.clone(), None);
            ir.defined_func_mut(h).unwrap().meta.linkage = Linkage::Internal;
            {
                let f = ir.defined_func_mut(h).unwrap();
                let mut b = FunctionBuilder::new(f);
                let bb = b.create_block();
                b.switch_to_block(bb);
                let p0 = b.param(0);
                let c = b.const_int(TypeId::I64, 17);
                let sum = b.add(p0, c);
                b.ret(&[sum]);
                b.finish();
            }
            let outer = ir.define_function(outer_sym, sig.clone(), None);
            ir.defined_func_mut(outer).unwrap().meta.linkage = Linkage::Internal;
            {
                let f = ir.defined_func_mut(outer).unwrap();
                let mut b = FunctionBuilder::new(f);
                let bb = b.create_block();
                b.switch_to_block(bb);
                let p0 = b.param(0);
                let r = b.call(h, &[p0], TypeId::I64, None, None).unwrap();
                b.ret(&[r]);
                b.finish();
            }
            let entry = ir.define_function(entry_name, sig.clone(), None);
            {
                let f = ir.defined_func_mut(entry).unwrap();
                let mut b = FunctionBuilder::new(f);
                let bb = b.create_block();
                b.switch_to_block(bb);
                let p0 = b.param(0);
                let r = b.call(outer, &[p0], TypeId::I64, None, None).unwrap();
                b.ret(&[r]);
                b.finish();
            }
            LtoInputModule {
                crate_name: crate_name.to_owned(),
                is_local: false,
                ir,
                meta: WzModuleMeta {
                    module_name: format!("{crate_name}.cgu0"),
                    ..WzModuleMeta::default()
                },
            }
        };

        let mut inputs = vec![
            make_nested_mod("c0", "entry0"),
            make_nested_mod("c1", "entry1"),
        ];
        disambiguate_internal_symbols(&mut inputs);
        for im in &inputs {
            verify_module(&im.ir).expect("multi-round deduped module must verify");
        }
        assert_eq!(inputs[0].ir.functions.len(), 3);
        assert_eq!(inputs[1].ir.functions.len(), 1);
        assert_eq!(inputs[1].ir.extern_funcs.len(), 2);
        assert!(inputs[0].ir.functions[0].name.contains("__wzdedup"));
        assert!(inputs[0].ir.functions[1].name.contains("__wzdedup"));
        assert_eq!(
            inputs[0].ir.functions[0].meta.linkage,
            Linkage::External
        );
        assert_eq!(
            inputs[0].ir.functions[1].meta.linkage,
            Linkage::External
        );
    }

    #[test]
    fn dedup_ignores_unrelated_module_local_name_collision() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );
        let sym = "_RNvCs123_test10call_extfn";
        let make_caller = |crate_name: &str| {
            let mut ir = Module::new(target);
            let ext_fn = ir.declare_extern_func("shared_ext", sig.clone());
            let fid = ir.define_function(sym, sig.clone(), None);
            ir.defined_func_mut(fid).unwrap().meta.linkage = Linkage::Internal;
            {
                let f = ir.defined_func_mut(fid).unwrap();
                let mut b = FunctionBuilder::new(f);
                let bb = b.create_block();
                b.switch_to_block(bb);
                let p0 = b.param(0);
                let r = b.call(ext_fn, &[p0], TypeId::I64, None, None).unwrap();
                b.ret(&[r]);
                b.finish();
            }
            LtoInputModule {
                crate_name: crate_name.to_owned(),
                is_local: false,
                ir,
                meta: WzModuleMeta {
                    module_name: format!("{crate_name}.cgu0"),
                    ..WzModuleMeta::default()
                },
            }
        };
        let mut unrelated = Module::new(target);
        let local_fid = unrelated.define_function("shared_ext", sig.clone(), None);
        unrelated.defined_func_mut(local_fid).unwrap().meta.linkage = Linkage::Internal;
        {
            let f = unrelated.defined_func_mut(local_fid).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let c = b.const_int(TypeId::I64, 99);
            b.ret(&[c]);
            b.finish();
        }
        let m_unrelated = LtoInputModule {
            crate_name: "c2".to_owned(),
            is_local: false,
            ir: unrelated,
            meta: WzModuleMeta {
                module_name: "c2.cgu0".to_owned(),
                ..WzModuleMeta::default()
            },
        };

        let mut inputs = vec![make_caller("c0"), make_caller("c1"), m_unrelated];
        disambiguate_internal_symbols(&mut inputs);
        for im in &inputs {
            verify_module(&im.ir).expect("module must verify");
        }
        assert_eq!(inputs[0].ir.functions.len(), 1);
        assert_eq!(inputs[1].ir.functions.len(), 0);
        assert_eq!(inputs[1].ir.extern_funcs.len(), 2);
        assert!(inputs[0].ir.functions[0].name.contains("__wzdedup"));
        // Unrelated module's local `shared_ext` must be disambiguated so merging never
        // conflates `c0`/`c1`'s extern `shared_ext` with `c2`'s private definition.
        assert_ne!(inputs[2].ir.functions[0].name, "shared_ext");
    }

    #[test]
    fn global_extern_nounwind_rejects_conflicting_or_interposable_defs_and_propagates_multi_hop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(vec![], vec![], target.default_c_call_conv());

        // 1. Summary aggregation rejects symbols where any definition is non-nounwind or interposable.
        let s0 = ModuleSymbolSummary {
            module_name: "m0".to_owned(),
            defined_funcs: vec![
                "shared_ok".to_owned(),
                "shared_conflict".to_owned(),
                "shared_weak".to_owned(),
                "only_nw".to_owned(),
            ],
            extern_funcs: Vec::new(),
            defined_data: Vec::new(),
            used_symbols: Vec::new(),
            nounwind_funcs: vec![
                "shared_ok".to_owned(),
                "shared_conflict".to_owned(),
                "shared_weak".to_owned(),
                "only_nw".to_owned(),
            ],
        };
        let s1 = ModuleSymbolSummary {
            module_name: "m1".to_owned(),
            defined_funcs: vec![
                "shared_ok".to_owned(),
                "shared_conflict".to_owned(),
                "shared_weak".to_owned(),
            ],
            extern_funcs: Vec::new(),
            defined_data: Vec::new(),
            used_symbols: Vec::new(),
            // `shared_conflict` and `shared_weak` omitted (e.g. unwinding or WeakAny).
            nounwind_funcs: vec!["shared_ok".to_owned()],
        };
        let agg = compute_global_extern_nounwind(&[s0, s1]);
        assert!(agg.contains("shared_ok"));
        assert!(agg.contains("only_nw"));
        assert!(!agg.contains("shared_conflict"));
        assert!(!agg.contains("shared_weak"));

        // 2. Multi-hop fixed-point propagation across 3 partitions: top -> mid -> leaf.
        let mut p2 = Module::new(target);
        let leaf_id = p2.define_function("leaf_nw", sig.clone(), None);
        {
            let f = p2.defined_func_mut(leaf_id).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            b.ret(&[]);
            b.finish();
        }
        let mut p1 = Module::new(target);
        let p1_leaf = p1.declare_extern_func("leaf_nw", sig.clone());
        let mid_id = p1.define_function("mid_nw", sig.clone(), None);
        {
            let f = p1.defined_func_mut(mid_id).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            b.call(p1_leaf, &[], TypeId::VOID, None, None);
            b.ret(&[]);
            b.finish();
        }
        let mut p0 = Module::new(target);
        let p0_mid = p0.declare_extern_func("mid_nw", sig.clone());
        let top_id = p0.define_function("top_nw", sig.clone(), None);
        {
            let f = p0.defined_func_mut(top_id).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            b.call(p0_mid, &[], TypeId::VOID, None, None);
            b.ret(&[]);
            b.finish();
        }

        let empty_ext: FxHashSet<DataId> = FxHashSet::default();
        let empty_fn_sec: FxHashMap<FuncId, String> = FxHashMap::default();
        let empty_data_sec: FxHashMap<DataId, String> = FxHashMap::default();
        let mods = [&p0, &p1, &p2];
        let summaries = vec![
            ModuleSymbolSummary::from_ir("p0", &p0),
            ModuleSymbolSummary::from_ir("p1", &p1),
            ModuleSymbolSummary::from_ir("p2", &p2),
        ];
        assert_eq!(summaries[0].nounwind_funcs, Vec::<String>::new());
        assert_eq!(summaries[1].nounwind_funcs, Vec::<String>::new());
        assert_eq!(summaries[2].nounwind_funcs, vec!["leaf_nw".to_owned()]);

        let thin = WzThinData::build_with_imports(
            &["top_nw".to_owned()],
            summaries.clone(),
            |idx| {
                mods.get(idx)
                    .map(|m| (*m, &empty_ext, &empty_fn_sec, &empty_data_sec))
            },
            OptLevel::Aggressive,
        );
        let ext_nw = thin.extern_nounwind.expect("extern_nounwind must be populated");
        assert!(ext_nw.contains("leaf_nw"));
        assert!(ext_nw.contains("mid_nw"));
        assert!(ext_nw.contains("top_nw"));

        // 3. Wire-only conflicting module (no IR, omitted `mid_nw` from `nounwind_funcs`) blocks promotion.
        let mut with_wire_conflict = summaries;
        with_wire_conflict.push(ModuleSymbolSummary {
            module_name: "p3_wire".to_owned(),
            defined_funcs: vec!["mid_nw".to_owned()],
            extern_funcs: Vec::new(),
            defined_data: Vec::new(),
            used_symbols: Vec::new(),
            nounwind_funcs: Vec::new(),
        });
        let blocked = compute_global_extern_nounwind_fixed_point(
            &with_wire_conflict,
            |idx| mods.get(idx).copied(),
            3,
        );
        assert!(blocked.contains("leaf_nw"));
        assert!(!blocked.contains("mid_nw"));
        assert!(!blocked.contains("top_nw"));
    }

    #[test]
    fn cross_partition_immutable_rodata_import_and_rejections() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(vec![], vec![TypeId::I64], target.default_c_call_conv());

        // Partition 0 defines one eligible table (`ESCAPE`) plus 6 ineligible globals.
        let mut p0 = Module::new(target);
        let escape_bytes: Vec<u8> = (0u8..=255).collect();
        let esc0 = p0.add_data_object("ESCAPE", 16, DataSection::Rodata, escape_bytes.clone());
        p0.data_objects[esc0.index()].linkage = Linkage::External;

        let conf0 = p0.add_data_object("CONFLICT", 4, DataSection::Rodata, vec![1, 2, 3, 4]);
        p0.data_objects[conf0.index()].linkage = Linkage::External;

        let weak0 = p0.add_data_object("WEAK_ANY_RO", 4, DataSection::Rodata, vec![5, 6, 7, 8]);
        p0.data_objects[weak0.index()].linkage = Linkage::WeakAny;

        let writ0 = p0.add_data_object("WRITABLE_RO", 4, DataSection::Rodata, vec![1, 1, 1, 1]);
        p0.data_objects[writ0.index()].linkage = Linkage::External;
        p0.data_objects[writ0.index()].writable = true;

        let big0 = p0.add_data_object(
            "OVERSIZED_RO",
            4,
            DataSection::Rodata,
            vec![7u8; MAX_CROSS_PARTITION_RODATA_BYTES + 1],
        );
        p0.data_objects[big0.index()].linkage = Linkage::External;

        let reloc0 = p0.add_data_object("RELOC_RO", 8, DataSection::Rodata, vec![0u8; 8]);
        p0.data_objects[reloc0.index()].linkage = Linkage::External;
        p0.data_objects[reloc0.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Data(esc0), 0));

        let sec0 = p0.add_data_object("LINK_SEC_RO", 4, DataSection::Rodata, vec![9, 9, 9, 9]);
        p0.data_objects[sec0.index()].linkage = Linkage::External;

        let mut meta0 = WzModuleMeta {
            module_name: "p0".to_owned(),
            ..WzModuleMeta::default()
        };
        meta0.data_link_sections.insert(sec0, "__TEXT,__custom".to_owned());

        // Partition 1 defines a conflicting `CONFLICT` payload and extern declarations
        // referencing all 7 symbols, plus one live function reading `ESCAPE` and one dead
        // internal function (to verify mid-LTO `gc_dead_module_items` preserves `ESCAPE`).
        let mut p1 = Module::new(target);
        let conf1 = p1.add_data_object("CONFLICT", 4, DataSection::Rodata, vec![9, 9, 9, 9]);
        p1.data_objects[conf1.index()].linkage = Linkage::External;

        let mut meta1 = WzModuleMeta {
            module_name: "p1".to_owned(),
            ..WzModuleMeta::default()
        };
        let mut ext_ids = FxHashMap::default();
        for name in [
            "ESCAPE",
            "WEAK_ANY_RO",
            "WRITABLE_RO",
            "OVERSIZED_RO",
            "RELOC_RO",
            "LINK_SEC_RO",
        ] {
            let did = p1.add_data_object(name, 1, DataSection::Rodata, Vec::new());
            p1.data_objects[did.index()].linkage = Linkage::External;
            meta1.extern_data.insert(did);
            ext_ids.insert(name, did);
        }
        let esc1 = ext_ids["ESCAPE"];
        let reader_id = p1.define_function("read_escape", sig.clone(), None);
        {
            let f = p1.defined_func_mut(reader_id).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p = b.addr_of_data(esc1);
            let v = b.load(p, TypeId::I8, 1);
            let ext = b.cast(Opcode::ZExt, v, TypeId::I64);
            b.ret(&[ext]);
            b.finish();
        }
        let dead_id = p1.define_function("dead_local", sig, None);
        p1.defined_func_mut(dead_id).unwrap().meta.linkage = Linkage::Internal;
        {
            let f = p1.defined_func_mut(dead_id).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let z = b.const_int(TypeId::I64, 0);
            b.ret(&[z]);
            b.finish();
        }

        // Partition 2 declares `CONFLICT` as extern so we confirm conflict poisons import.
        let mut p2 = Module::new(target);
        let conf2 = p2.add_data_object("CONFLICT", 4, DataSection::Rodata, Vec::new());
        p2.data_objects[conf2.index()].linkage = Linkage::External;
        let mut meta2 = WzModuleMeta {
            module_name: "p2".to_owned(),
            ..WzModuleMeta::default()
        };
        meta2.extern_data.insert(conf2);

        let mut parts = vec![(p0, meta0), (p1, meta1), (p2, meta2)];
        let imported = import_immutable_rodata_into_partitions(&mut parts);
        assert_eq!(imported, 1, "only ESCAPE is eligible for cross-partition rodata import");

        // Check `ESCAPE` in partition 1.
        let esc_obj = &parts[1].0.data_objects[esc1.index()];
        assert_eq!(esc_obj.linkage, Linkage::AvailableExternally);
        assert_eq!(esc_obj.section, DataSection::Rodata);
        assert!(!esc_obj.writable);
        assert_eq!(esc_obj.align, 16);
        assert_eq!(esc_obj.bytes, escape_bytes);
        assert!(parts[1].1.extern_data.contains(&esc1));

        // Check rejected symbols remained empty External declarations.
        for name in [
            "WEAK_ANY_RO",
            "WRITABLE_RO",
            "OVERSIZED_RO",
            "RELOC_RO",
            "LINK_SEC_RO",
        ] {
            let did = ext_ids[name];
            let obj = &parts[1].0.data_objects[did.index()];
            assert!(obj.bytes.is_empty(), "{name} must not be imported");
            assert_eq!(obj.linkage, Linkage::External, "{name} must stay External");
        }
        let conf2_obj = &parts[2].0.data_objects[conf2.index()];
        assert!(conf2_obj.bytes.is_empty(), "conflicting rodata must not be imported");
        assert_eq!(conf2_obj.linkage, Linkage::External);

        // Mid-LTO GC drops `dead_local` and compacts partition 1, yet MUST keep `ESCAPE` bytes.
        {
            let (ref mut ir1, ref mut meta1) = parts[1];
            gc_dead_module_items(ir1, meta1, None);
        }
        verify_module(&parts[1].0).expect("compacted partition 1 must verify");
        assert!(!parts[1].0.functions.iter().any(|f| f.name == "dead_local"));
        let (esc_idx, esc_after_gc) = parts[1]
            .0
            .data_objects
            .iter()
            .enumerate()
            .find(|(_, d)| d.name == "ESCAPE")
            .expect("ESCAPE must survive mid-LTO GC");
        assert_eq!(esc_after_gc.linkage, Linkage::AvailableExternally);
        assert_eq!(esc_after_gc.bytes, escape_bytes);
        assert!(parts[1].1.extern_data.contains(&DataId::from_usize(esc_idx)));

        // Tables up to 2048 bytes (such as `blake3`'s 896-byte `MSG_SCHEDULE`) must import.
        let msg_schedule_bytes: Vec<u8> = (0..896).map(|i| (i % 251) as u8).collect();
        let mut t0 = Module::new(target);
        let ms0 = t0.add_data_object("MSG_SCHEDULE", 16, DataSection::Rodata, msg_schedule_bytes.clone());
        t0.data_objects[ms0.index()].linkage = Linkage::External;
        let mut t1 = Module::new(target);
        let ms1 = t1.add_data_object("MSG_SCHEDULE", 1, DataSection::Rodata, Vec::new());
        t1.data_objects[ms1.index()].linkage = Linkage::External;
        let mut tm1 = WzModuleMeta {
            module_name: "t1".to_owned(),
            ..WzModuleMeta::default()
        };
        tm1.extern_data.insert(ms1);
        let mut tparts = vec![
            (
                t0,
                WzModuleMeta {
                    module_name: "t0".to_owned(),
                    ..WzModuleMeta::default()
                },
            ),
            (t1, tm1),
        ];
        assert_eq!(import_immutable_rodata_into_partitions(&mut tparts), 1);
        assert_eq!(tparts[1].0.data_objects[ms1.index()].bytes, msg_schedule_bytes);
        assert_eq!(
            tparts[1].0.data_objects[ms1.index()].linkage,
            Linkage::AvailableExternally
        );
    }

    #[test]
    fn post_promotion_internal_drop_propagates_extern_nounwind() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(vec![], vec![], target.default_c_call_conv());

        // Single module mirroring `RawVec<u8>::drop` starting as `Linkage::Internal`,
        // called by 4 separate external entry points so `split_oversized_modules` promotes it
        // to `Linkage::External` across partitions.
        let mut ir = Module::new(target);
        let dealloc = ir.declare_extern_func(
            "__rust_dealloc",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![],
                CallingConv::C,
            ),
        );
        let raw_vec_drop = ir.define_function("_RNvCs1_5alloc7raw_vec4drop", sig.clone(), None);
        ir.defined_func_mut(raw_vec_drop).unwrap().meta.linkage = Linkage::Internal;
        {
            let f = ir.defined_func_mut(raw_vec_drop).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let nullp = b.const_zero(TypeId::PTR);
            let one = b.const_int(TypeId::I64, 1);
            b.call(dealloc, &[nullp, one, one], TypeId::VOID, None, None);
            b.ret(&[]);
            b.finish();
        }
        for i in 0..4 {
            let cid = ir.define_function(format!("drop_caller_{i}"), sig.clone(), None);
            let f = ir.defined_func_mut(cid).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            b.call(raw_vec_drop, &[], TypeId::VOID, None, None);
            b.ret(&[]);
            b.finish();
        }

        // Pre-promotion summary omits Internal `raw_vec_drop`.
        let pre_summary = ModuleSymbolSummary::from_ir("pre", &ir);
        assert!(
            !pre_summary
                .nounwind_funcs
                .iter()
                .any(|s| s.contains("raw_vec4drop")),
            "Internal function must be absent from pre-promotion nounwind summary"
        );

        let chunks = split_oversized_modules(
            vec![LtoInputModule {
                crate_name: "alloc".to_owned(),
                is_local: false,
                ir,
                meta: WzModuleMeta {
                    module_name: "alloc.cgu0".to_owned(),
                    ..WzModuleMeta::default()
                },
            }],
            2,
            10_000,
        );
        assert!(chunks.len() >= 2);
        let parts: Vec<(Module, WzModuleMeta)> =
            chunks.into_iter().map(|c| (c.ir, c.meta)).collect();
        let ext_nw = recompute_partitions_extern_nounwind(&parts, &[], 8)
            .expect("post-promotion extern_nounwind must be populated");
        assert!(
            ext_nw.iter().any(|s| s.starts_with("__wz_sfn_")),
            "promoted RawVec::drop must appear in post-promotion extern_nounwind: {ext_nw:?}"
        );
        for i in 0..4 {
            assert!(
                ext_nw.contains(&format!("drop_caller_{i}")),
                "caller drop_caller_{i} must receive propagated nounwind"
            );
        }

        // Verify a 5-hop cross-partition chain (`h0 -> h1 -> h2 -> h3 -> h4 -> leaf`) converges.
        let mut chain_parts: Vec<(Module, WzModuleMeta)> = Vec::new();
        for i in 0..6 {
            let mut m = Module::new(target);
            let name = if i == 5 {
                "chain_leaf".to_owned()
            } else {
                format!("chain_h{i}")
            };
            let next_opt = (i < 5).then(|| {
                let next_name = if i + 1 == 5 {
                    "chain_leaf".to_owned()
                } else {
                    format!("chain_h{}", i + 1)
                };
                m.declare_extern_func(next_name, sig.clone())
            });
            let fid = m.define_function(name, sig.clone(), None);
            {
                let f = m.defined_func_mut(fid).unwrap();
                let mut b = FunctionBuilder::new(f);
                let bb = b.create_block();
                b.switch_to_block(bb);
                if let Some(next_fid) = next_opt {
                    b.call(next_fid, &[], TypeId::VOID, None, None);
                }
                b.ret(&[]);
                b.finish();
            }
            chain_parts.push((
                m,
                WzModuleMeta {
                    module_name: format!("chain_p{i}"),
                    ..WzModuleMeta::default()
                },
            ));
        }
        let chain_nw = recompute_partitions_extern_nounwind(&chain_parts, &[], 8)
            .expect("chain extern_nounwind must be populated");
        for name in [
            "chain_leaf",
            "chain_h4",
            "chain_h3",
            "chain_h2",
            "chain_h1",
            "chain_h0",
        ] {
            assert!(chain_nw.contains(name), "missing {name} in {chain_nw:?}");
        }
    }

    #[test]
    fn post_pre_lto_dedup_identical_functions_merges_wzm_and_distinct_non_addrsig_and_preserves_addrsig() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );

        let build_helper = |ir: &mut Module, name: &str, addend: u128, addr_sig: bool| -> FuncId {
            let fid = ir.define_function(name, sig.clone(), None);
            let f = ir.defined_func_mut(fid).unwrap();
            f.meta.linkage = Linkage::Internal;
            f.meta.address_significant = addr_sig;
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            let c = b.const_int(TypeId::I64, addend);
            let sum = b.add(p0, c);
            b.ret(&[sum]);
            b.finish();
            fid
        };
        let build_entry = |ir: &mut Module, name: &str, callees: &[FuncId]| {
            let eid = ir.define_function(name, sig.clone(), None);
            let f = ir.defined_func_mut(eid).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let mut acc = b.param(0);
            for &cal in callees {
                acc = b.call(cal, &[acc], TypeId::I64, None, None).unwrap();
            }
            b.ret(&[acc]);
            b.finish();
        };

        // Module 0: same-name `drop_same` (addr_sig=true), distinct `drop_a` (addr_sig=false),
        // distinct `sig_a` (addr_sig=true), plus a dead function stripped before dedup.
        let mut m0 = Module::new(target);
        let m0_same = build_helper(&mut m0, "_RNvCs1_test9drop_same", 7, true);
        let m0_da = build_helper(&mut m0, "_RNvCs1_test6drop_a", 13, false);
        let m0_sa = build_helper(&mut m0, "_RNvCs1_test5sig_a", 29, true);
        let _m0_dead = build_helper(&mut m0, "_RNvCs1_test4dead", 13, false);
        build_entry(&mut m0, "entry0", &[m0_same, m0_da, m0_sa]);

        // Module 1: colliding `drop_same` (addr_sig=true), TWO distinct non-addr_sig copies
        // (`drop_b`, `drop_c` matching `drop_a` — only one may redirect to avoid duplicate
        // ExternFunc symbols inside m1), and distinct `sig_b` (addr_sig=true, MUST NOT merge).
        let mut m1 = Module::new(target);
        let m1_same = build_helper(&mut m1, "_RNvCs1_test9drop_same", 7, true);
        let m1_db = build_helper(&mut m1, "_RNvCs1_test6drop_b", 13, false);
        let m1_dc = build_helper(&mut m1, "_RNvCs1_test6drop_c", 13, false);
        let m1_sb = build_helper(&mut m1, "_RNvCs1_test5sig_b", 29, true);
        build_entry(&mut m1, "entry1", &[m1_same, m1_db, m1_dc, m1_sb]);

        let roots: HashSet<String> = ["entry0".to_owned(), "entry1".to_owned()]
            .into_iter()
            .collect();
        let inputs = vec![
            LtoInputModule {
                crate_name: "c0".to_owned(),
                is_local: false,
                ir: m0,
                meta: WzModuleMeta {
                    module_name: "c0.0".to_owned(),
                    ..WzModuleMeta::default()
                },
            },
            LtoInputModule {
                crate_name: "c1".to_owned(),
                is_local: false,
                ir: m1,
                meta: WzModuleMeta {
                    module_name: "c1.0".to_owned(),
                    ..WzModuleMeta::default()
                },
            },
        ];

        // 1. `select_reachable_modules_with_dedup(..., false)` drops dead function and
        //    disambiguates `drop_same` with `__wzm` without premature dedup.
        let mut reachable = select_reachable_modules_with_dedup(inputs, &roots, false);
        assert!(
            reachable
                .iter()
                .all(|m| m.ir.functions.iter().all(|f| !f.name.contains("dead")))
        );
        assert!(
            reachable[0]
                .ir
                .functions
                .iter()
                .any(|f| f.name.contains("drop_same__wzm"))
        );
        assert!(
            reachable[1]
                .ir
                .functions
                .iter()
                .any(|f| f.name.contains("drop_same__wzm"))
        );

        // 2. Post-opt `dedup_identical_functions` merges `__wzm`-disambiguated `drop_same`
        //    and one of `{drop_b, drop_c}` into `drop_a`, keeps `sig_a`/`sig_b` separate,
        //    and never emits duplicate ExternFunc names in `m1`.
        let removed = dedup_identical_functions(&mut reachable);
        assert_eq!(removed, 2, "expected drop_same + one of drop_b/drop_c to merge");
        for im in &reachable {
            verify_module(&im.ir).expect("post-dedup module must verify");
            let mut ext_names = FxHashSet::default();
            for e in &im.ir.extern_funcs {
                assert!(
                    ext_names.insert(e.name.as_str()),
                    "duplicate extern symbol `{}` in {}",
                    e.name,
                    im.meta.module_name
                );
            }
        }
        assert_eq!(
            reachable[0]
                .ir
                .functions
                .iter()
                .filter(|f| f.name.starts_with("__wzdedup_")
                    && f.meta.linkage == Linkage::External
                    && f.meta.visibility == Visibility::Hidden)
                .count(),
            2
        );
        assert!(
            reachable[0]
                .ir
                .functions
                .iter()
                .any(|f| f.name == "_RNvCs1_test5sig_a" && f.meta.linkage == Linkage::Internal)
        );
        assert!(
            reachable[1]
                .ir
                .functions
                .iter()
                .any(|f| f.name == "_RNvCs1_test5sig_b" && f.meta.linkage == Linkage::Internal)
        );

        let (merged, _) = merge_lto_modules(reachable, Some(&roots)).unwrap();
        verify_module(&merged).expect("merged post-dedup module must verify");
        assert!(merged.extern_funcs.is_empty());
    }

    #[test]
    fn mark_non_addr_taken_functions_unnamed_addr_preserves_all_addr_takes() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );
        let mk_fn = |ir: &mut Module, name: &str| -> FuncId {
            let fid = ir.define_function(name, sig.clone(), None);
            let f = ir.defined_func_mut(fid).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p = b.param(0);
            b.ret(&[p]);
            b.finish();
            fid
        };

        // Module 0: defines candidate functions covering every pinning category.
        let mut m0 = Module::new(target);
        let _direct = mk_fn(&mut m0, "_RNvCs1_test6direct");
        let _ext_addr = mk_fn(&mut m0, "_RNvCs1_test8ext_addr");
        let reloc_fn = mk_fn(&mut m0, "_RNvCs1_test8reloc_fn");
        let alias_tgt = mk_fn(&mut m0, "_RNvCs1_test9alias_tgt");
        let _root_fn = mk_fn(&mut m0, "_RNvCs1_test7root_fn");
        let _c_abi = mk_fn(&mut m0, "c_abi_fn");
        let _lp_fn = mk_fn(&mut m0, "_RNvCs1_test5lp_fn");

        m0.add_alias(
            "_RNvCs1_test10alias_name",
            alias_tgt,
            Linkage::External,
            Visibility::Default,
        );
        let did = m0.add_data_object("tbl", 8, DataSection::Rodata, vec![0u8; 8]);
        m0.data_objects[did.index()].relocs.push(DataReloc {
            offset: 0,
            target: GlobalRef::Func(reloc_fn),
            addend: 0,
            kind: wz_ir::DataRelocKind::AbsPtr,
        });
        // Direct call must NOT pin `_RNvCs1_test6direct`.
        let direct_fid = m0
            .functions
            .iter()
            .find(|f| f.name == "_RNvCs1_test6direct")
            .unwrap()
            .id;
        let caller = m0.define_function("_RNvCs1_test6caller", sig.clone(), None);
        {
            let f = m0.defined_func_mut(caller).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p = b.param(0);
            let r = b.call(direct_fid, &[p], TypeId::I64, None, None).unwrap();
            b.ret(&[r]);
            b.finish();
        }

        // Module 1: takes the address of `_RNvCs1_test8ext_addr` via an `ExternFunc`
        // and references `_RNvCs1_test5lp_fn` in a `LandingPad` catch clause.
        let mut m1 = Module::new(target);
        let ext_addr_ref = m1.declare_extern_func("_RNvCs1_test8ext_addr", sig.clone());
        let lp_ref = m1.declare_extern_func("_RNvCs1_test5lp_fn", sig.clone());
        let pers = m1.declare_extern_func("rust_eh_personality", sig.clone());
        let taker = m1.define_function("entry_taker", sig.clone(), None);
        {
            let f = m1.defined_func_mut(taker).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let _fp = b.addr_of_func(ext_addr_ref);
            let p = b.param(0);
            let lp_bb = b.create_block();
            b.ret(&[p]);
            b.finish();
            f.aux_eh.push(EhAux::LandingPad {
                personality: pers,
                is_cleanup: false,
                clauses: vec![EhClause::Catch(GlobalRef::Func(lp_ref))],
            });
            let (os, ol) = f.push_operands(&[]);
            f.append_inst(
                lp_bb,
                wz_ir::Inst {
                    op: Opcode::LandingPad,
                    flags: InstFlags::NONE,
                    result: ValueId::INVALID,
                    ops_start: os,
                    ops_len: ol,
                    aux: 0,
                },
            );
        }

        let mut inputs = vec![
            LtoInputModule {
                crate_name: "c0".to_owned(),
                is_local: false,
                ir: m0,
                meta: WzModuleMeta {
                    module_name: "c0.0".to_owned(),
                    ..WzModuleMeta::default()
                },
            },
            LtoInputModule {
                crate_name: "c1".to_owned(),
                is_local: false,
                ir: m1,
                meta: WzModuleMeta {
                    module_name: "c1.0".to_owned(),
                    ..WzModuleMeta::default()
                },
            },
        ];
        let mut ext_roots = FxHashSet::default();
        ext_roots.insert("_RNvCs1_test7root_fn".to_owned());

        let marked = mark_non_addr_taken_functions_unnamed_addr(&mut inputs, &ext_roots);
        assert_eq!(marked, 2, "only direct + caller should lose addr-sig");

        let addr_sig_of = |name: &str| {
            inputs[0]
                .ir
                .functions
                .iter()
                .find(|f| f.name == name)
                .unwrap()
                .meta
                .address_significant
        };
        assert!(!addr_sig_of("_RNvCs1_test6direct"));
        assert!(!addr_sig_of("_RNvCs1_test6caller"));
        assert!(addr_sig_of("_RNvCs1_test8ext_addr"));
        assert!(addr_sig_of("_RNvCs1_test8reloc_fn"));
        assert!(addr_sig_of("_RNvCs1_test9alias_tgt"));
        assert!(addr_sig_of("_RNvCs1_test7root_fn"));
        assert!(addr_sig_of("c_abi_fn"));
        assert!(addr_sig_of("_RNvCs1_test5lp_fn"));
    }

    #[test]
    fn dedup_cross_partition_rodata_dedups_anonymous_and_preserves_user_and_used() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let ro_payload: Vec<u8> = (0u8..32).collect();
        let vtable_payload: Vec<u8> = (100u8..124).collect();
        let user_payload: Vec<u8> = (40u8..72).collect();
        let used_payload: Vec<u8> = (80u8..112).collect();
        let tiny_payload: Vec<u8> = vec![1, 2, 3, 4, 5, 6, 7];

        let mut p0 = Module::new(target);
        let p0_ro = p0.add_data_object("__wz_rodata_a", 8, DataSection::Rodata, ro_payload.clone());
        let p0_vt =
            p0.add_data_object("__wz_vtable_a", 8, DataSection::Rodata, vtable_payload.clone());
        let p0_user = p0.add_data_object("MY_STATIC", 8, DataSection::Rodata, user_payload.clone());
        let p0_used =
            p0.add_data_object("__wz_lut_used", 8, DataSection::Rodata, used_payload.clone());
        let p0_tiny =
            p0.add_data_object("__wz_str_tiny", 1, DataSection::Rodata, tiny_payload.clone());
        for did in [p0_ro, p0_vt, p0_user, p0_used, p0_tiny] {
            p0.data_objects[did.index()].linkage = Linkage::Internal;
        }
        let mut m0 = WzModuleMeta::default();
        m0.used_symbols.push("__wz_lut_used".to_owned());

        let mut p1 = Module::new(target);
        let p1_ro =
            p1.add_data_object("__wz_rodata_b", 16, DataSection::Rodata, ro_payload.clone());
        let p1_vt =
            p1.add_data_object("__wz_vtable_b", 8, DataSection::Rodata, vtable_payload.clone());
        let p1_user = p1.add_data_object("MY_STATIC", 8, DataSection::Rodata, user_payload);
        let p1_used = p1.add_data_object("__wz_lut_used", 8, DataSection::Rodata, used_payload);
        let p1_tiny = p1.add_data_object("__wz_str_tiny", 1, DataSection::Rodata, tiny_payload);
        for did in [p1_ro, p1_vt, p1_user, p1_used, p1_tiny] {
            p1.data_objects[did.index()].linkage = Linkage::Internal;
        }
        let m1 = WzModuleMeta::default();

        let mut partitions = vec![(p0, m0), (p1, m1)];
        let deduped = dedup_cross_partition_rodata(&mut partitions);
        assert_eq!(deduped, 2, "expected __wz_rodata and __wz_vtable to dedup");

        // Canonical copies in partition 0 are hidden External with max alignment.
        let can_ro = &partitions[0].0.data_objects[p0_ro.index()];
        assert!(can_ro.name.starts_with("__wz_shrod_"));
        assert_eq!(can_ro.linkage, Linkage::External);
        assert_eq!(can_ro.visibility, Visibility::Hidden);
        assert_eq!(can_ro.align, 16);
        assert!(!partitions[0].1.extern_data.contains(&p0_ro));

        let can_vt = &partitions[0].0.data_objects[p0_vt.index()];
        assert!(can_vt.name.starts_with("__wz_shrod_"));
        assert_eq!(can_vt.linkage, Linkage::External);
        assert_eq!(can_vt.visibility, Visibility::Hidden);

        // Duplicate copies in partition 1 remain AvailableExternally with bytes intact until demote.
        let dup_ro = &partitions[1].0.data_objects[p1_ro.index()];
        assert_eq!(dup_ro.name, can_ro.name);
        assert_eq!(dup_ro.linkage, Linkage::AvailableExternally);
        assert_eq!(dup_ro.visibility, Visibility::Hidden);
        assert_eq!(dup_ro.align, 16);
        assert_eq!(dup_ro.bytes, ro_payload);
        assert!(partitions[1].1.extern_data.contains(&p1_ro));

        let dup_vt = &partitions[1].0.data_objects[p1_vt.index()];
        assert_eq!(dup_vt.name, can_vt.name);
        assert_eq!(dup_vt.linkage, Linkage::AvailableExternally);
        assert_eq!(dup_vt.bytes, vtable_payload);
        assert!(partitions[1].1.extern_data.contains(&p1_vt));

        // User static, used LUT, and tiny <8B object are preserved untouched.
        assert_eq!(
            partitions[0].0.data_objects[p0_user.index()].linkage,
            Linkage::Internal
        );
        assert_eq!(
            partitions[1].0.data_objects[p1_user.index()].name,
            "MY_STATIC"
        );
        assert_eq!(
            partitions[0].0.data_objects[p0_used.index()].linkage,
            Linkage::Internal
        );
        assert_eq!(
            partitions[1].0.data_objects[p1_used.index()].linkage,
            Linkage::Internal
        );
        assert_eq!(
            partitions[1].0.data_objects[p1_tiny.index()].linkage,
            Linkage::Internal
        );

        // Simulate pre-emission `demote_available_externally_in_place` and verify cleanly.
        for d in &mut partitions[1].0.data_objects {
            if d.linkage == Linkage::AvailableExternally {
                d.bytes.clear();
                d.relocs.clear();
                d.linkage = Linkage::External;
            }
        }
        assert!(partitions[1].0.data_objects[p1_ro.index()].bytes.is_empty());
        assert_eq!(
            partitions[1].0.data_objects[p1_ro.index()].linkage,
            Linkage::External
        );
        assert!(partitions[1].1.extern_data.contains(&p1_ro));
        verify_module(&partitions[0].0).expect("partition 0 must verify");
        verify_module(&partitions[1].0).expect("partition 1 must verify");
    }

    #[test]
    fn partition_modules_balanced_does_not_clump_small_functions_with_giant_fn() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(vec![], vec![TypeId::I64], target.default_c_call_conv());

        // One giant function (~4000 insts) in crate A.
        let mut inputs: Vec<LtoInputModule> = Vec::new();
        {
            let mut ir = Module::new(target);
            let fid = ir.define_function("giant_fn", sig.clone(), None);
            let f = ir.defined_func_mut(fid).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let mut acc = b.const_int(TypeId::I64, 1);
            let one = b.const_int(TypeId::I64, 1);
            for _ in 0..4000 {
                acc = b.add(acc, one);
            }
            b.ret(&[acc]);
            b.finish();
            inputs.push(LtoInputModule {
                crate_name: "giant_crate".to_owned(),
                is_local: false,
                ir,
                meta: WzModuleMeta {
                    module_name: "giant_crate.cgu0".to_owned(),
                    ..WzModuleMeta::default()
                },
            });
        }

        // 1600 small functions across 16 same-crate CGUs (100 fns each) in crate B.
        for cgu in 0..16 {
            let mut ir = Module::new(target);
            for i in 0..100 {
                let fid = ir.define_function(format!("small_{cgu}_{i}"), sig.clone(), None);
                let f = ir.defined_func_mut(fid).unwrap();
                let mut b = FunctionBuilder::new(f);
                let bb = b.create_block();
                b.switch_to_block(bb);
                let c = b.const_int(TypeId::I64, (cgu * 100 + i) as u128);
                b.ret(&[c]);
                b.finish();
            }
            inputs.push(LtoInputModule {
                crate_name: "small_crate".to_owned(),
                is_local: false,
                ir,
                meta: WzModuleMeta {
                    module_name: format!("small_crate.cgu{cgu}"),
                    ..WzModuleMeta::default()
                },
            });
        }

        let parts = partition_modules_balanced(inputs, 8).unwrap();
        assert_eq!(parts.len(), 8);
        let max_fns = parts.iter().map(|(ir, _)| ir.functions.len()).max().unwrap();
        assert!(
            max_fns <= 500,
            "expected balanced function counts across partitions, got max_fns={max_fns} (counts={:?})",
            parts.iter().map(|(ir, _)| ir.functions.len()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn dedup_cross_partition_rodata_handles_8byte_and_data_rel_ro_soundly() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let eight_bytes = vec![10u8, 20, 30, 40, 50, 60, 70, 80];
        let ptr_table_bytes = vec![0u8; 16];

        let mut p0 = Module::new(target);
        let p0_fn_a = p0.declare_extern_func(
            "canon_drop_a",
            Signature::new(vec![], vec![], CallingConv::C),
        );
        let p0_fn_b = p0.declare_extern_func(
            "canon_drop_b",
            Signature::new(vec![], vec![], CallingConv::C),
        );
        let p0_ext_str = p0.add_data_object("canon_file_str", 1, DataSection::Rodata, Vec::new());
        let p0_local_str =
            p0.add_data_object("__wz_str_local_only", 1, DataSection::Rodata, b"abc\0".to_vec());
        p0.data_objects[p0_local_str.index()].linkage = Linkage::Internal;

        let p0_8b =
            p0.add_data_object("__wz_rodata_8b_a", 8, DataSection::Rodata, eight_bytes.clone());
        let p0_vt_ok =
            p0.add_data_object("__wz_vtable_ok_a", 8, DataSection::Rodata, ptr_table_bytes.clone());
        let p0_loc_ok =
            p0.add_data_object("__wz_rodata_loc_a", 8, DataSection::Rodata, ptr_table_bytes.clone());
        let p0_loc_local =
            p0.add_data_object("__wz_rodata_lcl_a", 8, DataSection::Rodata, ptr_table_bytes.clone());
        let p0_self_cyc =
            p0.add_data_object("__wz_vtable_cyc_a", 8, DataSection::Rodata, ptr_table_bytes.clone());
        let p0_diff_rel =
            p0.add_data_object("__wz_vtable_diff_a", 8, DataSection::Rodata, ptr_table_bytes.clone());
        let p0_anon_rel =
            p0.add_data_object("anon.relro_a", 8, DataSection::Rodata, ptr_table_bytes.clone());
        let p0_weak_rel =
            p0.add_data_object("__wz_vtable_weak_a", 8, DataSection::Rodata, ptr_table_bytes.clone());
        let p0_writ_rel =
            p0.add_data_object("__wz_vtable_writ_a", 8, DataSection::Rodata, ptr_table_bytes.clone());
        let p0_oob_rel =
            p0.add_data_object("__wz_vtable_oob_a", 8, DataSection::Rodata, ptr_table_bytes.clone());
        for did in [
            p0_8b,
            p0_vt_ok,
            p0_loc_ok,
            p0_loc_local,
            p0_self_cyc,
            p0_diff_rel,
            p0_anon_rel,
            p0_weak_rel,
            p0_writ_rel,
            p0_oob_rel,
        ] {
            p0.data_objects[did.index()].linkage = Linkage::Internal;
        }
        p0.data_objects[p0_weak_rel.index()].linkage = Linkage::WeakOdr;
        p0.data_objects[p0_writ_rel.index()].writable = true;
        p0.data_objects[p0_vt_ok.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Func(p0_fn_a), 0));
        p0.data_objects[p0_vt_ok.index()]
            .relocs
            .push(DataReloc::abs_ptr(8, GlobalRef::Data(p0_ext_str), 4));
        p0.data_objects[p0_loc_ok.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Data(p0_ext_str), 0));
        p0.data_objects[p0_loc_local.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Data(p0_local_str), 0));
        p0.data_objects[p0_self_cyc.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Data(p0_self_cyc), 0));
        p0.data_objects[p0_diff_rel.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Func(p0_fn_a), 0));
        p0.data_objects[p0_anon_rel.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Func(p0_fn_a), 0));
        p0.data_objects[p0_weak_rel.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Func(p0_fn_a), 0));
        p0.data_objects[p0_writ_rel.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Func(p0_fn_a), 0));
        p0.data_objects[p0_oob_rel.index()]
            .relocs
            .push(DataReloc::abs_ptr(12, GlobalRef::Func(p0_fn_a), 0));
        let mut m0 = WzModuleMeta::default();
        m0.extern_data.insert(p0_ext_str);

        let mut p1 = Module::new(target);
        let p1_fn_a = p1.declare_extern_func(
            "canon_drop_a",
            Signature::new(vec![], vec![], CallingConv::C),
        );
        let p1_fn_b = p1.declare_extern_func(
            "canon_drop_b",
            Signature::new(vec![], vec![], CallingConv::C),
        );
        let p1_ext_str = p1.add_data_object("canon_file_str", 1, DataSection::Rodata, Vec::new());
        let p1_local_str =
            p1.add_data_object("__wz_str_local_only", 1, DataSection::Rodata, b"abc\0".to_vec());
        p1.data_objects[p1_local_str.index()].linkage = Linkage::Internal;

        let p1_8b = p1.add_data_object("__wz_rodata_8b_b", 8, DataSection::Rodata, eight_bytes);
        let p1_vt_ok =
            p1.add_data_object("__wz_vtable_ok_b", 16, DataSection::Rodata, ptr_table_bytes.clone());
        let p1_loc_ok =
            p1.add_data_object("__wz_rodata_loc_b", 8, DataSection::Rodata, ptr_table_bytes.clone());
        let p1_loc_local =
            p1.add_data_object("__wz_rodata_lcl_b", 8, DataSection::Rodata, ptr_table_bytes.clone());
        let p1_self_cyc =
            p1.add_data_object("__wz_vtable_cyc_b", 8, DataSection::Rodata, ptr_table_bytes.clone());
        let p1_diff_rel =
            p1.add_data_object("__wz_vtable_diff_b", 8, DataSection::Rodata, ptr_table_bytes.clone());
        let p1_anon_rel =
            p1.add_data_object("anon.relro_b", 8, DataSection::Rodata, ptr_table_bytes.clone());
        let p1_weak_rel =
            p1.add_data_object("__wz_vtable_weak_b", 8, DataSection::Rodata, ptr_table_bytes.clone());
        let p1_writ_rel =
            p1.add_data_object("__wz_vtable_writ_b", 8, DataSection::Rodata, ptr_table_bytes.clone());
        let p1_oob_rel =
            p1.add_data_object("__wz_vtable_oob_b", 8, DataSection::Rodata, ptr_table_bytes);
        for did in [
            p1_8b,
            p1_vt_ok,
            p1_loc_ok,
            p1_loc_local,
            p1_self_cyc,
            p1_diff_rel,
            p1_anon_rel,
            p1_weak_rel,
            p1_writ_rel,
            p1_oob_rel,
        ] {
            p1.data_objects[did.index()].linkage = Linkage::Internal;
        }
        p1.data_objects[p1_weak_rel.index()].linkage = Linkage::WeakOdr;
        p1.data_objects[p1_writ_rel.index()].writable = true;
        // Intentionally insert relocs in reversed order to verify canonical sorting.
        p1.data_objects[p1_vt_ok.index()]
            .relocs
            .push(DataReloc::abs_ptr(8, GlobalRef::Data(p1_ext_str), 4));
        p1.data_objects[p1_vt_ok.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Func(p1_fn_a), 0));
        p1.data_objects[p1_loc_ok.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Data(p1_ext_str), 0));
        p1.data_objects[p1_loc_local.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Data(p1_local_str), 0));
        p1.data_objects[p1_self_cyc.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Data(p1_self_cyc), 0));
        p1.data_objects[p1_diff_rel.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Func(p1_fn_b), 0));
        p1.data_objects[p1_anon_rel.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Func(p1_fn_a), 0));
        p1.data_objects[p1_weak_rel.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Func(p1_fn_a), 0));
        p1.data_objects[p1_writ_rel.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Func(p1_fn_a), 0));
        p1.data_objects[p1_oob_rel.index()]
            .relocs
            .push(DataReloc::abs_ptr(12, GlobalRef::Func(p1_fn_a), 0));
        let mut m1 = WzModuleMeta::default();
        m1.extern_data.insert(p1_ext_str);
        let _ = (p0_fn_b, p1_fn_b);

        let mut partitions = vec![(p0, m0), (p1, m1)];
        let deduped = dedup_cross_partition_rodata(&mut partitions);
        assert_eq!(deduped, 3, "expected 8B rodata, vtable, and Location DataRelRo to dedup");

        assert!(partitions[0].0.data_objects[p0_8b.index()].name.starts_with("__wz_shrod_"));
        assert_eq!(
            partitions[1].0.data_objects[p1_8b.index()].linkage,
            Linkage::AvailableExternally
        );
        let can_vt = &partitions[0].0.data_objects[p0_vt_ok.index()];
        assert_eq!(can_vt.linkage, Linkage::External);
        assert_eq!(can_vt.visibility, Visibility::Hidden);
        assert_eq!(can_vt.align, 16);
        assert_eq!(
            partitions[1].0.data_objects[p1_vt_ok.index()].name,
            can_vt.name
        );
        assert_eq!(
            partitions[1].0.data_objects[p1_vt_ok.index()].linkage,
            Linkage::AvailableExternally
        );
        assert!(partitions[1].1.extern_data.contains(&p1_vt_ok));
        assert_eq!(
            partitions[1].0.data_objects[p1_vt_ok.index()].relocs.len(),
            2
        );
        assert_eq!(
            partitions[1].0.data_objects[p1_loc_ok.index()].linkage,
            Linkage::AvailableExternally
        );

        for (p_idx, did) in [
            (1, p1_loc_local),
            (1, p1_self_cyc),
            (1, p1_diff_rel),
            (1, p1_anon_rel),
            (1, p1_oob_rel),
        ] {
            assert_eq!(
                partitions[p_idx].0.data_objects[did.index()].linkage,
                Linkage::Internal,
                "ineligible DataRelRo {did:?} must stay Internal"
            );
        }
        assert_eq!(
            partitions[1].0.data_objects[p1_weak_rel.index()].linkage,
            Linkage::WeakOdr
        );
        assert_eq!(
            partitions[1].0.data_objects[p1_writ_rel.index()].linkage,
            Linkage::Internal
        );
    }

    #[test]
    fn split_single_module_uses_compact_hidden_names_for_cross_chunk_locals() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );
        let long_fn = format!("_RNvCs1234567890_very_long_crate_{}", "segment_".repeat(16));
        let long_data = format!("__wz_rodata_{}", "payload_".repeat(16));

        let mut ir = Module::new(target);
        let d_shared = ir.add_data_object(&long_data, 8, DataSection::Rodata, vec![7u8; 16]);
        ir.data_objects[d_shared.index()].linkage = Linkage::Internal;

        let f_helper = ir.define_function(&long_fn, sig.clone(), None);
        ir.defined_func_mut(f_helper).unwrap().meta.linkage = Linkage::Internal;
        {
            let f = ir.defined_func_mut(f_helper).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            let ptr = b.addr_of_data(d_shared);
            let v = b.load(ptr, TypeId::I64, 8);
            let sum = b.add(p0, v);
            b.ret(&[sum]);
            b.finish();
        }
        let f_a = ir.define_function("entry_a", sig.clone(), None);
        {
            let f = ir.defined_func_mut(f_a).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            let r = b.call(f_helper, &[p0], TypeId::I64, None, None).unwrap();
            b.ret(&[r]);
            b.finish();
        }
        let f_b = ir.define_function("entry_b", sig.clone(), None);
        {
            let f = ir.defined_func_mut(f_b).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            let ptr = b.addr_of_data(d_shared);
            let v = b.load(ptr, TypeId::I64, 8);
            let r = b.call(f_helper, &[v], TypeId::I64, None, None).unwrap();
            let out = b.add(p0, r);
            b.ret(&[out]);
            b.finish();
        }
        let im = LtoInputModule {
            crate_name: "big".to_owned(),
            is_local: true,
            ir,
            meta: WzModuleMeta {
                module_name: "big.cgu0".to_owned(),
                ..WzModuleMeta::default()
            },
        };
        let chunks = split_oversized_modules(vec![im], 1, 100_000);
        assert!(chunks.len() >= 2);
        let mut saw_compact_fn = false;
        let mut saw_compact_data = false;
        for ch in &chunks {
            verify_module(&ch.ir).expect("split chunk must verify");
            for f in &ch.ir.functions {
                if f.name.starts_with("__wz_sfn_") {
                    assert!(f.name.len() < 40, "expected compact name, got {}", f.name);
                    assert_eq!(f.meta.linkage, Linkage::External);
                    assert_eq!(f.meta.visibility, Visibility::Hidden);
                    saw_compact_fn = true;
                }
            }
            for (di, d) in ch.ir.data_objects.iter().enumerate() {
                if !ch.meta.extern_data.contains(&DataId::from_usize(di))
                    && d.name.starts_with("__wz_sro_")
                {
                    assert!(d.name.len() < 40, "expected compact name, got {}", d.name);
                    assert_eq!(d.linkage, Linkage::External);
                    assert_eq!(d.visibility, Visibility::Hidden);
                    saw_compact_data = true;
                }
            }
        }
        assert!(saw_compact_fn, "expected promoted compact __wz_sfn_ function");
        assert!(saw_compact_data, "expected promoted compact __wz_sro_ data");
    }

    #[test]
    fn gc_and_reinternalize_partitions_drops_dead_and_internalizes_single_part_symbols() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(vec![], vec![TypeId::I64], target.default_c_call_conv());
        let void_sig = Signature::new(vec![], vec![], target.default_c_call_conv());

        // Partition 0 defines:
        // - `main` (root): calls `local_only_wzs`, `shared_wzdedup`, reads `local_shrod`
        //   and `shared_shrod`, references `asm_target` via inline asm sym, and has `pers_fn`.
        // - `dead_helper`: unreferenced anywhere -> must be dropped.
        // - `dead_data`: unreferenced anywhere -> must be dropped.
        // - `__wzs_0_aaaaaaaaaaaaaaaa`: only used in p0 -> re-internalized.
        // - `__wzdedup_bbbbbbbbbbbbbbbb`: also used by p1 -> stays External.
        // - `__wz_shrod_1111111111111111`: only used in p0 -> re-internalized.
        // - `__wz_shrod_2222222222222222`: also used by p1 (AvailableExternally) -> stays External.
        // - `linked_sec_fn`: in `fn_link_sections` -> preserved.
        // - `used_fn`: in `meta.used_symbols` -> preserved.
        // - `asm_target`: referenced via `InlineAsm::Sym` -> preserved.
        // - `pers_fn`: referenced via `f.meta.personality` -> preserved.
        let mut ir0 = Module::new(target);
        let d_dead = ir0.add_data_object("dead_data", 8, DataSection::Rodata, vec![9u8; 16]);
        ir0.data_objects[d_dead.index()].linkage = Linkage::External;
        let d_local_shrod = ir0.add_data_object(
            "__wz_shrod_1111111111111111",
            8,
            DataSection::Rodata,
            vec![1u8; 16],
        );
        ir0.data_objects[d_local_shrod.index()].linkage = Linkage::External;
        ir0.data_objects[d_local_shrod.index()].visibility = Visibility::Hidden;
        let d_shared_shrod = ir0.add_data_object(
            "__wz_shrod_2222222222222222",
            8,
            DataSection::Rodata,
            vec![2u8; 16],
        );
        ir0.data_objects[d_shared_shrod.index()].linkage = Linkage::External;
        ir0.data_objects[d_shared_shrod.index()].visibility = Visibility::Hidden;

        let make_const_fn = |ir: &mut Module, name: &str, val: u128, linkage: Linkage| -> FuncId {
            let fid = ir.define_function(name, sig.clone(), None);
            let f = ir.defined_func_mut(fid).unwrap();
            f.meta.linkage = linkage;
            f.meta.visibility = Visibility::Hidden;
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let c = b.const_int(TypeId::I64, val);
            b.ret(&[c]);
            b.finish();
            fid
        };
        let _f_dead = make_const_fn(&mut ir0, "dead_helper", 0, Linkage::External);
        let f_local_wzs =
            make_const_fn(&mut ir0, "__wzs_0_aaaaaaaaaaaaaaaa", 10, Linkage::External);
        let f_shared_dedup =
            make_const_fn(&mut ir0, "__wzdedup_bbbbbbbbbbbbbbbb", 20, Linkage::External);
        let f_sec = make_const_fn(&mut ir0, "linked_sec_fn", 30, Linkage::External);
        let _f_used = make_const_fn(&mut ir0, "used_fn", 40, Linkage::External);
        let f_asm = make_const_fn(&mut ir0, "asm_target", 50, Linkage::Internal);
        let f_pers = make_const_fn(&mut ir0, "pers_fn", 60, Linkage::Internal);

        let f_main = ir0.define_function("main", sig.clone(), None);
        {
            let f = ir0.defined_func_mut(f_main).unwrap();
            f.meta.personality = Some(f_pers);
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let r1 = b.call(f_local_wzs, &[], TypeId::I64, None, None).unwrap();
            let r2 = b
                .call(f_shared_dedup, &[], TypeId::I64, None, None)
                .unwrap();
            let p1 = b.addr_of_data(d_local_shrod);
            let p2 = b.addr_of_data(d_shared_shrod);
            let v1 = b.load(p1, TypeId::I64, 8);
            let v2 = b.load(p2, TypeId::I64, 8);
            let s1 = b.add(r1, r2);
            let s2 = b.add(v1, v2);
            let sum = b.add(s1, s2);
            b.inline_asm(
                wz_ir::AsmData {
                    template: "nop".to_owned(),
                    operands: vec![AsmOperandKind::Sym(GlobalRef::Func(f_asm))],
                    clobbers: Vec::new(),
                    options: wz_ir::AsmOptions::default(),
                },
                TypeId::VOID,
            );
            b.ret(&[sum]);
            b.finish();
        }
        let mut meta0 = WzModuleMeta {
            module_name: "p0".to_owned(),
            used_symbols: vec!["used_fn".to_owned()],
            ..WzModuleMeta::default()
        };
        meta0
            .fn_link_sections
            .insert(f_sec, "__TEXT,__custom_init".to_owned());

        // Partition 1 has rooted `entry1` calling `__wzdedup_bbbbbbbbbbbbbbbb` and reading
        // `AvailableExternally` `__wz_shrod_2222222222222222`, plus a dead caller of
        // `__wzs_0_aaaaaaaaaaaaaaaa` (so p0's `__wzs_0_aaaaaaaaaaaaaaaa` MUST re-internalize!).
        let mut ir1 = Module::new(target);
        let d_p1_shared = ir1.add_data_object(
            "__wz_shrod_2222222222222222",
            8,
            DataSection::Rodata,
            vec![2u8; 16],
        );
        ir1.data_objects[d_p1_shared.index()].linkage = Linkage::AvailableExternally;
        ir1.data_objects[d_p1_shared.index()].visibility = Visibility::Hidden;
        let ext_dedup = ir1.declare_extern_func("__wzdedup_bbbbbbbbbbbbbbbb", sig.clone());
        let ext_wzs = ir1.declare_extern_func("__wzs_0_aaaaaaaaaaaaaaaa", sig.clone());
        let f_dead_caller = ir1.define_function("dead_p1_caller", void_sig, None);
        {
            let f = ir1.defined_func_mut(f_dead_caller).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let _ = b.call(ext_wzs, &[], TypeId::I64, None, None).unwrap();
            b.ret(&[]);
            b.finish();
        }
        let f_e1 = ir1.define_function("entry1", sig.clone(), None);
        {
            let f = ir1.defined_func_mut(f_e1).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let r = b.call(ext_dedup, &[], TypeId::I64, None, None).unwrap();
            let p = b.addr_of_data(d_p1_shared);
            let v = b.load(p, TypeId::I64, 8);
            let sum = b.add(r, v);
            b.ret(&[sum]);
            b.finish();
        }
        let mut meta1 = WzModuleMeta {
            module_name: "p1".to_owned(),
            ..WzModuleMeta::default()
        };
        meta1.extern_data.insert(d_p1_shared);

        let mut partitions = vec![(ir0, meta0), (ir1, meta1)];
        let roots: FxHashSet<String> = ["main".to_owned(), "entry1".to_owned()]
            .into_iter()
            .collect();
        let (dropped, reint) = gc_and_reinternalize_partitions(&mut partitions, &roots);
        assert_eq!(dropped, 3, "expected dead_helper, dead_data, dead_p1_caller dropped");
        assert_eq!(
            reint, 2,
            "expected __wzs_0_aaaaaaaaaaaaaaaa and __wz_shrod_1111111111111111 re-internalized"
        );
        verify_module(&partitions[0].0).expect("p0 must verify after GC");
        verify_module(&partitions[1].0).expect("p1 must verify after GC");

        let find_fn = |pi: usize, name: &str| {
            partitions[pi].0.functions.iter().find(|f| f.name == name)
        };
        assert!(find_fn(0, "dead_helper").is_none());
        assert!(find_fn(1, "dead_p1_caller").is_none());
        assert!(find_fn(0, "linked_sec_fn").is_some());
        assert!(find_fn(0, "used_fn").is_some());
        assert!(find_fn(0, "asm_target").is_some());
        assert!(find_fn(0, "pers_fn").is_some());
        assert_eq!(
            find_fn(0, "__wzs_0_aaaaaaaaaaaaaaaa").unwrap().meta.linkage,
            Linkage::Internal
        );
        assert_eq!(
            find_fn(0, "__wzdedup_bbbbbbbbbbbbbbbb")
                .unwrap()
                .meta
                .linkage,
            Linkage::External
        );
        assert!(
            partitions[0]
                .0
                .data_objects
                .iter()
                .all(|d| d.name != "dead_data")
        );
        assert_eq!(
            partitions[0]
                .0
                .data_objects
                .iter()
                .find(|d| d.name == "__wz_shrod_1111111111111111")
                .unwrap()
                .linkage,
            Linkage::Internal
        );
        assert_eq!(
            partitions[0]
                .0
                .data_objects
                .iter()
                .find(|d| d.name == "__wz_shrod_2222222222222222")
                .unwrap()
                .linkage,
            Linkage::External
        );
        assert!(
            partitions[1]
                .0
                .extern_funcs
                .iter()
                .all(|e| e.name != "__wzs_0_aaaaaaaaaaaaaaaa"),
            "dead extern ref to re-internalized __wzs_ must be pruned from p1"
        );
    }

    #[test]
    fn gc_and_reinternalize_prunes_stale_externs_in_all_live_sibling_and_handles_avail_ext() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(vec![], vec![TypeId::I64], target.default_c_call_conv());

        // Partition 0 defines:
        // - `main` (root): calls `__wz_sfn_0_1111111111111111`, `__wz_sfn_0_2222222222222222`,
        //   reads `__wz_sro_0_3333333333333333` and `__wz_shrod_4444444444444444`.
        // - `dead_with_pers`: dead function with personality `dead_pers` (must both be dropped!).
        // - `\x01_asm_root`: External function whose undecorated variant `asm_root` is in roots.
        let mut ir0 = Module::new(target);
        let d_reint_sro = ir0.add_data_object(
            "__wz_sro_0_3333333333333333",
            8,
            DataSection::Rodata,
            vec![3u8; 16],
        );
        ir0.data_objects[d_reint_sro.index()].linkage = Linkage::External;
        ir0.data_objects[d_reint_sro.index()].visibility = Visibility::Hidden;

        let d_shared_shrod = ir0.add_data_object(
            "__wz_shrod_4444444444444444",
            8,
            DataSection::Rodata,
            vec![4u8; 16],
        );
        ir0.data_objects[d_shared_shrod.index()].linkage = Linkage::External;
        ir0.data_objects[d_shared_shrod.index()].visibility = Visibility::Hidden;

        let make_const_fn = |ir: &mut Module, name: &str, val: u128, linkage: Linkage| -> FuncId {
            let fid = ir.define_function(name, sig.clone(), None);
            let f = ir.defined_func_mut(fid).unwrap();
            f.meta.linkage = linkage;
            f.meta.visibility = Visibility::Hidden;
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let c = b.const_int(TypeId::I64, val);
            b.ret(&[c]);
            b.finish();
            fid
        };
        let f_reint_sfn =
            make_const_fn(&mut ir0, "__wz_sfn_0_1111111111111111", 11, Linkage::External);
        let f_avail_sfn =
            make_const_fn(&mut ir0, "__wz_sfn_0_2222222222222222", 22, Linkage::External);
        let f_dead_pers = make_const_fn(&mut ir0, "dead_pers", 99, Linkage::Internal);
        let f_dead_owner = make_const_fn(&mut ir0, "dead_with_pers", 0, Linkage::External);
        ir0.defined_func_mut(f_dead_owner).unwrap().meta.personality = Some(f_dead_pers);
        let _f_asm_root = make_const_fn(&mut ir0, "\x01_asm_root", 77, Linkage::External);

        let f_main = ir0.define_function("main", sig.clone(), None);
        {
            let f = ir0.defined_func_mut(f_main).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let a = b.call(f_reint_sfn, &[], TypeId::I64, None, None).unwrap();
            let c = b.call(f_avail_sfn, &[], TypeId::I64, None, None).unwrap();
            let p1 = b.addr_of_data(d_reint_sro);
            let p2 = b.addr_of_data(d_shared_shrod);
            let v1 = b.load(p1, TypeId::I64, 8);
            let v2 = b.load(p2, TypeId::I64, 8);
            let s1 = b.add(a, c);
            let s2 = b.add(v1, v2);
            let sum = b.add(s1, s2);
            b.ret(&[sum]);
            b.finish();
        }
        let meta0 = WzModuleMeta {
            module_name: "p0".to_owned(),
            ..WzModuleMeta::default()
        };

        // Partition 1 has ONLY LIVE definitions (`entry1`), PLUS:
        // - a stale unused `ExternFunc` for `__wz_sfn_0_1111111111111111` (B2!),
        // - a stale unused `extern_data` decl for `__wz_sro_0_3333333333333333` (B2!),
        // - an `AvailableExternally` copy of `__wz_sfn_0_2222222222222222` called by `entry1` (B3!),
        // - an `AvailableExternally` copy of `__wz_shrod_4444444444444444` (NOT in `extern_data`!)
        //   loaded by `entry1` (B3!).
        let mut ir1 = Module::new(target);
        let _stale_ext_fn = ir1.declare_extern_func("__wz_sfn_0_1111111111111111", sig.clone());
        let stale_ext_data = ir1.add_data_object(
            "__wz_sro_0_3333333333333333",
            8,
            DataSection::Rodata,
            Vec::new(),
        );
        ir1.data_objects[stale_ext_data.index()].linkage = Linkage::External;

        let avail_fn = make_const_fn(
            &mut ir1,
            "__wz_sfn_0_2222222222222222",
            22,
            Linkage::AvailableExternally,
        );
        let avail_data = ir1.add_data_object(
            "__wz_shrod_4444444444444444",
            8,
            DataSection::Rodata,
            vec![4u8; 16],
        );
        ir1.data_objects[avail_data.index()].linkage = Linkage::AvailableExternally;

        let f_entry1 = ir1.define_function("entry1", sig.clone(), None);
        {
            let f = ir1.defined_func_mut(f_entry1).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let r = b.call(avail_fn, &[], TypeId::I64, None, None).unwrap();
            let p = b.addr_of_data(avail_data);
            let v = b.load(p, TypeId::I64, 8);
            let sum = b.add(r, v);
            b.ret(&[sum]);
            b.finish();
        }
        let mut meta1 = WzModuleMeta {
            module_name: "p1".to_owned(),
            ..WzModuleMeta::default()
        };
        meta1.extern_data.insert(stale_ext_data);

        // Partition 2 has ONLY LIVE `entry2` (ZERO dead defs!) plus a stale unused `ExternFunc`
        // for `__wz_sfn_0_1111111111111111` and stale unused `extern_data` for
        // `__wz_sro_0_3333333333333333`, directly testing the B2 compaction fast-path bypass.
        let mut ir2 = Module::new(target);
        let _stale_p2_fn = ir2.declare_extern_func("__wz_sfn_0_1111111111111111", sig.clone());
        let stale_p2_data = ir2.add_data_object(
            "__wz_sro_0_3333333333333333",
            8,
            DataSection::Rodata,
            Vec::new(),
        );
        ir2.data_objects[stale_p2_data.index()].linkage = Linkage::External;
        let _f_entry2 = make_const_fn(&mut ir2, "entry2", 5, Linkage::External);
        let mut meta2 = WzModuleMeta {
            module_name: "p2".to_owned(),
            ..WzModuleMeta::default()
        };
        meta2.extern_data.insert(stale_p2_data);

        let mut partitions = vec![(ir0, meta0), (ir1, meta1), (ir2, meta2)];
        let roots: FxHashSet<String> = [
            "main".to_owned(),
            "entry1".to_owned(),
            "entry2".to_owned(),
            "asm_root".to_owned(),
        ]
        .into_iter()
        .collect();
        let (_dropped, reint) = gc_and_reinternalize_partitions(&mut partitions, &roots);
        assert_eq!(reint, 2, "only __wz_sfn_0_1111... and __wz_sro_0_3333... should re-internalize");
        for (i, (ir, _)) in partitions.iter().enumerate() {
            verify_module(ir).unwrap_or_else(|e| panic!("p{i} failed verify: {e:?}"));
        }

        // B2: Partition 2 had zero dead defs, yet MUST have compacted away BOTH stale externs!
        assert!(
            partitions[2]
                .0
                .extern_funcs
                .iter()
                .all(|e| e.name != "__wz_sfn_0_1111111111111111"),
            "all-live sibling p2 must prune stale extern decl of re-internalized __wz_sfn_"
        );
        assert!(
            partitions[2]
                .0
                .data_objects
                .iter()
                .all(|d| d.name != "__wz_sro_0_3333333333333333"),
            "all-live sibling p2 must prune stale extern_data decl of re-internalized __wz_sro_"
        );
        // Same for Partition 1's stale externs.
        assert!(
            partitions[1]
                .0
                .extern_funcs
                .iter()
                .all(|e| e.name != "__wz_sfn_0_1111111111111111")
        );
        assert!(
            partitions[1]
                .0
                .data_objects
                .iter()
                .all(|d| d.name != "__wz_sro_0_3333333333333333")
        );

        // B3: AvailableExternally uses in p1 kept p0's `__wz_sfn_0_2222...` and `__wz_shrod_4444...` External.
        assert_eq!(
            partitions[0]
                .0
                .functions
                .iter()
                .find(|f| f.name == "__wz_sfn_0_1111111111111111")
                .unwrap()
                .meta
                .linkage,
            Linkage::Internal
        );
        assert_eq!(
            partitions[0]
                .0
                .functions
                .iter()
                .find(|f| f.name == "__wz_sfn_0_2222222222222222")
                .unwrap()
                .meta
                .linkage,
            Linkage::External
        );
        assert_eq!(
            partitions[0]
                .0
                .data_objects
                .iter()
                .find(|d| d.name == "__wz_sro_0_3333333333333333")
                .unwrap()
                .linkage,
            Linkage::Internal
        );
        assert_eq!(
            partitions[0]
                .0
                .data_objects
                .iter()
                .find(|d| d.name == "__wz_shrod_4444444444444444")
                .unwrap()
                .linkage,
            Linkage::External
        );
        // B3: `\x01_asm_root` matched root `asm_root` via definition-side `root_name_variants`.
        assert!(
            partitions[0].0.functions.iter().any(|f| f.name == "\x01_asm_root"),
            "definition-side root_name_variants must keep \\x01_asm_root alive"
        );
        // m2: dead function's personality must NOT be kept alive unconditionally.
        assert!(partitions[0].0.functions.iter().all(|f| f.name != "dead_with_pers"));
        assert!(
            partitions[0].0.functions.iter().all(|f| f.name != "dead_pers"),
            "dead function personality must not be unconditionally seeded"
        );
    }

    #[test]
    fn thin_data_build_with_imports_parallel_matches_deterministic_plan() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], target.default_c_call_conv());
        let mut mods: Vec<(Module, WzModuleMeta)> = Vec::new();
        for i in 0..5 {
            let mut ir = Module::new(target);
            let helper_name = format!("helper_{i}");
            let h = ir.define_function(&helper_name, sig.clone(), None);
            {
                let f = ir.defined_func_mut(h).unwrap();
                f.meta.inline_hint = true;
                let mut b = FunctionBuilder::new(f);
                let bb = b.create_block();
                b.switch_to_block(bb);
                let p = b.param(0);
                let c = b.const_int(TypeId::I64, i as u128 + 1);
                let s = b.add(p, c);
                b.ret(&[s]);
                b.finish();
            }
            let next_helper = format!("helper_{}", (i + 1) % 5);
            let ext = ir.declare_extern_func(&next_helper, sig.clone());
            let caller = ir.define_function(&format!("entry_{i}"), sig.clone(), None);
            {
                let f = ir.defined_func_mut(caller).unwrap();
                let mut b = FunctionBuilder::new(f);
                let bb = b.create_block();
                b.switch_to_block(bb);
                let p = b.param(0);
                let r = b.call(ext, &[p], TypeId::I64, None, None).unwrap();
                b.ret(&[r]);
                b.finish();
            }
            mods.push((
                ir,
                WzModuleMeta {
                    module_name: format!("m{i}"),
                    ..WzModuleMeta::default()
                },
            ));
        }
        let summaries: Vec<ModuleSymbolSummary> = mods
            .iter()
            .enumerate()
            .map(|(i, (ir, meta))| {
                ModuleSymbolSummary::from_ir_with_used(&format!("m{i}"), ir, &meta.used_symbols)
            })
            .collect();
        let roots: Vec<String> = (0..5).map(|i| format!("entry_{i}")).collect();
        let thin = WzThinData::build_with_imports(
            &roots,
            summaries,
            |idx| {
                mods.get(idx).map(|(ir, meta)| {
                    (ir, &meta.extern_data, &meta.fn_link_sections, &meta.data_link_sections)
                })
            },
            OptLevel::Default,
        );
        for i in 0..5 {
            let expected_owner = (i + 1) % 5;
            let expected_name = format!("helper_{expected_owner}");
            assert_eq!(
                thin.import_plans[i],
                vec![(expected_owner, expected_name.clone())],
                "unexpected import plan for m{i}"
            );
            assert!(thin.keep_external.contains(&expected_name));
        }
    }

    #[test]
    fn thin_cloned_fn_is_rust_or_promoted_mangled_and_unnamed_addr_eligible() {
        assert!(is_rust_or_promoted_mangled("__wz_thin_fn_0_1_2"));
        assert!(!is_rust_or_promoted_mangled("__wzs_0_aaaaaaaaaaaaaaaa"));
        assert!(!is_rust_or_promoted_mangled("c_helper"));

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(vec![], vec![TypeId::I64], target.default_c_call_conv());
        let mut ir = Module::new(target);
        let mk_fn = |ir: &mut Module, name: &str, pin_identity: bool| -> FuncId {
            let fid = ir.define_function(name, sig.clone(), None);
            let f = ir.defined_func_mut(fid).unwrap();
            f.meta.linkage = Linkage::Internal;
            f.meta.visibility = Visibility::Hidden;
            f.meta.address_significant = true;
            f.meta.pin_identity = pin_identity;
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let v = b.const_int(TypeId::I64, 1);
            b.ret(&[v]);
            b.finish();
            fid
        };
        let thin_ok = mk_fn(&mut ir, "__wz_thin_fn_0_1_2", false);
        let thin_pinned = mk_fn(&mut ir, "__wz_thin_fn_0_1_3", true);
        let c_fn = mk_fn(&mut ir, "c_helper", false);

        let mut inputs = vec![LtoInputModule {
            crate_name: "k".to_owned(),
            is_local: true,
            ir,
            meta: WzModuleMeta {
                module_name: "m0".to_owned(),
                ..WzModuleMeta::default()
            },
        }];
        let changed = mark_non_addr_taken_functions_unnamed_addr(&mut inputs, &FxHashSet::default());
        assert_eq!(changed, 1);
        assert!(!inputs[0].ir.defined_func(thin_ok).unwrap().meta.address_significant);
        assert!(inputs[0].ir.defined_func(thin_pinned).unwrap().meta.address_significant);
        assert!(inputs[0].ir.defined_func(c_fn).unwrap().meta.address_significant);
    }

    #[test]
    fn merge_and_icf_post_late_partitions_resolves_avail_ext_disambiguates_and_runs_icf() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );
        let shared_bytes: Vec<u8> = (10u8..26u8).collect();

        let mk_add_fn = |ir: &mut Module, name: &str, k: u128, linkage: Linkage| -> FuncId {
            let fid = ir.define_function(name, sig.clone(), None);
            let f = ir.defined_func_mut(fid).unwrap();
            f.meta.linkage = linkage;
            f.meta.address_significant = false;
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p0 = b.param(0);
            let c = b.const_int(TypeId::I64, k);
            let s = b.add(p0, c);
            b.ret(&[s]);
            b.finish();
            fid
        };

        // Partition 0: canonical hidden External rodata, colliding internal helper,
        // `main` root, and a function `dup_a` identical to partition 1's `dup_b`.
        let mut p0 = Module::new(target);
        let p0_shared =
            p0.add_data_object("__wz_shrod_deadbeef", 16, DataSection::Rodata, shared_bytes.clone());
        p0.data_objects[p0_shared.index()].linkage = Linkage::External;
        p0.data_objects[p0_shared.index()].visibility = Visibility::Hidden;

        let p0_priv = mk_add_fn(&mut p0, "priv_helper", 11, Linkage::Internal);
        let p0_dup = mk_add_fn(&mut p0, "_RNvCs1_test5dup_a", 42, Linkage::Internal);
        let p0_aligned = mk_add_fn(&mut p0, "_RNvCs1_test7aligned", 42, Linkage::Internal);
        let p0_ext_other = p0.declare_extern_func("_RNvCs1_test5dup_b", sig.clone());
        let p0_ext_p1_entry = p0.declare_extern_func("p1_entry", sig.clone());
        let main_id = p0.define_function("main", sig.clone(), None);
        {
            let f = p0.defined_func_mut(main_id).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p = b.param(0);
            let dp = b.addr_of_data(p0_shared);
            let lv = b.load(dp, TypeId::I64, 8);
            let r1 = b.add(p, lv);
            let r2 = b.call(p0_priv, &[r1], TypeId::I64, None, None).unwrap();
            let r3 = b.call(p0_dup, &[r2], TypeId::I64, None, None).unwrap();
            let r4 = b.call(p0_aligned, &[r3], TypeId::I64, None, None).unwrap();
            let r5 = b.call(p0_ext_other, &[r4], TypeId::I64, None, None).unwrap();
            let r6 = b.call(p0_ext_p1_entry, &[r5], TypeId::I64, None, None).unwrap();
            b.ret(&[r6]);
            b.finish();
        }
        let mut m0 = WzModuleMeta {
            module_name: "k.wz_lto_p0".to_owned(),
            ..WzModuleMeta::default()
        };
        m0.fn_aligns.insert(p0_aligned, 32);

        // Partition 1: AvailableExternally copy of `__wz_shrod_deadbeef`, colliding internal
        // helper with different body, `dup_b` (identical to `dup_a`), an AvailableExternally
        // function stub, and a dead External function.
        let mut p1 = Module::new(target);
        let p1_shared =
            p1.add_data_object("__wz_shrod_deadbeef", 16, DataSection::Rodata, shared_bytes);
        p1.data_objects[p1_shared.index()].linkage = Linkage::AvailableExternally;
        p1.data_objects[p1_shared.index()].visibility = Visibility::Hidden;

        let p1_priv = mk_add_fn(&mut p1, "priv_helper", 99, Linkage::Internal);
        let p1_dup = mk_add_fn(&mut p1, "_RNvCs1_test5dup_b", 42, Linkage::External);
        let _p1_avail_fn = mk_add_fn(&mut p1, "main", 7, Linkage::AvailableExternally);
        let _p1_dead = mk_add_fn(&mut p1, "dead_cross_fn", 123, Linkage::External);
        let p1_entry = p1.define_function("p1_entry", sig, None);
        {
            let f = p1.defined_func_mut(p1_entry).unwrap();
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p = b.param(0);
            let dp = b.addr_of_data(p1_shared);
            let lv = b.load(dp, TypeId::I64, 8);
            let r1 = b.add(p, lv);
            let r2 = b.call(p1_priv, &[r1], TypeId::I64, None, None).unwrap();
            let r3 = b.call(p1_dup, &[r2], TypeId::I64, None, None).unwrap();
            b.ret(&[r3]);
            b.finish();
        }
        let mut m1 = WzModuleMeta {
            module_name: "k.wz_lto_p1".to_owned(),
            ..WzModuleMeta::default()
        };
        m1.extern_data.insert(p1_shared);

        // Partition 2: empty partition should be ignored cleanly.
        let p2 = Module::new(target);
        let m2 = WzModuleMeta::default();

        let ext_roots: HashSet<String> = ["main".to_owned()].into_iter().collect();
        let ext_roots_fx: FxHashSet<String> = ext_roots.iter().cloned().collect();
        let (merged, merged_meta) = merge_and_icf_post_late_partitions(
            vec![(p0, m0), (p1, m1), (p2, m2)],
            &ext_roots,
            &ext_roots_fx,
            OptLevel::Default,
            2,
        )
        .expect("post-late merge + global ICF must succeed");

        verify_module(&merged).expect("merged post-late module must verify");
        assert!(merged.extern_funcs.is_empty());
        assert!(
            merged_meta.extern_data.is_empty(),
            "AvailableExternally rodata must resolve to canonical owner"
        );
        assert!(
            merged.functions.iter().all(|f| f.name != "dead_cross_fn"),
            "dead cross-partition function must be GC'd"
        );
        assert!(
            merged.functions.iter().all(|f| f.meta.linkage != Linkage::AvailableExternally),
            "AvailableExternally function stub must be dropped"
        );
        // Both distinct colliding internal `priv_helper` definitions survive with unique names.
        assert_eq!(
            merged
                .functions
                .iter()
                .filter(|f| f.name.starts_with("priv_helper"))
                .count(),
            2
        );
        // Global BisimulationIcfPass merges cross-partition identical `dup_a`/`dup_b` into 1
        // while keeping `fn_aligns`-pinned `_RNvCs1_test7aligned` intact and remapped.
        assert_eq!(
            merged
                .functions
                .iter()
                .filter(|f| f.name.starts_with("_RNvCs1_test5dup_"))
                .count(),
            1,
            "cross-partition identical dup_a and dup_b must fold under global ICF"
        );
        let aligned_fid = merged
            .functions
            .iter()
            .find(|f| f.name == "_RNvCs1_test7aligned")
            .expect("fn_aligns-pinned function must survive")
            .id;
        assert_eq!(merged_meta.fn_aligns.get(&aligned_fid), Some(&32));
        assert_eq!(
            merged
                .functions
                .iter()
                .find(|f| f.name == "p1_entry")
                .unwrap()
                .meta
                .linkage,
            Linkage::Internal
        );
        let shrod = merged
            .data_objects
            .iter()
            .find(|d| d.name == "__wz_shrod_deadbeef")
            .expect("canonical shared rodata must survive");
        assert_eq!(shrod.linkage, Linkage::Internal);
        assert!(!shrod.bytes.is_empty());
    }

    #[test]
    fn dedup_cross_partition_rodata_parallel_is_deterministic() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let make_parts = || {
            (0..8usize)
                .map(|pi| {
                    let mut ir = Module::new(target);
                    for k in 0..4u8 {
                        let bytes: Vec<u8> = (0u8..24u8).map(|b| b.wrapping_add(k * 17)).collect();
                        let did = ir.add_data_object(
                            format!("__wz_rodata_p{pi}_{k}"),
                            if pi % 2 == 0 { 8 } else { 16 },
                            DataSection::Rodata,
                            bytes,
                        );
                        ir.data_objects[did.index()].linkage = Linkage::Internal;
                    }
                    let uniq_bytes: Vec<u8> = vec![pi as u8 + 1; 16];
                    let uid = ir.add_data_object(
                        format!("__wz_rodata_uniq_{pi}"),
                        8,
                        DataSection::Rodata,
                        uniq_bytes,
                    );
                    ir.data_objects[uid.index()].linkage = Linkage::Internal;
                    (ir, WzModuleMeta::default())
                })
                .collect::<Vec<_>>()
        };

        let mut run1 = make_parts();
        let mut run2 = make_parts();
        let n1 = dedup_cross_partition_rodata(&mut run1);
        let n2 = dedup_cross_partition_rodata(&mut run2);
        // 4 shared payloads across 8 partitions => 7 duplicate replacements each = 28.
        assert_eq!(n1, 28);
        assert_eq!(n2, 28);
        assert_eq!(run1, run2, "parallel rodata dedup must be deterministic");
        for k in 0..4usize {
            let can = &run1[0].0.data_objects[k];
            assert!(can.name.starts_with("__wz_shrod_"));
            assert_eq!(can.linkage, Linkage::External);
            assert_eq!(can.align, 16);
            for pi in 1..8usize {
                let dup = &run1[pi].0.data_objects[k];
                assert_eq!(dup.name, can.name);
                assert_eq!(dup.linkage, Linkage::AvailableExternally);
                assert!(run1[pi].1.extern_data.contains(&DataId::from_usize(k)));
            }
        }
    }

    #[test]
    fn dedup_identical_functions_ignores_non_semantic_metadata_and_keeps_eh_scope() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );
        let mk_mod = |m_idx: usize,
                      fn_name: &str,
                      cold: bool,
                      add_hints: bool,
                      is_funclet: Option<bool>| {
            let mut ir = Module::new(target);
            let fid = ir.define_function(fn_name, sig.clone(), None);
            let f = ir.defined_func_mut(fid).unwrap();
            f.meta.linkage = Linkage::Internal;
            f.meta.cold = cold;
            f.meta.address_significant = false;
            let mut b = FunctionBuilder::new(f);
            let bb0 = b.create_block();
            let bb_t = b.create_block();
            let bb_f = b.create_block();
            b.switch_to_block(bb0);
            let p = b.param(0);
            let z = b.const_int(TypeId::I64, 0);
            let cond = b.icmp(wz_ir::ICmpPred::Ne, p, z);
            b.branch(cond, bb_t, bb_f);
            b.switch_to_block(bb_t);
            let one = b.const_int(TypeId::I64, 1);
            let r_t = b.add(p, one);
            b.ret(&[r_t]);
            b.switch_to_block(bb_f);
            b.ret(&[p]);
            b.finish();
            if add_hints {
                f.blocks[bb_t.index()].cold = true;
                let cold_rid = wz_ir::RegionId::from_usize(f.regions.len());
                f.regions.push(wz_ir::Region {
                    id: cold_rid,
                    parent: wz_ir::RegionId::INVALID,
                    kind: RegionKind::Cold,
                });
                f.blocks[bb_t.index()].region = cold_rid;
                f.branch_weights.push((bb0, 1, 99));
                f.value_ranges.push((p, wz_ir::ValueRange::new(0, 100)));
            }
            if let Some(funclet) = is_funclet {
                let first_inst = f.block_insts(bb_t).next().unwrap();
                let eh_rid = wz_ir::RegionId::from_usize(f.regions.len());
                f.regions.push(wz_ir::Region {
                    id: eh_rid,
                    parent: wz_ir::RegionId::INVALID,
                    kind: RegionKind::EhScope {
                        pad_inst: first_inst,
                        is_funclet: funclet,
                    },
                });
                f.blocks[bb_t.index()].region = eh_rid;
            }
            LtoInputModule {
                crate_name: format!("c{m_idx}"),
                is_local: false,
                ir,
                meta: WzModuleMeta {
                    module_name: format!("m{m_idx}"),
                    ..WzModuleMeta::default()
                },
            }
        };

        // Module 0 is cold with Cold region, branch_weights, and value_ranges;
        // Module 1 is warm with none of those. They MUST dedup, clearing value_ranges
        // and preserving non-cold (`cold = false`) on the promoted winner.
        let mut inputs = vec![
            mk_mod(0, "_RNvCs1_test6meta_a", true, true, None),
            mk_mod(1, "_RNvCs1_test6meta_b", false, false, None),
        ];
        let removed = dedup_identical_functions(&mut inputs);
        assert_eq!(removed, 1);
        let winner = &inputs[0].ir.functions[0];
        assert!(winner.name.starts_with("__wzdedup_"));
        assert!(!winner.meta.cold, "merging a warm copy must clear cold");
        assert!(
            winner.value_ranges.is_empty(),
            "merging must clear value_ranges on winner"
        );

        // Differing `RegionKind::EhScope` flags MUST prevent merging.
        let mut eh_inputs = vec![
            mk_mod(0, "_RNvCs1_test4eh_a", false, false, Some(false)),
            mk_mod(1, "_RNvCs1_test4eh_b", false, false, Some(true)),
        ];
        assert_eq!(dedup_identical_functions(&mut eh_inputs), 0);
    }

    #[test]
    fn dedup_identical_functions_merges_direct_self_recursion_and_keeps_self_addr_distinct() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let rec_sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );
        let ptr_sig = Signature::new(vec![], vec![TypeId::PTR], target.default_c_call_conv());

        let mk_rec_mod = |m_idx: usize, rec_name: &str, caller_name: &str| {
            let mut ir = Module::new(target);
            let rec_fid = ir.define_function(rec_name, rec_sig.clone(), None);
            {
                let f = ir.defined_func_mut(rec_fid).unwrap();
                f.meta.linkage = Linkage::Internal;
                f.meta.address_significant = false;
                let mut b = FunctionBuilder::new(f);
                let entry = b.create_block();
                let base = b.create_block();
                let step = b.create_block();
                b.switch_to_block(entry);
                let p = b.param(0);
                let z = b.const_int(TypeId::I64, 0);
                let is_zero = b.icmp(wz_ir::ICmpPred::Eq, p, z);
                b.branch(is_zero, base, step);
                b.switch_to_block(base);
                b.ret(&[z]);
                b.switch_to_block(step);
                let neg_one = b.const_int(TypeId::I64, u64::MAX as u128);
                let next = b.add(p, neg_one);
                let r = b.call(rec_fid, &[next], TypeId::I64, None, None).unwrap();
                b.ret(&[r]);
                b.finish();
            }
            let caller_fid = ir.define_function(caller_name, rec_sig.clone(), None);
            {
                let f = ir.defined_func_mut(caller_fid).unwrap();
                let mut b = FunctionBuilder::new(f);
                let bb = b.create_block();
                b.switch_to_block(bb);
                let p = b.param(0);
                let r = b.call(rec_fid, &[p], TypeId::I64, None, None).unwrap();
                b.ret(&[r]);
                b.finish();
            }
            (
                rec_fid,
                LtoInputModule {
                    crate_name: format!("c{m_idx}"),
                    is_local: false,
                    ir,
                    meta: WzModuleMeta {
                        module_name: format!("m{m_idx}"),
                        ..WzModuleMeta::default()
                    },
                },
            )
        };

        let (rec0_fid, m0) = mk_rec_mod(0, "_RNvCs1_test3rec__wzm0_f0", "caller_0");
        let (rec1_fid, m1) = mk_rec_mod(1, "_RNvCs1_test3rec__wzm1_f1", "caller_1");
        let mut inputs = vec![m0, m1];
        assert_eq!(dedup_identical_functions(&mut inputs), 1);
        verify_module(&inputs[0].ir).expect("winner module must verify");
        verify_module(&inputs[1].ir).expect("deduped caller module must verify");

        let winner = &inputs[0]
            .ir
            .defined_func(rec0_fid)
            .expect("winner must remain defined");
        assert!(winner.name.starts_with("__wzdedup_"));
        let has_self_call = winner.insts.iter().any(|inst| {
            inst.op == Opcode::Call
                && winner
                    .aux_calls
                    .get(inst.aux as usize)
                    .is_some_and(|cd| cd.target == CallTarget::Direct(rec0_fid))
        });
        assert!(has_self_call, "winner must still recursively call itself");
        let FuncEntry::Extern(ei) = inputs[1].ir.func_index[rec1_fid.index()] else {
            panic!("duplicate recursive function must become an ExternFunc");
        };
        assert_eq!(inputs[1].ir.extern_funcs[ei as usize].name, winner.name);

        // Partition variant must also deduplicate identical direct self-recursion.
        let (_, pm0) = mk_rec_mod(0, "_RNvCs1_test3rec__wzm2_f11", "pcaller_0");
        let (_, pm1) = mk_rec_mod(1, "_RNvCs1_test3rec__wzm4_f45", "pcaller_1");
        let mut parts = vec![(pm0.ir, pm0.meta), (pm1.ir, pm1.meta)];
        assert_eq!(dedup_identical_partition_functions(&mut parts), 1);
        verify_module(&parts[0].0).expect("partition winner must verify");
        verify_module(&parts[1].0).expect("partition caller must verify");

        // Capped variant respects `max_rounds = 0` and deduplicates when `max_rounds = 2`.
        let (_, cm0) = mk_rec_mod(0, "_RNvCs1_test3rec__wzm2_f21", "ccaller_0");
        let (_, cm1) = mk_rec_mod(1, "_RNvCs1_test3rec__wzm4_f55", "ccaller_1");
        let mut cparts = vec![(cm0.ir, cm0.meta), (cm1.ir, cm1.meta)];
        assert_eq!(dedup_identical_partition_functions_with_max_rounds(&mut cparts, 0), 0);
        assert_eq!(dedup_identical_partition_functions_with_max_rounds(&mut cparts, 2), 1);
        verify_module(&cparts[0].0).expect("capped winner must verify");
        verify_module(&cparts[1].0).expect("capped caller must verify");

        // `AddrOfGlobal(self)` must NOT be canonicalized as a self-call.
        let mk_self_ptr_mod = |m_idx: usize, name: &str| {
            let mut ir = Module::new(target);
            let fid = ir.define_function(name, ptr_sig.clone(), None);
            let f = ir.defined_func_mut(fid).unwrap();
            f.meta.linkage = Linkage::Internal;
            f.meta.address_significant = false;
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let fp = b.addr_of_func(fid);
            b.ret(&[fp]);
            b.finish();
            LtoInputModule {
                crate_name: format!("c{m_idx}"),
                is_local: false,
                ir,
                meta: WzModuleMeta {
                    module_name: format!("m{m_idx}"),
                    ..WzModuleMeta::default()
                },
            }
        };
        let mut self_ptr_inputs = vec![
            mk_self_ptr_mod(0, "_RNvCs1_test7selfptr__wzm0_f0"),
            mk_self_ptr_mod(1, "_RNvCs1_test7selfptr__wzm1_f1"),
        ];
        assert_eq!(dedup_identical_functions(&mut self_ptr_inputs), 0);
    }

    #[test]
    fn collect_pinned_func_names_unpins_wz_vtable_slots_only() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(vec![], vec![TypeId::I64], target.default_c_call_conv());
        let mut ir = Module::new(target);
        let mk_fn = |ir: &mut Module, name: &str| -> FuncId {
            let fid = ir.define_function(name, sig.clone(), None);
            let f = ir.defined_func_mut(fid).unwrap();
            f.meta.linkage = Linkage::Internal;
            f.meta.address_significant = true;
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let v = b.const_int(TypeId::I64, 7);
            b.ret(&[v]);
            b.finish();
            fid
        };
        let vt_fn = mk_fn(&mut ir, "_RNvCs1_test7vt_slot");
        let data_fn = mk_fn(&mut ir, "_RNvCs1_test7data_fn");

        let vt = ir.add_data_object("__wz_vtable_test0", 8, DataSection::Rodata, vec![0u8; 8]);
        ir.data_objects[vt.index()].linkage = Linkage::Internal;
        ir.data_objects[vt.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Func(vt_fn), 0));

        let user_vt_fn = mk_fn(&mut ir, "_RNvCs1_test7user_vt");
        let user_vt = ir.add_data_object("__wz_vtable_user_ext", 8, DataSection::Rodata, vec![0u8; 8]);
        ir.data_objects[user_vt.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Func(user_vt_fn), 0));

        let non_vt = ir.add_data_object("NON_VTABLE_TBL", 8, DataSection::Rodata, vec![0u8; 8]);
        ir.data_objects[non_vt.index()]
            .relocs
            .push(DataReloc::abs_ptr(0, GlobalRef::Func(data_fn), 0));

        let mut inputs = vec![LtoInputModule {
            crate_name: "k".to_owned(),
            is_local: true,
            ir,
            meta: WzModuleMeta {
                module_name: "m0".to_owned(),
                ..WzModuleMeta::default()
            },
        }];
        let changed = mark_non_addr_taken_functions_unnamed_addr(&mut inputs, &FxHashSet::default());
        assert_eq!(changed, 1);
        assert!(
            !inputs[0].ir.defined_func(vt_fn).unwrap().meta.address_significant,
            "local rodata __wz_vtable_* relocation must not pin method slot identity"
        );
        assert!(
            inputs[0].ir.defined_func(user_vt_fn).unwrap().meta.address_significant,
            "external user __wz_vtable_* static must continue to pin function identity"
        );
        assert!(
            inputs[0].ir.defined_func(data_fn).unwrap().meta.address_significant,
            "non-vtable data relocation must continue to pin function identity"
        );
    }

    #[test]
    fn merge_and_icf_post_late_partitions_runs_invoke_to_call_cross_partition() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            target.default_c_call_conv(),
        );
        let pers_sig = Signature::new(vec![], vec![TypeId::I32], target.default_c_call_conv());

        let mut p0 = Module::new(target);
        let pers = p0.declare_extern_func("rust_eh_personality", pers_sig);
        let p0_leaf_ext = p0.declare_extern_func("cross_nounwind_leaf", sig.clone());
        let main_id = p0.define_function("main", sig.clone(), None);
        {
            let f = p0.defined_func_mut(main_id).unwrap();
            f.meta.personality = Some(pers);
            let mut b = FunctionBuilder::new(f);
            let entry = b.create_block();
            let normal = b.create_block();
            let unwind = b.create_block();
            b.switch_to_block(entry);
            let p = b.param(0);
            let (_, res) = b.invoke(p0_leaf_ext, &[p], TypeId::I64, normal, unwind, None, None);
            let res = res.unwrap();
            b.switch_to_block(normal);
            b.ret(&[res]);
            b.switch_to_block(unwind);
            let (_, lp) = b.landingpad(TypeId::PTR, pers, true, Vec::new());
            b.resume(lp);
            b.finish();
        }
        let m0 = WzModuleMeta {
            module_name: "k.wz_lto_p0".to_owned(),
            ..WzModuleMeta::default()
        };

        let mut p1 = Module::new(target);
        let leaf_id = p1.define_function("cross_nounwind_leaf", sig, None);
        {
            let f = p1.defined_func_mut(leaf_id).unwrap();
            f.meta.linkage = Linkage::External;
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p = b.param(0);
            let one = b.const_int(TypeId::I64, 1);
            let s = b.add(p, one);
            b.ret(&[s]);
            b.finish();
        }
        let m1 = WzModuleMeta {
            module_name: "k.wz_lto_p1".to_owned(),
            ..WzModuleMeta::default()
        };

        let ext_roots: HashSet<String> = ["main".to_owned()].into_iter().collect();
        let ext_roots_fx: FxHashSet<String> = ext_roots.iter().cloned().collect();
        let (merged, _) = merge_and_icf_post_late_partitions(
            vec![(p0, m0), (p1, m1)],
            &ext_roots,
            &ext_roots_fx,
            OptLevel::Default,
            1,
        )
        .expect("post-late merge + InvokeToCall + global ICF must succeed");

        verify_module(&merged).expect("merged module must verify");
        let main_fn = merged
            .functions
            .iter()
            .find(|f| f.name == "main")
            .expect("main must survive");
        assert_eq!(
            main_fn.insts.iter().filter(|i| i.op == Opcode::Invoke).count(),
            0,
            "cross-partition nounwind Invoke must collapse to Call after merge"
        );
        assert_eq!(
            main_fn.insts.iter().filter(|i| i.op == Opcode::LandingPad).count(),
            0,
            "orphaned LandingPad must be pruned after InvokeToCall"
        );
        assert_eq!(
            main_fn.insts.iter().filter(|i| i.op == Opcode::Call).count(),
            1
        );
        assert_eq!(main_fn.meta.personality, None);
    }

    #[test]
    fn dedup_reserved_names_avoids_existing_wzdedup_collision_and_nounwind_caps_at_three() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust);

        // Build two identical Rust-mangled internal functions plus a pre-existing
        // `__wzdedup_<hash16>` symbol matching what dedup would pick first.
        let mk_mod = |name: &str, collision_name: Option<String>| {
            let mut ir = Module::new(target);
            let fid = ir.define_function(name, sig.clone(), None);
            {
                let f = ir.defined_func_mut(fid).unwrap();
                f.meta.linkage = Linkage::Internal;
                let mut b = FunctionBuilder::new(f);
                let bb = b.create_block();
                b.switch_to_block(bb);
                let p = b.param(0);
                let k = b.const_int(TypeId::I64, 42);
                let s = b.add(p, k);
                b.ret(&[s]);
                b.finish();
            }
            if let Some(cname) = collision_name {
                let cid = ir.define_function(&cname, sig.clone(), None);
                let f = ir.defined_func_mut(cid).unwrap();
                f.meta.linkage = Linkage::External;
                let mut b = FunctionBuilder::new(f);
                let bb = b.create_block();
                b.switch_to_block(bb);
                let p = b.param(0);
                b.ret(&[p]);
                b.finish();
            }
            LtoInputModule {
                crate_name: String::new(),
                is_local: false,
                ir,
                meta: WzModuleMeta::default(),
            }
        };

        let raw_name = "_RNvCs1_test5clash";
        let mut h = blake3::Hasher::new();
        h.update(raw_name.as_bytes());
        h.update(&0u64.to_le_bytes());
        h.update(&0u64.to_le_bytes());
        let expected_first = format!("__wzdedup_{}", &h.finalize().to_hex()[..16]);

        let mut inputs = vec![
            mk_mod(raw_name, Some(expected_first.clone())),
            mk_mod(raw_name, None),
        ];
        assert_eq!(dedup_identical_functions_with_max_rounds(&mut inputs, 2), 1);
        let winner_name = &inputs[0].ir.functions[0].name;
        assert_eq!(winner_name, &format!("{expected_first}_1"));
        verify_module(&inputs[0].ir).expect("winner verifies");
        verify_module(&inputs[1].ir).expect("caller verifies");

        // Verify `compute_global_extern_nounwind_fixed_point` respects `max_rounds = 3`
        // (matching production callers) while still propagating cleanly when given higher caps.
        let unit_sig = Signature::new(vec![], vec![], CallingConv::C);
        let mut mods = Vec::new();
        let mut sums = Vec::new();
        for i in 0..5usize {
            let mut ir = Module::new(target);
            let fname = format!("chain_{i}");
            let fid = ir.define_function(&fname, unit_sig.clone(), None);
            let ext = (i > 0).then(|| ir.declare_extern_func(&format!("chain_{}", i - 1), unit_sig.clone()));
            let f = ir.defined_func_mut(fid).unwrap();
            f.meta.linkage = Linkage::External;
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            if let Some(callee) = ext {
                b.call(callee, &[], TypeId::VOID, None, None);
            }
            b.ret(&[]);
            b.finish();
            sums.push(ModuleSymbolSummary::from_ir_with_used(&fname, &ir, &[]));
            mods.push(ir);
        }
        let nw3 = compute_global_extern_nounwind_fixed_point(&sums, |idx| mods.get(idx), 3);
        // Round 0 seeds `chain_0`; rounds 1..=3 add `chain_1`, `chain_2`, `chain_3`; `chain_4` stops at 3.
        assert!(nw3.contains("chain_0"));
        assert!(nw3.contains("chain_1"));
        assert!(nw3.contains("chain_2"));
        assert!(nw3.contains("chain_3"));
        assert!(!nw3.contains("chain_4"));
        let nw8 = compute_global_extern_nounwind_fixed_point(&sums, |idx| mods.get(idx), 8);
        assert!(nw8.contains("chain_4"));
    }

    #[test]
    fn merge_and_icf_post_late_cleans_dead_store_after_invoke_to_call() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
        let pers_sig = Signature::new(vec![], vec![TypeId::I32], CallingConv::C);

        let mut p0 = Module::new(target);
        let pers = p0.declare_extern_func("rust_eh_personality", pers_sig);
        let ext_leaf = p0.declare_extern_func("dirty_nw_leaf", sig.clone());
        let main_id = p0.define_function("main", sig.clone(), None);
        {
            let f = p0.defined_func_mut(main_id).unwrap();
            f.meta.linkage = Linkage::External;
            f.meta.personality = Some(pers);
            let mut b = FunctionBuilder::new(f);
            let dead_slot = b.create_slot(8, 8);
            let entry = b.create_block();
            let normal = b.create_block();
            let unwind = b.create_block();
            b.switch_to_block(entry);
            let p = b.param(0);
            let sp = b.addr_of_slot(dead_slot);
            b.store(sp, p, 8);
            let (_, rv_opt) = b.invoke(ext_leaf, &[p], TypeId::I64, normal, unwind, None, None);
            let rv = rv_opt.unwrap();
            b.switch_to_block(normal);
            b.ret(&[rv]);
            b.switch_to_block(unwind);
            let (_, lp) = b.landingpad(TypeId::PTR, pers, true, Vec::new());
            b.resume(lp);
            b.finish();
        }
        let m0 = WzModuleMeta {
            module_name: "k.wz_lto_p0".to_owned(),
            ..WzModuleMeta::default()
        };

        let mut p1 = Module::new(target);
        let leaf_id = p1.define_function("dirty_nw_leaf", sig, None);
        {
            let f = p1.defined_func_mut(leaf_id).unwrap();
            f.meta.linkage = Linkage::External;
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p = b.param(0);
            b.ret(&[p]);
            b.finish();
        }
        let m1 = WzModuleMeta {
            module_name: "k.wz_lto_p1".to_owned(),
            ..WzModuleMeta::default()
        };

        let ext_roots: HashSet<String> = ["main".to_owned()].into_iter().collect();
        let ext_roots_fx: FxHashSet<String> = ext_roots.iter().cloned().collect();
        let (merged, _) = merge_and_icf_post_late_partitions(
            vec![(p0, m0), (p1, m1)],
            &ext_roots,
            &ext_roots_fx,
            OptLevel::Default,
            1,
        )
        .expect("post-late merge + dirty-gated cleanup + ICF must succeed");
        verify_module(&merged).expect("merged module must verify");
        let main_fn = merged.functions.iter().find(|f| f.name == "main").unwrap();
        let live_op_count = |op: Opcode| -> usize {
            (0..main_fn.blocks.len())
                .flat_map(|bi| main_fn.block_insts(BlockId::new(bi as u32)))
                .filter(|iid| main_fn.insts[iid.index()].op == op)
                .count()
        };
        assert_eq!(live_op_count(Opcode::Invoke), 0);
        assert_eq!(live_op_count(Opcode::LandingPad), 0);
        assert_eq!(live_op_count(Opcode::Resume), 0);
        assert_eq!(live_op_count(Opcode::Store), 0);
        assert_eq!(main_fn.meta.personality, None);
    }

    #[test]
    fn hide_non_exported_exe_symbols_hides_only_non_exported_strong_and_odr_defs() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut ir = Module::new(target);
        let sig = Signature::new(Vec::new(), Vec::new(), CallingConv::C);

        let add_fn = |m: &mut Module, name: &str, linkage: Linkage| -> FuncId {
            let fid = m.define_function(name, sig.clone(), None);
            let f = m.defined_func_mut(fid).unwrap();
            f.meta.linkage = linkage;
            f.meta.visibility = Visibility::Default;
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            b.ret(&[]);
            b.finish();
            fid
        };

        let f_main = add_fn(&mut ir, "_main", Linkage::External);
        let f_export = add_fn(&mut ir, "blake3_hash_many_neon", Linkage::External);
        let f_alloc = add_fn(&mut ir, "__rust_alloc", Linkage::External);
        let f_std = add_fn(&mut ir, "__RINvNtCs4core3fmt5write", Linkage::External);
        let f_odr = add_fn(&mut ir, "__RNvCs4core4drop", Linkage::LinkOnceOdr);
        let f_weak_any = add_fn(&mut ir, "interposable_hook", Linkage::WeakAny);
        let f_used = add_fn(&mut ir, "kept_used_fn", Linkage::External);
        let f_sec = add_fn(&mut ir, "init_hook_fn", Linkage::External);
        let _f_ext = ir.declare_extern_func("extern_libc_fn", sig.clone());

        ir.add_alias("__RNvCs4core5alias", f_std, Linkage::External, Visibility::Default);
        ir.add_alias("exported_alias", f_export, Linkage::External, Visibility::Default);

        let d_std = ir.add_data_object("__RNvCs4core6STATIC", 8, DataSection::Rodata, vec![1; 8]);
        ir.data_objects[d_std.index()].linkage = Linkage::External;
        let d_exp = ir.add_data_object("public_sym_data", 8, DataSection::Rodata, vec![2; 8]);
        ir.data_objects[d_exp.index()].linkage = Linkage::External;
        let d_ext = ir.add_data_object("ext_data_sym", 8, DataSection::Rodata, Vec::new());
        ir.data_objects[d_ext.index()].linkage = Linkage::External;
        let d_alias = ir.add_data_object("__RNvCs4core9DATAALIAS", 8, DataSection::Rodata, Vec::new());
        ir.data_objects[d_alias.index()].linkage = Linkage::External;

        let mut meta = WzModuleMeta::default();
        meta.used_symbols.push("kept_used_fn".to_owned());
        meta.fn_link_sections
            .insert(f_sec, "__DATA,__mod_init_func".to_owned());
        meta.extern_data.insert(d_ext);
        meta.extern_data.insert(d_alias);
        meta.data_aliases
            .push((d_alias, d_std, Linkage::External, Visibility::Default));

        let public_exports: HashSet<String> = [
            "main".to_owned(),
            "blake3_hash_many_neon".to_owned(),
            "__rust_alloc".to_owned(),
            "exported_alias".to_owned(),
            "public_sym_data".to_owned(),
        ]
        .into_iter()
        .collect();

        let hidden = hide_non_exported_exe_symbols(&mut ir, &mut meta, &public_exports);
        assert_eq!(hidden, 5, "expected std fn, odr fn, fn alias, std data, and data alias hidden");

        // Linkage stays Global/Weak so ld64 resolves cross-object refs from native archives.
        assert_eq!(ir.defined_func(f_std).unwrap().meta.linkage, Linkage::External);
        assert_eq!(ir.defined_func(f_std).unwrap().meta.visibility, Visibility::Hidden);
        assert_eq!(ir.defined_func(f_odr).unwrap().meta.linkage, Linkage::LinkOnceOdr);
        assert_eq!(ir.defined_func(f_odr).unwrap().meta.visibility, Visibility::Hidden);

        // Public exports, entry points, runtime symbols, interposable symbols, used, and init sections stay Default.
        assert_eq!(ir.defined_func(f_main).unwrap().meta.visibility, Visibility::Default);
        assert_eq!(ir.defined_func(f_export).unwrap().meta.visibility, Visibility::Default);
        assert_eq!(ir.defined_func(f_alloc).unwrap().meta.visibility, Visibility::Default);
        assert_eq!(ir.defined_func(f_weak_any).unwrap().meta.visibility, Visibility::Default);
        assert_eq!(ir.defined_func(f_used).unwrap().meta.visibility, Visibility::Default);
        assert_eq!(ir.defined_func(f_sec).unwrap().meta.visibility, Visibility::Default);
        assert_eq!(ir.extern_funcs[0].visibility, Visibility::Default);

        assert_eq!(ir.aliases[0].visibility, Visibility::Hidden);
        assert_eq!(ir.aliases[1].visibility, Visibility::Default);

        assert_eq!(ir.data_objects[d_std.index()].visibility, Visibility::Hidden);
        assert_eq!(ir.data_objects[d_exp.index()].visibility, Visibility::Default);
        assert_eq!(ir.data_objects[d_ext.index()].visibility, Visibility::Default);
        assert_eq!(meta.data_aliases[0].3, Visibility::Hidden);
    }

    #[test]
    fn fat_cgu1_budget_prioritizes_single_caller_imports_and_gcs_cleanly() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);

        let mk_add_chain = |ir: &mut Module, name: &str, add_count: u128| -> FuncId {
            let fid = ir.define_function(name, sig.clone(), None);
            let f = ir.defined_func_mut(fid).unwrap();
            f.meta.linkage = Linkage::External;
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let mut acc = b.param(0);
            for i in 0..add_count {
                let k = b.const_int(TypeId::I64, i + 1);
                acc = b.add(acc, k);
            }
            b.ret(&[acc]);
            b.finish();
            fid
        };

        // Partition 0 owns five candidate functions:
        // - `single_caller_small` (4 adds, sole caller in p1)
        // - `single_caller_big` (240 adds, sole caller in p1; > max_normal=220, <= 360)
        // - `multi_caller_small` (4 adds, called by p1 x3 and p2 x1)
        // - `exported_single_caller` (4 adds, called only by p1, but exported)
        // - `addr_taken_single_caller` (4 adds, called only by p1, address taken in p0)
        let mut p0 = Module::new(target);
        let _sc_small = mk_add_chain(&mut p0, "single_caller_small", 4);
        let _sc_big = mk_add_chain(&mut p0, "single_caller_big", 240);
        let _mc_small = mk_add_chain(&mut p0, "multi_caller_small", 4);
        let _exp_sc = mk_add_chain(&mut p0, "exported_single_caller", 4);
        let addr_sc = mk_add_chain(&mut p0, "addr_taken_single_caller", 4);
        let p0_addr_root = p0.define_function("p0_addr_root", sig.clone(), None);
        {
            let f = p0.defined_func_mut(p0_addr_root).unwrap();
            f.meta.linkage = Linkage::External;
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let fp = b.addr_of_func(addr_sc);
            let out = b.cast(Opcode::PtrToInt, fp, TypeId::I64);
            b.ret(&[out]);
            b.finish();
        }

        // Partition 1 calls `multi_caller_small` three times (highest freq) plus each
        // single-caller candidate once.
        let mut p1 = Module::new(target);
        let p1_mc = p1.declare_extern_func("multi_caller_small", sig.clone());
        let p1_exp = p1.declare_extern_func("exported_single_caller", sig.clone());
        let p1_addr = p1.declare_extern_func("addr_taken_single_caller", sig.clone());
        let p1_sc_big = p1.declare_extern_func("single_caller_big", sig.clone());
        let p1_sc_small = p1.declare_extern_func("single_caller_small", sig.clone());
        let p1_main = p1.define_function("main", sig.clone(), None);
        {
            let f = p1.defined_func_mut(p1_main).unwrap();
            f.meta.linkage = Linkage::External;
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let mut acc = b.param(0);
            acc = b.call(p1_mc, &[acc], TypeId::I64, None, None).unwrap();
            acc = b.call(p1_mc, &[acc], TypeId::I64, None, None).unwrap();
            acc = b.call(p1_mc, &[acc], TypeId::I64, None, None).unwrap();
            acc = b.call(p1_exp, &[acc], TypeId::I64, None, None).unwrap();
            acc = b.call(p1_addr, &[acc], TypeId::I64, None, None).unwrap();
            acc = b.call(p1_sc_big, &[acc], TypeId::I64, None, None).unwrap();
            acc = b.call(p1_sc_small, &[acc], TypeId::I64, None, None).unwrap();
            b.ret(&[acc]);
            b.finish();
        }

        // Partition 2 calls `multi_caller_small` once so it is multi-caller-partition.
        let mut p2 = Module::new(target);
        let p2_mc = p2.declare_extern_func("multi_caller_small", sig.clone());
        let p2_entry = p2.define_function("p2_entry", sig, None);
        {
            let f = p2.defined_func_mut(p2_entry).unwrap();
            f.meta.linkage = Linkage::External;
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p = b.param(0);
            let r = b.call(p2_mc, &[p], TypeId::I64, None, None).unwrap();
            b.ret(&[r]);
            b.finish();
        }

        let mut parts = vec![
            (
                p0,
                WzModuleMeta {
                    module_name: "k.wz_lto_p0".to_owned(),
                    ..WzModuleMeta::default()
                },
            ),
            (
                p1,
                WzModuleMeta {
                    module_name: "k.wz_lto_p1".to_owned(),
                    ..WzModuleMeta::default()
                },
            ),
            (
                p2,
                WzModuleMeta {
                    module_name: "k.wz_lto_p2".to_owned(),
                    ..WzModuleMeta::default()
                },
            ),
        ];
        let summaries: Vec<ModuleSymbolSummary> = parts
            .iter()
            .map(|(ir, meta)| {
                ModuleSymbolSummary::from_ir_with_used(&meta.module_name, ir, &meta.used_symbols)
            })
            .collect();
        let roots = vec![
            "main".to_owned(),
            "p0_addr_root".to_owned(),
            "p2_entry".to_owned(),
            "exported_single_caller".to_owned(),
        ];

        // Default `Auto`/`Thin` budget ranks highest call-frequency first and rejects `single_caller_big`.
        let thin_default = WzThinData::build_with_imports(
            &roots,
            summaries.clone(),
            |idx| {
                parts.get(idx).map(|(ir, meta)| {
                    (ir, &meta.extern_data, &meta.fn_link_sections, &meta.data_link_sections)
                })
            },
            OptLevel::Aggressive,
        );
        assert_eq!(
            thin_default.import_plans[1].first().map(|(_, s)| s.as_str()),
            Some("multi_caller_small")
        );
        assert!(
            thin_default.import_plans[1]
                .iter()
                .all(|(_, s)| s != "single_caller_big")
        );

        // Capped `Fat + cgu=1` budget selects both sole-caller helpers ahead of multi-caller,
        // exported, and address-taken functions, ordered by `(priority_tier, inst_count, name)`.
        let capped_fat = ThinImportBudget {
            max_funcs_per_cgu: 2,
            ..ThinImportBudget::for_fat_cgu1(OptLevel::Aggressive)
        };
        let thin_capped = WzThinData::build_with_imports_budget(
            &roots,
            summaries.clone(),
            |idx| {
                parts.get(idx).map(|(ir, meta)| {
                    (ir, &meta.extern_data, &meta.fn_link_sections, &meta.data_link_sections)
                })
            },
            OptLevel::Aggressive,
            capped_fat,
        );
        assert_eq!(
            thin_capped.import_plans[1],
            vec![
                (0, "single_caller_small".to_owned()),
                (0, "single_caller_big".to_owned()),
            ]
        );

        // Import under full `Fat + cgu=1` budget, inline in `p1`, and verify post-early GC
        // deletes `single_caller_small` while preserving exported and address-taken symbols.
        let thin_full = WzThinData::build_with_imports_budget(
            &roots,
            summaries,
            |idx| {
                parts.get(idx).map(|(ir, meta)| {
                    (ir, &meta.extern_data, &meta.fn_link_sections, &meta.data_link_sections)
                })
            },
            OptLevel::Aggressive,
            ThinImportBudget::for_fat_cgu1(OptLevel::Aggressive),
        );
        let p0_snap = parts[0].0.clone();
        let p0_ext_snap = parts[0].1.extern_data.clone();
        {
            let (ref mut p1_ir, ref mut p1_meta) = parts[1];
            import_thin_functions(
                p1_ir,
                &mut p1_meta.extern_data,
                1,
                &thin_full.import_plans[1],
                |src| (src == 0).then_some((&p0_snap, &p0_ext_snap)),
            );
        }
        let roots_set: HashSet<String> = roots.iter().cloned().collect();
        let roots_fx: FxHashSet<String> = roots.iter().cloned().collect();
        let cross_refs = compute_cross_partition_refs(&parts);
        for (ir, meta) in &mut parts {
            internalize_partition_module(
                ir,
                meta,
                &roots_set,
                &thin_full.keep_external,
                &cross_refs,
            );
        }
        {
            use wz_opt::pipeline::ModulePass;
            let cfg = wz_opt::pipeline::OptPipelineConfig::for_level(OptLevel::Aggressive, target);
            let mut cache = wz_opt::pipeline::AnalysisCache::new();
            wz_opt::passes::InlinePass
                .run(&mut parts[1].0, &cfg, &mut cache, None)
                .expect("InlinePass on p1 must succeed");
        }
        let _ = gc_and_reinternalize_partitions(&mut parts, &roots_fx);
        for (ir, _) in &parts {
            verify_module(ir).expect("partition must verify after import + inline + GC");
        }
        assert!(
            parts[0].0.functions.iter().all(|f| f.name != "single_caller_small"),
            "inlined single-caller helper must be GC'd from its defining partition"
        );
        assert_eq!(
            parts[0]
                .0
                .functions
                .iter()
                .find(|f| f.name == "exported_single_caller")
                .map(|f| f.meta.linkage),
            Some(Linkage::External)
        );
        assert_eq!(
            parts[0]
                .0
                .functions
                .iter()
                .find(|f| f.name == "addr_taken_single_caller")
                .map(|f| f.meta.linkage),
            Some(Linkage::External)
        );
        assert!(
            parts[0].0.functions.iter().any(|f| f.name == "multi_caller_small"),
            "multi-caller helper still referenced by p2 must survive"
        );
    }

    #[test]
    fn extern_nounwind_five_hop_chain_converges_in_six_rounds_and_caps_at_three() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let unit_sig = Signature::new(vec![], vec![], CallingConv::C);
        let mut mods = Vec::new();
        let mut sums = Vec::new();
        for i in 0..6usize {
            let mut ir = Module::new(target);
            let fname = format!("hop_{i}");
            let fid = ir.define_function(&fname, unit_sig.clone(), None);
            let ext =
                (i > 0).then(|| ir.declare_extern_func(&format!("hop_{}", i - 1), unit_sig.clone()));
            let f = ir.defined_func_mut(fid).unwrap();
            f.meta.linkage = Linkage::External;
            let mut b = FunctionBuilder::new(f);
            let bb = b.create_block();
            b.switch_to_block(bb);
            if let Some(callee) = ext {
                b.call(callee, &[], TypeId::VOID, None, None);
            }
            b.ret(&[]);
            b.finish();
            sums.push(ModuleSymbolSummary::from_ir_with_used(&fname, &ir, &[]));
            mods.push(ir);
        }

        // Round 0 seeds `hop_0`; `max_rounds = 3` stops after `hop_3`.
        let nw3 = compute_global_extern_nounwind_fixed_point(&sums, |idx| mods.get(idx), 3);
        for i in 0..=3 {
            assert!(nw3.contains(&format!("hop_{i}")));
        }
        assert!(!nw3.contains("hop_4"));
        assert!(!nw3.contains("hop_5"));

        // `max_rounds = 6` converges across the full 5-hop chain through `hop_5`.
        let nw6 = compute_global_extern_nounwind_fixed_point(&sums, |idx| mods.get(idx), 6);
        for i in 0..=5 {
            assert!(nw6.contains(&format!("hop_{i}")));
        }

        let empty_ext: FxHashSet<DataId> = FxHashSet::default();
        let empty_fn_sec: FxHashMap<FuncId, String> = FxHashMap::default();
        let empty_data_sec: FxHashMap<DataId, String> = FxHashMap::default();
        let thin_default = WzThinData::build_with_imports(
            &["hop_5".to_owned()],
            sums.clone(),
            |idx| {
                mods.get(idx)
                    .map(|m| (m, &empty_ext, &empty_fn_sec, &empty_data_sec))
            },
            OptLevel::Aggressive,
        );
        let default_nw = thin_default
            .extern_nounwind
            .expect("extern_nounwind must be populated");
        assert!(default_nw.contains("hop_5"));

        let thin_fat = WzThinData::build_with_imports_budget(
            &["hop_5".to_owned()],
            sums,
            |idx| {
                mods.get(idx)
                    .map(|m| (m, &empty_ext, &empty_fn_sec, &empty_data_sec))
            },
            OptLevel::Aggressive,
            ThinImportBudget::for_fat_cgu1(OptLevel::Aggressive),
        );
        let fat_nw = thin_fat
            .extern_nounwind
            .expect("extern_nounwind must be populated");
        assert!(fat_nw.contains("hop_5"));
    }
}
