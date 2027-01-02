#![allow(clippy::type_complexity)]
//! ThinLTO, FatLTO, and cross-crate LTO engine over `wz-ir`.

pub(crate) mod const_ctor_lto;
pub mod cross_crate;
mod dedup_canon;
mod dedup_pass;
pub mod extern_effects;
mod gc;
mod merge;
mod named_functions;
pub mod parallel_emit;
mod partition;
pub mod rlib_scan;
mod thin_import;
pub mod thin_session;

pub use dedup_canon::*;
pub use dedup_pass::*;
pub use extern_effects::*;
pub use gc::*;
pub use merge::*;
pub use partition::*;
pub use thin_import::*;

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, BlockId, CallTarget, DataId, DataObject, DataReloc, DataRelocKind, DataSection,
    EhAux, EhClause, FuncEntry, FuncId, Function, GlobalRef, InstFlags, Linkage, Module, Opcode,
    Signature, Visibility,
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
        .filter(|&(_, all_nw)| all_nw)
        .map(|(name, _)| name.to_owned())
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

        let work: Vec<(usize, &'a Module)> = dirty_mods
            .into_iter()
            .filter_map(|i| get_ir(i).map(|ir| (i, ir)))
            .collect();
        let nw_ref = &global_nw;
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8)
            .min(work.len())
            .max(1);
        let updated: Vec<(usize, Vec<String>)> = if workers > 1 && work.len() >= 2 {
            let chunk_size = work.len().div_ceil(workers);
            std::thread::scope(|scope| {
                let handles: Vec<_> = work
                    .chunks(chunk_size)
                    .map(|chunk| {
                        scope.spawn(move || {
                            chunk
                                .iter()
                                .map(|&(i, ir)| {
                                    (i, crate::pre_lto::compute_module_nounwind_funcs_with_extern(ir, Some(nw_ref)))
                                })
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                let mut out = Vec::with_capacity(work.len());
                for h in handles {
                    out.extend(h.join().expect("nounwind worker panicked"));
                }
                out
            })
        } else {
            work.into_iter()
                .map(|(i, ir)| {
                    (i, crate::pre_lto::compute_module_nounwind_funcs_with_extern(ir, Some(nw_ref)))
                })
                .collect()
        };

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

/// Maximum byte payload size for cross-partition immutable `.rodata` carrying `AbsPtr`
/// relocations (covers `LocalKey`, `RawWakerVTable`, `<String as fmt::Write>`, and vtables).
pub const MAX_CROSS_PARTITION_RODATA_RELOC_BYTES: usize = 256;
/// Maximum `AbsPtr` relocation entries allowed on an imported `.rodata` object.
pub const MAX_CROSS_PARTITION_RODATA_RELOCS: usize = 32;

/// Symbolic target of an `AbsPtr` relocation in an imported immutable `.rodata` object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RodataRelocTarget {
    Func { name: String, sig: Signature, visibility: Visibility, import_module: Option<String> },
    Data { name: String, align: u32, section: DataSection, writable: bool, visibility: Visibility },
}

/// Canonical `AbsPtr` relocation carried by [`ImportedRodata`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedRodataReloc {
    pub offset: u32,
    pub addend: i64,
    pub target: RodataRelocTarget,
}

/// Immutable `.rodata` payload (reloc-free or `AbsPtr`-reloc-bearing) eligible for
/// cross-partition `AvailableExternally` importing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedRodata {
    pub bytes: Vec<u8>,
    pub align: u32,
    pub relocs: Vec<ImportedRodataReloc>,
}

#[inline]
pub(super) fn is_interposable_linkage(linkage: Linkage) -> bool {
    matches!(linkage, Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common)
}

fn rodata_relocs_equivalent(a: &[ImportedRodataReloc], b: &[ImportedRodataReloc]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(ra, rb)| {
            ra.offset == rb.offset
                && ra.addend == rb.addend
                && match (&ra.target, &rb.target) {
                    (RodataRelocTarget::Func { name: na, sig: sa, .. },
                     RodataRelocTarget::Func { name: nb, sig: sb, .. }) => na == nb && sa == sb,
                    (RodataRelocTarget::Data { name: na, .. },
                     RodataRelocTarget::Data { name: nb, .. }) => na == nb,
                    _ => false,
                }
        })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn extract_importable_rodata(
    ir: &Module,
    extern_data: &FxHashSet<DataId>,
    dllimport_funcs: &FxHashSet<FuncId>,
    dllimport_data: &FxHashSet<DataId>,
    data_link_sections: &FxHashMap<DataId, String>,
    alias_links: &FxHashMap<DataId, Linkage>,
    did: DataId,
    d: &DataObject,
    eff_link: Linkage,
) -> Option<ImportedRodata> {
    if is_interposable_linkage(eff_link) || d.section != DataSection::Rodata || d.writable
        || d.bytes.is_empty() || data_link_sections.contains_key(&did)
    {
        return None;
    }
    if d.relocs.is_empty() {
        return (d.bytes.len() <= MAX_CROSS_PARTITION_RODATA_BYTES).then(|| ImportedRodata {
            bytes: d.bytes.clone(), align: d.align, relocs: Vec::new(),
        });
    }
    if d.bytes.len() > MAX_CROSS_PARTITION_RODATA_RELOC_BYTES
        || d.relocs.len() > MAX_CROSS_PARTITION_RODATA_RELOCS
    {
        return None;
    }
    let ptr_bytes = ir.target.pointer_bytes() as u64;
    let mut relocs = Vec::with_capacity(d.relocs.len());
    for r in &d.relocs {
        if r.kind != DataRelocKind::AbsPtr
            || u64::from(r.offset).checked_add(ptr_bytes)? > d.bytes.len() as u64
        {
            return None;
        }
        let target = match r.target {
            GlobalRef::Func(tfid) => match ir.func_index.get(tfid.index()).copied()? {
                FuncEntry::Defined(rfi) => {
                    let rf = ir.functions.get(rfi as usize)?;
                    if !matches!(rf.meta.linkage, Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr)
                        || rf.name.is_empty()
                    {
                        return None;
                    }
                    RodataRelocTarget::Func {
                        name: rf.name.clone(), sig: rf.sig.clone(),
                        visibility: rf.meta.visibility, import_module: None,
                    }
                }
                FuncEntry::Extern(rei) => {
                    let ext = ir.extern_funcs.get(rei as usize)?;
                    if is_interposable_linkage(ext.linkage) || is_local_linkage(ext.linkage)
                        || ext.name.is_empty() || dllimport_funcs.contains(&tfid)
                    {
                        return None;
                    }
                    RodataRelocTarget::Func {
                        name: ext.name.clone(), sig: ext.sig.clone(),
                        visibility: ext.visibility, import_module: ext.import_module.clone(),
                    }
                }
            },
            GlobalRef::Data(tdid) => {
                if tdid == did { return None; }
                let td = ir.data_objects.get(tdid.index())?;
                if td.name.is_empty() || td.section == DataSection::Tls || dllimport_data.contains(&tdid) {
                    return None;
                }
                let t_link = alias_links.get(&tdid).copied().unwrap_or(td.linkage);
                let is_ext = extern_data.contains(&tdid) && !alias_links.contains_key(&tdid);
                let link_ok = if is_ext {
                    !is_interposable_linkage(t_link) && !is_local_linkage(t_link)
                } else {
                    matches!(t_link, Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr)
                };
                if !link_ok { return None; }
                RodataRelocTarget::Data {
                    name: td.name.clone(), align: td.align.max(1), section: td.section,
                    writable: td.writable, visibility: td.visibility,
                }
            }
        };
        relocs.push(ImportedRodataReloc { offset: r.offset, addend: r.addend, target });
    }
    Some(ImportedRodata { bytes: d.bytes.clone(), align: d.align, relocs })
}

pub(super) fn merge_rodata_entry(
    rodata_map: &mut FxHashMap<String, Option<ImportedRodata>>,
    name: String,
    entry: Option<ImportedRodata>,
) {
    let Some(entry) = entry else { rodata_map.insert(name, None); return; };
    match rodata_map.entry(name) {
        std::collections::hash_map::Entry::Vacant(e) => { e.insert(Some(entry)); }
        std::collections::hash_map::Entry::Occupied(e) => {
            let slot = e.into_mut();
            if let Some(prev) = slot.as_mut() {
                if prev.bytes.as_slice() == entry.bytes.as_slice()
                    && rodata_relocs_equivalent(&prev.relocs, &entry.relocs)
                {
                    prev.align = prev.align.min(entry.align);
                } else {
                    *slot = None;
                }
            }
        }
    }
}

pub(super) fn apply_rodata_entries_to_module(
    dst_ir: &mut Module,
    dst_meta: &mut WzModuleMeta,
    rodata_map: &FxHashMap<String, ImportedRodata>,
) -> usize {
    if rodata_map.is_empty() { return 0; }
    let alias_ids: FxHashSet<DataId> = dst_meta.data_aliases.iter().map(|&(aid, _, _, _)| aid).collect();
    let fn_alias_names: FxHashSet<String> = dst_ir.aliases.iter().map(|a| a.name.clone()).collect();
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
    let mut imported = 0usize;
    for _round in 0..2 {
        let round_start = imported;
        let orig_len = dst_ir.data_objects.len();
        for di in 0..orig_len {
            let did = DataId::from_usize(di);
            if !dst_meta.extern_data.contains(&did) || alias_ids.contains(&did)
                || dst_meta.dllimport_data.contains(&did) || dst_meta.data_link_sections.contains_key(&did)
            {
                continue;
            }
            let name = {
                let dst_obj = &dst_ir.data_objects[di];
                if !dst_obj.bytes.is_empty() || !dst_obj.relocs.is_empty()
                    || dst_obj.linkage != Linkage::External || dst_obj.section == DataSection::Tls
                {
                    continue;
                }
                dst_obj.name.clone()
            };
            let Some(entry) = rodata_map.get(&name) else { continue; };
            let all_ok = entry.relocs.iter().all(|r| match &r.target {
                RodataRelocTarget::Func { name: fname, .. } => {
                    !fn_alias_names.contains(fname) && !dst_data_by_name.contains_key(fname)
                        && dst_funcs_by_name.get(fname).is_none_or(|&fid| {
                            match dst_ir.func_index.get(fid.index()).copied() {
                                Some(FuncEntry::Defined(fi)) => !is_local_linkage(dst_ir.functions[fi as usize].meta.linkage),
                                Some(FuncEntry::Extern(_)) => true,
                                None => false,
                            }
                        })
                }
                RodataRelocTarget::Data { name: dname, .. } => {
                    *dname != name && !fn_alias_names.contains(dname) && !dst_funcs_by_name.contains_key(dname)
                        && dst_data_by_name.get(dname).is_none_or(|&tdid| {
                            dst_meta.extern_data.contains(&tdid) || !is_local_linkage(dst_ir.data_objects[tdid.index()].linkage)
                        })
                }
            });
            if !all_ok { continue; }
            let mut remapped_relocs = Vec::with_capacity(entry.relocs.len());
            for r in &entry.relocs {
                let target = match &r.target {
                    RodataRelocTarget::Func { name: fname, sig, visibility, import_module } => {
                        let fid = if let Some(&existing) = dst_funcs_by_name.get(fname) {
                            existing
                        } else {
                            let new_fid = dst_ir.declare_extern_func(fname.clone(), sig.clone());
                            if let FuncEntry::Extern(ei) = dst_ir.func_index[new_fid.index()] {
                                dst_ir.extern_funcs[ei as usize].linkage = Linkage::External;
                                dst_ir.extern_funcs[ei as usize].visibility = *visibility;
                                dst_ir.extern_funcs[ei as usize].import_module = import_module.clone();
                            }
                            dst_funcs_by_name.insert(fname.clone(), new_fid);
                            new_fid
                        };
                        GlobalRef::Func(fid)
                    }
                    RodataRelocTarget::Data { name: dname, align, section, writable, visibility } => {
                        let tdid = if let Some(&existing) = dst_data_by_name.get(dname) {
                            existing
                        } else {
                            let new_did = DataId::from_usize(dst_ir.data_objects.len());
                            dst_ir.data_objects.push(DataObject {
                                id: new_did, name: dname.clone(), align: (*align).max(1),
                                section: *section, linkage: Linkage::External, visibility: *visibility,
                                writable: *writable, bytes: Vec::new(), relocs: Vec::new(),
                            });
                            dst_meta.extern_data.insert(new_did);
                            dst_data_by_name.insert(dname.clone(), new_did);
                            new_did
                        };
                        GlobalRef::Data(tdid)
                    }
                };
                remapped_relocs.push(DataReloc::abs_ptr(r.offset, target, r.addend));
            }
            let dst_obj = &mut dst_ir.data_objects[di];
            dst_obj.bytes = entry.bytes.clone();
            dst_obj.section = DataSection::Rodata;
            dst_obj.writable = false;
            dst_obj.align = entry.align.max(1);
            dst_obj.linkage = Linkage::AvailableExternally;
            dst_obj.relocs = remapped_relocs;
            imported += 1;
        }
        if imported == round_start { break; }
    }
    imported
}

/// Imports small, defined, non-interposable immutable `.rodata` objects (reloc-free up to
/// 2048 B or `AbsPtr`-reloc-bearing up to 256 B) across ThinLTO partitions as
/// `Linkage::AvailableExternally`; demoted back to empty `Linkage::External` before emission.
pub fn import_immutable_rodata_into_partitions(
    partitions: &mut [(Module, WzModuleMeta)],
) -> usize {
    if partitions.len() < 2 {
        return 0;
    }
    let mut rodata_map: FxHashMap<String, Option<ImportedRodata>> = FxHashMap::default();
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
            let entry = extract_importable_rodata(
                ir, &meta.extern_data, &meta.dllimport_funcs, &meta.dllimport_data,
                &meta.data_link_sections, &alias_links, did, d, eff_link,
            );
            merge_rodata_entry(&mut rodata_map, d.name.clone(), entry);
        }
    }
    let resolved: FxHashMap<String, ImportedRodata> =
        rodata_map.into_iter().filter_map(|(k, v)| v.map(|val| (k, val))).collect();
    if resolved.is_empty() { return 0; }
    let mut imported = 0usize;
    for (dst_ir, dst_meta) in partitions.iter_mut() {
        imported += apply_rodata_entries_to_module(dst_ir, dst_meta, &resolved);
    }
    imported
}

/// Instruction threshold for the `-O3` tiny-helper ThinLTO import fast lane.
const TINY_HELPER_MAX_INSTS: usize = 48;
/// Expanded `-O3` non-`#[inline]` limit for multi-site/loop hot callees (`-O2` unchanged).
const O3_HOT_CALLEE_MAX_NORMAL: usize = 340;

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
        let (
            max_always,
            max_hint,
            max_normal,
            max_single_caller_insts,
            max_funcs_per_cgu,
            max_insts_per_cgu,
            prioritize_single_caller,
        ) = match opt_level {
            OptLevel::Size => (400usize, 140usize, 80usize, 80usize, 64usize, 3_000usize, false),
            OptLevel::Aggressive => {
                (900usize, 220usize, 110usize, 320usize, 240usize, 14_000usize, true)
            }
            _ => (600usize, 140usize, 70usize, 150usize, 110usize, 6_000usize, true),
        };
        Self {
            max_always,
            max_hint,
            max_normal,
            max_single_caller_insts,
            max_funcs_per_cgu,
            max_insts_per_cgu,
            max_depth: if opt_level == OptLevel::Aggressive { 5 } else { 3 },
            max_nounwind_rounds: 6,
            prioritize_single_caller,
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
                max_hint: 150,
                max_normal: 75,
                max_single_caller_insts: 360,
                max_funcs_per_cgu: 220,
                max_insts_per_cgu: 14_000,
                max_depth: if opt_level == OptLevel::Aggressive { 5 } else { 3 },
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
        let mods: Vec<Option<crate::lto_import_cost::ImportModule<'a>>> =
            (0..n).map(&get_mod).collect();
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
                for v in root_name_variants(exp) { pinned_syms.insert(v.to_owned()); }
            }
            for (p_idx, summary) in data.summaries.iter().enumerate() {
                for u in &summary.used_symbols {
                    for v in root_name_variants(u) { pinned_syms.insert(v.to_owned()); }
                }
                let mut seen_defs: FxHashSet<&str> = FxHashSet::default();
                for sym in &summary.defined_funcs {
                    if seen_defs.insert(sym.as_str()) {
                        *def_counts.entry(sym.as_str()).or_insert(0) += 1;
                    }
                }
                if let Some((ir, _, _, _)) = mods[p_idx] {
                    for asm in &ir.global_asm { all_global_asm.push(asm.as_str()); }
                }
            }
            let scan_part = |mod_idx: usize, ir: &'a Module| -> (FxHashSet<&'a str>, FxHashSet<String>, FxHashSet<&'a str>) {
                let mut code_exts: FxHashSet<&'a str> = FxHashSet::default();
                let mut local_pinned: FxHashSet<String> = FxHashSet::default();
                let mut local_called: FxHashSet<&'a str> = FxHashSet::default();
                let mark_pinned_fid = |fid: FuncId, pinned: &mut FxHashSet<String>| {
                    let name = match ir.func_index.get(fid.index()).copied() {
                        Some(FuncEntry::Defined(fi)) => ir.functions.get(fi as usize).map(|f| f.name.as_str()),
                        Some(FuncEntry::Extern(ei)) => ir.extern_funcs.get(ei as usize).map(|e| e.name.as_str()),
                        None => None,
                    };
                    if let Some(name) = name {
                        for v in root_name_variants(name) { pinned.insert(v.to_owned()); }
                    }
                };
                for a in &ir.aliases {
                    for v in root_name_variants(&a.name) { local_pinned.insert(v.to_owned()); }
                    mark_pinned_fid(a.target, &mut local_pinned);
                }
                for d in &ir.data_objects {
                    if d.linkage == Linkage::AvailableExternally { continue; }
                    for r in &d.relocs {
                        if let GlobalRef::Func(fid) = r.target {
                            mark_pinned_fid(fid, &mut local_pinned);
                            if let Some(FuncEntry::Extern(ei)) = ir.func_index.get(fid.index()) {
                                code_exts.insert(ir.extern_funcs[*ei as usize].name.as_str());
                            }
                        }
                    }
                }
                for f in &ir.functions {
                    if f.meta.pin_identity {
                        for v in root_name_variants(&f.name) { local_pinned.insert(v.to_owned()); }
                    }
                    if let Some(pers) = f.meta.personality { mark_pinned_fid(pers, &mut local_pinned); }
                    for call in &f.aux_calls {
                        if let CallTarget::Direct(fid) = call.target
                            && let Some(FuncEntry::Extern(ei)) = ir.func_index.get(fid.index())
                        {
                            code_exts.insert(ir.extern_funcs[*ei as usize].name.as_str());
                        }
                    }
                    for bi in 0..f.blocks.len() {
                        for iid in f.block_insts(BlockId::from_usize(bi)) {
                            let inst = f.insts[iid.index()];
                            match inst.op {
                                Opcode::AddrOfGlobal if inst.ops_len == 1 && inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) => {
                                    let fid = FuncId::new(f.operand_pool[inst.ops_start as usize]);
                                    mark_pinned_fid(fid, &mut local_pinned);
                                    if let Some(FuncEntry::Extern(ei)) = ir.func_index.get(fid.index()) {
                                        code_exts.insert(ir.extern_funcs[*ei as usize].name.as_str());
                                    }
                                }
                                Opcode::Call | Opcode::IndirectCall | Opcode::TailCall | Opcode::Invoke => {
                                    if let Some(call) = f.aux_calls.get(inst.aux as usize)
                                        && let CallTarget::Direct(fid) = call.target
                                        && let Some(FuncEntry::Defined(tfi)) = ir.func_index.get(fid.index()).copied()
                                    {
                                        let target_name = ir.functions[tfi as usize].name.as_str();
                                        if data.symbol_owners.get(target_name).copied() == Some(mod_idx) {
                                            local_called.insert(target_name);
                                        }
                                    }
                                }
                                Opcode::LandingPad | Opcode::CatchSwitch => {
                                    if let Some(EhAux::LandingPad { personality, clauses, .. }) = f.aux_eh.get(inst.aux as usize) {
                                        mark_pinned_fid(*personality, &mut local_pinned);
                                        for clause in clauses {
                                            match *clause {
                                                EhClause::Catch(GlobalRef::Func(fid)) => mark_pinned_fid(fid, &mut local_pinned),
                                                EhClause::Filter(ref gs) => {
                                                    for &g in gs { if let GlobalRef::Func(fid) = g { mark_pinned_fid(fid, &mut local_pinned); } }
                                                }
                                                _ => {}
                                            }
                                        }
                                    }
                                }
                                Opcode::InlineAsm | Opcode::InlineAsmBr => {
                                    if let Some(asm) = f.aux_asm.get(inst.aux as usize) {
                                        for op in &asm.operands {
                                            if let AsmOperandKind::Sym(GlobalRef::Func(fid)) = *op { mark_pinned_fid(fid, &mut local_pinned); }
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                (code_exts, local_pinned, local_called)
            };
            let part_work: Vec<(usize, &'a Module)> = mods
                .iter()
                .enumerate()
                .filter_map(|(i, m)| m.map(|(ir, _, _, _)| (i, ir)))
                .collect();
            let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(8).min(part_work.len()).max(1);
            let scanned: Vec<(usize, FxHashSet<&'a str>, FxHashSet<String>, FxHashSet<&'a str>)> =
                if workers > 1 && part_work.len() >= 2 {
                    let chunk_size = part_work.len().div_ceil(workers);
                    std::thread::scope(|scope| {
                        let handles: Vec<_> = part_work.chunks(chunk_size).map(|chunk| {
                            scope.spawn(move || {
                                chunk.iter().map(|&(i, ir)| {
                                    let (ce, lp, lc) = scan_part(i, ir);
                                    (i, ce, lp, lc)
                                }).collect::<Vec<_>>()
                            })
                        }).collect();
                        let mut out = Vec::with_capacity(part_work.len());
                        for h in handles { out.extend(h.join().expect("plan scan worker panicked")); }
                        out
                    })
                } else {
                    part_work.into_iter().map(|(i, ir)| {
                        let (ce, lp, lc) = scan_part(i, ir);
                        (i, ce, lp, lc)
                    }).collect()
                };
            for (p_idx, code_exts, local_pinned, local_called) in scanned {
                pinned_syms.extend(local_pinned);
                owner_local_called.extend(local_called);
                let mut seen_exts: FxHashSet<&str> = FxHashSet::default();
                for ext_sym in &data.summaries[p_idx].extern_funcs {
                    if !code_exts.contains(ext_sym.as_str()) { continue; }
                    if seen_exts.insert(ext_sym.as_str()) && data.symbol_owners.get(ext_sym).copied() != Some(p_idx) {
                        *extern_caller_parts.entry(ext_sym.as_str()).or_insert(0) += 1;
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

        let cold_syms = crate::lto_import_cost::collect_cold_symbols(&mods);
        let cold_syms_ref = &cold_syms;
        #[derive(Copy, Clone, Default)]
        struct CallSiteStats { total: usize, non_cold: usize, in_loop: bool }
        struct InitialImportCand {
            tier: u8, freq: usize, non_cold: usize, in_loop: bool,
            hinted: bool, callee_cold: bool, eff_sz: usize, name: String,
        }
        let plan_one_dst = |dst_idx: usize| -> (Vec<(usize, String)>, Vec<String>) {
            // Count direct call sites (plus non-cold & loop-site flags at `-O3`) so tiny
            // wrappers and hot cross-CGU helpers import ahead of large single-caller bodies.
            let mut call_stats: FxHashMap<&'a str, CallSiteStats> = FxHashMap::default();
            let mut fn_ref_externs: FxHashSet<&'a str> = FxHashSet::default();
            let mut addr_ref_non_cold: FxHashSet<&'a str> = FxHashSet::default();
            if let Some((dst_ir, _, _, _)) = mods_ref[dst_idx] {
                for f in &dst_ir.functions {
                    let block_weights =
                        if opt_level == OptLevel::Aggressive && !f.aux_calls.is_empty() {
                            partition::compute_block_weights(f)
                        } else {
                            Vec::new()
                        };
                    for (bi, blk) in f.blocks.iter().enumerate() {
                        let bw = if !block_weights.is_empty() {
                            block_weights[bi]
                        } else if f.meta.cold || blk.cold {
                            partition::WEIGHT_COLD
                        } else {
                            partition::WEIGHT_NORMAL
                        };
                        for iid in f.block_insts(BlockId::from_usize(bi)) {
                            let inst = f.insts[iid.index()];
                            match inst.op {
                                Opcode::Call | Opcode::TailCall | Opcode::Invoke => {
                                    if let Some(call) = f.aux_calls.get(inst.aux as usize)
                                        && let CallTarget::Direct(fid) = call.target
                                        && let Some(FuncEntry::Extern(ei)) = dst_ir.func_index.get(fid.index())
                                    {
                                        let name = dst_ir.extern_funcs[*ei as usize].name.as_str();
                                        fn_ref_externs.insert(name);
                                        let st = call_stats.entry(name).or_default();
                                        st.total += 1;
                                        if bw > partition::WEIGHT_COLD {
                                            st.non_cold += 1;
                                            st.in_loop |= bw >= partition::WEIGHT_LOOP;
                                        }
                                    }
                                }
                                Opcode::AddrOfGlobal
                                    if inst.ops_len == 1
                                        && inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) =>
                                {
                                    let raw = f.operand_pool[inst.ops_start as usize];
                                    if let Some(FuncEntry::Extern(ei)) = dst_ir.func_index.get(FuncId::new(raw).index()) {
                                        let name = dst_ir.extern_funcs[*ei as usize].name.as_str();
                                        fn_ref_externs.insert(name);
                                        if bw > partition::WEIGHT_COLD {
                                            addr_ref_non_cold.insert(name);
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }

            let mut initial: Vec<InitialImportCand> = Vec::new();
            for ext_sym in &summaries_ref[dst_idx].extern_funcs {
                if mods_ref[dst_idx].is_some() && !fn_ref_externs.contains(ext_sym.as_str()) {
                    continue;
                }
                if let Some(&owner) = symbol_owners_ref.get(ext_sym)
                    && owner != dst_idx
                {
                    let stats = call_stats.get(ext_sym.as_str()).copied().unwrap_or_default();
                    let freq = stats.total;
                    let (always, hinted, callee_cold, eff_sz) = mods_ref[owner]
                        .and_then(|(sir, _, _, _)| {
                            let fi = func_indices_ref[owner].as_ref()?.get(ext_sym.as_str()).copied()?;
                            let sf = &sir.functions[fi];
                            Some((
                                sf.meta.always_inline,
                                sf.meta.always_inline || sf.meta.inline_hint,
                                sf.meta.cold,
                                count_import_insts(sir, sf, cold_syms_ref),
                            ))
                        })
                        .unwrap_or((false, false, false, usize::MAX));
                    // Priority tiers under `prioritize_single_caller`:
                    // At `-O3`: 6 = always_inline; 5 = tiny (`<= 48`) sole_caller; 4 = sole_caller;
                    // 3 = tiny single_part; 2 = single_part; 0 = other/cold. Under inst-budget
                    // pressure, tiny non-cold wrappers rescue to Tier 5 and hot multi-callers to
                    // Tier 3 (below sole_caller Tier 4 so hot single-caller parsers never starve).
                    // At `-O2`: unchanged (3 = always, 2/1 = single-caller, 0).
                    let is_tiny_hint_addr = freq == 0
                        && opt_level == OptLevel::Aggressive
                        && !callee_cold
                        && hinted
                        && eff_sz <= TINY_HELPER_MAX_INSTS
                        && addr_ref_non_cold.contains(ext_sym.as_str());
                    let tier = if prioritize_single_caller && (freq > 0 || is_tiny_hint_addr) {
                        if opt_level == OptLevel::Aggressive {
                            if always {
                                6
                            } else if is_tiny_hint_addr {
                                3
                            } else if callee_cold || stats.non_cold == 0 {
                                0
                            } else {
                                match single_caller_tier(ext_sym) {
                                    2 => if eff_sz <= TINY_HELPER_MAX_INSTS { 5 } else { 4 },
                                    1 => if eff_sz <= TINY_HELPER_MAX_INSTS { 3 } else { 2 },
                                    _ => 0,
                                }
                            }
                        } else if always {
                            3
                        } else {
                            single_caller_tier(ext_sym)
                        }
                    } else {
                        0
                    };
                    initial.push(InitialImportCand {
                        tier, freq, non_cold: stats.non_cold.max(usize::from(is_tiny_hint_addr)),
                        in_loop: stats.in_loop, hinted, callee_cold, eff_sz, name: ext_sym.clone(),
                    });
                }
            }
            // Under `-O3` budget pressure, rescue small/hot multi-caller imports and keep
            // tiny (`<= 48`) non-cold wrappers ahead of large single-caller bodies.
            if opt_level == OptLevel::Aggressive && prioritize_single_caller {
                let is_aarch64 = mods_ref[dst_idx]
                    .is_some_and(|(ir, _, _, _)| ir.target.arch == wz_target::Arch::AArch64);
                let high_prio_count = initial.iter().filter(|row| row.tier > 0).count();
                let max_any_sz = max_always.max(max_single_caller_insts);
                let high_prio_insts: usize = initial
                    .iter()
                    .filter(|row| row.tier > 0 && row.eff_sz <= max_any_sz)
                    .map(|row| row.eff_sz)
                    .sum();
                if is_aarch64 && initial.len() > max_funcs_per_cgu && high_prio_count >= max_funcs_per_cgu {
                    let hot_cap = if max_normal >= 110 { max_normal.max(O3_HOT_CALLEE_MAX_NORMAL) } else { max_normal };
                    for row in &mut initial {
                        if !row.callee_cold && row.non_cold > 0 && (row.freq >= 3 || row.in_loop) && row.eff_sz <= max_normal / 2 {
                            let target_tier = if row.eff_sz <= TINY_HELPER_MAX_INSTS { 5 } else { 4 };
                            row.tier = row.tier.max(target_tier);
                        } else if !row.callee_cold && row.non_cold > 0 && (row.in_loop || row.freq >= 3) && row.eff_sz <= hot_cap {
                            row.tier = row.tier.max(3);
                        } else if row.non_cold > 0
                            && row.eff_sz <= 24
                            && (row.name.starts_with("__wzdedup_")
                                || row.name.contains("drop_glue")
                                || row.name.contains("drop_in_place"))
                        {
                            row.tier = row.tier.max(5);
                        }
                    }
                } else if high_prio_insts >= max_insts_per_cgu / 2 {
                    let hot_cap = if max_normal >= 110 { max_normal.max(O3_HOT_CALLEE_MAX_NORMAL) } else { max_normal };
                    for row in &mut initial {
                        if !row.callee_cold && row.non_cold > 0 {
                            if row.eff_sz <= TINY_HELPER_MAX_INSTS {
                                row.tier = row.tier.max(5);
                            } else if (row.hinted || row.non_cold >= 2 || row.in_loop) && row.eff_sz <= hot_cap {
                                row.tier = row.tier.max(3);
                            }
                        } else if row.non_cold > 0
                            && row.eff_sz <= 24
                            && (row.name.starts_with("__wzdedup_")
                                || row.name.contains("drop_glue")
                                || row.name.contains("drop_in_place"))
                        {
                            row.tier = row.tier.max(5);
                        }
                    }
                }
            }
            initial.sort_by(|a, b| {
                if prioritize_single_caller {
                    b.tier.cmp(&a.tier).then_with(|| {
                        if a.tier > 0 {
                            a.eff_sz.cmp(&b.eff_sz)
                                .then(b.in_loop.cmp(&a.in_loop))
                                .then(b.non_cold.cmp(&a.non_cold))
                                .then(b.freq.cmp(&a.freq))
                                .then(b.hinted.cmp(&a.hinted))
                                .then(a.name.cmp(&b.name))
                        } else {
                            b.in_loop.cmp(&a.in_loop)
                                .then(b.non_cold.cmp(&a.non_cold))
                                .then(b.freq.cmp(&a.freq))
                                .then(b.hinted.cmp(&a.hinted))
                                .then(a.eff_sz.cmp(&b.eff_sz))
                                .then(a.name.cmp(&b.name))
                        }
                    })
                } else {
                    b.freq.cmp(&a.freq)
                        .then(b.hinted.cmp(&a.hinted))
                        .then(a.eff_sz.cmp(&b.eff_sz))
                        .then(a.name.cmp(&b.name))
                }
            });

            let mut queue: VecDeque<(String, usize, bool, bool)> = initial
                .into_iter()
                .map(|c| (c.name, 0, false, opt_level == OptLevel::Aggressive && c.tier >= 4))
                .collect();
            let mut tiny_transitive: VecDeque<(String, usize, bool)> = VecDeque::new();
            let mut tiny_trans_popped = 0usize;

            let mut visited: HashSet<String> = HashSet::new();
            let mut plan: Vec<(usize, String)> = Vec::new();
            let mut local_keeps: Vec<String> = Vec::new();
            let mut budget_insts = 0usize;

            loop {
                if plan.len() >= max_funcs_per_cgu || budget_insts >= max_insts_per_cgu {
                    break;
                }
                let next_item = if !queue.front().is_some_and(|x| x.3)
                    && tiny_trans_popped < 64
                    && let Some(item) = tiny_transitive.pop_front()
                {
                    tiny_trans_popped += 1;
                    Some(item)
                } else if let Some((s, d, fl, _)) = queue.pop_front() {
                    Some((s, d, fl))
                } else {
                    tiny_transitive.pop_front()
                };
                let Some((sym_name, depth, from_tiny_loop_wrapper)) = next_item else {
                    break;
                };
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

                let live_insts = count_import_insts(src_ir, func, cold_syms_ref);
                if depth > 3 && !func.meta.always_inline && !func.meta.inline_hint && live_insts > TINY_HELPER_MAX_INSTS {
                    continue;
                }
                let is_sole_caller = single_caller_tier(&sym_name) == 2;
                let is_hot_o3_callee = opt_level == OptLevel::Aggressive
                    && max_normal >= 110
                    && !func.meta.cold
                    && (from_tiny_loop_wrapper
                        || call_stats
                            .get(sym_name.as_str())
                            .is_some_and(|s| s.non_cold >= 2 || s.in_loop));
                let eff_max_normal =
                    if is_hot_o3_callee { max_normal.max(O3_HOT_CALLEE_MAX_NORMAL) } else { max_normal };
                let eff_max_hint = max_hint.max(eff_max_normal);
                let limit = thin_import_size_limit(
                    func,
                    is_sole_caller,
                    max_always,
                    eff_max_hint,
                    eff_max_normal,
                    max_single_caller_insts,
                );
                if live_insts > limit || budget_insts + live_insts > max_insts_per_cgu {
                    continue;
                }

                // Verify every function & data reference inside `func` (plus any directly
                // called private/internal helper tree in `src_ir`) can be imported or cloned
                // cleanly into `dst_idx`.
                let mut keep_syms: Vec<String> = Vec::new();
                let mut transitive_callees: Vec<String> = Vec::new();
                let mut transitive_addr_callees: Vec<String> = Vec::new();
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
                    &mut transitive_addr_callees,
                    cold_syms_ref,
                );
                if !refs_ok || budget_insts + live_insts + helper_insts > max_insts_per_cgu {
                    continue;
                }

                local_keeps.push(sym_name.clone());
                local_keeps.extend(keep_syms);
                let propagate_loop = opt_level == OptLevel::Aggressive
                    && !func.meta.cold
                    && live_insts <= TINY_HELPER_MAX_INSTS
                    && (from_tiny_loop_wrapper
                        || (depth == 0
                            && call_stats.get(sym_name.as_str()).is_some_and(|s| s.in_loop)));
                if opt_level == OptLevel::Aggressive && depth < max_depth {
                    for callee in transitive_addr_callees {
                        if let Some(&callee_owner) = symbol_owners_ref.get(&callee)
                            && callee_owner != dst_idx
                            && !visited.contains(&callee)
                            && mods_ref[callee_owner].is_some_and(|(cir, _, _, _)| {
                                func_indices_ref[callee_owner]
                                    .as_ref()
                                    .and_then(|m| m.get(callee.as_str()).copied())
                                    .is_some_and(|cfi| {
                                        let cf = &cir.functions[cfi];
                                        !cf.meta.cold
                                            && (cf.meta.always_inline || cf.meta.inline_hint)
                                            && !cf.blocks.is_empty()
                                            && count_import_insts(cir, cf, cold_syms_ref)
                                                <= TINY_HELPER_MAX_INSTS
                                    })
                            })
                        {
                            tiny_transitive.push_back((callee, depth + 1, propagate_loop));
                        }
                    }
                }
                for callee in transitive_callees {
                    if let Some(&callee_owner) = symbol_owners_ref.get(&callee)
                        && callee_owner != dst_idx
                    {
                        let is_tiny_trans = opt_level == OptLevel::Aggressive
                            && depth < max_depth
                            && !visited.contains(&callee)
                            && mods_ref[callee_owner].is_some_and(|(cir, _, _, _)| {
                                func_indices_ref[callee_owner]
                                    .as_ref()
                                    .and_then(|m| m.get(callee.as_str()).copied())
                                    .is_some_and(|cfi| {
                                        let cf = &cir.functions[cfi];
                                        !cf.meta.cold
                                            && !cf.blocks.is_empty()
                                            && count_import_insts(cir, cf, cold_syms_ref)
                                                <= TINY_HELPER_MAX_INSTS
                                    })
                            });
                        if is_tiny_trans {
                            tiny_transitive.push_back((callee, depth + 1, propagate_loop));
                        } else {
                            queue.push_back((callee, depth + 1, propagate_loop, false));
                        }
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

        let mut ext_data_refs: FxHashMap<&str, FxHashSet<usize>> = FxHashMap::default();
        for (m_idx, mod_opt) in mods.iter().enumerate() {
            let Some((ir, ext_data, _, _)) = *mod_opt else { continue; };
            for &did in ext_data {
                if let Some(d) = ir.data_objects.get(did.index()) {
                    ext_data_refs.entry(d.name.as_str()).or_default().insert(m_idx);
                }
            }
        }
        if !ext_data_refs.is_empty() {
            let mut ro_keeps: Vec<String> = Vec::new();
            for (m_idx, mod_opt) in mods.iter().enumerate() {
                let Some((ir, ext_data, _, data_secs)) = *mod_opt else { continue; };
                for (di, d) in ir.data_objects.iter().enumerate() {
                    let did = DataId::from_usize(di);
                    if !ext_data.contains(&did)
                        && !d.relocs.is_empty()
                        && let Some(ref_mods) = ext_data_refs.get(d.name.as_str())
                        && ref_mods.iter().any(|&rm| rm != m_idx)
                    {
                        record_global_rodata_reloc_keeps(ir, ext_data, data_secs, did, 0, &mut ro_keeps);
                    }
                }
            }
            data.keep_external.extend(ro_keeps);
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
    transitive_addr_callees: &mut Vec<String>,
    cold_syms: &FxHashSet<&str>,
) -> bool {
    let (direct_fids, addr_fids, ref_dids) = collect_function_global_refs(func);

    // Address-taken / EH / inline-asm function references must stay globally visible
    // (never cloned, preserving function-pointer identity across CGUs). Tiny `#[inline]`
    // callbacks (e.g. `catch_unwind::do_call`) are also queued for devirtualization inlining.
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
                if cross_depth < max_cross_depth && rf.name != root_name {
                    transitive_addr_callees.push(rf.name.clone());
                }
            }
            Some(FuncEntry::Extern(rei)) => {
                let ext = &src_ir.extern_funcs[rei as usize];
                keep_syms.push(ext.name.clone());
                if cross_depth < max_cross_depth && ext.name != root_name {
                    transitive_addr_callees.push(ext.name.clone());
                }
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
                    let rf_insts = count_import_insts(src_ir, rf, cold_syms);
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
                        transitive_addr_callees,
                        cold_syms,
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

/// Counts substantive IR instructions for ThinLTO import budgeting (see [`crate::lto_import_cost`]).
fn count_import_insts(src_ir: &Module, func: &Function, cold_syms: &FxHashSet<&str>) -> usize {
    crate::lto_import_cost::count_import_insts(src_ir, func, cold_syms)
}

fn record_global_rodata_reloc_keeps(
    src_ir: &Module,
    src_ext_data: &FxHashSet<DataId>,
    src_data_secs: &FxHashMap<DataId, String>,
    sdid: DataId,
    depth: usize,
    keep_syms: &mut Vec<String>,
) {
    if depth >= 2 { return; }
    let Some(sd) = src_ir.data_objects.get(sdid.index()) else { return; };
    if src_ext_data.contains(&sdid)
        || is_interposable_linkage(sd.linkage)
        || is_local_linkage(sd.linkage)
        || sd.linkage == Linkage::AvailableExternally
        || sd.section != DataSection::Rodata
        || sd.writable
        || sd.bytes.is_empty()
        || sd.relocs.is_empty()
        || sd.bytes.len() > MAX_CROSS_PARTITION_RODATA_RELOC_BYTES
        || sd.relocs.len() > MAX_CROSS_PARTITION_RODATA_RELOCS
        || src_data_secs.contains_key(&sdid)
        || sd.relocs.iter().any(|r| r.kind != DataRelocKind::AbsPtr)
    {
        return;
    }
    for r in &sd.relocs {
        match r.target {
            GlobalRef::Func(tfid) => match src_ir.func_index.get(tfid.index()).copied() {
                Some(FuncEntry::Defined(rfi))
                    if matches!(src_ir.functions[rfi as usize].meta.linkage, Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr) =>
                {
                    keep_syms.push(src_ir.functions[rfi as usize].name.clone());
                }
                Some(FuncEntry::Extern(rei)) => keep_syms.push(src_ir.extern_funcs[rei as usize].name.clone()),
                _ => {}
            },
            GlobalRef::Data(tdid) if tdid != sdid => {
                if let Some(td) = src_ir.data_objects.get(tdid.index())
                    && (src_ext_data.contains(&tdid)
                        || matches!(td.linkage, Linkage::External | Linkage::LinkOnceOdr | Linkage::WeakOdr))
                {
                    keep_syms.push(td.name.clone());
                    record_global_rodata_reloc_keeps(src_ir, src_ext_data, src_data_secs, tdid, depth + 1, keep_syms);
                }
            }
            GlobalRef::Data(_) => {}
        }
    }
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
        record_global_rodata_reloc_keeps(src_ir, src_ext_data, src_data_secs, sdid, 0, keep_syms);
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

#[inline]
fn thin_import_size_limit(
    func: &wz_ir::Function,
    is_sole_caller: bool,
    max_always: usize,
    max_hint: usize,
    max_normal: usize,
    max_single_caller_insts: usize,
) -> usize {
    if func.meta.always_inline {
        max_always
    } else if is_sole_caller {
        let base = if func.meta.inline_hint { max_hint } else { max_normal };
        max_single_caller_insts.max(base)
    } else if func.meta.inline_hint {
        max_hint
    } else if max_normal >= 70 && func.sig.sret_index() == Some(0) {
        max_normal + 25
    } else {
        max_normal
    }
}

#[cfg(test)]
mod thin_import_budget_tests {
    use super::*;
    use wz_ir::{FunctionMeta, ModuleBuilder, Signature, TypeId};
    use wz_target::TargetSpec;

    #[test]
    fn small_reused_import_respects_target_profile_and_budget() {
        fn first_import(arch: &str, level: OptLevel, calls: usize, limit: usize) -> String {
            let target = TargetSpec::parse(arch).unwrap();
            let sig = Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            );
            let mut src = ModuleBuilder::new(target);
            for (name, cost) in [("reused", 1), ("sole", 2)] {
                let id = src.declare_function_sig(name, sig.clone());
                let mut b = src.build_function(id);
                let entry = b.create_block();
                b.switch_to_block(entry);
                for _ in 0..cost {
                    b.memcpy(b.param(0), b.param(1), b.param(2), 1, false);
                }
                b.ret(&[]);
                b.finish();
            }
            let mut dst = ModuleBuilder::new(target);
            let reused = dst.declare_extern("reused", sig.clone());
            let sole = dst.declare_extern("sole", sig.clone());
            let root = dst.declare_function_sig("caller", sig);
            let mut b = dst.build_function(root);
            let entry = b.create_block();
            b.switch_to_block(entry);
            let args = [b.param(0), b.param(1), b.param(2)];
            for callee in std::iter::once(sole).chain(std::iter::repeat_n(reused, calls)) {
                let _ = b.call(callee, &args, TypeId::VOID, None, None);
            }
            b.ret(&[]);
            b.finish();

            let modules = [src.finish(), dst.finish()];
            let summaries = ["src", "dst"]
                .into_iter()
                .zip(&modules)
                .map(|(name, ir)| ModuleSymbolSummary::from_ir(name, ir))
                .collect();
            let data = FxHashSet::default();
            let funcs = FxHashMap::default();
            let sections = FxHashMap::default();
            // The exported helper cannot qualify on sole-caller grounds.
            let plan = WzThinData::build_with_imports_budget(
                &["reused".into()],
                summaries,
                |i| Some((&modules[i], &data, &funcs, &sections)),
                level,
                ThinImportBudget {
                    max_funcs_per_cgu: limit,
                    ..ThinImportBudget::for_opt_level(level)
                },
            );
            assert_eq!(plan.import_plans[1].len(), limit);
            plan.import_plans[1][0].1.clone()
        }
        let arm = "aarch64-apple-darwin";
        assert_eq!(first_import(arm, OptLevel::Aggressive, 3, 1), "reused");
        assert_eq!(first_import(arm, OptLevel::Aggressive, 3, 2), "sole");
        assert_eq!(first_import(arm, OptLevel::Aggressive, 2, 1), "sole");
        assert_eq!(first_import(arm, OptLevel::Default, 3, 1), "sole");
        assert_eq!(
            first_import("x86_64-unknown-linux-gnu", OptLevel::Aggressive, 3, 1),
            "sole"
        );
    }

    #[test]
    fn sole_caller_inline_hint_uses_single_caller_limit_and_o2_prioritizes_single_caller() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let mut meta = FunctionMeta::new(target.features);
        meta.inline_hint = true;
        let fid = mb.declare_function_with_meta(
            "sole_hint_helper",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Rust),
            meta,
        );
        let m = mb.finish();
        let f = m.defined_func(fid).unwrap();

        let fat = ThinImportBudget::for_fat_cgu1(OptLevel::Aggressive);
        assert_eq!(
            thin_import_size_limit(f, true, fat.max_always, fat.max_hint, fat.max_normal, fat.max_single_caller_insts),
            360
        );
        assert_eq!(
            thin_import_size_limit(f, false, fat.max_always, fat.max_hint, fat.max_normal, fat.max_single_caller_insts),
            150
        );

        let o2 = ThinImportBudget::for_opt_level(OptLevel::Default);
        assert!(o2.prioritize_single_caller);
        assert_eq!(
            thin_import_size_limit(f, true, o2.max_always, o2.max_hint, o2.max_normal, o2.max_single_caller_insts),
            150
        );
    }

    #[test]
    fn tiny_multi_caller_import_survives_inst_budget_pressure() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        let mut src = ModuleBuilder::new(target);
        for (name, cost) in [("tiny_reused", 2), ("big_sole", 20)] {
            let id = src.declare_function_sig(name, sig.clone());
            let mut b = src.build_function(id);
            let entry = b.create_block();
            b.switch_to_block(entry);
            for _ in 0..cost {
                b.memcpy(b.param(0), b.param(1), b.param(2), 1, false);
            }
            b.ret(&[]);
            b.finish();
        }
        let mut dst = ModuleBuilder::new(target);
        let tiny = dst.declare_extern("tiny_reused", sig.clone());
        let sole = dst.declare_extern("big_sole", sig.clone());
        let root = dst.declare_function_sig("caller", sig);
        let mut b = dst.build_function(root);
        let entry = b.create_block();
        b.switch_to_block(entry);
        let args = [b.param(0), b.param(1), b.param(2)];
        let _ = b.call(sole, &args, TypeId::VOID, None, None);
        let _ = b.call(tiny, &args, TypeId::VOID, None, None);
        let _ = b.call(tiny, &args, TypeId::VOID, None, None);
        b.ret(&[]);
        b.finish();

        let modules = [src.finish(), dst.finish()];
        let summaries = ["src", "dst"]
            .into_iter()
            .zip(&modules)
            .map(|(name, ir)| ModuleSymbolSummary::from_ir(name, ir))
            .collect();
        let data = FxHashSet::default();
        let funcs = FxHashMap::default();
        let sections = FxHashMap::default();
        let plan = WzThinData::build_with_imports_budget(
            &["tiny_reused".into()],
            summaries,
            |i| Some((&modules[i], &data, &funcs, &sections)),
            OptLevel::Aggressive,
            ThinImportBudget {
                max_funcs_per_cgu: 10,
                max_insts_per_cgu: 21,
                ..ThinImportBudget::for_opt_level(OptLevel::Aggressive)
            },
        );
        assert_eq!(plan.import_plans[1][0].1, "tiny_reused");
    }
}

