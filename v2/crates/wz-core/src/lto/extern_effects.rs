//! Cross-partition external function effect summary propagation for partitioned ThinLTO.
//!
//! Computes globally sound [`FnEffectSummary`] facts (`readnone`, `readonly`, `nounwind`,
//! `willreturn`, `cannot_panic`, `nocapture_params`, `param_write_end`) across ThinLTO
//! partitions in parallel so post-LTO passes (`GvnPass`, `DseAdcePass`, `LicmPass`,
//! `HeapOptPass`) retain exact callee memory/capture/readonly facts across partition cuts.

use std::sync::Arc;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{DataId, DataSection, Linkage, Module};
use wz_opt::analysis::alias::{compute_module_effects_with_extern_nounwind, FnEffectSummary};
use wz_opt::analysis::alias_scope::alias_read_bounds::infer_prefix_summary;
use wz_opt::analysis::alias_scope::push_scoped_extern_effects;
use wz_opt::analysis::CallGraph;

use crate::lto::{
    ImportedRodata, apply_rodata_entries_to_module, extract_importable_rodata, is_local_linkage,
    merge_rodata_entry,
};
use crate::module::CoreModule;
use crate::pre_lto::WzModuleMeta;

#[inline]
fn is_interposable(linkage: Linkage) -> bool {
    matches!(
        linkage,
        Linkage::WeakAny | Linkage::LinkOnceAny | Linkage::Common
    )
}

#[inline]
fn has_useful_effect(s: &FnEffectSummary) -> bool {
    s.readnone
        || s.readonly
        || s.nounwind
        || s.willreturn
        || s.cannot_panic
        || s.nocapture_params.iter().any(|&b| b)
        || s.param_write_end.iter().any(Option::is_some)
        || s.vec_slot_safe_params != 0
        || s.prefix_summary.is_some()
}

fn meet_summaries(a: &mut FnEffectSummary, b: &FnEffectSummary) -> bool {
    if a.nocapture_params.len() != b.nocapture_params.len()
        || a.param_write_end.len() != b.param_write_end.len()
    {
        return false;
    }
    a.readnone &= b.readnone;
    a.readonly &= b.readonly;
    a.nounwind &= b.nounwind;
    a.willreturn &= b.willreturn;
    a.cannot_panic &= b.cannot_panic;
    a.vec_slot_safe_params &= b.vec_slot_safe_params;
    if a.prefix_summary != b.prefix_summary {
        a.prefix_summary = None;
    }
    for (da, &db) in a.nocapture_params.iter_mut().zip(&b.nocapture_params) {
        *da &= db;
    }
    for (da, &db) in a.param_write_end.iter_mut().zip(&b.param_write_end) {
        *da = match (*da, db) {
            (Some(x), Some(y)) => Some(x.max(y)),
            _ => None,
        };
    }
    a.alloc_kind = None;
    true
}

/// Computes globally verified cross-partition [`FnEffectSummary`] entries across `partitions`.
///
/// A symbol receives an entry ONLY if at least one partition defines it with non-local,
/// non-`AvailableExternally`, non-interposable linkage and a non-empty body, NO partition
/// defines a conflicting/interposable/empty/aliased symbol with the same name, and all
/// definitions agree on signature arity (merging conservatively via lattice meet).
pub fn compute_partitions_extern_effects(
    partitions: &[(Module, WzModuleMeta)],
    extern_nounwind: Option<&FxHashSet<String>>,
    rounds: usize,
) -> Option<Arc<FxHashMap<String, FnEffectSummary>>> {
    let mods: Vec<&Module> = partitions.iter().map(|(ir, _)| ir).collect();
    compute_modules_extern_effects(&mods, extern_nounwind, rounds)
}

/// Computes globally verified cross-CGU [`FnEffectSummary`] entries across a slice of
/// [`CoreModule`]s inside a ThinLTO session (`CoreThinSession`).
pub fn compute_core_modules_extern_effects(
    modules: &[CoreModule],
    extern_nounwind: Option<&FxHashSet<String>>,
    rounds: usize,
) -> Option<Arc<FxHashMap<String, FnEffectSummary>>> {
    let mods: Vec<&Module> = modules.iter().map(|m| &m.ir).collect();
    compute_modules_extern_effects(&mods, extern_nounwind, rounds)
}

fn compute_modules_extern_effects(
    modules: &[&Module],
    extern_nounwind: Option<&FxHashSet<String>>,
    rounds: usize,
) -> Option<Arc<FxHashMap<String, FnEffectSummary>>> {
    if modules.len() < 2 || rounds == 0 {
        return None;
    }

    // Collect globally tainted symbol names that must never receive cross-partition summaries.
    let mut tainted: FxHashSet<String> = FxHashSet::default();
    let mut def_arities: FxHashMap<String, usize> = FxHashMap::default();
    for &ir in modules {
        for alias in &ir.aliases {
            tainted.insert(alias.name.clone());
            if let Some(tf) = ir.defined_func(alias.target) {
                tainted.insert(tf.name.clone());
            }
        }
        for f in &ir.functions {
            if f.meta.linkage == Linkage::AvailableExternally {
                continue;
            }
            if is_local_linkage(f.meta.linkage) {
                continue;
            }
            if is_interposable(f.meta.linkage) || f.blocks.is_empty() {
                tainted.insert(f.name.clone());
                continue;
            }
            let arity = f.sig.params.len();
            if let Some(&prev) = def_arities.get(&f.name) {
                if prev != arity {
                    tainted.insert(f.name.clone());
                }
            } else {
                def_arities.insert(f.name.clone(), arity);
            }
        }
    }

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8)
        .min(modules.len())
        .max(1);
    let chunk_size = modules.len().div_ceil(workers);
    let tainted_ref = &tainted;

    let call_graphs: Vec<CallGraph> = if modules.len() >= 2 && workers > 1 {
        std::thread::scope(|scope| {
            let handles: Vec<_> = modules
                .chunks(chunk_size)
                .map(|chunk| scope.spawn(move || chunk.iter().map(|&ir| CallGraph::compute(ir)).collect::<Vec<_>>()))
                .collect();
            let mut all = Vec::with_capacity(modules.len());
            for h in handles {
                all.extend(h.join().expect("extern_effects callgraph worker panicked"));
            }
            all
        })
    } else {
        modules.iter().map(|&ir| CallGraph::compute(ir)).collect()
    };

    let mut current: Option<Arc<FxHashMap<String, FnEffectSummary>>> = None;

    for _round in 0..rounds {
        let prev_arc = current.clone();
        let per_part: Vec<Vec<(String, FnEffectSummary)>> = if modules.len() >= 2 && workers > 1 {
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for (mod_chunk, cg_chunk) in modules.chunks(chunk_size).zip(call_graphs.chunks(chunk_size)) {
                    let prev_clone = prev_arc.clone();
                    handles.push(scope.spawn(move || {
                        let _guard = push_scoped_extern_effects(prev_clone);
                        let mut out = Vec::new();
                        for (&ir, cg) in mod_chunk.iter().zip(cg_chunk.iter()) {
                            collect_partition_effects(ir, cg, extern_nounwind, tainted_ref, &mut out);
                        }
                        out
                    }));
                }
                let mut all = Vec::with_capacity(workers);
                for h in handles {
                    all.push(h.join().expect("extern_effects worker panicked"));
                }
                all
            })
        } else {
            let _guard = push_scoped_extern_effects(prev_arc);
            let mut out = Vec::new();
            for (&ir, cg) in modules.iter().zip(call_graphs.iter()) {
                collect_partition_effects(ir, cg, extern_nounwind, tainted_ref, &mut out);
            }
            vec![out]
        };

        let mut merged: FxHashMap<String, Option<FnEffectSummary>> = FxHashMap::default();
        for batch in per_part {
            for (name, mut sum) in batch {
                sum.alloc_kind = None;
                match merged.entry(name) {
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(Some(sum));
                    }
                    std::collections::hash_map::Entry::Occupied(mut e) => {
                        if let Some(ref mut cur) = *e.get_mut()
                            && !meet_summaries(cur, &sum)
                        {
                            *e.get_mut() = None;
                        }
                    }
                }
            }
        }

        let mut next: FxHashMap<String, FnEffectSummary> =
            FxHashMap::with_capacity_and_hasher(merged.len(), Default::default());
        for (name, opt_sum) in merged {
            if let Some(sum) = opt_sum
                && has_useful_effect(&sum)
            {
                next.insert(name, sum);
            }
        }
        if next.is_empty() {
            return None;
        }
        let unchanged = current.as_deref().is_some_and(|prev| *prev == next);
        current = Some(Arc::new(next));
        if unchanged {
            break;
        }
    }

    current
}

fn collect_partition_effects(
    ir: &Module,
    cg: &CallGraph,
    extern_nounwind: Option<&FxHashSet<String>>,
    tainted: &FxHashSet<String>,
    out: &mut Vec<(String, FnEffectSummary)>,
) {
    let effects = compute_module_effects_with_extern_nounwind(ir, cg, extern_nounwind);
    for f in &ir.functions {
        if f.meta.linkage == Linkage::AvailableExternally
            || is_local_linkage(f.meta.linkage)
            || is_interposable(f.meta.linkage)
            || f.blocks.is_empty()
            || tainted.contains(&f.name)
        {
            continue;
        }
        if let Some(sum) = effects.get(&f.id) {
            let mut sum = sum.clone();
            sum.prefix_summary = infer_prefix_summary(ir, f).map(Box::new);
            out.push((f.name.clone(), sum));
        }
    }
}

/// Collects small, defined, non-interposable immutable `.rodata` objects (both reloc-free
/// and `AbsPtr`-reloc-bearing) across ThinLTO [`CoreModule`]s so parallel CGU workers can
/// import them as `Linkage::AvailableExternally` without mutating shared session modules.
pub fn collect_core_modules_rodata_entries(
    modules: &[CoreModule],
) -> FxHashMap<String, ImportedRodata> {
    if modules.len() < 2 {
        return FxHashMap::default();
    }
    let mut rodata_map: FxHashMap<String, Option<ImportedRodata>> = FxHashMap::default();
    for cm in modules {
        let alias_links: FxHashMap<DataId, Linkage> = cm
            .data_aliases
            .iter()
            .map(|&(aid, _, link, _)| (aid, link))
            .collect();
        for (di, d) in cm.ir.data_objects.iter().enumerate() {
            let did = DataId::from_usize(di);
            let eff_link = alias_links.get(&did).copied().unwrap_or(d.linkage);
            if eff_link == Linkage::AvailableExternally || is_local_linkage(eff_link) {
                continue;
            }
            if cm.extern_data.contains(&did) {
                if alias_links.contains_key(&did) {
                    rodata_map.insert(d.name.clone(), None);
                }
                continue;
            }
            let entry = extract_importable_rodata(
                &cm.ir,
                &cm.extern_data,
                &cm.dllimport_funcs,
                &cm.dllimport_data,
                &cm.data_link_sections,
                &alias_links,
                did,
                d,
                eff_link,
            );
            merge_rodata_entry(&mut rodata_map, d.name.clone(), entry);
        }
    }
    rodata_map
        .into_iter()
        .filter_map(|(k, v)| v.map(|val| (k, val)))
        .collect()
}

/// Collects reloc-free immutable `.rodata` payloads across ThinLTO [`CoreModule`]s.
pub fn collect_core_modules_rodata_map(
    modules: &[CoreModule],
) -> FxHashMap<String, (Vec<u8>, u32)> {
    collect_core_modules_rodata_entries(modules)
        .into_iter()
        .filter(|(_, entry)| entry.relocs.is_empty())
        .map(|(k, entry)| (k, (entry.bytes, entry.align)))
        .collect()
}

/// Applies precomputed immutable `.rodata` entries (including `AbsPtr` relocations) to
/// matching external declarations in `dst_ir` as `Linkage::AvailableExternally`.
pub fn apply_rodata_entries_to_ir(
    dst_ir: &mut Module,
    dst_meta: &mut WzModuleMeta,
    rodata_map: &FxHashMap<String, ImportedRodata>,
) -> usize {
    apply_rodata_entries_to_module(dst_ir, dst_meta, rodata_map)
}

/// Applies precomputed immutable `.rodata` definitions to matching external declarations
/// in `dst_ir` as `Linkage::AvailableExternally` (demoted back before object emission).
pub fn apply_rodata_map_to_ir(
    dst_ir: &mut Module,
    dst_meta: &WzModuleMeta,
    rodata_map: &FxHashMap<String, (Vec<u8>, u32)>,
) -> usize {
    if rodata_map.is_empty() {
        return 0;
    }
    let alias_ids: FxHashSet<DataId> = dst_meta
        .data_aliases
        .iter()
        .map(|&(aid, _, _, _)| aid)
        .collect();
    let mut imported = 0usize;
    for (di, dst_obj) in dst_ir.data_objects.iter_mut().enumerate() {
        let did = DataId::from_usize(di);
        if !dst_meta.extern_data.contains(&did)
            || alias_ids.contains(&did)
            || dst_meta.dllimport_data.contains(&did)
            || !dst_obj.bytes.is_empty()
            || !dst_obj.relocs.is_empty()
            || dst_obj.linkage != Linkage::External
            || dst_obj.section == DataSection::Tls
            || dst_meta.data_link_sections.contains_key(&did)
        {
            continue;
        }
        if let Some((src_bytes, src_align)) = rodata_map.get(&dst_obj.name) {
            dst_obj.bytes = src_bytes.clone();
            dst_obj.section = DataSection::Rodata;
            dst_obj.writable = false;
            dst_obj.align = (*src_align).max(1);
            dst_obj.linkage = Linkage::AvailableExternally;
            imported += 1;
        }
    }
    imported
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{ModuleBuilder, Signature, TypeId, ValueFlags};
    use wz_target::{CallingConv, TargetSpec};

    #[test]
    fn propagates_readonly_and_nocapture_across_partitions() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let sig = Signature::new(vec![TypeId::PTR], vec![TypeId::I64], CallingConv::Rust);

        // Partition 0 defines `read_u64(ptr) -> i64` (readonly + nocapture + nounwind).
        let mut p0 = ModuleBuilder::new(target);
        let f0 = p0.declare_function_sig("read_u64", sig.clone());
        {
            let mut b = p0.build_function(f0);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let ptr = b.param(0);
            let v = b.load(ptr, TypeId::I64, 8);
            b.ret(&[v]);
            b.finish();
        }
        let mut m0 = p0.finish();
        m0.functions[0].meta.linkage = Linkage::External;
        m0.functions[0].values[0].flags =
            ValueFlags(m0.functions[0].values[0].flags.0 | ValueFlags::READ_ONLY.0);

        // Partition 1 calls extern `read_u64` inside `wrapper(ptr) -> i64`.
        let mut p1 = ModuleBuilder::new(target);
        let ext = p1.declare_extern("read_u64", sig.clone());
        let f1 = p1.declare_function_sig("wrapper", sig);
        {
            let mut b = p1.build_function(f1);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let ptr = b.param(0);
            let r = b.call(ext, &[ptr], TypeId::I64, None, None).unwrap();
            b.ret(&[r]);
            b.finish();
        }
        let mut m1 = p1.finish();
        m1.functions[0].meta.linkage = Linkage::External;

        let parts = vec![
            (m0, WzModuleMeta::default()),
            (m1, WzModuleMeta::default()),
        ];
        let fx = compute_partitions_extern_effects(&parts, None, 2)
            .expect("should produce cross-partition effect table");
        let s0 = fx.get("read_u64").expect("read_u64 summarized");
        assert!(s0.readonly && s0.nounwind && s0.nocapture_params == vec![true]);
        assert_eq!(s0.param_write_end, vec![Some(0)]);
        // Round 2 propagates `read_u64`'s readonly/nocapture into `wrapper`!
        let s1 = fx.get("wrapper").expect("wrapper summarized via round 2");
        assert!(s1.readonly && s1.nounwind && s1.nocapture_params == vec![true]);
        assert_eq!(s1.param_write_end, vec![Some(0)]);
    }

    #[test]
    fn collects_and_applies_core_module_rodata_map() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m0 = Module::new(target);
        m0.data_objects.push(wz_ir::DataObject {
            id: DataId::new(0),
            name: "LUT_BYTES".to_owned(),
            bytes: vec![1, 2, 3, 4],
            align: 4,
            writable: false,
            section: DataSection::Rodata,
            linkage: Linkage::External,
            visibility: wz_ir::Visibility::Default,
            relocs: Vec::new(),
        });
        let cm0 = CoreModule::from_ir("cgu0".to_owned(), m0);

        let mut m1 = Module::new(target);
        m1.data_objects.push(wz_ir::DataObject {
            id: DataId::new(0),
            name: "LUT_BYTES".to_owned(),
            bytes: Vec::new(),
            align: 1,
            writable: false,
            section: DataSection::Rodata,
            linkage: Linkage::External,
            visibility: wz_ir::Visibility::Default,
            relocs: Vec::new(),
        });
        let mut cm1 = CoreModule::from_ir("cgu1".to_owned(), m1);
        cm1.extern_data.insert(DataId::new(0));

        let map = collect_core_modules_rodata_map(&[cm0, cm1.clone()]);
        assert_eq!(map.get("LUT_BYTES"), Some(&(vec![1, 2, 3, 4], 4)));

        let meta1 = WzModuleMeta::from_module(&cm1);
        let mut dst_ir = cm1.ir.clone();
        let imported = apply_rodata_map_to_ir(&mut dst_ir, &meta1, &map);
        assert_eq!(imported, 1);
        assert_eq!(dst_ir.data_objects[0].bytes, vec![1, 2, 3, 4]);
        assert_eq!(dst_ir.data_objects[0].linkage, Linkage::AvailableExternally);
    }
}
