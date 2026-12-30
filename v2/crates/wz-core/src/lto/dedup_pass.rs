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

#[derive(Hash, PartialEq, Eq)]
pub(super) enum DedupGroupKey<'a> {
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
pub(super) fn collect_pinned_func_names<'a>(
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
    let all_asm_ref = &all_global_asm;

    let scan_mod = |ir: &Module, meta: &WzModuleMeta, pinned: &mut FxHashSet<String>| {
        for u in &meta.used_symbols {
            pinned.insert(u.clone());
            for var in root_name_variants(u) {
                pinned.insert(var.to_owned());
            }
        }
        for &fid in meta.fn_link_sections.keys() {
            pin_fid(ir, fid, pinned);
        }
        for &fid in &meta.dllexport_funcs {
            pin_fid(ir, fid, pinned);
        }
        for name in &meta.dllexport_func_aliases {
            pinned.insert(name.clone());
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
                    pin_fid(ir, fid, pinned);
                }
            }
        }
        for a in &ir.aliases {
            pinned.insert(a.name.clone());
            pin_fid(ir, a.target, pinned);
        }
        for f in &ir.functions {
            if f.meta.pin_identity || !is_rust_or_promoted_mangled(&f.name) {
                pinned.insert(f.name.clone());
            }
            if let Some(pers) = f.meta.personality {
                pin_fid(ir, pers, pinned);
            }
            if !all_asm_ref.is_empty()
                && all_asm_ref.iter().any(|asm| asm.contains(f.name.as_str()))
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
                            pin_fid(ir, FuncId::new(raw), pinned);
                        }
                        Opcode::LandingPad | Opcode::CatchSwitch => {
                            if let Some(EhAux::LandingPad {
                                personality,
                                clauses,
                                ..
                            }) = f.aux_eh.get(inst.aux as usize)
                            {
                                pin_fid(ir, *personality, pinned);
                                for clause in clauses {
                                    match *clause {
                                        EhClause::Catch(GlobalRef::Func(fid)) => {
                                            pin_fid(ir, fid, pinned);
                                        }
                                        EhClause::Filter(ref gs) => {
                                            for &g in gs {
                                                if let GlobalRef::Func(fid) = g {
                                                    pin_fid(ir, fid, pinned);
                                                }
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        Opcode::InlineAsm | Opcode::InlineAsmBr => {
                            if let Some(asm) = f.aux_asm.get(inst.aux as usize) {
                                for op in &asm.operands {
                                    if let AsmOperandKind::Sym(GlobalRef::Func(fid)) = *op {
                                        pin_fid(ir, fid, pinned);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    };

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8)
        .min(mods.len())
        .max(1);
    if workers > 1 && mods.len() >= 2 {
        let chunk_size = mods.len().div_ceil(workers);
        let locals: Vec<FxHashSet<String>> = std::thread::scope(|scope| {
            let handles: Vec<_> = mods
                .chunks(chunk_size)
                .map(|chunk| {
                    scope.spawn(move || {
                        let mut local = FxHashSet::default();
                        for &(ir, meta) in chunk {
                            scan_mod(ir, meta, &mut local);
                        }
                        local
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("collect_pinned_func_names worker panicked"))
                .collect()
        });
        for local in locals {
            pinned.extend(local);
        }
    } else {
        for &(ir, meta) in &mods {
            scan_mod(ir, meta, &mut pinned);
        }
    }
    pinned
}

pub(super) fn apply_non_addr_taken_unnamed_addr(ir: &mut Module, pinned: &FxHashSet<String>) -> usize {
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

pub(super) const DEFAULT_DEDUP_ROUNDS: usize = 6;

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
pub(super) struct CanonDataReloc {
    offset: u32,
    kind: u8,
    addend: i64,
    is_data: bool,
    target_name: String,
}

pub(super) fn canonicalize_rodata_relocs(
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
                } else {
                    let f = ir.defined_func(fid)?;
                    if is_local_linkage(f.meta.linkage)
                        || f.meta.linkage == Linkage::AvailableExternally
                    {
                        return None;
                    }
                    f.name.as_str()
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

/// Two-phase cross-partition deduplication of identical local (`Internal`/`Private`)
/// unnamed immutable `.rodata` and acyclic `DataRelRo` objects across ThinLTO partitions.
///
/// - **Phase 1 (Plain `.rodata`)**: deduplicates relocation-free anonymous immutable
///   rodata (`len >= 1` when referenced by an eligible local `DataRelRo`, or `len >= 4`
///   otherwise, skipping unreferenced 4/8/16-byte naturally aligned literals on Mach-O/ELF
///   so `Literal4`/`Literal8`/`Literal16` lets the linker deduplicate them with zero
///   external symbol or GOT cost).
/// - **Phase 2 (`DataRelRo` fixpoint, up to 4 rounds)**: runs AFTER Phase 1 promotes
///   referenced plain rodata to hidden `External` `__wz_shrod_*` symbols. Every `DataRelRo`
///   relocation must target an already-external non-local symbol (never a local unpromoted
///   symbol, alias, or self-ref), guaranteeing DAG induction (zero cycles) so multi-hop
///   `panic::Location`, `&'static str`, and vtable chains collapse cleanly.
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

    const MAX_RELRO_ROUNDS: usize = 4;

    // Collect pre-existing `__wz_shrod_*` names once across all partitions so fresh
    // synthesized names never collide across Phase 1 and Phase 2 rounds.
    let mut reserved_names: FxHashSet<String> = FxHashSet::default();
    let mut relro_ref_dids: Vec<FxHashSet<DataId>> = Vec::with_capacity(partitions.len());
    let mut any_relro_candidate = false;
    for (ir, meta) in partitions.iter() {
        for f in &ir.functions {
            if f.name.starts_with("__wz_shrod_") {
                reserved_names.insert(f.name.clone());
            }
        }
        for a in &ir.aliases {
            if a.name.starts_with("__wz_shrod_") {
                reserved_names.insert(a.name.clone());
            }
        }
        for e in &ir.extern_funcs {
            if e.name.starts_with("__wz_shrod_") {
                reserved_names.insert(e.name.clone());
            }
        }
        let mut refs: FxHashSet<DataId> = FxHashSet::default();
        for (di, d) in ir.data_objects.iter().enumerate() {
            if d.name.starts_with("__wz_shrod_") {
                reserved_names.insert(d.name.clone());
            }
            if !d.relocs.is_empty()
                && is_local_linkage(d.linkage)
                && !d.writable
                && d.section == DataSection::Rodata
                && d.bytes.len() >= 8
                && is_safe_anon_rodata_name(&d.name)
                && !meta.extern_data.contains(&DataId::from_usize(di))
            {
                any_relro_candidate = true;
                for r in &d.relocs {
                    if let GlobalRef::Data(target_did) = r.target {
                        refs.insert(target_did);
                    }
                }
            }
        }
        relro_ref_dids.push(refs);
    }

    let apply_round = |partitions: &mut [(Module, WzModuleMeta)],
                       reserved_names: &mut FxHashSet<String>,
                       relro_phase: bool,
                       relro_refs: &[FxHashSet<DataId>]|
     -> usize {
        let (promoted, replaced): (
            Vec<(usize, usize, String, u32)>,
            Vec<(usize, usize, String, u32)>,
        ) = {
            let parts_ref: &[(Module, WzModuleMeta)] = &*partitions;
            let mut local_sym_names: FxHashSet<&str> = FxHashSet::default();
            if relro_phase {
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
                let is_coff = ir.target.object_format() == wz_target::ObjectFormat::Coff;
                let mut alias_ids: FxHashSet<DataId> = FxHashSet::default();
                for &(aid, tid, _, _) in &meta.data_aliases {
                    alias_ids.insert(aid);
                    alias_ids.insert(tid);
                }
                let used_set: FxHashSet<&str> =
                    meta.used_symbols.iter().map(String::as_str).collect();
                let has_global_asm = !ir.global_asm.is_empty();
                let mut cands: Vec<RodataCandidate> = Vec::new();
                for (di, d) in ir.data_objects.iter().enumerate() {
                    let did = DataId::from_usize(di);
                    let has_relocs = !d.relocs.is_empty();
                    if has_relocs != relro_phase {
                        continue;
                    }
                    let len = d.bytes.len();
                    let size_ok = if relro_phase {
                        len >= 8
                    } else if relro_refs[pi].contains(&did) {
                        len >= 1
                    } else {
                        let is_linker_merged_literal =
                            !is_coff && matches!(len, 4 | 8 | 16) && d.align <= len as u32;
                        len >= 4 && !is_linker_merged_literal
                    };
                    let name_ok = if relro_phase {
                        is_safe_anon_rodata_name(&d.name)
                    } else {
                        is_unnamed_dedup_rodata_name(&d.name)
                    };
                    if !size_ok
                        || !is_local_linkage(d.linkage)
                        || d.writable
                        || d.section != DataSection::Rodata
                        || meta.extern_data.contains(&did)
                        || alias_ids.contains(&did)
                        || used_set.contains(d.name.as_str())
                        || meta.data_link_sections.contains_key(&did)
                        || meta.dllexport_data.contains(&did)
                        || !name_ok
                        || (has_global_asm
                            && ir.global_asm.iter().any(|asm| asm.contains(d.name.as_str())))
                    {
                        continue;
                    }
                    let canon_relocs = if relro_phase {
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
                        len,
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

            let mut hash_groups: FxHashMap<
                (usize, [u8; 32]),
                Vec<(usize, usize, Vec<CanonDataReloc>)>,
            > = FxHashMap::default();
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
            reserved_names.insert(canon_name.clone());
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
    };

    // Phase 1: plain relocation-free anonymous `.rodata`.
    let mut total_deduped = apply_round(partitions, &mut reserved_names, false, &relro_ref_dids);

    // Phase 2: bounded fixpoint over acyclic `DataRelRo` objects referencing promoted
    // `__wz_shrod_*` or existing external/global targets.
    if any_relro_candidate {
        for _ in 0..MAX_RELRO_ROUNDS {
            let round_deduped =
                apply_round(partitions, &mut reserved_names, true, &relro_ref_dids);
            if round_deduped == 0 {
                break;
            }
            total_deduped += round_deduped;
        }
    }

    total_deduped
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

/// Pre-partition variant of [`dedup_identical_functions`] used before ThinLTO partitioning
/// and cross-crate inlining: preserves small/inlinable monomorphizations (such as `tokio`'s
/// TLS/coop helpers, `core::fmt` formatters, and small `drop_glue`s) locally so inlining and
/// `FormatOptPass` run at full fidelity while post-opt ICF still deduplicates any survivors.
pub(super) fn dedup_identical_functions_pre_partition(inputs: &mut [LtoInputModule]) -> usize {
    dedup_identical_functions_inner(inputs, DEFAULT_DEDUP_ROUNDS, true)
}

pub(super) fn dedup_identical_functions_with_max_rounds(
    inputs: &mut [LtoInputModule],
    max_rounds: usize,
) -> usize {
    dedup_identical_functions_inner(inputs, max_rounds, false)
}

fn dedup_identical_functions_inner(
    inputs: &mut [LtoInputModule],
    max_rounds: usize,
    preserve_inlinable: bool,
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
    dedup_rust_locals_inner(inputs, &mut reserved_names, true, max_rounds, preserve_inlinable)
}

/// Deduplicates structurally identical `Internal`/`Private` Rust-mangled monomorphizations
/// across `inputs` before remaining non-identical collisions are disambiguated.
///
/// The canonical copy is promoted to hidden `Linkage::External` under a compact
/// `__wzdedup_<hash16>` symbol name, and each identical duplicate is rewritten in place
/// into an `ExternFunc` referencing that symbol (keeping its `FuncId` slot stable so
/// intra-module references require no rewriting).
pub(super) fn dedup_internal_rust_symbols(
    inputs: &mut [LtoInputModule],
    reserved_names: &mut FxHashSet<String>,
) {
    let _ = dedup_rust_locals_inner(inputs, reserved_names, false, DEFAULT_DEDUP_ROUNDS, false);
}

#[inline]
fn should_preserve_inlinable_pre_partition(f: &Function) -> bool {
    if f.meta.no_inline {
        return false;
    }
    let is_drop_glue = f.name.contains("13drop_in_place")
        || f.name.contains("9drop_glue")
        || f.name.contains("4Drop4drop");
    if f.meta.cold && !is_drop_glue {
        return false;
    }
    if f.meta.always_inline || f.name.contains("4core3fmt") {
        return true;
    }
    let cap = if is_drop_glue {
        128
    } else if f.meta.inline_hint {
        140
    } else {
        64
    };
    let mut live = 0usize;
    for bi in 0..f.blocks.len() {
        for iid in f.block_insts(BlockId::from_usize(bi)) {
            if !matches!(
                f.insts[iid.index()].op,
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
                    | Opcode::AddrOfGlobal
            ) {
                live += 1;
                if live > cap {
                    return false;
                }
            }
        }
    }
    true
}

pub(super) fn dedup_rust_locals_inner(
    inputs: &mut [LtoInputModule],
    reserved_names: &mut FxHashSet<String>,
    post_opt_mode: bool,
    max_rounds: usize,
    preserve_inlinable: bool,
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
        let mut winner_opt_levels: FxHashMap<(usize, usize), OptLevel> = FxHashMap::default();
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
                        || f.meta.opt_level == OptLevel::None
                        || !is_rust_or_promoted_mangled(&f.name)
                        || (preserve_inlinable && should_preserve_inlinable_pre_partition(f))
                        || (!post_opt_mode
                            && rust_local_counts.get(f.name.as_str()).copied().unwrap_or(0) < 2)
                        || f.blocks.is_empty()
                        || used_set.contains(f.name.as_str())
                        || m.meta.fn_link_sections.contains_key(&f.id)
                        || m.meta.dllexport_funcs.contains(&f.id)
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
                            let dup_opt = inputs[m_idx].ir.functions[fi].meta.opt_level;
                            let base_opt = inputs[*m_can].ir.functions[*fi_can].meta.opt_level;
                            winner_opt_levels
                                .entry((*m_can, *fi_can))
                                .and_modify(|cur| *cur = prefer_higher_opt_level(*cur, dup_opt))
                                .or_insert_with(|| prefer_higher_opt_level(base_opt, dup_opt));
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
            if let Some(&best_opt) = winner_opt_levels.get(&(m_can, fi_can)) {
                f.meta.opt_level = prefer_higher_opt_level(f.meta.opt_level, best_opt);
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
                        import_module: None,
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

pub(super) fn disambiguate_internal_symbols_inner(inputs: &mut [LtoInputModule], run_dedup: bool) {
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
                    renamed_used.insert(old.clone(), new_name.clone());
                }
                if m.meta.dllexport_func_aliases.remove(&old) {
                    m.meta.dllexport_func_aliases.insert(new_name.clone());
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

