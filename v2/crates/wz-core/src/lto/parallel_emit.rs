//! Parallel cross-crate ThinLTO partition optimization, ICF, and object emission.

use std::collections::{HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, BlockId, CallTarget, DataId, DataObject as IrDataObject,
    DataReloc as IrDataReloc, DataSection as IrDataSection, EhAux, EhClause, FuncEntry, FuncId,
    Function as IrFunction, FunctionMeta as IrFunctionMeta, GlobalRef, InstFlags,
    Linkage as IrLinkage, Module as IrModule, Opcode, Signature as IrSignature,
};
use wz_target::{OptLevel, Os};

use crate::emit::{
    EmitOptions, MonoEmitInfo, ObjectArtifactKind, WFC6_NS_OBJECT, WzLtoMode, active_content_cache,
    active_object_cache, compiler_build_id, demote_available_externally_for_ir_meta,
    demote_available_externally_for_module, demote_available_externally_funcs_for_module,
    drop_ir_function_bodies, is_mono_cache_enabled_for, object_cache_key_with_kind_and_nounwind,
};
use crate::emit::artifacts::CoreTargetMachine;
use crate::lto::{
    WzThinData, compute_partitions_extern_effects, dedup_cross_partition_rodata,
    dedup_identical_partition_functions_with_max_rounds, effective_partition_opt_level,
    gc_and_reinternalize_partitions, gc_dead_module_items, hide_non_exported_exe_symbols,
    import_immutable_rodata_into_partitions, import_thin_functions_with_dll,
    internalize_partition_module, mark_partition_non_addr_taken_unnamed_addr,
    merge_and_icf_post_late_partitions, module_inst_weight,
    recompute_partitions_extern_nounwind,
};
use crate::lto::rlib_scan::format_temp_artifact_path;
use crate::module::CoreModule as WzModule;
use crate::pre_lto::WzModuleMeta;

/// Result of emitting one LTO partition object file.
#[derive(Clone, Debug)]
pub struct EmittedPartition {
    pub name: String,
    pub object_path: PathBuf,
}

/// Graphs above `6_000` live functions in `Fat` (e.g. `just`, `bat`, `helix`) or `4_000`
/// in `Auto` use parallel partitioned cross-crate ThinLTO to keep multi-core scaling,
/// avoid cross-crate single-caller bloat, and stay below Windows' 65,279 COFF section limit.
pub fn should_use_whole_module_fat_lto(mode: WzLtoMode, total_live_funcs: usize) -> bool {
    match mode {
        WzLtoMode::Fat => total_live_funcs <= 6_000,
        WzLtoMode::Auto => total_live_funcs <= 4_000,
        WzLtoMode::Thin | WzLtoMode::Off => false,
    }
}

/// Emits or fetches from `WFC6_NS_OBJECT` a native-only object for an LTO partition
/// or FatLTO module, attaching `WFC6_NS_MONO_BODY` metadata when enabled (respecting
/// the ARM64 `-O0` guard) and passing `threads` into the backend emitter.
///
/// Skips `WFC6_NS_OBJECT` RAM caching at `-O0` or for post-LTO partitions where reuse
/// is near zero to avoid BLAKE3 hashing, full object `Arc<[u8]>` copies, and LRU contention.
pub fn write_native_object_cached(
    tm: &CoreTargetMachine,
    opts: &EmitOptions,
    wz_mod: &mut WzModule,
    threads: usize,
    out_path: &Path,
    is_post_lto_partition: bool,
    extern_nounwind: Option<&FxHashSet<String>>,
) -> Result<(), String> {
    let emitter = tm.emitter.as_ref();
    let obj_cache = if opts.opt_level == OptLevel::None || is_post_lto_partition {
        None
    } else {
        active_object_cache()
    };
    let need_mono = is_mono_cache_enabled_for(opts.opt_level) && active_content_cache().is_some();
    let build_id = if obj_cache.is_some() || need_mono {
        compiler_build_id(&tm.settings.rustc_version)
    } else {
        None
    };
    let cache_key = obj_cache.as_ref().and_then(|_| {
        build_id.map(|bid| {
            let mut k = object_cache_key_with_kind_and_nounwind(
                &bid,
                &tm.settings,
                &wz_mod.ir.target,
                emitter,
                opts,
                wz_mod,
                ObjectArtifactKind::NativeOnly,
                None,
                extern_nounwind,
            );
            if opts.opt_level == OptLevel::None && !tm.patchable_o0 {
                let mut kh = blake3::Hasher::new();
                kh.update(&k);
                kh.update(b":no_patchable_o0");
                k = *kh.finalize().as_bytes();
            }
            k
        })
    });
    if let (Some(c), Some(k)) = (&obj_cache, cache_key)
        && let Some(hit) = c.get(WFC6_NS_OBJECT, k)
    {
        return fs::write(out_path, hit.as_bytes()).map_err(|e| {
            format!(
                "failed to write cached object `{}`: {e}",
                out_path.display()
            )
        });
    }
    let mono_info = if need_mono {
        build_id.map(|bid| {
            let unwind_model = match wz_mod.ir.target.os {
                Os::Windows => "win64_seh",
                Os::MacOs => "macho_compact",
                _ => "eh_frame",
            };
            MonoEmitInfo {
                build_id: bid,
                cpu_tune: tm.settings.target_cpu.clone(),
                reloc_model: tm.settings.reloc_model.clone(),
                unwind_model: unwind_model.to_owned(),
            }
        })
    } else {
        None
    };
    if obj_cache.is_none() {
        let target = wz_mod.ir.target;
        return emitter.emit_wz_object_to_path_dropping_ir(
            wz_mod,
            &target,
            opts,
            None,
            mono_info.as_ref(),
            threads.max(1),
            tm.patchable_o0,
            extern_nounwind,
            out_path,
        );
    }
    let obj_bytes = emitter.emit_wz_object_with_mono_threads_demoted_patchable_and_nounwind(
        wz_mod,
        &wz_mod.ir.target,
        opts,
        None,
        mono_info.as_ref(),
        threads.max(1),
        tm.patchable_o0,
        extern_nounwind,
    )?;
    drop_ir_function_bodies(&mut wz_mod.ir);
    if let (Some(c), Some(k)) = (&obj_cache, cache_key) {
        let shared: Arc<[u8]> = obj_bytes.into();
        c.put(WFC6_NS_OBJECT, k, Arc::clone(&shared));
        fs::write(out_path, &*shared).map_err(|e| {
            format!("failed to write object `{}`: {e}", out_path.display())
        })
    } else {
        fs::write(out_path, &obj_bytes).map_err(|e| {
            format!("failed to write object `{}`: {e}", out_path.display())
        })
    }
}

/// Emits or fetches from `WFC6_NS_OBJECT` raw native object bytes for a single module
/// (used when materializing lazy upstream `.rlib`s into standalone native archives without
/// merging them into the current crate's objects).
pub fn emit_native_object_bytes_cached(
    tm: &CoreTargetMachine,
    opts: &EmitOptions,
    wz_mod: &mut WzModule,
    threads: usize,
) -> Result<Vec<u8>, String> {
    let emitter = tm.emitter.as_ref();
    let obj_cache = if opts.opt_level == OptLevel::None {
        None
    } else {
        active_object_cache()
    };
    let need_mono = is_mono_cache_enabled_for(opts.opt_level) && active_content_cache().is_some();
    let build_id = if obj_cache.is_some() || need_mono {
        compiler_build_id(&tm.settings.rustc_version)
    } else {
        None
    };
    let cache_key = obj_cache.as_ref().and_then(|_| {
        build_id.map(|bid| {
            let mut k = object_cache_key_with_kind_and_nounwind(
                &bid,
                &tm.settings,
                &wz_mod.ir.target,
                emitter,
                opts,
                wz_mod,
                ObjectArtifactKind::NativeOnly,
                None,
                None,
            );
            if opts.opt_level == OptLevel::None && !tm.patchable_o0 {
                let mut kh = blake3::Hasher::new();
                kh.update(&k);
                kh.update(b":no_patchable_o0");
                k = *kh.finalize().as_bytes();
            }
            k
        })
    });
    if let (Some(c), Some(k)) = (&obj_cache, cache_key)
        && let Some(hit) = c.get(WFC6_NS_OBJECT, k)
    {
        return Ok(hit.as_bytes().to_vec());
    }
    let mono_info = if need_mono {
        build_id.map(|bid| {
            let unwind_model = match wz_mod.ir.target.os {
                Os::Windows => "win64_seh",
                Os::MacOs => "macho_compact",
                _ => "eh_frame",
            };
            MonoEmitInfo {
                build_id: bid,
                cpu_tune: tm.settings.target_cpu.clone(),
                reloc_model: tm.settings.reloc_model.clone(),
                unwind_model: unwind_model.to_owned(),
            }
        })
    } else {
        None
    };
    let obj_bytes = emitter.emit_wz_object_with_mono_threads_demoted_patchable_and_nounwind(
        wz_mod,
        &wz_mod.ir.target,
        opts,
        None,
        mono_info.as_ref(),
        threads.max(1),
        tm.patchable_o0,
        None,
    )?;
    drop_ir_function_bodies(&mut wz_mod.ir);
    if let (Some(c), Some(k)) = (&obj_cache, cache_key) {
        let shared: Arc<[u8]> = obj_bytes.clone().into();
        c.put(WFC6_NS_OBJECT, k, shared);
    }
    Ok(obj_bytes)
}

/// Builds a compact immutable `IrModule` snapshot containing only the functions named in
/// `needed`, their transitively referenced `Internal`/`Private` helpers, referenced
/// private `Rodata` objects, and lightweight shells for referenced global items.
/// Allows Phase A of `emit_partitions_parallel` to run `import_thin_functions` in parallel
/// without deep-cloning every partition.
fn build_thin_export_snapshot(
    src_ir: &IrModule,
    src_ext_data: &FxHashSet<DataId>,
    src_dllimport_funcs: &FxHashSet<FuncId>,
    src_dllimport_data: &FxHashSet<DataId>,
    needed: &FxHashSet<String>,
) -> (IrModule, FxHashSet<DataId>, FxHashSet<FuncId>, FxHashSet<DataId>) {
    let mut snap = IrModule::new(src_ir.target);
    let mut snap_ext_data: FxHashSet<DataId> = FxHashSet::default();
    let mut snap_dllimport_funcs: FxHashSet<FuncId> = FxHashSet::default();
    let mut snap_dllimport_data: FxHashSet<DataId> = FxHashSet::default();

    let mut fn_by_name: FxHashMap<&str, usize> =
        FxHashMap::with_capacity_and_hasher(src_ir.functions.len(), Default::default());
    for (fi, f) in src_ir.functions.iter().enumerate() {
        if f.meta.linkage == IrLinkage::AvailableExternally {
            continue;
        }
        fn_by_name.entry(f.name.as_str()).or_insert(fi);
    }

    let mut cloned_fn_set: FxHashSet<usize> = FxHashSet::default();
    let mut fn_queue: VecDeque<usize> = VecDeque::new();
    let mut ext_fn_set: FxHashSet<FuncId> = FxHashSet::default();
    let mut cloned_data_set: FxHashSet<usize> = FxHashSet::default();
    let mut shell_data_set: FxHashSet<usize> = FxHashSet::default();
    let mut data_queue: VecDeque<(usize, usize)> = VecDeque::new();

    for name in needed {
        if let Some(&fi) = fn_by_name.get(name.as_str())
            && cloned_fn_set.insert(fi)
        {
            fn_queue.push_back(fi);
        }
    }

    let visit_func_ref = |sfid: FuncId,
                          cloned_fn_set: &mut FxHashSet<usize>,
                          fn_queue: &mut VecDeque<usize>,
                          ext_fn_set: &mut FxHashSet<FuncId>| {
        match src_ir.func_index.get(sfid.index()).copied() {
            Some(FuncEntry::Defined(rfi)) => {
                let rfi_u = rfi as usize;
                let rf = &src_ir.functions[rfi_u];
                if cloned_fn_set.contains(&rfi_u) {
                    return;
                }
                if matches!(
                    rf.meta.linkage,
                    IrLinkage::External | IrLinkage::LinkOnceOdr | IrLinkage::WeakOdr
                ) {
                    ext_fn_set.insert(sfid);
                } else if cloned_fn_set.insert(rfi_u) {
                    fn_queue.push_back(rfi_u);
                }
            }
            Some(FuncEntry::Extern(_)) => {
                ext_fn_set.insert(sfid);
            }
            None => {}
        }
    };
    let visit_data_ref = |sdid: DataId,
                          depth: usize,
                          cloned_data_set: &mut FxHashSet<usize>,
                          shell_data_set: &mut FxHashSet<usize>,
                          data_queue: &mut VecDeque<(usize, usize)>| {
        let di = sdid.index();
        let Some(sd) = src_ir.data_objects.get(di) else {
            return;
        };
        let is_global_vis = src_ext_data.contains(&sdid)
            || matches!(
                sd.linkage,
                IrLinkage::External | IrLinkage::LinkOnceOdr | IrLinkage::WeakOdr
            );
        if is_global_vis || depth > 4 || sd.section != IrDataSection::Rodata || sd.writable {
            if !cloned_data_set.contains(&di) {
                shell_data_set.insert(di);
            }
        } else if cloned_data_set.insert(di) {
            shell_data_set.remove(&di);
            data_queue.push_back((di, depth));
        }
    };

    while !fn_queue.is_empty() || !data_queue.is_empty() {
        while let Some(fi) = fn_queue.pop_front() {
            let func = &src_ir.functions[fi];
            if let Some(pers) = func.meta.personality {
                visit_func_ref(pers, &mut cloned_fn_set, &mut fn_queue, &mut ext_fn_set);
            }
            for bi in 0..func.blocks.len() {
                for iid in func.block_insts(BlockId::from_usize(bi)) {
                    let inst = func.insts[iid.index()];
                    match inst.op {
                        Opcode::AddrOfGlobal if inst.ops_len == 1 => {
                            let raw = func.operand_pool[inst.ops_start as usize];
                            if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                                visit_func_ref(
                                    FuncId::new(raw),
                                    &mut cloned_fn_set,
                                    &mut fn_queue,
                                    &mut ext_fn_set,
                                );
                            } else {
                                visit_data_ref(
                                    DataId::new(raw),
                                    0,
                                    &mut cloned_data_set,
                                    &mut shell_data_set,
                                    &mut data_queue,
                                );
                            }
                        }
                        Opcode::Call
                        | Opcode::IndirectCall
                        | Opcode::TailCall
                        | Opcode::Invoke => {
                            if let Some(call) = func.aux_calls.get(inst.aux as usize)
                                && let CallTarget::Direct(fid) = call.target
                            {
                                visit_func_ref(
                                    fid,
                                    &mut cloned_fn_set,
                                    &mut fn_queue,
                                    &mut ext_fn_set,
                                );
                            }
                        }
                        Opcode::LandingPad | Opcode::CatchSwitch => {
                            if let Some(EhAux::LandingPad {
                                personality,
                                clauses,
                                ..
                            }) = func.aux_eh.get(inst.aux as usize)
                            {
                                visit_func_ref(
                                    *personality,
                                    &mut cloned_fn_set,
                                    &mut fn_queue,
                                    &mut ext_fn_set,
                                );
                                for clause in clauses {
                                    match *clause {
                                        EhClause::Catch(GlobalRef::Func(fid)) => visit_func_ref(
                                            fid,
                                            &mut cloned_fn_set,
                                            &mut fn_queue,
                                            &mut ext_fn_set,
                                        ),
                                        EhClause::Catch(GlobalRef::Data(did)) => visit_data_ref(
                                            did,
                                            0,
                                            &mut cloned_data_set,
                                            &mut shell_data_set,
                                            &mut data_queue,
                                        ),
                                        EhClause::CatchAll => {}
                                        EhClause::Filter(ref gs) => {
                                            for &g in gs {
                                                match g {
                                                    GlobalRef::Func(fid) => visit_func_ref(
                                                        fid,
                                                        &mut cloned_fn_set,
                                                        &mut fn_queue,
                                                        &mut ext_fn_set,
                                                    ),
                                                    GlobalRef::Data(did) => visit_data_ref(
                                                        did,
                                                        0,
                                                        &mut cloned_data_set,
                                                        &mut shell_data_set,
                                                        &mut data_queue,
                                                    ),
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
                                            GlobalRef::Func(fid) => visit_func_ref(
                                                fid,
                                                &mut cloned_fn_set,
                                                &mut fn_queue,
                                                &mut ext_fn_set,
                                            ),
                                            GlobalRef::Data(did) => visit_data_ref(
                                                did,
                                                0,
                                                &mut cloned_data_set,
                                                &mut shell_data_set,
                                                &mut data_queue,
                                            ),
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        while let Some((di, depth)) = data_queue.pop_front() {
            for reloc in &src_ir.data_objects[di].relocs {
                match reloc.target {
                    GlobalRef::Data(tdid) => visit_data_ref(
                        tdid,
                        depth + 1,
                        &mut cloned_data_set,
                        &mut shell_data_set,
                        &mut data_queue,
                    ),
                    GlobalRef::Func(tfid) => {
                        visit_func_ref(tfid, &mut cloned_fn_set, &mut fn_queue, &mut ext_fn_set);
                    }
                }
            }
        }
    }

    let mut cloned_fn_vec: Vec<usize> = cloned_fn_set.into_iter().collect();
    cloned_fn_vec.sort_unstable();
    let mut ext_fn_vec: Vec<FuncId> = ext_fn_set.into_iter().collect();
    ext_fn_vec.sort_by_key(|f| f.raw());
    let mut all_data_vec: Vec<usize> = cloned_data_set
        .iter()
        .copied()
        .chain(shell_data_set.iter().copied())
        .collect();
    all_data_vec.sort_unstable();

    let mut f_remap: FxHashMap<FuncId, FuncId> = FxHashMap::default();
    let mut d_remap: FxHashMap<DataId, DataId> = FxHashMap::default();

    for &fi in &cloned_fn_vec {
        let sf = &src_ir.functions[fi];
        let new_id = snap.define_function(
            String::new(),
            IrSignature::new(Vec::new(), Vec::new(), sf.sig.calling_conv),
            Some(IrFunctionMeta::new(src_ir.target.features)),
        );
        f_remap.insert(sf.id, new_id);
    }
    for sfid in ext_fn_vec {
        if f_remap.contains_key(&sfid) {
            continue;
        }
        let (name, sig, linkage, visibility, import_module, is_dllimport) =
            match src_ir.func_index.get(sfid.index()).copied() {
                Some(FuncEntry::Defined(rfi)) => {
                    let rf = &src_ir.functions[rfi as usize];
                    (
                        &rf.name,
                        &rf.sig,
                        rf.meta.linkage,
                        rf.meta.visibility,
                        None,
                        false,
                    )
                }
                Some(FuncEntry::Extern(rei)) => {
                    let ext = &src_ir.extern_funcs[rei as usize];
                    (
                        &ext.name,
                        &ext.sig,
                        ext.linkage,
                        ext.visibility,
                        ext.import_module.as_deref(),
                        src_dllimport_funcs.contains(&sfid),
                    )
                }
                None => continue,
            };
        let new_id = snap.declare_extern_func(name.clone(), sig.clone());
        if let FuncEntry::Extern(new_ei) = snap.func_index[new_id.index()] {
            snap.extern_funcs[new_ei as usize].linkage = linkage;
            snap.extern_funcs[new_ei as usize].visibility = visibility;
            snap.extern_funcs[new_ei as usize].import_module =
                import_module.map(str::to_owned);
        }
        if is_dllimport {
            snap_dllimport_funcs.insert(new_id);
        }
        f_remap.insert(sfid, new_id);
    }
    for &di in &all_data_vec {
        let sd = &src_ir.data_objects[di];
        let old_did = DataId::from_usize(di);
        let new_did = DataId::from_usize(snap.data_objects.len());
        d_remap.insert(old_did, new_did);
        if cloned_data_set.contains(&di) {
            let mut cloned = sd.clone();
            cloned.id = new_did;
            cloned.relocs.clear();
            snap.data_objects.push(cloned);
        } else {
            snap.data_objects.push(IrDataObject {
                id: new_did,
                name: sd.name.clone(),
                align: sd.align,
                section: sd.section,
                linkage: sd.linkage,
                visibility: sd.visibility,
                writable: sd.writable,
                bytes: Vec::new(),
                relocs: Vec::new(),
            });
            if src_ext_data.contains(&old_did) {
                snap_ext_data.insert(new_did);
                if src_dllimport_data.contains(&old_did) {
                    snap_dllimport_data.insert(new_did);
                }
            }
        }
    }

    let remap_gref = |g: GlobalRef| -> Option<GlobalRef> {
        match g {
            GlobalRef::Func(fid) => f_remap.get(&fid).copied().map(GlobalRef::Func),
            GlobalRef::Data(did) => d_remap.get(&did).copied().map(GlobalRef::Data),
        }
    };
    for &di in &all_data_vec {
        if !cloned_data_set.contains(&di) {
            continue;
        }
        let sd = &src_ir.data_objects[di];
        let target_did = d_remap[&DataId::from_usize(di)];
        snap.data_objects[target_did.index()].relocs = sd
            .relocs
            .iter()
            .filter_map(|r| {
                Some(IrDataReloc {
                    offset: r.offset,
                    target: remap_gref(r.target)?,
                    addend: r.addend,
                    kind: r.kind,
                })
            })
            .collect();
    }
    for &fi in &cloned_fn_vec {
        let mut remapped: IrFunction = src_ir.functions[fi].clone();
        let target_fid = f_remap[&remapped.id];
        remapped.compact_aux_tables();
        remapped.id = target_fid;
        if let Some(pers) = remapped.meta.personality {
            remapped.meta.personality = f_remap.get(&pers).copied();
        }
        for call in &mut remapped.aux_calls {
            if let CallTarget::Direct(fid) = &mut call.target
                && let Some(&mapped) = f_remap.get(fid)
            {
                *fid = mapped;
            }
        }
        for eh in &mut remapped.aux_eh {
            if let EhAux::LandingPad {
                personality,
                clauses,
                ..
            } = eh
            {
                if let Some(&mapped) = f_remap.get(personality) {
                    *personality = mapped;
                }
                for clause in clauses {
                    match clause {
                        EhClause::Catch(g) => {
                            if let Some(mapped) = remap_gref(*g) {
                                *g = mapped;
                            }
                        }
                        EhClause::CatchAll => {}
                        EhClause::Filter(gs) => {
                            for g in gs {
                                if let Some(mapped) = remap_gref(*g) {
                                    *g = mapped;
                                }
                            }
                        }
                    }
                }
            }
        }
        for asm in &mut remapped.aux_asm {
            for op in &mut asm.operands {
                if let AsmOperandKind::Sym(g) = op
                    && let Some(mapped) = remap_gref(*g)
                {
                    *g = mapped;
                }
            }
        }
        let mut addr_ops: Vec<(usize, bool)> = Vec::new();
        for bi in 0..remapped.blocks.len() {
            for iid in remapped.block_insts(BlockId::from_usize(bi)) {
                let inst = remapped.insts[iid.index()];
                if inst.op == Opcode::AddrOfGlobal && inst.ops_len == 1 {
                    addr_ops.push((
                        inst.ops_start as usize,
                        inst.flags.contains(InstFlags::GLOBAL_IS_FUNC),
                    ));
                }
            }
        }
        for (pool_idx, is_func) in addr_ops {
            let raw = remapped.operand_pool[pool_idx];
            if is_func {
                if let Some(&mapped) = f_remap.get(&FuncId::new(raw)) {
                    remapped.operand_pool[pool_idx] = mapped.raw();
                }
            } else if let Some(&mapped) = d_remap.get(&DataId::new(raw)) {
                remapped.operand_pool[pool_idx] = mapped.raw();
            }
        }
        remapped.scrub_unlinked_insts(|op| op == Opcode::AddrOfGlobal);
        if let Some(dst) = snap.defined_func_mut(target_fid) {
            *dst = remapped;
        }
    }

    (snap, snap_ext_data, snap_dllimport_funcs, snap_dllimport_data)
}

/// Distributes `total_budget` threads evenly across `active` concurrent partitions,
/// giving the first `total_budget % active` (largest-first) partitions `base + 1`
/// threads instead of stranding remainder cores.
#[inline]
fn balanced_intra_threads(total_budget: usize, active: usize, slot: usize) -> usize {
    let active = active.max(1);
    let base = total_budget / active;
    let rem = total_budget % active;
    let extra = usize::from((slot % active) < rem);
    base.saturating_add(extra).clamp(1, 8)
}

#[allow(clippy::too_many_arguments)]
pub fn emit_partitions_parallel(
    krate: &str,
    prefix: &str,
    tm: &CoreTargetMachine,
    opts: &EmitOptions,
    obj_path_template: &str,
    mut partitions: Vec<(IrModule, WzModuleMeta)>,
    thin_ctx: Option<(&WzThinData, &HashSet<String>, &HashSet<String>)>,
    exact_roots_post_dce: Option<&HashSet<String>>,
    merge_post_late: bool,
    public_exe_exports: Option<&HashSet<String>>,
) -> Result<Vec<EmittedPartition>, String> {
    let n = partitions.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let lease = if n > 1 {
        Some(wz_runtime::codegen_threads::acquire_module_threads_bounded(1, 16, 0))
    } else {
        None
    };
    let total_budget = lease.as_ref().map_or(1, |l| l.threads()).clamp(1, 16);
    let worker_count = total_budget.min(n).max(1);

    let lto_log_path = std::env::var_os("WHIZZLER_LTO_LOG");
    let log_phase = |msg: String| {
        if let Some(ref p) = lto_log_path
            && let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p)
        {
            use std::io::Write;
            let _ = writeln!(f, "{msg}");
        }
    };
    let t_oracle = std::time::Instant::now();
    let (const_ctor_oracle, ctor_promoted_syms) = if tm.opt_level == OptLevel::Aggressive && n >= 2 {
        match super::const_ctor_lto::build_const_ctor_oracle(&mut partitions) {
            Some((oracle, syms)) => (Some(oracle), syms),
            None => (None, HashSet::new()),
        }
    } else {
        (None, HashSet::new())
    };
    let oracle_ms = t_oracle.elapsed().as_millis();
    let (oracle_fns, oracle_data) = const_ctor_oracle
        .as_ref()
        .map_or((0, 0), |o| (o.functions.len(), o.data_objects.len()));
    let t_phase_a = std::time::Instant::now();
    let const_ctor_oracle_ref = &const_ctor_oracle;
    let effective_early_cross_refs: Option<HashSet<String>> = thin_ctx.map(|(_, _, cross_refs)| {
        let mut s = cross_refs.clone();
        s.extend(ctor_promoted_syms.iter().cloned());
        s
    });
    let effective_early_dce_roots: Option<HashSet<String>> = exact_roots_post_dce.map(|roots| {
        let mut s = roots.clone();
        s.extend(ctor_promoted_syms.iter().cloned());
        s
    });
    let effective_early_cross_refs_ref = effective_early_cross_refs.as_ref();
    let effective_early_dce_roots_ref = effective_early_dce_roots.as_ref();

    // Phase A: perform cross-partition ThinLTO imports. When only one partition has a
    // non-empty import plan, import directly in place via `split_at_mut` with zero clones.
    // When multiple partitions import concurrently, extract compact sparse read-only
    // export snapshots containing only planned functions/helpers/rodata and import in
    // parallel across workers.
    if let Some((thin_data, _, _)) = thin_ctx {
        let active_dsts: Vec<usize> = (0..n)
            .filter(|&idx| {
                thin_data
                    .import_plans
                    .get(idx)
                    .is_some_and(|p| !p.is_empty())
            })
            .collect();
        if active_dsts.len() == 1 {
            let idx = active_dsts[0];
            let plan = &thin_data.import_plans[idx];
            let (left, rest) = partitions.split_at_mut(idx);
            let (cur, right) = rest.split_first_mut().expect("valid partition index");
            let (ref mut dst_ir, ref mut dst_meta) = *cur;
            import_thin_functions_with_dll(
                dst_ir,
                &mut dst_meta.extern_data,
                &mut dst_meta.dllimport_funcs,
                &mut dst_meta.dllimport_data,
                idx,
                plan,
                |src_idx| {
                    if src_idx < idx {
                        left.get(src_idx).map(|(sir, sm)| {
                            (
                                sir,
                                &sm.extern_data,
                                &sm.dllimport_funcs,
                                &sm.dllimport_data,
                            )
                        })
                    } else if src_idx > idx {
                        right.get(src_idx - idx - 1).map(|(sir, sm)| {
                            (
                                sir,
                                &sm.extern_data,
                                &sm.dllimport_funcs,
                                &sm.dllimport_data,
                            )
                        })
                    } else {
                        None
                    }
                },
            );
        } else if active_dsts.len() > 1 {
            let mut needed_by_src: Vec<FxHashSet<String>> = vec![FxHashSet::default(); n];
            let mut consumer_counts: Vec<usize> = vec![0; n];
            let mut seen_srcs_for_dst: FxHashSet<usize> = FxHashSet::default();
            for &dst_idx in &active_dsts {
                seen_srcs_for_dst.clear();
                for (src_idx, sym) in &thin_data.import_plans[dst_idx] {
                    if *src_idx < n && *src_idx != dst_idx {
                        needed_by_src[*src_idx].insert(sym.clone());
                        if seen_srcs_for_dst.insert(*src_idx) {
                            consumer_counts[*src_idx] += 1;
                        }
                    }
                }
            }
            type ThinExportSnap = (
                IrModule,
                FxHashSet<DataId>,
                FxHashSet<FuncId>,
                FxHashSet<DataId>,
            );
            let export_pool: Vec<Mutex<Option<Arc<ThinExportSnap>>>> =
                (0..n).map(|_| Mutex::new(None)).collect();
            let remaining_consumers: Vec<AtomicUsize> = consumer_counts
                .into_iter()
                .map(AtomicUsize::new)
                .collect();
            let active_srcs: Vec<usize> = (0..n)
                .filter(|&src_idx| !needed_by_src[src_idx].is_empty())
                .collect();
            if active_srcs.len() <= 1 || worker_count <= 1 {
                for src_idx in active_srcs {
                    let (sir, sm) = &partitions[src_idx];
                    *export_pool[src_idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(
                        Arc::new(build_thin_export_snapshot(
                            sir,
                            &sm.extern_data,
                            &sm.dllimport_funcs,
                            &sm.dllimport_data,
                            &needed_by_src[src_idx],
                        )),
                    );
                }
            } else {
                let snap_workers = worker_count.min(active_srcs.len());
                let next_pos = std::sync::atomic::AtomicUsize::new(0);
                let active_ref = active_srcs.as_slice();
                let parts_ref = partitions.as_slice();
                let needed_ref = needed_by_src.as_slice();
                let batches: Vec<Vec<(usize, ThinExportSnap)>> =
                    std::thread::scope(|scope| {
                        let mut handles = Vec::with_capacity(snap_workers.saturating_sub(1));
                        for _ in 0..snap_workers.saturating_sub(1) {
                            handles.push(scope.spawn(|| {
                                let mut local = Vec::new();
                                loop {
                                    let pos = next_pos.fetch_add(1, AtomicOrdering::Relaxed);
                                    if pos >= active_ref.len() {
                                        break;
                                    }
                                    let src_idx = active_ref[pos];
                                    let (sir, sm) = &parts_ref[src_idx];
                                    local.push((
                                        src_idx,
                                        build_thin_export_snapshot(
                                            sir,
                                            &sm.extern_data,
                                            &sm.dllimport_funcs,
                                            &sm.dllimport_data,
                                            &needed_ref[src_idx],
                                        ),
                                    ));
                                }
                                local
                            }));
                        }
                        let mut local = Vec::new();
                        loop {
                            let pos = next_pos.fetch_add(1, AtomicOrdering::Relaxed);
                            if pos >= active_ref.len() {
                                break;
                            }
                            let src_idx = active_ref[pos];
                            let (sir, sm) = &parts_ref[src_idx];
                            local.push((
                                src_idx,
                                build_thin_export_snapshot(
                                    sir,
                                    &sm.extern_data,
                                    &sm.dllimport_funcs,
                                    &sm.dllimport_data,
                                    &needed_ref[src_idx],
                                ),
                            ));
                        }
                        let mut out = Vec::with_capacity(snap_workers);
                        out.push(local);
                        for h in handles {
                            out.push(h.join().expect("thin export snapshot worker panicked"));
                        }
                        out
                    });
                for batch in batches {
                    for (src_idx, snap) in batch {
                        *export_pool[src_idx].lock().unwrap_or_else(|e| e.into_inner()) =
                            Some(Arc::new(snap));
                    }
                }
            }
            let import_workers = worker_count.min(active_dsts.len());
            let targets: Mutex<VecDeque<(usize, &mut (IrModule, WzModuleMeta))>> = Mutex::new(
                partitions
                    .iter_mut()
                    .enumerate()
                    .filter(|(idx, _)| {
                        thin_data
                            .import_plans
                            .get(*idx)
                            .is_some_and(|p| !p.is_empty())
                    })
                    .collect(),
            );
            std::thread::scope(|scope| {
                let pool_ref = export_pool.as_slice();
                let rem_ref = remaining_consumers.as_slice();
                for _ in 0..import_workers {
                    scope.spawn(|| loop {
                        let next = targets.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
                        let Some((idx, (dst_ir, dst_meta))) = next else {
                            break;
                        };
                        let plan = &thin_data.import_plans[idx];
                        let mut src_idxs: Vec<usize> = plan
                            .iter()
                            .filter_map(|(src_idx, _)| {
                                (*src_idx < n && *src_idx != idx).then_some(*src_idx)
                            })
                            .collect();
                        src_idxs.sort_unstable();
                        src_idxs.dedup();
                        let mut local_snaps: FxHashMap<usize, Arc<ThinExportSnap>> =
                            FxHashMap::with_capacity_and_hasher(src_idxs.len(), Default::default());
                        for &src_idx in &src_idxs {
                            if let Some(snap) = pool_ref[src_idx]
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .as_ref()
                                .cloned()
                            {
                                local_snaps.insert(src_idx, snap);
                            }
                        }
                        import_thin_functions_with_dll(
                            dst_ir,
                            &mut dst_meta.extern_data,
                            &mut dst_meta.dllimport_funcs,
                            &mut dst_meta.dllimport_data,
                            idx,
                            plan,
                            |src_idx| {
                                local_snaps
                                    .get(&src_idx)
                                    .map(|snap| (&snap.0, &snap.1, &snap.2, &snap.3))
                            },
                        );
                        // Release each snapshot as soon as its last importer finishes consuming it
                        // to minimize peak RSS during Phase A ThinLTO importing.
                        for src_idx in src_idxs {
                            if rem_ref[src_idx].fetch_sub(1, AtomicOrdering::AcqRel) == 1 {
                                let _ = pool_ref[src_idx]
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .take();
                            }
                        }
                        drop(local_snaps);
                    });
                }
            });
        }
    }

    let phase_a_ms = t_phase_a.elapsed().as_millis();
    let t_phase_a2 = std::time::Instant::now();
    // Phase A2: import small immutable reloc-free `.rodata` objects (e.g. 256-byte LUTs
    // such as `serde_json::ser::ESCAPE`) across partitions as `AvailableExternally` so
    // `ScanUnrollPass`, `InstCombinePass`, `ByteReductionsPass`, and `GvnPass` see their
    // constant bytes during post-LTO optimization (cleared back to empty `External`
    // declarations right before backend object emission).
    if thin_ctx.is_some() && tm.opt_level != OptLevel::None && n >= 2 {
        import_immutable_rodata_into_partitions(&mut partitions);
    }
    let phase_a2_ms = t_phase_a2.elapsed().as_millis();
    let t_pre_fx = std::time::Instant::now();

    // Phase B: schedule owned partitions largest-first onto a dynamic work-stealing pool
    // leased through cross-process codegen tokens so heavy partitions start immediately
    // at t=0 without oversubscribing concurrent link steps. As workers retire when the
    // queue drains, remaining heavy tail partitions dynamically receive more intra-partition
    // threads (clamped to `1..=8`, bounded by `total_budget / active_workers`).
    //
    // When optimizing across multiple ThinLTO partitions, split Phase B into:
    //   B1: internalize + `early` opt + demote `AvailableExternally` funcs (keeping
    //       `.rodata` bytes intact for `late`) + mid-LTO GC,
    //   B1.5: recompute `extern_nounwind` over the actual post-`early` partitions so
    //       newly collapsed `Invoke`s propagate `nounwind` to callers in `late`,
    //   B2: `late` opt + post-LTO GC + full `AvailableExternally` demotion + object emit.
    struct ActiveWorkerGuard<'a>(&'a AtomicUsize);
    impl Drop for ActiveWorkerGuard<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, AtomicOrdering::Release);
        }
    }

    let pre_early_effects = if tm.opt_level != OptLevel::None && n >= 2 {
        let pre_nw = thin_ctx.and_then(|(td, _, _)| td.extern_nounwind.as_deref());
        compute_partitions_extern_effects(&partitions, pre_nw, 2)
    } else {
        None
    };
    let pre_fx_ms = t_pre_fx.elapsed().as_millis();
    log_phase(format!(
        "[wz-lto-emit] krate={krate} n={n} workers={worker_count} budget={total_budget} oracle_ms={oracle_ms} (fns={oracle_fns} data={oracle_data} prom={}) phase_a_ms={phase_a_ms} phase_a2_ms={phase_a2_ms} pre_fx_ms={pre_fx_ms}",
        ctor_promoted_syms.len(),
    ));
    let t_b1 = std::time::Instant::now();

    let mut work_items: Vec<(usize, usize, IrModule, WzModuleMeta)> = partitions
        .into_iter()
        .enumerate()
        .map(|(orig_idx, (ir, meta))| {
            let weight = module_inst_weight(&ir);
            (weight, orig_idx, ir, meta)
        })
        .collect();
    work_items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let post_early_nounwind: Option<Arc<FxHashSet<String>>>;
    let mut post_early_effects: Option<Arc<FxHashMap<String, wz_opt::analysis::FnEffectSummary>>> =
        None;
    let (ready_for_emit, post_early_roots_owned, post_early_ext_roots): (
        Vec<(usize, usize, IrModule, WzModuleMeta)>,
        Option<std::collections::HashSet<String>>,
        Option<FxHashSet<String>>,
    ) = if tm.opt_level != OptLevel::None {
            let pre_early_nounwind = thin_ctx.and_then(|(td, _, _)| td.extern_nounwind.clone());
            let pre_early_effects_ref = &pre_early_effects;
            let pending_early = Mutex::new(
                work_items
                    .into_iter()
                    .map(|(_, orig_idx, ir, meta)| (orig_idx, ir, meta))
                    .collect::<VecDeque<_>>(),
            );
            let active_workers = AtomicUsize::new(worker_count);
            let dispatch_early = AtomicUsize::new(0);
            let early_done: Mutex<Vec<(usize, Result<(IrModule, WzModuleMeta), String>)>> =
                Mutex::new(Vec::with_capacity(n));
            std::thread::scope(|scope| {
                for _ in 0..worker_count {
                    scope.spawn(|| {
                        let _guard = ActiveWorkerGuard(&active_workers);
                        loop {
                            let next_item = {
                                let mut q = pending_early
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner());
                                q.pop_front().map(|item| {
                                    let slot =
                                        dispatch_early.fetch_add(1, AtomicOrdering::Relaxed);
                                    (slot, item)
                                })
                            };
                            let Some((slot, (orig_idx, mut ir, meta))) = next_item else {
                                break;
                            };
                            let active = active_workers.load(AtomicOrdering::Acquire).max(1);
                            let intra_threads =
                                balanced_intra_threads(total_budget, active, slot);
                            let part_name = format!("{krate}.{prefix}{orig_idx}");
                            let res = (|| -> Result<(IrModule, WzModuleMeta), String> {
                                if let Some((thin_data, roots, cross_refs)) = thin_ctx {
                                    internalize_partition_module(
                                        &mut ir,
                                        &meta,
                                        roots,
                                        &thin_data.keep_external,
                                        effective_early_cross_refs_ref.unwrap_or(cross_refs),
                                    );
                                }
                                let mut wz_mod = WzModule::from_ir(part_name.clone(), ir);
                                meta.apply_to(&mut wz_mod);
                                let part_opt =
                                    effective_partition_opt_level(&wz_mod.ir, tm.opt_level);
                                let _fx_guard = wz_opt::analysis::alias_scope::push_scoped_extern_effects(
                                    pre_early_effects_ref.clone(),
                                );
                                let _ctor_guard = wz_opt::push_scoped_const_ctor_oracle(
                                    const_ctor_oracle_ref.clone(),
                                );
                                tm.optimize_module_post_lto_early_with_extern_nounwind(
                                    &mut wz_mod,
                                    part_opt,
                                    intra_threads,
                                    pre_early_nounwind.clone(),
                                )
                                .map_err(|e| {
                                    format!("partition `{part_name}` early optimization failed: {e}")
                                })?;
                                demote_available_externally_funcs_for_module(&mut wz_mod);
                                let mut mid_meta = WzModuleMeta::take_from_module(&mut wz_mod);
                                gc_dead_module_items(
                                    &mut wz_mod.ir,
                                    &mut mid_meta,
                                    effective_early_dce_roots_ref,
                                );
                                Ok((wz_mod.ir, mid_meta))
                            })();
                            early_done
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .push((orig_idx, res));
                        }
                    });
                }
            });
            let mut early_pairs = early_done.into_inner().unwrap_or_else(|e| e.into_inner());
            early_pairs.sort_by_key(|(orig_idx, _)| *orig_idx);
            let mut post_early: Vec<(IrModule, WzModuleMeta)> = Vec::with_capacity(n);
            for (_, res) in early_pairs {
                post_early.push(res?);
            }
            let b1_ms = t_b1.elapsed().as_millis();
            // `ConstSpecializePass` only runs during `B1` (`early` opt), never `B2a` (`late` opt).
            // Release the read-only oracle `Module` immediately to reclaim RSS before B1.5/B2a,
            // and stop pinning unused `ctor_promoted_syms` so B1.5 GC/re-internalization cleans them up
            // (any symbol referenced by materialized code in B1 stays live/external automatically).
            drop(const_ctor_oracle);
            let t_b15 = std::time::Instant::now();
            let mut post_early_roots_owned: Option<std::collections::HashSet<String>> =
                exact_roots_post_dce.cloned();
            let post_early_ext_roots: Option<FxHashSet<String>> =
                if let Some((_, roots, _)) = thin_ctx {
                    Some(roots.iter().cloned().collect())
                } else {
                    exact_roots_post_dce.map(|roots| roots.iter().cloned().collect())
                };
            if let Some(ref ext_roots_fx) = post_early_ext_roots {
                mark_partition_non_addr_taken_unnamed_addr(&mut post_early, ext_roots_fx);
            }
            post_early_nounwind = if let Some(ref ext_roots_fx) = post_early_ext_roots
                && n >= 2
            {
                let _dedup_f = dedup_identical_partition_functions_with_max_rounds(&mut post_early, 2);
                // Defer `dedup_cross_partition_rodata` to B2.5 (post-late) so late passes
                // keep direct access to immutable `.rodata` bytes for constant folding and
                // cross-partition BLAKE3 dedup runs once instead of twice.
                let (_gc_dropped, _gc_reint) =
                    gc_and_reinternalize_partitions(&mut post_early, ext_roots_fx);
                if let Some(ref mut roots_set) = post_early_roots_owned {
                    for (ir, meta) in &post_early {
                        for f in &ir.functions {
                            if f.meta.linkage == IrLinkage::External
                                && (f.name.starts_with("__wzdedup_")
                                    || f.name.starts_with("__wz_sfn_")
                                    || f.name.starts_with("__wzs_"))
                            {
                                roots_set.insert(f.name.clone());
                            }
                        }
                        for (di, d) in ir.data_objects.iter().enumerate() {
                            if d.linkage == IrLinkage::External
                                && !meta.extern_data.contains(&wz_ir::DataId::from_usize(di))
                                && (d.name.starts_with("__wz_shrod_")
                                    || d.name.starts_with("__wz_sro_")
                                    || d.name.starts_with("__wzs_"))
                            {
                                roots_set.insert(d.name.clone());
                            }
                        }
                    }
                }
                let nw = recompute_partitions_extern_nounwind(&post_early, &[], 6);
                post_early_effects =
                    compute_partitions_extern_effects(&post_early, nw.as_deref(), 2);
                nw
            } else {
                post_early_effects = pre_early_effects;
                pre_early_nounwind
            };
            let b15_ms = t_b15.elapsed().as_millis();
            log_phase(format!("[wz-lto-emit] krate={krate} b1_ms={b1_ms} b15_ms={b15_ms}"));
            let mut items: Vec<(usize, usize, IrModule, WzModuleMeta)> = post_early
                .into_iter()
                .enumerate()
                .map(|(orig_idx, (ir, meta))| {
                    let weight = module_inst_weight(&ir);
                    (weight, orig_idx, ir, meta)
                })
                .collect();
            items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            (items, post_early_roots_owned, post_early_ext_roots)
        } else {
            post_early_nounwind = None;
            (work_items, exact_roots_post_dce.cloned(), None)
        };
    let effective_post_dce_roots = post_early_roots_owned.as_ref();

    let completed: Mutex<Vec<(usize, Result<EmittedPartition, String>)>> =
        Mutex::new(Vec::with_capacity(n));

    if tm.opt_level != OptLevel::None
        && n > 1
        && let Some(ref ext_roots_fx) = post_early_ext_roots
    {
        // B2a: run `late` opt + post-LTO GC across partitions in parallel.
        let t_b2a = std::time::Instant::now();
        let pending_late = Mutex::new(
            ready_for_emit
                .into_iter()
                .map(|(_, orig_idx, ir, meta)| (orig_idx, ir, meta))
                .collect::<VecDeque<_>>(),
        );
        let active_late = AtomicUsize::new(worker_count);
        let dispatch_late = AtomicUsize::new(0);
        let late_done: Mutex<Vec<(usize, Result<(IrModule, WzModuleMeta), String>)>> =
            Mutex::new(Vec::with_capacity(n));
        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| {
                    let _guard = ActiveWorkerGuard(&active_late);
                    loop {
                        let next_item = {
                            let mut q = pending_late
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            q.pop_front().map(|item| {
                                let slot = dispatch_late.fetch_add(1, AtomicOrdering::Relaxed);
                                (slot, item)
                            })
                        };
                        let Some((slot, (orig_idx, ir, meta))) = next_item else {
                            break;
                        };
                        let active = active_late.load(AtomicOrdering::Acquire).max(1);
                        let intra_threads = balanced_intra_threads(total_budget, active, slot);
                        let part_name = format!("{krate}.{prefix}{orig_idx}");
                        let res = (|| -> Result<(IrModule, WzModuleMeta), String> {
                            let mut wz_mod = WzModule::from_ir(part_name.clone(), ir);
                            meta.apply_to(&mut wz_mod);
                            let part_opt =
                                effective_partition_opt_level(&wz_mod.ir, tm.opt_level);
                            let _fx_guard = wz_opt::analysis::alias_scope::push_scoped_extern_effects(
                                post_early_effects.clone(),
                            );
                            tm.optimize_module_post_lto_late_with_extern_nounwind(
                                &mut wz_mod,
                                part_opt,
                                intra_threads,
                                post_early_nounwind.clone(),
                            )
                            .map_err(|e| {
                                format!("partition `{part_name}` late optimization failed: {e}")
                            })?;
                            let mut post_meta = WzModuleMeta::take_from_module(&mut wz_mod);
                            gc_dead_module_items(
                                &mut wz_mod.ir,
                                &mut post_meta,
                                effective_post_dce_roots,
                            );
                            Ok((wz_mod.ir, post_meta))
                        })();
                        late_done
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push((orig_idx, res));
                    }
                });
            }
        });
        let mut late_pairs = late_done.into_inner().unwrap_or_else(|e| e.into_inner());
        late_pairs.sort_by_key(|(orig_idx, _)| *orig_idx);
        let mut post_late: Vec<(IrModule, WzModuleMeta)> = Vec::with_capacity(n);
        for (_, res) in late_pairs {
            post_late.push(res?);
        }

        let b2a_ms = t_b2a.elapsed().as_millis();
        let t_b25 = std::time::Instant::now();
        // B2.5: refresh unnamed-addr + cross-partition rodata dedup + GC/re-internalization.
        // When `merge_post_late` is true, whole-program `BisimulationIcfPass` runs right
        // after the merge, so skip the redundant serial cross-partition function dedup pass.
        mark_partition_non_addr_taken_unnamed_addr(&mut post_late, ext_roots_fx);
        if !merge_post_late {
            let _removed = dedup_identical_partition_functions_with_max_rounds(&mut post_late, 2);
        }
        let _post_late_rodata = dedup_cross_partition_rodata(&mut post_late);
        let (_post_late_dropped, _post_late_reint) =
            gc_and_reinternalize_partitions(&mut post_late, ext_roots_fx);

        // Unified post-late FatLTO merge (Mach-O/ELF/COFF BigObj, `Fat` + `cgu=1`, `<= 40_000` funcs):
        // collapse all parallel post-late partitions into one whole-program module so one
        // global `BisimulationIcfPass`, cold-tail outliner, and `wz-obj` rodata/ICF pass
        // cover the entire binary while saturating all leased threads.
        if merge_post_late {
            let all_empty = post_late.iter().all(|(ir, meta)| {
                ir.functions.is_empty()
                    && ir.aliases.is_empty()
                    && ir.data_objects.is_empty()
                    && ir.global_asm.is_empty()
                    && meta.used_symbols.is_empty()
            });
            if all_empty {
                drop(lease);
                return Ok(Vec::new());
            }
            let ext_roots_set: HashSet<String> = ext_roots_fx.iter().cloned().collect();
            let merged_name = format!("{krate}.{prefix}0");
            let (mut merged_ir, mut merged_meta) = merge_and_icf_post_late_partitions(
                post_late,
                &ext_roots_set,
                ext_roots_fx,
                tm.opt_level,
                total_budget,
            )?;
            demote_available_externally_for_ir_meta(&mut merged_ir, &mut merged_meta);
            if let Some(pub_exp) = public_exe_exports {
                hide_non_exported_exe_symbols(&mut merged_ir, &mut merged_meta, pub_exp);
            }
            let mut wz_mod = WzModule::from_ir(merged_name.clone(), merged_ir);
            merged_meta.apply_to(&mut wz_mod);
            let out_path = format_temp_artifact_path(obj_path_template, &merged_name);
            write_native_object_cached(
                tm,
                opts,
                &mut wz_mod,
                total_budget,
                &out_path,
                true,
                None,
            )
            .map_err(|e| format!("post-late FatLTO emission failed: {e}"))?;
            drop(wz_mod);
            drop(lease);
            return Ok(vec![EmittedPartition { name: merged_name, object_path: out_path }]);
        }

        // Refresh `extern_nounwind` after `late` opt, cross-partition dedup, and GC so
        // `wz-arm64` sees every newly collapsed `Invoke -> Call` callee before emission.
        let post_late_nounwind: Option<Arc<FxHashSet<String>>> = if n >= 2 {
            recompute_partitions_extern_nounwind(&post_late, &[], 6)
        } else {
            post_early_nounwind
        };
        let post_late_nw_ref = post_late_nounwind.as_deref();

        let b25_ms = t_b25.elapsed().as_millis();
        let t_b2b = std::time::Instant::now();
        // B2b: schedule post-dedup partitions largest-first for final demotion and emission.
        let mut emit_items: Vec<(usize, usize, IrModule, WzModuleMeta)> = post_late
            .into_iter()
            .enumerate()
            .map(|(orig_idx, (ir, meta))| {
                let weight = module_inst_weight(&ir);
                (weight, orig_idx, ir, meta)
            })
            .collect();
        emit_items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let pending_emit = Mutex::new(
            emit_items
                .into_iter()
                .map(|(_, orig_idx, ir, meta)| (orig_idx, ir, meta))
                .collect::<VecDeque<_>>(),
        );
        let active_emit = AtomicUsize::new(worker_count);
        let dispatch_emit = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| {
                    let _guard = ActiveWorkerGuard(&active_emit);
                    loop {
                        let next_item = {
                            let mut q = pending_emit
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            q.pop_front().map(|item| {
                                let slot = dispatch_emit.fetch_add(1, AtomicOrdering::Relaxed);
                                (slot, item)
                            })
                        };
                        let Some((slot, (orig_idx, ir, meta))) = next_item else {
                            break;
                        };
                        let active = active_emit.load(AtomicOrdering::Acquire).max(1);
                        let intra_threads = balanced_intra_threads(total_budget, active, slot);
                        let part_name = format!("{krate}.{prefix}{orig_idx}");
                        let out_path = format_temp_artifact_path(obj_path_template, &part_name);
                        let res = (|| -> Result<EmittedPartition, String> {
                            let mut wz_mod = WzModule::from_ir(part_name.clone(), ir);
                            meta.apply_to(&mut wz_mod);
                            demote_available_externally_for_module(&mut wz_mod);
                            if let Some(pub_exp) = public_exe_exports {
                                let mut vis_meta = WzModuleMeta::take_from_module(&mut wz_mod);
                                hide_non_exported_exe_symbols(&mut wz_mod.ir, &mut vis_meta, pub_exp);
                                vis_meta.apply_to(&mut wz_mod);
                            }
                            write_native_object_cached(
                                tm,
                                opts,
                                &mut wz_mod,
                                intra_threads,
                                &out_path,
                                true,
                                post_late_nw_ref,
                            )
                            .map_err(|e| {
                                format!("partition `{part_name}` emission failed: {e}")
                            })?;
                            drop(wz_mod);
                            Ok(EmittedPartition { name: part_name, object_path: out_path })
                        })();
                        completed
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push((orig_idx, res));
                    }
                });
            }
        });
        let b2b_ms = t_b2b.elapsed().as_millis();
        log_phase(format!("[wz-lto-emit] krate={krate} b2a_ms={b2a_ms} b25_ms={b25_ms} b2b_ms={b2b_ms}"));
    } else {
        let pending = Mutex::new(
            ready_for_emit
                .into_iter()
                .map(|(_, orig_idx, ir, meta)| (orig_idx, ir, meta))
                .collect::<VecDeque<_>>(),
        );
        let active_workers = AtomicUsize::new(worker_count);
        let dispatch_else = AtomicUsize::new(0);
        let post_early_nw_ref = post_early_nounwind.as_deref();

        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| {
                    let _guard = ActiveWorkerGuard(&active_workers);
                    loop {
                        let next_item = {
                            let mut q = pending.lock().unwrap_or_else(|e| e.into_inner());
                            q.pop_front().map(|item| {
                                let slot = dispatch_else.fetch_add(1, AtomicOrdering::Relaxed);
                                (slot, item)
                            })
                        };
                        let Some((slot, (orig_idx, ir, meta))) = next_item else {
                            break;
                        };
                        let active = active_workers.load(AtomicOrdering::Acquire).max(1);
                        let intra_threads = balanced_intra_threads(total_budget, active, slot);
                        let part_name = format!("{krate}.{prefix}{orig_idx}");
                        let out_path = format_temp_artifact_path(obj_path_template, &part_name);
                        let res = (|| -> Result<EmittedPartition, String> {
                            let mut wz_mod = WzModule::from_ir(part_name.clone(), ir);
                            meta.apply_to(&mut wz_mod);
                            if tm.opt_level != OptLevel::None {
                                let part_opt =
                                    effective_partition_opt_level(&wz_mod.ir, tm.opt_level);
                                let _fx_guard = wz_opt::analysis::alias_scope::push_scoped_extern_effects(
                                    post_early_effects.clone(),
                                );
                                tm.optimize_module_post_lto_late_with_extern_nounwind(
                                    &mut wz_mod,
                                    part_opt,
                                    intra_threads,
                                    post_early_nounwind.clone(),
                                )
                                .map_err(|e| {
                                    format!("partition `{part_name}` late optimization failed: {e}")
                                })?;
                                let mut post_meta = WzModuleMeta::take_from_module(&mut wz_mod);
                                gc_dead_module_items(
                                    &mut wz_mod.ir,
                                    &mut post_meta,
                                    effective_post_dce_roots,
                                );
                                post_meta.apply_to(&mut wz_mod);
                            }
                            demote_available_externally_for_module(&mut wz_mod);
                            if let Some(pub_exp) = public_exe_exports {
                                let mut vis_meta = WzModuleMeta::take_from_module(&mut wz_mod);
                                hide_non_exported_exe_symbols(&mut wz_mod.ir, &mut vis_meta, pub_exp);
                                vis_meta.apply_to(&mut wz_mod);
                            }
                            write_native_object_cached(
                                tm,
                                opts,
                                &mut wz_mod,
                                intra_threads,
                                &out_path,
                                true,
                                post_early_nw_ref,
                            )
                            .map_err(|e| {
                                format!("partition `{part_name}` emission failed: {e}")
                            })?;
                            drop(wz_mod);
                            Ok(EmittedPartition { name: part_name, object_path: out_path })
                        })();
                        completed
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push((orig_idx, res));
                    }
                });
            }
        });
    }

    drop(lease);
    let mut pairs = completed.into_inner().unwrap_or_else(|e| e.into_inner());
    pairs.sort_by_key(|(orig_idx, _)| *orig_idx);
    let mut out = Vec::with_capacity(n);
    for (_, res) in pairs {
        out.push(res?);
    }
    Ok(out)
}

