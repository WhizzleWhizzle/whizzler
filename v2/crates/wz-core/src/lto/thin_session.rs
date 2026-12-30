//! In-core ThinLTO session (`CoreThinSession`) and FatLTO driver (`run_fat_lto_core`)
//! backing `WriteBackendMethods::{run_thin_lto, optimize_and_codegen_thin, optimize_and_codegen_fat_lto}`
//! across the `libwhizzler_core` C ABI without redundant wire serialization.

use std::collections::HashSet;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering as AtomicOrdering;

use rustc_hash::FxHashMap;
use wz_ir::{Linkage as IrLinkage, Module as IrModule};
use wz_opt::analysis::FnEffectSummary;
use wz_target::{OptLevel, TargetSpec};

use crate::emit::artifacts::{
    CoreArtifactPaths, CoreTargetMachine, acquire_codegen_lease, acquire_opt_lease,
    emit_module_artifacts_core,
};
use crate::emit::{ObjectArtifactKind, WzLtoMode, demote_available_externally_for_module};
use crate::lto::rlib_scan::{add_standard_runtime_roots, scan_rlib_archive};
use crate::lto::{
    ImportedRodata, LtoInputModule, ThinImportBudget, WzThinData, apply_rodata_entries_to_ir,
    collect_core_modules_rodata_entries, compute_core_modules_extern_effects,
    effective_partition_opt_level, expand_root_name_variants, gc_dead_module_items,
    import_thin_functions_with_dll, internalize_thin_module_with_keep, merge_lto_modules,
    promote_thin_importable_private_data_core, select_reachable_modules,
};
use crate::module::{CoreDebugUnitInfo, CoreModule};
use crate::pre_lto::{
    ModuleSymbolSummary, WzModuleMeta, decode_wzlt_bundle_full, encode_wzlt_bundle_with_meta,
};

/// Input module to `CoreThinSession::create` or `run_fat_lto_core`.
pub enum CoreLtoModuleInput {
    /// Decoded in-memory `CoreModule` (from `WZCM` or `WZLT` bytes).
    InMemory(Box<CoreModule>),
    /// Serialized `WZLT` v1 bytes on disk.
    BitcodeFile(String, PathBuf),
    /// Serialized `WZLT` v1 bytes in memory.
    WzltBytes(String, Vec<u8>),
}

/// Opaque session object held across `run_thin_lto` -> parallel `optimize_and_codegen_thin`.
pub struct CoreThinSession {
    pub data: WzThinData,
    pub module_names: Vec<String>,
    pub modules: Vec<CoreModule>,
    pub extern_effects: Option<Arc<FxHashMap<String, FnEffectSummary>>>,
    pub rodata_map: FxHashMap<String, ImportedRodata>,
}

impl CoreThinSession {
    /// Builds a ThinLTO plan (internalization + import plans + cross-partition nounwind)
    /// over local inputs and optional `.wzir`-bearing upstream `.rlib`s.
    pub fn create(
        inputs: Vec<CoreLtoModuleInput>,
        exported_symbols_for_lto: &[String],
        linked_rlibs: &[PathBuf],
        absorb_rlibs: bool,
        opt_level: OptLevel,
    ) -> Result<Self, String> {
        let mut modules: Vec<CoreModule> = Vec::with_capacity(inputs.len());
        let mut module_names: Vec<String> = Vec::with_capacity(inputs.len());
        let mut exported: HashSet<String> = exported_symbols_for_lto.iter().cloned().collect();
        add_standard_runtime_roots(&mut exported);

        for input in inputs {
            let (name, cm) = match input {
                CoreLtoModuleInput::InMemory(cm) => (cm.name.clone(), *cm),
                CoreLtoModuleInput::BitcodeFile(name, path) => {
                    let raw = fs::read(&path).map_err(|e| {
                        format!("ThinLTO failed to read `{}`: {e}", path.display())
                    })?;
                    let (ir, meta) = decode_wzlt_bundle_full(&raw)?;
                    let mut cm = CoreModule::from_ir(name.clone(), ir);
                    meta.apply_to(&mut cm);
                    (name, cm)
                }
                CoreLtoModuleInput::WzltBytes(name, raw) => {
                    let (ir, meta) = decode_wzlt_bundle_full(&raw)?;
                    let mut cm = CoreModule::from_ir(name.clone(), ir);
                    meta.apply_to(&mut cm);
                    (name, cm)
                }
            };
            for &fid in &cm.dllexport_funcs {
                if let Some(f) = cm.ir.defined_func(fid) {
                    exported.insert(f.name.clone());
                }
            }
            for alias_name in &cm.dllexport_func_aliases {
                exported.insert(alias_name.clone());
            }
            for &did in &cm.dllexport_data {
                if let Some(d) = cm.ir.data_objects.get(did.index()) {
                    exported.insert(d.name.clone());
                }
            }
            module_names.push(name);
            modules.push(cm);
        }

        let mut seen_mod_names: HashSet<String> = module_names.iter().cloned().collect();
        if absorb_rlibs && WzLtoMode::from_process_env() != Some(WzLtoMode::Off) {
            for (r_idx, rlib_path) in linked_rlibs.iter().enumerate() {
                if let Ok(mut arch) =
                    scan_rlib_archive((r_idx + 1) as u32, format!("rlib{r_idx}"), rlib_path.clone(), true)
                {
                    exported.extend(arch.native_undefs.drain(..));
                    if arch.has_wzir {
                        for im in arch.wzir_modules {
                            let base_name = if im.meta.module_name.is_empty() {
                                format!("rlib{r_idx}_cgu")
                            } else {
                                im.meta.module_name.clone()
                            };
                            let mut name = base_name.clone();
                            let mut seq = 1u32;
                            while !seen_mod_names.insert(name.clone()) {
                                name = format!("{base_name}.r{r_idx}_{seq}");
                                seq += 1;
                            }
                            let mut cm = CoreModule::from_ir(name.clone(), im.ir);
                            im.meta.apply_to(&mut cm);
                            for &fid in &cm.dllexport_funcs {
                                if let Some(f) = cm.ir.defined_func(fid) {
                                    exported.insert(f.name.clone());
                                }
                            }
                            for alias_name in &cm.dllexport_func_aliases {
                                exported.insert(alias_name.clone());
                            }
                            for &did in &cm.dllexport_data {
                                if let Some(d) = cm.ir.data_objects.get(did.index()) {
                                    exported.insert(d.name.clone());
                                }
                            }
                            module_names.push(name);
                            modules.push(cm);
                        }
                    }
                }
            }
        }
        expand_root_name_variants(&mut exported);

        if modules.len() >= 2 && opt_level.is_optimized() && opt_level != OptLevel::MinSize {
            for cm in &mut modules {
                let _ = wz_opt::devirtualize_module(&mut cm.ir);
            }
            let _promoted_data = promote_thin_importable_private_data_core(&mut modules);
        }
        let summaries: Vec<ModuleSymbolSummary> = modules
            .iter()
            .zip(&module_names)
            .map(|(cm, name)| {
                ModuleSymbolSummary::from_ir_with_used(name, &cm.ir, &cm.used_symbols)
            })
            .collect();

        let exported_vec: Vec<String> = exported.into_iter().collect();
        let import_budget = if opt_level == OptLevel::Aggressive {
            // Match cross-crate `-O3` ThinLTO import budget so hot intra-crate cross-CGU
            // helpers (e.g. `RawVecInner::try_allocate_in`, parsers, runtime fast paths)
            // import and inline cleanly across default 16-CGU release builds.
            ThinImportBudget {
                max_always: 900,
                max_hint: 300,
                max_normal: 165,
                max_single_caller_insts: 520,
                max_funcs_per_cgu: 720,
                max_insts_per_cgu: 56_000,
                max_depth: 5,
                max_nounwind_rounds: 6,
                prioritize_single_caller: true,
            }
        } else {
            ThinImportBudget::for_opt_level(opt_level)
        };
        let data = WzThinData::build_with_imports_budget(
            &exported_vec,
            summaries,
            |idx| {
                modules.get(idx).map(|m| {
                    (
                        &m.ir,
                        &m.extern_data,
                        &m.fn_link_sections,
                        &m.data_link_sections,
                    )
                })
            },
            opt_level,
            import_budget,
        );
        let (extern_effects, rodata_map) = if opt_level.is_optimized() && modules.len() >= 2 {
            (
                compute_core_modules_extern_effects(
                    &modules,
                    data.extern_nounwind.as_deref(),
                    2,
                ),
                collect_core_modules_rodata_entries(&modules),
            )
        } else {
            (None, FxHashMap::default())
        };
        Ok(Self {
            data,
            module_names,
            modules,
            extern_effects,
            rodata_map,
        })
    }

    /// Runs ThinLTO internalization, importing, post-LTO optimization, GC, and object
    /// emission for module `idx` (safe to invoke concurrently from rustc worker threads).
    pub fn codegen_module(
        &self,
        idx: usize,
        tm: &CoreTargetMachine,
        opt_level: OptLevel,
        paths: &CoreArtifactPaths,
    ) -> Result<(), String> {
        let src = self
            .modules
            .get(idx)
            .ok_or_else(|| format!("ThinLTO module index {idx} out of bounds"))?;
        let name = self
            .module_names
            .get(idx)
            .cloned()
            .unwrap_or_else(|| src.name.clone());

        struct RemainingGuard<'a>(&'a std::sync::atomic::AtomicUsize);
        impl Drop for RemainingGuard<'_> {
            fn drop(&mut self) {
                let mut cur = self.0.load(AtomicOrdering::Acquire);
                while cur > 0 {
                    match self.0.compare_exchange_weak(
                        cur,
                        cur - 1,
                        AtomicOrdering::AcqRel,
                        AtomicOrdering::Acquire,
                    ) {
                        Ok(_) => break,
                        Err(obs) => cur = obs,
                    }
                }
            }
        }
        let _done = RemainingGuard(&self.data.remaining_modules);

        let keep_debug = opt_level == OptLevel::None || tm.optimizer.preserves_inst_ids();
        let mut ir = src.ir.clone();
        let mut meta = WzModuleMeta::from_module(src);
        let live_debug = if keep_debug {
            src.debug.clone()
        } else {
            CoreDebugUnitInfo::default()
        };

        let regular_no_asm = ir.global_asm.is_empty();
        let artifact_kind = if regular_no_asm && (tm.lazy_rlib || tm.defer_local_codegen) {
            ObjectArtifactKind::LazyStubWithWzir
        } else if regular_no_asm && tm.embed_wzir {
            ObjectArtifactKind::NativeWithWzir
        } else {
            ObjectArtifactKind::NativeOnly
        };
        let opts = tm.emit_options(opt_level);

        if artifact_kind == ObjectArtifactKind::LazyStubWithWzir {
            let mut wz_mod = CoreModule::from_ir(name, ir);
            meta.apply_to(&mut wz_mod);
            wz_mod.debug = live_debug;
            return emit_module_artifacts_core(
                paths,
                &mut wz_mod,
                tm,
                &opts,
                1,
                ObjectArtifactKind::LazyStubWithWzir,
                None,
                None,
            );
        }

        let pre_lto_wzir = if artifact_kind == ObjectArtifactKind::NativeWithWzir {
            let mut pre_meta = meta.clone();
            pre_meta.module_name = name.clone();
            Some(encode_wzlt_bundle_with_meta(&ir, &pre_meta, false)?)
        } else {
            None
        };

        internalize_thin_module_with_keep(
            &mut ir,
            &self.data.exported_symbols,
            &self.data.keep_external,
        );
        if let Some(plan) = self.data.import_plans.get(idx)
            && !plan.is_empty()
        {
            import_thin_functions_with_dll(
                &mut ir,
                &mut meta.extern_data,
                &mut meta.dllimport_funcs,
                &mut meta.dllimport_data,
                idx,
                plan,
                |src_idx| {
                    self.modules.get(src_idx).map(|live| {
                        (
                            &live.ir,
                            &live.extern_data,
                            &live.dllimport_funcs,
                            &live.dllimport_data,
                        )
                    })
                },
            );
        }

        let eff_thin_opt = effective_partition_opt_level(&ir, opt_level);
        if eff_thin_opt != OptLevel::None && !self.rodata_map.is_empty() {
            let _ = apply_rodata_entries_to_ir(&mut ir, &mut meta, &self.rodata_map);
            let _ = wz_opt::devirtualize_module(&mut ir);
        }

        let mut wz_mod = CoreModule::from_ir(name, ir);
        meta.apply_to(&mut wz_mod);
        wz_mod.debug = live_debug;

        let remaining_thin = self
            .data
            .remaining_modules
            .load(AtomicOrdering::Acquire)
            .max(1);
        let opt_lease = acquire_opt_lease(&wz_mod.ir, eff_thin_opt, remaining_thin);
        let opt_threads = opt_lease.as_ref().map_or(1, |l| l.threads());
        let _fx_guard = wz_opt::analysis::alias_scope::push_scoped_extern_effects(
            self.extern_effects.clone(),
        );
        let opt_res = tm.optimize_module_post_lto_with_extern_nounwind(
            &mut wz_mod,
            eff_thin_opt,
            opt_threads,
            self.data.extern_nounwind.clone(),
        );
        drop(_fx_guard);
        drop(opt_lease);
        opt_res?;

        if eff_thin_opt != OptLevel::None {
            demote_available_externally_for_module(&mut wz_mod);
            let mut post_meta = WzModuleMeta::from_module(&wz_mod);
            gc_dead_module_items(&mut wz_mod.ir, &mut post_meta, None);
            post_meta.apply_to(&mut wz_mod);
        }

        let remaining_thin = self
            .data
            .remaining_modules
            .load(AtomicOrdering::Acquire)
            .max(1);
        let cg_lease = acquire_codegen_lease(&wz_mod.ir, paths.obj_path.is_some(), remaining_thin);
        let cg_threads = cg_lease.as_ref().map_or(1, |l| l.threads());
        let opts = tm.emit_options(eff_thin_opt);
        emit_module_artifacts_core(
            paths,
            &mut wz_mod,
            tm,
            &opts,
            cg_threads,
            artifact_kind,
            pre_lto_wzir.as_deref(),
            self.data.extern_nounwind.as_deref(),
        )?;
        drop(cg_lease);
        Ok(())
    }
}

/// Runs FatLTO merging, post-LTO optimization, dead-item GC, and native object emission.
pub fn run_fat_lto_core(
    target: TargetSpec,
    tm: &CoreTargetMachine,
    inputs: Vec<CoreLtoModuleInput>,
    exported_symbols_for_lto: &[String],
    linked_rlibs: &[PathBuf],
    paths: &CoreArtifactPaths,
) -> Result<(), String> {
    let mut lto_inputs: Vec<LtoInputModule> = Vec::with_capacity(inputs.len());
    for input in inputs {
        match input {
            CoreLtoModuleInput::InMemory(cm) => {
                let cm = *cm;
                let meta = WzModuleMeta::from_module(&cm);
                lto_inputs.push(LtoInputModule {
                    crate_name: cm.name.clone(),
                    is_local: true,
                    ir: cm.ir,
                    meta,
                });
            }
            CoreLtoModuleInput::BitcodeFile(_, path) => {
                let b = fs::read(&path).map_err(|e| {
                    format!("failed to read FatLTO bitcode `{}`: {e}", path.display())
                })?;
                let (ir, meta) = decode_wzlt_bundle_full(&b)?;
                lto_inputs.push(LtoInputModule {
                    crate_name: meta.module_name.clone(),
                    is_local: true,
                    ir,
                    meta,
                });
            }
            CoreLtoModuleInput::WzltBytes(_, b) => {
                let (ir, meta) = decode_wzlt_bundle_full(&b)?;
                lto_inputs.push(LtoInputModule {
                    crate_name: meta.module_name.clone(),
                    is_local: true,
                    ir,
                    meta,
                });
            }
        }
    }

    let mut exported: HashSet<String> = exported_symbols_for_lto.iter().cloned().collect();
    add_standard_runtime_roots(&mut exported);
    let absorb_upstream = WzLtoMode::from_process_env() != Some(WzLtoMode::Off);
    let mut has_unabsorbed_rlib = false;
    for (idx, rlib_path) in linked_rlibs.iter().enumerate() {
        match scan_rlib_archive(
            (idx + 1) as u32,
            format!("rlib{idx}"),
            rlib_path.clone(),
            absorb_upstream,
        ) {
            Ok(mut arch) => {
                exported.extend(arch.native_undefs.drain(..));
                if absorb_upstream && arch.has_wzir {
                    lto_inputs.append(&mut arch.wzir_modules);
                } else {
                    has_unabsorbed_rlib = true;
                }
            }
            Err(_) => has_unabsorbed_rlib = true,
        }
    }
    if has_unabsorbed_rlib {
        for im in &lto_inputs {
            if !im.is_local {
                continue;
            }
            for f in &im.ir.functions {
                if f.meta.linkage == IrLinkage::External {
                    exported.insert(f.name.clone());
                }
            }
            for a in &im.ir.aliases {
                if a.linkage == IrLinkage::External {
                    exported.insert(a.name.clone());
                }
            }
        }
    }
    for im in &lto_inputs {
        for &fid in &im.meta.dllexport_funcs {
            if let Some(f) = im.ir.defined_func(fid) {
                exported.insert(f.name.clone());
            }
        }
        for alias_name in &im.meta.dllexport_func_aliases {
            exported.insert(alias_name.clone());
        }
        for &did in &im.meta.dllexport_data {
            if let Some(d) = im.ir.data_objects.get(did.index()) {
                exported.insert(d.name.clone());
            }
        }
    }
    expand_root_name_variants(&mut exported);

    let (merged_ir, merged_meta) = if lto_inputs.is_empty() {
        (IrModule::new(target), WzModuleMeta::default())
    } else {
        let selected = select_reachable_modules(lto_inputs, &exported);
        if selected.is_empty() {
            (IrModule::new(target), WzModuleMeta::default())
        } else {
            merge_lto_modules(selected, Some(&exported))?
        }
    };

    let mut merged_mod = CoreModule::from_ir("lto.fat".to_string(), merged_ir);
    merged_meta.apply_to(&mut merged_mod);
    let opt_lease = acquire_opt_lease(&merged_mod.ir, tm.opt_level, 1);
    let opt_threads = opt_lease.as_ref().map_or(1, |l| l.threads());
    let opt_res = tm.optimize_module_post_lto_with_extern_nounwind(
        &mut merged_mod,
        tm.opt_level,
        opt_threads,
        None,
    );
    drop(opt_lease);
    opt_res?;

    demote_available_externally_for_module(&mut merged_mod);
    let mut post_meta = WzModuleMeta::from_module(&merged_mod);
    gc_dead_module_items(&mut merged_mod.ir, &mut post_meta, Some(&exported));
    post_meta.apply_to(&mut merged_mod);

    let cg_lease = acquire_codegen_lease(&merged_mod.ir, paths.obj_path.is_some(), 1);
    let cg_threads = cg_lease.as_ref().map_or(1, |l| l.threads());
    let opts = tm.emit_options(tm.opt_level);
    emit_module_artifacts_core(
        paths,
        &mut merged_mod,
        tm,
        &opts,
        cg_threads,
        ObjectArtifactKind::NativeOnly,
        None,
        None,
    )?;
    drop(cg_lease);
    Ok(())
}
