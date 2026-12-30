//! Pure target-machine configuration, thread-lease acquisition, and artifact emission
//! (`emit_module_artifacts_core`) used by both direct CGU codegen and LTO partitions.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rustc_hash::FxHashSet;
use wz_ir::{Module as IrModule, print_module};
use wz_obj::{DebugFormat, ObjectOptions};
use wz_target::{Arch, OptLevel, Os, TargetSpec};

use crate::module::CoreModule;
use crate::pre_lto::{encode_wzlt_bundle_full, encode_wzlt_bundle_full_to_writer};

use super::{
    Arm64Emitter, CodegenEmitter, EmitOptions, ModuleOptimizer, MonoEmitInfo,
    NoMachineBackendEmitter, NoopOptimizer, ObjectArtifactKind, SessionCodegenSettings,
    WFC6_NS_OBJECT, WasmEmitter, WzIrObjectEmitter, WzOptOptimizer, X86_64Emitter,
    active_content_cache, active_object_cache, compiler_build_id, default_emitter_for,
    demote_available_externally_for_module, emit_lazy_stub_object, is_mono_cache_enabled_for,
    maybe_dump_ir_module, object_cache_key_with_kind_inner,
};

/// Resolves an emitter by name (`"arm64"`, `"x86_64"`, `"wasm"`, `"ir-only"`, `"none"`, or `"auto"`).
pub fn resolve_emitter_by_name(name: &str, target: &TargetSpec) -> Arc<dyn CodegenEmitter> {
    match name {
        "arm64" | "wz-arm64" => Arc::new(Arm64Emitter),
        "x86_64" | "wz-x86_64" => Arc::new(X86_64Emitter),
        "wasm" | "wz-wasm" => Arc::new(WasmEmitter),
        "ir-only" | "wz-ir-obj" => Arc::new(WzIrObjectEmitter),
        "none" | "no-machine-backend" => Arc::new(NoMachineBackendEmitter),
        _ => default_emitter_for(target, Arc::new(NoMachineBackendEmitter)),
    }
}

/// Resolves an optimizer by name (`"noop"` vs `"wz-opt"`) with optional PGO configuration.
pub fn resolve_optimizer(
    name: &str,
    pgo_mode: wz_opt::PgoMode,
    pgo_profile: Option<Arc<wz_runtime::WzPgoProfile>>,
) -> Arc<dyn ModuleOptimizer> {
    match name {
        "noop" => Arc::new(NoopOptimizer),
        _ => Arc::new(WzOptOptimizer::with_pgo(pgo_mode, pgo_profile)),
    }
}

/// Pure core target-machine bundle (mirrors `wz-mir`'s `WzTargetMachine` without `rustc_*`).
#[derive(Clone)]
pub struct CoreTargetMachine {
    pub target: TargetSpec,
    pub opt_level: OptLevel,
    pub pic: bool,
    pub emit_debug: bool,
    pub strip_local_symbols: bool,
    pub macho_platform: Option<u32>,
    pub macho_min_os: Option<(u16, u8, u8)>,
    pub is_lto: bool,
    pub codegen_units: usize,
    pub embed_wzir: bool,
    pub lazy_rlib: bool,
    pub defer_local_codegen: bool,
    pub patchable_o0: bool,
    pub settings: SessionCodegenSettings,
    pub optimizer: Arc<dyn ModuleOptimizer>,
    pub emitter: Arc<dyn CodegenEmitter>,
}

impl CoreTargetMachine {
    /// Builds [`EmitOptions`] matching `wz-mir`'s `WzTargetMachine::emit_options`.
    pub fn emit_options(&self, opt_level: OptLevel) -> EmitOptions {
        let fold_at_level = opt_level.is_optimized();
        EmitOptions {
            opt_level,
            pic: self.pic,
            emit_debug: self.emit_debug,
            object_options: ObjectOptions {
                fold_identical: fold_at_level,
                fold_rodata: fold_at_level,
                fold_relro: fold_at_level,
                cold_section_split: fold_at_level,
                emit_per_symbol_comdats: true,
                strip_local_symbols: self.strip_local_symbols,
                macho_platform: self.macho_platform,
                macho_min_os: self.macho_min_os,
                debug_format: if self.emit_debug {
                    DebugFormat::Auto
                } else {
                    DebugFormat::None
                },
                ..ObjectOptions::default()
            },
        }
    }

    /// Runs an IR optimizer closure while preserving function-keyed side tables
    /// (`fn_link_sections`, `fn_aligns`, `dllimport_funcs`, `dllexport_funcs`, and
    /// zero-byte ICF `dllexport_func_aliases`) across any `FuncId` compaction performed
    /// by `wz-opt` / `BisimulationIcfPass`.
    pub fn run_opt_preserving_fn_meta(
        module: &mut CoreModule,
        run: impl FnOnce(&mut IrModule) -> Result<(), String>,
    ) -> Result<(), String> {
        run_opt_preserving_fn_meta_fields(
            &mut module.ir,
            &module.used_symbols,
            &mut module.fn_link_sections,
            &mut module.fn_aligns,
            &mut module.dllimport_funcs,
            &mut module.dllexport_funcs,
            &mut module.dllexport_func_aliases,
            run,
        )
    }

    pub fn optimize_module_with_threads(
        &self,
        module: &mut CoreModule,
        opt_level: OptLevel,
        threads: usize,
    ) -> Result<(), String> {
        let cache = if is_mono_cache_enabled_for(opt_level) {
            active_content_cache()
        } else {
            None
        };
        let res = Self::run_opt_preserving_fn_meta(module, |ir| {
            self.optimizer
                .optimize_with_cache_and_threads(ir, opt_level, cache.as_deref(), threads)
        });
        if opt_level != OptLevel::None && !self.optimizer.preserves_inst_ids() {
            module.debug.invalidate_ir_anchors();
        }
        res
    }

    pub fn optimize_module_pre_lto_with_threads(
        &self,
        module: &mut CoreModule,
        opt_level: OptLevel,
        threads: usize,
    ) -> Result<(), String> {
        let cache = if is_mono_cache_enabled_for(opt_level) {
            active_content_cache()
        } else {
            None
        };
        let res = Self::run_opt_preserving_fn_meta(module, |ir| {
            self.optimizer
                .optimize_pre_lto_with_threads(ir, opt_level, cache.as_deref(), threads)
        });
        module.pre_lto_only = true;
        if opt_level != OptLevel::None && !self.optimizer.preserves_inst_ids() {
            module.debug.invalidate_ir_anchors();
        }
        res
    }

    pub fn optimize_module_post_lto_with_extern_nounwind(
        &self,
        module: &mut CoreModule,
        opt_level: OptLevel,
        threads: usize,
        extern_nounwind: Option<Arc<FxHashSet<String>>>,
    ) -> Result<(), String> {
        let cache = if is_mono_cache_enabled_for(opt_level) {
            active_content_cache()
        } else {
            None
        };
        let res = Self::run_opt_preserving_fn_meta(module, |ir| {
            self.optimizer.optimize_post_lto_with_extern_nounwind(
                ir,
                opt_level,
                cache.as_deref(),
                threads,
                extern_nounwind,
            )
        });
        module.pre_lto_only = false;
        if opt_level != OptLevel::None && !self.optimizer.preserves_inst_ids() {
            module.debug.invalidate_ir_anchors();
        }
        res
    }

    pub fn optimize_module_post_lto_early_with_threads(
        &self,
        module: &mut CoreModule,
        opt_level: OptLevel,
        threads: usize,
    ) -> Result<(), String> {
        self.optimize_module_post_lto_early_with_extern_nounwind(module, opt_level, threads, None)
    }

    pub fn optimize_module_post_lto_late_with_threads(
        &self,
        module: &mut CoreModule,
        opt_level: OptLevel,
        threads: usize,
    ) -> Result<(), String> {
        self.optimize_module_post_lto_late_with_extern_nounwind(module, opt_level, threads, None)
    }

    pub fn optimize_module_post_lto_early_with_extern_nounwind(
        &self,
        module: &mut CoreModule,
        opt_level: OptLevel,
        threads: usize,
        extern_nounwind: Option<Arc<FxHashSet<String>>>,
    ) -> Result<(), String> {
        let cache = if is_mono_cache_enabled_for(opt_level) {
            active_content_cache()
        } else {
            None
        };
        let res = Self::run_opt_preserving_fn_meta(module, |ir| {
            self.optimizer.optimize_post_lto_early_with_extern_nounwind(
                ir,
                opt_level,
                cache.as_deref(),
                threads,
                extern_nounwind,
            )
        });
        if opt_level != OptLevel::None && !self.optimizer.preserves_inst_ids() {
            module.debug.invalidate_ir_anchors();
        }
        res
    }

    pub fn optimize_module_post_lto_late_with_extern_nounwind(
        &self,
        module: &mut CoreModule,
        opt_level: OptLevel,
        threads: usize,
        extern_nounwind: Option<Arc<FxHashSet<String>>>,
    ) -> Result<(), String> {
        let cache = if is_mono_cache_enabled_for(opt_level) {
            active_content_cache()
        } else {
            None
        };
        let res = Self::run_opt_preserving_fn_meta(module, |ir| {
            self.optimizer.optimize_post_lto_late_with_extern_nounwind(
                ir,
                opt_level,
                cache.as_deref(),
                threads,
                extern_nounwind,
            )
        });
        module.pre_lto_only = false;
        if opt_level != OptLevel::None && !self.optimizer.preserves_inst_ids() {
            module.debug.invalidate_ir_anchors();
        }
        res
    }
}

/// Output paths requested by `emit_module_artifacts_core`.
#[derive(Clone, Debug, Default)]
pub struct CoreArtifactPaths {
    pub ir_path: Option<PathBuf>,
    pub bc_path: Option<PathBuf>,
    pub asm_path: Option<PathBuf>,
    pub obj_path: Option<PathBuf>,
}

/// Emits requested artifacts (`.wzir`, `.bc`, `.s`, `.o`) for `module` to disk.
#[allow(clippy::too_many_arguments)]
pub fn emit_module_artifacts_core(
    paths: &CoreArtifactPaths,
    module: &mut CoreModule,
    tm: &CoreTargetMachine,
    opts: &EmitOptions,
    threads: usize,
    artifact_kind: ObjectArtifactKind,
    wzir_bytes: Option<&[u8]>,
    extern_nounwind: Option<&FxHashSet<String>>,
) -> Result<(), String> {
    let emitter = tm.emitter.as_ref();
    maybe_dump_ir_module(&module.name, &module.ir);

    if let Some(ref path) = paths.ir_path {
        let text = print_module(&module.ir);
        fs::write(path, text)
            .map_err(|e| format!("failed to write wz-ir `{}`: {e}", path.display()))?;
    }

    let computed_lazy_wzlt: Option<Vec<u8>>;
    let eff_wzir_for_obj = if artifact_kind == ObjectArtifactKind::LazyStubWithWzir
        && let Some(ref path) = paths.bc_path
    {
        let buf: &[u8] = if let Some(b) = wzir_bytes {
            b
        } else {
            computed_lazy_wzlt = Some(encode_wzlt_bundle_full(module, true)?);
            computed_lazy_wzlt.as_deref().unwrap()
        };
        fs::write(path, buf)
            .map_err(|e| format!("failed to write WZLT bitcode `{}`: {e}", path.display()))?;
        Some(buf)
    } else {
        if let Some(ref path) = paths.bc_path {
            let file = fs::File::create(path)
                .map_err(|e| format!("failed to create WZLT bitcode `{}`: {e}", path.display()))?;
            let writer = std::io::BufWriter::with_capacity(64 * 1024, file);
            let _ = encode_wzlt_bundle_full_to_writer(module, true, writer)
                .map_err(|e| format!("failed to stream WZLT bitcode `{}`: {e}", path.display()))?;
        }
        wzir_bytes
    };

    if paths.asm_path.is_some()
        || (paths.obj_path.is_some() && artifact_kind != ObjectArtifactKind::LazyStubWithWzir)
    {
        demote_available_externally_for_module(module);
    }

    if let Some(ref path) = paths.asm_path {
        let asm = emitter.emit_assembly(&module.ir, &module.ir.target, opts)?;
        fs::write(path, asm)
            .map_err(|e| format!("failed to write asm `{}`: {e}", path.display()))?;
    }

    if let Some(ref path) = paths.obj_path {
        emit_object_to_path_cached(
            path,
            module,
            tm,
            opts,
            threads,
            artifact_kind,
            eff_wzir_for_obj,
            extern_nounwind,
        )?;
    }

    Ok(())
}

/// Emits a single `.o` file to `path`, consulting `WFC6` object & mono caches identically
/// to the monolithic driver.
#[allow(clippy::too_many_arguments)]
pub fn emit_object_to_path_cached(
    path: &Path,
    module: &mut CoreModule,
    tm: &CoreTargetMachine,
    opts: &EmitOptions,
    threads: usize,
    artifact_kind: ObjectArtifactKind,
    wzir_bytes: Option<&[u8]>,
    extern_nounwind: Option<&FxHashSet<String>>,
) -> Result<(), String> {
    let emitter = tm.emitter.as_ref();
    let computed_wzir: Option<Vec<u8>>;
    let wzir_from_current_module = (wzir_bytes.is_none()
        || artifact_kind == ObjectArtifactKind::LazyStubWithWzir)
        && artifact_kind != ObjectArtifactKind::NativeOnly;
    let eff_wzir = if let Some(b) = wzir_bytes {
        Some(b)
    } else if artifact_kind != ObjectArtifactKind::NativeOnly {
        computed_wzir = Some(encode_wzlt_bundle_full(module, false)?);
        computed_wzir.as_deref()
    } else {
        None
    };

    let obj_cache = if opts.opt_level == OptLevel::None {
        None
    } else {
        active_object_cache()
    };
    let need_mono = artifact_kind != ObjectArtifactKind::LazyStubWithWzir
        && is_mono_cache_enabled_for(opts.opt_level)
        && active_content_cache().is_some();
    let build_id = if obj_cache.is_some() || need_mono {
        compiler_build_id(&tm.settings.rustc_version)
    } else {
        None
    };
    let cache_key = obj_cache.as_ref().and_then(|_| {
        build_id.map(|bid| {
            let mut k = object_cache_key_with_kind_inner(
                &bid,
                &tm.settings,
                &module.ir.target,
                emitter,
                opts,
                module,
                artifact_kind,
                eff_wzir,
                wzir_from_current_module,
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
    let cached = match (&obj_cache, cache_key) {
        (Some(c), Some(k)) => c.get(WFC6_NS_OBJECT, k),
        _ => None,
    };
    let mono_info = if need_mono {
        build_id.map(|bid| {
            let unwind_model = match module.ir.target.os {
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

    if let Some(hit) = cached {
        fs::write(path, hit.as_bytes())
            .map_err(|e| format!("failed to write object `{}`: {e}", path.display()))
    } else if obj_cache.is_none() && artifact_kind != ObjectArtifactKind::LazyStubWithWzir {
        let wzir_arg = if artifact_kind == ObjectArtifactKind::NativeWithWzir {
            eff_wzir
        } else {
            None
        };
        let target = module.ir.target;
        emitter.emit_wz_object_to_path_dropping_ir(
            module,
            &target,
            opts,
            wzir_arg,
            mono_info.as_ref(),
            threads,
            tm.patchable_o0,
            extern_nounwind,
            path,
        )
    } else {
        let bytes = match artifact_kind {
            ObjectArtifactKind::LazyStubWithWzir => {
                let payload = eff_wzir.expect("LazyStubWithWzir always carries WZLT bytes");
                emit_lazy_stub_object(&module.name, &module.ir.target, payload)?
            }
            ObjectArtifactKind::NativeWithWzir => emitter
                .emit_wz_object_with_mono_threads_demoted_patchable_and_nounwind(
                    module,
                    &module.ir.target,
                    opts,
                    eff_wzir,
                    mono_info.as_ref(),
                    threads,
                    tm.patchable_o0,
                    extern_nounwind,
                )?,
            ObjectArtifactKind::NativeOnly => emitter
                .emit_wz_object_with_mono_threads_demoted_patchable_and_nounwind(
                    module,
                    &module.ir.target,
                    opts,
                    None,
                    mono_info.as_ref(),
                    threads,
                    tm.patchable_o0,
                    extern_nounwind,
                )?,
        };
        if let (Some(c), Some(k)) = (&obj_cache, cache_key) {
            let shared: Arc<[u8]> = bytes.into();
            c.put(WFC6_NS_OBJECT, k, Arc::clone(&shared));
            fs::write(path, &*shared)
                .map_err(|e| format!("failed to write object `{}`: {e}", path.display()))
        } else {
            fs::write(path, &bytes)
                .map_err(|e| format!("failed to write object `{}`: {e}", path.display()))
        }
    }
}

pub fn module_parallel_eligible(module: &IrModule, min_funcs: usize, min_insts: usize) -> bool {
    if module.functions.len() < min_funcs {
        return false;
    }
    let mut total = 0usize;
    for f in &module.functions {
        total += f.insts.len();
        if total >= min_insts {
            return true;
        }
    }
    false
}

pub fn acquire_opt_lease(
    module: &IrModule,
    opt_level: OptLevel,
    remaining_cgus: usize,
) -> Option<wz_runtime::codegen_threads::ThreadLease> {
    if opt_level != OptLevel::None && module_parallel_eligible(module, 32, 6144) {
        Some(wz_runtime::codegen_threads::acquire_module_threads(
            remaining_cgus.max(1),
        ))
    } else {
        None
    }
}

pub fn acquire_codegen_lease(
    module: &IrModule,
    emit_obj: bool,
    remaining_cgus: usize,
) -> Option<wz_runtime::codegen_threads::ThreadLease> {
    let min_insts = if module.target.arch == Arch::AArch64 {
        4096
    } else {
        1024
    };
    if emit_obj && module_parallel_eligible(module, 16, min_insts) {
        Some(wz_runtime::codegen_threads::acquire_module_threads(
            remaining_cgus.max(1),
        ))
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_opt_preserving_fn_meta_fields(
    ir: &mut IrModule,
    used_symbols: &[String],
    fn_link_sections: &mut rustc_hash::FxHashMap<wz_ir::FuncId, String>,
    fn_aligns: &mut rustc_hash::FxHashMap<wz_ir::FuncId, u32>,
    dllimport_funcs: &mut FxHashSet<wz_ir::FuncId>,
    dllexport_funcs: &mut FxHashSet<wz_ir::FuncId>,
    dllexport_func_aliases: &mut FxHashSet<String>,
    run: impl FnOnce(&mut IrModule) -> Result<(), String>,
) -> Result<(), String> {
    let has_def_meta = !used_symbols.is_empty()
        || !fn_link_sections.is_empty()
        || !fn_aligns.is_empty()
        || !dllexport_funcs.is_empty()
        || !dllexport_func_aliases.is_empty();
    let mut saved_sections: Vec<(String, String)> = Vec::new();
    let mut saved_aligns: Vec<(String, u32)> = Vec::new();
    let mut saved_dllexports: Vec<String> = Vec::new();
    let mut saved_dllimports: Vec<String> = Vec::new();

    if has_def_meta {
        let used_set: FxHashSet<&str> = used_symbols.iter().map(String::as_str).collect();
        for func in &mut ir.functions {
            let mut pin = used_set.contains(func.name.as_str());
            if let Some(sec) = fn_link_sections.get(&func.id) {
                saved_sections.push((func.name.clone(), sec.clone()));
                pin = true;
            }
            if let Some(&al) = fn_aligns.get(&func.id) {
                saved_aligns.push((func.name.clone(), al));
                pin = true;
            }
            if dllexport_funcs.contains(&func.id) {
                saved_dllexports.push(func.name.clone());
                // Pin local `dllexport` functions so dead-local pruning/ICF cannot drop them
                // without emitting a named `FuncAlias`; externally visible `dllexport`
                // functions may fold into zero-byte `FuncAlias`es tracked below.
                if matches!(
                    func.meta.linkage,
                    wz_ir::Linkage::Internal | wz_ir::Linkage::Private
                ) {
                    pin = true;
                }
            }
            if pin {
                func.meta.pin_identity = true;
            }
        }
        for name in dllexport_func_aliases.iter() {
            saved_dllexports.push(name.clone());
        }
    }
    if !dllimport_funcs.is_empty() {
        for &fid in dllimport_funcs.iter() {
            match ir.func_index.get(fid.index()).copied() {
                Some(wz_ir::FuncEntry::Extern(ei)) => {
                    saved_dllimports.push(ir.extern_funcs[ei as usize].name.clone());
                }
                Some(wz_ir::FuncEntry::Defined(fi))
                    if ir.functions[fi as usize].meta.linkage
                        == wz_ir::Linkage::AvailableExternally =>
                {
                    saved_dllimports.push(ir.functions[fi as usize].name.clone());
                }
                _ => {}
            }
        }
    }

    run(ir)?;

    if !saved_sections.is_empty()
        || !saved_aligns.is_empty()
        || !saved_dllexports.is_empty()
        || !dllexport_funcs.is_empty()
        || !dllexport_func_aliases.is_empty()
    {
        let by_name: rustc_hash::FxHashMap<&str, wz_ir::FuncId> =
            ir.functions.iter().map(|f| (f.name.as_str(), f.id)).collect();
        if !saved_sections.is_empty() {
            fn_link_sections.clear();
            for (name, sec) in saved_sections {
                if let Some(&fid) = by_name.get(name.as_str()) {
                    fn_link_sections.insert(fid, sec);
                }
            }
        }
        if !saved_aligns.is_empty() {
            fn_aligns.clear();
            for (name, al) in saved_aligns {
                if let Some(&fid) = by_name.get(name.as_str()) {
                    fn_aligns.insert(fid, al);
                }
            }
        }
        if !saved_dllexports.is_empty()
            || !dllexport_funcs.is_empty()
            || !dllexport_func_aliases.is_empty()
        {
            let alias_names: FxHashSet<&str> =
                ir.aliases.iter().map(|a| a.name.as_str()).collect();
            dllexport_funcs.clear();
            dllexport_func_aliases.clear();
            for name in saved_dllexports {
                if let Some(&fid) = by_name.get(name.as_str()) {
                    dllexport_funcs.insert(fid);
                } else if alias_names.contains(name.as_str()) {
                    dllexport_func_aliases.insert(name);
                }
            }
        }
    }
    if !saved_dllimports.is_empty() || !dllimport_funcs.is_empty() {
        let mut ext_by_name: rustc_hash::FxHashMap<&str, wz_ir::FuncId> =
            ir.extern_funcs.iter().map(|e| (e.name.as_str(), e.id)).collect();
        for f in &ir.functions {
            if f.meta.linkage == wz_ir::Linkage::AvailableExternally {
                ext_by_name.entry(f.name.as_str()).or_insert(f.id);
            }
        }
        dllimport_funcs.clear();
        for name in saved_dllimports {
            if let Some(&fid) = ext_by_name.get(name.as_str()) {
                dllimport_funcs.insert(fid);
            }
        }
    }
    Ok(())
}
