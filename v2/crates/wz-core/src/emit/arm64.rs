#[allow(unused_imports)]
use std::collections::{HashSet, VecDeque};
#[allow(unused_imports)]
use std::fs;
#[allow(unused_imports)]
use std::path::{Path, PathBuf};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
#[allow(unused_imports)]
use std::sync::{Arc, Mutex, OnceLock, RwLock};

#[allow(unused_imports)]
use rustc_hash::{FxHashMap, FxHashSet};
#[allow(unused_imports)]
use wz_ir::{
    AsmOperandKind, BlockId, CallTarget, DataId, DataObject as IrDataObject,
    DataReloc as IrDataReloc, DataRelocKind as IrDataRelocKind, DataSection as IrDataSection,
    EhAux, EhClause, FuncEntry, FuncId, Function as IrFunction, FunctionMeta as IrFunctionMeta,
    GlobalRef, InstFlags, Linkage as IrLinkage, Module as IrModule, Opcode,
    Signature as IrSignature, Visibility as IrVisibility, encode_module, print_module,
    verify_module,
};
#[allow(unused_imports)]
use wz_obj::{
    DataObject as ObjDataObject, DebugFile, DebugFormat, DebugInfo as ObjDebugInfo, DebugVariable,
    DefinedFunction as ObjDefinedFunction, DwarfVersion, LineEntry, Linkage as ObjLinkage,
    ObjSymbolId, ObjectModule, ObjectOptions, RelocKind, Relocation as ObjRelocation, SectionKind,
    SymbolAlias as ObjSymbolAlias, SymbolDecl, SymbolKind, Visibility as ObjVisibility,
};
#[allow(unused_imports)]
use wz_opt::passes::mono_cache::{
    self, CachedCfiOp, CachedFunclet, CachedItaniumAction, CachedItaniumCallSite,
    CachedItaniumLsda, CachedMachineBody, CachedMsvcHandlerType, CachedMsvcIpToStateEntry,
    CachedMsvcSehFuncInfo, CachedMsvcTryBlockMapEntry, CachedMsvcUnwindMapEntry,
    CachedOutlineMeta, CachedShrinkWrapOffsets, CachedUnwind, CachedWin64UnwindCode,
    CachedWin64UnwindOp, ConcreteSymbolKind, DebugInfoMode, MonoCacheContext, RelocTarget,
    RelocTemplate, WFC6_NS_MONO_BODY, WireRelocKind,
};
#[allow(unused_imports)]
use wz_runtime::content_cache::{ContentCache, DEFAULT_RAM_LRU_BYTES, MAX_SNAPSHOT_BYTES};
#[allow(unused_imports)]
use wz_target::{Abi, Arch, ObjectFormat, OptLevel, Os, TargetSpec};

#[allow(unused_imports)]
use crate::module::{CoreDebugUnitInfo as DebugUnitInfo, CoreModule as WzModule, DebugInstLoc};
#[allow(unused_imports)]
use crate::lto::gc_unreachable_thin_clones;
#[allow(unused_imports)]
use super::*;

/// [`wz_arm64::compile_module`]. Anything the backend does not implement yet
/// fails closed with `wz-arm64: unsupported <op> (planned)`.
#[derive(Debug, Default, Clone, Copy)]
pub struct Arm64Emitter;

impl Arm64Emitter {
    /// Whether `target` is supported (`aarch64` macOS, Linux ELF64, or Windows MSVC/GNU).
    pub fn supports(target: &TargetSpec) -> bool {
        target.arch == Arch::AArch64
            && (matches!(target.os, Os::MacOs | Os::Linux)
                || (target.os == Os::Windows && matches!(target.abi, Abi::Msvc | Abi::Gnu)))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_object_with_debug(
        &self,
        module: &IrModule,
        extern_data: &FxHashSet<DataId>,
        debug: Option<&DebugUnitInfo>,
        wz_meta: Option<&WzLinkMeta<'_>>,
        target: &TargetSpec,
        opts: &EmitOptions,
        threads: usize,
        wzir: Option<&[u8]>,
        mono_info: Option<&MonoEmitInfo>,
        already_demoted: bool,
        patchable_o0: bool,
        extern_nounwind: Option<&FxHashSet<String>>,
    ) -> Result<(ObjectModule, Option<f64>, usize), String> {
        if !Self::supports(target) {
            return Err(format!(
                "wz-arm64: unsupported target `{target}` (planned); supported: \
                 aarch64-apple-darwin, aarch64-unknown-linux-gnu/musl, aarch64-pc-windows-msvc/gnullvm"
            ));
        }
        if (cfg!(debug_assertions) || std::env::var_os("WHIZZLER_VERIFY_IR").is_some())
            && let Err(errs) = verify_module(module)
        {
            let summary = errs
                .iter()
                .take(8)
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("\n  ");
            return Err(format!(
                "wz-ir verification failed ({} errors):\n  {summary}",
                errs.len()
            ));
        }
        let active_debug = if opts.emit_debug {
            debug.filter(|d| !d.files.is_empty())
        } else {
            None
        };
        let file_id_map: FxHashMap<u32, u32> = active_debug
            .map(|dbg| {
                dbg.files
                    .iter()
                    .enumerate()
                    .map(|(idx, f)| (f.id, idx as u32))
                    .collect()
            })
            .unwrap_or_default();

        let module = if already_demoted {
            debug_assert!(
                !module
                    .functions
                    .iter()
                    .any(|f| f.meta.linkage == IrLinkage::AvailableExternally)
                    && !module
                        .aliases
                        .iter()
                        .any(|a| a.linkage == IrLinkage::AvailableExternally)
                    && !module
                        .data_objects
                        .iter()
                        .any(|d| d.linkage == IrLinkage::AvailableExternally),
                "emit_with_debug called with already_demoted=true on undemoted module"
            );
            std::borrow::Cow::Borrowed(module)
        } else {
            demote_available_externally(module)
        };
        let module: &IrModule = &module;
        let has_coff_dllimport = target.object_format() == ObjectFormat::Coff
            && wz_meta
                .is_some_and(|m| !m.dllimport_funcs.is_empty() || !m.dllimport_data.is_empty());
        let mono_cache_handle = if !has_coff_dllimport
            && mono_info.is_some()
            && is_mono_cache_enabled_for(opts.opt_level)
        {
            active_content_cache()
        } else {
            None
        };
        let mono_hook = mono_info
            .zip(mono_cache_handle.as_deref())
            .map(|(info, cache)| {
                let arm64_nounwind_by_fid = (!matches!(
                    opts.opt_level,
                    OptLevel::None | OptLevel::Less
                ))
                .then(|| wz_arm64::compute_nounwind_by_func_id(module, extern_nounwind));
                WzMonoBodyHook {
                    cache,
                    info,
                    target: *target,
                    opt_level: opts.opt_level,
                    min_insts: mono_cache_min_insts(opts.opt_level),
                    arm64_nounwind_by_fid,
                    local_hits: AtomicU64::new(0),
                    local_misses: AtomicU64::new(0),
                    local_stores: AtomicU64::new(0),
                    local_skips: AtomicU64::new(0),
                }
            });
        let inst_loc_index =
            active_debug.map(|dbg| ModuleInstLocIndex::build(dbg, module.func_index.len()));
        let gen_code = |map: &ObjectSymbolMap| -> Result<MachineModuleCode, String> {
            let func_syms: Vec<wz_arm64::enc::SymRef> =
                map.func_syms.iter().map(|&s| wz_arm64::enc::SymRef(s)).collect();
            let data_syms: Vec<wz_arm64::enc::SymRef> =
                map.data_syms.iter().map(|&s| wz_arm64::enc::SymRef(s)).collect();
            let ctx = wz_arm64::ModuleCtx {
                func_syms: &func_syms,
                data_syms: &data_syms,
                extern_data: &map.extern_data,
                first_free_sym: map.first_free_sym,
                pic: opts.pic,
                emit_debug: active_debug.is_some(),
                verify_regalloc: cfg!(debug_assertions),
                force_dwarf_unwind: force_dwarf_unwind_enabled(false),
                patchable_min_prefix: if opts.opt_level == OptLevel::None && patchable_o0 {
                    4
                } else {
                    0
                },
                outline_size_opt: matches!(opts.opt_level, OptLevel::Size | OptLevel::MinSize),
            };
            let hook_ref = mono_hook
                .as_ref()
                .map(|h| h as &dyn wz_arm64::MonoBodyHook);
            let dllimport_func_syms: FxHashMap<FuncId, wz_arm64::enc::SymRef> = map
                .dllimport_imp_func_syms
                .iter()
                .map(|(&fid, &sym)| (fid, wz_arm64::enc::SymRef(sym)))
                .collect();
            let dllimport_data_syms: FxHashMap<DataId, wz_arm64::enc::SymRef> = map
                .dllimport_imp_data_syms
                .iter()
                .map(|(&did, &sym)| (did, wz_arm64::enc::SymRef(sym)))
                .collect();
            let dllimport = if dllimport_func_syms.is_empty() && dllimport_data_syms.is_empty() {
                None
            } else {
                Some(wz_arm64::DllImportMap {
                    func_imp_syms: &dllimport_func_syms,
                    data_imp_syms: &dllimport_data_syms,
                })
            };
            let compiled =
                wz_arm64::compile_module_with_opt_mono_cache_threads_nounwind_tls_and_dllimport(
                    module,
                    &ctx,
                    opts.opt_level,
                    hook_ref,
                    threads,
                    extern_nounwind,
                    wz_arm64::ElfTlsModel::Auto,
                    dllimport,
                )
                .map_err(|e| e.to_string())?;
            let mut functions: Vec<Option<MachineFunctionCode>> =
                vec![None; module.func_index.len()];
            for cf in compiled.functions {
                let line_entries = active_debug
                    .zip(inst_loc_index.as_ref())
                    .map(|(dbg, idx)| {
                        build_line_entries_for_func(
                            dbg,
                            idx,
                            &file_id_map,
                            cf.func,
                            cf.bytes.len() as u32,
                            &cf.inst_offsets,
                        )
                    })
                    .unwrap_or_default();
                functions[cf.func.index()] = Some(MachineFunctionCode {
                    bytes: cf.bytes,
                    align: cf.align,
                    relocs: cf.relocs,
                    unwind: Some(cf.unwind),
                    line_entries,
                    ..MachineFunctionCode::default()
                });
            }
            let mut extra_externs: Vec<SymbolDecl> = compiled
                .helper_externs
                .into_iter()
                .map(|h| {
                    let kind = if h.name == "_tls_index" {
                        SymbolKind::Data
                    } else {
                        SymbolKind::Function
                    };
                    SymbolDecl {
                        id: ObjSymbolId(h.sym.0),
                        name: h.name,
                        linkage: ObjLinkage::External,
                        visibility: ObjVisibility::Default,
                        kind,
                        weak_import: false,
                        verbatim_name: false,
                    }
                })
                .collect();
            for ge in compiled.global_asm_externs {
                extra_externs.push(SymbolDecl {
                    id: ObjSymbolId(ge.sym.0),
                    name: ge.name,
                    linkage: ObjLinkage::External,
                    visibility: ObjVisibility::Default,
                    kind: SymbolKind::Function,
                    weak_import: ge.weak_import,
                    verbatim_name: true,
                });
            }
            let extra_functions = build_outlined_obj_functions(
                compiled.outlined_functions,
                &extra_externs,
                module,
                map,
                wz_meta,
                target,
                opts,
            );
            let global_asm_functions = compiled
                .global_asm_functions
                .into_iter()
                .map(|gf| ObjDefinedFunction {
                    symbol: SymbolDecl {
                        id: ObjSymbolId(gf.sym.0),
                        name: gf.name,
                        linkage: gf.linkage,
                        visibility: gf.visibility,
                        kind: SymbolKind::Function,
                        weak_import: false,
                        verbatim_name: true,
                    },
                    bytes: gf.bytes,
                    align: gf.align,
                    relocs: gf.relocs,
                    unwind: None,
                    cold: false,
                    address_significant: true,
                    comdat: None,
                    section_override: gf.section_override,
                    line_entries: Vec::new(),
                    local_vars: Vec::new(),
                })
                .collect();
            let global_asm_function_aliases = compiled
                .global_asm_function_aliases
                .into_iter()
                .map(|ga| ObjSymbolAlias {
                    symbol: SymbolDecl {
                        id: ga.sym,
                        name: ga.name,
                        linkage: ga.linkage,
                        visibility: ga.visibility,
                        kind: SymbolKind::Function,
                        weak_import: false,
                        verbatim_name: true,
                    },
                    target: ga.target,
                    offset: ga.offset,
                    alt_entry: ga.alt_entry,
                })
                .collect();
            let mut global_asm_retained: Vec<ObjSymbolId> = compiled
                .inline_asm_retained
                .into_iter()
                .map(|s| ObjSymbolId(s.0))
                .collect();
            let global_asm_data = compiled
                .global_asm_data
                .into_iter()
                .map(|gd| {
                    let sym_id = ObjSymbolId(gd.sym.0);
                    if gd.retained {
                        global_asm_retained.push(sym_id);
                    }
                    let address_significant = !gd.bytes.is_empty() || gd.zero_fill_len > 0;
                    ObjDataObject {
                        symbol: SymbolDecl {
                            id: sym_id,
                            name: gd.name,
                            linkage: gd.linkage,
                            visibility: gd.visibility,
                            kind: SymbolKind::Data,
                            weak_import: false,
                            verbatim_name: true,
                        },
                        section: gd.section,
                        bytes: gd.bytes,
                        zero_fill_len: gd.zero_fill_len,
                        align: gd.align,
                        relocs: gd.relocs,
                        address_significant,
                        comdat: None,
                        section_override: gd.section_override,
                    }
                })
                .collect();
            let global_asm_weak_externs = compiled
                .global_asm_weak_externs
                .into_iter()
                .map(|s| ObjSymbolId(s.0))
                .collect();
            Ok(MachineModuleCode {
                functions,
                extra_externs,
                extra_functions,
                global_asm_functions,
                global_asm_function_aliases,
                global_asm_data,
                global_asm_retained,
                global_asm_weak_externs,
            })
        };
        let opt_time = std::env::var_os("WHIZZLER_OPT_TIME").is_some_and(|v| v == "1");
        let t_codegen = opt_time.then(std::time::Instant::now);
        let mut obj = build_object_module_with_meta(
            module,
            extern_data,
            target,
            opts,
            Some(&gen_code),
            wz_meta,
        )?;
        if live_dispatch_enabled(opts.opt_level, false) {
            apply_live_dispatch_stubs(&mut obj)?;
        }
        obj.embedded_wzir = wzir.filter(|b| !b.is_empty()).map(|b| b.to_vec());
        let codegen_ms = t_codegen.map(|t| t.elapsed().as_secs_f64() * 1000.0);
        if let Some(dbg) = active_debug {
            obj.debug_info = Some(build_obj_debug_info(dbg, target));
        }
        if let Some(ref hook) = mono_hook
            && mono_stats_logging_enabled()
        {
            let h = hook.local_hits.load(AtomicOrdering::Relaxed);
            let m = hook.local_misses.load(AtomicOrdering::Relaxed);
            let st = hook.local_stores.load(AtomicOrdering::Relaxed);
            let sk = hook.local_skips.load(AtomicOrdering::Relaxed);
            let total = h + m;
            let rate = if total > 0 {
                (h as f64 / total as f64) * 100.0
            } else {
                0.0
            };
            eprintln!(
                "  mono_cache: hits={h} misses={m} stores={st} skips={sk} ({rate:.1}% hit rate)"
            );
        }
        Ok((obj, codegen_ms, module.functions.len()))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_with_debug(
        &self,
        module: &IrModule,
        extern_data: &FxHashSet<DataId>,
        debug: Option<&DebugUnitInfo>,
        wz_meta: Option<&WzLinkMeta<'_>>,
        target: &TargetSpec,
        opts: &EmitOptions,
        threads: usize,
        wzir: Option<&[u8]>,
        mono_info: Option<&MonoEmitInfo>,
        already_demoted: bool,
        patchable_o0: bool,
        extern_nounwind: Option<&FxHashSet<String>>,
    ) -> Result<Vec<u8>, String> {
        let (obj, codegen_ms, fn_count) = self.build_object_with_debug(
            module,
            extern_data,
            debug,
            wz_meta,
            target,
            opts,
            threads,
            wzir,
            mono_info,
            already_demoted,
            patchable_o0,
            extern_nounwind,
        )?;
        let t_obj = codegen_ms.map(|_| std::time::Instant::now());
        let out = serialize_object_module_vec(target, &obj);
        if let (Some(c_ms), Some(t_obj)) = (codegen_ms, t_obj) {
            let o_ms = t_obj.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "  stage:arm64_codegen    {:8.3} ms {:6} runs  unchanged:    0.000 ms      0 runs",
                c_ms, fn_count
            );
            eprintln!(
                "  stage:wz_obj_write     {:8.3} ms      1 runs  unchanged:    0.000 ms      0 runs",
                o_ms
            );
        }
        out
    }
}

impl CodegenEmitter for Arm64Emitter {
    fn name(&self) -> &'static str {
        "wz-arm64"
    }

    fn identity(&self) -> String {
        format!("{}/v1", self.name())
    }

    fn consumes_debug_vars(&self) -> bool {
        false
    }

    fn emit_object(
        &self,
        module: &IrModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        self.emit_with_debug(
            module,
            &FxHashSet::default(),
            None,
            None,
            target,
            opts,
            1,
            None,
            None,
            false,
            true,
            None,
        )
    }

    fn emit_wz_object(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_and_threads(module, target, opts, None, None, 1)
    }

    fn emit_wz_object_with_wzir_and_threads(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        threads: usize,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_and_threads(module, target, opts, wzir, None, threads)
    }

    fn emit_wz_object_with_mono_and_threads(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
    ) -> Result<Vec<u8>, String> {
        let meta = WzLinkMeta::from_module(module);
        self.emit_with_debug(
            &module.ir,
            &module.extern_data,
            Some(&module.debug),
            Some(&meta),
            target,
            opts,
            threads.max(1),
            wzir,
            mono,
            false,
            true,
            None,
        )
    }

    fn emit_wz_object_with_mono_and_threads_demoted(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_threads_demoted_and_patchable(
            module, target, opts, wzir, mono, threads, true,
        )
    }

    fn emit_wz_object_with_mono_threads_demoted_and_patchable(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
        patchable_o0: bool,
    ) -> Result<Vec<u8>, String> {
        self.emit_wz_object_with_mono_threads_demoted_patchable_and_nounwind(
            module,
            target,
            opts,
            wzir,
            mono,
            threads,
            patchable_o0,
            None,
        )
    }

    fn emit_wz_object_with_mono_threads_demoted_patchable_and_nounwind(
        &self,
        module: &WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
        patchable_o0: bool,
        extern_nounwind: Option<&FxHashSet<String>>,
    ) -> Result<Vec<u8>, String> {
        let meta = WzLinkMeta::from_module(module);
        self.emit_with_debug(
            &module.ir,
            &module.extern_data,
            Some(&module.debug),
            Some(&meta),
            target,
            opts,
            threads.max(1),
            wzir,
            mono,
            true,
            patchable_o0,
            extern_nounwind,
        )
    }

    fn emit_wz_object_to_path_dropping_ir(
        &self,
        module: &mut WzModule,
        target: &TargetSpec,
        opts: &EmitOptions,
        wzir: Option<&[u8]>,
        mono: Option<&MonoEmitInfo>,
        threads: usize,
        patchable_o0: bool,
        extern_nounwind: Option<&FxHashSet<String>>,
        out_path: &Path,
    ) -> Result<(), String> {
        let (obj, codegen_ms, fn_count) = {
            let meta = WzLinkMeta::from_module(module);
            self.build_object_with_debug(
                &module.ir,
                &module.extern_data,
                Some(&module.debug),
                Some(&meta),
                target,
                opts,
                threads.max(1),
                wzir,
                mono,
                true,
                patchable_o0,
                extern_nounwind,
            )?
        };
        drop_ir_function_bodies(&mut module.ir);
        let t_obj = codegen_ms.map(|_| std::time::Instant::now());
        stream_object_module_to_path(target, &obj, out_path)?;
        if let (Some(c_ms), Some(t_obj)) = (codegen_ms, t_obj) {
            let o_ms = t_obj.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "  stage:arm64_codegen    {:8.3} ms {:6} runs  unchanged:    0.000 ms      0 runs",
                c_ms, fn_count
            );
            eprintln!(
                "  stage:wz_obj_write     {:8.3} ms      1 runs  unchanged:    0.000 ms      0 runs",
                o_ms
            );
        }
        Ok(())
    }
}

fn build_outlined_obj_functions(
    outlined_functions: Vec<wz_arm64::OutlinedFunction>,
    extra_externs: &[SymbolDecl],
    module: &IrModule,
    map: &ObjectSymbolMap,
    wz_meta: Option<&WzLinkMeta<'_>>,
    target: &TargetSpec,
    opts: &EmitOptions,
) -> Vec<ObjDefinedFunction> {
    let obj_fmt = target.object_format();
    let helper_names: FxHashMap<u32, &str> = extra_externs
        .iter()
        .map(|h| (h.id.0, h.name.as_str()))
        .collect();
    // Mirror `obj_builder.rs:777-780`: real `data_aliases` are also marked in `extern_data`,
    // so check `data_alias_links` (when the alias target is defined in this module) BEFORE
    // checking `map.extern_data`.
    let data_alias_links: FxHashMap<usize, (DataId, IrLinkage, IrVisibility)> = wz_meta
        .map(|m| {
            m.data_aliases
                .iter()
                .map(|&(aid, tid, l, v)| (aid.index(), (tid, l, v)))
                .collect()
        })
        .unwrap_or_default();
    let mut reserved_stub_names: FxHashSet<String> = FxHashSet::default();
    let record_if_stub = |name: &str, set: &mut FxHashSet<String>| {
        if name.starts_with("__wz_out_") || name.starts_with("__wz_epil_") {
            set.insert(name.to_owned());
        }
    };
    for f in &module.functions {
        record_if_stub(&f.name, &mut reserved_stub_names);
    }
    for e in &module.extern_funcs {
        record_if_stub(&e.name, &mut reserved_stub_names);
    }
    for a in &module.aliases {
        record_if_stub(&a.name, &mut reserved_stub_names);
    }
    for d in &module.data_objects {
        record_if_stub(&d.name, &mut reserved_stub_names);
    }
    let first_func_sym = map.func_syms.first().copied();
    let first_data_sym = map.data_syms.first().copied();
    let resolve_non_local_target = |sym: ObjSymbolId| -> Option<String> {
        let format_name = |raw: &str| -> Option<String> {
            if raw.is_empty() || raw.as_bytes().contains(&0) {
                return None;
            }
            Some(if let Some(v) = raw.strip_prefix('\x01') {
                v.to_owned()
            } else if obj_fmt == ObjectFormat::MachO {
                format!("_{raw}")
            } else {
                raw.to_owned()
            })
        };
        if let Some(base) = first_func_sym
            && sym.0 >= base
        {
            let idx = (sym.0 - base) as usize;
            if map.func_syms.get(idx).copied() == Some(sym.0) {
                return match module.func_index.get(idx).copied()? {
                    FuncEntry::Extern(ei) => {
                        format_name(&module.extern_funcs.get(ei as usize)?.name)
                    }
                    FuncEntry::Defined(fi) => {
                        let f = module.functions.get(fi as usize)?;
                        let (link, _) =
                            map_defined_linkage_visibility(f.meta.linkage, f.meta.visibility);
                        if link == ObjLinkage::Local {
                            return None;
                        }
                        format_name(&f.name)
                    }
                };
            }
        }
        if let Some(base) = first_data_sym
            && sym.0 >= base
        {
            let di = (sym.0 - base) as usize;
            if map.data_syms.get(di).copied() == Some(sym.0) {
                let d = module.data_objects.get(di)?;
                if let Some(&(target_did, alias_link, alias_vis)) = data_alias_links.get(&di)
                    && target_did.index() < module.data_objects.len()
                    && !map
                        .extern_data
                        .get(target_did.index())
                        .copied()
                        .unwrap_or(false)
                {
                    let (link, _) = map_defined_linkage_visibility(alias_link, alias_vis);
                    if link == ObjLinkage::Local {
                        return None;
                    }
                    return format_name(&d.name);
                }
                if map.extern_data.get(di).copied().unwrap_or(false) {
                    return format_name(&d.name);
                }
                let (link, _) = map_defined_linkage_visibility(d.linkage, d.visibility);
                if link == ObjLinkage::Local {
                    return None;
                }
                return format_name(&d.name);
            }
        }
        if let Some(&h_name) = helper_names.get(&sym.0) {
            return format_name(h_name);
        }
        None
    };

    outlined_functions
        .into_iter()
        .map(|of| {
            let is_out = of.name.starts_with("__wz_out_");
            let is_epil = of.name.starts_with("__wz_epil_");
            let is_cold_stub = is_out
                || (!matches!(opts.opt_level, OptLevel::Size | OptLevel::MinSize) && is_epil);
            let shared_name = if is_out || is_epil {
                let mut resolved: Vec<(u32, u32, i64, String)> =
                    Vec::with_capacity(of.relocs.len());
                let mut all_non_local = true;
                for r in &of.relocs {
                    if let Some(tname) = resolve_non_local_target(r.symbol) {
                        resolved.push((r.offset, r.kind as u32, r.addend, tname));
                    } else {
                        all_non_local = false;
                        break;
                    }
                }
                if all_non_local {
                    resolved.sort();
                    let framed_bl = wz_arm64::outline::is_framed_outlined_unwind(&of.unwind);
                    let mut h = blake3::Hasher::new();
                    h.update(b"WZ_ARM64_OUTLINE_STUB_V1");
                    h.update(&[u8::from(is_epil), u8::from(framed_bl)]);
                    h.update(&of.align.to_le_bytes());
                    h.update(&(of.bytes.len() as u64).to_le_bytes());
                    h.update(&of.bytes);
                    h.update(&(resolved.len() as u64).to_le_bytes());
                    for (off, kind, addend, tname) in &resolved {
                        h.update(&off.to_le_bytes());
                        h.update(&kind.to_le_bytes());
                        h.update(&addend.to_le_bytes());
                        h.update(&(tname.len() as u64).to_le_bytes());
                        h.update(tname.as_bytes());
                    }
                    let hex = h.finalize().to_hex();
                    let prefix = if is_epil { "__wz_epil_" } else { "__wz_out_" };
                    let cand = format!("{prefix}{}", &hex[..16]);
                    if reserved_stub_names.insert(cand.clone()) {
                        Some(cand)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let (name, linkage, visibility, comdat) = if let Some(cand) = shared_name {
                let comdat = (obj_fmt == ObjectFormat::Coff).then(|| cand.clone());
                (cand, ObjLinkage::Weak, ObjVisibility::Hidden, comdat)
            } else {
                (of.name, ObjLinkage::Local, ObjVisibility::Default, None)
            };
            ObjDefinedFunction {
                symbol: SymbolDecl {
                    id: ObjSymbolId(of.sym.0),
                    name,
                    linkage,
                    visibility,
                    kind: SymbolKind::Function,
                    weak_import: false,
                    verbatim_name: false,
                },
                bytes: of.bytes,
                align: of.align,
                relocs: of.relocs,
                unwind: Some(of.unwind),
                cold: is_cold_stub,
                address_significant: false,
                comdat,
                section_override: None,
                line_entries: Vec::new(),
                local_vars: Vec::new(),
            }
        })
        .collect()
}

fn cached_to_arm64_outline_meta(
    cached: Option<CachedOutlineMeta>,
    is_cold: bool,
) -> wz_arm64::outline::OutlineFuncMeta {
    let Some(m) = cached else {
        return wz_arm64::outline::OutlineFuncMeta::default();
    };
    wz_arm64::outline::OutlineFuncMeta {
        code_end: m.code_end,
        prolog_end: m.prolog_end,
        has_jump_table: m.has_jump_table,
        has_shrink_wrap: m.has_shrink_wrap,
        has_literal_pool: m.has_literal_pool,
        has_out_args: m.has_out_args,
        is_cold,
        non_code_ranges: m.non_code_ranges,
        pc_rel_targets: m.pc_rel_targets,
        shrink_wrap: m.shrink_wrap.map(|sw| wz_arm64::unwind::ShrinkWrapOffsets {
            slow_prolog_offset: sw.slow_prolog_offset,
            ret_bb_range: sw.ret_bb_range,
            slow_epilog_ranges: sw.slow_epilog_ranges,
        }),
    }
}

fn arm64_to_cached_outline_meta(meta: &wz_arm64::outline::OutlineFuncMeta) -> CachedOutlineMeta {
    CachedOutlineMeta {
        code_end: meta.code_end,
        prolog_end: meta.prolog_end,
        has_jump_table: meta.has_jump_table,
        has_shrink_wrap: meta.has_shrink_wrap,
        has_literal_pool: meta.has_literal_pool,
        has_out_args: meta.has_out_args,
        is_cold: meta.is_cold,
        non_code_ranges: meta.non_code_ranges.clone(),
        pc_rel_targets: meta.pc_rel_targets.clone(),
        shrink_wrap: meta.shrink_wrap.as_ref().map(|sw| CachedShrinkWrapOffsets {
            slow_prolog_offset: sw.slow_prolog_offset,
            ret_bb_range: sw.ret_bb_range,
            slow_epilog_ranges: sw.slow_epilog_ranges.clone(),
        }),
    }
}

impl WzMonoBodyHook<'_> {
    fn lookup_arm64_with_meta(
        &self,
        sym_ctx: &wz_arm64::MonoSymContext<'_>,
        func: &wz_ir::Function,
    ) -> wz_arm64::MonoLookup<(wz_arm64::CompiledFunction, wz_arm64::outline::OutlineFuncMeta)> {
        let Some(canon) = self.canonicalize_arm64(sym_ctx, func) else {
            self.local_skips.fetch_add(1, AtomicOrdering::Relaxed);
            GLOBAL_MONO_STATS.skips.fetch_add(1, AtomicOrdering::Relaxed);
            return wz_arm64::MonoLookup::Miss(None);
        };
        let Some(body) = mono_cache::lookup_mono_body(self.cache, &canon.cache_key) else {
            self.record_lookup(func.insts.len(), false);
            return wz_arm64::MonoLookup::Miss(Some(Box::new(canon)));
        };
        if !body.funclets.is_empty() {
            return wz_arm64::MonoLookup::Miss(Some(Box::new(canon)));
        }

        let resolve =
            |t: &RelocTarget| Self::resolve_target_arm64(t, sym_ctx, func.id, &canon.bindings);

        let mut relocs = Vec::with_capacity(body.relocs.len());
        for r in &body.relocs {
            let Some(symbol) = resolve(&r.target) else {
                return wz_arm64::MonoLookup::Miss(Some(Box::new(canon)));
            };
            relocs.push(ObjRelocation {
                offset: r.offset,
                symbol,
                kind: wire_to_reloc_kind(r.kind),
                addend: r.addend,
            });
        }
        let Some(unwind) = Self::rebuild_unwind(&body.unwind, &resolve) else {
            return wz_arm64::MonoLookup::Miss(Some(Box::new(canon)));
        };

        let mut inst_offsets = Vec::with_capacity(body.inst_offsets.len());
        if sym_ctx.emit_debug {
            for &(canon_idx, byte_off) in &body.inst_offsets {
                let Some(&raw_iid) = canon.canon_inst_ids.get(canon_idx as usize) else {
                    return wz_arm64::MonoLookup::Miss(Some(Box::new(canon)));
                };
                inst_offsets.push((raw_iid, byte_off));
            }
        }

        let outline_meta = cached_to_arm64_outline_meta(body.outline_meta, func.meta.cold);
        self.record_lookup(func.insts.len(), true);
        wz_arm64::MonoLookup::Hit((
            wz_arm64::CompiledFunction {
                func: func.id,
                bytes: body.code_bytes,
                relocs,
                align: body.align,
                unwind,
                inst_offsets,
            },
            outline_meta,
        ))
    }

    fn store_arm64_with_meta(
        &self,
        sym_ctx: &wz_arm64::MonoSymContext<'_>,
        func: &wz_ir::Function,
        compiled: &wz_arm64::CompiledFunction,
        outline_meta: Option<&wz_arm64::outline::OutlineFuncMeta>,
        miss_token: Box<dyn std::any::Any>,
    ) {
        let Ok(canon) = miss_token.downcast::<mono_cache::CanonicalFunction>() else {
            return;
        };
        let Some(&self_sym) = sym_ctx.func_syms.get(func.id.index()) else {
            return;
        };

        let empty_funclets: FxHashMap<u32, u32> = FxHashMap::default();
        let mut ext_sym_to_ord: FxHashMap<u32, u32> = FxHashMap::default();
        for (ord, b) in canon.bindings.iter().enumerate() {
            let sym_opt = match b.kind {
                ConcreteSymbolKind::Func(fid) if fid == func.id => None,
                ConcreteSymbolKind::Func(fid) => sym_ctx.func_syms.get(fid.index()),
                ConcreteSymbolKind::Data(did) => sym_ctx.data_syms.get(did.index()),
            };
            if let Some(s) = sym_opt {
                ext_sym_to_ord.entry(s.0).or_insert(ord as u32);
            }
        }
        let mut helper_sym_to_name: FxHashMap<u32, &'static str> = FxHashMap::default();
        for h in sym_ctx.helpers {
            helper_sym_to_name.entry(h.sym.0).or_insert(h.name);
        }
        if let Some(copy_sym) = sym_ctx.copy_dyn_32_sym {
            helper_sym_to_name
                .entry(copy_sym.0)
                .or_insert("__wz_copy_dyn_32");
        }

        let classify_parent = |sym: ObjSymbolId| {
            Self::classify_sym(
                sym,
                wz_x86_64::SymRef(self_sym.0),
                false,
                &empty_funclets,
                &ext_sym_to_ord,
                &helper_sym_to_name,
            )
        };

        let mut relocs = Vec::with_capacity(compiled.relocs.len());
        for r in &compiled.relocs {
            let Some(target) = classify_parent(r.symbol) else {
                return;
            };
            relocs.push(RelocTemplate {
                offset: r.offset,
                kind: reloc_kind_to_wire(r.kind),
                target,
                addend: r.addend,
            });
        }
        let Some(unwind) = Self::extract_unwind(&compiled.unwind, &classify_parent) else {
            return;
        };

        let mut inst_offsets = Vec::new();
        if sym_ctx.emit_debug {
            let mut raw_to_canon: FxHashMap<u32, u32> = FxHashMap::default();
            for (cidx, &raw) in canon.canon_inst_ids.iter().enumerate() {
                raw_to_canon.insert(raw, cidx as u32);
            }
            inst_offsets.reserve(compiled.inst_offsets.len());
            for &(raw_iid, byte_off) in &compiled.inst_offsets {
                let Some(&cidx) = raw_to_canon.get(&raw_iid) else {
                    return;
                };
                inst_offsets.push((cidx, byte_off));
            }
        }

        let body = CachedMachineBody {
            code_bytes: compiled.bytes.clone(),
            align: compiled.align,
            relocs,
            unwind,
            funclets: Vec::new(),
            inst_offsets,
            outline_meta: outline_meta.map(arm64_to_cached_outline_meta),
        };
        if mono_cache::store_mono_body(self.cache, &canon.cache_key, &body).is_ok() {
            self.local_stores.fetch_add(1, AtomicOrdering::Relaxed);
            GLOBAL_MONO_STATS.stores.fetch_add(1, AtomicOrdering::Relaxed);
        }
    }
}

impl wz_arm64::MonoBodyHook for WzMonoBodyHook<'_> {
    fn lookup(
        &self,
        sym_ctx: &wz_arm64::MonoSymContext<'_>,
        func: &wz_ir::Function,
    ) -> wz_arm64::MonoLookup<wz_arm64::CompiledFunction> {
        match self.lookup_arm64_with_meta(sym_ctx, func) {
            wz_arm64::MonoLookup::Hit((cf, _)) => wz_arm64::MonoLookup::Hit(cf),
            wz_arm64::MonoLookup::Miss(tok) => wz_arm64::MonoLookup::Miss(tok),
        }
    }

    fn store(
        &self,
        sym_ctx: &wz_arm64::MonoSymContext<'_>,
        func: &wz_ir::Function,
        compiled: &wz_arm64::CompiledFunction,
        miss_token: Box<dyn std::any::Any>,
    ) {
        self.store_arm64_with_meta(sym_ctx, func, compiled, None, miss_token);
    }

    fn lookup_with_meta(
        &self,
        sym_ctx: &wz_arm64::MonoSymContext<'_>,
        func: &wz_ir::Function,
    ) -> wz_arm64::MonoLookup<(wz_arm64::CompiledFunction, wz_arm64::outline::OutlineFuncMeta)> {
        self.lookup_arm64_with_meta(sym_ctx, func)
    }

    fn store_with_meta(
        &self,
        sym_ctx: &wz_arm64::MonoSymContext<'_>,
        func: &wz_ir::Function,
        compiled: &wz_arm64::CompiledFunction,
        outline_meta: &wz_arm64::outline::OutlineFuncMeta,
        miss_token: Box<dyn std::any::Any>,
    ) {
        self.store_arm64_with_meta(sym_ctx, func, compiled, Some(outline_meta), miss_token);
    }
}

#[cfg(test)]
#[path = "b4_emit_tests.rs"]
mod b4_emit_tests;

