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
    CachedMsvcSehFuncInfo, CachedMsvcTryBlockMapEntry, CachedMsvcUnwindMapEntry, CachedUnwind,
    CachedWin64UnwindCode, CachedWin64UnwindOp, ConcreteSymbolKind, DebugInfoMode,
    MonoCacheContext, RelocTarget, RelocTemplate, WFC6_NS_MONO_BODY, WireRelocKind,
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

/// [`wz_x86_64::compile_module`]. Anything the backend does not implement yet
/// fails closed with `wz-x86_64: unsupported <op> (planned)`.
#[derive(Debug, Default, Clone, Copy)]
pub struct X86_64Emitter;

impl X86_64Emitter {
    /// Whether `target` is supported (`x86_64` Windows MSVC/GNU/`gnullvm`, Linux ELF64, or Intel macOS Mach-O).
    pub fn supports(target: &TargetSpec) -> bool {
        target.arch == Arch::X86_64
            && (matches!(target.os, Os::Linux | Os::MacOs)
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
        _extern_nounwind: Option<&FxHashSet<String>>,
    ) -> Result<(ObjectModule, Option<f64>, usize), String> {
        if !Self::supports(target) {
            return Err(format!(
                "wz-x86_64: unsupported target `{target}` (planned); supported: \
                 x86_64-pc-windows-msvc/gnu/gnullvm, x86_64-unknown-linux-gnu/musl, x86_64-apple-darwin"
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
        let inst_loc_index =
            active_debug.map(|dbg| ModuleInstLocIndex::build(dbg, module.func_index.len()));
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
            .map(|(info, cache)| WzMonoBodyHook {
                cache,
                info,
                target: *target,
                opt_level: opts.opt_level,
                min_insts: mono_cache_min_insts(opts.opt_level),
                arm64_nounwind_by_fid: None,
                local_hits: AtomicU64::new(0),
                local_misses: AtomicU64::new(0),
                local_stores: AtomicU64::new(0),
                local_skips: AtomicU64::new(0),
            });
        let gen_code = |map: &ObjectSymbolMap| -> Result<MachineModuleCode, String> {
            let func_syms: Vec<wz_x86_64::SymRef> = map
                .func_syms
                .iter()
                .map(|&s| wz_x86_64::SymRef(s))
                .collect();
            let data_syms: Vec<wz_x86_64::SymRef> = map
                .data_syms
                .iter()
                .map(|&s| wz_x86_64::SymRef(s))
                .collect();
            // Keep `patchable_min_prefix = 5` at `-O0` on x86_64 because `wz-x86_64`
            // currently keys `RegallocOptions::fast_o0` off `patchable_min_prefix > 0`.
            let _ = patchable_o0;
            let ctx = wz_x86_64::ModuleCtx {
                func_syms: &func_syms,
                data_syms: &data_syms,
                extern_data: &map.extern_data,
                first_free_sym: map.first_free_sym,
                pic: opts.pic,
                emit_debug: active_debug.is_some(),
                verify_regalloc: cfg!(debug_assertions),
                patchable_min_prefix: if opts.opt_level == OptLevel::None {
                    5
                } else {
                    0
                },
            };
            let hook_ref = mono_hook
                .as_ref()
                .map(|h| h as &dyn wz_x86_64::MonoBodyHook);
            let dllimport_func_syms: FxHashMap<FuncId, wz_x86_64::SymRef> = map
                .dllimport_imp_func_syms
                .iter()
                .map(|(&fid, &sym)| (fid, wz_x86_64::SymRef(sym)))
                .collect();
            let dllimport_data_syms: FxHashMap<DataId, wz_x86_64::SymRef> = map
                .dllimport_imp_data_syms
                .iter()
                .map(|(&did, &sym)| (did, wz_x86_64::SymRef(sym)))
                .collect();
            let dllimport = if dllimport_func_syms.is_empty() && dllimport_data_syms.is_empty() {
                None
            } else {
                Some(wz_x86_64::DllImportMap {
                    func_imp_syms: &dllimport_func_syms,
                    data_imp_syms: &dllimport_data_syms,
                })
            };
            let compiled = wz_x86_64::compile_module_with_mono_cache_threads_and_dllimport(
                module, &ctx, hook_ref, threads, dllimport,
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
            let extra_functions = compiled
                .funclets
                .into_iter()
                .map(|f| ObjDefinedFunction {
                    symbol: SymbolDecl {
                        id: ObjSymbolId(f.sym.0),
                        name: f.name,
                        linkage: ObjLinkage::Local,
                        visibility: ObjVisibility::Default,
                        kind: SymbolKind::Function,
                        weak_import: false,
                        verbatim_name: false,
                    },
                    bytes: f.bytes,
                    align: f.align,
                    relocs: f.relocs,
                    unwind: Some(f.unwind),
                    cold: false,
                    address_significant: false,
                    comdat: None,
                    section_override: f.section_override,
                    line_entries: Vec::new(),
                    local_vars: Vec::new(),
                })
                .collect();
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
                    unwind: gf.unwind,
                    cold: false,
                    address_significant: true,
                    comdat: gf.comdat,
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
            let mut global_asm_retained = Vec::new();
            let mut global_asm_data = compiled.const_pools;
            for gd in compiled.global_asm_data {
                let sym_id = ObjSymbolId(gd.sym.0);
                if gd.retained {
                    global_asm_retained.push(sym_id);
                }
                let address_significant = !gd.bytes.is_empty() || gd.zero_fill_len > 0;
                let kind = if matches!(gd.section, SectionKind::TlsData | SectionKind::TlsBss) {
                    SymbolKind::Tls
                } else {
                    SymbolKind::Data
                };
                global_asm_data.push(ObjDataObject {
                    symbol: SymbolDecl {
                        id: sym_id,
                        name: gd.name,
                        linkage: gd.linkage,
                        visibility: gd.visibility,
                        kind,
                        weak_import: false,
                        verbatim_name: true,
                    },
                    section: gd.section,
                    bytes: gd.bytes,
                    zero_fill_len: gd.zero_fill_len,
                    align: gd.align,
                    relocs: gd.relocs,
                    address_significant,
                    comdat: gd.comdat,
                    section_override: gd.section_override,
                });
            }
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
                "  stage:x86_64_codegen   {:8.3} ms {:6} runs  unchanged:    0.000 ms      0 runs",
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


impl CodegenEmitter for X86_64Emitter {
    fn name(&self) -> &'static str {
        "wz-x86_64"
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
                "  stage:x86_64_codegen   {:8.3} ms {:6} runs  unchanged:    0.000 ms      0 runs",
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

// ---------------------------------------------------------------------------
