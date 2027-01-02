//! Clean-room Wide-SIMD x86-64 & Windows MSVC SEH backend (`wz-x86_64`).
//!
//! Implements `v2/docs/specs/07-wz-x86_64.md`:
//! - Complete Legacy/REX/VEX2/VEX3/EVEX (AVX-512) encoder & assembler ([`enc`])
//! - Native wide SIMD (`V128`/`V256`/`V512`), 8-tier constant shuffle planner,
//!   and `CPUID`/`OSXSAVE`/`XGETBV` (`XCR0`) verification ([`simd`])
//! - Win64 & SysV64 register environments and ABIs ([`regs`], [`abi`])
//! - Machine CFG & `wz-regalloc` `VCode` representation ([`cfg`], [`vcode`])
//! - Clean-room instruction selection ([`isel`]), stack frame layout ([`frame`]),
//!   unwind metadata ([`unwind`]), and binary emission ([`emit`])

pub mod abi;
pub mod cfg;
pub mod emit;
pub mod enc;
pub mod frame;
pub mod global_asm;
pub mod isel;
pub mod regs;
pub mod seh;
pub mod simd;
pub mod unwind;
pub mod vcode;
#[path = "isel/vcode_hoist.rs"]
pub(crate) mod vcode_hoist;
pub mod vec_legalize;

use core::cmp::Reverse;
use core::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};

use rustc_hash::FxHashMap;
use wz_ir::{DataId, FuncId, Module};
use wz_obj::{
    DataObject, Linkage as ObjLinkage, ObjSymbolId, Relocation, SectionKind, SymbolDecl,
    SymbolKind, UnwindRecord, Visibility as ObjVisibility,
};
use wz_regalloc::{AllocOutput, RegClass, RegallocOptions};
use wz_target::{Arch, ObjectFormat, Os};

use crate::abi::AbiKind;
use crate::emit::{EmitConfig, emit_function_detailed};
use crate::enc::asm::{ConstantPoolEntry, ExternalConstPoolFixup, translate_const_pool_reloc};
pub use crate::enc::SymRef;
pub use crate::global_asm::{GlobalAsmData, GlobalAsmExtern, GlobalAsmFunction, GlobalAsmOutput};
use crate::frame::FrameLayout;
use crate::isel::{ModuleInfo, lower_function};

/// A code generation failure (fail-closed: never a silent miscompile).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodegenError {
    /// Function being compiled, if known.
    pub function: Option<String>,
    /// Diagnostic.
    pub message: String,
}

impl CodegenError {
    pub(crate) fn new(message: String) -> Self {
        Self {
            function: None,
            message,
        }
    }

    pub(crate) fn unsupported(what: &str) -> Self {
        Self::new(format!("wz-x86_64: unsupported {what} (planned)"))
    }

    pub(crate) fn in_function(mut self, name: &str) -> Self {
        if self.function.is_none() {
            self.function = Some(name.to_owned());
        }
        self
    }
}

impl fmt::Display for CodegenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.function {
            Some(name) => write!(f, "{} (in function `{name}`)", self.message),
            None => f.write_str(&self.message),
        }
    }
}

impl std::error::Error for CodegenError {}

impl From<enc::EncodeError> for CodegenError {
    fn from(e: enc::EncodeError) -> Self {
        Self::new(e.to_string())
    }
}

impl From<abi::AbiError> for CodegenError {
    fn from(e: abi::AbiError) -> Self {
        Self::new(e.to_string())
    }
}

impl From<cfg::CfgError> for CodegenError {
    fn from(e: cfg::CfgError) -> Self {
        Self::new(e.to_string())
    }
}

/// Module-level inputs passed to [`compile_module`].
#[derive(Clone, Debug)]
pub struct ModuleCtx<'a> {
    /// Object symbol of each `FuncId` (indexed by `FuncId::index`).
    pub func_syms: &'a [SymRef],
    /// Object symbol of each `DataId` (indexed by `DataId::index`).
    pub data_syms: &'a [SymRef],
    /// `true` for data objects that are external declarations (`extern static`).
    pub extern_data: &'a [bool],
    /// First object symbol id free for runtime helpers (`__chkstk`, `memcpy`, ...).
    pub first_free_sym: u32,
    /// Position-independent code mode.
    pub pic: bool,
    /// Debug info requested.
    pub emit_debug: bool,
    /// Force `wz-regalloc` verifier even in release builds.
    pub verify_regalloc: bool,
    /// Minimum patchable prologue prefix (`0` = disabled, `5` = standard, `14` = wide mode).
    pub patchable_min_prefix: usize,
}

/// Optional PE/COFF `dllimport` IAT symbol mappings (`FuncId`/`DataId` -> `__imp_<name>` [`SymRef`]).
#[derive(Copy, Clone, Debug)]
pub struct DllImportMap<'a> {
    pub func_imp_syms: &'a FxHashMap<FuncId, SymRef>,
    pub data_imp_syms: &'a FxHashMap<DataId, SymRef>,
}

/// Machine code of one defined function.
#[derive(Clone, Debug)]
pub struct CompiledFunction {
    pub func: FuncId,
    pub bytes: Vec<u8>,
    pub relocs: Vec<Relocation>,
    pub align: u32,
    pub unwind: UnwindRecord,
    /// Resolved `(wz_ir::InstId::raw(), byte_offset)` pairs when `ModuleCtx::emit_debug` is true.
    pub inst_offsets: Vec<(u32, u32)>,
}

/// Machine code of one backend-outlined funclet (e.g., Windows MSVC SEH `?dtor$N` / `?catch$N`).
#[derive(Clone, Debug)]
pub struct CompiledFunclet {
    pub sym: SymRef,
    pub name: String,
    pub bytes: Vec<u8>,
    pub relocs: Vec<Relocation>,
    pub align: u32,
    pub unwind: UnwindRecord,
    pub section_override: Option<String>,
}

/// An undefined runtime helper symbol introduced by the backend (`__chkstk`, `memcpy`, ...).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HelperExtern {
    pub sym: SymRef,
    pub name: String,
}

/// Result of [`compile_module`].
#[derive(Clone, Debug)]
pub struct CompiledModule {
    pub functions: Vec<CompiledFunction>,
    pub funclets: Vec<CompiledFunclet>,
    pub helper_externs: Vec<HelperExtern>,
    /// Deduplicated module-level constant pools separated out of `.text` into
    /// `SectionKind::{Literal4, Literal8, Literal16, Rodata}` (`Linkage::Local`,
    /// `address_significant: false`).
    pub const_pools: Vec<DataObject>,
    /// Functions assembled from module-level `global_asm!` blocks.
    pub global_asm_functions: Vec<GlobalAsmFunction>,
    /// Interior function entry points (e.g. Mach-O `.alt_entry` / labels inside `.cfi_startproc`).
    pub global_asm_function_aliases: Vec<wz_asm::driver::GlobalAsmFunctionAlias>,
    /// Static data objects and zero-byte section anchors assembled from `global_asm!` blocks.
    pub global_asm_data: Vec<GlobalAsmData>,
    /// Additional external symbols referenced solely by `global_asm!` (`verbatim_name: true`).
    pub global_asm_externs: Vec<GlobalAsmExtern>,
    /// Existing IR symbol IDs marked `.weak`/`.weak_reference` by `global_asm!`.
    pub global_asm_weak_externs: Vec<SymRef>,
}

struct CompiledOne {
    cf: CompiledFunction,
    const_pool: Vec<ConstantPoolEntry>,
    const_pool_fixups: Vec<ExternalConstPoolFixup>,
}

/// Read-only symbol and compilation metadata passed to [`MonoBodyHook`] per function.
pub struct MonoSymContext<'a> {
    pub module: &'a Module,
    pub func_syms: &'a [SymRef],
    pub data_syms: &'a [SymRef],
    pub extern_data: &'a [bool],
    pub helpers: &'a [crate::isel::HelperEntry],
    pub pic: bool,
    pub emit_debug: bool,
    pub patchable_min_prefix: usize,
}

/// Outcome of [`MonoBodyHook::lookup`]: either a cache hit or an optional opaque miss token
/// carrying precomputed canonicalization state into [`MonoBodyHook::store`].
pub enum MonoLookup<T> {
    Hit(T),
    Miss(Option<Box<dyn std::any::Any>>),
}

/// Optional per-function post-optimization machine-code body cache hook.
///
/// Implemented by `wz-mir` on top of `wz_opt::passes::mono_cache` and
/// `wz_runtime::ContentCache`. When `None` is passed to
/// [`compile_module_with_mono_cache_and_threads`], zero canonicalization or cache overhead
/// is incurred.
pub trait MonoBodyHook: Sync {
    /// Attempts to retrieve and rebind a cached `(CompiledFunction, Vec<CompiledFunclet>)` for
    /// `func`, allocating fresh backend `SymRef`s for outlined funclets through `alloc_sym`.
    fn lookup(
        &self,
        ctx: &MonoSymContext<'_>,
        func: &wz_ir::Function,
        alloc_sym: &mut dyn FnMut() -> SymRef,
    ) -> MonoLookup<(CompiledFunction, Vec<CompiledFunclet>)>;

    /// Extracts and stores a freshly compiled `(CompiledFunction, Vec<CompiledFunclet>)` template
    /// for `func` using the opaque token returned by [`Self::lookup`] on miss.
    fn store(
        &self,
        ctx: &MonoSymContext<'_>,
        func: &wz_ir::Function,
        compiled: &CompiledFunction,
        funclets: &[CompiledFunclet],
        miss_token: Box<dyn std::any::Any>,
    );
}

/// Compiles every defined function of `module` to x86-64 machine code on a single thread.
pub fn compile_module(module: &Module, ctx: &ModuleCtx<'_>) -> Result<CompiledModule, CodegenError> {
    compile_module_with_mono_cache_and_threads(module, ctx, None, 1)
}

/// Compiles every defined function of `module` to x86-64 machine code using up to `threads`
/// worker threads while guaranteeing bit-identical output regardless of thread count.
pub fn compile_module_with_threads(
    module: &Module,
    ctx: &ModuleCtx<'_>,
    threads: usize,
) -> Result<CompiledModule, CodegenError> {
    compile_module_with_mono_cache_and_threads(module, ctx, None, threads)
}

/// Compiles every defined function of `module` to x86-64 machine code with an optional
/// per-function post-optimization [`MonoBodyHook`].
pub fn compile_module_with_mono_cache(
    module: &Module,
    ctx: &ModuleCtx<'_>,
    mono_cache: Option<&dyn MonoBodyHook>,
) -> Result<CompiledModule, CodegenError> {
    compile_module_with_mono_cache_and_threads(module, ctx, mono_cache, 1)
}

/// Compiles every defined function of `module` to x86-64 machine code with an optional
/// per-function post-optimization [`MonoBodyHook`] using up to `threads` worker threads.
pub fn compile_module_with_mono_cache_and_threads(
    module: &Module,
    ctx: &ModuleCtx<'_>,
    mono_cache: Option<&dyn MonoBodyHook>,
    threads: usize,
) -> Result<CompiledModule, CodegenError> {
    compile_module_with_mono_cache_threads_and_dllimport(module, ctx, mono_cache, threads, None)
}

/// Compiles every defined function of `module` to x86-64 machine code with an optional
/// per-function post-optimization [`MonoBodyHook`], up to `threads` worker threads, and
/// optional PE/COFF `dllimport` `__imp_<name>` IAT symbol mappings.
pub fn compile_module_with_mono_cache_threads_and_dllimport(
    module: &Module,
    ctx: &ModuleCtx<'_>,
    mono_cache: Option<&dyn MonoBodyHook>,
    threads: usize,
    dllimport: Option<DllImportMap<'_>>,
) -> Result<CompiledModule, CodegenError> {
    if module.target.arch != Arch::X86_64
        || !matches!(module.target.os, Os::Windows | Os::Linux | Os::MacOs)
    {
        return Err(CodegenError::unsupported(&format!(
            "target `{}` (expected x86_64 Windows/Linux/macOS)",
            module.target
        )));
    }
    if ctx.func_syms.len() < module.func_index.len()
        || ctx.data_syms.len() < module.data_objects.len()
    {
        return Err(CodegenError::new(
            "wz-x86_64: symbol tables shorter than the module".into(),
        ));
    }
    let has_coff_dllimport = module.target.object_format() == ObjectFormat::Coff
        && dllimport.is_some_and(|d| !d.func_imp_syms.is_empty() || !d.data_imp_syms.is_empty());
    // Skip `mono_cache` when COFF `dllimport` IAT symbols are active so cached non-`dllimport`
    // machine bodies can never be substituted for IAT-indirected callers.
    let mono_cache = if has_coff_dllimport { None } else { mono_cache };

    let mut mi = ModuleInfo::new(
        module,
        ctx.func_syms.to_vec(),
        ctx.data_syms.to_vec(),
        ctx.extern_data.to_vec(),
        ctx.first_free_sym,
    )
    .with_pic(ctx.pic);
    if let Some(di) = dllimport {
        mi = mi.with_dllimport(di.func_imp_syms.clone(), di.data_imp_syms.clone());
    }
    let fn_count = module.functions.len();
    let mut compiled_ones: Vec<CompiledOne> = Vec::with_capacity(fn_count);
    let mut funclets = Vec::new();
    let external_const_pool = mono_cache.is_none();
    let ra_opts = RegallocOptions {
        fast_path: true,
        fast_o0: ctx.patchable_min_prefix > 0,
        verify: ctx.verify_regalloc,
        validate_input: ctx.verify_regalloc,
    };

    // Partition Win64 MSVC SEH functions (which mutate `mi` via `mi.alloc_sym()` and
    // append funclets in deterministic function order) from independent non-SEH functions.
    let mut seh_indices = Vec::new();
    let mut non_seh_indices = Vec::new();
    let mut total_non_seh_insts = 0usize;
    for (fi, f) in module.functions.iter().enumerate() {
        if !is_x86_64_v3_probe(f) && seh::uses_msvc_seh(&mi, f) {
            seh_indices.push(fi);
        } else {
            total_non_seh_insts += f.insts.len();
            non_seh_indices.push(fi);
        }
    }

    let use_parallel =
        threads > 1 && non_seh_indices.len() >= 16 && total_non_seh_insts >= 1024;

    if !use_parallel {
        let mut alloc = AllocOutput::default();
        for f in &module.functions {
            if is_x86_64_v3_probe(f) {
                let cf = compile_x86_64_v3_probe(f.id, module.target.object_format())
                    .map_err(|e| e.in_function(&f.name))?;
                compiled_ones.push(CompiledOne {
                    cf,
                    const_pool: Vec::new(),
                    const_pool_fixups: Vec::new(),
                });
                continue;
            }
            let mut legalized: Option<wz_ir::Function> = None;
            if let wz_target::CpuFeatures::X86_64(feats) = f.meta.target_features
                && vec_legalize::needs_legalization(f, feats)
            {
                let mut owned = f.clone();
                vec_legalize::legalize_wide_vectors(&mut owned, feats)
                    .map_err(|e| e.in_function(&f.name))?;
                legalized = Some(owned);
            }
            let eff_f = legalized.as_ref().unwrap_or(f);
            let miss_token = if let Some(hook) = mono_cache {
                let base_sym = mi.peek_next_sym();
                let mut allocated = 0u32;
                let res = {
                    let sym_ctx = MonoSymContext {
                        module,
                        func_syms: &mi.func_syms,
                        data_syms: &mi.data_syms,
                        extern_data: &mi.extern_data,
                        helpers: mi.helpers(),
                        pic: ctx.pic,
                        emit_debug: ctx.emit_debug,
                        patchable_min_prefix: ctx.patchable_min_prefix,
                    };
                    let mut alloc_sym = || {
                        let sym = SymRef(base_sym + allocated);
                        allocated = allocated.saturating_add(1);
                        sym
                    };
                    hook.lookup(&sym_ctx, eff_f, &mut alloc_sym)
                };
                match res {
                    MonoLookup::Hit((mut cf, mut fls)) => {
                        mi.advance_next_sym(allocated);
                        cf.func = eff_f.id;
                        compiled_ones.push(CompiledOne {
                            cf,
                            const_pool: Vec::new(),
                            const_pool_fixups: Vec::new(),
                        });
                        funclets.append(&mut fls);
                        continue;
                    }
                    MonoLookup::Miss(tok) => tok,
                }
            } else {
                None
            };
            if seh::uses_msvc_seh(&mi, eff_f) {
                let (cf, mut fls) =
                    seh::compile_seh_function(&mut mi, eff_f, ctx, &ra_opts, &mut alloc)
                        .map_err(|e| e.in_function(&f.name))?;
                if let (Some(hook), Some(tok)) = (mono_cache, miss_token) {
                    let sym_ctx = MonoSymContext {
                        module,
                        func_syms: &mi.func_syms,
                        data_syms: &mi.data_syms,
                        extern_data: &mi.extern_data,
                        helpers: mi.helpers(),
                        pic: ctx.pic,
                        emit_debug: ctx.emit_debug,
                        patchable_min_prefix: ctx.patchable_min_prefix,
                    };
                    hook.store(&sym_ctx, eff_f, &cf, &fls, tok);
                }
                compiled_ones.push(CompiledOne {
                    cf,
                    const_pool: Vec::new(),
                    const_pool_fixups: Vec::new(),
                });
                funclets.append(&mut fls);
            } else {
                let one = compile_one(&mi, eff_f, ctx, &ra_opts, &mut alloc, external_const_pool)
                    .map_err(|e| e.in_function(&f.name))?;
                if let (Some(hook), Some(tok)) = (mono_cache, miss_token) {
                    let sym_ctx = MonoSymContext {
                        module,
                        func_syms: &mi.func_syms,
                        data_syms: &mi.data_syms,
                        extern_data: &mi.extern_data,
                        helpers: mi.helpers(),
                        pic: ctx.pic,
                        emit_debug: ctx.emit_debug,
                        patchable_min_prefix: ctx.patchable_min_prefix,
                    };
                    hook.store(&sym_ctx, eff_f, &one.cf, &[], tok);
                }
                compiled_ones.push(one);
            }
        }
    } else {
        let mut ordered: Vec<Option<Result<CompiledOne, CodegenError>>> =
            (0..fn_count).map(|_| None).collect();

        // 1. Compile all Win64 SEH functions sequentially on the calling thread first so
        //    `mi.alloc_sym()` numbering and `funclets` ordering are 100% identical to 1-thread.
        if !seh_indices.is_empty() {
            let mut alloc = AllocOutput::default();
            for &fi in &seh_indices {
                let f = &module.functions[fi];
                let res = (|| -> Result<CompiledOne, CodegenError> {
                    let mut legalized: Option<wz_ir::Function> = None;
                    if let wz_target::CpuFeatures::X86_64(feats) = f.meta.target_features
                        && vec_legalize::needs_legalization(f, feats)
                    {
                        let mut owned = f.clone();
                        vec_legalize::legalize_wide_vectors(&mut owned, feats)?;
                        legalized = Some(owned);
                    }
                    let eff_f = legalized.as_ref().unwrap_or(f);
                    let miss_token = if let Some(hook) = mono_cache {
                        let base_sym = mi.peek_next_sym();
                        let mut allocated = 0u32;
                        let res = {
                            let sym_ctx = MonoSymContext {
                                module,
                                func_syms: &mi.func_syms,
                                data_syms: &mi.data_syms,
                                extern_data: &mi.extern_data,
                                helpers: mi.helpers(),
                                pic: ctx.pic,
                                emit_debug: ctx.emit_debug,
                                patchable_min_prefix: ctx.patchable_min_prefix,
                            };
                            let mut alloc_sym = || {
                                let sym = SymRef(base_sym + allocated);
                                allocated = allocated.saturating_add(1);
                                sym
                            };
                            hook.lookup(&sym_ctx, eff_f, &mut alloc_sym)
                        };
                        match res {
                            MonoLookup::Hit((mut cf, mut fls)) => {
                                mi.advance_next_sym(allocated);
                                cf.func = eff_f.id;
                                funclets.append(&mut fls);
                                return Ok(CompiledOne {
                                    cf,
                                    const_pool: Vec::new(),
                                    const_pool_fixups: Vec::new(),
                                });
                            }
                            MonoLookup::Miss(tok) => tok,
                        }
                    } else {
                        None
                    };
                    let (cf, mut fls) =
                        seh::compile_seh_function(&mut mi, eff_f, ctx, &ra_opts, &mut alloc)?;
                    if let (Some(hook), Some(tok)) = (mono_cache, miss_token) {
                        let sym_ctx = MonoSymContext {
                            module,
                            func_syms: &mi.func_syms,
                            data_syms: &mi.data_syms,
                            extern_data: &mi.extern_data,
                            helpers: mi.helpers(),
                            pic: ctx.pic,
                            emit_debug: ctx.emit_debug,
                            patchable_min_prefix: ctx.patchable_min_prefix,
                        };
                        hook.store(&sym_ctx, eff_f, &cf, &fls, tok);
                    }
                    funclets.append(&mut fls);
                    Ok(CompiledOne {
                        cf,
                        const_pool: Vec::new(),
                        const_pool_fixups: Vec::new(),
                    })
                })()
                .map_err(|e| e.in_function(&f.name));
                ordered[fi] = Some(res);
            }
        }

        // 2. Compile all non-SEH functions in parallel with immutable `&mi` and LPT scheduling.
        non_seh_indices.sort_by_key(|&fi| (Reverse(module.functions[fi].insts.len()), fi));
        let workers = threads.min(non_seh_indices.len() / 4).max(1);
        let next_idx = AtomicUsize::new(0);

        let mi_ref = &mi;
        let ra_opts_ref = &ra_opts;
        let work_ref = &non_seh_indices;
        let next_ref = &next_idx;

        let worker_batches: Vec<Vec<(usize, Result<CompiledOne, CodegenError>)>> =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers.saturating_sub(1));
                for _ in 0..workers.saturating_sub(1) {
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::new();
                        let mut alloc = AllocOutput::default();
                        loop {
                            let pos = next_ref.fetch_add(1, Ordering::Relaxed);
                            if pos >= work_ref.len() {
                                break;
                            }
                            let fi = work_ref[pos];
                            let f = &module.functions[fi];
                            let res = compile_non_seh_one(
                                mi_ref,
                                f,
                                ctx,
                                ra_opts_ref,
                                &mut alloc,
                                mono_cache,
                                external_const_pool,
                            )
                            .map_err(|e| e.in_function(&f.name));
                            local.push((fi, res));
                        }
                        local
                    }));
                }

                let mut local = Vec::new();
                let mut alloc = AllocOutput::default();
                loop {
                    let pos = next_ref.fetch_add(1, Ordering::Relaxed);
                    if pos >= work_ref.len() {
                        break;
                    }
                    let fi = work_ref[pos];
                    let f = &module.functions[fi];
                    let res = compile_non_seh_one(
                        mi_ref,
                        f,
                        ctx,
                        ra_opts_ref,
                        &mut alloc,
                        mono_cache,
                        external_const_pool,
                    )
                    .map_err(|e| e.in_function(&f.name));
                    local.push((fi, res));
                }

                let mut all = Vec::with_capacity(workers);
                all.push(local);
                for h in handles {
                    all.push(h.join().expect("wz-x86_64 codegen worker panicked"));
                }
                all
            });

        for batch in worker_batches {
            for (fi, res) in batch {
                ordered[fi] = Some(res);
            }
        }
        for slot in ordered {
            let one = slot.expect("missing compiled x86_64 function result")?;
            compiled_ones.push(one);
        }
    }

    // Deduplicate externalized constant pools across all compiled functions in deterministic
    // function order, emitting `SectionKind::{Literal4, Literal8, Literal16, Rodata}` data
    // objects and attaching PC-relative relocations to each function.
    let format = module.target.object_format();
    let mut pool_index: FxHashMap<Vec<u8>, usize> = FxHashMap::default();
    let mut dedup_pools: Vec<(u32, Vec<u8>, SymRef)> = Vec::new();
    let mut functions = Vec::with_capacity(compiled_ones.len());
    for mut one in compiled_ones {
        if !one.const_pool_fixups.is_empty() {
            let mut local_syms: Vec<SymRef> = Vec::with_capacity(one.const_pool.len());
            for cp in one.const_pool {
                if let Some(&idx) = pool_index.get(&cp.bytes) {
                    dedup_pools[idx].0 = dedup_pools[idx].0.max(cp.align);
                    local_syms.push(dedup_pools[idx].2);
                } else {
                    let idx = dedup_pools.len();
                    let sym = mi.alloc_sym();
                    pool_index.insert(cp.bytes.clone(), idx);
                    dedup_pools.push((cp.align, cp.bytes, sym));
                    local_syms.push(sym);
                }
            }
            for fixup in one.const_pool_fixups {
                let sym = local_syms[fixup.pool_idx as usize];
                one.cf
                    .relocs
                    .push(translate_const_pool_reloc(format, fixup, sym)?);
            }
        }
        functions.push(one.cf);
    }

    let const_pools: Vec<DataObject> = dedup_pools
        .into_iter()
        .enumerate()
        .map(|(idx, (align, bytes, sym))| {
            let (section, eff_align) = match bytes.len() {
                4 if align <= 4 => (SectionKind::Literal4, 4),
                8 if align <= 8 => (SectionKind::Literal8, 8),
                16 if align <= 16 => (SectionKind::Literal16, 16),
                _ => (SectionKind::Rodata, align.max(1)),
            };
            let name = if format == ObjectFormat::MachO {
                format!("L__wz_cp_{idx}")
            } else {
                format!(".L__wz_cp_{idx}")
            };
            DataObject {
                symbol: SymbolDecl {
                    id: ObjSymbolId(sym.0),
                    name,
                    linkage: ObjLinkage::Local,
                    visibility: ObjVisibility::Default,
                    kind: SymbolKind::Data,
                    weak_import: false,
                    verbatim_name: true,
                },
                section,
                bytes,
                zero_fill_len: 0,
                align: eff_align,
                relocs: Vec::new(),
                address_significant: false,
                comdat: None,
                section_override: None,
            }
        })
        .collect();

    let unwind_uses_sym = |u: &UnwindRecord, sym_id: u32| -> bool {
        match u {
            UnwindRecord::Win64Unwind { handler, .. } => handler.is_some_and(|h| h.0 == sym_id),
            UnwindRecord::DwarfCfi {
                personality, lsda, ..
            }
            | UnwindRecord::MachoCompact {
                personality, lsda, ..
            }
            | UnwindRecord::CoffGccSeh {
                handler: personality,
                lsda,
                ..
            } => {
                personality.is_some_and(|p| p.0 == sym_id)
                    || lsda.as_ref().is_some_and(|l| {
                        l.type_table
                            .iter()
                            .flatten()
                            .any(|s| s.0 == sym_id)
                    })
            }
            UnwindRecord::WinArm64Unwind { handler, .. } => handler.is_some_and(|h| h.0 == sym_id),
        }
    };

    let mut global_asm_out = if module.global_asm.is_empty() {
        GlobalAsmOutput::default()
    } else {
        let mut next_sym = mi.peek_next_sym();
        let out = global_asm::compile_global_asm_with_extern_data(
            module,
            ctx.func_syms,
            ctx.data_syms,
            ctx.extern_data,
            &mut next_sym,
        )?;
        let delta = next_sym.saturating_sub(mi.peek_next_sym());
        mi.advance_next_sym(delta);
        out
    };

    let mut helper_externs = Vec::new();
    for h in mi.helpers() {
        if h.declared_by_module {
            continue;
        }
        let used_in_funcs = functions.iter().any(|cf| {
            cf.relocs.iter().any(|r| r.symbol.0 == h.sym.0) || unwind_uses_sym(&cf.unwind, h.sym.0)
        });
        let used_in_funclets = funclets.iter().any(|fl| {
            fl.relocs.iter().any(|r| r.symbol.0 == h.sym.0) || unwind_uses_sym(&fl.unwind, h.sym.0)
        });
        let used_in_gasm = global_asm_out
            .functions
            .iter()
            .any(|gf| gf.relocs.iter().any(|r| r.symbol.0 == h.sym.0))
            || global_asm_out
                .data
                .iter()
                .any(|gd| gd.relocs.iter().any(|r| r.symbol.0 == h.sym.0));
        if used_in_funcs || used_in_funclets || used_in_gasm {
            helper_externs.push(HelperExtern {
                sym: h.sym,
                name: h.name.to_owned(),
            });
        }
    }
    for (name, sym) in mi.inline_asm_externs() {
        let used = functions
            .iter()
            .any(|cf| cf.relocs.iter().any(|r| r.symbol.0 == sym.0))
            || funclets
                .iter()
                .any(|fl| fl.relocs.iter().any(|r| r.symbol.0 == sym.0));
        if used {
            helper_externs.push(HelperExtern {
                sym: *sym,
                name: name.clone(),
            });
        }
    }

    if !global_asm_out.functions.is_empty() || !global_asm_out.externs.is_empty() {
        let helper_linker_name = |name: &str| -> String {
            if let Some(raw) = name.strip_prefix('\x01') {
                raw.to_owned()
            } else if format == ObjectFormat::MachO {
                format!("_{name}")
            } else {
                name.to_owned()
            }
        };

        // If `global_asm!` defines a runtime helper (e.g. `__chkstk` / `memcpy`), redirect
        // IR/funclet relocs from the synthetic helper extern to the defined `global_asm!` symbol.
        let mut defined_gasm_by_name: FxHashMap<String, SymRef> = FxHashMap::default();
        for gf in &global_asm_out.functions {
            defined_gasm_by_name.insert(gf.name.clone(), gf.sym);
        }
        for ga in &global_asm_out.function_aliases {
            defined_gasm_by_name.insert(ga.name.clone(), SymRef(ga.sym.0));
        }
        let mut helper_remaps: FxHashMap<u32, ObjSymbolId> = FxHashMap::default();
        helper_externs.retain(|h| {
            let lname = helper_linker_name(&h.name);
            if let Some(&gf_sym) = defined_gasm_by_name.get(&lname) {
                helper_remaps.insert(h.sym.0, ObjSymbolId(gf_sym.0));
                false
            } else {
                true
            }
        });
        if !helper_remaps.is_empty() {
            for cf in &mut functions {
                for r in &mut cf.relocs {
                    if let Some(&dst) = helper_remaps.get(&r.symbol.0) {
                        r.symbol = dst;
                    }
                }
            }
            for fl in &mut funclets {
                for r in &mut fl.relocs {
                    if let Some(&dst) = helper_remaps.get(&r.symbol.0) {
                        r.symbol = dst;
                    }
                }
            }
        }

        // If `global_asm!` references an extern symbol already emitted in `helper_externs`,
        // deduplicate by redirecting `global_asm!` relocs to the existing helper symbol.
        let mut helper_by_name: FxHashMap<String, SymRef> = FxHashMap::default();
        for h in &helper_externs {
            helper_by_name.insert(helper_linker_name(&h.name), h.sym);
        }
        let mut gasm_ext_remaps: FxHashMap<u32, ObjSymbolId> = FxHashMap::default();
        global_asm_out.externs.retain(|ge| {
            if !ge.weak_import
                && let Some(&h_sym) = helper_by_name.get(&ge.name)
            {
                gasm_ext_remaps.insert(ge.sym.0, ObjSymbolId(h_sym.0));
                false
            } else {
                true
            }
        });
        if !gasm_ext_remaps.is_empty() {
            for gf in &mut global_asm_out.functions {
                for r in &mut gf.relocs {
                    if let Some(&dst) = gasm_ext_remaps.get(&r.symbol.0) {
                        r.symbol = dst;
                    }
                }
            }
            for gd in &mut global_asm_out.data {
                for r in &mut gd.relocs {
                    if let Some(&dst) = gasm_ext_remaps.get(&r.symbol.0) {
                        r.symbol = dst;
                    }
                }
            }
        }
    }

    Ok(CompiledModule {
        functions,
        funclets,
        helper_externs,
        const_pools,
        global_asm_functions: global_asm_out.functions,
        global_asm_function_aliases: global_asm_out.function_aliases,
        global_asm_data: global_asm_out.data,
        global_asm_externs: global_asm_out.externs,
        global_asm_weak_externs: global_asm_out.weak_extern_syms,
    })
}

#[inline]
fn is_x86_64_v3_probe(f: &wz_ir::Function) -> bool {
    f.name == "__wz_x86_64_v3_probe"
        && f.meta.linkage == wz_ir::Linkage::Internal
        && f.sig.params.is_empty()
        && f.sig.returns.as_slice() == [wz_ir::TypeId::I32]
}

fn compile_non_seh_one(
    mi: &ModuleInfo<'_>,
    f: &wz_ir::Function,
    ctx: &ModuleCtx<'_>,
    ra_opts: &RegallocOptions,
    alloc: &mut AllocOutput,
    mono_cache: Option<&dyn MonoBodyHook>,
    external_const_pool: bool,
) -> Result<CompiledOne, CodegenError> {
    if is_x86_64_v3_probe(f) {
        let cf = compile_x86_64_v3_probe(f.id, mi.module.target.object_format())?;
        return Ok(CompiledOne {
            cf,
            const_pool: Vec::new(),
            const_pool_fixups: Vec::new(),
        });
    }
    let mut legalized: Option<wz_ir::Function> = None;
    if let wz_target::CpuFeatures::X86_64(feats) = f.meta.target_features
        && vec_legalize::needs_legalization(f, feats)
    {
        let mut owned = f.clone();
        vec_legalize::legalize_wide_vectors(&mut owned, feats)?;
        legalized = Some(owned);
    }
    let eff_f = legalized.as_ref().unwrap_or(f);
    let miss_token = if let Some(hook) = mono_cache {
        let sym_ctx = MonoSymContext {
            module: mi.module,
            func_syms: &mi.func_syms,
            data_syms: &mi.data_syms,
            extern_data: &mi.extern_data,
            helpers: mi.helpers(),
            pic: ctx.pic,
            emit_debug: ctx.emit_debug,
            patchable_min_prefix: ctx.patchable_min_prefix,
        };
        let mut allocated = 0u32;
        let mut alloc_sym = || {
            allocated = allocated.saturating_add(1);
            SymRef(0)
        };
        match hook.lookup(&sym_ctx, eff_f, &mut alloc_sym) {
            MonoLookup::Hit((mut cf, fls)) if allocated == 0 && fls.is_empty() => {
                cf.func = eff_f.id;
                return Ok(CompiledOne {
                    cf,
                    const_pool: Vec::new(),
                    const_pool_fixups: Vec::new(),
                });
            }
            MonoLookup::Hit(_) => None,
            MonoLookup::Miss(tok) => tok,
        }
    } else {
        None
    };
    let one = compile_one(mi, eff_f, ctx, ra_opts, alloc, external_const_pool)?;
    if let (Some(hook), Some(tok)) = (mono_cache, miss_token) {
        let sym_ctx = MonoSymContext {
            module: mi.module,
            func_syms: &mi.func_syms,
            data_syms: &mi.data_syms,
            extern_data: &mi.extern_data,
            helpers: mi.helpers(),
            pic: ctx.pic,
            emit_debug: ctx.emit_debug,
            patchable_min_prefix: ctx.patchable_min_prefix,
        };
        hook.store(&sym_ctx, eff_f, &one.cf, &[], tok);
    }
    Ok(one)
}

/// Collects every callee-saved register clobbered across `lowered`:
/// - registers written by regalloc defs/edits (`alloc.clobbered_callee_saved`),
/// - ABI callee-saved registers clobbered by any `Operand::CallClobberSet` (e.g. a
///   `Cold`/`PreserveMost`/`PreserveAll` function calling a `C` helper, a cross-ABI call,
///   or a `SwitchJumpTable` clobbering `r10`), and
/// - `xmm15` (`SCRATCH_VEC_IDX`) whenever it is callee-saved for `(abi, cc)` and the
///   function uses vector/FP registers.
///
/// When `strip_returns` is set, physical registers carrying the function's own return
/// value (`lowered.func_abi.ret`) are removed so epilogue restores never overwrite live
/// return values (e.g., `xmm0` or `rdx` under `Cold`/`PreserveMost`/`PreserveAll`).
pub(crate) fn collect_clobbered_callee_saved(
    lowered: &isel::LoweredFunc,
    alloc: &AllocOutput,
    cc: wz_target::CallingConv,
    strip_returns: bool,
) -> wz_regalloc::PRegSet {
    let mut clobbered = alloc.clobbered_callee_saved;
    let abi_cs = regs::callee_saved_reg_set(lowered.abi, cc);
    for op in &lowered.vcode.ops {
        if let wz_regalloc::Operand::CallClobberSet(mask) = *op {
            clobbered = clobbered.union(mask.intersection(abi_cs));
        }
    }
    let scratch_xmm = regs::preg_xmm(regs::SCRATCH_VEC_IDX);
    if abi_cs.contains(scratch_xmm)
        && lowered
            .vcode
            .classes
            .iter()
            .any(|c| matches!(c, RegClass::Vec128 | RegClass::Vec256 | RegClass::Vec512))
        && frame::vcode_may_touch_vec_scratch(&lowered.vcode, alloc, lowered.features)
    {
        // `xmm15` (`SCRATCH_VEC_IDX`) is used as emission/regalloc scratch by FP/SIMD
        // sequences; save & restore it whenever `(abi, cc)` treats `xmm15` as callee-saved
        // and this function can actually touch `xmm15`.
        clobbered.insert(scratch_xmm);
    }
    if strip_returns && let abi::RetLoc::Regs(ret_regs) = &lowered.func_abi.ret {
        for &p in ret_regs {
            clobbered.remove(p);
            if let Some((vr, _)) = regs::vec_reg_of(p) {
                let n = vr.enc();
                clobbered.remove(regs::preg_xmm(n));
                clobbered.remove(regs::preg_ymm(n));
                clobbered.remove(regs::preg_zmm(n));
            }
        }
    }
    clobbered
}

fn compile_one(
    mi: &ModuleInfo<'_>,
    f: &wz_ir::Function,
    ctx: &ModuleCtx<'_>,
    ra_opts: &RegallocOptions,
    alloc: &mut AllocOutput,
    external_const_pool: bool,
) -> Result<CompiledOne, CodegenError> {
    let mut lowered = lower_function(mi, f)?;
    if f.meta.opt_level.is_optimized() {
        vcode_hoist::hoist_loop_movabs(&mut lowered.vcode);
        vcode_hoist::propagate_copy_remat(&mut lowered.vcode);
    }
    lowered.vcode.sink_spills = matches!(
        f.meta.opt_level,
        wz_target::OptLevel::Default | wz_target::OptLevel::Aggressive
    ) && !f.meta.cold;
    let cc = lowered.func_abi.calling_conv;
    let env = regs::env_for_func(lowered.abi, cc, lowered.features, lowered.force_fp);
    wz_regalloc::allocate_into(&lowered.vcode, &env, ra_opts, alloc)
        .map_err(|e| CodegenError::new(format!("wz-x86_64 regalloc failed: {e}")))?;

    // If wide AVX2/AVX-512 spills warrant dynamic 32B/64B stack realignment, force RBP FP
    // (re-allocating with `reserve_fp = true` only if regalloc actually clobbered RBP).
    let want_realign = FrameLayout::desired_stack_realign(&alloc.spill_slots) > 0;
    let mut effective_force_fp = lowered.force_fp || want_realign;
    if want_realign
        && !lowered.force_fp
        && alloc
            .clobbered_callee_saved
            .contains(regs::preg_gpr(crate::enc::regs::Gpr::Rbp))
    {
        let fp_env = regs::env_for_func(lowered.abi, cc, lowered.features, true);
        wz_regalloc::allocate_into(&lowered.vcode, &fp_env, ra_opts, alloc)
            .map_err(|e| CodegenError::new(format!("wz-x86_64 regalloc (realign) failed: {e}")))?;
        effective_force_fp = true;
    }

    let allow_red_zone = !effective_force_fp
        && lowered.abi == AbiKind::SysV64
        && abi::sysv64_red_zone_eligible(
            lowered.abi,
            usize::from(lowered.has_calls),
            lowered.has_dynamic_alloca,
            lowered.has_inline_asm,
            false,
        );
    let clobbered = collect_clobbered_callee_saved(&lowered, alloc, cc, true);
    let used_ir_slots = lowered.vcode.collect_used_ir_slots(alloc, f.slots.len());
    let mut frame = FrameLayout::compute_for_vcode_with_cc(
        lowered.abi,
        cc,
        &f.slots,
        &used_ir_slots,
        &alloc.spill_slots,
        clobbered,
        lowered.has_calls,
        lowered.max_out_stack,
        effective_force_fp,
        allow_red_zone,
    );
    let format = mi.module.target.object_format();
    frame.try_enable_sysv64_shrink_wrap(&lowered.vcode, alloc, format);
    let chkstk_sym = if format == ObjectFormat::Coff && frame.needs_chkstk {
        Some(mi.chkstk_sym())
    } else {
        None
    };
    let emit_cfg = EmitConfig {
        format,
        pic: ctx.pic,
        features: lowered.features,
        patchable_min_prefix: ctx.patchable_min_prefix,
        chkstk_sym,
        returns_wide_avx: lowered.returns_wide_avx,
        emit_debug: ctx.emit_debug,
        opt_size: f.meta.opt_level.optimize_for_size(),
        external_const_pool,
    };
    let details = emit_function_detailed(&lowered.vcode, alloc, &frame, &emit_cfg)?;
    if crate::enc::peephole_mine::enabled() {
        let blocks: Vec<crate::enc::peephole_mine::BlockMeta> = details
            .block_offsets
            .iter()
            .enumerate()
            .map(|(bi, &offset)| {
                let blk = &lowered.vcode.blocks[bi];
                crate::enc::peephole_mine::BlockMeta {
                    offset,
                    loop_depth: blk.loop_depth,
                    cold: blk.cold,
                }
            })
            .collect();
        crate::enc::peephole_mine::mine_function(
            &details.emitted.bytes,
            details.code_end as usize,
            f.meta.opt_level,
            f.meta.cold,
            frame.abi,
            &f.name,
            &blocks,
        );
    }
    Ok(CompiledOne {
        cf: CompiledFunction {
            func: f.id,
            bytes: details.emitted.bytes,
            relocs: details.emitted.relocs,
            align: details.emitted.align,
            unwind: details.emitted.unwind,
            inst_offsets: details.emitted.inst_offsets,
        },
        const_pool: details.const_pool,
        const_pool_fixups: details.const_pool_fixups,
    })
}

/// Emits a self-contained, SSE2-safe leaf function probing 3-tier x86-64 hardware
/// AND OS `OSXSAVE`/`XGETBV` (`XCR0[2:1] == 0b11`) support at runtime.
///
/// Cache protocol (`0 = uninit`):
/// - `1`: baseline SSE2
/// - `2`: `SSE3 + SSSE3 + SSE4.1` ([`wz_target::X86_64Features::sse41_ssse3`])
/// - `3`: `x86-64-v3` ([`wz_target::X86_64Features::x86_64_v3`])
fn compile_x86_64_v3_probe(
    func: FuncId,
    format: wz_target::ObjectFormat,
) -> Result<CompiledFunction, CodegenError> {
    use crate::enc::Assembler;
    use crate::enc::encode::AluOp as EncAluOp;
    use crate::enc::regs::{Cc, Gpr, GprRm, GprSize};
    use crate::unwind::PrologEvent;

    // CPUID(1).ECX tier-2 mask: SSE3(0) | SSSE3(9) | SSE4.1(19).
    const LEAF1_ECX_V2_MASK: i32 = 0x0008_0201;
    // CPUID(1).ECX tier-3 mask: SSE3(0) | SSSE3(9) | FMA(12) | SSE4.1(19) | SSE4.2(20)
    //                           | POPCNT(23) | OSXSAVE(27) | AVX(28) | F16C(29).
    const LEAF1_ECX_V3_MASK: i32 = 0x3898_1201;
    // CPUID(7, 0).EBX: BMI1(3) | AVX2(5) | BMI2(8).
    const LEAF7_EBX_V3_MASK: i32 = 0x0000_0128;
    // CPUID(0x8000_0001, 0).ECX: LZCNT(5).
    const EXT1_ECX_LZCNT_MASK: i32 = 1 << 5;
    // XCR0[2:1] == 0b11 (OS saves XMM + YMM state).
    const XCR0_YMM_MASK: i32 = 0x06;

    let mut asm = Assembler::new();
    let ret_v1 = asm.create_label();
    let ret_v2 = asm.create_label();

    // Preserve callee-saved RBX (clobbered by CPUID) on both Win64 and SysV64.
    // R8 and R9 are caller-saved on both Win64 and SysV64 and untouched by CPUID/XGETBV.
    asm.push(Gpr::Rbx);
    let push_end = asm.len() as u32;

    // 1. Basic leaf count in EAX; save max basic leaf in R8D.
    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rax, Gpr::Rax)?;
    asm.cpuid();
    asm.mov_rr(GprSize::B32, Gpr::R8, Gpr::Rax)?;
    asm.alu_ri(EncAluOp::Cmp, GprSize::B32, GprRm::Reg(Gpr::Rax), 1)?;
    asm.jcc_label(Cc::B, ret_v1);

    // 2. CPUID(1).ECX: check tier-2 (SSE3 | SSSE3 | SSE4.1), save raw ECX in R9D.
    asm.mov_ri32(GprSize::B32, Gpr::Rax, 1);
    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rcx, Gpr::Rcx)?;
    asm.cpuid();
    asm.mov_rr(GprSize::B32, Gpr::R9, Gpr::Rcx)?;
    asm.alu_ri(
        EncAluOp::And,
        GprSize::B32,
        GprRm::Reg(Gpr::Rcx),
        LEAF1_ECX_V2_MASK,
    )?;
    asm.alu_ri(
        EncAluOp::Cmp,
        GprSize::B32,
        GprRm::Reg(Gpr::Rcx),
        LEAF1_ECX_V2_MASK,
    )?;
    asm.jcc_label(Cc::Ne, ret_v1);

    // Tier 2 (SSSE3 + SSE4.1) is guaranteed from here; any v3 check failure returns 2.

    // 3. Basic leaf count >= 7.
    asm.alu_ri(EncAluOp::Cmp, GprSize::B32, GprRm::Reg(Gpr::R8), 7)?;
    asm.jcc_label(Cc::B, ret_v2);

    // 4. CPUID(1).ECX (saved in R9D): full x86-64-v3 bits including OSXSAVE + AVX + FMA + F16C + POPCNT.
    asm.alu_ri(
        EncAluOp::And,
        GprSize::B32,
        GprRm::Reg(Gpr::R9),
        LEAF1_ECX_V3_MASK,
    )?;
    asm.alu_ri(
        EncAluOp::Cmp,
        GprSize::B32,
        GprRm::Reg(Gpr::R9),
        LEAF1_ECX_V3_MASK,
    )?;
    asm.jcc_label(Cc::Ne, ret_v2);

    // 5. Extended leaf count >= 0x8000_0001.
    asm.mov_ri32(GprSize::B32, Gpr::Rax, 0x8000_0000u32 as i32);
    asm.cpuid();
    asm.alu_ri(
        EncAluOp::Cmp,
        GprSize::B32,
        GprRm::Reg(Gpr::Rax),
        0x8000_0001u32 as i32,
    )?;
    asm.jcc_label(Cc::B, ret_v2);

    // 6. XGETBV(0): OS saves XMM + YMM state (safe because OSXSAVE bit 27 is set).
    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rcx, Gpr::Rcx)?;
    asm.xgetbv();
    asm.alu_ri(
        EncAluOp::And,
        GprSize::B32,
        GprRm::Reg(Gpr::Rax),
        XCR0_YMM_MASK,
    )?;
    asm.alu_ri(
        EncAluOp::Cmp,
        GprSize::B32,
        GprRm::Reg(Gpr::Rax),
        XCR0_YMM_MASK,
    )?;
    asm.jcc_label(Cc::Ne, ret_v2);

    // 7. CPUID(7, 0).EBX: BMI1, AVX2, BMI2.
    asm.mov_ri32(GprSize::B32, Gpr::Rax, 7);
    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rcx, Gpr::Rcx)?;
    asm.cpuid();
    asm.alu_ri(
        EncAluOp::And,
        GprSize::B32,
        GprRm::Reg(Gpr::Rbx),
        LEAF7_EBX_V3_MASK,
    )?;
    asm.alu_ri(
        EncAluOp::Cmp,
        GprSize::B32,
        GprRm::Reg(Gpr::Rbx),
        LEAF7_EBX_V3_MASK,
    )?;
    asm.jcc_label(Cc::Ne, ret_v2);

    // 8. CPUID(0x8000_0001, 0).ECX: LZCNT.
    asm.mov_ri32(GprSize::B32, Gpr::Rax, 0x8000_0001u32 as i32);
    asm.alu_rr(EncAluOp::Xor, GprSize::B32, Gpr::Rcx, Gpr::Rcx)?;
    asm.cpuid();
    asm.test_ri(GprSize::B32, GprRm::Reg(Gpr::Rcx), EXT1_ECX_LZCNT_MASK)?;
    asm.jcc_label(Cc::E, ret_v2);

    // Tier 3 (x86-64-v3): return 3.
    asm.mov_ri32(GprSize::B32, Gpr::Rax, 3);
    asm.pop(Gpr::Rbx);
    asm.ret();

    // Tier 2 (SSE3 + SSSE3 + SSE4.1): return 2.
    asm.bind_label(ret_v2);
    asm.mov_ri32(GprSize::B32, Gpr::Rax, 2);
    asm.pop(Gpr::Rbx);
    asm.ret();

    // Tier 1 (baseline SSE2): return 1.
    asm.bind_label(ret_v1);
    asm.mov_ri32(GprSize::B32, Gpr::Rax, 1);
    asm.pop(Gpr::Rbx);
    asm.ret();

    let assembled = asm.finish(format)?;
    let events = [PrologEvent::PushGpr {
        end_offset: push_end,
        reg: Gpr::Rbx,
    }];
    let unwind = match format {
        wz_target::ObjectFormat::Coff => {
            let empty_spills = wz_regalloc::SpillSlotTable::default();
            let empty_frame = FrameLayout::compute(
                AbiKind::Win64,
                &[],
                &empty_spills,
                wz_regalloc::PRegSet::empty(),
                false,
                0,
                false,
                false,
            );
            unwind::build_win64_unwind(&empty_frame, &events)
        }
        wz_target::ObjectFormat::Elf | wz_target::ObjectFormat::MachO => {
            unwind::build_dwarf_cfi_unwind(&events)
        }
        wz_target::ObjectFormat::Wasm => {
            return Err(CodegenError::new(
                "wz-x86_64: unsupported Wasm object format".to_owned(),
            ));
        }
    };
    Ok(CompiledFunction {
        func,
        bytes: assembled.bytes,
        relocs: Vec::new(),
        align: 16,
        unwind,
        inst_offsets: Vec::new(),
    })
}

#[cfg(test)]
mod parallel_tests {
    use super::*;
    use wz_ir::{ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId};
    use wz_target::{CallingConv, TargetSpec};

    fn build_32_func_x86_64_module() -> Module {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let mut fids = Vec::with_capacity(32);
        for i in 0..32usize {
            let fid = mb.declare_function(
                format!("f_{i}"),
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            fids.push(fid);
        }
        for (i, &fid) in fids.iter().enumerate() {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let then_bb = fb.create_block();
            let else_bb = fb.create_block();
            let merge = fb.create_block();

            fb.switch_to_block(entry);
            let mut acc = fb.param(0);
            let b = fb.param(1);
            let steps = 20 + (i % 5) * 6;
            for step in 0..steps {
                let c = fb.const_int(
                    TypeId::I64,
                    ((i as u64 * 13) + (step as u64 * 5) + 1) as u128,
                );
                let tmp = fb.add(acc, c);
                let shifted = fb.binop(Opcode::Xor, InstFlags::NONE, tmp, b);
                acc = fb.sub(shifted, c);
            }
            let cond = fb.icmp(ICmpPred::Slt, acc, b);
            fb.branch(cond, then_bb, else_bb);

            fb.switch_to_block(then_bb);
            let v1 = fb.mul(acc, b);
            let v1_next = if i > 0 {
                let prev = fids[i - 1];
                fb.call(prev, &[v1, b], TypeId::I64, None, None)
                    .expect("call returns i64")
            } else {
                v1
            };
            fb.jump(merge);

            fb.switch_to_block(else_bb);
            let v2 = fb.add(acc, b);
            fb.jump(merge);

            fb.switch_to_block(merge);
            let (_, out) = fb.phi(TypeId::I64, &[(then_bb, v1_next), (else_bb, v2)]);
            fb.ret(&[out]);
            fb.finish();
        }
        mb.finish()
    }

    #[test]
    fn parallel_compile_module_is_byte_identical_to_single_thread() {
        let module = build_32_func_x86_64_module();
        let total_insts: usize = module.functions.iter().map(|f| f.insts.len()).sum();
        assert_eq!(module.functions.len(), 32);
        assert!(
            total_insts >= 1024,
            "test module must exceed parallel gate (got {total_insts} insts)"
        );

        let func_syms: Vec<SymRef> = (0..module.func_index.len())
            .map(|i| SymRef(i as u32))
            .collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: func_syms.len() as u32,
            pic: true,
            emit_debug: true,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        };

        let seq = compile_module(&module, &ctx).expect("1-thread compile must succeed");
        let par4 = compile_module_with_threads(&module, &ctx, 4)
            .expect("4-thread compile must succeed");
        let par8 = compile_module_with_threads(&module, &ctx, 8)
            .expect("8-thread compile must succeed");

        for par in [&par4, &par8] {
            assert_eq!(seq.functions.len(), par.functions.len());
            assert_eq!(seq.helper_externs, par.helper_externs);
            assert_eq!(seq.funclets.len(), par.funclets.len());
            for (a, b) in seq.functions.iter().zip(par.functions.iter()) {
                assert_eq!(a.func, b.func);
                assert_eq!(a.bytes, b.bytes);
                assert_eq!(a.relocs, b.relocs);
                assert_eq!(a.align, b.align);
                assert_eq!(a.unwind, b.unwind);
                assert_eq!(a.inst_offsets, b.inst_offsets);
            }
        }
    }

    #[test]
    fn tier2_sse41_ssse3_probe_and_simd_emission() {
        use wz_ir::{FunctionMeta, Linkage, Signature, Visibility};
        use wz_target::{CpuFeatures, X86_64Features};

        // 1. 3-tier CPUID probe compiles cleanly for ELF, Mach-O, and COFF and contains
        //    `cpuid` (0F A2), `xgetbv` (0F 01 D0), and return values 1, 2, 3.
        for triple in [
            "x86_64-unknown-linux-musl",
            "x86_64-apple-darwin",
            "x86_64-pc-windows-msvc",
        ] {
            let target = TargetSpec::parse(triple).unwrap();
            let cf = compile_x86_64_v3_probe(FuncId::from_usize(0), target.object_format())
                .expect("3-tier probe must compile");
            assert!(
                cf.bytes.windows(2).any(|w| w == [0x0F, 0xA2]),
                "probe must contain CPUID"
            );
            assert!(
                cf.bytes.windows(3).any(|w| w == [0x0F, 0x01, 0xD0]),
                "probe must contain XGETBV"
            );
            for ret_imm in [1u8, 2, 3] {
                assert!(
                    cf.bytes
                        .windows(5)
                        .any(|w| w == [0xB8, ret_imm, 0x00, 0x00, 0x00]),
                    "probe must return tier {ret_imm} on {triple}"
                );
            }
        }

        // 2. Function tagged with `X86_64Features::sse41_ssse3()` emits native
        //    `pminsd` (66 0F 38 39), `pminud` (66 0F 38 3B), `pminsw` (66 0F EA),
        //    and `palignr` (66 0F 3A 0F) with zero VEX prefixes.
        let target = TargetSpec::parse("x86_64-unknown-linux-musl").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let mut meta = FunctionMeta::new(CpuFeatures::X86_64(X86_64Features::sse41_ssse3()));
        meta.linkage = Linkage::Internal;
        meta.visibility = Visibility::Hidden;
        meta.calling_conv = CallingConv::SysV64;
        let fid = mb.declare_function_sig(
            "sse41_ssse3_kernel",
            Signature {
                params: vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
                returns: vec![],
                calling_conv: CallingConv::SysV64,
                variadic: false,
                param_attrs: Vec::new(),
                ret_attrs: Vec::new(),
            },
        );
        {
            let mut fb = mb.build_function(fid);
            fb.func_mut().meta = meta;
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p_a = fb.param(0);
            let p_b = fb.param(1);
            let p_out = fb.param(2);
            let a32 = fb.load(p_a, TypeId::V128_I32, 16);
            let b32 = fb.load(p_b, TypeId::V128_I32, 16);
            let m_s = fb.icmp(ICmpPred::Slt, a32, b32);
            let smin32 = fb.vec_select(m_s, a32, b32, false);
            let m_u = fb.icmp(ICmpPred::Ult, smin32, b32);
            let umin32 = fb.vec_select(m_u, smin32, b32, false);
            let sh = fb.vec_shuffle(umin32, b32, &[3, 4, 5, 6]);
            let a16 = fb.cast(Opcode::Bitcast, sh, TypeId::V128_I16);
            let b16 = fb.cast(Opcode::Bitcast, b32, TypeId::V128_I16);
            let m_16 = fb.icmp(ICmpPred::Slt, a16, b16);
            let smin16 = fb.vec_select(m_16, a16, b16, false);
            fb.store(p_out, smin16, 16);
            fb.ret(&[]);
            fb.finish();
        }
        let module = mb.finish();
        wz_ir::verify_module(&module).expect("valid sse41_ssse3_kernel");
        let func_syms = [SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        };
        let compiled = compile_module(&module, &ctx).expect("compile sse41_ssse3_kernel");
        let bytes = &compiled.functions[0].bytes;
        assert!(
            bytes.windows(3).any(|w| w == [0x0F, 0x38, 0x39]),
            "expected native pminsd (0F 38 39) under sse41_ssse3"
        );
        assert!(
            bytes.windows(3).any(|w| w == [0x0F, 0x38, 0x3B]),
            "expected native pminud (0F 38 3B) under sse41_ssse3"
        );
        assert!(
            bytes.windows(2).any(|w| w == [0x0F, 0xEA]),
            "expected native pminsw (0F EA) under sse41_ssse3"
        );
        assert!(
            bytes.windows(3).any(|w| w == [0x0F, 0x3A, 0x0F]),
            "expected native palignr (0F 3A 0F) under sse41_ssse3"
        );
    }

    #[test]
    fn cold_preserve_most_and_preserve_all_save_and_restore_callee_saved_regs() {
        use crate::enc::regs::Gpr;
        use crate::regs::{call_clobbers_for_target, preg_gpr, preg_xmm};
        use wz_ir::{Signature, verify_module};
        use wz_obj::{CfiOp, Win64UnwindCode};
        use wz_target::X86_64Features;

        let feats = X86_64Features::baseline();

        for triple in ["x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"] {
            let target = TargetSpec::parse(triple).unwrap();
            let c_clobbers = call_clobbers_for_target(&target, CallingConv::C, feats);

            for cc in [
                CallingConv::Cold,
                CallingConv::PreserveMost,
                CallingConv::PreserveAll,
            ] {
                let cc_clobbers = call_clobbers_for_target(&target, cc, feats);
                let mut mb = ModuleBuilder::new(target);
                let helper = mb.declare_extern(
                    "c_helper",
                    Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
                );
                let fid = mb.declare_function(
                    "cc_clobber_test",
                    vec![TypeId::I64, TypeId::F64],
                    vec![TypeId::I64],
                    cc,
                );
                {
                    let mut fb = mb.build_function(fid);
                    let bb = fb.create_block();
                    fb.switch_to_block(bb);
                    let x = fb.param(0);
                    let y = fb.param(1);
                    let called = fb
                        .call(helper, &[x], TypeId::I64, None, None)
                        .expect("helper returns i64");
                    let one = fb.const_float_bits(TypeId::F64, u128::from(1.0f64.to_bits()));
                    let fy = fb.binop(Opcode::FAdd, InstFlags::NONE, y, one);
                    let fbits = fb.cast(Opcode::Bitcast, fy, TypeId::I64);
                    let sum = fb.add(called, fbits);
                    fb.ret(&[sum]);
                    fb.finish();
                }
                let m = mb.finish();
                verify_module(&m).expect("valid IR");

                let func_syms: Vec<SymRef> =
                    (0..m.func_index.len()).map(|i| SymRef(i as u32)).collect();
                let ctx = ModuleCtx {
                    func_syms: &func_syms,
                    data_syms: &[],
                    extern_data: &[],
                    first_free_sym: func_syms.len() as u32,
                    pic: true,
                    emit_debug: false,
                    verify_regalloc: true,
                    patchable_min_prefix: 0,
                };
                let compiled = compile_module(&m, &ctx).expect("compile_module");
                let cf = &compiled.functions[0];

                // Inspect the exact computed FrameLayout as well as emitted unwind metadata.
                let mi = ModuleInfo::new(&m, func_syms.clone(), vec![], vec![], ctx.first_free_sym)
                    .with_pic(true);
                let lowered = lower_function(&mi, &m.functions[0]).unwrap();
                let mut alloc = AllocOutput::default();
                let env = regs::env_for_func(lowered.abi, cc, lowered.features, lowered.force_fp);
                wz_regalloc::allocate_into(
                    &lowered.vcode,
                    &env,
                    &RegallocOptions {
                        verify: true,
                        ..RegallocOptions::default()
                    },
                    &mut alloc,
                )
                .unwrap();
                let clobbered = collect_clobbered_callee_saved(&lowered, &alloc, cc, true);
                let frame = FrameLayout::compute_with_cc(
                    lowered.abi,
                    cc,
                    &m.functions[0].slots,
                    &alloc.spill_slots,
                    clobbered,
                    lowered.has_calls,
                    lowered.max_out_stack,
                    lowered.force_fp,
                    false,
                );

                // Every GPR clobbered by `c_helper` that is preserved by `cc` MUST be saved!
                for g in Gpr::ALL {
                    if g == Gpr::Rsp {
                        continue;
                    }
                    let p = preg_gpr(g);
                    if c_clobbers.contains(p) && !cc_clobbers.contains(p) {
                        assert!(
                            frame.saved_gprs.contains(&g),
                            "{triple} {cc:?}: clobbered preserved GPR {g} missing from saved_gprs={:?}",
                            frame.saved_gprs
                        );
                    }
                }
                // Every XMM clobbered by `c_helper` that is preserved by `cc` MUST be saved!
                for n in 0..16u8 {
                    let p = preg_xmm(n);
                    if c_clobbers.contains(p) && !cc_clobbers.contains(p) {
                        assert!(
                            frame.saved_xmms.iter().any(|&(r, _)| r == n),
                            "{triple} {cc:?}: clobbered preserved xmm{n} missing from saved_xmms={:?}",
                            frame.saved_xmms
                        );
                    }
                }
                // Verify emitted bytes & unwind records reflect all saved GPRs/XMMs.
                if !frame.saved_xmms.is_empty() {
                    assert!(
                        cf.bytes.windows(2).any(|w| w == [0x0F, 0x29]),
                        "{triple} {cc:?}: missing movaps prologue save"
                    );
                    assert!(
                        cf.bytes.windows(2).any(|w| w == [0x0F, 0x28]),
                        "{triple} {cc:?}: missing movaps epilogue restore"
                    );
                }
                match &cf.unwind {
                    UnwindRecord::Win64Unwind { codes, .. } => {
                        for &g in &frame.saved_gprs {
                            assert!(
                                codes.iter().any(|c| matches!(
                                    c,
                                    Win64UnwindCode::PushNonVol { reg, .. } if *reg == g.enc()
                                )),
                                "{triple} {cc:?}: missing Win64 PushNonVol for {g}"
                            );
                        }
                        for &(xmm, _) in &frame.saved_xmms {
                            assert!(
                                codes.iter().any(|c| matches!(
                                    c,
                                    Win64UnwindCode::SaveXmm128 { reg, .. } if *reg == xmm
                                )),
                                "{triple} {cc:?}: missing Win64 SaveXmm128 for xmm{xmm}"
                            );
                        }
                    }
                    UnwindRecord::DwarfCfi { cfi_ops, .. } => {
                        for &g in &frame.saved_gprs {
                            let dreg = unwind::dwarf_reg_x86_64(g);
                            assert!(
                                cfi_ops
                                    .iter()
                                    .any(|op| matches!(op, CfiOp::Offset { reg, .. } if *reg == dreg)),
                                "{triple} {cc:?}: missing DWARF CFI Offset for {g}"
                            );
                        }
                    }
                    other => panic!("unexpected unwind record: {other:?}"),
                }
            }

            // Return registers (`xmm0` for `f64`, `rdx` for `i128`) must NEVER be restored in
            // the epilogue of a `PreserveAll` function (otherwise the return value is overwritten!).
            {
                let mut mb = ModuleBuilder::new(target);
                let f_f64 = mb.declare_function(
                    "pa_ret_f64",
                    vec![TypeId::F64, TypeId::F64],
                    vec![TypeId::F64],
                    CallingConv::PreserveAll,
                );
                {
                    let mut fb = mb.build_function(f_f64);
                    let bb = fb.create_block();
                    fb.switch_to_block(bb);
                    let a = fb.param(0);
                    let b = fb.param(1);
                    let s = fb.binop(Opcode::FAdd, InstFlags::NONE, a, b);
                    fb.ret(&[s]);
                    fb.finish();
                }
                let f_i128 = mb.declare_function(
                    "pa_ret_i128",
                    vec![TypeId::I128, TypeId::I128],
                    vec![TypeId::I128],
                    CallingConv::PreserveAll,
                );
                {
                    let mut fb = mb.build_function(f_i128);
                    let bb = fb.create_block();
                    fb.switch_to_block(bb);
                    let a = fb.param(0);
                    let b = fb.param(1);
                    let s = fb.add(a, b);
                    fb.ret(&[s]);
                    fb.finish();
                }
                let m = mb.finish();
                verify_module(&m).unwrap();
                let func_syms = vec![SymRef(0), SymRef(1)];
                let mi = ModuleInfo::new(&m, func_syms.clone(), vec![], vec![], 2).with_pic(true);
                let ra_opts = RegallocOptions {
                    verify: true,
                    ..RegallocOptions::default()
                };

                // f64 return in xmm0 -> xmm0 must NOT be saved/restored.
                let l0 = lower_function(&mi, &m.functions[0]).unwrap();
                let mut a0 = AllocOutput::default();
                let e0 = regs::env_for_func(l0.abi, CallingConv::PreserveAll, l0.features, l0.force_fp);
                wz_regalloc::allocate_into(&l0.vcode, &e0, &ra_opts, &mut a0).unwrap();
                let c0 = collect_clobbered_callee_saved(&l0, &a0, CallingConv::PreserveAll, true);
                let fl0 = FrameLayout::compute_with_cc(
                    l0.abi,
                    CallingConv::PreserveAll,
                    &[],
                    &a0.spill_slots,
                    c0,
                    l0.has_calls,
                    l0.max_out_stack,
                    l0.force_fp,
                    false,
                );
                assert!(
                    !fl0.saved_xmms.iter().any(|&(r, _)| r == 0),
                    "{triple}: PreserveAll f64 return must not save/restore xmm0: {:?}",
                    fl0.saved_xmms
                );

                // i128 return in (rax, rdx) -> rdx must NOT be saved/restored.
                let l1 = lower_function(&mi, &m.functions[1]).unwrap();
                let mut a1 = AllocOutput::default();
                let e1 = regs::env_for_func(l1.abi, CallingConv::PreserveAll, l1.features, l1.force_fp);
                wz_regalloc::allocate_into(&l1.vcode, &e1, &ra_opts, &mut a1).unwrap();
                let c1 = collect_clobbered_callee_saved(&l1, &a1, CallingConv::PreserveAll, true);
                let fl1 = FrameLayout::compute_with_cc(
                    l1.abi,
                    CallingConv::PreserveAll,
                    &[],
                    &a1.spill_slots,
                    c1,
                    l1.has_calls,
                    l1.max_out_stack,
                    l1.force_fp,
                    false,
                );
                assert!(
                    !fl1.saved_gprs.contains(&Gpr::Rdx),
                    "{triple}: PreserveAll i128 return must not save/restore rdx: {:?}",
                    fl1.saved_gprs
                );

                let ctx = ModuleCtx {
                    func_syms: &func_syms,
                    data_syms: &[],
                    extern_data: &[],
                    first_free_sym: 2,
                    pic: true,
                    emit_debug: false,
                    verify_regalloc: true,
                    patchable_min_prefix: 0,
                };
                let _ = compile_module(&m, &ctx).expect("compile PreserveAll return funcs");
            }
        }
    }
}

#[cfg(test)]
mod wave3a_tests;
