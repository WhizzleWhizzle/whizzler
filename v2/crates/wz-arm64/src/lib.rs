//! Clean-room AArch64 backend for Whizzler v2 (`aarch64-apple-darwin` first).
//!
//! Pipeline per function (spec 05 Part II):
//!
//! 1. [`cfg`]: reachable machine CFG in reverse post-order with critical edges
//!    split and a loop-depth estimate.
//! 2. `isel`: `wz_ir::Function` → [`vcode::VCode`] (machine instructions over
//!    virtual registers, explicit phis) implementing `wz_regalloc::MachineFunc`.
//!    Unsupported operations fail closed with `wz-arm64: unsupported <op> (planned)`.
//! 3. `wz_regalloc::allocate` with the Apple ARM64 environment ([`regs`]).
//! 4. [`frame`] layout + `emit`: prologue/epilogue (always with a frame pointer,
//!    `___chkstk_darwin` for large frames), allocator edits, pseudo-instruction
//!    expansion, encoding through [`enc::Assembler`].
//! 5. [`unwind`]: Apple compact unwind (`UNWIND_ARM64_MODE_FRAME`) plus a DWARF
//!    CFI description of the same frame.
//!
//! The machine-code layer ([`enc`]) provides [`enc::A64Inst`], the encoder and the
//! assembler with labels, branch relaxation, literal pools and jump tables.

pub mod abi;
pub mod cfg;
mod emit;
pub mod enc;
pub mod frame;
pub mod global_asm;
mod isel;
pub mod outline;
pub mod regs;
pub mod unwind;
pub mod vcode;

pub use global_asm::{GlobalAsmExtern, GlobalAsmFunction};

use std::cmp::Reverse;
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Fast non-cryptographic deterministic hasher (FxHash) avoiding SipHash / TLS RNG
/// initialization on internal backend maps.
#[derive(Default)]
pub(crate) struct FxHasher {
    hash: u64,
}

const FX_K: u64 = 0x517c_c1b7_2722_0a95;

impl FxHasher {
    #[inline]
    fn add_to_hash(&mut self, i: u64) {
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(FX_K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let chunk = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.add_to_hash(chunk);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let chunk = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
            self.add_to_hash(chunk);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let chunk = u16::from_ne_bytes(bytes[..2].try_into().unwrap()) as u64;
            self.add_to_hash(chunk);
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add_to_hash(b as u64);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_to_hash(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_to_hash(i as u64);
    }
}

pub(crate) type FxHashMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<FxHasher>>;
pub(crate) type FxHashSet<K> = std::collections::HashSet<K, BuildHasherDefault<FxHasher>>;

/// Dense `O(1)` bitset of provably-nounwind object symbols, with a sparse fallback
/// for any symbol id beyond `DENSE_LIMIT`.
pub(crate) struct NounwindSyms {
    bits: Vec<u64>,
    overflow: FxHashSet<SymRef>,
}

impl NounwindSyms {
    const DENSE_LIMIT: usize = 1 << 20;

    fn with_max_sym(max_sym: usize) -> Self {
        let dense_len = max_sym.min(Self::DENSE_LIMIT);
        let words = dense_len.div_ceil(64);
        Self {
            bits: vec![0u64; words],
            overflow: FxHashSet::default(),
        }
    }

    #[inline]
    fn insert(&mut self, sym: SymRef) {
        let idx = sym.0 as usize;
        if idx < Self::DENSE_LIMIT {
            let word = idx >> 6;
            if word >= self.bits.len() {
                self.bits.resize(word + 1, 0);
            }
            self.bits[word] |= 1u64 << (idx & 63);
        } else {
            self.overflow.insert(sym);
        }
    }

    #[inline]
    pub(crate) fn contains(&self, sym: SymRef) -> bool {
        let idx = sym.0 as usize;
        if idx < Self::DENSE_LIMIT {
            let word = idx >> 6;
            self.bits
                .get(word)
                .is_some_and(|&w| (w & (1u64 << (idx & 63))) != 0)
        } else {
            !self.overflow.is_empty() && self.overflow.contains(&sym)
        }
    }
}

use wz_ir::{CallTarget, FuncEntry, FuncId, GlobalRef, Linkage as IrLinkage, Module, Opcode};
use wz_obj::{ObjSymbolId, RelocKind, Relocation, UnwindRecord};
use wz_patcher::jit_patch_bundle::{
    JitData, JitDataRelocation, JitFunction, JitFunctionRelocation, JitRelocationKind,
    JitRelocationTarget, build_jit_patch_bundle,
};
use wz_target::{Arch, ObjectFormat, OptLevel, Os};

use crate::enc::SymRef;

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

    /// The canonical "not implemented yet" error.
    pub(crate) fn unsupported(what: &str) -> Self {
        Self::new(format!("wz-arm64: unsupported {what} (planned)"))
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

/// Module-level inputs: object symbol ids for every function / data object.
#[derive(Clone, Debug)]
pub struct ModuleCtx<'a> {
    /// Object symbol of each `FuncId` (indexed by `FuncId::index`).
    pub func_syms: &'a [SymRef],
    /// Object symbol of each `DataId` (indexed by `DataId::index`).
    pub data_syms: &'a [SymRef],
    /// `true` for data objects that are external declarations (`extern static`):
    /// accessed through the GOT. Indexed by `DataId::index`; missing entries mean
    /// "defined here".
    pub extern_data: &'a [bool],
    /// First object symbol id that is free for runtime helpers (`memcpy`,
    /// `___chkstk_darwin`, ...). Helper symbols are allocated upward from here
    /// unless the module already declares a function of that name.
    pub first_free_sym: u32,
    /// Position-independent code (Mach-O code is always PIC; recorded for identity).
    pub pic: bool,
    /// Debug info requested (line tables are not produced yet).
    pub emit_debug: bool,
    /// Force the regalloc verifier even in release builds.
    pub verify_regalloc: bool,
    /// Emit DWARF CFI (`UNWIND_ARM64_MODE_DWARF`) instead of compact unwind.
    pub force_dwarf_unwind: bool,
    /// Minimum patchable entry prefix in bytes (`0` = disabled; `>= 4` ensures a
    /// patchable instruction prefix at every function entry).
    pub patchable_min_prefix: usize,
    /// Enable post-emission tail outlining for code-size optimization (`-Os`/`-Oz`).
    pub outline_size_opt: bool,
}

/// Machine code of one defined function.
#[derive(Clone, Debug)]
pub struct CompiledFunction {
    /// The function.
    pub func: FuncId,
    /// Encoded instructions (always at least one 4-byte instruction).
    pub bytes: Vec<u8>,
    /// Relocations against object symbols.
    pub relocs: Vec<Relocation>,
    /// Required alignment.
    pub align: u32,
    /// Unwind description.
    pub unwind: UnwindRecord,
    /// Resolved `(wz_ir::InstId::raw(), byte_offset)` pairs when `ModuleCtx::emit_debug` is true.
    pub inst_offsets: Vec<(u32, u32)>,
}

/// An undefined helper symbol introduced by the backend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HelperExtern {
    pub sym: SymRef,
    /// Symbol name without the Mach-O leading underscore (e.g. `memcpy`).
    pub name: String,
}

/// A backend-outlined local helper function (repeated epilogue or noreturn tail).
#[derive(Clone, Debug)]
pub struct OutlinedFunction {
    pub sym: SymRef,
    pub name: String,
    pub bytes: Vec<u8>,
    pub relocs: Vec<Relocation>,
    pub align: u32,
    pub unwind: UnwindRecord,
}

/// Result of [`compile_module`].
#[derive(Clone, Debug)]
pub struct CompiledModule {
    /// One entry per `module.functions` element, in order.
    pub functions: Vec<CompiledFunction>,
    /// Helper symbols that must be declared as undefined externals.
    pub helper_externs: Vec<HelperExtern>,
    /// Backend-outlined local functions emitted under `outline_size_opt` or cold-tail outlining at `-O2`/`-O3`.
    pub outlined_functions: Vec<OutlinedFunction>,
    /// Functions assembled from module-level `global_asm!` blocks.
    pub global_asm_functions: Vec<GlobalAsmFunction>,
    /// Additional external symbols referenced solely by `global_asm!` (`verbatim_name: true`).
    pub global_asm_externs: Vec<GlobalAsmExtern>,
}

pub use isel::Helper as HelperEntry;

/// Read-only symbol and compilation metadata passed to [`MonoBodyHook`] per function.
pub struct MonoSymContext<'a> {
    pub module: &'a Module,
    pub func_syms: &'a [SymRef],
    pub data_syms: &'a [SymRef],
    pub extern_data: &'a [bool],
    pub helpers: &'a [HelperEntry],
    pub copy_dyn_32_sym: Option<SymRef>,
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
/// [`compile_module_with_opt_mono_cache_and_threads`], zero canonicalization or cache overhead
/// is incurred.
pub trait MonoBodyHook: Sync {
    /// Attempts to retrieve and rebind a cached [`CompiledFunction`] for `func`.
    fn lookup(
        &self,
        ctx: &MonoSymContext<'_>,
        func: &wz_ir::Function,
    ) -> MonoLookup<CompiledFunction>;

    /// Extracts and stores a freshly compiled [`CompiledFunction`] template for `func`
    /// using the opaque token returned by [`Self::lookup`] on miss.
    fn store(
        &self,
        ctx: &MonoSymContext<'_>,
        func: &wz_ir::Function,
        compiled: &CompiledFunction,
        miss_token: Box<dyn std::any::Any>,
    );
}

/// Compiles every defined function of `module` to AArch64 machine code on a single thread
/// using default optimization settings.
pub fn compile_module(module: &Module, ctx: &ModuleCtx<'_>) -> Result<CompiledModule, CodegenError> {
    compile_module_with_opt_mono_cache_and_threads(module, ctx, OptLevel::Default, None, 1)
}

/// Compiles every defined function of `module` to AArch64 machine code at `opt_level` on a
/// single thread.
pub fn compile_module_with_opt(
    module: &Module,
    ctx: &ModuleCtx<'_>,
    opt_level: OptLevel,
) -> Result<CompiledModule, CodegenError> {
    compile_module_with_opt_mono_cache_and_threads(module, ctx, opt_level, None, 1)
}

/// Compiles every defined function of `module` to AArch64 machine code using up to `threads`
/// worker threads while guaranteeing bit-identical output regardless of thread count.
pub fn compile_module_with_threads(
    module: &Module,
    ctx: &ModuleCtx<'_>,
    threads: usize,
) -> Result<CompiledModule, CodegenError> {
    compile_module_with_opt_mono_cache_and_threads(module, ctx, OptLevel::Default, None, threads)
}

/// Compiles every defined function of `module` to AArch64 machine code at `opt_level` using
/// up to `threads` worker threads while guaranteeing bit-identical output.
/// At `OptLevel::None`, skips backend DAG fusion, dominator/loop-depth analysis,
/// shrink-wrapping, and post-index peephole passes for fast `-O0` compilation.
pub fn compile_module_with_opt_and_threads(
    module: &Module,
    ctx: &ModuleCtx<'_>,
    opt_level: OptLevel,
    threads: usize,
) -> Result<CompiledModule, CodegenError> {
    compile_module_with_opt_mono_cache_and_threads(module, ctx, opt_level, None, threads)
}

/// Compiles every defined function of `module` to AArch64 machine code at `opt_level` with an
/// optional per-function post-optimization [`MonoBodyHook`] and up to `threads` worker threads.
pub fn compile_module_with_opt_mono_cache_and_threads(
    module: &Module,
    ctx: &ModuleCtx<'_>,
    opt_level: OptLevel,
    mono_cache: Option<&dyn MonoBodyHook>,
    threads: usize,
) -> Result<CompiledModule, CodegenError> {
    compile_module_with_opt_mono_cache_threads_and_nounwind(
        module,
        ctx,
        opt_level,
        mono_cache,
        threads,
        None,
    )
}

/// Compiles every defined function of `module` to AArch64 machine code at `opt_level` with an
/// optional per-function post-optimization [`MonoBodyHook`], up to `threads` worker threads, and
/// an optional cross-partition set of provably-nounwind external symbol names.
pub fn compile_module_with_opt_mono_cache_threads_and_nounwind(
    module: &Module,
    ctx: &ModuleCtx<'_>,
    opt_level: OptLevel,
    mono_cache: Option<&dyn MonoBodyHook>,
    threads: usize,
    extern_nounwind: Option<&rustc_hash::FxHashSet<String>>,
) -> Result<CompiledModule, CodegenError> {
    if module.target.arch != Arch::AArch64
        || !matches!(module.target.os, Os::MacOs | Os::Linux | Os::Windows)
    {
        return Err(CodegenError::unsupported(&format!(
            "target `{}` (expected aarch64 macOS/Linux/Windows)",
            module.target
        )));
    }
    if ctx.func_syms.len() < module.func_index.len() || ctx.data_syms.len() < module.data_objects.len() {
        return Err(CodegenError::new("wz-arm64: symbol tables shorter than the module".into()));
    }
    let mi = isel::ModuleInfo::new(module, ctx);
    let skip_nounwind = matches!(opt_level, OptLevel::None | OptLevel::Less);
    let nounwind_syms = if skip_nounwind {
        None
    } else {
        let nounwind_by_fid = compute_nounwind_by_func_id(module, extern_nounwind);
        let max_sym = (mi.next_free_sym as usize).max(mi.func_syms.len());
        let mut syms = NounwindSyms::with_max_sym(max_sym);
        for (fid_idx, &is_nw) in nounwind_by_fid.iter().enumerate() {
            if is_nw {
                syms.insert(mi.func_syms[fid_idx]);
            }
        }
        for h in [
            isel::HelperId::Memcpy,
            isel::HelperId::Memmove,
            isel::HelperId::Memset,
            isel::HelperId::Chkstk,
        ] {
            let slot = &mi.helpers[h as usize];
            if !slot.declared_by_module {
                syms.insert(slot.sym);
            }
        }
        if let Some(copy_sym) = mi.copy_dyn_32_sym {
            syms.insert(copy_sym);
        }
        Some(syms)
    };
    let nounwind_ref = nounwind_syms.as_ref();
    let noreturn_panic_syms = if matches!(opt_level, OptLevel::Default | OptLevel::Aggressive)
        && ctx.patchable_min_prefix == 0
    {
        let mut set = FxHashSet::default();
        for ext in &module.extern_funcs {
            if !matches!(
                ext.linkage,
                IrLinkage::WeakAny | IrLinkage::LinkOnceAny | IrLinkage::Common
            ) && is_known_noreturn_panic_symbol(&ext.name)
            {
                set.insert(mi.func_syms[ext.id.index()].0);
            }
        }
        for f in &module.functions {
            if !matches!(
                f.meta.linkage,
                IrLinkage::WeakAny
                    | IrLinkage::LinkOnceAny
                    | IrLinkage::WeakOdr
                    | IrLinkage::LinkOnceOdr
                    | IrLinkage::Common
                    | IrLinkage::AvailableExternally
            ) && is_known_noreturn_panic_symbol(&f.name)
                && !f
                    .insts
                    .iter()
                    .any(|i| matches!(i.op, wz_ir::Opcode::Return | wz_ir::Opcode::TailCall))
            {
                set.insert(mi.func_syms[f.id.index()].0);
            }
        }
        Some(set)
    } else {
        None
    };
    let noreturn_ref = noreturn_panic_syms.as_ref();
    let prepared_env = cached_prepared_env(module.target.os)?;
    // Disable mono_cache when `-Os`/`-Oz` tail outlining is active so outlining always
    // receives full per-function `OutlineFuncMeta`. At `-O2`/`-O3`, keep mono_cache active:
    // cache hits carry `code_end = 0` so cold-tail outlining safely skips them while still
    // outlining freshly compiled functions after `mono_cache.store`.
    let active_hook = if ctx.outline_size_opt { None } else { mono_cache };
    let sym_ctx = MonoSymContext {
        module,
        func_syms: mi.func_syms,
        data_syms: mi.data_syms,
        extern_data: mi.extern_data,
        helpers: &mi.helpers,
        copy_dyn_32_sym: mi.copy_dyn_32_sym,
        pic: ctx.pic,
        emit_debug: ctx.emit_debug,
        patchable_min_prefix: ctx.patchable_min_prefix,
    };
    let fn_count = module.functions.len();
    let total_insts: usize = module.functions.iter().map(|f| f.insts.len()).sum();
    let use_parallel = threads > 1 && fn_count >= 16 && total_insts >= 4096;

    let mut functions = Vec::with_capacity(fn_count);
    let mut outline_metas = Vec::with_capacity(fn_count);

    let compile_or_cached =
        |f: &wz_ir::Function,
         alloc: &mut wz_regalloc::AllocOutput,
         o0_scratch: &mut wz_regalloc::O0Scratch,
         lower_scratch: &mut isel::LowerScratch,
         asm_scratch: &mut enc::asm::AsmScratch|
         -> Result<(CompiledFunction, outline::OutlineFuncMeta), CodegenError> {
            let miss_token = if let Some(hook) = active_hook {
                match hook.lookup(&sym_ctx, f) {
                    MonoLookup::Hit(mut cf) => {
                        cf.func = f.id;
                        return Ok((cf, outline::OutlineFuncMeta::default()));
                    }
                    MonoLookup::Miss(tok) => tok,
                }
            } else {
                None
            };
            let (cf, meta) = compile_one(
                &mi,
                prepared_env,
                f,
                ctx,
                opt_level,
                nounwind_ref,
                noreturn_ref,
                alloc,
                o0_scratch,
                lower_scratch,
                asm_scratch,
            )
            .map_err(|e| e.in_function(&f.name))?;
            if let (Some(hook), Some(tok)) = (active_hook, miss_token) {
                hook.store(&sym_ctx, f, &cf, tok);
            }
            Ok((cf, meta))
        };

    if !use_parallel {
        let mut alloc = wz_regalloc::AllocOutput::default();
        let mut o0_scratch = wz_regalloc::O0Scratch::default();
        let mut lower_scratch = isel::LowerScratch::default();
        let mut asm_scratch = enc::asm::AsmScratch::default();
        for f in &module.functions {
            let (cf, meta) = compile_or_cached(
                f,
                &mut alloc,
                &mut o0_scratch,
                &mut lower_scratch,
                &mut asm_scratch,
            )?;
            functions.push(cf);
            outline_metas.push(meta);
        }
    } else {
        let workers = (total_insts / 2048).clamp(1, threads).min(fn_count);
        let mut work_order: Vec<usize> = (0..fn_count).collect();
        work_order.sort_by_key(|&fi| (Reverse(module.functions[fi].insts.len()), fi));
        let next_idx = AtomicUsize::new(0);

        let work_ref = &work_order;
        let next_ref = &next_idx;
        let compile_ref = &compile_or_cached;

        type WorkerBatch =
            Vec<(usize, Result<(CompiledFunction, outline::OutlineFuncMeta), CodegenError>)>;
        let worker_batches: Vec<WorkerBatch> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers.saturating_sub(1));
            for _ in 0..workers.saturating_sub(1) {
                handles.push(scope.spawn(move || {
                    let mut local = Vec::new();
                    let mut alloc = wz_regalloc::AllocOutput::default();
                    let mut o0_scratch = wz_regalloc::O0Scratch::default();
                    let mut lower_scratch = isel::LowerScratch::default();
                    let mut asm_scratch = enc::asm::AsmScratch::default();
                    loop {
                        let pos = next_ref.fetch_add(1, Ordering::Relaxed);
                        if pos >= work_ref.len() {
                            break;
                        }
                        let fi = work_ref[pos];
                        let f = &module.functions[fi];
                        let res = compile_ref(
                            f,
                            &mut alloc,
                            &mut o0_scratch,
                            &mut lower_scratch,
                            &mut asm_scratch,
                        );
                        local.push((fi, res));
                    }
                    local
                }));
            }

            let mut local = Vec::new();
            let mut alloc = wz_regalloc::AllocOutput::default();
            let mut o0_scratch = wz_regalloc::O0Scratch::default();
            let mut lower_scratch = isel::LowerScratch::default();
            let mut asm_scratch = enc::asm::AsmScratch::default();
            loop {
                let pos = next_ref.fetch_add(1, Ordering::Relaxed);
                if pos >= work_ref.len() {
                    break;
                }
                let fi = work_ref[pos];
                let f = &module.functions[fi];
                let res = compile_ref(
                    f,
                    &mut alloc,
                    &mut o0_scratch,
                    &mut lower_scratch,
                    &mut asm_scratch,
                );
                local.push((fi, res));
            }

            let mut all = Vec::with_capacity(workers);
            all.push(local);
            for h in handles {
                all.push(h.join().expect("wz-arm64 codegen worker panicked"));
            }
            all
        });

        let mut ordered: Vec<Option<Result<(CompiledFunction, outline::OutlineFuncMeta), CodegenError>>> =
            (0..fn_count).map(|_| None).collect();
        for batch in worker_batches {
            for (fi, res) in batch {
                ordered[fi] = Some(res);
            }
        }
        for slot in ordered {
            let (cf, meta) = slot.expect("missing compiled arm64 function result")?;
            functions.push(cf);
            outline_metas.push(meta);
        }
    }

    let mut next_sym = mi.next_free_sym;
    let mut outlined_functions = if ctx.outline_size_opt {
        outline::outline_module_tails(
            &mut functions,
            &outline_metas,
            module.target.object_format(),
            &mut next_sym,
            ctx.patchable_min_prefix,
        )
    } else if let Some(ref noreturn_panic_syms) = noreturn_panic_syms {
        let mut no_stack_arg_syms = FxHashSet::default();
        for ext in &module.extern_funcs {
            if !ext.sig.variadic
                && abi::plan_args_for_os(
                    module.target.os,
                    &ext.sig,
                    &ext.sig.params,
                    ext.sig.params.len(),
                )
                .is_ok_and(|p| p.stack_size == 0)
            {
                no_stack_arg_syms.insert(mi.func_syms[ext.id.index()].0);
            }
        }
        for f in &module.functions {
            if !f.sig.variadic
                && abi::plan_args_for_os(
                    module.target.os,
                    &f.sig,
                    &f.sig.params,
                    f.sig.params.len(),
                )
                .is_ok_and(|p| p.stack_size == 0)
            {
                no_stack_arg_syms.insert(mi.func_syms[f.id.index()].0);
            }
        }
        outline::outline_module_cold_tails_with_syms(
            &mut functions,
            &outline_metas,
            module.target.object_format(),
            &mut next_sym,
            0,
            noreturn_panic_syms,
            &no_stack_arg_syms,
        )
    } else {
        Vec::new()
    };
    if let Some(copy_sym) = mi.copy_dyn_32_sym
        && (functions
            .iter()
            .any(|cf| cf.relocs.iter().any(|r| r.symbol.0 == copy_sym.0))
            || outlined_functions
                .iter()
                .any(|of| of.relocs.iter().any(|r| r.symbol.0 == copy_sym.0)))
    {
        let stub = emit::emit_copy_dyn_32_stub(
            module.target.object_format(),
            copy_sym,
            mi.helper(isel::HelperId::Memcpy),
        )?;
        outlined_functions.push(stub);
    }

    let (global_asm_functions, global_asm_externs) = global_asm::assemble_global_asm(
        module,
        ctx.func_syms,
        ctx.data_syms,
        &mut next_sym,
    )?;

    let mut used_helper_mask = 0u64;
    let helper_base = ctx.first_free_sym;
    let helper_end = mi.next_free_sym;
    let mark_sym = |mask: &mut u64, sym_id: u32| {
        if sym_id >= helper_base && sym_id < helper_end {
            let bit = (sym_id - helper_base) as usize;
            if bit < 64 {
                *mask |= 1u64 << bit;
            }
        }
    };
    let mark_unwind = |mask: &mut u64, u: &UnwindRecord| {
        match u {
            UnwindRecord::DwarfCfi {
                personality, lsda, ..
            }
            | UnwindRecord::MachoCompact {
                personality, lsda, ..
            } => {
                if let Some(p) = personality {
                    mark_sym(mask, p.0);
                }
                if let Some(l) = lsda {
                    for s in l.type_table.iter().flatten() {
                        mark_sym(mask, s.0);
                    }
                }
            }
            UnwindRecord::WinArm64Unwind { handler, .. }
            | UnwindRecord::Win64Unwind { handler, .. } => {
                if let Some(h) = handler {
                    mark_sym(mask, h.0);
                }
            }
        }
    };
    for f in &functions {
        for r in &f.relocs {
            mark_sym(&mut used_helper_mask, r.symbol.0);
        }
        mark_unwind(&mut used_helper_mask, &f.unwind);
    }
    for o in &outlined_functions {
        for r in &o.relocs {
            mark_sym(&mut used_helper_mask, r.symbol.0);
        }
        mark_unwind(&mut used_helper_mask, &o.unwind);
    }
    for g in &global_asm_functions {
        for r in &g.relocs {
            mark_sym(&mut used_helper_mask, r.symbol.0);
        }
    }
    let mut helper_externs = Vec::new();
    for h in mi.helpers.iter() {
        if h.declared_by_module {
            continue;
        }
        let bit = h.sym.0.checked_sub(helper_base).map(|d| d as usize);
        let used = bit.is_some_and(|b| b < 64 && (used_helper_mask & (1u64 << b)) != 0);
        if used {
            helper_externs.push(HelperExtern {
                sym: h.sym,
                name: h.name.to_owned(),
            });
        }
    }
    Ok(CompiledModule {
        functions,
        helper_externs,
        outlined_functions,
        global_asm_functions,
        global_asm_externs,
    })
}

fn map_obj_reloc_to_jit(kind: RelocKind) -> Result<JitRelocationKind, CodegenError> {
    match kind {
        RelocKind::Arm64Call26 | RelocKind::Arm64Branch26 | RelocKind::CoffArm64Branch26 => {
            Ok(JitRelocationKind::Arm64Call26)
        }
        RelocKind::Arm64Page21 | RelocKind::CoffArm64PageBaseRel21 => {
            Ok(JitRelocationKind::Arm64Page21)
        }
        RelocKind::Arm64PageOff12
        | RelocKind::Arm64PageOff12LdSt1
        | RelocKind::Arm64PageOff12LdSt2
        | RelocKind::Arm64PageOff12LdSt4
        | RelocKind::Arm64PageOff12LdSt8
        | RelocKind::Arm64PageOff12LdSt16
        | RelocKind::CoffArm64PageOffset12A
        | RelocKind::CoffArm64PageOffset12L => Ok(JitRelocationKind::Arm64PageOff12),
        RelocKind::Arm64GotLoadPage21 => Ok(JitRelocationKind::Arm64GotPage21),
        RelocKind::Arm64GotLoadPageOff12 => Ok(JitRelocationKind::Arm64GotPageOff12),
        RelocKind::Abs64 | RelocKind::CoffAddr64 => Ok(JitRelocationKind::Absolute64),
        other => Err(CodegenError::unsupported(&format!(
            "JIT patch bundle relocation {other:?}"
        ))),
    }
}

/// Compiles `module` with a patchable entry (`>= 4` bytes) and serializes all
/// functions, outlined helpers, data objects, and relocations into a `WJ1\0`
/// [`wz_patcher::jit_patch_bundle`] payload.
pub fn compile_module_to_jit_bundle(
    module: &Module,
    ctx: &ModuleCtx<'_>,
) -> Result<Vec<u8>, CodegenError> {
    let mut jit_ctx = ctx.clone();
    jit_ctx.patchable_min_prefix = ctx.patchable_min_prefix.max(4);
    let compiled = compile_module(module, &jit_ctx)?;

    // Build symbol-id -> bundle target lookup table.
    enum OwnedTarget {
        Function(u32),
        Data(u32),
        External(String),
    }
    let mut sym_targets: FxHashMap<u32, OwnedTarget> = FxHashMap::default();

    // Defined functions occupy bundle function indices `0..compiled.functions.len()`.
    for (bundle_idx, cf) in compiled.functions.iter().enumerate() {
        let sym_id = ctx.func_syms[cf.func.index()].0;
        sym_targets.insert(sym_id, OwnedTarget::Function(bundle_idx as u32));
    }
    // Outlined local functions follow at `compiled.functions.len()..`.
    let outlined_base = compiled.functions.len() as u32;
    for (i, of) in compiled.outlined_functions.iter().enumerate() {
        sym_targets.insert(of.sym.0, OwnedTarget::Function(outlined_base + i as u32));
    }
    // External functions from module.
    for (idx, entry) in module.func_index.iter().enumerate() {
        if let FuncEntry::Extern(ei) = *entry {
            let ext = &module.extern_funcs[ei as usize];
            sym_targets.insert(
                ctx.func_syms[idx].0,
                OwnedTarget::External(ext.name.clone()),
            );
        }
    }
    // Backend helper externs.
    for h in &compiled.helper_externs {
        sym_targets.insert(h.sym.0, OwnedTarget::External(h.name.clone()));
    }
    // Data objects: defined non-extern data objects get bundle data indices; extern data -> External.
    let mut defined_data_indices: Vec<usize> = Vec::new();
    for (idx, d) in module.data_objects.iter().enumerate() {
        let is_extern = ctx.extern_data.get(idx).copied().unwrap_or(false);
        let sym_id = ctx.data_syms[idx].0;
        if is_extern {
            sym_targets.insert(sym_id, OwnedTarget::External(d.name.clone()));
        } else {
            let bundle_didx = defined_data_indices.len() as u32;
            defined_data_indices.push(idx);
            sym_targets.insert(sym_id, OwnedTarget::Data(bundle_didx));
        }
    }

    let resolve = |sym_id: u32| -> Result<JitRelocationTarget<'_>, CodegenError> {
        match sym_targets.get(&sym_id) {
            Some(OwnedTarget::Function(i)) => Ok(JitRelocationTarget::Function(*i)),
            Some(OwnedTarget::Data(i)) => Ok(JitRelocationTarget::Data(*i)),
            Some(OwnedTarget::External(name)) => Ok(JitRelocationTarget::External(name.as_str())),
            None => Err(CodegenError::new(format!(
                "wz-arm64: unresolved symbol id {sym_id} in JIT patch bundle"
            ))),
        }
    };

    let mut jit_datas: Vec<JitData<'_>> = Vec::with_capacity(defined_data_indices.len());
    for &idx in &defined_data_indices {
        let d = &module.data_objects[idx];
        let mut relocations = Vec::with_capacity(d.relocs.len());
        for r in &d.relocs {
            let sym_id = match r.target {
                GlobalRef::Func(fid) => ctx.func_syms[fid.index()].0,
                GlobalRef::Data(did) => ctx.data_syms[did.index()].0,
            };
            relocations.push(JitDataRelocation {
                offset: r.offset,
                target: resolve(sym_id)?,
                addend: r.addend,
            });
        }
        jit_datas.push(JitData {
            alignment: d.align.max(1).next_power_of_two(),
            bytes: &d.bytes,
            relocations,
        });
    }

    let mut jit_funcs: Vec<JitFunction<'_>> =
        Vec::with_capacity(compiled.functions.len() + compiled.outlined_functions.len());
    for cf in &compiled.functions {
        let f = module
            .defined_func(cf.func)
            .ok_or_else(|| CodegenError::new("wz-arm64: missing defined func in module".into()))?;
        let mut relocations = Vec::with_capacity(cf.relocs.len());
        for r in &cf.relocs {
            relocations.push(JitFunctionRelocation {
                offset: r.offset,
                kind: map_obj_reloc_to_jit(r.kind)?,
                target: resolve(r.symbol.0)?,
                addend: r.addend,
            });
        }
        let exported = !matches!(f.meta.linkage, IrLinkage::Internal | IrLinkage::Private);
        jit_funcs.push(JitFunction {
            name: &f.name,
            exported,
            code: &cf.bytes,
            relocations,
        });
    }
    for of in &compiled.outlined_functions {
        let mut relocations = Vec::with_capacity(of.relocs.len());
        for r in &of.relocs {
            relocations.push(JitFunctionRelocation {
                offset: r.offset,
                kind: map_obj_reloc_to_jit(r.kind)?,
                target: resolve(r.symbol.0)?,
                addend: r.addend,
            });
        }
        jit_funcs.push(JitFunction {
            name: &of.name,
            exported: false,
            code: &of.bytes,
            relocations,
        });
    }

    Ok(build_jit_patch_bundle(&jit_funcs, &jit_datas))
}

fn cached_prepared_env(os: Os) -> Result<&'static wz_regalloc::PreparedEnv, CodegenError> {
    static MACOS: OnceLock<Result<wz_regalloc::PreparedEnv, String>> = OnceLock::new();
    static LINUX: OnceLock<Result<wz_regalloc::PreparedEnv, String>> = OnceLock::new();
    static WINDOWS: OnceLock<Result<wz_regalloc::PreparedEnv, String>> = OnceLock::new();
    let slot = match os {
        Os::MacOs => &MACOS,
        Os::Linux => &LINUX,
        Os::Windows => &WINDOWS,
    };
    match slot.get_or_init(|| {
        wz_regalloc::PreparedEnv::new(regs::env_for_os(os)).map_err(|e| e.to_string())
    }) {
        Ok(env) => Ok(env),
        Err(msg) => Err(CodegenError::new(format!(
            "wz-arm64: invalid regalloc env: {msg}"
        ))),
    }
}

#[inline]
fn is_extern_nounwind(
    name: &str,
    extern_nounwind: Option<&rustc_hash::FxHashSet<String>>,
) -> bool {
    is_known_nounwind_symbol(name) || extern_nounwind.is_some_and(|set| set.contains(name))
}

/// Returns `true` for external symbols known never to unwind via Itanium EH.
fn is_known_nounwind_symbol(name: &str) -> bool {
    let stripped = name.strip_prefix('_').unwrap_or(name);
    if matches!(
        name,
        "___chkstk_darwin"
            | "__chkstk_darwin"
            | "__chkstk"
            | "_Unwind_GetIP"
            | "__wz_copy_dyn_32"
            | "_exit"
            | "__exit"
            | "__rust_alloc"
            | "__rust_dealloc"
            | "__rust_realloc"
            | "__rust_alloc_zeroed"
            | "___rust_alloc"
            | "___rust_dealloc"
            | "___rust_realloc"
            | "___rust_alloc_zeroed"
    ) || matches!(
        stripped,
        "memcpy"
            | "memmove"
            | "memset"
            | "memcmp"
            | "bcmp"
            | "memchr"
            | "memrchr"
            | "strlen"
            | "strnlen"
            | "strcmp"
            | "strncmp"
            | "strchr"
            | "strrchr"
            | "bzero"
            | "bcopy"
            | "malloc"
            | "calloc"
            | "realloc"
            | "free"
            | "abort"
            | "pthread_self"
            | "getpid"
            | "clock_gettime"
            | "mach_absolute_time"
            | "panic_in_cleanup"
            | "panic_cannot_unwind"
    ) {
        return true;
    }
    // Match exact mangled `core::panicking::{panic_in_cleanup,panic_cannot_unwind}`
    // symbols (never arbitrary substrings like `__rust_alloc_error_handler`).
    name.contains("4core9panicking")
        && (name.contains("16panic_in_cleanup") || name.contains("19panic_cannot_unwind"))
}

/// Parses a length-prefixed Rust identifier segment (`<decimal_len><bytes>`) from `s`.
fn parse_len_prefixed_ident(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let mut len = 0usize;
    let mut digits = 0usize;
    while digits < bytes.len() && bytes[digits].is_ascii_digit() {
        len = len.checked_mul(10)?.checked_add((bytes[digits] - b'0') as usize)?;
        digits += 1;
    }
    if digits == 0 || len == 0 {
        return None;
    }
    let rest = &s[digits..];
    if rest.len() < len || !rest.is_char_boundary(len) {
        return None;
    }
    Some((&rest[..len], &rest[len..]))
}

/// Strictly parses the defining `(crate, mod1, mod2_opt, fn_name)` path of a Rust symbol
/// (v0 `_R`/`__R`, legacy `_ZN`/`__ZN`, or unmangled `core::...`/`alloc::...`), never
/// scanning inside generic type arguments.
fn parse_rust_panic_path(name: &str) -> Option<(&str, &str, Option<&str>, &str)> {
    let s = name.strip_prefix('_').unwrap_or(name);
    if let Some(mut v0) = s.strip_prefix("_R") {
        // Optional generic instantiation prefix `I`.
        if let Some(after_i) = v0.strip_prefix('I') {
            v0 = after_i;
        }
        // Defining item must be a value `Nv` nested under 1 or 2 `Nt` modules inside crate `Cs`.
        v0 = v0.strip_prefix("Nv")?;
        let mut nt_count = 0usize;
        while let Some(after_nt) = v0.strip_prefix("Nt") {
            nt_count += 1;
            v0 = after_nt;
            if nt_count > 2 {
                return None;
            }
        }
        if nt_count == 0 {
            return None;
        }
        v0 = v0.strip_prefix("Cs")?;
        // Skip base-62 crate disambiguator up to `_`.
        let us = v0.find('_')?;
        let after_dis = &v0[us + 1..];
        let (krate, r1) = parse_len_prefixed_ident(after_dis)?;
        let (mod1, r2) = parse_len_prefixed_ident(r1)?;
        if nt_count == 1 {
            let (fn_name, _) = parse_len_prefixed_ident(r2)?;
            return Some((krate, mod1, None, fn_name));
        }
        let (mod2, r3) = parse_len_prefixed_ident(r2)?;
        let (fn_name, _) = parse_len_prefixed_ident(r3)?;
        return Some((krate, mod1, Some(mod2), fn_name));
    }
    if let Some(leg) = s.strip_prefix("_ZN") {
        let (krate, r1) = parse_len_prefixed_ident(leg)?;
        let (mod1, r2) = parse_len_prefixed_ident(r1)?;
        let (s3, r3) = parse_len_prefixed_ident(r2)?;
        if r3.starts_with("17h") || r3 == "E" {
            return Some((krate, mod1, None, s3));
        }
        let (s4, r4) = parse_len_prefixed_ident(r3)?;
        if r4.starts_with("17h") || r4 == "E" {
            return Some((krate, mod1, Some(s3), s4));
        }
        return None;
    }
    // Unmangled path (e.g. unit tests / synthetic symbols): strip any generic suffix `<...>`.
    let head = name.split('<').next()?;
    let mut parts = head.split("::");
    let krate = parts.next()?;
    let mod1 = parts.next()?;
    let third = parts.next()?;
    match parts.next() {
        None => Some((krate, mod1, None, third)),
        Some(fourth) if parts.next().is_none() => Some((krate, mod1, Some(third), fourth)),
        _ => None,
    }
}

/// Returns `true` when `name` is a known Rust/C `-> !` noreturn panic or abort symbol.
/// These functions may unwind under `panic=unwind`, so callers must still preserve LSDA
/// call-site metadata covering the outlined `bl __wz_out_*` site.
fn is_known_noreturn_panic_symbol(name: &str) -> bool {
    let stripped = name.strip_prefix('_').unwrap_or(name);
    if matches!(
        stripped,
        "abort"
            | "rust_begin_unwind"
            | "__rust_start_panic"
            | "__rust_alloc_error_handler"
            | "___rust_alloc_error_handler"
            | "panic_in_cleanup"
            | "panic_cannot_unwind"
    ) {
        return true;
    }
    let Some((krate, mod1, mod2, fn_name)) = parse_rust_panic_path(name) else {
        return false;
    };
    match (krate, mod1, mod2, fn_name) {
        (
            "core" | "std",
            "panicking",
            None,
            "panic"
            | "panic_in_cleanup"
            | "panic_cannot_unwind"
            | "panic_bounds_check"
            | "panic_nounwind_fmt"
            | "panic_nounwind"
            | "panic_explicit"
            | "panic_fmt"
            | "assert_failed"
            | "panic_misaligned_pointer_dereference",
        ) => true,
        ("core" | "std", "panicking", Some("panic_const"), f) => f.starts_with("panic_const_"),
        (
            "core" | "std",
            "slice",
            Some("index"),
            "slice_index_fail"
            | "slice_start_index_len_fail"
            | "slice_end_index_len_fail"
            | "slice_index_order_fail"
            | "slice_start_index_fail"
            | "slice_end_index_fail",
        ) => true,
        ("core" | "std", "str", None, "slice_error_fail" | "slice_error_fail_rt") => true,
        (
            "core" | "std",
            "option" | "result",
            None,
            "unwrap_failed" | "expect_failed" | "unwrap_none_failed" | "expect_none_failed",
        ) => true,
        ("alloc", "alloc", None, "handle_alloc_error") => true,
        ("alloc", "raw_vec", None, "capacity_overflow") => true,
        _ => false,
    }
}

/// Computes the exact, conservative set of defined functions in `module` that can
/// never unwind (fixed-point via reverse-call-graph worklist in `O(V + E)` time),
/// indexed by defined-function index (`0..module.functions.len()`).
fn compute_nounwind_funcs(
    module: &Module,
    extern_nounwind: Option<&rustc_hash::FxHashSet<String>>,
) -> Vec<bool> {
    let n = module.functions.len();
    let mut nounwind = vec![true; n];
    let mut callers: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut worklist: Vec<usize> = Vec::new();

    for (di, f) in module.functions.iter().enumerate() {
        if matches!(
            f.meta.linkage,
            IrLinkage::WeakAny | IrLinkage::LinkOnceAny | IrLinkage::Common
        ) {
            nounwind[di] = false;
            worklist.push(di);
            continue;
        }
        let mut ok = true;
        for inst in &f.insts {
            match inst.op {
                Opcode::Resume | Opcode::Invoke | Opcode::IndirectCall => {
                    ok = false;
                    break;
                }
                Opcode::InlineAsm => {
                    if f.aux_asm
                        .get(inst.aux as usize)
                        .is_none_or(|a| a.options.may_unwind)
                    {
                        ok = false;
                        break;
                    }
                }
                Opcode::Call | Opcode::TailCall => {
                    let Some(cd) = f.aux_calls.get(inst.aux as usize) else {
                        ok = false;
                        break;
                    };
                    let CallTarget::Direct(target_fid) = cd.target else {
                        ok = false;
                        break;
                    };
                    match module.func_index.get(target_fid.index()).copied() {
                        Some(FuncEntry::Defined(callee_di)) => {
                            let ci = callee_di as usize;
                            if ci >= n {
                                ok = false;
                                break;
                            }
                            if ci != di {
                                callers[ci].push(di);
                            }
                        }
                        Some(FuncEntry::Extern(ei)) => {
                            if !module.extern_funcs.get(ei as usize).is_some_and(|e| {
                                !matches!(
                                    e.linkage,
                                    IrLinkage::WeakAny | IrLinkage::LinkOnceAny | IrLinkage::Common
                                ) && is_extern_nounwind(&e.name, extern_nounwind)
                            }) {
                                ok = false;
                                break;
                            }
                        }
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                _ => {}
            }
        }
        if !ok {
            nounwind[di] = false;
            worklist.push(di);
        }
    }

    while let Some(bad) = worklist.pop() {
        for &caller in &callers[bad] {
            if nounwind[caller] {
                nounwind[caller] = false;
                worklist.push(caller);
            }
        }
    }

    nounwind
}

/// Returns a `FuncId`-indexed bitvec matching the exact set of defined and external
/// functions that [`compile_module_with_opt_mono_cache_threads_and_nounwind`] inserts
/// into `nounwind_syms` (transitively proved local functions plus non-interposable
/// known/external `nounwind` declarations).
pub fn compute_nounwind_by_func_id(
    module: &Module,
    extern_nounwind: Option<&rustc_hash::FxHashSet<String>>,
) -> Vec<bool> {
    let mut by_fid = vec![false; module.func_index.len()];
    let nounwind_funcs = compute_nounwind_funcs(module, extern_nounwind);
    for (di, &is_nw) in nounwind_funcs.iter().enumerate() {
        if is_nw {
            let idx = module.functions[di].id.index();
            if idx < by_fid.len() {
                by_fid[idx] = true;
            }
        }
    }
    for ext in &module.extern_funcs {
        if !matches!(
            ext.linkage,
            IrLinkage::WeakAny | IrLinkage::LinkOnceAny | IrLinkage::Common
        ) && is_extern_nounwind(&ext.name, extern_nounwind)
        {
            let idx = ext.id.index();
            if idx < by_fid.len() {
                by_fid[idx] = true;
            }
        }
    }
    by_fid
}

#[allow(clippy::too_many_arguments)]
fn compile_one(
    mi: &isel::ModuleInfo<'_>,
    env: &wz_regalloc::PreparedEnv,
    f: &wz_ir::Function,
    ctx: &ModuleCtx<'_>,
    opt_level: OptLevel,
    nounwind_syms: Option<&NounwindSyms>,
    noreturn_syms: Option<&FxHashSet<u32>>,
    alloc: &mut wz_regalloc::AllocOutput,
    o0_scratch: &mut wz_regalloc::O0Scratch,
    lower_scratch: &mut isel::LowerScratch,
    asm_scratch: &mut enc::asm::AsmScratch,
) -> Result<(CompiledFunction, outline::OutlineFuncMeta), CodegenError> {
    let os = mi.m.target.os;
    let format = mi.m.target.object_format();
    let lowered = isel::lower_function_with_opt_and_scratch(mi, f, opt_level, lower_scratch)?;
    let is_o0 = matches!(opt_level, OptLevel::None | OptLevel::Less) || ctx.patchable_min_prefix > 0;
    let opts = wz_regalloc::RegallocOptions {
        fast_path: true,
        fast_o0: is_o0,
        verify: ctx.verify_regalloc,
        validate_input: ctx.verify_regalloc,
    };
    wz_regalloc::allocate_into_prepared_with_scratch(&lowered.vcode, env, &opts, o0_scratch, alloc)
        .map_err(|e| CodegenError::new(format!("wz-arm64: register allocation failed: {e}")))?;
    let layout = frame::FrameLayout::compute_with_opt_and_cold(
        &lowered,
        alloc,
        os,
        opt_level,
        f.meta.cold,
    );
    let emitted = emit::emit_function_with_opt_syms_and_scratch(
        mi,
        &lowered,
        alloc,
        &layout,
        ctx.emit_debug,
        ctx.patchable_min_prefix,
        opt_level,
        nounwind_syms,
        noreturn_syms,
        asm_scratch,
    )?;

    let (lsda, personality) = if !emitted.invoke_sites.is_empty()
        && let Some(pers_sym) = lowered.itanium_personality
    {
        let lsda = unwind::build_itanium_lsda_with_calls(
            &emitted.invoke_sites,
            &emitted.non_invoke_call_offsets,
            &lowered.itanium_landing_pads,
            emitted.code_end,
        );
        (Some(lsda), Some(ObjSymbolId(pers_sym.0)))
    } else {
        (None, None)
    };

    let shrink_ref = emitted.shrink_wrap_offsets.as_ref();
    let unwind = match format {
        ObjectFormat::MachO => unwind::macho_record_with_shrink(
            &layout,
            shrink_ref,
            ctx.force_dwarf_unwind,
            lsda,
            personality,
        ),
        ObjectFormat::Elf => unwind::elf_record_with_shrink(&layout, shrink_ref, lsda, personality),
        ObjectFormat::Coff => {
            unwind::win_arm64_record(&layout, emitted.prolog_setup_nops, &emitted.epilog_offsets)
        }
    };
    let relocs = emitted.asm.obj_relocs_for(format);
    let cf = CompiledFunction {
        func: f.id,
        bytes: emitted.asm.code,
        relocs,
        align: emitted.asm.align.max(4),
        unwind,
        inst_offsets: emitted.inst_offsets,
    };
    let meta = if lowered.is_naked {
        outline::OutlineFuncMeta::default()
    } else {
        outline::OutlineFuncMeta {
            code_end: emitted.code_end,
            prolog_end: emitted.prolog_end,
            has_jump_table: emitted.has_jump_table,
            has_shrink_wrap: emitted.has_shrink_wrap,
            has_literal_pool: emitted.has_literal_pool,
            has_out_args: lowered.out_args > 0,
            is_cold: f.meta.cold,
            non_code_ranges: emitted.asm.non_code_ranges,
            pc_rel_targets: emitted.asm.pc_rel_targets,
        }
    };
    lower_scratch.recycle(lowered);
    Ok((cf, meta))
}

#[cfg(test)]
mod parallel_tests {
    use super::*;
    use wz_ir::{ICmpPred, InstFlags, ModuleBuilder, Opcode, TypeId};
    use wz_target::{CallingConv, TargetSpec};

    fn build_32_func_arm64_module() -> Module {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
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
            // Vary instruction counts across functions to exercise LPT scheduling and >4096 total insts.
            let steps = 24 + (i % 5) * 6;
            for step in 0..steps {
                let c = fb.const_int(
                    TypeId::I64,
                    ((i as u64 * 17) + (step as u64 * 3) + 1) as u128,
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
        let module = build_32_func_arm64_module();
        let total_insts: usize = module.functions.iter().map(|f| f.insts.len()).sum();
        assert_eq!(module.functions.len(), 32);
        assert!(
            total_insts >= 4096,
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
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: true,
        };

        let seq = compile_module(&module, &ctx).expect("1-thread compile must succeed");
        let par4 = compile_module_with_threads(&module, &ctx, 4)
            .expect("4-thread compile must succeed");
        let par8 = compile_module_with_threads(&module, &ctx, 8)
            .expect("8-thread compile must succeed");

        for par in [&par4, &par8] {
            assert_eq!(seq.functions.len(), par.functions.len());
            assert_eq!(seq.helper_externs, par.helper_externs);
            assert_eq!(seq.outlined_functions.len(), par.outlined_functions.len());
            for (a, b) in seq.functions.iter().zip(par.functions.iter()) {
                assert_eq!(a.func, b.func);
                assert_eq!(a.bytes, b.bytes);
                assert_eq!(a.relocs, b.relocs);
                assert_eq!(a.align, b.align);
                assert_eq!(a.unwind, b.unwind);
                assert_eq!(a.inst_offsets, b.inst_offsets);
            }
            for (a, b) in seq
                .outlined_functions
                .iter()
                .zip(par.outlined_functions.iter())
            {
                assert_eq!(a.sym, b.sym);
                assert_eq!(a.name, b.name);
                assert_eq!(a.bytes, b.bytes);
                assert_eq!(a.relocs, b.relocs);
                assert_eq!(a.align, b.align);
                assert_eq!(a.unwind, b.unwind);
            }
        }
    }

    #[test]
    fn o0_fast_regalloc_and_debug_anchors_verify_cleanly() {
        let module = build_32_func_arm64_module();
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
            force_dwarf_unwind: false,
            patchable_min_prefix: 4,
            outline_size_opt: false,
        };
        let compiled = compile_module(&module, &ctx).expect("O0 arm64 compile must succeed");
        assert_eq!(compiled.functions.len(), 32);
        for cf in &compiled.functions {
            assert!(cf.bytes.len() >= 4);
            assert!(
                !cf.inst_offsets.is_empty(),
                "expected debug inst_offsets at -O0"
            );
            // Offsets must be strictly increasing (deduplicated consecutive offsets).
            assert!(
                cf.inst_offsets.windows(2).all(|w| w[0].1 < w[1].1),
                "debug offsets must be strictly increasing: {:?}",
                cf.inst_offsets
            );
        }
    }

    #[test]
    fn cold_tail_outlining_runs_at_o2_and_o3_and_skips_mono_cache_hits() {
        use wz_ir::{FunctionMeta, Signature};
        use wz_obj::{UNWIND_ARM64_MODE_DWARF, UNWIND_ARM64_MODE_FRAME, UNWIND_ARM64_MODE_MASK};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let panic_ext = mb.declare_extern(
            "panic_helper",
            Signature::new(vec![TypeId::I64, TypeId::I64], vec![], CallingConv::C),
        );
        let work_ext = mb.declare_extern(
            "work_helper",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );

        let build_panic_fn = |mb: &mut ModuleBuilder, name: &str| {
            let fid = mb.declare_function(
                name,
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::C,
            );
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let panic_bb = fb.create_block();
            let ok_bb = fb.create_block();
            fb.switch_to_block(entry);
            let (a, b) = (fb.param(0), fb.param(1));
            // Keep entry non-shrink-wrapped so cold-tail outlining is exercised.
            let w = fb.call(work_ext, &[a], TypeId::I64, None, None).unwrap();
            let cond = fb.icmp(ICmpPred::Eq, w, b);
            fb.branch(cond, panic_bb, ok_bb);

            fb.switch_to_block(panic_bb);
            let k1 = fb.const_int(TypeId::I64, 0x1111);
            let k2 = fb.const_int(TypeId::I64, 0x2222);
            fb.call(panic_ext, &[k1, k2], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(ok_bb);
            let sum = fb.add(w, b);
            fb.ret(&[sum]);
            fb.finish();
            fid
        };

        let f0 = build_panic_fn(&mut mb, "panic_tail_a");
        let f1 = build_panic_fn(&mut mb, "panic_tail_b");
        let f2 = build_panic_fn(&mut mb, "panic_tail_c");
        let f3 = build_panic_fn(&mut mb, "panic_tail_d");

        let module = mb.finish();
        let func_syms: Vec<SymRef> = (0..module.func_index.len())
            .map(|i| SymRef(i as u32))
            .collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: func_syms.len() as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };

        // `-O0`/`-O1` keep cold-tail outlining off.
        for opt in [OptLevel::None, OptLevel::Less] {
            let compiled = compile_module_with_opt(&module, &ctx, opt).expect("compile");
            assert!(
                compiled.outlined_functions.is_empty(),
                "outlining must stay off at {opt:?}"
            );
        }
        // `-O2`/`-O3` run unwind-safe framed `bl __wz_out_0; brk #1` cold-tail outlining.
        let stp_fp_lr = enc::encode(&enc::A64Inst::LoadStorePair {
            op: enc::PairOp::StpX,
            rt: enc::Gpr::FP,
            rt2: enc::Gpr::LR,
            rn: enc::Gpr::SP,
            mode: enc::PairMode::PreIndex,
            offset: -16,
        });
        let mov_fp_sp = enc::encode(&enc::A64Inst::mov(enc::Size::X, enc::Gpr::FP, enc::Gpr::SP));
        let bl_zero = enc::encode(&enc::A64Inst::Bl { offset: 0 });
        let brk_1 = enc::encode(&enc::A64Inst::Brk { imm: 1 });
        for opt in [OptLevel::Default, OptLevel::Aggressive] {
            let compiled = compile_module_with_opt(&module, &ctx, opt).expect("compile");
            assert_eq!(
                compiled.outlined_functions.len(),
                1,
                "expected 1 framed cold-tail stub at {opt:?}"
            );
            let stub = &compiled.outlined_functions[0];
            assert_eq!(stub.name, "__wz_out_0");
            assert!(matches!(
                stub.unwind,
                UnwindRecord::MachoCompact { encoding: UNWIND_ARM64_MODE_FRAME, .. }
            ));
            let sws: Vec<u32> = stub
                .bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            assert_eq!(&sws[..2], &[stp_fp_lr, mov_fp_sp]);
            for cf in &compiled.functions {
                let ws: Vec<u32> = cf
                    .bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| u32::from_le_bytes(*c))
                    .collect();
                let n = ws.len();
                assert_eq!(ws[n - 2], bl_zero, "caller must end in `bl __wz_out_0; brk #1`");
                assert_eq!(ws[n - 1], brk_1);
                assert!(
                    cf.relocs
                        .iter()
                        .any(|r| r.symbol.0 == stub.sym.0 && r.kind == wz_obj::RelocKind::Arm64Call26)
                );
            }
        }

        // Verify a mono_cache hit returns cached bytes verbatim under Default.
        struct HitOnlyFirstHook {
            cached: CompiledFunction,
            hit_func: FuncId,
        }
        impl MonoBodyHook for HitOnlyFirstHook {
            fn lookup(
                &self,
                _ctx: &MonoSymContext<'_>,
                func: &wz_ir::Function,
            ) -> MonoLookup<CompiledFunction> {
                if func.id == self.hit_func {
                    MonoLookup::Hit(self.cached.clone())
                } else {
                    MonoLookup::Miss(None)
                }
            }
            fn store(
                &self,
                _ctx: &MonoSymContext<'_>,
                _func: &wz_ir::Function,
                _compiled: &CompiledFunction,
                _miss_token: Box<dyn std::any::Any>,
            ) {
            }
        }
        let baseline = compile_module_with_opt(&module, &ctx, OptLevel::None).expect("baseline");
        let cached_f0 = baseline
            .functions
            .iter()
            .find(|cf| cf.func == f0)
            .unwrap()
            .clone();
        let hook = HitOnlyFirstHook {
            cached: cached_f0.clone(),
            hit_func: f0,
        };
        let with_hit = compile_module_with_opt_mono_cache_and_threads(
            &module,
            &ctx,
            OptLevel::Default,
            Some(&hook),
            1,
        )
        .expect("compile with mono cache hit");
        let got_f0 = with_hit.functions.iter().find(|cf| cf.func == f0).unwrap();
        assert_eq!(got_f0.bytes, cached_f0.bytes, "mono_cache hit must return cached bytes");
        let _ = (f1, f2, f3);

        // Verify `func.meta.cold` skips shrink-wrapping (stays compact unwind on Mach-O).
        let mut sw_mb = ModuleBuilder::new(target);
        let ext_slow = sw_mb.declare_extern(
            "slow_path_fn",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );
        let build_sw = |mb: &mut ModuleBuilder, name: &str, cold: bool| {
            let mut meta = FunctionMeta::new(target.features);
            meta.cold = cold;
            let fid = mb.declare_function_with_meta(
                name,
                Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
                meta,
            );
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let fast = fb.create_block();
            let slow = fb.create_block();
            fb.switch_to_block(entry);
            let x = fb.param(0);
            let z = fb.const_int(TypeId::I64, 0);
            let is_z = fb.icmp(ICmpPred::Eq, x, z);
            fb.branch(is_z, fast, slow);
            fb.switch_to_block(fast);
            fb.ret(&[x]);
            fb.switch_to_block(slow);
            let r0 = fb.call(ext_slow, &[x], TypeId::I64, None, None).unwrap();
            let r1 = fb.call(ext_slow, &[r0], TypeId::I64, None, None).unwrap();
            let r2 = fb.call(ext_slow, &[r1], TypeId::I64, None, None).unwrap();
            let r3 = fb.call(ext_slow, &[r2], TypeId::I64, None, None).unwrap();
            let r4 = fb.call(ext_slow, &[r3], TypeId::I64, None, None).unwrap();
            let s1 = fb.add(r0, r1);
            let s2 = fb.add(s1, r2);
            let s3 = fb.add(s2, r3);
            let s4 = fb.add(s3, r4);
            fb.ret(&[s4]);
            fb.finish();
            fid
        };
        let sw_warm = build_sw(&mut sw_mb, "sw_warm", false);
        let sw_cold = build_sw(&mut sw_mb, "sw_cold", true);
        let sw_mod = sw_mb.finish();
        let sw_syms: Vec<SymRef> = (0..sw_mod.func_index.len())
            .map(|i| SymRef(i as u32))
            .collect();
        let sw_ctx = ModuleCtx {
            func_syms: &sw_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: sw_syms.len() as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let sw_compiled = compile_module_with_opt(&sw_mod, &sw_ctx, OptLevel::Default).unwrap();
        let warm_cf = sw_compiled.functions.iter().find(|cf| cf.func == sw_warm).unwrap();
        let cold_cf = sw_compiled.functions.iter().find(|cf| cf.func == sw_cold).unwrap();
        match warm_cf.unwind {
            UnwindRecord::MachoCompact { encoding, .. } => {
                assert_eq!(encoding & UNWIND_ARM64_MODE_MASK, UNWIND_ARM64_MODE_DWARF);
            }
            _ => panic!("expected Mach-O unwind record for warm fn"),
        }
        match cold_cf.unwind {
            UnwindRecord::MachoCompact { encoding, .. } => {
                assert_eq!(encoding & UNWIND_ARM64_MODE_MASK, UNWIND_ARM64_MODE_FRAME);
            }
            _ => panic!("expected Mach-O unwind record for cold fn"),
        }
    }

    #[test]
    fn module_emits_single_shared_copy_dyn_32_stub_and_keeps_jit_inline() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let f0 = mb.declare_function(
            "dyn_copy_a",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::C,
        );
        let f1 = mb.declare_function(
            "dyn_copy_b",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::C,
        );
        for fid in [f0, f1] {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let (dst, src, len) = (fb.param(0), fb.param(1), fb.param(2));
            fb.memcpy(dst, src, len, 1, false);
            fb.ret(&[]);
            fb.finish();
        }
        let mut m = mb.finish();
        for f in &mut m.functions {
            f.meta.opt_level = wz_ir::OptLevel::Default;
        }
        let func_syms: Vec<SymRef> = (0..m.func_index.len()).map(|i| SymRef(i as u32)).collect();

        // AOT mode: emits ONE `__wz_copy_dyn_32` stub; both callers are tiny and call it.
        let ctx_aot = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: func_syms.len() as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled_aot = compile_module_with_opt(&m, &ctx_aot, OptLevel::Default).unwrap();
        let copy_stubs: Vec<_> = compiled_aot
            .outlined_functions
            .iter()
            .filter(|o| o.name == "__wz_copy_dyn_32")
            .collect();
        assert_eq!(copy_stubs.len(), 1, "expected exactly one shared __wz_copy_dyn_32 stub");
        let stub_sym = copy_stubs[0].sym.0;
        assert!(
            compiled_aot.helper_externs.iter().any(|h| h.name == "memcpy"),
            "stub tail branch must keep memcpy in helper_externs"
        );
        for cf in &compiled_aot.functions {
            assert!(
                cf.relocs.iter().any(|r| r.symbol.0 == stub_sym),
                "expected caller to emit bl __wz_copy_dyn_32"
            );
            assert!(cf.bytes.len() <= 24, "expected tiny caller using shared stub, got {} B", cf.bytes.len());
        }

        // Patchable/JIT mode: keeps inline expansion and emits NO `__wz_copy_dyn_32` stub.
        let mut ctx_jit = ctx_aot;
        ctx_jit.patchable_min_prefix = 4;
        let compiled_jit = compile_module_with_opt(&m, &ctx_jit, OptLevel::Default).unwrap();
        assert!(
            !compiled_jit
                .outlined_functions
                .iter()
                .any(|o| o.name == "__wz_copy_dyn_32"),
            "JIT/patchable mode must keep InlineCopyDyn inline"
        );
        for cf in &compiled_jit.functions {
            assert!(cf.bytes.len() > 80, "expected full inline expansion in JIT mode, got {} B", cf.bytes.len());
        }
    }

    #[test]
    fn lsda_coalesces_across_nounwind_calls_and_splits_across_unwinding_call() {
        use wz_ir::{FunctionBuilder, FunctionMeta, Signature};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let void_sig = Signature::new(vec![], vec![], CallingConv::C);
        let dealloc_sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::C,
        );
        let pers = m.declare_extern_func("rust_eh_personality", void_sig.clone());
        let may_unwind = m.declare_extern_func("external_may_unwind", void_sig.clone());
        let rust_dealloc = m.declare_extern_func("__rust_dealloc", dealloc_sig);

        // Module-local provably nounwind helper calling only `__rust_dealloc`.
        let local_nw = m.define_function(
            "local_nounwind_helper",
            void_sig.clone(),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m.defined_func_mut(local_nw).unwrap();
            let mut fb = FunctionBuilder::new(f);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let p = fb.const_int(TypeId::PTR, 0);
            let sz = fb.const_int(TypeId::I64, 8);
            fb.call(rust_dealloc, &[p, sz, sz], TypeId::VOID, None, None);
            fb.ret(&[]);
        }

        let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let build_caller = |m: &mut Module, name: &str, middle_callee: FuncId| {
            let mut meta = FunctionMeta::new(target.features);
            meta.personality = Some(pers);
            let fid = m.define_function(name, void_sig.clone(), Some(meta));
            let f = m.defined_func_mut(fid).unwrap();
            let mut fb = FunctionBuilder::new(f);
            let entry = fb.create_block();
            let mid = fb.create_block();
            let done = fb.create_block();
            let lp = fb.create_block();

            fb.switch_to_block(entry);
            fb.invoke(may_unwind, &[], TypeId::VOID, mid, lp, None, None);

            fb.switch_to_block(mid);
            if middle_callee == rust_dealloc {
                let p = fb.const_int(TypeId::PTR, 0);
                let sz = fb.const_int(TypeId::I64, 8);
                fb.call(rust_dealloc, &[p, sz, sz], TypeId::VOID, None, None);
                fb.call(local_nw, &[], TypeId::VOID, None, None);
            } else {
                fb.call(middle_callee, &[], TypeId::VOID, None, None);
            }
            fb.invoke(may_unwind, &[], TypeId::VOID, done, lp, None, None);

            fb.switch_to_block(done);
            fb.ret(&[]);

            fb.switch_to_block(lp);
            let _ = fb.landingpad(lp_ty, pers, true, Vec::new());
            fb.ret(&[]);
            fid
        };

        let coalesced_fid = build_caller(&mut m, "caller_coalesced", rust_dealloc);
        let split_fid = build_caller(&mut m, "caller_split", may_unwind);
        let func_syms: Vec<SymRef> = (0..m.func_index.len() as u32).map(SymRef).collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: func_syms.len() as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module(&m, &ctx).expect("compile nounwind LSDA module");
        let lsda_of = |fid: FuncId| {
            let cf = compiled.functions.iter().find(|c| c.func == fid).unwrap();
            match &cf.unwind {
                UnwindRecord::MachoCompact { lsda: Some(lsda), .. } => lsda,
                other => panic!("expected MachoCompact LSDA, got {other:?}"),
            }
        };

        let c_lsda = lsda_of(coalesced_fid);
        let c_invoking: Vec<_> = c_lsda
            .call_sites
            .iter()
            .filter(|cs| cs.landing_pad != 0)
            .collect();
        assert_eq!(
            c_invoking.len(),
            1,
            "invokes separated only by __rust_dealloc + local nounwind must coalesce: {:?}",
            c_lsda.call_sites
        );

        let s_lsda = lsda_of(split_fid);
        let s_invoking: Vec<_> = s_lsda
            .call_sites
            .iter()
            .filter(|cs| cs.landing_pad != 0)
            .collect();
        assert_eq!(
            s_invoking.len(),
            2,
            "intervening potentially-unwinding call must prevent coalescing: {:?}",
            s_lsda.call_sites
        );
        let first_end = s_invoking[0].start + s_invoking[0].length;
        assert!(
            s_lsda
                .call_sites
                .iter()
                .any(|cs| cs.landing_pad == 0 && cs.start >= first_end && cs.start + cs.length <= s_invoking[1].start),
            "expected lp=0 gap between split invokes: {:?}",
            s_lsda.call_sites
        );
    }

    #[test]
    fn nounwind_syms_dense_overflow_boundary() {
        let limit = NounwindSyms::DENSE_LIMIT as u32;
        let mut syms = NounwindSyms::with_max_sym(limit as usize + 128);
        let probes = [
            SymRef(0),
            SymRef(63),
            SymRef(64),
            SymRef(limit - 1),
            SymRef(limit),
            SymRef(limit + 1),
            SymRef(limit + 63),
            SymRef(limit + 64),
        ];
        for &s in &probes {
            assert!(!syms.contains(s), "unexpected initial hit for {s:?}");
            syms.insert(s);
            assert!(syms.contains(s), "missing inserted sym {s:?}");
        }
        assert!(!syms.contains(SymRef(limit + 2)));
        assert!(!syms.contains(SymRef(limit - 2)));
    }

    #[test]
    fn extern_nounwind_suppresses_lsda_gap_for_cross_partition_call() {
        use wz_ir::{FunctionBuilder, FunctionMeta, Signature};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let void_sig = Signature::new(vec![], vec![], CallingConv::C);
        let pers = m.declare_extern_func("rust_eh_personality", void_sig.clone());
        let may_unwind = m.declare_extern_func("external_may_unwind", void_sig.clone());
        let ext_leaf = m.declare_extern_func("ext_leaf", void_sig.clone());

        let local_wrap = m.define_function(
            "local_wrap_ext_leaf",
            void_sig.clone(),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m.defined_func_mut(local_wrap).unwrap();
            let mut fb = FunctionBuilder::new(f);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            fb.call(ext_leaf, &[], TypeId::VOID, None, None);
            fb.ret(&[]);
        }

        let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
        let mut meta = FunctionMeta::new(target.features);
        meta.personality = Some(pers);
        let caller_fid = m.define_function("caller_with_ext_leaf", void_sig, Some(meta));
        {
            let f = m.defined_func_mut(caller_fid).unwrap();
            let mut fb = FunctionBuilder::new(f);
            let entry = fb.create_block();
            let mid = fb.create_block();
            let done = fb.create_block();
            let lp = fb.create_block();

            fb.switch_to_block(entry);
            fb.invoke(may_unwind, &[], TypeId::VOID, mid, lp, None, None);

            fb.switch_to_block(mid);
            fb.call(ext_leaf, &[], TypeId::VOID, None, None);
            fb.call(local_wrap, &[], TypeId::VOID, None, None);
            fb.invoke(may_unwind, &[], TypeId::VOID, done, lp, None, None);

            fb.switch_to_block(done);
            fb.ret(&[]);

            fb.switch_to_block(lp);
            let _ = fb.landingpad(lp_ty, pers, true, Vec::new());
            fb.ret(&[]);
        }

        let func_syms: Vec<SymRef> = (0..m.func_index.len() as u32).map(SymRef).collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: func_syms.len() as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };

        let invoking_sites = |compiled: &CompiledModule| -> usize {
            let cf = compiled.functions.iter().find(|c| c.func == caller_fid).unwrap();
            match &cf.unwind {
                UnwindRecord::MachoCompact { lsda: Some(lsda), .. } => {
                    lsda.call_sites.iter().filter(|cs| cs.landing_pad != 0).count()
                }
                other => panic!("expected MachoCompact LSDA, got {other:?}"),
            }
        };

        // Without extern_nounwind: `ext_leaf` (and local wrapper calling it) splits the LSDA.
        let without = compile_module_with_opt_mono_cache_threads_and_nounwind(
            &m,
            &ctx,
            OptLevel::Default,
            None,
            1,
            None,
        )
        .expect("compile without extern_nounwind");
        assert_eq!(invoking_sites(&without), 2);

        // With extern_nounwind = {"ext_leaf"}: both `ext_leaf` and `local_wrap_ext_leaf` are
        // treated as nounwind, coalescing the two invokes into 1 LSDA call-site entry.
        let mut ext_nw = rustc_hash::FxHashSet::default();
        ext_nw.insert("ext_leaf".to_string());
        let with = compile_module_with_opt_mono_cache_threads_and_nounwind(
            &m,
            &ctx,
            OptLevel::Default,
            None,
            1,
            Some(&ext_nw),
        )
        .expect("compile with extern_nounwind");
        assert_eq!(invoking_sites(&with), 1);
    }
}
