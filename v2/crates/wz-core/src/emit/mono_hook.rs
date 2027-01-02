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
    self, CachedCfiOp, CachedCoffGccUnwindBase, CachedFunclet, CachedItaniumAction,
    CachedItaniumCallSite, CachedItaniumLsda, CachedMachineBody, CachedMsvcHandlerType,
    CachedMsvcIpToStateEntry, CachedMsvcSehFuncInfo, CachedMsvcTryBlockMapEntry,
    CachedMsvcUnwindMapEntry, CachedUnwind, CachedWin64UnwindCode, CachedWin64UnwindOp,
    CachedWinArm64EpilogScope, CachedWinArm64UnwindData, ConcreteSymbolKind, DebugInfoMode,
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MonoEmitInfo {
    pub build_id: [u8; 32],
    pub cpu_tune: String,
    pub reloc_model: String,
    pub unwind_model: String,
}

#[derive(Default)]
pub(crate) struct MonoStats {
    pub(crate) hits: AtomicU64,
    pub(crate) misses: AtomicU64,
    pub(crate) stores: AtomicU64,
    pub(crate) skips: AtomicU64,
}

pub(crate) static GLOBAL_MONO_STATS: MonoStats = MonoStats {
    hits: AtomicU64::new(0),
    misses: AtomicU64::new(0),
    stores: AtomicU64::new(0),
    skips: AtomicU64::new(0),
};

// Collect process-wide deltas across parallel CGUs. Read the flag once per hook.
static LOG_SIZES: AtomicBool = AtomicBool::new(false);
static SIZE_HITS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static SIZE_MISSES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn size_bucket(insts: usize) -> usize {
    match insts {
        0..8 => 0,
        8..24 => 1,
        24..64 => 2,
        _ => 3,
    }
}

pub(crate) fn log_mono_sizes() {
    if !LOG_SIZES.load(AtomicOrdering::Relaxed) {
        return;
    }
    let hits = SIZE_HITS.each_ref().map(|n| n.swap(0, AtomicOrdering::Relaxed));
    let misses = SIZE_MISSES.each_ref().map(|n| n.swap(0, AtomicOrdering::Relaxed));
    eprintln!("  mono_cache: insts=[<8,8..24,24..64,>=64] hits={hits:?} misses={misses:?}");
}

/// Returns cumulative `(hits, misses, stores, skips)` for the post-opt `WFC6_NS_MONO_BODY` cache.
pub fn mono_cache_stats() -> (u64, u64, u64, u64) {
    (
        GLOBAL_MONO_STATS.hits.load(AtomicOrdering::Relaxed),
        GLOBAL_MONO_STATS.misses.load(AtomicOrdering::Relaxed),
        GLOBAL_MONO_STATS.stores.load(AtomicOrdering::Relaxed),
        GLOBAL_MONO_STATS.skips.load(AtomicOrdering::Relaxed),
    )
}

/// Resets cumulative process-wide `WFC6_NS_MONO_BODY` counters.
pub fn reset_mono_cache_stats() {
    GLOBAL_MONO_STATS.hits.store(0, AtomicOrdering::Relaxed);
    GLOBAL_MONO_STATS.misses.store(0, AtomicOrdering::Relaxed);
    GLOBAL_MONO_STATS.stores.store(0, AtomicOrdering::Relaxed);
    GLOBAL_MONO_STATS.skips.store(0, AtomicOrdering::Relaxed);
    for n in SIZE_HITS.iter().chain(&SIZE_MISSES) {
        n.store(0, AtomicOrdering::Relaxed);
    }
}

pub(crate) fn mono_stats_logging_enabled() -> bool {
    let flag_on = |name: &str| {
        std::env::var_os(name).is_some_and(|v| {
            wz_runtime::keyword_flag_is_on(&v.to_string_lossy())
        })
    };
    flag_on("WHIZZLER_MONO_STATS")
        || flag_on("WHIZZLER_GENERIC_CACHE_STATS")
        || flag_on("WHIZZLER_OPT_TIME")
}

pub(crate) fn is_mono_cache_enabled_with(
    disable: Option<&str>,
    generic_cache: Option<&str>,
    enable_mono: Option<&str>,
) -> bool {
    if disable.is_some_and(wz_runtime::keyword_flag_is_on) {
        return false;
    }
    if generic_cache.is_some_and(wz_runtime::keyword_flag_is_off) {
        return false;
    }
    match enable_mono {
        Some(v) => wz_runtime::keyword_flag_default_on(v),
        None => true,
    }
}

pub(crate) fn is_mono_cache_enabled() -> bool {
    let disable = std::env::var("WHIZZLER_DISABLE_CACHE").ok();
    let generic_cache = std::env::var("WHIZZLER_GENERIC_CACHE").ok();
    let enable_mono = std::env::var("WHIZZLER_ENABLE_MONO_CACHE").ok();
    is_mono_cache_enabled_with(
        disable.as_deref(),
        generic_cache.as_deref(),
        enable_mono.as_deref(),
    )
}

/// At `-O0`, disable `mono_cache` by default (avoiding canonicalize/BLAKE3/cache-lock
/// overhead on cold debug builds) unless `WHIZZLER_ENABLE_MONO_CACHE=1` is explicitly set.
pub(crate) fn is_mono_cache_enabled_for(opt_level: OptLevel) -> bool {
    if !is_mono_cache_enabled() {
        return false;
    }
    if opt_level == OptLevel::None {
        return std::env::var("WHIZZLER_ENABLE_MONO_CACHE")
            .ok()
            .as_deref()
            .is_some_and(wz_runtime::keyword_flag_is_on);
    }
    true
}

macro_rules! map_reloc_kinds {
    ($( $fam:ident => { $($variant:ident),+ $(,)? } ),+ $(,)?) => {
        pub(crate) fn reloc_kind_to_wire(kind: RelocKind) -> WireRelocKind {
            match kind {
                $($(RelocKind::$variant => WireRelocKind::$variant,)+)+
            }
        }

        pub(crate) fn wire_to_reloc_kind(kind: WireRelocKind) -> RelocKind {
            match kind {
                $($(WireRelocKind::$variant => RelocKind::$variant,)+)+
            }
        }
    };
}

map_reloc_kinds!(
    abs => { Subtractor64, Abs64, Abs32, Abs32Signed },
    x86_64 => {
        PcRel32, PcRel64, PcRel32Off1, PcRel32Off2, PcRel32Off3, PcRel32Off4, PcRel32Off5,
        CallRel32, GotPcRel32, GotPcRelX32, GotLoadPcRel32,
        TlsGdX86, TlsIeX86, TlsLeX86, TlsLe64X86, TlsTlvX86, TlsLdX86, Dtpoff32X86,
    },
    arm64 => {
        Arm64Branch26, Arm64Call26, Arm64Page21, Arm64PageOff12,
        Arm64PageOff12LdSt1, Arm64PageOff12LdSt2, Arm64PageOff12LdSt4,
        Arm64PageOff12LdSt8, Arm64PageOff12LdSt16,
        Arm64GotLoadPage21, Arm64GotLoadPageOff12, Arm64PointerToGot,
        Arm64TlsGdPage21, Arm64TlsGdPageOff12, Arm64TlsGdAddLo12, Arm64TlsGdCall,
        Arm64TlsLdPage21, Arm64TlsLdPageOff12, Arm64TlsLdDtpoffHi12, Arm64TlsLdDtpoffLo12,
        Arm64TlsIePage21, Arm64TlsIePageOff12, Arm64TlsLeHi12, Arm64TlsLeLo12,
        Arm64TlvpLoadPage21, Arm64TlvpLoadPageOff12,
    },
    coff => {
        CoffRel32, CoffRel32Off1, CoffRel32Off2, CoffRel32Off3, CoffRel32Off4, CoffRel32Off5,
        CoffAddr64, CoffAddr32Nb, CoffSecRel, CoffSection,
        CoffArm64Branch26, CoffArm64PageBaseRel21,
        CoffArm64PageOffset12A, CoffArm64PageOffset12L,
        CoffArm64SecRelHigh12A, CoffArm64SecRelLow12A, CoffArm64SecRelLow12L,
    },
);

/// Minimum IR instruction count for `mono_cache` canonicalization/store at `-O0`
/// unless `WHIZZLER_ENABLE_MONO_CACHE=1` is explicitly set. Skipping tiny `-O0`
/// getters/drop-glue avoids `CfgInfo` + canonicalize + BLAKE3 + cache-lock overhead
/// while still caching large duplicated generics.
pub(crate) const MONO_CACHE_O0_MIN_INSTS: usize = 24;

pub(crate) fn mono_cache_min_insts(opt_level: OptLevel) -> usize {
    LOG_SIZES.store(
        std::env::var("WHIZZLER_MONO_STATS")
            .ok()
            .as_deref()
            .is_some_and(wz_runtime::keyword_flag_is_on),
        AtomicOrdering::Relaxed,
    );
    if let Some(min) = std::env::var("WHIZZLER_MONO_MIN_INSTS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
    {
        return min;
    }
    if opt_level != OptLevel::None {
        return 0;
    }
    if std::env::var("WHIZZLER_ENABLE_MONO_CACHE")
        .ok()
        .as_deref()
        .is_some_and(wz_runtime::keyword_flag_is_on)
    {
        return 0;
    }
    MONO_CACHE_O0_MIN_INSTS
}

pub(crate) struct WzMonoBodyHook<'a> {
    pub(crate) cache: &'a ContentCache,
    pub(crate) info: &'a MonoEmitInfo,
    pub(crate) target: TargetSpec,
    pub(crate) opt_level: OptLevel,
    pub(crate) min_insts: usize,
    /// Per-`FuncId` ARM64 `nounwind` bitvec matching `wz_arm64::compute_nounwind_by_func_id`
    /// (covering both transitively proved local callees and `extern_nounwind` with `_`-stripping).
    /// Folded per canonical `ConcreteSymbolKind::Func` binding (plus `func.id` itself) into
    /// `WFC6_NS_MONO_BODY` keys so cached LSDAs never go stale across callee unwind changes.
    pub(crate) arm64_nounwind_by_fid: Option<Vec<bool>>,
    pub(crate) local_hits: AtomicU64,
    pub(crate) local_misses: AtomicU64,
    pub(crate) local_stores: AtomicU64,
    pub(crate) local_skips: AtomicU64,
}

impl<'a> WzMonoBodyHook<'a> {
    pub(crate) fn record_lookup(&self, insts: usize, hit: bool) {
        let (local, global, sizes) = if hit {
            (&self.local_hits, &GLOBAL_MONO_STATS.hits, &SIZE_HITS)
        } else {
            (&self.local_misses, &GLOBAL_MONO_STATS.misses, &SIZE_MISSES)
        };
        local.fetch_add(1, AtomicOrdering::Relaxed);
        global.fetch_add(1, AtomicOrdering::Relaxed);
        if LOG_SIZES.load(AtomicOrdering::Relaxed) {
            sizes[size_bucket(insts)].fetch_add(1, AtomicOrdering::Relaxed);
        }
    }

    fn canonicalize(
        &self,
        sym_ctx: &wz_x86_64::MonoSymContext<'_>,
        func: &wz_ir::Function,
    ) -> Option<mono_cache::CanonicalFunction> {
        if func.insts.len() < self.min_insts {
            return None;
        }
        let debug_mode = if sym_ctx.emit_debug {
            DebugInfoMode::LineTablesOnly
        } else {
            DebugInfoMode::None
        };
        let ctx = MonoCacheContext {
            compiler_fingerprint: &self.info.build_id,
            target: self.target,
            cpu_tune: &self.info.cpu_tune,
            opt_level: self.opt_level,
            reloc_model: &self.info.reloc_model,
            unwind_model: &self.info.unwind_model,
            debug_mode,
            source_span_hash: None,
            post_opt: true,
            patchable_min_prefix: sym_ctx.patchable_min_prefix,
            pic: sym_ctx.pic,
            extern_data: sym_ctx.extern_data,
            fn_align_override: None,
        };
        let mut canon = mono_cache::canonicalize_defined_function(sym_ctx.module, func, &ctx)?;
        if let Some(nw_bits) = self.arm64_nounwind_by_fid.as_deref() {
            canon.cache_key =
                fold_arm64_nounwind_bits(canon.cache_key, func.id, &canon.bindings, nw_bits);
        }
        Some(canon)
    }

    pub(crate) fn classify_sym(
        sym_id: ObjSymbolId,
        self_sym: wz_x86_64::SymRef,
        is_funclet: bool,
        funclet_syms: &FxHashMap<u32, u32>,
        ext_sym_to_ord: &FxHashMap<u32, u32>,
        helper_sym_to_name: &FxHashMap<u32, &'static str>,
    ) -> Option<RelocTarget> {
        let is_helper = helper_sym_to_name.contains_key(&sym_id.0);
        if sym_id.0 == self_sym.0 {
            if is_helper {
                return None;
            }
            return Some(if is_funclet {
                RelocTarget::SelfParent
            } else {
                RelocTarget::SelfFunc
            });
        }
        if let Some(&fi) = funclet_syms.get(&sym_id.0) {
            return Some(RelocTarget::Funclet(fi));
        }
        if let Some(&ord) = ext_sym_to_ord.get(&sym_id.0) {
            // `ModuleInfo::new` assigns any IR symbol whose name matches a `RUNTIME_HELPERS`
            // entry the same `SymRef`; fail closed so an implicit helper reloc can never be
            // misclassified as `ExtRef(ord)` and rebound to a different callee across crates.
            if is_helper {
                return None;
            }
            return Some(RelocTarget::ExtRef(ord));
        }
        if let Some(&name) = helper_sym_to_name.get(&sym_id.0) {
            return Some(RelocTarget::RuntimeHelper(name.to_owned()));
        }
        None
    }

    fn resolve_target(
        target: &RelocTarget,
        sym_ctx: &wz_x86_64::MonoSymContext<'_>,
        func_id: wz_ir::FuncId,
        bindings: &[mono_cache::ConcreteSymbol],
        funclet_syms: &[wz_x86_64::SymRef],
    ) -> Option<ObjSymbolId> {
        match target {
            RelocTarget::None | RelocTarget::ConstPool(_) => None,
            RelocTarget::SelfFunc | RelocTarget::SelfParent => {
                sym_ctx.func_syms.get(func_id.index()).map(|s| ObjSymbolId(s.0))
            }
            RelocTarget::Funclet(fi) => funclet_syms.get(*fi as usize).map(|s| ObjSymbolId(s.0)),
            RelocTarget::ExtRef(ord) => match bindings.get(*ord as usize)?.kind {
                ConcreteSymbolKind::Func(fid) => {
                    sym_ctx.func_syms.get(fid.index()).map(|s| ObjSymbolId(s.0))
                }
                ConcreteSymbolKind::Data(did) => {
                    sym_ctx.data_syms.get(did.index()).map(|s| ObjSymbolId(s.0))
                }
            },
            RelocTarget::RuntimeHelper(name) => sym_ctx
                .helpers
                .iter()
                .find(|h| h.name == name.as_str())
                .map(|h| ObjSymbolId(h.sym.0)),
        }
    }

    pub(crate) fn extract_unwind(
        unwind: &wz_obj::UnwindRecord,
        classify: &impl Fn(ObjSymbolId) -> Option<RelocTarget>,
    ) -> Option<CachedUnwind> {
        match unwind {
            wz_obj::UnwindRecord::Win64Unwind {
                begin_offset,
                prolog_size,
                frame_reg,
                frame_offset,
                codes,
                handler,
                eh_handler,
                unwind_handler,
                seh_func_info,
                chained_parent,
            } => {
                let c_codes = Self::extract_win64_codes(codes);
                let c_handler = match handler {
                    None => None,
                    Some(sym) => Some(classify(*sym)?),
                };
                let c_chained = match chained_parent {
                    None => None,
                    Some(sym) => Some(classify(*sym)?),
                };
                let c_seh = match seh_func_info {
                    None => None,
                    Some(info) => Some(Self::extract_msvc_seh(info, classify)?),
                };
                Some(CachedUnwind::Win64 {
                    begin_offset: *begin_offset,
                    prolog_size: *prolog_size,
                    frame_reg: *frame_reg,
                    frame_offset: *frame_offset,
                    codes: c_codes,
                    handler: c_handler,
                    eh_handler: *eh_handler,
                    unwind_handler: *unwind_handler,
                    seh_func_info: c_seh,
                    chained_parent: c_chained,
                })
            }
            wz_obj::UnwindRecord::DwarfCfi {
                cfi_ops,
                lsda,
                personality,
            } => Some(CachedUnwind::DwarfCfi {
                cfi_ops: Self::extract_cfi_ops(cfi_ops),
                lsda: match lsda {
                    None => None,
                    Some(l) => Some(Self::extract_itanium_lsda(l, classify)?),
                },
                personality: match personality {
                    None => None,
                    Some(sym) => Some(classify(*sym)?),
                },
            }),
            wz_obj::UnwindRecord::MachoCompact {
                encoding,
                fallback_cfi,
                lsda,
                personality,
            } => Some(CachedUnwind::MachoCompact {
                encoding: *encoding,
                fallback_cfi: fallback_cfi.as_deref().map(Self::extract_cfi_ops),
                lsda: match lsda {
                    None => None,
                    Some(l) => Some(Self::extract_itanium_lsda(l, classify)?),
                },
                personality: match personality {
                    None => None,
                    Some(sym) => Some(classify(*sym)?),
                },
            }),
            wz_obj::UnwindRecord::WinArm64Unwind {
                packed_or_xdata,
                handler,
                seh_func_info,
            } => Some(CachedUnwind::WinArm64 {
                packed_or_xdata: Self::extract_win_arm64_data(packed_or_xdata),
                handler: match handler {
                    None => None,
                    Some(sym) => Some(classify(*sym)?),
                },
                seh_func_info: match seh_func_info {
                    None => None,
                    Some(info) => Some(Self::extract_msvc_seh(info, classify)?),
                },
            }),
            wz_obj::UnwindRecord::CoffGccSeh {
                base,
                handler,
                lsda,
            } => Some(CachedUnwind::CoffGccSeh {
                base: match base {
                    wz_obj::CoffGccUnwindBase::Win64 {
                        prolog_size,
                        frame_reg,
                        frame_offset,
                        codes,
                    } => CachedCoffGccUnwindBase::Win64 {
                        prolog_size: *prolog_size,
                        frame_reg: *frame_reg,
                        frame_offset: *frame_offset,
                        codes: Self::extract_win64_codes(codes),
                    },
                    wz_obj::CoffGccUnwindBase::WinArm64(data) => {
                        CachedCoffGccUnwindBase::WinArm64(Self::extract_win_arm64_data(data))
                    }
                },
                handler: match handler {
                    None => None,
                    Some(sym) => Some(classify(*sym)?),
                },
                lsda: match lsda {
                    None => None,
                    Some(l) => Some(Self::extract_itanium_lsda(l, classify)?),
                },
            }),
        }
    }

    fn extract_win64_codes(codes: &[wz_obj::Win64UnwindCode]) -> Vec<CachedWin64UnwindCode> {
        codes
            .iter()
            .map(|c| {
                let (prolog_offset, op) = match *c {
                    wz_obj::Win64UnwindCode::PushNonVol { prolog_offset, reg } => {
                        (prolog_offset, CachedWin64UnwindOp::PushNonVol(reg))
                    }
                    wz_obj::Win64UnwindCode::AllocLarge { prolog_offset, size } => {
                        (prolog_offset, CachedWin64UnwindOp::AllocLarge(size))
                    }
                    wz_obj::Win64UnwindCode::AllocSmall { prolog_offset, size } => {
                        (prolog_offset, CachedWin64UnwindOp::AllocSmall(size))
                    }
                    wz_obj::Win64UnwindCode::SetFpReg { prolog_offset } => {
                        (prolog_offset, CachedWin64UnwindOp::SetFpReg)
                    }
                    wz_obj::Win64UnwindCode::SaveNonVol {
                        prolog_offset,
                        reg,
                        stack_offset,
                    } => (
                        prolog_offset,
                        CachedWin64UnwindOp::SaveNonVol { reg, stack_offset },
                    ),
                    wz_obj::Win64UnwindCode::SaveNonVolFar {
                        prolog_offset,
                        reg,
                        stack_offset,
                    } => (
                        prolog_offset,
                        CachedWin64UnwindOp::SaveNonVolFar { reg, stack_offset },
                    ),
                    wz_obj::Win64UnwindCode::SaveXmm128 {
                        prolog_offset,
                        reg,
                        stack_offset,
                    } => (
                        prolog_offset,
                        CachedWin64UnwindOp::SaveXmm128 { reg, stack_offset },
                    ),
                    wz_obj::Win64UnwindCode::SaveXmm128Far {
                        prolog_offset,
                        reg,
                        stack_offset,
                    } => (
                        prolog_offset,
                        CachedWin64UnwindOp::SaveXmm128Far { reg, stack_offset },
                    ),
                    wz_obj::Win64UnwindCode::PushMachFrame {
                        prolog_offset,
                        error_code,
                    } => (prolog_offset, CachedWin64UnwindOp::PushMachFrame(error_code)),
                };
                CachedWin64UnwindCode { prolog_offset, op }
            })
            .collect()
    }

    fn rebuild_win64_codes(codes: &[CachedWin64UnwindCode]) -> Vec<wz_obj::Win64UnwindCode> {
        codes
            .iter()
            .map(|c| {
                let prolog_offset = c.prolog_offset;
                match c.op {
                    CachedWin64UnwindOp::PushNonVol(reg) => {
                        wz_obj::Win64UnwindCode::PushNonVol { prolog_offset, reg }
                    }
                    CachedWin64UnwindOp::AllocLarge(size) => {
                        wz_obj::Win64UnwindCode::AllocLarge { prolog_offset, size }
                    }
                    CachedWin64UnwindOp::AllocSmall(size) => {
                        wz_obj::Win64UnwindCode::AllocSmall { prolog_offset, size }
                    }
                    CachedWin64UnwindOp::SetFpReg => {
                        wz_obj::Win64UnwindCode::SetFpReg { prolog_offset }
                    }
                    CachedWin64UnwindOp::SaveNonVol { reg, stack_offset } => {
                        wz_obj::Win64UnwindCode::SaveNonVol {
                            prolog_offset,
                            reg,
                            stack_offset,
                        }
                    }
                    CachedWin64UnwindOp::SaveNonVolFar { reg, stack_offset } => {
                        wz_obj::Win64UnwindCode::SaveNonVolFar {
                            prolog_offset,
                            reg,
                            stack_offset,
                        }
                    }
                    CachedWin64UnwindOp::SaveXmm128 { reg, stack_offset } => {
                        wz_obj::Win64UnwindCode::SaveXmm128 {
                            prolog_offset,
                            reg,
                            stack_offset,
                        }
                    }
                    CachedWin64UnwindOp::SaveXmm128Far { reg, stack_offset } => {
                        wz_obj::Win64UnwindCode::SaveXmm128Far {
                            prolog_offset,
                            reg,
                            stack_offset,
                        }
                    }
                    CachedWin64UnwindOp::PushMachFrame(error_code) => {
                        wz_obj::Win64UnwindCode::PushMachFrame {
                            prolog_offset,
                            error_code,
                        }
                    }
                }
            })
            .collect()
    }

    fn extract_msvc_seh(
        info: &wz_obj::MsvcSehFuncInfo,
        classify: &impl Fn(ObjSymbolId) -> Option<RelocTarget>,
    ) -> Option<CachedMsvcSehFuncInfo> {
        let mut unwind_map = Vec::with_capacity(info.unwind_map.len());
        for u in &info.unwind_map {
            let action = match u.action {
                None => None,
                Some(sym) => Some(classify(sym)?),
            };
            unwind_map.push(CachedMsvcUnwindMapEntry {
                to_state: u.to_state,
                action,
            });
        }
        let mut try_blocks = Vec::with_capacity(info.try_blocks.len());
        for tb in &info.try_blocks {
            let mut handlers = Vec::with_capacity(tb.handlers.len());
            for h in &tb.handlers {
                let type_desc = match h.type_desc {
                    None => None,
                    Some(sym) => Some(classify(sym)?),
                };
                let catch_handler = classify(h.catch_handler)?;
                handlers.push(CachedMsvcHandlerType {
                    adjectives: h.adjectives,
                    type_desc,
                    catch_obj_disp: h.catch_obj_disp,
                    catch_handler,
                    disp_frame: h.disp_frame,
                });
            }
            try_blocks.push(CachedMsvcTryBlockMapEntry {
                try_low: tb.try_low,
                try_high: tb.try_high,
                catch_high: tb.catch_high,
                handlers,
            });
        }
        let ip_to_state = info
            .ip_to_state
            .iter()
            .map(|ip| CachedMsvcIpToStateEntry {
                ip_offset: ip.ip_offset,
                state: ip.state,
            })
            .collect();
        Some(CachedMsvcSehFuncInfo {
            magic_number: info.magic_number,
            max_state: info.max_state,
            unwind_map,
            try_blocks,
            ip_to_state,
            disp_unwind_help: info.disp_unwind_help,
            eh_flags: info.eh_flags,
        })
    }

    fn rebuild_msvc_seh(
        info: &CachedMsvcSehFuncInfo,
        resolve: &impl Fn(&RelocTarget) -> Option<ObjSymbolId>,
    ) -> Option<wz_obj::MsvcSehFuncInfo> {
        let mut unwind_map = Vec::with_capacity(info.unwind_map.len());
        for u in &info.unwind_map {
            let action = match &u.action {
                None => None,
                Some(t) => Some(resolve(t)?),
            };
            unwind_map.push(wz_obj::MsvcUnwindMapEntry {
                to_state: u.to_state,
                action,
            });
        }
        let mut try_blocks = Vec::with_capacity(info.try_blocks.len());
        for tb in &info.try_blocks {
            let mut handlers = Vec::with_capacity(tb.handlers.len());
            for h in &tb.handlers {
                let type_desc = match &h.type_desc {
                    None => None,
                    Some(t) => Some(resolve(t)?),
                };
                let catch_handler = resolve(&h.catch_handler)?;
                handlers.push(wz_obj::MsvcHandlerType {
                    adjectives: h.adjectives,
                    type_desc,
                    catch_obj_disp: h.catch_obj_disp,
                    catch_handler,
                    disp_frame: h.disp_frame,
                });
            }
            try_blocks.push(wz_obj::MsvcTryBlockMapEntry {
                try_low: tb.try_low,
                try_high: tb.try_high,
                catch_high: tb.catch_high,
                handlers,
            });
        }
        let ip_to_state = info
            .ip_to_state
            .iter()
            .map(|ip| wz_obj::MsvcIpToStateEntry {
                ip_offset: ip.ip_offset,
                state: ip.state,
            })
            .collect();
        Some(wz_obj::MsvcSehFuncInfo {
            magic_number: info.magic_number,
            max_state: info.max_state,
            unwind_map,
            try_blocks,
            ip_to_state,
            disp_unwind_help: info.disp_unwind_help,
            eh_flags: info.eh_flags,
        })
    }

    fn extract_win_arm64_data(data: &wz_obj::WinArm64UnwindData) -> CachedWinArm64UnwindData {
        match data {
            wz_obj::WinArm64UnwindData::Packed(w) => CachedWinArm64UnwindData::Packed(*w),
            wz_obj::WinArm64UnwindData::Extended {
                epilog_in_header,
                epilog_scopes,
                unwind_codes,
            } => CachedWinArm64UnwindData::Extended {
                epilog_in_header: *epilog_in_header,
                epilog_scopes: epilog_scopes
                    .iter()
                    .map(|s| CachedWinArm64EpilogScope {
                        start_offset: s.start_offset,
                        start_index: s.start_index,
                    })
                    .collect(),
                unwind_codes: unwind_codes.clone(),
            },
        }
    }

    fn rebuild_win_arm64_data(data: &CachedWinArm64UnwindData) -> wz_obj::WinArm64UnwindData {
        match data {
            CachedWinArm64UnwindData::Packed(w) => wz_obj::WinArm64UnwindData::Packed(*w),
            CachedWinArm64UnwindData::Extended {
                epilog_in_header,
                epilog_scopes,
                unwind_codes,
            } => wz_obj::WinArm64UnwindData::Extended {
                epilog_in_header: *epilog_in_header,
                epilog_scopes: epilog_scopes
                    .iter()
                    .map(|s| wz_obj::WinArm64EpilogScope {
                        start_offset: s.start_offset,
                        start_index: s.start_index,
                    })
                    .collect(),
                unwind_codes: unwind_codes.clone(),
            },
        }
    }

    fn extract_cfi_ops(ops: &[wz_obj::CfiOp]) -> Vec<CachedCfiOp> {
        ops.iter()
            .map(|op| match op {
                wz_obj::CfiOp::AdvanceLoc(d) => CachedCfiOp::AdvanceLoc(*d),
                wz_obj::CfiOp::DefCfa { reg, offset } => CachedCfiOp::DefCfa {
                    reg: *reg,
                    offset: *offset,
                },
                wz_obj::CfiOp::DefCfaRegister(r) => CachedCfiOp::DefCfaRegister(*r),
                wz_obj::CfiOp::DefCfaOffset(o) => CachedCfiOp::DefCfaOffset(*o),
                wz_obj::CfiOp::Offset { reg, offset } => CachedCfiOp::Offset {
                    reg: *reg,
                    offset: *offset,
                },
                wz_obj::CfiOp::Restore(r) => CachedCfiOp::Restore(*r),
                wz_obj::CfiOp::RememberState => CachedCfiOp::RememberState,
                wz_obj::CfiOp::RestoreState => CachedCfiOp::RestoreState,
                wz_obj::CfiOp::SameValue(r) => CachedCfiOp::SameValue(*r),
                wz_obj::CfiOp::Undefined(r) => CachedCfiOp::Undefined(*r),
                wz_obj::CfiOp::Register { reg, target_reg } => CachedCfiOp::Register {
                    reg: *reg,
                    target_reg: *target_reg,
                },
                wz_obj::CfiOp::NegateRaState => CachedCfiOp::NegateRaState,
                wz_obj::CfiOp::SignalFrame => CachedCfiOp::SignalFrame,
                wz_obj::CfiOp::DefCfaExpression(e) => CachedCfiOp::DefCfaExpression(e.clone()),
                wz_obj::CfiOp::Expression { reg, expr } => CachedCfiOp::Expression {
                    reg: *reg,
                    expr: expr.clone(),
                },
                wz_obj::CfiOp::ValExpression { reg, expr } => CachedCfiOp::ValExpression {
                    reg: *reg,
                    expr: expr.clone(),
                },
                wz_obj::CfiOp::Escape(raw) => CachedCfiOp::Escape(raw.clone()),
            })
            .collect()
    }

    fn rebuild_cfi_ops(ops: &[CachedCfiOp]) -> Vec<wz_obj::CfiOp> {
        ops.iter()
            .map(|op| match op {
                CachedCfiOp::AdvanceLoc(d) => wz_obj::CfiOp::AdvanceLoc(*d),
                CachedCfiOp::DefCfa { reg, offset } => wz_obj::CfiOp::DefCfa {
                    reg: *reg,
                    offset: *offset,
                },
                CachedCfiOp::DefCfaRegister(r) => wz_obj::CfiOp::DefCfaRegister(*r),
                CachedCfiOp::DefCfaOffset(o) => wz_obj::CfiOp::DefCfaOffset(*o),
                CachedCfiOp::Offset { reg, offset } => wz_obj::CfiOp::Offset {
                    reg: *reg,
                    offset: *offset,
                },
                CachedCfiOp::Restore(r) => wz_obj::CfiOp::Restore(*r),
                CachedCfiOp::RememberState => wz_obj::CfiOp::RememberState,
                CachedCfiOp::RestoreState => wz_obj::CfiOp::RestoreState,
                CachedCfiOp::SameValue(r) => wz_obj::CfiOp::SameValue(*r),
                CachedCfiOp::Undefined(r) => wz_obj::CfiOp::Undefined(*r),
                CachedCfiOp::Register { reg, target_reg } => wz_obj::CfiOp::Register {
                    reg: *reg,
                    target_reg: *target_reg,
                },
                CachedCfiOp::NegateRaState => wz_obj::CfiOp::NegateRaState,
                CachedCfiOp::SignalFrame => wz_obj::CfiOp::SignalFrame,
                CachedCfiOp::DefCfaExpression(e) => wz_obj::CfiOp::DefCfaExpression(e.clone()),
                CachedCfiOp::Expression { reg, expr } => wz_obj::CfiOp::Expression {
                    reg: *reg,
                    expr: expr.clone(),
                },
                CachedCfiOp::ValExpression { reg, expr } => wz_obj::CfiOp::ValExpression {
                    reg: *reg,
                    expr: expr.clone(),
                },
                CachedCfiOp::Escape(raw) => wz_obj::CfiOp::Escape(raw.clone()),
            })
            .collect()
    }

    fn extract_itanium_lsda(
        lsda: &wz_obj::ItaniumLsda,
        classify: &impl Fn(ObjSymbolId) -> Option<RelocTarget>,
    ) -> Option<CachedItaniumLsda> {
        let mut type_table = Vec::with_capacity(lsda.type_table.len());
        for entry in &lsda.type_table {
            type_table.push(match entry {
                None => None,
                Some(sym) => Some(classify(*sym)?),
            });
        }
        Some(CachedItaniumLsda {
            call_sites: lsda
                .call_sites
                .iter()
                .map(|cs| CachedItaniumCallSite {
                    start: cs.start,
                    length: cs.length,
                    landing_pad: cs.landing_pad,
                    action: cs.action,
                })
                .collect(),
            actions: lsda
                .actions
                .iter()
                .map(|a| CachedItaniumAction {
                    type_filter: a.type_filter,
                    next_disp: a.next_disp,
                })
                .collect(),
            type_table,
            filter_table: lsda.filter_table.clone(),
        })
    }

    fn rebuild_itanium_lsda(
        lsda: &CachedItaniumLsda,
        resolve: &impl Fn(&RelocTarget) -> Option<ObjSymbolId>,
    ) -> Option<wz_obj::ItaniumLsda> {
        let mut type_table = Vec::with_capacity(lsda.type_table.len());
        for entry in &lsda.type_table {
            type_table.push(match entry {
                None => None,
                Some(t) => Some(resolve(t)?),
            });
        }
        Some(wz_obj::ItaniumLsda {
            call_sites: lsda
                .call_sites
                .iter()
                .map(|cs| wz_obj::ItaniumCallSite {
                    start: cs.start,
                    length: cs.length,
                    landing_pad: cs.landing_pad,
                    action: cs.action,
                })
                .collect(),
            actions: lsda
                .actions
                .iter()
                .map(|a| wz_obj::ItaniumAction {
                    type_filter: a.type_filter,
                    next_disp: a.next_disp,
                })
                .collect(),
            type_table,
            filter_table: lsda.filter_table.clone(),
        })
    }

    pub(crate) fn rebuild_unwind(
        unwind: &CachedUnwind,
        resolve: &impl Fn(&RelocTarget) -> Option<ObjSymbolId>,
    ) -> Option<wz_obj::UnwindRecord> {
        match unwind {
            CachedUnwind::Win64 {
                begin_offset,
                prolog_size,
                frame_reg,
                frame_offset,
                codes,
                handler,
                eh_handler,
                unwind_handler,
                seh_func_info,
                chained_parent,
            } => {
                let r_codes = Self::rebuild_win64_codes(codes);
                let r_handler = match handler {
                    None => None,
                    Some(t) => Some(resolve(t)?),
                };
                let r_chained = match chained_parent {
                    None => None,
                    Some(t) => Some(resolve(t)?),
                };
                let r_seh = match seh_func_info {
                    None => None,
                    Some(info) => Some(Self::rebuild_msvc_seh(info, resolve)?),
                };
                Some(wz_obj::UnwindRecord::Win64Unwind {
                    begin_offset: *begin_offset,
                    prolog_size: *prolog_size,
                    frame_reg: *frame_reg,
                    frame_offset: *frame_offset,
                    codes: r_codes,
                    handler: r_handler,
                    eh_handler: *eh_handler,
                    unwind_handler: *unwind_handler,
                    seh_func_info: r_seh,
                    chained_parent: r_chained,
                })
            }
            CachedUnwind::DwarfCfi {
                cfi_ops,
                lsda,
                personality,
            } => Some(wz_obj::UnwindRecord::DwarfCfi {
                cfi_ops: Self::rebuild_cfi_ops(cfi_ops),
                lsda: match lsda {
                    None => None,
                    Some(l) => Some(Self::rebuild_itanium_lsda(l, resolve)?),
                },
                personality: match personality {
                    None => None,
                    Some(t) => Some(resolve(t)?),
                },
            }),
            CachedUnwind::MachoCompact {
                encoding,
                fallback_cfi,
                lsda,
                personality,
            } => Some(wz_obj::UnwindRecord::MachoCompact {
                encoding: *encoding,
                fallback_cfi: fallback_cfi.as_deref().map(Self::rebuild_cfi_ops),
                lsda: match lsda {
                    None => None,
                    Some(l) => Some(Self::rebuild_itanium_lsda(l, resolve)?),
                },
                personality: match personality {
                    None => None,
                    Some(t) => Some(resolve(t)?),
                },
            }),
            CachedUnwind::WinArm64 {
                packed_or_xdata,
                handler,
                seh_func_info,
            } => Some(wz_obj::UnwindRecord::WinArm64Unwind {
                packed_or_xdata: Self::rebuild_win_arm64_data(packed_or_xdata),
                handler: match handler {
                    None => None,
                    Some(t) => Some(resolve(t)?),
                },
                seh_func_info: match seh_func_info {
                    None => None,
                    Some(info) => Some(Self::rebuild_msvc_seh(info, resolve)?),
                },
            }),
            CachedUnwind::CoffGccSeh {
                base,
                handler,
                lsda,
            } => Some(wz_obj::UnwindRecord::CoffGccSeh {
                base: match base {
                    CachedCoffGccUnwindBase::Win64 {
                        prolog_size,
                        frame_reg,
                        frame_offset,
                        codes,
                    } => wz_obj::CoffGccUnwindBase::Win64 {
                        prolog_size: *prolog_size,
                        frame_reg: *frame_reg,
                        frame_offset: *frame_offset,
                        codes: Self::rebuild_win64_codes(codes),
                    },
                    CachedCoffGccUnwindBase::WinArm64(data) => {
                        wz_obj::CoffGccUnwindBase::WinArm64(Self::rebuild_win_arm64_data(data))
                    }
                },
                handler: match handler {
                    None => None,
                    Some(t) => Some(resolve(t)?),
                },
                lsda: match lsda {
                    None => None,
                    Some(l) => Some(Self::rebuild_itanium_lsda(l, resolve)?),
                },
            }),
            CachedUnwind::None | CachedUnwind::RawBytes(_) => None,
        }
    }
}

impl wz_x86_64::MonoBodyHook for WzMonoBodyHook<'_> {
    fn lookup(
        &self,
        sym_ctx: &wz_x86_64::MonoSymContext<'_>,
        func: &wz_ir::Function,
        alloc_sym: &mut dyn FnMut() -> wz_x86_64::SymRef,
    ) -> wz_x86_64::MonoLookup<(wz_x86_64::CompiledFunction, Vec<wz_x86_64::CompiledFunclet>)> {
        let Some(canon) = self.canonicalize(sym_ctx, func) else {
            self.local_skips.fetch_add(1, AtomicOrdering::Relaxed);
            GLOBAL_MONO_STATS.skips.fetch_add(1, AtomicOrdering::Relaxed);
            return wz_x86_64::MonoLookup::Miss(None);
        };
        let Some(body) = mono_cache::lookup_mono_body(self.cache, &canon.cache_key) else {
            self.record_lookup(func.insts.len(), false);
            return wz_x86_64::MonoLookup::Miss(Some(Box::new(canon)));
        };

        let mut funclet_syms = Vec::with_capacity(body.funclets.len());
        for _ in 0..body.funclets.len() {
            funclet_syms.push(alloc_sym());
        }
        let resolve = |t: &RelocTarget| {
            Self::resolve_target(t, sym_ctx, func.id, &canon.bindings, &funclet_syms)
        };

        let mut relocs = Vec::with_capacity(body.relocs.len());
        for r in &body.relocs {
            let Some(symbol) = resolve(&r.target) else {
                return wz_x86_64::MonoLookup::Miss(Some(Box::new(canon)));
            };
            relocs.push(ObjRelocation {
                offset: r.offset,
                symbol,
                kind: wire_to_reloc_kind(r.kind),
                addend: r.addend,
            });
        }
        let Some(unwind) = Self::rebuild_unwind(&body.unwind, &resolve) else {
            return wz_x86_64::MonoLookup::Miss(Some(Box::new(canon)));
        };

        let mut inst_offsets = Vec::with_capacity(body.inst_offsets.len());
        if sym_ctx.emit_debug {
            for &(canon_idx, byte_off) in &body.inst_offsets {
                let Some(&raw_iid) = canon.canon_inst_ids.get(canon_idx as usize) else {
                    return wz_x86_64::MonoLookup::Miss(Some(Box::new(canon)));
                };
                inst_offsets.push((raw_iid, byte_off));
            }
        }

        let safe_fn_name = func.name.replace('\0', "_");
        let mut funclets = Vec::with_capacity(body.funclets.len());
        for (idx, fl) in body.funclets.iter().enumerate() {
            let mut fl_relocs = Vec::with_capacity(fl.relocs.len());
            for r in &fl.relocs {
                let Some(symbol) = resolve(&r.target) else {
                    return wz_x86_64::MonoLookup::Miss(Some(Box::new(canon)));
                };
                fl_relocs.push(ObjRelocation {
                    offset: r.offset,
                    symbol,
                    kind: wire_to_reloc_kind(r.kind),
                    addend: r.addend,
                });
            }
            let Some(fl_unwind) = Self::rebuild_unwind(&fl.unwind, &resolve) else {
                return wz_x86_64::MonoLookup::Miss(Some(Box::new(canon)));
            };
            let name = if fl.is_catch {
                format!("?catch${idx}@0@{safe_fn_name}")
            } else {
                format!("?dtor${idx}@0@{safe_fn_name}")
            };
            funclets.push(wz_x86_64::CompiledFunclet {
                sym: funclet_syms[idx],
                name,
                bytes: fl.code_bytes.clone(),
                relocs: fl_relocs,
                align: fl.align,
                unwind: fl_unwind,
                section_override: fl.section_override.clone(),
            });
        }

        self.record_lookup(func.insts.len(), true);
        wz_x86_64::MonoLookup::Hit((
            wz_x86_64::CompiledFunction {
                func: func.id,
                bytes: body.code_bytes,
                relocs,
                align: body.align,
                unwind,
                inst_offsets,
            },
            funclets,
        ))
    }

    fn store(
        &self,
        sym_ctx: &wz_x86_64::MonoSymContext<'_>,
        func: &wz_ir::Function,
        compiled: &wz_x86_64::CompiledFunction,
        funclets: &[wz_x86_64::CompiledFunclet],
        miss_token: Box<dyn std::any::Any>,
    ) {
        let Ok(canon) = miss_token.downcast::<mono_cache::CanonicalFunction>() else {
            return;
        };
        let Some(&self_sym) = sym_ctx.func_syms.get(func.id.index()) else {
            return;
        };

        let mut funclet_syms: FxHashMap<u32, u32> = FxHashMap::default();
        for (idx, fl) in funclets.iter().enumerate() {
            funclet_syms.insert(fl.sym.0, idx as u32);
        }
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

        let classify_parent = |sym: ObjSymbolId| {
            Self::classify_sym(
                sym,
                self_sym,
                false,
                &funclet_syms,
                &ext_sym_to_ord,
                &helper_sym_to_name,
            )
        };
        let classify_funclet = |sym: ObjSymbolId| {
            Self::classify_sym(
                sym,
                self_sym,
                true,
                &funclet_syms,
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

        let mut c_funclets = Vec::with_capacity(funclets.len());
        for fl in funclets {
            let is_catch = fl.name.starts_with("?catch$");
            let mut fl_relocs = Vec::with_capacity(fl.relocs.len());
            for r in &fl.relocs {
                let Some(target) = classify_funclet(r.symbol) else {
                    return;
                };
                fl_relocs.push(RelocTemplate {
                    offset: r.offset,
                    kind: reloc_kind_to_wire(r.kind),
                    target,
                    addend: r.addend,
                });
            }
            let Some(fl_unwind) = Self::extract_unwind(&fl.unwind, &classify_funclet) else {
                return;
            };
            c_funclets.push(CachedFunclet {
                is_catch,
                code_bytes: fl.bytes.clone(),
                align: fl.align,
                relocs: fl_relocs,
                unwind: fl_unwind,
                section_override: fl.section_override.clone(),
            });
        }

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
            funclets: c_funclets,
            inst_offsets,
            outline_meta: None,
        };
        if mono_cache::store_mono_body(self.cache, &canon.cache_key, &body).is_ok() {
            self.local_stores.fetch_add(1, AtomicOrdering::Relaxed);
            GLOBAL_MONO_STATS.stores.fetch_add(1, AtomicOrdering::Relaxed);
        }
    }
}

impl WzMonoBodyHook<'_> {
    pub(crate) fn canonicalize_arm64(
        &self,
        sym_ctx: &wz_arm64::MonoSymContext<'_>,
        func: &wz_ir::Function,
    ) -> Option<mono_cache::CanonicalFunction> {
        if func.insts.len() < self.min_insts {
            return None;
        }
        let debug_mode = if sym_ctx.emit_debug {
            DebugInfoMode::LineTablesOnly
        } else {
            DebugInfoMode::None
        };
        let ctx = MonoCacheContext {
            compiler_fingerprint: &self.info.build_id,
            target: self.target,
            cpu_tune: &self.info.cpu_tune,
            opt_level: self.opt_level,
            reloc_model: &self.info.reloc_model,
            unwind_model: &self.info.unwind_model,
            debug_mode,
            source_span_hash: None,
            post_opt: true,
            patchable_min_prefix: sym_ctx.patchable_min_prefix,
            pic: sym_ctx.pic,
            extern_data: sym_ctx.extern_data,
            fn_align_override: None,
        };
        let mut canon = mono_cache::canonicalize_defined_function(sym_ctx.module, func, &ctx)?;
        if let Some(nw_bits) = self.arm64_nounwind_by_fid.as_deref() {
            canon.cache_key =
                fold_arm64_nounwind_bits(canon.cache_key, func.id, &canon.bindings, nw_bits);
        }
        Some(canon)
    }

    pub(crate) fn resolve_target_arm64(
        target: &RelocTarget,
        sym_ctx: &wz_arm64::MonoSymContext<'_>,
        func_id: wz_ir::FuncId,
        bindings: &[mono_cache::ConcreteSymbol],
    ) -> Option<ObjSymbolId> {
        match target {
            RelocTarget::None | RelocTarget::ConstPool(_) | RelocTarget::Funclet(_) => None,
            RelocTarget::SelfFunc | RelocTarget::SelfParent => {
                sym_ctx.func_syms.get(func_id.index()).map(|s| ObjSymbolId(s.0))
            }
            RelocTarget::ExtRef(ord) => match bindings.get(*ord as usize)?.kind {
                ConcreteSymbolKind::Func(fid) => {
                    sym_ctx.func_syms.get(fid.index()).map(|s| ObjSymbolId(s.0))
                }
                ConcreteSymbolKind::Data(did) => {
                    sym_ctx.data_syms.get(did.index()).map(|s| ObjSymbolId(s.0))
                }
            },
            RelocTarget::RuntimeHelper(name) => {
                if name.as_str() == "__wz_copy_dyn_32" {
                    sym_ctx.copy_dyn_32_sym.map(|s| ObjSymbolId(s.0))
                } else {
                    sym_ctx
                        .helpers
                        .iter()
                        .find(|h| h.name == name.as_str())
                        .map(|h| ObjSymbolId(h.sym.0))
                }
            }
        }
    }
}

#[cfg(test)]
mod win_arm64_mono_tests {
    use super::*;

    #[test]
    fn extract_and_rebuild_win_arm64_and_coff_gcc_seh() {
        let classify = |sym: ObjSymbolId| match sym.0 {
            10 => Some(RelocTarget::RuntimeHelper("__CxxFrameHandler3".to_owned())),
            11 => Some(RelocTarget::Funclet(0)),
            12 => Some(RelocTarget::Funclet(1)),
            20 => Some(RelocTarget::ExtRef(0)),
            21 => Some(RelocTarget::ExtRef(1)),
            _ => None,
        };
        let resolve = |t: &RelocTarget| match t {
            RelocTarget::RuntimeHelper(name) if name == "__CxxFrameHandler3" => {
                Some(ObjSymbolId(10))
            }
            RelocTarget::Funclet(0) => Some(ObjSymbolId(11)),
            RelocTarget::Funclet(1) => Some(ObjSymbolId(12)),
            RelocTarget::ExtRef(0) => Some(ObjSymbolId(20)),
            RelocTarget::ExtRef(1) => Some(ObjSymbolId(21)),
            _ => None,
        };

        let packed = wz_obj::UnwindRecord::WinArm64Unwind {
            packed_or_xdata: wz_obj::WinArm64UnwindData::Packed(0x0040_0001),
            handler: None,
            seh_func_info: None,
        };
        let c_packed = WzMonoBodyHook::extract_unwind(&packed, &classify).unwrap();
        assert_eq!(
            WzMonoBodyHook::rebuild_unwind(&c_packed, &resolve).unwrap(),
            packed
        );

        let extended = wz_obj::UnwindRecord::WinArm64Unwind {
            packed_or_xdata: wz_obj::WinArm64UnwindData::Extended {
                epilog_in_header: false,
                epilog_scopes: vec![wz_obj::WinArm64EpilogScope {
                    start_offset: 20,
                    start_index: 3,
                }],
                unwind_codes: vec![0xE1, 0x81, 0xE4, 0xE1, 0x81, 0xE4],
            },
            handler: Some(ObjSymbolId(10)),
            seh_func_info: Some(wz_obj::MsvcSehFuncInfo {
                magic_number: 0x1993_0522,
                max_state: 2,
                unwind_map: vec![
                    wz_obj::MsvcUnwindMapEntry {
                        to_state: -1,
                        action: Some(ObjSymbolId(11)),
                    },
                    wz_obj::MsvcUnwindMapEntry {
                        to_state: 0,
                        action: None,
                    },
                ],
                try_blocks: vec![wz_obj::MsvcTryBlockMapEntry {
                    try_low: 0,
                    try_high: 0,
                    catch_high: 1,
                    handlers: vec![wz_obj::MsvcHandlerType {
                        adjectives: 0x40,
                        type_desc: None,
                        catch_obj_disp: 0,
                        catch_handler: ObjSymbolId(12),
                        disp_frame: 16,
                    }],
                }],
                ip_to_state: vec![wz_obj::MsvcIpToStateEntry {
                    ip_offset: 8,
                    state: 0,
                }],
                disp_unwind_help: -8,
                eh_flags: 1,
            }),
        };
        let c_ext = WzMonoBodyHook::extract_unwind(&extended, &classify).unwrap();
        assert_eq!(
            WzMonoBodyHook::rebuild_unwind(&c_ext, &resolve).unwrap(),
            extended
        );

        let gcc_seh = wz_obj::UnwindRecord::CoffGccSeh {
            base: wz_obj::CoffGccUnwindBase::WinArm64(wz_obj::WinArm64UnwindData::Extended {
                epilog_in_header: false,
                epilog_scopes: vec![wz_obj::WinArm64EpilogScope {
                    start_offset: 12,
                    start_index: 2,
                }],
                unwind_codes: vec![0x81, 0xE4, 0x81, 0xE4],
            }),
            handler: Some(ObjSymbolId(20)),
            lsda: Some(wz_obj::ItaniumLsda {
                call_sites: vec![wz_obj::ItaniumCallSite {
                    start: 4,
                    length: 4,
                    landing_pad: 8,
                    action: 1,
                }],
                actions: vec![wz_obj::ItaniumAction {
                    type_filter: 1,
                    next_disp: 0,
                }],
                type_table: vec![Some(ObjSymbolId(21))],
                filter_table: Vec::new(),
            }),
        };
        let c_gcc = WzMonoBodyHook::extract_unwind(&gcc_seh, &classify).unwrap();
        assert_eq!(
            WzMonoBodyHook::rebuild_unwind(&c_gcc, &resolve).unwrap(),
            gcc_seh
        );
    }
}

