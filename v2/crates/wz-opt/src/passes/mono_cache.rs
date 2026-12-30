//! Cross-Crate Alpha-Canonicalized Monomorphization Cache (`06-wz-opt.md` §5.8).
//!
//! Decouples structurally identical generic instantiations across independent
//! crates from crate-local symbol hashes, local SSA/block/slot numbering, and
//! module-local `FuncId`/`DataId` handles, storing relocatable machine-code
//! templates inside `wz_runtime::ContentCache` (`WFC6` namespace
//! [`WFC6_NS_MONO_BODY`]):
//!
//! 1. **Symbol Disambiguator Stripping** ([`strip_crate_disambiguator`]):
//!    Removes Rust legacy (`::h<16hex>`, `_ZN...17h<16hex>E`, `[<hex>]`) and
//!    Rust v0 (`_R...Cs<base62>_`) crate disambiguators.
//! 2. **Alpha-Canonicalization** ([`canonicalize_function`]):
//!    Walks reachable CFG blocks in deterministic RPO, renumbering `BlockId` ->
//!    `b0..`, `ValueId` -> `v0..`, `SlotId` -> `s0..`, and abstracting every
//!    external `FuncId`/`DataId` reference in first-encounter order into
//!    `ExtRef(0), ExtRef(1), ...` paired with its exact ABI signature hash and
//!    (for acyclic immutable `.rodata` globals) its BLAKE3 content hash.
//! 3. **Domain-Separated BLAKE3 Keying**:
//!    Hashes `"WZ_MONO_WFC6_V1"`, compiler fingerprint, target triple/features,
//!    CPU tune, per-function `target_features`, `OptLevel`, relocation/unwind
//!    models, debug info mode (bypassing or mixing `source_span_hash` under
//!    [`DebugInfoMode::Full`]), canonical IR stream, and external-reference ABI
//!    signatures & rodata hashes.
//! 4. **Zero-`unsafe` `WFC6` Codec & Relocation Binding**:
//!    [`store_mono_body`], [`lookup_mono_body`], and [`bind_reloc_templates`]
//!    persist, retrieve, and invertibly rebind cached machine-code bodies to
//!    each crate's concrete symbols.

#[path = "mono_cache_ext.rs"]
mod ext;
pub use ext::{CachedCoffGccUnwindBase, CachedWinArm64EpilogScope, CachedWinArm64UnwindData};

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AbiExt, AsmOperandKind, BlockId, CallTarget, ConstData, DataId, DataSection, EhAux, EhClause,
    FuncEntry, FuncId, Function, GlobalRef, InstFlags, Linkage, Module, Opcode, ParamKind,
    Signature, TypeId, ValueId, Visibility,
};
use wz_runtime::ContentCache;
use wz_target::{CallingConv, CpuFeatures, OptLevel, TargetSpec};

use crate::analysis::CfgInfo;
use crate::passes::util::mask_bits;

#[path = "mono_cache_outline.rs"]
mod outline_codec;
pub use outline_codec::{CachedOutlineMeta, CachedShrinkWrapOffsets};

/// `WFC6` cache namespace reserved for cross-crate canonicalized monomorphization bodies.
pub const WFC6_NS_MONO_BODY: u32 = 2;

const MONO_KEY_DOMAIN: &[u8] = b"WZ_MONO_WFC6_V2";
const FUNC_ABI_DOMAIN: &[u8] = b"WZ_FUNC_ABI_V1";
const DATA_ABI_DOMAIN: &[u8] = b"WZ_DATA_ABI_V2";
const RODATA_CONTENT_DOMAIN: &[u8] = b"WZ_RODATA_V1";

const MONO_BODY_MAGIC: [u8; 4] = *b"WZMB";
const MONO_BODY_VERSION: u32 = 4;
const MAX_RODATA_RELOC_DEPTH: usize = 8;

/// Debug-info fidelity mode governing cache eligibility and keying (`06-wz-opt.md` §5.8).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DebugInfoMode {
    /// No debug info emitted; full cross-crate caching enabled.
    #[default]
    None,
    /// Line-tables-only mode; caching enabled (canonical `inst_offsets` remapped on hit).
    LineTablesOnly,
    /// Full DWARF/CodeView debug info; requires `source_span_hash` in key or bypasses cache.
    Full,
}

/// Compilation environment context hashed into every monomorphization cache key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MonoCacheContext<'a> {
    pub compiler_fingerprint: &'a [u8],
    pub target: TargetSpec,
    pub cpu_tune: &'a str,
    pub opt_level: OptLevel,
    pub reloc_model: &'a str,
    pub unwind_model: &'a str,
    pub debug_mode: DebugInfoMode,
    pub source_span_hash: Option<[u8; 32]>,
    /// When `true`, canonicalizes post-optimization IR for machine-code body caching:
    /// - allows module-local `FuncEntry::Defined` callees (bound via `ExtRef(ordinal)`),
    /// - skips `.rodata` content hashing (codegen references data only via relocations),
    /// - hashes all `func.slots` in exact slice order and preserves raw slot indices,
    /// - skips functions containing `InlineAsm`.
    pub post_opt: bool,
    /// Minimum patchable prologue prefix (`0` = disabled, `5` = standard, `14` = wide mode).
    pub patchable_min_prefix: usize,
    /// Position-independent code mode.
    pub pic: bool,
    /// Per-`DataId` external declaration flags (indexed by `DataId::index()`).
    pub extern_data: &'a [bool],
    /// Optional function alignment override in bytes (e.g. `#[repr(align)]` / `-Z fn-align`).
    pub fn_align_override: Option<u32>,
}

/// Concrete module-local symbol kind referenced by a canonicalized function.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ConcreteSymbolKind {
    Func(FuncId),
    Data(DataId),
}

/// Concrete module symbol binding paired with its ABI signature hash and optional `.rodata` hash.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ConcreteSymbol {
    pub kind: ConcreteSymbolKind,
    pub abi_sig_hash: [u8; 32],
    pub rodata_content_hash: Option<[u8; 32]>,
}

/// Alpha-canonicalized function representation ready for `WFC6` cache lookup/insertion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalFunction {
    pub cache_key: [u8; 32],
    pub canonical_stream: Vec<u8>,
    pub bindings: Vec<ConcreteSymbol>,
    /// Ordered reachable-RPO instruction IDs (`canon_inst_idx -> wz_ir::InstId::raw()`),
    /// populated when `debug_mode != DebugInfoMode::None` for lossless `inst_offsets` remapping.
    pub canon_inst_ids: Vec<u32>,
}

macro_rules! define_wire_reloc_kinds {
    ($( $group:ident : { $($variant:ident : $tag:expr),+ $(,)? } ),+ $(,)?) => {
        /// Explicit, stable wire tags for object relocations (independent of enum discriminant order).
        #[derive(Copy, Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
        pub enum WireRelocKind {
            $($($variant,)+)+
        }

        impl WireRelocKind {
            /// Returns the stable numeric wire tag assigned to this relocation kind.
            pub const fn to_tag(self) -> u16 {
                match self {
                    $($(Self::$variant => $tag,)+)+
                }
            }

            /// Decodes a stable numeric wire tag back into a [`WireRelocKind`].
            pub const fn from_tag(tag: u16) -> Option<Self> {
                match tag {
                    $($($tag => Some(Self::$variant),)+)+
                    _ => None,
                }
            }
        }
    };
}

define_wire_reloc_kinds!(
    absolute: {
        Subtractor64: 0x0000,
        Abs64: 0x0001,
        Abs32: 0x0002,
        Abs32Signed: 0x0003,
    },
    x86_64: {
        PcRel32: 0x0100, PcRel64: 0x0110,
        PcRel32Off1: 0x0101,
        PcRel32Off2: 0x0102,
        PcRel32Off3: 0x0103,
        PcRel32Off4: 0x0104,
        PcRel32Off5: 0x0105,
        CallRel32: 0x0106,
        GotPcRel32: 0x0107,
        GotPcRelX32: 0x0108,
        GotLoadPcRel32: 0x0109,
        TlsGdX86: 0x010A,
        TlsIeX86: 0x010B,
        TlsLeX86: 0x010C, TlsLe64X86: 0x0111,
        TlsTlvX86: 0x010D, TlsLdX86: 0x010E, Dtpoff32X86: 0x010F,
    },
    arm64: {
        Arm64Branch26: 0x0200,
        Arm64Call26: 0x0201,
        Arm64Page21: 0x0202,
        Arm64PageOff12: 0x0203,
        Arm64PageOff12LdSt1: 0x0204,
        Arm64PageOff12LdSt2: 0x0205,
        Arm64PageOff12LdSt4: 0x0206,
        Arm64PageOff12LdSt8: 0x0207,
        Arm64PageOff12LdSt16: 0x0208,
        Arm64GotLoadPage21: 0x0209,
        Arm64GotLoadPageOff12: 0x020A,
        Arm64PointerToGot: 0x020B,
        Arm64TlsGdPage21: 0x020C, Arm64TlsLdPage21: 0x0216,
        Arm64TlsGdPageOff12: 0x020D, Arm64TlsLdPageOff12: 0x0217,
        Arm64TlsGdAddLo12: 0x020E, Arm64TlsLdDtpoffHi12: 0x0218,
        Arm64TlsGdCall: 0x020F, Arm64TlsLdDtpoffLo12: 0x0219,
        Arm64TlsIePage21: 0x0210,
        Arm64TlsIePageOff12: 0x0211,
        Arm64TlsLeHi12: 0x0212,
        Arm64TlsLeLo12: 0x0213,
        Arm64TlvpLoadPage21: 0x0214,
        Arm64TlvpLoadPageOff12: 0x0215,
    },
    coff: {
        CoffRel32: 0x0300,
        CoffRel32Off1: 0x0301,
        CoffRel32Off2: 0x0302,
        CoffRel32Off3: 0x0303,
        CoffRel32Off4: 0x0304,
        CoffRel32Off5: 0x0305,
        CoffAddr64: 0x0306,
        CoffAddr32Nb: 0x0307,
        CoffSecRel: 0x0308,
        CoffSection: 0x0309,
        CoffArm64Branch26: 0x030A,
        CoffArm64PageBaseRel21: 0x030B,
        CoffArm64PageOffset12A: 0x030C,
        CoffArm64PageOffset12L: 0x030D,
        CoffArm64SecRelHigh12A: 0x030E,
        CoffArm64SecRelLow12A: 0x030F,
        CoffArm64SecRelLow12L: 0x0310,
    },
);

/// Structured relocation symbol target independent of module-local IDs.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RelocTarget {
    None,
    ExtRef(u32),
    RuntimeHelper(String),
    SelfFunc,
    SelfParent,
    Funclet(u32),
    ConstPool(u32),
}

impl RelocTarget {
    #[inline]
    pub const fn is_funclet(&self) -> bool {
        matches!(self, Self::Funclet(_))
    }
}

/// Relocatable machine-code patch template bound via [`RelocTarget`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RelocTemplate {
    pub offset: u32,
    pub kind: WireRelocKind,
    pub target: RelocTarget,
    pub addend: i64,
}

impl RelocTemplate {
    #[inline]
    pub const fn new(offset: u32, kind: WireRelocKind, target: RelocTarget, addend: i64) -> Self {
        Self {
            offset,
            kind,
            target,
            addend,
        }
    }
}

/// Serializable mirror of Win64 `UNWIND_CODE`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CachedWin64UnwindCode {
    pub prolog_offset: u8,
    pub op: CachedWin64UnwindOp,
}

/// Unwind opcode payload for a single Win64 `UNWIND_CODE` record.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CachedWin64UnwindOp {
    PushNonVol(u8),
    SetFpReg,
    AllocSmall(u32),
    AllocLarge(u32),
    SaveNonVol { reg: u8, stack_offset: u32 },
    SaveNonVolFar { reg: u8, stack_offset: u32 },
    SaveXmm128 { reg: u8, stack_offset: u32 },
    SaveXmm128Far { reg: u8, stack_offset: u32 },
    PushMachFrame(bool),
}

impl CachedWin64UnwindCode {
    #[inline]
    pub const fn prolog_offset(&self) -> u8 {
        self.prolog_offset
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CachedMsvcUnwindMapEntry {
    pub to_state: i32,
    pub action: Option<RelocTarget>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CachedMsvcHandlerType {
    pub adjectives: u32,
    pub type_desc: Option<RelocTarget>,
    pub catch_obj_disp: i32,
    pub catch_handler: RelocTarget,
    pub disp_frame: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CachedMsvcTryBlockMapEntry {
    pub try_low: i32,
    pub try_high: i32,
    pub catch_high: i32,
    pub handlers: Vec<CachedMsvcHandlerType>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CachedMsvcIpToStateEntry {
    pub ip_offset: u32,
    pub state: i32,
}

/// Serializable mirror of MSVC `__CxxFrameHandler3` `FuncInfo`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CachedMsvcSehFuncInfo {
    pub magic_number: u32,
    pub max_state: i32,
    pub unwind_map: Vec<CachedMsvcUnwindMapEntry>,
    pub try_blocks: Vec<CachedMsvcTryBlockMapEntry>,
    pub ip_to_state: Vec<CachedMsvcIpToStateEntry>,
    pub disp_unwind_help: i32,
    pub eh_flags: u32,
}

/// Serializable mirror of DWARF CFI instructions.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CachedCfiOp {
    AdvanceLoc(u32),
    DefCfa { reg: u16, offset: u64 },
    DefCfaRegister(u16),
    DefCfaOffset(u64),
    Offset { reg: u16, offset: i64 },
    Restore(u16),
    RememberState,
    RestoreState,
    SameValue(u16),
    Undefined(u16),
    Register { reg: u16, target_reg: u16 },
    NegateRaState,
    SignalFrame,
    DefCfaExpression(Vec<u8>),
    Expression { reg: u16, expr: Vec<u8> },
    ValExpression { reg: u16, expr: Vec<u8> },
    Escape(Vec<u8>),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CachedItaniumCallSite {
    pub start: u32,
    pub length: u32,
    pub landing_pad: u32,
    pub action: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CachedItaniumAction {
    pub type_filter: i32,
    pub next_disp: i32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CachedItaniumLsda {
    pub call_sites: Vec<CachedItaniumCallSite>,
    pub actions: Vec<CachedItaniumAction>,
    pub type_table: Vec<Option<RelocTarget>>,
    pub filter_table: Vec<u8>,
}

/// Structured platform unwind payload stored inside [`CachedMachineBody`] and [`CachedFunclet`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CachedUnwind {
    #[default]
    None,
    /// Opaque unwind bytes (for SysV/DWARF or generic targets).
    RawBytes(Vec<u8>),
    Win64 {
        prolog_size: u8,
        frame_reg: u8,
        frame_offset: u8,
        codes: Vec<CachedWin64UnwindCode>,
        handler: Option<RelocTarget>,
        eh_handler: bool,
        unwind_handler: bool,
        seh_func_info: Option<CachedMsvcSehFuncInfo>,
        chained_parent: Option<RelocTarget>,
    },
    DwarfCfi {
        cfi_ops: Vec<CachedCfiOp>,
        lsda: Option<CachedItaniumLsda>,
        personality: Option<RelocTarget>,
    },
    MachoCompact {
        encoding: u32,
        fallback_cfi: Option<Vec<CachedCfiOp>>,
        lsda: Option<CachedItaniumLsda>,
        personality: Option<RelocTarget>,
    },
    WinArm64 {
        packed_or_xdata: CachedWinArm64UnwindData,
        handler: Option<RelocTarget>,
        seh_func_info: Option<CachedMsvcSehFuncInfo>,
    },
    CoffGccSeh {
        base: CachedCoffGccUnwindBase,
        handler: Option<RelocTarget>,
        lsda: Option<CachedItaniumLsda>,
    },
}

/// Cached outlined backend funclet (e.g., Windows MSVC SEH `?dtor$N` / `?catch$N`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedFunclet {
    pub is_catch: bool,
    pub code_bytes: Vec<u8>,
    pub align: u32,
    pub relocs: Vec<RelocTemplate>,
    pub unwind: CachedUnwind,
    pub section_override: Option<String>,
}

/// Cached relocatable machine-code body stored in `WFC6` under [`WFC6_NS_MONO_BODY`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedMachineBody {
    pub code_bytes: Vec<u8>,
    pub align: u32,
    pub relocs: Vec<RelocTemplate>,
    pub unwind: CachedUnwind,
    pub funclets: Vec<CachedFunclet>,
    /// Canonical `(canon_inst_idx, byte_offset)` pairs for remapping `-O0 -g` debug line tables.
    pub inst_offsets: Vec<(u32, u32)>,
    /// Optional backend outlining metadata (AArch64 `OutlineFuncMeta`) preserved across cache hits.
    pub outline_meta: Option<CachedOutlineMeta>,
}

/// Strips crate-local mangling disambiguators and `DefPathHash` suffixes from a Rust symbol name.
///
/// Handles:
/// - Demangled / legacy trailing `::h<16hex>` hashes (`foo::bar::h0123456789abcdef` -> `foo::bar`),
/// - Bracketed crate disambiguators (`crate_name[0123456789abcdef]::foo` -> `crate_name::foo`),
/// - Legacy mangled `_ZN...17h<16hex>E` / `__ZN...17h<16hex>E` hash components,
/// - Rust v0 mangled `_R...Cs<base62>_<len><ident>` / `__R...` crate disambiguators.
pub fn strip_crate_disambiguator(sym: &str) -> String {
    // 1. Legacy mangled symbol `_ZN...17h<16hex>E` (with optional Mach-O leading `_`).
    if (sym.starts_with("_ZN") || sym.starts_with("__ZN")) && sym.ends_with('E') {
        let body = &sym[..sym.len() - 1];
        if body.len() >= 19 {
            let suffix = &body[body.len() - 19..];
            if suffix.starts_with("17h") && suffix[3..].bytes().all(|b| b.is_ascii_hexdigit()) {
                let mut out = String::with_capacity(sym.len() - 19);
                out.push_str(&body[..body.len() - 19]);
                out.push('E');
                return out;
            }
        }
        return sym.to_owned();
    }

    // 2. Rust v0 mangled symbol `_R...` / `__R...`: strip `s<base62>_` right after `C` before length/ident.
    if sym.starts_with("_R") || sym.starts_with("__R") {
        let bytes = sym.as_bytes();
        let mut out = String::with_capacity(sym.len());
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'C' && i + 2 < bytes.len() && bytes[i + 1] == b's' {
                let mut j = i + 2;
                while j < bytes.len() && bytes[j].is_ascii_alphanumeric() {
                    j += 1;
                }
                if j > i + 2
                    && j + 1 < bytes.len()
                    && bytes[j] == b'_'
                    && (bytes[j + 1].is_ascii_digit() || bytes[j + 1] == b'u')
                {
                    out.push('C');
                    i = j + 1;
                    continue;
                }
            }
            out.push(bytes[i] as char);
            i += 1;
        }
        return out;
    }

    // 3. Demangled / path-style symbols: strip trailing `::h<16hex>` and inline `[<hex>]` disambiguators.
    let mut trimmed = sym;
    while trimmed.len() >= 19 {
        let tail = &trimmed[trimmed.len() - 19..];
        if tail.starts_with("::h") && tail[3..].bytes().all(|b| b.is_ascii_hexdigit()) {
            trimmed = &trimmed[..trimmed.len() - 19];
        } else {
            break;
        }
    }

    // Strip crate disambiguator brackets `[<8..=32 hex digits>]` followed by `::` or end-of-string.
    let mut out = String::with_capacity(trimmed.len());
    let bytes = trimmed.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'[' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_hexdigit() {
                j += 1;
            }
            let hex_len = j - (i + 1);
            if (8..=32).contains(&hex_len)
                && j < bytes.len()
                && bytes[j] == b']'
                && (j + 1 == bytes.len() || trimmed[j + 1..].starts_with("::"))
            {
                i = j + 1;
                continue;
            }
        }
        let ch = trimmed[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Alpha-canonicalizes `func_id` inside `module` and computes its cross-crate BLAKE3 `cache_key`.
///
/// Returns `None` if `func_id` is not a non-empty defined function, or when
/// `ctx.debug_mode == DebugInfoMode::Full` and `ctx.source_span_hash.is_none()`
/// (safely bypassing caching when full debug spans are unavailable).
pub fn canonicalize_function(
    module: &Module,
    func_id: FuncId,
    ctx: &MonoCacheContext<'_>,
) -> Option<CanonicalFunction> {
    let func = module.defined_func(func_id)?;
    canonicalize_defined_function(module, func, ctx)
}

/// Alpha-canonicalizes an explicit [`Function`] body (such as a backend-legalized clone of
/// `module.defined_func(func.id)`) against `module` and computes its BLAKE3 `cache_key`.
///
/// Returns `None` if `func.blocks` is empty, if its RPO is empty, if `ctx.post_opt` encounters
/// `InlineAsm`, or when `ctx.debug_mode == DebugInfoMode::Full` without `ctx.source_span_hash`.
pub fn canonicalize_defined_function(
    module: &Module,
    func: &Function,
    ctx: &MonoCacheContext<'_>,
) -> Option<CanonicalFunction> {
    if ctx.debug_mode == DebugInfoMode::Full && ctx.source_span_hash.is_none() {
        return None;
    }

    let func_id = func.id;
    if func.blocks.is_empty() {
        return None;
    }

    let cfg = CfgInfo::compute(func);
    let rpo = cfg.rpo();
    if rpo.is_empty() {
        return None;
    }

    let mut enc = ByteEncoder::new();
    let mut symtab = SymbolBindingTable::new(func_id, ctx.post_opt, ctx.extern_data);

    // 1. Canonical function ABI signature, calling_conv, nakedness, personality, coldness,
    //    linkage, visibility, address significance, and parameter ValueFlags.
    enc.signature(&func.sig);
    enc.calling_conv(func.meta.calling_conv);
    enc.bool(func.meta.calling_conv == CallingConv::Naked);
    enc.linkage(func.meta.linkage);
    enc.visibility(func.meta.visibility);
    enc.bool(func.meta.address_significant);
    enc.bool(func.meta.cold);
    match func.meta.personality {
        None => enc.u8(0),
        Some(pers) => {
            enc.u8(1);
            symtab.encode_func(&mut enc, module, pers);
        }
    }
    for &p in &func.params {
        let flags = func.value_meta(p).map_or(0, |m| m.flags.raw());
        enc.u16(flags);
    }

    // In post-opt mode, hash ALL `func.slots` in exact slice order because `FrameLayout`
    // assigns stack offsets over the full `func.slots` slice (including unused slots).
    if ctx.post_opt {
        enc.u32(func.slots.len() as u32);
        for slot in &func.slots {
            enc.u32(slot.size); enc.u32(slot.align); enc.bool(slot.addr_taken); enc.bool(slot.scalable);
        }
    }

    // 2. Deterministic RPO numbering for `BlockId -> b0..`, `ValueId -> v0..`, `SlotId -> s0..`.
    let mut canon_bb: Vec<Option<u32>> = vec![None; func.blocks.len()];
    for (idx, &bb) in rpo.iter().enumerate() {
        canon_bb[bb.index()] = Some(idx as u32);
    }

    let mut canon_val: Vec<u32> = vec![u32::MAX; func.values.len()];
    let mut next_val: u32 = 0;
    for &p in &func.params {
        if p.is_valid() && p.index() < canon_val.len() {
            canon_val[p.index()] = next_val;
            next_val += 1;
        }
    }
    for &bb in rpo {
        for iid in func.block_insts(bb) {
            let res = func.insts[iid.index()].result;
            if res.is_valid() && res.index() < canon_val.len() {
                canon_val[res.index()] = next_val;
                next_val += 1;
            }
        }
    }

    let mut slot_remap: Vec<u32> = vec![u32::MAX; func.slots.len()];
    let mut next_slot: u32 = 0;

    let map_val = |raw: u32| -> u32 {
        let vid = ValueId::new(raw);
        if vid.is_valid() && vid.index() < canon_val.len() {
            canon_val[vid.index()]
        } else {
            u32::MAX
        }
    };
    let map_bb = |raw: u32| -> u32 {
        let bb = BlockId::new(raw);
        if bb.is_valid() && bb.index() < canon_bb.len() {
            canon_bb[bb.index()].unwrap_or(u32::MAX)
        } else {
            u32::MAX
        }
    };

    // 3. Emit RPO basic blocks and canonicalized instructions.
    let mut canon_inst_ids: Vec<u32> = Vec::new();
    let record_inst_ids = ctx.debug_mode != DebugInfoMode::None;
    enc.u32(rpo.len() as u32);
    for &bb in rpo {
        enc.bool(func.blocks[bb.index()].cold);
        let insts: Vec<_> = func.block_insts(bb).collect();
        enc.u32(insts.len() as u32);

        for iid in insts {
            let inst = func.insts[iid.index()];
            if ctx.post_opt && matches!(inst.op, Opcode::InlineAsm | Opcode::InlineAsmBr) {
                // Fail closed: inline asm templates may reference module-local labels or
                // directives that cannot be losslessly rebound across crates.
                return None;
            }
            if record_inst_ids {
                canon_inst_ids.push(iid.raw());
            }
            let ops = func.inst_raw_operands(&inst);
            enc.u16(inst.op as u16);
            enc.u16(inst.flags.raw());

            let res_ty = if inst.result.is_valid() {
                let ty = func.value_type(inst.result).unwrap_or(TypeId::INVALID);
                enc.u16(ty.raw());
                Some(ty)
            } else {
                enc.u16(TypeId::VOID.raw());
                None
            };

            match inst.op {
                Opcode::ConstInt => {
                    let bits = res_ty.and_then(TypeId::int_bits).unwrap_or(128);
                    let c = match func.aux_consts.get(inst.ops_start as usize) {
                        Some(ConstData::Int(v)) => mask_bits(*v, bits),
                        _ => 0,
                    };
                    enc.u128(c);
                }
                Opcode::ConstFloat => {
                    let c = match func.aux_consts.get(inst.ops_start as usize) {
                        Some(ConstData::Float(v)) => *v,
                        _ => 0,
                    };
                    enc.u128(c);
                }
                Opcode::ConstVec => {
                    if let Some(ConstData::Vec { bytes, len }) =
                        func.aux_consts.get(inst.ops_start as usize)
                    {
                        let n = (*len as usize).min(64);
                        enc.bytes(&bytes[..n]);
                    } else {
                        enc.u32(0);
                    }
                }
                Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::Unreachable => {}
                Opcode::Trap | Opcode::Fence => {
                    enc.u16(inst.aux);
                }
                Opcode::Phi => {
                    let mut incs: Vec<(u32, u32)> = func
                        .phi_incomings(&inst)
                        .into_iter()
                        .filter_map(|(pred, val)| {
                            let cpred = canon_bb.get(pred.index()).copied().flatten()?;
                            Some((cpred, map_val(val.raw())))
                        })
                        .collect();
                    incs.sort_unstable();
                    enc.u32(incs.len() as u32);
                    for (cp, cv) in incs {
                        enc.u32(cp);
                        enc.u32(cv);
                    }
                }
                Opcode::Jump => {
                    enc.u32(ops.first().copied().map_or(u32::MAX, map_bb));
                }
                Opcode::Branch => {
                    enc.u32(ops.first().copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(1).copied().map_or(u32::MAX, map_bb));
                    enc.u32(ops.get(2).copied().map_or(u32::MAX, map_bb));
                }
                Opcode::Switch => {
                    enc.u32(ops.first().copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(1).copied().map_or(u32::MAX, map_bb));
                    if let Some(sw) = func.aux_switches.get(inst.aux as usize) {
                        let mut sorted_cases: Vec<(u128, u32)> = sw
                            .cases
                            .iter()
                            .map(|&(k, tgt)| (k, map_bb(tgt.raw())))
                            .collect();
                        sorted_cases.sort_unstable_by_key(|&(k, _)| k);
                        enc.u32(sorted_cases.len() as u32);
                        for (k, ctgt) in sorted_cases {
                            enc.u128(k);
                            enc.u32(ctgt);
                        }
                    } else {
                        enc.u32(0);
                    }
                }
                Opcode::Call | Opcode::TailCall | Opcode::IndirectCall | Opcode::Invoke => {
                    if let Some(cd) = func.aux_calls.get(inst.aux as usize) {
                        match &cd.target {
                            CallTarget::Direct(callee) => {
                                enc.u8(0);
                                symtab.encode_func(&mut enc, module, *callee);
                            }
                            CallTarget::Indirect(sig) => {
                                enc.u8(1);
                                enc.signature(sig);
                            }
                        }
                        match cd.fixed_arg_count {
                            None => enc.u8(0),
                            Some(n) => {
                                enc.u8(1);
                                enc.u16(n);
                            }
                        }
                        match cd.funclet {
                            None => enc.u8(0),
                            Some(tok) => {
                                enc.u8(1);
                                enc.u32(map_val(tok.raw()));
                            }
                        }
                    } else {
                        enc.u8(0xFF);
                    }
                    if inst.op == Opcode::Invoke {
                        enc.u32(ops.first().copied().map_or(u32::MAX, map_bb));
                        enc.u32(ops.get(1).copied().map_or(u32::MAX, map_bb));
                        let args = ops.get(2..).unwrap_or(&[]);
                        enc.u32(args.len() as u32);
                        for &w in args {
                            enc.u32(map_val(w));
                        }
                    } else {
                        enc.u32(ops.len() as u32);
                        for &w in ops {
                            enc.u32(map_val(w));
                        }
                    }
                }
                Opcode::LandingPad => {
                    if let Some(EhAux::LandingPad {
                        personality,
                        is_cleanup,
                        clauses,
                    }) = func.aux_eh.get(inst.aux as usize)
                    {
                        symtab.encode_func(&mut enc, module, *personality);
                        enc.bool(*is_cleanup);
                        enc.u32(clauses.len() as u32);
                        for clause in clauses {
                            match clause {
                                EhClause::Catch(gref) => {
                                    enc.u8(0);
                                    symtab.encode_global(&mut enc, module, *gref);
                                }
                                EhClause::CatchAll => enc.u8(1),
                                EhClause::Filter(grefs) => {
                                    enc.u8(2);
                                    enc.u32(grefs.len() as u32);
                                    for &gref in grefs {
                                        symtab.encode_global(&mut enc, module, gref);
                                    }
                                }
                            }
                        }
                    } else {
                        enc.u32(u32::MAX);
                    }
                }
                Opcode::CatchSwitch => {
                    if let Some(EhAux::CatchSwitch {
                        parent_pad,
                        handlers,
                        unwind_dest,
                    }) = func.aux_eh.get(inst.aux as usize)
                    {
                        match parent_pad {
                            None => enc.u8(0),
                            Some(p) => {
                                enc.u8(1);
                                enc.u32(map_val(p.raw()));
                            }
                        }
                        enc.u32(handlers.len() as u32);
                        for &h in handlers {
                            enc.u32(map_bb(h.raw()));
                        }
                        match unwind_dest {
                            None => enc.u8(0),
                            Some(u) => {
                                enc.u8(1);
                                enc.u32(map_bb(u.raw()));
                            }
                        }
                    } else {
                        enc.u8(0xFF);
                    }
                }
                Opcode::CatchRet => {
                    enc.u32(ops.first().copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(1).copied().map_or(u32::MAX, map_bb));
                }
                Opcode::CleanupRet => {
                    enc.u32(ops.first().copied().map_or(u32::MAX, map_val));
                    if inst.flags.contains(InstFlags::HAS_UNWIND_DEST) {
                        enc.u32(ops.get(1).copied().map_or(u32::MAX, map_bb));
                    }
                }
                Opcode::AddrOfSlot | Opcode::LifetimeStart | Opcode::LifetimeEnd => {
                    let raw_slot = ops.first().copied().unwrap_or(u32::MAX);
                    let sidx = raw_slot as usize;
                    if ctx.post_opt {
                        enc.u8(2);
                        enc.u32(raw_slot);
                    } else if sidx < slot_remap.len() {
                        if slot_remap[sidx] == u32::MAX {
                            let cid = next_slot;
                            next_slot += 1;
                            slot_remap[sidx] = cid;
                            let slot = &func.slots[sidx];
                            enc.u8(1); // first encounter: emit slot layout descriptor
                            enc.u32(cid); enc.u32(slot.size); enc.u32(slot.align);
                            enc.bool(slot.addr_taken); enc.bool(slot.scalable);
                        } else {
                            enc.u8(0);
                            enc.u32(slot_remap[sidx]);
                        }
                    } else {
                        enc.u8(0xFF);
                    }
                }
                Opcode::AddrOfGlobal => {
                    let raw_id = ops.first().copied().unwrap_or(u32::MAX);
                    if inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) {
                        enc.u8(0);
                        symtab.encode_func(&mut enc, module, FuncId::new(raw_id));
                    } else {
                        enc.u8(1);
                        enc.u32(symtab.intern_data(module, DataId::new(raw_id)));
                    }
                }
                Opcode::Load | Opcode::AtomicLoad => {
                    enc.u16(inst.aux);
                    enc.u32(ops.first().copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(1).copied().unwrap_or(0)); // literal alignment
                }
                Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicNotify => {
                    enc.u16(inst.aux);
                    enc.u32(ops.first().copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(1).copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(2).copied().unwrap_or(0)); // literal alignment
                }
                Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicCmpXchg | Opcode::AtomicWait
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore => {
                    enc.u16(inst.aux);
                    enc.u32(ops.first().copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(1).copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(2).copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(3).copied().unwrap_or(0)); // literal alignment
                }
                Opcode::VecShuffle => {
                    enc.u32(ops.first().copied().map_or(u32::MAX, map_val));
                    enc.u32(ops.get(1).copied().map_or(u32::MAX, map_val));
                    if let Some(sm) = func.aux_shuffles.get(inst.aux as usize) {
                        enc.bytes(sm.as_slice());
                    } else {
                        enc.u32(0);
                    }
                }
                Opcode::SveOp => {
                    if let Some(sve) = func.aux_sve.get(inst.aux as usize) {
                        enc.u8(1); enc.u16(sve.op); enc.u8(sve.pred_mode); enc.u8(sve.flags); enc.u32(sve.imm as u32);
                    } else { enc.u8(0); }
                    enc.u32(ops.len() as u32);
                    for &w in ops { enc.u32(map_val(w)); }
                }
                Opcode::InlineAsm | Opcode::InlineAsmBr => {
                    if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                        enc.str(&asm.template);
                        enc.u32(asm.clobbers.len() as u32);
                        for clob in &asm.clobbers { enc.str(clob); }
                        for opt in [asm.options.pure_asm, asm.options.nomem, asm.options.readonly, asm.options.preserves_flags, asm.options.noreturn, asm.options.nostack, asm.options.att_syntax, asm.options.may_unwind] { enc.bool(opt); }
                        enc.u32(asm.operands.len() as u32);
                        for op in &asm.operands {
                            match op {
                                AsmOperandKind::In { constraint, value } => { enc.u8(0); enc.str(constraint); enc.u32(map_val(value.raw())); }
                                AsmOperandKind::Out { constraint, ty } => { enc.u8(1); enc.str(constraint); enc.u16(ty.raw()); }
                                AsmOperandKind::InOut { constraint, in_value, out_ty } => { enc.u8(2); enc.str(constraint); enc.u32(map_val(in_value.raw())); enc.u16(out_ty.raw()); }
                                AsmOperandKind::LateOut { constraint, ty } => { enc.u8(3); enc.str(constraint); enc.u16(ty.raw()); }
                                AsmOperandKind::InLateOut { constraint, in_value, out_ty } => { enc.u8(4); enc.str(constraint); enc.u32(map_val(in_value.raw())); enc.u16(out_ty.raw()); }
                                AsmOperandKind::Sym(gref) => { enc.u8(5); symtab.encode_global(&mut enc, module, *gref); }
                                AsmOperandKind::Const(c) => { enc.u8(6); enc.u128(*c as u128); }
                                AsmOperandKind::Label(idx) => { enc.u8(7); enc.u16(*idx); }
                            }
                        }
                    } else { enc.u32(u32::MAX); }
                    if inst.op == Opcode::InlineAsmBr {
                        enc.u32(ops.len() as u32);
                        for (i, &w) in ops.iter().enumerate() {
                            enc.u32(if i == 0 && w == BlockId::INVALID.raw() { w } else { map_bb(w) });
                        }
                    }
                }
                _ => {
                    enc.u16(inst.aux);
                    enc.u32(ops.len() as u32);
                    for &w in ops {
                        enc.u32(map_val(w));
                    }
                }
            }
        }
    }

    // 4. Canonicalize branch weights and value ranges (sorted by canonical ID).
    let mut canon_bw: Vec<(u32, u32, u32)> = func
        .branch_weights
        .iter()
        .filter_map(|&(bb, tw, fw)| {
            let cbb = canon_bb.get(bb.index()).copied().flatten()?;
            Some((cbb, tw, fw))
        })
        .collect();
    canon_bw.sort_unstable();
    enc.u32(canon_bw.len() as u32);
    for (cbb, tw, fw) in canon_bw {
        enc.u32(cbb);
        enc.u32(tw);
        enc.u32(fw);
    }

    let mut canon_vr: Vec<(u32, u128, u128)> = func
        .value_ranges
        .iter()
        .filter_map(|&(vid, vr)| {
            let cv = map_val(vid.raw());
            if cv == u32::MAX {
                None
            } else {
                Some((cv, vr.lo, vr.hi))
            }
        })
        .collect();
    canon_vr.sort_unstable();
    enc.u32(canon_vr.len() as u32);
    for (cv, lo, hi) in canon_vr {
        enc.u32(cv);
        enc.u128(lo);
        enc.u128(hi);
    }

    let mut canon_pd: Vec<(u32, u32, u32)> = func.param_deref.clone();
    canon_pd.sort_unstable();
    enc.u32(canon_pd.len() as u32);
    for (idx, bytes, align) in canon_pd {
        enc.u32(idx);
        enc.u32(bytes);
        enc.u32(align);
    }

    let canonical_stream = enc.buf;
    let bindings = symtab.bindings;

    // In pre-opt mode with optimization enabled, bypass caching if the function references any
    // non-self local `FuncEntry::Defined` callee so inlining/interprocedural summaries
    // cannot poison cross-crate cache entries across distinct local callees with equal ABI.
    // In post-opt mode (`ctx.post_opt == true`), calls are already finalized machine calls
    // bound cleanly via `ExtRef(ordinal)`.
    if !ctx.post_opt
        && ctx.opt_level != OptLevel::None
        && bindings.iter().any(|b| {
            matches!(
                b.kind,
                ConcreteSymbolKind::Func(callee)
                    if callee != func_id && module.defined_func(callee).is_some()
            )
        })
    {
        return None;
    }

    // 5. Compute domain-separated BLAKE3 `cache_key`.
    let cache_key = compute_cache_key(func, ctx, &canonical_stream, &bindings);

    Some(CanonicalFunction {
        cache_key,
        canonical_stream,
        bindings,
        canon_inst_ids,
    })
}

/// Looks up and decodes a [`CachedMachineBody`] from `WFC6` [`ContentCache`] under [`WFC6_NS_MONO_BODY`].
pub fn lookup_mono_body(cache: &ContentCache, key: &[u8; 32]) -> Option<CachedMachineBody> {
    let val = cache.get(WFC6_NS_MONO_BODY, *key)?;
    decode_mono_body(val.as_bytes())
}

/// Encodes and stores `body` into `WFC6` [`ContentCache`] under `(WFC6_NS_MONO_BODY, *key)`.
pub fn store_mono_body(
    cache: &ContentCache,
    key: &[u8; 32],
    body: &CachedMachineBody,
) -> Result<(), String> {
    if body.align == 0 || !body.align.is_power_of_two() {
        return Err(format!(
            "CachedMachineBody alignment {} must be a non-zero power of two",
            body.align
        ));
    }
    let encoded = encode_mono_body(body)?;
    if cache.put(WFC6_NS_MONO_BODY, *key, encoded) {
        Ok(())
    } else {
        Err("WFC6 ContentCache rejected mono body (RAM tier disabled or entry exceeds budget)"
            .to_owned())
    }
}

/// Bound concrete relocation target emitted by [`bind_reloc_templates`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum BoundRelocTarget {
    None,
    Symbol(ConcreteSymbol),
    RuntimeHelper(String),
    SelfFunc,
    SelfParent,
    Funclet(u32),
    ConstPool(u32),
}

/// Bound concrete relocation emitted by [`bind_reloc_templates`].
pub type BoundReloc = (u32, WireRelocKind, BoundRelocTarget, i64);

/// Binds every [`RelocTemplate`] in `body` to its concrete target from `bindings`.
///
/// Verifies relocation offset bounds (`offset <= code_bytes.len()`), `ExtRef` bounds
/// (`ordinal < bindings.len()`), and `Funclet` bounds (`idx < body.funclets.len()`).
pub fn bind_reloc_templates(
    body: &CachedMachineBody,
    bindings: &[ConcreteSymbol],
) -> Result<Vec<BoundReloc>, String> {
    let mut out = Vec::with_capacity(body.relocs.len());
    for (idx, reloc) in body.relocs.iter().enumerate() {
        if (reloc.offset as usize) > body.code_bytes.len() {
            return Err(format!(
                "relocation template {idx} offset {} exceeds code length {}",
                reloc.offset,
                body.code_bytes.len()
            ));
        }
        let target = match &reloc.target {
            RelocTarget::None => BoundRelocTarget::None,
            RelocTarget::ExtRef(ord) => {
                let sym = bindings.get(*ord as usize).cloned().ok_or_else(|| {
                    format!(
                        "relocation template {idx} references out-of-bounds ExtRef({ord}) (bindings len = {})",
                        bindings.len()
                    )
                })?;
                BoundRelocTarget::Symbol(sym)
            }
            RelocTarget::RuntimeHelper(name) => BoundRelocTarget::RuntimeHelper(name.clone()),
            RelocTarget::SelfFunc => BoundRelocTarget::SelfFunc,
            RelocTarget::SelfParent => BoundRelocTarget::SelfParent,
            RelocTarget::Funclet(fi) => {
                if (*fi as usize) >= body.funclets.len() {
                    return Err(format!(
                        "relocation template {idx} references out-of-bounds Funclet({fi}) (funclets len = {})",
                        body.funclets.len()
                    ));
                }
                BoundRelocTarget::Funclet(*fi)
            }
            RelocTarget::ConstPool(ci) => BoundRelocTarget::ConstPool(*ci),
        };
        out.push((reloc.offset, reloc.kind, target, reloc.addend));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Internal Symbol Binding Table, ABI/Rodata Hashing & Key Derivation
// ---------------------------------------------------------------------------

struct SymbolBindingTable<'a> {
    self_func_id: FuncId,
    post_opt: bool,
    extern_data: &'a [bool],
    bindings: Vec<ConcreteSymbol>,
    func_ordinals: FxHashMap<FuncId, u32>,
    data_ordinals: FxHashMap<DataId, u32>,
}

impl<'a> SymbolBindingTable<'a> {
    fn new(self_func_id: FuncId, post_opt: bool, extern_data: &'a [bool]) -> Self {
        Self {
            self_func_id,
            post_opt,
            extern_data,
            bindings: Vec::new(),
            func_ordinals: FxHashMap::default(),
            data_ordinals: FxHashMap::default(),
        }
    }

    fn encode_func(&mut self, enc: &mut ByteEncoder, module: &Module, fid: FuncId) {
        enc.bool(fid == self.self_func_id);
        enc.u32(self.intern_func(module, fid));
    }

    fn encode_global(&mut self, enc: &mut ByteEncoder, module: &Module, gref: GlobalRef) {
        match gref {
            GlobalRef::Func(fid) => {
                enc.u8(0);
                self.encode_func(enc, module, fid);
            }
            GlobalRef::Data(did) => {
                enc.u8(1);
                enc.u32(self.intern_data(module, did));
            }
        }
    }

    fn intern_func(&mut self, module: &Module, fid: FuncId) -> u32 {
        if let Some(&ord) = self.func_ordinals.get(&fid) {
            return ord;
        }
        let ord = self.bindings.len() as u32;
        let is_self = fid == self.self_func_id;
        let abi_sig_hash = hash_func_abi(module, fid, is_self);
        self.bindings.push(ConcreteSymbol {
            kind: ConcreteSymbolKind::Func(fid),
            abi_sig_hash,
            rodata_content_hash: None,
        });
        self.func_ordinals.insert(fid, ord);
        ord
    }

    fn intern_data(&mut self, module: &Module, did: DataId) -> u32 {
        if let Some(&ord) = self.data_ordinals.get(&did) {
            return ord;
        }
        let ord = self.bindings.len() as u32;
        let is_ext = self.extern_data.get(did.index()).copied().unwrap_or(false);
        let abi_sig_hash = hash_data_abi(module, did, is_ext, self.post_opt);
        let rodata_content_hash = if self.post_opt || is_ext {
            None
        } else {
            let mut visiting = FxHashSet::default();
            compute_rodata_content_hash(module, did, &mut visiting, 0)
        };
        self.bindings.push(ConcreteSymbol {
            kind: ConcreteSymbolKind::Data(did),
            abi_sig_hash,
            rodata_content_hash,
        });
        self.data_ordinals.insert(did, ord);
        ord
    }
}

fn hash_func_abi(module: &Module, fid: FuncId, is_self: bool) -> [u8; 32] {
    let mut enc = ByteEncoder::new();
    enc.raw_bytes(FUNC_ABI_DOMAIN);
    enc.bool(is_self);
    if fid.is_valid()
        && let Some(entry) = module.func_index.get(fid.index())
    {
        match *entry {
            FuncEntry::Defined(idx) => {
                if let Some(f) = module.functions.get(idx as usize) {
                    enc.u8(1); // FuncEntry::Defined
                    enc.signature(&f.sig);
                    enc.linkage(f.meta.linkage);
                    enc.visibility(f.meta.visibility);
                } else {
                    enc.u8(0);
                }
            }
            FuncEntry::Extern(idx) => {
                if let Some(ext) = module.extern_funcs.get(idx as usize) {
                    enc.u8(2); // FuncEntry::Extern
                    enc.signature(&ext.sig); enc.linkage(ext.linkage); enc.visibility(ext.visibility);
                    match &ext.import_module { None => enc.u8(0), Some(m) => { enc.u8(1); enc.str(m); } }
                } else {
                    enc.u8(0);
                }
            }
        }
    } else {
        enc.u8(0);
    }
    *blake3::hash(&enc.buf).as_bytes()
}

fn hash_data_abi(module: &Module, did: DataId, is_extern: bool, post_opt: bool) -> [u8; 32] {
    let mut enc = ByteEncoder::new();
    enc.raw_bytes(DATA_ABI_DOMAIN);
    enc.bool(is_extern);
    if let Some(obj) = module.data_object(did) {
        enc.u8(1);
        enc.u8(obj.section as u8);
        enc.u32(obj.align);
        enc.bool(obj.writable);
        if !post_opt {
            enc.u64(obj.bytes.len() as u64);
        }
        enc.linkage(obj.linkage);
        enc.visibility(obj.visibility);
    } else {
        enc.u8(0);
    }
    *blake3::hash(&enc.buf).as_bytes()
}

/// Computes a BLAKE3 content hash for an immutable, acyclic `.rodata` [`DataObject`].
///
/// Mutable globals, self-referential/cyclic relocations, function-pointer relocations,
/// or relocations exceeding [`MAX_RODATA_RELOC_DEPTH`] conservatively return `None`.
fn compute_rodata_content_hash(
    module: &Module,
    did: DataId,
    visiting: &mut FxHashSet<DataId>,
    depth: usize,
) -> Option<[u8; 32]> {
    if depth > MAX_RODATA_RELOC_DEPTH {
        return None;
    }
    let obj = module.data_object(did)?;
    if obj.section != DataSection::Rodata || obj.writable {
        return None;
    }
    if !visiting.insert(did) {
        return None;
    }

    let mut hasher = blake3::Hasher::new();
    hasher.update(RODATA_CONTENT_DOMAIN);
    hasher.update(&obj.align.to_le_bytes());
    hasher.update(&(obj.bytes.len() as u64).to_le_bytes());
    hasher.update(&obj.bytes);
    hasher.update(&(obj.relocs.len() as u32).to_le_bytes());

    for reloc in &obj.relocs {
        match reloc.target {
            GlobalRef::Func(_) => {
                visiting.remove(&did);
                return None;
            }
            GlobalRef::Data(target_did) => {
                let Some(target_hash) =
                    compute_rodata_content_hash(module, target_did, visiting, depth + 1)
                else {
                    visiting.remove(&did);
                    return None;
                };
                hasher.update(&reloc.offset.to_le_bytes());
                hasher.update(&reloc.addend.to_le_bytes());
                hasher.update(&[reloc.kind as u8]);
                hasher.update(&target_hash);
            }
        }
    }

    visiting.remove(&did);
    Some(*hasher.finalize().as_bytes())
}

fn compute_cache_key(
    func: &Function,
    ctx: &MonoCacheContext<'_>,
    canonical_stream: &[u8],
    bindings: &[ConcreteSymbol],
) -> [u8; 32] {
    let mut enc = ByteEncoder::new();
    enc.raw_bytes(MONO_KEY_DOMAIN);
    enc.bytes(ctx.compiler_fingerprint);

    let triple = ctx.target.to_string();
    enc.str(&triple);
    enc.cpu_features(ctx.target.features);
    enc.str(ctx.cpu_tune);
    enc.cpu_features(func.meta.target_features);
    enc.opt_level(ctx.opt_level);
    enc.opt_level(func.meta.opt_level);
    enc.bool(ctx.post_opt);
    enc.u64(ctx.patchable_min_prefix as u64);
    enc.bool(ctx.pic);
    match ctx.fn_align_override {
        None => enc.u8(0),
        Some(a) => {
            enc.u8(1);
            enc.u32(a);
        }
    }
    enc.str(ctx.reloc_model);
    enc.str(ctx.unwind_model);

    match ctx.debug_mode {
        DebugInfoMode::None => enc.u8(0),
        DebugInfoMode::LineTablesOnly => enc.u8(1),
        DebugInfoMode::Full => {
            enc.u8(2);
            if let Some(span_hash) = ctx.source_span_hash {
                enc.raw_bytes(&span_hash);
            }
        }
    }

    enc.bytes(canonical_stream);

    enc.u32(bindings.len() as u32);
    for b in bindings {
        match b.kind {
            ConcreteSymbolKind::Func(_) => enc.u8(0),
            ConcreteSymbolKind::Data(_) => enc.u8(1),
        }
        enc.raw_bytes(&b.abi_sig_hash);
        match b.rodata_content_hash {
            None => enc.u8(0),
            Some(h) => {
                enc.u8(1);
                enc.raw_bytes(&h);
            }
        }
    }

    *blake3::hash(&enc.buf).as_bytes()
}

// ---------------------------------------------------------------------------
// Compact Binary Codec for `CachedMachineBody` (Zero `unsafe`)
// ---------------------------------------------------------------------------

fn encode_reloc_target(enc: &mut ByteEncoder, target: &RelocTarget) -> Result<(), String> {
    match target {
        RelocTarget::None => enc.u8(0),
        RelocTarget::ExtRef(ord) => {
            enc.u8(1);
            enc.u32(*ord);
        }
        RelocTarget::RuntimeHelper(name) => {
            if name.len() > u32::MAX as usize {
                return Err("RuntimeHelper name exceeds u32::MAX".to_owned());
            }
            enc.u8(2);
            enc.str(name);
        }
        RelocTarget::SelfFunc => enc.u8(3),
        RelocTarget::SelfParent => enc.u8(4),
        RelocTarget::Funclet(idx) => {
            enc.u8(5);
            enc.u32(*idx);
        }
        RelocTarget::ConstPool(idx) => {
            enc.u8(6);
            enc.u32(*idx);
        }
    }
    Ok(())
}

fn decode_reloc_target(rd: &mut ByteReader<'_>) -> Option<RelocTarget> {
    match rd.read_u8()? {
        0 => Some(RelocTarget::None),
        1 => Some(RelocTarget::ExtRef(rd.read_u32()?)),
        2 => Some(RelocTarget::RuntimeHelper(rd.read_string()?)),
        3 => Some(RelocTarget::SelfFunc),
        4 => Some(RelocTarget::SelfParent),
        5 => Some(RelocTarget::Funclet(rd.read_u32()?)),
        6 => Some(RelocTarget::ConstPool(rd.read_u32()?)),
        _ => None,
    }
}

fn encode_opt_reloc_target(
    enc: &mut ByteEncoder,
    target: &Option<RelocTarget>,
) -> Result<(), String> {
    match target {
        None => {
            enc.u8(0);
            Ok(())
        }
        Some(t) => {
            enc.u8(1);
            encode_reloc_target(enc, t)
        }
    }
}

fn decode_opt_reloc_target(rd: &mut ByteReader<'_>) -> Option<Option<RelocTarget>> {
    match rd.read_u8()? {
        0 => Some(None),
        1 => Some(Some(decode_reloc_target(rd)?)),
        _ => None,
    }
}

fn encode_relocs(
    enc: &mut ByteEncoder,
    relocs: &[RelocTemplate],
    code_len: usize,
) -> Result<(), String> {
    let count =
        u32::try_from(relocs.len()).map_err(|_| "reloc count exceeds u32::MAX".to_owned())?;
    enc.u32(count);
    for (idx, r) in relocs.iter().enumerate() {
        if (r.offset as usize) > code_len {
            return Err(format!(
                "reloc {idx} offset {} exceeds code_bytes len {code_len}",
                r.offset
            ));
        }
        enc.u32(r.offset);
        enc.u16(r.kind.to_tag());
        encode_reloc_target(enc, &r.target)?;
        enc.u64(r.addend as u64);
    }
    Ok(())
}

fn decode_relocs(
    rd: &mut ByteReader<'_>,
    code_len: usize,
    funclet_count: usize,
) -> Option<Vec<RelocTemplate>> {
    let count = rd.read_u32()? as usize;
    // Minimum serialized size per RelocTemplate is 4 + 2 + 1 + 8 = 15 bytes.
    if count.checked_mul(15)? > rd.remaining() {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let offset = rd.read_u32()?;
        if (offset as usize) > code_len {
            return None;
        }
        let kind = WireRelocKind::from_tag(rd.read_u16()?)?;
        let target = decode_reloc_target(rd)?;
        if let RelocTarget::Funclet(fi) = target
            && (fi as usize) >= funclet_count
        {
            return None;
        }
        let addend = rd.read_i64()?;
        out.push(RelocTemplate {
            offset,
            kind,
            target,
            addend,
        });
    }
    Some(out)
}

fn encode_cfi_ops(enc: &mut ByteEncoder, ops: &[CachedCfiOp]) -> Result<(), String> {
    let count = u32::try_from(ops.len()).map_err(|_| "CFI ops exceed u32::MAX".to_owned())?;
    enc.u32(count);
    for op in ops {
        match op {
            CachedCfiOp::AdvanceLoc(d) => { enc.u8(0); enc.u32(*d); }
            CachedCfiOp::DefCfa { reg, offset } => { enc.u8(1); enc.u16(*reg); enc.u64(*offset); }
            CachedCfiOp::DefCfaRegister(reg) => { enc.u8(2); enc.u16(*reg); }
            CachedCfiOp::DefCfaOffset(offset) => { enc.u8(3); enc.u64(*offset); }
            CachedCfiOp::Offset { reg, offset } => { enc.u8(4); enc.u16(*reg); enc.u64(*offset as u64); }
            CachedCfiOp::Restore(reg) => { enc.u8(5); enc.u16(*reg); }
            CachedCfiOp::RememberState => enc.u8(6),
            CachedCfiOp::RestoreState => enc.u8(7),
            CachedCfiOp::SameValue(reg) => { enc.u8(8); enc.u16(*reg); }
            CachedCfiOp::Undefined(reg) => { enc.u8(9); enc.u16(*reg); }
            CachedCfiOp::Register { reg, target_reg } => { enc.u8(10); enc.u16(*reg); enc.u16(*target_reg); }
            CachedCfiOp::NegateRaState => enc.u8(11),
            CachedCfiOp::SignalFrame => enc.u8(16),
            CachedCfiOp::DefCfaExpression(expr) => { enc.u8(12); enc.bytes(expr); }
            CachedCfiOp::Expression { reg, expr } => { enc.u8(13); enc.u16(*reg); enc.bytes(expr); }
            CachedCfiOp::ValExpression { reg, expr } => { enc.u8(14); enc.u16(*reg); enc.bytes(expr); }
            CachedCfiOp::Escape(raw) => { enc.u8(15); enc.bytes(raw); }
        }
    }
    Ok(())
}

fn decode_cfi_ops(rd: &mut ByteReader<'_>) -> Option<Vec<CachedCfiOp>> {
    let count = rd.read_u32()? as usize;
    if count > rd.remaining() {
        return None;
    }
    let mut ops = Vec::with_capacity(count);
    for _ in 0..count {
        let op = match rd.read_u8()? {
            0 => CachedCfiOp::AdvanceLoc(rd.read_u32()?),
            1 => CachedCfiOp::DefCfa { reg: rd.read_u16()?, offset: rd.read_u64()? },
            2 => CachedCfiOp::DefCfaRegister(rd.read_u16()?),
            3 => CachedCfiOp::DefCfaOffset(rd.read_u64()?),
            4 => CachedCfiOp::Offset { reg: rd.read_u16()?, offset: rd.read_i64()? },
            5 => CachedCfiOp::Restore(rd.read_u16()?),
            6 => CachedCfiOp::RememberState,
            7 => CachedCfiOp::RestoreState,
            8 => CachedCfiOp::SameValue(rd.read_u16()?),
            9 => CachedCfiOp::Undefined(rd.read_u16()?),
            10 => CachedCfiOp::Register { reg: rd.read_u16()?, target_reg: rd.read_u16()? },
            11 => CachedCfiOp::NegateRaState,
            16 => CachedCfiOp::SignalFrame,
            12 => { let n = rd.read_u32()? as usize; CachedCfiOp::DefCfaExpression(rd.read_slice(n)?.to_vec()) }
            13 => { let reg = rd.read_u16()?; let n = rd.read_u32()? as usize; CachedCfiOp::Expression { reg, expr: rd.read_slice(n)?.to_vec() } }
            14 => { let reg = rd.read_u16()?; let n = rd.read_u32()? as usize; CachedCfiOp::ValExpression { reg, expr: rd.read_slice(n)?.to_vec() } }
            15 => { let n = rd.read_u32()? as usize; CachedCfiOp::Escape(rd.read_slice(n)?.to_vec()) }
            _ => return None,
        };
        ops.push(op);
    }
    Some(ops)
}

fn encode_itanium_lsda(enc: &mut ByteEncoder, lsda: &CachedItaniumLsda) -> Result<(), String> {
    let cs_count = u32::try_from(lsda.call_sites.len())
        .map_err(|_| "Itanium call_sites exceed u32::MAX".to_owned())?;
    enc.u32(cs_count);
    for cs in &lsda.call_sites {
        enc.u32(cs.start);
        enc.u32(cs.length);
        enc.u32(cs.landing_pad);
        enc.u32(cs.action);
    }
    let act_count = u32::try_from(lsda.actions.len())
        .map_err(|_| "Itanium actions exceed u32::MAX".to_owned())?;
    enc.u32(act_count);
    for act in &lsda.actions {
        enc.u32(act.type_filter as u32);
        enc.u32(act.next_disp as u32);
    }
    let tt_count = u32::try_from(lsda.type_table.len())
        .map_err(|_| "Itanium type_table exceeds u32::MAX".to_owned())?;
    enc.u32(tt_count);
    for entry in &lsda.type_table {
        encode_opt_reloc_target(enc, entry)?;
    }
    let ft_len = u32::try_from(lsda.filter_table.len())
        .map_err(|_| "Itanium filter_table exceeds u32::MAX".to_owned())?;
    enc.u32(ft_len);
    enc.raw_bytes(&lsda.filter_table);
    Ok(())
}

fn decode_itanium_lsda(rd: &mut ByteReader<'_>, funclet_count: usize) -> Option<CachedItaniumLsda> {
    let cs_count = rd.read_u32()? as usize;
    if cs_count.checked_mul(16)? > rd.remaining() {
        return None;
    }
    let mut call_sites = Vec::with_capacity(cs_count);
    for _ in 0..cs_count {
        call_sites.push(CachedItaniumCallSite {
            start: rd.read_u32()?,
            length: rd.read_u32()?,
            landing_pad: rd.read_u32()?,
            action: rd.read_u32()?,
        });
    }
    let act_count = rd.read_u32()? as usize;
    if act_count.checked_mul(8)? > rd.remaining() {
        return None;
    }
    let mut actions = Vec::with_capacity(act_count);
    for _ in 0..act_count {
        actions.push(CachedItaniumAction {
            type_filter: rd.read_u32()? as i32,
            next_disp: rd.read_u32()? as i32,
        });
    }
    let tt_count = rd.read_u32()? as usize;
    if tt_count > rd.remaining() {
        return None;
    }
    let mut type_table = Vec::with_capacity(tt_count);
    for _ in 0..tt_count {
        let entry = decode_opt_reloc_target(rd)?;
        if let Some(RelocTarget::Funclet(fi)) = entry
            && (fi as usize) >= funclet_count
        {
            return None;
        }
        type_table.push(entry);
    }
    let ft_len = rd.read_u32()? as usize;
    let filter_table = rd.read_slice(ft_len)?.to_vec();
    Some(CachedItaniumLsda {
        call_sites,
        actions,
        type_table,
        filter_table,
    })
}

fn encode_unwind(enc: &mut ByteEncoder, unwind: &CachedUnwind) -> Result<(), String> {
    match unwind {
        CachedUnwind::None => enc.u8(0),
        CachedUnwind::RawBytes(bytes) => {
            let len =
                u32::try_from(bytes.len()).map_err(|_| "unwind bytes exceed u32::MAX".to_owned())?;
            enc.u8(1);
            enc.u32(len);
            enc.raw_bytes(bytes);
        }
        CachedUnwind::Win64 {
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
            enc.u8(2);
            enc.u8(*prolog_size);
            enc.u8(*frame_reg);
            enc.u8(*frame_offset);
            ext::encode_win64_codes(enc, codes)?;
            encode_opt_reloc_target(enc, handler)?;
            enc.bool(*eh_handler);
            enc.bool(*unwind_handler);
            ext::encode_opt_msvc_seh(enc, seh_func_info)?;
            encode_opt_reloc_target(enc, chained_parent)?;
        }
        CachedUnwind::DwarfCfi {
            cfi_ops,
            lsda,
            personality,
        } => {
            enc.u8(3);
            encode_cfi_ops(enc, cfi_ops)?;
            match lsda {
                None => enc.u8(0),
                Some(l) => {
                    enc.u8(1);
                    encode_itanium_lsda(enc, l)?;
                }
            }
            encode_opt_reloc_target(enc, personality)?;
        }
        CachedUnwind::MachoCompact {
            encoding,
            fallback_cfi,
            lsda,
            personality,
        } => {
            enc.u8(4);
            enc.u32(*encoding);
            match fallback_cfi {
                None => enc.u8(0),
                Some(ops) => {
                    enc.u8(1);
                    encode_cfi_ops(enc, ops)?;
                }
            }
            match lsda {
                None => enc.u8(0),
                Some(l) => {
                    enc.u8(1);
                    encode_itanium_lsda(enc, l)?;
                }
            }
            encode_opt_reloc_target(enc, personality)?;
        }
        CachedUnwind::WinArm64 {
            packed_or_xdata,
            handler,
            seh_func_info,
        } => {
            enc.u8(5);
            ext::encode_win_arm64_data(enc, packed_or_xdata)?;
            encode_opt_reloc_target(enc, handler)?;
            ext::encode_opt_msvc_seh(enc, seh_func_info)?;
        }
        CachedUnwind::CoffGccSeh {
            base,
            handler,
            lsda,
        } => {
            enc.u8(6);
            ext::encode_coff_gcc_base(enc, base)?;
            encode_opt_reloc_target(enc, handler)?;
            match lsda {
                None => enc.u8(0),
                Some(l) => {
                    enc.u8(1);
                    encode_itanium_lsda(enc, l)?;
                }
            }
        }
    }
    Ok(())
}

fn check_funclet_ref(target: &RelocTarget, funclet_count: usize) -> bool {
    !matches!(target, RelocTarget::Funclet(fi) if (*fi as usize) >= funclet_count)
}

fn decode_unwind(rd: &mut ByteReader<'_>, funclet_count: usize) -> Option<CachedUnwind> {
    match rd.read_u8()? {
        0 => Some(CachedUnwind::None),
        1 => {
            let len = rd.read_u32()? as usize;
            Some(CachedUnwind::RawBytes(rd.read_slice(len)?.to_vec()))
        }
        2 => {
            let prolog_size = rd.read_u8()?;
            let frame_reg = rd.read_u8()?;
            let frame_offset = rd.read_u8()?;
            let codes = ext::decode_win64_codes(rd)?;
            let handler = decode_opt_reloc_target(rd)?;
            if !ext::opt_target_valid(&handler, funclet_count) {
                return None;
            }
            let eh_handler = rd.read_bool()?;
            let unwind_handler = rd.read_bool()?;
            let seh_func_info = ext::decode_opt_msvc_seh(rd, funclet_count)?;
            let chained_parent = decode_opt_reloc_target(rd)?;
            if !ext::opt_target_valid(&chained_parent, funclet_count) {
                return None;
            }
            Some(CachedUnwind::Win64 {
                prolog_size,
                frame_reg,
                frame_offset,
                codes,
                handler,
                eh_handler,
                unwind_handler,
                seh_func_info,
                chained_parent,
            })
        }
        3 => {
            let cfi_ops = decode_cfi_ops(rd)?;
            let lsda = match rd.read_u8()? {
                0 => None,
                1 => Some(decode_itanium_lsda(rd, funclet_count)?),
                _ => return None,
            };
            let personality = decode_opt_reloc_target(rd)?;
            if let Some(ref t) = personality
                && !check_funclet_ref(t, funclet_count)
            {
                return None;
            }
            Some(CachedUnwind::DwarfCfi {
                cfi_ops,
                lsda,
                personality,
            })
        }
        4 => {
            let encoding = rd.read_u32()?;
            let fallback_cfi = match rd.read_u8()? {
                0 => None,
                1 => Some(decode_cfi_ops(rd)?),
                _ => return None,
            };
            let lsda = match rd.read_u8()? {
                0 => None,
                1 => Some(decode_itanium_lsda(rd, funclet_count)?),
                _ => return None,
            };
            let personality = decode_opt_reloc_target(rd)?;
            if let Some(ref t) = personality
                && !check_funclet_ref(t, funclet_count)
            {
                return None;
            }
            Some(CachedUnwind::MachoCompact {
                encoding,
                fallback_cfi,
                lsda,
                personality,
            })
        }
        5 => {
            let packed_or_xdata = ext::decode_win_arm64_data(rd)?;
            let handler = decode_opt_reloc_target(rd)?;
            if !ext::opt_target_valid(&handler, funclet_count) {
                return None;
            }
            let seh_func_info = ext::decode_opt_msvc_seh(rd, funclet_count)?;
            Some(CachedUnwind::WinArm64 {
                packed_or_xdata,
                handler,
                seh_func_info,
            })
        }
        6 => {
            let base = ext::decode_coff_gcc_base(rd)?;
            let handler = decode_opt_reloc_target(rd)?;
            if !ext::opt_target_valid(&handler, funclet_count) {
                return None;
            }
            let lsda = match rd.read_u8()? {
                0 => None,
                1 => Some(decode_itanium_lsda(rd, funclet_count)?),
                _ => return None,
            };
            Some(CachedUnwind::CoffGccSeh {
                base,
                handler,
                lsda,
            })
        }
        _ => None,
    }
}

fn encode_mono_body(body: &CachedMachineBody) -> Result<Vec<u8>, String> {
    let code_len = u32::try_from(body.code_bytes.len())
        .map_err(|_| "CachedMachineBody code_bytes exceeds u32::MAX".to_owned())?;
    let funclet_count = u32::try_from(body.funclets.len())
        .map_err(|_| "CachedMachineBody funclets exceeds u32::MAX".to_owned())?;
    let inst_off_count = u32::try_from(body.inst_offsets.len())
        .map_err(|_| "CachedMachineBody inst_offsets exceeds u32::MAX".to_owned())?;

    let mut enc = ByteEncoder::new();
    enc.raw_bytes(&MONO_BODY_MAGIC);
    enc.u32(MONO_BODY_VERSION);
    enc.u32(body.align);
    enc.u32(code_len);
    enc.raw_bytes(&body.code_bytes);
    encode_relocs(&mut enc, &body.relocs, body.code_bytes.len())?;
    encode_unwind(&mut enc, &body.unwind)?;

    enc.u32(funclet_count);
    for fl in &body.funclets {
        if fl.align == 0 || !fl.align.is_power_of_two() {
            return Err(format!(
                "CachedFunclet alignment {} must be a non-zero power of two",
                fl.align
            ));
        }
        let fl_len = u32::try_from(fl.code_bytes.len())
            .map_err(|_| "CachedFunclet code_bytes exceeds u32::MAX".to_owned())?;
        enc.bool(fl.is_catch);
        enc.u32(fl.align);
        enc.u32(fl_len);
        enc.raw_bytes(&fl.code_bytes);
        encode_relocs(&mut enc, &fl.relocs, fl.code_bytes.len())?;
        encode_unwind(&mut enc, &fl.unwind)?;
        match &fl.section_override {
            None => enc.u8(0),
            Some(sec) => {
                enc.u8(1);
                enc.str(sec);
            }
        }
    }

    enc.u32(inst_off_count);
    for &(canon_idx, byte_off) in &body.inst_offsets {
        enc.u32(canon_idx);
        enc.u32(byte_off);
    }
    outline_codec::encode_opt_outline_meta(&mut enc, body.outline_meta.as_ref())?;

    Ok(enc.buf)
}

fn decode_mono_body(bytes: &[u8]) -> Option<CachedMachineBody> {
    let mut rd = ByteReader::new(bytes);
    let magic = rd.read_array::<4>()?;
    if magic != MONO_BODY_MAGIC {
        return None;
    }
    let version = rd.read_u32()?;
    if version != MONO_BODY_VERSION {
        return None;
    }
    let align = rd.read_u32()?;
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let code_len = rd.read_u32()? as usize;
    let code_bytes = rd.read_slice(code_len)?.to_vec();

    // Decode relocs and unwind into temporary holders; validate `Funclet(i)` bounds after
    // reading `funclet_count`.
    let reloc_count = rd.read_u32()? as usize;
    if reloc_count.checked_mul(15)? > rd.remaining() {
        return None;
    }
    let mut relocs = Vec::with_capacity(reloc_count);
    for _ in 0..reloc_count {
        let offset = rd.read_u32()?;
        if (offset as usize) > code_bytes.len() {
            return None;
        }
        let kind = WireRelocKind::from_tag(rd.read_u16()?)?;
        let target = decode_reloc_target(&mut rd)?;
        let addend = rd.read_i64()?;
        relocs.push(RelocTemplate {
            offset,
            kind,
            target,
            addend,
        });
    }

    let unwind = decode_unwind(&mut rd, usize::MAX)?;

    let funclet_count = rd.read_u32()? as usize;
    if funclet_count.checked_mul(14)? > rd.remaining() {
        return None;
    }
    let mut funclets = Vec::with_capacity(funclet_count);
    for _ in 0..funclet_count {
        let is_catch = rd.read_bool()?;
        let fl_align = rd.read_u32()?;
        if fl_align == 0 || !fl_align.is_power_of_two() {
            return None;
        }
        let fl_len = rd.read_u32()? as usize;
        let fl_bytes = rd.read_slice(fl_len)?.to_vec();
        let fl_relocs = decode_relocs(&mut rd, fl_bytes.len(), funclet_count)?;
        let fl_unwind = decode_unwind(&mut rd, funclet_count)?;
        let section_override = match rd.read_u8()? {
            0 => None,
            1 => Some(rd.read_string()?),
            _ => return None,
        };
        funclets.push(CachedFunclet {
            is_catch,
            code_bytes: fl_bytes,
            align: fl_align,
            relocs: fl_relocs,
            unwind: fl_unwind,
            section_override,
        });
    }

    // Re-validate parent `Funclet(i)` references against the finalized `funclet_count`.
    for r in &relocs {
        if !check_funclet_ref(&r.target, funclet_count) {
            return None;
        }
    }
    if !outline_codec::unwind_funclet_refs_valid(&unwind, funclet_count) {
        return None;
    }

    let inst_off_count = rd.read_u32()? as usize;
    if inst_off_count.checked_mul(8)? > rd.remaining() {
        return None;
    }
    let mut inst_offsets = Vec::with_capacity(inst_off_count);
    for _ in 0..inst_off_count {
        inst_offsets.push((rd.read_u32()?, rd.read_u32()?));
    }
    let outline_meta = outline_codec::decode_opt_outline_meta(&mut rd, code_bytes.len())?;

    if rd.remaining() != 0 {
        return None;
    }

    Some(CachedMachineBody {
        code_bytes,
        align,
        relocs,
        unwind,
        funclets,
        inst_offsets,
        outline_meta,
    })
}

struct ByteReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_slice(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        if end > self.bytes.len() {
            return None;
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Some(s)
    }

    fn read_array<const N: usize>(&mut self) -> Option<[u8; N]> {
        let s = self.read_slice(N)?;
        let mut arr = [0u8; N];
        arr.copy_from_slice(s);
        Some(arr)
    }

    fn read_u8(&mut self) -> Option<u8> {
        Some(self.read_array::<1>()?[0])
    }

    fn read_bool(&mut self) -> Option<bool> {
        match self.read_u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    fn read_u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.read_array::<2>()?))
    }

    fn read_u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.read_array::<4>()?))
    }

    fn read_u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_i64(&mut self) -> Option<i64> {
        Some(i64::from_le_bytes(self.read_array::<8>()?))
    }

    fn read_string(&mut self) -> Option<String> {
        let len = self.read_u32()? as usize;
        let bytes = self.read_slice(len)?;
        std::str::from_utf8(bytes).ok().map(str::to_owned)
    }
}

// ---------------------------------------------------------------------------
// Deterministic Byte Encoder
// ---------------------------------------------------------------------------

struct ByteEncoder {
    buf: Vec<u8>,
}

impl ByteEncoder {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(256),
        }
    }

    #[inline]
    fn raw_bytes(&mut self, b: &[u8]) {
        self.buf.extend_from_slice(b);
    }

    #[inline]
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    fn bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    #[inline]
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u128(&mut self, v: u128) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn bytes(&mut self, b: &[u8]) {
        self.u32(b.len() as u32);
        self.buf.extend_from_slice(b);
    }

    fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }

    fn opt_level(&mut self, level: OptLevel) {
        let tag = match level {
            OptLevel::None => 0u8,
            OptLevel::Less => 1,
            OptLevel::Default => 2,
            OptLevel::Aggressive => 3,
            OptLevel::Size => 4,
            OptLevel::MinSize => 5,
        };
        self.u8(tag);
    }

    fn linkage(&mut self, linkage: Linkage) {
        self.u8(linkage as u8);
    }

    fn visibility(&mut self, visibility: Visibility) {
        self.u8(visibility as u8);
    }

    fn calling_conv(&mut self, cc: CallingConv) {
        let tag = match cc {
            CallingConv::C => 0u8,
            CallingConv::Rust => 1,
            CallingConv::SysV64 => 2,
            CallingConv::Win64 => 3,
            CallingConv::Aapcs64 => 4,
            CallingConv::AppleAapcs64 => 5,
            CallingConv::Fast => 6,
            CallingConv::Tail => 7,
            CallingConv::Cold => 8,
            CallingConv::PreserveMost => 9,
            CallingConv::PreserveAll => 10,
            CallingConv::Naked => 11,
            CallingConv::Wasm => 12, CallingConv::Vectorcall => 13, CallingConv::EfiApi => 14, CallingConv::PreserveNone => 15,
        };
        self.u8(tag);
    }

    fn cpu_features(&mut self, feat: CpuFeatures) {
        match feat {
            CpuFeatures::AArch64(wz_target::Arm64Features {
                neon, dotprod, lse, fp16, crc, sha2, rcpc,
                sve, sve2, f32mm, f64mm, i8mm, sve2_aes, sve2_sm4, sve2_sha3, sve2_bitperm, lse2,
            }) => {
                self.u8(0);
                for b in [
                    neon, dotprod, lse, fp16, crc, sha2, rcpc,
                    sve, sve2, f32mm, f64mm, i8mm, sve2_aes, sve2_sm4, sve2_sha3, sve2_bitperm, lse2,
                ] { self.bool(b); }
            }
            CpuFeatures::X86_64(wz_target::X86_64Features {
                sse3, ssse3, sse41, sse42, popcnt, bmi1, bmi2, lzcnt, f16c, avx, avx2, fma,
                avx512f, avx512bw, avx512dq, avx512vl, avx512vbmi, avx512vpopcntdq, avx_vnni,
                avx512_vnni, avx512_bf16, avx512_vbmi2, avx_ifma, avx512_ifma, cx16, xsave_xgetbv,
            }) => {
                self.u8(1);
                for b in [
                    sse3, ssse3, sse41, sse42, popcnt, bmi1, bmi2, lzcnt, f16c, avx, avx2, fma,
                    avx512f, avx512bw, avx512dq, avx512vl, avx512vbmi, avx512vpopcntdq, avx_vnni,
                    avx512_vnni, avx512_bf16, avx512_vbmi2, avx_ifma, avx512_ifma, cx16, xsave_xgetbv,
                ] { self.bool(b); }
            }
            CpuFeatures::Wasm32(wz_target::WasmFeatures {
                simd128, bulk_memory, sign_ext, nontrapping_fptoint, mutable_globals, multivalue,
                reference_types, tail_call, relaxed_simd, atomics, exception_handling,
            }) => {
                self.u8(2);
                for b in [
                    simd128, bulk_memory, sign_ext, nontrapping_fptoint, mutable_globals,
                    multivalue, reference_types, tail_call, relaxed_simd, atomics, exception_handling,
                ] { self.bool(b); }
            }
        }
    }

    fn abi_ext(&mut self, ext: AbiExt) {
        let tag = match ext {
            AbiExt::None => 0u8,
            AbiExt::Zext => 1,
            AbiExt::Sext => 2,
        };
        self.u8(tag);
    }

    fn signature(&mut self, sig: &Signature) {
        self.calling_conv(sig.calling_conv);
        self.bool(sig.variadic);
        self.u32(sig.params.len() as u32);
        for &ty in &sig.params {
            self.u16(ty.raw());
        }
        self.u32(sig.returns.len() as u32);
        for &ty in &sig.returns {
            self.u16(ty.raw());
        }
        self.u32(sig.param_attrs.len() as u32);
        for pa in &sig.param_attrs {
            self.abi_ext(pa.ext);
            match pa.kind {
                ParamKind::Plain | ParamKind::SRet => self.u8(u8::from(pa.kind == ParamKind::SRet)),
                ParamKind::ByVal { size, align } => {
                    self.u8(2);
                    self.u32(size);
                    self.u32(align);
                }
                ParamKind::Block { last } => self.u8(3 + u8::from(last)),
            }
        }
        self.u32(sig.ret_attrs.len() as u32);
        for ra in &sig.ret_attrs {
            self.abi_ext(ra.ext);
        }
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[path = "mono_cache_tests.rs"]
mod tests;
