//! Core per-CGU codegen context (`WzCodegenCx`) and finished `Send` module (`WzModule`).

use std::cell::{Cell, RefCell};

use rustc_abi::{HasDataLayout, TargetDataLayout};
use rustc_attr_ir::Linkage as RustcLinkage;
use rustc_codegen_ssa::traits::{BackendTypes, MiscCodegenMethods, PreDefineCodegenMethods};
use rustc_data_structures::fx::FxHashMap as RustcFxHashMap;
use rustc_hash::{FxHashMap, FxHashSet};
use rustc_hir::def_id::DefId;
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::mono::Visibility as RustcVisibility;
use rustc_middle::ty::layout::{
    FnAbiError, FnAbiOf, FnAbiOfHelpers, FnAbiRequest, HasTyCtxt, HasTypingEnv, LayoutError,
    LayoutOf, LayoutOfHelpers, TyAndLayout,
};
use rustc_middle::ty::{self, Instance, Ty, TyCtxt, TypingEnv};
use rustc_session::{PointerAuthSchema, Session};
use rustc_span::Span;
use rustc_target::callconv::FnAbi;
use rustc_target::spec::{HasTargetSpec, Target};
use wz_ir::{
    BlockId, ConstData, DataId, DataSection, FuncId, FunctionMeta, GlobalRef, Inst, InstFlags,
    InstId, Linkage, Module, Opcode, Signature, SlotId, TypeId, ValueFlags, ValueId, Visibility,
};
use wz_target::{CallingConv, TargetSpec};

use crate::abi::lower_fn_abi;
use crate::debuginfo::{CoverageCounterEntry, DebugUnitInfo};
use crate::driver::WzTargetMachine;
use crate::repr::{
    AggTypeDef, AggTypeId, AggValDef, AggValId, ConstDef, ConstId, WzBasicBlock, WzDebugLoc,
    WzDebugScope, WzDebugVar, WzFnSig, WzFnSigDef, WzFunclet, WzType, WzValue,
};
use crate::rustc_compat::{
    effective_fn_features, effective_fn_opt_level, linkage_from_rustc, opt_level_from_rustc,
    target_spec_from_sess, visibility_from_rustc,
};

/// Finished, `Send + Sync` per-CGU module handed from MIR lowering to optimizer/LTO/emitter.
#[derive(Clone, Debug)]
pub struct WzModule {
    /// CGU name (matches `ModuleCodegen::name`).
    pub name: String,
    /// Verified `wz-ir` SSA module.
    pub ir: Module,
    /// Debuginfo records collected during MIR lowering.
    pub debug: DebugUnitInfo,
    /// Coverage counter records collected under `-C instrument-coverage`.
    pub coverage_counters: Vec<CoverageCounterEntry>,
    /// Data IDs that are external declarations (referenced via `extern static`, not defined here).
    pub extern_data: FxHashSet<DataId>,
    /// External functions imported from a Windows DLL (`__imp_<sym>`).
    pub dllimport_funcs: FxHashSet<FuncId>,
    /// External statics imported from a Windows DLL (`__imp_<sym>`).
    pub dllimport_data: FxHashSet<DataId>,
    /// Defined functions exported from a Windows DLL (`/EXPORT:<sym>`).
    pub dllexport_funcs: FxHashSet<FuncId>,
    /// Defined statics exported from a Windows DLL (`/EXPORT:<sym>,DATA`).
    pub dllexport_data: FxHashSet<DataId>,
    /// Optional custom `#[link_section]` overrides per data object.
    pub data_link_sections: FxHashMap<DataId, String>,
    /// Optional custom `#[link_section]` overrides per function.
    pub fn_link_sections: FxHashMap<FuncId, String>,
    /// Optional explicit `#[align(N)]` overrides per function.
    pub fn_aligns: FxHashMap<FuncId, u32>,
    /// Zero-byte static symbol aliases `(alias_data_id, target_data_id, linkage, visibility)`.
    pub data_aliases: Vec<(DataId, DataId, Linkage, Visibility)>,
    /// Symbols marked `#[used]` / `#[used(linker)]`.
    pub used_symbols: Vec<String>,
    /// Optimizer/emitter pipeline and session codegen settings of the backend that
    /// produced this module. `WriteBackendMethods::{optimize, codegen}` are associated
    /// functions without `&self`, so the backend's own pipeline travels with the module
    /// (like LLVM's per-module `TargetMachine`). `None` only for modules that did not
    /// originate from `WzCodegenBackend` (e.g. raw LTO/test inputs).
    pub target_machine: Option<WzTargetMachine>,
    /// `true` when `WriteBackendMethods::optimize` ran only the lean pre-LTO
    /// canonicalization pipeline (expecting ThinLTO/FatLTO to run the full pipeline).
    /// If rustc skips LTO and calls `codegen` directly, `codegen` finishes full optimization.
    pub pre_lto_only: bool,
}

impl WzModule {
    /// Wraps a standalone `wz_ir::Module` (e.g., allocator shim or LTO-merged module)
    /// into a `WzModule` with empty debug/section metadata.
    pub fn from_ir(name: String, ir: Module) -> Self {
        Self {
            name,
            ir,
            debug: DebugUnitInfo::default(),
            coverage_counters: Vec::new(),
            extern_data: FxHashSet::default(),
            dllimport_funcs: FxHashSet::default(),
            dllimport_data: FxHashSet::default(),
            dllexport_funcs: FxHashSet::default(),
            dllexport_data: FxHashSet::default(),
            data_link_sections: FxHashMap::default(),
            fn_link_sections: FxHashMap::default(),
            fn_aligns: FxHashMap::default(),
            data_aliases: Vec::new(),
            used_symbols: Vec::new(),
            target_machine: None,
            pre_lto_only: false,
        }
    }

    /// Attaches the producing backend's target machine (pipeline + session settings).
    pub fn with_target_machine(mut self, tm: WzTargetMachine) -> Self {
        self.target_machine = Some(tm);
        self
    }
}

/// Key for deduplicating hoisted constants inside a function's `bb0` prologue.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum HoistedConstKey {
    Int(TypeId, u128),
    Float(TypeId, u128),
    Zero(TypeId),
    Undef(TypeId),
    Poison(TypeId),
    Vec(TypeId, Box<([u8; 64], u8)>),
    IntToPtr(u128),
    GlobalAddr(GlobalRef, i64),
}

/// Per-function construction metadata maintained while lowering a function body.
#[derive(Clone, Debug)]
pub struct FuncBuildState {
    pub fn_sig: WzFnSig,
    /// Entry prologue block `bb0` (never a branch target; holds hoisted constants & `AddrOfSlot`).
    pub entry_bb: BlockId,
    /// `Jump(start_bb)` terminator at the end of `bb0`.
    pub entry_jmp: InstId,
    /// First MIR block (`bb1`).
    pub start_bb: BlockId,
    /// Cached `AddrOfSlot` SSA pointers hoisted into `bb0` (dense table indexed by `SlotId`).
    pub slot_addrs: Vec<ValueId>,
    /// Cached hoisted constant SSA values in `bb0`.
    pub hoisted_consts: FxHashMap<HoistedConstKey, ValueId>,
    /// Optional detached dead-code sink block for instructions emitted after a terminator.
    pub dead_sink_bb: Option<BlockId>,
    /// Optional hidden `sret` pointer parameter for `RetAbi::MultiCastSret`.
    pub synthetic_sret_param: Option<ValueId>,
    /// Expected boolean outcome hints recorded by `likely` / `unlikely` / `expect`
    /// (`true` => likely true `2000:1`, `false` => likely false `1:2000`), consumed
    /// when emitting `Opcode::Branch` in `WzBuilder::cond_br` / hinted 1-case `switch`.
    pub branch_hints: FxHashMap<ValueId, bool>,
}

fn zero_init_stack_slots_for_env(
    emitter: Option<&std::ffi::OsStr>,
    explicit: Option<&std::ffi::OsStr>,
) -> bool {
    emitter.is_some_and(|v| v == "ir-only") || explicit.is_some_and(|v| v == "1")
}

/// Returns `true` when IR-interpreter testing (`WHIZZLER_V2_EMITTER=ir-only`) or explicit
/// opt-in (`WHIZZLER_ZERO_INIT_SLOTS=1`) requires defensive stack-slot zero-initialization
/// so `wz_ir::Interpreter` never traps on uninitialized Rust struct/enum padding reads.
/// Native machine targets and `WZ_MIR_DUMP_IR_DIR` dumps match production IR and leave
/// stack slots uninitialized unless explicitly written.
#[inline]
pub fn zero_init_stack_slots_enabled() -> bool {
    zero_init_stack_slots_for_env(
        std::env::var_os("WHIZZLER_V2_EMITTER").as_deref(),
        std::env::var_os("WHIZZLER_ZERO_INIT_SLOTS").as_deref(),
    )
}

/// Mutable CGU state protected by `RefCell` inside [`WzCodegenCx`].
pub struct ModuleState {
    pub name: String,
    pub sanitized_name: String,
    pub target: TargetSpec,
    pub module: Module,
    pub debug: DebugUnitInfo,
    pub coverage_counters: Vec<CoverageCounterEntry>,
    /// Whether to defensively zero-initialize every stack slot for `wz_ir::Interpreter`.
    pub zero_init_slots: bool,

    // Interning tables
    pub agg_types: Vec<AggTypeDef>,
    pub agg_type_map: FxHashMap<AggTypeDef, AggTypeId>,
    pub fn_sigs: Vec<WzFnSigDef>,
    pub consts: Vec<ConstDef>,
    pub const_map: FxHashMap<ConstDef, ConstId>,
    pub agg_vals: Vec<AggValDef>,

    // Symbol maps
    pub func_by_name: FxHashMap<String, FuncId>,
    pub func_sig_map: FxHashMap<FuncId, WzFnSig>,
    pub func_build: FxHashMap<FuncId, FuncBuildState>,
    pub defined_body_started: FxHashSet<FuncId>,

    pub data_by_name: FxHashMap<String, DataId>,
    pub static_by_def_id: FxHashMap<DefId, DataId>,
    /// Verified immutable non-writable non-TLS `External` `.rodata` statics whose
    /// payload exceeded `avail_rodata`'s 512-byte inline limit, enabling on-demand
    /// 16-byte `ConstVec` window reads (e.g. `zmij::STATIC_DATA`) without cloning the
    /// entire static payload into `DataObject::bytes`.
    pub rodata_static_def: FxHashMap<DataId, DefId>,
    pub extern_data: FxHashSet<DataId>,
    pub dllimport_funcs: FxHashSet<FuncId>,
    pub dllimport_data: FxHashSet<DataId>,
    pub dllexport_funcs: FxHashSet<FuncId>,
    pub dllexport_data: FxHashSet<DataId>,
    pub rodata_dedup: FxHashMap<[u8; 32], DataId>,
    pub anon_counter: u64,

    pub data_link_sections: FxHashMap<DataId, String>,
    pub fn_link_sections: FxHashMap<FuncId, String>,
    pub fn_aligns: FxHashMap<FuncId, u32>,
    pub data_aliases: Vec<(DataId, DataId, Linkage, Visibility)>,
    pub used_symbols: Vec<String>,
    /// Dense per-`FuncId` cache for `is_cold_or_panic_symbol(name)`:
    /// `0` = uncached, `1` = not cold/panic, `2` = cold/panic.
    pub(crate) func_cold_symbol_cache: Vec<u8>,
}

impl ModuleState {
    pub fn new(name: String, target: TargetSpec) -> Self {
        let sanitized_name = sanitize_symbol(&name);
        Self {
            name,
            sanitized_name,
            target,
            module: Module::new(target),
            debug: DebugUnitInfo::default(),
            coverage_counters: Vec::new(),
            zero_init_slots: zero_init_stack_slots_enabled(),
            agg_types: Vec::new(),
            agg_type_map: FxHashMap::default(),
            fn_sigs: Vec::new(),
            consts: Vec::new(),
            const_map: FxHashMap::default(),
            agg_vals: Vec::new(),
            func_by_name: FxHashMap::default(),
            func_sig_map: FxHashMap::default(),
            func_build: FxHashMap::default(),
            defined_body_started: FxHashSet::default(),
            data_by_name: FxHashMap::default(),
            static_by_def_id: FxHashMap::default(),
            rodata_static_def: FxHashMap::default(),
            extern_data: FxHashSet::default(),
            dllimport_funcs: FxHashSet::default(),
            dllimport_data: FxHashSet::default(),
            dllexport_funcs: FxHashSet::default(),
            dllexport_data: FxHashSet::default(),
            rodata_dedup: FxHashMap::default(),
            anon_counter: 0,
            data_link_sections: FxHashMap::default(),
            fn_link_sections: FxHashMap::default(),
            fn_aligns: FxHashMap::default(),
            data_aliases: Vec::new(),
            used_symbols: Vec::new(),
            func_cold_symbol_cache: Vec::new(),
        }
    }

    #[inline]
    pub fn intern_agg_type(&mut self, def: AggTypeDef) -> WzType {
        use std::collections::hash_map::Entry;
        match self.agg_type_map.entry(def) {
            Entry::Occupied(e) => WzType::Agg(*e.get()),
            Entry::Vacant(e) => {
                let id = AggTypeId(self.agg_types.len() as u32);
                self.agg_types.push(e.key().clone());
                e.insert(id);
                WzType::Agg(id)
            }
        }
    }

    pub fn intern_fn_sig(&mut self, def: WzFnSigDef) -> WzFnSig {
        let id = WzFnSig(self.fn_sigs.len() as u32);
        self.fn_sigs.push(def);
        id
    }

    #[inline]
    pub fn intern_const(&mut self, def: ConstDef) -> WzValue {
        if matches!(def, ConstDef::Zst) {
            return WzValue::Zst;
        }
        use std::collections::hash_map::Entry;
        match self.const_map.entry(def) {
            Entry::Occupied(e) => WzValue::Const(*e.get()),
            Entry::Vacant(e) => {
                let id = ConstId(self.consts.len() as u32);
                self.consts.push(e.key().clone());
                e.insert(id);
                WzValue::Const(id)
            }
        }
    }

    /// Resolves the [`WzType`] of `v` under an already-held [`ModuleState`] reference.
    #[inline]
    pub(crate) fn val_ty_in(&self, v: WzValue) -> WzType {
        match v {
            WzValue::Zst => WzType::Void,
            WzValue::Ssa { ty, .. } => ty,
            WzValue::SlotAddr { .. } => WzType::Ir(TypeId::PTR),
            WzValue::Const(cid) => match &self.consts[cid.0 as usize] {
                ConstDef::Int { ty, .. }
                | ConstDef::Float { ty, .. }
                | ConstDef::Vec { ty, .. } => WzType::Ir(*ty),
                ConstDef::Zero(ty)
                | ConstDef::Undef(ty)
                | ConstDef::Poison(ty)
                | ConstDef::Struct { ty, .. }
                | ConstDef::SoftVec { ty, .. } => *ty,
                ConstDef::NullPtr | ConstDef::IntToPtr { .. } | ConstDef::GlobalAddr { .. } => {
                    WzType::Ir(TypeId::PTR)
                }
                ConstDef::Zst => WzType::Void,
            },
            WzValue::Agg(aid) => self.agg_vals[aid.0 as usize].ty,
        }
    }

    /// Converts a [`WzType`] into a single representable `wz-ir` [`TypeId`] under an
    /// already-held [`ModuleState`] reference.
    #[inline]
    pub(crate) fn flatten_type_to_ir_in(&self, ty: WzType) -> TypeId {
        match ty {
            WzType::Void => TypeId::VOID,
            WzType::Ir(t) => t,
            WzType::Agg(id) => match &self.agg_types[id.0 as usize] {
                AggTypeDef::SoftVec { elem, count } => {
                    let bytes = elem
                        .byte_size(self.target.pointer_bytes() as u32)
                        .unwrap_or(1) as u64
                        * *count;
                    match bytes {
                        0 | 1 => TypeId::I8,
                        2 => TypeId::I16,
                        3 | 4 => TypeId::I32,
                        5..=8 => TypeId::I64,
                        9..=16 => TypeId::I128,
                        _ => TypeId::PTR,
                    }
                }
                _ => TypeId::PTR,
            },
        }
    }

    /// Cached check for whether `fid`'s symbol name matches a cold/panic/OOM helper.
    #[inline]
    pub(crate) fn is_cold_or_panic_func(&mut self, fid: FuncId) -> bool {
        let idx = fid.index();
        if let Some(&cached) = self.func_cold_symbol_cache.get(idx)
            && cached != 0
        {
            return cached == 2;
        }
        let cold = self
            .module
            .func_name(fid)
            .is_some_and(is_cold_or_panic_symbol);
        if idx >= self.func_cold_symbol_cache.len() {
            self.func_cold_symbol_cache.resize(idx + 1, 0);
        }
        self.func_cold_symbol_cache[idx] = if cold { 2 } else { 1 };
        cold
    }

    pub fn intern_agg_val(&mut self, ty: WzType, elems: Vec<WzValue>) -> WzValue {
        let id = AggValId(self.agg_vals.len() as u32);
        self.agg_vals.push(AggValDef { ty, elems });
        WzValue::Agg(id)
    }

    pub fn next_anon_name(&mut self, prefix: &str) -> String {
        let n = self.anon_counter;
        self.anon_counter += 1;
        format!("__wz_{prefix}_{}_{n}", self.sanitized_name)
    }

    /// Computes byte size & alignment of any [`WzType`].
    pub fn type_size_align(&self, ty: WzType) -> (u64, u32) {
        let ptr_bytes = self.target.pointer_bytes() as u32;
        match ty {
            WzType::Void => (0, 1),
            WzType::Ir(ir_ty) => {
                if let Some((a, b)) = ir_ty.pair_elements() {
                    let (sa, aa) = self.type_size_align(WzType::Ir(a));
                    let (sb, ab) = self.type_size_align(WzType::Ir(b));
                    let b_off = align_up(sa, ab as u64);
                    let max_a = aa.max(ab);
                    (align_up(b_off + sb, max_a as u64), max_a)
                } else if let Some((elem, count)) = ir_ty.multi_elements() {
                    let (se, ae) = self.type_size_align(WzType::Ir(elem));
                    let stride = align_up(se, ae as u64);
                    (stride.saturating_mul(u64::from(count)), ae)
                } else {
                    let sz = ir_ty.byte_size(ptr_bytes).unwrap_or(0) as u64;
                    let align = (sz as u32).clamp(1, 16);
                    (sz, align.next_power_of_two())
                }
            }
            WzType::Agg(id) => match &self.agg_types[id.0 as usize] {
                AggTypeDef::Struct { size, align, .. } => (*size, (*align).max(1)),
                AggTypeDef::Array { elem, count } => {
                    let (es, ea) = self.type_size_align(*elem);
                    let stride = align_up(es, ea as u64);
                    (stride.saturating_mul(*count), ea)
                }
                AggTypeDef::SoftVec { elem, count } => {
                    let es = elem.byte_size(ptr_bytes).unwrap_or(1) as u64;
                    let total = es.saturating_mul(*count);
                    let align = (total.min(64) as u32).max(1).next_power_of_two();
                    (total, align)
                }
                AggTypeDef::Opaque { size, align } => (*size, (*align).max(1)),
            },
        }
    }

    /// Ensures a defined function has its `bb0` prologue + `bb1` start block initialized,
    /// returning the [`BlockId`] to expose to `rustc_codegen_ssa`.
    pub fn append_block(&mut self, func_id: FuncId) -> BlockId {
        use std::collections::hash_map::Entry;
        match self.func_build.entry(func_id) {
            Entry::Vacant(e) => {
                let fn_sig = self.func_sig_map[&func_id];
                let synthetic_sret = self.fn_sigs[fn_sig.0 as usize].synthetic_sret;
                let f = self
                    .module
                    .defined_func_mut(func_id)
                    .expect("append_block on non-defined function");
                let entry_bb = f.create_block();
                debug_assert_eq!(entry_bb, BlockId::new(0));
                let start_bb = f.create_block();
                debug_assert_eq!(start_bb, BlockId::new(1));
                let (ops_start, ops_len) = f.push_operands(&[start_bb.raw()]);
                let entry_jmp = f.append_inst(
                    entry_bb,
                    Inst {
                        op: Opcode::Jump,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start,
                        ops_len,
                        aux: 0,
                    },
                );
                let synthetic_sret_param = if synthetic_sret {
                    f.params.first().copied()
                } else {
                    None
                };
                e.insert(FuncBuildState {
                    fn_sig,
                    entry_bb,
                    entry_jmp,
                    start_bb,
                    slot_addrs: Vec::new(),
                    hoisted_consts: FxHashMap::default(),
                    dead_sink_bb: None,
                    synthetic_sret_param,
                    branch_hints: FxHashMap::default(),
                });
                self.defined_body_started.insert(func_id);
                start_bb
            }
            Entry::Occupied(_) => {
                let f = self
                    .module
                    .defined_func_mut(func_id)
                    .expect("append_block on non-defined function");
                f.create_block()
            }
        }
    }

    /// Inserts a constant or `AddrOfSlot` instruction directly into `bb0` right before `entry_jmp`,
    /// guaranteeing strict SSA dominance over every basic block and `Phi` edge in the function.
    #[allow(clippy::too_many_arguments)]
    pub fn hoist_in_entry(
        &mut self,
        func_id: FuncId,
        op: Opcode,
        flags: InstFlags,
        ty: TypeId,
        val_flags: ValueFlags,
        words: &[u32],
        aux: u16,
    ) -> ValueId {
        let entry_jmp = self.func_build[&func_id].entry_jmp;
        let f = self.module.defined_func_mut(func_id).expect("defined func");
        hoist_in_entry_fn(f, entry_jmp, op, flags, ty, val_flags, words, aux)
    }

    /// Hoists a `ConstData` instruction (`ConstInt`, `ConstFloat`, `ConstVec`) into `bb0`.
    pub fn hoist_const_data(
        &mut self,
        func_id: FuncId,
        op: Opcode,
        ty: TypeId,
        data: ConstData,
    ) -> ValueId {
        let entry_jmp = self.func_build[&func_id].entry_jmp;
        let f = self.module.defined_func_mut(func_id).expect("defined func");
        hoist_const_data_fn(f, entry_jmp, op, ty, data)
    }

    /// Hoists (or retrieves cached) `AddrOfSlot(slot)` in `bb0`.
    #[inline]
    pub fn materialize_slot_addr(&mut self, func_id: FuncId, slot: SlotId) -> ValueId {
        let fb = self.func_build.get_mut(&func_id).expect("func_build");
        let idx = slot.index();
        if let Some(&existing) = fb.slot_addrs.get(idx)
            && existing.is_valid()
        {
            return existing;
        }
        let f = self.module.defined_func_mut(func_id).expect("defined func");
        let val = hoist_in_entry_fn(
            f,
            fb.entry_jmp,
            Opcode::AddrOfSlot,
            InstFlags::NONE,
            TypeId::PTR,
            ValueFlags::NON_NULL,
            &[slot.raw()],
            0,
        );
        if idx >= fb.slot_addrs.len() {
            fb.slot_addrs.resize(idx + 1, ValueId::INVALID);
        }
        fb.slot_addrs[idx] = val;
        val
    }

    fn materialize_hoisted_const_in(
        f: &mut wz_ir::Function,
        fb: &mut FuncBuildState,
        ptr_int_ty: TypeId,
        key: HoistedConstKey,
    ) -> ValueId {
        use std::collections::hash_map::Entry;
        match key {
            HoistedConstKey::IntToPtr(addr) => {
                if let Some(&existing) = fb.hoisted_consts.get(&key) {
                    return existing;
                }
                let mask = if ptr_int_ty == TypeId::I32 {
                    u32::MAX as u128
                } else {
                    u64::MAX as u128
                };
                let raw = Self::materialize_hoisted_const_in(
                    f,
                    fb,
                    ptr_int_ty,
                    HoistedConstKey::Int(ptr_int_ty, addr & mask),
                );
                let val = hoist_in_entry_fn(
                    f,
                    fb.entry_jmp,
                    Opcode::IntToPtr,
                    InstFlags::NONE,
                    TypeId::PTR,
                    ValueFlags::NONE,
                    &[raw.raw()],
                    0,
                );
                fb.hoisted_consts.insert(key, val);
                val
            }
            HoistedConstKey::GlobalAddr(gref, offset) if offset != 0 => {
                if let Some(&existing) = fb.hoisted_consts.get(&key) {
                    return existing;
                }
                let base = match gref {
                    GlobalRef::Data(did) => hoist_in_entry_fn(
                        f,
                        fb.entry_jmp,
                        Opcode::AddrOfGlobal,
                        InstFlags::NONE,
                        TypeId::PTR,
                        ValueFlags::NON_NULL,
                        &[did.raw()],
                        0,
                    ),
                    GlobalRef::Func(fid) => hoist_in_entry_fn(
                        f,
                        fb.entry_jmp,
                        Opcode::AddrOfGlobal,
                        InstFlags::GLOBAL_IS_FUNC,
                        TypeId::PTR,
                        ValueFlags::NON_NULL,
                        &[fid.raw()],
                        0,
                    ),
                };
                let off_bits = if ptr_int_ty == TypeId::I32 {
                    (offset as i32 as u32) as u128
                } else {
                    (offset as u64) as u128
                };
                let off_val = Self::materialize_hoisted_const_in(
                    f,
                    fb,
                    ptr_int_ty,
                    HoistedConstKey::Int(ptr_int_ty, off_bits),
                );
                let val = hoist_in_entry_fn(
                    f,
                    fb.entry_jmp,
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    ValueFlags::NONE,
                    &[base.raw(), off_val.raw()],
                    0,
                );
                fb.hoisted_consts.insert(key, val);
                val
            }
            other => {
                let entry_jmp = fb.entry_jmp;
                match fb.hoisted_consts.entry(other) {
                    Entry::Occupied(e) => *e.get(),
                    Entry::Vacant(e) => {
                        let val = match e.key() {
                            HoistedConstKey::Int(ty, bits) => {
                                let ty = *ty;
                                let bits = *bits;
                                let masked = match ty.int_bits() {
                                    Some(128) => bits,
                                    Some(w) => bits & ((1u128 << w) - 1),
                                    None => bits,
                                };
                                hoist_const_data_fn(
                                    f,
                                    entry_jmp,
                                    Opcode::ConstInt,
                                    ty,
                                    ConstData::Int(masked),
                                )
                            }
                            HoistedConstKey::Float(ty, bits) => hoist_const_data_fn(
                                f,
                                entry_jmp,
                                Opcode::ConstFloat,
                                *ty,
                                ConstData::Float(*bits),
                            ),
                            HoistedConstKey::Zero(ty) => hoist_in_entry_fn(
                                f,
                                entry_jmp,
                                Opcode::ConstZero,
                                InstFlags::NONE,
                                *ty,
                                ValueFlags::CONST,
                                &[],
                                0,
                            ),
                            HoistedConstKey::Undef(ty) => hoist_in_entry_fn(
                                f,
                                entry_jmp,
                                Opcode::ConstUndef,
                                InstFlags::NONE,
                                *ty,
                                ValueFlags::NONE,
                                &[],
                                0,
                            ),
                            HoistedConstKey::Poison(ty) => hoist_in_entry_fn(
                                f,
                                entry_jmp,
                                Opcode::ConstPoison,
                                InstFlags::NONE,
                                *ty,
                                ValueFlags::NONE,
                                &[],
                                0,
                            ),
                            HoistedConstKey::Vec(ty, payload) => {
                                let (bytes, len) = **payload;
                                hoist_const_data_fn(
                                    f,
                                    entry_jmp,
                                    Opcode::ConstVec,
                                    *ty,
                                    ConstData::Vec { bytes, len },
                                )
                            }
                            HoistedConstKey::GlobalAddr(gref, _) => match *gref {
                                GlobalRef::Data(did) => hoist_in_entry_fn(
                                    f,
                                    entry_jmp,
                                    Opcode::AddrOfGlobal,
                                    InstFlags::NONE,
                                    TypeId::PTR,
                                    ValueFlags::NON_NULL,
                                    &[did.raw()],
                                    0,
                                ),
                                GlobalRef::Func(fid) => hoist_in_entry_fn(
                                    f,
                                    entry_jmp,
                                    Opcode::AddrOfGlobal,
                                    InstFlags::GLOBAL_IS_FUNC,
                                    TypeId::PTR,
                                    ValueFlags::NON_NULL,
                                    &[fid.raw()],
                                    0,
                                ),
                            },
                            HoistedConstKey::IntToPtr(_) => unreachable!(),
                        };
                        *e.insert(val)
                    }
                }
            }
        }
    }

    /// Hoists (or retrieves cached) a scalar/vector/global constant into `bb0`.
    #[inline]
    pub fn materialize_hoisted_const(&mut self, func_id: FuncId, key: HoistedConstKey) -> ValueId {
        let ptr_int_ty = if self.module.target.pointer_bytes() == 4 {
            TypeId::I32
        } else {
            TypeId::I64
        };
        let fb = self.func_build.get_mut(&func_id).expect("func_build");
        let f = self.module.defined_func_mut(func_id).expect("defined func");
        Self::materialize_hoisted_const_in(f, fb, ptr_int_ty, key)
    }

    /// Finalizes every defined function (ensuring every block is non-empty and ends
    /// with a valid terminator and recomputing CFG edges) and constructs the [`WzModule`].
    pub fn into_wz_module(mut self) -> WzModule {
        // 1. Ensure every defined function has at least `bb0`, every block ends with a
        //    valid terminator, and unreachable / orphaned EH pad blocks (`CleanupPad`,
        //    `CatchSwitch`, `CatchPad`, `LandingPad` with 0 incoming unwind edges) are
        //    pruned cleanly before verification and optimization.
        for func in &mut self.module.functions {
            if func.blocks.is_empty() {
                let bb0 = func.create_block();
                func.append_inst(
                    bb0,
                    Inst {
                        op: Opcode::Unreachable,
                        flags: InstFlags::NONE,
                        result: ValueId::INVALID,
                        ops_start: 0,
                        ops_len: 0,
                        aux: 0,
                    },
                );
            } else {
                let num_blocks = func.blocks.len();
                for bb_idx in 0..num_blocks {
                    let bb = BlockId::from_usize(bb_idx);
                    let needs_term = match func.blocks[bb_idx].last_inst {
                        id if id.is_invalid() => true,
                        id => !func.insts[id.index()].op.is_terminator(),
                    };
                    if needs_term {
                        func.append_inst(
                            bb,
                            Inst {
                                op: Opcode::Unreachable,
                                flags: InstFlags::NONE,
                                result: ValueId::INVALID,
                                ops_start: 0,
                                ops_len: 0,
                                aux: 0,
                            },
                        );
                    }
                }
            }
            if let Some(remap) = crate::cfg_prune::prune_dead_blocks_and_eh_pads(func) {
                if !self.debug.var_bindings.is_empty() {
                    let fid = func.id;
                    self.debug.var_bindings.retain_mut(|b| {
                        if b.func != fid {
                            return true;
                        }
                        let idx = b.block.index();
                        if idx < remap.len() && remap[idx].is_valid() {
                            b.block = remap[idx];
                            true
                        } else {
                            false
                        }
                    });
                }
            } else {
                func.recompute_cfg();
            }
        }

        // 2. Defensively zero-initialize stack slots only when IR-interpreter / IR-dump
        //    mode is active (the interpreter traps on uninitialized padding reads; native
        //    machine backends match LLVM and leave stack slots uninitialized).
        if self.zero_init_slots {
            let defined_fids: Vec<FuncId> = self.module.functions.iter().map(|f| f.id).collect();
            for fid in defined_fids {
                let Some(entry_jmp) = self.func_build.get(&fid).map(|b| b.entry_jmp) else {
                    continue;
                };
                let slots_to_zero: Vec<(SlotId, u32, u32)> = {
                    let func = self.module.defined_func(fid).unwrap();
                    if func.slots.is_empty() || func.blocks.is_empty() {
                        Vec::new()
                    } else {
                        let mut has_ls = vec![false; func.slots.len()];
                        for bb_idx in 0..func.blocks.len() {
                            let bb = BlockId::from_usize(bb_idx);
                            for inst_id in func.block_insts(bb) {
                                let inst = &func.insts[inst_id.index()];
                                if inst.op == Opcode::LifetimeStart
                                    && let Some(&raw) = func.inst_raw_operands(inst).first()
                                {
                                    let sid = SlotId::new(raw);
                                    if sid.index() < has_ls.len() {
                                        has_ls[sid.index()] = true;
                                    }
                                }
                            }
                        }
                        func.slots
                            .iter()
                            .enumerate()
                            .filter(|(idx, s)| !has_ls[*idx] && s.size > 0)
                            .map(|(idx, s)| (SlotId::from_usize(idx), s.size, s.align))
                            .collect()
                    }
                };
                for (slot, sz, align) in slots_to_zero {
                    let ptr_v = self.materialize_slot_addr(fid, slot);
                    let zero_b =
                        self.materialize_hoisted_const(fid, HoistedConstKey::Int(TypeId::I8, 0));
                    let len_v = self.materialize_hoisted_const(
                        fid,
                        HoistedConstKey::Int(TypeId::I64, u128::from(sz)),
                    );
                    let f = self.module.defined_func_mut(fid).unwrap();
                    let (ops_start, ops_len) =
                        f.push_operands(&[ptr_v.raw(), zero_b.raw(), len_v.raw(), align]);
                    f.insert_inst_before(
                        entry_jmp,
                        Inst {
                            op: Opcode::Memset,
                            flags: InstFlags::NONE,
                            result: ValueId::INVALID,
                            ops_start,
                            ops_len,
                            aux: 0,
                        },
                    );
                }
            }
        }

        // 3. Collapse trivial 2-block straight-line `bb0 -> Jump(bb1)` functions into a
        //    single entry block `bb0` so `-O0` builds hit `wz-regalloc`'s zero-heap 1-block
        //    fast path directly and avoid an unnecessary block jump.
        for func in &mut self.module.functions {
            crate::cfg_prune::collapse_trivial_two_block_func(func, &mut self.debug);
        }

        WzModule {
            name: self.name,
            ir: self.module,
            debug: self.debug,
            coverage_counters: self.coverage_counters,
            extern_data: self.extern_data,
            dllimport_funcs: self.dllimport_funcs,
            dllimport_data: self.dllimport_data,
            dllexport_funcs: self.dllexport_funcs,
            dllexport_data: self.dllexport_data,
            data_link_sections: self.data_link_sections,
            fn_link_sections: self.fn_link_sections,
            fn_aligns: self.fn_aligns,
            data_aliases: self.data_aliases,
            used_symbols: self.used_symbols,
            target_machine: None,
            pre_lto_only: false,
        }
    }
}

/// Per-CGU codegen context implementing `rustc_codegen_ssa::traits::CodegenMethods`.
pub struct WzCodegenCx<'tcx> {
    pub tcx: TyCtxt<'tcx>,
    pub target: TargetSpec,
    pub state: RefCell<ModuleState>,
    pub vtable_cache:
        RefCell<RustcFxHashMap<(Ty<'tcx>, Option<ty::ExistentialTraitRef<'tcx>>), WzValue>>,
    pub eh_personality_cache: RefCell<Option<FuncId>>,
    /// When `Some`, records every `Instance` requested via `get_fn` (used by driver
    /// delta compilation to discover newly referenced helpers, generics, and vtable shims).
    pub recorded_fn_instances: RefCell<Option<Vec<Instance<'tcx>>>>,
    /// Per-CGU cache for formatted debug variable type names (`Ty -> String`).
    pub dbg_type_name_cache: RefCell<RustcFxHashMap<Ty<'tcx>, String>>,
    /// Per-CGU cache from `SourceFile::stable_id` to interned `DebugFileRecord::id`.
    pub dbg_file_id_cache: RefCell<RustcFxHashMap<rustc_span::StableSourceFileId, u32>>,
    /// Per-CGU cache from `Instance` to `FuncId` so repeated `get_fn` calls avoid
    /// recomputing `tcx.symbol_name(instance)`.
    pub fn_by_instance: RefCell<RustcFxHashMap<Instance<'tcx>, FuncId>>,
    /// Per-CGU cache from `AllocId` to `GlobalRef` so repeated constant references skip
    /// `tcx.global_alloc` + BLAKE3 hashing.
    pub alloc_id_cache:
        RefCell<RustcFxHashMap<rustc_middle::mir::interpret::AllocId, GlobalRef>>,
    /// Whether to record IR-anchored debuginfo (`inst_locs` / `inst_locs_by_func`) during
    /// lowering. False on optimized builds whose optimizer invalidates IR instruction ids.
    pub record_ir_dbg_anchors: bool,
    /// Whether to record per-variable debuginfo (`DebugVarRecord`, `DebugVarBinding`,
    /// lexical scopes, vtable debug names, and flat `inst_locs`). Mapped cleanly with
    /// [`Self::set_debug_line_tables_only`] / [`Self::debug_line_tables_only`].
    pub record_var_dbg: Cell<bool>,
}

impl<'tcx> WzCodegenCx<'tcx> {
    pub fn new(tcx: TyCtxt<'tcx>, cgu_name: String) -> Self {
        Self::new_with_dbg_mode(tcx, cgu_name, true, true)
    }

    pub fn new_with_dbg_anchors(
        tcx: TyCtxt<'tcx>,
        cgu_name: String,
        record_ir_dbg_anchors: bool,
    ) -> Self {
        Self::new_with_dbg_mode(tcx, cgu_name, record_ir_dbg_anchors, record_ir_dbg_anchors)
    }

    pub fn new_with_dbg_mode(
        tcx: TyCtxt<'tcx>,
        cgu_name: String,
        record_ir_dbg_anchors: bool,
        record_var_dbg: bool,
    ) -> Self {
        let target = target_spec_from_sess(tcx.sess);
        let mut state = ModuleState::new(cgu_name, target);
        state.debug.line_tables_only = !record_var_dbg;
        Self {
            tcx,
            target,
            state: RefCell::new(state),
            vtable_cache: RefCell::new(RustcFxHashMap::default()),
            eh_personality_cache: RefCell::new(None),
            recorded_fn_instances: RefCell::new(None),
            dbg_type_name_cache: RefCell::new(RustcFxHashMap::default()),
            dbg_file_id_cache: RefCell::new(RustcFxHashMap::default()),
            fn_by_instance: RefCell::new(RustcFxHashMap::default()),
            alloc_id_cache: RefCell::new(RustcFxHashMap::default()),
            record_ir_dbg_anchors,
            record_var_dbg: Cell::new(record_var_dbg),
        }
    }

    /// Configures whether debuginfo lowering skips variable/type/binding/vtable records
    /// and collects only line tables (`files`, `locs`, `inst_locs` / `inst_locs_by_func`).
    #[inline]
    pub fn set_debug_line_tables_only(&self, line_tables_only: bool) {
        self.record_var_dbg.set(!line_tables_only);
        self.state.borrow_mut().debug.line_tables_only = line_tables_only;
    }

    /// Returns `true` when debuginfo lowering is in line-tables-only mode.
    #[inline]
    pub fn debug_line_tables_only(&self) -> bool {
        !self.record_var_dbg.get()
    }

    /// Enables recording of all `Instance`s passed to `get_fn`.
    pub fn enable_fn_instance_recording(&self) {
        *self.recorded_fn_instances.borrow_mut() = Some(Vec::new());
    }

    /// Drains all `Instance`s recorded via `get_fn` since the last drain.
    pub fn drain_recorded_fn_instances(&self) -> Vec<Instance<'tcx>> {
        self.recorded_fn_instances
            .borrow_mut()
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    pub fn finalize(self) -> WzModule {
        self.state.into_inner().into_wz_module()
    }

    /// Appends a module-level `global_asm!` template string to the IR module.
    pub fn push_global_asm(&self, asm: String) {
        self.state.borrow_mut().module.global_asm.push(asm);
    }

    /// Returns the pointer-sized `wz-ir` integer type (`I64` or `I32`).
    #[inline]
    pub fn ptr_sized_ir_int(&self) -> TypeId {
        if self.target.pointer_bytes() == 4 {
            TypeId::I32
        } else {
            TypeId::I64
        }
    }

    /// Declares (or reuses) an external function directly by `wz_ir::Signature`.
    pub fn declare_extern_ir_fn(&self, name: &str, sig: Signature) -> FuncId {
        self.declare_simple_extern(name, sig)
    }

    /// Strips LLVM's leading `\x01` verbatim-symbol prefix on non-Mach-O targets.
    ///
    /// On Mach-O, `\x01` is preserved so `wz-obj::SymbolDecl::linker_name` suppresses
    /// automatic leading `_` mangling. On PE/COFF and ELF, stripping `\x01` here keeps
    /// `#[link_name = "\x01??_7type_info@@6B@"]` identical to `"??_7type_info@@6B@"`
    /// across `wz-ir`, `data_by_name`, and COFF emission.
    #[inline]
    pub fn normalize_symbol_name<'s>(&self, raw: &'s str) -> &'s str {
        if self.target.os != wz_target::Os::MacOs {
            raw.strip_prefix('\x01').unwrap_or(raw)
        } else {
            raw
        }
    }

    /// Declares (or reuses) an external static data symbol by name.
    pub fn declare_extern_data_symbol(&self, name: &str) -> DataId {
        let name = self.normalize_symbol_name(name);
        let mut st = self.state.borrow_mut();
        if let Some(&existing) = st.data_by_name.get(name) {
            return existing;
        }
        let did = st
            .module
            .add_data_object(name, 1, DataSection::Rodata, Vec::new());
        st.extern_data.insert(did);
        st.data_by_name.insert(name.to_owned(), did);
        did
    }

    /// Extracts a `GlobalRef` if `val` is a compile-time global address constant.
    pub fn try_global_ref_of(&self, val: WzValue) -> Option<GlobalRef> {
        if let WzValue::Const(cid) = val
            && let ConstDef::GlobalAddr { gref, .. } = self.state.borrow().consts[cid.0 as usize]
        {
            return Some(gref);
        }
        None
    }

    /// Attempts to read a constant vector of `u32` lane indices from an interned constant.
    pub fn try_read_const_u32_vec(&self, cid: ConstId, lanes: u32) -> Option<Vec<u32>> {
        let st = self.state.borrow();
        match &st.consts[cid.0 as usize] {
            ConstDef::Vec { payload, .. } => {
                let (bytes, len) = **payload;
                let needed = (lanes as usize) * 4;
                if (len as usize) < needed {
                    return None;
                }
                let mut out = Vec::with_capacity(lanes as usize);
                for i in 0..lanes as usize {
                    let b = &bytes[i * 4..i * 4 + 4];
                    out.push(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                }
                Some(out)
            }
            ConstDef::SoftVec { elems, .. } | ConstDef::Struct { fields: elems, .. } => {
                if elems.len() != lanes as usize {
                    return None;
                }
                let mut out = Vec::with_capacity(elems.len());
                for &e in elems {
                    if let WzValue::Const(ecid) = e
                        && let ConstDef::Int { bits, .. } = st.consts[ecid.0 as usize]
                    {
                        out.push(bits as u32);
                        continue;
                    }
                    return None;
                }
                Some(out)
            }
            ConstDef::Zero(_) => Some(vec![0; lanes as usize]),
            _ => None,
        }
    }

    /// Attempts to read `lanes` little-endian `u32`s from a constant data object pointed to by `val`.
    pub fn try_read_data_u32_slice(&self, val: WzValue, lanes: u32) -> Option<Vec<u32>> {
        let WzValue::Const(cid) = val else {
            return None;
        };
        let st = self.state.borrow();
        let ConstDef::GlobalAddr {
            gref: GlobalRef::Data(did),
            offset,
        } = st.consts[cid.0 as usize]
        else {
            return None;
        };
        let off = usize::try_from(offset).ok()?;
        let data = &st.module.data_objects[did.index()].bytes;
        let needed = (lanes as usize) * 4;
        let slice = data.get(off..off + needed)?;
        let mut out = Vec::with_capacity(lanes as usize);
        for i in 0..lanes as usize {
            let b = &slice[i * 4..i * 4 + 4];
            out.push(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        }
        Some(out)
    }

    /// Returns the [`WzFnSigDef`] for a given [`WzFnSig`].
    pub fn fn_sig_def(&self, sig: WzFnSig) -> WzFnSigDef {
        self.state.borrow().fn_sigs[sig.0 as usize].clone()
    }

    /// Declares or retrieves a function by symbol name & lowered signature.
    pub fn declare_extern_by_name(
        &self,
        name: &str,
        sig_id: WzFnSig,
        linkage: Linkage,
        visibility: Visibility,
    ) -> FuncId {
        let name = self.normalize_symbol_name(name);
        let mut st = self.state.borrow_mut();
        if let Some(&existing) = st.func_by_name.get(name) {
            return existing;
        }
        let ir_sig = st.fn_sigs[sig_id.0 as usize].ir_sig.clone();
        let fid = st.module.declare_extern_func(name, ir_sig);
        if let Some(ext) = st.module.extern_funcs.last_mut() {
            ext.linkage = linkage;
            ext.visibility = visibility;
        }
        st.func_by_name.insert(name.to_owned(), fid);
        st.func_sig_map.insert(fid, sig_id);
        fid
    }

    /// Declares a simple external function with a direct [`Signature`].
    pub fn declare_simple_extern(&self, name: &str, ir_sig: Signature) -> FuncId {
        let name = self.normalize_symbol_name(name);
        let mut st = self.state.borrow_mut();
        if let Some(&existing) = st.func_by_name.get(name) {
            return existing;
        }
        let logical_params = ir_sig
            .params
            .iter()
            .enumerate()
            .map(|(i, &ty)| (i, 1, WzType::Ir(ty)))
            .collect();
        let logical_ret_ty = ir_sig
            .call_result_type()
            .map(|t| {
                if t.is_void() {
                    WzType::Void
                } else {
                    WzType::Ir(t)
                }
            })
            .unwrap_or(WzType::Void);
        let ret_abi = match ir_sig.returns.as_slice() {
            [] => crate::repr::RetAbi::Void,
            [r] => crate::repr::RetAbi::Direct {
                ir_ty: *r,
                zext: false,
                sext: false,
            },
            [a, b] => crate::repr::RetAbi::Pair(*a, *b),
            [a, b, c] if a == b && b == c => crate::repr::RetAbi::MultiDirect {
                elem: *a,
                count: 3,
            },
            [a, b, c, d] if a == b && b == c && c == d => crate::repr::RetAbi::MultiDirect {
                elem: *a,
                count: 4,
            },
            _ => crate::repr::RetAbi::Void,
        };
        let param_abis = ir_sig
            .params
            .iter()
            .map(|&ir_ty| crate::repr::ParamAbi::Direct {
                ir_ty,
                zext: false,
                sext: false,
                nonnull: false,
                noalias: false,
                readonly: false,
            })
            .collect();
        let sig_id = st.intern_fn_sig(WzFnSigDef {
            ir_sig: ir_sig.clone(),
            logical_params,
            param_abis,
            ret_abi,
            logical_ret_ty,
            fixed_arg_count: if ir_sig.variadic {
                Some(ir_sig.params.len() as u16)
            } else {
                None
            },
            synthetic_sret: false,
        });
        let fid = st.module.declare_extern_func(name, ir_sig);
        st.func_by_name.insert(name.to_owned(), fid);
        st.func_sig_map.insert(fid, sig_id);
        fid
    }

    /// Determines whether a `static` item requires writable storage (`.data`/`.bss`/`.tls`).
    ///
    /// Returns `true` for `static mut`, interior-mutable types (`!ty.is_freeze`, e.g.
    /// `Atomic*`, `UnsafeCell`, `Mutex`, `OnceLock`), or mutable constant allocations.
    pub fn is_static_writable(
        &self,
        def_id: DefId,
        ty: Ty<'tcx>,
        alloc: Option<rustc_middle::mir::interpret::ConstAllocation<'tcx>>,
    ) -> bool {
        if self.tcx.is_mutable_static(def_id) || !ty.is_freeze(self.tcx, self.typing_env()) {
            return true;
        }
        if let Some(a) = alloc {
            return a.inner().mutability == rustc_ast::Mutability::Mut;
        }
        if !self.tcx.is_foreign_item(def_id)
            && let Ok(a) = self.tcx.eval_static_initializer(def_id)
        {
            return a.inner().mutability == rustc_ast::Mutability::Mut;
        }
        false
    }

    /// Computes `(align, is_writable)` for a static item without calling `tcx.type_of`
    /// on synthetic nested statics (`DefKind::Static { nested: true, .. }`), which have
    /// no HIR `type_of` query and instead carry their alignment/mutability in their
    /// `ConstAllocation`.
    pub fn static_align_and_writable(
        &self,
        def_id: DefId,
        alloc: Option<rustc_middle::mir::interpret::ConstAllocation<'tcx>>,
    ) -> (u32, bool) {
        let is_nested = matches!(
            self.tcx.def_kind(def_id),
            rustc_hir::def::DefKind::Static { nested: true, .. }
        );
        if is_nested {
            if let Some(a) = alloc.or_else(|| self.tcx.eval_static_initializer(def_id).ok()) {
                let inner = a.inner();
                return (
                    (inner.align.bytes() as u32).max(1),
                    inner.mutability == rustc_ast::Mutability::Mut,
                );
            }
            return (1, false);
        }
        let ty = self.tcx.normalize_erasing_regions(
            self.typing_env(),
            self.tcx.type_of(def_id).instantiate_identity(),
        );
        let layout = self.layout_of(ty);
        let align = (layout.align.bytes() as u32).max(1);
        let writable = self.is_static_writable(def_id, ty, alloc);
        (align, writable)
    }

    /// Looks up or declares an external static data symbol by `DefId`.
    pub fn get_or_declare_static(&self, def_id: DefId) -> DataId {
        if let Some(&did) = self.state.borrow().static_by_def_id.get(&def_id) {
            return did;
        }
        let instance = Instance::mono(self.tcx, def_id);
        let symbol_name = self.normalize_symbol_name(self.tcx.symbol_name(instance).name);
        let is_nested = matches!(
            self.tcx.def_kind(def_id),
            rustc_hir::def::DefKind::Static { nested: true, .. }
        );
        let (align, is_writable) = self.static_align_and_writable(def_id, None);
        let is_tls = !is_nested && self.tcx.is_thread_local_static(def_id);
        let section = if is_tls {
            DataSection::Tls
        } else if is_writable {
            DataSection::Data
        } else {
            DataSection::Rodata
        };
        let attrs = if is_nested {
            None
        } else {
            Some(self.tcx.codegen_fn_attrs(def_id))
        };
        let ext_linkage = if is_nested {
            Linkage::Internal
        } else {
            attrs
                .and_then(|a| a.linkage)
                .map(linkage_from_rustc)
                .unwrap_or(Linkage::External)
        };

        let is_dllimport = crate::win_dll::should_dllimport_static(self.tcx, &self.target, def_id);

        let existing_opt = self.state.borrow().data_by_name.get(symbol_name).copied();
        if let Some(existing) = existing_opt {
            let mut st = self.state.borrow_mut();
            st.static_by_def_id.insert(def_id, existing);
            if is_dllimport && st.extern_data.contains(&existing) {
                st.dllimport_data.insert(existing);
            }
            return existing;
        }

        // For cross-crate/cross-CGU immutable `.rodata` statics (e.g. lookup tables such as
        // `serde_json::ser::ESCAPE`), materialize small fully-initialized reloc-free payloads
        // as `AvailableExternally` so optimization passes can inspect their bytes while keeping
        // the symbol in `extern_data` (demoted back to empty `External` before emission).
        let mut large_rodata_def = None;
        let avail_rodata = if self.tcx.sess.opts.optimize != rustc_session::config::OptLevel::No
            && !is_nested
            && !is_dllimport
            && !self.tcx.is_foreign_item(def_id)
            && section == DataSection::Rodata
            && !is_writable
            && !is_tls
            && ext_linkage == Linkage::External
            && attrs.is_some_and(|a| a.link_section.is_none())
            && let Ok(alloc) = self.tcx.eval_static_initializer(def_id)
            && alloc.inner().mutability == rustc_ast::Mutability::Not
        {
            let (auth_align, auth_writable) = self.static_align_and_writable(def_id, Some(alloc));
            let inner = alloc.inner();
            if !auth_writable
                && inner.len() > 0
                && inner.len() <= 512
                && inner.provenance().ptrs().is_empty()
                && inner
                    .init_mask()
                    .is_range_initialized(rustc_middle::mir::interpret::AllocRange {
                        start: rustc_abi::Size::ZERO,
                        size: inner.size(),
                    })
                    .is_ok()
            {
                Some((
                    inner
                        .inspect_with_uninit_and_ptr_outside_interpreter(0..inner.len())
                        .to_vec(),
                    auth_align.max(1),
                ))
            } else {
                if !auth_writable && inner.len() >= 16 {
                    large_rodata_def = Some(def_id);
                }
                None
            }
        } else {
            None
        };

        let mut st = self.state.borrow_mut();
        if let Some(&existing) = st.data_by_name.get(symbol_name) {
            st.static_by_def_id.insert(def_id, existing);
            if is_dllimport && st.extern_data.contains(&existing) {
                st.dllimport_data.insert(existing);
            }
            return existing;
        }
        let (init_bytes, eff_align, eff_linkage) = match avail_rodata {
            Some((bytes, auth_align)) => (bytes, auth_align, Linkage::AvailableExternally),
            None => (Vec::new(), align, ext_linkage),
        };
        let did = st
            .module
            .add_data_object(symbol_name, eff_align, section, init_bytes);
        {
            let obj = &mut st.module.data_objects[did.index()];
            obj.linkage = eff_linkage;
            obj.writable = !matches!(section, DataSection::Rodata);
        }
        st.extern_data.insert(did);
        if is_dllimport {
            st.dllimport_data.insert(did);
        }
        st.data_by_name.insert(symbol_name.to_owned(), did);
        st.static_by_def_id.insert(def_id, did);
        if let Some(ro_def_id) = large_rodata_def {
            st.rodata_static_def.insert(did, ro_def_id);
        }
        did
    }
}

/// Reads a strictly bounds-checked, initialized, provenance-free 16-byte window from an
/// immutable cross-CGU/cross-crate `static` registered in [`ModuleState::rodata_static_def`]
/// without materializing the entire allocation in `DataObject::bytes`.
///
/// Pure over `tcx` (never borrows [`WzCodegenCx::state`]).
pub(crate) fn read_verified_rodata_v128_window(
    tcx: TyCtxt<'_>,
    def_id: DefId,
    load_off: i64,
    elem_bytes: i64,
    ptr_bytes: u64,
) -> Option<([u8; 16], u32)> {
    if tcx.is_foreign_item(def_id)
        || tcx.is_thread_local_static(def_id)
        || tcx.is_mutable_static(def_id)
        || matches!(
            tcx.def_kind(def_id),
            rustc_hir::def::DefKind::Static { nested: true, .. }
        )
    {
        return None;
    }
    let attrs = tcx.codegen_fn_attrs(def_id);
    if attrs.link_section.is_some()
        || matches!(
            attrs.linkage.map(linkage_from_rustc),
            Some(l) if l != Linkage::External
        )
    {
        return None;
    }
    let typing_env = rustc_middle::ty::TypingEnv::fully_monomorphized();
    let ty = tcx.normalize_erasing_regions(typing_env, tcx.type_of(def_id).instantiate_identity());
    if !ty.is_freeze(tcx, typing_env) {
        return None;
    }
    let alloc = tcx.eval_static_initializer(def_id).ok()?;
    let inner = alloc.inner();
    if inner.mutability != rustc_ast::Mutability::Not || inner.len() < 16 {
        return None;
    }
    let bound_len = i64::try_from(inner.len()).ok()?;
    let (win_start, idx) =
        crate::simd::find_safe_v128_window(load_off, elem_bytes, bound_len, |start| {
            let ws = start as u64;
            let we = ws + 16;
            if inner.provenance().ptrs().iter().any(|&(off, _)| {
                let rs = off.bytes();
                let re = rs.saturating_add(ptr_bytes);
                rs < we && re > ws
            }) {
                return false;
            }
            inner
                .init_mask()
                .is_range_initialized(rustc_middle::mir::interpret::AllocRange {
                    start: rustc_abi::Size::from_bytes(ws),
                    size: rustc_abi::Size::from_bytes(16),
                })
                .is_ok()
        })?;
    let ws = win_start as usize;
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&inner.inspect_with_uninit_and_ptr_outside_interpreter(ws..ws + 16));
    Some((bytes, idx))
}

impl<'tcx> BackendTypes for WzCodegenCx<'tcx> {
    type Function = FuncId;
    type BasicBlock = WzBasicBlock;
    type Funclet = WzFunclet;
    type Value = WzValue;
    type Type = WzType;
    type FunctionSignature = WzFnSig;
    type DIScope = WzDebugScope;
    type DILocation = WzDebugLoc;
    type DIVariable = WzDebugVar;
}

impl<'tcx> HasTyCtxt<'tcx> for WzCodegenCx<'tcx> {
    fn tcx(&self) -> TyCtxt<'tcx> {
        self.tcx
    }
}

impl<'tcx> HasTypingEnv<'tcx> for WzCodegenCx<'tcx> {
    fn typing_env(&self) -> TypingEnv<'tcx> {
        TypingEnv::fully_monomorphized()
    }
}

impl<'tcx> HasDataLayout for WzCodegenCx<'tcx> {
    fn data_layout(&self) -> &TargetDataLayout {
        &self.tcx.data_layout
    }
}

impl<'tcx> HasTargetSpec for WzCodegenCx<'tcx> {
    fn target_spec(&self) -> &Target {
        &self.tcx.sess.target
    }
}

impl<'tcx> LayoutOfHelpers<'tcx> for WzCodegenCx<'tcx> {
    type LayoutOfResult = TyAndLayout<'tcx>;

    fn handle_layout_err(&self, err: LayoutError<'tcx>, span: Span, ty: Ty<'tcx>) -> ! {
        if let LayoutError::SizeOverflow(_)
        | LayoutError::ReferencesError(_)
        | LayoutError::InvalidSimd { .. } = err
        {
            self.tcx.dcx().span_fatal(span, err.to_string())
        } else {
            self.tcx
                .dcx()
                .span_bug(span, format!("failed to get layout for `{ty}`: {err}"))
        }
    }
}

impl<'tcx> FnAbiOfHelpers<'tcx> for WzCodegenCx<'tcx> {
    type FnAbiOfResult = &'tcx FnAbi<'tcx, Ty<'tcx>>;

    fn handle_fn_abi_err(
        &self,
        err: FnAbiError<'tcx>,
        span: Span,
        fn_abi_request: FnAbiRequest<'tcx>,
    ) -> ! {
        match err {
            FnAbiError::Layout(layout_err) => self.tcx.dcx().span_fatal(
                span,
                format!("failed to compute FnAbi for {fn_abi_request:?}: {layout_err}"),
            ),
        }
    }
}

impl<'tcx> PreDefineCodegenMethods<'tcx> for WzCodegenCx<'tcx> {
    fn predefine_static(
        &mut self,
        def_id: DefId,
        linkage: RustcLinkage,
        visibility: RustcVisibility,
        symbol_name: &str,
    ) {
        let symbol_name = self.normalize_symbol_name(symbol_name);
        let is_nested = matches!(
            self.tcx.def_kind(def_id),
            rustc_hir::def::DefKind::Static { nested: true, .. }
        );
        let (align, is_writable) = self.static_align_and_writable(def_id, None);
        let is_tls = !is_nested && self.tcx.is_thread_local_static(def_id);
        let section = if is_tls {
            DataSection::Tls
        } else if is_writable {
            DataSection::Data
        } else {
            DataSection::Rodata
        };

        let attrs = if is_nested {
            None
        } else {
            Some(self.tcx.codegen_fn_attrs(def_id))
        };
        let ir_linkage = linkage_from_rustc(linkage);
        let ir_vis = visibility_from_rustc(visibility);
        let is_extern_only =
            (!is_nested && self.tcx.is_foreign_item(def_id))
                || ir_linkage == Linkage::AvailableExternally;
        let did = {
            let mut st = self.state.borrow_mut();
            let did = if let Some(&existing) = st.data_by_name.get(symbol_name) {
                st.static_by_def_id.insert(def_id, existing);
                let was_avail_extern = st.module.data_objects[existing.index()].linkage
                    == Linkage::AvailableExternally;
                if is_extern_only {
                    st.extern_data.insert(existing);
                } else if was_avail_extern {
                    // Clear any speculative `AvailableExternally` rodata preview before
                    // `codegen_static` materializes the authoritative local definition.
                    st.extern_data.remove(&existing);
                }
                let obj = &mut st.module.data_objects[existing.index()];
                if was_avail_extern && ir_linkage != Linkage::AvailableExternally {
                    obj.bytes.clear();
                    obj.relocs.clear();
                }
                obj.linkage = ir_linkage;
                obj.visibility = ir_vis;
                obj.align = align;
                obj.section = section;
                obj.writable = !matches!(section, DataSection::Rodata);
                existing
            } else {
                let did = st
                    .module
                    .add_data_object(symbol_name, align, section, Vec::new());
                {
                    let obj = &mut st.module.data_objects[did.index()];
                    obj.linkage = ir_linkage;
                    obj.visibility = ir_vis;
                    obj.writable = !matches!(section, DataSection::Rodata);
                }
                // Keep the static marked as external until `codegen_static` materializes a
                // concrete non-`AvailableExternally` initializer (foreign `extern { static ... }`
                // items never succeed `eval_static_initializer` and must stay undefined imports).
                st.extern_data.insert(did);
                if let Some(attrs) = attrs {
                    if let Some(sec) = attrs.link_section {
                        st.data_link_sections.insert(did, sec.as_str().to_owned());
                    }
                    if attrs.flags.contains(CodegenFnAttrFlags::USED_LINKER) {
                        st.used_symbols.push(symbol_name.to_owned());
                    }
                }
                st.data_by_name.insert(symbol_name.to_owned(), did);
                st.static_by_def_id.insert(def_id, did);
                did
            };
            crate::win_dll::record_predefined_static_dll_attrs(
                self,
                &mut st,
                def_id,
                did,
                (ir_linkage, ir_vis),
                is_extern_only,
                is_tls,
            );
            did
        };

        // Register externally-implementable-item (EII) static symbol aliases.
        if let Some(attrs) = attrs
            && !attrs.foreign_item_symbol_aliases.is_empty()
        {
            for &(alias_def_id, alias_linkage, alias_vis) in &attrs.foreign_item_symbol_aliases {
                let alias_inst = Instance::mono(self.tcx, alias_def_id);
                let alias_sym = self
                    .normalize_symbol_name(self.tcx.symbol_name(alias_inst).name)
                    .to_owned();
                if alias_sym == symbol_name {
                    continue;
                }
                let alias_ir_linkage = linkage_from_rustc(alias_linkage);
                let alias_ir_vis = visibility_from_rustc(alias_vis);
                let mut st = self.state.borrow_mut();
                let alias_did = if let Some(&existing) = st.data_by_name.get(&alias_sym) {
                    st.static_by_def_id.insert(alias_def_id, existing);
                    existing
                } else {
                    let adid = st.module.add_data_object(
                        alias_sym.clone(),
                        align,
                        section,
                        Vec::new(),
                    );
                    {
                        let obj = &mut st.module.data_objects[adid.index()];
                        obj.linkage = alias_ir_linkage;
                        obj.visibility = alias_ir_vis;
                        obj.writable = !matches!(section, DataSection::Rodata);
                    }
                    // Keep alias marked external in wz-ir so codegen accesses it via
                    // its own linker symbol (preserving weak-def interposition), while
                    // `driver.rs` emits it as a zero-byte `wz-obj` data alias to `did`.
                    st.extern_data.insert(adid);
                    st.data_by_name.insert(alias_sym, adid);
                    st.static_by_def_id.insert(alias_def_id, adid);
                    adid
                };
                if !st.data_aliases.iter().any(|&(a, _, _, _)| a == alias_did) {
                    st.data_aliases
                        .push((alias_did, did, alias_ir_linkage, alias_ir_vis));
                }
                crate::win_dll::record_predefined_static_alias_dllexport(
                    self,
                    &mut st,
                    alias_did,
                    alias_ir_linkage,
                    alias_ir_vis,
                    is_tls,
                );
            }
        }
    }

    fn predefine_fn(
        &mut self,
        instance: Instance<'tcx>,
        linkage: RustcLinkage,
        visibility: RustcVisibility,
        symbol_name: &str,
    ) {
        let symbol_name = self.normalize_symbol_name(symbol_name);
        let fn_abi = self.fn_abi_of_instance(instance, ty::List::empty());
        let sig_def = lower_fn_abi(self, fn_abi);
        let param_deref = crate::abi::compute_param_deref(self, fn_abi, &sig_def);
        let param_ranges = crate::abi::compute_param_ranges(self, fn_abi, &sig_def);
        let blocked_noalias = crate::abi::compute_noalias_blocked_params(self, fn_abi, &sig_def);
        let ir_sig = sig_def.ir_sig.clone();

        let attrs = if self.tcx.def_kind(instance.def_id()).has_codegen_attrs() {
            Some(self.tcx.codegen_instance_attrs(instance.def))
        } else {
            None
        };
        let attrs_ref = attrs.as_deref();

        let target_features = effective_fn_features(&self.target, self.tcx.sess, attrs_ref);
        let mut meta = FunctionMeta::new(target_features);
        meta.opt_level = effective_fn_opt_level(
            opt_level_from_rustc(self.tcx.sess.opts.optimize),
            attrs_ref,
        );
        meta.calling_conv = ir_sig.calling_conv;
        meta.linkage = linkage_from_rustc(linkage);
        meta.visibility = visibility_from_rustc(visibility);

        if let Some(a) = attrs_ref {
            meta.cold = a.flags.contains(CodegenFnAttrFlags::COLD);
            match a.inline {
                rustc_attr_ir::InlineAttr::Hint => meta.inline_hint = true,
                rustc_attr_ir::InlineAttr::Always | rustc_attr_ir::InlineAttr::Force { .. } => {
                    meta.always_inline = true;
                }
                rustc_attr_ir::InlineAttr::Never => meta.no_inline = true,
                rustc_attr_ir::InlineAttr::None => {}
            }
            if a.flags.contains(CodegenFnAttrFlags::NAKED) {
                meta.calling_conv = CallingConv::Naked;
            }
        }
        // Rust `drop_in_place` glue and compiler-synthesized shims (matching
        // `rustc_codegen_llvm`'s `UnnamedAddr::Global` policy; `Reify` stays conservative)
        // have non-unique identity under `core::ptr::fn_addr_eq`.
        if matches!(
            instance.def,
            ty::InstanceKind::Shim(
                ty::ShimKind::DropGlue(..)
                    | ty::ShimKind::Clone(..)
                    | ty::ShimKind::ClosureOnce { .. }
                    | ty::ShimKind::FnPtr(..)
                    | ty::ShimKind::VTable(..)
            )
        ) && attrs_ref.is_none_or(|a| {
            !a.flags.contains(CodegenFnAttrFlags::USED_COMPILER)
                && !a.flags.contains(CodegenFnAttrFlags::USED_LINKER)
                && a.link_section.is_none()
        }) {
            meta.address_significant = false;
        }

        let mut st = self.state.borrow_mut();
        if st.func_by_name.contains_key(symbol_name) {
            return;
        }
        let (fn_linkage, fn_vis) = (meta.linkage, meta.visibility);
        let sig_id = st.intern_fn_sig(sig_def);
        let fid = st.module.define_function(symbol_name, ir_sig, Some(meta));
        crate::win_dll::record_predefined_fn_dllexport(self, &mut st, fid, fn_linkage, fn_vis);
        {
            let st_ref = &mut *st;
            let param_abis = &st_ref.fn_sigs[sig_id.0 as usize].param_abis;
            if let Some(f) = st_ref.module.defined_func_mut(fid) {
                let mut ir_idx = 0usize;
                for pabi in param_abis {
                    match pabi {
                        crate::repr::ParamAbi::SRet { .. } => {
                            if let Some(&vid) = f.params.get(ir_idx) {
                                let flags = &mut f.values[vid.index()].flags;
                                *flags = flags
                                    .union(ValueFlags::NO_ALIAS)
                                    .union(ValueFlags::NON_NULL);
                            }
                            ir_idx += 1;
                        }
                        crate::repr::ParamAbi::Direct {
                            ir_ty,
                            nonnull,
                            noalias,
                            readonly,
                            ..
                        } => {
                            if *ir_ty == TypeId::PTR
                                && let Some(&vid) = f.params.get(ir_idx)
                            {
                                let flags = &mut f.values[vid.index()].flags;
                                if *noalias
                                    && !blocked_noalias.get(ir_idx).copied().unwrap_or(false)
                                {
                                    *flags = flags.union(ValueFlags::NO_ALIAS);
                                }
                                if *nonnull {
                                    *flags = flags.union(ValueFlags::NON_NULL);
                                }
                                if *readonly {
                                    *flags = flags.union(ValueFlags::READ_ONLY);
                                }
                            }
                            ir_idx += 1;
                        }
                        crate::repr::ParamAbi::ByVal { .. } => {
                            if let Some(&vid) = f.params.get(ir_idx) {
                                let flags = &mut f.values[vid.index()].flags;
                                *flags = flags
                                    .union(ValueFlags::NO_ALIAS)
                                    .union(ValueFlags::NON_NULL);
                            }
                            ir_idx += 1;
                        }
                        crate::repr::ParamAbi::Cast { units, .. } => {
                            ir_idx += units.len();
                        }
                    }
                }
                crate::abi::apply_param_deref_and_ranges(f, &param_deref, &param_ranges);
            }
        }
        if let Some(a) = attrs_ref {
            if let Some(sec) = a.link_section {
                st.fn_link_sections.insert(fid, sec.as_str().to_owned());
            }
            if let Some(align) = a.alignment {
                st.fn_aligns.insert(fid, align.bytes() as u32);
            }
            if a.flags.contains(CodegenFnAttrFlags::USED_LINKER) {
                st.used_symbols.push(symbol_name.to_owned());
            }
        }
        st.func_by_name.insert(symbol_name.to_owned(), fid);
        st.func_sig_map.insert(fid, sig_id);

        // Emit forwarding function stubs for externally-implementable-item (EII) aliases.
        if let Some(a) = attrs_ref
            && !a.foreign_item_symbol_aliases.is_empty()
        {
            let aliases = a.foreign_item_symbol_aliases.clone();
            let base_sig = st.fn_sigs[sig_id.0 as usize].ir_sig.clone();
            let base_meta = st
                .module
                .defined_func(fid)
                .map(|f| f.meta.clone())
                .unwrap_or_else(|| FunctionMeta::new(target_features));
            drop(st);
            for (alias_def_id, alias_linkage, alias_vis) in aliases {
                let alias_sym = self
                    .normalize_symbol_name(
                        self.tcx
                            .symbol_name(Instance::mono(self.tcx, alias_def_id))
                            .name,
                    )
                    .to_owned();
                if alias_sym == symbol_name {
                    continue;
                }
                let mut st = self.state.borrow_mut();
                if st.func_by_name.contains_key(&alias_sym) {
                    continue;
                }
                let mut alias_meta = base_meta.clone();
                alias_meta.linkage = linkage_from_rustc(alias_linkage);
                alias_meta.visibility = visibility_from_rustc(alias_vis);
                if matches!(
                    alias_meta.linkage,
                    Linkage::WeakAny | Linkage::LinkOnceAny
                ) {
                    // Keep weak EII defaults linker-interposable by preventing local inlining.
                    alias_meta.no_inline = true;
                    alias_meta.always_inline = false;
                }
                let (alias_l, alias_v) = (alias_meta.linkage, alias_meta.visibility);
                let alias_fid =
                    st.module
                        .define_function(alias_sym.clone(), base_sig.clone(), Some(alias_meta));
                crate::win_dll::record_predefined_fn_dllexport(
                    self, &mut st, alias_fid, alias_l, alias_v,
                );
                if let Some(f) = st.module.defined_func_mut(alias_fid) {
                    let bb0 = f.create_block();
                    let param_words: Vec<u32> = f.params.iter().map(|v| v.raw()).collect();
                    let aux_idx = f.aux_calls.len() as u16;
                    f.aux_calls.push(wz_ir::CallData {
                        target: wz_ir::CallTarget::Direct(fid),
                        fixed_arg_count: None,
                        funclet: None,
                    });
                    let (ops_start, ops_len) = f.push_operands(&param_words);
                    f.append_inst(
                        bb0,
                        Inst {
                            op: Opcode::TailCall,
                            flags: InstFlags::NONE,
                            result: ValueId::INVALID,
                            ops_start,
                            ops_len,
                            aux: aux_idx,
                        },
                    );
                }
                if let Some(sec) = a.link_section {
                    st.fn_link_sections
                        .insert(alias_fid, sec.as_str().to_owned());
                }
                if let Some(align) = a.alignment {
                    st.fn_aligns.insert(alias_fid, align.bytes() as u32);
                }
                st.func_by_name.insert(alias_sym, alias_fid);
                st.func_sig_map.insert(alias_fid, sig_id);
            }
        }
    }
}

impl<'tcx> MiscCodegenMethods<'tcx> for WzCodegenCx<'tcx> {
    fn vtables(
        &self,
    ) -> &RefCell<RustcFxHashMap<(Ty<'tcx>, Option<ty::ExistentialTraitRef<'tcx>>), Self::Value>>
    {
        &self.vtable_cache
    }

    fn get_fn(&self, instance: Instance<'tcx>) -> Self::Function {
        if let Some(list) = self.recorded_fn_instances.borrow_mut().as_mut() {
            list.push(instance);
        }
        if let Some(&fid) = self.fn_by_instance.borrow().get(&instance) {
            return fid;
        }
        let symbol_name = self.normalize_symbol_name(self.tcx.symbol_name(instance).name);
        let existing_fid = self.state.borrow().func_by_name.get(symbol_name).copied();
        if let Some(fid) = existing_fid {
            crate::win_dll::record_extern_fn_dllimport(self, instance.def_id(), fid);
            self.fn_by_instance.borrow_mut().insert(instance, fid);
            return fid;
        }
        let fn_abi = self.fn_abi_of_instance(instance, ty::List::empty());
        let sig_def = lower_fn_abi(self, fn_abi);
        let sig_id = self.state.borrow_mut().intern_fn_sig(sig_def);
        let fid = self.declare_extern_by_name(
            symbol_name,
            sig_id,
            Linkage::External,
            Visibility::Default,
        );
        {
            let mut st = self.state.borrow_mut();
            if let Some(ext) = st.module.extern_funcs.last_mut()
                && ext.id == fid
            {
                crate::abi::apply_wasm_import_module(self.tcx, instance.def_id(), ext);
                if let Some(binding) = crate::rustc_compat::wasm_import_binding(self.tcx, instance) {
                    ext.import_module = Some(binding);
                }
            }
        }
        crate::win_dll::record_extern_fn_dllimport(self, instance.def_id(), fid);
        self.fn_by_instance.borrow_mut().insert(instance, fid);
        fid
    }

    fn get_fn_addr(
        &self,
        instance: Instance<'tcx>,
        _pointer_auth_schema: Option<&PointerAuthSchema>,
    ) -> Self::Value {
        let fid = self.get_fn(instance);
        self.state.borrow_mut().intern_const(ConstDef::GlobalAddr {
            gref: GlobalRef::Func(fid),
            offset: 0,
        })
    }

    fn eh_personality(&self) -> Self::Function {
        if let Some(fid) = *self.eh_personality_cache.borrow() {
            return fid;
        }
        let fid = if let Some(def_id) = self.tcx.lang_items().eh_personality() {
            let instance = Instance::mono(self.tcx, def_id);
            self.get_fn(instance)
        } else {
            let name = if self.target.uses_msvc_seh() {
                "__CxxFrameHandler3"
            } else {
                "rust_eh_personality"
            };
            let cc = self.target.default_c_call_conv();
            let sig = Signature::new(vec![], vec![TypeId::I32], cc);
            self.declare_simple_extern(name, sig)
        };
        *self.eh_personality_cache.borrow_mut() = Some(fid);
        fid
    }

    fn sess(&self) -> &Session {
        self.tcx.sess
    }

    fn set_frame_pointer_type(&self, _llfn: Self::Function) {}

    fn apply_target_cpu_attr(&self, _llfn: Self::Function) {}

    fn declare_c_main(&self, fn_type: Self::FunctionSignature) -> Option<Self::Function> {
        let name = self.tcx.sess.target.entry_name.as_ref();
        let mut st = self.state.borrow_mut();
        if st.func_by_name.contains_key(name) {
            return None;
        }
        let mut sig_def = st.fn_sigs[fn_type.0 as usize].clone();
        sig_def.ir_sig.calling_conv = self.target.default_c_call_conv();
        let ir_sig = sig_def.ir_sig.clone();
        let sig_id = st.intern_fn_sig(sig_def);
        let mut meta = FunctionMeta::new(self.target.features);
        meta.opt_level = opt_level_from_rustc(self.tcx.sess.opts.optimize);
        meta.calling_conv = ir_sig.calling_conv;
        meta.linkage = Linkage::External;
        meta.visibility = Visibility::Default;
        let fid = st.module.define_function(name, ir_sig, Some(meta));
        st.func_by_name.insert(name.to_owned(), fid);
        st.func_sig_map.insert(fid, sig_id);
        Some(fid)
    }

    fn intrinsic_call_expects_place_always(&self, _name: rustc_span::Symbol) -> bool {
        false
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn hoist_in_entry_fn(
    f: &mut wz_ir::Function,
    entry_jmp: InstId,
    op: Opcode,
    flags: InstFlags,
    ty: TypeId,
    val_flags: ValueFlags,
    words: &[u32],
    aux: u16,
) -> ValueId {
    let inst_id = InstId::from_usize(f.insts.len());
    let val_id = f.alloc_value(inst_id.raw(), ty, val_flags);
    let (ops_start, ops_len) = f.push_operands(words);
    let actual = f.insert_inst_before(
        entry_jmp,
        Inst {
            op,
            flags,
            result: val_id,
            ops_start,
            ops_len,
            aux,
        },
    );
    debug_assert_eq!(actual, inst_id);
    val_id
}

#[inline]
fn hoist_const_data_fn(
    f: &mut wz_ir::Function,
    entry_jmp: InstId,
    op: Opcode,
    ty: TypeId,
    data: ConstData,
) -> ValueId {
    let const_idx = f.aux_consts.len() as u32;
    f.aux_consts.push(data);
    let inst_id = InstId::from_usize(f.insts.len());
    let val_id = f.alloc_value(inst_id.raw(), ty, ValueFlags::CONST);
    let actual = f.insert_inst_before(
        entry_jmp,
        Inst {
            op,
            flags: InstFlags::NONE,
            result: val_id,
            ops_start: const_idx,
            ops_len: 0,
            aux: 0,
        },
    );
    debug_assert_eq!(actual, inst_id);
    val_id
}

pub(crate) use crate::rustc_compat::is_cold_or_panic_symbol;

#[inline]
pub fn align_up(val: u64, align: u64) -> u64 {
    if align <= 1 {
        return val;
    }
    let rem = val % align;
    if rem == 0 {
        val
    } else {
        val.saturating_add(align - rem)
    }
}

fn sanitize_symbol(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::zero_init_stack_slots_for_env;
    use std::ffi::OsStr;

    #[test]
    fn zero_init_stack_slots_ignores_dump_dir_and_honors_explicit_flags() {
        assert!(!zero_init_stack_slots_for_env(None, None));
        assert!(!zero_init_stack_slots_for_env(
            Some(OsStr::new("arm64")),
            None
        ));
        assert!(!zero_init_stack_slots_for_env(
            Some(OsStr::new("arm64")),
            Some(OsStr::new("0"))
        ));
        assert!(zero_init_stack_slots_for_env(
            Some(OsStr::new("ir-only")),
            None
        ));
        assert!(zero_init_stack_slots_for_env(
            None,
            Some(OsStr::new("1"))
        ));
        assert!(zero_init_stack_slots_for_env(
            Some(OsStr::new("arm64")),
            Some(OsStr::new("1"))
        ));
    }
}
