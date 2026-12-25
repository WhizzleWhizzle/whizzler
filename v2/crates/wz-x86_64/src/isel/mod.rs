//! Clean-room `wz_ir::Function -> VCode` instruction selector for `wz-x86_64`
//! (`07-wz-x86_64.md` §2–§4, Gates G2–G3 & G5).

mod asm;
pub(crate) mod asm_x86_ext;
mod asm_x86_sys;
mod scalar;
mod simd;

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AbiExt, AsmOperandKind, BlockId, CallData, CallTarget, ConstData, DataId, FCmpPred, FuncId,
    Function, Inst, InstId, Module, Opcode, ParamKind, Signature, TypeId, ValueFlags, ValueId,
    VecWidth as IrVecWidth,
};
use wz_regalloc::{Constraint, Inst as VInst, Operand, PReg, RegClass, RematKind, VReg};
use wz_target::{CpuFeatures, ObjectFormat, Os, X86_64Features};

use crate::CodegenError;
use crate::abi::{AbiKind, ArgLoc, FuncAbiLayout, RetLoc, plan_call_abi, plan_func_abi};
use crate::cfg::MachCfg;
use crate::enc::regs::{Cc, Gpr, GprSize, Scale, SymRef, SymReloc, VecWidth};
use crate::regs::{preg_gpr, vec_reg_of};
use crate::vcode::{
    AluOp, FlagToken, MBlock, MKind, ScalarCvtKind, Switch128Data, SwitchJumpTableData, VAddr,
    VCode, def_any, def_fixed, def_tied, use_any, use_fixed,
};

/// Standard runtime helper names potentially referenced by instruction selection or frame emission.
const RUNTIME_HELPERS: [&str; 21] = [
    "memcpy",
    "memmove",
    "memset",
    "fmodf",
    "fmod",
    "roundf",
    "round",
    "floorf",
    "floor",
    "ceilf",
    "ceil",
    "truncf",
    "trunc",
    "rintf",
    "rint",
    "fmaf",
    "fma",
    "__chkstk",
    "__CxxFrameHandler3",
    "_Unwind_Resume",
    "_tls_index",
];

/// Descriptor for a compiler runtime helper symbol (`memcpy`, `memmove`, `memset`,
/// `fmodf`, `fmod`, `__chkstk`).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct HelperEntry {
    pub sym: SymRef,
    pub name: &'static str,
    pub declared_by_module: bool,
}

/// Module-level symbol table and runtime-helper registry shared across all functions in a module.
#[derive(Clone, Debug)]
pub struct ModuleInfo<'a> {
    pub module: &'a Module,
    pub func_syms: Vec<SymRef>,
    pub data_syms: Vec<SymRef>,
    pub extern_data: Vec<bool>,
    pub pic: bool,
    helpers: Vec<HelperEntry>,
    next_sym: u32,
}

impl<'a> ModuleInfo<'a> {
    /// Constructs a [`ModuleInfo`] table from module symbol assignments and the first unused [`SymRef`] id.
    pub fn new(
        module: &'a Module,
        func_syms: Vec<SymRef>,
        data_syms: Vec<SymRef>,
        extern_data: Vec<bool>,
        first_free_sym: u32,
    ) -> Self {
        let mut next_sym = first_free_sym;
        let mut helpers = Vec::with_capacity(RUNTIME_HELPERS.len());
        for name in RUNTIME_HELPERS {
            if let Some(fid) = module.find_func_by_name(name)
                && let Some(&sym) = func_syms.get(fid.index())
            {
                helpers.push(HelperEntry {
                    sym,
                    name,
                    declared_by_module: true,
                });
            } else if let Some((didx, _)) = module
                .data_objects
                .iter()
                .enumerate()
                .find(|(_, d)| d.name == name)
                && let Some(&sym) = data_syms.get(didx)
            {
                helpers.push(HelperEntry {
                    sym,
                    name,
                    declared_by_module: true,
                });
            } else {
                let sym = SymRef(next_sym);
                next_sym += 1;
                helpers.push(HelperEntry {
                    sym,
                    name,
                    declared_by_module: false,
                });
            }
        }
        Self {
            module,
            func_syms,
            data_syms,
            extern_data,
            pic: true,
            helpers,
            next_sym,
        }
    }

    /// Configures position-independent code mode for TLS & global addressing selection.
    #[inline]
    pub fn with_pic(mut self, pic: bool) -> Self {
        self.pic = pic;
        self
    }

    /// Allocates a fresh backend-internal [`SymRef`] (e.g., for outlined MSVC SEH funclets)
    /// that does not collide with module symbols or runtime helpers.
    #[inline]
    pub fn alloc_sym(&mut self) -> SymRef {
        let sym = SymRef(self.next_sym);
        self.next_sym += 1;
        sym
    }

    /// Returns the next unused backend-internal [`SymRef`] raw id without advancing it.
    #[inline]
    pub(crate) fn peek_next_sym(&self) -> u32 {
        self.next_sym
    }

    /// Advances the backend-internal [`SymRef`] allocator by `count` ids.
    #[inline]
    pub(crate) fn advance_next_sym(&mut self, count: u32) {
        self.next_sym = self.next_sym.saturating_add(count);
    }

    /// Returns all registered runtime helper entries.
    #[inline]
    pub fn helpers(&self) -> &[HelperEntry] {
        &self.helpers
    }

    /// Returns the symbol handle for the Win64 `__chkstk` stack-probing helper.
    #[inline]
    pub fn chkstk_sym(&self) -> SymRef {
        self.helper_sym("__chkstk")
    }

    /// Returns the symbol handle for the Win64 MSVC `__CxxFrameHandler3` SEH personality.
    #[inline]
    pub fn cxx_frame_handler3_sym(&self) -> SymRef {
        self.helper_sym("__CxxFrameHandler3")
    }

    /// Returns the symbol handle for the Itanium `_Unwind_Resume` helper.
    #[inline]
    pub fn unwind_resume_sym(&self) -> SymRef {
        self.helper_sym("_Unwind_Resume")
    }

    /// Returns the symbol handle for the Win64 PE/COFF `_tls_index` module slot.
    #[inline]
    pub fn tls_index_sym(&self) -> SymRef {
        self.helper_sym("_tls_index")
    }

    /// Returns the symbol handle for runtime helper `name`
    /// (`memcpy`, `memmove`, `memset`, `fmodf`, `fmod`, `__chkstk`).
    pub fn helper_sym(&self, name: &'static str) -> SymRef {
        self.helpers
            .iter()
            .find(|h| h.name == name)
            .unwrap_or_else(|| panic!("wz-x86_64: unknown runtime helper `{name}`"))
            .sym
    }

    /// Resolves a module [`FuncId`] to its object [`SymRef`].
    pub(crate) fn func_sym(&self, id: FuncId) -> Result<SymRef, CodegenError> {
        self.func_syms
            .get(id.index())
            .copied()
            .ok_or_else(|| CodegenError::new(format!("wz-x86_64: unknown FuncId {id}")))
    }

    /// Resolves a module [`DataId`] to `(SymRef, is_extern)`.
    pub(crate) fn data_sym(&self, id: DataId) -> Result<(SymRef, bool), CodegenError> {
        let sym = self
            .data_syms
            .get(id.index())
            .copied()
            .ok_or_else(|| CodegenError::new(format!("wz-x86_64: unknown DataId {id}")))?;
        let is_ext = self.extern_data.get(id.index()).copied().unwrap_or(false);
        Ok((sym, is_ext))
    }
}

/// Win64 MSVC SEH lowering mode passed into [`lower_function_with_cfg`].
#[derive(Clone, Debug)]
pub(crate) enum SehLowerMode {
    /// Lowering the root parent function of a Win64 SEH function.
    Parent {
        /// Maps each parent IR block ending in `Invoke` to its MSVC EH state.
        invoke_states: FxHashMap<BlockId, i32>,
    },
    /// Lowering one outlined `?dtor$N` or `?catch$N` funclet.
    Funclet {
        /// Active `CleanupPad` or `CatchPad` token for this funclet.
        pad_val: ValueId,
        /// Parent function's object symbol (target of `CatchRet` RIP-relative `lea`).
        parent_sym: SymRef,
        /// Resolved byte offsets of parent IR blocks inside the emitted parent function.
        parent_block_offsets: FxHashMap<BlockId, u32>,
    },
}

/// Complete lowered virtual-register function ready for `wz-regalloc` and frame/code emission.
#[derive(Clone, Debug)]
pub struct LoweredFunc {
    pub vcode: VCode,
    pub abi: AbiKind,
    pub features: X86_64Features,
    pub has_calls: bool,
    pub max_out_stack: u32,
    pub has_inline_asm: bool,
    pub has_dynamic_alloca: bool,
    pub force_fp: bool,
    pub returns_wide_avx: bool,
    pub func_abi: FuncAbiLayout,
}

/// Virtual-register representation of one `wz-ir` SSA value.
#[derive(Copy, Clone, Debug, Default)]
pub(super) enum ValRep {
    #[default]
    None,
    Single(VReg),
    /// Two registers: `i128` `(lo, hi)` or a 2-element pair `(first, second)`.
    Pair(VReg, VReg),
    /// Pair whose first element is `i128` `(lo, hi)` and second element is a single register.
    Triple(VReg, VReg, VReg),
}

/// Tracks an in-flight `EFLAGS.CF` token from `AddCarry` / `SubBorrow` to eliminate
/// `setc` + `bt` round-trips across multi-limb carry chains (`07-wz-x86_64.md` §3.3).
#[derive(Copy, Clone, Debug)]
pub(super) struct PendingCarry {
    pub pair_val: ValueId,
    pub extracted_cf: Option<ValueId>,
    pub cf_vreg: VReg,
    pub extracted_vreg: Option<VReg>,
    pub token: FlagToken,
    pub materialized: bool,
    pub flags_live: bool,
}

/// Planned phi-join for a shared Itanium `LandingPad` whose unwind predecessors are synthetic
/// critical-edge split blocks.
#[derive(Clone, Debug)]
pub(super) struct SplitLandingPadPhi {
    pub exn_v: VReg,
    pub sel_v: VReg,
    pub pred_pairs: Vec<(VReg, VReg)>,
}

/// Per-function instruction selection state shared across `mod.rs`, `scalar.rs`, and `simd.rs`.
pub(super) struct LowerCtx<'a> {
    pub mi: &'a ModuleInfo<'a>,
    pub func: &'a Function,
    pub cfg: MachCfg,
    pub vcode: VCode,
    pub abi: AbiKind,
    pub features: X86_64Features,
    pub func_abi: FuncAbiLayout,
    pub val_reps: Vec<ValRep>,
    pub total_uses: Vec<u32>,
    /// `true` for `PtrOffset` values whose every use across all reachable blocks is a scalar/vector
    /// `Load`/`Store` address operand, enabling cross-block SIB/disp folding + backend DCE.
    pub mem_only_ptr_offsets: Vec<bool>,
    pub sret_vreg: Option<VReg>,
    pub has_calls: bool,
    pub max_out_stack: u32,
    pub has_inline_asm: bool,
    pub has_dynamic_alloca: bool,
    pub force_fp: bool,
    pub returns_wide_avx: bool,
    /// Active IR block being lowered.
    pub cur_ir_bb: BlockId,
    /// Active machine block being lowered.
    pub cur_mblock: MBlock,
    /// Optional fused branch condition code produced by the instruction immediately preceding `Branch`.
    pub fused_branch_cc: Option<Cc>,
    /// Same-block single-use scalar `ICmp`/`FCmp` results fused directly into a `Select` in `cur_ir_bb`.
    pub fused_select_conds: FxHashSet<ValueId>,
    /// Same-block single-use scalar `Load` results folded directly into an immediately following `ICmp(imm32)`.
    pub folded_cmp_loads: FxHashSet<ValueId>,
    /// Same-block single-use scalar `Load` (`i8`/`i16`/`i32`) results folded directly into `SExt(..., i64)` (`movsx`/`movsxd`).
    pub folded_sext_loads: FxHashSet<ValueId>,
    /// Same-block single-use `Trunc(..., i8|i16|i32)` results folded directly into an immediately following `Store`.
    pub folded_trunc_stores: FxHashSet<ValueId>,
    /// Both single-use results consumed by a memory increment at the store.
    folded_increments: FxHashSet<ValueId>,
    /// Per-block cache of scaled `(index, factor)` (`factor` in `{3, 5, 9}`) LEA results shared across
    /// chained `PtrOffset(PtrOffset(base, Mul(idx, factor << k)), disp)` memory accesses.
    pub scaled_mul_cache: FxHashMap<(ValueId, u8), VReg>,
    /// Active carry/borrow `EFLAGS.CF` state within the current basic block.
    pub pending_carry: Option<PendingCarry>,
    /// Rematerialized-or-already-materialized carry values in the current block.
    pub carry_vreg_ready: FxHashMap<ValueId, VReg>,
    /// Optional Win64 MSVC SEH lowering mode (parent vs outlined funclet).
    pub seh: Option<SehLowerMode>,
    /// Pending `MKind::FixedDefs` operands emitted at the head of a multi-successor `Invoke`'s
    /// normal continuation block (or critical-edge split block).
    pub pending_invoke_defs: FxHashMap<MBlock, Vec<Operand>>,
    /// For shared Itanium `LandingPad` blocks whose unwind predecessors are synthetic
    /// critical-edge split blocks: maps `lpad_m` -> its planned `(exn, sel)` phi join.
    pub split_lpad_phis: FxHashMap<MBlock, SplitLandingPadPhi>,
    /// Multi-output `TypeId::TOKEN` results (e.g., `InlineAsm` with `>= 2` outputs):
    /// maps token `ValueId` -> ordered `(VReg, TypeId)` per output operand.
    pub multi_results: FxHashMap<ValueId, Vec<(VReg, TypeId)>>,
}

/// Lowers one `wz_ir::Function` into an SSA `VCode` ready for `wz-regalloc`.
pub fn lower_function(
    mi: &ModuleInfo<'_>,
    func: &Function,
) -> Result<LoweredFunc, CodegenError> {
    let cfg = MachCfg::build(func).map_err(|e| CodegenError::from(e).in_function(&func.name))?;
    lower_function_with_cfg(mi, func, cfg, None)
}

/// Lowers a `wz_ir::Function` (or a Win64 SEH parent / outlined funclet subgraph) using a
/// prebuilt [`MachCfg`] and optional [`SehLowerMode`].
pub(crate) fn lower_function_with_cfg(
    mi: &ModuleInfo<'_>,
    func: &Function,
    cfg: MachCfg,
    seh: Option<SehLowerMode>,
) -> Result<LoweredFunc, CodegenError> {
    let features = match func.meta.target_features {
        CpuFeatures::X86_64(f) => f,
        CpuFeatures::AArch64(_) => {
            return Err(CodegenError::new(
                "wz-x86_64: cannot lower function with AArch64 target features".to_owned(),
            )
            .in_function(&func.name));
        }
    };

    let func_abi = plan_func_abi(&mi.module.target, &func.sig)
        .map_err(|e| CodegenError::from(e).in_function(&func.name))?;
    let abi = func_abi.abi;
    let is_seh_funclet = matches!(seh, Some(SehLowerMode::Funclet { .. }));
    let returns_wide_avx = if is_seh_funclet {
        false
    } else {
        match &func_abi.ret {
            RetLoc::Regs(regs) => regs
                .iter()
                .any(|&p| matches!(vec_reg_of(p), Some((_, VecWidth::V256 | VecWidth::V512)))),
            RetLoc::Void | RetLoc::Indirect { .. } => false,
        }
    };

    let mut vcode = VCode::new();
    let total_uses = count_value_uses(func, &cfg);
    let mem_only_ptr_offsets = compute_mem_only_ptr_offsets(func, &cfg);
    let val_reps = allocate_value_reps(func, &cfg, features, &mut vcode, !is_seh_funclet, &total_uses)
        .map_err(|e| e.in_function(&func.name))?;

    let sret_vreg = if is_seh_funclet {
        None
    } else {
        match func_abi.ret {
            RetLoc::Indirect {
                sret_param_index, ..
            } => {
                let pid = func.params[sret_param_index];
                match val_reps[pid.index()] {
                    ValRep::Single(v) => Some(v),
                    _ => None,
                }
            }
            _ => None,
        }
    };

    let force_fp = seh.is_some();
    let mut ctx = LowerCtx {
        mi,
        func,
        cfg,
        vcode,
        abi,
        features,
        func_abi,
        val_reps,
        total_uses,
        mem_only_ptr_offsets,
        sret_vreg,
        has_calls: false,
        max_out_stack: 0,
        has_inline_asm: false,
        has_dynamic_alloca: false,
        force_fp,
        returns_wide_avx,
        cur_ir_bb: BlockId::INVALID,
        cur_mblock: 0,
        fused_branch_cc: None,
        fused_select_conds: FxHashSet::default(),
        folded_cmp_loads: FxHashSet::default(),
        folded_sext_loads: FxHashSet::default(),
        folded_trunc_stores: FxHashSet::default(),
        folded_increments: FxHashSet::default(),
        scaled_mul_cache: FxHashMap::default(),
        pending_carry: None,
        carry_vreg_ready: FxHashMap::default(),
        seh,
        pending_invoke_defs: FxHashMap::default(),
        split_lpad_phis: FxHashMap::default(),
        multi_results: FxHashMap::default(),
    };

    ctx.plan_split_landing_pads()
        .map_err(|e| e.in_function(&func.name))?;
    ctx.lower_all_blocks()
        .map_err(|e| e.in_function(&func.name))?;
    ctx.vcode.finalize_preds();
    ctx.vcode.eliminate_dead_insts(&func.slots);

    Ok(LoweredFunc {
        vcode: ctx.vcode,
        abi: ctx.abi,
        features: ctx.features,
        has_calls: ctx.has_calls,
        max_out_stack: ctx.max_out_stack,
        has_inline_asm: ctx.has_inline_asm,
        has_dynamic_alloca: ctx.has_dynamic_alloca,
        force_fp: ctx.force_fp,
        returns_wide_avx: ctx.returns_wide_avx,
        func_abi: ctx.func_abi,
    })
}

/// Pre-allocates virtual register representations for every live `ValueId` in `func.values`
/// (parameters and values defined or used in reachable blocks of `cfg`). Dead/unlinked
/// `ValueMeta` entries left behind by `wz-opt` or unreachable blocks receive `ValRep::None`.
fn allocate_value_reps(
    func: &Function,
    cfg: &MachCfg,
    features: X86_64Features,
    vcode: &mut VCode,
    include_params: bool,
    total_uses: &[u32],
) -> Result<Vec<ValRep>, CodegenError> {
    let mut live = vec![false; func.values.len()];
    if include_params {
        for &pid in &func.params {
            if pid.is_valid() && pid.index() < live.len() {
                live[pid.index()] = true;
            }
        }
    }
    for blk in &cfg.blocks {
        let Some(ir_bb) = blk.ir else { continue };
        for iid in func.block_insts(ir_bb) {
            let inst = &func.insts[iid.index()];
            if inst.result.is_valid() && inst.result.index() < live.len() {
                live[inst.result.index()] = true;
            }
        }
    }
    for (idx, &uses) in total_uses.iter().enumerate() {
        if uses > 0 && idx < live.len() {
            live[idx] = true;
        }
    }
    let mut reps = Vec::with_capacity(func.values.len());
    for (idx, vm) in func.values.iter().enumerate() {
        if live[idx] {
            reps.push(alloc_type_rep(vm.ty, features, vcode)?);
        } else {
            reps.push(ValRep::None);
        }
    }
    Ok(reps)
}

fn alloc_type_rep(
    ty: TypeId,
    features: X86_64Features,
    vcode: &mut VCode,
) -> Result<ValRep, CodegenError> {
    if ty.is_void() || ty.is_token() {
        return Ok(ValRep::None);
    }
    if ty == TypeId::I128 {
        let lo = vcode.new_vreg(RegClass::Gpr64);
        let hi = vcode.new_vreg(RegClass::Gpr64);
        return Ok(ValRep::Pair(lo, hi));
    }
    if let Some((a, b)) = ty.pair_elements() {
        if a == TypeId::I128 {
            let lo = vcode.new_vreg(RegClass::Gpr64);
            let hi = vcode.new_vreg(RegClass::Gpr64);
            let v2 = vcode.new_vreg(single_reg_class(b, features)?);
            return Ok(ValRep::Triple(lo, hi, v2));
        }
        let v0 = vcode.new_vreg(single_reg_class(a, features)?);
        let v1 = vcode.new_vreg(single_reg_class(b, features)?);
        return Ok(ValRep::Pair(v0, v1));
    }
    let class = single_reg_class(ty, features)?;
    Ok(ValRep::Single(vcode.new_vreg(class)))
}

pub(super) fn single_reg_class(
    ty: TypeId,
    features: X86_64Features,
) -> Result<RegClass, CodegenError> {
    match ty {
        TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::PTR => {
            Ok(RegClass::Gpr64)
        }
        TypeId::F32 | TypeId::F64 => Ok(RegClass::Vec128),
        TypeId::F16 => Err(CodegenError::unsupported("scalar f16")),
        TypeId::F128 => Err(CodegenError::unsupported("scalar f128")),
        other => {
            if let Some((w, _, _)) = other.vec_info() {
                match w {
                    IrVecWidth::V128 => Ok(RegClass::Vec128),
                    IrVecWidth::V256 => {
                        if features.supports_avx() {
                            Ok(RegClass::Vec256)
                        } else {
                            Err(CodegenError::unsupported("V256 vector without AVX"))
                        }
                    }
                    IrVecWidth::V512 => {
                        if features.supports_avx512() {
                            Ok(RegClass::Vec512)
                        } else {
                            Err(CodegenError::unsupported("V512 vector without AVX-512F"))
                        }
                    }
                }
            } else {
                Err(CodegenError::unsupported(&format!("IR type {other}")))
            }
        }
    }
}

/// Counts total SSA uses of each `ValueId` across all reachable blocks (for carry-chain & branch fusion).
fn count_value_uses(func: &Function, cfg: &MachCfg) -> Vec<u32> {
    let mut uses = vec![0u32; func.values.len()];
    let mut bump = |raw: u32| {
        if let Some(slot) = uses.get_mut(raw as usize) {
            *slot = slot.saturating_add(1);
        }
    };
    for blk in &cfg.blocks {
        let Some(ir_bb) = blk.ir else { continue };
        for iid in func.block_insts(ir_bb) {
            let inst = &func.insts[iid.index()];
            let ops = func.inst_raw_operands(inst);
            match inst.op {
                Opcode::ConstInt
                | Opcode::ConstFloat
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::ConstVec
                | Opcode::Jump
                | Opcode::Unreachable
                | Opcode::Trap
                | Opcode::AddrOfSlot
                | Opcode::AddrOfGlobal
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd
                | Opcode::Fence
                | Opcode::LandingPad
                | Opcode::CatchSwitch
                | Opcode::CatchPad
                | Opcode::CleanupPad => {}
                Opcode::InlineAsm => {
                    if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                        for op in &asm.operands {
                            match op {
                                AsmOperandKind::In { value, .. } => bump(value.raw()),
                                AsmOperandKind::InOut { in_value, .. }
                                | AsmOperandKind::InLateOut { in_value, .. } => {
                                    bump(in_value.raw());
                                }
                                _ => {}
                            }
                        }
                    }
                }
                Opcode::Phi => {
                    for &(_, v) in &func.phi_incomings(inst) {
                        bump(v.raw());
                    }
                }
                Opcode::Branch | Opcode::Switch => {
                    if let Some(&v) = ops.first() {
                        bump(v);
                    }
                }
                Opcode::Load | Opcode::AtomicLoad => {
                    if let Some(&v) = ops.first() {
                        bump(v);
                    }
                }
                Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
                    if let Some(&p) = ops.first() {
                        bump(p);
                    }
                    if let Some(&v) = ops.get(1) {
                        bump(v);
                    }
                }
                Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicCmpXchg
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore => {
                    for &w in ops.iter().take(3) {
                        bump(w);
                    }
                }
                Opcode::Invoke => {
                    for &w in ops.iter().skip(2) {
                        bump(w);
                    }
                }
                Opcode::CatchRet | Opcode::CleanupRet => {
                    if let Some(&w) = ops.first() {
                        bump(w);
                    }
                }
                _ => {
                    for &w in ops {
                        bump(w);
                    }
                }
            }
        }
    }
    uses
}

/// Identifies `PtrOffset` values whose every use across all reachable blocks is a `Load` or
/// `Store` address operand, so cross-block `lower_addr` folding lets backend DCE eliminate the
/// original `PtrOffset` and any single-use index shift/multiply.
fn compute_mem_only_ptr_offsets(func: &Function, cfg: &MachCfg) -> Vec<bool> {
    let mut mem_only = vec![false; func.values.len()];
    let mut has_mem_use = vec![false; func.values.len()];
    for blk in &cfg.blocks {
        let Some(ir_bb) = blk.ir else { continue };
        for iid in func.block_insts(ir_bb) {
            let inst = &func.insts[iid.index()];
            if inst.op == Opcode::PtrOffset && inst.result.is_valid() {
                let ops = func.inst_raw_operands(inst);
                if ops.len() >= 2 {
                    let off_v = ValueId::new(ops[1]);
                    if func.value_type(off_v) == Some(TypeId::I64) {
                        mem_only[inst.result.index()] = true;
                    }
                }
            }
        }
    }
    let mut forbid = |raw: u32| {
        if let Some(slot) = mem_only.get_mut(raw as usize) {
            *slot = false;
        }
    };
    for blk in &cfg.blocks {
        let Some(ir_bb) = blk.ir else { continue };
        for iid in func.block_insts(ir_bb) {
            let inst = &func.insts[iid.index()];
            let ops = func.inst_raw_operands(inst);
            match inst.op {
                Opcode::ConstInt
                | Opcode::ConstFloat
                | Opcode::ConstZero
                | Opcode::ConstUndef
                | Opcode::ConstPoison
                | Opcode::ConstVec
                | Opcode::Jump
                | Opcode::Unreachable
                | Opcode::Trap
                | Opcode::AddrOfSlot
                | Opcode::AddrOfGlobal
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd
                | Opcode::Fence
                | Opcode::LandingPad
                | Opcode::CatchSwitch
                | Opcode::CatchPad
                | Opcode::CleanupPad => {}
                Opcode::Load => {
                    if let Some(&p) = ops.first()
                        && let Some(slot) = has_mem_use.get_mut(p as usize)
                    {
                        *slot = true;
                    }
                }
                Opcode::Store => {
                    if let Some(&p) = ops.first()
                        && let Some(slot) = has_mem_use.get_mut(p as usize)
                    {
                        *slot = true;
                    }
                    if let Some(&v) = ops.get(1) {
                        forbid(v);
                    }
                }
                Opcode::Phi => {
                    for &(_, v) in &func.phi_incomings(inst) {
                        forbid(v.raw());
                    }
                }
                Opcode::InlineAsm => {
                    if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                        for op in &asm.operands {
                            match op {
                                AsmOperandKind::In { value, .. } => forbid(value.raw()),
                                AsmOperandKind::InOut { in_value, .. }
                                | AsmOperandKind::InLateOut { in_value, .. } => {
                                    forbid(in_value.raw());
                                }
                                _ => {}
                            }
                        }
                    }
                }
                Opcode::Branch | Opcode::Switch => {
                    if let Some(&v) = ops.first() {
                        forbid(v);
                    }
                }
                Opcode::Invoke => {
                    for &w in ops.iter().skip(2) {
                        forbid(w);
                    }
                }
                Opcode::CatchRet | Opcode::CleanupRet => {
                    if let Some(&w) = ops.first() {
                        forbid(w);
                    }
                }
                _ => {
                    for &w in ops {
                        forbid(w);
                    }
                }
            }
        }
    }
    for (m, u) in mem_only.iter_mut().zip(has_mem_use.iter()) {
        *m = *m && *u;
    }
    mem_only
}

impl<'a> LowerCtx<'a> {
    /// Pre-plans Itanium `LandingPad` blocks whose unwind predecessors are synthesized
    /// critical-edge split blocks: captures live-in `(rax, rdx)` via `EarlyClobber`
    /// `FixedDefs` at the head of each split block and joins them into the `LandingPad`'s
    /// `(exn_v, sel_v)` pair via block phis on `lpad_m` so split-block `EdgeOut` moves
    /// never clobber the unwinder's exception pointer or selector.
    fn plan_split_landing_pads(&mut self) -> Result<(), CodegenError> {
        if self.seh.is_some()
            || !matches!(
                self.mi.module.target.object_format(),
                ObjectFormat::Elf | ObjectFormat::MachO
            )
        {
            return Ok(());
        }
        let num_blocks = self.cfg.num_blocks();
        for lpad_m in 0..num_blocks as MBlock {
            let Some(lpad_ir) = self.cfg.blocks[lpad_m as usize].ir else {
                continue;
            };
            let mut lp_inst = None;
            for iid in self.func.block_insts(lpad_ir) {
                let inst = self.func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    continue;
                }
                if inst.op == Opcode::LandingPad {
                    lp_inst = Some(inst);
                }
                break;
            }
            let Some(lp_inst) = lp_inst else {
                continue;
            };
            let preds = self.cfg.blocks[lpad_m as usize].preds.clone();
            let has_split_pred = preds
                .iter()
                .any(|&pm| self.cfg.blocks[pm as usize].ir.is_none());
            if !has_split_pred {
                continue;
            }
            if preds
                .iter()
                .any(|&pm| self.cfg.blocks[pm as usize].ir.is_some())
            {
                return Err(CodegenError::new(format!(
                    "wz-x86_64: LandingPad block {lpad_ir} mixes split and direct predecessors"
                )));
            }
            let (exn_v, sel_v) = self.val_pair(lp_inst.result)?;
            let mut pred_pairs = Vec::with_capacity(preds.len());
            for &pm in &preds {
                let exn_tmp = self.vcode.new_vreg(RegClass::Gpr64);
                let sel_tmp = self.vcode.new_vreg(RegClass::Gpr64);
                self.pending_invoke_defs.entry(pm).or_default().extend([
                    Operand::EarlyClobber(exn_tmp, Constraint::Fixed(preg_gpr(Gpr::Rax))),
                    Operand::EarlyClobber(sel_tmp, Constraint::Fixed(preg_gpr(Gpr::Rdx))),
                ]);
                pred_pairs.push((exn_tmp, sel_tmp));
            }
            self.split_lpad_phis.insert(
                lpad_m,
                SplitLandingPadPhi {
                    exn_v,
                    sel_v,
                    pred_pairs,
                },
            );
        }
        Ok(())
    }

    fn lower_all_blocks(&mut self) -> Result<(), CodegenError> {
        let num_blocks = self.cfg.num_blocks();
        for mb in 0..num_blocks as MBlock {
            let loop_depth = self.cfg.blocks[mb as usize].loop_depth;
            let started = self.vcode.begin_block(loop_depth);
            self.vcode.blocks[started as usize].cold = self.cfg.blocks[mb as usize].cold;
            debug_assert_eq!(started, mb);
            self.cur_mblock = mb;
            self.fused_branch_cc = None;
            self.fused_select_conds.clear();
            self.folded_cmp_loads.clear();
            self.folded_sext_loads.clear();
            self.folded_trunc_stores.clear();
            self.folded_increments.clear();
            self.scaled_mul_cache.clear();
            self.pending_carry = None;
            self.carry_vreg_ready.clear();

            if let Some(ir_bb) = self.cfg.blocks[mb as usize].ir {
                self.cur_ir_bb = ir_bb;
                if mb == 0 {
                    if !matches!(self.seh, Some(SehLowerMode::Funclet { .. })) {
                        self.lower_entry_params()?;
                    }
                } else {
                    self.lower_block_phis(mb, ir_bb)?;
                }
                if let Some(defs) = self.pending_invoke_defs.remove(&mb)
                    && !defs.is_empty()
                {
                    self.vcode.set_cur_ir_inst(None);
                    self.vcode.push_inst(MKind::FixedDefs, &defs);
                }
                let mut inst_ids: Vec<InstId> = self.func.block_insts(ir_bb).collect();
                // Locally hoist non-volatile `Load` instructions (and their pure in-block address
                // computations) above earlier pure register-only arithmetic that shares an operand
                // (e.g. `VecDeque::pop_front` computing `wrap_add(head, 1)` before `load(buf[head])`).
                // This terminates the old value's live range before the update so regalloc can
                // update in place without a copy, while also starting the memory load earlier.
                self.hoist_early_pure_loads(&mut inst_ids);
                for &iid in &inst_ids {
                    let inst = self.func.insts[iid.index()];
                    if inst.op == Opcode::Select
                        && let Some(cond_v) = self.can_fuse_select_cond(inst)
                    {
                        self.fused_select_conds.insert(cond_v);
                    } else if inst.op == Opcode::VecSelect
                        && let Some((mask_v, ..)) = simd::match_vec_minmax(self, inst)
                    {
                        self.fused_select_conds.insert(mask_v);
                    }
                }
                let term_idx = inst_ids.len().saturating_sub(1);
                let fused_branch_cond_pos = self.find_fusible_branch_cmp(&inst_ids, term_idx);
                // Sink pure live-out `Add/Sub(v, imm32)` increments past later same-block uses of `v`
                // (when the block ends in an unconditional `Jump`) so `v` dies before the increment
                // and `wz-regalloc` can coalesce `new_v` directly into `v`'s register.
                let mut deferred_pure_inc: Vec<usize> = Vec::new();
                if fused_branch_cond_pos.is_none()
                    && !inst_ids.is_empty()
                    && self.func.insts[inst_ids[term_idx].index()].op == Opcode::Jump
                {
                    let mut last_use_pos: FxHashMap<ValueId, usize> = FxHashMap::default();
                    for (pos, &iid) in inst_ids.iter().enumerate() {
                        let inst = self.func.insts[iid.index()];
                        if inst.op == Opcode::Phi {
                            continue;
                        }
                        match inst.op {
                            Opcode::ConstInt
                            | Opcode::ConstFloat
                            | Opcode::ConstZero
                            | Opcode::ConstUndef
                            | Opcode::ConstPoison
                            | Opcode::ConstVec
                            | Opcode::Jump
                            | Opcode::Unreachable
                            | Opcode::Trap
                            | Opcode::AddrOfSlot
                            | Opcode::AddrOfGlobal
                            | Opcode::LifetimeStart
                            | Opcode::LifetimeEnd
                            | Opcode::Fence
                            | Opcode::LandingPad
                            | Opcode::CatchSwitch
                            | Opcode::CatchPad
                            | Opcode::CleanupPad => {}
                            Opcode::InlineAsm => {
                                if let Some(asm) = self.func.aux_asm.get(inst.aux as usize) {
                                    for op in &asm.operands {
                                        match op {
                                            AsmOperandKind::In { value, .. } => {
                                                last_use_pos.insert(*value, pos);
                                            }
                                            AsmOperandKind::InOut { in_value, .. }
                                            | AsmOperandKind::InLateOut { in_value, .. } => {
                                                last_use_pos.insert(*in_value, pos);
                                            }
                                            _ => {}
                                        }
                                    }
                                }
                            }
                            _ => {
                                for &w in self.func.inst_raw_operands(&inst) {
                                    last_use_pos.insert(ValueId::new(w), pos);
                                }
                            }
                        }
                    }
                    for (pos, &iid) in inst_ids.iter().enumerate().take(term_idx) {
                        let inst = self.func.insts[iid.index()];
                        if matches!(inst.op, Opcode::Add | Opcode::Sub)
                            && inst.result.is_valid()
                            && self.result_ty(inst) == TypeId::I64
                            && !last_use_pos.contains_key(&inst.result)
                        {
                            let ops = self.func.inst_raw_operands(&inst);
                            if ops.len() >= 2 {
                                let lhs = ValueId::new(ops[0]);
                                let rhs = ValueId::new(ops[1]);
                                let is_imm = self.const_imm32(rhs, TypeId::I64).is_some()
                                    || (inst.op == Opcode::Add
                                        && self.const_imm32(lhs, TypeId::I64).is_some());
                                let src = if self.const_imm32(rhs, TypeId::I64).is_some() {
                                    lhs
                                } else {
                                    rhs
                                };
                                if is_imm
                                    && last_use_pos.get(&src).copied().unwrap_or(0) > pos
                                {
                                    deferred_pure_inc.push(pos);
                                }
                            }
                        }
                    }
                }
                let is_pure_const_op = |op: Opcode| {
                    matches!(
                        op,
                        Opcode::ConstInt
                            | Opcode::ConstZero
                            | Opcode::ConstUndef
                            | Opcode::ConstPoison
                    )
                };
                for pos in 0..term_idx {
                    let inst = self.func.insts[inst_ids[pos].index()];
                    if !inst.result.is_valid()
                        || self.total_uses.get(inst.result.index()).copied().unwrap_or(0) != 1
                    {
                        continue;
                    }
                    // Find the next non-const instruction in the same block.
                    let mut next_pos = pos + 1;
                    while next_pos < term_idx
                        && is_pure_const_op(self.func.insts[inst_ids[next_pos].index()].op)
                    {
                        next_pos += 1;
                    }
                    if next_pos >= term_idx {
                        continue;
                    }
                    let next_inst = self.func.insts[inst_ids[next_pos].index()];
                    if inst.op == Opcode::Load && !inst.flags.contains(wz_ir::InstFlags::VOLATILE) {
                        let ty = self.result_ty(inst);
                        // Keep the memory operations adjacent. Only constants may
                        // separate the load and add, and neither value can escape.
                        if next_inst.op == Opcode::Add
                            && next_inst.flags == wz_ir::InstFlags::NONE
                            && matches!(ty, TypeId::I32 | TypeId::I64)
                            && self.total_uses[next_inst.result.index()] == 1
                            && next_pos + 1 < term_idx
                        {
                            let add = self.func.inst_raw_operands(&next_inst);
                            let store = self.func.insts[inst_ids[next_pos + 1].index()];
                            if store.op == Opcode::Store
                                && !store.flags.contains(wz_ir::InstFlags::VOLATILE)
                                && ((add[0] == inst.result.raw()
                                    && self.const_int_val(ValueId::new(add[1])) == Some(1))
                                    || (add[1] == inst.result.raw()
                                        && self.const_int_val(ValueId::new(add[0])) == Some(1)))
                                && self.func.inst_raw_operands(&store)[..2]
                                    == [self.func.inst_raw_operands(&inst)[0], next_inst.result.raw()]
                            {
                                self.folded_increments.insert(inst.result);
                                self.folded_increments.insert(next_inst.result);
                            }
                        } else if next_inst.op == Opcode::ICmp
                            && !self.fused_select_conds.contains(&next_inst.result)
                        {
                            // If `ICmp` is fused with the terminator, ensure no non-const inst sits
                            // between `ICmp` and the terminator so the folded load cannot cross a store.
                            let safe_defer = Some(next_pos) != fused_branch_cond_pos
                                || ((next_pos + 1)..term_idx).all(|k| {
                                    is_pure_const_op(self.func.insts[inst_ids[k].index()].op)
                                });
                            let cops = self.func.inst_raw_operands(&next_inst);
                            if safe_defer
                                && matches!(
                                    ty,
                                    TypeId::I8
                                        | TypeId::I16
                                        | TypeId::I32
                                        | TypeId::I64
                                        | TypeId::PTR
                                )
                                && cops.len() >= 2
                                && ValueId::new(cops[0]) == inst.result
                                && self.const_imm32(ValueId::new(cops[1]), ty).is_some()
                            {
                                self.folded_cmp_loads.insert(inst.result);
                            }
                        } else if next_inst.op == Opcode::SExt
                            && matches!(ty, TypeId::I8 | TypeId::I16 | TypeId::I32)
                            && self.result_ty(next_inst) == TypeId::I64
                        {
                            let sops = self.func.inst_raw_operands(&next_inst);
                            if !sops.is_empty() && ValueId::new(sops[0]) == inst.result {
                                self.folded_sext_loads.insert(inst.result);
                            }
                        }
                    } else if inst.op == Opcode::Trunc && next_inst.op == Opcode::Store {
                        let dst_ty = self.result_ty(inst);
                        let tops = self.func.inst_raw_operands(&inst);
                        let sops = self.func.inst_raw_operands(&next_inst);
                        if matches!(dst_ty, TypeId::I8 | TypeId::I16 | TypeId::I32)
                            && !tops.is_empty()
                            && matches!(
                                self.val_ty(ValueId::new(tops[0])),
                                TypeId::I16 | TypeId::I32 | TypeId::I64
                            )
                            && sops.len() >= 2
                            && ValueId::new(sops[1]) == inst.result
                            && ValueId::new(sops[0]) != inst.result
                        {
                            self.folded_trunc_stores.insert(inst.result);
                        }
                    }
                }
                for (pos, iid) in inst_ids.iter().copied().enumerate() {
                    let inst = self.func.insts[iid.index()];
                    if inst.op == Opcode::Phi {
                        continue;
                    }
                    if deferred_pure_inc.contains(&pos) {
                        continue;
                    }
                    if inst.result.is_valid()
                        && (self.fused_select_conds.contains(&inst.result)
                            || self.folded_cmp_loads.contains(&inst.result)
                            || self.folded_sext_loads.contains(&inst.result)
                            || self.folded_trunc_stores.contains(&inst.result)
                            || self.folded_increments.contains(&inst.result))
                    {
                        continue;
                    }
                    if Some(pos) == fused_branch_cond_pos {
                        continue;
                    }
                    if pos == term_idx {
                        for &dpos in &deferred_pure_inc {
                            let d_iid = inst_ids[dpos];
                            let d_inst = self.func.insts[d_iid.index()];
                            self.vcode.set_cur_ir_inst(Some(d_iid.raw()));
                            self.lower_inst(d_inst)?;
                        }
                        if let Some(cpos) = fused_branch_cond_pos {
                            let c_iid = inst_ids[cpos];
                            let c_inst = self.func.insts[c_iid.index()];
                            self.vcode.set_cur_ir_inst(Some(c_iid.raw()));
                            let _ = self.try_lower_fused_branch_cmp(c_inst, inst_ids[term_idx])?;
                        }
                    }
                    self.vcode.set_cur_ir_inst(Some(iid.raw()));
                    self.lower_inst(inst)?;
                }
                self.vcode.set_cur_ir_inst(None);
                let succs = self.cfg.blocks[mb as usize].succs.clone();
                self.vcode.end_block(mb, &succs);
            } else {
                self.vcode.set_cur_ir_inst(None);
                // Synthesized critical-edge split block: emit any pending invoke return defs,
                // then a single unconditional jump.
                if let Some(defs) = self.pending_invoke_defs.remove(&mb)
                    && !defs.is_empty()
                {
                    self.vcode.push_inst(MKind::FixedDefs, &defs);
                }
                let target = self.cfg.blocks[mb as usize].succs[0];
                self.vcode.push_inst(MKind::Jmp { target }, &[]);
                self.vcode.end_block(mb, &[target]);
            }
        }
        Ok(())
    }

    fn lower_entry_params(&mut self) -> Result<(), CodegenError> {
        let mut fixed_defs = Vec::new();
        let mut stack_loads: Vec<(VReg, TypeId, i32, bool)> = Vec::new();
        let mut win64_reg_byvals: Vec<(VReg, VReg, u32, i32)> = Vec::new();

        for (i, slot) in self.func_abi.params.clone().iter().enumerate() {
            let pid = self.func.params[i];
            let pty = self.func.sig.params[i];
            let rep = self.val_reps[pid.index()];
            let vregs: Vec<(VReg, TypeId)> = match rep {
                ValRep::None => Vec::new(),
                ValRep::Single(v) => vec![(v, pty)],
                ValRep::Pair(v0, v1) => {
                    if pty == TypeId::I128 {
                        vec![(v0, TypeId::I64), (v1, TypeId::I64)]
                    } else if let Some((t0, t1)) = pty.pair_elements() {
                        vec![(v0, t0), (v1, t1)]
                    } else {
                        vec![(v0, TypeId::I64), (v1, TypeId::I64)]
                    }
                }
                ValRep::Triple(v0, v1, v2) => {
                    let t1 = pty.pair_elements().map_or(TypeId::I64, |(_, b)| b);
                    vec![(v0, TypeId::I64), (v1, TypeId::I64), (v2, t1)]
                }
            };

            for (&loc, (vreg, part_ty)) in slot.locs.iter().zip(vregs) {
                match loc {
                    ArgLoc::Reg(p) => {
                        if let ParamKind::ByVal { size, .. } = slot.kind {
                            let home_disp = match crate::regs::gpr_of(p) {
                                Some(Gpr::Rcx) => 0,
                                Some(Gpr::Rdx) => 8,
                                Some(Gpr::R8) => 16,
                                Some(Gpr::R9) => 24,
                                _ => {
                                    return Err(CodegenError::unsupported(
                                        "non-Win64-arg-reg small byval parameter",
                                    ));
                                }
                            };
                            let val_tmp = self.vcode.new_vreg(RegClass::Gpr64);
                            fixed_defs.push(def_fixed(val_tmp, p));
                            win64_reg_byvals.push((val_tmp, vreg, size, home_disp));
                        } else {
                            fixed_defs.push(def_fixed(vreg, p));
                        }
                    }
                    ArgLoc::Indirect(p) => {
                        fixed_defs.push(def_fixed(vreg, p));
                    }
                    ArgLoc::Stack(disp) => {
                        let is_byval = matches!(slot.kind, ParamKind::ByVal { .. });
                        stack_loads.push((vreg, part_ty, disp, is_byval));
                    }
                    ArgLoc::IndirectStack(disp) => {
                        stack_loads.push((vreg, TypeId::PTR, disp, false));
                    }
                }
            }
        }

        if !fixed_defs.is_empty() {
            self.vcode.push_inst(MKind::FixedDefs, &fixed_defs);
        }

        for (val_tmp, dst_ptr, size, home_disp) in win64_reg_byvals {
            let store_ty = match size {
                1 => TypeId::I8,
                2 => TypeId::I16,
                4 => TypeId::I32,
                _ => TypeId::I64,
            };
            let addr = VAddr::InArg { disp: home_disp };
            self.emit_store_typed(val_tmp, store_ty, addr, &[])?;
            self.vcode.push_inst(MKind::LeaMem { addr }, &[def_any(dst_ptr)]);
        }

        for (vreg, part_ty, disp, is_byval) in stack_loads {
            let addr = VAddr::InArg { disp };
            if is_byval {
                // SysV64 byval passes the aggregate on the stack; parameter `ptr` is its address.
                self.vcode.push_inst(MKind::LeaMem { addr }, &[def_any(vreg)]);
            } else {
                self.emit_load_typed(vreg, part_ty, addr, &[])?;
            }
        }
        Ok(())
    }

    fn lower_block_phis(&mut self, mb: MBlock, ir_bb: BlockId) -> Result<(), CodegenError> {
        let mut phi_insts = Vec::new();
        for iid in self.func.block_insts(ir_bb) {
            let inst = self.func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                phi_insts.push(inst);
            } else {
                break;
            }
        }
        let split_lpad = self.split_lpad_phis.get(&mb).cloned();
        if phi_insts.is_empty() && split_lpad.is_none() {
            return Ok(());
        }

        let preds = self.cfg.blocks[mb as usize].preds.clone();
        let pred_ir_bbs: Vec<BlockId> = preds
            .iter()
            .map(|&pm| match self.cfg.blocks[pm as usize].ir {
                Some(b) => b,
                None => {
                    let orig = self.cfg.blocks[pm as usize].preds[0];
                    self.cfg.blocks[orig as usize]
                        .ir
                        .expect("split edge predecessor must be an IR block")
                }
            })
            .collect();

        let mut phis = Vec::new();
        let mut phi_inputs: Vec<Vec<VReg>> = vec![Vec::new(); preds.len()];

        for inst in phi_insts {
            let dst_rep = self.val_reps[inst.result.index()];
            let incomings = self.func.phi_incomings(&inst);
            let push_one = |dst_v: VReg,
                            pick: fn(ValRep) -> Result<VReg, CodegenError>,
                            phis: &mut Vec<VReg>,
                            phi_inputs: &mut [Vec<VReg>]|
             -> Result<(), CodegenError> {
                phis.push(dst_v);
                for (k, &pred_ir) in pred_ir_bbs.iter().enumerate() {
                    let (_, in_val) = incomings
                        .iter()
                        .copied()
                        .find(|&(b, _)| b == pred_ir)
                        .ok_or_else(|| {
                            CodegenError::new(format!(
                                "wz-x86_64: phi in {ir_bb} missing incoming for {pred_ir}"
                            ))
                        })?;
                    let in_v = pick(self.val_reps[in_val.index()])?;
                    phi_inputs[k].push(in_v);
                }
                Ok(())
            };

            match dst_rep {
                ValRep::None => {}
                ValRep::Single(v) => {
                    push_one(
                        v,
                        |r| match r {
                            ValRep::Single(x) => Ok(x),
                            _ => Err(CodegenError::new("wz-x86_64: phi rep mismatch".to_owned())),
                        },
                        &mut phis,
                        &mut phi_inputs,
                    )?;
                }
                ValRep::Pair(v0, v1) => {
                    push_one(
                        v0,
                        |r| match r {
                            ValRep::Pair(x, _) => Ok(x),
                            _ => Err(CodegenError::new("wz-x86_64: phi pair lo mismatch".to_owned())),
                        },
                        &mut phis,
                        &mut phi_inputs,
                    )?;
                    push_one(
                        v1,
                        |r| match r {
                            ValRep::Pair(_, y) => Ok(y),
                            _ => Err(CodegenError::new("wz-x86_64: phi pair hi mismatch".to_owned())),
                        },
                        &mut phis,
                        &mut phi_inputs,
                    )?;
                }
                ValRep::Triple(v0, v1, v2) => {
                    push_one(
                        v0,
                        |r| match r {
                            ValRep::Triple(x, _, _) => Ok(x),
                            _ => Err(CodegenError::new("wz-x86_64: phi triple[0] mismatch".to_owned())),
                        },
                        &mut phis,
                        &mut phi_inputs,
                    )?;
                    push_one(
                        v1,
                        |r| match r {
                            ValRep::Triple(_, y, _) => Ok(y),
                            _ => Err(CodegenError::new("wz-x86_64: phi triple[1] mismatch".to_owned())),
                        },
                        &mut phis,
                        &mut phi_inputs,
                    )?;
                    push_one(
                        v2,
                        |r| match r {
                            ValRep::Triple(_, _, z) => Ok(z),
                            _ => Err(CodegenError::new("wz-x86_64: phi triple[2] mismatch".to_owned())),
                        },
                        &mut phis,
                        &mut phi_inputs,
                    )?;
                }
            }
        }

        if let Some(SplitLandingPadPhi {
            exn_v,
            sel_v,
            pred_pairs,
        }) = split_lpad
        {
            phis.push(exn_v);
            phis.push(sel_v);
            for (k, &(exn_tmp, sel_tmp)) in pred_pairs.iter().enumerate() {
                phi_inputs[k].push(exn_tmp);
                phi_inputs[k].push(sel_tmp);
            }
        }

        self.vcode.set_phis(mb, phis, phi_inputs);
        Ok(())
    }

    /// Dispatches one IR instruction to either `simd::lower_simd_inst` or `scalar::lower_scalar_inst`.
    fn lower_inst(&mut self, inst: Inst) -> Result<(), CodegenError> {
        if self.is_simd_inst(inst) {
            simd::lower_simd_inst(self, inst)
        } else {
            scalar::lower_scalar_inst(self, inst)
        }
    }

    fn is_simd_inst(&self, inst: Inst) -> bool {
        match inst.op {
            Opcode::ConstVec
            | Opcode::VecSplat
            | Opcode::VecExtractLane
            | Opcode::VecInsertLane
            | Opcode::VecShuffle
            | Opcode::VecSwizzle
            | Opcode::VecReduceAdd
            | Opcode::VecReduceMin
            | Opcode::VecReduceMax
            | Opcode::VecReduceUMin
            | Opcode::VecReduceUMax
            | Opcode::VecReduceAnd
            | Opcode::VecReduceOr
            | Opcode::VecReduceXor
            | Opcode::VecPopcnt
            | Opcode::VecAddSatS
            | Opcode::VecAddSatU
            | Opcode::VecSubSatS
            | Opcode::VecSubSatU
            | Opcode::VecSDot
            | Opcode::VecUDot
            | Opcode::VecSadZero
            | Opcode::VecMovemask
            | Opcode::VecSelect
            | Opcode::VecMaskedLoad
            | Opcode::VecMaskedStore => true,
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::Neg
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Not
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr
            | Opcode::FAdd
            | Opcode::FSub
            | Opcode::FMul
            | Opcode::FDiv
            | Opcode::FNeg
            | Opcode::FAbs
            | Opcode::FSqrt
            | Opcode::FMin
            | Opcode::FMax
            | Opcode::Fma
            | Opcode::Load => self.result_ty(inst).is_vec(),
            Opcode::ICmp | Opcode::FCmp => {
                let ops = self.func.inst_raw_operands(&inst);
                ops.first()
                    .and_then(|&w| self.func.value_type(ValueId::new(w)))
                    .is_some_and(TypeId::is_vec)
            }
            Opcode::Store => {
                let ops = self.func.inst_raw_operands(&inst);
                ops.get(1)
                    .and_then(|&w| self.func.value_type(ValueId::new(w)))
                    .is_some_and(TypeId::is_vec)
            }
            _ => false,
        }
    }

    /// Locally hoists non-volatile `Load` instructions (together with their pure in-block
    /// address computations) above earlier pure register-only instructions in the same block
    /// whenever doing so passes over an instruction that shares a source operand with the load.
    ///
    /// For example, `VecDeque::pop_front` computes `new_head = wrap_add(head, 1)` before
    /// `u = load(buf[head])`, forcing `head` and `new_head` to interfere across the load.
    /// Hoisting the load above `wrap_add` kills `head` before `new_head` is defined (allowing
    /// in-place register reuse with zero copy) and starts the memory load earlier.
    fn hoist_early_pure_loads(&self, inst_ids: &mut [InstId]) {
        if inst_ids.len() < 3 {
            return;
        }
        let term_idx = inst_ids.len() - 1;
        let first_non_phi = inst_ids
            .iter()
            .position(|&iid| self.func.insts[iid.index()].op != Opcode::Phi)
            .unwrap_or(term_idx);
        if first_non_phi + 1 >= term_idx {
            return;
        }

        let is_pure_non_mem = |op: Opcode| -> bool {
            matches!(
                op,
                Opcode::Add
                    | Opcode::Sub
                    | Opcode::Mul
                    | Opcode::And
                    | Opcode::Or
                    | Opcode::Xor
                    | Opcode::Shl
                    | Opcode::LShr
                    | Opcode::AShr
                    | Opcode::Not
                    | Opcode::Neg
                    | Opcode::ICmp
                    | Opcode::Select
                    | Opcode::ZExt
                    | Opcode::SExt
                    | Opcode::Trunc
                    | Opcode::Bitcast
                    | Opcode::PtrToInt
                    | Opcode::IntToPtr
                    | Opcode::PtrOffset
                    | Opcode::ConstInt
                    | Opcode::ConstFloat
                    | Opcode::ConstZero
                    | Opcode::ConstUndef
                    | Opcode::ConstPoison
                    | Opcode::ConstVec
            )
        };

        let has_value_operands = |op: Opcode| -> bool {
            !matches!(
                op,
                Opcode::ConstInt
                    | Opcode::ConstFloat
                    | Opcode::ConstZero
                    | Opcode::ConstUndef
                    | Opcode::ConstPoison
                    | Opcode::ConstVec
            )
        };

        let mut i = first_non_phi + 1;
        while i < term_idx {
            let load_inst = self.func.insts[inst_ids[i].index()];
            if load_inst.op != Opcode::Load
                || load_inst.flags.contains(wz_ir::InstFlags::VOLATILE)
                || !load_inst.result.is_valid()
            {
                i += 1;
                continue;
            }
            // Keep `Load + ICmp(load, imm32)` adjacent so `CmpMemImm` folding still fires.
            if i + 1 < term_idx {
                let next_inst = self.func.insts[inst_ids[i + 1].index()];
                if next_inst.op == Opcode::ICmp
                    && self
                        .total_uses
                        .get(load_inst.result.index())
                        .copied()
                        .unwrap_or(0)
                        == 1
                {
                    let ty = self.result_ty(load_inst);
                    let cops = self.func.inst_raw_operands(&next_inst);
                    if cops.len() >= 2
                        && ValueId::new(cops[0]) == load_inst.result
                        && self.const_imm32(ValueId::new(cops[1]), ty).is_some()
                    {
                        i += 1;
                        continue;
                    }
                }
            }

            let mut hoist_mask = vec![false; i + 1];
            hoist_mask[i] = true;
            let mut needed_vals: FxHashSet<ValueId> = FxHashSet::default();
            let mut hoisted_defs: FxHashSet<ValueId> = FxHashSet::default();
            hoisted_defs.insert(load_inst.result);
            for &w in self.func.inst_raw_operands(&load_inst) {
                needed_vals.insert(ValueId::new(w));
            }

            let mut barrier = first_non_phi;
            let mut k = i;
            while k > first_non_phi {
                k -= 1;
                let k_inst = self.func.insts[inst_ids[k].index()];
                if k_inst.result.is_valid() && needed_vals.contains(&k_inst.result) {
                    if is_pure_non_mem(k_inst.op) {
                        hoist_mask[k] = true;
                        hoisted_defs.insert(k_inst.result);
                        if has_value_operands(k_inst.op) {
                            for &w in self.func.inst_raw_operands(&k_inst) {
                                needed_vals.insert(ValueId::new(w));
                            }
                        }
                    } else {
                        barrier = k + 1;
                        break;
                    }
                } else if !is_pure_non_mem(k_inst.op) {
                    barrier = k + 1;
                    break;
                }
            }

            let mut shares_operand_with_passed = false;
            for pos in barrier..i {
                if hoist_mask[pos] {
                    continue;
                }
                let p_inst = self.func.insts[inst_ids[pos].index()];
                if has_value_operands(p_inst.op)
                    && self.func.inst_raw_operands(&p_inst).iter().any(|&w| {
                        let v = ValueId::new(w);
                        needed_vals.contains(&v) && !hoisted_defs.contains(&v)
                    })
                {
                    shares_operand_with_passed = true;
                    break;
                }
            }

            if shares_operand_with_passed {
                let mut hoisted = Vec::new();
                let mut rest = Vec::new();
                for pos in barrier..=i {
                    if hoist_mask[pos] {
                        hoisted.push(inst_ids[pos]);
                    } else {
                        rest.push(inst_ids[pos]);
                    }
                }
                for (dst, id) in (barrier..).zip(hoisted.into_iter().chain(rest)) {
                    inst_ids[dst] = id;
                }
            }
            i += 1;
        }
    }

    #[inline]
    pub(super) fn result_ty(&self, inst: Inst) -> TypeId {
        if inst.result.is_invalid() {
            TypeId::VOID
        } else {
            self.func
                .value_type(inst.result)
                .unwrap_or(TypeId::VOID)
        }
    }

    #[inline]
    pub(super) fn val_ty(&self, v: ValueId) -> TypeId {
        self.func.value_type(v).unwrap_or(TypeId::VOID)
    }

    /// Returns the single [`VReg`] for `v`, materializing any pending `FlagToken` carry if `v` is one.
    pub(super) fn val_reg(&mut self, v: ValueId) -> Result<VReg, CodegenError> {
        if let Some(pc) = self.pending_carry
            && (pc.extracted_cf == Some(v) || pc.pair_val == v)
            && !pc.materialized
        {
            self.materialize_pending_carry();
        }
        if let Some(&ready) = self.carry_vreg_ready.get(&v) {
            return Ok(ready);
        }
        match self.val_reps.get(v.index()).copied().unwrap_or_default() {
            ValRep::Single(r) => Ok(r),
            other => Err(CodegenError::new(format!(
                "wz-x86_64: expected single VReg for {v}, got {other:?}"
            ))),
        }
    }

    /// Returns the `(lo, hi)` / `(first, second)` [`VReg`] pair for `v`.
    pub(super) fn val_pair(&mut self, v: ValueId) -> Result<(VReg, VReg), CodegenError> {
        if let Some(pc) = self.pending_carry
            && pc.pair_val == v
            && !pc.materialized
        {
            self.materialize_pending_carry();
        }
        match self.val_reps.get(v.index()).copied().unwrap_or_default() {
            ValRep::Pair(a, b) => Ok((a, b)),
            other => Err(CodegenError::new(format!(
                "wz-x86_64: expected pair VReg for {v}, got {other:?}"
            ))),
        }
    }

    /// Returns the `(lo, hi, flag)` triple for `(i128, T)` pair values.
    pub(super) fn val_triple(&mut self, v: ValueId) -> Result<(VReg, VReg, VReg), CodegenError> {
        if let Some(pc) = self.pending_carry
            && pc.pair_val == v
            && !pc.materialized
        {
            self.materialize_pending_carry();
        }
        match self.val_reps.get(v.index()).copied().unwrap_or_default() {
            ValRep::Triple(a, b, c) => Ok((a, b, c)),
            other => Err(CodegenError::new(format!(
                "wz-x86_64: expected triple VReg for {v}, got {other:?}"
            ))),
        }
    }

    /// Materializes `EFLAGS.CF` into the pending carry's GPR(s) via `MaterializeCarry` (`setc`).
    /// Does NOT clobber `EFLAGS.CF`!
    pub(super) fn materialize_pending_carry(&mut self) {
        let Some(mut pc) = self.pending_carry else {
            return;
        };
        if pc.materialized {
            return;
        }
        debug_assert!(pc.flags_live, "cannot materialize carry after flags clobbered");
        self.vcode.push_inst(
            MKind::MaterializeCarry { token: pc.token },
            &[def_any(pc.cf_vreg)],
        );
        if let (Some(ext_val), Some(ext_vreg)) = (pc.extracted_cf, pc.extracted_vreg) {
            self.vcode
                .push_inst(MKind::Copy, &[use_any(pc.cf_vreg), def_any(ext_vreg)]);
            self.carry_vreg_ready.insert(ext_val, ext_vreg);
        }
        pc.materialized = true;
        self.pending_carry = Some(pc);
    }

    /// Called before any instruction that clobbers `EFLAGS.CF`: if a live unmaterialized carry
    /// still has remaining uses, saves it via `MaterializeCarry`, then marks `flags_live = false`.
    pub(super) fn flush_carry_before_clobber(&mut self) {
        let Some(mut pc) = self.pending_carry else {
            return;
        };
        if !pc.flags_live {
            return;
        }
        let needs_save = if let Some(ext_val) = pc.extracted_cf {
            self.total_uses.get(ext_val.index()).copied().unwrap_or(0) > 0
        } else {
            self.total_uses
                .get(pc.pair_val.index())
                .copied()
                .unwrap_or(0)
                > 0
        };
        if needs_save && !pc.materialized {
            self.materialize_pending_carry();
            pc = self.pending_carry.unwrap();
        }
        pc.flags_live = false;
        self.pending_carry = Some(pc);
    }

    /// Materializes a 64-bit integer constant into a fresh `Gpr64` vreg with remat metadata.
    pub(super) fn materialize_const(&mut self, size: GprSize, imm: u64) -> VReg {
        let dst = self.vcode.new_vreg(RegClass::Gpr64);
        self.materialize_const_into(dst, size, imm);
        dst
    }

    /// Materializes an integer constant directly into `dst`.
    pub(super) fn materialize_const_into(&mut self, dst: VReg, size: GprSize, imm: u64) {
        if imm == 0 {
            // Zeroing via `xor r32, r32` clobbers EFLAGS.
            self.flush_carry_before_clobber();
        }
        self.vcode
            .push_inst(MKind::MovImm { size, imm }, &[def_any(dst)]);
        self.vcode.set_remat(dst, RematKind::ConstInt(imm));
    }

    /// Returns the defining [`Inst`] of `v` if it is a non-param instruction in the same block.
    pub(super) fn same_block_def(&self, v: ValueId) -> Option<Inst> {
        let vm = self.func.value_meta(v)?;
        if vm.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let iid = InstId::new(vm.def);
        let link = self.func.inst_links.get(iid.index())?;
        if link.block == self.cur_ir_bb {
            self.func.insts.get(iid.index()).copied()
        } else {
            None
        }
    }

    /// Returns the integer constant value of `v` if defined by `ConstInt` or `ConstZero`.
    pub(super) fn const_int_val(&self, v: ValueId) -> Option<u128> {
        let vm = self.func.value_meta(v)?;
        if vm.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = self.func.insts.get(vm.def as usize)?;
        match inst.op {
            Opcode::ConstZero => Some(0),
            Opcode::ConstInt => match self.func.aux_consts.get(inst.ops_start as usize)? {
                ConstData::Int(val) => Some(*val),
                _ => None,
            },
            _ => None,
        }
    }

    /// Returns `Some(i32)` if `v` is an integer constant that fits cleanly as a sign-extended `imm32`.
    pub(super) fn const_imm32(&self, v: ValueId, ty: TypeId) -> Option<i32> {
        let raw = self.const_int_val(v)?;
        match ty {
            TypeId::I1 => Some((raw & 1) as i32),
            TypeId::I8 => Some((raw as u8 as i8) as i32),
            TypeId::I16 => Some((raw as u16 as i16) as i32),
            TypeId::I32 => Some(raw as u32 as i32),
            TypeId::I64 | TypeId::PTR => i32::try_from(raw as u64 as i64).ok(),
            _ => None,
        }
    }

    /// Folds `AddrOfSlot` and same-block (or mem-only cross-block) `PtrOffset` addressing modes
    /// into a [`VAddr`].
    pub(super) fn lower_addr(&mut self, ptr: ValueId) -> Result<(VAddr, Vec<Operand>), CodegenError> {
        let same_block = self.same_block_def(ptr);
        if let Some(def) = same_block
            && def.op == Opcode::AddrOfSlot
        {
            let slot = self.func.inst_raw_operands(&def)[0];
            if self
                .func
                .slots
                .get(slot as usize)
                .is_none_or(|s| s.align <= 16)
            {
                return Ok((VAddr::FrameSlot { slot, disp: 0 }, Vec::new()));
            }
        }
        let ptr_def_and_bb = if let Some(def) = same_block {
            if def.op == Opcode::PtrOffset {
                Some((def, self.cur_ir_bb, true))
            } else {
                None
            }
        } else if self
            .mem_only_ptr_offsets
            .get(ptr.index())
            .copied()
            .unwrap_or(false)
        {
            let def_idx = self.func.values[ptr.index()].def;
            if def_idx != u32::MAX {
                let def = self.func.insts[def_idx as usize];
                let def_bb = self.func.inst_links[def_idx as usize].block;
                if def.op == Opcode::PtrOffset {
                    Some((def, def_bb, false))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        if let Some((def, def_bb, is_same_block)) = ptr_def_and_bb {
            let ops = self.func.inst_raw_operands(&def);
            let base = ValueId::new(ops[0]);
            let off = ValueId::new(ops[1]);
            let off_ty = self.val_ty(off);
            if let Some(disp) = self.const_imm32(off, off_ty) {
                if is_same_block
                    && let Some(bdef) = self.same_block_def(base)
                {
                    if bdef.op == Opcode::AddrOfSlot {
                        let slot = self.func.inst_raw_operands(&bdef)[0];
                        if self
                            .func
                            .slots
                            .get(slot as usize)
                            .is_none_or(|s| s.align <= 16)
                        {
                            return Ok((VAddr::FrameSlot { slot, disp }, Vec::new()));
                        }
                    } else if bdef.op == Opcode::PtrOffset {
                        let bops = self.func.inst_raw_operands(&bdef);
                        let inner_base = ValueId::new(bops[0]);
                        let inner_off = ValueId::new(bops[1]);
                        if self.val_ty(inner_off) == TypeId::I64 {
                            if let Some((idx_v, scale)) =
                                self.match_scaled_index_in_block(inner_off, def_bb)
                            {
                                let base_r = self.val_reg(inner_base)?;
                                let idx_r = self.val_reg(idx_v)?;
                                return Ok((
                                    VAddr::BaseIndexDisp {
                                        base_op: 0,
                                        index_op: 1,
                                        scale,
                                        disp,
                                        seg: None,
                                    },
                                    vec![use_any(base_r), use_any(idx_r)],
                                ));
                            }
                            if let Some(mdef) = self.same_block_def(inner_off)
                                && mdef.op == Opcode::Mul
                            {
                                let mops = self.func.inst_raw_operands(&mdef);
                                let mlhs = ValueId::new(mops[0]);
                                let mrhs = ValueId::new(mops[1]);
                                let pair = self
                                    .const_int_val(mrhs)
                                    .map(|c| (mlhs, c))
                                    .or_else(|| self.const_int_val(mlhs).map(|c| (mrhs, c)));
                                if let Some((idx_v, k)) = pair
                                    && k > 0
                                {
                                    let tz = k.trailing_zeros();
                                    let factor = k >> tz;
                                    if matches!(tz, 1..=3)
                                        && let Some((f_u8, f_scale)) = match factor {
                                            3 => Some((3u8, Scale::S2)),
                                            5 => Some((5u8, Scale::S4)),
                                            9 => Some((9u8, Scale::S8)),
                                            _ => None,
                                        }
                                    {
                                        let sib_scale = match tz {
                                            1 => Scale::S2,
                                            2 => Scale::S4,
                                            _ => Scale::S8,
                                        };
                                        let scaled_r = if let Some(&cached) =
                                            self.scaled_mul_cache.get(&(idx_v, f_u8))
                                        {
                                            cached
                                        } else {
                                            let idx_r = self.val_reg(idx_v)?;
                                            let tmp = self.vcode.new_vreg(RegClass::Gpr64);
                                            self.vcode.push_inst(
                                                MKind::LeaMem {
                                                    addr: VAddr::BaseIndexDisp {
                                                        base_op: 1,
                                                        index_op: 2,
                                                        scale: f_scale,
                                                        disp: 0,
                                                        seg: None,
                                                    },
                                                },
                                                &[def_any(tmp), use_any(idx_r), use_any(idx_r)],
                                            );
                                            self.scaled_mul_cache.insert((idx_v, f_u8), tmp);
                                            tmp
                                        };
                                        let base_r = self.val_reg(inner_base)?;
                                        return Ok((
                                            VAddr::BaseIndexDisp {
                                                base_op: 0,
                                                index_op: 1,
                                                scale: sib_scale,
                                                disp,
                                                seg: None,
                                            },
                                            vec![use_any(base_r), use_any(scaled_r)],
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
                let base_r = self.val_reg(base)?;
                return Ok((
                    VAddr::BaseDisp {
                        base_op: 0,
                        disp,
                        seg: None,
                    },
                    vec![use_any(base_r)],
                ));
            }
            if off_ty == TypeId::I64 {
                if let Some((idx_v, scale)) = self.match_scaled_index_in_block(off, def_bb) {
                    let base_r = self.val_reg(base)?;
                    let idx_r = self.val_reg(idx_v)?;
                    return Ok((
                        VAddr::BaseIndexDisp {
                            base_op: 0,
                            index_op: 1,
                            scale,
                            disp: 0,
                            seg: None,
                        },
                        vec![use_any(base_r), use_any(idx_r)],
                    ));
                }
                let base_r = self.val_reg(base)?;
                let idx_r = self.val_reg(off)?;
                return Ok((
                    VAddr::BaseIndexDisp {
                        base_op: 0,
                        index_op: 1,
                        scale: Scale::S1,
                        disp: 0,
                        seg: None,
                    },
                    vec![use_any(base_r), use_any(idx_r)],
                ));
            }
        }
        let base_r = self.val_reg(ptr)?;
        Ok((
            VAddr::BaseDisp {
                base_op: 0,
                disp: 0,
                seg: None,
            },
            vec![use_any(base_r)],
        ))
    }

    pub(super) fn match_scaled_index(&self, off: ValueId) -> Option<(ValueId, Scale)> {
        self.match_scaled_index_in_block(off, self.cur_ir_bb)
    }

    fn match_scaled_index_in_block(&self, off: ValueId, bb: BlockId) -> Option<(ValueId, Scale)> {
        let def_idx = self.func.values.get(off.index())?.def;
        if def_idx == u32::MAX || self.func.inst_links[def_idx as usize].block != bb {
            return None;
        }
        let def = self.func.insts[def_idx as usize];
        let ops = self.func.inst_raw_operands(&def);
        match def.op {
            Opcode::Shl => {
                let lhs = ValueId::new(ops[0]);
                let rhs = ValueId::new(ops[1]);
                let shift = self.const_int_val(rhs)?;
                let scale = match shift {
                    0 => Scale::S1,
                    1 => Scale::S2,
                    2 => Scale::S4,
                    3 => Scale::S8,
                    _ => return None,
                };
                Some((lhs, scale))
            }
            Opcode::Mul => {
                let a = ValueId::new(ops[0]);
                let b = ValueId::new(ops[1]);
                if let Some(c) = self.const_int_val(b)
                    && let Some(sc) = u8::try_from(c).ok().and_then(Scale::from_bytes)
                {
                    return Some((a, sc));
                }
                if let Some(c) = self.const_int_val(a)
                    && let Some(sc) = u8::try_from(c).ok().and_then(Scale::from_bytes)
                {
                    return Some((b, sc));
                }
                None
            }
            _ => None,
        }
    }

    /// Emits a typed load from `addr` (with `addr_ops` already populated) into `dst`.
    pub(super) fn emit_load_typed(
        &mut self,
        dst: VReg,
        ty: TypeId,
        addr: VAddr,
        addr_ops: &[Operand],
    ) -> Result<(), CodegenError> {
        let mut ops = addr_ops.to_vec();
        match ty {
            TypeId::I1 | TypeId::I8 => {
                ops.push(def_any(dst));
                self.vcode.push_inst(
                    MKind::Load {
                        size: GprSize::B8,
                        signed: false,
                        addr,
                    },
                    &ops,
                );
            }
            TypeId::I16 => {
                ops.push(def_any(dst));
                self.vcode.push_inst(
                    MKind::Load {
                        size: GprSize::B16,
                        signed: false,
                        addr,
                    },
                    &ops,
                );
            }
            TypeId::I32 => {
                ops.push(def_any(dst));
                self.vcode.push_inst(
                    MKind::Load {
                        size: GprSize::B32,
                        signed: false,
                        addr,
                    },
                    &ops,
                );
            }
            TypeId::I64 | TypeId::PTR => {
                ops.push(def_any(dst));
                self.vcode.push_inst(
                    MKind::Load {
                        size: GprSize::B64,
                        signed: false,
                        addr,
                    },
                    &ops,
                );
            }
            TypeId::F32 => {
                ops.push(def_any(dst));
                self.vcode.push_inst(
                    MKind::Load {
                        size: GprSize::B32,
                        signed: false,
                        addr,
                    },
                    &ops,
                );
            }
            TypeId::F64 => {
                ops.push(def_any(dst));
                self.vcode.push_inst(
                    MKind::Load {
                        size: GprSize::B64,
                        signed: false,
                        addr,
                    },
                    &ops,
                );
            }
            other => {
                if let Some((w, _, _)) = other.vec_info() {
                    let vw = simd::ir_vec_width(w, self.features)?;
                    ops.push(def_any(dst));
                    self.vcode.push_inst(
                        MKind::VecLoad {
                            width: vw,
                            aligned: false,
                            addr,
                        },
                        &ops,
                    );
                } else {
                    return Err(CodegenError::unsupported(&format!("load of type {other}")));
                }
            }
        }
        Ok(())
    }

    /// Emits a typed store of `val` to `addr` (with `addr_ops` already populated).
    pub(super) fn emit_store_typed(
        &mut self,
        val: VReg,
        ty: TypeId,
        addr: VAddr,
        addr_ops: &[Operand],
    ) -> Result<(), CodegenError> {
        let mut ops = addr_ops.to_vec();
        match ty {
            TypeId::I1 | TypeId::I8 => {
                ops.push(use_any(val));
                self.vcode.push_inst(
                    MKind::Store {
                        size: GprSize::B8,
                        addr,
                    },
                    &ops,
                );
            }
            TypeId::I16 => {
                ops.push(use_any(val));
                self.vcode.push_inst(
                    MKind::Store {
                        size: GprSize::B16,
                        addr,
                    },
                    &ops,
                );
            }
            TypeId::I32 => {
                ops.push(use_any(val));
                self.vcode.push_inst(
                    MKind::Store {
                        size: GprSize::B32,
                        addr,
                    },
                    &ops,
                );
            }
            TypeId::I64 | TypeId::PTR => {
                ops.push(use_any(val));
                self.vcode.push_inst(
                    MKind::Store {
                        size: GprSize::B64,
                        addr,
                    },
                    &ops,
                );
            }
            TypeId::F32 => {
                ops.push(use_any(val));
                self.vcode.push_inst(
                    MKind::Store {
                        size: GprSize::B32,
                        addr,
                    },
                    &ops,
                );
            }
            TypeId::F64 => {
                ops.push(use_any(val));
                self.vcode.push_inst(
                    MKind::Store {
                        size: GprSize::B64,
                        addr,
                    },
                    &ops,
                );
            }
            other => {
                if let Some((w, _, _)) = other.vec_info() {
                    let vw = simd::ir_vec_width(w, self.features)?;
                    ops.push(use_any(val));
                    self.vcode.push_inst(
                        MKind::VecStore {
                            width: vw,
                            aligned: false,
                            addr,
                        },
                        &ops,
                    );
                } else {
                    return Err(CodegenError::unsupported(&format!("store of type {other}")));
                }
            }
        }
        Ok(())
    }

    /// Extends a narrow integer value according to `ext` (`Zext`/`Sext`) for ABI boundaries.
    pub(super) fn apply_abi_ext(&mut self, v: VReg, ty: TypeId, ext: AbiExt) -> VReg {
        if ext == AbiExt::None {
            return v;
        }
        let signed = ext == AbiExt::Sext;
        match ty {
            TypeId::I1 => {
                let dst = self.vcode.new_vreg(RegClass::Gpr64);
                self.vcode.push_inst(
                    MKind::AluRI {
                        op: AluOp::And,
                        size: GprSize::B32,
                        imm: 1,
                    },
                    &[use_any(v), def_tied(dst, 0)],
                );
                if signed {
                    let neg = self.vcode.new_vreg(RegClass::Gpr64);
                    self.vcode.push_inst(
                        MKind::UnaryR {
                            op: crate::vcode::UnaryOp::Neg,
                            size: GprSize::B32,
                        },
                        &[use_any(dst), def_tied(neg, 0)],
                    );
                    neg
                } else {
                    dst
                }
            }
            TypeId::I8 | TypeId::I16 => {
                let src_size = if ty == TypeId::I8 {
                    GprSize::B8
                } else {
                    GprSize::B16
                };
                let dst = self.vcode.new_vreg(RegClass::Gpr64);
                self.vcode.push_inst(
                    MKind::MovExtend {
                        src_size,
                        dst_size: GprSize::B32,
                        signed,
                    },
                    &[use_any(v), def_any(dst)],
                );
                dst
            }
            _ => v,
        }
    }

    /// Lowers a direct or indirect call instruction (`Opcode::Call` / `Opcode::IndirectCall`).
    pub(super) fn lower_call(&mut self, inst: Inst) -> Result<(), CodegenError> {
        self.flush_carry_before_clobber();
        let cd: CallData = self
            .func
            .aux_calls
            .get(inst.aux as usize)
            .cloned()
            .ok_or_else(|| CodegenError::new("wz-x86_64: invalid CallData index".to_owned()))?;
        if let Some(tok) = cd.funclet {
            match &self.seh {
                Some(SehLowerMode::Funclet { pad_val, .. }) if *pad_val == tok => {}
                _ => return Err(CodegenError::unsupported("SEH funclet call")),
            }
        }
        let raw_ops = self.func.inst_raw_operands(&inst);
        let (callee_ptr, arg_words, sig, direct_sym, is_extern) = match &cd.target {
            CallTarget::Direct(fid) => {
                let sig = self
                    .mi
                    .module
                    .func_signature(*fid)
                    .cloned()
                    .ok_or_else(|| CodegenError::new(format!("wz-x86_64: unknown callee {fid}")))?;
                let sym = self.mi.func_sym(*fid)?;
                let is_ext = self.mi.module.extern_func(*fid).is_some();
                (None, raw_ops, sig, Some(sym), is_ext)
            }
            CallTarget::Indirect(sig) => {
                if raw_ops.is_empty() {
                    return Err(CodegenError::new(
                        "wz-x86_64: indirect call missing callee pointer".to_owned(),
                    ));
                }
                (
                    Some(ValueId::new(raw_ops[0])),
                    &raw_ops[1..],
                    sig.clone(),
                    None,
                    true,
                )
            }
        };

        let arg_vals: Vec<ValueId> = arg_words.iter().map(|&w| ValueId::new(w)).collect();
        self.emit_call_impl(
            callee_ptr,
            direct_sym,
            &sig,
            &arg_vals,
            cd.fixed_arg_count.map(usize::from),
            inst.result,
            is_extern,
            None,
        )?;
        Ok(())
    }

    /// Lowers a Win64 MSVC SEH or SysV64 Itanium EH `Opcode::Invoke` terminator.
    pub(super) fn lower_invoke(&mut self, inst: Inst) -> Result<(), CodegenError> {
        self.flush_carry_before_clobber();
        let cd: CallData = self
            .func
            .aux_calls
            .get(inst.aux as usize)
            .cloned()
            .ok_or_else(|| CodegenError::new("wz-x86_64: invalid Invoke CallData".to_owned()))?;

        let raw_ops = self.func.inst_raw_operands(&inst);
        if raw_ops.len() < 2 {
            return Err(CodegenError::new(
                "wz-x86_64: invoke missing normal/unwind destinations".to_owned(),
            ));
        }
        let normal_ir = BlockId::new(raw_ops[0]);
        let unwind_ir = BlockId::new(raw_ops[1]);
        let call_words = &raw_ops[2..];

        let (callee_ptr, arg_words, sig, direct_sym, is_extern) = match &cd.target {
            CallTarget::Direct(fid) => {
                let sig = self
                    .mi
                    .module
                    .func_signature(*fid)
                    .cloned()
                    .ok_or_else(|| CodegenError::new(format!("wz-x86_64: unknown callee {fid}")))?;
                let sym = self.mi.func_sym(*fid)?;
                let is_ext = self.mi.module.extern_func(*fid).is_some();
                (None, call_words, sig, Some(sym), is_ext)
            }
            CallTarget::Indirect(sig) => {
                if call_words.is_empty() {
                    return Err(CodegenError::new(
                        "wz-x86_64: indirect invoke missing callee pointer".to_owned(),
                    ));
                }
                (
                    Some(ValueId::new(call_words[0])),
                    &call_words[1..],
                    sig.clone(),
                    None,
                    true,
                )
            }
        };

        let arg_vals: Vec<ValueId> = arg_words.iter().map(|&w| ValueId::new(w)).collect();
        let normal_m = self.edge_target(normal_ir)?;

        if let Some(seh_mode) = self.seh.clone() {
            match (&seh_mode, cd.funclet) {
                (SehLowerMode::Parent { .. }, None) => {}
                (SehLowerMode::Funclet { pad_val, .. }, Some(tok)) if *pad_val == tok => {}
                _ => return Err(CodegenError::unsupported("mismatched SEH invoke funclet token")),
            }
            let eh_state = match &seh_mode {
                SehLowerMode::Parent { invoke_states } => {
                    invoke_states.get(&self.cur_ir_bb).copied()
                }
                SehLowerMode::Funclet { .. } => None,
            };
            let succs = self.cfg.blocks[self.cur_mblock as usize].succs.clone();
            if succs.len() <= 1 {
                // Single-successor in this CFG subgraph: emit non-terminator Call + 0-operand Jmp.
                let call_inst = self.emit_call_impl(
                    callee_ptr,
                    direct_sym,
                    &sig,
                    &arg_vals,
                    cd.fixed_arg_count.map(usize::from),
                    inst.result,
                    is_extern,
                    None,
                )?;
                if let Some(st) = eh_state {
                    self.vcode.seh_invoke_states.push((call_inst, st));
                }
                self.vcode.push_inst(MKind::Jmp { target: normal_m }, &[]);
            } else {
                // Multi-successor parent Invoke (normal + CatchRet target(s)): emit Invoke terminator
                // with NO Defs; return values are defined by `EarlyClobber` `FixedDefs` at `normal_m`.
                let unwind_m = succs[1];
                let invoke_inst = self.emit_call_impl(
                    callee_ptr,
                    direct_sym,
                    &sig,
                    &arg_vals,
                    cd.fixed_arg_count.map(usize::from),
                    inst.result,
                    is_extern,
                    Some((normal_m, unwind_m)),
                )?;
                if let Some(st) = eh_state {
                    self.vcode.seh_invoke_states.push((invoke_inst, st));
                }
            }
            return Ok(());
        }

        // SysV64 Itanium EH (Linux ELF64 & Intel macOS Mach-O).
        if !matches!(
            self.mi.module.target.object_format(),
            ObjectFormat::Elf | ObjectFormat::MachO
        ) {
            return Err(CodegenError::unsupported("invoke"));
        }
        let unwind_m = self.edge_target(unwind_ir)?;
        let invoke_inst = self.emit_call_impl(
            callee_ptr,
            direct_sym,
            &sig,
            &arg_vals,
            cd.fixed_arg_count.map(usize::from),
            inst.result,
            is_extern,
            Some((normal_m, unwind_m)),
        )?;
        self.vcode
            .itanium_invokes
            .push((invoke_inst, unwind_ir, unwind_m));
        Ok(())
    }

    /// Emits a call to a runtime helper symbol (`memcpy`, `memmove`, `memset`, `fmodf`, `fmod`).
    pub(super) fn emit_helper_call(
        &mut self,
        helper_name: &'static str,
        params: Vec<TypeId>,
        returns: Vec<TypeId>,
        arg_vregs: &[(VReg, TypeId)],
        result_dst: Option<VReg>,
    ) -> Result<(), CodegenError> {
        self.flush_carry_before_clobber();
        let cc = self.mi.module.target.default_c_call_conv();
        let sig = Signature::new(params, returns, cc);
        let arg_tys: Vec<TypeId> = arg_vregs.iter().map(|&(_, t)| t).collect();
        let layout = plan_call_abi(&self.mi.module.target, &sig, &arg_tys, None, self.features)?;
        self.has_calls = true;
        self.max_out_stack = self.max_out_stack.max(layout.outgoing_arg_bytes);

        let mut call_ops = Vec::new();
        for (slot, &(v, ty)) in layout.args.iter().zip(arg_vregs.iter()) {
            for &loc in &slot.locs {
                match loc {
                    ArgLoc::Reg(p) | ArgLoc::Indirect(p) => call_ops.push(use_fixed(v, p)),
                    ArgLoc::Stack(disp) | ArgLoc::IndirectStack(disp) => {
                        self.emit_store_typed(v, ty, VAddr::OutArg { disp }, &[])?;
                    }
                }
            }
        }
        if let Some(dst) = result_dst
            && let RetLoc::Regs(regs) = &layout.ret
            && let Some(&p) = regs.first()
        {
            call_ops.push(def_fixed(dst, p));
        }
        call_ops.push(Operand::CallClobberSet(layout.clobbers));
        if self.vcode.uses_wide_avx {
            self.vcode.push_inst(MKind::Vzeroupper, &[]);
        }
        let sym = self.mi.helper_sym(helper_name);
        self.vcode
            .push_inst(MKind::CallDirect { sym, cc }, &call_ops);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_call_impl(
        &mut self,
        callee_ptr: Option<ValueId>,
        direct_sym: Option<SymRef>,
        sig: &Signature,
        args: &[ValueId],
        fixed_arg_count: Option<usize>,
        result: ValueId,
        is_extern: bool,
        invoke_targets: Option<(MBlock, MBlock)>,
    ) -> Result<VInst, CodegenError> {
        let arg_tys: Vec<TypeId> = args.iter().map(|&v| self.val_ty(v)).collect();
        let layout = plan_call_abi(
            &self.mi.module.target,
            sig,
            &arg_tys,
            fixed_arg_count,
            self.features,
        )?;
        self.has_calls = true;
        let mut out_cursor = layout.outgoing_arg_bytes;

        let mut call_ops = Vec::new();
        if let Some(ptr_v) = callee_ptr {
            let r = self.val_reg(ptr_v)?;
            call_ops.push(use_any(r));
        }

        let mut touches_wide_avx = false;
        for (i, slot) in layout.args.iter().enumerate() {
            let v = args[i];
            let ty = arg_tys[i];
            if let ParamKind::ByVal { size, align } = slot.kind {
                let src_ptr = self.val_reg(v)?;
                let Some(&loc) = slot.locs.first() else {
                    continue;
                };
                match loc {
                    ArgLoc::Indirect(p) => {
                        let a = align.max(8);
                        let copy_off = out_cursor.next_multiple_of(a);
                        out_cursor = copy_off + size.next_multiple_of(8);
                        self.emit_copy_ptr_to_out_arg(src_ptr, copy_off as i32, size)?;
                        let copy_ptr = self.vcode.new_vreg(RegClass::Gpr64);
                        self.vcode.push_inst(
                            MKind::LeaMem {
                                addr: VAddr::OutArg {
                                    disp: copy_off as i32,
                                },
                            },
                            &[def_any(copy_ptr)],
                        );
                        call_ops.push(use_fixed(copy_ptr, p));
                    }
                    ArgLoc::IndirectStack(disp) => {
                        let a = align.max(8);
                        let copy_off = out_cursor.next_multiple_of(a);
                        out_cursor = copy_off + size.next_multiple_of(8);
                        self.emit_copy_ptr_to_out_arg(src_ptr, copy_off as i32, size)?;
                        let copy_ptr = self.vcode.new_vreg(RegClass::Gpr64);
                        self.vcode.push_inst(
                            MKind::LeaMem {
                                addr: VAddr::OutArg {
                                    disp: copy_off as i32,
                                },
                            },
                            &[def_any(copy_ptr)],
                        );
                        self.emit_store_typed(copy_ptr, TypeId::PTR, VAddr::OutArg { disp }, &[])?;
                    }
                    ArgLoc::Reg(p) => {
                        let load_ty = match size {
                            1 => TypeId::I8,
                            2 => TypeId::I16,
                            4 => TypeId::I32,
                            _ => TypeId::I64,
                        };
                        let val_r = self.vcode.new_vreg(RegClass::Gpr64);
                        self.emit_load_typed(
                            val_r,
                            load_ty,
                            VAddr::BaseDisp {
                                base_op: 0,
                                disp: 0,
                                seg: None,
                            },
                            &[use_any(src_ptr)],
                        )?;
                        call_ops.push(use_fixed(val_r, p));
                    }
                    ArgLoc::Stack(disp) => {
                        if layout.abi == AbiKind::Win64 && matches!(size, 1 | 2 | 4 | 8) {
                            let load_ty = match size {
                                1 => TypeId::I8,
                                2 => TypeId::I16,
                                4 => TypeId::I32,
                                _ => TypeId::I64,
                            };
                            let val_r = self.vcode.new_vreg(RegClass::Gpr64);
                            self.emit_load_typed(
                                val_r,
                                load_ty,
                                VAddr::BaseDisp {
                                    base_op: 0,
                                    disp: 0,
                                    seg: None,
                                },
                                &[use_any(src_ptr)],
                            )?;
                            self.emit_store_typed(val_r, load_ty, VAddr::OutArg { disp }, &[])?;
                        } else {
                            self.emit_copy_ptr_to_out_arg(src_ptr, disp, size)?;
                        }
                    }
                }
                continue;
            }
            let parts: Vec<(VReg, TypeId)> = match self.val_reps[v.index()] {
                ValRep::None => Vec::new(),
                ValRep::Single(_) => {
                    let r = self.val_reg(v)?;
                    let r = self.apply_abi_ext(r, ty, slot.ext);
                    vec![(r, ty)]
                }
                ValRep::Pair(_, _) => {
                    let (a, b) = self.val_pair(v)?;
                    if ty == TypeId::I128 {
                        vec![(a, TypeId::I64), (b, TypeId::I64)]
                    } else if let Some((t0, t1)) = ty.pair_elements() {
                        vec![(a, t0), (b, t1)]
                    } else {
                        vec![(a, TypeId::I64), (b, TypeId::I64)]
                    }
                }
                ValRep::Triple(_, _, _) => {
                    let (a, b, c) = self.val_triple(v)?;
                    let t1 = ty.pair_elements().map_or(TypeId::I64, |(_, y)| y);
                    vec![(a, TypeId::I64), (b, TypeId::I64), (c, t1)]
                }
            };

            for (&loc, (vr, pty)) in slot.locs.iter().zip(parts) {
                match loc {
                    ArgLoc::Reg(p) | ArgLoc::Indirect(p) => {
                        if matches!(vec_reg_of(p), Some((_, VecWidth::V256 | VecWidth::V512))) {
                            touches_wide_avx = true;
                        }
                        call_ops.push(use_fixed(vr, p));
                        // Win64 variadic FP mirroring: duplicate xmm{i} bits into matching GPR!
                        if let Some(mirror) = slot.mirror_gpr {
                            let tmp = self.vcode.new_vreg(RegClass::Gpr64);
                            let kind = if pty == TypeId::F32 {
                                ScalarCvtKind::XmmToGpr32
                            } else {
                                ScalarCvtKind::XmmToGpr64
                            };
                            self.vcode
                                .push_inst(MKind::ScalarCvt { kind }, &[use_any(vr), def_any(tmp)]);
                            call_ops.push(use_fixed(tmp, preg_gpr(mirror)));
                        }
                    }
                    ArgLoc::Stack(disp) | ArgLoc::IndirectStack(disp) => {
                        self.emit_store_typed(vr, pty, VAddr::OutArg { disp }, &[])?;
                    }
                }
            }
        }

        self.max_out_stack = self.max_out_stack.max(out_cursor);

        // SysV64 variadic calls set `al` to the number of XMM argument registers (`0..=8`).
        if let Some(nxmm) = layout.al_xmm_count {
            let v_al = self.materialize_const(GprSize::B32, u64::from(nxmm));
            call_ops.push(use_fixed(v_al, preg_gpr(Gpr::Rax)));
        }

        // Return value fixed defs (attached directly to Call, or deferred as EarlyClobber
        // FixedDefs at the head of `normal_m` for multi-successor Invoke terminators).
        if result.is_valid() {
            match &layout.ret {
                RetLoc::Void | RetLoc::Indirect { .. } => {}
                RetLoc::Regs(regs) => {
                    for &p in regs {
                        if matches!(vec_reg_of(p), Some((_, VecWidth::V256 | VecWidth::V512))) {
                            touches_wide_avx = true;
                        }
                    }
                    let mut push_ret = |v: VReg, p: PReg| {
                        if let Some((normal_m, _)) = invoke_targets {
                            self.pending_invoke_defs
                                .entry(normal_m)
                                .or_default()
                                .push(Operand::EarlyClobber(v, Constraint::Fixed(p)));
                        } else {
                            call_ops.push(def_fixed(v, p));
                        }
                    };
                    match self.val_reps[result.index()] {
                        ValRep::None => {}
                        ValRep::Single(v) => {
                            if let Some(&p) = regs.first() {
                                push_ret(v, p);
                            }
                        }
                        ValRep::Pair(v0, v1) => {
                            if regs.len() >= 2 {
                                push_ret(v0, regs[0]);
                                push_ret(v1, regs[1]);
                            }
                        }
                        ValRep::Triple(..) => {
                            return Err(CodegenError::unsupported(
                                "triple-register call return",
                            ));
                        }
                    }
                }
            }
        }

        call_ops.push(Operand::CallClobberSet(layout.clobbers));
        if self.vcode.uses_wide_avx && is_extern && !touches_wide_avx {
            self.vcode.push_inst(MKind::Vzeroupper, &[]);
        }

        let cc = sig.calling_conv;
        let inst_id = match (direct_sym, invoke_targets) {
            (Some(sym), Some((normal, unwind))) => self.vcode.push_inst(
                MKind::InvokeDirect {
                    sym,
                    cc,
                    normal,
                    unwind,
                },
                &call_ops,
            ),
            (None, Some((normal, unwind))) => self
                .vcode
                .push_inst(MKind::InvokeIndirect { cc, normal, unwind }, &call_ops),
            (Some(sym), None) => self
                .vcode
                .push_inst(MKind::CallDirect { sym, cc }, &call_ops),
            (None, None) => self.vcode.push_inst(MKind::CallIndirect { cc }, &call_ops),
        };
        Ok(inst_id)
    }

    fn emit_copy_ptr_to_out_arg(
        &mut self,
        src_ptr: VReg,
        out_disp: i32,
        size: u32,
    ) -> Result<(), CodegenError> {
        let mut off: i32 = 0;
        let total = size as i32;
        while off < total {
            let rem = total - off;
            let (chunk, ty) = if rem >= 8 {
                (8, TypeId::I64)
            } else if rem >= 4 {
                (4, TypeId::I32)
            } else if rem >= 2 {
                (2, TypeId::I16)
            } else {
                (1, TypeId::I8)
            };
            let tmp = self.vcode.new_vreg(RegClass::Gpr64);
            self.emit_load_typed(
                tmp,
                ty,
                VAddr::BaseDisp {
                    base_op: 0,
                    disp: off,
                    seg: None,
                },
                &[use_any(src_ptr)],
            )?;
            self.emit_store_typed(tmp, ty, VAddr::OutArg { disp: out_disp + off }, &[])?;
            off += chunk;
        }
        Ok(())
    }

    /// Lowers a guaranteed `Opcode::TailCall` terminator (register-args direct tail jump,
    /// with safe `Call` + `Ret` fallback when stack arguments exceed direct tail-jump safety).
    pub(super) fn lower_tail_call(&mut self, inst: Inst) -> Result<(), CodegenError> {
        self.flush_carry_before_clobber();
        let cd: CallData = self
            .func
            .aux_calls
            .get(inst.aux as usize)
            .cloned()
            .ok_or_else(|| CodegenError::new("wz-x86_64: invalid TailCall CallData".to_owned()))?;
        let raw_ops = self.func.inst_raw_operands(&inst);
        let (callee_ptr, arg_words, sig, direct_sym) = match &cd.target {
            CallTarget::Direct(fid) => {
                let sig = self
                    .mi
                    .module
                    .func_signature(*fid)
                    .cloned()
                    .ok_or_else(|| CodegenError::new(format!("wz-x86_64: unknown callee {fid}")))?;
                let sym = self.mi.func_sym(*fid)?;
                (None, raw_ops, sig, Some(sym))
            }
            CallTarget::Indirect(sig) => {
                if raw_ops.is_empty() {
                    return Err(CodegenError::new(
                        "wz-x86_64: indirect tail call missing callee pointer".to_owned(),
                    ));
                }
                (Some(ValueId::new(raw_ops[0])), &raw_ops[1..], sig.clone(), None)
            }
        };
        let args: Vec<ValueId> = arg_words.iter().map(|&w| ValueId::new(w)).collect();
        let arg_tys: Vec<TypeId> = args.iter().map(|&v| self.val_ty(v)).collect();
        let layout = plan_call_abi(
            &self.mi.module.target,
            &sig,
            &arg_tys,
            cd.fixed_arg_count.map(usize::from),
            self.features,
        )?;

        let has_stack_args = layout.args.iter().any(|a| {
            a.locs
                .iter()
                .any(|l| matches!(l, ArgLoc::Stack(_) | ArgLoc::IndirectStack(_)))
                || matches!(a.kind, ParamKind::ByVal { .. })
        });
        let can_direct_tail = !has_stack_args && layout.al_xmm_count.is_none();

        if can_direct_tail {
            let mut fixed_uses = Vec::new();
            if let Some(ptr_v) = callee_ptr {
                let r = self.val_reg(ptr_v)?;
                fixed_uses.push(use_fixed(r, preg_gpr(Gpr::Rax)));
            }
            let mut passes_wide_avx = false;
            for (i, slot) in layout.args.iter().enumerate() {
                let v = args[i];
                let ty = arg_tys[i];
                let parts: Vec<(VReg, TypeId)> = match self.val_reps[v.index()] {
                    ValRep::None => Vec::new(),
                    ValRep::Single(_) => {
                        let r = self.val_reg(v)?;
                        vec![(self.apply_abi_ext(r, ty, slot.ext), ty)]
                    }
                    ValRep::Pair(_, _) => {
                        let (a, b) = self.val_pair(v)?;
                        vec![(a, TypeId::I64), (b, TypeId::I64)]
                    }
                    ValRep::Triple(_, _, _) => {
                        let (a, b, c) = self.val_triple(v)?;
                        vec![(a, TypeId::I64), (b, TypeId::I64), (c, TypeId::I64)]
                    }
                };
                for (&loc, (vr, pty)) in slot.locs.iter().zip(parts) {
                    if let ArgLoc::Reg(p) | ArgLoc::Indirect(p) = loc {
                        if matches!(vec_reg_of(p), Some((_, VecWidth::V256 | VecWidth::V512))) {
                            passes_wide_avx = true;
                        }
                        fixed_uses.push(use_fixed(vr, p));
                        if let Some(mirror) = slot.mirror_gpr {
                            let tmp = self.vcode.new_vreg(RegClass::Gpr64);
                            let kind = if pty == TypeId::F32 {
                                ScalarCvtKind::XmmToGpr32
                            } else {
                                ScalarCvtKind::XmmToGpr64
                            };
                            self.vcode
                                .push_inst(MKind::ScalarCvt { kind }, &[use_any(vr), def_any(tmp)]);
                            fixed_uses.push(use_fixed(tmp, preg_gpr(mirror)));
                        }
                    }
                }
            }
            if !fixed_uses.is_empty() {
                self.vcode.push_inst(MKind::FixedUses, &fixed_uses);
            }
            let cc = sig.calling_conv;
            if let Some(sym) = direct_sym {
                self.vcode.push_inst(
                    MKind::TailCallDirect {
                        sym,
                        cc,
                        passes_wide_avx,
                    },
                    &[],
                );
            } else {
                self.vcode.push_inst(
                    MKind::TailCallIndirect {
                        cc,
                        target_reg: Gpr::Rax,
                        passes_wide_avx,
                    },
                    &[],
                );
            }
            return Ok(());
        }

        // Fallback when stack arguments or SysV variadic `al` are present: emit normal call + ret.
        let mut ret_vregs: Vec<(VReg, PReg)> = Vec::new();
        let ret_locs = match &layout.ret {
            RetLoc::Regs(regs) => regs.clone(),
            RetLoc::Void | RetLoc::Indirect { .. } => Vec::new(),
        };
        let mut call_ops = Vec::new();
        if let Some(ptr_v) = callee_ptr {
            call_ops.push(use_any(self.val_reg(ptr_v)?));
        }
        self.has_calls = true;
        self.max_out_stack = self.max_out_stack.max(layout.outgoing_arg_bytes);
        for (i, slot) in layout.args.iter().enumerate() {
            let v = args[i];
            let ty = arg_tys[i];
            if matches!(slot.kind, ParamKind::ByVal { .. }) {
                return Err(CodegenError::unsupported("byval tail call argument"));
            }
            let parts: Vec<(VReg, TypeId)> = match self.val_reps[v.index()] {
                ValRep::None => Vec::new(),
                ValRep::Single(_) => {
                    let r = self.val_reg(v)?;
                    vec![(self.apply_abi_ext(r, ty, slot.ext), ty)]
                }
                ValRep::Pair(_, _) => {
                    let (a, b) = self.val_pair(v)?;
                    if ty == TypeId::I128 {
                        vec![(a, TypeId::I64), (b, TypeId::I64)]
                    } else if let Some((t0, t1)) = ty.pair_elements() {
                        vec![(a, t0), (b, t1)]
                    } else {
                        vec![(a, TypeId::I64), (b, TypeId::I64)]
                    }
                }
                ValRep::Triple(_, _, _) => {
                    let (a, b, c) = self.val_triple(v)?;
                    let t1 = ty.pair_elements().map_or(TypeId::I64, |(_, y)| y);
                    vec![(a, TypeId::I64), (b, TypeId::I64), (c, t1)]
                }
            };
            for (&loc, (vr, pty)) in slot.locs.iter().zip(parts) {
                match loc {
                    ArgLoc::Reg(p) | ArgLoc::Indirect(p) => {
                        call_ops.push(use_fixed(vr, p));
                        if let Some(mirror) = slot.mirror_gpr {
                            let tmp = self.vcode.new_vreg(RegClass::Gpr64);
                            let kind = if pty == TypeId::F32 {
                                ScalarCvtKind::XmmToGpr32
                            } else {
                                ScalarCvtKind::XmmToGpr64
                            };
                            self.vcode
                                .push_inst(MKind::ScalarCvt { kind }, &[use_any(vr), def_any(tmp)]);
                            call_ops.push(use_fixed(tmp, preg_gpr(mirror)));
                        }
                    }
                    ArgLoc::Stack(disp) | ArgLoc::IndirectStack(disp) => {
                        self.emit_store_typed(vr, pty, VAddr::OutArg { disp }, &[])?;
                    }
                }
            }
        }
        if let Some(nxmm) = layout.al_xmm_count {
            let v_al = self.materialize_const(GprSize::B32, u64::from(nxmm));
            call_ops.push(use_fixed(v_al, preg_gpr(Gpr::Rax)));
        }
        for &p in &ret_locs {
            let class = crate::regs::preg_class(p).unwrap_or(RegClass::Gpr64);
            let tmp = self.vcode.new_vreg(class);
            call_ops.push(def_fixed(tmp, p));
            ret_vregs.push((tmp, p));
        }
        call_ops.push(Operand::CallClobberSet(layout.clobbers));
        let cc = sig.calling_conv;
        if let Some(sym) = direct_sym {
            self.vcode
                .push_inst(MKind::CallDirect { sym, cc }, &call_ops);
        } else {
            self.vcode.push_inst(MKind::CallIndirect { cc }, &call_ops);
        }
        if self.vcode.uses_wide_avx && !self.returns_wide_avx {
            self.vcode.push_inst(MKind::Vzeroupper, &[]);
        }
        if !ret_vregs.is_empty() {
            let uses: Vec<Operand> = ret_vregs.iter().map(|&(v, p)| use_fixed(v, p)).collect();
            self.vcode.push_inst(MKind::FixedUses, &uses);
        } else if let Some(sv) = self.sret_vreg {
            self.vcode
                .push_inst(MKind::FixedUses, &[use_fixed(sv, preg_gpr(Gpr::Rax))]);
        }
        self.vcode.push_inst(MKind::Ret, &[]);
        Ok(())
    }

    /// Lowers `Opcode::Switch` with peeled-outlier PIC jump-table detection (`07-wz-x86_64.md` §3.4).
    pub(super) fn lower_switch(&mut self, inst: Inst) -> Result<(), CodegenError> {
        self.flush_carry_before_clobber();
        let ops = self.func.inst_raw_operands(&inst);
        let scrutinee = ValueId::new(ops[0]);
        let def_ir = BlockId::new(ops[1]);
        let def_m = self.edge_target(def_ir)?;

        // Single-successor terminator MUST have zero operands under `wz-regalloc` rules.
        if self.cfg.blocks[self.cur_mblock as usize].succs.len() <= 1 {
            self.vcode.push_inst(MKind::Jmp { target: def_m }, &[]);
            return Ok(());
        }

        let sw = self
            .func
            .aux_switches
            .get(inst.aux as usize)
            .cloned()
            .ok_or_else(|| CodegenError::new("wz-x86_64: invalid SwitchData index".to_owned()))?;

        let ty = self.val_ty(scrutinee);
        if ty == TypeId::I128 {
            let (lo, hi) = self.val_pair(scrutinee)?;
            let mut cases128: Vec<(u128, MBlock)> = Vec::with_capacity(sw.cases.len());
            for &(raw_key, target_ir) in &sw.cases {
                let target_m = self.edge_target(target_ir)?;
                if target_m == def_m {
                    continue;
                }
                cases128.push((raw_key, target_m));
            }
            cases128.sort_unstable_by_key(|&(k, _)| k);
            cases128.dedup_by_key(|e| e.0);
            self.vcode.push_inst(
                MKind::Switch128(Box::new(Switch128Data {
                    cases: cases128,
                    default: def_m,
                })),
                &[use_any(lo), use_any(hi)],
            );
            return Ok(());
        }

        let mut key_reg = self.val_reg(scrutinee)?;
        // Canonicalize narrow scrutinees by sign-extending to 64-bit so negative cases (e.g. EOF = -1)
        // stay adjacent to 0 and match `SwitchJumpTableData` `i64` keys cleanly.
        match ty {
            TypeId::I1 => {
                let tmp = self.vcode.new_vreg(RegClass::Gpr64);
                self.vcode.push_inst(
                    MKind::AluRI {
                        op: AluOp::And,
                        size: GprSize::B32,
                        imm: 1,
                    },
                    &[use_any(key_reg), def_tied(tmp, 0)],
                );
                key_reg = tmp;
            }
            TypeId::I8 | TypeId::I16 | TypeId::I32 => {
                let src_size = match ty {
                    TypeId::I8 => GprSize::B8,
                    TypeId::I16 => GprSize::B16,
                    _ => GprSize::B32,
                };
                let tmp = self.vcode.new_vreg(RegClass::Gpr64);
                self.vcode.push_inst(
                    MKind::MovExtend {
                        src_size,
                        dst_size: GprSize::B64,
                        signed: true,
                    },
                    &[use_any(key_reg), def_any(tmp)],
                );
                key_reg = tmp;
            }
            TypeId::I64 => {}
            other => {
                return Err(CodegenError::unsupported(&format!(
                    "switch on type {other}"
                )));
            }
        }

        let mut cases: Vec<(i64, MBlock)> = Vec::with_capacity(sw.cases.len());
        for &(raw_key, target_ir) in &sw.cases {
            let target_m = self.edge_target(target_ir)?;
            if target_m == def_m {
                continue;
            }
            let key = match ty {
                TypeId::I1 => (raw_key & 1) as i64,
                TypeId::I8 => i64::from(raw_key as u8 as i8),
                TypeId::I16 => i64::from(raw_key as u16 as i16),
                TypeId::I32 => i64::from(raw_key as u32 as i32),
                _ => raw_key as u64 as i64,
            };
            cases.push((key, target_m));
        }
        cases.sort_unstable_by_key(|&(k, _)| k);
        cases.dedup_by_key(|e| e.0);

        let data = build_switch_table_data(cases, def_m);
        let clobbers = wz_regalloc::PRegSet::empty().with(preg_gpr(Gpr::R10));
        self.vcode.push_inst(
            MKind::SwitchJumpTable(Box::new(data)),
            &[use_any(key_reg), Operand::CallClobberSet(clobbers)],
        );
        Ok(())
    }

    /// Resolves the machine target block for edge `self.cur_ir_bb -> target_ir`.
    pub(super) fn edge_target(&self, target_ir: BlockId) -> Result<MBlock, CodegenError> {
        self.cfg
            .target_for_edge(self.cur_ir_bb, target_ir)
            .ok_or_else(|| {
                CodegenError::new(format!(
                    "wz-x86_64: missing CFG edge {} -> {target_ir}",
                    self.cur_ir_bb
                ))
            })
    }

    /// Computes `(SymRef, SymReloc)` for `Opcode::AddrOfGlobal`.
    pub(super) fn global_sym_and_reloc(
        &self,
        raw_id: u32,
        is_func: bool,
    ) -> Result<(SymRef, SymReloc), CodegenError> {
        if is_func {
            let sym = self.mi.func_sym(FuncId::new(raw_id))?;
            Ok((sym, SymReloc::PcRel))
        } else {
            let (sym, is_ext) = self.mi.data_sym(DataId::new(raw_id))?;
            let reloc = if is_ext && self.mi.module.target.os != Os::Windows {
                SymReloc::GotPcRel
            } else {
                SymReloc::PcRel
            };
            Ok((sym, reloc))
        }
    }

    /// Checks if `sel_inst`'s condition is a same-block single-use scalar `ICmp` or
    /// single-`Cc` `FCmp` that can be fused directly into `Select`'s `CmovCc`.
    fn can_fuse_select_cond(&self, sel_inst: Inst) -> Option<ValueId> {
        let sel_ty = self.result_ty(sel_inst);
        if sel_ty.is_vec() || sel_ty.pair_elements().is_some() {
            return None;
        }
        let ops = self.func.inst_raw_operands(&sel_inst);
        if ops.len() < 3 {
            return None;
        }
        let cond_v = ValueId::new(ops[0]);
        if self.total_uses.get(cond_v.index()).copied().unwrap_or(0) != 1 {
            return None;
        }
        let def = self.same_block_def(cond_v)?;
        let dops = self.func.inst_raw_operands(&def);
        if dops.len() < 2 {
            return None;
        }
        let lhs_ty = self.val_ty(ValueId::new(dops[0]));
        match def.op {
            Opcode::ICmp if !lhs_ty.is_vec() && lhs_ty != TypeId::I128 => Some(cond_v),
            Opcode::FCmp if matches!(lhs_ty, TypeId::F32 | TypeId::F64) => {
                let pred = FCmpPred::from_u16(def.aux)?;
                match pred {
                    FCmpPred::Ogt
                    | FCmpPred::Oge
                    | FCmpPred::Olt
                    | FCmpPred::Ole
                    | FCmpPred::Ult
                    | FCmpPred::Ule
                    | FCmpPred::Ugt
                    | FCmpPred::Uge
                    | FCmpPred::Ord
                    | FCmpPred::Uno => Some(cond_v),
                    FCmpPred::Oeq | FCmpPred::One | FCmpPred::Ueq | FCmpPred::Une => None,
                }
            }
            _ => None,
        }
    }

    /// Finds a same-block single-use scalar `ICmp`/`FCmp` that feeds `Branch` at `term_idx`
    /// with only pure, non-trapping, flag-preserving instructions between it and the `Branch`.
    fn find_fusible_branch_cmp(&self, inst_ids: &[InstId], term_idx: usize) -> Option<usize> {
        let term = self.func.insts[inst_ids.get(term_idx)?.index()];
        if term.op != Opcode::Branch {
            return None;
        }
        let t_ops = self.func.inst_raw_operands(&term);
        if t_ops.len() < 3 || t_ops[1] == t_ops[2] {
            return None;
        }
        let cond_v = ValueId::new(t_ops[0]);
        if self.total_uses.get(cond_v.index()).copied().unwrap_or(0) != 1 {
            return None;
        }
        let cond_pos = inst_ids[..term_idx]
            .iter()
            .rposition(|&iid| self.func.insts[iid.index()].result == cond_v)?;
        let c_inst = self.func.insts[inst_ids[cond_pos].index()];
        let cops = self.func.inst_raw_operands(&c_inst);
        if cops.len() < 2 {
            return None;
        }
        let lhs_ty = self.val_ty(ValueId::new(cops[0]));
        let fusible = match c_inst.op {
            Opcode::ICmp => !lhs_ty.is_vec() && lhs_ty != TypeId::I128,
            Opcode::FCmp => {
                matches!(lhs_ty, TypeId::F32 | TypeId::F64)
                    && FCmpPred::from_u16(c_inst.aux).is_some_and(|pred| {
                        matches!(
                            pred,
                            FCmpPred::Ogt
                                | FCmpPred::Oge
                                | FCmpPred::Olt
                                | FCmpPred::Ole
                                | FCmpPred::Ult
                                | FCmpPred::Ule
                                | FCmpPred::Ugt
                                | FCmpPred::Uge
                                | FCmpPred::Ord
                                | FCmpPred::Uno
                        )
                    })
            }
            _ => false,
        };
        if !fusible {
            return None;
        }
        for &mid_id in &inst_ids[cond_pos + 1..term_idx] {
            let mid = self.func.insts[mid_id.index()];
            if !matches!(
                mid.op,
                Opcode::AddrOfSlot
                    | Opcode::AddrOfGlobal
                    | Opcode::ConstInt
                    | Opcode::ConstFloat
                    | Opcode::ConstZero
                    | Opcode::ConstUndef
                    | Opcode::ConstPoison
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd
            ) {
                return None;
            }
        }
        Some(cond_pos)
    }

    /// Attempts to fuse an `ICmp` or single-`Cc` `FCmp` directly into the `Branch`.
    fn try_lower_fused_branch_cmp(
        &mut self,
        inst: Inst,
        term_id: InstId,
    ) -> Result<bool, CodegenError> {
        let term = self.func.insts[term_id.index()];
        if term.op != Opcode::Branch {
            return Ok(false);
        }
        let t_ops = self.func.inst_raw_operands(&term);
        if t_ops.len() < 3 || ValueId::new(t_ops[0]) != inst.result {
            return Ok(false);
        }
        if t_ops[1] == t_ops[2] {
            return Ok(false);
        }
        if self.total_uses.get(inst.result.index()).copied().unwrap_or(0) != 1 {
            return Ok(false);
        }
        match inst.op {
            Opcode::ICmp => {
                let ops = self.func.inst_raw_operands(&inst);
                let lhs_ty = self.val_ty(ValueId::new(ops[0]));
                if lhs_ty.is_vec() || lhs_ty == TypeId::I128 {
                    return Ok(false);
                }
                let cc = scalar::emit_scalar_icmp_flags(self, inst)?;
                self.fused_branch_cc = Some(cc);
                Ok(true)
            }
            Opcode::FCmp => {
                let ops = self.func.inst_raw_operands(&inst);
                let lhs_ty = self.val_ty(ValueId::new(ops[0]));
                if lhs_ty.is_vec() {
                    return Ok(false);
                }
                if let Some(cc) = scalar::try_emit_scalar_fcmp_single_cc_flags(self, inst)? {
                    self.fused_branch_cc = Some(cc);
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            _ => Ok(false),
        }
    }
}

/// Selects a compact PIC jump table with `0..=3` peeled sparse outliers per `07-wz-x86_64.md` §3.4,
/// or falls back to a pure compare-and-branch list (`targets.is_empty()`) for sparse switches.
fn build_switch_table_data(cases: Vec<(i64, MBlock)>, default: MBlock) -> SwitchJumpTableData {
    const MAX_TABLE_ENTRIES: i128 = 4096;
    const MIN_CORE_CASES: usize = 4;

    let n = cases.len();
    if n < MIN_CORE_CASES {
        return SwitchJumpTableData {
            core_lo: 0,
            core_hi: -1,
            outliers: cases,
            targets: Vec::new(),
            default,
        };
    }

    let full_span = i128::from(cases[n - 1].0) - i128::from(cases[0].0) + 1;
    let mut best: Option<(usize, usize, i128)> = None;

    for peel in 0..=3usize {
        if n < MIN_CORE_CASES + peel {
            break;
        }
        for left in 0..=peel {
            let right = peel - left;
            let core = &cases[left..n - right];
            let lo = core[0].0;
            let hi = core[core.len() - 1].0;
            let span = i128::from(hi) - i128::from(lo) + 1;
            if span <= 0 || span > MAX_TABLE_ENTRIES {
                continue;
            }
            // Core density >= 40%.
            if (core.len() as i128) * 100 < span * 40 {
                continue;
            }
            // Peeled outliers must shrink span by >= 2x (`07-wz-x86_64.md` §3.4).
            if peel > 0 && full_span < span * 2 {
                continue;
            }
            let replace = match best {
                None => true,
                Some((_, _, best_span)) => span < best_span,
            };
            if replace {
                best = Some((left, right, span));
            }
        }
    }

    if let Some((left, right, span)) = best {
        let core = &cases[left..n - right];
        let core_lo = core[0].0;
        let core_hi = core[core.len() - 1].0;
        let mut outliers = Vec::with_capacity(left + right);
        outliers.extend_from_slice(&cases[..left]);
        outliers.extend_from_slice(&cases[n - right..]);
        let mut targets = vec![default; span as usize];
        for &(k, tgt) in core {
            let idx = (i128::from(k) - i128::from(core_lo)) as usize;
            targets[idx] = tgt;
        }
        SwitchJumpTableData {
            core_lo,
            core_hi,
            outliers,
            targets,
            default,
        }
    } else {
        SwitchJumpTableData {
            core_lo: 0,
            core_hi: -1,
            outliers: cases,
            targets: Vec::new(),
            default,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ModuleCtx, compile_module};
    use wz_ir::{
        AtomicOrder, FunctionBuilder, FunctionMeta, ICmpPred, InstFlags, Module, verify_module,
    };
    use wz_target::{CallingConv, TargetSpec};

    fn lower_and_compile(m: &Module) -> LoweredFunc {
        verify_module(m).expect("test IR must verify");
        let n_funcs = m.func_index.len();
        let n_data = m.data_objects.len();
        let func_syms: Vec<SymRef> = (0..n_funcs as u32).map(SymRef).collect();
        let data_syms: Vec<SymRef> = ((n_funcs as u32)..((n_funcs + n_data) as u32))
            .map(SymRef)
            .collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &data_syms,
            extern_data: &[],
            first_free_sym: (n_funcs + n_data) as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        };
        let mi = ModuleInfo::new(
            m,
            func_syms.clone(),
            data_syms.clone(),
            Vec::new(),
            ctx.first_free_sym,
        )
        .with_pic(true);
        let lowered = lower_function(&mi, &m.functions[0]).expect("lower_function");
        let _compiled = compile_module(m, &ctx).expect("compile_module");
        lowered
    }

    #[test]
    fn dce_eliminates_dead_folded_lea_and_scaled_shift() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::SysV64,
        );
        let fid = m.define_function("folded_mem", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (p_base, p_idx) = (f.params[0], f.params[1]);
        {
            let mut b = FunctionBuilder::new(f);
            let slot = b.create_slot(32, 8);
            b.switch_to_block(bb);
            let s_off = {
                let base_slot = b.addr_of_slot(slot);
                let disp = b.const_int(TypeId::I64, 16);
                b.ptr_offset(base_slot, disp)
            };
            let shift3 = b.const_int(TypeId::I64, 3);
            let scaled = b.binop(Opcode::Shl, InstFlags::NONE, p_idx, shift3);
            let elem_ptr = b.ptr_offset(p_base, scaled);
            let v = b.load(elem_ptr, TypeId::I64, 8);
            b.store(s_off, v, 8);
            let loaded = b.load(s_off, TypeId::I64, 8);
            b.ret(&[loaded]);
        }

        let lowered = lower_and_compile(&m);
        assert!(
            !lowered.vcode.insts.iter().any(|mi| matches!(
                mi.kind,
                MKind::LeaSlot { .. }
                    | MKind::LeaMem { .. }
                    | MKind::AluRI {
                        op: AluOp::Shl,
                        ..
                    }
            )),
            "dead folded LeaSlot/LeaMem/Shl must be eliminated: {:?}",
            lowered.vcode.insts
        );
    }

    #[test]
    fn dce_preserves_flag_producing_overflow_add_and_atomic_addr() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        // Unused sum from AddOverflow: only overflow flag is returned!
        {
            let mut m = Module::new(target);
            let sig = Signature::new(
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I1],
                CallingConv::SysV64,
            );
            let fid = m.define_function("ovf_only", sig, Some(FunctionMeta::new(target.features)));
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let (a, b_v) = (f.params[0], f.params[1]);
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(bb);
            let pair = b.int_overflow(Opcode::AddOverflow, true, a, b_v);
            let ovf = b.extract_result(pair, 1);
            b.ret(&[ovf]);

            let lowered = lower_and_compile(&m);
            assert!(
                lowered.vcode.insts.iter().any(|mi| matches!(
                    mi.kind,
                    MKind::AluRR {
                        op: AluOp::Add,
                        ..
                    }
                )),
                "flag-producing Add before SetCc must not be DCE'd: {:?}",
                lowered.vcode.insts
            );
        }
        // AtomicLoad preserves LeaSlot / LeaMem if needed
        {
            let mut m = Module::new(target);
            let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::SysV64);
            let fid = m.define_function("atomic_slot", sig, Some(FunctionMeta::new(target.features)));
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let p0 = f.params[0];
            {
                let mut b = FunctionBuilder::new(f);
                let slot = b.create_slot(16, 8);
                b.switch_to_block(bb);
                let s_addr = b.addr_of_slot(slot);
                let c8 = b.const_int(TypeId::I64, 8);
                let p = b.ptr_offset(s_addr, c8);
                b.store(p, p0, 8);
                let v = b.atomic_load(p, TypeId::I64, 8, AtomicOrder::Acquire);
                b.ret(&[v]);
            }
            let _ = lower_and_compile(&m);
        }
    }

    #[test]
    fn fused_icmp_select_with_intervening_sub_emits_cmp_cmov_only() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::SysV64,
        );
        let fid = m.define_function("wrap_idx", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let x = f.params[0];
        let cap = f.params[1];
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let cmp = b.icmp(ICmpPred::Uge, x, cap);
        let wrapped = b.sub(x, cap);
        let res = b.select(cmp, wrapped, x);
        b.ret(&[res]);

        let lowered = lower_and_compile(&m);
        assert!(
            lowered.vcode.insts.iter().any(|mi| matches!(
                mi.kind,
                MKind::CmovCc {
                    cc: Cc::Ae,
                    size: GprSize::B64
                }
            )),
            "expected fused CmovCc(Ae): {:?}",
            lowered.vcode.insts
        );
        assert!(
            !lowered
                .vcode
                .insts
                .iter()
                .any(|mi| matches!(mi.kind, MKind::SetCc { .. } | MKind::Test { .. })),
            "must not emit SetCc or Test for fused Select: {:?}",
            lowered.vcode.insts
        );
    }

    #[test]
    fn fused_select_i128_and_f64_verify_and_elide_setcc_test() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        // i128 select with fused ICmp
        {
            let mut m = Module::new(target);
            let sig = Signature::new(
                vec![TypeId::I64, TypeId::I64, TypeId::I128, TypeId::I128],
                vec![TypeId::I128],
                CallingConv::SysV64,
            );
            let fid = m.define_function("sel_i128", sig, Some(FunctionMeta::new(target.features)));
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let (a, b_v, t, fv) = (f.params[0], f.params[1], f.params[2], f.params[3]);
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(bb);
            let cmp = b.icmp(ICmpPred::Slt, a, b_v);
            let res = b.select(cmp, t, fv);
            b.ret(&[res]);

            let lowered = lower_and_compile(&m);
            let cmov_count = lowered
                .vcode
                .insts
                .iter()
                .filter(|mi| matches!(mi.kind, MKind::CmovCc { cc: Cc::L, .. }))
                .count();
            assert_eq!(cmov_count, 2, "expected 2 fused CmovCc(L) for i128");
            assert!(
                !lowered
                    .vcode
                    .insts
                    .iter()
                    .any(|mi| matches!(mi.kind, MKind::SetCc { .. } | MKind::Test { .. })),
                "must not emit SetCc or Test for fused i128 Select"
            );
        }
        // f64 select with fused FCmp
        {
            let mut m = Module::new(target);
            let sig = Signature::new(
                vec![TypeId::F64, TypeId::F64, TypeId::F64, TypeId::F64],
                vec![TypeId::F64],
                CallingConv::SysV64,
            );
            let fid = m.define_function("sel_f64", sig, Some(FunctionMeta::new(target.features)));
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let (a, b_v, t, fv) = (f.params[0], f.params[1], f.params[2], f.params[3]);
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(bb);
            let cmp = b.fcmp(FCmpPred::Ogt, a, b_v);
            let res = b.select(cmp, t, fv);
            b.ret(&[res]);

            let lowered = lower_and_compile(&m);
            assert!(
                lowered
                    .vcode
                    .insts
                    .iter()
                    .any(|mi| matches!(mi.kind, MKind::CmovCc { cc: Cc::A, .. })),
                "expected fused CmovCc(A) for f64 select: {:?}",
                lowered.vcode.insts
            );
            assert!(
                !lowered
                    .vcode
                    .insts
                    .iter()
                    .any(|mi| matches!(mi.kind, MKind::SetCc { .. } | MKind::Test { .. })),
                "must not emit SetCc or Test for fused f64 Select"
            );
        }
    }

    #[test]
    fn folds_only_single_use_increments_at_the_same_address() {
        for (same_addr, return_sum) in [(true, false), (false, false), (true, true)] {
            let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
            let mut m = Module::new(target);
            let sig = Signature::new(
                vec![TypeId::PTR, TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::SysV64,
            );
            let fid = m.define_function("inc", sig, Some(FunctionMeta::new(target.features)));
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let src = f.params[0];
            let dst = if same_addr { src } else { f.params[1] };
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(bb);
            let old = b.load(src, TypeId::I64, 8);
            let one = b.const_int(TypeId::I64, 1);
            let sum = b.add(old, one);
            b.store(dst, sum, 8);
            b.ret(&[if return_sum { sum } else { one }]);
            let lowered = lower_and_compile(&m);
            let folded = lowered.vcode.insts.iter().any(|mi| {
                matches!(
                    mi.kind,
                    MKind::IncMem {
                        size: GprSize::B64,
                        ..
                    }
                )
            });
            assert_eq!(folded, same_addr && !return_sum);
        }
    }

    #[test]
    fn folds_const_interleaved_cmp_mem_imm_sext_load_and_trunc_store() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        // 1. Load(i32) -> ConstInt(-1) -> ICmp(eq) folds into CmpMemImm(B32, -1).
        // 2. Trunc(i64 -> i32) -> Store(i32) folds directly into Store(B32) with no MovExtend copy.
        // 3. Load(i32) -> SExt(i64) folds into Load(B32, signed: true).
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::SysV64,
        );
        let fid = m.define_function("folded_i32_ops", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let bb0 = f.create_block();
        let bb_t = f.create_block();
        let bb_f = f.create_block();
        let (base, idx, val64) = (f.params[0], f.params[1], f.params[2]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb0);
        let c4 = b.const_int(TypeId::I64, 4);
        let off = b.binop(Opcode::Mul, InstFlags::NONE, idx, c4);
        let ptr = b.ptr_offset(base, off);
        let ld = b.load(ptr, TypeId::I32, 4);
        let neg1 = b.const_int(TypeId::I32, u32::MAX as u128);
        let eq = b.icmp(ICmpPred::Eq, ld, neg1);
        b.branch(eq, bb_t, bb_f);
        b.switch_to_block(bb_t);
        let tr = b.cast(Opcode::Trunc, val64, TypeId::I32);
        b.store(ptr, tr, 4);
        b.ret(&[val64]);
        b.switch_to_block(bb_f);
        let ld2 = b.load(ptr, TypeId::I32, 4);
        let sx = b.cast(Opcode::SExt, ld2, TypeId::I64);
        b.ret(&[sx]);

        let lowered = lower_and_compile(&m);
        assert!(
            lowered.vcode.insts.iter().any(|mi| matches!(
                mi.kind,
                MKind::CmpMemImm {
                    size: GprSize::B32,
                    imm: -1,
                    ..
                }
            )),
            "expected CmpMemImm(B32, -1) across intervening ConstInt: {:?}",
            lowered.vcode.insts
        );
        assert!(
            lowered.vcode.insts.iter().any(|mi| matches!(
                mi.kind,
                MKind::Load {
                    size: GprSize::B32,
                    signed: true,
                    ..
                }
            )),
            "expected signed Load(B32) for SExt(Load): {:?}",
            lowered.vcode.insts
        );
        assert!(
            !lowered
                .vcode
                .insts
                .iter()
                .any(|mi| matches!(mi.kind, MKind::MovExtend { .. })),
            "expected Trunc+Store and Load+SExt to elide MovExtend: {:?}",
            lowered.vcode.insts
        );
    }

    #[test]
    fn cmp_mem_imm_inline_fill_and_early_load_hoist_verify() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        // 1. Load + ICmp(load, -1) folds into CmpMemImm.
        {
            let mut m = Module::new(target);
            let sig = Signature::new(
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::SysV64,
            );
            let fid = m.define_function("cmp_mem", sig, Some(FunctionMeta::new(target.features)));
            let f = m.defined_func_mut(fid).unwrap();
            let bb0 = f.create_block();
            let bb_t = f.create_block();
            let bb_f = f.create_block();
            let (base, idx) = (f.params[0], f.params[1]);
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(bb0);
            let c8 = b.const_int(TypeId::I64, 8);
            let neg1 = b.const_int(TypeId::I64, u64::MAX as u128);
            let off = b.binop(Opcode::Mul, InstFlags::NONE, idx, c8);
            let ptr = b.ptr_offset(base, off);
            let val = b.load(ptr, TypeId::I64, 8);
            let eq = b.icmp(ICmpPred::Eq, val, neg1);
            b.branch(eq, bb_t, bb_f);
            b.switch_to_block(bb_t);
            let one = b.const_int(TypeId::I64, 1);
            b.ret(&[one]);
            b.switch_to_block(bb_f);
            let zero = b.const_int(TypeId::I64, 0);
            b.ret(&[zero]);

            let lowered = lower_and_compile(&m);
            assert!(
                lowered
                    .vcode
                    .insts
                    .iter()
                    .any(|mi| matches!(mi.kind, MKind::CmpMemImm { imm: -1, .. })),
                "expected CmpMemImm(-1): {:?}",
                lowered.vcode.insts
            );
        }

        // 2. Dynamic Memset lowers to InlineFillDyn and compiles cleanly.
        {
            let mut m = Module::new(target);
            let sig = Signature::new(
                vec![TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::SysV64,
            );
            let fid = m.define_function("fill_dyn", sig, Some(FunctionMeta::new(target.features)));
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let (dst, len) = (f.params[0], f.params[1]);
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(bb);
            let byte = b.const_int(TypeId::I8, 0xff);
            b.memset(dst, byte, len, 8, false);
            b.ret(&[]);

            let lowered = lower_and_compile(&m);
            assert!(
                lowered
                    .vcode
                    .insts
                    .iter()
                    .any(|mi| matches!(mi.kind, MKind::InlineFillDyn { byte: Some(0xff) })),
                "expected InlineFillDyn(Some(0xff)): {:?}",
                lowered.vcode.insts
            );
        }

        // 3. Early pure-load hoisting moves load(buf[head]) ahead of wrap_add(head, 1).
        {
            let mut m = Module::new(target);
            let sig = Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::SysV64,
            );
            let fid = m.define_function("pop_hoist", sig, Some(FunctionMeta::new(target.features)));
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let [buf, head, cap] = [f.params[0], f.params[1], f.params[2]];
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(bb);
            let h1 = {
                let one = b.const_int(TypeId::I64, 1);
                b.add(head, one)
            };
            let wrapped = {
                let diff = b.sub(h1, cap);
                let ge = b.icmp(ICmpPred::Uge, h1, cap);
                b.select(ge, diff, h1)
            };
            let loaded = {
                let stride = b.const_int(TypeId::I64, 8);
                let off = b.binop(Opcode::Mul, InstFlags::NONE, head, stride);
                let elem = b.ptr_offset(buf, off);
                b.load(elem, TypeId::I64, 8)
            };
            let total = b.add(loaded, wrapped);
            b.ret(&[total]);

            let lowered = lower_and_compile(&m);
            let load_pos = lowered
                .vcode
                .insts
                .iter()
                .position(|mi| matches!(mi.kind, MKind::Load { .. }))
                .expect("expected Load");
            let cmov_pos = lowered
                .vcode
                .insts
                .iter()
                .position(|mi| matches!(mi.kind, MKind::CmovCc { .. }))
                .expect("expected CmovCc");
            assert!(
                load_pos < cmov_pos,
                "pure Load should be hoisted before wrap_add CmovCc: load={load_pos}, cmov={cmov_pos}"
            );
        }
    }

    #[test]
    fn r10_allocatable_switch_clobber_and_hot_latch_diamond_verify() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        // Verify R10 is allocatable in SysV64 and Win64 environments.
        let feats = wz_target::X86_64Features::default();
        let sysv = crate::regs::sysv64_env(feats, false);
        let win64 = crate::regs::win64_env(feats, false);
        assert!(
            !sysv.reserved.contains(preg_gpr(Gpr::R10)),
            "R10 must be allocatable on SysV64"
        );
        assert!(
            !win64.reserved.contains(preg_gpr(Gpr::R10)),
            "R10 must be allocatable on Win64"
        );

        // Dense switch jump table with live values across the switch verifies under regalloc.
        {
            let mut m = Module::new(target);
            let sig = Signature::new(
                vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::SysV64,
            );
            let fid = m.define_function("sw_r10", sig, Some(FunctionMeta::new(target.features)));
            let f = m.defined_func_mut(fid).unwrap();
            let bb0 = f.create_block();
            let bbs: Vec<_> = (0..5).map(|_| f.create_block()).collect();
            let bb_def = f.create_block();
            let (disc, x, y, z) = (f.params[0], f.params[1], f.params[2], f.params[3]);
            let mut b = FunctionBuilder::new(f);
            b.switch_to_block(bb0);
            let cases: Vec<(u128, wz_ir::BlockId)> = bbs
                .iter()
                .enumerate()
                .map(|(i, &bb)| (i as u128, bb))
                .collect();
            b.switch(disc, bb_def, cases);
            for (i, &bb) in bbs.iter().enumerate() {
                b.switch_to_block(bb);
                let c = b.const_int(TypeId::I64, i as u128);
                let t0 = b.add(x, y);
                let t1 = b.add(t0, z);
                let t2 = b.add(t1, c);
                b.ret(&[t2]);
            }
            b.switch_to_block(bb_def);
            let t0 = b.sub(x, y);
            let t1 = b.add(t0, z);
            b.ret(&[t1]);

            let _ = lower_and_compile(&m);
        }

        // Loop with diamond (B -> T1 -> cold_grow -> T2 -> L -> hdr) compiles cleanly
        // through hot-latch promotion and loop rotation.
        {
            let mut m = Module::new(target);
            let sig = Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::SysV64,
            );
            let fid = m.define_function("hot_latch", sig, Some(FunctionMeta::new(target.features)));
            let f = m.defined_func_mut(fid).unwrap();
            let [bb_entry, bb_hdr, bb_body, bb_t1, bb_cold, bb_t2, bb_latch, bb_exit] =
                std::array::from_fn(|_| f.create_block());
            let [arr, n, out] = [f.params[0], f.params[1], f.params[2]];
            let mut b = FunctionBuilder::new(f);

            b.switch_to_block(bb_entry);
            let init_zero = b.const_int(TypeId::I64, 0);
            let step = b.const_int(TypeId::I64, 1);
            b.jump(bb_hdr);

            b.switch_to_block(bb_hdr);
            let (idx_phi, idx) = b.phi(TypeId::I64, &[(bb_entry, init_zero)]);
            let (acc_phi, acc) = b.phi(TypeId::I64, &[(bb_entry, init_zero)]);
            let done = b.icmp(ICmpPred::Eq, idx, n);
            b.branch(done, bb_exit, bb_body);

            b.switch_to_block(bb_body);
            let elem_ptr = {
                let stride = b.const_int(TypeId::I64, 8);
                let byte_off = b.binop(Opcode::Mul, InstFlags::NONE, idx, stride);
                b.ptr_offset(arr, byte_off)
            };
            let is_unvis = {
                let cur = b.load(elem_ptr, TypeId::I64, 8);
                let sentinel = b.const_int(TypeId::I64, u64::MAX as u128);
                b.icmp(ICmpPred::Eq, cur, sentinel)
            };
            b.branch(is_unvis, bb_t1, bb_latch);

            b.switch_to_block(bb_t1);
            b.store(elem_ptr, acc, 8);
            let limit = b.const_int(TypeId::I64, 100);
            let at_cap = b.icmp(ICmpPred::Eq, acc, limit);
            b.branch(at_cap, bb_cold, bb_t2);

            b.switch_to_block(bb_cold);
            b.store(out, acc, 8);
            b.jump(bb_t2);

            b.switch_to_block(bb_t2);
            let bumped = b.add(acc, step);
            b.jump(bb_latch);

            b.switch_to_block(bb_latch);
            let (_, merged_acc) = b.phi(TypeId::I64, &[(bb_body, acc), (bb_t2, bumped)]);
            let next_idx = b.add(idx, step);
            b.jump(bb_hdr);

            b.add_phi_incoming(idx_phi, bb_latch, next_idx);
            b.add_phi_incoming(acc_phi, bb_latch, merged_acc);

            b.switch_to_block(bb_exit);
            b.ret(&[acc]);

            let _ = lower_and_compile(&m);
        }
    }
}
