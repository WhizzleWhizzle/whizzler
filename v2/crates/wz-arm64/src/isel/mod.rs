//! Instruction selection: `wz_ir::Function` → [`VCode`].
//!
//! Value representation:
//! - `i1..=i64`, `ptr`: one 64-bit GPR vreg, **canonically zero-extended** from the
//!   value's width (every producer masks; consumers rely on it, e.g. unsigned
//!   compares, `udiv`, zero-extension casts and narrow stores are free).
//! - `i128`: two GPR vregs (low, high).
//! - `f32`/`f64`: one vector-class vreg holding the scalar in its low bits.
//! - pairs `(T0, T1)`: the parts of `T0` followed by those of `T1`.
//! - integer / float constants (and `undef`/`poison`, materialized as zero) are
//!   rematerialized at every use, so they never occupy a register across blocks.
//!
//! Anything else (SIMD vectors, `f16`/`f128`, EH, inline asm, ...) fails closed.

pub(crate) mod asm;
mod asm_neon_ext;
mod asm_neon_ldst;
mod call;
mod float;
mod int;
mod mem;
mod simd;

pub(crate) use simd::match_vec_movi_bytes;

use wz_ir::{
    AsmOperandKind, AtomicOrder, BlockId, DataSection, EhAux, EhClause, FuncEntry, Function,
    GlobalRef, Inst, InstId, Module, Opcode, TypeId, ValueFlags, ValueId,
};
use wz_regalloc::{Constraint, Operand, PReg, RegClass, RematKind, VReg};
use wz_target::{Arm64Features, CpuFeatures, ObjectFormat, Os};

use crate::abi::{self, Part, type_parts};
use crate::cfg::{self, MachCfg};
use crate::enc::{
    A64Inst, AddSubOp, CarryOp, Cond, CondSelOp, FpSize, Gpr, LogicImmOp, LogicOp, Size, SymRef,
};
use crate::unwind::ItaniumLpDesc;
use crate::vcode::{
    JumpTableData, MBlock, MKind, OpList, SwitchChainData, VBlock, VCode, VInst, def_fixed,
};
use crate::{CodegenError, FxHashMap, ModuleCtx};

/// A frame object (IR stack slot or backend temporary).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameObj {
    pub size: u32,
    pub align: u32,
}

/// A lowered function ready for register allocation.
#[derive(Clone, Debug)]
pub struct Lowered {
    pub vcode: VCode,
    pub frame_objs: Vec<FrameObj>,
    /// Bytes of outgoing stack-argument area.
    pub out_args: u32,
    /// Landing-pad entry machine blocks (unwind targets of `invoke`) and the IR
    /// block holding their `LandingPad` instruction.
    pub landing_pads: Vec<(MBlock, BlockId)>,
    /// Itanium EH personality symbol for this function, if any `LandingPad` exists.
    pub itanium_personality: Option<SymRef>,
    /// Per-IR-block landing-pad descriptors (`is_cleanup` + catch clauses).
    pub itanium_landing_pads: Vec<(BlockId, ItaniumLpDesc)>,
    /// `true` if the lowered function contains any call (`Call`, `Invoke`, `Tlv`, or helper).
    pub has_calls: bool,
    /// `true` if the lowered function contains any `InlineAsm`.
    pub has_inline_asm: bool,
    /// `true` if a frame pointer is forced for this function.
    pub force_fp: bool,
    /// `true` if this function uses `CallingConv::Naked` (no prologue, epilogue,
    /// entry arg lowering, patchable padding, or trailing `unreachable` trap).
    pub is_naked: bool,
}

/// Work performed at the head of a machine block before its IR instructions.
#[derive(Clone, Debug)]
pub(crate) enum EntryAction {
    /// Results of the `invoke` that ends the (single) predecessor.
    CallResults {
        rets: Vec<Vec<PReg>>,
        ret_tys: Vec<TypeId>,
        ret_exts: Vec<wz_ir::AbiExt>,
        result: Option<ValueId>,
    },
    /// Landing-pad entry: `x0` = exception object, `x1` = selector.
    LandingPad { pad: BlockId },
}

/// A runtime helper symbol.
#[derive(Clone, Debug)]
pub struct Helper {
    pub name: &'static str,
    pub sym: SymRef,
    /// The module already declares/defines a function with this name.
    pub declared_by_module: bool,
}

/// Runtime helpers the backend may call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HelperId {
    Memcpy = 0,
    Memmove,
    Memset,
    Chkstk,
    Muloti4,
    Divti3,
    Udivti3,
    Modti3,
    Umodti3,
    Fmod,
    Fmodf,
    Floattidf,
    Floatuntidf,
    Floattisf,
    Floatuntisf,
    Fixdfti,
    Fixunsdfti,
    Fixsfti,
    Fixunssfti,
    UnwindResume,
}

const HELPER_NAMES: [&str; 20] = [
    "memcpy",
    "memmove",
    "memset",
    "__chkstk_darwin",
    "__muloti4",
    "__divti3",
    "__udivti3",
    "__modti3",
    "__umodti3",
    "fmod",
    "fmodf",
    "__floattidf",
    "__floatuntidf",
    "__floattisf",
    "__floatuntisf",
    "__fixdfti",
    "__fixunsdfti",
    "__fixsfti",
    "__fixunssfti",
    "_Unwind_Resume",
];

/// Module-wide lowering context.
pub struct ModuleInfo<'a> {
    pub m: &'a Module,
    pub func_syms: &'a [SymRef],
    pub data_syms: &'a [SymRef],
    pub extern_data: &'a [bool],
    pub pic: bool,
    pub helpers: Vec<Helper>,
    /// Module-local frameless `__wz_copy_dyn_32` helper symbol when not in JIT/patchable mode.
    pub copy_dyn_32_sym: Option<SymRef>,
    /// Verified byte alignment of defined non-extern, non-weak/linkonce/common data symbols
    /// keyed by `SymRef::0`, used to guard `adrp+add+ldr/str -> adrp+ldr/str [xN, #:lo12:sym]`
    /// fusion on Mach-O/ELF ARM64 (`ARM64_RELOC_PAGEOFF12` requires `align >= access_size`).
    pub data_sym_aligns: FxHashMap<u32, u32>,
    pub next_free_sym: u32,
}

impl<'a> ModuleInfo<'a> {
    pub fn new(m: &'a Module, ctx: &ModuleCtx<'a>) -> Self {
        let mut next = ctx.first_free_sym;
        let chkstk_name = match m.target.os {
            Os::MacOs => "__chkstk_darwin",
            Os::Windows | Os::Linux => "__chkstk",
        };
        let mut found: [Option<wz_ir::FuncId>; HELPER_NAMES.len()] = [None; HELPER_NAMES.len()];
        let mut match_helper = |name: &str, fid: wz_ir::FuncId| {
            for (idx, &default_name) in HELPER_NAMES.iter().enumerate() {
                if found[idx].is_none() {
                    let wanted = if idx == HelperId::Chkstk as usize {
                        chkstk_name
                    } else {
                        default_name
                    };
                    if name == wanted {
                        found[idx] = Some(fid);
                        break;
                    }
                }
            }
        };
        for f in &m.functions {
            match_helper(&f.name, f.id);
        }
        for ext in &m.extern_funcs {
            match_helper(&ext.name, ext.id);
        }
        let helpers = HELPER_NAMES
            .iter()
            .enumerate()
            .map(|(idx, &default_name)| {
                let name = if idx == HelperId::Chkstk as usize {
                    chkstk_name
                } else {
                    default_name
                };
                match found[idx] {
                    Some(fid) => Helper {
                        name,
                        sym: ctx.func_syms[fid.index()],
                        declared_by_module: true,
                    },
                    None => {
                        let sym = SymRef(next);
                        next += 1;
                        Helper {
                            name,
                            sym,
                            declared_by_module: false,
                        }
                    }
                }
            })
            .collect();
        let copy_dyn_32_sym = if ctx.patchable_min_prefix == 0 {
            let sym = SymRef(next);
            next += 1;
            Some(sym)
        } else {
            None
        };
        let mut data_sym_aligns = FxHashMap::default();
        for (idx, d) in m.data_objects.iter().enumerate() {
            if ctx.extern_data.get(idx).copied().unwrap_or(false)
                || d.section == wz_ir::DataSection::Tls
            {
                continue;
            }
            if matches!(
                d.linkage,
                wz_ir::Linkage::WeakAny
                    | wz_ir::Linkage::LinkOnceAny
                    | wz_ir::Linkage::WeakOdr
                    | wz_ir::Linkage::LinkOnceOdr
                    | wz_ir::Linkage::Common
                    | wz_ir::Linkage::AvailableExternally
            ) {
                continue;
            }
            if let Some(&sym) = ctx.data_syms.get(idx) {
                data_sym_aligns.insert(sym.0, d.align.max(1));
            }
        }
        Self {
            m,
            func_syms: ctx.func_syms,
            data_syms: ctx.data_syms,
            extern_data: ctx.extern_data,
            pic: ctx.pic,
            helpers,
            copy_dyn_32_sym,
            data_sym_aligns,
            next_free_sym: next,
        }
    }

    pub fn helper(&self, h: HelperId) -> SymRef {
        self.helpers[h as usize].sym
    }

    fn data_is_extern(&self, idx: usize) -> bool {
        self.extern_data.get(idx).copied().unwrap_or(false)
    }
}

#[derive(Clone, Debug)]
enum ValState {
    Unset,
    Reg1(VReg),
    Regs(Vec<VReg>),
    /// Single-part constant (bit pattern), materialized per use with zero heap allocation.
    Const1(Part, u64),
    /// Multi-part constant (bit patterns), materialized per use.
    Const(Vec<(Part, u64)>),
    /// Stack slot address, materialized lazily per using block at `-O0`.
    FrameAddr(u32),
    /// Global symbol address (non-TLS), materialized lazily per using block at `-O0`.
    SymAddr { sym: SymRef, got: bool },
}

type HoistedVConstsPlan = FxHashMap<MBlock, Vec<([u8; 16], Vec<MBlock>)>>;
type HoistedVConsts = FxHashMap<[u8; 16], Vec<(MBlock, VReg, Vec<MBlock>)>>;

pub(crate) struct Lower<'a> {
    pub mi: &'a ModuleInfo<'a>,
    pub f: &'a Function,
    pub cfg: MachCfg,
    pub vc: VCode,
    pub is_o0: bool,
    /// Per-block cache of lazily materialized `FrameAddr`/`SymAddr` vregs at `-O0`.
    block_remat_cache: Vec<(ValueId, VReg)>,
    /// Per-block CSE cache of `VConst` 16-byte vector constants (cleared on block switch, calls,
    /// and vec-clobbering inline asm).
    pub(super) block_vconst_cache: Vec<([u8; 16], VReg)>,
    vals: Vec<ValState>,
    uses: Vec<u32>,
    /// `ICmp` results consumed only by the branch that ends their own block.
    fused: Vec<bool>,
    /// Non-constant `PtrOffset` / `Add` values whose every use across reachable blocks is the
    /// address operand of a scalar `Load`/`Store` (safe to fold cross-block so DCE kills them).
    pub(crate) reg_off_mem_only: Vec<bool>,
    /// Values defined in a block that also have a `PtrOffset(_, const)` or non-foldable
    /// sibling use in that same block (multi-use `PtrOffset`/`Add` should stay materialized
    /// so paired loads/stores can share the base address).
    pub(crate) reg_off_no_same_block_fold: Vec<bool>,
    /// `i8`/`i16` values whose every use across reachable blocks ignores upper bits
    /// (e.g. `Store` value, same-width `Add`/`Sub`/`Mul`, or narrower `Trunc`), so
    /// redundant subword `and #0xff`/`#0xffff` masks can be elided.
    pub(crate) low_bits_only: Vec<bool>,
    /// `v16i8` `VecMovemask` results (and their widening `ZExt`s) whose every live use
    /// across reachable blocks is `ICmp(Eq|Ne, _, 0)` or `Ctz`, allowing them to share a
    /// single 64-bit 4-bit-per-lane `shrn.8b + fmov x` representation cross-block.
    pub(crate) shrn_movemask_vals: Vec<bool>,
    /// Multi-instruction (`cost >= 2`) non-zero `u64` constants used inside non-cold loops,
    /// keyed by the dominating machine block (loop preheader / common dominator) where each
    /// constant should be hoisted.
    hoisted_imms_plan: FxHashMap<MBlock, Vec<u64>>,
    /// Pre-materialized hoisted constant `u64 -> (def_mblock, VReg)` (only reused in blocks
    /// strictly dominated by `def_mblock`).
    hoisted_imms: FxHashMap<u64, (MBlock, VReg)>,
    /// Loop-invariant constant 16-byte vector patterns (`ConstVec` / `VecSplat(const)`)
    /// keyed by dominating machine block where each constant should be hoisted, along with
    /// the exact verified vec-clobber-free loop `use_blocks`.
    hoisted_vconsts_plan: HoistedVConstsPlan,
    /// Pre-materialized hoisted vector constants `[u8; 16] -> [(def_mblock, VReg, use_blocks)]`.
    hoisted_vconsts: HoistedVConsts,
    pub frame_objs: Vec<FrameObj>,
    pub out_args: u32,
    ret_regs: Vec<Vec<PReg>>,
    /// Machine block being lowered.
    cur: MBlock,
    /// Pending block-head actions (keyed by machine block).
    entry_actions: FxHashMap<MBlock, Vec<EntryAction>>,
    /// Landing pads entered directly (single unwind edge): IR block -> (exn, sel).
    lp_direct: FxHashMap<u32, (VReg, VReg)>,
    /// Landing pads entered through split edges: IR block -> 16-byte frame object
    /// receiving (exn, sel) from every edge.
    lp_objs: FxHashMap<u32, u32>,
    landing_pads: Vec<(MBlock, BlockId)>,
    itanium_personality: Option<SymRef>,
    itanium_landing_pads: Vec<(BlockId, ItaniumLpDesc)>,
    /// Enabled AArch64 ISA features for this function (`lse`, `neon`, etc.).
    pub features: Arm64Features,
    /// Current IR instruction raw id while lowering block instructions (for debug line tables).
    cur_ir_inst: Option<u32>,
    /// Multi-output `InlineAsm` results (`TypeId::TOKEN`) mapped to their per-output VRegs.
    pub(crate) multi_results: FxHashMap<ValueId, Vec<VReg>>,
    /// Whether 128-bit vector values exist (calls then also clobber `v8..=v15`,
    /// whose upper halves are not preserved by AAPCS64).
    pub has_v128: bool,
    /// Active backend optimization level.
    pub opt_level: wz_target::OptLevel,
    /// Count of reachable non-cold, non-volatile dynamic `Opcode::Memcpy` sites.
    pub(crate) dyn_memcpy_count: u32,
    /// Tracks the most recent scalar `ICmp` in the current basic block whose NZCV flags may
    /// still be live: `(cond_val, cc, vc_insts_len_after_emit)`. Reset to `None` at every
    /// basic block start; reused only after scanning `self.vc.insts[vc_len..]` to confirm
    /// every intervening instruction strictly preserves NZCV.
    live_flags_state: Option<(ValueId, Cond, usize)>,
}

/// Reusable per-worker scratch buffers for instruction selection (`Lower` + `Lowered`).
#[derive(Default)]
pub struct LowerScratch {
    cfg: MachCfg,
    cfg_scratch: cfg::CfgScratch,
    vc: VCode,
    block_remat_cache: Vec<(ValueId, VReg)>,
    block_vconst_cache: Vec<([u8; 16], VReg)>,
    vals: Vec<ValState>,
    uses: Vec<u32>,
    fused: Vec<bool>,
    reg_off_mem_only: Vec<bool>,
    reg_off_no_same_block_fold: Vec<bool>,
    low_bits_only: Vec<bool>,
    shrn_movemask_vals: Vec<bool>,
    hoisted_imms_plan: FxHashMap<MBlock, Vec<u64>>,
    hoisted_imms: FxHashMap<u64, (MBlock, VReg)>,
    hoisted_vconsts_plan: HoistedVConstsPlan,
    hoisted_vconsts: HoistedVConsts,
    frame_objs: Vec<FrameObj>,
    entry_actions: FxHashMap<MBlock, Vec<EntryAction>>,
    lp_direct: FxHashMap<u32, (VReg, VReg)>,
    lp_objs: FxHashMap<u32, u32>,
    landing_pads: Vec<(MBlock, BlockId)>,
    itanium_landing_pads: Vec<(BlockId, ItaniumLpDesc)>,
    multi_results: FxHashMap<ValueId, Vec<VReg>>,
}

impl LowerScratch {
    /// Recycles `Lowered` buffers back into `self` for the next function.
    pub fn recycle(&mut self, mut lowered: Lowered) {
        lowered.vcode.insts.clear();
        lowered.vcode.ops.clear();
        lowered.vcode.blocks.clear();
        lowered.vcode.classes.clear();
        lowered.vcode.remat.clear();
        lowered.vcode.remat_tables.frame.clear();
        lowered.vcode.remat_tables.sym.clear();
        lowered.vcode.vconsts.clear();
        self.vc = lowered.vcode;
        lowered.frame_objs.clear();
        self.frame_objs = lowered.frame_objs;
        lowered.landing_pads.clear();
        self.landing_pads = lowered.landing_pads;
        lowered.itanium_landing_pads.clear();
        self.itanium_landing_pads = lowered.itanium_landing_pads;
    }
}

#[allow(dead_code)]
pub fn lower_function(mi: &ModuleInfo<'_>, f: &Function) -> Result<Lowered, CodegenError> {
    lower_function_with_opt(mi, f, wz_target::OptLevel::Default)
}

#[allow(dead_code)]
pub fn lower_function_with_opts(
    mi: &ModuleInfo<'_>,
    f: &Function,
    is_o0: bool,
) -> Result<Lowered, CodegenError> {
    lower_function_with_opt(
        mi,
        f,
        if is_o0 {
            wz_target::OptLevel::None
        } else {
            wz_target::OptLevel::Default
        },
    )
}

pub fn lower_function_with_opt(
    mi: &ModuleInfo<'_>,
    f: &Function,
    opt_level: wz_target::OptLevel,
) -> Result<Lowered, CodegenError> {
    let mut scratch = LowerScratch::default();
    lower_function_with_opt_and_scratch(mi, f, opt_level, &mut scratch)
}

pub fn lower_function_with_opt_and_scratch(
    mi: &ModuleInfo<'_>,
    f: &Function,
    opt_level: wz_target::OptLevel,
    scratch: &mut LowerScratch,
) -> Result<Lowered, CodegenError> {
    abi::check_cc(f.sig.calling_conv)?;
    if f.sig.variadic {
        return Err(CodegenError::unsupported("definition of a variadic function"));
    }
    let features = match f.meta.target_features {
        CpuFeatures::AArch64(feats) => feats,
        _ => {
            if mi.m.target.os == Os::MacOs {
                Arm64Features::apple_silicon()
            } else {
                Arm64Features::baseline()
            }
        }
    };
    let fast_o0 = matches!(opt_level, wz_target::OptLevel::None | wz_target::OptLevel::Less);
    let mut cfg = std::mem::take(&mut scratch.cfg);
    if let Err(err) =
        cfg::build_with_opt_and_scratch(f, opt_level, &mut cfg, &mut scratch.cfg_scratch)
    {
        scratch.cfg = cfg;
        return Err(err);
    }
    let ret_regs = match abi::plan_rets(&f.sig.returns) {
        Ok(r) => r,
        Err(err) => {
            scratch.cfg = cfg;
            return Err(err);
        }
    };
    let nv = if fast_o0 { 0 } else { f.values.len() };

    let mut vc = std::mem::take(&mut scratch.vc);
    vc.insts.clear();
    vc.ops.clear();
    vc.blocks.clear();
    vc.classes.clear();
    vc.remat.clear();
    vc.remat_tables.frame.clear();
    vc.remat_tables.sym.clear();
    vc.vconsts.clear();
    let est_insts = f.insts.len().saturating_mul(2).max(16);
    if vc.insts.capacity() < est_insts {
        vc.insts.reserve(est_insts);
    }
    let est_ops = est_insts.saturating_mul(3);
    if vc.ops.capacity() < est_ops {
        vc.ops.reserve(est_ops);
    }
    if vc.blocks.capacity() < cfg.blocks.len() {
        vc.blocks.reserve(cfg.blocks.len());
    }

    let mut block_remat_cache = std::mem::take(&mut scratch.block_remat_cache);
    block_remat_cache.clear();
    let mut block_vconst_cache = std::mem::take(&mut scratch.block_vconst_cache);
    block_vconst_cache.clear();
    let mut vals = std::mem::take(&mut scratch.vals);
    vals.clear();
    vals.resize(f.values.len(), ValState::Unset);
    let mut uses = std::mem::take(&mut scratch.uses);
    uses.clear();
    uses.resize(nv, 0);
    let mut fused = std::mem::take(&mut scratch.fused);
    fused.clear();
    fused.resize(nv, false);
    let mut reg_off_mem_only = std::mem::take(&mut scratch.reg_off_mem_only);
    reg_off_mem_only.clear();
    reg_off_mem_only.resize(nv, false);
    let mut reg_off_no_same_block_fold = std::mem::take(&mut scratch.reg_off_no_same_block_fold);
    reg_off_no_same_block_fold.clear();
    reg_off_no_same_block_fold.resize(nv, false);
    let mut low_bits_only = std::mem::take(&mut scratch.low_bits_only);
    low_bits_only.clear();
    low_bits_only.resize(nv, false);
    let mut shrn_movemask_vals = std::mem::take(&mut scratch.shrn_movemask_vals);
    shrn_movemask_vals.clear();
    shrn_movemask_vals.resize(nv, false);

    let mut hoisted_imms_plan = std::mem::take(&mut scratch.hoisted_imms_plan);
    hoisted_imms_plan.clear();
    let mut hoisted_imms = std::mem::take(&mut scratch.hoisted_imms);
    hoisted_imms.clear();
    let mut hoisted_vconsts_plan = std::mem::take(&mut scratch.hoisted_vconsts_plan);
    hoisted_vconsts_plan.clear();
    let mut hoisted_vconsts = std::mem::take(&mut scratch.hoisted_vconsts);
    hoisted_vconsts.clear();
    let mut entry_actions = std::mem::take(&mut scratch.entry_actions);
    entry_actions.clear();
    let mut lp_direct = std::mem::take(&mut scratch.lp_direct);
    lp_direct.clear();
    let mut lp_objs = std::mem::take(&mut scratch.lp_objs);
    lp_objs.clear();
    let mut multi_results = std::mem::take(&mut scratch.multi_results);
    multi_results.clear();

    let mut frame_objs = std::mem::take(&mut scratch.frame_objs);
    frame_objs.clear();
    frame_objs.extend(f.slots.iter().map(|s| FrameObj {
        size: s.size,
        align: s.align.max(1),
    }));
    let mut landing_pads = std::mem::take(&mut scratch.landing_pads);
    landing_pads.clear();
    let mut itanium_landing_pads = std::mem::take(&mut scratch.itanium_landing_pads);
    itanium_landing_pads.clear();

    let mut l = Lower {
        mi,
        f,
        cfg,
        vc,
        is_o0: fast_o0,
        block_remat_cache,
        block_vconst_cache,
        vals,
        uses,
        fused,
        reg_off_mem_only,
        reg_off_no_same_block_fold,
        low_bits_only,
        shrn_movemask_vals,
        hoisted_imms_plan,
        hoisted_imms,
        hoisted_vconsts_plan,
        hoisted_vconsts,
        frame_objs,
        out_args: 0,
        ret_regs,
        cur: 0,
        entry_actions,
        lp_direct,
        lp_objs,
        landing_pads,
        itanium_personality: None,
        itanium_landing_pads,
        features,
        cur_ir_inst: None,
        multi_results,
        has_v128: false,
        opt_level,
        dyn_memcpy_count: 0,
        live_flags_state: None,
    };
    l.has_v128 = function_has_v128(f);
    if !fast_o0 {
        l.count_uses();
    }
    let lower_res = l.lower_all();
    scratch.cfg = l.cfg;
    scratch.block_remat_cache = l.block_remat_cache;
    scratch.block_vconst_cache = l.block_vconst_cache;
    scratch.vals = l.vals;
    scratch.uses = l.uses;
    scratch.fused = l.fused;
    scratch.reg_off_mem_only = l.reg_off_mem_only;
    scratch.reg_off_no_same_block_fold = l.reg_off_no_same_block_fold;
    scratch.low_bits_only = l.low_bits_only;
    scratch.shrn_movemask_vals = l.shrn_movemask_vals;
    scratch.hoisted_imms_plan = l.hoisted_imms_plan;
    scratch.hoisted_imms = l.hoisted_imms;
    scratch.hoisted_vconsts_plan = l.hoisted_vconsts_plan;
    scratch.hoisted_vconsts = l.hoisted_vconsts;
    scratch.entry_actions = l.entry_actions;
    scratch.lp_direct = l.lp_direct;
    scratch.lp_objs = l.lp_objs;
    scratch.multi_results = l.multi_results;
    if let Err(err) = lower_res {
        scratch.vc = l.vc;
        scratch.frame_objs = l.frame_objs;
        scratch.landing_pads = l.landing_pads;
        scratch.itanium_landing_pads = l.itanium_landing_pads;
        return Err(err);
    }
    if !fast_o0 {
        l.vc.eliminate_dead_insts();
    }
    let has_calls = l.vc.insts.iter().any(|vi| vi.is_call);
    let has_inline_asm = l
        .vc
        .insts
        .iter()
        .any(|vi| matches!(vi.kind, MKind::InlineAsm(_)));
    Ok(Lowered {
        vcode: l.vc,
        frame_objs: l.frame_objs,
        out_args: l.out_args,
        landing_pads: l.landing_pads,
        itanium_personality: l.itanium_personality,
        itanium_landing_pads: l.itanium_landing_pads,
        has_calls,
        has_inline_asm,
        force_fp: false,
        is_naked: l.f.meta.calling_conv == wz_target::CallingConv::Naked
            || l.f.sig.calling_conv == wz_target::CallingConv::Naked,
    })
}

/// Integer width in bits of a scalar integer or pointer type.
pub(crate) fn int_bits(ty: TypeId) -> Option<u8> {
    if ty == TypeId::PTR { Some(64) } else { ty.int_bits() }
}

impl<'a> Lower<'a> {
    // ------------------------------------------------------------------ analysis

    fn count_uses(&mut self) {
        let f = self.f;
        for (b, _blk) in f.blocks.iter().enumerate() {
            let Some(mb) = self.cfg.ir_to_m[b] else {
                continue;
            };
            let is_cold = self.cfg.blocks[mb as usize].cold;
            for iid in f.block_insts(BlockId::from_usize(b)) {
                let inst = &f.insts[iid.index()];
                if !is_cold
                    && inst.op == Opcode::Memcpy
                    && !inst.flags.contains(wz_ir::InstFlags::VOLATILE)
                {
                    let ops = f.inst_raw_operands(inst);
                    if ops.len() >= 3 && self.ir_const_int(ValueId::new(ops[2])).is_none() {
                        self.dyn_memcpy_count = self.dyn_memcpy_count.saturating_add(1);
                    }
                }
                for_each_value_operand(f, inst, |v| {
                    if let Some(c) = self.uses.get_mut(v.index()) {
                        *c += 1;
                    }
                });
            }
        }
        self.compute_shrn_movemasks();
        // Bottom-up single-block DAG fusion (reverse block order so outer roots
        // claim inner single-use producers before children are visited):
        // - `ICmp` / `ccmp` (`And`/`Or` of two scalar `ICmp`s) into `Branch` or `cset`
        // - Bitfields (`ubfx`, `sbfx`, `bfi`, `extr`)
        // - Fast 4-bit-per-lane `shrn` movemask into `ICmp(Eq|Ne, m, 0)` / `Ctz(m)`
        let mut iids: Vec<InstId> = Vec::new();
        for (b, _) in f.blocks.iter().enumerate() {
            if self.cfg.ir_to_m[b].is_none() {
                continue;
            }
            let bb = BlockId::from_usize(b);
            iids.clear();
            iids.extend(f.block_insts(bb));
            for &iid in iids.iter().rev() {
                let inst = &f.insts[iid.index()];
                let res = inst.result;
                if res.is_valid() && self.fused[res.index()] {
                    continue;
                }
                let ops = f.inst_raw_operands(inst);
                match inst.op {
                    Opcode::Branch => {
                        if ops[1] == ops[2] {
                            continue;
                        }
                        let cond = ValueId::new(ops[0]);
                        self.try_fuse_cond(bb, cond, true);
                    }
                    Opcode::Select => {
                        if res.is_valid() && self.uses[res.index()] == 0 {
                            continue;
                        }
                        let cond = ValueId::new(ops[0]);
                        self.try_fuse_cond(bb, cond, false);
                        if ops.len() >= 3
                            && let Some((_, _, fused_arm, _, _)) = self.match_cond_sel_op(
                                bb,
                                cond,
                                ValueId::new(ops[1]),
                                ValueId::new(ops[2]),
                            )
                        {
                            self.fused[fused_arm.index()] = true;
                        }
                    }
                    Opcode::Add | Opcode::Sub => {
                        if res.is_valid() && self.uses[res.index()] == 0 {
                            continue;
                        }
                        if inst.op == Opcode::Add
                            && let Some(ac) = self.match_add_carry_cinc(bb, inst)
                        {
                            self.fused[ac.fused_icmp.index()] = true;
                            self.fused[ac.fused_zext.index()] = true;
                        } else if inst.op == Opcode::Add
                            && let Some(m) = self.match_bitfield_op(bb, inst)
                        {
                            for fv in m.fused_vals() {
                                self.fused[fv.index()] = true;
                            }
                        } else if ops.len() >= 2 {
                            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                            if let Some((is_sub, signed, mul_v, e1, e2, _, _, _, _, _)) =
                                self.match_vec_widening_mla(bb, inst.op, a, b)
                                && !(is_sub && !signed)
                            {
                                self.fused[mul_v.index()] = true;
                                if self.uses[e1.index()] == 1 && self.in_block(e1, bb) {
                                    self.fused[e1.index()] = true;
                                }
                                if self.uses[e2.index()] == 1 && self.in_block(e2, bb) {
                                    self.fused[e2.index()] = true;
                                }
                            } else if let Some((_, mul_v, _, _, _)) =
                                self.match_vec_mla_mls(bb, inst.op, a, b)
                            {
                                self.fused[mul_v.index()] = true;
                            } else if let Some((_, mul_v, _, _, _)) =
                                self.match_madd_msub(bb, inst.op, a, b)
                            {
                                self.fused[mul_v.index()] = true;
                            } else if let Some((sh_v, _, _, _, _)) =
                                self.match_shifted_alu(bb, inst.op, a, b)
                            {
                                self.fused[sh_v.index()] = true;
                            }
                        }
                    }
                    Opcode::PtrOffset => {
                        if res.is_valid() && self.uses[res.index()] == 0 {
                            continue;
                        }
                        if ops.len() >= 2
                            && let Some((_, _, sh_v)) =
                                self.match_ptr_offset_shift(bb, ValueId::new(ops[1]))
                        {
                            self.fused[sh_v.index()] = true;
                        }
                    }
                    Opcode::ICmp => {
                        if res.is_valid() && self.uses[res.index()] == 0 {
                            continue;
                        }
                        self.fuse_icmp_operands(bb, inst, false);
                    }
                    Opcode::Ctz => {
                        if ops.len() == 1
                            && let Some((m, _)) = self.match_shrn_movemask(bb, ValueId::new(ops[0]))
                        {
                            self.fused[m.index()] = true;
                        }
                    }
                    Opcode::And | Opcode::Or | Opcode::Xor | Opcode::LShr | Opcode::AShr => {
                        if res.is_valid() && self.uses[res.index()] == 0 {
                            continue;
                        }
                        if matches!(inst.op, Opcode::Or | Opcode::And)
                            && let Some(bm) = self.match_or_bitmask_inst(bb, inst)
                        {
                            for fv in bm.fused {
                                self.fused[fv.index()] = true;
                            }
                        } else if matches!(inst.op, Opcode::And | Opcode::Or)
                            && let Some(cc) = self.match_ccmp_inst(bb, inst)
                        {
                            self.fused[cc.c1.index()] = true;
                            self.fused[cc.c2.index()] = true;
                            if let Some(d1) = self.def_inst(cc.c1) {
                                self.fuse_icmp_operands(bb, d1, false);
                            }
                        } else if matches!(inst.op, Opcode::And | Opcode::Or | Opcode::LShr | Opcode::AShr)
                            && let Some(m) = self.match_bitfield_op(bb, inst)
                        {
                            for fv in m.fused_vals() {
                                self.fused[fv.index()] = true;
                            }
                        } else if matches!(inst.op, Opcode::And | Opcode::Or | Opcode::Xor)
                            && ops.len() >= 2
                            && let Some((_, _, _, not_v)) =
                                self.match_not_logic(bb, inst.op, ValueId::new(ops[0]), ValueId::new(ops[1]))
                        {
                            self.fused[not_v.index()] = true;
                        } else if matches!(inst.op, Opcode::And | Opcode::Or | Opcode::Xor)
                            && ops.len() >= 2
                            && let Some((sh_v, _, _, _, _)) =
                                self.match_shifted_alu(bb, inst.op, ValueId::new(ops[0]), ValueId::new(ops[1]))
                        {
                            self.fused[sh_v.index()] = true;
                        }
                    }
                    Opcode::VecSelect => {
                        if res.is_valid() && self.uses[res.index()] == 0 {
                            continue;
                        }
                        if let Some((mask, _, _, _)) = self.match_vec_minmax(bb, inst)
                            && self.uses[mask.index()] == 1
                            && self.in_block(mask, bb)
                        {
                            self.fused[mask.index()] = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        self.fuse_folded_addr_ops();
        if !self.is_o0 {
            self.plan_hoisted_loop_consts();
            self.compute_low_bits_only();
        }
    }

    /// Identifies multi-instruction (`materialize_imm64().len() >= 2`) non-zero `<=64`-bit
    /// integer constants (plus 1-instruction non-foldable 64-bit SWAR masks / reg-only ALU
    /// constants in call-free loops) consumed inside non-cold loops (`loop_depth > 0`) —
    /// including both non-foldable IR `ConstInt` operands and magic-multiplier constants
    /// synthesized for `UDiv`/`URem`/`SDiv`/`SRem` — and plans to hoist each constant into
    /// the deepest common dominator / loop preheader outside its loops (`<= 4` per dom with
    /// calls, `<= 6` per dom in call-free loops).
    ///
    /// Uses exact per-loop reverse-CFG reachability (`block_has_call` / `block_has_vec_clobber`)
    /// so a call in one loop never blocks hoisting inside a call-free inner or sibling loop.
    fn plan_hoisted_loop_consts(&mut self) {
        let f = self.f;
        // Map `val -> (materialize_cost, loop_use_count, distinct_loop_mblocks, reg_only_alu)`.
        let mut imm_stats: FxHashMap<u64, (u32, u32, Vec<MBlock>, bool)> = FxHashMap::default();
        let mut block_has_call = vec![false; self.cfg.blocks.len()];
        let mut block_has_vec_clobber = vec![false; self.cfg.blocks.len()];

        for (b, _) in f.blocks.iter().enumerate() {
            let Some(mb) = self.cfg.ir_to_m[b] else {
                continue;
            };
            let is_hot_loop = !self.cfg.blocks[mb as usize].cold
                && self.cfg.blocks[mb as usize].loop_depth > 0;
            let mut record_imm = |val: u64, _size: Size, reg_only_alu: bool| {
                if val == 0 {
                    return;
                }
                let cost = crate::enc::materialize_imm64(crate::enc::Gpr::new(9), val, Size::X)
                    .len() as u32;
                if cost == 0 || (cost == 1 && !reg_only_alu && val <= u64::from(u32::MAX)) {
                    return;
                }
                let entry = imm_stats
                    .entry(val)
                    .or_insert_with(|| (cost, 0, Vec::new(), false));
                entry.1 = entry.1.saturating_add(1);
                entry.3 |= reg_only_alu;
                if !entry.2.contains(&mb) {
                    entry.2.push(mb);
                }
            };
            for iid in f.block_insts(BlockId::from_usize(b)) {
                let inst = &f.insts[iid.index()];
                let ops = f.inst_raw_operands(inst);
                let inline_mem_limit = match (inst.op, self.opt_level) {
                    (
                        Opcode::Memmove,
                        wz_ir::OptLevel::Default | wz_ir::OptLevel::Aggressive,
                    ) => 64,
                    (Opcode::Memmove, _) => 32,
                    (
                        Opcode::Memcpy | Opcode::Memset,
                        wz_ir::OptLevel::Default | wz_ir::OptLevel::Aggressive,
                    ) => 128,
                    (Opcode::Memcpy | Opcode::Memset, _) => 64,
                    _ => 0,
                };
                let is_large_mem_call = matches!(
                    inst.op,
                    Opcode::Memcpy | Opcode::Memmove | Opcode::Memset
                ) && (ops.len() < 3
                    || self
                        .ir_const_int(ValueId::new(ops[2]))
                        .is_none_or(|n| n > inline_mem_limit));
                let asm_clobbers_vec = inst.op == Opcode::InlineAsm
                    && f.aux_asm
                        .get(inst.aux as usize)
                        .is_none_or(inline_asm_may_clobber_vec);
                if matches!(
                    inst.op,
                    Opcode::Call | Opcode::IndirectCall | Opcode::Invoke
                ) || asm_clobbers_vec
                    || is_large_mem_call
                {
                    block_has_call[mb as usize] = true;
                    block_has_vec_clobber[mb as usize] = true;
                }
                if !is_hot_loop {
                    continue;
                }
                // Note: fused `ICmp`s are still lowered by their consuming `Branch`/`Select`
                // inside this loop block, so do not skip their non-foldable constant operands.
                if inst.op != Opcode::ICmp
                    && inst.result.is_valid()
                    && self.fused[inst.result.index()]
                {
                    continue;
                }
                let ops = f.inst_raw_operands(inst);
                let mut note_if_reg_const = |v: ValueId, can_fold_imm: bool, reg_only_alu: bool| {
                    if can_fold_imm || !v.is_valid() {
                        return;
                    }
                    let Some(bits_w) = int_bits(self.ty(v)) else {
                        return;
                    };
                    if bits_w > 64 {
                        return;
                    }
                    let Some(c) = self.ir_const_int(v) else {
                        return;
                    };
                    let mask = if bits_w == 64 {
                        u64::MAX
                    } else {
                        (1u64 << bits_w) - 1
                    };
                    let val = (c as u64) & mask;
                    let sz = if bits_w == 64 { Size::X } else { Size::W };
                    record_imm(val, sz, reg_only_alu);
                };
                match inst.op {
                    Opcode::Add | Opcode::Sub if ops.len() >= 2 => {
                        let a = ValueId::new(ops[0]);
                        let b_val = ValueId::new(ops[1]);
                        if let Some((_, _, m1, m2, acc)) =
                            self.match_madd_msub(BlockId::from_usize(b), inst.op, a, b_val)
                        {
                            note_if_reg_const(m1, false, true);
                            note_if_reg_const(m2, false, true);
                            note_if_reg_const(acc, false, true);
                        } else {
                            if let Some(ca) = self.ir_const_int(a) {
                                let ok = inst.op == Opcode::Add
                                    && ca <= u128::from(u64::MAX)
                                    && (int::addsub_imm(ca as u64).is_some()
                                        || int::addsub_imm((ca as u64).wrapping_neg()).is_some());
                                note_if_reg_const(a, ok, false);
                            }
                            if let Some(cb) = self.ir_const_int(b_val) {
                                let ok = cb <= u128::from(u64::MAX)
                                    && (int::addsub_imm(cb as u64).is_some()
                                        || int::addsub_imm((cb as u64).wrapping_neg()).is_some());
                                note_if_reg_const(b_val, ok, false);
                            }
                        }
                    }
                    Opcode::And | Opcode::Or | Opcode::Xor if ops.len() >= 2 => {
                        if matches!(inst.op, Opcode::Or | Opcode::And)
                            && inst.result.is_valid()
                            && self.ty(inst.result) == TypeId::I1
                            && let Some(bm) = self.match_or_bitmask_inst(BlockId::from_usize(b), inst)
                        {
                            if bm.mask_reg.is_none() {
                                let full_span_mask = if bm.exclusive_span {
                                    u64::MAX >> (64 - bm.span)
                                } else {
                                    u64::MAX >> (63 - bm.span)
                                };
                                if bm.mask != full_span_mask {
                                    let (_, _, eff_mask) = Self::normalize_or_bitmask(&bm);
                                    record_imm(eff_mask, Size::X, true);
                                }
                            }
                            continue;
                        }
                        for &raw in &ops[..2] {
                            let v = ValueId::new(raw);
                            if let Some(c) = self.ir_const_int(v) {
                                let bits = int_bits(self.ty(v)).unwrap_or(64);
                                let size = if bits == 64 { Size::X } else { Size::W };
                                let ok = c <= u128::from(u64::MAX)
                                    && crate::enc::encode_bitmask(c as u64, size).is_some();
                                note_if_reg_const(v, ok, false);
                            }
                        }
                    }
                    Opcode::Shl | Opcode::LShr | Opcode::AShr if ops.len() >= 2 => {
                        note_if_reg_const(ValueId::new(ops[0]), false, false);
                        let amt = ValueId::new(ops[1]);
                        if let Some(c) = self.ir_const_int(amt) {
                            let ok = c < 64;
                            note_if_reg_const(amt, ok, false);
                        }
                    }
                    Opcode::Mul if ops.len() >= 2 => {
                        for &raw in &ops[..2] {
                            let v = ValueId::new(raw);
                            let bits_w = int_bits(self.ty(v)).unwrap_or(0);
                            let shift_add_fold = matches!(bits_w, 32 | 64)
                                && self.ir_const_int(v).is_some_and(|c| {
                                    let mask = if bits_w == 64 {
                                        u64::MAX
                                    } else {
                                        (1u64 << bits_w) - 1
                                    };
                                    let cv = (c as u64) & mask;
                                    cv == 0
                                        || cv.is_power_of_two()
                                        || matches!(cv >> cv.trailing_zeros(), 3 | 5 | 9)
                                });
                            note_if_reg_const(v, shift_add_fold, true);
                        }
                    }
                    Opcode::UDiv | Opcode::URem if ops.len() >= 2 => {
                        note_if_reg_const(ValueId::new(ops[0]), false, true);
                        let bv = ValueId::new(ops[1]);
                        let bits_w = int_bits(self.ty(bv)).unwrap_or(0);
                        if let Some(c) = self.ir_const_int(bv)
                            && matches!(bits_w, 32 | 64)
                        {
                            let raw_d = c as u64;
                            if bits_w == 32 {
                                let d = raw_d as u32;
                                if d >= 3 && !d.is_power_of_two() {
                                    let (m, _, _) = int::magic_u32(d);
                                    record_imm(u64::from(m), Size::X, true);
                                    if inst.op == Opcode::URem {
                                        record_imm(u64::from(d), Size::W, true);
                                    }
                                    continue;
                                }
                            } else if raw_d >= 3 && !raw_d.is_power_of_two() {
                                let (m, _, _) = int::magic_u64(raw_d);
                                record_imm(m, Size::X, true);
                                if inst.op == Opcode::URem {
                                    record_imm(raw_d, Size::X, true);
                                }
                                continue;
                            }
                        }
                        note_if_reg_const(bv, false, true);
                    }
                    Opcode::SDiv | Opcode::SRem if ops.len() >= 2 => {
                        note_if_reg_const(ValueId::new(ops[0]), false, true);
                        let bv = ValueId::new(ops[1]);
                        let bits_w = int_bits(self.ty(bv)).unwrap_or(0);
                        if let Some(c) = self.ir_const_int(bv)
                            && matches!(bits_w, 32 | 64)
                        {
                            let raw_d = c as u64;
                            if bits_w == 32 {
                                let d = raw_d as i32;
                                let ad = d.unsigned_abs();
                                if ad >= 3 && !ad.is_power_of_two() {
                                    let (m, _, _) = int::magic_i32(d);
                                    record_imm(i64::from(m) as u64, Size::X, true);
                                    if inst.op == Opcode::SRem {
                                        record_imm(i64::from(d) as u64, Size::W, true);
                                    }
                                    continue;
                                }
                            } else {
                                let d = raw_d as i64;
                                let ad = d.unsigned_abs();
                                if ad >= 3 && !ad.is_power_of_two() {
                                    let (m, _, _) = int::magic_i64(d);
                                    record_imm(m as u64, Size::X, true);
                                    if inst.op == Opcode::SRem {
                                        record_imm(d as u64, Size::X, true);
                                    }
                                    continue;
                                }
                            }
                        }
                        note_if_reg_const(bv, false, true);
                    }
                    Opcode::ICmp if ops.len() >= 2 => {
                        let a = ValueId::new(ops[0]);
                        let b_val = ValueId::new(ops[1]);
                        if let Some(pred) = wz_ir::ICmpPred::from_u16(inst.aux)
                            && let Some(tst) =
                                self.match_tst_icmp(BlockId::from_usize(b), pred, a, b_val)
                        {
                            if let Some(c) = self.ir_const_int(tst.y) {
                                let size = if tst.bits == 64 { Size::X } else { Size::W };
                                let ok = c <= u128::from(u64::MAX)
                                    && crate::enc::encode_bitmask(c as u64, size).is_some();
                                note_if_reg_const(tst.y, ok, false);
                            }
                        } else {
                            for &raw in &ops[..2] {
                                let v = ValueId::new(raw);
                                if let Some(c) = self.ir_const_int(v) {
                                    let ok = c <= u128::from(u64::MAX)
                                        && (int::addsub_imm(c as u64).is_some()
                                            || int::addsub_imm((c as u64).wrapping_neg())
                                                .is_some());
                                    note_if_reg_const(v, ok, false);
                                }
                            }
                        }
                    }
                    Opcode::Branch if !ops.is_empty() => {
                        let cond = ValueId::new(ops[0]);
                        if self.is_fused(cond)
                            && let Some(cdef) = self.def_inst(cond)
                            && matches!(cdef.op, Opcode::Or | Opcode::And)
                            && let Some(bm) = self.match_or_bitmask_inst(BlockId::from_usize(b), cdef)
                            && bm.mask_reg.is_none()
                        {
                            let full_span_mask = if bm.exclusive_span {
                                u64::MAX >> (64 - bm.span)
                            } else {
                                u64::MAX >> (63 - bm.span)
                            };
                            if bm.mask != full_span_mask {
                                let (_, _, eff_mask) = Self::normalize_or_bitmask(&bm);
                                record_imm(eff_mask, Size::X, true);
                            }
                        }
                    }
                    Opcode::Select if ops.len() >= 3 => {
                        note_if_reg_const(ValueId::new(ops[1]), false, false);
                        note_if_reg_const(ValueId::new(ops[2]), false, false);
                        let cond = ValueId::new(ops[0]);
                        if self.is_fused(cond)
                            && let Some(cdef) = self.def_inst(cond)
                            && matches!(cdef.op, Opcode::Or | Opcode::And)
                            && let Some(bm) = self.match_or_bitmask_inst(BlockId::from_usize(b), cdef)
                            && bm.mask_reg.is_none()
                        {
                            let full_span_mask = if bm.exclusive_span {
                                u64::MAX >> (64 - bm.span)
                            } else {
                                u64::MAX >> (63 - bm.span)
                            };
                            if bm.mask != full_span_mask {
                                let (_, _, eff_mask) = Self::normalize_or_bitmask(&bm);
                                record_imm(eff_mask, Size::X, true);
                            }
                        }
                    }
                    Opcode::Store if ops.len() >= 2 => {
                        note_if_reg_const(ValueId::new(ops[1]), false, false);
                    }
                    _ => {}
                }
            }
        }

        let mut seen_stamp = vec![0u32; self.cfg.blocks.len()];
        let mut cur_stamp = 0u32;
        let mut stack: Vec<MBlock> = Vec::new();
        let mut path_has_flag = |flags: &[bool], dom: MBlock, ubs: &[MBlock]| -> bool {
            cur_stamp = cur_stamp.wrapping_add(1);
            if cur_stamp == 0 {
                seen_stamp.fill(0);
                cur_stamp = 1;
            }
            stack.clear();
            for &ub in ubs {
                if flags[ub as usize] {
                    return true;
                }
                if ub != dom && seen_stamp[ub as usize] != cur_stamp {
                    seen_stamp[ub as usize] = cur_stamp;
                    stack.push(ub);
                }
            }
            while let Some(cur) = stack.pop() {
                for &pred in &self.cfg.blocks[cur as usize].preds {
                    if pred == dom {
                        continue;
                    }
                    if flags[pred as usize] {
                        return true;
                    }
                    if seen_stamp[pred as usize] != cur_stamp {
                        seen_stamp[pred as usize] = cur_stamp;
                        stack.push(pred);
                    }
                }
            }
            false
        };
        let dom_outside_loops = |ubs: &[MBlock]| -> Option<MBlock> {
            let target_depth = ubs
                .iter()
                .map(|&ub| self.cfg.blocks[ub as usize].loop_depth)
                .min()?;
            if target_depth == 0 {
                return None;
            }
            let mut dom = ubs[0];
            for &ub in &ubs[1..] {
                dom = self.cfg.common_dominator(dom, ub);
            }
            while dom != 0 && self.cfg.blocks[dom as usize].loop_depth >= target_depth {
                dom = self.cfg.idom[dom as usize];
            }
            if self.cfg.blocks[dom as usize].cold {
                return None;
            }
            Some(dom)
        };

        let mut candidates: Vec<(u32, u32, u64, Vec<MBlock>, bool)> = imm_stats
            .into_iter()
            .map(|(val, (cost, uses, use_blocks, reg_only_alu))| {
                (cost, uses, val, use_blocks, reg_only_alu)
            })
            .collect();
        candidates.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));

        let entry_succs = self.cfg.blocks[0].succs.len();
        let entry_branches = entry_succs > 1;
        let mut placed_per_dom: FxHashMap<MBlock, usize> = FxHashMap::default();
        let mut total_placed = 0usize;
        for (cost, _uses, val, use_blocks, reg_only_alu) in candidates {
            if total_placed >= 12 || use_blocks.is_empty() {
                continue;
            }
            let Some(mut dom) = dom_outside_loops(&use_blocks) else {
                continue;
            };
            let mut has_call_in_loop =
                block_has_call[dom as usize] || path_has_flag(&block_has_call, dom, &use_blocks);
            // If the outer region contains a call, check whether the deepest loop level
            // using this constant is call-free so SWAR masks still hoist out of the inner loop.
            if has_call_in_loop {
                let max_depth = use_blocks
                    .iter()
                    .map(|&ub| self.cfg.blocks[ub as usize].loop_depth)
                    .max()
                    .unwrap_or(0);
                let min_depth = use_blocks
                    .iter()
                    .map(|&ub| self.cfg.blocks[ub as usize].loop_depth)
                    .min()
                    .unwrap_or(0);
                if max_depth > min_depth {
                    let deepest: Vec<MBlock> = use_blocks
                        .iter()
                        .copied()
                        .filter(|&ub| self.cfg.blocks[ub as usize].loop_depth == max_depth)
                        .collect();
                    if let Some(deep_dom) = dom_outside_loops(&deepest)
                        && !block_has_call[deep_dom as usize]
                        && !path_has_flag(&block_has_call, deep_dom, &deepest)
                        && cost <= 1
                    {
                        dom = deep_dom;
                        has_call_in_loop = false;
                    }
                }
            }
            if cost <= 1 && (has_call_in_loop || (!reg_only_alu && val <= u64::from(u32::MAX))) {
                continue;
            }
            let dom_cap = if has_call_in_loop { 4 } else { 6 };
            let dom_used = placed_per_dom.get(&dom).copied().unwrap_or(0);
            if dom_used >= dom_cap {
                continue;
            }
            if dom == 0 && entry_branches {
                let arms_with_use = self.cfg.blocks[0]
                    .succs
                    .iter()
                    .filter(|&&s| use_blocks.iter().any(|&ub| self.cfg.dominates(s, ub)))
                    .count();
                // Allow hoisting `cost >= 2` and 64-bit SWAR constants (`val > u32::MAX`)
                // out of call-free hot loops even when `arms_with_use == 1` (single-arm
                // validate/escape loops), while keeping the conservative guard when calls exist.
                let allow_call_free_loop =
                    !has_call_in_loop && (cost >= 2 || val > u64::from(u32::MAX));
                if !allow_call_free_loop && ((cost < 3 && arms_with_use < 2) || arms_with_use == 1)
                {
                    continue;
                }
            }
            self.hoisted_imms_plan.entry(dom).or_default().push(val);
            *placed_per_dom.entry(dom).or_insert(0) += 1;
            total_placed += 1;
        }

        // Hoist non-zero loop-invariant `ConstVec` chunks and `movi`/`mvni`-encodable
        // `VecSplat(const)` patterns out of call-free hot loops with `remat = None` so
        // `wz-regalloc` keeps them pinned in vector registers instead of rematerializing
        // `movi` inside the loop body. Clobber checks are strictly per-loop via exact
        // reverse-CFG reachability from `use_blocks` back to the loop preheader `dom`,
        // allowing call-free inner loops inside call-containing outer loops to hoist.
        // Pure, `nomem`, `nostack`, non-unwinding `InlineAsm` with empty clobbers and no
        // fixed physical vector registers (e.g. `umaxp.16b`) does NOT mark a vec clobber.
        let mut vconst_stats: FxHashMap<[u8; 16], Vec<MBlock>> = FxHashMap::default();
        let record_vdef =
            |def: &Inst, mb: MBlock, stats: &mut FxHashMap<[u8; 16], Vec<MBlock>>| {
            let mut push = |bytes: [u8; 16]| {
                if bytes == [0u8; 16] {
                    return;
                }
                let entry = stats.entry(bytes).or_default();
                if !entry.contains(&mb) {
                    entry.push(mb);
                }
            };
            match def.op {
                Opcode::ConstVec => {
                    if let Some(wz_ir::ConstData::Vec { bytes, len }) =
                        f.aux_consts.get(def.ops_start as usize)
                    {
                        let nbytes = usize::from(*len);
                        if matches!(nbytes, 16 | 32 | 64) {
                            for &chunk in bytes[..nbytes].as_chunks::<16>().0 {
                                push(chunk);
                            }
                        }
                    }
                }
                Opcode::VecSplat => {
                    let sops = f.inst_raw_operands(def);
                    if let Some(&s_raw) = sops.first()
                        && let Some(c) = self.ir_const_int(ValueId::new(s_raw))
                        && let Ok((_, lane, _, _, _)) = simd::vec_neon_info(self.ty(def.result))
                        && let Some(bytes) = simd::vec_splat_const_bytes(lane, c as u64)
                    {
                        push(bytes);
                    }
                }
                _ => {}
            }
        };
        for (b, _) in f.blocks.iter().enumerate() {
            let Some(mb) = self.cfg.ir_to_m[b] else {
                continue;
            };
            let is_hot_loop = !self.cfg.blocks[mb as usize].cold
                && self.cfg.blocks[mb as usize].loop_depth > 0;
            if !is_hot_loop {
                continue;
            }
            for iid in f.block_insts(BlockId::from_usize(b)) {
                let inst = &f.insts[iid.index()];
                let ops = f.inst_raw_operands(inst);
                if inst.op != Opcode::ICmp
                    && inst.result.is_valid()
                    && (self.fused[inst.result.index()]
                        || (is_pure(inst.op) && self.uses[inst.result.index()] == 0))
                {
                    continue;
                }
                if matches!(inst.op, Opcode::ConstVec | Opcode::VecSplat) {
                    record_vdef(inst, mb, &mut vconst_stats);
                    continue;
                }
                if matches!(inst.op, Opcode::Shl | Opcode::LShr | Opcode::AShr) && ops.len() >= 2 {
                    let lhs = ValueId::new(ops[0]);
                    if self.ty(lhs).is_vec()
                        && let Some(def) = self.def_inst(lhs)
                    {
                        record_vdef(def, mb, &mut vconst_stats);
                    }
                    continue;
                }
                for_each_value_operand(f, inst, |v| {
                    if self.ty(v).is_vec()
                        && let Some(def) = self.def_inst(v)
                    {
                        record_vdef(def, mb, &mut vconst_stats);
                    }
                });
            }
        }
        if !vconst_stats.is_empty() {
            let mut vcands: Vec<(usize, [u8; 16], Vec<MBlock>)> = vconst_stats
                .into_iter()
                .map(|(bytes, ubs)| (ubs.len(), bytes, ubs))
                .collect();
            vcands.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            let v_cap_per_dom = 4usize;
            let v_total_cap = 12usize;
            let mut v_placed_per_dom: FxHashMap<MBlock, usize> = FxHashMap::default();
            let mut v_total_placed = 0usize;
            let mut is_clobber_free = |dom: MBlock, ubs: &[MBlock]| -> bool {
                !block_has_vec_clobber[dom as usize]
                    && !path_has_flag(&block_has_vec_clobber, dom, ubs)
            };
            for (_nblocks, bytes, use_blocks) in vcands {
                if v_total_placed >= v_total_cap {
                    break;
                }
                if use_blocks.is_empty() {
                    continue;
                }
                let direct_opt = dom_outside_loops(&use_blocks)
                    .filter(|&d| is_clobber_free(d, &use_blocks))
                    .map(|dom| (dom, use_blocks.clone()))
                    .or_else(|| {
                        let max_depth = use_blocks
                            .iter()
                            .map(|&ub| self.cfg.blocks[ub as usize].loop_depth)
                            .max()
                            .unwrap_or(0);
                        let min_depth = use_blocks
                            .iter()
                            .map(|&ub| self.cfg.blocks[ub as usize].loop_depth)
                            .min()
                            .unwrap_or(0);
                        if max_depth <= min_depth {
                            return None;
                        }
                        let deepest: Vec<MBlock> = use_blocks
                            .iter()
                            .copied()
                            .filter(|&ub| self.cfg.blocks[ub as usize].loop_depth == max_depth)
                            .collect();
                        dom_outside_loops(&deepest)
                            .filter(|&d| is_clobber_free(d, &deepest))
                            .map(|dom| (dom, deepest))
                    });
                if let Some((dom, target_blocks)) = direct_opt {
                    let dom_used = v_placed_per_dom.get(&dom).copied().unwrap_or(0);
                    if dom_used < v_cap_per_dom {
                        self.hoisted_vconsts_plan
                            .entry(dom)
                            .or_default()
                            .push((bytes, target_blocks));
                        *v_placed_per_dom.entry(dom).or_insert(0) += 1;
                        v_total_placed += 1;
                    }
                    continue;
                }
                // Fallback for sibling or disjoint loops where one loop (or intervening path)
                // clobbers vector registers: hoist independently into each clobber-free loop.
                let mut by_dom: Vec<(MBlock, Vec<MBlock>)> = Vec::new();
                for &ub in &use_blocks {
                    let Some(ldom) = dom_outside_loops(&[ub]) else {
                        continue;
                    };
                    if let Some((_, group)) = by_dom.iter_mut().find(|(d, _)| *d == ldom) {
                        group.push(ub);
                    } else {
                        by_dom.push((ldom, vec![ub]));
                    }
                }
                by_dom.sort_by_key(|(d, _)| *d);
                for (ldom, group) in by_dom {
                    if v_total_placed >= v_total_cap {
                        break;
                    }
                    let dom_used = v_placed_per_dom.get(&ldom).copied().unwrap_or(0);
                    if dom_used >= v_cap_per_dom {
                        continue;
                    }
                    if !is_clobber_free(ldom, &group) {
                        continue;
                    }
                    self.hoisted_vconsts_plan
                        .entry(ldom)
                        .or_default()
                        .push((bytes, group));
                    *v_placed_per_dom.entry(ldom).or_insert(0) += 1;
                    v_total_placed += 1;
                }
            }
        }
    }

    /// Marks `i8`/`i16` values whose every live use across reachable blocks ignores bits above
    /// their declared width (`Store` stored value, same-width `Add`/`Sub`/`Mul`/`Neg`/`Not`/`Shl`
    /// LHS, narrowing `Trunc`, or `And` with constant mask `<= mask64(bits)`), allowing isel to
    /// elide redundant `and #0xff`/`#0xffff` masks.
    fn compute_low_bits_only(&mut self) {
        let f = self.f;
        let mut needs_zext = vec![false; f.values.len()];
        for (b, _) in f.blocks.iter().enumerate() {
            if self.cfg.ir_to_m[b].is_none() {
                continue;
            }
            for iid in f.block_insts(BlockId::from_usize(b)) {
                let inst = &f.insts[iid.index()];
                if inst.op != Opcode::Phi
                    && inst.result.is_valid()
                    && self.uses[inst.result.index()] == 0
                    && is_pure(inst.op)
                {
                    continue;
                }
                let ops = f.inst_raw_operands(inst);
                match inst.op {
                    Opcode::Store if ops.len() >= 2 => {
                        // Pointer operand needs full 64-bit value; stored value of `i8`/`i16`
                        // only reads low 8/16 bits via `strb`/`strh`.
                        let ptr = ValueId::new(ops[0]);
                        if let Some(slot) = needs_zext.get_mut(ptr.index()) {
                            *slot = true;
                        }
                    }
                    Opcode::Add | Opcode::Sub | Opcode::Mul if ops.len() >= 2 => {
                        let res_ty = self.ty(inst.result);
                        for &raw in &ops[..2] {
                            let v = ValueId::new(raw);
                            if self.ty(v) != res_ty
                                && let Some(slot) = needs_zext.get_mut(v.index())
                            {
                                *slot = true;
                            }
                        }
                    }
                    Opcode::Neg | Opcode::Not if !ops.is_empty() => {
                        let res_ty = self.ty(inst.result);
                        let v = ValueId::new(ops[0]);
                        if self.ty(v) != res_ty
                            && let Some(slot) = needs_zext.get_mut(v.index())
                        {
                            *slot = true;
                        }
                    }
                    Opcode::Shl if ops.len() >= 2 => {
                        let res_ty = self.ty(inst.result);
                        let lhs = ValueId::new(ops[0]);
                        if self.ty(lhs) != res_ty
                            && let Some(slot) = needs_zext.get_mut(lhs.index())
                        {
                            *slot = true;
                        }
                        let amt = ValueId::new(ops[1]);
                        if let Some(slot) = needs_zext.get_mut(amt.index()) {
                            *slot = true;
                        }
                    }
                    Opcode::And if ops.len() >= 2 => {
                        let res_ty = self.ty(inst.result);
                        let (a, b_v) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                        if let Some(bits) = int_bits(res_ty)
                            && matches!(bits, 8 | 16)
                        {
                            let limit = u128::from(mask64(bits));
                            if self.ir_const_int(b_v).is_some_and(|c| c <= limit)
                                && self.ty(a) == res_ty
                            {
                                continue;
                            }
                            if self.ir_const_int(a).is_some_and(|c| c <= limit)
                                && self.ty(b_v) == res_ty
                            {
                                continue;
                            }
                        }
                        for &raw in &ops[..2] {
                            let v = ValueId::new(raw);
                            if let Some(slot) = needs_zext.get_mut(v.index()) {
                                *slot = true;
                            }
                        }
                    }
                    Opcode::Trunc if !ops.is_empty() => {
                        let v = ValueId::new(ops[0]);
                        let sb = int_bits(self.ty(v)).unwrap_or(0);
                        let db = int_bits(self.ty(inst.result)).unwrap_or(0);
                        if db >= sb
                            && let Some(slot) = needs_zext.get_mut(v.index())
                        {
                            *slot = true;
                        }
                    }
                    _ => {
                        for_each_value_operand(f, inst, |v| {
                            if let Some(slot) = needs_zext.get_mut(v.index()) {
                                *slot = true;
                            }
                        });
                    }
                }
            }
        }
        for (idx, meta) in f.values.iter().enumerate() {
            if !needs_zext[idx]
                && self.uses[idx] > 0
                && matches!(meta.ty, TypeId::I8 | TypeId::I16)
            {
                self.low_bits_only[idx] = true;
            }
        }
    }

    /// Identifies `v16i8` `VecMovemask` instructions (of `0x00`/`0xFF` vector comparison masks
    /// with result width `i16`/`i32`/`i64`) and any widening `ZExt` chains (`i16`/`i32`/`i64`)
    /// whose every live use across reachable blocks is `ICmp(Eq|Ne, _, 0)`, `Ctz`, or another
    /// qualifying `ZExt`. Those values safely share the 64-bit 4-bit-per-lane `shrn.8b; fmov x`
    /// representation across blocks and multiple uses.
    fn compute_shrn_movemasks(&mut self) {
        let f = self.f;
        let nv = f.values.len();
        if nv == 0 {
            return;
        }
        let mut mv_root = vec![u32::MAX; nv];
        let mut disqualified = vec![false; nv];

        // 1. Seed qualifying `VecMovemask` results.
        for (b, _) in f.blocks.iter().enumerate() {
            if self.cfg.ir_to_m[b].is_none() {
                continue;
            }
            for iid in f.block_insts(BlockId::from_usize(b)) {
                let inst = &f.insts[iid.index()];
                if inst.op != Opcode::VecMovemask || !inst.result.is_valid() {
                    continue;
                }
                let res = inst.result;
                if self.uses[res.index()] == 0 {
                    continue;
                }
                let ops = f.inst_raw_operands(inst);
                if ops.len() != 1 {
                    continue;
                }
                let src = ValueId::new(ops[0]);
                if self.ty(src) != TypeId::V128_I8 || !simd::is_vec_cmp_mask(self, src) {
                    continue;
                }
                if matches!(int_bits(self.ty(res)), Some(16 | 32 | 64)) {
                    mv_root[res.index()] = res.raw();
                }
            }
        }

        // 2. Propagate eligibility through live `ZExt` chains of width 16/32/64.
        let mut changed = true;
        while changed {
            changed = false;
            for (b, _) in f.blocks.iter().enumerate() {
                if self.cfg.ir_to_m[b].is_none() {
                    continue;
                }
                for iid in f.block_insts(BlockId::from_usize(b)) {
                    let inst = &f.insts[iid.index()];
                    if inst.op != Opcode::ZExt || !inst.result.is_valid() {
                        continue;
                    }
                    let res = inst.result;
                    if self.uses[res.index()] == 0 || mv_root[res.index()] != u32::MAX {
                        continue;
                    }
                    let ops = f.inst_raw_operands(inst);
                    if ops.len() != 1 {
                        continue;
                    }
                    let src = ValueId::new(ops[0]);
                    let root = mv_root.get(src.index()).copied().unwrap_or(u32::MAX);
                    if root == u32::MAX {
                        continue;
                    }
                    let (Some(sb), Some(db)) = (int_bits(self.ty(src)), int_bits(self.ty(res)))
                    else {
                        continue;
                    };
                    if matches!(db, 16 | 32 | 64) && db >= sb {
                        mv_root[res.index()] = root;
                        changed = true;
                    }
                }
            }
        }

        // 3. Disqualify any root with a live use outside `ICmp(Eq|Ne, _, 0)`, `Ctz`, or eligible `ZExt`.
        let mut disallow = |v: ValueId| {
            if let Some(&root) = mv_root.get(v.index())
                && root != u32::MAX
            {
                disqualified[root as usize] = true;
            }
        };
        for (b, _) in f.blocks.iter().enumerate() {
            if self.cfg.ir_to_m[b].is_none() {
                continue;
            }
            for iid in f.block_insts(BlockId::from_usize(b)) {
                let inst = &f.insts[iid.index()];
                if inst.op != Opcode::Phi
                    && inst.result.is_valid()
                    && self.uses[inst.result.index()] == 0
                    && is_pure(inst.op)
                {
                    continue;
                }
                let ops = f.inst_raw_operands(inst);
                match inst.op {
                    Opcode::ICmp
                        if ops.len() == 2
                            && matches!(
                                wz_ir::ICmpPred::from_u16(inst.aux),
                                Some(wz_ir::ICmpPred::Eq | wz_ir::ICmpPred::Ne)
                            )
                            && !self.ty(ValueId::new(ops[0])).is_vec() =>
                    {
                        let (a, b_v) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                        if self.ir_const_int(b_v) == Some(0) {
                            disallow(b_v);
                        } else if self.ir_const_int(a) == Some(0) {
                            disallow(a);
                        } else {
                            disallow(a);
                            disallow(b_v);
                        }
                    }
                    Opcode::Ctz if ops.len() == 1 => {}
                    Opcode::ZExt
                        if ops.len() == 1
                            && inst.result.is_valid()
                            && mv_root[inst.result.index()] != u32::MAX => {}
                    _ => {
                        for_each_value_operand(f, inst, &mut disallow);
                    }
                }
            }
        }

        // 4. Record surviving values.
        for (idx, &root) in mv_root.iter().enumerate() {
            if root != u32::MAX && !disqualified[root as usize] {
                self.shrn_movemask_vals[idx] = true;
            }
        }
    }

    /// Marks `AddrOfSlot` and constant-offset `PtrOffset` instructions as fused whenever
    /// every live use across the entire function is folded into `Load`/`Store` addressing
    /// modes by `addr_of` (including cross-block LICM-hoisted offsets and multi-use slots).
    fn fuse_folded_addr_ops(&mut self) {
        let f = self.f;
        let mut reg_needed = vec![false; f.values.len()];
        let mut const_ptr_offsets: Vec<(ValueId, ValueId)> = Vec::new();
        let mut addr_candidates: Vec<ValueId> = Vec::new();
        let mut reg_off_candidates: Vec<ValueId> = Vec::new();
        let mut non_scalar_mem_use = vec![false; f.values.len()];
        let is_scalar_mem_ty = |t: TypeId| {
            t != TypeId::I128
                && !matches!(
                    t.vec_info(),
                    Some((wz_ir::VecWidth::V256 | wz_ir::VecWidth::V512, _, _))
                )
        };

        for (b, _) in f.blocks.iter().enumerate() {
            if self.cfg.ir_to_m[b].is_none() {
                continue;
            }
            let bb = BlockId::from_usize(b);
            for iid in f.block_insts(bb) {
                let inst = &f.insts[iid.index()];
                let ops = f.inst_raw_operands(inst);
                match inst.op {
                    Opcode::Load if !ops.is_empty() => {
                        let ptr = ValueId::new(ops[0]);
                        if let Some(base) = self.addr_chain_reg_base(ptr) {
                            reg_needed[base.index()] = true;
                        }
                        if !inst.result.is_valid() || !is_scalar_mem_ty(self.ty(inst.result)) {
                            non_scalar_mem_use[ptr.index()] = true;
                            if self.in_block(ptr, bb) {
                                self.reg_off_no_same_block_fold[ptr.index()] = true;
                            }
                        }
                    }
                    Opcode::Store if ops.len() >= 2 => {
                        let ptr = ValueId::new(ops[0]);
                        let val = ValueId::new(ops[1]);
                        if let Some(base) = self.addr_chain_reg_base(ptr) {
                            reg_needed[base.index()] = true;
                        }
                        reg_needed[val.index()] = true;
                        non_scalar_mem_use[val.index()] = true;
                        if self.in_block(val, bb) {
                            self.reg_off_no_same_block_fold[val.index()] = true;
                        }
                        if !is_scalar_mem_ty(self.ty(val)) {
                            non_scalar_mem_use[ptr.index()] = true;
                            if self.in_block(ptr, bb) {
                                self.reg_off_no_same_block_fold[ptr.index()] = true;
                            }
                        }
                    }
                    Opcode::Memcpy | Opcode::Memmove if ops.len() >= 3 => {
                        let dst = ValueId::new(ops[0]);
                        let src = ValueId::new(ops[1]);
                        let len = ValueId::new(ops[2]);
                        if let Some(n) = self.ir_const_int(len)
                            && matches!(n, 1 | 2 | 4 | 8)
                        {
                            if let Some(base) = self.addr_chain_reg_base(dst) {
                                reg_needed[base.index()] = true;
                            }
                            if let Some(base) = self.addr_chain_reg_base(src) {
                                reg_needed[base.index()] = true;
                            }
                        } else {
                            for_each_value_operand(f, inst, |v| {
                                if let Some(slot) = reg_needed.get_mut(v.index()) {
                                    *slot = true;
                                }
                                if let Some(slot) = non_scalar_mem_use.get_mut(v.index()) {
                                    *slot = true;
                                }
                                if self.in_block(v, bb) {
                                    self.reg_off_no_same_block_fold[v.index()] = true;
                                }
                            });
                        }
                    }
                    Opcode::AddrOfSlot => {
                        if inst.result.is_valid() {
                            addr_candidates.push(inst.result);
                        }
                    }
                    Opcode::Add if ops.len() >= 2 => {
                        let a = ValueId::new(ops[0]);
                        let b = ValueId::new(ops[1]);
                        reg_needed[a.index()] = true;
                        reg_needed[b.index()] = true;
                        non_scalar_mem_use[a.index()] = true;
                        non_scalar_mem_use[b.index()] = true;
                        if self.in_block(a, bb) {
                            self.reg_off_no_same_block_fold[a.index()] = true;
                        }
                        if self.in_block(b, bb) {
                            self.reg_off_no_same_block_fold[b.index()] = true;
                        }
                        if inst.result.is_valid()
                            && int_bits(self.ty(inst.result)) == Some(64)
                            && self.ir_const_int(a).is_none()
                            && self.ir_const_int(b).is_none()
                        {
                            reg_off_candidates.push(inst.result);
                        }
                    }
                    Opcode::PtrOffset if ops.len() >= 2 => {
                        let base = ValueId::new(ops[0]);
                        let off = ValueId::new(ops[1]);
                        non_scalar_mem_use[base.index()] = true;
                        non_scalar_mem_use[off.index()] = true;
                        if self.in_block(base, bb) {
                            self.reg_off_no_same_block_fold[base.index()] = true;
                        }
                        if inst.result.is_valid()
                            && self
                                .const_offset(off)
                                .is_some_and(|c| c.unsigned_abs() <= (1 << 24))
                        {
                            const_ptr_offsets.push((inst.result, base));
                            addr_candidates.push(inst.result);
                        } else {
                            reg_needed[base.index()] = true;
                            reg_needed[off.index()] = true;
                            if self.in_block(off, bb) {
                                self.reg_off_no_same_block_fold[off.index()] = true;
                            }
                            if inst.result.is_valid() {
                                reg_off_candidates.push(inst.result);
                            }
                        }
                    }
                    _ => {
                        for_each_value_operand(f, inst, |v| {
                            if let Some(slot) = reg_needed.get_mut(v.index()) {
                                *slot = true;
                            }
                            if let Some(slot) = non_scalar_mem_use.get_mut(v.index()) {
                                *slot = true;
                            }
                            if self.in_block(v, bb) {
                                self.reg_off_no_same_block_fold[v.index()] = true;
                            }
                        });
                    }
                }
            }
        }

        for v in reg_off_candidates {
            if !non_scalar_mem_use[v.index()] {
                self.reg_off_mem_only[v.index()] = true;
            }
        }

        // Propagate liveness backward through constant-offset `PtrOffset`s that are actually materialized.
        let mut changed = true;
        while changed {
            changed = false;
            for &(res, base) in &const_ptr_offsets {
                if reg_needed[res.index()] && !reg_needed[base.index()] {
                    reg_needed[base.index()] = true;
                    changed = true;
                }
            }
        }

        for v in addr_candidates {
            if !reg_needed[v.index()] {
                self.fused[v.index()] = true;
            }
        }
    }

    fn fuse_icmp_operands(&mut self, bb: BlockId, inst: &Inst, is_branch: bool) {
        if let Some(m) = self.match_shrn_icmp_zero(bb, inst) {
            self.fused[m.index()] = true;
            return;
        }
        let ops = self.f.inst_raw_operands(inst);
        if ops.len() < 2 {
            return;
        }
        let Some(pred) = wz_ir::ICmpPred::from_u16(inst.aux) else {
            return;
        };
        let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        if is_branch && let Some((_, _, _, fused_and)) = self.match_branch_bit_test(bb, inst) {
            if let Some(and_v) = fused_and {
                self.fused[and_v.index()] = true;
            }
            return;
        }
        if let Some(tst) = self.match_tst_icmp(bb, pred, a, b) {
            self.fused[tst.fused_and.index()] = true;
            return;
        }
        if let Some(sh) = self.match_shifted_icmp(bb, pred, a, b) {
            self.fused[sh.fused_shift.index()] = true;
        }
    }

    fn try_fuse_cond(&mut self, bb: BlockId, cond: ValueId, is_branch: bool) {
        if self.uses[cond.index()] != 1 || !self.in_block(cond, bb) {
            return;
        }
        let Some(def) = self.def_inst(cond) else {
            return;
        };
        if def.op == Opcode::ICmp
            && !self.ty(ValueId::new(self.f.inst_raw_operands(def)[0])).is_vec()
        {
            self.fused[cond.index()] = true;
            self.fuse_icmp_operands(bb, def, is_branch);
        } else if def.op == Opcode::FCmp {
            let lhs_ty = self.ty(ValueId::new(self.f.inst_raw_operands(def)[0]));
            if matches!(lhs_ty, TypeId::F32 | TypeId::F64)
                && wz_ir::FCmpPred::from_u16(def.aux).and_then(float::fcmp_single_cond).is_some()
            {
                self.fused[cond.index()] = true;
            }
        } else if let Some(bm) = self.match_or_bitmask_inst(bb, def) {
            self.fused[cond.index()] = true;
            for fv in bm.fused {
                self.fused[fv.index()] = true;
            }
        } else if let Some(cc) = self.match_ccmp_inst(bb, def) {
            self.fused[cond.index()] = true;
            self.fused[cc.c1.index()] = true;
            self.fused[cc.c2.index()] = true;
            if let Some(d1) = self.def_inst(cc.c1) {
                self.fuse_icmp_operands(bb, d1, false);
            }
        }
    }

    pub(crate) fn in_block(&self, v: ValueId, bb: BlockId) -> bool {
        let Some(meta) = self.f.values.get(v.index()) else {
            return false;
        };
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        self.f
            .inst_links
            .get(meta.def as usize)
            .is_some_and(|l| l.block == bb)
    }

    /// Reads an IR-level integer constant directly from `Function` arenas
    /// (works during both `count_uses` and instruction lowering).
    pub(crate) fn ir_const_int(&self, v: ValueId) -> Option<u128> {
        let ty = self.ty(v);
        let bits = int_bits(ty)?;
        let def = self.def_inst(v)?;
        match def.op {
            Opcode::ConstInt => {
                let wz_ir::ConstData::Int(val) = self.f.aux_consts[def.ops_start as usize] else {
                    return None;
                };
                Some(val & mask128(bits))
            }
            Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison => Some(0),
            _ => None,
        }
    }

    /// Matches a single-use `v16i8` `VecMovemask` of a `0x00`/`0xFF` vector `ICmp`
    /// in block `bb`, returning `(movemask_val, cmp_mask_vec)`.
    pub(crate) fn match_shrn_movemask(&self, bb: BlockId, v: ValueId) -> Option<(ValueId, ValueId)> {
        if self.uses.get(v.index()).copied().unwrap_or(0) != 1 || !self.in_block(v, bb) {
            return None;
        }
        let def = self.def_inst(v)?;
        if def.op != Opcode::VecMovemask {
            return None;
        }
        let src = ValueId::new(self.f.inst_raw_operands(def)[0]);
        if self.ty(src) != TypeId::V128_I8 {
            return None;
        }
        if !simd::is_vec_cmp_mask(self, src) {
            return None;
        }
        Some((v, src))
    }

    /// Matches `ICmp(Eq|Ne, shrn_movemask, 0)` (or commuted) in block `bb`.
    pub(crate) fn match_shrn_icmp_zero(&self, bb: BlockId, inst: &Inst) -> Option<ValueId> {
        if inst.op != Opcode::ICmp {
            return None;
        }
        let pred = wz_ir::ICmpPred::from_u16(inst.aux)?;
        if !matches!(pred, wz_ir::ICmpPred::Eq | wz_ir::ICmpPred::Ne) {
            return None;
        }
        let ops = self.f.inst_raw_operands(inst);
        let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        if self.ty(a).is_vec() {
            return None;
        }
        if self.ir_const_int(b) == Some(0)
            && let Some((m, _)) = self.match_shrn_movemask(bb, a)
        {
            return Some(m);
        }
        if self.ir_const_int(a) == Some(0)
            && let Some((m, _)) = self.match_shrn_movemask(bb, b)
        {
            return Some(m);
        }
        None
    }

    pub(crate) fn def_inst(&self, v: ValueId) -> Option<&'a Inst> {
        let meta = self.f.values.get(v.index())?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        self.f.insts.get(meta.def as usize)
    }

    pub(crate) fn ty(&self, v: ValueId) -> TypeId {
        self.f.value_type(v).unwrap_or(TypeId::INVALID)
    }

    // ------------------------------------------------------------- vregs & insts

    pub(crate) fn new_g(&mut self) -> VReg {
        self.vc.new_vreg(RegClass::Gpr64)
    }

    pub(crate) fn new_f(&mut self) -> VReg {
        self.vc.new_vreg(RegClass::Vec128)
    }

    pub(crate) fn new_part(&mut self, p: Part) -> VReg {
        match p {
            Part::Gpr => self.new_g(),
            Part::Fp(_) | Part::Vec => self.new_f(),
        }
    }

    pub(crate) fn emit(&mut self, kind: MKind, o: OpList) {
        let start = self.vc.ops.len() as u32;
        o.extend_into(&mut self.vc.ops);
        let len = self.vc.ops.len() as u32 - start;
        let is_call = matches!(
            kind,
            MKind::Call { .. }
                | MKind::Invoke { .. }
                | MKind::Tlv { .. }
                | MKind::InlineCopyDyn { .. }
        );
        if is_call {
            self.block_vconst_cache.clear();
        }
        self.vc.insts.push(VInst {
            kind,
            ops_start: start,
            ops_len: len as u16,
            is_call,
            move_dst: VInst::NO_MOVE,
            move_src: VInst::NO_MOVE,
            ir_inst: self.cur_ir_inst,
        });
    }

    /// Emits a real instruction built with placeholders.
    pub(crate) fn real(&mut self, build: impl FnOnce(&mut OpList) -> A64Inst) {
        let mut o = OpList::default();
        let inst = build(&mut o);
        self.emit(MKind::Real(inst), o);
    }

    /// `dst = src` (same class), marked as a move for coalescing.
    pub(crate) fn mov(&mut self, dst: VReg, src: VReg) {
        let class = self.vc.classes[dst.index()];
        let mut o = OpList::default();
        let inst = if class == RegClass::Gpr64 {
            A64Inst::mov(Size::X, o.dg(dst), o.ug(src))
        } else {
            A64Inst::vmov(o.dv(dst), o.uv(src))
        };
        self.emit(MKind::Real(inst), o);
        self.vc.insts.last_mut().unwrap().set_move(dst, src);
    }

    /// A fresh GPR holding the 64-bit constant `bits` (rematerializable), reusing
    /// a dominating preheader-hoisted `VReg` when inside a non-cold loop.
    pub(crate) fn iconst(&mut self, bits: u64) -> VReg {
        if !self.is_o0
            && self.cfg.blocks[self.cur as usize].loop_depth > 0
            && !self.cfg.blocks[self.cur as usize].cold
            && let Some(&(def_mb, r)) = self.hoisted_imms.get(&bits)
            && self.cfg.dominates(def_mb, self.cur)
        {
            return r;
        }
        let d = self.new_g();
        self.vc.remat[d.index()] = Some(RematKind::ConstInt(bits));
        let mut o = OpList::default();
        o.dg(d);
        self.emit(MKind::Const { bits }, o);
        d
    }

    fn materialize_hoisted_for_block(&mut self, mb: MBlock) {
        if self.is_o0 {
            return;
        }
        if let Some(plan) = self.hoisted_imms_plan.remove(&mb) {
            for bits in plan {
                let d = self.new_g();
                self.vc.remat[d.index()] = Some(RematKind::ConstInt(bits));
                let mut o = OpList::default();
                o.dg(d);
                self.emit(MKind::Const { bits }, o);
                self.hoisted_imms.insert(bits, (mb, d));
            }
        }
        if let Some(vplan) = self.hoisted_vconsts_plan.remove(&mb) {
            for (bytes, target_blocks) in vplan {
                let d = self.new_f();
                // Leave `remat` as `None` so `wz-regalloc` keeps hoisted vector constants
                // pinned across the loop instead of rematerializing `movi` inside the loop.
                let mut o = OpList::default();
                o.dv(d);
                let idx = self.vc.push_vconst(bytes);
                self.emit(MKind::VConst { idx }, o);
                self.hoisted_vconsts
                    .entry(bytes)
                    .or_default()
                    .push((mb, d, target_blocks));
            }
        }
    }

    /// A fresh FP register holding a scalar constant.
    pub(crate) fn fconst(&mut self, size: FpSize, bits: u64) -> VReg {
        let d = self.new_f();
        self.vc.remat[d.index()] = Some(if size == FpSize::S {
            RematKind::ConstF32(bits as u32)
        } else {
            RematKind::ConstF64(bits)
        });
        let mut o = OpList::default();
        o.dv(d);
        self.emit(MKind::FConst { size, bits }, o);
        d
    }

    /// Materializes a constant part (`Part::Vec` constants are always zero here;
    /// non-zero vector constants are lowered from `ConstVec` directly).
    pub(crate) fn part_const(&mut self, p: Part, bits: u64) -> VReg {
        match p {
            Part::Gpr => self.iconst(bits),
            Part::Fp(s) => self.fconst(s, bits),
            Part::Vec => self.vzero(),
        }
    }

    /// A fresh vector register holding all-zero bits.
    pub(crate) fn vzero(&mut self) -> VReg {
        let d = self.new_f();
        self.vc.remat[d.index()] = Some(RematKind::ConstVecByte(0));
        self.real(|o| A64Inst::VecMovi {
            arr: crate::enc::VArr::D2,
            rd: o.dv(d),
            imm8: 0,
            shift: 0,
            invert: false,
        });
        d
    }

    // ------------------------------------------------------------------ values

    /// Registers holding `v` (materializing constants at the current point, or reusing
    /// a loop-hoisted rematerializable `VReg` when planned).
    pub(crate) fn regs(&mut self, v: ValueId) -> Result<Vec<VReg>, CodegenError> {
        match self.vals.get(v.index()) {
            Some(&ValState::Reg1(r)) => Ok(vec![r]),
            Some(ValState::Regs(r)) => Ok(r.clone()),
            Some(&ValState::Const1(p, bits)) => Ok(vec![self.part_const(p, bits)]),
            Some(ValState::Const(parts)) => {
                let parts = parts.clone();
                Ok(parts
                    .into_iter()
                    .map(|(p, bits)| self.part_const(p, bits))
                    .collect())
            }
            Some(&ValState::FrameAddr(slot)) => {
                if let Some(&(_, r)) = self.block_remat_cache.iter().find(|&&(id, _)| id == v) {
                    return Ok(vec![r]);
                }
                let r = self.frame_addr(slot, 0);
                self.block_remat_cache.push((v, r));
                Ok(vec![r])
            }
            Some(&ValState::SymAddr { sym, got }) => {
                if let Some(&(_, r)) = self.block_remat_cache.iter().find(|&&(id, _)| id == v) {
                    return Ok(vec![r]);
                }
                let r = self.sym_addr(sym, 0, got);
                self.block_remat_cache.push((v, r));
                Ok(vec![r])
            }
            Some(ValState::Unset) => {
                // Forward reference (only possible through phis of not-yet-lowered
                // blocks): allocate the registers now; the definition fills them.
                let parts = type_parts(self.ty(v))?;
                if parts.len() == 1 {
                    let r = self.new_part(parts[0]);
                    self.vals[v.index()] = ValState::Reg1(r);
                    return Ok(vec![r]);
                }
                let r: Vec<VReg> = parts.into_iter().map(|p| self.new_part(p)).collect();
                self.vals[v.index()] = ValState::Regs(r.clone());
                Ok(r)
            }
            None => Err(CodegenError::new(format!("wz-arm64: invalid value {v:?}"))),
        }
    }

    /// The single register of a scalar value (zero heap allocation on the fast path).
    pub(crate) fn reg(&mut self, v: ValueId) -> Result<VReg, CodegenError> {
        match self.vals.get(v.index()) {
            Some(&ValState::Reg1(r)) => Ok(r),
            Some(&ValState::Const1(p, bits)) => Ok(self.part_const(p, bits)),
            Some(&ValState::FrameAddr(slot)) => {
                if let Some(&(_, r)) = self.block_remat_cache.iter().find(|&&(id, _)| id == v) {
                    return Ok(r);
                }
                let r = self.frame_addr(slot, 0);
                self.block_remat_cache.push((v, r));
                Ok(r)
            }
            Some(&ValState::SymAddr { sym, got }) => {
                if let Some(&(_, r)) = self.block_remat_cache.iter().find(|&&(id, _)| id == v) {
                    return Ok(r);
                }
                let r = self.sym_addr(sym, 0, got);
                self.block_remat_cache.push((v, r));
                Ok(r)
            }
            Some(ValState::Regs(r)) => r
                .first()
                .copied()
                .ok_or_else(|| CodegenError::new(format!("wz-arm64: value {v:?} has no register"))),
            Some(ValState::Const(parts)) => {
                let Some(&(p, bits)) = parts.first() else {
                    return Err(CodegenError::new(format!("wz-arm64: value {v:?} has no register")));
                };
                Ok(self.part_const(p, bits))
            }
            Some(ValState::Unset) => {
                let parts = type_parts(self.ty(v))?;
                if parts.len() == 1 {
                    let r = self.new_part(parts[0]);
                    self.vals[v.index()] = ValState::Reg1(r);
                    return Ok(r);
                }
                let r: Vec<VReg> = parts.into_iter().map(|p| self.new_part(p)).collect();
                let first = r.first().copied();
                self.vals[v.index()] = ValState::Regs(r);
                first.ok_or_else(|| CodegenError::new(format!("wz-arm64: value {v:?} has no register")))
            }
            None => Err(CodegenError::new(format!("wz-arm64: invalid value {v:?}"))),
        }
    }

    /// Integer constant value of `v` (masked to its width), if known.
    pub(crate) fn const_int(&self, v: ValueId) -> Option<u128> {
        match self.vals.get(v.index())? {
            ValState::Const1(Part::Gpr, lo) => {
                int_bits(self.ty(v))?;
                Some(u128::from(*lo))
            }
            ValState::Const(parts) => {
                let ty = self.ty(v);
                int_bits(ty)?;
                match parts.as_slice() {
                    [(Part::Gpr, lo)] => Some(u128::from(*lo)),
                    [(Part::Gpr, lo), (Part::Gpr, hi)] => Some(u128::from(*lo) | (u128::from(*hi) << 64)),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Defines `v` as living in `regs`.
    pub(crate) fn set(&mut self, v: ValueId, regs: Vec<VReg>) {
        if regs.len() == 1 {
            self.set1(v, regs[0]);
            return;
        }
        match std::mem::replace(&mut self.vals[v.index()], ValState::Unset) {
            ValState::Reg1(existing) => {
                if let Some(&s) = regs.first() {
                    self.mov(existing, s);
                }
                self.vals[v.index()] = ValState::Reg1(existing);
            }
            ValState::Regs(existing) => {
                for (d, s) in existing.iter().zip(regs) {
                    self.mov(*d, s);
                }
                self.vals[v.index()] = ValState::Regs(existing);
            }
            _ => self.vals[v.index()] = ValState::Regs(regs),
        }
    }

    pub(crate) fn set1(&mut self, v: ValueId, r: VReg) {
        match self.vals[v.index()] {
            ValState::Reg1(existing) => self.mov(existing, r),
            ValState::Regs(ref existing) => {
                if let Some(&d) = existing.first() {
                    self.mov(d, r);
                }
            }
            _ => self.vals[v.index()] = ValState::Reg1(r),
        }
    }

    /// Defines `v` as a constant of its type with raw bits `bits`.
    fn set_const(&mut self, v: ValueId, bits: u128) -> Result<(), CodegenError> {
        let ty = self.ty(v);
        let parts = type_parts(ty)?;
        let single: Option<(Part, u64)> = match parts.as_slice() {
            [Part::Gpr] => {
                let w = int_bits(ty).unwrap_or(64);
                Some((Part::Gpr, (bits & mask128(w)) as u64))
            }
            [Part::Fp(FpSize::H)] => Some((Part::Fp(FpSize::H), u64::from(bits as u16))),
            [Part::Fp(FpSize::S)] => Some((Part::Fp(FpSize::S), u64::from(bits as u32))),
            [Part::Fp(s)] => Some((Part::Fp(*s), bits as u64)),
            [p] if bits == 0 => Some((*p, 0)),
            _ => None,
        };
        if let Some((p, b)) = single {
            match self.vals[v.index()] {
                ValState::Reg1(d) => {
                    let s = self.part_const(p, b);
                    self.mov(d, s);
                    return Ok(());
                }
                ValState::Regs(ref existing) => {
                    if let Some(&d) = existing.first() {
                        let s = self.part_const(p, b);
                        self.mov(d, s);
                    }
                    return Ok(());
                }
                _ => {
                    self.vals[v.index()] = ValState::Const1(p, b);
                    return Ok(());
                }
            }
        }
        let vals: Vec<(Part, u64)> = match parts.as_slice() {
            [Part::Gpr, Part::Gpr] if ty == TypeId::I128 => {
                vec![(Part::Gpr, bits as u64), (Part::Gpr, (bits >> 64) as u64)]
            }
            ps => {
                if bits != 0 {
                    return Err(CodegenError::unsupported(&format!("constant of type {ty}")));
                }
                ps.iter().map(|&p| (p, 0)).collect()
            }
        };
        if let ValState::Regs(existing) = &self.vals[v.index()] {
            let existing = existing.clone();
            for (d, (p, b)) in existing.iter().zip(vals) {
                let s = self.part_const(p, b);
                self.mov(*d, s);
            }
            return Ok(());
        }
        self.vals[v.index()] = ValState::Const(vals);
        Ok(())
    }

    // ----------------------------------------------------------- narrow helpers

    /// `src` masked to `bits` (canonical zero-extension); identity for 64.
    pub(crate) fn zext_from(&mut self, src: VReg, bits: u8) -> VReg {
        match bits {
            64.. => src,
            32 => {
                let d = self.new_g();
                self.real(|o| A64Inst::mov(Size::W, o.dg(d), o.ug(src)));
                d
            }
            b => {
                let d = self.new_g();
                let m = (1u64 << b) - 1;
                self.real(|o| {
                    A64Inst::logic_imm(LogicImmOp::And, Size::W, o.dg(d), o.ug(src), m).expect("mask is a bitmask")
                });
                d
            }
        }
    }

    /// Canonical zero-extension for a value already produced by a `sz(bits)`
    /// (`Size::W` for `bits <= 32`, `Size::X` for `64`) instruction. Because
    /// AArch64 32-bit register writes clear bits `63..32`, `bits >= 32` is a no-op.
    pub(crate) fn zext_subword(&mut self, src: VReg, bits: u8) -> VReg {
        if bits < 32 {
            self.zext_from(src, bits)
        } else {
            src
        }
    }

    /// `src` (low `bits` significant) sign-extended to 64 bits.
    pub(crate) fn sext_from(&mut self, src: VReg, bits: u8) -> VReg {
        if bits >= 64 {
            return src;
        }
        let d = self.new_g();
        self.real(|o| A64Inst::sext(Size::X, o.dg(d), o.ug(src), bits));
        d
    }

    // ------------------------------------------------------------------ driver

    fn lower_all(&mut self) -> Result<(), CodegenError> {
        let nb = self.cfg.blocks.len();
        self.vc.blocks.clear();
        self.vc.blocks.reserve(nb);
        for i in 0..nb {
            let b = &self.cfg.blocks[i];
            self.vc.blocks.push(VBlock {
                succs: b.succs.iter().map(|&s| wz_regalloc::Block(s)).collect(),
                preds: b.preds.iter().map(|&p| wz_regalloc::Block(p)).collect(),
                phi_inputs: vec![Vec::new(); b.preds.len()],
                loop_depth: b.loop_depth,
                cold: b.cold,
                ..VBlock::default()
            });
        }
        // Phi destinations of multi-predecessor blocks are created up front so that
        // predecessors lowered earlier (forward edges) can name them.
        for mb in 0..nb {
            if self.cfg.blocks[mb].preds.len() > 1
                && let Some(bb) = self.cfg.blocks[mb].ir
            {
                let mut phis = Vec::new();
                for iid in self.f.block_insts(bb) {
                    let inst = self.f.insts[iid.index()];
                    if inst.op != Opcode::Phi {
                        break;
                    }
                    phis.extend(self.regs(inst.result)?);
                }
                self.vc.blocks[mb].phis = phis;
            }
        }
        for mb in 0..nb {
            self.cur = mb as MBlock;
            self.block_remat_cache.clear();
            self.block_vconst_cache.clear();
            self.live_flags_state = None;
            let start = self.vc.insts.len() as u32;
            match self.cfg.blocks[mb].ir {
                None => {
                    // Edge-split block: jump to its single successor.
                    self.run_entry_actions()?;
                    self.materialize_hoisted_for_block(mb as MBlock);
                    let target = self.cfg.blocks[mb].succs[0];
                    self.emit_jump(target)?;
                }
                Some(bb) => {
                    if mb == 0 {
                        self.lower_entry()?;
                    }
                    self.run_entry_actions()?;
                    self.materialize_hoisted_for_block(mb as MBlock);
                    self.lower_block(bb)?;
                }
            }
            let end = self.vc.insts.len() as u32;
            self.vc.blocks[mb].start = start;
            self.vc.blocks[mb].end = end;
        }
        Ok(())
    }

    fn lower_block(&mut self, bb: BlockId) -> Result<(), CodegenError> {
        let f = self.f;
        let single_pred = self.cfg.ir_preds[bb.index()].len() == 1;
        for iid in f.block_insts(bb) {
            let inst = &f.insts[iid.index()];
            if inst.op == Opcode::Phi {
                if single_pred {
                    // Trivial phi: alias its only incoming value.
                    let pred = self.cfg.ir_preds[bb.index()][0];
                    let input = f
                        .phi_incomings(inst)
                        .into_iter()
                        .find(|(p, _)| *p == pred)
                        .map(|(_, v)| v)
                        .ok_or_else(|| CodegenError::new("wz-arm64: phi without incoming value".into()))?;
                    self.alias(inst.result, input)?;
                }
                continue;
            }
            self.cur_ir_inst = Some(iid.raw());
            self.lower_inst(iid, inst)?;
        }
        self.cur_ir_inst = None;
        Ok(())
    }

    /// Defines `dst` as the same value as `src`.
    pub(crate) fn alias(&mut self, dst: ValueId, src: ValueId) -> Result<(), CodegenError> {
        match &self.vals[src.index()] {
            &ValState::Const1(p, b) if matches!(self.vals[dst.index()], ValState::Unset) => {
                self.vals[dst.index()] = ValState::Const1(p, b);
                return Ok(());
            }
            &ValState::Reg1(r) => {
                self.set1(dst, r);
                return Ok(());
            }
            s @ (ValState::FrameAddr(_) | ValState::SymAddr { .. })
                if matches!(self.vals[dst.index()], ValState::Unset) =>
            {
                let cloned = s.clone();
                self.vals[dst.index()] = cloned;
                return Ok(());
            }
            _ => {}
        }
        match self.vals[src.index()].clone() {
            ValState::Const(parts) if matches!(self.vals[dst.index()], ValState::Unset) => {
                self.vals[dst.index()] = ValState::Const(parts);
                Ok(())
            }
            _ => {
                let r = self.regs(src)?;
                self.set(dst, r);
                Ok(())
            }
        }
    }

    /// Entry: incoming arguments.
    fn lower_entry(&mut self) -> Result<(), CodegenError> {
        if self.f.meta.calling_conv == wz_target::CallingConv::Naked
            || self.f.sig.calling_conv == wz_target::CallingConv::Naked
        {
            return Ok(());
        }
        let f = self.f;
        let n = f.sig.params.len();
        let plan = abi::plan_args_for_os(self.mi.m.target.os, &f.sig, &f.sig.params, n)?;
        let mut o = OpList::default();
        let mut pending: Vec<(usize, Vec<VReg>)> = Vec::new();
        let mut stack_loads: Vec<(VReg, u32, u32, Part)> = Vec::new();
        for (i, locs) in plan.args.iter().enumerate() {
            let parts = type_parts(f.sig.params[i])?;
            let mut regs = Vec::new();
            for (loc, p) in locs.iter().zip(&parts) {
                let v = self.new_part(*p);
                match *loc {
                    abi::ArgLoc::Reg(r) => {
                        o.raw(def_fixed(v, r));
                    }
                    abi::ArgLoc::Stack { off, size } => stack_loads.push((v, off, size, *p)),
                }
                regs.push(v);
            }
            pending.push((i, regs));
        }
        self.emit(MKind::Args, o);
        for (v, off, size, p) in stack_loads {
            self.load_in_arg(v, off, size, p);
        }
        for (i, regs) in pending {
            let pv = f.params[i];
            let ty = f.sig.params[i];
            let skip_zext = f.sig.param_attr(i).ext == wz_ir::AbiExt::Zext;
            let regs = match int_bits(ty) {
                // `AbiExt::Zext` guarantees bits `31..b` are zero, NOT bits `63..32`;
                // emit `mov wD, wR` (`zext_from(r, 32)`) instead of `and #mask` to
                // clear bits `63..32` cheaply while upholding 64-bit canonicalization.
                Some(b) if b < 32 && skip_zext => vec![self.zext_from(regs[0], 32)],
                Some(b) if b < 64 => vec![self.zext_from(regs[0], b)],
                _ => regs,
            };
            self.set(pv, regs);
        }
        Ok(())
    }

    // ------------------------------------------------------------- instructions

    #[inline]
    pub(crate) fn is_fused(&self, v: ValueId) -> bool {
        self.fused.get(v.index()).copied().unwrap_or(false)
    }

    #[inline]
    pub(crate) fn is_reg_off_mem_only(&self, v: ValueId) -> bool {
        self.reg_off_mem_only.get(v.index()).copied().unwrap_or(false)
    }

    #[inline]
    pub(crate) fn is_reg_off_no_same_block_fold(&self, v: ValueId) -> bool {
        self.reg_off_no_same_block_fold
            .get(v.index())
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    pub(crate) fn is_low_bits_only(&self, v: ValueId) -> bool {
        self.low_bits_only.get(v.index()).copied().unwrap_or(false)
    }

    #[inline]
    pub(crate) fn is_shrn_movemask_val(&self, v: ValueId) -> bool {
        self.shrn_movemask_vals.get(v.index()).copied().unwrap_or(false)
    }

    #[inline]
    pub(crate) fn use_count(&self, v: ValueId) -> u32 {
        self.uses.get(v.index()).copied().unwrap_or(2)
    }

    fn lower_inst(&mut self, iid: InstId, inst: &Inst) -> Result<(), CodegenError> {
        let f = self.f;
        let ops = f.inst_raw_operands(inst);
        let res = inst.result;
        let v = |k: usize| ValueId::new(ops[k]);
        let pure_unused = res.is_valid() && self.uses.get(res.index()) == Some(&0) && is_pure(inst.op);
        if pure_unused || (res.is_valid() && self.is_fused(res)) {
            return Ok(());
        }
        let _ = iid;
        match inst.op {
            Opcode::ConstInt => {
                let wz_ir::ConstData::Int(bits) = f.aux_consts[inst.ops_start as usize] else {
                    return Err(CodegenError::new("wz-arm64: malformed ConstInt".into()));
                };
                self.set_const(res, bits)?;
                Ok(())
            }
            Opcode::ConstFloat => {
                let wz_ir::ConstData::Float(bits) = f.aux_consts[inst.ops_start as usize] else {
                    return Err(CodegenError::new("wz-arm64: malformed ConstFloat".into()));
                };
                self.set_const(res, bits)
            }
            Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison => self.set_const(res, 0),
            Opcode::ConstVec => self.lower_const_vec(inst, res),
            Opcode::ExtractResult => {
                let pair = v(0);
                if self.ty(pair) == TypeId::TOKEN {
                    let outs = self.multi_results.get(&pair).ok_or_else(|| {
                        CodegenError::new("wz-arm64: extract_result on non-inline-asm token".into())
                    })?;
                    let &reg = outs.get(inst.aux as usize).ok_or_else(|| {
                        CodegenError::new(format!(
                            "wz-arm64: extract_result index {} out of range for inline asm ({} outputs)",
                            inst.aux,
                            outs.len()
                        ))
                    })?;
                    self.set(res, vec![reg]);
                    return Ok(());
                }
                if let Some((elem, count)) = self.ty(pair).multi_elements() {
                    let idx = inst.aux as usize;
                    if idx >= usize::from(count) {
                        return Err(CodegenError::new(format!(
                            "wz-arm64: extract_result index {idx} out of range for multi-return ({count})"
                        )));
                    }
                    let ne = type_parts(elem)?.len();
                    let lo = idx * ne;
                    let hi = lo + ne;
                    if let ValState::Const(parts) = self.vals[pair.index()].clone() {
                        let sel = parts[lo..hi].to_vec();
                        if matches!(self.vals[res.index()], ValState::Unset) {
                            self.vals[res.index()] = ValState::Const(sel);
                            return Ok(());
                        }
                    }
                    let r = self.regs(pair)?;
                    self.set(res, r[lo..hi].to_vec());
                    return Ok(());
                }
                let (a, _) = self
                    .ty(pair)
                    .pair_elements()
                    .ok_or_else(|| CodegenError::new("wz-arm64: extract_result on non-pair".into()))?;
                let na = type_parts(a)?.len();
                if let ValState::Const(parts) = self.vals[pair.index()].clone() {
                    let sel: Vec<_> = if inst.aux == 0 { parts[..na].to_vec() } else { parts[na..].to_vec() };
                    if matches!(self.vals[res.index()], ValState::Unset) {
                        self.vals[res.index()] = ValState::Const(sel);
                        return Ok(());
                    }
                }
                let r = self.regs(pair)?;
                let sel = if inst.aux == 0 { r[..na].to_vec() } else { r[na..].to_vec() };
                self.set(res, sel);
                Ok(())
            }
            Opcode::Jump => {
                let target = BlockId::new(ops[0]);
                self.lower_edge_jump(target)
            }
            Opcode::Branch => self.lower_branch(inst),
            Opcode::Switch => self.lower_switch(inst),
            Opcode::Return => {
                let vals: Vec<ValueId> = ops.iter().map(|&w| ValueId::new(w)).collect();
                self.lower_return(&vals)
            }
            Opcode::Unreachable => {
                self.emit(MKind::Unreachable { imm: 1 }, OpList::default());
                Ok(())
            }
            Opcode::Trap => {
                self.emit(MKind::Trap { imm: 1 }, OpList::default());
                Ok(())
            }
            Opcode::Call | Opcode::IndirectCall | Opcode::TailCall | Opcode::Invoke => self.lower_call_inst(inst),
            Opcode::LandingPad => self.lower_landing_pad(inst),
            Opcode::Resume => {
                if self.mi.m.target.object_format() == ObjectFormat::Coff {
                    return Err(CodegenError::unsupported("resume on Windows COFF"));
                }
                let e = self.reg(v(0))?;
                let sym = self.mi.helper(HelperId::UnwindResume);
                self.call_helper(sym, vec![(e, crate::regs::px(0))], &[]);
                self.emit(MKind::Unreachable { imm: 1 }, OpList::default());
                Ok(())
            }
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::SDiv
            | Opcode::UDiv
            | Opcode::SRem
            | Opcode::URem
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor
            | Opcode::Shl
            | Opcode::LShr
            | Opcode::AShr
            | Opcode::Rotl
            | Opcode::Rotr => self.lower_int_binop(inst.op, v(0), v(1), res),
            Opcode::Neg | Opcode::Not | Opcode::Clz | Opcode::Ctz | Opcode::Popcnt | Opcode::Bswap | Opcode::BitRev => {
                self.lower_int_unop(inst.op, v(0), res)
            }
            Opcode::AddOverflow | Opcode::SubOverflow | Opcode::MulOverflow => {
                let signed = inst.flags.contains(wz_ir::InstFlags::SIGNED);
                self.lower_overflow(inst.op, signed, v(0), v(1), res)
            }
            Opcode::AddCarry | Opcode::SubBorrow => self.lower_carry(inst.op, v(0), v(1), v(2), res),
            Opcode::ICmp => {
                let pred = wz_ir::ICmpPred::from_u16(inst.aux)
                    .ok_or_else(|| CodegenError::new("wz-arm64: bad icmp predicate".into()))?;
                if self.ty(v(0)).is_vec() {
                    return self.lower_vec_icmp(pred, v(0), v(1), res);
                }
                let cond = self.icmp_flags(pred, v(0), v(1))?;
                let d = self.cset(cond);
                self.set1(res, d);
                if !self.is_o0 {
                    // Snapshot after `cmp` + `cset` so subsequent `Select`s / `Branch` in this
                    // block can reuse NZCV directly if nothing emitted afterward modifies flags.
                    // When all consumers reuse the flags, `vcode::eliminate_dead_insts` drops `cset`.
                    self.live_flags_state = Some((res, cond, self.vc.insts.len()));
                }
                Ok(())
            }
            Opcode::Select => self.lower_select_with_live_flags(v(0), v(1), v(2), res),
            Opcode::Trunc | Opcode::ZExt | Opcode::SExt | Opcode::PtrToInt | Opcode::IntToPtr | Opcode::Bitcast => {
                self.lower_cast(inst.op, v(0), res)
            }
            Opcode::FAdd
            | Opcode::FSub
            | Opcode::FMul
            | Opcode::FDiv
            | Opcode::FRem
            | Opcode::FMin
            | Opcode::FMax
            | Opcode::FCopySign => self.lower_fbinop(inst.op, v(0), v(1), res),
            Opcode::FNeg
            | Opcode::FAbs
            | Opcode::FSqrt
            | Opcode::FCeil
            | Opcode::FFloor
            | Opcode::FTrunc
            | Opcode::FRound => self.lower_funop(inst.op, v(0), res),
            Opcode::Fma => self.lower_fma(v(0), v(1), v(2), res),
            Opcode::FCmp => {
                let pred = wz_ir::FCmpPred::from_u16(inst.aux)
                    .ok_or_else(|| CodegenError::new("wz-arm64: bad fcmp predicate".into()))?;
                self.lower_fcmp(pred, v(0), v(1), res)
            }
            Opcode::FPTrunc | Opcode::FPExt => self.lower_fpconv(v(0), res),
            Opcode::SIToFP | Opcode::UIToFP => self.lower_int_to_fp(inst.op == Opcode::SIToFP, v(0), res),
            Opcode::FPToSI | Opcode::FPToUI | Opcode::FPToSISat | Opcode::FPToUISat => {
                let signed = matches!(inst.op, Opcode::FPToSI | Opcode::FPToSISat);
                let sat = matches!(inst.op, Opcode::FPToSISat | Opcode::FPToUISat);
                self.lower_fp_to_int(signed, sat, v(0), res)
            }
            Opcode::AddrOfSlot => {
                let slot = ops[0];
                if self.is_o0 && matches!(self.vals[res.index()], ValState::Unset) {
                    self.vals[res.index()] = ValState::FrameAddr(slot);
                    return Ok(());
                }
                let d = self.frame_addr(slot, 0);
                self.set1(res, d);
                Ok(())
            }
            Opcode::AddrOfGlobal => {
                let is_func = inst.flags.contains(wz_ir::InstFlags::GLOBAL_IS_FUNC);
                if self.is_o0
                    && matches!(self.vals[res.index()], ValState::Unset)
                    && let Some((sym, got)) = self.resolve_non_tls_global(is_func, ops[0])?
                {
                    self.vals[res.index()] = ValState::SymAddr { sym, got };
                    return Ok(());
                }
                let d = self.global_addr(is_func, ops[0])?;
                self.set1(res, d);
                Ok(())
            }
            Opcode::PtrOffset => self.lower_ptr_offset(v(0), v(1), res),
            Opcode::Load => self.lower_load(v(0), res, inst.flags.contains(wz_ir::InstFlags::VOLATILE)),
            Opcode::Store => self.lower_store(v(0), v(1), inst.flags.contains(wz_ir::InstFlags::VOLATILE)),
            Opcode::Memcpy | Opcode::Memmove => self.lower_memcpy(
                inst.op == Opcode::Memmove,
                v(0),
                v(1),
                v(2),
                inst.flags.contains(wz_ir::InstFlags::VOLATILE),
            ),
            Opcode::Memset => self.lower_memset(v(0), v(1), v(2)),
            Opcode::LifetimeStart | Opcode::LifetimeEnd => Ok(()),
            Opcode::AtomicLoad => self.lower_atomic_load(inst, v(0), res),
            Opcode::AtomicStore => self.lower_atomic_store(inst, v(0), v(1)),
            Opcode::AtomicRmw => {
                let op = wz_ir::AtomicRmwOp::from_u16(inst.aux)
                    .ok_or_else(|| CodegenError::new("wz-arm64: bad atomic rmw op".into()))?;
                self.lower_atomic_rmw(inst, op, v(0), v(1), res)
            }
            Opcode::AtomicCmpXchg => self.lower_cmpxchg(inst, v(0), v(1), v(2), res),
            Opcode::Fence => {
                if !inst.flags.contains(wz_ir::InstFlags::SINGLE_THREAD) {
                    let order = AtomicOrder::from_u8(inst.aux as u8).unwrap_or(AtomicOrder::SeqCst);
                    match order {
                        AtomicOrder::Relaxed => {}
                        AtomicOrder::Acquire => {
                            self.real(|_| A64Inst::dmb(crate::enc::BarrierOpt::IshLd));
                        }
                        AtomicOrder::Release | AtomicOrder::AcqRel | AtomicOrder::SeqCst => {
                            self.real(|_| A64Inst::dmb(crate::enc::BarrierOpt::Ish));
                        }
                    }
                }
                Ok(())
            }
            Opcode::InlineAsm => self.lower_inline_asm(inst),
            Opcode::VecSplat => self.lower_vec_splat(v(0), res),
            Opcode::VecExtractLane => self.lower_vec_extract_lane(v(0), inst.aux, res),
            Opcode::VecInsertLane => self.lower_vec_insert_lane(v(0), inst.aux, v(1), res),
            Opcode::VecShuffle => self.lower_vec_shuffle(inst, v(0), v(1), res),
            Opcode::VecSwizzle => self.lower_vec_swizzle(v(0), v(1), res),
            Opcode::VecReduceAdd
            | Opcode::VecReduceMin
            | Opcode::VecReduceMax
            | Opcode::VecReduceUMin
            | Opcode::VecReduceUMax
            | Opcode::VecReduceAnd
            | Opcode::VecReduceOr
            | Opcode::VecReduceXor => self.lower_vec_reduce(inst.op, v(0), res),
            Opcode::VecPopcnt => self.lower_vec_int_unop(inst.op, v(0), res),
            Opcode::VecAddSatS
            | Opcode::VecAddSatU
            | Opcode::VecSubSatS
            | Opcode::VecSubSatU => self.lower_vec_int_binop(inst.op, v(0), v(1), res),
            Opcode::VecSDot => self.lower_vec_dot(true, ops, res),
            Opcode::VecUDot => self.lower_vec_dot(false, ops, res),
            Opcode::VecSadZero => self.lower_vec_sad_zero(ops, res),
            Opcode::VecMovemask => self.lower_vec_movemask(v(0), res),
            Opcode::VecSelect => self.lower_vec_select(inst, v(0), v(1), v(2), res),
            other => Err(CodegenError::unsupported(other.as_str())),
        }
    }

    // ------------------------------------------------------------- terminators

    fn emit_jump(&mut self, target: MBlock) -> Result<(), CodegenError> {
        // Phi inputs along this edge.
        let tb = target as usize;
        if self.cfg.blocks[tb].preds.len() > 1 {
            let pred_index = self.cfg.blocks[tb]
                .preds
                .iter()
                .position(|&p| p == self.cur)
                .ok_or_else(|| CodegenError::new("wz-arm64: CFG edge mismatch".into()))?;
            let ir_pred = match self.cfg.blocks[self.cur as usize].ir {
                Some(b) => b,
                None => self.split_source(self.cur)?,
            };
            let target_ir = self.cfg.blocks[tb]
                .ir
                .ok_or_else(|| CodegenError::new("wz-arm64: split block with phis".into()))?;
            let mut inputs = Vec::new();
            for iid in self.f.block_insts(target_ir) {
                let inst = self.f.insts[iid.index()];
                if inst.op != Opcode::Phi {
                    break;
                }
                let val = self
                    .f
                    .phi_incomings(&inst)
                    .into_iter()
                    .find(|(p, _)| *p == ir_pred)
                    .map(|(_, v)| v)
                    .ok_or_else(|| CodegenError::new("wz-arm64: phi missing incoming edge".into()))?;
                let regs = self.regs(val)?;
                // Each phi input must be a distinct use; copy duplicates so the
                // allocator sees independent values only when needed.
                inputs.extend(regs);
            }
            self.vc.blocks[tb].phi_inputs[pred_index] = inputs;
        }
        self.emit(MKind::Jump { target }, OpList::default());
        Ok(())
    }

    /// The IR block whose edge a split block carries.
    fn split_source(&self, mb: MBlock) -> Result<BlockId, CodegenError> {
        let pred = self.cfg.blocks[mb as usize].preds[0];
        self.cfg.blocks[pred as usize]
            .ir
            .ok_or_else(|| CodegenError::new("wz-arm64: split block without IR predecessor".into()))
    }

    fn cur_ir(&self) -> BlockId {
        self.cfg.blocks[self.cur as usize].ir.expect("IR block")
    }

    pub(crate) fn edge(&self, to: BlockId) -> MBlock {
        self.cfg.edge_target[&(self.cur_ir().raw(), to.raw())]
    }

    fn lower_edge_jump(&mut self, to: BlockId) -> Result<(), CodegenError> {
        let t = self.edge(to);
        self.emit_jump(t)
    }

    /// Matches a branch-only single-bit test on an `ICmp` instruction:
    /// - `ICmp(Eq|Ne, And(x, 1 << k), 0 | (1 << k))` -> `(x, k, nonzero, single_use_and)`
    /// - `ICmp(Slt|Sge, x, 0)` / `ICmp(Sgt|Sle, 0, x)` -> `(x, bits - 1, is_lt_zero, None)`
    fn match_branch_bit_test(&self, bb: BlockId, icmp: &Inst) -> Option<(ValueId, u8, bool, Option<ValueId>)> {
        let dops = self.f.inst_raw_operands(icmp);
        if dops.len() < 2 {
            return None;
        }
        let pred = wz_ir::ICmpPred::from_u16(icmp.aux)?;
        let (a, b) = (ValueId::new(dops[0]), ValueId::new(dops[1]));
        let ty = self.ty(a);
        if ty.is_vec() {
            return None;
        }
        let bits = int_bits(ty)?;
        if bits == 0 || bits > 64 {
            return None;
        }
        let full_mask = mask64(bits);

        if matches!(pred, wz_ir::ICmpPred::Eq | wz_ir::ICmpPred::Ne) {
            for (lhs, rhs) in [(a, b), (b, a)] {
                let Some(raw_c) = self.ir_const_int(rhs) else {
                    continue;
                };
                let c = (raw_c as u64) & full_mask;
                let Some(def) = self.def_inst(lhs) else {
                    continue;
                };
                let aops = self.f.inst_raw_operands(def);
                if def.op == Opcode::Trunc && bits == 1 && aops.len() == 1 {
                    let src = ValueId::new(aops[0]);
                    if self.ty(src).is_vec()
                        || int_bits(self.ty(src)).is_none_or(|sb| sb == 0 || sb > 64)
                        || self.is_fused(src)
                    {
                        continue;
                    }
                    let nonzero = if c == 0 {
                        pred == wz_ir::ICmpPred::Ne
                    } else {
                        pred == wz_ir::ICmpPred::Eq
                    };
                    let fused_trunc = (self.uses.get(lhs.index()).copied().unwrap_or(0) == 1
                        && self.in_block(lhs, bb))
                        .then_some(lhs);
                    return Some((src, 0, nonzero, fused_trunc));
                }
                if def.op != Opcode::And {
                    continue;
                }
                if aops.len() < 2 {
                    continue;
                }
                let (la, lb) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
                let (src, mask) = match (self.ir_const_int(la), self.ir_const_int(lb)) {
                    (None, Some(m)) => (la, (m as u64) & full_mask),
                    (Some(m), None) => (lb, (m as u64) & full_mask),
                    _ => continue,
                };
                if !mask.is_power_of_two() || self.is_fused(src) {
                    continue;
                }
                let bit = mask.trailing_zeros() as u8;
                if bit >= bits {
                    continue;
                }
                let nonzero = if c == 0 {
                    pred == wz_ir::ICmpPred::Ne
                } else if c == mask {
                    pred == wz_ir::ICmpPred::Eq
                } else {
                    continue;
                };
                let fused_and = (self.uses.get(lhs.index()).copied().unwrap_or(0) == 1
                    && self.in_block(lhs, bb))
                    .then_some(lhs);
                return Some((src, bit, nonzero, fused_and));
            }
        }

        if self.ir_const_int(b) == Some(0)
            && matches!(pred, wz_ir::ICmpPred::Slt | wz_ir::ICmpPred::Sge)
            && !self.is_fused(a)
        {
            return Some((a, bits - 1, pred == wz_ir::ICmpPred::Slt, None));
        }
        if self.ir_const_int(a) == Some(0)
            && matches!(pred, wz_ir::ICmpPred::Sgt | wz_ir::ICmpPred::Sle)
            && !self.is_fused(b)
        {
            return Some((b, bits - 1, pred == wz_ir::ICmpPred::Sgt, None));
        }
        None
    }

    /// Unwraps `Trunc(src, i1)` and `And(src, 1)` chains when emitting a bit-0-only
    /// `tbz`/`tbnz ..., #0` branch so the redundant mask/trunc is skipped (and dead
    /// single-use defs are reclaimed by VCode DCE). Never used for `cbz`/`cbnz`/`cmp`.
    fn strip_brbit0_src(&self, mut v: ValueId) -> ValueId {
        if self.is_o0 {
            return v;
        }
        for _ in 0..4 {
            let Some(def) = self.def_inst(v) else {
                break;
            };
            let ops = self.f.inst_raw_operands(def);
            let next = match def.op {
                Opcode::Trunc if self.ty(v) == TypeId::I1 && ops.len() == 1 => {
                    let src = ValueId::new(ops[0]);
                    (!self.ty(src).is_vec()
                        && int_bits(self.ty(src)).is_some_and(|sb| sb > 0 && sb <= 64))
                    .then_some(src)
                }
                Opcode::And if ops.len() == 2 && !self.ty(v).is_vec() => {
                    let Some(bits) = int_bits(self.ty(v)).filter(|&b| b > 0 && b <= 64) else {
                        break;
                    };
                    let full_mask = mask64(bits);
                    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                    if self.ir_const_int(b).is_some_and(|c| (c as u64) & full_mask == 1) {
                        Some(a)
                    } else if self.ir_const_int(a).is_some_and(|c| (c as u64) & full_mask == 1) {
                        Some(b)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            match next {
                Some(src)
                    if !self.is_fused(src)
                        && matches!(self.vals.get(src.index()), Some(ValState::Reg1(_))) =>
                {
                    v = src;
                }
                _ => break,
            }
        }
        v
    }

    fn lower_branch(&mut self, inst: &Inst) -> Result<(), CodegenError> {
        let ops = self.f.inst_raw_operands(inst);
        let cond = ValueId::new(ops[0]);
        let (then_b, else_b) = (BlockId::new(ops[1]), BlockId::new(ops[2]));
        if then_b == else_b {
            return self.lower_edge_jump(then_b);
        }
        let (tm, em) = (self.edge(then_b), self.edge(else_b));
        if self.is_fused(cond) {
            let def = self.def_inst(cond).expect("fused branch condition");
            if def.op == Opcode::ICmp {
                let bb = self.cur_ir();
                let dops = self.f.inst_raw_operands(def);
                let pred = wz_ir::ICmpPred::from_u16(def.aux).unwrap_or(wz_ir::ICmpPred::Eq);
                let (a, b) = (ValueId::new(dops[0]), ValueId::new(dops[1]));
                if matches!(pred, wz_ir::ICmpPred::Eq | wz_ir::ICmpPred::Ne) {
                    let zero_rhs = self.ir_const_int(b) == Some(0);
                    let zero_lhs = !zero_rhs && self.ir_const_int(a) == Some(0);
                    if zero_rhs || zero_lhs {
                        let x = if zero_rhs { a } else { b };
                        if let Some((_, vmask)) = self.match_shrn_movemask(bb, x) {
                            let rx = self.emit_shrn_movemask_x(vmask)?;
                            let mut o = OpList::default();
                            o.ug(rx);
                            self.emit(
                                MKind::BrZero {
                                    size: Size::X,
                                    nonzero: pred == wz_ir::ICmpPred::Ne,
                                    taken: tm,
                                    not_taken: em,
                                },
                                o,
                            );
                            return Ok(());
                        }
                    }
                }
                if let Some((src, bit, nonzero, _)) = self.match_branch_bit_test(bb, def) {
                    let rx = self.reg(src)?;
                    let mut o = OpList::default();
                    o.ug(rx);
                    self.emit(
                        MKind::BrBit {
                            bit,
                            nonzero,
                            taken: tm,
                            not_taken: em,
                        },
                        o,
                    );
                    return Ok(());
                }
                if let Some(tst) = self.match_tst_icmp(bb, pred, a, b) {
                    let c = self.emit_tst_flags(tst)?;
                    self.emit(
                        MKind::BrFlags {
                            cond: c,
                            taken: tm,
                            not_taken: em,
                        },
                        OpList::default(),
                    );
                    return Ok(());
                }
                if matches!(pred, wz_ir::ICmpPred::Eq | wz_ir::ICmpPred::Ne) {
                    let zero_rhs = self.ir_const_int(b) == Some(0);
                    let zero_lhs = !zero_rhs && self.ir_const_int(a) == Some(0);
                    if zero_rhs || zero_lhs {
                        let x = if zero_rhs { a } else { b };
                        if !self.is_fused(x)
                            && let Some(bits) = int_bits(self.ty(x))
                            && bits <= 64
                        {
                            let is_shrn = self.is_shrn_movemask_val(x);
                            // Upgrade an immediately preceding multi-use `and` into `ands` (or
                            // `add`/`sub` into `adds`/`subs`) + `b.eq`/`b.ne` so Apple Silicon
                            // can macro-fuse the test and branch while preserving `x`.
                            if !is_shrn
                                && (self.try_upgrade_last_and_to_ands(bb, x, bits)
                                    || self.try_upgrade_last_addsub_to_flag_setting(bb, x, bits))
                            {
                                self.emit(
                                    MKind::BrFlags {
                                        cond: if pred == wz_ir::ICmpPred::Eq {
                                            crate::enc::Cond::Eq
                                        } else {
                                            crate::enc::Cond::Ne
                                        },
                                        taken: tm,
                                        not_taken: em,
                                    },
                                    OpList::default(),
                                );
                                return Ok(());
                            }
                            let rx = self.reg(x)?;
                            let mut o = OpList::default();
                            o.ug(rx);
                            self.emit(
                                MKind::BrZero {
                                    size: if is_shrn || bits > 32 {
                                        Size::X
                                    } else {
                                        Size::W
                                    },
                                    nonzero: pred == wz_ir::ICmpPred::Ne,
                                    taken: tm,
                                    not_taken: em,
                                },
                                o,
                            );
                            return Ok(());
                        }
                    }
                }
            }
            let c = self.emit_fused_cond_flags(cond)?;
            self.emit(
                MKind::BrFlags {
                    cond: c,
                    taken: tm,
                    not_taken: em,
                },
                OpList::default(),
            );
            return Ok(());
        }
        if let Some(cc) = self.live_flags_cond(cond) {
            self.emit(
                MKind::BrFlags {
                    cond: cc,
                    taken: tm,
                    not_taken: em,
                },
                OpList::default(),
            );
            return Ok(());
        }
        let cond = self.strip_brbit0_src(cond);
        let r = self.reg(cond)?;
        let mut o = OpList::default();
        o.ug(r);
        self.emit(
            MKind::BrBit {
                bit: 0,
                nonzero: true,
                taken: tm,
                not_taken: em,
            },
            o,
        );
        Ok(())
    }

    fn lower_switch(&mut self, inst: &Inst) -> Result<(), CodegenError> {
        let ops = self.f.inst_raw_operands(inst);
        let scrut = ValueId::new(ops[0]);
        let default = BlockId::new(ops[1]);
        let cases = self.f.aux_switches[inst.aux as usize].cases.clone();
        let mut uniq: Vec<BlockId> = vec![default];
        for &(_, b) in &cases {
            if !uniq.contains(&b) {
                uniq.push(b);
            }
        }
        if uniq.len() == 1 {
            return self.lower_edge_jump(default);
        }
        let ty = self.ty(scrut);
        let bits = int_bits(ty).ok_or_else(|| CodegenError::unsupported(&format!("switch on {ty}")))?;
        let dm = self.edge(default);
        let mut mcases: Vec<(u128, MBlock)> = cases
            .iter()
            .filter_map(|&(k, b)| {
                let mb = self.edge(b);
                (mb != dm).then_some((k & mask128(bits), mb))
            })
            .collect();
        mcases.sort_unstable_by_key(|&(k, _)| k);
        mcases.dedup_by_key(|c| c.0);
        if mcases.is_empty() {
            return self.lower_edge_jump(default);
        }
        let regs = self.regs(scrut)?;
        // Dense tables with 0..=3 peeled sparse outliers (matching wz-x86_64) and
        // relaxed byte-dispatch density at `-O2`/`-O3`.
        let single_non_default = mcases.iter().all(|&(_, t)| t == mcases[0].1);
        let full_range = mcases[mcases.len() - 1].0 - mcases[0].0;
        let single_target_direct =
            single_non_default && (full_range <= 63 || mcases.len() as u128 == full_range + 1);
        let opt_speed = self.opt_level.is_optimized() && !self.opt_level.optimize_for_size();
        let min_cases = if opt_speed { 8 } else { 4 };
        if bits <= 64 && mcases.len() >= min_cases && !single_target_direct {
            let n = mcases.len();
            let full_span = mcases[n - 1].0 - mcases[0].0 + 1;
            let mut best: Option<(usize, usize, usize, u128)> = None;
            for peel in 0..=3usize {
                if n < min_cases + peel {
                    break;
                }
                for left in 0..=peel {
                    let right = peel - left;
                    let core = &mcases[left..n - right];
                    let lo = core[0].0;
                    let hi = core[core.len() - 1].0;
                    let span = hi - lo + 1;
                    if span == 0 || span > 4096 {
                        continue;
                    }
                    let core_len = core.len() as u128;
                    let dense = if opt_speed {
                        let blk = &self.cfg.blocks[self.cur as usize];
                        let hot_loop = blk.loop_depth > 0 && !blk.cold;
                        if span <= 256 {
                            if hot_loop {
                                // Require >= 12.5% density for sparse mid-range tables in hot loops.
                                core_len * 8 >= span
                            } else {
                                // Outside loops or in cold blocks, require >= 40% density.
                                core_len * 5 >= span * 2
                            }
                        } else if hot_loop {
                            core_len * 3 >= span
                        } else {
                            core_len * 5 >= span * 2
                        }
                    } else {
                        core_len * 100 >= span * 40 || span <= 3 * core_len + 8
                    };
                    if !dense {
                        continue;
                    }
                    // Peeled outliers must shrink span by >= 2x.
                    if peel > 0 && full_span < span * 2 {
                        continue;
                    }
                    let better = match best {
                        None => true,
                        Some((bp, _, _, bs)) if bp == peel => span < bs,
                        Some((_, _, _, bs)) => span.saturating_mul(2) <= bs,
                    };
                    if better {
                        best = Some((peel, left, right, span));
                    }
                }
            }
            if let Some((_, left, right, span)) = best {
                let core = &mcases[left..n - right];
                let min = core[0].0;
                let mut outliers: Vec<(u64, MBlock)> = Vec::with_capacity(left + right);
                for &(k, b) in &mcases[..left] {
                    outliers.push((k as u64, b));
                }
                for &(k, b) in &mcases[n - right..] {
                    outliers.push((k as u64, b));
                }
                // Every `wz-arm64` producer canonically zero-extends `i1..=i32` values into
                // all 64 bits of their GPR, so 64-bit `sub` + unsigned `cmp` bounds check is
                // exact without redundant subword masking.
                let idx = if min == 0 {
                    regs[0]
                } else {
                    let d = self.new_g();
                    let s = regs[0];
                    if let Some((imm12, lsl12)) = int::addsub_imm(min as u64) {
                        self.real(|o| A64Inst::AddSubImm {
                            op: crate::enc::AddSubOp::Sub,
                            size: Size::X,
                            rd: o.dg(d),
                            rn: o.ug(s),
                            imm12,
                            lsl12,
                        });
                    } else {
                        let k = self.iconst(min as u64);
                        self.real(|o| {
                            A64Inst::add_reg(
                                crate::enc::AddSubOp::Sub,
                                Size::X,
                                o.dg(d),
                                o.ug(s),
                                o.ug(k),
                            )
                        });
                    }
                    d
                };
                let mut targets = vec![dm; span as usize];
                for &(k, b) in core {
                    targets[(k - min) as usize] = b;
                }
                let mut o = OpList::default();
                o.raw(Operand::Use(regs[0], Constraint::AnyReg));
                o.raw(Operand::Use(idx, Constraint::AnyReg));
                self.emit(
                    MKind::JumpTable(Box::new(JumpTableData {
                        bits,
                        outliers,
                        default: dm,
                        targets,
                    })),
                    o,
                );
                return Ok(());
            }
        }
        let mut o = OpList::default();
        for &r in &regs {
            o.raw(Operand::Use(r, Constraint::AnyReg));
        }
        self.emit(
            MKind::SwitchChain(Box::new(SwitchChainData {
                bits,
                cases: mcases,
                default: dm,
            })),
            o,
        );
        Ok(())
    }

    fn lower_return(&mut self, vals: &[ValueId]) -> Result<(), CodegenError> {
        if vals.len() != self.ret_regs.len() {
            return Err(CodegenError::new("wz-arm64: return arity mismatch".into()));
        }
        let mut per = Vec::with_capacity(vals.len());
        for &v in vals {
            per.push(self.regs(v)?);
        }
        self.emit_ret(per)
    }

    /// Emits the return of `per_value` registers (one entry per return value).
    pub(crate) fn emit_ret(&mut self, per_value: Vec<Vec<VReg>>) -> Result<(), CodegenError> {
        let mut uses: Vec<(VReg, PReg)> = Vec::new();
        for (i, mut regs) in per_value.into_iter().enumerate() {
            let ty = self.f.sig.returns[i];
            if self.f.sig.ret_attr(i).ext == wz_ir::AbiExt::Sext
                && let Some(b) = int_bits(ty)
                && b < 32
            {
                let s = self.sext_from(regs[0], b);
                let d = self.new_g();
                self.real(|o| A64Inst::mov(Size::W, o.dg(d), o.ug(s)));
                regs[0] = d;
            }
            for (r, &p) in regs.into_iter().zip(&self.ret_regs[i]) {
                uses.push((r, p));
            }
        }
        let uses = self.dedup_fixed(uses);
        let mut o = OpList::default();
        for (r, p) in uses {
            o.raw(crate::vcode::use_fixed(r, p));
        }
        self.emit(MKind::Ret, o);
        Ok(())
    }

    /// Ensures no vreg is pinned to two different registers by one instruction.
    pub(crate) fn dedup_fixed(&mut self, uses: Vec<(VReg, PReg)>) -> Vec<(VReg, PReg)> {
        let mut seen: Vec<VReg> = Vec::new();
        let mut out = Vec::with_capacity(uses.len());
        for (r, p) in uses {
            if seen.contains(&r) {
                let c = if self.vc.classes[r.index()] == RegClass::Gpr64 { self.new_g() } else { self.new_f() };
                self.mov(c, r);
                out.push((c, p));
            } else {
                seen.push(r);
                out.push((r, p));
            }
        }
        out
    }

    // ------------------------------------------------------------- addresses

    /// Address of frame object `obj` + `addend`.
    pub(crate) fn frame_addr(&mut self, obj: u32, addend: i64) -> VReg {
        let d = self.new_g();
        let idx = self.vc.remat_tables.frame.len() as u32;
        self.vc.remat_tables.frame.push((obj, addend));
        self.vc.remat[d.index()] = Some(RematKind::StackSlotAddr(idx));
        let mut o = OpList::default();
        o.dg(d);
        self.emit(MKind::FrameAddr { obj, addend }, o);
        d
    }

    /// New backend frame object.
    pub(crate) fn new_frame_obj(&mut self, size: u32, align: u32) -> u32 {
        self.frame_objs.push(FrameObj { size, align });
        self.frame_objs.len() as u32 - 1
    }

    fn resolve_non_tls_global(&self, is_func: bool, raw: u32) -> Result<Option<(SymRef, bool)>, CodegenError> {
        let m = self.mi.m;
        let fmt = m.target.object_format();
        if is_func {
            let fid = wz_ir::FuncId::new(raw);
            let sym = *self
                .mi
                .func_syms
                .get(fid.index())
                .ok_or_else(|| CodegenError::new("wz-arm64: bad function id".into()))?;
            let defined = matches!(m.func_index.get(fid.index()), Some(FuncEntry::Defined(_)));
            Ok(Some((sym, !defined && fmt != ObjectFormat::Coff)))
        } else {
            let idx = raw as usize;
            let d = m
                .data_objects
                .get(idx)
                .ok_or_else(|| CodegenError::new("wz-arm64: bad data id".into()))?;
            if d.section == DataSection::Tls {
                return Ok(None);
            }
            let sym = self.mi.data_syms[idx];
            Ok(Some((sym, self.mi.data_is_extern(idx) && fmt != ObjectFormat::Coff)))
        }
    }

    fn global_addr(&mut self, is_func: bool, raw: u32) -> Result<VReg, CodegenError> {
        let m = self.mi.m;
        let fmt = m.target.object_format();
        let (sym, got) = if is_func {
            let fid = wz_ir::FuncId::new(raw);
            let sym = *self
                .mi
                .func_syms
                .get(fid.index())
                .ok_or_else(|| CodegenError::new("wz-arm64: bad function id".into()))?;
            let defined = matches!(m.func_index.get(fid.index()), Some(FuncEntry::Defined(_)));
            (sym, !defined && fmt != ObjectFormat::Coff)
        } else {
            let idx = raw as usize;
            let d = m
                .data_objects
                .get(idx)
                .ok_or_else(|| CodegenError::new("wz-arm64: bad data id".into()))?;
            let sym = self.mi.data_syms[idx];
            if d.section == DataSection::Tls {
                return match fmt {
                    ObjectFormat::MachO => {
                        let x0 = self.new_g();
                        let mut o = OpList::default();
                        o.raw(def_fixed(x0, crate::regs::px(0)));
                        o.clobbers = Some(crate::regs::tlv_clobbers());
                        self.emit(MKind::Tlv { sym }, o);
                        let r = self.new_g();
                        self.mov(r, x0);
                        Ok(r)
                    }
                    ObjectFormat::Elf => {
                        let r = self.new_g();
                        let mut o = OpList::default();
                        o.dg(r);
                        let is_extern = self.mi.data_is_extern(idx);
                        if !self.mi.pic && !is_extern {
                            self.emit(MKind::TlsElfLe { sym }, o);
                        } else {
                            self.emit(MKind::TlsElfIe { sym }, o);
                        }
                        Ok(r)
                    }
                    ObjectFormat::Coff => Err(CodegenError::unsupported("Windows ARM64 TLS")),
                };
            }
            (sym, self.mi.data_is_extern(idx) && fmt != ObjectFormat::Coff)
        };
        Ok(self.sym_addr(sym, 0, got))
    }

    pub(crate) fn sym_addr(&mut self, sym: SymRef, addend: i64, got: bool) -> VReg {
        let d = self.new_g();
        let idx = self.vc.remat_tables.sym.len() as u32;
        self.vc.remat_tables.sym.push((sym, addend, got));
        self.vc.remat[d.index()] = Some(RematKind::GlobalAddr(idx));
        let mut o = OpList::default();
        o.dg(d);
        self.emit(MKind::SymAddr { sym, addend, got }, o);
        d
    }

    // ------------------------------------------------------------------ EH

    /// Registers clobbered by an ordinary call in this function.
    pub(crate) fn call_clobber_set(&self) -> wz_regalloc::PRegSet {
        let mut c = crate::regs::call_clobbers_for_os(self.mi.m.target.os);
        if self.has_v128 {
            for n in 8..=15 {
                c.insert(crate::regs::pv(n));
            }
        }
        c
    }

    pub(crate) fn add_entry_action(&mut self, mb: MBlock, a: EntryAction) {
        if let EntryAction::LandingPad { pad } = a {
            if self.landing_pads.iter().any(|&(m, p)| m == mb && p == pad) {
                return;
            }
            self.landing_pads.push((mb, pad));
            if self.cfg.blocks[mb as usize].ir != Some(pad) {
                let _ = self.lp_obj(pad);
            }
        }
        self.entry_actions.entry(mb).or_default().push(a);
    }

    fn run_entry_actions(&mut self) -> Result<(), CodegenError> {
        let Some(actions) = self.entry_actions.remove(&self.cur) else {
            return Ok(());
        };
        for a in actions {
            match a {
                EntryAction::CallResults { rets, ret_tys, ret_exts, result } => {
                    let mut o = OpList::default();
                    let mut results = Vec::new();
                    for &p in rets.iter().flatten() {
                        let v = if crate::regs::is_vec(p) { self.new_f() } else { self.new_g() };
                        o.raw(def_fixed(v, p));
                        results.push(v);
                    }
                    if results.is_empty() {
                        continue;
                    }
                    self.emit(MKind::FixedDefs, o);
                    let canon = self.canon_call_results(&results, &ret_tys, &ret_exts)?;
                    if let Some(r) = result {
                        self.set(r, canon);
                    }
                }
                EntryAction::LandingPad { pad } => {
                    let exn = self.new_g();
                    let sel = self.new_g();
                    let mut o = OpList::default();
                    o.raw(def_fixed(exn, crate::regs::px(0)));
                    o.raw(def_fixed(sel, crate::regs::px(1)));
                    self.emit(MKind::FixedDefs, o);
                    if self.cfg.blocks[self.cur as usize].ir == Some(pad) {
                        self.lp_direct.insert(pad.raw(), (exn, sel));
                    } else {
                        let obj = self.lp_obj(pad);
                        let addr = mem::Addr {
                            base: crate::vcode::MBase::Frame(obj),
                            reg: None,
                            off: 0,
                        };
                        self.mem(false, crate::vcode::MemOp::Int(crate::enc::LdStOp::StrX), exn, &addr, 0);
                        self.mem(false, crate::vcode::MemOp::Int(crate::enc::LdStOp::StrX), sel, &addr, 8);
                    }
                }
            }
        }
        Ok(())
    }

    fn lp_obj(&mut self, pad: BlockId) -> u32 {
        if let Some(&o) = self.lp_objs.get(&pad.raw()) {
            return o;
        }
        let o = self.new_frame_obj(16, 8);
        self.lp_objs.insert(pad.raw(), o);
        o
    }

    /// `LandingPad`: the `(ptr, i32)` pair delivered by the personality routine.
    fn lower_landing_pad(&mut self, inst: &Inst) -> Result<(), CodegenError> {
        if self.mi.m.target.object_format() == ObjectFormat::Coff {
            return Err(CodegenError::unsupported("Itanium landingpad on Windows COFF"));
        }
        let Some(EhAux::LandingPad {
            personality,
            is_cleanup,
            clauses,
        }) = self.f.aux_eh.get(inst.aux as usize).cloned()
        else {
            return Err(CodegenError::new("wz-arm64: invalid LandingPad EhAux index".into()));
        };
        let pers_sym = *self
            .mi
            .func_syms
            .get(personality.index())
            .ok_or_else(|| CodegenError::new("wz-arm64: invalid personality FuncId".into()))?;
        if let Some(prev) = self.itanium_personality
            && prev != pers_sym
        {
            return Err(CodegenError::new(
                "wz-arm64: conflicting personality symbols in function".into(),
            ));
        }
        self.itanium_personality = Some(pers_sym);

        let mut resolved_clauses = Vec::with_capacity(clauses.len());
        for cl in &clauses {
            match cl {
                EhClause::CatchAll => resolved_clauses.push(crate::unwind::ItaniumLpClause::Catch(None)),
                EhClause::Catch(GlobalRef::Data(did)) => {
                    let sym = *self
                        .mi
                        .data_syms
                        .get(did.index())
                        .ok_or_else(|| CodegenError::new("wz-arm64: invalid catch DataId".into()))?;
                    resolved_clauses.push(crate::unwind::ItaniumLpClause::Catch(Some(sym)));
                }
                EhClause::Catch(GlobalRef::Func(fid)) => {
                    let sym = *self
                        .mi
                        .func_syms
                        .get(fid.index())
                        .ok_or_else(|| CodegenError::new("wz-arm64: invalid catch FuncId".into()))?;
                    resolved_clauses.push(crate::unwind::ItaniumLpClause::Catch(Some(sym)));
                }
                EhClause::Filter(grefs) => {
                    let mut syms = Vec::with_capacity(grefs.len());
                    for gref in grefs {
                        match gref {
                            GlobalRef::Data(did) => {
                                let sym = *self
                                    .mi
                                    .data_syms
                                    .get(did.index())
                                    .ok_or_else(|| CodegenError::new("wz-arm64: invalid filter DataId".into()))?;
                                syms.push(sym);
                            }
                            GlobalRef::Func(fid) => {
                                let sym = *self
                                    .mi
                                    .func_syms
                                    .get(fid.index())
                                    .ok_or_else(|| CodegenError::new("wz-arm64: invalid filter FuncId".into()))?;
                                syms.push(sym);
                            }
                        }
                    }
                    resolved_clauses.push(crate::unwind::ItaniumLpClause::Filter(syms));
                }
            }
        }

        let pad = self.cur_ir();
        self.itanium_landing_pads.push((
            pad,
            ItaniumLpDesc {
                is_cleanup,
                clauses: resolved_clauses,
            },
        ));

        let (exn, sel) = if let Some(&(e, s)) = self.lp_direct.get(&pad.raw()) {
            (e, s)
        } else if let Some(&obj) = self.lp_objs.get(&pad.raw()) {
            let e = self.new_g();
            let s = self.new_g();
            self.load_frame(e, obj, crate::enc::LdStOp::LdrX);
            let addr = mem::Addr {
                base: crate::vcode::MBase::Frame(obj),
                reg: None,
                off: 0,
            };
            self.mem(true, crate::vcode::MemOp::Int(crate::enc::LdStOp::LdrW), s, &addr, 8);
            (e, s)
        } else {
            return Err(CodegenError::new(format!(
                "wz-arm64: landing pad {pad:?} is not the unwind destination of any invoke"
            )));
        };
        let res = inst.result;
        if res.is_valid() {
            let ty = self.ty(res);
            if ty.pair_elements() != Some((TypeId::PTR, TypeId::I32)) {
                return Err(CodegenError::unsupported(&format!("landing pad of type {ty}")));
            }
            let s32 = self.zext_from(sel, 32);
            self.set(res, vec![exn, s32]);
        }
        Ok(())
    }

    /// If `x` is a non-fused `And` whose `VInst` was just emitted in `bb` as the last
    /// instruction, upgrades it in place from `And` to `Ands` (keeping `rd` live for
    /// downstream uses) so the terminating branch can emit `b.eq`/`b.ne`.
    fn try_upgrade_last_and_to_ands(&mut self, bb: BlockId, x: ValueId, bits: u8) -> bool {
        if !self.in_block(x, bb) {
            return false;
        }
        let Some(def) = self.def_inst(x) else {
            return false;
        };
        if def.op != Opcode::And {
            return false;
        }
        let Some(&ValState::Reg1(rx)) = self.vals.get(x.index()) else {
            return false;
        };
        let def_id = self.f.values[x.index()].def;
        let expected_sz = int::sz(bits);
        let Some(last) = self.vc.insts.last_mut() else {
            return false;
        };
        if last.ir_inst != Some(def_id) || last.ops_len == 0 {
            return false;
        }
        if self.vc.ops.get(last.ops_start as usize) != Some(&Operand::Def(rx, Constraint::AnyReg)) {
            return false;
        }
        match &mut last.kind {
            MKind::Real(A64Inst::LogicalImm {
                op: op @ LogicImmOp::And,
                size,
                rd,
                ..
            }) if *size == expected_sz && !rd.is_sp() && !rd.is_zr() => {
                *op = LogicImmOp::Ands;
                true
            }
            MKind::Real(A64Inst::LogicalShifted {
                op: op @ crate::enc::LogicOp::And,
                size,
                rd,
                ..
            }) if *size == expected_sz && !rd.is_sp() && !rd.is_zr() => {
                *op = crate::enc::LogicOp::Ands;
                true
            }
            _ => false,
        }
    }

    /// If `x` is a non-fused `i32`/`i64` `Add`/`Sub` whose `VInst` was just emitted in `bb`
    /// as the immediately preceding instruction, upgrades it in place to `Adds`/`Subs`
    /// (keeping `rd` live). Only sound for `ICmpPred::Eq | ICmpPred::Ne` zero comparisons
    /// because `Z` depends solely on `rd == 0` regardless of signed/unsigned overflow.
    pub(crate) fn try_upgrade_last_addsub_to_flag_setting(
        &mut self,
        bb: BlockId,
        x: ValueId,
        bits: u8,
    ) -> bool {
        if !matches!(bits, 32 | 64) || !self.in_block(x, bb) {
            return false;
        }
        let Some(def) = self.def_inst(x) else {
            return false;
        };
        if !matches!(def.op, Opcode::Add | Opcode::Sub) {
            return false;
        }
        let Some(&ValState::Reg1(rx)) = self.vals.get(x.index()) else {
            return false;
        };
        let def_id = self.f.values[x.index()].def;
        let expected_sz = int::sz(bits);
        let Some(last) = self.vc.insts.last_mut() else {
            return false;
        };
        if last.ir_inst != Some(def_id) || last.ops_len == 0 {
            return false;
        }
        if self.vc.ops.get(last.ops_start as usize) != Some(&Operand::Def(rx, Constraint::AnyReg)) {
            return false;
        }
        match &mut last.kind {
            MKind::Real(A64Inst::AddSubImm {
                op: op @ (AddSubOp::Add | AddSubOp::Sub),
                size,
                rd,
                ..
            }) if *size == expected_sz && !rd.is_sp() && !rd.is_zr() => {
                *op = if *op == AddSubOp::Add {
                    AddSubOp::Adds
                } else {
                    AddSubOp::Subs
                };
                true
            }
            MKind::Real(A64Inst::AddSubShifted {
                op: op @ (AddSubOp::Add | AddSubOp::Sub),
                size,
                rd,
                ..
            }) if *size == expected_sz && !rd.is_sp() && !rd.is_zr() => {
                *op = if *op == AddSubOp::Add {
                    AddSubOp::Adds
                } else {
                    AddSubOp::Subs
                };
                true
            }
            _ => false,
        }
    }

    /// `cset` of `cond` into a fresh register.
    pub(crate) fn cset(&mut self, cond: crate::enc::Cond) -> VReg {
        let d = self.new_g();
        self.real(|o| A64Inst::cset(Size::W, o.dg(d), cond));
        d
    }

    /// Returns the live AArch64 condition code if `cond` was produced by an earlier scalar
    /// `ICmp` in this basic block and every instruction emitted since then preserves NZCV.
    fn live_flags_cond(&self, cond: ValueId) -> Option<Cond> {
        let (cval, cc, start_len) = self.live_flags_state?;
        if cval != cond || start_len > self.vc.insts.len() {
            return None;
        }
        self.vc.insts[start_len..]
            .iter()
            .all(|vi| mkind_preserves_nzcv(&vi.kind))
            .then_some(cc)
    }

    /// Reuses live NZCV flags for `cond` when provably intact; otherwise emits `tst w, #1`.
    fn reuse_or_test_cond(&mut self, cond: ValueId) -> Result<Cond, CodegenError> {
        if let Some(cc) = self.live_flags_cond(cond) {
            return Ok(cc);
        }
        let rc = self.reg(cond)?;
        self.real(|o| A64Inst::logic_imm(LogicImmOp::Ands, Size::W, Gpr::ZR, o.ug(rc), 1).unwrap());
        Ok(Cond::Ne)
    }

    /// Lowers `Select` while reusing live NZCV flags from an earlier multi-use scalar `ICmp`
    /// in the same block instead of emitting redundant `tst w, #1`.
    fn lower_select_with_live_flags(
        &mut self,
        c: ValueId,
        t: ValueId,
        f: ValueId,
        res: ValueId,
    ) -> Result<(), CodegenError> {
        if self.live_flags_cond(c).is_none()
            || self.is_fused(c)
            || self.ty(t).is_vec()
            || self.const_int(c).is_some()
        {
            return self.lower_select(c, t, f, res);
        }
        if let Some(bits) = int_bits(self.ty(t))
            && bits <= 64
        {
            let size = int::sz(bits);
            let full_mask = mask64(bits);
            let tc = self.const_int(t).map(|v| (v as u64) & full_mask);
            let fc = self.const_int(f).map(|v| (v as u64) & full_mask);
            let all_ones_ok = bits == 32 || bits == 64;
            let t_all1 = all_ones_ok && tc == Some(full_mask);
            let f_all1 = all_ones_ok && fc == Some(full_mask);

            if tc == Some(1) && fc == Some(0) {
                let cond = self.reuse_or_test_cond(c)?;
                let d = self.new_g();
                self.real(|o| A64Inst::cset(size, o.dg(d), cond));
                self.set1(res, d);
                return Ok(());
            }
            if tc == Some(0) && fc == Some(1) {
                let cond = self.reuse_or_test_cond(c)?;
                let d = self.new_g();
                self.real(|o| A64Inst::cset(size, o.dg(d), cond.invert()));
                self.set1(res, d);
                return Ok(());
            }
            if t_all1 && fc == Some(0) {
                let cond = self.reuse_or_test_cond(c)?;
                let d = self.new_g();
                self.real(|o| A64Inst::csetm(size, o.dg(d), cond));
                self.set1(res, d);
                return Ok(());
            }
            if tc == Some(0) && f_all1 {
                let cond = self.reuse_or_test_cond(c)?;
                let d = self.new_g();
                self.real(|o| A64Inst::csetm(size, o.dg(d), cond.invert()));
                self.set1(res, d);
                return Ok(());
            }

            if let Some((cs_op, invert_cond, _fused_arm, rn_v, rm_v)) =
                self.match_cond_sel_op(self.cur_ir(), c, t, f)
            {
                let rn = if self.const_int(rn_v) == Some(0) {
                    None
                } else {
                    Some(self.reg(rn_v)?)
                };
                let rm = self.reg(rm_v)?;
                let cond = self.reuse_or_test_cond(c)?;
                let eff_cond = if invert_cond { cond.invert() } else { cond };
                let d = self.new_g();
                self.real(|o| {
                    let rd = o.dg(d);
                    let r_n = match rn {
                        Some(r) => o.ug(r),
                        None => Gpr::ZR,
                    };
                    let r_m = o.ug(rm);
                    A64Inst::csel(cs_op, size, rd, r_n, r_m, eff_cond)
                });
                self.set1(res, d);
                return Ok(());
            }

            if tc == Some(0) {
                let rf = self.reg(f)?;
                let cond = self.reuse_or_test_cond(c)?;
                let d = self.new_g();
                self.real(|o| {
                    A64Inst::csel(CondSelOp::Csel, size, o.dg(d), Gpr::ZR, o.ug(rf), cond)
                });
                self.set1(res, d);
                return Ok(());
            }
            if fc == Some(0) {
                let rt = self.reg(t)?;
                let cond = self.reuse_or_test_cond(c)?;
                let d = self.new_g();
                self.real(|o| {
                    A64Inst::csel(CondSelOp::Csel, size, o.dg(d), o.ug(rt), Gpr::ZR, cond)
                });
                self.set1(res, d);
                return Ok(());
            }
            if tc == Some(1) {
                let rf = self.reg(f)?;
                let cond = self.reuse_or_test_cond(c)?;
                let d = self.new_g();
                self.real(|o| {
                    A64Inst::csel(
                        CondSelOp::Csinc,
                        size,
                        o.dg(d),
                        o.ug(rf),
                        Gpr::ZR,
                        cond.invert(),
                    )
                });
                self.set1(res, d);
                return Ok(());
            }
            if fc == Some(1) {
                let rt = self.reg(t)?;
                let cond = self.reuse_or_test_cond(c)?;
                let d = self.new_g();
                self.real(|o| {
                    A64Inst::csel(CondSelOp::Csinc, size, o.dg(d), o.ug(rt), Gpr::ZR, cond)
                });
                self.set1(res, d);
                return Ok(());
            }
            if t_all1 {
                let rf = self.reg(f)?;
                let cond = self.reuse_or_test_cond(c)?;
                let d = self.new_g();
                self.real(|o| {
                    A64Inst::csel(
                        CondSelOp::Csinv,
                        size,
                        o.dg(d),
                        o.ug(rf),
                        Gpr::ZR,
                        cond.invert(),
                    )
                });
                self.set1(res, d);
                return Ok(());
            }
            if f_all1 {
                let rt = self.reg(t)?;
                let cond = self.reuse_or_test_cond(c)?;
                let d = self.new_g();
                self.real(|o| {
                    A64Inst::csel(CondSelOp::Csinv, size, o.dg(d), o.ug(rt), Gpr::ZR, cond)
                });
                self.set1(res, d);
                return Ok(());
            }
        }
        // Materialize `t` and `f` BEFORE checking live NZCV so any flag-clobbering operand
        // materialization forces fallback to `tst w, #1`.
        let rt = self.regs(t)?;
        let rf = self.regs(f)?;
        let cond = self.reuse_or_test_cond(c)?;
        let mut out = Vec::with_capacity(rt.len());
        for (&x, &y) in rt.iter().zip(&rf) {
            if self.vc.classes[x.index()] == RegClass::Gpr64 {
                let d = self.new_g();
                self.real(|o| {
                    A64Inst::csel(CondSelOp::Csel, Size::X, o.dg(d), o.ug(x), o.ug(y), cond)
                });
                out.push(d);
            } else {
                let d = self.new_f();
                let size = match self.fp_size_of(t, out.len()) {
                    FpSize::H => FpSize::S,
                    s => s,
                };
                self.real(|o| A64Inst::FpCsel {
                    size,
                    rd: o.dv(d),
                    rn: o.uv(x),
                    rm: o.uv(y),
                    cond,
                });
                out.push(d);
            }
        }
        self.set(res, out);
        Ok(())
    }
}

/// Returns `true` iff lowering `kind` strictly preserves PSTATE.NZCV.
fn mkind_preserves_nzcv(kind: &MKind) -> bool {
    match kind {
        MKind::Real(inst) => a64_preserves_nzcv(inst),
        MKind::Const { .. }
        | MKind::FConst { .. }
        | MKind::VConst { .. }
        | MKind::FrameAddr { .. }
        | MKind::SymAddr { .. }
        | MKind::Mem { .. }
        | MKind::VecTbl2
        | MKind::Args
        | MKind::FixedDefs
        | MKind::Nop => true,
        _ => false,
    }
}

/// Returns `true` iff `inst` is provably incapable of writing PSTATE.NZCV.
fn a64_preserves_nzcv(inst: &A64Inst) -> bool {
    match *inst {
        A64Inst::AddSubImm { op, .. }
        | A64Inst::AddSubShifted { op, .. }
        | A64Inst::AddSubExtended { op, .. } => !op.sets_flags(),
        A64Inst::AddSubCarry { op, .. } => !matches!(op, CarryOp::Adcs | CarryOp::Sbcs),
        A64Inst::LogicalShifted { op, .. } => !matches!(op, LogicOp::Ands | LogicOp::Bics),
        A64Inst::LogicalImm { op, .. } => op != LogicImmOp::Ands,
        A64Inst::MovWide { .. }
        | A64Inst::DataProc3 { .. }
        | A64Inst::DataProc2 { .. }
        | A64Inst::DataProc1 { .. }
        | A64Inst::Bitfield { .. }
        | A64Inst::Extr { .. }
        | A64Inst::CondSelect { .. }
        | A64Inst::Adr { .. }
        | A64Inst::Adrp { .. }
        | A64Inst::LoadStore { .. }
        | A64Inst::LoadStoreFp { .. }
        | A64Inst::LoadStorePair { .. }
        | A64Inst::LoadStorePairFp { .. }
        | A64Inst::LoadLiteral { .. }
        | A64Inst::LoadLiteralFp { .. }
        | A64Inst::FpUnary { .. }
        | A64Inst::FpCvt { .. }
        | A64Inst::FpBinary { .. }
        | A64Inst::FpTernary { .. }
        | A64Inst::FpCsel { .. }
        | A64Inst::FpMovImm { .. }
        | A64Inst::FmovToGpr { .. }
        | A64Inst::FmovFromGpr { .. }
        | A64Inst::FmovToGprHigh { .. }
        | A64Inst::FmovFromGprHigh { .. }
        | A64Inst::FpToInt { .. }
        | A64Inst::IntToFp { .. }
        | A64Inst::VecBinary { .. }
        | A64Inst::VecIndexed { .. }
        | A64Inst::VecUnary { .. }
        | A64Inst::VecAcross { .. }
        | A64Inst::VecShiftImm { .. }
        | A64Inst::VecDupElement { .. }
        | A64Inst::VecDupGpr { .. }
        | A64Inst::VecInsGpr { .. }
        | A64Inst::VecInsElement { .. }
        | A64Inst::VecUmov { .. }
        | A64Inst::VecSmov { .. }
        | A64Inst::VecExt { .. }
        | A64Inst::VecTbl { .. }
        | A64Inst::VecMovi { .. }
        | A64Inst::VecFmovImm { .. }
        | A64Inst::VecLdSt1 { .. }
        | A64Inst::Nop => true,
        _ => false,
    }
}

/// Calls `cb` for every SSA value operand of `inst` (excluding block / slot / symbol words)
/// without heap allocation.
fn for_each_value_operand(f: &Function, inst: &Inst, mut cb: impl FnMut(ValueId)) {
    let ops = f.inst_raw_operands(inst);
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
        | Opcode::Fence => {}
        Opcode::Phi => {
            for c in ops.as_chunks::<2>().0 {
                cb(ValueId::new(c[1]));
            }
        }
        Opcode::Branch | Opcode::Switch | Opcode::Load | Opcode::AtomicLoad => {
            if !ops.is_empty() {
                cb(ValueId::new(ops[0]));
            }
        }
        Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
            for &w in &ops[..ops.len().min(2)] {
                cb(ValueId::new(w));
            }
        }
        Opcode::AtomicCmpXchg
        | Opcode::Memcpy
        | Opcode::Memmove
        | Opcode::Memset
        | Opcode::VecMaskedLoad
        | Opcode::VecMaskedStore => {
            for &w in &ops[..ops.len().min(3)] {
                cb(ValueId::new(w));
            }
        }
        Opcode::Invoke => {
            if ops.len() > 2 {
                for &w in &ops[2..] {
                    cb(ValueId::new(w));
                }
            }
        }
        Opcode::InlineAsm => {
            if let Some(asm) = f.aux_asm.get(inst.aux as usize) {
                for op in &asm.operands {
                    match *op {
                        AsmOperandKind::In { value, .. }
                        | AsmOperandKind::InOut { in_value: value, .. }
                        | AsmOperandKind::InLateOut { in_value: value, .. } => cb(value),
                        _ => {}
                    }
                }
            }
        }
        _ => {
            for &w in ops {
                cb(ValueId::new(w));
            }
        }
    }
}

/// Returns `true` if `asm` may clobber any vector register implicitly (conservatively
/// rejecting anything that is not `pure + nomem + nostack`, non-unwinding, returning,
/// empty-clobber, register-class-only, and free of literal physical vector register names
/// in its template outside `{...}` operand placeholders).
pub(super) fn inline_asm_may_clobber_vec(asm: &wz_ir::AsmData) -> bool {
    if !asm.options.pure_asm
        || !asm.options.nomem
        || !asm.options.nostack
        || asm.options.may_unwind
        || asm.options.noreturn
        || asm.options.att_syntax
        || !asm.clobbers.is_empty()
    {
        return true;
    }
    for op in &asm.operands {
        let cstr = match op {
            AsmOperandKind::In { constraint, .. }
            | AsmOperandKind::Out { constraint, .. }
            | AsmOperandKind::LateOut { constraint, .. }
            | AsmOperandKind::InOut { constraint, .. }
            | AsmOperandKind::InLateOut { constraint, .. } => constraint.as_str(),
            AsmOperandKind::Const(_) | AsmOperandKind::Sym(_) => continue,
        };
        let owned = cstr.trim().to_ascii_lowercase();
        let norm = owned
            .strip_prefix("aarch64(")
            .and_then(|s| s.strip_suffix(')'))
            .unwrap_or(owned.as_str())
            .trim();
        if !matches!(norm, "reg" | "vreg") {
            return true;
        }
    }
    // Fail closed if the template contains comments, unbalanced braces, or names a literal
    // physical vector/SVE register (`v`/`q`/`d`/`s`/`h`/`b`/`z` 0..31) outside `{...}`.
    let bytes = asm.template.as_bytes();
    let mut i = 0usize;
    let mut in_brace = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_brace {
            if b == b'}' {
                in_brace = false;
            }
            i += 1;
            continue;
        }
        // Fail closed on asm comments (`//`, `/*`, `;` is instruction separator in AArch64).
        if b == b'/' && i + 1 < bytes.len() && matches!(bytes[i + 1], b'/' | b'*') {
            return true;
        }
        // Escaped literal braces `{{` / `}}` (e.g. NEON vector register lists `{v0.16b, v1.16b}`).
        if b == b'{' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'{' {
                i += 2;
                continue;
            }
            in_brace = true;
            i += 1;
            continue;
        }
        if b == b'}' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'}' {
                i += 2;
                continue;
            }
            return true;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            let preceded_by_dot = start > 0 && bytes[start - 1] == b'.';
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            if !preceded_by_dot {
                let tok = &bytes[start..i];
                if tok.len() >= 2
                    && matches!(
                        tok[0].to_ascii_lowercase(),
                        b'v' | b'q' | b'd' | b's' | b'h' | b'b' | b'z'
                    )
                    && tok[1..].iter().all(u8::is_ascii_digit)
                    && let Ok(num) = core::str::from_utf8(&tok[1..]).unwrap_or("").parse::<u8>()
                    && num < 32
                {
                    return true;
                }
            }
            continue;
        }
        i += 1;
    }
    in_brace
}

pub(crate) fn mask128(bits: u8) -> u128 {
    if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 }
}

pub(crate) fn mask64(bits: u8) -> u64 {
    if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
}

/// Whether any value of `f` is a 128-bit SIMD vector.
fn function_has_v128(f: &Function) -> bool {
    f.values.iter().any(|v| v.ty.is_vec())
}

fn is_pure(op: Opcode) -> bool {
    !matches!(
        op,
        Opcode::Call
            | Opcode::IndirectCall
            | Opcode::TailCall
            | Opcode::Invoke
            | Opcode::Store
            | Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::AtomicLoad
            | Opcode::AtomicStore
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg
            | Opcode::Fence
            | Opcode::InlineAsm
            | Opcode::Load
            | Opcode::Jump
            | Opcode::Branch
            | Opcode::Switch
            | Opcode::Return
            | Opcode::Unreachable
            | Opcode::Trap
            | Opcode::LandingPad
            | Opcode::Resume
            | Opcode::VecMaskedLoad
            | Opcode::VecMaskedStore
    )
}

/// Helper used by `Gpr` placeholders for fixed registers in pseudo instructions.
#[allow(dead_code)]
pub(crate) fn g(n: u8) -> Gpr {
    Gpr::new(n)
}

#[allow(dead_code)]
pub(crate) type EdgeMap = FxHashMap<(u32, u32), u32>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enc::{
        A64Inst, AddSubOp, AddrMode, CcmpRhs, Cond, CondCmpOp, CondSelOp, DataProc2Op, LogicImmOp,
        RegExtend, Shift,
    };
    use crate::vcode::MKind;
    use crate::{ModuleCtx, compile_module, compile_module_with_opt};
    use wz_ir::{
        AtomicOrder, FCmpPred, FunctionBuilder, FunctionMeta, ICmpPred, InstFlags, Module,
        Signature, TypeId, verify_module,
    };
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    fn compile_and_lower_with_opt(
        m: &Module,
        opt_level: OptLevel,
    ) -> (Lowered, Vec<u32>, Vec<wz_obj::Relocation>) {
        verify_module(m).expect("test IR must verify");
        let func_syms: Vec<SymRef> = (0..m.func_index.len() as u32).map(SymRef).collect();
        let data_syms: Vec<SymRef> =
            ((m.func_index.len() as u32)..((m.func_index.len() + m.data_objects.len()) as u32))
                .map(SymRef)
                .collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &data_syms,
            extern_data: &[],
            first_free_sym: (m.func_index.len() + m.data_objects.len()) as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(m, &ctx);
        let lowered = lower_function_with_opt(&mi, &m.functions[0], opt_level)
            .expect("lower_function_with_opt");
        let compiled =
            compile_module_with_opt(m, &ctx, opt_level).expect("compile_module_with_opt");
        let words = compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        (lowered, words, compiled.functions[0].relocs.clone())
    }

    fn compile_and_lower(m: &Module) -> (Lowered, Vec<u32>) {
        verify_module(m).expect("test IR must verify");
        let func_syms: Vec<SymRef> = (0..m.func_index.len() as u32).map(SymRef).collect();
        let data_syms: Vec<SymRef> =
            ((m.func_index.len() as u32)..((m.func_index.len() + m.data_objects.len()) as u32))
                .map(SymRef)
                .collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &data_syms,
            extern_data: &[],
            first_free_sym: (m.func_index.len() + m.data_objects.len()) as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(m, &ctx);
        let lowered = lower_function(&mi, &m.functions[0]).expect("lower_function");
        let compiled = compile_module(m, &ctx).expect("compile_module");
        let words = compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        (lowered, words)
    }

    #[test]
    fn dce_eliminates_dead_folded_addr_and_scaled_index_ops() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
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

        let (lowered, _words) = compile_and_lower(&m);
        // Zero dead FrameAddr / AddSubImm / Shift / AddSubShifted should remain!
        assert!(
            !lowered
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::FrameAddr { .. })),
            "dead FrameAddr must be eliminated: {:?}",
            lowered.vcode.insts
        );
        assert!(
            !lowered.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(
                    A64Inst::AddSubImm {
                        op: AddSubOp::Add | AddSubOp::Sub,
                        ..
                    } | A64Inst::AddSubShifted {
                        op: AddSubOp::Add | AddSubOp::Sub,
                        ..
                    } | A64Inst::Bitfield { .. }
                )
            )),
            "dead folded add/shift must be eliminated: {:?}",
            lowered.vcode.insts
        );
        // Scaled register-offset load `[base, idx, lsl #3]` must be present.
        assert!(
            lowered.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::LoadStore {
                    mode: AddrMode::Reg {
                        extend: RegExtend::Lsl,
                        shifted: true,
                        ..
                    },
                    ..
                })
            )),
            "expected scaled register-offset ldr: {:?}",
            lowered.vcode.insts
        );
    }

    #[test]
    fn dce_preserves_addr_used_by_atomic_load() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64);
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

        let (lowered, _) = compile_and_lower(&m);
        assert!(
            lowered
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::FrameAddr { .. })),
            "FrameAddr used by atomic_load must be preserved"
        );
    }

    #[test]
    fn fused_icmp_select_with_intervening_sub_emits_cmp_csel_only() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function("wrap_idx", sig, Some(FunctionMeta::new(target.features)));
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let x = f.params[0];
        let cap = f.params[1];
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        // VecDeque wrap pattern: cmp first, intervening sub, then select!
        let cmp = b.icmp(ICmpPred::Uge, x, cap);
        let wrapped = b.sub(x, cap);
        let res = b.select(cmp, wrapped, x);
        b.ret(&[res]);

        let (lowered, _) = compile_and_lower(&m);
        let has_csel = lowered.vcode.insts.iter().any(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::CondSelect {
                    op: CondSelOp::Csel,
                    cond: crate::enc::Cond::Hs,
                    ..
                })
            )
        });
        let has_cset = lowered.vcode.insts.iter().any(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::CondSelect {
                    op: CondSelOp::Csinc,
                    ..
                })
            )
        });
        let has_tst = lowered.vcode.insts.iter().any(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::LogicalImm {
                    op: LogicImmOp::Ands,
                    ..
                })
            )
        });
        assert!(has_csel, "expected fused csel hs: {:?}", lowered.vcode.insts);
        assert!(!has_cset, "must not emit cset: {:?}", lowered.vcode.insts);
        assert!(!has_tst, "must not emit tst #1: {:?}", lowered.vcode.insts);
    }

    #[test]
    fn fused_select_i128_and_f64_verify_and_elide_cset_tst() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        // i128 select with fused ICmp
        {
            let mut m = Module::new(target);
            let sig = Signature::new(
                vec![TypeId::I64, TypeId::I64, TypeId::I128, TypeId::I128],
                vec![TypeId::I128],
                CallingConv::Aapcs64,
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

            let (lowered, _) = compile_and_lower(&m);
            let csel_count = lowered
                .vcode
                .insts
                .iter()
                .filter(|vi| {
                    matches!(
                        vi.kind,
                        MKind::Real(A64Inst::CondSelect {
                            op: CondSelOp::Csel,
                            cond: crate::enc::Cond::Lt,
                            ..
                        })
                    )
                })
                .count();
            assert_eq!(csel_count, 2, "expected 2 fused csel lt for i128");
            assert!(
                !lowered.vcode.insts.iter().any(|vi| matches!(
                    vi.kind,
                    MKind::Real(A64Inst::LogicalImm {
                        op: LogicImmOp::Ands,
                        ..
                    })
                )),
                "must not emit tst #1 for fused i128 select"
            );
        }
        // f64 select with fused FCmp
        {
            let mut m = Module::new(target);
            let sig = Signature::new(
                vec![TypeId::F64, TypeId::F64, TypeId::F64, TypeId::F64],
                vec![TypeId::F64],
                CallingConv::Aapcs64,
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

            let (lowered, _) = compile_and_lower(&m);
            assert!(
                lowered.vcode.insts.iter().any(|vi| matches!(
                    vi.kind,
                    MKind::Real(A64Inst::FpCsel {
                        cond: crate::enc::Cond::Gt,
                        ..
                    })
                )),
                "expected fused fcsel gt: {:?}",
                lowered.vcode.insts
            );
            assert!(
                !lowered.vcode.insts.iter().any(|vi| matches!(
                    vi.kind,
                    MKind::Real(A64Inst::LogicalImm {
                        op: LogicImmOp::Ands,
                        ..
                    })
                )),
                "must not emit tst #1 for fused f64 select"
            );
        }
    }

    #[test]
    fn cross_block_scaled_store_folds_and_dce_eliminates_lsl_add() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function("cond_scaled_store", sig, None);
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bbs = [f.create_block(), f.create_block(), f.create_block()];
            let [base, idx, val] = [f.params[0], f.params[1], f.params[2]];
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bbs[0]);
            let sh = fb.const_int(TypeId::I64, 3);
            let neg1 = fb.const_int(TypeId::I64, u64::MAX as u128);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, idx, sh);
            let ptr = fb.ptr_offset(base, off);
            let cur = fb.load(ptr, TypeId::I64, 8);
            let is_empty = fb.icmp(ICmpPred::Eq, cur, neg1);
            fb.branch(is_empty, bbs[1], bbs[2]);

            fb.switch_to_block(bbs[1]);
            fb.store(ptr, val, 8);
            fb.jump(bbs[2]);

            fb.switch_to_block(bbs[2]);
            fb.ret(&[]);
        }
        let (lowered, _) = compile_and_lower(&m);
        let mut shifted_loads = 0usize;
        let mut shifted_stores = 0usize;
        let mut add_regs = 0usize;
        let mut shifts = 0usize;
        for inst in &lowered.vcode.insts {
            if let MKind::Real(a64) = &inst.kind {
                match a64 {
                    A64Inst::LoadStore {
                        op: crate::enc::LdStOp::LdrX,
                        mode: crate::enc::AddrMode::Reg { shifted: true, .. },
                        ..
                    } => shifted_loads += 1,
                    A64Inst::LoadStore {
                        op: crate::enc::LdStOp::StrX,
                        mode: crate::enc::AddrMode::Reg { shifted: true, .. },
                        ..
                    } => shifted_stores += 1,
                    A64Inst::AddSubShifted { .. } => add_regs += 1,
                    A64Inst::Bitfield { .. } => shifts += 1,
                    _ => {}
                }
            }
        }
        assert_eq!(shifted_loads, 1, "expected folded ldr [base, idx, lsl #3]");
        assert_eq!(
            shifted_stores, 1,
            "expected cross-block folded str [base, idx, lsl #3]"
        );
        assert_eq!(add_regs, 0, "dead ptr_offset add must be DCE'd");
        assert_eq!(shifts, 0, "dead shl #3 must be DCE'd");
    }

    #[test]
    fn cold_block_sinking_preserves_rpo_when_hot_merge_has_only_cold_preds() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(vec![TypeId::I1, TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64);
        let fid = m.define_function("cold_diamond_hot_merge", sig, None);
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bbs = [
                f.create_block(),
                f.create_block(),
                f.create_block(),
                f.create_block(),
            ];
            f.blocks[bbs[1].index()].cold = true;
            f.blocks[bbs[2].index()].cold = true;
            let [cond, x] = [f.params[0], f.params[1]];
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bbs[0]);
            fb.branch(cond, bbs[1], bbs[2]);

            fb.switch_to_block(bbs[1]);
            let c1 = fb.const_int(TypeId::I64, 1);
            let y1 = fb.binop(Opcode::Add, InstFlags::NONE, x, c1);
            fb.jump(bbs[3]);

            fb.switch_to_block(bbs[2]);
            let c2 = fb.const_int(TypeId::I64, 2);
            let y2 = fb.binop(Opcode::Add, InstFlags::NONE, x, c2);
            fb.jump(bbs[3]);

            fb.switch_to_block(bbs[3]);
            let (_, res) = fb.phi(TypeId::I64, &[(bbs[1], y1), (bbs[2], y2)]);
            fb.ret(&[res]);
        }
        // Must compile and pass `verify_regalloc: true` (including RPO earlier-predecessor check).
        let _ = compile_and_lower(&m);
    }

    #[test]
    fn o0_skips_loop_const_hoisting_and_dominators_and_lazily_remats_addrs() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let data_id = m.add_data_object("g_tbl", 8, DataSection::Rodata, vec![0u8; 16]);
        let ext_sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let ext_fid = m.declare_extern_func("sink_fn", ext_sig);

        let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64);
        let fid = m.define_function("o0_no_hoist", sig, None);
        {
            let func = m.defined_func_mut(fid).unwrap();
            let [entry, loop_bb, exit_bb] = [
                func.create_block(),
                func.create_block(),
                func.create_block(),
            ];
            func.blocks[exit_bb.index()].cold = true;
            let limit = func.params[0];
            let mut builder = FunctionBuilder::new(func);
            let local_slot = builder.create_slot(32, 8);

            // entry: define non-immediate 64-bit constant, AddrOfSlot, and AddrOfGlobal
            // (mirroring wz-mir hoisting into entry).
            builder.switch_to_block(entry);
            let big_c = builder.const_int(TypeId::I64, 0x1234_5678_9abc_def0);
            let slot_ptr = builder.addr_of_slot(local_slot);
            let glob_ptr = builder.addr_of_data(data_id);
            let zero = builder.const_int(TypeId::I64, 0);
            let one = builder.const_int(TypeId::I64, 1);
            builder.jump(loop_bb);

            // loop_bb: loop using big_c in a Mul (not immediate-foldable).
            builder.switch_to_block(loop_bb);
            let (i_phi_inst, i_val) = builder.phi(TypeId::I64, &[(entry, zero)]);
            let prod = builder.binop(Opcode::Mul, InstFlags::NONE, i_val, big_c);
            let next_i = builder.binop(Opcode::Add, InstFlags::NONE, i_val, one);
            builder.add_phi_incoming(i_phi_inst, loop_bb, next_i);
            let cond = builder.icmp(ICmpPred::Slt, next_i, limit);
            builder.branch(cond, loop_bb, exit_bb);

            // exit_bb: pass hoisted slot_ptr & glob_ptr to call.
            builder.switch_to_block(exit_bb);
            let res = builder
                .call(ext_fid, &[slot_ptr, glob_ptr, prod], TypeId::I64, None, None)
                .expect("call returns i64");
            builder.ret(&[res]);
        }

        verify_module(&m).expect("test IR must verify");
        let func_syms: Vec<SymRef> = (0..m.func_index.len() as u32).map(SymRef).collect();
        let data_syms: Vec<SymRef> =
            ((m.func_index.len() as u32)..((m.func_index.len() + m.data_objects.len()) as u32))
                .map(SymRef)
                .collect();
        let ctx_o0 = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &data_syms,
            extern_data: &[],
            first_free_sym: (m.func_index.len() + m.data_objects.len()) as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 4,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&m, &ctx_o0);
        let lowered_o0 = lower_function_with_opts(&mi, &m.functions[0], true).expect("lower O0");

        // 1. CFG skipped dominators / loop-depth calculation at -O0.
        assert!(
            lowered_o0.vcode.blocks.iter().all(|b| b.loop_depth == 0),
            "expected -O0 CFG to skip loop_depth computation"
        );

        // 2. bb0 has ZERO hoisted Const / FrameAddr / SymAddr instructions.
        let b0_start = lowered_o0.vcode.blocks[0].start as usize;
        let b0_end = lowered_o0.vcode.blocks[0].end as usize;
        for vi in &lowered_o0.vcode.insts[b0_start..b0_end] {
            assert!(
                !matches!(
                    vi.kind,
                    MKind::FrameAddr { .. } | MKind::SymAddr { .. } | MKind::Const { bits: 0x1234_5678_9abc_def0 }
                ),
                "unexpected hoisted const/addr in bb0 at -O0: {:?}",
                vi.kind
            );
        }

        // 3. Full -O0 compile with regalloc verification succeeds cleanly and produces valid code.
        let compiled_o0 = compile_module(&m, &ctx_o0).expect("O0 compile must succeed");
        assert!(compiled_o0.functions[0].bytes.len() >= 4);
    }

    #[test]
    fn inline_copy_dyn_overlap_memmove_and_switch_outlier_peeling_verify() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = wz_ir::ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "copy_and_switch",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let b_a = fb.create_block();
            let b_b = fb.create_block();
            let b_c = fb.create_block();
            let b_d = fb.create_block();
            let b_e = fb.create_block();
            let b_f = fb.create_block();
            let b_g = fb.create_block();
            let b_h = fb.create_block();
            let b_out = fb.create_block();
            let b_def = fb.create_block();

            fb.switch_to_block(entry);
            let dst = fb.param(0);
            let src = fb.param(1);
            let len = fb.param(2);
            // Dynamic memcpy -> InlineCopyDyn
            fb.memcpy(dst, src, len, 1, false);
            // 48-byte constant memmove -> overlap-safe 4-Q InlineCopy
            let c48 = fb.const_int(TypeId::I64, 48);
            fb.memmove(dst, src, c48, 1, false);
            // Dense core [10..=17] + distant outlier 10000 -> JumpTable with 1 peeled outlier
            fb.switch(
                len,
                b_def,
                vec![
                    (10, b_a),
                    (11, b_b),
                    (12, b_c),
                    (13, b_d),
                    (14, b_e),
                    (15, b_f),
                    (16, b_g),
                    (17, b_h),
                    (10000, b_out),
                ],
            );

            for (bb, val) in [
                (b_a, 1u128),
                (b_b, 2),
                (b_c, 3),
                (b_d, 4),
                (b_e, 5),
                (b_f, 6),
                (b_g, 7),
                (b_h, 8),
                (b_out, 9),
                (b_def, 0),
            ] {
                fb.switch_to_block(bb);
                let k = fb.const_int(TypeId::I64, val);
                fb.ret(&[k]);
            }
            fb.finish();
        }
        let mut m = mb.finish();
        m.defined_func_mut(fid).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;

        verify_module(&m).expect("test IR must verify");
        let func_syms: Vec<SymRef> = (0..m.func_index.len() as u32).map(SymRef).collect();
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: m.func_index.len() as u32,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&m, &ctx);
        let lowered = lower_function(&mi, &m.functions[0]).expect("lower");
        assert!(
            lowered
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::InlineCopyDyn { .. })),
            "expected dynamic memcpy at -O3 to lower to InlineCopyDyn"
        );
        assert!(
            lowered
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::InlineCopy { len: 48, overlap: true })),
            "expected 48-byte memmove at -O3 to lower to overlap-safe InlineCopy"
        );
        assert!(
            lowered.vcode.insts.iter().any(|vi| matches!(
                &vi.kind,
                MKind::JumpTable(jt)
                    if jt.outliers.len() == 1 && jt.outliers[0].0 == 10000 && jt.targets.len() == 8
            )),
            "expected distant outlier 10000 to be peeled from dense [10..=17] JumpTable"
        );

        let compiled = compile_module(&m, &ctx).expect("compile + regalloc verify");
        assert!(compiled.functions[0].bytes.len() > 32);
    }

    #[test]
    fn fuses_tbz_madd_msub_shifted_alu_csinc_csneg_csinv_and_skips_zext_param() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let mut sig = Signature::new(
            vec![TypeId::I8, TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        sig.param_attrs = vec![
            wz_ir::ParamAttrs {
                ext: wz_ir::AbiExt::Zext,
                ..Default::default()
            },
            Default::default(),
            Default::default(),
            Default::default(),
        ];
        let fid = m.define_function("arm64_fusions", sig, None);
        {
            let f = m.defined_func_mut(fid).unwrap();
            let [entry, t_bb, f_bb] = [f.create_block(), f.create_block(), f.create_block()];
            let [b, x, y, z] = [f.params[0], f.params[1], f.params[2], f.params[3]];
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            // (b & 0x80) == 0 -> tbz b, #7
            let mask = fb.const_int(TypeId::I8, 0x80);
            let masked = fb.binop(Opcode::And, InstFlags::NONE, b, mask);
            let zero8 = fb.const_int(TypeId::I8, 0);
            let is_ascii = fb.icmp(ICmpPred::Eq, masked, zero8);
            fb.branch(is_ascii, t_bb, f_bb);

            fb.switch_to_block(t_bb);
            // x * y + z -> madd
            let mul1 = fb.binop(Opcode::Mul, InstFlags::NONE, x, y);
            let madd = fb.binop(Opcode::Add, InstFlags::NONE, mul1, z);
            // z - (x * y) -> msub
            let mul2 = fb.binop(Opcode::Mul, InstFlags::NONE, x, y);
            let msub = fb.binop(Opcode::Sub, InstFlags::NONE, z, mul2);
            // madd + (msub << 3) -> add shifted
            let c3 = fb.const_int(TypeId::I64, 3);
            let sh = fb.binop(Opcode::Shl, InstFlags::NONE, msub, c3);
            let sh_add = fb.binop(Opcode::Add, InstFlags::NONE, madd, sh);
            // select(x == y, sh_add + 1, sh_add) -> csinc
            let one = fb.const_int(TypeId::I64, 1);
            let inc = fb.binop(Opcode::Add, InstFlags::NONE, sh_add, one);
            let cmp1 = fb.icmp(ICmpPred::Eq, x, y);
            let s1 = fb.select(cmp1, inc, sh_add);
            // select(x != z, -s1, s1) -> csneg
            let zero64 = fb.const_int(TypeId::I64, 0);
            let neg = fb.binop(Opcode::Sub, InstFlags::NONE, zero64, s1);
            let cmp2 = fb.icmp(ICmpPred::Ne, x, z);
            let s2 = fb.select(cmp2, neg, s1);
            // select(y == z, ~s2, s2) -> csinv
            let all1 = fb.const_int(TypeId::I64, u128::from(u64::MAX));
            let inv = fb.binop(Opcode::Xor, InstFlags::NONE, s2, all1);
            let cmp3 = fb.icmp(ICmpPred::Eq, y, z);
            let s3 = fb.select(cmp3, inv, s2);
            fb.ret(&[s3]);

            fb.switch_to_block(f_bb);
            // x <s 0 -> tbnz x, #63
            let zero64_2 = fb.const_int(TypeId::I64, 0);
            let neg_cmp = fb.icmp(ICmpPred::Slt, x, zero64_2);
            let neg_bb = fb.create_block();
            let pos_bb = fb.create_block();
            fb.branch(neg_cmp, neg_bb, pos_bb);
            fb.switch_to_block(neg_bb);
            fb.ret(&[y]);
            fb.switch_to_block(pos_bb);
            fb.ret(&[z]);
        }

        let (lowered, _) = compile_and_lower(&m);
        let mut br_bit7 = 0;
        let mut br_bit63 = 0;
        let mut madds = 0;
        let mut msubs = 0;
        let mut shifted_adds = 0;
        let mut csincs = 0;
        let mut csnegs = 0;
        let mut csinvs = 0;
        let mut zext_and_ff = 0;
        let mut zext_w_mov = 0;
        for vi in &lowered.vcode.insts {
            match vi.kind {
                MKind::BrBit { bit: 7, nonzero: false, .. } => br_bit7 += 1,
                MKind::BrBit { bit: 63, nonzero: true, .. } => br_bit63 += 1,
                MKind::Real(A64Inst::DataProc3 { op: crate::enc::DataProc3Op::Madd, .. }) => madds += 1,
                MKind::Real(A64Inst::DataProc3 { op: crate::enc::DataProc3Op::Msub, .. }) => msubs += 1,
                MKind::Real(A64Inst::AddSubShifted { op: crate::enc::AddSubOp::Add, shift: crate::enc::Shift::Lsl, amount: 3, .. }) => shifted_adds += 1,
                MKind::Real(A64Inst::CondSelect { op: crate::enc::CondSelOp::Csinc, .. }) => csincs += 1,
                MKind::Real(A64Inst::CondSelect { op: crate::enc::CondSelOp::Csneg, .. }) => csnegs += 1,
                MKind::Real(A64Inst::CondSelect { op: crate::enc::CondSelOp::Csinv, .. }) => csinvs += 1,
                MKind::Real(A64Inst::LogicalImm { op: crate::enc::LogicImmOp::And, .. }) => zext_and_ff += 1,
                MKind::Real(A64Inst::LogicalShifted {
                    op: crate::enc::LogicOp::Orr,
                    size: Size::W,
                    rn,
                    amount: 0,
                    ..
                }) if rn.is_zr() => zext_w_mov += 1,
                _ => {}
            }
        }
        assert_eq!(br_bit7, 1, "expected tbz #7 for (b & 0x80) == 0");
        assert_eq!(br_bit63, 1, "expected tbnz #63 for x <s 0");
        assert_eq!(madds, 1, "expected fused madd");
        assert_eq!(msubs, 1, "expected fused msub");
        assert_eq!(shifted_adds, 1, "expected fused add lsl #3");
        assert_eq!(csincs, 1, "expected fused csinc");
        assert_eq!(csnegs, 1, "expected fused csneg");
        assert_eq!(csinvs, 1, "expected fused csinv");
        assert_eq!(zext_and_ff, 0, "expected AbiExt::Zext i8 param to skip redundant and #0xff");
        assert!(zext_w_mov >= 1, "expected AbiExt::Zext i8 param to emit mov wD, wR to clear bits 63..32");
    }

    #[test]
    fn abi_zext_call_return_clears_upper_32_bits_with_w_mov_not_and_ff() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let mut callee_sig = Signature::new(vec![], vec![TypeId::I8], CallingConv::Aapcs64);
        callee_sig.ret_attrs = vec![wz_ir::RetAttrs {
            ext: wz_ir::AbiExt::Zext,
        }];
        let callee_fid = m.declare_extern_func("get_u8_zext", callee_sig);

        let caller_sig = Signature::new(vec![], vec![TypeId::I64], CallingConv::Aapcs64);
        let caller_fid = m.define_function("call_u8_zext", caller_sig, None);
        {
            let f = m.defined_func_mut(caller_fid).unwrap();
            let bb0 = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb0);
            let b = fb.call(callee_fid, &[], TypeId::I8, None, None).unwrap();
            let ext = fb.cast(Opcode::ZExt, b, TypeId::I64);
            fb.ret(&[ext]);
        }

        let (lowered, _) = compile_and_lower(&m);
        let mut zext_and = 0;
        let mut zext_w_mov = 0;
        for vi in &lowered.vcode.insts {
            match vi.kind {
                MKind::Real(A64Inst::LogicalImm { op: crate::enc::LogicImmOp::And, .. }) => zext_and += 1,
                MKind::Real(A64Inst::LogicalShifted {
                    op: crate::enc::LogicOp::Orr,
                    size: Size::W,
                    rn,
                    amount: 0,
                    ..
                }) if rn.is_zr() => zext_w_mov += 1,
                _ => {}
            }
        }
        assert_eq!(zext_and, 0, "AbiExt::Zext i8 return must skip and #0xff");
        assert!(zext_w_mov >= 1, "AbiExt::Zext i8 return must emit mov wD, wR to clear bits 63..32");
    }

    #[test]
    fn cold_block_memcpy_calls_helper_and_hot_inline_copy_dyn_is_compact() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = wz_ir::ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "hot_and_cold_memcpy",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I1],
            vec![],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let hot_bb = fb.create_block();
            let cold_bb = fb.create_block();
            let exit_bb = fb.create_block();

            fb.switch_to_block(entry);
            let (dst, src, len, cond) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));
            fb.branch(cond, hot_bb, cold_bb);

            fb.switch_to_block(hot_bb);
            fb.memcpy(dst, src, len, 1, false);
            fb.jump(exit_bb);

            fb.switch_to_block(cold_bb);
            fb.memcpy(dst, src, len, 1, false);
            fb.jump(exit_bb);

            fb.switch_to_block(exit_bb);
            fb.ret(&[]);
            fb.finish();
        }
        let mut m = mb.finish();
        {
            let f = m.defined_func_mut(fid).unwrap();
            f.meta.opt_level = wz_ir::OptLevel::Aggressive;
            f.blocks[2].cold = true; // cold_bb
        }
        let (lowered, compiled) = compile_and_lower(&m);
        let dyn_count = lowered
            .vcode
            .insts
            .iter()
            .filter(|vi| matches!(vi.kind, MKind::InlineCopyDyn { .. }))
            .count();
        let call_count = lowered
            .vcode
            .insts
            .iter()
            .filter(|vi| matches!(vi.kind, MKind::Call { .. }))
            .count();
        assert_eq!(dyn_count, 1, "only hot block should emit InlineCopyDyn");
        assert_eq!(call_count, 1, "cold block dynamic memcpy must emit plain bl _memcpy");
        // Compact InlineCopyDyn is ~31 insns; whole function (entry+hot+cold+exit) stays tiny.
        let total_insns = compiled.len();
        assert!(
            total_insns <= 52,
            "expected compact InlineCopyDyn function <= 52 insns, got {total_insns}"
        );
    }

    #[test]
    fn addr_mode_reg_folds_ptr_offset_add_zext_and_small_memcpy() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = wz_ir::ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "addr_reg_fold",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I32],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let (dst, tbl, idx64, idx32) = (fb.param(0), fb.param(1), fb.param(2), fb.param(3));

            // 1. 2-byte constant memcpy from `PtrOffset(tbl, idx64)` -> folded `ldrh [x_tbl, x_idx]` + `strh [x_dst]`
            let p_lut = fb.ptr_offset(tbl, idx64);
            let c2 = fb.const_int(TypeId::I64, 2);
            fb.memcpy(dst, p_lut, c2, 1, false);

            // 2. Load i16 via `IntToPtr(Add(PtrToInt(tbl), Shl(idx64, 1)))` -> `ldrh [x_tbl, x_idx, lsl #1]`
            let c1 = fb.const_int(TypeId::I64, 1);
            let sh1 = fb.binop(Opcode::Shl, wz_ir::InstFlags::NONE, idx64, c1);
            let tbl_i = fb.cast(Opcode::PtrToInt, tbl, TypeId::I64);
            let sum_i = fb.binop(Opcode::Add, wz_ir::InstFlags::NONE, tbl_i, sh1);
            let p_add = fb.cast(Opcode::IntToPtr, sum_i, TypeId::PTR);
            let v16 = fb.load(p_add, TypeId::I16, 2);

            // 3. Load i32 via `PtrOffset(tbl, ZExt(idx32 -> i64))` -> `ldr w, [x_tbl, w_idx, uxtw]`
            let idx_z = fb.cast(Opcode::ZExt, idx32, TypeId::I64);
            let p_z = fb.ptr_offset(tbl, idx_z);
            let v32 = fb.load(p_z, TypeId::I32, 4);

            let e1 = fb.cast(Opcode::ZExt, v16, TypeId::I64);
            let e2 = fb.cast(Opcode::ZExt, v32, TypeId::I64);
            let out = fb.binop(Opcode::Add, wz_ir::InstFlags::NONE, e1, e2);
            fb.ret(&[out]);
            fb.finish();
        }
        let m = mb.finish();
        let (lowered, _) = compile_and_lower(&m);

        let mut has_ldrh_unshifted = false;
        let mut has_ldrh_lsl1 = false;
        let mut has_ldrw_uxtw = false;
        for vi in &lowered.vcode.insts {
            if let MKind::Real(A64Inst::LoadStore { op, mode: crate::enc::AddrMode::Reg { extend, shifted, .. }, .. }) = vi.kind {
                if op == crate::enc::LdStOp::Ldrh && extend == crate::enc::RegExtend::Lsl && !shifted {
                    has_ldrh_unshifted = true;
                }
                if op == crate::enc::LdStOp::Ldrh && extend == crate::enc::RegExtend::Lsl && shifted {
                    has_ldrh_lsl1 = true;
                }
                if op == crate::enc::LdStOp::LdrW && extend == crate::enc::RegExtend::Uxtw && !shifted {
                    has_ldrw_uxtw = true;
                }
            }
        }
        assert!(has_ldrh_unshifted, "expected 2-byte memcpy from PtrOffset to fold into ldrh [base, idx]");
        assert!(has_ldrh_lsl1, "expected Add(base, Shl(idx, 1)) load to fold into ldrh [base, idx, lsl #1]");
        assert!(has_ldrw_uxtw, "expected PtrOffset(base, ZExt(idx32)) load to fold into ldr w, [base, w_idx, uxtw]");
        assert!(
            !lowered.vcode.insts.iter().any(|vi| matches!(vi.kind, MKind::InlineCopy { .. })),
            "2-byte memcpy should lower to scalar ldrh+strh, not InlineCopy"
        );
    }

    #[test]
    fn magic_mul_32_fuses_umull_lsr_and_hoists_loop_magic_consts() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = wz_ir::ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "loop_div10",
            vec![TypeId::I32, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let (x0, n0) = (fb.param(0), fb.param(1));
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (x_phi, x) = fb.phi(TypeId::I32, &[]);
            let (n_phi, n) = fb.phi(TypeId::I64, &[]);
            let c10 = fb.const_int(TypeId::I32, 10);
            let q = fb.binop(Opcode::UDiv, wz_ir::InstFlags::NONE, x, c10);
            let c1 = fb.const_int(TypeId::I64, 1);
            let n_next = fb.binop(Opcode::Sub, wz_ir::InstFlags::NONE, n, c1);
            let big = fb.const_int(TypeId::I64, 0x1999_9999_9999_9999);
            let cmp = fb.icmp(wz_ir::ICmpPred::Ugt, n_next, big);
            fb.branch(cmp, hdr, exit);
            fb.add_phi_incoming(x_phi, entry, x0);
            fb.add_phi_incoming(x_phi, hdr, q);
            fb.add_phi_incoming(n_phi, entry, n0);
            fb.add_phi_incoming(n_phi, hdr, n_next);

            fb.switch_to_block(exit);
            fb.ret(&[q]);
            fb.finish();
        }
        let m = mb.finish();
        let (lowered, _) = compile_and_lower(&m);

        // 1. `UDiv(i32, 10)` uses `umull` (`Umaddl`) + fused `lsr x, #35` (32 + 3).
        let has_umull = lowered.vcode.insts.iter().any(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::DataProc3 {
                    op: crate::enc::DataProc3Op::Umaddl,
                    ..
                })
            )
        });
        let has_lsr35 = lowered.vcode.insts.iter().any(|vi| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::Bitfield {
                    op: crate::enc::BitfieldOp::Ubfm,
                    size: Size::X,
                    immr: 35,
                    imms: 63,
                    ..
                })
            )
        });
        assert!(has_umull, "expected 32-bit UDiv by 10 to emit umull");
        assert!(has_lsr35, "expected 32-bit UDiv by 10 to fuse lsr #32 + lsr #3 into lsr x, #35");

        // 2. Both the magic multiplier `0xcccc_cccd` and `0x1999_9999_9999_9999` are hoisted into bb0.
        let b0 = &lowered.vcode.blocks[0];
        let b0_consts: Vec<u64> = lowered.vcode.insts[b0.start as usize..b0.end as usize]
            .iter()
            .filter_map(|vi| match vi.kind {
                MKind::Const { bits } => Some(bits),
                _ => None,
            })
            .collect();
        assert!(
            b0_consts.contains(&0xcccc_cccd),
            "expected magic multiplier 0xcccccccd hoisted into bb0, got {b0_consts:#x?}"
        );
        assert!(
            b0_consts.contains(&0x1999_9999_9999_9999),
            "expected loop ICmp constant 0x1999999999999999 hoisted into bb0, got {b0_consts:#x?}"
        );
        // Loop header block should NOT materialize either constant.
        let hdr_mb = lowered.vcode.blocks.iter().find(|b| b.loop_depth > 0).unwrap();
        let hdr_consts: Vec<u64> = lowered.vcode.insts[hdr_mb.start as usize..hdr_mb.end as usize]
            .iter()
            .filter_map(|vi| match vi.kind {
                MKind::Const { bits } => Some(bits),
                _ => None,
            })
            .collect();
        assert!(
            !hdr_consts.contains(&0xcccc_cccd) && !hdr_consts.contains(&0x1999_9999_9999_9999),
            "loop header must not re-materialize hoisted constants: {hdr_consts:#x?}"
        );
    }

    #[test]
    fn subword_low_bits_only_elides_redundant_and_ff() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = wz_ir::ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "store_ascii_digit",
            vec![TypeId::PTR, TypeId::I32],
            vec![],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let (dst, digit) = (fb.param(0), fb.param(1));
            let tr = fb.cast(Opcode::Trunc, digit, TypeId::I8);
            let c48 = fb.const_int(TypeId::I8, 0x30);
            let ascii = fb.binop(Opcode::Add, wz_ir::InstFlags::NONE, tr, c48);
            fb.store(dst, ascii, 1);
            fb.ret(&[]);
            fb.finish();
        }
        let m = mb.finish();
        let (lowered, _) = compile_and_lower(&m);
        let and_count = lowered
            .vcode
            .insts
            .iter()
            .filter(|vi| {
                matches!(
                    vi.kind,
                    MKind::Real(A64Inst::LogicalImm {
                        op: crate::enc::LogicImmOp::And,
                        ..
                    })
                )
            })
            .count();
        assert_eq!(
            and_count, 0,
            "Trunc(i32->i8) + Add(i8, 0x30) -> Store(i8) must elide redundant and #0xff masks"
        );
    }

    #[test]
    fn volatile_memcpy_preserves_volatile_flag_and_blocks_ldp_stp_and_inline_dyn() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = wz_ir::ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "volatile_copies",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Aapcs64,
        );
        {
            let mut fb = mb.build_function(fid);
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let (dst, src, len) = (fb.param(0), fb.param(1), fb.param(2));
            let c8 = fb.const_int(TypeId::I64, 8);
            // Two adjacent volatile 8-byte copies: must preserve volatile=true and not fuse into ldp/stp.
            fb.memcpy(dst, src, c8, 8, true);
            let src8 = fb.ptr_offset(src, c8);
            let dst8 = fb.ptr_offset(dst, c8);
            fb.memcpy(dst8, src8, c8, 8, true);
            // Dynamic volatile memcpy: must emit plain Call, not InlineCopyDyn.
            fb.memcpy(dst, src, len, 1, true);
            fb.ret(&[]);
            fb.finish();
        }
        let mut m = mb.finish();
        m.defined_func_mut(fid).unwrap().meta.opt_level = wz_ir::OptLevel::Aggressive;
        let (lowered, compiled) = compile_and_lower(&m);

        let vol_mem_count = lowered
            .vcode
            .insts
            .iter()
            .filter(|vi| matches!(vi.kind, MKind::Mem { volatile: true, .. }))
            .count();
        assert_eq!(vol_mem_count, 4, "two volatile 8-byte copies must emit 4 volatile MKind::Mem ops");
        assert!(
            !lowered.vcode.insts.iter().any(|vi| matches!(vi.kind, MKind::InlineCopyDyn { .. })),
            "volatile dynamic memcpy must not emit InlineCopyDyn"
        );
        // Ensure peephole did not fuse the two adjacent volatile 8-byte loads/stores into ldp/stp x
        // (ignoring prologue/epilogue sp-based stp/ldp: check non-SP Rn != 31).
        let non_sp_ldp_stp = compiled.iter().any(|&w| {
            let is_pair_x = (w & 0xFFC0_0000) == 0xA900_0000 || (w & 0xFFC0_0000) == 0xA940_0000;
            let rn = (w >> 5) & 0x1F;
            is_pair_x && rn != 31
        });
        assert!(!non_sp_ldp_stp, "adjacent volatile 8-byte copies must not fuse into ldp/stp");
    }

    #[test]
    fn switch_jump_table_density_relaxation_for_byte_token_dispatch() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(vec![TypeId::I8], vec![TypeId::I64], CallingConv::Aapcs64);
        let fid = m.define_function("json_tok_dispatch", sig, Some(FunctionMeta::new(target.features)));
        {
            let f = m.defined_func_mut(fid).unwrap();
            let entry = f.create_block();
            let def_bb = f.create_block();
            let keys: [u128; 16] = [
                9, 10, 13, 32, 34, 44, 45, 48, 58, 91, 93, 102, 110, 116, 123, 125,
            ];
            let mut arms = Vec::with_capacity(keys.len());
            for _ in &keys {
                arms.push(f.create_block());
            }
            let scrut = f.params[0];
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let cases: Vec<(u128, BlockId)> =
                keys.iter().copied().zip(arms.iter().copied()).collect();
            fb.switch(scrut, def_bb, cases);
            for (idx, &arm) in arms.iter().enumerate() {
                fb.switch_to_block(arm);
                let v = fb.const_int(TypeId::I64, (idx + 1) as u128);
                fb.ret(&[v]);
            }
            fb.switch_to_block(def_bb);
            let z = fb.const_int(TypeId::I64, 0);
            fb.ret(&[z]);
        }

        let (lowered_o2, _, _) = compile_and_lower_with_opt(&m, OptLevel::Default);
        assert!(
            lowered_o2
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::SwitchChain(_))),
            "non-loop byte dispatch [9..=125] with 16 cases (13.7%) must emit SwitchChain at -O2"
        );

        let (lowered_o0, _, _) = compile_and_lower_with_opt(&m, OptLevel::None);
        assert!(
            lowered_o0
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::SwitchChain(_))),
            "-O0 must retain the tighter jump-table threshold and emit SwitchChain"
        );

        // Inside a hot loop, the same 16-case byte dispatch uses the 12.5% JumpTable threshold.
        let mut m_loop = Module::new(target);
        let loop_sig = Signature::new(
            vec![TypeId::I8, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let loop_fid = m_loop.define_function(
            "json_tok_dispatch_loop",
            loop_sig,
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m_loop.defined_func_mut(loop_fid).unwrap();
            let entry = f.create_block();
            let hdr = f.create_block();
            let def_bb = f.create_block();
            let exit_bb = f.create_block();
            let keys: [u128; 16] = [
                9, 10, 13, 32, 34, 44, 45, 48, 58, 91, 93, 102, 110, 116, 123, 125,
            ];
            let arms: Vec<BlockId> = keys.iter().map(|_| f.create_block()).collect();
            let (scrut, init) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (phi, acc) = fb.phi(TypeId::I64, &[(entry, init)]);
            let cases: Vec<(u128, BlockId)> =
                keys.iter().copied().zip(arms.iter().copied()).collect();
            fb.switch(scrut, def_bb, cases);
            for (idx, &arm) in arms.iter().enumerate() {
                fb.switch_to_block(arm);
                let step = fb.const_int(TypeId::I64, (idx + 1) as u128);
                let next = fb.binop(Opcode::Sub, wz_ir::InstFlags::NONE, acc, step);
                fb.add_phi_incoming(phi, arm, next);
                let z = fb.const_int(TypeId::I64, 0);
                let cond = fb.icmp(wz_ir::ICmpPred::Ne, next, z);
                fb.branch(cond, hdr, exit_bb);
            }
            fb.switch_to_block(def_bb);
            fb.jump(exit_bb);
            fb.switch_to_block(exit_bb);
            fb.ret(&[acc]);
        }
        let (lowered_loop, _, _) = compile_and_lower_with_opt(&m_loop, OptLevel::Default);
        assert!(
            lowered_loop.vcode.insts.iter().any(|vi| matches!(
                &vi.kind,
                MKind::JumpTable(jt) if jt.targets.len() == 117
            )),
            "hot-loop byte dispatch [9..=125] with 16 cases must emit JumpTable at -O2"
        );
    }

    #[test]
    fn sparse_switch_span_84_does_not_emit_jump_table() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        for keys in [
            &[0u128, 41, 83][..],
            &[0u128, 10, 20, 30, 40, 50, 60, 83][..],
        ] {
            let mut m = Module::new(target);
            let sig = Signature::new(vec![TypeId::I8], vec![TypeId::I64], CallingConv::Aapcs64);
            let fid = m.define_function("sparse_sw", sig, Some(FunctionMeta::new(target.features)));
            {
                let f = m.defined_func_mut(fid).unwrap();
                let entry = f.create_block();
                let def_bb = f.create_block();
                let arms: Vec<BlockId> = (0..keys.len()).map(|_| f.create_block()).collect();
                let scrut = f.params[0];
                let mut fb = FunctionBuilder::new(f);
                fb.switch_to_block(entry);
                let cases: Vec<(u128, BlockId)> =
                    keys.iter().copied().zip(arms.iter().copied()).collect();
                fb.switch(scrut, def_bb, cases);
                for (idx, &arm) in arms.iter().enumerate() {
                    fb.switch_to_block(arm);
                    let v = fb.const_int(TypeId::I64, (idx + 1) as u128);
                    fb.ret(&[v]);
                }
                fb.switch_to_block(def_bb);
                let z = fb.const_int(TypeId::I64, 0);
                fb.ret(&[z]);
            }
            let (lowered_o2, _, _) = compile_and_lower_with_opt(&m, OptLevel::Default);
            assert!(
                !lowered_o2
                    .vcode
                    .insts
                    .iter()
                    .any(|vi| matches!(vi.kind, MKind::JumpTable(_))),
                "sparse switch with {} cases across span 84 must not emit JumpTable",
                keys.len()
            );
        }
    }

    #[test]
    fn per_block_vconst_cse_reuses_and_resets_across_blocks_and_calls() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let ext_sig = Signature::new(vec![], vec![], CallingConv::Aapcs64);
        let ext = m.declare_extern_func("clobber_fn", ext_sig);
        let sig = Signature::new(
            vec![TypeId::V128_I8, TypeId::I64],
            vec![TypeId::V128_I8],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function("vconst_cse", sig, Some(FunctionMeta::new(target.features)));
        {
            let f = m.defined_func_mut(fid).unwrap();
            let b0 = f.create_block();
            let b1 = f.create_block();
            let b2 = f.create_block();
            let (v_in, cond) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);
            let pat = [0x22u8; 16];
            // Block 0: two uses of `pat` before a call (1 VConst) + one use after call (2nd VConst).
            fb.switch_to_block(b0);
            let k1 = fb.const_vec(TypeId::V128_I8, &pat);
            let k2 = fb.const_vec(TypeId::V128_I8, &pat);
            let t1 = fb.add(v_in, k1);
            let t2 = fb.add(t1, k2);
            let _ = fb.call(ext, &[], TypeId::VOID, None, None);
            let k3 = fb.const_vec(TypeId::V128_I8, &pat);
            let t3 = fb.add(t2, k3);
            let zero = fb.const_int(TypeId::I64, 0);
            let is_nz = fb.icmp(wz_ir::ICmpPred::Ne, cond, zero);
            fb.branch(is_nz, b1, b2);
            // Block 1: fresh block resets cache -> 3rd VConst.
            fb.switch_to_block(b1);
            let k4 = fb.const_vec(TypeId::V128_I8, &pat);
            let t4 = fb.add(t3, k4);
            fb.ret(&[t4]);
            // Block 2: return t3.
            fb.switch_to_block(b2);
            fb.ret(&[t3]);
        }
        let lowered = lower_function_with_opt(&ModuleInfo::new(&m, &ModuleCtx {
            func_syms: &[SymRef(0), SymRef(1)],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 2,
            pic: true,
            emit_debug: false,
            verify_regalloc: false,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        }), &m.functions[0], OptLevel::Default).unwrap();
        let vconsts = lowered
            .vcode
            .insts
            .iter()
            .filter(|vi| {
                matches!(vi.kind, MKind::VConst { idx } if lowered.vcode.vconsts[idx as usize] == [0x22u8; 16])
            })
            .count();
        assert_eq!(
            vconsts, 3,
            "expected 1 VConst before call, 1 after call, and 1 in new block; got {vconsts}"
        );
    }

    #[test]
    fn switch_chain_emits_bitmask_cluster_range_collapse_and_bsearch() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

        // Part A: JSON whitespace switch {9, 10, 13, 32} -> single target => 64-bit bitmask.
        {
            let mut m = Module::new(target);
            let sig = Signature::new(vec![TypeId::I8], vec![TypeId::I64], CallingConv::Aapcs64);
            let fid = m.define_function("ws_switch", sig, Some(FunctionMeta::new(target.features)));
            {
                let f = m.defined_func_mut(fid).unwrap();
                let entry = f.create_block();
                let ws_bb = f.create_block();
                let other_bb = f.create_block();
                let scrut = f.params[0];
                let mut fb = FunctionBuilder::new(f);
                fb.switch_to_block(entry);
                fb.switch(
                    scrut,
                    other_bb,
                    vec![(9, ws_bb), (10, ws_bb), (13, ws_bb), (32, ws_bb)],
                );
                fb.switch_to_block(ws_bb);
                let one = fb.const_int(TypeId::I64, 1);
                fb.ret(&[one]);
                fb.switch_to_block(other_bb);
                let zero = fb.const_int(TypeId::I64, 0);
                fb.ret(&[zero]);
            }
            let (lowered, words) = compile_and_lower(&m);
            assert!(
                lowered
                    .vcode
                    .insts
                    .iter()
                    .any(|vi| matches!(vi.kind, MKind::SwitchChain(_))),
                "single-target whitespace switch must use SwitchChain bitmask, not JumpTable"
            );
            let expected_lsrv = crate::enc::encode(&A64Inst::shift_reg(
                Shift::Lsr,
                Size::X,
                Gpr::IP0,
                Gpr::IP0,
                Gpr::IP1,
            ));
            assert!(
                words.contains(&expected_lsrv),
                "expected `lsr x16, x16, x17` for 64-bit switch bitmask"
            );
            assert!(
                words.iter().any(|&w| (w & 0xFEF8_001F) == 0x3600_0010),
                "expected `tbz`/`tbnz x16, #0, ...` for 64-bit switch bitmask"
            );
        }

        // Part B: Sparse 64-bit switch with a collapsed range + >=6 disjoint ranges => binary search.
        {
            let mut m = Module::new(target);
            let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64);
            let fid = m.define_function("bsearch_switch", sig, Some(FunctionMeta::new(target.features)));
            {
                let f = m.defined_func_mut(fid).unwrap();
                let entry = f.create_block();
                let def_bb = f.create_block();
                let arms: Vec<BlockId> = (0..8).map(|_| f.create_block()).collect();
                let scrut = f.params[0];
                let mut fb = FunctionBuilder::new(f);
                fb.switch_to_block(entry);
                let cases = vec![
                    (100, arms[0]),
                    (101, arms[0]),
                    (102, arms[0]),
                    (5_000, arms[1]),
                    (10_000, arms[2]),
                    (20_000, arms[3]),
                    (40_000, arms[4]),
                    (80_000, arms[5]),
                    (160_000, arms[6]),
                    (320_000, arms[7]),
                ];
                fb.switch(scrut, def_bb, cases);
                for (idx, &arm) in arms.iter().enumerate() {
                    fb.switch_to_block(arm);
                    let v = fb.const_int(TypeId::I64, (idx + 1) as u128);
                    fb.ret(&[v]);
                }
                fb.switch_to_block(def_bb);
                let z = fb.const_int(TypeId::I64, 0);
                fb.ret(&[z]);
            }
            let (lowered, words) = compile_and_lower(&m);
            assert!(
                lowered
                    .vcode
                    .insts
                    .iter()
                    .any(|vi| matches!(vi.kind, MKind::SwitchChain(_))),
                "sparse switch must emit SwitchChain"
            );
            assert!(
                words
                    .iter()
                    .any(|&w| (w & 0xFF00_001F) == (0x5400_0000 | Cond::Lo.enc())),
                "expected `b.lo` instructions for balanced binary search"
            );
            assert!(
                words
                    .iter()
                    .any(|&w| (w & 0xFF00_001F) == (0x5400_0000 | Cond::Ls.enc())),
                "expected `b.ls` for collapsed contiguous range 100..=102"
            );
        }
    }

    #[test]
    fn or_chain_icmp_eq_lowers_to_branchless_bitmask_and_ccmp() {
        fn build_ws_or_chain(fb: &mut FunctionBuilder<'_>, x: ValueId) -> ValueId {
            let mut acc: Option<ValueId> = None;
            for byte in [9u128, 10, 13, 32] {
                let k = fb.const_int(TypeId::I8, byte);
                let eq = fb.icmp(ICmpPred::Eq, x, k);
                acc = Some(match acc {
                    None => eq,
                    Some(prev) => fb.binop(Opcode::Or, InstFlags::NONE, prev, eq),
                });
            }
            acc.unwrap()
        }

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

        // Part A: standalone `Or`-chain for whitespace `9, 10, 13, 32` returning `i1`.
        {
            let mut m = Module::new(target);
            let sig = Signature::new(vec![TypeId::I8], vec![TypeId::I1], CallingConv::Aapcs64);
            let fid = m.define_function("is_ws_or_chain", sig, Some(FunctionMeta::new(target.features)));
            {
                let f = m.defined_func_mut(fid).unwrap();
                let bb = f.create_block();
                let x = f.params[0];
                let mut fb = FunctionBuilder::new(f);
                fb.switch_to_block(bb);
                let res = build_ws_or_chain(&mut fb, x);
                fb.ret(&[res]);
            }
            let (lowered, _) = compile_and_lower(&m);
            let has_lsrv = lowered.vcode.insts.iter().any(|vi| {
                matches!(
                    vi.kind,
                    MKind::Real(A64Inst::DataProc2 {
                        op: DataProc2Op::Lsrv,
                        size: Size::X,
                        ..
                    })
                )
            });
            let has_and1 = lowered.vcode.insts.iter().any(|vi| {
                matches!(
                    vi.kind,
                    MKind::Real(A64Inst::LogicalImm {
                        op: LogicImmOp::And,
                        size: Size::W,
                        ..
                    })
                )
            });
            let has_ccmp = lowered.vcode.insts.iter().any(|vi| {
                matches!(
                    vi.kind,
                    MKind::Real(A64Inst::CondCompare {
                        op: CondCmpOp::Ccmp,
                        size: Size::W,
                        rhs: CcmpRhs::Imm(0),
                        nzcv: 0b0100,
                        cond: Cond::Ls,
                        ..
                    })
                )
            });
            let ws_mask_shifted = (1u64 | (1u64 << 1) | (1u64 << 4) | (1u64 << 23)) << 9;
            let has_mask_const = lowered.vcode.insts.iter().any(|vi| {
                matches!(vi.kind, MKind::Const { bits } if bits == ws_mask_shifted)
            });
            let has_sub_9 = lowered.vcode.insts.iter().any(|vi| {
                matches!(
                    vi.kind,
                    MKind::Real(A64Inst::AddSubImm {
                        op: AddSubOp::Sub,
                        imm12: 9,
                        ..
                    })
                )
            });
            assert!(has_lsrv, "expected `lsrv` for Or-chain bitmask: {:?}", lowered.vcode.insts);
            assert!(has_and1, "expected `and #1` for Or-chain bitmask: {:?}", lowered.vcode.insts);
            assert!(has_ccmp, "expected `ccmp w, #0, #4, ls`: {:?}", lowered.vcode.insts);
            assert!(has_mask_const, "expected shifted whitespace bitmask 0x1_0000_2600");
            assert!(!has_sub_9, "shifted bitmask with min_k=0 must eliminate `sub #9`");

            let min_k = 0u32;
            let span = 32u32;
            let mask: u64 = ws_mask_shifted;
            let eval = |x: u8| -> bool {
                let diff = u32::from(x).wrapping_sub(min_k);
                let bit = (mask >> (diff & 63)) & 1;
                let cond_ls = diff <= span;
                let z = if cond_ls { bit == 0 } else { true };
                !z
            };
            for x in [0u8, 8, 9, 10, 11, 12, 13, 14, 31, 32, 33, 73, 74, 77, 96, 255] {
                let expected = matches!(x, 9 | 10 | 13 | 32);
                assert_eq!(eval(x), expected, "boundary mismatch for x={x}");
            }
        }

        // Part B: `Or`-chain fused directly into a `Branch` (zero `cset`, zero `tst`).
        {
            let mut m = Module::new(target);
            let sig = Signature::new(vec![TypeId::I8], vec![TypeId::I64], CallingConv::Aapcs64);
            let fid = m.define_function("branch_ws_or_chain", sig, Some(FunctionMeta::new(target.features)));
            {
                let f = m.defined_func_mut(fid).unwrap();
                let entry = f.create_block();
                let yes_bb = f.create_block();
                let no_bb = f.create_block();
                let x = f.params[0];
                let mut fb = FunctionBuilder::new(f);
                fb.switch_to_block(entry);
                let cond = build_ws_or_chain(&mut fb, x);
                fb.branch(cond, yes_bb, no_bb);

                fb.switch_to_block(yes_bb);
                let one = fb.const_int(TypeId::I64, 1);
                fb.ret(&[one]);

                fb.switch_to_block(no_bb);
                let zero = fb.const_int(TypeId::I64, 0);
                fb.ret(&[zero]);
            }
            let (lowered, _) = compile_and_lower(&m);
            assert!(
                lowered
                    .vcode
                    .insts
                    .iter()
                    .any(|vi| matches!(vi.kind, MKind::BrFlags { cond: Cond::Ne, .. })),
                "Or-chain feeding Branch must fuse directly into BrFlags(Ne)"
            );
            assert!(
                !lowered.vcode.insts.iter().any(|vi| matches!(
                    vi.kind,
                    MKind::Real(A64Inst::CondSelect {
                        op: CondSelOp::Csinc,
                        ..
                    })
                )),
                "fused Or-chain branch must not emit cset"
            );
        }

        // Part C: `normalize_or_bitmask` overflow guard (`min_k + span == 64` must not shift).
        {
            let ov = int::OrBitmaskMatch {
                x: ValueId::new(0),
                bits: 64,
                min_k: 1,
                span: 63,
                mask: (1u64 << 63) | 1,
                mask_reg: None,
                exclusive_span: false,
                fused: Vec::new(),
            };
            assert_eq!(Lower::normalize_or_bitmask(&ov), (1, 63, (1u64 << 63) | 1));
            let ok = int::OrBitmaskMatch {
                x: ValueId::new(0),
                bits: 8,
                min_k: 9,
                span: 23,
                mask: 0x0080_0013,
                mask_reg: None,
                exclusive_span: false,
                fused: Vec::new(),
            };
            assert_eq!(Lower::normalize_or_bitmask(&ok), (0, 32, 0x1_0000_2600));
        }

        // Part D: `parse_whitespace`-shaped loop hoists shifted mask `0x1_0000_2600` to preheader
        // with zero `sub #9` and zero mask materialization inside the loop.
        {
            const WS_SHIFTED: u64 = 0x1_0000_2600;
            let mut m = Module::new(target);
            let sig = Signature::new(
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::AppleAapcs64,
            );
            let fid = m.define_function(
                "hoist_ws_bitmask",
                sig,
                Some(FunctionMeta::new(target.features)),
            );
            {
                let f = m.defined_func_mut(fid).unwrap();
                let [entry, loop_bb, exit_bb] = [f.create_block(), f.create_block(), f.create_block()];
                let (ptr, n) = (f.params[0], f.params[1]);
                let mut fb = FunctionBuilder::new(f);
                fb.switch_to_block(entry);
                let z = fb.const_int(TypeId::I64, 0);
                let one = fb.const_int(TypeId::I64, 1);
                fb.jump(loop_bb);

                fb.switch_to_block(loop_bb);
                let (i_phi, i_val) = fb.phi(TypeId::I64, &[(entry, z)]);
                let elem_ptr = fb.ptr_offset(ptr, i_val);
                let ch = fb.load(elem_ptr, TypeId::I8, 1);
                let is_ws = build_ws_or_chain(&mut fb, ch);
                let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i_val, one);
                let in_bounds = fb.icmp(ICmpPred::Ult, i_next, n);
                let keep_going = fb.binop(Opcode::And, InstFlags::NONE, is_ws, in_bounds);
                fb.add_phi_incoming(i_phi, loop_bb, i_next);
                fb.branch(keep_going, loop_bb, exit_bb);

                fb.switch_to_block(exit_bb);
                fb.ret(&[i_val]);
            }
            let (lowered, _, _) = compile_and_lower_with_opt(&m, OptLevel::Default);
            let pre_has_mask = lowered.vcode.blocks.iter().any(|blk| {
                blk.loop_depth == 0
                    && lowered.vcode.insts[blk.start as usize..blk.end as usize]
                        .iter()
                        .any(|vi| matches!(vi.kind, MKind::Const { bits } if bits == WS_SHIFTED))
            });
            let loop_has_mask = lowered.vcode.blocks.iter().any(|blk| {
                blk.loop_depth > 0
                    && lowered.vcode.insts[blk.start as usize..blk.end as usize]
                        .iter()
                        .any(|vi| matches!(vi.kind, MKind::Const { bits } if bits == WS_SHIFTED))
            });
            assert!(pre_has_mask, "expected shifted whitespace mask {WS_SHIFTED:#x} hoisted to preheader");
            assert!(!loop_has_mask, "shifted whitespace mask {WS_SHIFTED:#x} must not stay in loop body");
            let loop_has_sub_9 = lowered.vcode.blocks.iter().any(|blk| {
                blk.loop_depth > 0
                    && lowered.vcode.insts[blk.start as usize..blk.end as usize]
                        .iter()
                        .any(|vi| {
                            matches!(
                                vi.kind,
                                MKind::Real(A64Inst::AddSubImm {
                                    op: AddSubOp::Sub,
                                    imm12: 9,
                                    ..
                                })
                            )
                        })
            });
            assert!(!loop_has_sub_9, "shifted whitespace mask must eliminate `sub #9` in loop body");
        }
    }

    #[test]
    fn inline_copy_dyn_for_hot_dynamic_memcpy_and_call_fallbacks() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

        let build_copy = |overlap: bool, cold_block: bool| -> Module {
            let mut m = Module::new(target);
            let sig = Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I1],
                vec![],
                CallingConv::Aapcs64,
            );
            let fid = m.define_function("dyn_copy", sig, Some(FunctionMeta::new(target.features)));
            let f = m.defined_func_mut(fid).unwrap();
            let entry = f.create_block();
            let copy_bb = f.create_block();
            let done_bb = f.create_block();
            if cold_block {
                f.blocks[copy_bb.index()].cold = true;
            }
            let [dst, src, len, cond] = [f.params[0], f.params[1], f.params[2], f.params[3]];
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            fb.branch(cond, copy_bb, done_bb);
            fb.switch_to_block(copy_bb);
            if overlap {
                fb.memmove(dst, src, len, 1, false);
            } else {
                fb.memcpy(dst, src, len, 1, false);
            }
            fb.jump(done_bb);
            fb.switch_to_block(done_bb);
            fb.ret(&[]);
            m
        };

        let m_hot = build_copy(false, false);
        let (lowered_hot, _words, relocs_hot) = compile_and_lower_with_opt(&m_hot, OptLevel::Default);
        assert!(lowered_hot.has_calls, "InlineCopyDyn must set has_calls=true so LR is saved");
        assert!(
            lowered_hot
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::InlineCopyDyn { .. }) && vi.is_call),
            "hot dynamic memcpy at -O2 must emit InlineCopyDyn with is_call=true"
        );
        assert!(
            !relocs_hot.is_empty(),
            "InlineCopyDyn slow path must emit a bl memcpy relocation"
        );

        let m_cold = build_copy(false, true);
        let (lowered_cold, _, _) = compile_and_lower_with_opt(&m_cold, OptLevel::Default);
        assert!(
            !lowered_cold
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::InlineCopyDyn { .. })),
            "cold block memcpy must not emit InlineCopyDyn"
        );

        let (lowered_o0, _, _) = compile_and_lower_with_opt(&m_hot, OptLevel::None);
        assert!(
            !lowered_o0
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::InlineCopyDyn { .. })),
            "-O0 memcpy must not emit InlineCopyDyn"
        );

        let m_move = build_copy(true, false);
        let (lowered_move, _, _) = compile_and_lower_with_opt(&m_move, OptLevel::Default);
        assert!(
            !lowered_move
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::InlineCopyDyn { .. })),
            "dynamic memmove must not emit InlineCopyDyn"
        );
    }

    fn lower_single_block(
        name: &str,
        params: Vec<TypeId>,
        rets: Vec<TypeId>,
        body: impl FnOnce(&mut FunctionBuilder<'_>, &[ValueId]),
    ) -> (Lowered, Vec<u32>) {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(params, rets, CallingConv::Aapcs64);
        let fid = m.define_function(name, sig, Some(FunctionMeta::new(target.features)));
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let ps = f.params.clone();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            body(&mut fb, &ps);
        }
        compile_and_lower(&m)
    }

    #[test]
    fn fconst_uses_literal_pool_for_non_imm8_and_fast_paths_for_zero_and_imm8() {
        // Non-imm8 f32 / f64 -> PC-relative `ldr s/d` literal pool loads (top bits 0x1C / 0x5C).
        let (_, w32) = lower_single_block("f32_pi", vec![], vec![TypeId::F32], |fb, _| {
            let c = fb.const_f32(std::f32::consts::PI);
            fb.ret(&[c]);
        });
        assert!(
            w32.iter().any(|&w| (w & 0xFF00_0000) == 0x1C00_0000),
            "expected `ldr s, .+off` literal load for f32 PI: {w32:#x?}"
        );

        let (_, w64) = lower_single_block("f64_pi", vec![], vec![TypeId::F64], |fb, _| {
            let c = fb.const_f64(std::f64::consts::PI);
            fb.ret(&[c]);
        });
        assert!(
            w64.iter().any(|&w| (w & 0xFF00_0000) == 0x5C00_0000),
            "expected `ldr d, .+off` literal load for f64 PI: {w64:#x?}"
        );

        // +0.0 and 2.0 keep fast-path `fmov` without literal pool.
        let (_, w_fast) = lower_single_block("f64_fast", vec![TypeId::F64], vec![TypeId::F64], |fb, ps| {
            let z = fb.const_f64(0.0);
            let two = fb.const_f64(2.0);
            let s = fb.binop(Opcode::FAdd, InstFlags::NONE, ps[0], z);
            let out = fb.binop(Opcode::FAdd, InstFlags::NONE, s, two);
            fb.ret(&[out]);
        });
        assert!(
            !w_fast.iter().any(|&w| (w & 0xFF00_0000) == 0x5C00_0000),
            "+0.0 and 2.0 must use fmov fast paths, not literal pool"
        );
    }

    #[test]
    fn store_zero_uses_zr_and_adjacent_mem_pairs_into_stp_ldp() {
        let (lowered_st, words_st) = lower_single_block(
            "store_zero_pair",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            |fb, ps| {
                let z = fb.const_int(TypeId::I64, 0);
                let c8 = fb.const_int(TypeId::I64, 8);
                let p8 = fb.ptr_offset(ps[0], c8);
                fb.store(ps[0], ps[1], 8);
                fb.store(p8, z, 8);
                fb.ret(&[]);
            },
        );
        assert!(
            lowered_st
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::Mem { load: false, zero: true, .. })),
            "expected zero store via ZR without materializing 0"
        );
        // `stp x1, xzr, [x0, #0]`: 64-bit STP offset has (w & 0xFFC0_0000) == 0xA900_0000, rt2 == 31.
        assert!(
            words_st
                .iter()
                .any(|&w| (w & 0xFFC0_0000) == 0xA900_0000 && ((w >> 10) & 0x1F) == 31),
            "expected `stp x1, xzr, [x0]` pairing: {words_st:#x?}"
        );

        let (_, words_ld) = lower_single_block(
            "load_pair_sum",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            |fb, ps| {
                let c8 = fb.const_int(TypeId::I64, 8);
                let p8 = fb.ptr_offset(ps[0], c8);
                let a = fb.load(ps[0], TypeId::I64, 8);
                let b = fb.load(p8, TypeId::I64, 8);
                let s = fb.add(a, b);
                fb.ret(&[s]);
            },
        );
        // `ldp x, x, [x0, #0]`: 64-bit LDP offset has (w & 0xFFC0_0000) == 0xA940_0000.
        assert!(
            words_ld.iter().any(|&w| (w & 0xFFC0_0000) == 0xA940_0000),
            "expected `ldp x, x, [x0]` pairing: {words_ld:#x?}"
        );
    }

    #[test]
    fn madd_msub_fuses_general_and_mul10_but_skips_pow2_and_3_5_9() {
        let (l_madd, _) = lower_single_block(
            "madd_ten",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            |fb, ps| {
                let k10 = fb.const_int(TypeId::I64, 10);
                let prod = fb.mul(ps[0], k10);
                let out = fb.add(prod, ps[1]);
                fb.ret(&[out]);
            },
        );
        assert!(
            l_madd.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::DataProc3 {
                    op: crate::enc::DataProc3Op::Madd,
                    ra,
                    ..
                }) if !ra.is_zr()
            )),
            "expected `madd` for acc * 10 + digit"
        );

        let (l_msub, _) = lower_single_block(
            "msub_gen",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            |fb, ps| {
                let prod = fb.mul(ps[1], ps[2]);
                let out = fb.sub(ps[0], prod);
                fb.ret(&[out]);
            },
        );
        assert!(
            l_msub.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::DataProc3 {
                    op: crate::enc::DataProc3Op::Msub,
                    ra,
                    ..
                }) if !ra.is_zr()
            )),
            "expected `msub` for a - b * c"
        );

        let (l_skip3, _) = lower_single_block(
            "skip_mul3",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            |fb, ps| {
                let k3 = fb.const_int(TypeId::I64, 3);
                let prod = fb.mul(ps[0], k3);
                let out = fb.add(prod, ps[1]);
                fb.ret(&[out]);
            },
        );
        assert!(
            !l_skip3.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::DataProc3 {
                    op: crate::enc::DataProc3Op::Madd,
                    ..
                })
            )),
            "x * 3 + y must keep single-cycle shift-add instead of madd"
        );
    }

    #[test]
    fn tst_and_masked_eq_branch_lowering() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let build_branch_fn =
            |name: &str, ty: TypeId, mk_cond: fn(&mut FunctionBuilder<'_>, ValueId) -> ValueId| {
                let mut m = Module::new(target);
                let sig = Signature::new(vec![ty], vec![TypeId::I64], CallingConv::Aapcs64);
                let fid = m.define_function(name, sig, Some(FunctionMeta::new(target.features)));
                {
                    let f = m.defined_func_mut(fid).unwrap();
                    let entry = f.create_block();
                    let t_bb = f.create_block();
                    let f_bb = f.create_block();
                    let x = f.params[0];
                    let mut fb = FunctionBuilder::new(f);
                    fb.switch_to_block(entry);
                    let c = mk_cond(&mut fb, x);
                    fb.branch(c, t_bb, f_bb);
                    fb.switch_to_block(t_bb);
                    let one = fb.const_int(TypeId::I64, 1);
                    fb.ret(&[one]);
                    fb.switch_to_block(f_bb);
                    let zero = fb.const_int(TypeId::I64, 0);
                    fb.ret(&[zero]);
                }
                compile_and_lower(&m)
            };

        // Single-bit equality `(x & (1 << 12)) == (1 << 12)` -> BrBit { bit: 12, nonzero: true }.
        let (l_bit_eq, _) = build_branch_fn("br_bit12_eq", TypeId::I64, |fb, x| {
            let m = fb.const_int(TypeId::I64, 1 << 12);
            let a = fb.binop(Opcode::And, InstFlags::NONE, x, m);
            fb.icmp(ICmpPred::Eq, a, m)
        });
        assert!(
            l_bit_eq.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::BrBit {
                    bit: 12,
                    nonzero: true,
                    ..
                }
            )),
            "expected BrBit bit=12 nonzero=true for (x & mask) == mask"
        );

        // Multi-bit mask `(x & 0xff) == 0` -> `tst` (`LogicalImm Ands ZR`) + `BrFlags(Eq)`, no `BrZero`.
        let (l_tst, _) = build_branch_fn("br_tst", TypeId::I64, |fb, x| {
            let m = fb.const_int(TypeId::I64, 0xff);
            let z = fb.const_int(TypeId::I64, 0);
            let a = fb.binop(Opcode::And, InstFlags::NONE, x, m);
            fb.icmp(ICmpPred::Eq, a, z)
        });
        assert!(
            l_tst.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::LogicalImm {
                    op: LogicImmOp::Ands,
                    rd,
                    ..
                }) if rd.is_zr()
            )),
            "expected `tst` LogicalImm Ands"
        );
        assert!(
            !l_tst
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::BrZero { .. })),
            "fused tst branch must not emit BrZero"
        );
    }

    #[test]
    fn shifted_reg_alu_cmp_ptr_offset_and_extr_on_add() {
        let (l_alu, _) = lower_single_block(
            "shifted_alu",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            |fb, ps| {
                let k3 = fb.const_int(TypeId::I64, 3);
                let sh = fb.binop(Opcode::Shl, InstFlags::NONE, ps[1], k3);
                let sum = fb.add(ps[0], sh);
                fb.ret(&[sum]);
            },
        );
        assert!(l_alu.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::AddSubShifted {
                op: AddSubOp::Add,
                shift: Shift::Lsl,
                amount: 3,
                ..
            })
        )));

        let (l_cmp, _) = lower_single_block(
            "shifted_cmp",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I1],
            |fb, ps| {
                let k4 = fb.const_int(TypeId::I64, 4);
                let sh = fb.binop(Opcode::LShr, InstFlags::NONE, ps[0], k4);
                let c = fb.icmp(ICmpPred::Ult, sh, ps[1]);
                fb.ret(&[c]);
            },
        );
        assert!(l_cmp.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::AddSubShifted {
                op: AddSubOp::Subs,
                rd,
                shift: Shift::Lsr,
                amount: 4,
                ..
            }) if rd.is_zr()
        )));

        let (l_ptr, _) = lower_single_block(
            "shifted_ptr",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::PTR],
            |fb, ps| {
                let k4 = fb.const_int(TypeId::I64, 4);
                let sh = fb.binop(Opcode::Shl, InstFlags::NONE, ps[1], k4);
                let p = fb.ptr_offset(ps[0], sh);
                fb.ret(&[p]);
            },
        );
        assert!(l_ptr.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::AddSubShifted {
                op: AddSubOp::Add,
                size: Size::X,
                shift: Shift::Lsl,
                amount: 4,
                ..
            })
        )));

        let (l_extr, _) = lower_single_block(
            "extr_add",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            |fb, ps| {
                let k48 = fb.const_int(TypeId::I64, 48);
                let k16 = fb.const_int(TypeId::I64, 16);
                let hi = fb.binop(Opcode::Shl, InstFlags::NONE, ps[0], k48);
                let lo = fb.binop(Opcode::LShr, InstFlags::NONE, ps[1], k16);
                let res = fb.add(hi, lo);
                fb.ret(&[res]);
            },
        );
        assert!(l_extr.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::Extr {
                size: Size::X,
                lsb: 16,
                ..
            })
        )));
    }

    #[test]
    fn select_folds_zr_constants_and_csinc_csinv_csneg_producers() {
        let (l_inc, _) = lower_single_block(
            "sel_csinc",
            vec![TypeId::I1, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            |fb, ps| {
                let one = fb.const_int(TypeId::I64, 1);
                let inc = fb.add(ps[1], one);
                let res = fb.select(ps[0], inc, ps[2]);
                fb.ret(&[res]);
            },
        );
        assert!(l_inc.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::CondSelect {
                op: CondSelOp::Csinc,
                size: Size::X,
                ..
            })
        )));
        assert!(!l_inc.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::AddSubImm {
                op: AddSubOp::Add,
                ..
            })
        )));

        let (l_neg0, _) = lower_single_block(
            "sel_csneg_zr",
            vec![TypeId::I1, TypeId::I32],
            vec![TypeId::I32],
            |fb, ps| {
                let neg = fb.neg(ps[1]);
                let z = fb.const_int(TypeId::I32, 0);
                let res = fb.select(ps[0], neg, z);
                fb.ret(&[res]);
            },
        );
        assert!(l_neg0.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::CondSelect {
                op: CondSelOp::Csneg,
                size: Size::W,
                rn,
                ..
            }) if rn.is_zr()
        )));

        let (l_all1, _) = lower_single_block(
            "sel_csinv_zr",
            vec![TypeId::I1, TypeId::I32],
            vec![TypeId::I32],
            |fb, ps| {
                let all1 = fb.const_int(TypeId::I32, u32::MAX as u128);
                let res = fb.select(ps[0], ps[1], all1);
                fb.ret(&[res]);
            },
        );
        assert!(l_all1.vcode.insts.iter().any(|vi| matches!(
            vi.kind,
            MKind::Real(A64Inst::CondSelect {
                op: CondSelOp::Csinv,
                size: Size::W,
                rm,
                ..
            }) if rm.is_zr()
        )));
    }

    #[test]
    fn subword_zext_elided_for_store_trunc_and_mask_but_kept_for_return() {
        let count_and_imm = |l: &Lowered| -> usize {
            l.vcode
                .insts
                .iter()
                .filter(|vi| {
                    matches!(
                        vi.kind,
                        MKind::Real(A64Inst::LogicalImm {
                            op: LogicImmOp::And,
                            ..
                        })
                    )
                })
                .count()
        };

        // `i8` Add -> Store only: 2 incoming param zexts, 0 extra for Add!
        let (l_store, _) = lower_single_block(
            "i8_add_store",
            vec![TypeId::PTR, TypeId::I8, TypeId::I8],
            vec![],
            |fb, ps| {
                let s = fb.add(ps[1], ps[2]);
                fb.store(ps[0], s, 1);
                fb.ret(&[]);
            },
        );
        let (l_ret, _) = lower_single_block(
            "i8_add_ret",
            vec![TypeId::I8, TypeId::I8],
            vec![TypeId::I8],
            |fb, ps| {
                let s = fb.add(ps[0], ps[1]);
                fb.ret(&[s]);
            },
        );
        assert_eq!(count_and_imm(&l_store), 2, "store-only i8 add must elide zext_subword");
        assert_eq!(count_and_imm(&l_ret), 3, "returned i8 add must retain zext_subword");

        // `i16` Shl -> Trunc to `i8`: 1 param zext + 1 trunc zext (`0xff`), 0 `0xffff` zext for Shl!
        let (l_trunc, _) = lower_single_block(
            "i16_shl_trunc",
            vec![TypeId::I16],
            vec![TypeId::I8],
            |fb, ps| {
                let k2 = fb.const_int(TypeId::I16, 2);
                let sh = fb.binop(Opcode::Shl, InstFlags::NONE, ps[0], k2);
                let tr = fb.cast(Opcode::Trunc, sh, TypeId::I8);
                fb.ret(&[tr]);
            },
        );
        assert_eq!(
            count_and_imm(&l_trunc),
            2,
            "i16 shl feeding trunc i8 must elide 16-bit zext"
        );

        // `i8` Sub -> `And` with `0x0f`: 2 param zexts + 1 `and #0x0f`, 0 `and #0xff` for Sub!
        let (l_mask, _) = lower_single_block(
            "i8_sub_mask",
            vec![TypeId::I8, TypeId::I8],
            vec![TypeId::I8],
            |fb, ps| {
                let diff = fb.sub(ps[0], ps[1]);
                let m = fb.const_int(TypeId::I8, 0x0f);
                let out = fb.binop(Opcode::And, InstFlags::NONE, diff, m);
                fb.ret(&[out]);
            },
        );
        assert_eq!(
            count_and_imm(&l_mask),
            3,
            "i8 sub feeding `and #0x0f` must elide 8-bit zext"
        );
    }

    #[test]
    fn hoisted_imms_skips_one_inst_and_hoists_multi_inst_to_loop_preheader() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function("hoist_preheader", sig, Some(FunctionMeta::new(target.features)));
        let (entry_bb, early_bb, pre_bb, hdr_bb, exit_bb);
        let multi_c = 0x1234_5678_9abc_def0u64;
        {
            let f = m.defined_func_mut(fid).unwrap();
            entry_bb = f.create_block();
            early_bb = f.create_block();
            pre_bb = f.create_block();
            hdr_bb = f.create_block();
            exit_bb = f.create_block();
            let [n, x] = [f.params[0], f.params[1]];
            let mut fb = FunctionBuilder::new(f);

            fb.switch_to_block(entry_bb);
            let z = fb.const_int(TypeId::I64, 0);
            let is_zero = fb.icmp(ICmpPred::Eq, n, z);
            fb.branch(is_zero, early_bb, pre_bb);

            fb.switch_to_block(early_bb);
            fb.ret(&[x]);

            fb.switch_to_block(pre_bb);
            let init = fb.const_int(TypeId::I64, 0);
            fb.jump(hdr_bb);

            fb.switch_to_block(hdr_bb);
            let (p_i, i) = fb.phi(TypeId::I64, &[(pre_bb, init)]);
            let (p_acc, acc) = fb.phi(TypeId::I64, &[(pre_bb, x)]);
            // 1-instruction constant (#9) must NEVER be hoisted; multi-inst constant MUST hoist to pre_bb!
            let c9 = fb.const_int(TypeId::I64, 9);
            let cm = fb.const_int(TypeId::I64, u128::from(multi_c));
            let s1 = fb.mul(acc, c9);
            let s2 = fb.add(s1, cm);
            let c1 = fb.const_int(TypeId::I64, 1);
            let ni = fb.add(i, c1);
            let done = fb.icmp(ICmpPred::Uge, ni, n);
            fb.add_phi_incoming(p_i, hdr_bb, ni);
            fb.add_phi_incoming(p_acc, hdr_bb, s2);
            fb.branch(done, exit_bb, hdr_bb);

            fb.switch_to_block(exit_bb);
            fb.ret(&[s2]);
        }
        let (lowered, _) = compile_and_lower(&m);
        let entry_consts: Vec<u64> = {
            let b0 = &lowered.vcode.blocks[0];
            lowered.vcode.insts[b0.start as usize..b0.end as usize]
                .iter()
                .filter_map(|vi| match vi.kind {
                    MKind::Const { bits } => Some(bits),
                    _ => None,
                })
                .collect()
        };
        assert!(
            !entry_consts.contains(&9),
            "1-inst constant #9 must never be hoisted into entry: {entry_consts:?}"
        );
        assert!(
            !entry_consts.contains(&multi_c),
            "multi-inst constant used only in loop arm must not be hoisted into entry: {entry_consts:?}"
        );
        let pre_has_multi = lowered.vcode.blocks[1..].iter().any(|blk| {
            blk.loop_depth == 0
                && lowered.vcode.insts[blk.start as usize..blk.end as usize]
                    .iter()
                    .any(|vi| matches!(vi.kind, MKind::Const { bits } if bits == multi_c))
        });
        assert!(
            pre_has_multi,
            "multi-inst constant must be hoisted into the non-loop preheader block"
        );
    }

    #[test]
    fn vec_extract_lane0_uses_fmov_for_i64_and_i32() {
        let (l64, _) = lower_single_block(
            "extract_lane0_i64",
            vec![TypeId::V128_I64],
            vec![TypeId::I64],
            |fb, ps| {
                let lo = fb.vec_extract_lane(ps[0], 0);
                fb.ret(&[lo]);
            },
        );
        assert!(
            l64.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::FmovToGpr {
                    size: crate::enc::FpSize::D,
                    int_size: Size::X,
                    ..
                })
            )),
            "expected `fmov xD, dN` for lane-0 I64 VecExtractLane"
        );

        let (l32, _) = lower_single_block(
            "extract_lane0_i32",
            vec![TypeId::V128_I32],
            vec![TypeId::I32],
            |fb, ps| {
                let lo = fb.vec_extract_lane(ps[0], 0);
                fb.ret(&[lo]);
            },
        );
        assert!(
            l32.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::FmovToGpr {
                    size: crate::enc::FpSize::S,
                    int_size: Size::W,
                    ..
                })
            )),
            "expected `fmov wD, sN` for lane-0 I32 VecExtractLane"
        );
    }

    #[test]
    fn shift_elides_full_width_masks_and_keeps_narrower_masks() {
        let count_and_imm = |l: &Lowered| -> usize {
            l.vcode
                .insts
                .iter()
                .filter(|vi| {
                    matches!(
                        vi.kind,
                        MKind::Real(A64Inst::LogicalImm {
                            op: LogicImmOp::And,
                            ..
                        })
                    )
                })
                .count()
        };

        let (l64_strip, _) = lower_single_block(
            "shl64_mask63",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            |fb, ps| {
                let m = fb.const_int(TypeId::I64, 63);
                let amt = fb.binop(Opcode::And, InstFlags::NONE, ps[1], m);
                let r = fb.binop(Opcode::Shl, InstFlags::NONE, ps[0], amt);
                fb.ret(&[r]);
            },
        );
        assert_eq!(count_and_imm(&l64_strip), 0, "& 63 must be elided before 64-bit lsl");

        let (l32_strip, _) = lower_single_block(
            "lsr32_mask31",
            vec![TypeId::I32, TypeId::I32],
            vec![TypeId::I32],
            |fb, ps| {
                let m = fb.const_int(TypeId::I32, 31);
                let amt = fb.binop(Opcode::And, InstFlags::NONE, ps[1], m);
                let r = fb.binop(Opcode::LShr, InstFlags::NONE, ps[0], amt);
                fb.ret(&[r]);
            },
        );
        assert_eq!(count_and_imm(&l32_strip), 0, "& 31 must be elided before 32-bit lsr");

        let (l64_keep, _) = lower_single_block(
            "shl64_mask15",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            |fb, ps| {
                let m = fb.const_int(TypeId::I64, 15);
                let amt = fb.binop(Opcode::And, InstFlags::NONE, ps[1], m);
                let r = fb.binop(Opcode::Shl, InstFlags::NONE, ps[0], amt);
                fb.ret(&[r]);
            },
        );
        assert_eq!(count_and_imm(&l64_keep), 1, "& 15 must be preserved before 64-bit lsl");
    }

    #[test]
    fn multi_use_and_branch_upgrades_to_ands_and_carry_add_uses_adds_cinc_and_adc_xzr() {
        // 1. Multi-use `and` followed immediately by `icmp == 0; branch` -> `ands` + `b.eq`
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let fid = m.define_function("multi_use_ands_br", sig, Some(FunctionMeta::new(target.features)));
        {
            let f = m.defined_func_mut(fid).unwrap();
            let [entry, nz_bb, z_bb] = [f.create_block(), f.create_block(), f.create_block()];
            let x = f.params[0];
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let mask = fb.const_int(TypeId::I64, 0xff);
            let masked = fb.binop(Opcode::And, InstFlags::NONE, x, mask);
            let zero = fb.const_int(TypeId::I64, 0);
            let eq = fb.icmp(ICmpPred::Eq, masked, zero);
            fb.branch(eq, z_bb, nz_bb);
            fb.switch_to_block(nz_bb);
            fb.ret(&[masked]);
            fb.switch_to_block(z_bb);
            fb.ret(&[zero]);
        }
        let (l_ands, _) = compile_and_lower(&m);
        assert!(
            l_ands.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::LogicalImm {
                    op: LogicImmOp::Ands,
                    rd,
                    ..
                }) if !rd.is_zr()
            )),
            "expected multi-use `and` to upgrade to `ands rd, rn, #imm`"
        );
        assert!(
            l_ands.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::BrFlags { cond: Cond::Eq, .. }
            )),
            "expected BrFlags(Eq) after upgraded `ands`"
        );

        // 2. `zmij::to_decimal` add-with-carry pattern: `sum = a + b; c = sum <u a; hi2 = hi + zext(c)`
        let (l_carry, _) = lower_single_block(
            "zmij_add_carry_cinc",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            |fb, ps| {
                let sum = fb.add(ps[0], ps[1]);
                let c = fb.icmp(ICmpPred::Ult, sum, ps[0]);
                let ce = fb.cast(Opcode::ZExt, c, TypeId::I64);
                let hi2 = fb.add(ps[2], ce);
                let out = fb.binop(Opcode::Xor, InstFlags::NONE, sum, hi2);
                fb.ret(&[out]);
            },
        );
        assert!(
            l_carry.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::AddSubShifted {
                    op: AddSubOp::Adds,
                    size: Size::X,
                    ..
                })
            )),
            "expected `adds` for sum = a + b"
        );
        assert!(
            l_carry.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::CondSelect {
                    op: CondSelOp::Csinc,
                    size: Size::X,
                    cond: Cond::Lo,
                    ..
                })
            )),
            "expected `cinc hi2, hi, hs` (encoded as csinc lo)"
        );

        // 3. `i128` add with zero-extended `u64` -> `adc hi, a1, xzr` with NO `Const { bits: 0 }`!
        let (l_adc_zr, _) = lower_single_block(
            "i128_add_u64_xzr",
            vec![TypeId::I128, TypeId::I64],
            vec![TypeId::I128],
            |fb, ps| {
                let b128 = fb.cast(Opcode::ZExt, ps[1], TypeId::I128);
                let out = fb.add(ps[0], b128);
                fb.ret(&[out]);
            },
        );
        assert!(
            l_adc_zr.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::AddSubCarry {
                    op: crate::enc::CarryOp::Adc,
                    size: Size::X,
                    rm,
                    ..
                }) if rm.is_zr()
            )),
            "expected `adc hi, a1, xzr` for i128 + zext(u64)"
        );
        assert!(
            !l_adc_zr
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::Const { bits: 0 })),
            "must not materialize #0 for high half of zext(u64) in i128 add"
        );
    }

    #[test]
    fn vec_mla_mls_fusion_handles_4s_8h_and_skips_2d() {
        use crate::enc::{VArr, VecBinOp};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let make_vec_mod = |name: &str, ty: TypeId, is_sub: bool| {
            let mut m = Module::new(target);
            let sig = Signature::new(vec![ty, ty, ty], vec![ty], CallingConv::AppleAapcs64);
            let fid = m.define_function(name, sig, Some(FunctionMeta::new(target.features)));
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let (acc, a, b) = (f.params[0], f.params[1], f.params[2]);
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, a, b);
            let out = if is_sub {
                fb.binop(Opcode::Sub, InstFlags::NONE, acc, prod)
            } else {
                fb.binop(Opcode::Add, InstFlags::NONE, acc, prod)
            };
            fb.ret(&[out]);
            m
        };

        let m_4s = make_vec_mod("mla_4s", TypeId::V128_I32, false);
        let (l_4s, _, _) = compile_and_lower_with_opt(&m_4s, OptLevel::Default);
        assert!(
            l_4s.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::VecBinary { op: VecBinOp::Mla, arr: VArr::S4, .. })
            )),
            "expected mul.4s + add.4s to fuse into mla.4s"
        );

        let m_8h = make_vec_mod("mla_8h", TypeId::V128_I16, false);
        let (l_8h, _, _) = compile_and_lower_with_opt(&m_8h, OptLevel::Default);
        assert!(
            l_8h.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::VecBinary { op: VecBinOp::Mla, arr: VArr::H8, .. })
            )),
            "expected mul.8h + add.8h to fuse into mla.8h"
        );

        let m_4s_sub = make_vec_mod("mls_4s", TypeId::V128_I32, true);
        let (l_4s_sub, _, _) = compile_and_lower_with_opt(&m_4s_sub, OptLevel::Default);
        assert!(
            l_4s_sub.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::VecBinary { op: VecBinOp::Mls, arr: VArr::S4, .. })
            )),
            "expected sub.4s(acc, mul.4s) to fuse into mls.4s"
        );

        let m_2d = make_vec_mod("no_mla_2d", TypeId::V128_I64, false);
        let (l_2d, _, _) = compile_and_lower_with_opt(&m_2d, OptLevel::Default);
        assert!(
            !l_2d.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::VecBinary { op: VecBinOp::Mla | VecBinOp::Mls, .. })
            )),
            "V128_I64 (2d) must NOT fuse into mla/mls"
        );
    }

    #[test]
    fn small_dense_enum_uses_jump_table_and_sparse_switches_use_chain() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let build_switch = |name: &str, vals: &[u128]| {
            let mut m = Module::new(target);
            let sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::AppleAapcs64);
            let fid = m.define_function(name, sig, Some(FunctionMeta::new(target.features)));
            let f = m.defined_func_mut(fid).unwrap();
            let entry = f.create_block();
            let def_bb = f.create_block();
            let arms: Vec<BlockId> = (0..vals.len()).map(|_| f.create_block()).collect();
            let scrut = f.params[0];
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let cases: Vec<(u128, BlockId)> = vals.iter().copied().zip(arms.iter().copied()).collect();
            fb.switch(scrut, def_bb, cases);
            for (idx, &arm) in arms.iter().enumerate() {
                fb.switch_to_block(arm);
                let v = fb.const_int(TypeId::I64, (idx + 1) as u128);
                fb.ret(&[v]);
            }
            fb.switch_to_block(def_bb);
            let z = fb.const_int(TypeId::I64, 0);
            fb.ret(&[z]);
            m
        };

        // 6-arm dense enum (like serde_json::Value) uses binary SwitchChain at -O2/-O3
        // (avoiding indirect JumpTable dispatch overhead), while keeping JumpTable at -Os/-Oz.
        let m_6 = build_switch("small_enum_6", &[0, 1, 2, 3, 4, 5]);
        for opt in [OptLevel::Default, OptLevel::Aggressive] {
            let (l_speed, _, _) = compile_and_lower_with_opt(&m_6, opt);
            assert!(
                !l_speed
                    .vcode
                    .insts
                    .iter()
                    .any(|vi| matches!(vi.kind, MKind::JumpTable(_))),
                "6-arm dense enum must use SwitchChain (binary search) at {opt:?}"
            );
            assert!(
                l_speed
                    .vcode
                    .insts
                    .iter()
                    .any(|vi| matches!(vi.kind, MKind::SwitchChain(ref sc) if sc.cases.len() == 6)),
                "6-arm dense enum must emit SwitchChain at {opt:?}"
            );
        }
        for opt in [OptLevel::Size, OptLevel::MinSize] {
            let (l_size, _, _) = compile_and_lower_with_opt(&m_6, opt);
            assert!(
                l_size
                    .vcode
                    .insts
                    .iter()
                    .any(|vi| matches!(vi.kind, MKind::JumpTable(ref jt) if jt.targets.len() == 6)),
                "6-arm enum must keep JumpTable at {opt:?}"
            );
        }

        // 4-arm dense enum uses JumpTable at -Os/-Oz.
        let m_4 = build_switch("small_enum_4", &[0, 1, 2, 3]);
        let (l_4_min, _, _) = compile_and_lower_with_opt(&m_4, OptLevel::MinSize);
        assert!(
            l_4_min
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::JumpTable(ref jt) if jt.targets.len() == 4)),
            "4-arm dense enum must emit JumpTable at OptLevel::MinSize"
        );

        // 8-arm dense enum uses JumpTable at -O2/-O3.
        let m_8 = build_switch("dense_8", &[0, 1, 2, 3, 4, 5, 6, 7]);
        for opt in [OptLevel::Default, OptLevel::Aggressive] {
            let (l_8, _, _) = compile_and_lower_with_opt(&m_8, opt);
            assert!(
                l_8.vcode
                    .insts
                    .iter()
                    .any(|vi| matches!(vi.kind, MKind::JumpTable(ref jt) if jt.targets.len() == 8)),
                "8-arm dense enum must emit JumpTable at {opt:?}"
            );
        }

        // 5-arm dense switch (< 8 cases) uses SwitchChain at -O2.
        let m_5_dense = build_switch("dense_5", &[0, 1, 2, 4, 5]);
        let (l_5_dense, _, _) = compile_and_lower_with_opt(&m_5_dense, OptLevel::Default);
        assert!(
            !l_5_dense
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::JumpTable(_))),
            "5-arm dense switch must use SwitchChain at OptLevel::Default"
        );

        // 5-arm sparse switch (span=8, 5*4=20 < 8*3=24) uses SwitchChain at -O2.
        let m_5_sparse = build_switch("sparse_5", &[0, 2, 4, 6, 7]);
        let (l_5_sparse, _, _) = compile_and_lower_with_opt(&m_5_sparse, OptLevel::Default);
        assert!(
            !l_5_sparse
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::JumpTable(_))),
            "5-arm sparse switch must use SwitchChain at OptLevel::Default"
        );

        // Huge sparse switch (span=1001 > 256, 100 cases: 100*3=300 < 1001) uses SwitchChain.
        let sparse_keys: Vec<u128> = (0..100u128).map(|i| i * 10).collect();
        let m_huge_sparse = build_switch("huge_sparse", &sparse_keys);
        let (l_huge_sparse, _, _) = compile_and_lower_with_opt(&m_huge_sparse, OptLevel::Default);
        assert!(
            !l_huge_sparse
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::JumpTable(_))),
            "huge sparse switch (span > 256, cases * 3 < span) must use SwitchChain at -O2"
        );
    }

    #[test]
    fn leaf_loop_hoists_reg_only_const_ten_but_skips_when_loop_calls() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let make_loop_mod = |with_call: bool| {
            let mut m = Module::new(target);
            let ext_fid = if with_call {
                Some(m.declare_extern_func(
                    "loop_tick",
                    Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::AppleAapcs64),
                ))
            } else {
                None
            };
            let sig = Signature::new(
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::AppleAapcs64,
            );
            let fid = m.define_function("parse_acc", sig, Some(FunctionMeta::new(target.features)));
            let f = m.defined_func_mut(fid).unwrap();
            let [entry, loop_bb, exit_bb] = [f.create_block(), f.create_block(), f.create_block()];
            let (n, digit) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let z = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let ten = fb.const_int(TypeId::I64, 10);
            fb.jump(loop_bb);

            fb.switch_to_block(loop_bb);
            let (i_phi, i_val) = fb.phi(TypeId::I64, &[(entry, z)]);
            let (a_phi, a_val) = fb.phi(TypeId::I64, &[(entry, z)]);
            let mul10 = fb.binop(Opcode::Mul, InstFlags::NONE, a_val, ten);
            let madd_next = fb.binop(Opcode::Add, InstFlags::NONE, mul10, digit);
            let a_next = if let Some(ext) = ext_fid {
                fb.call(ext, &[madd_next], TypeId::I64, None, None).unwrap()
            } else {
                madd_next
            };
            let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i_val, one);
            fb.add_phi_incoming(i_phi, loop_bb, i_next);
            fb.add_phi_incoming(a_phi, loop_bb, a_next);
            let cond = fb.icmp(ICmpPred::Slt, i_next, n);
            fb.branch(cond, loop_bb, exit_bb);

            fb.switch_to_block(exit_bb);
            fb.ret(&[a_next]);
            m
        };

        let m_leaf = make_loop_mod(false);
        let (l_leaf, _, _) = compile_and_lower_with_opt(&m_leaf, OptLevel::Default);
        let entry_b0 = &l_leaf.vcode.blocks[0];
        let hoisted_in_entry = (entry_b0.start..entry_b0.end)
            .any(|idx| matches!(l_leaf.vcode.insts[idx as usize].kind, MKind::Const { bits: 10 }));
        assert!(hoisted_in_entry, "expected #10 hoisted into entry preheader for leaf madd loop");

        let m_call = make_loop_mod(true);
        let (l_call, _, _) = compile_and_lower_with_opt(&m_call, OptLevel::Default);
        let call_b0 = &l_call.vcode.blocks[0];
        let hoisted_with_call = (call_b0.start..call_b0.end)
            .any(|idx| matches!(l_call.vcode.insts[idx as usize].kind, MKind::Const { bits: 10 }));
        assert!(
            !hoisted_with_call,
            "must NOT hoist 1-inst constant #10 when the loop contains a call"
        );
    }

    #[test]
    fn loop_hoists_shift_multi_inst_constant_and_skips_small_shift_amt() {
        const MASK: u64 = 0x0001_0004_0000_0001;
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::AppleAapcs64,
        );
        let fid = m.define_function("hoist_shift_mask", sig, Some(FunctionMeta::new(target.features)));
        {
            let f = m.defined_func_mut(fid).unwrap();
            let [entry, loop_bb, exit_bb] = [f.create_block(), f.create_block(), f.create_block()];
            let (n, sh_base) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let z = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let mask = fb.const_int(TypeId::I64, u128::from(MASK));
            fb.jump(loop_bb);

            fb.switch_to_block(loop_bb);
            let (i_phi, i_val) = fb.phi(TypeId::I64, &[(entry, z)]);
            let (acc_phi, acc_val) = fb.phi(TypeId::I64, &[(entry, z)]);
            let sh = fb.binop(Opcode::Add, InstFlags::NONE, sh_base, i_val);
            let bit = fb.binop(Opcode::LShr, InstFlags::NONE, mask, sh);
            let shifted_acc = fb.binop(Opcode::LShr, InstFlags::NONE, acc_val, one);
            let acc_next = fb.binop(Opcode::Or, InstFlags::NONE, shifted_acc, bit);
            let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i_val, one);
            fb.add_phi_incoming(i_phi, loop_bb, i_next);
            fb.add_phi_incoming(acc_phi, loop_bb, acc_next);
            let cond = fb.icmp(ICmpPred::Slt, i_next, n);
            fb.branch(cond, loop_bb, exit_bb);

            fb.switch_to_block(exit_bb);
            fb.ret(&[acc_next]);
        }

        let (lowered, _, _) = compile_and_lower_with_opt(&m, OptLevel::Default);
        let pre_has_mask = lowered.vcode.blocks.iter().any(|blk| {
            blk.loop_depth == 0
                && lowered.vcode.insts[blk.start as usize..blk.end as usize]
                    .iter()
                    .any(|vi| matches!(vi.kind, MKind::Const { bits } if bits == MASK))
        });
        let loop_has_mask = lowered.vcode.blocks.iter().any(|blk| {
            blk.loop_depth > 0
                && lowered.vcode.insts[blk.start as usize..blk.end as usize]
                    .iter()
                    .any(|vi| matches!(vi.kind, MKind::Const { bits } if bits == MASK))
        });
        assert!(pre_has_mask, "expected shift LHS mask {MASK:#x} hoisted to preheader");
        assert!(!loop_has_mask, "shift LHS mask {MASK:#x} must not remain inside loop body");

        let pre_has_one = lowered.vcode.blocks.iter().any(|blk| {
            blk.loop_depth == 0
                && lowered.vcode.insts[blk.start as usize..blk.end as usize]
                    .iter()
                    .any(|vi| matches!(vi.kind, MKind::Const { bits: 1 }))
        });
        assert!(!pre_has_one, "small immediate shift count #1 must not be hoisted");
    }

    #[test]
    fn addsub_zero_cmp_upgrades_to_adds_subs_for_eq_ne_only() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let lower_branch_case = |name: &str, ty: TypeId, op: Opcode, pred: ICmpPred| {
            let mut m = Module::new(target);
            let sig = Signature::new(vec![ty, ty], vec![ty], CallingConv::Aapcs64);
            let fid = m.define_function(name, sig, Some(FunctionMeta::new(target.features)));
            {
                let f = m.defined_func_mut(fid).unwrap();
                let [entry, t_bb, f_bb] = [f.create_block(), f.create_block(), f.create_block()];
                let (a, b) = (f.params[0], f.params[1]);
                let mut fb = FunctionBuilder::new(f);
                fb.switch_to_block(entry);
                let v = fb.binop(op, InstFlags::NONE, a, b);
                let z = fb.const_int(ty, 0);
                let c = fb.icmp(pred, v, z);
                fb.branch(c, t_bb, f_bb);
                fb.switch_to_block(t_bb);
                fb.ret(&[v]);
                fb.switch_to_block(f_bb);
                fb.ret(&[z]);
            }
            compile_and_lower(&m).0
        };

        // Positive: i64 sub + icmp.eq 0 + branch -> subs + b.eq (no cbz).
        let l_sub_eq = lower_branch_case("sub64_eq_z", TypeId::I64, Opcode::Sub, ICmpPred::Eq);
        assert!(
            l_sub_eq.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::AddSubShifted {
                    op: AddSubOp::Subs,
                    size: Size::X,
                    rd,
                    ..
                }) if !rd.is_zr()
            )),
            "expected i64 sub before eq 0 branch to upgrade to subs"
        );
        assert!(
            l_sub_eq.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::BrFlags { cond: Cond::Eq, .. }
            )),
            "expected BrFlags(Eq) after upgraded subs"
        );
        assert!(
            !l_sub_eq
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::BrZero { .. })),
            "upgraded subs branch must not emit BrZero"
        );

        // Positive: i32 add + icmp.ne 0 + branch -> adds + b.ne.
        let l_add_ne = lower_branch_case("add32_ne_z", TypeId::I32, Opcode::Add, ICmpPred::Ne);
        assert!(
            l_add_ne.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::AddSubShifted {
                    op: AddSubOp::Adds,
                    size: Size::W,
                    rd,
                    ..
                }) if !rd.is_zr()
            )),
            "expected i32 add before ne 0 branch to upgrade to adds"
        );
        assert!(
            l_add_ne.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::BrFlags { cond: Cond::Ne, .. }
            )),
            "expected BrFlags(Ne) after upgraded adds"
        );

        // Positive: non-branch icmp_flags path (`sub; icmp.eq 0; ret i1`).
        let (l_icmp, _) = lower_single_block(
            "sub64_eq_z_cset",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I1],
            |fb, ps| {
                let v = fb.binop(Opcode::Sub, InstFlags::NONE, ps[0], ps[1]);
                let z = fb.const_int(TypeId::I64, 0);
                let c = fb.icmp(ICmpPred::Eq, v, z);
                fb.ret(&[c]);
            },
        );
        assert!(
            l_icmp.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::AddSubShifted {
                    op: AddSubOp::Subs,
                    size: Size::X,
                    rd,
                    ..
                }) if !rd.is_zr()
            )),
            "expected icmp_flags eq 0 to upgrade preceding sub to subs"
        );
        assert!(
            !l_icmp.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::AddSubImm {
                    op: AddSubOp::Subs,
                    rd,
                    imm12: 0,
                    ..
                }) if rd.is_zr()
            )),
            "upgraded subs must eliminate redundant cmp #0"
        );

        // Negative: Slt must NOT upgrade sub to subs (N^V differs from (a - b) <s 0 on overflow).
        let l_sub_slt = lower_branch_case("sub64_slt_z", TypeId::I64, Opcode::Sub, ICmpPred::Slt);
        assert!(
            !l_sub_slt.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::AddSubShifted {
                    op: AddSubOp::Subs | AddSubOp::Adds,
                    rd,
                    ..
                }) if !rd.is_zr()
            )),
            "sub before icmp.slt 0 must NOT upgrade to subs"
        );

        // Negative: narrow i8 must NOT upgrade (upper bits of W register may be dirty).
        let l_i8_eq = lower_branch_case("sub8_eq_z", TypeId::I8, Opcode::Sub, ICmpPred::Eq);
        assert!(
            !l_i8_eq.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(
                    A64Inst::AddSubShifted {
                        op: AddSubOp::Subs | AddSubOp::Adds,
                        rd,
                        ..
                    } | A64Inst::AddSubImm {
                        op: AddSubOp::Subs | AddSubOp::Adds,
                        rd,
                        ..
                    }
                ) if !rd.is_zr()
            )),
            "narrow i8 sub before eq 0 must NOT upgrade to subs"
        );
    }

    #[test]
    fn hoisted_imms_rejects_single_arm_cost4_in_branching_entry_and_hoists_two_arms() {
        const MAGIC: u64 = 0x346d_c5d6_3886_594b;
        assert_eq!(
            crate::enc::materialize_imm64(Gpr::new(9), MAGIC, Size::X).len(),
            4
        );
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let entry_consts = |m: &Module| -> Vec<u64> {
            let (lowered, _) = compile_and_lower(m);
            let b0 = &lowered.vcode.blocks[0];
            lowered.vcode.insts[b0.start as usize..b0.end as usize]
                .iter()
                .filter_map(|vi| match vi.kind {
                    MKind::Const { bits } => Some(bits),
                    _ => None,
                })
                .collect()
        };

        // Negative 1: `cost == 4` constant used in only ONE arm (a loop header whose dominator
        // walks up to branching entry block 0) must NOT be hoisted into entry block 0.
        let mut m_one_loop_arm = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Aapcs64,
        );
        let fid = m_one_loop_arm.define_function(
            "single_arm_loop_cost4",
            sig.clone(),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m_one_loop_arm.defined_func_mut(fid).unwrap();
            let [entry, other_arm, loop_hdr, exit] = [
                f.create_block(),
                f.create_block(),
                f.create_block(),
                f.create_block(),
            ];
            let (n, x) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);

            fb.switch_to_block(entry);
            let z = fb.const_int(TypeId::I64, 0);
            let cond = fb.icmp(ICmpPred::Eq, n, z);
            fb.branch(cond, other_arm, loop_hdr);

            fb.switch_to_block(other_arm);
            fb.ret(&[x]);

            fb.switch_to_block(loop_hdr);
            let (p_i, i) = fb.phi(TypeId::I64, &[(entry, n)]);
            let (p_acc, acc) = fb.phi(TypeId::I64, &[(entry, x)]);
            let cm = fb.const_int(TypeId::I64, u128::from(MAGIC));
            let acc_next = fb.binop(Opcode::Mul, InstFlags::NONE, acc, cm);
            let c1 = fb.const_int(TypeId::I64, 1);
            let i_next = fb.sub(i, c1);
            let again = fb.icmp(ICmpPred::Ne, i_next, z);
            fb.add_phi_incoming(p_i, loop_hdr, i_next);
            fb.add_phi_incoming(p_acc, loop_hdr, acc_next);
            fb.branch(again, loop_hdr, exit);

            fb.switch_to_block(exit);
            fb.ret(&[acc_next]);
        }
        assert!(
            !entry_consts(&m_one_loop_arm).contains(&MAGIC),
            "cost-4 constant used in only one arm of branching entry must not hoist to bb0"
        );

        // Negative 2: `cost == 4` constant used in only ONE non-loop arm must NOT hoist to bb0.
        let mut m_one_nonloop_arm = Module::new(target);
        let fid = m_one_nonloop_arm.define_function(
            "single_arm_nonloop_cost4",
            sig.clone(),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m_one_nonloop_arm.defined_func_mut(fid).unwrap();
            let [entry, arm_a, arm_b] = [f.create_block(), f.create_block(), f.create_block()];
            let (n, x) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);

            fb.switch_to_block(entry);
            let z = fb.const_int(TypeId::I64, 0);
            let cond = fb.icmp(ICmpPred::Eq, n, z);
            fb.branch(cond, arm_a, arm_b);

            fb.switch_to_block(arm_a);
            let cm = fb.const_int(TypeId::I64, u128::from(MAGIC));
            let r = fb.binop(Opcode::Mul, InstFlags::NONE, x, cm);
            fb.ret(&[r]);

            fb.switch_to_block(arm_b);
            fb.ret(&[x]);
        }
        assert!(
            !entry_consts(&m_one_nonloop_arm).contains(&MAGIC),
            "cost-4 constant used in only one non-loop arm must not hoist to bb0"
        );

        // Positive 1: `cost == 4` constant used in loops in BOTH arms of branching entry IS hoisted to bb0.
        let mut m_two_arms = Module::new(target);
        let fid = m_two_arms.define_function(
            "two_arm_loop_cost4",
            sig.clone(),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m_two_arms.defined_func_mut(fid).unwrap();
            let [entry, arm_a, arm_b, exit_a, exit_b] = [
                f.create_block(),
                f.create_block(),
                f.create_block(),
                f.create_block(),
                f.create_block(),
            ];
            let (n, x) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);

            fb.switch_to_block(entry);
            let z = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let cond = fb.icmp(ICmpPred::Eq, n, z);
            fb.branch(cond, arm_a, arm_b);

            for (hdr, exit, is_mul) in [(arm_a, exit_a, true), (arm_b, exit_b, false)] {
                fb.switch_to_block(hdr);
                let (p_i, i) = fb.phi(TypeId::I64, &[(entry, n)]);
                let (p_acc, acc) = fb.phi(TypeId::I64, &[(entry, x)]);
                let cm = fb.const_int(TypeId::I64, u128::from(MAGIC));
                let acc_next = if is_mul {
                    fb.binop(Opcode::Mul, InstFlags::NONE, acc, cm)
                } else {
                    fb.binop(Opcode::Add, InstFlags::NONE, acc, cm)
                };
                let i_next = fb.sub(i, c1);
                let again = fb.icmp(ICmpPred::Ne, i_next, z);
                fb.add_phi_incoming(p_i, hdr, i_next);
                fb.add_phi_incoming(p_acc, hdr, acc_next);
                fb.branch(again, hdr, exit);

                fb.switch_to_block(exit);
                fb.ret(&[acc_next]);
            }
        }
        assert!(
            entry_consts(&m_two_arms).contains(&MAGIC),
            "cost-4 constant used in loops in both arms of branching entry must hoist to bb0"
        );

        // Positive 2: `cost == 4` constant used in a loop with a non-branching entry IS hoisted to bb0.
        let mut m_single_entry = Module::new(target);
        let fid = m_single_entry.define_function(
            "single_succ_entry_loop_cost4",
            sig,
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m_single_entry.defined_func_mut(fid).unwrap();
            let [entry, hdr, exit] = [f.create_block(), f.create_block(), f.create_block()];
            let (n, x) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);

            fb.switch_to_block(entry);
            let z = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (p_i, i) = fb.phi(TypeId::I64, &[(entry, n)]);
            let (p_acc, acc) = fb.phi(TypeId::I64, &[(entry, x)]);
            let cm = fb.const_int(TypeId::I64, u128::from(MAGIC));
            let acc_next = fb.binop(Opcode::Mul, InstFlags::NONE, acc, cm);
            let i_next = fb.sub(i, c1);
            let again = fb.icmp(ICmpPred::Ne, i_next, z);
            fb.add_phi_incoming(p_i, hdr, i_next);
            fb.add_phi_incoming(p_acc, hdr, acc_next);
            fb.branch(again, hdr, exit);

            fb.switch_to_block(exit);
            fb.ret(&[acc_next]);
        }
        assert!(
            entry_consts(&m_single_entry).contains(&MAGIC),
            "cost-4 constant used in a loop dominated by a non-branching entry must hoist to bb0"
        );

        // Positive 3: `cost == 4` constant in a post-diamond merge loop (`if cond { a } else { b } -> loop`,
        // where `arms_with_use == 0` because both arms converge on the loop) MUST still hoist to bb0.
        let mut m_diamond = Module::new(target);
        let fid = m_diamond.define_function(
            "diamond_before_loop_cost4",
            Signature::new(
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Aapcs64,
            ),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m_diamond.defined_func_mut(fid).unwrap();
            let [entry, then_bb, else_bb, hdr, exit] = [
                f.create_block(),
                f.create_block(),
                f.create_block(),
                f.create_block(),
                f.create_block(),
            ];
            let (n, x) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);

            fb.switch_to_block(entry);
            let z = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let cond = fb.icmp(ICmpPred::Eq, n, z);
            fb.branch(cond, then_bb, else_bb);

            fb.switch_to_block(then_bb);
            let x1 = fb.add(x, c1);
            fb.jump(hdr);

            fb.switch_to_block(else_bb);
            let x2 = fb.sub(x, c1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (p_i, i) = fb.phi(TypeId::I64, &[(then_bb, n), (else_bb, n)]);
            let (p_acc, acc) = fb.phi(TypeId::I64, &[(then_bb, x1), (else_bb, x2)]);
            let cm = fb.const_int(TypeId::I64, u128::from(MAGIC));
            let acc_next = fb.binop(Opcode::Mul, InstFlags::NONE, acc, cm);
            let i_next = fb.sub(i, c1);
            let again = fb.icmp(ICmpPred::Ne, i_next, z);
            fb.add_phi_incoming(p_i, hdr, i_next);
            fb.add_phi_incoming(p_acc, hdr, acc_next);
            fb.branch(again, hdr, exit);

            fb.switch_to_block(exit);
            fb.ret(&[acc_next]);
        }
        assert!(
            entry_consts(&m_diamond).contains(&MAGIC),
            "cost-4 constant in post-diamond merge loop (arms_with_use == 0) must hoist to bb0"
        );
    }

    #[test]
    fn live_flags_reuses_multi_use_icmp_across_selects_and_branch() {
        let is_cmp = |vi: &crate::vcode::VInst| {
            matches!(
                vi.kind,
                MKind::Real(
                    A64Inst::AddSubShifted {
                        op: AddSubOp::Subs,
                        rd,
                        ..
                    } | A64Inst::AddSubImm {
                        op: AddSubOp::Subs,
                        rd,
                        ..
                    }
                ) if rd.is_zr()
            )
        };
        let is_csel = |vi: &crate::vcode::VInst| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::CondSelect {
                    op: CondSelOp::Csel,
                    ..
                })
            )
        };
        let is_cset = |vi: &crate::vcode::VInst| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::CondSelect {
                    op: CondSelOp::Csinc,
                    rn,
                    rm,
                    ..
                }) if rn.is_zr() && rm.is_zr()
            )
        };
        let is_tst_imm = |vi: &crate::vcode::VInst| {
            matches!(
                vi.kind,
                MKind::Real(A64Inst::LogicalImm {
                    op: LogicImmOp::Ands,
                    rd,
                    ..
                }) if rd.is_zr()
            )
        };

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

        // Positive (`slice::Iter::next` shape): 1 cmp, 2 csel, 1 b.eq, 0 cset, 0 tst.
        let mut m_pos = Module::new(target);
        let sig_pos = Signature::new(
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64, TypeId::I64],
            CallingConv::Aapcs64,
        );
        let fid = m_pos.define_function(
            "slice_iter_next_shape",
            sig_pos,
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m_pos.defined_func_mut(fid).unwrap();
            let [entry, exit_bb, body_bb] = [f.create_block(), f.create_block(), f.create_block()];
            let (ptr, end) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let eq = fb.icmp(ICmpPred::Eq, ptr, end);
            let k32 = fb.const_int(TypeId::I64, 32);
            let next = fb.add(ptr, k32);
            let s1 = fb.select(eq, ptr, next);
            let z = fb.const_int(TypeId::I64, 0);
            let s2 = fb.select(eq, z, ptr);
            fb.branch(eq, exit_bb, body_bb);
            fb.switch_to_block(exit_bb);
            fb.ret(&[s1, s2]);
            fb.switch_to_block(body_bb);
            let sum = fb.add(s1, s2);
            fb.ret(&[sum, s2]);
        }
        let (l_pos, _) = compile_and_lower(&m_pos);
        let cmp_n = l_pos.vcode.insts.iter().filter(|vi| is_cmp(vi)).count();
        let csel_n = l_pos.vcode.insts.iter().filter(|vi| is_csel(vi)).count();
        let cset_n = l_pos.vcode.insts.iter().filter(|vi| is_cset(vi)).count();
        let tst_n = l_pos.vcode.insts.iter().filter(|vi| is_tst_imm(vi)).count();
        let br_eq_n = l_pos
            .vcode
            .insts
            .iter()
            .filter(|vi| matches!(vi.kind, MKind::BrFlags { cond: Cond::Eq, .. }))
            .count();
        assert_eq!(cmp_n, 1, "expected 1 cmp, got {cmp_n}");
        assert_eq!(csel_n, 2, "expected 2 csel, got {csel_n}");
        assert_eq!(br_eq_n, 1, "expected 1 BrFlags(Eq), got {br_eq_n}");
        assert_eq!(cset_n, 0, "expected dead cset to be eliminated, got {cset_n}");
        assert_eq!(tst_n, 0, "expected 0 tst, got {tst_n}");

        // Negative 1: intervening `Call` clobbers NZCV so second `Select` falls back to `tst`
        // and `cset` stays live.
        let mut m_call = Module::new(target);
        let ext = m_call.declare_extern_func(
            "clobber_flags",
            Signature::new(vec![], vec![], CallingConv::Aapcs64),
        );
        let fid = m_call.define_function(
            "live_flags_call_clobber",
            Signature::new(
                vec![TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Aapcs64,
            ),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m_call.defined_func_mut(fid).unwrap();
            let entry = f.create_block();
            let (a, b) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let eq = fb.icmp(ICmpPred::Eq, a, b);
            let s1 = fb.select(eq, a, b);
            fb.call(ext, &[], TypeId::VOID, None, None);
            let s2 = fb.select(eq, b, a);
            let out = fb.add(s1, s2);
            fb.ret(&[out]);
        }
        let (l_call, _) = compile_and_lower(&m_call);
        assert_eq!(
            l_call.vcode.insts.iter().filter(|vi| is_tst_imm(vi)).count(),
            1,
            "second select after call must fall back to tst"
        );
        assert_eq!(
            l_call.vcode.insts.iter().filter(|vi| is_cset(vi)).count(),
            1,
            "cset must stay live when second select after call falls back to tst"
        );

        // Negative 2: intervening `ICmp` clobbers NZCV so second `Select` falls back to `tst`
        // and `eq`'s `cset` stays live.
        let mut m_icmp = Module::new(target);
        let fid = m_icmp.define_function(
            "live_flags_icmp_clobber",
            Signature::new(
                vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Aapcs64,
            ),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m_icmp.defined_func_mut(fid).unwrap();
            let entry = f.create_block();
            let (a, b, c, d) = (f.params[0], f.params[1], f.params[2], f.params[3]);
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let eq = fb.icmp(ICmpPred::Eq, a, b);
            let s1 = fb.select(eq, a, b);
            let lt = fb.icmp(ICmpPred::Slt, c, d);
            let lt_i64 = fb.cast(Opcode::ZExt, lt, TypeId::I64);
            let s2 = fb.select(eq, b, a);
            let sum = fb.add(s1, s2);
            let out = fb.add(sum, lt_i64);
            fb.ret(&[out]);
        }
        let (l_icmp, _) = compile_and_lower(&m_icmp);
        assert_eq!(
            l_icmp.vcode.insts.iter().filter(|vi| is_tst_imm(vi)).count(),
            1,
            "second select after intervening icmp must fall back to tst"
        );
        assert!(
            l_icmp.vcode.insts.iter().any(|vi| matches!(
                vi.kind,
                MKind::Real(A64Inst::CondSelect {
                    op: CondSelOp::Csinc,
                    rn,
                    rm,
                    cond: Cond::Ne,
                    ..
                }) if rn.is_zr() && rm.is_zr()
            )),
            "eq cset (csinc zr, zr, ne) must stay live after intervening icmp"
        );
    }

    #[test]
    fn cross_block_shrn_movemask_fast_path_and_negatives() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let is_shrn_8b_4 = |w: u32| (w & 0xFFFF_FC00) == 0x0F0C_8400;
        let is_fmov_x_d = |w: u32| (w & 0xFFFF_FC00) == 0x9E66_0000;
        let is_cbz_cbnz_x = |w: u32| (w & 0xFE00_0000) == 0xB400_0000;
        let is_lsr_x_2 = |w: u32| (w & 0xFFFF_FC00) == 0xD342_FC00;
        let is_addp_16b = |w: u32| (w & 0xFFE0_FC00) == 0x4E20_BC00;
        let is_ldr_q_lit = |w: u32| (w & 0xFF00_0000) == 0x9C00_0000;
        let is_cmp_x_zero = |w: u32| (w & 0xFFFF_FC1F) == 0xF100_001F;
        let is_csel_x_eq = |w: u32| (w & 0xFFE0_FC00) == 0x9A80_0000;
        let is_movz_imm =
            |w: u32, imm: u32| (w & 0x7FE0_0000) == 0x5280_0000 && ((w >> 5) & 0xffff) == imm;
        let is_umov_w_h = |w: u32| (w & 0xFFE0_FC00) == 0x0E00_3C00;
        let is_and_w_ffff = |w: u32| (w & 0xFFFF_FC00) == 0x1200_3C00;

        // 1. Cross-block `VecMovemask -> i16` used by `ICmp(Ne, m, 0)` in loop block AND
        //    `Ctz(ZExt(m, wide))` in hit block (`i64`, `i32`, and direct `i16`).
        for (name, ctz_ty) in [
            ("shrn_xblk_i64", TypeId::I64),
            ("shrn_xblk_i32", TypeId::I32),
            ("shrn_xblk_i16", TypeId::I16),
        ] {
            let mut m = Module::new(target);
            let fid = m.define_function(
                name,
                Signature::new(
                    vec![TypeId::V128_I8, TypeId::V128_I8],
                    vec![ctz_ty],
                    CallingConv::Aapcs64,
                ),
                Some(FunctionMeta::new(target.features)),
            );
            {
                let f = m.defined_func_mut(fid).unwrap();
                let [entry, hit, miss] = [f.create_block(), f.create_block(), f.create_block()];
                let (v0, v1) = (f.params[0], f.params[1]);
                let mut fb = FunctionBuilder::new(f);
                fb.switch_to_block(entry);
                let cmp = fb.icmp(ICmpPred::Eq, v0, v1);
                let mm = fb.vec_movemask(cmp, TypeId::I16);
                let zero = fb.const_int(TypeId::I16, 0);
                let nz = fb.icmp(ICmpPred::Ne, mm, zero);
                fb.branch(nz, hit, miss);

                fb.switch_to_block(hit);
                let ctz_arg = if ctz_ty == TypeId::I16 {
                    mm
                } else {
                    fb.cast(Opcode::ZExt, mm, ctz_ty)
                };
                let idx = fb.unop(Opcode::Ctz, InstFlags::NONE, ctz_arg);
                fb.ret(&[idx]);

                fb.switch_to_block(miss);
                let sentinel = fb.const_int(ctz_ty, 99);
                fb.ret(&[sentinel]);
            }
            let (lowered, ws) = compile_and_lower(&m);
            assert!(ws.iter().any(|&w| is_shrn_8b_4(w)), "{name}: missing shrn.8b #4: {ws:#x?}");
            assert!(ws.iter().any(|&w| is_fmov_x_d(w)), "{name}: missing fmov x, d: {ws:#x?}");
            assert!(ws.iter().any(|&w| is_cbz_cbnz_x(w)), "{name}: missing 64-bit cbz/cbnz: {ws:#x?}");
            assert!(ws.iter().any(|&w| is_lsr_x_2(w)), "{name}: missing lsr x, #2: {ws:#x?}");
            assert!(!ws.iter().any(|&w| is_addp_16b(w)), "{name}: unexpected addp.16b: {ws:#x?}");
            assert!(!ws.iter().any(|&w| is_ldr_q_lit(w)), "{name}: unexpected const-pool ldr q: {ws:#x?}");
            assert!(
                lowered.vcode.insts.iter().any(|vi| matches!(
                    vi.kind,
                    MKind::BrZero {
                        size: Size::X,
                        nonzero: true,
                        ..
                    }
                )),
                "{name}: expected 64-bit BrZero(Size::X) for shared shrn movemask"
            );
            if ctz_ty == TypeId::I64 {
                assert!(ws.iter().any(|&w| is_cmp_x_zero(w)), "{name}: missing cmp x, #0 fixup");
                assert!(ws.iter().any(|&w| is_csel_x_eq(w)), "{name}: missing csel eq fixup");
                assert!(ws.iter().any(|&w| is_movz_imm(w, 64)), "{name}: missing #64 fixup");
            } else if ctz_ty == TypeId::I32 {
                assert!(ws.iter().any(|&w| is_cmp_x_zero(w)), "{name}: missing cmp x, #0 fixup");
                assert!(ws.iter().any(|&w| is_csel_x_eq(w)), "{name}: missing csel eq fixup");
                assert!(ws.iter().any(|&w| is_movz_imm(w, 32)), "{name}: missing #32 fixup");
            } else {
                assert!(
                    !ws.iter().any(|&w| is_csel_x_eq(w)),
                    "{name}: i16 shrn ctz should not emit zero-mask csel fixup: {ws:#x?}"
                );
            }
        }

        // 2. Non-branch `ICmp(Ne, mm, 0)` (used by `Select` + `Ctz`) must compare 64-bit `x`.
        {
            let mut m = Module::new(target);
            let fid = m.define_function(
                "shrn_icmp_non_branch",
                Signature::new(
                    vec![TypeId::V128_I8, TypeId::V128_I8],
                    vec![TypeId::I64],
                    CallingConv::Aapcs64,
                ),
                Some(FunctionMeta::new(target.features)),
            );
            {
                let f = m.defined_func_mut(fid).unwrap();
                let entry = f.create_block();
                let (v0, v1) = (f.params[0], f.params[1]);
                let mut fb = FunctionBuilder::new(f);
                fb.switch_to_block(entry);
                let cmp = fb.icmp(ICmpPred::Eq, v0, v1);
                let mm = fb.vec_movemask(cmp, TypeId::I16);
                let zero = fb.const_int(TypeId::I16, 0);
                let nz = fb.icmp(ICmpPred::Ne, mm, zero);
                let mm64 = fb.cast(Opcode::ZExt, mm, TypeId::I64);
                let idx = fb.unop(Opcode::Ctz, InstFlags::NONE, mm64);
                let neg1 = fb.const_int(TypeId::I64, u128::from(u64::MAX));
                let out = fb.select(nz, idx, neg1);
                fb.ret(&[out]);
            }
            let (_, ws) = compile_and_lower(&m);
            assert!(ws.iter().any(|&w| is_shrn_8b_4(w)), "non-branch shrn missing shrn.8b: {ws:#x?}");
            assert!(ws.iter().any(|&w| is_cmp_x_zero(w)), "non-branch shrn must emit cmp x, #0: {ws:#x?}");
            assert!(
                !ws.iter().any(|&w| (w & 0xFFFF_FC1F) == 0x7100_001F),
                "non-branch shrn must not emit 32-bit cmp w, #0: {ws:#x?}"
            );
            assert!(!ws.iter().any(|&w| is_addp_16b(w)), "unexpected addp.16b: {ws:#x?}");
        }

        // 3. Negatives: `Popcnt`, `And`, and `Return` must keep exact 16-bit movemask.
        //    Also verify direct `Return(mm: i16)` elides redundant `and w, w, #0xffff` after `umov.h`.
        for mode in 0..3 {
            let mut m = Module::new(target);
            let fid = m.define_function(
                format!("exact_mm_neg_{mode}"),
                Signature::new(
                    vec![TypeId::V128_I8, TypeId::V128_I8],
                    vec![TypeId::I16],
                    CallingConv::Aapcs64,
                ),
                Some(FunctionMeta::new(target.features)),
            );
            {
                let f = m.defined_func_mut(fid).unwrap();
                let entry = f.create_block();
                let (v0, v1) = (f.params[0], f.params[1]);
                let mut fb = FunctionBuilder::new(f);
                fb.switch_to_block(entry);
                let cmp = fb.icmp(ICmpPred::Eq, v0, v1);
                let mm = fb.vec_movemask(cmp, TypeId::I16);
                let out = match mode {
                    0 => fb.unop(Opcode::Popcnt, InstFlags::NONE, mm),
                    1 => {
                        let mask = fb.const_int(TypeId::I16, 0x0f0f);
                        fb.binop(Opcode::And, InstFlags::NONE, mm, mask)
                    }
                    _ => mm,
                };
                fb.ret(&[out]);
            }
            let (_, ws) = compile_and_lower(&m);
            assert!(ws.iter().any(|&w| is_addp_16b(w)), "mode {mode}: expected exact addp.16b: {ws:#x?}");
            assert!(!ws.iter().any(|&w| is_shrn_8b_4(w)), "mode {mode}: must not use shrn.8b: {ws:#x?}");
            if mode == 2 {
                assert!(ws.iter().any(|&w| is_umov_w_h(w)), "expected umov.h in exact v16i8 movemask: {ws:#x?}");
                assert!(
                    !ws.iter().any(|&w| is_and_w_ffff(w)),
                    "redundant `and w, w, #0xffff` after umov.h must be elided: {ws:#x?}"
                );
            }
        }
    }

    #[test]
    fn memcpy_32_lowers_to_neon_q_ldp_stp() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let fid = m.define_function(
            "copy32",
            Signature::new(vec![TypeId::PTR, TypeId::PTR], vec![], CallingConv::Aapcs64),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let entry = f.create_block();
            let (dst, src) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let len = fb.const_int(TypeId::I64, 32);
            fb.memcpy(dst, src, len, 1, false);
            fb.ret(&[]);
        }
        let (lowered, ws) = compile_and_lower(&m);
        let q_loads = lowered
            .vcode
            .insts
            .iter()
            .filter(|vi| {
                matches!(
                    vi.kind,
                    MKind::Mem {
                        load: true,
                        op: crate::vcode::MemOp::Fp(crate::enc::FpMemSize::Q),
                        ..
                    }
                )
            })
            .count();
        let q_stores = lowered
            .vcode
            .insts
            .iter()
            .filter(|vi| {
                matches!(
                    vi.kind,
                    MKind::Mem {
                        load: false,
                        op: crate::vcode::MemOp::Fp(crate::enc::FpMemSize::Q),
                        ..
                    }
                )
            })
            .count();
        assert_eq!(q_loads, 2, "expected 2 Q loads for 32-byte memcpy");
        assert_eq!(q_stores, 2, "expected 2 Q stores for 32-byte memcpy");
        assert!(
            !lowered
                .vcode
                .insts
                .iter()
                .any(|vi| matches!(vi.kind, MKind::InlineCopy { .. })),
            "32-byte non-volatile memcpy should not emit scalar GPR InlineCopy"
        );
        assert!(
            ws.iter().any(|&w| (w & 0xFFC0_0000) == 0xAD40_0000),
            "expected paired `ldp q, q` in emitted 32-byte memcpy: {ws:#x?}"
        );
        assert!(
            ws.iter().any(|&w| (w & 0xFFC0_0000) == 0xAD00_0000),
            "expected paired `stp q, q` in emitted 32-byte memcpy: {ws:#x?}"
        );
    }

    #[test]
    fn brbit0_unwraps_trunc_i1_and_and_one_without_redundant_mask() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();

        // 1. Direct `Branch(Trunc(x, i1))` skips `and wR, wS, #1`.
        let mut m1 = Module::new(target);
        let fid1 = m1.define_function(
            "br_trunc_i1",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m1.defined_func_mut(fid1).unwrap();
            let [entry, t, e] = [f.create_block(), f.create_block(), f.create_block()];
            let x = f.params[0];
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let b = fb.cast(Opcode::Trunc, x, TypeId::I1);
            fb.branch(b, t, e);
            fb.switch_to_block(t);
            let c1 = fb.const_int(TypeId::I64, 10);
            fb.ret(&[c1]);
            fb.switch_to_block(e);
            let c2 = fb.const_int(TypeId::I64, 20);
            fb.ret(&[c2]);
        }
        let (_, ws1) = compile_and_lower(&m1);
        assert!(
            !ws1.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1200_0000),
            "expected no `and w, w, #1` before tbz/tbnz for Trunc(x, i1): {ws1:#x?}"
        );
        assert!(
            ws1.iter().any(|&w| (w & 0x7E00_0000) == 0x3600_0000),
            "expected tbz/tbnz bit-0 branch: {ws1:#x?}"
        );

        // 2. Direct `Branch(And(x, 1))` skips `and wR, wS, #1`.
        let mut m2 = Module::new(target);
        let fid2 = m2.define_function(
            "br_and_one",
            Signature::new(vec![TypeId::I32], vec![TypeId::I64], CallingConv::Aapcs64),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m2.defined_func_mut(fid2).unwrap();
            let [entry, t, e] = [f.create_block(), f.create_block(), f.create_block()];
            let x = f.params[0];
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let one = fb.const_int(TypeId::I32, 1);
            let masked = fb.binop(Opcode::And, InstFlags::NONE, x, one);
            let b = fb.cast(Opcode::Trunc, masked, TypeId::I1);
            fb.branch(b, t, e);
            fb.switch_to_block(t);
            let c1 = fb.const_int(TypeId::I64, 1);
            fb.ret(&[c1]);
            fb.switch_to_block(e);
            let c2 = fb.const_int(TypeId::I64, 2);
            fb.ret(&[c2]);
        }
        let (_, ws2) = compile_and_lower(&m2);
        assert!(
            !ws2.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1200_0000),
            "expected no `and w, w, #1` before tbz/tbnz for And(x, 1): {ws2:#x?}"
        );
        assert!(
            ws2.iter().any(|&w| (w & 0x7E00_0000) == 0x3600_0000),
            "expected tbz/tbnz bit-0 branch: {ws2:#x?}"
        );

        // 3. `ICmp(Eq, Trunc(x, i1), 0)` also branches directly on bit 0 of `x`.
        let mut m3 = Module::new(target);
        let fid3 = m3.define_function(
            "br_icmp_trunc_i1",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m3.defined_func_mut(fid3).unwrap();
            let [entry, t, e] = [f.create_block(), f.create_block(), f.create_block()];
            let x = f.params[0];
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let b = fb.cast(Opcode::Trunc, x, TypeId::I1);
            let zero = fb.const_int(TypeId::I1, 0);
            let cmp = fb.icmp(ICmpPred::Eq, b, zero);
            fb.branch(cmp, t, e);
            fb.switch_to_block(t);
            let c1 = fb.const_int(TypeId::I64, 7);
            fb.ret(&[c1]);
            fb.switch_to_block(e);
            let c2 = fb.const_int(TypeId::I64, 9);
            fb.ret(&[c2]);
        }
        let (_, ws3) = compile_and_lower(&m3);
        assert!(
            !ws3.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1200_0000),
            "expected no `and w, w, #1` for ICmp(Eq, Trunc(x, i1), 0): {ws3:#x?}"
        );
        assert!(
            ws3.iter().any(|&w| (w & 0x7E00_0000) == 0x3600_0000),
            "expected tbz/tbnz bit-0 branch: {ws3:#x?}"
        );
    }

    #[test]
    fn neon_shuffle_lowers_rev64_rev32_rev16_and_ext_without_tbl() {
        use crate::enc::{A64Inst, VArr, VReg as PhysVReg, VecUnOp, encode};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let make_shuf = |name: &str, ty: TypeId, mask: &[u8]| {
            let mut m = Module::new(target);
            let fid = m.define_function(
                name,
                Signature::new(vec![ty, ty], vec![ty], CallingConv::AppleAapcs64),
                Some(FunctionMeta::new(target.features)),
            );
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let (a, b) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let out = fb.vec_shuffle(a, b, mask);
            fb.ret(&[out]);
            m
        };

        let v0 = PhysVReg::new(0);
        let cases: &[(&str, TypeId, &[u8], u32)] = &[
            (
                "rev64_16b",
                TypeId::V128_I8,
                &[7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8],
                encode(&A64Inst::vec_un(VecUnOp::Rev64, VArr::B16, v0, v0)),
            ),
            (
                "rev32_16b",
                TypeId::V128_I8,
                &[3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12],
                encode(&A64Inst::vec_un(VecUnOp::Rev32, VArr::B16, v0, v0)),
            ),
            (
                "rev16_16b",
                TypeId::V128_I8,
                &[1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14],
                encode(&A64Inst::vec_un(VecUnOp::Rev16, VArr::B16, v0, v0)),
            ),
            (
                "rev64_8h",
                TypeId::V128_I16,
                &[3, 2, 1, 0, 7, 6, 5, 4],
                encode(&A64Inst::vec_un(VecUnOp::Rev64, VArr::H8, v0, v0)),
            ),
            (
                "rev32_8h",
                TypeId::V128_I16,
                &[1, 0, 3, 2, 5, 4, 7, 6],
                encode(&A64Inst::vec_un(VecUnOp::Rev32, VArr::H8, v0, v0)),
            ),
            (
                "rev64_4s",
                TypeId::V128_I32,
                &[1, 0, 3, 2],
                encode(&A64Inst::vec_un(VecUnOp::Rev64, VArr::S4, v0, v0)),
            ),
        ];

        for &(name, ty, mask, want_word) in cases {
            let m = make_shuf(name, ty, mask);
            let (_, ws) = compile_and_lower(&m);
            assert!(
                ws.iter().any(|&w| (w & 0xFFFF_FC00) == want_word),
                "{name}: expected {want_word:#010x} (ignoring rd/rn) in {ws:#x?}"
            );
            // Must not emit `tbl` (0x0E00_0000 / 0x4E00_0000 mask 0xBF20_8C00)
            assert!(
                !ws.iter().any(|&w| (w & 0xBF20_8C00) == 0x0E00_0000),
                "{name}: must not fall back to tbl: {ws:#x?}"
            );
        }

        // Full 128-bit reverse on V128_I32: rev64.4s + ext #8 (no tbl).
        let m_rev128 = make_shuf("rev128_4s", TypeId::V128_I32, &[3, 2, 1, 0]);
        let (_, ws_rev128) = compile_and_lower(&m_rev128);
        let rev64_4s = encode(&A64Inst::vec_un(VecUnOp::Rev64, VArr::S4, v0, v0));
        let ext_8 = encode(&A64Inst::VecExt {
            q: true,
            rd: v0,
            rn: v0,
            rm: v0,
            index: 8,
        });
        assert!(
            ws_rev128.iter().any(|&w| (w & 0xFFFF_FC00) == rev64_4s),
            "rev128_4s: expected rev64.4s: {ws_rev128:#x?}"
        );
        assert!(
            ws_rev128.iter().any(|&w| (w & 0xFFE0_FC00) == ext_8),
            "rev128_4s: expected ext.16b #8: {ws_rev128:#x?}"
        );

        // `dup` from `VecExtractLane` and `movi.4s` for splatted immediate avoid GPR bounce.
        let mut m_splat = Module::new(target);
        let fid_s = m_splat.define_function(
            "splat_extract_and_movi",
            Signature::new(vec![TypeId::V128_I32], vec![TypeId::V128_I32], CallingConv::AppleAapcs64),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m_splat.defined_func_mut(fid_s).unwrap();
            let bb = f.create_block();
            let v = f.params[0];
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let lane2 = fb.vec_extract_lane(v, 2);
            let d = fb.vec_splat(lane2, TypeId::V128_I32);
            let c100 = fb.const_int(TypeId::I32, 100);
            let k = fb.vec_splat(c100, TypeId::V128_I32);
            let sum = fb.add(d, k);
            fb.ret(&[sum]);
        }
        let (_, ws_splat) = compile_and_lower(&m_splat);
        // `dup v.4s, v.s[2]` has opcode 0x4E14_0400 (Q=1, imm5=0b10100 for S index 2).
        assert!(
            ws_splat.iter().any(|&w| (w & 0xFFFF_FC00) == 0x4E14_0400),
            "expected direct `dup v.4s, v.s[2]` without umov bounce: {ws_splat:#x?}"
        );
        // `movi v.4s, #100`
        assert!(
            ws_splat.iter().any(|&w| (w & 0xFFFF_FFE0) == encode(&A64Inst::VecMovi {
                arr: VArr::S4,
                rd: v0,
                imm8: 100,
                shift: 0,
                invert: false,
            })),
            "expected `movi v.4s, #100` without GPR bounce: {ws_splat:#x?}"
        );
    }

    #[test]
    fn hoisted_vconsts_pin_loop_vec_splats_outside_loop() {
        use crate::enc::{VArr, encode};
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let fid = m.define_function(
            "memchr2_hoist_test",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Aapcs64,
            ),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let entry = f.create_block();
            let hdr = f.create_block();
            let exit = f.create_block();
            let (ptr, len) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (phi_i, i) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let p = fb.ptr_offset(ptr, i);
            let v = fb.load(p, TypeId::V128_I8, 1);
            let cq = fb.const_int(TypeId::I8, 0x22);
            let cb = fb.const_int(TypeId::I8, 0x5c);
            let vq = fb.vec_splat(cq, TypeId::V128_I8);
            let vb = fb.vec_splat(cb, TypeId::V128_I8);
            let eq1 = fb.icmp(wz_ir::ICmpPred::Eq, v, vq);
            let eq2 = fb.icmp(wz_ir::ICmpPred::Eq, v, vb);
            let any = fb.binop(Opcode::Or, wz_ir::InstFlags::NONE, eq1, eq2);
            let mm = fb.vec_movemask(any, TypeId::I16);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c0_16 = fb.const_int(TypeId::I16, 0);
            let ni = fb.binop(Opcode::Add, wz_ir::InstFlags::NONE, i, c16);
            let mz = fb.icmp(wz_ir::ICmpPred::Ne, mm, c0_16);
            let oob = fb.icmp(wz_ir::ICmpPred::Uge, ni, len);
            let done = fb.binop(Opcode::Or, wz_ir::InstFlags::NONE, mz, oob);
            fb.branch(done, exit, hdr);
            fb.add_phi_incoming(phi_i, hdr, ni);

            fb.switch_to_block(exit);
            fb.ret(&[ni]);
        }
        let ctx = ModuleCtx {
            func_syms: &[SymRef(0)],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&m, &ctx);
        let lowered = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default)
            .expect("lower memchr2_hoist_test");
        let entry_blk = &lowered.vcode.blocks[0];
        let hdr_blk = &lowered.vcode.blocks[1];
        let count_vconst = |blk: &crate::vcode::VBlock, byte: u8| {
            lowered.vcode.insts[blk.start as usize..blk.end as usize]
                .iter()
                .filter(|vi| {
                    matches!(vi.kind, MKind::VConst { idx } if lowered.vcode.vconsts[idx as usize] == [byte; 16])
                })
                .count()
        };
        assert_eq!(count_vconst(entry_blk, 0x22), 1, "0x22 must be hoisted into entry");
        assert_eq!(count_vconst(entry_blk, 0x5c), 1, "0x5c must be hoisted into entry");
        assert_eq!(count_vconst(hdr_blk, 0x22), 0, "0x22 must not remain inside loop");
        assert_eq!(count_vconst(hdr_blk, 0x5c), 0, "0x5c must not remain inside loop");
        let compiled = crate::compile_module_with_opt(&m, &ctx, OptLevel::Default)
            .expect("compile memchr2_hoist_test");
        let ws: Vec<u32> = compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let movi_22 = encode(&A64Inst::VecMovi {
            arr: VArr::B16,
            rd: crate::enc::VReg::new(0),
            imm8: 0x22,
            shift: 0,
            invert: false,
        });
        let movi_5c = encode(&A64Inst::VecMovi {
            arr: VArr::B16,
            rd: crate::enc::VReg::new(0),
            imm8: 0x5c,
            shift: 0,
            invert: false,
        });
        assert_eq!(
            ws.iter().filter(|&&w| (w & 0xFFFF_FFE0) == movi_22).count(),
            1,
            "movi.16b #0x22 must appear exactly once (not duplicated or rematted): {ws:#x?}"
        );
        assert_eq!(
            ws.iter().filter(|&&w| (w & 0xFFFF_FFE0) == movi_5c).count(),
            1,
            "movi.16b #0x5c must appear exactly once (not duplicated or rematted): {ws:#x?}"
        );
    }

    #[test]
    fn hoisted_vconsts_hoist_call_free_inner_loop_inside_call_outer_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let ext_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64);
        let ext_fn = m.declare_extern_func("parse_unicode_escape_stub", ext_sig.clone());
        let fid = m.define_function(
            "nested_vec_loop_with_outer_call",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Aapcs64,
            ),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let entry = f.create_block();
            let outer_hdr = f.create_block();
            let inner_pre = f.create_block();
            let inner_hdr = f.create_block();
            let inner_call_if = f.create_block();
            let outer_call = f.create_block();
            let exit = f.create_block();
            let (ptr, len) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c0_16 = fb.const_int(TypeId::I16, 0);
            fb.jump(outer_hdr);

            fb.switch_to_block(outer_hdr);
            let (phi_o, oi) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let go_inner = fb.icmp(wz_ir::ICmpPred::Ult, oi, len);
            fb.branch(go_inner, inner_pre, exit);

            fb.switch_to_block(inner_pre);
            fb.jump(inner_hdr);

            // Call-free inner loop using 0x22 and 0x5c vector splats.
            fb.switch_to_block(inner_hdr);
            let (phi_i, i) = fb.phi(TypeId::I64, &[(inner_pre, oi)]);
            let p = fb.ptr_offset(ptr, i);
            let v = fb.load(p, TypeId::V128_I8, 1);
            let cq = fb.const_int(TypeId::I8, 0x22);
            let cb = fb.const_int(TypeId::I8, 0x5c);
            let vq = fb.vec_splat(cq, TypeId::V128_I8);
            let vb = fb.vec_splat(cb, TypeId::V128_I8);
            let eq1 = fb.icmp(wz_ir::ICmpPred::Eq, v, vq);
            let eq2 = fb.icmp(wz_ir::ICmpPred::Eq, v, vb);
            let any = fb.binop(Opcode::Or, wz_ir::InstFlags::NONE, eq1, eq2);
            let mm = fb.vec_movemask(any, TypeId::I16);
            let ni = fb.binop(Opcode::Add, wz_ir::InstFlags::NONE, i, c16);
            let mz = fb.icmp(wz_ir::ICmpPred::Ne, mm, c0_16);
            let oob = fb.icmp(wz_ir::ICmpPred::Uge, ni, len);
            let done_inner = fb.binop(Opcode::Or, wz_ir::InstFlags::NONE, mz, oob);
            fb.branch(done_inner, outer_call, inner_call_if);

            fb.switch_to_block(inner_call_if);
            fb.add_phi_incoming(phi_i, inner_call_if, ni);
            fb.jump(inner_hdr);

            // Outer-loop call (must NOT block hoisting out of the call-free inner loop!).
            fb.switch_to_block(outer_call);
            let esc_val = fb.call(ext_fn, &[ni], TypeId::I64, None, None).unwrap();
            fb.add_phi_incoming(phi_o, outer_call, esc_val);
            fb.jump(outer_hdr);

            fb.switch_to_block(exit);
            fb.ret(&[oi]);
        }
        let ctx = ModuleCtx {
            func_syms: &[SymRef(0), SymRef(1)],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 2,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&m, &ctx);
        let lowered = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default)
            .expect("lower nested_vec_loop_with_outer_call");
        let inner_hdr_m = lowered
            .vcode
            .blocks
            .iter()
            .position(|blk| {
                lowered.vcode.insts[blk.start as usize..blk.end as usize]
                    .iter()
                    .any(|vi| {
                        matches!(
                            vi.kind,
                            MKind::Real(A64Inst::VecBinary {
                                op: crate::enc::VecBinOp::Cmeq,
                                ..
                            })
                        )
                    })
            })
            .expect("inner_hdr block");
        let inner_hdr_vconsts = lowered.vcode.insts[lowered.vcode.blocks[inner_hdr_m].start as usize
            ..lowered.vcode.blocks[inner_hdr_m].end as usize]
            .iter()
            .filter(|vi| {
                matches!(vi.kind, MKind::VConst { idx } if {
                    let b = lowered.vcode.vconsts[idx as usize];
                    b == [0x22; 16] || b == [0x5c; 16]
                })
            })
            .count();
        assert_eq!(
            inner_hdr_vconsts, 0,
            "0x22/0x5c must be hoisted out of the call-free inner loop despite the outer call"
        );
        let total_vconsts = lowered
            .vcode
            .insts
            .iter()
            .filter(|vi| {
                matches!(vi.kind, MKind::VConst { idx } if {
                    let b = lowered.vcode.vconsts[idx as usize];
                    b == [0x22; 16] || b == [0x5c; 16]
                })
            })
            .count();
        assert_eq!(total_vconsts, 2, "expected exactly 1 hoisted VConst each for 0x22 and 0x5c");

        // Negative guard: when a call sits INSIDE the inner loop itself (on a backedge path),
        // neither 0x22 nor 0x5c may be hoisted above the call (kept out of hoisted_vconsts_plan).
        let mut m_bad = Module::new(target);
        let ext_bad = m_bad.declare_extern_func("inner_call_stub", ext_sig);
        let fid_bad = m_bad.define_function(
            "inner_loop_with_call_backedge",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Aapcs64,
            ),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m_bad.defined_func_mut(fid_bad).unwrap();
            let entry = f.create_block();
            let hdr = f.create_block();
            let call_arm = f.create_block();
            let exit = f.create_block();
            let (ptr, len) = (f.params[0], f.params[1]);
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c0_16 = fb.const_int(TypeId::I16, 0);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (phi_i, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let p = fb.ptr_offset(ptr, i);
            let v = fb.load(p, TypeId::V128_I8, 1);
            let cq = fb.const_int(TypeId::I8, 0x22);
            let vq = fb.vec_splat(cq, TypeId::V128_I8);
            let eq1 = fb.icmp(wz_ir::ICmpPred::Eq, v, vq);
            let mm = fb.vec_movemask(eq1, TypeId::I16);
            let ni = fb.binop(Opcode::Add, wz_ir::InstFlags::NONE, i, c16);
            let mz = fb.icmp(wz_ir::ICmpPred::Ne, mm, c0_16);
            fb.branch(mz, call_arm, exit);
            fb.switch_to_block(call_arm);
            let rv = fb.call(ext_bad, &[ni], TypeId::I64, None, None).unwrap();
            fb.add_phi_incoming(phi_i, call_arm, rv);
            fb.jump(hdr);
            fb.switch_to_block(exit);
            fb.ret(&[ni]);
            let _ = len;
        }
        let mi_bad = ModuleInfo::new(&m_bad, &ctx);
        let l_bad = lower_function_with_opt(&mi_bad, &m_bad.functions[0], OptLevel::Default)
            .expect("lower inner_loop_with_call_backedge");
        let entry_bad = &l_bad.vcode.blocks[0];
        let hoisted_bad = l_bad.vcode.insts[entry_bad.start as usize..entry_bad.end as usize]
            .iter()
            .filter(|vi| {
                matches!(vi.kind, MKind::VConst { idx } if l_bad.vcode.vconsts[idx as usize] == [0x22; 16])
            })
            .count();
        assert_eq!(hoisted_bad, 0, "call on inner backedge must block VConst hoisting");
    }

    #[test]
    fn hoisted_vconsts_allows_pure_inline_asm_and_blocks_impure_or_fixed_vec_asm() {
        use wz_ir::{AsmData, AsmOperandKind, AsmOptions};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let build_loop =
            |template: &str, c_out: &str, c_in1: &str, c_in2: &str, clobbers: Vec<String>, options: AsmOptions| {
                let mut m = Module::new(target);
                let fid = m.define_function(
                    "vec_asm_loop",
                    Signature::new(
                        vec![TypeId::PTR, TypeId::I64],
                        vec![TypeId::I64],
                        CallingConv::Aapcs64,
                    ),
                    Some(FunctionMeta::new(target.features)),
                );
                {
                    let f = m.defined_func_mut(fid).unwrap();
                    let entry = f.create_block();
                    let hdr = f.create_block();
                    let exit = f.create_block();
                    let (ptr, len) = (f.params[0], f.params[1]);
                    let mut fb = FunctionBuilder::new(f);
                    fb.switch_to_block(entry);
                    let c0 = fb.const_int(TypeId::I64, 0);
                    let c16 = fb.const_int(TypeId::I64, 16);
                    let c0_16 = fb.const_int(TypeId::I16, 0);
                    fb.jump(hdr);

                    fb.switch_to_block(hdr);
                    let (phi_i, i) = fb.phi(TypeId::I64, &[(entry, c0)]);
                    let p = fb.ptr_offset(ptr, i);
                    let v = fb.load(p, TypeId::V128_I8, 1);
                    let cq = fb.const_int(TypeId::I8, 0x22);
                    let vq = fb.vec_splat(cq, TypeId::V128_I8);
                    let eq = fb.icmp(wz_ir::ICmpPred::Eq, v, vq);
                    let reduced = fb
                        .inline_asm(
                            AsmData {
                                template: template.to_string(),
                                operands: vec![
                                    AsmOperandKind::LateOut {
                                        constraint: c_out.to_string(),
                                        ty: TypeId::V128_I8,
                                    },
                                    AsmOperandKind::In {
                                        constraint: c_in1.to_string(),
                                        value: eq,
                                    },
                                    AsmOperandKind::In {
                                        constraint: c_in2.to_string(),
                                        value: v,
                                    },
                                ],
                                clobbers,
                                options,
                            },
                            TypeId::V128_I8,
                        )
                        .expect("inline_asm output");
                    let mm = fb.vec_movemask(reduced, TypeId::I16);
                    let ni = fb.binop(Opcode::Add, InstFlags::NONE, i, c16);
                    let done = fb.icmp(wz_ir::ICmpPred::Ne, mm, c0_16);
                    let oob = fb.icmp(wz_ir::ICmpPred::Uge, ni, len);
                    let stop = fb.binop(Opcode::Or, InstFlags::NONE, done, oob);
                    fb.add_phi_incoming(phi_i, hdr, ni);
                    fb.branch(stop, exit, hdr);

                    fb.switch_to_block(exit);
                    fb.ret(&[ni]);
                }
                let ctx = ModuleCtx {
                    func_syms: &[SymRef(0)],
                    data_syms: &[],
                    extern_data: &[],
                    first_free_sym: 1,
                    pic: true,
                    emit_debug: false,
                    verify_regalloc: true,
                    force_dwarf_unwind: false,
                    patchable_min_prefix: 0,
                    outline_size_opt: false,
                };
                let mi = ModuleInfo::new(&m, &ctx);
                lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default)
                    .expect("lower vec_asm_loop")
            };
        let has_hoisted_vconst = |lowered: &Lowered, byte: u8| -> bool {
            let want = [byte; 16];
            lowered.vcode.blocks.iter().any(|blk| {
                blk.loop_depth == 0
                    && lowered.vcode.insts[blk.start as usize..blk.end as usize]
                        .iter()
                        .any(|vi| {
                            matches!(vi.kind, MKind::VConst { idx } if lowered.vcode.vconsts[idx as usize] == want)
                        })
            })
        };
        let pure_opts = AsmOptions {
            pure_asm: true,
            nomem: true,
            nostack: true,
            ..AsmOptions::default()
        };

        // Pure `umaxp.16b` with `vreg` operands and empty clobbers MUST allow hoisting `0x22`.
        let ok = build_loop(
            "umaxp {0:v}.16b, {1:v}.16b, {2:v}.16b",
            "vreg",
            "vreg",
            "vreg",
            Vec::new(),
            pure_opts,
        );
        assert!(
            has_hoisted_vconst(&ok, 0x22),
            "pure nomem nostack vreg InlineAsm must not block VConst hoisting"
        );

        // Explicit vector clobber MUST block hoisting.
        let clob = build_loop(
            "umaxp {0:v}.16b, {1:v}.16b, {2:v}.16b",
            "vreg",
            "vreg",
            "vreg",
            vec!["v0".to_string()],
            pure_opts,
        );
        assert!(
            !has_hoisted_vconst(&clob, 0x22),
            "InlineAsm with explicit vector clobber must block VConst hoisting"
        );

        // Fixed physical vector register constraints MUST block hoisting.
        let fixed = build_loop(
            "umaxp {0:v}.16b, {1:v}.16b, {2:v}.16b",
            "v0",
            "v1",
            "v2",
            Vec::new(),
            pure_opts,
        );
        assert!(
            !has_hoisted_vconst(&fixed, 0x22),
            "InlineAsm with fixed physical vector register must block VConst hoisting"
        );
    }

    #[test]
    fn hoisted_imms_per_loop_swar_masks_hoist_in_call_free_loop_only() {
        const MASK_20: u64 = 0x2020_2020_2020_2020;
        const MASK_01: u64 = 0x0101_0101_0101_0101;
        const MASK_5C: u64 = 0x5c5c_5c5c_5c5c_5c5c;
        const MASK_7F: u64 = 0x7f7f_7f7f_7f7f_7f7f;
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let ext_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64);
        let ext_fn = m.declare_extern_func("escape_helper", ext_sig);
        let fid = m.define_function(
            "per_loop_swar_hoist",
            Signature::new(
                vec![TypeId::I64, TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Aapcs64,
            ),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let entry = f.create_block();
            let call_pre = f.create_block();
            let call_hdr = f.create_block();
            let swar_pre = f.create_block();
            let swar_hdr = f.create_block();
            let exit = f.create_block();
            let (flag, n, x) = (f.params[0], f.params[1], f.params[2]);
            let mut fb = FunctionBuilder::new(f);

            fb.switch_to_block(entry);
            let z = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let is_call = fb.icmp(ICmpPred::Eq, flag, z);
            fb.branch(is_call, call_pre, swar_pre);

            fb.switch_to_block(call_pre);
            fb.jump(call_hdr);

            // Sibling loop WITH a call: must NOT block SWAR hoisting in `swar_hdr`, and must
            // NOT hoist its own `cost == 1` mask `MASK_7F`.
            fb.switch_to_block(call_hdr);
            let (p_ci, ci) = fb.phi(TypeId::I64, &[(call_pre, n)]);
            let (p_ca, ca) = fb.phi(TypeId::I64, &[(call_pre, x)]);
            let m7f = fb.const_int(TypeId::I64, u128::from(MASK_7F));
            let s_c = fb.sub(ca, m7f);
            let called = fb.call(ext_fn, &[s_c], TypeId::I64, None, None).unwrap();
            let ci_n = fb.sub(ci, c1);
            let ca_again = fb.icmp(ICmpPred::Ne, ci_n, z);
            fb.add_phi_incoming(p_ci, call_hdr, ci_n);
            fb.add_phi_incoming(p_ca, call_hdr, called);
            fb.branch(ca_again, call_hdr, exit);

            fb.switch_to_block(swar_pre);
            fb.jump(swar_hdr);

            // Call-free SWAR loop using `MASK_20`, `MASK_01`, `MASK_5C` (all MUST hoist to `swar_pre`).
            fb.switch_to_block(swar_hdr);
            let (p_si, si) = fb.phi(TypeId::I64, &[(swar_pre, n)]);
            let (p_sa, sa) = fb.phi(TypeId::I64, &[(swar_pre, x)]);
            let m20 = fb.const_int(TypeId::I64, u128::from(MASK_20));
            let m01 = fb.const_int(TypeId::I64, u128::from(MASK_01));
            let m5c = fb.const_int(TypeId::I64, u128::from(MASK_5C));
            let t1 = fb.sub(sa, m20);
            let t2 = fb.add(t1, m01);
            let t3 = fb.binop(Opcode::Xor, InstFlags::NONE, t2, m5c);
            let si_n = fb.sub(si, c1);
            let sw_again = fb.icmp(ICmpPred::Ne, si_n, z);
            fb.add_phi_incoming(p_si, swar_hdr, si_n);
            fb.add_phi_incoming(p_sa, swar_hdr, t3);
            fb.branch(sw_again, swar_hdr, exit);

            fb.switch_to_block(exit);
            let (_, ret_v) = fb.phi(TypeId::I64, &[(call_hdr, called), (swar_hdr, t3)]);
            fb.ret(&[ret_v]);
        }
        let ctx = ModuleCtx {
            func_syms: &[SymRef(0), SymRef(1)],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 2,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&m, &ctx);
        let lowered = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default)
            .expect("lower per_loop_swar_hoist");
        let block_consts = |blk: &crate::vcode::VBlock| -> Vec<u64> {
            lowered.vcode.insts[blk.start as usize..blk.end as usize]
                .iter()
                .filter_map(|vi| match vi.kind {
                    MKind::Const { bits } => Some(bits),
                    _ => None,
                })
                .collect()
        };
        let swar_hdr_consts: Vec<u64> = lowered
            .vcode
            .blocks
            .iter()
            .filter(|blk| {
                blk.loop_depth > 0
                    && !lowered.vcode.insts[blk.start as usize..blk.end as usize]
                        .iter()
                        .any(|vi| matches!(vi.kind, MKind::Call { .. }))
            })
            .flat_map(block_consts)
            .collect();
        for mask in [MASK_20, MASK_01, MASK_5C] {
            assert!(
                !swar_hdr_consts.contains(&mask),
                "SWAR mask {mask:#x} must hoist out of call-free loop: {swar_hdr_consts:?}"
            );
        }
        let pre_consts: Vec<u64> = lowered
            .vcode
            .blocks
            .iter()
            .filter(|blk| blk.loop_depth == 0)
            .flat_map(block_consts)
            .collect();
        assert!(
            !pre_consts.contains(&MASK_7F),
            "cost-1 MASK_7F in call-containing loop must NOT hoist: {pre_consts:?}"
        );
    }

    #[test]
    fn hoisted_vconsts_sibling_loops_and_intrablock_dedup() {
        use wz_ir::{AsmData, AsmOperandKind, AsmOptions};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let ext_sig = Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::Aapcs64);
        let ext_fn = m.declare_extern_func("escape_vec_stub", ext_sig);
        let fid = m.define_function(
            "sibling_vec_loops_hoist",
            Signature::new(
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Aapcs64,
            ),
            Some(FunctionMeta::new(target.features)),
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let entry = f.create_block();
            let call_pre = f.create_block();
            let call_hdr = f.create_block();
            let fast_pre = f.create_block();
            let fast_hdr = f.create_block();
            let exit = f.create_block();
            let (ptr, len, flag) = (f.params[0], f.params[1], f.params[2]);
            let mut fb = FunctionBuilder::new(f);

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c32 = fb.const_int(TypeId::I64, 32);
            let c0_16 = fb.const_int(TypeId::I16, 0);
            let go_call = fb.icmp(ICmpPred::Eq, flag, c0);
            fb.branch(go_call, call_pre, fast_pre);

            // Sibling loop 1: WITH a call (must NOT hoist 0x22 or 0x5c into `call_pre`).
            fb.switch_to_block(call_pre);
            fb.jump(call_hdr);
            fb.switch_to_block(call_hdr);
            let (p_ci, ci) = fb.phi(TypeId::I64, &[(call_pre, c0)]);
            let cp = fb.ptr_offset(ptr, ci);
            let cv = fb.load(cp, TypeId::V128_I8, 1);
            let cq1 = fb.const_int(TypeId::I8, 0x22);
            let cvq1 = fb.vec_splat(cq1, TypeId::V128_I8);
            let ceq1 = fb.icmp(ICmpPred::Eq, cv, cvq1);
            let cmm1 = fb.vec_movemask(ceq1, TypeId::I16);
            let cmm64 = fb.cast(Opcode::ZExt, cmm1, TypeId::I64);
            let crv = fb.call(ext_fn, &[cmm64], TypeId::I64, None, None).unwrap();
            let cni = fb.add(ci, c16);
            let cdone = fb.icmp(ICmpPred::Uge, cni, len);
            fb.add_phi_incoming(p_ci, call_hdr, cni);
            fb.branch(cdone, exit, call_hdr);

            // Sibling loop 2: call-free 32B scan using 0x22 twice and 0x5c twice (BOTH must hoist
            // into `fast_pre` and leave 0 VConst instructions inside `fast_hdr`).
            fb.switch_to_block(fast_pre);
            fb.jump(fast_hdr);
            fb.switch_to_block(fast_hdr);
            let (p_fi, fi) = fb.phi(TypeId::I64, &[(fast_pre, c0)]);
            let fp0 = fb.ptr_offset(ptr, fi);
            let fp1 = fb.ptr_offset(fp0, c16);
            let fv0 = fb.load(fp0, TypeId::V128_I8, 1);
            let fv1 = fb.load(fp1, TypeId::V128_I8, 1);
            let q = fb.const_int(TypeId::I8, 0x22);
            let bs = fb.const_int(TypeId::I8, 0x5c);
            let vq_a = fb.vec_splat(q, TypeId::V128_I8);
            let vq_b = fb.vec_splat(q, TypeId::V128_I8);
            let vb_a = fb.vec_splat(bs, TypeId::V128_I8);
            let vb_b = fb.vec_splat(bs, TypeId::V128_I8);
            let eq0_q = fb.icmp(ICmpPred::Eq, fv0, vq_a);
            let eq0_b = fb.icmp(ICmpPred::Eq, fv0, vb_a);
            let m0 = fb.binop(Opcode::Or, InstFlags::NONE, eq0_q, eq0_b);
            let eq1_q = fb.icmp(ICmpPred::Eq, fv1, vq_b);
            let eq1_b = fb.icmp(ICmpPred::Eq, fv1, vb_b);
            let m1 = fb.binop(Opcode::Or, InstFlags::NONE, eq1_q, eq1_b);
            let both = fb.binop(Opcode::Or, InstFlags::NONE, m0, m1);
            let mm = fb.vec_movemask(both, TypeId::I16);
            let fni = fb.add(fi, c32);
            let hit = fb.icmp(ICmpPred::Ne, mm, c0_16);
            let oob = fb.icmp(ICmpPred::Uge, fni, len);
            let stop = fb.binop(Opcode::Or, InstFlags::NONE, hit, oob);
            fb.add_phi_incoming(p_fi, fast_hdr, fni);
            fb.branch(stop, exit, fast_hdr);

            fb.switch_to_block(exit);
            let (_, ret_v) = fb.phi(TypeId::I64, &[(call_hdr, crv), (fast_hdr, fni)]);
            fb.ret(&[ret_v]);
        }
        let ctx = ModuleCtx {
            func_syms: &[SymRef(0), SymRef(1)],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 2,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let mi = ModuleInfo::new(&m, &ctx);
        let lowered = lower_function_with_opt(&mi, &m.functions[0], OptLevel::Default)
            .expect("lower sibling_vec_loops_hoist");
        let count_blk = |blk: &crate::vcode::VBlock, byte: u8| {
            lowered.vcode.insts[blk.start as usize..blk.end as usize]
                .iter()
                .filter(|vi| {
                    matches!(vi.kind, MKind::VConst { idx } if lowered.vcode.vconsts[idx as usize] == [byte; 16])
                })
                .count()
        };
        let fast_hdr_blk = lowered
            .vcode
            .blocks
            .iter()
            .find(|blk| {
                blk.loop_depth > 0
                    && !lowered.vcode.insts[blk.start as usize..blk.end as usize]
                        .iter()
                        .any(|vi| matches!(vi.kind, MKind::Call { .. }))
            })
            .expect("fast_hdr block");
        assert_eq!(count_blk(fast_hdr_blk, 0x22), 0, "0x22 must hoist out of call-free sibling loop");
        assert_eq!(count_blk(fast_hdr_blk, 0x5c), 0, "0x5c must hoist out of call-free sibling loop");
        let call_hdr_blk = lowered
            .vcode
            .blocks
            .iter()
            .find(|blk| {
                blk.loop_depth > 0
                    && lowered.vcode.insts[blk.start as usize..blk.end as usize]
                        .iter()
                        .any(|vi| matches!(vi.kind, MKind::Call { .. }))
            })
            .expect("call_hdr block");
        assert_eq!(count_blk(call_hdr_blk, 0x22), 1, "0x22 in call-containing sibling loop stays inside loop");

        // Intra-block dedup: 0x22 twice with pure asm between -> 1 VConst; with clobbering asm -> 2 VConsts.
        let build_dedup = |clobbers: Vec<String>| -> usize {
            let mut dm = Module::new(target);
            let dfid = dm.define_function(
                "vconst_asm_dedup",
                Signature::new(vec![TypeId::V128_I8], vec![TypeId::V128_I8], CallingConv::Aapcs64),
                Some(FunctionMeta::new(target.features)),
            );
            {
                let f = dm.defined_func_mut(dfid).unwrap();
                let b0 = f.create_block();
                let v = f.params[0];
                let mut fb = FunctionBuilder::new(f);
                fb.switch_to_block(b0);
                let pat = [0x22u8; 16];
                let k1 = fb.const_vec(TypeId::V128_I8, &pat);
                let t1 = fb.add(v, k1);
                let t2 = fb
                    .inline_asm(
                        AsmData {
                            template: "umaxp ${0:v}.16b, ${1:v}.16b, ${1:v}.16b".to_owned(),
                            operands: vec![
                                AsmOperandKind::LateOut {
                                    constraint: "vreg".to_owned(),
                                    ty: TypeId::V128_I8,
                                },
                                AsmOperandKind::In {
                                    constraint: "vreg".to_owned(),
                                    value: t1,
                                },
                            ],
                            clobbers,
                            options: AsmOptions {
                                pure_asm: true,
                                nomem: true,
                                nostack: true,
                                ..AsmOptions::default()
                            },
                        },
                        TypeId::V128_I8,
                    )
                    .unwrap();
                let k2 = fb.const_vec(TypeId::V128_I8, &pat);
                let out = fb.add(t2, k2);
                fb.ret(&[out]);
            }
            let dmi = ModuleInfo::new(&dm, &ModuleCtx {
                func_syms: &[SymRef(0)],
                data_syms: &[],
                extern_data: &[],
                first_free_sym: 1,
                pic: true,
                emit_debug: false,
                verify_regalloc: false,
                force_dwarf_unwind: false,
                patchable_min_prefix: 0,
                outline_size_opt: false,
            });
            let dl = lower_function_with_opt(&dmi, &dm.functions[0], OptLevel::Default).unwrap();
            dl.vcode
                .insts
                .iter()
                .filter(|vi| {
                    matches!(vi.kind, MKind::VConst { idx } if dl.vcode.vconsts[idx as usize] == [0x22u8; 16])
                })
                .count()
        };
        assert_eq!(build_dedup(Vec::new()), 1, "pure vreg asm must preserve intra-block VConst cache");
        assert_eq!(
            build_dedup(vec!["v0".to_owned()]),
            2,
            "vec-clobbering asm must invalidate intra-block VConst cache"
        );
    }
}
