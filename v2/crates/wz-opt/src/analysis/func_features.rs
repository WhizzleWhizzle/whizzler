//! Zero-allocation per-function IR feature summary and conservative fast-reject guards.
//!
//! [`FuncFeatures`] captures exact live-instruction opcode presence and compact structural
//! properties derived strictly from `func` alone (zero module-dependent state, so it never
//! stales on `effects_gen` or `func_sigs_gen` changes). It is cached on
//! [`FunctionAnalysisCache`] and invalidated whenever a pass mutates the function
//! (`preserved != PreservedAnalyses::ALL`).
//!
//! [`can_skip_pass`] and [`can_skip_module_pass`] return `true` **only** when the target
//! pass is mathematically guaranteed to return `PreservedAnalyses::ALL` without mutating IR.

use wz_ir::{
    BlockId, CallTarget, ConstData, FuncEntry, Function, ICmpPred, InstFlags, Module, Opcode,
    RegionKind, SlotId, TypeId, ValueFlags, ValueId,
};
use wz_target::{Arch, OptLevel};

use crate::optimize_for_size;
use crate::pipeline::{AnalysisCache, FunctionAnalysisCache, OptPipelineConfig};

/// Maximum `Opcode` discriminant is `InlineAsmBr = 191 < 192 = 3 * 64`.
const OP_WORDS: usize = 3;

const F_NON_VOLATILE_LOAD: u32 = 1 << 0;
const F_NON_VOLATILE_STORE: u32 = 1 << 1;
const F_NON_VOLATILE_MEMCPY: u32 = 1 << 2;
const F_TWO_WRITES_IN_ONE_BLOCK: u32 = 1 << 3;
const F_TWO_NV_I8_STORES: u32 = 1 << 4;
const F_TWO_NV_NARROW_LOADS: u32 = 1 << 5;
const F_INT_LOAD: u32 = 1 << 6;
const F_BYTE_LOAD: u32 = 1 << 7;
const F_TWO_DISTINCT_SLOTS: u32 = 1 << 8;
const F_BRANCH_OF_OR: u32 = 1 << 9;
const F_TRAP_OR_UNREACH_GE2: u32 = 1 << 10;
const F_RESUME_GE2: u32 = 1 << 11;
const F_SELECT_OF_ICMP: u32 = 1 << 12;
const F_SCALAR_INT_OR: u32 = 1 << 13;
const F_ASSOC_CHAIN: u32 = 1 << 14;
const F_CONST_ICMP: u32 = 1 << 15;
const F_TINY_UNROLL_PHI: u32 = 1 << 16;
const F_SLP_CANDIDATE: u32 = 1 << 17;
const F_HAS_COLD_BLOCK: u32 = 1 << 18;
const F_HAS_COLD_OR_EH_REGION: u32 = 1 << 19;
const F_HAS_NORETURN_ASM: u32 = 1 << 20;
const F_HAS_TAIL_CALL_CANDIDATE: u32 = 1 << 21;
const F_EQ_CONST_BRANCH_GE6: u32 = 1 << 22;

const fn op_mask(ops: &[Opcode]) -> [u64; OP_WORDS] {
    let mut mask = [0u64; OP_WORDS];
    let mut i = 0usize;
    while i < ops.len() {
        let raw = ops[i] as usize;
        assert!(raw < OP_WORDS * 64);
        mask[raw >> 6] |= 1u64 << (raw & 63);
        i += 1;
    }
    mask
}

/// Every opcode handled by `InstCombinePass::try_combine_inst` (plus post-loop `ICmp` /
/// `Bitcast` folds) unconditionally without needing `module`.
const INSTCOMBINE_ALWAYS_MASK: [u64; OP_WORDS] = op_mask(&[
    Opcode::Add,
    Opcode::Sub,
    Opcode::Mul,
    Opcode::UDiv,
    Opcode::URem,
    Opcode::SDiv,
    Opcode::SRem,
    Opcode::And,
    Opcode::Or,
    Opcode::Not,
    Opcode::Xor,
    Opcode::Shl,
    Opcode::LShr,
    Opcode::AShr,
    Opcode::ExtractResult,
    Opcode::PtrToInt,
    Opcode::IntToPtr,
    Opcode::Bitcast,
    Opcode::VecInsertLane,
    Opcode::Trunc,
    Opcode::ZExt,
    Opcode::SExt,
    Opcode::ICmp,
    Opcode::FCmp,
    Opcode::FDiv,
    Opcode::Select,
]);

/// Constant seed opcodes for `SccpPass` (when `value_ranges` is empty).
const SCCP_CONST_MASK: [u64; OP_WORDS] = op_mask(&[Opcode::ConstInt, Opcode::ConstZero]);

/// Foldable consumer opcodes for `SccpPass` (when `value_ranges` is empty).
const SCCP_FOLDABLE_MASK: [u64; OP_WORDS] = op_mask(&[
    Opcode::Phi,
    Opcode::Branch,
    Opcode::Switch,
    Opcode::Add,
    Opcode::Sub,
    Opcode::Mul,
    Opcode::SDiv,
    Opcode::UDiv,
    Opcode::SRem,
    Opcode::URem,
    Opcode::And,
    Opcode::Or,
    Opcode::Xor,
    Opcode::Shl,
    Opcode::LShr,
    Opcode::AShr,
    Opcode::Rotl,
    Opcode::Rotr,
    Opcode::Neg,
    Opcode::Not,
    Opcode::Clz,
    Opcode::Ctz,
    Opcode::Popcnt,
    Opcode::Bswap,
    Opcode::BitRev,
    Opcode::ICmp,
    Opcode::Select,
    Opcode::Trunc,
    Opcode::ZExt,
    Opcode::SExt,
]);

/// Instruction opcodes that can trigger `Tier::Cold` classification in `ColdTierMap`.
const COLD_TRIGGER_OPS_MASK: [u64; OP_WORDS] = op_mask(&[
    Opcode::LandingPad,
    Opcode::CatchPad,
    Opcode::CleanupPad,
    Opcode::Resume,
    Opcode::CatchRet,
    Opcode::CleanupRet,
    Opcode::Trap,
    Opcode::Unreachable,
    Opcode::Invoke,
    Opcode::CatchSwitch,
    Opcode::Call,
    Opcode::TailCall,
]);

/// Opcodes checked by `SimdLoopVecPass`'s `has_simd_loop_candidate` alongside `F_INT_LOAD`.
const SIMD_LOOP_SECONDARY_MASK: [u64; OP_WORDS] = op_mask(&[
    Opcode::Store,
    Opcode::Mul,
    Opcode::SExt,
    Opcode::ZExt,
]);

/// Compact, zero-allocation summary of live IR features for a single [`Function`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct FuncFeatures {
    ops: [u64; OP_WORDS],
    flags: u32,
    pub(crate) block_count: u32,
    pub(crate) slot_count: u32,
    pub(crate) live_inst_count: u32,
    pub(crate) max_block_insts: u32,
}

impl FuncFeatures {
    #[inline]
    fn set_op(&mut self, op: Opcode) {
        let raw = op as usize;
        debug_assert!(raw < OP_WORDS * 64);
        self.ops[raw >> 6] |= 1u64 << (raw & 63);
    }

    #[inline]
    pub(crate) const fn has(&self, op: Opcode) -> bool {
        let raw = op as usize;
        (self.ops[raw >> 6] & (1u64 << (raw & 63))) != 0
    }

    #[inline]
    pub(crate) const fn has_any_bits(&self, mask: [u64; OP_WORDS]) -> bool {
        ((self.ops[0] & mask[0]) | (self.ops[1] & mask[1]) | (self.ops[2] & mask[2])) != 0
    }

    #[inline]
    pub(crate) const fn has_flag(&self, bit: u32) -> bool {
        (self.flags & bit) != 0
    }

    /// Computes [`FuncFeatures`] in a single zero-allocation scan over live instructions.
    pub(crate) fn compute(func: &Function) -> Self {
        let num_blocks = func.blocks.len();
        let num_slots = func.slots.len();
        let mut feat = Self {
            ops: [0; OP_WORDS],
            flags: 0,
            block_count: num_blocks.min(u32::MAX as usize) as u32,
            slot_count: num_slots.min(u32::MAX as usize) as u32,
            live_inst_count: 0,
            max_block_insts: 0,
        };

        if func
            .regions
            .iter()
            .any(|r| matches!(r.kind, RegionKind::Cold | RegionKind::EhScope { .. }))
        {
            feat.flags |= F_HAS_COLD_OR_EH_REGION;
        }

        let mut nv_i8_stores = 0u32;
        let mut nv_narrow_loads = 0u32;
        let mut first_slot = u32::MAX;
        let mut trap_or_unreach_blocks = 0u32;
        let mut resume_blocks = 0u32;
        let mut eq_const_branches = 0u32;
        let mut total_insts = 0u32;

        for bi in 0..num_blocks {
            let bb = BlockId::from_usize(bi);
            let blk = &func.blocks[bi];
            let is_cold_bb = blk.cold;
            if is_cold_bb {
                feat.flags |= F_HAS_COLD_BLOCK;
            }

            // Terminator-only structural checks (O(1) per block).
            let last = blk.last_inst;
            if last.is_valid() {
                let term = &func.insts[last.index()];
                match term.op {
                    Opcode::Unreachable | Opcode::Trap if bi >= 1 => {
                        trap_or_unreach_blocks += 1;
                        if trap_or_unreach_blocks >= 2 {
                            feat.flags |= F_TRAP_OR_UNREACH_GE2;
                        }
                    }
                    Opcode::Resume if bi >= 1 => {
                        resume_blocks += 1;
                        if resume_blocks >= 2 {
                            feat.flags |= F_RESUME_GE2;
                        }
                    }
                    Opcode::Branch => {
                        let tops = func.inst_raw_operands(term);
                        if tops.len() >= 3 && tops[1] != tops[2] {
                            let cond = ValueId::new(tops[0]);
                            if let Some(meta) = func.value_meta(cond)
                                && !meta.flags.contains(ValueFlags::IS_PARAM)
                                && let Some(cinst) = func.insts.get(meta.def as usize)
                            {
                                if meta.ty == TypeId::I1 && cinst.op == Opcode::Or {
                                    feat.flags |= F_BRANCH_OF_OR;
                                } else if cinst.op == Opcode::ICmp
                                    && matches!(
                                        ICmpPred::from_u16(cinst.aux),
                                        Some(ICmpPred::Eq | ICmpPred::Ne)
                                    )
                                {
                                    let cops = func.inst_raw_operands(cinst);
                                    if cops.len() >= 2
                                        && (is_const_int_val(func, ValueId::new(cops[0]))
                                            || is_const_int_val(func, ValueId::new(cops[1])))
                                    {
                                        eq_const_branches += 1;
                                        if eq_const_branches >= 6 {
                                            feat.flags |= F_EQ_CONST_BRANCH_GE6;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Opcode::Return => {
                        if (feat.flags & F_HAS_TAIL_CALL_CANDIDATE) == 0
                            && prev_non_lifetime_is_call(func, last)
                        {
                            feat.flags |= F_HAS_TAIL_CALL_CANDIDATE;
                        }
                    }
                    Opcode::Jump
                        if (feat.flags & F_HAS_TAIL_CALL_CANDIDATE) == 0
                            && func
                                .inst_raw_operands(term)
                                .first()
                                .is_some_and(|&raw| {
                                    let target = BlockId::new(raw);
                                    target.is_valid()
                                        && target.index() < num_blocks
                                        && target != bb
                                })
                            && prev_non_lifetime_is_call(func, last) =>
                    {
                        feat.flags |= F_HAS_TAIL_CALL_CANDIDATE;
                    }
                    _ => {}
                }
            }

            let mut blk_insts = 0u32;
            let mut blk_writes = 0u32;
            let check_slp = !is_cold_bb && (feat.flags & F_SLP_CANDIDATE) == 0;
            let (mut s1, mut s2, mut s4, mut s8) = (0u32, 0u32, 0u32, 0u32);
            let (mut r1, mut r2, mut r4) = (0u32, 0u32, 0u32);
            let (mut fd4, mut fd8) = (0u32, 0u32);
            let (mut fl8, mut fa8) = (0u32, 0u32);

            for iid in func.block_insts(bb) {
                blk_insts = blk_insts.saturating_add(1);
                let inst = &func.insts[iid.index()];
                let op = inst.op;
                feat.set_op(op);

                match op {
                    Opcode::Load => {
                        let non_vol = !inst.flags.contains(InstFlags::VOLATILE);
                        if non_vol {
                            feat.flags |= F_NON_VOLATILE_LOAD;
                        }
                        if let Some(ty) = func.value_type(inst.result) {
                            match ty {
                                TypeId::I8 => {
                                    feat.flags |= F_INT_LOAD | F_BYTE_LOAD;
                                    if non_vol {
                                        nv_narrow_loads += 1;
                                        if nv_narrow_loads >= 2 {
                                            feat.flags |= F_TWO_NV_NARROW_LOADS;
                                        }
                                    }
                                }
                                TypeId::I1 => {
                                    feat.flags |= F_BYTE_LOAD;
                                }
                                TypeId::I16 | TypeId::I32 => {
                                    feat.flags |= F_INT_LOAD;
                                    if non_vol {
                                        nv_narrow_loads += 1;
                                        if nv_narrow_loads >= 2 {
                                            feat.flags |= F_TWO_NV_NARROW_LOADS;
                                        }
                                    }
                                }
                                TypeId::I64 => {
                                    feat.flags |= F_INT_LOAD;
                                }
                                TypeId::F64 if non_vol && check_slp => {
                                    fl8 += 1;
                                }
                                _ => {}
                            }
                        }
                    }
                    Opcode::Store => {
                        blk_writes += 1;
                        if blk_writes >= 2 {
                            feat.flags |= F_TWO_WRITES_IN_ONE_BLOCK;
                        }
                        if !inst.flags.contains(InstFlags::VOLATILE) {
                            feat.flags |= F_NON_VOLATILE_STORE;
                            let ops = func.inst_raw_operands(inst);
                            if ops.len() >= 2
                                && let Some(vty) = func.value_type(ValueId::new(ops[1]))
                            {
                                if vty == TypeId::I8 {
                                    nv_i8_stores += 1;
                                    if nv_i8_stores >= 2 {
                                        feat.flags |= F_TWO_NV_I8_STORES;
                                    }
                                }
                                if check_slp {
                                    match vty {
                                        TypeId::I8 => s1 += 1,
                                        TypeId::I16 => s2 += 1,
                                        TypeId::I32 | TypeId::F32 => s4 += 1,
                                        TypeId::I64 | TypeId::F64 => s8 += 1,
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                    Opcode::Memcpy => {
                        blk_writes += 1;
                        if blk_writes >= 2 {
                            feat.flags |= F_TWO_WRITES_IN_ONE_BLOCK;
                        }
                        if !inst.flags.contains(InstFlags::VOLATILE) {
                            feat.flags |= F_NON_VOLATILE_MEMCPY;
                        }
                    }
                    Opcode::Memset | Opcode::Memmove => {
                        blk_writes += 1;
                        if blk_writes >= 2 {
                            feat.flags |= F_TWO_WRITES_IN_ONE_BLOCK;
                        }
                    }
                    Opcode::AddrOfSlot => {
                        if (feat.flags & F_TWO_DISTINCT_SLOTS) == 0
                            && let Some(&raw) = func.inst_raw_operands(inst).first()
                        {
                            let s = SlotId::new(raw).index();
                            if s < num_slots {
                                let su = s as u32;
                                if first_slot == u32::MAX {
                                    first_slot = su;
                                } else if first_slot != su {
                                    feat.flags |= F_TWO_DISTINCT_SLOTS;
                                }
                            }
                        }
                    }
                    Opcode::Select => {
                        if (feat.flags & F_SELECT_OF_ICMP) == 0 {
                            let ops = func.inst_raw_operands(inst);
                            if ops.len() >= 3
                                && let Some(meta) = func.value_meta(ValueId::new(ops[0]))
                                && !meta.flags.contains(ValueFlags::IS_PARAM)
                                && func
                                    .insts
                                    .get(meta.def as usize)
                                    .is_some_and(|c| c.op == Opcode::ICmp)
                            {
                                feat.flags |= F_SELECT_OF_ICMP;
                            }
                        }
                    }
                    Opcode::ICmp => {
                        if (feat.flags & F_CONST_ICMP) == 0 {
                            let ops = func.inst_raw_operands(inst);
                            if ops.len() >= 2
                                && (is_const_int_val(func, ValueId::new(ops[0]))
                                    || is_const_int_val(func, ValueId::new(ops[1]))
                                    || (matches!(
                                        ICmpPred::from_u16(inst.aux),
                                        Some(ICmpPred::Eq | ICmpPred::Ne)
                                    ) && (is_const_ptr_offset_val(func, ValueId::new(ops[0]))
                                        || is_const_ptr_offset_val(func, ValueId::new(ops[1])))))
                            {
                                feat.flags |= F_CONST_ICMP;
                            }
                        }
                    }
                    Opcode::Phi => {
                        if (feat.flags & F_TINY_UNROLL_PHI) == 0 {
                            if func.value_type(inst.result) == Some(TypeId::PTR) {
                                feat.flags |= F_TINY_UNROLL_PHI;
                            } else {
                                let mut has_const = false;
                                func.for_each_phi_incoming(inst, |_, v| {
                                    if !has_const
                                        && func
                                            .value_meta(v)
                                            .is_some_and(|m| m.flags.contains(ValueFlags::CONST))
                                    {
                                        has_const = true;
                                    }
                                });
                                if has_const {
                                    feat.flags |= F_TINY_UNROLL_PHI;
                                }
                            }
                        }
                    }
                    Opcode::Or => {
                        if let Some(ty) = func.value_type(inst.result) {
                            if ty.int_bits().is_some() {
                                feat.flags |= F_SCALAR_INT_OR;
                            }
                            if check_slp {
                                match ty {
                                    TypeId::I8 => r1 += 1,
                                    TypeId::I16 => r2 += 1,
                                    TypeId::I32 => r4 += 1,
                                    _ => {}
                                }
                            }
                        }
                        if (feat.flags & F_ASSOC_CHAIN) == 0
                            && has_same_block_assoc_child(func, bb, inst, op)
                        {
                            feat.flags |= F_ASSOC_CHAIN;
                        }
                    }
                    Opcode::Add | Opcode::And | Opcode::Xor => {
                        if check_slp && let Some(ty) = func.value_type(inst.result) {
                            match ty {
                                TypeId::I8 => r1 += 1,
                                TypeId::I16 => r2 += 1,
                                TypeId::I32 => r4 += 1,
                                _ => {}
                            }
                        }
                        if (feat.flags & F_ASSOC_CHAIN) == 0
                            && has_same_block_assoc_child(func, bb, inst, op)
                        {
                            feat.flags |= F_ASSOC_CHAIN;
                        }
                    }
                    Opcode::Mul => {
                        if (feat.flags & F_ASSOC_CHAIN) == 0
                            && has_same_block_assoc_child(func, bb, inst, op)
                        {
                            feat.flags |= F_ASSOC_CHAIN;
                        }
                    }
                    Opcode::FDiv => {
                        if check_slp && let Some(ty) = func.value_type(inst.result) {
                            match ty {
                                TypeId::F32 => fd4 += 1,
                                TypeId::F64 => fd8 += 1,
                                _ => {}
                            }
                        }
                    }
                    Opcode::FAdd | Opcode::FMul => {
                        if op == Opcode::FAdd
                            && check_slp
                            && func.value_type(inst.result) == Some(TypeId::F64)
                        {
                            fa8 += 1;
                        }
                        if (feat.flags & F_ASSOC_CHAIN) == 0
                            && inst.flags.contains(InstFlags::FM_REASSOC)
                            && has_same_block_assoc_child(func, bb, inst, op)
                        {
                            feat.flags |= F_ASSOC_CHAIN;
                        }
                    }
                    Opcode::InlineAsm | Opcode::InlineAsmBr
                        if func
                            .aux_asm
                            .get(inst.aux as usize)
                            .is_some_and(|a| a.options.noreturn) =>
                    {
                        feat.flags |= F_HAS_NORETURN_ASM;
                    }
                    _ => {}
                }
            }

            if check_slp
                && (s1 >= 16
                    || s2 >= 8
                    || s4 >= 4
                    || s8 >= 2
                    || r1 >= 15
                    || r2 >= 7
                    || r4 >= 3
                    || fd4 >= 4
                    || fd8 >= 2
                    || (fl8 >= 2 && fa8 >= 1))
            {
                feat.flags |= F_SLP_CANDIDATE;
            }
            total_insts = total_insts.saturating_add(blk_insts);
            if blk_insts > feat.max_block_insts {
                feat.max_block_insts = blk_insts;
            }
        }

        feat.live_inst_count = total_insts;
        feat
    }
}

#[inline]
fn is_const_ptr_offset_val(func: &Function, v: ValueId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = func.insts.get(meta.def as usize) else {
        return false;
    };
    if inst.op != Opcode::PtrOffset {
        return false;
    }
    let ops = func.inst_raw_operands(inst);
    ops.len() >= 2 && is_const_int_val(func, ValueId::new(ops[1]))
}

#[inline]
fn is_const_int_val(func: &Function, v: ValueId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) || meta.ty.int_bits().is_none() {
        return false;
    }
    func.insts
        .get(meta.def as usize)
        .is_some_and(|i| matches!(i.op, Opcode::ConstInt | Opcode::ConstZero))
}

#[inline]
fn prev_non_lifetime_is_call(func: &Function, term_id: wz_ir::InstId) -> bool {
    let mut cur = func.inst_links[term_id.index()].prev;
    while cur.is_valid() && func.insts[cur.index()].op == Opcode::LifetimeEnd {
        cur = func.inst_links[cur.index()].prev;
    }
    cur.is_valid()
        && matches!(
            func.insts[cur.index()].op,
            Opcode::Call | Opcode::IndirectCall
        )
}

#[inline]
fn has_same_block_assoc_child(
    func: &Function,
    bb: BlockId,
    inst: &wz_ir::Inst,
    op: Opcode,
) -> bool {
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 {
        return false;
    }
    for &raw in &ops[..2] {
        let v = ValueId::new(raw);
        if let Some(meta) = func.value_meta(v)
            && !meta.flags.contains(ValueFlags::IS_PARAM)
            && (meta.def as usize) < func.insts.len()
            && func.inst_links[meta.def as usize].block == bb
        {
            let child = &func.insts[meta.def as usize];
            if child.op == op
                && (!matches!(op, Opcode::FAdd | Opcode::FMul)
                    || child.flags.contains(InstFlags::FM_REASSOC))
            {
                return true;
            }
        }
    }
    false
}

/// Returns `true` iff `DseAdcePass`'s `run_dse` subpass is provably a no-op on `feat`.
#[inline]
pub(crate) const fn can_skip_dse(feat: &FuncFeatures) -> bool {
    !feat.has(Opcode::AddrOfSlot) && !feat.has_flag(F_TWO_WRITES_IN_ONE_BLOCK)
}

/// Conservative O(1) fast-reject oracle for built-in [`FunctionPass`](crate::FunctionPass)es.
///
/// Returns `true` ONLY when `pass_name` is mathematically guaranteed to return
/// `PreservedAnalyses::ALL` on `func` without mutating any IR.
pub(crate) fn can_skip_pass(
    pass_name: &str,
    func: &Function,
    analyses: &mut FunctionAnalysisCache,
    has_module: bool,
    cfg: &OptPipelineConfig,
) -> bool {
    if func.blocks.is_empty() {
        return true;
    }
    let feat = *analyses.features(func);
    match pass_name {
        "cfg-simplify" => {
            feat.block_count == 1
                && !feat.has(Opcode::Branch)
                && !feat.has(Opcode::Switch)
                && (cfg.level == OptLevel::None
                    || (!feat.has(Opcode::ConstZero) && !feat.has(Opcode::IntToPtr)))
        }
        "sroa-mem2reg" => feat.slot_count == 0 || !feat.has(Opcode::AddrOfSlot),
        "stack-coloring" => {
            cfg.level == OptLevel::None
                || feat.slot_count < 2
                || !feat.has_flag(F_TWO_DISTINCT_SLOTS)
        }
        "instcombine" => {
            !feat.has_any_bits(INSTCOMBINE_ALWAYS_MASK)
                && !(has_module
                    && (feat.has(Opcode::Call)
                        || feat.has_flag(F_NON_VOLATILE_LOAD | F_NON_VOLATILE_MEMCPY)))
        }
        "gvn" => feat.block_count == 1 && feat.live_inst_count <= 1,
        "sccp" => {
            if !func.value_ranges.is_empty() {
                return false;
            }
            let has_const = feat.has_any_bits(SCCP_CONST_MASK)
                || (has_module && feat.has(Opcode::AddrOfGlobal));
            let has_foldable = feat.has_any_bits(SCCP_FOLDABLE_MASK)
                || (has_module && feat.has_flag(F_NON_VOLATILE_LOAD));
            !(has_const && has_foldable)
        }
        "reassoc" => {
            cfg.level == OptLevel::None
                || (!feat.has_flag(F_SCALAR_INT_OR) && !feat.has_flag(F_ASSOC_CHAIN))
        }
        "tail_rec" => {
            if func.aux_calls.is_empty()
                || (!feat.has(Opcode::Call)
                    && !feat.has(Opcode::IndirectCall)
                    && !feat.has(Opcode::TailCall))
            {
                return true;
            }
            if feat.has_flag(F_HAS_TAIL_CALL_CANDIDATE) {
                return false;
            }
            !func
                .aux_calls
                .iter()
                .any(|cd| cd.funclet.is_none() && cd.target == CallTarget::Direct(func.id))
        }
        "switch-bit-test" => {
            if !cfg.level.is_optimized() || cfg.level == OptLevel::MinSize {
                return true;
            }
            if feat.has(Opcode::Switch) {
                return false;
            }
            !(feat.block_count >= 2
                && feat.has_flag(F_BRANCH_OF_OR)
                && feat.has(Opcode::ICmp)
                && analyses.has_rpo_back_edge(func))
        }
        "merge-cold-panics" => {
            matches!(cfg.level, OptLevel::None | OptLevel::Less)
                || (!(feat.has(Opcode::Sub) && feat.has(Opcode::ICmp))
                    && (feat.block_count <= 2
                        || (!feat.has_flag(F_TRAP_OR_UNREACH_GE2) && !feat.has_flag(F_RESUME_GE2))
                        || (!feat.has_flag(F_RESUME_GE2) && !feat.has(Opcode::Call))))
        }
        "fill-memset" => {
            feat.block_count < 3
                || !feat.has_flag(F_NON_VOLATILE_STORE | F_NON_VOLATILE_MEMCPY)
                || !analyses.has_rpo_back_edge(func)
        }
        "licm" => feat.block_count < 2 || !analyses.has_rpo_back_edge(func),
        "loop-rotate" => {
            !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
                || feat.block_count < 3
                || (cfg.level != OptLevel::Aggressive && !feat.has(Opcode::Jump))
                || !analyses.has_rpo_back_edge(func)
        }
        "prefix-scan" => {
            feat.block_count < 2
                || func.name.ends_with(".__wz_v3")
                || func.name.ends_with(".__wz_v2")
                || !feat.has_flag(F_SELECT_OF_ICMP)
                || (!feat.has(Opcode::Load) && !feat.has(Opcode::Add))
                || !analyses.has_rpo_back_edge(func)
        }
        "byte-reductions" => {
            feat.block_count < 2
                || func.name.ends_with(".__wz_v3")
                || (!feat.has(Opcode::Popcnt) && !feat.has_flag(F_BYTE_LOAD))
                || !analyses.has_rpo_back_edge(func)
        }
        "x86-vec-ext" => {
            feat.block_count < 2
                || func.name.ends_with(".__wz_v3")
                || cfg.target.target.arch != Arch::X86_64
                || !cfg.level.allows_wide_vectorization()
                || !analyses.has_rpo_back_edge(func)
        }
        "range-inclusive-opt" => {
            !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
                || feat.block_count < 3
                || !analyses.has_rpo_back_edge(func)
        }
        "tiny-const-loop-unroll" => {
            feat.block_count < 3
                || func.name.ends_with(".__wz_v3")
                || !feat.has_flag(F_TINY_UNROLL_PHI)
                || !analyses.has_rpo_back_edge(func)
        }
        "small-const-loop-unroll" => {
            cfg.level != OptLevel::Aggressive
                || func.meta.cold
                || feat.block_count < 3
                || func.name.ends_with(".__wz_v3")
                || !feat.has_flag(F_CONST_ICMP)
                || !analyses.has_rpo_back_edge(func)
        }
        "simd-loop-vec" => {
            feat.block_count < 2
                || func.name.ends_with(".__wz_v3")
                || !feat.has_flag(F_INT_LOAD)
                || !feat.has_any_bits(SIMD_LOOP_SECONDARY_MASK)
                || !analyses.has_rpo_back_edge(func)
        }
        "scan-unroll" => {
            feat.block_count < 3
                || func.name.ends_with(".__wz_v3")
                || !feat.has_flag(F_BYTE_LOAD)
                || (!feat.has(Opcode::Branch) && !feat.has(Opcode::Switch))
                || !analyses.has_rpo_back_edge(func)
        }
        "const-rodata-scan-fold" => {
            !has_module
                || feat.block_count < 3
                || func.name.ends_with(".__wz_v3")
                || !feat.has_flag(F_BYTE_LOAD)
                || (!feat.has(Opcode::Branch) && !feat.has(Opcode::Switch))
                || !analyses.has_rpo_back_edge(func)
        }
        "loop-bce-version" => {
            if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
                || optimize_for_size(cfg.level)
                || feat.block_count < 3
            {
                return true;
            }
            let simd_o3_ext = cfg.level == OptLevel::Aggressive
                && matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
                && cfg.target.target.max_simd_width().bytes() >= 16
                && feat.block_count >= 6;
            if !simd_o3_ext
                && (!feat.has(Opcode::ICmp)
                    || (!feat.has(Opcode::Unreachable)
                        && !feat.has(Opcode::Trap)
                        && !feat.has(Opcode::Invoke)))
            {
                return true;
            }
            !analyses.has_rpo_back_edge(func)
        }
        "swar-to-simd" => {
            if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
                || optimize_for_size(cfg.level)
                || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
            {
                return true;
            }
            if cfg.target.target.arch == Arch::AArch64 && !func.aux_asm.is_empty() {
                return false;
            }
            if cfg.level == OptLevel::Aggressive
                && matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
                && has_module
                && !func.aux_calls.is_empty()
                && (feat.has(Opcode::Call) || feat.has(Opcode::Invoke))
            {
                return false;
            }
            if feat.block_count < 3 {
                return true;
            }
            if feat.block_count >= 4 && feat.has(Opcode::Ctz) && feat.has(Opcode::VecExtractLane) {
                return false;
            }
            if !analyses.has_rpo_back_edge(func) {
                return true;
            }
            if !func.meta.cold
                && (feat.has_flag(F_BYTE_LOAD) || feat.has(Opcode::Popcnt))
            {
                return false;
            }
            feat.block_count < 4
                || !func
                    .aux_consts
                    .iter()
                    .any(|c| matches!(*c, ConstData::Int(v) if (v as u64) == 0x8080_8080_8080_8080))
        }
        "buffer-append-batch" => {
            !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
                || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
                || func.insts.len() < 4
                || !feat.has_flag(F_TWO_NV_I8_STORES)
        }
        "narrow-copies" => {
            cfg.level == OptLevel::None
                || (!feat.has_flag(F_NON_VOLATILE_MEMCPY)
                    && !(feat.has_flag(F_NON_VOLATILE_STORE) && feat.has_flag(F_NON_VOLATILE_LOAD)))
        }
        "load-join" => {
            matches!(cfg.level, OptLevel::None | OptLevel::Less)
                || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
                || func.insts.len() < 4
                || !feat.has_flag(F_TWO_NV_NARROW_LOADS)
                || (!feat.has(Opcode::Or)
                    && !feat.has(Opcode::Add)
                    && !(feat.block_count >= 3
                        && feat.has(Opcode::Branch)
                        && feat.has(Opcode::ICmp)))
        }
        "carried-values" => !feat.has_flag(F_SELECT_OF_ICMP),
        "memcmp-inline" => {
            !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
                || optimize_for_size(cfg.level)
                || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
                || func.meta.cold
                || func.aux_calls.is_empty()
                || !has_module
                || !feat.has(Opcode::Call)
        }
        "heap-opt" => {
            if cfg.level != OptLevel::Aggressive || optimize_for_size(cfg.level) || !has_module {
                return true;
            }
            let can_rev_index =
                feat.block_count >= 3 && feat.has(Opcode::Branch) && feat.has(Opcode::ICmp);
            func.aux_calls.is_empty() && !can_rev_index
        }
        "cold-slot-promote" => {
            cfg.level != OptLevel::Aggressive
                || optimize_for_size(cfg.level)
                || func.aux_calls.is_empty()
                || !has_module
                || feat.slot_count == 0
                || !feat.has(Opcode::AddrOfSlot)
                || !func.slots.iter().any(|s| (2..=128).contains(&s.size))
        }
        "narrow-loop-array" => {
            cfg.level != OptLevel::Aggressive
                || optimize_for_size(cfg.level)
                || feat.block_count < 2
                || func.aux_calls.is_empty()
                || !has_module
                || !analyses.has_rpo_back_edge(func)
        }
        "soa-array-pack" => {
            cfg.level != OptLevel::Aggressive
                || optimize_for_size(cfg.level)
                || func.aux_calls.len() < 2
                || !has_module
                || !feat.has(Opcode::PtrOffset)
                || !feat.has_flag(F_NON_VOLATILE_LOAD)
                || !feat.has_flag(F_NON_VOLATILE_STORE)
        }
        "quad-heap" => {
            cfg.level != OptLevel::Aggressive
                || optimize_for_size(cfg.level)
                || feat.block_count < 6
                || func.aux_calls.is_empty()
                || !has_module
                || !feat.has(Opcode::LShr)
                || !feat.has(Opcode::Shl)
                || !feat.has(Opcode::PtrOffset)
                || !feat.has_flag(F_NON_VOLATILE_LOAD)
                || !feat.has_flag(F_NON_VOLATILE_STORE)
                || !analyses.has_rpo_back_edge(func)
        }
        "str-len-switch" => {
            !cfg.level.is_optimized()
                || feat.block_count < 12
                || !feat.has_flag(F_EQ_CONST_BRANCH_GE6)
        }
        "fp-loops" => {
            cfg.level != OptLevel::Aggressive
                || !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
                || func.meta.cold
                || feat.block_count < 3
                || !analyses.has_rpo_back_edge(func)
        }
        "slp-vectorize" => {
            optimize_for_size(cfg.level)
                || matches!(cfg.level, OptLevel::None | OptLevel::Less)
                || !feat.has_flag(F_SLP_CANDIDATE)
        }
        "sink-cold-defs" => {
            let is_opt_speed = matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive);
            let gpr_min_insts: u32 = match cfg.target.target.arch {
                Arch::AArch64 => 22,
                Arch::X86_64 => 15,
                Arch::Wasm32 => u32::MAX,
            };
            if feat.block_count == 1 {
                !is_opt_speed
                    || (!feat.has(Opcode::PtrOffset) && feat.max_block_insts < gpr_min_insts)
            } else if !is_opt_speed {
                let has_addr = feat.has(Opcode::PtrOffset)
                    || feat.has(Opcode::AddrOfGlobal)
                    || feat.has(Opcode::AddrOfSlot);
                !has_addr && !analyses.has_rpo_back_edge(func)
            } else {
                false
            }
        }
        "materialize-cold-blocks" => {
            if !cfg.cold_tier_enabled
                || !cfg.level.is_optimized()
                || func.meta.cold
                || feat.block_count <= 1
            {
                return true;
            }
            if !feat.has_flag(F_HAS_COLD_BLOCK | F_HAS_COLD_OR_EH_REGION | F_HAS_NORETURN_ASM)
                && func.branch_weights.is_empty()
                && func.pgo_entry_count.is_none()
                && !feat.has_any_bits(COLD_TRIGGER_OPS_MASK)
                && analyses.cfg_is_all_reachable(feat.block_count as usize)
            {
                return true;
            }
            false
        }
        _ => false,
    }
}

/// Conservative O(F) fast-reject oracle for whole-module passes that can skip building
/// module-wide analyses (`CallGraph`, `effects`) when no function in `module` is eligible.
pub(crate) fn can_skip_module_pass(
    pass_name: &str,
    module: &Module,
    cfg: &OptPipelineConfig,
    cache: &AnalysisCache,
) -> bool {
    match pass_name {
        "inline" => {
            if cfg.level == OptLevel::None || module.functions.is_empty() {
                return true;
            }
            let any_direct_defined = module.functions.iter().any(|f| {
                f.aux_calls.iter().any(|cd| {
                    matches!(
                        cd.target,
                        CallTarget::Direct(cid)
                            if matches!(
                                module.func_index.get(cid.index()),
                                Some(FuncEntry::Defined(_))
                            )
                    )
                })
            });
            if any_direct_defined {
                return false;
            }
            // On AArch64 and x86-64 `-O3`, `InlinePass` runs `reuse::packed::run` on functions with
            // `VecExtractLane` even without direct defined calls.
            if cfg.level == OptLevel::Aggressive
                && matches!(module.target.arch, Arch::AArch64 | Arch::X86_64)
            {
                module.functions.iter().all(|f| {
                    cache
                        .func_features_if_cached(f.id)
                        .is_some_and(|ft| !ft.has(Opcode::VecExtractLane))
                })
            } else {
                true
            }
        }
        "invoke-to-call" => {
            if matches!(cfg.level, OptLevel::None | OptLevel::Less) || module.functions.is_empty() {
                return true;
            }
            module.functions.iter().all(|f| {
                cache
                    .func_features_if_cached(f.id)
                    .is_some_and(|ft| !ft.has(Opcode::Invoke))
            })
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig};
    use wz_ir::{CallingConv, ModuleBuilder, Signature};
    use wz_target::TargetSpec;

    #[test]
    fn tail_rec_not_skipped_for_indirect_call_return() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "wake_thunk",
            vec![TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let bb = fb.create_block();
        fb.switch_to_block(bb);
        let fptr = fb.param(0);
        let arg = fb.param(1);
        let sig = Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust);
        fb.indirect_call(fptr, sig, &[arg], None, None);
        fb.ret(&[]);
        fb.finish();
        let module = mb.finish();
        let func = module.defined_func(fid).unwrap();
        let mut analyses = FunctionAnalysisCache::default();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        assert!(
            !can_skip_pass("tail_rec", func, &mut analyses, true, &cfg),
            "IndirectCall followed by Return must not be skipped by tail_rec fast-reject"
        );
    }
}
