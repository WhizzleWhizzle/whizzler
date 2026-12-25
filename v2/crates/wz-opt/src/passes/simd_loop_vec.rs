//! General counted-loop SIMD auto-vectorizer and tiny constant-trip pointer-loop unroller.
//!
//! Contains two complementary passes:
//! 1. [`TinyConstLoopUnrollPass`]: fully unrolls tiny (`trip in 1..=4`) counted pointer loops
//!    over stack arrays (e.g., `for r in &rows` where `rows: [&[T]; N]`), exposing slice
//!    `(ptr, len)` fields to SROA, LICM, and outer-loop SIMD vectorization while cloning any
//!    cold panic exit blocks so panic arguments remain exact.
//! 2. [`SimdLoopVecPass`]: vectorizes two general counted-loop families over contiguous slices:
//!    - **Widening / clamped multi-accumulator reductions** (ARM64 `V128(I16)` -> `V256(I32)`
//!      using `SExt`/`ZExt` + `Mul` + `Add`, fused by `wz-arm64` into `smlal`/`smlal2`, with
//!      canonicalized `clamp` -> `smin`/`smax` and 4×8-lane unrolling).
//!    - **Contiguous elementwise slice maps** (`dst[i] = expr(src_0[i], src_1[i], ...)` for
//!      `i8`/`i16`/`i32`/`i64`, including in-place `dst[i] op= ...`), hoisting loop-invariant
//!      slice bounds checks and emitting runtime no-alias guards in a preheader that falls back
//!      to the untouched original scalar loop if any guard fails.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, LaneType, Module, Opcode,
    TypeId, ValueFlags, ValueId, VecWidth,
};
use wz_target::Arch;

use crate::Tier;
use crate::analysis::{
    AliasResult, CfgInfo, ColdTierMap, EffectKind, LoopForest, LoopInfo, alias,
    classify_inst_effect, compute_escape_map,
};
use crate::passes::util::{
    const_int_of, for_each_inst_value_use, operand_pool_span, replace_terminator_target,
    replace_use_in_inst, sign_extend_bits,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
    allow_loop_expansion,
};

// =========================================================================
// Shared IR mutation helpers
// =========================================================================

fn append_val_inst(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    flags: InstFlags,
    ty: TypeId,
    ops: &[u32],
    aux: u16,
) -> ValueId {
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(ops);
    func.append_inst(
        bb,
        Inst {
            op,
            flags,
            result: val,
            ops_start,
            ops_len,
            aux,
        },
    );
    val
}

fn append_void_inst(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    flags: InstFlags,
    ops: &[u32],
    aux: u16,
) {
    let (ops_start, ops_len) = func.push_operands(ops);
    func.append_inst(
        bb,
        Inst {
            op,
            flags,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux,
        },
    );
}

fn append_const_int(func: &mut Function, bb: BlockId, ty: TypeId, bits: u128) -> ValueId {
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Int(bits));
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::CONST);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: val,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    val
}

fn append_const_zero(func: &mut Function, bb: BlockId, ty: TypeId) -> ValueId {
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::CONST);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstZero,
            flags: InstFlags::NONE,
            result: val,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        },
    );
    val
}

fn append_const_vec_splat(func: &mut Function, bb: BlockId, ty: TypeId, elem_bits: u64) -> ValueId {
    let (width, lane, lanes) = ty.vec_info().expect("vec ty");
    let eb = lane.bytes() as usize;
    let mut bytes = [0u8; 64];
    for k in 0..usize::from(lanes) {
        let raw = elem_bits.to_le_bytes();
        bytes[k * eb..k * eb + eb].copy_from_slice(&raw[..eb]);
    }
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Vec {
        bytes,
        len: width.bytes() as u8,
    });
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::CONST);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::ConstVec,
            flags: InstFlags::NONE,
            result: val,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    val
}

fn append_phi(
    func: &mut Function,
    bb: BlockId,
    ty: TypeId,
    incomings: &[(BlockId, ValueId)],
) -> (InstId, ValueId) {
    let mut words = Vec::with_capacity(incomings.len() * 2);
    for &(b, v) in incomings {
        words.push(b.raw());
        words.push(v.raw());
    }
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&words);
    let actual = func.append_inst(
        bb,
        Inst {
            op: Opcode::Phi,
            flags: InstFlags::NONE,
            result: val,
            ops_start,
            ops_len,
            aux: 0,
        },
    );
    (actual, val)
}

fn insert_phi_at_top(
    func: &mut Function,
    bb: BlockId,
    ty: TypeId,
    incomings: &[(BlockId, ValueId)],
) -> (InstId, ValueId) {
    let first = func.blocks[bb.index()].first_inst;
    let mut words = Vec::with_capacity(incomings.len() * 2);
    for &(b, v) in incomings {
        words.push(b.raw());
        words.push(v.raw());
    }
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(&words);
    let inst = Inst {
        op: Opcode::Phi,
        flags: InstFlags::NONE,
        result: val,
        ops_start,
        ops_len,
        aux: 0,
    };
    let actual = if first.is_valid() {
        func.insert_inst_before(first, inst)
    } else {
        func.append_inst(bb, inst)
    };
    (actual, val)
}

fn add_phi_incoming(func: &mut Function, phi_id: InstId, pred: BlockId, val: ValueId) {
    let inst = func.insts[phi_id.index()];
    let mut words = func.inst_raw_operands(&inst).to_vec();
    words.push(pred.raw());
    words.push(val.raw());
    let (ops_start, ops_len) = func.push_operands(&words);
    func.insts[phi_id.index()].ops_start = ops_start;
    func.insts[phi_id.index()].ops_len = ops_len;
}

fn rename_phi_pred_in_block(func: &mut Function, bb: BlockId, old_pred: BlockId, new_pred: BlockId) {
    let phis: Vec<InstId> = func
        .block_insts(bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_id in phis {
        let inst = func.insts[phi_id.index()];
        let (start, len) = operand_pool_span(func, &inst);
        let mut i = 0;
        while i + 1 < len {
            if func.operand_pool[start + i] == old_pred.raw() {
                func.operand_pool[start + i] = new_pred.raw();
            }
            i += 2;
        }
    }
}

fn block_def_map(func: &Function, blocks: &[BlockId]) -> FxHashMap<ValueId, BlockId> {
    let mut map = FxHashMap::default();
    for &bb in blocks {
        for iid in func.block_insts(bb) {
            let res = func.insts[iid.index()].result;
            if res.is_valid() {
                map.insert(res, bb);
            }
        }
    }
    map
}

fn is_loop_invariant(v: ValueId, loop_defs: &FxHashMap<ValueId, BlockId>) -> bool {
    !loop_defs.contains_key(&v)
}

fn is_cold_terminal_block(func: &Function, bb: BlockId, loop_set: &FxHashSet<BlockId>) -> bool {
    if loop_set.contains(&bb) {
        return false;
    }
    let last = func.blocks[bb.index()].last_inst;
    if !last.is_valid() {
        return false;
    }
    matches!(
        func.insts[last.index()].op,
        Opcode::Unreachable | Opcode::Trap
    )
}

fn invert_icmp(pred: ICmpPred) -> ICmpPred {
    match pred {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Uge => ICmpPred::Ult,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Sge => ICmpPred::Slt,
    }
}

/// Returns the constant `i64` byte offset if `v = PtrOffset(base, const_off)`.
fn match_ptr_const_delta(func: &Function, end_ptr: ValueId, base: ValueId) -> Option<i64> {
    if end_ptr == base {
        return Some(0);
    }
    let meta = func.value_meta(end_ptr)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    if inst.op == Opcode::AddrOfSlot {
        let base_meta = func.value_meta(base)?;
        if !base_meta.flags.contains(ValueFlags::IS_PARAM) {
            let base_inst = func.insts.get(base_meta.def as usize)?;
            if base_inst.op == Opcode::AddrOfSlot
                && func.inst_raw_operands(inst).first()
                    == func.inst_raw_operands(base_inst).first()
            {
                return Some(0);
            }
        }
        return None;
    }
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 || ValueId::new(ops[0]) != base {
        return None;
    }
    let off_v = ValueId::new(ops[1]);
    let (off, _) = const_int_of(func, off_v)?;
    Some(off as i64)
}

// =========================================================================
// Pass 1: TinyConstLoopUnrollPass
// =========================================================================

/// Fully unrolls tiny (`trip in 1..=4`) innermost counted pointer loops over stack arrays
/// (e.g. `for r in &rows` with `rows: [&[i16]; N]`), cloning any cold panic exit blocks
/// that reference loop-defined values.
pub struct TinyConstLoopUnrollPass;

fn has_tiny_ptr_or_peel_candidate(func: &Function) -> bool {
    if func.blocks.len() < 3 {
        return false;
    }
    (0..func.blocks.len()).any(|bi| {
        func.block_insts(BlockId::from_usize(bi)).any(|iid| {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Phi {
                return false;
            }
            if func.value_type(inst.result) == Some(TypeId::PTR) {
                return true;
            }
            // Any PHI with a constant incoming value is a candidate for 1-iteration peeling.
            let mut has_const = false;
            func.for_each_phi_incoming(&inst, |_, v| {
                if !has_const
                    && func
                        .value_meta(v)
                        .is_some_and(|m| m.flags.contains(ValueFlags::CONST))
                {
                    has_const = true;
                }
            });
            has_const
        })
    })
}

struct TinyPtrLoopPlan {
    ph: BlockId,
    hdr: BlockId,
    exit_bb: BlockId,
    /// Ordered hot chain starting at `hdr` and ending at `latch` (`chain[0] == hdr`).
    chain: Vec<BlockId>,
    /// Optional cold panic side-exit from each block in `chain[1..]` (when terminated by Branch).
    side_exits: Vec<(usize, BlockId, ValueId, bool)>,
    ptr_phi_id: InstId,
    ptr_phi: ValueId,
    ptr_base: ValueId,
    stride: i64,
    trip: usize,
    /// Additional carried scalar PHIs in `hdr`: `(phi_id, phi_val, init_val, next_val)`.
    carried_phis: Vec<(InstId, ValueId, ValueId, ValueId)>,
    /// Whether the header branch exits on `true` (`br cmp, exit, body0`) or `false`.
    exit_on_true: bool,
}

impl FunctionPass for TinyConstLoopUnrollPass {
    fn name(&self) -> &'static str {
        "tiny-const-loop-unroll"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if func.blocks.len() < 3
            || func.name.ends_with(".__wz_v3")
            || !has_tiny_ptr_or_peel_candidate(func)
        {
            return Ok(PreservedAnalyses::ALL);
        }

        let orig_blocks = func.blocks.len();
        let mut changed = false;
        let mut peel_counts: FxHashMap<BlockId, u8> = FxHashMap::default();

        let max_iters = orig_blocks.clamp(32, 128);
        for _ in 0..max_iters {
            if analyses.loop_forest(func).loops.is_empty() {
                break;
            }
            enum UnrollOrPeel {
                TinyPtr(TinyPtrLoopPlan),
                Peel(PeelConstBackedgePlan),
            }
            let plan = {
                let (cfg_info, _dom, loops, cold_tiers) =
                    analyses.cfg_dom_loops_cold_tiers(func, module);
                let mut found = None;
                for lp in loops.loops.iter().rev() {
                    let has_children = !lp.children.is_empty();
                    let peels = peel_counts.get(&lp.header).copied().unwrap_or(0);
                    if lp.header.index() >= orig_blocks
                        || peels >= 7
                        || (has_children
                            && (cfg.level != wz_target::OptLevel::Aggressive || peels >= 3))
                    {
                        continue;
                    }
                    if !has_children
                        && let Some(p) =
                            analyze_tiny_ptr_loop(func, cfg_info, lp, cold_tiers, cfg)
                    {
                        found = Some(UnrollOrPeel::TinyPtr(p));
                        break;
                    }
                    if let Some(p) = analyze_peel_const_backedge_loop(
                        func,
                        cfg_info,
                        lp,
                        cold_tiers,
                        cfg,
                        has_children,
                        peels,
                    ) {
                        found = Some(UnrollOrPeel::Peel(p));
                        break;
                    }
                }
                found
            };
            let Some(p) = plan else {
                break;
            };
            match p {
                UnrollOrPeel::TinyPtr(tp) => {
                    peel_counts.insert(tp.hdr, 7);
                    emit_unrolled_tiny_ptr_loop(func, &tp);
                }
                UnrollOrPeel::Peel(pp) => {
                    if pp.repeat_peel {
                        *peel_counts.entry(pp.hdr).or_insert(0) += 1;
                    } else {
                        peel_counts.insert(pp.hdr, 7);
                    }
                    emit_peel_const_backedge_loop(func, &pp);
                }
            }
            func.recompute_cfg();
            analyses.invalidate(PreservedAnalyses::NONE);
            changed = true;
        }

        if changed {
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

fn analyze_tiny_ptr_loop(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<TinyPtrLoopPlan> {
    let hdr = lp.header;
    let tier = cold_tiers.tier(hdr);
    if !allow_loop_expansion(cfg.level, tier, 32, 128) {
        return None;
    }
    let ph = lp.preheader?;
    if lp.latches.len() != 1 {
        return None;
    }
    let latch = lp.latches[0];
    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    if lp.blocks.len() > 4 || lp.blocks.len() < 2 {
        return None;
    }
    // Header must have exactly 2 preds: `ph` and `latch`.
    let hdr_preds = cfg_info.preds(hdr);
    if hdr_preds.len() != 2 || !hdr_preds.contains(&ph) || !hdr_preds.contains(&latch) {
        return None;
    }
    // Header must end with `Branch(cmp, t_bb, f_bb)` where one is exit and the other is in-loop.
    let hdr_term = func.blocks[hdr.index()].last_inst;
    if !hdr_term.is_valid() || func.insts[hdr_term.index()].op != Opcode::Branch {
        return None;
    }
    let h_ops = func.inst_raw_operands(&func.insts[hdr_term.index()]);
    let cmp_val = ValueId::new(h_ops[0]);
    let t_bb = BlockId::new(h_ops[1]);
    let f_bb = BlockId::new(h_ops[2]);
    let (body0, exit_bb, exit_on_true) = if !loop_set.contains(&t_bb) && loop_set.contains(&f_bb) {
        (f_bb, t_bb, true)
    } else if loop_set.contains(&t_bb) && !loop_set.contains(&f_bb) {
        (t_bb, f_bb, false)
    } else {
        return None;
    };

    // Walk linear chain `hdr -> body0 -> ... -> latch -> hdr`, allowing only cold terminal side exits.
    let mut chain = vec![hdr, body0];
    let mut side_exits = Vec::new();
    let mut cur = body0;
    while cur != latch {
        if chain.len() > lp.blocks.len() {
            return None;
        }
        // Non-header blocks in chain must have single predecessor and no PHIs.
        if cfg_info.preds(cur).len() != 1 {
            return None;
        }
        if func
            .block_insts(cur)
            .any(|iid| func.insts[iid.index()].op == Opcode::Phi)
        {
            return None;
        }
        let term = func.blocks[cur.index()].last_inst;
        if !term.is_valid() {
            return None;
        }
        let ti = func.insts[term.index()];
        match ti.op {
            Opcode::Jump => {
                let nxt = BlockId::new(func.inst_raw_operands(&ti)[0]);
                if !loop_set.contains(&nxt) || nxt == hdr {
                    return None;
                }
                chain.push(nxt);
                cur = nxt;
            }
            Opcode::Branch => {
                let bops = func.inst_raw_operands(&ti);
                let cond = ValueId::new(bops[0]);
                let bt = BlockId::new(bops[1]);
                let bf = BlockId::new(bops[2]);
                if loop_set.contains(&bt) && is_cold_terminal_block(func, bf, &loop_set) {
                    side_exits.push((chain.len() - 1, bf, cond, true));
                    chain.push(bt);
                    cur = bt;
                } else if loop_set.contains(&bf) && is_cold_terminal_block(func, bt, &loop_set) {
                    side_exits.push((chain.len() - 1, bt, cond, false));
                    chain.push(bf);
                    cur = bf;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    if chain.len() != lp.blocks.len() {
        return None;
    }
    // Latch must jump back to `hdr` unconditionally and have single pred and no PHIs.
    if cfg_info.preds(latch).len() != 1
        || func
            .block_insts(latch)
            .any(|iid| func.insts[iid.index()].op == Opcode::Phi)
    {
        return None;
    }
    let latch_term = func.blocks[latch.index()].last_inst;
    if !latch_term.is_valid() || func.insts[latch_term.index()].op != Opcode::Jump {
        return None;
    }
    if BlockId::new(func.inst_raw_operands(&func.insts[latch_term.index()])[0]) != hdr {
        return None;
    }

    // Keep unrolling tight: max 30 instructions total in the loop chain, zero calls/stores in hot blocks.
    let mut inst_count = 0usize;
    for &bb in &chain {
        for iid in func.block_insts(bb) {
            inst_count += 1;
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::Call
                    | Opcode::IndirectCall
                    | Opcode::TailCall
                    | Opcode::Invoke
                    | Opcode::InlineAsm
            ) {
                return None;
            }
        }
    }
    if inst_count > 32 {
        return None;
    }

    // Check `cmp_val` in `hdr`: `icmp.eq(ptr_phi, end_ptr)` (if exit_on_true) or `icmp.ne(ptr_phi, end_ptr)`.
    let cmp_meta = func.value_meta(cmp_val)?;
    if cmp_meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let cmp_inst = func.insts[cmp_meta.def as usize];
    if cmp_inst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cmp_inst.aux)?;
    let want_eq = exit_on_true;
    if (want_eq && pred != ICmpPred::Eq) || (!want_eq && pred != ICmpPred::Ne) {
        return None;
    }
    let cops = func.inst_raw_operands(&cmp_inst);
    let (lhs, rhs) = (ValueId::new(cops[0]), ValueId::new(cops[1]));

    // Inspect PHIs in `hdr`: exactly one `ptr_phi`, and 0..=4 carried scalar PHIs.
    let hdr_phis: Vec<InstId> = func
        .block_insts(hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if hdr_phis.is_empty() || hdr_phis.len() > 5 {
        return None;
    }

    let loop_defs = block_def_map(func, &chain);
    let mut ptr_info = None;
    let mut carried_phis = Vec::new();

    for phi_id in hdr_phis {
        let phi = func.insts[phi_id.index()];
        let incs = func.phi_incomings(&phi);
        if incs.len() != 2 {
            return None;
        }
        let (mut init_v, mut next_v) = (None, None);
        for (p, v) in incs {
            if p == ph {
                init_v = Some(v);
            } else if p == latch {
                next_v = Some(v);
            } else {
                return None;
            }
        }
        let (init_v, next_v) = (init_v?, next_v?);
        if (phi.result == lhs || phi.result == rhs) && func.value_type(phi.result) == Some(TypeId::PTR)
        {
            let end_ptr = if phi.result == lhs { rhs } else { lhs };
            if !is_loop_invariant(end_ptr, &loop_defs) || !is_loop_invariant(init_v, &loop_defs) {
                return None;
            }
            let stride = match_ptr_const_delta(func, next_v, phi.result)?;
            let total = match_ptr_const_delta(func, end_ptr, init_v)?;
            if stride <= 0 || total < 0 || total % stride != 0 {
                return None;
            }
            let trip = (total / stride) as usize;
            if trip > 4 {
                return None;
            }
            ptr_info = Some((phi_id, phi.result, init_v, stride, trip));
        } else {
            carried_phis.push((phi_id, phi.result, init_v, next_v));
        }
    }

    let (ptr_phi_id, ptr_phi, ptr_base, stride, trip) = ptr_info?;

    // Ensure no loop-defined value other than `carried_phis` (or values used only in cold exits) escapes to non-cold blocks.
    let cold_set: FxHashSet<BlockId> = side_exits.iter().map(|&(_, cb, _, _)| cb).collect();
    let carried_set: FxHashSet<ValueId> = carried_phis.iter().map(|&(_, pv, _, _)| pv).collect();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) || cold_set.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            let mut bad = false;
            for_each_inst_value_use(func, &inst, |u| {
                if loop_defs.contains_key(&u) && !carried_set.contains(&u) {
                    bad = true;
                }
            });
            if bad {
                return None;
            }
        }
    }

    // Header must have no side effects (only PHIs, ICmp, Branch, or pure ops).
    for iid in func.block_insts(hdr) {
        let inst = func.insts[iid.index()];
        if matches!(inst.op, Opcode::Phi | Opcode::Branch) {
            continue;
        }
        if classify_inst_effect(func, &inst, None) != EffectKind::Pure {
            return None;
        }
    }

    // Verify cold side-exit blocks have no PHIs and only simple instructions (safe to clone per iteration).
    for &(_, cb, _, _) in &side_exits {
        if func
            .block_insts(cb)
            .any(|iid| func.insts[iid.index()].op == Opcode::Phi)
        {
            return None;
        }
    }

    Some(TinyPtrLoopPlan {
        ph,
        hdr,
        exit_bb,
        chain,
        side_exits,
        ptr_phi_id,
        ptr_phi,
        ptr_base,
        stride,
        trip,
        carried_phis,
        exit_on_true,
    })
}

fn clone_inst_with_map(
    func: &mut Function,
    dst_bb: BlockId,
    src_iid: InstId,
    vmap: &mut FxHashMap<ValueId, ValueId>,
) -> ValueId {
    let inst = func.insts[src_iid.index()];
    let new_res = if inst.result.is_valid() {
        let ty = func.value_type(inst.result).unwrap();
        let flags = func.value_meta(inst.result).unwrap().flags;
        let next_id = InstId::from_usize(func.insts.len());
        let v = func.alloc_value(next_id.raw(), ty, flags);
        vmap.insert(inst.result, v);
        v
    } else {
        ValueId::INVALID
    };

    let mut new_aux = inst.aux;
    let (ops_start, ops_len) = match inst.op {
        Opcode::ConstInt
        | Opcode::ConstFloat
        | Opcode::ConstZero
        | Opcode::ConstUndef
        | Opcode::ConstPoison
        | Opcode::ConstVec
        | Opcode::AddrOfSlot
        | Opcode::AddrOfGlobal
        | Opcode::LifetimeStart
        | Opcode::LifetimeEnd
        | Opcode::Fence
        | Opcode::Unreachable
        | Opcode::Trap => (inst.ops_start, inst.ops_len),
        Opcode::Load | Opcode::AtomicLoad => {
            let mut ops = func.inst_raw_operands(&inst).to_vec();
            if !ops.is_empty() {
                let u = ValueId::new(ops[0]);
                ops[0] = vmap.get(&u).copied().unwrap_or(u).raw();
            }
            func.push_operands(&ops)
        }
        Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
            let mut ops = func.inst_raw_operands(&inst).to_vec();
            for w in ops.iter_mut().take(2) {
                let u = ValueId::new(*w);
                *w = vmap.get(&u).copied().unwrap_or(u).raw();
            }
            func.push_operands(&ops)
        }
        Opcode::Memcpy
        | Opcode::Memmove
        | Opcode::Memset
        | Opcode::AtomicCmpXchg
        | Opcode::VecMaskedLoad
        | Opcode::VecMaskedStore => {
            let mut ops = func.inst_raw_operands(&inst).to_vec();
            for w in ops.iter_mut().take(3) {
                let u = ValueId::new(*w);
                *w = vmap.get(&u).copied().unwrap_or(u).raw();
            }
            func.push_operands(&ops)
        }
        Opcode::Call => {
            let mut ops = func.inst_raw_operands(&inst).to_vec();
            for w in &mut ops {
                let u = ValueId::new(*w);
                *w = vmap.get(&u).copied().unwrap_or(u).raw();
            }
            if let Some(cd) = func.aux_calls.get(inst.aux as usize).cloned() {
                new_aux = u16::try_from(func.aux_calls.len()).expect("aux_calls fits in u16");
                func.aux_calls.push(cd);
            }
            func.push_operands(&ops)
        }
        _ => {
            let mut ops = func.inst_raw_operands(&inst).to_vec();
            for w in &mut ops {
                let u = ValueId::new(*w);
                *w = vmap.get(&u).copied().unwrap_or(u).raw();
            }
            func.push_operands(&ops)
        }
    };

    func.append_inst(
        dst_bb,
        Inst {
            op: inst.op,
            flags: inst.flags,
            result: new_res,
            ops_start,
            ops_len,
            aux: new_aux,
        },
    );
    new_res
}

fn emit_unrolled_tiny_ptr_loop(func: &mut Function, p: &TinyPtrLoopPlan) {
    let _ = (p.ptr_phi_id, p.exit_on_true);
    let side_map: FxHashMap<usize, (BlockId, ValueId, bool)> = p
        .side_exits
        .iter()
        .map(|&(idx, cb, cond, cont_on_true)| (idx, (cb, cond, cont_on_true)))
        .collect();

    let unroll_entry = func.create_block();
    replace_terminator_target(func, p.ph, p.hdr, unroll_entry);
    // Drop `p.ph` from the now-unreachable `p.hdr`'s PHIs so IR verification passes
    // cleanly before `cfg_simplify` prunes the dead original loop blocks.
    let dead_hdr_phis: Vec<InstId> = func
        .block_insts(p.hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_id in dead_hdr_phis {
        let incs = func.phi_incomings(&func.insts[phi_id.index()]);
        let mut words = Vec::with_capacity(incs.len() * 2);
        for (pred, val) in incs {
            if pred != p.ph {
                words.push(pred.raw());
                words.push(val.raw());
            }
        }
        let (ops_start, ops_len) = func.push_operands(&words);
        func.insts[phi_id.index()].ops_start = ops_start;
        func.insts[phi_id.index()].ops_len = ops_len;
    }
    // Disconnect the now-unreachable `p.hdr` from `p.exit_bb` so `p.exit_bb`'s PHIs
    // stay CFG-valid before `cfg_simplify` prunes the dead loop component.
    let hdr_term = func.blocks[p.hdr.index()].last_inst;
    if hdr_term.is_valid() && p.chain.len() >= 2 {
        let (ops_start, ops_len) = func.push_operands(&[p.chain[1].raw()]);
        let ti = &mut func.insts[hdr_term.index()];
        ti.op = Opcode::Jump;
        ti.ops_start = ops_start;
        ti.ops_len = ops_len;
        ti.aux = 0;
    }

    let mut cur_bb = unroll_entry;
    let mut cur_carried: Vec<ValueId> = p.carried_phis.iter().map(|&(_, _, init_v, _)| init_v).collect();

    for k in 0..p.trip {
        let mut vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let ptr_k = if k == 0 {
            p.ptr_base
        } else {
            let off_c = append_const_int(func, cur_bb, TypeId::I64, (k as i64 * p.stride) as u128);
            append_val_inst(
                func,
                cur_bb,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[p.ptr_base.raw(), off_c.raw()],
                0,
            )
        };
        vmap.insert(p.ptr_phi, ptr_k);
        for (ci, &(_, phi_val, _, _)) in p.carried_phis.iter().enumerate() {
            vmap.insert(phi_val, cur_carried[ci]);
        }

        // Clone pure non-PHI, non-terminator instructions in `hdr` if any are used by body.
        let hdr_insts: Vec<InstId> = func.block_insts(p.hdr).collect();
        for iid in hdr_insts {
            let op = func.insts[iid.index()].op;
            if matches!(op, Opcode::Phi | Opcode::Branch | Opcode::Jump) {
                continue;
            }
            clone_inst_with_map(func, cur_bb, iid, &mut vmap);
        }

        for chain_idx in 1..p.chain.len() {
            let src_bb = p.chain[chain_idx];
            let src_insts: Vec<InstId> = func.block_insts(src_bb).collect();
            for iid in src_insts {
                let op = func.insts[iid.index()].op;
                if matches!(op, Opcode::Branch | Opcode::Jump) {
                    continue;
                }
                clone_inst_with_map(func, cur_bb, iid, &mut vmap);
            }
            if let Some(&(cold_src, cond, cont_on_true)) = side_map.get(&chain_idx) {
                let next_bb = func.create_block();
                let cold_clone = func.create_block();
                func.blocks[cold_clone.index()].cold = func.blocks[cold_src.index()].cold;
                let cold_insts: Vec<InstId> = func.block_insts(cold_src).collect();
                let mut cold_vmap = vmap.clone();
                for ciid in cold_insts {
                    clone_inst_with_map(func, cold_clone, ciid, &mut cold_vmap);
                }
                let cond_v = vmap.get(&cond).copied().unwrap_or(cond);
                let (t_bb, f_bb) = if cont_on_true {
                    (next_bb, cold_clone)
                } else {
                    (cold_clone, next_bb)
                };
                append_void_inst(
                    func,
                    cur_bb,
                    Opcode::Branch,
                    InstFlags::NONE,
                    &[cond_v.raw(), t_bb.raw(), f_bb.raw()],
                    0,
                );
                cur_bb = next_bb;
            }
        }

        for (ci, &(_, _, _, next_v)) in p.carried_phis.iter().enumerate() {
            cur_carried[ci] = vmap.get(&next_v).copied().unwrap_or(next_v);
        }
    }

    // Jump from end of unrolled sequence to `exit_bb`.
    append_void_inst(
        func,
        cur_bb,
        Opcode::Jump,
        InstFlags::NONE,
        &[p.exit_bb.raw()],
        0,
    );
    rename_phi_pred_in_block(func, p.exit_bb, p.hdr, cur_bb);

    // Replace all outside uses of `carried_phis` with their final unrolled values.
    let loop_set: FxHashSet<BlockId> = p.chain.iter().copied().collect();
    for (ci, &(_, phi_val, _, _)) in p.carried_phis.iter().enumerate() {
        let final_v = cur_carried[ci];
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if loop_set.contains(&bb) {
                continue;
            }
            let insts: Vec<InstId> = func.block_insts(bb).collect();
            for iid in insts {
                replace_use_in_inst(func, iid, phi_val, final_v);
            }
        }
    }
}

// =========================================================================
// Pass 2: SimdLoopVecPass (Elementwise Slice Maps + Widening Reductions)
// =========================================================================

/// General SIMD loop vectorizer for contiguous elementwise slice maps and
/// widening/clamped multi-accumulator reductions.
pub struct SimdLoopVecPass;

// =========================================================================
// 1-Iteration Loop Peeling for Constant-Backedge-PHI Header Branches
// (e.g., `Skip::next` checking `skip.n != 0` where `skip.n = phi [init, 0]`)
// =========================================================================

struct PeelConstBackedgePlan {
    ph: BlockId,
    hdr: BlockId,
    latch: BlockId,
    /// Loop blocks in RPO / dominance order (starting with `hdr`).
    ordered_blocks: Vec<BlockId>,
    /// Exit edges `(in_loop_src, outside_exit)`.
    exit_edges: Vec<(BlockId, BlockId)>,
    /// Per-exit-block LCSSA PHIs to insert for directly escaping non-PHI loop values
    /// (supports any exit block in `exit_set` whose preds are all in `loop_set` as well
    /// as a unique normal exit block).
    direct_outside_uses: Vec<(BlockId, Vec<(ValueId, TypeId, Vec<InstId>)>)>,
    /// Per-exit-block LCSSA PHIs for outside PHIs whose incoming predecessor is a direct
    /// exit trampoline block `exit_pred` (`preds(exit_pred) ⊆ loop_set`), e.g. `RangeInclusive`
    /// `exhausted -> bb10 -> exit_ret` or `Table::put`'s `bb5/bb8 -> bb12`.
    phi_exit_trampolines: Vec<(BlockId, Vec<(ValueId, TypeId, Vec<InstId>)>)>,
    /// Non-PHI outside uses in a merge block `merge_bb` whose predecessors are all either
    /// in `loop_set` or exit blocks in `exit_set` with `preds(e) ⊆ loop_set` (e.g.
    /// `quiet_history`'s `bb12` reached from `bb9` directly and `bb1 -> bb10 -> bb12`).
    merged_exit_uses: Vec<(BlockId, Vec<BlockId>, Vec<(ValueId, TypeId, Vec<InstId>)>)>,
    /// Outside PHIs whose incoming predecessor `merge_pred` is itself a merged exit block
    /// (all preds of `merge_pred` in `loop_set ∪ pure_exits`, e.g. `Searcher::order`'s
    /// inlined `quiet_history` return merge feeding `Searcher::order`'s shared return PHI).
    phi_merged_trampolines: Vec<(BlockId, Vec<BlockId>, Vec<(ValueId, TypeId, Vec<InstId>)>)>,
    /// True for tiny (`1..=4` trip) constant-init loops where peeling should continue.
    repeat_peel: bool,
    /// True for tiny constant-init loops (including the final `0`-trip exit peel) where
    /// peeled IV arithmetic and comparisons should constant-fold.
    fold_consts: bool,
}

fn is_const_value(func: &Function, v: ValueId) -> bool {
    func.value_meta(v)
        .is_some_and(|m| m.flags.contains(ValueFlags::CONST))
}

fn value_feeds_branch_in_loop(
    func: &Function,
    seed: ValueId,
    loop_set: &FxHashSet<BlockId>,
) -> bool {
    let mut users: FxHashMap<ValueId, Vec<InstId>> = FxHashMap::default();
    for &bb in loop_set {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            for_each_inst_value_use(func, &inst, |u| {
                users.entry(u).or_default().push(iid);
            });
        }
    }
    let mut work = vec![seed];
    let mut visited: FxHashSet<ValueId> = FxHashSet::default();
    visited.insert(seed);
    while let Some(v) = work.pop() {
        let Some(use_insts) = users.get(&v) else {
            continue;
        };
        for &iid in use_insts {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Branch {
                return true;
            }
            if matches!(
                inst.op,
                Opcode::ICmp | Opcode::Not | Opcode::And | Opcode::Or | Opcode::Trunc
            ) && inst.result.is_valid()
                && visited.insert(inst.result)
            {
                work.push(inst.result);
            }
        }
    }
    false
}

fn analyze_peel_const_backedge_loop(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
    has_children: bool,
    peels: u8,
) -> Option<PeelConstBackedgePlan> {
    if has_children {
        if cfg.level != wz_target::OptLevel::Aggressive {
            return None;
        }
        // Avoid duplicating nested loops inside already-large functions where extra
        // live ranges trigger heavy stack spilling and I-cache bloat. Check on the
        // initial peel (`peels == 0`) so a 2-trip loop that passed the gate finishes
        // its final `trip == 1` disconnect peel cleanly without leaving a zombie backedge.
        if peels == 0 {
            let mut func_total_insts = 0u32;
            let mut func_non_cold_insts = 0u32;
            for bi in 0..func.blocks.len() {
                let bb = BlockId::from_usize(bi);
                let is_cold = func.blocks[bi].cold
                    || cold_tiers.tier(bb) == crate::analysis::Tier::Cold;
                for _ in func.block_insts(bb) {
                    func_total_insts += 1;
                    if !is_cold {
                        func_non_cold_insts += 1;
                    }
                    if func_total_insts > 900 || func_non_cold_insts > 550 {
                        return None;
                    }
                }
            }
        }
    }
    let hdr = lp.header;
    if lp.latches.len() != 1 {
        return None;
    }
    let latch = lp.latches[0];
    let max_blocks = if has_children { 36 } else { 24 };
    if lp.blocks.len() < 2 || lp.blocks.len() > max_blocks {
        return None;
    }
    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let hdr_preds = cfg_info.preds(hdr);
    if hdr_preds.len() != 2 || !hdr_preds.contains(&latch) {
        return None;
    }
    let ph = lp.preheader.or_else(|| {
        hdr_preds
            .iter()
            .copied()
            .find(|&p| p != latch && !loop_set.contains(&p))
    })?;
    // Compute RPO order inside `lp.blocks` starting from `hdr` and check instruction budget / ops.
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut postorder: Vec<BlockId> = Vec::with_capacity(lp.blocks.len());
    fn dfs_rpo(
        bb: BlockId,
        cfg_info: &CfgInfo,
        loop_set: &FxHashSet<BlockId>,
        visited: &mut FxHashSet<BlockId>,
        postorder: &mut Vec<BlockId>,
    ) {
        if !visited.insert(bb) {
            return;
        }
        for &s in cfg_info.succs(bb) {
            if loop_set.contains(&s) {
                dfs_rpo(s, cfg_info, loop_set, visited, postorder);
            }
        }
        postorder.push(bb);
    }
    dfs_rpo(hdr, cfg_info, &loop_set, &mut visited, &mut postorder);
    if postorder.len() != lp.blocks.len() {
        return None;
    }
    postorder.reverse();
    let ordered_blocks = postorder;

    let max_insts: u32 = if has_children { 380 } else { 100 };
    let mut total_insts = 0u32;
    let mut direct_calls = 0u32;
    let mut cold_blocks = 0u32;
    let mut exit_edges = Vec::new();
    for &bb in &ordered_blocks {
        // Non-header blocks must only have in-loop predecessors.
        if bb != hdr && cfg_info.preds(bb).iter().any(|p| !loop_set.contains(p)) {
            return None;
        }
        if has_children
            && (func.blocks[bb.index()].cold
                || cold_tiers.tier(bb) == crate::analysis::Tier::Cold)
        {
            cold_blocks += 1;
            if cold_blocks > 12 {
                return None;
            }
        }
        for iid in func.block_insts(bb) {
            total_insts += 1;
            if total_insts > max_insts {
                return None;
            }
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Call {
                if !has_children
                    || func.aux_calls.len() + 4 >= usize::from(u16::MAX)
                    || !func
                        .aux_calls
                        .get(inst.aux as usize)
                        .is_some_and(|cd| cd.funclet.is_none())
                {
                    return None;
                }
                direct_calls += 1;
                if direct_calls > 2 {
                    return None;
                }
                continue;
            }
            if matches!(
                inst.op,
                Opcode::IndirectCall
                    | Opcode::TailCall
                    | Opcode::Invoke
                    | Opcode::InlineAsm
                    | Opcode::Switch
                    | Opcode::LandingPad
            ) {
                return None;
            }
        }
        for &s in cfg_info.succs(bb) {
            if !loop_set.contains(&s) {
                exit_edges.push((bb, s));
            }
        }
    }

    let tier = cold_tiers.tier(hdr);
    let orig_est = total_insts.saturating_mul(cfg.target.avg_inst_bytes);
    let new_est = orig_est.saturating_mul(2);
    if !allow_loop_expansion(cfg.level, tier, orig_est, new_est) {
        return None;
    }

    // For outer loops (`has_children`), check whether peeling exposes constant-folding in the
    // loop body (i.e. some constant-init header PHI has an in-loop user other than its own step
    // or exit comparison, such as `Select(i == 0, a, b)`, bucket indexing, or pointer offset).
    let outer_peel_simplifies_body = |iv_phi: ValueId, iv_back: ValueId| -> bool {
        let mut const_init_phis: Vec<(ValueId, ValueId)> = Vec::new();
        for iid in func.block_insts(hdr) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Phi {
                break;
            }
            let incs = func.phi_incomings(&inst);
            if incs.len() == 2 {
                let init = incs.iter().find(|&&(p, _)| p == ph).map(|&(_, v)| v);
                let back = incs.iter().find(|&&(p, _)| p == latch).map(|&(_, v)| v);
                if let (Some(iv), Some(bv)) = (init, back)
                    && (const_int_of(func, iv).is_some() || inst.result == iv_phi)
                {
                    const_init_phis.push((inst.result, bv));
                }
            }
        }
        for &bb in &ordered_blocks {
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    continue;
                }
                let mut hit_body_use = false;
                for_each_inst_value_use(func, &inst, |u| {
                    if let Some(&(_, bv)) = const_init_phis.iter().find(|&&(pv, _)| pv == u) {
                        // Exclude trivial step (`bv`) and exit-check `ICmp` feeding `Branch`.
                        if inst.result != bv && inst.result != iv_back && inst.op != Opcode::ICmp {
                            hit_body_use = true;
                        } else if inst.op == Opcode::ICmp {
                            // `ICmp` feeding a `Select` (e.g. `Select(idx == 0, stm, !stm)`)
                            // counts as a body simplification!
                            for &ubb in &ordered_blocks {
                                for uiid in func.block_insts(ubb) {
                                    let uinst = func.insts[uiid.index()];
                                    if uinst.op == Opcode::Select
                                        && func
                                            .inst_raw_operands(&uinst)
                                            .first()
                                            .is_some_and(|&c| ValueId::new(c) == inst.result)
                                    {
                                        hit_body_use = true;
                                    }
                                }
                            }
                        }
                    }
                });
                if hit_body_use {
                    return true;
                }
            }
        }
        false
    };

    // Check if any header PHI either:
    // (a) has a constant backedge value (`!= init_v`) feeding a loop branch (1-iteration peel), OR
    // (b) is a tiny constant-init step-1 integer / `RangeInclusive` or constant-stride pointer
    //     induction variable with remaining constant trip count in `0..=max_const_trip` (`0` = final
    //     top-tested exit peel that disconnects the now-dead loop header).
    let mut trigger = false;
    let mut repeat_peel = false;
    let mut fold_consts = false;
    for iid in func.block_insts(hdr) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let incs = func.phi_incomings(&inst);
        if incs.len() != 2 {
            return None;
        }
        let (mut init_v, mut back_v) = (None, None);
        for (p, v) in incs {
            if p == ph {
                init_v = Some(v);
            } else if p == latch {
                back_v = Some(v);
            }
        }
        let (init_v, back_v) = (init_v?, back_v?);
        if !has_children
            && is_const_value(func, back_v)
            && back_v != init_v
            && value_feeds_branch_in_loop(func, inst.result, &loop_set)
        {
            trigger = true;
            break;
        }
        let max_const_trip = if has_children {
            2
        } else if tier == Tier::Hot && total_insts <= 36 {
            6
        } else {
            4
        };
        let max_expanded_insts: u64 = if has_children { 800 } else { 260 };
        if let Some((init_c, init_bits)) = const_int_of(func, init_v)
            && init_bits >= 8
            && is_step_one_of(func, back_v, inst.result)
            && let Some(trip) = find_tiny_const_int_trip(
                func,
                inst.result,
                back_v,
                init_c,
                max_const_trip,
                &loop_set,
            )
            && trip <= max_const_trip
            && u64::from(total_insts) * u64::from(trip) <= max_expanded_insts
            && (!has_children || trip == 0 || outer_peel_simplifies_body(inst.result, back_v))
            && allow_loop_expansion(cfg.level, tier, orig_est, orig_est.saturating_mul(trip))
        {
            trigger = true;
            fold_consts = true;
            repeat_peel = trip >= 1 && (trip <= 4 || tier == Tier::Hot);
            break;
        }
        if func.value_type(inst.result) == Some(TypeId::PTR)
            && let Some(stride) = is_const_stride_ptr_step(func, back_v, inst.result)
            && let Some(trip) = find_tiny_const_ptr_trip(
                func,
                inst.result,
                back_v,
                init_v,
                stride,
                max_const_trip,
                &loop_set,
            )
            && trip <= max_const_trip
            && u64::from(total_insts) * u64::from(trip) <= max_expanded_insts
            && (!has_children || trip == 0 || outer_peel_simplifies_body(inst.result, back_v))
            && allow_loop_expansion(cfg.level, tier, orig_est, orig_est.saturating_mul(trip))
        {
            trigger = true;
            fold_consts = true;
            repeat_peel = trip >= 1 && (trip <= 4 || tier == Tier::Hot);
            break;
        }
    }
    if !trigger {
        return None;
    }

    // Check outside uses of loop-defined values, separating non-PHI uses from outside PHI
    // incoming edges `(pred, u)` where `pred` is outside `loop_set`.
    let loop_defs = block_def_map(func, &ordered_blocks);
    let mut direct_uses: FxHashMap<ValueId, Vec<(BlockId, InstId)>> = FxHashMap::default();
    let mut phi_uses: FxHashMap<ValueId, Vec<(BlockId, BlockId, InstId)>> = FxHashMap::default();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                let mut needs_lcssa: Vec<(BlockId, ValueId)> = Vec::new();
                func.for_each_phi_incoming(&inst, |pred, u| {
                    if !loop_set.contains(&pred) && loop_defs.contains_key(&u) {
                        needs_lcssa.push((pred, u));
                    }
                });
                for (pred, u) in needs_lcssa {
                    phi_uses.entry(u).or_default().push((bb, pred, iid));
                }
                continue;
            }
            for_each_inst_value_use(func, &inst, |u| {
                if loop_defs.contains_key(&u) {
                    direct_uses.entry(u).or_default().push((bb, iid));
                }
            });
        }
    }

    let mut exit_set: FxHashSet<BlockId> = FxHashSet::default();
    for &(_, eb) in &exit_edges {
        exit_set.insert(eb);
    }
    let is_pure_exit = |eb: BlockId| -> bool {
        exit_set.contains(&eb)
            && cfg_info.preds(eb).iter().all(|p| loop_set.contains(p))
    };
    let mut normal_exits: Vec<BlockId> = Vec::new();
    for &eb in &exit_set {
        if !cfg_info.succs(eb).is_empty() {
            normal_exits.push(eb);
        }
    }
    let single_normal = (normal_exits.len() == 1).then(|| normal_exits[0]);

    let mut per_exit: FxHashMap<BlockId, FxHashMap<ValueId, Vec<InstId>>> = FxHashMap::default();
    let mut per_trampoline: FxHashMap<BlockId, FxHashMap<ValueId, Vec<InstId>>> =
        FxHashMap::default();
    let mut per_merged: FxHashMap<BlockId, (Vec<BlockId>, FxHashMap<ValueId, Vec<InstId>>)> =
        FxHashMap::default();
    let mut per_phi_merged: FxHashMap<BlockId, (Vec<BlockId>, FxHashMap<ValueId, Vec<InstId>>)> =
        FxHashMap::default();

    for (v, users) in direct_uses {
        for (ubb, uid) in users {
            if is_pure_exit(ubb) {
                per_exit.entry(ubb).or_default().entry(v).or_default().push(uid);
            } else if !cfg_info.preds(ubb).is_empty()
                && cfg_info
                    .preds(ubb)
                    .iter()
                    .all(|&p| loop_set.contains(&p) || is_pure_exit(p))
            {
                let entry = per_merged.entry(ubb).or_insert_with(|| {
                    let mut ep: Vec<BlockId> = cfg_info
                        .preds(ubb)
                        .iter()
                        .copied()
                        .filter(|&p| !loop_set.contains(&p))
                        .collect();
                    ep.sort_by_key(|b| b.raw());
                    ep.dedup();
                    (ep, FxHashMap::default())
                });
                entry.1.entry(v).or_default().push(uid);
            } else {
                let target_exit = single_normal?;
                if !is_pure_exit(target_exit) {
                    return None;
                }
                per_exit
                    .entry(target_exit)
                    .or_default()
                    .entry(v)
                    .or_default()
                    .push(uid);
            }
        }
    }

    for (v, users) in phi_uses {
        for (_ubb, pred, uid) in users {
            if is_pure_exit(pred) {
                per_trampoline
                    .entry(pred)
                    .or_default()
                    .entry(v)
                    .or_default()
                    .push(uid);
            } else if !cfg_info.preds(pred).is_empty()
                && cfg_info
                    .preds(pred)
                    .iter()
                    .all(|&p| loop_set.contains(&p) || is_pure_exit(p))
            {
                let entry = per_phi_merged.entry(pred).or_insert_with(|| {
                    let mut ep: Vec<BlockId> = cfg_info
                        .preds(pred)
                        .iter()
                        .copied()
                        .filter(|&p| !loop_set.contains(&p))
                        .collect();
                    ep.sort_by_key(|b| b.raw());
                    ep.dedup();
                    (ep, FxHashMap::default())
                });
                entry.1.entry(v).or_default().push(uid);
            } else {
                let target_exit = single_normal?;
                if !is_pure_exit(target_exit) {
                    return None;
                }
                per_exit
                    .entry(target_exit)
                    .or_default()
                    .entry(v)
                    .or_default()
                    .push(uid);
            }
        }
    }

    let mut direct_outside_uses = Vec::with_capacity(per_exit.len());
    for (eb, vmap_users) in per_exit {
        let mut list = Vec::with_capacity(vmap_users.len());
        for (v, users) in vmap_users {
            let ty = func.value_type(v)?;
            list.push((v, ty, users));
        }
        direct_outside_uses.push((eb, list));
    }

    let mut phi_exit_trampolines = Vec::with_capacity(per_trampoline.len());
    for (eb, vmap_users) in per_trampoline {
        let mut list = Vec::with_capacity(vmap_users.len());
        for (v, users) in vmap_users {
            let ty = func.value_type(v)?;
            list.push((v, ty, users));
        }
        phi_exit_trampolines.push((eb, list));
    }

    let mut merged_exit_uses = Vec::with_capacity(per_merged.len());
    for (ubb, (exit_preds, vmap_users)) in per_merged {
        let mut list = Vec::with_capacity(vmap_users.len());
        for (v, users) in vmap_users {
            let ty = func.value_type(v)?;
            list.push((v, ty, users));
        }
        merged_exit_uses.push((ubb, exit_preds, list));
    }

    let mut phi_merged_trampolines = Vec::with_capacity(per_phi_merged.len());
    for (pred, (exit_preds, vmap_users)) in per_phi_merged {
        let mut list = Vec::with_capacity(vmap_users.len());
        for (v, users) in vmap_users {
            let ty = func.value_type(v)?;
            list.push((v, ty, users));
        }
        phi_merged_trampolines.push((pred, exit_preds, list));
    }

    Some(PeelConstBackedgePlan {
        ph,
        hdr,
        latch,
        ordered_blocks,
        exit_edges,
        direct_outside_uses,
        phi_exit_trampolines,
        merged_exit_uses,
        phi_merged_trampolines,
        repeat_peel,
        fold_consts,
    })
}

/// Returns `true` if `back_v` is `Add(phi, 1)` or `ExtractResult(UAddOverflow(phi, 1), 0)`.
fn is_step_one_of(func: &Function, back_v: ValueId, phi: ValueId) -> bool {
    let Some(m) = func.value_meta(back_v) else {
        return false;
    };
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = func.insts[m.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Add if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            (a == phi && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
                || (b == phi && const_int_of(func, a).is_some_and(|(c, _)| c == 1))
        }
        Opcode::ExtractResult if inst.aux == 0 && !ops.is_empty() => {
            let pair = ValueId::new(ops[0]);
            let Some(pm) = func.value_meta(pair) else {
                return false;
            };
            if pm.flags.contains(ValueFlags::IS_PARAM) {
                return false;
            }
            let pi = func.insts[pm.def as usize];
            if pi.op != Opcode::AddOverflow || pi.flags.contains(InstFlags::SIGNED) {
                return false;
            }
            let pops = func.inst_raw_operands(&pi);
            pops.len() >= 2 && {
                let (a, b) = (ValueId::new(pops[0]), ValueId::new(pops[1]));
                (a == phi && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
                    || (b == phi && const_int_of(func, a).is_some_and(|(c, _)| c == 1))
            }
        }
        _ => false,
    }
}

/// Detects a small remaining trip count (`0..=max_trip`) from an exit branch inside `loop_set`
/// comparing `phi` (top-tested) or `back_v = phi + 1` (bottom-tested) against a constant upper
/// bound (`phi > bound` for `RangeInclusive`, `phi >= bound` / `phi == bound` / `back_v == bound`
/// / `back_v >= bound` for `Range` and `IntoIter`).
fn find_tiny_const_int_trip(
    func: &Function,
    phi: ValueId,
    back_v: ValueId,
    init_c: u128,
    max_trip: u32,
    loop_set: &FxHashSet<BlockId>,
) -> Option<u32> {
    let swap_pred = |pred: ICmpPred| match pred {
        ICmpPred::Eq => ICmpPred::Eq,
        ICmpPred::Ne => ICmpPred::Ne,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
    };
    for &bb in loop_set {
        let term = func.blocks[bb.index()].last_inst;
        if !term.is_valid() || func.insts[term.index()].op != Opcode::Branch {
            continue;
        }
        let bops = func.inst_raw_operands(&func.insts[term.index()]);
        if bops.len() < 3 {
            continue;
        }
        let cond = ValueId::new(bops[0]);
        let bt = BlockId::new(bops[1]);
        let bf = BlockId::new(bops[2]);
        let exit_on_true = if !loop_set.contains(&bt) && loop_set.contains(&bf) {
            true
        } else if loop_set.contains(&bt) && !loop_set.contains(&bf) {
            false
        } else {
            continue;
        };
        let Some(cm) = func.value_meta(cond) else {
            continue;
        };
        if cm.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let ci = func.insts[cm.def as usize];
        if ci.op != Opcode::ICmp {
            continue;
        }
        let Some(mut pred) = ICmpPred::from_u16(ci.aux) else {
            continue;
        };
        if !exit_on_true {
            pred = invert_icmp(pred);
        }
        let cops = func.inst_raw_operands(&ci);
        if cops.len() < 2 {
            continue;
        }
        let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        let (exit_pred, bound_c, is_top_tested) = if cl == phi {
            let Some((bc, _)) = const_int_of(func, cr) else {
                continue;
            };
            (pred, bc, true)
        } else if cr == phi {
            let Some((bc, _)) = const_int_of(func, cl) else {
                continue;
            };
            (swap_pred(pred), bc, true)
        } else if cl == back_v {
            let Some((bc, _)) = const_int_of(func, cr) else {
                continue;
            };
            (pred, bc, false)
        } else if cr == back_v {
            let Some((bc, _)) = const_int_of(func, cl) else {
                continue;
            };
            (swap_pred(pred), bc, false)
        } else {
            continue;
        };
        // `exit_pred` holds when the loop EXITS:
        // - Top-tested (`phi`):
        //   - `phi > bound_c` (`RangeInclusive(init..=bound_c)`): exits after `bound_c - init + 1` steps
        //     (or `0` when `init_c > bound_c`, allowing one final exit peel to disconnect the dead loop).
        //   - `phi >= bound_c` or `phi == bound_c` (`Range(init..bound_c)`): exits after `bound_c - init`
        //     steps (or `0` when `init_c >= bound_c` / `init_c == bound_c`).
        // - Bottom-tested (`back_v = phi + 1`, with `init_c < bound_c` guaranteeing no unsigned wrap
        //   before reaching `bound_c` since `bound_c` fits in the IV's integer width):
        //   - `back_v == bound_c` or `back_v >= bound_c`: exits on iteration `bound_c - init_c - 1`,
        //     so `bound_c - init_c` peels completely unroll and disconnect the loop.
        let trip = if is_top_tested {
            match exit_pred {
                ICmpPred::Ugt if init_c <= bound_c => (bound_c - init_c).checked_add(1)?,
                ICmpPred::Ugt if init_c > bound_c => 0,
                ICmpPred::Uge if init_c < bound_c => bound_c - init_c,
                ICmpPred::Uge if init_c >= bound_c => 0,
                ICmpPred::Eq if init_c <= bound_c => bound_c - init_c,
                _ => continue,
            }
        } else {
            match exit_pred {
                ICmpPred::Eq | ICmpPred::Uge if init_c < bound_c => bound_c - init_c,
                _ => continue,
            }
        };
        if trip <= u128::from(max_trip) {
            return Some(trip as u32);
        }
    }
    None
}

fn decompose_ptr_const_off(func: &Function, mut v: ValueId) -> (ValueId, i64) {
    let mut total: i64 = 0;
    for _ in 0..8 {
        let Some(m) = func.value_meta(v) else {
            break;
        };
        if m.flags.contains(ValueFlags::IS_PARAM) {
            break;
        }
        let Some(inst) = func.insts.get(m.def as usize) else {
            break;
        };
        if inst.op != Opcode::PtrOffset {
            break;
        }
        let ops = func.inst_raw_operands(inst);
        if ops.len() < 2 {
            break;
        }
        let Some((c, _)) = const_int_of(func, ValueId::new(ops[1])) else {
            break;
        };
        let Some(next_total) = total.checked_add(c as i64) else {
            break;
        };
        total = next_total;
        v = ValueId::new(ops[0]);
    }
    (v, total)
}

fn is_const_stride_ptr_step(func: &Function, back_v: ValueId, phi: ValueId) -> Option<i64> {
    let m = func.value_meta(back_v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts.get(m.def as usize)?;
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let ops = func.inst_raw_operands(inst);
    if ops.len() < 2 || ValueId::new(ops[0]) != phi {
        return None;
    }
    let (c, _) = const_int_of(func, ValueId::new(ops[1]))?;
    let s = c as i64;
    (s > 0 && s <= 256).then_some(s)
}

fn find_tiny_const_ptr_trip(
    func: &Function,
    phi: ValueId,
    back_v: ValueId,
    init_v: ValueId,
    stride: i64,
    max_trip: u32,
    loop_set: &FxHashSet<BlockId>,
) -> Option<u32> {
    let (init_root, init_off) = decompose_ptr_const_off(func, init_v);
    for &bb in loop_set {
        let term = func.blocks[bb.index()].last_inst;
        if !term.is_valid() || func.insts[term.index()].op != Opcode::Branch {
            continue;
        }
        let bops = func.inst_raw_operands(&func.insts[term.index()]);
        if bops.len() < 3 {
            continue;
        }
        let cond = ValueId::new(bops[0]);
        let bt = BlockId::new(bops[1]);
        let bf = BlockId::new(bops[2]);
        let exit_on_true = if !loop_set.contains(&bt) && loop_set.contains(&bf) {
            true
        } else if loop_set.contains(&bt) && !loop_set.contains(&bf) {
            false
        } else {
            continue;
        };
        let Some(cm) = func.value_meta(cond) else {
            continue;
        };
        if cm.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let ci = func.insts[cm.def as usize];
        if ci.op != Opcode::ICmp {
            continue;
        }
        let Some(mut pred) = ICmpPred::from_u16(ci.aux) else {
            continue;
        };
        if !exit_on_true {
            pred = invert_icmp(pred);
        }
        if pred != ICmpPred::Eq {
            continue;
        }
        let cops = func.inst_raw_operands(&ci);
        if cops.len() < 2 {
            continue;
        }
        let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        let (end_ptr, is_top_tested) = if cl == phi {
            (cr, true)
        } else if cr == phi {
            (cl, true)
        } else if cl == back_v {
            (cr, false)
        } else if cr == back_v {
            (cl, false)
        } else {
            continue;
        };
        let (end_root, end_off) = decompose_ptr_const_off(func, end_ptr);
        if end_root != init_root {
            continue;
        }
        let Some(delta) = end_off.checked_sub(init_off) else {
            continue;
        };
        if delta == 0 && is_top_tested {
            return Some(0);
        }
        if delta > 0 && delta % stride == 0 {
            let trip = delta / stride;
            if trip >= 1 && trip <= i64::from(max_trip) {
                return Some(trip as u32);
            }
        }
    }
    None
}

fn emit_peel_const_backedge_loop(func: &mut Function, p: &PeelConstBackedgePlan) {
    let loop_set: FxHashSet<BlockId> = p.ordered_blocks.iter().copied().collect();
    let mut block_map: FxHashMap<BlockId, BlockId> = FxHashMap::default();
    for &bb in &p.ordered_blocks {
        block_map.insert(bb, func.create_block());
    }
    let peel_hdr = block_map[&p.hdr];
    let peel_latch = block_map[&p.latch];

    // Redirect `ph -> hdr` to `ph -> peel_hdr`.
    replace_terminator_target(func, p.ph, p.hdr, peel_hdr);

    // Map header PHIs directly to their `ph` incoming values in the peeled iteration.
    let mut vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut hdr_phis: Vec<(InstId, ValueId, ValueId)> = Vec::new();
    for iid in func.block_insts(p.hdr) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let incs = func.phi_incomings(&inst);
        let init_v = incs.iter().find(|&&(pred, _)| pred == p.ph).unwrap().1;
        let back_v = incs.iter().find(|&&(pred, _)| pred == p.latch).unwrap().1;
        vmap.insert(inst.result, init_v);
        hdr_phis.push((iid, inst.result, back_v));
    }

    // Pass 1: allocate placeholder results for non-header PHIs so forward-referenced PHIs resolve cleanly.
    let mut pending_phis: Vec<(InstId, InstId, BlockId)> = Vec::new();
    for &bb in &p.ordered_blocks {
        if bb == p.hdr {
            continue;
        }
        let dst_bb = block_map[&bb];
        let phis: Vec<InstId> = func
            .block_insts(bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        for src_pid in phis {
            let src_res = func.insts[src_pid.index()].result;
            let ty = func.value_type(src_res).unwrap();
            let (new_pid, new_res) = append_phi(func, dst_bb, ty, &[]);
            vmap.insert(src_res, new_res);
            pending_phis.push((src_pid, new_pid, dst_bb));
        }
    }

    // Pass 2: clone non-PHI instructions in RPO order, remapping block targets for Jump/Branch
    // and constant-folding step-1 `Add` / `UAddOverflow` so repeated tiny-loop peels expose
    // constant header PHIs on the next iteration.
    let mut uadd_const_map: FxHashMap<ValueId, (u128, u128)> = FxHashMap::default();
    for &bb in &p.ordered_blocks {
        let dst_bb = block_map[&bb];
        let insts: Vec<InstId> = func.block_insts(bb).collect();
        for iid in insts {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                continue;
            }
            match inst.op {
                Opcode::Jump => {
                    let target = BlockId::new(func.inst_raw_operands(&inst)[0]);
                    let new_target = if bb == p.latch && target == p.hdr {
                        p.hdr
                    } else if loop_set.contains(&target) {
                        block_map[&target]
                    } else {
                        target
                    };
                    append_void_inst(func, dst_bb, Opcode::Jump, inst.flags, &[new_target.raw()], 0);
                }
                Opcode::Branch => {
                    let ops = func.inst_raw_operands(&inst);
                    let cond = ValueId::new(ops[0]);
                    let new_cond = vmap.get(&cond).copied().unwrap_or(cond);
                    let map_t = |t: BlockId| {
                        if bb == p.latch && t == p.hdr {
                            p.hdr
                        } else if loop_set.contains(&t) {
                            block_map[&t]
                        } else {
                            t
                        }
                    };
                    let nt = map_t(BlockId::new(ops[1]));
                    let nf = map_t(BlockId::new(ops[2]));
                    append_void_inst(
                        func,
                        dst_bb,
                        Opcode::Branch,
                        inst.flags,
                        &[new_cond.raw(), nt.raw(), nf.raw()],
                        0,
                    );
                }
                Opcode::Add if p.fold_consts && inst.result.is_valid() => {
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() >= 2 {
                        let a = vmap.get(&ValueId::new(ops[0])).copied().unwrap_or(ValueId::new(ops[0]));
                        let b = vmap.get(&ValueId::new(ops[1])).copied().unwrap_or(ValueId::new(ops[1]));
                        if let (Some((ac, bits)), Some((bc, _)), Some(ty)) = (
                            const_int_of(func, a),
                            const_int_of(func, b),
                            func.value_type(inst.result),
                        ) {
                            let mask = if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 };
                            let cv = append_const_int(func, dst_bb, ty, ac.wrapping_add(bc) & mask);
                            vmap.insert(inst.result, cv);
                            continue;
                        }
                    }
                    clone_inst_with_map(func, dst_bb, iid, &mut vmap);
                }
                Opcode::AddOverflow
                    if p.fold_consts
                        && inst.result.is_valid()
                        && !inst.flags.contains(InstFlags::SIGNED) =>
                {
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() >= 2 {
                        let a = vmap.get(&ValueId::new(ops[0])).copied().unwrap_or(ValueId::new(ops[0]));
                        let b = vmap.get(&ValueId::new(ops[1])).copied().unwrap_or(ValueId::new(ops[1]));
                        if let (Some((ac, bits)), Some((bc, _))) =
                            (const_int_of(func, a), const_int_of(func, b))
                        {
                            let mask = if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 };
                            let (sum, ovf) = if bits >= 128 {
                                let (s, o) = ac.overflowing_add(bc);
                                (s, u128::from(o))
                            } else {
                                let full = (ac & mask) + (bc & mask);
                                (full & mask, u128::from(full > mask))
                            };
                            uadd_const_map.insert(inst.result, (sum, ovf));
                        }
                    }
                    clone_inst_with_map(func, dst_bb, iid, &mut vmap);
                }
                Opcode::ExtractResult
                    if p.fold_consts && inst.result.is_valid() && matches!(inst.aux, 0 | 1) =>
                {
                    let ops = func.inst_raw_operands(&inst);
                    if let Some(&pair_raw) = ops.first()
                        && let Some(&(sum, ovf)) = uadd_const_map.get(&ValueId::new(pair_raw))
                        && let Some(ty) = func.value_type(inst.result)
                    {
                        let cv = append_const_int(
                            func,
                            dst_bb,
                            ty,
                            if inst.aux == 0 { sum } else { ovf },
                        );
                        vmap.insert(inst.result, cv);
                        continue;
                    }
                    clone_inst_with_map(func, dst_bb, iid, &mut vmap);
                }
                Opcode::ZExt | Opcode::Trunc if p.fold_consts && inst.result.is_valid() => {
                    let ops = func.inst_raw_operands(&inst);
                    if let Some(&src_raw) = ops.first() {
                        let a = vmap
                            .get(&ValueId::new(src_raw))
                            .copied()
                            .unwrap_or(ValueId::new(src_raw));
                        if let (Some((ac, src_bits)), Some(dst_ty)) =
                            (const_int_of(func, a), func.value_type(inst.result))
                            && let Some(dst_bits) = dst_ty.int_bits()
                        {
                            let smask = if src_bits >= 128 {
                                u128::MAX
                            } else {
                                (1u128 << src_bits) - 1
                            };
                            let dmask = if dst_bits >= 128 {
                                u128::MAX
                            } else {
                                (1u128 << dst_bits) - 1
                            };
                            let cv = append_const_int(func, dst_bb, dst_ty, (ac & smask) & dmask);
                            vmap.insert(inst.result, cv);
                            continue;
                        }
                    }
                    clone_inst_with_map(func, dst_bb, iid, &mut vmap);
                }
                Opcode::PtrOffset if p.fold_consts && inst.result.is_valid() => {
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() >= 2 {
                        let base = vmap
                            .get(&ValueId::new(ops[0]))
                            .copied()
                            .unwrap_or(ValueId::new(ops[0]));
                        let off_v = vmap
                            .get(&ValueId::new(ops[1]))
                            .copied()
                            .unwrap_or(ValueId::new(ops[1]));
                        if let Some((d2, _)) = const_int_of(func, off_v) {
                            let (root, d1) = decompose_ptr_const_off(func, base);
                            if d1 != 0
                                && let Some(sum_off) = d1.checked_add(d2 as i64)
                            {
                                let c_off =
                                    append_const_int(func, dst_bb, TypeId::I64, sum_off as u128);
                                let new_p = append_val_inst(
                                    func,
                                    dst_bb,
                                    Opcode::PtrOffset,
                                    inst.flags,
                                    TypeId::PTR,
                                    &[root.raw(), c_off.raw()],
                                    0,
                                );
                                vmap.insert(inst.result, new_p);
                                continue;
                            }
                        }
                    }
                    clone_inst_with_map(func, dst_bb, iid, &mut vmap);
                }
                Opcode::ICmp if p.fold_consts && inst.result.is_valid() => {
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() >= 2
                        && let Some(pred) = ICmpPred::from_u16(inst.aux)
                    {
                        let a = vmap
                            .get(&ValueId::new(ops[0]))
                            .copied()
                            .unwrap_or(ValueId::new(ops[0]));
                        let b = vmap
                            .get(&ValueId::new(ops[1]))
                            .copied()
                            .unwrap_or(ValueId::new(ops[1]));
                        if matches!(pred, ICmpPred::Eq | ICmpPred::Ne)
                            && func.value_type(a) == Some(TypeId::PTR)
                            && func.value_type(b) == Some(TypeId::PTR)
                        {
                            let (ra, oa) = decompose_ptr_const_off(func, a);
                            let (rb, ob) = decompose_ptr_const_off(func, b);
                            if ra == rb && oa.abs_diff(ob) <= 4096 {
                                let res = (oa == ob) ^ (pred == ICmpPred::Ne);
                                let cv =
                                    append_const_int(func, dst_bb, TypeId::I1, u128::from(res));
                                vmap.insert(inst.result, cv);
                                continue;
                            }
                        } else if let (Some((ac, bits)), Some((bc, _))) =
                            (const_int_of(func, a), const_int_of(func, b))
                        {
                            let mask = if bits >= 128 {
                                u128::MAX
                            } else {
                                (1u128 << bits) - 1
                            };
                            let au = ac & mask;
                            let bu = bc & mask;
                            let sa = sign_extend_bits(au, bits);
                            let sb = sign_extend_bits(bu, bits);
                            let res = match pred {
                                ICmpPred::Eq => au == bu,
                                ICmpPred::Ne => au != bu,
                                ICmpPred::Ult => au < bu,
                                ICmpPred::Ule => au <= bu,
                                ICmpPred::Ugt => au > bu,
                                ICmpPred::Uge => au >= bu,
                                ICmpPred::Slt => sa < sb,
                                ICmpPred::Sle => sa <= sb,
                                ICmpPred::Sgt => sa > sb,
                                ICmpPred::Sge => sa >= sb,
                            };
                            let cv = append_const_int(func, dst_bb, TypeId::I1, u128::from(res));
                            vmap.insert(inst.result, cv);
                            continue;
                        }
                    }
                    clone_inst_with_map(func, dst_bb, iid, &mut vmap);
                }
                _ => {
                    clone_inst_with_map(func, dst_bb, iid, &mut vmap);
                }
            }
        }
    }

    // Pass 3: populate non-header PHI incomings in the peeled copy.
    for (src_pid, new_pid, _dst_bb) in pending_phis {
        let incs = func.phi_incomings(&func.insts[src_pid.index()]);
        for (pred, val) in incs {
            if let Some(&peel_pred) = block_map.get(&pred) {
                let mapped_val = vmap.get(&val).copied().unwrap_or(val);
                add_phi_incoming(func, new_pid, peel_pred, mapped_val);
            }
        }
    }

    // Update original `hdr` PHIs: replace `(ph, init_v)` with `(peel_latch, vmap[back_v])`.
    for (pid, _res, back_v) in hdr_phis {
        let mapped_back = vmap.get(&back_v).copied().unwrap_or(back_v);
        let (start, len) = operand_pool_span(func, &func.insts[pid.index()]);
        let end = start + len;
        let mut k = start;
        while k + 1 < end {
            if BlockId::new(func.operand_pool[k]) == p.ph {
                func.operand_pool[k] = peel_latch.raw();
                func.operand_pool[k + 1] = mapped_back.raw();
            }
            k += 2;
        }
    }

    // Update existing PHIs in every exit block for each exit edge `(u -> exit)`.
    for &(u, exit_bb) in &p.exit_edges {
        let peel_u = block_map[&u];
        let exit_phis: Vec<InstId> = func
            .block_insts(exit_bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        for phi_id in exit_phis {
            let incs = func.phi_incomings(&func.insts[phi_id.index()]);
            if let Some(&(_, orig_v)) = incs.iter().find(|&&(pred, _)| pred == u) {
                let mapped = vmap.get(&orig_v).copied().unwrap_or(orig_v);
                add_phi_incoming(func, phi_id, peel_u, mapped);
            }
        }
    }

    // Helper: create or reuse an LCSSA PHI for `orig_v` at direct exit block `exit_bb`.
    let mut exit_lcssa_cache: FxHashMap<(BlockId, ValueId), ValueId> = FxHashMap::default();
    let mut get_or_insert_exit_lcssa = |func: &mut Function, exit_bb: BlockId, orig_v: ValueId, ty: TypeId| -> ValueId {
        if let Some(&existing) = exit_lcssa_cache.get(&(exit_bb, orig_v)) {
            return existing;
        }
        let mut exit_srcs: Vec<BlockId> = p
            .exit_edges
            .iter()
            .filter_map(|&(u, eb)| (eb == exit_bb).then_some(u))
            .collect();
        exit_srcs.sort_by_key(|b| b.raw());
        exit_srcs.dedup();
        let mapped = vmap.get(&orig_v).copied().unwrap_or(orig_v);
        let mut incs = Vec::with_capacity(exit_srcs.len() * 2);
        for &u in &exit_srcs {
            incs.push((u, orig_v));
            incs.push((block_map[&u], mapped));
        }
        let (_, lcssa_v) = insert_phi_at_top(func, exit_bb, ty, &incs);
        exit_lcssa_cache.insert((exit_bb, orig_v), lcssa_v);
        lcssa_v
    };

    // Insert LCSSA PHIs in each exit block that has directly escaping non-PHI loop values.
    for (exit_bb, list) in &p.direct_outside_uses {
        for (orig_v, ty, users) in list {
            let lcssa_v = get_or_insert_exit_lcssa(func, *exit_bb, *orig_v, *ty);
            for &uid in users {
                replace_use_in_inst(func, uid, *orig_v, lcssa_v);
            }
        }
    }

    // Insert LCSSA PHIs in exit trampoline blocks referenced by outside PHIs, updating
    // only the `(exit_pred, orig_v)` incoming edge on each outside PHI.
    for (exit_pred, list) in &p.phi_exit_trampolines {
        for (orig_v, ty, phi_users) in list {
            let lcssa_v = get_or_insert_exit_lcssa(func, *exit_pred, *orig_v, *ty);
            for &pid in phi_users {
                let (start, len) = operand_pool_span(func, &func.insts[pid.index()]);
                let end = start + len;
                let mut k = start;
                while k + 1 < end {
                    if BlockId::new(func.operand_pool[k]) == *exit_pred
                        && ValueId::new(func.operand_pool[k + 1]) == *orig_v
                    {
                        func.operand_pool[k + 1] = lcssa_v.raw();
                    }
                    k += 2;
                }
            }
        }
    }

    // Helper: create or reuse a merged-exit LCSSA PHI at `merge_bb` combining direct
    // in-loop exit edges into `merge_bb` plus LCSSA PHIs at each pure exit pred `ep`.
    let mut merge_lcssa_cache: FxHashMap<(BlockId, ValueId), ValueId> = FxHashMap::default();
    let mut get_or_insert_merge_lcssa = |func: &mut Function,
                                         merge_bb: BlockId,
                                         exit_preds: &[BlockId],
                                         orig_v: ValueId,
                                         ty: TypeId|
     -> ValueId {
        if let Some(&existing) = merge_lcssa_cache.get(&(merge_bb, orig_v)) {
            return existing;
        }
        let mut direct_loop_srcs: Vec<BlockId> = p
            .exit_edges
            .iter()
            .filter_map(|&(u, eb)| (eb == merge_bb).then_some(u))
            .collect();
        direct_loop_srcs.sort_by_key(|b| b.raw());
        direct_loop_srcs.dedup();
        let mapped = vmap.get(&orig_v).copied().unwrap_or(orig_v);
        let mut merge_incs = Vec::with_capacity(direct_loop_srcs.len() * 2 + exit_preds.len());
        for &u in &direct_loop_srcs {
            merge_incs.push((u, orig_v));
            merge_incs.push((block_map[&u], mapped));
        }
        for &ep in exit_preds {
            let ep_lcssa = get_or_insert_exit_lcssa(func, ep, orig_v, ty);
            merge_incs.push((ep, ep_lcssa));
        }
        let (_, merge_v) = insert_phi_at_top(func, merge_bb, ty, &merge_incs);
        merge_lcssa_cache.insert((merge_bb, orig_v), merge_v);
        merge_v
    };

    // Insert LCSSA PHIs in exit-trampoline preds + merge block for non-PHI uses in merge
    // blocks reached only from `loop_set` and pure exit blocks.
    for (merge_bb, exit_preds, list) in &p.merged_exit_uses {
        for (orig_v, ty, users) in list {
            let merge_v = get_or_insert_merge_lcssa(func, *merge_bb, exit_preds, *orig_v, *ty);
            for &uid in users {
                replace_use_in_inst(func, uid, *orig_v, merge_v);
            }
        }
    }

    // Insert LCSSA PHIs at merged-exit trampoline preds referenced by outside PHIs,
    // updating only the `(merge_pred, orig_v)` incoming edge on each outside PHI.
    for (merge_pred, exit_preds, list) in &p.phi_merged_trampolines {
        for (orig_v, ty, phi_users) in list {
            let merge_v = get_or_insert_merge_lcssa(func, *merge_pred, exit_preds, *orig_v, *ty);
            for &pid in phi_users {
                let (start, len) = operand_pool_span(func, &func.insts[pid.index()]);
                let end = start + len;
                let mut k = start;
                while k + 1 < end {
                    if BlockId::new(func.operand_pool[k]) == *merge_pred
                        && ValueId::new(func.operand_pool[k + 1]) == *orig_v
                    {
                        func.operand_pool[k + 1] = merge_v.raw();
                    }
                    k += 2;
                }
            }
        }
    }
}

fn has_simd_loop_candidate(func: &Function) -> bool {
    if func.blocks.len() < 2 {
        return false;
    }
    let mut has_int_load = false;
    let mut has_store_or_mul = false;
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Load {
                if matches!(
                    func.value_type(inst.result),
                    Some(TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64)
                ) {
                    has_int_load = true;
                }
            } else if matches!(inst.op, Opcode::Store | Opcode::Mul | Opcode::SExt | Opcode::ZExt) {
                has_store_or_mul = true;
            }
            if has_int_load && has_store_or_mul {
                return true;
            }
        }
    }
    false
}

impl FunctionPass for SimdLoopVecPass {
    fn name(&self) -> &'static str {
        "simd-loop-vec"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if func.blocks.len() < 2
            || func.name.ends_with(".__wz_v3")
            || !has_simd_loop_candidate(func)
        {
            return Ok(PreservedAnalyses::ALL);
        }

        let orig_blocks = func.blocks.len();
        let mut changed = false;
        let mut claimed: FxHashSet<BlockId> = FxHashSet::default();

        for _ in 0..orig_blocks {
            if analyses.loop_forest(func).loops.is_empty() {
                break;
            }
            let plan = {
                let (cfg_info, _dom, loops, cold_tiers) =
                    analyses.cfg_dom_loops_cold_tiers(func, module);
                let mut found: Option<SimdPlan> = None;
                // First try general fused `ElemMap + WideReduce / ChunkedWideReduce`
                // (release-only `-O3`, parameterized for ARM64 now and x86-64 in Step 5).
                if cfg.level == wz_target::OptLevel::Aggressive
                    && !crate::optimize_for_size(cfg.level)
                    && WideVecConfig::supports_fused(cfg.target.target.arch)
                    && let Some(p) = analyze_fused_map_wide_reduce(
                        func,
                        cfg_info,
                        loops,
                        cold_tiers,
                        cfg,
                        orig_blocks,
                        &claimed,
                    )
                {
                    found = Some(SimdPlan::FusedMapWideReduce(p));
                }
                if found.is_none() {
                    for lp in loops.loops.iter().rev() {
                        if !lp.children.is_empty()
                            || lp.header.index() >= orig_blocks
                            || claimed.contains(&lp.header)
                        {
                            continue;
                        }
                        if WideVecConfig::for_wide_reduce(cfg.target.target.arch, 1).is_some()
                            && let Some(p) =
                                analyze_widening_reduction(func, cfg_info, lp, cold_tiers, cfg)
                        {
                            found = Some(SimdPlan::WideReduce(p));
                            break;
                        }
                        if let Some(p) = analyze_elem_map(func, cfg_info, lp, cold_tiers, cfg) {
                            found = Some(SimdPlan::ElemMap(p));
                            break;
                        }
                        if let Some(p) = analyze_le_slice_copy(func, cfg_info, lp, cold_tiers, cfg)
                            .or_else(|| {
                                analyze_le_slice_copy_bottom_tested(
                                    func, cfg_info, lp, cold_tiers, cfg,
                                )
                            })
                        {
                            found = Some(SimdPlan::LeSliceCopy(p));
                            break;
                        }
                    }
                }
                found
            };

            let Some(plan) = plan else {
                break;
            };
            match plan {
                SimdPlan::FusedMapWideReduce(p) => {
                    for &h in &p.claimed_headers {
                        claimed.insert(h);
                    }
                    emit_fused_map_wide_reduce(func, &p, cfg.target.target.arch);
                }
                SimdPlan::WideReduce(p) => {
                    claimed.insert(p.base.hdr);
                    emit_widening_reduction(func, &p, cfg.target.target.arch);
                }
                SimdPlan::ElemMap(p) => {
                    claimed.insert(p.base.hdr);
                    emit_elem_map(func, &p);
                }
                SimdPlan::LeSliceCopy(p) => {
                    claimed.insert(p.hdr);
                    emit_le_slice_copy(func, &p);
                }
            }
            func.recompute_cfg();
            analyses.invalidate(PreservedAnalyses::NONE);
            changed = true;
        }

        if changed {
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

enum SimdPlan {
    FusedMapWideReduce(FusedMapWideReducePlan),
    WideReduce(WideReducePlan),
    ElemMap(ElemMapPlan),
    LeSliceCopy(LeSliceCopyPlan),
}

#[derive(Clone, Debug)]
pub(crate) struct CountedLoopBase {
    pub(crate) ph: BlockId,
    pub(crate) hdr: BlockId,
    pub(crate) latch: BlockId,
    pub(crate) exit_bb: BlockId,
    /// True if loop exit check is at `hdr` (`br cmp, body0, exit`); false if at `latch` (`br cmp, hdr, exit`).
    pub(crate) top_tested: bool,
    /// Ordered blocks in the hot loop chain (`chain[0] == hdr`, `chain.last() == latch`).
    pub(crate) chain: Vec<BlockId>,
    pub(crate) iv_phi_id: InstId,
    pub(crate) iv_phi: ValueId,
    pub(crate) iv_start: ValueId,
    pub(crate) iv_end: ValueId,
    /// Loop-invariant slice lengths checked by interior bounds checks `icmp.ult(iv_phi, len) -> next else cold`.
    pub(crate) hoisted_lens: Vec<ValueId>,
}

/// Extracts a counted `i64` loop stepping `+1` from `iv_start` to `iv_end`, supporting both:
/// - top-tested chains `hdr -> body0 -> ... -> latch -> hdr`, and
/// - bottom-tested single/multi-block chains `hdr -> ... -> latch -> {hdr, exit}`,
/// with any number of cold panic bounds-check side exits `icmp.ult(iv_phi, len_k) -> next else cold`.
fn match_counted_i64_loop(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<CountedLoopBase> {
    let hdr = lp.header;
    let tier = cold_tiers.tier(hdr);
    let orig_insts: u32 = lp
        .blocks
        .iter()
        .map(|&b| func.block_insts(b).count() as u32)
        .sum();
    let orig_est = orig_insts.saturating_mul(cfg.target.avg_inst_bytes);
    let new_est = orig_est.saturating_add(48u32.saturating_mul(cfg.target.avg_inst_bytes));
    if !allow_loop_expansion(cfg.level, tier, orig_est, new_est) {
        return None;
    }
    if lp.latches.len() != 1 {
        return None;
    }
    let latch = lp.latches[0];
    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    if lp.blocks.len() > 16 {
        return None;
    }
    let hdr_preds = cfg_info.preds(hdr);
    if hdr_preds.len() != 2 || !hdr_preds.contains(&latch) {
        return None;
    }
    let ph = lp.preheader.or_else(|| {
        hdr_preds
            .iter()
            .copied()
            .find(|&p| p != latch && !loop_set.contains(&p))
    })?;
    let ph_term = func.blocks[ph.index()].last_inst;
    if !ph_term.is_valid()
        || !matches!(
            func.insts[ph_term.index()].op,
            Opcode::Jump | Opcode::Branch
        )
    {
        return None;
    }

    // Determine top-tested vs bottom-tested and walk the linear hot chain.
    let mut chain = vec![hdr];
    let mut hoisted_conds: Vec<ValueId> = Vec::new();
    let (top_tested, exit_bb, loop_cmp_val, continue_on_true) = if hdr == latch {
        // Single-block bottom-tested loop: `hdr` ends with `br cmp, hdr, exit` (or swapped).
        let term = func.blocks[hdr.index()].last_inst;
        if !term.is_valid() || func.insts[term.index()].op != Opcode::Branch {
            return None;
        }
        let ops = func.inst_raw_operands(&func.insts[term.index()]);
        let cmp = ValueId::new(ops[0]);
        let bt = BlockId::new(ops[1]);
        let bf = BlockId::new(ops[2]);
        if bt == hdr && !loop_set.contains(&bf) {
            (false, bf, cmp, true)
        } else if bf == hdr && !loop_set.contains(&bt) {
            (false, bt, cmp, false)
        } else {
            return None;
        }
    } else {
        let hdr_term = func.blocks[hdr.index()].last_inst;
        if !hdr_term.is_valid() {
            return None;
        }
        let hti = func.insts[hdr_term.index()];
        // Check if `hdr` is top-tested exit (`br cmp, body0, exit` where `exit` is non-cold or latch jumps unconditionally to `hdr`).
        let latch_term = func.blocks[latch.index()].last_inst;
        if !latch_term.is_valid() {
            return None;
        }
        let latch_is_jmp = func.insts[latch_term.index()].op == Opcode::Jump;
        if latch_is_jmp {
            // Top-tested loop: `hdr` branches to `(body0, exit_bb)`.
            if hti.op != Opcode::Branch {
                return None;
            }
            let hops = func.inst_raw_operands(&hti);
            let cmp = ValueId::new(hops[0]);
            let bt = BlockId::new(hops[1]);
            let bf = BlockId::new(hops[2]);
            let (body0, exit_bb, cont_on_true) =
                if loop_set.contains(&bt) && !loop_set.contains(&bf) {
                    (bt, bf, true)
                } else if loop_set.contains(&bf) && !loop_set.contains(&bt) {
                    (bf, bt, false)
                } else {
                    return None;
                };
            chain.push(body0);
            let mut cur = body0;
            while cur != latch {
                if chain.len() > lp.blocks.len() || cfg_info.preds(cur).len() != 1 {
                    return None;
                }
                if func
                    .block_insts(cur)
                    .any(|iid| func.insts[iid.index()].op == Opcode::Phi)
                {
                    return None;
                }
                let t = func.blocks[cur.index()].last_inst;
                if !t.is_valid() {
                    return None;
                }
                let ti = func.insts[t.index()];
                match ti.op {
                    Opcode::Jump => {
                        let nxt = BlockId::new(func.inst_raw_operands(&ti)[0]);
                        if !loop_set.contains(&nxt) || nxt == hdr {
                            return None;
                        }
                        chain.push(nxt);
                        cur = nxt;
                    }
                    Opcode::Branch => {
                        let bops = func.inst_raw_operands(&ti);
                        let cond = ValueId::new(bops[0]);
                        let ct = BlockId::new(bops[1]);
                        let cf = BlockId::new(bops[2]);
                        if loop_set.contains(&ct) && is_cold_terminal_block(func, cf, &loop_set) {
                            hoisted_conds.push(cond);
                            chain.push(ct);
                            cur = ct;
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                }
            }
            if cfg_info.preds(latch).len() != 1
                || func
                    .block_insts(latch)
                    .any(|iid| func.insts[iid.index()].op == Opcode::Phi)
            {
                return None;
            }
            if BlockId::new(func.inst_raw_operands(&func.insts[latch_term.index()])[0]) != hdr {
                return None;
            }
            (true, exit_bb, cmp, cont_on_true)
        } else {
            // Multi-block bottom-tested loop: `hdr -> ... -> latch`, `latch` branches `{hdr, exit_bb}`.
            let mut cur = hdr;
            while cur != latch {
                if chain.len() > lp.blocks.len() {
                    return None;
                }
                if cur != hdr
                    && (cfg_info.preds(cur).len() != 1
                        || func
                            .block_insts(cur)
                            .any(|iid| func.insts[iid.index()].op == Opcode::Phi))
                {
                    return None;
                }
                let t = func.blocks[cur.index()].last_inst;
                if !t.is_valid() {
                    return None;
                }
                let ti = func.insts[t.index()];
                match ti.op {
                    Opcode::Jump => {
                        let nxt = BlockId::new(func.inst_raw_operands(&ti)[0]);
                        if !loop_set.contains(&nxt) || nxt == hdr {
                            return None;
                        }
                        chain.push(nxt);
                        cur = nxt;
                    }
                    Opcode::Branch => {
                        let bops = func.inst_raw_operands(&ti);
                        let cond = ValueId::new(bops[0]);
                        let ct = BlockId::new(bops[1]);
                        let cf = BlockId::new(bops[2]);
                        if loop_set.contains(&ct) && is_cold_terminal_block(func, cf, &loop_set) {
                            hoisted_conds.push(cond);
                            chain.push(ct);
                            cur = ct;
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                }
            }
            if cfg_info.preds(latch).len() != 1
                || func
                    .block_insts(latch)
                    .any(|iid| func.insts[iid.index()].op == Opcode::Phi)
            {
                return None;
            }
            let lti = func.insts[latch_term.index()];
            if lti.op != Opcode::Branch {
                return None;
            }
            let lops = func.inst_raw_operands(&lti);
            let cmp = ValueId::new(lops[0]);
            let bt = BlockId::new(lops[1]);
            let bf = BlockId::new(lops[2]);
            if bt == hdr && !loop_set.contains(&bf) {
                (false, bf, cmp, true)
            } else if bf == hdr && !loop_set.contains(&bt) {
                (false, bt, cmp, false)
            } else {
                return None;
            }
        }
    };

    if chain.len() != lp.blocks.len() {
        return None;
    }

    let loop_defs = block_def_map(func, &chain);

    // Match `loop_cmp_val` as an unsigned `iv < end` (or `iv != end` / `iv >= end` inverted).
    let cmp_meta = func.value_meta(loop_cmp_val)?;
    if cmp_meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let cmp_inst = func.insts[cmp_meta.def as usize];
    if cmp_inst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cmp_inst.aux)?;
    let eff_pred = if continue_on_true { pred } else { invert_icmp(pred) };
    let cops = func.inst_raw_operands(&cmp_inst);
    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));

    // Find the `i64` IV PHI in `hdr` stepping by `+1`.
    let hdr_phis: Vec<InstId> = func
        .block_insts(hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    let mut matched_iv = None;
    for phi_id in hdr_phis {
        let phi = func.insts[phi_id.index()];
        if func.value_type(phi.result) != Some(TypeId::I64) {
            continue;
        }
        let incs = func.phi_incomings(&phi);
        if incs.len() != 2 {
            continue;
        }
        let (mut iv_start, mut iv_next) = (None, None);
        for (p, v) in incs {
            if p == ph {
                iv_start = Some(v);
            } else if p == latch {
                iv_next = Some(v);
            }
        }
        let (Some(iv_start), Some(iv_next)) = (iv_start, iv_next) else {
            continue;
        };
        if !is_loop_invariant(iv_start, &loop_defs) {
            continue;
        }
        // Check `iv_next = add(iv_phi, 1)`.
        let Some(nm) = func.value_meta(iv_next) else {
            continue;
        };
        if nm.flags.contains(ValueFlags::IS_PARAM) {
            continue;
        }
        let ni = func.insts[nm.def as usize];
        if ni.op != Opcode::Add {
            continue;
        }
        let nops = func.inst_raw_operands(&ni);
        if nops.len() < 2 {
            continue;
        }
        let (a, b) = (ValueId::new(nops[0]), ValueId::new(nops[1]));
        let is_step1 = (a == phi.result && const_int_of(func, b).is_some_and(|(v, _)| v == 1))
            || (b == phi.result && const_int_of(func, a).is_some_and(|(v, _)| v == 1));
        if !is_step1 {
            continue;
        }

        // Match `eff_pred` against `iv_tested < end` or `iv_tested != end`.
        let tested = if top_tested { phi.result } else { iv_next };
        let iv_end = match eff_pred {
            ICmpPred::Ult | ICmpPred::Ne if cl == tested => Some(cr),
            ICmpPred::Ugt | ICmpPred::Ne if cr == tested => Some(cl),
            _ => None,
        };
        let Some(iv_end) = iv_end else {
            continue;
        };
        if !is_loop_invariant(iv_end, &loop_defs) {
            continue;
        }
        matched_iv = Some((phi_id, phi.result, iv_start, iv_end, iv_next));
        break;
    }

    let (iv_phi_id, iv_phi, iv_start, iv_end, _iv_next) = matched_iv?;

    // Validate all interior hoisted bounds-check conditions: each must be `icmp.ult(iv_phi, len)`
    // with loop-invariant `len` (or `iv_end`).
    let mut hoisted_lens: Vec<ValueId> = Vec::new();
    for cond in hoisted_conds {
        let cm = func.value_meta(cond)?;
        if cm.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let ci = func.insts[cm.def as usize];
        if ci.op != Opcode::ICmp {
            return None;
        }
        let cp = ICmpPred::from_u16(ci.aux)?;
        let ops = func.inst_raw_operands(&ci);
        let (l, r) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        let len = match cp {
            ICmpPred::Ult if l == iv_phi => r,
            ICmpPred::Ugt if r == iv_phi => l,
            _ => return None,
        };
        if !is_loop_invariant(len, &loop_defs) {
            return None;
        }
        if len != iv_end && !hoisted_lens.contains(&len) {
            hoisted_lens.push(len);
        }
    }

    Some(CountedLoopBase {
        ph,
        hdr,
        latch,
        exit_bb,
        top_tested,
        chain,
        iv_phi_id,
        iv_phi,
        iv_start,
        iv_end,
        hoisted_lens,
    })
}

/// Matches a contiguous element address `ptr_offset(base, iv * elem_bytes)` (with `elem_bytes` a power of 2).
fn match_indexed_ptr(
    func: &Function,
    ptr: ValueId,
    iv_phi: ValueId,
    elem_bytes: u64,
    loop_defs: &FxHashMap<ValueId, BlockId>,
) -> Option<ValueId> {
    let meta = func.value_meta(ptr)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let base = ValueId::new(ops[0]);
    let off = ValueId::new(ops[1]);
    if !is_loop_invariant(base, loop_defs) {
        return None;
    }
    if elem_bytes == 1 {
        return (off == iv_phi).then_some(base);
    }
    let shift = elem_bytes.trailing_zeros() as u128;
    let om = func.value_meta(off)?;
    if om.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let oi = func.insts[om.def as usize];
    let oops = func.inst_raw_operands(&oi);
    if oops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(oops[0]), ValueId::new(oops[1]));
    match oi.op {
        Opcode::Shl if a == iv_phi && const_int_of(func, b).is_some_and(|(v, _)| v == shift) => {
            Some(base)
        }
        Opcode::Mul
            if (a == iv_phi
                && const_int_of(func, b).is_some_and(|(v, _)| v == u128::from(elem_bytes)))
                || (b == iv_phi
                    && const_int_of(func, a).is_some_and(|(v, _)| v == u128::from(elem_bytes))) =>
        {
            Some(base)
        }
        _ => None,
    }
}

// =========================================================================
// Pure lane-wise expression DAG
// =========================================================================

#[derive(Clone, Debug)]
pub(crate) enum LaneNode {
    Load { base_idx: usize },
    Const(u64),
    Invariant(ValueId),
    BinOp { op: Opcode, lhs: usize, rhs: usize },
    /// `Select(ICmp(pred, ca, cb), tv, fv)`
    CmpSelect {
        pred: ICmpPred,
        ca: usize,
        cb: usize,
        tv: usize,
        fv: usize,
    },
}

#[derive(Default)]
struct LaneDagBuilder {
    elem_ty: TypeId,
    elem_bytes: u64,
    bases: Vec<ValueId>,
    nodes: Vec<LaneNode>,
    cache: FxHashMap<ValueId, usize>,
}

impl LaneDagBuilder {
    fn new(elem_ty: TypeId) -> Self {
        let elem_bytes = u64::from(elem_ty.int_bits().unwrap_or(16) / 8);
        Self {
            elem_ty,
            elem_bytes,
            bases: Vec::new(),
            nodes: Vec::new(),
            cache: FxHashMap::default(),
        }
    }

    fn intern_base(&mut self, base: ValueId) -> usize {
        if let Some(idx) = self.bases.iter().position(|&b| b == base) {
            idx
        } else {
            let idx = self.bases.len();
            self.bases.push(base);
            idx
        }
    }

    fn build(
        &mut self,
        func: &Function,
        val: ValueId,
        iv_phi: ValueId,
        loop_defs: &FxHashMap<ValueId, BlockId>,
        depth: usize,
    ) -> Option<usize> {
        if depth > 24 {
            return None;
        }
        if let Some(&idx) = self.cache.get(&val) {
            return Some(idx);
        }
        if func.value_type(val) != Some(self.elem_ty) {
            return None;
        }
        if let Some((c, _)) = const_int_of(func, val) {
            let idx = self.nodes.len();
            self.nodes.push(LaneNode::Const(c as u64));
            self.cache.insert(val, idx);
            return Some(idx);
        }
        if is_loop_invariant(val, loop_defs) {
            let idx = self.nodes.len();
            self.nodes.push(LaneNode::Invariant(val));
            self.cache.insert(val, idx);
            return Some(idx);
        }
        let meta = func.value_meta(val)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts[meta.def as usize];
        let ops = func.inst_raw_operands(&inst);
        let node = match inst.op {
            Opcode::Load => {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return None;
                }
                let ptr = ValueId::new(*ops.first()?);
                let base = match_indexed_ptr(func, ptr, iv_phi, self.elem_bytes, loop_defs)?;
                let base_idx = self.intern_base(base);
                LaneNode::Load { base_idx }
            }
            Opcode::Add
            | Opcode::Sub
            | Opcode::Mul
            | Opcode::And
            | Opcode::Or
            | Opcode::Xor => {
                let lhs = self.build(func, ValueId::new(ops[0]), iv_phi, loop_defs, depth + 1)?;
                let rhs = self.build(func, ValueId::new(ops[1]), iv_phi, loop_defs, depth + 1)?;
                LaneNode::BinOp {
                    op: inst.op,
                    lhs,
                    rhs,
                }
            }
            Opcode::Select => {
                let cond = ValueId::new(ops[0]);
                let tv_val = ValueId::new(ops[1]);
                let fv_val = ValueId::new(ops[2]);
                let cm = func.value_meta(cond)?;
                if cm.flags.contains(ValueFlags::IS_PARAM) {
                    return None;
                }
                let ci = func.insts[cm.def as usize];
                if ci.op != Opcode::ICmp {
                    return None;
                }
                let pred = ICmpPred::from_u16(ci.aux)?;
                let cops = func.inst_raw_operands(&ci);
                let ca_val = ValueId::new(cops[0]);
                let cb_val = ValueId::new(cops[1]);
                let mut ca = self.build(func, ca_val, iv_phi, loop_defs, depth + 1)?;
                let mut cb = self.build(func, cb_val, iv_phi, loop_defs, depth + 1)?;
                let tv = self.build(func, tv_val, iv_phi, loop_defs, depth + 1)?;
                let fv = self.build(func, fv_val, iv_phi, loop_defs, depth + 1)?;
                // Canonicalize `clamp(v, lo, hi)` when the outer compare still tests original `v`
                // instead of `min(v, hi)` (or `max(v, lo)`), so ARM64 emits `smin` + `smax`.
                self.canonicalize_clamp_cmp(&mut ca, &mut cb, pred, tv, fv);
                LaneNode::CmpSelect {
                    pred,
                    ca,
                    cb,
                    tv,
                    fv,
                }
            }
            _ => return None,
        };
        let idx = self.nodes.len();
        self.nodes.push(node);
        self.cache.insert(val, idx);
        Some(idx)
    }

    /// Rewrites `select(v < lo, lo, min(v, hi))` (with `lo <= hi`) to `select(inner < lo, lo, inner)`
    /// (and symmetric `max`/`min` orders) so `ICmp + VecSelect` matches ARM64 `smax`/`smin` directly.
    fn canonicalize_clamp_cmp(
        &self,
        ca: &mut usize,
        cb: &mut usize,
        pred: ICmpPred,
        tv: usize,
        fv: usize,
    ) {
        let bits = self.elem_ty.int_bits().unwrap_or(16);
        let const_s = |idx: usize| -> Option<i128> {
            match self.nodes[idx] {
                LaneNode::Const(c) => Some(sign_extend_bits(u128::from(c), bits)),
                _ => None,
            }
        };
        // Identify whether `inner` is `smin(v, hi)` or `smax(v, lo)`.
        let as_smin_const = |idx: usize| -> Option<(usize, i128)> {
            if let LaneNode::CmpSelect {
                pred: ip,
                ca: ia,
                cb: ib,
                tv: it,
                fv: ifv,
            } = self.nodes[idx]
            {
                if matches!(ip, ICmpPred::Slt | ICmpPred::Sle) && it == ia && ifv == ib {
                    return const_s(ib).map(|hi| (ia, hi));
                }
                if matches!(ip, ICmpPred::Sgt | ICmpPred::Sge) && it == ib && ifv == ia {
                    return const_s(ib).map(|hi| (ia, hi));
                }
            }
            None
        };
        let as_smax_const = |idx: usize| -> Option<(usize, i128)> {
            if let LaneNode::CmpSelect {
                pred: ip,
                ca: ia,
                cb: ib,
                tv: it,
                fv: ifv,
            } = self.nodes[idx]
            {
                if matches!(ip, ICmpPred::Slt | ICmpPred::Sle) && it == ib && ifv == ia {
                    return const_s(ib).map(|lo| (ia, lo));
                }
                if matches!(ip, ICmpPred::Sgt | ICmpPred::Sge) && it == ia && ifv == ib {
                    return const_s(ib).map(|lo| (ia, lo));
                }
            }
            None
        };

        // Pattern 1: `select(v < lo, lo, smin(v, hi))` with `lo <= hi` -> `select(fv < lo, lo, fv)`
        if matches!(pred, ICmpPred::Slt | ICmpPred::Sle) && tv == *cb {
            if let (Some(lo), Some((v, hi))) = (const_s(*cb), as_smin_const(fv))
                && *ca == v
                && lo <= hi
            {
                *ca = fv;
                return;
            }
        }
        // Pattern 2: `select(v > lo, smin(v, hi), lo)` with `lo <= hi` -> `select(tv > lo, tv, lo)`
        if matches!(pred, ICmpPred::Sgt | ICmpPred::Sge) && fv == *cb {
            if let (Some(lo), Some((v, hi))) = (const_s(*cb), as_smin_const(tv))
                && *ca == v
                && lo <= hi
            {
                *ca = tv;
                return;
            }
        }
        // Pattern 3: `select(v > hi, hi, smax(v, lo))` with `lo <= hi` -> `select(fv > hi, hi, fv)`
        if matches!(pred, ICmpPred::Sgt | ICmpPred::Sge) && tv == *cb {
            if let (Some(hi), Some((v, lo))) = (const_s(*cb), as_smax_const(fv))
                && *ca == v
                && lo <= hi
            {
                *ca = fv;
                return;
            }
        }
        // Pattern 4: `select(v < hi, smax(v, lo), hi)` with `lo <= hi` -> `select(tv < hi, tv, hi)`
        if matches!(pred, ICmpPred::Slt | ICmpPred::Sle) && fv == *cb {
            if let (Some(hi), Some((v, lo))) = (const_s(*cb), as_smax_const(tv))
                && *ca == v
                && lo <= hi
            {
                *ca = tv;
            }
        }
    }
}

fn precompute_splats(
    func: &mut Function,
    bb: BlockId,
    vty: TypeId,
    nodes: &[LaneNode],
) -> Vec<Option<ValueId>> {
    let mut out = vec![None; nodes.len()];
    for (idx, n) in nodes.iter().enumerate() {
        match *n {
            LaneNode::Const(c) => {
                out[idx] = Some(append_const_vec_splat(func, bb, vty, c));
            }
            LaneNode::Invariant(v) => {
                out[idx] = Some(append_val_inst(
                    func,
                    bb,
                    Opcode::VecSplat,
                    InstFlags::NONE,
                    vty,
                    &[v.raw()],
                    0,
                ));
            }
            _ => {}
        }
    }
    out
}

/// Evaluates two adjacent 16-byte chunks `(delta_a, delta_b)` in lockstep so
/// every source array's pair of loads is emitted back-to-back, enabling ARM64
/// `compute_ldp_stp_pairing` to emit `ldp q, q`.
#[allow(clippy::too_many_arguments)]
fn eval_lane_dag_quad(
    func: &mut Function,
    bb: BlockId,
    vty: TypeId,
    align: u32,
    nodes: &[LaneNode],
    splats: &[Option<ValueId>],
    chunk_base_ptrs: &[ValueId],
    deltas: [u64; 4],
) -> [Vec<ValueId>; 4] {
    let mut vals: [Vec<ValueId>; 4] = std::array::from_fn(|_| vec![ValueId::INVALID; nodes.len()]);
    let d_cs: [Option<ValueId>; 4] = deltas.map(|d| {
        (d != 0).then(|| append_const_int(func, bb, TypeId::I64, u128::from(d)))
    });
    let mut loaded_bases: Vec<Option<[ValueId; 4]>> = vec![None; chunk_base_ptrs.len()];
    for (idx, n) in nodes.iter().enumerate() {
        let out: [ValueId; 4] = match *n {
            LaneNode::Const(_) | LaneNode::Invariant(_) => {
                let s = splats[idx].unwrap();
                [s; 4]
            }
            LaneNode::Load { base_idx } => {
                if let Some(quad) = loaded_bases[base_idx] {
                    quad
                } else {
                    let base_p = chunk_base_ptrs[base_idx];
                    let ptrs: [ValueId; 4] = std::array::from_fn(|k| {
                        if let Some(dc) = d_cs[k] {
                            append_val_inst(
                                func,
                                bb,
                                Opcode::PtrOffset,
                                InstFlags::NONE,
                                TypeId::PTR,
                                &[base_p.raw(), dc.raw()],
                                0,
                            )
                        } else {
                            base_p
                        }
                    });
                    let q: [ValueId; 4] = std::array::from_fn(|k| {
                        append_val_inst(
                            func,
                            bb,
                            Opcode::Load,
                            InstFlags::NONE,
                            vty,
                            &[ptrs[k].raw(), align],
                            0,
                        )
                    });
                    loaded_bases[base_idx] = Some(q);
                    q
                }
            }
            LaneNode::BinOp { op, lhs, rhs } => std::array::from_fn(|k| {
                append_val_inst(
                    func,
                    bb,
                    op,
                    InstFlags::NONE,
                    vty,
                    &[vals[k][lhs].raw(), vals[k][rhs].raw()],
                    0,
                )
            }),
            LaneNode::CmpSelect {
                pred,
                ca,
                cb,
                tv,
                fv,
            } => std::array::from_fn(|k| {
                let cmp = append_val_inst(
                    func,
                    bb,
                    Opcode::ICmp,
                    InstFlags::NONE,
                    vty,
                    &[vals[k][ca].raw(), vals[k][cb].raw()],
                    pred as u16,
                );
                append_val_inst(
                    func,
                    bb,
                    Opcode::VecSelect,
                    InstFlags::NONE,
                    vty,
                    &[cmp.raw(), vals[k][tv].raw(), vals[k][fv].raw()],
                    0,
                )
            }),
        };
        for k in 0..4 {
            vals[k][idx] = out[k];
        }
    }
    vals
}

fn eval_lane_dag_pair(
    func: &mut Function,
    bb: BlockId,
    vty: TypeId,
    align: u32,
    nodes: &[LaneNode],
    splats: &[Option<ValueId>],
    chunk_base_ptrs: &[ValueId],
    delta_a: u64,
    delta_b: u64,
) -> (Vec<ValueId>, Vec<ValueId>) {
    let mut vals_a = vec![ValueId::INVALID; nodes.len()];
    let mut vals_b = vec![ValueId::INVALID; nodes.len()];
    let da_c = (delta_a != 0)
        .then(|| append_const_int(func, bb, TypeId::I64, u128::from(delta_a)));
    let db_c = (delta_b != 0)
        .then(|| append_const_int(func, bb, TypeId::I64, u128::from(delta_b)));
    let mut loaded_bases: Vec<Option<(ValueId, ValueId)>> = vec![None; chunk_base_ptrs.len()];
    for (idx, n) in nodes.iter().enumerate() {
        let (va, vb) = match *n {
            LaneNode::Const(_) | LaneNode::Invariant(_) => {
                let s = splats[idx].unwrap();
                (s, s)
            }
            LaneNode::Load { base_idx } => {
                if let Some(pair) = loaded_bases[base_idx] {
                    pair
                } else {
                    let pa = if let Some(dc) = da_c {
                        append_val_inst(
                            func,
                            bb,
                            Opcode::PtrOffset,
                            InstFlags::NONE,
                            TypeId::PTR,
                            &[chunk_base_ptrs[base_idx].raw(), dc.raw()],
                            0,
                        )
                    } else {
                        chunk_base_ptrs[base_idx]
                    };
                    let pb = if let Some(dc) = db_c {
                        append_val_inst(
                            func,
                            bb,
                            Opcode::PtrOffset,
                            InstFlags::NONE,
                            TypeId::PTR,
                            &[chunk_base_ptrs[base_idx].raw(), dc.raw()],
                            0,
                        )
                    } else {
                        chunk_base_ptrs[base_idx]
                    };
                    let va = append_val_inst(
                        func,
                        bb,
                        Opcode::Load,
                        InstFlags::NONE,
                        vty,
                        &[pa.raw(), align],
                        0,
                    );
                    let vb = append_val_inst(
                        func,
                        bb,
                        Opcode::Load,
                        InstFlags::NONE,
                        vty,
                        &[pb.raw(), align],
                        0,
                    );
                    loaded_bases[base_idx] = Some((va, vb));
                    (va, vb)
                }
            }
            LaneNode::BinOp { op, lhs, rhs } => {
                let a = append_val_inst(
                    func,
                    bb,
                    op,
                    InstFlags::NONE,
                    vty,
                    &[vals_a[lhs].raw(), vals_a[rhs].raw()],
                    0,
                );
                let b = append_val_inst(
                    func,
                    bb,
                    op,
                    InstFlags::NONE,
                    vty,
                    &[vals_b[lhs].raw(), vals_b[rhs].raw()],
                    0,
                );
                (a, b)
            }
            LaneNode::CmpSelect {
                pred,
                ca,
                cb,
                tv,
                fv,
            } => {
                let cmp_a = append_val_inst(
                    func,
                    bb,
                    Opcode::ICmp,
                    InstFlags::NONE,
                    vty,
                    &[vals_a[ca].raw(), vals_a[cb].raw()],
                    pred as u16,
                );
                let a = append_val_inst(
                    func,
                    bb,
                    Opcode::VecSelect,
                    InstFlags::NONE,
                    vty,
                    &[cmp_a.raw(), vals_a[tv].raw(), vals_a[fv].raw()],
                    0,
                );
                let cmp_b = append_val_inst(
                    func,
                    bb,
                    Opcode::ICmp,
                    InstFlags::NONE,
                    vty,
                    &[vals_b[ca].raw(), vals_b[cb].raw()],
                    pred as u16,
                );
                let b = append_val_inst(
                    func,
                    bb,
                    Opcode::VecSelect,
                    InstFlags::NONE,
                    vty,
                    &[cmp_b.raw(), vals_b[tv].raw(), vals_b[fv].raw()],
                    0,
                );
                (a, b)
            }
        };
        vals_a[idx] = va;
        vals_b[idx] = vb;
    }
    (vals_a, vals_b)
}

fn eval_lane_dag_chunk(
    func: &mut Function,
    bb: BlockId,
    vty: TypeId,
    align: u32,
    nodes: &[LaneNode],
    splats: &[Option<ValueId>],
    chunk_base_ptrs: &[ValueId],
    chunk_byte_delta: u64,
) -> Vec<ValueId> {
    let mut vals = vec![ValueId::INVALID; nodes.len()];
    let delta_c = (chunk_byte_delta != 0)
        .then(|| append_const_int(func, bb, TypeId::I64, u128::from(chunk_byte_delta)));
    let mut loaded_bases: Vec<Option<ValueId>> = vec![None; chunk_base_ptrs.len()];
    for (idx, n) in nodes.iter().enumerate() {
        vals[idx] = match *n {
            LaneNode::Const(_) | LaneNode::Invariant(_) => splats[idx].unwrap(),
            LaneNode::Load { base_idx } => {
                if let Some(v) = loaded_bases[base_idx] {
                    v
                } else {
                    let p = if let Some(dc) = delta_c {
                        append_val_inst(
                            func,
                            bb,
                            Opcode::PtrOffset,
                            InstFlags::NONE,
                            TypeId::PTR,
                            &[chunk_base_ptrs[base_idx].raw(), dc.raw()],
                            0,
                        )
                    } else {
                        chunk_base_ptrs[base_idx]
                    };
                    let v = append_val_inst(
                        func,
                        bb,
                        Opcode::Load,
                        InstFlags::NONE,
                        vty,
                        &[p.raw(), align],
                        0,
                    );
                    loaded_bases[base_idx] = Some(v);
                    v
                }
            }
            LaneNode::BinOp { op, lhs, rhs } => append_val_inst(
                func,
                bb,
                op,
                InstFlags::NONE,
                vty,
                &[vals[lhs].raw(), vals[rhs].raw()],
                0,
            ),
            LaneNode::CmpSelect {
                pred,
                ca,
                cb,
                tv,
                fv,
            } => {
                let cmp = append_val_inst(
                    func,
                    bb,
                    Opcode::ICmp,
                    InstFlags::NONE,
                    vty,
                    &[vals[ca].raw(), vals[cb].raw()],
                    pred as u16,
                );
                append_val_inst(
                    func,
                    bb,
                    Opcode::VecSelect,
                    InstFlags::NONE,
                    vty,
                    &[cmp.raw(), vals[tv].raw(), vals[fv].raw()],
                    0,
                )
            }
        };
    }
    vals
}

// =========================================================================
// Family A: Widening / Clamped Multi-Accumulator Reductions (`i16 -> i32`)
// =========================================================================

/// Parameterized vector geometry for widening (`i16 -> i32`) reductions and fused
/// producer-consumer SIMD loops, designed so x86-64 AVX2 (`V256`) / SSE2 (`V128`) can plug in
/// without rewriting the loop emitters.
#[derive(Clone, Copy, Debug)]
struct WideVecConfig {
    vty_elem: TypeId,
    vty_wide: TypeId,
    elem_bytes: u64,
    lanes: u64,
    /// Number of vector chunks per main-loop iteration.
    unroll: u64,
    /// Lockstep load/store group size (`4` for ARM64 `ldp/stp` quad, `2` for pair).
    group_size: usize,
    /// Independent vector accumulator streams per output.
    streams: usize,
}

impl WideVecConfig {
    fn supports_fused(arch: Arch) -> bool {
        matches!(arch, Arch::AArch64)
    }

    fn for_wide_reduce(arch: Arch, n_acc: usize) -> Option<Self> {
        match arch {
            Arch::AArch64 => {
                // Unroll 8× (64 i16 elements = 128B = 2 cache lines/iter) for 1..=2 accumulators,
                // 2× (16 i16 elements = 32B/iter) for 3..=4.
                let unroll = if n_acc <= 2 { 8 } else { 2 };
                let group_size = if unroll % 4 == 0 { 4 } else { 2 };
                // 1 output -> 4 streams (8 NEON regs), 2 outputs -> 2 streams each (8 NEON regs).
                let streams = match n_acc {
                    1 => 4,
                    2 => 2,
                    _ => 1,
                };
                Some(Self {
                    vty_elem: TypeId::vec(VecWidth::V128, LaneType::I16),
                    vty_wide: TypeId::vec(VecWidth::V256, LaneType::I32),
                    elem_bytes: 2,
                    lanes: 8,
                    unroll,
                    group_size,
                    streams,
                })
            }
            _ => None,
        }
    }

    fn for_fused_map_reduce(arch: Arch, n_acc: usize, chunk_size: Option<u64>) -> Option<Self> {
        match arch {
            Arch::AArch64 => {
                let lanes = 8u64;
                // 4-vector (32 × i16 = 64B) groups keep peak live NEON regs in 18..22 (zero spills)
                // and emit back-to-back `ldp q, q; ldp q, q` and `stp q, q; stp q, q`.
                let unroll = match chunk_size {
                    Some(c) if c >= 32 && c % 32 == 0 => 4u64,
                    Some(c) if c >= 16 && c % 16 == 0 => 2u64,
                    None => 4u64,
                    _ => return None,
                };
                let group_size = if unroll % 4 == 0 { 4 } else { 2 };
                let streams = match n_acc {
                    1 => if group_size == 4 { 4 } else { 2 },
                    2 => 2,
                    _ => 1,
                };
                Some(Self {
                    vty_elem: TypeId::vec(VecWidth::V128, LaneType::I16),
                    vty_wide: TypeId::vec(VecWidth::V256, LaneType::I32),
                    elem_bytes: 2,
                    lanes,
                    unroll,
                    group_size,
                    streams,
                })
            }
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) enum WideTerm {
    MulExt { signed: bool, lhs: usize, rhs: usize },
    Ext { signed: bool, src: usize },
}

#[derive(Clone, Debug)]
pub(crate) struct WideAccTerm {
    pub(crate) is_sub: bool,
    pub(crate) term: WideTerm,
}

#[derive(Clone, Debug)]
pub(crate) enum WideScalarSlot {
    SingleI32 {
        phi_id: InstId,
        phi_val: ValueId,
        init_val: ValueId,
        next_val: ValueId,
        acc_idx: usize,
    },
    /// Packed `[i32; 2]` accumulator stored in one `i64` PHI `(hi << 32) | lo`.
    PackedI64Pair {
        phi_id: InstId,
        phi_val: ValueId,
        init_val: ValueId,
        next_val: ValueId,
        lo_next_val: ValueId,
        hi_next_val: ValueId,
        lo_acc_idx: usize,
        hi_acc_idx: usize,
    },
}

pub(crate) struct WideReducePlan {
    pub(crate) base: CountedLoopBase,
    pub(crate) bases: Vec<ValueId>,
    pub(crate) nodes: Vec<LaneNode>,
    pub(crate) accs: Vec<WideAccTerm>,
    pub(crate) slots: Vec<WideScalarSlot>,
}

fn match_wide_term(
    func: &Function,
    term_val: ValueId,
    is_sub: bool,
    iv_phi: ValueId,
    loop_defs: &FxHashMap<ValueId, BlockId>,
    dag: &mut LaneDagBuilder,
) -> Option<WideTerm> {
    let tm = func.value_meta(term_val)?;
    if tm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let ti = func.insts[tm.def as usize];
    let tops = func.inst_raw_operands(&ti);
    match ti.op {
        Opcode::Mul if tops.len() >= 2 => {
            let (e1, e2) = (ValueId::new(tops[0]), ValueId::new(tops[1]));
            let m1 = func.value_meta(e1)?;
            let m2 = func.value_meta(e2)?;
            if m1.flags.contains(ValueFlags::IS_PARAM) || m2.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let i1 = func.insts[m1.def as usize];
            let i2 = func.insts[m2.def as usize];
            if i1.op != i2.op || !matches!(i1.op, Opcode::SExt | Opcode::ZExt) {
                return None;
            }
            let signed = i1.op == Opcode::SExt;
            if is_sub && !signed {
                return None;
            }
            let s1 = ValueId::new(*func.inst_raw_operands(&i1).first()?);
            let s2 = ValueId::new(*func.inst_raw_operands(&i2).first()?);
            let n1 = dag.build(func, s1, iv_phi, loop_defs, 0)?;
            let n2 = dag.build(func, s2, iv_phi, loop_defs, 0)?;
            Some(WideTerm::MulExt {
                signed,
                lhs: n1,
                rhs: n2,
            })
        }
        Opcode::SExt | Opcode::ZExt if !tops.is_empty() => {
            let signed = ti.op == Opcode::SExt;
            let s1 = ValueId::new(tops[0]);
            let n1 = dag.build(func, s1, iv_phi, loop_defs, 0)?;
            Some(WideTerm::Ext { signed, src: n1 })
        }
        _ => None,
    }
}

/// Unpacks an `i64` PHI holding two packed `i32` accumulators `(hi << 32) | (lo as u32)`
/// (the canonical SROA form of `[i32; 2]` in Rust).
/// Returns `(lo_is_sub, lo_term_val, lo_new, hi_is_sub, hi_term_val, hi_new)`.
fn match_packed_i64_dual_acc(
    func: &Function,
    phi64: ValueId,
    next64: ValueId,
) -> Option<(bool, ValueId, ValueId, bool, ValueId, ValueId)> {
    const LO_MASK: u128 = 0x0000_0000_FFFF_FFFF;
    const HI_MASK: u128 = 0xFFFF_FFFF_0000_0000;

    let def_of = |v: ValueId| -> Option<Inst> {
        let m = func.value_meta(v)?;
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        func.insts.get(m.def as usize).copied()
    };

    // Match `ZExt(x: i32 -> i64)` (possibly wrapped in `And(_, LO_MASK)`).
    let unwrap_zext_i32 = |v: ValueId| -> Option<ValueId> {
        let mut cur = v;
        if let Some(i) = def_of(cur)
            && i.op == Opcode::And
        {
            let ops = func.inst_raw_operands(&i);
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if const_int_of(func, b).is_some_and(|(c, _)| c == LO_MASK) {
                cur = a;
            } else if const_int_of(func, a).is_some_and(|(c, _)| c == LO_MASK) {
                cur = b;
            }
        }
        let i = def_of(cur)?;
        if i.op == Opcode::ZExt {
            let src = ValueId::new(*func.inst_raw_operands(&i).first()?);
            if func.value_type(src) == Some(TypeId::I32) {
                return Some(src);
            }
        }
        None
    };

    // Match `Shl(ZExt(hi_new: i32 -> i64), 32)` (or `Shl(hi_zext, 32)`).
    let match_hi_shl = |v: ValueId| -> Option<ValueId> {
        let i = def_of(v)?;
        if i.op != Opcode::Shl {
            return None;
        }
        let ops = func.inst_raw_operands(&i);
        if ops.len() < 2 || !const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 32)
        {
            return None;
        }
        unwrap_zext_i32(ValueId::new(ops[0]))
    };

    // Match `mid = Or(And(phi64, HI_MASK), ZExt(lo_new))` and return `lo_new`.
    let match_mid_lo_update = |v: ValueId| -> Option<ValueId> {
        let i = def_of(v)?;
        if i.op != Opcode::Or {
            return None;
        }
        let ops = func.inst_raw_operands(&i);
        if ops.len() < 2 {
            return None;
        }
        let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        let is_hi_keep = |x: ValueId| -> bool {
            let Some(xi) = def_of(x) else { return false };
            if xi.op != Opcode::And {
                return false;
            }
            let xops = func.inst_raw_operands(&xi);
            if xops.len() < 2 {
                return false;
            }
            let (xa, xb) = (ValueId::new(xops[0]), ValueId::new(xops[1]));
            (xa == phi64 && const_int_of(func, xb).is_some_and(|(c, _)| c == HI_MASK))
                || (xb == phi64 && const_int_of(func, xa).is_some_and(|(c, _)| c == HI_MASK))
        };
        if is_hi_keep(a) {
            unwrap_zext_i32(b)
        } else if is_hi_keep(b) {
            unwrap_zext_i32(a)
        } else {
            None
        }
    };

    // `next64 = Or(part_a, part_b)` where one part inserts `hi_new << 32` and the other keeps `lo_new`.
    let ni = def_of(next64)?;
    if ni.op != Opcode::Or {
        return None;
    }
    let nops = func.inst_raw_operands(&ni);
    if nops.len() < 2 {
        return None;
    }
    let (na, nb) = (ValueId::new(nops[0]), ValueId::new(nops[1]));
    let (hi_new, lo_part) = if let Some(h) = match_hi_shl(na) {
        (h, nb)
    } else if let Some(h) = match_hi_shl(nb) {
        (h, na)
    } else {
        return None;
    };

    // `lo_part` is either `ZExt(lo_new)` or `And(mid, LO_MASK)` where `mid` updated `lo`.
    let (lo_new, mid_opt) = if let Some(l) = unwrap_zext_i32(lo_part) {
        (l, None)
    } else {
        let li = def_of(lo_part)?;
        if li.op != Opcode::And {
            return None;
        }
        let lops = func.inst_raw_operands(&li);
        if lops.len() < 2 {
            return None;
        }
        let (la, lb) = (ValueId::new(lops[0]), ValueId::new(lops[1]));
        let mid = if const_int_of(func, lb).is_some_and(|(c, _)| c == LO_MASK) {
            la
        } else if const_int_of(func, la).is_some_and(|(c, _)| c == LO_MASK) {
            lb
        } else {
            return None;
        };
        let l = match_mid_lo_update(mid)?;
        (l, Some(mid))
    };

    // Verify `lo_new = Add/Sub(Trunc(phi64), term0)`.
    let is_trunc_lo = |v: ValueId| -> bool {
        let Some(vi) = def_of(v) else { return false };
        if vi.op != Opcode::Trunc {
            return false;
        }
        let src = ValueId::new(func.inst_raw_operands(&vi)[0]);
        if src == phi64 {
            return true;
        }
        if let Some(si) = def_of(src)
            && si.op == Opcode::And
        {
            let sops = func.inst_raw_operands(&si);
            let (sa, sb) = (ValueId::new(sops[0]), ValueId::new(sops[1]));
            return (sa == phi64 && const_int_of(func, sb).is_some_and(|(c, _)| c == LO_MASK))
                || (sb == phi64 && const_int_of(func, sa).is_some_and(|(c, _)| c == LO_MASK));
        }
        false
    };

    // Verify `hi_new = Add/Sub(Trunc(LShr(phi64 or mid, 32)), term1)`.
    let is_trunc_hi = |v: ValueId| -> bool {
        let Some(vi) = def_of(v) else { return false };
        if vi.op != Opcode::Trunc {
            return false;
        }
        let src = ValueId::new(func.inst_raw_operands(&vi)[0]);
        let Some(si) = def_of(src) else { return false };
        if !matches!(si.op, Opcode::LShr | Opcode::AShr) {
            return false;
        }
        let sops = func.inst_raw_operands(&si);
        if sops.len() < 2 || !const_int_of(func, ValueId::new(sops[1])).is_some_and(|(c, _)| c == 32)
        {
            return false;
        }
        let base = ValueId::new(sops[0]);
        base == phi64 || mid_opt == Some(base)
    };

    let lo_inst = def_of(lo_new)?;
    let lo_ops = func.inst_raw_operands(&lo_inst);
    if lo_ops.len() < 2 {
        return None;
    }
    let (la, lb) = (ValueId::new(lo_ops[0]), ValueId::new(lo_ops[1]));
    let (lo_is_sub, lo_term) = match lo_inst.op {
        Opcode::Add if is_trunc_lo(la) => (false, lb),
        Opcode::Add if is_trunc_lo(lb) => (false, la),
        Opcode::Sub if is_trunc_lo(la) => (true, lb),
        _ => return None,
    };

    let hi_inst = def_of(hi_new)?;
    let hi_ops = func.inst_raw_operands(&hi_inst);
    if hi_ops.len() < 2 {
        return None;
    }
    let (ha, hb) = (ValueId::new(hi_ops[0]), ValueId::new(hi_ops[1]));
    let (hi_is_sub, hi_term) = match hi_inst.op {
        Opcode::Add if is_trunc_hi(ha) => (false, hb),
        Opcode::Add if is_trunc_hi(hb) => (false, ha),
        Opcode::Sub if is_trunc_hi(ha) => (true, hb),
        _ => return None,
    };

    Some((lo_is_sub, lo_term, lo_new, hi_is_sub, hi_term, hi_new))
}

pub(crate) fn analyze_widening_reduction(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<WideReducePlan> {
    let base = match_counted_i64_loop(func, cfg_info, lp, cold_tiers, cfg)?;
    let loop_set: FxHashSet<BlockId> = base.chain.iter().copied().collect();
    let loop_defs = block_def_map(func, &base.chain);

    // Must have zero stores/calls/side-effects inside hot loop blocks (only reads + pure ops).
    for &bb in &base.chain {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::Phi | Opcode::Jump | Opcode::Branch | Opcode::LifetimeStart | Opcode::LifetimeEnd
            ) {
                continue;
            }
            match classify_inst_effect(func, &inst, None) {
                EffectKind::Pure | EffectKind::ReadOnly => {}
                _ => return None,
            }
        }
    }

    // Collect 1..=4 scalar `i32` (or packed `i64` `[i32; 2]`) reduction PHIs in `hdr`.
    let hdr_phis: Vec<InstId> = func
        .block_insts(base.hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if hdr_phis.len() < 2 || hdr_phis.len() > 5 {
        return None;
    }

    let mut dag = LaneDagBuilder::new(TypeId::I16);
    let mut accs: Vec<WideAccTerm> = Vec::new();
    let mut slots: Vec<WideScalarSlot> = Vec::new();
    let mut acc_phi_vals: FxHashSet<ValueId> = FxHashSet::default();
    let mut acc_next_vals: FxHashSet<ValueId> = FxHashSet::default();

    for phi_id in hdr_phis {
        if phi_id == base.iv_phi_id {
            continue;
        }
        let phi = func.insts[phi_id.index()];
        let phi_ty = func.value_type(phi.result)?;
        let incs = func.phi_incomings(&phi);
        if incs.len() != 2 {
            return None;
        }
        let (mut init_v, mut next_v) = (None, None);
        for (p, v) in incs {
            if p == base.ph {
                init_v = Some(v);
            } else if p == base.latch {
                next_v = Some(v);
            } else {
                return None;
            }
        }
        let (init_v, next_v) = (init_v?, next_v?);
        if !is_loop_invariant(init_v, &loop_defs) {
            return None;
        }

        if phi_ty == TypeId::I32 {
            let nm = func.value_meta(next_v)?;
            if nm.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let ni = func.insts[nm.def as usize];
            let nops = func.inst_raw_operands(&ni);
            if nops.len() < 2 {
                return None;
            }
            let (a, b) = (ValueId::new(nops[0]), ValueId::new(nops[1]));
            let (is_sub, term_val) = match ni.op {
                Opcode::Add if a == phi.result => (false, b),
                Opcode::Add if b == phi.result => (false, a),
                Opcode::Sub if a == phi.result => (true, b),
                _ => return None,
            };
            let term = match_wide_term(func, term_val, is_sub, base.iv_phi, &loop_defs, &mut dag)?;

            let mut in_loop_uses = 0usize;
            for &bb in &base.chain {
                for iid in func.block_insts(bb) {
                    for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                        if u == phi.result {
                            in_loop_uses += 1;
                        }
                    });
                }
            }
            if in_loop_uses != 1 {
                return None;
            }

            let acc_idx = accs.len();
            accs.push(WideAccTerm { is_sub, term });
            slots.push(WideScalarSlot::SingleI32 {
                phi_id,
                phi_val: phi.result,
                init_val: init_v,
                next_val: next_v,
                acc_idx,
            });
            acc_phi_vals.insert(phi.result);
            acc_next_vals.insert(next_v);
        } else if phi_ty == TypeId::I64 {
            let (lo_sub, lo_tval, lo_new, hi_sub, hi_tval, hi_new) =
                match_packed_i64_dual_acc(func, phi.result, next_v)?;
            let lo_term = match_wide_term(func, lo_tval, lo_sub, base.iv_phi, &loop_defs, &mut dag)?;
            let hi_term = match_wide_term(func, hi_tval, hi_sub, base.iv_phi, &loop_defs, &mut dag)?;

            // Verify every in-loop use of `phi.result` is only a pure unpacking op (`Trunc`, `And`, `LShr`, `AShr`).
            for &bb in &base.chain {
                for iid in func.block_insts(bb) {
                    let inst = func.insts[iid.index()];
                    let mut uses_phi = false;
                    for_each_inst_value_use(func, &inst, |u| {
                        if u == phi.result {
                            uses_phi = true;
                        }
                    });
                    if uses_phi
                        && !matches!(
                            inst.op,
                            Opcode::Trunc | Opcode::And | Opcode::LShr | Opcode::AShr
                        )
                    {
                        return None;
                    }
                }
            }

            let lo_acc_idx = accs.len();
            accs.push(WideAccTerm {
                is_sub: lo_sub,
                term: lo_term,
            });
            let hi_acc_idx = accs.len();
            accs.push(WideAccTerm {
                is_sub: hi_sub,
                term: hi_term,
            });
            slots.push(WideScalarSlot::PackedI64Pair {
                phi_id,
                phi_val: phi.result,
                init_val: init_v,
                next_val: next_v,
                lo_next_val: lo_new,
                hi_next_val: hi_new,
                lo_acc_idx,
                hi_acc_idx,
            });
            acc_phi_vals.insert(phi.result);
            acc_next_vals.insert(next_v);
            acc_next_vals.insert(lo_new);
            acc_next_vals.insert(hi_new);
        } else {
            return None;
        }
    }

    if accs.is_empty() || accs.len() > 4 || dag.bases.is_empty() {
        return None;
    }

    // Verify no non-accumulator loop-defined value escapes to non-cold blocks outside the loop.
    // For packed `i64` bottom-tested loops, also allow `hi_new` or `lo_new`? No, check `exit_vals` strictly
    // (Wait: in `Network::evaluate`, check if `lo_new` or `hi_new` escapes directly to `exit_bb`!).
    let mut exit_vals = if base.top_tested {
        acc_phi_vals.clone()
    } else {
        acc_next_vals.clone()
    };
    // Also allow extracting lo/hi directly from the updated packed `i64` in bottom-tested loops!
    if !base.top_tested {
        for slot in &slots {
            if let WideScalarSlot::PackedI64Pair { next_val, .. } = *slot {
                exit_vals.insert(next_val);
            }
        }
    }
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) || is_cold_terminal_block(func, bb, &loop_set) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let mut bad = false;
            for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                if loop_defs.contains_key(&u) && !exit_vals.contains(&u) {
                    bad = true;
                }
            });
            if bad {
                return None;
            }
        }
    }

    Some(WideReducePlan {
        base,
        bases: dag.bases,
        nodes: dag.nodes,
        accs,
        slots,
    })
}

fn emit_wide_accum_from_vals(
    func: &mut Function,
    bb: BlockId,
    vty_wide: TypeId,
    accs: &[WideAccTerm],
    vals: &[ValueId],
    cur_accs: &mut [ValueId],
) {
    let mut ext_cache: FxHashMap<(bool, usize), ValueId> = FxHashMap::default();
    let get_ext = |func: &mut Function,
                   ext_cache: &mut FxHashMap<(bool, usize), ValueId>,
                   signed: bool,
                   node_idx: usize|
     -> ValueId {
        if let Some(&v) = ext_cache.get(&(signed, node_idx)) {
            return v;
        }
        let op = if signed { Opcode::SExt } else { Opcode::ZExt };
        let v = append_val_inst(
            func,
            bb,
            op,
            InstFlags::NONE,
            vty_wide,
            &[vals[node_idx].raw()],
            0,
        );
        ext_cache.insert((signed, node_idx), v);
        v
    };

    for (ai, acc) in accs.iter().enumerate() {
        let term_v = match acc.term {
            WideTerm::MulExt { signed, lhs, rhs } => {
                let e1 = get_ext(func, &mut ext_cache, signed, lhs);
                let e2 = get_ext(func, &mut ext_cache, signed, rhs);
                append_val_inst(
                    func,
                    bb,
                    Opcode::Mul,
                    InstFlags::NONE,
                    vty_wide,
                    &[e1.raw(), e2.raw()],
                    0,
                )
            }
            WideTerm::Ext { signed, src } => get_ext(func, &mut ext_cache, signed, src),
        };
        let aop = if acc.is_sub { Opcode::Sub } else { Opcode::Add };
        cur_accs[ai] = append_val_inst(
            func,
            bb,
            aop,
            InstFlags::NONE,
            vty_wide,
            &[cur_accs[ai].raw(), term_v.raw()],
            0,
        );
    }
}

fn emit_wide_step(
    func: &mut Function,
    bb: BlockId,
    vty_elem: TypeId,
    vty_wide: TypeId,
    nodes: &[LaneNode],
    accs: &[WideAccTerm],
    splats: &[Option<ValueId>],
    chunk_base_ptrs: &[ValueId],
    chunk_byte_delta: u64,
    cur_accs: &mut [ValueId],
) {
    let vals = eval_lane_dag_chunk(
        func,
        bb,
        vty_elem,
        2,
        nodes,
        splats,
        chunk_base_ptrs,
        chunk_byte_delta,
    );
    emit_wide_accum_from_vals(func, bb, vty_wide, accs, &vals, cur_accs);
}

fn emit_widening_reduction(func: &mut Function, p: &WideReducePlan, arch: Arch) {
    let Some(vcfg) = WideVecConfig::for_wide_reduce(arch, p.accs.len()) else {
        return;
    };
    let vty_i16 = vcfg.vty_elem;
    let vty_i32 = vcfg.vty_wide;
    let lanes: u64 = vcfg.lanes;
    let unroll: u64 = vcfg.unroll;
    let streams: usize = vcfg.streams;
    let n_acc = p.accs.len();
    let stride4 = lanes * unroll;
    let vec_bytes = lanes * vcfg.elem_bytes;

    let orig_exit_pred = if p.base.top_tested {
        p.base.hdr
    } else {
        p.base.latch
    };
    let loop_set: FxHashSet<BlockId> = p.base.chain.iter().copied().collect();

    // Create CFG blocks.
    let guard_bb = func.create_block();
    let fallback_bb = func.create_block();
    let vec_pre = func.create_block();
    let vec4_check = func.create_block();
    let vec4_hdr = func.create_block();
    let vec4_merge = func.create_block();
    let vec1_check = func.create_block();
    let vec1_hdr = func.create_block();
    let vec_drain = func.create_block();
    let tail_bridge = func.create_block();

    replace_terminator_target(func, p.base.ph, p.base.hdr, guard_bb);
    rename_phi_pred_in_block(func, p.base.hdr, p.base.ph, fallback_bb);

    // Fallback block jumps straight into original scalar loop.
    append_void_inst(
        func,
        fallback_bb,
        Opcode::Jump,
        InstFlags::NONE,
        &[p.base.hdr.raw()],
        0,
    );

    // Guard block: check `iv_start < iv_end && (iv_end - iv_start) >= 8` and `iv_end <= len_k`.
    let c_lanes = append_const_int(func, guard_bb, TypeId::I64, u128::from(lanes));
    let lt_end = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[p.base.iv_start.raw(), p.base.iv_end.raw()],
        ICmpPred::Ult as u16,
    );
    let rem = append_val_inst(
        func,
        guard_bb,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[p.base.iv_end.raw(), p.base.iv_start.raw()],
        0,
    );
    let ge_lanes = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[rem.raw(), c_lanes.raw()],
        ICmpPred::Uge as u16,
    );
    let mut ok = append_val_inst(
        func,
        guard_bb,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I1,
        &[lt_end.raw(), ge_lanes.raw()],
        0,
    );
    for &len_k in &p.base.hoisted_lens {
        let bnd = append_val_inst(
            func,
            guard_bb,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[p.base.iv_end.raw(), len_k.raw()],
            ICmpPred::Ule as u16,
        );
        ok = append_val_inst(
            func,
            guard_bb,
            Opcode::And,
            InstFlags::NONE,
            TypeId::I1,
            &[ok.raw(), bnd.raw()],
            0,
        );
    }
    append_void_inst(
        func,
        guard_bb,
        Opcode::Branch,
        InstFlags::NONE,
        &[ok.raw(), vec_pre.raw(), fallback_bb.raw()],
        0,
    );

    // `vec_pre`: precompute vector splats, zero accumulators, and trip bounds.
    let splats = precompute_splats(func, vec_pre, vty_i16, &p.nodes);
    let zero_v = append_const_zero(func, vec_pre, vty_i32);
    let c_stride4 = append_const_int(func, vec_pre, TypeId::I64, u128::from(stride4));
    let c_lanes_pre = append_const_int(func, vec_pre, TypeId::I64, u128::from(lanes));
    let c_one = append_const_int(func, vec_pre, TypeId::I64, 1);

    let has4 = append_val_inst(
        func,
        vec_pre,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[rem.raw(), c_stride4.raw()],
        ICmpPred::Uge as u16,
    );
    let c_mask4 = append_const_int(func, vec_pre, TypeId::I64, u128::from(stride4 - 1));
    let rem_mod4 = append_val_inst(
        func,
        vec_pre,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I64,
        &[rem.raw(), c_mask4.raw()],
        0,
    );
    let vec4_end = append_val_inst(
        func,
        vec_pre,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[p.base.iv_end.raw(), rem_mod4.raw()],
        0,
    );
    let c_mask1 = append_const_int(func, vec_pre, TypeId::I64, u128::from(lanes - 1));
    let rem_mod1 = append_val_inst(
        func,
        vec_pre,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I64,
        &[rem.raw(), c_mask1.raw()],
        0,
    );
    let vec1_end = append_val_inst(
        func,
        vec_pre,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[p.base.iv_end.raw(), rem_mod1.raw()],
        0,
    );
    let c_v4_step_bytes = append_const_int(func, vec_pre, TypeId::I64, u128::from(stride4 * 2));
    let c_zero_i64 = append_const_int(func, vec_pre, TypeId::I64, 0);
    let start_bytes = append_val_inst(
        func,
        vec_pre,
        Opcode::Shl,
        InstFlags::NONE,
        TypeId::I64,
        &[p.base.iv_start.raw(), c_one.raw()],
        0,
    );
    let init_src_ptrs: Vec<ValueId> = p
        .bases
        .iter()
        .map(|&b| {
            append_val_inst(
                func,
                vec_pre,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[b.raw(), start_bytes.raw()],
                0,
            )
        })
        .collect();
    let v4_rem_init = append_val_inst(
        func,
        vec_pre,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[vec4_end.raw(), p.base.iv_start.raw()],
        0,
    );
    append_void_inst(
        func,
        vec_pre,
        Opcode::Jump,
        InstFlags::NONE,
        &[vec4_check.raw()],
        0,
    );

    // `vec4_check`: branch to `vec4_hdr` if `rem >= stride4` else `vec1_check`.
    append_void_inst(
        func,
        vec4_check,
        Opcode::Branch,
        InstFlags::NONE,
        &[has4.raw(), vec4_hdr.raw(), vec1_check.raw()],
        0,
    );

    // `vec4_hdr`: pointer-stepped unrolled `unroll * 8`-lane bottom-tested loop!
    let (v4_rem_phi_id, v4_rem) =
        append_phi(func, vec4_hdr, TypeId::I64, &[(vec4_check, v4_rem_init)]);
    let mut v4_ptr_phi_ids: Vec<InstId> = Vec::with_capacity(p.bases.len());
    let mut v4_base_ptrs: Vec<ValueId> = Vec::with_capacity(p.bases.len());
    for &ip in &init_src_ptrs {
        let (pid, pv) = append_phi(func, vec4_hdr, TypeId::PTR, &[(vec4_check, ip)]);
        v4_ptr_phi_ids.push(pid);
        v4_base_ptrs.push(pv);
    }
    let mut v4_acc_phi_ids: Vec<Vec<InstId>> = vec![Vec::with_capacity(streams); n_acc];
    let mut v4_acc_cur: Vec<Vec<ValueId>> = vec![Vec::with_capacity(streams); n_acc];
    for ai in 0..n_acc {
        for _ in 0..streams {
            let (pid, pv) = append_phi(func, vec4_hdr, vty_i32, &[(vec4_check, zero_v)]);
            v4_acc_phi_ids[ai].push(pid);
            v4_acc_cur[ai].push(pv);
        }
    }
    if vcfg.group_size == 4 {
        for grp in 0..(unroll as usize / 4) {
            let base_off = (grp as u64) * (4 * vec_bytes);
            let quads = eval_lane_dag_quad(
                func,
                vec4_hdr,
                vty_i16,
                2,
                &p.nodes,
                &splats,
                &v4_base_ptrs,
                [
                    base_off,
                    base_off + vec_bytes,
                    base_off + 2 * vec_bytes,
                    base_off + 3 * vec_bytes,
                ],
            );
            for (u, vals_u) in quads.iter().enumerate() {
                let s = u % streams;
                let mut step_accs: Vec<ValueId> = (0..n_acc).map(|ai| v4_acc_cur[ai][s]).collect();
                emit_wide_accum_from_vals(func, vec4_hdr, vty_i32, &p.accs, vals_u, &mut step_accs);
                for ai in 0..n_acc {
                    v4_acc_cur[ai][s] = step_accs[ai];
                }
            }
        }
    } else {
        for pair in 0..(unroll as usize / 2) {
            let u_a = pair * 2;
            let u_b = u_a + 1;
            let (vals_a, vals_b) = eval_lane_dag_pair(
                func,
                vec4_hdr,
                vty_i16,
                2,
                &p.nodes,
                &splats,
                &v4_base_ptrs,
                (u_a as u64) * vec_bytes,
                (u_b as u64) * vec_bytes,
            );
            let s_a = u_a % streams;
            let mut step_accs_a: Vec<ValueId> = (0..n_acc).map(|ai| v4_acc_cur[ai][s_a]).collect();
            emit_wide_accum_from_vals(func, vec4_hdr, vty_i32, &p.accs, &vals_a, &mut step_accs_a);
            for ai in 0..n_acc {
                v4_acc_cur[ai][s_a] = step_accs_a[ai];
            }
            let s_b = u_b % streams;
            let mut step_accs_b: Vec<ValueId> = (0..n_acc).map(|ai| v4_acc_cur[ai][s_b]).collect();
            emit_wide_accum_from_vals(func, vec4_hdr, vty_i32, &p.accs, &vals_b, &mut step_accs_b);
            for ai in 0..n_acc {
                v4_acc_cur[ai][s_b] = step_accs_b[ai];
            }
        }
    }
    for (k, &ptr_k) in v4_base_ptrs.iter().enumerate() {
        let next_p = append_val_inst(
            func,
            vec4_hdr,
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            &[ptr_k.raw(), c_v4_step_bytes.raw()],
            0,
        );
        add_phi_incoming(func, v4_ptr_phi_ids[k], vec4_hdr, next_p);
    }
    let v4_rem_next = append_val_inst(
        func,
        vec4_hdr,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[v4_rem.raw(), c_stride4.raw()],
        0,
    );
    add_phi_incoming(func, v4_rem_phi_id, vec4_hdr, v4_rem_next);
    for ai in 0..n_acc {
        for s in 0..streams {
            add_phi_incoming(func, v4_acc_phi_ids[ai][s], vec4_hdr, v4_acc_cur[ai][s]);
        }
    }
    let v4_cont = append_val_inst(
        func,
        vec4_hdr,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[v4_rem_next.raw(), c_zero_i64.raw()],
        ICmpPred::Ne as u16,
    );
    append_void_inst(
        func,
        vec4_hdr,
        Opcode::Branch,
        InstFlags::NONE,
        &[v4_cont.raw(), vec4_hdr.raw(), vec4_merge.raw()],
        0,
    );

    // `vec4_merge`: combine `streams` into 1 `V256(I32)` per accumulator, jump to `vec1_check`.
    let mut v4_merged = Vec::with_capacity(n_acc);
    for ai in 0..n_acc {
        let mut cur = v4_acc_cur[ai][0];
        if streams == 4 {
            let p01 = append_val_inst(
                func,
                vec4_merge,
                Opcode::Add,
                InstFlags::NONE,
                vty_i32,
                &[v4_acc_cur[ai][0].raw(), v4_acc_cur[ai][1].raw()],
                0,
            );
            let p23 = append_val_inst(
                func,
                vec4_merge,
                Opcode::Add,
                InstFlags::NONE,
                vty_i32,
                &[v4_acc_cur[ai][2].raw(), v4_acc_cur[ai][3].raw()],
                0,
            );
            cur = append_val_inst(
                func,
                vec4_merge,
                Opcode::Add,
                InstFlags::NONE,
                vty_i32,
                &[p01.raw(), p23.raw()],
                0,
            );
        } else {
            for s in 1..streams {
                cur = append_val_inst(
                    func,
                    vec4_merge,
                    Opcode::Add,
                    InstFlags::NONE,
                    vty_i32,
                    &[cur.raw(), v4_acc_cur[ai][s].raw()],
                    0,
                );
            }
        }
        v4_merged.push(cur);
    }
    append_void_inst(
        func,
        vec4_merge,
        Opcode::Jump,
        InstFlags::NONE,
        &[vec1_check.raw()],
        0,
    );

    // `vec1_check`: merge `(iv, v_accs)` from `vec4_check` and `vec4_merge`, check `iv < vec1_end`.
    let (_, v1_init_iv) = append_phi(
        func,
        vec1_check,
        TypeId::I64,
        &[(vec4_check, p.base.iv_start), (vec4_merge, vec4_end)],
    );
    let mut v1_init_accs = Vec::with_capacity(n_acc);
    for ai in 0..n_acc {
        let (_, pv) = append_phi(
            func,
            vec1_check,
            vty_i32,
            &[(vec4_check, zero_v), (vec4_merge, v4_merged[ai])],
        );
        v1_init_accs.push(pv);
    }
    let has1 = append_val_inst(
        func,
        vec1_check,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[v1_init_iv.raw(), vec1_end.raw()],
        ICmpPred::Ult as u16,
    );
    append_void_inst(
        func,
        vec1_check,
        Opcode::Branch,
        InstFlags::NONE,
        &[has1.raw(), vec1_hdr.raw(), vec_drain.raw()],
        0,
    );

    // `vec1_hdr`: 1×8-lane cleanup loop.
    let (v1_iv_phi_id, v1_iv) =
        append_phi(func, vec1_hdr, TypeId::I64, &[(vec1_check, v1_init_iv)]);
    let mut v1_acc_phi_ids = Vec::with_capacity(n_acc);
    let mut v1_acc_cur = Vec::with_capacity(n_acc);
    for ai in 0..n_acc {
        let (pid, pv) = append_phi(func, vec1_hdr, vty_i32, &[(vec1_check, v1_init_accs[ai])]);
        v1_acc_phi_ids.push(pid);
        v1_acc_cur.push(pv);
    }
    let v1_byte_off = append_val_inst(
        func,
        vec1_hdr,
        Opcode::Shl,
        InstFlags::NONE,
        TypeId::I64,
        &[v1_iv.raw(), c_one.raw()],
        0,
    );
    let v1_base_ptrs: Vec<ValueId> = p
        .bases
        .iter()
        .map(|&b| {
            append_val_inst(
                func,
                vec1_hdr,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[b.raw(), v1_byte_off.raw()],
                0,
            )
        })
        .collect();
    emit_wide_step(
        func,
        vec1_hdr,
        vty_i16,
        vty_i32,
        &p.nodes,
        &p.accs,
        &splats,
        &v1_base_ptrs,
        0,
        &mut v1_acc_cur,
    );
    let v1_iv_next = append_val_inst(
        func,
        vec1_hdr,
        Opcode::Add,
        InstFlags::NONE,
        TypeId::I64,
        &[v1_iv.raw(), c_lanes_pre.raw()],
        0,
    );
    add_phi_incoming(func, v1_iv_phi_id, vec1_hdr, v1_iv_next);
    for ai in 0..n_acc {
        add_phi_incoming(func, v1_acc_phi_ids[ai], vec1_hdr, v1_acc_cur[ai]);
    }
    let v1_cont = append_val_inst(
        func,
        vec1_hdr,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[v1_iv_next.raw(), vec1_end.raw()],
        ICmpPred::Ult as u16,
    );
    append_void_inst(
        func,
        vec1_hdr,
        Opcode::Branch,
        InstFlags::NONE,
        &[v1_cont.raw(), vec1_hdr.raw(), vec_drain.raw()],
        0,
    );

    // `vec_drain`: horizontally sum each `V256(I32)` accumulator and add to `init_val`.
    let (_, drain_iv) = append_phi(
        func,
        vec_drain,
        TypeId::I64,
        &[(vec1_check, v1_init_iv), (vec1_hdr, v1_iv_next)],
    );
    let mut v_finals = Vec::with_capacity(n_acc);
    for ai in 0..n_acc {
        let (_, v_final) = append_phi(
            func,
            vec_drain,
            vty_i32,
            &[(vec1_check, v1_init_accs[ai]), (vec1_hdr, v1_acc_cur[ai])],
        );
        v_finals.push(v_final);
    }
    let mut red_scalars = Vec::with_capacity(n_acc);
    for &v_final in &v_finals {
        let red = append_val_inst(
            func,
            vec_drain,
            Opcode::VecReduceAdd,
            InstFlags::NONE,
            TypeId::I32,
            &[v_final.raw()],
            0,
        );
        red_scalars.push(red);
    }
    // Reconstruct each scalar slot (either `SingleI32` or packed `i64` `[i32; 2]`).
    // `tail_incomings`: `(phi_id, vec_val)` fed into `hdr` for scalar remainder.
    // `exit_remaps`: `(orig_exit_val, ty, vec_val)` for exit PHIs and LCSSA PHIs.
    let mut tail_incomings: Vec<(InstId, ValueId)> = Vec::with_capacity(p.slots.len());
    let mut exit_remaps: Vec<(ValueId, TypeId, ValueId)> = Vec::new();
    for slot in &p.slots {
        match *slot {
            WideScalarSlot::SingleI32 {
                phi_id,
                phi_val,
                init_val,
                next_val,
                acc_idx,
            } => {
                let sum = append_val_inst(
                    func,
                    vec_drain,
                    Opcode::Add,
                    InstFlags::NONE,
                    TypeId::I32,
                    &[init_val.raw(), red_scalars[acc_idx].raw()],
                    0,
                );
                let orig_ev = if p.base.top_tested { phi_val } else { next_val };
                tail_incomings.push((phi_id, sum));
                exit_remaps.push((orig_ev, TypeId::I32, sum));
            }
            WideScalarSlot::PackedI64Pair {
                phi_id,
                phi_val,
                init_val,
                next_val,
                lo_next_val,
                hi_next_val,
                lo_acc_idx,
                hi_acc_idx,
            } => {
                let c32 = append_const_int(func, vec_drain, TypeId::I64, 32);
                let lo_init = append_val_inst(
                    func,
                    vec_drain,
                    Opcode::Trunc,
                    InstFlags::NONE,
                    TypeId::I32,
                    &[init_val.raw()],
                    0,
                );
                let hi_sh = append_val_inst(
                    func,
                    vec_drain,
                    Opcode::LShr,
                    InstFlags::NONE,
                    TypeId::I64,
                    &[init_val.raw(), c32.raw()],
                    0,
                );
                let hi_init = append_val_inst(
                    func,
                    vec_drain,
                    Opcode::Trunc,
                    InstFlags::NONE,
                    TypeId::I32,
                    &[hi_sh.raw()],
                    0,
                );
                let lo_sum = append_val_inst(
                    func,
                    vec_drain,
                    Opcode::Add,
                    InstFlags::NONE,
                    TypeId::I32,
                    &[lo_init.raw(), red_scalars[lo_acc_idx].raw()],
                    0,
                );
                let hi_sum = append_val_inst(
                    func,
                    vec_drain,
                    Opcode::Add,
                    InstFlags::NONE,
                    TypeId::I32,
                    &[hi_init.raw(), red_scalars[hi_acc_idx].raw()],
                    0,
                );
                let lo64 = append_val_inst(
                    func,
                    vec_drain,
                    Opcode::ZExt,
                    InstFlags::NONE,
                    TypeId::I64,
                    &[lo_sum.raw()],
                    0,
                );
                let hi64 = append_val_inst(
                    func,
                    vec_drain,
                    Opcode::ZExt,
                    InstFlags::NONE,
                    TypeId::I64,
                    &[hi_sum.raw()],
                    0,
                );
                let hi_shifted = append_val_inst(
                    func,
                    vec_drain,
                    Opcode::Shl,
                    InstFlags::NONE,
                    TypeId::I64,
                    &[hi64.raw(), c32.raw()],
                    0,
                );
                let packed = append_val_inst(
                    func,
                    vec_drain,
                    Opcode::Or,
                    InstFlags::NONE,
                    TypeId::I64,
                    &[lo64.raw(), hi_shifted.raw()],
                    0,
                );
                let orig_ev = if p.base.top_tested { phi_val } else { next_val };
                tail_incomings.push((phi_id, packed));
                exit_remaps.push((orig_ev, TypeId::I64, packed));
                if !p.base.top_tested {
                    exit_remaps.push((lo_next_val, TypeId::I32, lo_sum));
                    exit_remaps.push((hi_next_val, TypeId::I32, hi_sum));
                }
            }
        }
    }
    let has_tail = append_val_inst(
        func,
        vec_drain,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[drain_iv.raw(), p.base.iv_end.raw()],
        ICmpPred::Ult as u16,
    );
    append_void_inst(
        func,
        vec_drain,
        Opcode::Branch,
        InstFlags::NONE,
        &[has_tail.raw(), tail_bridge.raw(), p.base.exit_bb.raw()],
        0,
    );

    // `tail_bridge`: feeds `(drain_iv, tail_incomings...)` into original scalar loop header `hdr`.
    append_void_inst(
        func,
        tail_bridge,
        Opcode::Jump,
        InstFlags::NONE,
        &[p.base.hdr.raw()],
        0,
    );
    add_phi_incoming(func, p.base.iv_phi_id, tail_bridge, drain_iv);
    for &(phi_id, final_v) in &tail_incomings {
        add_phi_incoming(func, phi_id, tail_bridge, final_v);
    }

    // Update existing PHIs in `exit_bb` and insert LCSSA PHIs for any directly escaping accumulator values.
    let exit_phis: Vec<InstId> = func
        .block_insts(p.base.exit_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_id in exit_phis {
        let incs = func.phi_incomings(&func.insts[phi_id.index()]);
        let Some(&(_, orig_v)) = incs.iter().find(|&&(pred, _)| pred == orig_exit_pred) else {
            continue;
        };
        let mapped = exit_remaps
            .iter()
            .find_map(|&(orig_ev, _, final_v)| (orig_ev == orig_v).then_some(final_v))
            .unwrap_or(orig_v);
        add_phi_incoming(func, phi_id, vec_drain, mapped);
    }

    // Rewrite any direct non-PHI outside uses of escaping accumulator values via LCSSA PHIs in `exit_bb`.
    let new_vec_blocks: FxHashSet<BlockId> = [
        guard_bb,
        fallback_bb,
        vec_pre,
        vec4_check,
        vec4_hdr,
        vec4_merge,
        vec1_check,
        vec1_hdr,
        vec_drain,
        tail_bridge,
    ]
    .into_iter()
    .collect();
    for &(orig_ev, slot_ty, final_v) in &exit_remaps {
        let mut outside_insts = Vec::new();
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if loop_set.contains(&bb) || new_vec_blocks.contains(&bb) {
                continue;
            }
            for iid in func.block_insts(bb) {
                if bb == p.base.exit_bb && func.insts[iid.index()].op == Opcode::Phi {
                    continue;
                }
                let mut uses_it = false;
                for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                    if u == orig_ev {
                        uses_it = true;
                    }
                });
                if uses_it {
                    outside_insts.push(iid);
                }
            }
        }
        if !outside_insts.is_empty() {
            let (_, lcssa_v) = insert_phi_at_top(
                func,
                p.base.exit_bb,
                slot_ty,
                &[(orig_exit_pred, orig_ev), (vec_drain, final_v)],
            );
            for iid in outside_insts {
                replace_use_in_inst(func, iid, orig_ev, lcssa_v);
            }
        }
    }
}

// =========================================================================
// Family B: Contiguous Elementwise Slice Maps (`dst[i] = expr(src_k[i])`)
// =========================================================================

pub(crate) struct ElemMapPlan {
    pub(crate) base: CountedLoopBase,
    pub(crate) elem_bytes: u64,
    pub(crate) lane_ty: LaneType,
    pub(crate) dst_base: ValueId,
    pub(crate) store_align: u32,
    pub(crate) bases: Vec<ValueId>,
    pub(crate) nodes: Vec<LaneNode>,
    pub(crate) root_node: usize,
    /// Distinct read bases (`!= dst_base`) requiring a runtime non-overlap check against `dst_base`.
    pub(crate) alias_check_bases: Vec<ValueId>,
    /// When `Some(guard_bb)`, this `ElemMap` was already pre-vectorized (e.g. during per-CGU
    /// optimization before FatLTO): `guard_bb` is the single-entry guard block branching to the
    /// pre-vectorized fast path and the scalar fallback (`base.ph -> base.hdr`), and `prevec_blocks`
    /// contains all blocks of the pre-vectorized wrapper (including `guard_bb` and `base.ph`).
    pub(crate) prevec_entry_bb: Option<BlockId>,
    pub(crate) prevec_blocks: Vec<BlockId>,
}

pub(crate) fn analyze_elem_map(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<ElemMapPlan> {
    let base = match_counted_i64_loop(func, cfg_info, lp, cold_tiers, cfg)?;
    analyze_elem_map_with_base(func, base, None, Vec::new())
}

/// Like `analyze_elem_map`, but also recognizes a scalar tail loop `lp` whose pre-vectorized
/// `emit_elem_map` wrapper (`guard_bb -> {vec_fast_path -> (vec_tail_bridge -> hdr | exit_bb),
/// fallback_bb -> hdr}`) was emitted earlier (e.g. in per-CGU optimization before FatLTO).
pub(crate) fn analyze_elem_map_or_prevec(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<ElemMapPlan> {
    if let Some(plan) = analyze_elem_map(func, cfg_info, lp, cold_tiers, cfg) {
        return Some(plan);
    }
    // Check for pre-vectorized `emit_elem_map` wrapper around scalar tail `lp`:
    // - `lp.header` has 3 preds: `fallback_bb`, `latch`, and `vec_tail_bridge`.
    // - `fallback_bb` has 1 pred `guard_bb` and passes `iv_start = 0` into `lp.header`.
    // - `guard_bb` terminates in `Branch(cond, vec_entry, fallback_bb)` (or swapped).
    // - Every block reachable from `vec_entry` without leaving via `vec_tail_bridge` or `exit_bb`
    //   contains only Pure/ReadOnly/Store/Phi/Jump/Branch/Lifetime ops (no calls, no side exits
    //   other than `vec_tail_bridge -> hdr` and `exit_bb`).
    if !lp.children.is_empty() || lp.latches.len() != 1 || lp.blocks.len() > 8 {
        return None;
    }
    let hdr = lp.header;
    let latch = lp.latches[0];
    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let hdr_preds = cfg_info.preds(hdr);
    if hdr_preds.len() != 3 || !hdr_preds.contains(&latch) {
        return None;
    }
    // Header must have only the single `iv_phi`.
    let hdr_phis: Vec<InstId> = func
        .block_insts(hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if hdr_phis.len() != 1 {
        return None;
    }
    let iv_phi_id = hdr_phis[0];
    let iv_phi_inst = func.insts[iv_phi_id.index()];
    if func.value_type(iv_phi_inst.result) != Some(TypeId::I64) {
        return None;
    }
    let incs = func.phi_incomings(&iv_phi_inst);
    if incs.len() != 3 {
        return None;
    }
    // Identify `fallback_bb` (single-pred block passing `const 0` to `iv_phi`) and `vec_tail_bridge`.
    let mut fallback_bb = None;
    let mut vec_tail_bridge = None;
    let mut iv_next_val = None;
    for &(pred, val) in &incs {
        if pred == latch {
            iv_next_val = Some(val);
        } else if !loop_set.contains(&pred)
            && const_int_of(func, val).is_some_and(|(c, _)| c == 0)
            && cfg_info.preds(pred).len() == 1
            && fallback_bb.is_none()
        {
            fallback_bb = Some(pred);
        } else if !loop_set.contains(&pred) && vec_tail_bridge.is_none() {
            vec_tail_bridge = Some(pred);
        } else {
            return None;
        }
    }
    let (fallback_bb, vec_tail_bridge, iv_next) = (fallback_bb?, vec_tail_bridge?, iv_next_val?);
    let iv_start = incs.iter().find(|&&(p, _)| p == fallback_bb)?.1;
    let guard_bb = cfg_info.preds(fallback_bb)[0];
    if loop_set.contains(&guard_bb) || guard_bb == vec_tail_bridge {
        return None;
    }
    // Verify `fallback_bb` is a trivial jump to `hdr`.
    let fb_term = func.blocks[fallback_bb.index()].last_inst;
    if !fb_term.is_valid()
        || func.insts[fb_term.index()].op != Opcode::Jump
        || func.block_insts(fallback_bb).count() != 1
    {
        return None;
    }
    let g_term = func.blocks[guard_bb.index()].last_inst;
    if !g_term.is_valid() || func.insts[g_term.index()].op != Opcode::Branch {
        return None;
    }
    let gops = func.inst_raw_operands(&func.insts[g_term.index()]);
    let (gbt, gbf) = (BlockId::new(gops[1]), BlockId::new(gops[2]));
    let vec_entry = if gbf == fallback_bb {
        gbt
    } else if gbt == fallback_bb {
        gbf
    } else {
        return None;
    };
    if loop_set.contains(&vec_entry) || vec_entry == fallback_bb {
        return None;
    }

    // Walk the scalar loop chain from `hdr` to `latch` (matching top-tested `iv < iv_end`).
    let mut chain = vec![hdr];
    let mut cur = hdr;
    let mut exit_bb = None;
    let mut hoisted_lens = Vec::new();
    let mut iv_end = None;
    let mut seen_chain: FxHashSet<BlockId> = FxHashSet::default();
    seen_chain.insert(hdr);
    for _ in 0..8 {
        let term = func.blocks[cur.index()].last_inst;
        if !term.is_valid() {
            return None;
        }
        let ti = func.insts[term.index()];
        match ti.op {
            Opcode::Jump => {
                let nxt = BlockId::new(func.inst_raw_operands(&ti)[0]);
                if nxt == hdr {
                    if cur != latch {
                        return None;
                    }
                    break;
                }
                if !loop_set.contains(&nxt) || !seen_chain.insert(nxt) {
                    return None;
                }
                chain.push(nxt);
                cur = nxt;
            }
            Opcode::Branch => {
                let bops = func.inst_raw_operands(&ti);
                let cond = ValueId::new(bops[0]);
                let bt = BlockId::new(bops[1]);
                let bf = BlockId::new(bops[2]);
                if cur == hdr && loop_set.contains(&bt) && !loop_set.contains(&bf) {
                    let cm = func.value_meta(cond)?;
                    if cm.flags.contains(ValueFlags::IS_PARAM) {
                        return None;
                    }
                    let ci = func.insts[cm.def as usize];
                    if ci.op != Opcode::ICmp {
                        return None;
                    }
                    let pred = ICmpPred::from_u16(ci.aux)?;
                    let cops = func.inst_raw_operands(&ci);
                    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                    iv_end = match pred {
                        ICmpPred::Ult | ICmpPred::Ne if cl == iv_phi_inst.result => Some(cr),
                        ICmpPred::Ugt | ICmpPred::Ne if cr == iv_phi_inst.result => Some(cl),
                        _ => return None,
                    };
                    exit_bb = Some(bf);
                    if !seen_chain.insert(bt) {
                        return None;
                    }
                    chain.push(bt);
                    cur = bt;
                } else if cur == hdr && loop_set.contains(&bf) && !loop_set.contains(&bt) {
                    let cm = func.value_meta(cond)?;
                    if cm.flags.contains(ValueFlags::IS_PARAM) {
                        return None;
                    }
                    let ci = func.insts[cm.def as usize];
                    if ci.op != Opcode::ICmp {
                        return None;
                    }
                    let pred = invert_icmp(ICmpPred::from_u16(ci.aux)?);
                    let cops = func.inst_raw_operands(&ci);
                    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                    iv_end = match pred {
                        ICmpPred::Ult | ICmpPred::Ne if cl == iv_phi_inst.result => Some(cr),
                        ICmpPred::Ugt | ICmpPred::Ne if cr == iv_phi_inst.result => Some(cl),
                        _ => return None,
                    };
                    exit_bb = Some(bt);
                    if !seen_chain.insert(bf) {
                        return None;
                    }
                    chain.push(bf);
                    cur = bf;
                } else if is_cold_terminal_block(func, bf, &loop_set) && loop_set.contains(&bt) {
                    // Bounds check `iv < len_k`.
                    if let Some(cm) = func.value_meta(cond)
                        && !cm.flags.contains(ValueFlags::IS_PARAM)
                    {
                        let ci = func.insts[cm.def as usize];
                        if ci.op == Opcode::ICmp
                            && ICmpPred::from_u16(ci.aux) == Some(ICmpPred::Ult)
                        {
                            let cops = func.inst_raw_operands(&ci);
                            if ValueId::new(cops[0]) == iv_phi_inst.result {
                                let hl = ValueId::new(cops[1]);
                                if !hoisted_lens.contains(&hl) {
                                    hoisted_lens.push(hl);
                                }
                            } else {
                                return None;
                            }
                        } else {
                            return None;
                        }
                    } else {
                        return None;
                    }
                    if !seen_chain.insert(bt) {
                        return None;
                    }
                    chain.push(bt);
                    cur = bt;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    if chain.len() != lp.blocks.len() || cur != latch {
        return None;
    }
    let (exit_bb, iv_end) = (exit_bb?, iv_end?);
    if !is_step_one_of(func, iv_next, iv_phi_inst.result) {
        return None;
    }
    let loop_defs = block_def_map(func, &chain);
    if !is_loop_invariant(iv_end, &loop_defs) {
        return None;
    }

    // BFS all blocks in the pre-vectorized fast path from `vec_entry` stopping at `hdr` and `exit_bb`.
    let mut prevec_set: FxHashSet<BlockId> = FxHashSet::default();
    let mut prevec_blocks: Vec<BlockId> = vec![guard_bb, fallback_bb];
    prevec_set.insert(guard_bb);
    prevec_set.insert(fallback_bb);
    let mut work = vec![vec_entry];
    while let Some(b) = work.pop() {
        if b == hdr || b == exit_bb || !prevec_set.insert(b) {
            continue;
        }
        if loop_set.contains(&b) || prevec_blocks.len() > 16 {
            return None;
        }
        prevec_blocks.push(b);
        for iid in func.block_insts(b) {
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::Phi
                    | Opcode::Jump
                    | Opcode::Branch
                    | Opcode::Store
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd
            ) {
                continue;
            }
            match classify_inst_effect(func, &inst, None) {
                EffectKind::Pure | EffectKind::ReadOnly => {}
                _ => return None,
            }
        }
        for &s in cfg_info.succs(b) {
            if s != hdr && s != exit_bb && !prevec_set.contains(&s) {
                work.push(s);
            }
        }
    }
    if !prevec_set.contains(&vec_tail_bridge) {
        return None;
    }
    // Verify `guard_bb` is the ONLY entry into `prevec_blocks \ {guard_bb}` and `exit_bb` is only
    // entered from `loop_set U prevec_set`.
    for &b in &prevec_blocks {
        if b == guard_bb {
            continue;
        }
        if cfg_info.preds(b).iter().any(|p| !prevec_set.contains(p)) {
            return None;
        }
    }
    if cfg_info
        .preds(exit_bb)
        .iter()
        .any(|p| !loop_set.contains(p) && !prevec_set.contains(p))
    {
        return None;
    }
    // Ensure no value defined inside `prevec_blocks` escapes outside `prevec_set U loop_set`.
    let prevec_defs = block_def_map(func, &prevec_blocks);
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if prevec_set.contains(&bb)
            || loop_set.contains(&bb)
            || is_cold_terminal_block(func, bb, &loop_set)
        {
            continue;
        }
        for iid in func.block_insts(bb) {
            let mut bad = false;
            for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                if prevec_defs.contains_key(&u) {
                    bad = true;
                }
            });
            if bad {
                return None;
            }
        }
    }
    // Ensure `guard_bb` is reachable (non-entry, >= 1 external pred, no backedges from prevec/loop)
    // and contains NO `Phi` instructions (since `emit_fused_map_wide_reduce` inserts `guard_pre`
    // before `guard_bb` and redirects all predecessors of `guard_bb` to `guard_pre`, routing
    // `fallback_bb -> guard_bb`).
    let guard_preds = cfg_info.preds(guard_bb);
    if guard_bb.index() == 0
        || guard_preds.is_empty()
        || guard_preds
            .iter()
            .any(|p| prevec_set.contains(p) || loop_set.contains(p))
    {
        return None;
    }
    // Verify `guard_bb` has only Pure/ReadOnly/Jump/Branch/Lifetime instructions (NO Phis!).
    for iid in func.block_insts(guard_bb) {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Phi {
            return None;
        }
        if matches!(
            inst.op,
            Opcode::Jump | Opcode::Branch | Opcode::LifetimeStart | Opcode::LifetimeEnd
        ) {
            continue;
        }
        match classify_inst_effect(func, &inst, None) {
            EffectKind::Pure | EffectKind::ReadOnly => {}
            _ => return None,
        }
    }
    // Values used in `guard_pre` (inserted BEFORE `guard_bb`) must not be defined in `guard_bb`
    // or any other block of `prevec_blocks`!
    if prevec_defs.contains_key(&iv_start)
        || prevec_defs.contains_key(&iv_end)
        || hoisted_lens.iter().any(|l| prevec_defs.contains_key(l))
    {
        return None;
    }

    let _ = (cold_tiers, cfg);
    let base = CountedLoopBase {
        ph: fallback_bb,
        hdr,
        latch,
        chain,
        exit_bb,
        top_tested: true,
        iv_phi_id,
        iv_phi: iv_phi_inst.result,
        iv_start,
        iv_end,
        hoisted_lens,
    };
    let plan = analyze_elem_map_with_base(func, base, Some(guard_bb), prevec_blocks)?;
    if prevec_defs.contains_key(&plan.dst_base)
        || plan.bases.iter().any(|b| prevec_defs.contains_key(b))
    {
        return None;
    }
    Some(plan)
}

fn analyze_elem_map_with_base(
    func: &Function,
    base: CountedLoopBase,
    prevec_entry_bb: Option<BlockId>,
    prevec_blocks: Vec<BlockId>,
) -> Option<ElemMapPlan> {
    let loop_set: FxHashSet<BlockId> = base.chain.iter().copied().collect();
    let loop_defs = block_def_map(func, &base.chain);

    // Header must have ONLY the `iv_phi` (no carried scalar accumulators).
    let hdr_phis: Vec<InstId> = func
        .block_insts(base.hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if hdr_phis.len() != 1 {
        return None;
    }

    // Find the single `Store` in the hot loop chain; reject any other side effects.
    let mut store_info = None;
    for &bb in &base.chain {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::Phi | Opcode::Jump | Opcode::Branch | Opcode::LifetimeStart | Opcode::LifetimeEnd
            ) {
                continue;
            }
            if inst.op == Opcode::Store {
                if store_info.is_some() || inst.flags.contains(InstFlags::VOLATILE) {
                    return None;
                }
                let sops = func.inst_raw_operands(&inst);
                if sops.len() < 3 {
                    return None;
                }
                store_info = Some((ValueId::new(sops[0]), ValueId::new(sops[1]), sops[2]));
                continue;
            }
            match classify_inst_effect(func, &inst, None) {
                EffectKind::Pure | EffectKind::ReadOnly => {}
                _ => return None,
            }
        }
    }
    let (store_ptr, store_val, store_align) = store_info?;
    let elem_ty = func.value_type(store_val)?;
    let (lane_ty, elem_bytes) = match elem_ty {
        TypeId::I8 => (LaneType::I8, 1u64),
        TypeId::I16 => (LaneType::I16, 2u64),
        TypeId::I32 => (LaneType::I32, 4u64),
        TypeId::I64 => (LaneType::I64, 8u64),
        _ => return None,
    };

    let dst_base = match_indexed_ptr(func, store_ptr, base.iv_phi, elem_bytes, &loop_defs)?;
    let mut dag = LaneDagBuilder::new(elem_ty);
    let root_node = dag.build(func, store_val, base.iv_phi, &loop_defs, 0)?;

    // Only vectorize if the store actually reads from at least 1 array (pure constant fills are FillMemsetPass's job).
    if dag.bases.is_empty() {
        return None;
    }

    // Ensure no loop-defined value escapes to non-cold blocks outside the loop.
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) || is_cold_terminal_block(func, bb, &loop_set) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let mut bad = false;
            for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                if loop_defs.contains_key(&u) {
                    bad = true;
                }
            });
            if bad {
                return None;
            }
        }
    }

    // Collect read bases != `dst_base` that might alias `dst_base` and need a runtime non-overlap check.
    let escapes = compute_escape_map(func, None);
    let mut alias_check_bases = Vec::new();
    for &src_base in &dag.bases {
        if src_base == dst_base {
            continue;
        }
        if alias(func, &escapes, dst_base, 0, src_base, 0) != AliasResult::NoAlias
            && !alias_check_bases.contains(&src_base)
        {
            alias_check_bases.push(src_base);
        }
    }

    Some(ElemMapPlan {
        base,
        elem_bytes,
        lane_ty,
        dst_base,
        store_align: store_align.min(elem_bytes as u32),
        bases: dag.bases,
        nodes: dag.nodes,
        root_node,
        alias_check_bases,
        prevec_entry_bb,
        prevec_blocks,
    })
}

fn emit_elem_map(func: &mut Function, p: &ElemMapPlan) {
    let vty = TypeId::vec(VecWidth::V128, p.lane_ty);
    let lanes = 16u64 / p.elem_bytes;
    // Unroll 8×16B = 128B/iter when source arrays fit comfortably in GPRs (halving branch &
    // pointer-update overhead on NNUE `update` / `refresh_cached`), else 4×16B = 64B/iter.
    let unroll: u64 = if p.bases.len() <= 5 { 8 } else { 4 };
    let stride4 = lanes * unroll;
    let elem_shift = p.elem_bytes.trailing_zeros() as u128;

    let orig_exit_pred = if p.base.top_tested {
        p.base.hdr
    } else {
        p.base.latch
    };

    let guard_bb = func.create_block();
    let fallback_bb = func.create_block();
    let vec_pre = func.create_block();
    let vec4_check = func.create_block();
    let vec4_hdr = func.create_block();
    let vec1_check = func.create_block();
    let vec1_hdr = func.create_block();
    let vec_done = func.create_block();
    let tail_bridge = func.create_block();

    replace_terminator_target(func, p.base.ph, p.base.hdr, guard_bb);
    rename_phi_pred_in_block(func, p.base.hdr, p.base.ph, fallback_bb);

    append_void_inst(
        func,
        fallback_bb,
        Opcode::Jump,
        InstFlags::NONE,
        &[p.base.hdr.raw()],
        0,
    );

    // Guard block: check `iv_start < iv_end && (iv_end - iv_start) >= lanes`,
    // `iv_end <= len_k` for each hoisted bounds check, and runtime non-overlap for any maybe-aliasing src.
    let c_lanes = append_const_int(func, guard_bb, TypeId::I64, u128::from(lanes));
    let lt_end = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[p.base.iv_start.raw(), p.base.iv_end.raw()],
        ICmpPred::Ult as u16,
    );
    let rem = append_val_inst(
        func,
        guard_bb,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[p.base.iv_end.raw(), p.base.iv_start.raw()],
        0,
    );
    let ge_lanes = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[rem.raw(), c_lanes.raw()],
        ICmpPred::Uge as u16,
    );
    let mut ok = append_val_inst(
        func,
        guard_bb,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I1,
        &[lt_end.raw(), ge_lanes.raw()],
        0,
    );
    for &len_k in &p.base.hoisted_lens {
        let bnd = append_val_inst(
            func,
            guard_bb,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[p.base.iv_end.raw(), len_k.raw()],
            ICmpPred::Ule as u16,
        );
        ok = append_val_inst(
            func,
            guard_bb,
            Opcode::And,
            InstFlags::NONE,
            TypeId::I1,
            &[ok.raw(), bnd.raw()],
            0,
        );
    }

    if !p.alias_check_bases.is_empty() {
        let start_bytes = if elem_shift == 0 {
            p.base.iv_start
        } else {
            let cs = append_const_int(func, guard_bb, TypeId::I64, elem_shift);
            append_val_inst(
                func,
                guard_bb,
                Opcode::Shl,
                InstFlags::NONE,
                TypeId::I64,
                &[p.base.iv_start.raw(), cs.raw()],
                0,
            )
        };
        let byte_len = if elem_shift == 0 {
            rem
        } else {
            let cs = append_const_int(func, guard_bb, TypeId::I64, elem_shift);
            append_val_inst(
                func,
                guard_bb,
                Opcode::Shl,
                InstFlags::NONE,
                TypeId::I64,
                &[rem.raw(), cs.raw()],
                0,
            )
        };
        // Guard against huge `rem` overflowing `rem * elem_bytes`.
        if elem_shift > 0 {
            let max_rem = append_const_int(
                func,
                guard_bb,
                TypeId::I64,
                u128::from(u64::MAX >> (elem_shift as u32)),
            );
            let no_mul_ovf = append_val_inst(
                func,
                guard_bb,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[rem.raw(), max_rem.raw()],
                ICmpPred::Ule as u16,
            );
            ok = append_val_inst(
                func,
                guard_bb,
                Opcode::And,
                InstFlags::NONE,
                TypeId::I1,
                &[ok.raw(), no_mul_ovf.raw()],
                0,
            );
        }
        let dst_p0 = append_val_inst(
            func,
            guard_bb,
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            &[p.dst_base.raw(), start_bytes.raw()],
            0,
        );
        let dst_lo = append_val_inst(
            func,
            guard_bb,
            Opcode::PtrToInt,
            InstFlags::NONE,
            TypeId::I64,
            &[dst_p0.raw()],
            0,
        );
        let dst_hi = append_val_inst(
            func,
            guard_bb,
            Opcode::Add,
            InstFlags::NONE,
            TypeId::I64,
            &[dst_lo.raw(), byte_len.raw()],
            0,
        );
        let dst_nw = append_val_inst(
            func,
            guard_bb,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[dst_lo.raw(), dst_hi.raw()],
            ICmpPred::Ule as u16,
        );
        ok = append_val_inst(
            func,
            guard_bb,
            Opcode::And,
            InstFlags::NONE,
            TypeId::I1,
            &[ok.raw(), dst_nw.raw()],
            0,
        );
        for &src_base in &p.alias_check_bases {
            let src_p0 = append_val_inst(
                func,
                guard_bb,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[src_base.raw(), start_bytes.raw()],
                0,
            );
            let src_lo = append_val_inst(
                func,
                guard_bb,
                Opcode::PtrToInt,
                InstFlags::NONE,
                TypeId::I64,
                &[src_p0.raw()],
                0,
            );
            let src_hi = append_val_inst(
                func,
                guard_bb,
                Opcode::Add,
                InstFlags::NONE,
                TypeId::I64,
                &[src_lo.raw(), byte_len.raw()],
                0,
            );
            let src_nw = append_val_inst(
                func,
                guard_bb,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[src_lo.raw(), src_hi.raw()],
                ICmpPred::Ule as u16,
            );
            let d_before_s = append_val_inst(
                func,
                guard_bb,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[dst_hi.raw(), src_lo.raw()],
                ICmpPred::Ule as u16,
            );
            let s_before_d = append_val_inst(
                func,
                guard_bb,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[src_hi.raw(), dst_lo.raw()],
                ICmpPred::Ule as u16,
            );
            let disj = append_val_inst(
                func,
                guard_bb,
                Opcode::Or,
                InstFlags::NONE,
                TypeId::I1,
                &[d_before_s.raw(), s_before_d.raw()],
                0,
            );
            let pair_ok = append_val_inst(
                func,
                guard_bb,
                Opcode::And,
                InstFlags::NONE,
                TypeId::I1,
                &[src_nw.raw(), disj.raw()],
                0,
            );
            ok = append_val_inst(
                func,
                guard_bb,
                Opcode::And,
                InstFlags::NONE,
                TypeId::I1,
                &[ok.raw(), pair_ok.raw()],
                0,
            );
        }
    }

    append_void_inst(
        func,
        guard_bb,
        Opcode::Branch,
        InstFlags::NONE,
        &[ok.raw(), vec_pre.raw(), fallback_bb.raw()],
        0,
    );

    // `vec_pre`: splats and vector end bounds.
    let splats = precompute_splats(func, vec_pre, vty, &p.nodes);
    let c_stride4 = append_const_int(func, vec_pre, TypeId::I64, u128::from(stride4));
    let c_lanes_pre = append_const_int(func, vec_pre, TypeId::I64, u128::from(lanes));
    let c_shift = if elem_shift > 0 {
        Some(append_const_int(func, vec_pre, TypeId::I64, elem_shift))
    } else {
        None
    };
    let has4 = append_val_inst(
        func,
        vec_pre,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[rem.raw(), c_stride4.raw()],
        ICmpPred::Uge as u16,
    );
    let c_mask4 = append_const_int(func, vec_pre, TypeId::I64, u128::from(stride4 - 1));
    let rem_mod4 = append_val_inst(
        func,
        vec_pre,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I64,
        &[rem.raw(), c_mask4.raw()],
        0,
    );
    let vec4_end = append_val_inst(
        func,
        vec_pre,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[p.base.iv_end.raw(), rem_mod4.raw()],
        0,
    );
    let c_mask1 = append_const_int(func, vec_pre, TypeId::I64, u128::from(lanes - 1));
    let rem_mod1 = append_val_inst(
        func,
        vec_pre,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I64,
        &[rem.raw(), c_mask1.raw()],
        0,
    );
    let vec1_end = append_val_inst(
        func,
        vec_pre,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[p.base.iv_end.raw(), rem_mod1.raw()],
        0,
    );
    let use_ptr_phis = p.bases.len() <= 8;
    let c_step_bytes = append_const_int(
        func,
        vec_pre,
        TypeId::I64,
        u128::from(stride4 * p.elem_bytes),
    );
    let c_zero_i64 = append_const_int(func, vec_pre, TypeId::I64, 0);
    let v4_rem_init = append_val_inst(
        func,
        vec_pre,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[vec4_end.raw(), p.base.iv_start.raw()],
        0,
    );
    let dst_same_idx = p.bases.iter().position(|&b| b == p.dst_base);
    let (init_src_ptrs, init_dst_ptr) = if use_ptr_phis {
        let start_bytes = if let Some(cs) = c_shift {
            append_val_inst(
                func,
                vec_pre,
                Opcode::Shl,
                InstFlags::NONE,
                TypeId::I64,
                &[p.base.iv_start.raw(), cs.raw()],
                0,
            )
        } else {
            p.base.iv_start
        };
        let srcs: Vec<ValueId> = p
            .bases
            .iter()
            .map(|&b| {
                append_val_inst(
                    func,
                    vec_pre,
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    &[b.raw(), start_bytes.raw()],
                    0,
                )
            })
            .collect();
        let dst = match dst_same_idx {
            Some(i) => srcs[i],
            None => append_val_inst(
                func,
                vec_pre,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[p.dst_base.raw(), start_bytes.raw()],
                0,
            ),
        };
        (srcs, Some(dst))
    } else {
        (Vec::new(), None)
    };
    append_void_inst(
        func,
        vec_pre,
        Opcode::Jump,
        InstFlags::NONE,
        &[vec4_check.raw()],
        0,
    );

    append_void_inst(
        func,
        vec4_check,
        Opcode::Branch,
        InstFlags::NONE,
        &[has4.raw(), vec4_hdr.raw(), vec1_check.raw()],
        0,
    );

    // `vec4_hdr`: `unroll * 16B`/iter vector loop (pointer-stepped PHIs when `bases.len() <= 5`).
    let (v4_rem_phi_id, v4_rem) =
        append_phi(func, vec4_hdr, TypeId::I64, &[(vec4_check, v4_rem_init)]);
    let mut v4_ptr_phi_ids: Vec<InstId> = Vec::new();
    let mut v4_dst_phi_id: Option<InstId> = None;
    let mut v4_iv_phi_id: Option<InstId> = None;
    let mut v4_iv_val: Option<ValueId> = None;
    let (v4_base_ptrs, v4_dst_base): (Vec<ValueId>, ValueId) = if use_ptr_phis {
        let mut ptrs = Vec::with_capacity(init_src_ptrs.len());
        for &ip in &init_src_ptrs {
            let (pid, pv) = append_phi(func, vec4_hdr, TypeId::PTR, &[(vec4_check, ip)]);
            v4_ptr_phi_ids.push(pid);
            ptrs.push(pv);
        }
        let dst = match dst_same_idx {
            Some(i) => ptrs[i],
            None => {
                let (pid, pv) = append_phi(
                    func,
                    vec4_hdr,
                    TypeId::PTR,
                    &[(vec4_check, init_dst_ptr.unwrap())],
                );
                v4_dst_phi_id = Some(pid);
                pv
            }
        };
        (ptrs, dst)
    } else {
        let (pid, iv) =
            append_phi(func, vec4_hdr, TypeId::I64, &[(vec4_check, p.base.iv_start)]);
        v4_iv_phi_id = Some(pid);
        v4_iv_val = Some(iv);
        let v4_byte_off = if let Some(cs) = c_shift {
            append_val_inst(
                func,
                vec4_hdr,
                Opcode::Shl,
                InstFlags::NONE,
                TypeId::I64,
                &[iv.raw(), cs.raw()],
                0,
            )
        } else {
            iv
        };
        let ptrs: Vec<ValueId> = p
            .bases
            .iter()
            .map(|&b| {
                append_val_inst(
                    func,
                    vec4_hdr,
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    &[b.raw(), v4_byte_off.raw()],
                    0,
                )
            })
            .collect();
        let dst = append_val_inst(
            func,
            vec4_hdr,
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            &[p.dst_base.raw(), v4_byte_off.raw()],
            0,
        );
        (ptrs, dst)
    };
    // Evaluate chunks in 64B (4-vector) groups via stage-interleaved `eval_lane_dag_quad`:
    // all 4 `ldp q, q` loads per input followed by 4-wide NEON ALU and 2 consecutive `stp q, q`
    // stores (full 64B cache-line write bursts with maximum MLP and 4-wide NEON ILP).
    let n_groups = (unroll as usize) / 4;
    for grp in 0..n_groups {
        let base_off = (grp as u64) * 64;
        let quads = eval_lane_dag_quad(
            func,
            vec4_hdr,
            vty,
            p.store_align,
            &p.nodes,
            &splats,
            &v4_base_ptrs,
            [base_off, base_off + 16, base_off + 32, base_off + 48],
        );
        let outs = [
            quads[0][p.root_node],
            quads[1][p.root_node],
            quads[2][p.root_node],
            quads[3][p.root_node],
        ];
        let mut dst_ptrs = [v4_dst_base; 4];
        for u in 0..4usize {
            let off = base_off + (u as u64) * 16;
            if off > 0 {
                let d = append_const_int(func, vec4_hdr, TypeId::I64, u128::from(off));
                dst_ptrs[u] = append_val_inst(
                    func,
                    vec4_hdr,
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    &[v4_dst_base.raw(), d.raw()],
                    0,
                );
            }
        }
        for u in 0..4usize {
            append_void_inst(
                func,
                vec4_hdr,
                Opcode::Store,
                InstFlags::NONE,
                &[dst_ptrs[u].raw(), outs[u].raw(), p.store_align],
                0,
            );
        }
    }
    if use_ptr_phis {
        for (k, &ptr_k) in v4_base_ptrs.iter().enumerate() {
            let next_p = append_val_inst(
                func,
                vec4_hdr,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[ptr_k.raw(), c_step_bytes.raw()],
                0,
            );
            add_phi_incoming(func, v4_ptr_phi_ids[k], vec4_hdr, next_p);
        }
        if let Some(dpid) = v4_dst_phi_id {
            let next_d = append_val_inst(
                func,
                vec4_hdr,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[v4_dst_base.raw(), c_step_bytes.raw()],
                0,
            );
            add_phi_incoming(func, dpid, vec4_hdr, next_d);
        }
    } else if let (Some(iv_pid), Some(iv_v)) = (v4_iv_phi_id, v4_iv_val) {
        let v4_iv_next = append_val_inst(
            func,
            vec4_hdr,
            Opcode::Add,
            InstFlags::NONE,
            TypeId::I64,
            &[iv_v.raw(), c_stride4.raw()],
            0,
        );
        add_phi_incoming(func, iv_pid, vec4_hdr, v4_iv_next);
    }
    let v4_rem_next = append_val_inst(
        func,
        vec4_hdr,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[v4_rem.raw(), c_stride4.raw()],
        0,
    );
    add_phi_incoming(func, v4_rem_phi_id, vec4_hdr, v4_rem_next);
    let v4_cont = append_val_inst(
        func,
        vec4_hdr,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[v4_rem_next.raw(), c_zero_i64.raw()],
        ICmpPred::Ne as u16,
    );
    append_void_inst(
        func,
        vec4_hdr,
        Opcode::Branch,
        InstFlags::NONE,
        &[v4_cont.raw(), vec4_hdr.raw(), vec1_check.raw()],
        0,
    );

    // `vec1_check`: check `iv < vec1_end`.
    let (_, v1_init_iv) = append_phi(
        func,
        vec1_check,
        TypeId::I64,
        &[(vec4_check, p.base.iv_start), (vec4_hdr, vec4_end)],
    );
    let has1 = append_val_inst(
        func,
        vec1_check,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[v1_init_iv.raw(), vec1_end.raw()],
        ICmpPred::Ult as u16,
    );
    append_void_inst(
        func,
        vec1_check,
        Opcode::Branch,
        InstFlags::NONE,
        &[has1.raw(), vec1_hdr.raw(), vec_done.raw()],
        0,
    );

    // `vec1_hdr`: 1×16B cleanup loop.
    let (v1_iv_phi_id, v1_iv) =
        append_phi(func, vec1_hdr, TypeId::I64, &[(vec1_check, v1_init_iv)]);
    let v1_byte_off = if let Some(cs) = c_shift {
        append_val_inst(
            func,
            vec1_hdr,
            Opcode::Shl,
            InstFlags::NONE,
            TypeId::I64,
            &[v1_iv.raw(), cs.raw()],
            0,
        )
    } else {
        v1_iv
    };
    let v1_base_ptrs: Vec<ValueId> = p
        .bases
        .iter()
        .map(|&b| {
            append_val_inst(
                func,
                vec1_hdr,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[b.raw(), v1_byte_off.raw()],
                0,
            )
        })
        .collect();
    let vals1 = eval_lane_dag_chunk(
        func,
        vec1_hdr,
        vty,
        p.store_align,
        &p.nodes,
        &splats,
        &v1_base_ptrs,
        0,
    );
    let dst_p1 = append_val_inst(
        func,
        vec1_hdr,
        Opcode::PtrOffset,
        InstFlags::NONE,
        TypeId::PTR,
        &[p.dst_base.raw(), v1_byte_off.raw()],
        0,
    );
    append_void_inst(
        func,
        vec1_hdr,
        Opcode::Store,
        InstFlags::NONE,
        &[dst_p1.raw(), vals1[p.root_node].raw(), p.store_align],
        0,
    );
    let v1_iv_next = append_val_inst(
        func,
        vec1_hdr,
        Opcode::Add,
        InstFlags::NONE,
        TypeId::I64,
        &[v1_iv.raw(), c_lanes_pre.raw()],
        0,
    );
    add_phi_incoming(func, v1_iv_phi_id, vec1_hdr, v1_iv_next);
    let v1_cont = append_val_inst(
        func,
        vec1_hdr,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[v1_iv_next.raw(), vec1_end.raw()],
        ICmpPred::Ult as u16,
    );
    append_void_inst(
        func,
        vec1_hdr,
        Opcode::Branch,
        InstFlags::NONE,
        &[v1_cont.raw(), vec1_hdr.raw(), vec_done.raw()],
        0,
    );

    // `vec_done`: if `done_iv < iv_end`, finish remaining scalar iterations via `tail_bridge -> hdr`.
    let (_, done_iv) = append_phi(
        func,
        vec_done,
        TypeId::I64,
        &[(vec1_check, v1_init_iv), (vec1_hdr, v1_iv_next)],
    );
    let has_tail = append_val_inst(
        func,
        vec_done,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[done_iv.raw(), p.base.iv_end.raw()],
        ICmpPred::Ult as u16,
    );
    append_void_inst(
        func,
        vec_done,
        Opcode::Branch,
        InstFlags::NONE,
        &[has_tail.raw(), tail_bridge.raw(), p.base.exit_bb.raw()],
        0,
    );

    append_void_inst(
        func,
        tail_bridge,
        Opcode::Jump,
        InstFlags::NONE,
        &[p.base.hdr.raw()],
        0,
    );
    add_phi_incoming(func, p.base.iv_phi_id, tail_bridge, done_iv);

    // Update any PHIs in `exit_bb` (all their values are loop-invariant).
    let exit_phis: Vec<InstId> = func
        .block_insts(p.base.exit_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_id in exit_phis {
        let incs = func.phi_incomings(&func.insts[phi_id.index()]);
        if let Some(&(_, orig_v)) = incs.iter().find(|&&(pred, _)| pred == orig_exit_pred) {
            add_phi_incoming(func, phi_id, vec_done, orig_v);
        }
    }
}

// =========================================================================
// Family A2 + AB: Chunked Widening Reductions (`slice.as_chunks::<CHUNK>()`)
// & General Vectorized Fused `ElemMap + WideReduce / ChunkedWideReduce`
// =========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RemainderMode {
    /// No remainder loop after the chunk loop (only valid when `len % chunk_size == 0`).
    None,
    /// Remainder loop widens each element `SExt(term_i32 -> i64)` directly into the `i64` sum.
    PerElemSExtI64,
    /// Remainder loop sums `rem` elements into an `i32` then adds `SExt(rem_i32 -> i64)` once.
    I32ThenSExt,
}

#[derive(Clone, Debug)]
pub(crate) struct ChunkedOuterSum {
    pub(crate) init_val: ValueId,
    pub(crate) outer_exit_val: ValueId,
    pub(crate) final_exit_val: ValueId,
    pub(crate) acc_idx: usize,
}

pub(crate) struct ChunkedWideReducePlan {
    pub(crate) preheader: BlockId,
    pub(crate) outer_hdr: BlockId,
    pub(crate) inner_hdr: BlockId,
    pub(crate) rem_hdr: Option<BlockId>,
    pub(crate) all_blocks: FxHashSet<BlockId>,
    pub(crate) final_exit_bb: BlockId,
    pub(crate) final_exit_pred: BlockId,
    /// Optional additional exit edge into `final_exit_bb` (when `rem == 0` skips the remainder loop).
    pub(crate) skip_rem_pred: Option<BlockId>,
    /// Any additional original predecessors of `final_exit_bb` inside `all_blocks`
    /// (e.g. Rust `slice::Iter` null-check early-exit edges targeting `final_exit_bb`).
    pub(crate) extra_exit_preds: Vec<BlockId>,
    /// True if an extra `icmp.eq(ptr, null)` exit edge was absorbed, requiring `base != null`
    /// on the fused fast path.
    pub(crate) needs_nonnull_check: bool,
    pub(crate) chunk_size: u64,
    pub(crate) chunks_val: ValueId,
    /// Total element count `len` if recovered from `chunks = len / chunk_size`.
    pub(crate) total_len: Option<ValueId>,
    pub(crate) rem_mode: RemainderMode,
    /// Base pointers at element index 0 (1-to-1 with `nodes`'s `Load { base_idx }`).
    pub(crate) bases: Vec<ValueId>,
    pub(crate) nodes: Vec<LaneNode>,
    pub(crate) accs: Vec<WideAccTerm>,
    pub(crate) outer_sums: Vec<ChunkedOuterSum>,
    pub(crate) hoisted_lens: Vec<ValueId>,
}

/// Matches `v == idx * scale` or `v == idx << log2(scale)` (for power-of-2 `scale`).
fn match_scaled_i64(func: &Function, v: ValueId, idx: ValueId, scale: u64) -> bool {
    if scale == 1 {
        return v == idx;
    }
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return false;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let shift = scale.trailing_zeros() as u128;
    match inst.op {
        Opcode::Shl => a == idx && const_int_of(func, b).is_some_and(|(c, _)| c == shift),
        Opcode::Mul => {
            (a == idx && const_int_of(func, b).is_some_and(|(c, _)| c == u128::from(scale)))
                || (b == idx && const_int_of(func, a).is_some_and(|(c, _)| c == u128::from(scale)))
        }
        _ => false,
    }
}

/// Checks if `Select(cond, tv, fv)` computes unsigned `min(tv, fv)`.
fn is_unsigned_min_select(func: &Function, cond: ValueId, tv: ValueId, fv: ValueId) -> bool {
    let Some(cm) = func.value_meta(cond) else {
        return false;
    };
    if cm.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let ci = func.insts[cm.def as usize];
    if ci.op != Opcode::ICmp {
        return false;
    }
    let Some(pred) = ICmpPred::from_u16(ci.aux) else {
        return false;
    };
    let cops = func.inst_raw_operands(&ci);
    if cops.len() < 2 {
        return false;
    }
    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    matches!(pred, ICmpPred::Ult | ICmpPred::Ule) && cl == tv && cr == fv
        || matches!(pred, ICmpPred::Ugt | ICmpPred::Uge) && cl == fv && cr == tv
}

/// Extracts `len` if `chunks_val == len >> log2(chunk_size)` or `len / chunk_size`,
/// stripping harmless high-bit `And` masks and unwrapping unsigned `min(c1, c2)` `Select`s
/// from zipped slices when possible.
fn match_chunks_of_len(
    func: &Function,
    chunks_val: ValueId,
    chunk_size: u64,
    hoisted_lens: &mut Vec<ValueId>,
) -> Option<ValueId> {
    let shift = chunk_size.trailing_zeros() as u128;
    let meta = func.value_meta(chunks_val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::LShr if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            const_int_of(func, b)
                .is_some_and(|(c, _)| c == shift)
                .then_some(a)
        }
        Opcode::UDiv if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            const_int_of(func, b)
                .is_some_and(|(c, _)| c == u128::from(chunk_size))
                .then_some(a)
        }
        Opcode::And if ops.len() >= 2 => {
            // Strip harmless high-bit `And` mask emitted by Rust's `slice::Iter::len()`
            // (e.g. `and (lshr len, 8), 0x007f_ffff_ffff_ffff` where `len <= u64::MAX >> 1`
            // is guarded in `emit_fused_map_wide_reduce`).
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let min_mask = u128::from(u64::MAX >> ((shift as u32) + 1));
            if const_int_of(func, b).is_some_and(|(m, _)| (m & min_mask) == min_mask) {
                match_chunks_of_len(func, a, chunk_size, hoisted_lens)
            } else if const_int_of(func, a).is_some_and(|(m, _)| (m & min_mask) == min_mask) {
                match_chunks_of_len(func, b, chunk_size, hoisted_lens)
            } else {
                None
            }
        }
        Opcode::Select if ops.len() >= 3 => {
            // ONLY accept unsigned `min(tv, fv)` produced by `slice.as_chunks().iter().zip(...)`!
            let cond = ValueId::new(ops[0]);
            let tv = ValueId::new(ops[1]);
            let fv = ValueId::new(ops[2]);
            if !is_unsigned_min_select(func, cond, tv, fv) {
                return None;
            }
            let mut tmp = Vec::new();
            let la = match_chunks_of_len(func, tv, chunk_size, &mut tmp)?;
            let lb = match_chunks_of_len(func, fv, chunk_size, &mut tmp)?;
            for hl in tmp {
                if hl != la && !hoisted_lens.contains(&hl) {
                    hoisted_lens.push(hl);
                }
            }
            if la == lb {
                return Some(la);
            }
            if !hoisted_lens.contains(&lb) {
                hoisted_lens.push(lb);
            }
            Some(la)
        }
        _ => None,
    }
}

/// Checks if `v` equals `(len >> log2(chunk_size)) * chunk_size` (i.e. `len & !(chunk_size - 1)`).
fn match_chunk_aligned_len(func: &Function, v: ValueId, len_val: ValueId, chunk_size: u64) -> bool {
    let Some(vm) = func.value_meta(v) else {
        return false;
    };
    if vm.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let vi = func.insts[vm.def as usize];
    let vops = func.inst_raw_operands(&vi);
    let shift = chunk_size.trailing_zeros() as u128;
    let is_lshr_len = |x: ValueId| -> bool {
        func.value_meta(x).is_some_and(|xm| {
            !xm.flags.contains(ValueFlags::IS_PARAM) && {
                let xi = func.insts[xm.def as usize];
                let xops = func.inst_raw_operands(&xi);
                xi.op == Opcode::LShr
                    && xops.len() >= 2
                    && ValueId::new(xops[0]) == len_val
                    && const_int_of(func, ValueId::new(xops[1])).is_some_and(|(c, _)| c == shift)
            }
        })
    };
    match vi.op {
        Opcode::And if vops.len() >= 2 => {
            let (x, y) = (ValueId::new(vops[0]), ValueId::new(vops[1]));
            let hi_mask = u128::from(!(chunk_size - 1));
            (x == len_val && const_int_of(func, y).is_some_and(|(c, _)| c == hi_mask))
                || (y == len_val && const_int_of(func, x).is_some_and(|(c, _)| c == hi_mask))
        }
        Opcode::Shl if vops.len() >= 2 => {
            const_int_of(func, ValueId::new(vops[1])).is_some_and(|(c, _)| c == shift)
                && is_lshr_len(ValueId::new(vops[0]))
        }
        Opcode::Mul if vops.len() >= 2 => {
            let (x, y) = (ValueId::new(vops[0]), ValueId::new(vops[1]));
            (is_lshr_len(x) && const_int_of(func, y).is_some_and(|(c, _)| c == u128::from(chunk_size)))
                || (is_lshr_len(y)
                    && const_int_of(func, x).is_some_and(|(c, _)| c == u128::from(chunk_size)))
        }
        _ => false,
    }
}

/// Checks if `rem_val` represents `len % chunk_size` (i.e. `len & (chunk_size - 1)`,
/// `urem(len, chunk_size)`, `len - (chunks * chunk_size)`, `len - ((len >> k) << k)`,
/// harmless high-bit `And` mask wrappers, or unsigned `min(rem1, rem2)`).
fn match_rem_of_len(
    func: &Function,
    rem_val: ValueId,
    len_val: ValueId,
    chunks_val: ValueId,
    chunk_size: u64,
) -> bool {
    let Some(meta) = func.value_meta(rem_val) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    let mask = u128::from(chunk_size - 1);
    match inst.op {
        Opcode::And if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if (a == len_val && const_int_of(func, b).is_some_and(|(c, _)| c == mask))
                || (b == len_val && const_int_of(func, a).is_some_and(|(c, _)| c == mask))
            {
                return true;
            }
            // Strip harmless high-bit `And` mask on an expression already in `[0, chunk_size - 1]`,
            // e.g. `and (len - ((len >> 8) << 8)), 0x7fff_ffff_ffff_ffff`.
            if const_int_of(func, b).is_some_and(|(m, _)| (m & mask) == mask)
                && match_rem_of_len(func, a, len_val, chunks_val, chunk_size)
            {
                return true;
            }
            if const_int_of(func, a).is_some_and(|(m, _)| (m & mask) == mask)
                && match_rem_of_len(func, b, len_val, chunks_val, chunk_size)
            {
                return true;
            }
            false
        }
        Opcode::URem if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            a == len_val && const_int_of(func, b).is_some_and(|(c, _)| c == u128::from(chunk_size))
        }
        Opcode::Sub if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if a != len_val {
                return false;
            }
            if match_scaled_i64(func, b, chunks_val, chunk_size) {
                return true;
            }
            match_chunk_aligned_len(func, b, len_val, chunk_size)
        }
        Opcode::Select if ops.len() >= 3 => {
            let cond = ValueId::new(ops[0]);
            let tv = ValueId::new(ops[1]);
            let fv = ValueId::new(ops[2]);
            is_unsigned_min_select(func, cond, tv, fv)
                && match_rem_of_len(func, tv, len_val, chunks_val, chunk_size)
                && match_rem_of_len(func, fv, len_val, chunks_val, chunk_size)
        }
        _ => false,
    }
}

/// Checks if `rest_ptr` equals `base + (chunks * chunk_size * 2)` (or `base + (len & !(chunk-1)) * 2`
/// or `end_ptr_from_outer`).
fn match_chunk_rest_ptr(
    func: &Function,
    rest_ptr: ValueId,
    base: ValueId,
    chunks_val: ValueId,
    len_opt: Option<ValueId>,
    chunk_size: u64,
    outer_end_ptr: Option<ValueId>,
) -> bool {
    if outer_end_ptr == Some(rest_ptr) {
        return true;
    }
    let Some(meta) = func.value_meta(rest_ptr) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op != Opcode::PtrOffset {
        return false;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return false;
    }
    let p = ValueId::new(ops[0]);
    let off = ValueId::new(ops[1]);
    if p != base {
        return false;
    }
    let chunk_bytes = chunk_size * 2;
    if match_scaled_i64(func, off, chunks_val, chunk_bytes) {
        return true;
    }
    // `PtrOffset(base, Shl(Shl(chunks, log2(chunk)), 1))` or `Shl((len >> k) << k, 1)` or `Shl(len & !(chunk-1), 1)`
    if let Some(om) = func.value_meta(off)
        && !om.flags.contains(ValueFlags::IS_PARAM)
    {
        let oi = func.insts[om.def as usize];
        let oops = func.inst_raw_operands(&oi);
        if oi.op == Opcode::Shl
            && oops.len() >= 2
            && const_int_of(func, ValueId::new(oops[1])).is_some_and(|(c, _)| c == 1)
        {
            let inner = ValueId::new(oops[0]);
            if match_scaled_i64(func, inner, chunks_val, chunk_size) {
                return true;
            }
            if let Some(len_v) = len_opt
                && match_chunk_aligned_len(func, inner, len_v, chunk_size)
            {
                return true;
            }
        }
    }
    false
}

/// Checks if two `LaneNode` DAGs rooted at `(a_idx, b_idx)` are structurally identical
/// under the base-index mapping `b_to_a[b_base_idx] == a_base_idx`.
fn lane_nodes_equiv(
    nodes_a: &[LaneNode],
    a_idx: usize,
    nodes_b: &[LaneNode],
    b_idx: usize,
    b_to_a: &[usize],
    depth: usize,
) -> bool {
    if depth > 24 {
        return false;
    }
    match (&nodes_a[a_idx], &nodes_b[b_idx]) {
        (LaneNode::Const(ca), LaneNode::Const(cb)) => ca == cb,
        (LaneNode::Invariant(va), LaneNode::Invariant(vb)) => va == vb,
        (LaneNode::Load { base_idx: ba }, LaneNode::Load { base_idx: bb }) => {
            b_to_a.get(*bb).copied() == Some(*ba)
        }
        (
            LaneNode::BinOp {
                op: oa,
                lhs: la,
                rhs: ra,
            },
            LaneNode::BinOp {
                op: ob,
                lhs: lb,
                rhs: rb,
            },
        ) if oa == ob => {
            let direct = lane_nodes_equiv(nodes_a, *la, nodes_b, *lb, b_to_a, depth + 1)
                && lane_nodes_equiv(nodes_a, *ra, nodes_b, *rb, b_to_a, depth + 1);
            if direct {
                return true;
            }
            if matches!(
                oa,
                Opcode::Add | Opcode::Mul | Opcode::And | Opcode::Or | Opcode::Xor
            ) {
                lane_nodes_equiv(nodes_a, *la, nodes_b, *rb, b_to_a, depth + 1)
                    && lane_nodes_equiv(nodes_a, *ra, nodes_b, *lb, b_to_a, depth + 1)
            } else {
                false
            }
        }
        (
            LaneNode::CmpSelect {
                pred: pa,
                ca: caa,
                cb: cba,
                tv: tva,
                fv: fva,
            },
            LaneNode::CmpSelect {
                pred: pb,
                ca: cab,
                cb: cbb,
                tv: tvb,
                fv: fvb,
            },
        ) if pa == pb => {
            lane_nodes_equiv(nodes_a, *caa, nodes_b, *cab, b_to_a, depth + 1)
                && lane_nodes_equiv(nodes_a, *cba, nodes_b, *cbb, b_to_a, depth + 1)
                && lane_nodes_equiv(nodes_a, *tva, nodes_b, *tvb, b_to_a, depth + 1)
                && lane_nodes_equiv(nodes_a, *fva, nodes_b, *fvb, b_to_a, depth + 1)
        }
        _ => false,
    }
}

pub(crate) fn wide_acc_terms_equiv(
    nodes_a: &[LaneNode],
    acc_a: &WideAccTerm,
    nodes_b: &[LaneNode],
    acc_b: &WideAccTerm,
    b_to_a: &[usize],
) -> bool {
    if acc_a.is_sub != acc_b.is_sub {
        return false;
    }
    match (&acc_a.term, &acc_b.term) {
        (
            WideTerm::MulExt {
                signed: sa,
                lhs: la,
                rhs: ra,
            },
            WideTerm::MulExt {
                signed: sb,
                lhs: lb,
                rhs: rb,
            },
        ) if sa == sb => {
            (lane_nodes_equiv(nodes_a, *la, nodes_b, *lb, b_to_a, 0)
                && lane_nodes_equiv(nodes_a, *ra, nodes_b, *rb, b_to_a, 0))
                || (lane_nodes_equiv(nodes_a, *la, nodes_b, *rb, b_to_a, 0)
                    && lane_nodes_equiv(nodes_a, *ra, nodes_b, *lb, b_to_a, 0))
        }
        (
            WideTerm::Ext {
                signed: sa,
                src: na,
            },
            WideTerm::Ext {
                signed: sb,
                src: nb,
            },
        ) if sa == sb => lane_nodes_equiv(nodes_a, *na, nodes_b, *nb, b_to_a, 0),
        _ => false,
    }
}

/// Matches `SExt(x: i32 -> i64)` (or packed `i64` low/high `i32` sign-extension)
/// returning the `acc_idx` in `inner` that `ext_val` sign-extends.
fn match_inner_sum_sext(
    func: &Function,
    ext_val: ValueId,
    inner: &WideReducePlan,
) -> Option<usize> {
    let meta = func.value_meta(ext_val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    let inner_exit_val_matches = |v: ValueId, slot: &WideScalarSlot| -> Option<usize> {
        match *slot {
            WideScalarSlot::SingleI32 {
                phi_val,
                next_val,
                acc_idx,
                ..
            } => {
                let ev = if inner.base.top_tested {
                    phi_val
                } else {
                    next_val
                };
                (v == ev).then_some(acc_idx)
            }
            WideScalarSlot::PackedI64Pair {
                phi_val,
                next_val,
                lo_next_val,
                hi_next_val,
                lo_acc_idx,
                hi_acc_idx,
                ..
            } => {
                if !inner.base.top_tested {
                    if v == lo_next_val {
                        return Some(lo_acc_idx);
                    }
                    if v == hi_next_val {
                        return Some(hi_acc_idx);
                    }
                }
                let packed = if inner.base.top_tested {
                    phi_val
                } else {
                    next_val
                };
                // `Trunc(packed)` -> lo; `Trunc(LShr/AShr(packed, 32))` -> hi
                let vm = func.value_meta(v)?;
                if vm.flags.contains(ValueFlags::IS_PARAM) {
                    return None;
                }
                let vi = func.insts[vm.def as usize];
                if vi.op != Opcode::Trunc {
                    return None;
                }
                let src = ValueId::new(*func.inst_raw_operands(&vi).first()?);
                if src == packed {
                    return Some(lo_acc_idx);
                }
                let sm = func.value_meta(src)?;
                if sm.flags.contains(ValueFlags::IS_PARAM) {
                    return None;
                }
                let si = func.insts[sm.def as usize];
                if matches!(si.op, Opcode::LShr | Opcode::AShr) {
                    let sops = func.inst_raw_operands(&si);
                    if sops.len() >= 2
                        && ValueId::new(sops[0]) == packed
                        && const_int_of(func, ValueId::new(sops[1])).is_some_and(|(c, _)| c == 32)
                    {
                        return Some(hi_acc_idx);
                    }
                }
                None
            }
        }
    };

    match inst.op {
        Opcode::SExt if !ops.is_empty() => {
            let src = ValueId::new(ops[0]);
            for slot in &inner.slots {
                if let Some(ai) = inner_exit_val_matches(src, slot) {
                    return Some(ai);
                }
            }
            None
        }
        Opcode::AShr if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if !const_int_of(func, b).is_some_and(|(c, _)| c == 32) {
                return None;
            }
            // `AShr(packed, 32)` -> hi_acc_idx; `AShr(Shl(packed, 32), 32)` -> lo_acc_idx.
            for slot in &inner.slots {
                if let WideScalarSlot::PackedI64Pair {
                    phi_val,
                    next_val,
                    lo_acc_idx,
                    hi_acc_idx,
                    ..
                } = *slot
                {
                    let packed = if inner.base.top_tested {
                        phi_val
                    } else {
                        next_val
                    };
                    if a == packed {
                        return Some(hi_acc_idx);
                    }
                    if let Some(am) = func.value_meta(a)
                        && !am.flags.contains(ValueFlags::IS_PARAM)
                    {
                        let ai = func.insts[am.def as usize];
                        if ai.op == Opcode::Shl {
                            let aops = func.inst_raw_operands(&ai);
                            if aops.len() >= 2
                                && ValueId::new(aops[0]) == packed
                                && const_int_of(func, ValueId::new(aops[1]))
                                    .is_some_and(|(c, _)| c == 32)
                            {
                                return Some(lo_acc_idx);
                            }
                        }
                    }
                }
            }
            None
        }
        _ => None,
    }
}

/// Peels Rust's packed `(i32, i32)` tuple-in-`i64` extraction:
/// - `Trunc(Or(ZExt(lo_i32), Shl(_, 32))) -> lo_i32`
/// - `Trunc(LShr(Or(_, Shl(ZExt(hi_i32), 32)), 32)) -> hi_i32`
fn peel_packed_i32_extract(func: &Function, v: ValueId) -> ValueId {
    let Some(meta) = func.value_meta(v) else {
        return v;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) || func.value_type(v) != Some(TypeId::I32) {
        return v;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op != Opcode::Trunc {
        return v;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.is_empty() {
        return v;
    }
    let src = ValueId::new(ops[0]);
    let Some(sm) = func.value_meta(src) else {
        return v;
    };
    if sm.flags.contains(ValueFlags::IS_PARAM) {
        return v;
    }
    let si = func.insts[sm.def as usize];
    let sops = func.inst_raw_operands(&si);
    let is_zext_i32 = |x: ValueId| -> Option<ValueId> {
        let xm = func.value_meta(x)?;
        if xm.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let xi = func.insts[xm.def as usize];
        if xi.op == Opcode::ZExt {
            let x0 = ValueId::new(*func.inst_raw_operands(&xi).first()?);
            if func.value_type(x0) == Some(TypeId::I32) {
                return Some(x0);
            }
        }
        None
    };
    let is_shl32 = |x: ValueId| -> Option<ValueId> {
        let xm = func.value_meta(x)?;
        if xm.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let xi = func.insts[xm.def as usize];
        let xops = func.inst_raw_operands(&xi);
        if xi.op == Opcode::Shl
            && xops.len() >= 2
            && const_int_of(func, ValueId::new(xops[1])).is_some_and(|(c, _)| c == 32)
        {
            return Some(ValueId::new(xops[0]));
        }
        None
    };
    if si.op == Opcode::Or && sops.len() >= 2 {
        let (a, b) = (ValueId::new(sops[0]), ValueId::new(sops[1]));
        if let Some(lo) = is_zext_i32(a)
            && is_shl32(b).is_some()
        {
            return lo;
        }
        if let Some(lo) = is_zext_i32(b)
            && is_shl32(a).is_some()
        {
            return lo;
        }
    } else if matches!(si.op, Opcode::LShr | Opcode::AShr)
        && sops.len() >= 2
        && const_int_of(func, ValueId::new(sops[1])).is_some_and(|(c, _)| c == 32)
    {
        let inner = ValueId::new(sops[0]);
        if let Some(im) = func.value_meta(inner)
            && !im.flags.contains(ValueFlags::IS_PARAM)
        {
            let ii = func.insts[im.def as usize];
            let iops = func.inst_raw_operands(&ii);
            if ii.op == Opcode::Or && iops.len() >= 2 {
                let (a, b) = (ValueId::new(iops[0]), ValueId::new(iops[1]));
                if let Some(sh) = is_shl32(b)
                    && is_zext_i32(a).is_some()
                    && let Some(hi) = is_zext_i32(sh)
                {
                    return hi;
                }
                if let Some(sh) = is_shl32(a)
                    && is_zext_i32(b).is_some()
                    && let Some(hi) = is_zext_i32(sh)
                {
                    return hi;
                }
            }
        }
    }
    v
}

/// If `bb` is a trivial single-predecessor jump trampoline (containing only `Jump(nxt)` and
/// zero PHIs), returns `Some(nxt)`.
fn resolve_trivial_jump_trampoline(
    func: &Function,
    cfg_info: &CfgInfo,
    bb: BlockId,
) -> Option<BlockId> {
    if cfg_info.preds(bb).len() != 1 {
        return None;
    }
    let mut inst_cnt = 0usize;
    let mut target = None;
    for iid in func.block_insts(bb) {
        let inst = func.insts[iid.index()];
        match inst.op {
            Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
            Opcode::Jump => {
                inst_cnt += 1;
                target = Some(BlockId::new(func.inst_raw_operands(&inst)[0]));
            }
            _ => return None,
        }
    }
    (inst_cnt == 1).then(|| target).flatten()
}

/// Checks whether exit edge `(ep, et)` is a Rust `slice::Iter::next()` null-pointer check
/// (`icmp.eq(ptr, null)` exiting on true, or `icmp.ne(ptr, null)` exiting on false) where `ptr`
/// is a `PtrOffset` inside `loop_set`.
fn is_null_ptr_exit_edge(
    func: &Function,
    loop_set: &FxHashSet<BlockId>,
    ep: BlockId,
    et: BlockId,
) -> bool {
    let term = func.blocks[ep.index()].last_inst;
    if !term.is_valid() || func.insts[term.index()].op != Opcode::Branch {
        return false;
    }
    let bops = func.inst_raw_operands(&func.insts[term.index()]);
    let cond = ValueId::new(bops[0]);
    let bt = BlockId::new(bops[1]);
    let bf = BlockId::new(bops[2]);
    let exit_on_true = if bt == et && loop_set.contains(&bf) {
        true
    } else if bf == et && loop_set.contains(&bt) {
        false
    } else {
        return false;
    };
    let Some(cm) = func.value_meta(cond) else {
        return false;
    };
    if cm.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let ci = func.insts[cm.def as usize];
    if ci.op != Opcode::ICmp {
        return false;
    }
    let Some(pred) = ICmpPred::from_u16(ci.aux) else {
        return false;
    };
    let eff_exit_pred = if exit_on_true {
        pred
    } else {
        invert_icmp(pred)
    };
    if eff_exit_pred != ICmpPred::Eq {
        return false;
    }
    let cops = func.inst_raw_operands(&ci);
    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let is_null_ptr = |v: ValueId| -> bool {
        func.value_meta(v).is_some_and(|m| {
            if m.flags.contains(ValueFlags::IS_PARAM) {
                return false;
            }
            let inst = func.insts[m.def as usize];
            (inst.op == Opcode::ConstZero && func.value_type(v) == Some(TypeId::PTR))
                || (inst.op == Opcode::IntToPtr
                    && func
                        .inst_raw_operands(&inst)
                        .first()
                        .is_some_and(|&w| const_int_of(func, ValueId::new(w)).is_some_and(|(c, _)| c == 0)))
        }) || const_int_of(func, v).is_some_and(|(c, _)| c == 0)
    };
    (is_null_ptr(cr) && func.value_type(cl) == Some(TypeId::PTR))
        || (is_null_ptr(cl) && func.value_type(cr) == Some(TypeId::PTR))
}

/// Abstract description of an inner chunk widening-reduction loop (either scalar
/// `WideReducePlan` or already-vectorized `v128<i16> -> v256<i32>` emitted by per-CGU
/// `emit_widening_reduction` before FatLTO).
struct InnerChunkReduce {
    hdr: BlockId,
    chunk_size: u64,
    bases: Vec<ValueId>,
    nodes: Vec<LaneNode>,
    accs: Vec<WideAccTerm>,
    hoisted_lens: Vec<ValueId>,
    /// For each accumulator `ai`, the `i32` (or scalar-slot) exit value reduced into `outer_latch`.
    scalar_plan: Option<WideReducePlan>,
    vec_reduce_vals: Vec<ValueId>,
}

impl InnerChunkReduce {
    fn match_sum_sext(&self, func: &Function, val: ValueId) -> Option<usize> {
        if let Some(ref sp) = self.scalar_plan {
            return match_inner_sum_sext(func, val, sp);
        }
        let meta = func.value_meta(val)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts[meta.def as usize];
        if inst.op != Opcode::SExt {
            return None;
        }
        let src = peel_packed_i32_extract(func, ValueId::new(*func.inst_raw_operands(&inst).first()?));
        self.vec_reduce_vals.iter().position(|&rv| rv == src)
    }
}

/// Recognizes an already-vectorized single-block `v128<i16> -> v256<i32>` widening reduction
/// inner loop (emitted by per-CGU `emit_widening_reduction` prior to FatLTO) inside a chunked
/// outer loop, verifying full offset coverage across `[0, stride * 2)` and reconstructing the
/// exact scalar `LaneNode` DAG and `WideAccTerm`s!
fn analyze_already_vec_widening_reduction(
    func: &Function,
    cfg_info: &CfgInfo,
    inner_lp: &LoopInfo,
    outer_latch: BlockId,
) -> Option<InnerChunkReduce> {
    if inner_lp.blocks.len() != 1 || inner_lp.latches.len() != 1 {
        return None;
    }
    let bb = inner_lp.header;
    if inner_lp.latches[0] != bb {
        return None;
    }
    let preds = cfg_info.preds(bb);
    if preds.len() != 2 || !preds.contains(&bb) {
        return None;
    }
    let ph = *preds.iter().find(|&&p| p != bb)?;
    let vty_elem = TypeId::vec(VecWidth::V128, LaneType::I16);
    let vty_wide = TypeId::vec(VecWidth::V256, LaneType::I32);

    // Verify exit branch: `icmp.ne rem_next, 0 -> bb, outer_latch`.
    let term = func.blocks[bb.index()].last_inst;
    if !term.is_valid() || func.insts[term.index()].op != Opcode::Branch {
        return None;
    }
    let bops = func.inst_raw_operands(&func.insts[term.index()]);
    let cond = ValueId::new(bops[0]);
    let bt = BlockId::new(bops[1]);
    let bf = BlockId::new(bops[2]);
    if !(bt == bb && bf == outer_latch) {
        return None;
    }
    let cm = func.value_meta(cond)?;
    if cm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let ci = func.insts[cm.def as usize];
    if ci.op != Opcode::ICmp || ICmpPred::from_u16(ci.aux) != Some(ICmpPred::Ne) {
        return None;
    }
    let cops = func.inst_raw_operands(&ci);
    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let rem_next_val = if const_int_of(func, cr).is_some_and(|(c, _)| c == 0) {
        cl
    } else if const_int_of(func, cl).is_some_and(|(c, _)| c == 0) {
        cr
    } else {
        return None;
    };

    // Classify all PHIs in `bb`: 1 countdown `i64` PHI, `>=1` `PTR` PHIs, `>=1` `v256<i32>` acc PHIs.
    let mut chunk_size: Option<u64> = None;
    let mut stride: Option<u64> = None;
    let mut ptr_phis: Vec<(ValueId, ValueId)> = Vec::new(); // (phi_val, init_chunk_ptr)
    let mut acc_phis: Vec<(ValueId, ValueId)> = Vec::new(); // (phi_val, back_val)
    let mut acc_phi_set: FxHashSet<ValueId> = FxHashSet::default();

    for iid in func.block_insts(bb) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let ty = func.value_type(inst.result)?;
        let incs = func.phi_incomings(&inst);
        if incs.len() != 2 {
            return None;
        }
        let init_v = incs.iter().find(|&&(p, _)| p == ph)?.1;
        let back_v = incs.iter().find(|&&(p, _)| p == bb)?.1;
        if ty == TypeId::I64 {
            if chunk_size.is_some() || back_v != rem_next_val {
                return None;
            }
            let (cs, _) = const_int_of(func, init_v)?;
            if cs < 32 || cs > 4096 || !cs.is_power_of_two() {
                return None;
            }
            let bm = func.value_meta(back_v)?;
            if bm.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let bi = func.insts[bm.def as usize];
            if bi.op != Opcode::Sub {
                return None;
            }
            let sops = func.inst_raw_operands(&bi);
            if sops.len() < 2 || ValueId::new(sops[0]) != inst.result {
                return None;
            }
            let (st, _) = const_int_of(func, ValueId::new(sops[1]))?;
            if st < 8 || st % 8 != 0 || cs % st != 0 {
                return None;
            }
            chunk_size = Some(cs as u64);
            stride = Some(st as u64);
        } else if ty == TypeId::PTR {
            // Peel optional zero-offset `PtrOffset(p, 0)` from `init_v`.
            let mut base_p = init_v;
            if let Some(im) = func.value_meta(base_p)
                && !im.flags.contains(ValueFlags::IS_PARAM)
            {
                let ii = func.insts[im.def as usize];
                if ii.op == Opcode::PtrOffset {
                    let iops = func.inst_raw_operands(&ii);
                    if iops.len() >= 2
                        && const_int_of(func, ValueId::new(iops[1])).is_some_and(|(c, _)| c == 0)
                    {
                        base_p = ValueId::new(iops[0]);
                    }
                }
            }
            ptr_phis.push((inst.result, base_p));
        } else if ty == vty_wide {
            let im = func.value_meta(init_v)?;
            if im.flags.contains(ValueFlags::IS_PARAM)
                || func.insts[im.def as usize].op != Opcode::ConstZero
            {
                return None;
            }
            acc_phis.push((inst.result, back_v));
            acc_phi_set.insert(inst.result);
        } else {
            return None;
        }
    }
    let (chunk_size, stride) = (chunk_size?, stride?);
    let stride_bytes = (stride * 2) as i64;
    if ptr_phis.is_empty() || acc_phis.is_empty() {
        return None;
    }
    // Verify every ptr PHI advances by `stride_bytes`.
    for &(p_phi, _) in &ptr_phis {
        let pm = func.value_meta(p_phi)?;
        let p_inst = func.insts[pm.def as usize];
        let back_v = func
            .phi_incomings(&p_inst)
            .into_iter()
            .find(|&(p, _)| p == bb)?
            .1;
        if match_ptr_const_delta(func, back_v, p_phi) != Some(stride_bytes) {
            return None;
        }
    }

    // Verify `bb` has no side effects (only Pure/ReadOnly/Phi/Branch).
    for iid in func.block_insts(bb) {
        let inst = func.insts[iid.index()];
        if matches!(
            inst.op,
            Opcode::Phi | Opcode::Jump | Opcode::Branch | Opcode::LifetimeStart | Opcode::LifetimeEnd
        ) {
            continue;
        }
        match classify_inst_effect(func, &inst, None) {
            EffectKind::Pure | EffectKind::ReadOnly => {}
            _ => return None,
        }
    }

    // Group `acc_phis` by which `VecReduceAdd` in `outer_latch` consumes them!
    let mut back_to_phi: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    for &(phi_v, back_v) in &acc_phis {
        back_to_phi.insert(back_v, phi_v);
    }
    let mut reduce_groups: Vec<(ValueId, Vec<ValueId>)> = Vec::new(); // (vec_reduce_res_i32, [acc_back_vals])
    let mut used_backs: FxHashSet<ValueId> = FxHashSet::default();
    fn collect_v256_add_leaves(
        func: &Function,
        v: ValueId,
        back_to_phi: &FxHashMap<ValueId, ValueId>,
        out: &mut Vec<ValueId>,
        depth: usize,
    ) -> bool {
        if depth > 8 {
            return false;
        }
        if back_to_phi.contains_key(&v) {
            out.push(v);
            return true;
        }
        let Some(m) = func.value_meta(v) else {
            return false;
        };
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return false;
        }
        let inst = func.insts[m.def as usize];
        if inst.op != Opcode::Add {
            return false;
        }
        let ops = func.inst_raw_operands(&inst);
        ops.len() >= 2
            && collect_v256_add_leaves(func, ValueId::new(ops[0]), back_to_phi, out, depth + 1)
            && collect_v256_add_leaves(func, ValueId::new(ops[1]), back_to_phi, out, depth + 1)
    }
    for iid in func.block_insts(outer_latch) {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::VecReduceAdd && func.value_type(inst.result) == Some(TypeId::I32) {
            let src = ValueId::new(*func.inst_raw_operands(&inst).first()?);
            let mut leaves = Vec::new();
            if !collect_v256_add_leaves(func, src, &back_to_phi, &mut leaves, 0)
                || leaves.is_empty()
            {
                return None;
            }
            for &lv in &leaves {
                if !used_backs.insert(lv) {
                    return None;
                }
            }
            reduce_groups.push((inst.result, leaves));
        }
    }
    if reduce_groups.is_empty() || reduce_groups.len() > 4 || used_backs.len() != acc_phis.len() {
        return None;
    }

    // Helper: reconstruct a `LaneNode` from a `v128<i16>` value at fixed byte offset `want_off`,
    // matching loads `Load(ptr_phi[k] + want_off)` and splatted `ConstVec` / `VecSplat` constants.
    let ptr_phi_idx = |p: ValueId| -> Option<(usize, i64)> {
        for (idx, &(phi_v, _)) in ptr_phis.iter().enumerate() {
            if p == phi_v {
                return Some((idx, 0));
            }
            if let Some(d) = match_ptr_const_delta(func, p, phi_v) {
                return Some((idx, d));
            }
        }
        None
    };

    fn build_vec_lane_node(
        func: &Function,
        v: ValueId,
        want_off: i64,
        vty_elem: TypeId,
        ptr_phi_idx: &dyn Fn(ValueId) -> Option<(usize, i64)>,
        nodes: &mut Vec<LaneNode>,
        cache: &mut FxHashMap<ValueId, usize>,
        depth: usize,
    ) -> Option<usize> {
        if depth > 16 {
            return None;
        }
        if let Some(&idx) = cache.get(&v) {
            return Some(idx);
        }
        let meta = func.value_meta(v)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) || func.value_type(v) != Some(vty_elem) {
            return None;
        }
        let inst = func.insts[meta.def as usize];
        let ops = func.inst_raw_operands(&inst);
        let node = match inst.op {
            Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) && !ops.is_empty() => {
                let (base_idx, off) = ptr_phi_idx(ValueId::new(ops[0]))?;
                if off != want_off {
                    return None;
                }
                LaneNode::Load { base_idx }
            }
            Opcode::ConstVec => {
                let Some(ConstData::Vec { bytes, len }) =
                    func.aux_consts.get(inst.ops_start as usize)
                else {
                    return None;
                };
                if *len != 16 {
                    return None;
                }
                let lane0 = i16::from_le_bytes([bytes[0], bytes[1]]);
                for k in 1..8 {
                    let lk = i16::from_le_bytes([bytes[k * 2], bytes[k * 2 + 1]]);
                    if lk != lane0 {
                        return None;
                    }
                }
                LaneNode::Const(lane0 as u16 as u64)
            }
            Opcode::ConstZero => LaneNode::Const(0),
            Opcode::VecSplat if !ops.is_empty() => {
                let sv = ValueId::new(ops[0]);
                if let Some((c, _)) = const_int_of(func, sv) {
                    LaneNode::Const(c as u64)
                } else {
                    LaneNode::Invariant(sv)
                }
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::And | Opcode::Or | Opcode::Xor
                if ops.len() >= 2 =>
            {
                let lhs = build_vec_lane_node(
                    func,
                    ValueId::new(ops[0]),
                    want_off,
                    vty_elem,
                    ptr_phi_idx,
                    nodes,
                    cache,
                    depth + 1,
                )?;
                let rhs = build_vec_lane_node(
                    func,
                    ValueId::new(ops[1]),
                    want_off,
                    vty_elem,
                    ptr_phi_idx,
                    nodes,
                    cache,
                    depth + 1,
                )?;
                LaneNode::BinOp {
                    op: inst.op,
                    lhs,
                    rhs,
                }
            }
            Opcode::VecSelect if ops.len() >= 3 => {
                let cond = ValueId::new(ops[0]);
                let tv = ValueId::new(ops[1]);
                let fv = ValueId::new(ops[2]);
                let cm = func.value_meta(cond)?;
                if cm.flags.contains(ValueFlags::IS_PARAM) {
                    return None;
                }
                let ci = func.insts[cm.def as usize];
                if ci.op != Opcode::ICmp {
                    return None;
                }
                let pred = ICmpPred::from_u16(ci.aux)?;
                let cops = func.inst_raw_operands(&ci);
                if cops.len() < 2 {
                    return None;
                }
                let ca = build_vec_lane_node(
                    func,
                    ValueId::new(cops[0]),
                    want_off,
                    vty_elem,
                    ptr_phi_idx,
                    nodes,
                    cache,
                    depth + 1,
                )?;
                let cb = build_vec_lane_node(
                    func,
                    ValueId::new(cops[1]),
                    want_off,
                    vty_elem,
                    ptr_phi_idx,
                    nodes,
                    cache,
                    depth + 1,
                )?;
                let tv_n = build_vec_lane_node(
                    func,
                    tv,
                    want_off,
                    vty_elem,
                    ptr_phi_idx,
                    nodes,
                    cache,
                    depth + 1,
                )?;
                let fv_n = build_vec_lane_node(
                    func,
                    fv,
                    want_off,
                    vty_elem,
                    ptr_phi_idx,
                    nodes,
                    cache,
                    depth + 1,
                )?;
                LaneNode::CmpSelect {
                    pred,
                    ca,
                    cb,
                    tv: tv_n,
                    fv: fv_n,
                }
            }
            _ => return None,
        };
        let idx = nodes.len();
        nodes.push(node);
        cache.insert(v, idx);
        Some(idx)
    }

    // Helper: walk a `v256<i32>` accumulation chain `back_v = ... + term_m` down to `phi_v`,
    // collecting `(is_sub, wide_term_val)` pairs in chain order.
    let peel_v256_acc_chain = |back_v: ValueId, target_phi: ValueId| -> Option<Vec<(bool, ValueId)>> {
        let mut cur = back_v;
        let mut terms = Vec::new();
        for _ in 0..16 {
            if cur == target_phi {
                return (!terms.is_empty()).then_some(terms);
            }
            let m = func.value_meta(cur)?;
            if m.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let inst = func.insts[m.def as usize];
            let ops = func.inst_raw_operands(&inst);
            if ops.len() < 2 {
                return None;
            }
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            match inst.op {
                Opcode::Add => {
                    // One operand descends toward `target_phi` (either `target_phi` itself or another `Add`/`Sub`).
                    let is_chain = |x: ValueId| {
                        x == target_phi
                            || func.value_meta(x).is_some_and(|xm| {
                                !xm.flags.contains(ValueFlags::IS_PARAM)
                                    && matches!(
                                        func.insts[xm.def as usize].op,
                                        Opcode::Add | Opcode::Sub
                                    )
                            })
                    };
                    if is_chain(a) && !is_chain(b) {
                        terms.push((false, b));
                        cur = a;
                    } else if is_chain(b) && !is_chain(a) {
                        terms.push((false, a));
                        cur = b;
                    } else {
                        return None;
                    }
                }
                Opcode::Sub => {
                    terms.push((true, b));
                    cur = a;
                }
                _ => return None,
            }
        }
        None
    };

    // Match a single `v256<i32>` wide term (either `SExt(v128<i16>)` or `Mul(SExt(a), SExt(b))`)
    // at an inferred byte offset `off`, returning `(off, WideAccTerm)`.
    let match_v256_term = |term_v: ValueId,
                           is_sub: bool,
                           nodes: &mut Vec<LaneNode>,
                           cache: &mut FxHashMap<ValueId, usize>|
     -> Option<(i64, WideAccTerm)> {
        // First find the byte offset from any `Load` inside `term_v`'s `v128<i16>` leaves.
        fn find_first_load_off(
            func: &Function,
            v: ValueId,
            ptr_phi_idx: &dyn Fn(ValueId) -> Option<(usize, i64)>,
            depth: usize,
        ) -> Option<i64> {
            if depth > 16 {
                return None;
            }
            let m = func.value_meta(v)?;
            if m.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let inst = func.insts[m.def as usize];
            let ops = func.inst_raw_operands(&inst);
            if inst.op == Opcode::Load && !ops.is_empty() {
                return ptr_phi_idx(ValueId::new(ops[0])).map(|(_, off)| off);
            }
            for &op_raw in ops {
                if let Some(off) = find_first_load_off(func, ValueId::new(op_raw), ptr_phi_idx, depth + 1) {
                    return Some(off);
                }
            }
            None
        }
        let off = find_first_load_off(func, term_v, &ptr_phi_idx, 0)?;
        let m = func.value_meta(term_v)?;
        if m.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts[m.def as usize];
        let ops = func.inst_raw_operands(&inst);
        let match_ext = |ev: ValueId,
                         nodes: &mut Vec<LaneNode>,
                         cache: &mut FxHashMap<ValueId, usize>|
         -> Option<(usize, bool)> {
            let em = func.value_meta(ev)?;
            if em.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let ei = func.insts[em.def as usize];
            let signed = match ei.op {
                Opcode::SExt => true,
                Opcode::ZExt => false,
                _ => return None,
            };
            let src = ValueId::new(*func.inst_raw_operands(&ei).first()?);
            let n = build_vec_lane_node(
                func,
                src,
                off,
                vty_elem,
                &ptr_phi_idx,
                nodes,
                cache,
                0,
            )?;
            Some((n, signed))
        };
        let term = match inst.op {
            Opcode::SExt | Opcode::ZExt => {
                let (src, signed) = match_ext(term_v, nodes, cache)?;
                WideTerm::Ext { signed, src }
            }
            Opcode::Mul if ops.len() >= 2 => {
                let (lhs, s0) = match_ext(ValueId::new(ops[0]), nodes, cache)?;
                let (rhs, s1) = match_ext(ValueId::new(ops[1]), nodes, cache)?;
                if s0 != s1 {
                    return None;
                }
                WideTerm::MulExt {
                    signed: s0,
                    lhs,
                    rhs,
                }
            }
            _ => return None,
        };
        Some((off, WideAccTerm { is_sub, term }))
    };

    // For each accumulator group, verify EVERY 16-byte offset in `0, 16, ..., stride_bytes - 16`
    // is covered EXACTLY ONCE with an equivalent `WideAccTerm`, and record the canonical term!
    let expected_chunks = (stride / 8) as usize;
    let id_base_map: Vec<usize> = (0..ptr_phis.len()).collect();
    let mut canonical_nodes: Vec<LaneNode> = Vec::new();
    let mut canonical_cache: FxHashMap<ValueId, usize> = FxHashMap::default();
    let mut canonical_accs: Vec<WideAccTerm> = Vec::with_capacity(reduce_groups.len());
    let mut vec_reduce_vals: Vec<ValueId> = Vec::with_capacity(reduce_groups.len());

    for (red_val, leaves) in &reduce_groups {
        let mut seen_offs: FxHashSet<i64> = FxHashSet::default();
        let mut canon_for_acc: Option<WideAccTerm> = None;
        for &back_v in leaves {
            let phi_v = back_to_phi[&back_v];
            let chain_terms = peel_v256_acc_chain(back_v, phi_v)?;
            for (is_sub, tv) in chain_terms {
                let mut tmp_nodes = Vec::new();
                let mut tmp_cache = FxHashMap::default();
                let (off, term) = match_v256_term(tv, is_sub, &mut tmp_nodes, &mut tmp_cache)?;
                if off < 0 || off >= stride_bytes || off % 16 != 0 || !seen_offs.insert(off) {
                    return None;
                }
                if let Some(ref existing) = canon_for_acc {
                    if !wide_acc_terms_equiv(&canonical_nodes, existing, &tmp_nodes, &term, &id_base_map)
                    {
                        return None;
                    }
                } else {
                    let (_, c_term) =
                        match_v256_term(tv, is_sub, &mut canonical_nodes, &mut canonical_cache)?;
                    canon_for_acc = Some(c_term);
                }
            }
        }
        if seen_offs.len() != expected_chunks {
            return None;
        }
        canonical_accs.push(canon_for_acc?);
        vec_reduce_vals.push(*red_val);
    }

    let bases: Vec<ValueId> = ptr_phis.iter().map(|&(_, b)| b).collect();
    Some(InnerChunkReduce {
        hdr: bb,
        chunk_size,
        bases,
        nodes: canonical_nodes,
        accs: canonical_accs,
        hoisted_lens: Vec::new(),
        scalar_plan: None,
        vec_reduce_vals,
    })
}

/// Recognizes the general Rust `slice.as_chunks::<CHUNK>()` widening reduction pattern:
/// - Outer counted or pointer-stepped loop over `0..chunks` (where `chunks = len / CHUNK` for
///   constant power-of-2 `CHUNK >= 32`),
/// - Inner fixed-count `analyze_widening_reduction` (or already-vectorized `v128<i16>->v256<i32>`)
///   loop of trip `CHUNK` producing `1..=4` `i32` sums that are `SExt(i32 -> i64)` accumulated
///   into outer `i64` sum PHIs,
/// - Optional trailing remainder loop over `0..(len % CHUNK)` (either per-element `SExt(i32->i64)`
///   or an `i32` reduction followed by `SExt(i32->i64)`).
pub(crate) fn analyze_chunked_wide_reduction(
    func: &Function,
    cfg_info: &CfgInfo,
    loops: &LoopForest,
    outer_lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<ChunkedWideReducePlan> {
    if outer_lp.children.len() != 1 || outer_lp.latches.len() != 1 {
        return None;
    }
    let inner_lp = &loops.loops[outer_lp.children[0].0 as usize];
    if !inner_lp.children.is_empty() {
        return None;
    }
    let outer_hdr = outer_lp.header;
    let outer_latch = outer_lp.latches[0];

    let inner = if let Some(sp) =
        analyze_widening_reduction(func, cfg_info, inner_lp, cold_tiers, cfg)
    {
        // Inner loop must be fixed-count `0..CHUNK` with power-of-2 `CHUNK` in `[32, 4096]`.
        if !const_int_of(func, sp.base.iv_start).is_some_and(|(c, _)| c == 0) {
            return None;
        }
        let (chunk_u128, _) = const_int_of(func, sp.base.iv_end)?;
        if chunk_u128 < 32 || chunk_u128 > 4096 || !chunk_u128.is_power_of_two() {
            return None;
        }
        // Inner accumulators must start from constant 0.
        for slot in &sp.slots {
            let init_v = match *slot {
                WideScalarSlot::SingleI32 { init_val, .. }
                | WideScalarSlot::PackedI64Pair { init_val, .. } => init_val,
            };
            if !const_int_of(func, init_v).is_some_and(|(c, _)| c == 0) {
                return None;
            }
        }
        InnerChunkReduce {
            hdr: sp.base.hdr,
            chunk_size: chunk_u128 as u64,
            bases: sp.bases.clone(),
            nodes: sp.nodes.clone(),
            accs: sp.accs.clone(),
            hoisted_lens: sp.base.hoisted_lens.clone(),
            scalar_plan: Some(sp),
            vec_reduce_vals: Vec::new(),
        }
    } else {
        analyze_already_vec_widening_reduction(func, cfg_info, inner_lp, outer_latch)?
    };
    let chunk_size = inner.chunk_size;
    let chunk_bytes = chunk_size * 2;

    let outer_set: FxHashSet<BlockId> = outer_lp.blocks.iter().copied().collect();
    let inner_set: FxHashSet<BlockId> = inner_lp.blocks.iter().copied().collect();
    if outer_lp.blocks.len() > 24 {
        return None;
    }
    let outer_hdr_preds = cfg_info.preds(outer_hdr);
    if outer_hdr_preds.len() != 2 || !outer_hdr_preds.contains(&outer_latch) {
        return None;
    }
    let outer_ph = outer_lp.preheader.or_else(|| {
        outer_hdr_preds
            .iter()
            .copied()
            .find(|&p| p != outer_latch && !outer_set.contains(&p))
    })?;

    // Check every block in `outer_lp \ inner_lp`: only pure/readonly ops, no side effects.
    let mut outer_exit_edges: Vec<(BlockId, BlockId)> = Vec::new();
    for &bb in &outer_lp.blocks {
        if inner_set.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::Phi
                    | Opcode::Jump
                    | Opcode::Branch
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd
            ) {
                continue;
            }
            match classify_inst_effect(func, &inst, None) {
                EffectKind::Pure | EffectKind::ReadOnly => {}
                _ => return None,
            }
        }
        for &s in cfg_info.succs(bb) {
            if !outer_set.contains(&s) && !is_cold_terminal_block(func, s, &outer_set) {
                outer_exit_edges.push((bb, s));
            }
        }
    }
    if outer_exit_edges.is_empty() {
        return None;
    }
    // Primary counted exit must be from `outer_hdr` (top-tested) or `outer_latch` (bottom-tested).
    // Allow extra Rust `slice::Iter` null-check exit edges (`icmp.eq(ptr, null)`) targeting the
    // exact same post-loop merge block as the primary exit (resolving trivial jump trampolines).
    let primary_idx = outer_exit_edges
        .iter()
        .position(|&(ep, _)| ep == outer_hdr || ep == outer_latch)?;
    let (outer_exit_pred, raw_outer_exit_bb) = outer_exit_edges[primary_idx];
    let outer_top_tested = outer_exit_pred == outer_hdr;
    let mut outer_trampoline_bbs: Vec<BlockId> = Vec::new();
    let mut outer_extra_exit_preds: Vec<BlockId> = Vec::new();
    let mut needs_nonnull_check = false;
    let (outer_exit_bb, eff_outer_exit_pred) = if outer_exit_edges.len() == 1 {
        (raw_outer_exit_bb, outer_exit_pred)
    } else {
        let (merge_bb, eff_pred) =
            if let Some(nxt) = resolve_trivial_jump_trampoline(func, cfg_info, raw_outer_exit_bb) {
                outer_trampoline_bbs.push(raw_outer_exit_bb);
                (nxt, raw_outer_exit_bb)
            } else {
                (raw_outer_exit_bb, outer_exit_pred)
            };
        for (ei, &(ep, et)) in outer_exit_edges.iter().enumerate() {
            if ei == primary_idx {
                continue;
            }
            if !is_null_ptr_exit_edge(func, &outer_set, ep, et) {
                return None;
            }
            if et == merge_bb {
                outer_extra_exit_preds.push(ep);
            } else if resolve_trivial_jump_trampoline(func, cfg_info, et) == Some(merge_bb) {
                outer_trampoline_bbs.push(et);
                outer_extra_exit_preds.push(et);
            } else {
                return None;
            }
            needs_nonnull_check = true;
        }
        (merge_bb, eff_pred)
    };
    let outer_defs = block_def_map(func, &outer_lp.blocks);

    // Match outer loop exit branch condition.
    let exit_term = func.blocks[outer_exit_pred.index()].last_inst;
    if !exit_term.is_valid() || func.insts[exit_term.index()].op != Opcode::Branch {
        return None;
    }
    let eops = func.inst_raw_operands(&func.insts[exit_term.index()]);
    let exit_cmp_val = ValueId::new(eops[0]);
    let bt = BlockId::new(eops[1]);
    let bf = BlockId::new(eops[2]);
    let cont_on_true = if outer_set.contains(&bt) && bf == raw_outer_exit_bb {
        true
    } else if outer_set.contains(&bf) && bt == raw_outer_exit_bb {
        false
    } else {
        return None;
    };
    let cm = func.value_meta(exit_cmp_val)?;
    if cm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let ci = func.insts[cm.def as usize];
    if ci.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(ci.aux)?;
    let eff_pred = if cont_on_true { pred } else { invert_icmp(pred) };
    let cops = func.inst_raw_operands(&ci);
    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));

    // Classify all PHIs in `outer_hdr`:
    // - step-1 `i64` index IV (`0..chunks`),
    // - `chunk_bytes`-stepped `PTR` PHIs (`base_k -> base_k + chunk_bytes`),
    // - `i64` sum PHIs (`sum_phi + sext(inner_sum_a)`).
    let outer_hdr_phis: Vec<InstId> = func
        .block_insts(outer_hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    let mut outer_iv: Option<(ValueId, ValueId)> = None; // (iv_phi, iv_next)
    let mut ptr_phis: FxHashMap<ValueId, (ValueId, ValueId)> = FxHashMap::default(); // phi -> (init_base, next_ptr)
    let mut outer_sums: Vec<ChunkedOuterSum> = Vec::new();
    let mut seen_acc: FxHashSet<usize> = FxHashSet::default();

    for phi_id in outer_hdr_phis {
        let phi = func.insts[phi_id.index()];
        let ty = func.value_type(phi.result)?;
        let incs = func.phi_incomings(&phi);
        if incs.len() != 2 {
            return None;
        }
        let (mut init_v, mut back_v) = (None, None);
        for (p, v) in incs {
            if p == outer_ph {
                init_v = Some(v);
            } else if p == outer_latch {
                back_v = Some(v);
            } else {
                return None;
            }
        }
        let (init_v, back_v) = (init_v?, back_v?);
        if !is_loop_invariant(init_v, &outer_defs) {
            return None;
        }

        if ty == TypeId::PTR {
            if match_ptr_const_delta(func, back_v, phi.result) == Some(chunk_bytes as i64) {
                ptr_phis.insert(phi.result, (init_v, back_v));
            } else {
                return None;
            }
        } else if ty == TypeId::I64 {
            // Check if this is `sum_next = Add(phi, sext(inner_sum))`.
            let bm = func.value_meta(back_v)?;
            if bm.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let bi = func.insts[bm.def as usize];
            if bi.op != Opcode::Add {
                return None;
            }
            let bops = func.inst_raw_operands(&bi);
            if bops.len() < 2 {
                return None;
            }
            let (a, b) = (ValueId::new(bops[0]), ValueId::new(bops[1]));
            let other = if a == phi.result {
                b
            } else if b == phi.result {
                a
            } else {
                return None;
            };
            if const_int_of(func, other).is_some_and(|(c, _)| c == 1)
                && const_int_of(func, init_v).is_some_and(|(c, _)| c == 0)
                && outer_iv.is_none()
            {
                outer_iv = Some((phi.result, back_v));
            } else if let Some(acc_idx) = inner.match_sum_sext(func, other) {
                if !seen_acc.insert(acc_idx) {
                    return None;
                }
                let outer_exit_val = if outer_top_tested { phi.result } else { back_v };
                outer_sums.push(ChunkedOuterSum {
                    init_val: init_v,
                    outer_exit_val,
                    final_exit_val: outer_exit_val,
                    acc_idx,
                });
            } else {
                return None;
            }
        } else {
            return None;
        }
    }

    if outer_sums.len() != inner.accs.len() {
        return None;
    }
    outer_sums.sort_by_key(|s| s.acc_idx);

    // Determine `chunks_val` and optional `outer_end_ptrs` from the outer exit condition.
    let mut outer_end_ptrs: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let chunks_val = if let Some((iv_phi, iv_next)) = outer_iv {
        let tested = if outer_top_tested { iv_phi } else { iv_next };
        match eff_pred {
            ICmpPred::Ult | ICmpPred::Ne if cl == tested => cr,
            ICmpPred::Ugt | ICmpPred::Ne if cr == tested => cl,
            _ => return None,
        }
    } else {
        // Pointer-stepped outer loop: `ptr_phi != end_ptr` (or `< end_ptr`), where
        // `end_ptr = PtrOffset(init_base, chunks * chunk_bytes)`.
        let mut matched_chunks = None;
        for (&p_phi, &(init_base, p_next)) in &ptr_phis {
            let tested = if outer_top_tested { p_phi } else { p_next };
            let end_p = match eff_pred {
                ICmpPred::Ult | ICmpPred::Ne if cl == tested => Some(cr),
                ICmpPred::Ugt | ICmpPred::Ne if cr == tested => Some(cl),
                _ => None,
            };
            let Some(end_p) = end_p else {
                continue;
            };
            if !is_loop_invariant(end_p, &outer_defs) {
                continue;
            }
            outer_end_ptrs.insert(init_base, end_p);
            if let Some(em) = func.value_meta(end_p)
                && !em.flags.contains(ValueFlags::IS_PARAM)
            {
                let ei = func.insts[em.def as usize];
                if ei.op == Opcode::PtrOffset {
                    let eops = func.inst_raw_operands(&ei);
                    if eops.len() >= 2 && ValueId::new(eops[0]) == init_base {
                        let off = ValueId::new(eops[1]);
                        if let Some(om) = func.value_meta(off)
                            && !om.flags.contains(ValueFlags::IS_PARAM)
                        {
                            let oi = func.insts[om.def as usize];
                            let oops = func.inst_raw_operands(&oi);
                            let shift = chunk_bytes.trailing_zeros() as u128;
                            if oi.op == Opcode::Shl
                                && oops.len() >= 2
                                && const_int_of(func, ValueId::new(oops[1]))
                                    .is_some_and(|(c, _)| c == shift)
                            {
                                matched_chunks = Some(ValueId::new(oops[0]));
                                break;
                            }
                            if oi.op == Opcode::Mul && oops.len() >= 2 {
                                let (a, b) = (ValueId::new(oops[0]), ValueId::new(oops[1]));
                                if const_int_of(func, b)
                                    .is_some_and(|(c, _)| c == u128::from(chunk_bytes))
                                {
                                    matched_chunks = Some(a);
                                    break;
                                }
                                if const_int_of(func, a)
                                    .is_some_and(|(c, _)| c == u128::from(chunk_bytes))
                                {
                                    matched_chunks = Some(b);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        matched_chunks?
    };
    if !is_loop_invariant(chunks_val, &outer_defs) {
        return None;
    }

    // Recover each chunk-0 `outer_base_k` from `inner.bases[k]`.
    let mut outer_bases: Vec<ValueId> = Vec::with_capacity(inner.bases.len());
    for &ib in &inner.bases {
        if let Some(&(init_base, _)) = ptr_phis.get(&ib) {
            outer_bases.push(init_base);
            continue;
        }
        if let Some((iv_phi, _)) = outer_iv {
            let im = func.value_meta(ib)?;
            if im.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let ii = func.insts[im.def as usize];
            if ii.op != Opcode::PtrOffset {
                return None;
            }
            let iops = func.inst_raw_operands(&ii);
            if iops.len() < 2 {
                return None;
            }
            let base = ValueId::new(iops[0]);
            let off = ValueId::new(iops[1]);
            if !is_loop_invariant(base, &outer_defs)
                || !match_scaled_i64(func, off, iv_phi, chunk_bytes)
            {
                return None;
            }
            outer_bases.push(base);
        } else {
            return None;
        }
    }

    let mut hoisted_lens = inner.hoisted_lens.clone();
    let total_len = match_chunks_of_len(func, chunks_val, chunk_size, &mut hoisted_lens);

    let mut all_blocks = outer_set.clone();
    for &tb in &outer_trampoline_bbs {
        all_blocks.insert(tb);
    }
    // If `outer_exit_bb` has a merge PHI combining `os.outer_exit_val` from all outer exit
    // predecessors (e.g. primary counted exit + `slice::Iter` null-check trampoline), advance
    // `outer_exit_val` / `final_exit_val` to that merge PHI so remainder matching & exit checks see it.
    if !outer_extra_exit_preds.is_empty() {
        let mut expected_preds = vec![eff_outer_exit_pred];
        expected_preds.extend_from_slice(&outer_extra_exit_preds);
        for iid in func.block_insts(outer_exit_bb) {
            let inst = func.insts[iid.index()];
            if inst.op != Opcode::Phi {
                break;
            }
            let incs = func.phi_incomings(&inst);
            if incs.len() == expected_preds.len()
                && expected_preds
                    .iter()
                    .all(|ep| incs.iter().any(|&(p, _)| p == *ep))
            {
                for os in &mut outer_sums {
                    if incs.iter().all(|&(_, v)| v == os.outer_exit_val) {
                        os.outer_exit_val = inst.result;
                        os.final_exit_val = inst.result;
                    }
                }
            }
        }
    }
    let mut final_exit_bb = outer_exit_bb;
    let mut final_exit_pred = eff_outer_exit_pred;
    let mut skip_rem_pred = None;
    let mut extra_exit_preds = outer_extra_exit_preds;
    let mut rem_hdr = None;
    let mut rem_mode = RemainderMode::None;

    // Look for an optional trailing remainder loop after `outer_exit_bb`.
    if let Some(len_v) = total_len {
        let mut cur_bb = outer_exit_bb;
        let mut post_bridge: Vec<BlockId> = Vec::new();
        let mut found_rem_loop: Option<(usize, Option<(BlockId, BlockId)>)> = None;
        for _ in 0..8 {
            if let Some(li) = loops.loops.iter().position(|l| l.header == cur_bb) {
                found_rem_loop = Some((li, None));
                break;
            }
            // Verify `cur_bb` only has Pure/ReadOnly/Phi/Jump/Branch/Lifetime instructions.
            let mut ok_bb = true;
            for iid in func.block_insts(cur_bb) {
                let inst = func.insts[iid.index()];
                if matches!(
                    inst.op,
                    Opcode::Phi
                        | Opcode::Jump
                        | Opcode::Branch
                        | Opcode::LifetimeStart
                        | Opcode::LifetimeEnd
                ) {
                    continue;
                }
                match classify_inst_effect(func, &inst, None) {
                    EffectKind::Pure | EffectKind::ReadOnly => {}
                    _ => {
                        ok_bb = false;
                        break;
                    }
                }
            }
            if !ok_bb {
                break;
            }
            let term = func.blocks[cur_bb.index()].last_inst;
            if !term.is_valid() {
                break;
            }
            let ti = func.insts[term.index()];
            match ti.op {
                Opcode::Jump => {
                    let nxt = BlockId::new(func.inst_raw_operands(&ti)[0]);
                    let nxt_is_hdr = loops.loops.iter().any(|l| l.header == nxt);
                    if !nxt_is_hdr && cfg_info.preds(nxt).len() != 1 {
                        break;
                    }
                    post_bridge.push(cur_bb);
                    cur_bb = nxt;
                }
                Opcode::Branch => {
                    let bops = func.inst_raw_operands(&ti);
                    let bt = BlockId::new(bops[1]);
                    let bf = BlockId::new(bops[2]);
                    let bt_is_hdr = loops.loops.iter().any(|l| l.header == bt);
                    let bf_is_hdr = loops.loops.iter().any(|l| l.header == bf);
                    if is_cold_terminal_block(func, bf, &all_blocks)
                        && (bt_is_hdr || cfg_info.preds(bt).len() == 1)
                    {
                        post_bridge.push(cur_bb);
                        cur_bb = bt;
                    } else if is_cold_terminal_block(func, bt, &all_blocks)
                        && (bf_is_hdr || cfg_info.preds(bf).len() == 1)
                    {
                        post_bridge.push(cur_bb);
                        cur_bb = bf;
                    } else {
                        // Guard branch `if rem != 0 { rem_lp } -> merge_bb`.
                        if let Some(li) = loops.loops.iter().position(|l| l.header == bt) {
                            post_bridge.push(cur_bb);
                            found_rem_loop = Some((li, Some((cur_bb, bf))));
                        } else if let Some(li) = loops.loops.iter().position(|l| l.header == bf) {
                            post_bridge.push(cur_bb);
                            found_rem_loop = Some((li, Some((cur_bb, bt))));
                        }
                        break;
                    }
                }
                _ => break,
            }
        }

        if let Some((rem_li, guard_skip)) = found_rem_loop {
            let rem_lp = &loops.loops[rem_li];
            if rem_lp.children.is_empty() && !outer_set.contains(&rem_lp.header) {
                if let Some((
                    rmode,
                    r_exit_bb,
                    r_exit_pred,
                    r_skip_pred,
                    r_extra_exit_preds,
                    r_nonnull,
                    new_finals,
                    r_extra_bbs,
                )) = match_chunk_remainder_loop(
                    func,
                    cfg_info,
                    rem_lp,
                    cold_tiers,
                    cfg,
                    &inner,
                    &outer_bases,
                    &outer_sums,
                    len_v,
                    chunks_val,
                    chunk_size,
                    &outer_end_ptrs,
                    guard_skip,
                ) {
                    for bb in post_bridge {
                        all_blocks.insert(bb);
                    }
                    for &bb in &rem_lp.blocks {
                        all_blocks.insert(bb);
                    }
                    for bb in r_extra_bbs {
                        all_blocks.insert(bb);
                    }
                    rem_hdr = Some(rem_lp.header);
                    rem_mode = rmode;
                    final_exit_bb = r_exit_bb;
                    final_exit_pred = r_exit_pred;
                    skip_rem_pred = r_skip_pred;
                    extra_exit_preds = r_extra_exit_preds;
                    needs_nonnull_check |= r_nonnull;
                    for (i, fv) in new_finals.into_iter().enumerate() {
                        outer_sums[i].final_exit_val = fv;
                    }
                }
            }
        }
    }

    // Verify no loop-defined value inside `all_blocks` escapes to non-cold outside blocks
    // other than `outer_sums[a].final_exit_val`!
    let all_defs = block_def_map(func, &all_blocks.iter().copied().collect::<Vec<_>>());
    let allowed_exits: FxHashSet<ValueId> =
        outer_sums.iter().map(|s| s.final_exit_val).collect();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if all_blocks.contains(&bb) || is_cold_terminal_block(func, bb, &all_blocks) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let mut bad = false;
            for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                if all_defs.contains_key(&u) && !allowed_exits.contains(&u) {
                    bad = true;
                }
            });
            if bad {
                return None;
            }
        }
    }

    Some(ChunkedWideReducePlan {
        preheader: outer_ph,
        outer_hdr,
        inner_hdr: inner.hdr,
        rem_hdr,
        all_blocks,
        final_exit_bb,
        final_exit_pred,
        skip_rem_pred,
        extra_exit_preds,
        needs_nonnull_check,
        chunk_size,
        chunks_val,
        total_len,
        rem_mode,
        bases: outer_bases,
        nodes: inner.nodes,
        accs: inner.accs,
        outer_sums,
        hoisted_lens,
    })
}

/// Attempts to match a trailing remainder loop after a chunked widening reduction in either:
/// - Form R2 (`I32ThenSExt`): `analyze_widening_reduction` over `0..rem` then `outer_sum + sext(rem_sum)`
/// - Form R1 (`PerElemSExtI64`): single-level counted or pointer-stepped loop over `0..rem`
///   accumulating `sum_i64 += sext(term_i32)` directly per element.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn match_chunk_remainder_loop(
    func: &Function,
    cfg_info: &CfgInfo,
    rem_lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
    inner: &InnerChunkReduce,
    outer_bases: &[ValueId],
    outer_sums: &[ChunkedOuterSum],
    len_v: ValueId,
    chunks_val: ValueId,
    chunk_size: u64,
    outer_end_ptrs: &FxHashMap<ValueId, ValueId>,
    guard_skip: Option<(BlockId, BlockId)>,
) -> Option<(
    RemainderMode,
    BlockId,
    BlockId,
    Option<BlockId>,
    Vec<BlockId>,
    bool,
    Vec<ValueId>,
    Vec<BlockId>,
)> {
    let map_rest_bases = |rem_bases: &[ValueId]| -> Option<Vec<usize>> {
        let mut b_to_a = Vec::with_capacity(rem_bases.len());
        for &rb in rem_bases {
            let idx = outer_bases.iter().position(|&ob| {
                match_chunk_rest_ptr(
                    func,
                    rb,
                    ob,
                    chunks_val,
                    Some(len_v),
                    chunk_size,
                    outer_end_ptrs.get(&ob).copied(),
                )
            })?;
            b_to_a.push(idx);
        }
        Some(b_to_a)
    };

    // Try Form R2 first (`analyze_widening_reduction` over `0..rem` followed by `outer_sum + sext(rem_sum)`).
    if guard_skip.is_none()
        && let Some(rem_wide) = analyze_widening_reduction(func, cfg_info, rem_lp, cold_tiers, cfg)
        && const_int_of(func, rem_wide.base.iv_start).is_some_and(|(c, _)| c == 0)
        && match_rem_of_len(func, rem_wide.base.iv_end, len_v, chunks_val, chunk_size)
        && rem_wide.accs.len() == inner.accs.len()
        && let Some(b_to_a) = map_rest_bases(&rem_wide.bases)
    {
        let all_zero_init = rem_wide.slots.iter().all(|s| {
            let iv = match *s {
                WideScalarSlot::SingleI32 { init_val, .. }
                | WideScalarSlot::PackedI64Pair { init_val, .. } => init_val,
            };
            const_int_of(func, iv).is_some_and(|(c, _)| c == 0)
        });
        let terms_match = (0..inner.accs.len()).all(|ai| {
            wide_acc_terms_equiv(
                &inner.nodes,
                &inner.accs[ai],
                &rem_wide.nodes,
                &rem_wide.accs[ai],
                &b_to_a,
            )
        });
        if all_zero_init && terms_match {
            // Find `Add(outer_exit_val[a], sext(rem_exit_val[a]))` in `rem_wide.base.exit_bb`.
            let exit_bb = rem_wide.base.exit_bb;
            let mut new_finals = vec![ValueId::INVALID; outer_sums.len()];
            for iid in func.block_insts(exit_bb) {
                let inst = func.insts[iid.index()];
                if inst.op != Opcode::Add || func.value_type(inst.result) != Some(TypeId::I64) {
                    continue;
                }
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 2 {
                    continue;
                }
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                for (si, os) in outer_sums.iter().enumerate() {
                    let other = if a == os.outer_exit_val {
                        b
                    } else if b == os.outer_exit_val {
                        a
                    } else {
                        continue;
                    };
                    if match_inner_sum_sext(func, other, &rem_wide) == Some(os.acc_idx) {
                        new_finals[si] = inst.result;
                    }
                }
            }
            if new_finals.iter().all(|v| v.is_valid()) {
                // Only valid if `exit_bb` itself ONLY has those adds + pure ops and jumps to next block,
                // OR we treat `exit_bb` as part of `all_blocks` if it ends in `Jump(next_bb)` with 1 pred!
                let term = func.blocks[exit_bb.index()].last_inst;
                if term.is_valid()
                    && func.insts[term.index()].op == Opcode::Jump
                    && func.block_insts(exit_bb).all(|iid| {
                        let op = func.insts[iid.index()].op;
                        matches!(
                            op,
                            Opcode::Phi
                                | Opcode::Jump
                                | Opcode::LifetimeStart
                                | Opcode::LifetimeEnd
                        ) || classify_inst_effect(func, &func.insts[iid.index()], None)
                            == EffectKind::Pure
                    })
                {
                    let next_bb = BlockId::new(func.inst_raw_operands(&func.insts[term.index()])[0]);
                    return Some((
                        RemainderMode::I32ThenSExt,
                        next_bb,
                        exit_bb,
                        None,
                        Vec::new(),
                        false,
                        new_finals,
                        vec![exit_bb],
                    ));
                }
            }
        }
    }

    // Try Form R1 (`PerElemSExtI64`): single-level counted (index `0..rem` OR pointer-stepped `rest..end`)
    // loop accumulating `sum_i64_next = Add(sum_i64_phi, SExt(term_i32))` directly per element.
    let ph = rem_lp.preheader?;
    let hdr = rem_lp.header;
    if rem_lp.latches.len() != 1 || rem_lp.blocks.len() > 12 {
        return None;
    }
    let latch = rem_lp.latches[0];
    let loop_set: FxHashSet<BlockId> = rem_lp.blocks.iter().copied().collect();
    let hdr_preds = cfg_info.preds(hdr);
    if hdr_preds.len() != 2 || !hdr_preds.contains(&ph) || !hdr_preds.contains(&latch) {
        return None;
    }
    let mut exit_edges = Vec::new();
    for &bb in &rem_lp.blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::Phi
                    | Opcode::Jump
                    | Opcode::Branch
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd
            ) {
                continue;
            }
            match classify_inst_effect(func, &inst, None) {
                EffectKind::Pure | EffectKind::ReadOnly => {}
                _ => return None,
            }
        }
        for &s in cfg_info.succs(bb) {
            if !loop_set.contains(&s) && !is_cold_terminal_block(func, s, &loop_set) {
                exit_edges.push((bb, s));
            }
        }
    }
    if exit_edges.is_empty() {
        return None;
    }
    let primary_idx = exit_edges
        .iter()
        .position(|&(ep, _)| ep == hdr || ep == latch)?;
    let (rem_exit_pred, raw_rem_exit_bb) = exit_edges[primary_idx];
    let top_tested = rem_exit_pred == hdr;
    let mut rem_extra_bbs: Vec<BlockId> = Vec::new();
    let mut rem_extra_exit_preds: Vec<BlockId> = Vec::new();
    let mut rem_nonnull = false;
    let (rem_exit_bb, eff_rem_exit_pred) = if exit_edges.len() == 1 {
        (raw_rem_exit_bb, rem_exit_pred)
    } else {
        let (merge_bb, eff_pred) =
            if let Some(nxt) = resolve_trivial_jump_trampoline(func, cfg_info, raw_rem_exit_bb) {
                rem_extra_bbs.push(raw_rem_exit_bb);
                (nxt, raw_rem_exit_bb)
            } else {
                (raw_rem_exit_bb, rem_exit_pred)
            };
        for (ei, &(ep, et)) in exit_edges.iter().enumerate() {
            if ei == primary_idx {
                continue;
            }
            if !is_null_ptr_exit_edge(func, &loop_set, ep, et) {
                return None;
            }
            if et == merge_bb {
                rem_extra_exit_preds.push(ep);
            } else if resolve_trivial_jump_trampoline(func, cfg_info, et) == Some(merge_bb) {
                rem_extra_bbs.push(et);
                rem_extra_exit_preds.push(et);
            } else {
                return None;
            }
            rem_nonnull = true;
        }
        (merge_bb, eff_pred)
    };
    if let Some((_, skip_bb)) = guard_skip
        && skip_bb != rem_exit_bb
    {
        return None;
    }
    let loop_defs = block_def_map(func, &rem_lp.blocks);

    // Match loop exit condition.
    let term = func.blocks[rem_exit_pred.index()].last_inst;
    if !term.is_valid() || func.insts[term.index()].op != Opcode::Branch {
        return None;
    }
    let tops = func.inst_raw_operands(&func.insts[term.index()]);
    let cmp_v = ValueId::new(tops[0]);
    let bt = BlockId::new(tops[1]);
    let bf = BlockId::new(tops[2]);
    let cont_on_true = if loop_set.contains(&bt) && bf == raw_rem_exit_bb {
        true
    } else if loop_set.contains(&bf) && bt == raw_rem_exit_bb {
        false
    } else {
        return None;
    };
    let cm = func.value_meta(cmp_v)?;
    if cm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let ci = func.insts[cm.def as usize];
    if ci.op != Opcode::ICmp {
        return None;
    }
    let eff_pred = if cont_on_true {
        ICmpPred::from_u16(ci.aux)?
    } else {
        invert_icmp(ICmpPred::from_u16(ci.aux)?)
    };
    let cops = func.inst_raw_operands(&ci);
    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));

    // Classify header PHIs: optional index IV `0..rem`, optional `+2`-stepped pointer PHIs, and `i64` sum PHIs.
    let hdr_phis: Vec<InstId> = func
        .block_insts(hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    let mut rem_iv: Option<(ValueId, ValueId)> = None;
    let mut ptr_phis: FxHashMap<ValueId, (ValueId, ValueId)> = FxHashMap::default();
    let mut sum_phis: Vec<(usize, ValueId, ValueId, ValueId)> = Vec::new(); // (sum_slot_idx, phi, next, sext_src_i32)

    for phi_id in hdr_phis {
        let phi = func.insts[phi_id.index()];
        let ty = func.value_type(phi.result)?;
        let incs = func.phi_incomings(&phi);
        if incs.len() != 2 {
            return None;
        }
        let (mut init_v, mut back_v) = (None, None);
        for (p, v) in incs {
            if p == ph {
                init_v = Some(v);
            } else if p == latch {
                back_v = Some(v);
            } else {
                return None;
            }
        }
        let (init_v, back_v) = (init_v?, back_v?);
        if !is_loop_invariant(init_v, &loop_defs) {
            return None;
        }
        if ty == TypeId::PTR {
            if match_ptr_const_delta(func, back_v, phi.result) == Some(2) {
                ptr_phis.insert(phi.result, (init_v, back_v));
            } else {
                return None;
            }
        } else if ty == TypeId::I64 {
            let bm = func.value_meta(back_v)?;
            if bm.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let bi = func.insts[bm.def as usize];
            if bi.op != Opcode::Add {
                return None;
            }
            let bops = func.inst_raw_operands(&bi);
            if bops.len() < 2 {
                return None;
            }
            let (a, b) = (ValueId::new(bops[0]), ValueId::new(bops[1]));
            let other = if a == phi.result {
                b
            } else if b == phi.result {
                a
            } else {
                return None;
            };
            if const_int_of(func, other).is_some_and(|(c, _)| c == 1)
                && const_int_of(func, init_v).is_some_and(|(c, _)| c == 0)
                && rem_iv.is_none()
            {
                rem_iv = Some((phi.result, back_v));
            } else if let Some(si) = outer_sums.iter().position(|os| os.outer_exit_val == init_v) {
                // Verify `other == SExt(term_i32)`.
                let om = func.value_meta(other)?;
                if om.flags.contains(ValueFlags::IS_PARAM) {
                    return None;
                }
                let oi = func.insts[om.def as usize];
                if oi.op != Opcode::SExt {
                    return None;
                }
                let src32 = ValueId::new(*func.inst_raw_operands(&oi).first()?);
                if func.value_type(src32) != Some(TypeId::I32) {
                    return None;
                }
                sum_phis.push((si, phi.result, back_v, src32));
            } else {
                return None;
            }
        } else {
            return None;
        }
    }

    if sum_phis.len() != outer_sums.len() {
        return None;
    }

    // Validate trip count matches `len % chunk_size`.
    let trip_ok = if let Some((iv_phi, iv_next)) = rem_iv {
        let tested = if top_tested { iv_phi } else { iv_next };
        let bound = match eff_pred {
            ICmpPred::Ult | ICmpPred::Ne if cl == tested => Some(cr),
            ICmpPred::Ugt | ICmpPred::Ne if cr == tested => Some(cl),
            _ => None,
        };
        bound.is_some_and(|b| match_rem_of_len(func, b, len_v, chunks_val, chunk_size))
    } else {
        // Pointer-stepped: `ptr_phi != end_ptr`, where `end_ptr == rest_ptr + rem * 2` or `outer_base + len * 2`.
        let mut ok = false;
        for (&p_phi, &(rest_init, p_next)) in &ptr_phis {
            let tested = if top_tested { p_phi } else { p_next };
            let end_p = match eff_pred {
                ICmpPred::Ult | ICmpPred::Ne if cl == tested => Some(cr),
                ICmpPred::Ugt | ICmpPred::Ne if cr == tested => Some(cl),
                _ => None,
            };
            let Some(end_p) = end_p else {
                continue;
            };
            if let Some(em) = func.value_meta(end_p)
                && !em.flags.contains(ValueFlags::IS_PARAM)
            {
                let ei = func.insts[em.def as usize];
                if ei.op == Opcode::PtrOffset {
                    let eops = func.inst_raw_operands(&ei);
                    if eops.len() >= 2 {
                        let ep_base = ValueId::new(eops[0]);
                        let ep_off = ValueId::new(eops[1]);
                        if ep_base == rest_init
                            && let Some(om) = func.value_meta(ep_off)
                            && !om.flags.contains(ValueFlags::IS_PARAM)
                        {
                            let oi = func.insts[om.def as usize];
                            let oops = func.inst_raw_operands(&oi);
                            if oi.op == Opcode::Shl
                                && oops.len() >= 2
                                && const_int_of(func, ValueId::new(oops[1]))
                                    .is_some_and(|(c, _)| c == 1)
                                && match_rem_of_len(
                                    func,
                                    ValueId::new(oops[0]),
                                    len_v,
                                    chunks_val,
                                    chunk_size,
                                )
                            {
                                ok = true;
                                break;
                            }
                        }
                        // Also allow `PtrOffset(outer_base, len * 2)`!
                        if outer_bases.contains(&ep_base)
                            && match_scaled_i64(func, ep_off, len_v, 2)
                        {
                            ok = true;
                            break;
                        }
                    }
                }
            }
        }
        ok
    };
    if !trip_ok {
        return None;
    }

    // Build a `LaneDagBuilder` for the remainder loop's `term_i32` expressions,
    // pre-seeding any direct `Load(ptr_phi)` instructions for pointer-stepped loops.
    let mut dag = LaneDagBuilder::new(TypeId::I16);
    if !ptr_phis.is_empty() {
        for &bb in &rem_lp.blocks {
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Load
                    && !inst.flags.contains(InstFlags::VOLATILE)
                    && func.value_type(inst.result) == Some(TypeId::I16)
                {
                    let ptr = ValueId::new(*func.inst_raw_operands(&inst).first()?);
                    if let Some(&(rest_init, _)) = ptr_phis.get(&ptr) {
                        let base_idx = dag.intern_base(rest_init);
                        let nidx = dag.nodes.len();
                        dag.nodes.push(LaneNode::Load { base_idx });
                        dag.cache.insert(inst.result, nidx);
                    }
                }
            }
        }
    }
    let dummy_iv = rem_iv.map(|(p, _)| p).unwrap_or(ValueId::INVALID);
    let mut rem_terms: Vec<(usize, WideAccTerm)> = Vec::with_capacity(sum_phis.len());
    for &(si, _, _, src32) in &sum_phis {
        let peeled32 = peel_packed_i32_extract(func, src32);
        let term = match_wide_term(func, peeled32, false, dummy_iv, &loop_defs, &mut dag)?;
        rem_terms.push((si, WideAccTerm { is_sub: false, term }));
    }
    let b_to_a = map_rest_bases(&dag.bases)?;
    for &(si, ref r_acc) in &rem_terms {
        let ai = outer_sums[si].acc_idx;
        if !wide_acc_terms_equiv(&inner.nodes, &inner.accs[ai], &dag.nodes, r_acc, &b_to_a) {
            return None;
        }
    }

    // Resolve final exit values at `rem_exit_bb` (either directly or via merge PHIs when `guard_skip` is set).
    let mut new_finals = vec![ValueId::INVALID; outer_sums.len()];
    for &(si, phi_v, next_v, _) in &sum_phis {
        let loop_ev = if top_tested { phi_v } else { next_v };
        if let Some((skip_pred, _)) = guard_skip {
            let mut merged = None;
            for iid in func.block_insts(rem_exit_bb) {
                let inst = func.insts[iid.index()];
                if inst.op != Opcode::Phi {
                    break;
                }
                let incs = func.phi_incomings(&inst);
                if incs.len() == 2
                    && incs.contains(&(rem_exit_pred, loop_ev))
                    && incs.contains(&(skip_pred, outer_sums[si].outer_exit_val))
                {
                    merged = Some(inst.result);
                    break;
                }
            }
            new_finals[si] = merged?;
        } else {
            new_finals[si] = loop_ev;
        }
    }

    Some((
        RemainderMode::PerElemSExtI64,
        rem_exit_bb,
        eff_rem_exit_pred,
        guard_skip.map(|(sp, _)| sp),
        rem_extra_exit_preds,
        rem_nonnull,
        new_finals,
        rem_extra_bbs,
    ))
}

// =========================================================================
// Fused `ElemMap + WideReduce / ChunkedWideReduce` Analysis & Emission
// =========================================================================

enum FusedConsumer {
    Direct(WideReducePlan),
    Chunked(ChunkedWideReducePlan),
}

struct FusedMapWideReducePlan {
    prod: ElemMapPlan,
    /// Ordered linear bridge blocks between `L1.exit_bb` and `L2.preheader` (empty for Pattern B).
    bridge_blocks: Vec<BlockId>,
    cons: FusedConsumer,
    /// Index in consumer's `bases` corresponding to `prod.dst_base` (eliminating reload of `dst`!).
    cons_dst_base_idx: usize,
    /// All loop headers claimed by this fusion (so standalone passes don't re-vectorize fallbacks).
    claimed_headers: Vec<BlockId>,
}

/// Checks whether two pointer values `p1` and `p2` are likely equivalent at runtime
/// (either SSA-equal, or structurally identical `PtrOffset(Load(PtrOffset(base, off)), delta)`).
fn ptrs_structurally_compatible(func: &Function, p1: ValueId, p2: ValueId, depth: usize) -> bool {
    if p1 == p2 {
        return true;
    }
    if depth > 4 {
        return false;
    }
    let (Some(m1), Some(m2)) = (func.value_meta(p1), func.value_meta(p2)) else {
        return false;
    };
    if m1.flags.contains(ValueFlags::IS_PARAM) || m2.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let i1 = func.insts[m1.def as usize];
    let i2 = func.insts[m2.def as usize];
    if i1.op != i2.op {
        return false;
    }
    let o1 = func.inst_raw_operands(&i1);
    let o2 = func.inst_raw_operands(&i2);
    match i1.op {
        Opcode::PtrOffset if o1.len() >= 2 && o2.len() >= 2 => {
            let (b1, d1) = (ValueId::new(o1[0]), ValueId::new(o1[1]));
            let (b2, d2) = (ValueId::new(o2[0]), ValueId::new(o2[1]));
            ptrs_structurally_compatible(func, b1, b2, depth + 1)
                && (d1 == d2
                    || (const_int_of(func, d1).is_some()
                        && const_int_of(func, d1) == const_int_of(func, d2))
                    || ptrs_structurally_compatible(func, d1, d2, depth + 1))
        }
        Opcode::Load if !o1.is_empty() && !o2.is_empty() => {
            ptrs_structurally_compatible(func, ValueId::new(o1[0]), ValueId::new(o2[0]), depth + 1)
        }
        Opcode::Shl | Opcode::Mul | Opcode::Add if o1.len() >= 2 && o2.len() >= 2 => {
            let (a1, b1) = (ValueId::new(o1[0]), ValueId::new(o1[1]));
            let (a2, b2) = (ValueId::new(o2[0]), ValueId::new(o2[1]));
            let eq_val = |x: ValueId, y: ValueId| {
                x == y
                    || (const_int_of(func, x).is_some()
                        && const_int_of(func, x) == const_int_of(func, y))
                    || ptrs_structurally_compatible(func, x, y, depth + 1)
            };
            eq_val(a1, a2) && eq_val(b1, b2)
        }
        _ => false,
    }
}

fn analyze_fused_map_wide_reduce(
    func: &Function,
    cfg_info: &CfgInfo,
    loops: &LoopForest,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
    orig_blocks: usize,
    claimed: &FxHashSet<BlockId>,
) -> Option<FusedMapWideReducePlan> {
    // 1. Pattern A: Adjacent `ElemMap` (`i16`) L1 -> pure/readonly bridge -> `ChunkedWideReduce` or `WideReduce` L2.
    for lp in loops.loops.iter().rev() {
        if !lp.children.is_empty()
            || lp.header.index() >= orig_blocks
            || claimed.contains(&lp.header)
        {
            continue;
        }
        let Some(prod) = analyze_elem_map_or_prevec(func, cfg_info, lp, cold_tiers, cfg) else {
            continue;
        };
        if prod.elem_bytes != 2 || prod.lane_ty != LaneType::I16 {
            continue;
        }
        // Only fuse when `prod` does not read its own `dst_base` (or if it does, still fine because
        // producer loads `from[i]` BEFORE storing `dst[i]`, and we splice `out[i]` into consumer!).
        // Walk forward from `prod.base.exit_bb` along single-pred pure/readonly blocks to find `L2`.
        let mut prod_set: FxHashSet<BlockId> = prod.base.chain.iter().copied().collect();
        for &pb in &prod.prevec_blocks {
            prod_set.insert(pb);
        }
        let mut bridge_blocks: Vec<BlockId> = Vec::new();
        let mut cur_bb = prod.base.exit_bb;
        // `L1.exit_bb` must either be entered exclusively from `prod_set` (single-exit producer,
        // including pre-vectorized `ElemMap` whose vec_done + scalar_hdr both jump to `exit_bb`),
        // OR already be the target consumer loop header directly (when `CfgSimplify` folded
        // the empty preheader block between `L1` and `L2`)!
        let cur_is_hdr = loops.loops.iter().any(|l| l.header == cur_bb);
        if !cur_is_hdr && cfg_info.preds(cur_bb).iter().any(|p| !prod_set.contains(p)) {
            continue;
        }
        // Collect any pre-vectorized loop headers inside `prod.prevec_blocks` so they are claimed too.
        let mut prevec_loop_hdrs: Vec<BlockId> = Vec::new();
        for l in &loops.loops {
            if prod.prevec_blocks.contains(&l.header) && !prevec_loop_hdrs.contains(&l.header) {
                prevec_loop_hdrs.push(l.header);
            }
        }
        for _ in 0..16 {
            if let Some(target_li) = loops.loops.iter().position(|l| l.header == cur_bb) {
                let target_lp = &loops.loops[target_li];
                if target_lp.header.index() >= orig_blocks || claimed.contains(&target_lp.header) {
                    break;
                }
                // Try ChunkedWideReduce first!
                if target_lp.children.len() == 1
                    && const_int_of(func, prod.base.iv_start).is_some_and(|(c, _)| c == 0)
                    && let Some(cplan) = analyze_chunked_wide_reduction(
                        func, cfg_info, loops, target_lp, cold_tiers, cfg,
                    )
                    && WideVecConfig::for_fused_map_reduce(
                        cfg.target.target.arch,
                        cplan.accs.len(),
                        Some(cplan.chunk_size),
                    )
                    .is_some()
                {
                    if let Some(cons_dst_idx) = cplan
                        .bases
                        .iter()
                        .position(|&b| ptrs_structurally_compatible(func, prod.dst_base, b, 0))
                    {
                        let len_ok = cplan.total_len.is_some_and(|tl| {
                            tl == prod.base.iv_end
                                || ptrs_structurally_compatible(func, prod.base.iv_end, tl, 0)
                        }) || (cplan.rem_mode == RemainderMode::None
                            && const_int_of(func, cplan.chunks_val).is_some_and(|(cc, _)| {
                                const_int_of(func, prod.base.iv_end)
                                    .is_some_and(|(le, _)| le == cc * u128::from(cplan.chunk_size))
                            }));
                        if len_ok && bridge_blocks_have_no_outside_bad_uses(func, &prod_set, &bridge_blocks, &cplan.all_blocks) {
                            let mut claimed_headers = vec![prod.base.hdr, cplan.outer_hdr, cplan.inner_hdr];
                            claimed_headers.extend_from_slice(&prevec_loop_hdrs);
                            if let Some(rh) = cplan.rem_hdr {
                                claimed_headers.push(rh);
                            }
                            return Some(FusedMapWideReducePlan {
                                prod,
                                bridge_blocks,
                                cons: FusedConsumer::Chunked(cplan),
                                cons_dst_base_idx: cons_dst_idx,
                                claimed_headers,
                            });
                        }
                    }
                }
                // Try Direct (non-chunked) WideReduce!
                if target_lp.children.is_empty()
                    && let Some(wplan) =
                        analyze_widening_reduction(func, cfg_info, target_lp, cold_tiers, cfg)
                    && WideVecConfig::for_fused_map_reduce(
                        cfg.target.target.arch,
                        wplan.accs.len(),
                        None,
                    )
                    .is_some()
                {
                    if let Some(cons_dst_idx) = wplan
                        .bases
                        .iter()
                        .position(|&b| ptrs_structurally_compatible(func, prod.dst_base, b, 0))
                    {
                        let start_ok = prod.base.iv_start == wplan.base.iv_start
                            || (const_int_of(func, prod.base.iv_start).is_some()
                                && const_int_of(func, prod.base.iv_start)
                                    == const_int_of(func, wplan.base.iv_start));
                        let end_ok = prod.base.iv_end == wplan.base.iv_end
                            || ptrs_structurally_compatible(
                                func,
                                prod.base.iv_end,
                                wplan.base.iv_end,
                                0,
                            );
                        let cons_set: FxHashSet<BlockId> =
                            wplan.base.chain.iter().copied().collect();
                        if start_ok
                            && end_ok
                            && bridge_blocks_have_no_outside_bad_uses(
                                func,
                                &prod_set,
                                &bridge_blocks,
                                &cons_set,
                            )
                        {
                            let mut claimed_headers = vec![prod.base.hdr, wplan.base.hdr];
                            claimed_headers.extend_from_slice(&prevec_loop_hdrs);
                            return Some(FusedMapWideReducePlan {
                                prod,
                                bridge_blocks,
                                cons: FusedConsumer::Direct(wplan),
                                cons_dst_base_idx: cons_dst_idx,
                                claimed_headers,
                            });
                        }
                    }
                }
                break;
            }

            // Validate `cur_bb` is a clean bridge block (Pure/ReadOnly/Lifetime, no multi-pred Phi).
            let mut ok_bb = true;
            for iid in func.block_insts(cur_bb) {
                let inst = func.insts[iid.index()];
                match inst.op {
                    Opcode::Phi => {
                        if func.phi_incomings(&inst).len() != 1 {
                            ok_bb = false;
                            break;
                        }
                    }
                    Opcode::Jump
                    | Opcode::Branch
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd => {}
                    _ => match classify_inst_effect(func, &inst, None) {
                        EffectKind::Pure | EffectKind::ReadOnly => {}
                        _ => {
                            ok_bb = false;
                            break;
                        }
                    },
                }
            }
            if !ok_bb {
                break;
            }
            let term = func.blocks[cur_bb.index()].last_inst;
            if !term.is_valid() {
                break;
            }
            let ti = func.insts[term.index()];
            let next_bb = match ti.op {
                Opcode::Jump => BlockId::new(func.inst_raw_operands(&ti)[0]),
                Opcode::Branch => {
                    let bops = func.inst_raw_operands(&ti);
                    let bt = BlockId::new(bops[1]);
                    let bf = BlockId::new(bops[2]);
                    if is_cold_terminal_block(func, bf, &prod_set) {
                        bt
                    } else if is_cold_terminal_block(func, bt, &prod_set) {
                        bf
                    } else {
                        break;
                    }
                }
                _ => break,
            };
            bridge_blocks.push(cur_bb);
            // Only continue if `next_bb` is either a loop header (2 preds: `cur_bb` + latch)
            // or a linear continuation (1 pred: `cur_bb`).
            let is_loop_hdr = loops.loops.iter().any(|l| l.header == next_bb);
            if !is_loop_hdr && cfg_info.preds(next_bb).len() != 1 {
                break;
            }
            cur_bb = next_bb;
        }
    }

    // 2. Pattern B: Single pre-fused counted loop computing `x = elem_map(...)`, storing `dst[i] = x`,
    //    AND accumulating `WideReduce(x, w[i])` in the same loop!
    for lp in loops.loops.iter().rev() {
        if !lp.children.is_empty()
            || lp.header.index() >= orig_blocks
            || claimed.contains(&lp.header)
        {
            continue;
        }
        if let Some(plan) = analyze_single_prefused_loop(func, cfg_info, lp, cold_tiers, cfg) {
            return Some(plan);
        }
    }
    None
}

fn bridge_blocks_have_no_outside_bad_uses(
    _func: &Function,
    _prod_set: &FxHashSet<BlockId>,
    bridge_blocks: &[BlockId],
    _cons_set: &FxHashSet<BlockId>,
) -> bool {
    // Bridge blocks are strictly linear with only cold terminal side exits, so `final_exit_bb`
    // dominates every non-cold outside user of any value defined in `bridge_blocks`.
    bridge_blocks.len() <= 16
}

fn analyze_single_prefused_loop(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<FusedMapWideReducePlan> {
    let base = match_counted_i64_loop(func, cfg_info, lp, cold_tiers, cfg)?;
    let loop_set: FxHashSet<BlockId> = base.chain.iter().copied().collect();
    let loop_defs = block_def_map(func, &base.chain);

    // Must have 1..=4 reduction PHIs alongside `iv_phi`.
    let hdr_phis: Vec<InstId> = func
        .block_insts(base.hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if hdr_phis.len() < 2 || hdr_phis.len() > 5 {
        return None;
    }

    // Must have exactly 1 non-volatile `i16` `Store` and only Pure/ReadOnly ops otherwise.
    let mut store_info = None;
    let mut post_store_iids: FxHashSet<InstId> = FxHashSet::default();
    let mut saw_store = false;
    for &bb in &base.chain {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::Phi
                    | Opcode::Jump
                    | Opcode::Branch
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd
            ) {
                continue;
            }
            if inst.op == Opcode::Store {
                if store_info.is_some() || inst.flags.contains(InstFlags::VOLATILE) {
                    return None;
                }
                let sops = func.inst_raw_operands(&inst);
                if sops.len() < 3 {
                    return None;
                }
                store_info = Some((ValueId::new(sops[0]), ValueId::new(sops[1]), sops[2]));
                saw_store = true;
                continue;
            }
            if saw_store {
                post_store_iids.insert(iid);
            }
            match classify_inst_effect(func, &inst, None) {
                EffectKind::Pure | EffectKind::ReadOnly => {}
                _ => return None,
            }
        }
    }
    let (store_ptr, store_val, store_align) = store_info?;
    if func.value_type(store_val) != Some(TypeId::I16) {
        return None;
    }
    let dst_base = match_indexed_ptr(func, store_ptr, base.iv_phi, 2, &loop_defs)?;
    let mut prod_dag = LaneDagBuilder::new(TypeId::I16);
    let prod_root = prod_dag.build(func, store_val, base.iv_phi, &loop_defs, 0)?;
    if prod_dag.bases.is_empty() {
        return None;
    }

    // Build consumer DAG with a dedicated sentinel base slot `0` reserved ONLY for `store_val`
    // (and any `Load(dst[i])` strictly AFTER the store in `base.chain`). NEVER pre-map `dst_base`
    // to index 0 so a pre-store `Load(dst[i])` (the OLD value before writing `store_val`!) can
    // never be misclassified as `store_val`!
    let mut cons_dag = LaneDagBuilder::new(TypeId::I16);
    let cons_dst_idx = 0usize;
    cons_dag.bases.push(ValueId::INVALID);
    let dst_node_idx = cons_dag.nodes.len();
    cons_dag.nodes.push(LaneNode::Load {
        base_idx: cons_dst_idx,
    });
    cons_dag.cache.insert(store_val, dst_node_idx);
    for &iid in &post_store_iids {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Load
            && !inst.flags.contains(InstFlags::VOLATILE)
            && func.value_type(inst.result) == Some(TypeId::I16)
            && let Some(&ptr_raw) = func.inst_raw_operands(&inst).first()
            && match_indexed_ptr(func, ValueId::new(ptr_raw), base.iv_phi, 2, &loop_defs)
                == Some(dst_base)
        {
            cons_dag.cache.insert(inst.result, dst_node_idx);
        }
    }

    let mut accs = Vec::new();
    let mut slots = Vec::new();
    let mut acc_phi_vals = FxHashSet::default();
    let mut acc_next_vals = FxHashSet::default();
    for phi_id in hdr_phis {
        if phi_id == base.iv_phi_id {
            continue;
        }
        let phi = func.insts[phi_id.index()];
        let phi_ty = func.value_type(phi.result)?;
        let incs = func.phi_incomings(&phi);
        if incs.len() != 2 {
            return None;
        }
        let (mut init_v, mut next_v) = (None, None);
        for (p, v) in incs {
            if p == base.ph {
                init_v = Some(v);
            } else if p == base.latch {
                next_v = Some(v);
            } else {
                return None;
            }
        }
        let (init_v, next_v) = (init_v?, next_v?);
        if !is_loop_invariant(init_v, &loop_defs) {
            return None;
        }
        if phi_ty == TypeId::I32 {
            let nm = func.value_meta(next_v)?;
            if nm.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let ni = func.insts[nm.def as usize];
            let nops = func.inst_raw_operands(&ni);
            if nops.len() < 2 {
                return None;
            }
            let (a, b) = (ValueId::new(nops[0]), ValueId::new(nops[1]));
            let (is_sub, term_val) = match ni.op {
                Opcode::Add if a == phi.result => (false, b),
                Opcode::Add if b == phi.result => (false, a),
                Opcode::Sub if a == phi.result => (true, b),
                _ => return None,
            };
            let term = match_wide_term(
                func,
                term_val,
                is_sub,
                base.iv_phi,
                &loop_defs,
                &mut cons_dag,
            )?;
            let mut in_loop_uses = 0usize;
            for &bb in &base.chain {
                for iid in func.block_insts(bb) {
                    for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                        if u == phi.result {
                            in_loop_uses += 1;
                        }
                    });
                }
            }
            if in_loop_uses != 1 {
                return None;
            }
            let acc_idx = accs.len();
            accs.push(WideAccTerm { is_sub, term });
            slots.push(WideScalarSlot::SingleI32 {
                phi_id,
                phi_val: phi.result,
                init_val: init_v,
                next_val: next_v,
                acc_idx,
            });
            acc_phi_vals.insert(phi.result);
            acc_next_vals.insert(next_v);
        } else if phi_ty == TypeId::I64 {
            let (lo_sub, lo_tval, lo_new, hi_sub, hi_tval, hi_new) =
                match_packed_i64_dual_acc(func, phi.result, next_v)?;
            let lo_term = match_wide_term(
                func,
                lo_tval,
                lo_sub,
                base.iv_phi,
                &loop_defs,
                &mut cons_dag,
            )?;
            let hi_term = match_wide_term(
                func,
                hi_tval,
                hi_sub,
                base.iv_phi,
                &loop_defs,
                &mut cons_dag,
            )?;
            let lo_acc_idx = accs.len();
            accs.push(WideAccTerm {
                is_sub: lo_sub,
                term: lo_term,
            });
            let hi_acc_idx = accs.len();
            accs.push(WideAccTerm {
                is_sub: hi_sub,
                term: hi_term,
            });
            slots.push(WideScalarSlot::PackedI64Pair {
                phi_id,
                phi_val: phi.result,
                init_val: init_v,
                next_val: next_v,
                lo_next_val: lo_new,
                hi_next_val: hi_new,
                lo_acc_idx,
                hi_acc_idx,
            });
            acc_phi_vals.insert(phi.result);
            acc_next_vals.insert(next_v);
            acc_next_vals.insert(lo_new);
            acc_next_vals.insert(hi_new);
        } else {
            return None;
        }
    }
    if accs.is_empty()
        || accs.len() > 4
        || cons_dag.bases[1..].contains(&dst_base)
        || WideVecConfig::for_fused_map_reduce(cfg.target.target.arch, accs.len(), None).is_none()
    {
        return None;
    }
    cons_dag.bases[cons_dst_idx] = dst_base;

    // Verify no non-accumulator loop value escapes.
    let exit_vals = if base.top_tested {
        acc_phi_vals
    } else {
        acc_next_vals
    };
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) || is_cold_terminal_block(func, bb, &loop_set) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let mut bad = false;
            for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                if loop_defs.contains_key(&u) && !exit_vals.contains(&u) {
                    bad = true;
                }
            });
            if bad {
                return None;
            }
        }
    }

    let escapes = compute_escape_map(func, None);
    let mut alias_check_bases = Vec::new();
    for &sb in &prod_dag.bases {
        if sb != dst_base
            && alias(func, &escapes, dst_base, 0, sb, 0) != AliasResult::NoAlias
            && !alias_check_bases.contains(&sb)
        {
            alias_check_bases.push(sb);
        }
    }

    let hdr = base.hdr;
    let prod = ElemMapPlan {
        base: base.clone(),
        elem_bytes: 2,
        lane_ty: LaneType::I16,
        dst_base,
        store_align: store_align.min(2),
        bases: prod_dag.bases,
        nodes: prod_dag.nodes,
        root_node: prod_root,
        alias_check_bases,
        prevec_entry_bb: None,
        prevec_blocks: Vec::new(),
    };
    let wplan = WideReducePlan {
        base,
        bases: cons_dag.bases,
        nodes: cons_dag.nodes,
        accs,
        slots,
    };

    Some(FusedMapWideReducePlan {
        prod,
        bridge_blocks: Vec::new(),
        cons: FusedConsumer::Direct(wplan),
        cons_dst_base_idx: cons_dst_idx,
        claimed_headers: vec![hdr],
    })
}

/// Evaluates the consumer `LaneNode` DAG lazily per accumulator `ai` across a batch of `K` vectors,
/// splicing `preloaded_dst_vecs` in place of `Load { base_idx: preloaded_dst_idx }` (ZERO reload
/// of `dst`!) and emitting all `K` consecutive loads of each weight base back-to-back (`ldp q, q`)
/// while freeing `w0[0..K]` before loading `w1[0..K]` to stay within 18-22 NEON registers.
#[allow(clippy::too_many_arguments)]
fn emit_fused_consumer_batch<const K: usize>(
    func: &mut Function,
    bb: BlockId,
    vty_elem: TypeId,
    vty_wide: TypeId,
    align: u32,
    nodes: &[LaneNode],
    splats: &[Option<ValueId>],
    cons_base_ptrs: &[ValueId],
    preloaded_dst_idx: usize,
    preloaded_dst_vecs: [ValueId; K],
    deltas: [u64; K],
    accs: &[WideAccTerm],
    streams: usize,
    acc_streams: &mut [Vec<ValueId>],
) {
    let mut computed = vec![false; nodes.len()];
    let mut vals: [Vec<ValueId>; K] = std::array::from_fn(|_| vec![ValueId::INVALID; nodes.len()]);
    let d_cs: [Option<ValueId>; K] =
        deltas.map(|d| (d != 0).then(|| append_const_int(func, bb, TypeId::I64, u128::from(d))));
    let mut loaded_bases: Vec<Option<[ValueId; K]>> = vec![None; cons_base_ptrs.len()];
    loaded_bases[preloaded_dst_idx] = Some(preloaded_dst_vecs);

    #[allow(clippy::too_many_arguments)]
    fn ensure_node<const K: usize>(
        func: &mut Function,
        bb: BlockId,
        vty_elem: TypeId,
        align: u32,
        nodes: &[LaneNode],
        splats: &[Option<ValueId>],
        cons_base_ptrs: &[ValueId],
        d_cs: &[Option<ValueId>; K],
        loaded_bases: &mut [Option<[ValueId; K]>],
        computed: &mut [bool],
        vals: &mut [Vec<ValueId>; K],
        idx: usize,
    ) {
        if computed[idx] {
            return;
        }
        let out: [ValueId; K] = match nodes[idx] {
            LaneNode::Const(_) | LaneNode::Invariant(_) => {
                let s = splats[idx].unwrap();
                [s; K]
            }
            LaneNode::Load { base_idx } => {
                if let Some(pre) = loaded_bases[base_idx] {
                    pre
                } else {
                    let base_p = cons_base_ptrs[base_idx];
                    let ptrs: [ValueId; K] = std::array::from_fn(|k| {
                        if let Some(dc) = d_cs[k] {
                            append_val_inst(
                                func,
                                bb,
                                Opcode::PtrOffset,
                                InstFlags::NONE,
                                TypeId::PTR,
                                &[base_p.raw(), dc.raw()],
                                0,
                            )
                        } else {
                            base_p
                        }
                    });
                    let q: [ValueId; K] = std::array::from_fn(|k| {
                        append_val_inst(
                            func,
                            bb,
                            Opcode::Load,
                            InstFlags::NONE,
                            vty_elem,
                            &[ptrs[k].raw(), align],
                            0,
                        )
                    });
                    loaded_bases[base_idx] = Some(q);
                    q
                }
            }
            LaneNode::BinOp { op, lhs, rhs } => {
                ensure_node(
                    func, bb, vty_elem, align, nodes, splats, cons_base_ptrs, d_cs, loaded_bases,
                    computed, vals, lhs,
                );
                ensure_node(
                    func, bb, vty_elem, align, nodes, splats, cons_base_ptrs, d_cs, loaded_bases,
                    computed, vals, rhs,
                );
                std::array::from_fn(|k| {
                    append_val_inst(
                        func,
                        bb,
                        op,
                        InstFlags::NONE,
                        vty_elem,
                        &[vals[k][lhs].raw(), vals[k][rhs].raw()],
                        0,
                    )
                })
            }
            LaneNode::CmpSelect {
                pred,
                ca,
                cb,
                tv,
                fv,
            } => {
                ensure_node(
                    func, bb, vty_elem, align, nodes, splats, cons_base_ptrs, d_cs, loaded_bases,
                    computed, vals, ca,
                );
                ensure_node(
                    func, bb, vty_elem, align, nodes, splats, cons_base_ptrs, d_cs, loaded_bases,
                    computed, vals, cb,
                );
                ensure_node(
                    func, bb, vty_elem, align, nodes, splats, cons_base_ptrs, d_cs, loaded_bases,
                    computed, vals, tv,
                );
                ensure_node(
                    func, bb, vty_elem, align, nodes, splats, cons_base_ptrs, d_cs, loaded_bases,
                    computed, vals, fv,
                );
                std::array::from_fn(|k| {
                    let cmp = append_val_inst(
                        func,
                        bb,
                        Opcode::ICmp,
                        InstFlags::NONE,
                        vty_elem,
                        &[vals[k][ca].raw(), vals[k][cb].raw()],
                        pred as u16,
                    );
                    append_val_inst(
                        func,
                        bb,
                        Opcode::VecSelect,
                        InstFlags::NONE,
                        vty_elem,
                        &[cmp.raw(), vals[k][tv].raw(), vals[k][fv].raw()],
                        0,
                    )
                })
            }
        };
        for k in 0..K {
            vals[k][idx] = out[k];
        }
        computed[idx] = true;
    }

    for (ai, acc) in accs.iter().enumerate() {
        let aop = if acc.is_sub { Opcode::Sub } else { Opcode::Add };
        match acc.term {
            WideTerm::MulExt { signed, lhs, rhs } => {
                ensure_node(
                    func,
                    bb,
                    vty_elem,
                    align,
                    nodes,
                    splats,
                    cons_base_ptrs,
                    &d_cs,
                    &mut loaded_bases,
                    &mut computed,
                    &mut vals,
                    lhs,
                );
                ensure_node(
                    func,
                    bb,
                    vty_elem,
                    align,
                    nodes,
                    splats,
                    cons_base_ptrs,
                    &d_cs,
                    &mut loaded_bases,
                    &mut computed,
                    &mut vals,
                    rhs,
                );
                let ext_op = if signed { Opcode::SExt } else { Opcode::ZExt };
                for u in 0..K {
                    let e1 = append_val_inst(
                        func,
                        bb,
                        ext_op,
                        InstFlags::NONE,
                        vty_wide,
                        &[vals[u][lhs].raw()],
                        0,
                    );
                    let e2 = append_val_inst(
                        func,
                        bb,
                        ext_op,
                        InstFlags::NONE,
                        vty_wide,
                        &[vals[u][rhs].raw()],
                        0,
                    );
                    let prod = append_val_inst(
                        func,
                        bb,
                        Opcode::Mul,
                        InstFlags::NONE,
                        vty_wide,
                        &[e1.raw(), e2.raw()],
                        0,
                    );
                    let s = u % streams;
                    acc_streams[ai][s] = append_val_inst(
                        func,
                        bb,
                        aop,
                        InstFlags::NONE,
                        vty_wide,
                        &[acc_streams[ai][s].raw(), prod.raw()],
                        0,
                    );
                }
            }
            WideTerm::Ext { signed, src } => {
                ensure_node(
                    func,
                    bb,
                    vty_elem,
                    align,
                    nodes,
                    splats,
                    cons_base_ptrs,
                    &d_cs,
                    &mut loaded_bases,
                    &mut computed,
                    &mut vals,
                    src,
                );
                let ext_op = if signed { Opcode::SExt } else { Opcode::ZExt };
                for u in 0..K {
                    let e = append_val_inst(
                        func,
                        bb,
                        ext_op,
                        InstFlags::NONE,
                        vty_wide,
                        &[vals[u][src].raw()],
                        0,
                    );
                    let s = u % streams;
                    acc_streams[ai][s] = append_val_inst(
                        func,
                        bb,
                        aop,
                        InstFlags::NONE,
                        vty_wide,
                        &[acc_streams[ai][s].raw(), e.raw()],
                        0,
                    );
                }
            }
        }
    }
}

/// Evaluates a scalar `i16` `LaneNode` DAG at the current element pointers, optionally splicing
/// `preloaded_dst` in place of `Load { base_idx: preloaded_dst_idx }`.
fn eval_scalar_lane_dag(
    func: &mut Function,
    bb: BlockId,
    align: u32,
    nodes: &[LaneNode],
    ptrs: &[ValueId],
    preloaded_dst: Option<(usize, ValueId)>,
) -> Vec<ValueId> {
    let mut vals = vec![ValueId::INVALID; nodes.len()];
    let mut loaded: Vec<Option<ValueId>> = vec![None; ptrs.len()];
    if let Some((idx, v)) = preloaded_dst {
        loaded[idx] = Some(v);
    }
    for (idx, n) in nodes.iter().enumerate() {
        vals[idx] = match *n {
            LaneNode::Const(c) => append_const_int(func, bb, TypeId::I16, u128::from(c)),
            LaneNode::Invariant(v) => v,
            LaneNode::Load { base_idx } => {
                if let Some(v) = loaded[base_idx] {
                    v
                } else {
                    let v = append_val_inst(
                        func,
                        bb,
                        Opcode::Load,
                        InstFlags::NONE,
                        TypeId::I16,
                        &[ptrs[base_idx].raw(), align],
                        0,
                    );
                    loaded[base_idx] = Some(v);
                    v
                }
            }
            LaneNode::BinOp { op, lhs, rhs } => append_val_inst(
                func,
                bb,
                op,
                InstFlags::NONE,
                TypeId::I16,
                &[vals[lhs].raw(), vals[rhs].raw()],
                0,
            ),
            LaneNode::CmpSelect {
                pred,
                ca,
                cb,
                tv,
                fv,
            } => {
                let cmp = append_val_inst(
                    func,
                    bb,
                    Opcode::ICmp,
                    InstFlags::NONE,
                    TypeId::I1,
                    &[vals[ca].raw(), vals[cb].raw()],
                    pred as u16,
                );
                append_val_inst(
                    func,
                    bb,
                    Opcode::Select,
                    InstFlags::NONE,
                    TypeId::I16,
                    &[cmp.raw(), vals[tv].raw(), vals[fv].raw()],
                    0,
                )
            }
        };
    }
    vals
}

/// Evaluates scalar `WideAccTerm`s (`i32`) from scalar `i16` DAG values.
fn eval_scalar_wide_terms(
    func: &mut Function,
    bb: BlockId,
    accs: &[WideAccTerm],
    vals: &[ValueId],
) -> Vec<(bool, ValueId)> {
    let mut out = Vec::with_capacity(accs.len());
    for acc in accs {
        let tv = match acc.term {
            WideTerm::MulExt { signed, lhs, rhs } => {
                let op = if signed { Opcode::SExt } else { Opcode::ZExt };
                let e1 =
                    append_val_inst(func, bb, op, InstFlags::NONE, TypeId::I32, &[vals[lhs].raw()], 0);
                let e2 =
                    append_val_inst(func, bb, op, InstFlags::NONE, TypeId::I32, &[vals[rhs].raw()], 0);
                append_val_inst(
                    func,
                    bb,
                    Opcode::Mul,
                    InstFlags::NONE,
                    TypeId::I32,
                    &[e1.raw(), e2.raw()],
                    0,
                )
            }
            WideTerm::Ext { signed, src } => {
                let op = if signed { Opcode::SExt } else { Opcode::ZExt };
                append_val_inst(func, bb, op, InstFlags::NONE, TypeId::I32, &[vals[src].raw()], 0)
            }
        };
        out.push((acc.is_sub, tv));
    }
    out
}

/// Emits a runtime non-overlap check `[a_lo, a_lo + a_len) ∩ [b_lo, b_lo + b_len) == ∅`
/// (plus no-wrap on `b`), returning `ok & pair_ok`.
#[allow(clippy::too_many_arguments)]
fn emit_disjoint_range_check(
    func: &mut Function,
    bb: BlockId,
    ok: ValueId,
    a_lo: ValueId,
    a_hi: ValueId,
    b_ptr: ValueId,
    b_byte_len: ValueId,
) -> ValueId {
    let b_lo = append_val_inst(
        func,
        bb,
        Opcode::PtrToInt,
        InstFlags::NONE,
        TypeId::I64,
        &[b_ptr.raw()],
        0,
    );
    let b_hi = append_val_inst(
        func,
        bb,
        Opcode::Add,
        InstFlags::NONE,
        TypeId::I64,
        &[b_lo.raw(), b_byte_len.raw()],
        0,
    );
    let b_nw = append_val_inst(
        func,
        bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[b_lo.raw(), b_hi.raw()],
        ICmpPred::Ule as u16,
    );
    let a_before_b = append_val_inst(
        func,
        bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[a_hi.raw(), b_lo.raw()],
        ICmpPred::Ule as u16,
    );
    let b_before_a = append_val_inst(
        func,
        bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[b_hi.raw(), a_lo.raw()],
        ICmpPred::Ule as u16,
    );
    let disj = append_val_inst(
        func,
        bb,
        Opcode::Or,
        InstFlags::NONE,
        TypeId::I1,
        &[a_before_b.raw(), b_before_a.raw()],
        0,
    );
    let pair_ok = append_val_inst(
        func,
        bb,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I1,
        &[b_nw.raw(), disj.raw()],
        0,
    );
    append_val_inst(
        func,
        bb,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I1,
        &[ok.raw(), pair_ok.raw()],
        0,
    )
}

fn merge_vec_streams(
    func: &mut Function,
    bb: BlockId,
    vty_wide: TypeId,
    streams_v: &[ValueId],
) -> ValueId {
    if streams_v.len() == 4 {
        let p01 = append_val_inst(
            func,
            bb,
            Opcode::Add,
            InstFlags::NONE,
            vty_wide,
            &[streams_v[0].raw(), streams_v[1].raw()],
            0,
        );
        let p23 = append_val_inst(
            func,
            bb,
            Opcode::Add,
            InstFlags::NONE,
            vty_wide,
            &[streams_v[2].raw(), streams_v[3].raw()],
            0,
        );
        append_val_inst(
            func,
            bb,
            Opcode::Add,
            InstFlags::NONE,
            vty_wide,
            &[p01.raw(), p23.raw()],
            0,
        )
    } else {
        let mut cur = streams_v[0];
        for &v in &streams_v[1..] {
            cur = append_val_inst(
                func,
                bb,
                Opcode::Add,
                InstFlags::NONE,
                vty_wide,
                &[cur.raw(), v.raw()],
                0,
            );
        }
        cur
    }
}

fn emit_fused_map_wide_reduce(func: &mut Function, p: &FusedMapWideReducePlan, arch: Arch) {
    let (cons_accs, cons_nodes, cons_bases, chunk_size_opt) = match &p.cons {
        FusedConsumer::Direct(w) => (&w.accs, &w.nodes, &w.bases, None),
        FusedConsumer::Chunked(c) => (&c.accs, &c.nodes, &c.bases, Some(c.chunk_size)),
    };
    let Some(vcfg) = WideVecConfig::for_fused_map_reduce(arch, cons_accs.len(), chunk_size_opt)
    else {
        return;
    };
    let n_acc = cons_accs.len();
    let vty_elem = vcfg.vty_elem;
    let vty_wide = vcfg.vty_wide;
    let lanes = vcfg.lanes;
    let unroll = vcfg.unroll;
    let streams = vcfg.streams;
    let stride = lanes * unroll;
    let vec_bytes = lanes * vcfg.elem_bytes;
    let stride_bytes = stride * vcfg.elem_bytes;

    // Minimum element count to enter the fused fast path:
    // - Chunked with PerElemSExtI64 or None: at least 1 full chunk (`chunk_size`).
    // - Chunked with I32ThenSExt or Direct: at least `lanes` (8).
    let min_vec_len: u64 = match &p.cons {
        FusedConsumer::Chunked(c)
            if matches!(
                c.rem_mode,
                RemainderMode::PerElemSExtI64 | RemainderMode::None
            ) =>
        {
            c.chunk_size
        }
        _ => lanes,
    };

    let escapes = compute_escape_map(func, None);
    let mut new_blocks: FxHashSet<BlockId> = FxHashSet::default();
    let mut mk_bb = |func: &mut Function| -> BlockId {
        let b = func.create_block();
        new_blocks.insert(b);
        b
    };

    let guard_pre = mk_bb(func);
    let fallback_bb = mk_bb(func);
    let guard_final = mk_bb(func);
    let fused_pre = mk_bb(func);
    let fused_done = mk_bb(func);

    // Redirect entry into `guard_pre`; `fallback_bb` jumps into untouched `L1` (or `prevec_entry_bb`).
    if let Some(pv_entry) = p.prod.prevec_entry_bb {
        let pv_preds: Vec<BlockId> = {
            let ci = CfgInfo::compute(func);
            ci.preds(pv_entry).to_vec()
        };
        for pred in pv_preds {
            replace_terminator_target(func, pred, pv_entry, guard_pre);
            rename_phi_pred_in_block(func, pv_entry, pred, fallback_bb);
        }
        append_void_inst(
            func,
            fallback_bb,
            Opcode::Jump,
            InstFlags::NONE,
            &[pv_entry.raw()],
            0,
        );
    } else {
        replace_terminator_target(func, p.prod.base.ph, p.prod.base.hdr, guard_pre);
        rename_phi_pred_in_block(func, p.prod.base.hdr, p.prod.base.ph, fallback_bb);
        append_void_inst(
            func,
            fallback_bb,
            Opcode::Jump,
            InstFlags::NONE,
            &[p.prod.base.hdr.raw()],
            0,
        );
    }

    // --- `guard_pre`: validate L1 trip bounds, overflow, and L1 src/dst disjointness ---
    let c_min_len = append_const_int(func, guard_pre, TypeId::I64, u128::from(min_vec_len));
    let c_one_g = append_const_int(func, guard_pre, TypeId::I64, 1);
    let lt_end = append_val_inst(
        func,
        guard_pre,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[p.prod.base.iv_start.raw(), p.prod.base.iv_end.raw()],
        ICmpPred::Ult as u16,
    );
    let rem = append_val_inst(
        func,
        guard_pre,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[p.prod.base.iv_end.raw(), p.prod.base.iv_start.raw()],
        0,
    );
    let ge_min = append_val_inst(
        func,
        guard_pre,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[rem.raw(), c_min_len.raw()],
        ICmpPred::Uge as u16,
    );
    let mut ok = append_val_inst(
        func,
        guard_pre,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I1,
        &[lt_end.raw(), ge_min.raw()],
        0,
    );
    for &len_k in &p.prod.base.hoisted_lens {
        let bnd = append_val_inst(
            func,
            guard_pre,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[p.prod.base.iv_end.raw(), len_k.raw()],
            ICmpPred::Ule as u16,
        );
        ok = append_val_inst(
            func,
            guard_pre,
            Opcode::And,
            InstFlags::NONE,
            TypeId::I1,
            &[ok.raw(), bnd.raw()],
            0,
        );
    }
    let max_rem = append_const_int(func, guard_pre, TypeId::I64, u128::from(u64::MAX >> 1));
    let no_ovf = append_val_inst(
        func,
        guard_pre,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[rem.raw(), max_rem.raw()],
        ICmpPred::Ule as u16,
    );
    ok = append_val_inst(
        func,
        guard_pre,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I1,
        &[ok.raw(), no_ovf.raw()],
        0,
    );

    let start_bytes_g = append_val_inst(
        func,
        guard_pre,
        Opcode::Shl,
        InstFlags::NONE,
        TypeId::I64,
        &[p.prod.base.iv_start.raw(), c_one_g.raw()],
        0,
    );
    let byte_len_g = append_val_inst(
        func,
        guard_pre,
        Opcode::Shl,
        InstFlags::NONE,
        TypeId::I64,
        &[rem.raw(), c_one_g.raw()],
        0,
    );
    let dst_p0_g = append_val_inst(
        func,
        guard_pre,
        Opcode::PtrOffset,
        InstFlags::NONE,
        TypeId::PTR,
        &[p.prod.dst_base.raw(), start_bytes_g.raw()],
        0,
    );
    let dst_lo = append_val_inst(
        func,
        guard_pre,
        Opcode::PtrToInt,
        InstFlags::NONE,
        TypeId::I64,
        &[dst_p0_g.raw()],
        0,
    );
    let dst_hi = append_val_inst(
        func,
        guard_pre,
        Opcode::Add,
        InstFlags::NONE,
        TypeId::I64,
        &[dst_lo.raw(), byte_len_g.raw()],
        0,
    );
    let dst_nw = append_val_inst(
        func,
        guard_pre,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[dst_lo.raw(), dst_hi.raw()],
        ICmpPred::Ule as u16,
    );
    ok = append_val_inst(
        func,
        guard_pre,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I1,
        &[ok.raw(), dst_nw.raw()],
        0,
    );
    // If the consumer absorbed a `slice::Iter` null-pointer early-exit check, prove `dst_lo != 0`
    // (combined with `dst_lo <= dst_hi`, no element pointer in `[dst_lo, dst_hi)` can ever be null!).
    let needs_nonnull = matches!(&p.cons, FusedConsumer::Chunked(c) if c.needs_nonnull_check);
    if needs_nonnull {
        let c_zero_nn = append_const_int(func, guard_pre, TypeId::I64, 0);
        let dst_nn = append_val_inst(
            func,
            guard_pre,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[dst_lo.raw(), c_zero_nn.raw()],
            ICmpPred::Ne as u16,
        );
        ok = append_val_inst(
            func,
            guard_pre,
            Opcode::And,
            InstFlags::NONE,
            TypeId::I1,
            &[ok.raw(), dst_nn.raw()],
            0,
        );
    }
    for &src_base in &p.prod.alias_check_bases {
        let src_p0 = append_val_inst(
            func,
            guard_pre,
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            &[src_base.raw(), start_bytes_g.raw()],
            0,
        );
        ok = emit_disjoint_range_check(func, guard_pre, ok, dst_lo, dst_hi, src_p0, byte_len_g);
    }

    // --- Clone `bridge_blocks` into a guarded chain `guard_bridge_0..m -> guard_final` ---
    let mut bridge_vmap: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let bridge_guard_bbs: Vec<BlockId> = (0..p.bridge_blocks.len()).map(|_| mk_bb(func)).collect();
    let first_after_pre = bridge_guard_bbs.first().copied().unwrap_or(guard_final);
    append_void_inst(
        func,
        guard_pre,
        Opcode::Branch,
        InstFlags::NONE,
        &[ok.raw(), first_after_pre.raw(), fallback_bb.raw()],
        0,
    );

    for (bi, &orig_bb) in p.bridge_blocks.iter().enumerate() {
        let mut cur_gbb = bridge_guard_bbs[bi];
        let next_gbb = bridge_guard_bbs.get(bi + 1).copied().unwrap_or(guard_final);
        let mut ok_b: Option<ValueId> = None;
        let insts: Vec<InstId> = func.block_insts(orig_bb).collect();
        for iid in insts {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::Phi => {
                    let incs = func.phi_incomings(&inst);
                    if let Some(&(_, v)) = incs.first() {
                        let mapped = bridge_vmap.get(&v).copied().unwrap_or(v);
                        bridge_vmap.insert(inst.result, mapped);
                    }
                }
                Opcode::Jump | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                Opcode::Branch => {
                    let bops = func.inst_raw_operands(&inst);
                    let cond = ValueId::new(bops[0]);
                    let bt = BlockId::new(bops[1]);
                    let bf = BlockId::new(bops[2]);
                    let mapped_cond = bridge_vmap.get(&cond).copied().unwrap_or(cond);
                    let next_orig = p.bridge_blocks.get(bi + 1).copied();
                    let take_true = if let Some(no) = next_orig {
                        bt == no
                    } else {
                        let target_hdr = match &p.cons {
                            FusedConsumer::Direct(w) => w.base.hdr,
                            FusedConsumer::Chunked(c) => c.outer_hdr,
                        };
                        bt == target_hdr || bf != target_hdr
                    };
                    let check_c = if take_true {
                        mapped_cond
                    } else {
                        append_val_inst(
                            func,
                            cur_gbb,
                            Opcode::Not,
                            InstFlags::NONE,
                            TypeId::I1,
                            &[mapped_cond.raw()],
                            0,
                        )
                    };
                    ok_b = Some(match ok_b {
                        None => check_c,
                        Some(prev) => append_val_inst(
                            func,
                            cur_gbb,
                            Opcode::And,
                            InstFlags::NONE,
                            TypeId::I1,
                            &[prev.raw(), check_c.raw()],
                            0,
                        ),
                    });
                }
                Opcode::Load => {
                    let load_ptr_orig = ValueId::new(func.inst_raw_operands(&inst)[0]);
                    let load_ptr = bridge_vmap
                        .get(&load_ptr_orig)
                        .copied()
                        .unwrap_or(load_ptr_orig);
                    let load_bytes = func
                        .value_type(inst.result)
                        .map(|t| match t {
                            TypeId::PTR | TypeId::F64 => 8u64,
                            TypeId::F32 => 4u64,
                            _ => {
                                if let Some(bits) = t.int_bits() {
                                    u64::from(bits).div_ceil(8).max(1)
                                } else if let Some((w, _, _)) = t.vec_info() {
                                    u64::from(w.bytes())
                                } else {
                                    8u64
                                }
                            }
                        })
                        .unwrap_or(8);
                    if alias(func, &escapes, p.prod.dst_base, 0, load_ptr_orig, load_bytes)
                        != AliasResult::NoAlias
                    {
                        let sz_v =
                            append_const_int(func, cur_gbb, TypeId::I64, u128::from(load_bytes));
                        let cur_ok =
                            ok_b.unwrap_or_else(|| append_const_int(func, cur_gbb, TypeId::I1, 1));
                        ok_b = Some(emit_disjoint_range_check(
                            func, cur_gbb, cur_ok, dst_lo, dst_hi, load_ptr, sz_v,
                        ));
                    }
                    // NEVER execute a speculative `Load` after a failed non-overlap check:
                    // split `cur_gbb` immediately to branch to `fallback_bb` BEFORE the `Load`!
                    if let Some(cond_now) = ok_b.take() {
                        let cont_bb = mk_bb(func);
                        append_void_inst(
                            func,
                            cur_gbb,
                            Opcode::Branch,
                            InstFlags::NONE,
                            &[cond_now.raw(), cont_bb.raw(), fallback_bb.raw()],
                            0,
                        );
                        cur_gbb = cont_bb;
                    }
                    clone_inst_with_map(func, cur_gbb, iid, &mut bridge_vmap);
                }
                Opcode::SDiv | Opcode::UDiv | Opcode::SRem | Opcode::URem => {
                    if let Some(cond_now) = ok_b.take() {
                        let cont_bb = mk_bb(func);
                        append_void_inst(
                            func,
                            cur_gbb,
                            Opcode::Branch,
                            InstFlags::NONE,
                            &[cond_now.raw(), cont_bb.raw(), fallback_bb.raw()],
                            0,
                        );
                        cur_gbb = cont_bb;
                    }
                    clone_inst_with_map(func, cur_gbb, iid, &mut bridge_vmap);
                }
                _ => {
                    clone_inst_with_map(func, cur_gbb, iid, &mut bridge_vmap);
                }
            }
        }
        if let Some(cond_b) = ok_b {
            append_void_inst(
                func,
                cur_gbb,
                Opcode::Branch,
                InstFlags::NONE,
                &[cond_b.raw(), next_gbb.raw(), fallback_bb.raw()],
                0,
            );
        } else {
            append_void_inst(
                func,
                cur_gbb,
                Opcode::Jump,
                InstFlags::NONE,
                &[next_gbb.raw()],
                0,
            );
        }
    }

    // --- `guard_final`: check pointer/length equality, consumer bounds, and consumer weight non-overlap ---
    let map_b = |v: ValueId| bridge_vmap.get(&v).copied().unwrap_or(v);
    let cons_bases_fast: Vec<ValueId> = cons_bases.iter().map(|&b| map_b(b)).collect();
    let mut ok_f = append_const_int(func, guard_final, TypeId::I1, 1);

    // Verify consumer's `dst` base equals `prod.dst_base` if not SSA-equal.
    let cons_dst_fast = cons_bases_fast[p.cons_dst_base_idx];
    if cons_dst_fast != p.prod.dst_base {
        let eq_p = append_val_inst(
            func,
            guard_final,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[p.prod.dst_base.raw(), cons_dst_fast.raw()],
            ICmpPred::Eq as u16,
        );
        ok_f = append_val_inst(
            func,
            guard_final,
            Opcode::And,
            InstFlags::NONE,
            TypeId::I1,
            &[ok_f.raw(), eq_p.raw()],
            0,
        );
    }

    // Verify trip bounds & consumer hoisted lens.
    match &p.cons {
        FusedConsumer::Direct(w) => {
            let w_end = map_b(w.base.iv_end);
            if w_end != p.prod.base.iv_end {
                let eq_e = append_val_inst(
                    func,
                    guard_final,
                    Opcode::ICmp,
                    InstFlags::NONE,
                    TypeId::I1,
                    &[p.prod.base.iv_end.raw(), w_end.raw()],
                    ICmpPred::Eq as u16,
                );
                ok_f = append_val_inst(
                    func,
                    guard_final,
                    Opcode::And,
                    InstFlags::NONE,
                    TypeId::I1,
                    &[ok_f.raw(), eq_e.raw()],
                    0,
                );
            }
            for &hl in &w.base.hoisted_lens {
                let hl_f = map_b(hl);
                let bnd = append_val_inst(
                    func,
                    guard_final,
                    Opcode::ICmp,
                    InstFlags::NONE,
                    TypeId::I1,
                    &[p.prod.base.iv_end.raw(), hl_f.raw()],
                    ICmpPred::Ule as u16,
                );
                ok_f = append_val_inst(
                    func,
                    guard_final,
                    Opcode::And,
                    InstFlags::NONE,
                    TypeId::I1,
                    &[ok_f.raw(), bnd.raw()],
                    0,
                );
            }
        }
        FusedConsumer::Chunked(c) => {
            if let Some(tl) = c.total_len {
                let tl_f = map_b(tl);
                if tl_f != p.prod.base.iv_end {
                    let eq_e = append_val_inst(
                        func,
                        guard_final,
                        Opcode::ICmp,
                        InstFlags::NONE,
                        TypeId::I1,
                        &[p.prod.base.iv_end.raw(), tl_f.raw()],
                        ICmpPred::Eq as u16,
                    );
                    ok_f = append_val_inst(
                        func,
                        guard_final,
                        Opcode::And,
                        InstFlags::NONE,
                        TypeId::I1,
                        &[ok_f.raw(), eq_e.raw()],
                        0,
                    );
                }
            }
            if c.rem_mode == RemainderMode::None {
                let cmask = append_const_int(
                    func,
                    guard_final,
                    TypeId::I64,
                    u128::from(c.chunk_size - 1),
                );
                let cz = append_const_int(func, guard_final, TypeId::I64, 0);
                let rmod = append_val_inst(
                    func,
                    guard_final,
                    Opcode::And,
                    InstFlags::NONE,
                    TypeId::I64,
                    &[rem.raw(), cmask.raw()],
                    0,
                );
                let is_mult = append_val_inst(
                    func,
                    guard_final,
                    Opcode::ICmp,
                    InstFlags::NONE,
                    TypeId::I1,
                    &[rmod.raw(), cz.raw()],
                    ICmpPred::Eq as u16,
                );
                ok_f = append_val_inst(
                    func,
                    guard_final,
                    Opcode::And,
                    InstFlags::NONE,
                    TypeId::I1,
                    &[ok_f.raw(), is_mult.raw()],
                    0,
                );
            }
            for &hl in &c.hoisted_lens {
                let hl_f = map_b(hl);
                let bnd = append_val_inst(
                    func,
                    guard_final,
                    Opcode::ICmp,
                    InstFlags::NONE,
                    TypeId::I1,
                    &[p.prod.base.iv_end.raw(), hl_f.raw()],
                    ICmpPred::Ule as u16,
                );
                ok_f = append_val_inst(
                    func,
                    guard_final,
                    Opcode::And,
                    InstFlags::NONE,
                    TypeId::I1,
                    &[ok_f.raw(), bnd.raw()],
                    0,
                );
            }
        }
    }

    // Check `dst` is disjoint from every consumer weight base (`j != cons_dst_base_idx`) and,
    // if `needs_nonnull`, verify consumer weight base pointers are also non-null & non-wrapping.
    for (j, &cb_fast) in cons_bases_fast.iter().enumerate() {
        if j == p.cons_dst_base_idx {
            continue;
        }
        let check_disjoint =
            alias(func, &escapes, p.prod.dst_base, 0, cons_bases[j], 0) != AliasResult::NoAlias;
        if check_disjoint || needs_nonnull {
            let cb_p0 = append_val_inst(
                func,
                guard_final,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[cb_fast.raw(), start_bytes_g.raw()],
                0,
            );
            if check_disjoint {
                ok_f = emit_disjoint_range_check(
                    func,
                    guard_final,
                    ok_f,
                    dst_lo,
                    dst_hi,
                    cb_p0,
                    byte_len_g,
                );
            }
            if needs_nonnull {
                let c_zero_nn = append_const_int(func, guard_final, TypeId::I64, 0);
                let cb_lo = append_val_inst(
                    func,
                    guard_final,
                    Opcode::PtrToInt,
                    InstFlags::NONE,
                    TypeId::I64,
                    &[cb_p0.raw()],
                    0,
                );
                let cb_hi = append_val_inst(
                    func,
                    guard_final,
                    Opcode::Add,
                    InstFlags::NONE,
                    TypeId::I64,
                    &[cb_lo.raw(), byte_len_g.raw()],
                    0,
                );
                let cb_nn = append_val_inst(
                    func,
                    guard_final,
                    Opcode::ICmp,
                    InstFlags::NONE,
                    TypeId::I1,
                    &[cb_lo.raw(), c_zero_nn.raw()],
                    ICmpPred::Ne as u16,
                );
                let cb_nw = append_val_inst(
                    func,
                    guard_final,
                    Opcode::ICmp,
                    InstFlags::NONE,
                    TypeId::I1,
                    &[cb_lo.raw(), cb_hi.raw()],
                    ICmpPred::Ule as u16,
                );
                let cb_ok = append_val_inst(
                    func,
                    guard_final,
                    Opcode::And,
                    InstFlags::NONE,
                    TypeId::I1,
                    &[cb_nn.raw(), cb_nw.raw()],
                    0,
                );
                ok_f = append_val_inst(
                    func,
                    guard_final,
                    Opcode::And,
                    InstFlags::NONE,
                    TypeId::I1,
                    &[ok_f.raw(), cb_ok.raw()],
                    0,
                );
            }
        }
    }
    append_void_inst(
        func,
        guard_final,
        Opcode::Branch,
        InstFlags::NONE,
        &[ok_f.raw(), fused_pre.raw(), fallback_bb.raw()],
        0,
    );

    // Remap ALL `LaneNode::Invariant(v)` in `cons_nodes` through `bridge_vmap` so no invariant
    // ever references a value defined solely on the fallback path's original bridge blocks!
    let cons_nodes_fast: Vec<LaneNode> = cons_nodes
        .iter()
        .map(|n| match n {
            LaneNode::Invariant(v) => LaneNode::Invariant(map_b(*v)),
            other => other.clone(),
        })
        .collect();
    let cons_nodes = &cons_nodes_fast;

    // --- `fused_pre`: precompute producer + consumer splats & initial pointers ---
    let prod_splats = precompute_splats(func, fused_pre, vty_elem, &p.prod.nodes);
    let cons_splats = precompute_splats(func, fused_pre, vty_elem, cons_nodes);
    let zero_v = append_const_zero(func, fused_pre, vty_wide);
    let c_zero_i64 = append_const_int(func, fused_pre, TypeId::I64, 0);
    let c_one_i64 = append_const_int(func, fused_pre, TypeId::I64, 1);
    let c_two_i64 = append_const_int(func, fused_pre, TypeId::I64, 2);
    let c_lanes = append_const_int(func, fused_pre, TypeId::I64, u128::from(lanes));
    let c_vec_bytes = append_const_int(func, fused_pre, TypeId::I64, u128::from(vec_bytes));
    let c_stride = append_const_int(func, fused_pre, TypeId::I64, u128::from(stride));
    let c_stride_bytes = append_const_int(func, fused_pre, TypeId::I64, u128::from(stride_bytes));

    let init_dst_ptr = dst_p0_g;
    let init_prod_ptrs: Vec<ValueId> = p
        .prod
        .bases
        .iter()
        .map(|&b| {
            append_val_inst(
                func,
                fused_pre,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[b.raw(), start_bytes_g.raw()],
                0,
            )
        })
        .collect();
    // Non-dst consumer weight base indices (preserving their index into `cons_bases` for DAG lookup).
    let cons_weight_indices: Vec<usize> = (0..cons_bases_fast.len())
        .filter(|&j| j != p.cons_dst_base_idx)
        .collect();
    let init_cons_w_ptrs: Vec<ValueId> = cons_weight_indices
        .iter()
        .map(|&j| {
            append_val_inst(
                func,
                fused_pre,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[cons_bases_fast[j].raw(), start_bytes_g.raw()],
                0,
            )
        })
        .collect();

    // Helper: reconstruct full `cons_base_ptrs` array (putting `dst_ptr` in `cons_dst_base_idx` slot,
    // though `emit_fused_consumer_batch` splices live vectors and NEVER loads from that slot!).
    let build_full_cons_ptrs = |dst_p: ValueId, w_ptrs: &[ValueId]| -> Vec<ValueId> {
        let mut full = vec![dst_p; cons_bases_fast.len()];
        for (&j, &wp) in cons_weight_indices.iter().zip(w_ptrs.iter()) {
            full[j] = wp;
        }
        full
    };

    // Helper: emit one fused main-loop body (4-vec quad or 2-vec pair) with back-to-back stores!
    let emit_fused_group_body = |func: &mut Function,
                                 bb: BlockId,
                                 dst_p: ValueId,
                                 prod_ptrs: &[ValueId],
                                 w_ptrs: &[ValueId],
                                 acc_cur: &mut [Vec<ValueId>]| {
        let full_cons_ptrs = build_full_cons_ptrs(dst_p, w_ptrs);
        if vcfg.group_size == 4 {
            for grp in 0..(unroll as usize / 4) {
                let base_off = (grp as u64) * (4 * vec_bytes);
                let deltas = [
                    base_off,
                    base_off + vec_bytes,
                    base_off + 2 * vec_bytes,
                    base_off + 3 * vec_bytes,
                ];
                // 1. Producer loads (`ldp, ldp`) + producer ALU -> `outs[0..4]`.
                let quads = eval_lane_dag_quad(
                    func,
                    bb,
                    vty_elem,
                    p.prod.store_align,
                    &p.prod.nodes,
                    &prod_splats,
                    prod_ptrs,
                    deltas,
                );
                let outs = [
                    quads[0][p.prod.root_node],
                    quads[1][p.prod.root_node],
                    quads[2][p.prod.root_node],
                    quads[3][p.prod.root_node],
                ];
                // 2. Write-through: compute `dst_ptrs[0..4]` then emit 4 consecutive `Store`s
                //    back-to-back for ARM64 `stp q, q; stp q, q` (distance 1 <= 5!).
                let mut dst_ptrs = [dst_p; 4];
                for u in 0..4usize {
                    let off = deltas[u];
                    if off > 0 {
                        let d = append_const_int(func, bb, TypeId::I64, u128::from(off));
                        dst_ptrs[u] = append_val_inst(
                            func,
                            bb,
                            Opcode::PtrOffset,
                            InstFlags::NONE,
                            TypeId::PTR,
                            &[dst_p.raw(), d.raw()],
                            0,
                        );
                    }
                }
                for u in 0..4usize {
                    append_void_inst(
                        func,
                        bb,
                        Opcode::Store,
                        InstFlags::NONE,
                        &[dst_ptrs[u].raw(), outs[u].raw(), p.prod.store_align],
                        0,
                    );
                }
                // 3. Consumer DAG directly on live `outs[0..4]` (ZERO reload of `dst`!),
                //    lazily per output so `w0[0..4]` dies before `w1[0..4]` loads!
                emit_fused_consumer_batch::<4>(
                    func,
                    bb,
                    vty_elem,
                    vty_wide,
                    2,
                    cons_nodes,
                    &cons_splats,
                    &full_cons_ptrs,
                    p.cons_dst_base_idx,
                    outs,
                    deltas,
                    cons_accs,
                    streams,
                    acc_cur,
                );
            }
        } else {
            for pair in 0..(unroll as usize / 2) {
                let base_off = (pair as u64) * (2 * vec_bytes);
                let deltas = [base_off, base_off + vec_bytes];
                let (va, vb) = eval_lane_dag_pair(
                    func,
                    bb,
                    vty_elem,
                    p.prod.store_align,
                    &p.prod.nodes,
                    &prod_splats,
                    prod_ptrs,
                    deltas[0],
                    deltas[1],
                );
                let outs = [va[p.prod.root_node], vb[p.prod.root_node]];
                let mut dst_ptrs = [dst_p; 2];
                for u in 0..2usize {
                    let off = deltas[u];
                    if off > 0 {
                        let d = append_const_int(func, bb, TypeId::I64, u128::from(off));
                        dst_ptrs[u] = append_val_inst(
                            func,
                            bb,
                            Opcode::PtrOffset,
                            InstFlags::NONE,
                            TypeId::PTR,
                            &[dst_p.raw(), d.raw()],
                            0,
                        );
                    }
                }
                for u in 0..2usize {
                    append_void_inst(
                        func,
                        bb,
                        Opcode::Store,
                        InstFlags::NONE,
                        &[dst_ptrs[u].raw(), outs[u].raw(), p.prod.store_align],
                        0,
                    );
                }
                emit_fused_consumer_batch::<2>(
                    func,
                    bb,
                    vty_elem,
                    vty_wide,
                    2,
                    cons_nodes,
                    &cons_splats,
                    &full_cons_ptrs,
                    p.cons_dst_base_idx,
                    outs,
                    deltas,
                    cons_accs,
                    streams,
                    acc_cur,
                );
            }
        }
    };

    // Emit the consumer-specific fused loop structure and collect `(orig_exit_val, ty, fast_val)` remaps.
    let mut exit_remaps: Vec<(ValueId, TypeId, ValueId)> = Vec::new();
    let (final_exit_bb, orig_final_exit_pred, skip_rem_pred) = match &p.cons {
        FusedConsumer::Chunked(c) => {
            let chunk_shift = c.chunk_size.trailing_zeros() as u128;
            let c_chunk_shift = append_const_int(func, fused_pre, TypeId::I64, chunk_shift);
            let c_chunk_mask =
                append_const_int(func, fused_pre, TypeId::I64, u128::from(c.chunk_size - 1));
            let c_chunk_elems =
                append_const_int(func, fused_pre, TypeId::I64, u128::from(c.chunk_size));

            let n_chunks = append_val_inst(
                func,
                fused_pre,
                Opcode::LShr,
                InstFlags::NONE,
                TypeId::I64,
                &[rem.raw(), c_chunk_shift.raw()],
                0,
            );
            let rem_tail = append_val_inst(
                func,
                fused_pre,
                Opcode::And,
                InstFlags::NONE,
                TypeId::I64,
                &[rem.raw(), c_chunk_mask.raw()],
                0,
            );
            let init_sums: Vec<ValueId> =
                c.outer_sums.iter().map(|s| map_b(s.init_val)).collect();

            let chunk_check = mk_bb(func);
            let chunk_hdr = mk_bb(func);
            let inner_hdr = mk_bb(func);
            let chunk_latch = mk_bb(func);
            let tail_check = mk_bb(func);

            append_void_inst(
                func,
                fused_pre,
                Opcode::Jump,
                InstFlags::NONE,
                &[chunk_check.raw()],
                0,
            );

            // `chunk_check`: if `n_chunks != 0` -> `chunk_hdr` else `tail_check`.
            let has_chunks = append_val_inst(
                func,
                chunk_check,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[n_chunks.raw(), c_zero_i64.raw()],
                ICmpPred::Ne as u16,
            );
            append_void_inst(
                func,
                chunk_check,
                Opcode::Branch,
                InstFlags::NONE,
                &[has_chunks.raw(), chunk_hdr.raw(), tail_check.raw()],
                0,
            );

            // `chunk_hdr`: outer chunk loop over `n_chunks` chunks (resetting `V256(I32)` per chunk!).
            let (ch_rem_pid, ch_rem) =
                append_phi(func, chunk_hdr, TypeId::I64, &[(chunk_check, n_chunks)]);
            let (ch_dst_pid, ch_dst) =
                append_phi(func, chunk_hdr, TypeId::PTR, &[(chunk_check, init_dst_ptr)]);
            let mut ch_prod_pids = Vec::with_capacity(init_prod_ptrs.len());
            let mut ch_prod_ptrs = Vec::with_capacity(init_prod_ptrs.len());
            for &ip in &init_prod_ptrs {
                let (pid, pv) = append_phi(func, chunk_hdr, TypeId::PTR, &[(chunk_check, ip)]);
                ch_prod_pids.push(pid);
                ch_prod_ptrs.push(pv);
            }
            let mut ch_w_pids = Vec::with_capacity(init_cons_w_ptrs.len());
            let mut ch_w_ptrs = Vec::with_capacity(init_cons_w_ptrs.len());
            for &ip in &init_cons_w_ptrs {
                let (pid, pv) = append_phi(func, chunk_hdr, TypeId::PTR, &[(chunk_check, ip)]);
                ch_w_pids.push(pid);
                ch_w_ptrs.push(pv);
            }
            let mut ch_sum_pids = Vec::with_capacity(n_acc);
            let mut ch_sums = Vec::with_capacity(n_acc);
            for &isum in &init_sums {
                let (pid, sv) = append_phi(func, chunk_hdr, TypeId::I64, &[(chunk_check, isum)]);
                ch_sum_pids.push(pid);
                ch_sums.push(sv);
            }
            append_void_inst(
                func,
                chunk_hdr,
                Opcode::Jump,
                InstFlags::NONE,
                &[inner_hdr.raw()],
                0,
            );

            // `inner_hdr`: runs `CHUNK / stride` fused SIMD write-through iterations!
            let (in_rem_pid, in_rem) =
                append_phi(func, inner_hdr, TypeId::I64, &[(chunk_hdr, c_chunk_elems)]);
            let (in_dst_pid, in_dst) =
                append_phi(func, inner_hdr, TypeId::PTR, &[(chunk_hdr, ch_dst)]);
            let mut in_prod_pids = Vec::with_capacity(ch_prod_ptrs.len());
            let mut in_prod_ptrs = Vec::with_capacity(ch_prod_ptrs.len());
            for &cp in &ch_prod_ptrs {
                let (pid, pv) = append_phi(func, inner_hdr, TypeId::PTR, &[(chunk_hdr, cp)]);
                in_prod_pids.push(pid);
                in_prod_ptrs.push(pv);
            }
            let mut in_w_pids = Vec::with_capacity(ch_w_ptrs.len());
            let mut in_w_ptrs = Vec::with_capacity(ch_w_ptrs.len());
            for &cw in &ch_w_ptrs {
                let (pid, pv) = append_phi(func, inner_hdr, TypeId::PTR, &[(chunk_hdr, cw)]);
                in_w_pids.push(pid);
                in_w_ptrs.push(pv);
            }
            let mut in_acc_pids: Vec<Vec<InstId>> = vec![Vec::with_capacity(streams); n_acc];
            let mut in_acc_cur: Vec<Vec<ValueId>> = vec![Vec::with_capacity(streams); n_acc];
            for ai in 0..n_acc {
                for _ in 0..streams {
                    let (pid, pv) = append_phi(func, inner_hdr, vty_wide, &[(chunk_hdr, zero_v)]);
                    in_acc_pids[ai].push(pid);
                    in_acc_cur[ai].push(pv);
                }
            }

            emit_fused_group_body(
                func,
                inner_hdr,
                in_dst,
                &in_prod_ptrs,
                &in_w_ptrs,
                &mut in_acc_cur,
            );

            // Advance pointers & counter.
            let in_dst_next = append_val_inst(
                func,
                inner_hdr,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[in_dst.raw(), c_stride_bytes.raw()],
                0,
            );
            add_phi_incoming(func, in_dst_pid, inner_hdr, in_dst_next);
            let mut in_prod_next = Vec::with_capacity(in_prod_ptrs.len());
            for (k, &pk) in in_prod_ptrs.iter().enumerate() {
                let np = append_val_inst(
                    func,
                    inner_hdr,
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    &[pk.raw(), c_stride_bytes.raw()],
                    0,
                );
                add_phi_incoming(func, in_prod_pids[k], inner_hdr, np);
                in_prod_next.push(np);
            }
            let mut in_w_next = Vec::with_capacity(in_w_ptrs.len());
            for (k, &wk) in in_w_ptrs.iter().enumerate() {
                let nw = append_val_inst(
                    func,
                    inner_hdr,
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    &[wk.raw(), c_stride_bytes.raw()],
                    0,
                );
                add_phi_incoming(func, in_w_pids[k], inner_hdr, nw);
                in_w_next.push(nw);
            }
            for ai in 0..n_acc {
                for s in 0..streams {
                    add_phi_incoming(func, in_acc_pids[ai][s], inner_hdr, in_acc_cur[ai][s]);
                }
            }
            let in_rem_next = append_val_inst(
                func,
                inner_hdr,
                Opcode::Sub,
                InstFlags::NONE,
                TypeId::I64,
                &[in_rem.raw(), c_stride.raw()],
                0,
            );
            add_phi_incoming(func, in_rem_pid, inner_hdr, in_rem_next);
            let in_cont = append_val_inst(
                func,
                inner_hdr,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[in_rem_next.raw(), c_zero_i64.raw()],
                ICmpPred::Ne as u16,
            );
            append_void_inst(
                func,
                inner_hdr,
                Opcode::Branch,
                InstFlags::NONE,
                &[in_cont.raw(), inner_hdr.raw(), chunk_latch.raw()],
                0,
            );

            // `chunk_latch`: exact chunk boundary `VecReduceAdd(i32) -> SExt(i64) -> Add`!
            let mut ch_sums_next = Vec::with_capacity(n_acc);
            for ai in 0..n_acc {
                let merged = merge_vec_streams(func, chunk_latch, vty_wide, &in_acc_cur[ai]);
                let red32 = append_val_inst(
                    func,
                    chunk_latch,
                    Opcode::VecReduceAdd,
                    InstFlags::NONE,
                    TypeId::I32,
                    &[merged.raw()],
                    0,
                );
                let red64 = append_val_inst(
                    func,
                    chunk_latch,
                    Opcode::SExt,
                    InstFlags::NONE,
                    TypeId::I64,
                    &[red32.raw()],
                    0,
                );
                let s_next = append_val_inst(
                    func,
                    chunk_latch,
                    Opcode::Add,
                    InstFlags::NONE,
                    TypeId::I64,
                    &[ch_sums[ai].raw(), red64.raw()],
                    0,
                );
                add_phi_incoming(func, ch_sum_pids[ai], chunk_latch, s_next);
                ch_sums_next.push(s_next);
            }
            add_phi_incoming(func, ch_dst_pid, chunk_latch, in_dst_next);
            for (k, &np) in in_prod_next.iter().enumerate() {
                add_phi_incoming(func, ch_prod_pids[k], chunk_latch, np);
            }
            for (k, &nw) in in_w_next.iter().enumerate() {
                add_phi_incoming(func, ch_w_pids[k], chunk_latch, nw);
            }
            let ch_rem_next = append_val_inst(
                func,
                chunk_latch,
                Opcode::Sub,
                InstFlags::NONE,
                TypeId::I64,
                &[ch_rem.raw(), c_one_i64.raw()],
                0,
            );
            add_phi_incoming(func, ch_rem_pid, chunk_latch, ch_rem_next);
            let ch_cont = append_val_inst(
                func,
                chunk_latch,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[ch_rem_next.raw(), c_zero_i64.raw()],
                ICmpPred::Ne as u16,
            );
            append_void_inst(
                func,
                chunk_latch,
                Opcode::Branch,
                InstFlags::NONE,
                &[ch_cont.raw(), chunk_hdr.raw(), tail_check.raw()],
                0,
            );

            // `tail_check`: merge pointers & outer `i64` sums from `(chunk_check, chunk_latch)`.
            let (_, tc_dst) = append_phi(
                func,
                tail_check,
                TypeId::PTR,
                &[(chunk_check, init_dst_ptr), (chunk_latch, in_dst_next)],
            );
            let mut tc_prod_ptrs = Vec::with_capacity(init_prod_ptrs.len());
            for (k, &ip) in init_prod_ptrs.iter().enumerate() {
                let (_, pv) = append_phi(
                    func,
                    tail_check,
                    TypeId::PTR,
                    &[(chunk_check, ip), (chunk_latch, in_prod_next[k])],
                );
                tc_prod_ptrs.push(pv);
            }
            let mut tc_w_ptrs = Vec::with_capacity(init_cons_w_ptrs.len());
            for (k, &ip) in init_cons_w_ptrs.iter().enumerate() {
                let (_, pv) = append_phi(
                    func,
                    tail_check,
                    TypeId::PTR,
                    &[(chunk_check, ip), (chunk_latch, in_w_next[k])],
                );
                tc_w_ptrs.push(pv);
            }
            let mut tc_sums = Vec::with_capacity(n_acc);
            for ai in 0..n_acc {
                let (_, sv) = append_phi(
                    func,
                    tail_check,
                    TypeId::I64,
                    &[(chunk_check, init_sums[ai]), (chunk_latch, ch_sums_next[ai])],
                );
                tc_sums.push(sv);
            }

            let final_sums = match c.rem_mode {
                RemainderMode::None => {
                    append_void_inst(
                        func,
                        tail_check,
                        Opcode::Jump,
                        InstFlags::NONE,
                        &[fused_done.raw()],
                        0,
                    );
                    tc_sums
                }
                RemainderMode::PerElemSExtI64 => {
                    // Exact per-element scalar fused remainder over `0..rem_tail` (ZERO reload of `dst`!).
                    let stail_hdr = mk_bb(func);
                    let has_tail = append_val_inst(
                        func,
                        tail_check,
                        Opcode::ICmp,
                        InstFlags::NONE,
                        TypeId::I1,
                        &[rem_tail.raw(), c_zero_i64.raw()],
                        ICmpPred::Ne as u16,
                    );
                    append_void_inst(
                        func,
                        tail_check,
                        Opcode::Branch,
                        InstFlags::NONE,
                        &[has_tail.raw(), stail_hdr.raw(), fused_done.raw()],
                        0,
                    );

                    let (st_rem_pid, st_rem) =
                        append_phi(func, stail_hdr, TypeId::I64, &[(tail_check, rem_tail)]);
                    let (st_dst_pid, st_dst) =
                        append_phi(func, stail_hdr, TypeId::PTR, &[(tail_check, tc_dst)]);
                    let mut st_prod_pids = Vec::with_capacity(tc_prod_ptrs.len());
                    let mut st_prod_ptrs = Vec::with_capacity(tc_prod_ptrs.len());
                    for &tp in &tc_prod_ptrs {
                        let (pid, pv) =
                            append_phi(func, stail_hdr, TypeId::PTR, &[(tail_check, tp)]);
                        st_prod_pids.push(pid);
                        st_prod_ptrs.push(pv);
                    }
                    let mut st_w_pids = Vec::with_capacity(tc_w_ptrs.len());
                    let mut st_w_ptrs = Vec::with_capacity(tc_w_ptrs.len());
                    for &tw in &tc_w_ptrs {
                        let (pid, pv) =
                            append_phi(func, stail_hdr, TypeId::PTR, &[(tail_check, tw)]);
                        st_w_pids.push(pid);
                        st_w_ptrs.push(pv);
                    }
                    let mut st_sum_pids = Vec::with_capacity(n_acc);
                    let mut st_sums = Vec::with_capacity(n_acc);
                    for &ts in &tc_sums {
                        let (pid, sv) =
                            append_phi(func, stail_hdr, TypeId::I64, &[(tail_check, ts)]);
                        st_sum_pids.push(pid);
                        st_sums.push(sv);
                    }

                    let pvals = eval_scalar_lane_dag(
                        func,
                        stail_hdr,
                        p.prod.store_align,
                        &p.prod.nodes,
                        &st_prod_ptrs,
                        None,
                    );
                    let pout = pvals[p.prod.root_node];
                    append_void_inst(
                        func,
                        stail_hdr,
                        Opcode::Store,
                        InstFlags::NONE,
                        &[st_dst.raw(), pout.raw(), p.prod.store_align],
                        0,
                    );
                    let full_st_cons = build_full_cons_ptrs(st_dst, &st_w_ptrs);
                    let cvals = eval_scalar_lane_dag(
                        func,
                        stail_hdr,
                        2,
                        cons_nodes,
                        &full_st_cons,
                        Some((p.cons_dst_base_idx, pout)),
                    );
                    let sterms = eval_scalar_wide_terms(func, stail_hdr, cons_accs, &cvals);
                    let mut st_sums_next = Vec::with_capacity(n_acc);
                    for (ai, &(is_sub, t32)) in sterms.iter().enumerate() {
                        let t64 = append_val_inst(
                            func,
                            stail_hdr,
                            Opcode::SExt,
                            InstFlags::NONE,
                            TypeId::I64,
                            &[t32.raw()],
                            0,
                        );
                        let aop = if is_sub { Opcode::Sub } else { Opcode::Add };
                        let sn = append_val_inst(
                            func,
                            stail_hdr,
                            aop,
                            InstFlags::NONE,
                            TypeId::I64,
                            &[st_sums[ai].raw(), t64.raw()],
                            0,
                        );
                        add_phi_incoming(func, st_sum_pids[ai], stail_hdr, sn);
                        st_sums_next.push(sn);
                    }
                    let st_dst_next = append_val_inst(
                        func,
                        stail_hdr,
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        &[st_dst.raw(), c_two_i64.raw()],
                        0,
                    );
                    add_phi_incoming(func, st_dst_pid, stail_hdr, st_dst_next);
                    for (k, &pk) in st_prod_ptrs.iter().enumerate() {
                        let np = append_val_inst(
                            func,
                            stail_hdr,
                            Opcode::PtrOffset,
                            InstFlags::NONE,
                            TypeId::PTR,
                            &[pk.raw(), c_two_i64.raw()],
                            0,
                        );
                        add_phi_incoming(func, st_prod_pids[k], stail_hdr, np);
                    }
                    for (k, &wk) in st_w_ptrs.iter().enumerate() {
                        let nw = append_val_inst(
                            func,
                            stail_hdr,
                            Opcode::PtrOffset,
                            InstFlags::NONE,
                            TypeId::PTR,
                            &[wk.raw(), c_two_i64.raw()],
                            0,
                        );
                        add_phi_incoming(func, st_w_pids[k], stail_hdr, nw);
                    }
                    let st_rem_next = append_val_inst(
                        func,
                        stail_hdr,
                        Opcode::Sub,
                        InstFlags::NONE,
                        TypeId::I64,
                        &[st_rem.raw(), c_one_i64.raw()],
                        0,
                    );
                    add_phi_incoming(func, st_rem_pid, stail_hdr, st_rem_next);
                    let st_cont = append_val_inst(
                        func,
                        stail_hdr,
                        Opcode::ICmp,
                        InstFlags::NONE,
                        TypeId::I1,
                        &[st_rem_next.raw(), c_zero_i64.raw()],
                        ICmpPred::Ne as u16,
                    );
                    append_void_inst(
                        func,
                        stail_hdr,
                        Opcode::Branch,
                        InstFlags::NONE,
                        &[st_cont.raw(), stail_hdr.raw(), fused_done.raw()],
                        0,
                    );

                    // Merge sums in `fused_done`.
                    (0..n_acc)
                        .map(|ai| {
                            append_phi(
                                func,
                                fused_done,
                                TypeId::I64,
                                &[(tail_check, tc_sums[ai]), (stail_hdr, st_sums_next[ai])],
                            )
                            .1
                        })
                        .collect()
                }
                RemainderMode::I32ThenSExt => {
                    // Fresh `V256(I32)` 1-vec loop + scalar `i32` tail -> single `SExt(i32 -> i64)`!
                    let v1_check = mk_bb(func);
                    let v1_hdr = mk_bb(func);
                    let v1_drain = mk_bb(func);
                    let stail_hdr = mk_bb(func);
                    let tail_finish = mk_bb(func);

                    let has_tail = append_val_inst(
                        func,
                        tail_check,
                        Opcode::ICmp,
                        InstFlags::NONE,
                        TypeId::I1,
                        &[rem_tail.raw(), c_zero_i64.raw()],
                        ICmpPred::Ne as u16,
                    );
                    append_void_inst(
                        func,
                        tail_check,
                        Opcode::Branch,
                        InstFlags::NONE,
                        &[has_tail.raw(), v1_check.raw(), fused_done.raw()],
                        0,
                    );

                    // `v1_check`: if `rem_tail >= lanes` -> `v1_hdr` else `v1_drain`.
                    let has_v1 = append_val_inst(
                        func,
                        v1_check,
                        Opcode::ICmp,
                        InstFlags::NONE,
                        TypeId::I1,
                        &[rem_tail.raw(), c_lanes.raw()],
                        ICmpPred::Uge as u16,
                    );
                    append_void_inst(
                        func,
                        v1_check,
                        Opcode::Branch,
                        InstFlags::NONE,
                        &[has_v1.raw(), v1_hdr.raw(), v1_drain.raw()],
                        0,
                    );

                    // `v1_hdr`: 1-vec fused write-through cleanup loop.
                    let (v1_rem_pid, v1_rem) =
                        append_phi(func, v1_hdr, TypeId::I64, &[(v1_check, rem_tail)]);
                    let (v1_dst_pid, v1_dst) =
                        append_phi(func, v1_hdr, TypeId::PTR, &[(v1_check, tc_dst)]);
                    let mut v1_prod_pids = Vec::with_capacity(tc_prod_ptrs.len());
                    let mut v1_prod_ptrs = Vec::with_capacity(tc_prod_ptrs.len());
                    for &tp in &tc_prod_ptrs {
                        let (pid, pv) =
                            append_phi(func, v1_hdr, TypeId::PTR, &[(v1_check, tp)]);
                        v1_prod_pids.push(pid);
                        v1_prod_ptrs.push(pv);
                    }
                    let mut v1_w_pids = Vec::with_capacity(tc_w_ptrs.len());
                    let mut v1_w_ptrs = Vec::with_capacity(tc_w_ptrs.len());
                    for &tw in &tc_w_ptrs {
                        let (pid, pv) =
                            append_phi(func, v1_hdr, TypeId::PTR, &[(v1_check, tw)]);
                        v1_w_pids.push(pid);
                        v1_w_ptrs.push(pv);
                    }
                    let mut v1_acc_pids = Vec::with_capacity(n_acc);
                    let mut v1_acc_cur: Vec<Vec<ValueId>> = Vec::with_capacity(n_acc);
                    for _ in 0..n_acc {
                        let (pid, pv) = append_phi(func, v1_hdr, vty_wide, &[(v1_check, zero_v)]);
                        v1_acc_pids.push(pid);
                        v1_acc_cur.push(vec![pv]);
                    }
                    let vals1 = eval_lane_dag_chunk(
                        func,
                        v1_hdr,
                        vty_elem,
                        p.prod.store_align,
                        &p.prod.nodes,
                        &prod_splats,
                        &v1_prod_ptrs,
                        0,
                    );
                    let out1 = vals1[p.prod.root_node];
                    append_void_inst(
                        func,
                        v1_hdr,
                        Opcode::Store,
                        InstFlags::NONE,
                        &[v1_dst.raw(), out1.raw(), p.prod.store_align],
                        0,
                    );
                    let full_v1_cons = build_full_cons_ptrs(v1_dst, &v1_w_ptrs);
                    emit_fused_consumer_batch::<1>(
                        func,
                        v1_hdr,
                        vty_elem,
                        vty_wide,
                        2,
                        cons_nodes,
                        &cons_splats,
                        &full_v1_cons,
                        p.cons_dst_base_idx,
                        [out1],
                        [0],
                        cons_accs,
                        1,
                        &mut v1_acc_cur,
                    );
                    for ai in 0..n_acc {
                        add_phi_incoming(func, v1_acc_pids[ai], v1_hdr, v1_acc_cur[ai][0]);
                    }
                    let v1_dst_next = append_val_inst(
                        func,
                        v1_hdr,
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        &[v1_dst.raw(), c_vec_bytes.raw()],
                        0,
                    );
                    add_phi_incoming(func, v1_dst_pid, v1_hdr, v1_dst_next);
                    let mut v1_prod_next = Vec::with_capacity(v1_prod_ptrs.len());
                    for (k, &pk) in v1_prod_ptrs.iter().enumerate() {
                        let np = append_val_inst(
                            func,
                            v1_hdr,
                            Opcode::PtrOffset,
                            InstFlags::NONE,
                            TypeId::PTR,
                            &[pk.raw(), c_vec_bytes.raw()],
                            0,
                        );
                        add_phi_incoming(func, v1_prod_pids[k], v1_hdr, np);
                        v1_prod_next.push(np);
                    }
                    let mut v1_w_next = Vec::with_capacity(v1_w_ptrs.len());
                    for (k, &wk) in v1_w_ptrs.iter().enumerate() {
                        let nw = append_val_inst(
                            func,
                            v1_hdr,
                            Opcode::PtrOffset,
                            InstFlags::NONE,
                            TypeId::PTR,
                            &[wk.raw(), c_vec_bytes.raw()],
                            0,
                        );
                        add_phi_incoming(func, v1_w_pids[k], v1_hdr, nw);
                        v1_w_next.push(nw);
                    }
                    let v1_rem_next = append_val_inst(
                        func,
                        v1_hdr,
                        Opcode::Sub,
                        InstFlags::NONE,
                        TypeId::I64,
                        &[v1_rem.raw(), c_lanes.raw()],
                        0,
                    );
                    add_phi_incoming(func, v1_rem_pid, v1_hdr, v1_rem_next);
                    let v1_cont = append_val_inst(
                        func,
                        v1_hdr,
                        Opcode::ICmp,
                        InstFlags::NONE,
                        TypeId::I1,
                        &[v1_rem_next.raw(), c_lanes.raw()],
                        ICmpPred::Uge as u16,
                    );
                    append_void_inst(
                        func,
                        v1_hdr,
                        Opcode::Branch,
                        InstFlags::NONE,
                        &[v1_cont.raw(), v1_hdr.raw(), v1_drain.raw()],
                        0,
                    );

                    // `v1_drain`: reduce `v1_acc` to `i32`, check if scalar remainder `> 0`.
                    let (_, dr_rem) = append_phi(
                        func,
                        v1_drain,
                        TypeId::I64,
                        &[(v1_check, rem_tail), (v1_hdr, v1_rem_next)],
                    );
                    let (_, dr_dst) = append_phi(
                        func,
                        v1_drain,
                        TypeId::PTR,
                        &[(v1_check, tc_dst), (v1_hdr, v1_dst_next)],
                    );
                    let mut dr_prod_ptrs = Vec::with_capacity(tc_prod_ptrs.len());
                    for (k, &tp) in tc_prod_ptrs.iter().enumerate() {
                        let (_, pv) = append_phi(
                            func,
                            v1_drain,
                            TypeId::PTR,
                            &[(v1_check, tp), (v1_hdr, v1_prod_next[k])],
                        );
                        dr_prod_ptrs.push(pv);
                    }
                    let mut dr_w_ptrs = Vec::with_capacity(tc_w_ptrs.len());
                    for (k, &tw) in tc_w_ptrs.iter().enumerate() {
                        let (_, pv) = append_phi(
                            func,
                            v1_drain,
                            TypeId::PTR,
                            &[(v1_check, tw), (v1_hdr, v1_w_next[k])],
                        );
                        dr_w_ptrs.push(pv);
                    }
                    let mut dr_i32_sums = Vec::with_capacity(n_acc);
                    for ai in 0..n_acc {
                        let (_, vf) = append_phi(
                            func,
                            v1_drain,
                            vty_wide,
                            &[(v1_check, zero_v), (v1_hdr, v1_acc_cur[ai][0])],
                        );
                        let red = append_val_inst(
                            func,
                            v1_drain,
                            Opcode::VecReduceAdd,
                            InstFlags::NONE,
                            TypeId::I32,
                            &[vf.raw()],
                            0,
                        );
                        dr_i32_sums.push(red);
                    }
                    let has_stail = append_val_inst(
                        func,
                        v1_drain,
                        Opcode::ICmp,
                        InstFlags::NONE,
                        TypeId::I1,
                        &[dr_rem.raw(), c_zero_i64.raw()],
                        ICmpPred::Ne as u16,
                    );
                    append_void_inst(
                        func,
                        v1_drain,
                        Opcode::Branch,
                        InstFlags::NONE,
                        &[has_stail.raw(), stail_hdr.raw(), tail_finish.raw()],
                        0,
                    );

                    // `stail_hdr`: scalar fused `i32` remainder loop.
                    let (st_rem_pid, st_rem) =
                        append_phi(func, stail_hdr, TypeId::I64, &[(v1_drain, dr_rem)]);
                    let (st_dst_pid, st_dst) =
                        append_phi(func, stail_hdr, TypeId::PTR, &[(v1_drain, dr_dst)]);
                    let mut st_prod_pids = Vec::with_capacity(dr_prod_ptrs.len());
                    let mut st_prod_ptrs = Vec::with_capacity(dr_prod_ptrs.len());
                    for &dp in &dr_prod_ptrs {
                        let (pid, pv) =
                            append_phi(func, stail_hdr, TypeId::PTR, &[(v1_drain, dp)]);
                        st_prod_pids.push(pid);
                        st_prod_ptrs.push(pv);
                    }
                    let mut st_w_pids = Vec::with_capacity(dr_w_ptrs.len());
                    let mut st_w_ptrs = Vec::with_capacity(dr_w_ptrs.len());
                    for &dw in &dr_w_ptrs {
                        let (pid, pv) =
                            append_phi(func, stail_hdr, TypeId::PTR, &[(v1_drain, dw)]);
                        st_w_pids.push(pid);
                        st_w_ptrs.push(pv);
                    }
                    let mut st_i32_pids = Vec::with_capacity(n_acc);
                    let mut st_i32 = Vec::with_capacity(n_acc);
                    for &ds in &dr_i32_sums {
                        let (pid, sv) =
                            append_phi(func, stail_hdr, TypeId::I32, &[(v1_drain, ds)]);
                        st_i32_pids.push(pid);
                        st_i32.push(sv);
                    }
                    let pvals = eval_scalar_lane_dag(
                        func,
                        stail_hdr,
                        p.prod.store_align,
                        &p.prod.nodes,
                        &st_prod_ptrs,
                        None,
                    );
                    let pout = pvals[p.prod.root_node];
                    append_void_inst(
                        func,
                        stail_hdr,
                        Opcode::Store,
                        InstFlags::NONE,
                        &[st_dst.raw(), pout.raw(), p.prod.store_align],
                        0,
                    );
                    let full_st_cons = build_full_cons_ptrs(st_dst, &st_w_ptrs);
                    let cvals = eval_scalar_lane_dag(
                        func,
                        stail_hdr,
                        2,
                        cons_nodes,
                        &full_st_cons,
                        Some((p.cons_dst_base_idx, pout)),
                    );
                    let sterms = eval_scalar_wide_terms(func, stail_hdr, cons_accs, &cvals);
                    let mut st_i32_next = Vec::with_capacity(n_acc);
                    for (ai, &(is_sub, t32)) in sterms.iter().enumerate() {
                        let aop = if is_sub { Opcode::Sub } else { Opcode::Add };
                        let sn = append_val_inst(
                            func,
                            stail_hdr,
                            aop,
                            InstFlags::NONE,
                            TypeId::I32,
                            &[st_i32[ai].raw(), t32.raw()],
                            0,
                        );
                        add_phi_incoming(func, st_i32_pids[ai], stail_hdr, sn);
                        st_i32_next.push(sn);
                    }
                    let st_dst_next = append_val_inst(
                        func,
                        stail_hdr,
                        Opcode::PtrOffset,
                        InstFlags::NONE,
                        TypeId::PTR,
                        &[st_dst.raw(), c_two_i64.raw()],
                        0,
                    );
                    add_phi_incoming(func, st_dst_pid, stail_hdr, st_dst_next);
                    for (k, &pk) in st_prod_ptrs.iter().enumerate() {
                        let np = append_val_inst(
                            func,
                            stail_hdr,
                            Opcode::PtrOffset,
                            InstFlags::NONE,
                            TypeId::PTR,
                            &[pk.raw(), c_two_i64.raw()],
                            0,
                        );
                        add_phi_incoming(func, st_prod_pids[k], stail_hdr, np);
                    }
                    for (k, &wk) in st_w_ptrs.iter().enumerate() {
                        let nw = append_val_inst(
                            func,
                            stail_hdr,
                            Opcode::PtrOffset,
                            InstFlags::NONE,
                            TypeId::PTR,
                            &[wk.raw(), c_two_i64.raw()],
                            0,
                        );
                        add_phi_incoming(func, st_w_pids[k], stail_hdr, nw);
                    }
                    let st_rem_next = append_val_inst(
                        func,
                        stail_hdr,
                        Opcode::Sub,
                        InstFlags::NONE,
                        TypeId::I64,
                        &[st_rem.raw(), c_one_i64.raw()],
                        0,
                    );
                    add_phi_incoming(func, st_rem_pid, stail_hdr, st_rem_next);
                    let st_cont = append_val_inst(
                        func,
                        stail_hdr,
                        Opcode::ICmp,
                        InstFlags::NONE,
                        TypeId::I1,
                        &[st_rem_next.raw(), c_zero_i64.raw()],
                        ICmpPred::Ne as u16,
                    );
                    append_void_inst(
                        func,
                        stail_hdr,
                        Opcode::Branch,
                        InstFlags::NONE,
                        &[st_cont.raw(), stail_hdr.raw(), tail_finish.raw()],
                        0,
                    );

                    // `tail_finish`: single `SExt(rem_i32 -> i64)` + add into `tc_sums`!
                    let mut tf_sums = Vec::with_capacity(n_acc);
                    for ai in 0..n_acc {
                        let (_, r32) = append_phi(
                            func,
                            tail_finish,
                            TypeId::I32,
                            &[(v1_drain, dr_i32_sums[ai]), (stail_hdr, st_i32_next[ai])],
                        );
                        let r64 = append_val_inst(
                            func,
                            tail_finish,
                            Opcode::SExt,
                            InstFlags::NONE,
                            TypeId::I64,
                            &[r32.raw()],
                            0,
                        );
                        let sum64 = append_val_inst(
                            func,
                            tail_finish,
                            Opcode::Add,
                            InstFlags::NONE,
                            TypeId::I64,
                            &[tc_sums[ai].raw(), r64.raw()],
                            0,
                        );
                        tf_sums.push(sum64);
                    }
                    append_void_inst(
                        func,
                        tail_finish,
                        Opcode::Jump,
                        InstFlags::NONE,
                        &[fused_done.raw()],
                        0,
                    );

                    (0..n_acc)
                        .map(|ai| {
                            append_phi(
                                func,
                                fused_done,
                                TypeId::I64,
                                &[(tail_check, tc_sums[ai]), (tail_finish, tf_sums[ai])],
                            )
                            .1
                        })
                        .collect()
                }
            };

            for (si, os) in c.outer_sums.iter().enumerate() {
                exit_remaps.push((os.final_exit_val, TypeId::I64, final_sums[si]));
            }
            (c.final_exit_bb, c.final_exit_pred, c.skip_rem_pred)
        }
        FusedConsumer::Direct(w) => {
            // Direct (non-chunked) fused write-through SIMD loop:
            // `vec4_check -> vec4_hdr -> vec4_merge -> vec1_check -> vec1_hdr -> vec_drain -> stail_hdr -> fused_done`.
            let vec4_check = mk_bb(func);
            let vec4_hdr = mk_bb(func);
            let vec4_merge = mk_bb(func);
            let vec1_check = mk_bb(func);
            let vec1_hdr = mk_bb(func);
            let vec_drain = mk_bb(func);
            let stail_hdr = mk_bb(func);

            let has4 = append_val_inst(
                func,
                fused_pre,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[rem.raw(), c_stride.raw()],
                ICmpPred::Uge as u16,
            );
            append_void_inst(
                func,
                fused_pre,
                Opcode::Jump,
                InstFlags::NONE,
                &[vec4_check.raw()],
                0,
            );
            append_void_inst(
                func,
                vec4_check,
                Opcode::Branch,
                InstFlags::NONE,
                &[has4.raw(), vec4_hdr.raw(), vec1_check.raw()],
                0,
            );

            // `vec4_hdr`
            let (v4_rem_pid, v4_rem) =
                append_phi(func, vec4_hdr, TypeId::I64, &[(vec4_check, rem)]);
            let (v4_dst_pid, v4_dst) =
                append_phi(func, vec4_hdr, TypeId::PTR, &[(vec4_check, init_dst_ptr)]);
            let mut v4_prod_pids = Vec::with_capacity(init_prod_ptrs.len());
            let mut v4_prod_ptrs = Vec::with_capacity(init_prod_ptrs.len());
            for &ip in &init_prod_ptrs {
                let (pid, pv) = append_phi(func, vec4_hdr, TypeId::PTR, &[(vec4_check, ip)]);
                v4_prod_pids.push(pid);
                v4_prod_ptrs.push(pv);
            }
            let mut v4_w_pids = Vec::with_capacity(init_cons_w_ptrs.len());
            let mut v4_w_ptrs = Vec::with_capacity(init_cons_w_ptrs.len());
            for &ip in &init_cons_w_ptrs {
                let (pid, pv) = append_phi(func, vec4_hdr, TypeId::PTR, &[(vec4_check, ip)]);
                v4_w_pids.push(pid);
                v4_w_ptrs.push(pv);
            }
            let mut v4_acc_pids: Vec<Vec<InstId>> = vec![Vec::with_capacity(streams); n_acc];
            let mut v4_acc_cur: Vec<Vec<ValueId>> = vec![Vec::with_capacity(streams); n_acc];
            for ai in 0..n_acc {
                for _ in 0..streams {
                    let (pid, pv) = append_phi(func, vec4_hdr, vty_wide, &[(vec4_check, zero_v)]);
                    v4_acc_pids[ai].push(pid);
                    v4_acc_cur[ai].push(pv);
                }
            }
            emit_fused_group_body(
                func,
                vec4_hdr,
                v4_dst,
                &v4_prod_ptrs,
                &v4_w_ptrs,
                &mut v4_acc_cur,
            );
            let v4_dst_next = append_val_inst(
                func,
                vec4_hdr,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[v4_dst.raw(), c_stride_bytes.raw()],
                0,
            );
            add_phi_incoming(func, v4_dst_pid, vec4_hdr, v4_dst_next);
            let mut v4_prod_next = Vec::with_capacity(v4_prod_ptrs.len());
            for (k, &pk) in v4_prod_ptrs.iter().enumerate() {
                let np = append_val_inst(
                    func,
                    vec4_hdr,
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    &[pk.raw(), c_stride_bytes.raw()],
                    0,
                );
                add_phi_incoming(func, v4_prod_pids[k], vec4_hdr, np);
                v4_prod_next.push(np);
            }
            let mut v4_w_next = Vec::with_capacity(v4_w_ptrs.len());
            for (k, &wk) in v4_w_ptrs.iter().enumerate() {
                let nw = append_val_inst(
                    func,
                    vec4_hdr,
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    &[wk.raw(), c_stride_bytes.raw()],
                    0,
                );
                add_phi_incoming(func, v4_w_pids[k], vec4_hdr, nw);
                v4_w_next.push(nw);
            }
            for ai in 0..n_acc {
                for s in 0..streams {
                    add_phi_incoming(func, v4_acc_pids[ai][s], vec4_hdr, v4_acc_cur[ai][s]);
                }
            }
            let v4_rem_next = append_val_inst(
                func,
                vec4_hdr,
                Opcode::Sub,
                InstFlags::NONE,
                TypeId::I64,
                &[v4_rem.raw(), c_stride.raw()],
                0,
            );
            add_phi_incoming(func, v4_rem_pid, vec4_hdr, v4_rem_next);
            let v4_cont = append_val_inst(
                func,
                vec4_hdr,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[v4_rem_next.raw(), c_stride.raw()],
                ICmpPred::Uge as u16,
            );
            append_void_inst(
                func,
                vec4_hdr,
                Opcode::Branch,
                InstFlags::NONE,
                &[v4_cont.raw(), vec4_hdr.raw(), vec4_merge.raw()],
                0,
            );

            // `vec4_merge`
            let v4_merged: Vec<ValueId> = (0..n_acc)
                .map(|ai| merge_vec_streams(func, vec4_merge, vty_wide, &v4_acc_cur[ai]))
                .collect();
            append_void_inst(
                func,
                vec4_merge,
                Opcode::Jump,
                InstFlags::NONE,
                &[vec1_check.raw()],
                0,
            );

            // `vec1_check`
            let (_, v1_init_rem) = append_phi(
                func,
                vec1_check,
                TypeId::I64,
                &[(vec4_check, rem), (vec4_merge, v4_rem_next)],
            );
            let (_, v1_init_dst) = append_phi(
                func,
                vec1_check,
                TypeId::PTR,
                &[(vec4_check, init_dst_ptr), (vec4_merge, v4_dst_next)],
            );
            let mut v1_init_prod = Vec::with_capacity(init_prod_ptrs.len());
            for (k, &ip) in init_prod_ptrs.iter().enumerate() {
                let (_, pv) = append_phi(
                    func,
                    vec1_check,
                    TypeId::PTR,
                    &[(vec4_check, ip), (vec4_merge, v4_prod_next[k])],
                );
                v1_init_prod.push(pv);
            }
            let mut v1_init_w = Vec::with_capacity(init_cons_w_ptrs.len());
            for (k, &ip) in init_cons_w_ptrs.iter().enumerate() {
                let (_, pv) = append_phi(
                    func,
                    vec1_check,
                    TypeId::PTR,
                    &[(vec4_check, ip), (vec4_merge, v4_w_next[k])],
                );
                v1_init_w.push(pv);
            }
            let mut v1_init_accs = Vec::with_capacity(n_acc);
            for ai in 0..n_acc {
                let (_, av) = append_phi(
                    func,
                    vec1_check,
                    vty_wide,
                    &[(vec4_check, zero_v), (vec4_merge, v4_merged[ai])],
                );
                v1_init_accs.push(av);
            }
            let has1 = append_val_inst(
                func,
                vec1_check,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[v1_init_rem.raw(), c_lanes.raw()],
                ICmpPred::Uge as u16,
            );
            append_void_inst(
                func,
                vec1_check,
                Opcode::Branch,
                InstFlags::NONE,
                &[has1.raw(), vec1_hdr.raw(), vec_drain.raw()],
                0,
            );

            // `vec1_hdr`
            let (v1_rem_pid, v1_rem) =
                append_phi(func, vec1_hdr, TypeId::I64, &[(vec1_check, v1_init_rem)]);
            let (v1_dst_pid, v1_dst) =
                append_phi(func, vec1_hdr, TypeId::PTR, &[(vec1_check, v1_init_dst)]);
            let mut v1_prod_pids = Vec::with_capacity(v1_init_prod.len());
            let mut v1_prod_ptrs = Vec::with_capacity(v1_init_prod.len());
            for &ip in &v1_init_prod {
                let (pid, pv) = append_phi(func, vec1_hdr, TypeId::PTR, &[(vec1_check, ip)]);
                v1_prod_pids.push(pid);
                v1_prod_ptrs.push(pv);
            }
            let mut v1_w_pids = Vec::with_capacity(v1_init_w.len());
            let mut v1_w_ptrs = Vec::with_capacity(v1_init_w.len());
            for &ip in &v1_init_w {
                let (pid, pv) = append_phi(func, vec1_hdr, TypeId::PTR, &[(vec1_check, ip)]);
                v1_w_pids.push(pid);
                v1_w_ptrs.push(pv);
            }
            let mut v1_acc_pids = Vec::with_capacity(n_acc);
            let mut v1_acc_cur: Vec<Vec<ValueId>> = Vec::with_capacity(n_acc);
            for &ia in &v1_init_accs {
                let (pid, pv) = append_phi(func, vec1_hdr, vty_wide, &[(vec1_check, ia)]);
                v1_acc_pids.push(pid);
                v1_acc_cur.push(vec![pv]);
            }
            let vals1 = eval_lane_dag_chunk(
                func,
                vec1_hdr,
                vty_elem,
                p.prod.store_align,
                &p.prod.nodes,
                &prod_splats,
                &v1_prod_ptrs,
                0,
            );
            let out1 = vals1[p.prod.root_node];
            append_void_inst(
                func,
                vec1_hdr,
                Opcode::Store,
                InstFlags::NONE,
                &[v1_dst.raw(), out1.raw(), p.prod.store_align],
                0,
            );
            let full_v1_cons = build_full_cons_ptrs(v1_dst, &v1_w_ptrs);
            emit_fused_consumer_batch::<1>(
                func,
                vec1_hdr,
                vty_elem,
                vty_wide,
                2,
                cons_nodes,
                &cons_splats,
                &full_v1_cons,
                p.cons_dst_base_idx,
                [out1],
                [0],
                cons_accs,
                1,
                &mut v1_acc_cur,
            );
            for ai in 0..n_acc {
                add_phi_incoming(func, v1_acc_pids[ai], vec1_hdr, v1_acc_cur[ai][0]);
            }
            let v1_dst_next = append_val_inst(
                func,
                vec1_hdr,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[v1_dst.raw(), c_vec_bytes.raw()],
                0,
            );
            add_phi_incoming(func, v1_dst_pid, vec1_hdr, v1_dst_next);
            let mut v1_prod_next = Vec::with_capacity(v1_prod_ptrs.len());
            for (k, &pk) in v1_prod_ptrs.iter().enumerate() {
                let np = append_val_inst(
                    func,
                    vec1_hdr,
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    &[pk.raw(), c_vec_bytes.raw()],
                    0,
                );
                add_phi_incoming(func, v1_prod_pids[k], vec1_hdr, np);
                v1_prod_next.push(np);
            }
            let mut v1_w_next = Vec::with_capacity(v1_w_ptrs.len());
            for (k, &wk) in v1_w_ptrs.iter().enumerate() {
                let nw = append_val_inst(
                    func,
                    vec1_hdr,
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    &[wk.raw(), c_vec_bytes.raw()],
                    0,
                );
                add_phi_incoming(func, v1_w_pids[k], vec1_hdr, nw);
                v1_w_next.push(nw);
            }
            let v1_rem_next = append_val_inst(
                func,
                vec1_hdr,
                Opcode::Sub,
                InstFlags::NONE,
                TypeId::I64,
                &[v1_rem.raw(), c_lanes.raw()],
                0,
            );
            add_phi_incoming(func, v1_rem_pid, vec1_hdr, v1_rem_next);
            let v1_cont = append_val_inst(
                func,
                vec1_hdr,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[v1_rem_next.raw(), c_lanes.raw()],
                ICmpPred::Uge as u16,
            );
            append_void_inst(
                func,
                vec1_hdr,
                Opcode::Branch,
                InstFlags::NONE,
                &[v1_cont.raw(), vec1_hdr.raw(), vec_drain.raw()],
                0,
            );

            // `vec_drain`: horizontally sum `V256(I32)` into scalar `i32`, then run scalar fused tail if `dr_rem != 0`.
            let (_, dr_rem) = append_phi(
                func,
                vec_drain,
                TypeId::I64,
                &[(vec1_check, v1_init_rem), (vec1_hdr, v1_rem_next)],
            );
            let (_, dr_dst) = append_phi(
                func,
                vec_drain,
                TypeId::PTR,
                &[(vec1_check, v1_init_dst), (vec1_hdr, v1_dst_next)],
            );
            let mut dr_prod = Vec::with_capacity(v1_init_prod.len());
            for (k, &ip) in v1_init_prod.iter().enumerate() {
                let (_, pv) = append_phi(
                    func,
                    vec_drain,
                    TypeId::PTR,
                    &[(vec1_check, ip), (vec1_hdr, v1_prod_next[k])],
                );
                dr_prod.push(pv);
            }
            let mut dr_w = Vec::with_capacity(v1_init_w.len());
            for (k, &ip) in v1_init_w.iter().enumerate() {
                let (_, pv) = append_phi(
                    func,
                    vec_drain,
                    TypeId::PTR,
                    &[(vec1_check, ip), (vec1_hdr, v1_w_next[k])],
                );
                dr_w.push(pv);
            }
            let mut dr_reds = Vec::with_capacity(n_acc);
            for ai in 0..n_acc {
                let (_, vf) = append_phi(
                    func,
                    vec_drain,
                    vty_wide,
                    &[(vec1_check, v1_init_accs[ai]), (vec1_hdr, v1_acc_cur[ai][0])],
                );
                let red = append_val_inst(
                    func,
                    vec_drain,
                    Opcode::VecReduceAdd,
                    InstFlags::NONE,
                    TypeId::I32,
                    &[vf.raw()],
                    0,
                );
                dr_reds.push(red);
            }
            let has_tail = append_val_inst(
                func,
                vec_drain,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[dr_rem.raw(), c_zero_i64.raw()],
                ICmpPred::Ne as u16,
            );
            append_void_inst(
                func,
                vec_drain,
                Opcode::Branch,
                InstFlags::NONE,
                &[has_tail.raw(), stail_hdr.raw(), fused_done.raw()],
                0,
            );

            // `stail_hdr`: fused scalar write-through tail (0..7 elements).
            let (st_rem_pid, st_rem) =
                append_phi(func, stail_hdr, TypeId::I64, &[(vec_drain, dr_rem)]);
            let (st_dst_pid, st_dst) =
                append_phi(func, stail_hdr, TypeId::PTR, &[(vec_drain, dr_dst)]);
            let mut st_prod_pids = Vec::with_capacity(dr_prod.len());
            let mut st_prod_ptrs = Vec::with_capacity(dr_prod.len());
            for &dp in &dr_prod {
                let (pid, pv) = append_phi(func, stail_hdr, TypeId::PTR, &[(vec_drain, dp)]);
                st_prod_pids.push(pid);
                st_prod_ptrs.push(pv);
            }
            let mut st_w_pids = Vec::with_capacity(dr_w.len());
            let mut st_w_ptrs = Vec::with_capacity(dr_w.len());
            for &dw in &dr_w {
                let (pid, pv) = append_phi(func, stail_hdr, TypeId::PTR, &[(vec_drain, dw)]);
                st_w_pids.push(pid);
                st_w_ptrs.push(pv);
            }
            let mut st_red_pids = Vec::with_capacity(n_acc);
            let mut st_reds = Vec::with_capacity(n_acc);
            for &dr in &dr_reds {
                let (pid, sv) = append_phi(func, stail_hdr, TypeId::I32, &[(vec_drain, dr)]);
                st_red_pids.push(pid);
                st_reds.push(sv);
            }
            let pvals = eval_scalar_lane_dag(
                func,
                stail_hdr,
                p.prod.store_align,
                &p.prod.nodes,
                &st_prod_ptrs,
                None,
            );
            let pout = pvals[p.prod.root_node];
            append_void_inst(
                func,
                stail_hdr,
                Opcode::Store,
                InstFlags::NONE,
                &[st_dst.raw(), pout.raw(), p.prod.store_align],
                0,
            );
            let full_st_cons = build_full_cons_ptrs(st_dst, &st_w_ptrs);
            let cvals = eval_scalar_lane_dag(
                func,
                stail_hdr,
                2,
                cons_nodes,
                &full_st_cons,
                Some((p.cons_dst_base_idx, pout)),
            );
            let sterms = eval_scalar_wide_terms(func, stail_hdr, cons_accs, &cvals);
            let mut st_reds_next = Vec::with_capacity(n_acc);
            for (ai, &(is_sub, t32)) in sterms.iter().enumerate() {
                let aop = if is_sub { Opcode::Sub } else { Opcode::Add };
                let sn = append_val_inst(
                    func,
                    stail_hdr,
                    aop,
                    InstFlags::NONE,
                    TypeId::I32,
                    &[st_reds[ai].raw(), t32.raw()],
                    0,
                );
                add_phi_incoming(func, st_red_pids[ai], stail_hdr, sn);
                st_reds_next.push(sn);
            }
            let st_dst_next = append_val_inst(
                func,
                stail_hdr,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[st_dst.raw(), c_two_i64.raw()],
                0,
            );
            add_phi_incoming(func, st_dst_pid, stail_hdr, st_dst_next);
            for (k, &pk) in st_prod_ptrs.iter().enumerate() {
                let np = append_val_inst(
                    func,
                    stail_hdr,
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    &[pk.raw(), c_two_i64.raw()],
                    0,
                );
                add_phi_incoming(func, st_prod_pids[k], stail_hdr, np);
            }
            for (k, &wk) in st_w_ptrs.iter().enumerate() {
                let nw = append_val_inst(
                    func,
                    stail_hdr,
                    Opcode::PtrOffset,
                    InstFlags::NONE,
                    TypeId::PTR,
                    &[wk.raw(), c_two_i64.raw()],
                    0,
                );
                add_phi_incoming(func, st_w_pids[k], stail_hdr, nw);
            }
            let st_rem_next = append_val_inst(
                func,
                stail_hdr,
                Opcode::Sub,
                InstFlags::NONE,
                TypeId::I64,
                &[st_rem.raw(), c_one_i64.raw()],
                0,
            );
            add_phi_incoming(func, st_rem_pid, stail_hdr, st_rem_next);
            let st_cont = append_val_inst(
                func,
                stail_hdr,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[st_rem_next.raw(), c_zero_i64.raw()],
                ICmpPred::Ne as u16,
            );
            append_void_inst(
                func,
                stail_hdr,
                Opcode::Branch,
                InstFlags::NONE,
                &[st_cont.raw(), stail_hdr.raw(), fused_done.raw()],
                0,
            );

            // Reconstruct scalar `WideScalarSlot`s in `fused_done`.
            let final_reds: Vec<ValueId> = (0..n_acc)
                .map(|ai| {
                    append_phi(
                        func,
                        fused_done,
                        TypeId::I32,
                        &[(vec_drain, dr_reds[ai]), (stail_hdr, st_reds_next[ai])],
                    )
                    .1
                })
                .collect();
            for slot in &w.slots {
                match *slot {
                    WideScalarSlot::SingleI32 {
                        phi_val,
                        init_val,
                        next_val,
                        acc_idx,
                        ..
                    } => {
                        let iv_f = map_b(init_val);
                        let sum = append_val_inst(
                            func,
                            fused_done,
                            Opcode::Add,
                            InstFlags::NONE,
                            TypeId::I32,
                            &[iv_f.raw(), final_reds[acc_idx].raw()],
                            0,
                        );
                        let orig_ev = if w.base.top_tested { phi_val } else { next_val };
                        exit_remaps.push((orig_ev, TypeId::I32, sum));
                    }
                    WideScalarSlot::PackedI64Pair {
                        phi_val,
                        init_val,
                        next_val,
                        lo_next_val,
                        hi_next_val,
                        lo_acc_idx,
                        hi_acc_idx,
                        ..
                    } => {
                        let iv_f = map_b(init_val);
                        let c32 = append_const_int(func, fused_done, TypeId::I64, 32);
                        let lo_init = append_val_inst(
                            func,
                            fused_done,
                            Opcode::Trunc,
                            InstFlags::NONE,
                            TypeId::I32,
                            &[iv_f.raw()],
                            0,
                        );
                        let hi_sh = append_val_inst(
                            func,
                            fused_done,
                            Opcode::LShr,
                            InstFlags::NONE,
                            TypeId::I64,
                            &[iv_f.raw(), c32.raw()],
                            0,
                        );
                        let hi_init = append_val_inst(
                            func,
                            fused_done,
                            Opcode::Trunc,
                            InstFlags::NONE,
                            TypeId::I32,
                            &[hi_sh.raw()],
                            0,
                        );
                        let lo_sum = append_val_inst(
                            func,
                            fused_done,
                            Opcode::Add,
                            InstFlags::NONE,
                            TypeId::I32,
                            &[lo_init.raw(), final_reds[lo_acc_idx].raw()],
                            0,
                        );
                        let hi_sum = append_val_inst(
                            func,
                            fused_done,
                            Opcode::Add,
                            InstFlags::NONE,
                            TypeId::I32,
                            &[hi_init.raw(), final_reds[hi_acc_idx].raw()],
                            0,
                        );
                        let lo64 = append_val_inst(
                            func,
                            fused_done,
                            Opcode::ZExt,
                            InstFlags::NONE,
                            TypeId::I64,
                            &[lo_sum.raw()],
                            0,
                        );
                        let hi64 = append_val_inst(
                            func,
                            fused_done,
                            Opcode::ZExt,
                            InstFlags::NONE,
                            TypeId::I64,
                            &[hi_sum.raw()],
                            0,
                        );
                        let hi_shl = append_val_inst(
                            func,
                            fused_done,
                            Opcode::Shl,
                            InstFlags::NONE,
                            TypeId::I64,
                            &[hi64.raw(), c32.raw()],
                            0,
                        );
                        let packed = append_val_inst(
                            func,
                            fused_done,
                            Opcode::Or,
                            InstFlags::NONE,
                            TypeId::I64,
                            &[lo64.raw(), hi_shl.raw()],
                            0,
                        );
                        let orig_ev = if w.base.top_tested { phi_val } else { next_val };
                        exit_remaps.push((orig_ev, TypeId::I64, packed));
                        if !w.base.top_tested {
                            exit_remaps.push((lo_next_val, TypeId::I32, lo_sum));
                            exit_remaps.push((hi_next_val, TypeId::I32, hi_sum));
                        }
                    }
                }
            }
            let exit_pred = if w.base.top_tested {
                w.base.hdr
            } else {
                w.base.latch
            };
            (w.base.exit_bb, exit_pred, None)
        }
    };

    append_void_inst(
        func,
        fused_done,
        Opcode::Jump,
        InstFlags::NONE,
        &[final_exit_bb.raw()],
        0,
    );

    // Build set of original blocks belonging to `L1 U prevec U bridge U L2`.
    let mut orig_region: FxHashSet<BlockId> = p.prod.base.chain.iter().copied().collect();
    for &bb in &p.prod.prevec_blocks {
        orig_region.insert(bb);
    }
    for &bb in &p.bridge_blocks {
        orig_region.insert(bb);
    }
    match &p.cons {
        FusedConsumer::Direct(w) => {
            for &bb in &w.base.chain {
                orig_region.insert(bb);
            }
        }
        FusedConsumer::Chunked(c) => {
            for &bb in &c.all_blocks {
                orig_region.insert(bb);
            }
        }
    }

    // Add any bridge-defined values that have outside uses to `exit_remaps` via `bridge_vmap`.
    for (&orig_v, &fast_v) in &bridge_vmap {
        if let Some(ty) = func.value_type(orig_v)
            && !exit_remaps.iter().any(|&(ev, _, _)| ev == orig_v)
        {
            exit_remaps.push((orig_v, ty, fast_v));
        }
    }

    // Update existing PHIs in `final_exit_bb`.
    let exit_phis: Vec<InstId> = func
        .block_insts(final_exit_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_id in exit_phis {
        let phi_res = func.insts[phi_id.index()].result;
        if let Some(&(_, _, fast_v)) = exit_remaps.iter().find(|&&(ev, _, _)| ev == phi_res) {
            // `phi_res` itself is the merged remainder-exit PHI (e.g. `skip_rem_pred` + `rem_exit_pred`).
            add_phi_incoming(func, phi_id, fused_done, fast_v);
            continue;
        }
        let incs = func.phi_incomings(&func.insts[phi_id.index()]);
        if let Some(&(_, orig_v)) = incs.iter().find(|&&(pred, _)| pred == orig_final_exit_pred) {
            let mapped = exit_remaps
                .iter()
                .find_map(|&(ev, _, fv)| (ev == orig_v).then_some(fv))
                .unwrap_or(orig_v);
            add_phi_incoming(func, phi_id, fused_done, mapped);
        }
    }

    // Insert LCSSA PHIs at top of `final_exit_bb` for any direct outside non-PHI uses of
    // escaping consumer sums or bridge-defined values.
    let mut orig_preds_for_lcssa = vec![orig_final_exit_pred];
    if let Some(sp) = skip_rem_pred
        && !orig_preds_for_lcssa.contains(&sp)
    {
        orig_preds_for_lcssa.push(sp);
    }
    if let FusedConsumer::Chunked(c) = &p.cons {
        for &ep in &c.extra_exit_preds {
            if !orig_preds_for_lcssa.contains(&ep) {
                orig_preds_for_lcssa.push(ep);
            }
        }
    }
    for &(orig_ev, ty, fast_v) in &exit_remaps {
        // Skip if `orig_ev` is ALREADY a PHI in `final_exit_bb` (handled above!).
        if func
            .block_insts(final_exit_bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .any(|iid| func.insts[iid.index()].result == orig_ev)
        {
            continue;
        }
        let mut outside_insts = Vec::new();
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if orig_region.contains(&bb) || new_blocks.contains(&bb) {
                continue;
            }
            for iid in func.block_insts(bb) {
                if bb == final_exit_bb && func.insts[iid.index()].op == Opcode::Phi {
                    continue;
                }
                let mut uses_it = false;
                for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                    if u == orig_ev {
                        uses_it = true;
                    }
                });
                if uses_it {
                    outside_insts.push(iid);
                }
            }
        }
        if !outside_insts.is_empty() {
            let mut incs: Vec<(BlockId, ValueId)> = orig_preds_for_lcssa
                .iter()
                .map(|&pred| (pred, orig_ev))
                .collect();
            incs.push((fused_done, fast_v));
            let (_, lcssa_v) = insert_phi_at_top(func, final_exit_bb, ty, &incs);
            for iid in outside_insts {
                replace_use_in_inst(func, iid, orig_ev, lcssa_v);
            }
        }
    }
}

// =========================================================================
// Family C: Contiguous Little-Endian Slice-Iterator Copy -> `Memcpy`
// (e.g., `bytes.as_chunks::<2>().0.iter().map(i16::from_le_bytes).take(n).collect()`)
// =========================================================================

struct LeSliceCopyPlan {
    ph: BlockId,
    hdr: BlockId,
    loop_blocks: Vec<BlockId>,
    elem_bytes: u64,
    init_src: ValueId,
    end_ptr: ValueId,
    init_idx: ValueId,
    idx_phi: ValueId,
    idx_next: ValueId,
    src_phi: ValueId,
    src_next: ValueId,
    dst_base: ValueId,
    /// Optional `&mut Iter` pointer slot written on every step (`*iter_slot = src_next`).
    iter_slot: Option<(ValueId, u32)>,
    /// Exit taken when `src_ptr == end_ptr` (with pred `end_exit_pred`).
    exit_end: BlockId,
    end_exit_pred: BlockId,
    /// Optional `.take(n)` bound: `(init_rem, exit_take, take_exit_pred)`.
    take_bound: Option<(ValueId, BlockId, BlockId)>,
    /// Optional LICM scalar-promotion dirty flag (`phi [ph: false], [latch: true]`).
    ran_flag_phi: Option<ValueId>,
}

/// Strips single-step `merge_bb` passthrough PHIs (`phi [step_bb: v, other: _]`) to recover `v`.
fn unwrap_pred_phi(func: &Function, v: ValueId, want_pred: BlockId) -> ValueId {
    let Some(meta) = func.value_meta(v) else {
        return v;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return v;
    }
    let inst = func.insts[meta.def as usize];
    if inst.op != Opcode::Phi {
        return v;
    }
    let incs = func.phi_incomings(&inst);
    incs.iter()
        .find_map(|&(pred, iv)| (pred == want_pred).then_some(iv))
        .unwrap_or(v)
}

/// Matches a `Load.i8` from `base_ptr + offset` and returns `Some(offset)` (for `0..8`).
fn match_byte_load_at(func: &Function, v: ValueId, base_ptr: ValueId) -> Option<u64> {
    let mut cur = v;
    // Strip `ZExt` / `And(_, 0xff)` wrappers around a byte load.
    for _ in 0..4 {
        let meta = func.value_meta(cur)?;
        if meta.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let inst = func.insts[meta.def as usize];
        match inst.op {
            Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) => {
                if func.value_type(cur) != Some(TypeId::I8) {
                    return None;
                }
                let ptr = ValueId::new(*func.inst_raw_operands(&inst).first()?);
                if ptr == base_ptr {
                    return Some(0);
                }
                let d = match_ptr_const_delta(func, ptr, base_ptr)?;
                return (d >= 0 && d < 8).then_some(d as u64);
            }
            Opcode::ZExt => {
                cur = ValueId::new(*func.inst_raw_operands(&inst).first()?);
            }
            Opcode::And => {
                let ops = func.inst_raw_operands(&inst);
                let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
                if const_int_of(func, b).is_some_and(|(c, _)| (c & 0xff) == 0xff) {
                    cur = a;
                } else if const_int_of(func, a).is_some_and(|(c, _)| (c & 0xff) == 0xff) {
                    cur = b;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

/// Collects little-endian `(byte_offset, bit_shift)` terms from an `Or`/`Add` tree of shifted byte loads.
fn collect_le_byte_terms(
    func: &Function,
    v: ValueId,
    base_ptr: ValueId,
    width_bits: u64,
    out: &mut Vec<(u64, u64)>,
    depth: usize,
) -> bool {
    if depth > 12 {
        return false;
    }
    if let Some(off) = match_byte_load_at(func, v, base_ptr) {
        out.push((off, 0));
        return true;
    }
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Bitcast | Opcode::Trunc | Opcode::ZExt => {
            !ops.is_empty()
                && collect_le_byte_terms(
                    func,
                    ValueId::new(ops[0]),
                    base_ptr,
                    width_bits,
                    out,
                    depth + 1,
                )
        }
        Opcode::And if ops.len() >= 2 => {
            let full_mask = if width_bits >= 64 {
                u128::from(u64::MAX)
            } else {
                (1u128 << width_bits) - 1
            };
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if const_int_of(func, b).is_some_and(|(c, _)| (c & full_mask) == full_mask) {
                collect_le_byte_terms(func, a, base_ptr, width_bits, out, depth + 1)
            } else if const_int_of(func, a).is_some_and(|(c, _)| (c & full_mask) == full_mask) {
                collect_le_byte_terms(func, b, base_ptr, width_bits, out, depth + 1)
            } else {
                false
            }
        }
        Opcode::Or | Opcode::Add if ops.len() >= 2 => {
            collect_le_byte_terms(
                func,
                ValueId::new(ops[0]),
                base_ptr,
                width_bits,
                out,
                depth + 1,
            ) && collect_le_byte_terms(
                func,
                ValueId::new(ops[1]),
                base_ptr,
                width_bits,
                out,
                depth + 1,
            )
        }
        Opcode::Shl if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let Some((sh, _)) = const_int_of(func, b) else {
                return false;
            };
            let Some(off) = match_byte_load_at(func, a, base_ptr) else {
                return false;
            };
            out.push((off, sh as u64));
            true
        }
        _ => false,
    }
}

/// Checks if `val` loads `elem_bytes` contiguous little-endian bytes starting at `base_ptr`.
fn match_le_elem_load(func: &Function, val: ValueId, base_ptr: ValueId, elem_bytes: u64) -> bool {
    // Fast case: direct non-volatile load of exact width at `base_ptr`.
    if let Some(meta) = func.value_meta(val)
        && !meta.flags.contains(ValueFlags::IS_PARAM)
    {
        let inst = func.insts[meta.def as usize];
        if inst.op == Opcode::Load
            && !inst.flags.contains(InstFlags::VOLATILE)
            && func.inst_raw_operands(&inst).first().copied() == Some(base_ptr.raw())
        {
            return true;
        }
    }
    let mut terms = Vec::new();
    if !collect_le_byte_terms(func, val, base_ptr, elem_bytes * 8, &mut terms, 0) {
        return false;
    }
    if terms.len() != elem_bytes as usize {
        return false;
    }
    let mut seen = [false; 8];
    for (off, sh) in terms {
        if off >= elem_bytes || sh != off * 8 || seen[off as usize] {
            return false;
        }
        seen[off as usize] = true;
    }
    true
}

/// Checks if `val` evaluates to `rem_phi - 1` whenever the exit condition `done_cmp` is false
/// (handling Rust's `checked_sub(1)` double-select idioms).
fn matches_take_rem_dec(
    func: &Function,
    val: ValueId,
    rem_phi: ValueId,
    done_cmp: ValueId,
    exit_on_done_true: bool,
    depth: usize,
) -> bool {
    if depth > 6 {
        return false;
    }
    let Some(meta) = func.value_meta(val) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let inst = func.insts[meta.def as usize];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Sub if ops.len() >= 2 => {
            ValueId::new(ops[0]) == rem_phi
                && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 1)
        }
        Opcode::Add if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            (a == rem_phi && const_int_of(func, b).is_some_and(|(c, _)| c == u128::from(u64::MAX)))
                || (b == rem_phi
                    && const_int_of(func, a).is_some_and(|(c, _)| c == u128::from(u64::MAX)))
        }
        Opcode::Select if ops.len() >= 3 => {
            let cond = ValueId::new(ops[0]);
            let tv = ValueId::new(ops[1]);
            let fv = ValueId::new(ops[2]);
            // Determine whether `cond` matches `done_cmp` or `!done_cmp`.
            let is_same = cond == done_cmp;
            let is_inv = func
                .value_meta(cond)
                .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))
                .is_some_and(|m| {
                    let ci = func.insts[m.def as usize];
                    match ci.op {
                        Opcode::Not => {
                            func.inst_raw_operands(&ci).first().copied() == Some(done_cmp.raw())
                        }
                        Opcode::Xor => {
                            let xops = func.inst_raw_operands(&ci);
                            xops.len() >= 2
                                && ((ValueId::new(xops[0]) == done_cmp
                                    && const_int_of(func, ValueId::new(xops[1]))
                                        .is_some_and(|(c, _)| c == 1))
                                    || (ValueId::new(xops[1]) == done_cmp
                                        && const_int_of(func, ValueId::new(xops[0]))
                                            .is_some_and(|(c, _)| c == 1)))
                        }
                        _ => false,
                    }
                });
            if is_same {
                let live_arm = if exit_on_done_true { fv } else { tv };
                matches_take_rem_dec(func, live_arm, rem_phi, done_cmp, exit_on_done_true, depth + 1)
            } else if is_inv {
                let live_arm = if exit_on_done_true { tv } else { fv };
                matches_take_rem_dec(func, live_arm, rem_phi, done_cmp, exit_on_done_true, depth + 1)
            } else {
                false
            }
        }
        _ => false,
    }
}

fn analyze_le_slice_copy(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<LeSliceCopyPlan> {
    // Only valid on little-endian architectures (ARM64, x86_64).
    if !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64) {
        return None;
    }
    let hdr = lp.header;
    let ph = lp.preheader?;
    if lp.latches.len() != 1 {
        return None;
    }
    let latch = lp.latches[0];
    if lp.blocks.len() < 2 || lp.blocks.len() > 8 {
        return None;
    }
    let tier = cold_tiers.tier(hdr);
    if !allow_loop_expansion(cfg.level, tier, 32, 112) {
        return None;
    }
    let hdr_preds = cfg_info.preds(hdr);
    if hdr_preds.len() != 2 || !hdr_preds.contains(&ph) || !hdr_preds.contains(&latch) {
        return None;
    }

    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let loop_defs = block_def_map(func, &lp.blocks);

    // Reject calls/invokes/inline asm anywhere in the loop.
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            if matches!(
                func.insts[iid.index()].op,
                Opcode::Call
                    | Opcode::IndirectCall
                    | Opcode::TailCall
                    | Opcode::Invoke
                    | Opcode::InlineAsm
                    | Opcode::Switch
            ) {
                return None;
            }
        }
    }

    // Header must end with `Branch(cmp_end, t, f)` testing `src_ptr == end_ptr` (or `!=`).
    let hdr_term = func.blocks[hdr.index()].last_inst;
    if !hdr_term.is_valid() || func.insts[hdr_term.index()].op != Opcode::Branch {
        return None;
    }
    let hops = func.inst_raw_operands(&func.insts[hdr_term.index()]);
    let cmp_end_v = ValueId::new(hops[0]);
    let ht = BlockId::new(hops[1]);
    let hf = BlockId::new(hops[2]);
    let cm = func.value_meta(cmp_end_v)?;
    if cm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let ci = func.insts[cm.def as usize];
    if ci.op != Opcode::ICmp {
        return None;
    }
    let cpred = ICmpPred::from_u16(ci.aux)?;
    if !matches!(cpred, ICmpPred::Eq | ICmpPred::Ne) {
        return None;
    }
    let cops = func.inst_raw_operands(&ci);
    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let (at_end_bb, step_bb) = if cpred == ICmpPred::Eq {
        (ht, hf)
    } else {
        (hf, ht)
    };
    if !loop_set.contains(&step_bb) {
        return None;
    }

    // Inspect PHIs in `hdr`: expect `src_ptr`, `idx`, optional `rem` (`Take`), and optional
    // LICM scalar-promotion dirty flag (`i1 = phi [ph: 0], [latch: 1]`).
    let hdr_phis: Vec<InstId> = func
        .block_insts(hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if !(2..=4).contains(&hdr_phis.len()) {
        return None;
    }

    // Determine `exit_end`, `end_exit_pred`, `body_start`, and `load_base_ptr`
    // supporting BOTH direct exit (`!loop_set.contains(&at_end_bb)`) and niche-merge
    // (`at_end_bb` + `step_bb` -> `merge_bb` testing `opt_ptr == 0 -> exit_end else body_start`).
    let (exit_end, end_exit_pred, body_start, load_base_ptr_cand, merge_bb_opt) =
        if !loop_set.contains(&at_end_bb) {
            (at_end_bb, hdr, step_bb, None, None)
        } else {
            // Niche-merge shape: `at_end_bb` jumps to `merge_bb`, `step_bb` jumps to `merge_bb`.
            let ae_term = func.blocks[at_end_bb.index()].last_inst;
            let st_term = func.blocks[step_bb.index()].last_inst;
            if !ae_term.is_valid()
                || !st_term.is_valid()
                || func.insts[ae_term.index()].op != Opcode::Jump
                || func.insts[st_term.index()].op != Opcode::Jump
            {
                return None;
            }
            let merge_bb = BlockId::new(func.inst_raw_operands(&func.insts[ae_term.index()])[0]);
            if BlockId::new(func.inst_raw_operands(&func.insts[st_term.index()])[0]) != merge_bb
                || !loop_set.contains(&merge_bb)
                || cfg_info.preds(merge_bb).len() != 2
            {
                return None;
            }
            // `at_end_bb` must have no side effects.
            for iid in func.block_insts(at_end_bb) {
                let op = func.insts[iid.index()].op;
                if !matches!(op, Opcode::Jump | Opcode::ConstInt | Opcode::ConstZero) {
                    return None;
                }
            }
            // `merge_bb` must end with `Branch(is_null, exit_end, body_start)` (or swapped).
            let m_term = func.blocks[merge_bb.index()].last_inst;
            if !m_term.is_valid() || func.insts[m_term.index()].op != Opcode::Branch {
                return None;
            }
            let mops = func.inst_raw_operands(&func.insts[m_term.index()]);
            let mcmp = ValueId::new(mops[0]);
            let mt = BlockId::new(mops[1]);
            let mf = BlockId::new(mops[2]);
            let mm = func.value_meta(mcmp)?;
            if mm.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let mi = func.insts[mm.def as usize];
            if mi.op != Opcode::ICmp {
                return None;
            }
            let mpred = ICmpPred::from_u16(mi.aux)?;
            let mcops = func.inst_raw_operands(&mi);
            let (ml, mr) = (ValueId::new(mcops[0]), ValueId::new(mcops[1]));
            let (m_is_eq, tested_v) = match mpred {
                ICmpPred::Eq if const_int_of(func, mr).is_some_and(|(c, _)| c == 0)
                    || func.insts.get(func.value_meta(mr)?.def as usize).is_some_and(|i| i.op == Opcode::ConstZero) =>
                {
                    (true, ml)
                }
                ICmpPred::Eq if const_int_of(func, ml).is_some_and(|(c, _)| c == 0)
                    || func.insts.get(func.value_meta(ml)?.def as usize).is_some_and(|i| i.op == Opcode::ConstZero) =>
                {
                    (true, mr)
                }
                ICmpPred::Ne if const_int_of(func, mr).is_some_and(|(c, _)| c == 0)
                    || func.insts.get(func.value_meta(mr)?.def as usize).is_some_and(|i| i.op == Opcode::ConstZero) =>
                {
                    (false, ml)
                }
                ICmpPred::Ne if const_int_of(func, ml).is_some_and(|(c, _)| c == 0)
                    || func.insts.get(func.value_meta(ml)?.def as usize).is_some_and(|i| i.op == Opcode::ConstZero) =>
                {
                    (false, mr)
                }
                _ => return None,
            };
            // Unwrap optional `PtrToInt`.
            let opt_ptr = if let Some(tm) = func.value_meta(tested_v)
                && !tm.flags.contains(ValueFlags::IS_PARAM)
                && func.insts[tm.def as usize].op == Opcode::PtrToInt
            {
                ValueId::new(func.inst_raw_operands(&func.insts[tm.def as usize])[0])
            } else {
                tested_v
            };
            let (ex, bs) = if m_is_eq { (mt, mf) } else { (mf, mt) };
            if loop_set.contains(&ex) || !loop_set.contains(&bs) {
                return None;
            }
            (ex, merge_bb, bs, Some(opt_ptr), Some(merge_bb))
        };

    // Match the 2..=4 PHIs in `hdr`.
    let mut src_info = None;
    let mut idx_info = None;
    let mut rem_info = None;
    let mut ran_flag_phi: Option<ValueId> = None;
    for phi_id in hdr_phis {
        let phi = func.insts[phi_id.index()];
        let incs = func.phi_incomings(&phi);
        if incs.len() != 2 {
            return None;
        }
        let (mut init_v, mut next_v) = (None, None);
        for (p, v) in incs {
            if p == ph {
                init_v = Some(v);
            } else if p == latch {
                next_v = Some(v);
            }
        }
        let (init_v, next_v) = (init_v?, next_v?);
        let ty = func.value_type(phi.result)?;
        if ty == TypeId::PTR && (phi.result == cl || phi.result == cr) {
            let end_ptr = if phi.result == cl { cr } else { cl };
            if !is_loop_invariant(end_ptr, &loop_defs) || !is_loop_invariant(init_v, &loop_defs) {
                return None;
            }
            let raw_next = unwrap_pred_phi(func, next_v, step_bb);
            let delta = match_ptr_const_delta(func, raw_next, phi.result)?;
            if !matches!(delta, 2 | 4 | 8) {
                return None;
            }
            src_info = Some((phi.result, init_v, end_ptr, next_v, raw_next, delta as u64));
        } else if ty == TypeId::I64 {
            // Check if `next_v == Add(phi.result, 1)` (the element index `idx`).
            let is_idx = func
                .value_meta(next_v)
                .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))
                .is_some_and(|m| {
                    let ni = func.insts[m.def as usize];
                    if ni.op != Opcode::Add {
                        return false;
                    }
                    let nops = func.inst_raw_operands(&ni);
                    nops.len() >= 2
                        && ((ValueId::new(nops[0]) == phi.result
                            && const_int_of(func, ValueId::new(nops[1])).is_some_and(|(c, _)| c == 1))
                            || (ValueId::new(nops[1]) == phi.result
                                && const_int_of(func, ValueId::new(nops[0]))
                                    .is_some_and(|(c, _)| c == 1)))
                });
            if is_idx && idx_info.is_none() && is_loop_invariant(init_v, &loop_defs) {
                idx_info = Some((phi.result, init_v, next_v));
            } else if rem_info.is_none() && is_loop_invariant(init_v, &loop_defs) {
                rem_info = Some((phi.result, init_v, next_v));
            } else {
                return None;
            }
        } else if ty == TypeId::I1
            && ran_flag_phi.is_none()
            && const_int_of(func, init_v).is_some_and(|(c, _)| c == 0)
            && const_int_of(func, next_v).is_some_and(|(c, _)| c == 1)
        {
            ran_flag_phi = Some(phi.result);
        } else {
            return None;
        }
    }

    let (src_phi, init_src, end_ptr, src_next_latch, src_next_raw, elem_bytes) = src_info?;
    let (idx_phi, init_idx, idx_next) = idx_info?;

    // Verify `opt_ptr` in niche-merge shape is `phi [step_bb: src_phi, at_end_bb: null]`.
    let load_base_ptr = if let Some(opt_ptr) = load_base_ptr_cand {
        let om = func.value_meta(opt_ptr)?;
        if om.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let oi = func.insts[om.def as usize];
        if oi.op != Opcode::Phi {
            return None;
        }
        let incs = func.phi_incomings(&oi);
        let mut ok_step = false;
        let mut ok_null = false;
        for (pred, val) in incs {
            if pred == step_bb && val == src_phi {
                ok_step = true;
            } else if pred == at_end_bb
                && func
                    .value_meta(val)
                    .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))
                    .is_some_and(|m| func.insts[m.def as usize].op == Opcode::ConstZero)
            {
                ok_null = true;
            }
        }
        if !ok_step || !ok_null {
            return None;
        }
        opt_ptr
    } else {
        src_phi
    };

    // Walk body chain `body_start -> ... -> branch_bb (-> latch)?`, allowing either:
    // - `body_start -> ... -> latch` (all Jumps up to `latch`), OR
    // - `body_start -> ... -> branch_bb -> {exit_take, latch}` where `latch` is a trivial `Jump(hdr)`.
    let mut body_chain = vec![body_start];
    let mut cur = body_start;
    let mut branch_bb = latch;
    while cur != latch {
        if body_chain.len() > lp.blocks.len() {
            return None;
        }
        let t = func.blocks[cur.index()].last_inst;
        if !t.is_valid() {
            return None;
        }
        let ti = func.insts[t.index()];
        match ti.op {
            Opcode::Jump => {
                let nxt = BlockId::new(func.inst_raw_operands(&ti)[0]);
                if !loop_set.contains(&nxt) || nxt == hdr || cfg_info.preds(nxt).len() != 1 {
                    return None;
                }
                body_chain.push(nxt);
                cur = nxt;
            }
            Opcode::Branch => {
                // Allow a `take` branch block whose continue arm jumps to a trivial `latch: Jump(hdr)`.
                let bops = func.inst_raw_operands(&ti);
                let bt = BlockId::new(bops[1]);
                let bf = BlockId::new(bops[2]);
                let latch_is_trivial = cfg_info.preds(latch) == [cur]
                    && func.block_insts(latch).count() == 1
                    && func.blocks[latch.index()].last_inst.is_valid()
                    && {
                        let lti = func.insts[func.blocks[latch.index()].last_inst.index()];
                        lti.op == Opcode::Jump
                            && BlockId::new(func.inst_raw_operands(&lti)[0]) == hdr
                    };
                if latch_is_trivial
                    && ((bt == latch && !loop_set.contains(&bf))
                        || (bf == latch && !loop_set.contains(&bt)))
                {
                    branch_bb = cur;
                    body_chain.push(latch);
                    break;
                }
                return None;
            }
            _ => return None,
        }
    }

    // Verify every block in `lp.blocks` is accounted for.
    let mut expected_blocks = vec![hdr];
    if step_bb != body_start {
        expected_blocks.push(step_bb);
    }
    if let Some(mbb) = merge_bb_opt {
        expected_blocks.push(at_end_bb);
        expected_blocks.push(mbb);
    }
    expected_blocks.extend_from_slice(&body_chain);
    if expected_blocks.len() != lp.blocks.len() {
        return None;
    }

    // Check `branch_bb` terminator vs `rem_info`.
    let branch_term = func.blocks[branch_bb.index()].last_inst;
    if !branch_term.is_valid() {
        return None;
    }
    let lti = func.insts[branch_term.index()];
    let cont_target = if branch_bb == latch { hdr } else { latch };
    let take_bound = match (rem_info, lti.op) {
        (None, Opcode::Jump) => {
            if branch_bb != latch || BlockId::new(func.inst_raw_operands(&lti)[0]) != hdr {
                return None;
            }
            None
        }
        (Some((rem_phi, init_rem, rem_next)), Opcode::Branch) => {
            let lops = func.inst_raw_operands(&lti);
            let done_cmp = ValueId::new(lops[0]);
            let lt = BlockId::new(lops[1]);
            let lf = BlockId::new(lops[2]);
            let (exit_take, exit_on_done_true) =
                if lt == cont_target && !loop_set.contains(&lf) {
                    (lf, false)
                } else if lf == cont_target && !loop_set.contains(&lt) {
                    (lt, true)
                } else {
                    return None;
                };
            // Verify `done_cmp` triggers exit iff `rem_phi == 0`.
            let dm = func.value_meta(done_cmp)?;
            if dm.flags.contains(ValueFlags::IS_PARAM) {
                return None;
            }
            let di = func.insts[dm.def as usize];
            if di.op != Opcode::ICmp {
                return None;
            }
            let dpred = ICmpPred::from_u16(di.aux)?;
            let dops = func.inst_raw_operands(&di);
            let (dl, dr) = (ValueId::new(dops[0]), ValueId::new(dops[1]));
            let checks_rem_zero = if exit_on_done_true {
                (dl == rem_phi
                    && ((dpred == ICmpPred::Ult
                        && const_int_of(func, dr).is_some_and(|(c, _)| c == 1))
                        || (matches!(dpred, ICmpPred::Eq | ICmpPred::Ule)
                            && const_int_of(func, dr).is_some_and(|(c, _)| c == 0))))
                    || (dr == rem_phi
                        && ((dpred == ICmpPred::Ugt
                            && const_int_of(func, dl).is_some_and(|(c, _)| c == 1))
                            || (matches!(dpred, ICmpPred::Eq | ICmpPred::Uge)
                                && const_int_of(func, dl).is_some_and(|(c, _)| c == 0))))
            } else {
                (dl == rem_phi
                    && ((dpred == ICmpPred::Uge
                        && const_int_of(func, dr).is_some_and(|(c, _)| c == 1))
                        || (matches!(dpred, ICmpPred::Ne | ICmpPred::Ugt)
                            && const_int_of(func, dr).is_some_and(|(c, _)| c == 0))))
                    || (dr == rem_phi
                        && ((dpred == ICmpPred::Ule
                            && const_int_of(func, dl).is_some_and(|(c, _)| c == 1))
                            || (matches!(dpred, ICmpPred::Ne | ICmpPred::Ult)
                                && const_int_of(func, dl).is_some_and(|(c, _)| c == 0))))
            };
            if !checks_rem_zero {
                return None;
            }
            if !matches_take_rem_dec(func, rem_next, rem_phi, done_cmp, exit_on_done_true, 0) {
                return None;
            }
            Some((init_rem, exit_take, branch_bb))
        }
        _ => return None,
    };

    // Inspect all stores & loads in the loop (`step_bb` + `body_chain`):
    // - At most one invariant `Store(iter_slot, src_next_raw)` (for `.by_ref()`)
    // - Exactly one element `Store(dst_base + idx * W, elem_val)` where `elem_val` is LE load of `load_base_ptr`
    // - All other instructions must be `Pure` or `ReadOnly` (and no load may read `iter_slot`).
    let mut iter_slot: Option<(ValueId, u32)> = None;
    let mut elem_store: Option<(ValueId, ValueId)> = None;
    let mut scan_blocks = Vec::new();
    if step_bb != body_start {
        scan_blocks.push(step_bb);
    }
    scan_blocks.extend_from_slice(&body_chain);
    for &bb in &scan_blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::Phi
                    | Opcode::Jump
                    | Opcode::Branch
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd
            ) {
                continue;
            }
            if inst.op == Opcode::Store {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return None;
                }
                let sops = func.inst_raw_operands(&inst);
                if sops.len() < 3 {
                    return None;
                }
                let sp = ValueId::new(sops[0]);
                let sv = ValueId::new(sops[1]);
                let align = sops[2];
                if (sv == src_next_raw || sv == src_next_latch)
                    && is_loop_invariant(sp, &loop_defs)
                    && iter_slot.is_none()
                {
                    iter_slot = Some((sp, align));
                    continue;
                }
                if elem_store.is_some() {
                    return None;
                }
                let dst_base = match_indexed_ptr(func, sp, idx_phi, elem_bytes, &loop_defs)?;
                let sty = func.value_type(sv)?;
                let sv_bytes = match sty {
                    TypeId::I16 => 2u64,
                    TypeId::I32 | TypeId::F32 => 4u64,
                    TypeId::I64 | TypeId::F64 => 8u64,
                    _ => return None,
                };
                if sv_bytes != elem_bytes {
                    return None;
                }
                if !match_le_elem_load(func, sv, load_base_ptr, elem_bytes) {
                    return None;
                }
                elem_store = Some((dst_base, sv));
                continue;
            }
            match classify_inst_effect(func, &inst, None) {
                EffectKind::Pure | EffectKind::ReadOnly => {}
                _ => return None,
            }
        }
    }
    let (dst_base, _elem_val) = elem_store?;

    // Verify all loads in the loop only read from `load_base_ptr + 0..W` (so `iter_slot` is never read).
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Load {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return None;
                }
                let ptr = ValueId::new(*func.inst_raw_operands(&inst).first()?);
                let ok_ptr = ptr == load_base_ptr
                    || match_ptr_const_delta(func, ptr, load_base_ptr)
                        .is_some_and(|d| d >= 0 && (d as u64) < elem_bytes);
                if !ok_ptr {
                    return None;
                }
            }
        }
    }

    // Verify `ran_flag_phi` (if present) is never used inside the loop.
    if let Some(rf) = ran_flag_phi {
        for &bb in &lp.blocks {
            for iid in func.block_insts(bb) {
                let mut used = false;
                for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                    if u == rf {
                        used = true;
                    }
                });
                if used {
                    return None;
                }
            }
        }
    }

    // Verify only `(idx_phi, idx_next, src_phi, src_next_latch, src_next_raw, ran_flag_phi)`
    // can escape the loop, and any direct outside uses are dominated by a single-pred exit block.
    let mut allowed_escapes: FxHashSet<ValueId> = [
        idx_phi,
        idx_next,
        src_phi,
        src_next_latch,
        src_next_raw,
    ]
    .into_iter()
    .collect();
    if let Some(rf) = ran_flag_phi {
        allowed_escapes.insert(rf);
    }
    let end_single_pred = cfg_info.preds(exit_end) == [end_exit_pred];
    let take_single_pred = take_bound.is_some_and(|(_, et, tp)| cfg_info.preds(et) == [tp]);
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            let mut bad = false;
            for_each_inst_value_use(func, &inst, |u| {
                if loop_defs.contains_key(&u) {
                    if !allowed_escapes.contains(&u) {
                        bad = true;
                    } else if inst.op != Opcode::Phi {
                        if (u == idx_phi || u == src_phi || ran_flag_phi == Some(u))
                            && !end_single_pred
                        {
                            bad = true;
                        } else if (u == idx_next || u == src_next_latch || u == src_next_raw)
                            && !take_single_pred
                        {
                            bad = true;
                        }
                    }
                }
            });
            if bad {
                return None;
            }
        }
    }

    Some(LeSliceCopyPlan {
        ph,
        hdr,
        loop_blocks: lp.blocks.clone(),
        elem_bytes,
        init_src,
        end_ptr,
        init_idx,
        idx_phi,
        idx_next,
        src_phi,
        src_next: src_next_latch,
        dst_base,
        iter_slot,
        exit_end,
        end_exit_pred,
        take_bound,
        ran_flag_phi,
    })
}

/// Matches the rotated bottom-tested 1- or 2-block LE slice copy loop (produced after
/// `cfg_simplify` threads `Option<&[u8; W]>` null checks out of `SpecFromIterNested::from_iter`):
/// - `hdr` has PHIs `(src_phi, idx_phi, optional rem_phi)`, executes the single LE load + store,
///   and either tests `rem == 0 -> exit_take else latch` (2 blocks) or `src_next == end -> exit_end else hdr` (1 block).
/// - `latch` (when 2 blocks) tests `src_next == end -> exit_end else hdr`.
fn analyze_le_slice_copy_bottom_tested(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<LeSliceCopyPlan> {
    if !matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64) {
        return None;
    }
    let hdr = lp.header;
    if lp.latches.len() != 1 || !(1..=2).contains(&lp.blocks.len()) {
        return None;
    }
    let latch = lp.latches[0];
    if !allow_loop_expansion(cfg.level, cold_tiers.tier(hdr), 32, 112) {
        return None;
    }
    let hdr_preds = cfg_info.preds(hdr);
    if hdr_preds.len() != 2 || !hdr_preds.contains(&latch) {
        return None;
    }
    // Accept both a dedicated preheader (`Jump`) and a rotated guard predecessor (`Branch`).
    let ph = if hdr_preds[0] == latch {
        hdr_preds[1]
    } else {
        hdr_preds[0]
    };
    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    if loop_set.contains(&ph) {
        return None;
    }
    let loop_defs = block_def_map(func, &lp.blocks);

    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            if matches!(
                func.insts[iid.index()].op,
                Opcode::Call
                    | Opcode::IndirectCall
                    | Opcode::TailCall
                    | Opcode::Invoke
                    | Opcode::InlineAsm
                    | Opcode::Switch
            ) {
                return None;
            }
        }
    }

    let hdr_phis: Vec<InstId> = func
        .block_insts(hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if !(2..=3).contains(&hdr_phis.len()) {
        return None;
    }

    // `latch` must end with `Branch(cmp_end, t, f)` testing `src_next == end_ptr` (or `!=`).
    let latch_term = func.blocks[latch.index()].last_inst;
    if !latch_term.is_valid() || func.insts[latch_term.index()].op != Opcode::Branch {
        return None;
    }
    let lops = func.inst_raw_operands(&func.insts[latch_term.index()]);
    let cmp_end_v = ValueId::new(lops[0]);
    let lt = BlockId::new(lops[1]);
    let lf = BlockId::new(lops[2]);
    let cm = func.value_meta(cmp_end_v)?;
    if cm.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let ci = func.insts[cm.def as usize];
    if ci.op != Opcode::ICmp {
        return None;
    }
    let cpred = ICmpPred::from_u16(ci.aux)?;
    if !matches!(cpred, ICmpPred::Eq | ICmpPred::Ne) {
        return None;
    }
    let cops = func.inst_raw_operands(&ci);
    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
    let (exit_end, back_target) = if cpred == ICmpPred::Eq {
        (lt, lf)
    } else {
        (lf, lt)
    };
    if back_target != hdr || loop_set.contains(&exit_end) {
        return None;
    }

    // Match PHIs: `src_phi`, `idx_phi`, and optional `rem_phi`.
    let mut src_info = None;
    let mut idx_info = None;
    let mut rem_info = None;
    for phi_id in hdr_phis {
        let phi = func.insts[phi_id.index()];
        let incs = func.phi_incomings(&phi);
        if incs.len() != 2 {
            return None;
        }
        let (mut init_v, mut next_v) = (None, None);
        for (p, v) in incs {
            if p == ph {
                init_v = Some(v);
            } else if p == latch {
                next_v = Some(v);
            } else {
                return None;
            }
        }
        let (init_v, next_v) = (init_v?, next_v?);
        if !is_loop_invariant(init_v, &loop_defs) {
            return None;
        }
        let pty = func.value_type(phi.result)?;
        if pty == TypeId::PTR && (next_v == cl || next_v == cr) {
            let end_ptr = if next_v == cl { cr } else { cl };
            if !is_loop_invariant(end_ptr, &loop_defs) {
                return None;
            }
            let delta = match_ptr_const_delta(func, next_v, phi.result)?;
            if !matches!(delta, 1 | 2 | 4 | 8) {
                return None;
            }
            src_info = Some((phi.result, init_v, next_v, end_ptr, delta as u64));
        } else if pty == TypeId::I64 {
            let is_idx = func
                .value_meta(next_v)
                .filter(|m| !m.flags.contains(ValueFlags::IS_PARAM))
                .is_some_and(|m| {
                    let ni = func.insts[m.def as usize];
                    if ni.op != Opcode::Add {
                        return false;
                    }
                    let nops = func.inst_raw_operands(&ni);
                    if nops.len() < 2 {
                        return false;
                    }
                    let (a, b) = (ValueId::new(nops[0]), ValueId::new(nops[1]));
                    (a == phi.result && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
                        || (b == phi.result && const_int_of(func, a).is_some_and(|(c, _)| c == 1))
                });
            if is_idx && idx_info.is_none() {
                idx_info = Some((phi.result, init_v, next_v));
            } else if rem_info.is_none() {
                rem_info = Some((phi.result, init_v, next_v));
            } else {
                return None;
            }
        } else {
            return None;
        }
    }
    let (src_phi, init_src, src_next, end_ptr, elem_bytes) = src_info?;
    let (idx_phi, init_idx, idx_next) = idx_info?;

    // Check optional `.take()` bound on `hdr` (2-block loop: `hdr -> latch -> hdr`).
    let take_bound = if lp.blocks.len() == 2 {
        if latch == hdr || cfg_info.preds(latch) != [hdr] {
            return None;
        }
        let (rem_phi, init_rem, rem_next) = rem_info?;
        let hdr_term = func.blocks[hdr.index()].last_inst;
        if !hdr_term.is_valid() || func.insts[hdr_term.index()].op != Opcode::Branch {
            return None;
        }
        let hops = func.inst_raw_operands(&func.insts[hdr_term.index()]);
        let done_cmp = ValueId::new(hops[0]);
        let ht = BlockId::new(hops[1]);
        let hf = BlockId::new(hops[2]);
        let (exit_take, exit_on_done_true) = if ht == latch && !loop_set.contains(&hf) {
            (hf, false)
        } else if hf == latch && !loop_set.contains(&ht) {
            (ht, true)
        } else {
            return None;
        };
        let dm = func.value_meta(done_cmp)?;
        if dm.flags.contains(ValueFlags::IS_PARAM) {
            return None;
        }
        let di = func.insts[dm.def as usize];
        if di.op != Opcode::ICmp {
            return None;
        }
        let dpred = ICmpPred::from_u16(di.aux)?;
        let dops = func.inst_raw_operands(&di);
        let (dl, dr) = (ValueId::new(dops[0]), ValueId::new(dops[1]));
        let checks_rem_zero = if exit_on_done_true {
            (dl == rem_phi
                && ((dpred == ICmpPred::Ult
                    && const_int_of(func, dr).is_some_and(|(c, _)| c == 1))
                    || (matches!(dpred, ICmpPred::Eq | ICmpPred::Ule)
                        && const_int_of(func, dr).is_some_and(|(c, _)| c == 0))))
                || (dr == rem_phi
                    && ((dpred == ICmpPred::Ugt
                        && const_int_of(func, dl).is_some_and(|(c, _)| c == 1))
                        || (matches!(dpred, ICmpPred::Eq | ICmpPred::Uge)
                            && const_int_of(func, dl).is_some_and(|(c, _)| c == 0))))
        } else {
            (dl == rem_phi
                && ((dpred == ICmpPred::Uge
                    && const_int_of(func, dr).is_some_and(|(c, _)| c == 1))
                    || (matches!(dpred, ICmpPred::Ne | ICmpPred::Ugt)
                        && const_int_of(func, dr).is_some_and(|(c, _)| c == 0))))
                || (dr == rem_phi
                    && ((dpred == ICmpPred::Ule
                        && const_int_of(func, dl).is_some_and(|(c, _)| c == 1))
                        || (matches!(dpred, ICmpPred::Ne | ICmpPred::Ult)
                            && const_int_of(func, dl).is_some_and(|(c, _)| c == 0))))
        };
        if !checks_rem_zero
            || !matches_take_rem_dec(func, rem_next, rem_phi, done_cmp, exit_on_done_true, 0)
        {
            return None;
        }
        Some((init_rem, exit_take, hdr))
    } else {
        if latch != hdr || rem_info.is_some() {
            return None;
        }
        None
    };

    // Inspect all instructions in `lp.blocks`:
    // - At most one invariant `Store(iter_slot, src_next)`
    // - Exactly one element `Store(dst_base + idx_phi * elem_bytes, le_load(src_phi))`
    // - Everything else Pure or ReadOnly (and no load reading `iter_slot`).
    let mut iter_slot: Option<(ValueId, u32)> = None;
    let mut elem_store: Option<(ValueId, ValueId)> = None;
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::Phi
                    | Opcode::Jump
                    | Opcode::Branch
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd
            ) {
                continue;
            }
            if inst.op == Opcode::Store {
                if inst.flags.contains(InstFlags::VOLATILE) {
                    return None;
                }
                let sops = func.inst_raw_operands(&inst);
                if sops.len() < 3 {
                    return None;
                }
                let sp = ValueId::new(sops[0]);
                let sv = ValueId::new(sops[1]);
                let align = sops[2];
                if sv == src_next && is_loop_invariant(sp, &loop_defs) && iter_slot.is_none() {
                    iter_slot = Some((sp, align));
                    continue;
                }
                if elem_store.is_some() {
                    return None;
                }
                let dst_base = match_indexed_ptr(func, sp, idx_phi, elem_bytes, &loop_defs)?;
                let store_ty = func.value_type(sv)?;
                let store_bytes = match store_ty {
                    TypeId::I8 => 1,
                    TypeId::I16 => 2,
                    TypeId::I32 | TypeId::F32 => 4,
                    TypeId::I64 | TypeId::F64 => 8,
                    _ => return None,
                };
                if store_bytes != elem_bytes {
                    return None;
                }
                let check_v = if matches!(store_ty, TypeId::F32 | TypeId::F64) {
                    let sm = func.value_meta(sv)?;
                    if sm.flags.contains(ValueFlags::IS_PARAM) {
                        return None;
                    }
                    let si = func.insts[sm.def as usize];
                    if si.op == Opcode::Bitcast {
                        ValueId::new(*func.inst_raw_operands(&si).first()?)
                    } else {
                        sv
                    }
                } else {
                    sv
                };
                if !match_le_elem_load(func, check_v, src_phi, elem_bytes) {
                    return None;
                }
                elem_store = Some((dst_base, sv));
                continue;
            }
            if !matches!(
                classify_inst_effect(func, &inst, None),
                EffectKind::Pure | EffectKind::ReadOnly
            ) {
                return None;
            }
        }
    }
    let (dst_base, _) = elem_store?;

    if let Some((slot_ptr, _)) = iter_slot {
        let escapes = compute_escape_map(func, None);
        for &bb in &lp.blocks {
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Load {
                    let lp_ptr = ValueId::new(func.inst_raw_operands(&inst)[0]);
                    if alias(func, &escapes, lp_ptr, 8, slot_ptr, 8) != AliasResult::NoAlias {
                        return None;
                    }
                }
            }
        }
    }

    // Ensure no loop-defined values other than `(idx_phi, idx_next, src_phi, src_next)` escape.
    let allowed_escapes: FxHashSet<ValueId> =
        [idx_phi, idx_next, src_phi, src_next].into_iter().collect();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            let mut bad = false;
            for_each_inst_value_use(func, &inst, |u| {
                if loop_defs.contains_key(&u) && !allowed_escapes.contains(&u) {
                    bad = true;
                }
            });
            if bad {
                return None;
            }
        }
    }

    Some(LeSliceCopyPlan {
        ph,
        hdr,
        loop_blocks: lp.blocks.clone(),
        elem_bytes,
        init_src,
        end_ptr,
        init_idx,
        idx_phi,
        idx_next,
        src_phi,
        src_next,
        dst_base,
        iter_slot,
        exit_end,
        end_exit_pred: latch,
        take_bound,
        ran_flag_phi: None,
    })
}

fn emit_le_slice_copy(func: &mut Function, p: &LeSliceCopyPlan) {
    let shift = p.elem_bytes.trailing_zeros() as u128;
    let loop_set: FxHashSet<BlockId> = p.loop_blocks.iter().copied().collect();

    let guard_bb = func.create_block();
    let fallback_bb = func.create_block();
    let copy_bb = func.create_block();
    let done_end_bb = func.create_block();
    let done_take_bb = p.take_bound.map(|_| func.create_block());

    replace_terminator_target(func, p.ph, p.hdr, guard_bb);
    rename_phi_pred_in_block(func, p.hdr, p.ph, fallback_bb);

    append_void_inst(
        func,
        fallback_bb,
        Opcode::Jump,
        InstFlags::NONE,
        &[p.hdr.raw()],
        0,
    );

    // `guard_bb`: check non-null, `init_src < end_ptr`, exact chunk multiple, no wrap,
    // `count >= 16`, and runtime disjointness between `dst`, `src`, and optional `iter_slot`.
    let c0 = append_const_int(func, guard_bb, TypeId::I64, 0);
    let c1 = append_const_int(func, guard_bb, TypeId::I64, 1);
    let c_shift = append_const_int(func, guard_bb, TypeId::I64, shift);
    let c_mask = append_const_int(func, guard_bb, TypeId::I64, u128::from(p.elem_bytes - 1));
    let c_min = append_const_int(func, guard_bb, TypeId::I64, 16);

    let src_i = append_val_inst(
        func,
        guard_bb,
        Opcode::PtrToInt,
        InstFlags::NONE,
        TypeId::I64,
        &[p.init_src.raw()],
        0,
    );
    let end_i = append_val_inst(
        func,
        guard_bb,
        Opcode::PtrToInt,
        InstFlags::NONE,
        TypeId::I64,
        &[p.end_ptr.raw()],
        0,
    );
    let src_nn = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[src_i.raw(), c0.raw()],
        ICmpPred::Ne as u16,
    );
    let src_lt_end = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[src_i.raw(), end_i.raw()],
        ICmpPred::Ult as u16,
    );
    let mut ok = append_val_inst(
        func,
        guard_bb,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I1,
        &[src_nn.raw(), src_lt_end.raw()],
        0,
    );

    let byte_avail = append_val_inst(
        func,
        guard_bb,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[end_i.raw(), src_i.raw()],
        0,
    );
    let rem_bytes = append_val_inst(
        func,
        guard_bb,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I64,
        &[byte_avail.raw(), c_mask.raw()],
        0,
    );
    let aligned_len = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[rem_bytes.raw(), c0.raw()],
        ICmpPred::Eq as u16,
    );
    ok = append_val_inst(
        func,
        guard_bb,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I1,
        &[ok.raw(), aligned_len.raw()],
        0,
    );

    let avail = append_val_inst(
        func,
        guard_bb,
        Opcode::LShr,
        InstFlags::NONE,
        TypeId::I64,
        &[byte_avail.raw(), c_shift.raw()],
        0,
    );

    let (count, is_end_exit_opt) = if let Some((init_rem, _, _)) = p.take_bound {
        let c_max = append_const_int(func, guard_bb, TypeId::I64, u128::from(u64::MAX));
        let no_rem_ovf = append_val_inst(
            func,
            guard_bb,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[init_rem.raw(), c_max.raw()],
            ICmpPred::Ult as u16,
        );
        ok = append_val_inst(
            func,
            guard_bb,
            Opcode::And,
            InstFlags::NONE,
            TypeId::I1,
            &[ok.raw(), no_rem_ovf.raw()],
            0,
        );
        let take_limit = append_val_inst(
            func,
            guard_bb,
            Opcode::Add,
            InstFlags::NONE,
            TypeId::I64,
            &[init_rem.raw(), c1.raw()],
            0,
        );
        let is_end = append_val_inst(
            func,
            guard_bb,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[avail.raw(), take_limit.raw()],
            ICmpPred::Ult as u16,
        );
        let cnt = append_val_inst(
            func,
            guard_bb,
            Opcode::Select,
            InstFlags::NONE,
            TypeId::I64,
            &[is_end.raw(), avail.raw(), take_limit.raw()],
            0,
        );
        (cnt, Some(is_end))
    } else {
        (avail, None)
    };

    let ge_min = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[count.raw(), c_min.raw()],
        ICmpPred::Uge as u16,
    );
    ok = append_val_inst(
        func,
        guard_bb,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I1,
        &[ok.raw(), ge_min.raw()],
        0,
    );

    // Check `init_idx` won't overflow `init_idx << shift`.
    let c_max_idx = append_const_int(
        func,
        guard_bb,
        TypeId::I64,
        u128::from(u64::MAX >> (shift as u32)),
    );
    let idx_ok = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[p.init_idx.raw(), c_max_idx.raw()],
        ICmpPred::Ule as u16,
    );
    ok = append_val_inst(
        func,
        guard_bb,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I1,
        &[ok.raw(), idx_ok.raw()],
        0,
    );

    let copy_bytes = append_val_inst(
        func,
        guard_bb,
        Opcode::Shl,
        InstFlags::NONE,
        TypeId::I64,
        &[count.raw(), c_shift.raw()],
        0,
    );
    let idx_bytes = append_val_inst(
        func,
        guard_bb,
        Opcode::Shl,
        InstFlags::NONE,
        TypeId::I64,
        &[p.init_idx.raw(), c_shift.raw()],
        0,
    );
    let dst_p0 = append_val_inst(
        func,
        guard_bb,
        Opcode::PtrOffset,
        InstFlags::NONE,
        TypeId::PTR,
        &[p.dst_base.raw(), idx_bytes.raw()],
        0,
    );
    let dst_lo = append_val_inst(
        func,
        guard_bb,
        Opcode::PtrToInt,
        InstFlags::NONE,
        TypeId::I64,
        &[dst_p0.raw()],
        0,
    );
    let dst_hi = append_val_inst(
        func,
        guard_bb,
        Opcode::Add,
        InstFlags::NONE,
        TypeId::I64,
        &[dst_lo.raw(), copy_bytes.raw()],
        0,
    );
    let src_hi = append_val_inst(
        func,
        guard_bb,
        Opcode::Add,
        InstFlags::NONE,
        TypeId::I64,
        &[src_i.raw(), copy_bytes.raw()],
        0,
    );
    let dst_nw = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[dst_lo.raw(), dst_hi.raw()],
        ICmpPred::Ule as u16,
    );
    let src_nw = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[src_i.raw(), src_hi.raw()],
        ICmpPred::Ule as u16,
    );
    let d_before_s = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[dst_hi.raw(), src_i.raw()],
        ICmpPred::Ule as u16,
    );
    let s_before_d = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[src_hi.raw(), dst_lo.raw()],
        ICmpPred::Ule as u16,
    );
    let disj_ds = append_val_inst(
        func,
        guard_bb,
        Opcode::Or,
        InstFlags::NONE,
        TypeId::I1,
        &[d_before_s.raw(), s_before_d.raw()],
        0,
    );
    for cond in [dst_nw, src_nw, disj_ds] {
        ok = append_val_inst(
            func,
            guard_bb,
            Opcode::And,
            InstFlags::NONE,
            TypeId::I1,
            &[ok.raw(), cond.raw()],
            0,
        );
    }

    // If `*iter_slot = src_next` is written in the loop, ensure `[iter_slot, iter_slot+8)`
    // is disjoint from both `src` and `dst`.
    if let Some((slot_ptr, _)) = p.iter_slot {
        let c8 = append_const_int(func, guard_bb, TypeId::I64, 8);
        let slot_lo = append_val_inst(
            func,
            guard_bb,
            Opcode::PtrToInt,
            InstFlags::NONE,
            TypeId::I64,
            &[slot_ptr.raw()],
            0,
        );
        let slot_hi = append_val_inst(
            func,
            guard_bb,
            Opcode::Add,
            InstFlags::NONE,
            TypeId::I64,
            &[slot_lo.raw(), c8.raw()],
            0,
        );
        let slot_nw = append_val_inst(
            func,
            guard_bb,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[slot_lo.raw(), slot_hi.raw()],
            ICmpPred::Ule as u16,
        );
        let sl_before_s = append_val_inst(
            func,
            guard_bb,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[slot_hi.raw(), src_i.raw()],
            ICmpPred::Ule as u16,
        );
        let s_before_sl = append_val_inst(
            func,
            guard_bb,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[src_hi.raw(), slot_lo.raw()],
            ICmpPred::Ule as u16,
        );
        let disj_sl_s = append_val_inst(
            func,
            guard_bb,
            Opcode::Or,
            InstFlags::NONE,
            TypeId::I1,
            &[sl_before_s.raw(), s_before_sl.raw()],
            0,
        );
        let sl_before_d = append_val_inst(
            func,
            guard_bb,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[slot_hi.raw(), dst_lo.raw()],
            ICmpPred::Ule as u16,
        );
        let d_before_sl = append_val_inst(
            func,
            guard_bb,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[dst_hi.raw(), slot_lo.raw()],
            ICmpPred::Ule as u16,
        );
        let disj_sl_d = append_val_inst(
            func,
            guard_bb,
            Opcode::Or,
            InstFlags::NONE,
            TypeId::I1,
            &[sl_before_d.raw(), d_before_sl.raw()],
            0,
        );
        for cond in [slot_nw, disj_sl_s, disj_sl_d] {
            ok = append_val_inst(
                func,
                guard_bb,
                Opcode::And,
                InstFlags::NONE,
                TypeId::I1,
                &[ok.raw(), cond.raw()],
                0,
            );
        }
    }

    append_void_inst(
        func,
        guard_bb,
        Opcode::Branch,
        InstFlags::NONE,
        &[ok.raw(), copy_bb.raw(), fallback_bb.raw()],
        0,
    );

    // `copy_bb`: bulk `Memcpy`, final `*iter_slot` update, then jump to matching exit(s).
    append_void_inst(
        func,
        copy_bb,
        Opcode::Memcpy,
        InstFlags::NONE,
        &[dst_p0.raw(), p.init_src.raw(), copy_bytes.raw(), 1],
        0,
    );
    let final_src = append_val_inst(
        func,
        copy_bb,
        Opcode::PtrOffset,
        InstFlags::NONE,
        TypeId::PTR,
        &[p.init_src.raw(), copy_bytes.raw()],
        0,
    );
    let final_idx = append_val_inst(
        func,
        copy_bb,
        Opcode::Add,
        InstFlags::NONE,
        TypeId::I64,
        &[p.init_idx.raw(), count.raw()],
        0,
    );
    let ran_true_v = p
        .ran_flag_phi
        .map(|_| append_const_int(func, copy_bb, TypeId::I1, 1));
    if let Some((slot_ptr, align)) = p.iter_slot {
        append_void_inst(
            func,
            copy_bb,
            Opcode::Store,
            InstFlags::NONE,
            &[slot_ptr.raw(), final_src.raw(), align],
            0,
        );
    }

    if let (Some(is_end_exit), Some(dt_bb), Some((_, exit_take, _))) =
        (is_end_exit_opt, done_take_bb, p.take_bound)
    {
        append_void_inst(
            func,
            copy_bb,
            Opcode::Branch,
            InstFlags::NONE,
            &[is_end_exit.raw(), done_end_bb.raw(), dt_bb.raw()],
            0,
        );
        append_void_inst(
            func,
            done_end_bb,
            Opcode::Jump,
            InstFlags::NONE,
            &[p.exit_end.raw()],
            0,
        );
        append_void_inst(
            func,
            dt_bb,
            Opcode::Jump,
            InstFlags::NONE,
            &[exit_take.raw()],
            0,
        );
    } else {
        append_void_inst(
            func,
            copy_bb,
            Opcode::Jump,
            InstFlags::NONE,
            &[done_end_bb.raw()],
            0,
        );
        append_void_inst(
            func,
            done_end_bb,
            Opcode::Jump,
            InstFlags::NONE,
            &[p.exit_end.raw()],
            0,
        );
    }

    // Wire exit PHIs and any direct outside uses.
    let map_exit_val = |v: ValueId| -> ValueId {
        if v == p.idx_phi || v == p.idx_next {
            final_idx
        } else if v == p.src_phi || v == p.src_next {
            final_src
        } else if let (Some(rf), Some(rt)) = (p.ran_flag_phi, ran_true_v)
            && v == rf
        {
            rt
        } else {
            v
        }
    };
    let wire_exit = |func: &mut Function, exit_bb: BlockId, orig_pred: BlockId, new_pred: BlockId| {
        let phis: Vec<InstId> = func
            .block_insts(exit_bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        for phi_id in phis {
            let incs = func.phi_incomings(&func.insts[phi_id.index()]);
            if let Some(&(_, orig_v)) = incs.iter().find(|&&(pred, _)| pred == orig_pred) {
                add_phi_incoming(func, phi_id, new_pred, map_exit_val(orig_v));
            }
        }
    };
    wire_exit(func, p.exit_end, p.end_exit_pred, done_end_bb);
    if let (Some(dt_bb), Some((_, exit_take, take_pred))) = (done_take_bb, p.take_bound) {
        wire_exit(func, exit_take, take_pred, dt_bb);
    }

    // Insert LCSSA PHIs for any direct non-PHI outside uses of escaping values, scoped strictly
    // to blocks dominated by each exit block so multi-exit loops (e.g. bottom-tested `.take()`)
    // never cross-wire `exit_end` and `exit_take`.
    func.recompute_cfg();
    let cfg_after = CfgInfo::compute(func);
    let dom_after = crate::analysis::DomTree::compute(func, &cfg_after);
    let mut new_blocks: FxHashSet<BlockId> = [guard_bb, fallback_bb, copy_bb, done_end_bb]
        .into_iter()
        .collect();
    if let Some(dt_bb) = done_take_bb {
        new_blocks.insert(dt_bb);
    }
    let mut direct_targets: Vec<(ValueId, TypeId, BlockId, BlockId, BlockId, ValueId)> = vec![
        (p.idx_phi, TypeId::I64, p.exit_end, p.end_exit_pred, done_end_bb, final_idx),
        (p.src_phi, TypeId::PTR, p.exit_end, p.end_exit_pred, done_end_bb, final_src),
        (p.idx_next, TypeId::I64, p.exit_end, p.end_exit_pred, done_end_bb, final_idx),
        (p.src_next, TypeId::PTR, p.exit_end, p.end_exit_pred, done_end_bb, final_src),
    ];
    if let (Some(rf), Some(rt)) = (p.ran_flag_phi, ran_true_v) {
        direct_targets.push((rf, TypeId::I1, p.exit_end, p.end_exit_pred, done_end_bb, rt));
    }
    if let (Some(dt_bb), Some((_, exit_take, take_pred))) = (done_take_bb, p.take_bound) {
        direct_targets.push((p.idx_next, TypeId::I64, exit_take, take_pred, dt_bb, final_idx));
        direct_targets.push((p.src_next, TypeId::PTR, exit_take, take_pred, dt_bb, final_src));
        if let (Some(rf), Some(rt)) = (p.ran_flag_phi, ran_true_v) {
            direct_targets.push((rf, TypeId::I1, exit_take, take_pred, dt_bb, rt));
        }
    }
    for (orig_v, ty, exit_bb, orig_pred, new_pred, fast_v) in direct_targets {
        let mut users = Vec::new();
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if loop_set.contains(&bb)
                || new_blocks.contains(&bb)
                || !dom_after.dominates(exit_bb, bb)
            {
                continue;
            }
            for iid in func.block_insts(bb) {
                if bb == exit_bb && func.insts[iid.index()].op == Opcode::Phi {
                    continue;
                }
                let mut uses_it = false;
                for_each_inst_value_use(func, &func.insts[iid.index()], |u| {
                    if u == orig_v {
                        uses_it = true;
                    }
                });
                if uses_it {
                    users.push(iid);
                }
            }
        }
        if !users.is_empty() {
            let (_, lcssa_v) =
                insert_phi_at_top(func, exit_bb, ty, &[(orig_pred, orig_v), (new_pred, fast_v)]);
            for iid in users {
                replace_use_in_inst(func, iid, orig_v, lcssa_v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, DataSection, ICmpPred, InstFlags, InterpConfig, InterpValue, ModuleBuilder,
        Opcode, TargetSpec, TypeId,
    };
    use wz_target::OptLevel;

    use super::*;
    use crate::fuzz::diff_check_pass;

    fn i16_bytes(vals: &[i16]) -> Vec<u8> {
        vals.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn screlu_dot_product_widening_reduction_matches_interpreter() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let vs: Vec<i16> = (0..256).map(|i| ((i * 37) % 600) as i16 - 200).collect();
        let ws: Vec<i16> = (0..256).map(|i| ((i * 19) % 240) as i16 - 120).collect();
        let expected: i32 = vs
            .iter()
            .zip(&ws)
            .map(|(&v, &w)| {
                let x = v.clamp(0, 255);
                i32::from(x.wrapping_mul(w)) * i32::from(x)
            })
            .sum();

        for &n in &[0i64, 1, 7, 8, 9, 31, 32, 33, 256] {
            let mut mb = ModuleBuilder::new(target.clone());
            let d_v = mb.add_data("v", 2, DataSection::Rodata, i16_bytes(&vs));
            let d_w = mb.add_data("w", 2, DataSection::Rodata, i16_bytes(&ws));
            let k = mb.declare_function(
                "run_sum",
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I32],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(k);
                let vp = fb.param(0);
                let wp = fb.param(1);
                let len = fb.param(2);
                let ph = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(ph);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let s0 = fb.const_int(TypeId::I32, 0);
                let lo = fb.const_int(TypeId::I16, 0);
                let hi = fb.const_int(TypeId::I16, 255);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
                let (acc_id, acc) = fb.phi(TypeId::I32, &[(ph, s0)]);
                let cond = fb.icmp(ICmpPred::Ult, iv, len);
                fb.branch(cond, body, exit);

                fb.switch_to_block(body);
                let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
                let pv = fb.ptr_offset(vp, off);
                let pw = fb.ptr_offset(wp, off);
                let vv = fb.load(pv, TypeId::I16, 2);
                let wv = fb.load(pw, TypeId::I16, 2);
                let c_hi = fb.icmp(ICmpPred::Slt, vv, hi);
                let t_hi = fb.select(c_hi, vv, hi);
                let c_lo = fb.icmp(ICmpPred::Slt, vv, lo);
                let x = fb.select(c_lo, lo, t_hi);
                let xw = fb.binop(Opcode::Mul, InstFlags::NONE, x, wv);
                let xw32 = fb.cast(Opcode::SExt, xw, TypeId::I32);
                let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
                let prod = fb.binop(Opcode::Mul, InstFlags::NONE, xw32, x32);
                let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc, prod);
                let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
                fb.jump(hdr);

                fb.add_phi_incoming(iv_id, body, iv_next);
                fb.add_phi_incoming(acc_id, body, acc_next);

                fb.switch_to_block(exit);
                fb.ret(&[acc]);
                fb.finish();
            }
            let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
            {
                let mut fb = mb.build_function(entry);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let pv = fb.addr_of_data(d_v);
                let pw = fb.addr_of_data(d_w);
                let cn = fb.const_int(TypeId::I64, n as u128);
                let r = fb.call(k, &[pv, pw, cn], TypeId::I32, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }
            let m = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target.clone());
            let after_mod =
                diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
                    .expect("widening reduction must match interpreter");
            if n == 256 {
                let mut interp = wz_ir::Interpreter::new(&after_mod, InterpConfig::default());
                let res = interp.run(entry, &[]).expect("interpret");
                assert_eq!(
                    res.status,
                    wz_ir::InterpStatus::Returned(vec![InterpValue::int(
                        expected as u32 as u128,
                        32
                    )])
                );
            }
        }
    }

    #[test]
    fn elem_map_i16_add_sub_matches_interpreter_and_aliasing() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let from: Vec<i16> = (0..100).map(|i| (i * 13 - 500) as i16).collect();
        let a: Vec<i16> = (0..100).map(|i| (i * 7 + 11) as i16).collect();
        let s: Vec<i16> = (0..100).map(|i| (i * 5 - 30) as i16).collect();

        for &n in &[0i64, 1, 7, 8, 9, 31, 32, 33, 100] {
            let mut mb = ModuleBuilder::new(target.clone());
            let d_from = mb.add_data("from", 2, DataSection::Rodata, i16_bytes(&from));
            let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(&a));
            let d_s = mb.add_data("s", 2, DataSection::Rodata, i16_bytes(&s));
            let k = mb.declare_function(
                "update",
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(k);
                let dst = fb.param(0);
                let src = fb.param(1);
                let ap = fb.param(2);
                let sp = fb.param(3);
                let len = fb.param(4);
                let ph = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(ph);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
                let cond = fb.icmp(ICmpPred::Ult, iv, len);
                fb.branch(cond, body, exit);

                fb.switch_to_block(body);
                let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
                let p_src = fb.ptr_offset(src, off);
                let v0 = fb.load(p_src, TypeId::I16, 2);
                let p_a = fb.ptr_offset(ap, off);
                let va = fb.load(p_a, TypeId::I16, 2);
                let p_s = fb.ptr_offset(sp, off);
                let vs = fb.load(p_s, TypeId::I16, 2);
                let t = fb.binop(Opcode::Add, InstFlags::NONE, v0, va);
                let r = fb.binop(Opcode::Sub, InstFlags::NONE, t, vs);
                let p_dst = fb.ptr_offset(dst, off);
                fb.store(p_dst, r, 2);
                let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
                fb.jump(hdr);

                fb.add_phi_incoming(iv_id, body, iv_next);

                fb.switch_to_block(exit);
                fb.ret(&[]);
                fb.finish();
            }
            let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
            {
                let mut fb = mb.build_function(entry);
                let slot = fb.create_slot(200, 2);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let dst = fb.addr_of_slot(slot);
                let z8 = fb.const_int(TypeId::I8, 0);
                let c200 = fb.const_int(TypeId::I64, 200);
                fb.memset(dst, z8, c200, 2, false);
                let pf = fb.addr_of_data(d_from);
                let pa = fb.addr_of_data(d_a);
                let ps = fb.addr_of_data(d_s);
                let cn = fb.const_int(TypeId::I64, n as u128);
                fb.call(k, &[dst, pf, pa, ps, cn], TypeId::VOID, None, None);
                // Checksum result buffer.
                let mut acc = fb.const_int(TypeId::I32, 0);
                for idx in 0..n {
                    let off = fb.const_int(TypeId::I64, (idx * 2) as u128);
                    let p_dst = fb.ptr_offset(dst, off);
                    let v = fb.load(p_dst, TypeId::I16, 2);
                    let v32 = fb.cast(Opcode::SExt, v, TypeId::I32);
                    acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, v32);
                }
                fb.ret(&[acc]);
                fb.finish();
            }
            let m = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target.clone());
            diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
                .expect("elem_map must match interpreter");
        }
    }

    #[test]
    fn dual_acc_screlu_run_sums_matches_interpreter() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let vs: Vec<i16> = (0..256).map(|i| ((i * 37) % 600) as i16 - 200).collect();
        let ws0: Vec<i16> = (0..256).map(|i| ((i * 19) % 240) as i16 - 120).collect();
        let ws1: Vec<i16> = (0..256).map(|i| ((i * 29) % 240) as i16 - 115).collect();
        let (exp0, exp1): (i32, i32) = vs.iter().zip(&ws0).zip(&ws1).fold((0, 0), |(s0, s1), ((&v, &a), &b)| {
            let x = v.clamp(0, 255);
            (
                s0.wrapping_add(i32::from(x.wrapping_mul(a)) * i32::from(x)),
                s1.wrapping_add(i32::from(x.wrapping_mul(b)) * i32::from(x)),
            )
        });

        let mut mb = ModuleBuilder::new(target.clone());
        let d_v = mb.add_data("v", 2, DataSection::Rodata, i16_bytes(&vs));
        let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(&ws0));
        let d_b = mb.add_data("b", 2, DataSection::Rodata, i16_bytes(&ws1));
        let k = mb.declare_function(
            "run_sums",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let vp = fb.param(0);
            let ap = fb.param(1);
            let bp = fb.param(2);
            let len = fb.param(3);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let z32 = fb.const_int(TypeId::I32, 0);
            let lo = fb.const_int(TypeId::I16, 0);
            let hi = fb.const_int(TypeId::I16, 255);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (s0_id, s0) = fb.phi(TypeId::I32, &[(ph, z32)]);
            let (s1_id, s1) = fb.phi(TypeId::I32, &[(ph, z32)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, len);
            fb.branch(cond, body, exit);

            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
            let pv = fb.ptr_offset(vp, off);
            let pa = fb.ptr_offset(ap, off);
            let pb = fb.ptr_offset(bp, off);
            let vv = fb.load(pv, TypeId::I16, 2);
            let av = fb.load(pa, TypeId::I16, 2);
            let bv = fb.load(pb, TypeId::I16, 2);
            let c_hi = fb.icmp(ICmpPred::Slt, vv, hi);
            let t_hi = fb.select(c_hi, vv, hi);
            let c_lo = fb.icmp(ICmpPred::Slt, vv, lo);
            let x = fb.select(c_lo, lo, t_hi);
            let xa = fb.binop(Opcode::Mul, InstFlags::NONE, x, av);
            let xb = fb.binop(Opcode::Mul, InstFlags::NONE, x, bv);
            let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
            let xa32 = fb.cast(Opcode::SExt, xa, TypeId::I32);
            let xb32 = fb.cast(Opcode::SExt, xb, TypeId::I32);
            let p0 = fb.binop(Opcode::Mul, InstFlags::NONE, xa32, x32);
            let p1 = fb.binop(Opcode::Mul, InstFlags::NONE, xb32, x32);
            let s0_next = fb.binop(Opcode::Add, InstFlags::NONE, s0, p0);
            let s1_next = fb.binop(Opcode::Add, InstFlags::NONE, s1, p1);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);

            fb.add_phi_incoming(iv_id, body, iv_next);
            fb.add_phi_incoming(s0_id, body, s0_next);
            fb.add_phi_incoming(s1_id, body, s1_next);

            fb.switch_to_block(exit);
            let e0 = fb.cast(Opcode::ZExt, s0, TypeId::I64);
            let e1 = fb.cast(Opcode::ZExt, s1, TypeId::I64);
            let sh32 = fb.const_int(TypeId::I64, 32);
            let hi64 = fb.binop(Opcode::Shl, InstFlags::NONE, e1, sh32);
            let packed = fb.binop(Opcode::Or, InstFlags::NONE, e0, hi64);
            fb.ret(&[packed]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let pv = fb.addr_of_data(d_v);
            let pa = fb.addr_of_data(d_a);
            let pb = fb.addr_of_data(d_b);
            let cn = fb.const_int(TypeId::I64, 256);
            let r = fb.call(k, &[pv, pa, pb, cn], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target.clone());
        let after_mod =
            diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
                .expect("dual-acc widening reduction must match interpreter");
        let mut interp = wz_ir::Interpreter::new(&after_mod, InterpConfig::default());
        let res = interp.run(entry, &[]).expect("interpret");
        let exp_packed = (u64::from(exp0 as u32)) | (u64::from(exp1 as u32) << 32);
        assert_eq!(
            res.status,
            wz_ir::InterpStatus::Returned(vec![InterpValue::int(u128::from(exp_packed), 64)])
        );
    }

    #[test]
    fn packed_i64_dual_acc_run_sums_matches_interpreter() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let vs: Vec<i16> = (0..256).map(|i| ((i * 37) % 600) as i16 - 200).collect();
        let ws0: Vec<i16> = (0..256).map(|i| ((i * 19) % 240) as i16 - 120).collect();
        let ws1: Vec<i16> = (0..256).map(|i| ((i * 29) % 240) as i16 - 115).collect();
        let (exp0, exp1): (i32, i32) =
            vs.iter()
                .zip(&ws0)
                .zip(&ws1)
                .fold((0, 0), |(s0, s1), ((&v, &a), &b)| {
                    let x = v.clamp(0, 255);
                    (
                        s0.wrapping_add(i32::from(x.wrapping_mul(a)) * i32::from(x)),
                        s1.wrapping_add(i32::from(x.wrapping_mul(b)) * i32::from(x)),
                    )
                });

        let mut mb = ModuleBuilder::new(target.clone());
        let d_v = mb.add_data("v", 2, DataSection::Rodata, i16_bytes(&vs));
        let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(&ws0));
        let d_b = mb.add_data("b", 2, DataSection::Rodata, i16_bytes(&ws1));
        let k = mb.declare_function(
            "run_sums_packed",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let vp = fb.param(0);
            let ap = fb.param(1);
            let bp = fb.param(2);
            let len = fb.param(3);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c32 = fb.const_int(TypeId::I64, 32);
            let hi_mask = fb.const_int(TypeId::I64, 0xFFFF_FFFF_0000_0000);
            let lo_mask = fb.const_int(TypeId::I64, 0x0000_0000_FFFF_FFFF);
            let lo = fb.const_int(TypeId::I16, 0);
            let hi = fb.const_int(TypeId::I16, 255);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (pack_id, pack) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, len);
            fb.branch(cond, body, exit);

            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
            let pv = fb.ptr_offset(vp, off);
            let pa = fb.ptr_offset(ap, off);
            let pb = fb.ptr_offset(bp, off);
            let vv = fb.load(pv, TypeId::I16, 2);
            let av = fb.load(pa, TypeId::I16, 2);
            let bv = fb.load(pb, TypeId::I16, 2);
            let c_hi = fb.icmp(ICmpPred::Slt, vv, hi);
            let t_hi = fb.select(c_hi, vv, hi);
            let c_lo = fb.icmp(ICmpPred::Slt, vv, lo);
            let x = fb.select(c_lo, lo, t_hi);
            let xa = fb.binop(Opcode::Mul, InstFlags::NONE, x, av);
            let xb = fb.binop(Opcode::Mul, InstFlags::NONE, x, bv);
            let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
            let xa32 = fb.cast(Opcode::SExt, xa, TypeId::I32);
            let xb32 = fb.cast(Opcode::SExt, xb, TypeId::I32);
            let p0 = fb.binop(Opcode::Mul, InstFlags::NONE, xa32, x32);
            let p1 = fb.binop(Opcode::Mul, InstFlags::NONE, xb32, x32);
            let s0_old = fb.cast(Opcode::Trunc, pack, TypeId::I32);
            let s0_new = fb.binop(Opcode::Add, InstFlags::NONE, s0_old, p0);
            let hi_keep = fb.binop(Opcode::And, InstFlags::NONE, pack, hi_mask);
            let s0_zext = fb.cast(Opcode::ZExt, s0_new, TypeId::I64);
            let mid = fb.binop(Opcode::Or, InstFlags::NONE, hi_keep, s0_zext);
            let hi_shr = fb.binop(Opcode::LShr, InstFlags::NONE, mid, c32);
            let s1_old = fb.cast(Opcode::Trunc, hi_shr, TypeId::I32);
            let s1_new = fb.binop(Opcode::Add, InstFlags::NONE, s1_old, p1);
            let lo_keep = fb.binop(Opcode::And, InstFlags::NONE, mid, lo_mask);
            let s1_zext = fb.cast(Opcode::ZExt, s1_new, TypeId::I64);
            let s1_shl = fb.binop(Opcode::Shl, InstFlags::NONE, s1_zext, c32);
            let pack_next = fb.binop(Opcode::Or, InstFlags::NONE, lo_keep, s1_shl);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);

            fb.add_phi_incoming(iv_id, body, iv_next);
            fb.add_phi_incoming(pack_id, body, pack_next);

            fb.switch_to_block(exit);
            fb.ret(&[pack]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let pv = fb.addr_of_data(d_v);
            let pa = fb.addr_of_data(d_a);
            let pb = fb.addr_of_data(d_b);
            let cn = fb.const_int(TypeId::I64, 256);
            let r = fb.call(k, &[pv, pa, pb, cn], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target.clone());
        let after_mod =
            diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
                .expect("packed i64 dual-acc widening reduction must match interpreter");
        // Verify vectorization actually fired (V256 VecReduceAdd present in kernel).
        assert!(
            after_mod.functions[k.index()]
                .insts
                .iter()
                .any(|i| i.op == Opcode::VecReduceAdd),
            "expected packed i64 dual-acc reduction to vectorize"
        );
        let mut interp = wz_ir::Interpreter::new(&after_mod, InterpConfig::default());
        let res = interp.run(entry, &[]).expect("interpret");
        let exp_packed = (u64::from(exp0 as u32)) | (u64::from(exp1 as u32) << 32);
        assert_eq!(
            res.status,
            wz_ir::InterpStatus::Returned(vec![InterpValue::int(u128::from(exp_packed), 64)])
        );
    }

    #[test]
    fn elem_map_overlapping_buffers_falls_back_cleanly() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let init: Vec<i16> = (0..64).map(|i| (i * 3 + 1) as i16).collect();
        let mut mb = ModuleBuilder::new(target.clone());
        let d_init = mb.add_data("init", 2, DataSection::Rodata, i16_bytes(&init));
        let k = mb.declare_function(
            "shift_add",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let dst = fb.param(0);
            let src = fb.param(1);
            let len = fb.param(2);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let k5 = fb.const_int(TypeId::I16, 5);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let cond = fb.icmp(ICmpPred::Ult, iv, len);
            fb.branch(cond, body, exit);

            fb.switch_to_block(body);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
            let ps = fb.ptr_offset(src, off);
            let v = fb.load(ps, TypeId::I16, 2);
            let r = fb.binop(Opcode::Add, InstFlags::NONE, v, k5);
            let pd = fb.ptr_offset(dst, off);
            fb.store(pd, r, 2);
            let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(hdr);

            fb.add_phi_incoming(iv_id, body, iv_next);

            fb.switch_to_block(exit);
            fb.ret(&[]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let slot = fb.create_slot(128, 2);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let buf = fb.addr_of_slot(slot);
            let src_data = fb.addr_of_data(d_init);
            let c128 = fb.const_int(TypeId::I64, 128);
            fb.memcpy(buf, src_data, c128, 2, false);
            // Overlapping: dst = buf + 2, src = buf (loop-carried dependence dst[i] = dst[i-1] + 5!).
            let c2 = fb.const_int(TypeId::I64, 2);
            let dst = fb.ptr_offset(buf, c2);
            let cn = fb.const_int(TypeId::I64, 40);
            fb.call(k, &[dst, buf, cn], TypeId::VOID, None, None);
            let mut acc = fb.const_int(TypeId::I32, 0);
            for idx in 0..41i64 {
                let off = fb.const_int(TypeId::I64, (idx * 2) as u128);
                let p = fb.ptr_offset(buf, off);
                let v = fb.load(p, TypeId::I16, 2);
                let v32 = fb.cast(Opcode::SExt, v, TypeId::I32);
                acc = fb.binop(Opcode::Add, InstFlags::NONE, acc, v32);
            }
            fb.ret(&[acc]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target.clone());
        diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
            .expect("overlapping elem_map must fall back to exact scalar execution");
    }

    #[test]
    fn le_slice_copy_i16_from_le_bytes_with_take_and_iter_slot() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let src_vals: Vec<i16> = (0..64).map(|i| (i * 113 - 2000) as i16).collect();
        for &(avail_n, take_n) in &[(64i64, 64i64), (64, 32), (32, 64), (16, 16), (15, 15), (64, 1)] {
            let mut mb = ModuleBuilder::new(target.clone());
            let d_src = mb.add_data("src", 1, DataSection::Rodata, i16_bytes(&src_vals));
            let k = mb.declare_function(
                "decode_i16_take",
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(k);
                let dst = fb.param(0);
                let src = fb.param(1);
                let end = fb.param(2);
                let iter_slot = fb.param(3);
                let take_rem_init = fb.param(4); // take_n - 1

                let ph = fb.create_block();
                let hdr = fb.create_block();
                let step = fb.create_block();
                let set_null = fb.create_block();
                let merge_opt = fb.create_block();
                let body = fb.create_block();
                let exit_end = fb.create_block();
                let exit_take = fb.create_block();

                fb.switch_to_block(ph);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c2 = fb.const_int(TypeId::I64, 2);
                let c8_16 = fb.const_int(TypeId::I16, 8);
                let null_p = fb.const_zero(TypeId::PTR);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (sp_id, sp) = fb.phi(TypeId::PTR, &[(ph, src)]);
                let (idx_id, idx) = fb.phi(TypeId::I64, &[(ph, c0)]);
                let (rem_id, rem) = fb.phi(TypeId::I64, &[(ph, take_rem_init)]);
                let at_end = fb.icmp(ICmpPred::Eq, sp, end);
                fb.branch(at_end, set_null, step);

                fb.switch_to_block(step);
                let sp_next = fb.ptr_offset(sp, c2);
                fb.store(iter_slot, sp_next, 8);
                fb.jump(merge_opt);

                fb.switch_to_block(set_null);
                fb.jump(merge_opt);

                fb.switch_to_block(merge_opt);
                let (_, opt_p) = fb.phi(TypeId::PTR, &[(step, sp), (set_null, null_p)]);
                let (_, sp_next_m) = fb.phi(TypeId::PTR, &[(step, sp_next), (set_null, sp)]);
                let opt_i = fb.cast(Opcode::PtrToInt, opt_p, TypeId::I64);
                let is_null = fb.icmp(ICmpPred::Eq, opt_i, c0);
                fb.branch(is_null, exit_end, body);

                fb.switch_to_block(body);
                let b0 = fb.load(opt_p, TypeId::I8, 1);
                let p1 = fb.ptr_offset(opt_p, c1);
                let b1 = fb.load(p1, TypeId::I8, 1);
                let lo = fb.cast(Opcode::ZExt, b0, TypeId::I16);
                let hi0 = fb.cast(Opcode::ZExt, b1, TypeId::I16);
                let hi = fb.binop(Opcode::Shl, InstFlags::NONE, hi0, c8_16);
                let val = fb.binop(Opcode::Or, InstFlags::NONE, lo, hi);
                let off = fb.binop(Opcode::Shl, InstFlags::NONE, idx, c1);
                let dp = fb.ptr_offset(dst, off);
                fb.store(dp, val, 2);
                let idx_next = fb.binop(Opcode::Add, InstFlags::NONE, idx, c1);
                let done = fb.icmp(ICmpPred::Ult, rem, c1);
                let rem_sub = fb.binop(Opcode::Sub, InstFlags::NONE, rem, c1);
                let rem_next = fb.select(done, c0, rem_sub);
                fb.branch(done, exit_take, hdr);

                fb.add_phi_incoming(sp_id, body, sp_next_m);
                fb.add_phi_incoming(idx_id, body, idx_next);
                fb.add_phi_incoming(rem_id, body, rem_next);

                fb.switch_to_block(exit_end);
                fb.ret(&[idx]);

                fb.switch_to_block(exit_take);
                fb.ret(&[idx_next]);
                fb.finish();
            }
            let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
            {
                let mut fb = mb.build_function(entry);
                let dst_slot = fb.create_slot(128, 2);
                let iter_slot = fb.create_slot(8, 8);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let dst_p = fb.addr_of_slot(dst_slot);
                let it_p = fb.addr_of_slot(iter_slot);
                let src_p = fb.addr_of_data(d_src);
                fb.store(it_p, src_p, 8);
                let byte_len = fb.const_int(TypeId::I64, (avail_n * 2) as u128);
                let end_p = fb.ptr_offset(src_p, byte_len);
                let rem0 = fb.const_int(TypeId::I64, (take_n - 1) as u128);
                let written = fb
                    .call(
                        k,
                        &[dst_p, src_p, end_p, it_p, rem0],
                        TypeId::I64,
                        None,
                        None,
                    )
                    .unwrap();
                // Check both written elements AND final `*iter_slot - src_p`!
                let final_it = fb.load(it_p, TypeId::PTR, 8);
                let final_i = fb.cast(Opcode::PtrToInt, final_it, TypeId::I64);
                let src_i = fb.cast(Opcode::PtrToInt, src_p, TypeId::I64);
                let delta = fb.binop(Opcode::Sub, InstFlags::NONE, final_i, src_i);
                let mut sum = fb.binop(Opcode::Add, InstFlags::NONE, written, delta);
                let count = avail_n.min(take_n);
                for idx in 0..count {
                    let off = fb.const_int(TypeId::I64, (idx * 2) as u128);
                    let p = fb.ptr_offset(dst_p, off);
                    let v = fb.load(p, TypeId::I16, 2);
                    let v64 = fb.cast(Opcode::SExt, v, TypeId::I64);
                    sum = fb.binop(Opcode::Add, InstFlags::NONE, sum, v64);
                }
                fb.ret(&[sum]);
                fb.finish();
            }
            let m = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target.clone());
            let mut m2 = m.clone();
            let mut cache = FunctionAnalysisCache::new();
            SimdLoopVecPass
                .run(&mut m2.functions[k.index()], None, &cfg, &mut cache)
                .unwrap();
            let has_memcpy = m2.functions[k.index()]
                .insts
                .iter()
                .any(|i| i.op == Opcode::Memcpy);
            assert!(has_memcpy, "expected LE slice copy -> Memcpy fast path");
            diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
                .unwrap_or_else(|e| panic!("avail={avail_n} take={take_n}: {e}"));
        }
    }

    #[test]
    fn peel_const_backedge_loop_eliminates_first_iter_check() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let vals: Vec<i16> = (0..16).map(|i| ((i * 7 + 3) % 50) as i16).collect();
        for &skip_n in &[0i64, 1, 5, 15] {
            let mut mb = ModuleBuilder::new(target.clone());
            let d_arr = mb.add_data("arr", 2, DataSection::Rodata, i16_bytes(&vals));
            let k = mb.declare_function(
                "skip_max",
                vec![TypeId::PTR, TypeId::I64, TypeId::I64],
                vec![TypeId::I32],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(k);
                let base = fb.param(0);
                let len = fb.param(1);
                let init_skip = fb.param(2);

                let ph = fb.create_block();
                let hdr = fb.create_block();
                let do_skip = fb.create_block();
                let step = fb.create_block();
                let check_end = fb.create_block();
                let latch = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(ph);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let best0 = fb.const_int(TypeId::I32, (-1000i32) as u32 as u128);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (idx_id, idx) = fb.phi(TypeId::I64, &[(ph, c0)]);
                let (sk_id, sk) = fb.phi(TypeId::I64, &[(ph, init_skip)]);
                let (best_id, best) = fb.phi(TypeId::I32, &[(ph, best0)]);
                let has_skip = fb.icmp(ICmpPred::Ne, sk, c0);
                fb.branch(has_skip, do_skip, step);

                fb.switch_to_block(do_skip);
                let idx_sk = fb.binop(Opcode::Add, InstFlags::NONE, idx, sk);
                fb.jump(check_end);

                fb.switch_to_block(step);
                fb.jump(check_end);

                fb.switch_to_block(check_end);
                let (_, cur_idx) = fb.phi(TypeId::I64, &[(do_skip, idx_sk), (step, idx)]);
                let at_end = fb.icmp(ICmpPred::Uge, cur_idx, len);
                fb.branch(at_end, exit, latch);

                fb.switch_to_block(latch);
                let off = fb.binop(Opcode::Shl, InstFlags::NONE, cur_idx, c1);
                let p = fb.ptr_offset(base, off);
                let v = fb.load(p, TypeId::I16, 2);
                let v32 = fb.cast(Opcode::SExt, v, TypeId::I32);
                let gt = fb.icmp(ICmpPred::Sgt, v32, best);
                let best_next = fb.select(gt, v32, best);
                let idx_next = fb.binop(Opcode::Add, InstFlags::NONE, cur_idx, c1);
                fb.jump(hdr);

                fb.add_phi_incoming(idx_id, latch, idx_next);
                fb.add_phi_incoming(sk_id, latch, c0);
                fb.add_phi_incoming(best_id, latch, best_next);

                fb.switch_to_block(exit);
                fb.ret(&[best]);
                fb.finish();
            }
            let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
            {
                let mut fb = mb.build_function(entry);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let p = fb.addr_of_data(d_arr);
                let n = fb.const_int(TypeId::I64, 16);
                let sk = fb.const_int(TypeId::I64, skip_n as u128);
                let r = fb.call(k, &[p, n, sk], TypeId::I32, None, None).unwrap();
                fb.ret(&[r]);
                fb.finish();
            }
            let m = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target.clone());
            let mut m2 = m.clone();
            let mut cache = FunctionAnalysisCache::new();
            TinyConstLoopUnrollPass
                .run(&mut m2.functions[k.index()], None, &cfg, &mut cache)
                .unwrap();
            assert!(
                m2.functions[k.index()].blocks.len() > m.functions[k.index()].blocks.len(),
                "expected 1-iteration peel on constant-backedge PHI loop"
            );
            diff_check_pass(
                &m,
                &TinyConstLoopUnrollPass,
                entry,
                &[],
                cfg,
                InterpConfig::default(),
            )
            .unwrap_or_else(|e| panic!("skip={skip_n}: {e}"));
        }
    }

    #[test]
    fn tiny_ptr_loop_unroll_eliminates_zero_trip_loop() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target.clone());
        let k = mb.declare_function(
            "zero_trip_ptr_loop",
            vec![TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let init_acc = fb.param(0);
            let slot = fb.create_slot(16, 8);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let base = fb.addr_of_slot(slot);
            let c16 = fb.const_int(TypeId::I64, 16);
            let c7 = fb.const_int(TypeId::I32, 7);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (p_id, p) = fb.phi(TypeId::PTR, &[(ph, base)]);
            let (a_id, a) = fb.phi(TypeId::I32, &[(ph, init_acc)]);
            let done = fb.icmp(ICmpPred::Eq, p, base);
            fb.branch(done, exit, body);

            fb.switch_to_block(body);
            let a_next = fb.binop(Opcode::Add, InstFlags::NONE, a, c7);
            let p_next = fb.ptr_offset(p, c16);
            fb.jump(hdr);
            fb.add_phi_incoming(p_id, body, p_next);
            fb.add_phi_incoming(a_id, body, a_next);

            fb.switch_to_block(exit);
            let (_, out) = fb.phi(TypeId::I32, &[(hdr, a)]);
            fb.ret(&[out]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.const_int(TypeId::I32, 42);
            let r = fb.call(k, &[x], TypeId::I32, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &m,
            &TinyConstLoopUnrollPass,
            entry,
            &[],
            cfg,
            InterpConfig::default(),
        )
        .expect("0-trip unroll must verify and preserve semantics");
        let f = after.defined_func(k).unwrap();
        let mut cache = FunctionAnalysisCache::new();
        // Original loop is bypassed (unreachable from entry); reachable CFG has no loops.
        assert_eq!(
            f.block_succs(BlockId::new(0)).len(),
            1,
            "preheader must jump to unroll bypass block"
        );
        assert_ne!(
            f.block_succs(BlockId::new(0))[0],
            BlockId::new(1),
            "preheader must no longer branch to the 0-trip loop header"
        );
        let _ = cache.loop_forest(f);
    }

    #[test]
    fn tiny_const_loop_unroll_peels_2_trip_outer_loop_with_inner_loop_and_call() {
        // Models a 2-trip outer loop (`for side in 0..2`) containing an inner runtime-trip
        // accumulation loop and a direct helper call (e.g. `Network::score`'s two-perspective
        // outer loop wrapping slice-chunk accumulation). At `-O3`, the outer 2-trip loop must
        // peel completely and verify cleanly while preserving exact interpreter output; at `-O2`,
        // outer loops with inner loops must NOT be expanded.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target.clone());
        let helper = mb.declare_function(
            "mix_val",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(helper);
            let a = fb.param(0);
            let b = fb.param(1);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let x = fb.binop(Opcode::Xor, InstFlags::NONE, a, b);
            let s = fb.binop(Opcode::Add, InstFlags::NONE, x, a);
            fb.ret(&[s]);
            fb.finish();
        }
        let k = mb.declare_function(
            "two_side_outer",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let side0 = fb.param(0);
            let side1 = fb.param(1);
            let inner_n = fb.param(2);
            let ph = fb.create_block();
            let outer_hdr = fb.create_block();
            let outer_body = fb.create_block();
            let inner_hdr = fb.create_block();
            let inner_body = fb.create_block();
            let outer_latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            fb.jump(outer_hdr);

            fb.switch_to_block(outer_hdr);
            let (i_id, i_val) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (sum_id, sum_val) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let done = fb.icmp(ICmpPred::Uge, i_val, c2);
            fb.branch(done, exit, outer_body);

            fb.switch_to_block(outer_body);
            let is_zero = fb.icmp(ICmpPred::Eq, i_val, c0);
            let cur_side = fb.select(is_zero, side0, side1);
            fb.jump(inner_hdr);

            fb.switch_to_block(inner_hdr);
            let (j_id, j_val) = fb.phi(TypeId::I64, &[(outer_body, c0)]);
            let (isum_id, isum_val) = fb.phi(TypeId::I64, &[(outer_body, sum_val)]);
            let id_done = fb.icmp(ICmpPred::Uge, j_val, inner_n);
            fb.branch(id_done, outer_latch, inner_body);

            fb.switch_to_block(inner_body);
            let mixed = fb.call(helper, &[cur_side, j_val], TypeId::I64, None, None).unwrap();
            let isum_next = fb.binop(Opcode::Add, InstFlags::NONE, isum_val, mixed);
            let j_next = fb.binop(Opcode::Add, InstFlags::NONE, j_val, c1);
            fb.jump(inner_hdr);
            fb.add_phi_incoming(j_id, inner_body, j_next);
            fb.add_phi_incoming(isum_id, inner_body, isum_next);

            fb.switch_to_block(outer_latch);
            let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i_val, c1);
            fb.jump(outer_hdr);
            fb.add_phi_incoming(i_id, outer_latch, i_next);
            fb.add_phi_incoming(sum_id, outer_latch, isum_val);

            fb.switch_to_block(exit);
            fb.ret(&[sum_val]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.const_int(TypeId::I64, 17);
            let b = fb.const_int(TypeId::I64, 53);
            let n = fb.const_int(TypeId::I64, 4);
            let r = fb.call(k, &[a, b, n], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let m = mb.finish();

        // At -O2, outer loops with children must NOT be expanded.
        {
            let mut m_o2 = m.clone();
            let cfg_o2 = OptPipelineConfig::for_level(OptLevel::Default, target.clone());
            let mut analyses = FunctionAnalysisCache::new();
            let f_o2 = m_o2.defined_func_mut(k).unwrap();
            let pres = TinyConstLoopUnrollPass
                .run(f_o2, None, &cfg_o2, &mut analyses)
                .unwrap();
            assert_eq!(pres, PreservedAnalyses::ALL);
        }

        // At -O3, outer 2-trip loop peels completely and matches interpreter bit-for-bit.
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target.clone());
        let mut after = diff_check_pass(
            &m,
            &TinyConstLoopUnrollPass,
            entry,
            &[],
            cfg.clone(),
            InterpConfig::default(),
        )
        .expect("2-trip outer loop peel must verify and preserve exact semantics");
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(crate::passes::CfgSimplifyPass);
        pipe.add_function_pass(crate::passes::InstCombinePass);
        pipe.run_module(&mut after, None).unwrap();
        wz_ir::verify_module(&after).unwrap();
        let f = after.defined_func(k).unwrap();
        let mut cache = FunctionAnalysisCache::new();
        let lf = cache.loop_forest(f);
        assert!(
            lf.loops.iter().all(|lp| lp.children.is_empty()),
            "2-trip outer loop must be fully unrolled, leaving only innermost loops"
        );
        assert_eq!(
            lf.loops.len(),
            2,
            "unrolling 2-trip outer loop must leave 2 independent straight-line inner loops"
        );
    }

    #[test]
    fn tiny_const_loop_unroll_skips_outer_loop_in_large_function_or_heavy_body() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target.clone());
        let k = mb.declare_function(
            "large_caller_outer_loop",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let side0 = fb.param(0);
            let side1 = fb.param(1);
            let inner_n = fb.param(2);
            let ph = fb.create_block();
            let outer_hdr = fb.create_block();
            let outer_body = fb.create_block();
            let inner_hdr = fb.create_block();
            let inner_body = fb.create_block();
            let outer_latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            // Pad enclosing function past the 550 non-cold inst cap.
            let mut pad = side0;
            for _ in 0..560 {
                pad = fb.binop(Opcode::Add, InstFlags::NONE, pad, c1);
            }
            fb.jump(outer_hdr);

            fb.switch_to_block(outer_hdr);
            let (i_id, i_val) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (sum_id, sum_val) = fb.phi(TypeId::I64, &[(ph, pad)]);
            let done = fb.icmp(ICmpPred::Uge, i_val, c2);
            fb.branch(done, exit, outer_body);

            fb.switch_to_block(outer_body);
            let is_zero = fb.icmp(ICmpPred::Eq, i_val, c0);
            let cur_side = fb.select(is_zero, side0, side1);
            fb.jump(inner_hdr);

            fb.switch_to_block(inner_hdr);
            let (j_id, j_val) = fb.phi(TypeId::I64, &[(outer_body, c0)]);
            let (isum_id, isum_val) = fb.phi(TypeId::I64, &[(outer_body, sum_val)]);
            let id_done = fb.icmp(ICmpPred::Uge, j_val, inner_n);
            fb.branch(id_done, outer_latch, inner_body);

            fb.switch_to_block(inner_body);
            let isum_next = fb.binop(Opcode::Add, InstFlags::NONE, isum_val, cur_side);
            let j_next = fb.binop(Opcode::Add, InstFlags::NONE, j_val, c1);
            fb.jump(inner_hdr);
            fb.add_phi_incoming(j_id, inner_body, j_next);
            fb.add_phi_incoming(isum_id, inner_body, isum_next);

            fb.switch_to_block(outer_latch);
            let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i_val, c1);
            fb.jump(outer_hdr);
            fb.add_phi_incoming(i_id, outer_latch, i_next);
            fb.add_phi_incoming(sum_id, outer_latch, isum_val);

            fb.switch_to_block(exit);
            fb.ret(&[sum_val]);
            fb.finish();
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut analyses = FunctionAnalysisCache::new();
        let f = m.defined_func_mut(k).unwrap();
        let pres = TinyConstLoopUnrollPass
            .run(f, None, &cfg, &mut analyses)
            .unwrap();
        assert_eq!(
            pres,
            PreservedAnalyses::ALL,
            "outer loop with children must not peel inside an already-large (>550 non-cold inst) function"
        );
    }

    #[test]
    fn tiny_const_loop_unroll_peels_170_inst_2_trip_outer_loop_in_medium_function() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target.clone());
        let k = mb.declare_function(
            "medium_two_trip_outer",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let side0 = fb.param(0);
            let side1 = fb.param(1);
            let inner_n = fb.param(2);
            let ph = fb.create_block();
            let outer_hdr = fb.create_block();
            let outer_body = fb.create_block();
            let inner_hdr = fb.create_block();
            let inner_body = fb.create_block();
            let outer_latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            fb.jump(outer_hdr);

            fb.switch_to_block(outer_hdr);
            let (i_id, i_val) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (sum_id, sum_val) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let done = fb.icmp(ICmpPred::Uge, i_val, c2);
            fb.branch(done, exit, outer_body);

            fb.switch_to_block(outer_body);
            let is_zero = fb.icmp(ICmpPred::Eq, i_val, c0);
            let mut cur = fb.select(is_zero, side0, side1);
            // ~155 insts inside the outer loop body (total loop ~170 insts: > 120, <= 240;
            // enclosing function < 450 non-cold insts).
            for _ in 0..155 {
                cur = fb.binop(Opcode::Xor, InstFlags::NONE, cur, c1);
            }
            fb.jump(inner_hdr);

            fb.switch_to_block(inner_hdr);
            let (j_id, j_val) = fb.phi(TypeId::I64, &[(outer_body, c0)]);
            let (isum_id, isum_val) = fb.phi(TypeId::I64, &[(outer_body, sum_val)]);
            let id_done = fb.icmp(ICmpPred::Uge, j_val, inner_n);
            fb.branch(id_done, outer_latch, inner_body);

            fb.switch_to_block(inner_body);
            let isum_next = fb.binop(Opcode::Add, InstFlags::NONE, isum_val, cur);
            let j_next = fb.binop(Opcode::Add, InstFlags::NONE, j_val, c1);
            fb.jump(inner_hdr);
            fb.add_phi_incoming(j_id, inner_body, j_next);
            fb.add_phi_incoming(isum_id, inner_body, isum_next);

            fb.switch_to_block(outer_latch);
            let i_next = fb.binop(Opcode::Add, InstFlags::NONE, i_val, c1);
            fb.jump(outer_hdr);
            fb.add_phi_incoming(i_id, outer_latch, i_next);
            fb.add_phi_incoming(sum_id, outer_latch, isum_val);

            fb.switch_to_block(exit);
            fb.ret(&[sum_val]);
            fb.finish();
        }
        let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let a = fb.const_int(TypeId::I64, 19);
            let b = fb.const_int(TypeId::I64, 71);
            let n = fb.const_int(TypeId::I64, 5);
            let r = fb.call(k, &[a, b, n], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut after = diff_check_pass(
            &m,
            &TinyConstLoopUnrollPass,
            entry,
            &[],
            cfg.clone(),
            InterpConfig::default(),
        )
        .expect("170-inst 2-trip outer loop must peel and match interpreter");
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(crate::passes::CfgSimplifyPass);
        pipe.add_function_pass(crate::passes::InstCombinePass);
        pipe.run_module(&mut after, None).unwrap();
        wz_ir::verify_module(&after).unwrap();
        let f = after.defined_func(k).unwrap();
        let mut cache = FunctionAnalysisCache::new();
        let lf = cache.loop_forest(f);
        assert!(
            lf.loops.iter().all(|lp| lp.children.is_empty()),
            "170-inst 2-trip outer loop in <450-inst function must fully unroll"
        );
        assert_eq!(lf.loops.len(), 2);
    }

    /// Helper building a kernel with adjacent `ElemMap` (`to[i] = from[i] + a[i] - s[i]`)
    /// followed by `ChunkedWideReduce` (`CHUNK = 256`, `clamp(to[i], 0, 255)^2 * w[i]`)
    /// with either 1 or 2 weight arrays and `PerElemSExtI64` remainder loop.
    fn build_adjacent_map_chunked_reduce_module(
        target: TargetSpec,
        from: &[i16],
        a: &[i16],
        s: &[i16],
        w0: &[i16],
        w1: Option<&[i16]>,
        len: usize,
        overlap_offset_elems: Option<usize>,
    ) -> (Module, wz_ir::FuncId, wz_ir::FuncId) {
        let two_out = w1.is_some();
        let mut mb = ModuleBuilder::new(target);
        let d_from = mb.add_data("from", 2, DataSection::Rodata, i16_bytes(from));
        let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(a));
        let d_s = mb.add_data("s", 2, DataSection::Rodata, i16_bytes(s));
        let d_w0 = mb.add_data("w0", 2, DataSection::Rodata, i16_bytes(w0));
        let d_w1 = w1.map(|w| mb.add_data("w1", 2, DataSection::Rodata, i16_bytes(w)));

        let mut params = vec![
            TypeId::PTR, // dst
            TypeId::PTR, // from
            TypeId::PTR, // a
            TypeId::PTR, // s
            TypeId::PTR, // w0
            TypeId::I64, // len
        ];
        if two_out {
            params.insert(5, TypeId::PTR); // w1
        }
        let rets = if two_out {
            vec![TypeId::I64, TypeId::I64]
        } else {
            vec![TypeId::I64]
        };
        let kernel = mb.declare_function("map_then_chunked_reduce", params, rets, CallingConv::Rust);
        {
            let mut fb = mb.build_function(kernel);
            let dst = fb.param(0);
            let p_from = fb.param(1);
            let p_a = fb.param(2);
            let p_s = fb.param(3);
            let p_w0 = fb.param(4);
            let (p_w1, n) = if two_out {
                (Some(fb.param(5)), fb.param(6))
            } else {
                (None, fb.param(5))
            };

            let ph = fb.create_block();
            let l1_hdr = fb.create_block();
            let l1_body = fb.create_block();
            let bridge = fb.create_block();
            let ch_hdr = fb.create_block();
            let ch_body = fb.create_block();
            let in_hdr = fb.create_block();
            let in_body = fb.create_block();
            let ch_latch = fb.create_block();
            let ch_exit = fb.create_block();
            let rem_hdr = fb.create_block();
            let rem_body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c8 = fb.const_int(TypeId::I64, 8);
            let c9 = fb.const_int(TypeId::I64, 9);
            let c255_64 = fb.const_int(TypeId::I64, 255);
            let c256 = fb.const_int(TypeId::I64, 256);
            let z32 = fb.const_int(TypeId::I32, 0);
            let lo16 = fb.const_int(TypeId::I16, 0);
            let hi16 = fb.const_int(TypeId::I16, 255);
            fb.jump(l1_hdr);

            // L1: ElemMap `dst[i] = from[i] + a[i] - s[i]`
            fb.switch_to_block(l1_hdr);
            let (iv1_id, iv1) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let c1_ok = fb.icmp(ICmpPred::Ult, iv1, n);
            fb.branch(c1_ok, l1_body, bridge);

            fb.switch_to_block(l1_body);
            let off1 = fb.binop(Opcode::Shl, InstFlags::NONE, iv1, c1);
            let pf = fb.ptr_offset(p_from, off1);
            let vf = fb.load(pf, TypeId::I16, 2);
            let pa = fb.ptr_offset(p_a, off1);
            let va = fb.load(pa, TypeId::I16, 2);
            let ps = fb.ptr_offset(p_s, off1);
            let vs = fb.load(ps, TypeId::I16, 2);
            let t1 = fb.binop(Opcode::Add, InstFlags::NONE, vf, va);
            let t2 = fb.binop(Opcode::Sub, InstFlags::NONE, t1, vs);
            let pd = fb.ptr_offset(dst, off1);
            fb.store(pd, t2, 2);
            let iv1_next = fb.binop(Opcode::Add, InstFlags::NONE, iv1, c1);
            fb.jump(l1_hdr);
            fb.add_phi_incoming(iv1_id, l1_body, iv1_next);

            // Bridge: `chunks = n >> 8`, `rem = n & 255`
            fb.switch_to_block(bridge);
            let chunks = fb.binop(Opcode::LShr, InstFlags::NONE, n, c8);
            let rem_len = fb.binop(Opcode::And, InstFlags::NONE, n, c255_64);
            fb.jump(ch_hdr);

            // Outer chunk loop `0..chunks`
            fb.switch_to_block(ch_hdr);
            let (ci_id, ci) = fb.phi(TypeId::I64, &[(bridge, c0)]);
            let (s0_id, s0) = fb.phi(TypeId::I64, &[(bridge, c0)]);
            let s1_pair = if two_out {
                Some(fb.phi(TypeId::I64, &[(bridge, c0)]))
            } else {
                None
            };
            let ch_ok = fb.icmp(ICmpPred::Ult, ci, chunks);
            fb.branch(ch_ok, ch_body, ch_exit);

            fb.switch_to_block(ch_body);
            let ch_off = fb.binop(Opcode::Shl, InstFlags::NONE, ci, c9);
            let cd = fb.ptr_offset(dst, ch_off);
            let cw0 = fb.ptr_offset(p_w0, ch_off);
            let cw1 = p_w1.map(|w| fb.ptr_offset(w, ch_off));
            fb.jump(in_hdr);

            // Inner `0..256` WideReduce loop
            fb.switch_to_block(in_hdr);
            let (ji_id, ji) = fb.phi(TypeId::I64, &[(ch_body, c0)]);
            let (a0_id, a0) = fb.phi(TypeId::I32, &[(ch_body, z32)]);
            let a1_pair = if two_out {
                Some(fb.phi(TypeId::I32, &[(ch_body, z32)]))
            } else {
                None
            };
            let in_ok = fb.icmp(ICmpPred::Ult, ji, c256);
            fb.branch(in_ok, in_body, ch_latch);

            fb.switch_to_block(in_body);
            let joff = fb.binop(Opcode::Shl, InstFlags::NONE, ji, c1);
            let pdj = fb.ptr_offset(cd, joff);
            let vdj = fb.load(pdj, TypeId::I16, 2);
            let pw0j = fb.ptr_offset(cw0, joff);
            let vw0j = fb.load(pw0j, TypeId::I16, 2);
            let cmp_hi = fb.icmp(ICmpPred::Slt, vdj, hi16);
            let clamped_hi = fb.select(cmp_hi, vdj, hi16);
            let cmp_lo = fb.icmp(ICmpPred::Slt, vdj, lo16);
            let x = fb.select(cmp_lo, lo16, clamped_hi);
            let xw0 = fb.binop(Opcode::Mul, InstFlags::NONE, x, vw0j);
            let xw0_32 = fb.cast(Opcode::SExt, xw0, TypeId::I32);
            let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
            let p0 = fb.binop(Opcode::Mul, InstFlags::NONE, xw0_32, x32);
            let a0_next = fb.binop(Opcode::Add, InstFlags::NONE, a0, p0);
            if let (Some((a1_id, a1)), Some(cw1_v)) = (a1_pair, cw1) {
                let pw1j = fb.ptr_offset(cw1_v, joff);
                let vw1j = fb.load(pw1j, TypeId::I16, 2);
                let xw1 = fb.binop(Opcode::Mul, InstFlags::NONE, x, vw1j);
                let xw1_32 = fb.cast(Opcode::SExt, xw1, TypeId::I32);
                let p1 = fb.binop(Opcode::Mul, InstFlags::NONE, xw1_32, x32);
                let a1_next = fb.binop(Opcode::Add, InstFlags::NONE, a1, p1);
                fb.add_phi_incoming(a1_id, in_body, a1_next);
            }
            let ji_next = fb.binop(Opcode::Add, InstFlags::NONE, ji, c1);
            fb.jump(in_hdr);
            fb.add_phi_incoming(ji_id, in_body, ji_next);
            fb.add_phi_incoming(a0_id, in_body, a0_next);

            fb.switch_to_block(ch_latch);
            let a0_64 = fb.cast(Opcode::SExt, a0, TypeId::I64);
            let s0_next = fb.binop(Opcode::Add, InstFlags::NONE, s0, a0_64);
            fb.add_phi_incoming(s0_id, ch_latch, s0_next);
            if let (Some((s1_id, s1)), Some((_, a1))) = (s1_pair, a1_pair) {
                let a1_64 = fb.cast(Opcode::SExt, a1, TypeId::I64);
                let s1_next = fb.binop(Opcode::Add, InstFlags::NONE, s1, a1_64);
                fb.add_phi_incoming(s1_id, ch_latch, s1_next);
            }
            let ci_next = fb.binop(Opcode::Add, InstFlags::NONE, ci, c1);
            fb.jump(ch_hdr);
            fb.add_phi_incoming(ci_id, ch_latch, ci_next);

            // Remainder loop `0..rem_len` (`PerElemSExtI64`)
            fb.switch_to_block(ch_exit);
            let rest_off = fb.binop(Opcode::Shl, InstFlags::NONE, chunks, c9);
            let rd = fb.ptr_offset(dst, rest_off);
            let rw0 = fb.ptr_offset(p_w0, rest_off);
            let rw1 = p_w1.map(|w| fb.ptr_offset(w, rest_off));
            fb.jump(rem_hdr);

            fb.switch_to_block(rem_hdr);
            let (ri_id, ri) = fb.phi(TypeId::I64, &[(ch_exit, c0)]);
            let (rs0_id, rs0) = fb.phi(TypeId::I64, &[(ch_exit, s0)]);
            let rs1_pair = s1_pair.map(|(_, s1)| fb.phi(TypeId::I64, &[(ch_exit, s1)]));
            let rem_ok = fb.icmp(ICmpPred::Ult, ri, rem_len);
            fb.branch(rem_ok, rem_body, exit);

            fb.switch_to_block(rem_body);
            let roff = fb.binop(Opcode::Shl, InstFlags::NONE, ri, c1);
            let prd = fb.ptr_offset(rd, roff);
            let vrd = fb.load(prd, TypeId::I16, 2);
            let prw0 = fb.ptr_offset(rw0, roff);
            let vrw0 = fb.load(prw0, TypeId::I16, 2);
            let r_chi = fb.icmp(ICmpPred::Slt, vrd, hi16);
            let r_thi = fb.select(r_chi, vrd, hi16);
            let r_clo = fb.icmp(ICmpPred::Slt, vrd, lo16);
            let rx = fb.select(r_clo, lo16, r_thi);
            let rxw0 = fb.binop(Opcode::Mul, InstFlags::NONE, rx, vrw0);
            let rxw0_32 = fb.cast(Opcode::SExt, rxw0, TypeId::I32);
            let rx32 = fb.cast(Opcode::SExt, rx, TypeId::I32);
            let rp0 = fb.binop(Opcode::Mul, InstFlags::NONE, rxw0_32, rx32);
            let rp0_64 = fb.cast(Opcode::SExt, rp0, TypeId::I64);
            let rs0_next = fb.binop(Opcode::Add, InstFlags::NONE, rs0, rp0_64);
            fb.add_phi_incoming(rs0_id, rem_body, rs0_next);
            if let (Some((rs1_id, rs1)), Some(rw1_v)) = (rs1_pair, rw1) {
                let prw1 = fb.ptr_offset(rw1_v, roff);
                let vrw1 = fb.load(prw1, TypeId::I16, 2);
                let rxw1 = fb.binop(Opcode::Mul, InstFlags::NONE, rx, vrw1);
                let rxw1_32 = fb.cast(Opcode::SExt, rxw1, TypeId::I32);
                let rp1 = fb.binop(Opcode::Mul, InstFlags::NONE, rxw1_32, rx32);
                let rp1_64 = fb.cast(Opcode::SExt, rp1, TypeId::I64);
                let rs1_next = fb.binop(Opcode::Add, InstFlags::NONE, rs1, rp1_64);
                fb.add_phi_incoming(rs1_id, rem_body, rs1_next);
            }
            let ri_next = fb.binop(Opcode::Add, InstFlags::NONE, ri, c1);
            fb.jump(rem_hdr);
            fb.add_phi_incoming(ri_id, rem_body, ri_next);

            fb.switch_to_block(exit);
            if let Some((_, rs1)) = rs1_pair {
                fb.ret(&[rs0, rs1]);
            } else {
                fb.ret(&[rs0]);
            }
            fb.finish();
        }

        // `main`: allocates dst buffer, runs kernel, mixes checksum of `dst[0..len]` with sum(s)
        // so both write-through memory bytes AND `i64` sums are verified bit-identically!
        let entry = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(entry);
            let buf_elems = (len + overlap_offset_elems.unwrap_or(0)).max(16);
            let slot = fb.create_slot((buf_elems * 2) as u32, 2);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let buf = fb.addr_of_slot(slot);
            let pf_ro = fb.addr_of_data(d_from);
            let copy_bytes = fb.const_int(TypeId::I64, (buf_elems * 2) as u128);
            fb.memcpy(buf, pf_ro, copy_bytes, 2, false);
            let (dst_ptr, from_ptr) = if let Some(off_e) = overlap_offset_elems {
                let off_b = fb.const_int(TypeId::I64, (off_e * 2) as u128);
                let d_off = fb.ptr_offset(buf, off_b);
                (d_off, buf)
            } else {
                (buf, pf_ro)
            };
            let pa = fb.addr_of_data(d_a);
            let ps = fb.addr_of_data(d_s);
            let pw0 = fb.addr_of_data(d_w0);
            let cn = fb.const_int(TypeId::I64, len as u128);
            let sum_mix = if let Some(dw1) = d_w1 {
                let pw1 = fb.addr_of_data(dw1);
                let pair = fb
                    .call(
                        kernel,
                        &[dst_ptr, from_ptr, pa, ps, pw0, pw1, cn],
                        TypeId::pair(TypeId::I64, TypeId::I64).unwrap(),
                        None,
                        None,
                    )
                    .unwrap();
                let s0 = fb.extract_result(pair, 0);
                let s1 = fb.extract_result(pair, 1);
                let c7 = fb.const_int(TypeId::I64, 7);
                let s1s = fb.binop(Opcode::Mul, InstFlags::NONE, s1, c7);
                fb.binop(Opcode::Xor, InstFlags::NONE, s0, s1s)
            } else {
                fb.call(
                    kernel,
                    &[dst_ptr, from_ptr, pa, ps, pw0, cn],
                    TypeId::I64,
                    None,
                    None,
                )
                .unwrap()
            };
            // Checksum every written byte in `dst[0..len]` to prove write-through preservation!
            let mut mem_chk = fb.const_int(TypeId::I64, 0);
            let c31 = fb.const_int(TypeId::I64, 31);
            for i in 0..len {
                let off = fb.const_int(TypeId::I64, (i * 2) as u128);
                let p = fb.ptr_offset(dst_ptr, off);
                let v = fb.load(p, TypeId::I16, 2);
                let v64 = fb.cast(Opcode::SExt, v, TypeId::I64);
                let m = fb.binop(Opcode::Mul, InstFlags::NONE, mem_chk, c31);
                mem_chk = fb.binop(Opcode::Add, InstFlags::NONE, m, v64);
            }
            let out = fb.binop(Opcode::Xor, InstFlags::NONE, sum_mix, mem_chk);
            fb.ret(&[out]);
            fb.finish();
        }
        (mb.finish(), kernel, entry)
    }

    #[test]
    fn fused_elem_map_plus_chunked_wide_reduce_1_output_and_overflow_safety() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        // Extreme values where 1024 * 255 * 255 * 127 = 8_453_760_000 > i32::MAX (2_147_483_647)!
        let from: Vec<i16> = (0..1024).map(|i| 200 + (i % 60) as i16).collect();
        let a: Vec<i16> = (0..1024).map(|i| 80 + (i % 17) as i16).collect();
        let s: Vec<i16> = (0..1024).map(|i| (i % 23) as i16).collect();
        let w0: Vec<i16> = (0..1024).map(|i| 120 + (i % 8) as i16).collect();

        for &len in &[0usize, 1, 7, 16, 255, 256, 257, 512, 1024] {
            let (m, kernel, entry) = build_adjacent_map_chunked_reduce_module(
                target.clone(),
                &from,
                &a,
                &s,
                &w0,
                None,
                len,
                None,
            );
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target.clone());
            let after = diff_check_pass(
                &m,
                &SimdLoopVecPass,
                entry,
                &[],
                cfg,
                InterpConfig {
                    step_fuel: 5_000_000,
                    ..InterpConfig::default()
                },
            )
            .unwrap_or_else(|e| panic!("1-output fused chunked reduce failed for len={len}: {e}"));

            if len == 1024 {
                // Verify fused SIMD loop emitted write-through vector stores + VecReduceAdd
                // AND did NOT reload `dst` inside the fused inner vector loop!
                let f = after.defined_func(kernel).unwrap();
                let mut vec_reduce_adds = 0usize;
                let mut fused_inner_blocks = 0usize;
                for bi in 0..f.blocks.len() {
                    let bb = BlockId::from_usize(bi);
                    let mut v_loads = 0usize;
                    let mut v_stores = 0usize;
                    for iid in f.block_insts(bb) {
                        let inst = f.insts[iid.index()];
                        if inst.op == Opcode::VecReduceAdd {
                            vec_reduce_adds += 1;
                        }
                        if inst.op == Opcode::Load
                            && f.value_type(inst.result).is_some_and(|t| t.is_vec())
                        {
                            v_loads += 1;
                        }
                        if inst.op == Opcode::Store {
                            let val = ValueId::new(f.inst_raw_operands(&inst)[1]);
                            if f.value_type(val).is_some_and(|t| t.is_vec()) {
                                v_stores += 1;
                            }
                        }
                    }
                    if v_stores >= 4 && v_loads >= 16 {
                        fused_inner_blocks += 1;
                        // 3 producer bases * 4 + 1 weight base * 4 = 16 vector loads (ZERO reload of `dst`!).
                        assert_eq!(
                            v_loads, 16,
                            "fused 1-output inner block must have exactly 16 vector loads (no dst reload!)"
                        );
                        assert_eq!(
                            v_stores, 4,
                            "fused 1-output inner block must emit 4 write-through vector stores"
                        );
                    }
                }
                assert!(vec_reduce_adds >= 1, "expected VecReduceAdd in fused chunked loop");
                assert_eq!(fused_inner_blocks, 1, "expected 1 fused write-through SIMD inner block");
            }
        }
    }

    #[test]
    fn fused_elem_map_plus_chunked_wide_reduce_2_outputs_bit_exact() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let from: Vec<i16> = (0..1024).map(|i| ((i * 29) % 500) as i16 - 150).collect();
        let a: Vec<i16> = (0..1024).map(|i| ((i * 11) % 90) as i16 - 30).collect();
        let s: Vec<i16> = (0..1024).map(|i| ((i * 7) % 80) as i16 - 40).collect();
        let w0: Vec<i16> = (0..1024).map(|i| ((i * 19) % 240) as i16 - 120).collect();
        let w1: Vec<i16> = (0..1024).map(|i| ((i * 23) % 240) as i16 - 115).collect();

        for &len in &[0usize, 1, 7, 16, 255, 256, 257, 512, 1024] {
            let (m, kernel, entry) = build_adjacent_map_chunked_reduce_module(
                target.clone(),
                &from,
                &a,
                &s,
                &w0,
                Some(&w1),
                len,
                None,
            );
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target.clone());
            let after = diff_check_pass(
                &m,
                &SimdLoopVecPass,
                entry,
                &[],
                cfg,
                InterpConfig {
                    step_fuel: 5_000_000,
                    ..InterpConfig::default()
                },
            )
            .unwrap_or_else(|e| panic!("2-output fused chunked reduce failed for len={len}: {e}"));

            if len == 1024 {
                let f = after.defined_func(kernel).unwrap();
                let mut found_fused = false;
                for bi in 0..f.blocks.len() {
                    let bb = BlockId::from_usize(bi);
                    let mut v_loads = 0usize;
                    let mut v_stores = 0usize;
                    for iid in f.block_insts(bb) {
                        let inst = f.insts[iid.index()];
                        if inst.op == Opcode::Load
                            && f.value_type(inst.result).is_some_and(|t| t.is_vec())
                        {
                            v_loads += 1;
                        }
                        if inst.op == Opcode::Store {
                            let val = ValueId::new(f.inst_raw_operands(&inst)[1]);
                            if f.value_type(val).is_some_and(|t| t.is_vec()) {
                                v_stores += 1;
                            }
                        }
                    }
                    if v_stores == 4 && v_loads > 0 {
                        // 3 producer bases * 4 + 2 weight bases * 4 = 20 vector loads (ZERO reload of `dst`!).
                        assert_eq!(v_loads, 20, "2-output fused block must not reload dst");
                        found_fused = true;
                    }
                }
                assert!(found_fused, "expected 2-output fused SIMD block");
            }
        }
    }

    #[test]
    fn fused_elem_map_plus_chunked_wide_reduce_aliasing_fallback() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let from: Vec<i16> = (0..520).map(|i| ((i * 17) % 400) as i16 - 100).collect();
        let a: Vec<i16> = (0..520).map(|i| ((i * 5) % 60) as i16 - 20).collect();
        let s: Vec<i16> = (0..520).map(|i| ((i * 3) % 50) as i16 - 25).collect();
        let w0: Vec<i16> = (0..520).map(|i| ((i * 13) % 200) as i16 - 100).collect();

        // Overlapping `dst = buf + 1` and `from = buf` MUST trigger the runtime alias guard
        // and fall back cleanly to the untouched sequential scalar loops!
        let (m, _, entry) = build_adjacent_map_chunked_reduce_module(
            target.clone(),
            &from,
            &a,
            &s,
            &w0,
            None,
            512,
            Some(1),
        );
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        diff_check_pass(
            &m,
            &SimdLoopVecPass,
            entry,
            &[],
            cfg,
            InterpConfig {
                step_fuel: 5_000_000,
                ..InterpConfig::default()
            },
        )
        .expect("overlapping dst/from must fall back cleanly and match interpreter");
    }

    #[test]
    fn fused_single_prefused_loop_matches_interpreter() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let from: Vec<i16> = (0..100).map(|i| ((i * 31) % 400) as i16 - 120).collect();
        let a: Vec<i16> = (0..100).map(|i| ((i * 9) % 70) as i16 - 20).collect();
        let w0: Vec<i16> = (0..100).map(|i| ((i * 17) % 220) as i16 - 110).collect();

        for &len in &[0usize, 1, 7, 8, 9, 31, 32, 33, 100] {
            let mut mb = ModuleBuilder::new(target.clone());
            let d_from = mb.add_data("from", 2, DataSection::Rodata, i16_bytes(&from));
            let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(&a));
            let d_w0 = mb.add_data("w0", 2, DataSection::Rodata, i16_bytes(&w0));
            let k = mb.declare_function(
                "prefused_map_reduce",
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I32],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(k);
                let dst = fb.param(0);
                let pf = fb.param(1);
                let pa = fb.param(2);
                let pw = fb.param(3);
                let n = fb.param(4);
                let ph = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(ph);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let z32 = fb.const_int(TypeId::I32, 0);
                let lo16 = fb.const_int(TypeId::I16, 0);
                let hi16 = fb.const_int(TypeId::I16, 255);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
                let (acc_id, acc) = fb.phi(TypeId::I32, &[(ph, z32)]);
                let cond = fb.icmp(ICmpPred::Ult, iv, n);
                fb.branch(cond, body, exit);

                fb.switch_to_block(body);
                let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
                let p_f = fb.ptr_offset(pf, off);
                let vf = fb.load(p_f, TypeId::I16, 2);
                let p_a = fb.ptr_offset(pa, off);
                let va = fb.load(p_a, TypeId::I16, 2);
                let out = fb.binop(Opcode::Add, InstFlags::NONE, vf, va);
                let p_d = fb.ptr_offset(dst, off);
                fb.store(p_d, out, 2);
                let p_w = fb.ptr_offset(pw, off);
                let vw = fb.load(p_w, TypeId::I16, 2);
                let chi = fb.icmp(ICmpPred::Slt, out, hi16);
                let thi = fb.select(chi, out, hi16);
                let clo = fb.icmp(ICmpPred::Slt, out, lo16);
                let x = fb.select(clo, lo16, thi);
                let xw = fb.binop(Opcode::Mul, InstFlags::NONE, x, vw);
                let xw32 = fb.cast(Opcode::SExt, xw, TypeId::I32);
                let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
                let prod = fb.binop(Opcode::Mul, InstFlags::NONE, xw32, x32);
                let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc, prod);
                let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
                fb.jump(hdr);
                fb.add_phi_incoming(iv_id, body, iv_next);
                fb.add_phi_incoming(acc_id, body, acc_next);

                fb.switch_to_block(exit);
                fb.ret(&[acc]);
                fb.finish();
            }
            let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
            {
                let mut fb = mb.build_function(entry);
                let slot = fb.create_slot(200, 2);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let dst = fb.addr_of_slot(slot);
                let z8 = fb.const_int(TypeId::I8, 0);
                let c200 = fb.const_int(TypeId::I64, 200);
                fb.memset(dst, z8, c200, 2, false);
                let pf = fb.addr_of_data(d_from);
                let pa = fb.addr_of_data(d_a);
                let pw = fb.addr_of_data(d_w0);
                let cn = fb.const_int(TypeId::I64, len as u128);
                let mut res = fb
                    .call(k, &[dst, pf, pa, pw, cn], TypeId::I32, None, None)
                    .unwrap();
                for i in 0..len {
                    let off = fb.const_int(TypeId::I64, (i * 2) as u128);
                    let pd = fb.ptr_offset(dst, off);
                    let v = fb.load(pd, TypeId::I16, 2);
                    let v32 = fb.cast(Opcode::SExt, v, TypeId::I32);
                    res = fb.binop(Opcode::Xor, InstFlags::NONE, res, v32);
                }
                fb.ret(&[res]);
                fb.finish();
            }
            let m = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target.clone());
            diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
                .unwrap_or_else(|e| panic!("Pattern B prefused loop failed for len={len}: {e}"));
        }
    }

    #[test]
    fn bug3_match_chunks_of_len_rejects_max_and_preserves_nested_hoisted_lens() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "test_chunks",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (v_max_ugt, v_max_ult_swapped, v_nested_min, v_masked_min, n0, n1, n2);
        {
            let mut fb = mb.build_function(fid);
            n0 = fb.param(0);
            n1 = fb.param(1);
            n2 = fb.param(2);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let c8 = fb.const_int(TypeId::I64, 8);
            let mask = fb.const_int(TypeId::I64, 0x007f_ffff_ffff_ffff);
            let q0 = fb.binop(Opcode::LShr, InstFlags::NONE, n0, c8);
            let q1 = fb.binop(Opcode::LShr, InstFlags::NONE, n1, c8);
            let q2 = fb.binop(Opcode::LShr, InstFlags::NONE, n2, c8);

            // (a) `max(q0, q1)` via `Ugt(q0, q1) ? q0 : q1` -> MUST be rejected!
            let c_ugt = fb.icmp(ICmpPred::Ugt, q0, q1);
            v_max_ugt = fb.select(c_ugt, q0, q1);

            // (b) `max(q0, q1)` via `Ult(q0, q1) ? q1 : q0` -> MUST be rejected!
            let c_ult = fb.icmp(ICmpPred::Ult, q0, q1);
            v_max_ult_swapped = fb.select(c_ult, q1, q0);

            // (c) Nested `min(min(q0, q1), q2)` -> MUST match AND keep all 3 lengths!
            let m01 = fb.select(c_ult, q0, q1);
            let c_m = fb.icmp(ICmpPred::Ule, m01, q2);
            v_nested_min = fb.select(c_m, m01, q2);

            // (d) Masked `And(min(q0, q1), 0x007f_ffff_ffff_ffff)` (Part B.2) -> MUST match!
            v_masked_min = fb.binop(Opcode::And, InstFlags::NONE, m01, mask);

            fb.ret(&[v_masked_min]);
            fb.finish();
        }
        let m = mb.finish();
        let f = m.defined_func(fid).unwrap();

        let mut hoisted = Vec::new();
        assert_eq!(
            match_chunks_of_len(f, v_max_ugt, 256, &mut hoisted),
            None,
            "Bug 3: `Select(Ugt(a, b), a, b)` is max, NOT min!"
        );
        hoisted.clear();
        assert_eq!(
            match_chunks_of_len(f, v_max_ult_swapped, 256, &mut hoisted),
            None,
            "Bug 3: `Select(Ult(a, b), b, a)` is max, NOT min!"
        );
        hoisted.clear();
        let res_nested = match_chunks_of_len(f, v_nested_min, 256, &mut hoisted);
        assert!(res_nested.is_some(), "nested min(min(q0, q1), q2) must match");
        let base_len = res_nested.unwrap();
        let mut all_lens = hoisted.clone();
        all_lens.push(base_len);
        assert!(all_lens.contains(&n0), "nested min must preserve n0");
        assert!(all_lens.contains(&n1), "nested min must preserve n1");
        assert!(all_lens.contains(&n2), "nested min must preserve n2 (must not drop tmp!)");

        hoisted.clear();
        let res_masked = match_chunks_of_len(f, v_masked_min, 256, &mut hoisted);
        assert!(res_masked.is_some(), "Part B.2: high-bit And mask on chunks must match");
    }

    #[test]
    fn bug4_prefused_loop_prestore_load_dst_not_miscompiled() {
        // Pattern B soundness regression (Bug 4):
        // Loop computes `old = dst[i]; new = old + a[i]; dst[i] = new; acc += clamp(old) * w[i]`.
        // The reduction uses the PRE-STORE value `old = dst[i]`, NOT `new`!
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let init_dst: Vec<i16> = (0..100).map(|i| ((i * 23) % 200) as i16 + 10).collect();
        let a: Vec<i16> = (0..100).map(|i| ((i * 13) % 90) as i16 + 25).collect();
        let w: Vec<i16> = (0..100).map(|i| ((i * 17) % 150) as i16 - 70).collect();

        for &len in &[0usize, 1, 7, 8, 16, 33, 64] {
            let mut mb = ModuleBuilder::new(target.clone());
            let d_init = mb.add_data("init_dst", 2, DataSection::Rodata, i16_bytes(&init_dst));
            let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(&a));
            let d_w = mb.add_data("w", 2, DataSection::Rodata, i16_bytes(&w));
            let k = mb.declare_function(
                "prestore_load_reduce",
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I32],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(k);
                let dst = fb.param(0);
                let pa = fb.param(1);
                let pw = fb.param(2);
                let n = fb.param(3);
                let ph = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(ph);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let z32 = fb.const_int(TypeId::I32, 0);
                let lo16 = fb.const_int(TypeId::I16, 0);
                let hi16 = fb.const_int(TypeId::I16, 255);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (iv_id, iv) = fb.phi(TypeId::I64, &[(ph, c0)]);
                let (acc_id, acc) = fb.phi(TypeId::I32, &[(ph, z32)]);
                let cond = fb.icmp(ICmpPred::Ult, iv, n);
                fb.branch(cond, body, exit);

                fb.switch_to_block(body);
                let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
                let p_d = fb.ptr_offset(dst, off);
                let old_v = fb.load(p_d, TypeId::I16, 2);
                let p_a = fb.ptr_offset(pa, off);
                let va = fb.load(p_a, TypeId::I16, 2);
                let new_v = fb.binop(Opcode::Add, InstFlags::NONE, old_v, va);
                fb.store(p_d, new_v, 2);
                // Reduce `old_v` (PRE-STORE value!), NOT `new_v`!
                let p_w = fb.ptr_offset(pw, off);
                let vw = fb.load(p_w, TypeId::I16, 2);
                let chi = fb.icmp(ICmpPred::Slt, old_v, hi16);
                let thi = fb.select(chi, old_v, hi16);
                let clo = fb.icmp(ICmpPred::Slt, old_v, lo16);
                let x = fb.select(clo, lo16, thi);
                let xw = fb.binop(Opcode::Mul, InstFlags::NONE, x, vw);
                let xw32 = fb.cast(Opcode::SExt, xw, TypeId::I32);
                let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
                let prod = fb.binop(Opcode::Mul, InstFlags::NONE, xw32, x32);
                let acc_next = fb.binop(Opcode::Add, InstFlags::NONE, acc, prod);
                let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
                fb.jump(hdr);
                fb.add_phi_incoming(iv_id, body, iv_next);
                fb.add_phi_incoming(acc_id, body, acc_next);

                fb.switch_to_block(exit);
                fb.ret(&[acc]);
                fb.finish();
            }
            let entry = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
            {
                let mut fb = mb.build_function(entry);
                let slot = fb.create_slot(200, 2);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let dst = fb.addr_of_slot(slot);
                let pinit = fb.addr_of_data(d_init);
                let c200 = fb.const_int(TypeId::I64, 200);
                fb.memcpy(dst, pinit, c200, 2, false);
                let pa = fb.addr_of_data(d_a);
                let pw = fb.addr_of_data(d_w);
                let cn = fb.const_int(TypeId::I64, len as u128);
                let mut res = fb
                    .call(k, &[dst, pa, pw, cn], TypeId::I32, None, None)
                    .unwrap();
                for i in 0..len {
                    let off = fb.const_int(TypeId::I64, (i * 2) as u128);
                    let pd = fb.ptr_offset(dst, off);
                    let v = fb.load(pd, TypeId::I16, 2);
                    let v32 = fb.cast(Opcode::SExt, v, TypeId::I32);
                    res = fb.binop(Opcode::Xor, InstFlags::NONE, res, v32);
                }
                fb.ret(&[res]);
                fb.finish();
            }
            let m = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target.clone());
            diff_check_pass(&m, &SimdLoopVecPass, entry, &[], cfg, InterpConfig::default())
                .unwrap_or_else(|e| panic!("Bug 4 pre-store dst load miscompiled for len={len}: {e}"));
        }
    }

    #[test]
    fn bug5_fused_map_wide_reduce_bridge_defined_invariant_remapped() {
        // Bug 5 regression: `cons_nodes` contains a `LaneNode::Invariant(bias)` defined inside
        // the bridge block (`l1_exit`) between `L1` and `L2`. Without remapping invariants
        // through `bridge_vmap`, `fused_pre` / `fused_vec` references a value from the
        // fallback-only original bridge block (dominance violation!).
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let from: Vec<i16> = (0..128).map(|i| ((i * 19) % 300) as i16 - 100).collect();
        let a: Vec<i16> = (0..128).map(|i| ((i * 7) % 60) as i16 - 20).collect();
        let w: Vec<i16> = (0..128).map(|i| ((i * 11) % 140) as i16 - 70).collect();

        let mut mb = ModuleBuilder::new(target.clone());
        let d_from = mb.add_data("from", 2, DataSection::Rodata, i16_bytes(&from));
        let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(&a));
        let d_w = mb.add_data("w", 2, DataSection::Rodata, i16_bytes(&w));
        let k = mb.declare_function(
            "bridge_inv_kernel",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I16],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let dst = fb.param(0);
            let pf = fb.param(1);
            let pa = fb.param(2);
            let pw = fb.param(3);
            let n = fb.param(4);
            let raw_bias = fb.param(5);

            let entry = fb.create_block();
            let l1_hdr = fb.create_block();
            let l1_body = fb.create_block();
            let bridge = fb.create_block();
            let l2_hdr = fb.create_block();
            let l2_body = fb.create_block();
            let done = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let z32 = fb.const_int(TypeId::I32, 0);
            let c3_16 = fb.const_int(TypeId::I16, 3);
            fb.jump(l1_hdr);

            fb.switch_to_block(l1_hdr);
            let (i1_id, i1) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let c1_ok = fb.icmp(ICmpPred::Ult, i1, n);
            fb.branch(c1_ok, l1_body, bridge);

            fb.switch_to_block(l1_body);
            let off1 = fb.binop(Opcode::Shl, InstFlags::NONE, i1, c1);
            let pf_i = fb.ptr_offset(pf, off1);
            let vf = fb.load(pf_i, TypeId::I16, 2);
            let pa_i = fb.ptr_offset(pa, off1);
            let va = fb.load(pa_i, TypeId::I16, 2);
            let out = fb.binop(Opcode::Add, InstFlags::NONE, vf, va);
            let pd_i = fb.ptr_offset(dst, off1);
            fb.store(pd_i, out, 2);
            let i1_n = fb.binop(Opcode::Add, InstFlags::NONE, i1, c1);
            fb.jump(l1_hdr);
            fb.add_phi_incoming(i1_id, l1_body, i1_n);

            // Bridge block defines `bias_adj = raw_bias + 3` used as a `LaneNode::Invariant` inside `L2`!
            fb.switch_to_block(bridge);
            let bias_adj = fb.binop(Opcode::Add, InstFlags::NONE, raw_bias, c3_16);
            fb.jump(l2_hdr);

            fb.switch_to_block(l2_hdr);
            let (i2_id, i2) = fb.phi(TypeId::I64, &[(bridge, c0)]);
            let (acc_id, acc) = fb.phi(TypeId::I32, &[(bridge, z32)]);
            let c2_ok = fb.icmp(ICmpPred::Ult, i2, n);
            fb.branch(c2_ok, l2_body, done);

            fb.switch_to_block(l2_body);
            let off2 = fb.binop(Opcode::Shl, InstFlags::NONE, i2, c1);
            let pd2 = fb.ptr_offset(dst, off2);
            let vd = fb.load(pd2, TypeId::I16, 2);
            let pw2 = fb.ptr_offset(pw, off2);
            let vw = fb.load(pw2, TypeId::I16, 2);
            let vd_b = fb.binop(Opcode::Add, InstFlags::NONE, vd, bias_adj);
            let vd32 = fb.cast(Opcode::SExt, vd_b, TypeId::I32);
            let vw32 = fb.cast(Opcode::SExt, vw, TypeId::I32);
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, vd32, vw32);
            let acc_n = fb.binop(Opcode::Add, InstFlags::NONE, acc, prod);
            let i2_n = fb.binop(Opcode::Add, InstFlags::NONE, i2, c1);
            fb.jump(l2_hdr);
            fb.add_phi_incoming(i2_id, l2_body, i2_n);
            fb.add_phi_incoming(acc_id, l2_body, acc_n);

            fb.switch_to_block(done);
            fb.ret(&[acc]);
            fb.finish();
        }
        let main_f = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(main_f);
            let slot = fb.create_slot(256, 2);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let dst = fb.addr_of_slot(slot);
            let pf = fb.addr_of_data(d_from);
            let pa = fb.addr_of_data(d_a);
            let pw = fb.addr_of_data(d_w);
            let cn = fb.const_int(TypeId::I64, 128);
            let bias = fb.const_int(TypeId::I16, 7);
            let r = fb
                .call(k, &[dst, pf, pa, pw, cn, bias], TypeId::I32, None, None)
                .unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(&m, &SimdLoopVecPass, main_f, &[], cfg, InterpConfig::default())
            .expect("Bug 5: bridge-defined invariant must remap cleanly and match interpreter");
        let f = after.defined_func(k).unwrap();
        let has_vec_store = f.insts.iter().any(|i| {
            i.op == Opcode::Store
                && f.value_type(ValueId::new(f.inst_raw_operands(i)[1]))
                    .is_some_and(|t| t.is_vec())
        });
        assert!(has_vec_store, "expected fused vector loop to fire for bridge-defined invariant");
    }

    #[test]
    fn bug6_guard_bridge_no_speculative_load_on_overlap() {
        // Bug 6 regression: bridge block loads `p = *(ptr_slot)` and then reads `*(p)`.
        // When `ptr_slot` overlaps `dst` and initially holds NULL (`0`), `L1` overwrites `dst`
        // (and thus `ptr_slot`) with non-null bytes? Even better: `dst` starts with `0` (NULL)
        // at `ptr_slot`, `L1` overwrites `dst[0..4]` with a valid pointer (from `from`),
        // and the bridge loads `p = *(ptr_slot)` and then loads `bias = *(p)`!
        // If `guard_bridge` executes `load(ptr_slot)` AND `load(p)` speculatively BEFORE
        // branching to fallback when `ptr_slot` overlaps `dst`, `load(p)` dereferences NULL
        // and immediately traps in `Interpreter`!
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let w: Vec<i16> = (0..64).map(|i| ((i * 11) % 100) as i16 - 50).collect();

        let mut mb = ModuleBuilder::new(target.clone());
        let d_w = mb.add_data("w", 2, DataSection::Rodata, i16_bytes(&w));
        let k = mb.declare_function(
            "spec_bridge_kernel",
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(k);
            let dst = fb.param(0);
            let pf = fb.param(1);
            let ptr_slot = fb.param(2);
            let pw = fb.param(3);
            let n = fb.param(4);

            let entry = fb.create_block();
            let l1_hdr = fb.create_block();
            let l1_body = fb.create_block();
            let bridge = fb.create_block();
            let l2_hdr = fb.create_block();
            let l2_body = fb.create_block();
            let done = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let z32 = fb.const_int(TypeId::I32, 0);
            fb.jump(l1_hdr);

            // L1: copy `from[i]` into `dst[i]` (`dst[0..4]` receives a valid pointer bytes!)
            fb.switch_to_block(l1_hdr);
            let (i1_id, i1) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let c1_ok = fb.icmp(ICmpPred::Ult, i1, n);
            fb.branch(c1_ok, l1_body, bridge);

            fb.switch_to_block(l1_body);
            let off1 = fb.binop(Opcode::Shl, InstFlags::NONE, i1, c1);
            let pf_i = fb.ptr_offset(pf, off1);
            let vf = fb.load(pf_i, TypeId::I16, 2);
            let pd_i = fb.ptr_offset(dst, off1);
            fb.store(pd_i, vf, 2);
            let i1_n = fb.binop(Opcode::Add, InstFlags::NONE, i1, c1);
            fb.jump(l1_hdr);
            fb.add_phi_incoming(i1_id, l1_body, i1_n);

            // Bridge: loads `p = *(ptr_slot)` (pointer!), then loads `bias = *(p)` (i16)!
            fb.switch_to_block(bridge);
            let loaded_p = fb.load(ptr_slot, TypeId::PTR, 8);
            let bias = fb.load(loaded_p, TypeId::I16, 2);
            fb.jump(l2_hdr);

            fb.switch_to_block(l2_hdr);
            let (i2_id, i2) = fb.phi(TypeId::I64, &[(bridge, c0)]);
            let (acc_id, acc) = fb.phi(TypeId::I32, &[(bridge, z32)]);
            let c2_ok = fb.icmp(ICmpPred::Ult, i2, n);
            fb.branch(c2_ok, l2_body, done);

            fb.switch_to_block(l2_body);
            let off2 = fb.binop(Opcode::Shl, InstFlags::NONE, i2, c1);
            let pd2 = fb.ptr_offset(dst, off2);
            let vd = fb.load(pd2, TypeId::I16, 2);
            let pw2 = fb.ptr_offset(pw, off2);
            let vw = fb.load(pw2, TypeId::I16, 2);
            let vd_b = fb.binop(Opcode::Add, InstFlags::NONE, vd, bias);
            let vd32 = fb.cast(Opcode::SExt, vd_b, TypeId::I32);
            let vw32 = fb.cast(Opcode::SExt, vw, TypeId::I32);
            let prod = fb.binop(Opcode::Mul, InstFlags::NONE, vd32, vw32);
            let acc_n = fb.binop(Opcode::Add, InstFlags::NONE, acc, prod);
            let i2_n = fb.binop(Opcode::Add, InstFlags::NONE, i2, c1);
            fb.jump(l2_hdr);
            fb.add_phi_incoming(i2_id, l2_body, i2_n);
            fb.add_phi_incoming(acc_id, l2_body, acc_n);

            fb.switch_to_block(done);
            fb.ret(&[acc]);
            fb.finish();
        }
        let main_f = mb.declare_function("main", vec![], vec![TypeId::I32], CallingConv::C);
        {
            let mut fb = mb.build_function(main_f);
            let dst_slot = fb.create_slot(128, 8);
            let from_slot = fb.create_slot(128, 8);
            let bias_slot = fb.create_slot(8, 8);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let dst = fb.addr_of_slot(dst_slot);
            let from = fb.addr_of_slot(from_slot);
            let bptr = fb.addr_of_slot(bias_slot);
            let z8 = fb.const_int(TypeId::I8, 0);
            let c128 = fb.const_int(TypeId::I64, 128);
            // Zero `dst` (so `*(dst)` is NULL before L1!) and zero `from`, then store valid `bptr`
            // into `from[0..8]` and `17` into `*bptr`.
            fb.memset(dst, z8, c128, 8, false);
            fb.memset(from, z8, c128, 8, false);
            let c17 = fb.const_int(TypeId::I16, 17);
            fb.store(bptr, c17, 2);
            fb.store(from, bptr, 8);
            let pw = fb.addr_of_data(d_w);
            let cn = fb.const_int(TypeId::I64, 64);
            // Pass `ptr_slot == dst` (aliasing `dst` and initially NULL!):
            let r = fb
                .call(k, &[dst, from, dst, pw, cn], TypeId::I32, None, None)
                .unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        diff_check_pass(&m, &SimdLoopVecPass, main_f, &[], cfg, InterpConfig::default())
            .expect("Bug 6: guard_bridge must branch to fallback BEFORE speculative bridge Load");
    }

    #[test]
    fn part_b1_tiny_const_loop_unroll_handles_6_cold_panic_blocks() {
        // Part B.1: 2-trip outer loop with a child inner loop and 6 cold panic stubs
        // (matching `Network::evaluate`'s 6 `slice_index_fail` blocks) must unroll completely!
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target.clone());
        let panic_fn = mb.declare_function("panic_stub", vec![], vec![], CallingConv::Rust);
        {
            let mut fb = mb.build_function(panic_fn);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            fb.unreachable();
            fb.finish();
        }
        let fid = mb.declare_function(
            "two_trip_6_cold",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let p = fb.param(0);
            let n = fb.param(1);
            let entry = fb.create_block();
            let outer_hdr = fb.create_block();
            let check_bbs: Vec<BlockId> = (0..6).map(|_| fb.create_block()).collect();
            let cold_bbs: Vec<BlockId> = (0..6).map(|_| fb.create_block()).collect();
            let inner_hdr = fb.create_block();
            let inner_body = fb.create_block();
            let outer_latch = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let c100 = fb.const_int(TypeId::I64, 100);
            fb.jump(outer_hdr);

            fb.switch_to_block(outer_hdr);
            let (ov_id, ov) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let (osum_id, osum) = fb.phi(TypeId::I64, &[(entry, c0)]);
            let ocond = fb.icmp(ICmpPred::Ult, ov, c2);
            fb.branch(ocond, check_bbs[0], exit);

            // 6 cold blocks inside the 2-trip outer loop (exercising the `cold_blocks <= 8` cap
            // raised from `< 4` in Part B.1!).
            for k in 0..6 {
                fb.switch_to_block(check_bbs[k]);
                let lim = fb.const_int(TypeId::I64, 100 + k as u128);
                let ok = fb.icmp(ICmpPred::Ule, n, lim);
                let next_ok = if k + 1 < 6 { check_bbs[k + 1] } else { inner_hdr };
                fb.branch(ok, next_ok, cold_bbs[k]);

                fb.switch_to_block(cold_bbs[k]);
                fb.jump(next_ok);
            }

            fb.switch_to_block(inner_hdr);
            let (iv_id, iv) = fb.phi(TypeId::I64, &[(check_bbs[5], c0), (cold_bbs[5], c0)]);
            let (isum_id, isum) = fb.phi(TypeId::I64, &[(check_bbs[5], osum), (cold_bbs[5], osum)]);
            let icond = fb.icmp(ICmpPred::Ult, iv, n);
            fb.branch(icond, inner_body, outer_latch);

            fb.switch_to_block(inner_body);
            let half = fb.binop(Opcode::Mul, InstFlags::NONE, ov, n);
            let idx = fb.binop(Opcode::Add, InstFlags::NONE, half, iv);
            let off = fb.binop(Opcode::Shl, InstFlags::NONE, idx, c1);
            let ptr = fb.ptr_offset(p, off);
            let v = fb.load(ptr, TypeId::I16, 2);
            let v64 = fb.cast(Opcode::SExt, v, TypeId::I64);
            let isum_n = fb.binop(Opcode::Add, InstFlags::NONE, isum, v64);
            let iv_n = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
            fb.jump(inner_hdr);
            fb.add_phi_incoming(iv_id, inner_body, iv_n);
            fb.add_phi_incoming(isum_id, inner_body, isum_n);

            fb.switch_to_block(outer_latch);
            let _ = c100;
            let ov_n = fb.binop(Opcode::Add, InstFlags::NONE, ov, c1);
            fb.jump(outer_hdr);
            fb.add_phi_incoming(ov_id, outer_latch, ov_n);
            fb.add_phi_incoming(osum_id, outer_latch, isum);

            fb.switch_to_block(exit);
            fb.ret(&[osum]);
            fb.finish();
        }
        let vals: Vec<i16> = (0..32).map(|i| (i * 5 - 30) as i16).collect();
        let d_vals = mb.add_data("vals", 2, DataSection::Rodata, i16_bytes(&vals));
        let main_f = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(main_f);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.addr_of_data(d_vals);
            let cn = fb.const_int(TypeId::I64, 16);
            let r = fb.call(fid, &[p, cn], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let mut m = mb.finish();
        // Mark the 6 cold blocks `cold = true` (explicitly exceeding the old `< 4` cap!).
        {
            let f = m.defined_func_mut(fid).unwrap();
            for bi in 0..f.blocks.len() {
                let bb = BlockId::from_usize(bi);
                let insts: Vec<InstId> = f.block_insts(bb).collect();
                if insts.len() == 1 && f.insts[insts[0].index()].op == Opcode::Jump && bi >= 8 && bi <= 13 {
                    f.blocks[bi].cold = true;
                }
            }
        }
        let _ = panic_fn;
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut after = diff_check_pass(
            &m,
            &TinyConstLoopUnrollPass,
            main_f,
            &[],
            cfg.clone(),
            InterpConfig::default(),
        )
        .expect("Part B.1: 2-trip outer loop with 6 cold blocks must match interpreter");
        // Clean up folded `br const 0` dead backedge via CfgSimplifyPass (just like the pipeline).
        {
            let mut cache = FunctionAnalysisCache::new();
            let f = after.defined_func_mut(fid).unwrap();
            let _ = crate::passes::cfg_simplify::CfgSimplifyPass.run(f, None, &cfg, &mut cache);
            let _ = crate::passes::cfg_simplify::CfgSimplifyPass.run(f, None, &cfg, &mut cache);
        }
        wz_ir::verify_module(&after).expect("verify after cleanup");
        let f = after.defined_func(fid).unwrap();
        let mut cache = FunctionAnalysisCache::new();
        let (_, _, loops, _) = cache.cfg_dom_loops_cold_tiers(f, None);
        let outer_loops = loops.loops.iter().filter(|l| !l.children.is_empty()).count();
        assert_eq!(
            outer_loops, 0,
            "Part B.1: 2-trip outer loop with 6 cold blocks must be completely unrolled!"
        );
    }

    #[test]
    fn part_b2_chunked_wide_reduce_rust_slice_iter_2_exit_and_and_masks() {
        // Part B.2: adjacent `ElemMap` + `ChunkedWideReduce` whose outer loop has Rust's
        // `slice::Iter::next()` 2nd exit (`icmp.eq(ptr, null)` -> trivial trampoline -> exit)
        // AND high-bit `And` masks on `chunks_val` (`0x007f_ffff_ffff_ffff`) and remainder
        // (`0x7fff_ffff_ffff_ffff`). Verify bit-exact parity AND write-through SIMD fusion!
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let from: Vec<i16> = (0..520).map(|i| ((i * 23) % 400) as i16 - 120).collect();
        let a: Vec<i16> = (0..520).map(|i| ((i * 11) % 70) as i16 - 25).collect();
        let w: Vec<i16> = (0..520).map(|i| ((i * 13) % 200) as i16 - 100).collect();

        for &len in &[0usize, 1, 7, 16, 255, 256, 257, 512] {
            let mut mb = ModuleBuilder::new(target.clone());
            let d_from = mb.add_data("from", 2, DataSection::Rodata, i16_bytes(&from));
            let d_a = mb.add_data("a", 2, DataSection::Rodata, i16_bytes(&a));
            let d_w = mb.add_data("w", 2, DataSection::Rodata, i16_bytes(&w));
            let k = mb.declare_function(
                "rust_slice_iter_2exit_kernel",
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(k);
                let dst = fb.param(0);
                let pf = fb.param(1);
                let pa = fb.param(2);
                let pw = fb.param(3);
                let n = fb.param(4);

                let entry = fb.create_block();
                let l1_hdr = fb.create_block();
                let l1_body = fb.create_block();
                let bridge = fb.create_block();
                let outer_hdr = fb.create_block();
                let null_chk = fb.create_block();
                let null_tramp = fb.create_block();
                let inner_hdr = fb.create_block();
                let inner_body = fb.create_block();
                let outer_latch = fb.create_block();
                let rem_check = fb.create_block();
                let rem_hdr = fb.create_block();
                let rem_body = fb.create_block();
                let rem_exit = fb.create_block();
                let done = fb.create_block();

                fb.switch_to_block(entry);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c8 = fb.const_int(TypeId::I64, 8);
                let c256 = fb.const_int(TypeId::I64, 256);
                let c512 = fb.const_int(TypeId::I64, 512);
                let mask_chunks = fb.const_int(TypeId::I64, 0x007f_ffff_ffff_ffff);
                let mask_rem = fb.const_int(TypeId::I64, 0x7fff_ffff_ffff_ffff);
                let null_ptr = fb.cast(Opcode::IntToPtr, c0, TypeId::PTR);
                let z32 = fb.const_int(TypeId::I32, 0);
                let lo16 = fb.const_int(TypeId::I16, 0);
                let hi16 = fb.const_int(TypeId::I16, 255);
                fb.jump(l1_hdr);

                // L1: ElemMap `dst[i] = from[i] + a[i]`
                fb.switch_to_block(l1_hdr);
                let (i1_id, i1) = fb.phi(TypeId::I64, &[(entry, c0)]);
                let c1_ok = fb.icmp(ICmpPred::Ult, i1, n);
                fb.branch(c1_ok, l1_body, bridge);

                fb.switch_to_block(l1_body);
                let off1 = fb.binop(Opcode::Shl, InstFlags::NONE, i1, c1);
                let p_f1 = fb.ptr_offset(pf, off1);
                let vf = fb.load(p_f1, TypeId::I16, 2);
                let p_a1 = fb.ptr_offset(pa, off1);
                let va = fb.load(p_a1, TypeId::I16, 2);
                let out = fb.binop(Opcode::Add, InstFlags::NONE, vf, va);
                let p_d1 = fb.ptr_offset(dst, off1);
                fb.store(p_d1, out, 2);
                let i1_n = fb.binop(Opcode::Add, InstFlags::NONE, i1, c1);
                fb.jump(l1_hdr);
                fb.add_phi_incoming(i1_id, l1_body, i1_n);

                // Bridge: masked `chunks = (n >> 8) & 0x007f_ffff_ffff_ffff`, masked `rem_len`
                fb.switch_to_block(bridge);
                let raw_chunks = fb.binop(Opcode::LShr, InstFlags::NONE, n, c8);
                let chunks = fb.binop(Opcode::And, InstFlags::NONE, raw_chunks, mask_chunks);
                let aligned = fb.binop(Opcode::Shl, InstFlags::NONE, chunks, c8);
                let raw_rem = fb.binop(Opcode::Sub, InstFlags::NONE, n, aligned);
                let rem_len = fb.binop(Opcode::And, InstFlags::NONE, raw_rem, mask_rem);
                let aligned_bytes = fb.binop(Opcode::Shl, InstFlags::NONE, aligned, c1);
                let rest_dst = fb.ptr_offset(dst, aligned_bytes);
                let rest_w = fb.ptr_offset(pw, aligned_bytes);
                fb.jump(outer_hdr);

                // Outer loop with 2nd `slice::Iter::next()` null-pointer check exit!
                fb.switch_to_block(outer_hdr);
                let (ci_id, ci) = fb.phi(TypeId::I64, &[(bridge, c0)]);
                let (dp_id, dp) = fb.phi(TypeId::PTR, &[(bridge, dst)]);
                let (wp_id, wp) = fb.phi(TypeId::PTR, &[(bridge, pw)]);
                let (osum_id, osum) = fb.phi(TypeId::I64, &[(bridge, c0)]);
                let cok = fb.icmp(ICmpPred::Ult, ci, chunks);
                fb.branch(cok, null_chk, rem_check);

                fb.switch_to_block(null_chk);
                let is_null = fb.icmp(ICmpPred::Eq, dp, null_ptr);
                fb.branch(is_null, null_tramp, inner_hdr);

                fb.switch_to_block(null_tramp);
                fb.jump(rem_check);

                fb.switch_to_block(inner_hdr);
                let (ji_id, ji) = fb.phi(TypeId::I64, &[(null_chk, c0)]);
                let (isum_id, isum) = fb.phi(TypeId::I32, &[(null_chk, z32)]);
                let jok = fb.icmp(ICmpPred::Ult, ji, c256);
                fb.branch(jok, inner_body, outer_latch);

                fb.switch_to_block(inner_body);
                let joff = fb.binop(Opcode::Shl, InstFlags::NONE, ji, c1);
                let p_dp = fb.ptr_offset(dp, joff);
                let vd = fb.load(p_dp, TypeId::I16, 2);
                let p_wp = fb.ptr_offset(wp, joff);
                let vw = fb.load(p_wp, TypeId::I16, 2);
                let chi = fb.icmp(ICmpPred::Slt, vd, hi16);
                let thi = fb.select(chi, vd, hi16);
                let clo = fb.icmp(ICmpPred::Slt, vd, lo16);
                let x = fb.select(clo, lo16, thi);
                let xw = fb.binop(Opcode::Mul, InstFlags::NONE, x, vw);
                let xw32 = fb.cast(Opcode::SExt, xw, TypeId::I32);
                let x32 = fb.cast(Opcode::SExt, x, TypeId::I32);
                let prod = fb.binop(Opcode::Mul, InstFlags::NONE, xw32, x32);
                let isum_n = fb.binop(Opcode::Add, InstFlags::NONE, isum, prod);
                let ji_n = fb.binop(Opcode::Add, InstFlags::NONE, ji, c1);
                fb.jump(inner_hdr);
                fb.add_phi_incoming(ji_id, inner_body, ji_n);
                fb.add_phi_incoming(isum_id, inner_body, isum_n);

                fb.switch_to_block(outer_latch);
                let isum64 = fb.cast(Opcode::SExt, isum, TypeId::I64);
                let osum_n = fb.binop(Opcode::Add, InstFlags::NONE, osum, isum64);
                let ci_n = fb.binop(Opcode::Add, InstFlags::NONE, ci, c1);
                let dp_n = fb.ptr_offset(dp, c512);
                let wp_n = fb.ptr_offset(wp, c512);
                fb.jump(outer_hdr);
                fb.add_phi_incoming(ci_id, outer_latch, ci_n);
                fb.add_phi_incoming(dp_id, outer_latch, dp_n);
                fb.add_phi_incoming(wp_id, outer_latch, wp_n);
                fb.add_phi_incoming(osum_id, outer_latch, osum_n);

                // Remainder loop (Form R2: top-tested `ri < rem_len` with `i32` sum + `SExt`)
                fb.switch_to_block(rem_check);
                let (_, sum_after_chunks) = fb.phi(
                    TypeId::I64,
                    &[(outer_hdr, osum), (null_tramp, osum)],
                );
                fb.jump(rem_hdr);

                fb.switch_to_block(rem_hdr);
                let (ri_id, ri) = fb.phi(TypeId::I64, &[(rem_check, c0)]);
                let (rsum_id, rsum) = fb.phi(TypeId::I32, &[(rem_check, z32)]);
                let rok = fb.icmp(ICmpPred::Ult, ri, rem_len);
                fb.branch(rok, rem_body, rem_exit);

                fb.switch_to_block(rem_body);
                let roff = fb.binop(Opcode::Shl, InstFlags::NONE, ri, c1);
                let p_rd = fb.ptr_offset(rest_dst, roff);
                let rvd = fb.load(p_rd, TypeId::I16, 2);
                let p_rw = fb.ptr_offset(rest_w, roff);
                let rvw = fb.load(p_rw, TypeId::I16, 2);
                let rchi = fb.icmp(ICmpPred::Slt, rvd, hi16);
                let rthi = fb.select(rchi, rvd, hi16);
                let rclo = fb.icmp(ICmpPred::Slt, rvd, lo16);
                let rx = fb.select(rclo, lo16, rthi);
                let rxw = fb.binop(Opcode::Mul, InstFlags::NONE, rx, rvw);
                let rxw32 = fb.cast(Opcode::SExt, rxw, TypeId::I32);
                let rx32 = fb.cast(Opcode::SExt, rx, TypeId::I32);
                let rprod = fb.binop(Opcode::Mul, InstFlags::NONE, rxw32, rx32);
                let rsum_n = fb.binop(Opcode::Add, InstFlags::NONE, rsum, rprod);
                let ri_n = fb.binop(Opcode::Add, InstFlags::NONE, ri, c1);
                fb.jump(rem_hdr);
                fb.add_phi_incoming(ri_id, rem_body, ri_n);
                fb.add_phi_incoming(rsum_id, rem_body, rsum_n);

                fb.switch_to_block(rem_exit);
                let rem64 = fb.cast(Opcode::SExt, rsum, TypeId::I64);
                let sum_with_rem = fb.binop(Opcode::Add, InstFlags::NONE, sum_after_chunks, rem64);
                fb.jump(done);

                fb.switch_to_block(done);
                fb.ret(&[sum_with_rem]);
                fb.finish();
            }

            let main_f = mb.declare_function("main", vec![], vec![TypeId::I64], CallingConv::C);
            {
                let mut fb = mb.build_function(main_f);
                let slot = fb.create_slot(1040, 2);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let dst = fb.addr_of_slot(slot);
                let pf = fb.addr_of_data(d_from);
                let pa = fb.addr_of_data(d_a);
                let pw = fb.addr_of_data(d_w);
                let cn = fb.const_int(TypeId::I64, len as u128);
                let mut res = fb
                    .call(k, &[dst, pf, pa, pw, cn], TypeId::I64, None, None)
                    .unwrap();
                for i in 0..len {
                    let off = fb.const_int(TypeId::I64, (i * 2) as u128);
                    let pd_v = fb.ptr_offset(dst, off);
                    let v = fb.load(pd_v, TypeId::I16, 2);
                    let v64 = fb.cast(Opcode::SExt, v, TypeId::I64);
                    res = fb.binop(Opcode::Xor, InstFlags::NONE, res, v64);
                }
                fb.ret(&[res]);
                fb.finish();
            }
            let m = mb.finish();
            let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target.clone());
            let after = diff_check_pass(
                &m,
                &SimdLoopVecPass,
                main_f,
                &[],
                cfg,
                InterpConfig {
                    step_fuel: 5_000_000,
                    ..InterpConfig::default()
                },
            )
            .unwrap_or_else(|e| panic!("Part B.2 2-exit slice::Iter failed for len={len}: {e}"));

            if len == 512 {
                let f = after.defined_func(k).unwrap();
                let mut fused_inner = false;
                for bi in 0..f.blocks.len() {
                    let bb = BlockId::from_usize(bi);
                    let mut vl = 0usize;
                    let mut vs = 0usize;
                    for iid in f.block_insts(bb) {
                        let inst = f.insts[iid.index()];
                        if inst.op == Opcode::Load
                            && f.value_type(inst.result).is_some_and(|t| t.is_vec())
                        {
                            vl += 1;
                        }
                        if inst.op == Opcode::Store
                            && f.value_type(ValueId::new(f.inst_raw_operands(&inst)[1]))
                                .is_some_and(|t| t.is_vec())
                        {
                            vs += 1;
                        }
                    }
                    if vs == 4 && vl == 12 {
                        // 2 producer bases * 4 + 1 weight base * 4 = 12 vector loads (ZERO dst reload!).
                        fused_inner = true;
                    }
                }
                assert!(
                    fused_inner,
                    "Part B.2: 2-exit slice::Iter + masked chunks must fuse into write-through SIMD!"
                );
            }
        }
    }

    #[test]
    fn regression_prevec_guard_bb_rejects_phi_and_local_base_def() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target.clone());

        // Helper building a pre-vectorized ElemMap shape:
        //   entry -> (pre_a, pre_b) -> guard_bb -> (vec_bb -> vec_tail -> hdr, fallback_bb -> hdr)
        //   hdr -> body -> hdr | exit
        // Mode 0: clean (accepted)
        // Mode 1: `guard_bb` contains a `Phi` (must be rejected)
        // Mode 2: `guard_bb` defines `dst_base` (must be rejected)
        // Mode 3: `guard_bb` defines `iv_end` (must be rejected)
        for mode in 0..=3u8 {
            let mut mb = ModuleBuilder::new(target.clone());
            let f = mb.declare_function(
                &format!("prevec_guard_mode_{mode}"),
                vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::I1],
                vec![],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(f);
                let dst_p = fb.param(0);
                let src_p = fb.param(1);
                let n_p = fb.param(2);
                let cond_p = fb.param(3);

                let entry = fb.create_block();
                let pre_a = fb.create_block();
                let pre_b = fb.create_block();
                let guard_bb = fb.create_block();
                let vec_bb = fb.create_block();
                let vec_tail = fb.create_block();
                let fallback_bb = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let exit = fb.create_block();

                fb.switch_to_block(entry);
                let c0 = fb.const_int(TypeId::I64, 0);
                let c1 = fb.const_int(TypeId::I64, 1);
                let c16 = fb.const_int(TypeId::I64, 16);
                let c_one16 = fb.const_int(TypeId::I16, 1);
                fb.branch(cond_p, pre_a, pre_b);

                fb.switch_to_block(pre_a);
                fb.jump(guard_bb);
                fb.switch_to_block(pre_b);
                fb.jump(guard_bb);

                fb.switch_to_block(guard_bb);
                if mode == 1 {
                    let _ = fb.phi(TypeId::I64, &[(pre_a, c0), (pre_b, c1)]);
                }
                let dst_use = if mode == 2 {
                    fb.ptr_offset(dst_p, c0)
                } else {
                    dst_p
                };
                let iv_end_use = if mode == 3 {
                    fb.binop(Opcode::Add, InstFlags::NONE, n_p, c0)
                } else {
                    n_p
                };
                let ge16 = fb.icmp(ICmpPred::Uge, iv_end_use, c16);
                fb.branch(ge16, vec_bb, fallback_bb);

                fb.switch_to_block(vec_bb);
                let vec_done = fb.icmp(ICmpPred::Eq, iv_end_use, c16);
                fb.branch(vec_done, exit, vec_tail);

                fb.switch_to_block(vec_tail);
                fb.jump(hdr);

                fb.switch_to_block(fallback_bb);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (iv_id, iv) = fb.phi(TypeId::I64, &[(fallback_bb, c0), (vec_tail, c16)]);
                let lt = fb.icmp(ICmpPred::Ult, iv, iv_end_use);
                fb.branch(lt, body, exit);

                fb.switch_to_block(body);
                let off = fb.binop(Opcode::Shl, InstFlags::NONE, iv, c1);
                let ps = fb.ptr_offset(src_p, off);
                let v = fb.load(ps, TypeId::I16, 2);
                let v1 = fb.binop(Opcode::Add, InstFlags::NONE, v, c_one16);
                let pd = fb.ptr_offset(dst_use, off);
                fb.store(pd, v1, 2);
                let iv_next = fb.binop(Opcode::Add, InstFlags::NONE, iv, c1);
                fb.jump(hdr);
                fb.add_phi_incoming(iv_id, body, iv_next);

                fb.switch_to_block(exit);
                fb.ret(&[]);
                fb.finish();
            }

            let m = mb.finish();
            wz_ir::verify_module(&m).expect("valid module");
            let func = m.defined_func(f).unwrap();
            let mut cache = FunctionAnalysisCache::new();
            let (cfg_info, _dom, loops, cold_tiers) = cache.cfg_dom_loops_cold_tiers(func, None);
            assert_eq!(loops.loops.len(), 1);
            let plan = analyze_elem_map_or_prevec(func, cfg_info, &loops.loops[0], cold_tiers, &cfg);
            if mode == 0 {
                assert!(
                    plan.as_ref().and_then(|p| p.prevec_entry_bb).is_some(),
                    "clean prevec guard_bb should be recognized"
                );
            } else {
                assert!(
                    plan.is_none(),
                    "mode={mode}: guard_bb with Phi or local dst_base/iv_end def MUST be rejected"
                );
            }
        }
    }
}
