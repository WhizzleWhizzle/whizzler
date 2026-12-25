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
    AliasResult, CfgInfo, ColdTierMap, EffectKind, LoopInfo, alias, classify_inst_effect,
    compute_escape_map,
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
                    if !lp.children.is_empty()
                        || lp.header.index() >= orig_blocks
                        || peel_counts.get(&lp.header).copied().unwrap_or(0) >= 7
                    {
                        continue;
                    }
                    if let Some(p) = analyze_tiny_ptr_loop(func, cfg_info, lp, cold_tiers, cfg) {
                        found = Some(UnrollOrPeel::TinyPtr(p));
                        break;
                    }
                    if let Some(p) =
                        analyze_peel_const_backedge_loop(func, cfg_info, lp, cold_tiers, cfg)
                    {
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
        Opcode::Memcpy | Opcode::Memmove | Opcode::Memset | Opcode::AtomicCmpXchg => {
            let mut ops = func.inst_raw_operands(&inst).to_vec();
            for w in ops.iter_mut().take(3) {
                let u = ValueId::new(*w);
                *w = vmap.get(&u).copied().unwrap_or(u).raw();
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
            aux: inst.aux,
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
) -> Option<PeelConstBackedgePlan> {
    let hdr = lp.header;
    let ph = lp.preheader?;
    if lp.latches.len() != 1 {
        return None;
    }
    let latch = lp.latches[0];
    if lp.blocks.len() < 2 || lp.blocks.len() > 24 {
        return None;
    }
    let hdr_preds = cfg_info.preds(hdr);
    if hdr_preds.len() != 2 || !hdr_preds.contains(&ph) || !hdr_preds.contains(&latch) {
        return None;
    }

    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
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

    let mut total_insts = 0u32;
    let mut exit_edges = Vec::new();
    for &bb in &ordered_blocks {
        // Non-header blocks must only have in-loop predecessors.
        if bb != hdr && cfg_info.preds(bb).iter().any(|p| !loop_set.contains(p)) {
            return None;
        }
        for iid in func.block_insts(bb) {
            total_insts += 1;
            if total_insts > 100 {
                return None;
            }
            let inst = func.insts[iid.index()];
            if matches!(
                inst.op,
                Opcode::Call
                    | Opcode::IndirectCall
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

    // Check if any header PHI either:
    // (a) has a constant backedge value (`!= init_v`) feeding a loop branch (1-iteration peel), OR
    // (b) is a tiny constant-init step-1 integer / `RangeInclusive` or constant-stride pointer
    //     induction variable with remaining constant trip count in `0..=4` (`0` = final top-tested
    //     exit peel that disconnects the now-dead loop header).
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
        if is_const_value(func, back_v)
            && back_v != init_v
            && value_feeds_branch_in_loop(func, inst.result, &loop_set)
        {
            trigger = true;
            break;
        }
        let max_const_trip = if tier == Tier::Hot && total_insts <= 36 {
            6
        } else {
            4
        };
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
            && u64::from(total_insts) * u64::from(trip) <= 260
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
            && u64::from(total_insts) * u64::from(trip) <= 260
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
                for lp in loops.loops.iter().rev() {
                    if !lp.children.is_empty()
                        || lp.header.index() >= orig_blocks
                        || claimed.contains(&lp.header)
                    {
                        continue;
                    }
                    if cfg.target.target.arch == Arch::AArch64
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
                found
            };

            let Some(plan) = plan else {
                break;
            };
            match plan {
                SimdPlan::WideReduce(p) => {
                    claimed.insert(p.base.hdr);
                    emit_widening_reduction(func, &p);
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
    WideReduce(WideReducePlan),
    ElemMap(ElemMapPlan),
    LeSliceCopy(LeSliceCopyPlan),
}

#[derive(Clone, Debug)]
struct CountedLoopBase {
    ph: BlockId,
    hdr: BlockId,
    latch: BlockId,
    exit_bb: BlockId,
    /// True if loop exit check is at `hdr` (`br cmp, body0, exit`); false if at `latch` (`br cmp, hdr, exit`).
    top_tested: bool,
    /// Ordered blocks in the hot loop chain (`chain[0] == hdr`, `chain.last() == latch`).
    chain: Vec<BlockId>,
    iv_phi_id: InstId,
    iv_phi: ValueId,
    iv_start: ValueId,
    iv_end: ValueId,
    /// Loop-invariant slice lengths checked by interior bounds checks `icmp.ult(iv_phi, len) -> next else cold`.
    hoisted_lens: Vec<ValueId>,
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
    let ph = lp.preheader?;
    if lp.latches.len() != 1 {
        return None;
    }
    let latch = lp.latches[0];
    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    if lp.blocks.len() > 16 {
        return None;
    }
    let hdr_preds = cfg_info.preds(hdr);
    if hdr_preds.len() != 2 || !hdr_preds.contains(&ph) || !hdr_preds.contains(&latch) {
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
enum LaneNode {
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

#[derive(Clone, Debug)]
enum WideTerm {
    MulExt { signed: bool, lhs: usize, rhs: usize },
    Ext { signed: bool, src: usize },
}

#[derive(Clone, Debug)]
struct WideAccTerm {
    is_sub: bool,
    term: WideTerm,
}

#[derive(Clone, Debug)]
enum WideScalarSlot {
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

struct WideReducePlan {
    base: CountedLoopBase,
    bases: Vec<ValueId>,
    nodes: Vec<LaneNode>,
    accs: Vec<WideAccTerm>,
    slots: Vec<WideScalarSlot>,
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

fn analyze_widening_reduction(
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
    vty_i32: TypeId,
    p: &WideReducePlan,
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
            vty_i32,
            &[vals[node_idx].raw()],
            0,
        );
        ext_cache.insert((signed, node_idx), v);
        v
    };

    for (ai, acc) in p.accs.iter().enumerate() {
        let term_v = match acc.term {
            WideTerm::MulExt { signed, lhs, rhs } => {
                let e1 = get_ext(func, &mut ext_cache, signed, lhs);
                let e2 = get_ext(func, &mut ext_cache, signed, rhs);
                append_val_inst(
                    func,
                    bb,
                    Opcode::Mul,
                    InstFlags::NONE,
                    vty_i32,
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
            vty_i32,
            &[cur_accs[ai].raw(), term_v.raw()],
            0,
        );
    }
}

fn emit_wide_step(
    func: &mut Function,
    bb: BlockId,
    vty_i16: TypeId,
    vty_i32: TypeId,
    p: &WideReducePlan,
    splats: &[Option<ValueId>],
    chunk_base_ptrs: &[ValueId],
    chunk_byte_delta: u64,
    cur_accs: &mut [ValueId],
) {
    let vals = eval_lane_dag_chunk(
        func,
        bb,
        vty_i16,
        2,
        &p.nodes,
        splats,
        chunk_base_ptrs,
        chunk_byte_delta,
    );
    emit_wide_accum_from_vals(func, bb, vty_i32, p, &vals, cur_accs);
}

fn emit_widening_reduction(func: &mut Function, p: &WideReducePlan) {
    let vty_i16 = TypeId::vec(VecWidth::V128, LaneType::I16);
    let vty_i32 = TypeId::vec(VecWidth::V256, LaneType::I32);
    let lanes: u64 = 8;
    // Unroll 8× (64 i16 elements = 128B = 2 cache lines/iter) for 1..=2 accumulators
    // (`Network::score` and `Network::evaluate`), 2× (16 i16 elements = 32B/iter) for 3..=4.
    let unroll: u64 = if p.accs.len() <= 2 { 8 } else { 2 };
    // Independent vector accumulator streams per output:
    // 1 output -> 4 streams (8 NEON regs), 2 outputs -> 2 streams each (8 NEON regs), 3..4 -> 1 stream each.
    let streams: usize = match p.accs.len() {
        1 => 4,
        2 => 2,
        _ => 1,
    };
    let n_acc = p.accs.len();
    let stride4 = lanes * unroll;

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
    if unroll % 4 == 0 {
        for grp in 0..(unroll as usize / 4) {
            let base_off = (grp as u64) * 64;
            let quads = eval_lane_dag_quad(
                func,
                vec4_hdr,
                vty_i16,
                2,
                &p.nodes,
                &splats,
                &v4_base_ptrs,
                [base_off, base_off + 16, base_off + 32, base_off + 48],
            );
            for (u, vals_u) in quads.iter().enumerate() {
                let s = u % streams;
                let mut step_accs: Vec<ValueId> = (0..n_acc).map(|ai| v4_acc_cur[ai][s]).collect();
                emit_wide_accum_from_vals(func, vec4_hdr, vty_i32, p, vals_u, &mut step_accs);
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
                (u_a as u64) * 16,
                (u_b as u64) * 16,
            );
            let s_a = u_a % streams;
            let mut step_accs_a: Vec<ValueId> = (0..n_acc).map(|ai| v4_acc_cur[ai][s_a]).collect();
            emit_wide_accum_from_vals(func, vec4_hdr, vty_i32, p, &vals_a, &mut step_accs_a);
            for ai in 0..n_acc {
                v4_acc_cur[ai][s_a] = step_accs_a[ai];
            }
            let s_b = u_b % streams;
            let mut step_accs_b: Vec<ValueId> = (0..n_acc).map(|ai| v4_acc_cur[ai][s_b]).collect();
            emit_wide_accum_from_vals(func, vec4_hdr, vty_i32, p, &vals_b, &mut step_accs_b);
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
        p,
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

struct ElemMapPlan {
    base: CountedLoopBase,
    elem_bytes: u64,
    lane_ty: LaneType,
    dst_base: ValueId,
    store_align: u32,
    bases: Vec<ValueId>,
    nodes: Vec<LaneNode>,
    root_node: usize,
    /// Distinct read bases (`!= dst_base`) requiring a runtime non-overlap check against `dst_base`.
    alias_check_bases: Vec<ValueId>,
}

fn analyze_elem_map(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<ElemMapPlan> {
    let base = match_counted_i64_loop(func, cfg_info, lp, cold_tiers, cfg)?;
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
}
