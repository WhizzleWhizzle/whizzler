//! Bounded-chunk 4×16B (`64B`/iter) byte-predicate and byte-`popcnt` reduction loop
//! vectorizer (`06-wz-opt.md` §5.3).
//!
//! Vectorizes counted loops over contiguous byte slices `ptr[start..end]` accumulating
//! either:
//! - a pure byte predicate (`b == c`, `(b & m) == c`, `lo <= b && b <= hi`, `b == c1 || b == c2`,
//!   general boolean combinations of byte comparisons), with `Delta_max = 1`, `K_max = 255`; OR
//! - byte `popcnt` (`Popcnt(i8)` -> `ZExt` -> `Add`), with `Delta_max = 8`, `K_max = 31`.
//!
//! Maintains 4 independent `V128(I8)` accumulators (`acc0..acc3`) across bounded inner
//! chunks of at most `K_max` iterations (mathematically guaranteeing zero 8-bit lane
//! overflow), drains horizontally via `VecUDot(acc_r, [1u8; 16]) -> V128(I32)` +
//! `VecReduceAdd -> I32` (+ `ZExt`), followed by a `1×16B` cleanup loop and an exact
//! scalar remainder loop with zero speculative over-reads.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId,
    ValueFlags, ValueId,
};

use wz_target::Arch;
use crate::analysis::{
    CfgInfo, ColdTierMap, DomTree, EffectKind, LoopInfo, classify_inst_effect,
};
use crate::passes::util::{
    const_int_of, inst_value_uses, mask_bits, operand_pool_span, replace_terminator_target,
    replace_use_in_inst, sign_extend_bits,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
    allow_loop_expansion,
};

fn has_byte_reduction_candidate(func: &Function) -> bool {
    func.blocks.len() > 1
        && (0..func.blocks.len()).any(|bi| {
            func.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = func.insts[iid.index()];
                inst.op == Opcode::Popcnt
                    || (inst.op == Opcode::Load && func.value_type(inst.result) == Some(TypeId::I8))
            })
        })
}

/// Returns `true` if `func` contains at least one loop matching `ByteReductionsPass`.
pub(crate) fn can_vectorize_byte_reduction(
    func: &Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if !has_byte_reduction_candidate(func) || analyses.loop_forest(func).loops.is_empty() {
        return false;
    }
    let (cfg_info, _dom, loops, cold_tiers) = analyses.cfg_dom_loops_cold_tiers(func, module);
    loops.loops.iter().rev().any(|lp| {
        lp.children.is_empty()
            && (analyze_byte_reduction_loop(func, cfg_info, lp, cold_tiers, cfg).is_some()
                || analyze_word_popcnt_loop(func, lp, cold_tiers, cfg).is_some())
    })
}

/// Bounded-chunk 4×16B byte-predicate & byte-popcnt reduction vectorizer (`06-wz-opt.md` §5.3).
pub struct ByteReductionsPass;

impl FunctionPass for ByteReductionsPass {
    fn name(&self) -> &'static str {
        "byte-reductions"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if func.blocks.is_empty()
            || func.name.ends_with(".__wz_v3")
            || !has_byte_reduction_candidate(func)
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
            let next_plan: Option<ReductionPlan> = {
                let (cfg_info, _dom, loops, cold_tiers) =
                    analyses.cfg_dom_loops_cold_tiers(func, module);
                let mut found: Option<ReductionPlan> = None;
                for lp in loops.loops.iter().rev() {
                    if !lp.children.is_empty()
                        || lp.header.index() >= orig_blocks
                        || claimed.contains(&lp.header)
                    {
                        continue;
                    }
                    if let Some(plan) =
                        analyze_byte_reduction_loop(func, cfg_info, lp, cold_tiers, cfg)
                    {
                        found = Some(ReductionPlan::Byte(plan));
                        break;
                    }
                    if let Some(plan) = analyze_word_popcnt_loop(func, lp, cold_tiers, cfg) {
                        found = Some(ReductionPlan::WordPopcnt(plan));
                        break;
                    }
                }
                found
            };

            let Some(plan) = next_plan else {
                break;
            };
            match plan {
                ReductionPlan::Byte(p) => {
                    claimed.insert(p.hdr);
                    let (cfg_info, dom) = analyses.take_cfg_and_dom();
                    emit_byte_reduction_vectorized(
                        func,
                        cfg_info.as_ref().unwrap(),
                        dom.as_ref().unwrap(),
                        &p,
                        cfg,
                    );
                }
                ReductionPlan::WordPopcnt(p) => {
                    claimed.insert(p.hdr);
                    emit_word_popcnt_vectorized(func, &p, cfg);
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

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum LoopShape {
    SingleBlock,
    TwoBlock { body: BlockId },
    /// 3-block diamond: `hdr -> body -> {hdr, inc_bb}`, `inc_bb -> hdr`.
    DiamondToHeader { body: BlockId, inc_bb: BlockId },
    /// 4-block diamond: `hdr -> body -> {latch, inc_bb}`, `inc_bb -> latch`, `latch -> hdr`.
    DiamondWithLatch {
        body: BlockId,
        inc_bb: BlockId,
        latch: BlockId,
    },
}

#[derive(Clone, Debug)]
enum ReductionIvKind {
    IntIndex {
        iv_phi_id: InstId,
        iv_phi: ValueId,
        iv_start: ValueId,
        end_val: ValueId,
        iv_next: ValueId,
        iv_signed: bool,
    },
    /// Pointer-stepping reduction `ptr_phi: ptr` stepping `PtrOffset(ptr_phi, 1)` from
    /// `ptr_start` until reaching `ptr_end` (unsigned `Ne` / `Ult` / `Ugt`).
    PtrStep {
        ptr_phi_id: InstId,
        ptr_phi: ValueId,
        ptr_start: ValueId,
        ptr_end: ValueId,
        ptr_next: ValueId,
    },
}

impl ReductionIvKind {
    #[inline]
    fn iv_phi_id(&self) -> InstId {
        match *self {
            Self::IntIndex { iv_phi_id, .. } => iv_phi_id,
            Self::PtrStep { ptr_phi_id, .. } => ptr_phi_id,
        }
    }

    #[inline]
    fn iv_phi(&self) -> ValueId {
        match *self {
            Self::IntIndex { iv_phi, .. } => iv_phi,
            Self::PtrStep { ptr_phi, .. } => ptr_phi,
        }
    }

    #[inline]
    fn iv_next_val(&self) -> ValueId {
        match *self {
            Self::IntIndex { iv_next, .. } => iv_next,
            Self::PtrStep { ptr_next, .. } => ptr_next,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AddrIndexExt {
    None,
    ZExt64,
    SExt64,
}

#[derive(Clone, Debug)]
enum ByteExpr {
    LoadedByte,
    ConstByte(u8),
    InvariantByte(ValueId),
    Not(Box<ByteExpr>),
    BinOp {
        op: Opcode,
        lhs: Box<ByteExpr>,
        rhs: Box<ByteExpr>,
    },
}

#[derive(Clone, Debug)]
enum BytePred {
    Cmp {
        pred: ICmpPred,
        lhs: ByteExpr,
        rhs: ByteExpr,
    },
    Not(Box<BytePred>),
    BinOp {
        op: Opcode,
        lhs: Box<BytePred>,
        rhs: Box<BytePred>,
    },
}

#[derive(Clone, Debug)]
enum ReductionKind {
    Predicate(BytePred),
    Popcnt,
    /// Unsigned byte sum (`acc += zext(loaded_byte)`), accumulated directly into
    /// four `V128(I32)` vectors via `VecUDot(acc_r, v_r, [1u8; 16])`.
    ByteSum,
}

impl ReductionKind {
    /// Maximum safe inner-chunk iterations:
    /// - `Predicate` / `Popcnt` accumulate into `V128(I8)` lanes (`floor(255 / Delta_max)`).
    /// - `ByteSum` accumulates into 4×`V128(I32)` via `VecUDot`; `262_143 * 64 * 255 = 4_278_173_760 <= u32::MAX`
    ///   guarantees zero `u32` overflow even across the final horizontal `VecReduceAdd`.
    #[inline]
    const fn k_max(&self) -> u64 {
        match self {
            Self::Predicate(_) => 255,
            Self::Popcnt => 31,
            Self::ByteSum => 262_143,
        }
    }

    #[inline]
    const fn is_byte_sum(&self) -> bool {
        matches!(self, Self::ByteSum)
    }
}

enum ReductionPlan {
    Byte(ByteReductionPlan),
    WordPopcnt(WordPopcntPlan),
}

struct WordPopcntPlan {
    ph: BlockId,
    hdr: BlockId,
    ptr_phi_id: InstId,
    ptr_start: ValueId,
    const_byte_off: i64,
    rem_phi_id: InstId,
    rem_ty: TypeId,
    rem_init: ValueId,
    acc_phi_id: InstId,
    acc_ty: TypeId,
    acc_init: ValueId,
    xor_pat: Option<ValueId>,
}

struct ByteReductionPlan {
    shape: LoopShape,
    ph: BlockId,
    hdr: BlockId,
    exit_bb: BlockId,
    iv_kind: ReductionIvKind,
    iv_ty: TypeId,
    acc_phi_id: InstId,
    acc_ty: TypeId,
    acc_init: ValueId,
    acc_next: ValueId,
    ptr_base: ValueId,
    const_byte_off: i64,
    addr_ext: AddrIndexExt,
    kind: ReductionKind,
}

fn defining_inst_id(func: &Function, v: ValueId) -> Option<InstId> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let id = InstId::new(meta.def);
    if id.index() < func.insts.len() && func.inst_links[id.index()].block.is_valid() {
        Some(id)
    } else {
        None
    }
}

fn is_loop_invariant(func: &Function, v: ValueId, loop_blocks: &FxHashSet<BlockId>) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let id = InstId::new(meta.def);
    id.index() < func.inst_links.len() && !loop_blocks.contains(&func.inst_links[id.index()].block)
}

fn detect_loop_shape(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<(LoopShape, BlockId)> {
    let hdr = lp.header;
    let exit_bb = lp.exit_blocks[0];
    if lp.exiting_blocks[0] != hdr {
        return None;
    }
    if lp.blocks.len() == 1 && lp.latches.len() == 1 && lp.latches[0] == hdr {
        return Some((LoopShape::SingleBlock, hdr));
    }
    if lp.blocks.len() == 2
        && lp.latches.len() == 1
        && lp.latches[0] != hdr
        && block_jumps_to(func, lp.latches[0], hdr)
    {
        return Some((LoopShape::TwoBlock { body: lp.latches[0] }, lp.latches[0]));
    }

    let hdr_last = func.blocks[hdr.index()].last_inst;
    if hdr_last.is_invalid() {
        return None;
    }
    let hdr_term = func.insts[hdr_last.index()];
    if hdr_term.op != Opcode::Branch {
        return None;
    }
    let htops = func.inst_raw_operands(&hdr_term);
    if htops.len() < 3 {
        return None;
    }
    let hthen = BlockId::new(htops[1]);
    let helse = BlockId::new(htops[2]);
    let body = if loop_blocks.contains(&hthen) && helse == exit_bb {
        hthen
    } else if loop_blocks.contains(&helse) && hthen == exit_bb {
        helse
    } else {
        return None;
    };
    if body == hdr || cfg_info.preds(body) != [hdr] {
        return None;
    }
    let has_phi = |bb: BlockId| {
        func.block_insts(bb)
            .any(|iid| func.insts[iid.index()].op == Opcode::Phi)
    };

    if lp.blocks.len() == 3 && lp.latches.len() == 2 && !lp.latches.contains(&hdr) {
        let inc_bb = if lp.latches[0] == body {
            lp.latches[1]
        } else if lp.latches[1] == body {
            lp.latches[0]
        } else {
            return None;
        };
        if cfg_info.preds(inc_bb) != [body]
            || !block_jumps_to(func, inc_bb, hdr)
            || has_phi(body)
            || has_phi(inc_bb)
        {
            return None;
        }
        return Some((LoopShape::DiamondToHeader { body, inc_bb }, body));
    }

    if lp.blocks.len() == 4 && lp.latches.len() == 1 && lp.latches[0] != hdr {
        let latch = lp.latches[0];
        if latch == body || !block_jumps_to(func, latch, hdr) {
            return None;
        }
        let inc_bb = lp
            .blocks
            .iter()
            .copied()
            .find(|&b| b != hdr && b != body && b != latch)?;
        let latch_preds = cfg_info.preds(latch);
        if cfg_info.preds(inc_bb) != [body]
            || !block_jumps_to(func, inc_bb, latch)
            || latch_preds.len() != 2
            || !latch_preds.contains(&body)
            || !latch_preds.contains(&inc_bb)
            || has_phi(body)
            || has_phi(inc_bb)
        {
            return None;
        }
        return Some((LoopShape::DiamondWithLatch { body, inc_bb, latch }, body));
    }

    None
}

fn phi_incomings_for_shape(
    func: &Function,
    phi_inst: &Inst,
    shape: LoopShape,
    ph: BlockId,
    latch_opt: Option<BlockId>,
) -> Option<(ValueId, Vec<ValueId>)> {
    let incs = func.phi_incomings(phi_inst);
    match shape {
        LoopShape::DiamondToHeader { body, inc_bb } => {
            if incs.len() != 3 {
                return None;
            }
            let (mut init_v, mut v_body, mut v_inc) = (None, None, None);
            for (pred, v) in incs {
                if pred == ph {
                    init_v = Some(v);
                } else if pred == body {
                    v_body = Some(v);
                } else if pred == inc_bb {
                    v_inc = Some(v);
                } else {
                    return None;
                }
            }
            Some((init_v?, vec![v_body?, v_inc?]))
        }
        LoopShape::SingleBlock | LoopShape::TwoBlock { .. } | LoopShape::DiamondWithLatch { .. } => {
            let latch = latch_opt?;
            if incs.len() != 2 {
                return None;
            }
            let (mut init_v, mut next_v) = (None, None);
            for (pred, v) in incs {
                if pred == ph {
                    init_v = Some(v);
                } else if pred == latch {
                    next_v = Some(v);
                } else {
                    return None;
                }
            }
            Some((init_v?, vec![next_v?]))
        }
    }
}

fn analyze_byte_reduction_loop(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<ByteReductionPlan> {
    if lp.exiting_blocks.len() != 1 || lp.exit_blocks.len() != 1 {
        return None;
    }
    let ph = lp.preheader?;
    let hdr = lp.header;
    let exit_bb = lp.exit_blocks[0];
    if !block_jumps_to(func, ph, hdr) {
        return None;
    }

    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let (shape, body_bb) = detect_loop_shape(func, cfg_info, lp, &loop_blocks)?;
    let latch_opt = if lp.latches.len() == 1 {
        Some(lp.latches[0])
    } else {
        None
    };

    // Header must contain exactly 2 Phis: `iv_phi` and `acc_phi`.
    let header_phis: Vec<InstId> = func
        .block_insts(hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if header_phis.len() != 2 {
        return None;
    }

    let (iv_kind, iv_ty) = match_counted_iv(
        func,
        shape,
        ph,
        hdr,
        latch_opt,
        exit_bb,
        &loop_blocks,
    )?;
    let iv_phi_id = iv_kind.iv_phi_id();
    let iv_phi = iv_kind.iv_phi();
    let iv_next_val = iv_kind.iv_next_val();

    let acc_phi_id = if header_phis[0] == iv_phi_id {
        header_phis[1]
    } else if header_phis[1] == iv_phi_id {
        header_phis[0]
    } else {
        return None;
    };
    let acc_phi_inst = func.insts[acc_phi_id.index()];
    let acc_phi = acc_phi_inst.result;
    let acc_ty = func.value_type(acc_phi)?;
    if !matches!(acc_ty, TypeId::I32 | TypeId::I64 | TypeId::I128) {
        return None;
    }
    let (acc_init, acc_latch_vals) =
        phi_incomings_for_shape(func, &acc_phi_inst, shape, ph, latch_opt)?;
    let acc_next = acc_latch_vals[0];

    // Inspect all instructions in the loop: require pure ops + exactly one non-volatile I8 load.
    let mut load_id: Option<InstId> = None;
    let mut orig_insts: u32 = 0;
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            orig_insts = orig_insts.saturating_add(1);
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Load {
                if bb != body_bb
                    || inst.flags.contains(InstFlags::VOLATILE)
                    || load_id.is_some()
                    || func.value_type(inst.result) != Some(TypeId::I8)
                {
                    return None;
                }
                load_id = Some(iid);
            } else if classify_inst_effect(func, &inst, None) != EffectKind::Pure {
                return None;
            }
        }
    }

    let load_inst_id = load_id?;
    let load_inst = func.insts[load_inst_id.index()];
    let loaded_byte = load_inst.result;
    let lops = func.inst_raw_operands(&load_inst);
    if lops.len() < 2 {
        return None;
    }
    let load_ptr = ValueId::new(lops[0]);
    let (ptr_base, const_byte_off, addr_ext) = match iv_kind {
        ReductionIvKind::IntIndex { .. } => {
            match_byte_addr(func, load_ptr, iv_phi, &loop_blocks)?
        }
        ReductionIvKind::PtrStep { ptr_start, .. } => {
            let off = match_ptr_const_delta(func, load_ptr, iv_phi)?;
            (ptr_start, off, AddrIndexExt::None)
        }
    };

    // Check centralized SizeBudget gate (`06-wz-opt.md` §4.3).
    let tier = cold_tiers.tier(hdr);
    let orig_est_bytes = orig_insts.saturating_mul(cfg.target.avg_inst_bytes);
    let new_est_bytes =
        orig_est_bytes.saturating_add(48u32.saturating_mul(cfg.target.avg_inst_bytes));
    if !allow_loop_expansion(cfg.level, tier, orig_est_bytes, new_est_bytes) {
        return None;
    }

    // Match the reduction update on `acc_next` (or diamond `Branch`/`Switch` arms).
    let kind = match shape {
        LoopShape::SingleBlock | LoopShape::TwoBlock { .. } => {
            match_reduction_kind(func, acc_next, acc_phi, loaded_byte, body_bb, &loop_blocks)?
        }
        LoopShape::DiamondToHeader { body, inc_bb } => {
            let inc_on_inc_bb = match_diamond_acc_pair(
                func,
                acc_latch_vals[0],
                acc_latch_vals[1],
                acc_phi,
                &loop_blocks,
            )?;
            let pred =
                match_diamond_pred(func, body, loaded_byte, &loop_blocks, hdr, inc_bb, inc_on_inc_bb)?;
            ReductionKind::Predicate(pred)
        }
        LoopShape::DiamondWithLatch {
            body,
            inc_bb,
            latch,
        } => {
            let acc_phi_latch_id = defining_inst_id(func, acc_next)?;
            if func.inst_links[acc_phi_latch_id.index()].block != latch {
                return None;
            }
            let acc_latch_inst = func.insts[acc_phi_latch_id.index()];
            if acc_latch_inst.op != Opcode::Phi {
                return None;
            }
            // Reject any extra latch Phis beyond `acc_next` (and optional `iv_next`).
            let iv_next_def = defining_inst_id(func, iv_next_val);
            let latch_phis_ok = func
                .block_insts(latch)
                .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
                .all(|iid| iid == acc_phi_latch_id || Some(iid) == iv_next_def);
            if !latch_phis_ok {
                return None;
            }
            let (v_body, v_inc) =
                phi_two_arm_incomings(func, &acc_latch_inst, body, inc_bb)?;
            let inc_on_inc_bb =
                match_diamond_acc_pair(func, v_body, v_inc, acc_phi, &loop_blocks)?;
            let pred = match_diamond_pred(
                func,
                body,
                loaded_byte,
                &loop_blocks,
                latch,
                inc_bb,
                inc_on_inc_bb,
            )?;
            ReductionKind::Predicate(pred)
        }
    };

    // Verify all external uses of loop-defined values are supported.
    let allowed_external: FxHashSet<ValueId> = match shape {
        LoopShape::SingleBlock => [acc_next, iv_next_val].into_iter().collect(),
        LoopShape::TwoBlock { .. }
        | LoopShape::DiamondToHeader { .. }
        | LoopShape::DiamondWithLatch { .. } => [acc_phi, iv_phi].into_iter().collect(),
    };
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        if loop_blocks.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            for u in inst_value_uses(func, &inst) {
                if !is_loop_invariant(func, u, &loop_blocks) && !allowed_external.contains(&u) {
                    return None;
                }
            }
        }
    }
    if shape == LoopShape::SingleBlock && cfg_info.preds(exit_bb) != [hdr] {
        for bb_idx in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bb_idx);
            if loop_blocks.contains(&bb) {
                continue;
            }
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    let bad_phi = func.phi_incomings(&inst).into_iter().any(|(pred, v)| {
                        (v == acc_next || v == iv_next_val) && (bb != exit_bb || pred != hdr)
                    });
                    if bad_phi {
                        return None;
                    }
                } else if inst_value_uses(func, &inst)
                    .iter()
                    .any(|u| *u == acc_next || *u == iv_next_val)
                {
                    return None;
                }
            }
        }
    }

    Some(ByteReductionPlan {
        shape,
        ph,
        hdr,
        exit_bb,
        iv_kind,
        iv_ty,
        acc_phi_id,
        acc_ty,
        acc_init,
        acc_next,
        ptr_base,
        const_byte_off,
        addr_ext,
        kind,
    })
}

fn phi_two_arm_incomings(
    func: &Function,
    phi_inst: &Inst,
    b0: BlockId,
    b1: BlockId,
) -> Option<(ValueId, ValueId)> {
    let incs = func.phi_incomings(phi_inst);
    if incs.len() != 2 {
        return None;
    }
    let (mut v0, mut v1) = (None, None);
    for (pred, v) in incs {
        if pred == b0 {
            v0 = Some(v);
        } else if pred == b1 {
            v1 = Some(v);
        } else {
            return None;
        }
    }
    Some((v0?, v1?))
}

fn match_diamond_acc_pair(
    func: &Function,
    v_body: ValueId,
    v_inc: ValueId,
    acc_phi: ValueId,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<bool> {
    let is_loop_inc = |v: ValueId| -> bool {
        let Some(id) = defining_inst_id(func, v) else {
            return false;
        };
        let bb = func.inst_links[id.index()].block;
        loop_blocks.contains(&bb) && is_add_const_one(func, v, acc_phi)
    };
    if v_body == acc_phi && is_loop_inc(v_inc) {
        Some(true)
    } else if v_inc == acc_phi && is_loop_inc(v_body) {
        Some(false)
    } else {
        None
    }
}

const MAX_SWITCH_PRED_BYTES: usize = 6;

fn match_diamond_pred(
    func: &Function,
    body: BlockId,
    loaded_byte: ValueId,
    loop_blocks: &FxHashSet<BlockId>,
    stay_bb: BlockId,
    inc_bb: BlockId,
    inc_on_inc_bb: bool,
) -> Option<BytePred> {
    let term_id = func.blocks[body.index()].last_inst;
    if term_id.is_invalid() {
        return None;
    }
    let term = func.insts[term_id.index()];
    let ops = func.inst_raw_operands(&term);
    let (raw_pred, raw_goes_to_inc) = match term.op {
        Opcode::Branch if ops.len() >= 3 => {
            let cond = ValueId::new(ops[0]);
            let t_bb = BlockId::new(ops[1]);
            let f_bb = BlockId::new(ops[2]);
            let goes_to_inc = if t_bb == inc_bb && f_bb == stay_bb {
                true
            } else if t_bb == stay_bb && f_bb == inc_bb {
                false
            } else {
                return None;
            };
            let pred = match_byte_pred(func, cond, loaded_byte, body, loop_blocks, 0)?;
            (pred, goes_to_inc)
        }
        Opcode::Switch if ops.len() >= 2 => {
            let scrut = ValueId::new(ops[0]);
            let default_bb = BlockId::new(ops[1]);
            let (pred, target_bb) =
                match_byte_switch_pred(func, &term, scrut, default_bb, loaded_byte)?;
            let goes_to_inc = if target_bb == inc_bb && default_bb == stay_bb {
                true
            } else if target_bb == stay_bb && default_bb == inc_bb {
                false
            } else {
                return None;
            };
            (pred, goes_to_inc)
        }
        _ => return None,
    };
    Some(if raw_goes_to_inc == inc_on_inc_bb {
        raw_pred
    } else {
        BytePred::Not(Box::new(raw_pred))
    })
}

fn match_byte_switch_pred(
    func: &Function,
    term: &Inst,
    scrut: ValueId,
    default_bb: BlockId,
    loaded_byte: ValueId,
) -> Option<(BytePred, BlockId)> {
    // Accept either raw loaded `i8` or `ZExt(loaded_byte)`.
    let scrut_bits = if scrut == loaded_byte {
        8u8
    } else {
        let sid = defining_inst_id(func, scrut)?;
        let sinst = func.insts[sid.index()];
        if sinst.op != Opcode::ZExt
            || func.inst_raw_operands(&sinst).first().copied() != Some(loaded_byte.raw())
        {
            return None;
        }
        func.value_type(scrut)?.int_bits()?
    };
    let sw = func.aux_switches.get(term.aux as usize)?;
    let mut target_bb: Option<BlockId> = None;
    let mut vals: Vec<u8> = Vec::with_capacity(sw.cases.len());
    for &(k, dest) in &sw.cases {
        if dest == default_bb {
            continue;
        }
        let km = mask_bits(k, scrut_bits);
        if km > u128::from(u8::MAX) {
            continue;
        }
        match target_bb {
            None => target_bb = Some(dest),
            Some(t) if t == dest => {}
            Some(_) => return None,
        }
        vals.push(km as u8);
    }
    let target_bb = target_bb?;
    vals.sort_unstable();
    vals.dedup();
    if vals.is_empty() || vals.len() > MAX_SWITCH_PRED_BYTES {
        return None;
    }
    Some((build_byte_eq_or_tree(&vals), target_bb))
}

fn build_byte_eq_or_tree(vals: &[u8]) -> BytePred {
    debug_assert!(!vals.is_empty());
    if vals.len() == 1 {
        return BytePred::Cmp {
            pred: ICmpPred::Eq,
            lhs: ByteExpr::LoadedByte,
            rhs: ByteExpr::ConstByte(vals[0]),
        };
    }
    let mid = vals.len() / 2;
    BytePred::BinOp {
        op: Opcode::Or,
        lhs: Box::new(build_byte_eq_or_tree(&vals[..mid])),
        rhs: Box::new(build_byte_eq_or_tree(&vals[mid..])),
    }
}

fn match_reduction_kind(
    func: &Function,
    acc_next: ValueId,
    acc_phi: ValueId,
    loaded_byte: ValueId,
    body_bb: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<ReductionKind> {
    let id = defining_inst_id(func, acc_next)?;
    if func.inst_links[id.index()].block != body_bb {
        return None;
    }
    let inst = func.insts[id.index()];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Add if ops.len() >= 2 => {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            let delta = if a == acc_phi {
                b
            } else if b == acc_phi {
                a
            } else {
                return None;
            };
            match_delta_kind(func, delta, loaded_byte, body_bb, loop_blocks)
        }
        Opcode::Select if ops.len() >= 3 => {
            let cond = ValueId::new(ops[0]);
            let tv = ValueId::new(ops[1]);
            let fv = ValueId::new(ops[2]);
            if is_add_const_one(func, tv, acc_phi) && fv == acc_phi {
                let pred = match_byte_pred(func, cond, loaded_byte, body_bb, loop_blocks, 0)?;
                Some(ReductionKind::Predicate(pred))
            } else if tv == acc_phi && is_add_const_one(func, fv, acc_phi) {
                let pred = match_byte_pred(func, cond, loaded_byte, body_bb, loop_blocks, 0)?;
                Some(ReductionKind::Predicate(BytePred::Not(Box::new(pred))))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn match_delta_kind(
    func: &Function,
    delta: ValueId,
    loaded_byte: ValueId,
    body_bb: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<ReductionKind> {
    let id = defining_inst_id(func, delta)?;
    if func.inst_links[id.index()].block != body_bb {
        return None;
    }
    let inst = func.insts[id.index()];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::ZExt if ops.len() == 1 => {
            let src = ValueId::new(ops[0]);
            match func.value_type(src)? {
                TypeId::I1 => {
                    let pred = match_byte_pred(func, src, loaded_byte, body_bb, loop_blocks, 0)?;
                    Some(ReductionKind::Predicate(pred))
                }
                TypeId::I8 => {
                    if src == loaded_byte {
                        return Some(ReductionKind::ByteSum);
                    }
                    let pid = defining_inst_id(func, src)?;
                    let pinst = func.insts[pid.index()];
                    if pinst.op == Opcode::Popcnt
                        && func.inst_raw_operands(&pinst).first().copied()
                            == Some(loaded_byte.raw())
                    {
                        Some(ReductionKind::Popcnt)
                    } else {
                        None
                    }
                }
                _ => {
                    // Handle `ZExt(ZExt(Popcnt(b) -> i32) -> i64)` or `ZExt(Popcnt(ZExt(b)))`.
                    match_delta_kind(func, src, loaded_byte, body_bb, loop_blocks)
                }
            }
        }
        Opcode::Popcnt if ops.len() == 1 => {
            let src = ValueId::new(ops[0]);
            if src == loaded_byte {
                return Some(ReductionKind::Popcnt);
            }
            let zid = defining_inst_id(func, src)?;
            let zinst = func.insts[zid.index()];
            if zinst.op == Opcode::ZExt
                && func.inst_raw_operands(&zinst).first().copied() == Some(loaded_byte.raw())
            {
                Some(ReductionKind::Popcnt)
            } else {
                None
            }
        }
        Opcode::Select if ops.len() >= 3 => {
            let cond = ValueId::new(ops[0]);
            let tv = ValueId::new(ops[1]);
            let fv = ValueId::new(ops[2]);
            let tc = const_int_of(func, tv)?.0;
            let fc = const_int_of(func, fv)?.0;
            if tc == 1 && fc == 0 {
                let pred = match_byte_pred(func, cond, loaded_byte, body_bb, loop_blocks, 0)?;
                Some(ReductionKind::Predicate(pred))
            } else if tc == 0 && fc == 1 {
                let pred = match_byte_pred(func, cond, loaded_byte, body_bb, loop_blocks, 0)?;
                Some(ReductionKind::Predicate(BytePred::Not(Box::new(pred))))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn match_byte_pred(
    func: &Function,
    v: ValueId,
    loaded_byte: ValueId,
    body_bb: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
    depth: u32,
) -> Option<BytePred> {
    if depth > 8 || func.value_type(v) != Some(TypeId::I1) {
        return None;
    }
    let id = defining_inst_id(func, v)?;
    if func.inst_links[id.index()].block != body_bb {
        return None;
    }
    let inst = func.insts[id.index()];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::ICmp if ops.len() >= 2 => {
            let pred = ICmpPred::from_u16(inst.aux)?;
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            let op_ty = func.value_type(a)?;
            if op_ty == TypeId::I8 {
                let lhs = match_byte_expr(func, a, loaded_byte, body_bb, loop_blocks, 0)?;
                let rhs = match_byte_expr(func, b, loaded_byte, body_bb, loop_blocks, 0)?;
                Some(BytePred::Cmp { pred, lhs, rhs })
            } else if op_ty.is_int()
                && matches!(
                    pred,
                    ICmpPred::Eq
                        | ICmpPred::Ne
                        | ICmpPred::Ult
                        | ICmpPred::Ule
                        | ICmpPred::Ugt
                        | ICmpPred::Uge
                )
            {
                // Support `ZExt(byte_expr) <cmp> const_u8`.
                if let Some(lhs) = match_zext_byte_expr(func, a, loaded_byte, body_bb, loop_blocks)
                    && let Some((c, _)) = const_int_of(func, b)
                    && c <= 255
                {
                    return Some(BytePred::Cmp {
                        pred,
                        lhs,
                        rhs: ByteExpr::ConstByte(c as u8),
                    });
                }
                if let Some(rhs) = match_zext_byte_expr(func, b, loaded_byte, body_bb, loop_blocks)
                    && let Some((c, _)) = const_int_of(func, a)
                    && c <= 255
                {
                    return Some(BytePred::Cmp {
                        pred,
                        lhs: ByteExpr::ConstByte(c as u8),
                        rhs,
                    });
                }
                None
            } else {
                None
            }
        }
        Opcode::Not if ops.len() == 1 => {
            let inner =
                match_byte_pred(func, ValueId::new(ops[0]), loaded_byte, body_bb, loop_blocks, depth + 1)?;
            Some(BytePred::Not(Box::new(inner)))
        }
        Opcode::And | Opcode::Or | Opcode::Xor if ops.len() >= 2 => {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if inst.op == Opcode::And
                && let Some(bitset_pred) =
                    match_bitset_byte_pred(func, a, b, loaded_byte, body_bb, loop_blocks).or_else(
                        || match_bitset_byte_pred(func, b, a, loaded_byte, body_bb, loop_blocks),
                    )
            {
                return Some(bitset_pred);
            }
            let lhs = match_byte_pred(func, a, loaded_byte, body_bb, loop_blocks, depth + 1)?;
            let rhs = match_byte_pred(func, b, loaded_byte, body_bb, loop_blocks, depth + 1)?;
            Some(BytePred::BinOp {
                op: inst.op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            })
        }
        _ => None,
    }
}

/// Decodes a 64-bit constant bitset byte-membership predicate of the shape produced by
/// `SwitchBitTestPass` (including when lowered inside a closure prior to inlining into a loop):
/// `in_rng = ICmp(Ult|Ule, shifted, span)` AND `((const_mask >> safe_sh) & 1) != 0`,
/// where `shifted` is `ZExt(loaded_byte)` or `Sub(ZExt(loaded_byte), base)` (`base <= 255`),
/// `safe_sh` is `shifted` or `Select(in_rng, shifted, _)`, and `1..=6` matching byte values exist.
fn match_bitset_byte_pred(
    func: &Function,
    in_rng_val: ValueId,
    bit_set_val: ValueId,
    loaded_byte: ValueId,
    body_bb: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<BytePred> {
    let rng_id = defining_inst_id(func, in_rng_val)?;
    if func.inst_links[rng_id.index()].block != body_bb {
        return None;
    }
    let rng_inst = func.insts[rng_id.index()];
    if rng_inst.op != Opcode::ICmp {
        return None;
    }
    let rng_ops = func.inst_raw_operands(&rng_inst);
    if rng_ops.len() < 2 {
        return None;
    }
    let rng_pred = ICmpPred::from_u16(rng_inst.aux)?;
    let (shifted, span) = match rng_pred {
        ICmpPred::Ult => {
            let s = ValueId::new(rng_ops[0]);
            let (c, _) = const_int_of(func, ValueId::new(rng_ops[1]))?;
            (s, c)
        }
        ICmpPred::Ule => {
            let s = ValueId::new(rng_ops[0]);
            let (c, _) = const_int_of(func, ValueId::new(rng_ops[1]))?;
            (s, c.checked_add(1)?)
        }
        ICmpPred::Ugt => {
            let s = ValueId::new(rng_ops[1]);
            let (c, _) = const_int_of(func, ValueId::new(rng_ops[0]))?;
            (s, c)
        }
        ICmpPred::Uge => {
            let s = ValueId::new(rng_ops[1]);
            let (c, _) = const_int_of(func, ValueId::new(rng_ops[0]))?;
            (s, c.checked_add(1)?)
        }
        _ => return None,
    };
    if span == 0 || span > 64 || func.value_type(shifted) != Some(TypeId::I64) {
        return None;
    }

    let shift_base: u64 = if matches!(
        match_zext_byte_expr(func, shifted, loaded_byte, body_bb, loop_blocks),
        Some(ByteExpr::LoadedByte)
    ) {
        0
    } else {
        let sh_id = defining_inst_id(func, shifted)?;
        if func.inst_links[sh_id.index()].block != body_bb {
            return None;
        }
        let sh_inst = func.insts[sh_id.index()];
        if sh_inst.op != Opcode::Sub {
            return None;
        }
        let sh_ops = func.inst_raw_operands(&sh_inst);
        if sh_ops.len() < 2 {
            return None;
        }
        if !matches!(
            match_zext_byte_expr(
                func,
                ValueId::new(sh_ops[0]),
                loaded_byte,
                body_bb,
                loop_blocks,
            ),
            Some(ByteExpr::LoadedByte)
        ) {
            return None;
        }
        let (base_c, _) = const_int_of(func, ValueId::new(sh_ops[1]))?;
        if base_c > 255 {
            return None;
        }
        base_c as u64
    };

    let bs_id = defining_inst_id(func, bit_set_val)?;
    if func.inst_links[bs_id.index()].block != body_bb {
        return None;
    }
    let bs_inst = func.insts[bs_id.index()];
    let bs_ops = func.inst_raw_operands(&bs_inst);
    let (shr_cand, needs_and_one) = match bs_inst.op {
        Opcode::ICmp if bs_ops.len() >= 2 => {
            let p = ICmpPred::from_u16(bs_inst.aux)?;
            let a = ValueId::new(bs_ops[0]);
            let b = ValueId::new(bs_ops[1]);
            match p {
                ICmpPred::Ne if const_int_of(func, b).is_some_and(|(c, _)| c == 0) => (a, true),
                ICmpPred::Ne if const_int_of(func, a).is_some_and(|(c, _)| c == 0) => (b, true),
                ICmpPred::Eq if const_int_of(func, b).is_some_and(|(c, _)| c == 1) => (a, true),
                ICmpPred::Eq if const_int_of(func, a).is_some_and(|(c, _)| c == 1) => (b, true),
                _ => return None,
            }
        }
        Opcode::Trunc if bs_ops.len() == 1 && func.value_type(bit_set_val) == Some(TypeId::I1) => {
            (ValueId::new(bs_ops[0]), false)
        }
        _ => return None,
    };

    let shr_val = {
        let cid = defining_inst_id(func, shr_cand)?;
        if func.inst_links[cid.index()].block != body_bb {
            return None;
        }
        let cinst = func.insts[cid.index()];
        if cinst.op == Opcode::And {
            let cops = func.inst_raw_operands(&cinst);
            if cops.len() < 2 {
                return None;
            }
            let a = ValueId::new(cops[0]);
            let b = ValueId::new(cops[1]);
            if const_int_of(func, b).is_some_and(|(c, _)| c == 1) {
                a
            } else if const_int_of(func, a).is_some_and(|(c, _)| c == 1) {
                b
            } else {
                return None;
            }
        } else if !needs_and_one {
            shr_cand
        } else {
            return None;
        }
    };

    let shr_id = defining_inst_id(func, shr_val)?;
    if func.inst_links[shr_id.index()].block != body_bb {
        return None;
    }
    let shr_inst = func.insts[shr_id.index()];
    if shr_inst.op != Opcode::LShr {
        return None;
    }
    let shr_ops = func.inst_raw_operands(&shr_inst);
    if shr_ops.len() < 2 || func.value_type(shr_val) != Some(TypeId::I64) {
        return None;
    }
    let (mask_raw, _) = const_int_of(func, ValueId::new(shr_ops[0]))?;
    let mask = mask_raw as u64;
    let sh_amt = ValueId::new(shr_ops[1]);
    let sh_ok = if sh_amt == shifted {
        true
    } else if let Some(sel_id) = defining_inst_id(func, sh_amt) {
        if func.inst_links[sel_id.index()].block != body_bb {
            false
        } else {
            let sel = func.insts[sel_id.index()];
            let sops = func.inst_raw_operands(&sel);
            sel.op == Opcode::Select
                && sops.len() >= 3
                && ValueId::new(sops[0]) == in_rng_val
                && ValueId::new(sops[1]) == shifted
        }
    } else {
        false
    };
    if !sh_ok {
        return None;
    }

    let mut vals: Vec<u8> = Vec::with_capacity(6);
    for k in 0..(span as u64) {
        if ((mask >> k) & 1) != 0 {
            let bv = shift_base + k;
            if bv <= 255 {
                if vals.len() >= 6 {
                    return None;
                }
                vals.push(bv as u8);
            }
        }
    }
    if vals.is_empty() {
        return None;
    }
    Some(build_byte_eq_or_tree(&vals))
}

fn match_zext_byte_expr(
    func: &Function,
    v: ValueId,
    loaded_byte: ValueId,
    body_bb: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<ByteExpr> {
    let id = defining_inst_id(func, v)?;
    let inst = func.insts[id.index()];
    if inst.op != Opcode::ZExt {
        return None;
    }
    let src = ValueId::new(*func.inst_raw_operands(&inst).first()?);
    match_byte_expr(func, src, loaded_byte, body_bb, loop_blocks, 0)
}

fn match_byte_expr(
    func: &Function,
    v: ValueId,
    loaded_byte: ValueId,
    body_bb: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
    depth: u32,
) -> Option<ByteExpr> {
    if depth > 8 || func.value_type(v) != Some(TypeId::I8) {
        return None;
    }
    if v == loaded_byte {
        return Some(ByteExpr::LoadedByte);
    }
    if let Some((c, _)) = const_int_of(func, v) {
        return Some(ByteExpr::ConstByte(c as u8));
    }
    if is_loop_invariant(func, v, loop_blocks) {
        return Some(ByteExpr::InvariantByte(v));
    }
    let id = defining_inst_id(func, v)?;
    if func.inst_links[id.index()].block != body_bb {
        return None;
    }
    let inst = func.insts[id.index()];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Not if ops.len() == 1 => {
            let x = match_byte_expr(func, ValueId::new(ops[0]), loaded_byte, body_bb, loop_blocks, depth + 1)?;
            Some(ByteExpr::Not(Box::new(x)))
        }
        Opcode::And | Opcode::Or | Opcode::Xor | Opcode::Add | Opcode::Sub if ops.len() >= 2 => {
            let lhs =
                match_byte_expr(func, ValueId::new(ops[0]), loaded_byte, body_bb, loop_blocks, depth + 1)?;
            let rhs =
                match_byte_expr(func, ValueId::new(ops[1]), loaded_byte, body_bb, loop_blocks, depth + 1)?;
            Some(ByteExpr::BinOp {
                op: inst.op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            })
        }
        _ => None,
    }
}

fn match_byte_addr(
    func: &Function,
    ptr: ValueId,
    iv_phi: ValueId,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<(ValueId, i64, AddrIndexExt)> {
    let mut cur_ptr = ptr;
    let mut extra_off: i64 = 0;

    for _ in 0..4 {
        let id = defining_inst_id(func, cur_ptr)?;
        let inst = func.insts[id.index()];
        if inst.op != Opcode::PtrOffset {
            return None;
        }
        let ops = func.inst_raw_operands(&inst);
        if ops.len() < 2 {
            return None;
        }
        let base = ValueId::new(ops[0]);
        let off = ValueId::new(ops[1]);
        if let Some((c, w)) = const_int_of(func, off) {
            let cs = i64::try_from(sign_extend_bits(c, w)).ok()?;
            extra_off = extra_off.checked_add(cs)?;
            cur_ptr = base;
            continue;
        }
        if let Some((off_c, ext)) = match_iv_plus_const(func, off, iv_phi) {
            let (root, base_c) = peel_invariant_ptr_const(func, base, loop_blocks)?;
            let total = extra_off.checked_add(off_c)?.checked_add(base_c)?;
            return Some((root, total, ext));
        }
        return None;
    }
    None
}

fn peel_invariant_ptr_const(
    func: &Function,
    mut ptr: ValueId,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<(ValueId, i64)> {
    let mut acc: i64 = 0;
    for _ in 0..4 {
        if let Some(id) = defining_inst_id(func, ptr) {
            let inst = func.insts[id.index()];
            if inst.op == Opcode::PtrOffset {
                let ops = func.inst_raw_operands(&inst);
                if ops.len() >= 2
                    && let Some((c, w)) = const_int_of(func, ValueId::new(ops[1]))
                {
                    let cs = i64::try_from(sign_extend_bits(c, w)).ok()?;
                    acc = acc.checked_add(cs)?;
                    ptr = ValueId::new(ops[0]);
                    continue;
                }
            }
        }
        break;
    }
    if is_loop_invariant(func, ptr, loop_blocks) {
        Some((ptr, acc))
    } else {
        None
    }
}

fn match_iv_plus_const(func: &Function, val: ValueId, iv_phi: ValueId) -> Option<(i64, AddrIndexExt)> {
    match_iv_plus_const_inner(func, val, iv_phi, AddrIndexExt::None)
}

fn match_iv_plus_const_inner(
    func: &Function,
    val: ValueId,
    iv_phi: ValueId,
    enclosing_ext: AddrIndexExt,
) -> Option<(i64, AddrIndexExt)> {
    if val == iv_phi {
        return Some((0, enclosing_ext));
    }
    let id = defining_inst_id(func, val)?;
    let inst = func.insts[id.index()];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::ZExt if ops.len() == 1 && func.value_type(val) == Some(TypeId::I64) => {
            if enclosing_ext != AddrIndexExt::None {
                return None;
            }
            match_iv_plus_const_inner(func, ValueId::new(ops[0]), iv_phi, AddrIndexExt::ZExt64)
        }
        Opcode::SExt if ops.len() == 1 && func.value_type(val) == Some(TypeId::I64) => {
            if enclosing_ext != AddrIndexExt::None {
                return None;
            }
            match_iv_plus_const_inner(func, ValueId::new(ops[0]), iv_phi, AddrIndexExt::SExt64)
        }
        Opcode::Add | Opcode::Sub if ops.len() >= 2 => {
            let val_ty = func.value_type(val)?;
            match enclosing_ext {
                AddrIndexExt::ZExt64 => {
                    if !inst.flags.contains(InstFlags::NUW) {
                        return None;
                    }
                }
                AddrIndexExt::SExt64 => {
                    if !inst.flags.contains(InstFlags::NSW) {
                        return None;
                    }
                }
                AddrIndexExt::None => {
                    if val_ty != TypeId::I64 && !inst.flags.contains(InstFlags::NSW) {
                        return None;
                    }
                }
            }
            let decode_const = |c: u128, w: u8| -> Option<i64> {
                match enclosing_ext {
                    AddrIndexExt::ZExt64 => i64::try_from(mask_bits(c, w)).ok(),
                    AddrIndexExt::SExt64 | AddrIndexExt::None => {
                        i64::try_from(sign_extend_bits(c, w)).ok()
                    }
                }
            };
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if inst.op == Opcode::Add {
                if let Some((c, w)) = const_int_of(func, b)
                    && let Some((inner, ext)) =
                        match_iv_plus_const_inner(func, a, iv_phi, enclosing_ext)
                {
                    let cs = decode_const(c, w)?;
                    return Some((inner.checked_add(cs)?, ext));
                }
                if let Some((c, w)) = const_int_of(func, a)
                    && let Some((inner, ext)) =
                        match_iv_plus_const_inner(func, b, iv_phi, enclosing_ext)
                {
                    let cs = decode_const(c, w)?;
                    return Some((inner.checked_add(cs)?, ext));
                }
                None
            } else {
                if let Some((c, w)) = const_int_of(func, b)
                    && let Some((inner, ext)) =
                        match_iv_plus_const_inner(func, a, iv_phi, enclosing_ext)
                {
                    let cs = decode_const(c, w)?;
                    return Some((inner.checked_sub(cs)?, ext));
                }
                None
            }
        }
        _ => None,
    }
}

fn is_iv_step_one(func: &Function, val: ValueId, base: ValueId, is_ptr: bool) -> bool {
    if is_ptr {
        is_ptr_offset_const(func, val, base, 1)
    } else {
        is_add_const_one(func, val, base)
    }
}

fn extract_iv_next(
    func: &Function,
    shape: LoopShape,
    latch_vals: &[ValueId],
    iv_phi: ValueId,
    is_ptr: bool,
) -> Option<ValueId> {
    match shape {
        LoopShape::SingleBlock | LoopShape::TwoBlock { .. } => {
            let &v = latch_vals.first()?;
            is_iv_step_one(func, v, iv_phi, is_ptr).then_some(v)
        }
        LoopShape::DiamondToHeader { .. } => {
            if latch_vals.len() != 2 {
                return None;
            }
            let (vb, vi) = (latch_vals[0], latch_vals[1]);
            (is_iv_step_one(func, vb, iv_phi, is_ptr) && is_iv_step_one(func, vi, iv_phi, is_ptr))
                .then_some(vb)
        }
        LoopShape::DiamondWithLatch {
            body,
            inc_bb,
            latch,
        } => {
            let &v = latch_vals.first()?;
            if is_iv_step_one(func, v, iv_phi, is_ptr) {
                return Some(v);
            }
            let vid = defining_inst_id(func, v)?;
            if func.inst_links[vid.index()].block != latch {
                return None;
            }
            let vinst = func.insts[vid.index()];
            if vinst.op != Opcode::Phi {
                return None;
            }
            let (vb, vi) = phi_two_arm_incomings(func, &vinst, body, inc_bb)?;
            (is_iv_step_one(func, vb, iv_phi, is_ptr) && is_iv_step_one(func, vi, iv_phi, is_ptr))
                .then_some(v)
        }
    }
}

fn match_counted_iv(
    func: &Function,
    shape: LoopShape,
    ph: BlockId,
    hdr: BlockId,
    latch_opt: Option<BlockId>,
    exit_bb: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<(ReductionIvKind, TypeId)> {
    let term_id = func.blocks[hdr.index()].last_inst;
    if term_id.is_invalid() {
        return None;
    }
    let term = func.insts[term_id.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let tops = func.inst_raw_operands(&term);
    if tops.len() < 3 {
        return None;
    }
    let cond_val = ValueId::new(tops[0]);
    let then_bb = BlockId::new(tops[1]);
    let else_bb = BlockId::new(tops[2]);
    let cont_bb = match shape {
        LoopShape::SingleBlock => hdr,
        LoopShape::TwoBlock { body }
        | LoopShape::DiamondToHeader { body, .. }
        | LoopShape::DiamondWithLatch { body, .. } => body,
    };
    let cont_on_true = if then_bb == cont_bb && else_bb == exit_bb {
        true
    } else if then_bb == exit_bb && else_bb == cont_bb {
        false
    } else {
        return None;
    };

    let cond_id = defining_inst_id(func, cond_val)?;
    let cond_inst = func.insts[cond_id.index()];
    if cond_inst.op != Opcode::ICmp {
        return None;
    }
    let raw_pred = ICmpPred::from_u16(cond_inst.aux)?;
    let pred = if cont_on_true {
        raw_pred
    } else {
        invert_pred(raw_pred)
    };
    let cops = func.inst_raw_operands(&cond_inst);
    if cops.len() < 2 {
        return None;
    }
    let lhs = ValueId::new(cops[0]);
    let rhs = ValueId::new(cops[1]);
    let int_candidates: [(ValueId, ValueId, bool); 2] = match pred {
        ICmpPred::Ult => [(lhs, rhs, false), (ValueId::INVALID, ValueId::INVALID, false)],
        ICmpPred::Slt => [(lhs, rhs, true), (ValueId::INVALID, ValueId::INVALID, false)],
        ICmpPred::Ugt => [(rhs, lhs, false), (ValueId::INVALID, ValueId::INVALID, false)],
        ICmpPred::Sgt => [(rhs, lhs, true), (ValueId::INVALID, ValueId::INVALID, false)],
        // `iv_next != end` / `iv != end` is exact whenever `iv_start <u end` (guarded in `ph`),
        // while `iv_start >=u end` falls through untouched to the original scalar loop.
        ICmpPred::Ne => [(lhs, rhs, false), (rhs, lhs, false)],
        _ => return None,
    };
    let ptr_candidates: [(ValueId, ValueId); 2] = match pred {
        ICmpPred::Ult => [(lhs, rhs), (ValueId::INVALID, ValueId::INVALID)],
        ICmpPred::Ugt => [(rhs, lhs), (ValueId::INVALID, ValueId::INVALID)],
        ICmpPred::Ne => [(lhs, rhs), (rhs, lhs)],
        _ => [(ValueId::INVALID, ValueId::INVALID); 2],
    };

    for pid in func
        .block_insts(hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
    {
        let pinst = func.insts[pid.index()];
        let ty = func.value_type(pinst.result)?;
        if ty == TypeId::PTR {
            let Some((ptr_start, latch_vals)) =
                phi_incomings_for_shape(func, &pinst, shape, ph, latch_opt)
            else {
                continue;
            };
            let Some(ptr_next) = extract_iv_next(func, shape, &latch_vals, pinst.result, true)
            else {
                continue;
            };
            let expected_tested = match shape {
                LoopShape::SingleBlock => ptr_next,
                LoopShape::TwoBlock { .. }
                | LoopShape::DiamondToHeader { .. }
                | LoopShape::DiamondWithLatch { .. } => pinst.result,
            };
            for (tested_val, ptr_end) in ptr_candidates {
                if tested_val.is_valid()
                    && tested_val == expected_tested
                    && func.value_type(ptr_end) == Some(TypeId::PTR)
                    && is_loop_invariant(func, ptr_end, loop_blocks)
                {
                    return Some((
                        ReductionIvKind::PtrStep {
                            ptr_phi_id: pid,
                            ptr_phi: pinst.result,
                            ptr_start,
                            ptr_end,
                            ptr_next,
                        },
                        TypeId::I64,
                    ));
                }
            }
            continue;
        }
        if !matches!(ty, TypeId::I32 | TypeId::I64) {
            continue;
        }
        let Some((iv_start, latch_vals)) =
            phi_incomings_for_shape(func, &pinst, shape, ph, latch_opt)
        else {
            continue;
        };
        let Some(iv_next) = extract_iv_next(func, shape, &latch_vals, pinst.result, false) else {
            continue;
        };
        let expected_tested = match shape {
            LoopShape::SingleBlock => iv_next,
            LoopShape::TwoBlock { .. }
            | LoopShape::DiamondToHeader { .. }
            | LoopShape::DiamondWithLatch { .. } => pinst.result,
        };
        for (tested_val, end_val, iv_signed) in int_candidates {
            if tested_val.is_valid()
                && tested_val == expected_tested
                && is_loop_invariant(func, end_val, loop_blocks)
            {
                return Some((
                    ReductionIvKind::IntIndex {
                        iv_phi_id: pid,
                        iv_phi: pinst.result,
                        iv_start,
                        end_val,
                        iv_next,
                        iv_signed,
                    },
                    ty,
                ));
            }
        }
    }
    None
}

fn is_add_const_one(func: &Function, val: ValueId, base: ValueId) -> bool {
    let Some(id) = defining_inst_id(func, val) else {
        return false;
    };
    let inst = func.insts[id.index()];
    if inst.op != Opcode::Add {
        return false;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return false;
    }
    let a = ValueId::new(ops[0]);
    let b = ValueId::new(ops[1]);
    (a == base && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
        || (b == base && const_int_of(func, a).is_some_and(|(c, _)| c == 1))
}

fn invert_pred(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
        ICmpPred::Sge => ICmpPred::Slt,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Uge => ICmpPred::Ult,
    }
}

fn block_jumps_to(func: &Function, bb: BlockId, target: BlockId) -> bool {
    let last = func.blocks[bb.index()].last_inst;
    if last.is_invalid() || last.index() >= func.insts.len() {
        return false;
    }
    let inst = func.insts[last.index()];
    inst.op == Opcode::Jump && func.inst_raw_operands(&inst).first().copied() == Some(target.raw())
}

// ---------------------------------------------------------------------------
// Bounded-Chunk 4×16B + 1×16B + Scalar Tail Emission
// ---------------------------------------------------------------------------

struct PredSplatEnv {
    vec_ty: TypeId,
    ones_vec: ValueId,
    const_vecs: FxHashMap<u8, ValueId>,
    inv_vecs: FxHashMap<ValueId, ValueId>,
}

fn analyze_word_popcnt_loop(
    func: &Function,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<WordPopcntPlan> {
    if lp.blocks.len() != 2
        || lp.latches.len() != 1
        || lp.exiting_blocks.len() != 1
        || lp.exit_blocks.len() != 1
    {
        return None;
    }
    let ph = lp.preheader?;
    let hdr = lp.header;
    let body = lp.latches[0];
    let exit_bb = lp.exit_blocks[0];
    if body == hdr
        || lp.exiting_blocks[0] != hdr
        || !block_jumps_to(func, ph, hdr)
        || !block_jumps_to(func, body, hdr)
    {
        return None;
    }
    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();

    // Header must have 3 Phis: `ptr_phi (ptr, += 8)`, `rem_phi (i32|i64, -= 8)`, `acc_phi (i32|i64|i128)`.
    let header_phis: Vec<InstId> = func
        .block_insts(hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if header_phis.len() != 3 {
        return None;
    }

    // Parse header branch: `rem >=u 8` (or `rem >u 7`) -> `body`, else `exit_bb`.
    let term_id = func.blocks[hdr.index()].last_inst;
    if term_id.is_invalid() {
        return None;
    }
    let term = func.insts[term_id.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let tops = func.inst_raw_operands(&term);
    if tops.len() < 3 {
        return None;
    }
    let cond_val = ValueId::new(tops[0]);
    let then_bb = BlockId::new(tops[1]);
    let else_bb = BlockId::new(tops[2]);
    let cont_on_true = if then_bb == body && else_bb == exit_bb {
        true
    } else if then_bb == exit_bb && else_bb == body {
        false
    } else {
        return None;
    };
    let cond_id = defining_inst_id(func, cond_val)?;
    let cond_inst = func.insts[cond_id.index()];
    if cond_inst.op != Opcode::ICmp {
        return None;
    }
    let raw_pred = ICmpPred::from_u16(cond_inst.aux)?;
    let pred = if cont_on_true {
        raw_pred
    } else {
        invert_pred(raw_pred)
    };
    let cops = func.inst_raw_operands(&cond_inst);
    if cops.len() < 2 {
        return None;
    }
    let lhs = ValueId::new(cops[0]);
    let rhs = ValueId::new(cops[1]);
    let tested_rem = match pred {
        ICmpPred::Uge if const_int_of(func, rhs).is_some_and(|(c, _)| c == 8) => lhs,
        ICmpPred::Ugt if const_int_of(func, rhs).is_some_and(|(c, _)| c == 7) => lhs,
        ICmpPred::Ule if const_int_of(func, lhs).is_some_and(|(c, _)| c == 8) => rhs,
        ICmpPred::Ult if const_int_of(func, lhs).is_some_and(|(c, _)| c == 7) => rhs,
        _ => return None,
    };

    let mut ptr_part = None;
    let mut rem_part = None;
    let mut acc_part = None;
    for &pid in &header_phis {
        let pinst = func.insts[pid.index()];
        let ty = func.value_type(pinst.result)?;
        let incs = func.phi_incomings(&pinst);
        if incs.len() != 2 {
            return None;
        }
        let mut init_v = None;
        let mut next_v = None;
        for (p, v) in incs {
            if p == ph {
                init_v = Some(v);
            } else if p == body {
                next_v = Some(v);
            } else {
                return None;
            }
        }
        let (init_v, next_v) = (init_v?, next_v?);
        if ty == TypeId::PTR && is_ptr_offset_const(func, next_v, pinst.result, 8) {
            ptr_part = Some((pid, pinst.result, init_v));
        } else if pinst.result == tested_rem
            && matches!(ty, TypeId::I32 | TypeId::I64)
            && is_sub_const(func, next_v, pinst.result, 8)
        {
            rem_part = Some((pid, pinst.result, ty, init_v));
        } else if matches!(ty, TypeId::I32 | TypeId::I64 | TypeId::I128) {
            acc_part = Some((pid, pinst.result, ty, init_v, next_v));
        } else {
            return None;
        }
    }
    let (ptr_phi_id, ptr_phi, ptr_start) = ptr_part?;
    let (rem_phi_id, rem_phi, rem_ty, rem_init) = rem_part?;
    let (acc_phi_id, acc_phi, acc_ty, acc_init, acc_next) = acc_part?;

    // Loop must be pure + exactly one non-volatile `I64` Load in `body`.
    let mut load_id: Option<InstId> = None;
    let mut orig_insts: u32 = 0;
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            orig_insts = orig_insts.saturating_add(1);
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Load {
                if bb != body
                    || inst.flags.contains(InstFlags::VOLATILE)
                    || load_id.is_some()
                    || func.value_type(inst.result) != Some(TypeId::I64)
                {
                    return None;
                }
                load_id = Some(iid);
            } else if classify_inst_effect(func, &inst, None) != EffectKind::Pure {
                return None;
            }
        }
    }
    let load_inst = func.insts[load_id?.index()];
    let loaded_word = load_inst.result;
    let load_ptr = ValueId::new(*func.inst_raw_operands(&load_inst).first()?);
    let const_byte_off = match_ptr_const_delta(func, load_ptr, ptr_phi)?;

    let tier = cold_tiers.tier(hdr);
    let orig_est_bytes = orig_insts.saturating_mul(cfg.target.avg_inst_bytes);
    let new_est_bytes =
        orig_est_bytes.saturating_add(48u32.saturating_mul(cfg.target.avg_inst_bytes));
    if !allow_loop_expansion(cfg.level, tier, orig_est_bytes, new_est_bytes) {
        return None;
    }

    // Match `acc_next = add(acc_phi, [zext/trunc]* popcnt(loaded_word [^ inv_pat]))`.
    let acc_id = defining_inst_id(func, acc_next)?;
    if func.inst_links[acc_id.index()].block != body {
        return None;
    }
    let acc_inst = func.insts[acc_id.index()];
    if acc_inst.op != Opcode::Add {
        return None;
    }
    let aops = func.inst_raw_operands(&acc_inst);
    if aops.len() < 2 {
        return None;
    }
    let delta = if ValueId::new(aops[0]) == acc_phi {
        ValueId::new(aops[1])
    } else if ValueId::new(aops[1]) == acc_phi {
        ValueId::new(aops[0])
    } else {
        return None;
    };
    let xor_pat = match_word_popcnt_delta(func, delta, loaded_word, body, &loop_blocks)?;

    // Only header Phis (`ptr_phi`, `rem_phi`, `acc_phi`) may be used outside the loop.
    let allowed: FxHashSet<ValueId> = [ptr_phi, rem_phi, acc_phi].into_iter().collect();
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        if loop_blocks.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            for u in inst_value_uses(func, &inst) {
                if !is_loop_invariant(func, u, &loop_blocks) && !allowed.contains(&u) {
                    return None;
                }
            }
        }
    }

    Some(WordPopcntPlan {
        ph,
        hdr,
        ptr_phi_id,
        ptr_start,
        const_byte_off,
        rem_phi_id,
        rem_ty,
        rem_init,
        acc_phi_id,
        acc_ty,
        acc_init,
        xor_pat,
    })
}

fn is_ptr_offset_const(func: &Function, val: ValueId, base: ValueId, step: i128) -> bool {
    let Some(id) = defining_inst_id(func, val) else {
        return false;
    };
    let inst = func.insts[id.index()];
    if inst.op != Opcode::PtrOffset {
        return false;
    }
    let ops = func.inst_raw_operands(&inst);
    ops.len() >= 2
        && ValueId::new(ops[0]) == base
        && const_int_of(func, ValueId::new(ops[1]))
            .is_some_and(|(c, w)| sign_extend_bits(c, w) == step)
}

fn is_sub_const(func: &Function, val: ValueId, base: ValueId, step: u128) -> bool {
    let Some(id) = defining_inst_id(func, val) else {
        return false;
    };
    let inst = func.insts[id.index()];
    if inst.op != Opcode::Sub {
        return false;
    }
    let ops = func.inst_raw_operands(&inst);
    ops.len() >= 2
        && ValueId::new(ops[0]) == base
        && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == step)
}

fn match_ptr_const_delta(func: &Function, mut ptr: ValueId, target_phi: ValueId) -> Option<i64> {
    let mut acc: i64 = 0;
    for _ in 0..4 {
        if ptr == target_phi {
            return Some(acc);
        }
        let id = defining_inst_id(func, ptr)?;
        let inst = func.insts[id.index()];
        if inst.op != Opcode::PtrOffset {
            return None;
        }
        let ops = func.inst_raw_operands(&inst);
        if ops.len() < 2 {
            return None;
        }
        let (c, w) = const_int_of(func, ValueId::new(ops[1]))?;
        let cs = i64::try_from(sign_extend_bits(c, w)).ok()?;
        acc = acc.checked_add(cs)?;
        ptr = ValueId::new(ops[0]);
    }
    if ptr == target_phi { Some(acc) } else { None }
}

/// Unwraps `ZExt` / lossless `Trunc(>= 8 bits)` around `Popcnt(loaded_word [^ inv_pat])`,
/// returning `Some(None)` for plain popcnt or `Some(Some(pat))` for `xor pat`.
fn match_word_popcnt_delta(
    func: &Function,
    mut v: ValueId,
    loaded_word: ValueId,
    body_bb: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<Option<ValueId>> {
    for _ in 0..4 {
        let id = defining_inst_id(func, v)?;
        if func.inst_links[id.index()].block != body_bb {
            return None;
        }
        let inst = func.insts[id.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::ZExt if ops.len() == 1 => {
                v = ValueId::new(ops[0]);
            }
            Opcode::Trunc if ops.len() == 1 => {
                // `popcnt(u64)` is in `0..=64`, so truncating to `>= 8` bits is lossless.
                if func.value_type(v)?.int_bits()? < 8 {
                    return None;
                }
                v = ValueId::new(ops[0]);
            }
            Opcode::Popcnt if ops.len() == 1 => {
                let src = ValueId::new(ops[0]);
                if src == loaded_word {
                    return Some(None);
                }
                let xid = defining_inst_id(func, src)?;
                if func.inst_links[xid.index()].block != body_bb {
                    return None;
                }
                let xinst = func.insts[xid.index()];
                if xinst.op != Opcode::Xor {
                    return None;
                }
                let xops = func.inst_raw_operands(&xinst);
                if xops.len() < 2 {
                    return None;
                }
                let xa = ValueId::new(xops[0]);
                let xb = ValueId::new(xops[1]);
                if xa == loaded_word && is_loop_invariant(func, xb, loop_blocks) {
                    return Some(Some(xb));
                }
                if xb == loaded_word && is_loop_invariant(func, xa, loop_blocks) {
                    return Some(Some(xa));
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

fn emit_csa(em: &mut BlockEmitter<'_>, a: ValueId, b: ValueId, c: ValueId) -> (ValueId, ValueId) {
    let u = em.binop(Opcode::Xor, InstFlags::NONE, a, b);
    let ab = em.binop(Opcode::And, InstFlags::NONE, a, b);
    let uc = em.binop(Opcode::And, InstFlags::NONE, u, c);
    let hi = em.binop(Opcode::Or, InstFlags::NONE, ab, uc);
    let lo = em.binop(Opcode::Xor, InstFlags::NONE, u, c);
    (hi, lo)
}

fn emit_word_popcnt_vectorized(
    func: &mut Function,
    plan: &WordPopcntPlan,
    cfg: &OptPipelineConfig,
) {
    let use_sad = cfg.target.target.arch == Arch::X86_64 && plan.acc_ty != TypeId::I128;
    let use_v256 = use_sad && cfg.target.native_vec_bytes >= 32;
    let vec_bytes: u64 = if use_v256 { 32 } else { 16 };
    let vec_i8_ty = if use_v256 {
        TypeId::V256_I8
    } else {
        TypeId::V128_I8
    };
    let vec_i64_ty = if use_v256 {
        TypeId::V256_I64
    } else {
        TypeId::V128_I64
    };
    let main_step: u64 = vec_bytes * 4;

    if use_sad {
        // Harley-Seal 3-CSA popcount with `VecSadZero` into `V*(I64)` lanes:
        // 1 `VecPopcnt` per 64B (SSE2) or 128B (AVX2), zero outer `k_max` chunk loop!
        let vec_dispatch = func.create_block();
        let main_loop = func.create_block();
        let main_drain = func.create_block();
        let cleanup_check = func.create_block();
        let cleanup_loop = func.create_block();
        let cleanup_drain = func.create_block();
        let scalar_handoff = func.create_block();

        let ph_term = func.blocks[plan.ph.index()].last_inst;
        let c_w_ph = crate::passes::util::insert_const_int_before(
            func,
            ph_term,
            plan.rem_ty,
            vec_bytes as u128,
        );
        let ge_w_ph = insert_val_before(
            func,
            ph_term,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[plan.rem_init.raw(), c_w_ph.raw()],
            ICmpPred::Uge as u16,
        );
        func.unlink_inst(ph_term);
        append_void(
            func,
            plan.ph,
            Opcode::Branch,
            InstFlags::NONE,
            &[ge_w_ph.raw(), vec_dispatch.raw(), plan.hdr.raw()],
            0,
        );

        let mut em = BlockEmitter {
            func,
            bb: vec_dispatch,
        };
        let base_ptr = if plan.const_byte_off == 0 {
            plan.ptr_start
        } else {
            let c = em.const_int(TypeId::I64, plan.const_byte_off as i128 as u128);
            em.ptr_offset(plan.ptr_start, c)
        };
        let zero_i8 = em.const_zero(vec_i8_ty);
        let zero_i64 = em.const_zero(vec_i64_ty);
        let pat_vec = plan.xor_pat.map(|pat| {
            let v64 = em.vec_splat(pat, vec_i64_ty);
            em.cast(Opcode::Bitcast, v64, vec_i8_ty)
        });
        let c0_rem = em.const_int(plan.rem_ty, 0);
        let c_w = em.const_int(plan.rem_ty, vec_bytes as u128);
        let c_main = em.const_int(plan.rem_ty, main_step as u128);
        let off1 = em.const_int(TypeId::I64, vec_bytes as u128);
        let off2 = em.const_int(TypeId::I64, (vec_bytes * 2) as u128);
        let off3 = em.const_int(TypeId::I64, (vec_bytes * 3) as u128);
        let ge_main = em.icmp(ICmpPred::Uge, plan.rem_init, c_main, TypeId::I1);
        em.branch(ge_main, main_loop, cleanup_check);

        // Main loop: `main_step` bytes per iteration via 3-CSA Harley-Seal.
        em.bb = main_loop;
        let (in_done_phi, in_done) =
            em.phi(plan.rem_ty, &[(vec_dispatch, c0_rem), (main_loop, c0_rem)]);
        let (in_rem_phi, in_rem) = em.phi(
            plan.rem_ty,
            &[(vec_dispatch, plan.rem_init), (main_loop, plan.rem_init)],
        );
        let (ones_phi, ones) = em.phi(
            vec_i8_ty,
            &[(vec_dispatch, zero_i8), (main_loop, zero_i8)],
        );
        let (twos_phi, twos) = em.phi(
            vec_i8_ty,
            &[(vec_dispatch, zero_i8), (main_loop, zero_i8)],
        );
        let (acc_phi, acc) = em.phi(
            vec_i64_ty,
            &[(vec_dispatch, zero_i64), (main_loop, zero_i64)],
        );
        let done64 = if plan.rem_ty == TypeId::I64 {
            in_done
        } else {
            em.cast(Opcode::ZExt, in_done, TypeId::I64)
        };
        let p0 = em.ptr_offset(base_ptr, done64);
        let p1 = em.ptr_offset(p0, off1);
        let p2 = em.ptr_offset(p0, off2);
        let p3 = em.ptr_offset(p0, off3);
        let mut v0 = em.load(p0, vec_i8_ty, 1);
        let mut v1 = em.load(p1, vec_i8_ty, 1);
        if let Some(pv) = pat_vec {
            v0 = em.binop(Opcode::Xor, InstFlags::NONE, v0, pv);
            v1 = em.binop(Opcode::Xor, InstFlags::NONE, v1, pv);
        }
        let (twos_a, ones_mid) = emit_csa(&mut em, ones, v0, v1);
        let mut v2 = em.load(p2, vec_i8_ty, 1);
        let mut v3 = em.load(p3, vec_i8_ty, 1);
        if let Some(pv) = pat_vec {
            v2 = em.binop(Opcode::Xor, InstFlags::NONE, v2, pv);
            v3 = em.binop(Opcode::Xor, InstFlags::NONE, v3, pv);
        }
        let (twos_b, ones_next) = emit_csa(&mut em, ones_mid, v2, v3);
        let (fours, twos_next) = emit_csa(&mut em, twos, twos_a, twos_b);
        let pop4 = em.unop(Opcode::VecPopcnt, InstFlags::NONE, fours);
        let acc_next = em.vec_sad_zero(Some(acc), pop4, vec_i64_ty);
        let in_done_next = em.binop(Opcode::Add, InstFlags::NONE, in_done, c_main);
        let in_rem_next = em.binop(Opcode::Sub, InstFlags::NONE, in_rem, c_main);
        let in_cont = em.icmp(ICmpPred::Uge, in_rem_next, c_main, TypeId::I1);
        em.branch(in_cont, main_loop, main_drain);

        set_phi_incoming_val(em.func, in_done_phi, main_loop, in_done_next);
        set_phi_incoming_val(em.func, in_rem_phi, main_loop, in_rem_next);
        set_phi_incoming_val(em.func, ones_phi, main_loop, ones_next);
        set_phi_incoming_val(em.func, twos_phi, main_loop, twos_next);
        set_phi_incoming_val(em.func, acc_phi, main_loop, acc_next);

        // Drain: `4 * hsum(acc_next) + 2 * hsum(pop(twos_next)) + hsum(pop(ones_next))`.
        em.bb = main_drain;
        let pop2 = em.unop(Opcode::VecPopcnt, InstFlags::NONE, twos_next);
        let sad2 = em.vec_sad_zero(None, pop2, vec_i64_ty);
        let pop1 = em.unop(Opcode::VecPopcnt, InstFlags::NONE, ones_next);
        let sad1 = em.vec_sad_zero(None, pop1, vec_i64_ty);
        let s4 = em.vec_reduce_add(acc_next, TypeId::I64);
        let s2 = em.vec_reduce_add(sad2, TypeId::I64);
        let s1 = em.vec_reduce_add(sad1, TypeId::I64);
        let c2_64 = em.const_int(TypeId::I64, 2);
        let c1_64 = em.const_int(TypeId::I64, 1);
        let s4_scaled = em.binop(Opcode::Shl, InstFlags::NONE, s4, c2_64);
        let s2_scaled = em.binop(Opcode::Shl, InstFlags::NONE, s2, c1_64);
        let s42 = em.binop(Opcode::Add, InstFlags::NONE, s4_scaled, s2_scaled);
        let s_total64 = em.binop(Opcode::Add, InstFlags::NONE, s42, s1);
        let s_total = convert_i64_to_acc_ty(&mut em, s_total64, plan.acc_ty);
        let main_acc_next = em.binop(Opcode::Add, InstFlags::NONE, plan.acc_init, s_total);
        em.jump(cleanup_check);

        // Cleanup: `1 × vec_bytes` loop (`<= 3` iterations).
        em.bb = cleanup_check;
        let (_, c_done) = em.phi(
            plan.rem_ty,
            &[(vec_dispatch, c0_rem), (main_drain, in_done_next)],
        );
        let (_, c_rem) = em.phi(
            plan.rem_ty,
            &[(vec_dispatch, plan.rem_init), (main_drain, in_rem_next)],
        );
        let (_, c_acc) = em.phi(
            plan.acc_ty,
            &[(vec_dispatch, plan.acc_init), (main_drain, main_acc_next)],
        );
        let ge_w = em.icmp(ICmpPred::Uge, c_rem, c_w, TypeId::I1);
        em.branch(ge_w, cleanup_loop, scalar_handoff);

        em.bb = cleanup_loop;
        let (lc_done_phi, lc_done) =
            em.phi(plan.rem_ty, &[(cleanup_check, c_done), (cleanup_loop, c_done)]);
        let (lc_rem_phi, lc_rem) =
            em.phi(plan.rem_ty, &[(cleanup_check, c_rem), (cleanup_loop, c_rem)]);
        let (lc_acc_phi, lc_acc) =
            em.phi(vec_i64_ty, &[(cleanup_check, zero_i64), (cleanup_loop, zero_i64)]);
        let lc_done64 = if plan.rem_ty == TypeId::I64 {
            lc_done
        } else {
            em.cast(Opcode::ZExt, lc_done, TypeId::I64)
        };
        let pw = em.ptr_offset(base_ptr, lc_done64);
        let mut vw = em.load(pw, vec_i8_ty, 1);
        if let Some(pv) = pat_vec {
            vw = em.binop(Opcode::Xor, InstFlags::NONE, vw, pv);
        }
        let dw = em.unop(Opcode::VecPopcnt, InstFlags::NONE, vw);
        let lc_acc_next = em.vec_sad_zero(Some(lc_acc), dw, vec_i64_ty);
        let lc_done_next = em.binop(Opcode::Add, InstFlags::NONE, lc_done, c_w);
        let lc_rem_next = em.binop(Opcode::Sub, InstFlags::NONE, lc_rem, c_w);
        let lc_cont = em.icmp(ICmpPred::Uge, lc_rem_next, c_w, TypeId::I1);
        em.branch(lc_cont, cleanup_loop, cleanup_drain);

        set_phi_incoming_val(em.func, lc_done_phi, cleanup_loop, lc_done_next);
        set_phi_incoming_val(em.func, lc_rem_phi, cleanup_loop, lc_rem_next);
        set_phi_incoming_val(em.func, lc_acc_phi, cleanup_loop, lc_acc_next);

        em.bb = cleanup_drain;
        let sum_w64 = em.vec_reduce_add(lc_acc_next, TypeId::I64);
        let sum_w = convert_i64_to_acc_ty(&mut em, sum_w64, plan.acc_ty);
        let cw_acc_next = em.binop(Opcode::Add, InstFlags::NONE, c_acc, sum_w);
        em.jump(scalar_handoff);

        em.bb = scalar_handoff;
        let (_, s_done) = em.phi(
            plan.rem_ty,
            &[(cleanup_check, c_done), (cleanup_drain, lc_done_next)],
        );
        let (_, s_rem) = em.phi(
            plan.rem_ty,
            &[(cleanup_check, c_rem), (cleanup_drain, lc_rem_next)],
        );
        let (_, s_acc) = em.phi(
            plan.acc_ty,
            &[(cleanup_check, c_acc), (cleanup_drain, cw_acc_next)],
        );
        let s_done64 = if plan.rem_ty == TypeId::I64 {
            s_done
        } else {
            em.cast(Opcode::ZExt, s_done, TypeId::I64)
        };
        let s_ptr = em.ptr_offset(plan.ptr_start, s_done64);
        em.jump(plan.hdr);
        add_phi_incoming(em.func, plan.ptr_phi_id, scalar_handoff, s_ptr);
        add_phi_incoming(em.func, plan.rem_phi_id, scalar_handoff, s_rem);
        add_phi_incoming(em.func, plan.acc_phi_id, scalar_handoff, s_acc);
        return;
    }

    let vec_dispatch = func.create_block();
    let outer_chunk_hdr = func.create_block();
    let inner_64_loop = func.create_block();
    let outer_chunk_drain = func.create_block();
    let cleanup16_check = func.create_block();
    let cleanup16_loop = func.create_block();
    let cleanup16_drain = func.create_block();
    let scalar_handoff = func.create_block();

    // 1. Guard in `ph`: `rem_init >= 16 ? vec_dispatch : hdr`.
    let ph_term = func.blocks[plan.ph.index()].last_inst;
    let c16_ph = crate::passes::util::insert_const_int_before(func, ph_term, plan.rem_ty, 16);
    let ge16_ph = insert_val_before(
        func,
        ph_term,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[plan.rem_init.raw(), c16_ph.raw()],
        ICmpPred::Uge as u16,
    );
    func.unlink_inst(ph_term);
    append_void(
        func,
        plan.ph,
        Opcode::Branch,
        InstFlags::NONE,
        &[ge16_ph.raw(), vec_dispatch.raw(), plan.hdr.raw()],
        0,
    );

    // 2. `vec_dispatch`: hoist vector constants & optional splatted 64-bit XOR pattern.
    let mut em = BlockEmitter {
        func,
        bb: vec_dispatch,
    };
    let base_ptr = if plan.const_byte_off == 0 {
        plan.ptr_start
    } else {
        let c = em.const_int(TypeId::I64, plan.const_byte_off as i128 as u128);
        em.ptr_offset(plan.ptr_start, c)
    };
    let ones_vec = em.const_vec_splat_u8(1);
    let zero_vec = em.const_zero(TypeId::V128_I8);
    let pat_vec = plan.xor_pat.map(|pat| {
        let v64 = em.vec_splat(pat, TypeId::V128_I64);
        em.cast(Opcode::Bitcast, v64, TypeId::V128_I8)
    });

    let c0_rem = em.const_int(plan.rem_ty, 0);
    let c1_rem = em.const_int(plan.rem_ty, 1);
    let c6_rem = em.const_int(plan.rem_ty, 6);
    let c16 = em.const_int(plan.rem_ty, 16);
    let c64 = em.const_int(plan.rem_ty, 64);
    let kmax_rem = em.const_int(plan.rem_ty, 31);
    let off16 = em.const_int(TypeId::I64, 16);
    let off32 = em.const_int(TypeId::I64, 32);
    let off48 = em.const_int(TypeId::I64, 48);

    let ge64 = em.icmp(ICmpPred::Uge, plan.rem_init, c64, TypeId::I1);
    em.branch(ge64, outer_chunk_hdr, cleanup16_check);

    // 3. `outer_chunk_hdr`: `chunk_iters = min(o_rem >> 6, 31)`.
    em.bb = outer_chunk_hdr;
    let (o_done_phi, o_done) = em.phi(
        plan.rem_ty,
        &[(vec_dispatch, c0_rem), (outer_chunk_drain, c0_rem)],
    );
    let (o_rem_phi, o_rem) = em.phi(
        plan.rem_ty,
        &[(vec_dispatch, plan.rem_init), (outer_chunk_drain, plan.rem_init)],
    );
    let (o_acc_phi, o_acc) = em.phi(
        plan.acc_ty,
        &[(vec_dispatch, plan.acc_init), (outer_chunk_drain, plan.acc_init)],
    );
    let avail_iters = em.binop(Opcode::LShr, InstFlags::NONE, o_rem, c6_rem);
    let gt_kmax = em.icmp(ICmpPred::Ugt, avail_iters, kmax_rem, TypeId::I1);
    let chunk_iters = em.select(gt_kmax, kmax_rem, avail_iters);
    em.jump(inner_64_loop);

    // 4. `inner_64_loop`: 4×16B (`64B`/iter), optional `Xor` + `VecPopcnt` + `Add`.
    em.bb = inner_64_loop;
    let (in_done_phi, in_done) = em.phi(
        plan.rem_ty,
        &[(outer_chunk_hdr, o_done), (inner_64_loop, o_done)],
    );
    let (in_cnt_phi, in_cnt) = em.phi(
        plan.rem_ty,
        &[(outer_chunk_hdr, chunk_iters), (inner_64_loop, chunk_iters)],
    );
    let (acc0_phi, acc0) = em.phi(
        TypeId::V128_I8,
        &[(outer_chunk_hdr, zero_vec), (inner_64_loop, zero_vec)],
    );
    let (acc1_phi, acc1) = em.phi(
        TypeId::V128_I8,
        &[(outer_chunk_hdr, zero_vec), (inner_64_loop, zero_vec)],
    );
    let (acc2_phi, acc2) = em.phi(
        TypeId::V128_I8,
        &[(outer_chunk_hdr, zero_vec), (inner_64_loop, zero_vec)],
    );
    let (acc3_phi, acc3) = em.phi(
        TypeId::V128_I8,
        &[(outer_chunk_hdr, zero_vec), (inner_64_loop, zero_vec)],
    );

    let done64 = if plan.rem_ty == TypeId::I64 {
        in_done
    } else {
        em.cast(Opcode::ZExt, in_done, TypeId::I64)
    };
    let p0 = em.ptr_offset(base_ptr, done64);
    let p1 = em.ptr_offset(p0, off16);
    let p2 = em.ptr_offset(p0, off32);
    let p3 = em.ptr_offset(p0, off48);

    let mut v0 = em.load(p0, TypeId::V128_I8, 1);
    let mut v1 = em.load(p1, TypeId::V128_I8, 1);
    let mut v2 = em.load(p2, TypeId::V128_I8, 1);
    let mut v3 = em.load(p3, TypeId::V128_I8, 1);
    if let Some(pv) = pat_vec {
        v0 = em.binop(Opcode::Xor, InstFlags::NONE, v0, pv);
        v1 = em.binop(Opcode::Xor, InstFlags::NONE, v1, pv);
        v2 = em.binop(Opcode::Xor, InstFlags::NONE, v2, pv);
        v3 = em.binop(Opcode::Xor, InstFlags::NONE, v3, pv);
    }
    let d0 = em.unop(Opcode::VecPopcnt, InstFlags::NONE, v0);
    let d1 = em.unop(Opcode::VecPopcnt, InstFlags::NONE, v1);
    let d2 = em.unop(Opcode::VecPopcnt, InstFlags::NONE, v2);
    let d3 = em.unop(Opcode::VecPopcnt, InstFlags::NONE, v3);

    let acc0_next = em.binop(Opcode::Add, InstFlags::NONE, acc0, d0);
    let acc1_next = em.binop(Opcode::Add, InstFlags::NONE, acc1, d1);
    let acc2_next = em.binop(Opcode::Add, InstFlags::NONE, acc2, d2);
    let acc3_next = em.binop(Opcode::Add, InstFlags::NONE, acc3, d3);

    let in_done_next = em.binop(Opcode::Add, InstFlags::NONE, in_done, c64);
    let in_cnt_next = em.binop(Opcode::Sub, InstFlags::NONE, in_cnt, c1_rem);
    let in_cont = em.icmp(ICmpPred::Ne, in_cnt_next, c0_rem, TypeId::I1);
    em.branch(in_cont, inner_64_loop, outer_chunk_drain);

    set_phi_incoming_val(em.func, in_done_phi, inner_64_loop, in_done_next);
    set_phi_incoming_val(em.func, in_cnt_phi, inner_64_loop, in_cnt_next);
    set_phi_incoming_val(em.func, acc0_phi, inner_64_loop, acc0_next);
    set_phi_incoming_val(em.func, acc1_phi, inner_64_loop, acc1_next);
    set_phi_incoming_val(em.func, acc2_phi, inner_64_loop, acc2_next);
    set_phi_incoming_val(em.func, acc3_phi, inner_64_loop, acc3_next);

    // 5. `outer_chunk_drain`: `VecUDot` + `VecReduceAdd` -> `o_acc`.
    em.bb = outer_chunk_drain;
    let dot0 = em.vec_udot(None, acc0_next, ones_vec);
    let dot1 = em.vec_udot(Some(dot0), acc1_next, ones_vec);
    let dot2 = em.vec_udot(Some(dot1), acc2_next, ones_vec);
    let dot3 = em.vec_udot(Some(dot2), acc3_next, ones_vec);
    let sum32 = em.vec_reduce_add(dot3, TypeId::I32);
    let sum_wide = convert_i32_to_acc_ty(&mut em, sum32, plan.acc_ty);
    let o_acc_next = em.binop(Opcode::Add, InstFlags::NONE, o_acc, sum_wide);
    let chunk_bytes = em.binop(Opcode::Shl, InstFlags::NONE, chunk_iters, c6_rem);
    let o_rem_next = em.binop(Opcode::Sub, InstFlags::NONE, o_rem, chunk_bytes);
    let o_cont = em.icmp(ICmpPred::Uge, o_rem_next, c64, TypeId::I1);
    em.branch(o_cont, outer_chunk_hdr, cleanup16_check);

    set_phi_incoming_val(em.func, o_done_phi, outer_chunk_drain, in_done_next);
    set_phi_incoming_val(em.func, o_rem_phi, outer_chunk_drain, o_rem_next);
    set_phi_incoming_val(em.func, o_acc_phi, outer_chunk_drain, o_acc_next);

    // 6. `cleanup16_check`: `1×16B` cleanup loop while `rem >= 16`.
    em.bb = cleanup16_check;
    let (_, c_done) = em.phi(
        plan.rem_ty,
        &[(vec_dispatch, c0_rem), (outer_chunk_drain, in_done_next)],
    );
    let (_, c_rem) = em.phi(
        plan.rem_ty,
        &[(vec_dispatch, plan.rem_init), (outer_chunk_drain, o_rem_next)],
    );
    let (_, c_acc) = em.phi(
        plan.acc_ty,
        &[(vec_dispatch, plan.acc_init), (outer_chunk_drain, o_acc_next)],
    );
    let ge16 = em.icmp(ICmpPred::Uge, c_rem, c16, TypeId::I1);
    em.branch(ge16, cleanup16_loop, scalar_handoff);

    em.bb = cleanup16_loop;
    let (l16_done_phi, l16_done) = em.phi(
        plan.rem_ty,
        &[(cleanup16_check, c_done), (cleanup16_loop, c_done)],
    );
    let (l16_rem_phi, l16_rem) = em.phi(
        plan.rem_ty,
        &[(cleanup16_check, c_rem), (cleanup16_loop, c_rem)],
    );
    let (l16_vec_phi, l16_vec) = em.phi(
        TypeId::V128_I8,
        &[(cleanup16_check, zero_vec), (cleanup16_loop, zero_vec)],
    );
    let done16_64 = if plan.rem_ty == TypeId::I64 {
        l16_done
    } else {
        em.cast(Opcode::ZExt, l16_done, TypeId::I64)
    };
    let p16 = em.ptr_offset(base_ptr, done16_64);
    let mut v16 = em.load(p16, TypeId::V128_I8, 1);
    if let Some(pv) = pat_vec {
        v16 = em.binop(Opcode::Xor, InstFlags::NONE, v16, pv);
    }
    let d16 = em.unop(Opcode::VecPopcnt, InstFlags::NONE, v16);
    let l16_vec_next = em.binop(Opcode::Add, InstFlags::NONE, l16_vec, d16);
    let l16_done_next = em.binop(Opcode::Add, InstFlags::NONE, l16_done, c16);
    let l16_rem_next = em.binop(Opcode::Sub, InstFlags::NONE, l16_rem, c16);
    let l16_cont = em.icmp(ICmpPred::Uge, l16_rem_next, c16, TypeId::I1);
    em.branch(l16_cont, cleanup16_loop, cleanup16_drain);

    set_phi_incoming_val(em.func, l16_done_phi, cleanup16_loop, l16_done_next);
    set_phi_incoming_val(em.func, l16_rem_phi, cleanup16_loop, l16_rem_next);
    set_phi_incoming_val(em.func, l16_vec_phi, cleanup16_loop, l16_vec_next);

    em.bb = cleanup16_drain;
    let dot16 = em.vec_udot(None, l16_vec_next, ones_vec);
    let sum16_32 = em.vec_reduce_add(dot16, TypeId::I32);
    let sum16_wide = convert_i32_to_acc_ty(&mut em, sum16_32, plan.acc_ty);
    let c16_acc_next = em.binop(Opcode::Add, InstFlags::NONE, c_acc, sum16_wide);
    em.jump(scalar_handoff);

    // 7. `scalar_handoff`: hand off remaining `< 16` bytes (0 or 1 8-byte word) to `hdr`.
    em.bb = scalar_handoff;
    let (_, s_done) = em.phi(
        plan.rem_ty,
        &[(cleanup16_check, c_done), (cleanup16_drain, l16_done_next)],
    );
    let (_, s_rem) = em.phi(
        plan.rem_ty,
        &[(cleanup16_check, c_rem), (cleanup16_drain, l16_rem_next)],
    );
    let (_, s_acc) = em.phi(
        plan.acc_ty,
        &[(cleanup16_check, c_acc), (cleanup16_drain, c16_acc_next)],
    );
    let s_done64 = if plan.rem_ty == TypeId::I64 {
        s_done
    } else {
        em.cast(Opcode::ZExt, s_done, TypeId::I64)
    };
    let s_ptr = em.ptr_offset(plan.ptr_start, s_done64);
    em.jump(plan.hdr);
    add_phi_incoming(em.func, plan.ptr_phi_id, scalar_handoff, s_ptr);
    add_phi_incoming(em.func, plan.rem_phi_id, scalar_handoff, s_rem);
    add_phi_incoming(em.func, plan.acc_phi_id, scalar_handoff, s_acc);
}

fn emit_ph_iv_guard(
    func: &mut Function,
    plan: &ByteReductionPlan,
    vec_dispatch: BlockId,
) -> (ValueId, ValueId) {
    let ph_term = func.blocks[plan.ph.index()].last_inst;
    let (guard_start, guard_end, cmp_pred) = match plan.iv_kind {
        ReductionIvKind::IntIndex {
            iv_start,
            end_val,
            iv_signed,
            ..
        } => (
            iv_start,
            end_val,
            if iv_signed {
                ICmpPred::Slt
            } else {
                ICmpPred::Ult
            },
        ),
        ReductionIvKind::PtrStep {
            ptr_start, ptr_end, ..
        } => {
            let s_int = insert_val_before(
                func,
                ph_term,
                Opcode::PtrToInt,
                InstFlags::NONE,
                TypeId::I64,
                &[ptr_start.raw()],
                0,
            );
            let e_int = insert_val_before(
                func,
                ph_term,
                Opcode::PtrToInt,
                InstFlags::NONE,
                TypeId::I64,
                &[ptr_end.raw()],
                0,
            );
            (s_int, e_int, ICmpPred::Ult)
        }
    };
    let has_elems = insert_val_before(
        func,
        ph_term,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[guard_start.raw(), guard_end.raw()],
        cmp_pred as u16,
    );
    func.unlink_inst(ph_term);
    append_void(
        func,
        plan.ph,
        Opcode::Branch,
        InstFlags::NONE,
        &[has_elems.raw(), vec_dispatch.raw(), plan.hdr.raw()],
        0,
    );
    (guard_start, guard_end)
}

fn emit_byte_reduction_vectorized(
    func: &mut Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    plan: &ByteReductionPlan,
    cfg: &OptPipelineConfig,
) {
    let use_sad = cfg.target.target.arch == Arch::X86_64;
    let use_v256 = use_sad && cfg.target.native_vec_bytes >= 32;
    let vec_bytes: u64 = if use_v256 { 32 } else { 16 };
    let vec_i8_ty = if use_v256 {
        TypeId::V256_I8
    } else {
        TypeId::V128_I8
    };
    let vec_i64_ty = if use_v256 {
        TypeId::V256_I64
    } else {
        TypeId::V128_I64
    };
    let main_step: u64 = vec_bytes * 4;
    let main_shift: u64 = main_step.trailing_zeros() as u64;

    // Fast path for x86-64 `ByteSum`: 4× `V128_I64`/`V256_I64` `VecSadZero` (`psadbw + paddq`)
    // directly with zero outer `k_max` chunk loop (u64 lane modular addition is exact!).
    if use_sad && plan.kind.is_byte_sum() && plan.acc_ty != TypeId::I128 {
        let vec_dispatch = func.create_block();
        let main_loop = func.create_block();
        let main_drain = func.create_block();
        let cleanup_check = func.create_block();
        let cleanup_loop = func.create_block();
        let cleanup_drain = func.create_block();
        let scalar_handoff = func.create_block();

        let (guard_start, guard_end) = emit_ph_iv_guard(func, plan, vec_dispatch);

        let mut em = BlockEmitter {
            func,
            bb: vec_dispatch,
        };
        let total_len = em.binop(Opcode::Sub, InstFlags::NONE, guard_end, guard_start);
        let vec_iv_start = match plan.iv_kind {
            ReductionIvKind::IntIndex { iv_start, .. } => iv_start,
            ReductionIvKind::PtrStep { .. } => em.const_int(TypeId::I64, 0),
        };
        let base_ptr = if plan.const_byte_off == 0 {
            plan.ptr_base
        } else {
            let c = em.const_int(TypeId::I64, plan.const_byte_off as i128 as u128);
            em.ptr_offset(plan.ptr_base, c)
        };
        let zero_vec = em.const_zero(vec_i64_ty);
        let c0_iv = em.const_int(plan.iv_ty, 0);
        let c_w = em.const_int(plan.iv_ty, vec_bytes as u128);
        let c_main = em.const_int(plan.iv_ty, main_step as u128);
        let off1 = em.const_int(TypeId::I64, vec_bytes as u128);
        let off2 = em.const_int(TypeId::I64, (vec_bytes * 2) as u128);
        let off3 = em.const_int(TypeId::I64, (vec_bytes * 3) as u128);
        let ge_main = em.icmp(ICmpPred::Uge, total_len, c_main, TypeId::I1);
        em.branch(ge_main, main_loop, cleanup_check);

        em.bb = main_loop;
        let (in_idx_phi, in_idx) = em.phi(
            plan.iv_ty,
            &[(vec_dispatch, vec_iv_start), (main_loop, vec_iv_start)],
        );
        let (in_rem_phi, in_rem) = em.phi(
            plan.iv_ty,
            &[(vec_dispatch, total_len), (main_loop, total_len)],
        );
        let (acc0_phi, acc0) = em.phi(
            vec_i64_ty,
            &[(vec_dispatch, zero_vec), (main_loop, zero_vec)],
        );
        let (acc1_phi, acc1) = em.phi(
            vec_i64_ty,
            &[(vec_dispatch, zero_vec), (main_loop, zero_vec)],
        );
        let (acc2_phi, acc2) = em.phi(
            vec_i64_ty,
            &[(vec_dispatch, zero_vec), (main_loop, zero_vec)],
        );
        let (acc3_phi, acc3) = em.phi(
            vec_i64_ty,
            &[(vec_dispatch, zero_vec), (main_loop, zero_vec)],
        );
        let idx_ptr = extend_idx(&mut em, in_idx, plan.addr_ext);
        let p0 = em.ptr_offset(base_ptr, idx_ptr);
        let p1 = em.ptr_offset(p0, off1);
        let p2 = em.ptr_offset(p0, off2);
        let p3 = em.ptr_offset(p0, off3);
        let v0 = em.load(p0, vec_i8_ty, 1);
        let v1 = em.load(p1, vec_i8_ty, 1);
        let v2 = em.load(p2, vec_i8_ty, 1);
        let v3 = em.load(p3, vec_i8_ty, 1);
        let acc0_next = em.vec_sad_zero(Some(acc0), v0, vec_i64_ty);
        let acc1_next = em.vec_sad_zero(Some(acc1), v1, vec_i64_ty);
        let acc2_next = em.vec_sad_zero(Some(acc2), v2, vec_i64_ty);
        let acc3_next = em.vec_sad_zero(Some(acc3), v3, vec_i64_ty);
        let in_idx_next = em.binop(Opcode::Add, InstFlags::NONE, in_idx, c_main);
        let in_rem_next = em.binop(Opcode::Sub, InstFlags::NONE, in_rem, c_main);
        let in_cont = em.icmp(ICmpPred::Uge, in_rem_next, c_main, TypeId::I1);
        em.branch(in_cont, main_loop, main_drain);

        set_phi_incoming_val(em.func, in_idx_phi, main_loop, in_idx_next);
        set_phi_incoming_val(em.func, in_rem_phi, main_loop, in_rem_next);
        set_phi_incoming_val(em.func, acc0_phi, main_loop, acc0_next);
        set_phi_incoming_val(em.func, acc1_phi, main_loop, acc1_next);
        set_phi_incoming_val(em.func, acc2_phi, main_loop, acc2_next);
        set_phi_incoming_val(em.func, acc3_phi, main_loop, acc3_next);

        em.bb = main_drain;
        let s01 = em.binop(Opcode::Add, InstFlags::NONE, acc0_next, acc1_next);
        let s23 = em.binop(Opcode::Add, InstFlags::NONE, acc2_next, acc3_next);
        let s0123 = em.binop(Opcode::Add, InstFlags::NONE, s01, s23);
        let sum64 = em.vec_reduce_add(s0123, TypeId::I64);
        let sum_acc = convert_i64_to_acc_ty(&mut em, sum64, plan.acc_ty);
        let main_acc_next = em.binop(Opcode::Add, InstFlags::NONE, plan.acc_init, sum_acc);
        em.jump(cleanup_check);

        em.bb = cleanup_check;
        let (_, c_idx) = em.phi(
            plan.iv_ty,
            &[(vec_dispatch, vec_iv_start), (main_drain, in_idx_next)],
        );
        let (_, c_rem) = em.phi(
            plan.iv_ty,
            &[(vec_dispatch, total_len), (main_drain, in_rem_next)],
        );
        let (_, c_acc) = em.phi(
            plan.acc_ty,
            &[(vec_dispatch, plan.acc_init), (main_drain, main_acc_next)],
        );
        let ge_w = em.icmp(ICmpPred::Uge, c_rem, c_w, TypeId::I1);
        em.branch(ge_w, cleanup_loop, scalar_handoff);

        em.bb = cleanup_loop;
        let (lc_idx_phi, lc_idx) =
            em.phi(plan.iv_ty, &[(cleanup_check, c_idx), (cleanup_loop, c_idx)]);
        let (lc_rem_phi, lc_rem) =
            em.phi(plan.iv_ty, &[(cleanup_check, c_rem), (cleanup_loop, c_rem)]);
        let (lc_vec_phi, lc_vec) =
            em.phi(vec_i64_ty, &[(cleanup_check, zero_vec), (cleanup_loop, zero_vec)]);
        let idx_w_ptr = extend_idx(&mut em, lc_idx, plan.addr_ext);
        let pw = em.ptr_offset(base_ptr, idx_w_ptr);
        let vw = em.load(pw, vec_i8_ty, 1);
        let lc_vec_next = em.vec_sad_zero(Some(lc_vec), vw, vec_i64_ty);
        let lc_idx_next = em.binop(Opcode::Add, InstFlags::NONE, lc_idx, c_w);
        let lc_rem_next = em.binop(Opcode::Sub, InstFlags::NONE, lc_rem, c_w);
        let lc_cont = em.icmp(ICmpPred::Uge, lc_rem_next, c_w, TypeId::I1);
        em.branch(lc_cont, cleanup_loop, cleanup_drain);

        set_phi_incoming_val(em.func, lc_idx_phi, cleanup_loop, lc_idx_next);
        set_phi_incoming_val(em.func, lc_rem_phi, cleanup_loop, lc_rem_next);
        set_phi_incoming_val(em.func, lc_vec_phi, cleanup_loop, lc_vec_next);

        em.bb = cleanup_drain;
        let sum_w64 = em.vec_reduce_add(lc_vec_next, TypeId::I64);
        let sum_w = convert_i64_to_acc_ty(&mut em, sum_w64, plan.acc_ty);
        let cw_acc_next = em.binop(Opcode::Add, InstFlags::NONE, c_acc, sum_w);
        em.jump(scalar_handoff);

        em.bb = scalar_handoff;
        let (_, s_idx) = em.phi(
            plan.iv_ty,
            &[(cleanup_check, c_idx), (cleanup_drain, lc_idx_next)],
        );
        let (_, s_rem) = em.phi(
            plan.iv_ty,
            &[(cleanup_check, c_rem), (cleanup_drain, lc_rem_next)],
        );
        let (_, s_acc) = em.phi(
            plan.acc_ty,
            &[(cleanup_check, c_acc), (cleanup_drain, cw_acc_next)],
        );
        finish_byte_reduction_handoff(&mut em, cfg_info, dom, plan, scalar_handoff, s_idx, s_rem, s_acc, c0_iv);
        return;
    }

    let vec_dispatch = func.create_block();
    let outer_chunk_hdr = func.create_block();
    let inner_64_loop = func.create_block();
    let outer_chunk_drain = func.create_block();
    let cleanup16_check = func.create_block();
    let cleanup16_loop = func.create_block();
    let cleanup16_drain = func.create_block();
    let scalar_handoff = func.create_block();

    // 1. Replace `ph`'s `Jump(hdr)` with `has_elems` guard -> `vec_dispatch` else `hdr`.
    let (guard_start, guard_end) = emit_ph_iv_guard(func, plan, vec_dispatch);

    // 2. `vec_dispatch`: compute exact unsigned `total_len >= 1`, hoist vector constants & base ptr.
    let mut em = BlockEmitter {
        func,
        bb: vec_dispatch,
    };
    let total_len = em.binop(Opcode::Sub, InstFlags::NONE, guard_end, guard_start);
    let vec_iv_start = match plan.iv_kind {
        ReductionIvKind::IntIndex { iv_start, .. } => iv_start,
        ReductionIvKind::PtrStep { .. } => em.const_int(TypeId::I64, 0),
    };
    let base_ptr = if plan.const_byte_off == 0 {
        plan.ptr_base
    } else {
        let c = em.const_int(TypeId::I64, plan.const_byte_off as i128 as u128);
        em.ptr_offset(plan.ptr_base, c)
    };
    let ones_vec = em.const_vec_splat_u8_ty(1, vec_i8_ty);
    let vec_acc_ty = if plan.kind.is_byte_sum() {
        if use_sad {
            vec_i64_ty
        } else {
            TypeId::V128_I32
        }
    } else {
        vec_i8_ty
    };
    let zero_vec = em.const_zero(vec_acc_ty);
    let mut env = PredSplatEnv {
        vec_ty: vec_i8_ty,
        ones_vec,
        const_vecs: FxHashMap::default(),
        inv_vecs: FxHashMap::default(),
    };
    if let ReductionKind::Predicate(ref pred) = plan.kind {
        hoist_pred_splats(&mut em, pred, &mut env);
    }
    let c64 = em.const_int(plan.iv_ty, main_step as u128);
    let c16 = em.const_int(plan.iv_ty, vec_bytes as u128);
    let c1_iv = em.const_int(plan.iv_ty, 1);
    let c0_iv = em.const_int(plan.iv_ty, 0);
    let c6_iv = em.const_int(plan.iv_ty, main_shift as u128);
    let kmax_iv = em.const_int(plan.iv_ty, u128::from(plan.kind.k_max()));
    let off16 = em.const_int(TypeId::I64, vec_bytes as u128);
    let off32 = em.const_int(TypeId::I64, (vec_bytes * 2) as u128);
    let off48 = em.const_int(TypeId::I64, (vec_bytes * 3) as u128);

    let ge64 = em.icmp(ICmpPred::Uge, total_len, c64, TypeId::I1);
    em.branch(ge64, outer_chunk_hdr, cleanup16_check);

    // 3. `outer_chunk_hdr`: compute `chunk_iters = min(o_rem / 64, K_max)`.
    em.bb = outer_chunk_hdr;
    let (o_idx_phi, o_idx) = em.phi(
        plan.iv_ty,
        &[(vec_dispatch, vec_iv_start), (outer_chunk_drain, vec_iv_start)],
    );
    let (o_rem_phi, o_rem) = em.phi(
        plan.iv_ty,
        &[(vec_dispatch, total_len), (outer_chunk_drain, total_len)],
    );
    let (o_acc_phi, o_acc) = em.phi(
        plan.acc_ty,
        &[(vec_dispatch, plan.acc_init), (outer_chunk_drain, plan.acc_init)],
    );
    let avail_iters = em.binop(Opcode::LShr, InstFlags::NONE, o_rem, c6_iv);
    let gt_kmax = em.icmp(ICmpPred::Ugt, avail_iters, kmax_iv, TypeId::I1);
    let chunk_iters = em.select(gt_kmax, kmax_iv, avail_iters);
    em.jump(inner_64_loop);

    // 4. `inner_64_loop`: 4 independent 16B `V128(I8)` accumulators, `<= K_max` iterations.
    em.bb = inner_64_loop;
    let (in_idx_phi, in_idx) = em.phi(
        plan.iv_ty,
        &[(outer_chunk_hdr, o_idx), (inner_64_loop, o_idx)],
    );
    let (in_cnt_phi, in_cnt) = em.phi(
        plan.iv_ty,
        &[(outer_chunk_hdr, chunk_iters), (inner_64_loop, chunk_iters)],
    );
    let (acc0_phi, acc0) = em.phi(
        vec_acc_ty,
        &[(outer_chunk_hdr, zero_vec), (inner_64_loop, zero_vec)],
    );
    let (acc1_phi, acc1) = em.phi(
        vec_acc_ty,
        &[(outer_chunk_hdr, zero_vec), (inner_64_loop, zero_vec)],
    );
    let (acc2_phi, acc2) = em.phi(
        vec_acc_ty,
        &[(outer_chunk_hdr, zero_vec), (inner_64_loop, zero_vec)],
    );
    let (acc3_phi, acc3) = em.phi(
        vec_acc_ty,
        &[(outer_chunk_hdr, zero_vec), (inner_64_loop, zero_vec)],
    );

    let idx_ptr = extend_idx(&mut em, in_idx, plan.addr_ext);
    let p0 = em.ptr_offset(base_ptr, idx_ptr);
    let p1 = em.ptr_offset(p0, off16);
    let p2 = em.ptr_offset(p0, off32);
    let p3 = em.ptr_offset(p0, off48);

    let v0 = em.load(p0, vec_i8_ty, 1);
    let v1 = em.load(p1, vec_i8_ty, 1);
    let v2 = em.load(p2, vec_i8_ty, 1);
    let v3 = em.load(p3, vec_i8_ty, 1);

    let (acc0_next, acc1_next, acc2_next, acc3_next) = if plan.kind.is_byte_sum() {
        if use_sad {
            (
                em.vec_sad_zero(Some(acc0), v0, vec_i64_ty),
                em.vec_sad_zero(Some(acc1), v1, vec_i64_ty),
                em.vec_sad_zero(Some(acc2), v2, vec_i64_ty),
                em.vec_sad_zero(Some(acc3), v3, vec_i64_ty),
            )
        } else {
            (
                em.vec_udot(Some(acc0), v0, env.ones_vec),
                em.vec_udot(Some(acc1), v1, env.ones_vec),
                em.vec_udot(Some(acc2), v2, env.ones_vec),
                em.vec_udot(Some(acc3), v3, env.ones_vec),
            )
        }
    } else {
        (
            emit_lane_accum(&mut em, acc0, v0, &plan.kind, &env),
            emit_lane_accum(&mut em, acc1, v1, &plan.kind, &env),
            emit_lane_accum(&mut em, acc2, v2, &plan.kind, &env),
            emit_lane_accum(&mut em, acc3, v3, &plan.kind, &env),
        )
    };

    let in_idx_next = em.binop(Opcode::Add, InstFlags::NONE, in_idx, c64);
    let in_cnt_next = em.binop(Opcode::Sub, InstFlags::NONE, in_cnt, c1_iv);
    let in_cont = em.icmp(ICmpPred::Ne, in_cnt_next, c0_iv, TypeId::I1);
    em.branch(in_cont, inner_64_loop, outer_chunk_drain);

    set_phi_incoming_val(em.func, in_idx_phi, inner_64_loop, in_idx_next);
    set_phi_incoming_val(em.func, in_cnt_phi, inner_64_loop, in_cnt_next);
    set_phi_incoming_val(em.func, acc0_phi, inner_64_loop, acc0_next);
    set_phi_incoming_val(em.func, acc1_phi, inner_64_loop, acc1_next);
    set_phi_incoming_val(em.func, acc2_phi, inner_64_loop, acc2_next);
    set_phi_incoming_val(em.func, acc3_phi, inner_64_loop, acc3_next);

    // 5. `outer_chunk_drain`: horizontal drain `VecSadZero`/`VecUDot -> VecReduceAdd -> convert -> Add`.
    em.bb = outer_chunk_drain;
    let sum_wide = if use_sad {
        let s_vec = if plan.kind.is_byte_sum() {
            let s01 = em.binop(Opcode::Add, InstFlags::NONE, acc0_next, acc1_next);
            let s23 = em.binop(Opcode::Add, InstFlags::NONE, acc2_next, acc3_next);
            em.binop(Opcode::Add, InstFlags::NONE, s01, s23)
        } else {
            let d0 = em.vec_sad_zero(None, acc0_next, vec_i64_ty);
            let d1 = em.vec_sad_zero(Some(d0), acc1_next, vec_i64_ty);
            let d2 = em.vec_sad_zero(Some(d1), acc2_next, vec_i64_ty);
            em.vec_sad_zero(Some(d2), acc3_next, vec_i64_ty)
        };
        let sum64 = em.vec_reduce_add(s_vec, TypeId::I64);
        convert_i64_to_acc_ty(&mut em, sum64, plan.acc_ty)
    } else {
        let sum32 = if plan.kind.is_byte_sum() {
            let s01 = em.binop(Opcode::Add, InstFlags::NONE, acc0_next, acc1_next);
            let s23 = em.binop(Opcode::Add, InstFlags::NONE, acc2_next, acc3_next);
            let s0123 = em.binop(Opcode::Add, InstFlags::NONE, s01, s23);
            em.vec_reduce_add(s0123, TypeId::I32)
        } else {
            let dot0 = em.vec_udot(None, acc0_next, env.ones_vec);
            let dot1 = em.vec_udot(Some(dot0), acc1_next, env.ones_vec);
            let dot2 = em.vec_udot(Some(dot1), acc2_next, env.ones_vec);
            let dot3 = em.vec_udot(Some(dot2), acc3_next, env.ones_vec);
            em.vec_reduce_add(dot3, TypeId::I32)
        };
        convert_i32_to_acc_ty(&mut em, sum32, plan.acc_ty)
    };
    let o_acc_next = em.binop(Opcode::Add, InstFlags::NONE, o_acc, sum_wide);
    let chunk_bytes = em.binop(Opcode::Shl, InstFlags::NONE, chunk_iters, c6_iv);
    let o_rem_next = em.binop(Opcode::Sub, InstFlags::NONE, o_rem, chunk_bytes);
    let o_cont = em.icmp(ICmpPred::Uge, o_rem_next, c64, TypeId::I1);
    em.branch(o_cont, outer_chunk_hdr, cleanup16_check);

    set_phi_incoming_val(em.func, o_idx_phi, outer_chunk_drain, in_idx_next);
    set_phi_incoming_val(em.func, o_rem_phi, outer_chunk_drain, o_rem_next);
    set_phi_incoming_val(em.func, o_acc_phi, outer_chunk_drain, o_acc_next);

    // 6. `cleanup16_check`: `1×16B` cleanup loop while `remaining >= 16` (`<= 3` iterations).
    em.bb = cleanup16_check;
    let (_, c_idx) = em.phi(
        plan.iv_ty,
        &[(vec_dispatch, vec_iv_start), (outer_chunk_drain, in_idx_next)],
    );
    let (_, c_rem) = em.phi(
        plan.iv_ty,
        &[(vec_dispatch, total_len), (outer_chunk_drain, o_rem_next)],
    );
    let (_, c_acc) = em.phi(
        plan.acc_ty,
        &[(vec_dispatch, plan.acc_init), (outer_chunk_drain, o_acc_next)],
    );
    let ge16 = em.icmp(ICmpPred::Uge, c_rem, c16, TypeId::I1);
    em.branch(ge16, cleanup16_loop, scalar_handoff);

    em.bb = cleanup16_loop;
    let (l16_idx_phi, l16_idx) = em.phi(
        plan.iv_ty,
        &[(cleanup16_check, c_idx), (cleanup16_loop, c_idx)],
    );
    let (l16_rem_phi, l16_rem) = em.phi(
        plan.iv_ty,
        &[(cleanup16_check, c_rem), (cleanup16_loop, c_rem)],
    );
    let (l16_vec_phi, l16_vec) = em.phi(
        vec_acc_ty,
        &[(cleanup16_check, zero_vec), (cleanup16_loop, zero_vec)],
    );
    let idx16_ptr = extend_idx(&mut em, l16_idx, plan.addr_ext);
    let p16 = em.ptr_offset(base_ptr, idx16_ptr);
    let v16 = em.load(p16, vec_i8_ty, 1);
    let l16_vec_next = if plan.kind.is_byte_sum() {
        if use_sad {
            em.vec_sad_zero(Some(l16_vec), v16, vec_i64_ty)
        } else {
            em.vec_udot(Some(l16_vec), v16, env.ones_vec)
        }
    } else {
        emit_lane_accum(&mut em, l16_vec, v16, &plan.kind, &env)
    };
    let l16_idx_next = em.binop(Opcode::Add, InstFlags::NONE, l16_idx, c16);
    let l16_rem_next = em.binop(Opcode::Sub, InstFlags::NONE, l16_rem, c16);
    let l16_cont = em.icmp(ICmpPred::Uge, l16_rem_next, c16, TypeId::I1);
    em.branch(l16_cont, cleanup16_loop, cleanup16_drain);

    set_phi_incoming_val(em.func, l16_idx_phi, cleanup16_loop, l16_idx_next);
    set_phi_incoming_val(em.func, l16_rem_phi, cleanup16_loop, l16_rem_next);
    set_phi_incoming_val(em.func, l16_vec_phi, cleanup16_loop, l16_vec_next);

    em.bb = cleanup16_drain;
    let sum16_wide = if use_sad {
        let s16_vec = if plan.kind.is_byte_sum() {
            l16_vec_next
        } else {
            em.vec_sad_zero(None, l16_vec_next, vec_i64_ty)
        };
        let sum16_64 = em.vec_reduce_add(s16_vec, TypeId::I64);
        convert_i64_to_acc_ty(&mut em, sum16_64, plan.acc_ty)
    } else {
        let sum16_32 = if plan.kind.is_byte_sum() {
            em.vec_reduce_add(l16_vec_next, TypeId::I32)
        } else {
            let dot16 = em.vec_udot(None, l16_vec_next, env.ones_vec);
            em.vec_reduce_add(dot16, TypeId::I32)
        };
        convert_i32_to_acc_ty(&mut em, sum16_32, plan.acc_ty)
    };
    let c16_acc_next = em.binop(Opcode::Add, InstFlags::NONE, c_acc, sum16_wide);
    em.jump(scalar_handoff);

    // 7. `scalar_handoff`: hand off remaining bytes to the original scalar tail loop.
    em.bb = scalar_handoff;
    let (_, s_idx) = em.phi(
        plan.iv_ty,
        &[(cleanup16_check, c_idx), (cleanup16_drain, l16_idx_next)],
    );
    let (_, s_rem) = em.phi(
        plan.iv_ty,
        &[(cleanup16_check, c_rem), (cleanup16_drain, l16_rem_next)],
    );
    let (_, s_acc) = em.phi(
        plan.acc_ty,
        &[(cleanup16_check, c_acc), (cleanup16_drain, c16_acc_next)],
    );

    finish_byte_reduction_handoff(&mut em, cfg_info, dom, plan, scalar_handoff, s_idx, s_rem, s_acc, c0_iv);
}

#[allow(clippy::too_many_arguments)]
fn finish_byte_reduction_handoff(
    em: &mut BlockEmitter<'_>,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    plan: &ByteReductionPlan,
    scalar_handoff: BlockId,
    s_idx: ValueId,
    s_rem: ValueId,
    s_acc: ValueId,
    c0_iv: ValueId,
) {
    let s_iv = match plan.iv_kind {
        ReductionIvKind::IntIndex { .. } => s_idx,
        ReductionIvKind::PtrStep { ptr_start, .. } => em.ptr_offset(ptr_start, s_idx),
    };
    match plan.shape {
        LoopShape::TwoBlock { .. }
        | LoopShape::DiamondToHeader { .. }
        | LoopShape::DiamondWithLatch { .. } => {
            em.jump(plan.hdr);
            add_phi_incoming(em.func, plan.iv_kind.iv_phi_id(), scalar_handoff, s_iv);
            add_phi_incoming(em.func, plan.acc_phi_id, scalar_handoff, s_acc);
        }
        LoopShape::SingleBlock => {
            let has_rem = em.icmp(ICmpPred::Ne, s_rem, c0_iv, TypeId::I1);
            add_phi_incoming(em.func, plan.iv_kind.iv_phi_id(), scalar_handoff, s_iv);
            add_phi_incoming(em.func, plan.acc_phi_id, scalar_handoff, s_acc);
            let iv_next_val = plan.iv_kind.iv_next_val();

            let exit_only_from_hdr = cfg_info.preds(plan.exit_bb) == [plan.hdr];
            if exit_only_from_hdr {
                em.branch(has_rem, plan.hdr, plan.exit_bb);
                wire_single_block_exit_direct(
                    em.func,
                    dom,
                    plan.hdr,
                    scalar_handoff,
                    plan.exit_bb,
                    plan.acc_next,
                    s_acc,
                    iv_next_val,
                    s_iv,
                );
            } else {
                let exit_merge = em.func.create_block();
                em.branch(has_rem, plan.hdr, exit_merge);
                replace_terminator_target(em.func, plan.hdr, plan.exit_bb, exit_merge);
                let orig_iv_ty = em.func.value_type(iv_next_val).unwrap();
                wire_single_block_exit_via_merge(
                    em.func,
                    plan.hdr,
                    scalar_handoff,
                    exit_merge,
                    plan.exit_bb,
                    plan.acc_next,
                    s_acc,
                    iv_next_val,
                    s_iv,
                    plan.acc_ty,
                    orig_iv_ty,
                );
            }
        }
    }
}

fn match_u8_lower_bound(pred: &BytePred) -> Option<u8> {
    match pred {
        BytePred::Cmp {
            pred: ICmpPred::Uge,
            lhs: ByteExpr::LoadedByte,
            rhs: ByteExpr::ConstByte(c),
        }
        | BytePred::Cmp {
            pred: ICmpPred::Ule,
            lhs: ByteExpr::ConstByte(c),
            rhs: ByteExpr::LoadedByte,
        } => Some(*c),
        BytePred::Cmp {
            pred: ICmpPred::Ugt,
            lhs: ByteExpr::LoadedByte,
            rhs: ByteExpr::ConstByte(c),
        }
        | BytePred::Cmp {
            pred: ICmpPred::Ult,
            lhs: ByteExpr::ConstByte(c),
            rhs: ByteExpr::LoadedByte,
        } => c.checked_add(1),
        _ => None,
    }
}

fn match_u8_upper_bound(pred: &BytePred) -> Option<u8> {
    match pred {
        BytePred::Cmp {
            pred: ICmpPred::Ule,
            lhs: ByteExpr::LoadedByte,
            rhs: ByteExpr::ConstByte(c),
        }
        | BytePred::Cmp {
            pred: ICmpPred::Uge,
            lhs: ByteExpr::ConstByte(c),
            rhs: ByteExpr::LoadedByte,
        } => Some(*c),
        BytePred::Cmp {
            pred: ICmpPred::Ult,
            lhs: ByteExpr::LoadedByte,
            rhs: ByteExpr::ConstByte(c),
        }
        | BytePred::Cmp {
            pred: ICmpPred::Ugt,
            lhs: ByteExpr::ConstByte(c),
            rhs: ByteExpr::LoadedByte,
        } => c.checked_sub(1),
        _ => None,
    }
}

/// Folds unsigned byte range/bound predicates into a signed-shift compare:
/// `b in [lo, hi]` with `hi - lo < 255` becomes
/// `add(b, 0x80 - lo) <s (0x80 + (hi - lo) + 1)` — 2 instructions (`paddb` + `pcmpgtb`).
fn match_u8_const_range(pred: &BytePred) -> Option<(u8, u8)> {
    let (lo, hi) = match pred {
        BytePred::BinOp {
            op: Opcode::And,
            lhs,
            rhs,
        } => {
            if let (Some(lo), Some(hi)) = (match_u8_lower_bound(lhs), match_u8_upper_bound(rhs)) {
                (lo, hi)
            } else if let (Some(hi), Some(lo)) =
                (match_u8_upper_bound(lhs), match_u8_lower_bound(rhs))
            {
                (lo, hi)
            } else {
                return None;
            }
        }
        other => {
            if let Some(lo) = match_u8_lower_bound(other) {
                (lo, 255)
            } else {
                let hi = match_u8_upper_bound(other)?;
                (0, hi)
            }
        }
    };
    let span = hi.checked_sub(lo)?;
    if span == u8::MAX {
        return None;
    }
    let bias_add = 0x80u8.wrapping_sub(lo);
    let cmp_bound = 0x80u8.wrapping_add(span).wrapping_add(1);
    Some((bias_add, cmp_bound))
}

fn hoist_pred_splats(em: &mut BlockEmitter<'_>, pred: &BytePred, env: &mut PredSplatEnv) {
    if let Some((bias_add, cmp_bound)) = match_u8_const_range(pred) {
        env.const_vecs
            .entry(bias_add)
            .or_insert_with(|| em.const_vec_splat_u8_ty(bias_add, env.vec_ty));
        env.const_vecs
            .entry(cmp_bound)
            .or_insert_with(|| em.const_vec_splat_u8_ty(cmp_bound, env.vec_ty));
        return;
    }
    match pred {
        BytePred::Cmp { lhs, rhs, .. } => {
            hoist_byte_expr_splats(em, lhs, env);
            hoist_byte_expr_splats(em, rhs, env);
        }
        BytePred::Not(inner) => hoist_pred_splats(em, inner, env),
        BytePred::BinOp { lhs, rhs, .. } => {
            hoist_pred_splats(em, lhs, env);
            hoist_pred_splats(em, rhs, env);
        }
    }
}

fn hoist_byte_expr_splats(em: &mut BlockEmitter<'_>, expr: &ByteExpr, env: &mut PredSplatEnv) {
    match expr {
        ByteExpr::LoadedByte => {}
        ByteExpr::ConstByte(b) => {
            env.const_vecs
                .entry(*b)
                .or_insert_with(|| em.const_vec_splat_u8_ty(*b, env.vec_ty));
        }
        ByteExpr::InvariantByte(v) => {
            env.inv_vecs
                .entry(*v)
                .or_insert_with(|| em.vec_splat(*v, env.vec_ty));
        }
        ByteExpr::Not(x) => hoist_byte_expr_splats(em, x, env),
        ByteExpr::BinOp { lhs, rhs, .. } => {
            hoist_byte_expr_splats(em, lhs, env);
            hoist_byte_expr_splats(em, rhs, env);
        }
    }
}

fn emit_lane_accum(
    em: &mut BlockEmitter<'_>,
    acc: ValueId,
    vec_bytes: ValueId,
    kind: &ReductionKind,
    env: &PredSplatEnv,
) -> ValueId {
    match kind {
        ReductionKind::Predicate(pred) => {
            // Predicate masks hold `0xFF` (`-1` mod 256) for true lanes and `0x00`
            // for false lanes, so `acc - mask` adds `+1` per matching lane in one op.
            let mask = emit_pred_vec(em, pred, vec_bytes, env);
            em.binop(Opcode::Sub, InstFlags::NONE, acc, mask)
        }
        ReductionKind::Popcnt => {
            let d = em.unop(Opcode::VecPopcnt, InstFlags::NONE, vec_bytes);
            em.binop(Opcode::Add, InstFlags::NONE, acc, d)
        }
        ReductionKind::ByteSum => unreachable!("ByteSum accumulates directly via VecUDot"),
    }
}

fn emit_pred_vec(
    em: &mut BlockEmitter<'_>,
    pred: &BytePred,
    vec_bytes: ValueId,
    env: &PredSplatEnv,
) -> ValueId {
    if let Some((bias_add, cmp_bound)) = match_u8_const_range(pred) {
        let shifted = em.binop(
            Opcode::Add,
            InstFlags::NONE,
            vec_bytes,
            env.const_vecs[&bias_add],
        );
        return em.icmp(
            ICmpPred::Slt,
            shifted,
            env.const_vecs[&cmp_bound],
            env.vec_ty,
        );
    }
    match pred {
        BytePred::Cmp { pred, lhs, rhs } => {
            let vl = emit_byte_expr_vec(em, lhs, vec_bytes, env);
            let vr = emit_byte_expr_vec(em, rhs, vec_bytes, env);
            em.icmp(*pred, vl, vr, env.vec_ty)
        }
        BytePred::Not(inner) => {
            let m = emit_pred_vec(em, inner, vec_bytes, env);
            em.unop(Opcode::Not, InstFlags::NONE, m)
        }
        BytePred::BinOp { op, lhs, rhs } => {
            let vl = emit_pred_vec(em, lhs, vec_bytes, env);
            let vr = emit_pred_vec(em, rhs, vec_bytes, env);
            em.binop(*op, InstFlags::NONE, vl, vr)
        }
    }
}

fn emit_byte_expr_vec(
    em: &mut BlockEmitter<'_>,
    expr: &ByteExpr,
    vec_bytes: ValueId,
    env: &PredSplatEnv,
) -> ValueId {
    match expr {
        ByteExpr::LoadedByte => vec_bytes,
        ByteExpr::ConstByte(b) => env.const_vecs[b],
        ByteExpr::InvariantByte(v) => env.inv_vecs[v],
        ByteExpr::Not(x) => {
            let vx = emit_byte_expr_vec(em, x, vec_bytes, env);
            em.unop(Opcode::Not, InstFlags::NONE, vx)
        }
        ByteExpr::BinOp { op, lhs, rhs } => {
            let vl = emit_byte_expr_vec(em, lhs, vec_bytes, env);
            let vr = emit_byte_expr_vec(em, rhs, vec_bytes, env);
            em.binop(*op, InstFlags::NONE, vl, vr)
        }
    }
}

fn extend_idx(em: &mut BlockEmitter<'_>, idx: ValueId, ext: AddrIndexExt) -> ValueId {
    match ext {
        AddrIndexExt::None => idx,
        AddrIndexExt::ZExt64 => em.cast(Opcode::ZExt, idx, TypeId::I64),
        AddrIndexExt::SExt64 => em.cast(Opcode::SExt, idx, TypeId::I64),
    }
}

fn convert_i32_to_acc_ty(em: &mut BlockEmitter<'_>, val_i32: ValueId, acc_ty: TypeId) -> ValueId {
    match acc_ty {
        TypeId::I32 => val_i32,
        TypeId::I64 | TypeId::I128 => em.cast(Opcode::ZExt, val_i32, acc_ty),
        _ => em.cast(Opcode::Trunc, val_i32, acc_ty),
    }
}

fn convert_i64_to_acc_ty(em: &mut BlockEmitter<'_>, val_i64: ValueId, acc_ty: TypeId) -> ValueId {
    match acc_ty {
        TypeId::I64 => val_i64,
        TypeId::I128 => em.cast(Opcode::ZExt, val_i64, acc_ty),
        _ => em.cast(Opcode::Trunc, val_i64, acc_ty),
    }
}

#[allow(clippy::too_many_arguments)]
fn wire_single_block_exit_direct(
    func: &mut Function,
    dom: &DomTree,
    hdr: BlockId,
    vec_post: BlockId,
    exit_bb: BlockId,
    acc_next: ValueId,
    acc_vec: ValueId,
    iv_next: ValueId,
    iv_vec: ValueId,
) {
    let existing_phis: Vec<InstId> = func
        .block_insts(exit_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for pid in &existing_phis {
        let inst = func.insts[pid.index()];
        let inc_from_hdr = func
            .phi_incomings(&inst)
            .into_iter()
            .find(|&(p, _)| p == hdr)
            .map(|(_, v)| v);
        if let Some(v) = inc_from_hdr {
            let mapped = if v == acc_next {
                acc_vec
            } else if v == iv_next {
                iv_vec
            } else {
                v
            };
            add_phi_incoming(func, *pid, vec_post, mapped);
        }
    }

    for (orig_v, vec_v) in [(acc_next, acc_vec), (iv_next, iv_vec)] {
        let mut needs_phi = false;
        for bb_idx in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bb_idx);
            if bb == hdr || bb == vec_post {
                continue;
            }
            for iid in func.block_insts(bb) {
                if existing_phis.contains(&iid) {
                    continue;
                }
                let inst = func.insts[iid.index()];
                if inst_value_uses(func, &inst).contains(&orig_v) {
                    needs_phi = true;
                    break;
                }
            }
            if needs_phi {
                break;
            }
        }
        if !needs_phi {
            continue;
        }
        let ty = func.value_type(orig_v).unwrap();
        let first = func.blocks[exit_bb.index()].first_inst;
        let (_, merged_v) = insert_phi_before(func, first, ty, &[(hdr, orig_v), (vec_post, vec_v)]);
        replace_outside_uses(func, dom, hdr, exit_bb, &existing_phis, orig_v, merged_v);
    }
}

#[allow(clippy::too_many_arguments)]
fn wire_single_block_exit_via_merge(
    func: &mut Function,
    hdr: BlockId,
    vec_post: BlockId,
    exit_merge: BlockId,
    exit_bb: BlockId,
    acc_next: ValueId,
    acc_vec: ValueId,
    iv_next: ValueId,
    iv_vec: ValueId,
    acc_ty: TypeId,
    iv_ty: TypeId,
) {
    let mut em = BlockEmitter {
        func,
        bb: exit_merge,
    };
    let (_, merged_acc) = em.phi(acc_ty, &[(hdr, acc_next), (vec_post, acc_vec)]);
    let (_, merged_iv) = em.phi(iv_ty, &[(hdr, iv_next), (vec_post, iv_vec)]);
    em.jump(exit_bb);

    let exit_phis: Vec<InstId> = em
        .func
        .block_insts(exit_bb)
        .take_while(|&iid| em.func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for pid in exit_phis {
        let inst = em.func.insts[pid.index()];
        let (start, len) = operand_pool_span(em.func, &inst);
        let mut i = 0;
        while i + 1 < len {
            if em.func.operand_pool[start + i] == hdr.raw() {
                em.func.operand_pool[start + i] = exit_merge.raw();
                let v = ValueId::new(em.func.operand_pool[start + i + 1]);
                if v == acc_next {
                    em.func.operand_pool[start + i + 1] = merged_acc.raw();
                } else if v == iv_next {
                    em.func.operand_pool[start + i + 1] = merged_iv.raw();
                }
            }
            i += 2;
        }
    }
}

fn replace_outside_uses(
    func: &mut Function,
    dom: &DomTree,
    hdr: BlockId,
    exit_bb: BlockId,
    skip_phis: &[InstId],
    old: ValueId,
    new_val: ValueId,
) {
    let old_raw = old.raw();
    let new_raw = new_val.raw();
    let new_def_id = defining_inst_id(func, new_val);
    let live: Vec<(BlockId, InstId)> = (0..func.blocks.len())
        .flat_map(|bi| {
            let bb = BlockId::from_usize(bi);
            func.block_insts(bb).map(move |iid| (bb, iid)).collect::<Vec<_>>()
        })
        .collect();

    for (bb, iid) in live {
        if bb == hdr || Some(iid) == new_def_id || skip_phis.contains(&iid) {
            continue;
        }
        let inst = func.insts[iid.index()];
        let (start, len) = operand_pool_span(func, &inst);
        if inst.op == Opcode::Phi {
            let mut i = 0;
            while i + 1 < len {
                let pred = BlockId::new(func.operand_pool[start + i]);
                if func.operand_pool[start + i + 1] == old_raw && dom.dominates(exit_bb, pred) {
                    func.operand_pool[start + i + 1] = new_raw;
                }
                i += 2;
            }
        } else if dom.dominates(exit_bb, bb) {
            replace_use_in_inst(func, iid, old, new_val);
        }
    }
}

// ---------------------------------------------------------------------------
// Local IR Emission Helpers
// ---------------------------------------------------------------------------

struct BlockEmitter<'a> {
    func: &'a mut Function,
    bb: BlockId,
}

impl BlockEmitter<'_> {
    fn emit_val(
        &mut self,
        op: Opcode,
        flags: InstFlags,
        ty: TypeId,
        vflags: ValueFlags,
        words: &[u32],
        aux: u16,
    ) -> (InstId, ValueId) {
        let inst_id = InstId::from_usize(self.func.insts.len());
        let val = self.func.alloc_value(inst_id.raw(), ty, vflags);
        let (ops_start, ops_len) = self.func.push_operands(words);
        let actual = self.func.append_inst(
            self.bb,
            Inst {
                op,
                flags,
                result: val,
                ops_start,
                ops_len,
                aux,
            },
        );
        (actual, val)
    }

    fn emit_void(&mut self, op: Opcode, flags: InstFlags, words: &[u32], aux: u16) {
        append_void(self.func, self.bb, op, flags, words, aux);
    }

    fn const_zero(&mut self, ty: TypeId) -> ValueId {
        self.emit_val(Opcode::ConstZero, InstFlags::NONE, ty, ValueFlags::CONST, &[], 0)
            .1
    }

    fn const_int(&mut self, ty: TypeId, raw_bits: u128) -> ValueId {
        let bits = ty.int_bits().unwrap_or(64);
        let masked = mask_bits(raw_bits, bits);
        if masked == 0 {
            self.const_zero(ty)
        } else {
            let cidx = self.func.aux_consts.len() as u32;
            self.func.aux_consts.push(ConstData::Int(masked));
            let inst_id = InstId::from_usize(self.func.insts.len());
            let val = self.func.alloc_value(inst_id.raw(), ty, ValueFlags::CONST);
            self.func.append_inst(
                self.bb,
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
    }

    fn const_vec_splat_u8(&mut self, byte: u8) -> ValueId {
        self.const_vec_splat_u8_ty(byte, TypeId::V128_I8)
    }

    fn const_vec_splat_u8_ty(&mut self, byte: u8, vec_ty: TypeId) -> ValueId {
        let len = vec_ty.vec_info().map_or(16, |(w, _, _)| w.bytes() as usize);
        let mut bytes = [0u8; 64];
        bytes[..len].fill(byte);
        let cidx = self.func.aux_consts.len() as u32;
        self.func
            .aux_consts
            .push(ConstData::Vec { bytes, len: len as u8 });
        let inst_id = InstId::from_usize(self.func.insts.len());
        let val = self.func.alloc_value(inst_id.raw(), vec_ty, ValueFlags::CONST);
        self.func.append_inst(
            self.bb,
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

    fn phi(&mut self, ty: TypeId, incomings: &[(BlockId, ValueId)]) -> (InstId, ValueId) {
        let mut words = Vec::with_capacity(incomings.len() * 2);
        for &(b, v) in incomings {
            words.push(b.raw());
            words.push(v.raw());
        }
        self.emit_val(Opcode::Phi, InstFlags::NONE, ty, ValueFlags::NONE, &words, 0)
    }

    fn binop(&mut self, op: Opcode, flags: InstFlags, a: ValueId, b: ValueId) -> ValueId {
        let ty = self.func.value_type(a).unwrap();
        self.emit_val(op, flags, ty, ValueFlags::NONE, &[a.raw(), b.raw()], 0)
            .1
    }

    fn unop(&mut self, op: Opcode, flags: InstFlags, a: ValueId) -> ValueId {
        let ty = self.func.value_type(a).unwrap();
        self.emit_val(op, flags, ty, ValueFlags::NONE, &[a.raw()], 0)
            .1
    }

    fn select(&mut self, cond: ValueId, t: ValueId, f: ValueId) -> ValueId {
        let ty = self.func.value_type(t).unwrap();
        self.emit_val(
            Opcode::Select,
            InstFlags::NONE,
            ty,
            ValueFlags::NONE,
            &[cond.raw(), t.raw(), f.raw()],
            0,
        )
        .1
    }

    fn cast(&mut self, op: Opcode, a: ValueId, dst_ty: TypeId) -> ValueId {
        self.emit_val(op, InstFlags::NONE, dst_ty, ValueFlags::NONE, &[a.raw()], 0)
            .1
    }

    fn icmp(&mut self, pred: ICmpPred, a: ValueId, b: ValueId, res_ty: TypeId) -> ValueId {
        self.emit_val(
            Opcode::ICmp,
            InstFlags::NONE,
            res_ty,
            ValueFlags::NONE,
            &[a.raw(), b.raw()],
            pred as u16,
        )
        .1
    }

    fn ptr_offset(&mut self, base: ValueId, off: ValueId) -> ValueId {
        self.emit_val(
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            ValueFlags::NONE,
            &[base.raw(), off.raw()],
            0,
        )
        .1
    }

    fn load(&mut self, ptr: ValueId, ty: TypeId, align: u32) -> ValueId {
        self.emit_val(
            Opcode::Load,
            InstFlags::NONE,
            ty,
            ValueFlags::NONE,
            &[ptr.raw(), align],
            0,
        )
        .1
    }

    fn vec_splat(&mut self, scalar: ValueId, vec_ty: TypeId) -> ValueId {
        self.emit_val(
            Opcode::VecSplat,
            InstFlags::NONE,
            vec_ty,
            ValueFlags::NONE,
            &[scalar.raw()],
            0,
        )
        .1
    }

    fn vec_udot(&mut self, acc: Option<ValueId>, a: ValueId, b: ValueId) -> ValueId {
        if let Some(acc_v) = acc {
            self.emit_val(
                Opcode::VecUDot,
                InstFlags::NONE,
                TypeId::V128_I32,
                ValueFlags::NONE,
                &[acc_v.raw(), a.raw(), b.raw()],
                0,
            )
            .1
        } else {
            self.emit_val(
                Opcode::VecUDot,
                InstFlags::NONE,
                TypeId::V128_I32,
                ValueFlags::NONE,
                &[a.raw(), b.raw()],
                0,
            )
            .1
        }
    }

    fn vec_sad_zero(&mut self, acc: Option<ValueId>, x: ValueId, res_ty: TypeId) -> ValueId {
        if let Some(acc_v) = acc {
            self.emit_val(
                Opcode::VecSadZero,
                InstFlags::NONE,
                res_ty,
                ValueFlags::NONE,
                &[acc_v.raw(), x.raw()],
                0,
            )
            .1
        } else {
            self.emit_val(
                Opcode::VecSadZero,
                InstFlags::NONE,
                res_ty,
                ValueFlags::NONE,
                &[x.raw()],
                0,
            )
            .1
        }
    }

    fn vec_reduce_add(&mut self, vec: ValueId, scalar_ty: TypeId) -> ValueId {
        self.emit_val(
            Opcode::VecReduceAdd,
            InstFlags::NONE,
            scalar_ty,
            ValueFlags::NONE,
            &[vec.raw()],
            0,
        )
        .1
    }

    fn jump(&mut self, target: BlockId) {
        self.emit_void(Opcode::Jump, InstFlags::NONE, &[target.raw()], 0);
    }

    fn branch(&mut self, cond: ValueId, then_bb: BlockId, else_bb: BlockId) {
        self.emit_void(
            Opcode::Branch,
            InstFlags::NONE,
            &[cond.raw(), then_bb.raw(), else_bb.raw()],
            0,
        );
    }
}

fn append_void(
    func: &mut Function,
    bb: BlockId,
    op: Opcode,
    flags: InstFlags,
    words: &[u32],
    aux: u16,
) {
    let (ops_start, ops_len) = func.push_operands(words);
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

fn insert_val_before(
    func: &mut Function,
    before: InstId,
    op: Opcode,
    flags: InstFlags,
    ty: TypeId,
    words: &[u32],
    aux: u16,
) -> ValueId {
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::NONE);
    let (ops_start, ops_len) = func.push_operands(words);
    func.insert_inst_before(
        before,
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

fn insert_phi_before(
    func: &mut Function,
    before: InstId,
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
    let actual = func.insert_inst_before(
        before,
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

fn add_phi_incoming(func: &mut Function, phi_id: InstId, pred: BlockId, val: ValueId) {
    let inst = func.insts[phi_id.index()];
    let mut words = func.inst_raw_operands(&inst).to_vec();
    words.push(pred.raw());
    words.push(val.raw());
    let (ops_start, ops_len) = func.push_operands(&words);
    func.insts[phi_id.index()].ops_start = ops_start;
    func.insts[phi_id.index()].ops_len = ops_len;
}

fn set_phi_incoming_val(func: &mut Function, phi_id: InstId, pred: BlockId, new_val: ValueId) {
    let inst = func.insts[phi_id.index()];
    let (start, len) = operand_pool_span(func, &inst);
    let mut i = 0;
    while i + 1 < len {
        if func.operand_pool[start + i] == pred.raw() {
            func.operand_pool[start + i + 1] = new_val.raw();
            return;
        }
        i += 2;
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

    fn build_count_byte_eq_module(
        target: TargetSpec,
        buf: Vec<u8>,
        needle: u8,
    ) -> (Module, wz_ir::FuncId) {
        let mut mb = ModuleBuilder::new(target);
        let data_id = mb.add_data("haystack", 1, DataSection::Rodata, buf);

        let kernel = mb.declare_function(
            "count_eq",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(kernel);
            let ptr = fb.param(0);
            let len = fb.param(1);

            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit_bb = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let needle_c = fb.const_int(TypeId::I8, u128::from(needle));
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let cond = fb.icmp(ICmpPred::Ult, i_phi, len);
            fb.branch(cond, body, exit_bb);

            fb.switch_to_block(body);
            let p = fb.ptr_offset(ptr, i_phi);
            let b = fb.load(p, TypeId::I8, 1);
            let eq = fb.icmp(ICmpPred::Eq, b, needle_c);
            let inc = fb.cast(Opcode::ZExt, eq, TypeId::I64);
            let acc_next = fb.add(acc_phi, inc);
            let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i_phi, one);
            fb.add_phi_incoming(i_phi_id, body, i_next);
            fb.add_phi_incoming(acc_phi_id, body, acc_next);
            fb.jump(hdr);

            fb.switch_to_block(exit_bb);
            fb.ret(&[acc_phi]);
            fb.finish();
        }

        // Driver accepts `(offset, len)` so we can also test unaligned starts & varied lengths.
        let driver = mb.declare_function(
            "driver",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let off = fb.param(0);
            let len = fb.param(1);
            let base = fb.addr_of_data(data_id);
            let p = fb.ptr_offset(base, off);
            let res = fb.call(kernel, &[p, len], TypeId::I64, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }

        (mb.finish(), driver)
    }

    fn build_popcnt_module(target: TargetSpec, buf: Vec<u8>) -> (Module, wz_ir::FuncId) {
        let mut mb = ModuleBuilder::new(target);
        let data_id = mb.add_data("bits_buf", 1, DataSection::Rodata, buf);

        let kernel = mb.declare_function(
            "count_bits",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(kernel);
            let ptr = fb.param(0);
            let len = fb.param(1);

            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit_bb = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let cond = fb.icmp(ICmpPred::Ult, i_phi, len);
            fb.branch(cond, body, exit_bb);

            fb.switch_to_block(body);
            let p = fb.ptr_offset(ptr, i_phi);
            let b = fb.load(p, TypeId::I8, 1);
            let pc = fb.unop(Opcode::Popcnt, InstFlags::NONE, b);
            let inc = fb.cast(Opcode::ZExt, pc, TypeId::I64);
            let acc_next = fb.add(acc_phi, inc);
            let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i_phi, one);
            fb.add_phi_incoming(i_phi_id, body, i_next);
            fb.add_phi_incoming(acc_phi_id, body, acc_next);
            fb.jump(hdr);

            fb.switch_to_block(exit_bb);
            fb.ret(&[acc_phi]);
            fb.finish();
        }

        let driver = mb.declare_function(
            "driver_popcnt",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let off = fb.param(0);
            let len = fb.param(1);
            let base = fb.addr_of_data(data_id);
            let p = fb.ptr_offset(base, off);
            let res = fb.call(kernel, &[p, len], TypeId::I64, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }

        (mb.finish(), driver)
    }

    fn has_vec_udot(func: &Function) -> bool {
        (0..func.blocks.len()).any(|bi| {
            func.block_insts(BlockId::from_usize(bi)).any(|iid| {
                matches!(
                    func.insts[iid.index()].op,
                    Opcode::VecUDot | Opcode::VecSadZero
                )
            })
        })
    }

    #[test]
    fn byte_predicate_count_multi_chunk_over_20000_bytes() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        // 20,500 identical bytes (320 chunks of 64B > K_max=255): exercises multi-chunk drain!
        let buf = vec![b'A'; 20_500];
        let (module, driver) = build_count_byte_eq_module(target, buf, b'A');
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let interp_cfg = InterpConfig {
            step_fuel: 2_000_000,
            max_call_depth: 64,
        };

        let after = diff_check_pass(
            &module,
            &ByteReductionsPass,
            driver,
            &[InterpValue::i64(0), InterpValue::i64(20_500)],
            cfg,
            interp_cfg,
        )
        .unwrap();
        let kfn = after.functions.iter().find(|f| f.name == "count_eq").unwrap();
        assert!(has_vec_udot(kfn), "expected VecUDot drain in vectorized count_eq");
    }

    #[test]
    fn byte_popcnt_multi_chunk_over_2500_bytes() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        // 2,600 bytes of 0xFF (40 chunks of 64B > K_max=31): exercises multi-chunk popcnt drain!
        let buf = vec![0xFFu8; 2_600];
        let (module, driver) = build_popcnt_module(target, buf);
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let interp_cfg = InterpConfig {
            step_fuel: 2_000_000,
            max_call_depth: 64,
        };

        let after = diff_check_pass(
            &module,
            &ByteReductionsPass,
            driver,
            &[InterpValue::i64(0), InterpValue::i64(2_600)],
            cfg,
            interp_cfg,
        )
        .unwrap();
        let kfn = after
            .functions
            .iter()
            .find(|f| f.name == "count_bits")
            .unwrap();
        assert!(
            has_vec_udot(kfn),
            "expected VecUDot drain in vectorized count_bits"
        );
    }

    #[test]
    fn byte_reductions_short_and_unaligned_tails() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let buf: Vec<u8> = (0usize..128)
            .map(|i| if i.is_multiple_of(3) { b',' } else { (i & 0x7F) as u8 })
            .collect();
        let (module, driver) = build_count_byte_eq_module(target, buf, b',');
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        for off in [0i64, 1, 3] {
            for len in [0i64, 1, 15, 16, 63, 64, 65, 100] {
                diff_check_pass(
                    &module,
                    &ByteReductionsPass,
                    driver,
                    &[InterpValue::i64(off), InterpValue::i64(len)],
                    cfg.clone(),
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn byte_reductions_suppressed_under_os() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let buf = vec![b'x'; 256];
        let (module, driver) = build_count_byte_eq_module(target, buf, b'x');
        let cfg = OptPipelineConfig::for_level(OptLevel::Size, target);

        let after = diff_check_pass(
            &module,
            &ByteReductionsPass,
            driver,
            &[InterpValue::i64(0), InterpValue::i64(256)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        let kfn = after.functions.iter().find(|f| f.name == "count_eq").unwrap();
        assert!(
            !has_vec_udot(kfn),
            "ByteReductionsPass must be suppressed under -Os"
        );
    }

    #[test]
    fn byte_reductions_rejects_wrapping_zext_sext_and_i32_ptr_offset() {
        // A2 regression: wrapping `ZExt64(Add(iv_i32, 80))`, `SExt64(Add(iv_i32, 80))`, and
        // wrapping `I32` `PtrOffset` must be rejected (zero OOB trap under `diff_check_pass`).
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        for mode in 0u8..3 {
            let buf: Vec<u8> = (0usize..80)
                .map(|i| if i.is_multiple_of(3) { b'Z' } else { b'a' })
                .collect();
            let mut mb = ModuleBuilder::new(target);
            let data_id = mb.add_data("wrap_buf", 1, DataSection::Rodata, buf);

            let kernel = mb.declare_function(
                "count_wrap_idx",
                vec![TypeId::PTR],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(kernel);
                let ptr = fb.param(0);

                let ph = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let exit_bb = fb.create_block();

                fb.switch_to_block(ph);
                let zero64 = fb.const_zero(TypeId::I64);
                let one32 = fb.const_int(TypeId::I32, 1);
                let c80 = fb.const_int(TypeId::I32, 80);
                let needle = fb.const_int(TypeId::I8, u128::from(b'Z'));
                let (i_start, i_end, pred, base_ptr) = match mode {
                    0 => {
                        let s = fb.const_int(TypeId::I32, u128::from(0xFFFF_FFB0u32));
                        let e = fb.const_int(TypeId::I32, u128::from(0xFFFF_FFFFu32));
                        (s, e, ICmpPred::Ult, ptr)
                    }
                    _ => {
                        let s = fb.const_int(TypeId::I32, u128::from(0x7FFF_FFB0u32));
                        let e = fb.const_int(TypeId::I32, u128::from(0x7FFF_FFFFu32));
                        let shift = fb.const_int(TypeId::I64, 0x8000_0000u128);
                        let shifted = fb.ptr_offset(ptr, shift);
                        (s, e, ICmpPred::Slt, shifted)
                    }
                };
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (i_phi_id, i_phi) = fb.phi(TypeId::I32, &[(ph, i_start)]);
                let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[(ph, zero64)]);
                let cond = fb.icmp(pred, i_phi, i_end);
                fb.branch(cond, body, exit_bb);

                fb.switch_to_block(body);
                let p = match mode {
                    0 => {
                        let wrapped = fb.add(i_phi, c80); // no NUW!
                        let idx64 = fb.cast(Opcode::ZExt, wrapped, TypeId::I64);
                        fb.ptr_offset(base_ptr, idx64)
                    }
                    1 => {
                        let wrapped = fb.add(i_phi, c80); // no NSW!
                        let idx64 = fb.cast(Opcode::SExt, wrapped, TypeId::I64);
                        fb.ptr_offset(base_ptr, idx64)
                    }
                    _ => {
                        let wrapped = fb.add(i_phi, c80); // no NSW!
                        fb.ptr_offset(base_ptr, wrapped)
                    }
                };
                let b = fb.load(p, TypeId::I8, 1);
                let eq = fb.icmp(ICmpPred::Eq, b, needle);
                let inc = fb.cast(Opcode::ZExt, eq, TypeId::I64);
                let acc_next = fb.add(acc_phi, inc);
                let i_next = fb.add(i_phi, one32);
                fb.add_phi_incoming(i_phi_id, body, i_next);
                fb.add_phi_incoming(acc_phi_id, body, acc_next);
                fb.jump(hdr);

                fb.switch_to_block(exit_bb);
                fb.ret(&[acc_phi]);
                fb.finish();
            }

            let driver =
                mb.declare_function("driver_a2", vec![], vec![TypeId::I64], CallingConv::Rust);
            {
                let mut fb = mb.build_function(driver);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let base = fb.addr_of_data(data_id);
                let res = fb.call(kernel, &[base], TypeId::I64, None, None).unwrap();
                fb.ret(&[res]);
                fb.finish();
            }

            let module = mb.finish();
            let after = diff_check_pass(
                &module,
                &ByteReductionsPass,
                driver,
                &[],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            let kfn = after
                .functions
                .iter()
                .find(|f| f.name == "count_wrap_idx")
                .unwrap();
            assert!(
                !has_vec_udot(kfn),
                "ByteReductionsPass mode {mode} must reject wrapping i32 index arithmetic"
            );
        }
    }

    #[test]
    fn byte_reductions_two_sequential_single_block_loops_verify_cleanly() {
        // A3 regression: two sequential SingleBlock byte-reduction loops where loop 2 uses
        // loop 1's exit accumulator value must recompute analyses between transforms.
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let buf: Vec<u8> = (0usize..140)
            .map(|i| match i % 5 {
                0 => b'a',
                1 => b'b',
                _ => b'.',
            })
            .collect();
        let mut mb = ModuleBuilder::new(target);
        let data_id = mb.add_data("seq_buf", 1, DataSection::Rodata, buf);

        let kernel = mb.declare_function(
            "two_sb_byte_counts",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(kernel);
            let ptr = fb.param(0);
            let len = fb.param(1);

            let ph1 = fb.create_block();
            let hdr1 = fb.create_block();
            let ph2 = fb.create_block();
            let hdr2 = fb.create_block();
            let exit2 = fb.create_block();

            fb.switch_to_block(ph1);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let ca = fb.const_int(TypeId::I8, u128::from(b'a'));
            let cb = fb.const_int(TypeId::I8, u128::from(b'b'));
            fb.jump(hdr1);

            // Loop 1 (SingleBlock): count 'a'.
            fb.switch_to_block(hdr1);
            let (i1_id, i1) = fb.phi(TypeId::I64, &[(ph1, zero)]);
            let (a1_id, a1) = fb.phi(TypeId::I64, &[(ph1, zero)]);
            let p1 = fb.ptr_offset(ptr, i1);
            let b1 = fb.load(p1, TypeId::I8, 1);
            let eq1 = fb.icmp(ICmpPred::Eq, b1, ca);
            let inc1 = fb.cast(Opcode::ZExt, eq1, TypeId::I64);
            let a1_next = fb.add(a1, inc1);
            let i1_next = fb.binop(Opcode::Add, InstFlags::NUW, i1, one);
            let c1 = fb.icmp(ICmpPred::Ult, i1_next, len);
            fb.add_phi_incoming(i1_id, hdr1, i1_next);
            fb.add_phi_incoming(a1_id, hdr1, a1_next);
            fb.branch(c1, hdr1, ph2);

            // Dedicated exit of Loop 1 / Preheader of Loop 2.
            fb.switch_to_block(ph2);
            fb.jump(hdr2);

            // Loop 2 (SingleBlock): count 'b', seeded with `a1_next` from Loop 1!
            fb.switch_to_block(hdr2);
            let (i2_id, i2) = fb.phi(TypeId::I64, &[(ph2, zero)]);
            let (a2_id, a2) = fb.phi(TypeId::I64, &[(ph2, a1_next)]);
            let p2 = fb.ptr_offset(ptr, i2);
            let b2 = fb.load(p2, TypeId::I8, 1);
            let eq2 = fb.icmp(ICmpPred::Eq, b2, cb);
            let inc2 = fb.cast(Opcode::ZExt, eq2, TypeId::I64);
            let a2_next = fb.add(a2, inc2);
            let i2_next = fb.binop(Opcode::Add, InstFlags::NUW, i2, one);
            let c2 = fb.icmp(ICmpPred::Ult, i2_next, len);
            fb.add_phi_incoming(i2_id, hdr2, i2_next);
            fb.add_phi_incoming(a2_id, hdr2, a2_next);
            fb.branch(c2, hdr2, exit2);

            fb.switch_to_block(exit2);
            fb.ret(&[a2_next]);
            fb.finish();
        }

        let driver = mb.declare_function(
            "driver_seq_sb",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let len = fb.param(0);
            let base = fb.addr_of_data(data_id);
            let res = fb.call(kernel, &[base, len], TypeId::I64, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }

        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut last_after = None;
        for len in [1i64, 16, 64, 65, 130] {
            let after = diff_check_pass(
                &module,
                &ByteReductionsPass,
                driver,
                &[InterpValue::i64(len)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            wz_ir::verify_function(&after, kernel).expect("post-pass kernel must verify");
            last_after = Some(after);
        }
        let after = last_after.unwrap();
        let kfn = after.defined_func(kernel).unwrap();
        let udot_count: usize = (0..kfn.blocks.len())
            .map(|bi| {
                kfn.block_insts(BlockId::from_usize(bi))
                    .filter(|&iid| {
                        matches!(
                            kfn.insts[iid.index()].op,
                            Opcode::VecUDot | Opcode::VecSadZero
                        )
                    })
                    .count()
            })
            .sum();
        assert!(
            udot_count >= 10,
            "expected both sequential SingleBlock loops to vectorize, got {udot_count} VecUDot/VecSadZero ops"
        );
    }

    #[test]
    fn byte_reductions_single_block_exit_with_unreachable_pred_and_direct_use() {
        // A4 regression: SingleBlock exit with an unreachable predecessor + direct non-Phi use.
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let buf: Vec<u8> = (0usize..128)
            .map(|i| if i.is_multiple_of(4) { b'x' } else { b'y' })
            .collect();
        let mut mb = ModuleBuilder::new(target);
        let data_id = mb.add_data("sb_dead_buf", 1, DataSection::Rodata, buf);

        let kernel = mb.declare_function(
            "sb_dead_pred",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(kernel);
            let ptr = fb.param(0);
            let len = fb.param(1);

            let ph = fb.create_block();
            let hdr = fb.create_block();
            let exit_bb = fb.create_block();
            let dead_bb = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let cx = fb.const_int(TypeId::I8, u128::from(b'x'));
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let (a_id, a_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let p = fb.ptr_offset(ptr, i_phi);
            let b = fb.load(p, TypeId::I8, 1);
            let eq = fb.icmp(ICmpPred::Eq, b, cx);
            let inc = fb.cast(Opcode::ZExt, eq, TypeId::I64);
            let a_next = fb.add(a_phi, inc);
            let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i_phi, one);
            let cond = fb.icmp(ICmpPred::Ult, i_next, len);
            fb.add_phi_incoming(i_id, hdr, i_next);
            fb.add_phi_incoming(a_id, hdr, a_next);
            fb.branch(cond, hdr, exit_bb);

            fb.switch_to_block(dead_bb);
            fb.jump(exit_bb);

            fb.switch_to_block(exit_bb);
            fb.ret(&[a_next]);
            fb.finish();
        }

        let driver = mb.declare_function(
            "driver_a4",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let len = fb.param(0);
            let base = fb.addr_of_data(data_id);
            let res = fb.call(kernel, &[base, len], TypeId::I64, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }

        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let after = diff_check_pass(
            &module,
            &ByteReductionsPass,
            driver,
            &[InterpValue::i64(100)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        wz_ir::verify_function(&after, kernel).expect("post-pass kernel must verify");
        let kfn = after.defined_func(kernel).unwrap();
        assert!(
            !has_vec_udot(kfn),
            "SingleBlock exit with unreachable pred + direct use must not vectorize into broken merge"
        );
    }

    #[test]
    fn u8_const_range_fold_matches_all_256_bytes() {
        let eval_signed = |bias_add: u8, cmp_bound: u8, b: u8| -> bool {
            let shifted = b.wrapping_add(bias_add) as i8;
            shifted < (cmp_bound as i8)
        };
        let cases: &[(&str, BytePred, u8, u8)] = &[
            (
                "digits",
                BytePred::BinOp {
                    op: Opcode::And,
                    lhs: Box::new(BytePred::Cmp {
                        pred: ICmpPred::Uge,
                        lhs: ByteExpr::LoadedByte,
                        rhs: ByteExpr::ConstByte(b'0'),
                    }),
                    rhs: Box::new(BytePred::Cmp {
                        pred: ICmpPred::Ule,
                        lhs: ByteExpr::LoadedByte,
                        rhs: ByteExpr::ConstByte(b'9'),
                    }),
                },
                b'0',
                b'9',
            ),
            (
                "reversed_exclusive",
                BytePred::BinOp {
                    op: Opcode::And,
                    lhs: Box::new(BytePred::Cmp {
                        pred: ICmpPred::Ugt,
                        lhs: ByteExpr::ConstByte(0x80),
                        rhs: ByteExpr::LoadedByte,
                    }),
                    rhs: Box::new(BytePred::Cmp {
                        pred: ICmpPred::Ult,
                        lhs: ByteExpr::ConstByte(0x0F),
                        rhs: ByteExpr::LoadedByte,
                    }),
                },
                0x10,
                0x7F,
            ),
            (
                "span_254",
                BytePred::BinOp {
                    op: Opcode::And,
                    lhs: Box::new(BytePred::Cmp {
                        pred: ICmpPred::Uge,
                        lhs: ByteExpr::LoadedByte,
                        rhs: ByteExpr::ConstByte(0),
                    }),
                    rhs: Box::new(BytePred::Cmp {
                        pred: ICmpPred::Ule,
                        lhs: ByteExpr::LoadedByte,
                        rhs: ByteExpr::ConstByte(254),
                    }),
                },
                0,
                254,
            ),
            (
                "single_ult",
                BytePred::Cmp {
                    pred: ICmpPred::Ult,
                    lhs: ByteExpr::LoadedByte,
                    rhs: ByteExpr::ConstByte(10),
                },
                0,
                9,
            ),
            (
                "single_ugt",
                BytePred::Cmp {
                    pred: ICmpPred::Ugt,
                    lhs: ByteExpr::LoadedByte,
                    rhs: ByteExpr::ConstByte(200),
                },
                201,
                255,
            ),
        ];
        for (name, pred, lo, hi) in cases {
            let (bias, bound) = match_u8_const_range(pred)
                .unwrap_or_else(|| panic!("{name} should fold"));
            for b in 0..=255u8 {
                let got = eval_signed(bias, bound, b);
                let exp = b >= *lo && b <= *hi;
                assert_eq!(got, exp, "{name}: mismatch at b={b} (bias={bias:#x}, bound={bound:#x})");
            }
        }
        let full_span = BytePred::BinOp {
            op: Opcode::And,
            lhs: Box::new(BytePred::Cmp {
                pred: ICmpPred::Uge,
                lhs: ByteExpr::LoadedByte,
                rhs: ByteExpr::ConstByte(0),
            }),
            rhs: Box::new(BytePred::Cmp {
                pred: ICmpPred::Ule,
                lhs: ByteExpr::LoadedByte,
                rhs: ByteExpr::ConstByte(255),
            }),
        };
        assert_eq!(match_u8_const_range(&full_span), None);
    }

    fn build_ptr_step_switch_diamond_to_header_module(
        target: TargetSpec,
        buf: Vec<u8>,
        cases: &[(u8, bool)], // (byte, to_third_bb)
        inc_step: u128,
        ptr_step: u128,
        cmp_pred: ICmpPred,
        exit_on_true: bool,
    ) -> (Module, wz_ir::FuncId) {
        let mut mb = ModuleBuilder::new(target);
        let data_id = mb.add_data("delim_buf", 1, DataSection::Rodata, buf);
        let kernel = mb.declare_function(
            "wz_delimiters_ir",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(kernel);
            let ptr_start = fb.param(0);
            let len = fb.param(1);

            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let inc_bb = fb.create_block();
            let exit_bb = fb.create_block();
            let has_third = cases.iter().any(|&(_, third)| third);
            let third_bb = has_third.then(|| fb.create_block());

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let step_p = fb.const_int(TypeId::I64, ptr_step);
            let step_a = fb.const_int(TypeId::I64, inc_step);
            let step_a2 = has_third.then(|| fb.const_int(TypeId::I64, 2));
            let ptr_end = fb.ptr_offset(ptr_start, len);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (ptr_phi_id, ptr_phi) = fb.phi(TypeId::PTR, &[(ph, ptr_start)]);
            let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let cond = fb.icmp(cmp_pred, ptr_phi, ptr_end);
            if exit_on_true {
                fb.branch(cond, exit_bb, body);
            } else {
                fb.branch(cond, body, exit_bb);
            }

            fb.switch_to_block(body);
            let ptr_next = fb.ptr_offset(ptr_phi, step_p);
            let b = fb.load(ptr_phi, TypeId::I8, 1);
            let sw_cases = cases
                .iter()
                .map(|&(ch, third)| {
                    let dest = if third {
                        third_bb.unwrap()
                    } else {
                        inc_bb
                    };
                    (u128::from(ch), dest)
                })
                .collect();
            fb.switch(b, hdr, sw_cases);
            fb.add_phi_incoming(ptr_phi_id, body, ptr_next);
            fb.add_phi_incoming(acc_phi_id, body, acc_phi);

            fb.switch_to_block(inc_bb);
            let acc_inc = fb.add(acc_phi, step_a);
            fb.add_phi_incoming(ptr_phi_id, inc_bb, ptr_next);
            fb.add_phi_incoming(acc_phi_id, inc_bb, acc_inc);
            fb.jump(hdr);

            if let Some(tbb) = third_bb {
                fb.switch_to_block(tbb);
                let acc_t = fb.add(acc_phi, step_a2.unwrap());
                fb.add_phi_incoming(ptr_phi_id, tbb, ptr_next);
                fb.add_phi_incoming(acc_phi_id, tbb, acc_t);
                fb.jump(hdr);
            }

            fb.switch_to_block(exit_bb);
            fb.ret(&[acc_phi]);
            fb.finish();
        }

        let driver = mb.declare_function(
            "driver_delims",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let len = fb.param(0);
            let base = fb.addr_of_data(data_id);
            let res = fb.call(kernel, &[base, len], TypeId::I64, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }

        (mb.finish(), driver)
    }

    fn has_vec_i8_op(func: &Function, op: Opcode) -> bool {
        (0..func.blocks.len()).any(|bi| {
            func.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = func.insts[iid.index()];
                inst.op == op && func.value_type(inst.result) == Some(TypeId::V128_I8)
            })
        })
    }

    #[test]
    fn byte_reductions_ptr_step_delimiter_switch_diamond_to_header() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let buf: Vec<u8> = (0usize..1024)
            .map(|i| match i % 7 {
                0 => b',',
                2 => b':',
                5 => b'\n',
                _ => b'a' + (i % 26) as u8,
            })
            .collect();
        let (module, driver) = build_ptr_step_switch_diamond_to_header_module(
            target,
            buf,
            &[(b',', false), (b':', false), (b'\n', false)],
            1,
            1,
            ICmpPred::Eq,
            true,
        );
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let interp_cfg = InterpConfig {
            step_fuel: 500_000,
            max_call_depth: 64,
        };

        let mut last_after = None;
        for len in [0i64, 1, 15, 16, 63, 64, 65, 255, 256, 300, 1024] {
            let after = diff_check_pass(
                &module,
                &ByteReductionsPass,
                driver,
                &[InterpValue::i64(len)],
                cfg.clone(),
                interp_cfg,
            )
            .unwrap();
            wz_ir::verify_module(&after).unwrap();
            last_after = Some(after);
        }
        let after = last_after.unwrap();
        let kfn = after
            .functions
            .iter()
            .find(|f| f.name == "wz_delimiters_ir")
            .unwrap();
        assert!(has_vec_udot(kfn), "expected VecUDot drain in wz_delimiters_ir");
        assert!(
            has_vec_i8_op(kfn, Opcode::Sub),
            "predicate accumulation must use V128_I8 Sub(acc, mask)"
        );
        assert!(
            !has_vec_i8_op(kfn, Opcode::And),
            "predicate accumulation must not emit V128_I8 And(mask, ones_vec)"
        );
    }

    #[test]
    fn byte_reductions_vec_sub_multi_chunk_exact_on_aarch64() {
        // Exercises > 255 iterations (20,500 matching bytes) on ARM64 NEON `Sub(acc, mask)` + `VecUDot`.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let buf = vec![b','; 20_500];
        let (module, driver) = build_ptr_step_switch_diamond_to_header_module(
            target,
            buf,
            &[(b',', false), (b':', false), (b'\n', false)],
            1,
            1,
            ICmpPred::Ne,
            false,
        );
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let interp_cfg = InterpConfig {
            step_fuel: 2_000_000,
            max_call_depth: 64,
        };
        let after = diff_check_pass(
            &module,
            &ByteReductionsPass,
            driver,
            &[InterpValue::i64(20_500)],
            cfg,
            interp_cfg,
        )
        .unwrap();
        wz_ir::verify_module(&after).unwrap();
        let kfn = after
            .functions
            .iter()
            .find(|f| f.name == "wz_delimiters_ir")
            .unwrap();
        assert!(has_vec_udot(kfn));
        assert!(has_vec_i8_op(kfn, Opcode::Sub));
        assert!(!has_vec_i8_op(kfn, Opcode::And));
    }

    #[test]
    fn byte_reductions_ptr_step_diamond_with_latch_and_single_block() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let buf: Vec<u8> = (0usize..150)
            .map(|i| match i % 5 {
                0 => b',',
                3 => b':',
                _ => b'x',
            })
            .collect();

        // 1. 4-block `DiamondWithLatch` with `PtrStep` + `ICmp::Ult` + `Branch(Or-chain)`.
        {
            let mut mb = ModuleBuilder::new(target);
            let data_id = mb.add_data("d4_buf", 1, DataSection::Rodata, buf.clone());
            let kernel = mb.declare_function(
                "d4_ptr_step",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(kernel);
                let ptr_start = fb.param(0);
                let len = fb.param(1);
                let ph = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let inc_bb = fb.create_block();
                let latch = fb.create_block();
                let exit_bb = fb.create_block();

                fb.switch_to_block(ph);
                let zero = fb.const_zero(TypeId::I64);
                let one = fb.const_int(TypeId::I64, 1);
                let c_comma = fb.const_int(TypeId::I8, u128::from(b','));
                let c_colon = fb.const_int(TypeId::I8, u128::from(b':'));
                let ptr_end = fb.ptr_offset(ptr_start, len);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (p_id, p_phi) = fb.phi(TypeId::PTR, &[(ph, ptr_start)]);
                let (a_id, a_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
                let cont = fb.icmp(ICmpPred::Ult, p_phi, ptr_end);
                fb.branch(cont, body, exit_bb);

                fb.switch_to_block(body);
                let b = fb.load(p_phi, TypeId::I8, 1);
                let e1 = fb.icmp(ICmpPred::Eq, b, c_comma);
                let e2 = fb.icmp(ICmpPred::Eq, b, c_colon);
                let hit = fb.binop(Opcode::Or, InstFlags::NONE, e1, e2);
                fb.branch(hit, inc_bb, latch);

                fb.switch_to_block(inc_bb);
                let a_inc = fb.add(a_phi, one);
                fb.jump(latch);

                fb.switch_to_block(latch);
                let (_, a_next) = fb.phi(TypeId::I64, &[(body, a_phi), (inc_bb, a_inc)]);
                let p_next = fb.ptr_offset(p_phi, one);
                fb.add_phi_incoming(p_id, latch, p_next);
                fb.add_phi_incoming(a_id, latch, a_next);
                fb.jump(hdr);

                fb.switch_to_block(exit_bb);
                fb.ret(&[a_phi]);
                fb.finish();
            }
            let driver = mb.declare_function(
                "driver_d4",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(driver);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let len = fb.param(0);
                let base = fb.addr_of_data(data_id);
                let res = fb.call(kernel, &[base, len], TypeId::I64, None, None).unwrap();
                fb.ret(&[res]);
                fb.finish();
            }
            let module = mb.finish();
            let mut last = None;
            for len in [0i64, 1, 15, 16, 63, 64, 65, 150] {
                let after = diff_check_pass(
                    &module,
                    &ByteReductionsPass,
                    driver,
                    &[InterpValue::i64(len)],
                    cfg.clone(),
                    InterpConfig::default(),
                )
                .unwrap();
                wz_ir::verify_module(&after).unwrap();
                last = Some(after);
            }
            let last_after = last.unwrap();
            let kfn = last_after.defined_func(kernel).unwrap();
            assert!(has_vec_udot(kfn), "DiamondWithLatch PtrStep must vectorize");
        }

        // 2. `SingleBlock` with `PtrStep` testing `ptr_next` via inverted `Uge` exit.
        {
            let mut mb = ModuleBuilder::new(target);
            let data_id = mb.add_data("sb_ptr_buf", 1, DataSection::Rodata, buf);
            let kernel = mb.declare_function(
                "sb_ptr_step",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(kernel);
                let ptr_start = fb.param(0);
                let len = fb.param(1);
                let ph = fb.create_block();
                let hdr = fb.create_block();
                let exit_bb = fb.create_block();

                fb.switch_to_block(ph);
                let zero = fb.const_zero(TypeId::I64);
                let one = fb.const_int(TypeId::I64, 1);
                let c_comma = fb.const_int(TypeId::I8, u128::from(b','));
                let ptr_end = fb.ptr_offset(ptr_start, len);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (p_id, p_phi) = fb.phi(TypeId::PTR, &[(ph, ptr_start)]);
                let (a_id, a_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
                let b = fb.load(p_phi, TypeId::I8, 1);
                let eq = fb.icmp(ICmpPred::Eq, b, c_comma);
                let inc = fb.cast(Opcode::ZExt, eq, TypeId::I64);
                let a_next = fb.add(a_phi, inc);
                let p_next = fb.ptr_offset(p_phi, one);
                let done = fb.icmp(ICmpPred::Uge, p_next, ptr_end);
                fb.add_phi_incoming(p_id, hdr, p_next);
                fb.add_phi_incoming(a_id, hdr, a_next);
                fb.branch(done, exit_bb, hdr);

                fb.switch_to_block(exit_bb);
                fb.ret(&[a_next]);
                fb.finish();
            }
            let driver = mb.declare_function(
                "driver_sb_ptr",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(driver);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let len = fb.param(0);
                let base = fb.addr_of_data(data_id);
                let res = fb.call(kernel, &[base, len], TypeId::I64, None, None).unwrap();
                fb.ret(&[res]);
                fb.finish();
            }
            let module = mb.finish();
            let mut last = None;
            for len in [1i64, 15, 16, 63, 64, 65, 150] {
                let after = diff_check_pass(
                    &module,
                    &ByteReductionsPass,
                    driver,
                    &[InterpValue::i64(len)],
                    cfg.clone(),
                    InterpConfig::default(),
                )
                .unwrap();
                wz_ir::verify_module(&after).unwrap();
                last = Some(after);
            }
            let last_after = last.unwrap();
            let kfn = last_after.defined_func(kernel).unwrap();
            assert!(has_vec_udot(kfn), "SingleBlock PtrStep must vectorize");
        }
    }

    #[test]
    fn byte_reductions_rejects_invalid_switches_and_ptr_steps() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let buf: Vec<u8> = (0usize..128).map(|i| (i & 0x7F) as u8).collect();

        // 1. > 6 distinct byte cases in Switch.
        // 2. 3-outcome Switch.
        // 3. acc incremented by 2 instead of 1.
        // 4. ptr stepped by 2 instead of 1.
        // 5. signed pointer compare (Slt).
        type RejectCase<'a> = (&'a str, &'a [(u8, bool)], u128, u128, ICmpPred, bool);
        let rejects: &[RejectCase<'_>] = &[
            (
                "seven_cases",
                &[
                    (1, false),
                    (2, false),
                    (3, false),
                    (4, false),
                    (5, false),
                    (6, false),
                    (7, false),
                ],
                1,
                1,
                ICmpPred::Ne,
                false,
            ),
            (
                "three_targets",
                &[(b',', false), (b':', true)],
                1,
                1,
                ICmpPred::Ne,
                false,
            ),
            (
                "inc_by_two",
                &[(b',', false), (b':', false)],
                2,
                1,
                ICmpPred::Ne,
                false,
            ),
            (
                "ptr_step_two",
                &[(b',', false), (b':', false)],
                1,
                2,
                ICmpPred::Ult,
                false,
            ),
            (
                "signed_ptr_cmp",
                &[(b',', false), (b':', false)],
                1,
                1,
                ICmpPred::Slt,
                false,
            ),
        ];

        for &(label, cases, inc_step, ptr_step, pred, exit_on_true) in rejects {
            let (module, driver) = build_ptr_step_switch_diamond_to_header_module(
                target,
                buf.clone(),
                cases,
                inc_step,
                ptr_step,
                pred,
                exit_on_true,
            );
            let after = diff_check_pass(
                &module,
                &ByteReductionsPass,
                driver,
                &[InterpValue::i64(128)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            wz_ir::verify_module(&after).unwrap();
            let kfn = after
                .functions
                .iter()
                .find(|f| f.name == "wz_delimiters_ir")
                .unwrap();
            assert!(!has_vec_udot(kfn), "{label} must NOT vectorize");
        }
    }

    #[test]
    fn byte_reductions_vectorizes_prelowered_bitset_predicate_like_wz_delimiters() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut buf = vec![b'a'; 300];
        for idx in [0usize, 1, 15, 16, 63, 64, 65, 128, 255, 256, 299] {
            buf[idx] = match idx % 3 {
                0 => b'\n',
                1 => b',',
                _ => b':',
            };
        }
        // Boundary bytes to confirm zero false positives around `span = 59` and high bytes.
        buf[5] = 0;
        buf[6] = 59;
        buf[7] = 64;
        buf[8] = 255;

        let mut mb = ModuleBuilder::new(target);
        let data_id = mb.add_data("delim_buf", 1, DataSection::Rodata, buf);
        let fid = mb.declare_function(
            "wz_delimiters_bitset",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::C,
        );
        {
            let mut fb = mb.build_function(fid);
            let ptr = fb.param(0);
            let len = fb.param(1);
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let one = fb.const_int(TypeId::I64, 1);
            let span = fb.const_int(TypeId::I64, 59);
            let mask = fb.const_int(
                TypeId::I64,
                u128::from((1u64 << 10) | (1u64 << 44) | (1u64 << 58)),
            );
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[(entry, zero)]);
            let more = fb.icmp(ICmpPred::Ult, i_phi, len);
            fb.branch(more, body, exit);

            fb.switch_to_block(body);
            let p = fb.ptr_offset(ptr, i_phi);
            let b = fb.load(p, TypeId::I8, 1);
            let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
            let in_rng = fb.icmp(ICmpPred::Ult, b64, span);
            let safe_sh = fb.select(in_rng, b64, zero);
            let shr = fb.binop(Opcode::LShr, InstFlags::NONE, mask, safe_sh);
            let bit = fb.binop(Opcode::And, InstFlags::NONE, shr, one);
            let bit_set = fb.icmp(ICmpPred::Ne, bit, zero);
            let cond = fb.binop(Opcode::And, InstFlags::NONE, in_rng, bit_set);
            let cond_u64 = fb.cast(Opcode::ZExt, cond, TypeId::I64);
            let acc_next = fb.add(acc_phi, cond_u64);
            let i_next = fb.add(i_phi, one);
            fb.add_phi_incoming(i_phi_id, body, i_next);
            fb.add_phi_incoming(acc_phi_id, body, acc_next);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc_phi]);
            fb.finish();
        }
        let driver = mb.declare_function("driver", vec![TypeId::I64], vec![TypeId::I64], CallingConv::C);
        {
            let mut fb = mb.build_function(driver);
            let n = fb.param(0);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let p = fb.addr_of_data(data_id);
            let res = fb.call(fid, &[p, n], TypeId::I64, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }

        let module = mb.finish();
        wz_ir::verify_module(&module).expect("input bitset loop must verify");

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        for &n in &[0i64, 1, 15, 16, 63, 64, 65, 255, 256, 300] {
            let after = diff_check_pass(
                &module,
                &ByteReductionsPass,
                driver,
                &[InterpValue::i64(n)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            wz_ir::verify_module(&after).unwrap();
            let kfn = after.defined_func(fid).unwrap();
            assert!(
                has_vec_udot(kfn),
                "prelowered bitset delimiter loop must vectorize to NEON VecUDot"
            );
        }
    }
}
