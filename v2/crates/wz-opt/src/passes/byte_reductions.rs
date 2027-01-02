//! Bounded-chunk 4×16B (`64B`/iter) byte-predicate, boolean OR/AND, and byte-`popcnt`
//! reduction loop vectorizer (`06-wz-opt.md` §5.3).
#[path = "byte_reductions_bool.rs"]
mod bool_red;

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
                || bool_red::analyze_bool_byte_reduction_loop(func, cfg_info, lp, cold_tiers, cfg).is_some()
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
        if func.blocks.is_empty() || !has_byte_reduction_candidate(func) {
            return Ok(PreservedAnalyses::ALL);
        }
        let is_v3 = func.name.ends_with(".__wz_v3");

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
                    if !is_v3 && let Some(plan) = analyze_byte_reduction_loop(func, cfg_info, lp, cold_tiers, cfg) {
                        found = Some(ReductionPlan::Byte(plan));
                        break;
                    }
                    if let Some(plan) = bool_red::analyze_bool_byte_reduction_loop(func, cfg_info, lp, cold_tiers, cfg) {
                        found = Some(ReductionPlan::Bool(plan));
                        break;
                    }
                    if !is_v3 && let Some(plan) = analyze_word_popcnt_loop(func, lp, cold_tiers, cfg) {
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
                ReductionPlan::Bool(p) => {
                    claimed.insert(p.hdr);
                    let (cfg_info, dom) = analyses.take_cfg_and_dom();
                    bool_red::emit_bool_byte_reduction_vectorized(func, cfg_info.as_ref().unwrap(), dom.as_ref().unwrap(), &p);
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
    /// Two-slice byte sum-of-absolute-differences (`acc += |a[i] - b[i]|`),
    /// lowered to `uabd`/`sabd` + `udot` on AArch64 NEON and `psubusb`/`psadbw` on x86-64.
    ByteSad { signed: bool },
}

impl ReductionKind {
    /// Maximum safe inner-chunk iterations:
    /// - `Predicate` / `Popcnt` accumulate into `V128(I8)` lanes (`floor(255 / Delta_max)`).
    /// - `ByteSum` / `ByteSad` accumulate into 4×`V128(I32)` via `VecUDot`; `262_143 * 64 * 255 = 4_278_173_760 <= u32::MAX`
    ///   guarantees zero `u32` overflow even across the final horizontal `VecReduceAdd`.
    #[inline]
    const fn k_max(&self) -> u64 {
        match self {
            Self::Predicate(_) => 255,
            Self::Popcnt => 31,
            Self::ByteSum | Self::ByteSad { .. } => 262_143,
        }
    }

    #[inline]
    const fn is_byte_sum(&self) -> bool {
        matches!(self, Self::ByteSum | Self::ByteSad { .. })
    }
}

enum ReductionPlan {
    Byte(ByteReductionPlan),
    Bool(bool_red::BoolByteReductionPlan),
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
    ptr_base2: Option<(ValueId, i64, AddrIndexExt)>,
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

    // Inspect all instructions in the loop: require pure ops + 1 (or 2 for ByteSad) non-volatile I8 loads.
    let mut load_ids: Vec<InstId> = Vec::new();
    let mut orig_insts: u32 = 0;
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            orig_insts = orig_insts.saturating_add(1);
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Load {
                if bb != body_bb
                    || inst.flags.contains(InstFlags::VOLATILE)
                    || load_ids.len() >= 2
                    || func.value_type(inst.result) != Some(TypeId::I8)
                {
                    return None;
                }
                load_ids.push(iid);
            } else if classify_inst_effect(func, &inst, None) != EffectKind::Pure {
                return None;
            }
        }
    }

    let load_inst_id = *load_ids.first()?;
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

    let (second_byte, ptr_base2) = if load_ids.len() == 2 {
        // Two-slice SAD requires integer-index IV and non-diamond shape.
        if !matches!(iv_kind, ReductionIvKind::IntIndex { .. })
            || !matches!(shape, LoopShape::SingleBlock | LoopShape::TwoBlock { .. })
        {
            return None;
        }
        let l2 = func.insts[load_ids[1].index()];
        let l2_ops = func.inst_raw_operands(&l2);
        if l2_ops.len() < 2 {
            return None;
        }
        let (pb2, off2, ext2) =
            match_byte_addr(func, ValueId::new(l2_ops[0]), iv_phi, &loop_blocks)?;
        (Some(l2.result), Some((pb2, off2, ext2)))
    } else {
        (None, None)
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
    let kind = if let Some(loaded_byte2) = second_byte {
        let signed = match_byte_sad_kind(func, acc_next, acc_phi, loaded_byte, loaded_byte2, body_bb)?;
        ReductionKind::ByteSad { signed }
    } else {
        match shape {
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
                let pred = match_diamond_pred(
                    func,
                    body,
                    loaded_byte,
                    &loop_blocks,
                    hdr,
                    inc_bb,
                    inc_on_inc_bb,
                )?;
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
        ptr_base2,
        addr_ext,
        kind,
    })
}

/// Matches `acc_next = Add(acc_phi, abs_diff(b0, b1))` returning `Some(signed)`:
/// - Unsigned (`false`): `ZExt(Select(ICmp(Ugt|Uge|Ult|Ule, b0, b1), Sub(b0, b1), Sub(b1, b0)))`
///   or `ZExt(abs(Sub(ZExt(b0), ZExt(b1))))`
/// - Signed (`true`): `ZExt(abs(Sub(SExt(b0), SExt(b1))))` or `Select(ICmp(Sgt|Sge, b0, b1), ...)`
fn match_byte_sad_kind(
    func: &Function,
    acc_next: ValueId,
    acc_phi: ValueId,
    b0: ValueId,
    b1: ValueId,
    body_bb: BlockId,
) -> Option<bool> {
    let id = defining_inst_id(func, acc_next)?;
    if func.inst_links[id.index()].block != body_bb {
        return None;
    }
    let inst = func.insts[id.index()];
    if inst.op != Opcode::Add {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let mut delta = if a == acc_phi {
        b
    } else if b == acc_phi {
        a
    } else {
        return None;
    };
    // Unwrap widening ZExt/SExt on the non-negative absolute difference.
    for _ in 0..3 {
        let did = defining_inst_id(func, delta)?;
        let dinst = func.insts[did.index()];
        if matches!(dinst.op, Opcode::ZExt | Opcode::SExt) {
            delta = ValueId::new(*func.inst_raw_operands(&dinst).first()?);
        } else {
            break;
        }
    }
    let did = defining_inst_id(func, delta)?;
    if func.inst_links[did.index()].block != body_bb {
        return None;
    }
    let dinst = func.insts[did.index()];
    if dinst.op != Opcode::Select {
        return None;
    }
    let sops = func.inst_raw_operands(&dinst);
    if sops.len() < 3 {
        return None;
    }
    let (cond, tv, fv) = (ValueId::new(sops[0]), ValueId::new(sops[1]), ValueId::new(sops[2]));
    let cid = defining_inst_id(func, cond)?;
    let cinst = func.insts[cid.index()];
    if cinst.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cinst.aux)?;
    let cops = func.inst_raw_operands(&cinst);
    if cops.len() < 2 {
        return None;
    }
    let (ca, cb) = (ValueId::new(cops[0]), ValueId::new(cops[1]));

    // Helper: unwraps `ZExt(b)` -> `(b, false)`, `SExt(b)` -> `(b, true)`, or direct `b: I8`.
    let unwrap_byte = |v: ValueId| -> Option<(ValueId, Option<bool>)> {
        if v == b0 || v == b1 {
            return Some((v, None));
        }
        let vid = defining_inst_id(func, v)?;
        let vi = func.insts[vid.index()];
        if matches!(vi.op, Opcode::ZExt | Opcode::SExt) {
            let inner = ValueId::new(*func.inst_raw_operands(&vi).first()?);
            if inner == b0 || inner == b1 {
                return Some((inner, Some(vi.op == Opcode::SExt)));
            }
        }
        None
    };

    // Pattern A: `Select(ICmp(pred, x, y), Sub(x, y), Sub(y, x))`
    let as_sub = |v: ValueId| -> Option<(ValueId, ValueId)> {
        let sid = defining_inst_id(func, v)?;
        let si = func.insts[sid.index()];
        if si.op == Opcode::Sub {
            let so = func.inst_raw_operands(&si);
            if so.len() >= 2 {
                return Some((ValueId::new(so[0]), ValueId::new(so[1])));
            }
        }
        None
    };
    if let (Some((t0, t1)), Some((f0, f1))) = (as_sub(tv), as_sub(fv))
        && t0 == f1
        && t1 == f0
        && let (Some((ub0, s0)), Some((ub1, s1))) = (unwrap_byte(t0), unwrap_byte(t1))
        && ((ub0 == b0 && ub1 == b1) || (ub0 == b1 && ub1 == b0))
        && s0 == s1
    {
        if ca == t0 && cb == t1 {
            return match (pred, s0) {
                (ICmpPred::Ugt | ICmpPred::Uge, None | Some(false)) => Some(false),
                (ICmpPred::Sgt | ICmpPred::Sge, Some(false)) => Some(false),
                (ICmpPred::Sgt | ICmpPred::Sge, None | Some(true)) => Some(true),
                _ => None,
            };
        }
        if ca == t1 && cb == t0 {
            return match (pred, s0) {
                (ICmpPred::Ult | ICmpPred::Ule, None | Some(false)) => Some(false),
                (ICmpPred::Slt | ICmpPred::Sle, Some(false)) => Some(false),
                (ICmpPred::Slt | ICmpPred::Sle, None | Some(true)) => Some(true),
                _ => None,
            };
        }
    }

    // Pattern B: `diff = Sub(ext(b0), ext(b1)); Select(ICmp(Slt|Sle, diff, 0), Neg(diff), diff)` (or swapped)
    let is_zero = |v: ValueId| const_int_of(func, v).is_some_and(|(c, _)| c == 0);
    let is_neg_of = |v: ValueId, x: ValueId| -> bool {
        defining_inst_id(func, v).is_some_and(|nid| {
            let ni = func.insts[nid.index()];
            if ni.op == Opcode::Neg {
                return func.inst_raw_operands(&ni).first().copied() == Some(x.raw());
            }
            if ni.op == Opcode::Sub {
                let no = func.inst_raw_operands(&ni);
                return no.len() >= 2 && is_zero(ValueId::new(no[0])) && ValueId::new(no[1]) == x;
            }
            false
        })
    };
    let diff_v = if is_neg_of(tv, fv)
        && ((ca == fv && is_zero(cb) && matches!(pred, ICmpPred::Slt | ICmpPred::Sle))
            || (is_zero(ca) && cb == fv && matches!(pred, ICmpPred::Sgt | ICmpPred::Sge)))
    {
        Some(fv)
    } else if is_neg_of(fv, tv)
        && ((ca == tv && is_zero(cb) && matches!(pred, ICmpPred::Sgt | ICmpPred::Sge))
            || (is_zero(ca) && cb == tv && matches!(pred, ICmpPred::Slt | ICmpPred::Sle)))
    {
        Some(tv)
    } else {
        None
    };
    if let Some(dv) = diff_v
        && let Some((x, y)) = as_sub(dv)
        && let (Some((ub0, Some(s0))), Some((ub1, Some(s1)))) = (unwrap_byte(x), unwrap_byte(y))
        && s0 == s1
        && ((ub0 == b0 && ub1 == b1) || (ub0 == b1 && ub1 == b0))
    {
        return Some(s0);
    }

    None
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
    let arch = cfg.target.target.arch;
    let use_sad = arch == Arch::X86_64;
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
    if use_sad && matches!(plan.kind, ReductionKind::ByteSum) && plan.acc_ty != TypeId::I128 {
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
    let base_ptr2 = plan.ptr_base2.map(|(pb2, off2, ext2)| {
        let bp2 = if off2 == 0 {
            pb2
        } else {
            let c = em.const_int(TypeId::I64, off2 as i128 as u128);
            em.ptr_offset(pb2, c)
        };
        (bp2, ext2)
    });
    let sign_flip_vec = matches!(plan.kind, ReductionKind::ByteSad { signed: true })
        .then(|| em.const_vec_splat_u8_ty(0x80, vec_i8_ty));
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

    let (d0, d1, d2, d3) = if let (ReductionKind::ByteSad { signed }, Some((bp2, ext2))) =
        (&plan.kind, base_ptr2)
    {
        let idx_ptr2 = extend_idx(&mut em, in_idx, ext2);
        let q0 = em.ptr_offset(bp2, idx_ptr2);
        let q1 = em.ptr_offset(q0, off16);
        let q2 = em.ptr_offset(q0, off32);
        let q3 = em.ptr_offset(q0, off48);
        let w0 = em.load(q0, vec_i8_ty, 1);
        let w1 = em.load(q1, vec_i8_ty, 1);
        let w2 = em.load(q2, vec_i8_ty, 1);
        let w3 = em.load(q3, vec_i8_ty, 1);
        (
            emit_byte_abs_diff(&mut em, v0, w0, *signed, sign_flip_vec, arch),
            emit_byte_abs_diff(&mut em, v1, w1, *signed, sign_flip_vec, arch),
            emit_byte_abs_diff(&mut em, v2, w2, *signed, sign_flip_vec, arch),
            emit_byte_abs_diff(&mut em, v3, w3, *signed, sign_flip_vec, arch),
        )
    } else {
        (v0, v1, v2, v3)
    };

    let (acc0_next, acc1_next, acc2_next, acc3_next) = if plan.kind.is_byte_sum() {
        if use_sad {
            (
                em.vec_sad_zero(Some(acc0), d0, vec_i64_ty),
                em.vec_sad_zero(Some(acc1), d1, vec_i64_ty),
                em.vec_sad_zero(Some(acc2), d2, vec_i64_ty),
                em.vec_sad_zero(Some(acc3), d3, vec_i64_ty),
            )
        } else {
            (
                em.vec_udot(Some(acc0), d0, env.ones_vec),
                em.vec_udot(Some(acc1), d1, env.ones_vec),
                em.vec_udot(Some(acc2), d2, env.ones_vec),
                em.vec_udot(Some(acc3), d3, env.ones_vec),
            )
        }
    } else {
        (
            emit_lane_accum(&mut em, acc0, d0, &plan.kind, &env),
            emit_lane_accum(&mut em, acc1, d1, &plan.kind, &env),
            emit_lane_accum(&mut em, acc2, d2, &plan.kind, &env),
            emit_lane_accum(&mut em, acc3, d3, &plan.kind, &env),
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
    let d16 = if let (ReductionKind::ByteSad { signed }, Some((bp2, ext2))) =
        (&plan.kind, base_ptr2)
    {
        let idx16_ptr2 = extend_idx(&mut em, l16_idx, ext2);
        let q16 = em.ptr_offset(bp2, idx16_ptr2);
        let w16 = em.load(q16, vec_i8_ty, 1);
        emit_byte_abs_diff(&mut em, v16, w16, *signed, sign_flip_vec, arch)
    } else {
        v16
    };
    let l16_vec_next = if plan.kind.is_byte_sum() {
        if use_sad {
            em.vec_sad_zero(Some(l16_vec), d16, vec_i64_ty)
        } else {
            em.vec_udot(Some(l16_vec), d16, env.ones_vec)
        }
    } else {
        emit_lane_accum(&mut em, l16_vec, d16, &plan.kind, &env)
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
        ReductionKind::ByteSum | ReductionKind::ByteSad { .. } => {
            unreachable!("ByteSum/ByteSad accumulates directly via VecUDot/VecSadZero")
        }
    }
}

/// Emits per-byte absolute difference `|va - vb|` (unsigned `u8` or signed `i8`):
/// - Unsigned (`signed == false`): `Or(VecSubSatU(va, vb), VecSubSatU(vb, va))` -> NEON `uabd.16b` / x86 `psubusb + por`.
/// - Signed (`signed == true`):
///   - AArch64: `Sub(Smax(va, vb), Smin(va, vb))` -> NEON `sabd.16b`.
///   - x86-64: `uabd(va ^ 0x80, vb ^ 0x80)` -> 100% SSE2/AVX2 legal without `pminsb`/`pmaxsb`.
fn emit_byte_abs_diff(
    em: &mut BlockEmitter<'_>,
    va: ValueId,
    vb: ValueId,
    signed: bool,
    sign_flip_vec: Option<ValueId>,
    arch: Arch,
) -> ValueId {
    if !signed {
        let d1 = em.binop(Opcode::VecSubSatU, InstFlags::NONE, va, vb);
        let d2 = em.binop(Opcode::VecSubSatU, InstFlags::NONE, vb, va);
        return em.binop(Opcode::Or, InstFlags::NONE, d1, d2);
    }
    if arch == Arch::AArch64 {
        let vty = em.func.value_type(va).unwrap_or(TypeId::V128_I8);
        let gt = em.icmp(ICmpPred::Sgt, va, vb, vty);
        let smax = em.vec_select(gt, va, vb);
        let lt = em.icmp(ICmpPred::Slt, va, vb, vty);
        let smin = em.vec_select(lt, va, vb);
        em.binop(Opcode::Sub, InstFlags::NONE, smax, smin)
    } else {
        let flip = sign_flip_vec.expect("sign_flip_vec for signed ByteSad");
        let xa = em.binop(Opcode::Xor, InstFlags::NONE, va, flip);
        let xb = em.binop(Opcode::Xor, InstFlags::NONE, vb, flip);
        let d1 = em.binop(Opcode::VecSubSatU, InstFlags::NONE, xa, xb);
        let d2 = em.binop(Opcode::VecSubSatU, InstFlags::NONE, xb, xa);
        em.binop(Opcode::Or, InstFlags::NONE, d1, d2)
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

    fn vec_select(&mut self, mask: ValueId, t: ValueId, f: ValueId) -> ValueId {
        let ty = self.func.value_type(t).unwrap();
        self.emit_val(
            Opcode::VecSelect,
            InstFlags::NONE,
            ty,
            ValueFlags::NONE,
            &[mask.raw(), t.raw(), f.raw()],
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
#[path = "byte_reductions_ext.rs"]
mod byte_reductions_ext;
