//! Min-plus / max-plus `PrefixScan` loop vectorizer (`06-wz-opt.md` §5.1).
//!
//! Recognizes single-block (and canonical two-block) counted inner loops over contiguous
//! row buffers `dp[start..end]` computing a recurrence of the form:
//! `dp[j] = min(A[j], dp[j - 1] + c_left)` (or `max`, signed or unsigned),
//! where `A[j]` is a pure lane-independent expression tree over loop-invariant scalars,
//! `dp_old[j]`, and `NoAlias` contiguous row loads (e.g., `prev[j - 1]`).
//!
//! Vectorizes in chunks of `W` lanes (`V128` or `V256` based on `cfg.target.native_vec_bytes`)
//! using `log2(W)` Hillis-Steele intra-vector prefix-scan steps (`VecShuffle` +
//! `VecAddSatS`/`VecAddSatU` + `ICmp` + `VecSelect`), inter-vector `carry + Ramp`
//! propagation, `VecExtractLane(W - 1)`, and an exact scalar remainder loop with zero
//! speculative out-of-bounds memory accesses.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, LaneType, Module, Opcode,
    ShuffleMask, TypeId, ValueFlags, ValueId, VecWidth,
};

use wz_target::Arch;
use crate::analysis::{
    AliasResult, CfgInfo, ColdTierMap, DomTree, EffectKind, EscapeKind, LoopInfo, alias,
    classify_inst_effect, compute_escape_map,
};
use crate::passes::util::{
    const_int_of, mask_bits, operand_pool_span, replace_terminator_target, replace_use_in_inst,
    sign_extend_bits,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
    allow_loop_expansion,
};

fn has_select_icmp_candidate(func: &Function) -> bool {
    func.blocks.len() >= 2
        && (0..func.blocks.len()).any(|bi| {
            func.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = func.insts[iid.index()];
                if inst.op != Opcode::Select {
                    return false;
                }
                let ops = func.inst_raw_operands(&inst);
                if ops.len() < 3 {
                    return false;
                }
                let cond = ValueId::new(ops[0]);
                let Some(meta) = func.value_meta(cond) else {
                    return false;
                };
                !meta.flags.contains(ValueFlags::IS_PARAM)
                    && func
                        .insts
                        .get(meta.def as usize)
                        .is_some_and(|c| c.op == Opcode::ICmp)
            })
        })
}

fn has_prefix_scan_candidate_loop(func: &Function, loops: &[LoopInfo]) -> bool {
    loops.iter().any(|lp| {
        if !lp.children.is_empty() {
            return false;
        }
        let mut has_sel = false;
        let mut has_load_or_add = false;
        for &bb in &lp.blocks {
            for iid in func.block_insts(bb) {
                match func.insts[iid.index()].op {
                    Opcode::Select => has_sel = true,
                    Opcode::Load | Opcode::Add => has_load_or_add = true,
                    _ => {}
                }
                if has_sel && has_load_or_add {
                    return true;
                }
            }
        }
        false
    })
}

/// Returns `true` if `func` contains at least one loop matching `PrefixScanPass`.
pub(crate) fn can_vectorize_prefix_scan(
    func: &Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if !has_select_icmp_candidate(func) || func.aux_shuffles.len() + 32 >= u16::MAX as usize {
        return false;
    }
    if !has_prefix_scan_candidate_loop(func, &analyses.loop_forest(func).loops) {
        return false;
    }
    let cfg_info = analyses.cfg(func).clone();
    let loops = analyses.loop_forest(func).clone();
    let cold_tiers = analyses.cold_tiers(func, module).clone();
    let escapes = compute_escape_map(func, None);
    loops.loops.iter().rev().any(|lp| {
        lp.children.is_empty()
            && (analyze_prefix_scan_loop(func, &cfg_info, lp, &cold_tiers, &escapes, cfg).is_some()
                || analyze_byte_min_plus_sum_loop(func, lp, &cold_tiers, cfg).is_some()
                || analyze_guarded_dp_prefix_scan(func, &cfg_info, lp, &cold_tiers, cfg).is_some())
    })
}

/// Min-plus / max-plus `PrefixScan` loop vectorizer (`06-wz-opt.md` §5.1).
pub struct PrefixScanPass;

impl FunctionPass for PrefixScanPass {
    fn name(&self) -> &'static str {
        "prefix-scan"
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
            || func.name.ends_with(".__wz_v2")
            || !has_select_icmp_candidate(func)
        {
            return Ok(PreservedAnalyses::ALL);
        }
        if !has_prefix_scan_candidate_loop(func, &analyses.loop_forest(func).loops) {
            return Ok(PreservedAnalyses::ALL);
        }

        let orig_blocks = func.blocks.len();
        let mut changed = false;
        let mut claimed_headers: FxHashSet<BlockId> = FxHashSet::default();

        for _ in 0..orig_blocks {
            if func.aux_shuffles.len() + 32 >= u16::MAX as usize {
                break;
            }
            if !has_prefix_scan_candidate_loop(func, &analyses.loop_forest(func).loops) {
                break;
            }
            let cfg_info = analyses.cfg(func).clone();
            let dom = analyses.dom_tree(func).clone();
            let loops = analyses.loop_forest(func).clone();
            let cold_tiers = analyses.cold_tiers(func, module).clone();
            let escapes = compute_escape_map(func, None);

            let mut next_plan: Option<PrefixPlan> = None;
            for lp in loops.loops.iter().rev() {
                if !lp.children.is_empty()
                    || lp.header.index() >= orig_blocks
                    || claimed_headers.contains(&lp.header)
                {
                    continue;
                }
                if let Some(plan) =
                    analyze_prefix_scan_loop(func, &cfg_info, lp, &cold_tiers, &escapes, cfg)
                {
                    next_plan = Some(PrefixPlan::Row(plan));
                    break;
                }
                if let Some(plan) =
                    analyze_byte_min_plus_sum_loop(func, lp, &cold_tiers, cfg)
                {
                    next_plan = Some(PrefixPlan::ByteMinPlusSum(plan));
                    break;
                }
                if let Some(plan) =
                    analyze_guarded_dp_prefix_scan(func, &cfg_info, lp, &cold_tiers, cfg)
                {
                    next_plan = Some(PrefixPlan::GuardedDp(plan));
                    break;
                }
            }

            let Some(plan) = next_plan else {
                break;
            };
            match plan {
                PrefixPlan::Row(p) => {
                    claimed_headers.insert(p.hdr);
                    emit_prefix_scan_vectorized(func, &cfg_info, &dom, &p);
                }
                PrefixPlan::ByteMinPlusSum(p) => {
                    claimed_headers.insert(p.hdr);
                    emit_byte_min_plus_sum_vectorized(func, &p, cfg);
                }
                PrefixPlan::GuardedDp(p) => {
                    claimed_headers.insert(p.hdr);
                    emit_guarded_dp_prefix_scan(func, &p, cfg);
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
enum MinMaxKind {
    SMin,
    SMax,
    UMin,
    UMax,
}

impl MinMaxKind {
    #[inline]
    const fn is_signed(self) -> bool {
        matches!(self, Self::SMin | Self::SMax)
    }

    #[inline]
    const fn cmp_pred(self) -> ICmpPred {
        match self {
            Self::SMin => ICmpPred::Slt,
            Self::SMax => ICmpPred::Sgt,
            Self::UMin => ICmpPred::Ult,
            Self::UMax => ICmpPred::Ugt,
        }
    }

    #[inline]
    const fn sat_add_op(self) -> Opcode {
        if self.is_signed() {
            Opcode::VecAddSatS
        } else {
            Opcode::VecAddSatU
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AddrIndexExt {
    None,
    ZExt64,
    SExt64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum LoopShape {
    /// Single-block do-while loop: `hdr` computes body & loops back to `hdr` or exits to `exit_bb`.
    SingleBlock,
    /// Two-block while loop: `hdr` checks `iv < end`, branches to `body` or `exit_bb`; `body -> hdr`.
    TwoBlock { body: BlockId },
}

#[derive(Copy, Clone, Debug)]
enum CarrySource {
    /// SSA loop-carried `Phi` in `header`.
    HeaderPhi {
        phi_id: InstId,
        init_val: ValueId,
    },
    /// Contiguous memory load of `dp[j - 1]`.
    PrevElemLoad { align: u32 },
}

#[derive(Clone, Debug)]
enum VecExpr {
    /// Compile-time integer constant broadcast to all lanes.
    ConstSplat(u128),
    /// Loop-invariant scalar value of `elem_ty` broadcast to all lanes.
    Splat(ValueId),
    /// Contiguous load of `W` elements at `base + (j * elem_bytes + const_byte_off)`.
    Load {
        base: ValueId,
        const_byte_off: i64,
        ext: AddrIndexExt,
        align: u32,
    },
    /// Lane-wise unary integer op (`Neg` / `Not`).
    Unary { op: Opcode, x: Box<VecExpr> },
    /// Lane-wise binary integer op (`Add`, `Sub`, `Mul`, `And`, `Or`, `Xor`, `VecAddSatS`, `VecAddSatU`).
    Binary {
        op: Opcode,
        lhs: Box<VecExpr>,
        rhs: Box<VecExpr>,
    },
    /// Lane-wise conditional select over a lane-wise integer comparison.
    CmpSelect {
        pred: ICmpPred,
        cmp_lhs: Box<VecExpr>,
        cmp_rhs: Box<VecExpr>,
        true_val: Box<VecExpr>,
        false_val: Box<VecExpr>,
    },
}

enum PrefixPlan {
    Row(PrefixScanPlan),
    ByteMinPlusSum(ByteMinPlusSumPlan),
    GuardedDp(GuardedDpPlan),
}

struct ByteMinPlusSumPlan {
    ph: BlockId,
    hdr: BlockId,
    ptr_phi_id: InstId,
    ptr_start: ValueId,
    ptr_end: ValueId,
    const_byte_off: i64,
    dist_phi_id: InstId,
    dist_ty: TypeId,
    dist_init: ValueId,
    c_left: u8,
    sum_phi_id: InstId,
    sum_ty: TypeId,
    sum_init: ValueId,
}

struct PrefixScanPlan {
    shape: LoopShape,
    ph: BlockId,
    hdr: BlockId,
    exit_bb: BlockId,
    iv_phi_id: InstId,
    iv_ty: TypeId,
    iv_start: ValueId,
    end_val: ValueId,
    iv_next: ValueId,
    iv_signed: bool,
    elem_ty: TypeId,
    elem_bytes: u32,
    vec_ty: TypeId,
    lanes: u8,
    kind: MinMaxKind,
    c_left_bits: u128,
    use_pad_sentinel: bool,
    dp_base: ValueId,
    dp_const_byte_off: i64,
    dp_ext: AddrIndexExt,
    store_align: u32,
    dp_val: ValueId,
    carry_src: CarrySource,
    a_expr: VecExpr,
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

fn analyze_prefix_scan_loop(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    escapes: &[EscapeKind],
    cfg: &OptPipelineConfig,
) -> Option<PrefixScanPlan> {
    if lp.latches.len() != 1 || lp.exiting_blocks.len() != 1 || lp.exit_blocks.len() != 1 {
        return None;
    }
    let ph = lp.preheader?;
    let hdr = lp.header;
    let latch = lp.latches[0];
    let exit_bb = lp.exit_blocks[0];
    if !preheader_jumps_to(func, ph, hdr) {
        return None;
    }

    let (shape, body_bb) = if lp.blocks.len() == 1 && latch == hdr && lp.exiting_blocks[0] == hdr {
        (LoopShape::SingleBlock, hdr)
    } else if lp.blocks.len() == 2
        && latch != hdr
        && lp.exiting_blocks[0] == hdr
        && block_jumps_to(func, latch, hdr)
    {
        (LoopShape::TwoBlock { body: latch }, latch)
    } else {
        return None;
    };

    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();

    // Parse header terminator condition and induction variable.
    let (iv_phi_id, iv_phi, iv_ty, iv_start, iv_next, end_val, iv_signed) =
        match_counted_iv(func, shape, ph, hdr, latch, exit_bb, &loop_blocks)?;

    // Check every instruction in the loop for side effects and locate the single Store.
    let mut store_inst_id: Option<InstId> = None;
    let mut store_pos: usize = 0;
    let mut body_inst_pos: FxHashMap<InstId, usize> = FxHashMap::default();
    let mut total_insts: u32 = 0;

    for &bb in &lp.blocks {
        for (pos, iid) in func.block_insts(bb).enumerate() {
            total_insts = total_insts.saturating_add(1);
            if bb == body_bb {
                body_inst_pos.insert(iid, pos);
            }
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::Store => {
                    if bb != body_bb
                        || inst.flags.contains(InstFlags::VOLATILE)
                        || store_inst_id.is_some()
                    {
                        return None;
                    }
                    store_inst_id = Some(iid);
                    store_pos = pos;
                }
                Opcode::Load => {
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        return None;
                    }
                }
                _ => {
                    if classify_inst_effect(func, &inst, None) != EffectKind::Pure {
                        return None;
                    }
                }
            }
        }
    }

    let store_id = store_inst_id?;
    let store_inst = func.insts[store_id.index()];
    let store_ops = func.inst_raw_operands(&store_inst);
    if store_ops.len() < 3 {
        return None;
    }
    let dp_ptr = ValueId::new(store_ops[0]);
    let dp_val = ValueId::new(store_ops[1]);
    let store_align = store_ops[2];

    let elem_ty = func.value_type(dp_val)?;
    let (lane_ty, elem_bytes, elem_bits) = match elem_ty {
        TypeId::I16 => (LaneType::I16, 2u32, 16u8),
        TypeId::I32 => (LaneType::I32, 4u32, 32u8),
        TypeId::I64 => (LaneType::I64, 8u32, 64u8),
        _ => return None,
    };

    let (dp_base, dp_const_byte_off, dp_ext) =
        match_affine_addr(func, dp_ptr, iv_phi, elem_bytes, &loop_blocks)?;

    // Choose native vector type & lane count.
    let vec_width = if cfg.target.native_vec_bytes >= 32 {
        VecWidth::V256
    } else {
        VecWidth::V128
    };
    let vec_ty = TypeId::vec(vec_width, lane_ty);
    let lanes = (vec_width.bytes() / elem_bytes) as u8;
    if lanes < 2 || !lanes.is_power_of_two() {
        return None;
    }

    // Check centralized SizeBudget gate (`06-wz-opt.md` §4.3).
    let tier = cold_tiers.tier(hdr);
    let orig_est_bytes = total_insts.saturating_mul(cfg.target.avg_inst_bytes);
    let scan_steps = lanes.trailing_zeros();
    let new_est_bytes = orig_est_bytes.saturating_add(
        (total_insts + 18 + scan_steps * 4).saturating_mul(cfg.target.avg_inst_bytes),
    );
    if !allow_loop_expansion(cfg.level, tier, orig_est_bytes, new_est_bytes) {
        return None;
    }

    // Match `dp_val = min/max(A[j], carry + c_left)`.
    let dp_def_id = defining_inst_id(func, dp_val)?;
    if func.inst_links[dp_def_id.index()].block != body_bb {
        return None;
    }
    let (kind, mm_lhs, mm_rhs) = match_min_max_vals(func, dp_def_id)?;

    // Inspect header phis: allow only `iv_phi` and at most one `carry_phi`.
    let header_phis: Vec<InstId> = func
        .block_insts(hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    let mut header_carry_phi: Option<(InstId, ValueId, ValueId)> = None;
    for &pid in &header_phis {
        if pid == iv_phi_id {
            continue;
        }
        if header_carry_phi.is_some() {
            return None;
        }
        let pinst = func.insts[pid.index()];
        let incs = func.phi_incomings(&pinst);
        if incs.len() != 2 || func.value_type(pinst.result) != Some(elem_ty) {
            return None;
        }
        let mut init_v = None;
        let mut latch_v = None;
        for (pred, v) in incs {
            if pred == ph {
                init_v = Some(v);
            } else if pred == latch {
                latch_v = Some(v);
            } else {
                return None;
            }
        }
        if latch_v != Some(dp_val) {
            return None;
        }
        header_carry_phi = Some((pid, pinst.result, init_v?));
    }

    let carry_try = |cand_carry: ValueId, cand_a: ValueId| -> Option<(CarrySource, u128, bool, ValueId)> {
        let (src_val, c_bits, is_sat) =
            match_recurrence_add(func, cand_carry, kind, elem_ty, &loop_blocks)?;
        let carry_src = if let Some((pid, pval, init_v)) = header_carry_phi
            && src_val == pval
        {
            CarrySource::HeaderPhi {
                phi_id: pid,
                init_val: init_v,
            }
        } else if header_carry_phi.is_none()
            && let Some(align) = match_prev_dp_load(
                func,
                src_val,
                body_bb,
                dp_base,
                dp_const_byte_off,
                dp_ext,
                elem_bytes,
                iv_phi,
                &loop_blocks,
                &body_inst_pos,
                store_pos,
            )
        {
            CarrySource::PrevElemLoad { align }
        } else {
            return None;
        };
        Some((carry_src, c_bits, is_sat, cand_a))
    };

    let (carry_src, c_left_bits, is_sat_add, a_val) = carry_try(mm_rhs, mm_lhs)
        .or_else(|| carry_try(mm_lhs, mm_rhs))?;

    // Soundness check on `W * c_left` and sentinel strategy.
    let use_pad_sentinel =
        check_step_overflow_and_sentinel(kind, c_left_bits, elem_bits, lanes, is_sat_add)?;

    // Build lane-independent `VecExpr` for `a_val` and verify `NoAlias` for every load.
    let forbidden_carry_phi = header_carry_phi.map(|(_, pval, _)| pval);
    let build_ctx = ExprBuildCtx {
        func,
        escapes,
        body_bb,
        loop_blocks: &loop_blocks,
        body_inst_pos: &body_inst_pos,
        store_pos,
        iv_phi,
        dp_base,
        dp_const_byte_off,
        elem_ty,
        elem_bytes,
        forbidden_carry_phi,
        dp_val,
    };
    let a_expr = build_ctx.build(a_val, 0)?;

    // Verify all external uses of loop-defined values are supported.
    let allowed_external: FxHashSet<ValueId> = match shape {
        LoopShape::SingleBlock => {
            let mut set = FxHashSet::default();
            set.insert(dp_val);
            set.insert(iv_next);
            set
        }
        LoopShape::TwoBlock { .. } => {
            let mut set = FxHashSet::default();
            set.insert(iv_phi);
            if let Some((_, pval, _)) = header_carry_phi {
                set.insert(pval);
            }
            set
        }
    };
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        if loop_blocks.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            for u in crate::passes::util::inst_value_uses(func, &inst) {
                if !is_loop_invariant(func, u, &loop_blocks) && !allowed_external.contains(&u) {
                    return None;
                }
            }
        }
    }

    // For SingleBlock loops with external uses, `wire_single_block_exit_direct` is only used when
    // `cfg_info.preds(exit_bb) == [hdr]`; otherwise `wire_single_block_exit_via_merge` only rewrites
    // `Phi` incomings from `hdr` inside `exit_bb` itself.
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
                        (v == dp_val || v == iv_next) && (bb != exit_bb || pred != hdr)
                    });
                    if bad_phi {
                        return None;
                    }
                } else if crate::passes::util::inst_value_uses(func, &inst)
                    .iter()
                    .any(|u| *u == dp_val || *u == iv_next)
                {
                    return None;
                }
            }
        }
    }

    Some(PrefixScanPlan {
        shape,
        ph,
        hdr,
        exit_bb,
        iv_phi_id,
        iv_ty,
        iv_start,
        end_val,
        iv_next,
        iv_signed,
        elem_ty,
        elem_bytes,
        vec_ty,
        lanes,
        kind,
        c_left_bits,
        use_pad_sentinel,
        dp_base,
        dp_const_byte_off,
        dp_ext,
        store_align,
        dp_val,
        carry_src,
        a_expr,
    })
}

fn check_step_overflow_and_sentinel(
    kind: MinMaxKind,
    c_left_bits: u128,
    elem_bits: u8,
    lanes: u8,
    is_sat_add: bool,
) -> Option<bool> {
    let w = i128::from(lanes);
    if kind.is_signed() {
        let smax = (1i128 << (elem_bits - 1)) - 1;
        let c_s = sign_extend_bits(c_left_bits, elem_bits);
        let prod = c_s.checked_abs()?.checked_mul(w)?;
        if prod > smax {
            return None;
        }
        match kind {
            MinMaxKind::SMin if c_s >= 0 => Some(true),
            MinMaxKind::SMax if c_s <= 0 => Some(true),
            MinMaxKind::SMin | MinMaxKind::SMax => {
                // Opposite-sign saturating add is non-associative with min/max; only allow NSW add.
                if is_sat_add {
                    None
                } else {
                    Some(false)
                }
            }
            _ => None,
        }
    } else {
        let umax = if elem_bits >= 128 {
            u128::MAX
        } else {
            (1u128 << elem_bits) - 1
        };
        let c_u = mask_bits(c_left_bits, elem_bits);
        let prod = c_u.checked_mul(u128::from(lanes))?;
        if prod > umax {
            return None;
        }
        match kind {
            MinMaxKind::UMin => Some(true),
            MinMaxKind::UMax => {
                if is_sat_add {
                    None
                } else {
                    Some(false)
                }
            }
            _ => None,
        }
    }
}

fn match_counted_iv(
    func: &Function,
    shape: LoopShape,
    ph: BlockId,
    hdr: BlockId,
    latch: BlockId,
    exit_bb: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<(InstId, ValueId, TypeId, ValueId, ValueId, ValueId, bool)> {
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
        LoopShape::TwoBlock { body } => body,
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

    // Normalize comparison to `tested_iv (<u | <s) end_val`.
    let (tested_val, end_val, iv_signed) = match pred {
        ICmpPred::Ult => (lhs, rhs, false),
        ICmpPred::Slt => (lhs, rhs, true),
        ICmpPred::Ugt => (rhs, lhs, false),
        ICmpPred::Sgt => (rhs, lhs, true),
        _ => return None,
    };
    if !is_loop_invariant(func, end_val, loop_blocks) {
        return None;
    }

    // Match header phi with step +1.
    for pid in func
        .block_insts(hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
    {
        let pinst = func.insts[pid.index()];
        let ty = func.value_type(pinst.result)?;
        if !matches!(ty, TypeId::I32 | TypeId::I64) {
            continue;
        }
        let incs = func.phi_incomings(&pinst);
        if incs.len() != 2 {
            continue;
        }
        let mut init_v = None;
        let mut next_v = None;
        for (pred_bb, v) in incs {
            if pred_bb == ph {
                init_v = Some(v);
            } else if pred_bb == latch {
                next_v = Some(v);
            }
        }
        let (Some(iv_start), Some(iv_next)) = (init_v, next_v) else {
            continue;
        };
        if !is_add_const_one(func, iv_next, pinst.result) {
            continue;
        }
        let expected_tested = match shape {
            LoopShape::SingleBlock => iv_next,
            LoopShape::TwoBlock { .. } => pinst.result,
        };
        if tested_val == expected_tested {
            return Some((pid, pinst.result, ty, iv_start, iv_next, end_val, iv_signed));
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

fn match_min_max_vals(func: &Function, sel_id: InstId) -> Option<(MinMaxKind, ValueId, ValueId)> {
    let inst = func.insts[sel_id.index()];
    if inst.op != Opcode::Select {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 3 {
        return None;
    }
    let cond = ValueId::new(ops[0]);
    let tv = ValueId::new(ops[1]);
    let fv = ValueId::new(ops[2]);
    if tv == fv {
        return None;
    }
    let cmp_id = defining_inst_id(func, cond)?;
    let cmp = func.insts[cmp_id.index()];
    if cmp.op != Opcode::ICmp {
        return None;
    }
    let pred = ICmpPred::from_u16(cmp.aux)?;
    let cops = func.inst_raw_operands(&cmp);
    if cops.len() < 2 {
        return None;
    }
    let a = ValueId::new(cops[0]);
    let b = ValueId::new(cops[1]);
    let kind = if tv == a && fv == b {
        match pred {
            ICmpPred::Slt | ICmpPred::Sle => MinMaxKind::SMin,
            ICmpPred::Sgt | ICmpPred::Sge => MinMaxKind::SMax,
            ICmpPred::Ult | ICmpPred::Ule => MinMaxKind::UMin,
            ICmpPred::Ugt | ICmpPred::Uge => MinMaxKind::UMax,
            ICmpPred::Eq | ICmpPred::Ne => return None,
        }
    } else if tv == b && fv == a {
        match pred {
            ICmpPred::Slt | ICmpPred::Sle => MinMaxKind::SMax,
            ICmpPred::Sgt | ICmpPred::Sge => MinMaxKind::SMin,
            ICmpPred::Ult | ICmpPred::Ule => MinMaxKind::UMax,
            ICmpPred::Ugt | ICmpPred::Uge => MinMaxKind::UMin,
            ICmpPred::Eq | ICmpPred::Ne => return None,
        }
    } else {
        return None;
    };
    Some((kind, a, b))
}

/// Matches either:
/// - `Add { NSW/NUW }(carry, c_left)` -> `(carry, c_left, false)`
/// - saturating scalar add `Select(ovf, sat_val, sum)` from `AddOverflow` -> `(carry, c_left, true)`
fn match_recurrence_add(
    func: &Function,
    val: ValueId,
    kind: MinMaxKind,
    elem_ty: TypeId,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<(ValueId, u128, bool)> {
    let id = defining_inst_id(func, val)?;
    if !loop_blocks.contains(&func.inst_links[id.index()].block) {
        return None;
    }
    let inst = func.insts[id.index()];
    if inst.op == Opcode::Add {
        let req = if kind.is_signed() {
            InstFlags::NSW
        } else {
            InstFlags::NUW
        };
        if !inst.flags.contains(req) {
            return None;
        }
        let ops = func.inst_raw_operands(&inst);
        if ops.len() < 2 {
            return None;
        }
        let a = ValueId::new(ops[0]);
        let b = ValueId::new(ops[1]);
        if let Some((c, _)) = const_int_of(func, b) {
            return Some((a, c, false));
        }
        if let Some((c, _)) = const_int_of(func, a) {
            return Some((b, c, false));
        }
        return None;
    }

    if inst.op == Opcode::Select
        && let Some((a, b, signed_sat)) = match_scalar_sat_add(func, id, elem_ty)
        && signed_sat == kind.is_signed()
    {
        if let Some((c, _)) = const_int_of(func, b) {
            return Some((a, c, true));
        }
        if let Some((c, _)) = const_int_of(func, a) {
            return Some((b, c, true));
        }
    }
    None
}

/// Matches scalar saturating add:
/// `pair = AddOverflow(signed?, a, b); sum = ExtractResult(pair, 0); ovf = ExtractResult(pair, 1); Select(ovf, MAX_OR_MIN, sum)`.
fn match_scalar_sat_add(
    func: &Function,
    sel_id: InstId,
    elem_ty: TypeId,
) -> Option<(ValueId, ValueId, bool)> {
    let bits = elem_ty.int_bits()?;
    let inst = func.insts[sel_id.index()];
    if inst.op != Opcode::Select {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 3 {
        return None;
    }
    let cond = ValueId::new(ops[0]);
    let sat_v = ValueId::new(ops[1]);
    let sum_v = ValueId::new(ops[2]);

    let ovf_id = defining_inst_id(func, cond)?;
    let sum_id = defining_inst_id(func, sum_v)?;
    let ovf_inst = func.insts[ovf_id.index()];
    let sum_inst = func.insts[sum_id.index()];
    if ovf_inst.op != Opcode::ExtractResult
        || ovf_inst.aux != 1
        || sum_inst.op != Opcode::ExtractResult
        || sum_inst.aux != 0
    {
        return None;
    }
    let pair_a = ValueId::new(*func.inst_raw_operands(&ovf_inst).first()?);
    let pair_b = ValueId::new(*func.inst_raw_operands(&sum_inst).first()?);
    if pair_a != pair_b {
        return None;
    }
    let pair_id = defining_inst_id(func, pair_a)?;
    let pair_inst = func.insts[pair_id.index()];
    if pair_inst.op != Opcode::AddOverflow {
        return None;
    }
    let pops = func.inst_raw_operands(&pair_inst);
    if pops.len() < 2 {
        return None;
    }
    let a = ValueId::new(pops[0]);
    let b = ValueId::new(pops[1]);
    let signed = pair_inst.flags.contains(InstFlags::SIGNED);
    let (sat_c, _) = const_int_of(func, sat_v)?;

    if !signed {
        let umax = (1u128 << bits) - 1;
        if sat_c == umax {
            return Some((a, b, false));
        }
    } else {
        let smax = (1u128 << (bits - 1)) - 1;
        let smin = 1u128 << (bits - 1);
        // Valid for constant-sign RHS: positive c saturates to SMAX, negative c to SMIN.
        let c_opt = const_int_of(func, b).or_else(|| const_int_of(func, a));
        if let Some((c, _)) = c_opt {
            let cs = sign_extend_bits(c, bits);
            if (cs >= 0 && sat_c == smax) || (cs < 0 && sat_c == smin) {
                return Some((a, b, true));
            }
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn match_prev_dp_load(
    func: &Function,
    val: ValueId,
    body_bb: BlockId,
    dp_base: ValueId,
    dp_const_byte_off: i64,
    dp_ext: AddrIndexExt,
    elem_bytes: u32,
    iv_phi: ValueId,
    loop_blocks: &FxHashSet<BlockId>,
    body_inst_pos: &FxHashMap<InstId, usize>,
    store_pos: usize,
) -> Option<u32> {
    let lid = defining_inst_id(func, val)?;
    if func.inst_links[lid.index()].block != body_bb {
        return None;
    }
    if body_inst_pos.get(&lid).copied().unwrap_or(usize::MAX) >= store_pos {
        return None;
    }
    let linst = func.insts[lid.index()];
    if linst.op != Opcode::Load || linst.flags.contains(InstFlags::VOLATILE) {
        return None;
    }
    let lops = func.inst_raw_operands(&linst);
    if lops.len() < 2 {
        return None;
    }
    let ptr = ValueId::new(lops[0]);
    let align = lops[1];
    let (base, off, ext) = match_affine_addr(func, ptr, iv_phi, elem_bytes, loop_blocks)?;
    if base == dp_base
        && ext == dp_ext
        && off == dp_const_byte_off.checked_sub(i64::from(elem_bytes))?
    {
        Some(align)
    } else {
        None
    }
}

/// Decomposes `ptr = base + (iv * elem_bytes + const_byte_off)` where `base` is loop-invariant.
fn match_affine_addr(
    func: &Function,
    ptr: ValueId,
    iv_phi: ValueId,
    elem_bytes: u32,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<(ValueId, i64, AddrIndexExt)> {
    let mut cur_ptr = ptr;
    let mut extra_const_off: i64 = 0;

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
            extra_const_off = extra_const_off.checked_add(cs)?;
            cur_ptr = base;
            continue;
        }

        if let Some((off_const, ext)) = match_scaled_iv_offset(func, off, iv_phi, elem_bytes) {
            let (root_base, base_const) = peel_invariant_ptr_const(func, base, loop_blocks)?;
            let total_off = extra_const_off
                .checked_add(off_const)?
                .checked_add(base_const)?;
            return Some((root_base, total_off, ext));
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

fn match_scaled_iv_offset(
    func: &Function,
    val: ValueId,
    iv_phi: ValueId,
    elem_bytes: u32,
) -> Option<(i64, AddrIndexExt)> {
    if elem_bytes == 1 {
        return match_iv_plus_const(func, val, iv_phi);
    }
    let id = defining_inst_id(func, val)?;
    let inst = func.insts[id.index()];
    let val_ty = func.value_type(val)?;
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Add if ops.len() >= 2 => {
            if val_ty != TypeId::I64 && !inst.flags.contains(InstFlags::NSW) {
                return None;
            }
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if let Some((c, w)) = const_int_of(func, b)
                && let Some((inner, ext)) = match_scaled_iv_offset(func, a, iv_phi, elem_bytes)
            {
                let cs = i64::try_from(sign_extend_bits(c, w)).ok()?;
                return Some((inner.checked_add(cs)?, ext));
            }
            if let Some((c, w)) = const_int_of(func, a)
                && let Some((inner, ext)) = match_scaled_iv_offset(func, b, iv_phi, elem_bytes)
            {
                let cs = i64::try_from(sign_extend_bits(c, w)).ok()?;
                return Some((inner.checked_add(cs)?, ext));
            }
            None
        }
        Opcode::Sub if ops.len() >= 2 => {
            if val_ty != TypeId::I64 && !inst.flags.contains(InstFlags::NSW) {
                return None;
            }
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if let Some((c, w)) = const_int_of(func, b)
                && let Some((inner, ext)) = match_scaled_iv_offset(func, a, iv_phi, elem_bytes)
            {
                let cs = i64::try_from(sign_extend_bits(c, w)).ok()?;
                return Some((inner.checked_sub(cs)?, ext));
            }
            None
        }
        Opcode::Mul if ops.len() >= 2 => {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            let elem_u = u128::from(elem_bytes);
            if const_int_of(func, b).is_some_and(|(c, _)| c == elem_u)
                && let Some((elem_off, ext)) = match_iv_plus_const(func, a, iv_phi)
            {
                if elem_off != 0 && val_ty != TypeId::I64 {
                    return None;
                }
                return Some((elem_off.checked_mul(i64::from(elem_bytes))?, ext));
            }
            if const_int_of(func, a).is_some_and(|(c, _)| c == elem_u)
                && let Some((elem_off, ext)) = match_iv_plus_const(func, b, iv_phi)
            {
                if elem_off != 0 && val_ty != TypeId::I64 {
                    return None;
                }
                return Some((elem_off.checked_mul(i64::from(elem_bytes))?, ext));
            }
            None
        }
        Opcode::Shl if ops.len() >= 2 => {
            let shift = u128::from(elem_bytes.trailing_zeros());
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if elem_bytes.is_power_of_two()
                && const_int_of(func, b).is_some_and(|(c, _)| c == shift)
                && let Some((elem_off, ext)) = match_iv_plus_const(func, a, iv_phi)
            {
                if elem_off != 0 && val_ty != TypeId::I64 {
                    return None;
                }
                return Some((elem_off.checked_mul(i64::from(elem_bytes))?, ext));
            }
            None
        }
        _ => None,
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

struct ExprBuildCtx<'a> {
    func: &'a Function,
    escapes: &'a [EscapeKind],
    body_bb: BlockId,
    loop_blocks: &'a FxHashSet<BlockId>,
    body_inst_pos: &'a FxHashMap<InstId, usize>,
    store_pos: usize,
    iv_phi: ValueId,
    dp_base: ValueId,
    dp_const_byte_off: i64,
    elem_ty: TypeId,
    elem_bytes: u32,
    forbidden_carry_phi: Option<ValueId>,
    dp_val: ValueId,
}

impl ExprBuildCtx<'_> {
    fn build(&self, v: ValueId, depth: u32) -> Option<VecExpr> {
        if depth > 12 || Some(v) == self.forbidden_carry_phi || v == self.dp_val || v == self.iv_phi
        {
            return None;
        }
        if self.func.value_type(v) != Some(self.elem_ty) {
            return None;
        }
        if let Some((bits, _)) = const_int_of(self.func, v) {
            return Some(VecExpr::ConstSplat(bits));
        }
        if is_loop_invariant(self.func, v, self.loop_blocks) {
            return Some(VecExpr::Splat(v));
        }
        let id = defining_inst_id(self.func, v)?;
        if self.func.inst_links[id.index()].block != self.body_bb {
            return None;
        }
        let inst = self.func.insts[id.index()];
        let ops = self.func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Load if ops.len() >= 2 && !inst.flags.contains(InstFlags::VOLATILE) => {
                // Must appear before the single store so `dp_old[j]` reads pre-store bytes.
                if self.body_inst_pos.get(&id).copied().unwrap_or(usize::MAX) >= self.store_pos {
                    return None;
                }
                let ptr = ValueId::new(ops[0]);
                let align = ops[1];
                let (base, const_byte_off, ext) =
                    match_affine_addr(self.func, ptr, self.iv_phi, self.elem_bytes, self.loop_blocks)?;

                // Mandatory NoAlias soundness check:
                // - Reading `dp[j]` (same base & exact same offset) before storing `dp[j]` is safe.
                // - Any other base MUST come from a provably disjoint underlying base object:
                //   passing `(1u64 << 63) + 1` for both spans ensures `size1 + size2 > 2^64`,
                //   so same-base pointers at differing offsets never falsely return `NoAlias`.
                if base == self.dp_base {
                    if const_byte_off != self.dp_const_byte_off {
                        return None;
                    }
                } else {
                    const BASE_OBJ_DISJOINT_SPAN: u64 = (1u64 << 63) + 1;
                    let res = alias(
                        self.func,
                        self.escapes,
                        self.dp_base,
                        BASE_OBJ_DISJOINT_SPAN,
                        base,
                        BASE_OBJ_DISJOINT_SPAN,
                    );
                    if res != AliasResult::NoAlias {
                        return None;
                    }
                }

                Some(VecExpr::Load {
                    base,
                    const_byte_off,
                    ext,
                    align,
                })
            }
            Opcode::Neg | Opcode::Not if ops.len() == 1 => {
                let x = self.build(ValueId::new(ops[0]), depth + 1)?;
                Some(VecExpr::Unary {
                    op: inst.op,
                    x: Box::new(x),
                })
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::And | Opcode::Or | Opcode::Xor
                if ops.len() >= 2 =>
            {
                let lhs = self.build(ValueId::new(ops[0]), depth + 1)?;
                let rhs = self.build(ValueId::new(ops[1]), depth + 1)?;
                Some(VecExpr::Binary {
                    op: inst.op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                })
            }
            Opcode::Select if ops.len() >= 3 => {
                // Saturating scalar add inside A[j].
                if let Some((a, b, signed_sat)) = match_scalar_sat_add(self.func, id, self.elem_ty) {
                    let lhs = self.build(a, depth + 1)?;
                    let rhs = self.build(b, depth + 1)?;
                    let op = if signed_sat {
                        Opcode::VecAddSatS
                    } else {
                        Opcode::VecAddSatU
                    };
                    return Some(VecExpr::Binary {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    });
                }
                let cond_v = ValueId::new(ops[0]);
                let cmp_id = defining_inst_id(self.func, cond_v)?;
                let cmp = self.func.insts[cmp_id.index()];
                if cmp.op != Opcode::ICmp {
                    return None;
                }
                let pred = ICmpPred::from_u16(cmp.aux)?;
                let cops = self.func.inst_raw_operands(&cmp);
                if cops.len() < 2 {
                    return None;
                }
                let cmp_lhs = self.build(ValueId::new(cops[0]), depth + 1)?;
                let cmp_rhs = self.build(ValueId::new(cops[1]), depth + 1)?;
                let true_val = self.build(ValueId::new(ops[1]), depth + 1)?;
                let false_val = self.build(ValueId::new(ops[2]), depth + 1)?;
                Some(VecExpr::CmpSelect {
                    pred,
                    cmp_lhs: Box::new(cmp_lhs),
                    cmp_rhs: Box::new(cmp_rhs),
                    true_val: Box::new(true_val),
                    false_val: Box::new(false_val),
                })
            }
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Vectorized CFG & Hillis-Steele Prefix-Scan Emission
// ---------------------------------------------------------------------------

fn emit_prefix_scan_vectorized(
    func: &mut Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    plan: &PrefixScanPlan,
) {
    let vec_pre = func.create_block();
    let vec_loop = func.create_block();
    let vec_post = func.create_block();

    // 1. Replace `ph`'s `Jump(hdr)` with `can_vec = (iv_start < end_val) && ((end_val - iv_start) >=u W); br can_vec, vec_pre, hdr`.
    let ph_term = func.blocks[plan.ph.index()].last_inst;
    let cmp_pred = if plan.iv_signed {
        ICmpPred::Slt
    } else {
        ICmpPred::Ult
    };
    let has_elems = insert_val_before(
        func,
        ph_term,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[plan.iv_start.raw(), plan.end_val.raw()],
        cmp_pred as u16,
    );
    let total_len = insert_val_before(
        func,
        ph_term,
        Opcode::Sub,
        InstFlags::NONE,
        plan.iv_ty,
        &[plan.end_val.raw(), plan.iv_start.raw()],
        0,
    );
    let lanes_iv = insert_const_int_before_local(func, ph_term, plan.iv_ty, u128::from(plan.lanes));
    let ge_lanes = insert_val_before(
        func,
        ph_term,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[total_len.raw(), lanes_iv.raw()],
        ICmpPred::Uge as u16,
    );
    let can_vec = insert_val_before(
        func,
        ph_term,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I1,
        &[has_elems.raw(), ge_lanes.raw()],
        0,
    );
    func.unlink_inst(ph_term);
    append_void(
        func,
        plan.ph,
        Opcode::Branch,
        InstFlags::NONE,
        &[can_vec.raw(), vec_pre.raw(), plan.hdr.raw()],
        0,
    );

    // 2. Populate `vec_pre`: invariant constants, ramp vector, pad vector, initial carry.
    let mut em = BlockEmitter { func, bb: vec_pre };
    let elem_bits = plan.elem_ty.int_bits().unwrap_or(32);
    let lanes_usize = plan.lanes as usize;
    let steps = plan.lanes.trailing_zeros() as usize;

    let pad_vec = if plan.use_pad_sentinel {
        let sentinel_bits = match plan.kind {
            MinMaxKind::SMin => (1u128 << (elem_bits - 1)) - 1,
            MinMaxKind::SMax => 1u128 << (elem_bits - 1),
            MinMaxKind::UMin => (1u128 << elem_bits) - 1,
            MinMaxKind::UMax => 0,
        };
        Some(em.const_vec_splat_int(plan.vec_ty, plan.elem_bytes, sentinel_bits))
    } else {
        None
    };

    let mut step_consts: Vec<ValueId> = Vec::with_capacity(steps);
    for s in 0..steps {
        let d = 1u128 << s;
        let dc = mul_lane_const(plan.c_left_bits, d, elem_bits, plan.kind.is_signed());
        step_consts.push(em.const_vec_splat_int(plan.vec_ty, plan.elem_bytes, dc));
    }

    let mut ramp_lanes = Vec::with_capacity(lanes_usize);
    for k in 0..lanes_usize {
        let mult = (k as u128) + 1;
        ramp_lanes.push(mul_lane_const(
            plan.c_left_bits,
            mult,
            elem_bits,
            plan.kind.is_signed(),
        ));
    }
    let ramp_vec = em.const_vec_lanes(plan.vec_ty, plan.elem_bytes, &ramp_lanes);

    let carry_init_vec = match plan.carry_src {
        CarrySource::HeaderPhi { init_val, .. } => init_val,
        CarrySource::PrevElemLoad { align } => {
            let init_off = plan.dp_const_byte_off - i64::from(plan.elem_bytes);
            let p = emit_elem_ptr(
                &mut em,
                plan.dp_base,
                plan.iv_start,
                plan.iv_ty,
                plan.elem_bytes,
                init_off,
                plan.dp_ext,
            );
            em.load(p, plan.elem_ty, align)
        }
    };

    let mut splat_cache: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut const_splat_cache: FxHashMap<u128, ValueId> = FxHashMap::default();
    hoist_expr_splats(
        &mut em,
        &plan.a_expr,
        plan.vec_ty,
        plan.elem_bytes,
        &mut splat_cache,
        &mut const_splat_cache,
    );

    let lanes_step = em.const_int(plan.iv_ty, u128::from(plan.lanes));
    let carry_init_splat = em.vec_splat(carry_init_vec, plan.vec_ty);
    em.jump(vec_loop);

    // 3. Populate `vec_loop` (keep carry in a vector register via single-lane broadcast shuffle
    // to avoid GPR <-> SIMD domain crossings on the loop-carried critical path).
    em.bb = vec_loop;
    let (v_idx_phi, v_idx) = em.phi(
        plan.iv_ty,
        &[(vec_pre, plan.iv_start), (vec_loop, plan.iv_start)],
    );
    let (v_rem_phi, v_rem) = em.phi(
        plan.iv_ty,
        &[(vec_pre, total_len), (vec_loop, total_len)],
    );
    let (v_carry_phi, v_carry_splat) = em.phi(
        plan.vec_ty,
        &[(vec_pre, carry_init_splat), (vec_loop, carry_init_splat)],
    );

    // Evaluate lane-independent vector `A`.
    let mut v_cur = emit_vec_expr(
        &mut em,
        &plan.a_expr,
        v_idx,
        plan.iv_ty,
        plan.elem_bytes,
        plan.vec_ty,
        &splat_cache,
        &const_splat_cache,
    );

    // `log2(W)` Hillis-Steele intra-vector min-plus/max-plus prefix scan steps.
    let sat_op = plan.kind.sat_add_op();
    let cmp_pred_vec = plan.kind.cmp_pred();
    let mask_ty = plan.vec_ty.vec_mask_type().unwrap();

    for (s, &step_vec) in step_consts.iter().enumerate() {
        let d = 1usize << s;
        if let Some(pad) = pad_vec {
            // Shift lanes left by `d`, padding lanes `0..d` from the top `d` lanes of `pad`
            // (all lanes of `pad` are identical, and contiguous indices `[W-d..W, W..2W-d]`
            // lower directly to a single `ext.16b` instruction on AArch64!).
            let mut sh_mask = Vec::with_capacity(lanes_usize);
            for lane in 0..lanes_usize {
                if lane < d {
                    sh_mask.push((lanes_usize - d + lane) as u8);
                } else {
                    sh_mask.push((lanes_usize + lane - d) as u8);
                }
            }
            let shifted = em.vec_shuffle(pad, v_cur, &sh_mask);
            let added = em.binop(sat_op, InstFlags::NONE, shifted, step_vec);
            let m = em.icmp(cmp_pred_vec, v_cur, added, mask_ty);
            v_cur = em.vec_select(m, v_cur, added);
        } else {
            let mut sh_mask = Vec::with_capacity(lanes_usize);
            for lane in 0..lanes_usize {
                if lane < d {
                    sh_mask.push(0u8);
                } else {
                    sh_mask.push((lane - d) as u8);
                }
            }
            let shifted = em.vec_shuffle(v_cur, v_cur, &sh_mask);
            let added = em.binop(sat_op, InstFlags::NONE, shifted, step_vec);
            let m = em.icmp(cmp_pred_vec, v_cur, added, mask_ty);
            let cand = em.vec_select(m, v_cur, added);
            let mut blend_mask = Vec::with_capacity(lanes_usize);
            for lane in 0..lanes_usize {
                if lane < d {
                    blend_mask.push(lane as u8);
                } else {
                    blend_mask.push((lanes_usize + lane) as u8);
                }
            }
            v_cur = em.vec_shuffle(v_cur, cand, &blend_mask);
        }
    }

    // Inter-vector carry propagation: `V_final = min/max(V_scan, carry_splat +sat Ramp)`.
    let carry_ramp = em.binop(sat_op, InstFlags::NONE, v_carry_splat, ramp_vec);
    let m_final = em.icmp(cmp_pred_vec, v_cur, carry_ramp, mask_ty);
    let v_final = em.vec_select(m_final, v_cur, carry_ramp);

    // Store `V_final` to `dp[v_idx .. v_idx + W]`.
    let dp_vec_ptr = emit_elem_ptr(
        &mut em,
        plan.dp_base,
        v_idx,
        plan.iv_ty,
        plan.elem_bytes,
        plan.dp_const_byte_off,
        plan.dp_ext,
    );
    em.store(dp_vec_ptr, v_final, plan.store_align);

    let carry_bcast_mask = vec![plan.lanes - 1; lanes_usize];
    let carry_splat_next = em.vec_shuffle(v_final, v_final, &carry_bcast_mask);
    let v_idx_next = em.binop(Opcode::Add, InstFlags::NONE, v_idx, lanes_step);
    let v_rem_next = em.binop(Opcode::Sub, InstFlags::NONE, v_rem, lanes_step);
    let v_cont = em.icmp(ICmpPred::Uge, v_rem_next, lanes_step, TypeId::I1);
    em.branch(v_cont, vec_loop, vec_post);

    // Patch `vec_loop` backedge phis.
    set_phi_incoming_val(em.func, v_idx_phi, vec_loop, v_idx_next);
    set_phi_incoming_val(em.func, v_rem_phi, vec_loop, v_rem_next);
    set_phi_incoming_val(em.func, v_carry_phi, vec_loop, carry_splat_next);

    // 4. Wire `vec_post` into scalar remainder loop `hdr` (and `exit_bb` for SingleBlock).
    em.bb = vec_post;
    let carry_next = em.vec_extract_lane(v_final, plan.lanes - 1, plan.elem_ty);
    match plan.shape {
        LoopShape::TwoBlock { .. } => {
            // `hdr` already checks `iv < end`, so jump straight to `hdr`.
            em.jump(plan.hdr);
            add_phi_incoming(em.func, plan.iv_phi_id, vec_post, v_idx_next);
            if let CarrySource::HeaderPhi { phi_id, .. } = plan.carry_src {
                add_phi_incoming(em.func, phi_id, vec_post, carry_next);
            }
        }
        LoopShape::SingleBlock => {
            let zero_iv = em.const_int(plan.iv_ty, 0);
            let has_rem = em.icmp(ICmpPred::Ne, v_rem_next, zero_iv, TypeId::I1);

            // Add `vec_post` incoming edge to `hdr`'s phis for the remainder path.
            add_phi_incoming(em.func, plan.iv_phi_id, vec_post, v_idx_next);
            if let CarrySource::HeaderPhi { phi_id, .. } = plan.carry_src {
                add_phi_incoming(em.func, phi_id, vec_post, carry_next);
            }

            // Wire the zero-remainder bypass edge from `vec_post` to `exit_bb`.
            let exit_only_from_hdr = cfg_info.preds(plan.exit_bb) == [plan.hdr];
            if exit_only_from_hdr {
                em.branch(has_rem, plan.hdr, plan.exit_bb);
                wire_single_block_exit_direct(
                    em.func,
                    dom,
                    plan.hdr,
                    vec_post,
                    plan.exit_bb,
                    plan.dp_val,
                    carry_next,
                    plan.iv_next,
                    v_idx_next,
                );
            } else {
                // Insert a tiny merge block so `exit_bb` retains its original predecessor structure.
                let exit_merge = em.func.create_block();
                em.branch(has_rem, plan.hdr, exit_merge);
                replace_terminator_target(em.func, plan.hdr, plan.exit_bb, exit_merge);
                wire_single_block_exit_via_merge(
                    em.func,
                    plan.hdr,
                    vec_post,
                    exit_merge,
                    plan.exit_bb,
                    plan.dp_val,
                    carry_next,
                    plan.iv_next,
                    v_idx_next,
                    plan.elem_ty,
                    plan.iv_ty,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 16-lane `V128_I8` Hillis-Steele Byte Min-Plus Sum Vectorizer (`wz_min_plus`)
// ---------------------------------------------------------------------------
//
// Recognizes pointer-stepping loops:
// ```text
// for &byte in bytes {
//     d = umin(d.wrapping_add(c), zext(byte));
//     sum = sum.wrapping_add(zext(d));
// }
// ```
// After peeling the first byte in scalar, `d_0 <= 255` unconditionally for every
// `d_init` (including `u32::MAX`). For all subsequent bytes, 8-bit saturating add
// `uqadd.16b` + `umin.16b` is mathematically identical to wide unsigned min-plus
// because every `byte <= 255`, allowing 16 lanes per `V128_I8` Hillis-Steele step
// plus `VecUDot` horizontal sum accumulation into `V128_I32`.

fn analyze_byte_min_plus_sum_loop(
    func: &Function,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<ByteMinPlusSumPlan> {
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
        || !preheader_jumps_to(func, ph, hdr)
        || !block_jumps_to(func, body, hdr)
    {
        return None;
    }
    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();

    let header_phis: Vec<InstId> = func
        .block_insts(hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if header_phis.len() != 3 {
        return None;
    }

    // Header check: `ptr_phi != ptr_end` -> `body`, else `exit_bb`.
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
    let then_bb = BlockId::new(tops[1]);
    let else_bb = BlockId::new(tops[2]);
    let cont_on_true = if then_bb == body && else_bb == exit_bb {
        true
    } else if then_bb == exit_bb && else_bb == body {
        false
    } else {
        return None;
    };
    let cond_id = defining_inst_id(func, ValueId::new(tops[0]))?;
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
    let (clhs, crhs) = (ValueId::new(cops[0]), ValueId::new(cops[1]));

    // Require pure ops + single non-volatile `I8` Load in `body`.
    let mut load_id: Option<InstId> = None;
    let mut total_insts = 0u32;
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            total_insts = total_insts.saturating_add(1);
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Load {
                if bb != body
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
    let load_inst = func.insts[load_id?.index()];
    let loaded_byte = load_inst.result;
    let load_ptr = ValueId::new(*func.inst_raw_operands(&load_inst).first()?);

    let tier = cold_tiers.tier(hdr);
    let orig_est_bytes = total_insts.saturating_mul(cfg.target.avg_inst_bytes);
    let new_est_bytes =
        orig_est_bytes.saturating_add(44u32.saturating_mul(cfg.target.avg_inst_bytes));
    if !allow_loop_expansion(cfg.level, tier, orig_est_bytes, new_est_bytes) {
        return None;
    }

    // Identify the 3 header Phis: `ptr_phi`, `dist_phi`, `sum_phi`.
    let mut ptr_part = None;
    let mut other_phis = Vec::new();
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
        if ty == TypeId::PTR && is_ptr_step_one(func, next_v, pinst.result) {
            ptr_part = Some((pid, pinst.result, init_v));
        } else {
            other_phis.push((pid, pinst.result, ty, init_v, next_v));
        }
    }
    let (ptr_phi_id, ptr_phi, ptr_start) = ptr_part?;
    if other_phis.len() != 2 {
        return None;
    }
    let ptr_end = match pred {
        ICmpPred::Ne | ICmpPred::Ult if clhs == ptr_phi => crhs,
        ICmpPred::Ne | ICmpPred::Ugt if crhs == ptr_phi => clhs,
        _ => return None,
    };
    if func.value_type(ptr_end) != Some(TypeId::PTR)
        || !is_loop_invariant(func, ptr_end, &loop_blocks)
    {
        return None;
    }
    let const_byte_off = match_ptr_const_offset(func, load_ptr, ptr_phi)?;

    // Match which of the two remaining Phis is `dist_phi` (`umin(dist + c, zext(byte))`)
    // and which is `sum_phi` (`sum + zext(dist_next)`).
    let try_pair = |d: (InstId, ValueId, TypeId, ValueId, ValueId),
                    s: (InstId, ValueId, TypeId, ValueId, ValueId)|
     -> Option<ByteMinPlusSumPlan> {
        let (dist_phi_id, dist_phi, dist_ty, dist_init, dist_next) = d;
        let (sum_phi_id, sum_phi, sum_ty, sum_init, sum_next) = s;
        if !matches!(dist_ty, TypeId::I16 | TypeId::I32 | TypeId::I64)
            || !matches!(sum_ty, TypeId::I32 | TypeId::I64 | TypeId::I128)
        {
            return None;
        }
        let d_def = defining_inst_id(func, dist_next)?;
        if func.inst_links[d_def.index()].block != body {
            return None;
        }
        let (mm_kind, mm_a, mm_b) = match_min_max_vals(func, d_def)?;
        if mm_kind != MinMaxKind::UMin {
            return None;
        }
        let check_min_args = |add_cand: ValueId, byte_cand: ValueId| -> Option<u8> {
            // `byte_cand == zext(loaded_byte)`
            let bid = defining_inst_id(func, byte_cand)?;
            let binst = func.insts[bid.index()];
            if binst.op != Opcode::ZExt
                || func.inst_raw_operands(&binst).first().copied() != Some(loaded_byte.raw())
            {
                return None;
            }
            // `add_cand == add(dist_phi, c_left)` with `1 <= c_left <= 15`
            let aid = defining_inst_id(func, add_cand)?;
            if func.inst_links[aid.index()].block != body {
                return None;
            }
            let ainst = func.insts[aid.index()];
            if ainst.op != Opcode::Add {
                return None;
            }
            let aops = func.inst_raw_operands(&ainst);
            if aops.len() < 2 {
                return None;
            }
            let (x, y) = (ValueId::new(aops[0]), ValueId::new(aops[1]));
            let c = if x == dist_phi {
                const_int_of(func, y)?.0
            } else if y == dist_phi {
                const_int_of(func, x)?.0
            } else {
                return None;
            };
            if (1..=15).contains(&c) {
                Some(c as u8)
            } else {
                None
            }
        };
        let c_left = check_min_args(mm_a, mm_b).or_else(|| check_min_args(mm_b, mm_a))?;

        // `sum_next == add(sum_phi, dist_next_or_zext)`
        let sid = defining_inst_id(func, sum_next)?;
        if func.inst_links[sid.index()].block != body {
            return None;
        }
        let sinst = func.insts[sid.index()];
        if sinst.op != Opcode::Add {
            return None;
        }
        let sops = func.inst_raw_operands(&sinst);
        if sops.len() < 2 {
            return None;
        }
        let delta = if ValueId::new(sops[0]) == sum_phi {
            ValueId::new(sops[1])
        } else if ValueId::new(sops[1]) == sum_phi {
            ValueId::new(sops[0])
        } else {
            return None;
        };
        let delta_ok = if delta == dist_next {
            true
        } else if let Some(zid) = defining_inst_id(func, delta) {
            let zinst = func.insts[zid.index()];
            zinst.op == Opcode::ZExt
                && func.inst_raw_operands(&zinst).first().copied() == Some(dist_next.raw())
        } else {
            false
        };
        if !delta_ok {
            return None;
        }

        // Only header Phis may be used outside the loop.
        let allowed: FxHashSet<ValueId> = [ptr_phi, dist_phi, sum_phi].into_iter().collect();
        for bb_idx in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bb_idx);
            if loop_blocks.contains(&bb) {
                continue;
            }
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                for u in crate::passes::util::inst_value_uses(func, &inst) {
                    if !is_loop_invariant(func, u, &loop_blocks) && !allowed.contains(&u) {
                        return None;
                    }
                }
            }
        }

        Some(ByteMinPlusSumPlan {
            ph,
            hdr,
            ptr_phi_id,
            ptr_start,
            ptr_end,
            const_byte_off,
            dist_phi_id,
            dist_ty,
            dist_init,
            c_left,
            sum_phi_id,
            sum_ty,
            sum_init,
        })
    };

    try_pair(other_phis[0], other_phis[1]).or_else(|| try_pair(other_phis[1], other_phis[0]))
}

fn is_ptr_step_one(func: &Function, val: ValueId, base: ValueId) -> bool {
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
        && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 1)
}

fn match_ptr_const_offset(func: &Function, mut ptr: ValueId, target_phi: ValueId) -> Option<i64> {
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

fn emit_byte_min_plus_sum_vectorized(
    func: &mut Function,
    plan: &ByteMinPlusSumPlan,
    cfg: &OptPipelineConfig,
) {
    let use_sad = cfg.target.target.arch == Arch::X86_64 && plan.sum_ty != TypeId::I128;
    if use_sad {
        // Fast x86-64 path: `VecSadZero` (`psadbw + paddq`) into `V128_I64`, zero outer chunk loop!
        let vec_pre = func.create_block();
        let inner_loop = func.create_block();
        let drain_bb = func.create_block();

        let ph_term = func.blocks[plan.ph.index()].last_inst;
        let s_int = insert_val_before(
            func,
            ph_term,
            Opcode::PtrToInt,
            InstFlags::NONE,
            TypeId::I64,
            &[plan.ptr_start.raw()],
            0,
        );
        let e_int = insert_val_before(
            func,
            ph_term,
            Opcode::PtrToInt,
            InstFlags::NONE,
            TypeId::I64,
            &[plan.ptr_end.raw()],
            0,
        );
        let lt_ptr = insert_val_before(
            func,
            ph_term,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[s_int.raw(), e_int.raw()],
            ICmpPred::Ult as u16,
        );
        let total_len = insert_val_before(
            func,
            ph_term,
            Opcode::Sub,
            InstFlags::NONE,
            TypeId::I64,
            &[e_int.raw(), s_int.raw()],
            0,
        );
        let c17 = insert_const_int_before_local(func, ph_term, TypeId::I64, 17);
        let ge17 = insert_val_before(
            func,
            ph_term,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[total_len.raw(), c17.raw()],
            ICmpPred::Uge as u16,
        );
        let can_vec = insert_val_before(
            func,
            ph_term,
            Opcode::And,
            InstFlags::NONE,
            TypeId::I1,
            &[lt_ptr.raw(), ge17.raw()],
            0,
        );
        func.unlink_inst(ph_term);
        append_void(
            func,
            plan.ph,
            Opcode::Branch,
            InstFlags::NONE,
            &[can_vec.raw(), vec_pre.raw(), plan.hdr.raw()],
            0,
        );

        let mut em = BlockEmitter { func, bb: vec_pre };
        let base_ptr = if plan.const_byte_off == 0 {
            plan.ptr_start
        } else {
            let c = em.const_int(TypeId::I64, plan.const_byte_off as i128 as u128);
            em.ptr_offset(plan.ptr_start, c)
        };
        let b0 = em.load(base_ptr, TypeId::I8, 1);
        let b0_wide = em.cast(Opcode::ZExt, b0, plan.dist_ty);
        let c_left_dist = em.const_int(plan.dist_ty, u128::from(plan.c_left));
        let d_plus = em.binop(Opcode::Add, InstFlags::NONE, plan.dist_init, c_left_dist);
        let lt0 = em.icmp(ICmpPred::Ult, d_plus, b0_wide, TypeId::I1);
        let d0 = em.select(lt0, d_plus, b0_wide);
        let d0_for_sum = if plan.sum_ty == plan.dist_ty {
            d0
        } else {
            em.cast(Opcode::ZExt, d0, plan.sum_ty)
        };
        let sum0 = em.binop(Opcode::Add, InstFlags::NONE, plan.sum_init, d0_for_sum);
        let d0_u8 = em.cast(Opcode::Trunc, d0, TypeId::I8);

        let [c0_64, c1_64, c4_64, c16_64] =
            [0u128, 1, 4, 16].map(|v| em.const_int(TypeId::I64, v));
        let rem0 = em.binop(Opcode::Sub, InstFlags::NONE, total_len, c1_64);
        let iters = em.binop(Opcode::LShr, InstFlags::NONE, rem0, c4_64);
        let pad_vec = em.const_vec_splat_int(TypeId::V128_I8, 1, 255);
        let zero_v64 = em.const_zero(TypeId::V128_I64);
        let c_u16 = u16::from(plan.c_left);
        let [step1, step2, step4, step8] = [1u16, 2, 4, 8]
            .map(|k| em.const_vec_splat_int(TypeId::V128_I8, 1, u128::from((c_u16 * k).min(255))));
        let ramp_lanes: Vec<u128> = (1..=16u16)
            .map(|k| u128::from((k * c_u16).min(255)))
            .collect();
        let ramp_vec = em.const_vec_lanes(TypeId::V128_I8, 1, &ramp_lanes);
        let d0_splat = em.vec_splat(d0_u8, TypeId::V128_I8);
        em.jump(inner_loop);

        em.bb = inner_loop;
        let (in_done_phi, in_done) = em.phi(TypeId::I64, &[(vec_pre, c1_64), (inner_loop, c1_64)]);
        let (in_cnt_phi, in_cnt) = em.phi(TypeId::I64, &[(vec_pre, iters), (inner_loop, iters)]);
        let (in_carry_phi, in_carry_splat) =
            em.phi(TypeId::V128_I8, &[(vec_pre, d0_splat), (inner_loop, d0_splat)]);
        let (in_acc_phi, in_acc) =
            em.phi(TypeId::V128_I64, &[(vec_pre, zero_v64), (inner_loop, zero_v64)]);

        let p = em.ptr_offset(base_ptr, in_done);
        let mut v_cur = em.load(p, TypeId::V128_I8, 1);
        for (d, step_vec) in [(1usize, step1), (2, step2), (4, step4), (8, step8)] {
            let mut sh_mask = Vec::with_capacity(16);
            for lane in 0..16usize {
                if lane < d {
                    sh_mask.push((16 - d + lane) as u8);
                } else {
                    sh_mask.push((16 + lane - d) as u8);
                }
            }
            let shifted = em.vec_shuffle(pad_vec, v_cur, &sh_mask);
            let added = em.binop(Opcode::VecAddSatU, InstFlags::NONE, shifted, step_vec);
            let m = em.icmp(ICmpPred::Ult, v_cur, added, TypeId::V128_I8);
            v_cur = em.vec_select(m, v_cur, added);
        }
        let c_ramp = em.binop(Opcode::VecAddSatU, InstFlags::NONE, in_carry_splat, ramp_vec);
        let m_fin = em.icmp(ICmpPred::Ult, v_cur, c_ramp, TypeId::V128_I8);
        let v_fin = em.vec_select(m_fin, v_cur, c_ramp);
        let carry_splat_next = em.vec_shuffle(v_fin, v_fin, &[15u8; 16]);
        let acc_next = em.vec_sad_zero(in_acc, v_fin);

        let in_done_next = em.binop(Opcode::Add, InstFlags::NONE, in_done, c16_64);
        let in_cnt_next = em.binop(Opcode::Sub, InstFlags::NONE, in_cnt, c1_64);
        let in_cont = em.icmp(ICmpPred::Ne, in_cnt_next, c0_64, TypeId::I1);
        em.branch(in_cont, inner_loop, drain_bb);

        for (phi, val) in [
            (in_done_phi, in_done_next),
            (in_cnt_phi, in_cnt_next),
            (in_carry_phi, carry_splat_next),
            (in_acc_phi, acc_next),
        ] {
            set_phi_incoming_val(em.func, phi, inner_loop, val);
        }

        em.bb = drain_bb;
        let sum64 = em.vec_reduce_add(acc_next, TypeId::I64);
        let sum_wide = match plan.sum_ty {
            TypeId::I64 => sum64,
            other => em.cast(Opcode::Trunc, sum64, other),
        };
        let total_sum = em.binop(Opcode::Add, InstFlags::NONE, sum0, sum_wide);
        let carry_next = em.vec_extract_lane(v_fin, 15, TypeId::I8);
        let s_ptr = em.ptr_offset(plan.ptr_start, in_done_next);
        let s_dist = em.cast(Opcode::ZExt, carry_next, plan.dist_ty);
        em.jump(plan.hdr);
        for (phi, val) in [
            (plan.ptr_phi_id, s_ptr),
            (plan.dist_phi_id, s_dist),
            (plan.sum_phi_id, total_sum),
        ] {
            add_phi_incoming(em.func, phi, drain_bb, val);
        }
        return;
    }

    let vec_pre = func.create_block();
    let outer_hdr = func.create_block();
    let inner_loop = func.create_block();
    let outer_drain = func.create_block();
    let scalar_handoff = func.create_block();

    // 1. Guard in `ph`: `(ptr_start <u ptr_end) && ((ptr_end - ptr_start) >= 17) ? vec_pre : hdr`.
    let ph_term = func.blocks[plan.ph.index()].last_inst;
    let s_int = insert_val_before(
        func,
        ph_term,
        Opcode::PtrToInt,
        InstFlags::NONE,
        TypeId::I64,
        &[plan.ptr_start.raw()],
        0,
    );
    let e_int = insert_val_before(
        func,
        ph_term,
        Opcode::PtrToInt,
        InstFlags::NONE,
        TypeId::I64,
        &[plan.ptr_end.raw()],
        0,
    );
    let lt_ptr = insert_val_before(
        func,
        ph_term,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[s_int.raw(), e_int.raw()],
        ICmpPred::Ult as u16,
    );
    let total_len = insert_val_before(
        func,
        ph_term,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[e_int.raw(), s_int.raw()],
        0,
    );
    let c17 = insert_const_int_before_local(func, ph_term, TypeId::I64, 17);
    let ge17 = insert_val_before(
        func,
        ph_term,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[total_len.raw(), c17.raw()],
        ICmpPred::Uge as u16,
    );
    let can_vec = insert_val_before(
        func,
        ph_term,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I1,
        &[lt_ptr.raw(), ge17.raw()],
        0,
    );
    func.unlink_inst(ph_term);
    append_void(
        func,
        plan.ph,
        Opcode::Branch,
        InstFlags::NONE,
        &[can_vec.raw(), vec_pre.raw(), plan.hdr.raw()],
        0,
    );

    // 2. `vec_pre`: peel byte 0 in scalar so `d0 <= 255` is unconditionally guaranteed.
    let mut em = BlockEmitter { func, bb: vec_pre };
    let base_ptr = if plan.const_byte_off == 0 {
        plan.ptr_start
    } else {
        let c = em.const_int(TypeId::I64, plan.const_byte_off as i128 as u128);
        em.ptr_offset(plan.ptr_start, c)
    };
    let b0 = em.load(base_ptr, TypeId::I8, 1);
    let b0_wide = em.cast(Opcode::ZExt, b0, plan.dist_ty);
    let c_left_dist = em.const_int(plan.dist_ty, u128::from(plan.c_left));
    let d_plus = em.binop(Opcode::Add, InstFlags::NONE, plan.dist_init, c_left_dist);
    let lt0 = em.icmp(ICmpPred::Ult, d_plus, b0_wide, TypeId::I1);
    let d0 = em.select(lt0, d_plus, b0_wide);
    let d0_for_sum = if plan.sum_ty == plan.dist_ty {
        d0
    } else {
        em.cast(Opcode::ZExt, d0, plan.sum_ty)
    };
    let sum0 = em.binop(Opcode::Add, InstFlags::NONE, plan.sum_init, d0_for_sum);
    let d0_u8 = em.cast(Opcode::Trunc, d0, TypeId::I8);

    // Max `1_000_000 * 16 * 255 = 4_080_000_000 <= u32::MAX` -> zero `u32` overflow in `VecUDot + VecReduceAdd`.
    let [c0_64, c1_64, c4_64, c16_64, kmax_64] =
        [0u128, 1, 4, 16, 1_000_000].map(|v| em.const_int(TypeId::I64, v));
    let rem0 = em.binop(Opcode::Sub, InstFlags::NONE, total_len, c1_64);

    let [pad_vec, ones_vec] = [255u128, 1].map(|v| em.const_vec_splat_int(TypeId::V128_I8, 1, v));
    let zero_v32 = em.const_zero(TypeId::V128_I32);
    let c_u16 = u16::from(plan.c_left);
    let [step1, step2, step4, step8] = [1u16, 2, 4, 8]
        .map(|k| em.const_vec_splat_int(TypeId::V128_I8, 1, u128::from((c_u16 * k).min(255))));
    let ramp_lanes: Vec<u128> = (1..=16u16)
        .map(|k| u128::from((k * c_u16).min(255)))
        .collect();
    let ramp_vec = em.const_vec_lanes(TypeId::V128_I8, 1, &ramp_lanes);
    let d0_splat = em.vec_splat(d0_u8, TypeId::V128_I8);
    em.jump(outer_hdr);

    // 3. `outer_hdr`: `chunk_iters = min(o_rem >> 4, 1_000_000)`.
    em.bb = outer_hdr;
    let (o_done_phi, o_done) = em.phi(TypeId::I64, &[(vec_pre, c1_64), (outer_drain, c1_64)]);
    let (o_rem_phi, o_rem) = em.phi(TypeId::I64, &[(vec_pre, rem0), (outer_drain, rem0)]);
    let (o_carry_phi, o_carry_splat) =
        em.phi(TypeId::V128_I8, &[(vec_pre, d0_splat), (outer_drain, d0_splat)]);
    let (o_sum_phi, o_sum) = em.phi(plan.sum_ty, &[(vec_pre, sum0), (outer_drain, sum0)]);
    let avail = em.binop(Opcode::LShr, InstFlags::NONE, o_rem, c4_64);
    let gt_kmax = em.icmp(ICmpPred::Ugt, avail, kmax_64, TypeId::I1);
    let chunk_iters = em.select(gt_kmax, kmax_64, avail);
    em.jump(inner_loop);

    // 4. `inner_loop`: 16-lane `V128_I8` Hillis-Steele (`ext` + `uqadd.16b` + `umin.16b`) + `udot.4s`.
    // Keep carry splatted in a NEON register (`dup.16b v, v.b[15]`) to eliminate GPR <-> NEON latency.
    em.bb = inner_loop;
    let (in_done_phi, in_done) = em.phi(TypeId::I64, &[(outer_hdr, o_done), (inner_loop, o_done)]);
    let (in_cnt_phi, in_cnt) =
        em.phi(TypeId::I64, &[(outer_hdr, chunk_iters), (inner_loop, chunk_iters)]);
    let (in_carry_phi, in_carry_splat) = em.phi(
        TypeId::V128_I8,
        &[(outer_hdr, o_carry_splat), (inner_loop, o_carry_splat)],
    );
    let (in_acc_phi, in_acc) =
        em.phi(TypeId::V128_I32, &[(outer_hdr, zero_v32), (inner_loop, zero_v32)]);

    let p = em.ptr_offset(base_ptr, in_done);
    let mut v_cur = em.load(p, TypeId::V128_I8, 1);

    for (d, step_vec) in [(1usize, step1), (2, step2), (4, step4), (8, step8)] {
        let mut sh_mask = Vec::with_capacity(16);
        for lane in 0..16usize {
            if lane < d {
                sh_mask.push((16 - d + lane) as u8);
            } else {
                sh_mask.push((16 + lane - d) as u8);
            }
        }
        let shifted = em.vec_shuffle(pad_vec, v_cur, &sh_mask);
        let added = em.binop(Opcode::VecAddSatU, InstFlags::NONE, shifted, step_vec);
        let m = em.icmp(ICmpPred::Ult, v_cur, added, TypeId::V128_I8);
        v_cur = em.vec_select(m, v_cur, added);
    }

    let c_ramp = em.binop(Opcode::VecAddSatU, InstFlags::NONE, in_carry_splat, ramp_vec);
    let m_fin = em.icmp(ICmpPred::Ult, v_cur, c_ramp, TypeId::V128_I8);
    let v_fin = em.vec_select(m_fin, v_cur, c_ramp);

    let carry_splat_next = em.vec_shuffle(v_fin, v_fin, &[15u8; 16]);
    let acc_next = em.vec_udot(in_acc, v_fin, ones_vec);

    let in_done_next = em.binop(Opcode::Add, InstFlags::NONE, in_done, c16_64);
    let in_cnt_next = em.binop(Opcode::Sub, InstFlags::NONE, in_cnt, c1_64);
    let in_cont = em.icmp(ICmpPred::Ne, in_cnt_next, c0_64, TypeId::I1);
    em.branch(in_cont, inner_loop, outer_drain);

    for (phi, val) in [
        (in_done_phi, in_done_next),
        (in_cnt_phi, in_cnt_next),
        (in_carry_phi, carry_splat_next),
        (in_acc_phi, acc_next),
    ] {
        set_phi_incoming_val(em.func, phi, inner_loop, val);
    }

    // 5. `outer_drain`: `VecReduceAdd(acc_next) -> I32 -> sum_ty`.
    em.bb = outer_drain;
    let sum32 = em.vec_reduce_add(acc_next, TypeId::I32);
    let sum_wide = match plan.sum_ty {
        TypeId::I32 => sum32,
        wide => em.cast(Opcode::ZExt, sum32, wide),
    };
    let o_sum_next = em.binop(Opcode::Add, InstFlags::NONE, o_sum, sum_wide);
    let o_rem_next = {
        let chunk_bytes = em.binop(Opcode::Shl, InstFlags::NONE, chunk_iters, c4_64);
        em.binop(Opcode::Sub, InstFlags::NONE, o_rem, chunk_bytes)
    };
    let has_more_outer = em.icmp(ICmpPred::Uge, o_rem_next, c16_64, TypeId::I1);
    em.branch(has_more_outer, outer_hdr, scalar_handoff);

    for (phi, val) in [
        (o_done_phi, in_done_next),
        (o_rem_phi, o_rem_next),
        (o_carry_phi, carry_splat_next),
        (o_sum_phi, o_sum_next),
    ] {
        set_phi_incoming_val(em.func, phi, outer_drain, val);
    }

    // 6. `scalar_handoff`: hand off remaining `< 16` bytes to original scalar `hdr`.
    em.bb = scalar_handoff;
    let carry_next = em.vec_extract_lane(v_fin, 15, TypeId::I8);
    let s_ptr = em.ptr_offset(plan.ptr_start, in_done_next);
    let s_dist = em.cast(Opcode::ZExt, carry_next, plan.dist_ty);
    em.jump(plan.hdr);
    for (phi, val) in [
        (plan.ptr_phi_id, s_ptr),
        (plan.dist_phi_id, s_dist),
        (plan.sum_phi_id, o_sum_next),
    ] {
        add_phi_incoming(em.func, phi, scalar_handoff, val);
    }
}

// ---------------------------------------------------------------------------
// Guarded Multi-Block 8-Lane (2 x V128_I32) Hillis-Steele DP PrefixScan
// ---------------------------------------------------------------------------
//
// Recognizes linear-chain cold-guarded inner DP loops such as Rust slice-indexed
// / `.iter().enumerate()` edit-distance rows:
// ```text
// for (j, &b_ch) in b.iter().enumerate() {
//     let cost = (b_ch != a_ch) as u32;
//     let d_up   = v0[j + 1].wrapping_add(1);
//     let d_left = v1[j].wrapping_add(1);
//     let d_diag = v0[j].wrapping_add(cost);
//     v1[j + 1] = d_up.min(d_left).min(d_diag);
// }
// ```
// Soundness invariants verified at runtime before entering the vector loop
// (any failure branches directly to the untouched scalar loop):
// 1. Staged zero-speculation guards: invariant loads in stage `i` are only
//    executed after all bounds guards of stages `0..i` pass for the full range
//    `[j_start, j_start + total_len)` (which implies iteration 0 reaches stage `i`).
// 2. Runtime non-overlap: the contiguous store span `[dp_w_lo, dp_w_hi)` does
//    not wrap and is disjoint from every hoisted invariant load address and every
//    read array span (except `dp_old[j]` at the exact same offset).
// 3. Exact wrapping recurrence proof: for `UMin` with `c_left >= 0`, induction
//    gives `dp[k] <= carry_init + k * c_left` for all `A[k]`; checking
//    `total_len * c_left <= u32::MAX - carry_init` proves `dp[k] + c_left` never
//    wraps and makes saturating `VecAddSatU` + `UMin` bit-identical to wrapping
//    scalar arithmetic for every possible input.

#[derive(Copy, Clone, Debug)]
struct InvLoadInfo {
    orig_val: ValueId,
    ptr: ValueId,
    ty: TypeId,
    align: u32,
    byte_size: u64,
    stage_idx: usize,
}

#[derive(Copy, Clone, Debug)]
struct StageGuard {
    stage_idx: usize,
    idx_add: u64,
    limit: ValueId,
    inclusive: bool,
}

#[derive(Copy, Clone, Debug)]
enum GuardedLoopIv {
    EnumeratePtr {
        j_phi_id: InstId,
        j_start: ValueId,
        ptr_phi_id: InstId,
        ptr_start: ValueId,
        ptr_end: ValueId,
    },
    Counted {
        j_phi_id: InstId,
        j_start: ValueId,
        end_val: ValueId,
    },
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum ByteAddrBase {
    IterPtr { ptr_start: ValueId, const_off: i64 },
    Indexed { base: ValueId, const_off: i64 },
}

#[derive(Clone, Debug)]
enum GuardedVecExpr {
    ConstSplat(u32),
    Splat(ValueId),
    LoadI32 {
        base: ValueId,
        const_byte_off: i64,
        align: u32,
    },
    ByteCmpZExt {
        pred: ICmpPred,
        byte_addr: ByteAddrBase,
        cmp_byte: ValueId,
        byte_on_lhs: bool,
    },
    Unary {
        op: Opcode,
        x: Box<GuardedVecExpr>,
    },
    Binary {
        op: Opcode,
        lhs: Box<GuardedVecExpr>,
        rhs: Box<GuardedVecExpr>,
    },
    UMin(Box<GuardedVecExpr>, Box<GuardedVecExpr>),
    CmpSelect {
        pred: ICmpPred,
        cmp_lhs: Box<GuardedVecExpr>,
        cmp_rhs: Box<GuardedVecExpr>,
        true_val: Box<GuardedVecExpr>,
        false_val: Box<GuardedVecExpr>,
    },
}

struct GuardedDpPlan {
    ph: BlockId,
    hdr: BlockId,
    chain_len: usize,
    iv: GuardedLoopIv,
    inv_loads: Vec<InvLoadInfo>,
    guards: Vec<StageGuard>,
    dp_base: ValueId,
    dp_const_byte_off: i64,
    store_align: u32,
    carry_align: u32,
    c_left: u32,
    a_expr: GuardedVecExpr,
}

fn is_const_zero_ptr(func: &Function, v: ValueId) -> bool {
    let Some(id) = defining_inst_id(func, v) else {
        return false;
    };
    let inst = func.insts[id.index()];
    match inst.op {
        Opcode::ConstZero => true,
        Opcode::IntToPtr => func
            .inst_raw_operands(&inst)
            .first()
            .is_some_and(|&w| const_int_of(func, ValueId::new(w)).is_some_and(|(c, _)| c == 0)),
        _ => false,
    }
}

fn scalar_byte_size(ty: TypeId) -> Option<u64> {
    match ty {
        TypeId::I1 | TypeId::I8 => Some(1),
        TypeId::I16 => Some(2),
        TypeId::I32 | TypeId::F32 => Some(4),
        TypeId::I64 | TypeId::F64 | TypeId::PTR => Some(8),
        _ => None,
    }
}

fn match_iv_plus_nonneg_const(func: &Function, val: ValueId, iv_phi: ValueId) -> Option<u64> {
    if val == iv_phi {
        return Some(0);
    }
    let id = defining_inst_id(func, val)?;
    let inst = func.insts[id.index()];
    if inst.op != Opcode::Add || func.value_type(val) != Some(TypeId::I64) {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    let c = if a == iv_phi {
        const_int_of(func, b)?.0
    } else if b == iv_phi {
        const_int_of(func, a)?.0
    } else {
        return None;
    };
    if c <= 16 { Some(c as u64) } else { None }
}

fn match_guarded_affine_addr(
    func: &Function,
    ptr: ValueId,
    iv_phi: ValueId,
    elem_bytes: u32,
    loop_blocks: &FxHashSet<BlockId>,
    inv_loads: &FxHashMap<ValueId, InvLoadInfo>,
) -> Option<(ValueId, i64)> {
    let mut cur_ptr = ptr;
    let mut extra_const_off: i64 = 0;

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
            extra_const_off = extra_const_off.checked_add(cs)?;
            cur_ptr = base;
            continue;
        }

        if let Some((off_const, AddrIndexExt::None)) =
            match_scaled_iv_offset(func, off, iv_phi, elem_bytes)
        {
            let mut root = base;
            let mut base_const = 0i64;
            for _ in 0..4 {
                if let Some(bid) = defining_inst_id(func, root) {
                    let binst = func.insts[bid.index()];
                    if binst.op == Opcode::PtrOffset {
                        let bops = func.inst_raw_operands(&binst);
                        if bops.len() >= 2
                            && let Some((c, w)) = const_int_of(func, ValueId::new(bops[1]))
                        {
                            let cs = i64::try_from(sign_extend_bits(c, w)).ok()?;
                            base_const = base_const.checked_add(cs)?;
                            root = ValueId::new(bops[0]);
                            continue;
                        }
                    }
                }
                break;
            }
            if is_loop_invariant(func, root, loop_blocks) || inv_loads.contains_key(&root) {
                let total_off = extra_const_off
                    .checked_add(off_const)?
                    .checked_add(base_const)?;
                return Some((root, total_off));
            }
        }
        return None;
    }
    None
}

fn match_enumerate_ptr_header(
    func: &Function,
    hdr: BlockId,
    hdr_cond: ValueId,
    exit_on_true: bool,
    ptr_phi: ValueId,
    ptr_next: ValueId,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<(ValueId, ValueId)> {
    let cond_id = defining_inst_id(func, hdr_cond)?;
    let cond_inst = func.insts[cond_id.index()];
    if cond_inst.op != Opcode::ICmp {
        return None;
    }
    let raw_pred = ICmpPred::from_u16(cond_inst.aux)?;
    let exit_pred = if exit_on_true {
        raw_pred
    } else {
        invert_pred(raw_pred)
    };
    let cops = func.inst_raw_operands(&cond_inst);
    if cops.len() < 2 {
        return None;
    }
    let (clhs, crhs) = (ValueId::new(cops[0]), ValueId::new(cops[1]));

    // Subcase 1: post-`thread_null_check_diamond` pattern:
    //   at_end    = icmp.eq ptr_phi, ptr_end
    //   body_ptr  = select at_end, null, ptr_phi
    //   hdr_cond  = icmp.eq (ptrtoint body_ptr), 0  OR  icmp.eq body_ptr, null
    if exit_pred == ICmpPred::Eq {
        let body_ptr_cand = if func.value_type(clhs) == Some(TypeId::PTR)
            && is_const_zero_ptr(func, crhs)
        {
            Some(clhs)
        } else if func.value_type(crhs) == Some(TypeId::PTR) && is_const_zero_ptr(func, clhs) {
            Some(crhs)
        } else {
            let p2i_cand = if const_int_of(func, crhs).is_some_and(|(c, _)| c == 0) {
                Some(clhs)
            } else if const_int_of(func, clhs).is_some_and(|(c, _)| c == 0) {
                Some(crhs)
            } else {
                None
            };
            p2i_cand.and_then(|p2i_v| {
                let p2i_id = defining_inst_id(func, p2i_v)?;
                let p2i_inst = func.insts[p2i_id.index()];
                (p2i_inst.op == Opcode::PtrToInt)
                    .then(|| func.inst_raw_operands(&p2i_inst).first().map(|&r| ValueId::new(r)))
                    .flatten()
            })
        };
        if let Some(body_ptr) = body_ptr_cand {
            let sel_id = defining_inst_id(func, body_ptr)?;
            if func.inst_links[sel_id.index()].block != hdr {
                return None;
            }
            let sel_inst = func.insts[sel_id.index()];
            if sel_inst.op != Opcode::Select {
                return None;
            }
            let sops = func.inst_raw_operands(&sel_inst);
            if sops.len() < 3 {
                return None;
            }
            let at_end_v = ValueId::new(sops[0]);
            let st = ValueId::new(sops[1]);
            let sf = ValueId::new(sops[2]);
            let at_end_is_true = if is_const_zero_ptr(func, st) && sf == ptr_phi {
                true
            } else if st == ptr_phi && is_const_zero_ptr(func, sf) {
                false
            } else {
                return None;
            };
            let ae_id = defining_inst_id(func, at_end_v)?;
            let ae_inst = func.insts[ae_id.index()];
            if ae_inst.op != Opcode::ICmp {
                return None;
            }
            let ae_raw = ICmpPred::from_u16(ae_inst.aux)?;
            let ae_pred = if at_end_is_true {
                ae_raw
            } else {
                invert_pred(ae_raw)
            };
            if ae_pred != ICmpPred::Eq {
                return None;
            }
            let ae_ops = func.inst_raw_operands(&ae_inst);
            if ae_ops.len() < 2 {
                return None;
            }
            let ptr_end = if ValueId::new(ae_ops[0]) == ptr_phi {
                ValueId::new(ae_ops[1])
            } else if ValueId::new(ae_ops[1]) == ptr_phi {
                ValueId::new(ae_ops[0])
            } else {
                return None;
            };
            if func.value_type(ptr_end) != Some(TypeId::PTR)
                || !is_loop_invariant(func, ptr_end, loop_blocks)
            {
                return None;
            }
            // Verify `ptr_next` advances `ptr_phi` by +1 when not at end.
            let next_ok = if is_ptr_step_one(func, ptr_next, ptr_phi) {
                true
            } else if let Some(nid) = defining_inst_id(func, ptr_next) {
                let ninst = func.insts[nid.index()];
                if ninst.op == Opcode::Select {
                    let nops = func.inst_raw_operands(&ninst);
                    nops.len() >= 3
                        && ValueId::new(nops[0]) == at_end_v
                        && if at_end_is_true {
                            ValueId::new(nops[1]) == ptr_phi
                                && is_ptr_step_one(func, ValueId::new(nops[2]), ptr_phi)
                        } else {
                            is_ptr_step_one(func, ValueId::new(nops[1]), ptr_phi)
                                && ValueId::new(nops[2]) == ptr_phi
                        }
                } else {
                    false
                }
            } else {
                false
            };
            if next_ok {
                return Some((ptr_end, body_ptr));
            }
        }
    }

    // Subcase 2: direct `ptr_phi == ptr_end` (or `ptr_phi >=u ptr_end`) exit.
    let ptr_end = match exit_pred {
        ICmpPred::Eq | ICmpPred::Uge if clhs == ptr_phi => crhs,
        ICmpPred::Eq | ICmpPred::Ule if crhs == ptr_phi => clhs,
        _ => return None,
    };
    if func.value_type(ptr_end) != Some(TypeId::PTR)
        || !is_loop_invariant(func, ptr_end, loop_blocks)
        || !is_ptr_step_one(func, ptr_next, ptr_phi)
    {
        return None;
    }
    Some((ptr_end, ptr_phi))
}

fn analyze_guarded_dp_prefix_scan(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<GuardedDpPlan> {
    if !lp.children.is_empty() || lp.latches.len() != 1 || lp.blocks.len() < 2 {
        return None;
    }
    let ph = lp.preheader?;
    let hdr = lp.header;
    let latch = lp.latches[0];
    if latch == hdr || !preheader_jumps_to(func, ph, hdr) || !block_jumps_to(func, latch, hdr) {
        return None;
    }
    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();

    // 1. Parse header terminator & linear chain `hdr -> body_0 -> ... -> latch -> hdr`.
    let hdr_term_id = func.blocks[hdr.index()].last_inst;
    if hdr_term_id.is_invalid() {
        return None;
    }
    let hdr_term = func.insts[hdr_term_id.index()];
    if hdr_term.op != Opcode::Branch {
        return None;
    }
    let htops = func.inst_raw_operands(&hdr_term);
    if htops.len() < 3 {
        return None;
    }
    let hdr_cond = ValueId::new(htops[0]);
    let hdr_then = BlockId::new(htops[1]);
    let hdr_else = BlockId::new(htops[2]);
    let (body_0, exit_on_true) =
        if loop_blocks.contains(&hdr_then) && !loop_blocks.contains(&hdr_else) && hdr_then != hdr {
            (hdr_then, false)
        } else if loop_blocks.contains(&hdr_else)
            && !loop_blocks.contains(&hdr_then)
            && hdr_else != hdr
        {
            (hdr_else, true)
        } else {
            return None;
        };

    let mut chain: Vec<BlockId> = Vec::with_capacity(lp.blocks.len());
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    visited.insert(hdr);
    let mut raw_guards: Vec<(usize, ValueId, bool)> = Vec::new();
    let mut prev = hdr;
    let mut cur = body_0;

    loop {
        if !visited.insert(cur) || cfg_info.preds(cur) != [prev] {
            return None;
        }
        if func
            .block_insts(cur)
            .any(|iid| func.insts[iid.index()].op == Opcode::Phi)
        {
            return None;
        }
        let stage_idx = chain.len();
        chain.push(cur);
        if cur == latch {
            break;
        }
        let tid = func.blocks[cur.index()].last_inst;
        if tid.is_invalid() {
            return None;
        }
        let tinst = func.insts[tid.index()];
        match tinst.op {
            Opcode::Jump => {
                let next = BlockId::new(*func.inst_raw_operands(&tinst).first()?);
                if !loop_blocks.contains(&next) {
                    return None;
                }
                prev = cur;
                cur = next;
            }
            Opcode::Branch => {
                let bops = func.inst_raw_operands(&tinst);
                if bops.len() < 3 {
                    return None;
                }
                let gcond = ValueId::new(bops[0]);
                let bt = BlockId::new(bops[1]);
                let bf = BlockId::new(bops[2]);
                let (next, cold_arm, cont_on_true) =
                    if loop_blocks.contains(&bt) && !loop_blocks.contains(&bf) {
                        (bt, bf, true)
                    } else if loop_blocks.contains(&bf) && !loop_blocks.contains(&bt) {
                        (bf, bt, false)
                    } else {
                        return None;
                    };
                let cold_last = func.blocks[cold_arm.index()].last_inst;
                if cold_last.is_invalid() {
                    return None;
                }
                let cold_is_trap = match func.insts[cold_last.index()].op {
                    Opcode::Unreachable | Opcode::Trap => true,
                    Opcode::Jump => func
                        .inst_raw_operands(&func.insts[cold_last.index()])
                        .first()
                        .copied()
                        .map(BlockId::new)
                        .is_some_and(|tgt| {
                            !loop_blocks.contains(&tgt) && {
                                let tgt_last = func.blocks[tgt.index()].last_inst;
                                tgt_last.is_valid()
                                    && matches!(
                                        func.insts[tgt_last.index()].op,
                                        Opcode::Unreachable | Opcode::Trap
                                    )
                            }
                        }),
                    _ => false,
                };
                if !cold_is_trap {
                    return None;
                }
                raw_guards.push((stage_idx, gcond, cont_on_true));
                prev = cur;
                cur = next;
            }
            _ => return None,
        }
    }
    if 1 + chain.len() != lp.blocks.len() {
        return None;
    }

    // 2. Match header Phis (`EnumeratePtr` or `Counted`).
    for iid in func.block_insts(hdr) {
        if classify_inst_effect(func, &func.insts[iid.index()], None) != EffectKind::Pure {
            return None;
        }
    }
    let header_phis: Vec<InstId> = func
        .block_insts(hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if header_phis.is_empty() || header_phis.len() > 2 {
        return None;
    }

    let mut j_part: Option<(InstId, ValueId, ValueId)> = None;
    let mut ptr_part: Option<(InstId, ValueId, ValueId, ValueId)> = None;
    for &pid in &header_phis {
        let pinst = func.insts[pid.index()];
        let ty = func.value_type(pinst.result)?;
        let incs = func.phi_incomings(&pinst);
        if incs.len() != 2 {
            return None;
        }
        let mut init_v = None;
        let mut latch_v = None;
        for (p, v) in incs {
            if p == ph {
                init_v = Some(v);
            } else if p == latch {
                latch_v = Some(v);
            } else {
                return None;
            }
        }
        let (init_v, latch_v) = (init_v?, latch_v?);
        if !is_loop_invariant(func, init_v, &loop_blocks) {
            return None;
        }
        if ty == TypeId::I64 && is_add_const_one(func, latch_v, pinst.result) && j_part.is_none() {
            j_part = Some((pid, pinst.result, init_v));
        } else if ty == TypeId::PTR && ptr_part.is_none() {
            ptr_part = Some((pid, pinst.result, init_v, latch_v));
        } else {
            return None;
        }
    }
    let (j_phi_id, j_phi, j_start) = j_part?;

    let (iv, body_elem_ptr) = if let Some((ptr_phi_id, ptr_phi, ptr_start, ptr_next)) = ptr_part {
        let (ptr_end, body_ptr) = match_enumerate_ptr_header(
            func,
            hdr,
            hdr_cond,
            exit_on_true,
            ptr_phi,
            ptr_next,
            &loop_blocks,
        )?;
        (
            GuardedLoopIv::EnumeratePtr {
                j_phi_id,
                j_start,
                ptr_phi_id,
                ptr_start,
                ptr_end,
            },
            Some((body_ptr, ptr_start)),
        )
    } else {
        let cond_id = defining_inst_id(func, hdr_cond)?;
        let cond_inst = func.insts[cond_id.index()];
        if cond_inst.op != Opcode::ICmp {
            return None;
        }
        let raw_pred = ICmpPred::from_u16(cond_inst.aux)?;
        let cont_pred = if exit_on_true {
            invert_pred(raw_pred)
        } else {
            raw_pred
        };
        let cops = func.inst_raw_operands(&cond_inst);
        if cops.len() < 2 {
            return None;
        }
        let (clhs, crhs) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
        let end_val = match cont_pred {
            ICmpPred::Ult | ICmpPred::Ne if clhs == j_phi => crhs,
            ICmpPred::Ugt | ICmpPred::Ne if crhs == j_phi => clhs,
            _ => return None,
        };
        if func.value_type(end_val) != Some(TypeId::I64)
            || !is_loop_invariant(func, end_val, &loop_blocks)
        {
            return None;
        }
        (
            GuardedLoopIv::Counted {
                j_phi_id,
                j_start,
                end_val,
            },
            None,
        )
    };

    // 3. Audit effects across `chain`, locate the single Store in `latch`, and collect invariant loads.
    let mut store_id: Option<InstId> = None;
    let mut store_order: (usize, usize) = (usize::MAX, usize::MAX);
    let mut inst_order: FxHashMap<InstId, (usize, usize)> = FxHashMap::default();
    let mut inv_loads_map: FxHashMap<ValueId, InvLoadInfo> = FxHashMap::default();
    let mut inv_loads_list: Vec<InvLoadInfo> = Vec::new();
    let mut total_insts: u32 = func.block_insts(hdr).count() as u32;

    for (stage_idx, &bb) in chain.iter().enumerate() {
        for (pos, iid) in func.block_insts(bb).enumerate() {
            total_insts = total_insts.saturating_add(1);
            inst_order.insert(iid, (stage_idx, pos));
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::Store => {
                    if bb != latch
                        || inst.flags.contains(InstFlags::VOLATILE)
                        || store_id.is_some()
                    {
                        return None;
                    }
                    store_id = Some(iid);
                    store_order = (stage_idx, pos);
                }
                Opcode::Load => {
                    if inst.flags.contains(InstFlags::VOLATILE) {
                        return None;
                    }
                    let lops = func.inst_raw_operands(&inst);
                    if lops.len() < 2 {
                        return None;
                    }
                    let ptr = ValueId::new(lops[0]);
                    let align = lops[1];
                    if is_loop_invariant(func, ptr, &loop_blocks)
                        && let Some(ty) = func.value_type(inst.result)
                        && let Some(byte_size) = scalar_byte_size(ty)
                    {
                        let info = InvLoadInfo {
                            orig_val: inst.result,
                            ptr,
                            ty,
                            align,
                            byte_size,
                            stage_idx,
                        };
                        inv_loads_map.insert(inst.result, info);
                        inv_loads_list.push(info);
                    }
                }
                _ => {
                    if classify_inst_effect(func, &inst, None) != EffectKind::Pure {
                        return None;
                    }
                }
            }
        }
    }

    // Check SizeBudget gate before deeper analysis.
    let tier = cold_tiers.tier(hdr);
    let orig_est_bytes = total_insts.saturating_mul(cfg.target.avg_inst_bytes);
    let new_est_bytes =
        orig_est_bytes.saturating_add(72u32.saturating_mul(cfg.target.avg_inst_bytes));
    if !allow_loop_expansion(cfg.level, tier, orig_est_bytes, new_est_bytes) {
        return None;
    }

    let store_iid = store_id?;
    let store_inst = func.insts[store_iid.index()];
    let sops = func.inst_raw_operands(&store_inst);
    if sops.len() < 3 {
        return None;
    }
    let dp_ptr = ValueId::new(sops[0]);
    let dp_val = ValueId::new(sops[1]);
    let store_align = sops[2];
    if func.value_type(dp_val) != Some(TypeId::I32) {
        return None;
    }

    // 4. Parse all stage bounds guards.
    let mut guards: Vec<StageGuard> = Vec::with_capacity(raw_guards.len());
    for (stage_idx, gcond, cont_on_true) in raw_guards {
        let gid = defining_inst_id(func, gcond)?;
        let &(def_stage, _) = inst_order.get(&gid)?;
        if def_stage > stage_idx {
            return None;
        }
        let ginst = func.insts[gid.index()];
        if ginst.op != Opcode::ICmp {
            return None;
        }
        let raw_pred = ICmpPred::from_u16(ginst.aux)?;
        let pred = if cont_on_true {
            raw_pred
        } else {
            invert_pred(raw_pred)
        };
        let gops = func.inst_raw_operands(&ginst);
        if gops.len() < 2 {
            return None;
        }
        let (glhs, grhs) = (ValueId::new(gops[0]), ValueId::new(gops[1]));
        let (idx_v, lim_v, inclusive) = match pred {
            ICmpPred::Ult => (glhs, grhs, false),
            ICmpPred::Ugt => (grhs, glhs, false),
            ICmpPred::Ule => (glhs, grhs, true),
            ICmpPred::Uge => (grhs, glhs, true),
            _ => return None,
        };
        let idx_add = match_iv_plus_nonneg_const(func, idx_v, j_phi)?;
        let lim_ok = is_loop_invariant(func, lim_v, &loop_blocks)
            || inv_loads_map
                .get(&lim_v)
                .is_some_and(|il| il.stage_idx <= stage_idx);
        if !lim_ok || func.value_type(lim_v) != Some(TypeId::I64) {
            return None;
        }
        guards.push(StageGuard {
            stage_idx,
            idx_add,
            limit: lim_v,
            inclusive,
        });
    }

    // 5. Match store address `dp_base + (j * 4 + dp_const_byte_off)` and flatten UMin tree.
    let (dp_base, dp_const_byte_off) =
        match_guarded_affine_addr(func, dp_ptr, j_phi, 4, &loop_blocks, &inv_loads_map)?;

    let mut leaves: Vec<ValueId> = Vec::new();
    flatten_umin_leaves(func, dp_val, &loop_blocks, 0, &mut leaves);
    if leaves.len() < 2 {
        return None;
    }

    // Locate the unique carry leaf `prev_dp_load + c_left` (wrapping, NUW, or saturating).
    let mut carry_hit: Option<(usize, ValueId, u32, u32)> = None;
    for (li, &leaf) in leaves.iter().enumerate() {
        let Some((src_v, c_left)) = match_guarded_carry_add(func, leaf, &loop_blocks) else {
            continue;
        };
        let Some(lid) = defining_inst_id(func, src_v) else {
            continue;
        };
        let Some(&l_ord) = inst_order.get(&lid) else {
            continue;
        };
        if l_ord >= store_order {
            continue;
        }
        let linst = func.insts[lid.index()];
        if linst.op != Opcode::Load || linst.flags.contains(InstFlags::VOLATILE) {
            continue;
        }
        let lops = func.inst_raw_operands(&linst);
        if lops.len() < 2 {
            continue;
        }
        let lptr = ValueId::new(lops[0]);
        let lalign = lops[1];
        let Some((lbase, loff)) =
            match_guarded_affine_addr(func, lptr, j_phi, 4, &loop_blocks, &inv_loads_map)
        else {
            continue;
        };
        if lbase == dp_base && Some(loff) == dp_const_byte_off.checked_sub(4) {
            if carry_hit.is_some() {
                return None;
            }
            carry_hit = Some((li, src_v, c_left, lalign));
        }
    }
    let (carry_leaf_idx, prev_dp_val, c_left, carry_align) = carry_hit?;

    // 6. Build `GuardedVecExpr` for all non-carry leaves and combine with `UMin`.
    let builder = GuardedExprBuilder {
        func,
        loop_blocks: &loop_blocks,
        inst_order: &inst_order,
        store_order,
        inv_loads: &inv_loads_map,
        j_phi,
        body_elem_ptr,
        dp_base,
        dp_const_byte_off,
        prev_dp_val,
        dp_val,
    };
    let mut a_expr: Option<GuardedVecExpr> = None;
    for (li, &leaf) in leaves.iter().enumerate() {
        if li == carry_leaf_idx {
            continue;
        }
        let expr = builder.build(leaf, 0)?;
        a_expr = Some(match a_expr {
            None => expr,
            Some(prev_e) => GuardedVecExpr::UMin(Box::new(prev_e), Box::new(expr)),
        });
    }
    let a_expr = a_expr?;

    // 7. Verify no value defined inside `chain` is used in any non-cold block outside the loop.
    let mut cold_exits: FxHashSet<BlockId> = FxHashSet::default();
    for &bb in &chain {
        let tid = func.blocks[bb.index()].last_inst;
        if tid.is_valid() && func.insts[tid.index()].op == Opcode::Branch {
            let bops = func.inst_raw_operands(&func.insts[tid.index()]);
            for &raw_t in &bops[1..3] {
                let target = BlockId::new(raw_t);
                if !loop_blocks.contains(&target) {
                    cold_exits.insert(target);
                }
            }
        }
    }
    let chain_set: FxHashSet<BlockId> = chain.iter().copied().collect();
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        if loop_blocks.contains(&bb) || cold_exits.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            for u in crate::passes::util::inst_value_uses(func, &func.insts[iid.index()]) {
                if let Some(uid) = defining_inst_id(func, u)
                    && chain_set.contains(&func.inst_links[uid.index()].block)
                {
                    return None;
                }
            }
        }
    }

    // Keep only invariant loads actually referenced by guards, dp_base, or a_expr.
    let mut needed_inv: FxHashSet<ValueId> = FxHashSet::default();
    if inv_loads_map.contains_key(&dp_base) {
        needed_inv.insert(dp_base);
    }
    for g in &guards {
        if inv_loads_map.contains_key(&g.limit) {
            needed_inv.insert(g.limit);
        }
    }
    collect_expr_inv_vals(&a_expr, &inv_loads_map, &mut needed_inv);
    let inv_loads: Vec<InvLoadInfo> = inv_loads_list
        .into_iter()
        .filter(|il| needed_inv.contains(&il.orig_val))
        .collect();

    Some(GuardedDpPlan {
        ph,
        hdr,
        chain_len: chain.len(),
        iv,
        inv_loads,
        guards,
        dp_base,
        dp_const_byte_off,
        store_align,
        carry_align,
        c_left,
        a_expr,
    })
}

fn flatten_umin_leaves(
    func: &Function,
    v: ValueId,
    loop_blocks: &FxHashSet<BlockId>,
    depth: u32,
    out: &mut Vec<ValueId>,
) {
    if depth < 8
        && let Some(id) = defining_inst_id(func, v)
        && loop_blocks.contains(&func.inst_links[id.index()].block)
        && let Some((MinMaxKind::UMin, a, b)) = match_min_max_vals(func, id)
    {
        flatten_umin_leaves(func, a, loop_blocks, depth + 1, out);
        flatten_umin_leaves(func, b, loop_blocks, depth + 1, out);
        return;
    }
    out.push(v);
}

fn match_guarded_carry_add(
    func: &Function,
    val: ValueId,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<(ValueId, u32)> {
    let id = defining_inst_id(func, val)?;
    if !loop_blocks.contains(&func.inst_links[id.index()].block) {
        return None;
    }
    let inst = func.insts[id.index()];
    let (src, c_bits) = if inst.op == Opcode::Add {
        let ops = func.inst_raw_operands(&inst);
        if ops.len() < 2 {
            return None;
        }
        let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
        if let Some((c, _)) = const_int_of(func, b) {
            (a, c)
        } else if let Some((c, _)) = const_int_of(func, a) {
            (b, c)
        } else {
            return None;
        }
    } else if inst.op == Opcode::Select
        && let Some((a, b, false)) = match_scalar_sat_add(func, id, TypeId::I32)
    {
        if let Some((c, _)) = const_int_of(func, b) {
            (a, c)
        } else if let Some((c, _)) = const_int_of(func, a) {
            (b, c)
        } else {
            return None;
        }
    } else {
        return None;
    };
    let c32 = u32::try_from(mask_bits(c_bits, 32)).ok()?;
    if c32 <= 1_000_000 {
        Some((src, c32))
    } else {
        None
    }
}

struct GuardedExprBuilder<'a> {
    func: &'a Function,
    loop_blocks: &'a FxHashSet<BlockId>,
    inst_order: &'a FxHashMap<InstId, (usize, usize)>,
    store_order: (usize, usize),
    inv_loads: &'a FxHashMap<ValueId, InvLoadInfo>,
    j_phi: ValueId,
    body_elem_ptr: Option<(ValueId, ValueId)>,
    dp_base: ValueId,
    dp_const_byte_off: i64,
    prev_dp_val: ValueId,
    dp_val: ValueId,
}

impl GuardedExprBuilder<'_> {
    fn is_eff_inv(&self, v: ValueId) -> bool {
        is_loop_invariant(self.func, v, self.loop_blocks) || self.inv_loads.contains_key(&v)
    }

    fn match_byte_load_addr(&self, load_val: ValueId) -> Option<ByteAddrBase> {
        let lid = defining_inst_id(self.func, load_val)?;
        let &ord = self.inst_order.get(&lid)?;
        if ord >= self.store_order {
            return None;
        }
        let linst = self.func.insts[lid.index()];
        if linst.op != Opcode::Load
            || linst.flags.contains(InstFlags::VOLATILE)
            || self.func.value_type(load_val) != Some(TypeId::I8)
        {
            return None;
        }
        let ptr = ValueId::new(*self.func.inst_raw_operands(&linst).first()?);
        if let Some((body_ptr, ptr_start)) = self.body_elem_ptr
            && let Some(const_off) = match_ptr_const_offset(self.func, ptr, body_ptr)
        {
            return Some(ByteAddrBase::IterPtr {
                ptr_start,
                const_off,
            });
        }
        let (base, const_off) =
            match_guarded_affine_addr(self.func, ptr, self.j_phi, 1, self.loop_blocks, self.inv_loads)?;
        Some(ByteAddrBase::Indexed { base, const_off })
    }

    fn build(&self, v: ValueId, depth: u32) -> Option<GuardedVecExpr> {
        if depth > 12 || v == self.prev_dp_val || v == self.dp_val || v == self.j_phi {
            return None;
        }
        if self.func.value_type(v) != Some(TypeId::I32) {
            return None;
        }
        if let Some((bits, _)) = const_int_of(self.func, v) {
            return Some(GuardedVecExpr::ConstSplat(mask_bits(bits, 32) as u32));
        }
        if self.is_eff_inv(v) {
            return Some(GuardedVecExpr::Splat(v));
        }
        let id = defining_inst_id(self.func, v)?;
        let &ord = self.inst_order.get(&id)?;
        let inst = self.func.insts[id.index()];
        let ops = self.func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Load if ops.len() >= 2 && !inst.flags.contains(InstFlags::VOLATILE) => {
                if ord >= self.store_order {
                    return None;
                }
                let ptr = ValueId::new(ops[0]);
                let align = ops[1];
                let (base, const_byte_off) = match_guarded_affine_addr(
                    self.func,
                    ptr,
                    self.j_phi,
                    4,
                    self.loop_blocks,
                    self.inv_loads,
                )?;
                // Allow reading `dp_old[j]` at exact same offset; reject arbitrary same-base offsets.
                if base == self.dp_base && const_byte_off != self.dp_const_byte_off {
                    return None;
                }
                Some(GuardedVecExpr::LoadI32 {
                    base,
                    const_byte_off,
                    align,
                })
            }
            Opcode::ZExt if ops.len() == 1 => {
                // Match `zext(icmp(pred, load.i8(b_ptr), inv_i8)) -> i32`.
                let src = ValueId::new(ops[0]);
                if self.func.value_type(src) != Some(TypeId::I1) {
                    return None;
                }
                let cid = defining_inst_id(self.func, src)?;
                if !self.inst_order.contains_key(&cid) {
                    return None;
                }
                let cinst = self.func.insts[cid.index()];
                if cinst.op != Opcode::ICmp {
                    return None;
                }
                let pred = ICmpPred::from_u16(cinst.aux)?;
                let cops = self.func.inst_raw_operands(&cinst);
                if cops.len() < 2 {
                    return None;
                }
                let (clhs, crhs) = (ValueId::new(cops[0]), ValueId::new(cops[1]));
                if self.func.value_type(clhs) != Some(TypeId::I8)
                    || self.func.value_type(crhs) != Some(TypeId::I8)
                {
                    return None;
                }
                if let Some(byte_addr) = self.match_byte_load_addr(clhs)
                    && self.is_eff_inv(crhs)
                {
                    return Some(GuardedVecExpr::ByteCmpZExt {
                        pred,
                        byte_addr,
                        cmp_byte: crhs,
                        byte_on_lhs: true,
                    });
                }
                if let Some(byte_addr) = self.match_byte_load_addr(crhs)
                    && self.is_eff_inv(clhs)
                {
                    return Some(GuardedVecExpr::ByteCmpZExt {
                        pred,
                        byte_addr,
                        cmp_byte: clhs,
                        byte_on_lhs: false,
                    });
                }
                None
            }
            Opcode::Neg | Opcode::Not if ops.len() == 1 => {
                let x = self.build(ValueId::new(ops[0]), depth + 1)?;
                Some(GuardedVecExpr::Unary {
                    op: inst.op,
                    x: Box::new(x),
                })
            }
            Opcode::Add | Opcode::Sub | Opcode::Mul | Opcode::And | Opcode::Or | Opcode::Xor
                if ops.len() >= 2 =>
            {
                let lhs = self.build(ValueId::new(ops[0]), depth + 1)?;
                let rhs = self.build(ValueId::new(ops[1]), depth + 1)?;
                Some(GuardedVecExpr::Binary {
                    op: inst.op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                })
            }
            Opcode::Select if ops.len() >= 3 => {
                if let Some((a, b, false)) = match_scalar_sat_add(self.func, id, TypeId::I32) {
                    let lhs = self.build(a, depth + 1)?;
                    let rhs = self.build(b, depth + 1)?;
                    return Some(GuardedVecExpr::Binary {
                        op: Opcode::VecAddSatU,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    });
                }
                if let Some((MinMaxKind::UMin, a, b)) = match_min_max_vals(self.func, id) {
                    let lhs = self.build(a, depth + 1)?;
                    let rhs = self.build(b, depth + 1)?;
                    return Some(GuardedVecExpr::UMin(Box::new(lhs), Box::new(rhs)));
                }
                let cond_v = ValueId::new(ops[0]);
                let cmp_id = defining_inst_id(self.func, cond_v)?;
                let cmp = self.func.insts[cmp_id.index()];
                if cmp.op != Opcode::ICmp {
                    return None;
                }
                let pred = ICmpPred::from_u16(cmp.aux)?;
                let cops = self.func.inst_raw_operands(&cmp);
                if cops.len() < 2 {
                    return None;
                }
                let cmp_lhs = self.build(ValueId::new(cops[0]), depth + 1)?;
                let cmp_rhs = self.build(ValueId::new(cops[1]), depth + 1)?;
                let true_val = self.build(ValueId::new(ops[1]), depth + 1)?;
                let false_val = self.build(ValueId::new(ops[2]), depth + 1)?;
                Some(GuardedVecExpr::CmpSelect {
                    pred,
                    cmp_lhs: Box::new(cmp_lhs),
                    cmp_rhs: Box::new(cmp_rhs),
                    true_val: Box::new(true_val),
                    false_val: Box::new(false_val),
                })
            }
            _ => None,
        }
    }
}

fn collect_expr_inv_vals(
    expr: &GuardedVecExpr,
    inv_loads: &FxHashMap<ValueId, InvLoadInfo>,
    out: &mut FxHashSet<ValueId>,
) {
    match expr {
        GuardedVecExpr::ConstSplat(_) => {}
        GuardedVecExpr::Splat(v) => {
            if inv_loads.contains_key(v) {
                out.insert(*v);
            }
        }
        GuardedVecExpr::LoadI32 { base, .. } => {
            if inv_loads.contains_key(base) {
                out.insert(*base);
            }
        }
        GuardedVecExpr::ByteCmpZExt {
            byte_addr,
            cmp_byte,
            ..
        } => {
            if let ByteAddrBase::Indexed { base, .. } = byte_addr
                && inv_loads.contains_key(base)
            {
                out.insert(*base);
            }
            if inv_loads.contains_key(cmp_byte) {
                out.insert(*cmp_byte);
            }
        }
        GuardedVecExpr::Unary { x, .. } => collect_expr_inv_vals(x, inv_loads, out),
        GuardedVecExpr::Binary { lhs, rhs, .. } | GuardedVecExpr::UMin(lhs, rhs) => {
            collect_expr_inv_vals(lhs, inv_loads, out);
            collect_expr_inv_vals(rhs, inv_loads, out);
        }
        GuardedVecExpr::CmpSelect {
            cmp_lhs,
            cmp_rhs,
            true_val,
            false_val,
            ..
        } => {
            collect_expr_inv_vals(cmp_lhs, inv_loads, out);
            collect_expr_inv_vals(cmp_rhs, inv_loads, out);
            collect_expr_inv_vals(true_val, inv_loads, out);
            collect_expr_inv_vals(false_val, inv_loads, out);
        }
    }
}

fn collect_expr_loads(
    expr: &GuardedVecExpr,
    i32_loads: &mut Vec<(ValueId, i64, u32)>,
    byte_loads: &mut Vec<ByteAddrBase>,
) {
    match expr {
        GuardedVecExpr::ConstSplat(_) | GuardedVecExpr::Splat(_) => {}
        GuardedVecExpr::LoadI32 {
            base,
            const_byte_off,
            align,
        } => {
            if !i32_loads
                .iter()
                .any(|&(b, o, _)| b == *base && o == *const_byte_off)
            {
                i32_loads.push((*base, *const_byte_off, *align));
            }
        }
        GuardedVecExpr::ByteCmpZExt { byte_addr, .. } => {
            if !byte_loads.contains(byte_addr) {
                byte_loads.push(*byte_addr);
            }
        }
        GuardedVecExpr::Unary { x, .. } => collect_expr_loads(x, i32_loads, byte_loads),
        GuardedVecExpr::Binary { lhs, rhs, .. } | GuardedVecExpr::UMin(lhs, rhs) => {
            collect_expr_loads(lhs, i32_loads, byte_loads);
            collect_expr_loads(rhs, i32_loads, byte_loads);
        }
        GuardedVecExpr::CmpSelect {
            cmp_lhs,
            cmp_rhs,
            true_val,
            false_val,
            ..
        } => {
            collect_expr_loads(cmp_lhs, i32_loads, byte_loads);
            collect_expr_loads(cmp_rhs, i32_loads, byte_loads);
            collect_expr_loads(true_val, i32_loads, byte_loads);
            collect_expr_loads(false_val, i32_loads, byte_loads);
        }
    }
}

fn emit_hillis_steele_4(
    em: &mut BlockEmitter<'_>,
    mut v: ValueId,
    pad_vec: ValueId,
    step1_vec: ValueId,
    step2_vec: ValueId,
    use_signed_fast: bool,
) -> ValueId {
    let add_op = if use_signed_fast {
        Opcode::Add
    } else {
        Opcode::VecAddSatU
    };
    let cmp_pred = if use_signed_fast {
        ICmpPred::Slt
    } else {
        ICmpPred::Ult
    };
    // Step d = 1: ext.16b(pad, v, #12) -> add/uqadd.4s -> smin/umin.4s
    let sh1 = em.vec_shuffle(pad_vec, v, &[3, 4, 5, 6]);
    let add1 = em.binop(add_op, InstFlags::NONE, sh1, step1_vec);
    let m1 = em.icmp(cmp_pred, v, add1, TypeId::V128_I32);
    v = em.vec_select(m1, v, add1);
    // Step d = 2: ext.16b(pad, v, #8) -> add/uqadd.4s -> smin/umin.4s
    let sh2 = em.vec_shuffle(pad_vec, v, &[2, 3, 4, 5]);
    let add2 = em.binop(add_op, InstFlags::NONE, sh2, step2_vec);
    let m2 = em.icmp(cmp_pred, v, add2, TypeId::V128_I32);
    em.vec_select(m2, v, add2)
}

fn clamp_u32_to_cap(
    em: &mut BlockEmitter<'_>,
    v: ValueId,
    cap_v: ValueId,
    zero_v32: ValueId,
    use_sse41: bool,
) -> ValueId {
    if use_sse41 {
        let m = em.icmp(ICmpPred::Ult, v, cap_v, TypeId::V128_I32);
        em.vec_select(m, v, cap_v)
    } else {
        // Pure SSE2 without constant-pool sign bias: `oob = (v <s 0) | (v >s cap)`.
        let is_neg = em.icmp(ICmpPred::Slt, v, zero_v32, TypeId::V128_I32);
        let is_gt = em.icmp(ICmpPred::Sgt, v, cap_v, TypeId::V128_I32);
        let oob = em.binop(Opcode::Or, InstFlags::NONE, is_neg, is_gt);
        em.vec_select(oob, cap_v, v)
    }
}

fn emit_byte_cmp_cost(
    em: &mut BlockEmitter<'_>,
    pred: ICmpPred,
    byte_vec: ValueId,
    cmp_splat: ValueId,
    byte_on_lhs: bool,
    ones_v32: ValueId,
    zero_v32: ValueId,
) -> ValueId {
    match pred {
        ICmpPred::Ne => {
            // `eq = cmeq.4s(b, a)` is `-1` on equal, `0` on unequal; `1 + eq` is `0` / `1`.
            let eq = em.icmp(ICmpPred::Eq, byte_vec, cmp_splat, TypeId::V128_I32);
            em.binop(Opcode::Add, InstFlags::NONE, ones_v32, eq)
        }
        ICmpPred::Eq => {
            // `0 - eq` is `1` on equal, `0` on unequal.
            let eq = em.icmp(ICmpPred::Eq, byte_vec, cmp_splat, TypeId::V128_I32);
            em.binop(Opcode::Sub, InstFlags::NONE, zero_v32, eq)
        }
        other => {
            let (l, r) = if byte_on_lhs {
                (byte_vec, cmp_splat)
            } else {
                (cmp_splat, byte_vec)
            };
            let m = em.icmp(other, l, r, TypeId::V128_I32);
            em.binop(Opcode::And, InstFlags::NONE, m, ones_v32)
        }
    }
}

struct GuardedEmitEnv<'a> {
    inv_map: &'a FxHashMap<ValueId, ValueId>,
    splat_i32: &'a FxHashMap<ValueId, ValueId>,
    const_i32: &'a FxHashMap<u32, ValueId>,
    cmp_byte_splat: &'a FxHashMap<ValueId, ValueId>,
    loaded_i32: &'a FxHashMap<(ValueId, i64), ValueId>,
    loaded_bytes: &'a FxHashMap<ByteAddrBase, ValueId>,
    ones_v32: ValueId,
    zero_v32: ValueId,
}

fn emit_guarded_expr_half(
    em: &mut BlockEmitter<'_>,
    expr: &GuardedVecExpr,
    env: &GuardedEmitEnv<'_>,
) -> ValueId {
    match expr {
        GuardedVecExpr::ConstSplat(c) => env.const_i32[c],
        GuardedVecExpr::Splat(v) => {
            let resolved = env.inv_map.get(v).copied().unwrap_or(*v);
            env.splat_i32[&resolved]
        }
        GuardedVecExpr::LoadI32 {
            base,
            const_byte_off,
            ..
        } => env.loaded_i32[&(*base, *const_byte_off)],
        GuardedVecExpr::ByteCmpZExt {
            pred,
            byte_addr,
            cmp_byte,
            byte_on_lhs,
        } => {
            let bvec = env.loaded_bytes[byte_addr];
            let resolved = env.inv_map.get(cmp_byte).copied().unwrap_or(*cmp_byte);
            let csplat = env.cmp_byte_splat[&resolved];
            emit_byte_cmp_cost(
                em,
                *pred,
                bvec,
                csplat,
                *byte_on_lhs,
                env.ones_v32,
                env.zero_v32,
            )
        }
        GuardedVecExpr::Unary { op, x } => {
            let vx = emit_guarded_expr_half(em, x, env);
            em.unop(*op, InstFlags::NONE, vx)
        }
        GuardedVecExpr::Binary { op, lhs, rhs } => {
            let vl = emit_guarded_expr_half(em, lhs, env);
            let vr = emit_guarded_expr_half(em, rhs, env);
            em.binop(*op, InstFlags::NONE, vl, vr)
        }
        GuardedVecExpr::UMin(lhs, rhs) => {
            let vl = emit_guarded_expr_half(em, lhs, env);
            let vr = emit_guarded_expr_half(em, rhs, env);
            let m = em.icmp(ICmpPred::Ult, vl, vr, TypeId::V128_I32);
            em.vec_select(m, vl, vr)
        }
        GuardedVecExpr::CmpSelect {
            pred,
            cmp_lhs,
            cmp_rhs,
            true_val,
            false_val,
        } => {
            let cl = emit_guarded_expr_half(em, cmp_lhs, env);
            let cr = emit_guarded_expr_half(em, cmp_rhs, env);
            let tv = emit_guarded_expr_half(em, true_val, env);
            let fv = emit_guarded_expr_half(em, false_val, env);
            let m = em.icmp(*pred, cl, cr, TypeId::V128_I32);
            em.vec_select(m, tv, fv)
        }
    }
}

fn hoist_guarded_expr_splats(
    em: &mut BlockEmitter<'_>,
    expr: &GuardedVecExpr,
    inv_map: &FxHashMap<ValueId, ValueId>,
    splat_i32: &mut FxHashMap<ValueId, ValueId>,
    const_i32: &mut FxHashMap<u32, ValueId>,
    cmp_byte_splat: &mut FxHashMap<ValueId, ValueId>,
) {
    match expr {
        GuardedVecExpr::ConstSplat(c) => {
            const_i32
                .entry(*c)
                .or_insert_with(|| em.const_vec_splat_int(TypeId::V128_I32, 4, u128::from(*c)));
        }
        GuardedVecExpr::Splat(v) => {
            let resolved = inv_map.get(v).copied().unwrap_or(*v);
            splat_i32
                .entry(resolved)
                .or_insert_with(|| em.vec_splat(resolved, TypeId::V128_I32));
        }
        GuardedVecExpr::LoadI32 { .. } => {}
        GuardedVecExpr::ByteCmpZExt { cmp_byte, .. } => {
            let resolved = inv_map.get(cmp_byte).copied().unwrap_or(*cmp_byte);
            cmp_byte_splat.entry(resolved).or_insert_with(|| {
                let z = em.cast(Opcode::ZExt, resolved, TypeId::I32);
                em.vec_splat(z, TypeId::V128_I32)
            });
        }
        GuardedVecExpr::Unary { x, .. } => {
            hoist_guarded_expr_splats(em, x, inv_map, splat_i32, const_i32, cmp_byte_splat);
        }
        GuardedVecExpr::Binary { lhs, rhs, .. } | GuardedVecExpr::UMin(lhs, rhs) => {
            hoist_guarded_expr_splats(em, lhs, inv_map, splat_i32, const_i32, cmp_byte_splat);
            hoist_guarded_expr_splats(em, rhs, inv_map, splat_i32, const_i32, cmp_byte_splat);
        }
        GuardedVecExpr::CmpSelect {
            cmp_lhs,
            cmp_rhs,
            true_val,
            false_val,
            ..
        } => {
            hoist_guarded_expr_splats(em, cmp_lhs, inv_map, splat_i32, const_i32, cmp_byte_splat);
            hoist_guarded_expr_splats(em, cmp_rhs, inv_map, splat_i32, const_i32, cmp_byte_splat);
            hoist_guarded_expr_splats(em, true_val, inv_map, splat_i32, const_i32, cmp_byte_splat);
            hoist_guarded_expr_splats(em, false_val, inv_map, splat_i32, const_i32, cmp_byte_splat);
        }
    }
}

fn emit_disjoint_check(
    em: &mut BlockEmitter<'_>,
    w_lo: ValueId,
    w_hi: ValueId,
    r_lo: ValueId,
    r_hi: ValueId,
) -> ValueId {
    let no_wrap = em.icmp(ICmpPred::Ule, r_lo, r_hi, TypeId::I1);
    let w_before_r = em.icmp(ICmpPred::Ule, w_hi, r_lo, TypeId::I1);
    let r_before_w = em.icmp(ICmpPred::Ule, r_hi, w_lo, TypeId::I1);
    let disj = em.binop(Opcode::Or, InstFlags::NONE, w_before_r, r_before_w);
    em.binop(Opcode::And, InstFlags::NONE, no_wrap, disj)
}

fn emit_hillis_steele_8_i16(
    em: &mut BlockEmitter<'_>,
    mut v: ValueId,
    pad_vec: ValueId,
    step1_vec: ValueId,
    step2_vec: ValueId,
    step4_vec: ValueId,
) -> ValueId {
    // Step d = 1: palignr(v, pad, 14) -> paddw -> pminsw
    let sh1 = em.vec_shuffle(pad_vec, v, &[7, 8, 9, 10, 11, 12, 13, 14]);
    let add1 = em.binop(Opcode::Add, InstFlags::NONE, sh1, step1_vec);
    let m1 = em.icmp(ICmpPred::Slt, v, add1, TypeId::V128_I16);
    v = em.vec_select(m1, v, add1);
    // Step d = 2: palignr(v, pad, 12) -> paddw -> pminsw
    let sh2 = em.vec_shuffle(pad_vec, v, &[6, 7, 8, 9, 10, 11, 12, 13]);
    let add2 = em.binop(Opcode::Add, InstFlags::NONE, sh2, step2_vec);
    let m2 = em.icmp(ICmpPred::Slt, v, add2, TypeId::V128_I16);
    v = em.vec_select(m2, v, add2);
    // Step d = 4: palignr(v, pad, 8) -> paddw -> pminsw
    let sh4 = em.vec_shuffle(pad_vec, v, &[4, 5, 6, 7, 8, 9, 10, 11]);
    let add4 = em.binop(Opcode::Add, InstFlags::NONE, sh4, step4_vec);
    let m4 = em.icmp(ICmpPred::Slt, v, add4, TypeId::V128_I16);
    em.vec_select(m4, v, add4)
}

fn emit_hillis_steele_8_v256(
    em: &mut BlockEmitter<'_>,
    mut v: ValueId,
    pad_vec: ValueId,
    (step1_vec, step2_vec): (ValueId, ValueId),
    mid_ramp_vec: ValueId,
    idx3_vec: ValueId,
    use_signed_fast: bool,
) -> ValueId {
    let add_op = if use_signed_fast { Opcode::Add } else { Opcode::VecAddSatU };
    let cmp_pred = if use_signed_fast { ICmpPred::Slt } else { ICmpPred::Ult };
    // Step d = 1 (in-lane per 128-bit half): vpalignr(v, pad, 12) -> vpaddd -> vpminsd
    let sh1 = em.vec_shuffle(pad_vec, v, &[3, 8, 9, 10, 7, 12, 13, 14]);
    let add1 = em.binop(add_op, InstFlags::NONE, sh1, step1_vec);
    let m1 = em.icmp(cmp_pred, v, add1, TypeId::V256_I32);
    v = em.vec_select(m1, v, add1);
    // Step d = 2 (in-lane per 128-bit half): vpalignr(v, pad, 8) -> vpaddd -> vpminsd
    let sh2 = em.vec_shuffle(pad_vec, v, &[2, 3, 8, 9, 6, 7, 12, 13]);
    let add2 = em.binop(add_op, InstFlags::NONE, sh2, step2_vec);
    let m2 = em.icmp(cmp_pred, v, add2, TypeId::V256_I32);
    v = em.vec_select(m2, v, add2);
    // Step d = 4 (cross-128-bit-lane merge): hoisted-index `vpermd` lane 3 -> add mid_ramp -> blend -> vpminsd.
    let v3_all = em.vec_swizzle(v, idx3_vec);
    let mid_add = em.binop(add_op, InstFlags::NONE, v3_all, mid_ramp_vec);
    let mid_cand = em.vec_shuffle(pad_vec, mid_add, &[0, 1, 2, 3, 12, 13, 14, 15]);
    let m4 = em.icmp(cmp_pred, v, mid_cand, TypeId::V256_I32);
    em.vec_select(m4, v, mid_cand)
}

fn clamp_u32_to_cap_v256(em: &mut BlockEmitter<'_>, v: ValueId, cap_v: ValueId) -> ValueId {
    let m = em.icmp(ICmpPred::Ult, v, cap_v, TypeId::V256_I32);
    em.vec_select(m, v, cap_v)
}

fn emit_byte_cmp_cost_v256(
    em: &mut BlockEmitter<'_>,
    pred: ICmpPred,
    byte_vec: ValueId,
    cmp_splat: ValueId,
    byte_on_lhs: bool,
    ones_v256: ValueId,
    zero_v256: ValueId,
) -> ValueId {
    match pred {
        ICmpPred::Ne => {
            let eq = em.icmp(ICmpPred::Eq, byte_vec, cmp_splat, TypeId::V256_I32);
            em.binop(Opcode::Add, InstFlags::NONE, ones_v256, eq)
        }
        ICmpPred::Eq => {
            let eq = em.icmp(ICmpPred::Eq, byte_vec, cmp_splat, TypeId::V256_I32);
            em.binop(Opcode::Sub, InstFlags::NONE, zero_v256, eq)
        }
        other => {
            let (l, r) = if byte_on_lhs {
                (byte_vec, cmp_splat)
            } else {
                (cmp_splat, byte_vec)
            };
            let m = em.icmp(other, l, r, TypeId::V256_I32);
            em.binop(Opcode::And, InstFlags::NONE, m, ones_v256)
        }
    }
}

fn emit_guarded_expr_v256(
    em: &mut BlockEmitter<'_>,
    expr: &GuardedVecExpr,
    env: &GuardedEmitEnv<'_>,
) -> ValueId {
    match expr {
        GuardedVecExpr::ConstSplat(c) => env.const_i32[c],
        GuardedVecExpr::Splat(v) => {
            let resolved = env.inv_map.get(v).copied().unwrap_or(*v);
            env.splat_i32[&resolved]
        }
        GuardedVecExpr::LoadI32 {
            base,
            const_byte_off,
            ..
        } => env.loaded_i32[&(*base, *const_byte_off)],
        GuardedVecExpr::ByteCmpZExt {
            pred,
            byte_addr,
            cmp_byte,
            byte_on_lhs,
        } => {
            let bvec = env.loaded_bytes[byte_addr];
            let resolved = env.inv_map.get(cmp_byte).copied().unwrap_or(*cmp_byte);
            let csplat = env.cmp_byte_splat[&resolved];
            emit_byte_cmp_cost_v256(
                em,
                *pred,
                bvec,
                csplat,
                *byte_on_lhs,
                env.ones_v32,
                env.zero_v32,
            )
        }
        GuardedVecExpr::Unary { op, x } => {
            let vx = emit_guarded_expr_v256(em, x, env);
            em.unop(*op, InstFlags::NONE, vx)
        }
        GuardedVecExpr::Binary { op, lhs, rhs } => {
            let vl = emit_guarded_expr_v256(em, lhs, env);
            let vr = emit_guarded_expr_v256(em, rhs, env);
            em.binop(*op, InstFlags::NONE, vl, vr)
        }
        GuardedVecExpr::UMin(lhs, rhs) => {
            let vl = emit_guarded_expr_v256(em, lhs, env);
            let vr = emit_guarded_expr_v256(em, rhs, env);
            let m = em.icmp(ICmpPred::Ult, vl, vr, TypeId::V256_I32);
            em.vec_select(m, vl, vr)
        }
        GuardedVecExpr::CmpSelect {
            pred,
            cmp_lhs,
            cmp_rhs,
            true_val,
            false_val,
        } => {
            let cl = emit_guarded_expr_v256(em, cmp_lhs, env);
            let cr = emit_guarded_expr_v256(em, cmp_rhs, env);
            let tv = emit_guarded_expr_v256(em, true_val, env);
            let fv = emit_guarded_expr_v256(em, false_val, env);
            let m = em.icmp(*pred, cl, cr, TypeId::V256_I32);
            em.vec_select(m, tv, fv)
        }
    }
}

fn hoist_guarded_expr_splats_v256(
    em: &mut BlockEmitter<'_>,
    expr: &GuardedVecExpr,
    inv_map: &FxHashMap<ValueId, ValueId>,
    splat_i32: &mut FxHashMap<ValueId, ValueId>,
    const_i32: &mut FxHashMap<u32, ValueId>,
    cmp_byte_splat: &mut FxHashMap<ValueId, ValueId>,
) {
    match expr {
        GuardedVecExpr::ConstSplat(c) => {
            const_i32
                .entry(*c)
                .or_insert_with(|| em.const_vec_splat_int(TypeId::V256_I32, 4, u128::from(*c)));
        }
        GuardedVecExpr::Splat(v) => {
            let resolved = inv_map.get(v).copied().unwrap_or(*v);
            splat_i32
                .entry(resolved)
                .or_insert_with(|| em.vec_splat(resolved, TypeId::V256_I32));
        }
        GuardedVecExpr::LoadI32 { .. } => {}
        GuardedVecExpr::ByteCmpZExt { cmp_byte, .. } => {
            let resolved = inv_map.get(cmp_byte).copied().unwrap_or(*cmp_byte);
            cmp_byte_splat.entry(resolved).or_insert_with(|| {
                let z = em.cast(Opcode::ZExt, resolved, TypeId::I32);
                em.vec_splat(z, TypeId::V256_I32)
            });
        }
        GuardedVecExpr::Unary { x, .. } => {
            hoist_guarded_expr_splats_v256(em, x, inv_map, splat_i32, const_i32, cmp_byte_splat);
        }
        GuardedVecExpr::Binary { lhs, rhs, .. } | GuardedVecExpr::UMin(lhs, rhs) => {
            hoist_guarded_expr_splats_v256(em, lhs, inv_map, splat_i32, const_i32, cmp_byte_splat);
            hoist_guarded_expr_splats_v256(em, rhs, inv_map, splat_i32, const_i32, cmp_byte_splat);
        }
        GuardedVecExpr::CmpSelect {
            cmp_lhs,
            cmp_rhs,
            true_val,
            false_val,
            ..
        } => {
            hoist_guarded_expr_splats_v256(
                em,
                cmp_lhs,
                inv_map,
                splat_i32,
                const_i32,
                cmp_byte_splat,
            );
            hoist_guarded_expr_splats_v256(
                em,
                cmp_rhs,
                inv_map,
                splat_i32,
                const_i32,
                cmp_byte_splat,
            );
            hoist_guarded_expr_splats_v256(
                em,
                true_val,
                inv_map,
                splat_i32,
                const_i32,
                cmp_byte_splat,
            );
            hoist_guarded_expr_splats_v256(
                em,
                false_val,
                inv_map,
                splat_i32,
                const_i32,
                cmp_byte_splat,
            );
        }
    }
}

fn emit_guarded_dp_prefix_scan(
    func: &mut Function,
    plan: &GuardedDpPlan,
    cfg: &OptPipelineConfig,
) {
    let use_signed_fast = cfg.target.target.arch == Arch::X86_64
        && plan.c_left.checked_mul(4).is_some_and(|m| m <= i32::MAX as u32);
    let use_sse41 = matches!(
        cfg.target.target.features,
        wz_target::CpuFeatures::X86_64(f) if f.sse41 || f.supports_avx2()
    );
    let use_ssse3 = matches!(
        cfg.target.target.features,
        wz_target::CpuFeatures::X86_64(f) if f.ssse3 || f.supports_avx2()
    );
    let use_v256 = cfg.target.target.arch == Arch::X86_64
        && cfg.target.native_vec_bytes >= 32
        && matches!(
            cfg.target.target.features,
            wz_target::CpuFeatures::X86_64(f) if f.supports_avx2()
        );
    let i16_cap: Option<u32> = if cfg.target.target.arch == Arch::X86_64
        && !use_v256
        && use_sse41
        && use_ssse3
    {
        plan.c_left
            .checked_mul(8)
            .and_then(|margin| (i16::MAX as u32).checked_sub(margin))
            .filter(|&cap| cap > 0)
    } else {
        None
    };
    let fast_cap: u32 = if use_signed_fast {
        (i32::MAX as u32) - 4 * plan.c_left
    } else {
        u32::MAX
    };
    let fast_add_op = if use_signed_fast {
        Opcode::Add
    } else {
        Opcode::VecAddSatU
    };
    let fast_cmp_pred = if use_signed_fast {
        ICmpPred::Slt
    } else {
        ICmpPred::Ult
    };
    #[allow(non_snake_case)]
    let ZIP1_16B: [u8; 16] = std::array::from_fn(|i| ((i / 2) + if i % 2 == 1 { 16 } else { 0 }) as u8);
    #[allow(non_snake_case)]
    let ZIP1_8H: [u8; 8] = std::array::from_fn(|i| ((i / 2) + if i % 2 == 1 { 8 } else { 0 }) as u8);
    #[allow(non_snake_case)]
    let ZIP2_8H: [u8; 8] = std::array::from_fn(|i| (4 + (i / 2) + if i % 2 == 1 { 8 } else { 0 }) as u8);

    let [
        scalar_fallback,
        chk_alias_wrap,
        vec_pre,
        vec_loop8,
        vec_epi4_chk,
        vec_step4,
        vec_post,
    ] = std::array::from_fn(|_| func.create_block());

    // Create staged guard blocks only for stages that have invariant loads or bounds guards.
    let mut active_stages: Vec<(usize, BlockId)> = Vec::new();
    for s in 0..plan.chain_len {
        let has_loads = plan.inv_loads.iter().any(|il| il.stage_idx == s);
        let has_guards = plan.guards.iter().any(|g| g.stage_idx == s);
        if has_loads || has_guards {
            active_stages.push((s, func.create_block()));
        }
    }
    let first_chk = active_stages
        .first()
        .map_or(chk_alias_wrap, |&(_, bb)| bb);

    // 1. Wire `scalar_fallback -> hdr` and update `hdr` Phis (`ph` -> `scalar_fallback`).
    {
        let mut em = BlockEmitter {
            func,
            bb: scalar_fallback,
        };
        em.jump(plan.hdr);
    }
    let hdr_phis: Vec<InstId> = func
        .block_insts(plan.hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for pid in hdr_phis {
        replace_phi_pred(func, pid, plan.ph, scalar_fallback);
    }

    // 2. Replace `ph`'s `Jump(hdr)` with trip-count + range-safety guard -> `first_chk` or `scalar_fallback`.
    let ph_term = func.blocks[plan.ph.index()].last_inst;
    let c0_64 = insert_const_int_before_local(func, ph_term, TypeId::I64, 0);
    let c1_64 = insert_const_int_before_local(func, ph_term, TypeId::I64, 1);
    let c4_64 = insert_const_int_before_local(func, ph_term, TypeId::I64, 4);
    let max_len_64 = insert_const_int_before_local(func, ph_term, TypeId::I64, 0xFFFF_FFFF);
    let max_j_64 = insert_const_int_before_local(func, ph_term, TypeId::I64, 1u128 << 50);

    let (j_start, total_len, iv_ok) = match plan.iv {
        GuardedLoopIv::EnumeratePtr {
            j_start,
            ptr_start,
            ptr_end,
            ..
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
            let s_nz = insert_val_before(
                func,
                ph_term,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[s_int.raw(), c0_64.raw()],
                ICmpPred::Ne as u16,
            );
            let lt = insert_val_before(
                func,
                ph_term,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[s_int.raw(), e_int.raw()],
                ICmpPred::Ult as u16,
            );
            let len = insert_val_before(
                func,
                ph_term,
                Opcode::Sub,
                InstFlags::NONE,
                TypeId::I64,
                &[e_int.raw(), s_int.raw()],
                0,
            );
            let ok = insert_val_before(
                func,
                ph_term,
                Opcode::And,
                InstFlags::NONE,
                TypeId::I1,
                &[s_nz.raw(), lt.raw()],
                0,
            );
            (j_start, len, ok)
        }
        GuardedLoopIv::Counted {
            j_start, end_val, ..
        } => {
            let lt = insert_val_before(
                func,
                ph_term,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[j_start.raw(), end_val.raw()],
                ICmpPred::Ult as u16,
            );
            let len = insert_val_before(
                func,
                ph_term,
                Opcode::Sub,
                InstFlags::NONE,
                TypeId::I64,
                &[end_val.raw(), j_start.raw()],
                0,
            );
            (j_start, len, lt)
        }
    };
    let ge4 = insert_val_before(
        func,
        ph_term,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[total_len.raw(), c4_64.raw()],
        ICmpPred::Uge as u16,
    );
    let len_le = insert_val_before(
        func,
        ph_term,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[total_len.raw(), max_len_64.raw()],
        ICmpPred::Ule as u16,
    );
    let j_le = insert_val_before(
        func,
        ph_term,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[j_start.raw(), max_j_64.raw()],
        ICmpPred::Ule as u16,
    );
    let ok1 = insert_val_before(
        func,
        ph_term,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I1,
        &[iv_ok.raw(), ge4.raw()],
        0,
    );
    let ok2 = insert_val_before(
        func,
        ph_term,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I1,
        &[len_le.raw(), j_le.raw()],
        0,
    );
    let entry_ok = insert_val_before(
        func,
        ph_term,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I1,
        &[ok1.raw(), ok2.raw()],
        0,
    );
    let len_m1 = insert_val_before(
        func,
        ph_term,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[total_len.raw(), c1_64.raw()],
        0,
    );
    let j_last = insert_val_before(
        func,
        ph_term,
        Opcode::Add,
        InstFlags::NONE,
        TypeId::I64,
        &[j_start.raw(), len_m1.raw()],
        0,
    );
    func.unlink_inst(ph_term);
    append_void(
        func,
        plan.ph,
        Opcode::Branch,
        InstFlags::NONE,
        &[entry_ok.raw(), first_chk.raw(), scalar_fallback.raw()],
        0,
    );

    // 3. Emit staged zero-speculation invariant loads & bounds guards.
    let mut inv_map: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut em = BlockEmitter {
        func,
        bb: first_chk,
    };
    for (idx, &(stage_idx, bb)) in active_stages.iter().enumerate() {
        em.bb = bb;
        let next_bb = active_stages
            .get(idx + 1)
            .map_or(chk_alias_wrap, |&(_, nb)| nb);
        for il in &plan.inv_loads {
            if il.stage_idx == stage_idx {
                let v = em.load(il.ptr, il.ty, il.align);
                inv_map.insert(il.orig_val, v);
            }
        }
        let mut stage_ok: Option<ValueId> = None;
        for g in &plan.guards {
            if g.stage_idx != stage_idx {
                continue;
            }
            let max_idx = if g.idx_add == 0 {
                j_last
            } else {
                let c = em.const_int(TypeId::I64, u128::from(g.idx_add));
                em.binop(Opcode::Add, InstFlags::NONE, j_last, c)
            };
            let lim = inv_map.get(&g.limit).copied().unwrap_or(g.limit);
            let pred = if g.inclusive {
                ICmpPred::Ule
            } else {
                ICmpPred::Ult
            };
            let ok = em.icmp(pred, max_idx, lim, TypeId::I1);
            stage_ok = Some(match stage_ok {
                None => ok,
                Some(prev_ok) => em.binop(Opcode::And, InstFlags::NONE, prev_ok, ok),
            });
        }
        if let Some(ok) = stage_ok {
            em.branch(ok, next_bb, scalar_fallback);
        } else {
            em.jump(next_bb);
        }
    }

    // 4. `chk_alias_wrap`: non-overlap checks + `carry_init` load + non-wrap proof.
    em.bb = chk_alias_wrap;
    let c2_64 = em.const_int(TypeId::I64, 2);
    let dp_base_h = inv_map
        .get(&plan.dp_base)
        .copied()
        .unwrap_or(plan.dp_base);
    let j_start_bytes4 = em.binop(Opcode::Shl, InstFlags::NONE, j_start, c2_64);
    let dp_start_off = if plan.dp_const_byte_off == 0 {
        j_start_bytes4
    } else {
        let c = em.const_int(TypeId::I64, plan.dp_const_byte_off as i128 as u128);
        em.binop(Opcode::Add, InstFlags::NONE, j_start_bytes4, c)
    };
    let dp_w_lo_ptr = em.ptr_offset(dp_base_h, dp_start_off);
    let dp_w_bytes = em.binop(Opcode::Shl, InstFlags::NONE, total_len, c2_64);
    let dp_w_lo = em.cast(Opcode::PtrToInt, dp_w_lo_ptr, TypeId::I64);
    let dp_w_hi = em.binop(Opcode::Add, InstFlags::NONE, dp_w_lo, dp_w_bytes);
    let c4_chk = em.const_int(TypeId::I64, 4);
    let w_no_wrap = em.icmp(ICmpPred::Ule, dp_w_lo, dp_w_hi, TypeId::I1);
    let carry_ptr_no_wrap = em.icmp(ICmpPred::Uge, dp_w_lo, c4_chk, TypeId::I1);
    let mut alias_ok = em.binop(Opcode::And, InstFlags::NONE, w_no_wrap, carry_ptr_no_wrap);

    // Disjointness vs every hoisted invariant load slot.
    let mut checked_inv_ptrs: FxHashSet<(ValueId, u64)> = FxHashSet::default();
    for il in &plan.inv_loads {
        if !checked_inv_ptrs.insert((il.ptr, il.byte_size)) {
            continue;
        }
        let r_lo = em.cast(Opcode::PtrToInt, il.ptr, TypeId::I64);
        let r_sz = em.const_int(TypeId::I64, u128::from(il.byte_size));
        let r_hi = em.binop(Opcode::Add, InstFlags::NONE, r_lo, r_sz);
        let d = emit_disjoint_check(&mut em, dp_w_lo, dp_w_hi, r_lo, r_hi);
        alias_ok = em.binop(Opcode::And, InstFlags::NONE, alias_ok, d);
    }

    // Collect & group array read spans from `a_expr`.
    let mut i32_loads: Vec<(ValueId, i64, u32)> = Vec::new();
    let mut byte_loads: Vec<ByteAddrBase> = Vec::new();
    collect_expr_loads(&plan.a_expr, &mut i32_loads, &mut byte_loads);
    i32_loads.sort_by_key(|&(b, off, _)| (b.raw(), off));

    let mut i32_span_by_base: FxHashMap<ValueId, (i64, i64)> = FxHashMap::default();
    for &(base, off, _) in &i32_loads {
        if base == plan.dp_base && off == plan.dp_const_byte_off {
            // `dp_old[j]` read-before-write at exact store address is always safe.
            continue;
        }
        i32_span_by_base
            .entry(base)
            .and_modify(|(mn, mx)| {
                *mn = (*mn).min(off);
                *mx = (*mx).max(off);
            })
            .or_insert((off, off));
    }
    let mut sorted_i32_spans: Vec<(ValueId, i64, i64)> = i32_span_by_base
        .into_iter()
        .map(|(b, (mn, mx))| (b, mn, mx))
        .collect();
    sorted_i32_spans.sort_by_key(|&(b, _, _)| b.raw());

    for (base, min_off, max_off) in sorted_i32_spans {
        let base_h = inv_map.get(&base).copied().unwrap_or(base);
        let off_v = if min_off == 0 {
            j_start_bytes4
        } else {
            let c = em.const_int(TypeId::I64, min_off as i128 as u128);
            em.binop(Opcode::Add, InstFlags::NONE, j_start_bytes4, c)
        };
        let r_lo_ptr = em.ptr_offset(base_h, off_v);
        let r_lo = em.cast(Opcode::PtrToInt, r_lo_ptr, TypeId::I64);
        let extra = (max_off - min_off) as u64;
        let span_bytes = if extra == 0 {
            dp_w_bytes
        } else {
            let ce = em.const_int(TypeId::I64, u128::from(extra));
            em.binop(Opcode::Add, InstFlags::NONE, dp_w_bytes, ce)
        };
        let r_hi = em.binop(Opcode::Add, InstFlags::NONE, r_lo, span_bytes);
        let d = emit_disjoint_check(&mut em, dp_w_lo, dp_w_hi, r_lo, r_hi);
        alias_ok = em.binop(Opcode::And, InstFlags::NONE, alias_ok, d);
    }

    for &baddr in &byte_loads {
        let r_lo_ptr = match baddr {
            ByteAddrBase::IterPtr {
                ptr_start,
                const_off,
            } => {
                if const_off == 0 {
                    ptr_start
                } else {
                    let c = em.const_int(TypeId::I64, const_off as i128 as u128);
                    em.ptr_offset(ptr_start, c)
                }
            }
            ByteAddrBase::Indexed { base, const_off } => {
                let base_h = inv_map.get(&base).copied().unwrap_or(base);
                let off_v = if const_off == 0 {
                    j_start
                } else {
                    let c = em.const_int(TypeId::I64, const_off as i128 as u128);
                    em.binop(Opcode::Add, InstFlags::NONE, j_start, c)
                };
                em.ptr_offset(base_h, off_v)
            }
        };
        let r_lo = em.cast(Opcode::PtrToInt, r_lo_ptr, TypeId::I64);
        let r_hi = em.binop(Opcode::Add, InstFlags::NONE, r_lo, total_len);
        let d = emit_disjoint_check(&mut em, dp_w_lo, dp_w_hi, r_lo, r_hi);
        alias_ok = em.binop(Opcode::And, InstFlags::NONE, alias_ok, d);
    }

    // Load `carry_init = v1[j_start]` (safe: all bounds checks passed for `j = j_start`).
    let neg4 = em.const_int(TypeId::I64, (-4i64) as u64 as u128);
    let carry_init_ptr = em.ptr_offset(dp_w_lo_ptr, neg4);
    let carry_init = em.load(carry_init_ptr, TypeId::I32, plan.carry_align);

    // Exact non-wrap check:
    // - Fast signed x86-64 path: `carry_init <= cap && total_len * c_left <= cap - carry_init`
    //   where `cap = i32::MAX - 4 * c_left` (proves non-negative non-wrapping `Add` + `Slt`!).
    // - General path: `total_len * c_left <= u32::MAX - zext(carry_init)`.
    let cap_64 = em.const_int(TypeId::I64, u128::from(fast_cap));
    let carry64 = em.cast(Opcode::ZExt, carry_init, TypeId::I64);
    let slack = em.binop(Opcode::Sub, InstFlags::NONE, cap_64, carry64);
    let max_add = match plan.c_left {
        0 => em.const_int(TypeId::I64, 0),
        1 => total_len,
        c => {
            let cc = em.const_int(TypeId::I64, u128::from(c));
            em.binop(Opcode::Mul, InstFlags::NONE, total_len, cc)
        }
    };
    let raw_nowrap = em.icmp(ICmpPred::Ule, max_add, slack, TypeId::I1);
    let nowrap_ok = if use_signed_fast {
        let carry_ok = em.icmp(ICmpPred::Ule, carry64, cap_64, TypeId::I1);
        em.binop(Opcode::And, InstFlags::NONE, carry_ok, raw_nowrap)
    } else {
        raw_nowrap
    };
    let all_ok = em.binop(Opcode::And, InstFlags::NONE, alias_ok, nowrap_ok);
    em.branch(all_ok, vec_pre, scalar_fallback);

    // 5. `vec_pre`: hoist constants, splats, initial pointers, and 8-lane vs 4-lane dispatch.
    em.bb = vec_pre;
    let pad_vec = em.const_vec_splat_int(TypeId::V128_I32, 4, u128::from(fast_cap));
    let ones_v32 = em.const_vec_splat_int(TypeId::V128_I32, 4, 1);
    let zero_v32 = em.const_zero(TypeId::V128_I32);
    // Reuse a single zero XMM vector across element widths via zero-cost bitcasts.
    let zero_v8 = em.cast(Opcode::Bitcast, zero_v32, TypeId::V128_I8);
    let zero_v16 = em.cast(Opcode::Bitcast, zero_v32, TypeId::V128_I16);
    let c_l = u128::from(plan.c_left);
    let step1_vec = if plan.c_left == 1 {
        ones_v32
    } else {
        em.const_vec_splat_int(TypeId::V128_I32, 4, c_l)
    };
    let step2_vec = em.const_vec_splat_int(TypeId::V128_I32, 4, c_l * 2);
    let ramp_lo = em.const_vec_lanes(TypeId::V128_I32, 4, &[c_l, c_l * 2, c_l * 3, c_l * 4]);
    let ramp_hi = em.const_vec_lanes(
        TypeId::V128_I32,
        4,
        &[c_l * 5, c_l * 6, c_l * 7, c_l * 8],
    );
    let carry_init_splat = em.vec_splat(carry_init, TypeId::V128_I32);

    let mut splat_i32: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    let mut const_i32: FxHashMap<u32, ValueId> = FxHashMap::default();
    let mut cmp_byte_splat: FxHashMap<ValueId, ValueId> = FxHashMap::default();
    hoist_guarded_expr_splats(
        &mut em,
        &plan.a_expr,
        &inv_map,
        &mut splat_i32,
        &mut const_i32,
        &mut cmp_byte_splat,
    );

    // Build deduplicated base pointers (starting at element offset `j_start`).
    let mut unique_i32_bases: Vec<ValueId> = Vec::new();
    for &(b, _, _) in &i32_loads {
        if !unique_i32_bases.contains(&b) {
            unique_i32_bases.push(b);
        }
    }
    let mut i32_base_init: Vec<ValueId> = Vec::with_capacity(unique_i32_bases.len());
    for &b in &unique_i32_bases {
        let bh = inv_map.get(&b).copied().unwrap_or(b);
        i32_base_init.push(em.ptr_offset(bh, j_start_bytes4));
    }
    let mut byte_base_init: Vec<ValueId> = Vec::with_capacity(byte_loads.len());
    for &baddr in &byte_loads {
        let p = match baddr {
            ByteAddrBase::IterPtr {
                ptr_start,
                const_off,
            } => {
                if const_off == 0 {
                    ptr_start
                } else {
                    let c = em.const_int(TypeId::I64, const_off as i128 as u128);
                    em.ptr_offset(ptr_start, c)
                }
            }
            ByteAddrBase::Indexed { base, const_off } => {
                let bh = inv_map.get(&base).copied().unwrap_or(base);
                let off_v = if const_off == 0 {
                    j_start
                } else {
                    let c = em.const_int(TypeId::I64, const_off as i128 as u128);
                    em.binop(Opcode::Add, InstFlags::NONE, j_start, c)
                };
                em.ptr_offset(bh, off_v)
            }
        };
        byte_base_init.push(p);
    }

    let [c0_pre, c1_pre, c3_pre, c7_pre, c8_pre, c32_pre] =
        [0u128, 1, 3, 7, 8, 32].map(|v| em.const_int(TypeId::I64, v));
    let iters8 = em.binop(Opcode::LShr, InstFlags::NONE, total_len, c3_pre);
    let [done8, rem_after8] = [
        (Opcode::Shl, iters8, c3_pre),
        (Opcode::And, total_len, c7_pre),
    ]
    .map(|(op, lhs, rhs)| em.binop(op, InstFlags::NONE, lhs, rhs));
    let need_vec8 = em.icmp(ICmpPred::Ne, iters8, c0_pre, TypeId::I1);

    let mut epi_carry_incomings: Vec<(BlockId, ValueId)> = vec![(vec_pre, carry_init_splat)];

    if use_v256 {
        // 6A. AVX2 `V256_I32` 8-lane main loop (8 cells per YMM register, zero pack/unpack).
        let vec_v256_exit = em.func.create_block();
        let pad_v256 = em.const_vec_splat_int(TypeId::V256_I32, 4, u128::from(fast_cap));
        let ones_v256 = em.const_vec_splat_int(TypeId::V256_I32, 4, 1);
        let zero_v256 = em.const_zero(TypeId::V256_I32);
        let byte_mask_v256 = em.const_vec_splat_int(TypeId::V256_I32, 4, 0xFF);
        let step1_v256 = if plan.c_left == 1 {
            ones_v256
        } else {
            em.const_vec_splat_int(TypeId::V256_I32, 4, c_l)
        };
        let step2_v256 = em.const_vec_splat_int(TypeId::V256_I32, 4, c_l * 2);
        let mid_ramp_v256 = em.const_vec_lanes(
            TypeId::V256_I32,
            4,
            &[0, 0, 0, 0, c_l, c_l * 2, c_l * 3, c_l * 4],
        );
        let ramp8_v256 = em.const_vec_lanes(
            TypeId::V256_I32,
            4,
            &[c_l, c_l * 2, c_l * 3, c_l * 4, c_l * 5, c_l * 6, c_l * 7, c_l * 8],
        );
        let idx3_v256 = em.const_vec_splat_int(TypeId::V256_I32, 4, 3);
        let idx7_v256 = em.const_vec_splat_int(TypeId::V256_I32, 4, 7);
        let carry_init_v256 = em.vec_splat(carry_init, TypeId::V256_I32);

        let mut splat_v256: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        let mut const_v256: FxHashMap<u32, ValueId> = FxHashMap::default();
        let mut cmp_byte_splat_v256: FxHashMap<ValueId, ValueId> = FxHashMap::default();
        hoist_guarded_expr_splats_v256(
            &mut em,
            &plan.a_expr,
            &inv_map,
            &mut splat_v256,
            &mut const_v256,
            &mut cmp_byte_splat_v256,
        );

        em.branch(need_vec8, vec_loop8, vec_epi4_chk);

        em.bb = vec_loop8;
        let [(cnt8_phi, cnt8), (carry8_phi, carry8_splat), (dp_ptr8_phi, dp_ptr8)] = [
            (TypeId::I64, iters8),
            (TypeId::V256_I32, carry_init_v256),
            (TypeId::PTR, dp_w_lo_ptr),
        ]
        .map(|(ty, init)| em.phi(ty, &[(vec_pre, init), (vec_loop8, init)]));

        let i32_ptr8_phis: Vec<(InstId, ValueId)> = i32_base_init
            .iter()
            .map(|&p| em.phi(TypeId::PTR, &[(vec_pre, p), (vec_loop8, p)]))
            .collect();
        let byte_ptr8_phis: Vec<(InstId, ValueId)> = byte_base_init
            .iter()
            .map(|&p| em.phi(TypeId::PTR, &[(vec_pre, p), (vec_loop8, p)]))
            .collect();

        let mut loaded_v256: FxHashMap<(ValueId, i64), ValueId> = FxHashMap::default();
        for &(base, off, align) in &i32_loads {
            let bi = unique_i32_bases.iter().position(|&b| b == base).unwrap();
            let cur_p = i32_ptr8_phis[bi].1;
            let p = if off == 0 {
                cur_p
            } else {
                let c = em.const_int(TypeId::I64, off as i128 as u128);
                em.ptr_offset(cur_p, c)
            };
            loaded_v256.insert((base, off), em.load(p, TypeId::V256_I32, align));
        }

        // Unpack 8 bytes into `V256_I32` via `vpbroadcastq` + single in-lane `vpshufb` + `vpand(0xFF)`.
        const UNPACK_8B_TO_V256_I32: [u8; 32] = [
            0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 20, 20, 20, 20, 21, 21, 21, 21, 22,
            22, 22, 22, 23, 23, 23, 23,
        ];
        let mut loaded_bytes_v256: FxHashMap<ByteAddrBase, ValueId> = FxHashMap::default();
        for (bi, &baddr) in byte_loads.iter().enumerate() {
            let cur_bp = byte_ptr8_phis[bi].1;
            let raw64 = em.load(cur_bp, TypeId::I64, 1);
            let splat64 = em.vec_splat(raw64, TypeId::V256_I64);
            let as_v8 = em.cast(Opcode::Bitcast, splat64, TypeId::V256_I8);
            let spread = em.vec_shuffle(as_v8, as_v8, &UNPACK_8B_TO_V256_I32);
            let as_i32 = em.cast(Opcode::Bitcast, spread, TypeId::V256_I32);
            let masked = em.binop(Opcode::And, InstFlags::NONE, as_i32, byte_mask_v256);
            loaded_bytes_v256.insert(baddr, masked);
        }

        let env_v256 = GuardedEmitEnv {
            inv_map: &inv_map,
            splat_i32: &splat_v256,
            const_i32: &const_v256,
            cmp_byte_splat: &cmp_byte_splat_v256,
            loaded_i32: &loaded_v256,
            loaded_bytes: &loaded_bytes_v256,
            ones_v32: ones_v256,
            zero_v32: zero_v256,
        };
        let mut a_v256 = emit_guarded_expr_v256(&mut em, &plan.a_expr, &env_v256);
        if use_signed_fast {
            a_v256 = clamp_u32_to_cap_v256(&mut em, a_v256, pad_v256);
        }

        let scan_v256 = emit_hillis_steele_8_v256(
            &mut em, a_v256, pad_v256, (step1_v256, step2_v256), mid_ramp_v256, idx3_v256, use_signed_fast,
        );
        let cr_v256 = em.binop(fast_add_op, InstFlags::NONE, carry8_splat, ramp8_v256);
        let m_fin = em.icmp(fast_cmp_pred, scan_v256, cr_v256, TypeId::V256_I32);
        let fin_v256 = em.vec_select(m_fin, scan_v256, cr_v256);
        let carry8_next = em.vec_swizzle(fin_v256, idx7_v256);

        em.store(dp_ptr8, fin_v256, plan.store_align);

        let dp_ptr8_next = em.ptr_offset(dp_ptr8, c32_pre);
        let mut i32_ptr8_nexts: Vec<ValueId> = Vec::with_capacity(i32_ptr8_phis.len());
        for &(_, p) in &i32_ptr8_phis {
            i32_ptr8_nexts.push(em.ptr_offset(p, c32_pre));
        }
        let mut byte_ptr8_nexts: Vec<ValueId> = Vec::with_capacity(byte_ptr8_phis.len());
        for &(_, p) in &byte_ptr8_phis {
            byte_ptr8_nexts.push(em.ptr_offset(p, c8_pre));
        }
        let cnt8_next = em.binop(Opcode::Sub, InstFlags::NONE, cnt8, c1_pre);
        let cont8 = em.icmp(ICmpPred::Ne, cnt8_next, c0_pre, TypeId::I1);
        em.branch(cont8, vec_loop8, vec_v256_exit);

        set_phi_incoming_val(em.func, cnt8_phi, vec_loop8, cnt8_next);
        set_phi_incoming_val(em.func, carry8_phi, vec_loop8, carry8_next);
        set_phi_incoming_val(em.func, dp_ptr8_phi, vec_loop8, dp_ptr8_next);
        for (&(pid, _), &next_p) in i32_ptr8_phis.iter().zip(&i32_ptr8_nexts) {
            set_phi_incoming_val(em.func, pid, vec_loop8, next_p);
        }
        for (&(pid, _), &next_p) in byte_ptr8_phis.iter().zip(&byte_ptr8_nexts) {
            set_phi_incoming_val(em.func, pid, vec_loop8, next_p);
        }

        em.bb = vec_v256_exit;
        let last_carry_scalar = em.vec_extract_lane(carry8_next, 0, TypeId::I32);
        let carry_from_v256 = em.vec_splat(last_carry_scalar, TypeId::V128_I32);
        em.jump(vec_epi4_chk);
        epi_carry_incomings.push((vec_v256_exit, carry_from_v256));
    } else {
        // Optional runtime-guarded `V128_I16` 8-lane fast path (SSSE3 + SSE4.1, 8 cells/reg
        // with native 1-inst `pminsw` + `paddw` + `palignr`, falling back to `vec_loop8` if
        // `carry_init + total_len * c_left > cap16`).
        let i16_dispatch = i16_cap.map(|cap16| {
            let chk_i16 = em.func.create_block();
            let loop_i16 = em.func.create_block();
            let exit_i16 = em.func.create_block();
            (cap16, chk_i16, loop_i16, exit_i16)
        });

        let vec8_entry = i16_dispatch.map_or(vec_loop8, |(_, chk_i16, _, _)| chk_i16);
        em.branch(need_vec8, vec8_entry, vec_epi4_chk);

        if let Some((cap16, chk_i16, loop_i16, exit_i16)) = i16_dispatch {
            em.bb = chk_i16;
            let cap16_64 = em.const_int(TypeId::I64, u128::from(cap16));
            let carry_ok16 = em.icmp(ICmpPred::Ule, carry64, cap16_64, TypeId::I1);
            let slack16 = em.binop(Opcode::Sub, InstFlags::NONE, cap16_64, carry64);
            let nowrap16 = em.icmp(ICmpPred::Ule, max_add, slack16, TypeId::I1);
            let i16_ok = em.binop(Opcode::And, InstFlags::NONE, carry_ok16, nowrap16);
            let i16_pre = em.func.create_block();
            em.branch(i16_ok, i16_pre, vec_loop8);

            em.bb = i16_pre;
            let cap16_v32 = em.const_vec_splat_int(TypeId::V128_I32, 4, u128::from(cap16));
            let pad_v16 = em.const_vec_splat_int(TypeId::V128_I16, 2, u128::from(cap16));
            let ones_v16 = em.const_vec_splat_int(TypeId::V128_I16, 2, 1);
            let step1_v16 = if plan.c_left == 1 {
                ones_v16
            } else {
                em.const_vec_splat_int(TypeId::V128_I16, 2, c_l)
            };
            let step2_v16 = em.const_vec_splat_int(TypeId::V128_I16, 2, c_l * 2);
            let step4_v16 = em.const_vec_splat_int(TypeId::V128_I16, 2, c_l * 4);
            let ramp8_v16 = em.const_vec_lanes(
                TypeId::V128_I16,
                2,
                &[
                    c_l,
                    c_l * 2,
                    c_l * 3,
                    c_l * 4,
                    c_l * 5,
                    c_l * 6,
                    c_l * 7,
                    c_l * 8,
                ],
            );
            let carry_init_i16 = em.cast(Opcode::Trunc, carry_init, TypeId::I16);
            let carry_init_v16 = em.vec_splat(carry_init_i16, TypeId::V128_I16);
            em.jump(loop_i16);

            em.bb = loop_i16;
            let [(cnt16_phi, cnt16), (carry16_phi, carry16_splat), (dp_ptr16_phi, dp_ptr16)] = [
                (TypeId::I64, iters8),
                (TypeId::V128_I16, carry_init_v16),
                (TypeId::PTR, dp_w_lo_ptr),
            ]
            .map(|(ty, init)| em.phi(ty, &[(i16_pre, init), (loop_i16, init)]));

            let i32_ptr16_phis: Vec<(InstId, ValueId)> = i32_base_init
                .iter()
                .map(|&p| em.phi(TypeId::PTR, &[(i16_pre, p), (loop_i16, p)]))
                .collect();
            let byte_ptr16_phis: Vec<(InstId, ValueId)> = byte_base_init
                .iter()
                .map(|&p| em.phi(TypeId::PTR, &[(i16_pre, p), (loop_i16, p)]))
                .collect();

            // Evaluate `a0, a1` in exact 32-bit `V128_I32` (preserving wrapping `u32` semantics
            // for every possible input including `u32::MAX`), then clamp to `cap16` and pack
            // into a single `V128_I16` for 8-lane Hillis-Steele (`pminsw`/`paddw`/`palignr`).
            let mut loaded_i32_lo16: FxHashMap<(ValueId, i64), ValueId> = FxHashMap::default();
            let mut loaded_i32_hi16: FxHashMap<(ValueId, i64), ValueId> = FxHashMap::default();
            for &(base, off, align) in &i32_loads {
                let bi = unique_i32_bases.iter().position(|&b| b == base).unwrap();
                let cur_p = i32_ptr16_phis[bi].1;
                let lo_v = if let Some(&prev_lo) = loaded_i32_lo16.get(&(base, off - 4))
                    && let Some(&prev_hi) = loaded_i32_hi16.get(&(base, off - 4))
                {
                    em.vec_shuffle(prev_lo, prev_hi, &[1, 2, 3, 4])
                } else {
                    let p0 = if off == 0 {
                        cur_p
                    } else {
                        let c = em.const_int(TypeId::I64, off as i128 as u128);
                        em.ptr_offset(cur_p, c)
                    };
                    em.load(p0, TypeId::V128_I32, align)
                };
                let p1_off = off + 16;
                let p1 = if p1_off == 0 {
                    cur_p
                } else {
                    let c = em.const_int(TypeId::I64, p1_off as i128 as u128);
                    em.ptr_offset(cur_p, c)
                };
                let hi_v = em.load(p1, TypeId::V128_I32, align);
                loaded_i32_lo16.insert((base, off), lo_v);
                loaded_i32_hi16.insert((base, off), hi_v);
            }

            let mut loaded_bytes_lo16: FxHashMap<ByteAddrBase, ValueId> = FxHashMap::default();
            let mut loaded_bytes_hi16: FxHashMap<ByteAddrBase, ValueId> = FxHashMap::default();
            for (bi, &baddr) in byte_loads.iter().enumerate() {
                let cur_bp = byte_ptr16_phis[bi].1;
                let raw64 = em.load(cur_bp, TypeId::I64, 1);
                let splat64 = em.vec_splat(raw64, TypeId::V128_I64);
                let as_v8 = em.cast(Opcode::Bitcast, splat64, TypeId::V128_I8);
                let u16_raw = em.vec_shuffle(as_v8, zero_v8, &ZIP1_16B);
                let u16_vec = em.cast(Opcode::Bitcast, u16_raw, TypeId::V128_I16);
                let lo_raw = em.vec_shuffle(u16_vec, zero_v16, &ZIP1_8H);
                let hi_raw = em.vec_shuffle(u16_vec, zero_v16, &ZIP2_8H);
                let lo_i32 = em.cast(Opcode::Bitcast, lo_raw, TypeId::V128_I32);
                let hi_i32 = em.cast(Opcode::Bitcast, hi_raw, TypeId::V128_I32);
                loaded_bytes_lo16.insert(baddr, lo_i32);
                loaded_bytes_hi16.insert(baddr, hi_i32);
            }

            let env_lo16 = GuardedEmitEnv {
                inv_map: &inv_map,
                splat_i32: &splat_i32,
                const_i32: &const_i32,
                cmp_byte_splat: &cmp_byte_splat,
                loaded_i32: &loaded_i32_lo16,
                loaded_bytes: &loaded_bytes_lo16,
                ones_v32,
                zero_v32,
            };
            let env_hi16 = GuardedEmitEnv {
                inv_map: &inv_map,
                splat_i32: &splat_i32,
                const_i32: &const_i32,
                cmp_byte_splat: &cmp_byte_splat,
                loaded_i32: &loaded_i32_hi16,
                loaded_bytes: &loaded_bytes_hi16,
                ones_v32,
                zero_v32,
            };
            let a0_raw = emit_guarded_expr_half(&mut em, &plan.a_expr, &env_lo16);
            let a1_raw = emit_guarded_expr_half(&mut em, &plan.a_expr, &env_hi16);
            let a0_c = clamp_u32_to_cap(&mut em, a0_raw, cap16_v32, zero_v32, true);
            let a1_c = clamp_u32_to_cap(&mut em, a1_raw, cap16_v32, zero_v32, true);
            let a0_w = em.cast(Opcode::Bitcast, a0_c, TypeId::V128_I16);
            let a1_w = em.cast(Opcode::Bitcast, a1_c, TypeId::V128_I16);
            let a_i16 = em.vec_shuffle(a0_w, a1_w, &[0, 2, 4, 6, 8, 10, 12, 14]);

            let scan_i16 = emit_hillis_steele_8_i16(
                &mut em,
                a_i16,
                pad_v16,
                step1_v16,
                step2_v16,
                step4_v16,
            );
            let cr_i16 = em.binop(Opcode::Add, InstFlags::NONE, carry16_splat, ramp8_v16);
            let m_fin16 = em.icmp(ICmpPred::Slt, scan_i16, cr_i16, TypeId::V128_I16);
            let fin_i16 = em.vec_select(m_fin16, scan_i16, cr_i16);
            let carry16_next = em.vec_shuffle(fin_i16, fin_i16, &[7, 7, 7, 7, 7, 7, 7, 7]);

            let fin0_raw = em.vec_shuffle(fin_i16, zero_v16, &ZIP1_8H);
            let fin1_raw = em.vec_shuffle(fin_i16, zero_v16, &ZIP2_8H);
            let fin0_i32 = em.cast(Opcode::Bitcast, fin0_raw, TypeId::V128_I32);
            let fin1_i32 = em.cast(Opcode::Bitcast, fin1_raw, TypeId::V128_I32);

            em.store(dp_ptr16, fin0_i32, plan.store_align);
            let c16_st_i16 = em.const_int(TypeId::I64, 16);
            let dp_ptr16_hi = em.ptr_offset(dp_ptr16, c16_st_i16);
            em.store(dp_ptr16_hi, fin1_i32, plan.store_align);

            let dp_ptr16_next = em.ptr_offset(dp_ptr16, c32_pre);
            let mut i32_ptr16_nexts: Vec<ValueId> = Vec::with_capacity(i32_ptr16_phis.len());
            for &(_, p) in &i32_ptr16_phis {
                i32_ptr16_nexts.push(em.ptr_offset(p, c32_pre));
            }
            let mut byte_ptr16_nexts: Vec<ValueId> = Vec::with_capacity(byte_ptr16_phis.len());
            for &(_, p) in &byte_ptr16_phis {
                byte_ptr16_nexts.push(em.ptr_offset(p, c8_pre));
            }
            let cnt16_next = em.binop(Opcode::Sub, InstFlags::NONE, cnt16, c1_pre);
            let cont16 = em.icmp(ICmpPred::Ne, cnt16_next, c0_pre, TypeId::I1);
            em.branch(cont16, loop_i16, exit_i16);

            set_phi_incoming_val(em.func, cnt16_phi, loop_i16, cnt16_next);
            set_phi_incoming_val(em.func, carry16_phi, loop_i16, carry16_next);
            set_phi_incoming_val(em.func, dp_ptr16_phi, loop_i16, dp_ptr16_next);
            for (&(pid, _), &next_p) in i32_ptr16_phis.iter().zip(&i32_ptr16_nexts) {
                set_phi_incoming_val(em.func, pid, loop_i16, next_p);
            }
            for (&(pid, _), &next_p) in byte_ptr16_phis.iter().zip(&byte_ptr16_nexts) {
                set_phi_incoming_val(em.func, pid, loop_i16, next_p);
            }

            em.bb = exit_i16;
            let carry_from_i16 = em.vec_shuffle(fin1_i32, fin1_i32, &[3, 3, 3, 3]);
            em.jump(vec_epi4_chk);
            epi_carry_incomings.push((exit_i16, carry_from_i16));
        }

        // 6B. `vec_loop8`: 8-lane (2 x V128_I32) Hillis-Steele fallback / baseline loop.
        em.bb = vec_loop8;
        let loop8_pred = i16_dispatch.map_or(vec_pre, |(_, chk_i16, _, _)| chk_i16);
        let [(cnt8_phi, cnt8), (carry8_phi, carry8_splat), (dp_ptr8_phi, dp_ptr8)] = [
            (TypeId::I64, iters8),
            (TypeId::V128_I32, carry_init_splat),
            (TypeId::PTR, dp_w_lo_ptr),
        ]
        .map(|(ty, init)| em.phi(ty, &[(loop8_pred, init), (vec_loop8, init)]));

        let i32_ptr8_phis: Vec<(InstId, ValueId)> = i32_base_init
            .iter()
            .map(|&p| em.phi(TypeId::PTR, &[(loop8_pred, p), (vec_loop8, p)]))
            .collect();
        let byte_ptr8_phis: Vec<(InstId, ValueId)> = byte_base_init
            .iter()
            .map(|&p| em.phi(TypeId::PTR, &[(loop8_pred, p), (vec_loop8, p)]))
            .collect();

        // Load all `i32` vectors for chunk 0 (lanes 0..4) and chunk 1 (lanes 4..8), reusing
        // `ext.16b(lo, hi, #4)` whenever `(base, off + 4)` follows `(base, off)`!
        let mut loaded_i32_lo: FxHashMap<(ValueId, i64), ValueId> = FxHashMap::default();
        let mut loaded_i32_hi: FxHashMap<(ValueId, i64), ValueId> = FxHashMap::default();
        for &(base, off, align) in &i32_loads {
            let bi = unique_i32_bases.iter().position(|&b| b == base).unwrap();
            let cur_p = i32_ptr8_phis[bi].1;
            let lo_v = if let Some(&prev_lo) = loaded_i32_lo.get(&(base, off - 4))
                && let Some(&prev_hi) = loaded_i32_hi.get(&(base, off - 4))
            {
                em.vec_shuffle(prev_lo, prev_hi, &[1, 2, 3, 4])
            } else {
                let p0 = if off == 0 {
                    cur_p
                } else {
                    let c = em.const_int(TypeId::I64, off as i128 as u128);
                    em.ptr_offset(cur_p, c)
                };
                em.load(p0, TypeId::V128_I32, align)
            };
            let p1_off = off + 16;
            let p1 = if p1_off == 0 {
                cur_p
            } else {
                let c = em.const_int(TypeId::I64, p1_off as i128 as u128);
                em.ptr_offset(cur_p, c)
            };
            let hi_v = em.load(p1, TypeId::V128_I32, align);
            loaded_i32_lo.insert((base, off), lo_v);
            loaded_i32_hi.insert((base, off), hi_v);
        }

        // Load 8 bytes per `ByteAddrBase` in a single `load.i64` and unpack via `zip1.16b` + `zip1/2.8h`!
        let mut loaded_bytes_lo: FxHashMap<ByteAddrBase, ValueId> = FxHashMap::default();
        let mut loaded_bytes_hi: FxHashMap<ByteAddrBase, ValueId> = FxHashMap::default();
        for (bi, &baddr) in byte_loads.iter().enumerate() {
            let cur_bp = byte_ptr8_phis[bi].1;
            let raw64 = em.load(cur_bp, TypeId::I64, 1);
            let splat64 = em.vec_splat(raw64, TypeId::V128_I64);
            let as_v8 = em.cast(Opcode::Bitcast, splat64, TypeId::V128_I8);
            let u16_raw = em.vec_shuffle(as_v8, zero_v8, &ZIP1_16B);
            let u16_vec = em.cast(Opcode::Bitcast, u16_raw, TypeId::V128_I16);
            let lo_raw = em.vec_shuffle(u16_vec, zero_v16, &ZIP1_8H);
            let hi_raw = em.vec_shuffle(u16_vec, zero_v16, &ZIP2_8H);
            let lo_i32 = em.cast(Opcode::Bitcast, lo_raw, TypeId::V128_I32);
            let hi_i32 = em.cast(Opcode::Bitcast, hi_raw, TypeId::V128_I32);
            loaded_bytes_lo.insert(baddr, lo_i32);
            loaded_bytes_hi.insert(baddr, hi_i32);
        }

        let env_lo = GuardedEmitEnv {
            inv_map: &inv_map,
            splat_i32: &splat_i32,
            const_i32: &const_i32,
            cmp_byte_splat: &cmp_byte_splat,
            loaded_i32: &loaded_i32_lo,
            loaded_bytes: &loaded_bytes_lo,
            ones_v32,
            zero_v32,
        };
        let env_hi = GuardedEmitEnv {
            inv_map: &inv_map,
            splat_i32: &splat_i32,
            const_i32: &const_i32,
            cmp_byte_splat: &cmp_byte_splat,
            loaded_i32: &loaded_i32_hi,
            loaded_bytes: &loaded_bytes_hi,
            ones_v32,
            zero_v32,
        };
        let mut a0 = emit_guarded_expr_half(&mut em, &plan.a_expr, &env_lo);
        let mut a1 = emit_guarded_expr_half(&mut em, &plan.a_expr, &env_hi);
        if use_signed_fast {
            a0 = clamp_u32_to_cap(&mut em, a0, pad_vec, zero_v32, use_sse41);
            a1 = clamp_u32_to_cap(&mut em, a1, pad_vec, zero_v32, use_sse41);
        }

        // Independent 4-lane Hillis-Steele scans for halves 0 and 1 (off carry critical path).
        let scan0 = emit_hillis_steele_4(&mut em, a0, pad_vec, step1_vec, step2_vec, use_signed_fast);
        let scan1_raw =
            emit_hillis_steele_4(&mut em, a1, pad_vec, step1_vec, step2_vec, use_signed_fast);

        // Cross-half intra-chunk merge: `scan1 = min(scan1_raw, dup(scan0[3]) + [c, 2c, 3c, 4c])`.
        let mid_splat = em.vec_shuffle(scan0, scan0, &[3, 3, 3, 3]);
        let mid_ramp = em.binop(fast_add_op, InstFlags::NONE, mid_splat, ramp_lo);
        let m_mid = em.icmp(fast_cmp_pred, scan1_raw, mid_ramp, TypeId::V128_I32);
        let scan1 = em.vec_select(m_mid, scan1_raw, mid_ramp);

        // Carry combine (non-wrapping `Add` + `Slt`/`vpminsd` when `use_signed_fast`):
        let cr0 = em.binop(fast_add_op, InstFlags::NONE, carry8_splat, ramp_lo);
        let cr1 = em.binop(fast_add_op, InstFlags::NONE, carry8_splat, ramp_hi);
        let m_fin0 = em.icmp(fast_cmp_pred, scan0, cr0, TypeId::V128_I32);
        let fin0 = em.vec_select(m_fin0, scan0, cr0);
        let m_fin1 = em.icmp(fast_cmp_pred, scan1, cr1, TypeId::V128_I32);
        let fin1 = em.vec_select(m_fin1, scan1, cr1);
        let carry8_next = em.vec_shuffle(fin1, fin1, &[3, 3, 3, 3]);

        // Store 8 cells (`dp_ptr8 + 0` and `dp_ptr8 + 16`).
        em.store(dp_ptr8, fin0, plan.store_align);
        let c16_st = em.const_int(TypeId::I64, 16);
        let dp_ptr8_hi = em.ptr_offset(dp_ptr8, c16_st);
        em.store(dp_ptr8_hi, fin1, plan.store_align);

        // Advance stepped pointers and decrement counter (`sub` + `cbnz`).
        let dp_ptr8_next = em.ptr_offset(dp_ptr8, c32_pre);
        let mut i32_ptr8_nexts: Vec<ValueId> = Vec::with_capacity(i32_ptr8_phis.len());
        for &(_, p) in &i32_ptr8_phis {
            i32_ptr8_nexts.push(em.ptr_offset(p, c32_pre));
        }
        let mut byte_ptr8_nexts: Vec<ValueId> = Vec::with_capacity(byte_ptr8_phis.len());
        for &(_, p) in &byte_ptr8_phis {
            byte_ptr8_nexts.push(em.ptr_offset(p, c8_pre));
        }
        let cnt8_next = em.binop(Opcode::Sub, InstFlags::NONE, cnt8, c1_pre);
        let cont8 = em.icmp(ICmpPred::Ne, cnt8_next, c0_pre, TypeId::I1);
        em.branch(cont8, vec_loop8, vec_epi4_chk);

        set_phi_incoming_val(em.func, cnt8_phi, vec_loop8, cnt8_next);
        set_phi_incoming_val(em.func, carry8_phi, vec_loop8, carry8_next);
        set_phi_incoming_val(em.func, dp_ptr8_phi, vec_loop8, dp_ptr8_next);
        for (&(pid, _), &next_p) in i32_ptr8_phis.iter().zip(&i32_ptr8_nexts) {
            set_phi_incoming_val(em.func, pid, vec_loop8, next_p);
        }
        for (&(pid, _), &next_p) in byte_ptr8_phis.iter().zip(&byte_ptr8_nexts) {
            set_phi_incoming_val(em.func, pid, vec_loop8, next_p);
        }
        epi_carry_incomings.push((vec_loop8, carry8_next));
    }

    // 7. `vec_epi4_chk`: dispatch optional single 4-lane epilogue chunk if `rem_after8 >= 4`.
    em.bb = vec_epi4_chk;
    let (_, epi_carry_splat) = em.phi(TypeId::V128_I32, &epi_carry_incomings);
    let c4_epi = em.const_int(TypeId::I64, 4);
    let has4 = em.icmp(ICmpPred::Uge, rem_after8, c4_epi, TypeId::I1);
    em.branch(has4, vec_step4, vec_post);

    // 8. `vec_step4`: single 4-lane `V128_I32` Hillis-Steele chunk at element offset `done8`.
    em.bb = vec_step4;
    let done8_bytes4 = em.binop(Opcode::Shl, InstFlags::NONE, done8, c2_64);
    let mut loaded_i32_4: FxHashMap<(ValueId, i64), ValueId> = FxHashMap::default();
    for &(base, off, align) in &i32_loads {
        let bi = unique_i32_bases.iter().position(|&b| b == base).unwrap();
        let base_p = em.ptr_offset(i32_base_init[bi], done8_bytes4);
        let p = if off == 0 {
            base_p
        } else {
            let c = em.const_int(TypeId::I64, off as i128 as u128);
            em.ptr_offset(base_p, c)
        };
        loaded_i32_4.insert((base, off), em.load(p, TypeId::V128_I32, align));
    }
    let mut loaded_bytes_4: FxHashMap<ByteAddrBase, ValueId> = FxHashMap::default();
    for (bi, &baddr) in byte_loads.iter().enumerate() {
        let bp = em.ptr_offset(byte_base_init[bi], done8);
        let raw32 = em.load(bp, TypeId::I32, 1);
        let splat32 = em.vec_splat(raw32, TypeId::V128_I32);
        let as_v8 = em.cast(Opcode::Bitcast, splat32, TypeId::V128_I8);
        let u16_raw = em.vec_shuffle(as_v8, zero_v8, &ZIP1_16B);
        let u16_vec = em.cast(Opcode::Bitcast, u16_raw, TypeId::V128_I16);
        let lo_raw = em.vec_shuffle(u16_vec, zero_v16, &ZIP1_8H);
        let lo_i32 = em.cast(Opcode::Bitcast, lo_raw, TypeId::V128_I32);
        loaded_bytes_4.insert(baddr, lo_i32);
    }
    let env4 = GuardedEmitEnv {
        inv_map: &inv_map,
        splat_i32: &splat_i32,
        const_i32: &const_i32,
        cmp_byte_splat: &cmp_byte_splat,
        loaded_i32: &loaded_i32_4,
        loaded_bytes: &loaded_bytes_4,
        ones_v32,
        zero_v32,
    };
    let mut a4 = emit_guarded_expr_half(&mut em, &plan.a_expr, &env4);
    if use_signed_fast {
        a4 = clamp_u32_to_cap(&mut em, a4, pad_vec, zero_v32, use_sse41);
    }
    let scan4 = emit_hillis_steele_4(&mut em, a4, pad_vec, step1_vec, step2_vec, use_signed_fast);
    let cr4 = em.binop(fast_add_op, InstFlags::NONE, epi_carry_splat, ramp_lo);
    let m_fin4 = em.icmp(fast_cmp_pred, scan4, cr4, TypeId::V128_I32);
    let fin4 = em.vec_select(m_fin4, scan4, cr4);
    let dp_ptr4 = em.ptr_offset(dp_w_lo_ptr, done8_bytes4);
    em.store(dp_ptr4, fin4, plan.store_align);
    let done4 = em.binop(Opcode::Add, InstFlags::NONE, done8, c4_epi);
    em.jump(vec_post);

    // 9. `vec_post`: hand off exact remaining `0..3` elements to untouched scalar `hdr`.
    em.bb = vec_post;
    let (_, final_done) = em.phi(TypeId::I64, &[(vec_epi4_chk, done8), (vec_step4, done4)]);
    let handoff_j = em.binop(Opcode::Add, InstFlags::NONE, j_start, final_done);
    match plan.iv {
        GuardedLoopIv::EnumeratePtr {
            j_phi_id,
            ptr_phi_id,
            ptr_start,
            ..
        } => {
            let handoff_ptr = em.ptr_offset(ptr_start, final_done);
            em.jump(plan.hdr);
            add_phi_incoming(em.func, j_phi_id, vec_post, handoff_j);
            add_phi_incoming(em.func, ptr_phi_id, vec_post, handoff_ptr);
        }
        GuardedLoopIv::Counted { j_phi_id, .. } => {
            em.jump(plan.hdr);
            add_phi_incoming(em.func, j_phi_id, vec_post, handoff_j);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn wire_single_block_exit_direct(
    func: &mut Function,
    dom: &DomTree,
    hdr: BlockId,
    vec_post: BlockId,
    exit_bb: BlockId,
    dp_val: ValueId,
    carry_vec: ValueId,
    iv_next: ValueId,
    iv_vec: ValueId,
) {
    // 1. Update any existing Phis in `exit_bb`.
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
            let mapped = if v == dp_val {
                carry_vec
            } else if v == iv_next {
                iv_vec
            } else {
                v
            };
            add_phi_incoming(func, *pid, vec_post, mapped);
        }
    }

    // 2. For direct uses of `dp_val` or `iv_next` outside `hdr`, insert merge Phis at top of `exit_bb`.
    for (orig_v, vec_v) in [(dp_val, carry_vec), (iv_next, iv_vec)] {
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
                if crate::passes::util::inst_value_uses(func, &inst).contains(&orig_v) {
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
    dp_val: ValueId,
    carry_vec: ValueId,
    iv_next: ValueId,
    iv_vec: ValueId,
    elem_ty: TypeId,
    iv_ty: TypeId,
) {
    let mut em = BlockEmitter {
        func,
        bb: exit_merge,
    };
    let (_, merged_dp) = em.phi(elem_ty, &[(hdr, dp_val), (vec_post, carry_vec)]);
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
                if v == dp_val {
                    em.func.operand_pool[start + i + 1] = merged_dp.raw();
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

fn hoist_expr_splats(
    em: &mut BlockEmitter<'_>,
    expr: &VecExpr,
    vec_ty: TypeId,
    elem_bytes: u32,
    cache: &mut FxHashMap<ValueId, ValueId>,
    const_cache: &mut FxHashMap<u128, ValueId>,
) {
    match expr {
        VecExpr::ConstSplat(bits) => {
            const_cache
                .entry(*bits)
                .or_insert_with(|| em.const_vec_splat_int(vec_ty, elem_bytes, *bits));
        }
        VecExpr::Splat(v) => {
            cache
                .entry(*v)
                .or_insert_with(|| em.vec_splat(*v, vec_ty));
        }
        VecExpr::Load { .. } => {}
        VecExpr::Unary { x, .. } => {
            hoist_expr_splats(em, x, vec_ty, elem_bytes, cache, const_cache);
        }
        VecExpr::Binary { lhs, rhs, .. } => {
            hoist_expr_splats(em, lhs, vec_ty, elem_bytes, cache, const_cache);
            hoist_expr_splats(em, rhs, vec_ty, elem_bytes, cache, const_cache);
        }
        VecExpr::CmpSelect {
            cmp_lhs,
            cmp_rhs,
            true_val,
            false_val,
            ..
        } => {
            hoist_expr_splats(em, cmp_lhs, vec_ty, elem_bytes, cache, const_cache);
            hoist_expr_splats(em, cmp_rhs, vec_ty, elem_bytes, cache, const_cache);
            hoist_expr_splats(em, true_val, vec_ty, elem_bytes, cache, const_cache);
            hoist_expr_splats(em, false_val, vec_ty, elem_bytes, cache, const_cache);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_vec_expr(
    em: &mut BlockEmitter<'_>,
    expr: &VecExpr,
    iv: ValueId,
    iv_ty: TypeId,
    elem_bytes: u32,
    vec_ty: TypeId,
    splat_cache: &FxHashMap<ValueId, ValueId>,
    const_splat_cache: &FxHashMap<u128, ValueId>,
) -> ValueId {
    match expr {
        VecExpr::ConstSplat(bits) => const_splat_cache[bits],
        VecExpr::Splat(v) => splat_cache[v],
        VecExpr::Load {
            base,
            const_byte_off,
            ext,
            align,
        } => {
            let p = emit_elem_ptr(em, *base, iv, iv_ty, elem_bytes, *const_byte_off, *ext);
            em.load(p, vec_ty, *align)
        }
        VecExpr::Unary { op, x } => {
            let vx = emit_vec_expr(
                em,
                x,
                iv,
                iv_ty,
                elem_bytes,
                vec_ty,
                splat_cache,
                const_splat_cache,
            );
            em.unop(*op, InstFlags::NONE, vx)
        }
        VecExpr::Binary { op, lhs, rhs } => {
            let vl = emit_vec_expr(
                em,
                lhs,
                iv,
                iv_ty,
                elem_bytes,
                vec_ty,
                splat_cache,
                const_splat_cache,
            );
            let vr = emit_vec_expr(
                em,
                rhs,
                iv,
                iv_ty,
                elem_bytes,
                vec_ty,
                splat_cache,
                const_splat_cache,
            );
            em.binop(*op, InstFlags::NONE, vl, vr)
        }
        VecExpr::CmpSelect {
            pred,
            cmp_lhs,
            cmp_rhs,
            true_val,
            false_val,
        } => {
            let cl = emit_vec_expr(
                em,
                cmp_lhs,
                iv,
                iv_ty,
                elem_bytes,
                vec_ty,
                splat_cache,
                const_splat_cache,
            );
            let cr = emit_vec_expr(
                em,
                cmp_rhs,
                iv,
                iv_ty,
                elem_bytes,
                vec_ty,
                splat_cache,
                const_splat_cache,
            );
            let tv = emit_vec_expr(
                em,
                true_val,
                iv,
                iv_ty,
                elem_bytes,
                vec_ty,
                splat_cache,
                const_splat_cache,
            );
            let fv = emit_vec_expr(
                em,
                false_val,
                iv,
                iv_ty,
                elem_bytes,
                vec_ty,
                splat_cache,
                const_splat_cache,
            );
            let mask_ty = vec_ty.vec_mask_type().unwrap();
            let mask = em.icmp(*pred, cl, cr, mask_ty);
            em.vec_select(mask, tv, fv)
        }
    }
}

fn emit_elem_ptr(
    em: &mut BlockEmitter<'_>,
    base: ValueId,
    iv: ValueId,
    iv_ty: TypeId,
    elem_bytes: u32,
    const_byte_off: i64,
    ext: AddrIndexExt,
) -> ValueId {
    let base_adj = if const_byte_off == 0 {
        base
    } else {
        let c = em.const_int(TypeId::I64, const_byte_off as i128 as u128);
        em.ptr_offset(base, c)
    };
    let (idx_val, off_ty) = match ext {
        AddrIndexExt::None => (iv, iv_ty),
        AddrIndexExt::ZExt64 => (em.cast(Opcode::ZExt, iv, TypeId::I64), TypeId::I64),
        AddrIndexExt::SExt64 => (em.cast(Opcode::SExt, iv, TypeId::I64), TypeId::I64),
    };
    let scaled = if elem_bytes == 1 {
        idx_val
    } else {
        let sh = em.const_int(off_ty, u128::from(elem_bytes.trailing_zeros()));
        em.binop(Opcode::Shl, InstFlags::NONE, idx_val, sh)
    };
    em.ptr_offset(base_adj, scaled)
}

fn mul_lane_const(c_bits: u128, factor: u128, elem_bits: u8, signed: bool) -> u128 {
    if signed {
        let cs = sign_extend_bits(c_bits, elem_bits);
        mask_bits((cs.wrapping_mul(factor as i128)) as u128, elem_bits)
    } else {
        let cu = mask_bits(c_bits, elem_bits);
        mask_bits(cu.wrapping_mul(factor), elem_bits)
    }
}

fn preheader_jumps_to(func: &Function, ph: BlockId, target: BlockId) -> bool {
    block_jumps_to(func, ph, target)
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

    fn vec_udot(&mut self, acc: ValueId, a: ValueId, b: ValueId) -> ValueId {
        self.emit_val(
            Opcode::VecUDot,
            InstFlags::NONE,
            TypeId::V128_I32,
            ValueFlags::NONE,
            &[acc.raw(), a.raw(), b.raw()],
            0,
        )
        .1
    }

    fn vec_sad_zero(&mut self, acc: ValueId, x: ValueId) -> ValueId {
        self.emit_val(
            Opcode::VecSadZero,
            InstFlags::NONE,
            TypeId::V128_I64,
            ValueFlags::NONE,
            &[acc.raw(), x.raw()],
            0,
        )
        .1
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

    fn const_int(&mut self, ty: TypeId, raw_bits: u128) -> ValueId {
        let bits = ty.int_bits().unwrap_or(64);
        let masked = mask_bits(raw_bits, bits);
        if masked == 0 {
            self.emit_val(Opcode::ConstZero, InstFlags::NONE, ty, ValueFlags::CONST, &[], 0)
                .1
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

    fn const_vec_lanes(&mut self, vec_ty: TypeId, elem_bytes: u32, lane_bits: &[u128]) -> ValueId {
        let mut bytes = [0u8; 64];
        let eb = elem_bytes as usize;
        for (i, &bits) in lane_bits.iter().enumerate() {
            bytes[i * eb..(i + 1) * eb].copy_from_slice(&bits.to_le_bytes()[..eb]);
        }
        let len = (lane_bits.len() * eb) as u8;
        let cidx = self.func.aux_consts.len() as u32;
        self.func.aux_consts.push(ConstData::Vec { bytes, len });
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

    fn const_vec_splat_int(&mut self, vec_ty: TypeId, elem_bytes: u32, bits: u128) -> ValueId {
        let (_, _, lanes) = vec_ty.vec_info().unwrap();
        let arr = vec![bits; lanes as usize];
        self.const_vec_lanes(vec_ty, elem_bytes, &arr)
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

    fn store(&mut self, ptr: ValueId, val: ValueId, align: u32) {
        self.emit_void(Opcode::Store, InstFlags::NONE, &[ptr.raw(), val.raw(), align], 0);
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

    fn vec_swizzle(&mut self, table: ValueId, indices: ValueId) -> ValueId {
        let vec_ty = self.func.value_type(table).unwrap();
        self.emit_val(Opcode::VecSwizzle, InstFlags::NONE, vec_ty, ValueFlags::NONE, &[table.raw(), indices.raw()], 0).1
    }

    fn vec_shuffle(&mut self, a: ValueId, b: ValueId, mask: &[u8]) -> ValueId {
        let vec_ty = self.func.value_type(a).unwrap();
        let aux = self.func.aux_shuffles.len() as u16;
        let sm = ShuffleMask::from_slice(mask).unwrap();
        self.func.aux_shuffles.push(sm);
        self.emit_val(
            Opcode::VecShuffle,
            InstFlags::NONE,
            vec_ty,
            ValueFlags::NONE,
            &[a.raw(), b.raw()],
            aux,
        )
        .1
    }

    fn vec_select(&mut self, mask: ValueId, t: ValueId, f: ValueId) -> ValueId {
        let vec_ty = self.func.value_type(t).unwrap();
        self.emit_val(
            Opcode::VecSelect,
            InstFlags::NONE,
            vec_ty,
            ValueFlags::NONE,
            &[mask.raw(), t.raw(), f.raw()],
            0,
        )
        .1
    }

    fn vec_extract_lane(&mut self, vec: ValueId, lane: u8, scalar_ty: TypeId) -> ValueId {
        self.emit_val(
            Opcode::VecExtractLane,
            InstFlags::NONE,
            scalar_ty,
            ValueFlags::NONE,
            &[vec.raw()],
            u16::from(lane),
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

fn insert_const_int_before_local(
    func: &mut Function,
    before: InstId,
    ty: TypeId,
    raw_bits: u128,
) -> ValueId {
    let bits = ty.int_bits().unwrap_or(64);
    let masked = mask_bits(raw_bits, bits);
    let inst_id = InstId::from_usize(func.insts.len());
    let val = func.alloc_value(inst_id.raw(), ty, ValueFlags::CONST);
    let inst = if masked == 0 {
        Inst {
            op: Opcode::ConstZero,
            flags: InstFlags::NONE,
            result: val,
            ops_start: 0,
            ops_len: 0,
            aux: 0,
        }
    } else {
        let cidx = func.aux_consts.len() as u32;
        func.aux_consts.push(ConstData::Int(masked));
        Inst {
            op: Opcode::ConstInt,
            flags: InstFlags::NONE,
            result: val,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        }
    };
    func.insert_inst_before(before, inst);
    val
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

fn replace_phi_pred(func: &mut Function, phi_id: InstId, old_pred: BlockId, new_pred: BlockId) {
    let inst = func.insts[phi_id.index()];
    let (start, len) = operand_pool_span(func, &inst);
    let mut i = 0;
    while i + 1 < len {
        if func.operand_pool[start + i] == old_pred.raw() {
            func.operand_pool[start + i] = new_pred.raw();
            return;
        }
        i += 2;
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, DataSection, ICmpPred, InstFlags, InterpConfig, InterpValue, ModuleBuilder,
        Opcode, TargetSpec, TypeId, ValueFlags,
    };
    use wz_target::OptLevel;

    use super::*;
    use crate::fuzz::diff_check_pass;

    fn i32_slice_bytes(vals: &[i32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Builds an edit-distance DP row update module:
    /// `for j in 1..n: dp[j] = min(min(dp[j] + 1, prev[j-1] + 2), carry + 1); carry = dp[j]`.
    fn build_dp_row_module(
        target: TargetSpec,
        dp_init: &[i32],
        prev_init: &[i32],
        no_alias: bool,
        with_nsw: bool,
    ) -> (Module, wz_ir::FuncId) {
        let mut mb = ModuleBuilder::new(target);
        let dp_data = mb.add_data("dp_buf", 4, DataSection::Data, i32_slice_bytes(dp_init));
        let prev_data = mb.add_data("prev_buf", 4, DataSection::Rodata, i32_slice_bytes(prev_init));

        let kernel = mb.declare_function(
            "dp_row_kernel",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(kernel);
            let dp = fb.param(0);
            let prev = fb.param(1);
            let n = fb.param(2);
            if no_alias {
                fb.add_value_flags(dp, ValueFlags::NO_ALIAS);
                fb.add_value_flags(prev, ValueFlags::NO_ALIAS);
            }

            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit_bb = fb.create_block();

            fb.switch_to_block(ph);
            let carry0 = fb.load(dp, TypeId::I32, 4);
            let one64 = fb.const_int(TypeId::I64, 1);
            let two64 = fb.const_int(TypeId::I64, 2);
            let one32 = fb.const_int(TypeId::I32, 1);
            let two32 = fb.const_int(TypeId::I32, 2);
            let neg4 = fb.const_int(TypeId::I64, (-4i64) as u64 as u128);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (j_phi_id, j_phi) = fb.phi(TypeId::I64, &[(ph, one64)]);
            let (c_phi_id, c_phi) = fb.phi(TypeId::I32, &[(ph, carry0)]);
            let cond = fb.icmp(ICmpPred::Ult, j_phi, n);
            fb.branch(cond, body, exit_bb);

            fb.switch_to_block(body);
            let off_j = fb.binop(Opcode::Shl, InstFlags::NONE, j_phi, two64);
            let dp_j_ptr = fb.ptr_offset(dp, off_j);
            let dp_old = fb.load(dp_j_ptr, TypeId::I32, 4);
            let up = fb.binop(Opcode::Add, InstFlags::NSW, dp_old, one32);

            let off_jm1 = fb.add(off_j, neg4);
            let prev_ptr = fb.ptr_offset(prev, off_jm1);
            let prev_v = fb.load(prev_ptr, TypeId::I32, 4);
            let diag = fb.binop(Opcode::Add, InstFlags::NSW, prev_v, two32);

            let cmp_a = fb.icmp(ICmpPred::Slt, up, diag);
            let a_val = fb.select(cmp_a, up, diag);

            let add_flags = if with_nsw {
                InstFlags::NSW
            } else {
                InstFlags::NONE
            };
            let left = fb.binop(Opcode::Add, add_flags, c_phi, one32);
            let cmp_f = fb.icmp(ICmpPred::Slt, a_val, left);
            let dp_new = fb.select(cmp_f, a_val, left);
            fb.store(dp_j_ptr, dp_new, 4);

            let j_next = fb.binop(Opcode::Add, InstFlags::NUW, j_phi, one64);
            fb.add_phi_incoming(j_phi_id, body, j_next);
            fb.add_phi_incoming(c_phi_id, body, dp_new);
            fb.jump(hdr);

            fb.switch_to_block(exit_bb);
            fb.ret(&[c_phi]);
            fb.finish();
        }

        let driver = mb.declare_function(
            "driver",
            vec![TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let n = fb.param(0);
            let dp_p = fb.addr_of_data(dp_data);
            let prev_p = fb.addr_of_data(prev_data);
            let res = fb.call(kernel, &[dp_p, prev_p, n], TypeId::I32, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }

        (mb.finish(), driver)
    }

    fn has_vector_shuffle(func: &Function) -> bool {
        (0..func.blocks.len()).any(|bi| {
            func.block_insts(BlockId::from_usize(bi))
                .any(|iid| func.insts[iid.index()].op == Opcode::VecShuffle)
        })
    }

    #[test]
    fn prefix_scan_vectorizes_dp_row_with_exact_parity() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let dp_init: Vec<i32> = (0i32..35).map(|i| (i * 7 + 13) % 29).collect();
        let prev_init: Vec<i32> = (0i32..35).map(|i| (i * 11 + 3) % 23).collect();

        let (module, driver) = build_dp_row_module(target, &dp_init, &prev_init, true, true);
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        let mut last_after = None;
        for n in [1i64, 2, 4, 5, 8, 9, 13, 17, 35] {
            let after = diff_check_pass(
                &module,
                &PrefixScanPass,
                driver,
                &[InterpValue::i64(n)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            last_after = Some(after);
        }

        let after_mod = last_after.unwrap();
        let kernel_fn = after_mod
            .functions
            .iter()
            .find(|f| f.name == "dp_row_kernel")
            .unwrap();
        assert!(
            has_vector_shuffle(kernel_fn),
            "expected Hillis-Steele VecShuffle in vectorized dp_row_kernel"
        );
    }

    #[test]
    fn prefix_scan_suppressed_under_os() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let dp_init: Vec<i32> = (0..20).collect();
        let prev_init: Vec<i32> = (0..20).map(|x| x * 2).collect();
        let (module, driver) = build_dp_row_module(target, &dp_init, &prev_init, true, true);

        let cfg = OptPipelineConfig::for_level(OptLevel::Size, target);
        let after = diff_check_pass(
            &module,
            &PrefixScanPass,
            driver,
            &[InterpValue::i64(20)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        let kernel_fn = after
            .functions
            .iter()
            .find(|f| f.name == "dp_row_kernel")
            .unwrap();
        assert!(
            !has_vector_shuffle(kernel_fn),
            "PrefixScanPass must be suppressed under -Os"
        );
    }

    #[test]
    fn prefix_scan_rejects_aliasing_and_wrapping_overflow() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let dp_init: Vec<i32> = (0..20).map(|i| 100 - i).collect();
        let prev_init: Vec<i32> = (0..20).map(|i| i * 3).collect();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        // 1. Aliasing buffers (no NO_ALIAS flag) must be rejected.
        let (mod_alias, drv_alias) =
            build_dp_row_module(target, &dp_init, &prev_init, false, true);
        let after_alias = diff_check_pass(
            &mod_alias,
            &PrefixScanPass,
            drv_alias,
            &[InterpValue::i64(20)],
            cfg.clone(),
            InterpConfig::default(),
        )
        .unwrap();
        let k_alias = after_alias
            .functions
            .iter()
            .find(|f| f.name == "dp_row_kernel")
            .unwrap();
        assert!(
            !has_vector_shuffle(k_alias),
            "PrefixScanPass must reject MayAlias buffers"
        );

        // 2. Missing NSW on carry add must be rejected.
        let (mod_wrap, drv_wrap) =
            build_dp_row_module(target, &dp_init, &prev_init, true, false);
        let after_wrap = diff_check_pass(
            &mod_wrap,
            &PrefixScanPass,
            drv_wrap,
            &[InterpValue::i64(20)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        let k_wrap = after_wrap
            .functions
            .iter()
            .find(|f| f.name == "dp_row_kernel")
            .unwrap();
        assert!(
            !has_vector_shuffle(k_wrap),
            "PrefixScanPass must reject wrapping carry Add without NSW"
        );
    }

    #[test]
    fn prefix_scan_single_block_mem_carry_exact_parity() {
        // Single-block counted loop reading `dp[j - 1]` from memory with unsigned saturating add.
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let dp_init: Vec<i32> = (0i32..25).map(|i| ((i * 13 + 5) % 40) + 1).collect();
        let mut mb = ModuleBuilder::new(target);
        let dp_data = mb.add_data("dp_sb", 4, DataSection::Data, i32_slice_bytes(&dp_init));

        let kernel = mb.declare_function(
            "dp_single_block",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(kernel);
            let dp = fb.param(0);
            let n = fb.param(1);
            fb.add_value_flags(dp, ValueFlags::NO_ALIAS);

            let ph = fb.create_block();
            let hdr = fb.create_block();
            let exit_bb = fb.create_block();

            fb.switch_to_block(ph);
            let one64 = fb.const_int(TypeId::I64, 1);
            let two64 = fb.const_int(TypeId::I64, 2);
            let one32 = fb.const_int(TypeId::I32, 1);
            let neg4 = fb.const_int(TypeId::I64, (-4i64) as u64 as u128);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (j_phi_id, j_phi) = fb.phi(TypeId::I64, &[(ph, one64)]);
            let off_j = fb.binop(Opcode::Shl, InstFlags::NONE, j_phi, two64);
            let dp_j_ptr = fb.ptr_offset(dp, off_j);
            let dp_old = fb.load(dp_j_ptr, TypeId::I32, 4);
            let off_jm1 = fb.add(off_j, neg4);
            let dp_jm1_ptr = fb.ptr_offset(dp, off_jm1);
            let prev_dp = fb.load(dp_jm1_ptr, TypeId::I32, 4);
            let left = fb.binop(Opcode::Add, InstFlags::NSW, prev_dp, one32);
            let cmp = fb.icmp(ICmpPred::Slt, dp_old, left);
            let dp_new = fb.select(cmp, dp_old, left);
            fb.store(dp_j_ptr, dp_new, 4);
            let j_next = fb.binop(Opcode::Add, InstFlags::NUW, j_phi, one64);
            let cond = fb.icmp(ICmpPred::Ult, j_next, n);
            fb.add_phi_incoming(j_phi_id, hdr, j_next);
            fb.branch(cond, hdr, exit_bb);

            fb.switch_to_block(exit_bb);
            fb.ret(&[dp_new]);
            fb.finish();
        }

        let driver = mb.declare_function(
            "driver_sb",
            vec![TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let n = fb.param(0);
            let dp_p = fb.addr_of_data(dp_data);
            let res = fb.call(kernel, &[dp_p, n], TypeId::I32, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }

        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut last_after = None;
        for n in [2i64, 5, 8, 9, 17, 25] {
            let after = diff_check_pass(
                &module,
                &PrefixScanPass,
                driver,
                &[InterpValue::i64(n)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            last_after = Some(after);
        }
        let after_mod = last_after.unwrap();
        let kfn = after_mod
            .functions
            .iter()
            .find(|f| f.name == "dp_single_block")
            .unwrap();
        assert!(
            has_vector_shuffle(kfn),
            "expected vectorization of single-block DP loop"
        );
    }

    #[test]
    fn prefix_scan_rejects_same_base_bitcast_ptr_offset() {
        // A1 regression: `Bitcast(PtrOffset(dp_orig, 100))` reading `dp[j - 1]` via `-104`
        // shares the same underlying base object as `dp_orig` and MUST NOT return `NoAlias`.
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let dp_init: Vec<i32> = (0i32..40).map(|i| 50 - i).collect();
        let mut mb = ModuleBuilder::new(target);
        let dp_data = mb.add_data("dp_alias", 4, DataSection::Data, i32_slice_bytes(&dp_init));

        let kernel = mb.declare_function(
            "dp_same_base_bitcast",
            vec![TypeId::PTR],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(kernel);
            let dp_orig = fb.param(0);
            fb.add_value_flags(dp_orig, ValueFlags::NO_ALIAS);

            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit_bb = fb.create_block();

            fb.switch_to_block(ph);
            let carry0 = fb.load(dp_orig, TypeId::I32, 4);
            let off100 = fb.const_int(TypeId::I64, 100);
            let dp_off100 = fb.ptr_offset(dp_orig, off100);
            let dp_alias = fb.cast(Opcode::Bitcast, dp_off100, TypeId::PTR);
            let n16 = fb.const_int(TypeId::I64, 16);
            let one64 = fb.const_int(TypeId::I64, 1);
            let two64 = fb.const_int(TypeId::I64, 2);
            let one32 = fb.const_int(TypeId::I32, 1);
            let two32 = fb.const_int(TypeId::I32, 2);
            let neg104 = fb.const_int(TypeId::I64, (-104i64) as u64 as u128);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (j_phi_id, j_phi) = fb.phi(TypeId::I64, &[(ph, one64)]);
            let (c_phi_id, c_phi) = fb.phi(TypeId::I32, &[(ph, carry0)]);
            let cond = fb.icmp(ICmpPred::Ult, j_phi, n16);
            fb.branch(cond, body, exit_bb);

            fb.switch_to_block(body);
            let off_j = fb.binop(Opcode::Shl, InstFlags::NONE, j_phi, two64);
            let dp_j_ptr = fb.ptr_offset(dp_orig, off_j);
            // `(dp_orig + 100) + (j * 4 - 104) == &dp_orig[j - 1]`.
            let off_alias = fb.add(off_j, neg104);
            let alias_ptr = fb.ptr_offset(dp_alias, off_alias);
            let aliased_prev = fb.load(alias_ptr, TypeId::I32, 4);
            let a_val = fb.binop(Opcode::Add, InstFlags::NSW, aliased_prev, two32);

            let left = fb.binop(Opcode::Add, InstFlags::NSW, c_phi, one32);
            let cmp = fb.icmp(ICmpPred::Slt, a_val, left);
            let dp_new = fb.select(cmp, a_val, left);
            fb.store(dp_j_ptr, dp_new, 4);

            let j_next = fb.binop(Opcode::Add, InstFlags::NUW, j_phi, one64);
            fb.add_phi_incoming(j_phi_id, body, j_next);
            fb.add_phi_incoming(c_phi_id, body, dp_new);
            fb.jump(hdr);

            fb.switch_to_block(exit_bb);
            fb.ret(&[c_phi]);
            fb.finish();
        }

        let driver = mb.declare_function("driver_a1", vec![], vec![TypeId::I32], CallingConv::Rust);
        {
            let mut fb = mb.build_function(driver);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let dp_p = fb.addr_of_data(dp_data);
            let res = fb.call(kernel, &[dp_p], TypeId::I32, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }

        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let after = diff_check_pass(
            &module,
            &PrefixScanPass,
            driver,
            &[],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        let kfn = after
            .functions
            .iter()
            .find(|f| f.name == "dp_same_base_bitcast")
            .unwrap();
        assert!(
            !has_vector_shuffle(kfn),
            "PrefixScanPass must reject same-base Bitcast(PtrOffset(dp_orig, 100))"
        );
    }

    #[test]
    fn prefix_scan_rejects_wrapping_zext_sext_and_i32_ptr_offset() {
        // A2 regression: wrapping `ZExt64(Add(iv_i32, 16))`, `SExt64(Add(iv_i32, 16))`, and
        // wrapping `I32` `PtrOffset` must be rejected (zero OOB trap under `diff_check_pass`).
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        for mode in 0u8..3 {
            let dp_init: Vec<i32> = (0i32..20).map(|i| (i * 5 + 3) % 19).collect();
            let mut mb = ModuleBuilder::new(target);
            let dp_data = mb.add_data("dp_wrap", 4, DataSection::Data, i32_slice_bytes(&dp_init));

            let kernel = mb.declare_function(
                "dp_wrap_idx",
                vec![TypeId::PTR],
                vec![TypeId::I32],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(kernel);
                let dp = fb.param(0);
                fb.add_value_flags(dp, ValueFlags::NO_ALIAS);

                let ph = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let exit_bb = fb.create_block();

                fb.switch_to_block(ph);
                let carry0 = fb.load(dp, TypeId::I32, 4);
                let (j_start, j_end, pred, base_ptr) = match mode {
                    0 => {
                        let s = fb.const_int(TypeId::I32, u128::from(0xFFFF_FFF0u32));
                        let e = fb.const_int(TypeId::I32, u128::from(0xFFFF_FFFFu32));
                        (s, e, ICmpPred::Ult, dp)
                    }
                    1 => {
                        let s = fb.const_int(TypeId::I32, u128::from(0x7FFF_FFF0u32));
                        let e = fb.const_int(TypeId::I32, u128::from(0x7FFF_FFFFu32));
                        let shift_off = fb.const_int(TypeId::I64, 0x2_0000_0000u128);
                        let shifted = fb.ptr_offset(dp, shift_off);
                        (s, e, ICmpPred::Slt, shifted)
                    }
                    _ => {
                        let s = fb.const_int(TypeId::I32, u128::from(0x1FFF_FFF0u32));
                        let e = fb.const_int(TypeId::I32, u128::from(0x1FFF_FFFFu32));
                        let shift_off = fb.const_int(TypeId::I64, 0x8000_0000u128);
                        let shifted = fb.ptr_offset(dp, shift_off);
                        (s, e, ICmpPred::Slt, shifted)
                    }
                };
                let one32 = fb.const_int(TypeId::I32, 1);
                let two32 = fb.const_int(TypeId::I32, 2);
                let two64 = fb.const_int(TypeId::I64, 2);
                let c16 = fb.const_int(TypeId::I32, 16);
                let c64 = fb.const_int(TypeId::I32, 64);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (j_phi_id, j_phi) = fb.phi(TypeId::I32, &[(ph, j_start)]);
                let (c_phi_id, c_phi) = fb.phi(TypeId::I32, &[(ph, carry0)]);
                let cond = fb.icmp(pred, j_phi, j_end);
                fb.branch(cond, body, exit_bb);

                fb.switch_to_block(body);
                let dp_j_ptr = match mode {
                    0 => {
                        let wrapped = fb.add(j_phi, c16); // wrapping I32 Add (no NUW!)
                        let idx64 = fb.cast(Opcode::ZExt, wrapped, TypeId::I64);
                        let off_j = fb.binop(Opcode::Shl, InstFlags::NONE, idx64, two64);
                        fb.ptr_offset(base_ptr, off_j)
                    }
                    1 => {
                        let wrapped = fb.add(j_phi, c16); // wrapping I32 Add (no NSW!)
                        let idx64 = fb.cast(Opcode::SExt, wrapped, TypeId::I64);
                        let off_j = fb.binop(Opcode::Shl, InstFlags::NONE, idx64, two64);
                        fb.ptr_offset(base_ptr, off_j)
                    }
                    _ => {
                        let scaled32 = fb.binop(Opcode::Shl, InstFlags::NONE, j_phi, two32);
                        let off32 = fb.add(scaled32, c64); // wrapping I32 Add (no NSW!)
                        fb.ptr_offset(base_ptr, off32)
                    }
                };
                let dp_old = fb.load(dp_j_ptr, TypeId::I32, 4);
                let a_val = fb.binop(Opcode::Add, InstFlags::NSW, dp_old, two32);
                let left = fb.binop(Opcode::Add, InstFlags::NSW, c_phi, one32);
                let cmp = fb.icmp(ICmpPred::Slt, a_val, left);
                let dp_new = fb.select(cmp, a_val, left);
                fb.store(dp_j_ptr, dp_new, 4);

                let j_next = fb.add(j_phi, one32);
                fb.add_phi_incoming(j_phi_id, body, j_next);
                fb.add_phi_incoming(c_phi_id, body, dp_new);
                fb.jump(hdr);

                fb.switch_to_block(exit_bb);
                fb.ret(&[c_phi]);
                fb.finish();
            }

            let driver =
                mb.declare_function("driver_a2", vec![], vec![TypeId::I32], CallingConv::Rust);
            {
                let mut fb = mb.build_function(driver);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let dp_p = fb.addr_of_data(dp_data);
                let res = fb.call(kernel, &[dp_p], TypeId::I32, None, None).unwrap();
                fb.ret(&[res]);
                fb.finish();
            }

            let module = mb.finish();
            let after = diff_check_pass(
                &module,
                &PrefixScanPass,
                driver,
                &[],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            let kfn = after
                .functions
                .iter()
                .find(|f| f.name == "dp_wrap_idx")
                .unwrap();
            assert!(
                !has_vector_shuffle(kfn),
                "PrefixScanPass mode {mode} must reject wrapping i32 index arithmetic"
            );
        }
    }

    #[test]
    fn prefix_scan_single_block_exit_with_unreachable_pred_and_direct_use() {
        // A4 regression: SingleBlock exit with an unreachable predecessor + direct non-Phi use.
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let dp_init: Vec<i32> = (0i32..24).map(|i| ((i * 7 + 3) % 31) + 1).collect();
        let mut mb = ModuleBuilder::new(target);
        let dp_data = mb.add_data("dp_a4", 4, DataSection::Data, i32_slice_bytes(&dp_init));

        let kernel = mb.declare_function(
            "dp_sb_dead_pred",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(kernel);
            let dp = fb.param(0);
            let n = fb.param(1);
            fb.add_value_flags(dp, ValueFlags::NO_ALIAS);

            let ph = fb.create_block();
            let hdr = fb.create_block();
            let exit_bb = fb.create_block();
            let dead_bb = fb.create_block();

            fb.switch_to_block(ph);
            let one64 = fb.const_int(TypeId::I64, 1);
            let two64 = fb.const_int(TypeId::I64, 2);
            let one32 = fb.const_int(TypeId::I32, 1);
            let neg4 = fb.const_int(TypeId::I64, (-4i64) as u64 as u128);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (j_phi_id, j_phi) = fb.phi(TypeId::I64, &[(ph, one64)]);
            let off_j = fb.binop(Opcode::Shl, InstFlags::NONE, j_phi, two64);
            let dp_j_ptr = fb.ptr_offset(dp, off_j);
            let dp_old = fb.load(dp_j_ptr, TypeId::I32, 4);
            let off_jm1 = fb.add(off_j, neg4);
            let dp_jm1_ptr = fb.ptr_offset(dp, off_jm1);
            let prev_dp = fb.load(dp_jm1_ptr, TypeId::I32, 4);
            let left = fb.binop(Opcode::Add, InstFlags::NSW, prev_dp, one32);
            let cmp = fb.icmp(ICmpPred::Slt, dp_old, left);
            let dp_new = fb.select(cmp, dp_old, left);
            fb.store(dp_j_ptr, dp_new, 4);
            let j_next = fb.binop(Opcode::Add, InstFlags::NUW, j_phi, one64);
            let cond = fb.icmp(ICmpPred::Ult, j_next, n);
            fb.add_phi_incoming(j_phi_id, hdr, j_next);
            fb.branch(cond, hdr, exit_bb);

            fb.switch_to_block(dead_bb);
            fb.jump(exit_bb);

            fb.switch_to_block(exit_bb);
            fb.ret(&[dp_new]);
            fb.finish();
        }

        let driver = mb.declare_function(
            "driver_a4",
            vec![TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let n = fb.param(0);
            let dp_p = fb.addr_of_data(dp_data);
            let res = fb.call(kernel, &[dp_p, n], TypeId::I32, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }

        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let after = diff_check_pass(
            &module,
            &PrefixScanPass,
            driver,
            &[InterpValue::i64(20)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        wz_ir::verify_module(&after).expect("post-pass module must verify");
        let kfn = after
            .functions
            .iter()
            .find(|f| f.name == "dp_sb_dead_pred")
            .unwrap();
        assert!(
            !has_vector_shuffle(kfn),
            "SingleBlock exit with unreachable pred + direct use must not vectorize into broken merge"
        );
    }

    /// Builds a Levenshtein-style multi-block cold-guarded `EnumeratePtr` inner DP row module:
    /// `for (j, &b_ch) in b[..n].iter().enumerate()`:
    ///   `v1[j + 1] = min(min(v0[j + 1].wrapping_add(1), v1[j].wrapping_add(1)), v0[j].wrapping_add((b_ch != a_ch) as u32))`
    /// with 4 cold bounds-check branches, stack-slot `Vec` header loads, and wrapping `u32` add.
    fn build_guarded_levenshtein_row_module(
        target: TargetSpec,
        v0_init: &[u32],
        v1_init: &[u32],
        b_bytes: &[u8],
        a_byte: u8,
        alias_v0_v1: bool,
        v0_len_override: Option<u64>,
    ) -> (Module, wz_ir::FuncId) {
        let mut mb = ModuleBuilder::new(target);
        let to_bytes = |vals: &[u32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };
        let v0_data = mb.add_data("lev_v0", 4, DataSection::Data, to_bytes(v0_init));
        let v1_data = mb.add_data("lev_v1", 4, DataSection::Data, to_bytes(v1_init));
        let b_data = mb.add_data("lev_b", 1, DataSection::Rodata, b_bytes.to_vec());
        let a_data = mb.add_data("lev_a", 1, DataSection::Rodata, vec![a_byte]);

        let kernel = mb.declare_function(
            "lev_row_guarded",
            vec![
                TypeId::PTR,
                TypeId::I64,
                TypeId::PTR,
                TypeId::I64,
                TypeId::PTR,
                TypeId::I64,
                TypeId::PTR,
            ],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(kernel);
            let v0_p = fb.param(0);
            let v0_len = fb.param(1);
            let v1_p = fb.param(2);
            let v1_len = fb.param(3);
            let b_p = fb.param(4);
            let b_len = fb.param(5);
            let a_p = fb.param(6);

            let ph = fb.create_block();
            let hdr = fb.create_block();
            let b0 = fb.create_block();
            let b1 = fb.create_block();
            let b2 = fb.create_block();
            let b3 = fb.create_block();
            let b4 = fb.create_block();
            let p0 = fb.create_block();
            let p1 = fb.create_block();
            let p2 = fb.create_block();
            let p3 = fb.create_block();
            let exit_bb = fb.create_block();

            let s_v0 = fb.create_slot(16, 8);
            let s_v1 = fb.create_slot(16, 8);

            fb.switch_to_block(ph);
            let c0 = fb.const_int(TypeId::I64, 0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let c2 = fb.const_int(TypeId::I64, 2);
            let c8 = fb.const_int(TypeId::I64, 8);
            let one32 = fb.const_int(TypeId::I32, 1);
            let null_p = fb.const_zero(TypeId::PTR);
            let v0_ptr_slot = fb.addr_of_slot(s_v0);
            let v0_len_slot = fb.ptr_offset(v0_ptr_slot, c8);
            let v1_ptr_slot = fb.addr_of_slot(s_v1);
            let v1_len_slot = fb.ptr_offset(v1_ptr_slot, c8);
            fb.store(v0_ptr_slot, v0_p, 8);
            fb.store(v0_len_slot, v0_len, 8);
            fb.store(v1_ptr_slot, v1_p, 8);
            fb.store(v1_len_slot, v1_len, 8);
            let b_end = fb.ptr_offset(b_p, b_len);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (j_phi_id, j_phi) = fb.phi(TypeId::I64, &[(ph, c0)]);
            let (bp_phi_id, bp_phi) = fb.phi(TypeId::PTR, &[(ph, b_p)]);
            let at_end = fb.icmp(ICmpPred::Eq, bp_phi, b_end);
            let bp_step = fb.ptr_offset(bp_phi, c1);
            let bp_next = fb.select(at_end, bp_phi, bp_step);
            let elem_ptr = fb.select(at_end, null_p, bp_phi);
            let elem_int = fb.cast(Opcode::PtrToInt, elem_ptr, TypeId::I64);
            let is_null = fb.icmp(ICmpPred::Eq, elem_int, c0);
            fb.branch(is_null, exit_bb, b0);

            fb.switch_to_block(b0);
            let j_p1 = fb.add(j_phi, c1);
            let b_ch = fb.load(elem_ptr, TypeId::I8, 1);
            let a_ch = fb.load(a_p, TypeId::I8, 1);
            let ne = fb.icmp(ICmpPred::Ne, b_ch, a_ch);
            let cost = fb.cast(Opcode::ZExt, ne, TypeId::I32);
            let lv0_p = fb.load(v0_ptr_slot, TypeId::PTR, 8);
            let lv0_l = fb.load(v0_len_slot, TypeId::I64, 8);
            let g0 = fb.icmp(ICmpPred::Ult, j_p1, lv0_l);
            fb.branch(g0, b1, p0);

            fb.switch_to_block(b1);
            let off_p1 = fb.binop(Opcode::Shl, InstFlags::NONE, j_p1, c2);
            let v0_up_p = fb.ptr_offset(lv0_p, off_p1);
            let v0_up = fb.load(v0_up_p, TypeId::I32, 4);
            let d_up = fb.add(v0_up, one32);
            let lv1_p = fb.load(v1_ptr_slot, TypeId::PTR, 8);
            let lv1_l = fb.load(v1_len_slot, TypeId::I64, 8);
            let g1 = fb.icmp(ICmpPred::Ult, j_phi, lv1_l);
            fb.branch(g1, b2, p1);

            fb.switch_to_block(b2);
            let off_j = fb.binop(Opcode::Shl, InstFlags::NONE, j_phi, c2);
            let v1_j_p = fb.ptr_offset(lv1_p, off_j);
            let v1_j = fb.load(v1_j_p, TypeId::I32, 4);
            let d_left = fb.add(v1_j, one32);
            let cmp1 = fb.icmp(ICmpPred::Ult, d_up, d_left);
            let m1 = fb.select(cmp1, d_up, d_left);
            let g2 = fb.icmp(ICmpPred::Ult, j_phi, lv0_l);
            fb.branch(g2, b3, p2);

            fb.switch_to_block(b3);
            let v0_j_p = fb.ptr_offset(lv0_p, off_j);
            let v0_j = fb.load(v0_j_p, TypeId::I32, 4);
            let d_diag = fb.add(v0_j, cost);
            let cmp2 = fb.icmp(ICmpPred::Ult, m1, d_diag);
            let m2 = fb.select(cmp2, m1, d_diag);
            let g3 = fb.icmp(ICmpPred::Ult, j_p1, lv1_l);
            fb.branch(g3, b4, p3);

            fb.switch_to_block(b4);
            let v1_p1_p = fb.ptr_offset(lv1_p, off_p1);
            fb.store(v1_p1_p, m2, 4);
            fb.add_phi_incoming(j_phi_id, b4, j_p1);
            fb.add_phi_incoming(bp_phi_id, b4, bp_next);
            fb.jump(hdr);

            for pb in [p0, p1, p2, p3] {
                fb.switch_to_block(pb);
                fb.trap(wz_ir::TrapCode::BoundsCheck);
            }

            // Return a rolling hash of `v1[0..=b_len]` so every written lane is verified!
            fb.switch_to_block(exit_bb);
            let sh16 = fb.const_int(TypeId::I32, 16);
            let mid_idx = fb.binop(Opcode::LShr, InstFlags::NONE, b_len, c1);
            let [fin_v, mid_v] = [b_len, mid_idx].map(|idx| {
                let off = fb.binop(Opcode::Shl, InstFlags::NONE, idx, c2);
                let ptr = fb.ptr_offset(v1_p, off);
                fb.load(ptr, TypeId::I32, 4)
            });
            let ret_val = {
                let (op, rhs) = (Opcode::Shl, sh16);
                let shifted = fb.binop(op, InstFlags::NONE, mid_v, rhs);
                fb.binop(Opcode::Xor, InstFlags::NONE, fin_v, shifted)
            };
            fb.ret(&[ret_val]);
            fb.finish();
        }

        let driver = mb.declare_function(
            "driver_lev",
            vec![TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        let mut drv = mb.build_function(driver);
        let entry = drv.create_block();
        drv.switch_to_block(entry);
        let args = {
            let n = drv.param(0);
            let [v0_p, b_p, a_p] = [v0_data, b_data, a_data].map(|d| drv.addr_of_data(d));
            let v1_p = if alias_v0_v1 { v0_p } else { drv.addr_of_data(v1_data) };
            let [v0_l, v1_l] = [
                u128::from(v0_len_override.unwrap_or(v0_init.len() as u64)),
                v1_init.len() as u128,
            ]
            .map(|len| drv.const_int(TypeId::I64, len));
            [v0_p, v0_l, v1_p, v1_l, b_p, n, a_p]
        };
        let res = drv.call(kernel, &args, TypeId::I32, None, None).unwrap();
        drv.ret(&[res]);
        drv.finish();

        (mb.finish(), driver)
    }

    #[test]
    fn guarded_dp_vectorizes_levenshtein_row_with_exact_parity() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let v0_init: Vec<u32> = (0u32..40).map(|i| (i * 5 + 3) % 17 + i / 2).collect();
        let mut v1_init = vec![0u32; 40];
        v1_init[0] = 7;
        let b_bytes: Vec<u8> = b"kitten_sitting_levenshtein_vector_test!!".to_vec();
        let (module, driver) =
            build_guarded_levenshtein_row_module(target, &v0_init, &v1_init, &b_bytes, b't', false, None);
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);

        let mut last_after = None;
        for n in [0i64, 1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 23, 35] {
            let after = diff_check_pass(
                &module,
                &PrefixScanPass,
                driver,
                &[InterpValue::i64(n)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            last_after = Some(after);
        }
        let after_mod = last_after.unwrap();
        wz_ir::verify_module(&after_mod).expect("vectorized guarded DP module must verify");
        let kfn = after_mod
            .functions
            .iter()
            .find(|f| f.name == "lev_row_guarded")
            .unwrap();
        assert!(
            has_vector_shuffle(kfn),
            "expected guarded 8-lane Hillis-Steele VecShuffle in lev_row_guarded"
        );
    }

    #[test]
    fn guarded_dp_fallbacks_preserve_alias_wrap_and_oob_trap() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let b_bytes: Vec<u8> = b"abcdefghijklmnopqrstuvwx".to_vec();

        // 1. Runtime aliasing (`v0 == v1`): must fall back to scalar with bit-identical output.
        let v0_alias: Vec<u32> = (0u32..25).map(|i| (i * 3 + 2) % 11 + 1).collect();
        let (m_alias, d_alias) = build_guarded_levenshtein_row_module(
            target, &v0_alias, &v0_alias, &b_bytes, b'e', true, None,
        );
        diff_check_pass(
            &m_alias,
            &PrefixScanPass,
            d_alias,
            &[InterpValue::i64(20)],
            cfg.clone(),
            InterpConfig::default(),
        )
        .expect("aliasing fallback must match scalar bit-for-bit");

        // 2. Wrapping `u32::MAX` carry (`v1[0] = u32::MAX - 2`, `n = 16`): must fall back and wrap identically!
        let v0_wrap = vec![u32::MAX; 25];
        let mut v1_wrap = vec![0u32; 25];
        v1_wrap[0] = u32::MAX - 2;
        let (m_wrap, d_wrap) = build_guarded_levenshtein_row_module(
            target, &v0_wrap, &v1_wrap, &b_bytes, b'z', false, None,
        );
        diff_check_pass(
            &m_wrap,
            &PrefixScanPass,
            d_wrap,
            &[InterpValue::i64(16)],
            cfg.clone(),
            InterpConfig::default(),
        )
        .expect("u32::MAX wrap fallback must match scalar bit-for-bit");

        // 3. Out-of-bounds `v0.len` too short: must fall back and trigger exact original trap!
        let v0_oob: Vec<u32> = (0u32..25).collect();
        let v1_oob = vec![1u32; 25];
        let (m_oob, d_oob) = build_guarded_levenshtein_row_module(
            target, &v0_oob, &v1_oob, &b_bytes, b'a', false, Some(10),
        );
        let mut after_oob = m_oob.clone();
        let mut cache = crate::pipeline::AnalysisCache::new();
        for fi in 0..after_oob.functions.len() {
            let fid = after_oob.functions[fi].id;
            let _ = PrefixScanPass
                .run(&mut after_oob.functions[fi], None, &cfg, cache.func_cache(fid))
                .unwrap();
        }
        wz_ir::verify_module(&after_oob).unwrap();
        let before_res = wz_ir::Interpreter::new(&m_oob, InterpConfig::default())
            .run(d_oob, &[InterpValue::i64(16)])
            .unwrap();
        let after_res = wz_ir::Interpreter::new(&after_oob, InterpConfig::default())
            .run(d_oob, &[InterpValue::i64(16)])
            .unwrap();
        assert_eq!(
            before_res.status, after_res.status,
            "OOB trap status must be preserved identically"
        );
        assert!(
            matches!(after_res.status, wz_ir::InterpStatus::Trapped(_)),
            "expected Trap status on OOB v0.len, got {:?}",
            after_res.status
        );
    }

    #[test]
    fn guarded_dp_x86_64_sse41_ssse3_i16_fast_path_and_edge_cases() {
        let mut target = TargetSpec::parse("x86_64-unknown-linux-musl").unwrap();
        target.features = wz_target::CpuFeatures::X86_64(wz_target::X86_64Features::sse41_ssse3());
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let b_bytes: Vec<u8> = b"kitten_sitting_levenshtein_vector_test!!".to_vec();

        // 1. Standard values + high v0 values exceeding i16::MAX (`32766`, `32767`, `32768`, `u32::MAX`)
        //    with small `carry_init`: enters guarded `V128_I16` fast path and clamps `v0` exact.
        let mut v0_edges: Vec<u32> = (0u32..40).map(|i| (i * 5 + 3) % 17 + i / 2).collect();
        for (idx, val) in [
            (0usize, 0u32),
            (1, 1),
            (2, 32758),
            (3, 32759),
            (4, 32766),
            (5, 32767),
            (6, 32768),
            (7, u32::MAX),
            (8, u32::MAX - 1),
            (9, 0),
        ] {
            v0_edges[idx] = val;
        }
        let mut v1_init = vec![0u32; 40];
        v1_init[0] = 5;
        let (module, driver) = build_guarded_levenshtein_row_module(
            target, &v0_edges, &v1_init, &b_bytes, b't', false, None,
        );
        let mut last_after = None;
        for n in [0i64, 1, 3, 4, 7, 8, 9, 15, 16, 17, 35] {
            let after = diff_check_pass(
                &module,
                &PrefixScanPass,
                driver,
                &[InterpValue::i64(n)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            last_after = Some(after);
        }
        let after_mod = last_after.unwrap();
        wz_ir::verify_module(&after_mod).expect("i16 guarded DP module must verify");
        let kfn = after_mod
            .functions
            .iter()
            .find(|f| f.name == "lev_row_guarded")
            .unwrap();
        let has_i16_select = (0..kfn.blocks.len()).any(|bi| {
            kfn.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = kfn.insts[iid.index()];
                inst.op == Opcode::VecSelect
                    && kfn.value_type(inst.result) == Some(TypeId::V128_I16)
            })
        });
        assert!(
            has_i16_select,
            "expected guarded V128_I16 fast path under sse41_ssse3"
        );

        // 2. Exact `cap16 = 32759` boundary (`carry_init + 16 == 32759` vs `32760`) and
        //    `carry_init` in `[32766, 32767, 32768]` (must fall back cleanly to `V128_I32`).
        for carry in [0u32, 1, 32743, 32744, 32759, 32766, 32767, 32768] {
            let v0_bnd: Vec<u32> = (0u32..25).map(|i| carry.saturating_add(i % 5)).collect();
            let mut v1_bnd = vec![0u32; 25];
            v1_bnd[0] = carry;
            let (m_bnd, d_bnd) = build_guarded_levenshtein_row_module(
                target, &v0_bnd, &v1_bnd, &b_bytes, b'i', false, None,
            );
            diff_check_pass(
                &m_bnd,
                &PrefixScanPass,
                d_bnd,
                &[InterpValue::i64(16)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap_or_else(|e| panic!("parity failed at carry={carry}: {e}"));
        }
    }

    #[test]
    fn guarded_dp_x86_64_avx2_v256_i32_widening_and_parity() {
        let mut target = TargetSpec::parse("x86_64-unknown-linux-musl").unwrap();
        target.features = wz_target::CpuFeatures::X86_64(wz_target::X86_64Features::x86_64_v3());
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let b_bytes: Vec<u8> = b"kitten_sitting_levenshtein_vector_test!!".to_vec();

        let mut v0_init: Vec<u32> = (0u32..40).map(|i| (i * 5 + 3) % 17 + i / 2).collect();
        v0_init[3] = 32768;
        v0_init[7] = u32::MAX;
        let mut v1_init = vec![0u32; 40];
        v1_init[0] = 7;
        let (module, driver) = build_guarded_levenshtein_row_module(
            target, &v0_init, &v1_init, &b_bytes, b't', false, None,
        );

        let mut last_after = None;
        for n in [0i64, 1, 4, 7, 8, 9, 16, 23, 35] {
            let after = diff_check_pass(
                &module,
                &PrefixScanPass,
                driver,
                &[InterpValue::i64(n)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            last_after = Some(after);
        }
        let after_mod = last_after.unwrap();
        wz_ir::verify_module(&after_mod).expect("V256_I32 guarded DP module must verify");
        let kfn = after_mod
            .functions
            .iter()
            .find(|f| f.name == "lev_row_guarded")
            .unwrap();
        let has_v256 = (0..kfn.blocks.len()).any(|bi| {
            kfn.block_insts(BlockId::from_usize(bi)).any(|iid| {
                let inst = kfn.insts[iid.index()];
                inst.op == Opcode::VecSelect
                    && kfn.value_type(inst.result) == Some(TypeId::V256_I32)
            })
        });
        assert!(
            has_v256,
            "expected V256_I32 AVX2 widening in lev_row_guarded under x86_64_v3"
        );
    }
}
