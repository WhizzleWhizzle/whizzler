//! Early-exit 4×W SIMD scan unrolling with deferred vector-OR rewind (`06-wz-opt.md` §5.4).
//!
//! Transforms pure early-exit byte search loops:
//! ```text
//! for i in start..len {
//!     if pred(ptr[i]) { return Found(i); }
//! }
//! return NotFound;
//! ```
//! into a 4×W unrolled SIMD main loop (`W = 16` for ARM64/SSE2, `W = 32` when
//! `cfg.target.native_vec_bytes >= 32`) with a balanced vector-OR tree
//! `any = (m0 | m1) | (m2 | m3)`, single `VecMovemask(any) != 0` branch per `4*W` bytes,
//! out-of-line `ColdTier` deferred rewind computing the exact first matching index via
//! `VecMovemask` + `Ctz`, followed by a `1×W` cleanup loop and exact scalar remainder
//! with ZERO speculative out-of-bounds memory reads.

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    BlockId, ConstData, Function, ICmpPred, Inst, InstFlags, InstId, Module, Opcode, TypeId,
    ValueFlags, ValueId,
};

use crate::analysis::{
    CfgInfo, ColdTierMap, DomTree, EffectKind, LoopInfo, classify_inst_effect,
};
use crate::passes::util::{
    const_int_of, inst_value_uses, mask_bits, operand_pool_span, replace_use_in_inst,
    sign_extend_bits,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
    allow_loop_expansion,
};

/// Returns `true` if `func` contains at least one loop matching `ScanUnrollPass`.
pub(crate) fn can_vectorize_scan_unroll(
    func: &Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if func.blocks.is_empty() || analyses.loop_forest(func).loops.is_empty() {
        return false;
    }
    let cfg_info = analyses.cfg(func).clone();
    let dom = analyses.dom_tree(func).clone();
    let loops = analyses.loop_forest(func).clone();
    let cold_tiers = analyses.cold_tiers(func, module).clone();
    loops.loops.iter().rev().any(|lp| {
        lp.children.is_empty()
            && analyze_scan_loop(func, &cfg_info, &dom, lp, &cold_tiers, cfg).is_some()
    })
}

/// Early-exit 4×W SIMD scan unrolling pass (`06-wz-opt.md` §5.4).
pub struct ScanUnrollPass;

impl FunctionPass for ScanUnrollPass {
    fn name(&self) -> &'static str {
        "scan-unroll"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if func.blocks.is_empty() || func.name.ends_with(".__wz_v3") {
            return Ok(PreservedAnalyses::ALL);
        }

        let orig_blocks = func.blocks.len();
        let mut changed = false;
        let mut claimed: FxHashSet<BlockId> = FxHashSet::default();

        for _ in 0..orig_blocks {
            let cfg_info = analyses.cfg(func).clone();
            let dom = analyses.dom_tree(func).clone();
            let loops = analyses.loop_forest(func).clone();
            if loops.loops.is_empty() {
                break;
            }
            let cold_tiers = analyses.cold_tiers(func, module).clone();

            let mut next_plan: Option<ScanUnrollPlan> = None;
            for lp in loops.loops.iter().rev() {
                if !lp.children.is_empty()
                    || lp.header.index() >= orig_blocks
                    || claimed.contains(&lp.header)
                {
                    continue;
                }
                if let Some(plan) =
                    analyze_scan_loop(func, &cfg_info, &dom, lp, &cold_tiers, cfg)
                {
                    next_plan = Some(plan);
                    break;
                }
            }

            let Some(plan) = next_plan else {
                break;
            };
            claimed.insert(plan.hdr);
            emit_scan_unrolled(func, &cfg_info, &dom, &plan);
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
enum ScanIvKind {
    IntIndex {
        iv_phi_id: InstId,
        iv_phi: ValueId,
        iv_ty: TypeId,
        iv_start: ValueId,
        end_val: ValueId,
        iv_signed: bool,
    },
    /// Pointer-stepping scan `ptr_phi: ptr` stepping `ptr_offset(ptr_phi, 1)` from `ptr_start`
    /// while `ptr_phi != ptr_end`, with an optional parallel integer counter `idx_phi`.
    PtrStep {
        ptr_phi_id: InstId,
        ptr_phi: ValueId,
        ptr_start: ValueId,
        ptr_end: ValueId,
        idx: Option<(InstId, ValueId, TypeId, ValueId)>,
    },
}

struct ScanUnrollPlan {
    ph: BlockId,
    hdr: BlockId,
    body: BlockId,
    found_bb: BlockId,
    iv_kind: ScanIvKind,
    iv_ty: TypeId,
    ptr_base: ValueId,
    const_byte_off: i64,
    addr_ext: AddrIndexExt,
    pred: BytePred,
    vec_width_bytes: u32,
    vec_ty: TypeId,
    movemask_ty: TypeId,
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

fn analyze_scan_loop(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<ScanUnrollPlan> {
    if lp.latches.len() != 1 || lp.exit_blocks.len() != 2 || lp.exiting_blocks.len() != 2 {
        return None;
    }
    let ph = lp.preheader?;
    let hdr = lp.header;
    let latch = lp.latches[0];
    if !block_jumps_to(func, ph, hdr) {
        return None;
    }

    // Header must have either:
    // - 1 Phi (`iv_phi: i32|i64`, `iv < end ? body : not_found_bb`), OR
    // - 1 or 2 Phis for a pointer-stepping scan (`ptr_phi: ptr`, `ptr != ptr_end`,
    //   plus an optional parallel integer counter `idx_phi: i32|i64` stepping `+1`).
    let header_phis: Vec<InstId> = func
        .block_insts(hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if header_phis.is_empty() || header_phis.len() > 2 {
        return None;
    }

    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();

    // Parse header bounds check.
    let hdr_term = func.insts[func.blocks[hdr.index()].last_inst.index()];
    if hdr_term.op != Opcode::Branch {
        return None;
    }
    let htops = func.inst_raw_operands(&hdr_term);
    if htops.len() < 3 {
        return None;
    }
    let hcond = ValueId::new(htops[0]);
    let hthen = BlockId::new(htops[1]);
    let helse = BlockId::new(htops[2]);
    let (body, not_found_bb, cont_on_true) =
        if loop_blocks.contains(&hthen) && !loop_blocks.contains(&helse) {
            (hthen, helse, true)
        } else if loop_blocks.contains(&helse) && !loop_blocks.contains(&hthen) {
            (helse, hthen, false)
        } else {
            return None;
        };
    if body == hdr {
        return None;
    }

    let hcmp_id = defining_inst_id(func, hcond)?;
    let hcmp = func.insts[hcmp_id.index()];
    if hcmp.op != Opcode::ICmp {
        return None;
    }
    let raw_pred = ICmpPred::from_u16(hcmp.aux)?;
    let norm_pred = if cont_on_true {
        raw_pred
    } else {
        invert_pred(raw_pred)
    };
    let hcops = func.inst_raw_operands(&hcmp);
    if hcops.len() < 2 {
        return None;
    }
    let hlhs = ValueId::new(hcops[0]);
    let hrhs = ValueId::new(hcops[1]);

    // Extract `(iv_kind, iv_ty)` from the header Phis & header compare.
    let (iv_kind, iv_ty) = if header_phis.len() == 1
        && matches!(
            func.value_type(func.insts[header_phis[0].index()].result),
            Some(TypeId::I32 | TypeId::I64)
        ) {
        let iv_phi_id = header_phis[0];
        let iv_phi_inst = func.insts[iv_phi_id.index()];
        let iv_phi = iv_phi_inst.result;
        let iv_ty = func.value_type(iv_phi)?;
        let (iv_start, iv_next) = phi_two_incomings(func, &iv_phi_inst, ph, latch)?;
        if !is_add_const_one(func, iv_next, iv_phi) {
            return None;
        }
        let (end_val, iv_signed) = match norm_pred {
            ICmpPred::Ult if hlhs == iv_phi => (hrhs, false),
            ICmpPred::Slt if hlhs == iv_phi => (hrhs, true),
            ICmpPred::Ugt if hrhs == iv_phi => (hlhs, false),
            ICmpPred::Sgt if hrhs == iv_phi => (hlhs, true),
            ICmpPred::Ne if hlhs == iv_phi => (hrhs, false),
            ICmpPred::Ne if hrhs == iv_phi => (hlhs, false),
            _ => return None,
        };
        if !is_loop_invariant(func, end_val, &loop_blocks) {
            return None;
        }
        (
            ScanIvKind::IntIndex {
                iv_phi_id,
                iv_phi,
                iv_ty,
                iv_start,
                end_val,
                iv_signed,
            },
            iv_ty,
        )
    } else {
        // Pointer-stepping scan: find the `ptr` Phi stepping `+1` and optional parallel counter Phi.
        let mut ptr_part = None;
        let mut idx_part = None;
        for &pid in &header_phis {
            let pinst = func.insts[pid.index()];
            let pty = func.value_type(pinst.result)?;
            let (init_v, next_v) = phi_two_incomings(func, &pinst, ph, latch)?;
            if pty == TypeId::PTR && is_ptr_offset_const_one(func, next_v, pinst.result) {
                if ptr_part.is_some() {
                    return None;
                }
                ptr_part = Some((pid, pinst.result, init_v));
            } else if matches!(pty, TypeId::I32 | TypeId::I64)
                && is_add_const_one(func, next_v, pinst.result)
            {
                if idx_part.is_some() {
                    return None;
                }
                idx_part = Some((pid, pinst.result, pty, init_v));
            } else {
                return None;
            }
        }
        let (ptr_phi_id, ptr_phi, ptr_start) = ptr_part?;
        let ptr_end = match norm_pred {
            ICmpPred::Ne | ICmpPred::Ult if hlhs == ptr_phi => hrhs,
            ICmpPred::Ne | ICmpPred::Ugt if hrhs == ptr_phi => hlhs,
            _ => return None,
        };
        if func.value_type(ptr_end) != Some(TypeId::PTR)
            || !is_loop_invariant(func, ptr_end, &loop_blocks)
        {
            return None;
        }
        (
            ScanIvKind::PtrStep {
                ptr_phi_id,
                ptr_phi,
                ptr_start,
                ptr_end,
                idx: idx_part,
            },
            TypeId::I64,
        )
    };

    // Validate loop CFG shape:
    // - 2-block: `lp.blocks == [hdr, body]` with `latch == body`
    // - 3-block: `lp.blocks == [hdr, body, latch]` with `latch -> hdr`
    let cont_target = if lp.blocks.len() == 2 && latch == body {
        hdr
    } else if lp.blocks.len() == 3 && latch != body && block_jumps_to(func, latch, hdr) {
        latch
    } else {
        return None;
    };

    // Parse body early-exit branch: `pred(ptr[i]) ? found_bb : cont_target` (or inverted).
    let body_term = func.insts[func.blocks[body.index()].last_inst.index()];
    if body_term.op != Opcode::Branch {
        return None;
    }
    let btops = func.inst_raw_operands(&body_term);
    if btops.len() < 3 {
        return None;
    }
    let hit_cond = ValueId::new(btops[0]);
    let bthen = BlockId::new(btops[1]);
    let belse = BlockId::new(btops[2]);
    let (found_bb, found_on_true) =
        if belse == cont_target && !loop_blocks.contains(&bthen) {
            (bthen, true)
        } else if bthen == cont_target && !loop_blocks.contains(&belse) {
            (belse, false)
        } else {
            return None;
        };
    if found_bb == not_found_bb {
        return None;
    }

    // Verify zero side effects across the entire loop and locate the single non-volatile I8 Load.
    let mut load_id: Option<InstId> = None;
    let mut orig_insts: u32 = 0;
    for &bb in &lp.blocks {
        if bb != hdr && func.block_insts(bb).any(|iid| func.insts[iid.index()].op == Opcode::Phi) {
            return None;
        }
        for iid in func.block_insts(bb) {
            orig_insts = orig_insts.saturating_add(1);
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

    let load_inst_id = load_id?;
    let load_inst = func.insts[load_inst_id.index()];
    let loaded_byte = load_inst.result;
    let lops = func.inst_raw_operands(&load_inst);
    if lops.len() < 2 {
        return None;
    }
    let load_ptr = ValueId::new(lops[0]);
    let (ptr_base, const_byte_off, addr_ext) = match &iv_kind {
        ScanIvKind::IntIndex { iv_phi, .. } => {
            match_byte_addr(func, load_ptr, *iv_phi, &loop_blocks)?
        }
        ScanIvKind::PtrStep {
            ptr_phi, ptr_start, ..
        } => {
            let off = match_ptr_plus_const(func, load_ptr, *ptr_phi)?;
            (*ptr_start, off, AddrIndexExt::None)
        }
    };

    // Parse pure byte predicate.
    let raw_byte_pred = match_byte_pred(func, hit_cond, loaded_byte, body, &loop_blocks, 0)?;
    let pred = if found_on_true {
        raw_byte_pred
    } else {
        BytePred::Not(Box::new(raw_byte_pred))
    };

    // Select target vector width (`W = 32` for AVX2+, `W = 16` for ARM64 / SSE2).
    let (vec_width_bytes, vec_ty, movemask_ty) = if cfg.target.native_vec_bytes >= 32 {
        (32u32, TypeId::V256_I8, TypeId::I32)
    } else {
        (16u32, TypeId::V128_I8, TypeId::I16)
    };

    // Check centralized SizeBudget gate (`06-wz-opt.md` §4.3).
    let tier = cold_tiers.tier(hdr);
    let orig_est_bytes = orig_insts.saturating_mul(cfg.target.avg_inst_bytes);
    let new_est_bytes = orig_est_bytes.saturating_add(44u32.saturating_mul(cfg.target.avg_inst_bytes));
    if !allow_loop_expansion(cfg.level, tier, orig_est_bytes, new_est_bytes) {
        return None;
    }

    // Verify all external uses of loop-defined values:
    // - Only `iv_phi` may be used outside the loop.
    // - Adding rewind edges into `found_bb` causes `hdr` to stop dominating `found_bb` and
    //   everything reachable from `found_bb`.
    // - `wire_found_exit` updates `found_bb`'s existing Phi incomings from `body`, and ONLY
    //   when `dedicated_found` (`cfg_info.preds(found_bb) == [body]`) does it insert a merge
    //   Phi in `found_bb` and rewrite uses dominated by `found_bb`.
    // - Therefore:
    //   * When `!dedicated_found`, reject ANY use of `iv_phi` dominated by `found_bb`
    //     (including Phis in other blocks whose incoming predecessor is dominated by `found_bb`!).
    //   * Always reject any use of `iv_phi` reachable from `found_bb` that is not dominated
    //     by `found_bb` (except existing `found_bb` Phi incomings from `body`).
    let mut allowed_external: FxHashSet<ValueId> = FxHashSet::default();
    match &iv_kind {
        ScanIvKind::IntIndex { iv_phi, .. } => {
            allowed_external.insert(*iv_phi);
        }
        ScanIvKind::PtrStep { ptr_phi, idx, .. } => {
            allowed_external.insert(*ptr_phi);
            if let Some((_, idx_phi, _, _)) = idx {
                allowed_external.insert(*idx_phi);
            }
        }
    }

    let dedicated_found = cfg_info.preds(found_bb) == [body];
    let mut reachable_from_found: FxHashSet<BlockId> = FxHashSet::default();
    let mut work = vec![found_bb];
    reachable_from_found.insert(found_bb);
    while let Some(cur) = work.pop() {
        for &succ in cfg_info.succs(cur) {
            if reachable_from_found.insert(succ) {
                work.push(succ);
            }
        }
    }

    let is_bad_site = |site: BlockId| -> bool {
        if dom.dominates(found_bb, site) {
            !dedicated_found
        } else {
            reachable_from_found.contains(&site)
        }
    };

    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        if loop_blocks.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            let uses = inst_value_uses(func, &inst);
            for &u in &uses {
                if !is_loop_invariant(func, u, &loop_blocks) && !allowed_external.contains(&u) {
                    return None;
                }
            }
            if !uses.iter().any(|u| allowed_external.contains(u)) {
                continue;
            }
            if inst.op == Opcode::Phi {
                let bad_phi = func.phi_incomings(&inst).into_iter().any(|(pred, val)| {
                    allowed_external.contains(&val)
                        && !(bb == found_bb && pred == body)
                        && is_bad_site(pred)
                });
                if bad_phi {
                    return None;
                }
            } else if is_bad_site(bb) {
                return None;
            }
        }
    }

    Some(ScanUnrollPlan {
        ph,
        hdr,
        body,
        found_bb,
        iv_kind,
        iv_ty,
        ptr_base,
        const_byte_off,
        addr_ext,
        pred,
        vec_width_bytes,
        vec_ty,
        movemask_ty,
    })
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
            let inner = match_byte_pred(
                func,
                ValueId::new(ops[0]),
                loaded_byte,
                body_bb,
                loop_blocks,
                depth + 1,
            )?;
            Some(BytePred::Not(Box::new(inner)))
        }
        Opcode::And | Opcode::Or | Opcode::Xor if ops.len() >= 2 => {
            let lhs = match_byte_pred(
                func,
                ValueId::new(ops[0]),
                loaded_byte,
                body_bb,
                loop_blocks,
                depth + 1,
            )?;
            let rhs = match_byte_pred(
                func,
                ValueId::new(ops[1]),
                loaded_byte,
                body_bb,
                loop_blocks,
                depth + 1,
            )?;
            Some(BytePred::BinOp {
                op: inst.op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            })
        }
        _ => None,
    }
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
            let x = match_byte_expr(
                func,
                ValueId::new(ops[0]),
                loaded_byte,
                body_bb,
                loop_blocks,
                depth + 1,
            )?;
            Some(ByteExpr::Not(Box::new(x)))
        }
        Opcode::And | Opcode::Or | Opcode::Xor | Opcode::Add | Opcode::Sub if ops.len() >= 2 => {
            let lhs = match_byte_expr(
                func,
                ValueId::new(ops[0]),
                loaded_byte,
                body_bb,
                loop_blocks,
                depth + 1,
            )?;
            let rhs = match_byte_expr(
                func,
                ValueId::new(ops[1]),
                loaded_byte,
                body_bb,
                loop_blocks,
                depth + 1,
            )?;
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

fn phi_two_incomings(
    func: &Function,
    pinst: &Inst,
    ph: BlockId,
    latch: BlockId,
) -> Option<(ValueId, ValueId)> {
    let incs = func.phi_incomings(pinst);
    if incs.len() != 2 {
        return None;
    }
    let mut init_v = None;
    let mut next_v = None;
    for (pred, v) in incs {
        if pred == ph {
            init_v = Some(v);
        } else if pred == latch {
            next_v = Some(v);
        } else {
            return None;
        }
    }
    Some((init_v?, next_v?))
}

fn is_ptr_offset_const_one(func: &Function, val: ValueId, base: ValueId) -> bool {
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

fn match_ptr_plus_const(func: &Function, mut ptr: ValueId, target_phi: ValueId) -> Option<i64> {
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
// 4×W Unrolled Scan + Cold Deferred Rewind + 1×W + Scalar Remainder Emission
// ---------------------------------------------------------------------------

struct PredSplatEnv {
    vec_ty: TypeId,
    vec_bytes: u8,
    const_vecs: FxHashMap<u8, ValueId>,
    inv_vecs: FxHashMap<ValueId, ValueId>,
}

fn emit_scan_unrolled(
    func: &mut Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    plan: &ScanUnrollPlan,
) {
    let vec_dispatch = func.create_block();
    let vec4_loop = func.create_block();
    let vec4_latch = func.create_block();
    let cold_rewind_entry = func.create_block();
    func.blocks[cold_rewind_entry.index()].cold = true;
    let cleanup1w_check = func.create_block();
    let cleanup1w_loop = func.create_block();
    let cold_rewind_1w = func.create_block();
    func.blocks[cold_rewind_1w.index()].cold = true;
    let cleanup1w_latch = func.create_block();
    let scalar_handoff = func.create_block();

    let w = u128::from(plan.vec_width_bytes);
    let w4 = w * 4;

    // 1. Replace `ph`'s `Jump(hdr)` with `has_elems` guard -> `vec_dispatch` else `hdr`.
    let ph_term = func.blocks[plan.ph.index()].last_inst;
    let (guard_start, guard_end, cmp_pred) = match plan.iv_kind {
        ScanIvKind::IntIndex {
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
        ScanIvKind::PtrStep {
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

    // 2. `vec_dispatch`: hoist constants & splats, dispatch to 4×W or 1×W.
    let mut em = BlockEmitter {
        func,
        bb: vec_dispatch,
    };
    let total_len = em.binop(Opcode::Sub, InstFlags::NONE, guard_end, guard_start);
    let vec_iv_start = match plan.iv_kind {
        ScanIvKind::IntIndex { iv_start, .. } => iv_start,
        ScanIvKind::PtrStep { .. } => em.const_int(TypeId::I64, 0),
    };
    let base_ptr = if plan.const_byte_off == 0 {
        plan.ptr_base
    } else {
        let c = em.const_int(TypeId::I64, plan.const_byte_off as i128 as u128);
        em.ptr_offset(plan.ptr_base, c)
    };
    let mut env = PredSplatEnv {
        vec_ty: plan.vec_ty,
        vec_bytes: plan.vec_width_bytes as u8,
        const_vecs: FxHashMap::default(),
        inv_vecs: FxHashMap::default(),
    };
    hoist_pred_splats(&mut em, &plan.pred, &mut env);

    let c_w = em.const_int(plan.iv_ty, w);
    let c_4w = em.const_int(plan.iv_ty, w4);
    let zero_mask = em.const_int(plan.movemask_ty, 0);
    let off_w = em.const_int(TypeId::I64, w);
    let off_2w = em.const_int(TypeId::I64, w * 2);
    let off_3w = em.const_int(TypeId::I64, w * 3);

    let ge4w = em.icmp(ICmpPred::Uge, total_len, c_4w, TypeId::I1);
    em.branch(ge4w, vec4_loop, cleanup1w_check);

    // 3. `vec4_loop`: load 4×W bytes (zero over-reads!), balanced OR tree, single movemask test.
    em.bb = vec4_loop;
    let (v4_idx_phi, v4_idx) = em.phi(
        plan.iv_ty,
        &[(vec_dispatch, vec_iv_start), (vec4_latch, vec_iv_start)],
    );
    let (v4_rem_phi, v4_rem) = em.phi(
        plan.iv_ty,
        &[(vec_dispatch, total_len), (vec4_latch, total_len)],
    );

    let idx4_ptr = extend_idx(&mut em, v4_idx, plan.addr_ext);
    let p0 = em.ptr_offset(base_ptr, idx4_ptr);
    let p1 = em.ptr_offset(p0, off_w);
    let p2 = em.ptr_offset(p0, off_2w);
    let p3 = em.ptr_offset(p0, off_3w);

    let v0 = em.load(p0, plan.vec_ty, 1);
    let v1 = em.load(p1, plan.vec_ty, 1);
    let v2 = em.load(p2, plan.vec_ty, 1);
    let v3 = em.load(p3, plan.vec_ty, 1);

    let m0 = emit_pred_vec(&mut em, &plan.pred, v0, &env);
    let m1 = emit_pred_vec(&mut em, &plan.pred, v1, &env);
    let m2 = emit_pred_vec(&mut em, &plan.pred, v2, &env);
    let m3 = emit_pred_vec(&mut em, &plan.pred, v3, &env);

    let or01 = em.binop(Opcode::Or, InstFlags::NONE, m0, m1);
    let or23 = em.binop(Opcode::Or, InstFlags::NONE, m2, m3);
    let any = em.binop(Opcode::Or, InstFlags::NONE, or01, or23);
    let any_mask = em.vec_movemask(any, plan.movemask_ty);
    let any_nz = em.icmp(ICmpPred::Ne, any_mask, zero_mask, TypeId::I1);
    em.branch(any_nz, cold_rewind_entry, vec4_latch);
    em.func.set_branch_weight(vec4_loop, 1, 1000);

    // 4. `vec4_latch`: advance by `4*W`.
    em.bb = vec4_latch;
    let v4_idx_next = em.binop(Opcode::Add, InstFlags::NONE, v4_idx, c_4w);
    let v4_rem_next = em.binop(Opcode::Sub, InstFlags::NONE, v4_rem, c_4w);
    let cont4 = em.icmp(ICmpPred::Uge, v4_rem_next, c_4w, TypeId::I1);
    em.branch(cont4, vec4_loop, cleanup1w_check);

    set_phi_incoming_val(em.func, v4_idx_phi, vec4_latch, v4_idx_next);
    set_phi_incoming_val(em.func, v4_rem_phi, vec4_latch, v4_rem_next);

    // 5. Cold deferred rewind (`cold_rewind_entry` .. `cold_rewind_4w_final`).
    let (cold_rewind_4w_final, match_idx_4w) = if plan.vec_width_bytes == 16 {
        em.bb = cold_rewind_entry;
        let k0 = em.vec_movemask(m0, TypeId::I16);
        let k1 = em.vec_movemask(m1, TypeId::I16);
        let k2 = em.vec_movemask(m2, TypeId::I16);
        let k3 = em.vec_movemask(m3, TypeId::I16);
        let k0_64 = em.cast(Opcode::ZExt, k0, TypeId::I64);
        let k1_64 = em.cast(Opcode::ZExt, k1, TypeId::I64);
        let k2_64 = em.cast(Opcode::ZExt, k2, TypeId::I64);
        let k3_64 = em.cast(Opcode::ZExt, k3, TypeId::I64);
        let sh16 = em.const_int(TypeId::I64, 16);
        let sh32 = em.const_int(TypeId::I64, 32);
        let sh48 = em.const_int(TypeId::I64, 48);
        let s1 = em.binop(Opcode::Shl, InstFlags::NONE, k1_64, sh16);
        let s2 = em.binop(Opcode::Shl, InstFlags::NONE, k2_64, sh32);
        let s3 = em.binop(Opcode::Shl, InstFlags::NONE, k3_64, sh48);
        let lo = em.binop(Opcode::Or, InstFlags::NONE, k0_64, s1);
        let hi = em.binop(Opcode::Or, InstFlags::NONE, s2, s3);
        let k64 = em.binop(Opcode::Or, InstFlags::NONE, lo, hi);
        let tz64 = em.unop(Opcode::Ctz, InstFlags::NONE, k64);
        let tz_iv = if plan.iv_ty == TypeId::I64 {
            tz64
        } else {
            em.cast(Opcode::Trunc, tz64, plan.iv_ty)
        };
        let idx = em.binop(Opcode::Add, InstFlags::NONE, v4_idx, tz_iv);
        (cold_rewind_entry, idx)
    } else {
        // `W == 32`: sequential `k0 / k1 / k2 / k3` Ctz branches into a single cold done block.
        let hit0 = em.func.create_block();
        let rewind_1 = em.func.create_block();
        let hit1 = em.func.create_block();
        let rewind_2 = em.func.create_block();
        let hit2 = em.func.create_block();
        let rewind_3 = em.func.create_block();
        let cold_rewind_done = em.func.create_block();
        for b in [
            hit0,
            rewind_1,
            hit1,
            rewind_2,
            hit2,
            rewind_3,
            cold_rewind_done,
        ] {
            em.func.blocks[b.index()].cold = true;
        }

        em.bb = cold_rewind_entry;
        let k0 = em.vec_movemask(m0, TypeId::I32);
        let nz0 = em.icmp(ICmpPred::Ne, k0, zero_mask, TypeId::I1);
        em.branch(nz0, hit0, rewind_1);

        em.bb = hit0;
        let tz0 = em.unop(Opcode::Ctz, InstFlags::NONE, k0);
        let tz0_iv = widen_movemask_to_iv(&mut em, tz0, TypeId::I32, plan.iv_ty);
        let idx0 = em.binop(Opcode::Add, InstFlags::NONE, v4_idx, tz0_iv);
        em.jump(cold_rewind_done);

        em.bb = rewind_1;
        let k1 = em.vec_movemask(m1, TypeId::I32);
        let nz1 = em.icmp(ICmpPred::Ne, k1, zero_mask, TypeId::I1);
        em.branch(nz1, hit1, rewind_2);

        em.bb = hit1;
        let tz1 = em.unop(Opcode::Ctz, InstFlags::NONE, k1);
        let tz1_iv = widen_movemask_to_iv(&mut em, tz1, TypeId::I32, plan.iv_ty);
        let c32 = em.const_int(plan.iv_ty, 32);
        let off1 = em.binop(Opcode::Add, InstFlags::NONE, tz1_iv, c32);
        let idx1 = em.binop(Opcode::Add, InstFlags::NONE, v4_idx, off1);
        em.jump(cold_rewind_done);

        em.bb = rewind_2;
        let k2 = em.vec_movemask(m2, TypeId::I32);
        let nz2 = em.icmp(ICmpPred::Ne, k2, zero_mask, TypeId::I1);
        em.branch(nz2, hit2, rewind_3);

        em.bb = hit2;
        let tz2 = em.unop(Opcode::Ctz, InstFlags::NONE, k2);
        let tz2_iv = widen_movemask_to_iv(&mut em, tz2, TypeId::I32, plan.iv_ty);
        let c64 = em.const_int(plan.iv_ty, 64);
        let off2 = em.binop(Opcode::Add, InstFlags::NONE, tz2_iv, c64);
        let idx2 = em.binop(Opcode::Add, InstFlags::NONE, v4_idx, off2);
        em.jump(cold_rewind_done);

        em.bb = rewind_3;
        let k3 = em.vec_movemask(m3, TypeId::I32);
        let tz3 = em.unop(Opcode::Ctz, InstFlags::NONE, k3);
        let tz3_iv = widen_movemask_to_iv(&mut em, tz3, TypeId::I32, plan.iv_ty);
        let c96 = em.const_int(plan.iv_ty, 96);
        let off3 = em.binop(Opcode::Add, InstFlags::NONE, tz3_iv, c96);
        let idx3 = em.binop(Opcode::Add, InstFlags::NONE, v4_idx, off3);
        em.jump(cold_rewind_done);

        em.bb = cold_rewind_done;
        let (_, merged_idx) = em.phi(
            plan.iv_ty,
            &[(hit0, idx0), (hit1, idx1), (hit2, idx2), (rewind_3, idx3)],
        );
        (cold_rewind_done, merged_idx)
    };

    // Reconstruct final matched value(s) in `cold_rewind_4w_final` before jumping to `found_bb`.
    em.bb = cold_rewind_4w_final;
    let mut rewind_vals_4w: Vec<(ValueId, TypeId, ValueId)> = Vec::new();
    match plan.iv_kind {
        ScanIvKind::IntIndex { iv_phi, iv_ty, .. } => {
            rewind_vals_4w.push((iv_phi, iv_ty, match_idx_4w));
        }
        ScanIvKind::PtrStep {
            ptr_phi,
            ptr_start,
            idx,
            ..
        } => {
            let hit_ptr = em.ptr_offset(ptr_start, match_idx_4w);
            rewind_vals_4w.push((ptr_phi, TypeId::PTR, hit_ptr));
            if let Some((_, idx_phi, idx_ty, idx_start)) = idx {
                let off_i = if idx_ty == TypeId::I64 {
                    match_idx_4w
                } else {
                    em.cast(Opcode::Trunc, match_idx_4w, idx_ty)
                };
                let hit_idx = em.binop(Opcode::Add, InstFlags::NONE, idx_start, off_i);
                rewind_vals_4w.push((idx_phi, idx_ty, hit_idx));
            }
        }
    }
    em.jump(plan.found_bb);

    // 6. `cleanup1w_check` & `cleanup1w_loop`: `1×W` cleanup loop (`remaining >= W`).
    em.bb = cleanup1w_check;
    let (_, c1_idx) = em.phi(
        plan.iv_ty,
        &[(vec_dispatch, vec_iv_start), (vec4_latch, v4_idx_next)],
    );
    let (_, c1_rem) = em.phi(
        plan.iv_ty,
        &[(vec_dispatch, total_len), (vec4_latch, v4_rem_next)],
    );
    let ge1w = em.icmp(ICmpPred::Uge, c1_rem, c_w, TypeId::I1);
    em.branch(ge1w, cleanup1w_loop, scalar_handoff);

    em.bb = cleanup1w_loop;
    let (v1_idx_phi, v1_idx) = em.phi(
        plan.iv_ty,
        &[(cleanup1w_check, c1_idx), (cleanup1w_latch, c1_idx)],
    );
    let (v1_rem_phi, v1_rem) = em.phi(
        plan.iv_ty,
        &[(cleanup1w_check, c1_rem), (cleanup1w_latch, c1_rem)],
    );
    let idx1_ptr = extend_idx(&mut em, v1_idx, plan.addr_ext);
    let p1w = em.ptr_offset(base_ptr, idx1_ptr);
    let v1w = em.load(p1w, plan.vec_ty, 1);
    let m1w = emit_pred_vec(&mut em, &plan.pred, v1w, &env);
    let k1w = em.vec_movemask(m1w, plan.movemask_ty);
    let k1w_nz = em.icmp(ICmpPred::Ne, k1w, zero_mask, TypeId::I1);
    em.branch(k1w_nz, cold_rewind_1w, cleanup1w_latch);

    em.bb = cold_rewind_1w;
    let tz1w = em.unop(Opcode::Ctz, InstFlags::NONE, k1w);
    let tz1w_iv = widen_movemask_to_iv(&mut em, tz1w, plan.movemask_ty, plan.iv_ty);
    let match_idx_1w = em.binop(Opcode::Add, InstFlags::NONE, v1_idx, tz1w_iv);
    let mut rewind_vals_1w: Vec<ValueId> = Vec::new();
    match plan.iv_kind {
        ScanIvKind::IntIndex { .. } => {
            rewind_vals_1w.push(match_idx_1w);
        }
        ScanIvKind::PtrStep { ptr_start, idx, .. } => {
            let hit_ptr = em.ptr_offset(ptr_start, match_idx_1w);
            rewind_vals_1w.push(hit_ptr);
            if let Some((_, _, idx_ty, idx_start)) = idx {
                let off_i = if idx_ty == TypeId::I64 {
                    match_idx_1w
                } else {
                    em.cast(Opcode::Trunc, match_idx_1w, idx_ty)
                };
                let hit_idx = em.binop(Opcode::Add, InstFlags::NONE, idx_start, off_i);
                rewind_vals_1w.push(hit_idx);
            }
        }
    }
    em.jump(plan.found_bb);

    em.bb = cleanup1w_latch;
    let v1_idx_next = em.binop(Opcode::Add, InstFlags::NONE, v1_idx, c_w);
    let v1_rem_next = em.binop(Opcode::Sub, InstFlags::NONE, v1_rem, c_w);
    let cont1 = em.icmp(ICmpPred::Uge, v1_rem_next, c_w, TypeId::I1);
    em.branch(cont1, cleanup1w_loop, scalar_handoff);

    set_phi_incoming_val(em.func, v1_idx_phi, cleanup1w_latch, v1_idx_next);
    set_phi_incoming_val(em.func, v1_rem_phi, cleanup1w_latch, v1_rem_next);

    // 7. `scalar_handoff`: hand off remaining `< W` bytes to original scalar loop `hdr`.
    em.bb = scalar_handoff;
    let (_, s_idx) = em.phi(
        plan.iv_ty,
        &[(cleanup1w_check, c1_idx), (cleanup1w_latch, v1_idx_next)],
    );
    match plan.iv_kind {
        ScanIvKind::IntIndex { iv_phi_id, .. } => {
            em.jump(plan.hdr);
            add_phi_incoming(em.func, iv_phi_id, scalar_handoff, s_idx);
        }
        ScanIvKind::PtrStep {
            ptr_phi_id,
            ptr_start,
            idx,
            ..
        } => {
            let s_ptr = em.ptr_offset(ptr_start, s_idx);
            let s_counter = idx.map(|(idx_phi_id, _, idx_ty, idx_start)| {
                let off_i = if idx_ty == TypeId::I64 {
                    s_idx
                } else {
                    em.cast(Opcode::Trunc, s_idx, idx_ty)
                };
                (idx_phi_id, em.binop(Opcode::Add, InstFlags::NONE, idx_start, off_i))
            });
            em.jump(plan.hdr);
            add_phi_incoming(em.func, ptr_phi_id, scalar_handoff, s_ptr);
            if let Some((idx_phi_id, s_c)) = s_counter {
                add_phi_incoming(em.func, idx_phi_id, scalar_handoff, s_c);
            }
        }
    }

    // 8. Wire `found_bb` Phi nodes and direct uses of matched loop Phis.
    let mappings: Vec<(ValueId, TypeId, ValueId, ValueId)> = rewind_vals_4w
        .into_iter()
        .zip(rewind_vals_1w)
        .map(|((orig, ty, v4), v1)| (orig, ty, v4, v1))
        .collect();
    wire_found_exit(
        em.func,
        cfg_info,
        dom,
        plan.body,
        plan.found_bb,
        &mappings,
        cold_rewind_4w_final,
        cold_rewind_1w,
    );
}

#[allow(clippy::too_many_arguments)]
fn wire_found_exit(
    func: &mut Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    body: BlockId,
    found_bb: BlockId,
    mappings: &[(ValueId, TypeId, ValueId, ValueId)],
    rewind_4w_bb: BlockId,
    rewind_1w_bb: BlockId,
) {
    // Update all existing Phis in `found_bb` (once per rewind edge).
    let existing_phis: Vec<InstId> = func
        .block_insts(found_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for &pid in &existing_phis {
        let inst = func.insts[pid.index()];
        let inc_from_body = func
            .phi_incomings(&inst)
            .into_iter()
            .find(|&(p, _)| p == body)
            .map(|(_, v)| v);
        if let Some(v) = inc_from_body {
            let (v4, v1) = mappings
                .iter()
                .find(|&&(orig, _, _, _)| orig == v)
                .map_or((v, v), |&(_, _, m4, m1)| (m4, m1));
            add_phi_incoming(func, pid, rewind_4w_bb, v4);
            add_phi_incoming(func, pid, rewind_1w_bb, v1);
        }
    }

    if cfg_info.preds(found_bb) != [body] {
        return;
    }

    for &(iv_phi, iv_ty, match_idx_4w, match_idx_1w) in mappings {
        // Check if `iv_phi` has any direct (non-Phi-of-found_bb) use dominated by `found_bb`.
        let mut needs_phi = false;
        for bb_idx in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bb_idx);
            for iid in func.block_insts(bb) {
                if existing_phis.contains(&iid) {
                    continue;
                }
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    for (pred, val) in func.phi_incomings(&inst) {
                        if val == iv_phi && dom.dominates(found_bb, pred) {
                            needs_phi = true;
                            break;
                        }
                    }
                } else if dom.dominates(found_bb, bb)
                    && inst_value_uses(func, &inst).contains(&iv_phi)
                {
                    needs_phi = true;
                }
                if needs_phi {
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

        let first = func.blocks[found_bb.index()].first_inst;
        let (new_phi_id, merged_i) = insert_phi_before(
            func,
            first,
            iv_ty,
            &[
                (body, iv_phi),
                (rewind_4w_bb, match_idx_4w),
                (rewind_1w_bb, match_idx_1w),
            ],
        );

        let old_raw = iv_phi.raw();
        let new_raw = merged_i.raw();
        let live: Vec<(BlockId, InstId)> = (0..func.blocks.len())
            .flat_map(|bi| {
                let bb = BlockId::from_usize(bi);
                func.block_insts(bb)
                    .map(move |iid| (bb, iid))
                    .collect::<Vec<_>>()
            })
            .collect();

        for (bb, iid) in live {
            if iid == new_phi_id || existing_phis.contains(&iid) {
                continue;
            }
            let inst = func.insts[iid.index()];
            let (start, len) = operand_pool_span(func, &inst);
            if inst.op == Opcode::Phi {
                let mut i = 0;
                while i + 1 < len {
                    let pred = BlockId::new(func.operand_pool[start + i]);
                    if func.operand_pool[start + i + 1] == old_raw && dom.dominates(found_bb, pred)
                    {
                        func.operand_pool[start + i + 1] = new_raw;
                    }
                    i += 2;
                }
            } else if dom.dominates(found_bb, bb) {
                replace_use_in_inst(func, iid, iv_phi, merged_i);
            }
        }
    }
}

fn hoist_pred_splats(em: &mut BlockEmitter<'_>, pred: &BytePred, env: &mut PredSplatEnv) {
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
                .or_insert_with(|| em.const_vec_splat_u8(*b, env.vec_ty, env.vec_bytes));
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

fn emit_pred_vec(
    em: &mut BlockEmitter<'_>,
    pred: &BytePred,
    vec_bytes: ValueId,
    env: &PredSplatEnv,
) -> ValueId {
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

fn widen_movemask_to_iv(
    em: &mut BlockEmitter<'_>,
    val: ValueId,
    src_ty: TypeId,
    iv_ty: TypeId,
) -> ValueId {
    if src_ty == iv_ty {
        val
    } else {
        em.cast(Opcode::ZExt, val, iv_ty)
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

    fn const_vec_splat_u8(&mut self, byte: u8, vec_ty: TypeId, len: u8) -> ValueId {
        let mut bytes = [0u8; 64];
        bytes[..len as usize].fill(byte);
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

    fn vec_movemask(&mut self, vec: ValueId, dst_ty: TypeId) -> ValueId {
        self.emit_val(
            Opcode::VecMovemask,
            InstFlags::NONE,
            dst_ty,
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

    /// Builds a `memchr`-style early-exit scan returning index `i` on match or `-1` on NotFound.
    fn build_memchr_module(
        target: TargetSpec,
        buf: Vec<u8>,
        needle: u8,
    ) -> (Module, wz_ir::FuncId) {
        let mut mb = ModuleBuilder::new(target);
        let data_id = mb.add_data("scan_buf", 1, DataSection::Rodata, buf);

        let kernel = mb.declare_function(
            "memchr_kernel",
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
            let latch = fb.create_block();
            let found_bb = fb.create_block();
            let not_found_bb = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let needle_c = fb.const_int(TypeId::I8, u128::from(needle));
            let neg_one = fb.const_int(TypeId::I64, (-1i64) as u64 as u128);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let in_bounds = fb.icmp(ICmpPred::Ult, i_phi, len);
            fb.branch(in_bounds, body, not_found_bb);

            fb.switch_to_block(body);
            let p = fb.ptr_offset(ptr, i_phi);
            let b = fb.load(p, TypeId::I8, 1);
            let hit = fb.icmp(ICmpPred::Eq, b, needle_c);
            fb.branch(hit, found_bb, latch);

            fb.switch_to_block(latch);
            let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i_phi, one);
            fb.add_phi_incoming(i_phi_id, latch, i_next);
            fb.jump(hdr);

            fb.switch_to_block(found_bb);
            fb.ret(&[i_phi]);

            fb.switch_to_block(not_found_bb);
            fb.ret(&[neg_one]);
            fb.finish();
        }

        let driver = mb.declare_function(
            "driver",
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

    fn has_vec_movemask(func: &Function) -> bool {
        (0..func.blocks.len()).any(|bi| {
            func.block_insts(BlockId::from_usize(bi))
                .any(|iid| func.insts[iid.index()].op == Opcode::VecMovemask)
        })
    }

    #[test]
    fn scan_unroll_w16_all_positions_and_not_found() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        cfg.target.native_vec_bytes = 16;

        // Test match at 0, 15, 16, 31, 63, 64, 65, 127, 130 and NotFound.
        for pos in [Some(0usize), Some(15), Some(16), Some(31), Some(63), Some(64), Some(65), Some(127), Some(130), None] {
            let mut buf = vec![b'.'; 140];
            if let Some(idx) = pos {
                buf[idx] = b'\n';
            }
            let (module, driver) = build_memchr_module(target, buf, b'\n');
            let after = diff_check_pass(
                &module,
                &ScanUnrollPass,
                driver,
                &[InterpValue::i64(140)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            let kfn = after
                .functions
                .iter()
                .find(|f| f.name == "memchr_kernel")
                .unwrap();
            assert!(
                has_vec_movemask(kfn),
                "expected VecMovemask in W=16 scan_unroll"
            );
        }
    }

    #[test]
    fn scan_unroll_w32_avx2_all_positions_and_not_found() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        cfg.target.native_vec_bytes = 32;

        for pos in [Some(0usize), Some(15), Some(31), Some(32), Some(63), Some(64), Some(95), Some(96), Some(127), Some(130), None] {
            let mut buf = vec![b'a'; 165];
            if let Some(idx) = pos {
                buf[idx] = b'Z';
            }
            let (module, driver) = build_memchr_module(target, buf, b'Z');
            let after = diff_check_pass(
                &module,
                &ScanUnrollPass,
                driver,
                &[InterpValue::i64(165)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            let kfn = after
                .functions
                .iter()
                .find(|f| f.name == "memchr_kernel")
                .unwrap();
            assert!(
                has_vec_movemask(kfn),
                "expected VecMovemask in W=32 scan_unroll"
            );
        }
    }

    #[test]
    fn scan_unroll_short_slices_zero_overread() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        cfg.target.native_vec_bytes = 16;

        // Allocate exact-length slices `< 64` so ANY speculative over-read traps OutOfBounds!
        for len in [0usize, 1, 7, 15, 16, 31, 32, 63] {
            let mut buf = vec![b'x'; len];
            if len > 0 {
                buf[len - 1] = b'!';
            }
            let (module, driver) = build_memchr_module(target, buf, b'!');
            diff_check_pass(
                &module,
                &ScanUnrollPass,
                driver,
                &[InterpValue::i64(len as i64)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
        }
    }

    #[test]
    fn scan_unroll_suppressed_under_os() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut buf = vec![b'.'; 128];
        buf[77] = b':';
        let (module, driver) = build_memchr_module(target, buf, b':');
        let cfg = OptPipelineConfig::for_level(OptLevel::Size, target);

        let after = diff_check_pass(
            &module,
            &ScanUnrollPass,
            driver,
            &[InterpValue::i64(128)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        let kfn = after
            .functions
            .iter()
            .find(|f| f.name == "memchr_kernel")
            .unwrap();
        assert!(
            !has_vec_movemask(kfn),
            "ScanUnrollPass must be suppressed under -Os"
        );
    }

    #[test]
    fn scan_unroll_rejects_wrapping_zext_sext_and_i32_ptr_offset() {
        // A2 regression: wrapping `ZExt64(Add(iv_i32, 80))`, `SExt64(Add(iv_i32, 80))`, and
        // wrapping `I32` `PtrOffset` must be rejected (zero OOB trap under `diff_check_pass`).
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        cfg.target.native_vec_bytes = 16;

        for mode in 0u8..3 {
            let mut buf = vec![b'.'; 80];
            buf[70] = b'!';
            let mut mb = ModuleBuilder::new(target);
            let data_id = mb.add_data("wrap_scan_buf", 1, DataSection::Rodata, buf);

            let kernel = mb.declare_function(
                "scan_wrap_idx",
                vec![TypeId::PTR],
                vec![TypeId::I32],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(kernel);
                let ptr = fb.param(0);

                let ph = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let latch = fb.create_block();
                let found_bb = fb.create_block();
                let not_found_bb = fb.create_block();

                fb.switch_to_block(ph);
                let one32 = fb.const_int(TypeId::I32, 1);
                let c80 = fb.const_int(TypeId::I32, 80);
                let needle = fb.const_int(TypeId::I8, u128::from(b'!'));
                let neg_one = fb.const_int(TypeId::I32, (-1i32) as u32 as u128);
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
                let in_bounds = fb.icmp(pred, i_phi, i_end);
                fb.branch(in_bounds, body, not_found_bb);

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
                let hit = fb.icmp(ICmpPred::Eq, b, needle);
                fb.branch(hit, found_bb, latch);

                fb.switch_to_block(latch);
                let i_next = fb.add(i_phi, one32);
                fb.add_phi_incoming(i_phi_id, latch, i_next);
                fb.jump(hdr);

                fb.switch_to_block(found_bb);
                fb.ret(&[i_phi]);

                fb.switch_to_block(not_found_bb);
                fb.ret(&[neg_one]);
                fb.finish();
            }

            let driver =
                mb.declare_function("driver_a2", vec![], vec![TypeId::I32], CallingConv::Rust);
            {
                let mut fb = mb.build_function(driver);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let base = fb.addr_of_data(data_id);
                let res = fb.call(kernel, &[base], TypeId::I32, None, None).unwrap();
                fb.ret(&[res]);
                fb.finish();
            }

            let module = mb.finish();
            let after = diff_check_pass(
                &module,
                &ScanUnrollPass,
                driver,
                &[],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            let kfn = after
                .functions
                .iter()
                .find(|f| f.name == "scan_wrap_idx")
                .unwrap();
            assert!(
                !has_vec_movemask(kfn),
                "ScanUnrollPass mode {mode} must reject wrapping i32 index arithmetic"
            );
        }
    }

    #[test]
    fn scan_unroll_two_sequential_loops_verify_cleanly() {
        // A3 regression: two sequential early-exit scan loops where loop 2 starts from loop 1's
        // found index `i1_phi` directly must recompute analyses between loop transformations.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        cfg.target.native_vec_bytes = 16;

        for (p1, p2) in [
            (Some(5usize), Some(100usize)),
            (Some(65), Some(135)),
            (Some(130), Some(145)),
            (Some(70), None),
            (None, None),
        ] {
            let mut buf = vec![b'.'; 150];
            if let Some(a) = p1 {
                buf[a] = b':';
            }
            if let Some(b) = p2 {
                buf[b] = b';';
            }

            let mut mb = ModuleBuilder::new(target);
            let data_id = mb.add_data("seq_scan_buf", 1, DataSection::Rodata, buf);
            let kernel = mb.declare_function(
                "two_scans",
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
                let body1 = fb.create_block();
                let latch1 = fb.create_block();
                let found1 = fb.create_block();
                let hdr2 = fb.create_block();
                let body2 = fb.create_block();
                let latch2 = fb.create_block();
                let found2 = fb.create_block();
                let not_found = fb.create_block();

                fb.switch_to_block(ph1);
                let zero = fb.const_zero(TypeId::I64);
                let one = fb.const_int(TypeId::I64, 1);
                let c_colon = fb.const_int(TypeId::I8, u128::from(b':'));
                let c_semi = fb.const_int(TypeId::I8, u128::from(b';'));
                let neg_one = fb.const_int(TypeId::I64, (-1i64) as u64 as u128);
                fb.jump(hdr1);

                // Scan 1: find ':'
                fb.switch_to_block(hdr1);
                let (i1_id, i1) = fb.phi(TypeId::I64, &[(ph1, zero)]);
                let in1 = fb.icmp(ICmpPred::Ult, i1, len);
                fb.branch(in1, body1, not_found);

                fb.switch_to_block(body1);
                let ptr1 = fb.ptr_offset(ptr, i1);
                let b1 = fb.load(ptr1, TypeId::I8, 1);
                let hit1 = fb.icmp(ICmpPred::Eq, b1, c_colon);
                fb.branch(hit1, found1, latch1);

                fb.switch_to_block(latch1);
                let i1_next = fb.binop(Opcode::Add, InstFlags::NUW, i1, one);
                fb.add_phi_incoming(i1_id, latch1, i1_next);
                fb.jump(hdr1);

                // Found exit of Scan 1 / Preheader of Scan 2.
                fb.switch_to_block(found1);
                fb.jump(hdr2);

                // Scan 2: find ';' starting from `i1` (exit value of Scan 1)!
                fb.switch_to_block(hdr2);
                let (i2_id, i2) = fb.phi(TypeId::I64, &[(found1, i1)]);
                let in2 = fb.icmp(ICmpPred::Ult, i2, len);
                fb.branch(in2, body2, not_found);

                fb.switch_to_block(body2);
                let ptr2 = fb.ptr_offset(ptr, i2);
                let b2 = fb.load(ptr2, TypeId::I8, 1);
                let hit2 = fb.icmp(ICmpPred::Eq, b2, c_semi);
                fb.branch(hit2, found2, latch2);

                fb.switch_to_block(latch2);
                let i2_next = fb.binop(Opcode::Add, InstFlags::NUW, i2, one);
                fb.add_phi_incoming(i2_id, latch2, i2_next);
                fb.jump(hdr2);

                fb.switch_to_block(found2);
                fb.ret(&[i2]);

                fb.switch_to_block(not_found);
                fb.ret(&[neg_one]);
                fb.finish();
            }

            let driver = mb.declare_function(
                "driver_seq",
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
            let after = diff_check_pass(
                &module,
                &ScanUnrollPass,
                driver,
                &[InterpValue::i64(150)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            wz_ir::verify_function(&after, kernel).expect("post-pass two_scans must verify");
            let kfn = after.defined_func(kernel).unwrap();
            let movemask_count: usize = (0..kfn.blocks.len())
                .map(|bi| {
                    kfn.block_insts(BlockId::from_usize(bi))
                        .filter(|&iid| kfn.insts[iid.index()].op == Opcode::VecMovemask)
                        .count()
                })
                .sum();
            assert!(
                movemask_count >= 12,
                "expected both sequential scan loops to vectorize, got {movemask_count} VecMovemask ops"
            );
        }
    }

    #[test]
    fn scan_unroll_non_dedicated_found_bb_with_downstream_phi() {
        // A4 regression: non-dedicated `found_bb` (extra unreachable predecessor `dead_bb`)
        // feeding `iv_phi` into a downstream `Phi` in `after_bb` must not emit broken SSA.
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut buf = vec![b'.'; 140];
        buf[77] = b'!';
        let mut mb = ModuleBuilder::new(target);
        let data_id = mb.add_data("a4_scan_buf", 1, DataSection::Rodata, buf);

        let kernel = mb.declare_function(
            "scan_non_dedicated_found",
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
            let latch = fb.create_block();
            let found_bb = fb.create_block();
            let not_found_bb = fb.create_block();
            let dead_bb = fb.create_block();
            let after_bb = fb.create_block();

            fb.switch_to_block(ph);
            let zero = fb.const_zero(TypeId::I64);
            let one = fb.const_int(TypeId::I64, 1);
            let needle = fb.const_int(TypeId::I8, u128::from(b'!'));
            let neg_one = fb.const_int(TypeId::I64, (-1i64) as u64 as u128);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
            let in_bounds = fb.icmp(ICmpPred::Ult, i_phi, len);
            fb.branch(in_bounds, body, not_found_bb);

            fb.switch_to_block(body);
            let p = fb.ptr_offset(ptr, i_phi);
            let b = fb.load(p, TypeId::I8, 1);
            let hit = fb.icmp(ICmpPred::Eq, b, needle);
            fb.branch(hit, found_bb, latch);

            fb.switch_to_block(latch);
            let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i_phi, one);
            fb.add_phi_incoming(i_phi_id, latch, i_next);
            fb.jump(hdr);

            fb.switch_to_block(dead_bb);
            fb.jump(found_bb);

            fb.switch_to_block(found_bb);
            fb.jump(after_bb);

            fb.switch_to_block(not_found_bb);
            fb.jump(after_bb);

            fb.switch_to_block(after_bb);
            let (_, res) = fb.phi(TypeId::I64, &[(found_bb, i_phi), (not_found_bb, neg_one)]);
            fb.ret(&[res]);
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
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        cfg.target.native_vec_bytes = 16;
        let after = diff_check_pass(
            &module,
            &ScanUnrollPass,
            driver,
            &[InterpValue::i64(140)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        wz_ir::verify_function(&after, kernel).expect("post-pass kernel must verify");
        let kfn = after.defined_func(kernel).unwrap();
        assert!(
            !has_vec_movemask(kfn),
            "non-dedicated found_bb feeding downstream Phi must not vectorize into broken SSA"
        );
    }
}
