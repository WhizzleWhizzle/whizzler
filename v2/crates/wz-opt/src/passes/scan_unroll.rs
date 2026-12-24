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
    BlockId, ConstData, DataId, DataSection, Function, ICmpPred, Inst, InstFlags, InstId, InstLink,
    Linkage, Module, Opcode, TypeId, ValueFlags, ValueId,
};

use crate::analysis::{
    CfgInfo, ColdTierMap, DomTree, EffectKind, LoopInfo, classify_inst_effect,
};
use crate::passes::util::{
    const_int_of, inst_value_uses, mask_bits, operand_pool_span, remove_phi_incoming,
    rename_phi_pred, replace_use_in_inst, sign_extend_bits,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
    allow_loop_expansion,
};

/// Zero-allocation pre-scan: both `analyze_scan_loop` and `analyze_fast_skip_subloop`
/// require at least 3 blocks, a byte (`I8`/`I1`) `Load`, and a `Branch`/`Switch` terminator.
fn has_scan_unroll_candidate(func: &Function) -> bool {
    if func.blocks.len() < 3 {
        return false;
    }
    let mut has_byte_load = false;
    let mut has_branch = false;
    for bi in 0..func.blocks.len() {
        let blk = &func.blocks[bi];
        if !has_branch
            && blk.last_inst.is_valid()
            && matches!(
                func.insts[blk.last_inst.index()].op,
                Opcode::Branch | Opcode::Switch
            )
        {
            has_branch = true;
        }
        if !has_byte_load {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = &func.insts[iid.index()];
                if inst.op == Opcode::Load
                    && matches!(func.value_type(inst.result), Some(TypeId::I8 | TypeId::I1))
                {
                    has_byte_load = true;
                    break;
                }
            }
        }
        if has_byte_load && has_branch {
            return true;
        }
    }
    false
}

/// Returns `true` if `func` contains at least one loop matching `ScanUnrollPass`.
pub(crate) fn can_vectorize_scan_unroll(
    func: &Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if !has_scan_unroll_candidate(func) || analyses.loop_forest(func).loops.is_empty() {
        return false;
    }
    let (cfg_info, dom, loops, cold_tiers) = analyses.cfg_dom_loops_cold_tiers(func, module);
    loops.loops.iter().rev().any(|lp| {
        (lp.children.is_empty()
            && analyze_scan_loop(func, module, cfg_info, dom, lp, cold_tiers, cfg).is_some())
            || analyze_fast_skip_subloop(func, module, cfg_info, dom, lp, cold_tiers, cfg).is_some()
    })
}

enum LoopTransformPlan {
    EarlyExitScan(ScanUnrollPlan),
    FastSkipSubloop(FastSkipPlan),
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
        if func.name.ends_with(".__wz_v3") || !has_scan_unroll_candidate(func) {
            return Ok(PreservedAnalyses::ALL);
        }

        let orig_blocks = func.blocks.len();
        let mut changed = false;
        let mut claimed: FxHashSet<BlockId> = FxHashSet::default();

        for _ in 0..orig_blocks {
            if analyses.loop_forest(func).loops.is_empty() {
                break;
            }
            let next_plan: Option<LoopTransformPlan> = {
                let (cfg_info, dom, loops, cold_tiers) =
                    analyses.cfg_dom_loops_cold_tiers(func, module);
                let mut found = None;
                for lp in loops.loops.iter().rev() {
                    if lp.header.index() >= orig_blocks || claimed.contains(&lp.header) {
                        continue;
                    }
                    if lp.children.is_empty()
                        && let Some(plan) =
                            analyze_scan_loop(func, module, cfg_info, dom, lp, cold_tiers, cfg)
                    {
                        found = Some(LoopTransformPlan::EarlyExitScan(plan));
                        break;
                    }
                    if let Some(plan) =
                        analyze_fast_skip_subloop(func, module, cfg_info, dom, lp, cold_tiers, cfg)
                    {
                        found = Some(LoopTransformPlan::FastSkipSubloop(plan));
                        break;
                    }
                }
                found
            };

            let Some(plan) = next_plan else {
                break;
            };
            match plan {
                LoopTransformPlan::EarlyExitScan(p) => {
                    claimed.insert(p.hdr);
                    let (cfg_info, dom) = analyses.cfg_and_dom(func);
                    emit_scan_unrolled(func, cfg_info, dom, &p);
                }
                LoopTransformPlan::FastSkipSubloop(p) => {
                    claimed.insert(p.hdr);
                    emit_fast_skip_subloop(func, &p);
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

#[derive(Clone, Debug)]
struct Lut256Info {
    load_val: ValueId,
    load_ty: TypeId,
    data_id: DataId,
    base_off: usize,
    table: [u8; 256],
}

#[derive(Copy, Clone, Debug)]
struct LutReloadInfo {
    load_val: ValueId,
    load_ty: TypeId,
    data_id: DataId,
    base_off: usize,
    lut_ext_used: bool,
}

#[derive(Copy, Clone, Debug)]
struct BodyCastReload {
    orig_val: ValueId,
    op: Opcode,
    dst_ty: TypeId,
    from_lut: bool,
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
    loaded_byte: ValueId,
    loaded_byte_ext_used: bool,
    need_byte_reload: bool,
    lut_reload: Option<LutReloadInfo>,
    ext_body_casts: Vec<BodyCastReload>,
}

#[derive(Copy, Clone, Debug)]
enum FastBackedgeKind {
    BodyToHdr,
    DedicatedLatch(BlockId),
    CommonLatch(BlockId),
}

struct FastSkipIdxCounter {
    idx_phi_id: InstId,
    idx_phi: ValueId,
    idx_ty: TypeId,
    outer_incomings: Vec<(BlockId, ValueId)>,
    fast_next: Option<ValueId>,
}

enum FastSkipIvKind {
    IntIndex {
        iv_phi_id: InstId,
        iv_phi: ValueId,
        iv_ty: TypeId,
        end_val: ValueId,
        iv_signed: bool,
        outer_incomings: Vec<(BlockId, ValueId)>,
        fast_next: Option<ValueId>,
    },
    PtrStep {
        ptr_phi_id: InstId,
        ptr_phi: ValueId,
        ptr_end: ValueId,
        ptr_outer_incomings: Vec<(BlockId, ValueId)>,
        ptr_fast_next: Option<ValueId>,
        idx: Option<FastSkipIdxCounter>,
    },
}

struct FastSkipPlan {
    hdr: BlockId,
    body: BlockId,
    loop_exit: BlockId,
    hcmp_id: InstId,
    hdr_term_id: InstId,
    fast_backedge: FastBackedgeKind,
    iv_kind: FastSkipIvKind,
    iv_ty: TypeId,
    ptr_base: Option<ValueId>,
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

#[allow(clippy::too_many_arguments)]
fn analyze_scan_loop(
    func: &Function,
    module: Option<&Module>,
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

    // Verify zero side effects across the entire loop and locate 1 non-volatile I8 stream
    // Load plus an optional 1 non-volatile I8|I1 256-byte `.rodata` classification LUT Load.
    let mut body_loads: Vec<InstId> = Vec::with_capacity(2);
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
                    || body_loads.len() >= 2
                    || !matches!(func.value_type(inst.result), Some(TypeId::I8 | TypeId::I1))
                {
                    return None;
                }
                body_loads.push(iid);
            } else if classify_inst_effect(func, &inst, None) != EffectKind::Pure {
                return None;
            }
        }
    }

    let match_stream_addr = |load_ptr: ValueId| -> Option<(ValueId, i64, AddrIndexExt)> {
        match &iv_kind {
            ScanIvKind::IntIndex { iv_phi, .. } => {
                match_byte_addr(func, load_ptr, *iv_phi, &loop_blocks)
            }
            ScanIvKind::PtrStep {
                ptr_phi, ptr_start, ..
            } => {
                let off = match_ptr_plus_const(func, load_ptr, *ptr_phi)?;
                Some((*ptr_start, off, AddrIndexExt::None))
            }
        }
    };

    let (loaded_byte, ptr_base, const_byte_off, addr_ext, lut_info) =
        identify_stream_and_lut_loads(func, module, &body_loads, match_stream_addr)?;

    // Parse pure byte predicate (including optional 256-byte `.rodata` LUT).
    let raw_byte_pred = match_byte_pred(
        func,
        hit_cond,
        loaded_byte,
        lut_info.as_ref(),
        body,
        &loop_blocks,
        None,
        0,
    )?;
    let pred = simplify_byte_pred(if found_on_true {
        raw_byte_pred
    } else {
        BytePred::Not(Box::new(raw_byte_pred))
    });
    // Do not wrap high-exit-density skip loops (e.g., `eat_whitespace` where 252/256 bytes exit
    // on byte 0) in a 64-byte SIMD prologue + deferred rewind.
    if const_pred_exit_byte_count(&pred).is_some_and(|n| n > 240) {
        return None;
    }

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
    // - IV Phis, `loaded_byte`, optional `lut_load`, and single-op `ZExt`/`Trunc` casts of them
    //   in `body` may be used outside the loop (with cold scalar reloads on rewind paths).
    // - Adding rewind edges into `found_bb` causes `hdr` to stop dominating `found_bb` and
    //   everything reachable from `found_bb`.
    // - `wire_found_exit` updates `found_bb`'s existing Phi incomings from `body`, and ONLY
    //   when `dedicated_found` (`cfg_info.preds(found_bb) == [body]`) does it insert a merge
    //   Phi in `found_bb` and rewrite uses dominated by `found_bb`.
    // - Therefore:
    //   * When `!dedicated_found`, reject ANY use of an allowed value dominated by `found_bb`
    //     (including Phis in other blocks whose incoming predecessor is dominated by `found_bb`!).
    //   * Always reject any use reachable from `found_bb` that is not dominated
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
    allowed_external.insert(loaded_byte);
    if let Some(ref lut) = lut_info {
        allowed_external.insert(lut.load_val);
    }
    let mut candidate_body_casts: Vec<BodyCastReload> = Vec::new();
    for iid in func.block_insts(body) {
        let inst = func.insts[iid.index()];
        if matches!(inst.op, Opcode::ZExt | Opcode::Trunc) && inst.result.is_valid() {
            let ops = func.inst_raw_operands(&inst);
            if ops.len() == 1
                && let Some(dst_ty) = func.value_type(inst.result)
            {
                let src = ValueId::new(ops[0]);
                if src == loaded_byte {
                    allowed_external.insert(inst.result);
                    candidate_body_casts.push(BodyCastReload {
                        orig_val: inst.result,
                        op: inst.op,
                        dst_ty,
                        from_lut: false,
                    });
                } else if lut_info.as_ref().is_some_and(|l| src == l.load_val) {
                    allowed_external.insert(inst.result);
                    candidate_body_casts.push(BodyCastReload {
                        orig_val: inst.result,
                        op: inst.op,
                        dst_ty,
                        from_lut: true,
                    });
                }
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

    let mut used_external: FxHashSet<ValueId> = FxHashSet::default();
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        if loop_blocks.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            let uses = inst_value_uses(func, &inst);
            for &u in &uses {
                if !is_loop_invariant(func, u, &loop_blocks) {
                    if !allowed_external.contains(&u) {
                        return None;
                    }
                    used_external.insert(u);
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

    let ext_body_casts: Vec<BodyCastReload> = candidate_body_casts
        .into_iter()
        .filter(|c| used_external.contains(&c.orig_val))
        .collect();
    let loaded_byte_ext_used = used_external.contains(&loaded_byte);
    let lut_reload = lut_info.and_then(|lut| {
        let lut_ext_used = used_external.contains(&lut.load_val);
        let need_lut = lut_ext_used || ext_body_casts.iter().any(|c| c.from_lut);
        need_lut.then_some(LutReloadInfo {
            load_val: lut.load_val,
            load_ty: lut.load_ty,
            data_id: lut.data_id,
            base_off: lut.base_off,
            lut_ext_used,
        })
    });
    let need_byte_reload = loaded_byte_ext_used
        || lut_reload.is_some()
        || ext_body_casts.iter().any(|c| !c.from_lut);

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
        loaded_byte,
        loaded_byte_ext_used,
        need_byte_reload,
        lut_reload,
        ext_body_casts,
    })
}

type StreamLutMatch = (ValueId, ValueId, i64, AddrIndexExt, Option<Lut256Info>);

/// Identifies the stream `Load(I8)` and optional 256-byte `.rodata` classification LUT `Load`
/// from 1 or 2 non-volatile loads in `body`.
fn identify_stream_and_lut_loads(
    func: &Function,
    module: Option<&Module>,
    body_loads: &[InstId],
    match_stream_addr: impl Fn(ValueId) -> Option<(ValueId, i64, AddrIndexExt)>,
) -> Option<StreamLutMatch> {
    let try_pair = |stream_iid: InstId, lut_iid: Option<InstId>| -> Option<StreamLutMatch> {
        let s_inst = func.insts[stream_iid.index()];
        if func.value_type(s_inst.result) != Some(TypeId::I8) {
            return None;
        }
        let sops = func.inst_raw_operands(&s_inst);
        if sops.len() < 2 {
            return None;
        }
        let (ptr_base, const_byte_off, addr_ext) = match_stream_addr(ValueId::new(sops[0]))?;
        let lut_info = if let Some(l_iid) = lut_iid {
            let l_inst = func.insts[l_iid.index()];
            let l_ty = func.value_type(l_inst.result)?;
            if !matches!(l_ty, TypeId::I8 | TypeId::I1) {
                return None;
            }
            let lops = func.inst_raw_operands(&l_inst);
            if lops.len() < 2 {
                return None;
            }
            Some(match_rodata_lut256(
                func,
                module?,
                l_inst.result,
                l_ty,
                ValueId::new(lops[0]),
                s_inst.result,
            )?)
        } else {
            None
        };
        Some((s_inst.result, ptr_base, const_byte_off, addr_ext, lut_info))
    };

    match *body_loads {
        [only] => try_pair(only, None),
        [a, b] => try_pair(a, Some(b)).or_else(|| try_pair(b, Some(a))),
        _ => None,
    }
}

/// Checks that `val` is a zero-extended byte index tracing to `loaded_byte` through
/// stacked `ZExt` or `And(_, m)` with `(m & 0xFF) == 0xFF` (strictly rejecting `SExt`).
fn match_zext_u8_index(func: &Function, mut val: ValueId, loaded_byte: ValueId) -> bool {
    for _ in 0..6 {
        if val == loaded_byte {
            return true;
        }
        let Some(id) = defining_inst_id(func, val) else {
            return false;
        };
        let inst = func.insts[id.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::ZExt if ops.len() == 1 => {
                let src = ValueId::new(ops[0]);
                if func
                    .value_type(src)
                    .and_then(TypeId::int_bits)
                    .is_none_or(|w| w < 8)
                {
                    return false;
                }
                val = src;
            }
            Opcode::And if ops.len() >= 2 => {
                let a = ValueId::new(ops[0]);
                let b = ValueId::new(ops[1]);
                if const_int_of(func, b).is_some_and(|(m, _)| (m & 0xFF) == 0xFF) {
                    val = a;
                } else if const_int_of(func, a).is_some_and(|(m, _)| (m & 0xFF) == 0xFF) {
                    val = b;
                } else {
                    return false;
                }
            }
            _ => return false,
        }
    }
    val == loaded_byte
}

fn match_rodata_lut256(
    func: &Function,
    module: &Module,
    load_val: ValueId,
    load_ty: TypeId,
    mut lut_ptr: ValueId,
    loaded_byte: ValueId,
) -> Option<Lut256Info> {
    let mut total_off: i128 = 0;
    let mut lut_base: Option<ValueId> = None;

    for _ in 0..3 {
        let id = defining_inst_id(func, lut_ptr)?;
        let inst = func.insts[id.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Bitcast if !ops.is_empty() => {
                lut_ptr = ValueId::new(ops[0]);
            }
            Opcode::PtrOffset if ops.len() >= 2 => {
                let base = ValueId::new(ops[0]);
                let off = ValueId::new(ops[1]);
                if let Some((c, w)) = const_int_of(func, off) {
                    total_off = total_off.checked_add(sign_extend_bits(c, w))?;
                    lut_ptr = base;
                } else if match_zext_u8_index(func, off, loaded_byte) {
                    lut_base = Some(base);
                    break;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }

    let mut cur = lut_base?;
    let mut found_data: Option<DataId> = None;
    for _ in 0..5 {
        let id = defining_inst_id(func, cur)?;
        let inst = func.insts[id.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::AddrOfGlobal if !inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) => {
                let raw = *ops.first()?;
                found_data = Some(DataId::new(raw));
                break;
            }
            Opcode::Bitcast if !ops.is_empty() => {
                cur = ValueId::new(ops[0]);
            }
            Opcode::PtrOffset if ops.len() >= 2 => {
                let (c, w) = const_int_of(func, ValueId::new(ops[1]))?;
                total_off = total_off.checked_add(sign_extend_bits(c, w))?;
                cur = ValueId::new(ops[0]);
            }
            _ => return None,
        }
    }

    let data_id = found_data?;
    let obj = module.data_objects.get(data_id.index())?;
    if obj.section != DataSection::Rodata
        || obj.writable
        || !obj.relocs.is_empty()
        || !matches!(
            obj.linkage,
            Linkage::Internal
                | Linkage::Private
                | Linkage::External
                | Linkage::LinkOnceOdr
                | Linkage::WeakOdr
                | Linkage::AvailableExternally
        )
    {
        return None;
    }
    let base_off = usize::try_from(total_off).ok()?;
    let end_off = base_off.checked_add(256)?;
    if end_off > obj.bytes.len() {
        return None;
    }
    let mut table = [0u8; 256];
    table.copy_from_slice(&obj.bytes[base_off..end_off]);
    Some(Lut256Info {
        load_val,
        load_ty,
        data_id,
        base_off,
        table,
    })
}

fn match_lut_load_or_zext(
    func: &Function,
    mut v: ValueId,
    lut_val: ValueId,
    body_bb: BlockId,
) -> bool {
    for _ in 0..4 {
        if v == lut_val {
            return true;
        }
        let Some(id) = defining_inst_id(func, v) else {
            return false;
        };
        if func.inst_links[id.index()].block != body_bb {
            return false;
        }
        let inst = func.insts[id.index()];
        let ops = func.inst_raw_operands(&inst);
        if inst.op == Opcode::ZExt && ops.len() == 1 {
            v = ValueId::new(ops[0]);
        } else {
            return false;
        }
    }
    v == lut_val
}

fn eval_icmp_bits(pred: ICmpPred, a: u128, b: u128, bits: u8) -> bool {
    let ua = mask_bits(a, bits);
    let ub = mask_bits(b, bits);
    match pred {
        ICmpPred::Eq => ua == ub,
        ICmpPred::Ne => ua != ub,
        ICmpPred::Ult => ua < ub,
        ICmpPred::Ule => ua <= ub,
        ICmpPred::Ugt => ua > ub,
        ICmpPred::Uge => ua >= ub,
        ICmpPred::Slt => sign_extend_bits(ua, bits) < sign_extend_bits(ub, bits),
        ICmpPred::Sle => sign_extend_bits(ua, bits) <= sign_extend_bits(ub, bits),
        ICmpPred::Sgt => sign_extend_bits(ua, bits) > sign_extend_bits(ub, bits),
        ICmpPred::Sge => sign_extend_bits(ua, bits) >= sign_extend_bits(ub, bits),
    }
}

fn simplify_byte_pred(pred: BytePred) -> BytePred {
    match pred {
        BytePred::Not(inner) => match simplify_byte_pred(*inner) {
            BytePred::Not(inner2) => *inner2,
            BytePred::Cmp { pred: p, lhs, rhs } => BytePred::Cmp {
                pred: invert_pred(p),
                lhs,
                rhs,
            },
            other => BytePred::Not(Box::new(other)),
        },
        BytePred::BinOp { op, lhs, rhs } => BytePred::BinOp {
            op,
            lhs: Box::new(simplify_byte_pred(*lhs)),
            rhs: Box::new(simplify_byte_pred(*rhs)),
        },
        other => other,
    }
}

fn eval_const_byte_expr(expr: &ByteExpr, byte: u8) -> Option<u8> {
    match expr {
        ByteExpr::LoadedByte => Some(byte),
        ByteExpr::ConstByte(c) => Some(*c),
        ByteExpr::InvariantByte(_) => None,
        ByteExpr::Not(inner) => Some(!eval_const_byte_expr(inner, byte)?),
        ByteExpr::BinOp { op, lhs, rhs } => {
            let l = eval_const_byte_expr(lhs, byte)?;
            let r = eval_const_byte_expr(rhs, byte)?;
            match op {
                Opcode::And => Some(l & r),
                Opcode::Or => Some(l | r),
                Opcode::Xor => Some(l ^ r),
                Opcode::Add => Some(l.wrapping_add(r)),
                Opcode::Sub => Some(l.wrapping_sub(r)),
                _ => None,
            }
        }
    }
}

fn eval_const_byte_pred(pred: &BytePred, byte: u8) -> Option<bool> {
    match pred {
        BytePred::Cmp { pred: p, lhs, rhs } => {
            let l = eval_const_byte_expr(lhs, byte)?;
            let r = eval_const_byte_expr(rhs, byte)?;
            Some(eval_icmp_bits(*p, u128::from(l), u128::from(r), 8))
        }
        BytePred::Not(inner) => Some(!eval_const_byte_pred(inner, byte)?),
        BytePred::BinOp { op, lhs, rhs } => {
            let l = eval_const_byte_pred(lhs, byte)?;
            let r = eval_const_byte_pred(rhs, byte)?;
            match op {
                Opcode::And => Some(l && r),
                Opcode::Or => Some(l || r),
                Opcode::Xor => Some(l ^ r),
                _ => None,
            }
        }
    }
}

/// Counts how many byte values in `0..=255` satisfy a constant-only exit predicate.
/// Returns `None` if the predicate depends on a runtime loop-invariant byte.
fn const_pred_exit_byte_count(pred: &BytePred) -> Option<usize> {
    let mut count = 0usize;
    for b in 0..=255u8 {
        if eval_const_byte_pred(pred, b)? {
            count += 1;
        }
    }
    Some(count)
}

/// Encodes a 256-entry boolean byte predicate into compact contiguous-run NEON comparisons,
/// picking whichever of `S` or `!S` minimizes total SIMD ops (rejecting empty, full, or `> 4` runs).
fn encode_lut256_pred(truth: &[bool; 256]) -> Option<BytePred> {
    let extract_runs = |want: bool| -> Vec<(u8, u8)> {
        let mut runs = Vec::new();
        let mut i = 0usize;
        while i < 256 {
            if truth[i] == want {
                let lo = i as u8;
                while i + 1 < 256 && truth[i + 1] == want {
                    i += 1;
                }
                runs.push((lo, i as u8));
            }
            i += 1;
        }
        runs
    };

    let runs_t = extract_runs(true);
    let runs_f = extract_runs(false);
    if runs_t.is_empty() || runs_f.is_empty() {
        return None;
    }

    let run_cost = |&(lo, hi): &(u8, u8)| -> usize {
        if lo == hi || lo == 0 || hi == 255 {
            1
        } else {
            2
        }
    };
    let total_cost = |runs: &[(u8, u8)]| -> usize {
        runs.iter().map(run_cost).sum::<usize>() + runs.len().saturating_sub(1)
    };
    let cost_t = total_cost(&runs_t);
    let cost_f = total_cost(&runs_f) + 1;
    let (use_not, best_runs) = if cost_t <= cost_f {
        (false, &runs_t)
    } else {
        (true, &runs_f)
    };
    if best_runs.len() > 4 {
        return None;
    }

    let encode_run = |(lo, hi): (u8, u8)| -> BytePred {
        if lo == hi {
            BytePred::Cmp {
                pred: ICmpPred::Eq,
                lhs: ByteExpr::LoadedByte,
                rhs: ByteExpr::ConstByte(lo),
            }
        } else if lo == 0 {
            BytePred::Cmp {
                pred: ICmpPred::Ult,
                lhs: ByteExpr::LoadedByte,
                rhs: ByteExpr::ConstByte(hi + 1),
            }
        } else if hi == 255 {
            BytePred::Cmp {
                pred: ICmpPred::Uge,
                lhs: ByteExpr::LoadedByte,
                rhs: ByteExpr::ConstByte(lo),
            }
        } else {
            BytePred::Cmp {
                pred: ICmpPred::Ule,
                lhs: ByteExpr::BinOp {
                    op: Opcode::Sub,
                    lhs: Box::new(ByteExpr::LoadedByte),
                    rhs: Box::new(ByteExpr::ConstByte(lo)),
                },
                rhs: ByteExpr::ConstByte(hi - lo),
            }
        }
    };

    let mut iter = best_runs.iter().rev().copied().map(encode_run);
    let mut acc = iter.next()?;
    for r in iter {
        acc = BytePred::BinOp {
            op: Opcode::Or,
            lhs: Box::new(r),
            rhs: Box::new(acc),
        };
    }
    let pred = if use_not {
        BytePred::Not(Box::new(acc))
    } else {
        acc
    };
    Some(simplify_byte_pred(pred))
}

fn is_fast_cycle_invariant(
    func: &Function,
    v: ValueId,
    loop_blocks: &FxHashSet<BlockId>,
    extra_inv: Option<&FxHashSet<ValueId>>,
) -> bool {
    is_loop_invariant(func, v, loop_blocks) || extra_inv.is_some_and(|s| s.contains(&v))
}

/// Analyzes an outer loop whose fast-path cycle scans bytes via a pure byte predicate
/// (including 256B `.rodata` LUTs) while leaving non-IV Phis invariant, returning a plan
/// to inject an inner NEON fast-skip sub-loop jumping into `scalar_hdr`.
#[allow(clippy::too_many_arguments)]
fn analyze_fast_skip_subloop(
    func: &Function,
    module: Option<&Module>,
    cfg_info: &CfgInfo,
    _dom: &DomTree,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<FastSkipPlan> {
    let ph = lp.preheader?;
    let hdr = lp.header;
    if hdr == BlockId::new(0) || !block_jumps_to(func, ph, hdr) {
        return None;
    }
    if cfg_info
        .preds(hdr)
        .iter()
        .any(|&p| !cfg_info.is_reachable(p) || (p != ph && !lp.latches.contains(&p)))
    {
        return None;
    }
    if func
        .block_insts(hdr)
        .any(|iid| func.insts[iid.index()].op.is_eh_pad())
    {
        return None;
    }

    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();

    // Parse header terminator: `Branch(hcond, body, loop_exit)` (or inverted).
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
    let hcond = ValueId::new(htops[0]);
    let hthen = BlockId::new(htops[1]);
    let helse = BlockId::new(htops[2]);
    let (body, loop_exit, cont_on_true) =
        if loop_blocks.contains(&hthen) && !loop_blocks.contains(&helse) {
            (hthen, helse, true)
        } else if loop_blocks.contains(&helse) && !loop_blocks.contains(&hthen) {
            (helse, hthen, false)
        } else {
            return None;
        };
    if body == hdr || cfg_info.preds(body) != [hdr] {
        return None;
    }

    let hcmp_id = defining_inst_id(func, hcond)?;
    if func.inst_links[hcmp_id.index()].block != hdr {
        return None;
    }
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

    // Validate `body`: no Phis, no EH pads, pure insts + 1 stream I8 Load + optional 1 LUT Load.
    let body_term_id = func.blocks[body.index()].last_inst;
    if body_term_id.is_invalid() {
        return None;
    }
    let body_term = func.insts[body_term_id.index()];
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
    if bthen == belse {
        return None;
    }

    let mut body_loads: Vec<InstId> = Vec::with_capacity(2);
    for iid in func.block_insts(body) {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Phi || inst.op.is_eh_pad() {
            return None;
        }
        if inst.op == Opcode::Load {
            if inst.flags.contains(InstFlags::VOLATILE)
                || body_loads.len() >= 2
                || !matches!(func.value_type(inst.result), Some(TypeId::I8 | TypeId::I1))
            {
                return None;
            }
            body_loads.push(iid);
        } else if classify_inst_effect(func, &inst, None) != EffectKind::Pure {
            return None;
        }
    }
    if body_loads.is_empty() {
        return None;
    }

    // Collect `hdr` Phis.
    let header_phis: Vec<InstId> = func
        .block_insts(hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if header_phis.is_empty() {
        return None;
    }

    // Check `hdr` non-Phi/non-term instructions are all pure.
    let mut hdr_other_insts: Vec<InstId> = Vec::new();
    for iid in func.block_insts(hdr) {
        let inst = func.insts[iid.index()];
        if inst.op == Opcode::Phi || iid == hdr_term_id {
            continue;
        }
        if classify_inst_effect(func, &inst, None) != EffectKind::Pure {
            return None;
        }
        if iid != hcmp_id {
            hdr_other_insts.push(iid);
        }
    }

    // Check size budget once across the whole loop.
    let orig_insts: u32 = lp
        .blocks
        .iter()
        .map(|&bb| func.block_insts(bb).count() as u32)
        .fold(0u32, u32::saturating_add);
    let tier = cold_tiers.tier(hdr);
    let orig_est_bytes = orig_insts.saturating_mul(cfg.target.avg_inst_bytes);
    let new_est_bytes =
        orig_est_bytes.saturating_add(48u32.saturating_mul(cfg.target.avg_inst_bytes));
    if !allow_loop_expansion(cfg.level, tier, orig_est_bytes, new_est_bytes) {
        return None;
    }

    let (vec_width_bytes, vec_ty, movemask_ty) = if cfg.target.native_vec_bytes >= 32 {
        (32u32, TypeId::V256_I8, TypeId::I32)
    } else {
        (16u32, TypeId::V128_I8, TypeId::I16)
    };

    // Try both orientations of `body`'s branch (`(slow_bb, fast_cont, hit_on_true)`).
    for (slow_bb, fast_cont, hit_on_true) in [(bthen, belse, true), (belse, bthen, false)] {
        if slow_bb == hdr {
            continue;
        }
        let fast_backedge = if fast_cont == hdr {
            if !lp.latches.contains(&body) {
                continue;
            }
            FastBackedgeKind::BodyToHdr
        } else if loop_blocks.contains(&fast_cont)
            && fast_cont != body
            && lp.latches.contains(&fast_cont)
            && block_jumps_to(func, fast_cont, hdr)
            && !func
                .block_insts(fast_cont)
                .any(|iid| func.insts[iid.index()].op.is_eh_pad())
        {
            if cfg_info.preds(fast_cont) == [body] {
                let dedicated_ok = func.block_insts(fast_cont).all(|iid| {
                    let inst = func.insts[iid.index()];
                    inst.op != Opcode::Phi
                        && classify_inst_effect(func, &inst, None) == EffectKind::Pure
                });
                if !dedicated_ok {
                    continue;
                }
                FastBackedgeKind::DedicatedLatch(fast_cont)
            } else if cfg_info.preds(fast_cont).contains(&body)
                && cfg_info.preds(fast_cont).len() >= 2
                && cfg_info
                    .preds(fast_cont)
                    .iter()
                    .all(|&p| cfg_info.is_reachable(p))
            {
                // Verify `common_latch` has only Phis + pure insts and no external uses outside `hdr` Phis.
                let pure_cl = func.block_insts(fast_cont).all(|iid| {
                    let inst = func.insts[iid.index()];
                    inst.op == Opcode::Phi
                        || classify_inst_effect(func, &inst, None) == EffectKind::Pure
                });
                if !pure_cl || !latch_defs_only_used_in_hdr_phis(func, fast_cont, hdr) {
                    continue;
                }
                FastBackedgeKind::CommonLatch(fast_cont)
            } else {
                continue;
            }
        } else {
            continue;
        };

        let hdr_fast_pred = match fast_backedge {
            FastBackedgeKind::BodyToHdr => body,
            FastBackedgeKind::DedicatedLatch(fl) => fl,
            FastBackedgeKind::CommonLatch(cl) => cl,
        };
        let common_latch_opt = match fast_backedge {
            FastBackedgeKind::CommonLatch(cl) => Some(cl),
            _ => None,
        };

        // Partition `header_phis` into IV stepping Phi(s) and self-preserving `other_phis`.
        type PtrCand = (InstId, ValueId, Vec<(BlockId, ValueId)>, Option<ValueId>);
        type IntCand = (
            InstId,
            ValueId,
            TypeId,
            Vec<(BlockId, ValueId)>,
            Option<ValueId>,
        );
        let mut other_phi_vals: FxHashSet<ValueId> = FxHashSet::default();
        let mut ptr_cands: Vec<PtrCand> = Vec::new();
        let mut int_cands: Vec<IntCand> = Vec::new();
        let mut partition_ok = true;

        for &pid in &header_phis {
            let pinst = func.insts[pid.index()];
            let Some(pty) = func.value_type(pinst.result) else {
                partition_ok = false;
                break;
            };
            let incs = func.phi_incomings(&pinst);
            let Some(&(_, raw_fast_inc)) = incs.iter().find(|&&(p, _)| p == hdr_fast_pred) else {
                partition_ok = false;
                break;
            };
            let resolved_fast = resolve_fast_edge_val(func, raw_fast_inc, common_latch_opt, body);
            if resolved_fast == pinst.result {
                other_phi_vals.insert(pinst.result);
                continue;
            }
            let outer_incomings: Vec<(BlockId, ValueId)> = if common_latch_opt.is_some() {
                incs
            } else {
                incs.into_iter()
                    .filter(|&(p, _)| p != hdr_fast_pred)
                    .collect()
            };
            let fast_next = if common_latch_opt.is_some() {
                None
            } else {
                Some(raw_fast_inc)
            };
            if pty == TypeId::PTR
                && is_ptr_offset_one_on_fast(func, raw_fast_inc, pinst.result, common_latch_opt, body)
            {
                ptr_cands.push((pid, pinst.result, outer_incomings, fast_next));
            } else if matches!(pty, TypeId::I32 | TypeId::I64)
                && is_add_one_on_fast(func, raw_fast_inc, pinst.result, common_latch_opt, body)
            {
                int_cands.push((pid, pinst.result, pty, outer_incomings, fast_next));
            } else {
                partition_ok = false;
                break;
            }
        }
        if !partition_ok {
            continue;
        }

        // Non-Phi pure insts remaining in `hdr` (other than `hcmp_id`) must not depend on IV Phis or `hcond`.
        let mut iv_val_set: FxHashSet<ValueId> = FxHashSet::default();
        for &(_, v, _, _) in &ptr_cands {
            iv_val_set.insert(v);
        }
        for &(_, v, _, _, _) in &int_cands {
            iv_val_set.insert(v);
        }
        let hdr_pure_ok = hdr_other_insts.iter().all(|&iid| {
            let inst = func.insts[iid.index()];
            let uses = inst_value_uses(func, &inst);
            !uses.iter().any(|u| *u == hcond || iv_val_set.contains(u))
        });
        if !hdr_pure_ok {
            continue;
        }

        // Values remaining in `hdr` (`other_phis` + non-IV pure insts in `hdr`) are fast-cycle invariant!
        let mut fast_inv_vals = other_phi_vals;
        for &iid in &hdr_other_insts {
            let res = func.insts[iid.index()].result;
            if res.is_valid() {
                fast_inv_vals.insert(res);
            }
        }

        // Build `FastSkipIvKind` from the partitioned IV Phis and header bounds check.
        let (iv_kind, iv_ty) = if ptr_cands.is_empty() && int_cands.len() == 1 {
            let (iv_phi_id, iv_phi, iv_ty, outer_incomings, fast_next) = int_cands.remove(0);
            let Some((end_val, iv_signed)) = (match norm_pred {
                ICmpPred::Ult if hlhs == iv_phi => Some((hrhs, false)),
                ICmpPred::Slt if hlhs == iv_phi => Some((hrhs, true)),
                ICmpPred::Ugt if hrhs == iv_phi => Some((hlhs, false)),
                ICmpPred::Sgt if hrhs == iv_phi => Some((hlhs, true)),
                ICmpPred::Ne if hlhs == iv_phi => Some((hrhs, false)),
                ICmpPred::Ne if hrhs == iv_phi => Some((hlhs, false)),
                _ => None,
            }) else {
                continue;
            };
            if !is_fast_cycle_invariant(func, end_val, &loop_blocks, Some(&fast_inv_vals)) {
                continue;
            }
            (
                FastSkipIvKind::IntIndex {
                    iv_phi_id,
                    iv_phi,
                    iv_ty,
                    end_val,
                    iv_signed,
                    outer_incomings,
                    fast_next,
                },
                iv_ty,
            )
        } else if ptr_cands.len() == 1 && int_cands.len() <= 1 {
            let (ptr_phi_id, ptr_phi, ptr_outer_incomings, ptr_fast_next) = ptr_cands.remove(0);
            let Some(ptr_end) = (match norm_pred {
                ICmpPred::Ne | ICmpPred::Ult if hlhs == ptr_phi => Some(hrhs),
                ICmpPred::Ne | ICmpPred::Ugt if hrhs == ptr_phi => Some(hlhs),
                _ => None,
            }) else {
                continue;
            };
            if func.value_type(ptr_end) != Some(TypeId::PTR)
                || !is_fast_cycle_invariant(func, ptr_end, &loop_blocks, Some(&fast_inv_vals))
            {
                continue;
            }
            let idx = int_cands
                .pop()
                .map(|(idx_phi_id, idx_phi, idx_ty, outer_incomings, fast_next)| {
                    FastSkipIdxCounter {
                        idx_phi_id,
                        idx_phi,
                        idx_ty,
                        outer_incomings,
                        fast_next,
                    }
                });
            (
                FastSkipIvKind::PtrStep {
                    ptr_phi_id,
                    ptr_phi,
                    ptr_end,
                    ptr_outer_incomings,
                    ptr_fast_next,
                    idx,
                },
                TypeId::I64,
            )
        } else {
            continue;
        };

        // Identify stream `Load(I8)` + optional 256B `.rodata` LUT `Load(I8|I1)` in `body`.
        let match_stream_addr = |load_ptr: ValueId| -> Option<(ValueId, i64, AddrIndexExt)> {
            match &iv_kind {
                FastSkipIvKind::IntIndex {
                    iv_phi, iv_signed, ..
                } => {
                    let (base, off, ext) = match_byte_addr_with_inv(
                        func,
                        load_ptr,
                        *iv_phi,
                        &loop_blocks,
                        Some(&fast_inv_vals),
                    )?;
                    if (*iv_signed && ext == AddrIndexExt::ZExt64)
                        || (!*iv_signed && ext == AddrIndexExt::SExt64)
                    {
                        return None;
                    }
                    Some((base, off, ext))
                }
                FastSkipIvKind::PtrStep { ptr_phi, .. } => {
                    let off = match_ptr_plus_const(func, load_ptr, *ptr_phi)?;
                    Some((*ptr_phi, off, AddrIndexExt::None))
                }
            }
        };
        let Some((loaded_byte, raw_ptr_base, const_byte_off, addr_ext, lut_info)) =
            identify_stream_and_lut_loads(func, module, &body_loads, match_stream_addr)
        else {
            continue;
        };

        // Match pure byte predicate (including 256B `.rodata` LUT).
        let Some(raw_byte_pred) = match_byte_pred(
            func,
            hit_cond,
            loaded_byte,
            lut_info.as_ref(),
            body,
            &loop_blocks,
            Some(&fast_inv_vals),
            0,
        ) else {
            continue;
        };
        let pred = simplify_byte_pred(if hit_on_true {
            raw_byte_pred
        } else {
            BytePred::Not(Box::new(raw_byte_pred))
        });
        if const_pred_exit_byte_count(&pred).is_some_and(|n| n > 240) {
            continue;
        }

        let ptr_base = match iv_kind {
            FastSkipIvKind::IntIndex { .. } => Some(raw_ptr_base),
            FastSkipIvKind::PtrStep { .. } => None,
        };

        return Some(FastSkipPlan {
            hdr,
            body,
            loop_exit,
            hcmp_id,
            hdr_term_id,
            fast_backedge,
            iv_kind,
            iv_ty,
            ptr_base,
            const_byte_off,
            addr_ext,
            pred,
            vec_width_bytes,
            vec_ty,
            movemask_ty,
        });
    }

    None
}

fn latch_defs_only_used_in_hdr_phis(func: &Function, latch: BlockId, hdr: BlockId) -> bool {
    let mut defs: FxHashSet<ValueId> = FxHashSet::default();
    for iid in func.block_insts(latch) {
        let res = func.insts[iid.index()].result;
        if res.is_valid() {
            defs.insert(res);
        }
    }
    if defs.is_empty() {
        return true;
    }
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if bb == latch {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if bb == hdr && inst.op == Opcode::Phi {
                let bad = func
                    .phi_incomings(&inst)
                    .into_iter()
                    .any(|(p, v)| p != latch && defs.contains(&v));
                if bad {
                    return false;
                }
            } else if inst_value_uses(func, &inst)
                .into_iter()
                .any(|v| defs.contains(&v))
            {
                return false;
            }
        }
    }
    true
}

fn resolve_fast_edge_val(
    func: &Function,
    val: ValueId,
    common_latch: Option<BlockId>,
    body: BlockId,
) -> ValueId {
    let Some(cl) = common_latch else {
        return val;
    };
    let Some(id) = defining_inst_id(func, val) else {
        return val;
    };
    if func.inst_links[id.index()].block != cl {
        return val;
    }
    let inst = func.insts[id.index()];
    if inst.op != Opcode::Phi {
        return val;
    }
    func.phi_incomings(&inst)
        .into_iter()
        .find(|&(p, _)| p == body)
        .map_or(val, |(_, v)| v)
}

fn is_add_one_on_fast(
    func: &Function,
    raw_val: ValueId,
    base: ValueId,
    common_latch: Option<BlockId>,
    body: BlockId,
) -> bool {
    let val = resolve_fast_edge_val(func, raw_val, common_latch, body);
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
    let a = resolve_fast_edge_val(func, ValueId::new(ops[0]), common_latch, body);
    let b = resolve_fast_edge_val(func, ValueId::new(ops[1]), common_latch, body);
    (a == base && const_int_of(func, b).is_some_and(|(c, _)| c == 1))
        || (b == base && const_int_of(func, a).is_some_and(|(c, _)| c == 1))
}

fn is_ptr_offset_one_on_fast(
    func: &Function,
    raw_val: ValueId,
    base: ValueId,
    common_latch: Option<BlockId>,
    body: BlockId,
) -> bool {
    let val = resolve_fast_edge_val(func, raw_val, common_latch, body);
    let Some(id) = defining_inst_id(func, val) else {
        return false;
    };
    let inst = func.insts[id.index()];
    if inst.op != Opcode::PtrOffset {
        return false;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return false;
    }
    let p = resolve_fast_edge_val(func, ValueId::new(ops[0]), common_latch, body);
    let off = resolve_fast_edge_val(func, ValueId::new(ops[1]), common_latch, body);
    p == base && const_int_of(func, off).is_some_and(|(c, _)| c == 1)
}

#[allow(clippy::too_many_arguments)]
fn match_byte_pred(
    func: &Function,
    v: ValueId,
    loaded_byte: ValueId,
    lut: Option<&Lut256Info>,
    body_bb: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
    extra_inv: Option<&FxHashSet<ValueId>>,
    depth: u32,
) -> Option<BytePred> {
    if depth > 8 || func.value_type(v) != Some(TypeId::I1) {
        return None;
    }
    if let Some(lut) = lut
        && v == lut.load_val
        && lut.load_ty == TypeId::I1
    {
        let mut truth = [false; 256];
        for (i, &b) in lut.table.iter().enumerate() {
            truth[i] = (b & 1) != 0;
        }
        return encode_lut256_pred(&truth);
    }
    let id = defining_inst_id(func, v)?;
    if func.inst_links[id.index()].block != body_bb {
        return None;
    }
    let inst = func.insts[id.index()];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::Trunc if ops.len() == 1 => {
            let lut = lut?;
            if ValueId::new(ops[0]) == lut.load_val && lut.load_ty == TypeId::I8 {
                let mut truth = [false; 256];
                for (i, &b) in lut.table.iter().enumerate() {
                    truth[i] = (b & 1) != 0;
                }
                encode_lut256_pred(&truth)
            } else {
                None
            }
        }
        Opcode::ICmp if ops.len() >= 2 => {
            let pred = ICmpPred::from_u16(inst.aux)?;
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            let op_ty = func.value_type(a)?;
            if let Some(lut) = lut
                && let Some(op_w) = op_ty.int_bits()
            {
                let lut_entry_val = |byte_val: u8| -> u128 {
                    if lut.load_ty == TypeId::I1 {
                        u128::from(byte_val & 1)
                    } else {
                        u128::from(byte_val)
                    }
                };
                if match_lut_load_or_zext(func, a, lut.load_val, body_bb)
                    && let Some((c, _)) = const_int_of(func, b)
                {
                    let mut truth = [false; 256];
                    for (i, &entry) in lut.table.iter().enumerate() {
                        truth[i] = eval_icmp_bits(pred, lut_entry_val(entry), c, op_w);
                    }
                    return encode_lut256_pred(&truth);
                }
                if match_lut_load_or_zext(func, b, lut.load_val, body_bb)
                    && let Some((c, _)) = const_int_of(func, a)
                {
                    let mut truth = [false; 256];
                    for (i, &entry) in lut.table.iter().enumerate() {
                        truth[i] = eval_icmp_bits(pred, c, lut_entry_val(entry), op_w);
                    }
                    return encode_lut256_pred(&truth);
                }
            }
            if op_ty == TypeId::I8 {
                let lhs =
                    match_byte_expr(func, a, loaded_byte, body_bb, loop_blocks, extra_inv, 0)?;
                let rhs =
                    match_byte_expr(func, b, loaded_byte, body_bb, loop_blocks, extra_inv, 0)?;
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
                if let Some(lhs) =
                    match_zext_byte_expr(func, a, loaded_byte, body_bb, loop_blocks, extra_inv)
                    && let Some((c, _)) = const_int_of(func, b)
                    && c <= 255
                {
                    return Some(BytePred::Cmp {
                        pred,
                        lhs,
                        rhs: ByteExpr::ConstByte(c as u8),
                    });
                }
                if let Some(rhs) =
                    match_zext_byte_expr(func, b, loaded_byte, body_bb, loop_blocks, extra_inv)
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
                lut,
                body_bb,
                loop_blocks,
                extra_inv,
                depth + 1,
            )?;
            Some(BytePred::Not(Box::new(inner)))
        }
        Opcode::And | Opcode::Or | Opcode::Xor if ops.len() >= 2 => {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if inst.op == Opcode::And
                && let Some(bitset_pred) = match_bitset_scan_pred(
                    func,
                    a,
                    b,
                    loaded_byte,
                    body_bb,
                    loop_blocks,
                    extra_inv,
                )
                .or_else(|| {
                    match_bitset_scan_pred(
                        func,
                        b,
                        a,
                        loaded_byte,
                        body_bb,
                        loop_blocks,
                        extra_inv,
                    )
                })
            {
                return Some(bitset_pred);
            }
            let lhs = match_byte_pred(
                func,
                a,
                loaded_byte,
                lut,
                body_bb,
                loop_blocks,
                extra_inv,
                depth + 1,
            )?;
            let rhs = match_byte_pred(
                func,
                b,
                loaded_byte,
                lut,
                body_bb,
                loop_blocks,
                extra_inv,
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

/// Decodes a 32- or 64-bit constant bitset byte-membership predicate (such as
/// `serde_json::SliceRead::eat_whitespace` or `SwitchBitTestPass` output):
/// `in_rng = ICmp(Ult|Ule|Ugt|Uge, shifted, span)` AND `((const_mask >> safe_sh) & 1) != 0`,
/// where `shifted` is `ZExt(loaded_byte)` or `Sub(ZExt(loaded_byte), base)` (`base <= 255`),
/// `safe_sh` is `shifted` or `Select(in_rng, shifted, _)`, `1 <= span <= shift_bits`, and
/// `1..=6` matching byte values exist in `0..=255`.
fn match_bitset_scan_pred(
    func: &Function,
    in_rng_val: ValueId,
    bit_set_val: ValueId,
    loaded_byte: ValueId,
    body_bb: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
    extra_inv: Option<&FxHashSet<ValueId>>,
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
    let shift_ty = func.value_type(shifted)?;
    let shift_bits = shift_ty.int_bits()?;
    if !matches!(shift_bits, 32 | 64) || span == 0 || span > u128::from(shift_bits) {
        return None;
    }

    let shift_base: u64 = if matches!(
        match_zext_byte_expr(func, shifted, loaded_byte, body_bb, loop_blocks, extra_inv),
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
                extra_inv,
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
    if shr_ops.len() < 2 || func.value_type(shr_val) != Some(shift_ty) {
        return None;
    }
    let (mask_raw, _) = const_int_of(func, ValueId::new(shr_ops[0]))?;
    let mask = mask_bits(mask_raw, shift_bits) as u64;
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
    let mut truth = [false; 256];
    for &bv in &vals {
        truth[bv as usize] = true;
    }
    encode_lut256_pred(&truth).or_else(|| Some(build_byte_eq_or_tree(&vals)))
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

fn match_zext_byte_expr(
    func: &Function,
    v: ValueId,
    loaded_byte: ValueId,
    body_bb: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
    extra_inv: Option<&FxHashSet<ValueId>>,
) -> Option<ByteExpr> {
    let id = defining_inst_id(func, v)?;
    let inst = func.insts[id.index()];
    if inst.op != Opcode::ZExt {
        return None;
    }
    let src = ValueId::new(*func.inst_raw_operands(&inst).first()?);
    match_byte_expr(func, src, loaded_byte, body_bb, loop_blocks, extra_inv, 0)
}

#[allow(clippy::too_many_arguments)]
fn match_byte_expr(
    func: &Function,
    v: ValueId,
    loaded_byte: ValueId,
    body_bb: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
    extra_inv: Option<&FxHashSet<ValueId>>,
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
    if is_fast_cycle_invariant(func, v, loop_blocks, extra_inv) {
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
                extra_inv,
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
                extra_inv,
                depth + 1,
            )?;
            let rhs = match_byte_expr(
                func,
                ValueId::new(ops[1]),
                loaded_byte,
                body_bb,
                loop_blocks,
                extra_inv,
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
    match_byte_addr_with_inv(func, ptr, iv_phi, loop_blocks, None)
}

fn match_byte_addr_with_inv(
    func: &Function,
    ptr: ValueId,
    iv_phi: ValueId,
    loop_blocks: &FxHashSet<BlockId>,
    extra_inv: Option<&FxHashSet<ValueId>>,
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
            let (root, base_c) = peel_invariant_ptr_const(func, base, loop_blocks, extra_inv)?;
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
    extra_inv: Option<&FxHashSet<ValueId>>,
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
    if is_fast_cycle_invariant(func, ptr, loop_blocks, extra_inv) {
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
    let (cold_rewind_4w_final, match_idx_4w) = emit_rewind_4w_idx(
        &mut em,
        cold_rewind_entry,
        v4_idx,
        m0,
        m1,
        m2,
        m3,
        zero_mask,
        plan.vec_width_bytes,
        plan.iv_ty,
    );

    // Reconstruct final matched value(s) & optional cold byte/LUT reloads in `cold_rewind_4w_final`.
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
    emit_cold_byte_and_lut_reloads(&mut em, plan, base_ptr, match_idx_4w, &mut rewind_vals_4w);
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
    let mut rewind_vals_1w_typed: Vec<(ValueId, TypeId, ValueId)> = Vec::new();
    match plan.iv_kind {
        ScanIvKind::IntIndex { iv_phi, iv_ty, .. } => {
            rewind_vals_1w_typed.push((iv_phi, iv_ty, match_idx_1w));
        }
        ScanIvKind::PtrStep {
            ptr_phi,
            ptr_start,
            idx,
            ..
        } => {
            let hit_ptr = em.ptr_offset(ptr_start, match_idx_1w);
            rewind_vals_1w_typed.push((ptr_phi, TypeId::PTR, hit_ptr));
            if let Some((_, idx_phi, idx_ty, idx_start)) = idx {
                let off_i = if idx_ty == TypeId::I64 {
                    match_idx_1w
                } else {
                    em.cast(Opcode::Trunc, match_idx_1w, idx_ty)
                };
                let hit_idx = em.binop(Opcode::Add, InstFlags::NONE, idx_start, off_i);
                rewind_vals_1w_typed.push((idx_phi, idx_ty, hit_idx));
            }
        }
    }
    emit_cold_byte_and_lut_reloads(
        &mut em,
        plan,
        base_ptr,
        match_idx_1w,
        &mut rewind_vals_1w_typed,
    );
    let rewind_vals_1w: Vec<ValueId> = rewind_vals_1w_typed.into_iter().map(|(_, _, v)| v).collect();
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
fn emit_rewind_4w_idx(
    em: &mut BlockEmitter<'_>,
    cold_rewind_entry: BlockId,
    v4_idx: ValueId,
    m0: ValueId,
    m1: ValueId,
    m2: ValueId,
    m3: ValueId,
    zero_mask: ValueId,
    vec_width_bytes: u32,
    iv_ty: TypeId,
) -> (BlockId, ValueId) {
    let mask_ty = if vec_width_bytes == 16 {
        TypeId::I16
    } else {
        TypeId::I32
    };
    let step = u128::from(vec_width_bytes);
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
    let k0 = em.vec_movemask(m0, mask_ty);
    let nz0 = em.icmp(ICmpPred::Ne, k0, zero_mask, TypeId::I1);
    em.branch(nz0, hit0, rewind_1);

    em.bb = hit0;
    let tz0 = em.unop(Opcode::Ctz, InstFlags::NONE, k0);
    let tz0_iv = widen_movemask_to_iv(em, tz0, mask_ty, iv_ty);
    let idx0 = em.binop(Opcode::Add, InstFlags::NONE, v4_idx, tz0_iv);
    em.jump(cold_rewind_done);

    em.bb = rewind_1;
    let k1 = em.vec_movemask(m1, mask_ty);
    let nz1 = em.icmp(ICmpPred::Ne, k1, zero_mask, TypeId::I1);
    em.branch(nz1, hit1, rewind_2);

    em.bb = hit1;
    let tz1 = em.unop(Opcode::Ctz, InstFlags::NONE, k1);
    let tz1_iv = widen_movemask_to_iv(em, tz1, mask_ty, iv_ty);
    let c1 = em.const_int(iv_ty, step);
    let off1 = em.binop(Opcode::Add, InstFlags::NONE, tz1_iv, c1);
    let idx1 = em.binop(Opcode::Add, InstFlags::NONE, v4_idx, off1);
    em.jump(cold_rewind_done);

    em.bb = rewind_2;
    let k2 = em.vec_movemask(m2, mask_ty);
    let nz2 = em.icmp(ICmpPred::Ne, k2, zero_mask, TypeId::I1);
    em.branch(nz2, hit2, rewind_3);

    em.bb = hit2;
    let tz2 = em.unop(Opcode::Ctz, InstFlags::NONE, k2);
    let tz2_iv = widen_movemask_to_iv(em, tz2, mask_ty, iv_ty);
    let c2 = em.const_int(iv_ty, step * 2);
    let off2 = em.binop(Opcode::Add, InstFlags::NONE, tz2_iv, c2);
    let idx2 = em.binop(Opcode::Add, InstFlags::NONE, v4_idx, off2);
    em.jump(cold_rewind_done);

    em.bb = rewind_3;
    let k3 = em.vec_movemask(m3, mask_ty);
    let tz3 = em.unop(Opcode::Ctz, InstFlags::NONE, k3);
    let tz3_iv = widen_movemask_to_iv(em, tz3, mask_ty, iv_ty);
    let c3 = em.const_int(iv_ty, step * 3);
    let off3 = em.binop(Opcode::Add, InstFlags::NONE, tz3_iv, c3);
    let idx3 = em.binop(Opcode::Add, InstFlags::NONE, v4_idx, off3);
    em.jump(cold_rewind_done);

    em.bb = cold_rewind_done;
    let (_, merged_idx) = em.phi(
        iv_ty,
        &[(hit0, idx0), (hit1, idx1), (hit2, idx2), (rewind_3, idx3)],
    );
    (cold_rewind_done, merged_idx)
}

fn emit_cold_byte_and_lut_reloads(
    em: &mut BlockEmitter<'_>,
    plan: &ScanUnrollPlan,
    base_ptr: ValueId,
    match_idx: ValueId,
    out: &mut Vec<(ValueId, TypeId, ValueId)>,
) {
    if !plan.need_byte_reload {
        return;
    }
    let idx_ptr = extend_idx(em, match_idx, plan.addr_ext);
    let r_ptr = em.ptr_offset(base_ptr, idx_ptr);
    let r_byte = em.load(r_ptr, TypeId::I8, 1);
    if plan.loaded_byte_ext_used {
        out.push((plan.loaded_byte, TypeId::I8, r_byte));
    }
    let r_lut_opt = plan.lut_reload.map(|lut| {
        let g_ptr = em.addr_of_data(lut.data_id);
        let lut_base = if lut.base_off == 0 {
            g_ptr
        } else {
            let off = em.const_int(TypeId::I64, lut.base_off as u128);
            em.ptr_offset(g_ptr, off)
        };
        let b64 = em.cast(Opcode::ZExt, r_byte, TypeId::I64);
        let lut_elem_ptr = em.ptr_offset(lut_base, b64);
        let r_lut = em.load(lut_elem_ptr, lut.load_ty, 1);
        if lut.lut_ext_used {
            out.push((lut.load_val, lut.load_ty, r_lut));
        }
        r_lut
    });
    for c in &plan.ext_body_casts {
        let src = if c.from_lut {
            r_lut_opt.expect("LUT reload must exist for LUT cast")
        } else {
            r_byte
        };
        let reloaded = em.cast(c.op, src, c.dst_ty);
        out.push((c.orig_val, c.dst_ty, reloaded));
    }
}

/// Injects an inner NEON fast-skip sub-loop into an outer write loop while keeping `hdr` as
/// outer header and moving the original IV Phi(s) + bounds branch into `scalar_hdr` with zero
/// edits inside `body`/`slow_bb`/`slow_latch`/`loop_exit`.
fn emit_fast_skip_subloop(func: &mut Function, plan: &FastSkipPlan) {
    let neon_check = func.create_block();
    let neon_wide = func.create_block();
    let vec4_loop = func.create_block();
    let vec4_latch = func.create_block();
    let post_vec4_check = func.create_block();
    let rewind_4w_entry = func.create_block();
    func.blocks[rewind_4w_entry.index()].cold = true;
    let cleanup1w_loop = func.create_block();
    let rewind_1w = func.create_block();
    func.blocks[rewind_1w.index()].cold = true;
    let cleanup1w_latch = func.create_block();
    let neon_done = func.create_block();
    let scalar_hdr = func.create_block();

    // 1. Insert outer IV Phi(s) at the top of `hdr` before moving original IV Phi(s) to `scalar_hdr`.
    let first_hdr = func.blocks[plan.hdr.index()].first_inst;
    let (iv_outer, idx_outer) = match &plan.iv_kind {
        FastSkipIvKind::IntIndex {
            iv_ty,
            outer_incomings,
            ..
        } => {
            let (_, v) = insert_phi_before(func, first_hdr, *iv_ty, outer_incomings);
            (v, None)
        }
        FastSkipIvKind::PtrStep {
            ptr_outer_incomings,
            idx,
            ..
        } => {
            let (_, p) = insert_phi_before(func, first_hdr, TypeId::PTR, ptr_outer_incomings);
            let idx_o = idx.as_ref().map(|ic| {
                insert_phi_before(func, first_hdr, ic.idx_ty, &ic.outer_incomings).1
            });
            (p, idx_o)
        }
    };

    // Remove fast-backedge incoming from `hdr`'s remaining `other_phis` in Shape A/B.
    match plan.fast_backedge {
        FastBackedgeKind::BodyToHdr => remove_phi_incoming(func, plan.hdr, plan.body),
        FastBackedgeKind::DedicatedLatch(fl) => remove_phi_incoming(func, plan.hdr, fl),
        FastBackedgeKind::CommonLatch(_) => {}
    }

    // Move original IV Phi(s), bounds ICmp, and header Branch intact into `scalar_hdr`.
    match &plan.iv_kind {
        FastSkipIvKind::IntIndex { iv_phi_id, .. } => {
            move_inst_to_block_end(func, *iv_phi_id, scalar_hdr);
        }
        FastSkipIvKind::PtrStep {
            ptr_phi_id, idx, ..
        } => {
            move_inst_to_block_end(func, *ptr_phi_id, scalar_hdr);
            if let Some(ic) = idx {
                move_inst_to_block_end(func, ic.idx_phi_id, scalar_hdr);
            }
        }
    }
    move_inst_to_block_end(func, plan.hcmp_id, scalar_hdr);
    move_inst_to_block_end(func, plan.hdr_term_id, scalar_hdr);

    if let Some((tw, fw)) = func.branch_weight(plan.hdr) {
        func.branch_weights.retain(|&(b, _, _)| b != plan.hdr);
        func.set_branch_weight(scalar_hdr, tw, fw);
    }
    rename_phi_pred(func, plan.loop_exit, plan.hdr, scalar_hdr);

    // 2. Redirect fast backedge to `scalar_hdr` (creating a tiny `fast_latch` for Shape C).
    let (fast_pred_bb, iv_fast_next, idx_fast_next) = match plan.fast_backedge {
        FastBackedgeKind::BodyToHdr => {
            patch_branch_target(func, plan.body, plan.hdr, scalar_hdr);
            let (iv_n, idx_n) = match &plan.iv_kind {
                FastSkipIvKind::IntIndex { fast_next, .. } => (fast_next.unwrap(), None),
                FastSkipIvKind::PtrStep {
                    ptr_fast_next, idx, ..
                } => (
                    ptr_fast_next.unwrap(),
                    idx.as_ref().map(|ic| ic.fast_next.unwrap()),
                ),
            };
            (plan.body, iv_n, idx_n)
        }
        FastBackedgeKind::DedicatedLatch(fl) => {
            patch_jump_target(func, fl, scalar_hdr);
            let (iv_n, idx_n) = match &plan.iv_kind {
                FastSkipIvKind::IntIndex { fast_next, .. } => (fast_next.unwrap(), None),
                FastSkipIvKind::PtrStep {
                    ptr_fast_next, idx, ..
                } => (
                    ptr_fast_next.unwrap(),
                    idx.as_ref().map(|ic| ic.fast_next.unwrap()),
                ),
            };
            (fl, iv_n, idx_n)
        }
        FastBackedgeKind::CommonLatch(cl) => {
            let fast_latch = func.create_block();
            let mut em_fl = BlockEmitter {
                func,
                bb: fast_latch,
            };
            let (iv_n, idx_n) = match &plan.iv_kind {
                FastSkipIvKind::IntIndex { iv_phi, iv_ty, .. } => {
                    let c1 = em_fl.const_int(*iv_ty, 1);
                    let next = em_fl.binop(Opcode::Add, InstFlags::NONE, *iv_phi, c1);
                    (next, None)
                }
                FastSkipIvKind::PtrStep { ptr_phi, idx, .. } => {
                    let c1_64 = em_fl.const_int(TypeId::I64, 1);
                    let p_next = em_fl.ptr_offset(*ptr_phi, c1_64);
                    let i_next = idx.as_ref().map(|ic| {
                        let c1 = em_fl.const_int(ic.idx_ty, 1);
                        em_fl.binop(Opcode::Add, InstFlags::NONE, ic.idx_phi, c1)
                    });
                    (p_next, i_next)
                }
            };
            em_fl.jump(scalar_hdr);
            patch_branch_target(func, plan.body, cl, fast_latch);
            remove_phi_incoming(func, cl, plan.body);
            (fast_latch, iv_n, idx_n)
        }
    };

    let w = u128::from(plan.vec_width_bytes);
    let w4 = w * 4;

    // 3. `hdr`: `has_elems -> neon_check : scalar_hdr`.
    let mut em = BlockEmitter {
        func,
        bb: plan.hdr,
    };
    let (guard_start, guard_end, cmp_pred) = match &plan.iv_kind {
        FastSkipIvKind::IntIndex {
            end_val, iv_signed, ..
        } => (
            iv_outer,
            *end_val,
            if *iv_signed {
                ICmpPred::Slt
            } else {
                ICmpPred::Ult
            },
        ),
        FastSkipIvKind::PtrStep { ptr_end, .. } => {
            let s_int = em.cast(Opcode::PtrToInt, iv_outer, TypeId::I64);
            let e_int = em.cast(Opcode::PtrToInt, *ptr_end, TypeId::I64);
            (s_int, e_int, ICmpPred::Ult)
        }
    };
    let has_elems = em.icmp(cmp_pred, guard_start, guard_end, TypeId::I1);
    em.branch(has_elems, neon_check, scalar_hdr);

    // 4. `neon_check`: 2 scalar ops (`rem = end - start; rem >= W ? neon_wide : scalar_hdr`).
    em.bb = neon_check;
    let rem = em.binop(Opcode::Sub, InstFlags::NONE, guard_end, guard_start);
    let c_w = em.const_int(plan.iv_ty, w);
    let ge_1w = em.icmp(ICmpPred::Uge, rem, c_w, TypeId::I1);
    em.branch(ge_1w, neon_wide, scalar_hdr);

    // 5. `neon_wide`: materialize NEON constants/splats here (zero V128 live across `slow_bb`!).
    em.bb = neon_wide;
    let vec_iv_start = match &plan.iv_kind {
        FastSkipIvKind::IntIndex { .. } => iv_outer,
        FastSkipIvKind::PtrStep { .. } => em.const_int(TypeId::I64, 0),
    };
    let raw_base = match &plan.iv_kind {
        FastSkipIvKind::IntIndex { .. } => plan.ptr_base.expect("IntIndex requires ptr_base"),
        FastSkipIvKind::PtrStep { .. } => iv_outer,
    };
    let base_ptr = if plan.const_byte_off == 0 {
        raw_base
    } else {
        let c = em.const_int(TypeId::I64, plan.const_byte_off as i128 as u128);
        em.ptr_offset(raw_base, c)
    };
    let mut env = PredSplatEnv {
        vec_ty: plan.vec_ty,
        vec_bytes: plan.vec_width_bytes as u8,
        const_vecs: FxHashMap::default(),
        inv_vecs: FxHashMap::default(),
    };
    hoist_pred_splats(&mut em, &plan.pred, &mut env);

    let c_4w = em.const_int(plan.iv_ty, w4);
    let zero_mask = em.const_int(plan.movemask_ty, 0);
    let off_w = em.const_int(TypeId::I64, w);
    let off_2w = em.const_int(TypeId::I64, w * 2);
    let off_3w = em.const_int(TypeId::I64, w * 3);
    let ge_4w = em.icmp(ICmpPred::Uge, rem, c_4w, TypeId::I1);
    em.branch(ge_4w, vec4_loop, cleanup1w_loop);

    // 6. `vec4_loop` & `vec4_latch`.
    em.bb = vec4_loop;
    let (v4_idx_phi, v4_idx) = em.phi(
        plan.iv_ty,
        &[(neon_wide, vec_iv_start), (vec4_latch, vec_iv_start)],
    );
    let (v4_rem_phi, v4_rem) = em.phi(
        plan.iv_ty,
        &[(neon_wide, rem), (vec4_latch, rem)],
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
    em.branch(any_nz, rewind_4w_entry, vec4_latch);
    em.func.set_branch_weight(vec4_loop, 1, 1000);

    em.bb = vec4_latch;
    let v4_idx_next = em.binop(Opcode::Add, InstFlags::NONE, v4_idx, c_4w);
    let v4_rem_next = em.binop(Opcode::Sub, InstFlags::NONE, v4_rem, c_4w);
    let cont4 = em.icmp(ICmpPred::Uge, v4_rem_next, c_4w, TypeId::I1);
    em.branch(cont4, vec4_loop, post_vec4_check);
    set_phi_incoming_val(em.func, v4_idx_phi, vec4_latch, v4_idx_next);
    set_phi_incoming_val(em.func, v4_rem_phi, vec4_latch, v4_rem_next);

    em.bb = post_vec4_check;
    let ge_1w_after4 = em.icmp(ICmpPred::Uge, v4_rem_next, c_w, TypeId::I1);
    em.branch(ge_1w_after4, cleanup1w_loop, neon_done);

    // 7. `rewind_4w` -> reconstruct exact IV at hit and jump to `scalar_hdr`.
    let (rewind_4w_final, match_idx_4w) = emit_rewind_4w_idx(
        &mut em,
        rewind_4w_entry,
        v4_idx,
        m0,
        m1,
        m2,
        m3,
        zero_mask,
        plan.vec_width_bytes,
        plan.iv_ty,
    );
    em.bb = rewind_4w_final;
    let (hit4_iv, hit4_idx) = reconstruct_fast_skip_iv(
        &mut em,
        &plan.iv_kind,
        iv_outer,
        idx_outer,
        match_idx_4w,
    );
    em.jump(scalar_hdr);

    // 8. `cleanup1w_loop`, `rewind_1w`, `cleanup1w_latch`, `neon_done`.
    em.bb = cleanup1w_loop;
    let (v1_idx_phi, v1_idx) = em.phi(
        plan.iv_ty,
        &[
            (neon_wide, vec_iv_start),
            (post_vec4_check, v4_idx_next),
            (cleanup1w_latch, vec_iv_start),
        ],
    );
    let (v1_rem_phi, v1_rem) = em.phi(
        plan.iv_ty,
        &[
            (neon_wide, rem),
            (post_vec4_check, v4_rem_next),
            (cleanup1w_latch, rem),
        ],
    );
    let idx1_ptr = extend_idx(&mut em, v1_idx, plan.addr_ext);
    let p1w = em.ptr_offset(base_ptr, idx1_ptr);
    let v1w = em.load(p1w, plan.vec_ty, 1);
    let m1w = emit_pred_vec(&mut em, &plan.pred, v1w, &env);
    let k1w = em.vec_movemask(m1w, plan.movemask_ty);
    let k1w_nz = em.icmp(ICmpPred::Ne, k1w, zero_mask, TypeId::I1);
    em.branch(k1w_nz, rewind_1w, cleanup1w_latch);

    em.bb = rewind_1w;
    let tz1w = em.unop(Opcode::Ctz, InstFlags::NONE, k1w);
    let tz1w_iv = widen_movemask_to_iv(&mut em, tz1w, plan.movemask_ty, plan.iv_ty);
    let match_idx_1w = em.binop(Opcode::Add, InstFlags::NONE, v1_idx, tz1w_iv);
    let (hit1_iv, hit1_idx) = reconstruct_fast_skip_iv(
        &mut em,
        &plan.iv_kind,
        iv_outer,
        idx_outer,
        match_idx_1w,
    );
    em.jump(scalar_hdr);

    em.bb = cleanup1w_latch;
    let v1_idx_next = em.binop(Opcode::Add, InstFlags::NONE, v1_idx, c_w);
    let v1_rem_next = em.binop(Opcode::Sub, InstFlags::NONE, v1_rem, c_w);
    let cont1 = em.icmp(ICmpPred::Uge, v1_rem_next, c_w, TypeId::I1);
    em.branch(cont1, cleanup1w_loop, neon_done);
    set_phi_incoming_val(em.func, v1_idx_phi, cleanup1w_latch, v1_idx_next);
    set_phi_incoming_val(em.func, v1_rem_phi, cleanup1w_latch, v1_rem_next);

    em.bb = neon_done;
    let (_, done_off) = em.phi(
        plan.iv_ty,
        &[(post_vec4_check, v4_idx_next), (cleanup1w_latch, v1_idx_next)],
    );
    let (done_iv, done_idx) =
        reconstruct_fast_skip_iv(&mut em, &plan.iv_kind, iv_outer, idx_outer, done_off);
    em.jump(scalar_hdr);

    // 9. Update `scalar_hdr`'s moved original IV Phi(s) with all 6 predecessor edges.
    let main_incomings = [
        (plan.hdr, iv_outer),
        (neon_check, iv_outer),
        (neon_done, done_iv),
        (rewind_4w_final, hit4_iv),
        (rewind_1w, hit1_iv),
        (fast_pred_bb, iv_fast_next),
    ];
    match &plan.iv_kind {
        FastSkipIvKind::IntIndex { iv_phi_id, .. } => {
            set_phi_incomings(em.func, *iv_phi_id, &main_incomings);
        }
        FastSkipIvKind::PtrStep {
            ptr_phi_id, idx, ..
        } => {
            set_phi_incomings(em.func, *ptr_phi_id, &main_incomings);
            if let Some(ic) = idx {
                let idx_o = idx_outer.expect("idx_outer must exist for PtrStep with counter");
                let idx_incomings = [
                    (plan.hdr, idx_o),
                    (neon_check, idx_o),
                    (neon_done, done_idx.unwrap()),
                    (rewind_4w_final, hit4_idx.unwrap()),
                    (rewind_1w, hit1_idx.unwrap()),
                    (fast_pred_bb, idx_fast_next.unwrap()),
                ];
                set_phi_incomings(em.func, ic.idx_phi_id, &idx_incomings);
            }
        }
    }
}

fn reconstruct_fast_skip_iv(
    em: &mut BlockEmitter<'_>,
    iv_kind: &FastSkipIvKind,
    iv_outer: ValueId,
    idx_outer: Option<ValueId>,
    off_or_idx: ValueId,
) -> (ValueId, Option<ValueId>) {
    match iv_kind {
        FastSkipIvKind::IntIndex { .. } => (off_or_idx, None),
        FastSkipIvKind::PtrStep { idx, .. } => {
            let p = em.ptr_offset(iv_outer, off_or_idx);
            let i_val = idx.as_ref().map(|ic| {
                let idx_o = idx_outer.expect("idx_outer must exist for PtrStep with counter");
                let off_i = if ic.idx_ty == TypeId::I64 {
                    off_or_idx
                } else {
                    em.cast(Opcode::Trunc, off_or_idx, ic.idx_ty)
                };
                em.binop(Opcode::Add, InstFlags::NONE, idx_o, off_i)
            });
            (p, i_val)
        }
    }
}

fn move_inst_to_block_end(func: &mut Function, id: InstId, dst_bb: BlockId) {
    func.unlink_inst(id);
    let prev = func.blocks[dst_bb.index()].last_inst;
    func.inst_links[id.index()] = InstLink {
        prev,
        next: InstId::INVALID,
        block: dst_bb,
    };
    if prev.is_valid() {
        func.inst_links[prev.index()].next = id;
    } else {
        func.blocks[dst_bb.index()].first_inst = id;
    }
    func.blocks[dst_bb.index()].last_inst = id;
}

fn set_phi_incomings(func: &mut Function, phi_id: InstId, incomings: &[(BlockId, ValueId)]) {
    let mut words = Vec::with_capacity(incomings.len() * 2);
    for &(b, v) in incomings {
        words.push(b.raw());
        words.push(v.raw());
    }
    let (ops_start, ops_len) = func.push_operands(&words);
    func.insts[phi_id.index()].ops_start = ops_start;
    func.insts[phi_id.index()].ops_len = ops_len;
}

fn patch_branch_target(func: &mut Function, bb: BlockId, old_tgt: BlockId, new_tgt: BlockId) {
    let last = func.blocks[bb.index()].last_inst;
    let inst = func.insts[last.index()];
    let (start, len) = operand_pool_span(func, &inst);
    if inst.op == Opcode::Branch && len >= 3 {
        if func.operand_pool[start + 1] == old_tgt.raw() {
            func.operand_pool[start + 1] = new_tgt.raw();
        }
        if func.operand_pool[start + 2] == old_tgt.raw() {
            func.operand_pool[start + 2] = new_tgt.raw();
        }
    }
}

fn patch_jump_target(func: &mut Function, bb: BlockId, new_tgt: BlockId) {
    let last = func.blocks[bb.index()].last_inst;
    let inst = func.insts[last.index()];
    let (start, len) = operand_pool_span(func, &inst);
    if inst.op == Opcode::Jump && len >= 1 {
        func.operand_pool[start] = new_tgt.raw();
    }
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

    fn addr_of_data(&mut self, data_id: DataId) -> ValueId {
        self.emit_val(
            Opcode::AddrOfGlobal,
            InstFlags::NONE,
            TypeId::PTR,
            ValueFlags::NONE,
            &[data_id.raw()],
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
        // `EarlyExitScan` must NOT add direct rewind edges into non-dedicated `found_bb`
        // (which would break SSA for downstream Phis); `FastSkipSubloop` may safely vectorize
        // by routing rewinds through `scalar_hdr` while leaving `found_bb` untouched.
        let found_bb = BlockId::new(4);
        let after_cfg = CfgInfo::compute(kfn);
        assert_eq!(
            after_cfg.preds(found_bb).len(),
            2,
            "non-dedicated found_bb must keep only its original 2 predecessors (no direct rewind edges)"
        );
    }

    /// Generates the 256-byte JSON escape LUT programmatically: non-zero for `0..=31`, `"` (`34`), `\` (`92`).
    fn build_json_escape_lut() -> Vec<u8> {
        let mut lut = vec![0u8; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            if i < 32 {
                *slot = b'u';
            }
        }
        lut[b'"' as usize] = b'"';
        lut[b'\\' as usize] = b'\\';
        lut[b'\n' as usize] = b'n';
        lut[b'\t' as usize] = b't';
        lut
    }

    #[test]
    fn scan_unroll_256b_escape_lut_and_live_byte_lut_in_found_bb() {
        // Exercises BOTH (a) 256B `.rodata` ESCAPE LUT recognition (`if ESCAPE[b] == 0 { continue; }`)
        // simplifying to zero `Opcode::Not` ops, AND (b) `loaded_byte`, `lut_load`, and `ZExt(lut_load)`
        // all live in `found_bb` via cold scalar reloads on 4w/1w rewind paths.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        cfg.target.native_vec_bytes = 16;

        for pos in [
            Some((0usize, b'"')),
            Some((15, b'\\')),
            Some((16, b'\n')),
            Some((63, 0x07)),
            Some((64, b'"')),
            Some((77, b'\t')),
            Some((135, b'\\')),
            None,
        ] {
            let mut buf = vec![b'a'; 142];
            if let Some((idx, ch)) = pos {
                buf[idx] = ch;
            }
            let mut mb = ModuleBuilder::new(target);
            let data_id = mb.add_data("esc_input", 1, DataSection::Rodata, buf);
            let lut_id = mb.add_data("JSON_ESCAPE_LUT", 1, DataSection::Rodata, build_json_escape_lut());

            let kernel = mb.declare_function(
                "find_escape_with_vals",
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
                let zero64 = fb.const_zero(TypeId::I64);
                let one64 = fb.const_int(TypeId::I64, 1);
                let zero8 = fb.const_zero(TypeId::I8);
                let neg_one = fb.const_int(TypeId::I64, (-1i64) as u64 as u128);
                let lut_base = fb.addr_of_data(lut_id);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero64)]);
                let in_bounds = fb.icmp(ICmpPred::Ult, i_phi, len);
                fb.branch(in_bounds, body, not_found_bb);

                fb.switch_to_block(body);
                let p = fb.ptr_offset(ptr, i_phi);
                let b = fb.load(p, TypeId::I8, 1);
                let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
                let lp = fb.ptr_offset(lut_base, b64);
                let esc = fb.load(lp, TypeId::I8, 1);
                let esc64 = fb.cast(Opcode::ZExt, esc, TypeId::I64);
                let is_plain = fb.icmp(ICmpPred::Eq, esc, zero8);
                fb.branch(is_plain, latch, found_bb);

                fb.switch_to_block(latch);
                let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i_phi, one64);
                fb.add_phi_incoming(i_phi_id, latch, i_next);
                fb.jump(hdr);

                // Use `i_phi`, `b`, `esc`, and `esc64` directly in `found_bb`!
                fb.switch_to_block(found_bb);
                let c256 = fb.const_int(TypeId::I64, 256);
                let c65536 = fb.const_int(TypeId::I64, 65536);
                let b_ext = fb.cast(Opcode::ZExt, b, TypeId::I64);
                let esc_ext = fb.cast(Opcode::ZExt, esc, TypeId::I64);
                let p1 = fb.mul(i_phi, c65536);
                let p2 = fb.mul(b_ext, c256);
                let s1 = fb.add(p1, p2);
                let s2 = fb.add(s1, esc64);
                let s3 = fb.add(s2, esc_ext);
                fb.ret(&[s3]);

                fb.switch_to_block(not_found_bb);
                fb.ret(&[neg_one]);
                fb.finish();
            }

            let driver = mb.declare_function(
                "driver_esc",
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
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(ScanUnrollPass);
            let after = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                driver,
                &[InterpValue::i64(142)],
                InterpConfig::default(),
            )
            .expect("256B ESCAPE LUT + cold reload scan must preserve exact semantics");
            let kfn = after.defined_func(kernel).unwrap();
            assert!(
                has_vec_movemask(kfn),
                "expected 256B ESCAPE LUT scan to vectorize"
            );
            let has_vec_not = (0..kfn.blocks.len()).any(|bi| {
                kfn.block_insts(BlockId::from_usize(bi)).any(|iid| {
                    let inst = kfn.insts[iid.index()];
                    inst.op == Opcode::Not
                        && kfn.value_type(inst.result).is_some_and(TypeId::is_vec)
                })
            });
            assert!(
                !has_vec_not,
                "simplified ESCAPE LUT predicate must compile with zero vector Not ops"
            );
        }
    }

    #[test]
    fn scan_unroll_fast_skip_subloop_in_outer_escape_write_loop() {
        // Models `serde_json::ser::format_escaped_str_contents`:
        // outer loop over `bytes.iter().enumerate()` (`PtrStep` + parallel `idx` + `start` Phi +
        // `common_latch`) accumulating a hash of unescaped chunk spans & escape tags on every hit,
        // tested across lengths 0, 5, 16, 31, 64, 150 with zero, one, and multiple escapes!
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        cfg.target.native_vec_bytes = 16;

        let cases: &[(usize, &[usize])] = &[
            (0, &[]),
            (5, &[]),
            (5, &[2]),
            (16, &[]),
            (16, &[0, 15]),
            (31, &[17]),
            (64, &[]),
            (64, &[3, 32, 63]),
            (150, &[]),
            (150, &[0, 19, 64, 65, 128, 149]),
        ];

        for &(len, escape_positions) in cases {
            let mut buf = vec![b'x'; len];
            for (k, &pos) in escape_positions.iter().enumerate() {
                buf[pos] = match k % 3 {
                    0 => b'"',
                    1 => b'\\',
                    _ => b'\n',
                };
            }

            let mut mb = ModuleBuilder::new(target);
            let data_id = mb.add_data("ser_input", 1, DataSection::Rodata, buf);
            let lut_id = mb.add_data("SER_ESCAPE_LUT", 1, DataSection::Rodata, build_json_escape_lut());

            // Side-effecting helper called from `slow_bb` (models `writer.write_all` + escape emit).
            let on_escape = mb.declare_function(
                "on_escape_chunk",
                vec![TypeId::I64, TypeId::I64, TypeId::I64, TypeId::I8],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(on_escape);
                let acc = fb.param(0);
                let start = fb.param(1);
                let idx = fb.param(2);
                let esc = fb.param(3);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let c131 = fb.const_int(TypeId::I64, 131);
                let span = fb.sub(idx, start);
                let e64 = fb.cast(Opcode::ZExt, esc, TypeId::I64);
                let m = fb.mul(acc, c131);
                let s1 = fb.add(m, span);
                let s2 = fb.add(s1, idx);
                let out = fb.add(s2, e64);
                fb.ret(&[out]);
                fb.finish();
            }

            let kernel = mb.declare_function(
                "format_escaped_contents_model",
                vec![TypeId::PTR, TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(kernel);
                let ptr_start = fb.param(0);
                let len_arg = fb.param(1);

                let ph = fb.create_block();
                let hdr = fb.create_block();
                let body = fb.create_block();
                let slow_bb = fb.create_block();
                let common_latch = fb.create_block();
                let loop_exit = fb.create_block();

                fb.switch_to_block(ph);
                let zero64 = fb.const_zero(TypeId::I64);
                let one64 = fb.const_int(TypeId::I64, 1);
                let zero8 = fb.const_zero(TypeId::I8);
                let ptr_end = fb.ptr_offset(ptr_start, len_arg);
                let lut_base = fb.addr_of_data(lut_id);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (ptr_phi_id, ptr_phi) = fb.phi(TypeId::PTR, &[(ph, ptr_start)]);
                let (idx_phi_id, idx_phi) = fb.phi(TypeId::I64, &[(ph, zero64)]);
                let (start_phi_id, start_phi) = fb.phi(TypeId::I64, &[(ph, zero64)]);
                let (acc_phi_id, acc_phi) = fb.phi(TypeId::I64, &[(ph, zero64)]);
                let has_more = fb.icmp(ICmpPred::Ne, ptr_phi, ptr_end);
                fb.branch(has_more, body, loop_exit);

                fb.switch_to_block(body);
                let b = fb.load(ptr_phi, TypeId::I8, 1);
                let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
                let lp = fb.ptr_offset(lut_base, b64);
                let esc = fb.load(lp, TypeId::I8, 1);
                let is_plain = fb.icmp(ICmpPred::Eq, esc, zero8);
                fb.branch(is_plain, common_latch, slow_bb);

                fb.switch_to_block(slow_bb);
                let acc_slow = fb
                    .call(on_escape, &[acc_phi, start_phi, idx_phi, esc], TypeId::I64, None, None)
                    .unwrap();
                let start_slow = fb.add(idx_phi, one64);
                fb.jump(common_latch);

                fb.switch_to_block(common_latch);
                let (_, start_next) =
                    fb.phi(TypeId::I64, &[(body, start_phi), (slow_bb, start_slow)]);
                let (_, acc_next) = fb.phi(TypeId::I64, &[(body, acc_phi), (slow_bb, acc_slow)]);
                let ptr_next = fb.ptr_offset(ptr_phi, one64);
                let idx_next = fb.add(idx_phi, one64);
                fb.add_phi_incoming(ptr_phi_id, common_latch, ptr_next);
                fb.add_phi_incoming(idx_phi_id, common_latch, idx_next);
                fb.add_phi_incoming(start_phi_id, common_latch, start_next);
                fb.add_phi_incoming(acc_phi_id, common_latch, acc_next);
                fb.jump(hdr);

                fb.switch_to_block(loop_exit);
                let tail_rem = fb.sub(len_arg, start_phi);
                let final_acc = fb.add(acc_phi, tail_rem);
                fb.ret(&[final_acc]);
                fb.finish();
            }

            let driver = mb.declare_function(
                "driver_ser",
                vec![TypeId::I64],
                vec![TypeId::I64],
                CallingConv::Rust,
            );
            {
                let mut fb = mb.build_function(driver);
                let bb0 = fb.create_block();
                fb.switch_to_block(bb0);
                let l = fb.param(0);
                let base = fb.addr_of_data(data_id);
                let res = fb.call(kernel, &[base, l], TypeId::I64, None, None).unwrap();
                fb.ret(&[res]);
                fb.finish();
            }

            let module = mb.finish();
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(ScanUnrollPass);
            let after = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                driver,
                &[InterpValue::i64(len as i64)],
                InterpConfig::default(),
            )
            .unwrap_or_else(|e| {
                panic!(
                    "fast-skip sub-loop failed diff_check_pass for len={len}, escapes={escape_positions:?}: {e}"
                )
            });
            let kfn = after.defined_func(kernel).unwrap();
            assert!(
                has_vec_movemask(kfn),
                "expected outer escape write loop (len={len}) to inject NEON fast-skip sub-loop"
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_bitset_scan_module(
        target: TargetSpec,
        buf: Vec<u8>,
        shift_ty: TypeId,
        shift_base: u64,
        span: u64,
        use_ule: bool,
        use_select: bool,
        commute_and: bool,
        use_trunc_bit: bool,
        mask: u64,
        continue_on_match: bool,
    ) -> (Module, wz_ir::FuncId, wz_ir::FuncId) {
        let mut mb = ModuleBuilder::new(target);
        let data_id = mb.add_data("bitset_buf", 1, DataSection::Rodata, buf);

        let kernel = mb.declare_function(
            "eat_ws_kernel",
            vec![TypeId::PTR, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(kernel);
            let ptr = fb.param(0);
            let len = fb.param(1);
            let out_idx = fb.param(2);

            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let latch = fb.create_block();
            let found_bb = fb.create_block();
            let not_found_bb = fb.create_block();

            fb.switch_to_block(ph);
            let zero64 = fb.const_zero(TypeId::I64);
            let one64 = fb.const_int(TypeId::I64, 1);
            let zero_s = fb.const_zero(shift_ty);
            let one_s = fb.const_int(shift_ty, 1);
            let base_c = fb.const_int(shift_ty, u128::from(shift_base));
            let span_c = fb.const_int(shift_ty, u128::from(if use_ule { span - 1 } else { span }));
            let mask_c = fb.const_int(shift_ty, u128::from(mask));
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero64)]);
            let in_bounds = fb.icmp(ICmpPred::Ult, i_phi, len);
            fb.branch(in_bounds, body, not_found_bb);

            fb.switch_to_block(body);
            let p = fb.ptr_offset(ptr, i_phi);
            let b = fb.load(p, TypeId::I8, 1);
            let b_ext = fb.cast(Opcode::ZExt, b, shift_ty);
            let shifted = if shift_base == 0 {
                b_ext
            } else {
                fb.sub(b_ext, base_c)
            };
            let in_rng = fb.icmp(
                if use_ule {
                    ICmpPred::Ule
                } else {
                    ICmpPred::Ult
                },
                shifted,
                span_c,
            );
            let safe_sh = if use_select {
                fb.select(in_rng, shifted, zero_s)
            } else {
                shifted
            };
            let shr = fb.binop(Opcode::LShr, InstFlags::NONE, mask_c, safe_sh);
            let bit_set = if use_trunc_bit {
                fb.cast(Opcode::Trunc, shr, TypeId::I1)
            } else {
                let bit = fb.binop(Opcode::And, InstFlags::NONE, shr, one_s);
                fb.icmp(ICmpPred::Ne, bit, zero_s)
            };
            let is_match = if commute_and {
                fb.binop(Opcode::And, InstFlags::NONE, bit_set, in_rng)
            } else {
                fb.binop(Opcode::And, InstFlags::NONE, in_rng, bit_set)
            };
            if continue_on_match {
                fb.branch(is_match, latch, found_bb);
            } else {
                fb.branch(is_match, found_bb, latch);
            }

            fb.switch_to_block(latch);
            let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i_phi, one64);
            fb.add_phi_incoming(i_phi_id, latch, i_next);
            fb.jump(hdr);

            fb.switch_to_block(found_bb);
            fb.store(out_idx, i_phi, 8);
            fb.ret(&[i_phi]);

            fb.switch_to_block(not_found_bb);
            fb.store(out_idx, len, 8);
            fb.ret(&[len]);
            fb.finish();
        }

        let driver = mb.declare_function(
            "driver_eat_ws",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let slot = fb.create_slot(8, 8);
            let bb0 = fb.create_block();
            fb.switch_to_block(bb0);
            let len = fb.param(0);
            let base = fb.addr_of_data(data_id);
            let out_p = fb.addr_of_slot(slot);
            let res = fb
                .call(kernel, &[base, len, out_p], TypeId::I64, None, None)
                .unwrap();
            let stored = fb.load(out_p, TypeId::I64, 8);
            let c1000 = fb.const_int(TypeId::I64, 1000);
            let m = fb.mul(res, c1000);
            let combined = fb.add(m, stored);
            fb.ret(&[combined]);
            fb.finish();
        }

        (mb.finish(), kernel, driver)
    }

    #[test]
    fn scan_unroll_eat_whitespace_bitset_all_lengths_and_boundaries() {
        // Models `serde_json::read::SliceRead::eat_whitespace`:
        // `{9, 10, 13, 32}` via `shifted = ZExt(b) - 9`, `shifted < 24 && ((0x800013 >> safe_sh) & 1) != 0`,
        // continuing on match and storing the stopped index to `&mut self.index` after the loop.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        cfg.target.native_vec_bytes = 16;

        let ws = *b"\t\n\r ";
        let boundary_bytes = [8u8, 11, 12, 14, 31, 33, 64, 255];

        // Positive: exit-on-match bitset scan `{9, 10, 13, 32}` (4/256 exiting bytes) vectorizes
        // across all edge lengths and boundary non-matching bytes.
        for &len in &[0usize, 1, 7, 15, 16, 17, 63, 64, 65, 200] {
            let mut cases: Vec<Vec<u8>> = Vec::new();
            // No matching bytes (pure scan through boundary non-whitespace bytes).
            cases.push(
                (0..len)
                    .map(|i| boundary_bytes[i % boundary_bytes.len()])
                    .collect(),
            );
            if len > 0 {
                // Leading match.
                let mut lead = (0..len)
                    .map(|i| boundary_bytes[i % boundary_bytes.len()])
                    .collect::<Vec<_>>();
                lead[0] = b' ';
                cases.push(lead);
                // Whitespace hit at start, middle, or end.
                for (wi, &wb) in ws.iter().enumerate() {
                    let mut buf = (0..len)
                        .map(|i| boundary_bytes[(i + wi) % boundary_bytes.len()])
                        .collect::<Vec<_>>();
                    let pos = match wi % 3 {
                        0 => len - 1,
                        1 => len / 2,
                        _ => (len - 1).min(15),
                    };
                    buf[pos] = wb;
                    cases.push(buf);
                }
            }

            for buf in cases {
                let (module, kernel, driver) = build_bitset_scan_module(
                    target,
                    buf,
                    TypeId::I64,
                    9,
                    24,
                    false,
                    true,
                    false,
                    false,
                    0x800013,
                    false,
                );
                let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
                pipe.add_function_pass(ScanUnrollPass);
                let after = crate::fuzz::diff_check_pipeline(
                    &module,
                    &pipe,
                    driver,
                    &[InterpValue::i64(len as i64)],
                    InterpConfig::default(),
                )
                .unwrap_or_else(|e| panic!("bitset exit-on-match failed for len={len}: {e}"));
                wz_ir::verify_module(&after).expect("post-pass bitset module must verify");
                let kfn = after.defined_func(kernel).unwrap();
                assert!(
                    has_vec_movemask(kfn),
                    "expected exit-on-match bitset loop (len={len}) to vectorize"
                );
            }
        }

        // Negative: high-exit-density continue-on-match skip loop (`eat_whitespace`, 252/256
        // exiting bytes) stays scalar to avoid 64-byte SIMD prologue overhead on byte-0 misses.
        {
            let mut buf = vec![b' '; 140];
            buf[0] = b'[';
            let (module, kernel, driver) = build_bitset_scan_module(
                target,
                buf,
                TypeId::I64,
                9,
                24,
                false,
                true,
                false,
                false,
                0x800013,
                true,
            );
            let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
            pipe.add_function_pass(ScanUnrollPass);
            let after = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                driver,
                &[InterpValue::i64(140)],
                InterpConfig::default(),
            )
            .unwrap();
            wz_ir::verify_module(&after).unwrap();
            assert!(
                !has_vec_movemask(after.defined_func(kernel).unwrap()),
                "high-exit-density eat_whitespace (252/256 exiting bytes) must stay scalar"
            );
        }
    }

    #[test]
    fn scan_unroll_bitset_commuted_base_zero_ule_trunc_and_i32() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        cfg.target.native_vec_bytes = 16;

        let mut buf = vec![b'a'; 140];
        buf[73] = b' ';
        let (module, kernel, driver) = build_bitset_scan_module(
            target,
            buf.clone(),
            TypeId::I64,
            0,
            33,
            true,
            false,
            true,
            true,
            0x1_0000_2600,
            false,
        );
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
        pipe.add_function_pass(ScanUnrollPass);
        let after = crate::fuzz::diff_check_pipeline(
            &module,
            &pipe,
            driver,
            &[InterpValue::i64(140)],
            InterpConfig::default(),
        )
        .unwrap();
        wz_ir::verify_module(&after).expect("post-pass commuted bitset module must verify");
        assert!(has_vec_movemask(after.defined_func(kernel).unwrap()));

        // I32 shift width (`span = 24 <= 32`) with non-zero base `9` and `mask = 0x800013`.
        let (module32, kernel32, driver32) = build_bitset_scan_module(
            target,
            buf,
            TypeId::I32,
            9,
            24,
            false,
            true,
            false,
            false,
            0x800013,
            false,
        );
        let after32 = crate::fuzz::diff_check_pipeline(
            &module32,
            &pipe,
            driver32,
            &[InterpValue::i64(140)],
            InterpConfig::default(),
        )
        .unwrap();
        wz_ir::verify_module(&after32).expect("post-pass i32 bitset module must verify");
        assert!(has_vec_movemask(after32.defined_func(kernel32).unwrap()));
    }

    #[test]
    fn scan_unroll_bitset_rejects_too_many_bits_oversized_span_and_i32_over_32() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        cfg.target.native_vec_bytes = 16;
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(ScanUnrollPass);

        let mut buf = vec![b'a'; 140];
        buf[75] = b' ';

        // 7 set bits (> 6 max), span > 64, and I32 span > 32 must all be rejected cleanly.
        let reject_cases: &[(TypeId, u64, u64, u64)] = &[
            (TypeId::I64, 0, 64, 0b1_0101_0101_0101), // 7 set bits
            (TypeId::I64, 0, 65, 0x1_0000_2600),      // span > 64
            (TypeId::I32, 9, 33, 0x800013),           // I32 span > 32
        ];
        for &(shift_ty, shift_base, span, mask) in reject_cases {
            let (module, kernel, driver) = build_bitset_scan_module(
                target,
                buf.clone(),
                shift_ty,
                shift_base,
                span,
                false,
                true,
                false,
                false,
                mask,
                false,
            );
            let after = crate::fuzz::diff_check_pipeline(
                &module,
                &pipe,
                driver,
                &[InterpValue::i64(140)],
                InterpConfig::default(),
            )
            .unwrap();
            wz_ir::verify_module(&after).expect("rejected bitset module must still verify");
            assert!(
                !has_vec_movemask(after.defined_func(kernel).unwrap()),
                "expected bitset (shift_ty={shift_ty:?}, span={span}, mask={mask:#x}) to be rejected"
            );
        }

        // Also reject `Select(unrelated_cond, shifted, 0)`.
        let mut mb = ModuleBuilder::new(target);
        let data_id = mb.add_data("bad_sel_buf", 1, DataSection::Rodata, buf);
        let kernel = mb.declare_function(
            "bad_select_bitset",
            vec![TypeId::PTR, TypeId::I64, TypeId::I1],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(kernel);
            let ptr = fb.param(0);
            let len = fb.param(1);
            let flag = fb.param(2);
            let ph = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let latch = fb.create_block();
            let found_bb = fb.create_block();
            let not_found_bb = fb.create_block();
            fb.switch_to_block(ph);
            let zero64 = fb.const_zero(TypeId::I64);
            let one64 = fb.const_int(TypeId::I64, 1);
            let c9 = fb.const_int(TypeId::I64, 9);
            let c24 = fb.const_int(TypeId::I64, 24);
            let mask_c = fb.const_int(TypeId::I64, 0x800013);
            fb.jump(hdr);
            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero64)]);
            let in_bounds = fb.icmp(ICmpPred::Ult, i_phi, len);
            fb.branch(in_bounds, body, not_found_bb);
            fb.switch_to_block(body);
            let p = fb.ptr_offset(ptr, i_phi);
            let b = fb.load(p, TypeId::I8, 1);
            let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
            let shifted = fb.sub(b64, c9);
            let in_rng = fb.icmp(ICmpPred::Ult, shifted, c24);
            let bad_sh = fb.select(flag, shifted, zero64);
            let shr = fb.binop(Opcode::LShr, InstFlags::NONE, mask_c, bad_sh);
            let bit = fb.binop(Opcode::And, InstFlags::NONE, shr, one64);
            let bit_set = fb.icmp(ICmpPred::Ne, bit, zero64);
            let is_ws = fb.binop(Opcode::And, InstFlags::NONE, in_rng, bit_set);
            fb.branch(is_ws, latch, found_bb);
            fb.switch_to_block(latch);
            let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i_phi, one64);
            fb.add_phi_incoming(i_phi_id, latch, i_next);
            fb.jump(hdr);
            fb.switch_to_block(found_bb);
            fb.ret(&[i_phi]);
            fb.switch_to_block(not_found_bb);
            fb.ret(&[len]);
            fb.finish();
        }
        let driver = mb.declare_function(
            "driver_bad_sel",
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
            let t = fb.const_int(TypeId::I1, 1);
            let res = fb.call(kernel, &[base, len, t], TypeId::I64, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        let after = crate::fuzz::diff_check_pipeline(
            &module,
            &pipe,
            driver,
            &[InterpValue::i64(140)],
            InterpConfig::default(),
        )
        .unwrap();
        wz_ir::verify_module(&after).expect("rejected bad-select module must still verify");
        assert!(
            !has_vec_movemask(after.defined_func(kernel).unwrap()),
            "bitset with unrelated Select condition must be rejected"
        );
    }

    #[test]
    fn scan_unroll_accepts_available_externally_lut_and_rejects_interposable() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        cfg.target.native_vec_bytes = 16;

        let build_lut_scan = |lut_bytes: Vec<u8>,
                              linkage: Linkage,
                              writable: bool,
                              add_reloc: bool| {
            let mut buf = vec![b'a'; 142];
            buf[77] = b'"';
            let mut mb = ModuleBuilder::new(target);
            let data_id = mb.add_data("lut_scan_input", 8, DataSection::Rodata, buf);
            let lut_id = mb.add_data("EXT_ESCAPE_LUT", 8, DataSection::Rodata, lut_bytes);

            let kernel = mb.declare_function(
                "find_escape_linkage",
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
                let zero64 = fb.const_zero(TypeId::I64);
                let one64 = fb.const_int(TypeId::I64, 1);
                let zero8 = fb.const_zero(TypeId::I8);
                let neg_one = fb.const_int(TypeId::I64, (-1i64) as u64 as u128);
                let lut_base = fb.addr_of_data(lut_id);
                fb.jump(hdr);

                fb.switch_to_block(hdr);
                let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero64)]);
                let in_bounds = fb.icmp(ICmpPred::Ult, i_phi, len);
                fb.branch(in_bounds, body, not_found_bb);

                fb.switch_to_block(body);
                let p = fb.ptr_offset(ptr, i_phi);
                let b = fb.load(p, TypeId::I8, 1);
                let b64 = fb.cast(Opcode::ZExt, b, TypeId::I64);
                let lp = fb.ptr_offset(lut_base, b64);
                let esc = fb.load(lp, TypeId::I8, 1);
                let is_plain = fb.icmp(ICmpPred::Eq, esc, zero8);
                fb.branch(is_plain, latch, found_bb);

                fb.switch_to_block(latch);
                let i_next = fb.binop(Opcode::Add, InstFlags::NUW, i_phi, one64);
                fb.add_phi_incoming(i_phi_id, latch, i_next);
                fb.jump(hdr);

                fb.switch_to_block(found_bb);
                fb.ret(&[i_phi]);

                fb.switch_to_block(not_found_bb);
                fb.ret(&[neg_one]);
                fb.finish();
            }

            let driver = mb.declare_function(
                "driver_lut_linkage",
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

            let mut module = mb.finish();
            let obj = &mut module.data_objects[lut_id.index()];
            obj.linkage = linkage;
            obj.writable = writable;
            if add_reloc {
                obj.relocs
                    .push(wz_ir::DataReloc::abs_ptr(256, wz_ir::GlobalRef::Data(data_id), 0));
            }
            (module, kernel, driver)
        };

        // Positive: `AvailableExternally` immutable `.rodata` LUT vectorizes cleanly.
        let (mod_ok, k_ok, d_ok) =
            build_lut_scan(build_json_escape_lut(), Linkage::AvailableExternally, false, false);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg.clone());
        pipe.add_function_pass(ScanUnrollPass);
        let after_ok = crate::fuzz::diff_check_pipeline(
            &mod_ok,
            &pipe,
            d_ok,
            &[InterpValue::i64(142)],
            InterpConfig::default(),
        )
        .expect("AvailableExternally .rodata LUT scan must preserve semantics");
        assert!(
            has_vec_movemask(after_ok.defined_func(k_ok).unwrap()),
            "AvailableExternally immutable .rodata LUT must vectorize"
        );

        // Negatives: interposable linkages (`WeakAny`, `LinkOnceAny`, `Common`), `writable`,
        // and non-empty `relocs` must all be rejected.
        for (linkage, writable, add_reloc, label) in [
            (Linkage::WeakAny, false, false, "WeakAny"),
            (Linkage::LinkOnceAny, false, false, "LinkOnceAny"),
            (Linkage::Common, false, false, "Common"),
            (Linkage::AvailableExternally, true, false, "writable"),
            (Linkage::AvailableExternally, false, true, "relocs"),
        ] {
            let mut lut = build_json_escape_lut();
            if add_reloc {
                lut.extend_from_slice(&[0u8; 8]);
            }
            let (m, k, d) = build_lut_scan(lut, linkage, writable, add_reloc);
            let after = crate::fuzz::diff_check_pipeline(
                &m,
                &pipe,
                d,
                &[InterpValue::i64(142)],
                InterpConfig::default(),
            )
            .unwrap_or_else(|e| panic!("rejected LUT ({label}) failed diff check: {e}"));
            wz_ir::verify_module(&after).unwrap();
            assert!(
                !has_vec_movemask(after.defined_func(k).unwrap()),
                "LUT with {label} must NOT vectorize"
            );
        }
    }

    #[test]
    fn scan_unroll_fast_skips_two_block_function() {
        let target = wz_ir::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = wz_ir::ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "two_block",
            vec![TypeId::I64],
            vec![TypeId::I64],
            wz_ir::CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fid);
            let x = fb.param(0);
            let b0 = fb.create_block();
            let b1 = fb.create_block();
            fb.switch_to_block(b0);
            fb.jump(b1);
            fb.switch_to_block(b1);
            fb.ret(&[x]);
            fb.finish();
        }
        let mut module = mb.finish();
        let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Aggressive, target);
        let mut cache = FunctionAnalysisCache::new();
        let preserved = ScanUnrollPass
            .run(module.defined_func_mut(fid).unwrap(), None, &cfg, &mut cache)
            .unwrap();
        assert_eq!(preserved, PreservedAnalyses::ALL);
        assert!(!can_vectorize_scan_unroll(
            module.defined_func(fid).unwrap(),
            None,
            &cfg,
            &mut cache,
        ));
    }

    #[test]
    fn scan_unroll_handles_reversed_ne_loop_bound_and_16b_chunked_rewind() {
        let target = wz_ir::TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut buf = vec![b'x'; 200];
        buf[17] = b'\n';
        buf[83] = b'\n';
        let mut mb = wz_ir::ModuleBuilder::new(target);
        let data_id = mb.add_data("hay_ne_rev", 16, wz_ir::DataSection::Rodata, buf);
        let kernel = mb.declare_function(
            "find_ne_rev",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I64],
            wz_ir::CallingConv::Rust,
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
            let nl = fb.const_int(TypeId::I8, u128::from(b'\n'));
            let neg_one = fb.const_int(TypeId::I64, (-1i64) as u64 as u128);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (i_phi_id, i_phi) = fb.phi(TypeId::I64, &[(ph, zero)]);
            // Reversed `len != i_phi` (exercises the fixed second `ICmpPred::Ne` match arm).
            let cont = fb.icmp(ICmpPred::Ne, len, i_phi);
            fb.branch(cont, body, not_found_bb);

            fb.switch_to_block(body);
            let p = fb.ptr_offset(ptr, i_phi);
            let b = fb.load(p, TypeId::I8, 1);
            let hit = fb.icmp(ICmpPred::Eq, b, nl);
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
            "driver_ne_rev",
            vec![TypeId::I64],
            vec![TypeId::I64],
            wz_ir::CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let len = fb.param(0);
            let base = fb.addr_of_data(data_id);
            let res = fb.call(kernel, &[base, len], TypeId::I64, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(wz_target::OptLevel::Aggressive, target);
        for len in [0i64, 16, 18, 84, 128, 200] {
            let after = diff_check_pass(
                &module,
                &ScanUnrollPass,
                driver,
                &[InterpValue::i64(len)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .expect("reversed Ne scan_unroll must match scalar execution");
            wz_ir::verify_function(&after, kernel).unwrap();
            assert!(
                has_vec_movemask(after.defined_func(kernel).unwrap()),
                "expected reversed Ne loop to vectorize"
            );
        }
    }
}
