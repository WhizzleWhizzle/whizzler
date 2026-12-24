//! Tail-call marking (`Call` -> `TailCall`) and self-recursive tail / associative-
//! commutative accumulator recursion elimination into explicit loops (`06-wz-opt.md` §3.8).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, BlockId, CallTarget, EhAux, FuncId, Function, ICmpPred, Inst, InstFlags,
    InstId, InstLink, Module, Opcode, ParamKind, RegionKind, Signature, TypeId, ValueFlags,
    ValueId,
};
use wz_target::CallingConv;

use crate::analysis::{CfgInfo, EscapeKind, compute_escape_map};
use crate::passes::util::{
    for_each_inst_value_use, insert_const_int_before, mask_bits, remove_phi_incoming,
    rename_phi_pred, unlink_inst_clean,
};
use crate::pipeline::{
    FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses,
};

/// Converts self-recursive tail & accumulator patterns into loops, and marks
/// remaining eligible tail calls as [`Opcode::TailCall`].
pub struct TailRecPass;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AccOp {
    Add,
    Mul,
    And,
    Or,
    Xor,
    SMin,
    SMax,
    UMin,
    UMax,
}

impl AccOp {
    fn identity(self, bits: u8) -> u128 {
        match self {
            Self::Add | Self::Or | Self::Xor | Self::UMax => 0,
            Self::Mul => 1,
            Self::And | Self::UMin => mask_bits(u128::MAX, bits),
            Self::SMin => {
                if bits <= 1 {
                    0
                } else {
                    (1u128 << (bits - 1)) - 1
                }
            }
            Self::SMax => 1u128 << (bits.saturating_sub(1)),
        }
    }
}

enum RecSiteKind {
    /// Direct self-tail-call (`TailCall(self)` or `Call(self); Return`).
    DirectTail { ret_id: Option<InstId> },
    /// Binary associative+commutative accumulator (`Call(self); op(expr, call_res); Return`).
    BinaryAcc {
        op: AccOp,
        op_id: InstId,
        expr_op_idx: usize,
        ret_id: InstId,
    },
    /// Min/Max accumulator (`Call(self); icmp; select; Return`).
    MinMaxAcc {
        op: AccOp,
        cmp_id: InstId,
        sel_id: InstId,
        expr_cmp_idx: usize,
        ret_id: InstId,
    },
}

struct RecSite {
    call_id: InstId,
    kind: RecSiteKind,
}

impl FunctionPass for TailRecPass {
    fn name(&self) -> &'static str {
        "tail_rec"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        _cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if func.blocks.is_empty() || func.aux_calls.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }

        let has_self_call = func
            .aux_calls
            .iter()
            .any(|cd| cd.funclet.is_none() && cd.target == CallTarget::Direct(func.id));
        let has_tail_call_candidate = (0..func.blocks.len()).any(|bi| {
            let term_id = func.blocks[bi].last_inst;
            if term_id.is_invalid() {
                return false;
            }
            let term_inst = &func.insts[term_id.index()];
            let is_candidate_term = match term_inst.op {
                Opcode::Return => true,
                Opcode::Jump => func
                    .inst_raw_operands(term_inst)
                    .first()
                    .is_some_and(|&raw| {
                        let target = BlockId::new(raw);
                        target.is_valid()
                            && target.index() < func.blocks.len()
                            && target != BlockId::from_usize(bi)
                    }),
                _ => false,
            };
            if !is_candidate_term {
                return false;
            }
            let mut cur = func.inst_links[term_id.index()].prev;
            while cur.is_valid() && func.insts[cur.index()].op == Opcode::LifetimeEnd {
                cur = func.inst_links[cur.index()].prev;
            }
            cur.is_valid() && func.insts[cur.index()].op == Opcode::Call
        });
        if !has_self_call && !has_tail_call_candidate {
            return Ok(PreservedAnalyses::ALL);
        }

        let cfg_changed = has_self_call && convert_self_recursion_to_loop(func);
        let (marked_tail, tail_cfg_changed) = if has_tail_call_candidate {
            mark_tail_calls(func, module, analyses.func_sigs())
        } else {
            (false, false)
        };

        if cfg_changed || tail_cfg_changed {
            Ok(PreservedAnalyses::NONE)
        } else if marked_tail {
            Ok(PreservedAnalyses::CFG_ONLY)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Self-recursion & accumulator-recursion -> explicit loop conversion
// ---------------------------------------------------------------------------

fn convert_self_recursion_to_loop(func: &mut Function) -> bool {
    if func.sig.variadic
        || func.sig.calling_conv == CallingConv::Naked
        || func.sig.returns.len() > 1
        || func
            .sig
            .param_attrs
            .iter()
            .any(|a| matches!(a.kind, ParamKind::ByVal { .. }))
    {
        return false;
    }
    if function_has_eh(func) {
        return false;
    }

    let escapes = compute_escape_map(func, None);
    if escapes.iter().any(|&e| e != EscapeKind::NoEscape) {
        return false;
    }
    if has_killed_born_live_slot(func) {
        return false;
    }

    let cfg = CfgInfo::compute(func);
    let use_counts = safe_value_use_counts(func);
    let ret_ty = func.sig.returns.first().copied();

    let mut sites: Vec<RecSite> = Vec::new();
    let mut has_other_tail_call = false;

    for &bb in cfg.rpo() {
        if let Some(site) = detect_self_rec_site(func, bb, ret_ty, &use_counts) {
            sites.push(site);
            continue;
        }
        let last = func.blocks[bb.index()].last_inst;
        if last.is_valid() && func.insts[last.index()].op == Opcode::TailCall {
            has_other_tail_call = true;
        }
    }

    if sites.is_empty() {
        return false;
    }

    // All accumulator sites must agree on a single associative+commutative AccOp.
    let mut acc_op: Option<AccOp> = None;
    for site in &sites {
        let site_op = match site.kind {
            RecSiteKind::DirectTail { .. } => None,
            RecSiteKind::BinaryAcc { op, .. } | RecSiteKind::MinMaxAcc { op, .. } => Some(op),
        };
        if let Some(op) = site_op {
            match acc_op {
                None => acc_op = Some(op),
                Some(prev) if prev == op => {}
                Some(_) => return false,
            }
        }
    }

    // Cannot thread an accumulator through a non-self TailCall terminator.
    if acc_op.is_some() && has_other_tail_call {
        return false;
    }

    let entry_bb = BlockId::new(0);
    let loop_hdr = func.create_block();
    func.blocks[loop_hdr.index()].cold = func.blocks[entry_bb.index()].cold;
    func.blocks[loop_hdr.index()].region = func.blocks[entry_bb.index()].region;

    // Move branch_weights from entry_bb to loop_hdr.
    for bw in &mut func.branch_weights {
        if bw.0 == entry_bb {
            bw.0 = loop_hdr;
        }
    }

    // Move all instructions from entry_bb into loop_hdr, preserving InstId/ValueId.
    let entry_insts: Vec<InstId> = func.block_insts(entry_bb).collect();
    for iid in entry_insts {
        move_inst_to_block_end(func, iid, loop_hdr);
    }

    // Rewrite Phi predecessors in successors of loop_hdr (`entry_bb` -> `loop_hdr`).
    let hdr_last = func.blocks[loop_hdr.index()].last_inst;
    if hdr_last.is_valid() {
        let term = func.insts[hdr_last.index()];
        let mut seen = FxHashSet::default();
        for succ in func.terminator_succs(&term) {
            if seen.insert(succ) {
                rename_phi_pred(func, succ, entry_bb, loop_hdr);
            }
        }
    }

    // Populate new preheader `entry_bb`: Jump(loop_hdr), plus optional identity constant.
    let jump_iid = append_jump(func, entry_bb, loop_hdr);
    let acc_init_val = if let (Some(op), Some(ty)) = (acc_op, ret_ty) {
        let bits = ty.int_bits().unwrap_or(64);
        Some(insert_const_int_before(func, jump_iid, ty, op.identity(bits)))
    } else {
        None
    };

    // Create parameter Phis at the top of `loop_hdr` and rewrite all uses of `func.params`.
    let mut param_phis: Vec<(InstId, ValueId)> = Vec::with_capacity(func.params.len());
    for i in 0..func.params.len() {
        let p_vid = func.params[i];
        let p_ty = func.sig.params[i];
        let (phi_iid, phi_vid) = insert_empty_phi_at_top(func, loop_hdr, p_ty);
        replace_all_uses_safe(func, p_vid, phi_vid);
        param_phis.push((phi_iid, phi_vid));
    }

    // Create accumulator Phi at the top of `loop_hdr` if needed.
    let acc_phi = if acc_op.is_some() {
        let ty = ret_ty.unwrap();
        Some(insert_empty_phi_at_top(func, loop_hdr, ty))
    } else {
        None
    };

    // Rewrite each recursive site into a backedge Jump(loop_hdr).
    let mut backedges: Vec<(BlockId, Vec<ValueId>, Option<ValueId>)> =
        Vec::with_capacity(sites.len());

    for site in sites {
        let actual_bb = func.inst_links[site.call_id.index()].block;
        let call_args: Vec<ValueId> = func
            .inst_raw_operands(&func.insts[site.call_id.index()])
            .iter()
            .map(|&w| ValueId::new(w))
            .collect();

        let new_acc = match site.kind {
            RecSiteKind::DirectTail { ret_id } => {
                if let Some(rid) = ret_id {
                    unlink_inst_clean(func, rid);
                }
                unlink_inst_clean(func, site.call_id);
                acc_phi.map(|(_, vid)| vid)
            }
            RecSiteKind::BinaryAcc {
                op,
                op_id,
                expr_op_idx,
                ret_id,
            } => {
                let expr = ValueId::new(
                    func.inst_raw_operands(&func.insts[op_id.index()])[expr_op_idx],
                );
                let (_, acc_vid) = acc_phi.unwrap();
                let ty = ret_ty.unwrap();
                let updated = emit_acc_op_before(func, site.call_id, op, ty, acc_vid, expr);
                unlink_inst_clean(func, ret_id);
                unlink_inst_clean(func, op_id);
                unlink_inst_clean(func, site.call_id);
                Some(updated)
            }
            RecSiteKind::MinMaxAcc {
                op,
                cmp_id,
                sel_id,
                expr_cmp_idx,
                ret_id,
            } => {
                let expr = ValueId::new(
                    func.inst_raw_operands(&func.insts[cmp_id.index()])[expr_cmp_idx],
                );
                let (_, acc_vid) = acc_phi.unwrap();
                let ty = ret_ty.unwrap();
                let updated = emit_acc_op_before(func, site.call_id, op, ty, acc_vid, expr);
                unlink_inst_clean(func, ret_id);
                unlink_inst_clean(func, sel_id);
                unlink_inst_clean(func, cmp_id);
                unlink_inst_clean(func, site.call_id);
                Some(updated)
            }
        };

        append_jump(func, actual_bb, loop_hdr);
        backedges.push((actual_bb, call_args, new_acc));
    }

    // Rewrite every remaining base-case Return to combine with `acc_phi`.
    if let (Some(op), Some((_, acc_vid)), Some(ty)) = (acc_op, acc_phi, ret_ty) {
        let base_rets: Vec<InstId> = (0..func.blocks.len())
            .filter_map(|bi| {
                let last = func.blocks[bi].last_inst;
                if last.is_valid() && func.insts[last.index()].op == Opcode::Return {
                    Some(last)
                } else {
                    None
                }
            })
            .collect();

        for ret_id in base_rets {
            let ret_ops = func.inst_raw_operands(&func.insts[ret_id.index()]);
            if let Some(&base_raw) = ret_ops.first() {
                let base_val = ValueId::new(base_raw);
                let combined = emit_acc_op_before(func, ret_id, op, ty, acc_vid, base_val);
                let (ops_start, ops_len) = func.push_operands(&[combined.raw()]);
                func.insts[ret_id.index()].ops_start = ops_start;
                func.insts[ret_id.index()].ops_len = ops_len;
            }
        }
    }

    // Wire final incoming edges on `param_phis` and `acc_phi`.
    for (i, &(phi_iid, _)) in param_phis.iter().enumerate() {
        let mut words = Vec::with_capacity((1 + backedges.len()) * 2);
        words.push(entry_bb.raw());
        words.push(func.params[i].raw());
        for (pred_bb, args, _) in &backedges {
            words.push(pred_bb.raw());
            words.push(args[i].raw());
        }
        let (ops_start, ops_len) = func.push_operands(&words);
        func.insts[phi_iid.index()].ops_start = ops_start;
        func.insts[phi_iid.index()].ops_len = ops_len;
    }

    if let (Some((acc_phi_iid, _)), Some(init_v)) = (acc_phi, acc_init_val) {
        let mut words = Vec::with_capacity((1 + backedges.len()) * 2);
        words.push(entry_bb.raw());
        words.push(init_v.raw());
        for (pred_bb, _, next_acc) in &backedges {
            words.push(pred_bb.raw());
            words.push(next_acc.unwrap().raw());
        }
        let (ops_start, ops_len) = func.push_operands(&words);
        func.insts[acc_phi_iid.index()].ops_start = ops_start;
        func.insts[acc_phi_iid.index()].ops_len = ops_len;
    }

    func.recompute_cfg();
    true
}

fn detect_self_rec_site(
    func: &Function,
    bb: BlockId,
    ret_ty: Option<TypeId>,
    use_counts: &[u32],
) -> Option<RecSite> {
    let last = func.blocks[bb.index()].last_inst;
    if last.is_invalid() {
        return None;
    }
    let last_inst = func.insts[last.index()];

    // Already a direct self TailCall.
    if last_inst.op == Opcode::TailCall
        && is_direct_self_call(func, &last_inst)
        && func.inst_raw_operands(&last_inst).len() == func.params.len()
    {
        return Some(RecSite {
            call_id: last,
            kind: RecSiteKind::DirectTail { ret_id: None },
        });
    }

    if last_inst.op != Opcode::Return {
        return None;
    }
    let ret_ops = func.inst_raw_operands(&last_inst);
    let prev1 = func.inst_links[last.index()].prev;
    if prev1.is_invalid() {
        return None;
    }
    let inst1 = func.insts[prev1.index()];

    // Case A: Direct self-tail-call `Call(self); Return([call_res])` or void `Call(self); Return([])`.
    if inst1.op == Opcode::Call
        && is_direct_self_call(func, &inst1)
        && func.inst_raw_operands(&inst1).len() == func.params.len()
    {
        let matches_ret = match ret_ops {
            [] => inst1.result.is_invalid(),
            [r] => {
                inst1.result.is_valid()
                    && ValueId::new(*r) == inst1.result
                    && use_counts[inst1.result.index()] == 1
            }
            _ => false,
        };
        if matches_ret {
            return Some(RecSite {
                call_id: prev1,
                kind: RecSiteKind::DirectTail { ret_id: Some(last) },
            });
        }
    }

    // Accumulator recursion requires a single scalar integer return value.
    let rty = ret_ty?;
    if !rty.is_int() || ret_ops.len() != 1 {
        return None;
    }
    let ret_val = ValueId::new(ret_ops[0]);
    if inst1.result != ret_val || use_counts[ret_val.index()] != 1 {
        return None;
    }

    // Case B: Binary associative+commutative op `Call(self); Add|Mul|And|Or|Xor; Return`.
    let bin_acc = match inst1.op {
        Opcode::Add => Some(AccOp::Add),
        Opcode::Mul => Some(AccOp::Mul),
        Opcode::And => Some(AccOp::And),
        Opcode::Or => Some(AccOp::Or),
        Opcode::Xor => Some(AccOp::Xor),
        _ => None,
    };
    if let Some(op) = bin_acc {
        let prev2 = func.inst_links[prev1.index()].prev;
        if prev2.is_valid() {
            let call_inst = func.insts[prev2.index()];
            if call_inst.op == Opcode::Call
                && is_direct_self_call(func, &call_inst)
                && call_inst.result.is_valid()
                && use_counts[call_inst.result.index()] == 1
                && func.inst_raw_operands(&call_inst).len() == func.params.len()
            {
                let bin_ops = func.inst_raw_operands(&inst1);
                if bin_ops.len() == 2 {
                    let a = ValueId::new(bin_ops[0]);
                    let b = ValueId::new(bin_ops[1]);
                    let expr_op_idx = if a == call_inst.result && b != call_inst.result {
                        Some(1)
                    } else if b == call_inst.result && a != call_inst.result {
                        Some(0)
                    } else {
                        None
                    };
                    if let Some(idx) = expr_op_idx {
                        return Some(RecSite {
                            call_id: prev2,
                            kind: RecSiteKind::BinaryAcc {
                                op,
                                op_id: prev1,
                                expr_op_idx: idx,
                                ret_id: last,
                            },
                        });
                    }
                }
            }
        }
    }

    // Case C: Min/Max accumulator `Call(self); ICmp; Select; Return`.
    if inst1.op == Opcode::Select {
        let sel_ops = func.inst_raw_operands(&inst1);
        let cmp_id = func.inst_links[prev1.index()].prev;
        if sel_ops.len() == 3 && cmp_id.is_valid() {
            let cmp_inst = func.insts[cmp_id.index()];
            let call_id = func.inst_links[cmp_id.index()].prev;
            if cmp_inst.op == Opcode::ICmp
                && cmp_inst.result == ValueId::new(sel_ops[0])
                && use_counts[cmp_inst.result.index()] == 1
                && call_id.is_valid()
            {
                let call_inst = func.insts[call_id.index()];
                if call_inst.op == Opcode::Call
                    && is_direct_self_call(func, &call_inst)
                    && call_inst.result.is_valid()
                    && use_counts[call_inst.result.index()] == 2
                    && func.inst_raw_operands(&call_inst).len() == func.params.len()
                {
                    let cmp_ops = func.inst_raw_operands(&cmp_inst);
                    if cmp_ops.len() == 2
                        && let Some(pred) = ICmpPred::from_u16(cmp_inst.aux)
                    {
                        let ca = ValueId::new(cmp_ops[0]);
                        let cb = ValueId::new(cmp_ops[1]);
                        let tv = ValueId::new(sel_ops[1]);
                        let fv = ValueId::new(sel_ops[2]);
                        let acc_op = if tv == ca && fv == cb {
                            match pred {
                                ICmpPred::Slt | ICmpPred::Sle => Some(AccOp::SMin),
                                ICmpPred::Sgt | ICmpPred::Sge => Some(AccOp::SMax),
                                ICmpPred::Ult | ICmpPred::Ule => Some(AccOp::UMin),
                                ICmpPred::Ugt | ICmpPred::Uge => Some(AccOp::UMax),
                                _ => None,
                            }
                        } else if tv == cb && fv == ca {
                            match pred {
                                ICmpPred::Slt | ICmpPred::Sle => Some(AccOp::SMax),
                                ICmpPred::Sgt | ICmpPred::Sge => Some(AccOp::SMin),
                                ICmpPred::Ult | ICmpPred::Ule => Some(AccOp::UMax),
                                ICmpPred::Ugt | ICmpPred::Uge => Some(AccOp::UMin),
                                _ => None,
                            }
                        } else {
                            None
                        };

                        let expr_cmp_idx = if ca == call_inst.result && cb != call_inst.result {
                            Some(1)
                        } else if cb == call_inst.result && ca != call_inst.result {
                            Some(0)
                        } else {
                            None
                        };

                        if let (Some(op), Some(idx)) = (acc_op, expr_cmp_idx) {
                            return Some(RecSite {
                                call_id,
                                kind: RecSiteKind::MinMaxAcc {
                                    op,
                                    cmp_id,
                                    sel_id: prev1,
                                    expr_cmp_idx: idx,
                                    ret_id: last,
                                },
                            });
                        }
                    }
                }
            }
        }
    }

    None
}

fn is_direct_self_call(func: &Function, inst: &Inst) -> bool {
    func.aux_calls
        .get(inst.aux as usize)
        .is_some_and(|cd| cd.funclet.is_none() && cd.target == CallTarget::Direct(func.id))
}

/// Emits `op(a, b)` immediately before `before`, dropping `nsw`/`nuw` wrap flags.
fn emit_acc_op_before(
    func: &mut Function,
    before: InstId,
    op: AccOp,
    ty: TypeId,
    a: ValueId,
    b: ValueId,
) -> ValueId {
    match op {
        AccOp::Add | AccOp::Mul | AccOp::And | AccOp::Or | AccOp::Xor => {
            let opcode = match op {
                AccOp::Add => Opcode::Add,
                AccOp::Mul => Opcode::Mul,
                AccOp::And => Opcode::And,
                AccOp::Or => Opcode::Or,
                AccOp::Xor => Opcode::Xor,
                _ => unreachable!(),
            };
            let (ops_start, ops_len) = func.push_operands(&[a.raw(), b.raw()]);
            let next_iid = func.insts.len() as u32;
            let vid = func.alloc_value(next_iid, ty, ValueFlags::NONE);
            func.insert_inst_before(
                before,
                Inst {
                    op: opcode,
                    flags: InstFlags::NONE,
                    result: vid,
                    ops_start,
                    ops_len,
                    aux: 0,
                },
            );
            vid
        }
        AccOp::SMin | AccOp::SMax | AccOp::UMin | AccOp::UMax => {
            let pred = match op {
                AccOp::SMin => ICmpPred::Slt,
                AccOp::SMax => ICmpPred::Sgt,
                AccOp::UMin => ICmpPred::Ult,
                AccOp::UMax => ICmpPred::Ugt,
                _ => unreachable!(),
            };
            let (cmp_start, cmp_len) = func.push_operands(&[a.raw(), b.raw()]);
            let cmp_iid = func.insts.len() as u32;
            let cmp_vid = func.alloc_value(cmp_iid, TypeId::I1, ValueFlags::NONE);
            func.insert_inst_before(
                before,
                Inst {
                    op: Opcode::ICmp,
                    flags: InstFlags::NONE,
                    result: cmp_vid,
                    ops_start: cmp_start,
                    ops_len: cmp_len,
                    aux: pred as u16,
                },
            );

            let (sel_start, sel_len) = func.push_operands(&[cmp_vid.raw(), a.raw(), b.raw()]);
            let sel_iid = func.insts.len() as u32;
            let sel_vid = func.alloc_value(sel_iid, ty, ValueFlags::NONE);
            func.insert_inst_before(
                before,
                Inst {
                    op: Opcode::Select,
                    flags: InstFlags::NONE,
                    result: sel_vid,
                    ops_start: sel_start,
                    ops_len: sel_len,
                    aux: 0,
                },
            );
            sel_vid
        }
    }
}

// ---------------------------------------------------------------------------
// 2. General eligible tail-call marking (`Call` + `Return` -> `TailCall`)
// ---------------------------------------------------------------------------

fn mark_tail_calls(
    func: &mut Function,
    module: Option<&Module>,
    func_sigs: Option<&FxHashMap<FuncId, Signature>>,
) -> (bool, bool) {
    if func.sig.calling_conv == CallingConv::Naked || func.sig.variadic {
        return (false, false);
    }

    struct TailCand {
        bi: usize,
        call_id: InstId,
        term_id: InstId,
        merge_bb: Option<BlockId>,
        merge_ret_inst: Option<Inst>,
        trailing_lifetime_ends: Vec<InstId>,
    }

    let caller_sret_idx = func
        .sig
        .param_attrs
        .iter()
        .position(|a| a.kind == ParamKind::SRet);
    let mut candidates: Vec<TailCand> = Vec::new();

    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if is_in_eh_region(func, func.blocks[bi].region) {
            continue;
        }
        let term_id = func.blocks[bi].last_inst;
        if term_id.is_invalid() {
            continue;
        }
        let term_inst = func.insts[term_id.index()];
        let (merge_bb, merge_ret_inst) = match term_inst.op {
            Opcode::Return => (None, None),
            Opcode::Jump => {
                let Some(&raw_target) = func.inst_raw_operands(&term_inst).first() else {
                    continue;
                };
                let target = BlockId::new(raw_target);
                if target.is_invalid()
                    || target == bb
                    || target.index() >= func.blocks.len()
                    || is_in_eh_region(func, func.blocks[target.index()].region)
                {
                    continue;
                }
                // `merge_bb` must contain ONLY leading `Phi`s, optional `LifetimeEnd`s,
                // and a terminating `Return` (which also rejects any EH pad block).
                let mut seen_non_phi = false;
                let mut found_ret: Option<Inst> = None;
                let mut merge_ok = true;
                for m_iid in func.block_insts(target) {
                    if found_ret.is_some() {
                        merge_ok = false;
                        break;
                    }
                    let m_inst = func.insts[m_iid.index()];
                    match m_inst.op {
                        Opcode::Phi => {
                            if seen_non_phi {
                                merge_ok = false;
                                break;
                            }
                        }
                        Opcode::LifetimeEnd => {
                            seen_non_phi = true;
                        }
                        Opcode::Return => {
                            seen_non_phi = true;
                            found_ret = Some(m_inst);
                        }
                        _ => {
                            merge_ok = false;
                            break;
                        }
                    }
                }
                let Some(m_ret) = (merge_ok.then_some(found_ret)).flatten() else {
                    continue;
                };
                (Some(target), Some(m_ret))
            }
            _ => continue,
        };
        // Walk backward past trailing `LifetimeEnd` instructions: caller stack slots are
        // torn down before branching to the callee, and `TailCall` is a terminator so any
        // skipped `LifetimeEnd`s are unlinked when converting.
        let mut cur = func.inst_links[term_id.index()].prev;
        let mut trailing_lifetime_ends: Vec<InstId> = Vec::new();
        while cur.is_valid() && func.insts[cur.index()].op == Opcode::LifetimeEnd {
            trailing_lifetime_ends.push(cur);
            cur = func.inst_links[cur.index()].prev;
        }
        let call_id = cur;
        if call_id.is_invalid() {
            continue;
        }
        let call_inst = func.insts[call_id.index()];
        if call_inst.op != Opcode::Call {
            continue;
        }

        let Some(cd) = func.aux_calls.get(call_inst.aux as usize) else {
            continue;
        };
        if cd.funclet.is_some() {
            continue;
        }
        let CallTarget::Direct(callee_id) = cd.target else {
            continue;
        };

        // Check calling convention, return signature, and ABI attributes compatibility.
        let callee_sig = if callee_id == func.id {
            Some(&func.sig)
        } else if let Some(sigs) = func_sigs {
            sigs.get(&callee_id)
                .or_else(|| module.and_then(|m| m.extern_func(callee_id)).map(|ef| &ef.sig))
        } else {
            module.and_then(|m| m.func_signature(callee_id))
        };
        let Some(csig) = callee_sig else {
            continue;
        };
        if csig.calling_conv != func.sig.calling_conv
            || csig.calling_conv == CallingConv::Naked
            || csig.variadic
            || csig.returns != func.sig.returns
            || csig.ret_attrs != func.sig.ret_attrs
            || csig
                .param_attrs
                .iter()
                .any(|a| matches!(a.kind, ParamKind::ByVal { .. }))
        {
            continue;
        }
        // On x86_64 SysV64/Win64, an `sret` caller must return its `sret` pointer in RAX.
        // Only allow a tail call if the callee also takes `ParamKind::SRet` and receives the
        // caller's exact `sret` parameter value.
        if let Some(caller_sret_idx) = caller_sret_idx {
            let Some(callee_sret_idx) = csig
                .param_attrs
                .iter()
                .position(|a| a.kind == ParamKind::SRet)
            else {
                continue;
            };
            if func.inst_raw_operands(&call_inst).get(callee_sret_idx).copied()
                != func.params.get(caller_sret_idx).map(|v| v.raw())
            {
                continue;
            }
        }

        candidates.push(TailCand {
            bi,
            call_id,
            term_id,
            merge_bb,
            merge_ret_inst,
            trailing_lifetime_ends,
        });
    }

    if candidates.is_empty() {
        return (false, false);
    }

    let eh_pad_blocks: FxHashSet<BlockId> = if function_has_eh(func) {
        (0..func.blocks.len())
            .filter_map(|bi| {
                let bb = BlockId::from_usize(bi);
                func.block_insts(bb)
                    .any(|iid| func.insts[iid.index()].op.is_eh_pad())
                    .then_some(bb)
            })
            .collect()
    } else {
        FxHashSet::default()
    };

    let escapes = compute_escape_map(func, None);
    let any_escape = escapes.iter().any(|&e| e != EscapeKind::NoEscape);
    let escaping_blocks: FxHashSet<BlockId> = if any_escape {
        collect_slot_escaping_blocks(func, &escapes)
    } else {
        FxHashSet::default()
    };
    let mut cfg_cache: Option<CfgInfo> = None;

    let use_counts = safe_value_use_counts(func);
    let mut changed = false;
    let mut cfg_changed = false;

    for cand in candidates {
        let bb = BlockId::from_usize(cand.bi);
        let call_id = cand.call_id;
        let term_id = cand.term_id;
        let merge_bb = cand.merge_bb;
        let merge_ret_inst = cand.merge_ret_inst;
        let call_inst = func.insts[call_id.index()];
        if call_inst.op != Opcode::Call {
            continue;
        }
        let term_inst = func.insts[term_id.index()];

        // Soundness: reject tail calls inside/reachable from EH pad blocks (even when
        // lacking an enclosing `RegionKind::EhScope`), while allowing non-EH `Call; Return`
        // sites in functions that merely contain unrelated cold `Invoke` landing pads.
        if !eh_pad_blocks.is_empty() {
            let cfg = cfg_cache.get_or_insert_with(|| CfgInfo::compute(func));
            if any_block_reaches(cfg, &eh_pad_blocks, bb) {
                continue;
            }
        }

        // Soundness: if any local stack slot escapes anywhere in the function, only allow
        // `TailCall` at `bi` when NO block containing an escaping use of any escaping slot
        // can reach `bi` (e.g., cold panic/error blocks that never flow to `bi`).
        if !escaping_blocks.is_empty() {
            let cfg = cfg_cache.get_or_insert_with(|| CfgInfo::compute(func));
            if any_block_reaches(cfg, &escaping_blocks, bb) {
                continue;
            }
        }

        // Verify Return returns the exact Call result (directly, via a merge-block Phi, or void).
        let ret_inst = merge_ret_inst.unwrap_or(term_inst);
        let (ret_op_len, ret_val_opt) = {
            let ret_ops = func.inst_raw_operands(&ret_inst);
            (ret_ops.len(), ret_ops.first().copied().map(ValueId::new))
        };
        let exact_match = if ret_op_len == 0 {
            func.sig.returns.is_empty()
                && (call_inst.result.is_invalid() || use_counts[call_inst.result.index()] == 0)
        } else if ret_op_len == 1 {
            let ret_val = ret_val_opt.unwrap();
            if !call_inst.result.is_valid() || use_counts[call_inst.result.index()] != 1 {
                false
            } else if let Some(m_bb) = merge_bb {
                if ret_val == call_inst.result {
                    let cfg = cfg_cache.get_or_insert_with(|| CfgInfo::compute(func));
                    cfg.preds(m_bb) == [bb]
                } else {
                    let mut found_ret_phi_edge = false;
                    let mut phi_uses_of_call_res = 0usize;
                    for m_iid in func.block_insts(m_bb) {
                        let p_inst = func.insts[m_iid.index()];
                        if p_inst.op != Opcode::Phi {
                            break;
                        }
                        func.for_each_phi_incoming(&p_inst, |pred, val| {
                            if val == call_inst.result {
                                phi_uses_of_call_res += 1;
                                if p_inst.result == ret_val && pred == bb {
                                    found_ret_phi_edge = true;
                                }
                            }
                        });
                    }
                    found_ret_phi_edge && phi_uses_of_call_res == 1
                }
            } else {
                ret_val == call_inst.result
            }
        } else {
            false
        };
        if !exact_match {
            continue;
        }

        // Convert `Call` (+ trailing `LifetimeEnd`s) + `Return`/`Jump(merge_bb)` into `TailCall`.
        let old_res = call_inst.result;
        if old_res.is_valid() {
            func.value_ranges.retain(|&(v, _)| v != old_res);
        }
        for lt_id in cand.trailing_lifetime_ends {
            unlink_inst_clean(func, lt_id);
        }
        unlink_inst_clean(func, term_id);
        if let Some(m_bb) = merge_bb {
            remove_phi_incoming(func, m_bb, bb);
            // If `m_bb` returned `old_res` directly without a `Phi`, its sole predecessor `bb`
            // is now disconnected; rewrite its `Return(old_res)` to `Unreachable` so zero
            // dangling references to `old_res` remain before CFG cleanup (e.g. for `InlinePass`).
            if old_res.is_valid() && ret_op_len == 1 && ret_val_opt == Some(old_res) {
                let m_ret_id = func.blocks[m_bb.index()].last_inst;
                if m_ret_id.is_valid() && func.insts[m_ret_id.index()].op == Opcode::Return {
                    let rslot = &mut func.insts[m_ret_id.index()];
                    rslot.op = Opcode::Unreachable;
                    rslot.flags = InstFlags::NONE;
                    rslot.result = ValueId::INVALID;
                    rslot.ops_start = 0;
                    rslot.ops_len = 0;
                    rslot.aux = 0;
                }
            }
            cfg_cache = None;
            cfg_changed = true;
        }
        let slot = &mut func.insts[call_id.index()];
        slot.op = Opcode::TailCall;
        slot.result = ValueId::INVALID;
        changed = true;
    }

    if cfg_changed {
        func.recompute_cfg();
    }
    (changed, cfg_changed)
}

/// Collects every block that executes an instruction capable of escaping the address of a
/// local stack slot marked non-`NoEscape` in `escapes`.
fn collect_slot_escaping_blocks(func: &Function, escapes: &[EscapeKind]) -> FxHashSet<BlockId> {
    let mut derived: FxHashSet<ValueId> = FxHashSet::default();
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::AddrOfSlot
                && inst.result.is_valid()
                && let Some(&raw) = func.inst_raw_operands(&inst).first()
                && escapes
                    .get(raw as usize)
                    .is_some_and(|&e| e != EscapeKind::NoEscape)
            {
                derived.insert(inst.result);
            }
        }
    }
    if derived.is_empty() {
        return FxHashSet::default();
    }

    // Fixed-point propagate derived pointer values through pointer-forwarding ops.
    let mut changed = true;
    while changed {
        changed = false;
        for bi in 0..func.blocks.len() {
            for iid in func.block_insts(BlockId::from_usize(bi)) {
                let inst = func.insts[iid.index()];
                if !inst.result.is_valid() || derived.contains(&inst.result) {
                    continue;
                }
                let ops = func.inst_raw_operands(&inst);
                let forwards = match inst.op {
                    Opcode::PtrOffset | Opcode::Bitcast => {
                        ops.first().is_some_and(|&w| derived.contains(&ValueId::new(w)))
                    }
                    Opcode::Select => {
                        ops.len() >= 3
                            && (derived.contains(&ValueId::new(ops[1]))
                                || derived.contains(&ValueId::new(ops[2])))
                    }
                    Opcode::Phi => {
                        ops.as_chunks::<2>()
                            .0
                            .iter()
                            .any(|pair| derived.contains(&ValueId::new(pair[1])))
                    }
                    _ => false,
                };
                if forwards {
                    derived.insert(inst.result);
                    changed = true;
                }
            }
        }
    }

    let mut escaping_blocks: FxHashSet<BlockId> = FxHashSet::default();
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
                Opcode::AddrOfSlot
                | Opcode::PtrOffset
                | Opcode::Bitcast
                | Opcode::Select
                | Opcode::Phi
                | Opcode::LifetimeStart
                | Opcode::LifetimeEnd
                | Opcode::ICmp
                | Opcode::Load
                | Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset => {}
                Opcode::Store => {
                    // Storing a derived slot pointer as the *value* escapes it;
                    // storing into the slot pointer as the *address* does not.
                    if ops.len() >= 2 && derived.contains(&ValueId::new(ops[1])) {
                        escaping_blocks.insert(bb);
                    }
                }
                _ => {
                    if inst_uses_any(func, &inst, &derived) {
                        escaping_blocks.insert(bb);
                    }
                }
            }
        }
    }
    escaping_blocks
}

fn inst_uses_any(func: &Function, inst: &Inst, set: &FxHashSet<ValueId>) -> bool {
    let mut found = false;
    for_each_inst_value_use(func, inst, |v| {
        if !found && set.contains(&v) {
            found = true;
        }
    });
    found
}

/// Returns `true` iff any block in `sources` can reach `target` in `cfg` (including `target` itself).
fn any_block_reaches(cfg: &CfgInfo, sources: &FxHashSet<BlockId>, target: BlockId) -> bool {
    if sources.contains(&target) {
        return true;
    }
    let mut visited: FxHashSet<BlockId> = FxHashSet::default();
    let mut worklist: Vec<BlockId> = vec![target];
    visited.insert(target);
    while let Some(bb) = worklist.pop() {
        for &pred in cfg.preds(bb) {
            if sources.contains(&pred) {
                return true;
            }
            if visited.insert(pred) {
                worklist.push(pred);
            }
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn function_has_eh(func: &Function) -> bool {
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let op = func.insts[iid.index()].op;
            if op.is_eh_pad()
                || matches!(
                    op,
                    Opcode::Invoke | Opcode::Resume | Opcode::CatchRet | Opcode::CleanupRet
                )
            {
                return true;
            }
        }
    }
    false
}

/// Returns `true` if any stack slot has a `LifetimeEnd` without a matching `LifetimeStart`.
///
/// Such slots are born live on frame entry and killed by `LifetimeEnd`; rewriting
/// self-recursion into a single-frame loop would re-enter the body with the slot dead.
fn has_killed_born_live_slot(func: &Function) -> bool {
    let num_slots = func.slots.len();
    if num_slots == 0 {
        return false;
    }
    let mut has_start = vec![false; num_slots];
    let mut has_end = vec![false; num_slots];
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            match inst.op {
                Opcode::LifetimeStart => {
                    if let Some(&raw) = func.inst_raw_operands(&inst).first() {
                        let idx = raw as usize;
                        if idx < num_slots {
                            has_start[idx] = true;
                        }
                    }
                }
                Opcode::LifetimeEnd => {
                    if let Some(&raw) = func.inst_raw_operands(&inst).first() {
                        let idx = raw as usize;
                        if idx < num_slots {
                            has_end[idx] = true;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    has_end
        .into_iter()
        .zip(has_start)
        .any(|(end, start)| end && !start)
}

fn is_in_eh_region(func: &Function, mut region: wz_ir::RegionId) -> bool {
    for _ in 0..64 {
        if region.is_invalid() {
            return false;
        }
        let Some(reg) = func.regions.get(region.index()) else {
            return false;
        };
        if matches!(reg.kind, RegionKind::EhScope { .. }) {
            return true;
        }
        if reg.parent == region {
            return false;
        }
        region = reg.parent;
    }
    false
}

fn append_jump(func: &mut Function, bb: BlockId, target: BlockId) -> InstId {
    let (ops_start, ops_len) = func.push_operands(&[target.raw()]);
    func.append_inst(
        bb,
        Inst {
            op: Opcode::Jump,
            flags: InstFlags::NONE,
            result: ValueId::INVALID,
            ops_start,
            ops_len,
            aux: 0,
        },
    )
}

fn insert_empty_phi_at_top(func: &mut Function, bb: BlockId, ty: TypeId) -> (InstId, ValueId) {
    let next_iid = func.insts.len() as u32;
    let vid = func.alloc_value(next_iid, ty, ValueFlags::NONE);
    let phi = Inst {
        op: Opcode::Phi,
        flags: InstFlags::NONE,
        result: vid,
        ops_start: 0,
        ops_len: 0,
        aux: 0,
    };
    let first = func.blocks[bb.index()].first_inst;
    let iid = if first.is_valid() {
        func.insert_inst_before(first, phi)
    } else {
        func.append_inst(bb, phi)
    };
    (iid, vid)
}

fn move_inst_to_block_end(func: &mut Function, iid: InstId, dst_bb: BlockId) {
    func.unlink_inst(iid);
    let prev = func.blocks[dst_bb.index()].last_inst;
    func.inst_links[iid.index()] = InstLink {
        prev,
        next: InstId::INVALID,
        block: dst_bb,
    };
    if prev.is_valid() {
        func.inst_links[prev.index()].next = iid;
    } else {
        func.blocks[dst_bb.index()].first_inst = iid;
    }
    func.blocks[dst_bb.index()].last_inst = iid;
}

fn operand_pool_range(func: &Function, inst: &Inst) -> (usize, usize) {
    if inst.ops_len == 0 {
        return (0, 0);
    }
    let start = inst.ops_start as usize;
    if inst.ops_len == u16::MAX {
        let count = func.operand_pool.get(start).copied().unwrap_or(0) as usize;
        (start + 1, count)
    } else {
        (start, inst.ops_len as usize)
    }
}

fn safe_value_use_counts(func: &Function) -> Vec<u32> {
    let mut counts = vec![0u32; func.values.len()];
    let mut bump = |v: ValueId| {
        if v.is_valid() && v.index() < counts.len() {
            counts[v.index()] = counts[v.index()].saturating_add(1);
        }
    };
    for bi in 0..func.blocks.len() {
        for iid in func.block_insts(BlockId::from_usize(bi)) {
            let inst = func.insts[iid.index()];
            let ops = func.inst_raw_operands(&inst);
            match inst.op {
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
                | Opcode::Jump
                | Opcode::Unreachable
                | Opcode::Trap
                | Opcode::LandingPad => {}
                Opcode::Phi => {
                    func.for_each_phi_incoming(&inst, |_, v| bump(v));
                }
                Opcode::Branch
                | Opcode::Switch
                | Opcode::CatchRet
                | Opcode::CleanupRet
                | Opcode::Load
                | Opcode::AtomicLoad => {
                    if let Some(&v) = ops.first() {
                        bump(ValueId::new(v));
                    }
                }
                Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
                    for &w in ops.iter().take(2) {
                        bump(ValueId::new(w));
                    }
                }
                Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicCmpXchg
                | Opcode::VecMaskedLoad
                | Opcode::VecMaskedStore => {
                    for &w in ops.iter().take(3) {
                        bump(ValueId::new(w));
                    }
                }
                Opcode::Invoke => {
                    for &w in ops.iter().skip(2) {
                        bump(ValueId::new(w));
                    }
                    if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                        && let Some(tok) = cd.funclet
                    {
                        bump(tok);
                    }
                }
                Opcode::Call | Opcode::TailCall | Opcode::IndirectCall => {
                    for &w in ops {
                        bump(ValueId::new(w));
                    }
                    if let Some(cd) = func.aux_calls.get(inst.aux as usize)
                        && let Some(tok) = cd.funclet
                    {
                        bump(tok);
                    }
                }
                Opcode::CatchSwitch => {
                    if let Some(EhAux::CatchSwitch {
                        parent_pad: Some(p),
                        ..
                    }) = func.aux_eh.get(inst.aux as usize)
                    {
                        bump(*p);
                    }
                }
                Opcode::InlineAsm => {
                    if let Some(asm) = func.aux_asm.get(inst.aux as usize) {
                        for op in &asm.operands {
                            match *op {
                                AsmOperandKind::In { value, .. }
                                | AsmOperandKind::InOut {
                                    in_value: value, ..
                                }
                                | AsmOperandKind::InLateOut {
                                    in_value: value, ..
                                } => bump(value),
                                _ => {}
                            }
                        }
                    }
                }
                _ => {
                    for &w in ops {
                        bump(ValueId::new(w));
                    }
                }
            }
        }
    }
    counts
}

fn replace_all_uses_safe(func: &mut Function, old: ValueId, new_val: ValueId) {
    if old == new_val {
        return;
    }
    let old_raw = old.raw();
    let new_raw = new_val.raw();
    let live_insts: Vec<InstId> = (0..func.blocks.len())
        .flat_map(|bi| func.block_insts(BlockId::from_usize(bi)).collect::<Vec<_>>())
        .collect();

    for iid in live_insts {
        let inst = func.insts[iid.index()];
        let (start, len) = operand_pool_range(func, &inst);

        let rewrite = |pool: &mut [u32], idx: usize| {
            if pool[idx] == old_raw {
                pool[idx] = new_raw;
            }
        };

        match inst.op {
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
            | Opcode::Jump
            | Opcode::Unreachable
            | Opcode::Trap
            | Opcode::LandingPad => {}
            Opcode::Phi => {
                let mut i = 1;
                while i < len {
                    rewrite(&mut func.operand_pool, start + i);
                    i += 2;
                }
            }
            Opcode::Branch
            | Opcode::Switch
            | Opcode::CatchRet
            | Opcode::CleanupRet
            | Opcode::Load
            | Opcode::AtomicLoad => {
                if len >= 1 {
                    rewrite(&mut func.operand_pool, start);
                }
            }
            Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw => {
                for i in 0..len.min(2) {
                    rewrite(&mut func.operand_pool, start + i);
                }
            }
            Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::AtomicCmpXchg
            | Opcode::VecMaskedLoad
            | Opcode::VecMaskedStore => {
                for i in 0..len.min(3) {
                    rewrite(&mut func.operand_pool, start + i);
                }
            }
            Opcode::Invoke => {
                for i in 2..len {
                    rewrite(&mut func.operand_pool, start + i);
                }
                if let Some(cd) = func.aux_calls.get_mut(inst.aux as usize)
                    && cd.funclet == Some(old)
                {
                    cd.funclet = Some(new_val);
                }
            }
            Opcode::Call | Opcode::TailCall | Opcode::IndirectCall => {
                for i in 0..len {
                    rewrite(&mut func.operand_pool, start + i);
                }
                if let Some(cd) = func.aux_calls.get_mut(inst.aux as usize)
                    && cd.funclet == Some(old)
                {
                    cd.funclet = Some(new_val);
                }
            }
            Opcode::CatchSwitch => {
                if let Some(EhAux::CatchSwitch { parent_pad, .. }) =
                    func.aux_eh.get_mut(inst.aux as usize)
                    && *parent_pad == Some(old)
                {
                    *parent_pad = Some(new_val);
                }
            }
            Opcode::InlineAsm => {
                if let Some(asm) = func.aux_asm.get_mut(inst.aux as usize) {
                    for op in &mut asm.operands {
                        match op {
                            AsmOperandKind::In { value, .. }
                            | AsmOperandKind::InOut {
                                in_value: value, ..
                            }
                            | AsmOperandKind::InLateOut {
                                in_value: value, ..
                            } if *value == old => {
                                *value = new_val;
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => {
                for i in 0..len {
                    rewrite(&mut func.operand_pool, start + i);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        ICmpPred, InstFlags, InterpConfig, InterpValue, ModuleBuilder, TargetSpec, TypeId,
        verify_module,
    };
    use wz_target::OptLevel;

    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};

    #[test]
    fn tail_rec_converts_factorial_accumulator_recursion_to_loop_dropping_nsw() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fact = mb.declare_function(
            "fact",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fact);
            let n = fb.param(0);
            let b0 = fb.create_block();
            let base = fb.create_block();
            let rec = fb.create_block();

            fb.switch_to_block(b0);
            let one = fb.const_int(TypeId::I64, 1);
            let cond = fb.icmp(ICmpPred::Sle, n, one);
            fb.branch(cond, base, rec);

            fb.switch_to_block(base);
            fb.ret(&[one]);

            fb.switch_to_block(rec);
            let nm1 = fb.binop(Opcode::Sub, InstFlags::NSW, n, one);
            let sub_res = fb.call(fact, &[nm1], TypeId::I64, None, None).unwrap();
            let prod = fb.binop(Opcode::Mul, InstFlags::NSW, n, sub_res);
            fb.ret(&[prod]);
            fb.finish();
        }
        let module = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        for n in [0i64, 1, 5, 10] {
            let after = diff_check_pass(
                &module,
                &TailRecPass,
                fact,
                &[InterpValue::i64(n)],
                cfg.clone(),
                InterpConfig::default(),
            )
            .unwrap();
            let f_after = after.defined_func(fact).unwrap();
            let calls: usize = (0..f_after.blocks.len())
                .flat_map(|bi| f_after.block_insts(BlockId::from_usize(bi)))
                .filter(|&iid| {
                    matches!(
                        f_after.insts[iid.index()].op,
                        Opcode::Call | Opcode::TailCall
                    )
                })
                .count();
            assert_eq!(calls, 0, "recursive call should become a loop");
            // Verify NSW flag was dropped on reassociated Mul ops!
            for bi in 0..f_after.blocks.len() {
                for iid in f_after.block_insts(BlockId::from_usize(bi)) {
                    let inst = f_after.insts[iid.index()];
                    if inst.op == Opcode::Mul {
                        assert_eq!(inst.flags, InstFlags::NONE);
                    }
                }
            }
        }
    }

    #[test]
    fn tail_rec_marks_non_escaping_tail_call_and_rejects_escaping_slot() {
        let target = TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let callee = mb.declare_function(
            "callee",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(callee);
            let p = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let v = fb.load(p, TypeId::I64, 8);
            fb.ret(&[v]);
            fb.finish();
        }

        // Eligible tail call: forwards incoming pointer parameter, no local slot escapes.
        let good = mb.declare_function(
            "good_tail",
            vec![TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(good);
            let p = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let r = fb.call(callee, &[p], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        // Ineligible tail call: passes local stack-slot address to callee!
        let bad = mb.declare_function(
            "bad_tail",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(bad);
            let x = fb.param(0);
            let slot = fb.create_slot(8, 8);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let p = fb.addr_of_slot(slot);
            fb.store(p, x, 8);
            let r = fb.call(callee, &[p], TypeId::I64, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }

        let before = mb.finish();
        verify_module(&before).unwrap();

        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        for fid in [good, bad] {
            let mut fcache = FunctionAnalysisCache::new();
            let snapshot = after.clone();
            let func = after.defined_func_mut(fid).unwrap();
            TailRecPass
                .run(func, Some(&snapshot), &cfg, &mut fcache)
                .unwrap();
        }
        verify_module(&after).unwrap();

        diff_check_module(
            &before,
            &after,
            bad,
            &[InterpValue::i64(99)],
            InterpConfig::default(),
        )
        .unwrap();

        let good_fn = after.defined_func(good).unwrap();
        let good_last = good_fn.insts[good_fn.blocks[0].last_inst.index()].op;
        assert_eq!(good_last, Opcode::TailCall);

        let bad_fn = after.defined_func(bad).unwrap();
        let bad_last = bad_fn.insts[bad_fn.blocks[0].last_inst.index()].op;
        assert_eq!(bad_last, Opcode::Return, "escaping stack slot must block TailCall");
    }

    #[test]
    fn marks_tail_call_when_slot_only_escapes_in_unreachable_cold_panic_block() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let panic_fn = mb.declare_extern(
            "cold_panic",
            Signature::new(vec![TypeId::PTR], vec![], CallingConv::Rust),
        );
        let fast_callee = mb.declare_function(
            "fast_callee",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(fast_callee);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c1 = fb.const_int(TypeId::I64, 1);
            let r = fb.binop(Opcode::Add, InstFlags::NONE, x, c1);
            fb.ret(&[r]);
            fb.finish();
        }

        // Entry hoists AddrOfSlot(panic_slot), branches:
        // - cold block escapes &panic_slot to `cold_panic` and traps
        // - hot block tail-calls `fast_callee(x)`
        let caller = mb.declare_function(
            "caller_with_cold_panic_slot",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let x = fb.param(0);
            let panic_slot = fb.create_slot(8, 8);
            let b_entry = fb.create_block();
            let b_cold = fb.create_block();
            let b_hot = fb.create_block();

            fb.switch_to_block(b_entry);
            let p = fb.addr_of_slot(panic_slot);
            let zero = fb.const_int(TypeId::I64, 0);
            let is_neg = fb.icmp(ICmpPred::Slt, x, zero);
            fb.branch(is_neg, b_cold, b_hot);

            fb.switch_to_block(b_cold);
            fb.store(p, x, 8);
            fb.call(panic_fn, &[p], TypeId::VOID, None, None);
            fb.unreachable();

            fb.switch_to_block(b_hot);
            let res = fb.call(fast_callee, &[x], TypeId::I64, None, None).unwrap();
            fb.ret(&[res]);
            fb.finish();
        }

        let before = mb.finish();
        verify_module(&before).unwrap();

        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        {
            let mut fcache = FunctionAnalysisCache::new();
            let snapshot = after.clone();
            let func = after.defined_func_mut(caller).unwrap();
            TailRecPass
                .run(func, Some(&snapshot), &cfg, &mut fcache)
                .unwrap();
        }
        verify_module(&after).unwrap();

        diff_check_module(
            &before,
            &after,
            caller,
            &[InterpValue::i64(41)],
            InterpConfig::default(),
        )
        .unwrap();

        let caller_fn = after.defined_func(caller).unwrap();
        let hot_last = caller_fn.insts[caller_fn.blocks[2].last_inst.index()].op;
        assert_eq!(
            hot_last,
            Opcode::TailCall,
            "hot tail call must be marked when slot only escapes in cold panic block"
        );
    }

    #[test]
    fn marks_tail_call_past_trailing_lifetime_ends() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let callee = mb.declare_function(
            "callee",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(callee);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c2 = fb.const_int(TypeId::I64, 2);
            let r = fb.add(x, c2);
            fb.ret(&[r]);
            fb.finish();
        }
        let caller = mb.declare_function(
            "caller_with_lifetime_end",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let x = fb.param(0);
            let s0 = fb.create_slot(8, 8);
            let s1 = fb.create_slot(8, 8);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            fb.lifetime_start(s0);
            fb.lifetime_start(s1);
            let r = fb.call(callee, &[x], TypeId::I64, None, None).unwrap();
            fb.lifetime_end(s0);
            fb.lifetime_end(s1);
            fb.ret(&[r]);
            fb.finish();
        }
        let before = mb.finish();
        verify_module(&before).unwrap();

        let mut after = before.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let snap = after.clone();
        let mut fcache = FunctionAnalysisCache::new();
        TailRecPass
            .run(after.defined_func_mut(caller).unwrap(), Some(&snap), &cfg, &mut fcache)
            .unwrap();
        verify_module(&after).unwrap();

        diff_check_module(
            &before,
            &after,
            caller,
            &[InterpValue::i64(40)],
            InterpConfig::default(),
        )
        .unwrap();

        let f = after.defined_func(caller).unwrap();
        assert_eq!(f.insts[f.blocks[0].last_inst.index()].op, Opcode::TailCall);
        assert!(
            !f.block_insts(BlockId::new(0))
                .any(|iid| f.insts[iid.index()].op == Opcode::LifetimeEnd),
            "trailing LifetimeEnd instructions must be removed when converting to TailCall"
        );
    }

    #[test]
    fn marks_non_eh_tail_call_in_function_with_unrelated_invoke_and_rejects_reaching_escape() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern(
            "__gxx_personality_v0",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let may_throw = mb.declare_extern(
            "may_throw",
            Signature::new(vec![], vec![], CallingConv::Rust),
        );
        let cleanup_fn = mb.declare_extern(
            "cleanup_fn",
            Signature::new(vec![], vec![], CallingConv::Rust),
        );
        let callee = mb.declare_function(
            "callee_void_sret",
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(callee);
            let out = fb.param(0);
            let x = fb.param(1);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            fb.store(out, x, 8);
            fb.ret(&[]);
            fb.finish();
        }

        let make_caller = |mb: &mut ModuleBuilder, name: &str, escape_before_tail: bool| {
            let mut meta = wz_ir::FunctionMeta::new(target.features);
            meta.personality = Some(pers);
            let fid = mb.declare_function_with_meta(
                name,
                Signature::new(vec![TypeId::PTR, TypeId::I64], vec![], CallingConv::Rust),
                meta,
            );
            let tail_bb;
            let lpad_bb;
            {
                let mut fb = mb.build_function(fid);
                let out = fb.param(0);
                let x = fb.param(1);
                let local = if escape_before_tail {
                    Some(fb.create_slot(8, 8))
                } else {
                    None
                };
                let entry = fb.create_block();
                let slow_bb = fb.create_block();
                lpad_bb = fb.create_block();
                tail_bb = fb.create_block();

                fb.switch_to_block(entry);
                let z = fb.const_int(TypeId::I64, 0);
                let is_slow = fb.icmp(ICmpPred::Slt, x, z);
                fb.branch(is_slow, slow_bb, tail_bb);

                fb.switch_to_block(slow_bb);
                fb.invoke(may_throw, &[], TypeId::VOID, tail_bb, lpad_bb, None, None);

                fb.switch_to_block(lpad_bb);
                let lpad_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();
                let (_, lp) = fb.landingpad(lpad_ty, pers, true, vec![]);
                let _ = fb.call(cleanup_fn, &[], TypeId::VOID, None, None);
                fb.resume(lp);

                fb.switch_to_block(tail_bb);
                let dst = if let Some(slot) = local {
                    let p = fb.addr_of_slot(slot);
                    fb.store(p, x, 8);
                    p
                } else {
                    out
                };
                let _ = fb.call(callee, &[dst, x], TypeId::VOID, None, None);
                fb.ret(&[]);
                fb.finish();
            }
            (fid, tail_bb, lpad_bb)
        };

        let (ok_fid, ok_tail, _ok_lpad) = make_caller(&mut mb, "eh_other_path_ok", false);
        let (bad_fid, bad_tail, _bad_lpad) = make_caller(&mut mb, "eh_other_path_esc_bad", true);

        let mut module = mb.finish();
        verify_module(&module).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        for fid in [ok_fid, bad_fid] {
            let snap = module.clone();
            let mut fcache = FunctionAnalysisCache::new();
            TailRecPass
                .run(module.defined_func_mut(fid).unwrap(), Some(&snap), &cfg, &mut fcache)
                .unwrap();
        }
        verify_module(&module).unwrap();

        let ok_fn = module.defined_func(ok_fid).unwrap();
        assert_eq!(
            ok_fn.insts[ok_fn.blocks[ok_tail.index()].last_inst.index()].op,
            Opcode::TailCall,
            "non-EH Call; Return in function with unrelated Invoke must become TailCall"
        );
        let bad_fn = module.defined_func(bad_fid).unwrap();
        assert_eq!(
            bad_fn.insts[bad_fn.blocks[bad_tail.index()].last_inst.index()].op,
            Opcode::Return,
            "escaping local slot reaching tail call must block TailCall even without EH"
        );
    }

    #[test]
    fn marks_sibling_tail_call_through_phi_merge_return_block() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let callee_a = mb.declare_function(
            "callee_a",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(callee_a);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c10 = fb.const_int(TypeId::I64, 10);
            let r = fb.add(x, c10);
            fb.ret(&[r]);
            fb.finish();
        }
        let callee_b = mb.declare_function(
            "callee_b",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(callee_b);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c20 = fb.const_int(TypeId::I64, 20);
            let r = fb.add(x, c20);
            fb.ret(&[r]);
            fb.finish();
        }
        let caller = mb.declare_function(
            "dispatch_merge",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (arm_a, arm_b, merge_bb);
        {
            let mut fb = mb.build_function(caller);
            let x = fb.param(0);
            let entry = fb.create_block();
            arm_a = fb.create_block();
            arm_b = fb.create_block();
            merge_bb = fb.create_block();

            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let cond = fb.icmp(ICmpPred::Eq, x, zero);
            fb.branch(cond, arm_a, arm_b);

            fb.switch_to_block(arm_a);
            let ra = fb.call(callee_a, &[x], TypeId::I64, None, None).unwrap();
            fb.jump(merge_bb);

            fb.switch_to_block(arm_b);
            let rb = fb.call(callee_b, &[x], TypeId::I64, None, None).unwrap();
            fb.jump(merge_bb);

            fb.switch_to_block(merge_bb);
            let (_, rv) = fb.phi(TypeId::I64, &[(arm_a, ra), (arm_b, rb)]);
            fb.ret(&[rv]);
            fb.finish();
        }

        // Mixed case: one arm calls, the other computes a value directly; Phi retains 1 edge.
        let mixed = mb.declare_function(
            "dispatch_mixed",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (mixed_call, mixed_val, mixed_merge);
        {
            let mut fb = mb.build_function(mixed);
            let x = fb.param(0);
            let entry = fb.create_block();
            mixed_call = fb.create_block();
            mixed_val = fb.create_block();
            mixed_merge = fb.create_block();

            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let cond = fb.icmp(ICmpPred::Eq, x, zero);
            fb.branch(cond, mixed_call, mixed_val);

            fb.switch_to_block(mixed_call);
            let rc = fb.call(callee_a, &[x], TypeId::I64, None, None).unwrap();
            fb.jump(mixed_merge);

            fb.switch_to_block(mixed_val);
            let c3 = fb.const_int(TypeId::I64, 3);
            let rv_local = fb.add(x, c3);
            fb.jump(mixed_merge);

            fb.switch_to_block(mixed_merge);
            let (_, rv) = fb.phi(TypeId::I64, &[(mixed_call, rc), (mixed_val, rv_local)]);
            fb.ret(&[rv]);
            fb.finish();
        }

        // Negative case: call result also feeds a second Phi in merge_bb (must NOT convert).
        let neg = mb.declare_function(
            "dispatch_multi_phi_use",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (neg_call, neg_merge);
        {
            let mut fb = mb.build_function(neg);
            let x = fb.param(0);
            let entry = fb.create_block();
            neg_call = fb.create_block();
            let neg_other = fb.create_block();
            neg_merge = fb.create_block();

            fb.switch_to_block(entry);
            let zero = fb.const_int(TypeId::I64, 0);
            let cond = fb.icmp(ICmpPred::Eq, x, zero);
            fb.branch(cond, neg_call, neg_other);

            fb.switch_to_block(neg_call);
            let rc = fb.call(callee_a, &[x], TypeId::I64, None, None).unwrap();
            fb.jump(neg_merge);

            fb.switch_to_block(neg_other);
            fb.jump(neg_merge);

            fb.switch_to_block(neg_merge);
            let (_, rv1) = fb.phi(TypeId::I64, &[(neg_call, rc), (neg_other, x)]);
            let (_, _rv2) = fb.phi(TypeId::I64, &[(neg_call, rc), (neg_other, zero)]);
            fb.ret(&[rv1]);
            fb.finish();
        }

        let module = mb.finish();
        verify_module(&module).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = crate::pipeline::OptPipeline::empty(cfg);
        pipe.add_function_pass(TailRecPass);

        for fid in [caller, mixed, neg] {
            for input in [0i64, 7i64] {
                let after = crate::fuzz::diff_check_pipeline(
                    &module,
                    &pipe,
                    fid,
                    &[InterpValue::i64(input)],
                    InterpConfig::default(),
                )
                .expect("tail call through Phi merge must preserve semantics");
                verify_module(&after).unwrap();

                let f = after.defined_func(fid).unwrap();
                if fid == caller {
                    assert_eq!(f.insts[f.blocks[arm_a.index()].last_inst.index()].op, Opcode::TailCall);
                    assert_eq!(f.insts[f.blocks[arm_b.index()].last_inst.index()].op, Opcode::TailCall);
                    let phi = f.insts[f.blocks[merge_bb.index()].first_inst.index()];
                    assert_eq!(phi.op, Opcode::Phi);
                    assert_eq!(f.inst_raw_operands(&phi).len(), 0);
                } else if fid == mixed {
                    assert_eq!(
                        f.insts[f.blocks[mixed_call.index()].last_inst.index()].op,
                        Opcode::TailCall
                    );
                    let phi = f.insts[f.blocks[mixed_merge.index()].first_inst.index()];
                    assert_eq!(phi.op, Opcode::Phi);
                    assert_eq!(f.inst_raw_operands(&phi).len(), 2);
                } else {
                    assert_eq!(
                        f.insts[f.blocks[neg_call.index()].last_inst.index()].op,
                        Opcode::Jump
                    );
                    let phi = f.insts[f.blocks[neg_merge.index()].first_inst.index()];
                    assert_eq!(phi.op, Opcode::Phi);
                    assert_eq!(f.inst_raw_operands(&phi).len(), 4);
                }
            }
        }
    }

    #[test]
    fn tail_rec_fast_skips_when_no_self_or_tail_call_candidate() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let helper = mb.declare_function(
            "helper",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(helper);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            fb.ret(&[x]);
            fb.finish();
        }
        let caller = mb.declare_function(
            "non_tail_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let r = fb.call(helper, &[x], TypeId::I64, None, None).unwrap();
            let one = fb.const_int(TypeId::I64, 1);
            let sum = fb.add(r, one);
            fb.ret(&[sum]);
            fb.finish();
        }
        let mut module = mb.finish();
        let snap = module.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut fcache = FunctionAnalysisCache::new();
        let preserved = TailRecPass
            .run(module.defined_func_mut(caller).unwrap(), Some(&snap), &cfg, &mut fcache)
            .unwrap();
        assert_eq!(preserved, PreservedAnalyses::ALL);
    }

    #[test]
    fn mark_tail_calls_fast_skips_mismatched_return_sig() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let helper = mb.declare_function(
            "ret_i32",
            vec![TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(helper);
            let _x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let z = fb.const_int(TypeId::I32, 0);
            fb.ret(&[z]);
            fb.finish();
        }
        let caller = mb.declare_function(
            "ret_i64_caller",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller);
            let x = fb.param(0);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let r = fb.call(helper, &[x], TypeId::I32, None, None).unwrap();
            let w = fb.cast(Opcode::ZExt, r, TypeId::I64);
            fb.ret(&[w]);
            fb.finish();
        }
        let mut module = mb.finish();
        let snap = module.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Default, target);
        let mut fcache = FunctionAnalysisCache::new();
        let preserved = TailRecPass
            .run(
                module.defined_func_mut(caller).unwrap(),
                Some(&snap),
                &cfg,
                &mut fcache,
            )
            .unwrap();
        assert_eq!(preserved, PreservedAnalyses::ALL);
    }
}
