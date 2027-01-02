//! Tail-call marking (`Call` -> `TailCall`) and self-recursive tail / associative-
//! commutative accumulator recursion elimination into explicit loops (`06-wz-opt.md` §3.8).

use rustc_hash::{FxHashMap, FxHashSet};
use wz_ir::{
    AsmOperandKind, BlockId, CallTarget, ConstData, EhAux, FuncId, Function, ICmpPred, Inst,
    InstFlags, InstId, InstLink, Module, Opcode, ParamKind, RegionKind, Signature, TypeId,
    ValueFlags, ValueId,
};
use wz_target::CallingConv;

use crate::analysis::{CfgInfo, EscapeKind, compute_escape_map};
use crate::passes::util::{
    for_each_inst_value_use, insert_const_int_before, mask_bits, remove_phi_incoming,
    rename_phi_pred, unlink_inst_clean,
};
use crate::pipeline::{FunctionAnalysisCache, FunctionPass, OptPipelineConfig, PreservedAnalyses};

/// Converts self-recursive tail & accumulator patterns into loops, and marks
/// remaining eligible tail calls as [`Opcode::TailCall`].
pub struct TailRecPass;

#[path = "recursive_leaves.rs"]
mod recursive_leaves;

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
    /// Strict-order constant-FP-multiplier recursion (`Call(self); fmul(const, call_res); Return`).
    /// Tracked via an iteration counter and applied in exact innermost-first order at exit so
    /// IEEE-754 rounding, `±0.0`, overflow/underflow, and NaN payloads are bit-identical.
    ConstFpScale {
        const_bits: u64,
        const_on_lhs: bool,
        fmul_id: InstId,
        fmul_flags: InstFlags,
        ret_id: InstId,
    },
}

struct RecSite {
    call_id: InstId,
    merge_bb: Option<BlockId>,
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
            cur.is_valid()
                && matches!(
                    func.insts[cur.index()].op,
                    Opcode::Call | Opcode::IndirectCall
                )
        });
        if !has_self_call && !has_tail_call_candidate {
            return Ok(PreservedAnalyses::ALL);
        }

        // Match regular recursion before a tail backedge obscures its shape.
        let expanded = has_self_call
            && _cfg.level == wz_target::OptLevel::Aggressive
            && recursive_leaves::expand(func);
        let cfg_changed = (has_self_call && convert_self_recursion_to_loop(func)) || expanded;
        let (marked_tail, tail_cfg_changed) = if has_tail_call_candidate {
            mark_tail_calls(func, module, analyses.func_sigs(), _cfg.target.target)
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
        if let Some(site) = detect_self_rec_site(func, bb, &cfg, ret_ty, &use_counts) {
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

    // All accumulator sites must agree on a single associative+commutative AccOp, OR
    // all scaled FP sites must agree on a single non-NaN constant factor `(bits, side, flags)`.
    let mut acc_op: Option<AccOp> = None;
    let mut fp_scale: Option<(u64, bool, InstFlags)> = None;
    for site in &sites {
        match site.kind {
            RecSiteKind::DirectTail { .. } => {}
            RecSiteKind::BinaryAcc { op, .. } | RecSiteKind::MinMaxAcc { op, .. } => {
                if fp_scale.is_some() {
                    return false;
                }
                match acc_op {
                    None => acc_op = Some(op),
                    Some(prev) if prev == op => {}
                    Some(_) => return false,
                }
            }
            RecSiteKind::ConstFpScale {
                const_bits,
                const_on_lhs,
                fmul_flags,
                ..
            } => {
                if acc_op.is_some() {
                    return false;
                }
                let key = (const_bits, const_on_lhs, fmul_flags);
                match fp_scale {
                    None => fp_scale = Some(key),
                    Some(prev) if prev == key => {}
                    Some(_) => return false,
                }
            }
        }
    }

    // Cannot thread an accumulator or FP scale counter through a non-self TailCall terminator.
    if (acc_op.is_some() || fp_scale.is_some()) && has_other_tail_call {
        return false;
    }

    let orig_n_blocks = func.blocks.len();
    let orig_reachable: Vec<bool> = (0..orig_n_blocks)
        .map(|bi| cfg.is_reachable(BlockId::from_usize(bi)))
        .collect();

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

    // Populate new preheader `entry_bb`: Jump(loop_hdr), plus optional identity/scale constants.
    let jump_iid = append_jump(func, entry_bb, loop_hdr);
    let acc_init_val = if let (Some(op), Some(ty)) = (acc_op, ret_ty) {
        let bits = ty.int_bits().unwrap_or(64);
        Some(insert_const_int_before(
            func,
            jump_iid,
            ty,
            op.identity(bits),
        ))
    } else if fp_scale.is_some() {
        Some(insert_const_int_before(func, jump_iid, TypeId::I64, 0))
    } else {
        None
    };
    let fp_scale_consts = if let (Some((const_bits, _, _)), Some(ty)) = (fp_scale, ret_ty) {
        let c_one = insert_const_int_before(func, jump_iid, TypeId::I64, 1);
        let c_scale = insert_const_float_before(func, jump_iid, ty, const_bits);
        Some((c_one, c_scale))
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

    // Create accumulator or FP-scale counter Phi at the top of `loop_hdr` if needed.
    let acc_phi = if acc_op.is_some() {
        let ty = ret_ty.unwrap();
        Some(insert_empty_phi_at_top(func, loop_hdr, ty))
    } else if fp_scale.is_some() {
        Some(insert_empty_phi_at_top(func, loop_hdr, TypeId::I64))
    } else {
        None
    };

    // Rewrite each recursive site into a backedge Jump(loop_hdr).
    let mut backedges: Vec<(BlockId, Vec<ValueId>, Option<ValueId>)> =
        Vec::with_capacity(sites.len());
    let mut touched_merges: Vec<BlockId> = Vec::new();
    let mut dead_ret_vals: FxHashSet<ValueId> = FxHashSet::default();

    for site in sites {
        let actual_bb = func.inst_links[site.call_id.index()].block;
        let call_args: Vec<ValueId> = func
            .inst_raw_operands(&func.insts[site.call_id.index()])
            .iter()
            .map(|&w| ValueId::new(w))
            .collect();

        let call_res = func.insts[site.call_id.index()].result;
        if call_res.is_valid() {
            dead_ret_vals.insert(call_res);
        }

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
                let op_res = func.insts[op_id.index()].result;
                if op_res.is_valid() {
                    dead_ret_vals.insert(op_res);
                }
                let expr =
                    ValueId::new(func.inst_raw_operands(&func.insts[op_id.index()])[expr_op_idx]);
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
                let sel_res = func.insts[sel_id.index()].result;
                if sel_res.is_valid() {
                    dead_ret_vals.insert(sel_res);
                }
                let expr =
                    ValueId::new(func.inst_raw_operands(&func.insts[cmp_id.index()])[expr_cmp_idx]);
                let (_, acc_vid) = acc_phi.unwrap();
                let ty = ret_ty.unwrap();
                let updated = emit_acc_op_before(func, site.call_id, op, ty, acc_vid, expr);
                unlink_inst_clean(func, ret_id);
                unlink_inst_clean(func, sel_id);
                unlink_inst_clean(func, cmp_id);
                unlink_inst_clean(func, site.call_id);
                Some(updated)
            }
            RecSiteKind::ConstFpScale {
                fmul_id, ret_id, ..
            } => {
                let fmul_res = func.insts[fmul_id.index()].result;
                if fmul_res.is_valid() {
                    dead_ret_vals.insert(fmul_res);
                }
                let (_, count_vid) = acc_phi.unwrap();
                let (c_one, _) = fp_scale_consts.unwrap();
                let updated = emit_acc_op_before(
                    func,
                    site.call_id,
                    AccOp::Add,
                    TypeId::I64,
                    count_vid,
                    c_one,
                );
                unlink_inst_clean(func, ret_id);
                unlink_inst_clean(func, fmul_id);
                unlink_inst_clean(func, site.call_id);
                Some(updated)
            }
        };

        if let Some(m_bb) = site.merge_bb {
            remove_phi_incoming(func, m_bb, actual_bb);
            if !touched_merges.contains(&m_bb) {
                touched_merges.push(m_bb);
            }
        }

        append_jump(func, actual_bb, loop_hdr);
        backedges.push((actual_bb, call_args, new_acc));
    }

    // Disconnect any merge return block whose sole predecessor(s) became recursive backedges.
    for m_bb in touched_merges {
        let mut empty_phi = false;
        let phis: Vec<InstId> = func
            .block_insts(m_bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        for &pid in &phis {
            if func.insts[pid.index()].ops_len == 0 {
                empty_phi = true;
            }
        }
        let m_ret_id = func.blocks[m_bb.index()].last_inst;
        let ret_uses_dead = m_ret_id.is_valid()
            && func.insts[m_ret_id.index()].op == Opcode::Return
            && func
                .inst_raw_operands(&func.insts[m_ret_id.index()])
                .iter()
                .any(|&w| dead_ret_vals.contains(&ValueId::new(w)));
        if empty_phi || ret_uses_dead {
            for pid in phis {
                unlink_inst_clean(func, pid);
            }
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
    }

    // Rewrite every remaining base-case Return to combine with `acc_phi` (or route into
    // the shared trailing scale loop for `ConstFpScale`).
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
    } else if let (
        Some((_, const_on_lhs, fmul_flags)),
        Some((_, count_vid)),
        Some(c_zero),
        Some((c_one, c_scale)),
        Some(ty),
    ) = (fp_scale, acc_phi, acc_init_val, fp_scale_consts, ret_ty)
    {
        let base_rets: Vec<(BlockId, InstId, ValueId)> = (0..func.blocks.len())
            .filter_map(|bi| {
                let is_reach = (bi == loop_hdr.index() && orig_reachable[0])
                    || (bi > 0 && bi < orig_n_blocks && orig_reachable[bi]);
                if !is_reach {
                    return None;
                }
                let last = func.blocks[bi].last_inst;
                if last.is_valid() && func.insts[last.index()].op == Opcode::Return {
                    let base_raw = *func.inst_raw_operands(&func.insts[last.index()]).first()?;
                    Some((BlockId::from_usize(bi), last, ValueId::new(base_raw)))
                } else {
                    None
                }
            })
            .collect();

        if !base_rets.is_empty() {
            let zero_chk_bb = func.create_block();
            let peel_bb = func.create_block();
            let scale_pre = func.create_block();
            let scale_body = func.create_block();
            let scale_exit = func.create_block();
            let region = func.blocks[entry_bb.index()].region;
            for b in [zero_chk_bb, peel_bb, scale_pre, scale_body, scale_exit] {
                func.blocks[b.index()].region = region;
            }
            let mut val_in: Vec<(BlockId, ValueId)> = Vec::with_capacity(base_rets.len());
            let mut rem_in: Vec<(BlockId, ValueId)> = Vec::with_capacity(base_rets.len());
            for (ret_bb, ret_id, base_val) in base_rets {
                unlink_inst_clean(func, ret_id);
                append_jump(func, ret_bb, zero_chk_bb);
                val_in.push((ret_bb, base_val));
                rem_in.push((ret_bb, count_vid));
            }
            // Fast-skip zero recursion depth (no multiplies/blends on base-case exits),
            // followed by a bit-exact IEEE-754 branchless 1..=3 peel and loop for `rem > 3`.
            let mut fb = wz_ir::FunctionBuilder::new(func);
            fb.switch_to_block(zero_chk_bb);
            let (_, v0) = fb.phi(ty, &val_in);
            let (_, rem0) = fb.phi(TypeId::I64, &rem_in);
            let is_zero = fb.icmp(ICmpPred::Eq, rem0, c_zero);
            fb.branch(is_zero, scale_exit, peel_bb);

            fb.switch_to_block(peel_bb);
            let c_two = fb.const_int(TypeId::I64, 2);
            let c_three = fb.const_int(TypeId::I64, 3);
            let scale_once = |fb: &mut wz_ir::FunctionBuilder<'_>, x: ValueId| {
                if const_on_lhs {
                    fb.binop(Opcode::FMul, fmul_flags, c_scale, x)
                } else {
                    fb.binop(Opcode::FMul, fmul_flags, x, c_scale)
                }
            };
            let p1 = scale_once(&mut fb, v0);
            let p2 = scale_once(&mut fb, p1);
            let p3 = scale_once(&mut fb, p2);
            let ge3 = fb.icmp(ICmpPred::Uge, rem0, c_three);
            let r23 = fb.select(ge3, p3, p2);
            let ge2 = fb.icmp(ICmpPred::Uge, rem0, c_two);
            let peeled = fb.select(ge2, r23, p1);
            let le3 = fb.icmp(ICmpPred::Ule, rem0, c_three);
            fb.branch(le3, scale_exit, scale_pre);

            fb.switch_to_block(scale_pre);
            let rem_left = fb.binop(Opcode::Sub, InstFlags::NONE, rem0, c_three);
            fb.jump(scale_body);

            fb.switch_to_block(scale_body);
            let (val_phi_iid, val_phi_vid) = fb.phi(ty, &[(scale_pre, p3)]);
            let (rem_phi_iid, rem_phi_vid) = fb.phi(TypeId::I64, &[(scale_pre, rem_left)]);
            let next_val_vid = scale_once(&mut fb, val_phi_vid);
            let next_rem_vid = fb.binop(Opcode::Sub, InstFlags::NONE, rem_phi_vid, c_one);
            fb.add_phi_incoming(val_phi_iid, scale_body, next_val_vid);
            fb.add_phi_incoming(rem_phi_iid, scale_body, next_rem_vid);
            let more = fb.icmp(ICmpPred::Ne, next_rem_vid, c_zero);
            fb.branch(more, scale_body, scale_exit);

            fb.switch_to_block(scale_exit);
            let (_, final_val) = fb.phi(
                ty,
                &[
                    (zero_chk_bb, v0),
                    (peel_bb, peeled),
                    (scale_body, next_val_vid),
                ],
            );
            fb.ret(&[final_val]);
            func.branch_weights.push((zero_chk_bb, 70, 30));
            func.branch_weights.push((peel_bb, 1000, 1));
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

/// Use the same return-edge proof as sibling tail calls. An unrolled
/// recursive loop may still have empty jumps between its last call and
/// a shared void return. The edge to disconnect is the first one.
fn match_ret_merge_block(func: &Function, bb: BlockId, term: Inst) -> Option<(BlockId, Inst)> {
    if term.op != Opcode::Jump {
        return None;
    }
    let target = BlockId::new(*func.inst_raw_operands(&term).first()?);
    super::hot_split_sig::find_tail_merge_return_block(func, bb, target, |b| {
        is_in_eh_region(func, func.blocks[b.index()].region)
    })
}

fn prev_non_lifetime(func: &Function, mut iid: InstId) -> InstId {
    loop {
        iid = func.inst_links[iid.index()].prev;
        if iid.is_invalid() || func.insts[iid.index()].op != Opcode::LifetimeEnd {
            return iid;
        }
    }
}

/// Recognizes `bb: call(self); jmp m1` where `m1` is a Phi/LifetimeEnd-only jump to `m2`,
/// `m2` is a Phi/LifetimeEnd-only `Return`, `call_res` flows uniquely `bb -> p1(m1) -> ret(m2)`,
/// and `m1` retains at least one non-self-call predecessor so disconnecting `bb -> m1` never
/// empties `m1`'s Phi.
fn match_2hop_phi_tail_return(
    func: &Function,
    cfg: &CfgInfo,
    bb: BlockId,
    term: Inst,
    use_counts: &[u32],
) -> Option<BlockId> {
    if func.sig.returns.len() != 1 {
        return None;
    }
    let last = func.blocks[bb.index()].last_inst;
    let prev1 = prev_non_lifetime(func, last);
    if prev1.is_invalid() {
        return None;
    }
    let call_inst = func.insts[prev1.index()];
    if call_inst.op != Opcode::Call
        || !is_direct_self_call(func, &call_inst)
        || func.inst_raw_operands(&call_inst).len() != func.params.len()
        || !call_inst.result.is_valid()
        || use_counts[call_inst.result.index()] != 1
    {
        return None;
    }
    let val = call_inst.result;
    let m1 = BlockId::new(*func.inst_raw_operands(&term).first()?);
    if m1.is_invalid()
        || m1 == bb
        || m1.index() == 0
        || m1.index() >= func.blocks.len()
        || is_in_eh_region(func, func.blocks[m1.index()].region)
        || cfg.preds(m1).len() < 2
    {
        return None;
    }
    // Require at least one other predecessor of `m1` that is not a self-call site so `m1`
    // cannot lose all incoming edges during loop conversion.
    let has_safe_pred = cfg.preds(m1).iter().any(|&p| {
        if p == bb {
            return false;
        }
        let pl = func.blocks[p.index()].last_inst;
        if pl.is_invalid() {
            return false;
        }
        let pp = prev_non_lifetime(func, pl);
        pp.is_invalid()
            || func.insts[pp.index()].op != Opcode::Call
            || !is_direct_self_call(func, &func.insts[pp.index()])
    });
    if !has_safe_pred {
        return None;
    }

    // Verify `m1` consists solely of leading `Phi`s, optional `LifetimeEnd`s, and `Jump(m2)`.
    let mut seen_non_phi = false;
    let mut m1_term: Option<Inst> = None;
    let mut p1_val = ValueId::INVALID;
    let mut val_phi_uses = 0usize;
    for iid in func.block_insts(m1) {
        if m1_term.is_some() {
            return None;
        }
        let ins = func.insts[iid.index()];
        match ins.op {
            Opcode::Phi => {
                if seen_non_phi {
                    return None;
                }
                func.for_each_phi_incoming(&ins, |pred, v| {
                    if v == val {
                        val_phi_uses += 1;
                        if pred == bb {
                            p1_val = ins.result;
                        }
                    }
                });
            }
            Opcode::LifetimeEnd => seen_non_phi = true,
            Opcode::Jump => {
                seen_non_phi = true;
                m1_term = Some(ins);
            }
            _ => return None,
        }
    }
    if val_phi_uses != 1 || !p1_val.is_valid() || use_counts[p1_val.index()] != 1 {
        return None;
    }
    let m2 = BlockId::new(*func.inst_raw_operands(&m1_term?).first()?);
    if m2.is_invalid()
        || m2 == bb
        || m2 == m1
        || m2.index() == 0
        || m2.index() >= func.blocks.len()
        || is_in_eh_region(func, func.blocks[m2.index()].region)
    {
        return None;
    }
    // Verify `m2` is a `Phi*/LifetimeEnd*/Return([ret_val])` block returning `p1_val` along `m1 -> m2`.
    let mut seen_non_phi2 = false;
    let mut m2_ret: Option<Inst> = None;
    for iid in func.block_insts(m2) {
        if m2_ret.is_some() {
            return None;
        }
        let ins = func.insts[iid.index()];
        match ins.op {
            Opcode::Phi if !seen_non_phi2 => {}
            Opcode::LifetimeEnd => seen_non_phi2 = true,
            Opcode::Return => {
                seen_non_phi2 = true;
                m2_ret = Some(ins);
            }
            _ => return None,
        }
    }
    let ret_inst = m2_ret?;
    let ret_ops = func.inst_raw_operands(&ret_inst);
    if val_is_bb_return(func, cfg, m1, Some(m2), ret_ops, p1_val, use_counts) {
        Some(m1)
    } else {
        None
    }
}

/// Checks whether `val` (with `use_counts[val] == 1`) is the sole return value delivered by `bb`
/// to `ret_inst` (directly, or through `merge_bb`'s returned `Phi`).
fn val_is_bb_return(
    func: &Function,
    cfg: &CfgInfo,
    bb: BlockId,
    merge_bb: Option<BlockId>,
    ret_ops: &[u32],
    val: ValueId,
    use_counts: &[u32],
) -> bool {
    if !val.is_valid() || ret_ops.len() != 1 || use_counts[val.index()] != 1 {
        return false;
    }
    let ret_val = ValueId::new(ret_ops[0]);
    let Some(m_bb) = merge_bb else {
        return ret_val == val;
    };
    if ret_val == val {
        return cfg.preds(m_bb) == [bb];
    }
    let mut found_ret_phi_edge = false;
    let mut phi_uses = 0usize;
    for m_iid in func.block_insts(m_bb) {
        let p_inst = func.insts[m_iid.index()];
        if p_inst.op != Opcode::Phi {
            break;
        }
        func.for_each_phi_incoming(&p_inst, |pred, v| {
            if v == val {
                phi_uses += 1;
                if p_inst.result == ret_val && pred == bb {
                    found_ret_phi_edge = true;
                }
            }
        });
    }
    found_ret_phi_edge && phi_uses == 1
}

fn detect_self_rec_site(
    func: &Function,
    bb: BlockId,
    cfg: &CfgInfo,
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
            merge_bb: None,
            kind: RecSiteKind::DirectTail { ret_id: None },
        });
    }

    // Case A2: Direct self-tail-call through a 2-hop Phi-only return chain
    // (`bb: call(self); jmp m1 -> m1: phi; jmp m2 -> m2: phi; ret`), where `m1` keeps at least
    // one non-call predecessor so disconnecting `bb -> m1` leaves `m1 -> m2` well-formed.
    if last_inst.op == Opcode::Jump
        && let Some(m1) =
            match_2hop_phi_tail_return(func, cfg, bb, last_inst, use_counts)
    {
        return Some(RecSite {
            call_id: prev_non_lifetime(func, last),
            merge_bb: Some(m1),
            kind: RecSiteKind::DirectTail { ret_id: Some(last) },
        });
    }

    let (merge_bb, ret_inst) = if last_inst.op == Opcode::Return {
        (None, last_inst)
    } else if let Some((m_bb, m_ret)) = match_ret_merge_block(func, bb, last_inst) {
        if m_bb.index() == 0 {
            return None;
        }
        (Some(m_bb), m_ret)
    } else {
        return None;
    };
    let ret_ops = func.inst_raw_operands(&ret_inst);
    let prev1 = prev_non_lifetime(func, last);
    if prev1.is_invalid() {
        return None;
    }
    let inst1 = func.insts[prev1.index()];

    // Case A: Direct self-tail-call `Call(self); Return/Jump(merge)`.
    if inst1.op == Opcode::Call
        && is_direct_self_call(func, &inst1)
        && func.inst_raw_operands(&inst1).len() == func.params.len()
    {
        let matches_ret = if ret_ops.is_empty() {
            inst1.result.is_invalid() || use_counts[inst1.result.index()] == 0
        } else {
            val_is_bb_return(func, cfg, bb, merge_bb, ret_ops, inst1.result, use_counts)
        };
        if matches_ret {
            return Some(RecSite {
                call_id: prev1,
                merge_bb,
                kind: RecSiteKind::DirectTail { ret_id: Some(last) },
            });
        }
    }

    // Accumulator and constant-FP-scale recursion require a single scalar return value.
    let rty = ret_ty?;
    if !val_is_bb_return(func, cfg, bb, merge_bb, ret_ops, inst1.result, use_counts) {
        return None;
    }

    // Case D: Strict-order constant FP multiplier `Call(self); FMul(const, call_res); Return/Jump(merge)`.
    if matches!(rty, TypeId::F32 | TypeId::F64) {
        if inst1.op == Opcode::FMul {
            let prev2 = prev_non_lifetime(func, prev1);
            if prev2.is_valid() {
                let call_inst = func.insts[prev2.index()];
                if call_inst.op == Opcode::Call
                    && is_direct_self_call(func, &call_inst)
                    && call_inst.result.is_valid()
                    && use_counts[call_inst.result.index()] == 1
                    && func.inst_raw_operands(&call_inst).len() == func.params.len()
                {
                    let fops = func.inst_raw_operands(&inst1);
                    if fops.len() == 2 {
                        let a = ValueId::new(fops[0]);
                        let b = ValueId::new(fops[1]);
                        let matched = if a == call_inst.result && b != call_inst.result {
                            non_nan_const_float_bits(func, b, rty).map(|bits| (bits, false))
                        } else if b == call_inst.result && a != call_inst.result {
                            non_nan_const_float_bits(func, a, rty).map(|bits| (bits, true))
                        } else {
                            None
                        };
                        if let Some((const_bits, const_on_lhs)) = matched {
                            return Some(RecSite {
                                call_id: prev2,
                                merge_bb,
                                kind: RecSiteKind::ConstFpScale {
                                    const_bits,
                                    const_on_lhs,
                                    fmul_id: prev1,
                                    fmul_flags: inst1.flags,
                                    ret_id: last,
                                },
                            });
                        }
                    }
                }
            }
        }
        return None;
    }

    if !rty.is_int() {
        return None;
    }

    // Case B: Binary associative+commutative op `Call(self); Add|Mul|And|Or|Xor; Return/Jump(merge)`.
    let bin_acc = match inst1.op {
        Opcode::Add => Some(AccOp::Add),
        Opcode::Mul => Some(AccOp::Mul),
        Opcode::And => Some(AccOp::And),
        Opcode::Or => Some(AccOp::Or),
        Opcode::Xor => Some(AccOp::Xor),
        _ => None,
    };
    if let Some(op) = bin_acc {
        let prev2 = prev_non_lifetime(func, prev1);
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
                            merge_bb,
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

    // Case C: Min/Max accumulator `Call(self); ICmp; Select; Return/Jump(merge)`.
    if inst1.op == Opcode::Select {
        let sel_ops = func.inst_raw_operands(&inst1);
        let cmp_id = prev_non_lifetime(func, prev1);
        if sel_ops.len() == 3 && cmp_id.is_valid() {
            let cmp_inst = func.insts[cmp_id.index()];
            let call_id = prev_non_lifetime(func, cmp_id);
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
                                merge_bb,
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
    target: wz_target::TargetSpec,
) -> (bool, bool) {
    let allow_indirect = target.arch != wz_target::Arch::Wasm32;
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
                let Some((tgt, m_ret)) = super::hot_split_sig::find_tail_merge_return_block(
                    func,
                    bb,
                    BlockId::new(raw_target),
                    |b| is_in_eh_region(func, func.blocks[b.index()].region),
                ) else {
                    continue;
                };
                (Some(tgt), Some(m_ret))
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
        let is_indirect = call_inst.op == Opcode::IndirectCall;
        if call_inst.op != Opcode::Call && !(allow_indirect && is_indirect) {
            continue;
        }

        let Some(cd) = func.aux_calls.get(call_inst.aux as usize) else {
            continue;
        };
        if cd.funclet.is_some() {
            continue;
        }
        // Check calling convention, return signature, and ABI attributes compatibility.
        let callee_sig = match &cd.target {
            CallTarget::Direct(callee_id) if !is_indirect => {
                if *callee_id == func.id {
                    Some(&func.sig)
                } else if let Some(sigs) = func_sigs {
                    sigs.get(callee_id).or_else(|| {
                        module
                            .and_then(|m| m.extern_func(*callee_id))
                            .map(|ef| &ef.sig)
                    })
                } else {
                    module.and_then(|m| m.func_signature(*callee_id))
                }
            }
            CallTarget::Indirect(sig) if allow_indirect && is_indirect => Some(sig),
            _ => continue,
        };
        let Some(csig) = callee_sig else {
            continue;
        };
        let is_def_cc = |c| matches!(c, CallingConv::Rust | CallingConv::C | CallingConv::Fast) || c == target.default_c_call_conv();
        let cc_ok = csig.calling_conv == func.sig.calling_conv || (is_def_cc(csig.calling_conv) && is_def_cc(func.sig.calling_conv));
        if !cc_ok || csig.calling_conv == CallingConv::Naked || csig.variadic
            || csig.returns != func.sig.returns || csig.ret_attrs != func.sig.ret_attrs
            || csig.param_attrs.iter().any(|a| matches!(a.kind, ParamKind::ByVal { .. }))
        { continue; }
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
            let arg_off = usize::from(is_indirect);
            if func
                .inst_raw_operands(&call_inst)
                .get(arg_off + callee_sret_idx)
                .copied()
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
        if !matches!(call_inst.op, Opcode::Call | Opcode::IndirectCall) {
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
            let cfg = cfg_cache.get_or_insert_with(|| CfgInfo::compute(func));
            val_is_bb_return(
                func,
                cfg,
                bb,
                merge_bb,
                func.inst_raw_operands(&ret_inst),
                call_inst.result,
                &use_counts,
            )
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
                    Opcode::PtrOffset | Opcode::Bitcast => ops
                        .first()
                        .is_some_and(|&w| derived.contains(&ValueId::new(w))),
                    Opcode::Select => {
                        ops.len() >= 3
                            && (derived.contains(&ValueId::new(ops[1]))
                                || derived.contains(&ValueId::new(ops[2])))
                    }
                    Opcode::Phi => ops
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .any(|pair| derived.contains(&ValueId::new(pair[1]))),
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

fn non_nan_const_float_bits(func: &Function, v: ValueId, ty: TypeId) -> Option<u64> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) || meta.ty != ty {
        return None;
    }
    let inst = func.insts.get(meta.def as usize)?;
    let bits = match inst.op {
        Opcode::ConstZero => 0u64,
        Opcode::ConstFloat => match func.aux_consts.get(inst.ops_start as usize)? {
            ConstData::Float(b) => *b as u64,
            _ => return None,
        },
        _ => return None,
    };
    let is_nan = match ty {
        TypeId::F32 => f32::from_bits(bits as u32).is_nan(),
        TypeId::F64 => f64::from_bits(bits).is_nan(),
        _ => return None,
    };
    (!is_nan).then_some(bits)
}

fn insert_const_float_before(
    func: &mut Function,
    before: InstId,
    ty: TypeId,
    bits: u64,
) -> ValueId {
    let next_iid = func.insts.len() as u32;
    let vid = func.alloc_value(next_iid, ty, ValueFlags::NONE);
    let cidx = func.aux_consts.len() as u32;
    func.aux_consts.push(ConstData::Float(u128::from(bits)));
    let actual = func.insert_inst_before(
        before,
        Inst {
            op: Opcode::ConstFloat,
            flags: InstFlags::NONE,
            result: vid,
            ops_start: cidx,
            ops_len: 0,
            aux: 0,
        },
    );
    func.values[vid.index()].def = actual.raw();
    vid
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
                Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicNotify => {
                    for &w in ops.iter().take(2) {
                        bump(ValueId::new(w));
                    }
                }
                Opcode::Memcpy
                | Opcode::Memmove
                | Opcode::Memset
                | Opcode::AtomicCmpXchg
                | Opcode::AtomicWait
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
                Opcode::InlineAsm | Opcode::InlineAsmBr => {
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
        .flat_map(|bi| {
            func.block_insts(BlockId::from_usize(bi))
                .collect::<Vec<_>>()
        })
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
            Opcode::Store | Opcode::AtomicStore | Opcode::AtomicRmw | Opcode::AtomicNotify => {
                for i in 0..len.min(2) {
                    rewrite(&mut func.operand_pool, start + i);
                }
            }
            Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::AtomicCmpXchg
            | Opcode::AtomicWait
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
            Opcode::InlineAsm | Opcode::InlineAsmBr => {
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
#[path = "tail_rec_tests.rs"]
mod tests;
