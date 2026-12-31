//! Cleanup-landingpad inspection and splitting for inlining `Resume`-containing
//! callees into `Invoke` call sites.
//!
//! Handles `cleanup=true []` Itanium `LandingPad` blocks with:
//! - zero or more leading `Opcode::Phi`s (e.g., drop-flag phis in shared cleanup pads),
//! - zero or more immediately-following `ExtractResult(lp, 0)` (exception pointer)
//!   and/or `ExtractResult(lp, 1)` (EH selector, wired as `0` on resumed edges).

use wz_ir::{
    BlockId, ConstData, EhAux, Function, Inst, InstFlags, InstId, Opcode, TypeId, ValueFlags,
    ValueId,
};

use super::inline_clone::{
    append_jump, ensure_tier_slot, insert_at_block_top, move_inst_to_block_end,
};
use crate::analysis::Tier;
use crate::passes::util::{
    for_each_inst_value_use, rename_phi_pred, replace_all_uses_with,
};

pub(super) struct CleanupLandingPadInfo {
    pub(super) leading_phis: Vec<(ValueId, TypeId, ValueId)>,
    pub(super) exn_extracts: Vec<(InstId, ValueId)>,
    pub(super) sel_extracts: Vec<(InstId, ValueId, TypeId)>,
    pub(super) split_after: InstId,
}

pub(super) struct ResumeSplitState {
    pub(super) u_bb: BlockId,
    pub(super) unwind_cont_bb: BlockId,
    pub(super) leading_phis: Vec<(ValueId, TypeId, ValueId)>,
    pub(super) exn_extracts: Vec<ValueId>,
    pub(super) sel_extracts: Vec<(ValueId, TypeId)>,
}

/// Inspects `unwind_bb` to verify it is a pure `cleanup=true []` Itanium `LandingPad`
/// (optionally preceded by `Phi`s with incoming edges for `call_bb`, and optionally
/// followed immediately by `ExtractResult(lp, 0|1)` instructions that account for all
/// uses of the landingpad result).
pub(super) fn inspect_cleanup_landingpad(
    caller: &Function,
    call_bb: BlockId,
    unwind_bb: BlockId,
) -> Option<CleanupLandingPadInfo> {
    if call_bb == unwind_bb {
        return None;
    }
    let mut iter = caller.block_insts(unwind_bb).peekable();
    let mut leading_phis: Vec<(ValueId, TypeId, ValueId)> = Vec::new();
    let mut leading_phi_vids: Vec<ValueId> = Vec::new();
    while let Some(&iid) = iter.peek() {
        let inst = caller.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        iter.next();
        if !inst.result.is_valid() {
            return None;
        }
        let phi_ty = caller.value_type(inst.result)?;
        let mut from_call_bb: Option<ValueId> = None;
        let mut count_call_bb = 0u32;
        caller.for_each_phi_incoming(&inst, |pred, val| {
            if pred == call_bb {
                from_call_bb = Some(val);
                count_call_bb += 1;
            }
        });
        let call_val = from_call_bb?;
        if count_call_bb != 1 || call_val == inst.result {
            return None;
        }
        leading_phi_vids.push(inst.result);
        leading_phis.push((inst.result, phi_ty, call_val));
    }
    // Reject cyclic/cross-phi references among leading phis on `call_bb`'s edge.
    for &(_, _, call_val) in &leading_phis {
        if leading_phi_vids.contains(&call_val) {
            return None;
        }
    }

    let lp_iid = iter.next()?;
    let lp_inst = caller.insts[lp_iid.index()];
    if lp_inst.op != Opcode::LandingPad {
        return None;
    }
    let Some(EhAux::LandingPad {
        is_cleanup: true,
        clauses,
        ..
    }) = caller.aux_eh.get(lp_inst.aux as usize)
    else {
        return None;
    };
    if !clauses.is_empty() {
        return None;
    }
    let lp_res = lp_inst.result;
    if lp_res.is_invalid() {
        return Some(CleanupLandingPadInfo {
            leading_phis,
            exn_extracts: Vec::new(),
            sel_extracts: Vec::new(),
            split_after: lp_iid,
        });
    }

    // Collect immediately-following `ExtractResult(lp_res, 0|1)` instructions.
    let mut exn_extracts: Vec<(InstId, ValueId)> = Vec::new();
    let mut sel_extracts: Vec<(InstId, ValueId, TypeId)> = Vec::new();
    let mut split_after = lp_iid;
    let mut prefix_uses: Vec<InstId> = Vec::new();
    while let Some(&next_iid) = iter.peek() {
        let next_inst = caller.insts[next_iid.index()];
        if next_inst.op != Opcode::ExtractResult
            || !next_inst.result.is_valid()
            || caller.inst_raw_operands(&next_inst).first().copied() != Some(lp_res.raw())
        {
            break;
        }
        iter.next();
        let res_ty = caller.value_type(next_inst.result)?;
        match next_inst.aux {
            0 if res_ty == TypeId::PTR => {
                exn_extracts.push((next_iid, next_inst.result));
            }
            1 if res_ty.is_int() => {
                sel_extracts.push((next_iid, next_inst.result, res_ty));
            }
            _ => return None,
        }
        prefix_uses.push(next_iid);
        split_after = next_iid;
    }

    // Verify every use of `lp_res` across the caller is covered by those prefix extracts.
    for bi in 0..caller.blocks.len() {
        for iid in caller.block_insts(BlockId::from_usize(bi)) {
            let mut uses_lp = false;
            for_each_inst_value_use(caller, &caller.insts[iid.index()], |v| {
                if v == lp_res {
                    uses_lp = true;
                }
            });
            if uses_lp && !prefix_uses.contains(&iid) {
                return None;
            }
        }
    }

    Some(CleanupLandingPadInfo {
        leading_phis,
        exn_extracts,
        sel_extracts,
        split_after,
    })
}

/// Splits `u_bb` right after its cleanup `LandingPad` (and any prefix `ExtractResult`s)
/// into `unwind_cont_bb` so inlined `Resume(exn)` instructions can jump straight into
/// `unwind_cont_bb`.
pub(super) fn split_cleanup_landingpad(
    caller: &mut Function,
    call_bb: BlockId,
    u_bb: BlockId,
    block_tiers: &mut Vec<Tier>,
) -> ResumeSplitState {
    let info = inspect_cleanup_landingpad(caller, call_bb, u_bb)
        .expect("is_callee_inlinable verified cleanup landingpad");
    let unwind_cont_bb = caller.create_block();
    caller.blocks[unwind_cont_bb.index()].cold = caller.blocks[u_bb.index()].cold;
    caller.blocks[unwind_cont_bb.index()].region = caller.blocks[u_bb.index()].region;
    let u_tier = block_tiers
        .get(u_bb.index())
        .copied()
        .unwrap_or(Tier::Cold);
    ensure_tier_slot(block_tiers, unwind_cont_bb, u_tier);

    for entry in &mut caller.branch_weights {
        if entry.0 == u_bb {
            entry.0 = unwind_cont_bb;
        }
    }

    let mut after_u = Vec::new();
    let mut cur = caller.inst_links[info.split_after.index()].next;
    while cur.is_valid() {
        after_u.push(cur);
        cur = caller.inst_links[cur.index()].next;
    }
    for iid in after_u {
        move_inst_to_block_end(caller, iid, unwind_cont_bb);
    }

    let cont_last = caller.blocks[unwind_cont_bb.index()].last_inst;
    if cont_last.is_valid() {
        let term = caller.insts[cont_last.index()];
        let mut succs: Vec<BlockId> = Vec::new();
        caller.for_each_terminator_succ(&term, |succ| {
            if !succs.contains(&succ) {
                succs.push(succ);
            }
        });
        for succ in succs {
            rename_phi_pred(caller, succ, u_bb, unwind_cont_bb);
        }
    }
    append_jump(caller, u_bb, unwind_cont_bb);

    ResumeSplitState {
        u_bb,
        unwind_cont_bb,
        leading_phis: info.leading_phis,
        exn_extracts: info.exn_extracts.into_iter().map(|(_, v)| v).collect(),
        sel_extracts: info
            .sel_extracts
            .into_iter()
            .map(|(_, v, ty)| (v, ty))
            .collect(),
    }
}

/// Inserts merge `Phi`s in `unwind_cont_bb` for the exception pointer, optional EH
/// selector (`0` on resumed cleanup edges), and any leading drop-flag `Phi`s from `u_bb`.
pub(super) fn wire_resume_phis(
    caller: &mut Function,
    state: ResumeSplitState,
    callee_entry: BlockId,
    resume_edges: &[(BlockId, ValueId)],
) {
    if resume_edges.is_empty() {
        return;
    }
    let ResumeSplitState {
        u_bb,
        unwind_cont_bb,
        leading_phis,
        exn_extracts,
        sel_extracts,
    } = state;

    for orig_exn in exn_extracts {
        let mut words = Vec::with_capacity((resume_edges.len() + 1) * 2);
        words.push(u_bb.raw());
        words.push(orig_exn.raw());
        for &(r_bb, r_exn) in resume_edges {
            words.push(r_bb.raw());
            words.push(r_exn.raw());
        }
        let (ops_start, ops_len) = caller.push_operands(&words);
        let next_iid = caller.insts.len() as u32;
        let phi_vid = caller.alloc_value(next_iid, TypeId::PTR, ValueFlags::NONE);
        replace_all_uses_with(caller, orig_exn, phi_vid);
        let phi = Inst {
            op: Opcode::Phi,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start,
            ops_len,
            result: phi_vid,
        };
        let actual_iid = insert_at_block_top(caller, unwind_cont_bb, phi);
        caller.values[phi_vid.index()].def = actual_iid.raw();
    }

    for (orig_sel, sel_ty) in sel_extracts {
        // Materialize `0` at the top of `callee_entry` (which dominates every `r_bb`).
        let cidx = caller.aux_consts.len() as u32;
        caller.aux_consts.push(ConstData::Int(0));
        let zero_est = caller.insts.len() as u32;
        let zero_vid = caller.alloc_value(zero_est, sel_ty, ValueFlags::CONST);
        let zero_iid = insert_at_block_top(
            caller,
            callee_entry,
            Inst {
                op: Opcode::ConstInt,
                flags: InstFlags::NONE,
                aux: 0,
                ops_start: cidx,
                ops_len: 0,
                result: zero_vid,
            },
        );
        caller.values[zero_vid.index()].def = zero_iid.raw();

        let mut words = Vec::with_capacity((resume_edges.len() + 1) * 2);
        words.push(u_bb.raw());
        words.push(orig_sel.raw());
        for &(r_bb, _) in resume_edges {
            words.push(r_bb.raw());
            words.push(zero_vid.raw());
        }
        let (ops_start, ops_len) = caller.push_operands(&words);
        let next_iid = caller.insts.len() as u32;
        let phi_vid = caller.alloc_value(next_iid, sel_ty, ValueFlags::NONE);
        replace_all_uses_with(caller, orig_sel, phi_vid);
        let phi = Inst {
            op: Opcode::Phi,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start,
            ops_len,
            result: phi_vid,
        };
        let actual_iid = insert_at_block_top(caller, unwind_cont_bb, phi);
        caller.values[phi_vid.index()].def = actual_iid.raw();
    }

    for (orig_phi, phi_ty, call_val) in leading_phis {
        let mut words = Vec::with_capacity((resume_edges.len() + 1) * 2);
        words.push(u_bb.raw());
        words.push(orig_phi.raw());
        for &(r_bb, _) in resume_edges {
            words.push(r_bb.raw());
            words.push(call_val.raw());
        }
        let (ops_start, ops_len) = caller.push_operands(&words);
        let next_iid = caller.insts.len() as u32;
        let phi_vid = caller.alloc_value(next_iid, phi_ty, ValueFlags::NONE);
        replace_all_uses_with(caller, orig_phi, phi_vid);
        let phi = Inst {
            op: Opcode::Phi,
            flags: InstFlags::NONE,
            aux: 0,
            ops_start,
            ops_len,
            result: phi_vid,
        };
        let actual_iid = insert_at_block_top(caller, unwind_cont_bb, phi);
        caller.values[phi_vid.index()].def = actual_iid.raw();
    }
}

/// Returns `true` if `callee`'s entry block has a short guard (`<= 8` live insts) ending
/// in a `Branch` or `Switch` where at least one arm is a trivial 1-inst `Ret` block (e.g.
/// `RestoreOnPending::drop` or `drop_glue<BufKind<Bytes>>` empty-variant early return).
pub(super) fn entry_has_early_ret(callee: &Function) -> bool {
    if callee.blocks.len() < 2 {
        return false;
    }
    let entry = BlockId::new(0);
    let mut count = 0usize;
    let mut last = InstId::INVALID;
    for iid in callee.block_insts(entry) {
        count += 1;
        if count > 8 {
            return false;
        }
        last = iid;
    }
    if !last.is_valid() {
        return false;
    }
    let is_trivial_ret = |bb: BlockId| -> bool {
        if bb.index() >= callee.blocks.len() {
            return false;
        }
        let mut it = callee.block_insts(bb);
        it.next()
            .is_some_and(|first| it.next().is_none() && callee.insts[first.index()].op == Opcode::Return)
    };
    let term = callee.insts[last.index()];
    match term.op {
        Opcode::Branch => {
            let ops = callee.inst_raw_operands(&term);
            ops.len() >= 3
                && ops[1..3]
                    .iter()
                    .any(|&raw_bb| is_trivial_ret(BlockId::new(raw_bb)))
        }
        Opcode::Switch => {
            let ops = callee.inst_raw_operands(&term);
            ops.get(1)
                .is_some_and(|&raw_bb| is_trivial_ret(BlockId::new(raw_bb)))
                || callee
                    .aux_switches
                    .get(term.aux as usize)
                    .is_some_and(|sw| sw.cases.iter().any(|&(_, bb)| is_trivial_ret(bb)))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, Linkage, ModuleBuilder, Opcode, Signature, TypeId, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    use crate::passes::InlinePass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn inlines_resume_callee_into_shared_cleanup_landingpad_with_phi_and_selector() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let pers = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let may_throw = mb.declare_extern(
            "may_throw",
            Signature::new(vec![TypeId::I64], vec![TypeId::I64], CallingConv::C),
        );
        let cleanup_fn = mb.declare_extern(
            "cleanup_flag",
            Signature::new(vec![TypeId::I32, TypeId::I32], vec![], CallingConv::C),
        );
        let lp_pair_ty = TypeId::pair(TypeId::PTR, TypeId::I32).unwrap();

        // Callee with its own cleanup LandingPad + Resume (mirrors `Vec::push_mut` OOM drop).
        let callee_fid = mb.declare_function(
            "push_like",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(callee_fid);
            let x = fb.param(0);
            let b0 = fb.create_block();
            let b_ok = fb.create_block();
            let b_lp = fb.create_block();
            fb.switch_to_block(b0);
            let r = fb
                .invoke(may_throw, &[x], TypeId::I64, b_ok, b_lp, None, None)
                .1
                .unwrap();

            fb.switch_to_block(b_ok);
            fb.ret(&[r]);

            fb.switch_to_block(b_lp);
            let (_, lp) = fb.landingpad(lp_pair_ty, pers, true, vec![]);
            let exn = fb.extract_result(lp, 0);
            let z = fb.const_int(TypeId::I32, 7);
            fb.call(cleanup_fn, &[z, z], TypeId::VOID, None, None);
            fb.resume(exn);
            fb.finish();
        }

        // Caller with TWO invokes sharing a single cleanup landingpad with a drop-flag Phi
        // AND extracting both `lp.0` (exn) and `lp.1` (selector).
        let caller_fid = mb.declare_function(
            "caller_shared_lp",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(caller_fid);
            let x = fb.param(0);
            let b0 = fb.create_block();
            let b1 = fb.create_block();
            let b_done = fb.create_block();
            let b_lp = fb.create_block();
            fb.switch_to_block(b0);
            let f0 = fb.const_int(TypeId::I32, 0);
            let f1 = fb.const_int(TypeId::I32, 1);
            let a = fb
                .invoke(may_throw, &[x], TypeId::I64, b1, b_lp, None, None)
                .1
                .unwrap();

            fb.switch_to_block(b1);
            let b = fb
                .invoke(callee_fid, &[a], TypeId::I64, b_done, b_lp, None, None)
                .1
                .unwrap();

            fb.switch_to_block(b_done);
            fb.ret(&[b]);

            fb.switch_to_block(b_lp);
            let (_, flag_phi) = fb.phi(TypeId::I32, &[(b0, f0), (b1, f1)]);
            let (_, lp) = fb.landingpad(lp_pair_ty, pers, true, vec![]);
            let exn = fb.extract_result(lp, 0);
            let sel = fb.extract_result(lp, 1);
            fb.call(cleanup_fn, &[flag_phi, sel], TypeId::VOID, None, None);
            fb.resume(exn);
            fb.finish();
        }

        let mut m = mb.finish();
        {
            let cf = m.defined_func_mut(callee_fid).unwrap();
            cf.meta.linkage = Linkage::Internal;
            cf.meta.inline_hint = true;
            cf.meta.personality = Some(pers);
            m.defined_func_mut(caller_fid).unwrap().meta.personality = Some(pers);
        }
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_module_pass(InlinePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let caller = m.defined_func(caller_fid).unwrap();
        let still_calls_callee = (0..caller.blocks.len()).any(|bi| {
            caller
                .block_insts(wz_ir::BlockId::from_usize(bi))
                .any(|iid| {
                    let inst = caller.insts[iid.index()];
                    matches!(inst.op, Opcode::Call | Opcode::Invoke)
                        && caller
                            .aux_calls
                            .get(inst.aux as usize)
                            .is_some_and(|cd| cd.target == wz_ir::CallTarget::Direct(callee_fid))
                })
        });
        assert!(
            !still_calls_callee,
            "Resume-containing callee must inline into shared cleanup landingpad with Phi + selector"
        );
    }
}
