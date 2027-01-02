//! 4x runtime unrolling for innermost invariant strided struct-fill loops
//! (e.g., `alloc::vec::SpecExtendWith` filling 24–64B structs like `Utf8BoundedEntry`).
//!
//! Sharing the original scalar loop for both short counts and the `0..=4`-element
//! tail preserves exact zero-trip, wrap-around, and post-loop IV/exit semantics
//! while letting downstream `SlpVectorizePass` + `LicmPass` pack adjacent struct
//! fields across all four unrolled elements.

use rustc_hash::FxHashSet;
use wz_ir::{
    BlockId, Function, FunctionBuilder, ICmpPred, InstFlags, InstId, Opcode, TypeId, ValueFlags,
    ValueId,
};
use wz_target::{Arch, OptLevel};

use crate::analysis::{CfgInfo, LoopInfo};
use crate::passes::util::{const_int_of, rename_phi_pred, replace_terminator_target};
use crate::pipeline::OptPipelineConfig;

const MIN_STRIDE: u64 = 8;
const MAX_STRIDE: u64 = 64;
const MAX_STORES_PER_ITER: usize = 6;
const MAX_AUX_IVS: usize = 2;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum CountDir {
    Up,
    Down,
}

#[derive(Copy, Clone, Debug)]
struct AuxIv {
    phi_iid: InstId,
    init: ValueId,
    dir: CountDir,
}

#[derive(Copy, Clone, Debug)]
enum StoreVal {
    Invariant(ValueId),
    ConstInt(TypeId, u128),
    ConstZero(TypeId),
}

#[derive(Copy, Clone, Debug)]
struct StridedStore {
    off: u64,
    val: StoreVal,
    align: u32,
}

pub(super) struct StructFillUnroll4Plan {
    preheader: BlockId,
    header: BlockId,
    is_bottom_tested: bool,
    ptr_phi_iid: InstId,
    ptr_init: ValueId,
    stride: u64,
    cnt_phi_iid: InstId,
    cnt_init: ValueId,
    limit: ValueId,
    cnt_dir: CountDir,
    aux_ivs: Vec<AuxIv>,
    stores: Vec<StridedStore>,
}

pub(super) fn eligible(f: &Function, cfg: &OptPipelineConfig) -> bool {
    cfg.level == OptLevel::Aggressive
        && !crate::optimize_for_size(cfg.level)
        && matches!(cfg.target.target.arch, Arch::AArch64 | Arch::X86_64)
        && cfg.target.target.pointer_bytes() == 8
        && !f.meta.cold
}

fn def_inst_in_set(func: &Function, v: ValueId, set: &FxHashSet<BlockId>) -> Option<(InstId, BlockId)> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let iid = InstId::new(meta.def);
    let bb = func.inst_links.get(iid.index())?.block;
    if bb.is_valid() && set.contains(&bb) {
        Some((iid, bb))
    } else {
        None
    }
}

fn is_loop_invariant(func: &Function, v: ValueId, loop_set: &FxHashSet<BlockId>) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let iid = InstId::new(meta.def);
    func.inst_links
        .get(iid.index())
        .is_some_and(|l| l.block.is_valid() && !loop_set.contains(&l.block))
}

fn extract_unit_step_i64(func: &Function, phi_val: ValueId, back_val: ValueId, body: BlockId) -> Option<(InstId, CountDir)> {
    if func.value_type(phi_val) != Some(TypeId::I64) {
        return None;
    }
    let meta = func.value_meta(back_val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let iid = InstId::new(meta.def);
    if func.inst_links.get(iid.index())?.block != body {
        return None;
    }
    let inst = func.insts[iid.index()];
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return None;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    match inst.op {
        Opcode::Add => {
            let step = if a == phi_val {
                const_int_of(func, b).map(|(c, _)| c as u64)
            } else if b == phi_val {
                const_int_of(func, a).map(|(c, _)| c as u64)
            } else {
                None
            }?;
            match step {
                1 => Some((iid, CountDir::Up)),
                u64::MAX => Some((iid, CountDir::Down)),
                _ => None,
            }
        }
        Opcode::Sub if a == phi_val => {
            let step = const_int_of(func, b).map(|(c, _)| c as u64)?;
            match step {
                1 => Some((iid, CountDir::Down)),
                u64::MAX => Some((iid, CountDir::Up)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn extract_ptr_step(func: &Function, phi_val: ValueId, back_val: ValueId, body: BlockId) -> Option<(InstId, u64)> {
    if func.value_type(phi_val) != Some(TypeId::PTR) {
        return None;
    }
    let meta = func.value_meta(back_val)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let iid = InstId::new(meta.def);
    if func.inst_links.get(iid.index())?.block != body {
        return None;
    }
    let inst = func.insts[iid.index()];
    if inst.op != Opcode::PtrOffset {
        return None;
    }
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 || ValueId::new(ops[0]) != phi_val {
        return None;
    }
    let (raw, bits) = const_int_of(func, ValueId::new(ops[1]))?;
    let signed = crate::passes::util::sign_extend_bits(raw, bits);
    let stride = u64::try_from(signed).ok()?;
    (MIN_STRIDE..=MAX_STRIDE).contains(&stride).then_some((iid, stride))
}

fn resolve_ptr_offset_from(func: &Function, mut ptr: ValueId, root: ValueId, loop_set: &FxHashSet<BlockId>) -> Option<u64> {
    let mut total: i128 = 0;
    for _ in 0..4 {
        if ptr == root {
            return u64::try_from(total).ok();
        }
        let (iid, _) = def_inst_in_set(func, ptr, loop_set)?;
        let inst = func.insts[iid.index()];
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::Bitcast if !ops.is_empty() => ptr = ValueId::new(ops[0]),
            Opcode::PtrOffset if ops.len() >= 2 => {
                let (raw, bits) = const_int_of(func, ValueId::new(ops[1]))?;
                let delta = crate::passes::util::sign_extend_bits(raw, bits);
                total = total.checked_add(delta)?;
                ptr = ValueId::new(ops[0]);
            }
            _ => return None,
        }
    }
    None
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

fn swap_pred(p: ICmpPred) -> ICmpPred {
    match p {
        ICmpPred::Eq => ICmpPred::Eq,
        ICmpPred::Ne => ICmpPred::Ne,
        ICmpPred::Slt => ICmpPred::Sgt,
        ICmpPred::Sle => ICmpPred::Sge,
        ICmpPred::Sgt => ICmpPred::Slt,
        ICmpPred::Sge => ICmpPred::Sle,
        ICmpPred::Ult => ICmpPred::Ugt,
        ICmpPred::Ule => ICmpPred::Uge,
        ICmpPred::Ugt => ICmpPred::Ult,
        ICmpPred::Uge => ICmpPred::Ule,
    }
}

fn normalize_continue_cmp(
    pred: ICmpPred,
    lhs: ValueId,
    rhs: ValueId,
    continue_on_true: bool,
    cand_a: ValueId,
    cand_b: ValueId,
    dir: CountDir,
) -> Option<ValueId> {
    let eff = if continue_on_true { pred } else { invert_pred(pred) };
    let (iv_side, limit, p) = if lhs == cand_a || lhs == cand_b {
        (lhs, rhs, eff)
    } else if rhs == cand_a || rhs == cand_b {
        (rhs, lhs, swap_pred(eff))
    } else {
        return None;
    };
    let _ = iv_side;
    let ok = match dir {
        CountDir::Up => matches!(p, ICmpPred::Ult | ICmpPred::Ne),
        CountDir::Down => matches!(p, ICmpPred::Ugt | ICmpPred::Ne),
    };
    ok.then_some(limit)
}

pub(super) fn plan_struct_fill_unroll4(
    func: &Function,
    cfg: &CfgInfo,
    lp: &LoopInfo,
) -> Option<StructFillUnroll4Plan> {
    if !lp.children.is_empty() || lp.latches.len() != 1 || lp.blocks.len() > 2 {
        return None;
    }
    let header = lp.header;
    let latch = lp.latches[0];
    if func.blocks[header.index()].cold
        || func.blocks[header.index()].region.is_valid()
        || func.blocks[latch.index()].cold
        || func.blocks[latch.index()].region.is_valid()
    {
        return None;
    }

    let hdr_preds = cfg.preds(header);
    if hdr_preds.len() != 2 || !hdr_preds.contains(&latch) {
        return None;
    }
    let preheader = hdr_preds.iter().copied().find(|&p| p != latch)?;
    if preheader == header || lp.blocks.contains(&preheader) {
        return None;
    }
    let pre_term_id = func.blocks[preheader.index()].last_inst;
    if !pre_term_id.is_valid() {
        return None;
    }
    let pre_term = func.insts[pre_term_id.index()];
    if !matches!(pre_term.op, Opcode::Jump | Opcode::Branch) {
        return None;
    }
    if func
        .terminator_succs(&pre_term)
        .into_iter()
        .filter(|&s| s == header)
        .count()
        != 1
    {
        return None;
    }

    let is_bottom_tested = lp.blocks.len() == 1;
    let body = latch;
    if !is_bottom_tested {
        if latch == header || cfg.preds(body) != [header] {
            return None;
        }
        let body_term = func.insts[func.blocks[body.index()].last_inst.index()];
        if body_term.op != Opcode::Jump || func.terminator_succs(&body_term) != [header] {
            return None;
        }
    }

    // Identify the loop-continuing branch and its ICmp condition.
    let cmp_bb = if is_bottom_tested { body } else { header };
    let cmp_term_id = func.blocks[cmp_bb.index()].last_inst;
    if !cmp_term_id.is_valid() {
        return None;
    }
    let cmp_term = func.insts[cmp_term_id.index()];
    if cmp_term.op != Opcode::Branch {
        return None;
    }
    let b_ops = func.inst_raw_operands(&cmp_term);
    if b_ops.len() < 3 {
        return None;
    }
    let cond_v = ValueId::new(b_ops[0]);
    let t_bb = BlockId::new(b_ops[1]);
    let f_bb = BlockId::new(b_ops[2]);
    let cont_target = if is_bottom_tested { header } else { body };
    let continue_on_true = if t_bb == cont_target && f_bb != cont_target && !lp.blocks.contains(&f_bb) {
        true
    } else if f_bb == cont_target && t_bb != cont_target && !lp.blocks.contains(&t_bb) {
        false
    } else {
        return None;
    };

    let loop_set: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let (cmp_iid, cmp_def_bb) = def_inst_in_set(func, cond_v, &loop_set)?;
    if cmp_def_bb != cmp_bb {
        return None;
    }
    let cmp_inst = func.insts[cmp_iid.index()];
    if cmp_inst.op != Opcode::ICmp {
        return None;
    }
    let cmp_pred = ICmpPred::from_u16(cmp_inst.aux)?;
    let cmp_ops = func.inst_raw_operands(&cmp_inst);
    if cmp_ops.len() < 2 {
        return None;
    }
    let (cmp_lhs, cmp_rhs) = (ValueId::new(cmp_ops[0]), ValueId::new(cmp_ops[1]));

    // Classify all Phis in `header`.
    let mut ptr_iv: Option<(InstId, ValueId, ValueId, InstId, ValueId, u64)> = None;
    let mut cnt_iv: Option<(InstId, ValueId, ValueId, InstId, ValueId, CountDir, ValueId)> = None;
    let mut aux_ivs: Vec<(AuxIv, ValueId, InstId, ValueId)> = Vec::new();
    let mut iv_step_insts: FxHashSet<InstId> = FxHashSet::default();
    let mut non_ptr_iv_vals: FxHashSet<ValueId> = FxHashSet::default();

    for iid in func.block_insts(header) {
        let inst = func.insts[iid.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let incs = func.phi_incomings(&inst);
        if incs.len() != 2 {
            return None;
        }
        let init_v = incs.iter().find(|&&(b, _)| b == preheader)?.1;
        let back_v = incs.iter().find(|&&(b, _)| b == latch)?.1;
        if !is_loop_invariant(func, init_v, &loop_set) {
            return None;
        }
        if let Some((step_iid, stride)) = extract_ptr_step(func, inst.result, back_v, body) {
            if ptr_iv.is_some() {
                return None;
            }
            ptr_iv = Some((iid, inst.result, init_v, step_iid, back_v, stride));
            iv_step_insts.insert(step_iid);
            continue;
        }
        if let Some((step_iid, dir)) = extract_unit_step_i64(func, inst.result, back_v, body) {
            let cmp_cand_b = if is_bottom_tested { back_v } else { inst.result };
            if cnt_iv.is_none()
                && let Some(limit) = normalize_continue_cmp(
                    cmp_pred,
                    cmp_lhs,
                    cmp_rhs,
                    continue_on_true,
                    inst.result,
                    cmp_cand_b,
                    dir,
                )
                && is_loop_invariant(func, limit, &loop_set)
            {
                cnt_iv = Some((iid, inst.result, init_v, step_iid, back_v, dir, limit));
                iv_step_insts.insert(step_iid);
                non_ptr_iv_vals.insert(inst.result);
                non_ptr_iv_vals.insert(back_v);
                continue;
            }
            if aux_ivs.len() >= MAX_AUX_IVS {
                return None;
            }
            aux_ivs.push((
                AuxIv {
                    phi_iid: iid,
                    init: init_v,
                    dir,
                },
                inst.result,
                step_iid,
                back_v,
            ));
            iv_step_insts.insert(step_iid);
            non_ptr_iv_vals.insert(inst.result);
            non_ptr_iv_vals.insert(back_v);
            continue;
        }
        return None;
    }

    let (ptr_phi_iid, ptr_phi_val, ptr_init, _, _, stride) = ptr_iv?;
    let (cnt_phi_iid, _, cnt_init, _, _, cnt_dir, limit) = cnt_iv?;

    // Validate all instructions in the loop and collect stores.
    let mut stores: Vec<StridedStore> = Vec::new();
    let mut allowed_in_loop_vals: FxHashSet<ValueId> = FxHashSet::default();
    allowed_in_loop_vals.insert(ptr_phi_val);
    let (_, _, _, _, ptr_back_val, _) = ptr_iv.unwrap();
    allowed_in_loop_vals.insert(ptr_back_val);
    allowed_in_loop_vals.extend(non_ptr_iv_vals.iter().copied());

    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                if bb != header {
                    return None;
                }
                continue;
            }
            if iid == cmp_iid || iid == cmp_term_id || iv_step_insts.contains(&iid) {
                continue;
            }
            if !is_bottom_tested && bb == header {
                if !matches!(inst.op, Opcode::ConstInt | Opcode::ConstZero) {
                    return None;
                }
                continue;
            }
            match inst.op {
                Opcode::Jump if !is_bottom_tested && bb == body => {}
                Opcode::ConstInt | Opcode::ConstZero => {}
                Opcode::PtrOffset | Opcode::Bitcast => {
                    // Only address derivations rooted at `ptr_phi_val` are allowed.
                    resolve_ptr_offset_from(func, inst.result, ptr_phi_val, &loop_set)?;
                }
                Opcode::Store => {
                    if inst.flags.contains(InstFlags::VOLATILE)
                        || stores.len() >= MAX_STORES_PER_ITER
                    {
                        return None;
                    }
                    let ops = func.inst_raw_operands(&inst);
                    if ops.len() < 3 {
                        return None;
                    }
                    let dst_ptr = ValueId::new(ops[0]);
                    let val_v = ValueId::new(ops[1]);
                    let align = ops[2].max(1);
                    let vty = func.value_type(val_v)?;
                    let vsz = u64::from(vty.byte_size(8)?);
                    let off = resolve_ptr_offset_from(func, dst_ptr, ptr_phi_val, &loop_set)?;
                    if off.checked_add(vsz)? > stride {
                        return None;
                    }
                    if non_ptr_iv_vals.contains(&val_v)
                        || val_v == ptr_phi_val
                        || val_v == ptr_back_val
                    {
                        return None;
                    }
                    let sv = if is_loop_invariant(func, val_v, &loop_set) {
                        StoreVal::Invariant(val_v)
                    } else if let Some((diid, _)) = def_inst_in_set(func, val_v, &loop_set) {
                        match func.insts[diid.index()].op {
                            Opcode::ConstZero => StoreVal::ConstZero(vty),
                            Opcode::ConstInt => {
                                let (raw, _) = const_int_of(func, val_v)?;
                                StoreVal::ConstInt(vty, raw)
                            }
                            _ => return None,
                        }
                    } else {
                        return None;
                    };
                    stores.push(StridedStore { off, val: sv, align });
                }
                _ => return None,
            }
        }
    }
    if stores.is_empty() {
        return None;
    }

    // Ensure no non-IV instruction defined inside the loop escapes outside the loop.
    let mut non_iv_defs: FxHashSet<ValueId> = FxHashSet::default();
    for &bb in &lp.blocks {
        for iid in func.block_insts(bb) {
            let r = func.insts[iid.index()].result;
            if r.is_valid() && !allowed_in_loop_vals.contains(&r) {
                non_iv_defs.insert(r);
            }
        }
    }
    if !non_iv_defs.is_empty() {
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if loop_set.contains(&bb) {
                continue;
            }
            for iid in func.block_insts(bb) {
                let mut escapes = false;
                crate::passes::util::for_each_inst_value_use(func, &func.insts[iid.index()], |v| {
                    if non_iv_defs.contains(&v) {
                        escapes = true;
                    }
                });
                if escapes {
                    return None;
                }
            }
        }
    }

    Some(StructFillUnroll4Plan {
        preheader,
        header,
        is_bottom_tested,
        ptr_phi_iid,
        ptr_init,
        stride,
        cnt_phi_iid,
        cnt_init,
        limit,
        cnt_dir,
        aux_ivs: aux_ivs.into_iter().map(|(a, _, _, _)| a).collect(),
        stores,
    })
}

pub(super) fn lower_struct_fill_unroll4(func: &mut Function, plan: StructFillUnroll4Plan) {
    let mut b = FunctionBuilder::new(func);
    let guard_bb = b.create_block();
    let bulk_pre = b.create_block();
    let bulk_body = b.create_block();

    // `guard_bb`: check `init < limit` (or `init > limit`) and `rem >= min_rem`.
    b.switch_to_block(guard_bb);
    let (in_order, rem) = match plan.cnt_dir {
        CountDir::Up => (
            b.icmp(ICmpPred::Ult, plan.cnt_init, plan.limit),
            b.sub(plan.limit, plan.cnt_init),
        ),
        CountDir::Down => (
            b.icmp(ICmpPred::Ugt, plan.cnt_init, plan.limit),
            b.sub(plan.cnt_init, plan.limit),
        ),
    };
    let min_rem = if plan.is_bottom_tested { 5u128 } else { 4u128 };
    let c_min = b.const_int(TypeId::I64, min_rem);
    let enough = b.icmp(ICmpPred::Uge, rem, c_min);
    let enter_bulk = b.binop(Opcode::And, InstFlags::NONE, in_order, enough);
    b.branch(enter_bulk, bulk_pre, plan.header);

    // `bulk_pre`: compute `bulk_elems` (multiple of 4, leaving `>= 1` tail iter for bottom-tested)
    // and post-bulk IV values for `cnt` and all `aux` IVs so `bulk_body` only updates `ptr` & `rem`.
    b.switch_to_block(bulk_pre);
    let c_mask = b.const_int(TypeId::I64, u128::from(!3u64));
    let rem_for_bulk = if plan.is_bottom_tested {
        let c1 = b.const_int(TypeId::I64, 1);
        b.sub(rem, c1)
    } else {
        rem
    };
    let bulk_elems = b.binop(Opcode::And, InstFlags::NONE, rem_for_bulk, c_mask);
    let cnt_after = match plan.cnt_dir {
        CountDir::Up => b.add(plan.cnt_init, bulk_elems),
        CountDir::Down => b.sub(plan.cnt_init, bulk_elems),
    };
    let mut aux_afters: Vec<(InstId, ValueId)> = Vec::with_capacity(plan.aux_ivs.len());
    for aux in &plan.aux_ivs {
        let after = match aux.dir {
            CountDir::Up => b.add(aux.init, bulk_elems),
            CountDir::Down => b.sub(aux.init, bulk_elems),
        };
        aux_afters.push((aux.phi_iid, after));
    }
    let resolved_vals: Vec<ValueId> = plan
        .stores
        .iter()
        .map(|st| match st.val {
            StoreVal::Invariant(v) => v,
            StoreVal::ConstInt(ty, raw) => b.const_int(ty, raw),
            StoreVal::ConstZero(ty) => b.const_zero(ty),
        })
        .collect();
    let c_zero = b.const_int(TypeId::I64, 0);
    let c_step4 = b.const_int(TypeId::I64, 4);
    let c_stride4 = b.const_int(TypeId::I64, u128::from(plan.stride * 4));
    b.jump(bulk_body);

    // `bulk_body`: emit 4 consecutive elements per iteration, then step `ptr += 4*stride`, `rem -= 4`.
    b.switch_to_block(bulk_body);
    let (b_ptr_phi, b_ptr) = b.phi(TypeId::PTR, &[(bulk_pre, plan.ptr_init)]);
    let (b_rem_phi, b_rem) = b.phi(TypeId::I64, &[(bulk_pre, bulk_elems)]);
    for unroll_idx in 0..4u64 {
        let elem_base = unroll_idx * plan.stride;
        for (st, &val) in plan.stores.iter().zip(resolved_vals.iter()) {
            let total_off = elem_base + st.off;
            let dst = if total_off == 0 {
                b_ptr
            } else {
                let c_off = b.const_int(TypeId::I64, u128::from(total_off));
                b.ptr_offset(b_ptr, c_off)
            };
            b.store(dst, val, st.align);
        }
    }
    let b_ptr_next = b.ptr_offset(b_ptr, c_stride4);
    let b_rem_next = b.sub(b_rem, c_step4);
    b.add_phi_incoming(b_ptr_phi, bulk_body, b_ptr_next);
    b.add_phi_incoming(b_rem_phi, bulk_body, b_rem_next);
    let more = b.icmp(ICmpPred::Ne, b_rem_next, c_zero);
    b.branch(more, bulk_body, plan.header);

    // Rewire `preheader -> guard_bb` and update `header` Phis.
    b.add_phi_incoming(plan.ptr_phi_iid, bulk_body, b_ptr_next);
    b.add_phi_incoming(plan.cnt_phi_iid, bulk_body, cnt_after);
    for (phi_iid, after) in aux_afters {
        b.add_phi_incoming(phi_iid, bulk_body, after);
    }
    b.finish();

    replace_terminator_target(func, plan.preheader, plan.header, guard_bb);
    rename_phi_pred(func, plan.header, plan.preheader, guard_bb);
}

#[cfg(test)]
mod tests {
    use wz_ir::{CallingConv, ICmpPred, InterpConfig, InterpValue, ModuleBuilder, Opcode, TypeId};
    use wz_target::{OptLevel, TargetSpec};

    use crate::fuzz::diff_check_pass;
    use crate::passes::FillMemsetPass;
    use crate::pipeline::OptPipelineConfig;

    fn build_struct32_bottom_tested_fixture(target: TargetSpec) -> (wz_ir::Module, wz_ir::FuncId) {
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "fill_struct32",
            vec![TypeId::I64, TypeId::I32, TypeId::I16],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let mut fb = mb.build_function(fid);
        let n = fb.param(0);
        let tag32 = fb.param(1);
        let tag16 = fb.param(2);
        let buf = fb.create_slot(32 * 20, 8);
        let [entry, pre, hdr, exit] = [(); 4].map(|_| fb.create_block());

        fb.switch_to_block(entry);
        let base = fb.addr_of_slot(buf);
        let z8 = fb.const_int(TypeId::I8, 0);
        let sz = fb.const_int(TypeId::I64, 32 * 20);
        fb.memset(base, z8, sz, 8, false);
        let c1 = fb.const_int(TypeId::I64, 1);
        let ok = fb.icmp(ICmpPred::Ugt, n, c1);
        let zero64 = fb.const_int(TypeId::I64, 0);
        let off24 = fb.const_int(TypeId::I64, 24);
        let off28 = fb.const_int(TypeId::I64, 28);
        fb.branch(ok, pre, exit);

        fb.switch_to_block(pre);
        let w0 = fb.const_int(TypeId::I64, 0x1122_3344_5566_7788);
        let w1 = fb.const_int(TypeId::I64, 0x99aa_bbcc_ddee_ff00);
        let off8 = fb.const_int(TypeId::I64, 8);
        let off16 = fb.const_int(TypeId::I64, 16);
        let stride = fb.const_int(TypeId::I64, 32);
        fb.jump(hdr);

        fb.switch_to_block(hdr);
        let (cnt_phi, cnt) = fb.phi(TypeId::I64, &[(pre, c1)]);
        let (ptr_phi, ptr) = fb.phi(TypeId::PTR, &[(pre, base)]);
        let (len_phi, len) = fb.phi(TypeId::I64, &[(pre, zero64)]);
        fb.store(ptr, w0, 8);
        let p8 = fb.ptr_offset(ptr, off8);
        fb.store(p8, w1, 8);
        let p16 = fb.ptr_offset(ptr, off16);
        fb.store(p16, zero64, 8);
        let p24 = fb.ptr_offset(ptr, off24);
        fb.store(p24, tag32, 4);
        let p28 = fb.ptr_offset(ptr, off28);
        fb.store(p28, tag16, 2);
        let ptr_next = fb.ptr_offset(ptr, stride);
        let len_next = fb.add(len, c1);
        let cnt_next = fb.add(cnt, c1);
        fb.add_phi_incoming(cnt_phi, hdr, cnt_next);
        fb.add_phi_incoming(ptr_phi, hdr, ptr_next);
        fb.add_phi_incoming(len_phi, hdr, len_next);
        let more = fb.icmp(ICmpPred::Ult, cnt_next, n);
        fb.branch(more, hdr, exit);

        fb.switch_to_block(exit);
        let (_, final_len) = fb.phi(TypeId::I64, &[(entry, zero64), (hdr, len_next)]);
        // Checksum first, middle, and last written elements to verify all offsets & tail.
        let mut acc = final_len;
        for elem in [0u64, 3, 4, 8, 16] {
            let e_off = fb.const_int(TypeId::I64, u128::from(elem * 32));
            let ep = fb.ptr_offset(base, e_off);
            let lw0 = fb.load(ep, TypeId::I64, 8);
            let p24e = fb.ptr_offset(ep, off24);
            let lt32 = fb.load(p24e, TypeId::I32, 4);
            let lt32_64 = fb.cast(Opcode::ZExt, lt32, TypeId::I64);
            let p28e = fb.ptr_offset(ep, off28);
            let lt16 = fb.load(p28e, TypeId::I16, 2);
            let lt16_64 = fb.cast(Opcode::ZExt, lt16, TypeId::I64);
            let t1 = fb.add(lw0, lt32_64);
            let t2 = fb.add(t1, lt16_64);
            acc = fb.add(acc, t2);
        }
        fb.ret(&[acc]);
        fb.finish();
        (mb.finish(), fid)
    }

    #[test]
    fn unrolls_bottom_tested_32b_struct_fill_4x_and_matches_interp() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let (module, fid) = build_struct32_bottom_tested_fixture(target);
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut after_mod = None;
        for n in [0i64, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 17, 18] {
            after_mod = Some(
                diff_check_pass(
                    &module,
                    &FillMemsetPass,
                    fid,
                    &[
                        InterpValue::i64(n),
                        InterpValue::i32(0x1234_5678),
                        InterpValue::int(0x4321, 16),
                    ],
                    cfg.clone(),
                    InterpConfig::default(),
                )
                .unwrap(),
            );
        }
        let after = after_mod.unwrap();
        let f = after.defined_func(fid).unwrap();
        let total_stores: usize = (0..f.blocks.len())
            .flat_map(|bi| f.block_insts(wz_ir::BlockId::from_usize(bi)))
            .filter(|&iid| f.insts[iid.index()].op == Opcode::Store)
            .count();
        assert_eq!(total_stores, 25, "expected 20 unrolled bulk stores + 5 scalar tail stores");
    }
}
