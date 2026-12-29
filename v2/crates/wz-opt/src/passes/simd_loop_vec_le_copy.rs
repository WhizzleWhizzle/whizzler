//! Little-endian slice copy & load-pack vectorization helpers for `SimdLoopVecPass`.

use super::*;

// =========================================================================
// Family C: Contiguous Little-Endian Slice-Iterator Copy -> `Memcpy`
// (e.g., `bytes.as_chunks::<2>().0.iter().map(i16::from_le_bytes).take(n).collect()`)
// =========================================================================

pub(super) struct LeSliceCopyPlan {
    ph: BlockId,
    pub(super) hdr: BlockId,
    loop_blocks: Vec<BlockId>,
    elem_bytes: u64,
    init_src: ValueId,
    end_ptr: ValueId,
    init_idx: ValueId,
    idx_phi: ValueId,
    idx_next: ValueId,
    src_phi: ValueId,
    src_next: ValueId,
    /// Distinct pre-merge `src_next` defined in `step_bb` for niche-merge top-tested loops.
    src_next_raw: Option<ValueId>,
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
    /// True when matched by `analyze_le_slice_copy_bottom_tested` (iteration body runs before
    /// `exit_end` test, so `idx_next`/`src_next` — not `idx_phi`/`src_phi` — hold final counts).
    is_bottom_tested: bool,
}

/// Validates that every escaping use of a loop-defined value can be legally wired by
/// `emit_le_slice_copy` — either directly into an exit-block PHI on `(exit_bb, exit_pred)`
/// or via an LCSSA PHI at a single-predecessor exit block dominating the effective use block
/// (`bb` for non-PHIs, incoming `pred` for downstream PHIs).
#[allow(clippy::too_many_arguments)]
fn validate_le_copy_escapes(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &crate::analysis::DomTree,
    loop_set: &FxHashSet<BlockId>,
    loop_defs: &FxHashMap<ValueId, BlockId>,
    exit_end: BlockId,
    end_exit_pred: BlockId,
    end_allowed: &[ValueId],
    take_exit: Option<(BlockId, BlockId, &[ValueId])>,
) -> bool {
    let end_single_pred = cfg_info.preds(exit_end) == [end_exit_pred];
    let take_single_pred = take_exit.is_some_and(|(et, tp, _)| cfg_info.preds(et) == [tp]);
    let can_lcssa_at = |use_bb: BlockId, u: ValueId| -> bool {
        (end_single_pred && dom.dominates(exit_end, use_bb) && end_allowed.contains(&u))
            || take_exit.is_some_and(|(et, _, take_allowed)| {
                take_single_pred && dom.dominates(et, use_bb) && take_allowed.contains(&u)
            })
    };

    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if loop_set.contains(&bb) || !dom.dominates(bb, bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            if inst.op == Opcode::Phi {
                let mut ok = true;
                func.for_each_phi_incoming(&inst, |pred, u| {
                    if !loop_defs.contains_key(&u) || !dom.dominates(pred, pred) {
                        return;
                    }
                    if bb == exit_end && pred == end_exit_pred {
                        if !end_allowed.contains(&u) {
                            ok = false;
                        }
                    } else if let Some((et, tp, take_allowed)) = take_exit
                        && bb == et
                        && pred == tp
                    {
                        if !take_allowed.contains(&u) {
                            ok = false;
                        }
                    } else if loop_set.contains(&pred) || !can_lcssa_at(pred, u) {
                        ok = false;
                    }
                });
                if !ok {
                    return false;
                }
            } else {
                let mut ok = true;
                for_each_inst_value_use(func, &inst, |u| {
                    if loop_defs.contains_key(&u) && !can_lcssa_at(bb, u) {
                        ok = false;
                    }
                });
                if !ok {
                    return false;
                }
            }
        }
    }
    true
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
                return (0..8).contains(&d).then_some(d as u64);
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

pub(super) fn analyze_le_slice_copy(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &crate::analysis::DomTree,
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

    // Verify every escaping use of a loop-defined value is either a direct exit-edge PHI
    // incoming or dominated by a single-pred exit block (`exit_end` or `exit_take`).
    let mut end_allowed = vec![idx_phi, src_phi];
    let mut take_allowed = vec![idx_next, src_next_latch, src_next_raw];
    if let Some(rf) = ran_flag_phi {
        end_allowed.push(rf);
        take_allowed.push(rf);
    }
    let take_exit = take_bound.map(|(_, et, tp)| (et, tp, take_allowed.as_slice()));
    if !validate_le_copy_escapes(
        func,
        cfg_info,
        dom,
        &loop_set,
        &loop_defs,
        exit_end,
        end_exit_pred,
        &end_allowed,
        take_exit,
    ) {
        return None;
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
        src_next_raw: (src_next_raw != src_next_latch).then_some(src_next_raw),
        dst_base,
        iter_slot,
        exit_end,
        end_exit_pred,
        take_bound,
        ran_flag_phi,
        is_bottom_tested: false,
    })
}

/// Matches the rotated bottom-tested 1- or 2-block LE slice copy loop (produced after
/// `cfg_simplify` threads `Option<&[u8; W]>` null checks out of `SpecFromIterNested::from_iter`):
/// - `hdr` has PHIs `(src_phi, idx_phi, optional rem_phi)`, executes the single LE load + store,
///   and either tests `rem == 0 -> exit_take else latch` (2 blocks) or `src_next == end -> exit_end else hdr` (1 block).
/// - `latch` (when 2 blocks) tests `src_next == end -> exit_end else hdr`.
pub(super) fn analyze_le_slice_copy_bottom_tested(
    func: &Function,
    cfg_info: &CfgInfo,
    dom: &crate::analysis::DomTree,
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

    // In a bottom-tested loop, each exit occurs after storing the current element, so only
    // `(idx_next, src_next)` hold the final post-loop count/pointer.
    let allowed = [idx_next, src_next];
    let take_exit = take_bound.map(|(_, et, tp)| (et, tp, allowed.as_slice()));
    if !validate_le_copy_escapes(
        func,
        cfg_info,
        dom,
        &loop_set,
        &loop_defs,
        exit_end,
        latch,
        &allowed,
        take_exit,
    ) {
        return None;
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
        src_next_raw: None,
        dst_base,
        iter_slot,
        exit_end,
        end_exit_pred: latch,
        take_bound,
        ran_flag_phi: None,
        is_bottom_tested: true,
    })
}

pub(super) fn emit_le_slice_copy(func: &mut Function, p: &LeSliceCopyPlan) {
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

    // Wire exit PHIs and any direct or downstream-PHI outside uses.
    let map_end_val = |v: ValueId| -> ValueId {
        if p.is_bottom_tested {
            if v == p.idx_next {
                final_idx
            } else if v == p.src_next {
                final_src
            } else {
                v
            }
        } else if v == p.idx_phi {
            final_idx
        } else if v == p.src_phi {
            final_src
        } else if let (Some(rf), Some(rt)) = (p.ran_flag_phi, ran_true_v)
            && v == rf
        {
            rt
        } else {
            v
        }
    };
    let map_take_val = |v: ValueId| -> ValueId {
        if v == p.idx_next {
            final_idx
        } else if v == p.src_next || p.src_next_raw == Some(v) {
            final_src
        } else if let (Some(rf), Some(rt)) = (p.ran_flag_phi, ran_true_v)
            && v == rf
        {
            rt
        } else {
            v
        }
    };
    let wire_exit = |func: &mut Function,
                     exit_bb: BlockId,
                     orig_pred: BlockId,
                     new_pred: BlockId,
                     map_val: &dyn Fn(ValueId) -> ValueId| {
        let phis: Vec<InstId> = func
            .block_insts(exit_bb)
            .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
            .collect();
        for phi_id in phis {
            let incs = func.phi_incomings(&func.insts[phi_id.index()]);
            if let Some(&(_, orig_v)) = incs.iter().find(|&&(pred, _)| pred == orig_pred) {
                add_phi_incoming(func, phi_id, new_pred, map_val(orig_v));
            }
        }
    };
    wire_exit(func, p.exit_end, p.end_exit_pred, done_end_bb, &map_end_val);
    if let (Some(dt_bb), Some((_, exit_take, take_pred))) = (done_take_bb, p.take_bound) {
        wire_exit(func, exit_take, take_pred, dt_bb, &map_take_val);
    }

    // Insert LCSSA PHIs at single-pred exits for any escaping uses (both non-PHI instructions in
    // blocks dominated by `exit_bb` and downstream PHI incoming edges whose predecessor is
    // dominated by `exit_bb`), scoped per exit block so multi-exit loops never cross-wire.
    func.recompute_cfg();
    let cfg_after = CfgInfo::compute(func);
    let dom_after = crate::analysis::DomTree::compute(func, &cfg_after);
    let mut new_blocks: FxHashSet<BlockId> = [guard_bb, fallback_bb, copy_bb, done_end_bb]
        .into_iter()
        .collect();
    if let Some(dt_bb) = done_take_bb {
        new_blocks.insert(dt_bb);
    }
    let exit_has_only_pair = |exit_bb: BlockId, a: BlockId, b: BlockId| -> bool {
        let preds = cfg_after.preds(exit_bb);
        preds.len() == 2 && preds.contains(&a) && preds.contains(&b)
    };
    let mut direct_targets: Vec<(ValueId, TypeId, BlockId, BlockId, BlockId, ValueId)> = Vec::new();
    if exit_has_only_pair(p.exit_end, p.end_exit_pred, done_end_bb) {
        if p.is_bottom_tested {
            direct_targets.push((p.idx_next, TypeId::I64, p.exit_end, p.end_exit_pred, done_end_bb, final_idx));
            direct_targets.push((p.src_next, TypeId::PTR, p.exit_end, p.end_exit_pred, done_end_bb, final_src));
        } else {
            direct_targets.push((p.idx_phi, TypeId::I64, p.exit_end, p.end_exit_pred, done_end_bb, final_idx));
            direct_targets.push((p.src_phi, TypeId::PTR, p.exit_end, p.end_exit_pred, done_end_bb, final_src));
            if let (Some(rf), Some(rt)) = (p.ran_flag_phi, ran_true_v) {
                direct_targets.push((rf, TypeId::I1, p.exit_end, p.end_exit_pred, done_end_bb, rt));
            }
        }
    }
    if let (Some(dt_bb), Some((_, exit_take, take_pred))) = (done_take_bb, p.take_bound)
        && exit_has_only_pair(exit_take, take_pred, dt_bb)
    {
        direct_targets.push((p.idx_next, TypeId::I64, exit_take, take_pred, dt_bb, final_idx));
        direct_targets.push((p.src_next, TypeId::PTR, exit_take, take_pred, dt_bb, final_src));
        if let Some(raw) = p.src_next_raw {
            direct_targets.push((raw, TypeId::PTR, exit_take, take_pred, dt_bb, final_src));
        }
        if let (Some(rf), Some(rt)) = (p.ran_flag_phi, ran_true_v) {
            direct_targets.push((rf, TypeId::I1, exit_take, take_pred, dt_bb, rt));
        }
    }
    for (orig_v, ty, exit_bb, orig_pred, new_pred, fast_v) in direct_targets {
        let mut inst_users = Vec::new();
        let mut phi_edge_users: Vec<(InstId, BlockId)> = Vec::new();
        for bi in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bi);
            if loop_set.contains(&bb) || new_blocks.contains(&bb) {
                continue;
            }
            let bb_dom = dom_after.dominates(exit_bb, bb);
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    func.for_each_phi_incoming(&inst, |pred, u| {
                        if u == orig_v
                            && !(bb == exit_bb && (pred == orig_pred || pred == new_pred))
                            && dom_after.dominates(exit_bb, pred)
                        {
                            phi_edge_users.push((iid, pred));
                        }
                    });
                } else if bb_dom {
                    let mut uses_it = false;
                    for_each_inst_value_use(func, &inst, |u| {
                        if u == orig_v {
                            uses_it = true;
                        }
                    });
                    if uses_it {
                        inst_users.push(iid);
                    }
                }
            }
        }
        if !inst_users.is_empty() || !phi_edge_users.is_empty() {
            let (_, lcssa_v) =
                insert_phi_at_top(func, exit_bb, ty, &[(orig_pred, orig_v), (new_pred, fast_v)]);
            for iid in inst_users {
                replace_use_in_inst(func, iid, orig_v, lcssa_v);
            }
            let old_raw = orig_v.raw();
            let new_raw = lcssa_v.raw();
            for (pid, target_pred) in phi_edge_users {
                let (start, len) = operand_pool_span(func, &func.insts[pid.index()]);
                let mut i = 0;
                while i + 1 < len {
                    if func.operand_pool[start + i] == target_pred.raw()
                        && func.operand_pool[start + i + 1] == old_raw
                    {
                        func.operand_pool[start + i + 1] = new_raw;
                    }
                    i += 2;
                }
            }
        }
    }
}

