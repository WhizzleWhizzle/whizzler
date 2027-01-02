//! SIMD vectorizer for idempotent boolean byte-predicate reductions:
//! `acc = acc | pred(b)` (any-byte match) and `acc = acc & pred(b)` (all-byte match),
//! such as `http::HeaderValue::to_str()`'s `bad |= ((b - 0x20) >u 0x5E) & (b != 9)`.
//!
//! Because bitwise OR/AND is idempotent (`x | x == x`, `x & x == x`), any slice of
//! `len >= 16` finishes with a single overlapping load at `base + (len - 16)` and
//! zero scalar remainder iterations.

use super::*;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(super) enum BoolRedOp {
    Or,
    And,
}

pub(super) struct BoolByteReductionPlan {
    shape: LoopShape,
    outside_pred: BlockId,
    pub(super) hdr: BlockId,
    exit_bb: BlockId,
    iv_kind: ReductionIvKind,
    iv_ty: TypeId,
    acc_phi_id: InstId,
    acc_phi: ValueId,
    acc_ty: TypeId,
    acc_init: ValueId,
    acc_next: ValueId,
    ptr_base: ValueId,
    const_byte_off: i64,
    addr_ext: AddrIndexExt,
    op: BoolRedOp,
    pred: BytePred,
}

/// Reduces a boolean `Select(cond, t, f)` where `t`/`f` are optional constants (`Some(true/false)`)
/// or sub-predicates into a `BytePred`.
fn fold_bool_select(
    cond: BytePred,
    t: Result<bool, BytePred>,
    f: Result<bool, BytePred>,
) -> Option<BytePred> {
    match (t, f) {
        (Ok(true), Ok(false)) => Some(cond),
        (Ok(false), Ok(true)) => Some(BytePred::Not(Box::new(cond))),
        (Ok(true), Err(fp)) => Some(BytePred::BinOp {
            op: Opcode::Or,
            lhs: Box::new(cond),
            rhs: Box::new(fp),
        }),
        (Err(tp), Ok(false)) => Some(BytePred::BinOp {
            op: Opcode::And,
            lhs: Box::new(cond),
            rhs: Box::new(tp),
        }),
        (Ok(false), Err(fp)) => Some(BytePred::BinOp {
            op: Opcode::And,
            lhs: Box::new(BytePred::Not(Box::new(cond))),
            rhs: Box::new(fp),
        }),
        (Err(tp), Ok(true)) => Some(BytePred::BinOp {
            op: Opcode::Or,
            lhs: Box::new(BytePred::Not(Box::new(cond))),
            rhs: Box::new(tp),
        }),
        (Err(tp), Err(fp)) => Some(BytePred::BinOp {
            op: Opcode::Or,
            lhs: Box::new(BytePred::BinOp {
                op: Opcode::And,
                lhs: Box::new(cond.clone()),
                rhs: Box::new(tp),
            }),
            rhs: Box::new(BytePred::BinOp {
                op: Opcode::And,
                lhs: Box::new(BytePred::Not(Box::new(cond))),
                rhs: Box::new(fp),
            }),
        }),
        (Ok(_), Ok(_)) => None,
    }
}

/// Matches a `{0, 1}`-valued `I8` boolean byte-predicate expression produced by Rust's `bool` ABI
/// (`ZExt(I1 -> I8)`, `And`/`Or`/`Xor`, `Xor(_, 1)`, and `Select(I1, t, f)`).
fn match_bool_byte_pred_i8(
    func: &Function,
    v: ValueId,
    loaded_byte: ValueId,
    body_bb: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
    depth: u32,
) -> Option<BytePred> {
    if depth > 8 || func.value_type(v) != Some(TypeId::I8) {
        return None;
    }
    let id = defining_inst_id(func, v)?;
    if func.inst_links[id.index()].block != body_bb {
        return None;
    }
    let inst = func.insts[id.index()];
    let ops = func.inst_raw_operands(&inst);
    match inst.op {
        Opcode::ZExt if ops.len() == 1 => {
            let src = ValueId::new(ops[0]);
            if func.value_type(src) == Some(TypeId::I1) {
                match_bool_byte_pred(func, src, loaded_byte, body_bb, loop_blocks, depth + 1)
            } else {
                None
            }
        }
        Opcode::Xor if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            if const_int_of(func, b).is_some_and(|(c, _)| c == 1) {
                let inner =
                    match_bool_byte_pred_i8(func, a, loaded_byte, body_bb, loop_blocks, depth + 1)?;
                return Some(BytePred::Not(Box::new(inner)));
            }
            if const_int_of(func, a).is_some_and(|(c, _)| c == 1) {
                let inner =
                    match_bool_byte_pred_i8(func, b, loaded_byte, body_bb, loop_blocks, depth + 1)?;
                return Some(BytePred::Not(Box::new(inner)));
            }
            let lhs =
                match_bool_byte_pred_i8(func, a, loaded_byte, body_bb, loop_blocks, depth + 1)?;
            let rhs =
                match_bool_byte_pred_i8(func, b, loaded_byte, body_bb, loop_blocks, depth + 1)?;
            Some(BytePred::BinOp {
                op: Opcode::Xor,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            })
        }
        Opcode::And | Opcode::Or if ops.len() >= 2 => {
            let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
            let lhs =
                match_bool_byte_pred_i8(func, a, loaded_byte, body_bb, loop_blocks, depth + 1)?;
            let rhs =
                match_bool_byte_pred_i8(func, b, loaded_byte, body_bb, loop_blocks, depth + 1)?;
            Some(BytePred::BinOp {
                op: inst.op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            })
        }
        Opcode::Select if ops.len() >= 3 => {
            let cond = match_bool_byte_pred(
                func,
                ValueId::new(ops[0]),
                loaded_byte,
                body_bb,
                loop_blocks,
                depth + 1,
            )?;
            let arm = |val: ValueId| -> Option<Result<bool, BytePred>> {
                if let Some((c, _)) = const_int_of(func, val) {
                    return match c {
                        0 => Some(Ok(false)),
                        1 => Some(Ok(true)),
                        _ => None,
                    };
                }
                match_bool_byte_pred_i8(func, val, loaded_byte, body_bb, loop_blocks, depth + 1)
                    .map(Err)
            };
            fold_bool_select(cond, arm(ValueId::new(ops[1]))?, arm(ValueId::new(ops[2]))?)
        }
        _ => None,
    }
}

/// Extends `match_byte_pred` with widened range checks (`(zext(b) - c1) <pred> c2`
/// where `c1 + c2 <= 255`), `Select`, `Trunc(I8 -> I1)`, and `Xor(pred, true)` negation.
fn match_bool_byte_pred(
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
        Opcode::Trunc if ops.len() == 1 => match_bool_byte_pred_i8(
            func,
            ValueId::new(ops[0]),
            loaded_byte,
            body_bb,
            loop_blocks,
            depth + 1,
        ),
        Opcode::Select if ops.len() >= 3 => {
            let cond = match_bool_byte_pred(
                func,
                ValueId::new(ops[0]),
                loaded_byte,
                body_bb,
                loop_blocks,
                depth + 1,
            )?;
            let arm = |val: ValueId| -> Option<Result<bool, BytePred>> {
                if let Some((c, _)) = const_int_of(func, val) {
                    return match c & 1 {
                        0 => Some(Ok(false)),
                        _ => Some(Ok(true)),
                    };
                }
                match_bool_byte_pred(func, val, loaded_byte, body_bb, loop_blocks, depth + 1)
                    .map(Err)
            };
            fold_bool_select(cond, arm(ValueId::new(ops[1]))?, arm(ValueId::new(ops[2]))?)
        }
        Opcode::Not if ops.len() == 1 => {
            let inner = match_bool_byte_pred(
                func,
                ValueId::new(ops[0]),
                loaded_byte,
                body_bb,
                loop_blocks,
                depth + 1,
            )?;
            Some(BytePred::Not(Box::new(inner)))
        }
        Opcode::Xor if ops.len() >= 2 => {
            let a = ValueId::new(ops[0]);
            let b = ValueId::new(ops[1]);
            if const_int_of(func, b).is_some_and(|(c, _)| c == 1) {
                let inner = match_bool_byte_pred(func, a, loaded_byte, body_bb, loop_blocks, depth + 1)?;
                return Some(BytePred::Not(Box::new(inner)));
            }
            if const_int_of(func, a).is_some_and(|(c, _)| c == 1) {
                let inner = match_bool_byte_pred(func, b, loaded_byte, body_bb, loop_blocks, depth + 1)?;
                return Some(BytePred::Not(Box::new(inner)));
            }
            let lhs = match_bool_byte_pred(func, a, loaded_byte, body_bb, loop_blocks, depth + 1)?;
            let rhs = match_bool_byte_pred(func, b, loaded_byte, body_bb, loop_blocks, depth + 1)?;
            Some(BytePred::BinOp {
                op: Opcode::Xor,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            })
        }
        Opcode::And | Opcode::Or if ops.len() >= 2 => {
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
            let lhs = match_bool_byte_pred(func, a, loaded_byte, body_bb, loop_blocks, depth + 1)?;
            let rhs = match_bool_byte_pred(func, b, loaded_byte, body_bb, loop_blocks, depth + 1)?;
            Some(BytePred::BinOp {
                op: inst.op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            })
        }
        Opcode::ICmp if ops.len() >= 2 => {
            if let Some(p) = match_byte_pred(func, v, loaded_byte, body_bb, loop_blocks, depth) {
                return Some(p);
            }
            match_widened_sub_range_icmp(func, &inst, loaded_byte, body_bb, loop_blocks)
        }
        _ => match_byte_pred(func, v, loaded_byte, body_bb, loop_blocks, depth),
    }
}

/// Matches `(ZExt(b) - c1) <unsigned pred> c2` into an exact byte-range predicate when
/// `c1 <= 255 && c2 <= 255` and the wrapped range fits inside `u8` (`c1 + c2 <= 255`, or
/// `c1 + c2 <= 256` for `Ult`/`Uge`).
fn match_widened_sub_range_icmp(
    func: &Function,
    inst: &Inst,
    loaded_byte: ValueId,
    body_bb: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<BytePred> {
    let pred = ICmpPred::from_u16(inst.aux)?;
    let ops = func.inst_raw_operands(inst);
    let a = ValueId::new(ops[0]);
    let b = ValueId::new(ops[1]);
    let op_ty = func.value_type(a)?;
    if !op_ty.is_int() || op_ty == TypeId::I8 {
        return None;
    }
    let (sub_v, raw_c, eff_pred) = if let Some((c, _)) = const_int_of(func, b) {
        (a, c, pred)
    } else if let Some((c, _)) = const_int_of(func, a) {
        let swapped = match pred {
            ICmpPred::Eq => ICmpPred::Eq,
            ICmpPred::Ne => ICmpPred::Ne,
            ICmpPred::Ult => ICmpPred::Ugt,
            ICmpPred::Ule => ICmpPred::Uge,
            ICmpPred::Ugt => ICmpPred::Ult,
            ICmpPred::Uge => ICmpPred::Ule,
            _ => return None,
        };
        (b, c, swapped)
    } else {
        return None;
    };
    let sub_id = defining_inst_id(func, sub_v)?;
    if func.inst_links[sub_id.index()].block != body_bb {
        return None;
    }
    let sub_inst = func.insts[sub_id.index()];
    let sub_ops = func.inst_raw_operands(&sub_inst);
    if sub_inst.op != Opcode::Sub || sub_ops.len() < 2 {
        return None;
    }
    let lhs_expr =
        match_zext_byte_expr(func, ValueId::new(sub_ops[0]), loaded_byte, body_bb, loop_blocks)?;
    let (c1, _) = const_int_of(func, ValueId::new(sub_ops[1]))?;
    if c1 > 255 || raw_c > 255 {
        return None;
    }
    let lo = c1 as u8;
    let span_hi = match eff_pred {
        ICmpPred::Ule | ICmpPred::Ugt => (raw_c as u16).checked_add(u16::from(lo))?,
        ICmpPred::Ult | ICmpPred::Uge => {
            if raw_c == 0 {
                return None;
            }
            ((raw_c - 1) as u16).checked_add(u16::from(lo))?
        }
        _ => return None,
    };
    if span_hi > 255 {
        return None;
    }
    let hi = span_hi as u8;
    let in_range = if matches!(lhs_expr, ByteExpr::LoadedByte) {
        BytePred::BinOp {
            op: Opcode::And,
            lhs: Box::new(BytePred::Cmp {
                pred: ICmpPred::Uge,
                lhs: ByteExpr::LoadedByte,
                rhs: ByteExpr::ConstByte(lo),
            }),
            rhs: Box::new(BytePred::Cmp {
                pred: ICmpPred::Ule,
                lhs: ByteExpr::LoadedByte,
                rhs: ByteExpr::ConstByte(hi),
            }),
        }
    } else {
        BytePred::Cmp {
            pred: ICmpPred::Ule,
            lhs: ByteExpr::BinOp {
                op: Opcode::Sub,
                lhs: Box::new(lhs_expr),
                rhs: Box::new(ByteExpr::ConstByte(lo)),
            },
            rhs: ByteExpr::ConstByte(hi - lo),
        }
    };
    match eff_pred {
        ICmpPred::Ule | ICmpPred::Ult => Some(in_range),
        ICmpPred::Ugt | ICmpPred::Uge => Some(BytePred::Not(Box::new(in_range))),
        _ => None,
    }
}

fn match_bool_reduction_kind(
    func: &Function,
    acc_next: ValueId,
    acc_phi: ValueId,
    acc_ty: TypeId,
    loaded_byte: ValueId,
    body_bb: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<(BoolRedOp, BytePred)> {
    let id = defining_inst_id(func, acc_next)?;
    if func.inst_links[id.index()].block != body_bb {
        return None;
    }
    let inst = func.insts[id.index()];
    let ops = func.inst_raw_operands(&inst);
    let op = match inst.op {
        Opcode::Or if ops.len() >= 2 => BoolRedOp::Or,
        Opcode::And if ops.len() >= 2 => BoolRedOp::And,
        _ => return None,
    };
    let a = ValueId::new(ops[0]);
    let b = ValueId::new(ops[1]);
    let rhs = if a == acc_phi {
        b
    } else if b == acc_phi {
        a
    } else {
        return None;
    };
    let pred = if acc_ty == TypeId::I1 {
        match_bool_byte_pred(func, rhs, loaded_byte, body_bb, loop_blocks, 0)?
    } else if acc_ty == TypeId::I8 {
        match_bool_byte_pred_i8(func, rhs, loaded_byte, body_bb, loop_blocks, 0)?
    } else {
        return None;
    };
    Some((op, pred))
}

fn find_unique_outside_pred(
    func: &Function,
    cfg_info: &CfgInfo,
    hdr: BlockId,
    loop_blocks: &FxHashSet<BlockId>,
) -> Option<BlockId> {
    if hdr.index() == 0 {
        return None;
    }
    let mut found = None;
    for &p in cfg_info.preds(hdr) {
        if loop_blocks.contains(&p) || !cfg_info.is_reachable(p) {
            continue;
        }
        if found.replace(p).is_some() {
            return None;
        }
    }
    let pred = found?;
    let last = func.blocks[pred.index()].last_inst;
    if !last.is_valid() {
        return None;
    }
    let term = func.insts[last.index()];
    let ops = func.inst_raw_operands(&term);
    let ok_term = match term.op {
        Opcode::Jump => ops == [hdr.raw()],
        Opcode::Branch => {
            ops.len() >= 3
                && ((ops[1] == hdr.raw()) ^ (ops[2] == hdr.raw()))
        }
        _ => false,
    };
    ok_term.then_some(pred)
}

pub(super) fn analyze_bool_byte_reduction_loop(
    func: &Function,
    cfg_info: &CfgInfo,
    lp: &LoopInfo,
    cold_tiers: &ColdTierMap,
    cfg: &OptPipelineConfig,
) -> Option<BoolByteReductionPlan> {
    if !matches!(cfg.target.target.arch, Arch::X86_64 | Arch::AArch64)
        || lp.exiting_blocks.len() != 1
        || lp.exit_blocks.len() != 1
    {
        return None;
    }
    let hdr = lp.header;
    let exit_bb = lp.exit_blocks[0];
    let loop_blocks: FxHashSet<BlockId> = lp.blocks.iter().copied().collect();
    let outside_pred = find_unique_outside_pred(func, cfg_info, hdr, &loop_blocks)?;

    let (shape, body_bb) = detect_loop_shape(func, cfg_info, lp, &loop_blocks)?;
    if !matches!(shape, LoopShape::SingleBlock | LoopShape::TwoBlock { .. }) {
        return None;
    }
    let latch = *lp.latches.first()?;
    if lp.latches.len() != 1 {
        return None;
    }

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
        outside_pred,
        hdr,
        Some(latch),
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
    if !matches!(acc_ty, TypeId::I1 | TypeId::I8) {
        return None;
    }
    let (acc_init, acc_latch_vals) =
        phi_incomings_for_shape(func, &acc_phi_inst, shape, outside_pred, Some(latch))?;
    let acc_next = acc_latch_vals[0];

    // Require pure ops + exactly one non-volatile I8 load in `body_bb`.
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
    let load_inst = func.insts[load_id?.index()];
    let loaded_byte = load_inst.result;
    let lops = func.inst_raw_operands(&load_inst);
    if lops.len() < 2 {
        return None;
    }
    let load_ptr = ValueId::new(lops[0]);
    let (ptr_base, const_byte_off, addr_ext) = match iv_kind {
        ReductionIvKind::IntIndex { .. } => match_byte_addr(func, load_ptr, iv_phi, &loop_blocks)?,
        ReductionIvKind::PtrStep { ptr_start, .. } => {
            let off = match_ptr_const_delta(func, load_ptr, iv_phi)?;
            (ptr_start, off, AddrIndexExt::None)
        }
    };

    let tier = cold_tiers.tier(hdr);
    let orig_est_bytes = orig_insts.saturating_mul(cfg.target.avg_inst_bytes);
    let new_est_bytes =
        orig_est_bytes.saturating_add(28u32.saturating_mul(cfg.target.avg_inst_bytes));
    if !allow_loop_expansion(cfg.level, tier, orig_est_bytes, new_est_bytes) {
        return None;
    }

    let (op, pred) = match_bool_reduction_kind(
        func,
        acc_next,
        acc_phi,
        acc_ty,
        loaded_byte,
        body_bb,
        &loop_blocks,
    )?;

    // Require only the reduction result (`acc_next` for SingleBlock, `acc_phi` for TwoBlock)
    // to be used outside the loop so the overlapping-tail vector path can jump straight to `exit_bb`.
    let allowed_out = match shape {
        LoopShape::SingleBlock => acc_next,
        LoopShape::TwoBlock { .. } => acc_phi,
        _ => return None,
    };
    for bb_idx in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bb_idx);
        if loop_blocks.contains(&bb) {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            for u in inst_value_uses(func, &inst) {
                if !is_loop_invariant(func, u, &loop_blocks) && u != allowed_out {
                    return None;
                }
            }
        }
    }
    if cfg_info.preds(exit_bb) != [hdr] {
        for bb_idx in 0..func.blocks.len() {
            let bb = BlockId::from_usize(bb_idx);
            if loop_blocks.contains(&bb) {
                continue;
            }
            for iid in func.block_insts(bb) {
                let inst = func.insts[iid.index()];
                if inst.op == Opcode::Phi {
                    let bad = func.phi_incomings(&inst).into_iter().any(|(p, v)| {
                        (v == allowed_out || v == iv_next_val || v == iv_phi)
                            && (bb != exit_bb || p != hdr)
                    });
                    if bad {
                        return None;
                    }
                } else if inst_value_uses(func, &inst).contains(&allowed_out) {
                    return None;
                }
            }
        }
    }

    Some(BoolByteReductionPlan {
        shape,
        outside_pred,
        hdr,
        exit_bb,
        iv_kind,
        iv_ty,
        acc_phi_id,
        acc_phi,
        acc_ty,
        acc_init,
        acc_next,
        ptr_base,
        const_byte_off,
        addr_ext,
        op,
        pred,
    })
}

pub(super) fn emit_bool_byte_reduction_vectorized(
    func: &mut Function,
    cfg_info: &CfgInfo,
    dom: &DomTree,
    plan: &BoolByteReductionPlan,
) {
    let vec_i8_ty = TypeId::V128_I8;
    let pred_region = func.blocks[plan.outside_pred.index()].region;
    let new_bb = |f: &mut Function| {
        let bb = f.create_block();
        f.blocks[bb.index()].region = pred_region;
        bb
    };

    let vec_dispatch = new_bb(func);
    let vec_loop_hdr = new_bb(func);
    let vec_loop_body = new_bb(func);
    let vec_tail = new_bb(func);

    // 1. Redirect `outside_pred -> hdr` to `outside_pred -> vec_dispatch` and rename `hdr` Phis.
    replace_terminator_target(func, plan.outside_pred, plan.hdr, vec_dispatch);
    for pid in [plan.iv_kind.iv_phi_id(), plan.acc_phi_id] {
        let inst = func.insts[pid.index()];
        let (start, len) = operand_pool_span(func, &inst);
        let mut i = 0;
        while i + 1 < len {
            if func.operand_pool[start + i] == plan.outside_pred.raw() {
                func.operand_pool[start + i] = vec_dispatch.raw();
            }
            i += 2;
        }
    }

    // 2. `vec_dispatch`: check `has_elems && (end - start) >= 16` -> `vec_loop_hdr` else `hdr`.
    let mut em = BlockEmitter {
        func,
        bb: vec_dispatch,
    };
    let (guard_start, guard_end, has_elems) = match plan.iv_kind {
        ReductionIvKind::IntIndex {
            iv_start,
            end_val,
            iv_signed,
            ..
        } => {
            let cmp_pred = if iv_signed {
                ICmpPred::Slt
            } else {
                ICmpPred::Ult
            };
            let ok = em.icmp(cmp_pred, iv_start, end_val, TypeId::I1);
            (iv_start, end_val, ok)
        }
        ReductionIvKind::PtrStep {
            ptr_start, ptr_end, ..
        } => {
            let s_int = em.cast(Opcode::PtrToInt, ptr_start, TypeId::I64);
            let e_int = em.cast(Opcode::PtrToInt, ptr_end, TypeId::I64);
            let ok = em.icmp(ICmpPred::Ult, s_int, e_int, TypeId::I1);
            (s_int, e_int, ok)
        }
    };
    let total_len = em.binop(Opcode::Sub, InstFlags::NONE, guard_end, guard_start);
    let c16 = em.const_int(plan.iv_ty, 16);
    let ge16 = em.icmp(ICmpPred::Uge, total_len, c16, TypeId::I1);
    let take_vec = em.binop(Opcode::And, InstFlags::NONE, has_elems, ge16);
    em.branch(take_vec, vec_loop_hdr, plan.hdr);

    // 3. `vec_loop_hdr`: hoist constants + predicate splats; run 16B loop while `idx < last_idx`.
    em.bb = vec_loop_hdr;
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
    let init_vec = match plan.op {
        BoolRedOp::Or => em.const_zero(vec_i8_ty),
        BoolRedOp::And => em.const_vec_splat_u8_ty(0xFF, vec_i8_ty),
    };
    let mut env = PredSplatEnv {
        vec_ty: vec_i8_ty,
        ones_vec,
        const_vecs: FxHashMap::default(),
        inv_vecs: FxHashMap::default(),
    };
    hoist_pred_splats(&mut em, &plan.pred, &mut env);

    let last_off = em.binop(Opcode::Sub, InstFlags::NONE, total_len, c16);
    let last_idx = em.binop(Opcode::Add, InstFlags::NONE, vec_iv_start, last_off);
    let idx_lt_pred = match plan.iv_kind {
        ReductionIvKind::IntIndex { iv_signed: true, .. } => ICmpPred::Slt,
        _ => ICmpPred::Ult,
    };
    let has_body = em.icmp(idx_lt_pred, vec_iv_start, last_idx, TypeId::I1);
    em.branch(has_body, vec_loop_body, vec_tail);

    // 4. `vec_loop_body`: 16B chunks while `idx < last_idx`.
    em.bb = vec_loop_body;
    let (v_idx_phi, v_idx) =
        em.phi(plan.iv_ty, &[(vec_loop_hdr, vec_iv_start), (vec_loop_body, vec_iv_start)]);
    let (v_acc_phi, v_acc) =
        em.phi(vec_i8_ty, &[(vec_loop_hdr, init_vec), (vec_loop_body, init_vec)]);
    let idx_ptr = extend_idx(&mut em, v_idx, plan.addr_ext);
    let p_cur = em.ptr_offset(base_ptr, idx_ptr);
    let chunk = em.load(p_cur, vec_i8_ty, 1);
    let mask = emit_pred_vec(&mut em, &plan.pred, chunk, &env);
    let comb_op = match plan.op {
        BoolRedOp::Or => Opcode::Or,
        BoolRedOp::And => Opcode::And,
    };
    let v_acc_next = em.binop(comb_op, InstFlags::NONE, v_acc, mask);
    let v_idx_next = em.binop(Opcode::Add, InstFlags::NONE, v_idx, c16);
    let cont = em.icmp(idx_lt_pred, v_idx_next, last_idx, TypeId::I1);
    em.branch(cont, vec_loop_body, vec_tail);
    set_phi_incoming_val(em.func, v_idx_phi, vec_loop_body, v_idx_next);
    set_phi_incoming_val(em.func, v_acc_phi, vec_loop_body, v_acc_next);

    // 5. `vec_tail`: single overlapping 16B load at `last_idx`, horizontal reduce, combine with `acc_init`.
    em.bb = vec_tail;
    let (_, pre_tail_vec) = em.phi(
        vec_i8_ty,
        &[(vec_loop_hdr, init_vec), (vec_loop_body, v_acc_next)],
    );
    let tail_idx_ptr = extend_idx(&mut em, last_idx, plan.addr_ext);
    let p_tail = em.ptr_offset(base_ptr, tail_idx_ptr);
    let tail_chunk = em.load(p_tail, vec_i8_ty, 1);
    let tail_mask = emit_pred_vec(&mut em, &plan.pred, tail_chunk, &env);
    let final_vec = em.binop(comb_op, InstFlags::NONE, pre_tail_vec, tail_mask);
    // Every lane of `final_vec` is `0x00` or `0xFF`, so a 1-instruction `VecMovemask`
    // (`pmovmskb` / `shrn.8b`) gives the exact per-lane truth bitmask.
    let mask16 = em
        .emit_val(
            Opcode::VecMovemask,
            InstFlags::NONE,
            TypeId::I16,
            ValueFlags::NONE,
            &[final_vec.raw()],
            0,
        )
        .1;
    let red_bool = match plan.op {
        BoolRedOp::Or => {
            let zero_i16 = em.const_zero(TypeId::I16);
            em.icmp(ICmpPred::Ne, mask16, zero_i16, TypeId::I1)
        }
        BoolRedOp::And => {
            let all16 = em.const_int(TypeId::I16, 0xFFFF);
            em.icmp(ICmpPred::Eq, mask16, all16, TypeId::I1)
        }
    };
    let red_acc_val = if plan.acc_ty == TypeId::I1 {
        red_bool
    } else {
        em.cast(Opcode::ZExt, red_bool, plan.acc_ty)
    };
    let final_acc = em.binop(comb_op, InstFlags::NONE, plan.acc_init, red_acc_val);

    // 6. Wire `vec_tail -> exit_bb` directly (0 scalar remainder iterations).
    let orig_out = match plan.shape {
        LoopShape::SingleBlock => plan.acc_next,
        LoopShape::TwoBlock { .. } => plan.acc_phi,
        _ => unreachable!(),
    };
    let dummy_iv = plan.iv_kind.iv_next_val();
    let end_iv = match plan.iv_kind {
        ReductionIvKind::IntIndex { end_val, .. } => end_val,
        ReductionIvKind::PtrStep { ptr_end, .. } => ptr_end,
    };
    if cfg_info.preds(plan.exit_bb) == [plan.hdr] {
        em.jump(plan.exit_bb);
        wire_single_block_exit_direct(
            em.func,
            dom,
            plan.hdr,
            vec_tail,
            plan.exit_bb,
            orig_out,
            final_acc,
            dummy_iv,
            end_iv,
        );
    } else {
        let exit_merge = em.func.create_block();
        em.func.blocks[exit_merge.index()].region = pred_region;
        em.jump(exit_merge);
        replace_terminator_target(em.func, plan.hdr, plan.exit_bb, exit_merge);
        let orig_iv_ty = em.func.value_type(dummy_iv).unwrap();
        wire_single_block_exit_via_merge(
            em.func,
            plan.hdr,
            vec_tail,
            exit_merge,
            plan.exit_bb,
            orig_out,
            final_acc,
            dummy_iv,
            end_iv,
            plan.acc_ty,
            orig_iv_ty,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{
        CallingConv, DataSection, InterpConfig, InterpStatus, InterpValue, Interpreter,
        ModuleBuilder, TargetSpec, verify_module,
    };
    use wz_target::OptLevel;

    fn build_header_to_str_module(target: TargetSpec, buf: Vec<u8>) -> (Module, wz_ir::FuncId) {
        let mut mb = ModuleBuilder::new(target);
        let data_id = mb.add_data("hdr_bytes", 1, DataSection::Rodata, buf);
        let kernel = mb.declare_function(
            "header_has_invalid",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(kernel);
            let ptr = fb.param(0);
            let len = fb.param(1);
            let [entry, lp, done] = std::array::from_fn(|_| fb.create_block());
            fb.switch_to_block(entry);
            let z64 = fb.const_zero(TypeId::I64);
            let end = fb.ptr_offset(ptr, len);
            let empty = fb.icmp(ICmpPred::Eq, len, z64);
            let false_i1 = fb.const_zero(TypeId::I1);
            let one_i1 = fb.const_int(TypeId::I1, 1);
            let one_64 = fb.const_int(TypeId::I64, 1);
            let c20 = fb.const_int(TypeId::I32, 0x20);
            let c5e = fb.const_int(TypeId::I32, 0x5E);
            let c9 = fb.const_int(TypeId::I8, 9);
            fb.branch(empty, done, lp);

            fb.switch_to_block(lp);
            let (p_phi_id, p_phi) = fb.phi(TypeId::PTR, &[(entry, ptr)]);
            let (acc_phi_id, acc_phi) = fb.phi(TypeId::I1, &[(entry, false_i1)]);
            let b = fb.load(p_phi, TypeId::I8, 1);
            let p_next = fb.ptr_offset(p_phi, one_64);
            let b32 = fb.cast(Opcode::ZExt, b, TypeId::I32);
            let shifted = fb.sub(b32, c20);
            let out_rng = fb.icmp(ICmpPred::Ugt, shifted, c5e);
            let is_tab = fb.icmp(ICmpPred::Eq, b, c9);
            let not_tab = fb.binop(Opcode::Xor, InstFlags::NONE, is_tab, one_i1);
            let bad = fb.binop(Opcode::And, InstFlags::NONE, out_rng, not_tab);
            let acc_next = fb.binop(Opcode::Or, InstFlags::NONE, acc_phi, bad);
            fb.add_phi_incoming(p_phi_id, lp, p_next);
            fb.add_phi_incoming(acc_phi_id, lp, acc_next);
            let more = fb.icmp(ICmpPred::Ne, p_next, end);
            fb.branch(more, lp, done);

            fb.switch_to_block(done);
            let (_, res) = fb.phi(TypeId::I1, &[(entry, false_i1), (lp, acc_next)]);
            fb.ret(&[res]);
            fb.finish();
        }
        let driver = mb.declare_function(
            "driver",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I1],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(driver);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let base = fb.addr_of_data(data_id);
            let p = fb.ptr_offset(base, fb.param(0));
            let r = fb
                .call(kernel, &[p, fb.param(1)], TypeId::I1, None, None)
                .unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let m = mb.finish();
        verify_module(&m).unwrap();
        (m, driver)
    }

    #[test]
    fn vectorizes_header_value_to_str_or_reduction_with_exact_parity() {
        let mut buf = b"lang=en; session=1001; tenant=3\tvalid-ascii-bytes-here!".to_vec();
        buf.push(0x7F); // invalid DEL at index 55
        buf.extend_from_slice(b"tail-after-del-0123456789abcdef");
        buf.push(0x1F); // invalid control byte near end
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let (mut m, driver) = build_header_to_str_module(target, buf.clone());
        let orig = m.clone();

        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(ByteReductionsPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();

        let k = &m.functions[0];
        assert!(
            k.blocks.iter().enumerate().any(|(bi, _)| k
                .block_insts(BlockId::from_usize(bi))
                .any(|i| k.insts[i.index()].op == Opcode::VecMovemask)),
            "ByteReductionsPass must vectorize HeaderValue::to_str() OR-reduction with VecMovemask"
        );

        let run = |md: &Module, off: i64, len: i64| -> u128 {
            let mut vm = Interpreter::new(md, InterpConfig::default());
            match vm
                .run(driver, &[InterpValue::i64(off), InterpValue::i64(len)])
                .unwrap()
                .status
            {
                InterpStatus::Returned(v) => v[0].as_int_bits().unwrap().0,
                other => panic!("unexpected {other:?}"),
            }
        };
        for (off, len) in [
            (0, 0),
            (0, 1),
            (0, 15),
            (0, 16),
            (0, 31),
            (0, 32),
            (0, 55), // all valid (includes \t)
            (0, 56), // hits 0x7F at very last byte!
            (40, 16), // hits 0x7F at byte 15 of 16B chunk
            (55, 16), // hits 0x7F at byte 0 of 16B chunk
            (56, 31), // all valid after 0x7F
            (56, 32), // hits 0x1F at very last byte
            (0, buf.len() as i64),
        ] {
            assert_eq!(
                run(&orig, off, len),
                run(&m, off, len),
                "mismatch at off={off}, len={len}"
            );
        }
    }

    #[test]
    fn vectorizes_i8_bool_abi_and_zext_or_reduction_with_parity() {
        let mut buf = b"lang=en; session=1001; tenant=3\tvalid-ascii-bytes!".to_vec();
        buf.push(0x7F);
        buf.extend_from_slice(b"tail-0123456789abcdef");
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let data_id = mb.add_data("hdr_i8", 1, DataSection::Rodata, buf.clone());
        let kernel = mb.declare_function(
            "header_has_invalid_i8",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I8],
            CallingConv::Rust,
        );
        let driver = mb.declare_function(
            "driver_i8",
            vec![TypeId::I64, TypeId::I64],
            vec![TypeId::I8],
            CallingConv::Rust,
        );
        {
            let mut fb = mb.build_function(kernel);
            let (base, len) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            let hdr = fb.create_block();
            let body = fb.create_block();
            let exit = fb.create_block();

            fb.switch_to_block(entry);
            let end = fb.ptr_offset(base, len);
            let z0 = fb.const_int(TypeId::I8, 0);
            fb.jump(hdr);

            fb.switch_to_block(hdr);
            let (p_id, p) = fb.phi(TypeId::PTR, &[(entry, base)]);
            let (acc_id, acc) = fb.phi(TypeId::I8, &[(entry, z0)]);
            let done = fb.icmp(ICmpPred::Eq, p, end);
            fb.branch(done, exit, body);

            fb.switch_to_block(body);
            let b = fb.load(p, TypeId::I8, 1);
            let b32 = fb.cast(Opcode::ZExt, b, TypeId::I32);
            let c32 = fb.const_int(TypeId::I32, 32);
            let c94 = fb.const_int(TypeId::I32, 94);
            let d = fb.sub(b32, c32);
            let out_rng = fb.icmp(ICmpPred::Ugt, d, c94);
            let out_i8 = fb.cast(Opcode::ZExt, out_rng, TypeId::I8);
            let c9 = fb.const_int(TypeId::I8, 9);
            let ne_tab = fb.icmp(ICmpPred::Ne, b, c9);
            let ne_i8 = fb.cast(Opcode::ZExt, ne_tab, TypeId::I8);
            let bad = fb.binop(Opcode::And, InstFlags::NONE, out_i8, ne_i8);
            let acc_next = fb.binop(Opcode::Or, InstFlags::NONE, acc, bad);
            let c1 = fb.const_int(TypeId::I64, 1);
            let p_next = fb.ptr_offset(p, c1);
            fb.add_phi_incoming(p_id, body, p_next);
            fb.add_phi_incoming(acc_id, body, acc_next);
            fb.jump(hdr);

            fb.switch_to_block(exit);
            fb.ret(&[acc]);
            fb.finish();
        }
        {
            let mut fb = mb.build_function(driver);
            let (off, len) = (fb.param(0), fb.param(1));
            let entry = fb.create_block();
            fb.switch_to_block(entry);
            let base = fb.addr_of_data(data_id);
            let p = fb.ptr_offset(base, off);
            let r = fb.call(kernel, &[p, len], TypeId::I8, None, None).unwrap();
            fb.ret(&[r]);
            fb.finish();
        }
        let mut m = mb.finish();
        let orig = m.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(ByteReductionsPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        assert!(
            m.functions[0].blocks.iter().enumerate().any(|(bi, _)| m.functions[0]
                .block_insts(BlockId::from_usize(bi))
                .any(|i| m.functions[0].insts[i.index()].op == Opcode::VecMovemask)),
            "I8 bool-ABI And(ZExt(I1), ZExt(I1)) OR-reduction must vectorize"
        );
        for (off, len) in [(0, 0), (0, 15), (0, 16), (0, 50), (0, 51), (35, 16), (0, buf.len() as i64)] {
            let r0 = Interpreter::new(&orig, InterpConfig::default())
                .run(driver, &[InterpValue::i64(off), InterpValue::i64(len)])
                .unwrap()
                .status;
            let r1 = Interpreter::new(&m, InterpConfig::default())
                .run(driver, &[InterpValue::i64(off), InterpValue::i64(len)])
                .unwrap()
                .status;
            assert_eq!(r0, r1, "mismatch at off={off}, len={len}");
        }
    }
}
