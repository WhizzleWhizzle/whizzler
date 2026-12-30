//! Vectorizes 1-block bottom-tested `u64::count_ones()` reduction loops into 64B/iter NEON
//! `VecPopcnt` + `VecUDot` + `VecReduceAdd` loops (plus a 16B/iter cleanup loop and scalar tail).
//!
//! Complements `byte_reductions::WordPopcntPlan` (which only matches 2-block top-tested C-style
//! `(ptr += 8, rem -= 8, acc)` loops) by recognizing Rust's standard `LoopRotatePass`-rotated
//! `slice.iter().map(|w| w.count_ones()).sum()` loops:
//! - Index IV: `idx_next = idx + 1; w = load(base + idx*8); acc_next = acc + popcnt(w); idx_next != limit`
//! - Pointer IV: `ptr_next = ptr + 8; w = load(ptr); acc_next = acc + popcnt(w); ptr_next != end`

use rustc_hash::FxHashSet;
use wz_ir::{
    BlockId, Function, FunctionBuilder, ICmpPred, InstFlags, InstId, Opcode, TypeId, ValueFlags,
    ValueId,
};
use wz_target::{Arch, OptLevel};

use crate::analysis::LoopInfo;
use crate::passes::util::{
    const_int_of, inst_value_uses, rename_phi_pred, replace_terminator_target, replace_use_in_inst,
};
use crate::pipeline::{FunctionAnalysisCache, OptPipelineConfig};

#[derive(Clone, Copy)]
enum CursorKind {
    Index {
        phi_iid: InstId,
        init: ValueId,
        next: ValueId,
        limit: ValueId,
        base: ValueId,
    },
    Ptr {
        phi_iid: InstId,
        init: ValueId,
        next: ValueId,
        end: ValueId,
    },
}

struct PopcntLoop {
    entry_pred: BlockId,
    hdr: BlockId,
    exit_bb: BlockId,
    cursor: CursorKind,
    acc_phi_iid: InstId,
    acc_init: ValueId,
    acc_next: ValueId,
    acc_ty: TypeId,
    xor_mask: Option<ValueId>,
}

fn def_inst_in_block(func: &Function, v: ValueId, bb: BlockId) -> Option<(InstId, wz_ir::Inst)> {
    let meta = func.value_meta(v)?;
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    let iid = InstId::new(meta.def);
    if func.inst_links[iid.index()].block != bb {
        return None;
    }
    Some((iid, func.insts[iid.index()]))
}

fn is_inv(func: &Function, v: ValueId, hdr: BlockId) -> bool {
    let Some(meta) = func.value_meta(v) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return true;
    }
    let iid = InstId::new(meta.def);
    func.inst_links
        .get(iid.index())
        .is_some_and(|l| l.block.is_valid() && l.block != hdr)
}

fn is_add_const(func: &Function, v: ValueId, base: ValueId, k: u128, hdr: BlockId) -> bool {
    let Some((_, inst)) = def_inst_in_block(func, v, hdr) else {
        return false;
    };
    let ops = func.inst_raw_operands(&inst);
    if inst.op != Opcode::Add || ops.len() < 2 {
        return false;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    (a == base && const_int_of(func, b).is_some_and(|(c, _)| c == k))
        || (b == base && const_int_of(func, a).is_some_and(|(c, _)| c == k))
}

fn is_ptr_step_8(func: &Function, v: ValueId, base: ValueId, hdr: BlockId) -> bool {
    let Some((_, inst)) = def_inst_in_block(func, v, hdr) else {
        return false;
    };
    let ops = func.inst_raw_operands(&inst);
    inst.op == Opcode::PtrOffset
        && ops.len() >= 2
        && ValueId::new(ops[0]) == base
        && const_int_of(func, ValueId::new(ops[1])).is_some_and(|(c, _)| c == 8)
}

fn match_scaled_idx_8(func: &Function, v: ValueId, idx: ValueId, hdr: BlockId) -> bool {
    let Some((_, inst)) = def_inst_in_block(func, v, hdr) else {
        return false;
    };
    let ops = func.inst_raw_operands(&inst);
    if ops.len() < 2 {
        return false;
    }
    let (a, b) = (ValueId::new(ops[0]), ValueId::new(ops[1]));
    match inst.op {
        Opcode::Shl => a == idx && const_int_of(func, b).is_some_and(|(c, _)| c == 3),
        Opcode::Mul => {
            (a == idx && const_int_of(func, b).is_some_and(|(c, _)| c == 8))
                || (b == idx && const_int_of(func, a).is_some_and(|(c, _)| c == 8))
        }
        _ => false,
    }
}

fn unwrap_popcnt_delta(
    func: &Function,
    mut v: ValueId,
    loaded: ValueId,
    hdr: BlockId,
) -> Option<Option<ValueId>> {
    for _ in 0..4 {
        let (_, inst) = def_inst_in_block(func, v, hdr)?;
        let ops = func.inst_raw_operands(&inst);
        match inst.op {
            Opcode::ZExt | Opcode::Trunc if ops.len() == 1 => {
                let res_bits = func.value_type(inst.result)?.int_bits()?;
                if inst.op == Opcode::Trunc && res_bits < 8 {
                    return None;
                }
                v = ValueId::new(ops[0]);
            }
            Opcode::Popcnt if ops.len() == 1 => {
                let arg = ValueId::new(ops[0]);
                if arg == loaded {
                    return Some(None);
                }
                let (_, xinst) = def_inst_in_block(func, arg, hdr)?;
                if xinst.op == Opcode::Xor {
                    let xops = func.inst_raw_operands(&xinst);
                    if xops.len() >= 2 {
                        let (a, b) = (ValueId::new(xops[0]), ValueId::new(xops[1]));
                        if a == loaded && is_inv(func, b, hdr) {
                            return Some(Some(b));
                        }
                        if b == loaded && is_inv(func, a, hdr) {
                            return Some(Some(a));
                        }
                    }
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

fn invert_pred(pred: ICmpPred) -> ICmpPred {
    match pred {
        ICmpPred::Eq => ICmpPred::Ne,
        ICmpPred::Ne => ICmpPred::Eq,
        ICmpPred::Ult => ICmpPred::Uge,
        ICmpPred::Uge => ICmpPred::Ult,
        ICmpPred::Ule => ICmpPred::Ugt,
        ICmpPred::Ugt => ICmpPred::Ule,
        ICmpPred::Slt => ICmpPred::Sge,
        ICmpPred::Sge => ICmpPred::Slt,
        ICmpPred::Sle => ICmpPred::Sgt,
        ICmpPred::Sgt => ICmpPred::Sle,
    }
}

fn match_popcnt_loop(
    func: &Function,
    cfg: &crate::analysis::CfgInfo,
    lp: &LoopInfo,
) -> Option<PopcntLoop> {
    if lp.blocks.len() != 1 || lp.latches.len() != 1 || lp.exit_blocks.len() != 1 {
        return None;
    }
    let hdr = lp.header;
    let exit_bb = lp.exit_blocks[0];
    if lp.latches[0] != hdr || exit_bb == hdr {
        return None;
    }
    let outside_preds: Vec<BlockId> = cfg
        .preds(hdr)
        .iter()
        .copied()
        .filter(|&p| p != hdr)
        .collect();
    if outside_preds.len() != 1 {
        return None;
    }
    let entry_pred = outside_preds[0];
    let ep_last = func.blocks[entry_pred.index()].last_inst;
    if !ep_last.is_valid()
        || !matches!(
            func.insts[ep_last.index()].op,
            Opcode::Jump | Opcode::Branch | Opcode::Switch
        )
    {
        return None;
    }

    let phis: Vec<InstId> = func
        .block_insts(hdr)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    if phis.len() != 2 {
        return None;
    }

    // Must be pure except for exactly one non-volatile `I64` Load.
    let mut load_iid: Option<InstId> = None;
    let mut inst_count = 0usize;
    for iid in func.block_insts(hdr) {
        inst_count += 1;
        if inst_count > 24 {
            return None;
        }
        let inst = func.insts[iid.index()];
        match inst.op {
            Opcode::Phi
            | Opcode::Branch
            | Opcode::ConstInt
            | Opcode::ConstZero
            | Opcode::PtrOffset
            | Opcode::Add
            | Opcode::Sub
            | Opcode::Shl
            | Opcode::Mul
            | Opcode::Xor
            | Opcode::ZExt
            | Opcode::Trunc
            | Opcode::Popcnt
            | Opcode::ICmp => {}
            Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) => {
                if load_iid.is_some() || func.value_type(inst.result) != Some(TypeId::I64) {
                    return None;
                }
                load_iid = Some(iid);
            }
            _ => return None,
        }
    }
    let load_inst = func.insts[load_iid?.index()];
    let loaded = load_inst.result;
    let load_ptr = ValueId::new(*func.inst_raw_operands(&load_inst).first()?);

    // Terminator must branch `(cont -> hdr, else -> exit_bb)`.
    let last_iid = func.blocks[hdr.index()].last_inst;
    let term = func.insts[last_iid.index()];
    if term.op != Opcode::Branch {
        return None;
    }
    let tops = func.inst_raw_operands(&term);
    if tops.len() < 3 {
        return None;
    }
    let (then_bb, else_bb) = (BlockId::new(tops[1]), BlockId::new(tops[2]));
    let cont_on_true = if then_bb == hdr && else_bb == exit_bb {
        true
    } else if then_bb == exit_bb && else_bb == hdr {
        false
    } else {
        return None;
    };
    let (_, cinst) = def_inst_in_block(func, ValueId::new(tops[0]), hdr)?;
    if cinst.op != Opcode::ICmp {
        return None;
    }
    let raw_pred = ICmpPred::from_u16(cinst.aux)?;
    let pred = if cont_on_true {
        raw_pred
    } else {
        invert_pred(raw_pred)
    };
    let cops = func.inst_raw_operands(&cinst);
    if cops.len() < 2 {
        return None;
    }
    let (cl, cr) = (ValueId::new(cops[0]), ValueId::new(cops[1]));

    // Classify the 2 Phis into `(cursor, acc)`.
    let mut parsed = Vec::with_capacity(2);
    for pid in phis {
        let pinst = func.insts[pid.index()];
        let ty = func.value_type(pinst.result)?;
        let incs = func.phi_incomings(&pinst);
        if incs.len() != 2 {
            return None;
        }
        let mut init = None;
        let mut next = None;
        for (p, v) in incs {
            if p == entry_pred {
                init = Some(v);
            } else if p == hdr {
                next = Some(v);
            } else {
                return None;
            }
        }
        parsed.push((pid, pinst.result, ty, init?, next?));
    }

    let mut cursor = None;
    let mut acc = None;
    for &(pid, phi, ty, init, next) in &parsed {
        if cursor.is_none() && ty == TypeId::I64 && is_add_const(func, next, phi, 1, hdr) {
            let limit = match pred {
                ICmpPred::Ne | ICmpPred::Ult if cl == next && is_inv(func, cr, hdr) => cr,
                ICmpPred::Ne | ICmpPred::Ugt if cr == next && is_inv(func, cl, hdr) => cl,
                _ => continue,
            };
            // Verify `load_ptr == ptr_offset(base, phi * 8)` with loop-invariant `base`.
            let Some((_, lp_inst)) = def_inst_in_block(func, load_ptr, hdr) else {
                continue;
            };
            let lp_ops = func.inst_raw_operands(&lp_inst);
            if lp_inst.op == Opcode::PtrOffset
                && lp_ops.len() >= 2
                && is_inv(func, ValueId::new(lp_ops[0]), hdr)
                && match_scaled_idx_8(func, ValueId::new(lp_ops[1]), phi, hdr)
            {
                cursor = Some(CursorKind::Index {
                    phi_iid: pid,
                    init,
                    next,
                    limit,
                    base: ValueId::new(lp_ops[0]),
                });
                continue;
            }
        } else if cursor.is_none() && ty == TypeId::PTR && is_ptr_step_8(func, next, phi, hdr) {
            let end = match pred {
                ICmpPred::Ne | ICmpPred::Ult if cl == next && is_inv(func, cr, hdr) => cr,
                ICmpPred::Ne | ICmpPred::Ugt if cr == next && is_inv(func, cl, hdr) => cl,
                _ => continue,
            };
            if load_ptr == phi {
                cursor = Some(CursorKind::Ptr {
                    phi_iid: pid,
                    init,
                    next,
                    end,
                });
                continue;
            }
        }
        if acc.is_none() && matches!(ty, TypeId::I32 | TypeId::I64) {
            acc = Some((pid, phi, ty, init, next));
        }
    }
    let cursor = cursor?;
    let (acc_phi_iid, acc_phi, acc_ty, acc_init, acc_next) = acc?;

    // Verify `acc_next = Add(acc_phi, [zext/trunc]* Popcnt(loaded [^ xor_mask]))`.
    let (_, ainst) = def_inst_in_block(func, acc_next, hdr)?;
    if ainst.op != Opcode::Add {
        return None;
    }
    let aops = func.inst_raw_operands(&ainst);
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
    let xor_mask = unwrap_popcnt_delta(func, delta, loaded, hdr)?;

    // Only `acc_next` and `cursor.next` may escape `hdr`.
    let cursor_next = match cursor {
        CursorKind::Index { next, .. } | CursorKind::Ptr { next, .. } => next,
    };
    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if bb == hdr {
            continue;
        }
        for iid in func.block_insts(bb) {
            let inst = func.insts[iid.index()];
            for u in inst_value_uses(func, &inst) {
                if !is_inv(func, u, hdr) && u != acc_next && u != cursor_next {
                    return None;
                }
            }
        }
    }

    Some(PopcntLoop {
        entry_pred,
        hdr,
        exit_bb,
        cursor,
        acc_phi_iid,
        acc_init,
        acc_next,
        acc_ty,
        xor_mask,
    })
}

fn set_phi_incoming(func: &mut Function, phi_iid: InstId, old_pred: BlockId, new_pred: BlockId, new_val: ValueId) {
    let inst = func.insts[phi_iid.index()];
    let start = inst.ops_start as usize;
    let len = inst.ops_len as usize;
    for i in (0..len).step_by(2) {
        if func.operand_pool[start + i] == old_pred.raw() {
            func.operand_pool[start + i] = new_pred.raw();
            func.operand_pool[start + i + 1] = new_val.raw();
        }
    }
}

fn apply_popcnt_simd(func: &mut Function, m: &PopcntLoop) {
    let region = func.blocks[m.hdr.index()].region;
    let is_cold = func.blocks[m.hdr.index()].cold;
    let mut b = FunctionBuilder::new(func);
    let mk = |b: &mut FunctionBuilder<'_>| {
        let bb = b.create_block();
        b.set_block_region(bb, region);
        b.set_block_cold(bb, is_cold);
        bb
    };
    let [
        bb_guard,
        bb_vec_init,
        bb_outer64,
        bb_inner64,
        bb_drain64,
        bb_chk16,
        bb_loop16,
        bb_drain16,
        bb_tail_chk,
        bb_scalar_entry,
        bb_merge_exit,
    ] = std::array::from_fn(|_| mk(&mut b));

    // Redirect `entry_pred -> hdr` to `entry_pred -> bb_guard`, and `hdr -> exit_bb` to `bb_merge_exit`.
    let _ = b;
    replace_terminator_target(func, m.entry_pred, m.hdr, bb_guard);
    replace_terminator_target(func, m.hdr, m.exit_bb, bb_merge_exit);
    rename_phi_pred(func, m.exit_bb, m.hdr, bb_merge_exit);

    let (cursor_ty, cursor_init, cursor_next, cursor_phi_iid) = match m.cursor {
        CursorKind::Index {
            phi_iid,
            init,
            next,
            ..
        } => (TypeId::I64, init, next, phi_iid),
        CursorKind::Ptr {
            phi_iid,
            init,
            next,
            ..
        } => (TypeId::PTR, init, next, phi_iid),
    };

    let mut b = FunctionBuilder::new(func);
    b.switch_to_block(bb_guard);
    let c0 = b.const_int(TypeId::I64, 0);
    let c1 = b.const_int(TypeId::I64, 1);
    let c2 = b.const_int(TypeId::I64, 2);
    let c3 = b.const_int(TypeId::I64, 3);
    let c8 = b.const_int(TypeId::I64, 8);
    let c16 = b.const_int(TypeId::I64, 16);
    let c32 = b.const_int(TypeId::I64, 32);
    let c48 = b.const_int(TypeId::I64, 48);
    let c64 = b.const_int(TypeId::I64, 64);
    let c31 = b.const_int(TypeId::I64, 31);

    let (start_ptr, rem_words, can_vec) = match m.cursor {
        CursorKind::Index {
            init, limit, base, ..
        } => {
            let valid = b.icmp(ICmpPred::Ult, init, limit);
            let diff = b.sub(limit, init);
            let ge2 = b.icmp(ICmpPred::Uge, diff, c2);
            let ok = b.binop(Opcode::And, InstFlags::NONE, valid, ge2);
            let byte_off = b.binop(Opcode::Shl, InstFlags::NONE, init, c3);
            let sp = b.ptr_offset(base, byte_off);
            (sp, diff, ok)
        }
        CursorKind::Ptr { init, end, .. } => {
            let pi = b.cast(Opcode::PtrToInt, init, TypeId::I64);
            let ei = b.cast(Opcode::PtrToInt, end, TypeId::I64);
            let valid = b.icmp(ICmpPred::Ugt, ei, pi);
            let bdiff = b.sub(ei, pi);
            let m7 = b.const_int(TypeId::I64, 7);
            let low = b.binop(Opcode::And, InstFlags::NONE, bdiff, m7);
            let aligned = b.icmp(ICmpPred::Eq, low, c0);
            let words = b.binop(Opcode::LShr, InstFlags::NONE, bdiff, c3);
            let ge2 = b.icmp(ICmpPred::Uge, words, c2);
            let ok0 = b.binop(Opcode::And, InstFlags::NONE, valid, aligned);
            let ok = b.binop(Opcode::And, InstFlags::NONE, ok0, ge2);
            (init, words, ok)
        }
    };
    b.branch(can_vec, bb_vec_init, bb_scalar_entry);

    // `bb_vec_init`: prepare NEON constants and dispatch to 64B loop vs 16B loop.
    b.switch_to_block(bb_vec_init);
    let v_zero = b.const_zero(TypeId::V128_I8);
    let one8 = b.const_int(TypeId::I8, 1);
    let v_ones = b.vec_splat(one8, TypeId::V128_I8);
    let v_xor = m.xor_mask.map(|xm| {
        let v64 = b.vec_splat(xm, TypeId::V128_I64);
        b.cast(Opcode::Bitcast, v64, TypeId::V128_I8)
    });
    let has8 = b.icmp(ICmpPred::Uge, rem_words, c8);
    b.branch(has8, bb_outer64, bb_chk16);

    // `bb_outer64`: chunked 64B/iter loop (up to 31 chunks = 248 max per byte lane, zero overflow).
    b.switch_to_block(bb_outer64);
    let (o_ptr_phi, o_ptr) = b.phi(TypeId::PTR, &[(bb_vec_init, start_ptr)]);
    let (o_rem_phi, o_rem) = b.phi(TypeId::I64, &[(bb_vec_init, rem_words)]);
    let (o_acc_phi, o_acc) = b.phi(m.acc_ty, &[(bb_vec_init, m.acc_init)]);
    let avail = b.binop(Opcode::LShr, InstFlags::NONE, o_rem, c3);
    let gt31 = b.icmp(ICmpPred::Ugt, avail, c31);
    let chunk = b.select(gt31, c31, avail);
    b.jump(bb_inner64);

    b.switch_to_block(bb_inner64);
    let (ip_phi, ip) = b.phi(TypeId::PTR, &[(bb_outer64, o_ptr)]);
    let (ic_phi, ic) = b.phi(TypeId::I64, &[(bb_outer64, chunk)]);
    let (a0_phi, a0) = b.phi(TypeId::V128_I8, &[(bb_outer64, v_zero)]);
    let (a1_phi, a1) = b.phi(TypeId::V128_I8, &[(bb_outer64, v_zero)]);
    let (a2_phi, a2) = b.phi(TypeId::V128_I8, &[(bb_outer64, v_zero)]);
    let (a3_phi, a3) = b.phi(TypeId::V128_I8, &[(bb_outer64, v_zero)]);
    let p1 = b.ptr_offset(ip, c16);
    let p2 = b.ptr_offset(ip, c32);
    let p3 = b.ptr_offset(ip, c48);
    let mut v0 = b.load(ip, TypeId::V128_I8, 1);
    let mut v1 = b.load(p1, TypeId::V128_I8, 1);
    let mut v2 = b.load(p2, TypeId::V128_I8, 1);
    let mut v3 = b.load(p3, TypeId::V128_I8, 1);
    if let Some(vx) = v_xor {
        v0 = b.binop(Opcode::Xor, InstFlags::NONE, v0, vx);
        v1 = b.binop(Opcode::Xor, InstFlags::NONE, v1, vx);
        v2 = b.binop(Opcode::Xor, InstFlags::NONE, v2, vx);
        v3 = b.binop(Opcode::Xor, InstFlags::NONE, v3, vx);
    }
    let d0 = b.vec_popcnt(v0);
    let d1 = b.vec_popcnt(v1);
    let d2 = b.vec_popcnt(v2);
    let d3 = b.vec_popcnt(v3);
    let a0_n = b.add(a0, d0);
    let a1_n = b.add(a1, d1);
    let a2_n = b.add(a2, d2);
    let a3_n = b.add(a3, d3);
    let ip_n = b.ptr_offset(ip, c64);
    let ic_n = b.sub(ic, c1);
    b.add_phi_incoming(ip_phi, bb_inner64, ip_n);
    b.add_phi_incoming(ic_phi, bb_inner64, ic_n);
    b.add_phi_incoming(a0_phi, bb_inner64, a0_n);
    b.add_phi_incoming(a1_phi, bb_inner64, a1_n);
    b.add_phi_incoming(a2_phi, bb_inner64, a2_n);
    b.add_phi_incoming(a3_phi, bb_inner64, a3_n);
    let ic_more = b.icmp(ICmpPred::Ne, ic_n, c0);
    b.branch(ic_more, bb_inner64, bb_drain64);

    b.switch_to_block(bb_drain64);
    let dot0 = b.vec_udot(None, a0_n, v_ones);
    let dot1 = b.vec_udot(Some(dot0), a1_n, v_ones);
    let dot2 = b.vec_udot(Some(dot1), a2_n, v_ones);
    let dot3 = b.vec_udot(Some(dot2), a3_n, v_ones);
    let sum32 = b.vec_reduce(Opcode::VecReduceAdd, dot3);
    let sum_acc = if m.acc_ty == TypeId::I64 {
        b.cast(Opcode::ZExt, sum32, TypeId::I64)
    } else {
        sum32
    };
    let o_acc_n = b.add(o_acc, sum_acc);
    let words_done = b.binop(Opcode::Shl, InstFlags::NONE, chunk, c3);
    let o_rem_n = b.sub(o_rem, words_done);
    b.add_phi_incoming(o_ptr_phi, bb_drain64, ip_n);
    b.add_phi_incoming(o_rem_phi, bb_drain64, o_rem_n);
    b.add_phi_incoming(o_acc_phi, bb_drain64, o_acc_n);
    let more8 = b.icmp(ICmpPred::Uge, o_rem_n, c8);
    b.branch(more8, bb_outer64, bb_chk16);

    // `bb_chk16`: at most 3 iterations of 16B (max 24 per byte lane, zero overflow).
    b.switch_to_block(bb_chk16);
    let (_, c16_ptr) = b.phi(TypeId::PTR, &[(bb_vec_init, start_ptr), (bb_drain64, ip_n)]);
    let (_, c16_rem) = b.phi(TypeId::I64, &[(bb_vec_init, rem_words), (bb_drain64, o_rem_n)]);
    let (_, c16_acc) = b.phi(m.acc_ty, &[(bb_vec_init, m.acc_init), (bb_drain64, o_acc_n)]);
    let has2 = b.icmp(ICmpPred::Uge, c16_rem, c2);
    b.branch(has2, bb_loop16, bb_tail_chk);

    b.switch_to_block(bb_loop16);
    let (l16_p_phi, l16_p) = b.phi(TypeId::PTR, &[(bb_chk16, c16_ptr)]);
    let (l16_r_phi, l16_r) = b.phi(TypeId::I64, &[(bb_chk16, c16_rem)]);
    let (l16_a_phi, l16_a) = b.phi(TypeId::V128_I8, &[(bb_chk16, v_zero)]);
    let mut lv = b.load(l16_p, TypeId::V128_I8, 1);
    if let Some(vx) = v_xor {
        lv = b.binop(Opcode::Xor, InstFlags::NONE, lv, vx);
    }
    let ld = b.vec_popcnt(lv);
    let l16_a_n = b.add(l16_a, ld);
    let l16_p_n = b.ptr_offset(l16_p, c16);
    let l16_r_n = b.sub(l16_r, c2);
    b.add_phi_incoming(l16_p_phi, bb_loop16, l16_p_n);
    b.add_phi_incoming(l16_r_phi, bb_loop16, l16_r_n);
    b.add_phi_incoming(l16_a_phi, bb_loop16, l16_a_n);
    let more2 = b.icmp(ICmpPred::Uge, l16_r_n, c2);
    b.branch(more2, bb_loop16, bb_drain16);

    b.switch_to_block(bb_drain16);
    let d16 = b.vec_udot(None, l16_a_n, v_ones);
    let s16_32 = b.vec_reduce(Opcode::VecReduceAdd, d16);
    let s16 = if m.acc_ty == TypeId::I64 {
        b.cast(Opcode::ZExt, s16_32, TypeId::I64)
    } else {
        s16_32
    };
    let acc_after16 = b.add(c16_acc, s16);
    b.jump(bb_tail_chk);

    // `bb_tail_chk`: 0 or 1 words remaining.
    b.switch_to_block(bb_tail_chk);
    let (_, t_ptr) = b.phi(TypeId::PTR, &[(bb_chk16, c16_ptr), (bb_drain16, l16_p_n)]);
    let (_, t_rem) = b.phi(TypeId::I64, &[(bb_chk16, c16_rem), (bb_drain16, l16_r_n)]);
    let (_, t_acc) = b.phi(m.acc_ty, &[(bb_chk16, c16_acc), (bb_drain16, acc_after16)]);
    let t_cursor = match m.cursor {
        CursorKind::Index { limit, .. } => b.sub(limit, t_rem),
        CursorKind::Ptr { .. } => t_ptr,
    };
    let is_done = b.icmp(ICmpPred::Eq, t_rem, c0);
    b.branch(is_done, bb_merge_exit, bb_scalar_entry);

    // `bb_scalar_entry`: feeds `hdr` from either `bb_guard` (not vectorized) or `bb_tail_chk` (1 word left).
    b.switch_to_block(bb_scalar_entry);
    let (_, sc_cursor) = b.phi(cursor_ty, &[(bb_guard, cursor_init), (bb_tail_chk, t_cursor)]);
    let (_, sc_acc) = b.phi(m.acc_ty, &[(bb_guard, m.acc_init), (bb_tail_chk, t_acc)]);
    b.jump(m.hdr);

    // `bb_merge_exit`: joins vectorized exact-exit and scalar loop exit.
    b.switch_to_block(bb_merge_exit);
    let (_, final_acc) = b.phi(m.acc_ty, &[(m.hdr, m.acc_next), (bb_tail_chk, t_acc)]);
    let (_, final_cursor) = b.phi(cursor_ty, &[(m.hdr, cursor_next), (bb_tail_chk, t_cursor)]);
    b.jump(m.exit_bb);
    let _ = b;

    set_phi_incoming(func, cursor_phi_iid, m.entry_pred, bb_scalar_entry, sc_cursor);
    set_phi_incoming(func, m.acc_phi_iid, m.entry_pred, bb_scalar_entry, sc_acc);

    for bi in 0..func.blocks.len() {
        let bb = BlockId::from_usize(bi);
        if bb == m.hdr || bb == bb_merge_exit {
            continue;
        }
        let iids: Vec<InstId> = func.block_insts(bb).collect();
        for iid in iids {
            replace_use_in_inst(func, iid, m.acc_next, final_acc);
            replace_use_in_inst(func, iid, cursor_next, final_cursor);
        }
    }
}

pub(super) fn run(
    func: &mut Function,
    cfg: &OptPipelineConfig,
    analyses: &mut FunctionAnalysisCache,
) -> bool {
    if !matches!(cfg.level, OptLevel::Default | OptLevel::Aggressive)
        || crate::optimize_for_size(cfg.level)
        || cfg.target.target.arch != Arch::AArch64
        || func.blocks.len() < 3
    {
        return false;
    }
    if !func.insts.iter().any(|i| i.op == Opcode::Popcnt) {
        return false;
    }

    let mut transformed: FxHashSet<BlockId> = FxHashSet::default();
    let mut changed = false;
    loop {
        let next = {
            let (cfg_info, _dom, loops) = analyses.cfg_dom_loops(func);
            let mut hit = None;
            for lp in &loops.loops {
                if transformed.contains(&lp.header) {
                    continue;
                }
                if let Some(m) = match_popcnt_loop(func, cfg_info, lp) {
                    hit = Some(m);
                    break;
                }
            }
            hit
        };
        let Some(m) = next else {
            break;
        };
        transformed.insert(m.hdr);
        apply_popcnt_simd(func, &m);
        analyses.invalidate(crate::pipeline::PreservedAnalyses::NONE);
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::super::SwarToSimdPass;
    use crate::pipeline::{OptPipeline, OptPipelineConfig};
    use wz_ir::{
        ICmpPred, InstFlags, InterpConfig, InterpStatus, InterpValue, Interpreter, ModuleBuilder,
        Opcode, TypeId, verify_module,
    };
    use wz_target::{CallingConv, OptLevel, TargetSpec};

    #[test]
    fn bottom_tested_u64_popcnt_index_u32_acc_matches_scalar_across_lengths() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "bitmap_popcnt_u32",
            vec![TypeId::PTR, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let [entry, lp, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let (base, n) = (b.param(0), b.param(1));
            let z64 = b.const_int(TypeId::I64, 0);
            let z32 = b.const_int(TypeId::I32, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let c3 = b.const_int(TypeId::I64, 3);
            let empty = b.icmp(ICmpPred::Eq, n, z64);
            b.branch(empty, exit, lp);

            b.switch_to_block(lp);
            let (i_phi, i) = b.phi(TypeId::I64, &[(entry, z64)]);
            let (a_phi, acc) = b.phi(TypeId::I32, &[(entry, z32)]);
            let off = b.binop(Opcode::Shl, InstFlags::NONE, i, c3);
            let p = b.ptr_offset(base, off);
            let w = b.load(p, TypeId::I64, 8);
            let pc64 = b.unop(Opcode::Popcnt, InstFlags::NONE, w);
            let pc32 = b.cast(Opcode::Trunc, pc64, TypeId::I32);
            let acc_n = b.add(acc, pc32);
            let i_n = b.add(i, c1);
            b.add_phi_incoming(i_phi, lp, i_n);
            b.add_phi_incoming(a_phi, lp, acc_n);
            let cont = b.icmp(ICmpPred::Ne, i_n, n);
            b.branch(cont, lp, exit);

            b.switch_to_block(exit);
            let (_, out) = b.phi(TypeId::I32, &[(entry, z32), (lp, acc_n)]);
            b.ret(&[out]);
            b.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SwarToSimdPass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();
        assert!(
            opt.defined_func(fid)
                .unwrap()
                .insts
                .iter()
                .any(|i| i.op == Opcode::VecPopcnt),
            "expected VecPopcnt emission"
        );

        for n in [0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 23, 24, 31, 32, 247, 248, 249, 260] {
            let mut raw = vec![0u8; (n.max(1)) * 8];
            for k in 0..n {
                let word = (k as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55aa_55aa_f00d_cafe;
                raw[k * 8..(k + 1) * 8].copy_from_slice(&word.to_le_bytes());
            }
            let mut vr = Interpreter::new(&orig, InterpConfig::default());
            let mut vo = Interpreter::new(&opt, InterpConfig::default());
            let pr = vr.memory_mut().alloc_external(&raw, 8, false);
            let po = vo.memory_mut().alloc_external(&raw, 8, false);
            let ar = [InterpValue::Ptr(pr), InterpValue::i64(n as i64)];
            let ao = [InterpValue::Ptr(po), InterpValue::i64(n as i64)];
            let InterpStatus::Returned(rr) = vr.run(fid, &ar).unwrap().status else {
                panic!("ref");
            };
            let InterpStatus::Returned(ro) = vo.run(fid, &ao).unwrap().status else {
                panic!("opt");
            };
            assert_eq!(rr[0].as_u64(), ro[0].as_u64(), "n={n}");
        }
    }

    #[test]
    fn bottom_tested_u64_popcnt_ptr_i64_xor_matches_scalar() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "ptr_popcnt_xor_i64",
            vec![TypeId::PTR, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(fid);
            let [entry, lp, exit] = std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let (base, n, mask) = (b.param(0), b.param(1), b.param(2));
            let z64 = b.const_int(TypeId::I64, 0);
            let c3 = b.const_int(TypeId::I64, 3);
            let c8 = b.const_int(TypeId::I64, 8);
            let bytes = b.binop(Opcode::Shl, InstFlags::NONE, n, c3);
            let end = b.ptr_offset(base, bytes);
            let empty = b.icmp(ICmpPred::Eq, base, end);
            b.branch(empty, exit, lp);

            b.switch_to_block(lp);
            let (p_phi, p) = b.phi(TypeId::PTR, &[(entry, base)]);
            let (a_phi, acc) = b.phi(TypeId::I64, &[(entry, z64)]);
            let w = b.load(p, TypeId::I64, 8);
            let x = b.binop(Opcode::Xor, InstFlags::NONE, w, mask);
            let pc = b.unop(Opcode::Popcnt, InstFlags::NONE, x);
            let acc_n = b.add(acc, pc);
            let p_n = b.ptr_offset(p, c8);
            b.add_phi_incoming(p_phi, lp, p_n);
            b.add_phi_incoming(a_phi, lp, acc_n);
            let cont = b.icmp(ICmpPred::Ne, p_n, end);
            b.branch(cont, lp, exit);

            b.switch_to_block(exit);
            let (_, out) = b.phi(TypeId::I64, &[(entry, z64), (lp, acc_n)]);
            b.ret(&[out]);
            b.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let mut pipe = OptPipeline::empty(OptPipelineConfig::for_level(OptLevel::Aggressive, target));
        pipe.add_function_pass(SwarToSimdPass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();
        assert!(
            opt.defined_func(fid)
                .unwrap()
                .insts
                .iter()
                .any(|i| i.op == Opcode::VecPopcnt),
            "expected VecPopcnt emission on ptr-IV xor loop"
        );
        let mask: i64 = -0x55aa_1234_5678_9abci64;
        for n in [0usize, 1, 2, 7, 8, 9, 15, 16, 33, 250] {
            let mut raw = vec![0u8; (n.max(1)) * 8];
            for k in 0..n {
                let word = (k as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
                raw[k * 8..(k + 1) * 8].copy_from_slice(&word.to_le_bytes());
            }
            let mut vr = Interpreter::new(&orig, InterpConfig::default());
            let mut vo = Interpreter::new(&opt, InterpConfig::default());
            let pr = vr.memory_mut().alloc_external(&raw, 8, false);
            let po = vo.memory_mut().alloc_external(&raw, 8, false);
            let ar = [InterpValue::Ptr(pr), InterpValue::i64(n as i64), InterpValue::i64(mask)];
            let ao = [InterpValue::Ptr(po), InterpValue::i64(n as i64), InterpValue::i64(mask)];
            let InterpStatus::Returned(rr) = vr.run(fid, &ar).unwrap().status else { panic!("ref") };
            let InterpStatus::Returned(ro) = vo.run(fid, &ao).unwrap().status else { panic!("opt") };
            assert_eq!(rr[0].as_u64(), ro[0].as_u64(), "ptr n={n}");
        }
    }
}
