//! 8-wide AVX2 `V256_F64` (x86-64) batch distance pre-filter with `tzcnt`+`blsr` hit draining
//! for strided 2D pair loops (`for j in (0..N).step_by(S) { if j != i && dist2(a[j], ref) < r { ... } }`).
//!
//! Probes 8 consecutive stride-`S` elements (`S = 2` or `S = 4`) in parallel using four
//! `V256_F64` vectors (`vsubpd + vmulpd + vpshufd + vaddpd + vcmppd + vmovmskpd`) and packs
//! their match bits into a 16-bit mask at even bit positions `{0,2,4,6,8,10,12,14}`.
//! - When `mask16 == 0`, all 8 elements are skipped in one batch.
//! - When `mask16 != 0`, a branchless `tzcnt` + `blsr` (`mask & (mask - 1)`) drain loop
//!   dispatches ONLY the matching indices through `head -> active -> latch` without ever
//!   re-probing any element in the 8-group or branching on misses.
//! - The final `1..=8` iterations always finish in the original scalar loop so exits and
//!   IEEE-754 rounding order stay 100% bit-exact (including NaNs and `j == i`).

use super::*;
use crate::passes::util::{rename_phi_pred, replace_terminator_target};
use crate::pipeline::fp_loops::scan::{proven_readable_bytes, proven_readable_bytes_if_nonnull};
use Opcode::*;
use wz_ir::{FCmpPred, FunctionBuilder};

const I: TypeId = TypeId::I64;
const I32: TypeId = TypeId::I32;
const V256: TypeId = TypeId::V256_F64;

fn wrap_only(fl: InstFlags) -> bool {
    (fl.raw() & !(InstFlags::NSW.raw() | InstFlags::NUW.raw())) == 0
}

fn binary_args_wrap(f: &Function, v: ValueId, op: Opcode) -> Option<(ValueId, ValueId)> {
    let i = def(f, v)?;
    if i.op != op || !wrap_only(i.flags) {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(&i) else {
        return None;
    };
    Some((ValueId::new(a), ValueId::new(b)))
}

fn array_index_8_wrap(f: &Function, ptr: ValueId) -> Option<(ValueId, ValueId)> {
    let (base, bytes) = binary_args(f, ptr, Opcode::PtrOffset)?;
    let (idx, scale) = binary_args_wrap(f, bytes, Opcode::Shl)?;
    (const_int_of(f, scale)? == (3, 64) && f.value_type(idx)? == TypeId::I64)
        .then_some((base, idx))
}

struct StridedPlan {
    entry: BlockId,
    head: BlockId,
    latch: BlockId,
    exit: BlockId,
    iv_phi: InstId,
    iv_init: ValueId,
    iv_next: ValueId,
    latch_cond: ValueId,
    /// `(head_phi_id, head_phi_val, entry_init, latch_incoming, ty)`
    states: Vec<(InstId, ValueId, ValueId, ValueId, TypeId)>,
    base: ValueId,
    reference: ValueId,
    ref_first: bool,
    lane0_first: bool,
    threshold: ValueId,
    limit: u128,
    stride: u128,
    pred: FCmpPred,
    needs_nonnull: bool,
}

fn is_outside(f: &Function, lp: &LoopInfo, v: ValueId) -> bool {
    let Some(m) = f.value_meta(v) else {
        return false;
    };
    m.flags.contains(ValueFlags::IS_PARAM) || !lp.blocks.contains(&f.inst_links[m.def as usize].block)
}

fn analyze(
    f: &Function,
    module: Option<&Module>,
    g: &CfgInfo,
    lp: &LoopInfo,
) -> Option<StridedPlan> {
    let head = lp.header;
    let entry = lp.preheader?;
    let &[latch] = lp.latches.as_slice() else {
        return None;
    };
    if lp.blocks.len() != 4
        || g.preds(head).len() != 2
        || f.blocks[entry.index()].region.is_valid()
        || !matches!(
            f.insts[f.blocks[entry.index()].last_inst.index()].op,
            Jump | Branch
        )
    {
        return None;
    }
    let entry_term = f.insts[f.blocks[entry.index()].last_inst.index()];
    if entry_term.op == Branch {
        let ops = f.inst_raw_operands(&entry_term);
        if ops.len() != 3 || (ops[1] == head.raw()) == (ops[2] == head.raw()) {
            return None;
        }
    }

    let term = |bb: BlockId| f.insts[f.blocks[bb.index()].last_inst.index()];

    // Latch: `[state_merges..., iv_next = add(iv, stride), icmp.slt(iv_next, limit), br(head, exit)]`.
    let l_term = term(latch);
    if l_term.op != Branch {
        return None;
    }
    let &[lc_raw, lt_raw, le_raw] = f.inst_raw_operands(&l_term) else {
        return None;
    };
    let exit = BlockId::new(le_raw);
    if lt_raw != head.raw() || lp.blocks.contains(&exit) {
        return None;
    }
    let latch_cond = ValueId::new(lc_raw);
    let l_cmp = def(f, latch_cond)?;
    if l_cmp.op != ICmp || l_cmp.flags != InstFlags::NONE || l_cmp.aux != ICmpPred::Slt as u16 {
        return None;
    }
    let &[lcl, lcr] = f.inst_raw_operands(&l_cmp) else {
        return None;
    };
    let iv_next = ValueId::new(lcl);
    let (limit, 64) = const_int_of(f, ValueId::new(lcr))? else {
        return None;
    };
    let (iv_a, iv_b) = binary_args_wrap(f, iv_next, Add)?;
    let (iv, stride) = if let Some((s, 64)) = const_int_of(f, iv_b) {
        (iv_a, s)
    } else if let Some((s, 64)) = const_int_of(f, iv_a) {
        (iv_b, s)
    } else {
        return None;
    };
    if !matches!(stride, 2 | 4) || limit < stride * 16 || limit > (1u128 << 26) {
        return None;
    }

    // Header: branch `head -> cmp_bb | latch` (e.g. `j != i`).
    let h_term = term(head);
    if h_term.op != Branch {
        return None;
    }
    let &[hc_raw, ht_raw, he_raw] = f.inst_raw_operands(&h_term) else {
        return None;
    };
    let (ht, he) = (BlockId::new(ht_raw), BlockId::new(he_raw));
    let cmp_bb = if he == latch && lp.blocks.contains(&ht) && ht != head && ht != latch {
        ht
    } else if ht == latch && lp.blocks.contains(&he) && he != head && he != latch {
        he
    } else {
        return None;
    };
    if g.preds(cmp_bb) != [head] {
        return None;
    }

    // `cmp_bb`: ONLY `fcmp(dist2, threshold)` + `br(active, latch)`.
    let mut cmp_insts = Vec::new();
    for id in f.block_insts(cmp_bb) {
        let ins = f.insts[id.index()];
        if !matches!(ins.op, ConstFloat | ConstZero) {
            cmp_insts.push(ins);
        }
    }
    let [fcmp_ins, cbr_ins] = cmp_insts.as_slice() else {
        return None;
    };
    if fcmp_ins.op != FCmp || fcmp_ins.flags != InstFlags::NONE || cbr_ins.op != Branch {
        return None;
    }
    let &[cbc, cbt, cbe] = f.inst_raw_operands(cbr_ins) else {
        return None;
    };
    if cbc != fcmp_ins.result.raw() {
        return None;
    }
    let (mut pred, active) = match (BlockId::new(cbt), BlockId::new(cbe)) {
        (act, sk)
            if sk == latch
                && lp.blocks.contains(&act)
                && act != head
                && act != cmp_bb
                && act != latch =>
        {
            (FCmpPred::from_u16(fcmp_ins.aux)?, act)
        }
        _ => return None,
    };
    if g.preds(active) != [cmp_bb]
        || term(active).op != Jump
        || f.inst_raw_operands(&term(active)) != [latch.raw()]
    {
        return None;
    }

    // Verify `head` instructions and collect Phis.
    let mut iv_phi_id: Option<(InstId, ValueId)> = None;
    let mut states: Vec<(InstId, ValueId, ValueId, ValueId, TypeId)> = Vec::new();
    let mut loads = 0usize;
    let mut load_val = ValueId::INVALID;
    for id in f.block_insts(head) {
        let ins = f.insts[id.index()];
        match ins.op {
            Phi => {
                if ins.flags != InstFlags::NONE || ins.ops_len != 4 {
                    return None;
                }
                let init = incoming(f, ins, entry)?;
                let back = incoming(f, ins, latch)?;
                let ty = f.value_type(ins.result)?;
                if ins.result == iv {
                    if back != iv_next || const_int_of(f, init) != Some((0, 64)) {
                        return None;
                    }
                    iv_phi_id = Some((id, init));
                } else {
                    states.push((id, ins.result, init, back, ty));
                }
            }
            Load => {
                if ins.flags != InstFlags::NONE
                    || ins.aux != 0
                    || f.value_type(ins.result) != Some(V)
                {
                    return None;
                }
                loads += 1;
                load_val = ins.result;
            }
            Shl | Add => {
                if !wrap_only(ins.flags) {
                    return None;
                }
            }
            ConstInt | ConstZero | ConstFloat | PtrOffset | FSub | FMul | FAdd
            | VecExtractLane | VecReduceAdd | ICmp | Branch => {
                if ins.flags != InstFlags::NONE {
                    return None;
                }
            }
            _ => return None,
        }
    }
    let (iv_phi, iv_init) = iv_phi_id?;
    if loads != 1 || states.is_empty() || states.len() > 3 {
        return None;
    }

    // Verify `latch` passes EVERY state Phi through unchanged from BOTH `head` and `cmp_bb`.
    let mut latch_phi_count = 0usize;
    for id in f.block_insts(latch) {
        let ins = f.insts[id.index()];
        match ins.op {
            Phi => {
                let &(_, s_val, _, _s_back, _) =
                    states.iter().find(|s| s.3 == ins.result)?;
                if incoming(f, ins, head) != Some(s_val)
                    || incoming(f, ins, cmp_bb) != Some(s_val)
                    || incoming(f, ins, active).is_none()
                {
                    return None;
                }
                latch_phi_count += 1;
            }
            Add => {
                if !wrap_only(ins.flags) {
                    return None;
                }
            }
            ConstInt | ConstZero | ICmp | Branch => {
                if ins.flags != InstFlags::NONE {
                    return None;
                }
            }
            _ => return None,
        }
    }
    if latch_phi_count != states.len() {
        return None;
    }
    let _ = hc_raw;

    // Match distance expression feeding `fcmp_ins`.
    let &[fl_raw, fr_raw] = f.inst_raw_operands(fcmp_ins) else {
        return None;
    };
    let (fl, fr) = (ValueId::new(fl_raw), ValueId::new(fr_raw));
    let (dist2, threshold) = if is_outside(f, lp, fr) {
        (fl, fr)
    } else if is_outside(f, lp, fl) {
        pred = swap_fcmp_pred(pred)?;
        (fr, fl)
    } else {
        return None;
    };
    if !matches!(
        pred,
        FCmpPred::Olt | FCmpPred::Ole | FCmpPred::Ogt | FCmpPred::Oge
    ) {
        return None;
    }

    // Match `dist2 = sq[0] + sq[1]` (or `sq[1] + sq[0]`, or `vec_reduce_add(sq)`).
    let d_ins = def(f, dist2)?;
    let (sq_val, lane0_first) = if d_ins.op == VecReduceAdd && d_ins.flags == InstFlags::NONE {
        let &[sq] = f.inst_raw_operands(&d_ins) else {
            return None;
        };
        (ValueId::new(sq), true)
    } else if d_ins.op == FAdd && d_ins.flags == InstFlags::NONE {
        let &[ea, eb] = f.inst_raw_operands(&d_ins) else {
            return None;
        };
        let (ia, ib) = (def(f, ValueId::new(ea))?, def(f, ValueId::new(eb))?);
        if ia.op != VecExtractLane || ib.op != VecExtractLane {
            return None;
        }
        let (&[va], &[vb]) = (f.inst_raw_operands(&ia), f.inst_raw_operands(&ib)) else {
            return None;
        };
        if va != vb {
            return None;
        }
        match (ia.aux, ib.aux) {
            (0, 1) => (ValueId::new(va), true),
            (1, 0) => (ValueId::new(va), false),
            _ => return None,
        }
    } else {
        return None;
    };

    let (ma, mb) = binary_args(f, sq_val, FMul)?;
    if ma != mb || f.value_type(ma) != Some(V) {
        return None;
    }
    let (sa, sb) = binary_args(f, ma, FSub)?;
    let (reference, ref_first) = if sa == load_val && is_outside(f, lp, sb) {
        (sb, false)
    } else if sb == load_val && is_outside(f, lp, sa) {
        (sa, true)
    } else {
        return None;
    };

    let ld_ins = def(f, load_val)?;
    let &[lp_raw, 8] = f.inst_raw_operands(&ld_ins) else {
        return None;
    };
    let (base, idx) = array_index_8_wrap(f, ValueId::new(lp_raw))?;
    if idx != iv || !is_outside(f, lp, base) {
        return None;
    }

    // Memory safety: 8-wide batch reads up to `(cursor + 8 * stride) * 8 <= limit * 8` bytes.
    let needed_bytes = u64::try_from(limit).ok()?.checked_mul(8)?;
    let needs_nonnull = if proven_readable_bytes(f, module, g, base) >= needed_bytes {
        false
    } else if proven_readable_bytes_if_nonnull(f, module, g, base) >= needed_bytes {
        true
    } else {
        return None;
    };

    Some(StridedPlan {
        entry,
        head,
        latch,
        exit,
        iv_phi,
        iv_init,
        iv_next,
        latch_cond,
        states,
        base,
        reference,
        ref_first,
        lane0_first,
        threshold,
        limit,
        stride,
        pred,
        needs_nonnull,
    })
}

fn swap_fcmp_pred(p: FCmpPred) -> Option<FCmpPred> {
    Some(match p {
        FCmpPred::Olt => FCmpPred::Ogt,
        FCmpPred::Ole => FCmpPred::Oge,
        FCmpPred::Ogt => FCmpPred::Olt,
        FCmpPred::Oge => FCmpPred::Ole,
        _ => return None,
    })
}

pub(in super::super) fn transform(
    f: &mut Function,
    module: Option<&Module>,
    g: &CfgInfo,
    lp: &LoopInfo,
    arch: wz_target::Arch,
) -> bool {
    if arch != wz_target::Arch::X86_64 {
        return false;
    }
    let Some(p) = analyze(f, module, g, lp) else {
        return false;
    };

    let [vguard, top, vprobe, drain, latch_drain_check, latch_tail] =
        std::array::from_fn(|_| f.create_block());
    replace_terminator_target(f, p.entry, p.head, vguard);
    // Remove `p.latch`'s old `Branch(more, head, exit)` so we can append drain-mode dispatch.
    let old_latch_term = f.blocks[p.latch.index()].last_inst;
    f.unlink_inst(old_latch_term);

    let (
        cursor,
        top_states,
        elem_idx,
        d_states,
        rem_next,
        d_grp_base,
        c0,
        z32,
        neg1_32,
        c_step8,
        cur_phi,
        top_state_phis,
        d_grp_phi,
        d_mask_phi,
        d_state_phis,
    ) = {
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(vguard);
        let c0 = b.const_int(I, 0);
        let c1_64 = b.const_int(I, 1);
        let c3 = b.const_int(I, 3);
        let c_step8 = b.const_int(I, p.stride * 8);
        let c_bound = b.const_int(I, p.limit - p.stride * 8);
        let z32 = b.const_int(I32, 0);
        let one32 = b.const_int(I32, 1);
        let neg1_32 = b.const_int(I32, (-1i32) as u32 as u128);
        let c5_32 = b.const_int(I32, 5);
        let c4_32 = b.const_int(I32, 4);
        let c8_32 = b.const_int(I32, 8);
        let c12_32 = b.const_int(I32, 12);

        // `[rx, ry, rx, ry]` via single 1-cycle `vunpcklpd` (`&[0, 4, 2, 6]` on splats).
        let rx = b.vec_extract_lane(p.reference, 0);
        let ry = b.vec_extract_lane(p.reference, 1);
        let rx256 = b.vec_splat(rx, V256);
        let ry256 = b.vec_splat(ry, V256);
        let ref256 = b.vec_shuffle(rx256, ry256, &[0, 4, 2, 6]);
        let thresh256 = b.vec_splat(p.threshold, V256);

        let offs_bytes: [ValueId; 8] =
            std::array::from_fn(|k| b.const_int(I, (k as u128) * p.stride * 8));

        if p.needs_nonnull {
            let bi = b.cast(PtrToInt, p.base, I);
            let nn = b.icmp(ICmpPred::Ne, bi, c0);
            b.branch(nn, top, p.head);
            b.set_branch_weight(vguard, 64, 1);
        } else {
            b.jump(top);
        }

        b.switch_to_block(top);
        let (cur_phi, cursor) = b.phi(I, &[(vguard, p.iv_init)]);
        let mut top_state_phis: Vec<(InstId, ValueId)> = Vec::with_capacity(p.states.len());
        for &(_, _, init, _, ty) in &p.states {
            top_state_phis.push(b.phi(ty, &[(vguard, init)]));
        }
        let can_batch = b.icmp(ICmpPred::Ult, cursor, c_bound);
        b.branch(can_batch, vprobe, p.head);
        b.set_branch_weight(top, 64, 4);

        b.switch_to_block(vprobe);
        let bytes = b.binop(Shl, InstFlags::NONE, cursor, c3);
        let ptr0 = b.ptr_offset(p.base, bytes);
        let pair_mask: &[u8] = &[0, 1, 4, 5];
        let swap_mask: &[u8] = &[1, 0, 3, 2];

        let mut masks = [z32; 4];
        for pair in 0..4usize {
            let vec_pair = if p.stride == 4 {
                let pa = if pair == 0 {
                    ptr0
                } else {
                    b.ptr_offset(ptr0, offs_bytes[pair * 2])
                };
                let pb = b.ptr_offset(ptr0, offs_bytes[pair * 2 + 1]);
                let qa = b.load(pa, V256, 8);
                let qb = b.load(pb, V256, 8);
                b.vec_shuffle(qa, qb, pair_mask)
            } else {
                let pa = if pair == 0 {
                    ptr0
                } else {
                    b.ptr_offset(ptr0, offs_bytes[pair * 2])
                };
                b.load(pa, V256, 8)
            };
            let diff = if p.ref_first {
                b.binop(FSub, InstFlags::NONE, ref256, vec_pair)
            } else {
                b.binop(FSub, InstFlags::NONE, vec_pair, ref256)
            };
            let sq = b.binop(FMul, InstFlags::NONE, diff, diff);
            let sw = b.vec_shuffle(sq, sq, swap_mask);
            let sum = if p.lane0_first {
                b.binop(FAdd, InstFlags::NONE, sq, sw)
            } else {
                b.binop(FAdd, InstFlags::NONE, sw, sq)
            };
            let cmp = b.fcmp(p.pred, sum, thresh256);
            let raw_m = b.vec_movemask(cmp, I32);
            masks[pair] = b.binop(And, InstFlags::NONE, raw_m, c5_32);
        }
        let s1 = b.binop(Shl, InstFlags::NONE, masks[1], c4_32);
        let s2 = b.binop(Shl, InstFlags::NONE, masks[2], c8_32);
        let s3 = b.binop(Shl, InstFlags::NONE, masks[3], c12_32);
        let m01 = b.binop(Or, InstFlags::NONE, masks[0], s1);
        let m23 = b.binop(Or, InstFlags::NONE, s2, s3);
        let mask16 = b.binop(Or, InstFlags::NONE, m01, m23);
        let next8 = b.binop(Add, InstFlags::NONE, cursor, c_step8);
        let all_miss = b.icmp(ICmpPred::Eq, mask16, z32);
        b.branch(all_miss, top, drain);
        b.set_branch_weight(vprobe, 24, 40);
        b.add_phi_incoming(cur_phi, vprobe, next8);
        for &(sp, sv) in &top_state_phis {
            b.add_phi_incoming(sp, vprobe, sv);
        }

        b.switch_to_block(drain);
        let (d_grp_phi, d_grp_base) = b.phi(I, &[(vprobe, cursor)]);
        let (d_mask_phi, d_mask) = b.phi(I32, &[(vprobe, mask16)]);
        let mut d_state_phis: Vec<(InstId, ValueId)> = Vec::with_capacity(p.states.len());
        for (idx, &(_, _, _, _, ty)) in p.states.iter().enumerate() {
            d_state_phis.push(b.phi(ty, &[(vprobe, top_state_phis[idx].1)]));
        }
        let tz32 = b.unop(Ctz, InstFlags::NONE, d_mask);
        let tz64 = b.cast(ZExt, tz32, I);
        let elem_off = if p.stride == 4 {
            b.binop(Shl, InstFlags::NONE, tz64, c1_64)
        } else {
            tz64
        };
        let elem_idx = b.binop(Add, InstFlags::NONE, d_grp_base, elem_off);
        let m_minus1 = b.binop(Sub, InstFlags::NONE, d_mask, one32);
        let rem_next = b.binop(And, InstFlags::NONE, d_mask, m_minus1);
        b.jump(p.head);

        let top_svs: Vec<ValueId> = top_state_phis.iter().map(|&(_, v)| v).collect();
        let d_svs: Vec<ValueId> = d_state_phis.iter().map(|&(_, v)| v).collect();
        (
            cursor,
            top_svs,
            elem_idx,
            d_svs,
            rem_next,
            d_grp_base,
            c0,
            z32,
            neg1_32,
            c_step8,
            cur_phi,
            top_state_phis,
            d_grp_phi,
            d_mask_phi,
            d_state_phis,
        )
    };

    // Insert `rem_mask` and `grp_base` Phis at top of `p.head` (before `p.iv_phi`).
    let mut rem_words = vec![
        top.raw(),
        neg1_32.raw(),
        drain.raw(),
        rem_next.raw(),
        latch_tail.raw(),
        neg1_32.raw(),
    ];
    let mut grp_words = vec![
        top.raw(),
        c0.raw(),
        drain.raw(),
        d_grp_base.raw(),
        latch_tail.raw(),
        c0.raw(),
    ];
    if p.needs_nonnull {
        rem_words.extend([vguard.raw(), neg1_32.raw()]);
        grp_words.extend([vguard.raw(), c0.raw()]);
    }
    let h_rem = before(f, p.iv_phi, Phi, I32, &rem_words, 0);
    let h_grp = before(f, p.iv_phi, Phi, I, &grp_words, 0);

    {
        let mut b = FunctionBuilder::new(f);
        // Dispatch at the end of `p.latch`: tail mode (`h_rem < 0`) vs drain mode (`h_rem >= 0`).
        b.switch_to_block(p.latch);
        let is_tail = b.icmp(ICmpPred::Slt, h_rem, z32);
        b.branch(is_tail, latch_tail, latch_drain_check);
        b.set_branch_weight(p.latch, 4, 60);

        b.switch_to_block(latch_drain_check);
        let has_more = b.icmp(ICmpPred::Ne, h_rem, z32);
        let grp_adv = b.binop(Add, InstFlags::NONE, h_grp, c_step8);
        b.branch(has_more, drain, top);
        b.set_branch_weight(latch_drain_check, 32, 32);

        b.add_phi_incoming(d_grp_phi, latch_drain_check, h_grp);
        b.add_phi_incoming(d_mask_phi, latch_drain_check, h_rem);
        b.add_phi_incoming(cur_phi, latch_drain_check, grp_adv);
        for (idx, &(_, _, _, s_back, _)) in p.states.iter().enumerate() {
            b.add_phi_incoming(d_state_phis[idx].0, latch_drain_check, s_back);
            b.add_phi_incoming(top_state_phis[idx].0, latch_drain_check, s_back);
        }

        b.switch_to_block(latch_tail);
        b.branch(p.latch_cond, p.head, p.exit);
        b.set_branch_weight(latch_tail, 32, 8);
    }

    // Rename any `p.exit` Phi predecessor from `p.latch` to `latch_tail`.
    rename_phi_pred(f, p.exit, p.latch, latch_tail);

    // Rewire `p.head` Phis from `top` (tail entry), `drain` (batch hits), `latch_tail` (scalar tail), and `vguard`.
    let mut iv_words = vec![
        top.raw(),
        cursor.raw(),
        drain.raw(),
        elem_idx.raw(),
        latch_tail.raw(),
        p.iv_next.raw(),
    ];
    if p.needs_nonnull {
        iv_words.extend([vguard.raw(), p.iv_init.raw()]);
    }
    let iv_ops = f.push_operands(&iv_words);
    f.insts[p.iv_phi.index()].ops_start = iv_ops.0;
    f.insts[p.iv_phi.index()].ops_len = iv_ops.1;

    for (idx, &(phi_id, _, init, s_back, _)) in p.states.iter().enumerate() {
        let mut words = vec![
            top.raw(),
            top_states[idx].raw(),
            drain.raw(),
            d_states[idx].raw(),
            latch_tail.raw(),
            s_back.raw(),
        ];
        if p.needs_nonnull {
            words.extend([vguard.raw(), init.raw()]);
        }
        let ops = f.push_operands(&words);
        f.insts[phi_id.index()].ops_start = ops.0;
        f.insts[phi_id.index()].ops_len = ops.1;
    }

    true
}

/// Runs `scan_strided` on all eligible 4-block inner loops in `f` (used post-SLP on `x86-64-v3`).
pub(in super::super) fn run_on_function(
    f: &mut Function,
    module: Option<&Module>,
    cfg: &OptPipelineConfig,
) -> bool {
    if cfg.target.target.arch != wz_target::Arch::X86_64
        || f.meta.cold
        || f.blocks.len() < 5
        || !f.insts.iter().any(|i| i.op == Opcode::FCmp)
    {
        return false;
    }
    let mut any = false;
    for _ in 0..4 {
        let g = CfgInfo::compute(f);
        let dom = crate::analysis::DomTree::compute(f, &g);
        let loops = crate::analysis::LoopForest::compute(f, &g, &dom);
        let mut changed = false;
        for lp in loops.loops.iter().rev() {
            if !lp.children.is_empty()
                || lp.blocks.len() != 4
                || f.blocks[lp.header.index()].cold
                || lp
                    .blocks
                    .iter()
                    .any(|b| f.blocks[b.index()].region.is_valid())
            {
                continue;
            }
            if transform(f, module, &g, lp, wz_target::Arch::X86_64) {
                f.recompute_cfg();
                changed = true;
                any = true;
                break;
            }
        }
        if !changed {
            break;
        }
    }
    any
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fuzz::{diff_check_module, diff_check_pass};
    use wz_ir::{CallingConv, InterpConfig, InterpValue, ModuleBuilder, verify_module};
    use wz_target::{OptLevel, TargetSpec};

    const F: TypeId = TypeId::F64;

    #[test]
    fn strided_v256_distance_probe_matches_scalar_including_self_and_nan() {
        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let id = mb.declare_function("boids_inner", vec![I, F], vec![I], CallingConv::Rust);
        let mut b = mb.build_function(id);
        let [entry, head, cmp_bb, active, latch, exit] =
            std::array::from_fn(|_| b.create_block());
        b.switch_to_block(entry);
        let self_i = b.param(0);
        let thresh = b.param(1);
        let n_elems = 128u128; // 32 boids * 4 f64s
        let slot = b.create_slot((n_elems * 8) as u32, 8);
        let base = b.addr_of_slot(slot);
        for k in 0..32u128 {
            let x = b.const_f64((k as f64) * 0.17);
            let y = b.const_f64(((k * 5) % 13) as f64 * 0.13);
            let vx = b.const_f64(0.25);
            let vy = b.const_f64(-0.5);
            for (j, val) in [x, y, vx, vy].into_iter().enumerate() {
                let off = b.const_int(I, (k * 4 + j as u128) * 8);
                let p = b.ptr_offset(base, off);
                b.store(p, val, 8);
            }
        }
        let c0 = b.const_int(I, 0);
        let c1 = b.const_int(I, 1);
        let c3 = b.const_int(I, 3);
        let c4 = b.const_int(I, 4);
        let clim = b.const_int(I, n_elems);
        let zf = b.const_f64(0.0);
        let zvec = b.vec_splat(zf, V);
        let self_off = b.binop(Shl, InstFlags::NONE, self_i, c3);
        let self_ptr = b.ptr_offset(base, self_off);
        let ref_xy = b.load(self_ptr, V, 8);
        b.jump(head);

        b.switch_to_block(head);
        let (acc_p, acc) = b.phi(V, &[(entry, zvec)]);
        let (iv_p, iv) = b.phi(I, &[(entry, c0)]);
        let (cnt_p, cnt) = b.phi(I, &[(entry, c0)]);
        let off = b.binop(Shl, InstFlags::NONE, iv, c3);
        let ptr = b.ptr_offset(base, off);
        let xy = b.load(ptr, V, 8);
        let d = b.binop(FSub, InstFlags::NONE, xy, ref_xy);
        let sq = b.binop(FMul, InstFlags::NONE, d, d);
        let sq1 = b.vec_extract_lane(sq, 1);
        let sq0 = b.vec_extract_lane(sq, 0);
        let dist2 = b.binop(FAdd, InstFlags::NONE, sq0, sq1);
        let ne_self = b.icmp(ICmpPred::Ne, self_i, iv);
        b.branch(ne_self, cmp_bb, latch);

        b.switch_to_block(cmp_bb);
        let in_rad = b.fcmp(FCmpPred::Olt, dist2, thresh);
        b.branch(in_rad, active, latch);

        b.switch_to_block(active);
        let acc2 = b.binop(FAdd, InstFlags::NONE, acc, d);
        let cnt2 = b.binop(Add, InstFlags::NONE, cnt, c1);
        b.jump(latch);

        b.switch_to_block(latch);
        let (_, m_acc) = b.phi(V, &[(head, acc), (cmp_bb, acc), (active, acc2)]);
        let (_, m_cnt) = b.phi(I, &[(head, cnt), (cmp_bb, cnt), (active, cnt2)]);
        let next = b.binop(Add, InstFlags::NONE, iv, c4);
        let more = b.icmp(ICmpPred::Slt, next, clim);
        b.branch(more, head, exit);
        b.add_phi_incoming(acc_p, latch, m_acc);
        b.add_phi_incoming(iv_p, latch, next);
        b.add_phi_incoming(cnt_p, latch, m_cnt);

        b.switch_to_block(exit);
        let ax = b.vec_extract_lane(m_acc, 0);
        let ay = b.vec_extract_lane(m_acc, 1);
        let sum = b.binop(FAdd, InstFlags::NONE, ax, ay);
        let bits = b.cast(Opcode::Bitcast, sum, I);
        let res = b.binop(Xor, InstFlags::NONE, bits, m_cnt);
        b.ret(&[res]);
        b.finish();

        let before = mb.finish();
        verify_module(&before).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let after = diff_check_pass(
            &before,
            &FpLoops,
            id,
            &[InterpValue::i64(4), InterpValue::f64(0.5)],
            cfg,
            InterpConfig::default(),
        )
        .unwrap();
        verify_module(&after).unwrap();
        assert!(
            after
                .defined_func(id)
                .unwrap()
                .insts
                .iter()
                .any(|i| i.op == Opcode::VecMovemask),
            "expected scan_strided to emit V256 batch probe"
        );
        for self_idx in [0i64, 4, 12, 28, 60, 124] {
            for r in [0.0, 0.06, 0.5, 100.0, f64::NAN] {
                diff_check_module(
                    &before,
                    &after,
                    id,
                    &[InterpValue::i64(self_idx), InterpValue::f64(r)],
                    InterpConfig::default(),
                )
                .unwrap();
            }
        }
    }
}
