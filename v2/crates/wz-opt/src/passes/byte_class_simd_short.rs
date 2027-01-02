//! Short-string (4..=15 byte) overlapping AArch64 NEON fast paths for `byte_class_simd`.
//!
//! Handles remaining lengths `8..=15` (via two overlapping `F64` loads packed into one
//! `V128_I8` vector) and `4..=7` (via two overlapping `F32` loads packed into lanes `0..8`
//! of a `V128_I8` vector, masking `VecMovemask` with `0x00ff`), reusing the exact same
//! `SimdPredPlan` classifier as the 16-byte main loop.
//!
//! Bottom-tested loops can consume the last byte when the latch's EOF edge can be
//! reproduced without invalidating scalar definitions. Otherwise reserve one byte.

use rustc_hash::FxHashMap;
use wz_ir::{BlockId, Function, ICmpPred, InstId, Opcode, TypeId, ValueFlags, ValueId};

use super::{
    AuxIvKind, ByteClassLoop, CursorIv, SimdPredPlan, add_phi_inc, append_const_int,
    append_const_vec16, append_term, append_val,
};

pub(super) enum SetupConsts {
    BadBytes([ValueId; 3], u8),
    BadRangePlus {
        lo: u8,
        v_lo: ValueId,
        v_span: ValueId,
        extra: [ValueId; 2],
        n_extra: u8,
    },
    GoodRange {
        lo: u8,
        v_lo: ValueId,
        v_span: ValueId,
    },
    AsciiLut {
        lo_tbl: ValueId,
        hi_tbl: ValueId,
        v_0f: ValueId,
        v_4: ValueId,
        v_zero: ValueId,
        accept_mode: bool,
    },
}

pub(super) fn emit_plan_consts(
    func: &mut Function,
    bb: BlockId,
    plan: SimdPredPlan,
) -> SetupConsts {
    match plan {
        SimdPredPlan::BadBytes(bs, n) => {
            let mut vs = [ValueId::INVALID; 3];
            for i in 0..usize::from(n) {
                vs[i] = append_const_vec16(func, bb, [bs[i]; 16]);
            }
            SetupConsts::BadBytes(vs, n)
        }
        SimdPredPlan::BadRangePlus { lo, hi, extra, n_extra } => {
            let v_lo = if lo == 0 {
                ValueId::INVALID
            } else {
                append_const_vec16(func, bb, [lo; 16])
            };
            let v_span = append_const_vec16(func, bb, [hi - lo; 16]);
            let mut evs = [ValueId::INVALID; 2];
            for i in 0..usize::from(n_extra) {
                evs[i] = append_const_vec16(func, bb, [extra[i]; 16]);
            }
            SetupConsts::BadRangePlus { lo, v_lo, v_span, extra: evs, n_extra }
        }
        SimdPredPlan::GoodRange { lo, hi } => {
            let v_lo = if lo == 0 {
                ValueId::INVALID
            } else {
                append_const_vec16(func, bb, [lo; 16])
            };
            let v_span = append_const_vec16(func, bb, [hi - lo; 16]);
            SetupConsts::GoodRange { lo, v_lo, v_span }
        }
        SimdPredPlan::AsciiAcceptLut { lo_tbl, hi_tbl } => SetupConsts::AsciiLut {
            lo_tbl: append_const_vec16(func, bb, lo_tbl),
            hi_tbl: append_const_vec16(func, bb, hi_tbl),
            v_0f: append_const_vec16(func, bb, [0x0f; 16]),
            v_4: append_const_vec16(func, bb, [4; 16]),
            v_zero: append_const_vec16(func, bb, [0; 16]),
            accept_mode: true,
        },
        SimdPredPlan::AsciiRejectLut { lo_tbl, hi_tbl } => SetupConsts::AsciiLut {
            lo_tbl: append_const_vec16(func, bb, lo_tbl),
            hi_tbl: append_const_vec16(func, bb, hi_tbl),
            v_0f: append_const_vec16(func, bb, [0x0f; 16]),
            v_4: append_const_vec16(func, bb, [4; 16]),
            v_zero: append_const_vec16(func, bb, [0; 16]),
            accept_mode: false,
        },
    }
}

pub(super) fn emit_bad_mask_vec(
    func: &mut Function,
    bb: BlockId,
    vec_v: ValueId,
    consts: &SetupConsts,
) -> ValueId {
    match *consts {
        SetupConsts::BadBytes(vs, n) => {
            let mut acc = append_val(
                func,
                bb,
                Opcode::ICmp,
                TypeId::V128_I8,
                &[vec_v.raw(), vs[0].raw()],
                ICmpPred::Eq as u16,
                ValueFlags::NONE,
            )
            .1;
            for &v in &vs[1..usize::from(n)] {
                let eq = append_val(
                    func,
                    bb,
                    Opcode::ICmp,
                    TypeId::V128_I8,
                    &[vec_v.raw(), v.raw()],
                    ICmpPred::Eq as u16,
                    ValueFlags::NONE,
                )
                .1;
                acc = append_val(
                    func,
                    bb,
                    Opcode::Or,
                    TypeId::V128_I8,
                    &[acc.raw(), eq.raw()],
                    0,
                    ValueFlags::NONE,
                )
                .1;
            }
            acc
        }
        SetupConsts::BadRangePlus { lo, v_lo, v_span, extra, n_extra } => {
            let shifted = if lo == 0 {
                vec_v
            } else {
                append_val(
                    func,
                    bb,
                    Opcode::Sub,
                    TypeId::V128_I8,
                    &[vec_v.raw(), v_lo.raw()],
                    0,
                    ValueFlags::NONE,
                )
                .1
            };
            let mut acc = append_val(
                func,
                bb,
                Opcode::ICmp,
                TypeId::V128_I8,
                &[shifted.raw(), v_span.raw()],
                ICmpPred::Ule as u16,
                ValueFlags::NONE,
            )
            .1;
            for &v in &extra[..usize::from(n_extra)] {
                let eq = append_val(
                    func,
                    bb,
                    Opcode::ICmp,
                    TypeId::V128_I8,
                    &[vec_v.raw(), v.raw()],
                    ICmpPred::Eq as u16,
                    ValueFlags::NONE,
                )
                .1;
                acc = append_val(
                    func,
                    bb,
                    Opcode::Or,
                    TypeId::V128_I8,
                    &[acc.raw(), eq.raw()],
                    0,
                    ValueFlags::NONE,
                )
                .1;
            }
            acc
        }
        SetupConsts::GoodRange { lo, v_lo, v_span } => {
            let shifted = if lo == 0 {
                vec_v
            } else {
                append_val(
                    func,
                    bb,
                    Opcode::Sub,
                    TypeId::V128_I8,
                    &[vec_v.raw(), v_lo.raw()],
                    0,
                    ValueFlags::NONE,
                )
                .1
            };
            append_val(
                func,
                bb,
                Opcode::ICmp,
                TypeId::V128_I8,
                &[shifted.raw(), v_span.raw()],
                ICmpPred::Ugt as u16,
                ValueFlags::NONE,
            )
            .1
        }
        SetupConsts::AsciiLut { lo_tbl, hi_tbl, v_0f, v_4, v_zero, accept_mode } => {
            // Compute `lm` before `hi_idx` so `lo_idx` dies immediately, keeping peak XMM
            // register pressure <= 5 (within Win64's 6 volatile XMM0..XMM5 without saving XMM6).
            let lo_idx = append_val(
                func, bb, Opcode::And, TypeId::V128_I8, &[vec_v.raw(), v_0f.raw()], 0, ValueFlags::NONE,
            ).1;
            let lm = append_val(
                func, bb, Opcode::VecSwizzle, TypeId::V128_I8, &[lo_tbl.raw(), lo_idx.raw()], 0, ValueFlags::NONE,
            ).1;
            let hi_idx = append_val(
                func, bb, Opcode::LShr, TypeId::V128_I8, &[vec_v.raw(), v_4.raw()], 0, ValueFlags::NONE,
            ).1;
            let hm = append_val(
                func, bb, Opcode::VecSwizzle, TypeId::V128_I8, &[hi_tbl.raw(), hi_idx.raw()], 0, ValueFlags::NONE,
            ).1;
            let hit = append_val(
                func, bb, Opcode::And, TypeId::V128_I8, &[lm.raw(), hm.raw()], 0, ValueFlags::NONE,
            ).1;
            let pred = if accept_mode { ICmpPred::Eq } else { ICmpPred::Ne };
            append_val(
                func, bb, Opcode::ICmp, TypeId::V128_I8, &[hit.raw(), v_zero.raw()], pred as u16, ValueFlags::NONE,
            ).1
        }
    }
}

/// Emits `bad_mask_vec` in a non-loop short block (`4..=7B` or `8..=15B`), materializing
/// `AsciiLut` vector tables right before their single use so peak XMM pressure stays `<= 4`
/// (avoiding Win64 callee-saved `xmm6` prologue/epilogue saves in `append_encoded` et al.).
fn emit_bad_mask_vec_short(
    func: &mut Function,
    bb: BlockId,
    vec_v: ValueId,
    plan: SimdPredPlan,
) -> ValueId {
    match plan {
        SimdPredPlan::AsciiAcceptLut { lo_tbl, hi_tbl }
        | SimdPredPlan::AsciiRejectLut { lo_tbl, hi_tbl } => {
            let accept_mode = matches!(plan, SimdPredPlan::AsciiAcceptLut { .. });
            let v_0f = append_const_vec16(func, bb, [0x0f; 16]);
            let lo_idx = append_val(
                func, bb, Opcode::And, TypeId::V128_I8, &[vec_v.raw(), v_0f.raw()], 0, ValueFlags::NONE,
            ).1;
            let v_lo_tbl = append_const_vec16(func, bb, lo_tbl);
            let lm = append_val(
                func, bb, Opcode::VecSwizzle, TypeId::V128_I8, &[v_lo_tbl.raw(), lo_idx.raw()], 0, ValueFlags::NONE,
            ).1;
            let v_4 = append_const_vec16(func, bb, [4; 16]);
            let hi_idx = append_val(
                func, bb, Opcode::LShr, TypeId::V128_I8, &[vec_v.raw(), v_4.raw()], 0, ValueFlags::NONE,
            ).1;
            let v_hi_tbl = append_const_vec16(func, bb, hi_tbl);
            let hm = append_val(
                func, bb, Opcode::VecSwizzle, TypeId::V128_I8, &[v_hi_tbl.raw(), hi_idx.raw()], 0, ValueFlags::NONE,
            ).1;
            let hit = append_val(
                func, bb, Opcode::And, TypeId::V128_I8, &[lm.raw(), hm.raw()], 0, ValueFlags::NONE,
            ).1;
            let v_zero = append_const_vec16(func, bb, [0; 16]);
            let pred = if accept_mode { ICmpPred::Eq } else { ICmpPred::Ne };
            append_val(
                func, bb, Opcode::ICmp, TypeId::V128_I8, &[hit.raw(), v_zero.raw()], pred as u16, ValueFlags::NONE,
            ).1
        }
        _ => {
            let consts = emit_plan_consts(func, bb, plan);
            emit_bad_mask_vec(func, bb, vec_v, &consts)
        }
    }
}

fn pick_accepted_byte(plan: SimdPredPlan) -> Option<u8> {
    match plan {
        SimdPredPlan::BadBytes(bs, n) => {
            (0u8..=255).find(|b| !bs[..usize::from(n)].contains(b))
        }
        SimdPredPlan::BadRangePlus { lo, hi, extra, n_extra } => (0u8..=255)
            .find(|&b| !(b >= lo && b <= hi) && !extra[..usize::from(n_extra)].contains(&b)),
        SimdPredPlan::GoodRange { lo, .. } => Some(lo),
        SimdPredPlan::AsciiAcceptLut { lo_tbl, hi_tbl } => (0u8..128)
            .find(|&b| (lo_tbl[usize::from(b & 0x0f)] & hi_tbl[usize::from(b >> 4)]) != 0),
        // Complemented ASCII accept tables reject high bytes too.
        SimdPredPlan::AsciiRejectLut { lo_tbl, hi_tbl } => (0u8..=255)
            .find(|&b| (lo_tbl[usize::from(b & 15)] & hi_tbl[usize::from(b >> 4)]) == 0),
    }
}

fn append_splat_vec16(func: &mut Function, bb: BlockId, ty: TypeId, byte: u8) -> ValueId {
    let cid = func.aux_consts.len() as u32;
    let mut bytes = [0u8; 64];
    bytes[..16].fill(byte);
    func.aux_consts.push(wz_ir::ConstData::Vec { bytes, len: 16 });
    let next_id = func.insts.len() as u32;
    let res = func.alloc_value(next_id, ty, ValueFlags::CONST);
    let iid = func.append_inst(
        bb,
        wz_ir::Inst {
            op: Opcode::ConstVec,
            flags: wz_ir::InstFlags::NONE,
            aux: 0,
            ops_start: cid,
            ops_len: 0,
            result: res,
        },
    );
    func.values[res.index()].def = iid.raw();
    res
}

/// Check the original CFG before rewiring the loop. A hit-only use is harmless,
/// but any non-Phi use reachable from EOF before re-entry loses dominance.
#[derive(Clone, Copy)]
pub(super) struct ShortEof {
    pub(super) target: BlockId,
    pub(super) phi_pred: BlockId,
}

fn is_reproducible_const(f: &Function, v: ValueId) -> bool {
    let Some(inst) = super::def_inst(f, v) else { return false };
    match inst.op {
        Opcode::ConstInt => matches!(
            f.aux_consts.get(inst.ops_start as usize),
            Some(wz_ir::ConstData::Int(_))
        ),
        Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison => true,
        Opcode::IntToPtr => f.inst_raw_operands(&inst).first().is_some_and(|&r| {
            super::def_inst(f, ValueId::new(r)).is_some_and(|ci| {
                ci.op == Opcode::ConstInt
                    && matches!(
                        f.aux_consts.get(ci.ops_start as usize),
                        Some(wz_ir::ConstData::Int(_))
                    )
            })
        }),
        _ => false,
    }
}

fn clone_const(f: &mut Function, bb: BlockId, v: ValueId) -> Option<ValueId> {
    let (inst, ty) = (super::def_inst(f, v)?, f.value_type(v)?);
    match inst.op {
        Opcode::ConstInt => {
            let wz_ir::ConstData::Int(c) = *f.aux_consts.get(inst.ops_start as usize)? else {
                return None;
            };
            Some(append_const_int(f, bb, ty, c))
        }
        Opcode::ConstZero | Opcode::ConstUndef | Opcode::ConstPoison => {
            Some(append_val(f, bb, inst.op, ty, &[], 0, ValueFlags::CONST).1)
        }
        Opcode::IntToPtr => {
            let src = ValueId::new(*f.inst_raw_operands(&inst).first()?);
            if super::def_inst(f, src)?.op != Opcode::ConstInt {
                return None;
            }
            let ci = clone_const(f, bb, src)?;
            Some(append_val(f, bb, Opcode::IntToPtr, ty, &[ci.raw()], 0, ValueFlags::NONE).1)
        }
        _ => None,
    }
}

fn unwrap_eof_trampoline(
    f: &Function,
    cfg: &super::CfgInfo,
    blocks: &super::FxHashSet<BlockId>,
    latch: BlockId,
    raw: BlockId,
) -> Option<BlockId> {
    if cfg.preds(raw) != [latch] {
        return None;
    }
    let last = f.blocks[raw.index()].last_inst;
    if !last.is_valid() || f.insts[last.index()].op != Opcode::Jump {
        return None;
    }
    let tgt = BlockId::new(*f.inst_raw_operands(&f.insts[last.index()]).first()?);
    if tgt == raw
        || blocks.contains(&tgt)
        || f.blocks[tgt.index()].region != f.blocks[raw.index()].region
    {
        return None;
    }
    for iid in f.block_insts(raw) {
        if iid == last {
            break;
        }
        let inst = f.insts[iid.index()];
        if inst.op == Opcode::Phi || !is_reproducible_const(f, inst.result) {
            return None;
        }
    }
    Some(tgt)
}

pub(super) fn clean_eof(
    f: &Function,
    cfg: &super::CfgInfo,
    dom: &super::DomTree,
    blocks: &super::FxHashSet<BlockId>,
    m: &ByteClassLoop,
) -> Option<ShortEof> {
    // match_bound_branch already proved this is the sole non-backedge.
    let raw_eof = *cfg.succs(m.latch).iter().find(|b| **b != m.hdr)?;
    if let Some(se) = clean_eof_at(f, cfg, dom, blocks, m, raw_eof, m.latch, None) {
        return Some(se);
    }
    let tgt = unwrap_eof_trampoline(f, cfg, blocks, m.latch, raw_eof)?;
    clean_eof_at(f, cfg, dom, blocks, m, tgt, raw_eof, Some(raw_eof))
}

#[allow(clippy::too_many_arguments)]
fn clean_eof_at(
    f: &Function,
    cfg: &super::CfgInfo,
    dom: &super::DomTree,
    blocks: &super::FxHashSet<BlockId>,
    m: &ByteClassLoop,
    eof: BlockId,
    phi_pred: BlockId,
    bypassed_tramp: Option<BlockId>,
) -> Option<ShortEof> {
    if eof == m.hdr || blocks.contains(&eof) {
        return None;
    }
    let (cur, next) = match m.cursor {
        CursorIv::Ptr { ptr_phi, ptr_next, .. } => (ptr_phi, ptr_next),
        CursorIv::Idx { idx_phi, idx_next, .. } => (idx_phi, idx_next),
    };
    for id in f.block_insts(eof) {
        let inst = f.insts[id.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let (_, v) = f.phi_incomings(&inst).into_iter().find(|&(p, _)| p == phi_pred)?;
        if v != cur
            && v != next
            && !super::is_loop_inv(f, dom, m.hdr, v)
            && !is_reproducible_const(f, v)
            && !m.aux_ivs.iter().any(|&(_, a, b, _)| v == a || v == b)
        {
            return None;
        }
    }

    let local = |v| {
        f.value_meta(v).is_some_and(|meta| {
            !meta.flags.contains(ValueFlags::IS_PARAM) && {
                let def_bb = f.inst_links[meta.def as usize].block;
                blocks.contains(&def_bb) || bypassed_tramp == Some(def_bb)
            }
        })
    };
    let mut seen = super::FxHashSet::default();
    let mut work = vec![eof];
    while let Some(bb) = work.pop() {
        if !seen.insert(bb) {
            continue;
        }
        for id in f.block_insts(bb) {
            let inst = f.insts[id.index()];
            if inst.op != Opcode::Phi {
                let mut escaped = false;
                crate::passes::util::for_each_inst_value_use(f, &inst, |v| escaped |= local(v));
                if escaped {
                    return None;
                }
            }
        }
        for &succ in cfg.succs(bb) {
            for id in f.block_insts(succ) {
                let inst = f.insts[id.index()];
                if inst.op != Opcode::Phi {
                    break;
                }
                if f.phi_incomings(&inst).iter().any(|&(p, v)| p == bb && local(v)) {
                    return None;
                }
            }
            if succ != m.hdr {
                work.push(succ);
            }
        }
    }
    Some(ShortEof { target: eof, phi_pred })
}

fn advance(f: &mut Function, bb: BlockId, base: ValueId, kind: AuxIvKind, n: ValueId) -> ValueId {
    let ty = f.value_type(base).unwrap();
    let op = match kind {
        AuxIvKind::Invariant | AuxIvKind::CondInvariant => return base,
        AuxIvKind::PtrAddOne => Opcode::PtrOffset,
        AuxIvKind::AddOne => Opcode::Add,
        AuxIvKind::SubOne => Opcode::Sub,
    };
    let delta = if ty == TypeId::PTR || ty == TypeId::I64 {
        n
    } else {
        let cast = if ty.int_bits().unwrap() < 64 { Opcode::Trunc } else { Opcode::ZExt };
        append_val(f, bb, cast, ty, &[n.raw()], 0, ValueFlags::NONE).1
    };
    append_val(f, bb, op, ty, &[base.raw(), delta.raw()], 0, ValueFlags::NONE).1
}

fn wire_short_eof_phis(
    f: &mut Function,
    m: &ByteClassLoop,
    bb: BlockId,
    se: ShortEof,
    rem: ValueId,
    entry: &FxHashMap<InstId, ValueId>,
) {
    let (cur, next, bound) = match m.cursor {
        CursorIv::Ptr { ptr_phi, ptr_next, end_ptr, .. } => (ptr_phi, ptr_next, end_ptr),
        CursorIv::Idx { idx_phi, idx_next, len_val, .. } => (idx_phi, idx_next, len_val),
    };
    let phis: Vec<_> = f
        .block_insts(se.target)
        .take_while(|id| f.insts[id.index()].op == Opcode::Phi)
        .collect();
    for id in phis {
        let (_, v) = f
            .phi_incomings(&f.insts[id.index()])
            .into_iter()
            .find(|&(p, _)| p == se.phi_pred)
            .unwrap();
        let value = if v == next {
            bound
        } else if v == cur {
            let minus_one = append_const_int(f, bb, TypeId::I64, u128::from(u64::MAX));
            let kind = if f.value_type(v) == Some(TypeId::PTR) {
                AuxIvKind::PtrAddOne
            } else {
                AuxIvKind::AddOne
            };
            advance(f, bb, bound, kind, minus_one)
        } else if let Some(&(iid, phi, _, kind)) =
            m.aux_ivs.iter().find(|&&(_, a, b, _)| v == a || v == b)
        {
            // The latch sees both the last header value and its increment.
            let count = if v == phi && !matches!(kind, AuxIvKind::Invariant | AuxIvKind::CondInvariant) {
                let one = append_const_int(f, bb, TypeId::I64, 1);
                advance(f, bb, rem, AuxIvKind::SubOne, one)
            } else {
                rem
            };
            advance(f, bb, entry[&iid], kind, count)
        } else if is_reproducible_const(f, v) {
            clone_const(f, bb, v).unwrap_or(v)
        } else {
            v
        };
        add_phi_inc(f, id, bb, value);
    }
}

pub(super) struct ShortHit {
    pub(super) target: BlockId,
    pub(super) phi_pred: BlockId,
    hit_preds: Vec<BlockId>,
    lcssa_vals: Vec<ValueId>,
    dom_blocks: Vec<BlockId>,
}

pub(super) fn clean_hit(
    f: &Function,
    cfg: &super::CfgInfo,
    dom: &super::DomTree,
    blocks: &super::FxHashSet<BlockId>,
    m: &ByteClassLoop,
) -> Option<ShortHit> {
    let eof_src = if m.is_top_tested { m.hdr } else { m.latch };
    let mut hit_preds: Vec<BlockId> = Vec::new();
    let mut target: Option<BlockId> = None;
    for &bb in blocks {
        if bb == eof_src {
            continue;
        }
        for &succ in cfg.succs(bb) {
            if blocks.contains(&succ) {
                continue;
            }
            match target {
                Some(t) if t != succ => return None,
                Some(_) => {}
                None => target = Some(succ),
            }
            if !hit_preds.contains(&bb) {
                hit_preds.push(bb);
            }
        }
    }
    let target = target?;
    if hit_preds.is_empty()
        || target == m.hdr
        || blocks.contains(&target)
        || f.blocks[target.index()].region != f.blocks[m.hdr.index()].region
    {
        return None;
    }
    let first = f.blocks[target.index()].first_inst;
    if first.is_valid() && f.insts[first.index()].op.is_eh_pad() {
        return None;
    }
    hit_preds.sort_by_key(|b| b.raw());

    let (cur, cur_next) = match m.cursor {
        CursorIv::Ptr { ptr_phi, ptr_next, .. } => (ptr_phi, ptr_next),
        CursorIv::Idx { idx_phi, idx_next, .. } => (idx_phi, idx_next),
    };
    let is_hit_val = |v: ValueId| {
        v == cur
            || v == cur_next
            || v == m.byte_val
            || m.aux_ivs.iter().any(|&(_, a, b, _)| v == a || v == b)
            || is_reproducible_const(f, v)
    };
    for id in f.block_insts(target) {
        let inst = f.insts[id.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let incs = f.phi_incomings(&inst);
        let mut common: Option<ValueId> = None;
        for &hp in &hit_preds {
            let (_, v) = incs.iter().copied().find(|&(p, _)| p == hp)?;
            match common {
                Some(prev_v) if prev_v != v => return None,
                Some(_) => {}
                None => common = Some(v),
            }
        }
        let v = common?;
        if !is_hit_val(v) && !super::is_loop_inv(f, dom, m.hdr, v) {
            return None;
        }
    }

    let all_preds_are_hit = dom.dominates(m.hdr, target)
        && cfg.preds(target).iter().all(|p| hit_preds.contains(p));
    let local = |v: ValueId| {
        f.value_meta(v).is_some_and(|meta| {
            !meta.flags.contains(ValueFlags::IS_PARAM)
                && blocks.contains(&f.inst_links[meta.def as usize].block)
        })
    };
    let can_lcssa = |v: ValueId| {
        is_hit_val(v)
            && f.value_meta(v).is_some_and(|meta| {
                !meta.flags.contains(ValueFlags::IS_PARAM)
                    && hit_preds
                        .iter()
                        .all(|&hp| dom.dominates(f.inst_links[meta.def as usize].block, hp))
            })
    };
    let mut seen = super::FxHashSet::default();
    let mut work = vec![target];
    let mut lcssa_vals: Vec<ValueId> = Vec::new();
    let mut dom_blocks: Vec<BlockId> = Vec::new();
    while let Some(bb) = work.pop() {
        if !seen.insert(bb) {
            continue;
        }
        let bb_dom = all_preds_are_hit && dom.dominates(target, bb);
        if bb_dom {
            dom_blocks.push(bb);
        }
        for id in f.block_insts(bb) {
            let inst = f.insts[id.index()];
            if inst.op != Opcode::Phi {
                let mut ok = true;
                crate::passes::util::for_each_inst_value_use(f, &inst, |v| {
                    if !local(v) {
                        return;
                    }
                    if !bb_dom || !can_lcssa(v) {
                        ok = false;
                    } else if !lcssa_vals.contains(&v) {
                        lcssa_vals.push(v);
                    }
                });
                if !ok {
                    return None;
                }
            }
        }
        for &succ in cfg.succs(bb) {
            for id in f.block_insts(succ) {
                let inst = f.insts[id.index()];
                if inst.op != Opcode::Phi {
                    break;
                }
                for (p, v) in f.phi_incomings(&inst) {
                    if p != bb || !local(v) {
                        continue;
                    }
                    if !bb_dom || !can_lcssa(v) {
                        return None;
                    }
                    if !lcssa_vals.contains(&v) {
                        lcssa_vals.push(v);
                    }
                }
            }
            if succ != m.hdr {
                work.push(succ);
            }
        }
    }
    if lcssa_vals.is_empty() {
        dom_blocks.clear();
    }
    Some(ShortHit {
        target,
        phi_pred: hit_preds[0],
        hit_preds,
        lcssa_vals,
        dom_blocks,
    })
}

pub(super) fn materialize_short_hit_lcssa(func: &mut Function, sh: &ShortHit) {
    if sh.lcssa_vals.is_empty() {
        return;
    }
    let mut lcssa_map: Vec<(ValueId, ValueId)> = Vec::with_capacity(sh.lcssa_vals.len());
    for &orig_v in &sh.lcssa_vals {
        let ty = func.value_type(orig_v).unwrap();
        let mut words = Vec::with_capacity(sh.hit_preds.len() * 2);
        for &p in &sh.hit_preds {
            words.push(p.raw());
            words.push(orig_v.raw());
        }
        let (ops_start, ops_len) = func.push_operands(&words);
        let lcssa_v = func.alloc_value(0, ty, ValueFlags::NONE);
        let phi_inst = wz_ir::Inst {
            op: Opcode::Phi,
            flags: wz_ir::InstFlags::NONE,
            result: lcssa_v,
            ops_start,
            ops_len,
            aux: 0,
        };
        let first = func.blocks[sh.target.index()].first_inst;
        let phi_iid = if first.is_valid() {
            func.insert_inst_before(first, phi_inst)
        } else {
            func.append_inst(sh.target, phi_inst)
        };
        func.values[lcssa_v.index()].def = phi_iid.raw();
        lcssa_map.push((orig_v, lcssa_v));
    }
    for &bb in &sh.dom_blocks {
        let non_phis: Vec<InstId> = func
            .block_insts(bb)
            .filter(|&iid| func.insts[iid.index()].op != Opcode::Phi)
            .collect();
        for iid in non_phis {
            for &(orig_v, lcssa_v) in &lcssa_map {
                crate::passes::util::replace_use_in_inst(func, iid, orig_v, lcssa_v);
            }
        }
        let last = func.blocks[bb.index()].last_inst;
        if !last.is_valid() {
            continue;
        }
        let term = func.insts[last.index()];
        for succ in func.terminator_succs(&term) {
            let succ_phis: Vec<InstId> = func
                .block_insts(succ)
                .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
                .collect();
            for phi_iid in succ_phis {
                let inst = func.insts[phi_iid.index()];
                let (start, len) = crate::passes::util::operand_pool_span(func, &inst);
                let mut i = 0;
                while i + 1 < len {
                    if func.operand_pool[start + i] == bb.raw() {
                        let cur_raw = func.operand_pool[start + i + 1];
                        for &(orig_v, lcssa_v) in &lcssa_map {
                            if cur_raw == orig_v.raw() {
                                func.operand_pool[start + i + 1] = lcssa_v.raw();
                                break;
                            }
                        }
                    }
                    i += 2;
                }
            }
        }
    }
}

pub(super) fn wire_short_hit(
    func: &mut Function,
    m: &ByteClassLoop,
    bb: BlockId,
    sh: &ShortHit,
    hit_ptr: ValueId,
    hit_cursor: ValueId,
    hit_aux: &[(InstId, ValueId)],
) {
    let (cur, cur_next) = match m.cursor {
        CursorIv::Ptr { ptr_phi, ptr_next, .. } => (ptr_phi, ptr_next),
        CursorIv::Idx { idx_phi, idx_next, .. } => (idx_phi, idx_next),
    };
    let phis: Vec<_> = func
        .block_insts(sh.target)
        .take_while(|id| func.insts[id.index()].op == Opcode::Phi)
        .collect();
    let mut loaded_byte: Option<ValueId> = None;
    for id in phis {
        let (_, v) = func
            .phi_incomings(&func.insts[id.index()])
            .into_iter()
            .find(|&(p, _)| p == sh.phi_pred)
            .unwrap();
        let value = if v == cur {
            hit_cursor
        } else if v == cur_next {
            let one = append_const_int(func, bb, TypeId::I64, 1);
            let kind = if func.value_type(v) == Some(TypeId::PTR) {
                AuxIvKind::PtrAddOne
            } else {
                AuxIvKind::AddOne
            };
            advance(func, bb, hit_cursor, kind, one)
        } else if v == m.byte_val {
            *loaded_byte.get_or_insert_with(|| {
                append_val(
                    func,
                    bb,
                    Opcode::Load,
                    TypeId::I8,
                    &[hit_ptr.raw(), 1],
                    0,
                    ValueFlags::NONE,
                )
                .1
            })
        } else if let Some(&(iid, phi, _, kind)) =
            m.aux_ivs.iter().find(|&&(_, a, b, _)| v == a || v == b)
        {
            let base = hit_aux.iter().find(|&&(ai, _)| ai == iid).unwrap().1;
            if v == phi || matches!(kind, AuxIvKind::Invariant | AuxIvKind::CondInvariant) {
                base
            } else {
                let one = append_const_int(func, bb, TypeId::I64, 1);
                advance(func, bb, base, kind, one)
            }
        } else if is_reproducible_const(func, v) {
            clone_const(func, bb, v).unwrap_or(v)
        } else {
            v
        };
        add_phi_inc(func, id, bb, value);
    }
    append_term(func, bb, Opcode::Jump, &[sh.target.raw()]);
}

/// Only the hit successor needs to decode a lane. Keep the constants and
/// classification local to the two load blocks, after both length guards.
fn branch_on_hit(
    f: &mut Function,
    m: &ByteClassLoop,
    bb: BlockId,
    hit: ValueId,
    done: BlockId,
    rem: ValueId,
    entry: &FxHashMap<InstId, ValueId>,
) -> BlockId {
    let decode = f.create_block();
    let eof_tgt = if let Some(se) = m.short_eof {
        wire_short_eof_phis(f, m, bb, se, rem, entry);
        se.target
    } else {
        done
    };
    append_term(f, bb, Opcode::Branch, &[hit.raw(), decode.raw(), eof_tgt.raw()]);
    decode
}

/// Emits a single overlapping 16B NEON tail load at `vec_limit = start_ptr + (rem - 16)`
/// when `full` (`m.is_top_tested || m.short_eof.is_some()`), eliminating the scalar tail on
/// `rem >= 17`. Computes `Ctz + ZExt + PtrOffset` on each hit edge before merging `hit_ptr`
/// into `simd_hit` so neither `VecMovemask` feeds a `Phi` (enabling 2-inst `shrn.8b; fmov`).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_full_simd_tail(
    func: &mut Function,
    m: &ByteClassLoop,
    simd_loop_hit: BlockId,
    simd_tail: BlockId,
    simd_hit: BlockId,
    cur_ptr: ValueId,
    mask: ValueId,
    rem: ValueId,
    vec_limit: ValueId,
    c_zero16: ValueId,
    consts: &SetupConsts,
    entry_val_of: &FxHashMap<InstId, ValueId>,
) -> ValueId {
    let emit_hit_ptr = |func: &mut Function, bb: BlockId, base: ValueId, mval: ValueId| -> ValueId {
        let lane = append_val(func, bb, Opcode::Ctz, TypeId::I16, &[mval.raw()], 0, ValueFlags::NONE).1;
        let off = append_val(func, bb, Opcode::ZExt, TypeId::I64, &[lane.raw()], 0, ValueFlags::NONE).1;
        let ptr = append_val(func, bb, Opcode::PtrOffset, TypeId::PTR, &[base.raw(), off.raw()], 0, ValueFlags::NONE).1;
        append_term(func, bb, Opcode::Jump, &[simd_hit.raw()]);
        ptr
    };
    let loop_hit_ptr = emit_hit_ptr(func, simd_loop_hit, cur_ptr, mask);

    let tail_vec = append_val(
        func,
        simd_tail,
        Opcode::Load,
        TypeId::V128_I8,
        &[vec_limit.raw(), 1],
        0,
        ValueFlags::NONE,
    )
    .1;
    let tail_bad = emit_bad_mask_vec(func, simd_tail, tail_vec, consts);
    let tail_mask = append_val(
        func,
        simd_tail,
        Opcode::VecMovemask,
        TypeId::I16,
        &[tail_bad.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let tail_hit = append_val(
        func,
        simd_tail,
        Opcode::ICmp,
        TypeId::I1,
        &[tail_mask.raw(), c_zero16.raw()],
        ICmpPred::Ne as u16,
        ValueFlags::NONE,
    )
    .1;
    let simd_tail_hit = func.create_block();
    let tail_hit_ptr = emit_hit_ptr(func, simd_tail_hit, vec_limit, tail_mask);
    let eof_bb = if let Some(se) = m.short_eof {
        wire_short_eof_phis(func, m, simd_tail, se, rem, entry_val_of);
        se.target
    } else {
        let tail_eof = func.create_block();
        let (cursor_phi_iid, cursor_val) = match m.cursor {
            CursorIv::Ptr { ptr_phi_iid, end_ptr, .. } => (ptr_phi_iid, end_ptr),
            CursorIv::Idx { idx_phi_iid, len_val, .. } => (idx_phi_iid, len_val),
        };
        add_phi_inc(func, cursor_phi_iid, tail_eof, cursor_val);
        for &(piid, _, _, kind) in &m.aux_ivs {
            let updated = advance(func, tail_eof, entry_val_of[&piid], kind, rem);
            add_phi_inc(func, piid, tail_eof, updated);
        }
        append_term(func, tail_eof, Opcode::Jump, &[m.hdr.raw()]);
        tail_eof
    };
    append_term(
        func,
        simd_tail,
        Opcode::Branch,
        &[tail_hit.raw(), simd_tail_hit.raw(), eof_bb.raw()],
    );

    append_val(
        func,
        simd_hit,
        Opcode::Phi,
        TypeId::PTR,
        &[simd_loop_hit.raw(), loop_hit_ptr.raw(), simd_tail_hit.raw(), tail_hit_ptr.raw()],
        0,
        ValueFlags::NONE,
    )
    .1
}

/// Emits length dispatch from `simd_guard_len` into `simd_setup` (`>= threshold`) and the
/// short 8..=16B and 4..=7B overlapping NEON fast paths (or direct scalar `hdr` for `< 4B`).
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_short_neon_paths(
    func: &mut Function,
    m: &ByteClassLoop,
    simd_guard_len: BlockId,
    simd_setup: BlockId,
    threshold: u128,
    zero_peel: bool,
    start_ptr: ValueId,
    rem: ValueId,
    hdr_phi_iids: &[InstId],
    latch_val_of: &FxHashMap<InstId, ValueId>,
) {
    let hdr = m.hdr;
    let short_check8 = func.create_block();
    let short8_bb = func.create_block();
    let short4_bb = func.create_block();
    let short_done_bb = func.create_block();
    let short_nohit_bb = if m.short_eof.is_none() && m.short_hit.is_some() {
        func.create_block()
    } else {
        short_done_bb
    };

    let full = m.is_top_tested || m.short_eof.is_some();
    let min_short8 = if full { 8 } else { 9 };
    let min_short4 = if full { 4 } else { 5 };
    let rem_eff = if full {
        rem
    } else {
        let c1 = append_const_int(func, simd_guard_len, TypeId::I64, 1);
        append_val(
            func,
            simd_guard_len,
            Opcode::Sub,
            TypeId::I64,
            &[rem.raw(), c1.raw()],
            0,
            ValueFlags::NONE,
        )
        .1
    };

    if zero_peel {
        // Expensive ASCII LUT loops with zero peel (e.g. `append_encoded`): reject 1..=3B
        // in one branch directly to `hdr`, then split `>= threshold` vs `8..=16B` vs `4..=7B`.
        let check_main = func.create_block();
        let c_min4 = append_const_int(func, simd_guard_len, TypeId::I64, min_short4);
        let ok4 = append_val(
            func,
            simd_guard_len,
            Opcode::ICmp,
            TypeId::I1,
            &[rem.raw(), c_min4.raw()],
            ICmpPred::Uge as u16,
            ValueFlags::NONE,
        )
        .1;
        append_term(
            func,
            simd_guard_len,
            Opcode::Branch,
            &[ok4.raw(), check_main.raw(), hdr.raw()],
        );
        for &piid in hdr_phi_iids {
            add_phi_inc(func, piid, simd_guard_len, latch_val_of[&piid]);
        }
        let c_thresh = append_const_int(func, check_main, TypeId::I64, threshold);
        let enough = append_val(
            func,
            check_main,
            Opcode::ICmp,
            TypeId::I1,
            &[rem.raw(), c_thresh.raw()],
            ICmpPred::Uge as u16,
            ValueFlags::NONE,
        )
        .1;
        append_term(
            func,
            check_main,
            Opcode::Branch,
            &[enough.raw(), simd_setup.raw(), short_check8.raw()],
        );
        let c_min8 = append_const_int(func, short_check8, TypeId::I64, min_short8);
        let ok8 = append_val(
            func,
            short_check8,
            Opcode::ICmp,
            TypeId::I1,
            &[rem.raw(), c_min8.raw()],
            ICmpPred::Uge as u16,
            ValueFlags::NONE,
        )
        .1;
        append_term(
            func,
            short_check8,
            Opcode::Branch,
            &[ok8.raw(), short8_bb.raw(), short4_bb.raw()],
        );
    } else {
        let short_check4 = func.create_block();
        let c_thresh = append_const_int(func, simd_guard_len, TypeId::I64, threshold);
        let enough = append_val(
            func,
            simd_guard_len,
            Opcode::ICmp,
            TypeId::I1,
            &[rem.raw(), c_thresh.raw()],
            ICmpPred::Uge as u16,
            ValueFlags::NONE,
        )
        .1;
        append_term(
            func,
            simd_guard_len,
            Opcode::Branch,
            &[enough.raw(), simd_setup.raw(), short_check8.raw()],
        );
        let c_min8 = append_const_int(func, short_check8, TypeId::I64, min_short8);
        let ok8 = append_val(
            func,
            short_check8,
            Opcode::ICmp,
            TypeId::I1,
            &[rem.raw(), c_min8.raw()],
            ICmpPred::Uge as u16,
            ValueFlags::NONE,
        )
        .1;
        append_term(
            func,
            short_check8,
            Opcode::Branch,
            &[ok8.raw(), short8_bb.raw(), short_check4.raw()],
        );
        let c_min4 = append_const_int(func, short_check4, TypeId::I64, min_short4);
        let ok4 = append_val(
            func,
            short_check4,
            Opcode::ICmp,
            TypeId::I1,
            &[rem.raw(), c_min4.raw()],
            ICmpPred::Uge as u16,
            ValueFlags::NONE,
        )
        .1;
        append_term(
            func,
            short_check4,
            Opcode::Branch,
            &[ok4.raw(), short4_bb.raw(), hdr.raw()],
        );
        for &piid in hdr_phi_iids {
            add_phi_inc(func, piid, short_check4, latch_val_of[&piid]);
        }
    }

    // `short8_bb`: pack overlapping `[0..8]` and `[rem_eff-8..rem_eff]` into one V128_I8.
    let c8 = append_const_int(func, short8_bb, TypeId::I64, 8);
    let hi_off8 = append_val(
        func,
        short8_bb,
        Opcode::Sub,
        TypeId::I64,
        &[rem_eff.raw(), c8.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let hi_ptr8 = append_val(
        func,
        short8_bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[start_ptr.raw(), hi_off8.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let lo8 = append_val(
        func,
        short8_bb,
        Opcode::Load,
        TypeId::F64,
        &[start_ptr.raw(), 1],
        0,
        ValueFlags::NONE,
    )
    .1;
    let hi8 = append_val(
        func,
        short8_bb,
        Opcode::Load,
        TypeId::F64,
        &[hi_ptr8.raw(), 1],
        0,
        ValueFlags::NONE,
    )
    .1;
    let z_f64v = append_splat_vec16(func, short8_bb, TypeId::V128_F64, 0);
    let v8_a = append_val(
        func,
        short8_bb,
        Opcode::VecInsertLane,
        TypeId::V128_F64,
        &[z_f64v.raw(), lo8.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let v8_b = append_val(
        func,
        short8_bb,
        Opcode::VecInsertLane,
        TypeId::V128_F64,
        &[v8_a.raw(), hi8.raw()],
        1,
        ValueFlags::NONE,
    )
    .1;
    let v8_i8 = append_val(
        func,
        short8_bb,
        Opcode::Bitcast,
        TypeId::V128_I8,
        &[v8_b.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let bad8 = emit_bad_mask_vec_short(func, short8_bb, v8_i8, m.plan);
    let mask8 = append_val(
        func,
        short8_bb,
        Opcode::VecMovemask,
        TypeId::I16,
        &[bad8.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let c0_8 = append_const_int(func, short8_bb, TypeId::I16, 0);
    let has_hit8 = append_val(
        func,
        short8_bb,
        Opcode::ICmp,
        TypeId::I1,
        &[mask8.raw(), c0_8.raw()],
        ICmpPred::Ne as u16,
        ValueFlags::NONE,
    )
    .1;
    let scan8 = short8_bb;
    let short8_bb = branch_on_hit(func, m, scan8, has_hit8, short_nohit_bb, rem, latch_val_of);
    let lane16_8 = append_val(
        func,
        short8_bb,
        Opcode::Ctz,
        TypeId::I16,
        &[mask8.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let lane64_8 = append_val(
        func,
        short8_bb,
        Opcode::ZExt,
        TypeId::I64,
        &[lane16_8.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let is_lo8 = append_val(
        func,
        short8_bb,
        Opcode::ICmp,
        TypeId::I1,
        &[lane64_8.raw(), c8.raw()],
        ICmpPred::Ult as u16,
        ValueFlags::NONE,
    )
    .1;
    let sub8 = append_val(
        func,
        short8_bb,
        Opcode::Sub,
        TypeId::I64,
        &[lane64_8.raw(), c8.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let hi_adv8 = append_val(
        func,
        short8_bb,
        Opcode::Add,
        TypeId::I64,
        &[sub8.raw(), hi_off8.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let hit_adv8 = append_val(
        func,
        short8_bb,
        Opcode::Select,
        TypeId::I64,
        &[is_lo8.raw(), lane64_8.raw(), hi_adv8.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    append_term(func, short8_bb, Opcode::Jump, &[short_done_bb.raw()]);

    // `short4_bb`: pack overlapping `[0..4]` and `[rem_eff-4..rem_eff]` into lanes `0..8`,
    // masking `VecMovemask` with `0x00ff` so zero-filled upper lanes `8..15` are ignored.
    let c4 = append_const_int(func, short4_bb, TypeId::I64, 4);
    let hi_off4 = append_val(
        func,
        short4_bb,
        Opcode::Sub,
        TypeId::I64,
        &[rem_eff.raw(), c4.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let hi_ptr4 = append_val(
        func,
        short4_bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[start_ptr.raw(), hi_off4.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let lo4 = append_val(
        func,
        short4_bb,
        Opcode::Load,
        TypeId::F32,
        &[start_ptr.raw(), 1],
        0,
        ValueFlags::NONE,
    )
    .1;
    let hi4 = append_val(
        func,
        short4_bb,
        Opcode::Load,
        TypeId::F32,
        &[hi_ptr4.raw(), 1],
        0,
        ValueFlags::NONE,
    )
    .1;
    // Fill upper 8 lanes (bytes `8..15`) with an accepted byte when available so `bad4[8..15]`
    // is guaranteed `0x00` and `VecMovemask(bad4)` avoids an `And(_, 0x00ff)` mask, keeping it
    // eligible for AArch64 `shrn.8b #4; fmov` fusion.
    let fill_byte = pick_accepted_byte(m.plan);
    let z_f32v = append_splat_vec16(func, short4_bb, TypeId::V128_F32, fill_byte.unwrap_or(0));
    let v4_a = append_val(
        func,
        short4_bb,
        Opcode::VecInsertLane,
        TypeId::V128_F32,
        &[z_f32v.raw(), lo4.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let v4_b = append_val(
        func,
        short4_bb,
        Opcode::VecInsertLane,
        TypeId::V128_F32,
        &[v4_a.raw(), hi4.raw()],
        1,
        ValueFlags::NONE,
    )
    .1;
    let v4_i8 = append_val(
        func,
        short4_bb,
        Opcode::Bitcast,
        TypeId::V128_I8,
        &[v4_b.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let bad4 = emit_bad_mask_vec_short(func, short4_bb, v4_i8, m.plan);
    let raw_mask4 = append_val(
        func,
        short4_bb,
        Opcode::VecMovemask,
        TypeId::I16,
        &[bad4.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let mask4 = if fill_byte.is_some() {
        raw_mask4
    } else {
        let c_ff = append_const_int(func, short4_bb, TypeId::I16, 0x00ff);
        append_val(
            func,
            short4_bb,
            Opcode::And,
            TypeId::I16,
            &[raw_mask4.raw(), c_ff.raw()],
            0,
            ValueFlags::NONE,
        )
        .1
    };
    let c0_4 = append_const_int(func, short4_bb, TypeId::I16, 0);
    let has_hit4 = append_val(
        func,
        short4_bb,
        Opcode::ICmp,
        TypeId::I1,
        &[mask4.raw(), c0_4.raw()],
        ICmpPred::Ne as u16,
        ValueFlags::NONE,
    )
    .1;
    let scan4 = short4_bb;
    let short4_bb = branch_on_hit(func, m, scan4, has_hit4, short_nohit_bb, rem, latch_val_of);
    let lane16_4 = append_val(
        func,
        short4_bb,
        Opcode::Ctz,
        TypeId::I16,
        &[mask4.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let lane64_4 = append_val(
        func,
        short4_bb,
        Opcode::ZExt,
        TypeId::I64,
        &[lane16_4.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let is_lo4 = append_val(
        func,
        short4_bb,
        Opcode::ICmp,
        TypeId::I1,
        &[lane64_4.raw(), c4.raw()],
        ICmpPred::Ult as u16,
        ValueFlags::NONE,
    )
    .1;
    let sub4 = append_val(
        func,
        short4_bb,
        Opcode::Sub,
        TypeId::I64,
        &[lane64_4.raw(), c4.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let hi_adv4 = append_val(
        func,
        short4_bb,
        Opcode::Add,
        TypeId::I64,
        &[sub4.raw(), hi_off4.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let hit_adv4 = append_val(
        func,
        short4_bb,
        Opcode::Select,
        TypeId::I64,
        &[is_lo4.raw(), lane64_4.raw(), hi_adv4.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    append_term(func, short4_bb, Opcode::Jump, &[short_done_bb.raw()]);

    // `short_done_bb`: merge `short_adv`, advance cursor + `aux_ivs`, and jump to `hit_exit` or `hdr`.
    let (adv_phi, short_adv) = append_val(
        func,
        short_done_bb,
        Opcode::Phi,
        TypeId::I64,
        &[short8_bb.raw(), hit_adv8.raw(), short4_bb.raw(), hit_adv4.raw()],
        0,
        ValueFlags::NONE,
    );
    if m.short_eof.is_none() && m.short_hit.is_none() {
        add_phi_inc(func, adv_phi, scan8, rem_eff);
        add_phi_inc(func, adv_phi, scan4, rem_eff);
    }
    let short_ptr = append_val(
        func,
        short_done_bb,
        Opcode::PtrOffset,
        TypeId::PTR,
        &[start_ptr.raw(), short_adv.raw()],
        0,
        ValueFlags::NONE,
    )
    .1;
    let (cursor_phi_iid, cursor_val) = match m.cursor {
        CursorIv::Ptr { ptr_phi_iid, .. } => (ptr_phi_iid, short_ptr),
        CursorIv::Idx { idx_phi_iid, .. } => (
            idx_phi_iid,
            append_val(
                func,
                short_done_bb,
                Opcode::Add,
                TypeId::I64,
                &[latch_val_of[&idx_phi_iid].raw(), short_adv.raw()],
                0,
                ValueFlags::NONE,
            )
            .1,
        ),
    };
    let mut short_aux = Vec::with_capacity(m.aux_ivs.len());
    for &(piid, _, _, kind) in &m.aux_ivs {
        let updated = advance(func, short_done_bb, latch_val_of[&piid], kind, short_adv);
        short_aux.push((piid, updated));
    }
    if let Some(ref sh) = m.short_hit {
        wire_short_hit(func, m, short_done_bb, sh, short_ptr, cursor_val, &short_aux);
        if m.short_eof.is_none() {
            let nohit_cursor = if m.is_top_tested {
                match m.cursor {
                    CursorIv::Ptr { end_ptr, .. } => end_ptr,
                    CursorIv::Idx { len_val, .. } => len_val,
                }
            } else {
                match m.cursor {
                    CursorIv::Ptr { .. } => append_val(
                        func,
                        short_nohit_bb,
                        Opcode::PtrOffset,
                        TypeId::PTR,
                        &[start_ptr.raw(), rem_eff.raw()],
                        0,
                        ValueFlags::NONE,
                    )
                    .1,
                    CursorIv::Idx { idx_phi_iid, .. } => append_val(
                        func,
                        short_nohit_bb,
                        Opcode::Add,
                        TypeId::I64,
                        &[latch_val_of[&idx_phi_iid].raw(), rem_eff.raw()],
                        0,
                        ValueFlags::NONE,
                    )
                    .1,
                }
            };
            add_phi_inc(func, cursor_phi_iid, short_nohit_bb, nohit_cursor);
            for &(piid, _, _, kind) in &m.aux_ivs {
                let updated = advance(func, short_nohit_bb, latch_val_of[&piid], kind, rem_eff);
                add_phi_inc(func, piid, short_nohit_bb, updated);
            }
            append_term(func, short_nohit_bb, Opcode::Jump, &[hdr.raw()]);
        }
    } else {
        add_phi_inc(func, cursor_phi_iid, short_done_bb, cursor_val);
        for (piid, updated) in short_aux {
            add_phi_inc(func, piid, short_done_bb, updated);
        }
        append_term(func, short_done_bb, Opcode::Jump, &[hdr.raw()]);
    }
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        CallingConv, ICmpPred, InterpConfig, InterpValue, Interpreter, ModuleBuilder, Opcode,
        TypeId, verify_module,
    };
    use wz_target::{OptLevel, TargetSpec};

    use crate::fuzz::diff_check_pipeline;
    use crate::passes::{LicmPass, SwarToSimdPass};
    use crate::pipeline::{OptPipeline, OptPipelineConfig};

    #[test]
    fn append_encoded_outer_memcpy_keeps_luts_out_of_preheader_and_matches_scalar() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "append_encoded_like",
            vec![TypeId::PTR, TypeId::I64, TypeId::PTR],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (outer_entry, outer_hdr, inner_hdr, inner_latch, eof_tramp, after_scan, outer_exit);
        {
            let mut b = mb.build_function(fid);
            let (base_p, len, out_p) = (b.param(0), b.param(1), b.param(2));
            outer_entry = b.create_block();
            outer_hdr = b.create_block();
            inner_hdr = b.create_block();
            let check_lo = b.create_block();
            let check_up = b.create_block();
            let check_dig = b.create_block();
            inner_latch = b.create_block();
            eof_tramp = b.create_block();
            after_scan = b.create_block();
            outer_exit = b.create_block();

            b.switch_to_block(outer_entry);
            let c0 = b.const_int(TypeId::I64, 0);
            let c1 = b.const_int(TypeId::I64, 1);
            let end_p = b.ptr_offset(base_p, len);
            let has_any = b.icmp(ICmpPred::Ne, len, c0);
            b.branch(has_any, outer_hdr, outer_exit);

            b.switch_to_block(outer_hdr);
            let (op_phi_i, cur_outer_p) = b.phi(TypeId::PTR, &[(outer_entry, base_p)]);
            let (oi_phi_i, cur_outer_i) = b.phi(TypeId::I64, &[(outer_entry, c0)]);
            let (ow_phi_i, written) = b.phi(TypeId::I64, &[(outer_entry, c0)]);
            b.jump(inner_hdr);

            b.switch_to_block(inner_hdr);
            let (p_phi_i, p) = b.phi(TypeId::PTR, &[(outer_hdr, cur_outer_p)]);
            let (i_phi_i, idx) = b.phi(TypeId::I64, &[(outer_hdr, cur_outer_i)]);
            let ch = b.load(p, TypeId::I8, 1);
            // Safe set: 'a'..='z', 'A'..='Z', '0'..='9', '-', '_'
            let ca = b.const_int(TypeId::I8, u128::from(b'a'));
            let cz_sub = b.const_int(TypeId::I8, u128::from(b'z' - b'a'));
            let d_lo = b.sub(ch, ca);
            let is_lo = b.icmp(ICmpPred::Ule, d_lo, cz_sub);
            b.branch(is_lo, inner_latch, check_up);

            b.switch_to_block(check_up);
            let c_cap_a = b.const_int(TypeId::I8, u128::from(b'A'));
            let d_up = b.sub(ch, c_cap_a);
            let is_up = b.icmp(ICmpPred::Ule, d_up, cz_sub);
            b.branch(is_up, inner_latch, check_dig);

            b.switch_to_block(check_dig);
            let c0b = b.const_int(TypeId::I8, u128::from(b'0'));
            let c9_sub = b.const_int(TypeId::I8, 9);
            let d_dg = b.sub(ch, c0b);
            let is_dg = b.icmp(ICmpPred::Ule, d_dg, c9_sub);
            b.branch(is_dg, inner_latch, check_lo);

            b.switch_to_block(check_lo);
            let c_dash = b.const_int(TypeId::I8, u128::from(b'-'));
            let c_us = b.const_int(TypeId::I8, u128::from(b'_'));
            let is_dash = b.icmp(ICmpPred::Eq, ch, c_dash);
            let is_us = b.icmp(ICmpPred::Eq, ch, c_us);
            let is_extra = b.binop(Opcode::Or, wz_ir::InstFlags::NONE, is_dash, is_us);
            b.branch(is_extra, inner_latch, after_scan);

            b.switch_to_block(inner_latch);
            let p_next = b.ptr_offset(p, c1);
            let i_next = b.add(idx, c1);
            b.add_phi_incoming(p_phi_i, inner_latch, p_next);
            b.add_phi_incoming(i_phi_i, inner_latch, i_next);
            let cont = b.icmp(ICmpPred::Ne, p_next, end_p);
            b.branch(cont, inner_hdr, eof_tramp);

            // Single-pred trampoline materializing a reproducible constant (like `&[]` EOF).
            b.switch_to_block(eof_tramp);
            let c_eof_tag = b.const_int(TypeId::I64, 1);
            b.jump(after_scan);

            b.switch_to_block(after_scan);
            let (_, stop_p) = b.phi(TypeId::PTR, &[(check_lo, p), (eof_tramp, end_p)]);
            let (_, stop_i) = b.phi(TypeId::I64, &[(check_lo, idx), (eof_tramp, len)]);
            let (_, is_eof) = b.phi(TypeId::I64, &[(check_lo, c0), (eof_tramp, c_eof_tag)]);
            let run_len = b.sub(stop_i, cur_outer_i);
            let dst_cur = b.ptr_offset(out_p, written);
            b.memcpy(dst_cur, cur_outer_p, run_len, 1, false);
            let w_after = b.add(written, run_len);
            let stop_is_eof = b.icmp(ICmpPred::Ne, is_eof, c0);
            let next_p = b.ptr_offset(stop_p, c1);
            let next_i = b.add(stop_i, c1);
            let at_end = b.icmp(ICmpPred::Uge, next_i, len);
            let done_outer = b.binop(Opcode::Or, wz_ir::InstFlags::NONE, stop_is_eof, at_end);
            b.add_phi_incoming(op_phi_i, after_scan, next_p);
            b.add_phi_incoming(oi_phi_i, after_scan, next_i);
            b.add_phi_incoming(ow_phi_i, after_scan, w_after);
            b.branch(done_outer, outer_exit, outer_hdr);

            b.switch_to_block(outer_exit);
            let (_, total) = b.phi(TypeId::I64, &[(outer_entry, c0), (after_scan, w_after)]);
            b.ret(&[total]);
            b.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();

        let mut opt = orig.clone();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(SwarToSimdPass);
        pipe.add_function_pass(LicmPass);
        pipe.run_module(&mut opt, None).unwrap();
        verify_module(&opt).unwrap();

        let f = opt.defined_func(fid).unwrap();
        assert!(f.insts.iter().any(|i| i.op == Opcode::VecSwizzle));
        for bb in [outer_entry, outer_hdr] {
            assert!(
                !f.block_insts(bb).any(|id| f.insts[id.index()].op == Opcode::ConstVec),
                "ConstVec LUT must not be hoisted into outer loop entry/header"
            );
        }
        for n in 0..=40usize {
            for mode in 0..=3usize {
                let mut buf = vec![b'a'; n];
                if n > 0 && mode == 1 {
                    buf[0] = b' ';
                } else if n > 0 && mode == 2 {
                    buf[n / 2] = b'%';
                } else if n > 0 && mode == 3 {
                    buf[n - 1] = b'&';
                    if n >= 7 {
                        buf[3] = b'=';
                    }
                }
                let run = |m: &wz_ir::Module| {
                    let mut interp = Interpreter::new(m, InterpConfig::default());
                    let sp = interp.memory_mut().alloc_external(&buf, 1, false);
                    let dp = interp.memory_mut().alloc_external(&vec![0u8; n.max(1)], 1, true);
                    let res = interp
                        .run(fid, &[InterpValue::Ptr(sp), InterpValue::i64(n as i64), InterpValue::Ptr(dp)])
                        .unwrap();
                    (res.status, res.memory_digest)
                };
                assert_eq!(run(&opt), run(&orig), "mismatch at n={n}, mode={mode}");
            }
        }
    }

    #[test]
    fn zero_peel_short_key_and_direct_hit_exit_match_scalar() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "toml_short_key_scan",
            vec![TypeId::I64, TypeId::I64, TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (scan_hdr, exit_hit, exit_eof);
        {
            let mut b = mb.build_function(fid);
            let (len, stop_pos, bad_b) = (b.param(0), b.param(1), b.param(2));
            let slot = b.create_slot(64, 1);
            let entry = b.create_block();
            let [fill_bb, pre_chk, hdr, latch, hit_bb, eof_bb] =
                std::array::from_fn(|_| b.create_block());
            scan_hdr = hdr;
            exit_hit = hit_bb;
            exit_eof = eof_bb;

            b.switch_to_block(entry);
            let base = b.addr_of_slot(slot);
            let z = b.const_int(TypeId::I64, 0);
            let one = b.const_int(TypeId::I64, 1);
            let c64 = b.const_int(TypeId::I64, 64);
            let fill_ch = b.const_int(TypeId::I8, u128::from(b'k'));
            let bad_i8 = b.cast(Opcode::Trunc, bad_b, TypeId::I8);
            let mut cur = entry;
            for _ in 0..40 {
                let next = b.create_block();
                b.jump(next);
                b.switch_to_block(next);
                cur = next;
            }
            b.jump(fill_bb);

            b.switch_to_block(fill_bb);
            let (fp, fi) = b.phi(TypeId::I64, &[(cur, z)]);
            let is_stop = b.icmp(ICmpPred::Eq, fi, stop_pos);
            let byte_v = b.select(is_stop, bad_i8, fill_ch);
            let dst_p = b.ptr_offset(base, fi);
            b.store(dst_p, byte_v, 1);
            let fi1 = b.add(fi, one);
            b.add_phi_incoming(fp, fill_bb, fi1);
            let fmore = b.icmp(ICmpPred::Ult, fi1, c64);
            b.branch(fmore, fill_bb, pre_chk);

            b.switch_to_block(pre_chk);
            let end = b.ptr_offset(base, len);
            let is_empty = b.icmp(ICmpPred::Eq, len, z);
            b.branch(is_empty, eof_bb, hdr);

            // BadRangePlus: reject `< 0x20`, `'"'`, `'\\'` (TOML basic-string scan).
            b.switch_to_block(hdr);
            let (p_phi, ptr) = b.phi(TypeId::PTR, &[(pre_chk, base)]);
            let (i_phi, idx) = b.phi(TypeId::I64, &[(pre_chk, z)]);
            let ch = b.load(ptr, TypeId::I8, 1);
            let c20 = b.const_int(TypeId::I8, 0x20);
            let c_qt = b.const_int(TypeId::I8, u128::from(b'"'));
            let c_bs = b.const_int(TypeId::I8, u128::from(b'\\'));
            let is_ctl = b.icmp(ICmpPred::Ult, ch, c20);
            let is_qt = b.icmp(ICmpPred::Eq, ch, c_qt);
            let is_bs = b.icmp(ICmpPred::Eq, ch, c_bs);
            let b01 = b.binop(Opcode::Or, wz_ir::InstFlags::NONE, is_ctl, is_qt);
            let is_bad = b.binop(Opcode::Or, wz_ir::InstFlags::NONE, b01, is_bs);
            b.branch(is_bad, hit_bb, latch);

            b.switch_to_block(latch);
            let next_p = b.ptr_offset(ptr, one);
            let next_i = b.add(idx, one);
            b.add_phi_incoming(p_phi, latch, next_p);
            b.add_phi_incoming(i_phi, latch, next_i);
            let more = b.icmp(ICmpPred::Ne, next_p, end);
            b.branch(more, hdr, eof_bb);

            // Dedicated hit_exit using both `idx` and loaded `ch` directly.
            b.switch_to_block(hit_bb);
            let c8 = b.const_int(TypeId::I64, 8);
            let hi = b.binop(Opcode::Shl, wz_ir::InstFlags::NONE, idx, c8);
            let ch64 = b.cast(Opcode::ZExt, ch, TypeId::I64);
            let packed = b.binop(Opcode::Or, wz_ir::InstFlags::NONE, hi, ch64);
            b.ret(&[packed]);

            b.switch_to_block(eof_bb);
            let (_, eof_i) = b.phi(TypeId::I64, &[(pre_chk, z), (latch, next_i)]);
            let c8e = b.const_int(TypeId::I64, 8);
            let out_eof = b.binop(Opcode::Shl, wz_ir::InstFlags::NONE, eof_i, c8e);
            b.ret(&[out_eof]);
            b.finish();
        }
        let orig = mb.finish();
        verify_module(&orig).unwrap();

        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(SwarToSimdPass);
        let after = diff_check_pipeline(
            &orig,
            &pipe,
            fid,
            &[InterpValue::i64(10), InterpValue::i64(6), InterpValue::i64(i64::from(b'"'))],
            InterpConfig::default(),
        )
        .expect("zero_peel + hit_exit must match scalar");
        verify_module(&after).unwrap();

        let f = after.defined_func(fid).unwrap();
        assert!(f.insts.iter().any(|i| i.op == Opcode::VecMovemask));
        let hdr_phi = &f.insts[f.blocks[scan_hdr.index()].first_inst.index()];
        assert_eq!(hdr_phi.op, Opcode::Phi);
        assert_eq!(f.phi_incomings(hdr_phi).len(), 3);
        let hit_phi = &f.insts[f.blocks[exit_hit.index()].first_inst.index()];
        assert_eq!(hit_phi.op, Opcode::Phi);
        assert_eq!(f.phi_incomings(hit_phi).len(), 3);
        let eof_phi = &f.insts[f.blocks[exit_eof.index()].first_inst.index()];
        assert_eq!(f.phi_incomings(eof_phi).len(), 5);

        for &(len, stop, bad) in &[
            (0i64, 0i64, i64::from(b'"')),
            (1, 0, i64::from(b'"')),
            (3, 2, i64::from(b'\\')),
            (4, 0, i64::from(b'"')),
            (4, 3, 0x0a),
            (4, 4, i64::from(b'"')),
            (7, 5, i64::from(b'\\')),
            (8, 0, i64::from(b'"')),
            (8, 7, 0x09),
            (8, 8, i64::from(b'"')),
            (15, 11, i64::from(b'\\')),
            (16, 15, i64::from(b'"')),
            (16, 16, i64::from(b'"')),
            (17, 16, 0x0a),
            (17, 17, i64::from(b'"')),
            (32, 19, i64::from(b'\\')),
            (33, 32, i64::from(b'"')),
            (48, 48, i64::from(b'"')),
        ] {
            diff_check_pipeline(
                &orig,
                &pipe,
                fid,
                &[InterpValue::i64(len), InterpValue::i64(stop), InterpValue::i64(bad)],
                InterpConfig::default(),
            )
            .unwrap_or_else(|e| panic!("mismatch at len={len} stop={stop} bad={bad}: {e:?}"));
        }
        for len in 0..=36i64 {
            for stop in 0..=len {
                let args = [InterpValue::i64(len), InterpValue::i64(stop), InterpValue::i64(i64::from(b'"'))];
                let mut vr = Interpreter::new(&orig, InterpConfig::default());
                let mut vo = Interpreter::new(&after, InterpConfig::default());
                assert_eq!(
                    vr.run(fid, &args).unwrap().status,
                    vo.run(fid, &args).unwrap().status,
                    "len={len} stop={stop}"
                );
            }
        }
    }
}
