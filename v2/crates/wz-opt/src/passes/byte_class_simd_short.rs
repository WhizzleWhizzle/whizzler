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
            for i in 1..usize::from(n) {
                let eq = append_val(
                    func,
                    bb,
                    Opcode::ICmp,
                    TypeId::V128_I8,
                    &[vec_v.raw(), vs[i].raw()],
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
            for i in 0..usize::from(n_extra) {
                let eq = append_val(
                    func,
                    bb,
                    Opcode::ICmp,
                    TypeId::V128_I8,
                    &[vec_v.raw(), extra[i].raw()],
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
            let lo_idx = append_val(
                func,
                bb,
                Opcode::And,
                TypeId::V128_I8,
                &[vec_v.raw(), v_0f.raw()],
                0,
                ValueFlags::NONE,
            )
            .1;
            let hi_idx = append_val(
                func,
                bb,
                Opcode::LShr,
                TypeId::V128_I8,
                &[vec_v.raw(), v_4.raw()],
                0,
                ValueFlags::NONE,
            )
            .1;
            let lm = append_val(
                func,
                bb,
                Opcode::VecSwizzle,
                TypeId::V128_I8,
                &[lo_tbl.raw(), lo_idx.raw()],
                0,
                ValueFlags::NONE,
            )
            .1;
            let hm = append_val(
                func,
                bb,
                Opcode::VecSwizzle,
                TypeId::V128_I8,
                &[hi_tbl.raw(), hi_idx.raw()],
                0,
                ValueFlags::NONE,
            )
            .1;
            let hit = append_val(
                func,
                bb,
                Opcode::And,
                TypeId::V128_I8,
                &[lm.raw(), hm.raw()],
                0,
                ValueFlags::NONE,
            )
            .1;
            let pred = if accept_mode { ICmpPred::Eq } else { ICmpPred::Ne };
            append_val(
                func,
                bb,
                Opcode::ICmp,
                TypeId::V128_I8,
                &[hit.raw(), v_zero.raw()],
                pred as u16,
                ValueFlags::NONE,
            )
            .1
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
pub(super) fn clean_eof(
    f: &Function,
    cfg: &super::CfgInfo,
    dom: &super::DomTree,
    blocks: &super::FxHashSet<BlockId>,
    m: &ByteClassLoop,
) -> Option<BlockId> {
    // match_bound_branch already proved this is the sole non-backedge.
    let eof = *cfg.succs(m.latch).iter().find(|b| **b != m.hdr)?;
    let (cur, next) = match m.cursor {
        CursorIv::Ptr { ptr_phi, ptr_next, .. } => (ptr_phi, ptr_next),
        CursorIv::Idx { idx_phi, idx_next, .. } => (idx_phi, idx_next),
    };
    for id in f.block_insts(eof) {
        let inst = f.insts[id.index()];
        if inst.op != Opcode::Phi {
            break;
        }
        let (_, v) = f.phi_incomings(&inst).into_iter().find(|&(p, _)| p == m.latch)?;
        if v != cur && v != next && !super::is_loop_inv(f, dom, m.hdr, v)
            && !m.aux_ivs.iter().any(|&(_, a, b, _)| v == a || v == b)
        {
            return None;
        }
    }

    let local = |v| f.value_meta(v).is_some_and(|meta| {
        !meta.flags.contains(ValueFlags::IS_PARAM)
            && blocks.contains(&f.inst_links[meta.def as usize].block)
    });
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
    Some(eof)
}

fn advance(f: &mut Function, bb: BlockId, base: ValueId, kind: AuxIvKind, n: ValueId) -> ValueId {
    let ty = f.value_type(base).unwrap();
    let op = match kind {
        AuxIvKind::Invariant => return base,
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
    if let Some(eof) = m.short_eof {
        let (cur, next, bound) = match m.cursor {
            CursorIv::Ptr { ptr_phi, ptr_next, end_ptr, .. } => (ptr_phi, ptr_next, end_ptr),
            CursorIv::Idx { idx_phi, idx_next, len_val, .. } => (idx_phi, idx_next, len_val),
        };
        let phis: Vec<_> = f.block_insts(eof)
            .take_while(|id| f.insts[id.index()].op == Opcode::Phi).collect();
        for id in phis {
            let (_, v) = f.phi_incomings(&f.insts[id.index()]).into_iter()
                .find(|&(p, _)| p == m.latch).unwrap();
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
            } else if let Some(&(iid, phi, _, kind)) = m.aux_ivs.iter()
                .find(|&&(_, a, b, _)| v == a || v == b)
            {
                // The latch sees both the last header value and its increment.
                let count = if v == phi && !matches!(kind, AuxIvKind::Invariant) {
                    let one = append_const_int(f, bb, TypeId::I64, 1);
                    advance(f, bb, rem, AuxIvKind::SubOne, one)
                } else {
                    rem
                };
                advance(f, bb, entry[&iid], kind, count)
            } else {
                v
            };
            add_phi_inc(f, id, bb, value);
        }
    }
    append_term(f, bb, Opcode::Branch, &[hit.raw(), decode.raw(), m.short_eof.unwrap_or(done).raw()]);
    decode
}

/// Emits the short 8..=15B and 4..=7B overlapping NEON fast paths branched from
/// `simd_guard_len` when `rem < 16` (or `< 17` for bottom-tested loops).
/// Returns the entry block `short_check8` for `simd_guard_len`'s false edge.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_short_neon_paths(
    func: &mut Function,
    m: &ByteClassLoop,
    start_ptr: ValueId,
    rem: ValueId,
    hdr_phi_iids: &[InstId],
    latch_val_of: &FxHashMap<InstId, ValueId>,
) -> BlockId {
    let hdr = m.hdr;
    let short_check8 = func.create_block();
    let short8_bb = func.create_block();
    let short_check4 = func.create_block();
    let short4_bb = func.create_block();
    let short_done_bb = func.create_block();

    let full = m.is_top_tested || m.short_eof.is_some();
    let min_short8 = if full { 8 } else { 9 };
    let min_short4 = if full { 4 } else { 5 };
    let rem_eff = if full {
        rem
    } else {
        let c1 = append_const_int(func, short_check8, TypeId::I64, 1);
        append_val(
            func,
            short_check8,
            Opcode::Sub,
            TypeId::I64,
            &[rem.raw(), c1.raw()],
            0,
            ValueFlags::NONE,
        )
        .1
    };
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
    let consts8 = emit_plan_consts(func, short8_bb, m.plan);
    let bad8 = emit_bad_mask_vec(func, short8_bb, v8_i8, &consts8);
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
    let short8_bb = branch_on_hit(func, m, scan8, has_hit8, short_done_bb, rem, latch_val_of);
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

    // `short_check4`: test `rem >= min_short4`, else return straight to scalar `hdr`.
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
    let consts4 = emit_plan_consts(func, short4_bb, m.plan);
    let bad4 = emit_bad_mask_vec(func, short4_bb, v4_i8, &consts4);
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
    let short4_bb = branch_on_hit(func, m, scan4, has_hit4, short_done_bb, rem, latch_val_of);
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

    // `short_done_bb`: merge `short_adv`, advance cursor + `aux_ivs`, and jump to `hdr`.
    let (adv_phi, short_adv) = append_val(
        func,
        short_done_bb,
        Opcode::Phi,
        TypeId::I64,
        &[short8_bb.raw(), hit_adv8.raw(), short4_bb.raw(), hit_adv4.raw()],
        0,
        ValueFlags::NONE,
    );
    if m.short_eof.is_none() {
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
    add_phi_inc(func, cursor_phi_iid, short_done_bb, cursor_val);
    for &(piid, _, _, kind) in &m.aux_ivs {
        let updated = advance(func, short_done_bb, latch_val_of[&piid], kind, short_adv);
        add_phi_inc(func, piid, short_done_bb, updated);
    }
    append_term(func, short_done_bb, Opcode::Jump, &[hdr.raw()]);

    short_check8
}
