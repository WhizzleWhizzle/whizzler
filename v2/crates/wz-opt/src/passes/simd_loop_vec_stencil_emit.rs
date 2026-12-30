//! IR emission for [`super::StencilMapPlan`] (shifted/stencil maps + `BitTest16`).

use rustc_hash::FxHashMap;
use wz_ir::{BlockId, Function, ICmpPred, InstFlags, InstId, Opcode, TypeId, ValueId, VecWidth};
use wz_target::{Arch, TargetSpec};

use super::{HoistedCheck, Mask16Expr, StencilMapPlan, StencilNode};
use crate::passes::simd_loop_vec::{
    add_phi_incoming, append_const_int, append_const_vec_splat, append_const_zero, append_phi,
    append_val_inst, append_void_inst, rename_phi_pred_in_block,
};
use crate::passes::util::{const_int_of, replace_terminator_target};

/// Precomputed splats for each `StencilNode` in `vec_pre`.
enum PreNodeSplat {
    None,
    Vec(ValueId),
    BitTest16 {
        lo_t: ValueId,
        hi_t: ValueId,
        lo_f: Option<ValueId>,
        hi_f: Option<ValueId>,
        hi_is_zero: bool,
    },
}

struct BitTest16Consts {
    v0: ValueId,
    v1: ValueId,
    v7: ValueId,
    v8: ValueId,
}

fn splat_u16_lo_hi(func: &mut Function, bb: BlockId, vty: TypeId, v: ValueId) -> (ValueId, ValueId, bool) {
    if let Some((c, _)) = const_int_of(func, v) {
        let lo = (c & 0xff) as u64;
        let hi = ((c >> 8) & 0xff) as u64;
        let vlo = if lo == 0 {
            append_const_zero(func, bb, vty)
        } else {
            append_const_vec_splat(func, bb, vty, lo)
        };
        let vhi = if hi == 0 {
            append_const_zero(func, bb, vty)
        } else {
            append_const_vec_splat(func, bb, vty, hi)
        };
        return (vlo, vhi, hi == 0);
    }
    let ty = func.value_type(v).unwrap_or(TypeId::I16);
    let lo_i8 = append_val_inst(func, bb, Opcode::Trunc, InstFlags::NONE, TypeId::I8, &[v.raw()], 0);
    let c8 = append_const_int(func, bb, ty, 8);
    let shr = append_val_inst(
        func,
        bb,
        Opcode::LShr,
        InstFlags::NONE,
        ty,
        &[v.raw(), c8.raw()],
        0,
    );
    let hi_i8 = append_val_inst(
        func,
        bb,
        Opcode::Trunc,
        InstFlags::NONE,
        TypeId::I8,
        &[shr.raw()],
        0,
    );
    let vlo = append_val_inst(
        func,
        bb,
        Opcode::VecSplat,
        InstFlags::NONE,
        vty,
        &[lo_i8.raw()],
        0,
    );
    let vhi = append_val_inst(
        func,
        bb,
        Opcode::VecSplat,
        InstFlags::NONE,
        vty,
        &[hi_i8.raw()],
        0,
    );
    (vlo, vhi, false)
}

fn emit_base_ptr(
    func: &mut Function,
    bb: BlockId,
    base: ValueId,
    inv_byte_off: Option<ValueId>,
) -> ValueId {
    let Some(bo) = inv_byte_off else {
        return base;
    };
    append_val_inst(
        func,
        bb,
        Opcode::PtrOffset,
        InstFlags::NONE,
        TypeId::PTR,
        &[base.raw(), bo.raw()],
        0,
    )
}

fn emit_linear_offset_bytes(
    func: &mut Function,
    bb: BlockId,
    iv_start: ValueId,
    inv_off: Option<ValueId>,
    const_off: u64,
    elem_shift: u128,
) -> ValueId {
    let mut idx = iv_start;
    if let Some(inv) = inv_off {
        idx = append_val_inst(
            func,
            bb,
            Opcode::Add,
            InstFlags::NONE,
            TypeId::I64,
            &[inv.raw(), idx.raw()],
            0,
        );
    }
    if const_off != 0 {
        let cc = append_const_int(func, bb, TypeId::I64, u128::from(const_off));
        idx = append_val_inst(
            func,
            bb,
            Opcode::Add,
            InstFlags::NONE,
            TypeId::I64,
            &[idx.raw(), cc.raw()],
            0,
        );
    }
    if elem_shift == 0 {
        idx
    } else {
        let cs = append_const_int(func, bb, TypeId::I64, elem_shift);
        append_val_inst(
            func,
            bb,
            Opcode::Shl,
            InstFlags::NONE,
            TypeId::I64,
            &[idx.raw(), cs.raw()],
            0,
        )
    }
}

fn emit_nowrap_guard(
    func: &mut Function,
    bb: BlockId,
    ok: &mut ValueId,
    iv_end: ValueId,
    inv_off: Option<ValueId>,
    const_off: u64,
) -> ValueId {
    let end_c = if const_off != 0 {
        let max_end = append_const_int(func, bb, TypeId::I64, u128::from(u64::MAX - const_off));
        let nw = append_val_inst(
            func,
            bb,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[iv_end.raw(), max_end.raw()],
            ICmpPred::Ule as u16,
        );
        *ok = append_val_inst(
            func,
            bb,
            Opcode::And,
            InstFlags::NONE,
            TypeId::I1,
            &[ok.raw(), nw.raw()],
            0,
        );
        let cc = append_const_int(func, bb, TypeId::I64, u128::from(const_off));
        append_val_inst(
            func,
            bb,
            Opcode::Add,
            InstFlags::NONE,
            TypeId::I64,
            &[iv_end.raw(), cc.raw()],
            0,
        )
    } else {
        iv_end
    };

    if let Some(inv) = inv_off {
        let c_max = append_const_int(func, bb, TypeId::I64, u128::from(u64::MAX));
        let headroom = append_val_inst(
            func,
            bb,
            Opcode::Sub,
            InstFlags::NONE,
            TypeId::I64,
            &[c_max.raw(), end_c.raw()],
            0,
        );
        let nw = append_val_inst(
            func,
            bb,
            Opcode::ICmp,
            InstFlags::NONE,
            TypeId::I1,
            &[inv.raw(), headroom.raw()],
            ICmpPred::Ule as u16,
        );
        *ok = append_val_inst(
            func,
            bb,
            Opcode::And,
            InstFlags::NONE,
            TypeId::I1,
            &[ok.raw(), nw.raw()],
            0,
        );
        append_val_inst(
            func,
            bb,
            Opcode::Add,
            InstFlags::NONE,
            TypeId::I64,
            &[inv.raw(), end_c.raw()],
            0,
        )
    } else {
        end_c
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_stencil_chunk(
    func: &mut Function,
    bb: BlockId,
    vty: TypeId,
    elem_bytes: u64,
    align: u32,
    nodes: &[StencilNode],
    splats: &[PreNodeSplat],
    bt_consts: Option<&BitTest16Consts>,
    stream_ptrs: &[ValueId],
    chunk_byte_delta: u64,
) -> Vec<ValueId> {
    let mut vals = vec![ValueId::INVALID; nodes.len()];
    let mut load_cache: FxHashMap<(usize, u64), ValueId> = FxHashMap::default();
    for (idx, n) in nodes.iter().enumerate() {
        vals[idx] = match n {
            StencilNode::Const(_) | StencilNode::Invariant(_) => match splats[idx] {
                PreNodeSplat::Vec(v) => v,
                _ => unreachable!(),
            },
            StencilNode::Load {
                stream_idx,
                const_off,
            } => {
                if let Some(&v) = load_cache.get(&(*stream_idx, *const_off)) {
                    v
                } else {
                    let total_byte_off = chunk_byte_delta + const_off * elem_bytes;
                    let ptr = if total_byte_off != 0 {
                        let off_c =
                            append_const_int(func, bb, TypeId::I64, u128::from(total_byte_off));
                        append_val_inst(
                            func,
                            bb,
                            Opcode::PtrOffset,
                            InstFlags::NONE,
                            TypeId::PTR,
                            &[stream_ptrs[*stream_idx].raw(), off_c.raw()],
                            0,
                        )
                    } else {
                        stream_ptrs[*stream_idx]
                    };
                    let v = append_val_inst(
                        func,
                        bb,
                        Opcode::Load,
                        InstFlags::NONE,
                        vty,
                        &[ptr.raw(), align],
                        0,
                    );
                    load_cache.insert((*stream_idx, *const_off), v);
                    v
                }
            }
            StencilNode::BinOp { op, lhs, rhs } => append_val_inst(
                func,
                bb,
                *op,
                InstFlags::NONE,
                vty,
                &[vals[*lhs].raw(), vals[*rhs].raw()],
                0,
            ),
            StencilNode::CmpSelect {
                pred,
                ca,
                cb,
                tv,
                fv,
            } => {
                let cmp = append_val_inst(
                    func,
                    bb,
                    Opcode::ICmp,
                    InstFlags::NONE,
                    vty,
                    &[vals[*ca].raw(), vals[*cb].raw()],
                    *pred as u16,
                );
                append_val_inst(
                    func,
                    bb,
                    Opcode::VecSelect,
                    InstFlags::NONE,
                    vty,
                    &[cmp.raw(), vals[*tv].raw(), vals[*fv].raw()],
                    0,
                )
            }
            StencilNode::BitTest16 {
                shift_node,
                mask,
                true_val,
                false_val,
            } => {
                let btc = bt_consts.expect("BitTest16 consts");
                let PreNodeSplat::BitTest16 {
                    lo_t,
                    hi_t,
                    lo_f,
                    hi_f,
                    hi_is_zero,
                } = splats[idx]
                else {
                    unreachable!()
                };
                let (lo_v, hi_v) = match mask {
                    Mask16Expr::Invariant(_) => (lo_t, hi_t),
                    Mask16Expr::CmpSelect { pred, ca, cb, .. } => {
                        let cmp = append_val_inst(
                            func,
                            bb,
                            Opcode::ICmp,
                            InstFlags::NONE,
                            vty,
                            &[vals[*ca].raw(), vals[*cb].raw()],
                            *pred as u16,
                        );
                        let lv = append_val_inst(
                            func,
                            bb,
                            Opcode::VecSelect,
                            InstFlags::NONE,
                            vty,
                            &[cmp.raw(), lo_t.raw(), lo_f.unwrap().raw()],
                            0,
                        );
                        let hv = if hi_is_zero {
                            btc.v0
                        } else {
                            append_val_inst(
                                func,
                                bb,
                                Opcode::VecSelect,
                                InstFlags::NONE,
                                vty,
                                &[cmp.raw(), hi_t.raw(), hi_f.unwrap().raw()],
                                0,
                            )
                        };
                        (lv, hv)
                    }
                };
                let sh_v = vals[*shift_node];
                let bit3 = append_val_inst(
                    func,
                    bb,
                    Opcode::And,
                    InstFlags::NONE,
                    vty,
                    &[sh_v.raw(), btc.v8.raw()],
                    0,
                );
                let is_hi = append_val_inst(
                    func,
                    bb,
                    Opcode::ICmp,
                    InstFlags::NONE,
                    vty,
                    &[bit3.raw(), btc.v0.raw()],
                    ICmpPred::Ne as u16,
                );
                let byte_v = append_val_inst(
                    func,
                    bb,
                    Opcode::VecSelect,
                    InstFlags::NONE,
                    vty,
                    &[is_hi.raw(), hi_v.raw(), lo_v.raw()],
                    0,
                );
                let sh7 = append_val_inst(
                    func,
                    bb,
                    Opcode::And,
                    InstFlags::NONE,
                    vty,
                    &[sh_v.raw(), btc.v7.raw()],
                    0,
                );
                let shifted = append_val_inst(
                    func,
                    bb,
                    Opcode::LShr,
                    InstFlags::NONE,
                    vty,
                    &[byte_v.raw(), sh7.raw()],
                    0,
                );
                let bit = append_val_inst(
                    func,
                    bb,
                    Opcode::And,
                    InstFlags::NONE,
                    vty,
                    &[shifted.raw(), btc.v1.raw()],
                    0,
                );
                let is_canonical_01 = matches!(nodes[*true_val], StencilNode::Const(1))
                    && matches!(nodes[*false_val], StencilNode::Const(0));
                if is_canonical_01 {
                    bit
                } else {
                    let nz = append_val_inst(
                        func,
                        bb,
                        Opcode::ICmp,
                        InstFlags::NONE,
                        vty,
                        &[bit.raw(), btc.v0.raw()],
                        ICmpPred::Ne as u16,
                    );
                    append_val_inst(
                        func,
                        bb,
                        Opcode::VecSelect,
                        InstFlags::NONE,
                        vty,
                        &[nz.raw(), vals[*true_val].raw(), vals[*false_val].raw()],
                        0,
                    )
                }
            }
        };
    }
    vals
}

pub(crate) fn emit_stencil_map(func: &mut Function, p: &StencilMapPlan, target: &TargetSpec) {
    let vty = TypeId::vec(VecWidth::V128, p.lane_ty);
    let lanes = 16 / p.elem_bytes;
    let unroll: u64 = match (target.arch, p.has_bit_test16) {
        (Arch::AArch64, false) if p.streams.len() <= 4 => 4,
        (Arch::AArch64, _) => 2,
        (Arch::X86_64, false) => 2,
        (Arch::X86_64, true) => 1,
        (Arch::Wasm32, _) => unreachable!("stencil plans require 64-bit addresses"),
    };
    let stride_u = lanes * unroll;
    let elem_shift = p.elem_bytes.trailing_zeros() as u128;

    let guard_bb = func.create_block();
    let fallback_bb = func.create_block();
    let vec_pre = func.create_block();
    let vecu_check = func.create_block();
    let vecu_hdr = func.create_block();
    let vec1_check = func.create_block();
    let vec1_hdr = func.create_block();
    let vec_done = func.create_block();
    let tail_bridge = func.create_block();

    replace_terminator_target(func, p.base.ph, p.base.hdr, guard_bb);
    rename_phi_pred_in_block(func, p.base.hdr, p.base.ph, fallback_bb);
    append_void_inst(
        func,
        fallback_bb,
        Opcode::Jump,
        InstFlags::NONE,
        &[p.base.hdr.raw()],
        0,
    );

    // `guard_bb`: trip count, hoisted bounds/no-wrap checks, and runtime no-alias guards.
    let c_lanes = append_const_int(func, guard_bb, TypeId::I64, u128::from(lanes));
    let lt_end = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[p.base.iv_start.raw(), p.base.iv_end.raw()],
        ICmpPred::Ult as u16,
    );
    let rem = append_val_inst(
        func,
        guard_bb,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[p.base.iv_end.raw(), p.base.iv_start.raw()],
        0,
    );
    let ge_lanes = append_val_inst(
        func,
        guard_bb,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[rem.raw(), c_lanes.raw()],
        ICmpPred::Uge as u16,
    );
    let mut ok = append_val_inst(
        func,
        guard_bb,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I1,
        &[lt_end.raw(), ge_lanes.raw()],
        0,
    );

    let mut checked_nowraps: Vec<(Option<ValueId>, u64)> = Vec::new();
    for &chk in &p.base.checks {
        match chk {
            HoistedCheck::Bounds {
                inv_off,
                const_off,
                len,
            } => {
                let hi = emit_nowrap_guard(func, guard_bb, &mut ok, p.base.iv_end, inv_off, const_off);
                checked_nowraps.push((inv_off, const_off));
                let bnd = append_val_inst(
                    func,
                    guard_bb,
                    Opcode::ICmp,
                    InstFlags::NONE,
                    TypeId::I1,
                    &[hi.raw(), len.raw()],
                    ICmpPred::Ule as u16,
                );
                ok = append_val_inst(
                    func,
                    guard_bb,
                    Opcode::And,
                    InstFlags::NONE,
                    TypeId::I1,
                    &[ok.raw(), bnd.raw()],
                    0,
                );
            }
            HoistedCheck::NoWrap { inv_off, const_off } => {
                if !checked_nowraps.contains(&(inv_off, const_off)) {
                    let _ = emit_nowrap_guard(
                        func,
                        guard_bb,
                        &mut ok,
                        p.base.iv_end,
                        inv_off,
                        const_off,
                    );
                    checked_nowraps.push((inv_off, const_off));
                }
            }
        }
    }

    // Also guard index arithmetic no-wrap for `dst` and every read stream `(inv_off, max_c)`.
    for (inv_off, max_c) in std::iter::once((p.dst.inv_off, p.dst.const_off))
        .chain(p.streams.iter().map(|s| (s.inv_off, s.max_c)))
    {
        if (inv_off.is_some() || max_c != 0) && !checked_nowraps.contains(&(inv_off, max_c)) {
            let _ = emit_nowrap_guard(func, guard_bb, &mut ok, p.base.iv_end, inv_off, max_c);
            checked_nowraps.push((inv_off, max_c));
        }
    }

    // Runtime range disjointness checks for any read stream that may alias `dst`.
    if !p.alias_check_streams.is_empty() {
        let max_span_extra = p
            .alias_check_streams
            .iter()
            .map(|&si| p.streams[si].max_c - p.streams[si].min_c)
            .max()
            .unwrap_or(0);
        let max_rem_val = (u64::MAX >> (elem_shift as u32)).saturating_sub(max_span_extra);
        if elem_shift > 0 || max_span_extra > 0 {
            let max_rem = append_const_int(func, guard_bb, TypeId::I64, u128::from(max_rem_val));
            let no_ovf = append_val_inst(
                func,
                guard_bb,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[rem.raw(), max_rem.raw()],
                ICmpPred::Ule as u16,
            );
            ok = append_val_inst(
                func,
                guard_bb,
                Opcode::And,
                InstFlags::NONE,
                TypeId::I1,
                &[ok.raw(), no_ovf.raw()],
                0,
            );
        }

        let dst_off0 = emit_linear_offset_bytes(
            func,
            guard_bb,
            p.base.iv_start,
            p.dst.inv_off,
            p.dst.const_off,
            elem_shift,
        );
        let dst_base = emit_base_ptr(func, guard_bb, p.dst.base, p.dst.inv_byte_off);
        let dst_p0 = append_val_inst(
            func,
            guard_bb,
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            &[dst_base.raw(), dst_off0.raw()],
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
        let dst_bytes = if elem_shift == 0 {
            rem
        } else {
            let cs = append_const_int(func, guard_bb, TypeId::I64, elem_shift);
            append_val_inst(
                func,
                guard_bb,
                Opcode::Shl,
                InstFlags::NONE,
                TypeId::I64,
                &[rem.raw(), cs.raw()],
                0,
            )
        };
        let dst_hi = append_val_inst(
            func,
            guard_bb,
            Opcode::Add,
            InstFlags::NONE,
            TypeId::I64,
            &[dst_lo.raw(), dst_bytes.raw()],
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
        ok = append_val_inst(
            func,
            guard_bb,
            Opcode::And,
            InstFlags::NONE,
            TypeId::I1,
            &[ok.raw(), dst_nw.raw()],
            0,
        );

        for &si in &p.alias_check_streams {
            let s = &p.streams[si];
            let src_off0 = emit_linear_offset_bytes(
                func,
                guard_bb,
                p.base.iv_start,
                s.inv_off,
                s.min_c,
                elem_shift,
            );
            let src_base = emit_base_ptr(func, guard_bb, s.base, s.inv_byte_off);
            let src_p0 = append_val_inst(
                func,
                guard_bb,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[src_base.raw(), src_off0.raw()],
                0,
            );
            let src_lo = append_val_inst(
                func,
                guard_bb,
                Opcode::PtrToInt,
                InstFlags::NONE,
                TypeId::I64,
                &[src_p0.raw()],
                0,
            );
            let extra = s.max_c - s.min_c;
            let src_span = if extra == 0 {
                rem
            } else {
                let ce = append_const_int(func, guard_bb, TypeId::I64, u128::from(extra));
                append_val_inst(
                    func,
                    guard_bb,
                    Opcode::Add,
                    InstFlags::NONE,
                    TypeId::I64,
                    &[rem.raw(), ce.raw()],
                    0,
                )
            };
            let src_bytes = if elem_shift == 0 {
                src_span
            } else {
                let cs = append_const_int(func, guard_bb, TypeId::I64, elem_shift);
                append_val_inst(
                    func,
                    guard_bb,
                    Opcode::Shl,
                    InstFlags::NONE,
                    TypeId::I64,
                    &[src_span.raw(), cs.raw()],
                    0,
                )
            };
            let src_hi = append_val_inst(
                func,
                guard_bb,
                Opcode::Add,
                InstFlags::NONE,
                TypeId::I64,
                &[src_lo.raw(), src_bytes.raw()],
                0,
            );
            let src_nw = append_val_inst(
                func,
                guard_bb,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[src_lo.raw(), src_hi.raw()],
                ICmpPred::Ule as u16,
            );
            let d_before_s = append_val_inst(
                func,
                guard_bb,
                Opcode::ICmp,
                InstFlags::NONE,
                TypeId::I1,
                &[dst_hi.raw(), src_lo.raw()],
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
            let disj = append_val_inst(
                func,
                guard_bb,
                Opcode::Or,
                InstFlags::NONE,
                TypeId::I1,
                &[d_before_s.raw(), s_before_d.raw()],
                0,
            );
            let pair_ok = append_val_inst(
                func,
                guard_bb,
                Opcode::And,
                InstFlags::NONE,
                TypeId::I1,
                &[src_nw.raw(), disj.raw()],
                0,
            );
            ok = append_val_inst(
                func,
                guard_bb,
                Opcode::And,
                InstFlags::NONE,
                TypeId::I1,
                &[ok.raw(), pair_ok.raw()],
                0,
            );
        }
    }

    append_void_inst(
        func,
        guard_bb,
        Opcode::Branch,
        InstFlags::NONE,
        &[ok.raw(), vec_pre.raw(), fallback_bb.raw()],
        0,
    );

    // `vec_pre`: precompute splats, bounds, and stream base pointers.
    let bt_consts = p.has_bit_test16.then(|| BitTest16Consts {
        v0: append_const_zero(func, vec_pre, vty),
        v1: append_const_vec_splat(func, vec_pre, vty, 1),
        v7: append_const_vec_splat(func, vec_pre, vty, 7),
        v8: append_const_vec_splat(func, vec_pre, vty, 8),
    });
    let splats: Vec<PreNodeSplat> = p
        .nodes
        .iter()
        .map(|n| match n {
            StencilNode::Const(c) => {
                let v = if *c == 0 {
                    append_const_zero(func, vec_pre, vty)
                } else {
                    append_const_vec_splat(func, vec_pre, vty, *c)
                };
                PreNodeSplat::Vec(v)
            }
            StencilNode::Invariant(v) => PreNodeSplat::Vec(append_val_inst(
                func,
                vec_pre,
                Opcode::VecSplat,
                InstFlags::NONE,
                vty,
                &[v.raw()],
                0,
            )),
            StencilNode::BitTest16 { mask, .. } => match mask {
                Mask16Expr::Invariant(v) => {
                    let (lo_t, hi_t, hi_is_zero) = splat_u16_lo_hi(func, vec_pre, vty, *v);
                    PreNodeSplat::BitTest16 {
                        lo_t,
                        hi_t,
                        lo_f: None,
                        hi_f: None,
                        hi_is_zero,
                    }
                }
                Mask16Expr::CmpSelect { tv, fv, .. } => {
                    let (lo_t, hi_t, ht0) = splat_u16_lo_hi(func, vec_pre, vty, *tv);
                    let (lo_f, hi_f, hf0) = splat_u16_lo_hi(func, vec_pre, vty, *fv);
                    PreNodeSplat::BitTest16 {
                        lo_t,
                        hi_t,
                        lo_f: Some(lo_f),
                        hi_f: Some(hi_f),
                        hi_is_zero: ht0 && hf0,
                    }
                }
            },
            StencilNode::Load { .. }
            | StencilNode::BinOp { .. }
            | StencilNode::CmpSelect { .. } => PreNodeSplat::None,
        })
        .collect();

    let c_stride_u = append_const_int(func, vec_pre, TypeId::I64, u128::from(stride_u));
    let c_lanes_pre = append_const_int(func, vec_pre, TypeId::I64, u128::from(lanes));
    let c_step_u_bytes =
        append_const_int(func, vec_pre, TypeId::I64, u128::from(stride_u * p.elem_bytes));
    let c_step_1_bytes = append_const_int(func, vec_pre, TypeId::I64, 16);
    let c_zero_i64 = append_const_int(func, vec_pre, TypeId::I64, 0);

    let has_u = append_val_inst(
        func,
        vec_pre,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[rem.raw(), c_stride_u.raw()],
        ICmpPred::Uge as u16,
    );
    let c_mask_u = append_const_int(func, vec_pre, TypeId::I64, u128::from(stride_u - 1));
    let rem_mod_u = append_val_inst(
        func,
        vec_pre,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I64,
        &[rem.raw(), c_mask_u.raw()],
        0,
    );
    let vecu_end = append_val_inst(
        func,
        vec_pre,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[p.base.iv_end.raw(), rem_mod_u.raw()],
        0,
    );
    let c_mask1 = append_const_int(func, vec_pre, TypeId::I64, u128::from(lanes - 1));
    let rem_mod1 = append_val_inst(
        func,
        vec_pre,
        Opcode::And,
        InstFlags::NONE,
        TypeId::I64,
        &[rem.raw(), c_mask1.raw()],
        0,
    );
    let vec1_end = append_val_inst(
        func,
        vec_pre,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[p.base.iv_end.raw(), rem_mod1.raw()],
        0,
    );
    let vu_rem_init = append_val_inst(
        func,
        vec_pre,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[vecu_end.raw(), p.base.iv_start.raw()],
        0,
    );

    let init_stream_ptrs: Vec<ValueId> = p
        .streams
        .iter()
        .map(|s| {
            let off_b =
                emit_linear_offset_bytes(func, vec_pre, p.base.iv_start, s.inv_off, 0, elem_shift);
            let s_base = emit_base_ptr(func, vec_pre, s.base, s.inv_byte_off);
            append_val_inst(
                func,
                vec_pre,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[s_base.raw(), off_b.raw()],
                0,
            )
        })
        .collect();
    let dst_off_pre = emit_linear_offset_bytes(
        func,
        vec_pre,
        p.base.iv_start,
        p.dst.inv_off,
        p.dst.const_off,
        elem_shift,
    );
    let d_base = emit_base_ptr(func, vec_pre, p.dst.base, p.dst.inv_byte_off);
    let init_dst_ptr = append_val_inst(
        func,
        vec_pre,
        Opcode::PtrOffset,
        InstFlags::NONE,
        TypeId::PTR,
        &[d_base.raw(), dst_off_pre.raw()],
        0,
    );

    append_void_inst(
        func,
        vec_pre,
        Opcode::Jump,
        InstFlags::NONE,
        &[vecu_check.raw()],
        0,
    );
    append_void_inst(
        func,
        vecu_check,
        Opcode::Branch,
        InstFlags::NONE,
        &[has_u.raw(), vecu_hdr.raw(), vec1_check.raw()],
        0,
    );

    // `vecu_hdr`: `unroll * 16B`/iter pointer-stepped vector loop.
    let (vu_rem_pid, vu_rem) =
        append_phi(func, vecu_hdr, TypeId::I64, &[(vecu_check, vu_rem_init)]);
    let mut vu_stream_pids = Vec::with_capacity(init_stream_ptrs.len());
    let mut vu_stream_ptrs = Vec::with_capacity(init_stream_ptrs.len());
    for &ip in &init_stream_ptrs {
        let (pid, pv) = append_phi(func, vecu_hdr, TypeId::PTR, &[(vecu_check, ip)]);
        vu_stream_pids.push(pid);
        vu_stream_ptrs.push(pv);
    }
    let (vu_dst_pid, vu_dst_ptr) =
        append_phi(func, vecu_hdr, TypeId::PTR, &[(vecu_check, init_dst_ptr)]);

    for k in 0..unroll {
        let byte_delta = k * 16;
        let vals = eval_stencil_chunk(
            func,
            vecu_hdr,
            vty,
            p.elem_bytes,
            p.store_align,
            &p.nodes,
            &splats,
            bt_consts.as_ref(),
            &vu_stream_ptrs,
            byte_delta,
        );
        let dst_k = if byte_delta == 0 {
            vu_dst_ptr
        } else {
            let dc = append_const_int(func, vecu_hdr, TypeId::I64, u128::from(byte_delta));
            append_val_inst(
                func,
                vecu_hdr,
                Opcode::PtrOffset,
                InstFlags::NONE,
                TypeId::PTR,
                &[vu_dst_ptr.raw(), dc.raw()],
                0,
            )
        };
        append_void_inst(
            func,
            vecu_hdr,
            Opcode::Store,
            InstFlags::NONE,
            &[dst_k.raw(), vals[p.root_node].raw(), p.store_align],
            0,
        );
    }

    let mut vu_next_stream_ptrs = Vec::with_capacity(vu_stream_ptrs.len());
    for (k, &sp) in vu_stream_ptrs.iter().enumerate() {
        let np = append_val_inst(
            func,
            vecu_hdr,
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            &[sp.raw(), c_step_u_bytes.raw()],
            0,
        );
        add_phi_incoming(func, vu_stream_pids[k], vecu_hdr, np);
        vu_next_stream_ptrs.push(np);
    }
    let vu_next_dst = append_val_inst(
        func,
        vecu_hdr,
        Opcode::PtrOffset,
        InstFlags::NONE,
        TypeId::PTR,
        &[vu_dst_ptr.raw(), c_step_u_bytes.raw()],
        0,
    );
    add_phi_incoming(func, vu_dst_pid, vecu_hdr, vu_next_dst);

    let vu_rem_next = append_val_inst(
        func,
        vecu_hdr,
        Opcode::Sub,
        InstFlags::NONE,
        TypeId::I64,
        &[vu_rem.raw(), c_stride_u.raw()],
        0,
    );
    add_phi_incoming(func, vu_rem_pid, vecu_hdr, vu_rem_next);
    let vu_cont = append_val_inst(
        func,
        vecu_hdr,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[vu_rem_next.raw(), c_zero_i64.raw()],
        ICmpPred::Ne as u16,
    );
    append_void_inst(
        func,
        vecu_hdr,
        Opcode::Branch,
        InstFlags::NONE,
        &[vu_cont.raw(), vecu_hdr.raw(), vec1_check.raw()],
        0,
    );

    // `vec1_check`: check `iv < vec1_end` and carry stream pointers from `vecu`.
    let (_, v1_init_iv) = append_phi(
        func,
        vec1_check,
        TypeId::I64,
        &[(vecu_check, p.base.iv_start), (vecu_hdr, vecu_end)],
    );
    let mut v1_init_streams = Vec::with_capacity(init_stream_ptrs.len());
    for (k, &ip) in init_stream_ptrs.iter().enumerate() {
        let (_, pv) = append_phi(
            func,
            vec1_check,
            TypeId::PTR,
            &[(vecu_check, ip), (vecu_hdr, vu_next_stream_ptrs[k])],
        );
        v1_init_streams.push(pv);
    }
    let (_, v1_init_dst) = append_phi(
        func,
        vec1_check,
        TypeId::PTR,
        &[(vecu_check, init_dst_ptr), (vecu_hdr, vu_next_dst)],
    );
    let has1 = append_val_inst(
        func,
        vec1_check,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[v1_init_iv.raw(), vec1_end.raw()],
        ICmpPred::Ult as u16,
    );
    append_void_inst(
        func,
        vec1_check,
        Opcode::Branch,
        InstFlags::NONE,
        &[has1.raw(), vec1_hdr.raw(), vec_done.raw()],
        0,
    );

    // `vec1_hdr`: 1×16B cleanup loop.
    let (v1_iv_pid, v1_iv) =
        append_phi(func, vec1_hdr, TypeId::I64, &[(vec1_check, v1_init_iv)]);
    let mut v1_stream_pids = Vec::with_capacity(v1_init_streams.len());
    let mut v1_stream_ptrs = Vec::with_capacity(v1_init_streams.len());
    for &ip in &v1_init_streams {
        let (pid, pv) = append_phi(func, vec1_hdr, TypeId::PTR, &[(vec1_check, ip)]);
        v1_stream_pids.push(pid);
        v1_stream_ptrs.push(pv);
    }
    let (v1_dst_pid, v1_dst_ptr) =
        append_phi(func, vec1_hdr, TypeId::PTR, &[(vec1_check, v1_init_dst)]);

    let vals1 = eval_stencil_chunk(
        func,
        vec1_hdr,
        vty,
        p.elem_bytes,
        p.store_align,
        &p.nodes,
        &splats,
        bt_consts.as_ref(),
        &v1_stream_ptrs,
        0,
    );
    append_void_inst(
        func,
        vec1_hdr,
        Opcode::Store,
        InstFlags::NONE,
        &[v1_dst_ptr.raw(), vals1[p.root_node].raw(), p.store_align],
        0,
    );
    for (k, &sp) in v1_stream_ptrs.iter().enumerate() {
        let np = append_val_inst(
            func,
            vec1_hdr,
            Opcode::PtrOffset,
            InstFlags::NONE,
            TypeId::PTR,
            &[sp.raw(), c_step_1_bytes.raw()],
            0,
        );
        add_phi_incoming(func, v1_stream_pids[k], vec1_hdr, np);
    }
    let v1_next_dst = append_val_inst(
        func,
        vec1_hdr,
        Opcode::PtrOffset,
        InstFlags::NONE,
        TypeId::PTR,
        &[v1_dst_ptr.raw(), c_step_1_bytes.raw()],
        0,
    );
    add_phi_incoming(func, v1_dst_pid, vec1_hdr, v1_next_dst);

    let v1_iv_next = append_val_inst(
        func,
        vec1_hdr,
        Opcode::Add,
        InstFlags::NONE,
        TypeId::I64,
        &[v1_iv.raw(), c_lanes_pre.raw()],
        0,
    );
    add_phi_incoming(func, v1_iv_pid, vec1_hdr, v1_iv_next);
    let v1_cont = append_val_inst(
        func,
        vec1_hdr,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[v1_iv_next.raw(), vec1_end.raw()],
        ICmpPred::Ult as u16,
    );
    append_void_inst(
        func,
        vec1_hdr,
        Opcode::Branch,
        InstFlags::NONE,
        &[v1_cont.raw(), vec1_hdr.raw(), vec_done.raw()],
        0,
    );

    // `vec_done`: dispatch scalar tail or exit directly.
    let has_tail = append_val_inst(
        func,
        vec_done,
        Opcode::ICmp,
        InstFlags::NONE,
        TypeId::I1,
        &[vec1_end.raw(), p.base.iv_end.raw()],
        ICmpPred::Ult as u16,
    );
    append_void_inst(
        func,
        vec_done,
        Opcode::Branch,
        InstFlags::NONE,
        &[has_tail.raw(), tail_bridge.raw(), p.base.exit_bb.raw()],
        0,
    );

    append_void_inst(
        func,
        tail_bridge,
        Opcode::Jump,
        InstFlags::NONE,
        &[p.base.hdr.raw()],
        0,
    );
    add_phi_incoming(func, p.base.iv_phi_id, tail_bridge, vec1_end);
    for &extra_pid in &p.base.extra_iv_phis {
        add_phi_incoming(func, extra_pid, tail_bridge, vec1_end);
    }

    // Update any existing PHIs in `exit_bb` that receive an edge from the original loop exit.
    let orig_exit_pred = if p.base.top_tested {
        p.base.hdr
    } else {
        p.base.latch
    };
    let exit_phis: Vec<InstId> = func
        .block_insts(p.base.exit_bb)
        .take_while(|&iid| func.insts[iid.index()].op == Opcode::Phi)
        .collect();
    for phi_id in exit_phis {
        let incs = func.phi_incomings(&func.insts[phi_id.index()]);
        if let Some(&(_, orig_v)) = incs.iter().find(|&&(pred, _)| pred == orig_exit_pred) {
            add_phi_incoming(func, phi_id, vec_done, orig_v);
        }
    }
}
