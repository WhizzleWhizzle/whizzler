//! Portable (`core::simd` / `simd_*`) and architecture vendor SIMD intrinsic
//! lowering to `wz-ir` `V128`/`V256`/`V512` operations with clean lane-wise
//! fallback for non-native `SoftVec` widths.

use rustc_abi::{Align, BackendRepr, Size};
use rustc_codegen_ssa::diagnostics::{ExpectedPointerMutability, InvalidMonomorphization};
use rustc_codegen_ssa::mir::IntrinsicResult;
use rustc_codegen_ssa::mir::operand::{OperandRef, OperandValue};
use rustc_codegen_ssa::mir::place::PlaceValue;
use rustc_codegen_ssa::traits::{
    BaseTypeCodegenMethods, BuilderMethods, ConstCodegenMethods, LayoutTypeCodegenMethods,
};
use rustc_middle::ty::layout::{HasTyCtxt, HasTypingEnv, LayoutOf, TyAndLayout};
use rustc_middle::ty::{self, Instance, Ty};
use rustc_span::{Span, Symbol};

use wz_ir::{
    AsmData, AsmOperandKind, AsmOptions, DataId, FCmpPred, ICmpPred, InstFlags, LaneType, Linkage,
    Opcode, ShuffleMask, TypeId, ValueId, VecWidth,
};

use crate::builder::WzBuilder;
use crate::repr::{AggTypeDef, ConstDef, WzType, WzValue};

fn simd_wz_type_for_elem(cx: &crate::cx::WzCodegenCx<'_>, elem_ir: TypeId, count: u64) -> WzType {
    if let Some(lane) = crate::types::scalar_to_lane(elem_ir) {
        let total_bits = count.saturating_mul(u64::from(lane.bytes()) * 8);
        let width_opt = match total_bits {
            128 => Some(VecWidth::V128),
            256 => Some(VecWidth::V256),
            512 => Some(VecWidth::V512),
            _ => None,
        };
        if let Some(w) = width_opt {
            return WzType::Ir(TypeId::vec(w, lane));
        }
    }
    cx.state.borrow_mut().intern_agg_type(AggTypeDef::SoftVec {
        elem: elem_ir,
        count,
    })
}

/// Extracted SIMD vector shape from a Rust `#[repr(simd)]` type.
#[derive(Clone, Copy, Debug)]
pub struct SimdShape<'tcx> {
    pub elem_ty: Ty<'tcx>,
    pub elem_ir: TypeId,
    pub elem_signed: bool,
    pub elem_is_float: bool,
    pub elem_is_ptr: bool,
    pub lanes: u32,
    pub wz_ty: WzType,
}

impl<'tcx> SimdShape<'tcx> {
    pub fn from_layout(bx: &WzBuilder<'_, 'tcx>, layout: TyAndLayout<'tcx>) -> Option<Self> {
        if !layout.ty.is_simd() {
            return None;
        }
        let (lanes_u64, elem_ty) = layout.ty.simd_size_and_type(bx.tcx());
        let lanes = u32::try_from(lanes_u64).ok()?;
        let elem_layout = bx.layout_of(elem_ty);
        let WzType::Ir(elem_ir) = bx.cx().immediate_backend_type(elem_layout) else {
            return None;
        };
        let elem_signed = matches!(elem_ty.kind(), ty::Int(_));
        let elem_is_float = matches!(elem_ty.kind(), ty::Float(_));
        let elem_is_ptr = elem_ty.is_raw_ptr();
        let wz_ty = simd_wz_type_for_elem(bx.cx(), elem_ir, lanes_u64);
        Some(Self {
            elem_ty,
            elem_ir,
            elem_signed,
            elem_is_float,
            elem_is_ptr,
            lanes,
            wz_ty,
        })
    }

    #[inline]
    pub fn native_vec_ty(&self) -> Option<TypeId> {
        match self.wz_ty {
            WzType::Ir(t) if t.is_vec() => Some(t),
            _ => None,
        }
    }

    #[inline]
    pub fn elem_bytes(&self) -> u64 {
        u64::from(self.elem_ir.byte_size(8).unwrap_or(1).max(1))
    }

    #[inline]
    pub fn total_bytes(&self) -> u64 {
        self.elem_bytes() * u64::from(self.lanes)
    }
}

/// Read a SIMD operand into a `WzValue` matching `shape.wz_ty`.
pub(crate) fn read_simd_val<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    op: OperandRef<'tcx, WzValue>,
    shape: SimdShape<'tcx>,
) -> WzValue {
    match op.val {
        OperandValue::Immediate(v) => v,
        OperandValue::Ref(place_val) => bx.load(shape.wz_ty, place_val.llval, place_val.align),
        OperandValue::ZeroSized => WzValue::Zst,
        OperandValue::Pair(a, b) => {
            let size = Size::from_bytes(shape.total_bytes().max(16));
            let align = Align::from_bytes(shape.total_bytes().min(16).next_power_of_two().max(1))
                .unwrap_or(Align::EIGHT);
            let slot = bx.alloca(size, align);
            let half = shape.total_bytes() / 2;
            bx.store(a, slot, align);
            let second = bx.ptradd(slot, bx.const_usize(half));
            bx.store(b, second, align);
            bx.load(shape.wz_ty, slot, align)
        }
    }
}

/// Extract all scalar lanes of a SIMD value (native vector or `SoftVec`).
pub(crate) fn unpack_lanes<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    val: WzValue,
    shape: SimdShape<'tcx>,
) -> Vec<ValueId> {
    let lane_ir = shape.elem_ir;
    let mut out = Vec::with_capacity(shape.lanes as usize);
    if let Some(vty) = shape.native_vec_ty() {
        let vid = bx.ensure_scalar(val, vty);
        for lane in 0..shape.lanes {
            let v = bx.emit_inst(
                Opcode::VecExtractLane,
                lane_ir,
                &[vid.raw()],
                lane as u16,
                InstFlags::NONE,
            );
            out.push(v);
        }
        return out;
    }

    // SoftVec fast path: packed 64-bit integer scalar (`I64`) — unpack in registers.
    let is_packed_i64 = bx.cx().val_ty(val) == WzType::Ir(TypeId::I64)
        || matches!(val, WzValue::Ssa { val: vid, .. } if bx.ir_value_type(vid) == TypeId::I64);
    if is_packed_i64
        && shape.total_bytes() == 8
        && (shape.elem_ir.is_int() || shape.elem_ir.is_float())
        && let Some(eb) = shape.elem_ir.bit_width(8)
        && eb >= 8
        && let Some(lane_int_ty) = match eb {
            8 => Some(TypeId::I8),
            16 => Some(TypeId::I16),
            32 => Some(TypeId::I32),
            64 => Some(TypeId::I64),
            _ => None,
        }
    {
        let vid = bx.ensure_scalar(val, TypeId::I64);
        for lane in 0..shape.lanes {
            let shifted = if lane == 0 {
                vid
            } else {
                let sh = bx.hoist_const_int(TypeId::I64, u64::from(lane) * u64::from(eb));
                bx.emit_inst(
                    Opcode::LShr,
                    TypeId::I64,
                    &[vid.raw(), sh.raw()],
                    0,
                    InstFlags::NONE,
                )
            };
            let lane_int = if lane_int_ty == TypeId::I64 {
                shifted
            } else {
                bx.emit_inst(
                    Opcode::Trunc,
                    lane_int_ty,
                    &[shifted.raw()],
                    0,
                    InstFlags::NONE,
                )
            };
            let lane_val = if shape.elem_ir.is_float() {
                bx.emit_inst(
                    Opcode::Bitcast,
                    shape.elem_ir,
                    &[lane_int.raw()],
                    0,
                    InstFlags::NONE,
                )
            } else {
                lane_int
            };
            out.push(lane_val);
        }
        return out;
    }

    // SoftVec fast path: already unpacked in an `AggValDef` or `ConstDef::SoftVec`.
    match val {
        WzValue::Agg(aid) => {
            let elems = bx.cx().state.borrow().agg_vals[aid.0 as usize]
                .elems
                .clone();
            if elems.len() == shape.lanes as usize {
                for e in elems {
                    out.push(bx.ensure_scalar(e, lane_ir));
                }
                return out;
            }
        }
        WzValue::Const(cid) => {
            let def = bx.cx().state.borrow().consts[cid.0 as usize].clone();
            match def {
                ConstDef::SoftVec { elems, .. } if elems.len() == shape.lanes as usize => {
                    for e in elems {
                        out.push(bx.ensure_scalar(e, lane_ir));
                    }
                    return out;
                }
                ConstDef::Zero(_) | ConstDef::Undef(_) | ConstDef::Poison(_) => {
                    let z = bx.hoist_const_zero(lane_ir);
                    return vec![z; shape.lanes as usize];
                }
                _ => {}
            }
        }
        _ => {}
    }

    // General memory spill fallback for SoftVec.
    let total = shape.total_bytes().max(1);
    let vec_align = Align::from_bytes(total.min(16).next_power_of_two()).unwrap_or(Align::ONE);
    let elem_align =
        Align::from_bytes(shape.elem_bytes().next_power_of_two()).unwrap_or(Align::ONE);
    let slot = bx.alloca(Size::from_bytes(total), vec_align);
    bx.store(val, slot, vec_align);
    let ptr_id = bx.ensure_scalar(slot, TypeId::PTR);
    for lane in 0..shape.lanes {
        let off = u64::from(lane) * shape.elem_bytes();
        let lane_ptr = if off == 0 {
            ptr_id
        } else {
            let off_v = bx.hoist_const_int(TypeId::I64, off);
            bx.emit_inst(
                Opcode::PtrOffset,
                TypeId::PTR,
                &[ptr_id.raw(), off_v.raw()],
                0,
                InstFlags::NONE,
            )
        };
        let v = bx.emit_inst(
            Opcode::Load,
            lane_ir,
            &[lane_ptr.raw(), elem_align.bytes() as u32],
            0,
            InstFlags::NONE,
        );
        out.push(v);
    }
    out
}

/// Pack scalar lane `ValueId`s into a SIMD `WzValue` matching `shape.wz_ty`.
fn pack_lanes<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    lanes: &[ValueId],
    shape: SimdShape<'tcx>,
) -> WzValue {
    debug_assert_eq!(lanes.len(), shape.lanes as usize);
    let lane_ir = shape.elem_ir;
    if let Some(vty) = shape.native_vec_ty() {
        let mut acc = bx.hoist_const_vec_zero(vty);
        for (i, &lv) in lanes.iter().enumerate() {
            let coerced = bx.coerce_ir_value(lv, lane_ir);
            acc = bx.emit_inst(
                Opcode::VecInsertLane,
                vty,
                &[acc.raw(), coerced.raw()],
                i as u16,
                InstFlags::NONE,
            );
        }
        bx.ssa(acc, vty)
    } else {
        let elems: Vec<WzValue> = lanes
            .iter()
            .map(|&lv| {
                let c = bx.coerce_ir_value(lv, lane_ir);
                bx.ssa(c, lane_ir)
            })
            .collect();
        bx.cx()
            .state
            .borrow_mut()
            .intern_agg_val(shape.wz_ty, elems)
    }
}

/// Convert a scalar `i1` boolean to a SIMD mask lane (all-1s for true, 0 for false).
fn bool_to_mask_lane<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    cond: ValueId,
    mask_elem: TypeId,
) -> ValueId {
    if mask_elem == TypeId::I1 {
        cond
    } else {
        bx.emit_inst(Opcode::SExt, mask_elem, &[cond.raw()], 0, InstFlags::NONE)
    }
}

/// Test whether a SIMD mask lane is active (non-zero).
fn mask_lane_is_true<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    lane: ValueId,
    mask_elem: TypeId,
) -> ValueId {
    if mask_elem == TypeId::I1 {
        lane
    } else {
        let zero = bx.hoist_const_int(mask_elem, 0);
        bx.emit_inst(
            Opcode::ICmp,
            TypeId::I1,
            &[lane.raw(), zero.raw()],
            ICmpPred::Ne as u16,
            InstFlags::NONE,
        )
    }
}

/// Convert a Rust `simd_*` return value into the `OperandValue` expected by
/// `rustc_codegen_ssa`.
fn finish_simd_result<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    val: WzValue,
    result_layout: TyAndLayout<'tcx>,
) -> IntrinsicResult<'tcx, WzValue> {
    if result_layout.is_zst() {
        return IntrinsicResult::Operand(OperandValue::ZeroSized);
    }
    if matches!(
        result_layout.backend_repr,
        BackendRepr::Scalar(_) | BackendRepr::SimdVector { .. }
    ) {
        return IntrinsicResult::Operand(OperandValue::Immediate(val));
    }
    let place = bx.alloca(result_layout.size, result_layout.align);
    bx.store(val, place, result_layout.align);
    IntrinsicResult::Operand(OperandValue::Ref(PlaceValue::new_sized(
        place,
        result_layout.align,
    )))
}

/// Emit an `E0511` (`InvalidMonomorphization`) diagnostic and return a dummy
/// `IntrinsicResult` matching `result_layout` so codegen continues cleanly.
fn simd_err<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    diag: InvalidMonomorphization<'tcx>,
    result_layout: TyAndLayout<'tcx>,
) -> Option<IntrinsicResult<'tcx, WzValue>> {
    bx.tcx().dcx().emit_err(diag);
    if result_layout.is_zst() {
        return Some(IntrinsicResult::Operand(OperandValue::ZeroSized));
    }
    let ty = bx.cx().immediate_backend_type(result_layout);
    let dummy = bx.cx().const_null(ty);
    Some(finish_simd_result(bx, dummy, result_layout))
}

/// Returns `true` if `ty` is a signed or unsigned primitive integer.
#[inline]
fn is_int_or_uint(ty: Ty<'_>) -> bool {
    ty.is_integral()
}

/// Returns `true` if `ty` is a primitive floating-point type.
#[inline]
fn is_float(ty: Ty<'_>) -> bool {
    ty.is_floating_point()
}

/// Validates that `bitmask_ty` is either an integer of width `max(8, lanes).next_power_of_two()`
/// or `[u8; ceil(lanes / 8)]`.
fn is_valid_select_bitmask_ty<'tcx>(
    tcx: ty::TyCtxt<'tcx>,
    bitmask_ty: Ty<'tcx>,
    lane_count: u32,
) -> bool {
    let lanes_u64 = u64::from(lane_count);
    let required_bits = lanes_u64.max(8).next_power_of_two();
    match bitmask_ty.kind() {
        ty::Uint(u) => u.bit_width() == Some(required_bits),
        ty::Int(i) => i.bit_width() == Some(required_bits),
        ty::Array(elem_ty, array_len) => {
            *elem_ty == tcx.types.u8
                && array_len.try_to_target_usize(tcx) == Some(lanes_u64.div_ceil(8))
        }
        _ => false,
    }
}

/// Try to lower a `simd_*` Rust intrinsic. Returns `None` if `name` is not a
/// `simd_*` intrinsic.
pub fn try_codegen_simd_intrinsic<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    instance: Instance<'tcx>,
    name: Symbol,
    args: &[OperandRef<'tcx, WzValue>],
    result_layout: TyAndLayout<'tcx>,
    result_place: Option<PlaceValue<WzValue>>,
    span: Span,
) -> Option<IntrinsicResult<'tcx, WzValue>> {
    let s = name.as_str();
    if !s.starts_with("simd_") {
        return None;
    }

    let ret_ty = result_layout.ty;

    // Intrinsics whose first argument is NOT a SIMD vector.
    match s {
        "simd_select_bitmask" => {
            let yes_ty = args[1].layout.ty;
            if !yes_ty.is_simd() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdArgument {
                        ty: yes_ty,
                        name,
                        span,
                    },
                    result_layout,
                );
            }
            let val_shape = SimdShape::from_layout(bx, args[1].layout)?;
            let len = u64::from(val_shape.lanes);
            let mask_ty = args[0].layout.ty;
            if !is_valid_select_bitmask_ty(bx.tcx(), mask_ty, val_shape.lanes) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::InvalidBitmask {
                        span,
                        name,
                        mask_ty,
                        expected_int_bits: len.max(8).next_power_of_two(),
                        expected_bytes: len.div_ceil(8),
                    },
                    result_layout,
                );
            }
            let yes_raw = read_simd_val(bx, args[1], val_shape);
            let no_raw = read_simd_val(bx, args[2], val_shape);
            let yes_lanes = unpack_lanes(bx, yes_raw, val_shape);
            let no_lanes = unpack_lanes(bx, no_raw, val_shape);
            let mask_bits_v = read_bitmask_as_u64(bx, args[0]);
            let one = bx.hoist_const_int(TypeId::I64, 1);
            let zero = bx.hoist_const_int(TypeId::I64, 0);
            let mut out = Vec::with_capacity(val_shape.lanes as usize);
            for i in 0..val_shape.lanes {
                let shift = bx.hoist_const_int(TypeId::I64, u64::from(i));
                let shifted = bx.emit_inst(
                    Opcode::LShr,
                    TypeId::I64,
                    &[mask_bits_v.raw(), shift.raw()],
                    0,
                    InstFlags::NONE,
                );
                let bit = bx.emit_inst(
                    Opcode::And,
                    TypeId::I64,
                    &[shifted.raw(), one.raw()],
                    0,
                    InstFlags::NONE,
                );
                let cond = bx.emit_inst(
                    Opcode::ICmp,
                    TypeId::I1,
                    &[bit.raw(), zero.raw()],
                    ICmpPred::Ne as u16,
                    InstFlags::NONE,
                );
                let chosen = bx.emit_inst(
                    Opcode::Select,
                    val_shape.elem_ir,
                    &[
                        cond.raw(),
                        yes_lanes[i as usize].raw(),
                        no_lanes[i as usize].raw(),
                    ],
                    0,
                    InstFlags::NONE,
                );
                out.push(chosen);
            }
            let res = pack_lanes(bx, &out, val_shape);
            return Some(finish_simd_result(bx, res, result_layout));
        }
        "simd_splat" => {
            if !ret_ty.is_simd() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdReturn {
                        span,
                        name,
                        ty: ret_ty,
                    },
                    result_layout,
                );
            }
            let (_, out_elem) = ret_ty.simd_size_and_type(bx.tcx());
            if args[0].layout.ty != out_elem {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ExpectedVectorElementType {
                        span,
                        name,
                        expected_element: out_elem,
                        vector_type: ret_ty,
                    },
                    result_layout,
                );
            }
            let out_shape = SimdShape::from_layout(bx, result_layout)?;
            let scalar = args[0].immediate();
            let res = if let Some(vty) = out_shape.native_vec_ty() {
                let sv = bx.ensure_scalar(scalar, out_shape.elem_ir);
                let v = bx.emit_inst(Opcode::VecSplat, vty, &[sv.raw()], 0, InstFlags::NONE);
                bx.ssa(v, vty)
            } else {
                let sv = bx.ensure_scalar(scalar, out_shape.elem_ir);
                let lanes = vec![sv; out_shape.lanes as usize];
                pack_lanes(bx, &lanes, out_shape)
            };
            return Some(finish_simd_result(bx, res, result_layout));
        }
        _ => {}
    }

    // All remaining `simd_*` intrinsics require a SIMD vector as their first argument.
    let Some(arg0) = args.first() else {
        return None;
    };
    let in_ty = arg0.layout.ty;
    if !in_ty.is_simd() {
        let diag = if matches!(s, "simd_gather" | "simd_scatter") {
            InvalidMonomorphization::SimdFirst {
                span,
                name,
                ty: in_ty,
            }
        } else {
            InvalidMonomorphization::SimdInput {
                span,
                name,
                ty: in_ty,
            }
        };
        return simd_err(bx, diag, result_layout);
    }
    let (in_len, in_elem) = in_ty.simd_size_and_type(bx.tcx());

    match s {
        // ---- Binary arithmetic & bitwise ----
        "simd_add" | "simd_sub" | "simd_mul" | "simd_div" | "simd_rem" => {
            if !is_int_or_uint(in_elem) && !is_float(in_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::UnsupportedOperation {
                        span,
                        name,
                        in_ty,
                        in_elem,
                    },
                    result_layout,
                );
            }
            let shape = SimdShape::from_layout(bx, args[0].layout)?;
            let lhs = read_simd_val(bx, args[0], shape);
            let rhs = read_simd_val(bx, args[1], shape);
            let res = lower_simd_binop(bx, s, lhs, rhs, shape);
            Some(finish_simd_result(bx, res, result_layout))
        }
        "simd_and" | "simd_or" | "simd_xor" | "simd_shl" | "simd_shr" => {
            if !is_int_or_uint(in_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::UnsupportedOperation {
                        span,
                        name,
                        in_ty,
                        in_elem,
                    },
                    result_layout,
                );
            }
            let shape = SimdShape::from_layout(bx, args[0].layout)?;
            let lhs = read_simd_val(bx, args[0], shape);
            let rhs = read_simd_val(bx, args[1], shape);
            let res = lower_simd_binop(bx, s, lhs, rhs, shape);
            Some(finish_simd_result(bx, res, result_layout))
        }

        // ---- Saturating add/sub ----
        "simd_saturating_add" | "simd_saturating_sub" => {
            if !is_int_or_uint(in_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ExpectedVectorElementType {
                        span,
                        name,
                        expected_element: in_elem,
                        vector_type: in_ty,
                    },
                    result_layout,
                );
            }
            let shape = SimdShape::from_layout(bx, args[0].layout)?;
            let lhs = read_simd_val(bx, args[0], shape);
            let rhs = read_simd_val(bx, args[1], shape);
            let res = lower_simd_saturating(bx, s == "simd_saturating_add", lhs, rhs, shape);
            Some(finish_simd_result(bx, res, result_layout))
        }

        // ---- Comparisons ----
        "simd_eq" | "simd_ne" | "simd_lt" | "simd_le" | "simd_gt" | "simd_ge" => {
            if !ret_ty.is_simd() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdReturn {
                        span,
                        name,
                        ty: ret_ty,
                    },
                    result_layout,
                );
            }
            let (out_len, out_ty) = ret_ty.simd_size_and_type(bx.tcx());
            if in_len != out_len {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ReturnLengthInputType {
                        span,
                        name,
                        in_len,
                        in_ty,
                        ret_ty,
                        out_len,
                    },
                    result_layout,
                );
            }
            if !is_int_or_uint(out_ty) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ReturnIntegerType {
                        span,
                        name,
                        ret_ty,
                        out_ty,
                    },
                    result_layout,
                );
            }
            let in_shape = SimdShape::from_layout(bx, args[0].layout)?;
            let out_shape = SimdShape::from_layout(bx, result_layout)?;
            let lhs = read_simd_val(bx, args[0], in_shape);
            let rhs = read_simd_val(bx, args[1], in_shape);
            let res = lower_simd_cmp(bx, s, lhs, rhs, in_shape, out_shape);
            Some(finish_simd_result(bx, res, result_layout))
        }

        // ---- Unary ops ----
        "simd_neg" => {
            if !matches!(in_elem.kind(), ty::Int(_) | ty::Float(_)) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::UnsupportedOperation {
                        span,
                        name,
                        in_ty,
                        in_elem,
                    },
                    result_layout,
                );
            }
            let shape = SimdShape::from_layout(bx, args[0].layout)?;
            let val = read_simd_val(bx, args[0], shape);
            let res = lower_simd_unary(bx, s, val, shape);
            Some(finish_simd_result(bx, res, result_layout))
        }
        "simd_fabs"
        | "simd_fsqrt"
        | "simd_ceil"
        | "simd_floor"
        | "simd_trunc"
        | "simd_round" => {
            if !is_float(in_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::BasicFloatType {
                        span,
                        name,
                        ty: in_ty,
                    },
                    result_layout,
                );
            }
            let shape = SimdShape::from_layout(bx, args[0].layout)?;
            let val = read_simd_val(bx, args[0], shape);
            let res = lower_simd_unary(bx, s, val, shape);
            Some(finish_simd_result(bx, res, result_layout))
        }
        "simd_round_ties_even" => {
            if !is_float(in_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::BasicFloatType {
                        span,
                        name,
                        ty: in_ty,
                    },
                    result_layout,
                );
            }
            let shape = SimdShape::from_layout(bx, args[0].layout)?;
            let c_sym = match shape.elem_ir {
                TypeId::F32 => "rintf",
                TypeId::F64 => "rint",
                _ => return None,
            };
            let val = read_simd_val(bx, args[0], shape);
            let lanes = unpack_lanes(bx, val, shape);
            let out: Vec<ValueId> = lanes
                .into_iter()
                .map(|a| {
                    let r = crate::intrinsics::emit_libm_call(
                        bx,
                        c_sym,
                        &[shape.elem_ir],
                        shape.elem_ir,
                        &[a],
                    );
                    bx.ensure_scalar(r, shape.elem_ir)
                })
                .collect();
            let res = pack_lanes(bx, &out, shape);
            Some(finish_simd_result(bx, res, result_layout))
        }
        "simd_fcos"
        | "simd_fsin"
        | "simd_fexp"
        | "simd_fexp2"
        | "simd_flog"
        | "simd_flog2"
        | "simd_flog10" => {
            if !is_float(in_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::BasicFloatType {
                        span,
                        name,
                        ty: in_ty,
                    },
                    result_layout,
                );
            }
            let shape = SimdShape::from_layout(bx, args[0].layout)?;
            let c_sym = match (s, shape.elem_ir) {
                ("simd_fsin", TypeId::F32) => "sinf",
                ("simd_fcos", TypeId::F32) => "cosf",
                ("simd_fexp", TypeId::F32) => "expf",
                ("simd_fexp2", TypeId::F32) => "exp2f",
                ("simd_flog", TypeId::F32) => "logf",
                ("simd_flog2", TypeId::F32) => "log2f",
                ("simd_flog10", TypeId::F32) => "log10f",
                ("simd_fsin", TypeId::F64) => "sin",
                ("simd_fcos", TypeId::F64) => "cos",
                ("simd_fexp", TypeId::F64) => "exp",
                ("simd_fexp2", TypeId::F64) => "exp2",
                ("simd_flog", TypeId::F64) => "log",
                ("simd_flog2", TypeId::F64) => "log2",
                ("simd_flog10", TypeId::F64) => "log10",
                _ => return None,
            };
            let val = read_simd_val(bx, args[0], shape);
            let lanes = unpack_lanes(bx, val, shape);
            let out: Vec<ValueId> = lanes
                .into_iter()
                .map(|a| {
                    let r = crate::intrinsics::emit_libm_call(
                        bx,
                        c_sym,
                        &[shape.elem_ir],
                        shape.elem_ir,
                        &[a],
                    );
                    bx.ensure_scalar(r, shape.elem_ir)
                })
                .collect();
            let res = pack_lanes(bx, &out, shape);
            Some(finish_simd_result(bx, res, result_layout))
        }
        "simd_ctlz" | "simd_cttz" | "simd_ctpop" | "simd_bswap" | "simd_bitreverse" => {
            if !is_int_or_uint(in_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::UnsupportedOperation {
                        span,
                        name,
                        in_ty,
                        in_elem,
                    },
                    result_layout,
                );
            }
            let shape = SimdShape::from_layout(bx, args[0].layout)?;
            let val = read_simd_val(bx, args[0], shape);
            let res = lower_simd_unary(bx, s, val, shape);
            Some(finish_simd_result(bx, res, result_layout))
        }

        // ---- Float min / max / fma ----
        "simd_fmin" | "simd_fmax" => {
            if !is_float(in_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::UnsupportedOperation {
                        span,
                        name,
                        in_ty,
                        in_elem,
                    },
                    result_layout,
                );
            }
            let shape = SimdShape::from_layout(bx, args[0].layout)?;
            let lhs = read_simd_val(bx, args[0], shape);
            let rhs = read_simd_val(bx, args[1], shape);
            let op = if s == "simd_fmin" {
                Opcode::FMin
            } else {
                Opcode::FMax
            };
            let res = if let Some(vty) = shape.native_vec_ty() {
                let a = bx.ensure_scalar(lhs, vty);
                let b = bx.ensure_scalar(rhs, vty);
                let v = bx.emit_inst(op, vty, &[a.raw(), b.raw()], 0, InstFlags::NONE);
                bx.ssa(v, vty)
            } else {
                let la = unpack_lanes(bx, lhs, shape);
                let lb = unpack_lanes(bx, rhs, shape);
                let lanes: Vec<ValueId> = la
                    .into_iter()
                    .zip(lb)
                    .map(|(a, b)| {
                        bx.emit_inst(op, shape.elem_ir, &[a.raw(), b.raw()], 0, InstFlags::NONE)
                    })
                    .collect();
                pack_lanes(bx, &lanes, shape)
            };
            Some(finish_simd_result(bx, res, result_layout))
        }
        "simd_minimum_number_nsz" | "simd_maximum_number_nsz" => {
            if !is_float(in_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::UnsupportedOperation {
                        span,
                        name,
                        in_ty,
                        in_elem,
                    },
                    result_layout,
                );
            }
            // IEEE-754-2019 minimumNumber/maximumNumber returns the non-NaN operand
            // even when the other operand is a signaling NaN (ARMv8.0 `fminnm` quiets
            // sNaN instead), so compute lane-wise via unordered checks + select.
            let shape = SimdShape::from_layout(bx, args[0].layout)?;
            let lhs = read_simd_val(bx, args[0], shape);
            let rhs = read_simd_val(bx, args[1], shape);
            let la = unpack_lanes(bx, lhs, shape);
            let lb = unpack_lanes(bx, rhs, shape);
            let pred = if s == "simd_minimum_number_nsz" {
                FCmpPred::Olt
            } else {
                FCmpPred::Ogt
            };
            let lanes: Vec<ValueId> = la
                .into_iter()
                .zip(lb)
                .map(|(a, b)| {
                    let a_nan = bx.emit_inst(
                        Opcode::FCmp,
                        TypeId::I1,
                        &[a.raw(), a.raw()],
                        FCmpPred::Uno as u16,
                        InstFlags::NONE,
                    );
                    let b_nan = bx.emit_inst(
                        Opcode::FCmp,
                        TypeId::I1,
                        &[b.raw(), b.raw()],
                        FCmpPred::Uno as u16,
                        InstFlags::NONE,
                    );
                    let cmp = bx.emit_inst(
                        Opcode::FCmp,
                        TypeId::I1,
                        &[a.raw(), b.raw()],
                        pred as u16,
                        InstFlags::NONE,
                    );
                    let ord = bx.emit_inst(
                        Opcode::Select,
                        shape.elem_ir,
                        &[cmp.raw(), a.raw(), b.raw()],
                        0,
                        InstFlags::NONE,
                    );
                    let r1 = bx.emit_inst(
                        Opcode::Select,
                        shape.elem_ir,
                        &[a_nan.raw(), b.raw(), ord.raw()],
                        0,
                        InstFlags::NONE,
                    );
                    bx.emit_inst(
                        Opcode::Select,
                        shape.elem_ir,
                        &[b_nan.raw(), a.raw(), r1.raw()],
                        0,
                        InstFlags::NONE,
                    )
                })
                .collect();
            let res = pack_lanes(bx, &lanes, shape);
            Some(finish_simd_result(bx, res, result_layout))
        }
        "simd_fma" | "simd_relaxed_fma" => {
            if !is_float(in_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::BasicFloatType {
                        span,
                        name,
                        ty: in_ty,
                    },
                    result_layout,
                );
            }
            let shape = SimdShape::from_layout(bx, args[0].layout)?;
            let a = read_simd_val(bx, args[0], shape);
            let b = read_simd_val(bx, args[1], shape);
            let c = read_simd_val(bx, args[2], shape);
            let res = if let Some(vty) = shape.native_vec_ty() {
                let va = bx.ensure_scalar(a, vty);
                let vb = bx.ensure_scalar(b, vty);
                let vc = bx.ensure_scalar(c, vty);
                let v = bx.emit_inst(
                    Opcode::Fma,
                    vty,
                    &[va.raw(), vb.raw(), vc.raw()],
                    0,
                    InstFlags::NONE,
                );
                bx.ssa(v, vty)
            } else {
                let la = unpack_lanes(bx, a, shape);
                let lb = unpack_lanes(bx, b, shape);
                let lc = unpack_lanes(bx, c, shape);
                let lanes: Vec<ValueId> = la
                    .into_iter()
                    .zip(lb)
                    .zip(lc)
                    .map(|((x, y), z)| {
                        bx.emit_inst(
                            Opcode::Fma,
                            shape.elem_ir,
                            &[x.raw(), y.raw(), z.raw()],
                            0,
                            InstFlags::NONE,
                        )
                    })
                    .collect();
                pack_lanes(bx, &lanes, shape)
            };
            Some(finish_simd_result(bx, res, result_layout))
        }

        // ---- Funnel shifts ----
        "simd_funnel_shl" | "simd_funnel_shr" => {
            if !is_int_or_uint(in_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::UnsupportedOperation {
                        span,
                        name,
                        in_ty,
                        in_elem,
                    },
                    result_layout,
                );
            }
            let shape = SimdShape::from_layout(bx, args[0].layout)?;
            let va_raw = read_simd_val(bx, args[0], shape);
            let vb_raw = read_simd_val(bx, args[1], shape);
            let vs_raw = read_simd_val(bx, args[2], shape);
            let a = unpack_lanes(bx, va_raw, shape);
            let b = unpack_lanes(bx, vb_raw, shape);
            let sh = unpack_lanes(bx, vs_raw, shape);
            let bits = u64::from(shape.elem_ir.int_bits().unwrap_or(32));
            let mask_c = bx.hoist_const_int(shape.elem_ir, bits - 1);
            let one_c = bx.hoist_const_int(shape.elem_ir, 1);
            let is_left = s == "simd_funnel_shl";
            let mut out = Vec::with_capacity(a.len());
            for ((va, vb), vs) in a.into_iter().zip(b).zip(sh) {
                // `k` is in `0..bits`, so `(bits - 1) - k` is strictly in `0..bits`.
                // Splitting the complementary shift into a shift by 1 followed by a shift
                // by `(bits - 1) - k` never shifts by `bits` (avoiding Poison when `k == 0`)
                // and naturally produces 0 for the complementary half at `k == 0`.
                let k = bx.emit_inst(
                    Opcode::And,
                    shape.elem_ir,
                    &[vs.raw(), mask_c.raw()],
                    0,
                    InstFlags::NONE,
                );
                let inv_k_m1 = bx.emit_inst(
                    Opcode::Sub,
                    shape.elem_ir,
                    &[mask_c.raw(), k.raw()],
                    0,
                    InstFlags::NONE,
                );
                let shifted = if is_left {
                    let hi = bx.emit_inst(
                        Opcode::Shl,
                        shape.elem_ir,
                        &[va.raw(), k.raw()],
                        0,
                        InstFlags::NONE,
                    );
                    let vb_s1 = bx.emit_inst(
                        Opcode::LShr,
                        shape.elem_ir,
                        &[vb.raw(), one_c.raw()],
                        0,
                        InstFlags::NONE,
                    );
                    let lo = bx.emit_inst(
                        Opcode::LShr,
                        shape.elem_ir,
                        &[vb_s1.raw(), inv_k_m1.raw()],
                        0,
                        InstFlags::NONE,
                    );
                    bx.emit_inst(
                        Opcode::Or,
                        shape.elem_ir,
                        &[hi.raw(), lo.raw()],
                        0,
                        InstFlags::NONE,
                    )
                } else {
                    let lo = bx.emit_inst(
                        Opcode::LShr,
                        shape.elem_ir,
                        &[vb.raw(), k.raw()],
                        0,
                        InstFlags::NONE,
                    );
                    let va_s1 = bx.emit_inst(
                        Opcode::Shl,
                        shape.elem_ir,
                        &[va.raw(), one_c.raw()],
                        0,
                        InstFlags::NONE,
                    );
                    let hi = bx.emit_inst(
                        Opcode::Shl,
                        shape.elem_ir,
                        &[va_s1.raw(), inv_k_m1.raw()],
                        0,
                        InstFlags::NONE,
                    );
                    bx.emit_inst(
                        Opcode::Or,
                        shape.elem_ir,
                        &[hi.raw(), lo.raw()],
                        0,
                        InstFlags::NONE,
                    )
                };
                out.push(shifted);
            }
            let res = pack_lanes(bx, &out, shape);
            Some(finish_simd_result(bx, res, result_layout))
        }

        // ---- Extract / Insert ----
        "simd_extract" | "simd_extract_dyn" => {
            if ret_ty != in_elem {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ReturnType {
                        span,
                        name,
                        in_elem,
                        in_ty,
                        ret_ty,
                    },
                    result_layout,
                );
            }
            let shape = SimdShape::from_layout(bx, args[0].layout)?;
            let idx_val = args[1].immediate();
            if s == "simd_extract"
                && let Some(const_idx) = bx.cx().const_to_opt_u128(idx_val, false)
                && const_idx >= u128::from(in_len)
            {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdIndexOutOfBounds {
                        span,
                        name,
                        arg_idx: 1,
                        total_len: u128::from(in_len),
                    },
                    result_layout,
                );
            }
            let vec_val = read_simd_val(bx, args[0], shape);
            let res = if let Some(const_idx) = extract_const_u32(bx, idx_val)
                && const_idx < shape.lanes
            {
                if let Some(vty) = shape.native_vec_ty() {
                    let vv = bx.ensure_scalar(vec_val, vty);
                    let ev = bx.emit_inst(
                        Opcode::VecExtractLane,
                        shape.elem_ir,
                        &[vv.raw()],
                        const_idx as u16,
                        InstFlags::NONE,
                    );
                    bx.ssa(ev, shape.elem_ir)
                } else {
                    let lanes = unpack_lanes(bx, vec_val, shape);
                    bx.ssa(lanes[const_idx as usize], shape.elem_ir)
                }
            } else {
                let sz = Size::from_bytes(shape.total_bytes().max(1));
                let al = Align::from_bytes(shape.total_bytes().min(16).next_power_of_two().max(1))
                    .unwrap_or(Align::ONE);
                let slot = bx.alloca(sz, al);
                bx.store(vec_val, slot, al);
                let idx_i64 = bx.intcast(idx_val, bx.type_i64(), false);
                let byte_off = bx.mul(idx_i64, bx.const_u64(shape.elem_bytes()));
                let elem_ptr = bx.ptradd(slot, byte_off);
                let elem_al =
                    Align::from_bytes(shape.elem_bytes().next_power_of_two()).unwrap_or(Align::ONE);
                bx.load(WzType::Ir(shape.elem_ir), elem_ptr, elem_al)
            };
            Some(finish_simd_result(bx, res, result_layout))
        }
        "simd_insert" | "simd_insert_dyn" => {
            if in_elem != args[2].layout.ty {
                return simd_err(
                    bx,
                    InvalidMonomorphization::InsertedType {
                        span,
                        name,
                        in_elem,
                        in_ty,
                        out_ty: args[2].layout.ty,
                    },
                    result_layout,
                );
            }
            let shape = SimdShape::from_layout(bx, args[0].layout)?;
            let idx_val = args[1].immediate();
            if s == "simd_insert"
                && let Some(const_idx) = bx.cx().const_to_opt_u128(idx_val, false)
                && const_idx >= u128::from(in_len)
            {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdIndexOutOfBounds {
                        span,
                        name,
                        arg_idx: 1,
                        total_len: u128::from(in_len),
                    },
                    result_layout,
                );
            }
            let vec_val = read_simd_val(bx, args[0], shape);
            let elem_val = args[2].immediate();
            let res = if let Some(const_idx) = extract_const_u32(bx, idx_val)
                && const_idx < shape.lanes
            {
                if let Some(vty) = shape.native_vec_ty() {
                    let vv = bx.ensure_scalar(vec_val, vty);
                    let ev = bx.ensure_scalar(elem_val, shape.elem_ir);
                    let nv = bx.emit_inst(
                        Opcode::VecInsertLane,
                        vty,
                        &[vv.raw(), ev.raw()],
                        const_idx as u16,
                        InstFlags::NONE,
                    );
                    bx.ssa(nv, vty)
                } else {
                    let mut lanes = unpack_lanes(bx, vec_val, shape);
                    lanes[const_idx as usize] = bx.ensure_scalar(elem_val, shape.elem_ir);
                    pack_lanes(bx, &lanes, shape)
                }
            } else {
                let sz = Size::from_bytes(shape.total_bytes().max(1));
                let al = Align::from_bytes(shape.total_bytes().min(16).next_power_of_two().max(1))
                    .unwrap_or(Align::ONE);
                let slot = bx.alloca(sz, al);
                bx.store(vec_val, slot, al);
                let idx_i64 = bx.intcast(idx_val, bx.type_i64(), false);
                let byte_off = bx.mul(idx_i64, bx.const_u64(shape.elem_bytes()));
                let elem_ptr = bx.ptradd(slot, byte_off);
                let elem_al =
                    Align::from_bytes(shape.elem_bytes().next_power_of_two()).unwrap_or(Align::ONE);
                bx.store(elem_val, elem_ptr, elem_al);
                bx.load(shape.wz_ty, slot, al)
            };
            Some(finish_simd_result(bx, res, result_layout))
        }

        // ---- Shuffle ----
        "simd_shuffle" | "simd_shuffle_const_generic" => {
            let n: u64 = if s == "simd_shuffle" {
                let idx_ty = args[2].layout.ty;
                if idx_ty.is_simd()
                    && matches!(
                        idx_ty.simd_size_and_type(bx.tcx()).1.kind(),
                        ty::Uint(ty::UintTy::U32)
                    )
                {
                    idx_ty.simd_size_and_type(bx.tcx()).0
                } else {
                    return simd_err(
                        bx,
                        InvalidMonomorphization::SimdShuffle {
                            span,
                            name,
                            ty: idx_ty,
                        },
                        result_layout,
                    );
                }
            } else {
                instance.args[2].expect_const().to_branch().len() as u64
            };
            if !ret_ty.is_simd() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdReturn {
                        span,
                        name,
                        ty: ret_ty,
                    },
                    result_layout,
                );
            }
            let (out_len, out_ty) = ret_ty.simd_size_and_type(bx.tcx());
            if out_len != n {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ReturnLength {
                        span,
                        name,
                        in_len: n,
                        ret_ty,
                        out_len,
                    },
                    result_layout,
                );
            }
            if in_elem != out_ty {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ReturnElement {
                        span,
                        name,
                        in_elem,
                        in_ty,
                        ret_ty,
                        out_ty,
                    },
                    result_layout,
                );
            }
            let in_shape = SimdShape::from_layout(bx, args[0].layout)?;
            let out_shape = SimdShape::from_layout(bx, result_layout)?;
            let indices = extract_shuffle_indices(bx, instance, s, args, out_shape.lanes, span);
            let total_len = u128::from(in_len) * 2;
            let mut oob = false;
            for (arg_idx, &idx) in indices.iter().enumerate() {
                if u128::from(idx) >= total_len {
                    bx.tcx()
                        .dcx()
                        .emit_err(InvalidMonomorphization::SimdIndexOutOfBounds {
                            span,
                            name,
                            arg_idx: arg_idx as u64,
                            total_len,
                        });
                    oob = true;
                    if s == "simd_shuffle" {
                        break;
                    }
                }
            }
            if oob {
                let dummy = bx.cx().const_null(bx.cx().immediate_backend_type(result_layout));
                return Some(finish_simd_result(bx, dummy, result_layout));
            }
            let a = read_simd_val(bx, args[0], in_shape);
            let b = read_simd_val(bx, args[1], in_shape);
            let res = lower_simd_shuffle(bx, a, b, in_shape, out_shape, &indices);
            Some(finish_simd_result(bx, res, result_layout))
        }

        // ---- Select & Bitmask ----
        "simd_select" => {
            if !args[1].layout.ty.is_simd() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdArgument {
                        span,
                        name,
                        ty: args[1].layout.ty,
                    },
                    result_layout,
                );
            }
            let (v_len, _) = args[1].layout.ty.simd_size_and_type(bx.tcx());
            if in_len != v_len {
                return simd_err(
                    bx,
                    InvalidMonomorphization::MismatchedLengths {
                        span,
                        name,
                        m_len: in_len,
                        v_len,
                    },
                    result_layout,
                );
            }
            if !is_int_or_uint(in_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::MaskWrongElementType {
                        span,
                        name,
                        ty: in_elem,
                    },
                    result_layout,
                );
            }
            let mask_shape = SimdShape::from_layout(bx, args[0].layout)?;
            let val_shape = SimdShape::from_layout(bx, args[1].layout)?;
            let mask_val = read_simd_val(bx, args[0], mask_shape);
            let yes_val = read_simd_val(bx, args[1], val_shape);
            let no_val = read_simd_val(bx, args[2], val_shape);
            let res = lower_simd_select(bx, mask_val, yes_val, no_val, mask_shape, val_shape);
            Some(finish_simd_result(bx, res, result_layout))
        }
        "simd_bitmask" => {
            if !is_int_or_uint(in_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::MaskWrongElementType {
                        span,
                        name,
                        ty: in_elem,
                    },
                    result_layout,
                );
            }
            let expected_int_bits = in_len.max(8).next_power_of_two();
            let expected_bytes = in_len.div_ceil(8);
            let valid_ret = match ret_ty.kind() {
                ty::Uint(i) if i.bit_width() == Some(expected_int_bits) => true,
                ty::Array(elem, alen)
                    if matches!(elem.kind(), ty::Uint(ty::UintTy::U8))
                        && alen.try_to_target_usize(bx.tcx()) == Some(expected_bytes) =>
                {
                    true
                }
                _ => false,
            };
            if !valid_ret {
                return simd_err(
                    bx,
                    InvalidMonomorphization::CannotReturn {
                        span,
                        name,
                        ret_ty,
                        expected_int_bits,
                        expected_bytes,
                    },
                    result_layout,
                );
            }
            let in_shape = SimdShape::from_layout(bx, args[0].layout)?;
            let mask_val = read_simd_val(bx, args[0], in_shape);
            Some(lower_simd_bitmask(
                bx,
                mask_val,
                in_shape,
                result_layout,
                result_place,
            ))
        }

        // ---- Reductions ----
        "simd_reduce_add_ordered"
        | "simd_reduce_add_unordered"
        | "simd_reduce_mul_ordered"
        | "simd_reduce_mul_unordered" => {
            if ret_ty != in_elem {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ReturnType {
                        span,
                        name,
                        in_elem,
                        in_ty,
                        ret_ty,
                    },
                    result_layout,
                );
            }
            match in_elem.kind() {
                ty::Int(_) | ty::Uint(_) => {}
                ty::Float(f) => {
                    if matches!(
                        s,
                        "simd_reduce_add_unordered" | "simd_reduce_mul_unordered"
                    ) && !matches!(f.bit_width(), 32 | 64)
                    {
                        return simd_err(
                            bx,
                            InvalidMonomorphization::UnsupportedSymbolOfSize {
                                span,
                                name,
                                symbol: name,
                                in_ty,
                                in_elem,
                                size: f.bit_width(),
                                ret_ty,
                            },
                            result_layout,
                        );
                    }
                }
                _ => {
                    return simd_err(
                        bx,
                        InvalidMonomorphization::UnsupportedSymbol {
                            span,
                            name,
                            symbol: name,
                            in_ty,
                            in_elem,
                            ret_ty,
                        },
                        result_layout,
                    );
                }
            }
            let in_shape = SimdShape::from_layout(bx, args[0].layout)?;
            let vec_val = read_simd_val(bx, args[0], in_shape);
            let init = if args.len() > 1 {
                Some(args[1].immediate())
            } else {
                None
            };
            let res = lower_simd_reduce(bx, s, vec_val, init, in_shape, result_layout);
            Some(finish_simd_result(bx, res, result_layout))
        }
        "simd_reduce_and" | "simd_reduce_or" | "simd_reduce_xor" | "simd_reduce_min"
        | "simd_reduce_max" => {
            if ret_ty != in_elem {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ReturnType {
                        span,
                        name,
                        in_elem,
                        in_ty,
                        ret_ty,
                    },
                    result_layout,
                );
            }
            if !is_int_or_uint(in_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::UnsupportedSymbol {
                        span,
                        name,
                        symbol: name,
                        in_ty,
                        in_elem,
                        ret_ty,
                    },
                    result_layout,
                );
            }
            let in_shape = SimdShape::from_layout(bx, args[0].layout)?;
            let vec_val = read_simd_val(bx, args[0], in_shape);
            let res = lower_simd_reduce(bx, s, vec_val, None, in_shape, result_layout);
            Some(finish_simd_result(bx, res, result_layout))
        }
        "simd_reduce_all" | "simd_reduce_any" => {
            if !is_int_or_uint(in_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::UnsupportedSymbol {
                        span,
                        name,
                        symbol: name,
                        in_ty,
                        in_elem,
                        ret_ty,
                    },
                    result_layout,
                );
            }
            let in_shape = SimdShape::from_layout(bx, args[0].layout)?;
            let vec_val = read_simd_val(bx, args[0], in_shape);
            let res = lower_simd_reduce(bx, s, vec_val, None, in_shape, result_layout);
            Some(finish_simd_result(bx, res, result_layout))
        }

        // ---- Element-wise casts ----
        "simd_cast" | "simd_as" => {
            if !ret_ty.is_simd() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdReturn {
                        span,
                        name,
                        ty: ret_ty,
                    },
                    result_layout,
                );
            }
            let (out_len, out_elem) = ret_ty.simd_size_and_type(bx.tcx());
            if in_len != out_len {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ReturnLengthInputType {
                        span,
                        name,
                        in_len,
                        in_ty,
                        ret_ty,
                        out_len,
                    },
                    result_layout,
                );
            }
            if in_elem != out_elem
                && (!(is_int_or_uint(in_elem) || is_float(in_elem))
                    || !(is_int_or_uint(out_elem) || is_float(out_elem)))
            {
                return simd_err(
                    bx,
                    InvalidMonomorphization::UnsupportedCast {
                        span,
                        name,
                        in_ty,
                        in_elem,
                        ret_ty,
                        out_elem,
                    },
                    result_layout,
                );
            }
            let in_shape = SimdShape::from_layout(bx, args[0].layout)?;
            let out_shape = SimdShape::from_layout(bx, result_layout)?;
            let vec_val = read_simd_val(bx, args[0], in_shape);
            let res = lower_simd_cast(bx, s, vec_val, in_shape, out_shape);
            Some(finish_simd_result(bx, res, result_layout))
        }
        "simd_bitcast" => {
            if !ret_ty.is_simd() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdReturn {
                        span,
                        name,
                        ty: ret_ty,
                    },
                    result_layout,
                );
            }
            let in_shape = SimdShape::from_layout(bx, args[0].layout)?;
            let out_shape = SimdShape::from_layout(bx, result_layout)?;
            if in_shape.total_bytes() != out_shape.total_bytes() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::UnsupportedCast {
                        span,
                        name,
                        in_ty,
                        in_elem,
                        ret_ty,
                        out_elem: out_shape.elem_ty,
                    },
                    result_layout,
                );
            }
            let vec_val = read_simd_val(bx, args[0], in_shape);
            let res = bx.bitcast(vec_val, out_shape.wz_ty);
            Some(finish_simd_result(bx, res, result_layout))
        }
        "simd_cast_ptr" => {
            if !ret_ty.is_simd() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdReturn {
                        span,
                        name,
                        ty: ret_ty,
                    },
                    result_layout,
                );
            }
            let (out_len, out_elem) = ret_ty.simd_size_and_type(bx.tcx());
            if in_len != out_len {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ReturnLengthInputType {
                        span,
                        name,
                        in_len,
                        in_ty,
                        ret_ty,
                        out_len,
                    },
                    result_layout,
                );
            }
            for elem in [in_elem, out_elem] {
                match elem.kind() {
                    ty::RawPtr(p_ty, _) => {
                        let meta = p_ty.ptr_metadata_ty(bx.tcx(), |ty| {
                            bx.tcx().normalize_erasing_regions(bx.typing_env(), ty)
                        });
                        if !meta.is_unit() {
                            return simd_err(
                                bx,
                                InvalidMonomorphization::CastWidePointer {
                                    span,
                                    name,
                                    ty: elem,
                                },
                                result_layout,
                            );
                        }
                    }
                    _ => {
                        return simd_err(
                            bx,
                            InvalidMonomorphization::ExpectedPointer {
                                span,
                                name,
                                ty: elem,
                            },
                            result_layout,
                        );
                    }
                }
            }
            let in_shape = SimdShape::from_layout(bx, args[0].layout)?;
            let out_shape = SimdShape::from_layout(bx, result_layout)?;
            let vec_val = read_simd_val(bx, args[0], in_shape);
            let res = lower_simd_cast(bx, s, vec_val, in_shape, out_shape);
            Some(finish_simd_result(bx, res, result_layout))
        }
        "simd_expose_provenance" => {
            if !ret_ty.is_simd() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdReturn {
                        span,
                        name,
                        ty: ret_ty,
                    },
                    result_layout,
                );
            }
            let (out_len, out_elem) = ret_ty.simd_size_and_type(bx.tcx());
            if in_len != out_len {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ReturnLengthInputType {
                        span,
                        name,
                        in_len,
                        in_ty,
                        ret_ty,
                        out_len,
                    },
                    result_layout,
                );
            }
            if !matches!(in_elem.kind(), ty::RawPtr(_, _)) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ExpectedPointer {
                        span,
                        name,
                        ty: in_elem,
                    },
                    result_layout,
                );
            }
            if !matches!(out_elem.kind(), ty::Uint(ty::UintTy::Usize)) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ExpectedUsize {
                        span,
                        name,
                        ty: out_elem,
                    },
                    result_layout,
                );
            }
            let in_shape = SimdShape::from_layout(bx, args[0].layout)?;
            let out_shape = SimdShape::from_layout(bx, result_layout)?;
            let vec_val = read_simd_val(bx, args[0], in_shape);
            let res = lower_simd_cast(bx, s, vec_val, in_shape, out_shape);
            Some(finish_simd_result(bx, res, result_layout))
        }
        "simd_with_exposed_provenance" => {
            if !ret_ty.is_simd() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdReturn {
                        span,
                        name,
                        ty: ret_ty,
                    },
                    result_layout,
                );
            }
            let (out_len, out_elem) = ret_ty.simd_size_and_type(bx.tcx());
            if in_len != out_len {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ReturnLengthInputType {
                        span,
                        name,
                        in_len,
                        in_ty,
                        ret_ty,
                        out_len,
                    },
                    result_layout,
                );
            }
            if !matches!(in_elem.kind(), ty::Uint(ty::UintTy::Usize)) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ExpectedUsize {
                        span,
                        name,
                        ty: in_elem,
                    },
                    result_layout,
                );
            }
            if !matches!(out_elem.kind(), ty::RawPtr(_, _)) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ExpectedPointer {
                        span,
                        name,
                        ty: out_elem,
                    },
                    result_layout,
                );
            }
            let in_shape = SimdShape::from_layout(bx, args[0].layout)?;
            let out_shape = SimdShape::from_layout(bx, result_layout)?;
            let vec_val = read_simd_val(bx, args[0], in_shape);
            let res = lower_simd_cast(bx, s, vec_val, in_shape, out_shape);
            Some(finish_simd_result(bx, res, result_layout))
        }

        // ---- Pointer arithmetic offset ----
        "simd_arith_offset" => {
            let ptr_shape = SimdShape::from_layout(bx, args[0].layout)?;
            let off_shape = SimdShape::from_layout(bx, args[1].layout)?;
            let ptrs_raw = read_simd_val(bx, args[0], ptr_shape);
            let offs_raw = read_simd_val(bx, args[1], off_shape);
            let ptrs = unpack_lanes(bx, ptrs_raw, ptr_shape);
            let offs = unpack_lanes(bx, offs_raw, off_shape);
            let pointee_size = match ptr_shape.elem_ty.kind() {
                ty::RawPtr(inner, _) => bx.layout_of(*inner).size.bytes(),
                _ => 1,
            };
            let stride = bx.hoist_const_int(TypeId::I64, pointee_size);
            let mut out = Vec::with_capacity(ptrs.len());
            for (p, o) in ptrs.into_iter().zip(offs) {
                let o64 =
                    bx.coerce_int_width(o, off_shape.elem_ir, TypeId::I64, off_shape.elem_signed);
                let byte_off = if pointee_size == 1 {
                    o64
                } else {
                    bx.emit_inst(
                        Opcode::Mul,
                        TypeId::I64,
                        &[o64.raw(), stride.raw()],
                        0,
                        InstFlags::NONE,
                    )
                };
                out.push(bx.emit_inst(
                    Opcode::PtrOffset,
                    TypeId::PTR,
                    &[p.raw(), byte_off.raw()],
                    0,
                    InstFlags::NONE,
                ));
            }
            let res = pack_lanes(bx, &out, ptr_shape);
            Some(finish_simd_result(bx, res, result_layout))
        }

        // ---- Gather / Scatter / Masked Load / Masked Store ----
        "simd_gather" => {
            if !args[1].layout.ty.is_simd() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdSecond {
                        span,
                        name,
                        ty: args[1].layout.ty,
                    },
                    result_layout,
                );
            }
            if !args[2].layout.ty.is_simd() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdThird {
                        span,
                        name,
                        ty: args[2].layout.ty,
                    },
                    result_layout,
                );
            }
            if !ret_ty.is_simd() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdReturn {
                        span,
                        name,
                        ty: ret_ty,
                    },
                    result_layout,
                );
            }
            let (out_len, elem1) = args[1].layout.ty.simd_size_and_type(bx.tcx());
            let (out_len2, elem2) = args[2].layout.ty.simd_size_and_type(bx.tcx());
            if in_len != out_len {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SecondArgumentLength {
                        span,
                        name,
                        in_len,
                        in_ty,
                        arg_ty: args[1].layout.ty,
                        out_len,
                    },
                    result_layout,
                );
            }
            if in_len != out_len2 {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ThirdArgumentLength {
                        span,
                        name,
                        in_len,
                        in_ty,
                        arg_ty: args[2].layout.ty,
                        out_len: out_len2,
                    },
                    result_layout,
                );
            }
            if ret_ty != in_ty {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ExpectedReturnType {
                        span,
                        name,
                        in_ty,
                        ret_ty,
                    },
                    result_layout,
                );
            }
            if !matches!(*elem1.kind(), ty::RawPtr(p_ty, _) if p_ty == in_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ExpectedElementType {
                        span,
                        name,
                        expected_element: elem1,
                        second_arg: args[1].layout.ty,
                        in_elem,
                        in_ty,
                        mutability: ExpectedPointerMutability::Not,
                    },
                    result_layout,
                );
            }
            if !is_int_or_uint(elem2) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::MaskWrongElementType {
                        span,
                        name,
                        ty: elem2,
                    },
                    result_layout,
                );
            }
            let val_shape = SimdShape::from_layout(bx, args[0].layout)?;
            let ptr_shape = SimdShape::from_layout(bx, args[1].layout)?;
            let mask_shape = SimdShape::from_layout(bx, args[2].layout)?;
            let pt_raw = read_simd_val(bx, args[0], val_shape);
            let ptrs_raw = read_simd_val(bx, args[1], ptr_shape);
            let masks_raw = read_simd_val(bx, args[2], mask_shape);
            let passthru = unpack_lanes(bx, pt_raw, val_shape);
            let ptrs = unpack_lanes(bx, ptrs_raw, ptr_shape);
            let masks = unpack_lanes(bx, masks_raw, mask_shape);
            let res = lower_simd_gather(bx, &passthru, &ptrs, &masks, val_shape, mask_shape);
            Some(finish_simd_result(bx, res, result_layout))
        }
        "simd_scatter" => {
            if !args[1].layout.ty.is_simd() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdSecond {
                        span,
                        name,
                        ty: args[1].layout.ty,
                    },
                    result_layout,
                );
            }
            if !args[2].layout.ty.is_simd() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdThird {
                        span,
                        name,
                        ty: args[2].layout.ty,
                    },
                    result_layout,
                );
            }
            let (out_len, elem1) = args[1].layout.ty.simd_size_and_type(bx.tcx());
            let (out_len2, elem2) = args[2].layout.ty.simd_size_and_type(bx.tcx());
            if in_len != out_len {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SecondArgumentLength {
                        span,
                        name,
                        in_len,
                        in_ty,
                        arg_ty: args[1].layout.ty,
                        out_len,
                    },
                    result_layout,
                );
            }
            if in_len != out_len2 {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ThirdArgumentLength {
                        span,
                        name,
                        in_len,
                        in_ty,
                        arg_ty: args[2].layout.ty,
                        out_len: out_len2,
                    },
                    result_layout,
                );
            }
            if !matches!(*elem1.kind(), ty::RawPtr(p_ty, m) if p_ty == in_elem && m.is_mut()) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ExpectedElementType {
                        span,
                        name,
                        expected_element: elem1,
                        second_arg: args[1].layout.ty,
                        in_elem,
                        in_ty,
                        mutability: ExpectedPointerMutability::Mut,
                    },
                    result_layout,
                );
            }
            if !is_int_or_uint(elem2) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::MaskWrongElementType {
                        span,
                        name,
                        ty: elem2,
                    },
                    result_layout,
                );
            }
            let val_shape = SimdShape::from_layout(bx, args[0].layout)?;
            let ptr_shape = SimdShape::from_layout(bx, args[1].layout)?;
            let mask_shape = SimdShape::from_layout(bx, args[2].layout)?;
            let vals_raw = read_simd_val(bx, args[0], val_shape);
            let ptrs_raw = read_simd_val(bx, args[1], ptr_shape);
            let masks_raw = read_simd_val(bx, args[2], mask_shape);
            let vals = unpack_lanes(bx, vals_raw, val_shape);
            let ptrs = unpack_lanes(bx, ptrs_raw, ptr_shape);
            let masks = unpack_lanes(bx, masks_raw, mask_shape);
            lower_simd_scatter(bx, &vals, &ptrs, &masks, val_shape, mask_shape);
            Some(IntrinsicResult::Operand(OperandValue::ZeroSized))
        }
        "simd_masked_load" => {
            let values_ty = args[2].layout.ty;
            if !values_ty.is_simd() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdThird {
                        span,
                        name,
                        ty: values_ty,
                    },
                    result_layout,
                );
            }
            if !ret_ty.is_simd() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdReturn {
                        span,
                        name,
                        ty: ret_ty,
                    },
                    result_layout,
                );
            }
            let (values_len, values_elem) = values_ty.simd_size_and_type(bx.tcx());
            if values_len != in_len {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ThirdArgumentLength {
                        span,
                        name,
                        in_len,
                        in_ty,
                        arg_ty: values_ty,
                        out_len: values_len,
                    },
                    result_layout,
                );
            }
            if ret_ty != values_ty {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ExpectedReturnType {
                        span,
                        name,
                        in_ty: values_ty,
                        ret_ty,
                    },
                    result_layout,
                );
            }
            let pointer_ty = args[1].layout.ty;
            if !matches!(*pointer_ty.kind(), ty::RawPtr(p_ty, _) if p_ty == values_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ExpectedElementType {
                        span,
                        name,
                        expected_element: values_elem,
                        second_arg: pointer_ty,
                        in_elem: values_elem,
                        in_ty: values_ty,
                        mutability: ExpectedPointerMutability::Not,
                    },
                    result_layout,
                );
            }
            if !is_int_or_uint(in_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::MaskWrongElementType {
                        span,
                        name,
                        ty: in_elem,
                    },
                    result_layout,
                );
            }
            let mask_shape = SimdShape::from_layout(bx, args[0].layout)?;
            let val_shape = SimdShape::from_layout(bx, args[2].layout)?;
            let mask_val = read_simd_val(bx, args[0], mask_shape);
            let base_ptr = args[1].immediate();
            let passthru_val = read_simd_val(bx, args[2], val_shape);
            let res =
                lower_simd_masked_load(bx, mask_val, base_ptr, passthru_val, mask_shape, val_shape);
            Some(finish_simd_result(bx, res, result_layout))
        }
        "simd_masked_store" => {
            let values_ty = args[2].layout.ty;
            if !values_ty.is_simd() {
                return simd_err(
                    bx,
                    InvalidMonomorphization::SimdThird {
                        span,
                        name,
                        ty: values_ty,
                    },
                    result_layout,
                );
            }
            let (values_len, values_elem) = values_ty.simd_size_and_type(bx.tcx());
            if values_len != in_len {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ThirdArgumentLength {
                        span,
                        name,
                        in_len,
                        in_ty,
                        arg_ty: values_ty,
                        out_len: values_len,
                    },
                    result_layout,
                );
            }
            let pointer_ty = args[1].layout.ty;
            if !matches!(*pointer_ty.kind(), ty::RawPtr(p_ty, m) if p_ty == values_elem && m.is_mut())
            {
                return simd_err(
                    bx,
                    InvalidMonomorphization::ExpectedElementType {
                        span,
                        name,
                        expected_element: values_elem,
                        second_arg: pointer_ty,
                        in_elem: values_elem,
                        in_ty: values_ty,
                        mutability: ExpectedPointerMutability::Mut,
                    },
                    result_layout,
                );
            }
            if !is_int_or_uint(in_elem) {
                return simd_err(
                    bx,
                    InvalidMonomorphization::MaskWrongElementType {
                        span,
                        name,
                        ty: in_elem,
                    },
                    result_layout,
                );
            }
            let mask_shape = SimdShape::from_layout(bx, args[0].layout)?;
            let val_shape = SimdShape::from_layout(bx, args[2].layout)?;
            let mask_val = read_simd_val(bx, args[0], mask_shape);
            let base_ptr = args[1].immediate();
            let data_val = read_simd_val(bx, args[2], val_shape);
            lower_simd_masked_store(bx, mask_val, base_ptr, data_val, mask_shape, val_shape);
            Some(IntrinsicResult::Operand(OperandValue::ZeroSized))
        }

        _ => None,
    }
}

fn lower_simd_binop<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    name: &str,
    lhs: WzValue,
    rhs: WzValue,
    shape: SimdShape<'tcx>,
) -> WzValue {
    let op = match (name, shape.elem_is_float, shape.elem_signed) {
        ("simd_add", true, _) => Opcode::FAdd,
        ("simd_add", false, _) => Opcode::Add,
        ("simd_sub", true, _) => Opcode::FSub,
        ("simd_sub", false, _) => Opcode::Sub,
        ("simd_mul", true, _) => Opcode::FMul,
        ("simd_mul", false, _) => Opcode::Mul,
        ("simd_div", true, _) => Opcode::FDiv,
        ("simd_div", false, true) => Opcode::SDiv,
        ("simd_div", false, false) => Opcode::UDiv,
        ("simd_rem", true, _) => Opcode::FRem,
        ("simd_rem", false, true) => Opcode::SRem,
        ("simd_rem", false, false) => Opcode::URem,
        ("simd_and", _, _) => Opcode::And,
        ("simd_or", _, _) => Opcode::Or,
        ("simd_xor", _, _) => Opcode::Xor,
        ("simd_shl", _, _) => Opcode::Shl,
        ("simd_shr", _, true) => Opcode::AShr,
        ("simd_shr", _, false) => Opcode::LShr,
        _ => unreachable!(),
    };

    if let Some(vty) = shape.native_vec_ty()
        && !matches!(
            op,
            Opcode::SDiv | Opcode::UDiv | Opcode::SRem | Opcode::URem | Opcode::FRem
        )
    {
        if bx.cx().target.arch == wz_target::Arch::AArch64
            && matches!(vty, TypeId::V128_I32 | TypeId::V128_I16)
            && matches!(op, Opcode::Add | Opcode::Sub)
        {
            let is_sub = op == Opcode::Sub;
            if let Some(res) = try_emit_aarch64_v128_mla_mls_indexed(bx, lhs, rhs, vty, is_sub) {
                return res;
            }
            if !is_sub
                && let Some(res) = try_emit_aarch64_v128_mla_mls_indexed(bx, rhs, lhs, vty, false)
            {
                return res;
            }
        }
        if bx.cx().target.arch == wz_target::Arch::AArch64
            && op == Opcode::Mul
            && let Some((arr, elem_suffix, elem_ty, indexed_constraint)) = match vty {
                TypeId::V128_I16 => Some(("8h", "h", TypeId::I16, "vreg_low16")),
                TypeId::V128_I32 => Some(("4s", "s", TypeId::I32, "vreg")),
                _ => None,
            }
        {
            let indexed =
                match_aarch64_lane_src_from_wz_val(bx, rhs, shape, elem_ty)
                    .map(|(src, idx)| (lhs, src, idx))
                    .or_else(|| {
                        match_aarch64_lane_src_from_wz_val(bx, lhs, shape, elem_ty)
                            .map(|(src, idx)| (rhs, src, idx))
                    });
            if let Some((vec_in, lane_src, idx)) = indexed {
                let va = bx.ensure_scalar(vec_in, vty);
                let vb = materialize_matched_lane_src(bx, lane_src);
                let tmpl =
                    format!("mul {{0:v}}.{arr}, {{1:v}}.{arr}, {{2:v}}.{elem_suffix}[{idx}]");
                if let Some(res) =
                    emit_aarch64_vreg_indexed_binop(bx, tmpl, va, vb, vty, indexed_constraint)
                {
                    return bx.ssa(res, vty);
                }
            }
        }
        if bx.cx().target.arch == wz_target::Arch::AArch64
            && vty.vec_info().is_some_and(|(w, _, _)| w == VecWidth::V128)
            && !shape.elem_is_float
            && !shape.elem_is_ptr
            && matches!(op, Opcode::Shl | Opcode::LShr | Opcode::AShr)
            && let Some(elem_bits) = shape.elem_ir.int_bits()
            && let Some(shift) = eval_aarch64_shift_splat_u64(bx, rhs, shape)
        {
            let elem_bits_u64 = u64::from(elem_bits);
            if shift == 0 {
                return lhs;
            }
            if shift < elem_bits_u64 {
                let va = bx.ensure_scalar(lhs, vty);
                let v_sh = hoist_aarch64_const_vec_splat(bx, vty, shape.elem_ir, shift);
                let out_v = bx.emit_inst(op, vty, &[va.raw(), v_sh.raw()], 0, InstFlags::NONE);
                return bx.ssa(out_v, vty);
            }
            if matches!(op, Opcode::LShr | Opcode::AShr)
                && shift == elem_bits_u64
                && let Some((_, arr)) = neon_int_vec_arr(shape)
            {
                let mnem = if op == Opcode::AShr { "sshr" } else { "ushr" };
                let va = bx.ensure_scalar(lhs, vty);
                let tmpl = format!("{mnem} {{0:v}}.{arr}, {{1:v}}.{arr}, #{shift}");
                if let Some(res) = emit_aarch64_vreg_unop(bx, tmpl, va, vty) {
                    return bx.ssa(res, vty);
                }
            }
        }
        let a = bx.ensure_scalar(lhs, vty);
        let b = bx.ensure_scalar(rhs, vty);
        let v = bx.emit_inst(op, vty, &[a.raw(), b.raw()], 0, InstFlags::NONE);
        return bx.ssa(v, vty);
    }

    if bx.cx().target.arch == wz_target::Arch::AArch64
        && !shape.elem_is_float
        && !shape.elem_is_ptr
        && shape.total_bytes() == 8
        && let Some((arr, elem_bits, vty_128)) = aarch64_vec64_shape_info(shape)
    {
        if name == "simd_shr" {
            if let Some(shift) = eval_aarch64_shift_splat_u64(bx, rhs, shape) {
                if shift == 0 {
                    return lhs;
                }
                if (1..=elem_bits).contains(&shift) {
                    let va = pack_aarch64_vec64_to_v128(bx, lhs, shape, vty_128);
                    let mnem = if shape.elem_signed { "sshr" } else { "ushr" };
                    let asm_data = AsmData {
                        template: format!("{mnem} {{0:v}}.{arr}, {{1:v}}.{arr}, #{shift}"),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "vreg".to_owned(),
                                ty: vty_128,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: va,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: AsmOptions {
                            pure_asm: true,
                            nomem: true,
                            nostack: true,
                            preserves_flags: true,
                            ..AsmOptions::default()
                        },
                    };
                    if let Some(res) = bx.emit_inline_asm(vty_128, asm_data) {
                        return wrap_v128_low64(bx, res, shape.wz_ty);
                    }
                }
            } else {
                return emit_aarch64_vec64_binop_v128(bx, op, lhs, rhs, shape, vty_128);
            }
        }
        if name == "simd_shl" {
            if let Some(shift) = eval_aarch64_shift_splat_u64(bx, rhs, shape) {
                if shift == 0 {
                    return lhs;
                }
                if shift < elem_bits {
                    return emit_aarch64_vec64_const_shl_v128(bx, lhs, shift, shape, vty_128);
                }
            } else {
                return emit_aarch64_vec64_binop_v128(bx, op, lhs, rhs, shape, vty_128);
            }
        }
        if name == "simd_add" {
            if let Some(res) =
                try_emit_aarch64_softvec_mla_mls(bx, lhs, rhs, shape, arr, elem_bits as u32, false)
            {
                return res;
            }
            if let Some(res) =
                try_emit_aarch64_softvec_mla_mls(bx, rhs, lhs, shape, arr, elem_bits as u32, false)
            {
                return res;
            }
            return emit_aarch64_vec64_binop_v128(bx, Opcode::Add, lhs, rhs, shape, vty_128);
        }
        if name == "simd_sub" {
            if let Some(res) =
                try_emit_aarch64_softvec_mla_mls(bx, lhs, rhs, shape, arr, elem_bits as u32, true)
            {
                return res;
            }
            return emit_aarch64_vec64_binop_v128(bx, Opcode::Sub, lhs, rhs, shape, vty_128);
        }
        if name == "simd_mul" {
            if arr == "2s" || arr == "4h" {
                let (elem_ty, elem_suffix, indexed_constraint) = if arr == "4h" {
                    (TypeId::I16, "h", "vreg_low16")
                } else {
                    (TypeId::I32, "s", "vreg")
                };
                let indexed = match_aarch64_lane_src_from_wz_val(bx, rhs, shape, elem_ty)
                    .map(|(src, idx)| (lhs, src, idx))
                    .or_else(|| {
                        match_aarch64_lane_src_from_wz_val(bx, lhs, shape, elem_ty)
                            .map(|(src, idx)| (rhs, src, idx))
                    });
                if let Some((vec_in, lane_src, idx)) = indexed {
                    let va = pack_aarch64_vec64_to_v128(bx, vec_in, shape, vty_128);
                    let vb = materialize_matched_lane_src(bx, lane_src);
                    let tmpl =
                        format!("mul {{0:v}}.{arr}, {{1:v}}.{arr}, {{2:v}}.{elem_suffix}[{idx}]");
                    if let Some(res) = emit_aarch64_vreg_indexed_binop(
                        bx,
                        tmpl,
                        va,
                        vb,
                        vty_128,
                        indexed_constraint,
                    ) {
                        return wrap_v128_low64(bx, res, shape.wz_ty);
                    }
                }
            }
            return emit_aarch64_vec64_binop_v128(bx, Opcode::Mul, lhs, rhs, shape, vty_128);
        }
        if matches!(op, Opcode::And | Opcode::Or | Opcode::Xor)
            && (is_v128_extracted_i64(bx, lhs) || is_v128_extracted_i64(bx, rhs))
        {
            return emit_aarch64_vec64_binop_v128(bx, op, lhs, rhs, shape, vty_128);
        }
    }

    let la = unpack_lanes(bx, lhs, shape);
    let lb = unpack_lanes(bx, rhs, shape);
    let lanes: Vec<ValueId> = la
        .into_iter()
        .zip(lb)
        .map(|(a, b)| bx.emit_inst(op, shape.elem_ir, &[a.raw(), b.raw()], 0, InstFlags::NONE))
        .collect();
    pack_lanes(bx, &lanes, shape)
}

fn lower_simd_saturating<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    is_add: bool,
    lhs: WzValue,
    rhs: WzValue,
    shape: SimdShape<'tcx>,
) -> WzValue {
    if let Some(vty) = shape.native_vec_ty()
        && vty.is_int_vec()
    {
        let op = match (is_add, shape.elem_signed) {
            (true, true) => Opcode::VecAddSatS,
            (true, false) => Opcode::VecAddSatU,
            (false, true) => Opcode::VecSubSatS,
            (false, false) => Opcode::VecSubSatU,
        };
        let a = bx.ensure_scalar(lhs, vty);
        let b = bx.ensure_scalar(rhs, vty);
        let v = bx.emit_inst(op, vty, &[a.raw(), b.raw()], 0, InstFlags::NONE);
        return bx.ssa(v, vty);
    }

    let la = unpack_lanes(bx, lhs, shape);
    let lb = unpack_lanes(bx, rhs, shape);
    let out: Vec<ValueId> = la
        .into_iter()
        .zip(lb)
        .map(|(a, b)| emit_scalar_saturating(bx, is_add, shape.elem_signed, shape.elem_ir, a, b))
        .collect();
    pack_lanes(bx, &out, shape)
}

/// Emit scalar saturating add or sub for integer type `ty`.
pub fn emit_scalar_saturating<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    is_add: bool,
    signed: bool,
    ty: TypeId,
    a: ValueId,
    b: ValueId,
) -> ValueId {
    let pair_ty = TypeId::pair(ty, TypeId::I1).unwrap_or(TypeId::I64);
    let op = if is_add {
        Opcode::AddOverflow
    } else {
        Opcode::SubOverflow
    };
    let flags = if signed {
        InstFlags::SIGNED
    } else {
        InstFlags::NONE
    };
    let ov = bx.emit_inst(op, pair_ty, &[a.raw(), b.raw()], 0, flags);
    let val = bx.emit_inst(Opcode::ExtractResult, ty, &[ov.raw()], 0, InstFlags::NONE);
    let flag = bx.emit_inst(
        Opcode::ExtractResult,
        TypeId::I1,
        &[ov.raw()],
        1,
        InstFlags::NONE,
    );
    let bits = ty.int_bits().unwrap_or(64);
    let clamped = if !signed {
        if is_add {
            if bits == 128 {
                bx.hoist_const_i128(u128::MAX)
            } else {
                let mask = if bits == 64 {
                    u64::MAX
                } else {
                    (1u64 << bits) - 1
                };
                bx.hoist_const_int(ty, mask)
            }
        } else {
            bx.hoist_const_int(ty, 0)
        }
    } else {
        let zero = bx.hoist_const_int(ty, 0);
        let res_neg = bx.emit_inst(
            Opcode::ICmp,
            TypeId::I1,
            &[val.raw(), zero.raw()],
            ICmpPred::Slt as u16,
            InstFlags::NONE,
        );
        let (min_v, max_v) = if bits == 128 {
            (
                bx.hoist_const_i128(1u128 << 127),
                bx.hoist_const_i128((1u128 << 127) - 1),
            )
        } else {
            let min_u = 1u64 << (bits - 1);
            let max_u = min_u - 1;
            (bx.hoist_const_int(ty, min_u), bx.hoist_const_int(ty, max_u))
        };
        bx.emit_inst(
            Opcode::Select,
            ty,
            &[res_neg.raw(), max_v.raw(), min_v.raw()],
            0,
            InstFlags::NONE,
        )
    };
    bx.emit_inst(
        Opcode::Select,
        ty,
        &[flag.raw(), clamped.raw(), val.raw()],
        0,
        InstFlags::NONE,
    )
}

fn lower_simd_cmp<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    name: &str,
    lhs: WzValue,
    rhs: WzValue,
    in_shape: SimdShape<'tcx>,
    out_shape: SimdShape<'tcx>,
) -> WzValue {
    if let (Some(in_vty), Some(out_vty)) = (in_shape.native_vec_ty(), out_shape.native_vec_ty())
        && in_vty.vec_mask_type() == Some(out_vty)
    {
        let a = bx.ensure_scalar(lhs, in_vty);
        let b = bx.ensure_scalar(rhs, in_vty);
        let v = if in_shape.elem_is_float {
            let pred = match name {
                "simd_eq" => FCmpPred::Oeq,
                "simd_ne" => FCmpPred::Une,
                "simd_lt" => FCmpPred::Olt,
                "simd_le" => FCmpPred::Ole,
                "simd_gt" => FCmpPred::Ogt,
                "simd_ge" => FCmpPred::Oge,
                _ => unreachable!(),
            };
            bx.emit_inst(
                Opcode::FCmp,
                out_vty,
                &[a.raw(), b.raw()],
                pred as u16,
                InstFlags::NONE,
            )
        } else {
            let pred = match (name, in_shape.elem_signed) {
                ("simd_eq", _) => ICmpPred::Eq,
                ("simd_ne", _) => ICmpPred::Ne,
                ("simd_lt", true) => ICmpPred::Slt,
                ("simd_lt", false) => ICmpPred::Ult,
                ("simd_le", true) => ICmpPred::Sle,
                ("simd_le", false) => ICmpPred::Ule,
                ("simd_gt", true) => ICmpPred::Sgt,
                ("simd_gt", false) => ICmpPred::Ugt,
                ("simd_ge", true) => ICmpPred::Sge,
                ("simd_ge", false) => ICmpPred::Uge,
                _ => unreachable!(),
            };
            bx.emit_inst(
                Opcode::ICmp,
                out_vty,
                &[a.raw(), b.raw()],
                pred as u16,
                InstFlags::NONE,
            )
        };
        return bx.ssa(v, out_vty);
    }

    let la = unpack_lanes(bx, lhs, in_shape);
    let lb = unpack_lanes(bx, rhs, in_shape);
    let mut out = Vec::with_capacity(la.len());
    for (a, b) in la.into_iter().zip(lb) {
        let cond = if in_shape.elem_is_float {
            let pred = match name {
                "simd_eq" => FCmpPred::Oeq,
                "simd_ne" => FCmpPred::Une,
                "simd_lt" => FCmpPred::Olt,
                "simd_le" => FCmpPred::Ole,
                "simd_gt" => FCmpPred::Ogt,
                "simd_ge" => FCmpPred::Oge,
                _ => unreachable!(),
            };
            bx.emit_inst(
                Opcode::FCmp,
                TypeId::I1,
                &[a.raw(), b.raw()],
                pred as u16,
                InstFlags::NONE,
            )
        } else {
            let pred = match (name, in_shape.elem_signed) {
                ("simd_eq", _) => ICmpPred::Eq,
                ("simd_ne", _) => ICmpPred::Ne,
                ("simd_lt", true) => ICmpPred::Slt,
                ("simd_lt", false) => ICmpPred::Ult,
                ("simd_le", true) => ICmpPred::Sle,
                ("simd_le", false) => ICmpPred::Ule,
                ("simd_gt", true) => ICmpPred::Sgt,
                ("simd_gt", false) => ICmpPred::Ugt,
                ("simd_ge", true) => ICmpPred::Sge,
                ("simd_ge", false) => ICmpPred::Uge,
                _ => unreachable!(),
            };
            bx.emit_inst(
                Opcode::ICmp,
                TypeId::I1,
                &[a.raw(), b.raw()],
                pred as u16,
                InstFlags::NONE,
            )
        };
        out.push(bool_to_mask_lane(bx, cond, out_shape.elem_ir));
    }
    pack_lanes(bx, &out, out_shape)
}

fn lower_simd_unary<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    name: &str,
    val: WzValue,
    shape: SimdShape<'tcx>,
) -> WzValue {
    let op = match (name, shape.elem_is_float) {
        ("simd_neg", true) => Some(Opcode::FNeg),
        ("simd_neg", false) => Some(Opcode::Neg),
        ("simd_fabs", true) => Some(Opcode::FAbs),
        ("simd_fsqrt", true) => Some(Opcode::FSqrt),
        ("simd_ceil", true) => Some(Opcode::FCeil),
        ("simd_floor", true) => Some(Opcode::FFloor),
        ("simd_trunc", true) => Some(Opcode::FTrunc),
        ("simd_round", true) | ("simd_round_ties_even", true) => Some(Opcode::FRound),
        ("simd_ctlz", false) => Some(Opcode::Clz),
        ("simd_cttz", false) => Some(Opcode::Ctz),
        ("simd_ctpop", false) => Some(Opcode::Popcnt),
        ("simd_bswap", false) => Some(Opcode::Bswap),
        ("simd_bitreverse", false) => Some(Opcode::BitRev),
        _ => None,
    };

    if name == "simd_bswap" && shape.elem_ir == TypeId::I8 {
        return val;
    }

    if let (Some(vty), Some(opcode)) = (shape.native_vec_ty(), op)
        && !matches!(
            opcode,
            Opcode::Bswap | Opcode::BitRev | Opcode::Clz | Opcode::Ctz
        )
    {
        let a = bx.ensure_scalar(val, vty);
        let actual_op = if opcode == Opcode::Popcnt {
            Opcode::VecPopcnt
        } else {
            opcode
        };
        let v = bx.emit_inst(actual_op, vty, &[a.raw()], 0, InstFlags::NONE);
        return bx.ssa(v, vty);
    }

    let lanes = unpack_lanes(bx, val, shape);
    let out: Vec<ValueId> = lanes
        .into_iter()
        .map(|a| {
            if let Some(opcode) = op {
                bx.emit_inst(opcode, shape.elem_ir, &[a.raw()], 0, InstFlags::NONE)
            } else {
                a
            }
        })
        .collect();
    pack_lanes(bx, &out, shape)
}

fn lower_simd_shuffle<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    a: WzValue,
    b: WzValue,
    in_shape: SimdShape<'tcx>,
    out_shape: SimdShape<'tcx>,
    indices: &[u32],
) -> WzValue {
    if bx.cx().target.arch == wz_target::Arch::AArch64
        && !in_shape.elem_is_ptr
        && in_shape.elem_ir.is_int()
        && out_shape.elem_ir == in_shape.elem_ir
        && indices.len() >= 2
        && let Some(&first) = indices.first()
        && indices[1..].iter().all(|&idx| idx == first)
        && first < in_shape.lanes * 2
        && let Some((elem_suffix, in_vty_128)) = match in_shape.elem_ir {
            TypeId::I8 => Some(("b", TypeId::V128_I8)),
            TypeId::I16 => Some(("h", TypeId::V128_I16)),
            TypeId::I32 => Some(("s", TypeId::V128_I32)),
            TypeId::I64 => Some(("d", TypeId::V128_I64)),
            _ => None,
        }
        && let Some((out_vty, out_arr, out_is_vec64)) = match out_shape.native_vec_ty() {
            Some(TypeId::V128_I8) => Some((TypeId::V128_I8, "16b", false)),
            Some(TypeId::V128_I16) => Some((TypeId::V128_I16, "8h", false)),
            Some(TypeId::V128_I32) => Some((TypeId::V128_I32, "4s", false)),
            Some(TypeId::V128_I64) => Some((TypeId::V128_I64, "2d", false)),
            Some(_) => None,
            None if out_shape.total_bytes() == 8 => {
                aarch64_vec64_shape_info(out_shape).map(|(arr, _, vty_128)| (vty_128, arr, true))
            }
            None => None,
        }
    {
        let (src_val, lane_idx) = if first < in_shape.lanes {
            (a, first)
        } else {
            (b, first - in_shape.lanes)
        };
        let in_v = match in_shape.native_vec_ty() {
            Some(vty) if vty.vec_info().is_some_and(|(w, _, _)| w == VecWidth::V128) => {
                Some(bx.ensure_scalar(src_val, vty))
            }
            None if in_shape.total_bytes() == 8 => {
                Some(pack_aarch64_vec64_to_v128(bx, src_val, in_shape, in_vty_128))
            }
            _ => None,
        };
        if let Some(va) = in_v {
            let tmpl = format!("dup {{0:v}}.{out_arr}, {{1:v}}.{elem_suffix}[{lane_idx}]");
            if let Some(res) = emit_aarch64_vreg_unop(bx, tmpl, va, out_vty) {
                return if out_is_vec64 {
                    wrap_v128_low64(bx, res, out_shape.wz_ty)
                } else {
                    bx.ssa(res, out_vty)
                };
            }
        }
    }

    if let (Some(in_vty), Some(out_vty)) = (in_shape.native_vec_ty(), out_shape.native_vec_ty())
        && in_vty == out_vty
        && indices.len() <= 64
    {
        let limit = in_shape.lanes * 2;
        let bytes: Vec<u8> = indices
            .iter()
            .map(|&idx| (idx.min(limit.saturating_sub(1))) as u8)
            .collect();
        let mask = ShuffleMask::from_slice(&bytes).expect("shuffle mask <= 64 lanes");
        let va = bx.ensure_scalar(a, in_vty);
        let vb = bx.ensure_scalar(b, in_vty);
        let res = bx.emit_vec_shuffle(in_vty, va, vb, mask);
        return bx.ssa(res, out_vty);
    }

    let la = unpack_lanes(bx, a, in_shape);
    let lb = unpack_lanes(bx, b, in_shape);
    let n = in_shape.lanes as usize;
    let out: Vec<ValueId> = indices
        .iter()
        .map(|&idx| {
            let idx = idx as usize;
            if idx < n {
                la[idx]
            } else if idx - n < n {
                lb[idx - n]
            } else {
                la[0]
            }
        })
        .collect();
    pack_lanes(bx, &out, out_shape)
}

fn lower_simd_select<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    mask_val: WzValue,
    yes_val: WzValue,
    no_val: WzValue,
    mask_shape: SimdShape<'tcx>,
    val_shape: SimdShape<'tcx>,
) -> WzValue {
    if let (Some(m_vty), Some(v_vty)) = (mask_shape.native_vec_ty(), val_shape.native_vec_ty())
        && v_vty.vec_mask_type() == Some(m_vty)
    {
        let vm = bx.ensure_scalar(mask_val, m_vty);
        let vy = bx.ensure_scalar(yes_val, v_vty);
        let vn = bx.ensure_scalar(no_val, v_vty);
        let v = bx.emit_inst(
            Opcode::VecSelect,
            v_vty,
            &[vm.raw(), vy.raw(), vn.raw()],
            0,
            InstFlags::NONE,
        );
        return bx.ssa(v, v_vty);
    }

    let lm = unpack_lanes(bx, mask_val, mask_shape);
    let ly = unpack_lanes(bx, yes_val, val_shape);
    let ln = unpack_lanes(bx, no_val, val_shape);
    let out: Vec<ValueId> = lm
        .into_iter()
        .zip(ly)
        .zip(ln)
        .map(|((m, y), n)| {
            let cond = mask_lane_is_true(bx, m, mask_shape.elem_ir);
            bx.emit_inst(
                Opcode::Select,
                val_shape.elem_ir,
                &[cond.raw(), y.raw(), n.raw()],
                0,
                InstFlags::NONE,
            )
        })
        .collect();
    pack_lanes(bx, &out, val_shape)
}

fn lower_simd_bitmask<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    mask_val: WzValue,
    in_shape: SimdShape<'tcx>,
    result_layout: TyAndLayout<'tcx>,
    result_place: Option<PlaceValue<WzValue>>,
) -> IntrinsicResult<'tcx, WzValue> {
    if result_layout.is_zst() {
        return IntrinsicResult::Operand(OperandValue::ZeroSized);
    }

    let is_scalar = matches!(result_layout.backend_repr, BackendRepr::Scalar(_));

    // Compute bitmask into an I64 accumulator (or directly into the target scalar int).
    let acc: ValueId = if let Some(vty) = in_shape.native_vec_ty() {
        let vm = bx.ensure_scalar(mask_val, vty);
        let mm_ty = if in_shape.lanes <= 16 {
            TypeId::I16
        } else if in_shape.lanes <= 32 {
            TypeId::I32
        } else {
            TypeId::I64
        };
        let mm = bx.emit_inst(Opcode::VecMovemask, mm_ty, &[vm.raw()], 0, InstFlags::NONE);
        if is_scalar
            && let WzType::Ir(res_ir) = bx.cx().immediate_backend_type(result_layout)
            && res_ir.is_int()
        {
            let coerced = bx.coerce_int_width(mm, mm_ty, res_ir, false);
            return IntrinsicResult::Operand(OperandValue::Immediate(bx.ssa(coerced, res_ir)));
        }
        bx.coerce_int_width(mm, mm_ty, TypeId::I64, false)
    } else {
        let lanes = unpack_lanes(bx, mask_val, in_shape);
        let mut acc = bx.hoist_const_int(TypeId::I64, 0);
        for (i, lane) in lanes.iter().enumerate() {
            let cond = mask_lane_is_true(bx, *lane, in_shape.elem_ir);
            let bit = bx.emit_inst(Opcode::ZExt, TypeId::I64, &[cond.raw()], 0, InstFlags::NONE);
            let shifted = if i == 0 {
                bit
            } else {
                let sh = bx.hoist_const_int(TypeId::I64, i as u64);
                bx.emit_inst(
                    Opcode::Shl,
                    TypeId::I64,
                    &[bit.raw(), sh.raw()],
                    0,
                    InstFlags::NONE,
                )
            };
            acc = bx.emit_inst(
                Opcode::Or,
                TypeId::I64,
                &[acc.raw(), shifted.raw()],
                0,
                InstFlags::NONE,
            );
        }
        acc
    };

    if is_scalar
        && let WzType::Ir(res_ir) = bx.cx().immediate_backend_type(result_layout)
        && res_ir.is_int()
    {
        let v = bx.coerce_int_width(acc, TypeId::I64, res_ir, false);
        return IntrinsicResult::Operand(OperandValue::Immediate(bx.ssa(v, res_ir)));
    }

    // Memory-backed bitmask result (e.g. `[u8; N]`): write bytes directly into `result_place`
    // (or a fresh `result_layout.size`-byte stack slot) without passing the slot pointer back
    // through `finish_simd_result`.
    let (dst_val, wrote_into_place) = match result_place {
        Some(pv) => (pv.llval, true),
        None => (bx.alloca(result_layout.size, result_layout.align), false),
    };
    let dst_ptr = bx.ensure_scalar(dst_val, TypeId::PTR);
    let result_bytes = result_layout.size.bytes();
    for b in 0..result_bytes {
        let byte = if b < 8 {
            let shifted = if b == 0 {
                acc
            } else {
                let sh = bx.hoist_const_int(TypeId::I64, b * 8);
                bx.emit_inst(
                    Opcode::LShr,
                    TypeId::I64,
                    &[acc.raw(), sh.raw()],
                    0,
                    InstFlags::NONE,
                )
            };
            bx.emit_inst(
                Opcode::Trunc,
                TypeId::I8,
                &[shifted.raw()],
                0,
                InstFlags::NONE,
            )
        } else {
            bx.hoist_const_int(TypeId::I8, 0)
        };
        let dst = if b == 0 {
            dst_ptr
        } else {
            let off = bx.hoist_const_int(TypeId::I64, b);
            bx.emit_inst(
                Opcode::PtrOffset,
                TypeId::PTR,
                &[dst_ptr.raw(), off.raw()],
                0,
                InstFlags::NONE,
            )
        };
        bx.emit_void_inst(
            Opcode::Store,
            &[dst.raw(), byte.raw(), 1],
            0,
            InstFlags::NONE,
        );
    }

    if wrote_into_place {
        IntrinsicResult::WroteIntoPlace
    } else {
        IntrinsicResult::Operand(OperandValue::Ref(PlaceValue::new_sized(
            dst_val,
            result_layout.align,
        )))
    }
}

fn lower_simd_reduce<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    name: &str,
    vec_val: WzValue,
    init: Option<WzValue>,
    shape: SimdShape<'tcx>,
    result_layout: TyAndLayout<'tcx>,
) -> WzValue {
    let res_ir = match bx.cx().immediate_backend_type(result_layout) {
        WzType::Ir(t) => t,
        _ => shape.elem_ir,
    };

    if let Some(vty) = shape.native_vec_ty()
        && init.is_none()
        && res_ir == shape.elem_ir
    {
        let native_op = match (name, shape.elem_is_float, shape.elem_signed) {
            ("simd_reduce_add_unordered", _, _) => Some(Opcode::VecReduceAdd),
            ("simd_reduce_add_ordered", false, _) => Some(Opcode::VecReduceAdd),
            ("simd_reduce_and", false, _) => Some(Opcode::VecReduceAnd),
            ("simd_reduce_or", false, _) => Some(Opcode::VecReduceOr),
            ("simd_reduce_xor", false, _) => Some(Opcode::VecReduceXor),
            ("simd_reduce_min", true, _) | ("simd_reduce_min", false, true) => {
                Some(Opcode::VecReduceMin)
            }
            ("simd_reduce_min", false, false) => Some(Opcode::VecReduceUMin),
            ("simd_reduce_max", true, _) | ("simd_reduce_max", false, true) => {
                Some(Opcode::VecReduceMax)
            }
            ("simd_reduce_max", false, false) => Some(Opcode::VecReduceUMax),
            _ => None,
        };
        if let Some(op) = native_op {
            let vv = bx.ensure_scalar(vec_val, vty);
            let reduced = bx.emit_inst(op, shape.elem_ir, &[vv.raw()], 0, InstFlags::NONE);
            return bx.ssa(reduced, shape.elem_ir);
        }
    }

    let lanes = unpack_lanes(bx, vec_val, shape);
    match name {
        "simd_reduce_all" => {
            let mut acc = mask_lane_is_true(bx, lanes[0], shape.elem_ir);
            for &l in &lanes[1..] {
                let b = mask_lane_is_true(bx, l, shape.elem_ir);
                acc = bx.emit_inst(
                    Opcode::And,
                    TypeId::I1,
                    &[acc.raw(), b.raw()],
                    0,
                    InstFlags::NONE,
                );
            }
            let c = bx.coerce_ir_value(acc, res_ir);
            return bx.ssa(c, res_ir);
        }
        "simd_reduce_any" => {
            let mut acc = mask_lane_is_true(bx, lanes[0], shape.elem_ir);
            for &l in &lanes[1..] {
                let b = mask_lane_is_true(bx, l, shape.elem_ir);
                acc = bx.emit_inst(
                    Opcode::Or,
                    TypeId::I1,
                    &[acc.raw(), b.raw()],
                    0,
                    InstFlags::NONE,
                );
            }
            let c = bx.coerce_ir_value(acc, res_ir);
            return bx.ssa(c, res_ir);
        }
        _ => {}
    }

    let (mut acc, start_idx) = if let Some(init_v) = init {
        (bx.ensure_scalar(init_v, shape.elem_ir), 0)
    } else {
        (lanes[0], 1)
    };

    for &lane in &lanes[start_idx..] {
        acc = match name {
            "simd_reduce_add_ordered" | "simd_reduce_add_unordered" => {
                let op = if shape.elem_is_float {
                    Opcode::FAdd
                } else {
                    Opcode::Add
                };
                bx.emit_inst(
                    op,
                    shape.elem_ir,
                    &[acc.raw(), lane.raw()],
                    0,
                    InstFlags::NONE,
                )
            }
            "simd_reduce_mul_ordered" | "simd_reduce_mul_unordered" => {
                let op = if shape.elem_is_float {
                    Opcode::FMul
                } else {
                    Opcode::Mul
                };
                bx.emit_inst(
                    op,
                    shape.elem_ir,
                    &[acc.raw(), lane.raw()],
                    0,
                    InstFlags::NONE,
                )
            }
            "simd_reduce_and" => bx.emit_inst(
                Opcode::And,
                shape.elem_ir,
                &[acc.raw(), lane.raw()],
                0,
                InstFlags::NONE,
            ),
            "simd_reduce_or" => bx.emit_inst(
                Opcode::Or,
                shape.elem_ir,
                &[acc.raw(), lane.raw()],
                0,
                InstFlags::NONE,
            ),
            "simd_reduce_xor" => bx.emit_inst(
                Opcode::Xor,
                shape.elem_ir,
                &[acc.raw(), lane.raw()],
                0,
                InstFlags::NONE,
            ),
            "simd_reduce_min" => {
                if shape.elem_is_float {
                    bx.emit_inst(
                        Opcode::FMin,
                        shape.elem_ir,
                        &[acc.raw(), lane.raw()],
                        0,
                        InstFlags::NONE,
                    )
                } else {
                    let pred = if shape.elem_signed {
                        ICmpPred::Slt
                    } else {
                        ICmpPred::Ult
                    };
                    let c = bx.emit_inst(
                        Opcode::ICmp,
                        TypeId::I1,
                        &[acc.raw(), lane.raw()],
                        pred as u16,
                        InstFlags::NONE,
                    );
                    bx.emit_inst(
                        Opcode::Select,
                        shape.elem_ir,
                        &[c.raw(), acc.raw(), lane.raw()],
                        0,
                        InstFlags::NONE,
                    )
                }
            }
            "simd_reduce_max" => {
                if shape.elem_is_float {
                    bx.emit_inst(
                        Opcode::FMax,
                        shape.elem_ir,
                        &[acc.raw(), lane.raw()],
                        0,
                        InstFlags::NONE,
                    )
                } else {
                    let pred = if shape.elem_signed {
                        ICmpPred::Sgt
                    } else {
                        ICmpPred::Ugt
                    };
                    let c = bx.emit_inst(
                        Opcode::ICmp,
                        TypeId::I1,
                        &[acc.raw(), lane.raw()],
                        pred as u16,
                        InstFlags::NONE,
                    );
                    bx.emit_inst(
                        Opcode::Select,
                        shape.elem_ir,
                        &[c.raw(), acc.raw(), lane.raw()],
                        0,
                        InstFlags::NONE,
                    )
                }
            }
            _ => unreachable!(),
        };
    }

    let c = bx.coerce_ir_value(acc, res_ir);
    bx.ssa(c, res_ir)
}

fn ir_bin(bx: &mut WzBuilder<'_, '_>, op: Opcode, a: ValueId, b: ValueId) -> ValueId {
    bx.emit_inst(op, TypeId::I32, &[a.raw(), b.raw()], 0, InstFlags::NONE)
}

fn ir_cmp(bx: &mut WzBuilder<'_, '_>, pred: ICmpPred, a: ValueId, b: ValueId) -> ValueId {
    bx.emit_inst(Opcode::ICmp, TypeId::I1, &[a.raw(), b.raw()], pred as u16, InstFlags::NONE)
}

fn ir_sel(bx: &mut WzBuilder<'_, '_>, cond: ValueId, t: ValueId, f: ValueId) -> ValueId {
    bx.emit_inst(Opcode::Select, TypeId::I32, &[cond.raw(), t.raw(), f.raw()], 0, InstFlags::NONE)
}

fn emit_f16_round_inc(
    bx: &mut WzBuilder<'_, '_>,
    mode: u32,
    sign: ValueId,
    is_neg: ValueId,
    rem: ValueId,
    half: ValueId,
    lsb_base: ValueId,
    c0: ValueId,
    c1: ValueId,
) -> ValueId {
    match mode {
        0 => {
            let gt = ir_cmp(bx, ICmpPred::Ugt, rem, half);
            let eq = ir_cmp(bx, ICmpPred::Eq, rem, half);
            let lsb = ir_bin(bx, Opcode::And, lsb_base, c1);
            let odd = ir_cmp(bx, ICmpPred::Ne, lsb, c0);
            let tie = bx.emit_inst(Opcode::And, TypeId::I1, &[eq.raw(), odd.raw()], 0, InstFlags::NONE);
            let inc = bx.emit_inst(Opcode::Or, TypeId::I1, &[gt.raw(), tie.raw()], 0, InstFlags::NONE);
            bx.emit_inst(Opcode::ZExt, TypeId::I32, &[inc.raw()], 0, InstFlags::NONE)
        }
        1 => {
            let nz = ir_cmp(bx, ICmpPred::Ne, rem, c0);
            let inc = bx.emit_inst(Opcode::And, TypeId::I1, &[is_neg.raw(), nz.raw()], 0, InstFlags::NONE);
            bx.emit_inst(Opcode::ZExt, TypeId::I32, &[inc.raw()], 0, InstFlags::NONE)
        }
        2 => {
            let nz = ir_cmp(bx, ICmpPred::Ne, rem, c0);
            let is_pos = ir_cmp(bx, ICmpPred::Eq, sign, c0);
            let inc = bx.emit_inst(Opcode::And, TypeId::I1, &[is_pos.raw(), nz.raw()], 0, InstFlags::NONE);
            bx.emit_inst(Opcode::ZExt, TypeId::I32, &[inc.raw()], 0, InstFlags::NONE)
        }
        _ => c0,
    }
}

fn emit_f32_to_f16_bits<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    val_f32: ValueId,
    rounding: u32,
) -> ValueId {
    let mode = if (rounding & 4) != 0 { 0 } else { rounding & 3 };
    let bits = bx.emit_inst(Opcode::Bitcast, TypeId::I32, &[val_f32.raw()], 0, InstFlags::NONE);
    let [
        c0, c1, c10, c13, c14, c16, c23, c102, c112, c126, c142,
        c_abs_m, c_sign_m, c_mant_m, c_f32_inf, c_f32_frac, c_f32_imp,
        c_f16_inf, c_f16_max, c_f16_qnan, c_rem_m, c_half,
    ] = [
        0, 1, 10, 13, 14, 16, 23, 102, 112, 126, 142,
        0x7FFF_FFFF, 0x8000, 0x03FF, 0x7F80_0000, 0x007F_FFFF, 0x0080_0000,
        0x7C00, 0x7BFF, 0x7E00, 0x1FFF, 0x1000,
    ]
    .map(|v| bx.hoist_const_int(TypeId::I32, v));

    let s_sh = ir_bin(bx, Opcode::LShr, bits, c16);
    let sign = ir_bin(bx, Opcode::And, s_sh, c_sign_m);
    let abs = ir_bin(bx, Opcode::And, bits, c_abs_m);
    let exp = ir_bin(bx, Opcode::LShr, abs, c23);
    let is_neg = ir_cmp(bx, ICmpPred::Ne, sign, c0);

    let is_nan = ir_cmp(bx, ICmpPred::Ugt, abs, c_f32_inf);
    let m_sh = ir_bin(bx, Opcode::LShr, abs, c13);
    let nan_m = ir_bin(bx, Opcode::And, m_sh, c_mant_m);
    let nan_mag = ir_bin(bx, Opcode::Or, c_f16_qnan, nan_m);
    let spec_mag = ir_sel(bx, is_nan, nan_mag, c_f16_inf);
    let spec_res = ir_bin(bx, Opcode::Or, sign, spec_mag);

    let ovf_mag = match mode {
        0 => c_f16_inf,
        1 => ir_sel(bx, is_neg, c_f16_inf, c_f16_max),
        2 => ir_sel(bx, is_neg, c_f16_max, c_f16_inf),
        _ => c_f16_max,
    };
    let ovf_res = ir_bin(bx, Opcode::Or, sign, ovf_mag);

    let h_exp = ir_bin(bx, Opcode::Sub, exp, c112);
    let h_exp_pos = ir_bin(bx, Opcode::Shl, h_exp, c10);
    let h_mant = ir_bin(bx, Opcode::And, m_sh, c_mant_m);
    let rem_n = ir_bin(bx, Opcode::And, abs, c_rem_m);
    let inc_n = emit_f16_round_inc(bx, mode, sign, is_neg, rem_n, c_half, h_mant, c0, c1);
    let base_n = ir_bin(bx, Opcode::Or, h_exp_pos, h_mant);
    let mag_n = ir_bin(bx, Opcode::Add, base_n, inc_n);
    let norm_res = ir_bin(bx, Opcode::Or, sign, mag_n);

    let frac = ir_bin(bx, Opcode::And, abs, c_f32_frac);
    let full_m = ir_bin(bx, Opcode::Or, frac, c_f32_imp);
    let shift_raw = ir_bin(bx, Opcode::Sub, c126, exp);
    let is_ge102 = ir_cmp(bx, ICmpPred::Uge, exp, c102);
    let is_le112 = ir_cmp(bx, ICmpPred::Ule, exp, c112);
    let in_sub = bx.emit_inst(
        Opcode::And,
        TypeId::I1,
        &[is_ge102.raw(), is_le112.raw()],
        0,
        InstFlags::NONE,
    );
    let shift = ir_sel(bx, in_sub, shift_raw, c14);
    let sub_m = ir_bin(bx, Opcode::LShr, full_m, shift);
    let one_sh = ir_bin(bx, Opcode::Shl, c1, shift);
    let rem_mask = ir_bin(bx, Opcode::Sub, one_sh, c1);
    let rem_s = ir_bin(bx, Opcode::And, full_m, rem_mask);
    let sh_m1 = ir_bin(bx, Opcode::Sub, shift, c1);
    let half_s = ir_bin(bx, Opcode::Shl, c1, sh_m1);
    let inc_s = emit_f16_round_inc(bx, mode, sign, is_neg, rem_s, half_s, sub_m, c0, c1);
    let sub_mag = ir_bin(bx, Opcode::Add, sub_m, inc_s);
    let sub_nonzero = ir_bin(bx, Opcode::Or, sign, sub_mag);

    let is_abs_nz = ir_cmp(bx, ICmpPred::Ne, abs, c0);
    let uf_mag = match mode {
        1 => {
            let cond = bx.emit_inst(Opcode::And, TypeId::I1, &[is_neg.raw(), is_abs_nz.raw()], 0, InstFlags::NONE);
            ir_sel(bx, cond, c1, c0)
        }
        2 => {
            let is_pos = ir_cmp(bx, ICmpPred::Eq, sign, c0);
            let cond = bx.emit_inst(Opcode::And, TypeId::I1, &[is_pos.raw(), is_abs_nz.raw()], 0, InstFlags::NONE);
            ir_sel(bx, cond, c1, c0)
        }
        _ => c0,
    };
    let uf_res = ir_bin(bx, Opcode::Or, sign, uf_mag);
    let le112_res = ir_sel(bx, in_sub, sub_nonzero, uf_res);

    let is_special = ir_cmp(bx, ICmpPred::Uge, abs, c_f32_inf);
    let is_ovf = ir_cmp(bx, ICmpPred::Ugt, exp, c142);
    let fin = ir_sel(bx, is_le112, le112_res, norm_res);
    let fin_or_ovf = ir_sel(bx, is_ovf, ovf_res, fin);
    let out32 = ir_sel(bx, is_special, spec_res, fin_or_ovf);
    bx.coerce_int_width(out32, TypeId::I32, TypeId::I16, false)
}

fn eval_uniform_vec_splat_u64(
    f: &wz_ir::Function,
    val: ValueId,
    lane_bytes: usize,
    depth: u8,
) -> Option<u64> {
    if depth == 0 || !matches!(lane_bytes, 1 | 2 | 4 | 8) {
        return None;
    }
    let meta = f.value_meta(val)?;
    if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = f.insts.get(wz_ir::InstId::new(meta.def).index())?;
    let ops = f.inst_raw_operands(inst);
    match inst.op {
        Opcode::VecSplat => {
            if meta.ty.vec_info()?.1.bytes() as usize != lane_bytes {
                return None;
            }
            let s = eval_ssa_const_u128(f, ValueId::new(*ops.first()?), depth - 1)?;
            u64::try_from(s).ok()
        }
        Opcode::ConstZero => Some(0),
        Opcode::ConstVec => {
            let wz_ir::ConstData::Vec { bytes, len } = *f.aux_consts.get(inst.ops_start as usize)?
            else {
                return None;
            };
            let nbytes = usize::from(len);
            if !matches!(nbytes, 16 | 32 | 64) || nbytes % lane_bytes != 0 {
                return None;
            }
            let first = &bytes[..lane_bytes];
            if bytes[..nbytes].chunks_exact(lane_bytes).all(|ch| ch == first) {
                let mut tmp = [0u8; 8];
                tmp[..lane_bytes].copy_from_slice(first);
                Some(u64::from_le_bytes(tmp))
            } else {
                None
            }
        }
        Opcode::Bitcast => {
            eval_uniform_vec_splat_u64(f, ValueId::new(*ops.first()?), lane_bytes, depth - 1)
        }
        _ => None,
    }
}

fn eval_low64_uniform_vec_splat_u64(
    f: &wz_ir::Function,
    val: ValueId,
    lane_bytes: usize,
    depth: u8,
) -> Option<u64> {
    if let Some(v) = eval_uniform_vec_splat_u64(f, val, lane_bytes, depth) {
        return Some(v);
    }
    if depth == 0 || !matches!(lane_bytes, 1 | 2 | 4 | 8) {
        return None;
    }
    let meta = f.value_meta(val)?;
    if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = f.insts.get(wz_ir::InstId::new(meta.def).index())?;
    let ops = f.inst_raw_operands(inst);
    match inst.op {
        Opcode::Bitcast => {
            eval_low64_uniform_vec_splat_u64(f, ValueId::new(*ops.first()?), lane_bytes, depth - 1)
        }
        Opcode::ConstVec => {
            let wz_ir::ConstData::Vec { bytes, len } = *f.aux_consts.get(inst.ops_start as usize)?
            else {
                return None;
            };
            if usize::from(len) < 8 || 8 % lane_bytes != 0 {
                return None;
            }
            let first = &bytes[..lane_bytes];
            if bytes[..8].chunks_exact(lane_bytes).all(|ch| ch == first) {
                let mut tmp = [0u8; 8];
                tmp[..lane_bytes].copy_from_slice(first);
                Some(u64::from_le_bytes(tmp))
            } else {
                None
            }
        }
        Opcode::VecInsertLane if inst.aux == 0 => {
            let (&base_raw, &scalar_raw) = (ops.first()?, ops.get(1)?);
            let base = ValueId::new(base_raw);
            if f.value_type(base) != Some(TypeId::V128_I64) {
                return None;
            }
            let packed = u64::try_from(eval_ssa_const_u128(
                f,
                ValueId::new(scalar_raw),
                depth - 1,
            )?)
            .ok()?;
            let lo64 = packed.to_le_bytes();
            let first = &lo64[..lane_bytes];
            if lo64.chunks_exact(lane_bytes).all(|ch| ch == first) {
                let mut tmp = [0u8; 8];
                tmp[..lane_bytes].copy_from_slice(first);
                Some(u64::from_le_bytes(tmp))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Maps a negative ARMv8 NEON `ushl`/`sshl` shift amount (read as signed low byte)
/// into the positive `ushr`/`sshr` immediate `1..=elem_bits`.
fn eval_aarch64_neg_shift_imm(raw_shift: u64, elem_bits: u32) -> Option<u64> {
    let shift_i8 = raw_shift as u8 as i8;
    let max_shift = i16::try_from(elem_bits).ok()?;
    if max_shift > 0 && (-max_shift..=-1).contains(&i16::from(shift_i8)) {
        Some((-i16::from(shift_i8)) as u64)
    } else {
        None
    }
}

/// Maps a positive ARMv8 NEON `ushl`/`sshl` shift amount (read as signed low byte)
/// into the immediate left-shift amount `1..elem_bits`.
fn eval_aarch64_pos_shift_imm(raw_shift: u64, elem_bits: u32) -> Option<u64> {
    let shift_i8 = raw_shift as u8 as i8;
    if shift_i8 > 0 && u32::from(shift_i8 as u8) < elem_bits {
        Some(u64::from(shift_i8 as u8))
    } else {
        None
    }
}

fn eval_aarch64_shift_splat_u64<'tcx>(
    bx: &WzBuilder<'_, 'tcx>,
    val: WzValue,
    shape: SimdShape<'tcx>,
) -> Option<u64> {
    if shape.native_vec_ty().is_some() {
        match val {
            WzValue::Const(cid) => {
                let st = bx.cx().state.borrow();
                match st.consts.get(cid.0 as usize)? {
                    ConstDef::Zero(_) => Some(0),
                    ConstDef::Vec { payload, .. } => {
                        let (bytes, len) = payload.as_ref();
                        let nbytes = usize::from(*len);
                        let lane_bytes = shape.elem_bytes() as usize;
                        if !matches!(nbytes, 16 | 32 | 64)
                            || !matches!(lane_bytes, 1 | 2 | 4 | 8)
                            || nbytes % lane_bytes != 0
                        {
                            return None;
                        }
                        let first = &bytes[..lane_bytes];
                        if bytes[..nbytes].chunks_exact(lane_bytes).all(|ch| ch == first) {
                            let mut tmp = [0u8; 8];
                            tmp[..lane_bytes].copy_from_slice(first);
                            Some(u64::from_le_bytes(tmp))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
            WzValue::Ssa { val: vid, .. } => {
                let st = bx.cx().state.borrow();
                let f = st.module.defined_func(bx.func)?;
                eval_uniform_vec_splat_u64(f, vid, shape.elem_bytes() as usize, 8)
            }
            _ => None,
        }
    } else {
        eval_soft_vec_splat_u64(bx, val, shape).or_else(|| {
            let WzValue::Ssa { val: vid, .. } = val else {
                return None;
            };
            let st = bx.cx().state.borrow();
            let f = st.module.defined_func(bx.func)?;
            let inner = unwrap_v128_extract_lane0(f, vid)?;
            eval_low64_uniform_vec_splat_u64(f, inner, shape.elem_bytes() as usize, 8)
        })
    }
}

fn match_shr_const_splat(
    bx: &WzBuilder<'_, '_>,
    vec_val: ValueId,
    in_vty: TypeId,
    out_bits: u64,
) -> Option<(ValueId, u64)> {
    let lane_bytes = in_vty.vec_info()?.1.bytes() as usize;
    let st = bx.cx().state.borrow();
    let f = st.module.defined_func(bx.func)?;
    let meta = f.value_meta(vec_val)?;
    if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) || meta.ty != in_vty {
        return None;
    }
    let inst = f.insts.get(wz_ir::InstId::new(meta.def).index())?;
    if !matches!(inst.op, Opcode::LShr | Opcode::AShr) {
        return None;
    }
    let ops = f.inst_raw_operands(inst);
    let (&src_raw, &shift_raw) = (ops.first()?, ops.get(1)?);
    let shift = eval_uniform_vec_splat_u64(f, ValueId::new(shift_raw), lane_bytes, 8)?;
    if (1..=out_bits).contains(&shift) {
        Some((ValueId::new(src_raw), shift))
    } else {
        None
    }
}

#[derive(Clone, Copy)]
enum RecoveredVec64 {
    Const(u64),
    Ssa(ValueId),
    Splat(ValueId),
    V128(ValueId),
}

fn aarch64_vec64_shape_info(shape: SimdShape<'_>) -> Option<(&'static str, u64, TypeId)> {
    match (shape.elem_ir, shape.lanes) {
        (TypeId::I8, 8) => Some(("8b", 8u64, TypeId::V128_I8)),
        (TypeId::I16, 4) => Some(("4h", 16u64, TypeId::V128_I16)),
        (TypeId::I32, 2) => Some(("2s", 32u64, TypeId::V128_I32)),
        _ => None,
    }
}

fn collect_repacked_softvec_lanes(
    f: &wz_ir::Function,
    v: ValueId,
    elem_ty: TypeId,
    elem_bits: u128,
    found_mask: &mut u8,
    common_src: &mut Option<ValueId>,
    depth: u8,
) -> bool {
    if depth == 0 {
        return false;
    }
    let Some(m) = f.value_meta(v) else {
        return false;
    };
    if m.flags.contains(wz_ir::ValueFlags::IS_PARAM) || m.ty != TypeId::I64 {
        return false;
    }
    let Some(inst) = f.insts.get(wz_ir::InstId::new(m.def).index()) else {
        return false;
    };
    let ops = f.inst_raw_operands(inst);
    if inst.op == Opcode::Or {
        let [o0_raw, o1_raw] = ops else {
            return false;
        };
        return collect_repacked_softvec_lanes(
            f,
            ValueId::new(*o0_raw),
            elem_ty,
            elem_bits,
            found_mask,
            common_src,
            depth - 1,
        ) && collect_repacked_softvec_lanes(
            f,
            ValueId::new(*o1_raw),
            elem_ty,
            elem_bits,
            found_mask,
            common_src,
            depth - 1,
        );
    }
    let (zext_v, expected_shift) = if inst.op == Opcode::Shl {
        let [zv_raw, sh_raw] = ops else {
            return false;
        };
        let Some(sh) = eval_ssa_const_u128(f, ValueId::new(*sh_raw), 4) else {
            return false;
        };
        if sh == 0 || sh >= 64 || sh % elem_bits != 0 {
            return false;
        }
        (ValueId::new(*zv_raw), sh)
    } else {
        (v, 0)
    };
    let lane_idx = (expected_shift / elem_bits) as u32;
    if lane_idx >= 8 {
        return false;
    }
    let Some(zm) = f.value_meta(zext_v) else {
        return false;
    };
    if zm.flags.contains(wz_ir::ValueFlags::IS_PARAM) || zm.ty != TypeId::I64 {
        return false;
    }
    let Some(z) = f.insts.get(wz_ir::InstId::new(zm.def).index()) else {
        return false;
    };
    if z.op != Opcode::ZExt {
        return false;
    }
    let Some(&t_raw) = f.inst_raw_operands(z).first() else {
        return false;
    };
    let t_v = ValueId::new(t_raw);
    let Some(tm) = f.value_meta(t_v) else {
        return false;
    };
    if tm.flags.contains(wz_ir::ValueFlags::IS_PARAM) || tm.ty != elem_ty {
        return false;
    }
    let Some(t) = f.insts.get(wz_ir::InstId::new(tm.def).index()) else {
        return false;
    };
    if t.op != Opcode::Trunc {
        return false;
    }
    let Some(&inner_raw) = f.inst_raw_operands(t).first() else {
        return false;
    };
    let inner = ValueId::new(inner_raw);
    let src = if expected_shift == 0 {
        if let Some(im) = f.value_meta(inner)
            && !im.flags.contains(wz_ir::ValueFlags::IS_PARAM)
            && let Some(iinst) = f.insts.get(wz_ir::InstId::new(im.def).index())
            && iinst.op == Opcode::LShr
            && let [base_raw, rsh_raw] = f.inst_raw_operands(iinst)
            && eval_ssa_const_u128(f, ValueId::new(*rsh_raw), 4) == Some(0)
        {
            ValueId::new(*base_raw)
        } else {
            inner
        }
    } else {
        let Some(im) = f.value_meta(inner) else {
            return false;
        };
        if im.flags.contains(wz_ir::ValueFlags::IS_PARAM) || im.ty != TypeId::I64 {
            return false;
        }
        let Some(lshr) = f.insts.get(wz_ir::InstId::new(im.def).index()) else {
            return false;
        };
        if lshr.op != Opcode::LShr {
            return false;
        }
        let [base_raw, rsh_raw] = f.inst_raw_operands(lshr) else {
            return false;
        };
        if eval_ssa_const_u128(f, ValueId::new(*rsh_raw), 4) != Some(expected_shift) {
            return false;
        }
        ValueId::new(*base_raw)
    };
    if f.value_type(src) != Some(TypeId::I64) {
        return false;
    }
    let bit = 1u8 << lane_idx;
    if (*found_mask & bit) != 0 {
        return false;
    }
    match *common_src {
        Some(prev) if prev != src => return false,
        None => *common_src = Some(src),
        _ => {}
    }
    *found_mask |= bit;
    true
}

/// Matches the identity `Or` tree emitted by `unpack_ir_to_agg` + `pack_value_to_ir` for
/// 64-bit `2x32`, `4x16`, or `8x8` `SoftVec` values, returning the original `src: I64`.
fn match_repacked_softvec_identity(
    f: &wz_ir::Function,
    or_inst: &wz_ir::Inst,
) -> Option<ValueId> {
    if or_inst.op != Opcode::Or {
        return None;
    }
    let [o0_raw, o1_raw] = f.inst_raw_operands(or_inst) else {
        return None;
    };
    let v0 = ValueId::new(*o0_raw);
    let v1 = ValueId::new(*o1_raw);
    for (elem_ty, elem_bits, full_mask) in [
        (TypeId::I32, 32u128, 0b0000_0011u8),
        (TypeId::I16, 16u128, 0b0000_1111u8),
        (TypeId::I8, 8u128, 0b1111_1111u8),
    ] {
        let mut found_mask = 0u8;
        let mut common_src = None;
        if collect_repacked_softvec_lanes(
            f,
            v0,
            elem_ty,
            elem_bits,
            &mut found_mask,
            &mut common_src,
            10,
        ) && collect_repacked_softvec_lanes(
            f,
            v1,
            elem_ty,
            elem_bits,
            &mut found_mask,
            &mut common_src,
            10,
        ) && found_mask == full_mask
        {
            return common_src;
        }
    }
    None
}

/// If `val` is `VecExtractLane(Bitcast(inner_v128, V128_I64), 0)` (optionally wrapped in
/// `Bitcast`, `2x32`/`4x16`/`8x8` `unpack_ir_to_agg`+`pack_value_to_ir`, or a same-block
/// non-volatile stack-slot store-to-load forward), returns `inner_v128` so consecutive
/// lane-independent 64-bit NEON ops stay in `V128` registers without bouncing through GPRs.
fn unwrap_v128_extract_lane0(f: &wz_ir::Function, val: ValueId) -> Option<ValueId> {
    unwrap_v128_extract_lane0_depth(f, val, 8)
}

fn unwrap_v128_extract_lane0_depth(
    f: &wz_ir::Function,
    val: ValueId,
    depth: u8,
) -> Option<ValueId> {
    if depth == 0 {
        return None;
    }
    let meta = f.value_meta(val)?;
    if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) || meta.ty != TypeId::I64 {
        return None;
    }
    let iid = wz_ir::InstId::new(meta.def);
    let inst = f.insts.get(iid.index())?;
    match inst.op {
        Opcode::Bitcast => {
            let src = ValueId::new(*f.inst_raw_operands(inst).first()?);
            unwrap_v128_extract_lane0_depth(f, src, depth - 1)
        }
        Opcode::Or => {
            let src = match_repacked_softvec_identity(f, inst)?;
            unwrap_v128_extract_lane0_depth(f, src, depth - 1)
        }
        Opcode::Load if !inst.flags.contains(InstFlags::VOLATILE) => {
            let ptr_v = ValueId::new(*f.inst_raw_operands(inst).first()?);
            let (slot_raw, load_off) = match_slot_and_const_offset(f, ptr_v, depth - 1)?;
            let (sv_id, delta) = find_same_block_slot_store(f, iid, slot_raw, load_off, 8)?;
            if delta != 0 {
                return None;
            }
            let sv_ty = f.value_type(sv_id)?;
            if sv_ty.vec_info().is_some_and(|(w, _, _)| w == VecWidth::V128) {
                Some(sv_id)
            } else if sv_ty == TypeId::I64 {
                unwrap_v128_extract_lane0_depth(f, sv_id, depth - 1)
            } else {
                None
            }
        }
        Opcode::VecExtractLane if inst.aux == 0 => {
            let src_v64 = ValueId::new(*f.inst_raw_operands(inst).first()?);
            let sm = f.value_meta(src_v64)?;
            if sm.ty != TypeId::V128_I64 {
                return None;
            }
            if !sm.flags.contains(wz_ir::ValueFlags::IS_PARAM)
                && let Some(bc) = f.insts.get(wz_ir::InstId::new(sm.def).index())
                && bc.op == Opcode::Bitcast
                && let Some(&inner_raw) = f.inst_raw_operands(bc).first()
            {
                let inner = ValueId::new(inner_raw);
                if f.value_type(inner)
                    .and_then(|t| t.vec_info())
                    .is_some_and(|(w, _, _)| w == VecWidth::V128)
                {
                    return Some(inner);
                }
            }
            Some(src_v64)
        }
        _ => None,
    }
}

fn is_v128_extracted_i64(bx: &WzBuilder<'_, '_>, val: WzValue) -> bool {
    let WzValue::Ssa { val: vid, .. } = val else {
        return false;
    };
    let st = bx.cx().state.borrow();
    st.module
        .defined_func(bx.func)
        .and_then(|f| unwrap_v128_extract_lane0(f, vid))
        .is_some()
}

fn pack_aarch64_vec64_to_v128<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    val: WzValue,
    shape: SimdShape<'tcx>,
    vty_128: TypeId,
) -> ValueId {
    if let Some(c) = eval_aarch64_shift_splat_u64(bx, val, shape) {
        let c_scalar = bx.hoist_const_int(shape.elem_ir, c);
        return bx.emit_inst(Opcode::VecSplat, vty_128, &[c_scalar.raw()], 0, InstFlags::NONE);
    }
    if let WzValue::Agg(aid) = val {
        let elem_bits = u32::from(shape.elem_ir.int_bits().unwrap_or(32));
        let recovered = {
            let st = bx.cx().state.borrow();
            let elems = &st.agg_vals[aid.0 as usize].elems;
            if elems.len() == shape.lanes as usize && !elems.is_empty() {
                if let WzValue::Ssa { val: first_v, .. } = elems[0]
                    && elems[1..]
                        .iter()
                        .all(|&e| matches!(e, WzValue::Ssa { val: v, .. } if v == first_v))
                    && st
                        .module
                        .defined_func(bx.func)
                        .and_then(|f| f.value_type(first_v))
                        == Some(shape.elem_ir)
                {
                    Some(RecoveredVec64::Splat(first_v))
                } else if let Some(f) = st.module.defined_func(bx.func) {
                    let mut lanes = Vec::with_capacity(elems.len());
                    let mut all_ssa = true;
                    for &e in elems {
                        let WzValue::Ssa { val: v, .. } = e else {
                            all_ssa = false;
                            break;
                        };
                        if f.value_type(v) != Some(shape.elem_ir) {
                            all_ssa = false;
                            break;
                        }
                        lanes.push(v);
                    }
                    if all_ssa {
                        recover_packed_i64_or_splat(f, &lanes, elem_bits)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };
        if let Some(rec) = recovered {
            return materialize_recovered_vec64_v128(bx, rec, shape, vty_128);
        }
    }
    if let WzValue::Ssa { val: vid, .. } = val {
        let reused = {
            let st = bx.cx().state.borrow();
            st.module
                .defined_func(bx.func)
                .and_then(|f| unwrap_v128_extract_lane0(f, vid))
        };
        if let Some(inner) = reused {
            return if bx.ir_value_type(inner) == vty_128 {
                inner
            } else {
                bx.emit_inst(Opcode::Bitcast, vty_128, &[inner.raw()], 0, InstFlags::NONE)
            };
        }
    }
    let bits64 = bx.ensure_scalar(val, TypeId::I64);
    let zero_v = bx.hoist_const_vec_zero(TypeId::V128_I64);
    let packed = bx.emit_inst(
        Opcode::VecInsertLane,
        TypeId::V128_I64,
        &[zero_v.raw(), bits64.raw()],
        0,
        InstFlags::NONE,
    );
    bx.emit_inst(Opcode::Bitcast, vty_128, &[packed.raw()], 0, InstFlags::NONE)
}

fn wrap_v128_low64<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    out_v: ValueId,
    out_ty: WzType,
) -> WzValue {
    let out_v64 = bx.emit_inst(
        Opcode::Bitcast,
        TypeId::V128_I64,
        &[out_v.raw()],
        0,
        InstFlags::NONE,
    );
    let res = bx.emit_inst(
        Opcode::VecExtractLane,
        TypeId::I64,
        &[out_v64.raw()],
        0,
        InstFlags::NONE,
    );
    WzValue::Ssa {
        func: bx.func,
        val: res,
        ty: out_ty,
    }
}

fn hoist_aarch64_const_vec_splat(
    bx: &mut WzBuilder<'_, '_>,
    vty: TypeId,
    elem_ir: TypeId,
    val: u64,
) -> ValueId {
    debug_assert!(vty.is_vec(), "hoist_aarch64_const_vec_splat requires a vector type");
    let mut bytes = [0u8; 64];
    let lane_bytes = elem_ir.byte_size(8).unwrap_or(1) as usize;
    let total_bytes = vty
        .vec_info()
        .map(|(w, _, _)| w.bytes() as usize)
        .unwrap_or(16)
        .min(64);
    let le = val.to_le_bytes();
    if lane_bytes > 0 && lane_bytes <= 8 && total_bytes % lane_bytes == 0 {
        for chunk in bytes[..total_bytes].chunks_exact_mut(lane_bytes) {
            chunk.copy_from_slice(&le[..lane_bytes]);
        }
    }
    bx.cx().state.borrow_mut().materialize_hoisted_const(
        bx.func,
        crate::cx::HoistedConstKey::Vec(vty, Box::new((bytes, total_bytes as u8))),
    )
}

fn emit_aarch64_vec64_const_shl_v128<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    lhs: WzValue,
    shift: u64,
    shape: SimdShape<'tcx>,
    vty_128: TypeId,
) -> WzValue {
    let va = pack_aarch64_vec64_to_v128(bx, lhs, shape, vty_128);
    let v_sh = hoist_aarch64_const_vec_splat(bx, vty_128, shape.elem_ir, shift);
    let out_v = bx.emit_inst(Opcode::Shl, vty_128, &[va.raw(), v_sh.raw()], 0, InstFlags::NONE);
    wrap_v128_low64(bx, out_v, shape.wz_ty)
}

/// Lowers a lane-independent 64-bit (`8b`/`4h`/`2s`) integer vector op on AArch64 in the
/// low 64 bits of a `V128` register, keeping values in NEON registers without GPR unpacking.
fn emit_aarch64_vec64_binop_v128<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    op: Opcode,
    lhs: WzValue,
    rhs: WzValue,
    shape: SimdShape<'tcx>,
    vty_128: TypeId,
) -> WzValue {
    let va = pack_aarch64_vec64_to_v128(bx, lhs, shape, vty_128);
    let vb = pack_aarch64_vec64_to_v128(bx, rhs, shape, vty_128);
    let out_v = bx.emit_inst(op, vty_128, &[va.raw(), vb.raw()], 0, InstFlags::NONE);
    wrap_v128_low64(bx, out_v, shape.wz_ty)
}

fn unwrap_v128_low64_to_rec(
    f: &wz_ir::Function,
    v: ValueId,
    lanes: u32,
    elem_bits: u32,
) -> Option<RecoveredVec64> {
    let meta = f.value_meta(v)?;
    if !meta.flags.contains(wz_ir::ValueFlags::IS_PARAM)
        && let Some(inst) = f.insts.get(wz_ir::InstId::new(meta.def).index())
    {
        if inst.op == Opcode::VecSplat
            && let Some(&s_raw) = f.inst_raw_operands(inst).first()
        {
            let s = ValueId::new(s_raw);
            if let Some(c) = eval_ssa_const_u128(f, s, 8) {
                let mask = if elem_bits >= 64 {
                    u64::MAX
                } else {
                    (1u64 << elem_bits) - 1
                };
                let lane_val = (c as u64) & mask;
                let mut packed = 0u64;
                for i in 0..lanes {
                    packed |= lane_val << (i * elem_bits);
                }
                return Some(RecoveredVec64::Const(packed));
            }
            return Some(RecoveredVec64::Splat(s));
        }
        if inst.op == Opcode::Bitcast
            && let Some(&src_raw) = f.inst_raw_operands(inst).first()
        {
            let src = ValueId::new(src_raw);
            if let Some(sm) = f.value_meta(src)
                && !sm.flags.contains(wz_ir::ValueFlags::IS_PARAM)
                && sm.ty == TypeId::V128_I64
                && let Some(ins) = f.insts.get(wz_ir::InstId::new(sm.def).index())
                && ins.op == Opcode::VecInsertLane
                && ins.aux == 0
                && let Some(&scalar_raw) = f.inst_raw_operands(ins).get(1)
            {
                let scalar = ValueId::new(scalar_raw);
                if f.value_type(scalar) == Some(TypeId::I64) {
                    return Some(RecoveredVec64::Ssa(scalar));
                }
            }
        }
    }
    Some(RecoveredVec64::V128(v))
}

fn match_aarch64_vec64_mul_from_v128(
    f: &wz_ir::Function,
    prod_i64: ValueId,
    expected_vty: TypeId,
    lanes: u32,
    elem_bits: u32,
) -> Option<(RecoveredVec64, RecoveredVec64)> {
    let inner = unwrap_v128_extract_lane0(f, prod_i64)?;
    let im = f.value_meta(inner)?;
    if im.flags.contains(wz_ir::ValueFlags::IS_PARAM) || im.ty != expected_vty {
        return None;
    }
    let inst = f.insts.get(wz_ir::InstId::new(im.def).index())?;
    if inst.op != Opcode::Mul {
        return None;
    }
    let [a_raw, b_raw] = f.inst_raw_operands(inst) else {
        return None;
    };
    Some((
        unwrap_v128_low64_to_rec(f, ValueId::new(*a_raw), lanes, elem_bits)?,
        unwrap_v128_low64_to_rec(f, ValueId::new(*b_raw), lanes, elem_bits)?,
    ))
}

fn eval_soft_vec_splat_u64<'a, 'tcx>(
    bx: &WzBuilder<'a, 'tcx>,
    val: WzValue,
    shape: SimdShape<'tcx>,
) -> Option<u64> {
    let elem_bits = shape.elem_ir.int_bits()?;
    if elem_bits == 0 || elem_bits > 64 {
        return None;
    }
    let lane_mask = if elem_bits == 64 {
        u64::MAX
    } else {
        (1u64 << elem_bits) - 1
    };
    let eval_lane = |f: Option<&wz_ir::Function>, v: WzValue| -> Option<u64> {
        match v {
            WzValue::Const(_) => {
                let raw = bx.cx().const_to_opt_u128(v, false)?;
                Some((raw as u64) & lane_mask)
            }
            WzValue::Ssa { val: vid, .. } => {
                let raw = eval_ssa_const_u128(f?, vid, 8)?;
                Some((raw as u64) & lane_mask)
            }
            _ => None,
        }
    };
    match val {
        WzValue::Agg(aid) => {
            let st = bx.cx().state.borrow();
            let elems = &st.agg_vals[aid.0 as usize].elems;
            if elems.len() != shape.lanes as usize || elems.is_empty() {
                return None;
            }
            let f = st.module.defined_func(bx.func);
            let first = eval_lane(f, elems[0])?;
            for &e in &elems[1..] {
                if eval_lane(f, e)? != first {
                    return None;
                }
            }
            Some(first)
        }
        WzValue::Const(cid) => {
            let def = bx.cx().state.borrow().consts[cid.0 as usize].clone();
            match def {
                ConstDef::Zero(_) => Some(0),
                ConstDef::SoftVec { elems, .. }
                    if elems.len() == shape.lanes as usize && !elems.is_empty() =>
                {
                    let st = bx.cx().state.borrow();
                    let f = st.module.defined_func(bx.func);
                    let first = eval_lane(f, elems[0])?;
                    for &e in &elems[1..] {
                        if eval_lane(f, e)? != first {
                            return None;
                        }
                    }
                    Some(first)
                }
                ConstDef::Vec { payload, .. } => {
                    let (bytes, len) = payload.as_ref();
                    let nbytes = usize::from(*len);
                    let lane_bytes = usize::from(elem_bits) / 8;
                    if nbytes < 8 || lane_bytes == 0 || lane_bytes * (shape.lanes as usize) != 8 {
                        return None;
                    }
                    let first = &bytes[..lane_bytes];
                    if bytes[..8].chunks_exact(lane_bytes).all(|ch| ch == first) {
                        let mut tmp = [0u8; 8];
                        tmp[..lane_bytes].copy_from_slice(first);
                        Some(u64::from_le_bytes(tmp))
                    } else {
                        None
                    }
                }
                _ => {
                    let bits = u64::try_from(bx.cx().const_to_opt_u128(val, false)?).ok()?;
                    let first = bits & lane_mask;
                    for i in 1..shape.lanes {
                        if ((bits >> (i * u32::from(elem_bits))) & lane_mask) != first {
                            return None;
                        }
                    }
                    Some(first)
                }
            }
        }
        WzValue::Ssa { val: vid, .. } if bx.ir_value_type(vid) == TypeId::I64 => {
            let st = bx.cx().state.borrow();
            let f = st.module.defined_func(bx.func)?;
            let bits = u64::try_from(eval_ssa_const_u128(f, vid, 8)?).ok()?;
            let first = bits & lane_mask;
            for i in 1..shape.lanes {
                if ((bits >> (i * u32::from(elem_bits))) & lane_mask) != first {
                    return None;
                }
            }
            Some(first)
        }
        _ => None,
    }
}

fn match_unpacked_lane_i64(
    f: &wz_ir::Function,
    v: ValueId,
    lane_idx: u32,
    elem_bits: u32,
) -> Option<ValueId> {
    let meta = f.value_meta(v)?;
    if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = f.insts.get(wz_ir::InstId::new(meta.def).index())?;
    if inst.op != Opcode::Trunc {
        return None;
    }
    let inner = ValueId::new(*f.inst_raw_operands(inst).first()?);
    if f.value_type(inner) != Some(TypeId::I64) {
        return None;
    }
    if lane_idx == 0 {
        if let Some(im) = f.value_meta(inner)
            && !im.flags.contains(wz_ir::ValueFlags::IS_PARAM)
            && let Some(iinst) = f.insts.get(wz_ir::InstId::new(im.def).index())
            && iinst.op == Opcode::LShr
            && let [src_raw, sh_raw] = f.inst_raw_operands(iinst)
            && eval_ssa_const_u128(f, ValueId::new(*sh_raw), 8) == Some(0)
            && f.value_type(ValueId::new(*src_raw)) == Some(TypeId::I64)
        {
            return Some(ValueId::new(*src_raw));
        }
        return Some(inner);
    }
    let im = f.value_meta(inner)?;
    if im.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
        return None;
    }
    let iinst = f.insts.get(wz_ir::InstId::new(im.def).index())?;
    if iinst.op != Opcode::LShr {
        return None;
    }
    let [src_raw, sh_raw] = f.inst_raw_operands(iinst) else {
        return None;
    };
    let expected_shift = u128::from(lane_idx) * u128::from(elem_bits);
    if eval_ssa_const_u128(f, ValueId::new(*sh_raw), 8) != Some(expected_shift) {
        return None;
    }
    let src = ValueId::new(*src_raw);
    if f.value_type(src) == Some(TypeId::I64) {
        Some(src)
    } else {
        None
    }
}

fn recover_packed_i64_or_splat(
    f: &wz_ir::Function,
    lanes: &[ValueId],
    elem_bits: u32,
) -> Option<RecoveredVec64> {
    if lanes.is_empty() {
        return None;
    }
    let mask = if elem_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << elem_bits) - 1
    };
    if let Some(first) = eval_ssa_const_u128(f, lanes[0], 8) {
        let lane_val = (first as u64) & mask;
        let mut all_eq = true;
        for &lv in &lanes[1..] {
            if eval_ssa_const_u128(f, lv, 8).map(|v| (v as u64) & mask) != Some(lane_val) {
                all_eq = false;
                break;
            }
        }
        if all_eq {
            let mut packed = 0u64;
            for i in 0..lanes.len() {
                packed |= lane_val << ((i as u32) * elem_bits);
            }
            return Some(RecoveredVec64::Const(packed));
        }
    }
    if lanes.iter().all(|&lv| lv == lanes[0]) {
        return Some(RecoveredVec64::Splat(lanes[0]));
    }
    let src0 = match_unpacked_lane_i64(f, lanes[0], 0, elem_bits)?;
    for (i, &lv) in lanes.iter().enumerate().skip(1) {
        if match_unpacked_lane_i64(f, lv, i as u32, elem_bits) != Some(src0) {
            return None;
        }
    }
    Some(RecoveredVec64::Ssa(src0))
}

#[cfg(test)]
fn aarch64_vec64_splat_vty(elem_ir: TypeId, elem_bits: u32) -> Option<TypeId> {
    match (elem_ir, elem_bits) {
        (TypeId::I8, 8) => Some(TypeId::V128_I8),
        (TypeId::I16, 16) => Some(TypeId::V128_I16),
        (TypeId::I32, 32) => Some(TypeId::V128_I32),
        _ => None,
    }
}

fn materialize_recovered_vec64_v128<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    rec: RecoveredVec64,
    shape: SimdShape<'tcx>,
    vty_128: TypeId,
) -> ValueId {
    match rec {
        RecoveredVec64::Const(bits) => {
            let elem_bits = u32::from(shape.elem_ir.int_bits().unwrap_or(32));
            let lane_mask = if elem_bits >= 64 {
                u64::MAX
            } else {
                (1u64 << elem_bits) - 1
            };
            let lane0 = bits & lane_mask;
            let all_eq =
                (1..shape.lanes).all(|i| ((bits >> (i * elem_bits)) & lane_mask) == lane0);
            if all_eq {
                let c_scalar = bx.hoist_const_int(shape.elem_ir, lane0);
                bx.emit_inst(Opcode::VecSplat, vty_128, &[c_scalar.raw()], 0, InstFlags::NONE)
            } else {
                let bits64 = bx.hoist_const_int(TypeId::I64, bits);
                let zero_v = bx.hoist_const_vec_zero(TypeId::V128_I64);
                let packed = bx.emit_inst(
                    Opcode::VecInsertLane,
                    TypeId::V128_I64,
                    &[zero_v.raw(), bits64.raw()],
                    0,
                    InstFlags::NONE,
                );
                bx.emit_inst(Opcode::Bitcast, vty_128, &[packed.raw()], 0, InstFlags::NONE)
            }
        }
        RecoveredVec64::Ssa(v) => {
            let reused = {
                let st = bx.cx().state.borrow();
                st.module
                    .defined_func(bx.func)
                    .and_then(|f| unwrap_v128_extract_lane0(f, v))
            };
            if let Some(inner) = reused {
                if bx.ir_value_type(inner) == vty_128 {
                    inner
                } else {
                    bx.emit_inst(Opcode::Bitcast, vty_128, &[inner.raw()], 0, InstFlags::NONE)
                }
            } else {
                let bits64 = bx.coerce_ir_value(v, TypeId::I64);
                let zero_v = bx.hoist_const_vec_zero(TypeId::V128_I64);
                let packed = bx.emit_inst(
                    Opcode::VecInsertLane,
                    TypeId::V128_I64,
                    &[zero_v.raw(), bits64.raw()],
                    0,
                    InstFlags::NONE,
                );
                bx.emit_inst(Opcode::Bitcast, vty_128, &[packed.raw()], 0, InstFlags::NONE)
            }
        }
        RecoveredVec64::V128(v) => {
            if bx.ir_value_type(v) == vty_128 {
                v
            } else {
                bx.emit_inst(Opcode::Bitcast, vty_128, &[v.raw()], 0, InstFlags::NONE)
            }
        }
        RecoveredVec64::Splat(s) => {
            let s_elem = bx.coerce_ir_value(s, shape.elem_ir);
            bx.emit_inst(Opcode::VecSplat, vty_128, &[s_elem.raw()], 0, InstFlags::NONE)
        }
    }
}

/// Proven 16-byte source backing an indexed AArch64 `.s[0..3]` or `.h[0..7]` lane operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MatchedLaneSrc {
    /// Already present in an SSA `V128` register (no load needed).
    Vec(ValueId),
    /// Strictly bounds-checked immutable global `DataObject` 16-byte window with zero relocs.
    GlobalConstVec {
        bytes: [u8; 16],
        lane_ty: TypeId,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PtrRoot {
    Slot(u32),
    GlobalData(DataId),
    Param { index: u32 },
    Other(ValueId),
}

fn is_memory_clobber_op(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::Store
            | Opcode::Call
            | Opcode::IndirectCall
            | Opcode::TailCall
            | Opcode::Invoke
            | Opcode::Memcpy
            | Opcode::Memmove
            | Opcode::Memset
            | Opcode::InlineAsm
            | Opcode::AtomicStore
            | Opcode::AtomicRmw
            | Opcode::AtomicCmpXchg
            | Opcode::VecMaskedStore
            | Opcode::Fence
            | Opcode::AtomicLoad
            | Opcode::LifetimeStart
            | Opcode::LifetimeEnd
    )
}

fn inst_may_clobber_memory(f: &wz_ir::Function, inst: &wz_ir::Inst) -> bool {
    if inst.op == Opcode::InlineAsm {
        return !f
            .aux_asm
            .get(inst.aux as usize)
            .is_some_and(|a| a.options.nomem);
    }
    if inst.op == Opcode::Load && inst.flags.contains(InstFlags::VOLATILE) {
        return true;
    }
    is_memory_clobber_op(inst.op)
}

fn is_comment_only_asm_template(template: &str) -> bool {
    let bytes = template.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
        } else if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    return false;
                }
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return false;
            }
        } else {
            return false;
        }
    }
    true
}

/// Recognizes a comment-only pointer passthrough inline asm barrier such as `zmij`'s
/// `asm!("/*{0}*/", inout(reg) d)`, which executes zero machine instructions and therefore
/// cannot alter the register's pointer value at runtime.
fn match_comment_only_ptr_passthrough_asm(
    f: &wz_ir::Function,
    inst: &wz_ir::Inst,
) -> Option<ValueId> {
    if inst.op != Opcode::InlineAsm {
        return None;
    }
    let asm = f.aux_asm.get(inst.aux as usize)?;
    if asm.options.may_unwind
        || asm.options.noreturn
        || !asm.clobbers.is_empty()
        || asm.operands.len() != 1
        || !is_comment_only_asm_template(&asm.template)
    {
        return None;
    }
    match asm.operands[0] {
        AsmOperandKind::InOut {
            in_value,
            out_ty: TypeId::PTR,
            ..
        }
        | AsmOperandKind::InLateOut {
            in_value,
            out_ty: TypeId::PTR,
            ..
        } => Some(in_value),
        _ => None,
    }
}

fn match_ptr_root_and_const_offset(
    f: &wz_ir::Function,
    ptr_v: ValueId,
    depth: u8,
) -> Option<(PtrRoot, ValueId, i64)> {
    if depth == 0 {
        return None;
    }
    let meta = f.value_meta(ptr_v)?;
    if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
        if let Some(idx) = f.params.iter().position(|&p| p == ptr_v) {
            return Some((PtrRoot::Param { index: idx as u32 }, ptr_v, 0));
        }
        return Some((PtrRoot::Other(ptr_v), ptr_v, 0));
    }
    let inst = f.insts.get(wz_ir::InstId::new(meta.def).index())?;
    let ops = f.inst_raw_operands(inst);
    match inst.op {
        Opcode::AddrOfSlot => Some((PtrRoot::Slot(*ops.first()?), ptr_v, 0)),
        Opcode::AddrOfGlobal if !inst.flags.contains(InstFlags::GLOBAL_IS_FUNC) => {
            Some((PtrRoot::GlobalData(DataId::new(*ops.first()?)), ptr_v, 0))
        }
        Opcode::Bitcast => {
            match_ptr_root_and_const_offset(f, ValueId::new(*ops.first()?), depth - 1)
        }
        Opcode::InlineAsm => {
            // Only peel through comment-only passthrough `asm!` for immutable/global data
            // roots (preserving barrier semantics for stack slots and arbitrary pointers).
            let in_val = match_comment_only_ptr_passthrough_asm(f, inst)?;
            let res = match_ptr_root_and_const_offset(f, in_val, depth - 1)?;
            matches!(res.0, PtrRoot::GlobalData(_)).then_some(res)
        }
        Opcode::PtrOffset => {
            let (root, root_val, base_off) =
                match_ptr_root_and_const_offset(f, ValueId::new(*ops.first()?), depth - 1)?;
            let off_v = ValueId::new(*ops.get(1)?);
            let raw = eval_ssa_const_u128(f, off_v, depth - 1)?;
            let delta = match f.value_type(off_v)? {
                TypeId::I32 => i64::from(raw as u32 as i32),
                TypeId::I64 => raw as u64 as i64,
                _ => return None,
            };
            Some((root, root_val, base_off.checked_add(delta)?))
        }
        _ if meta.ty == TypeId::PTR => Some((PtrRoot::Other(ptr_v), ptr_v, 0)),
        _ => None,
    }
}

/// Scans backward in `load_iid`'s basic block for the most recent non-volatile `Store`
/// covering `[load_off, load_off + load_bytes)` of `slot_raw`, skipping disjoint slots
/// and `nomem` inline asm while stopping on any potentially aliasing store or barrier.
fn find_same_block_slot_store(
    f: &wz_ir::Function,
    load_iid: wz_ir::InstId,
    slot_raw: u32,
    load_off: i64,
    load_bytes: i64,
) -> Option<(ValueId, i64)> {
    let load_end = load_off.checked_add(load_bytes)?;
    let mut cur = f.inst_links.get(load_iid.index())?.prev;
    while cur.is_valid() {
        let prev = f.insts.get(cur.index())?;
        if prev.op == Opcode::Store {
            if prev.flags.contains(InstFlags::VOLATILE) {
                return None;
            }
            let sops = f.inst_raw_operands(prev);
            let (&sp, &sv) = (sops.first()?, sops.get(1)?);
            let (store_slot, store_off) = match_slot_and_const_offset(f, ValueId::new(sp), 6)?;
            if store_slot != slot_raw {
                cur = f.inst_links[cur.index()].prev;
                continue;
            }
            let sv_id = ValueId::new(sv);
            let sv_ty = f.value_type(sv_id)?;
            let store_bytes = if let Some((w, _, _)) = sv_ty.vec_info() {
                i64::from(w.bytes())
            } else if let Some(bits) = sv_ty.int_bits() {
                if bits == 0 || bits > 128 || (bits != 1 && bits % 8 != 0) {
                    return None;
                }
                i64::from(bits.div_ceil(8))
            } else {
                return None;
            };
            let store_end = store_off.checked_add(store_bytes)?;
            if load_off >= store_off && load_end <= store_end {
                return Some((sv_id, load_off - store_off));
            }
            if store_end <= load_off || store_off >= load_end {
                cur = f.inst_links[cur.index()].prev;
                continue;
            }
            return None;
        }
        if inst_may_clobber_memory(f, prev) {
            return None;
        }
        cur = f.inst_links[cur.index()].prev;
    }
    None
}

/// Scans backward in `load_iid`'s basic block for an already-executed non-volatile `V128`
/// load from the same `PtrRoot` covering `[load_off, load_off + elem_bytes)`.
fn find_same_block_v128_load(
    f: &wz_ir::Function,
    load_iid: wz_ir::InstId,
    root: PtrRoot,
    load_off: i64,
    elem_bytes: i64,
    allow_across_writes: bool,
) -> Option<(ValueId, u32)> {
    let load_end = load_off.checked_add(elem_bytes)?;
    let max_lane = (16 / elem_bytes) as u32;
    let mut cur = f.inst_links.get(load_iid.index())?.prev;
    while cur.is_valid() {
        let prev = f.insts.get(cur.index())?;
        if prev.op == Opcode::Load
            && !prev.flags.contains(InstFlags::VOLATILE)
            && prev.result.is_valid()
            && f.value_type(prev.result)
                .and_then(|t| t.vec_info())
                .is_some_and(|(w, _, _)| w == VecWidth::V128)
            && let Some(&pp) = f.inst_raw_operands(prev).first()
            && let Some((prev_root, _, base_off)) =
                match_ptr_root_and_const_offset(f, ValueId::new(pp), 6)
            && prev_root == root
            && let Some(base_end) = base_off.checked_add(16)
            && load_off >= base_off
            && load_end <= base_end
        {
            let delta = load_off - base_off;
            if delta % elem_bytes == 0 {
                let idx = (delta / elem_bytes) as u32;
                if idx < max_lane {
                    return Some((prev.result, idx));
                }
            }
        }
        if !allow_across_writes {
            if prev.op == Opcode::Store
                && let PtrRoot::Slot(slot_raw) = root
                && !prev.flags.contains(InstFlags::VOLATILE)
                && let Some(&sp) = f.inst_raw_operands(prev).first()
                && let Some((store_slot, _)) = match_slot_and_const_offset(f, ValueId::new(sp), 6)
                && store_slot != slot_raw
            {
                cur = f.inst_links[cur.index()].prev;
                continue;
            }
            if inst_may_clobber_memory(f, prev) {
                return None;
            }
        }
        cur = f.inst_links[cur.index()].prev;
    }
    None
}

/// Computes a strictly in-bounds 16-byte window `[win_start, win_start + 16)` inside
/// `[0, bound_len)` covering `[load_off, load_off + elem_bytes)` at an aligned lane index,
/// preferring a 16-byte-aligned start so adjacent lane loads share one vector / `ConstVec`.
pub(crate) fn find_safe_v128_window(
    load_off: i64,
    elem_bytes: i64,
    bound_len: i64,
    mut accept: impl FnMut(i64) -> bool,
) -> Option<(i64, u32)> {
    if load_off < 0
        || elem_bytes <= 0
        || elem_bytes > 16
        || 16 % elem_bytes != 0
        || bound_len < 16
    {
        return None;
    }
    let load_end = load_off.checked_add(elem_bytes)?;
    if load_end > bound_len {
        return None;
    }
    let max_lane = (16 / elem_bytes) as u32;
    let aligned = load_off & !15;
    if aligned >= 0
        && let Some(aligned_end) = aligned.checked_add(16)
        && aligned_end <= bound_len
        && load_off >= aligned
        && load_end <= aligned_end
    {
        let delta = load_off - aligned;
        if delta % elem_bytes == 0 {
            let idx = (delta / elem_bytes) as u32;
            if idx < max_lane && accept(aligned) {
                return Some((aligned, idx));
            }
        }
    }
    if let Some(end) = load_off.checked_add(16)
        && end <= bound_len
        && accept(load_off)
    {
        return Some((load_off, 0));
    }
    let tail = bound_len - 16;
    if tail >= 0 && load_off >= tail {
        let delta = load_off - tail;
        if delta % elem_bytes == 0 {
            let idx = (delta / elem_bytes) as u32;
            if idx < max_lane && accept(tail) {
                return Some((tail, idx));
            }
        }
    }
    None
}

fn is_immutable_rodata_object(obj: &wz_ir::DataObject) -> bool {
    !obj.writable
        && obj.section == wz_ir::DataSection::Rodata
        && !obj.bytes.is_empty()
        && !matches!(
            obj.linkage,
            Linkage::WeakAny | Linkage::WeakOdr | Linkage::LinkOnceAny | Linkage::Common
        )
}

fn is_non_interposable_empty_rodata_object(obj: &wz_ir::DataObject) -> bool {
    !obj.writable
        && obj.section == wz_ir::DataSection::Rodata
        && obj.bytes.is_empty()
        && !matches!(
            obj.linkage,
            Linkage::WeakAny | Linkage::WeakOdr | Linkage::LinkOnceAny | Linkage::Common
        )
}

type ExtRodataReader<'a> =
    &'a dyn Fn(DataId, i64, i64, TypeId) -> Option<(MatchedLaneSrc, u32)>;

fn match_global_const_v128_window(
    m: &wz_ir::Module,
    did: DataId,
    load_off: i64,
    elem_bytes: i64,
    lane_ty: TypeId,
    ext_rodata: Option<ExtRodataReader<'_>>,
) -> Option<(MatchedLaneSrc, u32)> {
    let obj = m.data_object(did)?;
    if obj.bytes.is_empty() {
        if is_non_interposable_empty_rodata_object(obj)
            && let Some(read_ext) = ext_rodata
        {
            return read_ext(did, load_off, elem_bytes, lane_ty);
        }
        return None;
    }
    if !is_immutable_rodata_object(obj) || obj.bytes.len() < 16 {
        return None;
    }
    let ptr_bytes = m.target.pointer_bytes() as u64;
    let bound_len = i64::try_from(obj.bytes.len()).ok()?;
    let (win_start, idx) = find_safe_v128_window(load_off, elem_bytes, bound_len, |start| {
        let ws = start as u64;
        let we = ws + 16;
        !obj.relocs.iter().any(|r| {
            let rs = u64::from(r.offset);
            let re = rs.saturating_add(r.kind.byte_width(ptr_bytes));
            rs < we && re > ws
        })
    })?;
    let ws = win_start as usize;
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&obj.bytes[ws..ws + 16]);
    Some((MatchedLaneSrc::GlobalConstVec { bytes, lane_ty }, idx))
}

fn match_dup_elem_inline_asm(
    f: &wz_ir::Function,
    inst: &wz_ir::Inst,
    arr_pair: (&str, &str),
    elem_suffix: &str,
    max_lane: u32,
    low64_only: bool,
) -> Option<(ValueId, u32)> {
    if inst.op != Opcode::InlineAsm {
        return None;
    }
    let asm = f.aux_asm.get(inst.aux as usize)?;
    if !asm.options.pure_asm
        || !asm.options.nomem
        || asm.options.may_unwind
        || asm.options.noreturn
        || !asm.clobbers.is_empty()
        || asm.operands.len() != 2
    {
        return None;
    }
    let rest = asm.template.trim().strip_prefix("dup {0:v}.")?;
    let after_arr = rest.strip_prefix(arr_pair.0).or_else(|| {
        if low64_only {
            rest.strip_prefix(arr_pair.1)
        } else {
            None
        }
    })?;
    let mid = format!(", {{1:v}}.{elem_suffix}[");
    let idx_str = after_arr.strip_prefix(&mid)?.strip_suffix(']')?;
    let idx = idx_str.parse::<u32>().ok()?;
    if idx > max_lane {
        return None;
    }
    let AsmOperandKind::In { value: src_v, .. } = asm.operands[1] else {
        return None;
    };
    if !f
        .value_type(src_v)?
        .vec_info()
        .is_some_and(|(w, _, _)| w == VecWidth::V128)
    {
        return None;
    }
    Some((src_v, idx))
}

fn match_mul_indexed_inline_asm(
    f: &wz_ir::Function,
    inst: &wz_ir::Inst,
    arr: &str,
    elem_suffix: &str,
    max_lane: u32,
) -> Option<(ValueId, ValueId, u32)> {
    if inst.op != Opcode::InlineAsm {
        return None;
    }
    let asm = f.aux_asm.get(inst.aux as usize)?;
    if !asm.options.pure_asm
        || !asm.options.nomem
        || asm.options.may_unwind
        || asm.options.noreturn
        || !asm.clobbers.is_empty()
        || asm.operands.len() != 3
    {
        return None;
    }
    let prefix = format!("mul {{0:v}}.{arr}, {{1:v}}.{arr}, {{2:v}}.{elem_suffix}[");
    let idx_str = asm.template.trim().strip_prefix(&prefix)?.strip_suffix(']')?;
    let idx = idx_str.parse::<u32>().ok()?;
    if idx > max_lane {
        return None;
    }
    let AsmOperandKind::In { value: vec_b, .. } = asm.operands[1] else {
        return None;
    };
    let AsmOperandKind::In { value: vec_src, .. } = asm.operands[2] else {
        return None;
    };
    if !f
        .value_type(vec_b)?
        .vec_info()
        .is_some_and(|(w, _, _)| w == VecWidth::V128)
        || !f
            .value_type(vec_src)?
            .vec_info()
            .is_some_and(|(w, _, _)| w == VecWidth::V128)
    {
        return None;
    }
    Some((vec_b, vec_src, idx))
}

fn collect_uniform_packed_i64_lanes(
    f: &wz_ir::Function,
    v: ValueId,
    elem_ty: TypeId,
    elem_bits: u128,
    found_mask: &mut u8,
    common_elem: &mut Option<ValueId>,
    depth: u8,
) -> bool {
    if depth == 0 {
        return false;
    }
    let Some(m) = f.value_meta(v) else {
        return false;
    };
    if m.flags.contains(wz_ir::ValueFlags::IS_PARAM) || m.ty != TypeId::I64 {
        return false;
    }
    let Some(inst) = f.insts.get(wz_ir::InstId::new(m.def).index()) else {
        return false;
    };
    let ops = f.inst_raw_operands(inst);
    if inst.op == Opcode::Or {
        let [o0_raw, o1_raw] = ops else {
            return false;
        };
        return collect_uniform_packed_i64_lanes(
            f,
            ValueId::new(*o0_raw),
            elem_ty,
            elem_bits,
            found_mask,
            common_elem,
            depth - 1,
        ) && collect_uniform_packed_i64_lanes(
            f,
            ValueId::new(*o1_raw),
            elem_ty,
            elem_bits,
            found_mask,
            common_elem,
            depth - 1,
        );
    }
    let (zext_v, expected_shift) = if inst.op == Opcode::Shl {
        let [zv_raw, sh_raw] = ops else {
            return false;
        };
        let Some(sh) = eval_ssa_const_u128(f, ValueId::new(*sh_raw), 4) else {
            return false;
        };
        if sh == 0 || sh >= 64 || sh % elem_bits != 0 {
            return false;
        }
        (ValueId::new(*zv_raw), sh)
    } else {
        (v, 0)
    };
    let lane_idx = (expected_shift / elem_bits) as u32;
    if lane_idx >= 8 {
        return false;
    }
    let Some(zm) = f.value_meta(zext_v) else {
        return false;
    };
    if zm.flags.contains(wz_ir::ValueFlags::IS_PARAM) || zm.ty != TypeId::I64 {
        return false;
    }
    let Some(z) = f.insts.get(wz_ir::InstId::new(zm.def).index()) else {
        return false;
    };
    if z.op != Opcode::ZExt {
        return false;
    }
    let Some(&e_raw) = f.inst_raw_operands(z).first() else {
        return false;
    };
    let elem = ValueId::new(e_raw);
    if f.value_type(elem) != Some(elem_ty) {
        return false;
    }
    let bit = 1u8 << lane_idx;
    if (*found_mask & bit) != 0 {
        return false;
    }
    match *common_elem {
        Some(prev) if prev != elem => return false,
        None => *common_elem = Some(elem),
        _ => {}
    }
    *found_mask |= bit;
    true
}

/// Recognizes an `I64` packed uniform splat of a single `elem_ty` SSA value
/// (`Or` tree of `ZExt(elem, I64) << (k * elem_bits)` covering all 64 bits).
fn match_packed_i64_uniform_splat(
    f: &wz_ir::Function,
    val: ValueId,
    elem_ty: TypeId,
) -> Option<ValueId> {
    let (elem_bits, full_mask) = match elem_ty {
        TypeId::I32 => (32u128, 0b0000_0011u8),
        TypeId::I16 => (16u128, 0b0000_1111u8),
        _ => return None,
    };
    let mut found_mask = 0u8;
    let mut common_elem = None;
    if collect_uniform_packed_i64_lanes(
        f,
        val,
        elem_ty,
        elem_bits,
        &mut found_mask,
        &mut common_elem,
        8,
    ) && found_mask == full_mask
    {
        common_elem
    } else {
        None
    }
}

fn lane_match_shape(elem_ty: TypeId) -> Option<(LaneType, u32, u32, u32, TypeId, &'static str, (&'static str, &'static str))> {
    match elem_ty {
        TypeId::I32 => Some((LaneType::I32, 4, 32, 3, TypeId::V128_I32, "s", ("4s", "2s"))),
        TypeId::I16 => Some((LaneType::I16, 2, 16, 7, TypeId::V128_I16, "h", ("8h", "4h"))),
        _ => None,
    }
}

/// Matches a lane of width `elem_ty` at byte offset `sub_byte` within a non-volatile
/// `Opcode::Load` instruction `load_iid` of size `load_bytes`, without speculatively
/// widening any stack/param/unknown load.
fn match_aarch64_lane_src_from_load(
    f: &wz_ir::Function,
    m: Option<&wz_ir::Module>,
    ext_rodata: Option<ExtRodataReader<'_>>,
    load_iid: wz_ir::InstId,
    load_inst: &wz_ir::Inst,
    load_bytes: i64,
    sub_byte: i64,
    elem_ty: TypeId,
    depth: u8,
) -> Option<(MatchedLaneSrc, u32)> {
    if depth == 0 || load_inst.op != Opcode::Load || load_inst.flags.contains(InstFlags::VOLATILE) {
        return None;
    }
    let (_, elem_bytes, _, max_lane, _, _, _) = lane_match_shape(elem_ty)?;
    let elem_bytes_i64 = i64::from(elem_bytes);
    if sub_byte < 0
        || sub_byte % elem_bytes_i64 != 0
        || sub_byte.checked_add(elem_bytes_i64)? > load_bytes
    {
        return None;
    }
    let ptr_v = ValueId::new(*f.inst_raw_operands(load_inst).first()?);
    let (root, _, load_off) = match_ptr_root_and_const_offset(f, ptr_v, depth - 1)?;
    let lane_off = load_off.checked_add(sub_byte)?;

    // 1. Same-block stack-slot store-to-load forwarding (zero widening, no STLF stall).
    if let PtrRoot::Slot(slot_raw) = root
        && let Some((sv_id, delta)) =
            find_same_block_slot_store(f, load_iid, slot_raw, load_off, load_bytes)
        && delta >= 0
    {
        let sv_ty = f.value_type(sv_id)?;
        let byte_pos = delta.checked_add(sub_byte)?;
        if sv_ty.vec_info().is_some_and(|(w, _, _)| w == VecWidth::V128)
            && byte_pos % elem_bytes_i64 == 0
        {
            let idx = u32::try_from(byte_pos / elem_bytes_i64).ok()?;
            if idx <= max_lane {
                return Some((MatchedLaneSrc::Vec(sv_id), idx));
            }
        } else if sv_ty == TypeId::I64
            && delta.checked_add(load_bytes)? <= 8
            && byte_pos % elem_bytes_i64 == 0
            && let Some(inner_v128) = unwrap_v128_extract_lane0(f, sv_id)
        {
            let idx = u32::try_from(byte_pos / elem_bytes_i64).ok()?;
            if idx <= max_lane {
                return Some((MatchedLaneSrc::Vec(inner_v128), idx));
            }
        } else if sv_ty == elem_ty && delta == 0 && sub_byte == 0 && load_bytes == elem_bytes_i64 {
            return match_aarch64_lane_src_from_ssa_depth(
                f,
                m,
                ext_rodata,
                sv_id,
                elem_ty,
                depth - 1,
            );
        } else if let Some(sv_bits) = sv_ty.int_bits()
            && (sv_bits == 32 || sv_bits == 64)
            && delta.checked_add(load_bytes)? <= i64::from(sv_bits / 8)
            && depth > 1
            && let Some(sm) = f.value_meta(sv_id)
            && !sm.flags.contains(wz_ir::ValueFlags::IS_PARAM)
            && let Some(si) = f.insts.get(wz_ir::InstId::new(sm.def).index())
            && si.op == Opcode::Load
        {
            return match_aarch64_lane_src_from_load(
                f,
                m,
                ext_rodata,
                wz_ir::InstId::new(sm.def),
                si,
                i64::from(sv_bits / 8),
                byte_pos,
                elem_ty,
                depth - 1,
            );
        }
    }

    // 2. Reuse an already-present same-block `Load(V128)` covering this lane.
    let is_immutable_global = matches!(root, PtrRoot::GlobalData(did)
        if m.and_then(|mod_| mod_.data_object(did))
            .is_some_and(|obj| {
                is_immutable_rodata_object(obj)
                    && lane_off >= 0
                    && lane_off
                        .checked_add(elem_bytes_i64)
                        .is_some_and(|end| (end as usize) <= obj.bytes.len())
            }));
    if let Some(hit) = find_same_block_v128_load(
        f,
        load_iid,
        root,
        lane_off,
        elem_bytes_i64,
        is_immutable_global,
    ) {
        return Some((MatchedLaneSrc::Vec(hit.0), hit.1));
    }

    // 3. Strictly bounds-checked immutable global `Rodata` `DataObject` -> hoisted `ConstVec`.
    if let PtrRoot::GlobalData(did) = root
        && let Some(module) = m
        && let Some(hit) = match_global_const_v128_window(
            module,
            did,
            lane_off,
            elem_bytes_i64,
            elem_ty,
            ext_rodata,
        )
    {
        return Some(hit);
    }
    None
}

fn match_aarch64_lane_src_from_i64_subbyte(
    f: &wz_ir::Function,
    m: Option<&wz_ir::Module>,
    ext_rodata: Option<ExtRodataReader<'_>>,
    val_i64: ValueId,
    sub_byte: i64,
    elem_ty: TypeId,
    depth: u8,
) -> Option<(MatchedLaneSrc, u32)> {
    if depth == 0 {
        return None;
    }
    let (_, elem_bytes, _, max_lane, _, _, _) = lane_match_shape(elem_ty)?;
    let elem_bytes_i64 = i64::from(elem_bytes);
    if sub_byte < 0
        || sub_byte % elem_bytes_i64 != 0
        || sub_byte.checked_add(elem_bytes_i64)? > 8
    {
        return None;
    }
    let mut cur = val_i64;
    let mut rem = depth;
    while rem > 0 {
        rem -= 1;
        let meta = f.value_meta(cur)?;
        if meta.ty != TypeId::I64 || meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
            return None;
        }
        let iid = wz_ir::InstId::new(meta.def);
        let inst = f.insts.get(iid.index())?;
        if inst.op == Opcode::Bitcast {
            cur = ValueId::new(*f.inst_raw_operands(inst).first()?);
            continue;
        }
        if inst.op == Opcode::VecExtractLane
            && let Some(&src_raw) = f.inst_raw_operands(inst).first()
            && f.value_type(ValueId::new(src_raw)) == Some(TypeId::V128_I64)
        {
            let k = u32::from(inst.aux);
            if k <= 1 {
                let idx = k * (8 / elem_bytes) + u32::try_from(sub_byte / elem_bytes_i64).ok()?;
                if idx <= max_lane {
                    return resolve_v128_lane_src_ext(
                        f,
                        m,
                        ext_rodata,
                        ValueId::new(src_raw),
                        idx,
                        elem_ty,
                        rem,
                    );
                }
            }
            return None;
        }
        if let Some(inner) = unwrap_v128_extract_lane0(f, cur) {
            let idx = u32::try_from(sub_byte / elem_bytes_i64).ok()?;
            if idx <= max_lane {
                return resolve_v128_lane_src_ext(f, m, ext_rodata, inner, idx, elem_ty, rem);
            }
            return None;
        }
        if inst.op == Opcode::Load {
            return match_aarch64_lane_src_from_load(
                f,
                m,
                ext_rodata,
                iid,
                inst,
                8,
                sub_byte,
                elem_ty,
                rem,
            );
        }
        if let Some(splat_s) = match_packed_i64_uniform_splat(f, cur, elem_ty) {
            return match_aarch64_lane_src_from_ssa_depth(
                f,
                m,
                ext_rodata,
                splat_s,
                elem_ty,
                rem,
            );
        }
        return None;
    }
    None
}

/// Peels `Bitcast`, `VecInsertLane`, and `VecSplat` wrappers around `(v, idx)` so lane
/// consumers (`VecExtractLane`, `VecShuffle`, `dup`, indexed `mul`/`mla`/`sqdmulh`)
/// bypass intermediate `VecInsertLane(zero, Load(I64, rodata + off), 0)` packing and share
/// a single hoisted `GlobalConstVec` or existing `V128` load.
#[cfg(test)]
fn resolve_v128_lane_src(
    f: &wz_ir::Function,
    m: Option<&wz_ir::Module>,
    v: ValueId,
    idx: u32,
    elem_ty: TypeId,
    depth: u8,
) -> Option<(MatchedLaneSrc, u32)> {
    resolve_v128_lane_src_ext(f, m, None, v, idx, elem_ty, depth)
}

fn resolve_v128_lane_src_ext(
    f: &wz_ir::Function,
    m: Option<&wz_ir::Module>,
    ext_rodata: Option<ExtRodataReader<'_>>,
    v: ValueId,
    idx: u32,
    elem_ty: TypeId,
    depth: u8,
) -> Option<(MatchedLaneSrc, u32)> {
    let (_, elem_bytes, _, max_lane, expected_vty, _, _) = lane_match_shape(elem_ty)?;
    if idx > max_lane {
        return None;
    }
    let elem_bytes_i64 = i64::from(elem_bytes);
    let byte_off = i64::from(idx) * elem_bytes_i64;
    let mut cur = v;
    let mut rem = depth;
    while rem > 0 {
        rem -= 1;
        let Some(meta) = f.value_meta(cur) else {
            break;
        };
        if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
            break;
        }
        let Some(inst) = f.insts.get(wz_ir::InstId::new(meta.def).index()) else {
            break;
        };
        let ops = f.inst_raw_operands(inst);
        match inst.op {
            Opcode::Bitcast => {
                let Some(&src_raw) = ops.first() else {
                    break;
                };
                let src = ValueId::new(src_raw);
                if f.value_type(src)
                    .and_then(|t| t.vec_info())
                    .is_some_and(|(w, _, _)| w == VecWidth::V128)
                {
                    cur = src;
                    continue;
                }
                break;
            }
            Opcode::VecInsertLane if meta.ty == TypeId::V128_I64 && ops.len() >= 2 => {
                let half = i64::from(inst.aux);
                if half <= 1
                    && byte_off >= half * 8
                    && byte_off + elem_bytes_i64 <= half * 8 + 8
                {
                    let sub_byte = byte_off - half * 8;
                    if let Some(hit) = match_aarch64_lane_src_from_i64_subbyte(
                        f,
                        m,
                        ext_rodata,
                        ValueId::new(ops[1]),
                        sub_byte,
                        elem_ty,
                        rem,
                    ) {
                        return Some(hit);
                    }
                    break;
                } else if half <= 1 {
                    cur = ValueId::new(ops[0]);
                    continue;
                }
                break;
            }
            Opcode::VecInsertLane if meta.ty == expected_vty && ops.len() >= 2 => {
                if u32::from(inst.aux) == idx {
                    if let Some(hit) = match_aarch64_lane_src_from_ssa_depth(
                        f,
                        m,
                        ext_rodata,
                        ValueId::new(ops[1]),
                        elem_ty,
                        rem,
                    ) {
                        return Some(hit);
                    }
                    break;
                }
                cur = ValueId::new(ops[0]);
            }
            Opcode::VecSplat if meta.ty == expected_vty => {
                let Some(&s_raw) = ops.first() else {
                    break;
                };
                if let Some(hit) = match_aarch64_lane_src_from_ssa_depth(
                    f,
                    m,
                    ext_rodata,
                    ValueId::new(s_raw),
                    elem_ty,
                    rem,
                ) {
                    return Some(hit);
                }
                break;
            }
            _ => break,
        }
    }
    Some((MatchedLaneSrc::Vec(v), idx))
}

/// Recognizes an `I32` or `I16` scalar backed by lane `0..=3` (`.s[idx]`) or `0..=7`
/// (`.h[idx]`) of a `V128` register, a same-block slot store / `V128` load, or a strictly
/// bounds-checked immutable `Rodata` `DataObject` 16-byte window.
/// Note: `.s[0..3]` accepts all `v0..v31` registers, whereas `.h[0..7]` requires
/// `"vreg_low16"` (`v0..v15`).
#[cfg(test)]
fn match_aarch64_lane_src_from_ssa(
    f: &wz_ir::Function,
    m: Option<&wz_ir::Module>,
    scalar: ValueId,
    elem_ty: TypeId,
) -> Option<(MatchedLaneSrc, u32)> {
    match_aarch64_lane_src_from_ssa_depth(f, m, None, scalar, elem_ty, 8)
}

fn match_aarch64_lane_src_from_ssa_ext(
    f: &wz_ir::Function,
    m: Option<&wz_ir::Module>,
    ext_rodata: Option<ExtRodataReader<'_>>,
    scalar: ValueId,
    elem_ty: TypeId,
) -> Option<(MatchedLaneSrc, u32)> {
    match_aarch64_lane_src_from_ssa_depth(f, m, ext_rodata, scalar, elem_ty, 8)
}

fn match_aarch64_lane_src_from_ssa_depth(
    f: &wz_ir::Function,
    m: Option<&wz_ir::Module>,
    ext_rodata: Option<ExtRodataReader<'_>>,
    scalar: ValueId,
    elem_ty: TypeId,
    depth: u8,
) -> Option<(MatchedLaneSrc, u32)> {
    if depth == 0 {
        return None;
    }
    let (expected_lane, elem_bytes, elem_bits, max_lane, _, _, _) = lane_match_shape(elem_ty)?;
    let meta = f.value_meta(scalar)?;
    if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
        return None;
    }
    let iid = wz_ir::InstId::new(meta.def);
    let inst = f.insts.get(iid.index())?;
    let ops = f.inst_raw_operands(inst);
    match inst.op {
        Opcode::Bitcast => {
            let src = ValueId::new(*ops.first()?);
            match_aarch64_lane_src_from_ssa_depth(f, m, ext_rodata, src, elem_ty, depth - 1)
        }
        Opcode::VecExtractLane if meta.ty == elem_ty => {
            let src = ValueId::new(*ops.first()?);
            let idx = u32::from(inst.aux);
            let src_ty = f.value_type(src)?;
            if matches!(src_ty.vec_info(), Some((VecWidth::V128, lane, _)) if lane == expected_lane)
                && idx <= max_lane
            {
                resolve_v128_lane_src_ext(f, m, ext_rodata, src, idx, elem_ty, depth - 1)
            } else {
                None
            }
        }
        Opcode::Trunc if meta.ty == elem_ty => {
            let src = ValueId::new(*ops.first()?);
            let sm = f.value_meta(src)?;
            if sm.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
                return None;
            }
            let src_bits = u32::from(sm.ty.int_bits()?);
            if src_bits <= elem_bits || src_bits > 64 || src_bits % elem_bits != 0 {
                return None;
            }
            let si = f.insts.get(wz_ir::InstId::new(sm.def).index())?;
            let (mut base, shift_bits) = if matches!(si.op, Opcode::LShr | Opcode::AShr) {
                let [base_raw, sh_raw] = f.inst_raw_operands(si) else {
                    return None;
                };
                let sh = u32::try_from(eval_ssa_const_u128(f, ValueId::new(*sh_raw), 4)?).ok()?;
                if sh >= src_bits || sh % elem_bits != 0 {
                    return None;
                }
                (ValueId::new(*base_raw), sh)
            } else {
                (src, 0)
            };
            let sub_lane = shift_bits / elem_bits;
            let mut bm = f.value_meta(base)?;
            for _ in 0..4 {
                if bm.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
                    return None;
                }
                let bi_tmp = f.insts.get(wz_ir::InstId::new(bm.def).index())?;
                if bi_tmp.op == Opcode::Bitcast
                    && let Some(&next_raw) = f.inst_raw_operands(bi_tmp).first()
                    && f.value_type(ValueId::new(next_raw)) == Some(sm.ty)
                {
                    base = ValueId::new(next_raw);
                    bm = f.value_meta(base)?;
                } else {
                    break;
                }
            }
            if bm.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
                return None;
            }
            let biid = wz_ir::InstId::new(bm.def);
            let bi = f.insts.get(biid.index())?;
            if bi.op == Opcode::VecExtractLane {
                let v = ValueId::new(*f.inst_raw_operands(bi).first()?);
                let k = u32::from(bi.aux);
                let (w, lane, lanes) = f.value_type(v)?.vec_info()?;
                if w == VecWidth::V128
                    && u32::from(lane.bytes()) * 8 == src_bits
                    && k < u32::from(lanes)
                {
                    let idx = k * (src_bits / elem_bits) + sub_lane;
                    if idx <= max_lane {
                        return resolve_v128_lane_src_ext(
                            f,
                            m,
                            ext_rodata,
                            v,
                            idx,
                            elem_ty,
                            depth - 1,
                        );
                    }
                }
            } else if bi.op == Opcode::Load && bm.ty == sm.ty {
                return match_aarch64_lane_src_from_load(
                    f,
                    m,
                    ext_rodata,
                    biid,
                    bi,
                    i64::from(src_bits / 8),
                    i64::from(shift_bits / 8),
                    elem_ty,
                    depth - 1,
                );
            }
            None
        }
        Opcode::Load if meta.ty == elem_ty => match_aarch64_lane_src_from_load(
            f,
            m,
            ext_rodata,
            iid,
            inst,
            i64::from(elem_bytes),
            0,
            elem_ty,
            depth,
        ),
        _ => None,
    }
}

#[cfg(test)]
fn match_aarch64_lane_src_from_v128_splat(
    f: &wz_ir::Function,
    m: Option<&wz_ir::Module>,
    vec_val: ValueId,
    elem_ty: TypeId,
    low64_only: bool,
) -> Option<(MatchedLaneSrc, u32)> {
    match_aarch64_lane_src_from_v128_splat_ext(f, m, None, vec_val, elem_ty, low64_only)
}

fn match_aarch64_lane_src_from_v128_splat_ext(
    f: &wz_ir::Function,
    m: Option<&wz_ir::Module>,
    ext_rodata: Option<ExtRodataReader<'_>>,
    vec_val: ValueId,
    elem_ty: TypeId,
    low64_only: bool,
) -> Option<(MatchedLaneSrc, u32)> {
    let (_, _, _, max_lane, expected_vty, elem_suffix, arr_pair) = lane_match_shape(elem_ty)?;
    let expected_lanes = max_lane + 1;
    let check_len = if low64_only {
        (expected_lanes / 2) as usize
    } else {
        expected_lanes as usize
    };
    let mut cur = vec_val;
    for _ in 0..6 {
        let meta = f.value_meta(cur)?;
        if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
            return None;
        }
        let iid = wz_ir::InstId::new(meta.def);
        let inst = f.insts.get(iid.index())?;
        let ops = f.inst_raw_operands(inst);
        match inst.op {
            Opcode::Bitcast => {
                cur = ValueId::new(*ops.first()?);
            }
            Opcode::VecSplat if meta.ty == expected_vty => {
                let s = ValueId::new(*ops.first()?);
                return match_aarch64_lane_src_from_ssa_ext(f, m, ext_rodata, s, elem_ty);
            }
            Opcode::VecInsertLane
                if low64_only && meta.ty == TypeId::V128_I64 && inst.aux == 0 && ops.len() >= 2 =>
            {
                let s64 = ValueId::new(ops[1]);
                if let Some(splat_s) = match_packed_i64_uniform_splat(f, s64, elem_ty) {
                    return match_aarch64_lane_src_from_ssa_ext(f, m, ext_rodata, splat_s, elem_ty);
                }
                if let Some(inner) = unwrap_v128_extract_lane0(f, s64) {
                    cur = inner;
                    continue;
                }
                return None;
            }
            Opcode::VecShuffle if meta.ty == expected_vty => {
                let mask = f.aux_shuffles.get(inst.aux as usize)?.as_slice();
                let &first = mask.first()?;
                if mask.len() == expected_lanes as usize
                    && u32::from(first) < expected_lanes * 2
                    && mask[1..check_len].iter().all(|&x| x == first)
                    && ops.len() >= 2
                {
                    let (src_v, lane_idx) = if u32::from(first) < expected_lanes {
                        (ValueId::new(ops[0]), u32::from(first))
                    } else {
                        (ValueId::new(ops[1]), u32::from(first) - expected_lanes)
                    };
                    if f.value_type(src_v)
                        .and_then(|t| t.vec_info())
                        .is_some_and(|(w, _, _)| w == VecWidth::V128)
                    {
                        return resolve_v128_lane_src_ext(
                            f,
                            m,
                            ext_rodata,
                            src_v,
                            lane_idx,
                            elem_ty,
                            8,
                        );
                    }
                }
                return None;
            }
            Opcode::InlineAsm if meta.ty == expected_vty => {
                if let Some((src_v, lane_idx)) = match_dup_elem_inline_asm(
                    f,
                    inst,
                    arr_pair,
                    elem_suffix,
                    max_lane,
                    low64_only,
                ) {
                    return resolve_v128_lane_src_ext(
                        f,
                        m,
                        ext_rodata,
                        src_v,
                        lane_idx,
                        elem_ty,
                        8,
                    );
                }
                return None;
            }
            Opcode::Load if meta.ty == expected_vty && !inst.flags.contains(InstFlags::VOLATILE) => {
                let ptr_v = ValueId::new(*ops.first()?);
                let (slot_raw, load_off) = match_slot_and_const_offset(f, ptr_v, 5)?;
                let (sv_id, delta) = find_same_block_slot_store(f, iid, slot_raw, load_off, 16)?;
                if delta == 0
                    && f.value_type(sv_id)
                        .and_then(|t| t.vec_info())
                        .is_some_and(|(w, _, _)| w == VecWidth::V128)
                {
                    cur = sv_id;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

#[cfg(test)]
fn match_aarch64_lane_src_from_rec(
    f: &wz_ir::Function,
    m: Option<&wz_ir::Module>,
    rec: &RecoveredVec64,
    elem_ty: TypeId,
) -> Option<(MatchedLaneSrc, u32)> {
    match_aarch64_lane_src_from_rec_ext(f, m, None, rec, elem_ty)
}

fn match_aarch64_lane_src_from_rec_ext(
    f: &wz_ir::Function,
    m: Option<&wz_ir::Module>,
    ext_rodata: Option<ExtRodataReader<'_>>,
    rec: &RecoveredVec64,
    elem_ty: TypeId,
) -> Option<(MatchedLaneSrc, u32)> {
    match *rec {
        RecoveredVec64::Splat(s) => match_aarch64_lane_src_from_ssa_ext(f, m, ext_rodata, s, elem_ty),
        RecoveredVec64::V128(v) => {
            match_aarch64_lane_src_from_v128_splat_ext(f, m, ext_rodata, v, elem_ty, true)
        }
        RecoveredVec64::Ssa(src_i64) => {
            if let Some(inner) = unwrap_v128_extract_lane0(f, src_i64) {
                return match_aarch64_lane_src_from_v128_splat_ext(
                    f,
                    m,
                    ext_rodata,
                    inner,
                    elem_ty,
                    true,
                );
            }
            let splat_s = match_packed_i64_uniform_splat(f, src_i64, elem_ty)?;
            match_aarch64_lane_src_from_ssa_ext(f, m, ext_rodata, splat_s, elem_ty)
        }
        RecoveredVec64::Const(_) => None,
    }
}

fn match_aarch64_lane_src_from_wz_val(
    bx: &WzBuilder<'_, '_>,
    val: WzValue,
    shape: SimdShape<'_>,
    elem_ty: TypeId,
) -> Option<(MatchedLaneSrc, u32)> {
    if shape.elem_ir != elem_ty {
        return None;
    }
    let (_, elem_bytes, elem_bits, _, _, _, _) = lane_match_shape(elem_ty)?;
    let low64_only = shape.total_bytes() == 8;
    let st = bx.cx().state.borrow();
    let f = st.module.defined_func(bx.func)?;
    let m = Some(&st.module);
    let read_ext_rodata = |did: DataId, load_off: i64, eb: i64, lane_ty: TypeId| {
        let def_id = st.rodata_static_def.get(&did).copied()?;
        let (bytes, idx) = crate::cx::read_verified_rodata_v128_window(
            bx.cx().tcx,
            def_id,
            load_off,
            eb,
            st.module.target.pointer_bytes() as u64,
        )?;
        Some((MatchedLaneSrc::GlobalConstVec { bytes, lane_ty }, idx))
    };
    let ext_rodata: Option<ExtRodataReader<'_>> = Some(&read_ext_rodata);
    match val {
        WzValue::Ssa { val: vid, .. } => {
            let vty = f.value_type(vid)?;
            if vty.vec_info().is_some_and(|(w, _, _)| w == VecWidth::V128) {
                match_aarch64_lane_src_from_v128_splat_ext(f, m, ext_rodata, vid, elem_ty, low64_only)
            } else if low64_only && vty == TypeId::I64 {
                if let Some(inner) = unwrap_v128_extract_lane0(f, vid) {
                    return match_aarch64_lane_src_from_v128_splat_ext(
                        f,
                        m,
                        ext_rodata,
                        inner,
                        elem_ty,
                        true,
                    );
                }
                let splat_s = match_packed_i64_uniform_splat(f, vid, elem_ty)?;
                match_aarch64_lane_src_from_ssa_ext(f, m, ext_rodata, splat_s, elem_ty)
            } else {
                None
            }
        }
        WzValue::Agg(aid) if low64_only => {
            let expected_lanes = (8 / elem_bytes) as usize;
            if shape.lanes as usize != expected_lanes {
                return None;
            }
            let elems = &st.agg_vals[aid.0 as usize].elems;
            if elems.len() != expected_lanes {
                return None;
            }
            let mut ssa_lanes = [ValueId::INVALID; 4];
            for (dst, &e) in ssa_lanes[..expected_lanes].iter_mut().zip(elems.iter()) {
                let WzValue::Ssa { val: v, .. } = e else {
                    return None;
                };
                *dst = v;
            }
            let rec = recover_packed_i64_or_splat(f, &ssa_lanes[..expected_lanes], elem_bits)?;
            match_aarch64_lane_src_from_rec_ext(f, m, ext_rodata, &rec, elem_ty)
        }
        _ => None,
    }
}

fn materialize_matched_lane_src(bx: &mut WzBuilder<'_, '_>, src: MatchedLaneSrc) -> ValueId {
    match src {
        MatchedLaneSrc::Vec(v) => v,
        MatchedLaneSrc::GlobalConstVec { bytes, lane_ty } => {
            let vty = if lane_ty == TypeId::I16 {
                TypeId::V128_I16
            } else {
                TypeId::V128_I32
            };
            let mut buf = [0u8; 64];
            buf[..16].copy_from_slice(&bytes);
            bx.cx().state.borrow_mut().materialize_hoisted_const(
                bx.func,
                crate::cx::HoistedConstKey::Vec(vty, Box::new((buf, 16))),
            )
        }
    }
}

#[cfg(test)]
fn match_aarch64_i32_lane_from_v128_splat(
    f: &wz_ir::Function,
    vec_val: ValueId,
) -> Option<(ValueId, u32)> {
    match match_aarch64_lane_src_from_v128_splat(f, None, vec_val, TypeId::I32, false)? {
        (MatchedLaneSrc::Vec(v), idx) => Some((v, idx)),
        _ => None,
    }
}

#[cfg(test)]
fn match_aarch64_i32_lane_from_rec(
    f: &wz_ir::Function,
    rec: &RecoveredVec64,
) -> Option<(ValueId, u32)> {
    match match_aarch64_lane_src_from_rec(f, None, rec, TypeId::I32)? {
        (MatchedLaneSrc::Vec(v), idx) => Some((v, idx)),
        _ => None,
    }
}

fn try_emit_aarch64_v128_mla_mls_indexed<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    acc: WzValue,
    prod: WzValue,
    vty: TypeId,
    is_sub: bool,
) -> Option<WzValue> {
    let (elem_ty, arr, elem_suffix, max_lane, indexed_constraint) = match vty {
        TypeId::V128_I32 => (TypeId::I32, "4s", "s", 3u32, "vreg"),
        TypeId::V128_I16 => (TypeId::I16, "8h", "h", 7u32, "vreg_low16"),
        _ => return None,
    };
    let WzValue::Ssa { val: mv, .. } = prod else {
        return None;
    };
    let (vec_b, lane_src, idx) = {
        let st = bx.cx().state.borrow();
        let f = st.module.defined_func(bx.func)?;
        let m = Some(&st.module);
        let read_ext_rodata = |did: DataId, load_off: i64, eb: i64, lane_ty: TypeId| {
            let def_id = st.rodata_static_def.get(&did).copied()?;
            let (bytes, idx) = crate::cx::read_verified_rodata_v128_window(
                bx.cx().tcx,
                def_id,
                load_off,
                eb,
                st.module.target.pointer_bytes() as u64,
            )?;
            Some((MatchedLaneSrc::GlobalConstVec { bytes, lane_ty }, idx))
        };
        let ext_rodata: Option<ExtRodataReader<'_>> = Some(&read_ext_rodata);
        let meta = f.value_meta(mv)?;
        if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) || meta.ty != vty {
            return None;
        }
        let inst = f.insts.get(wz_ir::InstId::new(meta.def).index())?;
        if let Some((vb, vsrc, i)) =
            match_mul_indexed_inline_asm(f, inst, arr, elem_suffix, max_lane)
            && f.value_type(vb) == Some(vty)
        {
            let (src, idx) = resolve_v128_lane_src_ext(f, m, ext_rodata, vsrc, i, elem_ty, 8)
                .unwrap_or((MatchedLaneSrc::Vec(vsrc), i));
            (vb, src, idx)
        } else if inst.op == Opcode::Mul {
            let [a_raw, b_raw] = f.inst_raw_operands(inst) else {
                return None;
            };
            let va = ValueId::new(*a_raw);
            let vb = ValueId::new(*b_raw);
            if let Some((src, i)) =
                match_aarch64_lane_src_from_v128_splat_ext(f, m, ext_rodata, vb, elem_ty, false)
            {
                (va, src, i)
            } else if let Some((src, i)) =
                match_aarch64_lane_src_from_v128_splat_ext(f, m, ext_rodata, va, elem_ty, false)
            {
                (vb, src, i)
            } else {
                return None;
            }
        } else {
            return None;
        }
    };
    let acc_v = bx.ensure_scalar(acc, vty);
    let vec_src = materialize_matched_lane_src(bx, lane_src);
    let mnem = if is_sub { "mls" } else { "mla" };
    let asm_data = AsmData {
        template: format!("{mnem} {{0:v}}.{arr}, {{1:v}}.{arr}, {{2:v}}.{elem_suffix}[{idx}]"),
        operands: vec![
            AsmOperandKind::InOut {
                constraint: "vreg".to_owned(),
                in_value: acc_v,
                out_ty: vty,
            },
            AsmOperandKind::In {
                constraint: "vreg".to_owned(),
                value: vec_b,
            },
            AsmOperandKind::In {
                constraint: indexed_constraint.to_owned(),
                value: vec_src,
            },
        ],
        clobbers: Vec::new(),
        options: pure_asm_opts(),
    };
    bx.emit_inline_asm(vty, asm_data).map(|res| bx.ssa(res, vty))
}

fn try_emit_aarch64_softvec_mla_mls<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    acc: WzValue,
    prod: WzValue,
    shape: SimdShape<'tcx>,
    arr: &str,
    elem_bits: u32,
    is_sub: bool,
) -> Option<WzValue> {
    let (_, _, vty_128) = aarch64_vec64_shape_info(shape)?;
    let indexed_info = match arr {
        "2s" => Some((TypeId::I32, "s", 3u32, "vreg")),
        "4h" => Some((TypeId::I16, "h", 7u32, "vreg_low16")),
        _ => None,
    };
    enum SoftVecMlaMatch {
        Indexed {
            vec_b: RecoveredVec64,
            lane_src: MatchedLaneSrc,
            idx: u32,
            elem_suffix: &'static str,
            constraint: &'static str,
        },
        VecReg {
            rec_b: RecoveredVec64,
            rec_c: RecoveredVec64,
        },
    }
    let matched = {
        let st = bx.cx().state.borrow();
        let f = st.module.defined_func(bx.func)?;
        let m = Some(&st.module);
        let read_ext_rodata = |did: DataId, load_off: i64, eb: i64, lane_ty: TypeId| {
            let def_id = st.rodata_static_def.get(&did).copied()?;
            let (bytes, idx) = crate::cx::read_verified_rodata_v128_window(
                bx.cx().tcx,
                def_id,
                load_off,
                eb,
                st.module.target.pointer_bytes() as u64,
            )?;
            Some((MatchedLaneSrc::GlobalConstVec { bytes, lane_ty }, idx))
        };
        let ext_rodata: Option<ExtRodataReader<'_>> = Some(&read_ext_rodata);
        let pre_indexed = if let (WzValue::Ssa { val: mv, .. }, Some((elem_ty, elem_suffix, max_lane, constraint))) =
            (prod, indexed_info)
            && let Some(inner) = unwrap_v128_extract_lane0(f, mv)
            && let Some(im) = f.value_meta(inner)
            && !im.flags.contains(wz_ir::ValueFlags::IS_PARAM)
            && im.ty == vty_128
            && let Some(inst) = f.insts.get(wz_ir::InstId::new(im.def).index())
            && let Some((vb, vsrc, i)) =
                match_mul_indexed_inline_asm(f, inst, arr, elem_suffix, max_lane)
        {
            let (lane_src, idx) = resolve_v128_lane_src_ext(f, m, ext_rodata, vsrc, i, elem_ty, 8)
                .unwrap_or((MatchedLaneSrc::Vec(vsrc), i));
            Some(SoftVecMlaMatch::Indexed {
                vec_b: RecoveredVec64::V128(vb),
                lane_src,
                idx,
                elem_suffix,
                constraint,
            })
        } else {
            None
        };
        if let Some(m_hit) = pre_indexed {
            m_hit
        } else {
            let (rb, rc) = match prod {
                WzValue::Agg(aid) => {
                    let elems = &st.agg_vals[aid.0 as usize].elems;
                    if elems.len() != shape.lanes as usize {
                        return None;
                    }
                    let mut ssa_lanes = Vec::with_capacity(elems.len());
                    for &e in elems {
                        let WzValue::Ssa { val: mv, .. } = e else {
                            return None;
                        };
                        ssa_lanes.push(mv);
                    }
                    let mut lhs_lanes = Vec::with_capacity(ssa_lanes.len());
                    let mut rhs_lanes = Vec::with_capacity(ssa_lanes.len());
                    let mut all_mul = true;
                    for &mv in &ssa_lanes {
                        let Some(meta) = f.value_meta(mv) else {
                            all_mul = false;
                            break;
                        };
                        if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM)
                            || meta.ty != shape.elem_ir
                        {
                            all_mul = false;
                            break;
                        }
                        let Some(inst) = f.insts.get(wz_ir::InstId::new(meta.def).index()) else {
                            all_mul = false;
                            break;
                        };
                        if inst.op != Opcode::Mul {
                            all_mul = false;
                            break;
                        }
                        let [a_raw, b_raw] = f.inst_raw_operands(inst) else {
                            all_mul = false;
                            break;
                        };
                        lhs_lanes.push(ValueId::new(*a_raw));
                        rhs_lanes.push(ValueId::new(*b_raw));
                    }
                    if all_mul {
                        (
                            recover_packed_i64_or_splat(f, &lhs_lanes, elem_bits)?,
                            recover_packed_i64_or_splat(f, &rhs_lanes, elem_bits)?,
                        )
                    } else {
                        let RecoveredVec64::Ssa(mv) =
                            recover_packed_i64_or_splat(f, &ssa_lanes, elem_bits)?
                        else {
                            return None;
                        };
                        match_aarch64_vec64_mul_from_v128(f, mv, vty_128, shape.lanes, elem_bits)?
                    }
                }
                WzValue::Ssa { val: mv, .. } => {
                    match_aarch64_vec64_mul_from_v128(f, mv, vty_128, shape.lanes, elem_bits)?
                }
                _ => return None,
            };
            if let Some((elem_ty, elem_suffix, _, constraint)) = indexed_info
                && let Some((vec_b, lane_src, idx)) =
                    match_aarch64_lane_src_from_rec_ext(f, m, ext_rodata, &rc, elem_ty)
                        .map(|(src, i)| (rb, src, i))
                        .or_else(|| {
                            match_aarch64_lane_src_from_rec_ext(f, m, ext_rodata, &rb, elem_ty)
                                .map(|(src, i)| (rc, src, i))
                        })
            {
                SoftVecMlaMatch::Indexed {
                    vec_b,
                    lane_src,
                    idx,
                    elem_suffix,
                    constraint,
                }
            } else {
                SoftVecMlaMatch::VecReg {
                    rec_b: rb,
                    rec_c: rc,
                }
            }
        }
    };
    let va = pack_aarch64_vec64_to_v128(bx, acc, shape, vty_128);
    let mnem = if is_sub { "mls" } else { "mla" };
    let (template, vb, vc, op2_constraint) = match matched {
        SoftVecMlaMatch::Indexed {
            vec_b,
            lane_src,
            idx,
            elem_suffix,
            constraint,
        } => {
            let vb = materialize_recovered_vec64_v128(bx, vec_b, shape, vty_128);
            let vc = materialize_matched_lane_src(bx, lane_src);
            (
                format!("{mnem} {{0:v}}.{arr}, {{1:v}}.{arr}, {{2:v}}.{elem_suffix}[{idx}]"),
                vb,
                vc,
                constraint,
            )
        }
        SoftVecMlaMatch::VecReg { rec_b, rec_c } => {
            let vb = materialize_recovered_vec64_v128(bx, rec_b, shape, vty_128);
            let vc = materialize_recovered_vec64_v128(bx, rec_c, shape, vty_128);
            (
                format!("{mnem} {{0:v}}.{arr}, {{1:v}}.{arr}, {{2:v}}.{arr}"),
                vb,
                vc,
                "vreg",
            )
        }
    };
    let asm_data = AsmData {
        template,
        operands: vec![
            AsmOperandKind::InOut {
                constraint: "vreg".to_owned(),
                in_value: va,
                out_ty: vty_128,
            },
            AsmOperandKind::In {
                constraint: "vreg".to_owned(),
                value: vb,
            },
            AsmOperandKind::In {
                constraint: op2_constraint.to_owned(),
                value: vc,
            },
        ],
        clobbers: Vec::new(),
        options: pure_asm_opts(),
    };
    bx.emit_inline_asm(vty_128, asm_data)
        .map(|res| wrap_v128_low64(bx, res, shape.wz_ty))
}

fn lower_simd_cast<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    name: &str,
    val: WzValue,
    in_shape: SimdShape<'tcx>,
    out_shape: SimdShape<'tcx>,
) -> WzValue {
    // Fast AArch64 NEON narrowing cast (`V128` -> 64-bit `SoftVec`):
    // fuse `simd_cast(simd_shr(v, splat(imm)))` into 1-instruction `shrn`,
    // otherwise emit `xtn`, both outputting `TypeId::I64` directly via `fmov`.
    if bx.cx().target.arch == wz_target::Arch::AArch64
        && !in_shape.elem_is_float
        && !in_shape.elem_is_ptr
        && !out_shape.elem_is_float
        && !out_shape.elem_is_ptr
        && out_shape.total_bytes() == 8
        && in_shape.lanes == out_shape.lanes
        && let Some(in_vty) = in_shape.native_vec_ty()
        && let Some((dst_arr, src_arr, out_bits)) = match (in_vty, out_shape.elem_ir) {
            (TypeId::V128_I16, TypeId::I8) => Some(("8b", "8h", 8u64)),
            (TypeId::V128_I32, TypeId::I16) => Some(("4h", "4s", 16u64)),
            (TypeId::V128_I64, TypeId::I32) => Some(("2s", "2d", 32u64)),
            _ => None,
        }
    {
        let va = bx.ensure_scalar(val, in_vty);
        let (template, in_val) =
            if let Some((src_vec, shift)) = match_shr_const_splat(bx, va, in_vty, out_bits) {
                (
                    format!("shrn {{0:v}}.{dst_arr}, {{1:v}}.{src_arr}, #{shift}"),
                    src_vec,
                )
            } else {
                (format!("xtn {{0:v}}.{dst_arr}, {{1:v}}.{src_arr}"), va)
            };
        let asm_data = AsmData {
            template,
            operands: vec![
                AsmOperandKind::LateOut {
                    constraint: "vreg".to_owned(),
                    ty: TypeId::I64,
                },
                AsmOperandKind::In {
                    constraint: "vreg".to_owned(),
                    value: in_val,
                },
            ],
            clobbers: Vec::new(),
            options: AsmOptions {
                pure_asm: true,
                nomem: true,
                nostack: true,
                preserves_flags: true,
                ..AsmOptions::default()
            },
        };
        if let Some(low64) = bx.emit_inline_asm(TypeId::I64, asm_data) {
            return WzValue::Ssa {
                func: bx.func,
                val: low64,
                ty: out_shape.wz_ty,
            };
        }
    }

    // Fast AArch64 NEON widening cast (64-bit `SoftVec` -> `V128` via `uxtl`/`sxtl`).
    if bx.cx().target.arch == wz_target::Arch::AArch64
        && !in_shape.elem_is_float
        && !in_shape.elem_is_ptr
        && !out_shape.elem_is_float
        && !out_shape.elem_is_ptr
        && in_shape.total_bytes() == 8
        && in_shape.lanes == out_shape.lanes
        && let Some(out_vty) = out_shape.native_vec_ty()
        && let Some((dst_arr, src_arr, src_vty)) = match (in_shape.elem_ir, out_vty) {
            (TypeId::I8, TypeId::V128_I16) => Some(("8h", "8b", TypeId::V128_I8)),
            (TypeId::I16, TypeId::V128_I32) => Some(("4s", "4h", TypeId::V128_I16)),
            (TypeId::I32, TypeId::V128_I64) => Some(("2d", "2s", TypeId::V128_I32)),
            _ => None,
        }
    {
        let src_vec = pack_aarch64_vec64_to_v128(bx, val, in_shape, src_vty);
        let mnem = if in_shape.elem_signed {
            "sxtl"
        } else {
            "uxtl"
        };
        let asm_data = AsmData {
            template: format!("{mnem} {{0:v}}.{dst_arr}, {{1:v}}.{src_arr}"),
            operands: vec![
                AsmOperandKind::LateOut {
                    constraint: "vreg".to_owned(),
                    ty: out_vty,
                },
                AsmOperandKind::In {
                    constraint: "vreg".to_owned(),
                    value: src_vec,
                },
            ],
            clobbers: Vec::new(),
            options: AsmOptions {
                pure_asm: true,
                nomem: true,
                nostack: true,
                preserves_flags: true,
                ..AsmOptions::default()
            },
        };
        if let Some(wide) = bx.emit_inline_asm(out_vty, asm_data) {
            return bx.ssa(wide, out_vty);
        }
    }

    let lanes = unpack_lanes(bx, val, in_shape);
    let saturating = name == "simd_as";
    let mut out = Vec::with_capacity(lanes.len());
    for l in lanes {
        let converted = match (
            in_shape.elem_is_float,
            in_shape.elem_is_ptr,
            out_shape.elem_is_float,
            out_shape.elem_is_ptr,
        ) {
            (_, true, _, true) => l,
            (_, true, false, false) => {
                let p_i = bx.emit_inst(
                    Opcode::PtrToInt,
                    TypeId::I64,
                    &[l.raw()],
                    0,
                    InstFlags::NONE,
                );
                bx.coerce_int_width(p_i, TypeId::I64, out_shape.elem_ir, false)
            }
            (false, false, _, true) => {
                let p_i = bx.coerce_int_width(l, in_shape.elem_ir, TypeId::I64, false);
                bx.emit_inst(
                    Opcode::IntToPtr,
                    TypeId::PTR,
                    &[p_i.raw()],
                    0,
                    InstFlags::NONE,
                )
            }
            (true, false, true, false) => {
                if in_shape.elem_ir == out_shape.elem_ir {
                    l
                } else if in_shape.elem_ir.byte_size(8).unwrap_or(4)
                    < out_shape.elem_ir.byte_size(8).unwrap_or(4)
                {
                    bx.emit_inst(
                        Opcode::FPExt,
                        out_shape.elem_ir,
                        &[l.raw()],
                        0,
                        InstFlags::NONE,
                    )
                } else {
                    bx.emit_inst(
                        Opcode::FPTrunc,
                        out_shape.elem_ir,
                        &[l.raw()],
                        0,
                        InstFlags::NONE,
                    )
                }
            }
            (false, false, true, false) => {
                let op = if in_shape.elem_signed {
                    Opcode::SIToFP
                } else {
                    Opcode::UIToFP
                };
                bx.emit_inst(op, out_shape.elem_ir, &[l.raw()], 0, InstFlags::NONE)
            }
            (true, false, false, false) => {
                if saturating {
                    let ssa_v = bx.ssa(l, in_shape.elem_ir);
                    let dst = WzType::Ir(out_shape.elem_ir);
                    let s = if out_shape.elem_signed {
                        bx.fptosi_sat(ssa_v, dst)
                    } else {
                        bx.fptoui_sat(ssa_v, dst)
                    };
                    bx.ensure_scalar(s, out_shape.elem_ir)
                } else {
                    let op = if out_shape.elem_signed {
                        Opcode::FPToSI
                    } else {
                        Opcode::FPToUI
                    };
                    bx.emit_inst(op, out_shape.elem_ir, &[l.raw()], 0, InstFlags::NONE)
                }
            }
            (false, false, false, false) => {
                bx.coerce_int_width(l, in_shape.elem_ir, out_shape.elem_ir, in_shape.elem_signed)
            }
            _ => l,
        };
        out.push(converted);
    }
    pack_lanes(bx, &out, out_shape)
}

fn lower_simd_gather<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    passthru: &[ValueId],
    ptrs: &[ValueId],
    masks: &[ValueId],
    val_shape: SimdShape<'tcx>,
    mask_shape: SimdShape<'tcx>,
) -> WzValue {
    let elem_align =
        Align::from_bytes(val_shape.elem_bytes().next_power_of_two()).unwrap_or(Align::ONE);
    let mut out = Vec::with_capacity(val_shape.lanes as usize);
    for i in 0..val_shape.lanes as usize {
        let cond = mask_lane_is_true(bx, masks[i], mask_shape.elem_ir);
        let load_bb = bx.append_sibling_block("simd_gather_load");
        let merge_bb = bx.append_sibling_block("simd_gather_merge");
        let slot = bx.alloca(Size::from_bytes(val_shape.elem_bytes()), elem_align);
        let pt_val = bx.ssa(passthru[i], val_shape.elem_ir);
        bx.store(pt_val, slot, elem_align);
        let cond_val = bx.ssa(cond, TypeId::I1);
        bx.cond_br(cond_val, load_bb, merge_bb);

        bx.switch_to_block(load_bb);
        let loaded = bx.emit_inst(
            Opcode::Load,
            val_shape.elem_ir,
            &[ptrs[i].raw(), elem_align.bytes() as u32],
            0,
            InstFlags::NONE,
        );
        let loaded_val = bx.ssa(loaded, val_shape.elem_ir);
        bx.store(loaded_val, slot, elem_align);
        bx.br(merge_bb);

        bx.switch_to_block(merge_bb);
        let res = bx.load(WzType::Ir(val_shape.elem_ir), slot, elem_align);
        out.push(bx.ensure_scalar(res, val_shape.elem_ir));
    }
    pack_lanes(bx, &out, val_shape)
}

fn lower_simd_scatter<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    vals: &[ValueId],
    ptrs: &[ValueId],
    masks: &[ValueId],
    val_shape: SimdShape<'tcx>,
    mask_shape: SimdShape<'tcx>,
) {
    let elem_align =
        Align::from_bytes(val_shape.elem_bytes().next_power_of_two()).unwrap_or(Align::ONE);
    for i in 0..val_shape.lanes as usize {
        let cond = mask_lane_is_true(bx, masks[i], mask_shape.elem_ir);
        let store_bb = bx.append_sibling_block("simd_scatter_store");
        let merge_bb = bx.append_sibling_block("simd_scatter_merge");
        let cond_val = bx.ssa(cond, TypeId::I1);
        bx.cond_br(cond_val, store_bb, merge_bb);

        bx.switch_to_block(store_bb);
        bx.emit_void_inst(
            Opcode::Store,
            &[ptrs[i].raw(), vals[i].raw(), elem_align.bytes() as u32],
            0,
            InstFlags::NONE,
        );
        bx.br(merge_bb);

        bx.switch_to_block(merge_bb);
    }
}

fn lower_simd_masked_load<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    mask_val: WzValue,
    base_ptr: WzValue,
    passthru_val: WzValue,
    mask_shape: SimdShape<'tcx>,
    val_shape: SimdShape<'tcx>,
) -> WzValue {
    let elem_align =
        Align::from_bytes(val_shape.elem_bytes().next_power_of_two()).unwrap_or(Align::ONE);
    if let (Some(m_vty), Some(v_vty)) = (mask_shape.native_vec_ty(), val_shape.native_vec_ty())
        && v_vty.vec_mask_type() == Some(m_vty)
    {
        let ptr_id = bx.ensure_scalar(base_ptr, TypeId::PTR);
        let vm = bx.ensure_scalar(mask_val, m_vty);
        let vp = bx.ensure_scalar(passthru_val, v_vty);
        let loaded = bx.emit_inst(
            Opcode::VecMaskedLoad,
            v_vty,
            &[ptr_id.raw(), vm.raw(), vp.raw(), elem_align.bytes() as u32],
            0,
            InstFlags::NONE,
        );
        return bx.ssa(loaded, v_vty);
    }

    let base_id = bx.ensure_scalar(base_ptr, TypeId::PTR);
    let passthru = unpack_lanes(bx, passthru_val, val_shape);
    let masks = unpack_lanes(bx, mask_val, mask_shape);
    let ptrs: Vec<ValueId> = (0..val_shape.lanes)
        .map(|i| {
            let off = u64::from(i) * val_shape.elem_bytes();
            if off == 0 {
                base_id
            } else {
                let off_v = bx.hoist_const_int(TypeId::I64, off);
                bx.emit_inst(
                    Opcode::PtrOffset,
                    TypeId::PTR,
                    &[base_id.raw(), off_v.raw()],
                    0,
                    InstFlags::NONE,
                )
            }
        })
        .collect();
    lower_simd_gather(bx, &passthru, &ptrs, &masks, val_shape, mask_shape)
}

fn lower_simd_masked_store<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    mask_val: WzValue,
    base_ptr: WzValue,
    data_val: WzValue,
    mask_shape: SimdShape<'tcx>,
    val_shape: SimdShape<'tcx>,
) {
    let elem_align =
        Align::from_bytes(val_shape.elem_bytes().next_power_of_two()).unwrap_or(Align::ONE);
    if let (Some(m_vty), Some(v_vty)) = (mask_shape.native_vec_ty(), val_shape.native_vec_ty())
        && v_vty.vec_mask_type() == Some(m_vty)
    {
        let ptr_id = bx.ensure_scalar(base_ptr, TypeId::PTR);
        let vm = bx.ensure_scalar(mask_val, m_vty);
        let vd = bx.ensure_scalar(data_val, v_vty);
        bx.emit_void_inst(
            Opcode::VecMaskedStore,
            &[ptr_id.raw(), vm.raw(), vd.raw(), elem_align.bytes() as u32],
            0,
            InstFlags::NONE,
        );
        return;
    }

    let base_id = bx.ensure_scalar(base_ptr, TypeId::PTR);
    let vals = unpack_lanes(bx, data_val, val_shape);
    let masks = unpack_lanes(bx, mask_val, mask_shape);
    let ptrs: Vec<ValueId> = (0..val_shape.lanes)
        .map(|i| {
            let off = u64::from(i) * val_shape.elem_bytes();
            if off == 0 {
                base_id
            } else {
                let off_v = bx.hoist_const_int(TypeId::I64, off);
                bx.emit_inst(
                    Opcode::PtrOffset,
                    TypeId::PTR,
                    &[base_id.raw(), off_v.raw()],
                    0,
                    InstFlags::NONE,
                )
            }
        })
        .collect();
    lower_simd_scatter(bx, &vals, &ptrs, &masks, val_shape, mask_shape);
}

fn extract_const_u32(bx: &WzBuilder<'_, '_>, v: WzValue) -> Option<u32> {
    bx.cx()
        .const_to_opt_u128(v, false)
        .and_then(|x| u32::try_from(x).ok())
}

fn read_bitmask_bytes_from_ptr<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    ptr_id: ValueId,
    size_bytes: u64,
) -> ValueId {
    let n = size_bytes.min(8);
    let mut acc = bx.hoist_const_int(TypeId::I64, 0);
    for b in 0..n {
        let src = if b == 0 {
            ptr_id
        } else {
            let off = bx.hoist_const_int(TypeId::I64, b);
            bx.emit_inst(
                Opcode::PtrOffset,
                TypeId::PTR,
                &[ptr_id.raw(), off.raw()],
                0,
                InstFlags::NONE,
            )
        };
        let byte = bx.emit_inst(
            Opcode::Load,
            TypeId::I8,
            &[src.raw(), 1],
            0,
            InstFlags::NONE,
        );
        let wide = bx.emit_inst(Opcode::ZExt, TypeId::I64, &[byte.raw()], 0, InstFlags::NONE);
        let shifted = if b == 0 {
            wide
        } else {
            let sh = bx.hoist_const_int(TypeId::I64, b * 8);
            bx.emit_inst(
                Opcode::Shl,
                TypeId::I64,
                &[wide.raw(), sh.raw()],
                0,
                InstFlags::NONE,
            )
        };
        acc = bx.emit_inst(
            Opcode::Or,
            TypeId::I64,
            &[acc.raw(), shifted.raw()],
            0,
            InstFlags::NONE,
        );
    }
    acc
}

fn read_bitmask_as_u64<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    op: OperandRef<'tcx, WzValue>,
) -> ValueId {
    match op.val {
        OperandValue::Immediate(val) => match bx.cx().immediate_backend_type(op.layout) {
            WzType::Ir(t) if t.is_int() => {
                let v = bx.ensure_scalar(val, t);
                bx.coerce_int_width(v, t, TypeId::I64, false)
            }
            _ => {
                let slot = bx.alloca(op.layout.size, op.layout.align);
                bx.store(val, slot, op.layout.align);
                let ptr_id = bx.ensure_scalar(slot, TypeId::PTR);
                read_bitmask_bytes_from_ptr(bx, ptr_id, op.layout.size.bytes())
            }
        },
        OperandValue::Ref(pv) => {
            let ptr_id = bx.ensure_scalar(pv.llval, TypeId::PTR);
            read_bitmask_bytes_from_ptr(bx, ptr_id, op.layout.size.bytes())
        }
        OperandValue::Pair(a, b) => {
            let slot = bx.alloca(op.layout.size, op.layout.align);
            let place = rustc_codegen_ssa::mir::place::PlaceRef::new_sized_aligned(
                slot,
                op.layout,
                op.layout.align,
            );
            OperandValue::Pair(a, b).store(bx, place);
            let ptr_id = bx.ensure_scalar(slot, TypeId::PTR);
            read_bitmask_bytes_from_ptr(bx, ptr_id, op.layout.size.bytes())
        }
        OperandValue::ZeroSized => bx.hoist_const_int(TypeId::I64, 0),
    }
}

fn extract_shuffle_indices<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    instance: Instance<'tcx>,
    name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    out_lanes: u32,
    span: Span,
) -> Vec<u32> {
    if name == "simd_shuffle_const_generic" {
        for arg in instance.args.iter() {
            if let Some(c) = arg.as_const()
                && let Some(valtree) = c.try_to_value()
            {
                let branch = valtree.to_branch();
                let mut out = Vec::with_capacity(branch.len());
                for leaf in branch {
                    let v = leaf.to_leaf().to_u32();
                    out.push(v);
                }
                if out.len() == out_lanes as usize {
                    return out;
                }
            }
        }
    }
    if args.len() >= 3 {
        if let OperandValue::Immediate(WzValue::Const(cid)) = args[2].val
            && let Some(indices) = bx.cx().try_read_const_u32_vec(cid, out_lanes)
        {
            return indices;
        }
        if let OperandValue::Ref(pv) = args[2].val
            && let Some(indices) = bx.cx().try_read_data_u32_slice(pv.llval, out_lanes)
        {
            return indices;
        }
    }
    bx.cx.tcx.dcx().span_fatal(
        span,
        format!("wz-mir: could not extract constant shuffle mask for `{name}`"),
    )
}

pub(crate) fn eval_ssa_const_u128(f: &wz_ir::Function, val: ValueId, depth: u8) -> Option<u128> {
    if depth == 0 {
        return None;
    }
    let meta = f.value_meta(val)?;
    if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
        return None;
    }
    let iid = wz_ir::InstId::new(meta.def);
    let inst = f.insts.get(iid.index())?;
    let ops = f.inst_raw_operands(inst);
    match inst.op {
        Opcode::ConstInt => f.aux_consts.get(inst.ops_start as usize).and_then(|c| match *c {
            wz_ir::ConstData::Int(v) => Some(v),
            _ => None,
        }),
        Opcode::ConstZero => Some(0),
        Opcode::Trunc | Opcode::ZExt | Opcode::Bitcast => {
            let src_v = ValueId::new(*ops.first()?);
            let mut v = eval_ssa_const_u128(f, src_v, depth - 1)?;
            if inst.op == Opcode::ZExt
                && let Some(src_bits) = f.value_meta(src_v).and_then(|m| m.ty.int_bits())
                && src_bits < 128
            {
                v &= (1u128 << src_bits) - 1;
            }
            let bits = meta.ty.int_bits()?;
            let mask = if bits >= 128 {
                u128::MAX
            } else {
                (1u128 << bits) - 1
            };
            Some(v & mask)
        }
        Opcode::SExt => {
            let src_v = ValueId::new(*ops.first()?);
            let src_bits = f.value_meta(src_v)?.ty.int_bits()?;
            if src_bits == 0 || src_bits > 128 {
                return None;
            }
            let v = eval_ssa_const_u128(f, src_v, depth - 1)?;
            let signed = if src_bits >= 128 {
                v
            } else {
                let src_mask = (1u128 << src_bits) - 1;
                let masked = v & src_mask;
                let sign_bit = 1u128 << (src_bits - 1);
                if (masked & sign_bit) != 0 {
                    masked | !src_mask
                } else {
                    masked
                }
            };
            let dst_bits = meta.ty.int_bits().unwrap_or(128);
            let dst_mask = if dst_bits >= 128 {
                u128::MAX
            } else {
                (1u128 << dst_bits) - 1
            };
            Some(signed & dst_mask)
        }
        Opcode::And
        | Opcode::Or
        | Opcode::Xor
        | Opcode::Add
        | Opcode::Sub
        | Opcode::Mul
        | Opcode::Shl
        | Opcode::LShr
        | Opcode::AShr => {
            let a = eval_ssa_const_u128(f, ValueId::new(*ops.first()?), depth - 1)?;
            let b = eval_ssa_const_u128(f, ValueId::new(*ops.get(1)?), depth - 1)?;
            let bits = meta.ty.int_bits()?;
            let mask = if bits >= 128 {
                u128::MAX
            } else {
                (1u128 << bits) - 1
            };
            let raw = match inst.op {
                Opcode::And => a & b,
                Opcode::Or => a | b,
                Opcode::Xor => a ^ b,
                Opcode::Add => a.wrapping_add(b),
                Opcode::Sub => a.wrapping_sub(b),
                Opcode::Mul => a.wrapping_mul(b),
                Opcode::Shl => {
                    let sh = b & (u128::from(bits.saturating_sub(1)));
                    a.wrapping_shl(sh as u32)
                }
                Opcode::LShr => {
                    let sh = b & (u128::from(bits.saturating_sub(1)));
                    (a & mask).wrapping_shr(sh as u32)
                }
                Opcode::AShr => {
                    let sh = b & (u128::from(bits.saturating_sub(1)));
                    let signed = if bits >= 128 {
                        a as i128
                    } else {
                        let shift = 128 - bits;
                        ((a << shift) as i128) >> shift
                    };
                    signed.wrapping_shr(sh as u32) as u128
                }
                _ => unreachable!(),
            };
            Some(raw & mask)
        }
        Opcode::VecExtractLane => {
            let bits = meta.ty.int_bits()?;
            if bits == 0 || bits > 128 || bits % 8 != 0 {
                return None;
            }
            let out_bytes = (bits / 8) as usize;
            let lane_idx = usize::from(inst.aux);
            let mut buf = [0u8; 64];
            let len = eval_vec_const_bytes(f, ValueId::new(*ops.first()?), &mut buf, depth - 1)?;
            let start = lane_idx.checked_mul(out_bytes)?;
            let end = start.checked_add(out_bytes)?;
            if end > len {
                return None;
            }
            let mut raw = [0u8; 16];
            raw[..out_bytes].copy_from_slice(&buf[start..end]);
            Some(u128::from_le_bytes(raw))
        }
        Opcode::Load => {
            if inst.flags.contains(InstFlags::VOLATILE) {
                return None;
            }
            let load_bits = meta.ty.int_bits()?;
            if load_bits == 0 || load_bits > 128 || (load_bits != 1 && load_bits % 8 != 0) {
                return None;
            }
            let load_bytes = u64::from(load_bits.div_ceil(8));
            let ptr_v = ValueId::new(*ops.first()?);
            let (slot_raw, load_off) = match_slot_and_const_offset(f, ptr_v, depth - 1)?;
            let load_end = load_off.checked_add(load_bytes as i64)?;
            let mut cur = f.inst_links[iid.index()].prev;
            while cur.is_valid() {
                let prev = &f.insts[cur.index()];
                if prev.op == Opcode::Store {
                    if prev.flags.contains(InstFlags::VOLATILE) {
                        return None;
                    }
                    let sops = f.inst_raw_operands(prev);
                    if let (Some(&sp), Some(&sv)) = (sops.first(), sops.get(1))
                        && let Some((store_slot, store_off)) =
                            match_slot_and_const_offset(f, ValueId::new(sp), depth - 1)
                        && store_slot == slot_raw
                    {
                        let sv_id = ValueId::new(sv);
                        let sv_ty = f.value_type(sv_id)?;
                        let sv_bits = sv_ty.int_bits()?;
                        if sv_bits == 0 || sv_bits > 128 || (sv_bits != 1 && sv_bits % 8 != 0) {
                            return None;
                        }
                        let store_bytes = u64::from(sv_bits.div_ceil(8));
                        let store_end = store_off.checked_add(store_bytes as i64)?;
                        if load_off >= store_off && load_end <= store_end {
                            let raw = eval_ssa_const_u128(f, sv_id, depth - 1)?;
                            let byte_delta = u64::try_from(load_off.checked_sub(store_off)?).ok()?;
                            let mask = if load_bits >= 128 {
                                u128::MAX
                            } else {
                                (1u128 << load_bits) - 1
                            };
                            return Some((raw >> (byte_delta * 8)) & mask);
                        }
                    }
                    return None;
                }
                if matches!(
                    prev.op,
                    Opcode::Call
                        | Opcode::IndirectCall
                        | Opcode::TailCall
                        | Opcode::Invoke
                        | Opcode::Memcpy
                        | Opcode::Memmove
                        | Opcode::Memset
                        | Opcode::InlineAsm
                        | Opcode::AtomicStore
                        | Opcode::AtomicRmw
                        | Opcode::AtomicCmpXchg
                        | Opcode::VecMaskedStore
                        | Opcode::Fence
                        | Opcode::AtomicLoad
                        | Opcode::LifetimeStart
                        | Opcode::LifetimeEnd
                ) {
                    return None;
                }
                cur = f.inst_links[cur.index()].prev;
            }
            None
        }
        _ => None,
    }
}

fn match_slot_and_const_offset(
    f: &wz_ir::Function,
    ptr_v: ValueId,
    depth: u8,
) -> Option<(u32, i64)> {
    if depth == 0 {
        return None;
    }
    let meta = f.value_meta(ptr_v)?;
    if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = f.insts.get(wz_ir::InstId::new(meta.def).index())?;
    let ops = f.inst_raw_operands(inst);
    match inst.op {
        Opcode::AddrOfSlot => Some((*ops.first()?, 0)),
        Opcode::PtrOffset => {
            let (slot, base_off) =
                match_slot_and_const_offset(f, ValueId::new(*ops.first()?), depth - 1)?;
            let off_v = ValueId::new(*ops.get(1)?);
            let raw = eval_ssa_const_u128(f, off_v, depth - 1)?;
            let delta = match f.value_type(off_v)? {
                TypeId::I32 => i64::from(raw as u32 as i32),
                TypeId::I64 => raw as u64 as i64,
                _ => return None,
            };
            Some((slot, base_off.checked_add(delta)?))
        }
        _ => None,
    }
}

fn eval_vec_const_bytes(
    f: &wz_ir::Function,
    val: ValueId,
    out: &mut [u8; 64],
    depth: u8,
) -> Option<usize> {
    if depth == 0 {
        return None;
    }
    let meta = f.value_meta(val)?;
    if meta.flags.contains(wz_ir::ValueFlags::IS_PARAM) {
        return None;
    }
    let inst = f.insts.get(wz_ir::InstId::new(meta.def).index())?;
    let ops = f.inst_raw_operands(inst);
    match inst.op {
        Opcode::ConstZero => {
            let n = meta.ty.vec_info()?.0.bytes() as usize;
            if n > out.len() {
                return None;
            }
            out[..n].fill(0);
            Some(n)
        }
        Opcode::ConstVec => {
            let wz_ir::ConstData::Vec { bytes, len } = *f.aux_consts.get(inst.ops_start as usize)?
            else {
                return None;
            };
            let n = usize::from(len);
            if n > out.len() {
                return None;
            }
            out[..n].copy_from_slice(&bytes[..n]);
            Some(n)
        }
        Opcode::VecSplat => {
            let (width, lane, _) = meta.ty.vec_info()?;
            let n = width.bytes() as usize;
            let lane_bytes = lane.bytes() as usize;
            if n > out.len() || lane_bytes == 0 || lane_bytes > 16 || n % lane_bytes != 0 {
                return None;
            }
            let s = eval_ssa_const_u128(f, ValueId::new(*ops.first()?), depth - 1)?;
            let le = s.to_le_bytes();
            for chunk in out[..n].chunks_exact_mut(lane_bytes) {
                chunk.copy_from_slice(&le[..lane_bytes]);
            }
            Some(n)
        }
        Opcode::VecInsertLane => {
            let (_, lane, _) = meta.ty.vec_info()?;
            let lane_bytes = lane.bytes() as usize;
            let (&base_raw, &scalar_raw) = (ops.first()?, ops.get(1)?);
            let n = eval_vec_const_bytes(f, ValueId::new(base_raw), out, depth - 1)?;
            let start = usize::from(inst.aux).checked_mul(lane_bytes)?;
            let end = start.checked_add(lane_bytes)?;
            if end > n || lane_bytes > 16 {
                return None;
            }
            let s = eval_ssa_const_u128(f, ValueId::new(scalar_raw), depth - 1)?;
            out[start..end].copy_from_slice(&s.to_le_bytes()[..lane_bytes]);
            Some(n)
        }
        Opcode::Bitcast => eval_vec_const_bytes(f, ValueId::new(*ops.first()?), out, depth - 1),
        _ => None,
    }
}

fn is_f32_or_f64_scalar(ty: TypeId) -> bool {
    matches!(ty, TypeId::F32 | TypeId::F64)
}

fn is_f32_or_f64_vec(ty: TypeId) -> bool {
    matches!(ty.vec_info(), Some((_, LaneType::F32 | LaneType::F64, _)))
}

fn pure_asm_opts() -> AsmOptions {
    AsmOptions {
        pure_asm: true,
        nomem: true,
        nostack: true,
        preserves_flags: true,
        ..AsmOptions::default()
    }
}

/// Extract `(elem_ir, lanes, native_vec_ty)` from a `WzType` representing either a native
/// SIMD vector (`V128`/`V256`/`V512`) or an interned `SoftVec`.
fn wz_type_vec_info(bx: &WzBuilder<'_, '_>, ty: WzType) -> Option<(TypeId, u32, Option<TypeId>)> {
    match ty {
        WzType::Ir(vty) => {
            let (_, lane, lanes) = vty.vec_info()?;
            Some((lane.scalar_type(), u32::from(lanes), Some(vty)))
        }
        WzType::Agg(id) => {
            let st = bx.cx().state.borrow();
            match st.agg_types.get(id.0 as usize)? {
                AggTypeDef::SoftVec { elem, count } => {
                    Some((*elem, u32::try_from(*count).ok()?, None))
                }
                _ => None,
            }
        }
        WzType::Void => None,
    }
}

/// Pack scalar lane `ValueId`s into either a native SIMD vector or a `SoftVec` matching `ret_ty`.
pub(crate) fn pack_vec_lanes_for_ret<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    lanes: &[ValueId],
    elem_ir: TypeId,
    ret_ty: WzType,
) -> WzValue {
    if let WzType::Ir(vty) = ret_ty
        && vty.is_vec()
    {
        let mut acc = bx.hoist_const_vec_zero(vty);
        for (i, &lv) in lanes.iter().enumerate() {
            let coerced = bx.coerce_ir_value(lv, elem_ir);
            acc = bx.emit_inst(
                Opcode::VecInsertLane,
                vty,
                &[acc.raw(), coerced.raw()],
                i as u16,
                InstFlags::NONE,
            );
        }
        bx.ssa(acc, vty)
    } else {
        let elems: Vec<WzValue> = lanes
            .iter()
            .map(|&lv| {
                let c = bx.coerce_ir_value(lv, elem_ir);
                bx.ssa(c, elem_ir)
            })
            .collect();
        bx.cx().state.borrow_mut().intern_agg_val(ret_ty, elems)
    }
}

pub(crate) fn emit_aarch64_vreg_unop(
    bx: &mut WzBuilder<'_, '_>,
    template: String,
    in_val: ValueId,
    out_ty: TypeId,
) -> Option<ValueId> {
    bx.emit_inline_asm(
        out_ty,
        AsmData {
            template,
            operands: vec![
                AsmOperandKind::LateOut {
                    constraint: "vreg".to_owned(),
                    ty: out_ty,
                },
                AsmOperandKind::In {
                    constraint: "vreg".to_owned(),
                    value: in_val,
                },
            ],
            clobbers: Vec::new(),
            options: pure_asm_opts(),
        },
    )
}

pub(crate) fn emit_aarch64_vreg_binop(
    bx: &mut WzBuilder<'_, '_>,
    template: String,
    a: ValueId,
    b: ValueId,
    out_ty: TypeId,
) -> Option<ValueId> {
    emit_aarch64_vreg_indexed_binop(bx, template, a, b, out_ty, "vreg")
}

fn emit_aarch64_vreg_indexed_binop(
    bx: &mut WzBuilder<'_, '_>,
    template: String,
    a: ValueId,
    b: ValueId,
    out_ty: TypeId,
    op2_constraint: &str,
) -> Option<ValueId> {
    bx.emit_inline_asm(
        out_ty,
        AsmData {
            template,
            operands: vec![
                AsmOperandKind::LateOut {
                    constraint: "vreg".to_owned(),
                    ty: out_ty,
                },
                AsmOperandKind::In {
                    constraint: "vreg".to_owned(),
                    value: a,
                },
                AsmOperandKind::In {
                    constraint: op2_constraint.to_owned(),
                    value: b,
                },
            ],
            clobbers: Vec::new(),
            options: pure_asm_opts(),
        },
    )
}

pub(crate) fn neon_fp_vec_arr(shape: SimdShape<'_>) -> Option<(TypeId, &'static str)> {
    if let Some(vty) = shape.native_vec_ty() {
        match vty {
            TypeId::V128_F32 => Some((vty, "4s")),
            TypeId::V128_F64 => Some((vty, "2d")),
            _ => None,
        }
    } else if shape.total_bytes() == 8 && shape.elem_ir == TypeId::F32 && shape.lanes == 2 {
        Some((TypeId::I64, "2s"))
    } else {
        None
    }
}

pub(crate) fn neon_int_vec_arr(shape: SimdShape<'_>) -> Option<(TypeId, &'static str)> {
    if let Some(vty) = shape.native_vec_ty() {
        match vty {
            TypeId::V128_I8 => Some((vty, "16b")),
            TypeId::V128_I16 => Some((vty, "8h")),
            TypeId::V128_I32 => Some((vty, "4s")),
            TypeId::V128_I64 => Some((vty, "2d")),
            _ => None,
        }
    } else if shape.total_bytes() == 8 {
        match (shape.elem_ir, shape.lanes) {
            (TypeId::I8, 8) => Some((TypeId::I64, "8b")),
            (TypeId::I16, 4) => Some((TypeId::I64, "4h")),
            (TypeId::I32, 2) => Some((TypeId::I64, "2s")),
            (TypeId::I64, 1) => Some((TypeId::I64, "2d")),
            _ => None,
        }
    } else {
        None
    }
}

pub(crate) fn wrap_vec_asm_result(
    bx: &WzBuilder<'_, '_>,
    res: ValueId,
    asm_ty: TypeId,
    ret_ty: WzType,
) -> WzValue {
    if ret_ty == WzType::Ir(asm_ty) {
        bx.ssa(res, asm_ty)
    } else {
        WzValue::Ssa {
            func: bx.func,
            val: res,
            ty: ret_ty,
        }
    }
}

/// Emits IEEE-754-2019 `minimum` / `maximum` (NaN-propagating, `-0.0 < +0.0`) for scalar `f32`/`f64`.
fn emit_scalar_ieee_min_max(
    bx: &mut WzBuilder<'_, '_>,
    a: ValueId,
    b: ValueId,
    fty: TypeId,
    is_max: bool,
) -> Option<ValueId> {
    let (reg_mod, ity) = match fty {
        TypeId::F32 => ("s", TypeId::I32),
        TypeId::F64 => ("d", TypeId::I64),
        _ => return None,
    };
    if bx.cx().target.arch == wz_target::Arch::AArch64 {
        let mnem = if is_max { "fmax" } else { "fmin" };
        let tmpl = format!("{mnem} {{0:{reg_mod}}}, {{1:{reg_mod}}}, {{2:{reg_mod}}}");
        return emit_aarch64_vreg_binop(bx, tmpl, a, b, fty);
    }
    let a_i = bx.emit_inst(Opcode::Bitcast, ity, &[a.raw()], 0, InstFlags::NONE);
    let b_i = bx.emit_inst(Opcode::Bitcast, ity, &[b.raw()], 0, InstFlags::NONE);
    let eq_bits = bx.emit_inst(
        if is_max { Opcode::And } else { Opcode::Or },
        ity,
        &[a_i.raw(), b_i.raw()],
        0,
        InstFlags::NONE,
    );
    let eq_fp = bx.emit_inst(Opcode::Bitcast, fty, &[eq_bits.raw()], 0, InstFlags::NONE);
    let cmp_pred = if is_max { FCmpPred::Ogt } else { FCmpPred::Olt };
    let is_nan = bx.emit_inst(
        Opcode::FCmp,
        TypeId::I1,
        &[a.raw(), b.raw()],
        FCmpPred::Uno as u16,
        InstFlags::NONE,
    );
    let a_wins = bx.emit_inst(
        Opcode::FCmp,
        TypeId::I1,
        &[a.raw(), b.raw()],
        cmp_pred as u16,
        InstFlags::NONE,
    );
    let b_wins = bx.emit_inst(
        Opcode::FCmp,
        TypeId::I1,
        &[b.raw(), a.raw()],
        cmp_pred as u16,
        InstFlags::NONE,
    );
    let nan_val = bx.emit_inst(Opcode::FAdd, fty, &[a.raw(), b.raw()], 0, InstFlags::NONE);
    let pick_b_or_eq = bx.emit_inst(
        Opcode::Select,
        fty,
        &[b_wins.raw(), b.raw(), eq_fp.raw()],
        0,
        InstFlags::NONE,
    );
    let pick_ord = bx.emit_inst(
        Opcode::Select,
        fty,
        &[a_wins.raw(), a.raw(), pick_b_or_eq.raw()],
        0,
        InstFlags::NONE,
    );
    Some(bx.emit_inst(
        Opcode::Select,
        fty,
        &[is_nan.raw(), nan_val.raw(), pick_ord.raw()],
        0,
        InstFlags::NONE,
    ))
}

/// Emits round-ties-to-even for scalar `f32`/`f64` (`frintn` on AArch64, `rintf`/`rint` elsewhere).
fn emit_scalar_roundeven(bx: &mut WzBuilder<'_, '_>, a: ValueId, fty: TypeId) -> Option<ValueId> {
    let (reg_mod, c_sym) = match fty {
        TypeId::F32 => ("s", "rintf"),
        TypeId::F64 => ("d", "rint"),
        _ => return None,
    };
    if bx.cx().target.arch == wz_target::Arch::AArch64 {
        let tmpl = format!("frintn {{0:{reg_mod}}}, {{1:{reg_mod}}}");
        return emit_aarch64_vreg_unop(bx, tmpl, a, fty);
    }
    let r = crate::intrinsics::emit_libm_call(bx, c_sym, &[fty], fty, &[a]);
    Some(bx.ensure_scalar(r, fty))
}

/// Lower architecture-specific vendor SIMD LLVM intrinsics (`llvm.aarch64.*`,
/// `llvm.x86.*`) directly into `wz-ir` vector instructions.
pub fn try_lower_vendor_simd_intrinsic<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    if (llvm_name == "llvm.x86.vcvtps2ph.128" || llvm_name == "llvm.x86.vcvtps2ph.256")
        && args.len() == 2
        && let Some(in_shape) = SimdShape::from_layout(bx, args[0].layout)
        && in_shape.elem_ir == TypeId::F32
        && in_shape.lanes <= 8
        && let WzType::Ir(ret_vty) = ret_ty
        && ret_vty.is_vec()
        && ret_vty.byte_size(8) == TypeId::V128_I16.byte_size(8)
    {
        let rounding = match args[1].val {
            OperandValue::Immediate(WzValue::Const(cid)) => {
                match bx.cx().state.borrow().consts[cid.0 as usize] {
                    ConstDef::Int { bits, .. } => Some(bits as u32),
                    ConstDef::Zero(_) => Some(0u32),
                    _ => None,
                }
            }
            OperandValue::Immediate(WzValue::Ssa { func, val, .. }) => {
                let st = bx.cx().state.borrow();
                st.module
                    .defined_func(func)
                    .and_then(|f| eval_ssa_const_u128(f, val, 8))
                    .map(|v| v as u32)
            }
            _ => None,
        }?;
        let target_vty = TypeId::V128_I16;
        let src_val = read_simd_val(bx, args[0], in_shape);
        let lanes = unpack_lanes(bx, src_val, in_shape);
        let mut out_v = bx.hoist_const_vec_zero(target_vty);
        for (idx, f32_lane) in lanes.into_iter().enumerate() {
            let h16 = emit_f32_to_f16_bits(bx, f32_lane, rounding);
            out_v = bx.emit_inst(
                Opcode::VecInsertLane,
                target_vty,
                &[out_v.raw(), h16.raw()],
                idx as u16,
                InstFlags::NONE,
            );
        }
        let final_v = if ret_vty == target_vty {
            out_v
        } else {
            bx.emit_inst(Opcode::Bitcast, ret_vty, &[out_v.raw()], 0, InstFlags::NONE)
        };
        return Some(bx.ssa(final_v, ret_vty));
    }

    if llvm_name.starts_with("llvm.aarch64.neon.sdot")
        || llvm_name.starts_with("llvm.aarch64.neon.udot")
    {
        let is_signed = llvm_name.contains(".sdot");
        if let WzType::Ir(vty) = ret_ty
            && matches!(vty.vec_info(), Some((_, LaneType::I32, _)))
            && args.len() == 3
        {
            let width = vty.vec_info()?.0;
            let in_ty = TypeId::vec(width, LaneType::I8);
            let acc = bx.ensure_scalar(args[0].immediate(), vty);
            let a = bx.ensure_scalar(args[1].immediate(), in_ty);
            let b = bx.ensure_scalar(args[2].immediate(), in_ty);
            let op = if is_signed {
                Opcode::VecSDot
            } else {
                Opcode::VecUDot
            };
            let r = bx.emit_inst(op, vty, &[acc.raw(), a.raw(), b.raw()], 0, InstFlags::NONE);
            return Some(bx.ssa(r, vty));
        }
    }

    if (llvm_name.contains("pmovmskb") || llvm_name.contains("movmsk")) && args.len() == 1 {
        let in_shape = SimdShape::from_layout(bx, args[0].layout)?;
        if let (Some(vty), WzType::Ir(res_ir)) = (in_shape.native_vec_ty(), ret_ty)
            && res_ir.is_int()
        {
            let v_raw = read_simd_val(bx, args[0], in_shape);
            let vm = bx.ensure_scalar(v_raw, vty);
            let mm_ty = if in_shape.lanes <= 16 {
                TypeId::I16
            } else if in_shape.lanes <= 32 {
                TypeId::I32
            } else {
                TypeId::I64
            };
            let mm = bx.emit_inst(Opcode::VecMovemask, mm_ty, &[vm.raw()], 0, InstFlags::NONE);
            let coerced = bx.coerce_int_width(mm, mm_ty, res_ir, false);
            return Some(bx.ssa(coerced, res_ir));
        }
    }

    if (llvm_name.starts_with("llvm.aarch64.neon.sqadd")
        || llvm_name.starts_with("llvm.aarch64.neon.uqadd")
        || llvm_name.starts_with("llvm.aarch64.neon.sqsub")
        || llvm_name.starts_with("llvm.aarch64.neon.uqsub")
        || llvm_name.contains(".padds.")
        || llvm_name.contains(".paddus.")
        || llvm_name.contains(".psubs.")
        || llvm_name.contains(".psubus."))
        && args.len() == 2
        && let WzType::Ir(vty) = ret_ty
        && vty.is_int_vec()
    {
        let op = if llvm_name.contains("sqadd") || llvm_name.contains("padds") {
            Opcode::VecAddSatS
        } else if llvm_name.contains("uqadd") || llvm_name.contains("paddus") {
            Opcode::VecAddSatU
        } else if llvm_name.contains("sqsub") || llvm_name.contains("psubs") {
            Opcode::VecSubSatS
        } else {
            Opcode::VecSubSatU
        };
        let a = bx.ensure_scalar(args[0].immediate(), vty);
        let b = bx.ensure_scalar(args[1].immediate(), vty);
        let r = bx.emit_inst(op, vty, &[a.raw(), b.raw()], 0, InstFlags::NONE);
        return Some(bx.ssa(r, vty));
    }

    if (llvm_name.contains(".fma.")
        || llvm_name.contains("fmadd")
        || llvm_name.starts_with("llvm.fmuladd."))
        && args.len() == 3
    {
        let native_vec_fma_ok = bx.cx().target.arch == wz_target::Arch::AArch64
            || matches!(
                bx.cx().target.features,
                wz_target::CpuFeatures::X86_64(f) if f.fma || f.supports_avx512()
            );
        if let WzType::Ir(vty) = ret_ty
            && (is_f32_or_f64_scalar(vty) || (is_f32_or_f64_vec(vty) && native_vec_fma_ok))
        {
            let a_raw = SimdShape::from_layout(bx, args[0].layout)
                .map(|s| read_simd_val(bx, args[0], s))
                .unwrap_or_else(|| args[0].immediate());
            let b_raw = SimdShape::from_layout(bx, args[1].layout)
                .map(|s| read_simd_val(bx, args[1], s))
                .unwrap_or_else(|| args[1].immediate());
            let c_raw = SimdShape::from_layout(bx, args[2].layout)
                .map(|s| read_simd_val(bx, args[2], s))
                .unwrap_or_else(|| args[2].immediate());
            let a = bx.ensure_scalar(a_raw, vty);
            let b = bx.ensure_scalar(b_raw, vty);
            let c = bx.ensure_scalar(c_raw, vty);
            let r = bx.emit_inst(
                Opcode::Fma,
                vty,
                &[a.raw(), b.raw(), c.raw()],
                0,
                InstFlags::NONE,
            );
            return Some(bx.ssa(r, vty));
        }
        if let Some(shape) = SimdShape::from_layout(bx, args[0].layout)
            && matches!(shape.elem_ir, TypeId::F32 | TypeId::F64)
        {
            let a_raw = read_simd_val(bx, args[0], shape);
            let b_raw = read_simd_val(bx, args[1], shape);
            let c_raw = read_simd_val(bx, args[2], shape);
            let la = unpack_lanes(bx, a_raw, shape);
            let lb = unpack_lanes(bx, b_raw, shape);
            let lc = unpack_lanes(bx, c_raw, shape);
            let out: Vec<ValueId> = la
                .into_iter()
                .zip(lb)
                .zip(lc)
                .map(|((x, y), z)| {
                    bx.emit_inst(
                        Opcode::Fma,
                        shape.elem_ir,
                        &[x.raw(), y.raw(), z.raw()],
                        0,
                        InstFlags::NONE,
                    )
                })
                .collect();
            return Some(pack_vec_lanes_for_ret(bx, &out, shape.elem_ir, ret_ty));
        }
    }

    if llvm_name.starts_with("llvm.aarch64.neon.")
        && args.len() == 1
        && let Some(in_shape) = SimdShape::from_layout(bx, args[0].layout)
        && let WzType::Ir(res_ir) = ret_ty
    {
        // NaN-propagating `fminv` / `fmaxv` (distinct from number-preferring `fminnmv` / `fmaxnmv`).
        if (llvm_name.starts_with("llvm.aarch64.neon.fminv.")
            || llvm_name.starts_with("llvm.aarch64.neon.fmaxv."))
            && matches!(in_shape.elem_ir, TypeId::F32 | TypeId::F64)
        {
            let is_max = llvm_name.starts_with("llvm.aarch64.neon.fmaxv.");
            let v_raw = read_simd_val(bx, args[0], in_shape);
            if bx.cx().target.arch == wz_target::Arch::AArch64
                && let Some(vty) = in_shape.native_vec_ty()
                && matches!(vty, TypeId::V128_F32 | TypeId::V128_F64)
            {
                let vv = bx.ensure_scalar(v_raw, vty);
                let mnem = if is_max { "fmaxp" } else { "fminp" };
                let (tmpl, lane_ty) = if vty == TypeId::V128_F32 {
                    (
                        format!(
                            "{mnem} {{0:v}}.4s, {{1:v}}.4s, {{1:v}}.4s\n{mnem} {{0:v}}.4s, {{0:v}}.4s, {{0:v}}.4s"
                        ),
                        TypeId::F32,
                    )
                } else {
                    (format!("{mnem} {{0:v}}.2d, {{1:v}}.2d, {{1:v}}.2d"), TypeId::F64)
                };
                if let Some(p) = emit_aarch64_vreg_unop(bx, tmpl, vv, vty) {
                    let lane0 =
                        bx.emit_inst(Opcode::VecExtractLane, lane_ty, &[p.raw()], 0, InstFlags::NONE);
                    let coerced = bx.coerce_ir_value(lane0, res_ir);
                    return Some(bx.ssa(coerced, res_ir));
                }
            }
            let mut cur = unpack_lanes(bx, v_raw, in_shape);
            while cur.len() > 1 {
                let mut next = Vec::with_capacity(cur.len().div_ceil(2));
                let mut it = cur.into_iter();
                while let Some(a) = it.next() {
                    if let Some(b) = it.next() {
                        next.push(emit_scalar_ieee_min_max(bx, a, b, in_shape.elem_ir, is_max)?);
                    } else {
                        next.push(a);
                    }
                }
                cur = next;
            }
            if let Some(reduced) = cur.into_iter().next() {
                let coerced = bx.coerce_ir_value(reduced, res_ir);
                return Some(bx.ssa(coerced, res_ir));
            }
        }

        // `faddv`, `fminnmv`, `fmaxnmv`, and integer `addv`/`sminv`/`smaxv`/`uminv`/`umaxv`.
        let red_op = if llvm_name.starts_with("llvm.aarch64.neon.faddv.")
            || llvm_name.starts_with("llvm.aarch64.neon.addv.")
        {
            Some(Opcode::VecReduceAdd)
        } else if llvm_name.starts_with("llvm.aarch64.neon.fminnmv.")
            || llvm_name.starts_with("llvm.aarch64.neon.sminv.")
        {
            Some(Opcode::VecReduceMin)
        } else if llvm_name.starts_with("llvm.aarch64.neon.fmaxnmv.")
            || llvm_name.starts_with("llvm.aarch64.neon.smaxv.")
        {
            Some(Opcode::VecReduceMax)
        } else if llvm_name.starts_with("llvm.aarch64.neon.uminv.") {
            Some(Opcode::VecReduceUMin)
        } else if llvm_name.starts_with("llvm.aarch64.neon.umaxv.") {
            Some(Opcode::VecReduceUMax)
        } else {
            None
        };
        if let Some(op) = red_op
            && (!in_shape.elem_is_float || matches!(in_shape.elem_ir, TypeId::F32 | TypeId::F64))
        {
            let v_raw = read_simd_val(bx, args[0], in_shape);
            if let Some(vty) = in_shape.native_vec_ty() {
                let vv = bx.ensure_scalar(v_raw, vty);
                let lane_ty = vty.vec_info()?.1.scalar_type();
                let reduced = bx.emit_inst(op, lane_ty, &[vv.raw()], 0, InstFlags::NONE);
                let coerced = bx.coerce_ir_value(reduced, res_ir);
                return Some(bx.ssa(coerced, res_ir));
            }
            let mut cur = unpack_lanes(bx, v_raw, in_shape);
            while cur.len() > 1 {
                let mut next = Vec::with_capacity(cur.len().div_ceil(2));
                let mut it = cur.into_iter();
                while let Some(a) = it.next() {
                    if let Some(b) = it.next() {
                        let combined = match (op, in_shape.elem_is_float) {
                            (Opcode::VecReduceAdd, true) => bx.emit_inst(
                                Opcode::FAdd,
                                in_shape.elem_ir,
                                &[a.raw(), b.raw()],
                                0,
                                InstFlags::NONE,
                            ),
                            (Opcode::VecReduceAdd, false) => bx.emit_inst(
                                Opcode::Add,
                                in_shape.elem_ir,
                                &[a.raw(), b.raw()],
                                0,
                                InstFlags::NONE,
                            ),
                            (Opcode::VecReduceMin, true) => bx.emit_inst(
                                Opcode::FMin,
                                in_shape.elem_ir,
                                &[a.raw(), b.raw()],
                                0,
                                InstFlags::NONE,
                            ),
                            (Opcode::VecReduceMax, true) => bx.emit_inst(
                                Opcode::FMax,
                                in_shape.elem_ir,
                                &[a.raw(), b.raw()],
                                0,
                                InstFlags::NONE,
                            ),
                            (
                                Opcode::VecReduceMin
                                | Opcode::VecReduceMax
                                | Opcode::VecReduceUMin
                                | Opcode::VecReduceUMax,
                                false,
                            ) => {
                                let pred = match op {
                                    Opcode::VecReduceMin => ICmpPred::Slt,
                                    Opcode::VecReduceMax => ICmpPred::Sgt,
                                    Opcode::VecReduceUMin => ICmpPred::Ult,
                                    _ => ICmpPred::Ugt,
                                };
                                let c = bx.emit_inst(
                                    Opcode::ICmp,
                                    TypeId::I1,
                                    &[a.raw(), b.raw()],
                                    pred as u16,
                                    InstFlags::NONE,
                                );
                                bx.emit_inst(
                                    Opcode::Select,
                                    in_shape.elem_ir,
                                    &[c.raw(), a.raw(), b.raw()],
                                    0,
                                    InstFlags::NONE,
                                )
                            }
                            _ => unreachable!(),
                        };
                        next.push(combined);
                    } else {
                        next.push(a);
                    }
                }
                cur = next;
            }
            if let Some(reduced) = cur.into_iter().next() {
                let coerced = bx.coerce_ir_value(reduced, res_ir);
                return Some(bx.ssa(coerced, res_ir));
            }
        }
    }

    if matches!(
        llvm_name,
        "llvm.x86.sse2.pmulhu.w"
            | "llvm.x86.sse2.pmulh.w"
            | "llvm.x86.avx2.pmulhu.w"
            | "llvm.x86.avx2.pmulh.w"
    ) && args.len() == 2
    {
        let is_256 = llvm_name.contains(".avx2.");
        let is_unsigned = llvm_name.contains("pmulhu");
        let vty = if is_256 {
            TypeId::V256_I16
        } else {
            TypeId::V128_I16
        };
        let a_wz = SimdShape::from_layout(bx, args[0].layout)
            .map(|s| read_simd_val(bx, args[0], s))
            .unwrap_or_else(|| args[0].immediate());
        let b_wz = SimdShape::from_layout(bx, args[1].layout)
            .map(|s| read_simd_val(bx, args[1], s))
            .unwrap_or_else(|| args[1].immediate());
        let a = bx.ensure_scalar(a_wz, vty);
        let b = bx.ensure_scalar(b_wz, vty);
        let opts = AsmOptions {
            pure_asm: true,
            nomem: true,
            nostack: true,
            preserves_flags: true,
            ..AsmOptions::default()
        };
        let asm_data = if is_256 {
            let mnem = if is_unsigned { "vpmulhuw" } else { "vpmulhw" };
            AsmData {
                template: format!("{mnem} {{0}}, {{1}}, {{2}}"),
                operands: vec![
                    AsmOperandKind::LateOut {
                        constraint: "ymm_reg".to_owned(),
                        ty: vty,
                    },
                    AsmOperandKind::In {
                        constraint: "ymm_reg".to_owned(),
                        value: a,
                    },
                    AsmOperandKind::In {
                        constraint: "ymm_reg".to_owned(),
                        value: b,
                    },
                ],
                clobbers: Vec::new(),
                options: opts,
            }
        } else {
            let mnem = if is_unsigned { "pmulhuw" } else { "pmulhw" };
            AsmData {
                template: format!("{mnem} {{0}}, {{1}}"),
                operands: vec![
                    AsmOperandKind::InOut {
                        constraint: "xmm_reg".to_owned(),
                        in_value: a,
                        out_ty: vty,
                    },
                    AsmOperandKind::In {
                        constraint: "xmm_reg".to_owned(),
                        value: b,
                    },
                ],
                clobbers: Vec::new(),
                options: opts,
            }
        };
        if let Some(res) = bx.emit_inline_asm(vty, asm_data) {
            return Some(bx.ssa(res, vty));
        }
    }

    if matches!(llvm_name, "llvm.x86.sha256msg1" | "llvm.x86.sha256msg2") && args.len() == 2 {
        let vty = TypeId::V128_I32;
        let a_wz = SimdShape::from_layout(bx, args[0].layout)
            .map(|s| read_simd_val(bx, args[0], s))
            .unwrap_or_else(|| args[0].immediate());
        let b_wz = SimdShape::from_layout(bx, args[1].layout)
            .map(|s| read_simd_val(bx, args[1], s))
            .unwrap_or_else(|| args[1].immediate());
        let a = bx.ensure_scalar(a_wz, vty);
        let b = bx.ensure_scalar(b_wz, vty);
        let mnem = if llvm_name == "llvm.x86.sha256msg1" {
            "sha256msg1"
        } else {
            "sha256msg2"
        };
        let asm_data = AsmData {
            template: format!("{mnem} {{0}}, {{1}}"),
            operands: vec![
                AsmOperandKind::InOut {
                    constraint: "xmm_reg".to_owned(),
                    in_value: a,
                    out_ty: vty,
                },
                AsmOperandKind::In {
                    constraint: "xmm_reg".to_owned(),
                    value: b,
                },
            ],
            clobbers: Vec::new(),
            options: AsmOptions {
                pure_asm: true,
                nomem: true,
                nostack: true,
                preserves_flags: true,
                ..AsmOptions::default()
            },
        };
        if let Some(res) = bx.emit_inline_asm(vty, asm_data) {
            return Some(bx.ssa(res, vty));
        }
    }

    if llvm_name == "llvm.x86.sha256rnds2" && args.len() == 3 {
        let vty = TypeId::V128_I32;
        let a_wz = SimdShape::from_layout(bx, args[0].layout)
            .map(|s| read_simd_val(bx, args[0], s))
            .unwrap_or_else(|| args[0].immediate());
        let b_wz = SimdShape::from_layout(bx, args[1].layout)
            .map(|s| read_simd_val(bx, args[1], s))
            .unwrap_or_else(|| args[1].immediate());
        let k_wz = SimdShape::from_layout(bx, args[2].layout)
            .map(|s| read_simd_val(bx, args[2], s))
            .unwrap_or_else(|| args[2].immediate());
        let a = bx.ensure_scalar(a_wz, vty);
        let b = bx.ensure_scalar(b_wz, vty);
        let k = bx.ensure_scalar(k_wz, vty);
        let asm_data = AsmData {
            template: "sha256rnds2 {0}, {1}, {2}".to_owned(),
            operands: vec![
                AsmOperandKind::InOut {
                    constraint: "xmm_reg".to_owned(),
                    in_value: a,
                    out_ty: vty,
                },
                AsmOperandKind::In {
                    constraint: "xmm_reg".to_owned(),
                    value: b,
                },
                AsmOperandKind::In {
                    constraint: "xmm0".to_owned(),
                    value: k,
                },
            ],
            clobbers: Vec::new(),
            options: AsmOptions {
                pure_asm: true,
                nomem: true,
                nostack: true,
                preserves_flags: true,
                ..AsmOptions::default()
            },
        };
        if let Some(res) = bx.emit_inline_asm(vty, asm_data) {
            return Some(bx.ssa(res, vty));
        }
    }

    // x86-64 SSE2/SSSE3/SSE4.1/AVX2 2-input vector intrinsics (madd, sad, pack, permute, SHA-1).
    if args.len() == 2 && bx.cx().target.arch == wz_target::Arch::X86_64 {
        let spec: Option<(&str, TypeId, TypeId, TypeId, bool, bool)> = match llvm_name {
            // (mnemonic, a_vty, b_vty, ret_vty, is_vex_3op, swap_src1_src2)
            "llvm.x86.sse2.pmadd.wd" => {
                Some(("pmaddwd", TypeId::V128_I16, TypeId::V128_I16, TypeId::V128_I32, false, false))
            }
            "llvm.x86.ssse3.pmadd.ub.sw.128" => {
                Some(("pmaddubsw", TypeId::V128_I8, TypeId::V128_I8, TypeId::V128_I16, false, false))
            }
            "llvm.x86.sse2.psad.bw" => {
                Some(("psadbw", TypeId::V128_I8, TypeId::V128_I8, TypeId::V128_I64, false, false))
            }
            "llvm.x86.sse2.packsswb.128" => {
                Some(("packsswb", TypeId::V128_I16, TypeId::V128_I16, TypeId::V128_I8, false, false))
            }
            "llvm.x86.sse2.packuswb.128" => {
                Some(("packuswb", TypeId::V128_I16, TypeId::V128_I16, TypeId::V128_I8, false, false))
            }
            "llvm.x86.sse2.packssdw.128" => {
                Some(("packssdw", TypeId::V128_I32, TypeId::V128_I32, TypeId::V128_I16, false, false))
            }
            "llvm.x86.sse41.packusdw" => {
                Some(("packusdw", TypeId::V128_I32, TypeId::V128_I32, TypeId::V128_I16, false, false))
            }
            "llvm.x86.sse.min.ps" => {
                Some(("minps", TypeId::V128_F32, TypeId::V128_F32, TypeId::V128_F32, false, false))
            }
            "llvm.x86.sse.max.ps" => {
                Some(("maxps", TypeId::V128_F32, TypeId::V128_F32, TypeId::V128_F32, false, false))
            }
            "llvm.x86.ssse3.pmul.hr.sw.128" => {
                Some(("pmulhrsw", TypeId::V128_I16, TypeId::V128_I16, TypeId::V128_I16, false, false))
            }
            "llvm.x86.avx.min.ps.256" => {
                Some(("vminps", TypeId::V256_F32, TypeId::V256_F32, TypeId::V256_F32, true, false))
            }
            "llvm.x86.avx.max.ps.256" => {
                Some(("vmaxps", TypeId::V256_F32, TypeId::V256_F32, TypeId::V256_F32, true, false))
            }
            "llvm.x86.avx2.pmul.hr.sw" => {
                Some(("vpmulhrsw", TypeId::V256_I16, TypeId::V256_I16, TypeId::V256_I16, true, false))
            }
            "llvm.x86.sha1nexte" => {
                Some(("sha1nexte", TypeId::V128_I32, TypeId::V128_I32, TypeId::V128_I32, false, false))
            }
            "llvm.x86.sha1msg1" => {
                Some(("sha1msg1", TypeId::V128_I32, TypeId::V128_I32, TypeId::V128_I32, false, false))
            }
            "llvm.x86.sha1msg2" => {
                Some(("sha1msg2", TypeId::V128_I32, TypeId::V128_I32, TypeId::V128_I32, false, false))
            }
            "llvm.x86.avx2.pmadd.wd" => {
                Some(("vpmaddwd", TypeId::V256_I16, TypeId::V256_I16, TypeId::V256_I32, true, false))
            }
            "llvm.x86.avx2.pmadd.ub.sw" => {
                Some(("vpmaddubsw", TypeId::V256_I8, TypeId::V256_I8, TypeId::V256_I16, true, false))
            }
            "llvm.x86.avx2.psad.bw" => {
                Some(("vpsadbw", TypeId::V256_I8, TypeId::V256_I8, TypeId::V256_I64, true, false))
            }
            "llvm.x86.avx2.packsswb" => {
                Some(("vpacksswb", TypeId::V256_I16, TypeId::V256_I16, TypeId::V256_I8, true, false))
            }
            "llvm.x86.avx2.packuswb" => {
                Some(("vpackuswb", TypeId::V256_I16, TypeId::V256_I16, TypeId::V256_I8, true, false))
            }
            "llvm.x86.avx2.packssdw" => {
                Some(("vpackssdw", TypeId::V256_I32, TypeId::V256_I32, TypeId::V256_I16, true, false))
            }
            "llvm.x86.avx2.packusdw" => {
                Some(("vpackusdw", TypeId::V256_I32, TypeId::V256_I32, TypeId::V256_I16, true, false))
            }
            // `@llvm.x86.avx2.permd(data, idx)` / `.permps(data, idx)` take `(data, idx)`,
            // while hardware `vpermd`/`vpermps dst, idx, data` takes `idx` in `src1` (VEX.vvvv).
            "llvm.x86.avx2.permd" => {
                Some(("vpermd", TypeId::V256_I32, TypeId::V256_I32, TypeId::V256_I32, true, true))
            }
            "llvm.x86.avx2.permps" => {
                Some(("vpermps", TypeId::V256_F32, TypeId::V256_I32, TypeId::V256_F32, true, true))
            }
            _ => None,
        };
        if let Some((mnem, a_vty, b_vty, ret_vty, is_vex_3op, swap_src)) = spec {
            let a_wz = SimdShape::from_layout(bx, args[0].layout)
                .map(|s| read_simd_val(bx, args[0], s))
                .unwrap_or_else(|| args[0].immediate());
            let b_wz = SimdShape::from_layout(bx, args[1].layout)
                .map(|s| read_simd_val(bx, args[1], s))
                .unwrap_or_else(|| args[1].immediate());
            let a = bx.ensure_scalar(a_wz, a_vty);
            let b = bx.ensure_scalar(b_wz, b_vty);
            let opts = AsmOptions {
                pure_asm: true,
                nomem: true,
                nostack: true,
                preserves_flags: true,
                ..AsmOptions::default()
            };
            let asm_data = if is_vex_3op {
                let (s1, s2) = if swap_src { (b, a) } else { (a, b) };
                AsmData {
                    template: format!("{mnem} {{0}}, {{1}}, {{2}}"),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "ymm_reg".to_owned(),
                            ty: ret_vty,
                        },
                        AsmOperandKind::In {
                            constraint: "ymm_reg".to_owned(),
                            value: s1,
                        },
                        AsmOperandKind::In {
                            constraint: "ymm_reg".to_owned(),
                            value: s2,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: opts,
                }
            } else {
                let a_cast = if a_vty == ret_vty {
                    a
                } else {
                    bx.emit_inst(Opcode::Bitcast, ret_vty, &[a.raw()], 0, InstFlags::NONE)
                };
                AsmData {
                    template: format!("{mnem} {{0}}, {{1}}"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "xmm_reg".to_owned(),
                            in_value: a_cast,
                            out_ty: ret_vty,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".to_owned(),
                            value: b,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: opts,
                }
            };
            if let Some(res) = bx.emit_inline_asm(ret_vty, asm_data) {
                return Some(bx.ssa(res, ret_vty));
            }
        }
    }

    // x86-64 PCLMULQDQ / VPCLMULQDQ (128/256/512-bit) and SHA-NI `sha1rnds4` (const `imm8`).
    if args.len() == 1 && bx.cx().target.arch == wz_target::Arch::X86_64 {
        let spec: Option<(&str, TypeId, TypeId, &str)> = match llvm_name {
            "llvm.x86.sse2.cvtps2dq" => {
                Some(("cvtps2dq", TypeId::V128_F32, TypeId::V128_I32, "xmm_reg"))
            }
            "llvm.x86.avx.cvt.ps2dq.256" => {
                Some(("vcvtps2dq", TypeId::V256_F32, TypeId::V256_I32, "ymm_reg"))
            }
            "llvm.x86.sse41.phminposuw" => {
                Some(("phminposuw", TypeId::V128_I16, TypeId::V128_I16, "xmm_reg"))
            }
            _ => None,
        };
        if let Some((mnem, in_vty, ret_vty, reg_constraint)) = spec {
            let a_wz = SimdShape::from_layout(bx, args[0].layout)
                .map(|s| read_simd_val(bx, args[0], s))
                .unwrap_or_else(|| args[0].immediate());
            let a = bx.ensure_scalar(a_wz, in_vty);
            let asm_data = AsmData {
                template: format!("{mnem} {{0}}, {{1}}"),
                operands: vec![
                    AsmOperandKind::LateOut {
                        constraint: reg_constraint.to_owned(),
                        ty: ret_vty,
                    },
                    AsmOperandKind::In {
                        constraint: reg_constraint.to_owned(),
                        value: a,
                    },
                ],
                clobbers: Vec::new(),
                options: AsmOptions {
                    pure_asm: true,
                    nomem: true,
                    nostack: true,
                    preserves_flags: true,
                    ..AsmOptions::default()
                },
            };
            if let Some(res) = bx.emit_inline_asm(ret_vty, asm_data) {
                return Some(bx.ssa(res, ret_vty));
            }
        }
    }

    if args.len() == 3
        && bx.cx().target.arch == wz_target::Arch::X86_64
        && matches!(
            llvm_name,
            "llvm.x86.avx512.vpermi2var.hi.512" | "llvm.x86.avx512.vpermi2var.qi.512"
        )
    {
        // LLVM signature `(a, idx, b)` maps to hardware `vpermi2{w,b} idx(inout), a, b`.
        let (mnem, vty) = if llvm_name.ends_with(".hi.512") {
            ("vpermi2w", TypeId::V512_I16)
        } else {
            ("vpermi2b", TypeId::V512_I8)
        };
        let a_wz = SimdShape::from_layout(bx, args[0].layout)
            .map(|s| read_simd_val(bx, args[0], s))
            .unwrap_or_else(|| args[0].immediate());
        let idx_wz = SimdShape::from_layout(bx, args[1].layout)
            .map(|s| read_simd_val(bx, args[1], s))
            .unwrap_or_else(|| args[1].immediate());
        let b_wz = SimdShape::from_layout(bx, args[2].layout)
            .map(|s| read_simd_val(bx, args[2], s))
            .unwrap_or_else(|| args[2].immediate());
        let a = bx.ensure_scalar(a_wz, vty);
        let idx = bx.ensure_scalar(idx_wz, vty);
        let b = bx.ensure_scalar(b_wz, vty);
        let asm_data = AsmData {
            template: format!("{mnem} {{0}}, {{1}}, {{2}}"),
            operands: vec![
                AsmOperandKind::InOut {
                    constraint: "zmm_reg".to_owned(),
                    in_value: idx,
                    out_ty: vty,
                },
                AsmOperandKind::In {
                    constraint: "zmm_reg".to_owned(),
                    value: a,
                },
                AsmOperandKind::In {
                    constraint: "zmm_reg".to_owned(),
                    value: b,
                },
            ],
            clobbers: Vec::new(),
            options: AsmOptions {
                pure_asm: true,
                nomem: true,
                nostack: true,
                preserves_flags: true,
                ..AsmOptions::default()
            },
        };
        if let Some(res) = bx.emit_inline_asm(vty, asm_data) {
            return Some(bx.ssa(res, vty));
        }
    }

    if args.len() == 3
        && bx.cx().target.arch == wz_target::Arch::X86_64
        && matches!(
            llvm_name,
            "llvm.x86.pclmulqdq"
                | "llvm.x86.pclmulqdq.256"
                | "llvm.x86.pclmulqdq.512"
                | "llvm.x86.sha1rnds4"
                | "llvm.x86.sse.cmp.ps"
        )
    {
        let imm8 = match args[2].val {
            OperandValue::Immediate(WzValue::Const(cid)) => {
                match bx.cx().state.borrow().consts[cid.0 as usize] {
                    ConstDef::Int { bits, .. } => Some(bits as u8),
                    ConstDef::Zero(_) => Some(0u8),
                    _ => None,
                }
            }
            OperandValue::Immediate(WzValue::Ssa { func, val, .. }) => {
                let st = bx.cx().state.borrow();
                st.module
                    .defined_func(func)
                    .and_then(|f| eval_ssa_const_u128(f, val, 8))
                    .map(|v| v as u8)
            }
            _ => None,
        };
        if let Some(imm) = imm8 {
            let (mnem, vty, reg_constraint, is_3op) = match llvm_name {
                "llvm.x86.sha1rnds4" => ("sha1rnds4", TypeId::V128_I32, "xmm_reg", false),
                "llvm.x86.sse.cmp.ps" => ("cmpps", TypeId::V128_F32, "xmm_reg", false),
                "llvm.x86.pclmulqdq" => ("pclmulqdq", TypeId::V128_I64, "xmm_reg", false),
                "llvm.x86.pclmulqdq.256" => ("vpclmulqdq", TypeId::V256_I64, "ymm_reg", true),
                "llvm.x86.pclmulqdq.512" => ("vpclmulqdq", TypeId::V512_I64, "zmm_reg", true),
                _ => unreachable!(),
            };
            let a_wz = SimdShape::from_layout(bx, args[0].layout)
                .map(|s| read_simd_val(bx, args[0], s))
                .unwrap_or_else(|| args[0].immediate());
            let b_wz = SimdShape::from_layout(bx, args[1].layout)
                .map(|s| read_simd_val(bx, args[1], s))
                .unwrap_or_else(|| args[1].immediate());
            let a = bx.ensure_scalar(a_wz, vty);
            let b = bx.ensure_scalar(b_wz, vty);
            let opts = AsmOptions {
                pure_asm: true,
                nomem: true,
                nostack: true,
                preserves_flags: true,
                ..AsmOptions::default()
            };
            let asm_data = if is_3op {
                AsmData {
                    template: format!("{mnem} {{0}}, {{1}}, {{2}}, {imm}"),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: reg_constraint.to_owned(),
                            ty: vty,
                        },
                        AsmOperandKind::In {
                            constraint: reg_constraint.to_owned(),
                            value: a,
                        },
                        AsmOperandKind::In {
                            constraint: reg_constraint.to_owned(),
                            value: b,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: opts,
                }
            } else {
                AsmData {
                    template: format!("{mnem} {{0}}, {{1}}, {imm}"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: reg_constraint.to_owned(),
                            in_value: a,
                            out_ty: vty,
                        },
                        AsmOperandKind::In {
                            constraint: reg_constraint.to_owned(),
                            value: b,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: opts,
                }
            };
            if let Some(res) = bx.emit_inline_asm(vty, asm_data) {
                return Some(bx.ssa(res, vty));
            }
        }
    }

    if (llvm_name == "llvm.x86.ssse3.pshuf.b.128" || llvm_name == "llvm.x86.avx2.pshuf.b")
        && args.len() == 2
    {
        let is_256 = llvm_name == "llvm.x86.avx2.pshuf.b";
        let vty = if is_256 {
            TypeId::V256_I8
        } else {
            TypeId::V128_I8
        };
        let tbl_wz = SimdShape::from_layout(bx, args[0].layout)
            .map(|s| read_simd_val(bx, args[0], s))
            .unwrap_or_else(|| args[0].immediate());
        let idx_wz = SimdShape::from_layout(bx, args[1].layout)
            .map(|s| read_simd_val(bx, args[1], s))
            .unwrap_or_else(|| args[1].immediate());
        let tbl = bx.ensure_scalar(tbl_wz, vty);
        let idx = bx.ensure_scalar(idx_wz, vty);
        let asm_data = if is_256 {
            AsmData {
                template: "vpshufb {0}, {1}, {2}".to_owned(),
                operands: vec![
                    AsmOperandKind::LateOut {
                        constraint: "ymm_reg".to_owned(),
                        ty: vty,
                    },
                    AsmOperandKind::In {
                        constraint: "ymm_reg".to_owned(),
                        value: tbl,
                    },
                    AsmOperandKind::In {
                        constraint: "ymm_reg".to_owned(),
                        value: idx,
                    },
                ],
                clobbers: Vec::new(),
                options: AsmOptions {
                    pure_asm: true,
                    nomem: true,
                    nostack: true,
                    preserves_flags: true,
                    ..AsmOptions::default()
                },
            }
        } else {
            AsmData {
                template: "pshufb {0}, {1}".to_owned(),
                operands: vec![
                    AsmOperandKind::InOut {
                        constraint: "xmm_reg".to_owned(),
                        in_value: tbl,
                        out_ty: vty,
                    },
                    AsmOperandKind::In {
                        constraint: "xmm_reg".to_owned(),
                        value: idx,
                    },
                ],
                clobbers: Vec::new(),
                options: AsmOptions {
                    pure_asm: true,
                    nomem: true,
                    nostack: true,
                    preserves_flags: true,
                    ..AsmOptions::default()
                },
            }
        };
        if let Some(res) = bx.emit_inline_asm(vty, asm_data) {
            return Some(bx.ssa(res, vty));
        }
    }

    if (llvm_name.starts_with("llvm.aarch64.neon.tbl1") || llvm_name.contains("pshufb"))
        && args.len() == 2
        && let WzType::Ir(vty) = ret_ty
        && vty.is_vec()
    {
        let width = vty.vec_info()?.0;
        let idx_ty = TypeId::vec(width, LaneType::I8);
        if matches!(width, VecWidth::V128 | VecWidth::V256 | VecWidth::V512)
            && vty.vec_info()?.1 == LaneType::I8
        {
            let tbl = bx.ensure_scalar(args[0].immediate(), vty);
            let idx = bx.ensure_scalar(args[1].immediate(), idx_ty);
            let r = bx.emit_inst(
                Opcode::VecSwizzle,
                vty,
                &[tbl.raw(), idx.raw()],
                0,
                InstFlags::NONE,
            );
            return Some(bx.ssa(r, vty));
        }
    }

    if llvm_name == "llvm.aarch64.neon.pmull64" && args.len() == 2 {
        let a64 = bx.ensure_scalar(args[0].immediate(), TypeId::I64);
        let b64 = bx.ensure_scalar(args[1].immediate(), TypeId::I64);
        let a128 = bx.emit_inst(Opcode::ZExt, TypeId::I128, &[a64.raw()], 0, InstFlags::NONE);
        let zero128 = bx.hoist_const_zero(TypeId::I128);

        let a_slot = bx.alloca(Size::from_bytes(16), Align::EIGHT);
        let b_slot = bx.alloca(Size::from_bytes(8), Align::EIGHT);
        let r_slot = bx.alloca(Size::from_bytes(16), Align::EIGHT);
        bx.store(bx.ssa(a128, TypeId::I128), a_slot, Align::EIGHT);
        bx.store(bx.ssa(b64, TypeId::I64), b_slot, Align::EIGHT);
        bx.store(bx.ssa(zero128, TypeId::I128), r_slot, Align::EIGHT);

        let hdr_bb = bx.append_sibling_block("pmull64_hdr");
        let body_bb = bx.append_sibling_block("pmull64_body");
        let done_bb = bx.append_sibling_block("pmull64_done");
        bx.br(hdr_bb);

        bx.switch_to_block(hdr_bb);
        let cur_b_w = bx.load(WzType::Ir(TypeId::I64), b_slot, Align::EIGHT);
        let cur_b = bx.ensure_scalar(cur_b_w, TypeId::I64);
        let zero64 = bx.hoist_const_int(TypeId::I64, 0);
        let cont = bx.emit_inst(
            Opcode::ICmp,
            TypeId::I1,
            &[cur_b.raw(), zero64.raw()],
            ICmpPred::Ne as u16,
            InstFlags::NONE,
        );
        bx.cond_br(bx.ssa(cont, TypeId::I1), body_bb, done_bb);

        bx.switch_to_block(body_bb);
        let cur_a_w = bx.load(WzType::Ir(TypeId::I128), a_slot, Align::EIGHT);
        let cur_a = bx.ensure_scalar(cur_a_w, TypeId::I128);
        let cur_r_w = bx.load(WzType::Ir(TypeId::I128), r_slot, Align::EIGHT);
        let cur_r = bx.ensure_scalar(cur_r_w, TypeId::I128);
        let one64 = bx.hoist_const_int(TypeId::I64, 1);
        let one128 = bx.hoist_const_int(TypeId::I128, 1);
        let bit64 = bx.emit_inst(
            Opcode::And,
            TypeId::I64,
            &[cur_b.raw(), one64.raw()],
            0,
            InstFlags::NONE,
        );
        let bit128 = bx.emit_inst(Opcode::ZExt, TypeId::I128, &[bit64.raw()], 0, InstFlags::NONE);
        let mask128 = bx.emit_inst(
            Opcode::Sub,
            TypeId::I128,
            &[zero128.raw(), bit128.raw()],
            0,
            InstFlags::NONE,
        );
        let term = bx.emit_inst(
            Opcode::And,
            TypeId::I128,
            &[cur_a.raw(), mask128.raw()],
            0,
            InstFlags::NONE,
        );
        let next_r = bx.emit_inst(
            Opcode::Xor,
            TypeId::I128,
            &[cur_r.raw(), term.raw()],
            0,
            InstFlags::NONE,
        );
        let next_a = bx.emit_inst(
            Opcode::Shl,
            TypeId::I128,
            &[cur_a.raw(), one128.raw()],
            0,
            InstFlags::NONE,
        );
        let next_b = bx.emit_inst(
            Opcode::LShr,
            TypeId::I64,
            &[cur_b.raw(), one64.raw()],
            0,
            InstFlags::NONE,
        );
        bx.store(bx.ssa(next_r, TypeId::I128), r_slot, Align::EIGHT);
        bx.store(bx.ssa(next_a, TypeId::I128), a_slot, Align::EIGHT);
        bx.store(bx.ssa(next_b, TypeId::I64), b_slot, Align::EIGHT);
        bx.br(hdr_bb);

        bx.switch_to_block(done_bb);
        return Some(bx.load(WzType::Ir(TypeId::I128), r_slot, Align::EIGHT));
    }

    if (llvm_name.starts_with("llvm.aarch64.neon.umaxp.")
        || llvm_name.starts_with("llvm.aarch64.neon.uminp.")
        || llvm_name.starts_with("llvm.aarch64.neon.smaxp.")
        || llvm_name.starts_with("llvm.aarch64.neon.sminp.")
        || llvm_name.starts_with("llvm.aarch64.neon.addp."))
        && args.len() == 2
        && let Some(shape) = SimdShape::from_layout(bx, args[0].layout)
        && shape.lanes >= 2
        && shape.lanes % 2 == 0
    {
        let a_raw = read_simd_val(bx, args[0], shape);
        let b_raw = read_simd_val(bx, args[1], shape);
        let (mnem, is_add, cmp_pred) = if llvm_name.starts_with("llvm.aarch64.neon.addp.") {
            ("addp", true, ICmpPred::Slt)
        } else if llvm_name.starts_with("llvm.aarch64.neon.umaxp.") {
            ("umaxp", false, ICmpPred::Ugt)
        } else if llvm_name.starts_with("llvm.aarch64.neon.uminp.") {
            ("uminp", false, ICmpPred::Ult)
        } else if llvm_name.starts_with("llvm.aarch64.neon.smaxp.") {
            ("smaxp", false, ICmpPred::Sgt)
        } else {
            ("sminp", false, ICmpPred::Slt)
        };
        // Native 1-instruction NEON `umaxp`/`uminp`/`smaxp`/`sminp`/`addp` on AArch64.
        // (`addp` supports `2d`; integer min/max pairwise ops do not have a `2d` form.)
        if bx.cx().target.arch == wz_target::Arch::AArch64 && shape.elem_ir.is_int() {
            let native = if let Some(vty) = shape.native_vec_ty() {
                match vty {
                    TypeId::V128_I8 => Some((vty, "16b", false)),
                    TypeId::V128_I16 => Some((vty, "8h", false)),
                    TypeId::V128_I32 => Some((vty, "4s", false)),
                    TypeId::V128_I64 if is_add => Some((vty, "2d", false)),
                    _ => None,
                }
            } else if shape.total_bytes() == 8 {
                aarch64_vec64_shape_info(shape).map(|(arr, _, vty_128)| (vty_128, arr, true))
            } else {
                None
            };
            if let Some((asm_ty, arr, is_vec64)) = native {
                let (va, vb) = if is_vec64 {
                    (
                        pack_aarch64_vec64_to_v128(bx, a_raw, shape, asm_ty),
                        pack_aarch64_vec64_to_v128(bx, b_raw, shape, asm_ty),
                    )
                } else {
                    (bx.ensure_scalar(a_raw, asm_ty), bx.ensure_scalar(b_raw, asm_ty))
                };
                let asm_data = AsmData {
                    template: format!("{mnem} {{0:v}}.{arr}, {{1:v}}.{arr}, {{2:v}}.{arr}"),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: asm_ty,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: va,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: vb,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                };
                if let Some(res) = bx.emit_inline_asm(asm_ty, asm_data) {
                    return Some(if is_vec64 {
                        wrap_v128_low64(bx, res, shape.wz_ty)
                    } else {
                        WzValue::Ssa {
                            func: bx.func,
                            val: res,
                            ty: shape.wz_ty,
                        }
                    });
                }
            }
        }
        if let Some(vty) = shape.native_vec_ty()
            && let Some(mask_ty) = vty.vec_mask_type()
        {
            let n = shape.lanes as usize;
            let half = n / 2;
            let mut evens_idx = Vec::with_capacity(n);
            let mut odds_idx = Vec::with_capacity(n);
            for i in 0..half {
                evens_idx.push((2 * i) as u8);
                odds_idx.push((2 * i + 1) as u8);
            }
            for i in 0..half {
                evens_idx.push((n + 2 * i) as u8);
                odds_idx.push((n + 2 * i + 1) as u8);
            }
            let va = bx.ensure_scalar(a_raw, vty);
            let vb = bx.ensure_scalar(b_raw, vty);
            let evens = bx.emit_vec_shuffle(
                vty,
                va,
                vb,
                ShuffleMask::from_slice(&evens_idx).unwrap(),
            );
            let odds = bx.emit_vec_shuffle(
                vty,
                va,
                vb,
                ShuffleMask::from_slice(&odds_idx).unwrap(),
            );
            let res = if is_add {
                bx.emit_inst(Opcode::Add, vty, &[evens.raw(), odds.raw()], 0, InstFlags::NONE)
            } else {
                let m = bx.emit_inst(
                    Opcode::ICmp,
                    mask_ty,
                    &[evens.raw(), odds.raw()],
                    cmp_pred as u16,
                    InstFlags::NONE,
                );
                bx.emit_inst(
                    Opcode::VecSelect,
                    vty,
                    &[m.raw(), evens.raw(), odds.raw()],
                    0,
                    InstFlags::NONE,
                )
            };
            return Some(bx.ssa(res, vty));
        }
        let la = unpack_lanes(bx, a_raw, shape);
        let lb = unpack_lanes(bx, b_raw, shape);
        let mut combined = Vec::with_capacity(la.len() + lb.len());
        combined.extend_from_slice(&la);
        combined.extend_from_slice(&lb);
        let mut out_lanes = Vec::with_capacity(shape.lanes as usize);
        for pair in combined.chunks_exact(2) {
            let v = if is_add {
                bx.emit_inst(
                    Opcode::Add,
                    shape.elem_ir,
                    &[pair[0].raw(), pair[1].raw()],
                    0,
                    InstFlags::NONE,
                )
            } else {
                let m = bx.emit_inst(
                    Opcode::ICmp,
                    TypeId::I1,
                    &[pair[0].raw(), pair[1].raw()],
                    cmp_pred as u16,
                    InstFlags::NONE,
                );
                bx.emit_inst(
                    Opcode::Select,
                    shape.elem_ir,
                    &[m.raw(), pair[0].raw(), pair[1].raw()],
                    0,
                    InstFlags::NONE,
                )
            };
            out_lanes.push(v);
        }
        return Some(pack_lanes(bx, &out_lanes, shape));
    }

    if (llvm_name.starts_with("llvm.aarch64.neon.umax.")
        || llvm_name.starts_with("llvm.aarch64.neon.umin.")
        || llvm_name.starts_with("llvm.aarch64.neon.smax.")
        || llvm_name.starts_with("llvm.aarch64.neon.smin."))
        && args.len() == 2
        && let Some(shape) = SimdShape::from_layout(bx, args[0].layout)
        && shape.elem_ir.is_int()
    {
        let a_raw = read_simd_val(bx, args[0], shape);
        let b_raw = read_simd_val(bx, args[1], shape);
        let cmp_pred = if llvm_name.starts_with("llvm.aarch64.neon.umax.") {
            ICmpPred::Ugt
        } else if llvm_name.starts_with("llvm.aarch64.neon.umin.") {
            ICmpPred::Ult
        } else if llvm_name.starts_with("llvm.aarch64.neon.smax.") {
            ICmpPred::Sgt
        } else {
            ICmpPred::Slt
        };
        if let Some(vty) = shape.native_vec_ty()
            && let Some(mask_ty) = vty.vec_mask_type()
        {
            let va = bx.ensure_scalar(a_raw, vty);
            let vb = bx.ensure_scalar(b_raw, vty);
            let m = bx.emit_inst(
                Opcode::ICmp,
                mask_ty,
                &[va.raw(), vb.raw()],
                cmp_pred as u16,
                InstFlags::NONE,
            );
            let res = bx.emit_inst(
                Opcode::VecSelect,
                vty,
                &[m.raw(), va.raw(), vb.raw()],
                0,
                InstFlags::NONE,
            );
            return Some(bx.ssa(res, vty));
        }
        let la = unpack_lanes(bx, a_raw, shape);
        let lb = unpack_lanes(bx, b_raw, shape);
        let out_lanes: Vec<ValueId> = la
            .into_iter()
            .zip(lb)
            .map(|(x, y)| {
                let m = bx.emit_inst(
                    Opcode::ICmp,
                    TypeId::I1,
                    &[x.raw(), y.raw()],
                    cmp_pred as u16,
                    InstFlags::NONE,
                );
                bx.emit_inst(
                    Opcode::Select,
                    shape.elem_ir,
                    &[m.raw(), x.raw(), y.raw()],
                    0,
                    InstFlags::NONE,
                )
            })
            .collect();
        return Some(pack_lanes(bx, &out_lanes, shape));
    }

    if (llvm_name.starts_with("llvm.aarch64.neon.sqdmulh.")
        || llvm_name.starts_with("llvm.aarch64.neon.sqrdmulh."))
        && args.len() == 2
        && let Some(shape) = SimdShape::from_layout(bx, args[0].layout)
        && matches!(shape.elem_ir, TypeId::I16 | TypeId::I32)
    {
        let rounding = llvm_name.starts_with("llvm.aarch64.neon.sqrdmulh.");
        // Native 1-instruction NEON `sqdmulh` / `sqrdmulh` on AArch64 for 128-bit and 64-bit vectors.
        if bx.cx().target.arch == wz_target::Arch::AArch64 {
            let native = if let Some(vty) = shape.native_vec_ty() {
                match vty {
                    TypeId::V128_I16 => Some((vty, "8h", false)),
                    TypeId::V128_I32 => Some((vty, "4s", false)),
                    _ => None,
                }
            } else if shape.total_bytes() == 8 {
                match (shape.elem_ir, shape.lanes) {
                    (TypeId::I16, 4) => Some((TypeId::V128_I16, "4h", true)),
                    (TypeId::I32, 2) => Some((TypeId::V128_I32, "2s", true)),
                    _ => None,
                }
            } else {
                None
            };
            if let Some((asm_ty, arr, is_vec64)) = native {
                let a_raw = read_simd_val(bx, args[0], shape);
                let b_raw = read_simd_val(bx, args[1], shape);
                let mnem = if rounding { "sqrdmulh" } else { "sqdmulh" };
                // Emit indexed `.s[0..3]` (with `"vreg"`) or `.h[0..7]` (with `"vreg_low16"`)
                // directly when either operand is backed by a `V128` register or safe
                // bounds-checked constant/table load (`sqdmulh`/`sqrdmulh` are commutative).
                let indexed_info = match arr {
                    "2s" | "4s" => Some((TypeId::I32, "s", "vreg")),
                    "4h" | "8h" => Some((TypeId::I16, "h", "vreg_low16")),
                    _ => None,
                };
                let indexed = indexed_info.and_then(|(elem_ty, elem_suffix, constraint)| {
                    match_aarch64_lane_src_from_wz_val(bx, b_raw, shape, elem_ty)
                        .map(|(src, idx)| (a_raw, src, idx, elem_suffix, constraint))
                        .or_else(|| {
                            match_aarch64_lane_src_from_wz_val(bx, a_raw, shape, elem_ty)
                                .map(|(src, idx)| (b_raw, src, idx, elem_suffix, constraint))
                        })
                });
                let (template, va, vb, op2_constraint) =
                    if let Some((vec_in, lane_src, idx, elem_suffix, constraint)) = indexed {
                        let va = if is_vec64 {
                            pack_aarch64_vec64_to_v128(bx, vec_in, shape, asm_ty)
                        } else {
                            bx.ensure_scalar(vec_in, asm_ty)
                        };
                        let vb = materialize_matched_lane_src(bx, lane_src);
                        (
                            format!(
                                "{mnem} {{0:v}}.{arr}, {{1:v}}.{arr}, {{2:v}}.{elem_suffix}[{idx}]"
                            ),
                            va,
                            vb,
                            constraint,
                        )
                    } else {
                        let (va, vb) = if is_vec64 {
                            (
                                pack_aarch64_vec64_to_v128(bx, a_raw, shape, asm_ty),
                                pack_aarch64_vec64_to_v128(bx, b_raw, shape, asm_ty),
                            )
                        } else {
                            (
                                bx.ensure_scalar(a_raw, asm_ty),
                                bx.ensure_scalar(b_raw, asm_ty),
                            )
                        };
                        (
                            format!("{mnem} {{0:v}}.{arr}, {{1:v}}.{arr}, {{2:v}}.{arr}"),
                            va,
                            vb,
                            "vreg",
                        )
                    };
                let asm_data = AsmData {
                    template,
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: asm_ty,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: va,
                        },
                        AsmOperandKind::In {
                            constraint: op2_constraint.to_owned(),
                            value: vb,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: pure_asm_opts(),
                };
                if let Some(res) = bx.emit_inline_asm(asm_ty, asm_data) {
                    return Some(if is_vec64 {
                        wrap_v128_low64(bx, res, shape.wz_ty)
                    } else {
                        WzValue::Ssa {
                            func: bx.func,
                            val: res,
                            ty: shape.wz_ty,
                        }
                    });
                }
            }
        }
        let (wide_ty, shift_bits, round_add, min_bits, max_bits) = match shape.elem_ir {
            TypeId::I16 => (TypeId::I32, 15u64, 1u64 << 14, 0x8000u64, 0x7FFFu64),
            _ => (
                TypeId::I64,
                31u64,
                1u64 << 30,
                0x8000_0000u64,
                0x7FFF_FFFFu64,
            ),
        };
        let a_raw = read_simd_val(bx, args[0], shape);
        let b_raw = read_simd_val(bx, args[1], shape);
        let la = unpack_lanes(bx, a_raw, shape);
        let lb = unpack_lanes(bx, b_raw, shape);
        let sh_v = bx.hoist_const_int(wide_ty, shift_bits);
        let round_v = bx.hoist_const_int(wide_ty, round_add);
        let min_v = bx.hoist_const_int(shape.elem_ir, min_bits);
        let max_v = bx.hoist_const_int(shape.elem_ir, max_bits);
        let mut out_lanes = Vec::with_capacity(la.len());
        for (x, y) in la.into_iter().zip(lb) {
            let xw = bx.emit_inst(Opcode::SExt, wide_ty, &[x.raw()], 0, InstFlags::NONE);
            let yw = bx.emit_inst(Opcode::SExt, wide_ty, &[y.raw()], 0, InstFlags::NONE);
            let mut prod = bx.emit_inst(Opcode::Mul, wide_ty, &[xw.raw(), yw.raw()], 0, InstFlags::NONE);
            if rounding {
                prod = bx.emit_inst(
                    Opcode::Add,
                    wide_ty,
                    &[prod.raw(), round_v.raw()],
                    0,
                    InstFlags::NONE,
                );
            }
            let shifted = bx.emit_inst(
                Opcode::AShr,
                wide_ty,
                &[prod.raw(), sh_v.raw()],
                0,
                InstFlags::NONE,
            );
            let hi = bx.emit_inst(Opcode::Trunc, shape.elem_ir, &[shifted.raw()], 0, InstFlags::NONE);
            let x_min = bx.emit_inst(
                Opcode::ICmp,
                TypeId::I1,
                &[x.raw(), min_v.raw()],
                ICmpPred::Eq as u16,
                InstFlags::NONE,
            );
            let y_min = bx.emit_inst(
                Opcode::ICmp,
                TypeId::I1,
                &[y.raw(), min_v.raw()],
                ICmpPred::Eq as u16,
                InstFlags::NONE,
            );
            let ovf = bx.emit_inst(
                Opcode::And,
                TypeId::I1,
                &[x_min.raw(), y_min.raw()],
                0,
                InstFlags::NONE,
            );
            let sat = bx.emit_inst(
                Opcode::Select,
                shape.elem_ir,
                &[ovf.raw(), max_v.raw(), hi.raw()],
                0,
                InstFlags::NONE,
            );
            out_lanes.push(sat);
        }
        return Some(pack_lanes(bx, &out_lanes, shape));
    }

    if (llvm_name.starts_with("llvm.aarch64.neon.uaddlp.")
        || llvm_name.starts_with("llvm.aarch64.neon.saddlp."))
        && args.len() == 1
        && let Some(in_shape) = SimdShape::from_layout(bx, args[0].layout)
        && in_shape.lanes >= 2
        && in_shape.lanes % 2 == 0
    {
        let wide_elem = match in_shape.elem_ir {
            TypeId::I8 => Some(TypeId::I16),
            TypeId::I16 => Some(TypeId::I32),
            TypeId::I32 => Some(TypeId::I64),
            _ => None,
        };
        if let Some(wide_elem) = wide_elem {
            let is_signed = llvm_name.starts_with("llvm.aarch64.neon.saddlp.");
            let ext_op = if is_signed {
                Opcode::SExt
            } else {
                Opcode::ZExt
            };
            let out_lanes_cnt = in_shape.lanes / 2;
            let out_shape = SimdShape {
                elem_ty: in_shape.elem_ty,
                elem_ir: wide_elem,
                elem_signed: is_signed,
                elem_is_float: false,
                elem_is_ptr: false,
                lanes: out_lanes_cnt,
                wz_ty: ret_ty,
            };
            let src_raw = read_simd_val(bx, args[0], in_shape);
            let lanes = unpack_lanes(bx, src_raw, in_shape);
            let mut out_lanes = Vec::with_capacity(out_lanes_cnt as usize);
            for pair in lanes.chunks_exact(2) {
                let a = bx.emit_inst(ext_op, wide_elem, &[pair[0].raw()], 0, InstFlags::NONE);
                let b = bx.emit_inst(ext_op, wide_elem, &[pair[1].raw()], 0, InstFlags::NONE);
                let sum = bx.emit_inst(
                    Opcode::Add,
                    wide_elem,
                    &[a.raw(), b.raw()],
                    0,
                    InstFlags::NONE,
                );
                out_lanes.push(sum);
            }
            return Some(pack_lanes(bx, &out_lanes, out_shape));
        }
    }

    if (llvm_name.starts_with("llvm.aarch64.neon.uadalp.")
        || llvm_name.starts_with("llvm.aarch64.neon.sadalp."))
        && args.len() == 2
        && let Some(acc_shape) = SimdShape::from_layout(bx, args[0].layout)
        && let Some(in_shape) = SimdShape::from_layout(bx, args[1].layout)
        && in_shape.lanes == acc_shape.lanes.saturating_mul(2)
    {
        let expected_wide = match in_shape.elem_ir {
            TypeId::I8 => Some(TypeId::I16),
            TypeId::I16 => Some(TypeId::I32),
            TypeId::I32 => Some(TypeId::I64),
            _ => None,
        };
        if expected_wide == Some(acc_shape.elem_ir) {
            let is_signed = llvm_name.starts_with("llvm.aarch64.neon.sadalp.");
            let ext_op = if is_signed {
                Opcode::SExt
            } else {
                Opcode::ZExt
            };
            let acc_raw = read_simd_val(bx, args[0], acc_shape);
            let src_raw = read_simd_val(bx, args[1], in_shape);
            let acc_lanes = unpack_lanes(bx, acc_raw, acc_shape);
            let src_lanes = unpack_lanes(bx, src_raw, in_shape);
            let mut out_lanes = Vec::with_capacity(acc_lanes.len());
            for (acc_v, pair) in acc_lanes.into_iter().zip(src_lanes.chunks_exact(2)) {
                let a = bx.emit_inst(
                    ext_op,
                    acc_shape.elem_ir,
                    &[pair[0].raw()],
                    0,
                    InstFlags::NONE,
                );
                let b = bx.emit_inst(
                    ext_op,
                    acc_shape.elem_ir,
                    &[pair[1].raw()],
                    0,
                    InstFlags::NONE,
                );
                let pair_sum = bx.emit_inst(
                    Opcode::Add,
                    acc_shape.elem_ir,
                    &[a.raw(), b.raw()],
                    0,
                    InstFlags::NONE,
                );
                let total = bx.emit_inst(
                    Opcode::Add,
                    acc_shape.elem_ir,
                    &[acc_v.raw(), pair_sum.raw()],
                    0,
                    InstFlags::NONE,
                );
                out_lanes.push(total);
            }
            return Some(pack_lanes(bx, &out_lanes, acc_shape));
        }
    }

    if (llvm_name.starts_with("llvm.aarch64.neon.uaddlv.")
        || llvm_name.starts_with("llvm.aarch64.neon.saddlv."))
        && args.len() == 1
        && let Some(in_shape) = SimdShape::from_layout(bx, args[0].layout)
        && let WzType::Ir(res_ir) = ret_ty
        && in_shape.lanes >= 2
        && !in_shape.elem_is_float
        && matches!(res_ir, TypeId::I16 | TypeId::I32 | TypeId::I64)
        && in_shape.elem_ir.byte_size(8).unwrap_or(u32::MAX) <= res_ir.byte_size(8).unwrap_or(0)
    {
        let is_signed = llvm_name.starts_with("llvm.aarch64.neon.saddlv.");
        let ext_op = if is_signed {
            Opcode::SExt
        } else {
            Opcode::ZExt
        };
        let src_raw = read_simd_val(bx, args[0], in_shape);
        let lanes = unpack_lanes(bx, src_raw, in_shape);
        let mut cur: Vec<ValueId> = lanes
            .into_iter()
            .map(|lane| {
                if in_shape.elem_ir == res_ir {
                    lane
                } else {
                    bx.emit_inst(ext_op, res_ir, &[lane.raw()], 0, InstFlags::NONE)
                }
            })
            .collect();
        while cur.len() > 1 {
            let mut next = Vec::with_capacity(cur.len().div_ceil(2));
            let mut it = cur.into_iter();
            while let Some(a) = it.next() {
                if let Some(b) = it.next() {
                    let sum = bx.emit_inst(
                        Opcode::Add,
                        res_ir,
                        &[a.raw(), b.raw()],
                        0,
                        InstFlags::NONE,
                    );
                    next.push(sum);
                } else {
                    next.push(a);
                }
            }
            cur = next;
        }
        if let Some(total) = cur.into_iter().next() {
            return Some(bx.ssa(total, res_ir));
        }
    }

    // ARMv8 Cryptography Extension (`llvm.aarch64.crypto.{aes*,sha1*,sha256*,sha512*}`).
    if let Some(op_name) = llvm_name.strip_prefix("llvm.aarch64.crypto.")
        && bx.cx().target.arch == wz_target::Arch::AArch64
        && let WzType::Ir(ret_ir) = ret_ty
    {
        let opts = AsmOptions {
            pure_asm: true,
            nomem: true,
            nostack: true,
            preserves_flags: true,
            ..AsmOptions::default()
        };
        let read_v = |bx: &mut WzBuilder<'a, 'tcx>, idx: usize, expected: TypeId| -> ValueId {
            let raw = SimdShape::from_layout(bx, args[idx].layout)
                .map(|s| read_simd_val(bx, args[idx], s))
                .unwrap_or_else(|| args[idx].immediate());
            bx.ensure_scalar(raw, expected)
        };
        match (op_name, args.len()) {
            ("aesmc" | "aesimc", 1) if ret_ir.is_vec() => {
                let v0 = read_v(bx, 0, ret_ir);
                let asm = AsmData {
                    template: format!("{op_name} {{0:v}}.16b, {{1:v}}.16b"),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: ret_ir,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: v0,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: opts,
                };
                if let Some(res) = bx.emit_inline_asm(ret_ir, asm) {
                    return Some(bx.ssa(res, ret_ir));
                }
            }
            ("sha1h", 1) if ret_ir == TypeId::I32 => {
                let v0 = bx.ensure_scalar(args[0].immediate(), TypeId::I32);
                let asm = AsmData {
                    template: "sha1h {0:s}, {1:s}".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::I32,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: v0,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: opts,
                };
                if let Some(res) = bx.emit_inline_asm(TypeId::I32, asm) {
                    return Some(bx.ssa(res, TypeId::I32));
                }
            }
            ("aese" | "aesd" | "sha1su1" | "sha256su0" | "sha512su0", 2) if ret_ir.is_vec() => {
                let arr = match op_name {
                    "aese" | "aesd" => "16b",
                    "sha512su0" => "2d",
                    _ => "4s",
                };
                let v0 = read_v(bx, 0, ret_ir);
                let v1 = read_v(bx, 1, ret_ir);
                let asm = AsmData {
                    template: format!("{op_name} {{0:v}}.{arr}, {{1:v}}.{arr}"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "vreg".to_owned(),
                            in_value: v0,
                            out_ty: ret_ir,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: v1,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: opts,
                };
                if let Some(res) = bx.emit_inline_asm(ret_ir, asm) {
                    return Some(bx.ssa(res, ret_ir));
                }
            }
            ("sha1c" | "sha1p" | "sha1m", 3) if ret_ir.is_vec() => {
                let v0 = read_v(bx, 0, ret_ir);
                let v1 = bx.ensure_scalar(args[1].immediate(), TypeId::I32);
                let v2 = read_v(bx, 2, ret_ir);
                let asm = AsmData {
                    template: format!("{op_name} {{0:q}}, {{1:s}}, {{2:v}}.4s"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "vreg".to_owned(),
                            in_value: v0,
                            out_ty: ret_ir,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: v1,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: v2,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: opts,
                };
                if let Some(res) = bx.emit_inline_asm(ret_ir, asm) {
                    return Some(bx.ssa(res, ret_ir));
                }
            }
            (
                "sha1su0" | "sha256h" | "sha256h2" | "sha256su1" | "sha512h" | "sha512h2"
                | "sha512su1",
                3,
            ) if ret_ir.is_vec() => {
                let template = match op_name {
                    "sha1su0" | "sha256su1" => format!("{op_name} {{0:v}}.4s, {{1:v}}.4s, {{2:v}}.4s"),
                    "sha256h" | "sha256h2" => format!("{op_name} {{0:q}}, {{1:q}}, {{2:v}}.4s"),
                    "sha512h" | "sha512h2" => format!("{op_name} {{0:q}}, {{1:q}}, {{2:v}}.2d"),
                    _ => format!("{op_name} {{0:v}}.2d, {{1:v}}.2d, {{2:v}}.2d"),
                };
                let v0 = read_v(bx, 0, ret_ir);
                let v1 = read_v(bx, 1, ret_ir);
                let v2 = read_v(bx, 2, ret_ir);
                let asm = AsmData {
                    template,
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "vreg".to_owned(),
                            in_value: v0,
                            out_ty: ret_ir,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: v1,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: v2,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: opts,
                };
                if let Some(res) = bx.emit_inline_asm(ret_ir, asm) {
                    return Some(bx.ssa(res, ret_ir));
                }
            }
            _ => {}
        }
    }

    // AArch64 NEON binary float ops: `fmax`/`fmin` (NaN-propagating), `fmaxnm`/`fminnm`,
    // `frecps`/`frsqrts`, and pairwise `faddp`/`fmaxp`/`fminp`/`fmaxnmp`/`fminnmp`.
    if bx.cx().target.arch == wz_target::Arch::AArch64
        && args.len() == 2
        && let Some(neon_rest) = llvm_name.strip_prefix("llvm.aarch64.neon.")
        && let Some((op_tag, _)) = neon_rest.split_once('.')
        && matches!(
            op_tag,
            "fmax"
                | "fmin"
                | "fmaxnm"
                | "fminnm"
                | "frecps"
                | "frsqrts"
                | "faddp"
                | "fmaxp"
                | "fminp"
                | "fmaxnmp"
                | "fminnmp"
        )
    {
        let is_pairwise = matches!(op_tag, "faddp" | "fmaxp" | "fminp" | "fmaxnmp" | "fminnmp");
        if let Some(shape) = SimdShape::from_layout(bx, args[0].layout)
            && matches!(shape.elem_ir, TypeId::F32 | TypeId::F64)
        {
            let a_raw = read_simd_val(bx, args[0], shape);
            let b_raw = read_simd_val(bx, args[1], shape);
            if matches!(op_tag, "fmaxnm" | "fminnm")
                && let Some(vty) = shape.native_vec_ty()
            {
                let va = bx.ensure_scalar(a_raw, vty);
                let vb = bx.ensure_scalar(b_raw, vty);
                let ir_op = if op_tag == "fmaxnm" {
                    Opcode::FMax
                } else {
                    Opcode::FMin
                };
                let r = bx.emit_inst(ir_op, vty, &[va.raw(), vb.raw()], 0, InstFlags::NONE);
                return Some(bx.ssa(r, vty));
            }
            if let Some((asm_ty, arr)) = neon_fp_vec_arr(shape) {
                let va = bx.ensure_scalar(a_raw, asm_ty);
                let vb = bx.ensure_scalar(b_raw, asm_ty);
                let tmpl = format!("{op_tag} {{0:v}}.{arr}, {{1:v}}.{arr}, {{2:v}}.{arr}");
                if let Some(res) = emit_aarch64_vreg_binop(bx, tmpl, va, vb, asm_ty) {
                    return Some(wrap_vec_asm_result(bx, res, asm_ty, ret_ty));
                }
            }
            if !is_pairwise && shape.lanes == 1 && shape.elem_ir == TypeId::F64 {
                let la = unpack_lanes(bx, a_raw, shape);
                let lb = unpack_lanes(bx, b_raw, shape);
                let out_v = match op_tag {
                    "fmaxnm" => bx.emit_inst(
                        Opcode::FMax,
                        TypeId::F64,
                        &[la[0].raw(), lb[0].raw()],
                        0,
                        InstFlags::NONE,
                    ),
                    "fminnm" => bx.emit_inst(
                        Opcode::FMin,
                        TypeId::F64,
                        &[la[0].raw(), lb[0].raw()],
                        0,
                        InstFlags::NONE,
                    ),
                    _ => emit_aarch64_vreg_binop(
                        bx,
                        format!("{op_tag} {{0:d}}, {{1:d}}, {{2:d}}"),
                        la[0],
                        lb[0],
                        TypeId::F64,
                    )?,
                };
                return Some(pack_vec_lanes_for_ret(bx, &[out_v], TypeId::F64, ret_ty));
            }
        } else if !is_pairwise
            && let WzType::Ir(fty) = ret_ty
            && matches!(fty, TypeId::F32 | TypeId::F64)
        {
            let a = bx.ensure_scalar(args[0].immediate(), fty);
            let b = bx.ensure_scalar(args[1].immediate(), fty);
            let res = match op_tag {
                "fmaxnm" => bx.emit_inst(Opcode::FMax, fty, &[a.raw(), b.raw()], 0, InstFlags::NONE),
                "fminnm" => bx.emit_inst(Opcode::FMin, fty, &[a.raw(), b.raw()], 0, InstFlags::NONE),
                _ => {
                    let rm = if fty == TypeId::F32 { "s" } else { "d" };
                    emit_aarch64_vreg_binop(
                        bx,
                        format!("{op_tag} {{0:{rm}}}, {{1:{rm}}}, {{2:{rm}}}"),
                        a,
                        b,
                        fty,
                    )?
                }
            };
            return Some(bx.ssa(res, fty));
        }
    }

    // AArch64 NEON unary estimate & rounding ops: `frecpe`, `frsqrte`, `frint*`
    // (`.2s`, `.4s`, `.2d`, `v1f64`, `f32`, `f64`).
    if bx.cx().target.arch == wz_target::Arch::AArch64
        && args.len() == 1
        && let Some(neon_rest) = llvm_name.strip_prefix("llvm.aarch64.neon.")
        && let Some((op_tag, _)) = neon_rest.split_once('.')
        && matches!(
            op_tag,
            "frecpe"
                | "frsqrte"
                | "frintn"
                | "frintm"
                | "frintp"
                | "frintz"
                | "frinta"
                | "frintx"
                | "frinti"
        )
    {
        if let Some(shape) = SimdShape::from_layout(bx, args[0].layout)
            && matches!(shape.elem_ir, TypeId::F32 | TypeId::F64)
        {
            let a_raw = read_simd_val(bx, args[0], shape);
            if let Some((asm_ty, arr)) = neon_fp_vec_arr(shape) {
                let va = bx.ensure_scalar(a_raw, asm_ty);
                let tmpl = format!("{op_tag} {{0:v}}.{arr}, {{1:v}}.{arr}");
                if let Some(res) = emit_aarch64_vreg_unop(bx, tmpl, va, asm_ty) {
                    return Some(wrap_vec_asm_result(bx, res, asm_ty, ret_ty));
                }
            }
            if shape.lanes == 1 && shape.elem_ir == TypeId::F64 {
                let la = unpack_lanes(bx, a_raw, shape);
                if let Some(res) = emit_aarch64_vreg_unop(
                    bx,
                    format!("{op_tag} {{0:d}}, {{1:d}}"),
                    la[0],
                    TypeId::F64,
                ) {
                    return Some(pack_vec_lanes_for_ret(bx, &[res], TypeId::F64, ret_ty));
                }
            }
        } else if let WzType::Ir(fty) = ret_ty
            && matches!(fty, TypeId::F32 | TypeId::F64)
        {
            let a = bx.ensure_scalar(args[0].immediate(), fty);
            let rm = if fty == TypeId::F32 { "s" } else { "d" };
            if let Some(res) = emit_aarch64_vreg_unop(
                bx,
                format!("{op_tag} {{0:{rm}}}, {{1:{rm}}}"),
                a,
                fty,
            ) {
                return Some(bx.ssa(res, fty));
            }
        }
    }

    // AArch64 NEON FP->int rounding conversions: `fcvt{n,a,m,p,z}{s,u}` (vector & scalar).
    if bx.cx().target.arch == wz_target::Arch::AArch64
        && args.len() == 1
        && let Some(neon_rest) = llvm_name.strip_prefix("llvm.aarch64.neon.")
        && let Some((op_tag, _)) = neon_rest.split_once('.')
        && matches!(
            op_tag,
            "fcvtns"
                | "fcvtnu"
                | "fcvtas"
                | "fcvtau"
                | "fcvtms"
                | "fcvtmu"
                | "fcvtps"
                | "fcvtpu"
                | "fcvtzs"
                | "fcvtzu"
        )
    {
        let is_signed = op_tag.ends_with('s');
        let frint_mnem = match &op_tag[4..5] {
            "n" => "frintn",
            "a" => "frinta",
            "m" => "frintm",
            "p" => "frintp",
            _ => "frintz",
        };
        if let Some(in_shape) = SimdShape::from_layout(bx, args[0].layout)
            && matches!(in_shape.elem_ir, TypeId::F32 | TypeId::F64)
            && let Some((out_elem, out_lanes, out_native_vty)) = wz_type_vec_info(bx, ret_ty)
            && out_elem.is_int()
            && out_lanes == in_shape.lanes
        {
            let a_raw = read_simd_val(bx, args[0], in_shape);
            if let Some((in_asm_ty, arr)) = neon_fp_vec_arr(in_shape)
                && in_shape.elem_ir.byte_size(8) == out_elem.byte_size(8)
            {
                let out_asm_ty = out_native_vty.unwrap_or(TypeId::I64);
                let va = bx.ensure_scalar(a_raw, in_asm_ty);
                let tmpl = format!("{op_tag} {{0:v}}.{arr}, {{1:v}}.{arr}");
                if let Some(res) = emit_aarch64_vreg_unop(bx, tmpl, va, out_asm_ty) {
                    return Some(wrap_vec_asm_result(bx, res, out_asm_ty, ret_ty));
                }
            }
            if in_shape.lanes == 1 && in_shape.elem_ir == TypeId::F64 && out_elem == TypeId::I64 {
                let la = unpack_lanes(bx, a_raw, in_shape);
                if let Some(res) = emit_aarch64_vreg_unop(
                    bx,
                    format!("{op_tag} {{0:d}}, {{1:d}}"),
                    la[0],
                    TypeId::I64,
                ) {
                    return Some(wrap_vec_asm_result(bx, res, TypeId::I64, ret_ty));
                }
            }
        } else if let WzType::Ir(in_ir) = bx.cx().immediate_backend_type(args[0].layout)
            && matches!(in_ir, TypeId::F32 | TypeId::F64)
            && let WzType::Ir(out_ir) = ret_ty
            && out_ir.is_int()
        {
            let a = bx.ensure_scalar(args[0].immediate(), in_ir);
            match (in_ir, out_ir) {
                (TypeId::F32, TypeId::I32) => {
                    if let Some(res) = emit_aarch64_vreg_unop(
                        bx,
                        format!("{op_tag} {{0:s}}, {{1:s}}"),
                        a,
                        TypeId::I32,
                    ) {
                        return Some(bx.ssa(res, TypeId::I32));
                    }
                }
                (TypeId::F64, TypeId::I64) => {
                    if let Some(res) = emit_aarch64_vreg_unop(
                        bx,
                        format!("{op_tag} {{0:d}}, {{1:d}}"),
                        a,
                        TypeId::I64,
                    ) {
                        return Some(bx.ssa(res, TypeId::I64));
                    }
                }
                (TypeId::F32, TypeId::I64) => {
                    let wide = bx.emit_inst(Opcode::FPExt, TypeId::F64, &[a.raw()], 0, InstFlags::NONE);
                    if let Some(res) = emit_aarch64_vreg_unop(
                        bx,
                        format!("{op_tag} {{0:d}}, {{1:d}}"),
                        wide,
                        TypeId::I64,
                    ) {
                        return Some(bx.ssa(res, TypeId::I64));
                    }
                }
                _ => {
                    let rm = if in_ir == TypeId::F32 { "s" } else { "d" };
                    if let Some(rounded) = emit_aarch64_vreg_unop(
                        bx,
                        format!("{frint_mnem} {{0:{rm}}}, {{1:{rm}}}"),
                        a,
                        in_ir,
                    ) {
                        let sat_op = if is_signed {
                            Opcode::FPToSISat
                        } else {
                            Opcode::FPToUISat
                        };
                        let res = bx.emit_inst(sat_op, out_ir, &[rounded.raw()], 0, InstFlags::NONE);
                        return Some(bx.ssa(res, out_ir));
                    }
                }
            }
        }
    }

    // AArch64 NEON signed/unsigned variable shift (`sshl`/`ushl`): shift count is signed per lane.
    if bx.cx().target.arch == wz_target::Arch::AArch64
        && args.len() == 2
        && (llvm_name.starts_with("llvm.aarch64.neon.sshl.")
            || llvm_name.starts_with("llvm.aarch64.neon.ushl."))
    {
        let mnem = if llvm_name.starts_with("llvm.aarch64.neon.sshl.") {
            "sshl"
        } else {
            "ushl"
        };
        if let Some(shape) = SimdShape::from_layout(bx, args[0].layout)
            && !shape.elem_is_float
            && let Some((raw_asm_ty, arr)) = neon_int_vec_arr(shape)
        {
            let (asm_ty, is_vec64) = if raw_asm_ty == TypeId::I64
                && let Some((_, _, vty_128)) = aarch64_vec64_shape_info(shape)
            {
                (vty_128, true)
            } else {
                (raw_asm_ty, false)
            };
            let a_raw = read_simd_val(bx, args[0], shape);
            let b_raw = read_simd_val(bx, args[1], shape);
            // Lower constant negative shift counts directly to immediate `ushr`/`sshr`,
            // positive shifts to full-128-bit `ConstVec` `Opcode::Shl` (direct `shl #imm`),
            // and 0 to identity instead of emitting `neg`/`ushl`.
            if let Some(raw_shift) = eval_aarch64_shift_splat_u64(bx, b_raw, shape) {
                if (raw_shift as u8 as i8) == 0 && ret_ty == shape.wz_ty {
                    return Some(a_raw);
                }
                let elem_bits = u32::from(shape.elem_ir.int_bits().unwrap_or(0));
                if let Some(imm) = eval_aarch64_neg_shift_imm(raw_shift, elem_bits) {
                    let shr_mnem = if mnem == "sshl" { "sshr" } else { "ushr" };
                    let va = if is_vec64 {
                        pack_aarch64_vec64_to_v128(bx, a_raw, shape, asm_ty)
                    } else {
                        bx.ensure_scalar(a_raw, asm_ty)
                    };
                    let tmpl = format!("{shr_mnem} {{0:v}}.{arr}, {{1:v}}.{arr}, #{imm}");
                    if let Some(res) = emit_aarch64_vreg_unop(bx, tmpl, va, asm_ty) {
                        return Some(if is_vec64 {
                            wrap_v128_low64(bx, res, ret_ty)
                        } else {
                            wrap_vec_asm_result(bx, res, asm_ty, ret_ty)
                        });
                    }
                }
                if let Some(imm) = eval_aarch64_pos_shift_imm(raw_shift, elem_bits) {
                    let va = if is_vec64 {
                        pack_aarch64_vec64_to_v128(bx, a_raw, shape, asm_ty)
                    } else {
                        bx.ensure_scalar(a_raw, asm_ty)
                    };
                    let v_sh = if asm_ty.is_vec() {
                        hoist_aarch64_const_vec_splat(bx, asm_ty, shape.elem_ir, imm)
                    } else {
                        bx.hoist_const_int(asm_ty, imm)
                    };
                    let res = bx.emit_inst(
                        Opcode::Shl,
                        asm_ty,
                        &[va.raw(), v_sh.raw()],
                        0,
                        InstFlags::NONE,
                    );
                    return Some(if is_vec64 {
                        wrap_v128_low64(bx, res, ret_ty)
                    } else {
                        wrap_vec_asm_result(bx, res, asm_ty, ret_ty)
                    });
                }
            }
            let (va, vb) = if is_vec64 {
                (
                    pack_aarch64_vec64_to_v128(bx, a_raw, shape, asm_ty),
                    pack_aarch64_vec64_to_v128(bx, b_raw, shape, asm_ty),
                )
            } else {
                (bx.ensure_scalar(a_raw, asm_ty), bx.ensure_scalar(b_raw, asm_ty))
            };
            let tmpl = format!("{mnem} {{0:v}}.{arr}, {{1:v}}.{arr}, {{2:v}}.{arr}");
            if let Some(res) = emit_aarch64_vreg_binop(bx, tmpl, va, vb, asm_ty) {
                return Some(if is_vec64 {
                    wrap_v128_low64(bx, res, ret_ty)
                } else {
                    wrap_vec_asm_result(bx, res, asm_ty, ret_ty)
                });
            }
        } else if ret_ty == WzType::Ir(TypeId::I64) {
            let a = bx.ensure_scalar(args[0].immediate(), TypeId::I64);
            let b = bx.ensure_scalar(args[1].immediate(), TypeId::I64);
            let tmpl = format!("{mnem} {{0:v}}.2d, {{1:v}}.2d, {{2:v}}.2d");
            if let Some(res) = emit_aarch64_vreg_binop(bx, tmpl, a, b, TypeId::I64) {
                return Some(bx.ssa(res, TypeId::I64));
            }
        }
    }

    // AArch64 NEON saturating narrow (`sqxtn`/`uqxtn`): `v8i16->v8i8`, `v4i32->v4i16`, `v2i64->v2i32`.
    if bx.cx().target.arch == wz_target::Arch::AArch64
        && args.len() == 1
        && (llvm_name.starts_with("llvm.aarch64.neon.sqxtn.")
            || llvm_name.starts_with("llvm.aarch64.neon.uqxtn."))
        && let Some(in_shape) = SimdShape::from_layout(bx, args[0].layout)
        && let Some(in_vty) = in_shape.native_vec_ty()
        && let Some((out_elem, out_lanes, None)) = wz_type_vec_info(bx, ret_ty)
        && out_lanes == in_shape.lanes
        && let Some((dst_arr, src_arr)) = match (in_vty, out_elem) {
            (TypeId::V128_I16, TypeId::I8) => Some(("8b", "8h")),
            (TypeId::V128_I32, TypeId::I16) => Some(("4h", "4s")),
            (TypeId::V128_I64, TypeId::I32) => Some(("2s", "2d")),
            _ => None,
        }
    {
        let mnem = if llvm_name.starts_with("llvm.aarch64.neon.sqxtn.") {
            "sqxtn"
        } else {
            "uqxtn"
        };
        let a_raw = read_simd_val(bx, args[0], in_shape);
        let va = bx.ensure_scalar(a_raw, in_vty);
        let tmpl = format!("{mnem} {{0:v}}.{dst_arr}, {{1:v}}.{src_arr}");
        if let Some(res) = emit_aarch64_vreg_unop(bx, tmpl, va, TypeId::I64) {
            return Some(wrap_vec_asm_result(bx, res, TypeId::I64, ret_ty));
        }
    }

    // Generic LLVM saturating FP->int intrinsics: `llvm.fptosi.sat.*` & `llvm.fptoui.sat.*`
    // (works on BOTH AArch64 and x86_64 for scalar and vector forms).
    if args.len() == 1
        && (llvm_name.starts_with("llvm.fptosi.sat.") || llvm_name.starts_with("llvm.fptoui.sat."))
    {
        let is_signed = llvm_name.starts_with("llvm.fptosi.sat.");
        let sat_op = if is_signed {
            Opcode::FPToSISat
        } else {
            Opcode::FPToUISat
        };
        if let Some(in_shape) = SimdShape::from_layout(bx, args[0].layout)
            && matches!(in_shape.elem_ir, TypeId::F32 | TypeId::F64)
            && let Some((out_elem, out_lanes, out_native_vty)) = wz_type_vec_info(bx, ret_ty)
            && out_elem.is_int()
            && out_lanes == in_shape.lanes
        {
            let a_raw = read_simd_val(bx, args[0], in_shape);
            if bx.cx().target.arch == wz_target::Arch::AArch64 {
                let mnem = if is_signed { "fcvtzs" } else { "fcvtzu" };
                if let Some((in_asm_ty, arr)) = neon_fp_vec_arr(in_shape)
                    && in_shape.elem_ir.byte_size(8) == out_elem.byte_size(8)
                {
                    let out_asm_ty = out_native_vty.unwrap_or(TypeId::I64);
                    let va = bx.ensure_scalar(a_raw, in_asm_ty);
                    let tmpl = format!("{mnem} {{0:v}}.{arr}, {{1:v}}.{arr}");
                    if let Some(res) = emit_aarch64_vreg_unop(bx, tmpl, va, out_asm_ty) {
                        return Some(wrap_vec_asm_result(bx, res, out_asm_ty, ret_ty));
                    }
                }
                if in_shape.lanes == 1 && in_shape.elem_ir == TypeId::F64 && out_elem == TypeId::I64 {
                    let la = unpack_lanes(bx, a_raw, in_shape);
                    if let Some(res) = emit_aarch64_vreg_unop(
                        bx,
                        format!("{mnem} {{0:d}}, {{1:d}}"),
                        la[0],
                        TypeId::I64,
                    ) {
                        return Some(wrap_vec_asm_result(bx, res, TypeId::I64, ret_ty));
                    }
                }
            }
            let lanes = unpack_lanes(bx, a_raw, in_shape);
            let out: Vec<ValueId> = lanes
                .into_iter()
                .map(|x| bx.emit_inst(sat_op, out_elem, &[x.raw()], 0, InstFlags::NONE))
                .collect();
            return Some(pack_vec_lanes_for_ret(bx, &out, out_elem, ret_ty));
        }
        if let WzType::Ir(in_ir) = bx.cx().immediate_backend_type(args[0].layout)
            && matches!(in_ir, TypeId::F32 | TypeId::F64)
            && let WzType::Ir(out_ir) = ret_ty
            && out_ir.is_int()
        {
            let a = bx.ensure_scalar(args[0].immediate(), in_ir);
            let r = bx.emit_inst(sat_op, out_ir, &[a.raw()], 0, InstFlags::NONE);
            return Some(bx.ssa(r, out_ir));
        }
    }

    // Generic LLVM round-ties-to-even (`llvm.roundeven.*`, `llvm.rint.*`, `llvm.nearbyint.*`)
    // — uses 1-instruction `frintn` on AArch64 (never `frinta`) and `rintf`/`rint` elsewhere.
    if args.len() == 1
        && (llvm_name.starts_with("llvm.roundeven.")
            || llvm_name.starts_with("llvm.rint.")
            || llvm_name.starts_with("llvm.nearbyint."))
    {
        if let Some(shape) = SimdShape::from_layout(bx, args[0].layout)
            && matches!(shape.elem_ir, TypeId::F32 | TypeId::F64)
        {
            let a_raw = read_simd_val(bx, args[0], shape);
            if bx.cx().target.arch == wz_target::Arch::AArch64
                && let Some((asm_ty, arr)) = neon_fp_vec_arr(shape)
            {
                let va = bx.ensure_scalar(a_raw, asm_ty);
                let tmpl = format!("frintn {{0:v}}.{arr}, {{1:v}}.{arr}");
                if let Some(res) = emit_aarch64_vreg_unop(bx, tmpl, va, asm_ty) {
                    return Some(wrap_vec_asm_result(bx, res, asm_ty, ret_ty));
                }
            }
            let lanes = unpack_lanes(bx, a_raw, shape);
            let mut out = Vec::with_capacity(lanes.len());
            for x in lanes {
                out.push(emit_scalar_roundeven(bx, x, shape.elem_ir)?);
            }
            return Some(pack_vec_lanes_for_ret(bx, &out, shape.elem_ir, ret_ty));
        }
        if let WzType::Ir(fty) = ret_ty
            && matches!(fty, TypeId::F32 | TypeId::F64)
        {
            let a = bx.ensure_scalar(args[0].immediate(), fty);
            let res = emit_scalar_roundeven(bx, a, fty)?;
            return Some(bx.ssa(res, fty));
        }
    }

    // Generic LLVM unary FP intrinsics: `fabs`, `sqrt`, `floor`, `ceil`, `trunc`, `round` (scalar & vector).
    if args.len() == 1
        && let Some((ir_op, neon_mnem)) = if llvm_name.starts_with("llvm.fabs.") {
            Some((Opcode::FAbs, "fabs"))
        } else if llvm_name.starts_with("llvm.sqrt.") {
            Some((Opcode::FSqrt, "fsqrt"))
        } else if llvm_name.starts_with("llvm.floor.") {
            Some((Opcode::FFloor, "frintm"))
        } else if llvm_name.starts_with("llvm.ceil.") {
            Some((Opcode::FCeil, "frintp"))
        } else if llvm_name.starts_with("llvm.trunc.") {
            Some((Opcode::FTrunc, "frintz"))
        } else if llvm_name.starts_with("llvm.round.") {
            Some((Opcode::FRound, "frinta"))
        } else {
            None
        }
    {
        let native_vec_ok = bx.cx().target.arch == wz_target::Arch::AArch64
            || matches!(ir_op, Opcode::FAbs | Opcode::FSqrt);
        if let WzType::Ir(vty) = ret_ty
            && (is_f32_or_f64_scalar(vty) || (is_f32_or_f64_vec(vty) && native_vec_ok))
        {
            let raw = SimdShape::from_layout(bx, args[0].layout)
                .map(|s| read_simd_val(bx, args[0], s))
                .unwrap_or_else(|| args[0].immediate());
            let a = bx.ensure_scalar(raw, vty);
            let r = bx.emit_inst(ir_op, vty, &[a.raw()], 0, InstFlags::NONE);
            return Some(bx.ssa(r, vty));
        }
        if let Some(shape) = SimdShape::from_layout(bx, args[0].layout)
            && matches!(shape.elem_ir, TypeId::F32 | TypeId::F64)
        {
            let a_raw = read_simd_val(bx, args[0], shape);
            if bx.cx().target.arch == wz_target::Arch::AArch64
                && let Some((asm_ty, arr)) = neon_fp_vec_arr(shape)
            {
                let va = bx.ensure_scalar(a_raw, asm_ty);
                let tmpl = format!("{neon_mnem} {{0:v}}.{arr}, {{1:v}}.{arr}");
                if let Some(res) = emit_aarch64_vreg_unop(bx, tmpl, va, asm_ty) {
                    return Some(wrap_vec_asm_result(bx, res, asm_ty, ret_ty));
                }
            }
            let lanes = unpack_lanes(bx, a_raw, shape);
            let out: Vec<ValueId> = lanes
                .into_iter()
                .map(|x| bx.emit_inst(ir_op, shape.elem_ir, &[x.raw()], 0, InstFlags::NONE))
                .collect();
            return Some(pack_vec_lanes_for_ret(bx, &out, shape.elem_ir, ret_ty));
        }
    }

    // Generic LLVM binary FP intrinsics: `copysign`, `minnum`, `maxnum`, `minimum`, `maximum`.
    if args.len() == 2 {
        if llvm_name.starts_with("llvm.copysign.")
            || llvm_name.starts_with("llvm.minnum.")
            || llvm_name.starts_with("llvm.maxnum.")
        {
            let (ir_op, neon_mnem) = if llvm_name.starts_with("llvm.copysign.") {
                (Opcode::FCopySign, None)
            } else if llvm_name.starts_with("llvm.minnum.") {
                (Opcode::FMin, Some("fminnm"))
            } else {
                (Opcode::FMax, Some("fmaxnm"))
            };
            let native_vec_ok = bx.cx().target.arch == wz_target::Arch::AArch64;
            if let WzType::Ir(vty) = ret_ty
                && (is_f32_or_f64_scalar(vty) || (is_f32_or_f64_vec(vty) && native_vec_ok))
            {
                let a_raw = SimdShape::from_layout(bx, args[0].layout)
                    .map(|s| read_simd_val(bx, args[0], s))
                    .unwrap_or_else(|| args[0].immediate());
                let b_raw = SimdShape::from_layout(bx, args[1].layout)
                    .map(|s| read_simd_val(bx, args[1], s))
                    .unwrap_or_else(|| args[1].immediate());
                let a = bx.ensure_scalar(a_raw, vty);
                let b = bx.ensure_scalar(b_raw, vty);
                let r = bx.emit_inst(ir_op, vty, &[a.raw(), b.raw()], 0, InstFlags::NONE);
                return Some(bx.ssa(r, vty));
            }
            if let Some(shape) = SimdShape::from_layout(bx, args[0].layout)
                && matches!(shape.elem_ir, TypeId::F32 | TypeId::F64)
            {
                let a_raw = read_simd_val(bx, args[0], shape);
                let b_raw = read_simd_val(bx, args[1], shape);
                if bx.cx().target.arch == wz_target::Arch::AArch64
                    && let Some(mnem) = neon_mnem
                    && let Some((asm_ty, arr)) = neon_fp_vec_arr(shape)
                {
                    let va = bx.ensure_scalar(a_raw, asm_ty);
                    let vb = bx.ensure_scalar(b_raw, asm_ty);
                    let tmpl = format!("{mnem} {{0:v}}.{arr}, {{1:v}}.{arr}, {{2:v}}.{arr}");
                    if let Some(res) = emit_aarch64_vreg_binop(bx, tmpl, va, vb, asm_ty) {
                        return Some(wrap_vec_asm_result(bx, res, asm_ty, ret_ty));
                    }
                }
                let la = unpack_lanes(bx, a_raw, shape);
                let lb = unpack_lanes(bx, b_raw, shape);
                let out: Vec<ValueId> = la
                    .into_iter()
                    .zip(lb)
                    .map(|(x, y)| {
                        bx.emit_inst(ir_op, shape.elem_ir, &[x.raw(), y.raw()], 0, InstFlags::NONE)
                    })
                    .collect();
                return Some(pack_vec_lanes_for_ret(bx, &out, shape.elem_ir, ret_ty));
            }
        }
        if llvm_name.starts_with("llvm.minimum.") || llvm_name.starts_with("llvm.maximum.") {
            let is_max = llvm_name.starts_with("llvm.maximum.");
            if let Some(shape) = SimdShape::from_layout(bx, args[0].layout)
                && matches!(shape.elem_ir, TypeId::F32 | TypeId::F64)
            {
                let a_raw = read_simd_val(bx, args[0], shape);
                let b_raw = read_simd_val(bx, args[1], shape);
                if bx.cx().target.arch == wz_target::Arch::AArch64
                    && let Some((asm_ty, arr)) = neon_fp_vec_arr(shape)
                {
                    let mnem = if is_max { "fmax" } else { "fmin" };
                    let va = bx.ensure_scalar(a_raw, asm_ty);
                    let vb = bx.ensure_scalar(b_raw, asm_ty);
                    let tmpl = format!("{mnem} {{0:v}}.{arr}, {{1:v}}.{arr}, {{2:v}}.{arr}");
                    if let Some(res) = emit_aarch64_vreg_binop(bx, tmpl, va, vb, asm_ty) {
                        return Some(wrap_vec_asm_result(bx, res, asm_ty, ret_ty));
                    }
                }
                let la = unpack_lanes(bx, a_raw, shape);
                let lb = unpack_lanes(bx, b_raw, shape);
                let mut out = Vec::with_capacity(la.len());
                for (x, y) in la.into_iter().zip(lb) {
                    out.push(emit_scalar_ieee_min_max(bx, x, y, shape.elem_ir, is_max)?);
                }
                return Some(pack_vec_lanes_for_ret(bx, &out, shape.elem_ir, ret_ty));
            }
            if let WzType::Ir(fty) = ret_ty
                && matches!(fty, TypeId::F32 | TypeId::F64)
            {
                let a = bx.ensure_scalar(args[0].immediate(), fty);
                let b = bx.ensure_scalar(args[1].immediate(), fty);
                let res = emit_scalar_ieee_min_max(bx, a, b, fty, is_max)?;
                return Some(bx.ssa(res, fty));
            }
        }
    }

    if (llvm_name.contains(".sqrt.")
        || llvm_name.contains("sqrtps")
        || llvm_name.contains("sqrtpd"))
        && args.len() == 1
        && let WzType::Ir(vty) = ret_ty
        && (vty.is_float() || vty.is_float_vec())
    {
        let a = bx.ensure_scalar(args[0].immediate(), vty);
        let r = bx.emit_inst(Opcode::FSqrt, vty, &[a.raw()], 0, InstFlags::NONE);
        return Some(bx.ssa(r, vty));
    }

    crate::vendor_intrinsics::try_lower_table_vendor_intrinsic(bx, llvm_name, args, ret_ty)
}

#[cfg(test)]
mod tests {
    use super::{eval_ssa_const_u128, match_unpacked_lane_i64, recover_packed_i64_or_splat, RecoveredVec64};
    use wz_ir::{AsmData, AsmOperandKind, CallingConv, InstFlags, ModuleBuilder, Opcode, TargetSpec, TypeId};

    #[test]
    fn eval_ssa_const_u128_sign_extends_sext_operands() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function("f", vec![], vec![TypeId::I16], CallingConv::Rust);
        let (sext_v, masked_v, zext_v);
        {
            let mut fb = mb.build_function(fid);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c1 = fb.const_int(TypeId::I1, 1);
            let c7 = fb.const_int(TypeId::I16, 7);
            sext_v = fb.cast(Opcode::SExt, c1, TypeId::I16);
            masked_v = fb.binop(Opcode::And, InstFlags::NONE, sext_v, c7);
            zext_v = fb.cast(Opcode::ZExt, c1, TypeId::I16);
            fb.ret(&[masked_v]);
            fb.finish();
        }
        let m = mb.finish();
        let f = m.defined_func(fid).unwrap();
        assert_eq!(eval_ssa_const_u128(f, sext_v, 8), Some(0xFFFF));
        assert_eq!(eval_ssa_const_u128(f, masked_v, 8), Some(7));
        assert_eq!(eval_ssa_const_u128(f, zext_v, 8), Some(1));
    }

    #[test]
    fn eval_ssa_const_u128_evaluates_packed_i64_splat_arith() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function("splat_eval", vec![], vec![TypeId::I64], CallingConv::Rust);
        let (mul_splat, shl_or_splat, shr_val);
        {
            let mut fb = mb.build_function(fid);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let c3 = fb.const_int(TypeId::I32, 3);
            let z3 = fb.cast(Opcode::ZExt, c3, TypeId::I64);
            let rep = fb.const_int(TypeId::I64, 0x0000_0001_0000_0001);
            mul_splat = fb.binop(Opcode::Mul, InstFlags::NONE, z3, rep);
            let sh32 = fb.const_int(TypeId::I64, 32);
            let hi = fb.binop(Opcode::Shl, InstFlags::NONE, z3, sh32);
            shl_or_splat = fb.binop(Opcode::Or, InstFlags::NONE, z3, hi);
            shr_val = fb.binop(Opcode::LShr, InstFlags::NONE, shl_or_splat, sh32);
            fb.ret(&[mul_splat]);
            fb.finish();
        }
        let m = mb.finish();
        let f = m.defined_func(fid).unwrap();
        assert_eq!(eval_ssa_const_u128(f, mul_splat, 8), Some(0x0000_0003_0000_0003));
        assert_eq!(eval_ssa_const_u128(f, shl_or_splat, 8), Some(0x0000_0003_0000_0003));
        assert_eq!(eval_ssa_const_u128(f, shr_val, 8), Some(3));
    }

    #[test]
    fn recover_packed_i64_matches_unpacked_2s_lanes_and_splat() {
        let mut mb = ModuleBuilder::new(TargetSpec::host());
        let fid = mb.declare_function(
            "recover_2s",
            vec![TypeId::I64, TypeId::I32],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (p0, p1, l0, l1);
        {
            let mut fb = mb.build_function(fid);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            p0 = fb.param(0);
            p1 = fb.param(1);
            let sh32 = fb.const_int(TypeId::I64, 32);
            let hi = fb.binop(Opcode::LShr, InstFlags::NONE, p0, sh32);
            l0 = fb.cast(Opcode::Trunc, p0, TypeId::I32);
            l1 = fb.cast(Opcode::Trunc, hi, TypeId::I32);
            fb.ret(&[p0]);
            fb.finish();
        }
        let m = mb.finish();
        let f = m.defined_func(fid).unwrap();
        assert_eq!(match_unpacked_lane_i64(f, l0, 0, 32), Some(p0));
        assert_eq!(match_unpacked_lane_i64(f, l1, 1, 32), Some(p0));
        assert!(matches!(
            recover_packed_i64_or_splat(f, &[l0, l1], 32),
            Some(RecoveredVec64::Ssa(v)) if v == p0
        ));
        assert!(matches!(
            recover_packed_i64_or_splat(f, &[p1, p1], 32),
            Some(RecoveredVec64::Splat(v)) if v == p1
        ));
    }

    #[test]
    fn aarch64_vec64_splat_ir_verifies_for_supported_lane_widths() {
        assert_eq!(super::aarch64_vec64_splat_vty(TypeId::I8, 8), Some(TypeId::V128_I8));
        assert_eq!(super::aarch64_vec64_splat_vty(TypeId::I16, 16), Some(TypeId::V128_I16));
        assert_eq!(super::aarch64_vec64_splat_vty(TypeId::I32, 32), Some(TypeId::V128_I32));
        assert_eq!(super::aarch64_vec64_splat_vty(TypeId::I64, 64), None);
        assert_eq!(super::aarch64_vec64_splat_vty(TypeId::I16, 32), None);

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        for (name, elem_ty, bits) in [
            ("splat_8b", TypeId::I8, 8),
            ("splat_4h", TypeId::I16, 16),
            ("splat_2s", TypeId::I32, 32),
        ] {
            let vty_128 = super::aarch64_vec64_splat_vty(elem_ty, bits).unwrap();
            let fid = mb.declare_function(name, vec![elem_ty], vec![TypeId::I64], CallingConv::Rust);
            let mut fb = mb.build_function(fid);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let p = fb.param(0);
            let splat_v = fb.vec_splat(p, vty_128);
            let out_v64 = fb.cast(Opcode::Bitcast, splat_v, TypeId::V128_I64);
            let res = fb.vec_extract_lane(out_v64, 0);
            fb.ret(&[res]);
            fb.finish();
        }
        let m = mb.finish();
        if let Err(errs) = wz_ir::verify_module(&m) {
            panic!("aarch64 vec64 splat IR failed verification: {errs:?}");
        }
    }

    #[test]
    fn match_aarch64_vec64_mul_and_unwrap_lane0_preserve_v128_chains() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "zmij_2s_chain",
            vec![TypeId::I64, TypeId::I32],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (extracted, wrong_lane, p0, p1);
        {
            let mut fb = mb.build_function(fid);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            p0 = fb.param(0);
            p1 = fb.param(1);
            let z = fb.const_zero(TypeId::V128_I64);
            let ins = fb.vec_insert_lane(z, 0, p0);
            let v_a = fb.cast(Opcode::Bitcast, ins, TypeId::V128_I32);
            let c9 = fb.const_int(TypeId::I32, 9);
            let v_c9 = fb.vec_splat(c9, TypeId::V128_I32);
            let v_shr = fb.binop(Opcode::LShr, InstFlags::NONE, v_a, v_c9);
            let v_b = fb.vec_splat(p1, TypeId::V128_I32);
            let v_mul = fb.binop(Opcode::Mul, InstFlags::NONE, v_shr, v_b);
            let out_v64 = fb.cast(Opcode::Bitcast, v_mul, TypeId::V128_I64);
            extracted = fb.vec_extract_lane(out_v64, 0);
            wrong_lane = fb.vec_extract_lane(out_v64, 1);
            fb.ret(&[extracted]);
            fb.finish();
        }
        let m = mb.finish();
        wz_ir::verify_module(&m).expect("zmij 2s chain IR must verify");
        let f = m.defined_func(fid).unwrap();
        assert!(super::unwrap_v128_extract_lane0(f, extracted).is_some());
        assert_eq!(super::unwrap_v128_extract_lane0(f, wrong_lane), None);

        let (rec_a, rec_b) = super::match_aarch64_vec64_mul_from_v128(
            f,
            extracted,
            TypeId::V128_I32,
            2,
            32,
        )
        .expect("must match V128 Mul chain");
        assert!(matches!(rec_a, RecoveredVec64::V128(_)));
        assert!(matches!(rec_b, RecoveredVec64::Splat(v) if v == p1));

        // Wrong vector type must fail to match.
        assert!(
            super::match_aarch64_vec64_mul_from_v128(f, extracted, TypeId::V128_I16, 4, 16)
                .is_none()
        );
        // Constant splat operand recovers packed 64-bit constant directly.
        let mut mb2 = ModuleBuilder::new(target);
        let fid2 = mb2.declare_function(
            "zmij_4h_const",
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (ext2, src2);
        {
            let mut fb = mb2.build_function(fid2);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            src2 = fb.param(0);
            let z = fb.const_zero(TypeId::V128_I64);
            let ins = fb.vec_insert_lane(z, 0, src2);
            let va = fb.cast(Opcode::Bitcast, ins, TypeId::V128_I16);
            let c5 = fb.const_int(TypeId::I16, 5);
            let vc = fb.vec_splat(c5, TypeId::V128_I16);
            let vm = fb.binop(Opcode::Mul, InstFlags::NONE, va, vc);
            let v64 = fb.cast(Opcode::Bitcast, vm, TypeId::V128_I64);
            ext2 = fb.vec_extract_lane(v64, 0);
            fb.ret(&[ext2]);
            fb.finish();
        }
        let m2 = mb2.finish();
        wz_ir::verify_module(&m2).expect("zmij 4h const IR must verify");
        let f2 = m2.defined_func(fid2).unwrap();
        let (ra2, rb2) =
            super::match_aarch64_vec64_mul_from_v128(f2, ext2, TypeId::V128_I16, 4, 16)
                .expect("must match 4h V128 Mul chain");
        assert!(matches!(ra2, RecoveredVec64::Ssa(v) if v == src2));
        assert!(matches!(rb2, RecoveredVec64::Const(0x0005_0005_0005_0005)));
    }

    #[test]
    fn eval_aarch64_neg_shift_imm_and_vec64_shape_mapping() {
        assert_eq!(super::eval_aarch64_neg_shift_imm((-1i32) as u32 as u64, 32), Some(1));
        assert_eq!(super::eval_aarch64_neg_shift_imm((-9i32) as u32 as u64, 32), Some(9));
        assert_eq!(super::eval_aarch64_neg_shift_imm((-32i32) as u32 as u64, 32), Some(32));
        assert_eq!(super::eval_aarch64_neg_shift_imm((-33i32) as u32 as u64, 32), None);
        assert_eq!(super::eval_aarch64_neg_shift_imm(0, 32), None);
        assert_eq!(super::eval_aarch64_neg_shift_imm(9, 32), None);
        assert_eq!(super::eval_aarch64_neg_shift_imm((-8i8) as u8 as u64, 8), Some(8));
        assert_eq!(super::eval_aarch64_neg_shift_imm((-128i8) as u8 as u64, 8), None);
        assert_eq!(super::eval_aarch64_neg_shift_imm((-64i64) as u64, 64), Some(64));
        assert_eq!(super::eval_aarch64_neg_shift_imm((-65i64) as u64, 64), None);
    }

    #[test]
    fn unwrap_v128_chain_survives_bitcast_and_repacked_2x32_softvec() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "zmij_v128_no_roundtrip",
            vec![TypeId::V128_I32],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (repacked, inner_v, bad_lane);
        {
            let mut fb = mb.build_function(fid);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            inner_v = fb.param(0);
            let v64 = fb.cast(Opcode::Bitcast, inner_v, TypeId::V128_I64);
            let ext0 = fb.vec_extract_lane(v64, 0);
            bad_lane = fb.vec_extract_lane(v64, 1);
            // Simulate `unpack_ir_to_agg` + `pack_value_to_ir` for `2x32` SoftVec.
            let c32 = fb.const_int(TypeId::I64, 32);
            let lo32 = fb.cast(Opcode::Trunc, ext0, TypeId::I32);
            let hi_sh = fb.binop(Opcode::LShr, InstFlags::NONE, ext0, c32);
            let hi32 = fb.cast(Opcode::Trunc, hi_sh, TypeId::I32);
            let lo64 = fb.cast(Opcode::ZExt, lo32, TypeId::I64);
            let hi64 = fb.cast(Opcode::ZExt, hi32, TypeId::I64);
            let hi_placed = fb.binop(Opcode::Shl, InstFlags::NONE, hi64, c32);
            repacked = fb.binop(Opcode::Or, InstFlags::NONE, lo64, hi_placed);
            fb.ret(&[repacked]);
            fb.finish();
        }
        let m = mb.finish();
        wz_ir::verify_module(&m).expect("repacked 2x32 chain IR must verify");
        let f = m.defined_func(fid).unwrap();
        assert_eq!(super::unwrap_v128_extract_lane0(f, repacked), Some(inner_v));
        assert_eq!(super::unwrap_v128_extract_lane0(f, bad_lane), None);
    }

    #[test]
    fn eval_ssa_const_u128_handles_ashr_vec_extract_and_offset_slot_load() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "eval_const_shift_extract",
            vec![],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (ashr_v, splat_ext, slot_hi, vol_load, after_atomic);
        {
            let mut fb = mb.build_function(fid);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let neg8 = fb.const_int(TypeId::I32, (-8i32) as u32 as u128);
            let one = fb.const_int(TypeId::I32, 1);
            ashr_v = fb.binop(Opcode::AShr, InstFlags::NONE, neg8, one);
            let c9 = fb.const_int(TypeId::I32, 9);
            let vsplat = fb.vec_splat(c9, TypeId::V128_I32);
            let v64 = fb.cast(Opcode::Bitcast, vsplat, TypeId::V128_I64);
            splat_ext = fb.vec_extract_lane(v64, 0);
            let slot = fb.create_slot(8, 8);
            let base = fb.addr_of_slot(slot);
            let packed = fb.const_int(TypeId::I64, 0x0000_0009_0000_0009);
            fb.store(base, packed, 8);
            let off4 = fb.const_int(TypeId::I64, 4);
            let ptr4 = fb.ptr_offset(base, off4);
            slot_hi = fb.load(ptr4, TypeId::I32, 4);
            vol_load = fb.load_with_flags(ptr4, TypeId::I32, 4, InstFlags::VOLATILE);
            let zero32 = fb.const_int(TypeId::I32, 0);
            fb.atomic_store(ptr4, zero32, 4, wz_ir::AtomicOrder::Release);
            after_atomic = fb.load(ptr4, TypeId::I32, 4);
            fb.ret(&[splat_ext]);
            fb.finish();
        }
        let m = mb.finish();
        wz_ir::verify_module(&m).expect("const eval IR must verify");
        let f = m.defined_func(fid).unwrap();
        assert_eq!(eval_ssa_const_u128(f, ashr_v, 8), Some((-4i32) as u32 as u128));
        assert_eq!(eval_ssa_const_u128(f, splat_ext, 8), Some(0x0000_0009_0000_0009));
        assert_eq!(eval_ssa_const_u128(f, slot_hi, 8), Some(9));
        assert_eq!(eval_ssa_const_u128(f, vol_load, 8), None);
        assert_eq!(eval_ssa_const_u128(f, after_atomic, 8), None);
    }

    #[test]
    fn match_aarch64_i32_lane_and_indexed_asm_ir_verify() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "zmij_indexed_lanes",
            vec![TypeId::V128_I32, TypeId::V128_I64, TypeId::I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        let (splat_l2, splat_d1_hi, splat_d0_lo, splat_param, v32, v64);
        {
            let mut fb = mb.build_function(fid);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            v32 = fb.param(0);
            v64 = fb.param(1);
            let p_scalar = fb.param(2);
            let l2 = fb.vec_extract_lane(v32, 2);
            splat_l2 = fb.vec_splat(l2, TypeId::V128_I32);
            let d0 = fb.vec_extract_lane(v64, 0);
            let d1 = fb.vec_extract_lane(v64, 1);
            let c32 = fb.const_int(TypeId::I64, 32);
            let d0_lo = fb.cast(Opcode::Trunc, d0, TypeId::I32);
            let d1_hi_sh = fb.binop(Opcode::LShr, InstFlags::NONE, d1, c32);
            let d1_hi = fb.cast(Opcode::Trunc, d1_hi_sh, TypeId::I32);
            splat_d0_lo = fb.vec_splat(d0_lo, TypeId::V128_I32);
            splat_d1_hi = fb.vec_splat(d1_hi, TypeId::V128_I32);
            splat_param = fb.vec_splat(p_scalar, TypeId::V128_I32);
            fb.ret(&[l2]);
            fb.finish();
        }
        let m = mb.finish();
        wz_ir::verify_module(&m).expect("indexed lane IR must verify");
        let f = m.defined_func(fid).unwrap();
        assert_eq!(super::match_aarch64_i32_lane_from_v128_splat(f, splat_l2), Some((v32, 2)));
        assert_eq!(super::match_aarch64_i32_lane_from_v128_splat(f, splat_d0_lo), Some((v64, 0)));
        assert_eq!(super::match_aarch64_i32_lane_from_v128_splat(f, splat_d1_hi), Some((v64, 3)));
        assert_eq!(super::match_aarch64_i32_lane_from_v128_splat(f, splat_param), None);

        // Verify `RecoveredVec64` matching and `ushr #9` / indexed `.s[0]` inline asm templates.
        let rec_splat = RecoveredVec64::V128(splat_l2);
        assert_eq!(super::match_aarch64_i32_lane_from_rec(f, &rec_splat), Some((v32, 2)));
        assert_eq!(
            super::match_aarch64_i32_lane_from_rec(f, &RecoveredVec64::Const(0)),
            None
        );

        let mut mb2 = ModuleBuilder::new(target);
        let fid2 = mb2.declare_function(
            "zmij_inline_asm_chain",
            vec![TypeId::V128_I32, TypeId::V128_I32],
            vec![TypeId::V128_I32],
            CallingConv::Rust,
        );
        {
            let mut fb = mb2.build_function(fid2);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let a = fb.param(0);
            let tbl = fb.param(1);
            let sq = fb.inline_asm(
                AsmData {
                    template: "sqdmulh {0:v}.2s, {1:v}.2s, {2:v}.s[0]".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::V128_I32,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: a,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: tbl,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: super::pure_asm_opts(),
                },
                TypeId::V128_I32,
            );
            let shr = fb.inline_asm(
                AsmData {
                    template: "ushr {0:v}.2s, {1:v}.2s, #9".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::V128_I32,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: sq.unwrap(),
                        },
                    ],
                    clobbers: Vec::new(),
                    options: super::pure_asm_opts(),
                },
                TypeId::V128_I32,
            );
            let mla = fb.inline_asm(
                AsmData {
                    template: "mla {0:v}.2s, {1:v}.2s, {2:v}.s[1]".to_owned(),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "vreg".to_owned(),
                            in_value: a,
                            out_ty: TypeId::V128_I32,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: shr.unwrap(),
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: tbl,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: super::pure_asm_opts(),
                },
                TypeId::V128_I32,
            );
            fb.ret(&[mla.unwrap()]);
            fb.finish();
        }
        let m2 = mb2.finish();
        wz_ir::verify_module(&m2).expect("zmij ushr #9 + indexed .s[idx] asm IR must verify");
    }

    #[test]
    fn h_indexed_vreg_low16_templates_and_full_zmij_chain_verify() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "neon_h_indexed_vreg_low16",
            vec![TypeId::V128_I16, TypeId::V128_I16, TypeId::V128_I16],
            vec![TypeId::V128_I16],
            CallingConv::Rust,
        );
        let (mul8h, mul4h, dup8h, dup_bad_idx);
        {
            let mut fb = mb.build_function(fid);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let a = fb.param(0);
            let b = fb.param(1);
            let tbl = fb.param(2);
            let mut cur = a;
            for (mnem, arr, idx) in [
                ("sqdmulh", "4h", 0u32),
                ("sqdmulh", "8h", 7u32),
                ("sqrdmulh", "4h", 3u32),
                ("sqrdmulh", "8h", 5u32),
                ("mul", "4h", 2u32),
                ("mul", "8h", 6u32),
            ] {
                let r = fb
                    .inline_asm(
                        AsmData {
                            template: format!("{mnem} {{0:v}}.{arr}, {{1:v}}.{arr}, {{2:v}}.h[{idx}]"),
                            operands: vec![
                                AsmOperandKind::LateOut {
                                    constraint: "vreg".to_owned(),
                                    ty: TypeId::V128_I16,
                                },
                                AsmOperandKind::In {
                                    constraint: "vreg".to_owned(),
                                    value: cur,
                                },
                                AsmOperandKind::In {
                                    constraint: "vreg_low16".to_owned(),
                                    value: tbl,
                                },
                            ],
                            clobbers: Vec::new(),
                            options: super::pure_asm_opts(),
                        },
                        TypeId::V128_I16,
                    )
                    .unwrap();
                cur = r;
            }
            mul4h = fb
                .inline_asm(
                    AsmData {
                        template: "mul {0:v}.4h, {1:v}.4h, {2:v}.h[4]".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "vreg".to_owned(),
                                ty: TypeId::V128_I16,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: b,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg_low16".to_owned(),
                                value: tbl,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I16,
                )
                .unwrap();
            mul8h = fb
                .inline_asm(
                    AsmData {
                        template: "mul {0:v}.8h, {1:v}.8h, {2:v}.h[1]".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "vreg".to_owned(),
                                ty: TypeId::V128_I16,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: cur,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg_low16".to_owned(),
                                value: tbl,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I16,
                )
                .unwrap();
            for (mnem, arr, idx) in [
                ("mla", "4h", 1u32),
                ("mla", "8h", 6u32),
                ("mls", "4h", 4u32),
                ("mls", "8h", 0u32),
            ] {
                cur = fb
                    .inline_asm(
                        AsmData {
                            template: format!("{mnem} {{0:v}}.{arr}, {{1:v}}.{arr}, {{2:v}}.h[{idx}]"),
                            operands: vec![
                                AsmOperandKind::InOut {
                                    constraint: "vreg".to_owned(),
                                    in_value: cur,
                                    out_ty: TypeId::V128_I16,
                                },
                                AsmOperandKind::In {
                                    constraint: "vreg".to_owned(),
                                    value: mul8h,
                                },
                                AsmOperandKind::In {
                                    constraint: "vreg_low16".to_owned(),
                                    value: tbl,
                                },
                            ],
                            clobbers: Vec::new(),
                            options: super::pure_asm_opts(),
                        },
                        TypeId::V128_I16,
                    )
                    .unwrap();
            }
            dup8h = fb
                .inline_asm(
                    AsmData {
                        template: "dup {0:v}.8h, {1:v}.h[5]".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "vreg".to_owned(),
                                ty: TypeId::V128_I16,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: tbl,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I16,
                )
                .unwrap();
            dup_bad_idx = fb
                .inline_asm(
                    AsmData {
                        template: "dup {0:v}.8h, {1:v}.h[8]".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "vreg".to_owned(),
                                ty: TypeId::V128_I16,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: tbl,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I16,
                )
                .unwrap();
            fb.ret(&[cur]);
            fb.finish();
        }
        let m = mb.finish();
        wz_ir::verify_module(&m).expect(".h[idx] vreg_low16 inline asm IR must verify");
        let f = m.defined_func(fid).unwrap();
        let tbl_v = f.params[2];
        let b_v = f.params[1];
        let mul4h_inst = &f.insts[wz_ir::InstId::new(f.value_meta(mul4h).unwrap().def).index()];
        assert_eq!(
            super::match_mul_indexed_inline_asm(f, mul4h_inst, "4h", "h", 7),
            Some((b_v, tbl_v, 4))
        );
        assert_eq!(
            super::match_mul_indexed_inline_asm(f, mul4h_inst, "8h", "h", 7),
            None
        );
        let mul8h_inst = &f.insts[wz_ir::InstId::new(f.value_meta(mul8h).unwrap().def).index()];
        assert!(super::match_mul_indexed_inline_asm(f, mul8h_inst, "8h", "h", 7).is_some());
        assert_eq!(
            super::match_aarch64_lane_src_from_v128_splat(f, None, dup8h, TypeId::I16, false),
            Some((super::MatchedLaneSrc::Vec(tbl_v), 5))
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_v128_splat(f, None, dup_bad_idx, TypeId::I16, false),
            None
        );

        // Full zmij 9-insn V128 pipeline staying in V128 without GPR ping-pong.
        let mut mb2 = ModuleBuilder::new(target);
        let fid2 = mb2.declare_function(
            "zmij_full_v128_chain",
            vec![TypeId::I64, TypeId::V128_I32, TypeId::V128_I16],
            vec![TypeId::V128_I16],
            CallingConv::Rust,
        );
        let (sq2s_ext, ushr2s_ext, mla2s_ext, sq2s_v, ushr2s_v, mla2s_v);
        {
            let mut fb = mb2.build_function(fid2);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let p_in = fb.param(0);
            let m32 = fb.param(1);
            let m16 = fb.param(2);
            let z = fb.const_zero(TypeId::V128_I64);
            let ins = fb.vec_insert_lane(z, 0, p_in);
            let v_in = fb.cast(Opcode::Bitcast, ins, TypeId::V128_I32);
            sq2s_v = fb
                .inline_asm(
                    AsmData {
                        template: "sqdmulh {0:v}.2s, {1:v}.2s, {2:v}.s[0]".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "vreg".to_owned(),
                                ty: TypeId::V128_I32,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: v_in,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: m32,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I32,
                )
                .unwrap();
            let sq64 = fb.cast(Opcode::Bitcast, sq2s_v, TypeId::V128_I64);
            sq2s_ext = fb.vec_extract_lane(sq64, 0);
            ushr2s_v = fb
                .inline_asm(
                    AsmData {
                        template: "ushr {0:v}.2s, {1:v}.2s, #9".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "vreg".to_owned(),
                                ty: TypeId::V128_I32,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: sq2s_v,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I32,
                )
                .unwrap();
            let sh64 = fb.cast(Opcode::Bitcast, ushr2s_v, TypeId::V128_I64);
            ushr2s_ext = fb.vec_extract_lane(sh64, 0);
            mla2s_v = fb
                .inline_asm(
                    AsmData {
                        template: "mla {0:v}.2s, {1:v}.2s, {2:v}.s[1]".to_owned(),
                        operands: vec![
                            AsmOperandKind::InOut {
                                constraint: "vreg".to_owned(),
                                in_value: v_in,
                                out_ty: TypeId::V128_I32,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: ushr2s_v,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: m32,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I32,
                )
                .unwrap();
            let ml64 = fb.cast(Opcode::Bitcast, mla2s_v, TypeId::V128_I64);
            mla2s_ext = fb.vec_extract_lane(ml64, 0);
            let wide = fb
                .inline_asm(
                    AsmData {
                        template: "uxtl {0:v}.4s, {1:v}.4h".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "vreg".to_owned(),
                                ty: TypeId::V128_I32,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: mla2s_v,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I32,
                )
                .unwrap();
            let sq4s = fb
                .inline_asm(
                    AsmData {
                        template: "sqdmulh {0:v}.4s, {1:v}.4s, {2:v}.s[2]".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "vreg".to_owned(),
                                ty: TypeId::V128_I32,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: wide,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: m32,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I32,
                )
                .unwrap();
            let mla4s = fb
                .inline_asm(
                    AsmData {
                        template: "mla {0:v}.4s, {1:v}.4s, {2:v}.s[3]".to_owned(),
                        operands: vec![
                            AsmOperandKind::InOut {
                                constraint: "vreg".to_owned(),
                                in_value: wide,
                                out_ty: TypeId::V128_I32,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: sq4s,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: m32,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I32,
                )
                .unwrap();
            let as_h = fb.cast(Opcode::Bitcast, mla4s, TypeId::V128_I16);
            let sq8h = fb
                .inline_asm(
                    AsmData {
                        template: "sqdmulh {0:v}.8h, {1:v}.8h, {2:v}.h[0]".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "vreg".to_owned(),
                                ty: TypeId::V128_I16,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: as_h,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg_low16".to_owned(),
                                value: m16,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I16,
                )
                .unwrap();
            let mla8h = fb
                .inline_asm(
                    AsmData {
                        template: "mla {0:v}.8h, {1:v}.8h, {2:v}.h[1]".to_owned(),
                        operands: vec![
                            AsmOperandKind::InOut {
                                constraint: "vreg".to_owned(),
                                in_value: as_h,
                                out_ty: TypeId::V128_I16,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: sq8h,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg_low16".to_owned(),
                                value: m16,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I16,
                )
                .unwrap();
            fb.ret(&[mla8h]);
            fb.finish();
        }
        let m2 = mb2.finish();
        wz_ir::verify_module(&m2).expect("full zmij V128 chain IR must verify");
        let f2 = m2.defined_func(fid2).unwrap();
        assert_eq!(super::unwrap_v128_extract_lane0(f2, sq2s_ext), Some(sq2s_v));
        assert_eq!(super::unwrap_v128_extract_lane0(f2, ushr2s_ext), Some(ushr2s_v));
        assert_eq!(super::unwrap_v128_extract_lane0(f2, mla2s_ext), Some(mla2s_v));
    }

    #[test]
    fn vec64_shift_splat_and_repacked_4x16_8x8_preserve_v128_chains() {
        assert_eq!(super::eval_aarch64_pos_shift_imm(1, 32), Some(1));
        assert_eq!(super::eval_aarch64_pos_shift_imm(31, 32), Some(31));
        assert_eq!(super::eval_aarch64_pos_shift_imm(32, 32), None);
        assert_eq!(super::eval_aarch64_pos_shift_imm(0, 32), None);
        assert_eq!(
            super::eval_aarch64_pos_shift_imm((-9i32) as u32 as u64, 32),
            None
        );

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "vec64_repack_and_slot_fwd",
            vec![TypeId::V128_I16, TypeId::I32, TypeId::I16],
            vec![TypeId::I64],
            CallingConv::Rust,
        );
        let (repacked_4x16, repacked_8x8, slot_i64_fwd, low64_splat, packed_splat_2s, packed_splat_4h, bad_splat, inner_v, p32, p16);
        {
            let mut fb = mb.build_function(fid);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            inner_v = fb.param(0);
            p32 = fb.param(1);
            p16 = fb.param(2);
            let v64 = fb.cast(Opcode::Bitcast, inner_v, TypeId::V128_I64);
            let ext0 = fb.vec_extract_lane(v64, 0);

            // Simulate `unpack_ir_to_agg` + `pack_value_to_ir` for `4x16` SoftVec.
            let mut acc = fb.const_int(TypeId::I64, 0);
            for i in 0u128..4 {
                let sh_amt = fb.const_int(TypeId::I64, i * 16);
                let shifted = if i == 0 {
                    ext0
                } else {
                    fb.binop(Opcode::LShr, InstFlags::NONE, ext0, sh_amt)
                };
                let lane = fb.cast(Opcode::Trunc, shifted, TypeId::I16);
                let wide = fb.cast(Opcode::ZExt, lane, TypeId::I64);
                let placed = if i == 0 {
                    wide
                } else {
                    fb.binop(Opcode::Shl, InstFlags::NONE, wide, sh_amt)
                };
                acc = if i == 0 {
                    placed
                } else {
                    fb.binop(Opcode::Or, InstFlags::NONE, acc, placed)
                };
            }
            repacked_4x16 = acc;

            // Simulate `unpack_ir_to_agg` + `pack_value_to_ir` for `8x8` SoftVec.
            let mut acc8 = fb.const_int(TypeId::I64, 0);
            for i in 0u128..8 {
                let sh_amt = fb.const_int(TypeId::I64, i * 8);
                let shifted = if i == 0 {
                    ext0
                } else {
                    fb.binop(Opcode::LShr, InstFlags::NONE, ext0, sh_amt)
                };
                let lane = fb.cast(Opcode::Trunc, shifted, TypeId::I8);
                let wide = fb.cast(Opcode::ZExt, lane, TypeId::I64);
                let placed = if i == 0 {
                    wide
                } else {
                    fb.binop(Opcode::Shl, InstFlags::NONE, wide, sh_amt)
                };
                acc8 = if i == 0 {
                    placed
                } else {
                    fb.binop(Opcode::Or, InstFlags::NONE, acc8, placed)
                };
            }
            repacked_8x8 = acc8;

            // Stack-slot store-to-load forwarding for V128 -> I64 low 64 bits.
            let slot = fb.create_slot(16, 16);
            let sptr = fb.addr_of_slot(slot);
            fb.store(sptr, inner_v, 16);
            slot_i64_fwd = fb.load(sptr, TypeId::I64, 8);

            // Low-64 uniform shift vector via `VecInsertLane(ConstZero, 0x0000_0009_0000_0009, 0)`.
            let z = fb.const_zero(TypeId::V128_I64);
            let packed9 = fb.const_int(TypeId::I64, 0x0000_0009_0000_0009);
            low64_splat = fb.vec_insert_lane(z, 0, packed9);

            // Packed uniform `2x32` and `4x16` splats vs non-uniform `bad_splat`.
            let c32 = fb.const_int(TypeId::I64, 32);
            let p32_64 = fb.cast(Opcode::ZExt, p32, TypeId::I64);
            let p32_hi = fb.binop(Opcode::Shl, InstFlags::NONE, p32_64, c32);
            packed_splat_2s = fb.binop(Opcode::Or, InstFlags::NONE, p32_64, p32_hi);
            let p16_64 = fb.cast(Opcode::ZExt, p16, TypeId::I64);
            let mut h_acc = p16_64;
            for i in 1u128..4 {
                let sh = fb.const_int(TypeId::I64, i * 16);
                let placed = fb.binop(Opcode::Shl, InstFlags::NONE, p16_64, sh);
                h_acc = fb.binop(Opcode::Or, InstFlags::NONE, h_acc, placed);
            }
            packed_splat_4h = h_acc;
            let other32 = fb.const_int(TypeId::I32, 7);
            let other64 = fb.cast(Opcode::ZExt, other32, TypeId::I64);
            let other_hi = fb.binop(Opcode::Shl, InstFlags::NONE, other64, c32);
            bad_splat = fb.binop(Opcode::Or, InstFlags::NONE, p32_64, other_hi);

            fb.ret(&[repacked_4x16]);
            fb.finish();
        }
        let m = mb.finish();
        wz_ir::verify_module(&m).expect("vec64 repack & slot fwd IR must verify");
        let f = m.defined_func(fid).unwrap();
        assert_eq!(super::unwrap_v128_extract_lane0(f, repacked_4x16), Some(inner_v));
        assert_eq!(super::unwrap_v128_extract_lane0(f, repacked_8x8), Some(inner_v));
        assert_eq!(super::unwrap_v128_extract_lane0(f, slot_i64_fwd), Some(inner_v));
        assert_eq!(super::eval_low64_uniform_vec_splat_u64(f, low64_splat, 4, 8), Some(9));
        assert_eq!(super::eval_uniform_vec_splat_u64(f, low64_splat, 4, 8), None);
        assert_eq!(super::match_packed_i64_uniform_splat(f, packed_splat_2s, TypeId::I32), Some(p32));
        assert_eq!(super::match_packed_i64_uniform_splat(f, packed_splat_4h, TypeId::I16), Some(p16));
        assert_eq!(super::match_packed_i64_uniform_splat(f, bad_splat, TypeId::I32), None);
    }

    #[test]
    fn safe_bounds_checked_lane_and_table_extraction_positive_and_negative() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let mut ro_bytes = vec![0u8; 64];
        for i in 0u32..4 {
            ro_bytes[32 + (i * 4) as usize..32 + ((i + 1) * 4) as usize]
                .copy_from_slice(&(100i32 + i as i32).to_le_bytes());
        }
        for i in 0u16..8 {
            ro_bytes[48 + (i * 2) as usize..48 + ((i + 1) * 2) as usize]
                .copy_from_slice(&(200i16 + i as i16).to_le_bytes());
        }
        let ro_id = mb.add_data("ro_tbl", 16, wz_ir::DataSection::Rodata, ro_bytes.clone());
        let rw_id = mb.add_data("rw_tbl", 16, wz_ir::DataSection::Data, ro_bytes.clone());
        let short_id = mb.add_data("short_tbl", 16, wz_ir::DataSection::Rodata, vec![1u8; 12]);
        let reloc_id = mb.add_data("reloc_tbl", 16, wz_ir::DataSection::Rodata, vec![0u8; 32]);
        mb.add_data_reloc(reloc_id, 8, wz_ir::GlobalRef::Data(ro_id), 0);

        let fid = mb.declare_function(
            "safe_lane_bounds_check",
            vec![TypeId::PTR, TypeId::PTR, TypeId::V128_I16, TypeId::V128_I32],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        let (
            ro_m32_0, ro_m32_3, ro_m16_0, ro_m16_5, ro_oob, rw_load, short_load, reloc_load,
            deref_ok, deref_oob, unannot_load, slot_fwd_i32, slot_fwd_i16, slot_clobbered,
            slot_vol, slot_small_load, slot_ok_load, deref_clobbered, v16_ext, v32_hi_h,
            v128_load_reuse, v_m16, v_m32, deref_p, slot16_ptr,
        );
        let b0;
        {
            let mut fb = mb.build_function(fid);
            b0 = fb.create_block();
            fb.switch_to_block(b0);
            fb.set_param_deref(0, 64, 16);
            deref_p = fb.param(0);
            let unannot_p = fb.param(1);
            v_m16 = fb.param(2);
            v_m32 = fb.param(3);

            // Direct i16 extraction and sub-lane extraction from V128_I32.
            v16_ext = fb.vec_extract_lane(v_m16, 7);
            let l2_32 = fb.vec_extract_lane(v_m32, 2);
            let c16 = fb.const_int(TypeId::I32, 16);
            let l2_hi = fb.binop(Opcode::LShr, InstFlags::NONE, l2_32, c16);
            v32_hi_h = fb.cast(Opcode::Trunc, l2_hi, TypeId::I16);

            // Immutable rodata loads (positive) vs writable / short / reloc / OOB (negative).
            let ro_base = fb.addr_of_data(ro_id);
            let off32 = fb.const_int(TypeId::I64, 32);
            let off44 = fb.const_int(TypeId::I64, 44);
            let off48 = fb.const_int(TypeId::I64, 48);
            let off58 = fb.const_int(TypeId::I64, 58);
            let off60 = fb.const_int(TypeId::I64, 60);
            let ro32_0_p = fb.ptr_offset(ro_base, off32);
            let ro32_3_p = fb.ptr_offset(ro_base, off44);
            let ro16_0_p = fb.ptr_offset(ro_base, off48);
            let ro16_5_p = fb.ptr_offset(ro_base, off58);
            let ro_oob_p = fb.ptr_offset(ro_base, off60);
            ro_m32_0 = fb.load(ro32_0_p, TypeId::I32, 4);
            ro_m32_3 = fb.load(ro32_3_p, TypeId::I32, 4);
            ro_m16_0 = fb.load(ro16_0_p, TypeId::I16, 2);
            ro_m16_5 = fb.load(ro16_5_p, TypeId::I16, 2);
            // Offset 60 with 64-byte table aligns to tail window [48..64) -> lane 3, safe!
            let _ = ro_oob_p;
            let off_neg = fb.const_int(TypeId::I64, (-4i64) as u64 as u128);
            let ro_neg_p = fb.ptr_offset(ro_base, off_neg);
            ro_oob = fb.load(ro_neg_p, TypeId::I32, 4);

            let rw_base = fb.addr_of_data(rw_id);
            let rw_p = fb.ptr_offset(rw_base, off32);
            rw_load = fb.load(rw_p, TypeId::I32, 4);

            let short_base = fb.addr_of_data(short_id);
            short_load = fb.load(short_base, TypeId::I32, 4);

            let reloc_base = fb.addr_of_data(reloc_id);
            reloc_load = fb.load(reloc_base, TypeId::I32, 4);

            // Stack-slot store-to-load forwarding (no STLF stall) vs volatile / clobbered.
            let slot_fwd = fb.create_slot(16, 16);
            let sf_ptr = fb.addr_of_slot(slot_fwd);
            fb.store(sf_ptr, v_m32, 16);
            let off12 = fb.const_int(TypeId::I64, 12);
            let sf_12 = fb.ptr_offset(sf_ptr, off12);
            slot_fwd_i32 = fb.load(sf_12, TypeId::I32, 4);
            let off10 = fb.const_int(TypeId::I64, 10);
            let sf_10 = fb.ptr_offset(sf_ptr, off10);
            slot_fwd_i16 = fb.load(sf_10, TypeId::I16, 2);
            slot_vol = fb.load_with_flags(sf_12, TypeId::I32, 4, InstFlags::VOLATILE);

            // Unknown-pointer deref clobbers forwarding and subsequent widened loads.
            let slot_small = fb.create_slot(8, 8);
            let ss_ptr = fb.addr_of_slot(slot_small);
            slot_small_load = fb.load(ss_ptr, TypeId::I32, 4);

            let off_unalign = fb.const_int(TypeId::I64, 2);
            let deref_oob_p = fb.ptr_offset(deref_p, off60);
            let _ = off_unalign;
            deref_clobbered = fb.load(deref_p, TypeId::I32, 4);
            let zero32 = fb.const_int(TypeId::I32, 0);
            fb.store(unannot_p, zero32, 4); // may alias deref_p / slot_fwd!

            slot_clobbered = fb.load(sf_12, TypeId::I32, 4);
            let unannot_off = fb.ptr_offset(unannot_p, off32);
            unannot_load = fb.load(unannot_off, TypeId::I32, 4);

            // After the store, clean loads with no intervening clobber are safe to match.
            let slot_ok = fb.create_slot(16, 16);
            slot16_ptr = fb.addr_of_slot(slot_ok);
            let off4 = fb.const_int(TypeId::I64, 4);
            let s_ok_4 = fb.ptr_offset(slot16_ptr, off4);
            slot_ok_load = fb.load(s_ok_4, TypeId::I32, 4);

            let deref_32 = fb.ptr_offset(deref_p, off32);
            deref_ok = fb.load(deref_32, TypeId::I32, 4);
            let _ = fb.load(deref_32, TypeId::V128_I32, 16);
            let off36 = fb.const_int(TypeId::I64, 36);
            let deref_36 = fb.ptr_offset(deref_p, off36);
            v128_load_reuse = fb.load(deref_36, TypeId::I32, 4);
            // Offset 62 (2-byte read) fits inside 64-byte deref; offset 64 is OOB.
            let off64 = fb.const_int(TypeId::I64, 64);
            let deref_oob_ptr = fb.ptr_offset(deref_p, off64);
            deref_oob = fb.load(deref_oob_ptr, TypeId::I32, 4);
            let _ = deref_oob_p;
            let _ = off_neg;

            fb.ret(&[ro_m32_0]);
            fb.finish();
        }
        let mut m = mb.finish();
        wz_ir::verify_module(&m).expect("safe bounds-checked lane extraction IR must verify");
        let f = m.defined_func(fid).unwrap();

        // Direct V128 / sub-lane extracts.
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), v16_ext, TypeId::I16),
            Some((super::MatchedLaneSrc::Vec(v_m16), 7))
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), v32_hi_h, TypeId::I16),
            Some((super::MatchedLaneSrc::Vec(v_m32), 5))
        );

        // Immutable global ConstVec (adjacent lanes share identical 16-byte bytes).
        let (s0, i0) =
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), ro_m32_0, TypeId::I32)
                .expect("ro_m32_0 must match GlobalConstVec");
        let (s3, i3) =
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), ro_m32_3, TypeId::I32)
                .expect("ro_m32_3 must match GlobalConstVec");
        assert_eq!((i0, i3), (0, 3));
        assert_eq!(s0, s3);
        let (h0, hi0) =
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), ro_m16_0, TypeId::I16)
                .expect("ro_m16_0 must match GlobalConstVec");
        let (h5, hi5) =
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), ro_m16_5, TypeId::I16)
                .expect("ro_m16_5 must match GlobalConstVec");
        assert_eq!((hi0, hi5), (0, 5));
        assert_eq!(h0, h5);
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), ro_oob, TypeId::I32),
            None
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), rw_load, TypeId::I32),
            None
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), short_load, TypeId::I32),
            None
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), reloc_load, TypeId::I32),
            None
        );

        // Slot store-to-load forwarding vs volatile / clobbered / non-widened loads.
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), slot_fwd_i32, TypeId::I32),
            Some((super::MatchedLaneSrc::Vec(v_m32), 3))
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), slot_fwd_i16, TypeId::I16),
            Some((super::MatchedLaneSrc::Vec(v_m32), 5))
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), slot_vol, TypeId::I32),
            None
        );
        // Intervening unknown-pointer store invalidates stale `v_m32` forwarding on `slot_clobbered`.
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), slot_clobbered, TypeId::I32),
            None
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), slot_small_load, TypeId::I32),
            None
        );
        // Scalar loads from unstored StackSlot or Param must NOT be speculatively widened.
        let _ = slot16_ptr;
        let _ = deref_p;
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), slot_ok_load, TypeId::I32),
            None
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), deref_ok, TypeId::I32),
            None
        );
        // Already-present same-block `Load(V128)` reuse remains enabled and zero-widening.
        assert!(matches!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), v128_load_reuse, TypeId::I32),
            Some((super::MatchedLaneSrc::Vec(_), 1))
        ));
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), deref_clobbered, TypeId::I32),
            None
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), deref_oob, TypeId::I32),
            None
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), unannot_load, TypeId::I32),
            None
        );

        // Interposable `LinkOnceAny` rodata must NOT fold into a hoisted `ConstVec`.
        m.data_objects[ro_id.index()].linkage = wz_ir::Linkage::LinkOnceAny;
        let f_linkonce = m.defined_func(fid).unwrap();
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f_linkonce, Some(&m), ro_m32_0, TypeId::I32),
            None
        );

        // 64-bit `dup .4h` (`Q=0`) must be rejected for 128-bit consumers (`low64_only=false`)
        // and accepted only on 64-bit SoftVec paths (`low64_only=true`).
        let mut mb_dup = ModuleBuilder::new(target);
        let fid_dup = mb_dup.declare_function(
            "dup4h_low64_guard",
            vec![TypeId::V128_I16, TypeId::I64],
            vec![TypeId::V128_I16],
            CallingConv::Rust,
        );
        let (dup4h, bad_mul_scalar, tbl_p);
        {
            let mut fb = mb_dup.build_function(fid_dup);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            tbl_p = fb.param(0);
            let scalar_p = fb.param(1);
            dup4h = fb
                .inline_asm(
                    AsmData {
                        template: "dup {0:v}.4h, {1:v}.h[3]".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "vreg".to_owned(),
                                ty: TypeId::V128_I16,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: tbl_p,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I16,
                )
                .unwrap();
            bad_mul_scalar = fb
                .inline_asm(
                    AsmData {
                        template: "mul {0:v}.4h, {1:v}.4h, {2:v}.h[2]".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "vreg".to_owned(),
                                ty: TypeId::V128_I16,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: scalar_p,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg_low16".to_owned(),
                                value: tbl_p,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I16,
                )
                .unwrap();
            fb.ret(&[dup4h]);
            fb.finish();
        }
        let m_dup = mb_dup.finish();
        let f_dup = m_dup.defined_func(fid_dup).unwrap();
        assert_eq!(
            super::match_aarch64_lane_src_from_v128_splat(f_dup, None, dup4h, TypeId::I16, false),
            None
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_v128_splat(f_dup, None, dup4h, TypeId::I16, true),
            Some((super::MatchedLaneSrc::Vec(tbl_p), 3))
        );
        let bad_mul_inst =
            &f_dup.insts[wz_ir::InstId::new(f_dup.value_meta(bad_mul_scalar).unwrap().def).index()];
        assert_eq!(
            super::match_mul_indexed_inline_asm(f_dup, bad_mul_inst, "4h", "h", 7),
            None
        );
    }

    #[test]
    fn zmij_trunc_load_and_vec_insert_lane_coalesce_to_indexed_rodata() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let mut ro_bytes = vec![0u8; 64];
        for i in 0u32..4 {
            let start = 0x20 + (i * 4) as usize;
            ro_bytes[start..start + 4].copy_from_slice(&(1000i32 + i as i32).to_le_bytes());
        }
        for i in 0u16..8 {
            let start = 0x30 + (i * 2) as usize;
            ro_bytes[start..start + 2].copy_from_slice(&(300i16 + i as i16).to_le_bytes());
        }
        let mut expect_m32 = [0u8; 16];
        expect_m32.copy_from_slice(&ro_bytes[0x20..0x30]);
        let mut expect_m16 = [0u8; 16];
        expect_m16.copy_from_slice(&ro_bytes[0x30..0x40]);

        let ro_id = mb.add_data("zmij_ro", 16, wz_ir::DataSection::Rodata, ro_bytes.clone());
        let rw_id = mb.add_data("zmij_rw", 16, wz_ir::DataSection::Data, ro_bytes.clone());
        let reloc_id = mb.add_data("zmij_reloc", 16, wz_ir::DataSection::Rodata, ro_bytes);
        mb.add_data_reloc(reloc_id, 0x24, wz_ir::GlobalRef::Data(ro_id), 0);
        // Opaque `extern "C" { static EXTERN_RO: [i32; 4]; }` (empty Rodata `bytes=[]`).
        let ext_ro_id = mb.add_data("zmij_ext_ro_empty", 16, wz_ir::DataSection::Rodata, Vec::new());
        let mut_fn = mb.declare_extern(
            "c_mutate_ext_ro_18d",
            wz_ir::Signature::new(vec![], vec![], CallingConv::C),
        );

        let fid = mb.declare_function(
            "zmij_ro_trunc_indexed",
            vec![TypeId::PTR, TypeId::PTR, TypeId::I64, TypeId::V128_I32, TypeId::V128_I16],
            vec![TypeId::V128_I16],
            CallingConv::Rust,
        );
        let (
            m32_0, m32_1, m32_2, m32_3, m16_0, m16_1,
            dup_2s_ins, dup_4s_ins, mul_8h_ins,
            shuf_low64, ins_splat_v64, ins_param_v64,
            slot_fwd_hi, slot_fwd_clobbered,
            vol_i64_lo, vol_i32_lo, rw_i64_lo, reloc_i64_lo,
            deref_no_v128, deref_with_v128, deref_clobbered, deref_v128,
            ext_ro_after_call,
        );
        {
            let mut fb = mb.build_function(fid);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            fb.set_param_deref(0, 64, 16);
            let deref_p = fb.param(0);
            let unknown_p = fb.param(1);
            let param_i64 = fb.param(2);
            let v_in32 = fb.param(3);
            let v_in16 = fb.param(4);

            let ro_base = fb.addr_of_data(ro_id);
            let off_20 = fb.const_int(TypeId::I64, 0x20);
            let off_28 = fb.const_int(TypeId::I64, 0x28);
            let off_30 = fb.const_int(TypeId::I64, 0x30);
            let c16_32 = fb.const_int(TypeId::I32, 16);
            let c32_64 = fb.const_int(TypeId::I64, 32);

            let ro_p20 = fb.ptr_offset(ro_base, off_20);
            let ro_p28 = fb.ptr_offset(ro_base, off_28);
            let ro_p30 = fb.ptr_offset(ro_base, off_30);
            let x13 = fb.load(ro_p20, TypeId::I64, 8);
            let x10 = fb.load(ro_p28, TypeId::I64, 8);
            let w10 = fb.load(ro_p30, TypeId::I32, 4);

            m32_0 = fb.cast(Opcode::Trunc, x13, TypeId::I32);
            let x13_hi = fb.binop(Opcode::LShr, InstFlags::NONE, x13, c32_64);
            m32_1 = fb.cast(Opcode::Trunc, x13_hi, TypeId::I32);
            m32_2 = fb.cast(Opcode::Trunc, x10, TypeId::I32);
            let x10_hi = fb.binop(Opcode::LShr, InstFlags::NONE, x10, c32_64);
            m32_3 = fb.cast(Opcode::Trunc, x10_hi, TypeId::I32);
            m16_0 = fb.cast(Opcode::Trunc, w10, TypeId::I16);
            let w10_hi = fb.binop(Opcode::LShr, InstFlags::NONE, w10, c16_32);
            m16_1 = fb.cast(Opcode::Trunc, w10_hi, TypeId::I16);

            // `VecInsertLane(zero, Load(I64, ro+off), 0)` feeding `dup` and indexed `mul`.
            let z64 = fb.const_zero(TypeId::V128_I64);
            let ins_20 = fb.vec_insert_lane(z64, 0, x13);
            let ins_28 = fb.vec_insert_lane(z64, 0, x10);
            let w10_64 = fb.load(ro_p30, TypeId::I64, 8);
            let ins_30 = fb.vec_insert_lane(z64, 0, w10_64);
            dup_2s_ins = fb
                .inline_asm(
                    AsmData {
                        template: "dup {0:v}.2s, {1:v}.s[1]".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "vreg".to_owned(),
                                ty: TypeId::V128_I32,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: ins_20,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I32,
                )
                .unwrap();
            dup_4s_ins = fb
                .inline_asm(
                    AsmData {
                        template: "dup {0:v}.4s, {1:v}.s[0]".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "vreg".to_owned(),
                                ty: TypeId::V128_I32,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: ins_28,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I32,
                )
                .unwrap();
            mul_8h_ins = fb
                .inline_asm(
                    AsmData {
                        template: "mul {0:v}.8h, {1:v}.8h, {2:v}.h[1]".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "vreg".to_owned(),
                                ty: TypeId::V128_I16,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: v_in16,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg_low16".to_owned(),
                                value: ins_30,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I16,
                )
                .unwrap();

            // Uniform low-64 `VecShuffle` (`[1, 1, 2, 3]`) and packed `VecInsertLane(V128_I64)`.
            let ins_20_32 = fb.cast(Opcode::Bitcast, ins_20, TypeId::V128_I32);
            shuf_low64 = fb.vec_shuffle(ins_20_32, v_in32, &[1, 1, 2, 3]);
            let m32_0_64 = fb.cast(Opcode::ZExt, m32_0, TypeId::I64);
            let m32_0_hi = fb.binop(Opcode::Shl, InstFlags::NONE, m32_0_64, c32_64);
            let packed_m32_0 = fb.binop(Opcode::Or, InstFlags::NONE, m32_0_64, m32_0_hi);
            ins_splat_v64 = fb.vec_insert_lane(z64, 0, packed_m32_0);
            ins_param_v64 = fb.vec_insert_lane(z64, 0, param_i64);

            // Same-block slot forwarding of an `I64` rodata load vs clobber barrier.
            let slot = fb.create_slot(8, 8);
            let sptr = fb.addr_of_slot(slot);
            fb.store(sptr, x13, 8);
            let s_reloaded = fb.load(sptr, TypeId::I64, 8);
            let s_hi = fb.binop(Opcode::LShr, InstFlags::NONE, s_reloaded, c32_64);
            slot_fwd_hi = fb.cast(Opcode::Trunc, s_hi, TypeId::I32);

            // Negative cases: volatile, writable `.data`, overlapping reloc, unwidened `deref`.
            let vol_x = fb.load_with_flags(ro_p20, TypeId::I64, 8, InstFlags::VOLATILE);
            vol_i64_lo = fb.cast(Opcode::Trunc, vol_x, TypeId::I32);
            let vol_w = fb.load_with_flags(ro_p30, TypeId::I32, 4, InstFlags::VOLATILE);
            vol_i32_lo = fb.cast(Opcode::Trunc, vol_w, TypeId::I16);

            let rw_base = fb.addr_of_data(rw_id);
            let rw_p20 = fb.ptr_offset(rw_base, off_20);
            let rw_x = fb.load(rw_p20, TypeId::I64, 8);
            rw_i64_lo = fb.cast(Opcode::Trunc, rw_x, TypeId::I32);

            let reloc_base = fb.addr_of_data(reloc_id);
            let reloc_p20 = fb.ptr_offset(reloc_base, off_20);
            let reloc_x = fb.load(reloc_p20, TypeId::I64, 8);
            reloc_i64_lo = fb.cast(Opcode::Trunc, reloc_x, TypeId::I32);

            let deref_p20 = fb.ptr_offset(deref_p, off_20);
            let d_no = fb.load(deref_p20, TypeId::I64, 8);
            deref_no_v128 = fb.cast(Opcode::Trunc, d_no, TypeId::I32);
            deref_v128 = fb.load(deref_p20, TypeId::V128_I32, 16);
            let d_yes = fb.load(deref_p20, TypeId::I64, 8);
            let d_yes_hi = fb.binop(Opcode::LShr, InstFlags::NONE, d_yes, c32_64);
            deref_with_v128 = fb.cast(Opcode::Trunc, d_yes_hi, TypeId::I32);

            let zero32 = fb.const_int(TypeId::I32, 0);
            fb.store(unknown_p, zero32, 4);
            let s_clob = fb.load(sptr, TypeId::I64, 8);
            slot_fwd_clobbered = fb.cast(Opcode::Trunc, s_clob, TypeId::I32);
            let d_clob = fb.load(deref_p20, TypeId::I64, 8);
            deref_clobbered = fb.cast(Opcode::Trunc, d_clob, TypeId::I32);

            // Empty opaque `Rodata` `extern_data` must NOT reuse a `Load(V128)` across a `Call`.
            let ext_ro_base = fb.addr_of_data(ext_ro_id);
            let _ext_ro_v128 = fb.load(ext_ro_base, TypeId::V128_I32, 16);
            fb.call(mut_fn, &[], TypeId::VOID, None, None);
            let ext_ro_x = fb.load(ext_ro_base, TypeId::I64, 8);
            let ext_ro_hi = fb.binop(Opcode::LShr, InstFlags::NONE, ext_ro_x, c32_64);
            ext_ro_after_call = fb.cast(Opcode::Trunc, ext_ro_hi, TypeId::I32);

            // Emit indexed `sqdmulh`/`mla` templates to verify constraint encoding.
            let sq2 = fb
                .inline_asm(
                    AsmData {
                        template: "sqdmulh {0:v}.2s, {1:v}.2s, {2:v}.s[0]".to_owned(),
                        operands: vec![
                            AsmOperandKind::LateOut {
                                constraint: "vreg".to_owned(),
                                ty: TypeId::V128_I32,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: v_in32,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: dup_2s_ins,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I32,
                )
                .unwrap();
            let _ = sq2;
            let _ = dup_4s_ins;
            let mla_h = fb
                .inline_asm(
                    AsmData {
                        template: "mla {0:v}.8h, {1:v}.8h, {2:v}.h[1]".to_owned(),
                        operands: vec![
                            AsmOperandKind::InOut {
                                constraint: "vreg".to_owned(),
                                in_value: v_in16,
                                out_ty: TypeId::V128_I16,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg".to_owned(),
                                value: mul_8h_ins,
                            },
                            AsmOperandKind::In {
                                constraint: "vreg_low16".to_owned(),
                                value: v_in16,
                            },
                        ],
                        clobbers: Vec::new(),
                        options: super::pure_asm_opts(),
                    },
                    TypeId::V128_I16,
                )
                .unwrap();
            fb.ret(&[mla_h]);
            fb.finish();
        }
        let m = mb.finish();
        wz_ir::verify_module(&m).expect("zmij trunc/load/insert_lane IR must verify");
        let f = m.defined_func(fid).unwrap();

        let expected_m32 = super::MatchedLaneSrc::GlobalConstVec {
            bytes: expect_m32,
            lane_ty: TypeId::I32,
        };
        let expected_m16 = super::MatchedLaneSrc::GlobalConstVec {
            bytes: expect_m16,
            lane_ty: TypeId::I16,
        };
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), m32_0, TypeId::I32),
            Some((expected_m32, 0))
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), m32_1, TypeId::I32),
            Some((expected_m32, 1))
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), m32_2, TypeId::I32),
            Some((expected_m32, 2))
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), m32_3, TypeId::I32),
            Some((expected_m32, 3))
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), m16_0, TypeId::I16),
            Some((expected_m16, 0))
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), m16_1, TypeId::I16),
            Some((expected_m16, 1))
        );

        // `dup` and indexed `mul` unwrap `VecInsertLane(zero, Load(I64, ro+off), 0)`.
        assert_eq!(
            super::match_aarch64_lane_src_from_v128_splat(f, Some(&m), dup_2s_ins, TypeId::I32, true),
            Some((expected_m32, 1))
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_v128_splat(f, Some(&m), dup_4s_ins, TypeId::I32, false),
            Some((expected_m32, 2))
        );
        let mul_inst =
            &f.insts[wz_ir::InstId::new(f.value_meta(mul_8h_ins).unwrap().def).index()];
        let (_, mul_vsrc, mul_idx) =
            super::match_mul_indexed_inline_asm(f, mul_inst, "8h", "h", 7).unwrap();
        assert_eq!(
            super::resolve_v128_lane_src(f, Some(&m), mul_vsrc, mul_idx, TypeId::I16, 6),
            Some((expected_m16, 1))
        );

        // `VecShuffle` low-64 uniform mask and `VecInsertLane(V128_I64)` uniform splat.
        assert_eq!(
            super::match_aarch64_lane_src_from_v128_splat(f, Some(&m), shuf_low64, TypeId::I32, false),
            None
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_v128_splat(f, Some(&m), shuf_low64, TypeId::I32, true),
            Some((expected_m32, 1))
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_v128_splat(
                f,
                Some(&m),
                ins_splat_v64,
                TypeId::I32,
                false
            ),
            None
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_v128_splat(
                f,
                Some(&m),
                ins_splat_v64,
                TypeId::I32,
                true
            ),
            Some((expected_m32, 0))
        );
        // Unknown param `i64` keeps its original `VecInsertLane` untouched.
        assert_eq!(
            super::resolve_v128_lane_src(f, Some(&m), ins_param_v64, 0, TypeId::I32, 6),
            Some((super::MatchedLaneSrc::Vec(ins_param_v64), 0))
        );

        // Same-block forwarding + negative safety guards.
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), slot_fwd_hi, TypeId::I32),
            Some((expected_m32, 1))
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), slot_fwd_clobbered, TypeId::I32),
            None
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), vol_i64_lo, TypeId::I32),
            None
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), vol_i32_lo, TypeId::I16),
            None
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), rw_i64_lo, TypeId::I32),
            None
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), reloc_i64_lo, TypeId::I32),
            None
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), deref_no_v128, TypeId::I32),
            None
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), deref_with_v128, TypeId::I32),
            Some((super::MatchedLaneSrc::Vec(deref_v128), 1))
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), deref_clobbered, TypeId::I32),
            None
        );
        assert_eq!(
            super::match_aarch64_lane_src_from_ssa(f, Some(&m), ext_ro_after_call, TypeId::I32),
            None,
            "empty opaque Rodata extern_data must never reuse Load(V128) across a Call"
        );
    }

    #[test]
    fn zmij_write_to_zmij_buffer_peels_comment_only_asm_barrier_for_rodata() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);

        let mut ro_bytes = vec![0u8; 64];
        for i in 0u32..4 {
            let start = 0x20 + (i * 4) as usize;
            ro_bytes[start..start + 4].copy_from_slice(&(2000i32 + i as i32).to_le_bytes());
        }
        for i in 0u16..8 {
            let start = 0x30 + (i * 2) as usize;
            ro_bytes[start..start + 2].copy_from_slice(&(500i16 + i as i16).to_le_bytes());
        }
        let mut expect_m32 = [0u8; 16];
        expect_m32.copy_from_slice(&ro_bytes[0x20..0x30]);
        let mut expect_m16 = [0u8; 16];
        expect_m16.copy_from_slice(&ro_bytes[0x30..0x40]);

        let ro_id = mb.add_data("zmij_static_data", 64, wz_ir::DataSection::Rodata, ro_bytes.clone());
        let rw_id = mb.add_data("zmij_rw_data", 64, wz_ir::DataSection::Data, ro_bytes.clone());
        let reloc_id = mb.add_data("zmij_reloc_data", 64, wz_ir::DataSection::Rodata, ro_bytes);
        mb.add_data_reloc(reloc_id, 0x24, wz_ir::GlobalRef::Data(ro_id), 0);
        let ext_ro_id = mb.add_data("zmij_ext_ro_19d", 16, wz_ir::DataSection::Rodata, Vec::new());
        let mut_fn = mb.declare_extern(
            "c_mutate_ext_ro_19d",
            wz_ir::Signature::new(vec![], vec![], CallingConv::C),
        );

        let fid = mb.declare_function(
            "write_to_zmij_buffer_asm_barrier",
            vec![TypeId::V128_I32, TypeId::V128_I16],
            vec![TypeId::I32],
            CallingConv::Rust,
        );
        let (
            m32_0, m32_1, m32_2, m32_3, m16_0, m16_1,
            s32_0, s32_3, s16_1, ins_20_late,
            bad_nop_m32, bad_unclosed_m32, bad_nested_m32, bad_clobber_m32,
            bad_slot_m32, bad_rw_m32, bad_reloc_m32, bad_oob_m32, bad_ext_after_call,
        );
        {
            let mut fb = mb.build_function(fid);
            let b0 = fb.create_block();
            fb.switch_to_block(b0);
            let _ = (fb.param(0), fb.param(1));

            let asm_opts = wz_ir::AsmOptions::default(); // Rust `asm!` leaves `nomem = false`
            let wrap_ptr = |fb: &mut wz_ir::FunctionBuilder<'_>,
                            template: &str,
                            ptr: wz_ir::ValueId,
                            late: bool,
                            clobbers: Vec<String>| {
                let op = if late {
                    AsmOperandKind::InLateOut {
                        constraint: "reg".to_owned(),
                        in_value: ptr,
                        out_ty: TypeId::PTR,
                    }
                } else {
                    AsmOperandKind::InOut {
                        constraint: "reg".to_owned(),
                        in_value: ptr,
                        out_ty: TypeId::PTR,
                    }
                };
                fb.inline_asm(
                    AsmData {
                        template: template.to_owned(),
                        operands: vec![op],
                        clobbers,
                        options: asm_opts,
                    },
                    TypeId::PTR,
                )
                .unwrap()
            };

            let ro_base = fb.addr_of_data(ro_id);
            let d = wrap_ptr(&mut fb, "/*{0}*/", ro_base, false, Vec::new());
            let d_late = wrap_ptr(&mut fb, "  /* {0} */\n/* keep */ ", ro_base, true, Vec::new());
            let off_20 = fb.const_int(TypeId::I64, 0x20);
            let off_28 = fb.const_int(TypeId::I64, 0x28);
            let off_2c = fb.const_int(TypeId::I64, 0x2c);
            let off_30 = fb.const_int(TypeId::I64, 0x30);
            let off_32 = fb.const_int(TypeId::I64, 0x32);
            let off_64 = fb.const_int(TypeId::I64, 64);
            let c16_32 = fb.const_int(TypeId::I32, 16);
            let c32_64 = fb.const_int(TypeId::I64, 32);

            // Exact `write_to_zmij_buffer` pattern with NO pre-existing `Load(V128)`:
            // `x13 = [d+0x20]`, `x10 = [d+0x28]`, `w10 = [d+0x30]` behind `asm!("/*{0}*/", inout(reg) d)`.
            let p20 = fb.ptr_offset(d, off_20);
            let p28 = fb.ptr_offset(d, off_28);
            let p2c = fb.ptr_offset(d, off_2c);
            let p30 = fb.ptr_offset(d, off_30);
            let p32 = fb.ptr_offset(d, off_32);
            let x13 = fb.load(p20, TypeId::I64, 8);
            let x10 = fb.load(p28, TypeId::I64, 8);
            let w10 = fb.load(p30, TypeId::I32, 4);
            m32_0 = fb.cast(Opcode::Trunc, x13, TypeId::I32);
            let x13_hi = fb.binop(Opcode::LShr, InstFlags::NONE, x13, c32_64);
            m32_1 = fb.cast(Opcode::Trunc, x13_hi, TypeId::I32);
            m32_2 = fb.cast(Opcode::Trunc, x10, TypeId::I32);
            let x10_hi = fb.binop(Opcode::LShr, InstFlags::NONE, x10, c32_64);
            m32_3 = fb.cast(Opcode::Trunc, x10_hi, TypeId::I32);
            m16_0 = fb.cast(Opcode::Trunc, w10, TypeId::I16);
            let w10_hi = fb.binop(Opcode::LShr, InstFlags::NONE, w10, c16_32);
            m16_1 = fb.cast(Opcode::Trunc, w10_hi, TypeId::I16);

            // Direct scalar `I32`/`I16` loads + `VecInsertLane` with an extra `Bitcast`.
            s32_0 = fb.load(p20, TypeId::I32, 4);
            s32_3 = fb.load(p2c, TypeId::I32, 4);
            s16_1 = fb.load(p32, TypeId::I16, 2);
            let d_late_bc = fb.cast(Opcode::Bitcast, d_late, TypeId::PTR);
            let p20_late = fb.ptr_offset(d_late_bc, off_20);
            let x13_late = fb.load(p20_late, TypeId::I64, 8);
            let z64 = fb.const_zero(TypeId::V128_I64);
            ins_20_late = fb.vec_insert_lane(z64, 0, x13_late);

            // Negative soundness checks.
            let d_nop = wrap_ptr(&mut fb, "nop /*{0}*/", ro_base, false, Vec::new());
            let pn = fb.ptr_offset(d_nop, off_20);
            bad_nop_m32 = fb.load(pn, TypeId::I32, 4);

            let d_unclosed = wrap_ptr(&mut fb, "/*{0}", ro_base, false, Vec::new());
            let pu = fb.ptr_offset(d_unclosed, off_20);
            bad_unclosed_m32 = fb.load(pu, TypeId::I32, 4);

            let d_nested = wrap_ptr(&mut fb, "/* /* {0} */ */", ro_base, false, Vec::new());
            let pnest = fb.ptr_offset(d_nested, off_20);
            bad_nested_m32 = fb.load(pnest, TypeId::I32, 4);

            let d_clob = wrap_ptr(&mut fb, "/*{0}*/", ro_base, false, vec!["memory".to_owned()]);
            let pcl = fb.ptr_offset(d_clob, off_20);
            bad_clobber_m32 = fb.load(pcl, TypeId::I32, 4);

            // Stack slot behind comment-only `asm!` must NOT be peeled.
            let slot = fb.create_slot(16, 16);
            let sptr = fb.addr_of_slot(slot);
            fb.store(sptr, fb.param(0), 16);
            let sptr_asm = wrap_ptr(&mut fb, "/*{0}*/", sptr, false, Vec::new());
            bad_slot_m32 = fb.load(sptr_asm, TypeId::I32, 4);

            let rw_base = fb.addr_of_data(rw_id);
            let d_rw = wrap_ptr(&mut fb, "/*{0}*/", rw_base, false, Vec::new());
            let prw = fb.ptr_offset(d_rw, off_20);
            bad_rw_m32 = fb.load(prw, TypeId::I32, 4);

            let reloc_base = fb.addr_of_data(reloc_id);
            let d_rel = wrap_ptr(&mut fb, "/*{0}*/", reloc_base, false, Vec::new());
            let prel = fb.ptr_offset(d_rel, off_20);
            bad_reloc_m32 = fb.load(prel, TypeId::I32, 4);

            let p_oob = fb.ptr_offset(d, off_64);
            bad_oob_m32 = fb.load(p_oob, TypeId::I32, 4);

            let ext_base = fb.addr_of_data(ext_ro_id);
            let d_ext = wrap_ptr(&mut fb, "/*{0}*/", ext_base, false, Vec::new());
            let _ = fb.load(d_ext, TypeId::V128_I32, 16);
            fb.call(mut_fn, &[], TypeId::VOID, None, None);
            bad_ext_after_call = fb.load(d_ext, TypeId::I32, 4);

            fb.ret(&[m32_0]);
            fb.finish();
        }
        let m = mb.finish();
        wz_ir::verify_module(&m).expect("zmij asm-barrier IR must verify");
        let f = m.defined_func(fid).unwrap();

        let expected_m32 = super::MatchedLaneSrc::GlobalConstVec {
            bytes: expect_m32,
            lane_ty: TypeId::I32,
        };
        let expected_m16 = super::MatchedLaneSrc::GlobalConstVec {
            bytes: expect_m16,
            lane_ty: TypeId::I16,
        };
        assert_eq!(super::match_aarch64_lane_src_from_ssa(f, Some(&m), m32_0, TypeId::I32), Some((expected_m32, 0)));
        assert_eq!(super::match_aarch64_lane_src_from_ssa(f, Some(&m), m32_1, TypeId::I32), Some((expected_m32, 1)));
        assert_eq!(super::match_aarch64_lane_src_from_ssa(f, Some(&m), m32_2, TypeId::I32), Some((expected_m32, 2)));
        assert_eq!(super::match_aarch64_lane_src_from_ssa(f, Some(&m), m32_3, TypeId::I32), Some((expected_m32, 3)));
        assert_eq!(super::match_aarch64_lane_src_from_ssa(f, Some(&m), m16_0, TypeId::I16), Some((expected_m16, 0)));
        assert_eq!(super::match_aarch64_lane_src_from_ssa(f, Some(&m), m16_1, TypeId::I16), Some((expected_m16, 1)));
        assert_eq!(super::match_aarch64_lane_src_from_ssa(f, Some(&m), s32_0, TypeId::I32), Some((expected_m32, 0)));
        assert_eq!(super::match_aarch64_lane_src_from_ssa(f, Some(&m), s32_3, TypeId::I32), Some((expected_m32, 3)));
        assert_eq!(super::match_aarch64_lane_src_from_ssa(f, Some(&m), s16_1, TypeId::I16), Some((expected_m16, 1)));
        assert_eq!(
            super::resolve_v128_lane_src_ext(f, Some(&m), None, ins_20_late, 1, TypeId::I32, 8),
            Some((expected_m32, 1))
        );

        assert_eq!(super::match_aarch64_lane_src_from_ssa(f, Some(&m), bad_nop_m32, TypeId::I32), None);
        assert_eq!(super::match_aarch64_lane_src_from_ssa(f, Some(&m), bad_unclosed_m32, TypeId::I32), None);
        assert_eq!(super::match_aarch64_lane_src_from_ssa(f, Some(&m), bad_nested_m32, TypeId::I32), None);
        assert_eq!(super::match_aarch64_lane_src_from_ssa(f, Some(&m), bad_clobber_m32, TypeId::I32), None);
        assert_eq!(super::match_aarch64_lane_src_from_ssa(f, Some(&m), bad_slot_m32, TypeId::I32), None);
        assert_eq!(super::match_aarch64_lane_src_from_ssa(f, Some(&m), bad_rw_m32, TypeId::I32), None);
        assert_eq!(super::match_aarch64_lane_src_from_ssa(f, Some(&m), bad_reloc_m32, TypeId::I32), None);
        assert_eq!(super::match_aarch64_lane_src_from_ssa(f, Some(&m), bad_oob_m32, TypeId::I32), None);
        assert_eq!(super::match_aarch64_lane_src_from_ssa(f, Some(&m), bad_ext_after_call, TypeId::I32), None);
    }
}
