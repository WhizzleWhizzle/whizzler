//! Type lowering (`BaseTypeCodegenMethods`, `LayoutTypeCodegenMethods`,
//! `TypeMembershipCodegenMethods`) mapping Rust `TyAndLayout` and ABI `CastTarget`
//! descriptors onto [`WzType`] and native `wz-ir` [`TypeId`].

use rustc_abi::{
    AddressSpace, BackendRepr, Float, HasDataLayout, Integer, Primitive, Reg, RegKind, Scalar,
};
use rustc_codegen_ssa::traits::{
    BaseTypeCodegenMethods, LayoutTypeCodegenMethods, TypeMembershipCodegenMethods,
};
use rustc_middle::ty::Ty;
use rustc_middle::ty::layout::TyAndLayout;
use rustc_target::callconv::{CastTarget, FnAbi};
use wz_ir::{LaneType, TypeId, VecWidth};

use crate::abi::lower_fn_abi;
use crate::cx::{WzCodegenCx, align_up};
use crate::repr::{AggTypeDef, ConstDef, WzFnSigDef, WzType, WzValue};

/// Converts a `rustc_abi::Integer` to a native `wz-ir` [`TypeId`].
#[inline]
pub const fn integer_to_ir(int: Integer) -> TypeId {
    match int {
        Integer::I8 => TypeId::I8,
        Integer::I16 => TypeId::I16,
        Integer::I32 => TypeId::I32,
        Integer::I64 => TypeId::I64,
        Integer::I128 => TypeId::I128,
    }
}

/// Converts a `rustc_abi::Float` to a native `wz-ir` [`TypeId`].
#[inline]
pub const fn float_to_ir(fl: Float) -> TypeId {
    match fl {
        Float::F16 => TypeId::F16,
        Float::F16B => TypeId::I16,
        Float::F32 => TypeId::F32,
        Float::F64 => TypeId::F64,
        Float::F128 | Float::X87F80 | Float::PpcF128 => TypeId::F128,
    }
}

/// Converts a `rustc_abi::Primitive` to a native `wz-ir` [`TypeId`].
#[inline]
pub const fn primitive_to_ir(prim: Primitive) -> TypeId {
    match prim {
        Primitive::Int(i, _) => integer_to_ir(i),
        Primitive::Float(f) => float_to_ir(f),
        Primitive::Pointer(_) => TypeId::PTR,
    }
}

/// Converts a `rustc_abi::Scalar` to a native `wz-ir` [`TypeId`].
///
/// When `immediate` is `true`, booleans (`valid_range = 0..=1` on `I8`) map to `TypeId::I1`;
/// in memory (`immediate == false`) they occupy `TypeId::I8`.
#[inline]
pub fn scalar_to_ir(scalar: Scalar, immediate: bool) -> TypeId {
    if immediate && scalar.is_bool() {
        TypeId::I1
    } else {
        primitive_to_ir(scalar.primitive())
    }
}

/// Converts a scalar [`TypeId`] into a native SIMD [`LaneType`] if representable.
#[inline]
pub const fn scalar_to_lane(ty: TypeId) -> Option<LaneType> {
    match ty {
        TypeId::I8 => Some(LaneType::I8),
        TypeId::I16 => Some(LaneType::I16),
        TypeId::I32 => Some(LaneType::I32),
        TypeId::I64 => Some(LaneType::I64),
        TypeId::F16 => Some(LaneType::F16),
        TypeId::F32 => Some(LaneType::F32),
        TypeId::F64 => Some(LaneType::F64),
        _ => None,
    }
}

/// Maps `(element_scalar, lane_count)` to either a native `wz-ir` `V128`/`V256`/`V512`
/// vector type or an interned `AggTypeDef::SoftVec` for non-native widths.
pub fn simd_vector_wz_type<'tcx>(cx: &WzCodegenCx<'tcx>, element: Scalar, count: u64) -> WzType {
    let elem_ir = scalar_to_ir(element, false);
    if let Some(lane) = scalar_to_lane(elem_ir) {
        let total_bytes = (lane.bytes() as u64).saturating_mul(count);
        let width = match total_bytes {
            16 => Some(VecWidth::V128),
            32 => Some(VecWidth::V256),
            64 => Some(VecWidth::V512),
            _ => None,
        };
        if let Some(w) = width {
            return WzType::Ir(TypeId::vec(w, lane));
        }
    }
    cx.state.borrow_mut().intern_agg_type(AggTypeDef::SoftVec {
        elem: elem_ir,
        count,
    })
}

/// Converts a single ABI [`Reg`] into a native `wz-ir` [`TypeId`].
pub fn reg_to_ir(reg: &Reg) -> TypeId {
    let bytes = reg.size.bytes();
    match reg.kind {
        RegKind::Integer => match bytes {
            0 | 1 => TypeId::I8,
            2 => TypeId::I16,
            3 | 4 => TypeId::I32,
            5..=8 => TypeId::I64,
            _ => TypeId::I128,
        },
        RegKind::Float | RegKind::PpcF128 => match bytes {
            2 => TypeId::F16,
            4 => TypeId::F32,
            8 => TypeId::F64,
            _ => TypeId::F128,
        },
        RegKind::Vector { hint_vector_elem } => {
            let lane = scalar_to_lane(primitive_to_ir(hint_vector_elem)).unwrap_or(LaneType::I8);
            match bytes {
                16 => TypeId::vec(VecWidth::V128, lane),
                32 => TypeId::vec(VecWidth::V256, lane),
                64 => TypeId::vec(VecWidth::V512, lane),
                8 => TypeId::I64,
                4 => TypeId::I32,
                2 => TypeId::I16,
                _ => TypeId::I8,
            }
        }
    }
}

/// Decomposes an ABI [`CastTarget`] into `(units, offsets, total_size, align)`.
pub fn decompose_cast_target(
    cast: &CastTarget,
    ptr_bytes: u32,
) -> (Vec<TypeId>, Vec<u64>, u64, u32) {
    let mut units = Vec::new();
    let mut offsets = Vec::new();
    let mut max_align = 1u32;

    if let Some(rest_offset) = cast.rest_offset {
        debug_assert_eq!(cast.prefix.len(), 1);
        let u0 = reg_to_ir(&cast.prefix[0]);
        let u1 = reg_to_ir(&cast.rest.unit);
        let u0_sz = u0.byte_size(ptr_bytes).unwrap_or(1) as u64;
        let u1_sz = u1.byte_size(ptr_bytes).unwrap_or(1) as u64;
        let off1 = rest_offset.bytes();
        units.push(u0);
        offsets.push(0);
        units.push(u1);
        offsets.push(off1);
        max_align = (u0_sz as u32)
            .max(u1_sz as u32)
            .clamp(1, 16)
            .next_power_of_two();
        let total_size = align_up(off1 + u1_sz, max_align as u64);
        return (units, offsets, total_size, max_align);
    }

    let mut cur_off = 0u64;
    for reg in &cast.prefix {
        let ir = reg_to_ir(reg);
        let sz = ir.byte_size(ptr_bytes).unwrap_or(1) as u64;
        let align = (sz as u32).clamp(1, 16).next_power_of_two();
        cur_off = align_up(cur_off, align as u64);
        units.push(ir);
        offsets.push(cur_off);
        cur_off += sz;
        max_align = max_align.max(align);
    }

    let unit_bytes = cast.rest.unit.size.bytes();
    let total_rest = cast.rest.total.bytes();
    if unit_bytes > 0 && total_rest > 0 {
        let full = total_rest / unit_bytes;
        let rem = total_rest % unit_bytes;
        let unit_ir = reg_to_ir(&cast.rest.unit);
        let unit_align = (unit_bytes as u32).clamp(1, 16).next_power_of_two();
        max_align = max_align.max(unit_align);

        for _ in 0..full {
            cur_off = align_up(cur_off, unit_align as u64);
            units.push(unit_ir);
            offsets.push(cur_off);
            cur_off += unit_bytes;
        }
        if rem > 0 {
            let rem_ir = match rem {
                1 => TypeId::I8,
                2 => TypeId::I16,
                3 | 4 => TypeId::I32,
                5..=8 => TypeId::I64,
                _ => TypeId::I128,
            };
            let rem_sz = rem_ir.byte_size(ptr_bytes).unwrap_or(1) as u64;
            let rem_align = (rem_sz as u32).clamp(1, 16).next_power_of_two();
            cur_off = align_up(cur_off, rem_align as u64);
            units.push(rem_ir);
            offsets.push(cur_off);
            cur_off += rem_sz;
            max_align = max_align.max(rem_align);
        }
    }

    let total_size = align_up(cur_off, max_align as u64);
    (units, offsets, total_size, max_align)
}

impl<'tcx> BaseTypeCodegenMethods for WzCodegenCx<'tcx> {
    fn type_i8(&self) -> Self::Type {
        WzType::Ir(TypeId::I8)
    }
    fn type_i16(&self) -> Self::Type {
        WzType::Ir(TypeId::I16)
    }
    fn type_i32(&self) -> Self::Type {
        WzType::Ir(TypeId::I32)
    }
    fn type_i64(&self) -> Self::Type {
        WzType::Ir(TypeId::I64)
    }
    fn type_i128(&self) -> Self::Type {
        WzType::Ir(TypeId::I128)
    }
    fn type_isize(&self) -> Self::Type {
        match self.data_layout().pointer_size().bits() {
            16 => WzType::Ir(TypeId::I16),
            32 => WzType::Ir(TypeId::I32),
            64 => WzType::Ir(TypeId::I64),
            _ => WzType::Ir(TypeId::I64),
        }
    }

    fn type_f16(&self) -> Self::Type {
        WzType::Ir(TypeId::F16)
    }
    fn type_f16b(&self) -> Self::Type {
        WzType::Ir(TypeId::I16)
    }
    fn type_f32(&self) -> Self::Type {
        WzType::Ir(TypeId::F32)
    }
    fn type_f64(&self) -> Self::Type {
        WzType::Ir(TypeId::F64)
    }
    fn type_f128(&self) -> Self::Type {
        WzType::Ir(TypeId::F128)
    }
    fn type_ppcf128(&self) -> Self::Type {
        WzType::Ir(TypeId::F128)
    }
    fn type_x87_f80(&self) -> Self::Type {
        WzType::Ir(TypeId::F128)
    }

    fn type_func(&self, args: &[Self::Type], ret: Self::Type) -> Self::FunctionSignature {
        let mut ir_params = Vec::with_capacity(args.len());
        let mut logical_params = Vec::with_capacity(args.len());
        let mut param_abis = Vec::with_capacity(args.len());
        for &arg_ty in args {
            let start = ir_params.len();
            let ir_ty = self.flatten_type_to_ir(arg_ty);
            ir_params.push(ir_ty);
            logical_params.push((start, 1, arg_ty));
            param_abis.push(crate::repr::ParamAbi::Direct {
                ir_ty,
                zext: false,
                sext: false,
                nonnull: false,
                noalias: false,
                readonly: false,
            });
        }
        let (ir_returns, ret_abi) = match ret {
            WzType::Void => (Vec::new(), crate::repr::RetAbi::Void),
            WzType::Ir(t) if t.is_void() => (Vec::new(), crate::repr::RetAbi::Void),
            WzType::Ir(t) => {
                if let Some((a, b)) = t.pair_elements() {
                    (vec![a, b], crate::repr::RetAbi::Pair(a, b))
                } else if let Some((elem, count)) = t.multi_elements() {
                    (
                        vec![elem; usize::from(count)],
                        crate::repr::RetAbi::MultiDirect { elem, count },
                    )
                } else {
                    (
                        vec![t],
                        crate::repr::RetAbi::Direct {
                            ir_ty: t,
                            zext: false,
                            sext: false,
                        },
                    )
                }
            }
            other => {
                let ir_ty = self.flatten_type_to_ir(other);
                (
                    vec![ir_ty],
                    crate::repr::RetAbi::Direct {
                        ir_ty,
                        zext: false,
                        sext: false,
                    },
                )
            }
        };
        let cc = self.target.default_c_call_conv();
        let ir_sig = wz_ir::Signature::new(ir_params, ir_returns, cc);
        let def = WzFnSigDef {
            ir_sig,
            logical_params,
            param_abis,
            ret_abi,
            logical_ret_ty: ret,
            fixed_arg_count: None,
            synthetic_sret: false,
        };
        self.state.borrow_mut().intern_fn_sig(def)
    }

    fn type_ptr(&self) -> Self::Type {
        WzType::Ir(TypeId::PTR)
    }

    fn type_ptr_ext(&self, _address_space: AddressSpace) -> Self::Type {
        WzType::Ir(TypeId::PTR)
    }

    fn vector_element_type_and_length(&self, ty: Self::Type) -> Option<(Self::Type, u64)> {
        match ty {
            WzType::Ir(ir) => ir
                .vec_info()
                .map(|(_, lane, count)| (WzType::Ir(lane.scalar_type()), count as u64)),
            WzType::Agg(id) => match &self.state.borrow().agg_types[id.0 as usize] {
                AggTypeDef::SoftVec { elem, count } => Some((WzType::Ir(*elem), *count)),
                _ => None,
            },
            WzType::Void => None,
        }
    }

    fn float_type(&self, ty: Self::Type) -> Option<Float> {
        match ty {
            WzType::Ir(TypeId::F16) => Some(Float::F16),
            WzType::Ir(TypeId::F32) => Some(Float::F32),
            WzType::Ir(TypeId::F64) => Some(Float::F64),
            WzType::Ir(TypeId::F128) => Some(Float::F128),
            _ => None,
        }
    }

    fn int_width(&self, ty: Self::Type) -> Option<u64> {
        match ty {
            WzType::Ir(ir) => ir.int_bits().map(u64::from),
            _ => None,
        }
    }

    fn val_ty(&self, v: Self::Value) -> Self::Type {
        match v {
            WzValue::Zst => WzType::Void,
            WzValue::Ssa { ty, .. } => ty,
            WzValue::SlotAddr { .. } => WzType::Ir(TypeId::PTR),
            WzValue::Const(cid) => match &self.state.borrow().consts[cid.0 as usize] {
                ConstDef::Int { ty, .. }
                | ConstDef::Float { ty, .. }
                | ConstDef::Vec { ty, .. } => WzType::Ir(*ty),
                ConstDef::Zero(ty)
                | ConstDef::Undef(ty)
                | ConstDef::Poison(ty)
                | ConstDef::Struct { ty, .. }
                | ConstDef::SoftVec { ty, .. } => *ty,
                ConstDef::NullPtr | ConstDef::IntToPtr { .. } | ConstDef::GlobalAddr { .. } => {
                    WzType::Ir(TypeId::PTR)
                }
                ConstDef::Zst => WzType::Void,
            },
            WzValue::Agg(aid) => self.state.borrow().agg_vals[aid.0 as usize].ty,
        }
    }
}

impl<'tcx> WzCodegenCx<'tcx> {
    /// Converts a [`WzType`] into a single representable `wz-ir` [`TypeId`] (falling back to `PTR`
    /// for opaque memory aggregates when used in a synthetic signature).
    pub fn flatten_type_to_ir(&self, ty: WzType) -> TypeId {
        match ty {
            WzType::Void => TypeId::VOID,
            WzType::Ir(t) => t,
            WzType::Agg(id) => match &self.state.borrow().agg_types[id.0 as usize] {
                AggTypeDef::SoftVec { elem, count } => {
                    let bytes = elem
                        .byte_size(self.target.pointer_bytes() as u32)
                        .unwrap_or(1) as u64
                        * *count;
                    match bytes {
                        0 | 1 => TypeId::I8,
                        2 => TypeId::I16,
                        3 | 4 => TypeId::I32,
                        5..=8 => TypeId::I64,
                        9..=16 => TypeId::I128,
                        _ => TypeId::PTR,
                    }
                }
                _ => TypeId::PTR,
            },
        }
    }

    /// Creates or retrieves an interned [`WzType`] for a non-native vector `(elem, count)`
    /// or native `V128`/`V256`/`V512`.
    pub fn vector_type(&self, elem: TypeId, count: u64) -> WzType {
        if let Some(lane) = scalar_to_lane(elem) {
            let total_bytes = (lane.bytes() as u64).saturating_mul(count);
            let width = match total_bytes {
                16 => Some(VecWidth::V128),
                32 => Some(VecWidth::V256),
                64 => Some(VecWidth::V512),
                _ => None,
            };
            if let Some(w) = width {
                return WzType::Ir(TypeId::vec(w, lane));
            }
        }
        self.state
            .borrow_mut()
            .intern_agg_type(AggTypeDef::SoftVec { elem, count })
    }
}

impl<'tcx> LayoutTypeCodegenMethods<'tcx> for WzCodegenCx<'tcx> {
    fn backend_type(&self, layout: TyAndLayout<'tcx>) -> Self::Type {
        if layout.is_zst() {
            return self.state.borrow_mut().intern_agg_type(AggTypeDef::Opaque {
                size: 0,
                align: (layout.align.bytes() as u32).max(1),
            });
        }
        match layout.backend_repr {
            BackendRepr::Scalar(scalar) => WzType::Ir(scalar_to_ir(scalar, false)),
            BackendRepr::SimdVector { element, count } => {
                simd_vector_wz_type(self, element, count.as_u64())
            }
            BackendRepr::ScalarPair { a, b, b_offset } => {
                let ta = WzType::Ir(scalar_to_ir(a, false));
                let tb = WzType::Ir(scalar_to_ir(b, false));
                self.state.borrow_mut().intern_agg_type(AggTypeDef::Struct {
                    fields: vec![(0, ta), (b_offset.bytes(), tb)],
                    size: layout.size.bytes(),
                    align: (layout.align.bytes() as u32).max(1),
                    packed: false,
                })
            }
            BackendRepr::Memory { .. } | BackendRepr::SimdScalableVector { .. } => {
                self.state.borrow_mut().intern_agg_type(AggTypeDef::Opaque {
                    size: layout.size.bytes(),
                    align: (layout.align.bytes() as u32).max(1),
                })
            }
        }
    }

    fn cast_backend_type(&self, ty: &CastTarget) -> Self::Type {
        let ptr_bytes = self.target.pointer_bytes() as u32;
        let (units, offsets, size, align) = decompose_cast_target(ty, ptr_bytes);
        match units.as_slice() {
            [] => WzType::Void,
            [single] => WzType::Ir(*single),
            _ => {
                let fields = offsets
                    .into_iter()
                    .zip(units.into_iter().map(WzType::Ir))
                    .collect();
                self.state.borrow_mut().intern_agg_type(AggTypeDef::Struct {
                    fields,
                    size,
                    align,
                    packed: false,
                })
            }
        }
    }

    fn fn_decl_backend_type(&self, fn_abi: &FnAbi<'tcx, Ty<'tcx>>) -> Self::FunctionSignature {
        let def = lower_fn_abi(self, fn_abi);
        self.state.borrow_mut().intern_fn_sig(def)
    }

    fn fn_ptr_backend_type(&self, _fn_abi: &FnAbi<'tcx, Ty<'tcx>>) -> Self::Type {
        WzType::Ir(TypeId::PTR)
    }

    fn reg_backend_type(&self, ty: &Reg) -> Self::Type {
        WzType::Ir(reg_to_ir(ty))
    }

    fn immediate_backend_type(&self, layout: TyAndLayout<'tcx>) -> Self::Type {
        match layout.backend_repr {
            BackendRepr::Scalar(scalar) => WzType::Ir(scalar_to_ir(scalar, true)),
            BackendRepr::ScalarPair { a, b, .. } => {
                let ta = scalar_to_ir(a, true);
                let tb = scalar_to_ir(b, true);
                WzType::Ir(
                    TypeId::pair(ta, tb).expect("scalar pair elements must be valid pair types"),
                )
            }
            BackendRepr::SimdVector { element, count } => {
                simd_vector_wz_type(self, element, count.as_u64())
            }
            BackendRepr::Memory { .. } | BackendRepr::SimdScalableVector { .. } => {
                self.backend_type(layout)
            }
        }
    }

    fn scalar_pair_element_backend_type(
        &self,
        layout: TyAndLayout<'tcx>,
        index: usize,
        immediate: bool,
    ) -> Self::Type {
        let BackendRepr::ScalarPair { a, b, .. } = layout.backend_repr else {
            panic!("scalar_pair_element_backend_type called on non-ScalarPair layout: {layout:?}");
        };
        let scalar = match index {
            0 => a,
            1 => b,
            _ => panic!("scalar_pair_element_backend_type index out of bounds: {index}"),
        };
        WzType::Ir(scalar_to_ir(scalar, immediate))
    }
}

impl<'tcx> TypeMembershipCodegenMethods<'tcx> for WzCodegenCx<'tcx> {}
