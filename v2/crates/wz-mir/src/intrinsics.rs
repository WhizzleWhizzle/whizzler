//! Rust compiler intrinsic lowering (`IntrinsicCallBuilderMethods`) directly to
//! `wz-ir` operations, `simd.rs` vector ops, libm extern calls, or MIR fallback bodies.

use rustc_abi::{BackendRepr, Size};
use rustc_codegen_ssa::RetagInfo;
use rustc_codegen_ssa::common::IntPredicate;
use rustc_codegen_ssa::diagnostics::InvalidMonomorphization;
use rustc_codegen_ssa::mir::IntrinsicResult;
use rustc_codegen_ssa::mir::operand::{OperandRef, OperandValue};
use rustc_codegen_ssa::mir::place::PlaceValue;
use rustc_codegen_ssa::traits::{
    BaseTypeCodegenMethods, BuilderMethods, ConstCodegenMethods, IntrinsicCallBuilderMethods,
    LayoutTypeCodegenMethods, MiscCodegenMethods, OverflowOp,
};
use rustc_middle::ty::layout::{HasTyCtxt, HasTypingEnv, LayoutOf, TyAndLayout};
use rustc_middle::ty::{self, Instance, Ty};
use rustc_span::Span;

use wz_ir::{
    CallData, CallTarget, CallingConv, EhAux, EhClause, ICmpPred, InstFlags, Opcode, Signature,
    TrapCode, TypeId, ValueFlags, ValueId,
};

use crate::builder::WzBuilder;
use crate::repr::{ConstDef, WzType, WzValue};
use crate::simd::{
    emit_scalar_saturating, try_codegen_simd_intrinsic, try_lower_vendor_simd_intrinsic,
};

fn int_width_signed(ty: Ty<'_>, ptr_bits: u64) -> Option<(u64, bool)> {
    match ty.kind() {
        ty::Int(i) => Some((i.bit_width().unwrap_or(ptr_bits), true)),
        ty::Uint(u) => Some((u.bit_width().unwrap_or(ptr_bits), false)),
        _ => None,
    }
}

pub(crate) fn emit_copysign<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    mag: ValueId,
    sgn: ValueId,
    fty: TypeId,
) -> ValueId {
    if fty == TypeId::F128 {
        return bx.emit_inst(
            Opcode::FCopySign,
            TypeId::F128,
            &[mag.raw(), sgn.raw()],
            0,
            InstFlags::NONE,
        );
    }
    let (ity, sign_mask, mag_mask) = match fty {
        TypeId::F16 => (TypeId::I16, 0x8000u64, 0x7FFFu64),
        TypeId::F32 => (TypeId::I32, 0x8000_0000u64, 0x7FFF_FFFFu64),
        TypeId::F64 => (
            TypeId::I64,
            0x8000_0000_0000_0000u64,
            0x7FFF_FFFF_FFFF_FFFFu64,
        ),
        _ => return mag,
    };
    let mag_i = bx.emit_inst(Opcode::Bitcast, ity, &[mag.raw()], 0, InstFlags::NONE);
    let sgn_i = bx.emit_inst(Opcode::Bitcast, ity, &[sgn.raw()], 0, InstFlags::NONE);
    let m_mask = bx.hoist_const_int(ity, mag_mask);
    let s_mask = bx.hoist_const_int(ity, sign_mask);
    let m_bits = bx.emit_inst(
        Opcode::And,
        ity,
        &[mag_i.raw(), m_mask.raw()],
        0,
        InstFlags::NONE,
    );
    let s_bits = bx.emit_inst(
        Opcode::And,
        ity,
        &[sgn_i.raw(), s_mask.raw()],
        0,
        InstFlags::NONE,
    );
    let comb = bx.emit_inst(
        Opcode::Or,
        ity,
        &[m_bits.raw(), s_bits.raw()],
        0,
        InstFlags::NONE,
    );
    bx.emit_inst(Opcode::Bitcast, fty, &[comb.raw()], 0, InstFlags::NONE)
}

pub(crate) fn emit_libm_call<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    sym_name: &str,
    param_tys: &[TypeId],
    ret_ty: TypeId,
    arg_vals: &[ValueId],
) -> WzValue {
    let sig = Signature::new(param_tys.to_vec(), vec![ret_ty], CallingConv::C);
    let callee = bx.cx().declare_extern_ir_fn(sym_name, sig.clone());
    let v = bx.emit_direct_ir_call(callee, sig, arg_vals);
    bx.ssa(v, ret_ty)
}

impl<'a, 'tcx> IntrinsicCallBuilderMethods<'tcx> for WzBuilder<'a, 'tcx> {
    fn codegen_intrinsic_call(
        &mut self,
        instance: Instance<'tcx>,
        args: &[OperandRef<'tcx, WzValue>],
        result_layout: TyAndLayout<'tcx>,
        result_place: Option<PlaceValue<WzValue>>,
        span: Span,
    ) -> IntrinsicResult<'tcx, WzValue> {
        let tcx = self.tcx();
        let name = tcx.item_name(instance.def_id());
        let fn_args = instance.args;
        let ptr_bits = u64::from(tcx.sess.target.pointer_width);

        // 1. Portable SIMD intrinsics (`simd_*`).
        if let Some(res) = try_codegen_simd_intrinsic(
            self,
            instance,
            name,
            args,
            result_layout,
            result_place,
            span,
        ) {
            return normalize_intrinsic_result(self, res, result_layout);
        }

        let op_val = match name.as_str() {
            // ---- Control flow / hints / traps ----
            "unreachable" => {
                self.unreachable();
                OperandValue::ZeroSized
            }
            "breakpoint" => {
                self.emit_void_inst(Opcode::Trap, &[], TrapCode::Abort as u16, InstFlags::NONE);
                OperandValue::ZeroSized
            }
            "assume" => {
                self.assume(args[0].immediate());
                OperandValue::ZeroSized
            }
            // `va_arg(&mut VaList) -> T`: ABI-aware walk of the received `va_list`
            // using the enclosing function's calling convention and full `TyAndLayout`.
            "va_arg" => {
                let res = crate::va_arg::codegen_va_arg_intrinsic(
                    self,
                    args[0].immediate(),
                    result_layout,
                    result_place,
                );
                return normalize_intrinsic_result(self, res, result_layout);
            }
            "va_copy" => {
                crate::va_arg::emit_va_copy(self, args[0].immediate(), args[1].immediate());
                OperandValue::ZeroSized
            }
            "va_end" => {
                crate::va_arg::emit_va_end(self, args[0].immediate());
                OperandValue::ZeroSized
            }
            "likely" | "unlikely" => {
                let cond = args[0].immediate();
                let res = self.expect(cond, name.as_str() == "likely");
                OperandValue::Immediate(res)
            }
            "prefetch_read_data"
            | "prefetch_write_data"
            | "prefetch_read_instruction"
            | "prefetch_write_instruction" => {
                let write = name.as_str().contains("write");
                let locality: u16 = fn_args
                    .get(1)
                    .and_then(|arg| arg.as_const())
                    .and_then(|c| crate::rustc_compat::const_try_to_leaf(c))
                    .map(|leaf| leaf.to_i32().clamp(0, 3) as u16)
                    .unwrap_or(3);
                let ptr = self.ensure_scalar(args[0].immediate(), TypeId::PTR);
                let aux = u16::from(write) | (locality << 1);
                self.emit_void(Opcode::Prefetch, InstFlags::NONE, &[ptr.raw()], aux);
                OperandValue::ZeroSized
            }
            "black_box" => {
                if result_layout.is_zst() {
                    OperandValue::ZeroSized
                } else {
                    let emit_barrier = |bx: &mut Self, ptr: WzValue| {
                        let ptr_ir = bx.ensure_scalar(ptr, TypeId::PTR);
                        let _ = bx.emit_inline_asm(
                            TypeId::VOID,
                            wz_ir::AsmData {
                                template: String::new(),
                                operands: vec![wz_ir::AsmOperandKind::In {
                                    constraint: "reg".to_owned(),
                                    value: ptr_ir,
                                }],
                                clobbers: vec!["memory".to_owned()],
                                options: wz_ir::AsmOptions {
                                    pure_asm: false,
                                    nomem: false,
                                    readonly: false,
                                    preserves_flags: true,
                                    noreturn: false,
                                    nostack: true,
                                    att_syntax: false,
                                    may_unwind: false,
                                },
                            },
                        );
                    };
                    match args[0].val {
                        OperandValue::Immediate(v) => {
                            if let Some(dst) = result_place {
                                let dst_ref = rustc_codegen_ssa::mir::place::PlaceRef {
                                    val: dst,
                                    layout: result_layout,
                                };
                                OperandValue::Immediate(v).store(self, dst_ref);
                                emit_barrier(self, dst.llval);
                                return IntrinsicResult::WroteIntoPlace;
                            }
                            let slot = self.alloca(
                                result_layout.size,
                                crate::rustc_compat::layout_align(result_layout.align),
                            );
                            let place = rustc_codegen_ssa::mir::place::PlaceRef::new_sized(
                                slot,
                                result_layout,
                            );
                            OperandValue::Immediate(v).store(self, place);
                            emit_barrier(self, slot);
                            self.load_operand(place).val
                        }
                        OperandValue::Pair(a, b) => {
                            if let Some(dst) = result_place {
                                let dst_ref = rustc_codegen_ssa::mir::place::PlaceRef {
                                    val: dst,
                                    layout: result_layout,
                                };
                                OperandValue::Pair(a, b).store(self, dst_ref);
                                emit_barrier(self, dst.llval);
                                return IntrinsicResult::WroteIntoPlace;
                            }
                            let slot = self.alloca(
                                result_layout.size,
                                crate::rustc_compat::layout_align(result_layout.align),
                            );
                            let place = rustc_codegen_ssa::mir::place::PlaceRef::new_sized(
                                slot,
                                result_layout,
                            );
                            OperandValue::Pair(a, b).store(self, place);
                            emit_barrier(self, slot);
                            self.load_operand(place).val
                        }
                        OperandValue::Ref(pv) => {
                            if let Some(dst) = result_place {
                                // Copy at most once directly into `dst`, then apply the opaque
                                // barrier in-place on `dst` without allocating an extra stack slot.
                                if pv.llval != dst.llval {
                                    self.typed_place_copy(dst, pv, result_layout);
                                }
                                emit_barrier(self, dst.llval);
                                return IntrinsicResult::WroteIntoPlace;
                            }
                            // Operate zero-copy in-place on `pv` without duplicating a stack slot.
                            emit_barrier(self, pv.llval);
                            self.load_operand(pv.with_type(result_layout)).val
                        }
                        OperandValue::ZeroSized => OperandValue::ZeroSized,
                    }
                }
            }
            "forget"
            | "assert_inhabited"
            | "assert_zero_valid"
            | "assert_mem_uninitialized_valid" => OperandValue::ZeroSized,
            "ub_checks" => OperandValue::Immediate(self.const_bool(tcx.sess.ub_checks())),
            "contract_checks" => {
                OperandValue::Immediate(self.const_bool(tcx.sess.contract_checks()))
            }
            "is_val_statically_known" => OperandValue::Immediate(self.const_bool(false)),

            // ---- Bit manipulation ----
            "ctlz" | "ctlz_nonzero" => {
                let ty = fn_args.type_at(0);
                if !ty.is_integral() {
                    tcx.dcx().emit_err(InvalidMonomorphization::BasicIntegerType {
                        span,
                        name,
                        ty,
                    });
                    return IntrinsicResult::Operand(dummy_operand_for_layout(self, result_layout));
                }
                let WzType::Ir(ir_ty) = self.cx().backend_type(self.layout_of(ty)) else {
                    return fallback_or_fail(self, instance, span);
                };
                let v = self.ensure_scalar(args[0].immediate(), ir_ty);
                let r = self.emit_inst(Opcode::Clz, ir_ty, &[v.raw()], 0, InstFlags::NONE);
                let r_u32 = self.coerce_int_width(r, ir_ty, TypeId::I32, false);
                OperandValue::Immediate(self.ssa(r_u32, TypeId::I32))
            }
            "cttz" | "cttz_nonzero" => {
                let ty = fn_args.type_at(0);
                if !ty.is_integral() {
                    tcx.dcx().emit_err(InvalidMonomorphization::BasicIntegerType {
                        span,
                        name,
                        ty,
                    });
                    return IntrinsicResult::Operand(dummy_operand_for_layout(self, result_layout));
                }
                let WzType::Ir(ir_ty) = self.cx().backend_type(self.layout_of(ty)) else {
                    return fallback_or_fail(self, instance, span);
                };
                let v = self.ensure_scalar(args[0].immediate(), ir_ty);
                let r = self.emit_inst(Opcode::Ctz, ir_ty, &[v.raw()], 0, InstFlags::NONE);
                let r_u32 = self.coerce_int_width(r, ir_ty, TypeId::I32, false);
                OperandValue::Immediate(self.ssa(r_u32, TypeId::I32))
            }
            "ctpop" => {
                let ty = fn_args.type_at(0);
                if !ty.is_integral() {
                    tcx.dcx().emit_err(InvalidMonomorphization::BasicIntegerType {
                        span,
                        name,
                        ty,
                    });
                    return IntrinsicResult::Operand(dummy_operand_for_layout(self, result_layout));
                }
                let r = self.ctpop_value(args[0].immediate());
                OperandValue::Immediate(r)
            }
            "bitreverse" => {
                let ty = fn_args.type_at(0);
                if !ty.is_integral() {
                    tcx.dcx().emit_err(InvalidMonomorphization::BasicIntegerType {
                        span,
                        name,
                        ty,
                    });
                    return IntrinsicResult::Operand(dummy_operand_for_layout(self, result_layout));
                }
                let WzType::Ir(ir_ty) = self.cx().backend_type(self.layout_of(ty)) else {
                    return fallback_or_fail(self, instance, span);
                };
                let v = self.ensure_scalar(args[0].immediate(), ir_ty);
                let r = self.emit_inst(Opcode::BitRev, ir_ty, &[v.raw()], 0, InstFlags::NONE);
                OperandValue::Immediate(self.ssa(r, ir_ty))
            }
            "bswap" => {
                let ty = fn_args.type_at(0);
                if !ty.is_integral() {
                    tcx.dcx().emit_err(InvalidMonomorphization::BasicIntegerType {
                        span,
                        name,
                        ty,
                    });
                    return IntrinsicResult::Operand(dummy_operand_for_layout(self, result_layout));
                }
                let WzType::Ir(ir_ty) = self.cx().backend_type(self.layout_of(ty)) else {
                    return fallback_or_fail(self, instance, span);
                };
                if ir_ty == TypeId::I8 {
                    OperandValue::Immediate(args[0].immediate())
                } else {
                    let v = self.ensure_scalar(args[0].immediate(), ir_ty);
                    let r = self.emit_inst(Opcode::Bswap, ir_ty, &[v.raw()], 0, InstFlags::NONE);
                    OperandValue::Immediate(self.ssa(r, ir_ty))
                }
            }
            "rotate_left" | "rotate_right" => {
                let ty = fn_args.type_at(0);
                if !ty.is_integral() {
                    tcx.dcx().emit_err(InvalidMonomorphization::BasicIntegerType {
                        span,
                        name,
                        ty,
                    });
                    return IntrinsicResult::Operand(dummy_operand_for_layout(self, result_layout));
                }
                let WzType::Ir(ir_ty) = self.cx().backend_type(self.layout_of(ty)) else {
                    return fallback_or_fail(self, instance, span);
                };
                let lhs = self.ensure_scalar(args[0].immediate(), ir_ty);
                let rhs_raw = self.ensure_scalar(args[1].immediate(), TypeId::I32);
                let rhs = self.coerce_int_width(rhs_raw, TypeId::I32, ir_ty, false);
                let op = if name.as_str() == "rotate_left" {
                    Opcode::Rotl
                } else {
                    Opcode::Rotr
                };
                let r = self.emit_inst(op, ir_ty, &[lhs.raw(), rhs.raw()], 0, InstFlags::NONE);
                OperandValue::Immediate(self.ssa(r, ir_ty))
            }

            // ---- Overflow / Saturating / Unchecked / Wrapping arithmetic ----
            "add_with_overflow" | "sub_with_overflow" | "mul_with_overflow" => {
                let ty = fn_args.type_at(0);
                let ov_op = match name.as_str() {
                    "add_with_overflow" => OverflowOp::Add,
                    "sub_with_overflow" => OverflowOp::Sub,
                    "mul_with_overflow" => OverflowOp::Mul,
                    _ => unreachable!(),
                };
                let (val, of) =
                    self.checked_binop(ov_op, ty, args[0].immediate(), args[1].immediate());
                OperandValue::Pair(val, of)
            }
            "saturating_add" | "saturating_sub" => {
                let ty = fn_args.type_at(0);
                let signed = int_width_signed(ty, ptr_bits).is_some_and(|(_, s)| s);
                let WzType::Ir(ir_ty) = self.cx().backend_type(self.layout_of(ty)) else {
                    return fallback_or_fail(self, instance, span);
                };
                let a = self.ensure_scalar(args[0].immediate(), ir_ty);
                let b = self.ensure_scalar(args[1].immediate(), ir_ty);
                let r = emit_scalar_saturating(
                    self,
                    name.as_str() == "saturating_add",
                    signed,
                    ir_ty,
                    a,
                    b,
                );
                OperandValue::Immediate(self.ssa(r, ir_ty))
            }
            "unchecked_add" | "unchecked_sub" | "unchecked_mul" => {
                let ty = fn_args.type_at(0);
                let signed = int_width_signed(ty, ptr_bits).is_some_and(|(_, s)| s);
                let a = args[0].immediate();
                let b = args[1].immediate();
                let r = match (name.as_str(), signed) {
                    ("unchecked_add", true) => self.unchecked_sadd(a, b),
                    ("unchecked_add", false) => self.unchecked_uadd(a, b),
                    ("unchecked_sub", true) => self.unchecked_ssub(a, b),
                    ("unchecked_sub", false) => self.unchecked_usub(a, b),
                    ("unchecked_mul", true) => self.unchecked_smul(a, b),
                    ("unchecked_mul", false) => self.unchecked_umul(a, b),
                    _ => unreachable!(),
                };
                OperandValue::Immediate(r)
            }
            "unchecked_div" | "unchecked_rem" => {
                let ty = fn_args.type_at(0);
                let signed = int_width_signed(ty, ptr_bits).is_some_and(|(_, s)| s);
                let a = args[0].immediate();
                let b = args[1].immediate();
                let r = match (name.as_str(), signed) {
                    ("unchecked_div", true) => self.sdiv(a, b),
                    ("unchecked_div", false) => self.udiv(a, b),
                    ("unchecked_rem", true) => self.srem(a, b),
                    ("unchecked_rem", false) => self.urem(a, b),
                    _ => unreachable!(),
                };
                OperandValue::Immediate(r)
            }
            "unchecked_shl" | "unchecked_shr" => {
                let ty = fn_args.type_at(0);
                let signed = int_width_signed(ty, ptr_bits).is_some_and(|(_, s)| s);
                let WzType::Ir(lhs_ir) = self.cx().backend_type(self.layout_of(ty)) else {
                    return fallback_or_fail(self, instance, span);
                };
                let rhs_ty = args[1].layout.ty;
                let WzType::Ir(rhs_ir) = self.cx().backend_type(self.layout_of(rhs_ty)) else {
                    return fallback_or_fail(self, instance, span);
                };
                let lhs = self.ensure_scalar(args[0].immediate(), lhs_ir);
                let rhs = self.ensure_scalar(args[1].immediate(), rhs_ir);
                let rhs_c = self.coerce_int_width(rhs, rhs_ir, lhs_ir, false);
                let op = match (name.as_str(), signed) {
                    ("unchecked_shl", _) => Opcode::Shl,
                    ("unchecked_shr", true) => Opcode::AShr,
                    ("unchecked_shr", false) => Opcode::LShr,
                    _ => unreachable!(),
                };
                let r = self.emit_inst(op, lhs_ir, &[lhs.raw(), rhs_c.raw()], 0, InstFlags::NONE);
                OperandValue::Immediate(self.ssa(r, lhs_ir))
            }
            "wrapping_add" => {
                OperandValue::Immediate(self.add(args[0].immediate(), args[1].immediate()))
            }
            "wrapping_sub" => {
                OperandValue::Immediate(self.sub(args[0].immediate(), args[1].immediate()))
            }
            "wrapping_mul" => {
                OperandValue::Immediate(self.mul(args[0].immediate(), args[1].immediate()))
            }

            // ---- Select unpredictable ----
            "select_unpredictable" => {
                let cond = args[0].immediate();
                if result_layout.is_zst() {
                    OperandValue::ZeroSized
                } else if matches!(
                    result_layout.backend_repr,
                    BackendRepr::Scalar(_)
                        | BackendRepr::SimdVector { .. }
                        | BackendRepr::SimdScalableVector { .. }
                ) {
                    let a = args[1].immediate();
                    let b = args[2].immediate();
                    OperandValue::Immediate(self.select(cond, a, b))
                } else if let (OperandValue::Pair(a0, a1), OperandValue::Pair(b0, b1)) =
                    (args[1].val, args[2].val)
                {
                    let r0 = self.select(cond, a0, b0);
                    let r1 = self.select(cond, a1, b1);
                    OperandValue::Pair(r0, r1)
                } else {
                    let res_al = crate::rustc_compat::layout_align(result_layout.align);
                    let dst = result_place
                        .unwrap_or_else(|| PlaceValue::alloca(self, result_layout.size, res_al));
                    let (a_ptr, a_al) = match args[1].val {
                        OperandValue::Ref(pv) => (pv.llval, pv.align),
                        _ => {
                            let s = PlaceValue::alloca(self, result_layout.size, res_al);
                            args[1].val.store(self, s.with_type(result_layout));
                            (s.llval, s.align)
                        }
                    };
                    let (b_ptr, b_al) = match args[2].val {
                        OperandValue::Ref(pv) => (pv.llval, pv.align),
                        _ => {
                            let s = PlaceValue::alloca(self, result_layout.size, res_al);
                            args[2].val.store(self, s.with_type(result_layout));
                            (s.llval, s.align)
                        }
                    };
                    let chosen = self.select(cond, a_ptr, b_ptr);
                    self.memmove(
                        dst.llval,
                        dst.align,
                        chosen,
                        a_al.min(b_al),
                        self.const_usize(result_layout.size.bytes()),
                        rustc_codegen_ssa::MemFlags::empty(),
                    );
                    if result_place.is_some() {
                        return IntrinsicResult::WroteIntoPlace;
                    }
                    self.load_operand(dst.with_type(result_layout)).val
                }
            }

            // ---- Volatile load / copy_nonoverlapping ----
            "volatile_load" | "unaligned_volatile_load" => {
                let mut src = args[0].deref(self.cx());
                if name.as_str() == "unaligned_volatile_load" {
                    src = src.unaligned();
                }
                if result_layout.is_zst() {
                    OperandValue::ZeroSized
                } else {
                    match result_layout.backend_repr {
                        BackendRepr::Scalar(scalar) => {
                            let ty = self.cx().backend_type(result_layout);
                            let v = self.volatile_load(ty, src.val.llval, src.val.align);
                            OperandValue::Immediate(self.to_immediate_scalar(v, scalar))
                        }
                        BackendRepr::SimdVector { .. }
                        | BackendRepr::SimdScalableVector { .. } => {
                            let ty = self.cx().backend_type(result_layout);
                            let v = self.volatile_load(ty, src.val.llval, src.val.align);
                            OperandValue::Immediate(v)
                        }
                        BackendRepr::ScalarPair { a, b, b_offset } => {
                            let a_ty = self
                                .cx()
                                .scalar_pair_element_backend_type(result_layout, 0, false);
                            let b_ty = self
                                .cx()
                                .scalar_pair_element_backend_type(result_layout, 1, false);
                            let a_raw = self.volatile_load(a_ty, src.val.llval, src.val.align);
                            let a_imm = self.to_immediate_scalar(a_raw, a);

                            let b_ptr = self.inbounds_ptradd(
                                src.val.llval,
                                self.const_usize(b_offset.bytes()),
                            );
                            let b_align = src.val.align.restrict_for_offset(b_offset);
                            let b_raw = self.volatile_load(b_ty, b_ptr, b_align);
                            let b_imm = self.to_immediate_scalar(b_raw, b);
                            OperandValue::Pair(a_imm, b_imm)
                        }
                        BackendRepr::Memory { .. } => {
                            let dst = result_place.unwrap_or_else(|| {
                                PlaceValue::alloca(
                                    self,
                                    result_layout.size,
                                    crate::rustc_compat::layout_align(result_layout.align),
                                )
                            });
                            let sz = self.const_usize(result_layout.size.bytes());
                            self.memcpy(
                                dst.llval,
                                dst.align,
                                src.val.llval,
                                src.val.align,
                                sz,
                                rustc_codegen_ssa::MemFlags::VOLATILE,
                                None,
                            );
                            if result_place.is_some() {
                                return IntrinsicResult::WroteIntoPlace;
                            }
                            self.load_operand(dst.with_type(result_layout)).val
                        }
                    }
                }
            }
            "copy_nonoverlapping" => {
                let pointee_ty = fn_args.type_at(0);
                let layout = self.layout_of(pointee_ty);
                let sz = self.mul(self.const_usize(layout.size.bytes()), args[2].immediate());
                let la = crate::rustc_compat::layout_align(layout.align);
                self.memcpy(
                    args[1].immediate(),
                    la,
                    args[0].immediate(),
                    la,
                    sz,
                    rustc_codegen_ssa::MemFlags::empty(),
                    None,
                );
                OperandValue::ZeroSized
            }

            // ---- Floating-point math (supports generic 1.101/1.102 & legacy suffixed names, incl. f16/f128) ----
            "sqrt" | "sqrtf16" | "sqrtf32" | "sqrtf64" | "sqrtf128" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                if !matches!(fty, TypeId::F16 | TypeId::F32 | TypeId::F64 | TypeId::F128) {
                    return fallback_or_fail(self, instance, span);
                }
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let v = emit_fp_unary_math(self, fty, a, Opcode::FSqrt, "sqrtf128");
                OperandValue::Immediate(v)
            }
            "fabs" | "fabsf16" | "fabsf32" | "fabsf64" | "fabsf128" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                if !matches!(fty, TypeId::F16 | TypeId::F32 | TypeId::F64 | TypeId::F128) {
                    return fallback_or_fail(self, instance, span);
                }
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let v = if fty == TypeId::F16 {
                    let bits =
                        self.emit_inst(Opcode::Bitcast, TypeId::I16, &[a.raw()], 0, InstFlags::NONE);
                    let mask = self.hoist_const_int(TypeId::I16, 0x7FFF);
                    let clr = self.emit_inst(
                        Opcode::And,
                        TypeId::I16,
                        &[bits.raw(), mask.raw()],
                        0,
                        InstFlags::NONE,
                    );
                    self.emit_inst(Opcode::Bitcast, TypeId::F16, &[clr.raw()], 0, InstFlags::NONE)
                } else {
                    self.emit_inst(Opcode::FAbs, fty, &[a.raw()], 0, InstFlags::NONE)
                };
                OperandValue::Immediate(self.ssa(v, fty))
            }
            "minnum"
            | "minnumf16"
            | "minnumf32"
            | "minnumf64"
            | "minnumf128"
            | "minimum_number_nsz"
            | "minimum_number_nsz_f16"
            | "minimum_number_nsz_f32"
            | "minimum_number_nsz_f64"
            | "minimum_number_nsz_f128" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                if !matches!(fty, TypeId::F16 | TypeId::F32 | TypeId::F64 | TypeId::F128) {
                    return fallback_or_fail(self, instance, span);
                }
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let b = self.ensure_scalar(args[1].immediate(), fty);
                let v = emit_fp_bin_math(self, fty, a, b, Opcode::FMin);
                OperandValue::Immediate(v)
            }
            "maxnum"
            | "maxnumf16"
            | "maxnumf32"
            | "maxnumf64"
            | "maxnumf128"
            | "maximum_number_nsz"
            | "maximum_number_nsz_f16"
            | "maximum_number_nsz_f32"
            | "maximum_number_nsz_f64"
            | "maximum_number_nsz_f128" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                if !matches!(fty, TypeId::F16 | TypeId::F32 | TypeId::F64 | TypeId::F128) {
                    return fallback_or_fail(self, instance, span);
                }
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let b = self.ensure_scalar(args[1].immediate(), fty);
                let v = emit_fp_bin_math(self, fty, a, b, Opcode::FMax);
                OperandValue::Immediate(v)
            }
            "minimum" | "minimumf16" | "minimumf32" | "minimumf64" | "minimumf128"
            | "maximum" | "maximumf16" | "maximumf32" | "maximumf64" | "maximumf128" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                let is_max = name.as_str().starts_with("maximum");
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let b = self.ensure_scalar(args[1].immediate(), fty);
                let v = if fty == TypeId::F16 {
                    let aw = self.emit_inst(Opcode::FPExt, TypeId::F32, &[a.raw()], 0, InstFlags::NONE);
                    let bw = self.emit_inst(Opcode::FPExt, TypeId::F32, &[b.raw()], 0, InstFlags::NONE);
                    let r = emit_ieee_min_max(self, aw, bw, TypeId::F32, TypeId::I32, is_max);
                    self.emit_inst(Opcode::FPTrunc, TypeId::F16, &[r.raw()], 0, InstFlags::NONE)
                } else {
                    let Some(ity) = fp_bitcast_int_ty(fty) else {
                        return fallback_or_fail(self, instance, span);
                    };
                    emit_ieee_min_max(self, a, b, fty, ity, is_max)
                };
                OperandValue::Immediate(self.ssa(v, fty))
            }
            "ceil" | "ceilf16" | "ceilf32" | "ceilf64" | "ceilf128" | "floor" | "floorf16"
            | "floorf32" | "floorf64" | "floorf128" | "trunc" | "truncf16" | "truncf32"
            | "truncf64" | "truncf128" | "round" | "roundf16" | "roundf32" | "roundf64"
            | "roundf128" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                if !matches!(fty, TypeId::F16 | TypeId::F32 | TypeId::F64 | TypeId::F128) {
                    return fallback_or_fail(self, instance, span);
                }
                let s = name.as_str();
                let (op, f128_libm) = if s.starts_with("ceil") {
                    (Opcode::FCeil, "ceilf128")
                } else if s.starts_with("floor") {
                    (Opcode::FFloor, "floorf128")
                } else if s.starts_with("trunc") {
                    (Opcode::FTrunc, "truncf128")
                } else {
                    (Opcode::FRound, "roundf128")
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                OperandValue::Immediate(emit_fp_unary_math(self, fty, a, op, f128_libm))
            }
            "round_ties_even"
            | "round_ties_even_f16"
            | "round_ties_even_f32"
            | "round_ties_even_f64"
            | "round_ties_even_f128"
            | "rint"
            | "rintf16"
            | "rintf32"
            | "rintf64"
            | "rintf128"
            | "nearbyint"
            | "nearbyintf16"
            | "nearbyintf32"
            | "nearbyintf64"
            | "nearbyintf128" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                if fty == TypeId::F16 {
                    let r =
                        crate::vendor_intrinsics::aarch64::f16_round::emit_scalar_f16_round_via_f32(
                            self,
                            a,
                            crate::vendor_intrinsics::aarch64::f16_round::F16RoundKind::NearestEven,
                        );
                    OperandValue::Immediate(self.ssa(r, TypeId::F16))
                } else {
                    let Some(v) = emit_fp_libm_unary(self, fty, a, "rintf", "rint", "rintf128")
                    else {
                        return fallback_or_fail(self, instance, span);
                    };
                    OperandValue::Immediate(v)
                }
            }
            "copysign" | "copysignf16" | "copysignf32" | "copysignf64" | "copysignf128" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                if !matches!(fty, TypeId::F16 | TypeId::F32 | TypeId::F64 | TypeId::F128) {
                    return fallback_or_fail(self, instance, span);
                }
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let b = self.ensure_scalar(args[1].immediate(), fty);
                let r = emit_copysign(self, a, b, fty);
                OperandValue::Immediate(self.ssa(r, fty))
            }
            "fma" | "fmaf16" | "fmaf32" | "fmaf64" | "fmaf128" | "fmuladd" | "fmuladdf16"
            | "fmuladdf32" | "fmuladdf64" | "fmuladdf128" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                if !matches!(fty, TypeId::F16 | TypeId::F32 | TypeId::F64 | TypeId::F128) {
                    return fallback_or_fail(self, instance, span);
                }
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let b = self.ensure_scalar(args[1].immediate(), fty);
                let c = self.ensure_scalar(args[2].immediate(), fty);
                OperandValue::Immediate(emit_fp_fma_math(self, fty, a, b, c))
            }
            "sin" | "sinf16" | "sinf32" | "sinf64" | "sinf128" | "cos" | "cosf16" | "cosf32"
            | "cosf64" | "cosf128" | "exp" | "expf16" | "expf32" | "expf64" | "expf128"
            | "exp2" | "exp2f16" | "exp2f32" | "exp2f64" | "exp2f128" | "log" | "logf16"
            | "logf32" | "logf64" | "logf128" | "log10" | "log10f16" | "log10f32" | "log10f64"
            | "log10f128" | "log2" | "log2f16" | "log2f32" | "log2f64" | "log2f128" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                let n = name.as_str();
                let (s32, s64, s128) = if n.starts_with("sin") {
                    ("sinf", "sin", "sinf128")
                } else if n.starts_with("cos") {
                    ("cosf", "cos", "cosf128")
                } else if n.starts_with("exp2") {
                    ("exp2f", "exp2", "exp2f128")
                } else if n.starts_with("exp") {
                    ("expf", "exp", "expf128")
                } else if n.starts_with("log10") {
                    ("log10f", "log10", "log10f128")
                } else if n.starts_with("log2") {
                    ("log2f", "log2", "log2f128")
                } else {
                    ("logf", "log", "logf128")
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let Some(v) = emit_fp_libm_unary(self, fty, a, s32, s64, s128) else {
                    return fallback_or_fail(self, instance, span);
                };
                OperandValue::Immediate(v)
            }
            "pow" | "powf" | "powf16" | "powf32" | "powf64" | "powf128" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let b = self.ensure_scalar(args[1].immediate(), fty);
                let Some(v) = emit_fp_pow(self, fty, a, b) else {
                    return fallback_or_fail(self, instance, span);
                };
                OperandValue::Immediate(v)
            }
            "powi" | "powif16" | "powif32" | "powif64" | "powif128" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let b = self.ensure_scalar(args[1].immediate(), TypeId::I32);
                let Some(v) = emit_fp_powi(self, fty, a, b) else {
                    return fallback_or_fail(self, instance, span);
                };
                OperandValue::Immediate(v)
            }

            // ---- Pointer / Memory comparison ----
            "compare_bytes" => {
                let a = self.ensure_scalar(args[0].immediate(), TypeId::PTR);
                let b = self.ensure_scalar(args[1].immediate(), TypeId::PTR);
                let ptr_int = self.cx().ptr_sized_ir_int();
                let len = self.ensure_scalar(args[2].immediate(), ptr_int);
                let res = emit_libm_call(
                    self,
                    "memcmp",
                    &[TypeId::PTR, TypeId::PTR, ptr_int],
                    TypeId::I32,
                    &[a, b, len],
                );
                OperandValue::Immediate(res)
            }
            "raw_eq" => {
                let t = fn_args.type_at(0);
                let size = self.cx().layout_of(t).size.bytes();
                if size == 0 {
                    OperandValue::Immediate(self.const_bool(true))
                } else if size <= 32 {
                    let a = self.ensure_scalar(args[0].immediate(), TypeId::PTR);
                    let b = self.ensure_scalar(args[1].immediate(), TypeId::PTR);
                    let ptr_int = self.cx().ptr_sized_ir_int();
                    let (load_ty, offset_buf, count): (TypeId, [u64; 4], usize) = match size {
                        1 => (TypeId::I8, [0, 0, 0, 0], 1),
                        2 => (TypeId::I16, [0, 0, 0, 0], 1),
                        3 => (TypeId::I16, [0, 1, 0, 0], 2),
                        4 => (TypeId::I32, [0, 0, 0, 0], 1),
                        5..=7 => (TypeId::I32, [0, size - 4, 0, 0], 2),
                        8 => (TypeId::I64, [0, 0, 0, 0], 1),
                        9..=16 => (TypeId::I64, [0, size - 8, 0, 0], 2),
                        17..=24 => (TypeId::I64, [0, 8, size - 8, 0], 3),
                        25..=32 => (TypeId::I64, [0, 8, 16, size - 8], 4),
                        _ => unreachable!(),
                    };
                    let offsets = &offset_buf[..count];
                    let load_pair = |bx: &mut Self, off: u64| -> (ValueId, ValueId) {
                        let (pa, pb) = if off == 0 {
                            (a, b)
                        } else {
                            let off_v = bx.hoist_const_int(ptr_int, off);
                            let pa = bx.emit_inst(
                                Opcode::PtrOffset,
                                TypeId::PTR,
                                &[a.raw(), off_v.raw()],
                                0,
                                InstFlags::NONE,
                            );
                            let pb = bx.emit_inst(
                                Opcode::PtrOffset,
                                TypeId::PTR,
                                &[b.raw(), off_v.raw()],
                                0,
                                InstFlags::NONE,
                            );
                            (pa, pb)
                        };
                        let va = bx.emit_inst(
                            Opcode::Load,
                            load_ty,
                            &[pa.raw(), 1],
                            0,
                            InstFlags::NONE,
                        );
                        let vb = bx.emit_inst(
                            Opcode::Load,
                            load_ty,
                            &[pb.raw(), 1],
                            0,
                            InstFlags::NONE,
                        );
                        (va, vb)
                    };
                    let eq = if offsets.len() == 1 {
                        let (va, vb) = load_pair(self, offsets[0]);
                        self.emit_inst(
                            Opcode::ICmp,
                            TypeId::I1,
                            &[va.raw(), vb.raw()],
                            ICmpPred::Eq as u16,
                            InstFlags::NONE,
                        )
                    } else {
                        let mut acc: Option<ValueId> = None;
                        for &off in offsets {
                            let (va, vb) = load_pair(self, off);
                            let diff = self.emit_inst(
                                Opcode::Xor,
                                load_ty,
                                &[va.raw(), vb.raw()],
                                0,
                                InstFlags::NONE,
                            );
                            acc = Some(match acc {
                                None => diff,
                                Some(prev) => self.emit_inst(
                                    Opcode::Or,
                                    load_ty,
                                    &[prev.raw(), diff.raw()],
                                    0,
                                    InstFlags::NONE,
                                ),
                            });
                        }
                        let total = acc.expect("non-empty raw_eq offsets");
                        let zero = self.hoist_const_zero(load_ty);
                        self.emit_inst(
                            Opcode::ICmp,
                            TypeId::I1,
                            &[total.raw(), zero.raw()],
                            ICmpPred::Eq as u16,
                            InstFlags::NONE,
                        )
                    };
                    OperandValue::Immediate(self.ssa(eq, TypeId::I1))
                } else {
                    let a = self.ensure_scalar(args[0].immediate(), TypeId::PTR);
                    let b = self.ensure_scalar(args[1].immediate(), TypeId::PTR);
                    let ptr_int = self.cx().ptr_sized_ir_int();
                    let len = self.hoist_const_int(ptr_int, size);
                    let cmp = emit_libm_call(
                        self,
                        "memcmp",
                        &[TypeId::PTR, TypeId::PTR, ptr_int],
                        TypeId::I32,
                        &[a, b, len],
                    );
                    let zero = self.const_i32(0);
                    let eq = self.icmp(IntPredicate::IntEQ, cmp, zero);
                    OperandValue::Immediate(eq)
                }
            }
            "ptr_guaranteed_cmp" => {
                let a = args[0].immediate();
                let b = args[1].immediate();
                let eq = self.icmp(IntPredicate::IntEQ, a, b);
                let eq_u8 = self.zext(eq, self.type_i8());
                OperandValue::Immediate(eq_u8)
            }
            "ptr_mask" => {
                let ptr = self.ensure_scalar(args[0].immediate(), TypeId::PTR);
                let ptr_int = self.cx().ptr_sized_ir_int();
                let mask = self.ensure_scalar(args[1].immediate(), ptr_int);
                let addr = self.emit_inst(Opcode::PtrToInt, ptr_int, &[ptr.raw()], 0, InstFlags::NONE);
                let masked = self.emit_inst(
                    Opcode::And,
                    ptr_int,
                    &[addr.raw(), mask.raw()],
                    0,
                    InstFlags::NONE,
                );
                let res = self.emit_inst(Opcode::IntToPtr, TypeId::PTR, &[masked.raw()], 0, InstFlags::NONE);
                OperandValue::Immediate(self.ssa(res, TypeId::PTR))
            }

            // ---- Catch unwind (`core::intrinsics::catch_unwind`) ----
            "catch_unwind" if self.tcx().sess.panic_strategy() == rustc_target::spec::PanicStrategy::Abort => {
                let callback = self.ensure_scalar(args[0].immediate(), TypeId::PTR);
                let data = self.ensure_scalar(args[1].immediate(), TypeId::PTR);
                let signature = Signature::new(vec![TypeId::PTR], Vec::new(), CallingConv::Rust);
                self.emit_indirect_ir_call(callback, signature, &[data]);
                OperandValue::Immediate(self.const_i32(0))
            }
            "catch_unwind" => {
                let try_fn = self.ensure_scalar(args[0].immediate(), TypeId::PTR);
                let data = self.ensure_scalar(args[1].immediate(), TypeId::PTR);
                let catch_fn = self.ensure_scalar(args[2].immediate(), TypeId::PTR);

                let pers_fn = self.cx().eh_personality();
                self.set_personality_fn(pers_fn);

                if self.cx().target.uses_msvc_seh() {
                    crate::win_seh::codegen_msvc_catch_unwind(self, try_fn, data, catch_fn)
                } else {
                    let try_sig = Signature::new(vec![TypeId::PTR], Vec::new(), CallingConv::Rust);
                    let catch_sig = Signature::new(
                        vec![TypeId::PTR, TypeId::PTR],
                        Vec::new(),
                        CallingConv::Rust,
                    );
                    let res_slot = self.alloca(Size::from_bytes(4), crate::rustc_compat::ALIGN_4);
                    let normal_bb = self.append_sibling_block("catch_unwind_ok");
                    let catch_bb = self.append_sibling_block("catch_unwind_lpad");
                    let merge_bb = self.append_sibling_block("catch_unwind_merge");

                    let invoke_aux = {
                        let mut st = self.cx().state.borrow_mut();
                        let f = st.module.defined_func_mut(self.func).expect("defined func");
                        let idx = f.aux_calls.len() as u16;
                        f.aux_calls.push(CallData {
                            target: CallTarget::Indirect(try_sig),
                            fixed_arg_count: None,
                            funclet: None,
                        });
                        idx
                    };
                    self.emit_void(
                        Opcode::Invoke,
                        InstFlags::NONE,
                        &[
                            normal_bb.block.raw(),
                            catch_bb.block.raw(),
                            try_fn.raw(),
                            data.raw(),
                        ],
                        invoke_aux,
                    );

                    // Normal return path -> result = 0.
                    self.switch_to_block(normal_bb);
                    let zero = self.const_i32(0);
                    self.store(zero, res_slot, crate::rustc_compat::ALIGN_4);
                    self.br(merge_bb);

                    // Unwind path -> landingpad catch-all, invoke catch_fn(data, exn_ptr), result = 1.
                    self.switch_to_block(catch_bb);
                    let lp_ty = TypeId::pair(TypeId::PTR, TypeId::I32).expect("landingpad pair");
                    let eh_aux = {
                        let mut st = self.cx().state.borrow_mut();
                        let f = st.module.defined_func_mut(self.func).expect("defined func");
                        let idx = f.aux_eh.len() as u16;
                        f.aux_eh.push(EhAux::LandingPad {
                            personality: pers_fn,
                            is_cleanup: false,
                            clauses: vec![EhClause::CatchAll],
                        });
                        idx
                    };
                    let lp =
                        self.emit_inst(Opcode::LandingPad, lp_ty, &[], eh_aux, InstFlags::NONE);
                    let exn_ptr = self.emit_inst(
                        Opcode::ExtractResult,
                        TypeId::PTR,
                        &[lp.raw()],
                        0,
                        InstFlags::NONE,
                    );
                    self.emit_indirect_ir_call(catch_fn, catch_sig, &[data, exn_ptr]);
                    let one = self.const_i32(1);
                    self.store(one, res_slot, crate::rustc_compat::ALIGN_4);
                    self.br(merge_bb);

                    self.switch_to_block(merge_bb);
                    let res = self.load(WzType::Ir(TypeId::I32), res_slot, crate::rustc_compat::ALIGN_4);
                    OperandValue::Immediate(res)
                }
            }

            // ---- AArch64 SVE scalable vector tuples (`core::intrinsics::simd::scalable`) ----
            "sve_tuple_create2"
            | "sve_tuple_create3"
            | "sve_tuple_create4"
            | "sve_tuple_get"
            | "sve_tuple_set" => {
                let const_idx = fn_args
                    .get(2)
                    .and_then(|arg| arg.as_const())
                    .and_then(crate::rustc_compat::const_try_to_leaf)
                    .map(|leaf| leaf.to_i32());
                let ret_ty = self.cx().immediate_backend_type(result_layout);
                if let Some(v) = crate::vendor_intrinsics::sve::try_lower_sve_tuple_intrinsic(
                    self,
                    name.as_str(),
                    args,
                    const_idx,
                    ret_ty,
                ) {
                    OperandValue::Immediate(v)
                } else {
                    return fallback_or_fail(self, instance, span);
                }
            }

            // ---- Default: invoke MIR fallback body if Rust provides one ----
            _ => {
                return fallback_or_fail(self, instance, span);
            }
        };

        normalize_intrinsic_result(self, IntrinsicResult::Operand(op_val), result_layout)
    }

    fn codegen_llvm_intrinsic_call(
        &mut self,
        instance: Instance<'tcx>,
        args: &[OperandRef<'tcx, WzValue>],
        _is_cleanup: bool,
    ) -> WzValue {
        let tcx = self.tcx();
        let sym_name = tcx
            .codegen_fn_attrs(instance.def_id())
            .symbol_name
            .map(|s| s.as_str().to_string())
            .unwrap_or_else(|| tcx.item_name(instance.def_id()).as_str().to_string());
        let fn_sig = tcx.instantiate_and_normalize_erasing_regions(
            instance.args,
            self.cx().typing_env(),
            tcx.fn_sig(instance.def_id()),
        );
        let ret_ty_rust = tcx.instantiate_bound_regions_with_erased(fn_sig.output());
        let ret_layout = self.layout_of(ret_ty_rust);
        let ret_wz = self.cx().immediate_backend_type(ret_layout);

        if let Some(rest) = sym_name.strip_prefix("llvm.")
            && let Some((prefix, _)) = rest.split_once('.')
        {
            let target_arch = tcx.sess.target.arch.desc();
            let arch_mismatch = match prefix {
                "aarch64" => target_arch != "aarch64",
                "arm" => target_arch != "arm",
                "x86" => !matches!(target_arch, "x86" | "x86_64"),
                "s390" => target_arch != "s390x",
                "wasm" => !matches!(target_arch, "wasm32" | "wasm64"),
                "ppc" => !matches!(target_arch, "powerpc" | "powerpc64"),
                "mips" => !target_arch.starts_with("mips"),
                "riscv" => !matches!(target_arch, "riscv32" | "riscv64"),
                "loongarch" => !matches!(target_arch, "loongarch32" | "loongarch64"),
                "sparc" => !matches!(target_arch, "sparc" | "sparc64"),
                "hexagon" => target_arch != "hexagon",
                "nvvm" => !matches!(target_arch, "nvptx" | "nvptx64"),
                "amdgcn" => target_arch != "amdgpu",
                "bpf" => target_arch != "bpf",
                "avr" => target_arch != "avr",
                "ve" => target_arch != "ve",
                _ => false,
            };
            if arch_mismatch {
                tcx.dcx().span_err(
                    tcx.def_span(instance.def_id()),
                    format!(
                        "intrinsic `{sym_name}` cannot be used with target arch `{target_arch}`"
                    ),
                );
                return self.const_undef(ret_wz);
            }
        }

        if let Some(v) = try_lower_vendor_simd_intrinsic(self, &sym_name, args, ret_wz) {
            return v;
        }
        if crate::llvm_intrinsics::matches_llvm_name(&sym_name, "llvm.expect")
            && let Some(first) = args.first()
            && let OperandValue::Immediate(imm) = first.val
        {
            return imm;
        }

        let mut ir_args = Vec::with_capacity(args.len());
        let mut all_args_lowered = true;
        for a in args {
            match a.val {
                OperandValue::ZeroSized => {}
                OperandValue::Immediate(imm) => {
                    if let WzType::Ir(ir_ty) = self.cx().immediate_backend_type(a.layout)
                        && !ir_ty.is_void()
                    {
                        ir_args.push(self.ensure_scalar(imm, ir_ty));
                    } else {
                        all_args_lowered = false;
                        break;
                    }
                }
                OperandValue::Ref(pv) => {
                    if let WzType::Ir(ir_ty) = self.cx().immediate_backend_type(a.layout)
                        && !ir_ty.is_void()
                    {
                        let loaded = self.load(WzType::Ir(ir_ty), pv.llval, pv.align);
                        ir_args.push(self.ensure_scalar(loaded, ir_ty));
                    } else {
                        all_args_lowered = false;
                        break;
                    }
                }
                OperandValue::Pair(_, _) => {
                    all_args_lowered = false;
                    break;
                }
            }
        }
        let ret_ir = match ret_wz {
            WzType::Ir(t) if !t.is_void() => Some(t),
            _ => None,
        };
        if all_args_lowered
            && let Some(res) = crate::llvm_intrinsics::try_lower_common_llvm_intrinsic(
                self, &sym_name, &ir_args, ret_ir,
            )
        {
            return match res {
                crate::llvm_intrinsics::CommonLlvmResult::Value(v) => v,
                crate::llvm_intrinsics::CommonLlvmResult::Diverged => WzValue::Zst,
            };
        }

        crate::llvm_intrinsics::fail_unsupported_llvm_intrinsic(self, &sym_name)
    }

    #[cfg(wz_rustc_1_101_plus)]
    fn abort_immediate(&mut self) {
        self.emit_void_inst(Opcode::Trap, &[], TrapCode::Abort as u16, InstFlags::NONE);
    }

    #[cfg(not(wz_rustc_1_101_plus))]
    fn abort(&mut self) {
        self.emit_void_inst(Opcode::Trap, &[], TrapCode::Abort as u16, InstFlags::NONE);
    }

    fn assume(&mut self, val: WzValue) {
        let is_const_false = match val {
            WzValue::Const(cid) => {
                let st = self.cx.state.borrow();
                st.consts.get(cid.0 as usize).is_some_and(is_const_false_def)
            }
            WzValue::Ssa { func, val, .. } if func == self.func => {
                let st = self.cx.state.borrow();
                st.module
                    .defined_func(self.func)
                    .is_some_and(|f| is_const_false_ssa(f, val))
            }
            _ => false,
        };
        if is_const_false {
            let already_terminated = {
                let st = self.cx.state.borrow();
                st.module.defined_func(self.func).is_some_and(|f| {
                    let last = f.blocks[self.block.index()].last_inst;
                    last.is_valid() && f.insts[last.index()].op.is_terminator()
                })
            };
            if !already_terminated {
                self.emit_void(Opcode::Unreachable, InstFlags::NONE, &[], 0);
            }
            // Isolate trailing dead statements (such as release-mode `precondition_check`
            // calls and the block terminator) in a fresh zero-predecessor block so
            // `prune_dead_blocks_and_eh_pads` / `CfgSimplify` deletes them completely.
            let dead = self.cx.state.borrow_mut().append_block(self.func);
            self.block = dead;
            return;
        }

        // Dynamic `assume(cond)` under optimization: emit `Branch(cond, cont_bb, unreach_bb)`
        // so `CfgSimplifyPass` harvests path-sensitive ranges / `NON_NULL` / dominated bounds
        // facts before pruning `unreach_bb` cleanly (zero extra branches in final code).
        if let WzValue::Ssa { func, val: cond_v, .. } = val
            && func == self.func
        {
            let should_emit = {
                let st = self.cx.state.borrow();
                st.module.defined_func(self.func).is_some_and(|f| {
                    if f.meta.opt_level == wz_target::OptLevel::None {
                        return false;
                    }
                    let last = f.blocks[self.block.index()].last_inst;
                    if last.is_valid() && f.insts[last.index()].op.is_terminator() {
                        return false;
                    }
                    if f.value_type(cond_v) != Some(TypeId::I1) {
                        return false;
                    }
                    if let Some(meta) = f.value_meta(cond_v)
                        && !meta.flags.contains(ValueFlags::IS_PARAM)
                        && let Some(inst) = f.insts.get(meta.def as usize)
                        && matches!(
                            inst.op,
                            Opcode::ConstInt
                                | Opcode::ConstZero
                                | Opcode::ConstUndef
                                | Opcode::ConstPoison
                        )
                    {
                        return false;
                    }
                    true
                })
            };
            if should_emit {
                let (cont_bb, unreach_bb) = {
                    let mut st = self.cx.state.borrow_mut();
                    let cont = st.append_block(self.func);
                    let unreach = st.append_block(self.func);
                    if let Some(f) = st.module.defined_func_mut(self.func) {
                        f.blocks[unreach.index()].cold = true;
                    }
                    (cont, unreach)
                };
                self.emit_void(
                    Opcode::Branch,
                    InstFlags::NONE,
                    &[cond_v.raw(), cont_bb.raw(), unreach_bb.raw()],
                    0,
                );
                self.block = unreach_bb;
                self.emit_void(Opcode::Unreachable, InstFlags::NONE, &[], 0);
                self.block = cont_bb;
            }
        }
    }

    fn expect(&mut self, cond: WzValue, expected: bool) -> WzValue {
        if let WzValue::Ssa { func, val, .. } = cond
            && func == self.func
        {
            let mut st = self.cx.state.borrow_mut();
            let is_const = st
                .module
                .defined_func(self.func)
                .and_then(|f| {
                    let meta = f.value_meta(val)?;
                    if meta.flags.contains(ValueFlags::IS_PARAM) {
                        return Some(false);
                    }
                    f.insts.get(meta.def as usize).map(|i| {
                        matches!(
                            i.op,
                            Opcode::ConstInt
                                | Opcode::ConstZero
                                | Opcode::ConstUndef
                                | Opcode::ConstPoison
                        )
                    })
                })
                .unwrap_or(true);
            if !is_const
                && let Some(fb) = st.func_build.get_mut(&self.func)
            {
                fb.branch_hints.insert(val, expected);
            }
        }
        cond
    }

    #[cfg(wz_rustc_1_101_plus)]
    fn ctpop(&mut self, val: WzValue) -> WzValue {
        self.ctpop_value(val)
    }

    fn type_checked_load(
        &mut self,
        llvtable: WzValue,
        vtable_byte_offset: u64,
        _typeid: &[u8],
    ) -> WzValue {
        let ptr_align = crate::rustc_compat::layout_align(self.tcx().data_layout.pointer_align());
        let slot = self.ptradd(llvtable, self.const_usize(vtable_byte_offset));
        self.load(self.type_ptr(), slot, ptr_align)
    }

    /// Initializes `val` (`va_list` storage pointer) via `Opcode::VaStart`.
    fn va_start(&mut self, val: WzValue) {
        let ptr = self.ensure_scalar(val, TypeId::PTR);
        self.emit_void(Opcode::VaStart, InstFlags::NONE, &[ptr.raw()], 0);
    }

    fn retag_mem(&mut self, _place: WzValue, _info: &RetagInfo<WzValue>) {}

    fn retag_reg(&mut self, ptr: WzValue, _info: &RetagInfo<WzValue>) -> WzValue {
        ptr
    }
}

impl<'a, 'tcx> WzBuilder<'a, 'tcx> {
    pub(crate) fn ctpop_value(&mut self, val: WzValue) -> WzValue {
        let ir_ty = self.scalar_ir_ty_of(val);
        let v = self.ensure_scalar(val, ir_ty);
        let r = self.emit_inst(Opcode::Popcnt, ir_ty, &[v.raw()], 0, InstFlags::NONE);
        let r_u32 = self.coerce_int_width(r, ir_ty, TypeId::I32, false);
        self.ssa(r_u32, TypeId::I32)
    }
}

pub(crate) fn fp_bitcast_int_ty(fty: TypeId) -> Option<TypeId> {
    match fty {
        TypeId::F16 => Some(TypeId::I16),
        TypeId::F32 => Some(TypeId::I32),
        TypeId::F64 => Some(TypeId::I64),
        TypeId::F128 => Some(TypeId::I128),
        _ => None,
    }
}

pub(crate) fn emit_fp_unary_math<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    fty: TypeId,
    a: ValueId,
    op: Opcode,
    f128_libm: &str,
) -> WzValue {
    match fty {
        TypeId::F16 => {
            let a32 = bx.emit_inst(Opcode::FPExt, TypeId::F32, &[a.raw()], 0, InstFlags::NONE);
            let r32 = bx.emit_inst(op, TypeId::F32, &[a32.raw()], 0, InstFlags::NONE);
            let r16 = bx.emit_inst(Opcode::FPTrunc, TypeId::F16, &[r32.raw()], 0, InstFlags::NONE);
            bx.ssa(r16, TypeId::F16)
        }
        TypeId::F128 if bx.cx().target.has_reliable_f128_math() => {
            emit_libm_call(bx, f128_libm, &[TypeId::F128], TypeId::F128, &[a])
        }
        _ => {
            let v = bx.emit_inst(op, fty, &[a.raw()], 0, InstFlags::NONE);
            bx.ssa(v, fty)
        }
    }
}

pub(crate) fn emit_fp_bin_math<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    fty: TypeId,
    a: ValueId,
    b: ValueId,
    op: Opcode,
) -> WzValue {
    if fty == TypeId::F16 {
        let a32 = bx.emit_inst(Opcode::FPExt, TypeId::F32, &[a.raw()], 0, InstFlags::NONE);
        let b32 = bx.emit_inst(Opcode::FPExt, TypeId::F32, &[b.raw()], 0, InstFlags::NONE);
        let r32 = bx.emit_inst(op, TypeId::F32, &[a32.raw(), b32.raw()], 0, InstFlags::NONE);
        let r16 = bx.emit_inst(Opcode::FPTrunc, TypeId::F16, &[r32.raw()], 0, InstFlags::NONE);
        bx.ssa(r16, TypeId::F16)
    } else {
        let v = bx.emit_inst(op, fty, &[a.raw(), b.raw()], 0, InstFlags::NONE);
        bx.ssa(v, fty)
    }
}

pub(crate) fn emit_fp_fma_math<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    fty: TypeId,
    a: ValueId,
    b: ValueId,
    c: ValueId,
) -> WzValue {
    match fty {
        TypeId::F16 => {
            let a64 = bx.emit_inst(Opcode::FPExt, TypeId::F64, &[a.raw()], 0, InstFlags::NONE);
            let b64 = bx.emit_inst(Opcode::FPExt, TypeId::F64, &[b.raw()], 0, InstFlags::NONE);
            let c64 = bx.emit_inst(Opcode::FPExt, TypeId::F64, &[c.raw()], 0, InstFlags::NONE);
            let r64 = bx.emit_inst(
                Opcode::Fma,
                TypeId::F64,
                &[a64.raw(), b64.raw(), c64.raw()],
                0,
                InstFlags::NONE,
            );
            let r16 = bx.emit_inst(Opcode::FPTrunc, TypeId::F16, &[r64.raw()], 0, InstFlags::NONE);
            bx.ssa(r16, TypeId::F16)
        }
        TypeId::F128 if bx.cx().target.has_reliable_f128_math() => emit_libm_call(
            bx,
            "fmaf128",
            &[TypeId::F128, TypeId::F128, TypeId::F128],
            TypeId::F128,
            &[a, b, c],
        ),
        _ => {
            let v = bx.emit_inst(Opcode::Fma, fty, &[a.raw(), b.raw(), c.raw()], 0, InstFlags::NONE);
            bx.ssa(v, fty)
        }
    }
}

pub(crate) fn emit_fp_libm_unary<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    fty: TypeId,
    a: ValueId,
    sym_f32: &str,
    sym_f64: &str,
    sym_f128: &str,
) -> Option<WzValue> {
    match fty {
        TypeId::F16 => {
            let a32 = bx.emit_inst(Opcode::FPExt, TypeId::F32, &[a.raw()], 0, InstFlags::NONE);
            let r32_w = emit_libm_call(bx, sym_f32, &[TypeId::F32], TypeId::F32, &[a32]);
            let r32 = bx.ensure_scalar(r32_w, TypeId::F32);
            let r16 = bx.emit_inst(Opcode::FPTrunc, TypeId::F16, &[r32.raw()], 0, InstFlags::NONE);
            Some(bx.ssa(r16, TypeId::F16))
        }
        TypeId::F32 => Some(emit_libm_call(bx, sym_f32, &[TypeId::F32], TypeId::F32, &[a])),
        TypeId::F64 => Some(emit_libm_call(bx, sym_f64, &[TypeId::F64], TypeId::F64, &[a])),
        TypeId::F128 if bx.cx().target.has_reliable_f128_math() => {
            Some(emit_libm_call(bx, sym_f128, &[TypeId::F128], TypeId::F128, &[a]))
        }
        _ => None,
    }
}

pub(crate) fn emit_fp_pow<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    fty: TypeId,
    a: ValueId,
    b: ValueId,
) -> Option<WzValue> {
    match fty {
        TypeId::F16 => {
            let a32 = bx.emit_inst(Opcode::FPExt, TypeId::F32, &[a.raw()], 0, InstFlags::NONE);
            let b32 = bx.emit_inst(Opcode::FPExt, TypeId::F32, &[b.raw()], 0, InstFlags::NONE);
            let r32_w = emit_libm_call(bx, "powf", &[TypeId::F32, TypeId::F32], TypeId::F32, &[a32, b32]);
            let r32 = bx.ensure_scalar(r32_w, TypeId::F32);
            let r16 = bx.emit_inst(Opcode::FPTrunc, TypeId::F16, &[r32.raw()], 0, InstFlags::NONE);
            Some(bx.ssa(r16, TypeId::F16))
        }
        TypeId::F32 => Some(emit_libm_call(bx, "powf", &[TypeId::F32, TypeId::F32], TypeId::F32, &[a, b])),
        TypeId::F64 => Some(emit_libm_call(bx, "pow", &[TypeId::F64, TypeId::F64], TypeId::F64, &[a, b])),
        TypeId::F128 if bx.cx().target.has_reliable_f128_math() => {
            Some(emit_libm_call(bx, "powf128", &[TypeId::F128, TypeId::F128], TypeId::F128, &[a, b]))
        }
        _ => None,
    }
}

pub(crate) fn emit_fp_powi<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    fty: TypeId,
    a: ValueId,
    exp: ValueId,
) -> Option<WzValue> {
    match fty {
        TypeId::F16 => {
            let a32 = bx.emit_inst(Opcode::FPExt, TypeId::F32, &[a.raw()], 0, InstFlags::NONE);
            let r32_w = emit_libm_call(bx, "__powisf2", &[TypeId::F32, TypeId::I32], TypeId::F32, &[a32, exp]);
            let r32 = bx.ensure_scalar(r32_w, TypeId::F32);
            let r16 = bx.emit_inst(Opcode::FPTrunc, TypeId::F16, &[r32.raw()], 0, InstFlags::NONE);
            Some(bx.ssa(r16, TypeId::F16))
        }
        TypeId::F32 => Some(emit_libm_call(bx, "__powisf2", &[TypeId::F32, TypeId::I32], TypeId::F32, &[a, exp])),
        TypeId::F64 => Some(emit_libm_call(bx, "__powidf2", &[TypeId::F64, TypeId::I32], TypeId::F64, &[a, exp])),
        TypeId::F128 => Some(emit_libm_call(bx, "__powitf2", &[TypeId::F128, TypeId::I32], TypeId::F128, &[a, exp])),
        _ => None,
    }
}

/// Emits IEEE-754-2019 `minimum` / `maximum` (NaN-propagating, `-0.0 < +0.0`).
pub(crate) fn emit_ieee_min_max<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    a: ValueId,
    b: ValueId,
    fty: TypeId,
    ity: TypeId,
    is_max: bool,
) -> ValueId {
    let a_i = bx.emit_inst(Opcode::Bitcast, ity, &[a.raw()], 0, InstFlags::NONE);
    let b_i = bx.emit_inst(Opcode::Bitcast, ity, &[b.raw()], 0, InstFlags::NONE);
    // When `a == b`, only `-0.0` vs `+0.0` differs: `minimum(-0.0, +0.0) = -0.0` (OR sign bit),
    // `maximum(-0.0, +0.0) = +0.0` (AND sign bit).
    let eq_bits = bx.emit_inst(
        if is_max { Opcode::And } else { Opcode::Or },
        ity,
        &[a_i.raw(), b_i.raw()],
        0,
        InstFlags::NONE,
    );
    let eq_fp = bx.emit_inst(Opcode::Bitcast, fty, &[eq_bits.raw()], 0, InstFlags::NONE);
    let cmp_pred = if is_max {
        wz_ir::FCmpPred::Ogt
    } else {
        wz_ir::FCmpPred::Olt
    };
    let is_nan = bx.emit_inst(
        Opcode::FCmp,
        TypeId::I1,
        &[a.raw(), b.raw()],
        wz_ir::FCmpPred::Uno as u16,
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
    bx.emit_inst(
        Opcode::Select,
        fty,
        &[is_nan.raw(), nan_val.raw(), pick_ord.raw()],
        0,
        InstFlags::NONE,
    )
}

/// Returns a well-typed dummy `OperandValue` matching `result_layout`'s
/// `BackendRepr` so error-recovery paths never violate `rustc_codegen_ssa`'s
/// operand invariant.
pub(crate) fn dummy_operand_for_layout<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    result_layout: TyAndLayout<'tcx>,
) -> OperandValue<WzValue> {
    if result_layout.is_zst() {
        return OperandValue::ZeroSized;
    }
    match result_layout.backend_repr {
        BackendRepr::Scalar(_)
        | BackendRepr::SimdVector { .. }
        | BackendRepr::SimdScalableVector { .. } => {
            let ty = bx.cx().immediate_backend_type(result_layout);
            OperandValue::Immediate(bx.cx().const_undef(ty))
        }
        BackendRepr::ScalarPair { .. } => {
            let a_ty = bx
                .cx()
                .scalar_pair_element_backend_type(result_layout, 0, true);
            let b_ty = bx
                .cx()
                .scalar_pair_element_backend_type(result_layout, 1, true);
            OperandValue::Pair(bx.cx().const_undef(a_ty), bx.cx().const_undef(b_ty))
        }
        BackendRepr::Memory { .. } => {
            let al = crate::rustc_compat::layout_align(result_layout.align);
            OperandValue::Ref(PlaceValue::alloca(bx, result_layout.size, al))
        }
    }
}

/// Guarantees every `IntrinsicResult::Operand` returned to `rustc_codegen_ssa`
/// strictly satisfies `OperandValue::is_expected_variant_for_type(result_layout)`.
fn normalize_intrinsic_result<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    res: IntrinsicResult<'tcx, WzValue>,
    result_layout: TyAndLayout<'tcx>,
) -> IntrinsicResult<'tcx, WzValue> {
    let IntrinsicResult::Operand(val) = res else {
        return res;
    };
    let normalized = match (val, result_layout.backend_repr) {
        (OperandValue::ZeroSized, BackendRepr::Memory { .. }) if result_layout.is_zst() => val,
        (OperandValue::Ref(_), BackendRepr::Memory { .. }) if !result_layout.is_zst() => val,
        (
            OperandValue::Immediate(_),
            BackendRepr::Scalar(..)
            | BackendRepr::SimdVector { .. }
            | BackendRepr::SimdScalableVector { .. },
        ) => val,
        (OperandValue::Pair(_, _), BackendRepr::ScalarPair { .. }) => val,
        (_, _) if result_layout.is_zst() => OperandValue::ZeroSized,
        (OperandValue::Ref(pv), _) => {
            debug_assert!(
                false,
                "wz-mir: intrinsic returned OperandValue::Ref for non-Memory layout {:?}",
                result_layout
            );
            bx.load_operand(pv.with_type(result_layout)).val
        }
        (OperandValue::Immediate(v), _) => {
            debug_assert!(
                false,
                "wz-mir: intrinsic returned OperandValue::Immediate for layout {:?}",
                result_layout
            );
            let al = crate::rustc_compat::layout_align(result_layout.align);
            let slot = PlaceValue::alloca(bx, result_layout.size, al);
            let mem_v = bx.from_immediate(v);
            bx.store(mem_v, slot.llval, al);
            bx.load_operand(slot.with_type(result_layout)).val
        }
        (OperandValue::Pair(a, b), _) => {
            debug_assert!(
                false,
                "wz-mir: intrinsic returned OperandValue::Pair for layout {:?}",
                result_layout
            );
            let al = crate::rustc_compat::layout_align(result_layout.align);
            let slot = PlaceValue::alloca(bx, result_layout.size, al);
            let a_mem = bx.from_immediate(a);
            let b_mem = bx.from_immediate(b);
            let (a_sz, _) = bx.cx().state.borrow().type_size_align(bx.cx().val_ty(a_mem));
            let (_, b_al) = bx.cx().state.borrow().type_size_align(bx.cx().val_ty(b_mem));
            let b_al_u64 = u64::from(b_al).max(1);
            let b_off = a_sz.div_ceil(b_al_u64) * b_al_u64;
            bx.store(a_mem, slot.llval, al);
            if b_off < result_layout.size.bytes() {
                let b_ptr = bx.inbounds_ptradd(slot.llval, bx.const_usize(b_off));
                let b_align = al.restrict_for_offset(Size::from_bytes(b_off));
                bx.store(b_mem, b_ptr, b_align);
            }
            bx.load_operand(slot.with_type(result_layout)).val
        }
        (OperandValue::ZeroSized, _) => {
            debug_assert!(
                false,
                "wz-mir: intrinsic returned OperandValue::ZeroSized for non-ZST layout {:?}",
                result_layout
            );
            dummy_operand_for_layout(bx, result_layout)
        }
    };
    IntrinsicResult::Operand(normalized)
}

/// Uses the intrinsic's MIR fallback body when Rust provides one; otherwise fails
/// closed with a hard error (never substitutes `undef` for an unimplemented
/// intrinsic, spec 04 §1.3.3).
fn fallback_or_fail<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    instance: Instance<'tcx>,
    span: Span,
) -> IntrinsicResult<'tcx, WzValue> {
    let tcx = bx.tcx();
    if let Some(def) = tcx.intrinsic(instance.def_id())
        && !def.must_be_overridden
    {
        return IntrinsicResult::Fallback(Instance::new_raw(instance.def_id(), instance.args));
    }
    tcx.dcx().span_fatal(
        span,
        format!(
            "wz-mir: intrinsic `{}` is not supported by the whizzler_v2 backend for `{}`",
            tcx.item_name(instance.def_id()),
            instance
        ),
    )
}

fn is_const_false_def(def: &ConstDef) -> bool {
    matches!(def, ConstDef::Int { bits: 0, .. } | ConstDef::Zero(_))
}

fn is_const_false_ssa(f: &wz_ir::Function, val: ValueId) -> bool {
    let Some(meta) = f.value_meta(val) else {
        return false;
    };
    if meta.flags.contains(ValueFlags::IS_PARAM) {
        return false;
    }
    let Some(inst) = f.insts.get(meta.def as usize) else {
        return false;
    };
    match inst.op {
        Opcode::ConstZero => true,
        Opcode::ConstInt => matches!(
            f.aux_consts.get(inst.ops_start as usize),
            Some(wz_ir::ConstData::Int(0))
        ),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::{is_const_false_def, is_const_false_ssa};
    use crate::repr::{ConstDef, WzType};
    use wz_ir::{CallingConv, InstFlags, ModuleBuilder, Opcode, TypeId};
    use wz_target::TargetSpec;

    #[test]
    fn assume_const_false_detection_handles_consts_and_ssa() {
        assert!(is_const_false_def(&ConstDef::Int {
            ty: TypeId::I1,
            bits: 0,
        }));
        assert!(is_const_false_def(&ConstDef::Zero(WzType::Ir(TypeId::I1))));
        assert!(!is_const_false_def(&ConstDef::Int {
            ty: TypeId::I1,
            bits: 1,
        }));

        let target = TargetSpec::parse("aarch64-apple-darwin").expect("parse target");
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function(
            "assume_check",
            vec![TypeId::I1],
            vec![],
            CallingConv::Rust,
        );
        let (param_v, c_zero, c_int0, c_int1, non_const);
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            param_v = fb.param(0);
            c_zero = fb.const_zero(TypeId::I1);
            c_int0 = fb.const_int(TypeId::I1, 0);
            c_int1 = fb.const_int(TypeId::I1, 1);
            non_const = fb.binop(Opcode::Xor, InstFlags::NONE, param_v, c_int1);
            fb.ret(&[]);
            fb.finish();
        }
        let m = mb.finish();
        let f = m.defined_func(fid).expect("defined func");
        assert!(is_const_false_ssa(f, c_zero));
        assert!(is_const_false_ssa(f, c_int0));
        assert!(!is_const_false_ssa(f, c_int1));
        assert!(!is_const_false_ssa(f, param_v));
        assert!(!is_const_false_ssa(f, non_const));
    }
}

