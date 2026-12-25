//! Rust compiler intrinsic lowering (`IntrinsicCallBuilderMethods`) directly to
//! `wz-ir` operations, `simd.rs` vector ops, libm extern calls, or MIR fallback bodies.

use rustc_abi::{Align, BackendRepr, Size};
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
    CallData, CallTarget, CallingConv, DataReloc, DataRelocKind, DataSection, EhAux, EhClause,
    GlobalRef, ICmpPred, InstFlags, Linkage, Opcode, Signature, TrapCode, TypeId, ValueFlags,
    ValueId,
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
    let (ity, sign_mask, mag_mask) = match fty {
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

fn emit_indirect_ir_call_in_funclet<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    callee_ptr: ValueId,
    sig: Signature,
    args: &[ValueId],
    funclet_tok: ValueId,
) {
    let aux = {
        let mut st = bx.cx().state.borrow_mut();
        let func = st.module.defined_func_mut(bx.func).expect("defined func");
        let idx = func.aux_calls.len() as u16;
        func.aux_calls.push(CallData {
            target: CallTarget::Indirect(sig.clone()),
            fixed_arg_count: if sig.variadic {
                Some(sig.params.len() as u16)
            } else {
                None
            },
            funclet: Some(funclet_tok),
        });
        idx
    };
    let mut words = Vec::with_capacity(1 + args.len());
    words.push(callee_ptr.raw());
    for &a in args {
        words.push(a.raw());
    }
    bx.emit_void(Opcode::IndirectCall, InstFlags::NONE, &words, aux);
}

/// Returns (or emits once per CGU) the MSVC C++ RTTI `TypeDescriptor` for `"rust_panic\0"`
/// referencing the external `??_7type_info@@6B@` vtable symbol.
fn get_or_create_msvc_rust_panic_type_desc<'a, 'tcx>(bx: &mut WzBuilder<'a, 'tcx>) -> WzValue {
    let mut st = bx.cx().state.borrow_mut();
    let vtable_did = if let Some(&existing) = st.data_by_name.get("??_7type_info@@6B@") {
        existing
    } else {
        let did = st.module.add_data_object(
            "??_7type_info@@6B@",
            8,
            DataSection::Rodata,
            Vec::new(),
        );
        {
            let obj = &mut st.module.data_objects[did.index()];
            obj.linkage = Linkage::External;
            obj.writable = false;
        }
        st.extern_data.insert(did);
        st.data_by_name.insert("??_7type_info@@6B@".to_owned(), did);
        did
    };

    let td_name = "__wz_rust_panic_type_info";
    let td_did = if let Some(&existing) = st.data_by_name.get(td_name) {
        existing
    } else {
        // MSVC `TypeDescriptor` layout:
        //   [0..8]   pVFTable = &??_7type_info@@6B@
        //   [8..16]  spare    = 0
        //   [16..27] name     = b"rust_panic\0"
        let mut bytes = vec![0u8; 27];
        bytes[16..27].copy_from_slice(b"rust_panic\0");
        let did = st.module.add_data_object(td_name, 8, DataSection::Data, bytes);
        {
            let obj = &mut st.module.data_objects[did.index()];
            obj.linkage = Linkage::Internal;
            obj.writable = true;
            obj.relocs.push(DataReloc {
                offset: 0,
                target: GlobalRef::Data(vtable_did),
                addend: 0,
                kind: DataRelocKind::AbsPtr,
            });
        }
        st.data_by_name.insert(td_name.to_owned(), did);
        did
    };

    st.intern_const(ConstDef::GlobalAddr {
        gref: GlobalRef::Data(td_did),
        offset: 0,
    })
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
            return res;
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
            // (`BuilderMethods::va_arg` takes a pointer to the `va_list` storage).
            "va_arg" => {
                let ty = self.cx().immediate_backend_type(result_layout);
                let v = self.va_arg(args[0].immediate(), ty);
                OperandValue::Immediate(v)
            }
            "likely" | "unlikely" => {
                let cond = args[0].immediate();
                let res = self.expect(cond, name.as_str() == "likely");
                OperandValue::Immediate(res)
            }
            "black_box" => {
                if result_layout.is_zst() {
                    OperandValue::ZeroSized
                } else {
                    match args[0].val {
                        OperandValue::Immediate(v) => {
                            let slot = self.alloca(result_layout.size, result_layout.align);
                            self.store(v, slot, result_layout.align);
                            let ty = self.cx().immediate_backend_type(result_layout);
                            let loaded = self.load(ty, slot, result_layout.align);
                            OperandValue::Immediate(loaded)
                        }
                        OperandValue::Pair(a, b) => OperandValue::Pair(a, b),
                        OperandValue::Ref(pv) => {
                            if let Some(dst) = result_place {
                                self.typed_place_copy(dst, pv, result_layout);
                                return IntrinsicResult::WroteIntoPlace;
                            }
                            OperandValue::Ref(pv)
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
                    return IntrinsicResult::Operand(OperandValue::Immediate(self.const_u32(0)));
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
                    return IntrinsicResult::Operand(OperandValue::Immediate(self.const_u32(0)));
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
                    return IntrinsicResult::Operand(OperandValue::Immediate(self.const_u32(0)));
                }
                let r = self.ctpop(args[0].immediate());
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
                    return IntrinsicResult::Operand(args[0].val);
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
                    return IntrinsicResult::Operand(args[0].val);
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
                    return IntrinsicResult::Operand(args[0].val);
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
                    BackendRepr::Scalar(_) | BackendRepr::SimdVector { .. }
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
                    let dst = result_place.unwrap_or_else(|| {
                        PlaceValue::alloca(self, result_layout.size, result_layout.align)
                    });
                    let a_ptr = match args[1].val {
                        OperandValue::Ref(pv) => pv.llval,
                        _ => {
                            let s =
                                PlaceValue::alloca(self, result_layout.size, result_layout.align);
                            args[1].val.store(self, s.with_type(result_layout));
                            s.llval
                        }
                    };
                    let b_ptr = match args[2].val {
                        OperandValue::Ref(pv) => pv.llval,
                        _ => {
                            let s =
                                PlaceValue::alloca(self, result_layout.size, result_layout.align);
                            args[2].val.store(self, s.with_type(result_layout));
                            s.llval
                        }
                    };
                    let chosen = self.select(cond, a_ptr, b_ptr);
                    self.memcpy(
                        dst.llval,
                        dst.align,
                        chosen,
                        result_layout.align,
                        self.const_usize(result_layout.size.bytes()),
                        rustc_codegen_ssa::MemFlags::empty(),
                        None,
                    );
                    if result_place.is_some() {
                        return IntrinsicResult::WroteIntoPlace;
                    }
                    OperandValue::Ref(dst)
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
                } else if matches!(
                    result_layout.backend_repr,
                    BackendRepr::Scalar(_) | BackendRepr::SimdVector { .. }
                ) {
                    let ty = self.cx().immediate_backend_type(result_layout);
                    let v = self.volatile_load(ty, src.val.llval, src.val.align);
                    OperandValue::Immediate(v)
                } else if let Some(dst) = result_place {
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
                    return IntrinsicResult::WroteIntoPlace;
                } else {
                    let tmp = PlaceValue::alloca(self, result_layout.size, result_layout.align);
                    let sz = self.const_usize(result_layout.size.bytes());
                    self.memcpy(
                        tmp.llval,
                        tmp.align,
                        src.val.llval,
                        src.val.align,
                        sz,
                        rustc_codegen_ssa::MemFlags::VOLATILE,
                        None,
                    );
                    OperandValue::Ref(tmp)
                }
            }
            "copy_nonoverlapping" => {
                let pointee_ty = fn_args.type_at(0);
                let layout = self.layout_of(pointee_ty);
                let sz = self.mul(self.const_usize(layout.size.bytes()), args[2].immediate());
                self.memcpy(
                    args[1].immediate(),
                    layout.align,
                    args[0].immediate(),
                    layout.align,
                    sz,
                    rustc_codegen_ssa::MemFlags::empty(),
                    None,
                );
                OperandValue::ZeroSized
            }

            // ---- Floating-point math (supports both generic 1.102 & legacy suffixed names) ----
            "sqrt" | "sqrtf32" | "sqrtf64" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let v = self.emit_inst(Opcode::FSqrt, fty, &[a.raw()], 0, InstFlags::NONE);
                OperandValue::Immediate(self.ssa(v, fty))
            }
            "fabs" | "fabsf32" | "fabsf64" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let v = self.emit_inst(Opcode::FAbs, fty, &[a.raw()], 0, InstFlags::NONE);
                OperandValue::Immediate(self.ssa(v, fty))
            }
            "minnum" | "minnumf32" | "minnumf64" | "minimum_number_nsz" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let b = self.ensure_scalar(args[1].immediate(), fty);
                let v = self.emit_inst(Opcode::FMin, fty, &[a.raw(), b.raw()], 0, InstFlags::NONE);
                OperandValue::Immediate(self.ssa(v, fty))
            }
            "maxnum" | "maxnumf32" | "maxnumf64" | "maximum_number_nsz" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let b = self.ensure_scalar(args[1].immediate(), fty);
                let v = self.emit_inst(Opcode::FMax, fty, &[a.raw(), b.raw()], 0, InstFlags::NONE);
                OperandValue::Immediate(self.ssa(v, fty))
            }
            "minimum" | "minimumf32" | "minimumf64" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                let Some(ity) = (match fty {
                    TypeId::F32 => Some(TypeId::I32),
                    TypeId::F64 => Some(TypeId::I64),
                    _ => None,
                }) else {
                    return fallback_or_fail(self, instance, span);
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let b = self.ensure_scalar(args[1].immediate(), fty);
                let v = emit_ieee_min_max(self, a, b, fty, ity, false);
                OperandValue::Immediate(self.ssa(v, fty))
            }
            "maximum" | "maximumf32" | "maximumf64" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                let Some(ity) = (match fty {
                    TypeId::F32 => Some(TypeId::I32),
                    TypeId::F64 => Some(TypeId::I64),
                    _ => None,
                }) else {
                    return fallback_or_fail(self, instance, span);
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let b = self.ensure_scalar(args[1].immediate(), fty);
                let v = emit_ieee_min_max(self, a, b, fty, ity, true);
                OperandValue::Immediate(self.ssa(v, fty))
            }
            "ceil" | "ceilf32" | "ceilf64" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let v = self.emit_inst(Opcode::FCeil, fty, &[a.raw()], 0, InstFlags::NONE);
                OperandValue::Immediate(self.ssa(v, fty))
            }
            "floor" | "floorf32" | "floorf64" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let v = self.emit_inst(Opcode::FFloor, fty, &[a.raw()], 0, InstFlags::NONE);
                OperandValue::Immediate(self.ssa(v, fty))
            }
            "trunc" | "truncf32" | "truncf64" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let v = self.emit_inst(Opcode::FTrunc, fty, &[a.raw()], 0, InstFlags::NONE);
                OperandValue::Immediate(self.ssa(v, fty))
            }
            "round" | "roundf32" | "roundf64" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let v = self.emit_inst(Opcode::FRound, fty, &[a.raw()], 0, InstFlags::NONE);
                OperandValue::Immediate(self.ssa(v, fty))
            }
            "round_ties_even" | "round_ties_even_f32" | "round_ties_even_f64" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                let c_sym = match fty {
                    TypeId::F32 => "rintf",
                    TypeId::F64 => "rint",
                    _ => return fallback_or_fail(self, instance, span),
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                OperandValue::Immediate(emit_libm_call(self, c_sym, &[fty], fty, &[a]))
            }
            "copysign" | "copysignf32" | "copysignf64" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let b = self.ensure_scalar(args[1].immediate(), fty);
                let r = emit_copysign(self, a, b, fty);
                OperandValue::Immediate(self.ssa(r, fty))
            }
            "fma" | "fmaf32" | "fmaf64" | "fmuladd" | "fmuladdf32" | "fmuladdf64" => {
                let WzType::Ir(fty) = self.cx().immediate_backend_type(result_layout) else {
                    return fallback_or_fail(self, instance, span);
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let b = self.ensure_scalar(args[1].immediate(), fty);
                let c = self.ensure_scalar(args[2].immediate(), fty);
                let v = self.emit_inst(
                    Opcode::Fma,
                    fty,
                    &[a.raw(), b.raw(), c.raw()],
                    0,
                    InstFlags::NONE,
                );
                OperandValue::Immediate(self.ssa(v, fty))
            }
            "sinf32" | "cosf32" | "expf32" | "exp2f32" | "logf32" | "log10f32" | "log2f32" => {
                let c_sym = match name.as_str() {
                    "sinf32" => "sinf",
                    "cosf32" => "cosf",
                    "expf32" => "expf",
                    "exp2f32" => "exp2f",
                    "logf32" => "logf",
                    "log10f32" => "log10f",
                    "log2f32" => "log2f",
                    _ => unreachable!(),
                };
                let a = self.ensure_scalar(args[0].immediate(), TypeId::F32);
                OperandValue::Immediate(emit_libm_call(
                    self,
                    c_sym,
                    &[TypeId::F32],
                    TypeId::F32,
                    &[a],
                ))
            }
            "sinf64" | "cosf64" | "expf64" | "exp2f64" | "logf64" | "log10f64" | "log2f64" => {
                let c_sym = match name.as_str() {
                    "sinf64" => "sin",
                    "cosf64" => "cos",
                    "expf64" => "exp",
                    "exp2f64" => "exp2",
                    "logf64" => "log",
                    "log10f64" => "log10",
                    "log2f64" => "log2",
                    _ => unreachable!(),
                };
                let a = self.ensure_scalar(args[0].immediate(), TypeId::F64);
                OperandValue::Immediate(emit_libm_call(
                    self,
                    c_sym,
                    &[TypeId::F64],
                    TypeId::F64,
                    &[a],
                ))
            }
            "powf32" | "powf64" => {
                let (c_sym, fty) = if name.as_str() == "powf32" {
                    ("powf", TypeId::F32)
                } else {
                    ("pow", TypeId::F64)
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let b = self.ensure_scalar(args[1].immediate(), fty);
                OperandValue::Immediate(emit_libm_call(self, c_sym, &[fty, fty], fty, &[a, b]))
            }
            "powif32" | "powif64" => {
                let (c_sym, fty) = if name.as_str() == "powif32" {
                    ("__powisf2", TypeId::F32)
                } else {
                    ("__powidf2", TypeId::F64)
                };
                let a = self.ensure_scalar(args[0].immediate(), fty);
                let b = self.ensure_scalar(args[1].immediate(), TypeId::I32);
                OperandValue::Immediate(emit_libm_call(
                    self,
                    c_sym,
                    &[fty, TypeId::I32],
                    fty,
                    &[a, b],
                ))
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
            "catch_unwind" => {
                let try_fn = self.ensure_scalar(args[0].immediate(), TypeId::PTR);
                let data = self.ensure_scalar(args[1].immediate(), TypeId::PTR);
                let catch_fn = self.ensure_scalar(args[2].immediate(), TypeId::PTR);

                let pers_fn = self.cx().eh_personality();
                self.set_personality_fn(pers_fn);

                let try_sig = Signature::new(vec![TypeId::PTR], Vec::new(), CallingConv::Rust);
                let catch_sig = Signature::new(
                    vec![TypeId::PTR, TypeId::PTR],
                    Vec::new(),
                    CallingConv::Rust,
                );

                if self.tcx().sess.target.is_like_msvc {
                    // Windows MSVC `__CxxFrameHandler3` SEH lowering:
                    //   try { try_fn(data); res = 0; }
                    //   catch (rust_panic& exn) { catch_fn(data, exn); res = 1; }
                    //   catch (...)             { catch_fn(data, null); res = 1; }
                    let type_desc_ptr = get_or_create_msvc_rust_panic_type_desc(self);
                    let exn_slot = self.alloca(Size::from_bytes(8), Align::EIGHT);
                    if let WzValue::SlotAddr { slot, .. } = exn_slot {
                        let mut st = self.cx().state.borrow_mut();
                        if let Some(f) = st.module.defined_func_mut(self.func)
                            && let Some(s) = f.slots.get_mut(slot.index())
                        {
                            s.addr_taken = true;
                        }
                    }
                    let res_slot = self.alloca(Size::from_bytes(4), Align::FOUR);

                    let normal_bb = self.append_sibling_block("catch_unwind_ok");
                    let catchswitch_bb = self.append_sibling_block("catch_unwind_cs");
                    let catchpad_rust_bb = self.append_sibling_block("catch_unwind_rust");
                    let catchpad_foreign_bb = self.append_sibling_block("catch_unwind_foreign");
                    let caught_bb = self.append_sibling_block("catch_unwind_caught");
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
                            catchswitch_bb.block.raw(),
                            try_fn.raw(),
                            data.raw(),
                        ],
                        invoke_aux,
                    );

                    // Normal return path -> result = 0.
                    self.switch_to_block(normal_bb);
                    let zero = self.const_i32(0);
                    self.store(zero, res_slot, Align::FOUR);
                    self.br(merge_bb);

                    // CatchSwitch dispatching Rust panics first, then foreign C++ exceptions.
                    self.switch_to_block(catchswitch_bb);
                    let cs =
                        self.catch_switch(None, None, &[catchpad_rust_bb, catchpad_foreign_bb]);

                    // Handler 1: Rust panic (`"rust_panic"`, adjectives = 8, catch obj in `exn_slot`).
                    self.switch_to_block(catchpad_rust_bb);
                    let adj_rust = self.const_i32(8);
                    let cp1 = self.catch_pad(cs, &[type_desc_ptr, adj_rust, exn_slot]);
                    let cp1_tok = self.materialize_ir(cp1.pad_token);
                    let payload_val = self.load(WzType::Ir(TypeId::PTR), exn_slot, Align::EIGHT);
                    let payload = self.ensure_scalar(payload_val, TypeId::PTR);
                    emit_indirect_ir_call_in_funclet(
                        self,
                        catch_fn,
                        catch_sig.clone(),
                        &[data, payload],
                        cp1_tok,
                    );
                    self.emit_void(
                        Opcode::CatchRet,
                        InstFlags::NONE,
                        &[cp1_tok.raw(), caught_bb.block.raw()],
                        0,
                    );

                    // Handler 2: Foreign exception catch-all (`adjectives = 64`, null payload).
                    self.switch_to_block(catchpad_foreign_bb);
                    let null_ptr_wz = self.const_null(WzType::Ir(TypeId::PTR));
                    let adj_all = self.const_i32(64);
                    let cp2 = self.catch_pad(cs, &[null_ptr_wz, adj_all, null_ptr_wz]);
                    let cp2_tok = self.materialize_ir(cp2.pad_token);
                    let null_ptr = self.ensure_scalar(null_ptr_wz, TypeId::PTR);
                    emit_indirect_ir_call_in_funclet(
                        self,
                        catch_fn,
                        catch_sig,
                        &[data, null_ptr],
                        cp2_tok,
                    );
                    self.emit_void(
                        Opcode::CatchRet,
                        InstFlags::NONE,
                        &[cp2_tok.raw(), caught_bb.block.raw()],
                        0,
                    );

                    // Caught continuation -> result = 1.
                    self.switch_to_block(caught_bb);
                    let one = self.const_i32(1);
                    self.store(one, res_slot, Align::FOUR);
                    self.br(merge_bb);

                    self.switch_to_block(merge_bb);
                    let res = self.load(WzType::Ir(TypeId::I32), res_slot, Align::FOUR);
                    OperandValue::Immediate(res)
                } else {
                    let res_slot = self.alloca(Size::from_bytes(4), Align::FOUR);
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
                    self.store(zero, res_slot, Align::FOUR);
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
                    self.store(one, res_slot, Align::FOUR);
                    self.br(merge_bb);

                    self.switch_to_block(merge_bb);
                    let res = self.load(WzType::Ir(TypeId::I32), res_slot, Align::FOUR);
                    OperandValue::Immediate(res)
                }
            }

            // ---- Default: invoke MIR fallback body if Rust provides one ----
            _ => {
                return fallback_or_fail(self, instance, span);
            }
        };

        IntrinsicResult::Operand(op_val)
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

    fn abort_immediate(&mut self) {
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

    fn ctpop(&mut self, val: WzValue) -> WzValue {
        let ir_ty = self.scalar_ir_ty_of(val);
        let v = self.ensure_scalar(val, ir_ty);
        let r = self.emit_inst(Opcode::Popcnt, ir_ty, &[v.raw()], 0, InstFlags::NONE);
        let r_u32 = self.coerce_int_width(r, ir_ty, TypeId::I32, false);
        self.ssa(r_u32, TypeId::I32)
    }

    fn type_checked_load(
        &mut self,
        llvtable: WzValue,
        vtable_byte_offset: u64,
        _typeid: &[u8],
    ) -> WzValue {
        let ptr_align = self.tcx().data_layout.pointer_align();
        let slot = self.ptradd(llvtable, self.const_usize(vtable_byte_offset));
        self.load(self.type_ptr(), slot, ptr_align)
    }

    /// `wz-ir` has no `va_start` primitive: initializing a `va_list` requires the
    /// callee's incoming variadic register-save / stack-argument area, which only a
    /// machine backend knows. Rather than leave `VaList` uninitialized (a silent
    /// miscompile), defining a C-variadic function fails closed (spec 04 §1.3.3).
    /// Calling variadic functions and `va_arg` on a received `VaList` are supported.
    fn va_start(&mut self, _val: WzValue) {
        self.cx.tcx.dcx().span_fatal(
            self.cur_span,
            "wz-mir: defining C-variadic functions (`...` parameters) is not supported yet: \
             wz-ir has no `va_start` primitive, so the `VaList` cannot be initialized",
        )
    }

    fn retag_mem(&mut self, _place: WzValue, _info: &RetagInfo<WzValue>) {}

    fn retag_reg(&mut self, ptr: WzValue, _info: &RetagInfo<WzValue>) -> WzValue {
        ptr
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

