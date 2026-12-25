//! Multi-target ABI lowering (`FnAbi` -> `wz_ir::Signature`, `AbiBuilderMethods`,
//! `ArgAbiBuilderMethods`) supporting `AppleAapcs64`, `Aapcs64`, `SysV64`, `Win64`,
//! `PassMode::{Ignore, Direct, Pair, Cast, Indirect, IndirectUnsized}`, `sret`,
//! `byval`, HFA/HVA, and safe partial-chunk `CastTarget` packing/unpacking.

use rustc_abi::{Align, BackendRepr, Size};
use rustc_codegen_ssa::mir::operand::OperandValue;
use rustc_codegen_ssa::mir::place::PlaceRef;
use rustc_codegen_ssa::mir::store_cast;
use rustc_codegen_ssa::traits::{
    AbiBuilderMethods, ArgAbiBuilderMethods, BaseTypeCodegenMethods, BuilderMethods,
    ConstCodegenMethods, LayoutTypeCodegenMethods,
};
use rustc_middle::ty::{self, Ty};
use rustc_middle::ty::layout::LayoutOf;
use rustc_target::callconv::{
    ArgAbi, ArgAttribute, ArgAttributes, ArgExtension, FnAbi, IndirectMode, PassMode,
};
use wz_ir::{AbiExt, ParamAttrs, RetAttrs, Signature, TypeId};

use crate::builder::WzBuilder;
use crate::cx::WzCodegenCx;
use crate::repr::{ParamAbi, RetAbi, WzFnSigDef, WzType, WzValue};
use crate::rustc_compat::calling_conv_from_canon_abi;
use crate::types::{decompose_cast_target, scalar_to_ir};

/// Maps rustc's `ArgExtension` onto a `wz_ir` extension contract for an IR scalar.
///
/// `wz-ir` only permits `zext`/`sext` on integers narrower than 32 bits (`i1`/`i8`/`i16`);
/// on the supported targets (AArch64, x86-64) rustc never requests extension of wider
/// integers, and any such request is dropped rather than producing unverifiable IR.
fn abi_ext_for(ir_ty: TypeId, ext: ArgExtension) -> AbiExt {
    if !matches!(ir_ty, TypeId::I1 | TypeId::I8 | TypeId::I16) {
        return AbiExt::None;
    }
    match ext {
        ArgExtension::Zext => AbiExt::Zext,
        ArgExtension::Sext => AbiExt::Sext,
        ArgExtension::None => AbiExt::None,
    }
}

/// `wz_ir` parameter attributes for a directly passed IR scalar.
fn direct_param_attrs(ir_ty: TypeId, attrs: &ArgAttributes) -> ParamAttrs {
    ParamAttrs::ext(abi_ext_for(ir_ty, attrs.arg_ext))
}

/// `wz_ir` return attributes for a directly returned IR scalar.
fn ret_attrs_for(ir_ty: TypeId, ext: ArgExtension) -> RetAttrs {
    RetAttrs {
        ext: abi_ext_for(ir_ty, ext),
    }
}

fn direct_param_abi(ir_ty: TypeId, attrs: &ArgAttributes) -> ParamAbi {
    ParamAbi::Direct {
        ir_ty,
        zext: attrs.arg_ext == ArgExtension::Zext,
        sext: attrs.arg_ext == ArgExtension::Sext,
        nonnull: attrs.contains(ArgAttribute::NonNull),
        noalias: attrs.contains(ArgAttribute::NoAlias),
        readonly: attrs.contains(ArgAttribute::ReadOnly),
    }
}

/// Lowers a `rustc_target::callconv::FnAbi` into an explicit [`WzFnSigDef`]
/// carrying a verified `wz-ir` [`Signature`] and full parameter/return ABI metadata.
pub fn lower_fn_abi<'tcx>(cx: &WzCodegenCx<'tcx>, fn_abi: &FnAbi<'tcx, Ty<'tcx>>) -> WzFnSigDef {
    let cc = calling_conv_from_canon_abi(fn_abi.conv, &cx.target);
    let ptr_bytes = cx.target.pointer_bytes() as u32;

    let mut ir_params: Vec<TypeId> = Vec::new();
    // `wz_ir` ABI attributes, kept exactly parallel to `ir_params` (the `Signature` is the
    // source of truth for sret / byval / zext / sext; `param_abis` is wz-mir bookkeeping).
    let mut ir_param_attrs: Vec<ParamAttrs> = Vec::new();
    let mut logical_params: Vec<(usize, usize, WzType)> = Vec::new();
    let mut param_abis: Vec<ParamAbi> = Vec::new();
    let mut ir_returns: Vec<TypeId> = Vec::new();
    let mut ir_ret_attrs: Vec<RetAttrs> = Vec::new();
    let mut synthetic_sret = false;

    // 1. Return ABI lowering
    let (ret_abi, logical_ret_ty) = match &fn_abi.ret.mode {
        PassMode::Ignore => (RetAbi::Void, WzType::Void),
        PassMode::Indirect { .. } => {
            // Hidden struct-return pointer: marked `sret` for every calling convention
            // (including the Rust ABI) so AAPCS64 backends pass it in x8, not x0.
            let align = (fn_abi.ret.layout.align.bytes() as u32).max(1);
            let start = ir_params.len();
            ir_params.push(TypeId::PTR);
            ir_param_attrs.push(ParamAttrs::SRET);
            logical_params.push((start, 1, WzType::Ir(TypeId::PTR)));
            param_abis.push(ParamAbi::SRet { align });
            (RetAbi::Indirect { align }, WzType::Void)
        }
        PassMode::Direct(attrs) => {
            let wz_ty = cx.immediate_backend_type(fn_abi.ret.layout);
            let ir_ty = match wz_ty {
                WzType::Ir(t) => t,
                other => {
                    // Non-native SIMD vector returned directly: lower via hidden sret or flat scalar.
                    let (sz, al) = cx.state.borrow().type_size_align(other);
                    if let Some(flat) = flat_int_for_size(sz) {
                        flat
                    } else {
                        // Hidden sret pointer synthesized by wz-mir: `rustc_codegen_ssa`
                        // still sees a `PassMode::Direct` return, so (exactly like the
                        // >2-unit `CastTarget` branch below) it gets NO `logical_params`
                        // entry; `synthetic_sret` makes callers/`ret` route through it.
                        // ABI-GAP(G2): like `MultiCastSret` below, a native ABI would
                        // return this vector in SIMD registers; wz-mir uses a hidden
                        // pointer instead (marked `sret` so both sides agree on x8).
                        ir_params.push(TypeId::PTR);
                        ir_param_attrs.push(ParamAttrs::SRET);
                        param_abis.push(ParamAbi::SRet { align: al });
                        return finish_abi_with_params(
                            cx,
                            fn_abi,
                            cc,
                            AbiParts {
                                ir_params,
                                ir_param_attrs,
                                logical_params,
                                param_abis,
                                ir_returns,
                                ir_ret_attrs,
                            },
                            RetAbi::MultiCastSret {
                                cast_ty: other,
                                units: Vec::new(),
                                offsets: Vec::new(),
                                size: sz,
                                align: al,
                            },
                            other,
                            true,
                        );
                    }
                }
            };
            ir_returns.push(ir_ty);
            ir_ret_attrs.push(ret_attrs_for(ir_ty, attrs.arg_ext));
            (
                RetAbi::Direct {
                    ir_ty,
                    zext: attrs.arg_ext == ArgExtension::Zext,
                    sext: attrs.arg_ext == ArgExtension::Sext,
                },
                wz_ty,
            )
        }
        PassMode::Pair(_, _) => {
            let BackendRepr::ScalarPair { a, b, .. } = fn_abi.ret.layout.backend_repr else {
                panic!("PassMode::Pair return with non-ScalarPair layout");
            };
            let ta = scalar_to_ir(a, true);
            let tb = scalar_to_ir(b, true);
            ir_returns.push(ta);
            ir_returns.push(tb);
            ir_ret_attrs.extend([RetAttrs::PLAIN, RetAttrs::PLAIN]);
            let pair_ty = WzType::Ir(TypeId::pair(ta, tb).expect("valid scalar pair return"));
            (RetAbi::Pair(ta, tb), pair_ty)
        }
        PassMode::Cast { cast, .. } => {
            let cast_ty = cx.cast_backend_type(cast);
            let (units, offsets, size, align) = decompose_cast_target(cast, ptr_bytes);
            match units.as_slice() {
                [] => (RetAbi::Void, WzType::Void),
                [single] => {
                    ir_returns.push(*single);
                    ir_ret_attrs.push(ret_attrs_for(*single, cast.attrs.arg_ext));
                    (
                        RetAbi::Direct {
                            ir_ty: *single,
                            zext: cast.attrs.arg_ext == ArgExtension::Zext,
                            sext: cast.attrs.arg_ext == ArgExtension::Sext,
                        },
                        cast_ty,
                    )
                }
                [u0, u1] => {
                    ir_returns.push(*u0);
                    ir_returns.push(*u1);
                    ir_ret_attrs.extend([RetAttrs::PLAIN, RetAttrs::PLAIN]);
                    (RetAbi::Pair(*u0, *u1), cast_ty)
                }
                units
                    if (units.len() == 3 || units.len() == 4)
                        && units.iter().all(|&u| u == units[0])
                        && TypeId::multi(units[0], units.len() as u8).is_some() =>
                {
                    let elem = units[0];
                    let count = units.len() as u8;
                    ir_returns.extend_from_slice(units);
                    ir_ret_attrs.extend(std::iter::repeat_n(RetAttrs::PLAIN, units.len()));
                    (RetAbi::MultiDirect { elem, count }, cast_ty)
                }
                _ => {
                    // >4 or heterogeneous CastTarget units: fall back to a synthetic hidden
                    // sret pointer at IR param 0.
                    synthetic_sret = true;
                    ir_params.push(TypeId::PTR);
                    ir_param_attrs.push(ParamAttrs::SRET);
                    param_abis.push(ParamAbi::SRet { align });
                    (
                        RetAbi::MultiCastSret {
                            cast_ty,
                            units,
                            offsets,
                            size,
                            align,
                        },
                        cast_ty,
                    )
                }
            }
        }
        PassMode::IndirectUnsized { .. } => {
            panic!("unsized return types are not supported");
        }
    };

    finish_abi_with_params(
        cx,
        fn_abi,
        cc,
        AbiParts {
            ir_params,
            ir_param_attrs,
            logical_params,
            param_abis,
            ir_returns,
            ir_ret_attrs,
        },
        ret_abi,
        logical_ret_ty,
        synthetic_sret,
    )
}

/// Partially lowered signature state threaded from return lowering into parameter lowering.
struct AbiParts {
    ir_params: Vec<TypeId>,
    /// Exactly parallel to `ir_params`.
    ir_param_attrs: Vec<ParamAttrs>,
    logical_params: Vec<(usize, usize, WzType)>,
    param_abis: Vec<ParamAbi>,
    ir_returns: Vec<TypeId>,
    /// Exactly parallel to `ir_returns`.
    ir_ret_attrs: Vec<RetAttrs>,
}

fn finish_abi_with_params<'tcx>(
    cx: &WzCodegenCx<'tcx>,
    fn_abi: &FnAbi<'tcx, Ty<'tcx>>,
    cc: wz_target::CallingConv,
    parts: AbiParts,
    ret_abi: RetAbi,
    logical_ret_ty: WzType,
    synthetic_sret: bool,
) -> WzFnSigDef {
    let AbiParts {
        mut ir_params,
        mut ir_param_attrs,
        mut logical_params,
        mut param_abis,
        ir_returns,
        ir_ret_attrs,
    } = parts;
    let ptr_bytes = cx.target.pointer_bytes() as u32;
    let mut fixed_ir_params = ir_params.len();

    for (arg_i, arg) in fn_abi.args.iter().enumerate() {
        let is_fixed = !fn_abi.c_variadic || arg_i < fn_abi.fixed_count as usize;
        match &arg.mode {
            PassMode::Ignore => {}
            PassMode::Direct(attrs) => {
                let wz_ty = cx.immediate_backend_type(arg.layout);
                let start = ir_params.len();
                match wz_ty {
                    WzType::Ir(ir_ty) => {
                        ir_params.push(ir_ty);
                        ir_param_attrs.push(direct_param_attrs(ir_ty, attrs));
                        logical_params.push((start, 1, wz_ty));
                        param_abis.push(direct_param_abi(ir_ty, attrs));
                    }
                    other => {
                        // SoftVec passed directly: decompose into lane IR params or pass packed int.
                        let (elems, _offsets) = cx.flatten_soft_vec_params(other);
                        let count = elems.len();
                        for &et in &elems {
                            ir_params.push(et);
                            ir_param_attrs.push(direct_param_attrs(et, attrs));
                            param_abis.push(direct_param_abi(et, attrs));
                        }
                        logical_params.push((start, count, other));
                    }
                }
            }
            PassMode::Pair(a_attrs, b_attrs) => {
                let ta = cx.scalar_pair_element_backend_type(arg.layout, 0, true);
                let tb = cx.scalar_pair_element_backend_type(arg.layout, 1, true);
                let ir_a = ta.as_ir().expect("pair element 0 must be IR scalar");
                let ir_b = tb.as_ir().expect("pair element 1 must be IR scalar");

                let s0 = ir_params.len();
                ir_params.push(ir_a);
                ir_param_attrs.push(direct_param_attrs(ir_a, a_attrs));
                logical_params.push((s0, 1, ta));
                param_abis.push(direct_param_abi(ir_a, a_attrs));

                let s1 = ir_params.len();
                ir_params.push(ir_b);
                ir_param_attrs.push(direct_param_attrs(ir_b, b_attrs));
                logical_params.push((s1, 1, tb));
                param_abis.push(direct_param_abi(ir_b, b_attrs));
            }
            PassMode::Indirect { attrs, mode, .. } => {
                let start = ir_params.len();
                let size = arg.layout.size.bytes();
                let align = (arg.layout.align.bytes() as u32).max(1);
                ir_params.push(TypeId::PTR);
                // `OnStack` (LLVM `byval`): the backend copies the aggregate into the
                // outgoing stack-argument area, honouring `pointee_align` when present.
                // `Pointer`: a plain pointer to the caller-owned temporary that
                // `rustc_codegen_ssa` already materialised, so no attribute is needed.
                ir_param_attrs.push(if *mode == IndirectMode::OnStack {
                    let byval_align = attrs
                        .pointee_align
                        .map_or(align, |a| (a.bytes() as u32).max(1));
                    ParamAttrs::byval(
                        u32::try_from(size).expect("byval aggregate exceeds 4 GiB"),
                        byval_align,
                    )
                } else {
                    ParamAttrs::PLAIN
                });
                logical_params.push((start, 1, WzType::Ir(TypeId::PTR)));
                param_abis.push(ParamAbi::ByVal {
                    size,
                    align,
                    on_stack: *mode == IndirectMode::OnStack,
                });
            }
            PassMode::IndirectUnsized { attrs, meta_attrs } => {
                let s0 = ir_params.len();
                ir_params.push(TypeId::PTR);
                ir_param_attrs.push(ParamAttrs::PLAIN);
                logical_params.push((s0, 1, WzType::Ir(TypeId::PTR)));
                param_abis.push(direct_param_abi(TypeId::PTR, attrs));

                // Preserve pointer provenance when the unsized metadata is a vtable pointer
                // (`dyn Trait`) instead of an integer slice length.
                let ptr_ty = Ty::new_imm_ptr(cx.tcx, arg.layout.ty);
                let ptr_layout = cx.layout_of(ptr_ty);
                let meta_ty = match ptr_layout.backend_repr {
                    BackendRepr::ScalarPair { b, .. } => WzType::Ir(scalar_to_ir(b, true)),
                    _ => cx.type_isize(),
                };
                let meta_ir = meta_ty.as_ir().unwrap_or(TypeId::I64);
                let s1 = ir_params.len();
                ir_params.push(meta_ir);
                ir_param_attrs.push(direct_param_attrs(meta_ir, meta_attrs));
                logical_params.push((s1, 1, meta_ty));
                param_abis.push(direct_param_abi(meta_ir, meta_attrs));
            }
            PassMode::Cast {
                pad_i32_count,
                cast,
            } => {
                for _ in 0..usize::from(*pad_i32_count) {
                    let s = ir_params.len();
                    ir_params.push(TypeId::I32);
                    ir_param_attrs.push(ParamAttrs::PLAIN);
                    logical_params.push((s, 1, WzType::Ir(TypeId::I32)));
                    param_abis.push(ParamAbi::Direct {
                        ir_ty: TypeId::I32,
                        zext: false,
                        sext: false,
                        nonnull: false,
                        noalias: false,
                        readonly: false,
                    });
                }
                let cast_ty = cx.cast_backend_type(cast);
                let (units, offsets, _, _) = decompose_cast_target(cast, ptr_bytes);
                let start = ir_params.len();
                let count = units.len();
                for &u in &units {
                    ir_params.push(u);
                    ir_param_attrs.push(if units.len() == 1 {
                        ParamAttrs::ext(abi_ext_for(u, cast.attrs.arg_ext))
                    } else {
                        ParamAttrs::PLAIN
                    });
                }
                logical_params.push((start, count, cast_ty));
                param_abis.push(ParamAbi::Cast {
                    cast_ty,
                    units,
                    offsets,
                });
            }
        }
        if is_fixed {
            fixed_ir_params = ir_params.len();
        }
    }

    // For variadic calls, Signature::params holds only the fixed parameters so wz-ir's
    // verifier accepts calls passing extra arguments after the fixed boundary.
    debug_assert_eq!(ir_params.len(), ir_param_attrs.len());
    debug_assert_eq!(ir_returns.len(), ir_ret_attrs.len());
    let (sig_params, sig_param_attrs) = if fn_abi.c_variadic {
        ir_param_attrs.truncate(fixed_ir_params);
        (ir_params[..fixed_ir_params].to_vec(), ir_param_attrs)
    } else {
        (ir_params, ir_param_attrs)
    };
    let mut ir_sig = Signature::new(sig_params, ir_returns, cc)
        .with_param_attrs(sig_param_attrs)
        .with_ret_attrs(ir_ret_attrs);
    ir_sig.variadic = fn_abi.c_variadic;

    WzFnSigDef {
        ir_sig,
        logical_params,
        param_abis,
        ret_abi,
        logical_ret_ty,
        fixed_arg_count: if fn_abi.c_variadic {
            Some(fixed_ir_params as u16)
        } else {
            None
        },
        synthetic_sret,
    }
}

fn flat_int_for_size(bytes: u64) -> Option<TypeId> {
    match bytes {
        1 => Some(TypeId::I8),
        2 => Some(TypeId::I16),
        4 => Some(TypeId::I32),
        8 => Some(TypeId::I64),
        16 => Some(TypeId::I128),
        _ => None,
    }
}

impl<'tcx> WzCodegenCx<'tcx> {
    /// Flattens a `SoftVec` into its individual lane IR types and byte offsets.
    pub fn flatten_soft_vec_params(&self, ty: WzType) -> (Vec<TypeId>, Vec<u64>) {
        let ptr_bytes = self.target.pointer_bytes() as u32;
        if let WzType::Agg(id) = ty
            && let crate::repr::AggTypeDef::SoftVec { elem, count } =
                self.state.borrow().agg_types[id.0 as usize]
        {
            let es = elem.byte_size(ptr_bytes).unwrap_or(1) as u64;
            let elems = vec![elem; count as usize];
            let offsets = (0..count).map(|i| i * es).collect();
            return (elems, offsets);
        }
        (vec![self.flatten_type_to_ir(ty)], vec![0])
    }
}

impl<'a, 'tcx> AbiBuilderMethods for WzBuilder<'a, 'tcx> {
    fn get_param(&mut self, index: usize) -> Self::Value {
        let func_id = self.func;
        let mut st = self.cx.state.borrow_mut();
        let sig_id = st.func_sig_map[&func_id];
        let (ir_start, ir_len, wz_ty) = st.fn_sigs[sig_id.0 as usize].logical_params[index];
        let f = st.module.defined_func(func_id).expect("defined func");
        if ir_len == 0 {
            return WzValue::Zst;
        }
        if ir_len == 1 {
            let vid = f.params[ir_start];
            if matches!(wz_ty, WzType::Agg(_)) {
                let ety = f.value_type(vid).unwrap_or(TypeId::I64);
                let elem = WzValue::Ssa {
                    func: func_id,
                    val: vid,
                    ty: WzType::Ir(ety),
                };
                return st.intern_agg_val(wz_ty, vec![elem]);
            }
            return WzValue::Ssa {
                func: func_id,
                val: vid,
                ty: wz_ty,
            };
        }
        // Multi-unit parameter (e.g. CastTarget or SoftVec): collect individual IR params into an Agg.
        let mut elems = Vec::with_capacity(ir_len);
        for i in 0..ir_len {
            let vid = f.params[ir_start + i];
            let ety = f.value_type(vid).unwrap_or(TypeId::I64);
            elems.push(WzValue::Ssa {
                func: func_id,
                val: vid,
                ty: WzType::Ir(ety),
            });
        }
        st.intern_agg_val(wz_ty, elems)
    }
}

impl<'a, 'tcx> ArgAbiBuilderMethods<'tcx> for WzBuilder<'a, 'tcx> {
    fn store_fn_arg(
        &mut self,
        arg_abi: &ArgAbi<'tcx, Ty<'tcx>>,
        idx: &mut usize,
        dst: PlaceRef<'tcx, Self::Value>,
    ) {
        let mut next = || {
            let val = self.get_param(*idx);
            *idx += 1;
            val
        };
        match arg_abi.mode {
            PassMode::Ignore => {}
            PassMode::Pair(..) => {
                let a = next();
                let b = next();
                OperandValue::Pair(a, b).store(self, dst);
            }
            PassMode::Direct(_) | PassMode::Indirect { .. } | PassMode::Cast { .. } => {
                let arg = next();
                self.store_arg(arg_abi, arg, dst);
            }
            PassMode::IndirectUnsized { .. } => {
                let ptr = next();
                let meta = next();
                OperandValue::Pair(ptr, meta).store(self, dst);
            }
        }
    }

    fn store_arg(
        &mut self,
        arg_abi: &ArgAbi<'tcx, Ty<'tcx>>,
        val: Self::Value,
        dst: PlaceRef<'tcx, Self::Value>,
    ) {
        match &arg_abi.mode {
            PassMode::Ignore => {}
            PassMode::Indirect { .. } => {
                OperandValue::Ref(rustc_codegen_ssa::mir::place::PlaceValue::new_sized(
                    val,
                    arg_abi.layout.align,
                ))
                .store(self, dst);
            }
            PassMode::Direct(_) => {
                OperandValue::Immediate(val).store(self, dst);
            }
            PassMode::Pair(..) => {
                let a = self.extract_value(val, 0);
                let b = self.extract_value(val, 1);
                OperandValue::Pair(a, b).store(self, dst);
            }
            PassMode::Cast { cast, .. } => {
                // Safe CastTarget unpacking: never write past `dst.layout.size` when the
                // ABI cast representation is wider than the Rust layout (Spec 04 §4.1 item 7).
                let cast_size = cast.size(self);
                let dst_size = dst.layout.size;
                if cast_size <= dst_size && dst.val.align >= cast.align(self) {
                    store_cast(self, cast, val, dst.val.llval, dst.val.align);
                } else {
                    let scratch_size = cast_size.max(dst_size);
                    let scratch_align = cast.align(self).max(dst.val.align);
                    let scratch = self.alloca(scratch_size, scratch_align);
                    self.lifetime_start(scratch, scratch_size);
                    store_cast(self, cast, val, scratch, scratch_align);
                    let copy_bytes = dst_size.min(cast.unaligned_size(self));
                    if copy_bytes > Size::ZERO {
                        self.memcpy(
                            dst.val.llval,
                            dst.val.align,
                            scratch,
                            scratch_align,
                            self.const_usize(copy_bytes.bytes()),
                            rustc_codegen_ssa::MemFlags::empty(),
                            None,
                        );
                    }
                    self.lifetime_end(scratch, scratch_size);
                }
            }
            PassMode::IndirectUnsized { .. } => {
                let ptr = self.extract_value(val, 0);
                let meta = self.extract_value(val, 1);
                OperandValue::Pair(ptr, meta).store(self, dst);
            }
        }
    }
}

/// Helper converting `rustc_abi::Align` to validated `wz_ir::Align`.
#[inline]
pub fn to_ir_align(align: Align) -> wz_ir::Align {
    let bytes = (align.bytes() as u32).max(1);
    wz_ir::Align::new(bytes).unwrap_or(wz_ir::Align::ONE)
}

/// Extracts `(param_idx, deref_bytes, deref_align)` entries for pointer parameters
/// of `fn_abi`, matching the exact IR parameter layout produced by [`lower_fn_abi`].
///
/// Marks `PassMode::Direct` pointers when they are Rust `&T` / `&mut T` with `T: Sized`
/// or carry `NonNull` + `pointee_size > 0`, and marks `PassMode::Indirect` (`ByVal` or
/// caller-slot) argument pointers. Never marks `sret` return pointers as readable deref.
pub fn compute_param_deref<'tcx>(
    cx: &WzCodegenCx<'tcx>,
    fn_abi: &FnAbi<'tcx, Ty<'tcx>>,
    sig_def: &WzFnSigDef,
) -> Vec<(u32, u32, u32)> {
    let mut ir_idx: usize = match &fn_abi.ret.mode {
        PassMode::Ignore | PassMode::Pair(_, _) | PassMode::IndirectUnsized { .. } => 0,
        PassMode::Indirect { .. } => 1,
        PassMode::Direct(_) | PassMode::Cast { .. } => usize::from(sig_def.synthetic_sret),
    };
    let mut out = Vec::new();
    let ptr_bytes = cx.target.pointer_bytes() as u32;
    let record = |out: &mut Vec<(u32, u32, u32)>, idx: usize, size: u64, align: u64| {
        if idx < sig_def.ir_sig.params.len()
            && sig_def.ir_sig.params[idx] == TypeId::PTR
            && !matches!(sig_def.ir_sig.param_attr(idx).kind, wz_ir::ParamKind::SRet)
            && size > 0
            && size <= u64::from(u32::MAX)
            && align <= u64::from(u32::MAX)
        {
            let clamped_align = align.max(1);
            if clamped_align.is_power_of_two() {
                out.push((idx as u32, size as u32, clamped_align as u32));
            }
        }
    };

    for (arg_i, arg) in fn_abi.args.iter().enumerate() {
        if fn_abi.c_variadic && arg_i >= fn_abi.fixed_count as usize {
            break;
        }
        match &arg.mode {
            PassMode::Ignore => {}
            PassMode::Direct(attrs) => {
                let wz_ty = cx.immediate_backend_type(arg.layout);
                match wz_ty {
                    WzType::Ir(ir_ty) => {
                        if ir_ty == TypeId::PTR {
                            let mut best: Option<(u64, u64)> = None;
                            if attrs.pointee_size.bytes() > 0
                                && attrs.contains(ArgAttribute::NonNull)
                            {
                                let al = attrs.pointee_align.map_or(1, |a| a.bytes()).max(1);
                                best = Some((attrs.pointee_size.bytes(), al));
                            }
                            if let ty::Ref(_, pointee, _) = *arg.layout.ty.kind() {
                                let pl = cx.layout_of(pointee);
                                if pl.is_sized() {
                                    let sz = pl.size.bytes();
                                    let al = pl.align.bytes().max(1);
                                    best = Some(match best {
                                        Some((bs, ba)) if bs >= sz => (bs, ba.max(al)),
                                        Some((_, ba)) => (sz, ba.max(al)),
                                        None => (sz, al),
                                    });
                                }
                            }
                            if let Some((sz, al)) = best {
                                record(&mut out, ir_idx, sz, al);
                            }
                        }
                        ir_idx += 1;
                    }
                    other => {
                        let (elems, _) = cx.flatten_soft_vec_params(other);
                        ir_idx += elems.len();
                    }
                }
            }
            PassMode::Pair(_, _) | PassMode::IndirectUnsized { .. } => {
                ir_idx += 2;
            }
            PassMode::Indirect { attrs, .. } => {
                let sz = arg.layout.size.bytes();
                let al = attrs
                    .pointee_align
                    .map_or(arg.layout.align.bytes(), |a| a.bytes())
                    .max(1);
                record(&mut out, ir_idx, sz, al);
                ir_idx += 1;
            }
            PassMode::Cast {
                pad_i32_count,
                cast,
            } => {
                let (units, _, _, _) = decompose_cast_target(cast, ptr_bytes);
                ir_idx += usize::from(*pad_i32_count) + units.len();
            }
        }
    }
    out
}
