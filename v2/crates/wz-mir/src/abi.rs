//! Multi-target ABI lowering (`FnAbi` -> `wz_ir::Signature`, `AbiBuilderMethods`,
//! `ArgAbiBuilderMethods`) supporting `AppleAapcs64`, `Aapcs64`, `SysV64`, `Win64`,
//! `PassMode::{Ignore, Direct, Pair, Cast, Indirect, IndirectUnsized}`, `sret`,
//! `byval`, HFA/HVA, and safe partial-chunk `CastTarget` packing/unpacking.

use rustc_abi::{Align, BackendRepr, Size};
use rustc_codegen_ssa::mir::operand::OperandValue;
use rustc_codegen_ssa::mir::place::PlaceRef;
use rustc_codegen_ssa::mir::store_cast;
#[cfg(wz_rustc_1_101_plus)]
use rustc_codegen_ssa::traits::BaseTypeCodegenMethods;
use rustc_codegen_ssa::traits::{
    AbiBuilderMethods, ArgAbiBuilderMethods, BuilderMethods, ConstCodegenMethods,
    LayoutTypeCodegenMethods,
};
use rustc_middle::ty::{self, Ty};
use rustc_middle::ty::layout::{HasTypingEnv, LayoutOf};
#[cfg(wz_has_indirect_mode)]
use rustc_target::callconv::IndirectMode;
use rustc_target::callconv::{
    ArgAbi, ArgAttribute, ArgAttributes, ArgExtension, FnAbi, PassMode,
};
use wz_ir::{AbiExt, ParamAttrs, RetAttrs, Signature, TypeId};

use crate::builder::WzBuilder;
use crate::cx::WzCodegenCx;
use crate::repr::{ParamAbi, RetAbi, WzFnSigDef, WzType, WzValue};
use crate::rustc_compat::{calling_conv_from_canon_abi, layout_align};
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

/// Returns `true` if `ty` is (or contains, via references, raw pointers, ADTs, or
/// tuples) a pointer whose pointee is `!Freeze` (e.g. `Cell<T>`, `UnsafeCell<T>`,
/// `RefCell<T>`, `dyn Trait`, `[Cell<T>]`).
///
/// Pointer parameters whose pointee is `!Freeze` MUST NOT receive `ValueFlags::NO_ALIAS`
/// because interior mutability permits mutation through aliased shared pointers.
fn ty_contains_unfreeze_pointee<'tcx>(
    cx: &WzCodegenCx<'tcx>,
    ty: Ty<'tcx>,
    depth: usize,
) -> bool {
    if depth >= 8 {
        // Conservatively block `NO_ALIAS` on deeply nested recursive pointer-wrapping ADTs.
        return true;
    }
    let typing_env = cx.typing_env();
    match *ty.kind() {
        ty::Ref(_, pointee, _) | ty::RawPtr(pointee, _) => !pointee.is_freeze(cx.tcx, typing_env),
        ty::Adt(adt_def, args) => {
            if adt_def.is_unsafe_cell() {
                return true;
            }
            adt_def.all_fields().any(|field| {
                let fty = cx.tcx.normalize_erasing_regions(typing_env, field.ty(cx.tcx, args));
                ty_contains_unfreeze_pointee(cx, fty, depth + 1)
            })
        }
        ty::Tuple(elems) => elems
            .iter()
            .any(|elem| ty_contains_unfreeze_pointee(cx, elem, depth + 1)),
        ty::Array(elem, _) | ty::Slice(elem) => ty_contains_unfreeze_pointee(cx, elem, depth + 1),
        _ => false,
    }
}

/// Computes `(block_a, block_b)` for a `PassMode::Pair` argument:
/// - For a 2-field non-ZST tuple `(A, B)`, inspects each field independently so
///   `(&mut i32, &Cell<i32>)` only blocks `NO_ALIAS` on slot 1.
/// - For fat pointers (`&[Cell<T>]`, `&dyn Trait`) and all other pair layouts,
///   inspects the whole argument type conservatively.
fn pair_noalias_blocked<'tcx>(cx: &WzCodegenCx<'tcx>, ty: Ty<'tcx>) -> (bool, bool) {
    if let ty::Tuple(elems) = *ty.kind() {
        let non_zst: Vec<Ty<'tcx>> = elems
            .iter()
            .filter(|&e| !cx.layout_of(e).is_zst())
            .collect();
        if non_zst.len() == 2 {
            return (
                ty_contains_unfreeze_pointee(cx, non_zst[0], 0),
                ty_contains_unfreeze_pointee(cx, non_zst[1], 0),
            );
        }
    }
    let blocked = ty_contains_unfreeze_pointee(cx, ty, 0);
    (blocked, blocked)
}

fn direct_param_abi(ir_ty: TypeId, attrs: &ArgAttributes, block_noalias: bool) -> ParamAbi {
    ParamAbi::Direct {
        ir_ty,
        zext: attrs.arg_ext == ArgExtension::Zext,
        sext: attrs.arg_ext == ArgExtension::Sext,
        nonnull: attrs.contains(ArgAttribute::NonNull),
        noalias: !block_noalias && ir_ty == TypeId::PTR && attrs.contains(ArgAttribute::NoAlias),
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
        #[cfg(wz_rustc_1_101_plus)]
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
                let block_noalias = ty_contains_unfreeze_pointee(cx, arg.layout.ty, 0);
                let start = ir_params.len();
                match wz_ty {
                    WzType::Ir(ir_ty) => {
                        ir_params.push(ir_ty);
                        ir_param_attrs.push(direct_param_attrs(ir_ty, attrs));
                        logical_params.push((start, 1, wz_ty));
                        param_abis.push(direct_param_abi(ir_ty, attrs, block_noalias));
                    }
                    other => {
                        // SoftVec passed directly: decompose into lane IR params or pass packed int.
                        let (elems, _offsets) = cx.flatten_soft_vec_params(other);
                        let count = elems.len();
                        for &et in &elems {
                            ir_params.push(et);
                            ir_param_attrs.push(direct_param_attrs(et, attrs));
                            param_abis.push(direct_param_abi(et, attrs, block_noalias));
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
                let (block_a, block_b) = pair_noalias_blocked(cx, arg.layout.ty);

                let s0 = ir_params.len();
                ir_params.push(ir_a);
                ir_param_attrs.push(direct_param_attrs(ir_a, a_attrs));
                logical_params.push((s0, 1, ta));
                param_abis.push(direct_param_abi(ir_a, a_attrs, block_a));

                let s1 = ir_params.len();
                ir_params.push(ir_b);
                ir_param_attrs.push(direct_param_attrs(ir_b, b_attrs));
                logical_params.push((s1, 1, tb));
                param_abis.push(direct_param_abi(ir_b, b_attrs, block_b));
            }
            #[cfg(wz_has_indirect_mode)]
            PassMode::Indirect { attrs, mode, .. } => {
                let is_on_stack = *mode == IndirectMode::OnStack;
                let block_noalias = !arg.layout.ty.is_freeze(cx.tcx, cx.typing_env());
                let start = ir_params.len();
                let size = arg.layout.size.bytes();
                let align = (arg.layout.align.bytes() as u32).max(1);
                ir_params.push(TypeId::PTR);
                ir_param_attrs.push(if is_on_stack {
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
                    on_stack: is_on_stack,
                    noalias: !block_noalias && attrs.contains(ArgAttribute::NoAlias),
                    readonly: !block_noalias && attrs.contains(ArgAttribute::ReadOnly),
                });
            }
            #[cfg(not(wz_has_indirect_mode))]
            PassMode::Indirect {
                attrs, on_stack, ..
            } => {
                let is_on_stack = *on_stack;
                let block_noalias = !arg.layout.ty.is_freeze(cx.tcx, cx.typing_env());
                let start = ir_params.len();
                let size = arg.layout.size.bytes();
                let align = (arg.layout.align.bytes() as u32).max(1);
                ir_params.push(TypeId::PTR);
                ir_param_attrs.push(if is_on_stack {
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
                    on_stack: is_on_stack,
                    noalias: !block_noalias && attrs.contains(ArgAttribute::NoAlias),
                    readonly: !block_noalias && attrs.contains(ArgAttribute::ReadOnly),
                });
            }
            #[cfg(wz_rustc_1_101_plus)]
            PassMode::IndirectUnsized { attrs, meta_attrs } => {
                let block_data_noalias =
                    !arg.layout.ty.is_freeze(cx.tcx, cx.typing_env());
                let s0 = ir_params.len();
                ir_params.push(TypeId::PTR);
                ir_param_attrs.push(ParamAttrs::PLAIN);
                logical_params.push((s0, 1, WzType::Ir(TypeId::PTR)));
                param_abis.push(direct_param_abi(TypeId::PTR, attrs, block_data_noalias));

                let ptr_ty = Ty::new_imm_ptr(cx.tcx, arg.layout.ty);
                let ptr_layout = cx.layout_of(ptr_ty);
                let meta_ty = match ptr_layout.backend_repr {
                    BackendRepr::ScalarPair { b, .. } => WzType::Ir(scalar_to_ir(b, true)),
                    _ => cx.type_isize(),
                };
                let meta_ir = meta_ty.as_ir().unwrap_or_else(|| cx.ptr_sized_ir_int());
                let s1 = ir_params.len();
                ir_params.push(meta_ir);
                ir_param_attrs.push(direct_param_attrs(meta_ir, meta_attrs));
                logical_params.push((s1, 1, meta_ty));
                param_abis.push(direct_param_abi(meta_ir, meta_attrs, false));
            }
            #[cfg(wz_rustc_1_100_plus)]
            PassMode::Cast {
                pad_i32_count,
                cast,
            } => {
                let pad_count = usize::from(*pad_i32_count);
                for _ in 0..pad_count {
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
            #[cfg(not(wz_rustc_1_100_plus))]
            PassMode::Cast { pad_i32, cast } => {
                let pad_count = usize::from(*pad_i32);
                for _ in 0..pad_count {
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
            #[cfg(wz_rustc_1_101_plus)]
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
                    layout_align(arg_abi.layout.align),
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
            #[cfg(wz_rustc_1_101_plus)]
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
        PassMode::Ignore | PassMode::Pair(_, _) => 0,
        #[cfg(wz_rustc_1_101_plus)]
        PassMode::IndirectUnsized { .. } => 0,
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
            PassMode::Pair(_, _) => {
                ir_idx += 2;
            }
            #[cfg(wz_rustc_1_101_plus)]
            PassMode::IndirectUnsized { .. } => {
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
            #[cfg(wz_rustc_1_100_plus)]
            PassMode::Cast {
                pad_i32_count,
                cast,
            } => {
                let (units, _, _, _) = decompose_cast_target(cast, ptr_bytes);
                ir_idx += usize::from(*pad_i32_count) + units.len();
            }
            #[cfg(not(wz_rustc_1_100_plus))]
            PassMode::Cast { pad_i32, cast } => {
                let (units, _, _, _) = decompose_cast_target(cast, ptr_bytes);
                ir_idx += usize::from(*pad_i32) + units.len();
            }
        }
    }
    out
}

/// Extracts `(param_idx, ValueRange)` metadata for direct/pair integer parameters whose Rust
/// ABI `valid_range` is non-wrapping and strictly narrower than their IR integer width.
pub fn compute_param_ranges<'tcx>(
    cx: &WzCodegenCx<'tcx>,
    fn_abi: &FnAbi<'tcx, Ty<'tcx>>,
    sig_def: &WzFnSigDef,
) -> Vec<(u32, wz_ir::ValueRange)> {
    let mut ir_idx: usize = match &fn_abi.ret.mode {
        PassMode::Ignore | PassMode::Pair(_, _) => 0,
        #[cfg(wz_rustc_1_101_plus)]
        PassMode::IndirectUnsized { .. } => 0,
        PassMode::Indirect { .. } => 1,
        PassMode::Direct(_) | PassMode::Cast { .. } => usize::from(sig_def.synthetic_sret),
    };
    let mut out = Vec::new();
    let ptr_bytes = cx.target.pointer_bytes() as u32;
    let record = |out: &mut Vec<(u32, wz_ir::ValueRange)>, idx: usize, sc: rustc_abi::Scalar| {
        if sc.is_always_valid(cx) || !matches!(sc.primitive(), rustc_abi::Primitive::Int(..)) {
            return;
        }
        let Some(&ty) = sig_def.ir_sig.params.get(idx) else {
            return;
        };
        let Some(bits) = ty.int_bits() else {
            return;
        };
        let r = sc.valid_range(cx);
        let max_val = if bits == 128 {
            u128::MAX
        } else {
            (1u128 << bits) - 1
        };
        if r.start <= r.end && r.end <= max_val && (r.start > 0 || r.end < max_val) {
            out.push((idx as u32, wz_ir::ValueRange::new(r.start, r.end)));
        }
    };

    for (arg_i, arg) in fn_abi.args.iter().enumerate() {
        if fn_abi.c_variadic && arg_i >= fn_abi.fixed_count as usize {
            break;
        }
        match &arg.mode {
            PassMode::Ignore => {}
            PassMode::Direct(_) => {
                let wz_ty = cx.immediate_backend_type(arg.layout);
                match wz_ty {
                    WzType::Ir(_) => {
                        if let BackendRepr::Scalar(sc) = arg.layout.backend_repr {
                            record(&mut out, ir_idx, sc);
                        }
                        ir_idx += 1;
                    }
                    other => {
                        let (elems, _) = cx.flatten_soft_vec_params(other);
                        ir_idx += elems.len();
                    }
                }
            }
            PassMode::Pair(_, _) => {
                if let BackendRepr::ScalarPair { a, b, .. } = arg.layout.backend_repr {
                    record(&mut out, ir_idx, a);
                    record(&mut out, ir_idx + 1, b);
                }
                ir_idx += 2;
            }
            #[cfg(wz_rustc_1_101_plus)]
            PassMode::IndirectUnsized { .. } => {
                ir_idx += 2;
            }
            PassMode::Indirect { .. } => {
                ir_idx += 1;
            }
            #[cfg(wz_rustc_1_100_plus)]
            PassMode::Cast {
                pad_i32_count,
                cast,
            } => {
                let (units, _, _, _) = decompose_cast_target(cast, ptr_bytes);
                ir_idx += usize::from(*pad_i32_count) + units.len();
            }
            #[cfg(not(wz_rustc_1_100_plus))]
            PassMode::Cast { pad_i32, cast } => {
                let (units, _, _, _) = decompose_cast_target(cast, ptr_bytes);
                ir_idx += usize::from(*pad_i32) + units.len();
            }
        }
    }
    out
}

/// Applies computed `param_deref` and integer `param_ranges` metadata onto `f`.
pub fn apply_param_deref_and_ranges(
    f: &mut wz_ir::Function,
    param_deref: &[(u32, u32, u32)],
    param_ranges: &[(u32, wz_ir::ValueRange)],
) {
    for &(param_idx, bytes, align) in param_deref {
        f.set_param_deref(param_idx, bytes, align);
    }
    for &(param_idx, vr) in param_ranges {
        if let Some(&vid) = f.params.get(param_idx as usize) {
            f.set_value_range(vid, vr);
        }
    }
}

/// Defense-in-depth per-IR-parameter mask indicating non-`SRet` pointer parameters whose
/// Rust pointee is `!Freeze` (e.g. `&Cell<T>`, `&UnsafeCell<T>`, `&[Cell<T>]`, or newtype
/// ADTs wrapping interior-mutable pointers) and therefore MUST NOT receive `ValueFlags::NO_ALIAS`.
pub fn compute_noalias_blocked_params<'tcx>(
    cx: &WzCodegenCx<'tcx>,
    fn_abi: &FnAbi<'tcx, Ty<'tcx>>,
    sig_def: &WzFnSigDef,
) -> Vec<bool> {
    let mut blocked = vec![false; sig_def.ir_sig.params.len()];
    let mut ir_idx: usize = match &fn_abi.ret.mode {
        PassMode::Ignore | PassMode::Pair(_, _) => 0,
        #[cfg(wz_rustc_1_101_plus)]
        PassMode::IndirectUnsized { .. } => 0,
        PassMode::Indirect { .. } => 1,
        PassMode::Direct(_) | PassMode::Cast { .. } => usize::from(sig_def.synthetic_sret),
    };
    let ptr_bytes = cx.target.pointer_bytes() as u32;
    let mark = |blocked: &mut [bool], idx: usize, flag: bool| {
        if flag
            && idx < blocked.len()
            && sig_def.ir_sig.params[idx] == TypeId::PTR
            && !matches!(sig_def.ir_sig.param_attr(idx).kind, wz_ir::ParamKind::SRet)
        {
            blocked[idx] = true;
        }
    };

    for (arg_i, arg) in fn_abi.args.iter().enumerate() {
        if fn_abi.c_variadic && arg_i >= fn_abi.fixed_count as usize {
            break;
        }
        match &arg.mode {
            PassMode::Ignore => {}
            PassMode::Direct(_) => {
                let wz_ty = cx.immediate_backend_type(arg.layout);
                let is_unfreeze = ty_contains_unfreeze_pointee(cx, arg.layout.ty, 0);
                match wz_ty {
                    WzType::Ir(_) => {
                        mark(&mut blocked, ir_idx, is_unfreeze);
                        ir_idx += 1;
                    }
                    other => {
                        let (elems, _) = cx.flatten_soft_vec_params(other);
                        for off in 0..elems.len() {
                            mark(&mut blocked, ir_idx + off, is_unfreeze);
                        }
                        ir_idx += elems.len();
                    }
                }
            }
            PassMode::Pair(_, _) => {
                let (b0, b1) = pair_noalias_blocked(cx, arg.layout.ty);
                mark(&mut blocked, ir_idx, b0);
                mark(&mut blocked, ir_idx + 1, b1);
                ir_idx += 2;
            }
            #[cfg(wz_rustc_1_101_plus)]
            PassMode::IndirectUnsized { .. } => {
                let is_unfreeze = !arg.layout.ty.is_freeze(cx.tcx, cx.typing_env());
                mark(&mut blocked, ir_idx, is_unfreeze);
                ir_idx += 2;
            }
            PassMode::Indirect { .. } => {
                let is_unfreeze = !arg.layout.ty.is_freeze(cx.tcx, cx.typing_env());
                mark(&mut blocked, ir_idx, is_unfreeze);
                ir_idx += 1;
            }
            #[cfg(wz_rustc_1_100_plus)]
            PassMode::Cast {
                pad_i32_count,
                cast,
            } => {
                let (units, _, _, _) = decompose_cast_target(cast, ptr_bytes);
                ir_idx += usize::from(*pad_i32_count) + units.len();
            }
            #[cfg(not(wz_rustc_1_100_plus))]
            PassMode::Cast { pad_i32, cast } => {
                let (units, _, _, _) = decompose_cast_target(cast, ptr_bytes);
                ir_idx += usize::from(*pad_i32) + units.len();
            }
        }
    }
    blocked
}

/// Applies `NO_ALIAS` / `NON_NULL` / `READ_ONLY` value flags onto IR parameters from `param_abis`.
pub fn apply_param_value_flags(
    f: &mut wz_ir::Function,
    param_abis: &[ParamAbi],
    blocked_noalias: &[bool],
) {
    let mut ir_idx = 0usize;
    for pabi in param_abis {
        match pabi {
            ParamAbi::SRet { .. } => {
                if let Some(&vid) = f.params.get(ir_idx) {
                    let flags = &mut f.values[vid.index()].flags;
                    *flags = flags
                        .union(wz_ir::ValueFlags::NO_ALIAS)
                        .union(wz_ir::ValueFlags::NON_NULL);
                }
                ir_idx += 1;
            }
            ParamAbi::Direct {
                ir_ty,
                nonnull,
                noalias,
                readonly,
                ..
            } => {
                if *ir_ty == TypeId::PTR
                    && let Some(&vid) = f.params.get(ir_idx)
                {
                    let flags = &mut f.values[vid.index()].flags;
                    if *noalias && !blocked_noalias.get(ir_idx).copied().unwrap_or(false) {
                        *flags = flags.union(wz_ir::ValueFlags::NO_ALIAS);
                    }
                    if *nonnull {
                        *flags = flags.union(wz_ir::ValueFlags::NON_NULL);
                    }
                    if *readonly {
                        *flags = flags.union(wz_ir::ValueFlags::READ_ONLY);
                    }
                }
                ir_idx += 1;
            }
            ParamAbi::ByVal {
                noalias, readonly, ..
            } => {
                if let Some(&vid) = f.params.get(ir_idx) {
                    let flags = &mut f.values[vid.index()].flags;
                    *flags = flags.union(wz_ir::ValueFlags::NON_NULL);
                    if *noalias && !blocked_noalias.get(ir_idx).copied().unwrap_or(false) {
                        *flags = flags.union(wz_ir::ValueFlags::NO_ALIAS);
                    }
                    if *readonly {
                        *flags = flags.union(wz_ir::ValueFlags::READ_ONLY);
                    }
                }
                ir_idx += 1;
            }
            ParamAbi::Cast { units, .. } => {
                ir_idx += units.len();
            }
        }
    }
}

/// Resolves an explicit `#[link(wasm_import_module = "...")]` module name for a
/// foreign function `DefId` (e.g. `"wasi_snapshot_preview1"` for WASI imports),
/// returning `None` when the default `"env"` module applies.
pub fn wasm_import_module_for_def_id<'tcx>(
    tcx: ty::TyCtxt<'tcx>,
    def_id: rustc_hir::def_id::DefId,
) -> Option<String> {
    if !tcx.is_foreign_item(def_id) {
        return None;
    }
    tcx.wasm_import_module_map(def_id.krate)
        .get(&def_id)
        .cloned()
}

/// Propagates any `#[link(wasm_import_module = "...")]` attribute from `def_id`
/// onto `extern_func.import_module`.
pub fn apply_wasm_import_module<'tcx>(
    tcx: ty::TyCtxt<'tcx>,
    def_id: rustc_hir::def_id::DefId,
    extern_func: &mut wz_ir::ExternFunc,
) {
    if extern_func.import_module.is_none() {
        extern_func.import_module = wasm_import_module_for_def_id(tcx, def_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_param_abi_blocks_noalias_for_unfreeze_and_non_ptr_params() {
        let mut attrs = ArgAttributes::new();
        attrs.set(ArgAttribute::NoAlias);
        attrs.set(ArgAttribute::NonNull);

        // Freeze pointer param keeps `noalias` and `nonnull`.
        let freeze_ptr = direct_param_abi(TypeId::PTR, &attrs, false);
        assert!(matches!(
            freeze_ptr,
            ParamAbi::Direct {
                ir_ty: TypeId::PTR,
                noalias: true,
                nonnull: true,
                ..
            }
        ));

        // `!Freeze` pointee (`&Cell<T>` / `&UnsafeCell<T>`) MUST clear `noalias` while keeping `nonnull`.
        let unfreeze_ptr = direct_param_abi(TypeId::PTR, &attrs, true);
        assert!(matches!(
            unfreeze_ptr,
            ParamAbi::Direct {
                ir_ty: TypeId::PTR,
                noalias: false,
                nonnull: true,
                ..
            }
        ));

        // Non-pointer scalars never receive `noalias`.
        let scalar = direct_param_abi(TypeId::I64, &attrs, false);
        assert!(matches!(
            scalar,
            ParamAbi::Direct {
                ir_ty: TypeId::I64,
                noalias: false,
                ..
            }
        ));
    }

    #[test]
    fn apply_param_value_flags_propagates_byval_noalias_and_readonly() {
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR, TypeId::PTR],
            vec![],
            wz_target::CallingConv::Rust,
        );
        let meta = wz_ir::FunctionMeta::new(wz_target::CpuFeatures::X86_64(
            wz_target::X86_64Features::baseline(),
        ));
        let mut f = wz_ir::Function::new(wz_ir::FuncId::new(0), "byval_flags", sig, meta);
        let param_abis = vec![
            ParamAbi::ByVal {
                size: 32,
                align: 8,
                on_stack: false,
                noalias: true,
                readonly: true,
            },
            ParamAbi::ByVal {
                size: 32,
                align: 8,
                on_stack: false,
                noalias: true,
                readonly: false,
            },
            ParamAbi::ByVal {
                size: 32,
                align: 8,
                on_stack: false,
                noalias: false,
                readonly: false,
            },
        ];
        // Param 1 is blocked by `!Freeze` (`blocked_noalias[1] == true`).
        apply_param_value_flags(&mut f, &param_abis, &[false, true, false]);

        let f0 = f.values[f.params[0].index()].flags;
        let f1 = f.values[f.params[1].index()].flags;
        let f2 = f.values[f.params[2].index()].flags;
        assert!(f0.contains(wz_ir::ValueFlags::NON_NULL));
        assert!(f0.contains(wz_ir::ValueFlags::NO_ALIAS));
        assert!(f0.contains(wz_ir::ValueFlags::READ_ONLY));
        assert!(f1.contains(wz_ir::ValueFlags::NON_NULL));
        assert!(!f1.contains(wz_ir::ValueFlags::NO_ALIAS));
        assert!(f2.contains(wz_ir::ValueFlags::NON_NULL));
        assert!(!f2.contains(wz_ir::ValueFlags::NO_ALIAS));
    }
}
