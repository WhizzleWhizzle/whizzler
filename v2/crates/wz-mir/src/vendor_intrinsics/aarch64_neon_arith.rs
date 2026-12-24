//! Table-driven lowering for AArch64 NEON integer arithmetic, saturating,
//! halving, shifting, widening/narrowing, polynomial, dot-product, and
//! matrix-multiply `llvm.aarch64.neon.*` intrinsics.

use rustc_codegen_ssa::mir::operand::OperandRef;
use wz_ir::{AsmOperandKind, TypeId};

use crate::builder::WzBuilder;
use crate::repr::{WzType, WzValue};

use super::{
    emit_fixed_asm, extract_const_imm, parse_neon_vec_suffix, pure_opts, read_asm_val, wrap_asm_ret,
};

/// Returns `true` if `llvm_name` is handled by this module.
#[cfg(test)]
pub(super) fn matches(llvm_name: &str) -> bool {
    let Some(rest) = llvm_name.strip_prefix("llvm.aarch64.neon.") else {
        return false;
    };
    if rest == "abs.i64"
        || rest == "sqdmulls.scalar"
        || rest == "pmull.v8i16"
        || rest == "scalar.sqxtn.i32.i64"
        || rest == "scalar.uqxtn.i32.i64"
    {
        return true;
    }
    let Some((op, _)) = rest.split_once('.') else {
        return false;
    };
    matches!(
        op,
        "sqadd"
            | "uqadd"
            | "sqsub"
            | "uqsub"
            | "shadd"
            | "uhadd"
            | "srhadd"
            | "urhadd"
            | "shsub"
            | "uhsub"
            | "sabd"
            | "uabd"
            | "addp"
            | "smaxp"
            | "umaxp"
            | "sminp"
            | "uminp"
            | "sshl"
            | "ushl"
            | "srshl"
            | "urshl"
            | "sqshl"
            | "uqshl"
            | "sqrshl"
            | "uqrshl"
            | "sqdmulh"
            | "sqrdmulh"
            | "sqrdmlah"
            | "sqrdmlsh"
            | "pmul"
            | "raddhn"
            | "rsubhn"
            | "sqdmull"
            | "sqabs"
            | "sqneg"
            | "suqadd"
            | "usqadd"
            | "cls"
            | "urecpe"
            | "ursqrte"
            | "sqxtn"
            | "uqxtn"
            | "sqxtun"
            | "sqshlu"
            | "vsli"
            | "rshrn"
            | "sqshrn"
            | "uqshrn"
            | "sqshrun"
            | "sqrshrn"
            | "uqrshrn"
            | "sqrshrun"
            | "saddlp"
            | "uaddlp"
            | "saddlv"
            | "uaddlv"
            | "sdot"
            | "udot"
            | "usdot"
            | "smmla"
            | "ummla"
            | "usmmla"
    )
}

/// Lowers NEON integer intrinsics under `llvm.aarch64.neon.*`.
pub(super) fn try_lower<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    let rest = llvm_name.strip_prefix("llvm.aarch64.neon.")?;

    // Special exact-name scalar / widening forms
    match rest {
        "abs.i64" if args.len() == 1 => {
            let a = read_asm_val(bx, args[0], TypeId::I64);
            let res = emit_fixed_asm(
                bx,
                "abs d0, d1".to_owned(),
                vec![
                    AsmOperandKind::LateOut {
                        constraint: "v0".to_owned(),
                        ty: TypeId::I64,
                    },
                    AsmOperandKind::In {
                        constraint: "v1".to_owned(),
                        value: a,
                    },
                ],
                TypeId::I64,
                pure_opts(),
            )?;
            return Some(wrap_asm_ret(bx, res, TypeId::I64, ret_ty));
        }
        "sqdmulls.scalar" if args.len() == 2 => {
            let a = read_asm_val(bx, args[0], TypeId::I32);
            let b = read_asm_val(bx, args[1], TypeId::I32);
            let res = emit_fixed_asm(
                bx,
                "sqdmull d0, s1, s2".to_owned(),
                vec![
                    AsmOperandKind::LateOut {
                        constraint: "v0".to_owned(),
                        ty: TypeId::I64,
                    },
                    AsmOperandKind::In {
                        constraint: "v1".to_owned(),
                        value: a,
                    },
                    AsmOperandKind::In {
                        constraint: "v2".to_owned(),
                        value: b,
                    },
                ],
                TypeId::I64,
                pure_opts(),
            )?;
            return Some(wrap_asm_ret(bx, res, TypeId::I64, ret_ty));
        }
        "pmull.v8i16" if args.len() == 2 => {
            let a = read_asm_val(bx, args[0], TypeId::I64);
            let b = read_asm_val(bx, args[1], TypeId::I64);
            let res = emit_fixed_asm(
                bx,
                "pmull v0.8h, v1.8b, v2.8b".to_owned(),
                vec![
                    AsmOperandKind::LateOut {
                        constraint: "v0".to_owned(),
                        ty: TypeId::V128_I16,
                    },
                    AsmOperandKind::In {
                        constraint: "v1".to_owned(),
                        value: a,
                    },
                    AsmOperandKind::In {
                        constraint: "v2".to_owned(),
                        value: b,
                    },
                ],
                TypeId::V128_I16,
                pure_opts(),
            )?;
            return Some(wrap_asm_ret(bx, res, TypeId::V128_I16, ret_ty));
        }
        "scalar.sqxtn.i32.i64" | "scalar.uqxtn.i32.i64" if args.len() == 1 => {
            let mnem = if rest.contains("sqxtn") {
                "sqxtn"
            } else {
                "uqxtn"
            };
            let a = read_asm_val(bx, args[0], TypeId::I64);
            let res = emit_fixed_asm(
                bx,
                format!("{mnem} s0, d1"),
                vec![
                    AsmOperandKind::LateOut {
                        constraint: "v0".to_owned(),
                        ty: TypeId::I32,
                    },
                    AsmOperandKind::In {
                        constraint: "v1".to_owned(),
                        value: a,
                    },
                ],
                TypeId::I32,
                pure_opts(),
            )?;
            return Some(wrap_asm_ret(bx, res, TypeId::I32, ret_ty));
        }
        _ => {}
    }

    let (op, suffix) = rest.split_once('.')?;

    // 1. 2-arg same-type binary integer ops (vector & scalar)
    if args.len() == 2
        && matches!(
            op,
            "sqadd"
                | "uqadd"
                | "sqsub"
                | "uqsub"
                | "shadd"
                | "uhadd"
                | "srhadd"
                | "urhadd"
                | "shsub"
                | "uhsub"
                | "sabd"
                | "uabd"
                | "addp"
                | "smaxp"
                | "umaxp"
                | "sminp"
                | "uminp"
                | "sshl"
                | "ushl"
                | "srshl"
                | "urshl"
                | "sqshl"
                | "uqshl"
                | "sqrshl"
                | "uqrshl"
                | "sqdmulh"
                | "sqrdmulh"
                | "pmul"
        )
    {
        return lower_int_binop(bx, op, suffix, args, ret_ty);
    }

    // 2. 2-arg in-place saturating accumulate (`suqadd`, `usqadd`): `rd = op(rd, rn)`
    if args.len() == 2 && matches!(op, "suqadd" | "usqadd") {
        return lower_suqadd_usqadd(bx, op, suffix, args, ret_ty);
    }

    // 3. 1-arg same-type unary integer ops (`sqabs`, `sqneg`, `cls`, `urecpe`, `ursqrte`)
    if args.len() == 1 && matches!(op, "sqabs" | "sqneg" | "cls" | "urecpe" | "ursqrte") {
        return lower_int_unop(bx, op, suffix, args, ret_ty);
    }

    // 4. 3-arg rounding saturating multiply-accumulate (`sqrdmlah`, `sqrdmlsh`)
    if args.len() == 3 && matches!(op, "sqrdmlah" | "sqrdmlsh") {
        let shape = parse_neon_vec_suffix(suffix)?;
        let acc = read_asm_val(bx, args[0], shape.asm_ty);
        let a = read_asm_val(bx, args[1], shape.asm_ty);
        let b = read_asm_val(bx, args[2], shape.asm_ty);
        let arr = shape.arr;
        let res = emit_fixed_asm(
            bx,
            format!("{op} v0.{arr}, v1.{arr}, v2.{arr}"),
            vec![
                AsmOperandKind::InOut {
                    constraint: "v0".to_owned(),
                    in_value: acc,
                    out_ty: shape.asm_ty,
                },
                AsmOperandKind::In {
                    constraint: "v1".to_owned(),
                    value: a,
                },
                AsmOperandKind::In {
                    constraint: "v2".to_owned(),
                    value: b,
                },
            ],
            shape.asm_ty,
            pure_opts(),
        )?;
        return Some(wrap_asm_ret(bx, res, shape.asm_ty, ret_ty));
    }

    // 5. 2-arg narrowing (`raddhn`, `rsubhn`) and widening (`sqdmull`)
    if args.len() == 2 && matches!(op, "raddhn" | "rsubhn") {
        let (dst_arr, src_arr, src_ty) = match suffix {
            "v8i8" => ("8b", "8h", TypeId::V128_I16),
            "v4i16" => ("4h", "4s", TypeId::V128_I32),
            "v2i32" => ("2s", "2d", TypeId::V128_I64),
            _ => return None,
        };
        let a = read_asm_val(bx, args[0], src_ty);
        let b = read_asm_val(bx, args[1], src_ty);
        let res = emit_fixed_asm(
            bx,
            format!("{op} v0.{dst_arr}, v1.{src_arr}, v2.{src_arr}"),
            vec![
                AsmOperandKind::LateOut {
                    constraint: "v0".to_owned(),
                    ty: TypeId::I64,
                },
                AsmOperandKind::In {
                    constraint: "v1".to_owned(),
                    value: a,
                },
                AsmOperandKind::In {
                    constraint: "v2".to_owned(),
                    value: b,
                },
            ],
            TypeId::I64,
            pure_opts(),
        )?;
        return Some(wrap_asm_ret(bx, res, TypeId::I64, ret_ty));
    }
    if args.len() == 2 && op == "sqdmull" {
        let (dst_arr, src_arr, dst_ty) = match suffix {
            "v4i32" => ("4s", "4h", TypeId::V128_I32),
            "v2i64" => ("2d", "2s", TypeId::V128_I64),
            _ => return None,
        };
        let a = read_asm_val(bx, args[0], TypeId::I64);
        let b = read_asm_val(bx, args[1], TypeId::I64);
        let res = emit_fixed_asm(
            bx,
            format!("sqdmull v0.{dst_arr}, v1.{src_arr}, v2.{src_arr}"),
            vec![
                AsmOperandKind::LateOut {
                    constraint: "v0".to_owned(),
                    ty: dst_ty,
                },
                AsmOperandKind::In {
                    constraint: "v1".to_owned(),
                    value: a,
                },
                AsmOperandKind::In {
                    constraint: "v2".to_owned(),
                    value: b,
                },
            ],
            dst_ty,
            pure_opts(),
        )?;
        return Some(wrap_asm_ret(bx, res, dst_ty, ret_ty));
    }

    // 6. 1-arg narrowing (`sqxtn`, `uqxtn`, `sqxtun`)
    if args.len() == 1 && matches!(op, "sqxtn" | "uqxtn" | "sqxtun") {
        let (dst_arr, src_arr, src_ty) = match suffix {
            "v8i8" => ("8b", "8h", TypeId::V128_I16),
            "v4i16" => ("4h", "4s", TypeId::V128_I32),
            "v2i32" => ("2s", "2d", TypeId::V128_I64),
            _ => return None,
        };
        let a = read_asm_val(bx, args[0], src_ty);
        let res = emit_fixed_asm(
            bx,
            format!("{op} v0.{dst_arr}, v1.{src_arr}"),
            vec![
                AsmOperandKind::LateOut {
                    constraint: "v0".to_owned(),
                    ty: TypeId::I64,
                },
                AsmOperandKind::In {
                    constraint: "v1".to_owned(),
                    value: a,
                },
            ],
            TypeId::I64,
            pure_opts(),
        )?;
        return Some(wrap_asm_ret(bx, res, TypeId::I64, ret_ty));
    }

    // 7. Shift-by-immediate: `sqshlu`, `vsli`, `rshrn`, `sqshrn`, `uqshrn`, `sqshrun`, `sqrshrn`, `uqrshrn`, `sqrshrun`
    if op == "sqshlu" && args.len() == 2 {
        let shape = parse_neon_vec_suffix(suffix)?;
        let n = extract_const_imm(bx, args[1])?;
        let a = read_asm_val(bx, args[0], shape.asm_ty);
        let tmpl = if shape.arr == "1d" {
            format!("sqshlu d0, d1, #{n}")
        } else {
            format!("sqshlu v0.{}, v1.{}, #{n}", shape.arr, shape.arr)
        };
        let res = emit_fixed_asm(
            bx,
            tmpl,
            vec![
                AsmOperandKind::LateOut {
                    constraint: "v0".to_owned(),
                    ty: shape.asm_ty,
                },
                AsmOperandKind::In {
                    constraint: "v1".to_owned(),
                    value: a,
                },
            ],
            shape.asm_ty,
            pure_opts(),
        )?;
        return Some(wrap_asm_ret(bx, res, shape.asm_ty, ret_ty));
    }
    if op == "vsli" && args.len() == 3 {
        let shape = parse_neon_vec_suffix(suffix)?;
        let n = extract_const_imm(bx, args[2])?;
        let dst_in = read_asm_val(bx, args[0], shape.asm_ty);
        let src = read_asm_val(bx, args[1], shape.asm_ty);
        let tmpl = if shape.arr == "1d" {
            format!("sli d0, d1, #{n}")
        } else {
            format!("sli v0.{}, v1.{}, #{n}", shape.arr, shape.arr)
        };
        let res = emit_fixed_asm(
            bx,
            tmpl,
            vec![
                AsmOperandKind::InOut {
                    constraint: "v0".to_owned(),
                    in_value: dst_in,
                    out_ty: shape.asm_ty,
                },
                AsmOperandKind::In {
                    constraint: "v1".to_owned(),
                    value: src,
                },
            ],
            shape.asm_ty,
            pure_opts(),
        )?;
        return Some(wrap_asm_ret(bx, res, shape.asm_ty, ret_ty));
    }
    if args.len() == 2
        && matches!(
            op,
            "rshrn" | "sqshrn" | "uqshrn" | "sqshrun" | "sqrshrn" | "uqrshrn" | "sqrshrun"
        )
    {
        let n = extract_const_imm(bx, args[1])?;
        if suffix == "i32" {
            let a = read_asm_val(bx, args[0], TypeId::I64);
            let res = emit_fixed_asm(
                bx,
                format!("{op} s0, d1, #{n}"),
                vec![
                    AsmOperandKind::LateOut {
                        constraint: "v0".to_owned(),
                        ty: TypeId::I32,
                    },
                    AsmOperandKind::In {
                        constraint: "v1".to_owned(),
                        value: a,
                    },
                ],
                TypeId::I32,
                pure_opts(),
            )?;
            return Some(wrap_asm_ret(bx, res, TypeId::I32, ret_ty));
        }
        let (dst_arr, src_arr, src_ty) = match suffix {
            "v8i8" => ("8b", "8h", TypeId::V128_I16),
            "v4i16" => ("4h", "4s", TypeId::V128_I32),
            "v2i32" => ("2s", "2d", TypeId::V128_I64),
            _ => return None,
        };
        let a = read_asm_val(bx, args[0], src_ty);
        let res = emit_fixed_asm(
            bx,
            format!("{op} v0.{dst_arr}, v1.{src_arr}, #{n}"),
            vec![
                AsmOperandKind::LateOut {
                    constraint: "v0".to_owned(),
                    ty: TypeId::I64,
                },
                AsmOperandKind::In {
                    constraint: "v1".to_owned(),
                    value: a,
                },
            ],
            TypeId::I64,
            pure_opts(),
        )?;
        return Some(wrap_asm_ret(bx, res, TypeId::I64, ret_ty));
    }

    // 8. Pairwise/across widening add (`saddlp`, `uaddlp`, `saddlv`, `uaddlv`)
    if args.len() == 1 && matches!(op, "saddlp" | "uaddlp") {
        let (dst_s, src_s) = suffix.split_once('.')?;
        let dst_shape = parse_neon_vec_suffix(dst_s)?;
        let src_shape = parse_neon_vec_suffix(src_s)?;
        let a = read_asm_val(bx, args[0], src_shape.asm_ty);
        let res = emit_fixed_asm(
            bx,
            format!("{op} v0.{}, v1.{}", dst_shape.arr, src_shape.arr),
            vec![
                AsmOperandKind::LateOut {
                    constraint: "v0".to_owned(),
                    ty: dst_shape.asm_ty,
                },
                AsmOperandKind::In {
                    constraint: "v1".to_owned(),
                    value: a,
                },
            ],
            dst_shape.asm_ty,
            pure_opts(),
        )?;
        return Some(wrap_asm_ret(bx, res, dst_shape.asm_ty, ret_ty));
    }
    if args.len() == 1 && matches!(op, "saddlv" | "uaddlv") {
        let is_signed = op == "saddlv";
        let (_, src_s) = suffix.split_once('.')?;
        let src_shape = parse_neon_vec_suffix(src_s)?;
        let a = read_asm_val(bx, args[0], src_shape.asm_ty);
        let (tmpl, raw_ty) = match src_s {
            "v8i8" => (format!("{op} h0, v1.8b"), TypeId::I16),
            "v16i8" => (format!("{op} h0, v1.16b"), TypeId::I16),
            "v4i16" => (format!("{op} s0, v1.4h"), TypeId::I32),
            "v8i16" => (format!("{op} s0, v1.8h"), TypeId::I32),
            "v4i32" => (format!("{op} d0, v1.4s"), TypeId::I64),
            "v2i32" => {
                let lp = if is_signed { "saddlp" } else { "uaddlp" };
                (format!("{lp} v0.1d, v1.2s"), TypeId::I64)
            }
            _ => return None,
        };
        let raw = emit_fixed_asm(
            bx,
            tmpl,
            vec![
                AsmOperandKind::LateOut {
                    constraint: "v0".to_owned(),
                    ty: raw_ty,
                },
                AsmOperandKind::In {
                    constraint: "v1".to_owned(),
                    value: a,
                },
            ],
            raw_ty,
            pure_opts(),
        )?;
        if let WzType::Ir(dst_ir) = ret_ty
            && dst_ir.is_int()
        {
            let ext = bx.coerce_int_width(raw, raw_ty, dst_ir, is_signed);
            return Some(bx.ssa(ext, dst_ir));
        }
        return Some(wrap_asm_ret(bx, raw, raw_ty, ret_ty));
    }

    // 9. Dot product & matrix multiply (`sdot`, `udot`, `usdot`, `smmla`, `ummla`, `usmmla`)
    if args.len() == 3 && matches!(op, "sdot" | "udot" | "usdot" | "smmla" | "ummla" | "usmmla") {
        let (dst_arr, src_arr, acc_ty, in_ty) = match suffix {
            "v2i32.v8i8" => ("2s", "8b", TypeId::I64, TypeId::I64),
            "v4i32.v16i8" => ("4s", "16b", TypeId::V128_I32, TypeId::V128_I8),
            _ => return None,
        };
        let acc = read_asm_val(bx, args[0], acc_ty);
        let a = read_asm_val(bx, args[1], in_ty);
        let b = read_asm_val(bx, args[2], in_ty);
        let res = emit_fixed_asm(
            bx,
            format!("{op} v0.{dst_arr}, v1.{src_arr}, v2.{src_arr}"),
            vec![
                AsmOperandKind::InOut {
                    constraint: "v0".to_owned(),
                    in_value: acc,
                    out_ty: acc_ty,
                },
                AsmOperandKind::In {
                    constraint: "v1".to_owned(),
                    value: a,
                },
                AsmOperandKind::In {
                    constraint: "v2".to_owned(),
                    value: b,
                },
            ],
            acc_ty,
            pure_opts(),
        )?;
        return Some(wrap_asm_ret(bx, res, acc_ty, ret_ty));
    }

    None
}

fn lower_int_binop<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    op: &str,
    suffix: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    if let Some((reg_prefix, ty)) = match suffix {
        "i32" => Some(("s", TypeId::I32)),
        "i64" => Some(("d", TypeId::I64)),
        _ => None,
    } {
        let a = read_asm_val(bx, args[0], ty);
        let b = read_asm_val(bx, args[1], ty);
        let res = emit_fixed_asm(
            bx,
            format!("{op} {reg_prefix}0, {reg_prefix}1, {reg_prefix}2"),
            vec![
                AsmOperandKind::LateOut {
                    constraint: "v0".to_owned(),
                    ty,
                },
                AsmOperandKind::In {
                    constraint: "v1".to_owned(),
                    value: a,
                },
                AsmOperandKind::In {
                    constraint: "v2".to_owned(),
                    value: b,
                },
            ],
            ty,
            pure_opts(),
        )?;
        return Some(wrap_asm_ret(bx, res, ty, ret_ty));
    }
    let shape = parse_neon_vec_suffix(suffix)?;
    let a = read_asm_val(bx, args[0], shape.asm_ty);
    let b = read_asm_val(bx, args[1], shape.asm_ty);
    let tmpl = if shape.arr == "1d" {
        format!("{op} d0, d1, d2")
    } else {
        format!("{op} v0.{}, v1.{}, v2.{}", shape.arr, shape.arr, shape.arr)
    };
    let res = emit_fixed_asm(
        bx,
        tmpl,
        vec![
            AsmOperandKind::LateOut {
                constraint: "v0".to_owned(),
                ty: shape.asm_ty,
            },
            AsmOperandKind::In {
                constraint: "v1".to_owned(),
                value: a,
            },
            AsmOperandKind::In {
                constraint: "v2".to_owned(),
                value: b,
            },
        ],
        shape.asm_ty,
        pure_opts(),
    )?;
    Some(wrap_asm_ret(bx, res, shape.asm_ty, ret_ty))
}

fn lower_suqadd_usqadd<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    op: &str,
    suffix: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    let (tmpl, ty) = match suffix {
        "i32" => (format!("{op} s0, s1"), TypeId::I32),
        "i64" | "v1i64" => (format!("{op} d0, d1"), TypeId::I64),
        _ => {
            let shape = parse_neon_vec_suffix(suffix)?;
            (
                format!("{op} v0.{}, v1.{}", shape.arr, shape.arr),
                shape.asm_ty,
            )
        }
    };
    let a = read_asm_val(bx, args[0], ty);
    let b = read_asm_val(bx, args[1], ty);
    let res = emit_fixed_asm(
        bx,
        tmpl,
        vec![
            AsmOperandKind::InOut {
                constraint: "v0".to_owned(),
                in_value: a,
                out_ty: ty,
            },
            AsmOperandKind::In {
                constraint: "v1".to_owned(),
                value: b,
            },
        ],
        ty,
        pure_opts(),
    )?;
    Some(wrap_asm_ret(bx, res, ty, ret_ty))
}

fn lower_int_unop<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    op: &str,
    suffix: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    let (tmpl, ty) = match suffix {
        "i32" => (format!("{op} s0, s1"), TypeId::I32),
        "i64" | "v1i64" => (format!("{op} d0, d1"), TypeId::I64),
        _ => {
            let shape = parse_neon_vec_suffix(suffix)?;
            (
                format!("{op} v0.{}, v1.{}", shape.arr, shape.arr),
                shape.asm_ty,
            )
        }
    };
    let a = read_asm_val(bx, args[0], ty);
    let res = emit_fixed_asm(
        bx,
        tmpl,
        vec![
            AsmOperandKind::LateOut {
                constraint: "v0".to_owned(),
                ty,
            },
            AsmOperandKind::In {
                constraint: "v1".to_owned(),
                value: a,
            },
        ],
        ty,
        pure_opts(),
    )?;
    Some(wrap_asm_ret(bx, res, ty, ret_ty))
}
