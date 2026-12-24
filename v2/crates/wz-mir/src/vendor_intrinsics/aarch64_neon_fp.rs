//! Table-driven lowering for AArch64 NEON floating-point, FP16, complex,
//! FP↔Int rounding, fixed-point, FP8 scale, and JS conversion
//! `llvm.aarch64.*` intrinsics.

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
    if llvm_name == "llvm.aarch64.fjcvtzs"
        || matches!(
            llvm_name,
            "llvm.aarch64.frint32x.f64"
                | "llvm.aarch64.frint32z.f64"
                | "llvm.aarch64.frint64x.f64"
                | "llvm.aarch64.frint64z.f64"
        )
    {
        return true;
    }
    let Some(rest) = llvm_name.strip_prefix("llvm.aarch64.neon.") else {
        return false;
    };
    if rest.starts_with("fp8.fscale.") || rest == "fcvtxn.v2f32.v2f64" {
        return true;
    }
    let Some((op, _)) = rest.split_once('.') else {
        return false;
    };
    matches!(
        op,
        "fabd"
            | "facge"
            | "facgt"
            | "fmulx"
            | "fmax"
            | "fmin"
            | "fmaxnm"
            | "fminnm"
            | "faddp"
            | "fmaxp"
            | "fminp"
            | "fmaxnmp"
            | "fminnmp"
            | "frecps"
            | "frsqrts"
            | "famax"
            | "famin"
            | "frecpe"
            | "frsqrte"
            | "frecpx"
            | "frint32x"
            | "frint32z"
            | "frint64x"
            | "frint64z"
            | "faddv"
            | "fmaxv"
            | "fminv"
            | "fmaxnmv"
            | "fminnmv"
            | "fcvtas"
            | "fcvtau"
            | "fcvtms"
            | "fcvtmu"
            | "fcvtns"
            | "fcvtnu"
            | "fcvtps"
            | "fcvtpu"
            | "vcvtfp2fxs"
            | "vcvtfp2fxu"
            | "vcvtfxs2fp"
            | "vcvtfxu2fp"
            | "fmlal"
            | "fmlal2"
            | "fmlsl"
            | "fmlsl2"
            | "vcadd"
            | "vcmla"
    )
}

/// Lowers NEON FP / FP16 / Complex / Fixed-point / Rounding intrinsics.
pub(super) fn try_lower<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    // Scalar `fjcvtzs` & `frint{32,64}{x,z}.f64`
    if llvm_name == "llvm.aarch64.fjcvtzs" && args.len() == 1 {
        let a = read_asm_val(bx, args[0], TypeId::F64);
        let res = emit_fixed_asm(
            bx,
            "fjcvtzs w0, d1".to_owned(),
            vec![
                AsmOperandKind::LateOut {
                    constraint: "x0".to_owned(),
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
    if let Some(op) = llvm_name
        .strip_prefix("llvm.aarch64.")
        .and_then(|r| r.strip_suffix(".f64"))
        && matches!(op, "frint32x" | "frint32z" | "frint64x" | "frint64z")
        && args.len() == 1
    {
        let a = read_asm_val(bx, args[0], TypeId::F64);
        let res = emit_fixed_asm(
            bx,
            format!("{op} d0, d1"),
            vec![
                AsmOperandKind::LateOut {
                    constraint: "v0".to_owned(),
                    ty: TypeId::F64,
                },
                AsmOperandKind::In {
                    constraint: "v1".to_owned(),
                    value: a,
                },
            ],
            TypeId::F64,
            pure_opts(),
        )?;
        return Some(wrap_asm_ret(bx, res, TypeId::F64, ret_ty));
    }

    let rest = llvm_name.strip_prefix("llvm.aarch64.neon.")?;

    // FP8 `fscale`
    if let Some(suf) = rest.strip_prefix("fp8.fscale.")
        && args.len() == 2
    {
        let shape = parse_neon_vec_suffix(suf)?;
        let int_ty = match suf {
            "v4f16" | "v2f32" => TypeId::I64,
            "v8f16" => TypeId::V128_I16,
            "v4f32" => TypeId::V128_I32,
            "v2f64" => TypeId::V128_I64,
            _ => return None,
        };
        let vn = read_asm_val(bx, args[0], shape.asm_ty);
        let vm = read_asm_val(bx, args[1], int_ty);
        let arr = shape.arr;
        let res = emit_fixed_asm(
            bx,
            format!("fscale v0.{arr}, v1.{arr}, v2.{arr}"),
            vec![
                AsmOperandKind::LateOut {
                    constraint: "v0".to_owned(),
                    ty: shape.asm_ty,
                },
                AsmOperandKind::In {
                    constraint: "v1".to_owned(),
                    value: vn,
                },
                AsmOperandKind::In {
                    constraint: "v2".to_owned(),
                    value: vm,
                },
            ],
            shape.asm_ty,
            pure_opts(),
        )?;
        return Some(wrap_asm_ret(bx, res, shape.asm_ty, ret_ty));
    }

    // `fcvtxn.v2f32.v2f64`
    if rest == "fcvtxn.v2f32.v2f64" && args.len() == 1 {
        let a = read_asm_val(bx, args[0], TypeId::V128_F64);
        let res = emit_fixed_asm(
            bx,
            "fcvtxn v0.2s, v1.2d".to_owned(),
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

    let (op, suffix) = rest.split_once('.')?;

    // 1. 2-arg same-type FP binary ops (`fabd`, `fmulx`, `fmax`, `fmin`, `fmaxnm`, `fminnm`,
    //    `faddp`, `fmaxp`, `fminp`, `fmaxnmp`, `fminnmp`, `frecps`, `frsqrts`, `famax`, `famin`)
    if args.len() == 2
        && matches!(
            op,
            "fabd"
                | "fmulx"
                | "fmax"
                | "fmin"
                | "fmaxnm"
                | "fminnm"
                | "faddp"
                | "fmaxp"
                | "fminp"
                | "fmaxnmp"
                | "fminnmp"
                | "frecps"
                | "frsqrts"
                | "famax"
                | "famin"
        )
    {
        return lower_fp_binop(bx, op, suffix, args, ret_ty);
    }

    // 2. 2-arg absolute FP compares (`facge`, `facgt`) -> integer mask result
    if args.len() == 2 && matches!(op, "facge" | "facgt") {
        return lower_fac_cmp(bx, op, suffix, args, ret_ty);
    }

    // 3. 1-arg FP unary ops (`frecpe`, `frsqrte`, `frecpx`, `frint32x/z`, `frint64x/z`)
    if args.len() == 1
        && matches!(
            op,
            "frecpe" | "frsqrte" | "frecpx" | "frint32x" | "frint32z" | "frint64x" | "frint64z"
        )
    {
        return lower_fp_unop(bx, op, suffix, args, ret_ty);
    }

    // 4. Across-lanes FP reductions (`faddv`, `fmaxv`, `fminv`, `fmaxnmv`, `fminnmv`)
    if args.len() == 1 && matches!(op, "faddv" | "fmaxv" | "fminv" | "fmaxnmv" | "fminnmv") {
        return lower_fp_across(bx, op, suffix, args, ret_ty);
    }

    // 5. FP->Int rounding converts (`fcvtas`, `fcvtau`, `fcvtms`, `fcvtmu`, `fcvtns`, `fcvtnu`, `fcvtps`, `fcvtpu`)
    if args.len() == 1
        && matches!(
            op,
            "fcvtas" | "fcvtau" | "fcvtms" | "fcvtmu" | "fcvtns" | "fcvtnu" | "fcvtps" | "fcvtpu"
        )
    {
        return lower_fcvt_int(bx, op, suffix, args, ret_ty);
    }

    // 6. Fixed-point converts (`vcvtfp2fxs`, `vcvtfp2fxu`, `vcvtfxs2fp`, `vcvtfxu2fp`)
    if args.len() == 2
        && matches!(
            op,
            "vcvtfp2fxs" | "vcvtfp2fxu" | "vcvtfxs2fp" | "vcvtfxu2fp"
        )
    {
        return lower_fixed_point_cvt(bx, op, suffix, args, ret_ty);
    }

    // 7. FP16 widening FMA (`fmlal`, `fmlal2`, `fmlsl`, `fmlsl2`)
    if args.len() == 3 && matches!(op, "fmlal" | "fmlal2" | "fmlsl" | "fmlsl2") {
        let (dst_arr, src_arr, acc_ty, in_ty) = match suffix {
            "v2f32.v4f16" => ("2s", "2h", TypeId::I64, TypeId::I64),
            "v4f32.v8f16" => ("4s", "4h", TypeId::V128_F32, TypeId::V128_I16),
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

    // 8. Complex FP (`vcadd`, `vcmla`)
    if op == "vcadd" && args.len() == 2 {
        let (rot_s, vec_s) = suffix.split_once('.')?;
        let rot = rot_s.strip_prefix("rot")?;
        let shape = parse_neon_vec_suffix(vec_s)?;
        let a = read_asm_val(bx, args[0], shape.asm_ty);
        let b = read_asm_val(bx, args[1], shape.asm_ty);
        let arr = shape.arr;
        let res = emit_fixed_asm(
            bx,
            format!("fcadd v0.{arr}, v1.{arr}, v2.{arr}, #{rot}"),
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
        return Some(wrap_asm_ret(bx, res, shape.asm_ty, ret_ty));
    }
    if op == "vcmla" && args.len() == 3 {
        let (rot_s, vec_s) = suffix.split_once('.')?;
        let rot = rot_s.strip_prefix("rot")?;
        let shape = parse_neon_vec_suffix(vec_s)?;
        let acc = read_asm_val(bx, args[0], shape.asm_ty);
        let a = read_asm_val(bx, args[1], shape.asm_ty);
        let b = read_asm_val(bx, args[2], shape.asm_ty);
        let arr = shape.arr;
        let res = emit_fixed_asm(
            bx,
            format!("fcmla v0.{arr}, v1.{arr}, v2.{arr}, #{rot}"),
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

    None
}

fn lower_fp_binop<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    op: &str,
    suffix: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    let (tmpl, ty) = match suffix {
        "f16" => (format!("{op} h0, h1, h2"), TypeId::F16),
        "f32" => (format!("{op} s0, s1, s2"), TypeId::F32),
        "f64" => (format!("{op} d0, d1, d2"), TypeId::F64),
        "v1f64" => (format!("{op} d0, d1, d2"), TypeId::I64),
        _ => {
            let shape = parse_neon_vec_suffix(suffix)?;
            (
                format!("{op} v0.{}, v1.{}, v2.{}", shape.arr, shape.arr, shape.arr),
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
    Some(wrap_asm_ret(bx, res, ty, ret_ty))
}

fn lower_fac_cmp<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    op: &str,
    suffix: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    let (tmpl, in_ty, out_ty) = match suffix {
        "i32.f16" => (format!("{op} h0, h1, h2"), TypeId::F16, TypeId::I16),
        "i32.f32" => (format!("{op} s0, s1, s2"), TypeId::F32, TypeId::I32),
        "i64.f64" => (format!("{op} d0, d1, d2"), TypeId::F64, TypeId::I64),
        "v1i64.v1f64" => (format!("{op} d0, d1, d2"), TypeId::I64, TypeId::I64),
        "v4i16.v4f16" => (format!("{op} v0.4h, v1.4h, v2.4h"), TypeId::I64, TypeId::I64),
        "v8i16.v8f16" => (
            format!("{op} v0.8h, v1.8h, v2.8h"),
            TypeId::V128_I16,
            TypeId::V128_I16,
        ),
        "v2i32.v2f32" => (format!("{op} v0.2s, v1.2s, v2.2s"), TypeId::I64, TypeId::I64),
        "v4i32.v4f32" => (
            format!("{op} v0.4s, v1.4s, v2.4s"),
            TypeId::V128_F32,
            TypeId::V128_I32,
        ),
        "v2i64.v2f64" => (
            format!("{op} v0.2d, v1.2d, v2.2d"),
            TypeId::V128_F64,
            TypeId::V128_I64,
        ),
        _ => return None,
    };
    let a = read_asm_val(bx, args[0], in_ty);
    let b = read_asm_val(bx, args[1], in_ty);
    let res = emit_fixed_asm(
        bx,
        tmpl,
        vec![
            AsmOperandKind::LateOut {
                constraint: "v0".to_owned(),
                ty: out_ty,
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
        out_ty,
        pure_opts(),
    )?;
    Some(wrap_asm_ret(bx, res, out_ty, ret_ty))
}

fn lower_fp_unop<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    op: &str,
    suffix: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    let (tmpl, ty) = match suffix {
        "f16" => (format!("{op} h0, h1"), TypeId::F16),
        "f32" => (format!("{op} s0, s1"), TypeId::F32),
        "f64" => (format!("{op} d0, d1"), TypeId::F64),
        "v1f64" => (format!("{op} d0, d1"), TypeId::I64),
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

fn lower_fp_across<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    op: &str,
    suffix: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    let pair_mnem = match op {
        "faddv" => "faddp",
        "fmaxv" => "fmaxp",
        "fminv" => "fminp",
        "fmaxnmv" => "fmaxnmp",
        "fminnmv" => "fminnmp",
        _ => return None,
    };
    let (tmpl, in_ty, out_ty, early_out) = match (op, suffix) {
        (_, "f16.v4f16") => (format!("{op} h0, v1.4h"), TypeId::I64, TypeId::F16, false),
        (_, "f16.v8f16") => (
            format!("{op} h0, v1.8h"),
            TypeId::V128_I16,
            TypeId::F16,
            false,
        ),
        (_, "f32.v2f32") => (
            format!("{pair_mnem} s0, v1.2s"),
            TypeId::I64,
            TypeId::F32,
            false,
        ),
        ("faddv", "f32.v4f32") => (
            "faddp v0.4s, v1.4s, v1.4s\nfaddp s0, v0.2s".to_owned(),
            TypeId::V128_F32,
            TypeId::F32,
            true,
        ),
        (_, "f32.v4f32") => (
            format!("{op} s0, v1.4s"),
            TypeId::V128_F32,
            TypeId::F32,
            false,
        ),
        (_, "f64.v2f64") => (
            format!("{pair_mnem} d0, v1.2d"),
            TypeId::V128_F64,
            TypeId::F64,
            false,
        ),
        _ => return None,
    };
    let a = read_asm_val(bx, args[0], in_ty);
    let out_op = if early_out {
        AsmOperandKind::Out {
            constraint: "v0".to_owned(),
            ty: out_ty,
        }
    } else {
        AsmOperandKind::LateOut {
            constraint: "v0".to_owned(),
            ty: out_ty,
        }
    };
    let res = emit_fixed_asm(
        bx,
        tmpl,
        vec![
            out_op,
            AsmOperandKind::In {
                constraint: "v1".to_owned(),
                value: a,
            },
        ],
        out_ty,
        pure_opts(),
    )?;
    Some(wrap_asm_ret(bx, res, out_ty, ret_ty))
}

fn lower_fcvt_int<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    op: &str,
    suffix: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    let (tmpl, out_constraint, in_ty, out_ty) = match suffix {
        "i16.f16" => (format!("{op} h0, h1"), "v0", TypeId::F16, TypeId::I16),
        "i32.f16" => (format!("{op} w0, h1"), "x0", TypeId::F16, TypeId::I32),
        "i64.f16" => (format!("{op} x0, h1"), "x0", TypeId::F16, TypeId::I64),
        "i32.f32" => (format!("{op} s0, s1"), "v0", TypeId::F32, TypeId::I32),
        "i64.f64" => (format!("{op} d0, d1"), "v0", TypeId::F64, TypeId::I64),
        "v1i64.v1f64" => (format!("{op} d0, d1"), "v0", TypeId::I64, TypeId::I64),
        "v4i16.v4f16" => (
            format!("{op} v0.4h, v1.4h"),
            "v0",
            TypeId::I64,
            TypeId::I64,
        ),
        "v8i16.v8f16" => (
            format!("{op} v0.8h, v1.8h"),
            "v0",
            TypeId::V128_I16,
            TypeId::V128_I16,
        ),
        "v2i32.v2f32" => (
            format!("{op} v0.2s, v1.2s"),
            "v0",
            TypeId::I64,
            TypeId::I64,
        ),
        "v4i32.v4f32" => (
            format!("{op} v0.4s, v1.4s"),
            "v0",
            TypeId::V128_F32,
            TypeId::V128_I32,
        ),
        "v2i64.v2f64" => (
            format!("{op} v0.2d, v1.2d"),
            "v0",
            TypeId::V128_F64,
            TypeId::V128_I64,
        ),
        _ => return None,
    };
    let a = read_asm_val(bx, args[0], in_ty);
    let res = emit_fixed_asm(
        bx,
        tmpl,
        vec![
            AsmOperandKind::LateOut {
                constraint: out_constraint.to_owned(),
                ty: out_ty,
            },
            AsmOperandKind::In {
                constraint: "v1".to_owned(),
                value: a,
            },
        ],
        out_ty,
        pure_opts(),
    )?;
    Some(wrap_asm_ret(bx, res, out_ty, ret_ty))
}

fn lower_fixed_point_cvt<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    op: &str,
    suffix: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    let fbits = extract_const_imm(bx, args[1])?;
    let mnem = match op {
        "vcvtfp2fxs" => "fcvtzs",
        "vcvtfp2fxu" => "fcvtzu",
        "vcvtfxs2fp" => "scvtf",
        "vcvtfxu2fp" => "ucvtf",
        _ => return None,
    };
    let (tmpl, out_c, in_c, in_ty, out_ty) = match suffix {
        // FP -> Int fixed-point
        "i32.f16" => (
            format!("{mnem} w0, h1, #{fbits}"),
            "x0",
            "v1",
            TypeId::F16,
            TypeId::I32,
        ),
        "i64.f16" => (
            format!("{mnem} x0, h1, #{fbits}"),
            "x0",
            "v1",
            TypeId::F16,
            TypeId::I64,
        ),
        "i32.f32" => (
            format!("{mnem} s0, s1, #{fbits}"),
            "v0",
            "v1",
            TypeId::F32,
            TypeId::I32,
        ),
        "i64.f64" => (
            format!("{mnem} d0, d1, #{fbits}"),
            "v0",
            "v1",
            TypeId::F64,
            TypeId::I64,
        ),
        "v1i64.v1f64" => (
            format!("{mnem} d0, d1, #{fbits}"),
            "v0",
            "v1",
            TypeId::I64,
            TypeId::I64,
        ),
        "v4i16.v4f16" => (
            format!("{mnem} v0.4h, v1.4h, #{fbits}"),
            "v0",
            "v1",
            TypeId::I64,
            TypeId::I64,
        ),
        "v8i16.v8f16" => (
            format!("{mnem} v0.8h, v1.8h, #{fbits}"),
            "v0",
            "v1",
            TypeId::V128_I16,
            TypeId::V128_I16,
        ),
        "v2i32.v2f32" => (
            format!("{mnem} v0.2s, v1.2s, #{fbits}"),
            "v0",
            "v1",
            TypeId::I64,
            TypeId::I64,
        ),
        "v4i32.v4f32" => (
            format!("{mnem} v0.4s, v1.4s, #{fbits}"),
            "v0",
            "v1",
            TypeId::V128_F32,
            TypeId::V128_I32,
        ),
        "v2i64.v2f64" => (
            format!("{mnem} v0.2d, v1.2d, #{fbits}"),
            "v0",
            "v1",
            TypeId::V128_F64,
            TypeId::V128_I64,
        ),
        // Int -> FP fixed-point
        "f16.i32" => (
            format!("{mnem} h0, w1, #{fbits}"),
            "v0",
            "x1",
            TypeId::I32,
            TypeId::F16,
        ),
        "f16.i64" => (
            format!("{mnem} h0, x1, #{fbits}"),
            "v0",
            "x1",
            TypeId::I64,
            TypeId::F16,
        ),
        "f32.i32" => (
            format!("{mnem} s0, s1, #{fbits}"),
            "v0",
            "v1",
            TypeId::I32,
            TypeId::F32,
        ),
        "f64.i64" => (
            format!("{mnem} d0, d1, #{fbits}"),
            "v0",
            "v1",
            TypeId::I64,
            TypeId::F64,
        ),
        "v1f64.v1i64" => (
            format!("{mnem} d0, d1, #{fbits}"),
            "v0",
            "v1",
            TypeId::I64,
            TypeId::I64,
        ),
        "v4f16.v4i16" => (
            format!("{mnem} v0.4h, v1.4h, #{fbits}"),
            "v0",
            "v1",
            TypeId::I64,
            TypeId::I64,
        ),
        "v8f16.v8i16" => (
            format!("{mnem} v0.8h, v1.8h, #{fbits}"),
            "v0",
            "v1",
            TypeId::V128_I16,
            TypeId::V128_I16,
        ),
        "v2f32.v2i32" => (
            format!("{mnem} v0.2s, v1.2s, #{fbits}"),
            "v0",
            "v1",
            TypeId::I64,
            TypeId::I64,
        ),
        "v4f32.v4i32" => (
            format!("{mnem} v0.4s, v1.4s, #{fbits}"),
            "v0",
            "v1",
            TypeId::V128_I32,
            TypeId::V128_F32,
        ),
        "v2f64.v2i64" => (
            format!("{mnem} v0.2d, v1.2d, #{fbits}"),
            "v0",
            "v1",
            TypeId::V128_I64,
            TypeId::V128_F64,
        ),
        _ => return None,
    };
    let a = read_asm_val(bx, args[0], in_ty);
    let res = emit_fixed_asm(
        bx,
        tmpl,
        vec![
            AsmOperandKind::LateOut {
                constraint: out_c.to_owned(),
                ty: out_ty,
            },
            AsmOperandKind::In {
                constraint: in_c.to_owned(),
                value: a,
            },
        ],
        out_ty,
        pure_opts(),
    )?;
    Some(wrap_asm_ret(bx, res, out_ty, ret_ty))
}
