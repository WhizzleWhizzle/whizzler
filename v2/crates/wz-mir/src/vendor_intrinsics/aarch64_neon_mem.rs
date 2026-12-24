//! Table-driven lowering for AArch64 NEON structure loads/stores (`ld1`–`ld4`,
//! `st1`–`st4`, `ld1r`–`ld4r`, `ld*lane`, `st*lane`) and table lookups
//! (`tbl1`–`tbl4`, `tbx1`–`tbx4`, `vluti2`, `vluti4q`).

use rustc_codegen_ssa::mir::operand::OperandRef;
use wz_ir::{AsmOperandKind, TypeId};

use crate::builder::WzBuilder;
use crate::repr::{WzType, WzValue};

use super::{
    emit_fixed_asm, emit_fixed_asm_multi, emit_fixed_asm_void, extract_const_imm, mem_read_opts,
    mem_write_opts, pack_multi_vec_ret, parse_neon_vec_suffix, pure_opts, read_asm_val,
    wrap_asm_ret,
};

/// Returns `true` if `llvm_name` is handled by this module.
#[cfg(test)]
pub(super) fn matches(llvm_name: &str) -> bool {
    let Some(rest) = llvm_name.strip_prefix("llvm.aarch64.neon.") else {
        return false;
    };
    let Some((op, _)) = rest.split_once('.') else {
        return false;
    };
    matches!(
        op,
        "ld1"
            | "ld2"
            | "ld3"
            | "ld4"
            | "ld1x2"
            | "ld1x3"
            | "ld1x4"
            | "ld1r"
            | "ld2r"
            | "ld3r"
            | "ld4r"
            | "ld1lane"
            | "ld2lane"
            | "ld3lane"
            | "ld4lane"
            | "st1"
            | "st2"
            | "st3"
            | "st4"
            | "st1x2"
            | "st1x3"
            | "st1x4"
            | "st1lane"
            | "st2lane"
            | "st3lane"
            | "st4lane"
            | "tbl1"
            | "tbl2"
            | "tbl3"
            | "tbl4"
            | "tbx1"
            | "tbx2"
            | "tbx3"
            | "tbx4"
            | "vluti2"
            | "vluti4q"
    )
}

/// Lowers NEON structure loads/stores and table lookups.
pub(super) fn try_lower<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    let rest = llvm_name.strip_prefix("llvm.aarch64.neon.")?;
    let (op, suffix) = rest.split_once('.')?;

    // 1. Table lookups: tbl1..4, tbx1..4
    if let Some(n_s) = op.strip_prefix("tbl")
        && let Ok(n) = n_s.parse::<usize>()
        && (1..=4).contains(&n)
    {
        return lower_tbl_tbx(bx, false, n, suffix, args, ret_ty);
    }
    if let Some(n_s) = op.strip_prefix("tbx")
        && let Ok(n) = n_s.parse::<usize>()
        && (1..=4).contains(&n)
    {
        return lower_tbl_tbx(bx, true, n, suffix, args, ret_ty);
    }

    // 2. FEAT_LUT: vluti2, vluti4q
    if op == "vluti2" {
        return lower_vluti2(bx, suffix, args, ret_ty);
    }
    if op == "vluti4q" {
        return lower_vluti4q(bx, suffix, args, ret_ty);
    }

    // 3. Structure loads & stores
    let vec_s = suffix.split('.').next()?;
    let shape = parse_neon_vec_suffix(vec_s)?;
    let elem_ch = match shape.elem_bits {
        8 => 'b',
        16 => 'h',
        32 => 's',
        64 => 'd',
        _ => return None,
    };

    // Multi-register load: ld2..4, ld1x2..4
    if let Some((is_ld1, n)) = match op {
        "ld1" => Some((true, 1usize)),
        "ld1x2" => Some((true, 2)),
        "ld1x3" => Some((true, 3)),
        "ld1x4" => Some((true, 4)),
        "ld2" => Some((false, 2)),
        "ld3" => Some((false, 3)),
        "ld4" => Some((false, 4)),
        _ => None,
    } && args.len() == 1
    {
        let ptr = read_asm_val(bx, args[0], TypeId::PTR);
        let mnem = if is_ld1 || shape.arr == "1d" {
            "ld1".to_owned()
        } else {
            format!("ld{n}")
        };
        let list = fmt_vlist_arr(0, n, shape.arr);
        let mut operands = Vec::with_capacity(n + 1);
        let mut out_tys = Vec::with_capacity(n);
        for i in 0..n {
            operands.push(AsmOperandKind::LateOut {
                constraint: format!("v{i}"),
                ty: shape.asm_ty,
            });
            out_tys.push(shape.asm_ty);
        }
        operands.push(AsmOperandKind::In {
            constraint: "x0".to_owned(),
            value: ptr,
        });
        let tmpl = format!("{mnem} {{{list}}}, [x0]");
        return if n == 1 {
            let v = emit_fixed_asm(bx, tmpl, operands, shape.asm_ty, mem_read_opts())?;
            Some(wrap_asm_ret(bx, v, shape.asm_ty, ret_ty))
        } else {
            let vals = emit_fixed_asm_multi(bx, tmpl, operands, &out_tys, mem_read_opts())?;
            Some(pack_multi_vec_ret(bx, vals, shape.asm_ty, ret_ty))
        };
    }

    // Replicating load: ld1r..ld4r
    if let Some(n) = match op {
        "ld1r" => Some(1usize),
        "ld2r" => Some(2),
        "ld3r" => Some(3),
        "ld4r" => Some(4),
        _ => None,
    } && args.len() == 1
    {
        let ptr = read_asm_val(bx, args[0], TypeId::PTR);
        let list = fmt_vlist_arr(0, n, shape.arr);
        let mut operands = Vec::with_capacity(n + 1);
        let mut out_tys = Vec::with_capacity(n);
        for i in 0..n {
            operands.push(AsmOperandKind::LateOut {
                constraint: format!("v{i}"),
                ty: shape.asm_ty,
            });
            out_tys.push(shape.asm_ty);
        }
        operands.push(AsmOperandKind::In {
            constraint: "x0".to_owned(),
            value: ptr,
        });
        let tmpl = format!("ld{n}r {{{list}}}, [x0]");
        return if n == 1 {
            let v = emit_fixed_asm(bx, tmpl, operands, shape.asm_ty, mem_read_opts())?;
            Some(wrap_asm_ret(bx, v, shape.asm_ty, ret_ty))
        } else {
            let vals = emit_fixed_asm_multi(bx, tmpl, operands, &out_tys, mem_read_opts())?;
            Some(pack_multi_vec_ret(bx, vals, shape.asm_ty, ret_ty))
        };
    }

    // Lane load: ld1lane..ld4lane
    if let Some(n) = match op {
        "ld1lane" => Some(1usize),
        "ld2lane" => Some(2),
        "ld3lane" => Some(3),
        "ld4lane" => Some(4),
        _ => None,
    } && args.len() == n + 2
    {
        let lane = extract_const_imm(bx, args[n])?;
        let ptr = read_asm_val(bx, args[n + 1], TypeId::PTR);
        let list = fmt_vlist_elem(0, n, elem_ch);
        let mut operands = Vec::with_capacity(n + 1);
        let mut out_tys = Vec::with_capacity(n);
        for i in 0..n {
            let v_in = read_asm_val(bx, args[i], shape.asm_ty);
            operands.push(AsmOperandKind::InOut {
                constraint: format!("v{i}"),
                in_value: v_in,
                out_ty: shape.asm_ty,
            });
            out_tys.push(shape.asm_ty);
        }
        operands.push(AsmOperandKind::In {
            constraint: "x0".to_owned(),
            value: ptr,
        });
        let tmpl = format!("ld{n} {{{list}}}[{lane}], [x0]");
        return if n == 1 {
            let v = emit_fixed_asm(bx, tmpl, operands, shape.asm_ty, mem_read_opts())?;
            Some(wrap_asm_ret(bx, v, shape.asm_ty, ret_ty))
        } else {
            let vals = emit_fixed_asm_multi(bx, tmpl, operands, &out_tys, mem_read_opts())?;
            Some(pack_multi_vec_ret(bx, vals, shape.asm_ty, ret_ty))
        };
    }

    // Multi-register store: st1, st1x2..4, st2..4
    if let Some((is_st1, n)) = match op {
        "st1" => Some((true, 1usize)),
        "st1x2" => Some((true, 2)),
        "st1x3" => Some((true, 3)),
        "st1x4" => Some((true, 4)),
        "st2" => Some((false, 2)),
        "st3" => Some((false, 3)),
        "st4" => Some((false, 4)),
        _ => None,
    } && args.len() == n + 1
    {
        let ptr = read_asm_val(bx, args[n], TypeId::PTR);
        let mnem = if is_st1 || shape.arr == "1d" {
            "st1".to_owned()
        } else {
            format!("st{n}")
        };
        let list = fmt_vlist_arr(0, n, shape.arr);
        let mut operands = Vec::with_capacity(n + 1);
        for i in 0..n {
            let v_in = read_asm_val(bx, args[i], shape.asm_ty);
            operands.push(AsmOperandKind::In {
                constraint: format!("v{i}"),
                value: v_in,
            });
        }
        operands.push(AsmOperandKind::In {
            constraint: "x0".to_owned(),
            value: ptr,
        });
        emit_fixed_asm_void(bx, format!("{mnem} {{{list}}}, [x0]"), operands, mem_write_opts());
        return Some(WzValue::Zst);
    }

    // Lane store: st1lane..st4lane
    if let Some(n) = match op {
        "st1lane" => Some(1usize),
        "st2lane" => Some(2),
        "st3lane" => Some(3),
        "st4lane" => Some(4),
        _ => None,
    } && args.len() == n + 2
    {
        let lane = extract_const_imm(bx, args[n])?;
        let ptr = read_asm_val(bx, args[n + 1], TypeId::PTR);
        let list = fmt_vlist_elem(0, n, elem_ch);
        let mut operands = Vec::with_capacity(n + 1);
        for i in 0..n {
            let v_in = read_asm_val(bx, args[i], shape.asm_ty);
            operands.push(AsmOperandKind::In {
                constraint: format!("v{i}"),
                value: v_in,
            });
        }
        operands.push(AsmOperandKind::In {
            constraint: "x0".to_owned(),
            value: ptr,
        });
        emit_fixed_asm_void(
            bx,
            format!("st{n} {{{list}}}[{lane}], [x0]"),
            operands,
            mem_write_opts(),
        );
        return Some(WzValue::Zst);
    }

    None
}

fn fmt_vlist_arr(base_reg: usize, n: usize, arr: &str) -> String {
    (0..n)
        .map(|i| format!("v{}.{arr}", base_reg + i))
        .collect::<Vec<_>>()
        .join(", ")
}

fn fmt_vlist_elem(base_reg: usize, n: usize, elem_ch: char) -> String {
    (0..n)
        .map(|i| format!("v{}.{elem_ch}", base_reg + i))
        .collect::<Vec<_>>()
        .join(", ")
}

fn lower_tbl_tbx<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    is_tbx: bool,
    n: usize,
    suffix: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    let (arr, out_ty) = match suffix {
        "v8i8" => ("8b", TypeId::I64),
        "v16i8" => ("16b", TypeId::V128_I8),
        _ => return None,
    };
    let expected_args = if is_tbx { n + 2 } else { n + 1 };
    if args.len() != expected_args {
        return None;
    }

    let mut operands = Vec::with_capacity(n + 2);
    let tbl_start = if is_tbx {
        let def_v = read_asm_val(bx, args[0], out_ty);
        operands.push(AsmOperandKind::InOut {
            constraint: "v0".to_owned(),
            in_value: def_v,
            out_ty,
        });
        1usize
    } else {
        operands.push(AsmOperandKind::LateOut {
            constraint: "v0".to_owned(),
            ty: out_ty,
        });
        0usize
    };
    for i in 0..n {
        let t = read_asm_val(bx, args[tbl_start + i], TypeId::V128_I8);
        operands.push(AsmOperandKind::In {
            constraint: format!("v{}", 1 + i),
            value: t,
        });
    }
    let idx = read_asm_val(bx, args[tbl_start + n], out_ty);
    operands.push(AsmOperandKind::In {
        constraint: "v5".to_owned(),
        value: idx,
    });

    let mnem = if is_tbx { "tbx" } else { "tbl" };
    let list = fmt_vlist_arr(1, n, "16b");
    let res = emit_fixed_asm(
        bx,
        format!("{mnem} v0.{arr}, {{{list}}}, v5.{arr}"),
        operands,
        out_ty,
        pure_opts(),
    )?;
    Some(wrap_asm_ret(bx, res, out_ty, ret_ty))
}

fn lower_vluti2<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    suffix: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    if args.len() != 3 {
        return None;
    }
    let (kind, rest) = suffix.split_once('.')?;
    let (dst_s, tbl_s) = rest.split_once('.')?;
    let (arr, out_ty) = match dst_s {
        "v16i8" => ("16b", TypeId::V128_I8),
        "v8i16" => ("8h", TypeId::V128_I16),
        _ => return None,
    };
    let tbl_ty = parse_neon_vec_suffix(tbl_s)?.asm_ty;
    let idx_ty = match kind {
        "lane" => TypeId::I64,
        "laneq" => TypeId::V128_I8,
        _ => return None,
    };
    let lane = extract_const_imm(bx, args[2])?;
    let tbl = read_asm_val(bx, args[0], tbl_ty);
    let idx = read_asm_val(bx, args[1], idx_ty);
    let res = emit_fixed_asm(
        bx,
        format!("luti2 v0.{arr}, {{v1.{arr}}}, v2[{lane}]"),
        vec![
            AsmOperandKind::LateOut {
                constraint: "v0".to_owned(),
                ty: out_ty,
            },
            AsmOperandKind::In {
                constraint: "v1".to_owned(),
                value: tbl,
            },
            AsmOperandKind::In {
                constraint: "v2".to_owned(),
                value: idx,
            },
        ],
        out_ty,
        pure_opts(),
    )?;
    Some(wrap_asm_ret(bx, res, out_ty, ret_ty))
}

fn lower_vluti4q<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    suffix: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    let (kind, rest) = suffix.split_once('.')?;
    let idx_ty = match kind {
        "lane" => TypeId::I64,
        "laneq" => TypeId::V128_I8,
        _ => return None,
    };
    match rest {
        "v16i8" if args.len() == 3 => {
            let tbl = read_asm_val(bx, args[0], TypeId::V128_I8);
            let idx = read_asm_val(bx, args[1], idx_ty);
            let lane = extract_const_imm(bx, args[2])?;
            let res = emit_fixed_asm(
                bx,
                format!("luti4 v0.16b, {{v1.16b}}, v2[{lane}]"),
                vec![
                    AsmOperandKind::LateOut {
                        constraint: "v0".to_owned(),
                        ty: TypeId::V128_I8,
                    },
                    AsmOperandKind::In {
                        constraint: "v1".to_owned(),
                        value: tbl,
                    },
                    AsmOperandKind::In {
                        constraint: "v2".to_owned(),
                        value: idx,
                    },
                ],
                TypeId::V128_I8,
                pure_opts(),
            )?;
            Some(wrap_asm_ret(bx, res, TypeId::V128_I8, ret_ty))
        }
        "x2.v8i16" if args.len() == 4 => {
            let t0 = read_asm_val(bx, args[0], TypeId::V128_I16);
            let t1 = read_asm_val(bx, args[1], TypeId::V128_I16);
            let idx = read_asm_val(bx, args[2], idx_ty);
            let lane = extract_const_imm(bx, args[3])?;
            let res = emit_fixed_asm(
                bx,
                format!("luti4 v0.8h, {{v1.8h, v2.8h}}, v3[{lane}]"),
                vec![
                    AsmOperandKind::LateOut {
                        constraint: "v0".to_owned(),
                        ty: TypeId::V128_I16,
                    },
                    AsmOperandKind::In {
                        constraint: "v1".to_owned(),
                        value: t0,
                    },
                    AsmOperandKind::In {
                        constraint: "v2".to_owned(),
                        value: t1,
                    },
                    AsmOperandKind::In {
                        constraint: "v3".to_owned(),
                        value: idx,
                    },
                ],
                TypeId::V128_I16,
                pure_opts(),
            )?;
            Some(wrap_asm_ret(bx, res, TypeId::V128_I16, ret_ty))
        }
        _ => None,
    }
}
