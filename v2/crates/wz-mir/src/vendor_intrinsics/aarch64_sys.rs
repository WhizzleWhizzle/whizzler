//! Table-driven lowering for AArch64 SHA3, SM3, SM4 crypto extensions, MTE
//! memory-tagging intrinsics, and hardware RNG (`rndr` / `rndrrs`) intrinsics.

use rustc_codegen_ssa::mir::operand::OperandRef;
use rustc_codegen_ssa::traits::BuilderMethods;
use wz_ir::{AsmOperandKind, AsmOptions, TypeId};

use crate::builder::WzBuilder;
use crate::repr::{WzType, WzValue};

use super::{
    emit_fixed_asm, emit_fixed_asm_multi, emit_fixed_asm_void, extract_const_imm, mem_read_opts,
    mem_write_opts, pure_opts, read_asm_val, wrap_asm_ret,
};

/// Returns `true` if `llvm_name` is handled by this module.
#[cfg(test)]
pub(super) fn matches(llvm_name: &str) -> bool {
    if matches!(
        llvm_name,
        "llvm.aarch64.irg"
            | "llvm.aarch64.gmi"
            | "llvm.aarch64.ldg"
            | "llvm.aarch64.stg"
            | "llvm.aarch64.addg"
            | "llvm.aarch64.subp"
            | "llvm.aarch64.rndr"
            | "llvm.aarch64.rndrrs"
    ) {
        return true;
    }
    let Some(c) = llvm_name.strip_prefix("llvm.aarch64.crypto.") else {
        return false;
    };
    c.starts_with("bcaxs.")
        || c.starts_with("bcaxu.")
        || c.starts_with("eor3s.")
        || c.starts_with("eor3u.")
        || matches!(
            c,
            "rax1"
                | "xar"
                | "sm3ss1"
                | "sm3tt1a"
                | "sm3tt1b"
                | "sm3tt2a"
                | "sm3tt2b"
                | "sm3partw1"
                | "sm3partw2"
                | "sm4e"
                | "sm4ekey"
        )
}

/// Lowers SHA3, SM3, SM4, MTE, and RNG intrinsics.
pub(super) fn try_lower<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    if let Some(c) = llvm_name.strip_prefix("llvm.aarch64.crypto.") {
        return lower_crypto(bx, c, args, ret_ty);
    }

    match llvm_name {
        "llvm.aarch64.rndr" | "llvm.aarch64.rndrrs" if args.is_empty() => {
            let sys = if llvm_name.ends_with("rrs") {
                "rndrrs"
            } else {
                "rndr"
            };
            let rng_opts = AsmOptions {
                pure_asm: false,
                nomem: true,
                nostack: true,
                preserves_flags: false,
                ..AsmOptions::default()
            };
            let vals = emit_fixed_asm_multi(
                bx,
                format!("mrs x0, {sys}\ncset w1, eq"),
                vec![
                    AsmOperandKind::Out {
                        constraint: "x0".to_owned(),
                        ty: TypeId::I64,
                    },
                    AsmOperandKind::Out {
                        constraint: "x1".to_owned(),
                        ty: TypeId::I32,
                    },
                ],
                &[TypeId::I64, TypeId::I32],
                rng_opts,
            )?;
            let bits = bx.ssa(vals[0], TypeId::I64);
            let status_ty = match ret_ty {
                WzType::Ir(pair) => pair.pair_elements().map(|(_, b)| b).unwrap_or(TypeId::I1),
                _ => TypeId::I1,
            };
            let status_v = bx.coerce_int_width(vals[1], TypeId::I32, status_ty, false);
            let status = bx.ssa(status_v, status_ty);
            return Some(
                bx.cx()
                    .state
                    .borrow_mut()
                    .intern_agg_val(ret_ty, vec![bits, status]),
            );
        }
        "llvm.aarch64.irg" | "llvm.aarch64.gmi" | "llvm.aarch64.subp" if args.len() == 2 => {
            let mnem = llvm_name.strip_prefix("llvm.aarch64.")?;
            let (in0_ty, in1_ty, out_ty) = match mnem {
                "irg" => (TypeId::PTR, TypeId::I64, TypeId::PTR),
                "gmi" => (TypeId::PTR, TypeId::I64, TypeId::I64),
                "subp" => (TypeId::PTR, TypeId::PTR, TypeId::I64),
                _ => return None,
            };
            let a = read_asm_val(bx, args[0], in0_ty);
            let b = read_asm_val(bx, args[1], in1_ty);
            let opts = if mnem == "irg" {
                AsmOptions {
                    pure_asm: false,
                    nomem: true,
                    nostack: true,
                    preserves_flags: true,
                    ..AsmOptions::default()
                }
            } else {
                pure_opts()
            };
            let res = emit_fixed_asm(
                bx,
                format!("{mnem} x0, x1, x2"),
                vec![
                    AsmOperandKind::LateOut {
                        constraint: "x0".to_owned(),
                        ty: out_ty,
                    },
                    AsmOperandKind::In {
                        constraint: "x1".to_owned(),
                        value: a,
                    },
                    AsmOperandKind::In {
                        constraint: "x2".to_owned(),
                        value: b,
                    },
                ],
                out_ty,
                opts,
            )?;
            return Some(wrap_asm_ret(bx, res, out_ty, ret_ty));
        }
        "llvm.aarch64.ldg" if args.len() == 2 => {
            let ptr = read_asm_val(bx, args[0], TypeId::PTR);
            let tag_ptr = read_asm_val(bx, args[1], TypeId::PTR);
            let res = emit_fixed_asm(
                bx,
                "ldg x0, [x1]".to_owned(),
                vec![
                    AsmOperandKind::InOut {
                        constraint: "x0".to_owned(),
                        in_value: ptr,
                        out_ty: TypeId::PTR,
                    },
                    AsmOperandKind::In {
                        constraint: "x1".to_owned(),
                        value: tag_ptr,
                    },
                ],
                TypeId::PTR,
                mem_read_opts(),
            )?;
            return Some(wrap_asm_ret(bx, res, TypeId::PTR, ret_ty));
        }
        "llvm.aarch64.stg" if args.len() == 2 => {
            let tagged = read_asm_val(bx, args[0], TypeId::PTR);
            let addr = read_asm_val(bx, args[1], TypeId::PTR);
            emit_fixed_asm_void(
                bx,
                "stg x0, [x1]".to_owned(),
                vec![
                    AsmOperandKind::In {
                        constraint: "x0".to_owned(),
                        value: tagged,
                    },
                    AsmOperandKind::In {
                        constraint: "x1".to_owned(),
                        value: addr,
                    },
                ],
                mem_write_opts(),
            );
            return Some(WzValue::Zst);
        }
        "llvm.aarch64.addg" if args.len() == 2 => {
            let ptr = read_asm_val(bx, args[0], TypeId::PTR);
            let imm4 = extract_const_imm(bx, args[1])? & 0xf;
            let res = emit_fixed_asm(
                bx,
                format!("addg x0, x1, #0, #{imm4}"),
                vec![
                    AsmOperandKind::LateOut {
                        constraint: "x0".to_owned(),
                        ty: TypeId::PTR,
                    },
                    AsmOperandKind::In {
                        constraint: "x1".to_owned(),
                        value: ptr,
                    },
                ],
                TypeId::PTR,
                pure_opts(),
            )?;
            return Some(wrap_asm_ret(bx, res, TypeId::PTR, ret_ty));
        }
        _ => None,
    }
}

fn lower_crypto<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    op: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    if (op.starts_with("bcaxs.")
        || op.starts_with("bcaxu.")
        || op.starts_with("eor3s.")
        || op.starts_with("eor3u."))
        && args.len() == 3
    {
        let mnem = if op.starts_with("bcax") {
            "bcax"
        } else {
            "eor3"
        };
        let a = read_asm_val(bx, args[0], TypeId::V128_I8);
        let b = read_asm_val(bx, args[1], TypeId::V128_I8);
        let c = read_asm_val(bx, args[2], TypeId::V128_I8);
        let res = emit_fixed_asm(
            bx,
            format!("{mnem} v0.16b, v1.16b, v2.16b, v3.16b"),
            vec![
                AsmOperandKind::LateOut {
                    constraint: "v0".to_owned(),
                    ty: TypeId::V128_I8,
                },
                AsmOperandKind::In {
                    constraint: "v1".to_owned(),
                    value: a,
                },
                AsmOperandKind::In {
                    constraint: "v2".to_owned(),
                    value: b,
                },
                AsmOperandKind::In {
                    constraint: "v3".to_owned(),
                    value: c,
                },
            ],
            TypeId::V128_I8,
            pure_opts(),
        )?;
        return Some(wrap_asm_ret(bx, res, TypeId::V128_I8, ret_ty));
    }

    match op {
        "rax1" if args.len() == 2 => {
            let a = read_asm_val(bx, args[0], TypeId::V128_I64);
            let b = read_asm_val(bx, args[1], TypeId::V128_I64);
            let res = emit_fixed_asm(
                bx,
                "rax1 v0.2d, v1.2d, v2.2d".to_owned(),
                vec![
                    AsmOperandKind::LateOut {
                        constraint: "v0".to_owned(),
                        ty: TypeId::V128_I64,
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
                TypeId::V128_I64,
                pure_opts(),
            )?;
            Some(wrap_asm_ret(bx, res, TypeId::V128_I64, ret_ty))
        }
        "xar" if args.len() == 3 => {
            let a = read_asm_val(bx, args[0], TypeId::V128_I64);
            let b = read_asm_val(bx, args[1], TypeId::V128_I64);
            let imm6 = extract_const_imm(bx, args[2])?;
            let res = emit_fixed_asm(
                bx,
                format!("xar v0.2d, v1.2d, v2.2d, #{imm6}"),
                vec![
                    AsmOperandKind::LateOut {
                        constraint: "v0".to_owned(),
                        ty: TypeId::V128_I64,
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
                TypeId::V128_I64,
                pure_opts(),
            )?;
            Some(wrap_asm_ret(bx, res, TypeId::V128_I64, ret_ty))
        }
        "sm3ss1" if args.len() == 3 => {
            let a = read_asm_val(bx, args[0], TypeId::V128_I32);
            let b = read_asm_val(bx, args[1], TypeId::V128_I32);
            let c = read_asm_val(bx, args[2], TypeId::V128_I32);
            let res = emit_fixed_asm(
                bx,
                "sm3ss1 v0.4s, v1.4s, v2.4s, v3.4s".to_owned(),
                vec![
                    AsmOperandKind::LateOut {
                        constraint: "v0".to_owned(),
                        ty: TypeId::V128_I32,
                    },
                    AsmOperandKind::In {
                        constraint: "v1".to_owned(),
                        value: a,
                    },
                    AsmOperandKind::In {
                        constraint: "v2".to_owned(),
                        value: b,
                    },
                    AsmOperandKind::In {
                        constraint: "v3".to_owned(),
                        value: c,
                    },
                ],
                TypeId::V128_I32,
                pure_opts(),
            )?;
            Some(wrap_asm_ret(bx, res, TypeId::V128_I32, ret_ty))
        }
        "sm3tt1a" | "sm3tt1b" | "sm3tt2a" | "sm3tt2b" if args.len() == 4 => {
            let a = read_asm_val(bx, args[0], TypeId::V128_I32);
            let b = read_asm_val(bx, args[1], TypeId::V128_I32);
            let c = read_asm_val(bx, args[2], TypeId::V128_I32);
            let imm2 = extract_const_imm(bx, args[3])?;
            let res = emit_fixed_asm(
                bx,
                format!("{op} v0.4s, v1.4s, v2.s[{imm2}]"),
                vec![
                    AsmOperandKind::InOut {
                        constraint: "v0".to_owned(),
                        in_value: a,
                        out_ty: TypeId::V128_I32,
                    },
                    AsmOperandKind::In {
                        constraint: "v1".to_owned(),
                        value: b,
                    },
                    AsmOperandKind::In {
                        constraint: "v2".to_owned(),
                        value: c,
                    },
                ],
                TypeId::V128_I32,
                pure_opts(),
            )?;
            Some(wrap_asm_ret(bx, res, TypeId::V128_I32, ret_ty))
        }
        "sm3partw1" | "sm3partw2" if args.len() == 3 => {
            let a = read_asm_val(bx, args[0], TypeId::V128_I32);
            let b = read_asm_val(bx, args[1], TypeId::V128_I32);
            let c = read_asm_val(bx, args[2], TypeId::V128_I32);
            let res = emit_fixed_asm(
                bx,
                format!("{op} v0.4s, v1.4s, v2.4s"),
                vec![
                    AsmOperandKind::InOut {
                        constraint: "v0".to_owned(),
                        in_value: a,
                        out_ty: TypeId::V128_I32,
                    },
                    AsmOperandKind::In {
                        constraint: "v1".to_owned(),
                        value: b,
                    },
                    AsmOperandKind::In {
                        constraint: "v2".to_owned(),
                        value: c,
                    },
                ],
                TypeId::V128_I32,
                pure_opts(),
            )?;
            Some(wrap_asm_ret(bx, res, TypeId::V128_I32, ret_ty))
        }
        "sm4e" if args.len() == 2 => {
            let a = read_asm_val(bx, args[0], TypeId::V128_I32);
            let b = read_asm_val(bx, args[1], TypeId::V128_I32);
            let res = emit_fixed_asm(
                bx,
                "sm4e v0.4s, v1.4s".to_owned(),
                vec![
                    AsmOperandKind::InOut {
                        constraint: "v0".to_owned(),
                        in_value: a,
                        out_ty: TypeId::V128_I32,
                    },
                    AsmOperandKind::In {
                        constraint: "v1".to_owned(),
                        value: b,
                    },
                ],
                TypeId::V128_I32,
                pure_opts(),
            )?;
            Some(wrap_asm_ret(bx, res, TypeId::V128_I32, ret_ty))
        }
        "sm4ekey" if args.len() == 2 => {
            let a = read_asm_val(bx, args[0], TypeId::V128_I32);
            let b = read_asm_val(bx, args[1], TypeId::V128_I32);
            let res = emit_fixed_asm(
                bx,
                "sm4ekey v0.4s, v1.4s, v2.4s".to_owned(),
                vec![
                    AsmOperandKind::LateOut {
                        constraint: "v0".to_owned(),
                        ty: TypeId::V128_I32,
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
                TypeId::V128_I32,
                pure_opts(),
            )?;
            Some(wrap_asm_ret(bx, res, TypeId::V128_I32, ret_ty))
        }
        _ => None,
    }
}
