//! Table-driven lowering for x86-64 crypto (AES, VAES, GFNI, SHA-512, SM3, SM4,
//! Key Locker) and scalar/bit/system (BMI1, BMI2, TBM, ADX, RDRAND, RDSEED, RDTSCP,
//! XSAVE, FXSR, CLFLUSHOPT, RTM, MOVRS, PREFETCHRS) `llvm.x86.*` intrinsics (`TS-1564`).

use rustc_codegen_ssa::mir::operand::OperandRef;
use wz_ir::{AsmData, AsmOperandKind, AsmOptions, InstFlags, Opcode, TypeId};

use crate::builder::WzBuilder;
use crate::repr::{WzType, WzValue};

use super::{
    const_imm8, const_imm32, pure_nomem_opts, read_ir_arg, reg_constraint_for_vec, side_effect_opts,
};

#[derive(Copy, Clone)]
struct VexCrypto3Spec {
    llvm_name: &'static str,
    mnem: &'static str,
    ty: TypeId,
    has_imm: bool,
}

const VEX_CRYPTO3_TABLE: &[VexCrypto3Spec] = &[
    // VAES 256 / 512
    VexCrypto3Spec { llvm_name: "llvm.x86.aesni.aesenc.256", mnem: "vaesenc", ty: TypeId::V256_I64, has_imm: false },
    VexCrypto3Spec { llvm_name: "llvm.x86.aesni.aesenclast.256", mnem: "vaesenclast", ty: TypeId::V256_I64, has_imm: false },
    VexCrypto3Spec { llvm_name: "llvm.x86.aesni.aesdec.256", mnem: "vaesdec", ty: TypeId::V256_I64, has_imm: false },
    VexCrypto3Spec { llvm_name: "llvm.x86.aesni.aesdeclast.256", mnem: "vaesdeclast", ty: TypeId::V256_I64, has_imm: false },
    VexCrypto3Spec { llvm_name: "llvm.x86.aesni.aesenc.512", mnem: "vaesenc", ty: TypeId::V512_I64, has_imm: false },
    VexCrypto3Spec { llvm_name: "llvm.x86.aesni.aesenclast.512", mnem: "vaesenclast", ty: TypeId::V512_I64, has_imm: false },
    VexCrypto3Spec { llvm_name: "llvm.x86.aesni.aesdec.512", mnem: "vaesdec", ty: TypeId::V512_I64, has_imm: false },
    VexCrypto3Spec { llvm_name: "llvm.x86.aesni.aesdeclast.512", mnem: "vaesdeclast", ty: TypeId::V512_I64, has_imm: false },
    // GFNI 128 / 256 / 512
    VexCrypto3Spec { llvm_name: "llvm.x86.vgf2p8mulb.128", mnem: "vgf2p8mulb", ty: TypeId::V128_I8, has_imm: false },
    VexCrypto3Spec { llvm_name: "llvm.x86.vgf2p8mulb.256", mnem: "vgf2p8mulb", ty: TypeId::V256_I8, has_imm: false },
    VexCrypto3Spec { llvm_name: "llvm.x86.vgf2p8mulb.512", mnem: "vgf2p8mulb", ty: TypeId::V512_I8, has_imm: false },
    VexCrypto3Spec { llvm_name: "llvm.x86.vgf2p8affineqb.128", mnem: "vgf2p8affineqb", ty: TypeId::V128_I8, has_imm: true },
    VexCrypto3Spec { llvm_name: "llvm.x86.vgf2p8affineqb.256", mnem: "vgf2p8affineqb", ty: TypeId::V256_I8, has_imm: true },
    VexCrypto3Spec { llvm_name: "llvm.x86.vgf2p8affineqb.512", mnem: "vgf2p8affineqb", ty: TypeId::V512_I8, has_imm: true },
    VexCrypto3Spec { llvm_name: "llvm.x86.vgf2p8affineinvqb.128", mnem: "vgf2p8affineinvqb", ty: TypeId::V128_I8, has_imm: true },
    VexCrypto3Spec { llvm_name: "llvm.x86.vgf2p8affineinvqb.256", mnem: "vgf2p8affineinvqb", ty: TypeId::V256_I8, has_imm: true },
    VexCrypto3Spec { llvm_name: "llvm.x86.vgf2p8affineinvqb.512", mnem: "vgf2p8affineinvqb", ty: TypeId::V512_I8, has_imm: true },
    // SM4 128 / 256
    VexCrypto3Spec { llvm_name: "llvm.x86.vsm4key4128", mnem: "vsm4key4", ty: TypeId::V128_I32, has_imm: false },
    VexCrypto3Spec { llvm_name: "llvm.x86.vsm4key4256", mnem: "vsm4key4", ty: TypeId::V256_I32, has_imm: false },
    VexCrypto3Spec { llvm_name: "llvm.x86.vsm4rnds4128", mnem: "vsm4rnds4", ty: TypeId::V128_I32, has_imm: false },
    VexCrypto3Spec { llvm_name: "llvm.x86.vsm4rnds4256", mnem: "vsm4rnds4", ty: TypeId::V256_I32, has_imm: false },
];

/// Returns `true` if `llvm_name` is handled by this module (used by the coverage test).
#[cfg(test)]
pub(super) fn is_handled(llvm_name: &str) -> bool {
    VEX_CRYPTO3_TABLE.iter().any(|s| s.llvm_name == llvm_name)
        || lookup_xsave(llvm_name).is_some()
        || lookup_fxsr_mem(llvm_name).is_some()
        || lookup_bmi(llvm_name).is_some()
        || lookup_rdrand(llvm_name).is_some()
        || matches!(
            llvm_name,
            "llvm.x86.aesni.aesenc"
                | "llvm.x86.aesni.aesenclast"
                | "llvm.x86.aesni.aesdec"
                | "llvm.x86.aesni.aesdeclast"
                | "llvm.x86.aesni.aesimc"
                | "llvm.x86.aesni.aeskeygenassist"
                | "llvm.x86.vsha512msg1"
                | "llvm.x86.vsha512msg2"
                | "llvm.x86.vsha512rnds2"
                | "llvm.x86.vsm3msg1"
                | "llvm.x86.vsm3msg2"
                | "llvm.x86.vsm3rnds2"
                | "llvm.x86.loadiwkey"
                | "llvm.x86.encodekey128"
                | "llvm.x86.encodekey256"
                | "llvm.x86.aesenc128kl"
                | "llvm.x86.aesdec128kl"
                | "llvm.x86.aesenc256kl"
                | "llvm.x86.aesdec256kl"
                | "llvm.x86.aesencwide128kl"
                | "llvm.x86.aesdecwide128kl"
                | "llvm.x86.aesencwide256kl"
                | "llvm.x86.aesdecwide256kl"
                | "llvm.x86.tbm.bextri.u32"
                | "llvm.x86.tbm.bextri.u64"
                | "llvm.x86.addcarry.32"
                | "llvm.x86.addcarry.64"
                | "llvm.x86.subborrow.32"
                | "llvm.x86.subborrow.64"
                | "llvm.x86.rdtscp"
                | "llvm.x86.xsetbv"
                | "llvm.x86.xbegin"
                | "llvm.x86.xend"
                | "llvm.x86.xabort"
                | "llvm.x86.xtest"
                | "llvm.x86.movrsqi"
                | "llvm.x86.movrshi"
                | "llvm.x86.movrssi"
                | "llvm.x86.movrsdi"
        )
}

fn lookup_xsave(name: &str) -> Option<&'static str> {
    match name {
        "llvm.x86.xsave" => Some("xsave"),
        "llvm.x86.xsave64" => Some("xsave64"),
        "llvm.x86.xsavec" => Some("xsavec"),
        "llvm.x86.xsavec64" => Some("xsavec64"),
        "llvm.x86.xsaveopt" => Some("xsaveopt"),
        "llvm.x86.xsaveopt64" => Some("xsaveopt64"),
        "llvm.x86.xsaves" => Some("xsaves"),
        "llvm.x86.xsaves64" => Some("xsaves64"),
        "llvm.x86.xrstor" => Some("xrstor"),
        "llvm.x86.xrstor64" => Some("xrstor64"),
        "llvm.x86.xrstors" => Some("xrstors"),
        "llvm.x86.xrstors64" => Some("xrstors64"),
        _ => None,
    }
}

fn lookup_fxsr_mem(name: &str) -> Option<&'static str> {
    match name {
        "llvm.x86.clflushopt" => Some("clflushopt"),
        "llvm.x86.prefetchrs" => Some("prefetchrst2"),
        "llvm.x86.fxsave" => Some("fxsave"),
        "llvm.x86.fxsave64" => Some("fxsave64"),
        "llvm.x86.fxrstor" => Some("fxrstor"),
        "llvm.x86.fxrstor64" => Some("fxrstor64"),
        _ => None,
    }
}

fn lookup_bmi(name: &str) -> Option<(&'static str, TypeId, &'static str, bool)> {
    // `(mnem, ty, mod_s, preserves_flags)`
    match name {
        "llvm.x86.bmi.bextr.32" => Some(("bextr", TypeId::I32, ":e", false)),
        "llvm.x86.bmi.bextr.64" => Some(("bextr", TypeId::I64, ":r", false)),
        "llvm.x86.bmi.bzhi.32" => Some(("bzhi", TypeId::I32, ":e", false)),
        "llvm.x86.bmi.bzhi.64" => Some(("bzhi", TypeId::I64, ":r", false)),
        "llvm.x86.bmi.pdep.32" => Some(("pdep", TypeId::I32, ":e", true)),
        "llvm.x86.bmi.pdep.64" => Some(("pdep", TypeId::I64, ":r", true)),
        "llvm.x86.bmi.pext.32" => Some(("pext", TypeId::I32, ":e", true)),
        "llvm.x86.bmi.pext.64" => Some(("pext", TypeId::I64, ":r", true)),
        _ => None,
    }
}

fn lookup_rdrand(name: &str) -> Option<(&'static str, TypeId, &'static str)> {
    match name {
        "llvm.x86.rdrand.16" => Some(("rdrand", TypeId::I16, ":x")),
        "llvm.x86.rdrand.32" => Some(("rdrand", TypeId::I32, ":e")),
        "llvm.x86.rdrand.64" => Some(("rdrand", TypeId::I64, ":r")),
        "llvm.x86.rdseed.16" => Some(("rdseed", TypeId::I16, ":x")),
        "llvm.x86.rdseed.32" => Some(("rdseed", TypeId::I32, ":e")),
        "llvm.x86.rdseed.64" => Some(("rdseed", TypeId::I64, ":r")),
        _ => None,
    }
}

fn intern_agg(bx: &mut WzBuilder<'_, '_>, ret_ty: WzType, elems: Vec<WzValue>) -> WzValue {
    bx.cx.state.borrow_mut().intern_agg_val(ret_ty, elems)
}

pub(super) fn try_lower<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    // 1. Legacy AES-NI (6 intrinsics).
    match llvm_name {
        "llvm.x86.aesni.aesenc"
        | "llvm.x86.aesni.aesenclast"
        | "llvm.x86.aesni.aesdec"
        | "llvm.x86.aesni.aesdeclast"
            if args.len() == 2 =>
        {
            let mnem = llvm_name.rsplit('.').next()?;
            let a = read_ir_arg(bx, args[0], TypeId::V128_I64);
            let k = read_ir_arg(bx, args[1], TypeId::V128_I64);
            let res = bx.emit_inline_asm(
                TypeId::V128_I64,
                AsmData {
                    template: format!("{mnem} {{0}}, {{1}}"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "xmm_reg".to_owned(),
                            in_value: a,
                            out_ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".to_owned(),
                            value: k,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            return Some(bx.ssa(res, TypeId::V128_I64));
        }
        "llvm.x86.aesni.aesimc" if args.len() == 1 => {
            let a = read_ir_arg(bx, args[0], TypeId::V128_I64);
            let res = bx.emit_inline_asm(
                TypeId::V128_I64,
                AsmData {
                    template: "aesimc {0}, {1}".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "xmm_reg".to_owned(),
                            ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".to_owned(),
                            value: a,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            return Some(bx.ssa(res, TypeId::V128_I64));
        }
        "llvm.x86.aesni.aeskeygenassist" if args.len() == 2 => {
            let imm = const_imm8(bx, args[1])?;
            let a = read_ir_arg(bx, args[0], TypeId::V128_I64);
            let res = bx.emit_inline_asm(
                TypeId::V128_I64,
                AsmData {
                    template: format!("aeskeygenassist {{0}}, {{1}}, {imm}"),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "xmm_reg".to_owned(),
                            ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".to_owned(),
                            value: a,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            return Some(bx.ssa(res, TypeId::V128_I64));
        }
        _ => {}
    }

    // 2. Table-driven VEX/EVEX VAES, GFNI, SM4 (21 intrinsics).
    if let Some(spec) = VEX_CRYPTO3_TABLE.iter().find(|s| s.llvm_name == llvm_name) {
        let expected = if spec.has_imm { 3 } else { 2 };
        if args.len() == expected {
            let imm_opt = if spec.has_imm {
                Some(const_imm8(bx, args[2])?)
            } else {
                None
            };
            let a = read_ir_arg(bx, args[0], spec.ty);
            let b = read_ir_arg(bx, args[1], spec.ty);
            let c = reg_constraint_for_vec(spec.ty);
            let template = match imm_opt {
                Some(imm) => format!("{} {{0}}, {{1}}, {{2}}, {imm}", spec.mnem),
                None => format!("{} {{0}}, {{1}}, {{2}}", spec.mnem),
            };
            let res = bx.emit_inline_asm(
                spec.ty,
                AsmData {
                    template,
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: c.to_owned(),
                            ty: spec.ty,
                        },
                        AsmOperandKind::In {
                            constraint: c.to_owned(),
                            value: a,
                        },
                        AsmOperandKind::In {
                            constraint: c.to_owned(),
                            value: b,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            return Some(bx.ssa(res, spec.ty));
        }
    }

    // 3. SHA-512 & SM3 (6 intrinsics — destination is read-modify-write `InOut`).
    match llvm_name {
        "llvm.x86.vsha512msg1" | "llvm.x86.vsha512msg2" if args.len() == 2 => {
            let is_msg1 = llvm_name == "llvm.x86.vsha512msg1";
            let b_ty = if is_msg1 {
                TypeId::V128_I64
            } else {
                TypeId::V256_I64
            };
            let a = read_ir_arg(bx, args[0], TypeId::V256_I64);
            let b = read_ir_arg(bx, args[1], b_ty);
            let mnem = if is_msg1 { "vsha512msg1" } else { "vsha512msg2" };
            let res = bx.emit_inline_asm(
                TypeId::V256_I64,
                AsmData {
                    template: format!("{mnem} {{0}}, {{1}}"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "ymm_reg".to_owned(),
                            in_value: a,
                            out_ty: TypeId::V256_I64,
                        },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(b_ty).to_owned(),
                            value: b,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            return Some(bx.ssa(res, TypeId::V256_I64));
        }
        "llvm.x86.vsha512rnds2" if args.len() == 3 => {
            let a = read_ir_arg(bx, args[0], TypeId::V256_I64);
            let b = read_ir_arg(bx, args[1], TypeId::V256_I64);
            let k = read_ir_arg(bx, args[2], TypeId::V128_I64);
            let res = bx.emit_inline_asm(
                TypeId::V256_I64,
                AsmData {
                    template: "vsha512rnds2 {0}, {1}, {2}".to_owned(),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "ymm_reg".to_owned(),
                            in_value: a,
                            out_ty: TypeId::V256_I64,
                        },
                        AsmOperandKind::In {
                            constraint: "ymm_reg".to_owned(),
                            value: b,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".to_owned(),
                            value: k,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            return Some(bx.ssa(res, TypeId::V256_I64));
        }
        "llvm.x86.vsm3msg1" | "llvm.x86.vsm3msg2" if args.len() == 3 => {
            let mnem = if llvm_name == "llvm.x86.vsm3msg1" {
                "vsm3msg1"
            } else {
                "vsm3msg2"
            };
            let a = read_ir_arg(bx, args[0], TypeId::V128_I32);
            let b = read_ir_arg(bx, args[1], TypeId::V128_I32);
            let c = read_ir_arg(bx, args[2], TypeId::V128_I32);
            let res = bx.emit_inline_asm(
                TypeId::V128_I32,
                AsmData {
                    template: format!("{mnem} {{0}}, {{1}}, {{2}}"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "xmm_reg".to_owned(),
                            in_value: a,
                            out_ty: TypeId::V128_I32,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".to_owned(),
                            value: b,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".to_owned(),
                            value: c,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            return Some(bx.ssa(res, TypeId::V128_I32));
        }
        "llvm.x86.vsm3rnds2" if args.len() == 4 => {
            let imm = const_imm8(bx, args[3])?;
            let a = read_ir_arg(bx, args[0], TypeId::V128_I32);
            let b = read_ir_arg(bx, args[1], TypeId::V128_I32);
            let c = read_ir_arg(bx, args[2], TypeId::V128_I32);
            let res = bx.emit_inline_asm(
                TypeId::V128_I32,
                AsmData {
                    template: format!("vsm3rnds2 {{0}}, {{1}}, {{2}}, {imm}"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "xmm_reg".to_owned(),
                            in_value: a,
                            out_ty: TypeId::V128_I32,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".to_owned(),
                            value: b,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".to_owned(),
                            value: c,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            return Some(bx.ssa(res, TypeId::V128_I32));
        }
        _ => {}
    }

    // 4. Key Locker (`kl.rs` — 11 intrinsics).
    if let Some(v) = try_lower_keylocker(bx, llvm_name, args, ret_ty) {
        return Some(v);
    }

    // 5. BMI1 / BMI2 (`bextr`, `bzhi`, `pdep`, `pext` — 8 intrinsics).
    if args.len() == 2
        && let Some((mnem, ty, mod_s, pres_flags)) = lookup_bmi(llvm_name)
    {
        let x = read_ir_arg(bx, args[0], ty);
        let y = read_ir_arg(bx, args[1], ty);
        let res = bx.emit_inline_asm(
            ty,
            AsmData {
                template: format!("{mnem} {{0{mod_s}}}, {{1{mod_s}}}, {{2{mod_s}}}"),
                operands: vec![
                    AsmOperandKind::LateOut {
                        constraint: "reg".to_owned(),
                        ty,
                    },
                    AsmOperandKind::In {
                        constraint: "reg".to_owned(),
                        value: x,
                    },
                    AsmOperandKind::In {
                        constraint: "reg".to_owned(),
                        value: y,
                    },
                ],
                clobbers: Vec::new(),
                options: AsmOptions {
                    pure_asm: true,
                    nomem: true,
                    nostack: true,
                    preserves_flags: pres_flags,
                    ..AsmOptions::default()
                },
            },
        )?;
        return Some(bx.ssa(res, ty));
    }

    // 6. AMD TBM `bextri` (2 intrinsics).
    if matches!(llvm_name, "llvm.x86.tbm.bextri.u32" | "llvm.x86.tbm.bextri.u64") && args.len() == 2
    {
        let (ty, mod_s) = if llvm_name.ends_with("u64") {
            (TypeId::I64, ":r")
        } else {
            (TypeId::I32, ":e")
        };
        let a = read_ir_arg(bx, args[0], ty);
        let asm_data = if let Some(ctrl) = const_imm32(bx, args[1]) {
            AsmData {
                template: format!("bextr {{0{mod_s}}}, {{1{mod_s}}}, {ctrl}"),
                operands: vec![
                    AsmOperandKind::LateOut {
                        constraint: "reg".to_owned(),
                        ty,
                    },
                    AsmOperandKind::In {
                        constraint: "reg".to_owned(),
                        value: a,
                    },
                ],
                clobbers: Vec::new(),
                options: AsmOptions {
                    pure_asm: true,
                    nomem: true,
                    nostack: true,
                    preserves_flags: false,
                    ..AsmOptions::default()
                },
            }
        } else {
            let ctrl = read_ir_arg(bx, args[1], ty);
            AsmData {
                template: format!("bextr {{0{mod_s}}}, {{1{mod_s}}}, {{2{mod_s}}}"),
                operands: vec![
                    AsmOperandKind::LateOut {
                        constraint: "reg".to_owned(),
                        ty,
                    },
                    AsmOperandKind::In {
                        constraint: "reg".to_owned(),
                        value: a,
                    },
                    AsmOperandKind::In {
                        constraint: "reg".to_owned(),
                        value: ctrl,
                    },
                ],
                clobbers: Vec::new(),
                options: AsmOptions {
                    pure_asm: true,
                    nomem: true,
                    nostack: true,
                    preserves_flags: false,
                    ..AsmOptions::default()
                },
            }
        };
        let res = bx.emit_inline_asm(ty, asm_data)?;
        return Some(bx.ssa(res, ty));
    }

    // 7. ADX `addcarry` / `subborrow` (4 intrinsics -> `(u8, u32|u64)`).
    if args.len() == 3
        && let Some((mnem, ty, mod_s)) = match llvm_name {
            "llvm.x86.addcarry.32" => Some(("adc", TypeId::I32, ":e")),
            "llvm.x86.addcarry.64" => Some(("adc", TypeId::I64, ":r")),
            "llvm.x86.subborrow.32" => Some(("sbb", TypeId::I32, ":e")),
            "llvm.x86.subborrow.64" => Some(("sbb", TypeId::I64, ":r")),
            _ => None,
        }
    {
        let c_in = read_ir_arg(bx, args[0], TypeId::I8);
        let b = read_ir_arg(bx, args[1], ty);
        let c = read_ir_arg(bx, args[2], ty);
        let tok = bx.emit_inline_asm(
            TypeId::TOKEN,
            AsmData {
                template: format!(
                    "add {{0:l}}, -1; {mnem} {{1{mod_s}}}, {{2{mod_s}}}; setc {{0:l}}; movzx {{0:e}}, {{0:l}}"
                ),
                operands: vec![
                    AsmOperandKind::InOut {
                        constraint: "reg".to_owned(),
                        in_value: c_in,
                        out_ty: TypeId::I8,
                    },
                    AsmOperandKind::InOut {
                        constraint: "reg".to_owned(),
                        in_value: b,
                        out_ty: ty,
                    },
                    AsmOperandKind::In {
                        constraint: "reg".to_owned(),
                        value: c,
                    },
                ],
                clobbers: Vec::new(),
                options: AsmOptions {
                    pure_asm: true,
                    nomem: true,
                    nostack: true,
                    preserves_flags: false,
                    ..AsmOptions::default()
                },
            },
        )?;
        let out_cf =
            bx.emit_inst(Opcode::ExtractResult, TypeId::I8, &[tok.raw()], 0, InstFlags::NONE);
        let out_val =
            bx.emit_inst(Opcode::ExtractResult, ty, &[tok.raw()], 1, InstFlags::NONE);
        return Some(intern_agg(
            bx,
            ret_ty,
            vec![bx.ssa(out_cf, TypeId::I8), bx.ssa(out_val, ty)],
        ));
    }

    // 8. RDRAND / RDSEED (6 intrinsics -> `(u16|u32|u64, i32)`).
    if args.is_empty()
        && let Some((mnem, ty, mod_s)) = lookup_rdrand(llvm_name)
    {
        let tok = bx.emit_inline_asm(
            TypeId::TOKEN,
            AsmData {
                template: format!("xor {{1:e}}, {{1:e}}; {mnem} {{0{mod_s}}}; setc {{1:l}}"),
                operands: vec![
                    AsmOperandKind::Out {
                        constraint: "reg".to_owned(),
                        ty,
                    },
                    AsmOperandKind::Out {
                        constraint: "reg".to_owned(),
                        ty: TypeId::I32,
                    },
                ],
                clobbers: Vec::new(),
                options: AsmOptions {
                    pure_asm: false,
                    nomem: true,
                    nostack: true,
                    preserves_flags: false,
                    ..AsmOptions::default()
                },
            },
        )?;
        let val = bx.emit_inst(Opcode::ExtractResult, ty, &[tok.raw()], 0, InstFlags::NONE);
        let ok = bx.emit_inst(Opcode::ExtractResult, TypeId::I32, &[tok.raw()], 1, InstFlags::NONE);
        return Some(intern_agg(
            bx,
            ret_ty,
            vec![bx.ssa(val, ty), bx.ssa(ok, TypeId::I32)],
        ));
    }

    // 9. RDTSCP (`() -> (u64, u32)`).
    if llvm_name == "llvm.x86.rdtscp" && args.is_empty() {
        let tok = bx.emit_inline_asm(
            TypeId::TOKEN,
            AsmData {
                template: "rdtscp".to_owned(),
                operands: vec![
                    AsmOperandKind::Out {
                        constraint: "eax".to_owned(),
                        ty: TypeId::I32,
                    },
                    AsmOperandKind::Out {
                        constraint: "edx".to_owned(),
                        ty: TypeId::I32,
                    },
                    AsmOperandKind::Out {
                        constraint: "ecx".to_owned(),
                        ty: TypeId::I32,
                    },
                ],
                clobbers: Vec::new(),
                options: side_effect_opts(true),
            },
        )?;
        let lo32 = bx.emit_inst(Opcode::ExtractResult, TypeId::I32, &[tok.raw()], 0, InstFlags::NONE);
        let hi32 = bx.emit_inst(Opcode::ExtractResult, TypeId::I32, &[tok.raw()], 1, InstFlags::NONE);
        let aux = bx.emit_inst(Opcode::ExtractResult, TypeId::I32, &[tok.raw()], 2, InstFlags::NONE);
        let lo64 = bx.emit_inst(Opcode::ZExt, TypeId::I64, &[lo32.raw()], 0, InstFlags::NONE);
        let hi64 = bx.emit_inst(Opcode::ZExt, TypeId::I64, &[hi32.raw()], 0, InstFlags::NONE);
        let sh32 = bx.hoist_const_int(TypeId::I64, 32);
        let hi_sh = bx.emit_inst(Opcode::Shl, TypeId::I64, &[hi64.raw(), sh32.raw()], 0, InstFlags::NONE);
        let tsc = bx.emit_inst(Opcode::Or, TypeId::I64, &[lo64.raw(), hi_sh.raw()], 0, InstFlags::NONE);
        return Some(intern_agg(
            bx,
            ret_ty,
            vec![bx.ssa(tsc, TypeId::I64), bx.ssa(aux, TypeId::I32)],
        ));
    }

    // 10. XSAVE / XRSTOR / XSETBV / FXSR / CLFLUSHOPT / PREFETCHRS (18 intrinsics).
    if args.len() == 3
        && let Some(mnem) = lookup_xsave(llvm_name)
    {
        let p = read_ir_arg(bx, args[0], TypeId::PTR);
        let hi = read_ir_arg(bx, args[1], TypeId::I32);
        let lo = read_ir_arg(bx, args[2], TypeId::I32);
        bx.emit_inline_asm(
            TypeId::VOID,
            AsmData {
                template: format!("{mnem} [{{0}}]"),
                operands: vec![
                    AsmOperandKind::In {
                        constraint: "reg".to_owned(),
                        value: p,
                    },
                    AsmOperandKind::In {
                        constraint: "edx".to_owned(),
                        value: hi,
                    },
                    AsmOperandKind::In {
                        constraint: "eax".to_owned(),
                        value: lo,
                    },
                ],
                clobbers: Vec::new(),
                options: side_effect_opts(true),
            },
        );
        return Some(WzValue::Zst);
    }
    if llvm_name == "llvm.x86.xsetbv" && args.len() == 3 {
        let v = read_ir_arg(bx, args[0], TypeId::I32);
        let hi = read_ir_arg(bx, args[1], TypeId::I32);
        let lo = read_ir_arg(bx, args[2], TypeId::I32);
        bx.emit_inline_asm(
            TypeId::VOID,
            AsmData {
                template: "xsetbv".to_owned(),
                operands: vec![
                    AsmOperandKind::In {
                        constraint: "ecx".to_owned(),
                        value: v,
                    },
                    AsmOperandKind::In {
                        constraint: "edx".to_owned(),
                        value: hi,
                    },
                    AsmOperandKind::In {
                        constraint: "eax".to_owned(),
                        value: lo,
                    },
                ],
                clobbers: Vec::new(),
                options: side_effect_opts(true),
            },
        );
        return Some(WzValue::Zst);
    }
    if args.len() == 1
        && let Some(mnem) = lookup_fxsr_mem(llvm_name)
    {
        let p = read_ir_arg(bx, args[0], TypeId::PTR);
        bx.emit_inline_asm(
            TypeId::VOID,
            AsmData {
                template: format!("{mnem} [{{0}}]"),
                operands: vec![AsmOperandKind::In {
                    constraint: "reg".to_owned(),
                    value: p,
                }],
                clobbers: Vec::new(),
                options: side_effect_opts(true),
            },
        );
        return Some(WzValue::Zst);
    }

    // 11. RTM (`xbegin`, `xend`, `xabort`, `xtest` — 4 intrinsics).
    match llvm_name {
        "llvm.x86.xbegin" if args.is_empty() => {
            let res = bx.emit_inline_asm(
                TypeId::I32,
                AsmData {
                    template: "mov {0:e}, -1; xbegin_next".to_owned(),
                    operands: vec![AsmOperandKind::Out {
                        constraint: "eax".to_owned(),
                        ty: TypeId::I32,
                    }],
                    clobbers: Vec::new(),
                    options: side_effect_opts(false),
                },
            )?;
            return Some(bx.ssa(res, TypeId::I32));
        }
        "llvm.x86.xend" if args.is_empty() => {
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: "xend".to_owned(),
                    operands: Vec::new(),
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                },
            );
            return Some(WzValue::Zst);
        }
        "llvm.x86.xabort" if args.len() == 1 => {
            let imm = const_imm8(bx, args[0])?;
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: format!("xabort {imm}"),
                    operands: Vec::new(),
                    clobbers: Vec::new(),
                    options: side_effect_opts(false),
                },
            );
            return Some(WzValue::Zst);
        }
        "llvm.x86.xtest" if args.is_empty() => {
            let res = bx.emit_inline_asm(
                TypeId::I32,
                AsmData {
                    template: "xor {0:e}, {0:e}; xtest; setne {0:l}".to_owned(),
                    operands: vec![AsmOperandKind::Out {
                        constraint: "reg".to_owned(),
                        ty: TypeId::I32,
                    }],
                    clobbers: Vec::new(),
                    options: side_effect_opts(false),
                },
            )?;
            return Some(bx.ssa(res, TypeId::I32));
        }
        _ => {}
    }

    // 12. MOVRS (`movrsqi`, `movrshi`, `movrssi`, `movrsdi` — 4 intrinsics).
    if args.len() == 1
        && let Some((ty, mod_s)) = match llvm_name {
            "llvm.x86.movrsqi" => Some((TypeId::I8, ":l")),
            "llvm.x86.movrshi" => Some((TypeId::I16, ":x")),
            "llvm.x86.movrssi" => Some((TypeId::I32, ":e")),
            "llvm.x86.movrsdi" => Some((TypeId::I64, ":r")),
            _ => None,
        }
    {
        let p = read_ir_arg(bx, args[0], TypeId::PTR);
        let res = bx.emit_inline_asm(
            ty,
            AsmData {
                template: format!("movrs {{0{mod_s}}}, [{{1}}]"),
                operands: vec![
                    AsmOperandKind::LateOut {
                        constraint: "reg".to_owned(),
                        ty,
                    },
                    AsmOperandKind::In {
                        constraint: "reg".to_owned(),
                        value: p,
                    },
                ],
                clobbers: Vec::new(),
                options: side_effect_opts(true),
            },
        )?;
        return Some(bx.ssa(res, ty));
    }

    None
}

fn try_lower_keylocker<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    match llvm_name {
        "llvm.x86.loadiwkey" if args.len() == 4 => {
            let ik = read_ir_arg(bx, args[0], TypeId::V128_I64);
            let k_lo = read_ir_arg(bx, args[1], TypeId::V128_I64);
            let k_hi = read_ir_arg(bx, args[2], TypeId::V128_I64);
            let ctrl = read_ir_arg(bx, args[3], TypeId::I32);
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: "loadiwkey {1}, {2}".to_owned(),
                    operands: vec![
                        AsmOperandKind::In {
                            constraint: "xmm0".to_owned(),
                            value: ik,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".to_owned(),
                            value: k_hi,
                        },
                        AsmOperandKind::In {
                            constraint: "xmm_reg".to_owned(),
                            value: k_lo,
                        },
                        AsmOperandKind::In {
                            constraint: "eax".to_owned(),
                            value: ctrl,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: side_effect_opts(false),
                },
            );
            Some(WzValue::Zst)
        }
        "llvm.x86.encodekey128" if args.len() == 2 => {
            let meta = read_ir_arg(bx, args[0], TypeId::I32);
            let key = read_ir_arg(bx, args[1], TypeId::V128_I64);
            let tok = bx.emit_inline_asm(
                TypeId::TOKEN,
                AsmData {
                    template: "encodekey128 {0:e}, {7:e}".to_owned(),
                    operands: vec![
                        AsmOperandKind::Out {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I32,
                        },
                        AsmOperandKind::InOut {
                            constraint: "xmm0".to_owned(),
                            in_value: key,
                            out_ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::Out {
                            constraint: "xmm1".to_owned(),
                            ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::Out {
                            constraint: "xmm2".to_owned(),
                            ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::Out {
                            constraint: "xmm4".to_owned(),
                            ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::Out {
                            constraint: "xmm5".to_owned(),
                            ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::Out {
                            constraint: "xmm6".to_owned(),
                            ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::In {
                            constraint: "reg".to_owned(),
                            value: meta,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: side_effect_opts(false),
                },
            )?;
            let mut elems = Vec::with_capacity(7);
            let c = bx.emit_inst(Opcode::ExtractResult, TypeId::I32, &[tok.raw()], 0, InstFlags::NONE);
            elems.push(bx.ssa(c, TypeId::I32));
            for i in 1..7u16 {
                let v = bx.emit_inst(
                    Opcode::ExtractResult,
                    TypeId::V128_I64,
                    &[tok.raw()],
                    i,
                    InstFlags::NONE,
                );
                elems.push(bx.ssa(v, TypeId::V128_I64));
            }
            Some(intern_agg(bx, ret_ty, elems))
        }
        "llvm.x86.encodekey256" if args.len() == 3 => {
            let meta = read_ir_arg(bx, args[0], TypeId::I32);
            let k_lo = read_ir_arg(bx, args[1], TypeId::V128_I64);
            let k_hi = read_ir_arg(bx, args[2], TypeId::V128_I64);
            let tok = bx.emit_inline_asm(
                TypeId::TOKEN,
                AsmData {
                    template: "encodekey256 {0:e}, {8:e}".to_owned(),
                    operands: vec![
                        AsmOperandKind::Out {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I32,
                        },
                        AsmOperandKind::InOut {
                            constraint: "xmm0".to_owned(),
                            in_value: k_lo,
                            out_ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::InOut {
                            constraint: "xmm1".to_owned(),
                            in_value: k_hi,
                            out_ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::Out {
                            constraint: "xmm2".to_owned(),
                            ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::Out {
                            constraint: "xmm3".to_owned(),
                            ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::Out {
                            constraint: "xmm4".to_owned(),
                            ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::Out {
                            constraint: "xmm5".to_owned(),
                            ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::Out {
                            constraint: "xmm6".to_owned(),
                            ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::In {
                            constraint: "reg".to_owned(),
                            value: meta,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: side_effect_opts(false),
                },
            )?;
            let mut elems = Vec::with_capacity(8);
            let c = bx.emit_inst(Opcode::ExtractResult, TypeId::I32, &[tok.raw()], 0, InstFlags::NONE);
            elems.push(bx.ssa(c, TypeId::I32));
            for i in 1..8u16 {
                let v = bx.emit_inst(
                    Opcode::ExtractResult,
                    TypeId::V128_I64,
                    &[tok.raw()],
                    i,
                    InstFlags::NONE,
                );
                elems.push(bx.ssa(v, TypeId::V128_I64));
            }
            Some(intern_agg(bx, ret_ty, elems))
        }
        "llvm.x86.aesenc128kl"
        | "llvm.x86.aesdec128kl"
        | "llvm.x86.aesenc256kl"
        | "llvm.x86.aesdec256kl"
            if args.len() == 2 =>
        {
            let mnem = llvm_name.rsplit('.').next()?;
            let data = read_ir_arg(bx, args[0], TypeId::V128_I64);
            let handle = read_ir_arg(bx, args[1], TypeId::PTR);
            let tok = bx.emit_inline_asm(
                TypeId::TOKEN,
                AsmData {
                    template: format!("{mnem} {{1}}, [{{2}}]; setz {{0:l}}; movzx {{0:e}}, {{0:l}}"),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I8,
                        },
                        AsmOperandKind::InOut {
                            constraint: "xmm_reg".to_owned(),
                            in_value: data,
                            out_ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::In {
                            constraint: "reg".to_owned(),
                            value: handle,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: side_effect_opts(false),
                },
            )?;
            let st = bx.emit_inst(Opcode::ExtractResult, TypeId::I8, &[tok.raw()], 0, InstFlags::NONE);
            let out = bx.emit_inst(
                Opcode::ExtractResult,
                TypeId::V128_I64,
                &[tok.raw()],
                1,
                InstFlags::NONE,
            );
            Some(intern_agg(
                bx,
                ret_ty,
                vec![bx.ssa(st, TypeId::I8), bx.ssa(out, TypeId::V128_I64)],
            ))
        }
        "llvm.x86.aesencwide128kl"
        | "llvm.x86.aesdecwide128kl"
        | "llvm.x86.aesencwide256kl"
        | "llvm.x86.aesdecwide256kl"
            if args.len() == 9 =>
        {
            let mnem = llvm_name.rsplit('.').next()?;
            let handle = read_ir_arg(bx, args[0], TypeId::PTR);
            let mut operands = Vec::with_capacity(10);
            operands.push(AsmOperandKind::LateOut {
                constraint: "reg".to_owned(),
                ty: TypeId::I8,
            });
            for i in 0..8usize {
                let v = read_ir_arg(bx, args[i + 1], TypeId::V128_I64);
                operands.push(AsmOperandKind::InOut {
                    constraint: format!("xmm{i}"),
                    in_value: v,
                    out_ty: TypeId::V128_I64,
                });
            }
            operands.push(AsmOperandKind::In {
                constraint: "reg".to_owned(),
                value: handle,
            });
            let tok = bx.emit_inline_asm(
                TypeId::TOKEN,
                AsmData {
                    template: format!("{mnem} [{{9}}]; setz {{0:l}}; movzx {{0:e}}, {{0:l}}"),
                    operands,
                    clobbers: Vec::new(),
                    options: side_effect_opts(false),
                },
            )?;
            let mut elems = Vec::with_capacity(9);
            let st = bx.emit_inst(Opcode::ExtractResult, TypeId::I8, &[tok.raw()], 0, InstFlags::NONE);
            elems.push(bx.ssa(st, TypeId::I8));
            for i in 1..9u16 {
                let v = bx.emit_inst(
                    Opcode::ExtractResult,
                    TypeId::V128_I64,
                    &[tok.raw()],
                    i,
                    InstFlags::NONE,
                );
                elems.push(bx.ssa(v, TypeId::V128_I64));
            }
            Some(intern_agg(bx, ret_ty, elems))
        }
        _ => None,
    }
}
