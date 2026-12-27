//! Lowering for all 57 Intel AMX (`amx-tile`, `amx-int8`, `amx-bf16`, `amx-fp16`,
//! `amx-complex`, `amx-fp8`, `amx-movrs`, `amx-avx512`) `llvm.x86.*` intrinsics.

use rustc_abi::{Align, Size};
use rustc_codegen_ssa::MemFlags;
use rustc_codegen_ssa::mir::operand::{OperandRef, OperandValue};
use rustc_codegen_ssa::traits::{BuilderMethods, ConstCodegenMethods};
use wz_ir::{AsmData, AsmOperandKind, InstFlags, Opcode, TypeId, ValueId};

use crate::builder::WzBuilder;
use crate::repr::{WzType, WzValue};

use super::{const_imm8, read_ir_arg, side_effect_opts, wrap_vec_ret};

const TILE_DOT_TABLE: &[(&str, &str)] = &[
    ("llvm.x86.tdpbf16ps", "tdpbf16ps"),
    ("llvm.x86.tdpbuud", "tdpbuud"),
    ("llvm.x86.tdpbusd", "tdpbusd"),
    ("llvm.x86.tdpbsud", "tdpbsud"),
    ("llvm.x86.tdpbssd", "tdpbssd"),
    ("llvm.x86.tdpfp16ps", "tdpfp16ps"),
    ("llvm.x86.tcmmimfp16ps", "tcmmimfp16ps"),
    ("llvm.x86.tcmmrlfp16ps", "tcmmrlfp16ps"),
    ("llvm.x86.tdpbf8ps", "tdpbf8ps"),
    ("llvm.x86.tdpbhf8ps", "tdpbhf8ps"),
    ("llvm.x86.tdphbf8ps", "tdphbf8ps"),
    ("llvm.x86.tdphf8ps", "tdphf8ps"),
];

const TILE_ROW_TABLE: &[(&str, &str, TypeId, bool)] = &[
    ("llvm.x86.tcvtrowd2ps", "tcvtrowd2ps", TypeId::V512_F32, false),
    ("llvm.x86.tcvtrowd2psi", "tcvtrowd2ps", TypeId::V512_F32, true),
    ("llvm.x86.tcvtrowps2phh", "tcvtrowps2phh", TypeId::V512_I16, false),
    ("llvm.x86.tcvtrowps2phhi", "tcvtrowps2phh", TypeId::V512_I16, true),
    ("llvm.x86.tcvtrowps2phl", "tcvtrowps2phl", TypeId::V512_I16, false),
    ("llvm.x86.tcvtrowps2phli", "tcvtrowps2phl", TypeId::V512_I16, true),
    ("llvm.x86.tcvtrowps2bf16h", "tcvtrowps2bf16h", TypeId::V512_I16, false),
    ("llvm.x86.tcvtrowps2bf16hi", "tcvtrowps2bf16h", TypeId::V512_I16, true),
    ("llvm.x86.tcvtrowps2bf16l", "tcvtrowps2bf16l", TypeId::V512_I16, false),
    ("llvm.x86.tcvtrowps2bf16li", "tcvtrowps2bf16l", TypeId::V512_I16, true),
    ("llvm.x86.tilemovrow", "tilemovrow", TypeId::V512_I32, false),
    ("llvm.x86.tilemovrowi", "tilemovrow", TypeId::V512_I32, true),
];

const TILE_LOAD_TABLE: &[(&str, &str)] = &[
    ("llvm.x86.tileloadd64", "tileloadd"),
    ("llvm.x86.tileloaddt164", "tileloaddt1"),
    ("llvm.x86.tileloaddrs64", "tileloaddrs"),
    ("llvm.x86.tileloaddrst164", "tileloaddrst1"),
];

#[cfg(test)]
pub(super) fn is_handled(llvm_name: &str) -> bool {
    let base = llvm_name.strip_suffix(".internal").unwrap_or(llvm_name);
    matches!(
        llvm_name,
        "llvm.x86.ldtilecfg"
            | "llvm.x86.sttilecfg"
            | "llvm.x86.tilerelease"
            | "llvm.x86.tilezero"
            | "llvm.x86.tilezero.internal"
            | "llvm.x86.tilestored64"
            | "llvm.x86.tilestored64.internal"
    ) || TILE_LOAD_TABLE.iter().any(|&(k, _)| k == base)
        || TILE_DOT_TABLE.iter().any(|&(k, _)| k == base)
        || TILE_ROW_TABLE
            .iter()
            .any(|&(k, _, _, is_imm)| k == llvm_name || (!is_imm && k == base))
}

fn align64() -> Align {
    Align::from_bytes(64).expect("64 is power of two")
}

/// Allocates and populates a 64-byte AMX `tilecfg` buffer on the stack for tiles `0..specs.len()`.
fn build_tilecfg<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    specs: &[(ValueId, ValueId)],
) -> ValueId {
    let cfg = bx.alloca(Size::from_bytes(64), align64());
    let zero64 = bx.const_u64(0);
    for i in 0..8u64 {
        let p = if i == 0 {
            cfg
        } else {
            bx.inbounds_ptradd(cfg, bx.const_usize(i * 8))
        };
        bx.store(zero64, p, Align::EIGHT);
    }
    // Byte 0: palette_id = 1.
    bx.store(bx.const_u8(1), cfg, Align::ONE);
    for (idx, &(rows_u16, colsb_u16)) in specs.iter().enumerate() {
        let col_off = 16 + (idx as u64) * 2;
        let row_off = 48 + (idx as u64);
        let col_p = bx.inbounds_ptradd(cfg, bx.const_usize(col_off));
        bx.store(bx.ssa(colsb_u16, TypeId::I16), col_p, Align::from_bytes(2).unwrap());
        let rows_u8 = bx.emit_inst(Opcode::Trunc, TypeId::I8, &[rows_u16.raw()], 0, InstFlags::NONE);
        let row_p = bx.inbounds_ptradd(cfg, bx.const_usize(row_off));
        bx.store(bx.ssa(rows_u8, TypeId::I8), row_p, Align::ONE);
    }
    bx.ensure_scalar(cfg, TypeId::PTR)
}

/// Obtains a `PTR` to a 1,024-byte `Tile = Simd<u8, 1024>` operand buffer.
fn tile_operand_ptr<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    op: OperandRef<'tcx, WzValue>,
) -> ValueId {
    match op.val {
        OperandValue::Ref(pv) => bx.ensure_scalar(pv.llval, TypeId::PTR),
        OperandValue::Immediate(v) => {
            let slot = bx.alloca(Size::from_bytes(1024), align64());
            bx.store(v, slot, align64());
            bx.ensure_scalar(slot, TypeId::PTR)
        }
        OperandValue::ZeroSized | OperandValue::Pair(_, _) => {
            let slot = bx.alloca(Size::from_bytes(1024), align64());
            bx.ensure_scalar(slot, TypeId::PTR)
        }
    }
}

pub(super) fn try_lower<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    // 1. Direct control ops (`ldtilecfg`, `sttilecfg`, `tilerelease`, `tilezero`).
    match llvm_name {
        "llvm.x86.tilerelease" if args.is_empty() => {
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: "tilerelease".to_owned(),
                    operands: Vec::new(),
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                },
            );
            return Some(WzValue::Zst);
        }
        "llvm.x86.ldtilecfg" | "llvm.x86.sttilecfg" if args.len() == 1 => {
            let ptr = read_ir_arg(bx, args[0], TypeId::PTR);
            let mnem = if llvm_name.ends_with("ldtilecfg") {
                "ldtilecfg"
            } else {
                "sttilecfg"
            };
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: format!("{mnem} [{{0}}]"),
                    operands: vec![AsmOperandKind::In {
                        constraint: "reg".to_owned(),
                        value: ptr,
                    }],
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                },
            );
            return Some(WzValue::Zst);
        }
        "llvm.x86.tilezero" if args.len() == 1 => {
            let tmm = const_imm8(bx, args[0])? & 7;
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: format!("tilezero tmm{tmm}"),
                    operands: Vec::new(),
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                },
            );
            return Some(WzValue::Zst);
        }
        "llvm.x86.tilezero.internal" if args.len() == 2 => {
            let rows = read_ir_arg(bx, args[0], TypeId::I16);
            let colsb = read_ir_arg(bx, args[1], TypeId::I16);
            let cfg = build_tilecfg(bx, &[(rows, colsb)]);
            let out_slot = bx.alloca(Size::from_bytes(1024), align64());
            bx.memset(out_slot, bx.const_u8(0), bx.const_usize(1024), align64(), MemFlags::empty());
            let out_ptr = bx.ensure_scalar(out_slot, TypeId::PTR);
            let s64 = bx.hoist_const_int(TypeId::I64, 64);
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: "ldtilecfg [{0}]; tilezero tmm0; tilestored [{1} + {2}*1], tmm0; tilerelease".to_owned(),
                    operands: vec![
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: cfg },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: out_ptr },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: s64 },
                    ],
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                },
            );
            return Some(bx.load(ret_ty, out_slot, align64()));
        }
        "llvm.x86.tilestored64" if args.len() == 3 => {
            let tmm = const_imm8(bx, args[0])? & 7;
            let base = read_ir_arg(bx, args[1], TypeId::PTR);
            let stride = read_ir_arg(bx, args[2], TypeId::I64);
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: format!("tilestored [{{0}} + {{1}}*1], tmm{tmm}"),
                    operands: vec![
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: base },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: stride },
                    ],
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                },
            );
            return Some(WzValue::Zst);
        }
        "llvm.x86.tilestored64.internal" if args.len() == 5 => {
            let rows = read_ir_arg(bx, args[0], TypeId::I16);
            let colsb = read_ir_arg(bx, args[1], TypeId::I16);
            let base = read_ir_arg(bx, args[2], TypeId::PTR);
            let stride = read_ir_arg(bx, args[3], TypeId::I64);
            let src_ptr = tile_operand_ptr(bx, args[4]);
            let cfg = build_tilecfg(bx, &[(rows, colsb)]);
            let s64 = bx.hoist_const_int(TypeId::I64, 64);
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: "ldtilecfg [{0}]; tileloadd tmm0, [{1} + {2}*1]; tilestored [{3} + {4}*1], tmm0; tilerelease".to_owned(),
                    operands: vec![
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: cfg },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: src_ptr },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: s64 },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: base },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: stride },
                    ],
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                },
            );
            return Some(WzValue::Zst);
        }
        _ => {}
    }

    // 2. Tile load ops (4 direct + 4 `.internal`).
    let is_internal = llvm_name.ends_with(".internal");
    let base_name = llvm_name.strip_suffix(".internal").unwrap_or(llvm_name);
    if let Some(&(_, mnem)) = TILE_LOAD_TABLE.iter().find(|&&(k, _)| k == base_name) {
        if !is_internal && args.len() == 3 {
            let tmm = const_imm8(bx, args[0])? & 7;
            let base = read_ir_arg(bx, args[1], TypeId::PTR);
            let stride = read_ir_arg(bx, args[2], TypeId::I64);
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: format!("{mnem} tmm{tmm}, [{{0}} + {{1}}*1]"),
                    operands: vec![
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: base },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: stride },
                    ],
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                },
            );
            return Some(WzValue::Zst);
        }
        if is_internal && args.len() == 4 {
            let rows = read_ir_arg(bx, args[0], TypeId::I16);
            let colsb = read_ir_arg(bx, args[1], TypeId::I16);
            let base = read_ir_arg(bx, args[2], TypeId::PTR);
            let stride = read_ir_arg(bx, args[3], TypeId::I64);
            let cfg = build_tilecfg(bx, &[(rows, colsb)]);
            let out_slot = bx.alloca(Size::from_bytes(1024), align64());
            bx.memset(out_slot, bx.const_u8(0), bx.const_usize(1024), align64(), MemFlags::empty());
            let out_ptr = bx.ensure_scalar(out_slot, TypeId::PTR);
            let s64 = bx.hoist_const_int(TypeId::I64, 64);
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: format!(
                        "ldtilecfg [{{0}}]; {mnem} tmm0, [{{1}} + {{2}}*1]; tilestored [{{3}} + {{4}}*1], tmm0; tilerelease"
                    ),
                    operands: vec![
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: cfg },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: base },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: stride },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: out_ptr },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: s64 },
                    ],
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                },
            );
            return Some(bx.load(ret_ty, out_slot, align64()));
        }
    }

    // 3. Tile matrix dot-product ops (12 direct + 12 `.internal`).
    if let Some(&(_, mnem)) = TILE_DOT_TABLE.iter().find(|&&(k, _)| k == base_name) {
        if !is_internal && args.len() == 3 {
            let dst = const_imm8(bx, args[0])? & 7;
            let a = const_imm8(bx, args[1])? & 7;
            let b = const_imm8(bx, args[2])? & 7;
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: format!("{mnem} tmm{dst}, tmm{a}, tmm{b}"),
                    operands: Vec::new(),
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                },
            );
            return Some(WzValue::Zst);
        }
        if is_internal && args.len() == 6 {
            let m = read_ir_arg(bx, args[0], TypeId::I16);
            let n = read_ir_arg(bx, args[1], TypeId::I16);
            let k = read_ir_arg(bx, args[2], TypeId::I16);
            let two = bx.hoist_const_int(TypeId::I16, 2);
            let b_rows = bx.emit_inst(Opcode::LShr, TypeId::I16, &[k.raw(), two.raw()], 0, InstFlags::NONE);
            let cfg = build_tilecfg(bx, &[(m, n), (m, k), (b_rows, n)]);
            let dst_ptr = tile_operand_ptr(bx, args[3]);
            let a_ptr = tile_operand_ptr(bx, args[4]);
            let b_ptr = tile_operand_ptr(bx, args[5]);
            let out_slot = bx.alloca(Size::from_bytes(1024), align64());
            bx.memset(out_slot, bx.const_u8(0), bx.const_usize(1024), align64(), MemFlags::empty());
            let out_ptr = bx.ensure_scalar(out_slot, TypeId::PTR);
            let s64 = bx.hoist_const_int(TypeId::I64, 64);
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: format!(
                        "ldtilecfg [{{0}}]; tileloadd tmm0, [{{1}} + {{5}}*1]; tileloadd tmm1, [{{2}} + {{5}}*1]; tileloadd tmm2, [{{3}} + {{5}}*1]; {mnem} tmm0, tmm1, tmm2; tilestored [{{4}} + {{5}}*1], tmm0; tilerelease"
                    ),
                    operands: vec![
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: cfg },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: dst_ptr },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: a_ptr },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: b_ptr },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: out_ptr },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: s64 },
                    ],
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                },
            );
            return Some(bx.load(ret_ty, out_slot, align64()));
        }
    }

    // 4. AMX-AVX512 row convert / move ops (6 reg + 6 imm + 6 `.internal`).
    if let Some(&(_, mnem, vty, is_imm)) = TILE_ROW_TABLE
        .iter()
        .find(|&&(k, _, _, im)| k == llvm_name || (!im && is_internal && k == base_name))
    {
        if !is_internal && args.len() == 2 {
            let tmm = const_imm8(bx, args[0])? & 7;
            let asm_data = if is_imm {
                let imm = const_imm8(bx, args[1])?;
                AsmData {
                    template: format!("{mnem} {{0}}, tmm{tmm}, {imm}"),
                    operands: vec![AsmOperandKind::LateOut {
                        constraint: "zmm_reg".to_owned(),
                        ty: vty,
                    }],
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                }
            } else {
                let row = read_ir_arg(bx, args[1], TypeId::I32);
                AsmData {
                    template: format!("{mnem} {{0}}, tmm{tmm}, {{1:e}}"),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "zmm_reg".to_owned(),
                            ty: vty,
                        },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: row },
                    ],
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                }
            };
            let res = bx.emit_inline_asm(vty, asm_data)?;
            return Some(wrap_vec_ret(bx, res, vty, ret_ty));
        }
        if is_internal && args.len() == 4 {
            let rows = read_ir_arg(bx, args[0], TypeId::I16);
            let colsb = read_ir_arg(bx, args[1], TypeId::I16);
            let src_ptr = tile_operand_ptr(bx, args[2]);
            let row = read_ir_arg(bx, args[3], TypeId::I32);
            let cfg = build_tilecfg(bx, &[(rows, colsb)]);
            let s64 = bx.hoist_const_int(TypeId::I64, 64);
            let res = bx.emit_inline_asm(
                vty,
                AsmData {
                    template: format!(
                        "ldtilecfg [{{1}}]; tileloadd tmm0, [{{2}} + {{3}}*1]; {mnem} {{0}}, tmm0, {{4:e}}; tilerelease"
                    ),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "zmm_reg".to_owned(),
                            ty: vty,
                        },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: cfg },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: src_ptr },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: s64 },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: row },
                    ],
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                },
            )?;
            return Some(wrap_vec_ret(bx, res, vty, ret_ty));
        }
    }

    None
}
