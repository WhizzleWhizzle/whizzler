//! Table-driven lowering engine for all 740 AVX-VNNI-INT8/16 and AVX-512
//! (F, BW, DQ, CD, VL, IFMA, VBMI, VBMI2, VNNI, BITALG, BF16, FP16, VP2INTERSECT)
//! `llvm.x86.*` intrinsics.

use rustc_codegen_ssa::mir::operand::OperandRef;
use wz_ir::{AsmData, AsmOperandKind, AsmOptions, InstFlags, Opcode, TypeId, ValueId};
use wz_target::X86_64Features;

use crate::builder::WzBuilder;
use crate::repr::{WzType, WzValue};

use super::x86_avx512_fp16::AVX512_FP16_TABLE;
use super::x86_avx512_tables::AVX512_MAIN_TABLE;
use super::{
    const_imm8, const_imm32, cur_fn_x86_features, pure_nomem_opts, read_ir_arg, read_vec_arg,
    reg_constraint_for_vec, side_effect_opts, wrap_int_ret, wrap_vec_ret,
};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(super) enum EncMode {
    Vex,
    Evex,
    DualIfma,
    DualVnni,
}

#[derive(Copy, Clone, Debug)]
pub(super) enum Kind {
    ScalarFmadd(TypeId),
    VComi(TypeId),
    Vp2Intersect { vty: TypeId, mask_bits: u8 },
    CvtPs2Ph { a_ty: TypeId, dst_ty: TypeId, mask_bits: u8, is_512: bool },
    Gather { dst_ty: TypeId, idx_ty: TypeId, mask_bits: u8 },
    Scatter { idx_ty: TypeId, src_ty: TypeId, mask_bits: u8 },
    MaskStore { data_ty: TypeId, mask_bits: u8 },
    MaskLoad { ret_ty: TypeId, mask_bits: u8 },
    GprFromVec { in_ty: TypeId, out_ty: TypeId, sae_only: bool },
    VecFromGpr { vec_ty: TypeId, gpr_ty: TypeId },
    FpClass { in_ty: TypeId, mask_bits: u8, masked: bool },
    KBinop { a_ty: TypeId, b_ty: TypeId, mask_bits: u8 },
    MaskCmp { a_ty: TypeId, b_ty: TypeId, mask_bits: u8, has_sae: bool },
    ComplexFma { vty: TypeId, mask_bits: u8, has_round: bool, zeroing: bool },
    ComplexMul { vty: TypeId, mask_bits: u8, has_round: bool },
    FixupImm { vty: TypeId, tbl_ty: TypeId, mask_bits: u8, has_sae: bool, zeroing: bool },
    TernAcc { mode: EncMode, acc_ty: TypeId, a_ty: TypeId, b_ty: TypeId },
    PermI2(TypeId),
    TernLog(TypeId),
    Fmadd512(TypeId),
    Unop { in_ty: TypeId, ret_ty: TypeId, has_round: bool, sae_only: bool },
    Binop { a_ty: TypeId, b_ty: TypeId, ret_ty: TypeId, swap: bool, has_round: bool, sae_only: bool },
    BinopImm { a_ty: TypeId, b_ty: TypeId, ret_ty: TypeId },
    MaskUnop { in_ty: TypeId, dst_ty: TypeId, mask_bits: u8, has_round: bool, sae_only: bool },
    MaskUnopImm { in_ty: TypeId, dst_ty: TypeId, mask_bits: u8, has_sae: bool },
    MaskBinop { a_ty: TypeId, b_ty: TypeId, dst_ty: TypeId, mask_bits: u8, has_round: bool, sae_only: bool },
    MaskBinopImm { a_ty: TypeId, b_ty: TypeId, dst_ty: TypeId, mask_bits: u8, imm_idx: u8, has_sae: bool },
}

#[derive(Copy, Clone)]
pub(super) struct Avx512Spec {
    pub llvm: &'static str,
    pub mnem: &'static str,
    pub kind: Kind,
}

fn find_spec(llvm_name: &str) -> Option<Avx512Spec> {
    AVX512_MAIN_TABLE
        .iter()
        .find(|s| s.llvm == llvm_name)
        .or_else(|| AVX512_FP16_TABLE.iter().find(|s| s.llvm == llvm_name))
        .copied()
}

#[cfg(test)]
pub(super) fn is_handled(llvm_name: &str) -> bool {
    find_spec(llvm_name).is_some()
}

fn tern_acc_prefix(mode: EncMode, feats: Option<X86_64Features>) -> &'static str {
    match mode {
        EncMode::Vex => "",
        EncMode::Evex => "{evex} ",
        EncMode::DualIfma => {
            if feats.is_some_and(|x| x.supports_avx512_ifma() && x.avx512vl) {
                "{evex} "
            } else {
                "{vex} "
            }
        }
        EncMode::DualVnni => {
            if feats.is_some_and(|x| x.supports_avx512_vnni() && x.avx512vl) {
                "{evex} "
            } else {
                "{vex} "
            }
        }
    }
}

fn mem_read_opts() -> AsmOptions {
    AsmOptions {
        pure_asm: false,
        nomem: false,
        readonly: true,
        nostack: true,
        preserves_flags: true,
        ..AsmOptions::default()
    }
}

fn kmov_spec(mask_bits: u8) -> (&'static str, TypeId, &'static str) {
    if mask_bits <= 16 {
        ("kmovw", TypeId::I32, ":e")
    } else if mask_bits == 32 {
        ("kmovd", TypeId::I32, ":e")
    } else {
        ("kmovq", TypeId::I64, ":r")
    }
}

fn read_mask_arg<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    arg: OperandRef<'tcx, WzValue>,
    mask_bits: u8,
) -> (ValueId, &'static str, &'static str) {
    let (kmov, gpr_ty, kmod) = kmov_spec(mask_bits);
    let src_ty = match mask_bits {
        8 => TypeId::I8,
        16 => TypeId::I16,
        32 => TypeId::I32,
        _ => TypeId::I64,
    };
    let raw = read_ir_arg(bx, arg, src_ty);
    let widened = if src_ty == gpr_ty {
        raw
    } else {
        bx.emit_inst(Opcode::ZExt, gpr_ty, &[raw.raw()], 0, InstFlags::NONE)
    };
    (widened, kmov, kmod)
}

fn round_sae_suffix<'a, 'tcx>(
    bx: &WzBuilder<'a, 'tcx>,
    arg: OperandRef<'tcx, WzValue>,
    sae_only: bool,
) -> Option<&'static str> {
    let v = const_imm32(bx, arg)?;
    // `_MM_FROUND_CUR_DIRECTION` = 4 (no override); `_MM_FROUND_NO_EXC` = 8 (`{sae}` / `{rn-sae}`);
    // 9 = `{rd-sae}`, 10 = `{ru-sae}`, 11 = `{rz-sae}`.
    if v == 4 {
        return Some("");
    }
    if sae_only {
        return Some(if (v & 8) != 0 { ", {sae}" } else { "" });
    }
    match v {
        8 => Some(", {rn-sae}"),
        9 => Some(", {rd-sae}"),
        10 => Some(", {ru-sae}"),
        11 => Some(", {rz-sae}"),
        _ => Some(""),
    }
}

pub(super) fn try_lower<'a, 'tcx>(
    bx: &mut WzBuilder<'a, 'tcx>,
    llvm_name: &str,
    args: &[OperandRef<'tcx, WzValue>],
    ret_ty: WzType,
) -> Option<WzValue> {
    let spec = find_spec(llvm_name)?;
    let mnem = spec.mnem;

    match spec.kind {
        Kind::ScalarFmadd(fty) => {
            if args.len() != 4 {
                return None;
            }
            let r_s = round_sae_suffix(bx, args[3], false)?;
            if fty == TypeId::F16 {
                let a16 = read_ir_arg(bx, args[0], TypeId::F16);
                let b16 = read_ir_arg(bx, args[1], TypeId::F16);
                let c16 = read_ir_arg(bx, args[2], TypeId::F16);
                let ai = bx.emit_inst(Opcode::Bitcast, TypeId::I16, &[a16.raw()], 0, InstFlags::NONE);
                let bi = bx.emit_inst(Opcode::Bitcast, TypeId::I16, &[b16.raw()], 0, InstFlags::NONE);
                let ci = bx.emit_inst(Opcode::Bitcast, TypeId::I16, &[c16.raw()], 0, InstFlags::NONE);
                let a32 = bx.emit_inst(Opcode::ZExt, TypeId::I32, &[ai.raw()], 0, InstFlags::NONE);
                let b32 = bx.emit_inst(Opcode::ZExt, TypeId::I32, &[bi.raw()], 0, InstFlags::NONE);
                let c32 = bx.emit_inst(Opcode::ZExt, TypeId::I32, &[ci.raw()], 0, InstFlags::NONE);
                let tok = bx.emit_inline_asm(
                    TypeId::TOKEN,
                    AsmData {
                        template: format!(
                            "vmovw {{1}}, {{4:e}}; vmovw {{2}}, {{5:e}}; vmovw {{3}}, {{6:e}}; {{evex}} {mnem} {{1}}, {{2}}, {{3}}{r_s}; vmovw {{0:e}}, {{1}}"
                        ),
                        operands: vec![
                            AsmOperandKind::LateOut { constraint: "reg".to_owned(), ty: TypeId::I32 },
                            AsmOperandKind::Out { constraint: "xmm_reg".to_owned(), ty: TypeId::V128_I16 },
                            AsmOperandKind::Out { constraint: "xmm_reg".to_owned(), ty: TypeId::V128_I16 },
                            AsmOperandKind::Out { constraint: "xmm_reg".to_owned(), ty: TypeId::V128_I16 },
                            AsmOperandKind::In { constraint: "reg".to_owned(), value: a32 },
                            AsmOperandKind::In { constraint: "reg".to_owned(), value: b32 },
                            AsmOperandKind::In { constraint: "reg".to_owned(), value: c32 },
                        ],
                        clobbers: Vec::new(),
                        options: pure_nomem_opts(),
                    },
                )?;
                let r32 = bx.emit_inst(Opcode::ExtractResult, TypeId::I32, &[tok.raw()], 0, InstFlags::NONE);
                let r16 = bx.emit_inst(Opcode::Trunc, TypeId::I16, &[r32.raw()], 0, InstFlags::NONE);
                let rf16 = bx.emit_inst(Opcode::Bitcast, TypeId::F16, &[r16.raw()], 0, InstFlags::NONE);
                return Some(bx.ssa(rf16, TypeId::F16));
            }
            let a = read_ir_arg(bx, args[0], fty);
            let b = read_ir_arg(bx, args[1], fty);
            let c = read_ir_arg(bx, args[2], fty);
            let res = bx.emit_inline_asm(
                fty,
                AsmData {
                    template: format!("{{evex}} {mnem} {{0}}, {{1}}, {{2}}{r_s}"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "xmm_reg".to_owned(),
                            in_value: a,
                            out_ty: fty,
                        },
                        AsmOperandKind::In { constraint: "xmm_reg".to_owned(), value: b },
                        AsmOperandKind::In { constraint: "xmm_reg".to_owned(), value: c },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            Some(bx.ssa(res, fty))
        }

        Kind::VComi(vty) => {
            if args.len() != 4 {
                return None;
            }
            let imm = const_imm8(bx, args[2])? & 0x1F;
            let sae_s = round_sae_suffix(bx, args[3], true)?;
            let a = read_vec_arg(bx, args[0], vty);
            let b = read_vec_arg(bx, args[1], vty);
            let res = bx.emit_inline_asm(
                TypeId::I32,
                AsmData {
                    template: format!("{{evex}} {mnem} k1, {{1}}, {{2}}{sae_s}, {imm}; kmovw {{0:e}}, k1"),
                    operands: vec![
                        AsmOperandKind::LateOut { constraint: "reg".to_owned(), ty: TypeId::I32 },
                        AsmOperandKind::In { constraint: "xmm_reg".to_owned(), value: a },
                        AsmOperandKind::In { constraint: "xmm_reg".to_owned(), value: b },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            Some(bx.ssa(res, TypeId::I32))
        }

        Kind::Vp2Intersect { vty, mask_bits } => {
            if args.len() != 2 {
                return None;
            }
            let a = read_vec_arg(bx, args[0], vty);
            let b = read_vec_arg(bx, args[1], vty);
            let c = reg_constraint_for_vec(vty);
            let tok = bx.emit_inline_asm(
                TypeId::TOKEN,
                AsmData {
                    template: format!("{{evex}} {mnem} k2, {{2}}, {{3}}; kmovw {{0:e}}, k2; kmovw {{1:e}}, k3"),
                    operands: vec![
                        AsmOperandKind::Out { constraint: "reg".to_owned(), ty: TypeId::I32 },
                        AsmOperandKind::Out { constraint: "reg".to_owned(), ty: TypeId::I32 },
                        AsmOperandKind::In { constraint: c.to_owned(), value: a },
                        AsmOperandKind::In { constraint: c.to_owned(), value: b },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            let r0 = bx.emit_inst(Opcode::ExtractResult, TypeId::I32, &[tok.raw()], 0, InstFlags::NONE);
            let r1 = bx.emit_inst(Opcode::ExtractResult, TypeId::I32, &[tok.raw()], 1, InstFlags::NONE);
            let mty = if mask_bits == 16 { TypeId::I16 } else { TypeId::I8 };
            let m0 = bx.emit_inst(Opcode::Trunc, mty, &[r0.raw()], 0, InstFlags::NONE);
            let m1 = bx.emit_inst(Opcode::Trunc, mty, &[r1.raw()], 0, InstFlags::NONE);
            let pair_ty = match ret_ty {
                WzType::Ir(t) if t.is_pair() => ret_ty,
                _ => WzType::Ir(TypeId::pair(mty, mty)?),
            };
            Some(bx.cx.state.borrow_mut().intern_agg_val(
                pair_ty,
                vec![bx.ssa(m0, mty), bx.ssa(m1, mty)],
            ))
        }

        Kind::CvtPs2Ph { a_ty, dst_ty, mask_bits, is_512 } => {
            if args.len() != 4 {
                return None;
            }
            let raw_imm = const_imm8(bx, args[1])?;
            let (sae_s, imm8) = if is_512 {
                (if (raw_imm & 8) != 0 { ", {sae}" } else { "" }, raw_imm & 7)
            } else {
                ("", raw_imm)
            };
            let a = read_vec_arg(bx, args[0], a_ty);
            let src = read_vec_arg(bx, args[2], dst_ty);
            let (mask, kmov, kmod) = read_mask_arg(bx, args[3], mask_bits);
            let res = bx.emit_inline_asm(
                dst_ty,
                AsmData {
                    template: format!("{kmov} k1, {{2{kmod}}}; {{evex}} {mnem} {{0}} {{k1}}, {{1}}{sae_s}, {imm8}"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: reg_constraint_for_vec(dst_ty).to_owned(),
                            in_value: src,
                            out_ty: dst_ty,
                        },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(a_ty).to_owned(),
                            value: a,
                        },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: mask },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            Some(wrap_vec_ret(bx, res, dst_ty, ret_ty))
        }

        Kind::Gather { dst_ty, idx_ty, mask_bits } => {
            if args.len() != 5 {
                return None;
            }
            let scale = const_imm8(bx, args[4])?;
            if !matches!(scale, 1 | 2 | 4 | 8) {
                return None;
            }
            let src = read_vec_arg(bx, args[0], dst_ty);
            let ptr = read_ir_arg(bx, args[1], TypeId::PTR);
            let idx = read_vec_arg(bx, args[2], idx_ty);
            let (mask, kmov, kmod) = read_mask_arg(bx, args[3], mask_bits);
            let dc = reg_constraint_for_vec(dst_ty);
            let ic = reg_constraint_for_vec(idx_ty);
            // Use VEX `vmovdqa` for 128/256-bit copies so AVX-512F-only `gather.qp{i,s}.512`
            // (256-bit `ymm` destination without AVX-512VL) never emits an AVX-512VL EVEX copy.
            let copy_op = if dc == "zmm_reg" { "{evex} vmovdqa64" } else { "vmovdqa" };
            // Earlyclobber `Out` guarantees `dst != vindex` (required by EVEX gather).
            let res = bx.emit_inline_asm(
                dst_ty,
                AsmData {
                    template: format!(
                        "{copy_op} {{0}}, {{1}}; {kmov} k1, {{4{kmod}}}; {{evex}} {mnem} {{0}} {{k1}}, [{{2}} + {{3}}*{scale}]"
                    ),
                    operands: vec![
                        AsmOperandKind::Out { constraint: dc.to_owned(), ty: dst_ty },
                        AsmOperandKind::In { constraint: dc.to_owned(), value: src },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: ptr },
                        AsmOperandKind::In { constraint: ic.to_owned(), value: idx },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: mask },
                    ],
                    clobbers: Vec::new(),
                    options: mem_read_opts(),
                },
            )?;
            Some(wrap_vec_ret(bx, res, dst_ty, ret_ty))
        }

        Kind::Scatter { idx_ty, src_ty, mask_bits } => {
            if args.len() != 5 {
                return None;
            }
            let scale = const_imm8(bx, args[4])?;
            if !matches!(scale, 1 | 2 | 4 | 8) {
                return None;
            }
            let ptr = read_ir_arg(bx, args[0], TypeId::PTR);
            let (mask, kmov, kmod) = read_mask_arg(bx, args[1], mask_bits);
            let idx = read_vec_arg(bx, args[2], idx_ty);
            let src = read_vec_arg(bx, args[3], src_ty);
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: format!(
                        "{kmov} k1, {{1{kmod}}}; {{evex}} {mnem} [{{0}} + {{2}}*{scale}] {{k1}}, {{3}}"
                    ),
                    operands: vec![
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: ptr },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: mask },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(idx_ty).to_owned(),
                            value: idx,
                        },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(src_ty).to_owned(),
                            value: src,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                },
            );
            Some(WzValue::Zst)
        }

        Kind::MaskStore { data_ty, mask_bits } => {
            if args.len() != 3 {
                return None;
            }
            let ptr = read_ir_arg(bx, args[0], TypeId::PTR);
            let data = read_vec_arg(bx, args[1], data_ty);
            let (mask, kmov, kmod) = read_mask_arg(bx, args[2], mask_bits);
            bx.emit_inline_asm(
                TypeId::VOID,
                AsmData {
                    template: format!("{kmov} k1, {{2{kmod}}}; {{evex}} {mnem} [{{0}}] {{k1}}, {{1}}"),
                    operands: vec![
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: ptr },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(data_ty).to_owned(),
                            value: data,
                        },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: mask },
                    ],
                    clobbers: Vec::new(),
                    options: side_effect_opts(true),
                },
            );
            Some(WzValue::Zst)
        }

        Kind::MaskLoad { ret_ty: vty, mask_bits } => {
            if args.len() != 3 {
                return None;
            }
            let ptr = read_ir_arg(bx, args[0], TypeId::PTR);
            let passthru = read_vec_arg(bx, args[1], vty);
            let (mask, kmov, kmod) = read_mask_arg(bx, args[2], mask_bits);
            let res = bx.emit_inline_asm(
                vty,
                AsmData {
                    template: format!("{kmov} k1, {{2{kmod}}}; {{evex}} {mnem} {{0}} {{k1}}, [{{1}}]"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: reg_constraint_for_vec(vty).to_owned(),
                            in_value: passthru,
                            out_ty: vty,
                        },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: ptr },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: mask },
                    ],
                    clobbers: Vec::new(),
                    options: mem_read_opts(),
                },
            )?;
            Some(wrap_vec_ret(bx, res, vty, ret_ty))
        }

        Kind::GprFromVec { in_ty, out_ty, sae_only } => {
            if args.len() != 2 {
                return None;
            }
            let r_s = round_sae_suffix(bx, args[1], sae_only)?;
            let a = read_vec_arg(bx, args[0], in_ty);
            let gmod = if out_ty == TypeId::I64 { ":r" } else { ":e" };
            let res = bx.emit_inline_asm(
                out_ty,
                AsmData {
                    template: format!("{{evex}} {mnem} {{0{gmod}}}, {{1}}{r_s}"),
                    operands: vec![
                        AsmOperandKind::LateOut { constraint: "reg".to_owned(), ty: out_ty },
                        AsmOperandKind::In { constraint: "xmm_reg".to_owned(), value: a },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            Some(wrap_int_ret(bx, res, out_ty, ret_ty))
        }

        Kind::VecFromGpr { vec_ty, gpr_ty } => {
            if args.len() != 3 {
                return None;
            }
            let r_s = round_sae_suffix(bx, args[2], false)?;
            let a = read_vec_arg(bx, args[0], vec_ty);
            let b = read_ir_arg(bx, args[1], gpr_ty);
            let gmod = if gpr_ty == TypeId::I64 { ":r" } else { ":e" };
            let res = bx.emit_inline_asm(
                vec_ty,
                AsmData {
                    template: format!("{{evex}} {mnem} {{0}}, {{1}}, {{2{gmod}}}{r_s}"),
                    operands: vec![
                        AsmOperandKind::LateOut { constraint: "xmm_reg".to_owned(), ty: vec_ty },
                        AsmOperandKind::In { constraint: "xmm_reg".to_owned(), value: a },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: b },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            Some(wrap_vec_ret(bx, res, vec_ty, ret_ty))
        }

        Kind::FpClass { in_ty, mask_bits, masked } => {
            let expected = if masked { 3 } else { 2 };
            if args.len() != expected {
                return None;
            }
            let imm = const_imm8(bx, args[1])?;
            let a = read_vec_arg(bx, args[0], in_ty);
            let (kmov, gpr_ty, kmod) = kmov_spec(mask_bits);
            let c = reg_constraint_for_vec(in_ty);
            let asm_data = if masked {
                let (mask, _, _) = read_mask_arg(bx, args[2], mask_bits);
                AsmData {
                    template: format!(
                        "{kmov} k2, {{2{kmod}}}; {{evex}} {mnem} k1 {{k2}}, {{1}}, {imm}; {kmov} {{0{kmod}}}, k1"
                    ),
                    operands: vec![
                        AsmOperandKind::LateOut { constraint: "reg".to_owned(), ty: gpr_ty },
                        AsmOperandKind::In { constraint: c.to_owned(), value: a },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: mask },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                }
            } else {
                AsmData {
                    template: format!("{{evex}} {mnem} k1, {{1}}, {imm}; {kmov} {{0{kmod}}}, k1"),
                    operands: vec![
                        AsmOperandKind::LateOut { constraint: "reg".to_owned(), ty: gpr_ty },
                        AsmOperandKind::In { constraint: c.to_owned(), value: a },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                }
            };
            let res = bx.emit_inline_asm(gpr_ty, asm_data)?;
            Some(wrap_int_ret(bx, res, gpr_ty, ret_ty))
        }

        Kind::KBinop { a_ty, b_ty, mask_bits } => {
            if args.len() != 2 {
                return None;
            }
            let a = read_vec_arg(bx, args[0], a_ty);
            let b = read_vec_arg(bx, args[1], b_ty);
            let (kmov, gpr_ty, kmod) = kmov_spec(mask_bits);
            let res = bx.emit_inline_asm(
                gpr_ty,
                AsmData {
                    template: format!("{{evex}} {mnem} k1, {{1}}, {{2}}; {kmov} {{0{kmod}}}, k1"),
                    operands: vec![
                        AsmOperandKind::LateOut { constraint: "reg".to_owned(), ty: gpr_ty },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(a_ty).to_owned(),
                            value: a,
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
            Some(wrap_int_ret(bx, res, gpr_ty, ret_ty))
        }

        Kind::MaskCmp { a_ty, b_ty, mask_bits, has_sae } => {
            let expected = if has_sae { 5 } else { 4 };
            if args.len() != expected {
                return None;
            }
            let imm = const_imm8(bx, args[2])?;
            let sae_s = if has_sae {
                round_sae_suffix(bx, args[4], true)?
            } else {
                ""
            };
            let a = read_vec_arg(bx, args[0], a_ty);
            let b = read_vec_arg(bx, args[1], b_ty);
            let (mask, kmov, kmod) = read_mask_arg(bx, args[3], mask_bits);
            let (_, gpr_ty, _) = kmov_spec(mask_bits);
            let res = bx.emit_inline_asm(
                gpr_ty,
                AsmData {
                    template: format!(
                        "{kmov} k2, {{3{kmod}}}; {{evex}} {mnem} k1 {{k2}}, {{1}}, {{2}}{sae_s}, {imm}; {kmov} {{0{kmod}}}, k1"
                    ),
                    operands: vec![
                        AsmOperandKind::LateOut { constraint: "reg".to_owned(), ty: gpr_ty },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(a_ty).to_owned(),
                            value: a,
                        },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(b_ty).to_owned(),
                            value: b,
                        },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: mask },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            Some(wrap_int_ret(bx, res, gpr_ty, ret_ty))
        }

        Kind::ComplexFma { vty, mask_bits, has_round, zeroing } => {
            let expected = if has_round { 5 } else { 4 };
            if args.len() != expected {
                return None;
            }
            let r_s = if has_round {
                round_sae_suffix(bx, args[4], false)?
            } else {
                ""
            };
            let a = read_vec_arg(bx, args[0], vty);
            let b = read_vec_arg(bx, args[1], vty);
            let c_acc = read_vec_arg(bx, args[2], vty);
            let (mask, kmov, kmod) = read_mask_arg(bx, args[3], mask_bits);
            let vc = reg_constraint_for_vec(vty);
            let copy_op = if vc == "zmm_reg" { "{evex} vmovdqa64" } else { "vmovdqa" };
            let z_s = if zeroing { "{z}" } else { "" };
            // Earlyclobber `Out` guarantees `dst != src1` and `dst != src2` (Intel SDM requirement).
            let res = bx.emit_inline_asm(
                vty,
                AsmData {
                    template: format!(
                        "{copy_op} {{0}}, {{3}}; {kmov} k1, {{4{kmod}}}; {{evex}} {mnem} {{0}} {{k1}}{z_s}, {{1}}, {{2}}{r_s}"
                    ),
                    operands: vec![
                        AsmOperandKind::Out { constraint: vc.to_owned(), ty: vty },
                        AsmOperandKind::In { constraint: vc.to_owned(), value: a },
                        AsmOperandKind::In { constraint: vc.to_owned(), value: b },
                        AsmOperandKind::In { constraint: vc.to_owned(), value: c_acc },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: mask },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            Some(wrap_vec_ret(bx, res, vty, ret_ty))
        }

        Kind::ComplexMul { vty, mask_bits, has_round } => {
            let expected = if has_round { 5 } else { 4 };
            if args.len() != expected {
                return None;
            }
            let r_s = if has_round {
                round_sae_suffix(bx, args[4], false)?
            } else {
                ""
            };
            let a = read_vec_arg(bx, args[0], vty);
            let b = read_vec_arg(bx, args[1], vty);
            let src = read_vec_arg(bx, args[2], vty);
            let (mask, kmov, kmod) = read_mask_arg(bx, args[3], mask_bits);
            let vc = reg_constraint_for_vec(vty);
            let copy_op = if vc == "zmm_reg" { "{evex} vmovdqa64" } else { "vmovdqa" };
            let res = bx.emit_inline_asm(
                vty,
                AsmData {
                    template: format!(
                        "{copy_op} {{0}}, {{3}}; {kmov} k1, {{4{kmod}}}; {{evex}} {mnem} {{0}} {{k1}}, {{1}}, {{2}}{r_s}"
                    ),
                    operands: vec![
                        AsmOperandKind::Out { constraint: vc.to_owned(), ty: vty },
                        AsmOperandKind::In { constraint: vc.to_owned(), value: a },
                        AsmOperandKind::In { constraint: vc.to_owned(), value: b },
                        AsmOperandKind::In { constraint: vc.to_owned(), value: src },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: mask },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            Some(wrap_vec_ret(bx, res, vty, ret_ty))
        }

        Kind::FixupImm { vty, tbl_ty, mask_bits, has_sae, zeroing } => {
            let expected = if has_sae { 6 } else { 5 };
            if args.len() != expected {
                return None;
            }
            let imm = const_imm8(bx, args[3])?;
            let sae_s = if has_sae {
                round_sae_suffix(bx, args[5], true)?
            } else {
                ""
            };
            let z_s = if zeroing { "{z}" } else { "" };
            let a = read_vec_arg(bx, args[0], vty);
            let b = read_vec_arg(bx, args[1], vty);
            let c = read_vec_arg(bx, args[2], tbl_ty);
            let (mask, kmov, kmod) = read_mask_arg(bx, args[4], mask_bits);
            let vc = reg_constraint_for_vec(vty);
            let res = bx.emit_inline_asm(
                vty,
                AsmData {
                    template: format!("{kmov} k1, {{3{kmod}}}; {{evex}} {mnem} {{0}} {{k1}}{z_s}, {{1}}, {{2}}{sae_s}, {imm}"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: vc.to_owned(),
                            in_value: a,
                            out_ty: vty,
                        },
                        AsmOperandKind::In { constraint: vc.to_owned(), value: b },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(tbl_ty).to_owned(),
                            value: c,
                        },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: mask },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            Some(wrap_vec_ret(bx, res, vty, ret_ty))
        }

        Kind::TernAcc { mode, acc_ty, a_ty, b_ty } => {
            if args.len() != 3 {
                return None;
            }
            let acc = read_vec_arg(bx, args[0], acc_ty);
            let a = read_vec_arg(bx, args[1], a_ty);
            let b = read_vec_arg(bx, args[2], b_ty);
            let pfx = tern_acc_prefix(mode, cur_fn_x86_features(bx));
            let res = bx.emit_inline_asm(
                acc_ty,
                AsmData {
                    template: format!("{pfx}{mnem} {{0}}, {{1}}, {{2}}"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: reg_constraint_for_vec(acc_ty).to_owned(),
                            in_value: acc,
                            out_ty: acc_ty,
                        },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(a_ty).to_owned(),
                            value: a,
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
            Some(wrap_vec_ret(bx, res, acc_ty, ret_ty))
        }

        Kind::PermI2(vty) => {
            if args.len() != 3 {
                return None;
            }
            let a = read_vec_arg(bx, args[0], vty);
            let idx = read_vec_arg(bx, args[1], vty);
            let b = read_vec_arg(bx, args[2], vty);
            let c = reg_constraint_for_vec(vty);
            let res = bx.emit_inline_asm(
                vty,
                AsmData {
                    template: format!("{{evex}} {mnem} {{0}}, {{1}}, {{2}}"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: c.to_owned(),
                            in_value: idx,
                            out_ty: vty,
                        },
                        AsmOperandKind::In { constraint: c.to_owned(), value: a },
                        AsmOperandKind::In { constraint: c.to_owned(), value: b },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            Some(wrap_vec_ret(bx, res, vty, ret_ty))
        }

        Kind::TernLog(vty) => {
            if args.len() != 4 {
                return None;
            }
            let imm = const_imm8(bx, args[3])?;
            let a = read_vec_arg(bx, args[0], vty);
            let b = read_vec_arg(bx, args[1], vty);
            let c = read_vec_arg(bx, args[2], vty);
            let vc = reg_constraint_for_vec(vty);
            let res = bx.emit_inline_asm(
                vty,
                AsmData {
                    template: format!("{{evex}} {mnem} {{0}}, {{1}}, {{2}}, {imm}"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: vc.to_owned(),
                            in_value: a,
                            out_ty: vty,
                        },
                        AsmOperandKind::In { constraint: vc.to_owned(), value: b },
                        AsmOperandKind::In { constraint: vc.to_owned(), value: c },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            Some(wrap_vec_ret(bx, res, vty, ret_ty))
        }

        Kind::Fmadd512(vty) => {
            if args.len() != 4 {
                return None;
            }
            let r_s = round_sae_suffix(bx, args[3], false)?;
            let a = read_vec_arg(bx, args[0], vty);
            let b = read_vec_arg(bx, args[1], vty);
            let c = read_vec_arg(bx, args[2], vty);
            let vc = reg_constraint_for_vec(vty);
            let res = bx.emit_inline_asm(
                vty,
                AsmData {
                    template: format!("{{evex}} {mnem} {{0}}, {{1}}, {{2}}{r_s}"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: vc.to_owned(),
                            in_value: a,
                            out_ty: vty,
                        },
                        AsmOperandKind::In { constraint: vc.to_owned(), value: b },
                        AsmOperandKind::In { constraint: vc.to_owned(), value: c },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            Some(wrap_vec_ret(bx, res, vty, ret_ty))
        }

        Kind::Unop { in_ty, ret_ty: dst_ty, has_round, sae_only } => {
            let expected = if has_round { 2 } else { 1 };
            if args.len() != expected {
                return None;
            }
            let r_s = if has_round {
                round_sae_suffix(bx, args[1], sae_only)?
            } else {
                ""
            };
            let a = read_vec_arg(bx, args[0], in_ty);
            let res = bx.emit_inline_asm(
                dst_ty,
                AsmData {
                    template: format!("{{evex}} {mnem} {{0}}, {{1}}{r_s}"),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: reg_constraint_for_vec(dst_ty).to_owned(),
                            ty: dst_ty,
                        },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(in_ty).to_owned(),
                            value: a,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            Some(wrap_vec_ret(bx, res, dst_ty, ret_ty))
        }

        Kind::Binop { a_ty, b_ty, ret_ty: dst_ty, swap, has_round, sae_only } => {
            let expected = if has_round { 3 } else { 2 };
            if args.len() != expected {
                return None;
            }
            let r_s = if has_round {
                round_sae_suffix(bx, args[2], sae_only)?
            } else {
                ""
            };
            let (s1, s1_ty, s2, s2_ty) = if swap {
                (read_vec_arg(bx, args[1], b_ty), b_ty, read_vec_arg(bx, args[0], a_ty), a_ty)
            } else {
                (read_vec_arg(bx, args[0], a_ty), a_ty, read_vec_arg(bx, args[1], b_ty), b_ty)
            };
            let res = bx.emit_inline_asm(
                dst_ty,
                AsmData {
                    template: format!("{{evex}} {mnem} {{0}}, {{1}}, {{2}}{r_s}"),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: reg_constraint_for_vec(dst_ty).to_owned(),
                            ty: dst_ty,
                        },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(s1_ty).to_owned(),
                            value: s1,
                        },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(s2_ty).to_owned(),
                            value: s2,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            Some(wrap_vec_ret(bx, res, dst_ty, ret_ty))
        }

        Kind::BinopImm { a_ty, b_ty, ret_ty: dst_ty } => {
            if args.len() != 3 {
                return None;
            }
            let imm = const_imm8(bx, args[2])?;
            let a = read_vec_arg(bx, args[0], a_ty);
            let b = read_vec_arg(bx, args[1], b_ty);
            let res = bx.emit_inline_asm(
                dst_ty,
                AsmData {
                    template: format!("{{evex}} {mnem} {{0}}, {{1}}, {{2}}, {imm}"),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: reg_constraint_for_vec(dst_ty).to_owned(),
                            ty: dst_ty,
                        },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(a_ty).to_owned(),
                            value: a,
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
            Some(wrap_vec_ret(bx, res, dst_ty, ret_ty))
        }

        Kind::MaskUnop { in_ty, dst_ty, mask_bits, has_round, sae_only } => {
            let expected = if has_round { 4 } else { 3 };
            if args.len() != expected {
                return None;
            }
            let r_s = if has_round {
                round_sae_suffix(bx, args[3], sae_only)?
            } else {
                ""
            };
            let a = read_vec_arg(bx, args[0], in_ty);
            let src = read_vec_arg(bx, args[1], dst_ty);
            let (mask, kmov, kmod) = read_mask_arg(bx, args[2], mask_bits);
            let res = bx.emit_inline_asm(
                dst_ty,
                AsmData {
                    template: format!("{kmov} k1, {{2{kmod}}}; {{evex}} {mnem} {{0}} {{k1}}, {{1}}{r_s}"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: reg_constraint_for_vec(dst_ty).to_owned(),
                            in_value: src,
                            out_ty: dst_ty,
                        },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(in_ty).to_owned(),
                            value: a,
                        },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: mask },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            Some(wrap_vec_ret(bx, res, dst_ty, ret_ty))
        }

        Kind::MaskUnopImm { in_ty, dst_ty, mask_bits, has_sae } => {
            let expected = if has_sae { 5 } else { 4 };
            if args.len() != expected {
                return None;
            }
            let imm = const_imm8(bx, args[1])?;
            let sae_s = if has_sae {
                round_sae_suffix(bx, args[4], true)?
            } else {
                ""
            };
            let a = read_vec_arg(bx, args[0], in_ty);
            let src = read_vec_arg(bx, args[2], dst_ty);
            let (mask, kmov, kmod) = read_mask_arg(bx, args[3], mask_bits);
            let res = bx.emit_inline_asm(
                dst_ty,
                AsmData {
                    template: format!("{kmov} k1, {{2{kmod}}}; {{evex}} {mnem} {{0}} {{k1}}, {{1}}{sae_s}, {imm}"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: reg_constraint_for_vec(dst_ty).to_owned(),
                            in_value: src,
                            out_ty: dst_ty,
                        },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(in_ty).to_owned(),
                            value: a,
                        },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: mask },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            Some(wrap_vec_ret(bx, res, dst_ty, ret_ty))
        }

        Kind::MaskBinop { a_ty, b_ty, dst_ty, mask_bits, has_round, sae_only } => {
            let expected = if has_round { 5 } else { 4 };
            if args.len() != expected {
                return None;
            }
            let r_s = if has_round {
                round_sae_suffix(bx, args[4], sae_only)?
            } else {
                ""
            };
            let a = read_vec_arg(bx, args[0], a_ty);
            let b = read_vec_arg(bx, args[1], b_ty);
            let src = read_vec_arg(bx, args[2], dst_ty);
            let (mask, kmov, kmod) = read_mask_arg(bx, args[3], mask_bits);
            let res = bx.emit_inline_asm(
                dst_ty,
                AsmData {
                    template: format!("{kmov} k1, {{3{kmod}}}; {{evex}} {mnem} {{0}} {{k1}}, {{1}}, {{2}}{r_s}"),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: reg_constraint_for_vec(dst_ty).to_owned(),
                            in_value: src,
                            out_ty: dst_ty,
                        },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(a_ty).to_owned(),
                            value: a,
                        },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(b_ty).to_owned(),
                            value: b,
                        },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: mask },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            Some(wrap_vec_ret(bx, res, dst_ty, ret_ty))
        }

        Kind::MaskBinopImm { a_ty, b_ty, dst_ty, mask_bits, imm_idx, has_sae } => {
            let expected = if has_sae { 6 } else { 5 };
            if args.len() != expected {
                return None;
            }
            let (imm_arg, src_arg, mask_arg) = if imm_idx == 2 {
                (args[2], args[3], args[4])
            } else {
                (args[4], args[2], args[3])
            };
            let imm = const_imm8(bx, imm_arg)?;
            let sae_s = if has_sae {
                round_sae_suffix(bx, args[5], true)?
            } else {
                ""
            };
            let a = read_vec_arg(bx, args[0], a_ty);
            let b = read_vec_arg(bx, args[1], b_ty);
            let src = read_vec_arg(bx, src_arg, dst_ty);
            let (mask, kmov, kmod) = read_mask_arg(bx, mask_arg, mask_bits);
            let res = bx.emit_inline_asm(
                dst_ty,
                AsmData {
                    template: format!(
                        "{kmov} k1, {{3{kmod}}}; {{evex}} {mnem} {{0}} {{k1}}, {{1}}, {{2}}{sae_s}, {imm}"
                    ),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: reg_constraint_for_vec(dst_ty).to_owned(),
                            in_value: src,
                            out_ty: dst_ty,
                        },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(a_ty).to_owned(),
                            value: a,
                        },
                        AsmOperandKind::In {
                            constraint: reg_constraint_for_vec(b_ty).to_owned(),
                            value: b,
                        },
                        AsmOperandKind::In { constraint: "reg".to_owned(), value: mask },
                    ],
                    clobbers: Vec::new(),
                    options: pure_nomem_opts(),
                },
            )?;
            Some(wrap_vec_ret(bx, res, dst_ty, ret_ty))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixupimm_zeroing_dual_modes_and_fp16_vcvtph2uw_sae_flags() {
        let mut maskz_count = 0usize;
        let mut mask_count = 0usize;
        let mut dual_ifma = 0usize;
        let mut dual_vnni = 0usize;
        for s in AVX512_MAIN_TABLE {
            if let Kind::FixupImm { zeroing, .. } = s.kind {
                if s.llvm.contains(".maskz.") {
                    assert!(zeroing, "`{}` must set zeroing = true", s.llvm);
                    maskz_count += 1;
                } else {
                    assert!(!zeroing, "`{}` must set zeroing = false", s.llvm);
                    mask_count += 1;
                }
            }
            if let Kind::TernAcc { mode, .. } = s.kind {
                if mode == EncMode::DualIfma {
                    assert!(s.mnem.starts_with("vpmadd52"), "unexpected DualIfma `{}`", s.llvm);
                    dual_ifma += 1;
                } else if mode == EncMode::DualVnni {
                    assert!(s.mnem.starts_with("vpdp"), "unexpected DualVnni `{}`", s.llvm);
                    dual_vnni += 1;
                }
            }
        }
        assert_eq!(maskz_count, 8, "expected all 8 maskz.fixupimm intrinsics");
        assert_eq!(mask_count, 8, "expected all 8 mask.fixupimm intrinsics");
        assert!(dual_ifma >= 4, "expected vpmadd52 128/256 DualIfma intrinsics");
        assert!(dual_vnni >= 8, "expected vpdp 128/256 DualVnni intrinsics");

        let ph2uw = AVX512_FP16_TABLE
            .iter()
            .find(|s| s.llvm == "llvm.x86.avx512fp16.mask.vcvtph2uw.512")
            .expect("vcvtph2uw.512 spec missing");
        assert!(
            matches!(ph2uw.kind, Kind::MaskUnop { has_round: true, sae_only: false, .. }),
            "vcvtph2uw.512 must accept full rounding modes (sae_only = false)"
        );
    }

    #[test]
    fn dual_ifma_and_dual_vnni_prefix_selection_matrix() {
        let mut f_vl_only = X86_64Features::x86_64_v3();
        f_vl_only.avx512f = true;
        f_vl_only.avx512vl = true;
        // AVX-512F+VL without IFMA/VNNI must select `{vex}` (never EVEX `#UD`).
        assert_eq!(tern_acc_prefix(EncMode::DualIfma, Some(f_vl_only)), "{vex} ");
        assert_eq!(tern_acc_prefix(EncMode::DualVnni, Some(f_vl_only)), "{vex} ");

        let mut f_ifma = f_vl_only;
        f_ifma.avx512_ifma = true;
        assert_eq!(tern_acc_prefix(EncMode::DualIfma, Some(f_ifma)), "{evex} ");
        assert_eq!(tern_acc_prefix(EncMode::DualVnni, Some(f_ifma)), "{vex} ");

        let mut f_vnni = f_vl_only;
        f_vnni.avx512_vnni = true;
        assert_eq!(tern_acc_prefix(EncMode::DualIfma, Some(f_vnni)), "{vex} ");
        assert_eq!(tern_acc_prefix(EncMode::DualVnni, Some(f_vnni)), "{evex} ");

        // Without `avx512vl`, 128/256-bit dual ops must stay VEX even if `avx512_ifma`/`vnni` is set.
        let mut f_no_vl = X86_64Features::x86_64_v3();
        f_no_vl.avx512f = true;
        f_no_vl.avx512_ifma = true;
        f_no_vl.avx512_vnni = true;
        assert_eq!(tern_acc_prefix(EncMode::DualIfma, Some(f_no_vl)), "{vex} ");
        assert_eq!(tern_acc_prefix(EncMode::DualVnni, Some(f_no_vl)), "{vex} ");
    }

    #[test]
    fn issue_20_roaring_avx512_intrinsics_are_mapped() {
        let perm = find_spec("llvm.x86.avx512.permvar.qi.128")
            .expect("llvm.x86.avx512.permvar.qi.128 must be registered");
        assert_eq!(perm.mnem, "vpermb");
        assert!(matches!(
            perm.kind,
            Kind::Binop {
                a_ty: TypeId::V128_I8,
                b_ty: TypeId::V128_I8,
                ret_ty: TypeId::V128_I8,
                swap: true,
                has_round: false,
                sae_only: false,
            }
        ));

        let compress = find_spec("llvm.x86.avx512.mask.compress.w.128")
            .expect("llvm.x86.avx512.mask.compress.w.128 must be registered");
        assert_eq!(compress.mnem, "vpcompressw");
        assert!(matches!(
            compress.kind,
            Kind::MaskUnop {
                in_ty: TypeId::V128_I16,
                dst_ty: TypeId::V128_I16,
                mask_bits: 8,
                has_round: false,
                sae_only: false,
            }
        ));
    }
}
