//! Full scalar IEEE-754 binary16 (`TypeId::F16`) instruction selection for `wz-x86_64`.
//!
//! # Representation & ABI
//! - Register representation: low 16 bits of `RegClass::Vec128` (`xmm`), matching both
//!   System V AMD64 ABI (rev 1.0 `_Float16`) and Windows x64 (`Win64`) FP register passing
//!   (`xmm0..xmm7` / `xmm0..xmm3`, return in `xmm0`, 8-byte stack slots).
//! - Memory representation: 2 bytes (`GprSize::B16`), loaded via `movzx r32, word ptr [addr]`
//!   + `movd xmm, r32` and stored via `movd r32, xmm` + `mov word ptr [addr], r16`.
//! - Every `f16` consumer only relies on bits `0..15` of the `xmm` register (zero-extending
//!   with `movzx` on extraction) so external callers leaving garbage in bits `16..127` never
//!   corrupt results, and every `f16` producer zeroes bits `16..127`.
//!
//! # Conversion Precision & Hardware Fast Paths
//! - Hardware `F16C + AVX` (`ctx.features.f16c && ctx.features.supports_avx()`): uses
//!   `vcvtph2ps` and `vcvtps2ph(..., imm8 = 0 [RNE])` via `ScalarCvtKind::{F16ToF32, F32ToF16}`.
//! - Portable baseline SSE2 fallback (`!f16c`): 100% IEEE-754 bit-exact inline conversions
//!   with zero external libcall dependencies (links cleanly on Windows MSVC, Linux, macOS):
//!   - `f16 -> f32`: exact normals, inf/quieted-NaN payload, signed zero, and exact `mant * 2^-24`
//!     subnormals (matching hardware `vcvtph2ps` bit-for-bit across all 65,536 `u16` values).
//!   - `f32 -> f16`: exact round-to-nearest-even (RNE) normals, overflow -> `±Inf`, quieted NaN
//!     with payload, and hardware-exact `(|x| + 0.5f32).to_bits() - 0x3F00_0000` subnormals.
//!   - `f64 -> f16`: Boldo-Melquiond round-to-odd `f64 -> f32` followed by `f32 -> f16`
//!     eliminates double-rounding on every `f64` input.
//!   - `Fma(f16)`: exact `f16 -> f64` multiply + add followed by single-rounded `f64 -> f16`
//!     (zero double rounding, zero libcalls, works on baseline SSE2 without hardware FMA).

use wz_ir::{FCmpPred, Inst, Opcode, TypeId, ValueId};
use wz_regalloc::{Operand, RegClass, RematKind, VReg};

use crate::CodegenError;
use crate::enc::regs::{Cc, GprSize, VecWidth};
use crate::vcode::{
    AluOp, MKind, ScalarCvtKind, ScalarFpOp, VAddr, def_any, def_tied, early_clobber_any, use_any,
};

use super::LowerCtx;
use super::scalar::{emit_alu_ri, emit_alu_rr};

/// Returns `true` when hardware F16C (`vcvtph2ps`/`vcvtps2ph`) is available.
#[inline]
fn has_hw_f16c(ctx: &LowerCtx<'_>) -> bool {
    ctx.features.f16c && ctx.features.supports_avx()
}

/// Zero-extends the low 16 bits of `src` (`Gpr64`) into a fresh `Gpr64` (`bits 16..63 == 0`).
fn zext16(ctx: &mut LowerCtx<'_>, src: VReg) -> VReg {
    let dst = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::MovExtend {
            src_size: GprSize::B16,
            dst_size: GprSize::B32,
            signed: false,
        },
        &[use_any(src), def_any(dst)],
    );
    dst
}

/// Extracts the raw binary16 bits from an `F16` `Vec128` vreg into a zero-extended `Gpr64`
/// (`bits 0..15` = IEEE-754 binary16, `bits 16..63 == 0`). Flag-preserving.
pub(super) fn f16_xmm_to_u16_gpr(ctx: &mut LowerCtx<'_>, xmm: VReg) -> VReg {
    let raw = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::ScalarCvt {
            kind: ScalarCvtKind::XmmToGpr32,
        },
        &[use_any(xmm), def_any(raw)],
    );
    zext16(ctx, raw)
}

/// Moves a zero-extended 16-bit value in `gpr` (`bits 16..31 == 0`) into `dst` (`Vec128`),
/// zeroing `bits 16..127`. Flag-preserving.
fn gpr32_to_f16_xmm(ctx: &mut LowerCtx<'_>, gpr: VReg, dst: VReg) {
    ctx.vcode.push_inst(
        MKind::ScalarCvt {
            kind: ScalarCvtKind::GprToXmm32,
        },
        &[use_any(gpr), def_any(dst)],
    );
}

/// Emits a 2-byte scalar `TypeId::F16` load into `dst` (`RegClass::Vec128`):
/// `movzx tmp, word ptr [addr]; movd dst, tmp`. Flag-preserving.
pub(super) fn emit_load_f16(
    ctx: &mut LowerCtx<'_>,
    dst: VReg,
    addr: VAddr,
    addr_ops: &[Operand],
) -> Result<(), CodegenError> {
    let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
    let mut ops = addr_ops.to_vec();
    ops.push(def_any(tmp));
    ctx.vcode.push_inst(
        MKind::Load {
            size: GprSize::B16,
            signed: false,
            addr,
        },
        &ops,
    );
    gpr32_to_f16_xmm(ctx, tmp, dst);
    Ok(())
}

/// Emits a 2-byte scalar `TypeId::F16` store from `val` (`RegClass::Vec128`):
/// `movd tmp, val; mov word ptr [addr], tmp16`. Flag-preserving.
pub(super) fn emit_store_f16(
    ctx: &mut LowerCtx<'_>,
    val: VReg,
    addr: VAddr,
    addr_ops: &[Operand],
) -> Result<(), CodegenError> {
    let tmp = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::ScalarCvt {
            kind: ScalarCvtKind::XmmToGpr32,
        },
        &[use_any(val), def_any(tmp)],
    );
    let mut ops = addr_ops.to_vec();
    ops.push(use_any(tmp));
    ctx.vcode.push_inst(
        MKind::Store {
            size: GprSize::B16,
            addr,
        },
        &ops,
    );
    Ok(())
}

/// Materializes a scalar `TypeId::F16` `ConstFloat` (`raw` IEEE-754 binary16 bits) into `dst`.
pub(super) fn lower_const_f16(
    ctx: &mut LowerCtx<'_>,
    dst: VReg,
    raw: u16,
) -> Result<(), CodegenError> {
    if raw == 0 {
        ctx.vcode.push_inst(
            MKind::VecConst {
                width: VecWidth::V128,
                fp: true,
                bytes: Box::new([0u8; 64]),
            },
            &[def_any(dst)],
        );
    } else {
        let tmp = ctx.materialize_const(GprSize::B32, u64::from(raw));
        gpr32_to_f16_xmm(ctx, tmp, dst);
    }
    ctx.vcode.set_remat(dst, RematKind::ConstF32(u32::from(raw)));
    Ok(())
}

/// Lowers `Bitcast` between `TypeId::F16` (`Vec128`) and `TypeId::I16` (`Gpr64`).
/// Flag-preserving and zeroes upper bits `16..127` when moving into `F16`.
pub(super) fn lower_f16_bitcast(
    ctx: &mut LowerCtx<'_>,
    src: VReg,
    src_ty: TypeId,
    dst: VReg,
    dst_ty: TypeId,
) -> Result<(), CodegenError> {
    match (src_ty, dst_ty) {
        (TypeId::I16, TypeId::F16) => {
            let clean = zext16(ctx, src);
            gpr32_to_f16_xmm(ctx, clean, dst);
            Ok(())
        }
        (TypeId::F16, TypeId::I16) => {
            ctx.vcode.push_inst(
                MKind::ScalarCvt {
                    kind: ScalarCvtKind::XmmToGpr32,
                },
                &[use_any(src), def_any(dst)],
            );
            Ok(())
        }
        _ => Err(CodegenError::unsupported(&format!(
            "bitcast {src_ty} -> {dst_ty}"
        ))),
    }
}

/// Converts a zero-extended `u16` IEEE-754 binary16 in `h_u16` (`Gpr64`, `bits 16..63 == 0`)
/// to `f32` in `dst_f32` (`Vec128`).
pub(super) fn emit_f16_bits_gpr_to_f32(ctx: &mut LowerCtx<'_>, h_u16: VReg, dst_f32: VReg) {
    if has_hw_f16c(ctx) {
        ctx.vcode.push_inst(
            MKind::ScalarCvt {
                kind: ScalarCvtKind::F16ToF32,
            },
            &[use_any(h_u16), def_any(dst_f32)],
        );
        return;
    }

    // Portable baseline SSE2 exact IEEE-754 f16 -> f32 (matches hardware `vcvtph2ps`
    // bit-for-bit across all 65,536 `u16` values, zero external libcalls).
    ctx.flush_carry_before_clobber();

    let sign_raw = emit_alu_ri(ctx, AluOp::And, GprSize::B32, h_u16, 0x8000);
    let sign = emit_alu_ri(ctx, AluOp::Shl, GprSize::B32, sign_raw, 16);
    let exp_sh = emit_alu_ri(ctx, AluOp::Shr, GprSize::B32, h_u16, 10);
    let exp = emit_alu_ri(ctx, AluOp::And, GprSize::B32, exp_sh, 0x1F);
    let mant = emit_alu_ri(ctx, AluOp::And, GprSize::B32, h_u16, 0x03FF);
    let mant_sh = emit_alu_ri(ctx, AluOp::Shl, GprSize::B32, mant, 13);

    // Normal (`1 <= exp <= 30`): `((exp + 112) << 23) | (mant << 13)`.
    let norm_exp_b = emit_alu_ri(ctx, AluOp::Add, GprSize::B32, exp, 112);
    let norm_exp = emit_alu_ri(ctx, AluOp::Shl, GprSize::B32, norm_exp_b, 23);
    let norm_mag = emit_alu_rr(ctx, AluOp::Or, GprSize::B32, norm_exp, mant_sh);

    // Inf / NaN (`exp == 31`): Inf if `mant == 0`, else quieted NaN preserving payload.
    let c_inf = ctx.materialize_const(GprSize::B32, 0x7F80_0000);
    let nan_mag = emit_alu_ri(ctx, AluOp::Or, GprSize::B32, mant_sh, 0x7FC0_0000);
    let spec_mag = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::Cmp {
            size: GprSize::B32,
            imm: Some(0),
        },
        &[use_any(mant)],
    );
    ctx.vcode.push_inst(
        MKind::CmovCc {
            cc: Cc::Ne,
            size: GprSize::B32,
        },
        &[use_any(c_inf), use_any(nan_mag), def_tied(spec_mag, 0)],
    );

    // Zero / subnormal (`exp == 0`): `mant * 2^-24` is exact in `f32` for all `0..=1023`.
    let mant_f = ctx.vcode.new_vreg(RegClass::Vec128);
    ctx.vcode.push_inst(
        MKind::ScalarCvt {
            kind: ScalarCvtKind::I32ToF32,
        },
        &[use_any(mant), def_any(mant_f)],
    );
    let c_scale_g = ctx.materialize_const(GprSize::B32, 0x3380_0000); // 2^-24 f32
    let c_scale_f = ctx.vcode.new_vreg(RegClass::Vec128);
    ctx.vcode.push_inst(
        MKind::ScalarCvt {
            kind: ScalarCvtKind::GprToXmm32,
        },
        &[use_any(c_scale_g), def_any(c_scale_f)],
    );
    let sub_f = ctx.vcode.new_vreg(RegClass::Vec128);
    let sub_d = if ctx.features.supports_avx() {
        def_any(sub_f)
    } else {
        def_tied(sub_f, 0)
    };
    ctx.vcode.push_inst(
        MKind::ScalarFp {
            op: ScalarFpOp::Mul,
            double: false,
        },
        &[use_any(mant_f), use_any(c_scale_f), sub_d],
    );
    let sub_mag = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::ScalarCvt {
            kind: ScalarCvtKind::XmmToGpr32,
        },
        &[use_any(sub_f), def_any(sub_mag)],
    );

    // Select magnitude: `exp == 31 ? spec_mag : norm_mag`, then `exp == 0 ? sub_mag : m1`.
    let m1 = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::Cmp {
            size: GprSize::B32,
            imm: Some(31),
        },
        &[use_any(exp)],
    );
    ctx.vcode.push_inst(
        MKind::CmovCc {
            cc: Cc::E,
            size: GprSize::B32,
        },
        &[use_any(norm_mag), use_any(spec_mag), def_tied(m1, 0)],
    );

    let mag = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::Cmp {
            size: GprSize::B32,
            imm: Some(0),
        },
        &[use_any(exp)],
    );
    ctx.vcode.push_inst(
        MKind::CmovCc {
            cc: Cc::E,
            size: GprSize::B32,
        },
        &[use_any(m1), use_any(sub_mag), def_tied(mag, 0)],
    );

    let res_bits = emit_alu_rr(ctx, AluOp::Or, GprSize::B32, mag, sign);
    ctx.vcode.push_inst(
        MKind::ScalarCvt {
            kind: ScalarCvtKind::GprToXmm32,
        },
        &[use_any(res_bits), def_any(dst_f32)],
    );
}

/// Promotes an `F16` value in `src_f16` (`Vec128`) to a fresh `f32` `Vec128` vreg.
pub(super) fn promote_f16_to_f32(ctx: &mut LowerCtx<'_>, src_f16: VReg) -> VReg {
    let h = f16_xmm_to_u16_gpr(ctx, src_f16);
    let dst = ctx.vcode.new_vreg(RegClass::Vec128);
    emit_f16_bits_gpr_to_f32(ctx, h, dst);
    dst
}

/// Promotes an `F16` value in `src_f16` (`Vec128`) to a fresh `f64` `Vec128` vreg (exact).
fn promote_f16_to_f64(ctx: &mut LowerCtx<'_>, src_f16: VReg) -> VReg {
    let f32_v = promote_f16_to_f32(ctx, src_f16);
    let f64_v = ctx.vcode.new_vreg(RegClass::Vec128);
    ctx.vcode.push_inst(
        MKind::ScalarCvt {
            kind: ScalarCvtKind::F32ToF64,
        },
        &[use_any(f32_v), def_any(f64_v)],
    );
    f64_v
}

/// Converts `src_f32` (`Vec128`) to exact IEEE-754 RNE binary16 bits in `dst_u16` (`Gpr64`,
/// with `bits 16..63 == 0`).
pub(super) fn emit_f32_to_f16_bits_gpr(ctx: &mut LowerCtx<'_>, src_f32: VReg, dst_u16: VReg) {
    if has_hw_f16c(ctx) {
        let raw = ctx.vcode.new_vreg(RegClass::Gpr64);
        ctx.vcode.push_inst(
            MKind::ScalarCvt {
                kind: ScalarCvtKind::F32ToF16,
            },
            &[use_any(src_f32), def_any(raw)],
        );
        ctx.vcode.push_inst(
            MKind::MovExtend {
                src_size: GprSize::B16,
                dst_size: GprSize::B32,
                signed: false,
            },
            &[use_any(raw), def_any(dst_u16)],
        );
        return;
    }

    // Portable baseline SSE2 exact IEEE-754 RNE f32 -> f16 (zero external libcalls).
    ctx.flush_carry_before_clobber();

    let bits = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::ScalarCvt {
            kind: ScalarCvtKind::XmmToGpr32,
        },
        &[use_any(src_f32), def_any(bits)],
    );
    let sign_sh = emit_alu_ri(ctx, AluOp::Shr, GprSize::B32, bits, 16);
    let sign = emit_alu_ri(ctx, AluOp::And, GprSize::B32, sign_sh, 0x8000);
    let abs = emit_alu_ri(ctx, AluOp::And, GprSize::B32, bits, 0x7FFF_FFFF);

    // Normal (`0x3880_0000 <= abs < 0x477F_F000`):
    // Subtract exponent bias delta (112 << 23 = 0x3800_0000), apply RNE bias `0x0FFF + lsb`.
    let exp_bias = emit_alu_ri(ctx, AluOp::Sub, GprSize::B32, abs, 0x3800_0000);
    let norm_sh = emit_alu_ri(ctx, AluOp::Shr, GprSize::B32, exp_bias, 13);
    let lsb = emit_alu_ri(ctx, AluOp::And, GprSize::B32, norm_sh, 1);
    let round_bias = emit_alu_ri(ctx, AluOp::Add, GprSize::B32, lsb, 0x0FFF);
    let norm_rounded = emit_alu_rr(ctx, AluOp::Add, GprSize::B32, exp_bias, round_bias);
    let norm_mag = emit_alu_ri(ctx, AluOp::Shr, GprSize::B32, norm_rounded, 13);

    // Subnormal & underflow (`abs < 0x3880_0000`, i.e., `|x| < 2^-14`):
    // Adding `0.5f32` (`0x3F00_0000`, ULP = `2^-24`) rounds `|x|` once in hardware RNE
    // to the exact nearest multiple of `2^-24`, yielding bits `0..=0x0400` directly.
    let c_zero = ctx.materialize_const(GprSize::B32, 0);
    let sub_in_bits = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::Cmp {
            size: GprSize::B32,
            imm: Some(0x3880_0000),
        },
        &[use_any(abs)],
    );
    ctx.vcode.push_inst(
        MKind::CmovCc {
            cc: Cc::B,
            size: GprSize::B32,
        },
        &[use_any(c_zero), use_any(abs), def_tied(sub_in_bits, 0)],
    );
    let sub_in_f = ctx.vcode.new_vreg(RegClass::Vec128);
    ctx.vcode.push_inst(
        MKind::ScalarCvt {
            kind: ScalarCvtKind::GprToXmm32,
        },
        &[use_any(sub_in_bits), def_any(sub_in_f)],
    );
    let c_half_g = ctx.materialize_const(GprSize::B32, 0x3F00_0000); // 0.5f32
    let c_half_f = ctx.vcode.new_vreg(RegClass::Vec128);
    ctx.vcode.push_inst(
        MKind::ScalarCvt {
            kind: ScalarCvtKind::GprToXmm32,
        },
        &[use_any(c_half_g), def_any(c_half_f)],
    );
    let sum_f = ctx.vcode.new_vreg(RegClass::Vec128);
    let sum_d = if ctx.features.supports_avx() {
        def_any(sum_f)
    } else {
        def_tied(sum_f, 0)
    };
    ctx.vcode.push_inst(
        MKind::ScalarFp {
            op: ScalarFpOp::Add,
            double: false,
        },
        &[use_any(sub_in_f), use_any(c_half_f), sum_d],
    );
    let sum_bits = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::ScalarCvt {
            kind: ScalarCvtKind::XmmToGpr32,
        },
        &[use_any(sum_f), def_any(sum_bits)],
    );
    let sub_mag = emit_alu_ri(ctx, AluOp::Sub, GprSize::B32, sum_bits, 0x3F00_0000);

    // NaN (`abs > 0x7F80_0000`): quiet NaN preserving top 10 payload bits.
    let nan_sh = emit_alu_ri(ctx, AluOp::Shr, GprSize::B32, abs, 13);
    let nan_pay = emit_alu_ri(ctx, AluOp::And, GprSize::B32, nan_sh, 0x03FF);
    let nan_mag = emit_alu_ri(ctx, AluOp::Or, GprSize::B32, nan_pay, 0x7E00);
    let c_inf = ctx.materialize_const(GprSize::B32, 0x7C00);

    // Combine: subnormal -> overflow/Inf (>= 65520.0 = 0x477F_F000) -> NaN.
    let m1 = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::Cmp {
            size: GprSize::B32,
            imm: Some(0x3880_0000),
        },
        &[use_any(abs)],
    );
    ctx.vcode.push_inst(
        MKind::CmovCc {
            cc: Cc::B,
            size: GprSize::B32,
        },
        &[use_any(norm_mag), use_any(sub_mag), def_tied(m1, 0)],
    );

    let m2 = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::Cmp {
            size: GprSize::B32,
            imm: Some(0x477F_F000),
        },
        &[use_any(abs)],
    );
    ctx.vcode.push_inst(
        MKind::CmovCc {
            cc: Cc::Ae,
            size: GprSize::B32,
        },
        &[use_any(m1), use_any(c_inf), def_tied(m2, 0)],
    );

    let mag = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::Cmp {
            size: GprSize::B32,
            imm: Some(0x7F80_0000),
        },
        &[use_any(abs)],
    );
    ctx.vcode.push_inst(
        MKind::CmovCc {
            cc: Cc::A,
            size: GprSize::B32,
        },
        &[use_any(m2), use_any(nan_mag), def_tied(mag, 0)],
    );

    ctx.vcode.push_inst(
        MKind::AluRR {
            op: AluOp::Or,
            size: GprSize::B32,
        },
        &[use_any(mag), use_any(sign), def_tied(dst_u16, 0)],
    );
}

/// Converts `src_f32` (`Vec128`) into `dst_f16` (`Vec128`, bits `16..127 == 0`).
pub(super) fn emit_f32_to_f16_xmm(
    ctx: &mut LowerCtx<'_>,
    src_f32: VReg,
    dst_f16: VReg,
) -> Result<(), CodegenError> {
    let h = ctx.vcode.new_vreg(RegClass::Gpr64);
    emit_f32_to_f16_bits_gpr(ctx, src_f32, h);
    gpr32_to_f16_xmm(ctx, h, dst_f16);
    Ok(())
}

/// Converts `src_f64` (`Vec128`) to exact single-rounded IEEE-754 RNE binary16 bits in
/// `dst_u16` (`Gpr64`, `bits 16..63 == 0`).
///
/// Uses Boldo-Melquiond round-to-odd `f64 -> f32` for magnitudes in `[2^-26, 2^17)` so the
/// subsequent `f32 -> f16` rounding has zero double-rounding error for every `f64` value.
pub(super) fn emit_f64_to_f16_bits_gpr(ctx: &mut LowerCtx<'_>, src_f64: VReg, dst_u16: VReg) {
    ctx.flush_carry_before_clobber();

    let bits64 = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::ScalarCvt {
            kind: ScalarCvtKind::XmmToGpr64,
        },
        &[use_any(src_f64), def_any(bits64)],
    );
    // Clear sign bit: `abs64 = (bits64 << 1) >> 1`.
    let shl1 = emit_alu_ri(ctx, AluOp::Shl, GprSize::B64, bits64, 1);
    let abs64 = emit_alu_ri(ctx, AluOp::Shr, GprSize::B64, shl1, 1);

    // Check `abs64 in [2^-26, 2^17)` = `[0x3E50_0000_0000_0000, 0x4100_0000_0000_0000)`.
    let c_lo = ctx.materialize_const(GprSize::B64, 0x3E50_0000_0000_0000);
    let c_span = ctx.materialize_const(GprSize::B64, 0x02B0_0000_0000_0000);
    let delta = emit_alu_rr(ctx, AluOp::Sub, GprSize::B64, abs64, c_lo);

    // For in-range values, fold discarded low 29 mantissa bits into bit 29 (f32 LSB).
    let low29 = emit_alu_ri(ctx, AluOp::And, GprSize::B64, bits64, 0x1FFF_FFFF);
    let cleared = emit_alu_ri(ctx, AluOp::And, GprSize::B64, bits64, !0x1FFF_FFFFi32);
    let with_sticky = emit_alu_ri(ctx, AluOp::Or, GprSize::B64, cleared, 0x2000_0000);

    let rto_bits = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::Cmp {
            size: GprSize::B64,
            imm: Some(0),
        },
        &[use_any(low29)],
    );
    ctx.vcode.push_inst(
        MKind::CmovCc {
            cc: Cc::Ne,
            size: GprSize::B64,
        },
        &[use_any(bits64), use_any(with_sticky), def_tied(rto_bits, 0)],
    );

    let adj_bits = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(
        MKind::Cmp {
            size: GprSize::B64,
            imm: None,
        },
        &[use_any(delta), use_any(c_span)],
    );
    ctx.vcode.push_inst(
        MKind::CmovCc {
            cc: Cc::B,
            size: GprSize::B64,
        },
        &[use_any(bits64), use_any(rto_bits), def_tied(adj_bits, 0)],
    );

    let adj_f64 = ctx.vcode.new_vreg(RegClass::Vec128);
    ctx.vcode.push_inst(
        MKind::ScalarCvt {
            kind: ScalarCvtKind::GprToXmm64,
        },
        &[use_any(adj_bits), def_any(adj_f64)],
    );
    let as_f32 = ctx.vcode.new_vreg(RegClass::Vec128);
    ctx.vcode.push_inst(
        MKind::ScalarCvt {
            kind: ScalarCvtKind::F64ToF32,
        },
        &[use_any(adj_f64), def_any(as_f32)],
    );
    emit_f32_to_f16_bits_gpr(ctx, as_f32, dst_u16);
}

/// Lowers `FPExt` / `FPTrunc` involving `TypeId::F16` (or legacy legalized `TypeId::I16`).
pub(super) fn lower_f16_width_cast(
    ctx: &mut LowerCtx<'_>,
    src: VReg,
    src_ty: TypeId,
    dst: VReg,
    dst_ty: TypeId,
) -> Result<(), CodegenError> {
    match (src_ty, dst_ty) {
        (TypeId::F16, TypeId::F32) => {
            let h = f16_xmm_to_u16_gpr(ctx, src);
            emit_f16_bits_gpr_to_f32(ctx, h, dst);
            Ok(())
        }
        (TypeId::F16, TypeId::F64) => {
            let f32_v = promote_f16_to_f32(ctx, src);
            ctx.vcode.push_inst(
                MKind::ScalarCvt {
                    kind: ScalarCvtKind::F32ToF64,
                },
                &[use_any(f32_v), def_any(dst)],
            );
            Ok(())
        }
        (TypeId::F32, TypeId::F16) => emit_f32_to_f16_xmm(ctx, src, dst),
        (TypeId::F64, TypeId::F16) => {
            let h = ctx.vcode.new_vreg(RegClass::Gpr64);
            emit_f64_to_f16_bits_gpr(ctx, src, h);
            gpr32_to_f16_xmm(ctx, h, dst);
            Ok(())
        }
        (TypeId::I16, TypeId::F32) => {
            let h = zext16(ctx, src);
            emit_f16_bits_gpr_to_f32(ctx, h, dst);
            Ok(())
        }
        (TypeId::I16, TypeId::F64) => {
            let h = zext16(ctx, src);
            let f32_v = ctx.vcode.new_vreg(RegClass::Vec128);
            emit_f16_bits_gpr_to_f32(ctx, h, f32_v);
            ctx.vcode.push_inst(
                MKind::ScalarCvt {
                    kind: ScalarCvtKind::F32ToF64,
                },
                &[use_any(f32_v), def_any(dst)],
            );
            Ok(())
        }
        (TypeId::F32, TypeId::I16) => {
            emit_f32_to_f16_bits_gpr(ctx, src, dst);
            Ok(())
        }
        (TypeId::F64, TypeId::I16) => {
            emit_f64_to_f16_bits_gpr(ctx, src, dst);
            Ok(())
        }
        _ => Err(CodegenError::unsupported(&format!(
            "fp cast {src_ty} -> {dst_ty}"
        ))),
    }
}

/// Lowers scalar `TypeId::F16` floating-point arithmetic, rounding, min/max, neg, abs, and FMA.
pub(super) fn lower_f16_fp(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let dst = ctx.val_reg(inst.result)?;

    match inst.op {
        Opcode::FNeg => {
            ctx.flush_carry_before_clobber();
            let a = ctx.val_reg(ValueId::new(ops[0]))?;
            let g = f16_xmm_to_u16_gpr(ctx, a);
            let flipped = emit_alu_ri(ctx, AluOp::Xor, GprSize::B32, g, 0x8000);
            gpr32_to_f16_xmm(ctx, flipped, dst);
            Ok(())
        }
        Opcode::FAbs => {
            ctx.flush_carry_before_clobber();
            let a = ctx.val_reg(ValueId::new(ops[0]))?;
            let g = f16_xmm_to_u16_gpr(ctx, a);
            let cleared = emit_alu_ri(ctx, AluOp::And, GprSize::B32, g, 0x7FFF);
            gpr32_to_f16_xmm(ctx, cleared, dst);
            Ok(())
        }
        Opcode::Fma => {
            // Exact single-rounded f16 FMA via f64 `a * b + c` (zero double rounding,
            // zero libcalls, works identically with or without hardware FMA).
            let a_v = ctx.val_reg(ValueId::new(ops[0]))?;
            let b_v = ctx.val_reg(ValueId::new(ops[1]))?;
            let c_v = ctx.val_reg(ValueId::new(ops[2]))?;
            let a = promote_f16_to_f64(ctx, a_v);
            let b = promote_f16_to_f64(ctx, b_v);
            let c = promote_f16_to_f64(ctx, c_v);
            let prod = ctx.vcode.new_vreg(RegClass::Vec128);
            let prod_d = if ctx.features.supports_avx() {
                def_any(prod)
            } else {
                def_tied(prod, 0)
            };
            ctx.vcode.push_inst(
                MKind::ScalarFp {
                    op: ScalarFpOp::Mul,
                    double: true,
                },
                &[use_any(a), use_any(b), prod_d],
            );
            let sum = ctx.vcode.new_vreg(RegClass::Vec128);
            let sum_d = if ctx.features.supports_avx() {
                def_any(sum)
            } else {
                def_tied(sum, 0)
            };
            ctx.vcode.push_inst(
                MKind::ScalarFp {
                    op: ScalarFpOp::Add,
                    double: true,
                },
                &[use_any(prod), use_any(c), sum_d],
            );
            let h = ctx.vcode.new_vreg(RegClass::Gpr64);
            emit_f64_to_f16_bits_gpr(ctx, sum, h);
            gpr32_to_f16_xmm(ctx, h, dst);
            Ok(())
        }
        Opcode::FAdd | Opcode::FSub | Opcode::FMul | Opcode::FDiv => {
            let a_v = ctx.val_reg(ValueId::new(ops[0]))?;
            let b_v = ctx.val_reg(ValueId::new(ops[1]))?;
            let a = promote_f16_to_f32(ctx, a_v);
            let b = promote_f16_to_f32(ctx, b_v);
            let fp_op = match inst.op {
                Opcode::FAdd => ScalarFpOp::Add,
                Opcode::FSub => ScalarFpOp::Sub,
                Opcode::FMul => ScalarFpOp::Mul,
                Opcode::FDiv => ScalarFpOp::Div,
                _ => unreachable!(),
            };
            let res_f32 = ctx.vcode.new_vreg(RegClass::Vec128);
            let d = if ctx.features.supports_avx() {
                def_any(res_f32)
            } else {
                def_tied(res_f32, 0)
            };
            ctx.vcode.push_inst(
                MKind::ScalarFp {
                    op: fp_op,
                    double: false,
                },
                &[use_any(a), use_any(b), d],
            );
            emit_f32_to_f16_xmm(ctx, res_f32, dst)
        }
        Opcode::FMin | Opcode::FMax => {
            ctx.flush_carry_before_clobber();
            let a_v = ctx.val_reg(ValueId::new(ops[0]))?;
            let b_v = ctx.val_reg(ValueId::new(ops[1]))?;
            let a = promote_f16_to_f32(ctx, a_v);
            let b = promote_f16_to_f32(ctx, b_v);
            let fp_op = if inst.op == Opcode::FMin {
                ScalarFpOp::Min
            } else {
                ScalarFpOp::Max
            };
            let res_f32 = ctx.vcode.new_vreg(RegClass::Vec128);
            let t1 = ctx.vcode.new_vreg(RegClass::Vec128);
            let t2 = ctx.vcode.new_vreg(RegClass::Vec128);
            ctx.vcode.push_inst(
                MKind::ScalarFp {
                    op: fp_op,
                    double: false,
                },
                &[
                    use_any(a),
                    use_any(b),
                    early_clobber_any(res_f32),
                    early_clobber_any(t1),
                    early_clobber_any(t2),
                ],
            );
            emit_f32_to_f16_xmm(ctx, res_f32, dst)
        }
        Opcode::FSqrt => {
            let a_v = ctx.val_reg(ValueId::new(ops[0]))?;
            let a = promote_f16_to_f32(ctx, a_v);
            let res_f32 = ctx.vcode.new_vreg(RegClass::Vec128);
            ctx.vcode.push_inst(
                MKind::ScalarFp {
                    op: ScalarFpOp::Sqrt,
                    double: false,
                },
                &[use_any(a), def_any(res_f32)],
            );
            emit_f32_to_f16_xmm(ctx, res_f32, dst)
        }
        Opcode::FCeil | Opcode::FFloor | Opcode::FTrunc => {
            let a_v = ctx.val_reg(ValueId::new(ops[0]))?;
            let a = promote_f16_to_f32(ctx, a_v);
            let res_f32 = ctx.vcode.new_vreg(RegClass::Vec128);
            if ctx.features.sse41 {
                let fp_op = match inst.op {
                    Opcode::FCeil => ScalarFpOp::Ceil,
                    Opcode::FFloor => ScalarFpOp::Floor,
                    Opcode::FTrunc => ScalarFpOp::Trunc,
                    _ => unreachable!(),
                };
                ctx.vcode.push_inst(
                    MKind::ScalarFp {
                        op: fp_op,
                        double: false,
                    },
                    &[use_any(a), def_any(res_f32)],
                );
            } else {
                let helper = match inst.op {
                    Opcode::FCeil => "ceilf",
                    Opcode::FFloor => "floorf",
                    Opcode::FTrunc => "truncf",
                    _ => unreachable!(),
                };
                ctx.emit_helper_call(
                    helper,
                    vec![TypeId::F32],
                    vec![TypeId::F32],
                    &[(a, TypeId::F32)],
                    Some(res_f32),
                )?;
            }
            emit_f32_to_f16_xmm(ctx, res_f32, dst)
        }
        Opcode::FRound => {
            let a_v = ctx.val_reg(ValueId::new(ops[0]))?;
            let a = promote_f16_to_f32(ctx, a_v);
            let res_f32 = ctx.vcode.new_vreg(RegClass::Vec128);
            ctx.emit_helper_call(
                "roundf",
                vec![TypeId::F32],
                vec![TypeId::F32],
                &[(a, TypeId::F32)],
                Some(res_f32),
            )?;
            emit_f32_to_f16_xmm(ctx, res_f32, dst)
        }
        other => Err(CodegenError::unsupported(&format!(
            "scalar f16 {}",
            other.as_str()
        ))),
    }
}

/// Lowers scalar `TypeId::F16` `FRem` via promote-to-`f32`, `fmodf`, narrow-to-`f16`.
pub(super) fn lower_f16_frem(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let a_v = ctx.val_reg(ValueId::new(ops[0]))?;
    let b_v = ctx.val_reg(ValueId::new(ops[1]))?;
    let a = promote_f16_to_f32(ctx, a_v);
    let b = promote_f16_to_f32(ctx, b_v);
    let dst = ctx.val_reg(inst.result)?;
    let res_f32 = ctx.vcode.new_vreg(RegClass::Vec128);
    ctx.emit_helper_call(
        "fmodf",
        vec![TypeId::F32, TypeId::F32],
        vec![TypeId::F32],
        &[(a, TypeId::F32), (b, TypeId::F32)],
        Some(res_f32),
    )?;
    emit_f32_to_f16_xmm(ctx, res_f32, dst)
}

/// Lowers scalar `TypeId::F16` `FCopySign` directly via 16-bit bitwise ops (preserves NaN payloads).
pub(super) fn lower_f16_fcopysign(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let ops = ctx.func.inst_raw_operands(&inst);
    let mag = ctx.val_reg(ValueId::new(ops[0]))?;
    let sign = ctx.val_reg(ValueId::new(ops[1]))?;
    let dst = ctx.val_reg(inst.result)?;

    let mg = f16_xmm_to_u16_gpr(ctx, mag);
    let sg = f16_xmm_to_u16_gpr(ctx, sign);
    let m_clean = emit_alu_ri(ctx, AluOp::And, GprSize::B32, mg, 0x7FFF);
    let s_bit = emit_alu_ri(ctx, AluOp::And, GprSize::B32, sg, 0x8000);
    let merged = emit_alu_rr(ctx, AluOp::Or, GprSize::B32, m_clean, s_bit);
    gpr32_to_f16_xmm(ctx, merged, dst);
    Ok(())
}

/// Bias-free `ucomiss` flag emission for single-`Cc` `TypeId::F16` `FCmp` predicates
/// (`Ogt`/`Oge`/`Olt`/`Ole`/`Ult`/`Ule`/`Ugt`/`Uge`/`Ord`/`Uno`).
pub(super) fn try_emit_f16_fcmp_single_cc(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
) -> Result<Option<Cc>, CodegenError> {
    let ops = ctx.func.inst_raw_operands(&inst);
    let lhs_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    let pred = FCmpPred::from_u16(inst.aux)
        .ok_or_else(|| CodegenError::new("wz-x86_64: invalid FCmpPred".to_owned()))?;
    let (swap, cc) = match pred {
        FCmpPred::Ogt => (false, Cc::A),
        FCmpPred::Oge => (false, Cc::Ae),
        FCmpPred::Olt => (true, Cc::A),
        FCmpPred::Ole => (true, Cc::Ae),
        FCmpPred::Ult => (false, Cc::B),
        FCmpPred::Ule => (false, Cc::Be),
        FCmpPred::Ugt => (true, Cc::B),
        FCmpPred::Uge => (true, Cc::Be),
        FCmpPred::Ord => (false, Cc::Np),
        FCmpPred::Uno => (false, Cc::P),
        FCmpPred::Oeq | FCmpPred::One | FCmpPred::Ueq | FCmpPred::Une => return Ok(None),
    };
    ctx.flush_carry_before_clobber();
    let lhs_r = ctx.val_reg(lhs_v)?;
    let rhs_r = ctx.val_reg(rhs_v)?;
    let a = promote_f16_to_f32(ctx, lhs_r);
    let b = promote_f16_to_f32(ctx, rhs_r);
    if swap {
        ctx.vcode
            .push_inst(MKind::Ucomi { double: false }, &[use_any(b), use_any(a)]);
    } else {
        ctx.vcode
            .push_inst(MKind::Ucomi { double: false }, &[use_any(a), use_any(b)]);
    }
    Ok(Some(cc))
}

/// Lowers two-`Cc` `TypeId::F16` `FCmp` predicates (`Oeq`/`One`/`Ueq`/`Une`).
pub(super) fn lower_f16_fcmp_two_cc(
    ctx: &mut LowerCtx<'_>,
    inst: Inst,
) -> Result<(), CodegenError> {
    ctx.flush_carry_before_clobber();
    let ops = ctx.func.inst_raw_operands(&inst);
    let lhs_v = ValueId::new(ops[0]);
    let rhs_v = ValueId::new(ops[1]);
    let dst = ctx.val_reg(inst.result)?;
    let pred = FCmpPred::from_u16(inst.aux)
        .ok_or_else(|| CodegenError::new("wz-x86_64: invalid FCmpPred".to_owned()))?;
    let lhs_r = ctx.val_reg(lhs_v)?;
    let rhs_r = ctx.val_reg(rhs_v)?;
    let a = promote_f16_to_f32(ctx, lhs_r);
    let b = promote_f16_to_f32(ctx, rhs_r);
    ctx.vcode
        .push_inst(MKind::Ucomi { double: false }, &[use_any(a), use_any(b)]);
    let (cc1, cc2, combine) = match pred {
        FCmpPred::Oeq => (Cc::E, Cc::Np, AluOp::And),
        FCmpPred::One => (Cc::Ne, Cc::Np, AluOp::And),
        FCmpPred::Ueq => (Cc::E, Cc::P, AluOp::Or),
        FCmpPred::Une => (Cc::Ne, Cc::P, AluOp::Or),
        _ => unreachable!(),
    };
    let t1 = ctx.vcode.new_vreg(RegClass::Gpr64);
    let t2 = ctx.vcode.new_vreg(RegClass::Gpr64);
    ctx.vcode.push_inst(MKind::SetCc { cc: cc1 }, &[def_any(t1)]);
    ctx.vcode.push_inst(MKind::SetCc { cc: cc2 }, &[def_any(t2)]);
    ctx.vcode.push_inst(
        MKind::AluRR {
            op: combine,
            size: GprSize::B8,
        },
        &[use_any(t1), use_any(t2), def_tied(dst, 0)],
    );
    Ok(())
}
