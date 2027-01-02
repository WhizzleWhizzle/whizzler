//! Cross-tier x86-64 emission for `MKind::VecMaskedLoad` and `MKind::VecMaskedStore`.
//!
//! Tier selection preserves exact fault-suppression and MSB-mask semantics across all ISAs:
//! 1. **AVX-512 (EVEX):** `emit_mask_vec_to_kreg` + predicated `vmovdqu{8,16,32,64}`.
//! 2. **AVX / AVX2 (VEX):** hardware fault-suppressing `vmaskmovps`/`vmaskmovpd` (+ `vblendvps`/`vblendvpd`
//!    for `passthru` merging on loads) for 32-bit and 64-bit lanes (`V128`/`V256`).
//! 3. **Universal fallback (SSE2/SSE4.1, `I8`/`I16`/`F16` without AVX-512BW):** `pmovmskb`/`vpmovmskb`
//!    + per-lane branch-guarded scalar loads/stores so masked-off lanes never touch memory.

use wz_ir::LaneType;
use wz_regalloc::{AllocOutput, Inst};
use wz_target::X86_64Features;

use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::encode::{AluOp as EncAluOp, EvexConfig, ShiftOp as EncShiftOp};
use crate::enc::regs::{Cc, EvexMask, Gpr, GprRm, GprSize, Mem, VecReg, VecRm, VecWidth};
use crate::regs::{SCRATCH_GPR_EMIT, SCRATCH_KREG};

use super::super::{gpr_op, vec_op};
use super::{VEC_SCRATCH, emit_mask_vec_to_kreg, emit_vec_mov};

#[inline]
pub(crate) fn supports_evex_masked_mem(width: VecWidth, lane: LaneType, f: X86_64Features) -> bool {
    f.supports_avx512()
        && (width == VecWidth::V512 || f.avx512vl)
        && (lane.bytes() >= 4 || f.avx512bw)
}

#[inline]
pub(crate) fn supports_avx_masked_mem(width: VecWidth, lane: LaneType, f: X86_64Features) -> bool {
    f.supports_avx()
        && matches!(width, VecWidth::V128 | VecWidth::V256)
        && matches!(lane, LaneType::I32 | LaneType::F32 | LaneType::I64 | LaneType::F64)
}

#[inline]
pub(crate) fn needs_scalar_masked_tmp(width: VecWidth, lane: LaneType, f: X86_64Features) -> bool {
    !supports_evex_masked_mem(width, lane, f) && !supports_avx_masked_mem(width, lane, f)
}

pub(super) fn emit_vec_masked_load(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    lane: LaneType,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let ptr = gpr_op(alloc, inst_id, 0)?;
    let (mask, _) = vec_op(alloc, inst_id, 1)?;
    let (passthru, _) = vec_op(alloc, inst_id, 2)?;
    let (dst, _) = vec_op(alloc, inst_id, 3)?;

    if supports_evex_masked_mem(width, lane, f) {
        emit_mask_vec_to_kreg(asm, width, lane, mask, f)?;
        if dst != passthru {
            emit_vec_mov(asm, width, dst, passthru, f)?;
        }
        let mcfg = EvexConfig::new(width).with_mask(EvexMask::merge(SCRATCH_KREG));
        let rm = VecRm::Mem(Mem::base(ptr, 0));
        match lane {
            LaneType::I8 => asm.evex_vmovdqu8_rm(mcfg, dst, rm)?,
            LaneType::I16 | LaneType::F16 => asm.evex_vmovdqu16_rm(mcfg, dst, rm)?,
            LaneType::I32 | LaneType::F32 => asm.evex_vmovdqu32_rm(mcfg, dst, rm)?,
            LaneType::I64 | LaneType::F64 => asm.evex_vmovdqu64_rm(mcfg, dst, rm)?,
        }
        return Ok(());
    }

    if supports_avx_masked_mem(width, lane, f) {
        let mem = Mem::base(ptr, 0);
        match lane {
            LaneType::I32 | LaneType::F32 => {
                asm.vmaskmovps_load(width, VEC_SCRATCH, mask, mem)?;
                asm.vblendvps(width, dst, passthru, VecRm::Reg(VEC_SCRATCH), mask)?;
            }
            LaneType::I64 | LaneType::F64 => {
                asm.vmaskmovpd_load(width, VEC_SCRATCH, mask, mem)?;
                asm.vblendvpd(width, dst, passthru, VecRm::Reg(VEC_SCRATCH), mask)?;
            }
            _ => unreachable!(),
        }
        return Ok(());
    }

    let tmp1 = gpr_op(alloc, inst_id, 4)?;
    let tmp2 = gpr_op(alloc, inst_id, 5)?;
    emit_scalar_masked_load(asm, width, lane, dst, ptr, mask, passthru, tmp1, tmp2, f)
}

pub(super) fn emit_vec_masked_store(
    asm: &mut Assembler,
    inst_id: Inst,
    alloc: &AllocOutput,
    width: VecWidth,
    lane: LaneType,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    let ptr = gpr_op(alloc, inst_id, 0)?;
    let (mask, _) = vec_op(alloc, inst_id, 1)?;
    let (val, _) = vec_op(alloc, inst_id, 2)?;

    if supports_evex_masked_mem(width, lane, f) {
        emit_mask_vec_to_kreg(asm, width, lane, mask, f)?;
        let mcfg = EvexConfig::new(width).with_mask(EvexMask::merge(SCRATCH_KREG));
        let mem = Mem::base(ptr, 0);
        match lane {
            LaneType::I8 => asm.evex_vmovdqu8_mr(mcfg, mem, val)?,
            LaneType::I16 | LaneType::F16 => asm.evex_vmovdqu16_mr(mcfg, mem, val)?,
            LaneType::I32 | LaneType::F32 => asm.evex_vmovdqu32_mr(mcfg, mem, val)?,
            LaneType::I64 | LaneType::F64 => asm.evex_vmovdqu64_mr(mcfg, mem, val)?,
        }
        return Ok(());
    }

    if supports_avx_masked_mem(width, lane, f) {
        let mem = Mem::base(ptr, 0);
        match lane {
            LaneType::I32 | LaneType::F32 => asm.vmaskmovps_store(width, mem, mask, val)?,
            LaneType::I64 | LaneType::F64 => asm.vmaskmovpd_store(width, mem, mask, val)?,
            _ => unreachable!(),
        }
        return Ok(());
    }

    let tmp1 = gpr_op(alloc, inst_id, 3)?;
    let tmp2 = gpr_op(alloc, inst_id, 4)?;
    emit_scalar_masked_store(asm, width, lane, ptr, mask, val, tmp1, tmp2, f)
}

/// Extracts every byte's MSB from `mask` into `SCRATCH_GPR_EMIT` (16/32/64 bits).
fn emit_extract_full_byte_mask(
    asm: &mut Assembler,
    width: VecWidth,
    mask: VecReg,
    tmp1: Gpr,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    match width {
        VecWidth::V128 => {
            let src = if mask.enc() >= 16 {
                asm.evex_vmovdqa32_rm(EvexConfig::new(VecWidth::V128), VEC_SCRATCH, VecRm::Reg(mask))?;
                VEC_SCRATCH
            } else {
                mask
            };
            if f.supports_avx() {
                asm.vpmovmskb(VecWidth::V128, SCRATCH_GPR_EMIT, src)?;
            } else {
                asm.pmovmskb(SCRATCH_GPR_EMIT, src)?;
            }
        }
        VecWidth::V256 => {
            if f.supports_avx2() && mask.enc() < 16 {
                asm.vpmovmskb(VecWidth::V256, SCRATCH_GPR_EMIT, mask)?;
            } else {
                extract_quarter(asm, VecWidth::V256, mask, 0, f)?;
                asm.vpmovmskb(VecWidth::V128, SCRATCH_GPR_EMIT, VEC_SCRATCH)?;
                extract_quarter(asm, VecWidth::V256, mask, 1, f)?;
                asm.vpmovmskb(VecWidth::V128, tmp1, VEC_SCRATCH)?;
                asm.shift_imm(EncShiftOp::Shl, GprSize::B32, GprRm::Reg(tmp1), 16)?;
                asm.alu_rr(EncAluOp::Or, GprSize::B32, SCRATCH_GPR_EMIT, tmp1)?;
            }
        }
        VecWidth::V512 => {
            asm.alu_rr(EncAluOp::Xor, GprSize::B32, SCRATCH_GPR_EMIT, SCRATCH_GPR_EMIT)?;
            for q in 0..4u8 {
                asm.evex_vextracti32x4(EvexConfig::new(VecWidth::V512), VecRm::Reg(VEC_SCRATCH), mask, q)?;
                asm.vpmovmskb(VecWidth::V128, tmp1, VEC_SCRATCH)?;
                if q > 0 {
                    asm.shift_imm(EncShiftOp::Shl, GprSize::B64, GprRm::Reg(tmp1), q * 16)?;
                }
                asm.alu_rr(EncAluOp::Or, GprSize::B64, SCRATCH_GPR_EMIT, tmp1)?;
            }
        }
    }
    Ok(())
}

fn extract_quarter(
    asm: &mut Assembler,
    width: VecWidth,
    src: VecReg,
    q: u8,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    match width {
        VecWidth::V128 => {
            if src.enc() >= 16 {
                asm.evex_vmovdqa32_rm(EvexConfig::new(VecWidth::V128), VEC_SCRATCH, VecRm::Reg(src))?;
            } else {
                emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, src, f)?;
            }
        }
        VecWidth::V256 => {
            if src.enc() >= 16 {
                asm.evex_vextracti32x4(EvexConfig::new(VecWidth::V256), VecRm::Reg(VEC_SCRATCH), src, q)?;
            } else if q == 0 {
                emit_vec_mov(asm, VecWidth::V128, VEC_SCRATCH, src, f)?;
            } else {
                asm.vextractf128(VecRm::Reg(VEC_SCRATCH), src, 1)?;
            }
        }
        VecWidth::V512 => {
            asm.evex_vextracti32x4(EvexConfig::new(VecWidth::V512), VecRm::Reg(VEC_SCRATCH), src, q)?;
        }
    }
    Ok(())
}

fn insert_quarter(
    asm: &mut Assembler,
    width: VecWidth,
    dst: VecReg,
    q: u8,
) -> Result<(), CodegenError> {
    match width {
        VecWidth::V128 => {
            if dst.enc() >= 16 {
                asm.evex_vmovdqa32_rm(EvexConfig::new(VecWidth::V128), dst, VecRm::Reg(VEC_SCRATCH))?;
            }
        }
        VecWidth::V256 => {
            if dst.enc() >= 16 {
                asm.evex_vinserti32x4(EvexConfig::new(VecWidth::V256), dst, dst, VecRm::Reg(VEC_SCRATCH), q)?;
            } else {
                asm.vinsertf128(dst, dst, VecRm::Reg(VEC_SCRATCH), q)?;
            }
        }
        VecWidth::V512 => {
            asm.evex_vinserti32x4(EvexConfig::new(VecWidth::V512), dst, dst, VecRm::Reg(VEC_SCRATCH), q)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_scalar_masked_load(
    asm: &mut Assembler,
    width: VecWidth,
    lane: LaneType,
    dst: VecReg,
    ptr: Gpr,
    mask: VecReg,
    passthru: VecReg,
    tmp1: Gpr,
    tmp2: Gpr,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    // Extract mask bits BEFORE copying passthru -> dst (handles `dst == mask`).
    emit_extract_full_byte_mask(asm, width, mask, tmp1, f)?;
    if dst != passthru {
        emit_vec_mov(asm, width, dst, passthru, f)?;
    }

    let done = asm.create_label();
    let mask_sz = if width == VecWidth::V512 { GprSize::B64 } else { GprSize::B32 };
    asm.test_rr(mask_sz, SCRATCH_GPR_EMIT, SCRATCH_GPR_EMIT)?;
    asm.jcc_label(Cc::E, done);

    let lb = lane.bytes() as usize;
    let lanes_per_128 = 16 / lb;
    let quarters: u8 = match width {
        VecWidth::V128 => 1,
        VecWidth::V256 => 2,
        VecWidth::V512 => 4,
    };
    let avx = f.supports_avx();
    let direct_v128 = width == VecWidth::V128 && dst.enc() < 16;

    for q in 0..quarters {
        if q > 0 {
            asm.shift_imm(EncShiftOp::Shr, mask_sz, GprRm::Reg(SCRATCH_GPR_EMIT), 16)?;
        }
        let skip_q = if quarters > 1 {
            let lbl = asm.create_label();
            asm.test_ri(GprSize::B32, GprRm::Reg(SCRATCH_GPR_EMIT), 0xFFFF)?;
            asm.jcc_label(Cc::E, lbl);
            Some(lbl)
        } else {
            None
        };

        let work = if direct_v128 {
            dst
        } else {
            extract_quarter(asm, width, dst, q, f)?;
            VEC_SCRATCH
        };

        for i in 0..lanes_per_128 {
            let bit = i * lb + (lb - 1);
            let skip = asm.create_label();
            asm.test_ri(GprSize::B32, GprRm::Reg(SCRATCH_GPR_EMIT), (1u32 << bit) as i32)?;
            asm.jcc_label(Cc::E, skip);

            let mem = Mem::base(ptr, (usize::from(q) * 16 + i * lb) as i32);
            emit_load_lane_v128(asm, lb, i as u8, work, mem, tmp1, tmp2, f, avx)?;
            asm.bind_label(skip);
        }

        if !direct_v128 {
            insert_quarter(asm, width, dst, q)?;
        }
        if let Some(lbl) = skip_q {
            asm.bind_label(lbl);
        }
    }

    asm.bind_label(done);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_load_lane_v128(
    asm: &mut Assembler,
    lb: usize,
    lane_idx: u8,
    dst: VecReg,
    mem: Mem,
    tmp1: Gpr,
    tmp2: Gpr,
    f: X86_64Features,
    avx: bool,
) -> Result<(), CodegenError> {
    match lb {
        1 => {
            if f.sse41 {
                asm.pinsrb_vex(dst, GprRm::Mem(mem), lane_idx, avx)?;
            } else {
                let w_idx = lane_idx / 2;
                asm.pextrw(GprRm::Reg(tmp1), dst, w_idx)?;
                asm.movzx(GprSize::B32, tmp2, GprSize::B8, GprRm::Mem(mem))?;
                if (lane_idx & 1) == 0 {
                    asm.alu_ri(EncAluOp::And, GprSize::B32, GprRm::Reg(tmp1), 0xFF00)?;
                } else {
                    asm.alu_ri(EncAluOp::And, GprSize::B32, GprRm::Reg(tmp1), 0x00FF)?;
                    asm.shift_imm(EncShiftOp::Shl, GprSize::B32, GprRm::Reg(tmp2), 8)?;
                }
                asm.alu_rr(EncAluOp::Or, GprSize::B32, tmp1, tmp2)?;
                asm.pinsrw(dst, GprRm::Reg(tmp1), w_idx)?;
            }
        }
        2 => {
            asm.pinsrw_vex(dst, GprRm::Mem(mem), lane_idx, avx)?;
        }
        4 => {
            if f.sse41 {
                asm.pinsrd_vex(dst, GprRm::Mem(mem), lane_idx, avx)?;
            } else {
                asm.mov_rm(GprSize::B32, tmp1, mem)?;
                asm.pinsrw(dst, GprRm::Reg(tmp1), lane_idx * 2)?;
                asm.shift_imm(EncShiftOp::Shr, GprSize::B32, GprRm::Reg(tmp1), 16)?;
                asm.pinsrw(dst, GprRm::Reg(tmp1), lane_idx * 2 + 1)?;
            }
        }
        8 => {
            if f.sse41 {
                asm.pinsrq_vex(dst, GprRm::Mem(mem), lane_idx, avx)?;
            } else {
                asm.mov_rm(GprSize::B64, tmp1, mem)?;
                for k in 0..4u8 {
                    asm.pinsrw(dst, GprRm::Reg(tmp1), lane_idx * 4 + k)?;
                    if k < 3 {
                        asm.shift_imm(EncShiftOp::Shr, GprSize::B64, GprRm::Reg(tmp1), 16)?;
                    }
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_scalar_masked_store(
    asm: &mut Assembler,
    width: VecWidth,
    lane: LaneType,
    ptr: Gpr,
    mask: VecReg,
    val: VecReg,
    tmp1: Gpr,
    tmp2: Gpr,
    f: X86_64Features,
) -> Result<(), CodegenError> {
    emit_extract_full_byte_mask(asm, width, mask, tmp1, f)?;

    let done = asm.create_label();
    let mask_sz = if width == VecWidth::V512 { GprSize::B64 } else { GprSize::B32 };
    asm.test_rr(mask_sz, SCRATCH_GPR_EMIT, SCRATCH_GPR_EMIT)?;
    asm.jcc_label(Cc::E, done);

    let lb = lane.bytes() as usize;
    let lanes_per_128 = 16 / lb;
    let quarters: u8 = match width {
        VecWidth::V128 => 1,
        VecWidth::V256 => 2,
        VecWidth::V512 => 4,
    };
    let avx = f.supports_avx();
    let direct_v128 = width == VecWidth::V128 && val.enc() < 16;

    for q in 0..quarters {
        if q > 0 {
            asm.shift_imm(EncShiftOp::Shr, mask_sz, GprRm::Reg(SCRATCH_GPR_EMIT), 16)?;
        }
        let skip_q = if quarters > 1 {
            let lbl = asm.create_label();
            asm.test_ri(GprSize::B32, GprRm::Reg(SCRATCH_GPR_EMIT), 0xFFFF)?;
            asm.jcc_label(Cc::E, lbl);
            Some(lbl)
        } else {
            None
        };

        let work = if direct_v128 {
            val
        } else {
            extract_quarter(asm, width, val, q, f)?;
            VEC_SCRATCH
        };

        for i in 0..lanes_per_128 {
            let bit = i * lb + (lb - 1);
            let skip = asm.create_label();
            asm.test_ri(GprSize::B32, GprRm::Reg(SCRATCH_GPR_EMIT), (1u32 << bit) as i32)?;
            asm.jcc_label(Cc::E, skip);

            let mem = Mem::base(ptr, (usize::from(q) * 16 + i * lb) as i32);
            emit_store_lane_v128(asm, lb, i as u8, work, mem, tmp1, tmp2, f, avx)?;
            asm.bind_label(skip);
        }

        if let Some(lbl) = skip_q {
            asm.bind_label(lbl);
        }
    }

    asm.bind_label(done);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_store_lane_v128(
    asm: &mut Assembler,
    lb: usize,
    lane_idx: u8,
    src: VecReg,
    mem: Mem,
    tmp1: Gpr,
    tmp2: Gpr,
    f: X86_64Features,
    avx: bool,
) -> Result<(), CodegenError> {
    match lb {
        1 => {
            if f.sse41 {
                asm.pextrb_vex(GprRm::Mem(mem), src, lane_idx, avx)?;
            } else {
                asm.pextrw(GprRm::Reg(tmp1), src, lane_idx / 2)?;
                if (lane_idx & 1) == 1 {
                    asm.shift_imm(EncShiftOp::Shr, GprSize::B32, GprRm::Reg(tmp1), 8)?;
                }
                asm.mov_mr(GprSize::B8, mem, tmp1)?;
            }
        }
        2 => {
            asm.pextrw_vex(GprRm::Reg(tmp1), src, lane_idx, avx)?;
            asm.mov_mr(GprSize::B16, mem, tmp1)?;
        }
        4 => {
            if f.sse41 {
                asm.pextrd_vex(GprRm::Mem(mem), src, lane_idx, avx)?;
            } else {
                asm.pextrw(GprRm::Reg(tmp1), src, lane_idx * 2 + 1)?;
                asm.shift_imm(EncShiftOp::Shl, GprSize::B32, GprRm::Reg(tmp1), 16)?;
                asm.pextrw(GprRm::Reg(tmp2), src, lane_idx * 2)?;
                asm.alu_rr(EncAluOp::Or, GprSize::B32, tmp1, tmp2)?;
                asm.mov_mr(GprSize::B32, mem, tmp1)?;
            }
        }
        8 => {
            if f.sse41 {
                asm.pextrq_vex(GprRm::Mem(mem), src, lane_idx, avx)?;
            } else {
                asm.pextrw(GprRm::Reg(tmp1), src, lane_idx * 4 + 3)?;
                for k in (0..3u8).rev() {
                    asm.shift_imm(EncShiftOp::Shl, GprSize::B64, GprRm::Reg(tmp1), 16)?;
                    asm.pextrw(GprRm::Reg(tmp2), src, lane_idx * 4 + k)?;
                    asm.alu_rr(EncAluOp::Or, GprSize::B64, tmp1, tmp2)?;
                }
                asm.mov_mr(GprSize::B64, mem, tmp1)?;
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::{ModuleCtx, compile_module};
    use wz_ir::{CallingConv, FunctionBuilder, Module, Signature, TypeId, verify_module};
    use wz_target::{CpuFeatures, TargetSpec, X86_64Features};

    fn compile_masked_pair(feat: X86_64Features, vec_ty: TypeId) -> Vec<u8> {
        let mask_ty = vec_ty.vec_mask_type().unwrap();
        let mut m = Module::new(TargetSpec::parse("x86_64-unknown-linux-gnu").unwrap());
        m.target.features = CpuFeatures::X86_64(feat);
        let fid = m.define_function(
            "masked_rw",
            Signature::new(
                vec![TypeId::PTR, TypeId::PTR, TypeId::PTR, TypeId::PTR],
                vec![],
                CallingConv::SysV64,
            ),
            None,
        );
        {
            let f = m.defined_func_mut(fid).unwrap();
            let bb = f.create_block();
            let mut fb = FunctionBuilder::new(f);
            fb.switch_to_block(bb);
            let ptr = fb.param(0);
            let mask_ptr = fb.param(1);
            let pass_ptr = fb.param(2);
            let out_ptr = fb.param(3);
            let mask = fb.load(mask_ptr, mask_ty, 1);
            let pass = fb.load(pass_ptr, vec_ty, 1);
            let loaded = fb.vec_masked_load(ptr, mask, pass, 4);
            fb.vec_masked_store(ptr, mask, loaded, 4);
            fb.store(out_ptr, loaded, 1);
            fb.ret(&[]);
        }
        verify_module(&m).unwrap();
        let fsyms = [crate::SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &fsyms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            patchable_min_prefix: 0,
        };
        let compiled = compile_module(&m, &ctx)
            .expect("VecMaskedLoad/Store should compile cleanly");
        compiled.functions[0].bytes.clone()
    }

    #[test]
    fn vec_masked_load_store_compiles_across_all_x86_tiers() {
        let sse2 = X86_64Features::baseline();
        let sse41 = X86_64Features::x86_64_v2();
        let avx = X86_64Features {
            avx: true,
            xsave_xgetbv: true,
            ..X86_64Features::x86_64_v2()
        };
        let avx2 = X86_64Features::x86_64_v3();
        let avx512f = X86_64Features {
            avx512f: true,
            ..X86_64Features::x86_64_v3()
        };
        let avx512_full = X86_64Features::x86_64_v4();

        for feat in [sse2, sse41, avx, avx2, avx512f, avx512_full] {
            for ty in [
                TypeId::V128_I8,
                TypeId::V128_I16,
                TypeId::V128_I32,
                TypeId::V128_I64,
                TypeId::V128_F32,
                TypeId::V128_F64,
                TypeId::V256_I8,
                TypeId::V256_I16,
                TypeId::V256_I32,
                TypeId::V256_I64,
                TypeId::V256_F32,
                TypeId::V256_F64,
                TypeId::V512_I8,
                TypeId::V512_I16,
                TypeId::V512_I32,
                TypeId::V512_I64,
                TypeId::V512_F32,
                TypeId::V512_F64,
            ] {
                let bytes = compile_masked_pair(feat, ty);
                assert!(!bytes.is_empty(), "empty codegen for {ty:?} on {feat:?}");
            }
        }

        // Verify AVX v256 f32 fast path emits hardware 256-bit vmaskmovps load (0x2C) + store (0x2E).
        let avx_f32 = compile_masked_pair(avx, TypeId::V256_F32);
        let has_vex_0f38_op = |op: u8| {
            avx_f32.windows(4).any(|w| {
                w[0] == 0xC4 && (w[1] & 0x1F) == 0x02 && (w[2] & 0x07) == 0x05 && w[3] == op
            })
        };
        assert!(has_vex_0f38_op(0x2C), "expected 256-bit vmaskmovps load in {avx_f32:02X?}");
        assert!(has_vex_0f38_op(0x2E), "expected 256-bit vmaskmovps store in {avx_f32:02X?}");
    }
}
