//! Machine-code emitters for Milestone 3B extended inline assembly IR:
//! [`AsmCfInst`], [`AsmExt2Inst`], and [`AsmMemInst`].

use wz_regalloc::Inst;

use crate::CodegenError;
use crate::enc::Assembler;
use crate::enc::encode::{AluOp as EncAluOp, ShiftOp};
use crate::enc::encode_ext::{ResolvedGprRm, ResolvedMem, ResolvedVecRm};
use crate::enc::regs::{Gpr, GprSize, KReg, LabelId, Mem, VecRm, VecWidth};
use crate::vcode::{
    AsmBinOp, AsmCacheOp, AsmCfInst, AsmCfTarget, AsmExt2Inst, AsmMem, AsmMemInst, AsmOpEx,
    AsmShiftCount, AsmVecBinImmOp, AsmVecBinOp, AsmVecTernImmOp, AsmVecTernOp,
};

use super::super::EmitCtx;
use super::{resolve_asm_reg, resolve_asm_vec_reg};

fn lookup_local_label(local_labels: &[LabelId], id: u32) -> Result<LabelId, CodegenError> {
    local_labels
        .get(id as usize)
        .copied()
        .ok_or_else(|| CodegenError::new(format!("wz-x86_64: invalid inline asm label id {id}")))
}

fn resolve_asm_mem(
    ctx: &EmitCtx<'_>,
    inst: Inst,
    local_labels: &[LabelId],
    mem: AsmMem,
) -> Result<ResolvedMem, CodegenError> {
    match mem {
        AsmMem::Base {
            base,
            disp,
            seg,
            addr32,
            ..
        } => {
            let m = Mem::Base {
                base: resolve_asm_reg(ctx, inst, base)?,
                disp,
                seg,
            };
            Ok(if addr32 {
                ResolvedMem::Mem32(m)
            } else {
                ResolvedMem::Mem(m)
            })
        }
        AsmMem::BaseIndex {
            base,
            index,
            scale,
            disp,
            seg,
            addr32,
            ..
        } => {
            let b = resolve_asm_reg(ctx, inst, base)?;
            let idx = resolve_asm_reg(ctx, inst, index)?;
            let m = Mem::BaseIndex {
                base: b,
                index: idx,
                scale,
                disp,
                seg,
            };
            Ok(if addr32 {
                ResolvedMem::Mem32(m)
            } else {
                ResolvedMem::Mem(m)
            })
        }
        AsmMem::IndexDisp {
            index,
            scale,
            disp,
            seg,
            addr32,
            ..
        } => {
            let m = Mem::IndexDisp {
                index: resolve_asm_reg(ctx, inst, index)?,
                scale,
                disp,
                seg,
            };
            Ok(if addr32 {
                ResolvedMem::Mem32(m)
            } else {
                ResolvedMem::Mem(m)
            })
        }
        AsmMem::SegAbs { seg, disp, .. } => Ok(ResolvedMem::SegAbs { seg, disp }),
        AsmMem::RipSym {
            sym, reloc, addend, ..
        } => Ok(ResolvedMem::Mem(Mem::RipSym { sym, reloc, addend })),
        AsmMem::RipLabel {
            label_id, addend, ..
        } => Ok(ResolvedMem::Mem(Mem::RipLabel {
            label: lookup_local_label(local_labels, label_id)?,
            addend,
        })),
    }
}

fn resolve_opex_gpr_rm(
    ctx: &EmitCtx<'_>,
    inst: Inst,
    local_labels: &[LabelId],
    op: AsmOpEx,
) -> Result<ResolvedGprRm, CodegenError> {
    match op {
        AsmOpEx::Reg { reg, .. } => Ok(ResolvedGprRm::Reg(resolve_asm_reg(ctx, inst, reg)?)),
        AsmOpEx::Mem(m) => Ok(ResolvedGprRm::Mem(resolve_asm_mem(
            ctx,
            inst,
            local_labels,
            m,
        )?)),
        _ => Err(CodegenError::unsupported(
            "inline asm instruction expected GPR or memory operand",
        )),
    }
}

fn resolve_opex_vec_rm(
    ctx: &EmitCtx<'_>,
    inst: Inst,
    local_labels: &[LabelId],
    op: AsmOpEx,
) -> Result<ResolvedVecRm, CodegenError> {
    match op {
        AsmOpEx::VecReg { reg, .. } => {
            Ok(ResolvedVecRm::Reg(resolve_asm_vec_reg(ctx, inst, reg)?))
        }
        AsmOpEx::Mem(m) => Ok(ResolvedVecRm::Mem(resolve_asm_mem(
            ctx,
            inst,
            local_labels,
            m,
        )?)),
        _ => Err(CodegenError::unsupported(
            "inline asm vector instruction expected vector register or memory operand",
        )),
    }
}

fn to_i32(v: i64) -> Result<i32, CodegenError> {
    i32::try_from(v).map_err(|_| {
        CodegenError::unsupported(&format!("inline asm immediate {v} out of i32 range"))
    })
}

fn to_u8(v: i64) -> Result<u8, CodegenError> {
    u8::try_from(v).map_err(|_| {
        CodegenError::unsupported(&format!("inline asm immediate {v} out of u8 range"))
    })
}

fn kreg_from_u8(k: u8) -> Result<KReg, CodegenError> {
    KReg::from_enc(k)
        .ok_or_else(|| CodegenError::unsupported(&format!("inline asm opmask k{k} out of range")))
}

// =============================================================================
// Local Labels & Control Flow Emission (`AsmCfInst`)
// =============================================================================

pub(super) fn emit_cf_asm(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    local_labels: &[LabelId],
    cf: AsmCfInst,
) -> Result<(), CodegenError> {
    match cf {
        AsmCfInst::Label(id) => {
            asm.bind_label(lookup_local_label(local_labels, id)?);
        }
        AsmCfInst::Jcc { cc, label_id } => {
            asm.jcc_label(cc, lookup_local_label(local_labels, label_id)?);
        }
        AsmCfInst::Jmp(tgt) => match tgt {
            AsmCfTarget::Label(id) => {
                asm.jmp_label(lookup_local_label(local_labels, id)?);
            }
            AsmCfTarget::Sym(sym) => asm.jmp_sym(sym),
            AsmCfTarget::Reg(r) => asm.jmp_reg(resolve_asm_reg(ctx, inst, r)?),
            AsmCfTarget::Mem(m) => {
                let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
                asm.jmp_rmem(rm)?;
            }
        },
        AsmCfInst::Call(tgt) => match tgt {
            AsmCfTarget::Label(id) => {
                asm.call_label(lookup_local_label(local_labels, id)?);
            }
            AsmCfTarget::Sym(sym) => asm.call_sym(sym),
            AsmCfTarget::Reg(r) => asm.call_reg(resolve_asm_reg(ctx, inst, r)?),
            AsmCfTarget::Mem(m) => {
                let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
                asm.call_rmem(rm)?;
            }
        },
        AsmCfInst::Ret { imm16, rep } => {
            if let Some(n) = imm16 {
                asm.ret_imm16(n);
            } else if rep {
                asm.rep_ret();
            } else {
                asm.ret();
            }
        }
    }
    Ok(())
}

// =============================================================================
// Milestone 3B Extended Mnemonic Emission (`AsmExt2Inst`)
// =============================================================================

pub(super) fn emit_ext2_asm(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    local_labels: &[LabelId],
    ext2: AsmExt2Inst,
) -> Result<(), CodegenError> {
    match ext2 {
        AsmExt2Inst::Zero(z) => asm.emit_zero_ext2(z),
        AsmExt2Inst::String { rep, op, size } => asm.emit_string_op(rep, op, size),
        AsmExt2Inst::Cmpxchg16b { mem, prefixes } => {
            let rm = resolve_asm_mem(ctx, inst, local_labels, mem)?;
            asm.cmpxchg16b_rmem(rm, prefixes.lock, prefixes.hle_byte())?;
        }
        AsmExt2Inst::Cmpxchg8b { mem, prefixes } => {
            let rm = resolve_asm_mem(ctx, inst, local_labels, mem)?;
            asm.cmpxchg8b_rmem(rm, prefixes.lock, prefixes.hle_byte())?;
        }
        AsmExt2Inst::Rdpid { dst } => {
            asm.rdpid(resolve_asm_reg(ctx, inst, dst)?);
        }
        AsmExt2Inst::FsGsBase { op, size, reg } => {
            let g = resolve_asm_reg(ctx, inst, reg)?;
            asm.fsgsbase(op, size, g)?;
        }
        AsmExt2Inst::Movbe {
            size,
            reg,
            mem,
            is_store,
        } => {
            let g = resolve_asm_reg(ctx, inst, reg)?;
            let rm = resolve_asm_mem(ctx, inst, local_labels, mem)?;
            asm.movbe_rmem(size, g, rm, is_store)?;
        }
        AsmExt2Inst::Cache { op, mem } => {
            let rm = resolve_asm_mem(ctx, inst, local_labels, mem)?;
            match op {
                AsmCacheOp::PrefetchNta => asm.prefetch_rmem(0, rm)?,
                AsmCacheOp::PrefetchT2 => asm.prefetch_rmem(2, rm)?,
                AsmCacheOp::PrefetchT1 => asm.prefetch_rmem(4, rm)?,
                AsmCacheOp::PrefetchT0 => asm.prefetch_rmem(6, rm)?,
                AsmCacheOp::PrefetchW => asm.prefetch_rmem(1, rm)?,
                AsmCacheOp::Clflush => asm.cache_line_rmem(false, 7, rm)?,
                AsmCacheOp::Clflushopt => asm.cache_line_rmem(true, 7, rm)?,
                AsmCacheOp::Clwb => asm.cache_line_rmem(true, 6, rm)?,
                AsmCacheOp::Xsave => asm.xsave_rmem(false, false, rm)?,
                AsmCacheOp::Xsave64 => asm.xsave_rmem(false, true, rm)?,
                AsmCacheOp::Xrstor => asm.xsave_rmem(true, false, rm)?,
                AsmCacheOp::Xrstor64 => asm.xsave_rmem(true, true, rm)?,
            }
        }
        AsmExt2Inst::MovExtend {
            signed,
            dst,
            dst_size,
            src,
            src_size,
        } => {
            let d = resolve_asm_reg(ctx, inst, dst)?;
            let s = resolve_opex_gpr_rm(ctx, inst, local_labels, src)?;
            asm.mov_extend_rmem(signed, dst_size, d, src_size, s)?;
        }
        AsmExt2Inst::MovAbs { dst, imm } => {
            let d = resolve_asm_reg(ctx, inst, dst)?;
            asm.mov_ri64(d, imm);
        }
        AsmExt2Inst::Bt { size, base, bit } => {
            let b = resolve_opex_gpr_rm(ctx, inst, local_labels, base)?;
            match bit {
                AsmOpEx::Reg { reg, .. } => {
                    let g = resolve_asm_reg(ctx, inst, reg)?;
                    asm.bit_test_rmem_r(0xA3, size, b, g, false, None)?;
                }
                AsmOpEx::Imm(v) => {
                    asm.bit_test_rmem_i(4, size, b, to_u8(v)?, false, None)?;
                }
                _ => {
                    return Err(CodegenError::unsupported(
                        "inline asm `bt` bit operand must be reg or imm8",
                    ));
                }
            }
        }
        AsmExt2Inst::DoubleShift {
            left,
            size,
            dst,
            src,
            count,
        } => {
            let d = resolve_opex_gpr_rm(ctx, inst, local_labels, dst)?;
            let s = resolve_asm_reg(ctx, inst, src)?;
            match count {
                AsmShiftCount::Imm(imm) => asm.double_shift_rmem(left, size, d, s, Some(imm))?,
                AsmShiftCount::Cl(r) => {
                    let cg = resolve_asm_reg(ctx, inst, r)?;
                    if cg != Gpr::Rcx {
                        return Err(CodegenError::unsupported(
                            "inline asm `shld`/`shrd` variable shift requires `cl`",
                        ));
                    }
                    asm.double_shift_rmem(left, size, d, s, None)?;
                }
            }
        }
        AsmExt2Inst::Adx {
            is_adox,
            size,
            dst,
            src,
        } => {
            let d = resolve_asm_reg(ctx, inst, dst)?;
            let s = resolve_opex_gpr_rm(ctx, inst, local_labels, src)?;
            asm.adx_rm(is_adox, size, d, s)?;
        }
        AsmExt2Inst::AdcSbb {
            is_sbb,
            prefixes,
            size,
            dst,
            src,
        } => {
            let eop = if is_sbb { EncAluOp::Sbb } else { EncAluOp::Adc };
            let lock = prefixes.lock;
            let hle = prefixes.hle_byte();
            match (dst, src) {
                (AsmOpEx::Reg { reg: d, .. }, AsmOpEx::Reg { reg: s, .. }) => {
                    let dg = resolve_asm_reg(ctx, inst, d)?;
                    let sg = resolve_asm_reg(ctx, inst, s)?;
                    asm.alu_rr(eop, size, dg, sg)?;
                }
                (AsmOpEx::Reg { reg: d, .. }, AsmOpEx::Imm(v)) => {
                    let dg = resolve_asm_reg(ctx, inst, d)?;
                    asm.alu_rmem_i_prefixed(eop, size, ResolvedGprRm::Reg(dg), to_i32(v)?, false, None)?;
                }
                (AsmOpEx::Reg { reg: d, .. }, AsmOpEx::Mem(m)) => {
                    let dg = resolve_asm_reg(ctx, inst, d)?;
                    let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
                    asm.alu_r_rmem(eop, size, dg, rm)?;
                }
                (AsmOpEx::Mem(m), AsmOpEx::Reg { reg: s, .. }) => {
                    let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
                    let sg = resolve_asm_reg(ctx, inst, s)?;
                    asm.alu_rmem_r_prefixed(eop, size, rm, sg, lock, hle)?;
                }
                (AsmOpEx::Mem(m), AsmOpEx::Imm(v)) => {
                    let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
                    asm.alu_rmem_i_prefixed(eop, size, ResolvedGprRm::Mem(rm), to_i32(v)?, lock, hle)?;
                }
                _ => {
                    return Err(CodegenError::unsupported(
                        "inline asm `adc`/`sbb` operand combination",
                    ));
                }
            }
        }
        AsmExt2Inst::BmiVex3 {
            op,
            size,
            reg,
            vvvv,
            rm,
        } => {
            let r = resolve_asm_reg(ctx, inst, reg)?;
            let v = resolve_asm_reg(ctx, inst, vvvv)?;
            let rm_res = resolve_opex_gpr_rm(ctx, inst, local_labels, rm)?;
            asm.bmi_vex3_rmem(op, size, r, v, rm_res)?;
        }
        AsmExt2Inst::Rorx {
            size,
            dst,
            src,
            imm,
        } => {
            let d = resolve_asm_reg(ctx, inst, dst)?;
            let s = resolve_opex_gpr_rm(ctx, inst, local_labels, src)?;
            asm.rorx_rmem(size, d, s, imm)?;
        }
        AsmExt2Inst::Bmi1Un { op, size, dst, src } => {
            let d = resolve_asm_reg(ctx, inst, dst)?;
            let s = resolve_opex_gpr_rm(ctx, inst, local_labels, src)?;
            asm.bmi1_un_rmem(op, size, d, s)?;
        }
        AsmExt2Inst::CmovCc { cc, size, dst, src } => {
            let d = resolve_asm_reg(ctx, inst, dst)?;
            let s = resolve_opex_gpr_rm(ctx, inst, local_labels, src)?;
            asm.cmovcc_rmem(cc, size, d, s)?;
        }
        AsmExt2Inst::SetCc { cc, dst } => {
            let d = resolve_opex_gpr_rm(ctx, inst, local_labels, dst)?;
            asm.setcc_rmem(cc, d)?;
        }
        AsmExt2Inst::KMovMem {
            width,
            k,
            mem,
            is_store,
        } => {
            let kr = kreg_from_u8(k)?;
            let rm = resolve_asm_mem(ctx, inst, local_labels, mem)?;
            asm.kmov_rmem(width, kr, rm, is_store)?;
        }
        AsmExt2Inst::KBin {
            op,
            width,
            dst,
            src1,
            src2,
        } => {
            asm.kbinop(
                op,
                width,
                kreg_from_u8(dst)?,
                kreg_from_u8(src1)?,
                kreg_from_u8(src2)?,
            );
        }
        AsmExt2Inst::KUn {
            op,
            width,
            dst,
            src,
        } => {
            asm.kunop(op, width, kreg_from_u8(dst)?, kreg_from_u8(src)?);
        }
        AsmExt2Inst::KShift {
            left,
            width,
            dst,
            src,
            imm,
        } => {
            asm.kshift(left, width, kreg_from_u8(dst)?, kreg_from_u8(src)?, imm);
        }
        AsmExt2Inst::KUnpck {
            kind,
            dst,
            src1,
            src2,
        } => {
            asm.kunpck(
                kind,
                kreg_from_u8(dst)?,
                kreg_from_u8(src1)?,
                kreg_from_u8(src2)?,
            );
        }
    }
    Ok(())
}

// =============================================================================
// Extended-Memory Core Scalar/Vector Emission (`AsmMemInst`)
// =============================================================================

pub(super) fn emit_memop_asm(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    local_labels: &[LabelId],
    mop: AsmMemInst,
) -> Result<(), CodegenError> {
    match mop {
        AsmMemInst::Unary {
            op,
            prefixes,
            size,
            dst,
        } => {
            let rm = resolve_asm_mem(ctx, inst, local_labels, dst)?;
            asm.unary_rmem_prefixed(op, size, rm, prefixes.lock, prefixes.hle_byte())?;
        }
        AsmMemInst::Binary {
            op,
            prefixes,
            size,
            dst,
            src,
        } => {
            emit_memop_binary(asm, ctx, inst, local_labels, op, prefixes, size, dst, src)?;
        }
        AsmMemInst::Imul3 {
            size,
            dst,
            src,
            imm,
        } => {
            let dg = resolve_asm_reg(ctx, inst, dst)?;
            let rm = resolve_asm_mem(ctx, inst, local_labels, src)?;
            asm.imul_r_rmem_i(size, dg, rm, imm)?;
        }
        AsmMemInst::VecBinary {
            op,
            width,
            dst,
            src,
        } => {
            emit_memop_vec_binary(asm, ctx, inst, local_labels, op, width, dst, src)?;
        }
        AsmMemInst::VecTernary {
            op,
            width,
            dst,
            src1,
            src2,
        } => {
            let d = resolve_asm_vec_reg(ctx, inst, dst)?;
            let s1 = resolve_asm_vec_reg(ctx, inst, src1)?;
            let rm = resolve_asm_mem(ctx, inst, local_labels, src2)?;
            let ResolvedMem::Mem(m) = rm else {
                return Err(CodegenError::unsupported(
                    "inline asm 3-operand vector instruction does not support segment-absolute addressing",
                ));
            };
            let vrm = VecRm::Mem(m);
            match op {
                AsmVecTernOp::Vpcmpeqb => asm.vpcmpeqb(width, d, s1, vrm)?,
                AsmVecTernOp::Vpcmpeqw => asm.vpcmpeqw(width, d, s1, vrm)?,
                AsmVecTernOp::Vpcmpeqd => asm.vpcmpeqd(width, d, s1, vrm)?,
                AsmVecTernOp::Vpcmpeqq => asm.vpcmpeqq(width, d, s1, vrm)?,
                AsmVecTernOp::Vpxor => asm.vpxor(width, d, s1, vrm)?,
                AsmVecTernOp::Vpor => asm.vpor(width, d, s1, vrm)?,
                AsmVecTernOp::Vpand => asm.vpand(width, d, s1, vrm)?,
                AsmVecTernOp::Vpandn => asm.vpandn(width, d, s1, vrm)?,
                AsmVecTernOp::Vpaddb => asm.vpaddb(width, d, s1, vrm)?,
                AsmVecTernOp::Vpaddw => asm.vpaddw(width, d, s1, vrm)?,
                AsmVecTernOp::Vpaddd => asm.vpaddd(width, d, s1, vrm)?,
                AsmVecTernOp::Vpaddq => asm.vpaddq(width, d, s1, vrm)?,
                AsmVecTernOp::Vpsubb => asm.vpsubb(width, d, s1, vrm)?,
                AsmVecTernOp::Vpsubw => asm.vpsubw(width, d, s1, vrm)?,
                AsmVecTernOp::Vpsubd => asm.vpsubd(width, d, s1, vrm)?,
                AsmVecTernOp::Vpsubq => asm.vpsubq(width, d, s1, vrm)?,
                AsmVecTernOp::Vpmulh { unsigned: true } => asm.vpmulhuw(width, d, s1, vrm)?,
                AsmVecTernOp::Vpmulh { unsigned: false } => asm.vpmulhw(width, d, s1, vrm)?,
                AsmVecTernOp::Vpmadd { ub_sw: false } => asm.vpmaddwd(width, d, s1, vrm)?,
                AsmVecTernOp::Vpmadd { ub_sw: true } => asm.vpmaddubsw(width, d, s1, vrm)?,
                AsmVecTernOp::Vpsadbw => asm.vpsadbw(width, d, s1, vrm)?,
                AsmVecTernOp::Vpack {
                    signed: true,
                    to_byte: true,
                } => asm.vpacksswb(width, d, s1, vrm)?,
                AsmVecTernOp::Vpack {
                    signed: false,
                    to_byte: true,
                } => asm.vpackuswb(width, d, s1, vrm)?,
                AsmVecTernOp::Vpack {
                    signed: true,
                    to_byte: false,
                } => asm.vpackssdw(width, d, s1, vrm)?,
                AsmVecTernOp::Vpack {
                    signed: false,
                    to_byte: false,
                } => asm.vpackusdw(width, d, s1, vrm)?,
                AsmVecTernOp::Vperm { float: false } => asm.vpermd(d, s1, vrm)?,
                AsmVecTernOp::Vperm { float: true } => asm.vpermps(d, s1, vrm)?,
                AsmVecTernOp::Vminps => asm.vminps(width, d, s1, vrm)?,
                AsmVecTernOp::Vmaxps => asm.vmaxps(width, d, s1, vrm)?,
                AsmVecTernOp::Vpmulhrsw => asm.vpmulhrsw(width, d, s1, vrm)?,
                AsmVecTernOp::Vpermi2 { word: false } => {
                    asm.evex_vpermi2b(crate::enc::EvexConfig::new(width), d, s1, vrm)?;
                }
                AsmVecTernOp::Vpermi2 { word: true } => {
                    asm.evex_vpermi2w(crate::enc::EvexConfig::new(width), d, s1, vrm)?;
                }
                AsmVecTernOp::Vpshufb => asm.vpshufb(width, d, s1, vrm)?,
                AsmVecTernOp::Fma3 {
                    opcode,
                    double,
                    scalar,
                } => {
                    let eff_w = if scalar { VecWidth::V128 } else { width };
                    asm.vex_fma3(eff_w, opcode, double, d, s1, vrm)?;
                }
            }
        }
        AsmMemInst::VecBinaryImm {
            op, dst, src, imm, ..
        } => {
            let d = resolve_asm_vec_reg(ctx, inst, dst)?;
            let ResolvedMem::Mem(m) = resolve_asm_mem(ctx, inst, local_labels, src)? else {
                return Err(CodegenError::unsupported(
                    "inline asm vector imm instruction does not support segment-absolute addressing",
                ));
            };
            let vrm = VecRm::Mem(m);
            match op {
                AsmVecBinImmOp::Pclmulqdq => asm.pclmulqdq(d, vrm, imm)?,
                AsmVecBinImmOp::Sha1rnds4 => asm.sha1rnds4(d, vrm, imm)?,
                AsmVecBinImmOp::Cmpps => asm.cmpps(d, vrm, imm)?,
            }
        }
        AsmMemInst::VecTernaryImm {
            op,
            width,
            dst,
            src1,
            src2,
            imm,
        } => {
            let d = resolve_asm_vec_reg(ctx, inst, dst)?;
            let s1 = resolve_asm_vec_reg(ctx, inst, src1)?;
            let ResolvedMem::Mem(m) = resolve_asm_mem(ctx, inst, local_labels, src2)? else {
                return Err(CodegenError::unsupported(
                    "inline asm vpclmulqdq does not support segment-absolute addressing",
                ));
            };
            match op {
                AsmVecTernImmOp::Vpclmulqdq => asm.vpclmulqdq(width, d, s1, VecRm::Mem(m), imm)?,
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_memop_binary(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    local_labels: &[LabelId],
    op: AsmBinOp,
    prefixes: crate::vcode::AsmPrefixes,
    size: GprSize,
    dst: AsmOpEx,
    src: AsmOpEx,
) -> Result<(), CodegenError> {
    let lock = prefixes.lock;
    let hle = prefixes.hle_byte();

    match op {
        AsmBinOp::Mov => match (dst, src) {
            (AsmOpEx::Reg { reg: d, .. }, AsmOpEx::Mem(m)) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
                asm.mov_r_rmem(size, dg, rm)?;
            }
            (AsmOpEx::Mem(m), AsmOpEx::Reg { reg: s, .. }) => {
                let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
                let sg = resolve_asm_reg(ctx, inst, s)?;
                asm.mov_rmem_r(size, rm, sg)?;
            }
            (AsmOpEx::Mem(m), AsmOpEx::Imm(v)) => {
                let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
                asm.mov_rmem_i(size, rm, to_i32(v)?)?;
            }
            _ => {
                return Err(CodegenError::unsupported(
                    "inline asm extended-memory `mov` operand combination",
                ));
            }
        },
        AsmBinOp::Add
        | AsmBinOp::Sub
        | AsmBinOp::And
        | AsmBinOp::Or
        | AsmBinOp::Xor
        | AsmBinOp::Cmp => {
            let eop = match op {
                AsmBinOp::Add => EncAluOp::Add,
                AsmBinOp::Sub => EncAluOp::Sub,
                AsmBinOp::And => EncAluOp::And,
                AsmBinOp::Or => EncAluOp::Or,
                AsmBinOp::Xor => EncAluOp::Xor,
                AsmBinOp::Cmp => EncAluOp::Cmp,
                _ => unreachable!(),
            };
            match (dst, src) {
                (AsmOpEx::Reg { reg: d, .. }, AsmOpEx::Mem(m)) => {
                    let dg = resolve_asm_reg(ctx, inst, d)?;
                    let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
                    asm.alu_r_rmem(eop, size, dg, rm)?;
                }
                (AsmOpEx::Mem(m), AsmOpEx::Reg { reg: s, .. }) => {
                    let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
                    let sg = resolve_asm_reg(ctx, inst, s)?;
                    asm.alu_rmem_r_prefixed(eop, size, rm, sg, lock, hle)?;
                }
                (AsmOpEx::Mem(m), AsmOpEx::Imm(v)) => {
                    let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
                    asm.alu_rmem_i_prefixed(eop, size, ResolvedGprRm::Mem(rm), to_i32(v)?, lock, hle)?;
                }
                _ => {
                    return Err(CodegenError::unsupported(
                        "inline asm extended-memory ALU operand combination",
                    ));
                }
            }
        }
        AsmBinOp::Test => match (dst, src) {
            (AsmOpEx::Mem(m), AsmOpEx::Reg { reg: s, .. }) => {
                let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
                let sg = resolve_asm_reg(ctx, inst, s)?;
                asm.test_rmem_r(size, ResolvedGprRm::Mem(rm), sg)?;
            }
            (AsmOpEx::Reg { reg: d, .. }, AsmOpEx::Mem(m)) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
                asm.test_rmem_r(size, ResolvedGprRm::Mem(rm), dg)?;
            }
            (AsmOpEx::Mem(m), AsmOpEx::Imm(v)) => {
                let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
                asm.test_rmem_i(size, ResolvedGprRm::Mem(rm), to_i32(v)?)?;
            }
            _ => {
                return Err(CodegenError::unsupported(
                    "inline asm extended-memory `test` operand combination",
                ));
            }
        },
        AsmBinOp::Shl | AsmBinOp::Shr | AsmBinOp::Sar | AsmBinOp::Rol | AsmBinOp::Ror => {
            let sop = match op {
                AsmBinOp::Shl => ShiftOp::Shl,
                AsmBinOp::Shr => ShiftOp::Shr,
                AsmBinOp::Sar => ShiftOp::Sar,
                AsmBinOp::Rol => ShiftOp::Rol,
                AsmBinOp::Ror => ShiftOp::Ror,
                _ => unreachable!(),
            };
            let AsmOpEx::Mem(m) = dst else {
                return Err(CodegenError::unsupported(
                    "inline asm extended-memory shift requires memory destination",
                ));
            };
            let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
            match src {
                AsmOpEx::Imm(v) => asm.shift_rmem_imm(sop, size, rm, to_u8(v)?)?,
                AsmOpEx::Reg { reg: s, .. } => {
                    let sg = resolve_asm_reg(ctx, inst, s)?;
                    if sg != Gpr::Rcx {
                        return Err(CodegenError::unsupported(
                            "inline asm variable shift requires cl/rcx count",
                        ));
                    }
                    asm.shift_rmem_cl(sop, size, rm)?;
                }
                _ => {
                    return Err(CodegenError::unsupported(
                        "inline asm shift operand combination",
                    ));
                }
            }
        }
        AsmBinOp::Imul => {
            let (AsmOpEx::Reg { reg: d, .. }, AsmOpEx::Mem(m)) = (dst, src) else {
                return Err(CodegenError::unsupported(
                    "inline asm extended-memory `imul` operand combination",
                ));
            };
            let dg = resolve_asm_reg(ctx, inst, d)?;
            let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
            asm.imul_r_rmem(size, dg, rm)?;
        }
        AsmBinOp::Bts | AsmBinOp::Btr | AsmBinOp::Btc => {
            let rm = resolve_opex_gpr_rm(ctx, inst, local_labels, dst)?;
            let (op2, ext) = match op {
                AsmBinOp::Bts => (0xABu8, 5u8),
                AsmBinOp::Btr => (0xB3u8, 6u8),
                AsmBinOp::Btc => (0xBBu8, 7u8),
                _ => unreachable!(),
            };
            match src {
                AsmOpEx::Reg { reg: s, .. } => {
                    let sg = resolve_asm_reg(ctx, inst, s)?;
                    asm.bit_test_rmem_r(op2, size, rm, sg, lock, hle)?;
                }
                AsmOpEx::Imm(v) => {
                    asm.bit_test_rmem_i(ext, size, rm, to_u8(v)?, lock, hle)?;
                }
                _ => {
                    return Err(CodegenError::unsupported(
                        "inline asm bts/btr/btc operand combination",
                    ));
                }
            }
        }
        AsmBinOp::Xchg => match (dst, src) {
            (AsmOpEx::Mem(m), AsmOpEx::Reg { reg: s, .. }) => {
                let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
                let sg = resolve_asm_reg(ctx, inst, s)?;
                asm.xchg_r_rmem_prefixed(size, sg, rm, lock, hle)?;
            }
            (AsmOpEx::Reg { reg: d, .. }, AsmOpEx::Mem(m)) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
                asm.xchg_r_rmem_prefixed(size, dg, rm, lock, hle)?;
            }
            _ => {
                return Err(CodegenError::unsupported(
                    "inline asm extended-memory `xchg` operand combination",
                ));
            }
        },
        AsmBinOp::Xadd | AsmBinOp::Cmpxchg => {
            let (AsmOpEx::Mem(m), AsmOpEx::Reg { reg: s, .. }) = (dst, src) else {
                return Err(CodegenError::unsupported(
                    "inline asm extended-memory `xadd`/`cmpxchg` requires (mem, reg)",
                ));
            };
            let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
            let sg = resolve_asm_reg(ctx, inst, s)?;
            if op == AsmBinOp::Xadd {
                asm.xadd_rmem_r_prefixed(size, rm, sg, lock, hle)?;
            } else {
                asm.cmpxchg_rmem_r_prefixed(size, rm, sg, lock, hle)?;
            }
        }
        AsmBinOp::Popcnt | AsmBinOp::Lzcnt | AsmBinOp::Tzcnt | AsmBinOp::Bsf | AsmBinOp::Bsr => {
            let (AsmOpEx::Reg { reg: d, .. }, AsmOpEx::Mem(m)) = (dst, src) else {
                return Err(CodegenError::unsupported(
                    "inline asm extended-memory bit-scan requires (reg, mem)",
                ));
            };
            let dg = resolve_asm_reg(ctx, inst, d)?;
            let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
            let (mand, op2) = match op {
                AsmBinOp::Popcnt => (Some(0xF3), 0xB8),
                AsmBinOp::Lzcnt => (Some(0xF3), 0xBD),
                AsmBinOp::Tzcnt => (Some(0xF3), 0xBC),
                AsmBinOp::Bsf => (None, 0xBC),
                AsmBinOp::Bsr => (None, 0xBD),
                _ => unreachable!(),
            };
            asm.bit_scan_rmem(mand, op2, size, dg, rm)?;
        }
        AsmBinOp::Lea => {
            let (AsmOpEx::Reg { reg: d, .. }, AsmOpEx::Mem(m)) = (dst, src) else {
                return Err(CodegenError::unsupported(
                    "inline asm `lea` requires (reg, mem)",
                ));
            };
            let dg = resolve_asm_reg(ctx, inst, d)?;
            match resolve_asm_mem(ctx, inst, local_labels, m)? {
                ResolvedMem::Mem(mem) => asm.lea(size, dg, mem)?,
                ext @ ResolvedMem::Mem32(_) => asm.lea_rmem(size, dg, ext)?,
                ResolvedMem::SegAbs { .. } => {
                    return Err(CodegenError::unsupported(
                        "inline asm `lea` does not support segment-absolute addressing",
                    ));
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_memop_vec_binary(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    local_labels: &[LabelId],
    op: AsmVecBinOp,
    width: VecWidth,
    dst: AsmOpEx,
    src: AsmOpEx,
) -> Result<(), CodegenError> {
    match (dst, src) {
        (AsmOpEx::VecReg { reg: dv, .. }, src_op) => {
            let d = resolve_asm_vec_reg(ctx, inst, dv)?;
            let rrm = resolve_opex_vec_rm(ctx, inst, local_labels, src_op)?;
            if let Some(vrm) = Assembler::as_std_vec_rm(rrm) {
                match op {
                    AsmVecBinOp::Movdqa => asm.movdqa_rm(d, vrm)?,
                    AsmVecBinOp::Movdqu => asm.movdqu_rm(d, vrm)?,
                    AsmVecBinOp::Movaps => asm.movaps_rm(d, vrm)?,
                    AsmVecBinOp::Movups => asm.movups_rm(d, vrm)?,
                    AsmVecBinOp::Movsd => asm.movsd_rm(d, vrm)?,
                    AsmVecBinOp::Movss => asm.movss_rm(d, vrm)?,
                    AsmVecBinOp::Vmovdqa => asm.vmovdqa_rm(width, d, vrm)?,
                    AsmVecBinOp::Vmovdqu => asm.vmovdqu_rm(width, d, vrm)?,
                    AsmVecBinOp::Vmovaps => asm.vmovaps_rm(width, d, vrm)?,
                    AsmVecBinOp::Vmovups => asm.vmovups_rm(width, d, vrm)?,
                    AsmVecBinOp::Pcmpeqb => asm.pcmpeqb(d, vrm)?,
                    AsmVecBinOp::Pcmpeqw => asm.pcmpeqw(d, vrm)?,
                    AsmVecBinOp::Pcmpeqd => asm.pcmpeqd(d, vrm)?,
                    AsmVecBinOp::Pcmpeqq => asm.pcmpeqq(d, vrm)?,
                    AsmVecBinOp::Pxor => asm.pxor(d, vrm)?,
                    AsmVecBinOp::Por => asm.por(d, vrm)?,
                    AsmVecBinOp::Pand => asm.pand(d, vrm)?,
                    AsmVecBinOp::Pandn => asm.pandn(d, vrm)?,
                    AsmVecBinOp::Paddb => asm.paddb(d, vrm)?,
                    AsmVecBinOp::Paddw => asm.paddw(d, vrm)?,
                    AsmVecBinOp::Paddd => asm.paddd(d, vrm)?,
                    AsmVecBinOp::Paddq => asm.paddq(d, vrm)?,
                    AsmVecBinOp::Psubb => asm.psubb(d, vrm)?,
                    AsmVecBinOp::Psubw => asm.psubw(d, vrm)?,
                    AsmVecBinOp::Psubd => asm.psubd(d, vrm)?,
                    AsmVecBinOp::Psubq => asm.psubq(d, vrm)?,
                    AsmVecBinOp::Pmulhuw => asm.pmulhuw(d, vrm)?,
                    AsmVecBinOp::Pmulhw => asm.pmulhw(d, vrm)?,
                    AsmVecBinOp::Pmaddwd => asm.pmaddwd(d, vrm)?,
                    AsmVecBinOp::Pmaddubsw => asm.pmaddubsw(d, vrm)?,
                    AsmVecBinOp::Psadbw => asm.psadbw(d, vrm)?,
                    AsmVecBinOp::Packsswb => asm.packsswb(d, vrm)?,
                    AsmVecBinOp::Packuswb => asm.packuswb(d, vrm)?,
                    AsmVecBinOp::Packssdw => asm.packssdw(d, vrm)?,
                    AsmVecBinOp::Packusdw => asm.packusdw(d, vrm)?,
                    AsmVecBinOp::Pshufb => asm.pshufb(d, vrm)?,
                    AsmVecBinOp::Sha1nexte => asm.sha1nexte(d, vrm)?,
                    AsmVecBinOp::Sha1msg1 => asm.sha1msg1(d, vrm)?,
                    AsmVecBinOp::Sha1msg2 => asm.sha1msg2(d, vrm)?,
                    AsmVecBinOp::Sha256msg1 => asm.sha256msg1(d, vrm)?,
                    AsmVecBinOp::Sha256msg2 => asm.sha256msg2(d, vrm)?,
                    AsmVecBinOp::Sha256rnds2 => asm.sha256rnds2(d, vrm)?,
                    AsmVecBinOp::Addss => asm.addss(d, vrm)?,
                    AsmVecBinOp::Addsd => asm.addsd(d, vrm)?,
                    AsmVecBinOp::Subss => asm.subss(d, vrm)?,
                    AsmVecBinOp::Subsd => asm.subsd(d, vrm)?,
                    AsmVecBinOp::Mulss => asm.mulss(d, vrm)?,
                    AsmVecBinOp::Mulsd => asm.mulsd(d, vrm)?,
                    AsmVecBinOp::Divss => asm.divss(d, vrm)?,
                    AsmVecBinOp::Divsd => asm.divsd(d, vrm)?,
                    AsmVecBinOp::Sqrtss => asm.sqrtss(d, vrm)?,
                    AsmVecBinOp::Sqrtsd => asm.sqrtsd(d, vrm)?,
                    AsmVecBinOp::Minss => asm.minss(d, vrm)?,
                    AsmVecBinOp::Minsd => asm.minsd(d, vrm)?,
                    AsmVecBinOp::Maxss => asm.maxss(d, vrm)?,
                    AsmVecBinOp::Maxsd => asm.maxsd(d, vrm)?,
                    AsmVecBinOp::Ucomiss => asm.ucomiss(d, vrm)?,
                    AsmVecBinOp::Ucomisd => asm.ucomisd(d, vrm)?,
                    AsmVecBinOp::Minps => asm.minps(d, vrm)?,
                    AsmVecBinOp::Maxps => asm.maxps(d, vrm)?,
                    AsmVecBinOp::Cvtps2dq => asm.cvtps2dq(d, vrm)?,
                    AsmVecBinOp::Phminposuw => asm.phminposuw(d, vrm)?,
                    AsmVecBinOp::Pmulhrsw => asm.pmulhrsw(d, vrm)?,
                    AsmVecBinOp::Vcvtps2dq => asm.vcvtps2dq(width, d, vrm)?,
                    AsmVecBinOp::Pmovmskb | AsmVecBinOp::Vpmovmskb => {
                        return Err(CodegenError::unsupported(
                            "inline asm pmovmskb does not accept memory operand",
                        ));
                    }
                }
            } else if let ResolvedVecRm::Mem(ext @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_))) = rrm {
                match op {
                    AsmVecBinOp::Movdqa => {
                        asm.sse_vec_ext_mem(Some(0x66), &[0x0F, 0x6F], d, ext)?;
                    }
                    AsmVecBinOp::Movdqu => {
                        asm.sse_vec_ext_mem(Some(0xF3), &[0x0F, 0x6F], d, ext)?;
                    }
                    AsmVecBinOp::Movaps => {
                        asm.sse_vec_ext_mem(None, &[0x0F, 0x28], d, ext)?;
                    }
                    AsmVecBinOp::Movups => {
                        asm.sse_vec_ext_mem(None, &[0x0F, 0x10], d, ext)?;
                    }
                    AsmVecBinOp::Movsd => {
                        asm.sse_vec_ext_mem(Some(0xF2), &[0x0F, 0x10], d, ext)?;
                    }
                    AsmVecBinOp::Movss => {
                        asm.sse_vec_ext_mem(Some(0xF3), &[0x0F, 0x10], d, ext)?;
                    }
                    AsmVecBinOp::Vmovdqa => {
                        asm.vex_vec_ext_mem(width, 1, 0x6F, d, ext)?;
                    }
                    AsmVecBinOp::Vmovdqu => {
                        asm.vex_vec_ext_mem(width, 2, 0x6F, d, ext)?;
                    }
                    AsmVecBinOp::Vmovaps => {
                        asm.vex_vec_ext_mem(width, 0, 0x28, d, ext)?;
                    }
                    AsmVecBinOp::Vmovups => {
                        asm.vex_vec_ext_mem(width, 0, 0x10, d, ext)?;
                    }
                    _ => {
                        return Err(CodegenError::unsupported(
                            "inline asm vector op does not support segment-absolute or 32-bit addressing",
                        ));
                    }
                }
            }
        }
        (AsmOpEx::Mem(m), AsmOpEx::VecReg { reg: sv, .. }) => {
            let s = resolve_asm_vec_reg(ctx, inst, sv)?;
            let rm = resolve_asm_mem(ctx, inst, local_labels, m)?;
            match rm {
                ResolvedMem::Mem(mem) => match op {
                    AsmVecBinOp::Movdqa => asm.movdqa_mr(mem, s)?,
                    AsmVecBinOp::Movdqu => asm.movdqu_mr(mem, s)?,
                    AsmVecBinOp::Movaps => asm.movaps_mr(mem, s)?,
                    AsmVecBinOp::Movups => asm.movups_mr(mem, s)?,
                    AsmVecBinOp::Movsd => asm.movsd_mr(mem, s)?,
                    AsmVecBinOp::Movss => asm.movss_mr(mem, s)?,
                    AsmVecBinOp::Vmovdqa => asm.vmovdqa_mr(width, mem, s)?,
                    AsmVecBinOp::Vmovdqu => asm.vmovdqu_mr(width, mem, s)?,
                    AsmVecBinOp::Vmovaps => asm.vmovaps_mr(width, mem, s)?,
                    AsmVecBinOp::Vmovups => asm.vmovups_mr(width, mem, s)?,
                    _ => {
                        return Err(CodegenError::unsupported(
                            "inline asm vector store operand combination",
                        ));
                    }
                },
                ext @ (ResolvedMem::SegAbs { .. } | ResolvedMem::Mem32(_)) => match op {
                    AsmVecBinOp::Movdqa => {
                        asm.sse_vec_ext_mem(Some(0x66), &[0x0F, 0x7F], s, ext)?;
                    }
                    AsmVecBinOp::Movdqu => {
                        asm.sse_vec_ext_mem(Some(0xF3), &[0x0F, 0x7F], s, ext)?;
                    }
                    AsmVecBinOp::Movaps => {
                        asm.sse_vec_ext_mem(None, &[0x0F, 0x29], s, ext)?;
                    }
                    AsmVecBinOp::Movups => {
                        asm.sse_vec_ext_mem(None, &[0x0F, 0x11], s, ext)?;
                    }
                    AsmVecBinOp::Movsd => {
                        asm.sse_vec_ext_mem(Some(0xF2), &[0x0F, 0x11], s, ext)?;
                    }
                    AsmVecBinOp::Movss => {
                        asm.sse_vec_ext_mem(Some(0xF3), &[0x0F, 0x11], s, ext)?;
                    }
                    AsmVecBinOp::Vmovdqa => {
                        asm.vex_vec_ext_mem(width, 1, 0x7F, s, ext)?;
                    }
                    AsmVecBinOp::Vmovdqu => {
                        asm.vex_vec_ext_mem(width, 2, 0x7F, s, ext)?;
                    }
                    AsmVecBinOp::Vmovaps => {
                        asm.vex_vec_ext_mem(width, 0, 0x29, s, ext)?;
                    }
                    AsmVecBinOp::Vmovups => {
                        asm.vex_vec_ext_mem(width, 0, 0x11, s, ext)?;
                    }
                    _ => {
                        return Err(CodegenError::unsupported(
                            "inline asm vector store does not support segment-absolute or 32-bit addressing",
                        ));
                    }
                },
            }
        }
        _ => {
            return Err(CodegenError::unsupported(
                "inline asm extended-memory vector move operand combination",
            ));
        }
    }
    Ok(())
}
