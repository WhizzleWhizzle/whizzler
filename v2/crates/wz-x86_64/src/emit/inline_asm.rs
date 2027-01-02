use super::*;

#[path = "inline_asm_ext.rs"]
mod inline_asm_ext;

fn resolve_asm_reg(ctx: &EmitCtx<'_>, inst: Inst, r: AsmRegRef) -> Result<Gpr, CodegenError> {
    match r {
        AsmRegRef::Op(op_idx) => gpr_op(ctx.alloc, inst, usize::from(op_idx)),
        AsmRegRef::Fixed(g) => Ok(g),
    }
}

fn resolve_asm_vec_reg(
    ctx: &EmitCtx<'_>,
    inst: Inst,
    r: AsmVecRegRef,
) -> Result<VecReg, CodegenError> {
    match r {
        AsmVecRegRef::Op(op_idx) => Ok(vec_op(ctx.alloc, inst, usize::from(op_idx))?.0),
        AsmVecRegRef::Fixed(v) => Ok(v),
    }
}

fn resolve_asm_gpr_rm(
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: AsmOperand,
) -> Result<GprRm, CodegenError> {
    match op {
        AsmOperand::Reg { reg, .. } => Ok(GprRm::Reg(resolve_asm_reg(ctx, inst, reg)?)),
        AsmOperand::MemBaseDisp { base, disp, .. } => {
            Ok(GprRm::Mem(Mem::base(resolve_asm_reg(ctx, inst, base)?, disp)))
        }
        _ => Err(CodegenError::unsupported(
            "inline asm scalar instruction expected GPR or memory operand",
        )),
    }
}

fn resolve_asm_vec_rm(
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: AsmOperand,
) -> Result<VecRm, CodegenError> {
    match op {
        AsmOperand::VecReg { reg, .. } => Ok(VecRm::Reg(resolve_asm_vec_reg(ctx, inst, reg)?)),
        AsmOperand::MemBaseDisp { base, disp, .. } => {
            Ok(VecRm::Mem(Mem::base(resolve_asm_reg(ctx, inst, base)?, disp)))
        }
        _ => Err(CodegenError::unsupported(
            "inline asm vector instruction expected vector register or memory operand",
        )),
    }
}

pub(super) fn emit_inline_asm(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    data: &InlineAsmData,
) -> Result<(), CodegenError> {
    let mut num_labels = 0u32;
    for ai in &data.insts {
        if let AsmInst::Cf(crate::vcode::AsmCfInst::Label(id)) = *ai {
            num_labels = num_labels.max(id + 1);
        }
    }
    let mut local_labels: Vec<LabelId> = Vec::with_capacity(num_labels as usize);
    for _ in 0..num_labels {
        local_labels.push(asm.create_label());
    }

    for ai in &data.insts {
        emit_inline_asm_inst(asm, ctx, inst, &local_labels, ai)?;
    }
    if data.noreturn {
        asm.ud2();
    }
    Ok(())
}

pub(super) fn emit_inline_asm_br(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    data: &InlineAsmBrData,
    next_block: Option<MBlock>,
) -> Result<(), CodegenError> {
    let local_exit = data.local_exit.then(|| asm.create_label());
    let target_labels: Vec<LabelId> = if let Some(exit_lbl) = local_exit {
        vec![exit_lbl; data.label_targets.len()]
    } else {
        data.label_targets
            .iter()
            .map(|&mb| block_label(ctx.block_labels, mb))
            .collect::<Result<_, _>>()?
    };
    let mut resolve_gpr = |r| resolve_asm_reg(ctx, inst, r);
    let mut emit_std =
        |a: &mut Assembler, ai: &AsmInst| emit_inline_asm_inst(a, ctx, inst, &[], ai);
    crate::isel::asm::asm_br::emit_inline_asm_br_steps(
        asm,
        &data.steps,
        &target_labels,
        &mut resolve_gpr,
        &mut emit_std,
        data.noreturn,
    )?;
    if let Some(exit_lbl) = local_exit {
        asm.bind_label(exit_lbl);
    } else if let Some(ft) = data.fallthrough
        && Some(ft) != next_block
    {
        asm.jmp_label(block_label(ctx.block_labels, ft)?);
    }
    Ok(())
}

fn emit_inline_asm_inst(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    local_labels: &[LabelId],
    ai: &AsmInst,
) -> Result<(), CodegenError> {
    match ai {
            AsmInst::Zero(op) => match op {
                AsmZeroOp::Nop => asm.nop_len(1),
                AsmZeroOp::Pause => asm.pause(),
                AsmZeroOp::Mfence => asm.mfence(),
                AsmZeroOp::Lfence => asm.lfence(),
                AsmZeroOp::Sfence => asm.sfence(),
                AsmZeroOp::Ud2 => asm.ud2(),
                AsmZeroOp::Int3 => asm.int3(),
                AsmZeroOp::Cpuid => asm.cpuid(),
                AsmZeroOp::Rdtsc => asm.rdtsc(),
                AsmZeroOp::Rdtscp => asm.rdtscp(),
                AsmZeroOp::Xgetbv => asm.xgetbv(),
                AsmZeroOp::Cld => asm.cld(),
                AsmZeroOp::Std => asm.std_flag(),
                AsmZeroOp::Vzeroupper => asm.vzeroupper(),
            },
            AsmInst::Int(imm) => asm.int_imm(*imm),
            AsmInst::PushImm(imm) => asm.push_imm32(*imm),
            AsmInst::Unary {
                op,
                prefixes,
                dst,
                size,
            } => {
                let rm = resolve_asm_gpr_rm(ctx, inst, *dst)?;
                let lock = prefixes.lock;
                let hle = prefixes.hle_byte();
                match op {
                    AsmUnOp::Inc => asm.inc_rm_prefixed(*size, rm, lock, hle)?,
                    AsmUnOp::Dec => asm.dec_rm_prefixed(*size, rm, lock, hle)?,
                    AsmUnOp::Neg => asm.neg_prefixed(*size, rm, lock, hle)?,
                    AsmUnOp::Not => asm.not_prefixed(*size, rm, lock, hle)?,
                    AsmUnOp::Div | AsmUnOp::Idiv | AsmUnOp::Mul | AsmUnOp::Imul
                    | AsmUnOp::Bswap | AsmUnOp::Push | AsmUnOp::Pop => {
                        if !prefixes.is_empty() {
                            return Err(CodegenError::unsupported(
                                "inline asm prefix on non-lockable unary instruction",
                            ));
                        }
                        match op {
                            AsmUnOp::Div => asm.div_r(*size, rm)?,
                            AsmUnOp::Idiv => asm.idiv_r(*size, rm)?,
                            AsmUnOp::Mul => asm.mul_r(*size, rm)?,
                            AsmUnOp::Imul => asm.imul_r(*size, rm)?,
                            AsmUnOp::Bswap => {
                                let GprRm::Reg(d) = rm else {
                                    return Err(CodegenError::unsupported(
                                        "inline asm bswap requires register operand",
                                    ));
                                };
                                asm.bswap(*size, d)?;
                            }
                            AsmUnOp::Push => {
                                let GprRm::Reg(d) = rm else {
                                    return Err(CodegenError::unsupported(
                                        "inline asm push requires register operand",
                                    ));
                                };
                                asm.push(d);
                            }
                            AsmUnOp::Pop => {
                                let GprRm::Reg(d) = rm else {
                                    return Err(CodegenError::unsupported(
                                        "inline asm pop requires register operand",
                                    ));
                                };
                                asm.pop(d);
                            }
                            _ => unreachable!(),
                        }
                    }
                }
            }
            AsmInst::Imul3 {
                size,
                dst,
                src,
                imm,
            } => {
                let d = resolve_asm_reg(ctx, inst, *dst)?;
                let s = resolve_asm_reg(ctx, inst, *src)?;
                asm.imul_rri(*size, d, GprRm::Reg(s), *imm)?;
            }
            AsmInst::Binary {
                op,
                prefixes,
                size,
                dst,
                src,
            } => {
                emit_inline_asm_binary(asm, ctx, inst, *op, *prefixes, *size, *dst, *src)?;
            }
            AsmInst::VecBinary {
                op,
                width,
                dst,
                src,
            } => {
                emit_inline_asm_vec_binary(asm, ctx, inst, *op, *width, *dst, *src)?;
            }
            AsmInst::VecTernary {
                op,
                width,
                dst,
                src1,
                src2,
            } => {
                emit_inline_asm_vec_ternary(asm, ctx, inst, *op, *width, *dst, *src1, *src2)?;
            }
            AsmInst::VecBinaryImm {
                op,
                dst,
                src,
                imm,
                ..
            } => {
                let d = resolve_asm_vec_reg(ctx, inst, *dst)?;
                let rm = resolve_asm_vec_rm(ctx, inst, *src)?;
                match op {
                    AsmVecBinImmOp::Pclmulqdq if ctx.cfg.features.supports_avx() => {
                        asm.vpclmulqdq(VecWidth::V128, d, d, rm, *imm)?
                    }
                    AsmVecBinImmOp::Pclmulqdq => asm.pclmulqdq(d, rm, *imm)?,
                    AsmVecBinImmOp::Sha1rnds4 => asm.sha1rnds4(d, rm, *imm)?,
                    AsmVecBinImmOp::Cmpps => asm.cmpps(d, rm, *imm)?,
                }
            }
            AsmInst::VecTernaryImm {
                op,
                width,
                dst,
                src1,
                src2,
                imm,
            } => {
                let d = resolve_asm_vec_reg(ctx, inst, *dst)?;
                let s1 = resolve_asm_vec_reg(ctx, inst, *src1)?;
                let s2 = resolve_asm_vec_rm(ctx, inst, *src2)?;
                match op {
                    AsmVecTernImmOp::Vpclmulqdq => asm.vpclmulqdq(*width, d, s1, s2, *imm)?,
                }
            }
            AsmInst::VecQuaternary {
                opcode,
                width,
                dst,
                src1,
                src2,
                src3,
            } => {
                let d = resolve_asm_vec_reg(ctx, inst, *dst)?;
                let s1 = resolve_asm_vec_reg(ctx, inst, *src1)?;
                let s2 = resolve_asm_vec_reg(ctx, inst, *src2)?;
                let s3 = resolve_asm_vec_reg(ctx, inst, *src3)?;
                asm.vex_fma4_reg(*width, *opcode, d, s1, s2, s3)?;
            }
            AsmInst::Ext(ext) => {
                let mut rg = |r| resolve_asm_reg(ctx, inst, r);
                let mut rv = |v| resolve_asm_vec_reg(ctx, inst, v);
                crate::isel::asm_x86_ext::emit_ext_asm(asm, &mut rg, &mut rv, ext)?;
            }
            AsmInst::Cf(cf) => {
                inline_asm_ext::emit_cf_asm(asm, ctx, inst, local_labels, *cf)?;
            }
            AsmInst::Ext2(ext2) => {
                inline_asm_ext::emit_ext2_asm(asm, ctx, inst, local_labels, *ext2)?;
            }
            AsmInst::MemOp(mop) => {
                inline_asm_ext::emit_memop_asm(asm, ctx, inst, local_labels, *mop)?;
            }
        }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_inline_asm_binary(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: AsmBinOp,
    prefixes: AsmPrefixes,
    size: GprSize,
    dst: AsmOperand,
    src: AsmOperand,
) -> Result<(), CodegenError> {
    let lock = prefixes.lock;
    let hle = prefixes.hle_byte();
    let to_i32 = |v: i64| -> Result<i32, CodegenError> {
        i32::try_from(v).map_err(|_| {
            CodegenError::unsupported(&format!("inline asm immediate {v} out of i32 range"))
        })
    };

    match op {
        AsmBinOp::Mov => match (dst, src) {
            (AsmOperand::Reg { reg: d, .. }, AsmOperand::Reg { reg: s, .. }) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let sg = resolve_asm_reg(ctx, inst, s)?;
                asm.mov_rr(size, dg, sg)?;
            }
            (AsmOperand::Reg { reg: d, .. }, AsmOperand::Imm(v)) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                match size {
                    GprSize::B64 => {
                        if let Ok(imm32) = i32::try_from(v) {
                            asm.mov_ri32(GprSize::B64, dg, imm32);
                        } else {
                            asm.mov_ri64(dg, v as u64);
                        }
                    }
                    GprSize::B32 => {
                        if !(i64::from(i32::MIN)..=i64::from(u32::MAX)).contains(&v) {
                            return Err(CodegenError::unsupported(&format!(
                                "inline asm 32-bit mov immediate {v} out of range"
                            )));
                        }
                        asm.mov_ri32(GprSize::B32, dg, v as i32);
                    }
                    GprSize::B16 => {
                        if !(i64::from(i16::MIN)..=i64::from(u16::MAX)).contains(&v) {
                            return Err(CodegenError::unsupported(&format!(
                                "inline asm 16-bit mov immediate {v} out of range"
                            )));
                        }
                        asm.mov_ri32(GprSize::B16, dg, v as i32);
                    }
                    GprSize::B8 => {
                        if !(i64::from(i8::MIN)..=i64::from(u8::MAX)).contains(&v) {
                            return Err(CodegenError::unsupported(&format!(
                                "inline asm 8-bit mov immediate {v} out of range"
                            )));
                        }
                        asm.mov_ri32(GprSize::B8, dg, v as i32);
                    }
                }
            }
            (
                AsmOperand::Reg { reg: d, .. },
                AsmOperand::MemBaseDisp { base, disp, .. },
            ) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let bg = resolve_asm_reg(ctx, inst, base)?;
                asm.mov_rm(size, dg, Mem::base(bg, disp))?;
            }
            (
                AsmOperand::MemBaseDisp { base, disp, .. },
                AsmOperand::Reg { reg: s, .. },
            ) => {
                let bg = resolve_asm_reg(ctx, inst, base)?;
                let sg = resolve_asm_reg(ctx, inst, s)?;
                asm.mov_mr(size, Mem::base(bg, disp), sg)?;
            }
            (AsmOperand::MemBaseDisp { base, disp, .. }, AsmOperand::Imm(v)) => {
                let bg = resolve_asm_reg(ctx, inst, base)?;
                asm.mov_mi(size, Mem::base(bg, disp), to_i32(v)?)?;
            }
            _ => {
                return Err(CodegenError::unsupported(
                    "inline asm mov operand combination",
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
                (AsmOperand::Reg { reg: d, .. }, AsmOperand::Reg { reg: s, .. }) => {
                    let dg = resolve_asm_reg(ctx, inst, d)?;
                    let sg = resolve_asm_reg(ctx, inst, s)?;
                    asm.alu_rr(eop, size, dg, sg)?;
                }
                (AsmOperand::Reg { reg: d, .. }, AsmOperand::Imm(v)) => {
                    let dg = resolve_asm_reg(ctx, inst, d)?;
                    asm.alu_ri(eop, size, GprRm::Reg(dg), to_i32(v)?)?;
                }
                (
                    AsmOperand::Reg { reg: d, .. },
                    AsmOperand::MemBaseDisp { base, disp, .. },
                ) => {
                    let dg = resolve_asm_reg(ctx, inst, d)?;
                    let bg = resolve_asm_reg(ctx, inst, base)?;
                    asm.alu_rm(eop, size, dg, Mem::base(bg, disp))?;
                }
                (
                    AsmOperand::MemBaseDisp { base, disp, .. },
                    AsmOperand::Reg { reg: s, .. },
                ) => {
                    if op == AsmBinOp::Cmp && !prefixes.is_empty() {
                        return Err(CodegenError::unsupported(
                            "inline asm prefix on `cmp` instruction",
                        ));
                    }
                    let bg = resolve_asm_reg(ctx, inst, base)?;
                    let sg = resolve_asm_reg(ctx, inst, s)?;
                    asm.alu_mr_prefixed(eop, size, Mem::base(bg, disp), sg, lock, hle)?;
                }
                (AsmOperand::MemBaseDisp { base, disp, .. }, AsmOperand::Imm(v)) => {
                    if op == AsmBinOp::Cmp && !prefixes.is_empty() {
                        return Err(CodegenError::unsupported(
                            "inline asm prefix on `cmp` instruction",
                        ));
                    }
                    let bg = resolve_asm_reg(ctx, inst, base)?;
                    asm.alu_ri_prefixed(
                        eop,
                        size,
                        GprRm::Mem(Mem::base(bg, disp)),
                        to_i32(v)?,
                        lock,
                        hle,
                    )?;
                }
                _ => {
                    return Err(CodegenError::unsupported(
                        "inline asm ALU operand combination",
                    ));
                }
            }
        }
        AsmBinOp::Test => match (dst, src) {
            (AsmOperand::Reg { reg: d, .. }, AsmOperand::Reg { reg: s, .. }) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let sg = resolve_asm_reg(ctx, inst, s)?;
                asm.test_rr(size, dg, sg)?;
            }
            (AsmOperand::Reg { reg: d, .. }, AsmOperand::Imm(v)) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                asm.test_ri(size, GprRm::Reg(dg), to_i32(v)?)?;
            }
            (
                AsmOperand::MemBaseDisp { base, disp, .. },
                AsmOperand::Reg { reg: s, .. },
            ) => {
                let bg = resolve_asm_reg(ctx, inst, base)?;
                let sg = resolve_asm_reg(ctx, inst, s)?;
                asm.test_rm(size, GprRm::Mem(Mem::base(bg, disp)), sg)?;
            }
            (
                AsmOperand::Reg { reg: d, .. },
                AsmOperand::MemBaseDisp { base, disp, .. },
            ) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let bg = resolve_asm_reg(ctx, inst, base)?;
                asm.test_rm(size, GprRm::Mem(Mem::base(bg, disp)), dg)?;
            }
            (AsmOperand::MemBaseDisp { base, disp, .. }, AsmOperand::Imm(v)) => {
                let bg = resolve_asm_reg(ctx, inst, base)?;
                asm.test_ri(size, GprRm::Mem(Mem::base(bg, disp)), to_i32(v)?)?;
            }
            _ => {
                return Err(CodegenError::unsupported(
                    "inline asm test operand combination",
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
            match (dst, src) {
                (AsmOperand::Reg { reg: d, .. }, AsmOperand::Imm(v)) => {
                    let dg = resolve_asm_reg(ctx, inst, d)?;
                    let count = u8::try_from(v).map_err(|_| {
                        CodegenError::unsupported(&format!(
                            "inline asm shift immediate {v} out of u8 range"
                        ))
                    })?;
                    asm.shift_imm(sop, size, GprRm::Reg(dg), count)?;
                }
                (AsmOperand::Reg { reg: d, .. }, AsmOperand::Reg { reg: s, .. }) => {
                    let dg = resolve_asm_reg(ctx, inst, d)?;
                    let sg = resolve_asm_reg(ctx, inst, s)?;
                    if sg != Gpr::Rcx {
                        return Err(CodegenError::unsupported(
                            "inline asm variable shift requires cl/rcx count",
                        ));
                    }
                    asm.shift_cl(sop, size, GprRm::Reg(dg))?;
                }
                _ => {
                    return Err(CodegenError::unsupported(
                        "inline asm shift operand combination",
                    ));
                }
            }
        }
        AsmBinOp::Imul => match (dst, src) {
            (AsmOperand::Reg { reg: d, .. }, AsmOperand::Reg { reg: s, .. }) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let sg = resolve_asm_reg(ctx, inst, s)?;
                asm.imul_rr(size, dg, GprRm::Reg(sg))?;
            }
            (AsmOperand::Reg { reg: d, .. }, AsmOperand::Imm(v)) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                asm.imul_rri(size, dg, GprRm::Reg(dg), to_i32(v)?)?;
            }
            (
                AsmOperand::Reg { reg: d, .. },
                AsmOperand::MemBaseDisp { base, disp, .. },
            ) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let bg = resolve_asm_reg(ctx, inst, base)?;
                asm.imul_rr(size, dg, GprRm::Mem(Mem::base(bg, disp)))?;
            }
            _ => {
                return Err(CodegenError::unsupported(
                    "inline asm imul operand combination",
                ));
            }
        },
        AsmBinOp::Bts | AsmBinOp::Btr | AsmBinOp::Btc => {
            let rm = resolve_asm_gpr_rm(ctx, inst, dst)?;
            match src {
                AsmOperand::Reg { reg: s, .. } => {
                    let sg = resolve_asm_reg(ctx, inst, s)?;
                    match op {
                        AsmBinOp::Bts => asm.bts_rr_prefixed(size, rm, sg, lock, hle)?,
                        AsmBinOp::Btr => asm.btr_rr_prefixed(size, rm, sg, lock, hle)?,
                        AsmBinOp::Btc => asm.btc_rr_prefixed(size, rm, sg, lock, hle)?,
                        _ => unreachable!(),
                    }
                }
                AsmOperand::Imm(v) => {
                    let imm = u8::try_from(v).map_err(|_| {
                        CodegenError::unsupported(&format!(
                            "inline asm bit-test immediate {v} out of u8 range"
                        ))
                    })?;
                    match op {
                        AsmBinOp::Bts => asm.bts_ri_prefixed(size, rm, imm, lock, hle)?,
                        AsmBinOp::Btr => asm.btr_ri_prefixed(size, rm, imm, lock, hle)?,
                        AsmBinOp::Btc => asm.btc_ri_prefixed(size, rm, imm, lock, hle)?,
                        _ => unreachable!(),
                    }
                }
                _ => {
                    return Err(CodegenError::unsupported(
                        "inline asm bts/btr/btc operand combination",
                    ));
                }
            }
        }
        AsmBinOp::Xchg => match (dst, src) {
            (AsmOperand::Reg { reg: d, .. }, AsmOperand::Reg { reg: s, .. }) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let sg = resolve_asm_reg(ctx, inst, s)?;
                asm.xchg_rm_prefixed(size, dg, GprRm::Reg(sg), lock, hle)?;
            }
            (
                AsmOperand::MemBaseDisp { base, disp, .. },
                AsmOperand::Reg { reg: s, .. },
            ) => {
                let bg = resolve_asm_reg(ctx, inst, base)?;
                let sg = resolve_asm_reg(ctx, inst, s)?;
                asm.xchg_rm_prefixed(size, sg, GprRm::Mem(Mem::base(bg, disp)), lock, hle)?;
            }
            (
                AsmOperand::Reg { reg: d, .. },
                AsmOperand::MemBaseDisp { base, disp, .. },
            ) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let bg = resolve_asm_reg(ctx, inst, base)?;
                asm.xchg_rm_prefixed(size, dg, GprRm::Mem(Mem::base(bg, disp)), lock, hle)?;
            }
            _ => {
                return Err(CodegenError::unsupported(
                    "inline asm xchg operand combination",
                ));
            }
        },
        AsmBinOp::Xadd | AsmBinOp::Cmpxchg => {
            let AsmOperand::Reg { reg: s, .. } = src else {
                return Err(CodegenError::unsupported(
                    "inline asm xadd/cmpxchg source must be a register",
                ));
            };
            let rm = resolve_asm_gpr_rm(ctx, inst, dst)?;
            let sg = resolve_asm_reg(ctx, inst, s)?;
            if op == AsmBinOp::Xadd {
                asm.xadd_prefixed(size, rm, sg, lock, hle)?;
            } else {
                asm.cmpxchg_prefixed(size, rm, sg, lock, hle)?;
            }
        }
        AsmBinOp::Popcnt | AsmBinOp::Lzcnt | AsmBinOp::Tzcnt | AsmBinOp::Bsf | AsmBinOp::Bsr => {
            let (dg, rm) = match (dst, src) {
                (AsmOperand::Reg { reg: d, .. }, AsmOperand::Reg { reg: s, .. }) => {
                    (resolve_asm_reg(ctx, inst, d)?, GprRm::Reg(resolve_asm_reg(ctx, inst, s)?))
                }
                (
                    AsmOperand::Reg { reg: d, .. },
                    AsmOperand::MemBaseDisp { base, disp, .. },
                ) => (
                    resolve_asm_reg(ctx, inst, d)?,
                    GprRm::Mem(Mem::base(resolve_asm_reg(ctx, inst, base)?, disp)),
                ),
                _ => {
                    return Err(CodegenError::unsupported(
                        "inline asm bit-op operand combination",
                    ));
                }
            };
            match op {
                AsmBinOp::Popcnt => asm.popcnt(size, dg, rm)?,
                AsmBinOp::Lzcnt => asm.lzcnt(size, dg, rm)?,
                AsmBinOp::Tzcnt => asm.tzcnt(size, dg, rm)?,
                AsmBinOp::Bsf => asm.bsf(size, dg, rm)?,
                AsmBinOp::Bsr => asm.bsr(size, dg, rm)?,
                _ => unreachable!(),
            }
        }
        AsmBinOp::Lea => match (dst, src) {
            (
                AsmOperand::Reg { reg: d, .. },
                AsmOperand::MemBaseDisp { base, disp, .. },
            ) => {
                let dg = resolve_asm_reg(ctx, inst, d)?;
                let bg = resolve_asm_reg(ctx, inst, base)?;
                asm.lea(size, dg, Mem::base(bg, disp))?;
            }
            _ => {
                return Err(CodegenError::unsupported(
                    "inline asm lea requires reg, [base + disp]",
                ));
            }
        },
    }
    Ok(())
}

fn emit_inline_asm_vec_binary(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: AsmVecBinOp,
    width: VecWidth,
    dst: AsmOperand,
    src: AsmOperand,
) -> Result<(), CodegenError> {
    match op {
        AsmVecBinOp::Pmovmskb => {
            let (AsmOperand::Reg { reg: dg, .. }, AsmOperand::VecReg { reg: sv, .. }) = (dst, src)
            else {
                return Err(CodegenError::unsupported(
                    "inline asm pmovmskb operand combination",
                ));
            };
            asm.pmovmskb(
                resolve_asm_reg(ctx, inst, dg)?,
                resolve_asm_vec_reg(ctx, inst, sv)?,
            )?;
        }
        AsmVecBinOp::Vpmovmskb => {
            let (AsmOperand::Reg { reg: dg, .. }, AsmOperand::VecReg { reg: sv, .. }) = (dst, src)
            else {
                return Err(CodegenError::unsupported(
                    "inline asm vpmovmskb operand combination",
                ));
            };
            asm.vpmovmskb(
                width,
                resolve_asm_reg(ctx, inst, dg)?,
                resolve_asm_vec_reg(ctx, inst, sv)?,
            )?;
        }
        AsmVecBinOp::Movdqa
        | AsmVecBinOp::Movdqu
        | AsmVecBinOp::Movaps
        | AsmVecBinOp::Movups
        | AsmVecBinOp::Movsd
        | AsmVecBinOp::Movss
        | AsmVecBinOp::Vmovdqa
        | AsmVecBinOp::Vmovdqu
        | AsmVecBinOp::Vmovaps
        | AsmVecBinOp::Vmovups => match (dst, src) {
            (AsmOperand::VecReg { reg: dv, .. }, src_op) => {
                let d = resolve_asm_vec_reg(ctx, inst, dv)?;
                let rm = resolve_asm_vec_rm(ctx, inst, src_op)?;
                match op {
                    AsmVecBinOp::Movdqa => asm.movdqa_rm(d, rm)?,
                    AsmVecBinOp::Movdqu => asm.movdqu_rm(d, rm)?,
                    AsmVecBinOp::Movaps => asm.movaps_rm(d, rm)?,
                    AsmVecBinOp::Movups => asm.movups_rm(d, rm)?,
                    AsmVecBinOp::Movsd => asm.movsd_rm(d, rm)?,
                    AsmVecBinOp::Movss => asm.movss_rm(d, rm)?,
                    AsmVecBinOp::Vmovdqa => asm.vmovdqa_rm(width, d, rm)?,
                    AsmVecBinOp::Vmovdqu => asm.vmovdqu_rm(width, d, rm)?,
                    AsmVecBinOp::Vmovaps => asm.vmovaps_rm(width, d, rm)?,
                    AsmVecBinOp::Vmovups => asm.vmovups_rm(width, d, rm)?,
                    _ => unreachable!(),
                }
            }
            (AsmOperand::MemBaseDisp { base, disp, .. }, AsmOperand::VecReg { reg: sv, .. }) => {
                let mem = Mem::base(resolve_asm_reg(ctx, inst, base)?, disp);
                let s = resolve_asm_vec_reg(ctx, inst, sv)?;
                match op {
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
                    _ => unreachable!(),
                }
            }
            _ => {
                return Err(CodegenError::unsupported(
                    "inline asm vector move operand combination",
                ));
            }
        },
        _ => {
            let AsmOperand::VecReg { reg: dv, .. } = dst else {
                return Err(CodegenError::unsupported(
                    "inline asm SSE vector op requires xmm destination",
                ));
            };
            let d = resolve_asm_vec_reg(ctx, inst, dv)?;
            let rm = resolve_asm_vec_rm(ctx, inst, src)?;
            match op {
                AsmVecBinOp::Pcmpeqb => asm.pcmpeqb(d, rm)?,
                AsmVecBinOp::Pcmpeqw => asm.pcmpeqw(d, rm)?,
                AsmVecBinOp::Pcmpeqd => asm.pcmpeqd(d, rm)?,
                AsmVecBinOp::Pcmpeqq => asm.pcmpeqq(d, rm)?,
                AsmVecBinOp::Pxor => asm.pxor(d, rm)?,
                AsmVecBinOp::Por => asm.por(d, rm)?,
                AsmVecBinOp::Pand => asm.pand(d, rm)?,
                AsmVecBinOp::Pandn => asm.pandn(d, rm)?,
                AsmVecBinOp::Paddb => asm.paddb(d, rm)?,
                AsmVecBinOp::Paddw => asm.paddw(d, rm)?,
                AsmVecBinOp::Paddd => asm.paddd(d, rm)?,
                AsmVecBinOp::Paddq => asm.paddq(d, rm)?,
                AsmVecBinOp::Psubb => asm.psubb(d, rm)?,
                AsmVecBinOp::Psubw => asm.psubw(d, rm)?,
                AsmVecBinOp::Psubd => asm.psubd(d, rm)?,
                AsmVecBinOp::Psubq => asm.psubq(d, rm)?,
                AsmVecBinOp::Pmulhuw => asm.pmulhuw(d, rm)?,
                AsmVecBinOp::Pmulhw => asm.pmulhw(d, rm)?,
                AsmVecBinOp::Pmaddwd => asm.pmaddwd(d, rm)?,
                AsmVecBinOp::Pmaddubsw => asm.pmaddubsw(d, rm)?,
                AsmVecBinOp::Psadbw => asm.psadbw(d, rm)?,
                AsmVecBinOp::Packsswb => asm.packsswb(d, rm)?,
                AsmVecBinOp::Packuswb => asm.packuswb(d, rm)?,
                AsmVecBinOp::Packssdw => asm.packssdw(d, rm)?,
                AsmVecBinOp::Packusdw => asm.packusdw(d, rm)?,
                AsmVecBinOp::Pshufb => asm.pshufb(d, rm)?,
                AsmVecBinOp::Sha1nexte => asm.sha1nexte(d, rm)?,
                AsmVecBinOp::Sha1msg1 => asm.sha1msg1(d, rm)?,
                AsmVecBinOp::Sha1msg2 => asm.sha1msg2(d, rm)?,
                AsmVecBinOp::Sha256msg1 => asm.sha256msg1(d, rm)?,
                AsmVecBinOp::Sha256msg2 => asm.sha256msg2(d, rm)?,
                AsmVecBinOp::Sha256rnds2 => asm.sha256rnds2(d, rm)?,
                AsmVecBinOp::Addss => asm.addss(d, rm)?,
                AsmVecBinOp::Addsd => asm.addsd(d, rm)?,
                AsmVecBinOp::Subss => asm.subss(d, rm)?,
                AsmVecBinOp::Subsd => asm.subsd(d, rm)?,
                AsmVecBinOp::Mulss => asm.mulss(d, rm)?,
                AsmVecBinOp::Mulsd => asm.mulsd(d, rm)?,
                AsmVecBinOp::Divss => asm.divss(d, rm)?,
                AsmVecBinOp::Divsd => asm.divsd(d, rm)?,
                AsmVecBinOp::Sqrtss => asm.sqrtss(d, rm)?,
                AsmVecBinOp::Sqrtsd => asm.sqrtsd(d, rm)?,
                AsmVecBinOp::Minss => asm.minss(d, rm)?,
                AsmVecBinOp::Minsd => asm.minsd(d, rm)?,
                AsmVecBinOp::Maxss => asm.maxss(d, rm)?,
                AsmVecBinOp::Maxsd => asm.maxsd(d, rm)?,
                AsmVecBinOp::Ucomiss => asm.ucomiss(d, rm)?,
                AsmVecBinOp::Ucomisd => asm.ucomisd(d, rm)?,
                AsmVecBinOp::Minps => asm.minps(d, rm)?,
                AsmVecBinOp::Maxps => asm.maxps(d, rm)?,
                AsmVecBinOp::Cvtps2dq => asm.cvtps2dq(d, rm)?,
                AsmVecBinOp::Phminposuw => asm.phminposuw(d, rm)?,
                AsmVecBinOp::Pmulhrsw => asm.pmulhrsw(d, rm)?,
                AsmVecBinOp::Vcvtps2dq => asm.vcvtps2dq(width, d, rm)?,
                _ => unreachable!(),
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_inline_asm_vec_ternary(
    asm: &mut Assembler,
    ctx: &EmitCtx<'_>,
    inst: Inst,
    op: AsmVecTernOp,
    width: VecWidth,
    dst: AsmVecRegRef,
    src1: AsmVecRegRef,
    src2: AsmOperand,
) -> Result<(), CodegenError> {
    let d = resolve_asm_vec_reg(ctx, inst, dst)?;
    let s1 = resolve_asm_vec_reg(ctx, inst, src1)?;
    let s2 = resolve_asm_vec_rm(ctx, inst, src2)?;
    match op {
        AsmVecTernOp::Vpcmpeqb => asm.vpcmpeqb(width, d, s1, s2)?,
        AsmVecTernOp::Vpcmpeqw => asm.vpcmpeqw(width, d, s1, s2)?,
        AsmVecTernOp::Vpcmpeqd => asm.vpcmpeqd(width, d, s1, s2)?,
        AsmVecTernOp::Vpcmpeqq => asm.vpcmpeqq(width, d, s1, s2)?,
        AsmVecTernOp::Vpxor => asm.vpxor(width, d, s1, s2)?,
        AsmVecTernOp::Vpor => asm.vpor(width, d, s1, s2)?,
        AsmVecTernOp::Vpand => asm.vpand(width, d, s1, s2)?,
        AsmVecTernOp::Vpandn => asm.vpandn(width, d, s1, s2)?,
        AsmVecTernOp::Vpaddb => asm.vpaddb(width, d, s1, s2)?,
        AsmVecTernOp::Vpaddw => asm.vpaddw(width, d, s1, s2)?,
        AsmVecTernOp::Vpaddd => asm.vpaddd(width, d, s1, s2)?,
        AsmVecTernOp::Vpaddq => asm.vpaddq(width, d, s1, s2)?,
        AsmVecTernOp::Vpsubb => asm.vpsubb(width, d, s1, s2)?,
        AsmVecTernOp::Vpsubw => asm.vpsubw(width, d, s1, s2)?,
        AsmVecTernOp::Vpsubd => asm.vpsubd(width, d, s1, s2)?,
        AsmVecTernOp::Vpsubq => asm.vpsubq(width, d, s1, s2)?,
        AsmVecTernOp::Vpmulh { unsigned: true } => asm.vpmulhuw(width, d, s1, s2)?,
        AsmVecTernOp::Vpmulh { unsigned: false } => asm.vpmulhw(width, d, s1, s2)?,
        AsmVecTernOp::Vpmadd { ub_sw: false } => asm.vpmaddwd(width, d, s1, s2)?,
        AsmVecTernOp::Vpmadd { ub_sw: true } => asm.vpmaddubsw(width, d, s1, s2)?,
        AsmVecTernOp::Vpsadbw => asm.vpsadbw(width, d, s1, s2)?,
        AsmVecTernOp::Vpack { signed: true, to_byte: true } => asm.vpacksswb(width, d, s1, s2)?,
        AsmVecTernOp::Vpack { signed: false, to_byte: true } => asm.vpackuswb(width, d, s1, s2)?,
        AsmVecTernOp::Vpack { signed: true, to_byte: false } => asm.vpackssdw(width, d, s1, s2)?,
        AsmVecTernOp::Vpack { signed: false, to_byte: false } => asm.vpackusdw(width, d, s1, s2)?,
        AsmVecTernOp::Vperm { float: false } => asm.vpermd(d, s1, s2)?,
        AsmVecTernOp::Vperm { float: true } => asm.vpermps(d, s1, s2)?,
        AsmVecTernOp::Vminps => asm.vminps(width, d, s1, s2)?,
        AsmVecTernOp::Vmaxps => asm.vmaxps(width, d, s1, s2)?,
        AsmVecTernOp::Vpmulhrsw => asm.vpmulhrsw(width, d, s1, s2)?,
        AsmVecTernOp::Vpermi2 { word: false } => {
            asm.evex_vpermi2b(crate::enc::EvexConfig::new(width), d, s1, s2)?;
        }
        AsmVecTernOp::Vpermi2 { word: true } => {
            asm.evex_vpermi2w(crate::enc::EvexConfig::new(width), d, s1, s2)?;
        }
        AsmVecTernOp::Vpshufb => asm.vpshufb(width, d, s1, s2)?,
        AsmVecTernOp::Fma3 { opcode, double, scalar } => {
            let eff_w = if scalar { VecWidth::V128 } else { width };
            asm.vex_fma3(eff_w, opcode, double, d, s1, s2)?;
        }
    }
    Ok(())
}
