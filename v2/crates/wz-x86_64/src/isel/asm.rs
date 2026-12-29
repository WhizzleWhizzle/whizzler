//! Clean-room x86-64 inline assembly (`Opcode::InlineAsm`) lowering and Intel/AT&T parser.
//! Zero `unsafe` code; fails closed with [`CodegenError::unsupported`] on unsupported forms.

use wz_ir::{AsmData, AsmOperandKind, GlobalRef, Inst, TypeId};
use wz_regalloc::{Constraint, Operand, PReg, PRegSet, RegClass, VReg};
use crate::CodegenError;
use crate::enc::regs::{Gpr, GprSize, KReg, SymRef, VecReg, VecWidth};
use crate::regs::{SCRATCH_VEC_IDX, preg_gpr, preg_k, preg_xmm, preg_ymm, preg_zmm, vec_reg_of};
use crate::vcode::{
    AsmBinOp, AsmInst, AsmOperand, AsmPrefixes, AsmRegRef, AsmUnOp, AsmVecBinImmOp, AsmVecBinOp,
    AsmVecRegRef, AsmVecTernImmOp, AsmVecTernOp, AsmZeroOp, InlineAsmData, MKind, def_any, use_any,
};
#[path = "asm_late.rs"]
pub(super) mod asm_late;
#[path = "asm_x86_cf.rs"]
mod asm_x86_cf;
#[path = "asm_x86_ext2.rs"]
mod asm_x86_ext2;
use super::{LowerCtx, ValRep};
#[path = "asm_br.rs"]
pub(crate) mod asm_br;

#[derive(Copy, Clone, Debug)]
enum ParsedConstraint {
    AnyReg(RegClass),
    RegAbcd,
    KReg { allow_k0: bool },
    FixedKReg(KReg),
    FixedGpr(Gpr, GprSize),
    FixedVec(PReg, RegClass),
}

#[derive(Copy, Clone, Debug)]
pub(super) enum ArgSlot {
    Gpr { op_idx: u16, default_size: GprSize },
    Vec { op_idx: u16, default_width: VecWidth },
    FixedKReg(KReg),
    Const(i128),
    Sym(SymRef),
}

const fn reg_class_vec_width(class: RegClass) -> VecWidth {
    match class {
        RegClass::Vec256 => VecWidth::V256,
        RegClass::Vec512 => VecWidth::V512,
        _ => VecWidth::V128,
    }
}

/// Lowers `Opcode::InlineAsm` into [`MKind::InlineAsm`] with full `wz-regalloc`
/// constraints, early-clobbers, tied in/out operands, and clobber sets.
pub(super) fn lower_inline_asm(ctx: &mut LowerCtx<'_>, inst: Inst) -> Result<(), CodegenError> {
    let asm: AsmData = ctx
        .func
        .aux_asm
        .get(inst.aux as usize)
        .cloned()
        .ok_or_else(|| CodegenError::new("wz-x86_64: invalid InlineAsm index".to_owned()))?;

    // Disables SysV64 red-zone when inline asm may touch the stack (`!options.nostack`).
    if !asm.options.nostack {
        ctx.has_inline_asm = true;
    }
    if !asm.options.preserves_flags {
        ctx.flush_carry_before_clobber();
    }

    // Collect output SSA VRegs corresponding to output-producing `AsmOperandKind`s.
    let is_token_multi_out = inst.result.is_valid() && ctx.result_ty(inst) == TypeId::TOKEN;
    let result_vregs: Vec<VReg> = if inst.result.is_valid() && !is_token_multi_out {
        match ctx.val_reps[inst.result.index()] {
            ValRep::None => Vec::new(),
            ValRep::Single(v) => vec![v],
            ValRep::Pair(a, b) => vec![a, b],
            ValRep::Triple(..) => {
                return Err(CodegenError::unsupported(
                    "inline asm with triple-register result",
                ));
            }
        }
    } else {
        Vec::new()
    };
    let mut token_out_vregs: Vec<(VReg, TypeId)> = Vec::new();

    let parsed_clobs = asm_late::parse_x86_clobbers(&asm.clobbers, ctx, "inline asm")?;
    let mut clobber_set = parsed_clobs.clobber_set;
    let explicit_clobber_gprs = parsed_clobs.explicit_clobber_gprs;
    let early_clobber_gprs = parsed_clobs.early_clobber_gprs;

    let mut explicit_fixed_gprs = PRegSet::empty();
    let mut explicit_fixed_vec_banks: u32 = 0;
    let mut used_kregs: u8 = parsed_clobs.explicit_clobber_kregs | asm_late::template_literal_kregs(&asm.template);
    for op in &asm.operands {
        let cstr = match op {
            AsmOperandKind::In { constraint, .. }
            | AsmOperandKind::Out { constraint, .. }
            | AsmOperandKind::LateOut { constraint, .. }
            | AsmOperandKind::InOut { constraint, .. }
            | AsmOperandKind::InLateOut { constraint, .. } => Some(constraint.as_str()),
            AsmOperandKind::Const(_) | AsmOperandKind::Sym(_) | AsmOperandKind::Label(_) => None,
        };
        if let Some(c) = cstr {
            match parse_constraint(c, ctx) {
                Ok(ParsedConstraint::FixedGpr(g, _)) => { explicit_fixed_gprs.insert(preg_gpr(g)); }
                Ok(ParsedConstraint::FixedVec(p, _)) => {
                    if let Some((vr, _)) = vec_reg_of(p) && vr.enc() < 32 { explicit_fixed_vec_banks |= 1u32 << vr.enc(); }
                }
                Ok(ParsedConstraint::FixedKReg(k)) => { used_kregs |= 1u8 << k.enc(); }
                _ => {}
            }
        }
    }
    let mut abcd_used = explicit_fixed_gprs;
    let implicit_abcd_avoid = asm_late::template_implicit_abcd_avoid(&asm.template);
    let pick_abcd = |used: &mut PRegSet, exclude: PRegSet| -> Result<Gpr, CodegenError> {
        for g in [Gpr::Rax, Gpr::Rcx, Gpr::Rdx, Gpr::Rbx] {
            let p = preg_gpr(g);
            if !used.contains(p) && !exclude.contains(p) && !implicit_abcd_avoid.contains(p) {
                used.insert(p);
                return Ok(g);
            }
        }
        Err(CodegenError::unsupported("inline asm exhausted available `reg_abcd` registers"))
    };
    let pick_kreg = |used: &mut u8, allow_k0: bool| -> Result<KReg, CodegenError> {
        let start = if allow_k0 { 0u8 } else { 1u8 };
        for n in start..7u8 {
            if (*used & (1u8 << n)) == 0 {
                *used |= 1u8 << n;
                return Ok(KReg::from_enc(n).unwrap());
            }
        }
        Err(CodegenError::unsupported("inline asm exhausted available `kreg` registers"))
    };
    let kmov_width_for = |ty: TypeId| match ty {
        TypeId::I1 | TypeId::I8 | TypeId::I16 => super::asm_x86_ext::asm_x86_avx512::KMovWidth::W,
        TypeId::I32 => super::asm_x86_ext::asm_x86_avx512::KMovWidth::D,
        _ => super::asm_x86_ext::asm_x86_avx512::KMovWidth::Q,
    };
    let mut pre_insts: Vec<AsmInst> = Vec::new();
    let mut post_insts: Vec<AsmInst> = Vec::new();
    let mut m_ops: Vec<Operand> = Vec::new();
    let mut arg_slots: Vec<ArgSlot> = Vec::with_capacity(asm.operands.len());
    let mut out_cursor = 0usize;
    let mut take_out_vreg = |class: RegClass, ty: TypeId, ctx: &mut LowerCtx<'_>| -> VReg {
        if ty == TypeId::VOID { return ctx.vcode.new_vreg(class); }
        let idx = out_cursor;
        out_cursor += 1;
        result_vregs.get(idx).copied().unwrap_or_else(|| ctx.vcode.new_vreg(class))
    };

    for op in &asm.operands {
        match op {
            AsmOperandKind::In { constraint, value } => {
                let parsed = parse_constraint(constraint, ctx)?;
                let in_v = ctx.val_reg(*value)?;
                let ty = ctx.val_ty(*value);
                let (c, slot) = match parsed {
                    ParsedConstraint::AnyReg(RegClass::Gpr64) => {
                        let idx = m_ops.len() as u16;
                        (
                            Constraint::AnyReg,
                            ArgSlot::Gpr {
                                op_idx: idx,
                                default_size: type_default_gpr_size(ty),
                            },
                        )
                    }
                    ParsedConstraint::RegAbcd => {
                        let g = pick_abcd(&mut abcd_used, early_clobber_gprs)?;
                        let idx = m_ops.len() as u16;
                        (Constraint::Fixed(preg_gpr(g)), ArgSlot::Gpr { op_idx: idx, default_size: type_default_gpr_size(ty) })
                    }
                    ParsedConstraint::KReg { allow_k0 } => {
                        let k = pick_kreg(&mut used_kregs, allow_k0)?;
                        let idx = m_ops.len() as u16;
                        if k.enc() != 0 { clobber_set.insert(preg_k(k)); }
                        pre_insts.push(AsmInst::Ext(super::asm_x86_ext::ExtAsmInst::Avx512(super::asm_x86_ext::asm_x86_avx512::Avx512AsmInst::KMov { width: kmov_width_for(ty), dst_k: Some(k.enc()), src_k: None, gpr: Some(AsmRegRef::Op(idx)) })));
                        (Constraint::AnyReg, ArgSlot::FixedKReg(k))
                    }
                    ParsedConstraint::FixedKReg(k) => {
                        let idx = m_ops.len() as u16;
                        if k.enc() != 0 { clobber_set.insert(preg_k(k)); }
                        pre_insts.push(AsmInst::Ext(super::asm_x86_ext::ExtAsmInst::Avx512(super::asm_x86_ext::asm_x86_avx512::Avx512AsmInst::KMov { width: kmov_width_for(ty), dst_k: Some(k.enc()), src_k: None, gpr: Some(AsmRegRef::Op(idx)) })));
                        (Constraint::AnyReg, ArgSlot::FixedKReg(k))
                    }
                    ParsedConstraint::FixedGpr(g, sz) => {
                        let idx = m_ops.len() as u16;
                        (
                            Constraint::Fixed(preg_gpr(g)),
                            ArgSlot::Gpr {
                                op_idx: idx,
                                default_size: sz,
                            },
                        )
                    }
                    ParsedConstraint::AnyReg(cls) => {
                        let idx = m_ops.len() as u16;
                        (
                            Constraint::AnyReg,
                            ArgSlot::Vec {
                                op_idx: idx,
                                default_width: reg_class_vec_width(cls),
                            },
                        )
                    }
                    ParsedConstraint::FixedVec(p, cls) => {
                        let idx = m_ops.len() as u16;
                        (
                            Constraint::Fixed(p),
                            ArgSlot::Vec {
                                op_idx: idx,
                                default_width: reg_class_vec_width(cls),
                            },
                        )
                    }
                };
                m_ops.push(Operand::Use(in_v, c));
                arg_slots.push(slot);
            }
            AsmOperandKind::Out { constraint, ty } | AsmOperandKind::LateOut { constraint, ty } => {
                let is_late = matches!(op, AsmOperandKind::LateOut { .. });
                let parsed = parse_constraint(constraint, ctx)?;
                let (class, c, default_size, fixed_k) = match parsed {
                    ParsedConstraint::AnyReg(cls) => (cls, Constraint::AnyReg, type_default_gpr_size(*ty), None),
                    ParsedConstraint::RegAbcd => {
                        let g = pick_abcd(&mut abcd_used, explicit_clobber_gprs)?;
                        (RegClass::Gpr64, Constraint::Fixed(preg_gpr(g)), type_default_gpr_size(*ty), None)
                    }
                    ParsedConstraint::KReg { allow_k0 } => {
                        let k = pick_kreg(&mut used_kregs, allow_k0)?;
                        if k.enc() != 0 { clobber_set.insert(preg_k(k)); }
                        (RegClass::Gpr64, Constraint::AnyReg, GprSize::B64, Some(k))
                    }
                    ParsedConstraint::FixedKReg(k) => {
                        if k.enc() != 0 { clobber_set.insert(preg_k(k)); }
                        (RegClass::Gpr64, Constraint::AnyReg, GprSize::B64, Some(k))
                    }
                    ParsedConstraint::FixedGpr(g, sz) => (RegClass::Gpr64, Constraint::Fixed(preg_gpr(g)), sz, None),
                    ParsedConstraint::FixedVec(p, cls) => (cls, Constraint::Fixed(p), GprSize::B64, None),
                };
                let out_v = take_out_vreg(class, *ty, ctx);
                if is_token_multi_out && *ty != TypeId::VOID { token_out_vregs.push((out_v, *ty)); }
                let idx = m_ops.len() as u16;
                if is_late { m_ops.push(Operand::Def(out_v, c)); } else { m_ops.push(Operand::EarlyClobber(out_v, c)); }
                if let Some(k) = fixed_k {
                    post_insts.push(AsmInst::Ext(super::asm_x86_ext::ExtAsmInst::Avx512(super::asm_x86_ext::asm_x86_avx512::Avx512AsmInst::KMov { width: kmov_width_for(*ty), dst_k: None, src_k: Some(k.enc()), gpr: Some(AsmRegRef::Op(idx)) })));
                    arg_slots.push(ArgSlot::FixedKReg(k));
                } else if class == RegClass::Gpr64 {
                    arg_slots.push(ArgSlot::Gpr { op_idx: idx, default_size });
                } else {
                    arg_slots.push(ArgSlot::Vec { op_idx: idx, default_width: reg_class_vec_width(class) });
                }
            }
            AsmOperandKind::InOut {
                constraint,
                in_value,
                out_ty,
            }
            | AsmOperandKind::InLateOut {
                constraint,
                in_value,
                out_ty,
            } => {
                let is_in_late_out = matches!(op, AsmOperandKind::InLateOut { .. });
                let parsed = parse_constraint(constraint, ctx)?;
                let in_v = ctx.val_reg(*in_value)?;
                let slot_ty = if *out_ty == TypeId::VOID { ctx.val_ty(*in_value) } else { *out_ty };
                let (class, use_c, default_size, fixed_k) = match parsed {
                    ParsedConstraint::AnyReg(cls) => (cls, Constraint::AnyReg, type_default_gpr_size(slot_ty), None),
                    ParsedConstraint::RegAbcd => {
                        let g = pick_abcd(&mut abcd_used, explicit_clobber_gprs)?;
                        (RegClass::Gpr64, Constraint::Fixed(preg_gpr(g)), type_default_gpr_size(slot_ty), None)
                    }
                    ParsedConstraint::KReg { allow_k0 } => {
                        let k = pick_kreg(&mut used_kregs, allow_k0)?;
                        if k.enc() != 0 { clobber_set.insert(preg_k(k)); }
                        (RegClass::Gpr64, Constraint::AnyReg, GprSize::B64, Some(k))
                    }
                    ParsedConstraint::FixedKReg(k) => {
                        if k.enc() != 0 { clobber_set.insert(preg_k(k)); }
                        (RegClass::Gpr64, Constraint::AnyReg, GprSize::B64, Some(k))
                    }
                    ParsedConstraint::FixedGpr(g, sz) => (RegClass::Gpr64, Constraint::Fixed(preg_gpr(g)), sz, None),
                    ParsedConstraint::FixedVec(p, cls) => (cls, Constraint::Fixed(p), GprSize::B64, None),
                };
                let effective_in_v = if is_in_late_out { in_v } else {
                    let copy_v = ctx.vcode.new_vreg(class);
                    ctx.vcode.push_inst(MKind::Copy, &[use_any(in_v), def_any(copy_v)]);
                    copy_v
                };
                let out_v = take_out_vreg(class, *out_ty, ctx);
                if is_token_multi_out && *out_ty != TypeId::VOID { token_out_vregs.push((out_v, *out_ty)); }
                let use_idx = m_ops.len();
                m_ops.push(Operand::Use(effective_in_v, use_c));
                let def_c = match use_c { Constraint::Fixed(p) => Constraint::Fixed(p), _ => Constraint::Tied(use_idx) };
                m_ops.push(Operand::Def(out_v, def_c));
                if let Some(k) = fixed_k {
                    let kw = kmov_width_for(slot_ty);
                    pre_insts.push(AsmInst::Ext(super::asm_x86_ext::ExtAsmInst::Avx512(super::asm_x86_ext::asm_x86_avx512::Avx512AsmInst::KMov { width: kw, dst_k: Some(k.enc()), src_k: None, gpr: Some(AsmRegRef::Op(use_idx as u16)) })));
                    post_insts.push(AsmInst::Ext(super::asm_x86_ext::ExtAsmInst::Avx512(super::asm_x86_ext::asm_x86_avx512::Avx512AsmInst::KMov { width: kw, dst_k: None, src_k: Some(k.enc()), gpr: Some(AsmRegRef::Op(use_idx as u16)) })));
                    arg_slots.push(ArgSlot::FixedKReg(k));
                } else if class == RegClass::Gpr64 {
                    arg_slots.push(ArgSlot::Gpr { op_idx: use_idx as u16, default_size });
                } else {
                    arg_slots.push(ArgSlot::Vec { op_idx: use_idx as u16, default_width: reg_class_vec_width(class) });
                }
            }
            AsmOperandKind::Const(val) => arg_slots.push(ArgSlot::Const(*val)),
            AsmOperandKind::Sym(gref) => {
                let sym = match *gref {
                    GlobalRef::Func(fid) => ctx.mi.func_sym(fid)?,
                    GlobalRef::Data(did) => ctx.mi.data_sym(did)?.0,
                };
                arg_slots.push(ArgSlot::Sym(sym));
            }
            AsmOperandKind::Label(_) => {
                return Err(CodegenError::unsupported(
                    "inline asm label operand (asm_goto)",
                ));
            }
        }
    }

    let allow_evex = ctx.features.supports_avx512();
    let mut insts = parse_template_evex(&asm.template, asm.options.att_syntax, &arg_slots, &m_ops, allow_evex, allow_evex && ctx.features.avx512vl, Some(ctx.mi))?;
    asm_late::validate_x86_zmm_operands(&insts, &arg_slots, &m_ops)?;
    if !pre_insts.is_empty() || !post_insts.is_empty() {
        pre_insts.extend(insts);
        pre_insts.extend(post_insts);
        insts = pre_insts;
    }
    if asm_x86_cf::insts_contain_call(&insts) {
        ctx.has_calls = true;
    }

    // Reserve literal physical GPRs/vector banks/opmasks referenced in the template.
    let mut reserved_literal_gprs = PRegSet::empty();
    let mut reserved_literal_vec_banks: u32 = 0;
    let mut template_uses_wide_avx = false;
    for ai in &insts {
        collect_literal_fixed_regs(
            ai,
            &mut reserved_literal_gprs,
            &mut reserved_literal_vec_banks,
            &mut template_uses_wide_avx,
        );
    }
    if template_uses_wide_avx {
        ctx.vcode.uses_wide_avx = true;
    }
    // `vzeroupper` clobbers upper YMM/ZMM halves; `vzeroall` also zeros XMM0..15.
    let has_vzeroall = insts.iter().any(|ai| matches!(ai, AsmInst::Ext(e) if super::asm_x86_ext::is_vzeroall(e)));
    if ctx.features.supports_avx() && (has_vzeroall || insts.iter().any(|ai| matches!(ai, AsmInst::Zero(AsmZeroOp::Vzeroupper)))) {
        for n in 0..16u8 {
            if n == SCRATCH_VEC_IDX { continue; }
            if has_vzeroall { clobber_set.insert(preg_xmm(n)); }
            clobber_set.insert(preg_ymm(n));
            if ctx.features.supports_avx512() { clobber_set.insert(preg_zmm(n)); }
        }
    }
    asm_late::append_x86_early_clobber_guards(
        ctx, &mut m_ops, allow_evex,
        reserved_literal_gprs.union(early_clobber_gprs),
        reserved_literal_vec_banks | parsed_clobs.early_clobber_vec_banks,
        explicit_fixed_gprs, explicit_fixed_vec_banks,
    );

    if ctx.features.supports_avx512() {
        for k in KReg::ALL.into_iter().skip(1) {
            if reserved_literal_gprs.contains(preg_k(k)) { clobber_set.insert(preg_k(k)); }
        }
    }
    if !clobber_set.is_empty() {
        m_ops.push(Operand::CallClobberSet(clobber_set));
    }

    ctx.vcode.push_inst(
        MKind::InlineAsm(Box::new(InlineAsmData {
            insts,
            noreturn: asm.options.noreturn,
        })),
        &m_ops,
    );

    if is_token_multi_out {
        ctx.multi_results.insert(inst.result, token_out_vregs);
    }

    Ok(())
}

fn record_literal_gpr(r: AsmRegRef, out_gprs: &mut PRegSet) {
    if let AsmRegRef::Fixed(g) = r {
        out_gprs.insert(preg_gpr(g));
    }
}

fn record_literal_vec(r: AsmVecRegRef, out_vec_banks: &mut u32) {
    if let AsmVecRegRef::Fixed(v) = r
        && v.enc() < 32
    {
        *out_vec_banks |= 1u32 << v.enc();
    }
}

fn record_literal_operand(
    op: &AsmOperand,
    out_gprs: &mut PRegSet,
    out_vec_banks: &mut u32,
    uses_wide_avx: &mut bool,
) {
    match *op {
        AsmOperand::Reg { reg, .. } => record_literal_gpr(reg, out_gprs),
        AsmOperand::VecReg { reg, width } => {
            record_literal_vec(reg, out_vec_banks);
            if matches!(width, VecWidth::V256 | VecWidth::V512) {
                *uses_wide_avx = true;
            }
        }
        AsmOperand::MemBaseDisp { base, .. } => record_literal_gpr(base, out_gprs),
        AsmOperand::Imm(_) => {}
    }
}

fn collect_literal_fixed_regs(
    ai: &AsmInst,
    out_gprs: &mut PRegSet,
    out_vec_banks: &mut u32,
    uses_wide_avx: &mut bool,
) {
    match ai {
        AsmInst::Zero(_) | AsmInst::Int(_) | AsmInst::PushImm(_) => {}
        AsmInst::Unary { op, dst, size, .. } => {
            record_literal_operand(dst, out_gprs, out_vec_banks, uses_wide_avx);
            if matches!(
                op,
                AsmUnOp::Div | AsmUnOp::Idiv | AsmUnOp::Mul | AsmUnOp::Imul
            ) {
                out_gprs.insert(preg_gpr(Gpr::Rax));
                if *size != GprSize::B8 {
                    out_gprs.insert(preg_gpr(Gpr::Rdx));
                }
            }
        }
        AsmInst::Binary { op, dst, src, .. } => {
            record_literal_operand(dst, out_gprs, out_vec_banks, uses_wide_avx);
            record_literal_operand(src, out_gprs, out_vec_banks, uses_wide_avx);
            if *op == AsmBinOp::Cmpxchg {
                // `cmpxchg` implicitly compares against and writes `al`/`ax`/`eax`/`rax`.
                out_gprs.insert(preg_gpr(Gpr::Rax));
            }
        }
        AsmInst::Imul3 { dst, src, .. } => {
            record_literal_gpr(*dst, out_gprs);
            record_literal_gpr(*src, out_gprs);
        }
        AsmInst::VecBinary {
            op,
            width,
            dst,
            src,
        } => {
            if matches!(width, VecWidth::V256 | VecWidth::V512) {
                *uses_wide_avx = true;
            }
            if *op == AsmVecBinOp::Sha256rnds2 {
                // `sha256rnds2` implicitly reads `xmm0`.
                *out_vec_banks |= 1u32 << 0;
            }
            record_literal_operand(dst, out_gprs, out_vec_banks, uses_wide_avx);
            record_literal_operand(src, out_gprs, out_vec_banks, uses_wide_avx);
        }
        AsmInst::VecTernary {
            width,
            dst,
            src1,
            src2,
            ..
        }
        | AsmInst::VecTernaryImm {
            width,
            dst,
            src1,
            src2,
            ..
        } => {
            if matches!(width, VecWidth::V256 | VecWidth::V512) {
                *uses_wide_avx = true;
            }
            record_literal_vec(*dst, out_vec_banks);
            record_literal_vec(*src1, out_vec_banks);
            record_literal_operand(src2, out_gprs, out_vec_banks, uses_wide_avx);
        }
        AsmInst::VecBinaryImm {
            width, dst, src, ..
        } => {
            if matches!(width, VecWidth::V256 | VecWidth::V512) {
                *uses_wide_avx = true;
            }
            record_literal_vec(*dst, out_vec_banks);
            record_literal_operand(src, out_gprs, out_vec_banks, uses_wide_avx);
        }
        AsmInst::VecQuaternary {
            width,
            dst,
            src1,
            src2,
            src3,
            ..
        } => {
            if matches!(width, VecWidth::V256 | VecWidth::V512) {
                *uses_wide_avx = true;
            }
            record_literal_vec(*dst, out_vec_banks);
            record_literal_vec(*src1, out_vec_banks);
            record_literal_vec(*src2, out_vec_banks);
            record_literal_vec(*src3, out_vec_banks);
        }
        AsmInst::Ext(e) => super::asm_x86_ext::collect_ext_literal_fixed_regs(e, out_gprs, out_vec_banks, uses_wide_avx),
        AsmInst::Cf(c) => asm_x86_cf::collect_cf_literal_fixed_regs(c, out_gprs),
        AsmInst::Ext2(e) => asm_x86_ext2::collect_ext2_literal_fixed_regs(e, out_gprs, out_vec_banks, uses_wide_avx),
        AsmInst::MemOp(m) => asm_x86_cf::collect_memop_literal_fixed_regs(m, out_gprs, out_vec_banks, uses_wide_avx),
    }
}

fn type_default_gpr_size(ty: TypeId) -> GprSize {
    match ty {
        TypeId::I1 | TypeId::I8 => GprSize::B8,
        TypeId::I16 => GprSize::B16,
        TypeId::I32 => GprSize::B32,
        _ => GprSize::B64,
    }
}

fn normalize_constraint_str(raw: &str) -> String {
    let mut s = raw
        .trim()
        .trim_matches(|c| c == '{' || c == '}')
        .trim()
        .to_ascii_lowercase();
    if let Some(inner) = s.strip_prefix("x86(").and_then(|r| r.strip_suffix(')')) {
        s = inner.trim().to_owned();
    }
    s.trim_start_matches('%')
        .trim_matches(|c| c == '{' || c == '}')
        .trim()
        .to_owned()
}

fn parse_constraint(raw: &str, ctx: &LowerCtx<'_>) -> Result<ParsedConstraint, CodegenError> {
    let norm = normalize_constraint_str(raw);
    match norm.as_str() {
        "reg" | "r" | "reg_byte" | "q" => Ok(ParsedConstraint::AnyReg(RegClass::Gpr64)),
        "reg_abcd" => Ok(ParsedConstraint::RegAbcd),
        "xmm_reg" | "xmm" => Ok(ParsedConstraint::AnyReg(RegClass::Vec128)),
        "ymm_reg" | "ymm" => {
            if ctx.features.supports_avx() {
                Ok(ParsedConstraint::AnyReg(RegClass::Vec256))
            } else {
                Err(CodegenError::unsupported(
                    "inline asm `ymm_reg` constraint without AVX",
                ))
            }
        }
        "zmm_reg" | "zmm" => {
            if ctx.features.supports_avx512() {
                Ok(ParsedConstraint::AnyReg(RegClass::Vec512))
            } else {
                Err(CodegenError::unsupported("inline asm `zmm_reg` constraint without AVX-512F"))
            }
        }
        "kreg" | "kreg0" => {
            if ctx.features.supports_avx512() {
                Ok(ParsedConstraint::KReg { allow_k0: norm == "kreg0" })
            } else {
                Err(CodegenError::unsupported("inline asm `kreg` constraint without AVX-512F"))
            }
        }
        other => {
            if let Some((g, sz)) = parse_gpr_name(other) {
                Ok(ParsedConstraint::FixedGpr(g, sz))
            } else if let Some(k) = asm_late::parse_kreg_name(other) {
                if ctx.features.supports_avx512() {
                    Ok(ParsedConstraint::FixedKReg(k))
                } else {
                    Err(CodegenError::unsupported(&format!("inline asm `{raw}` without AVX-512F")))
                }
            } else if let Some((p, cls)) = parse_vec_name(other, ctx)? {
                if matches!(cls, RegClass::Vec128 | RegClass::Vec256)
                    && vec_reg_of(p).is_some_and(|(v, _)| v.bit4())
                {
                    return Err(CodegenError::unsupported(&format!("inline asm explicit `{raw}` operand constraint")));
                }
                Ok(ParsedConstraint::FixedVec(p, cls))
            } else {
                Err(CodegenError::unsupported(&format!(
                    "inline asm register constraint `{raw}`"
                )))
            }
        }
    }
}

fn parse_gpr_name(s: &str) -> Option<(Gpr, GprSize)> {
    match s {
        "rax" => Some((Gpr::Rax, GprSize::B64)),
        "rcx" => Some((Gpr::Rcx, GprSize::B64)),
        "rdx" => Some((Gpr::Rdx, GprSize::B64)),
        "rbx" => Some((Gpr::Rbx, GprSize::B64)),
        "rsp" => Some((Gpr::Rsp, GprSize::B64)),
        "rbp" => Some((Gpr::Rbp, GprSize::B64)),
        "rsi" => Some((Gpr::Rsi, GprSize::B64)),
        "rdi" => Some((Gpr::Rdi, GprSize::B64)),
        "r8" => Some((Gpr::R8, GprSize::B64)),
        "r9" => Some((Gpr::R9, GprSize::B64)),
        "r10" => Some((Gpr::R10, GprSize::B64)),
        "r11" => Some((Gpr::R11, GprSize::B64)),
        "r12" => Some((Gpr::R12, GprSize::B64)),
        "r13" => Some((Gpr::R13, GprSize::B64)),
        "r14" => Some((Gpr::R14, GprSize::B64)),
        "r15" => Some((Gpr::R15, GprSize::B64)),

        "eax" => Some((Gpr::Rax, GprSize::B32)),
        "ecx" => Some((Gpr::Rcx, GprSize::B32)),
        "edx" => Some((Gpr::Rdx, GprSize::B32)),
        "ebx" => Some((Gpr::Rbx, GprSize::B32)),
        "esp" => Some((Gpr::Rsp, GprSize::B32)),
        "ebp" => Some((Gpr::Rbp, GprSize::B32)),
        "esi" => Some((Gpr::Rsi, GprSize::B32)),
        "edi" => Some((Gpr::Rdi, GprSize::B32)),
        "r8d" => Some((Gpr::R8, GprSize::B32)),
        "r9d" => Some((Gpr::R9, GprSize::B32)),
        "r10d" => Some((Gpr::R10, GprSize::B32)),
        "r11d" => Some((Gpr::R11, GprSize::B32)),
        "r12d" => Some((Gpr::R12, GprSize::B32)),
        "r13d" => Some((Gpr::R13, GprSize::B32)),
        "r14d" => Some((Gpr::R14, GprSize::B32)),
        "r15d" => Some((Gpr::R15, GprSize::B32)),

        "ax" => Some((Gpr::Rax, GprSize::B16)),
        "cx" => Some((Gpr::Rcx, GprSize::B16)),
        "dx" => Some((Gpr::Rdx, GprSize::B16)),
        "bx" => Some((Gpr::Rbx, GprSize::B16)),
        "sp" => Some((Gpr::Rsp, GprSize::B16)),
        "bp" => Some((Gpr::Rbp, GprSize::B16)),
        "si" => Some((Gpr::Rsi, GprSize::B16)),
        "di" => Some((Gpr::Rdi, GprSize::B16)),
        "r8w" => Some((Gpr::R8, GprSize::B16)),
        "r9w" => Some((Gpr::R9, GprSize::B16)),
        "r10w" => Some((Gpr::R10, GprSize::B16)),
        "r11w" => Some((Gpr::R11, GprSize::B16)),
        "r12w" => Some((Gpr::R12, GprSize::B16)),
        "r13w" => Some((Gpr::R13, GprSize::B16)),
        "r14w" => Some((Gpr::R14, GprSize::B16)),
        "r15w" => Some((Gpr::R15, GprSize::B16)),

        "al" => Some((Gpr::Rax, GprSize::B8)),
        "cl" => Some((Gpr::Rcx, GprSize::B8)),
        "dl" => Some((Gpr::Rdx, GprSize::B8)),
        "bl" => Some((Gpr::Rbx, GprSize::B8)),
        "spl" => Some((Gpr::Rsp, GprSize::B8)),
        "bpl" => Some((Gpr::Rbp, GprSize::B8)),
        "sil" => Some((Gpr::Rsi, GprSize::B8)),
        "dil" => Some((Gpr::Rdi, GprSize::B8)),
        "r8b" => Some((Gpr::R8, GprSize::B8)),
        "r9b" => Some((Gpr::R9, GprSize::B8)),
        "r10b" => Some((Gpr::R10, GprSize::B8)),
        "r11b" => Some((Gpr::R11, GprSize::B8)),
        "r12b" => Some((Gpr::R12, GprSize::B8)),
        "r13b" => Some((Gpr::R13, GprSize::B8)),
        "r14b" => Some((Gpr::R14, GprSize::B8)),
        "r15b" => Some((Gpr::R15, GprSize::B8)),
        _ => None,
    }
}

fn parse_vec_name(s: &str, ctx: &LowerCtx<'_>) -> Result<Option<(PReg, RegClass)>, CodegenError> {
    if let Some(rest) = s.strip_prefix("xmm")
        && let Ok(n) = rest.parse::<u8>()
        && n < 32
    {
        if n >= 16 && !(ctx.features.supports_avx512() && ctx.features.avx512vl) {
            return Err(CodegenError::unsupported(
                "inline asm `xmm16..31` without AVX-512VL",
            ));
        }
        return Ok(Some((preg_xmm(n), RegClass::Vec128)));
    }
    if let Some(rest) = s.strip_prefix("ymm")
        && let Ok(n) = rest.parse::<u8>()
        && n < 32
    {
        if !ctx.features.supports_avx() {
            return Err(CodegenError::unsupported(
                "inline asm `ymm` register without AVX",
            ));
        }
        if n >= 16 && !(ctx.features.supports_avx512() && ctx.features.avx512vl) {
            return Err(CodegenError::unsupported(
                "inline asm `ymm16..31` without AVX-512VL",
            ));
        }
        return Ok(Some((preg_ymm(n), RegClass::Vec256)));
    }
    if let Some(rest) = s.strip_prefix("zmm")
        && let Ok(n) = rest.parse::<u8>()
        && n < 32
    {
        if !ctx.features.supports_avx512() {
            return Err(CodegenError::unsupported(
                "inline asm `zmm` register without AVX-512F",
            ));
        }
        return Ok(Some((preg_zmm(n), RegClass::Vec512)));
    }
    Ok(None)
}

fn strip_asm_comments(template: &str) -> Result<String, CodegenError> {
    let bytes = template.as_bytes();
    let mut out = String::with_capacity(template.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            let mut closed = false;
            while i + 1 < bytes.len() {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(CodegenError::unsupported(
                    "unterminated `/*` block comment in inline asm",
                ));
            }
            out.push(' ');
        } else if (i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/')
            || bytes[i] == b'#'
        {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else {
            let ch = template[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Ok(out)
}

fn validate_unary_prefixes(
    op: AsmUnOp,
    dst: &AsmOperand,
    prefixes: AsmPrefixes,
    stmt: &str,
) -> Result<(), CodegenError> {
    if prefixes.is_empty() {
        return Ok(());
    }
    let lockable = matches!(
        op,
        AsmUnOp::Inc | AsmUnOp::Dec | AsmUnOp::Neg | AsmUnOp::Not
    );
    if !lockable || !matches!(dst, AsmOperand::MemBaseDisp { .. }) || !prefixes.lock {
        return Err(CodegenError::unsupported(&format!(
            "invalid inline asm prefix on unary instruction `{stmt}`"
        )));
    }
    Ok(())
}

fn validate_binary_prefixes(
    op: AsmBinOp,
    dst: &AsmOperand,
    src: &AsmOperand,
    prefixes: AsmPrefixes,
    stmt: &str,
) -> Result<(), CodegenError> {
    if prefixes.is_empty() {
        return Ok(());
    }
    if op == AsmBinOp::Xchg {
        if matches!(dst, AsmOperand::MemBaseDisp { .. })
            || matches!(src, AsmOperand::MemBaseDisp { .. })
        {
            return Ok(());
        }
        return Err(CodegenError::unsupported(&format!(
            "inline asm `lock`/HLE prefix on `xchg` requires a memory operand in `{stmt}`"
        )));
    }
    if !matches!(dst, AsmOperand::MemBaseDisp { .. }) {
        return Err(CodegenError::unsupported(&format!(
            "inline asm `lock`/HLE prefix requires memory destination in `{stmt}`"
        )));
    }
    let lockable = matches!(
        op,
        AsmBinOp::Add
            | AsmBinOp::Sub
            | AsmBinOp::And
            | AsmBinOp::Or
            | AsmBinOp::Xor
            | AsmBinOp::Bts
            | AsmBinOp::Btr
            | AsmBinOp::Btc
            | AsmBinOp::Xadd
            | AsmBinOp::Cmpxchg
    );
    if !lockable || !prefixes.lock {
        return Err(CodegenError::unsupported(&format!(
            "invalid inline asm prefix on binary instruction `{stmt}`"
        )));
    }
    Ok(())
}

#[cfg(test)]
fn parse_template(template: &str, att_syntax: bool, slots: &[ArgSlot], m_ops: &[Operand]) -> Result<Vec<AsmInst>, CodegenError> {
    parse_template_evex(template, att_syntax, slots, m_ops, false, false, None)
}

fn parse_template_evex<'a>(template: &str, att_syntax: bool, slots: &[ArgSlot], m_ops: &[Operand], allow_evex: bool, allow_evex_vl: bool, mi: Option<&'a crate::isel::ModuleInfo<'a>>) -> Result<Vec<AsmInst>, CodegenError> {
    asm_x86_cf::parse_template_with_labels(template, att_syntax, slots, m_ops, allow_evex, allow_evex_vl, mi)
}

#[allow(clippy::too_many_arguments)]
fn parse_statement(stmt: &str, prefixes: AsmPrefixes, att_syntax: bool, slots: &[ArgSlot], m_ops: &[Operand], allow_evex: bool, allow_evex_vl: bool) -> Result<AsmInst, CodegenError> {
    let mut split_at = stmt.len();
    for (idx, ch) in stmt.char_indices() {
        if ch.is_whitespace() {
            split_at = idx;
            break;
        }
    }
    let raw_mnemonic = &stmt[..split_at];
    let rest = stmt[split_at..].trim();
    let lower_mnem = raw_mnemonic.to_ascii_lowercase();

    // 0-operand instructions.
    if rest.is_empty() {
        if !prefixes.is_empty() {
            return Err(CodegenError::unsupported(&format!(
                "inline asm prefix on 0-operand instruction `{stmt}`"
            )));
        }
        if let Some(ext) = super::asm_x86_ext::try_parse_ext_statement(&lower_mnem, None, &[], prefixes, att_syntax, slots, allow_evex, allow_evex_vl)? {
            return Ok(AsmInst::Ext(ext));
        }
        let zero = match lower_mnem.as_str() {
            "nop" => AsmZeroOp::Nop,
            "pause" => AsmZeroOp::Pause,
            "mfence" => AsmZeroOp::Mfence,
            "lfence" => AsmZeroOp::Lfence,
            "sfence" => AsmZeroOp::Sfence,
            "ud2" => AsmZeroOp::Ud2,
            "int3" => AsmZeroOp::Int3,
            "cpuid" => AsmZeroOp::Cpuid,
            "rdtsc" => AsmZeroOp::Rdtsc,
            "rdtscp" => AsmZeroOp::Rdtscp,
            "xgetbv" => AsmZeroOp::Xgetbv,
            "cld" => AsmZeroOp::Cld,
            "std" => AsmZeroOp::Std,
            "vzeroupper" => AsmZeroOp::Vzeroupper,
            _ => {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm instruction `{stmt}`"
                )));
            }
        };
        return Ok(AsmInst::Zero(zero));
    }

    let (mnem, att_size) = if att_syntax {
        strip_att_size_suffix(&lower_mnem)
    } else {
        (lower_mnem.as_str(), None)
    };

    let raw_operands = split_operands(rest);
    if let Some(ext) = super::asm_x86_ext::try_parse_ext_statement(mnem, att_size, &raw_operands, prefixes, att_syntax, slots, allow_evex, allow_evex_vl)? {
        return Ok(AsmInst::Ext(ext));
    }
    if raw_operands.len() == 1 {
        if mnem == "int" {
            if !prefixes.is_empty() {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm prefix on `int` in `{stmt}`"
                )));
            }
            let op = parse_operand(raw_operands[0], att_syntax, slots)?;
            let AsmOperand::Imm(imm_v) = op else {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `int` requires immediate vector in `{stmt}`"
                )));
            };
            let vec_num = u8::try_from(imm_v).map_err(|_| {
                CodegenError::unsupported(&format!("inline asm `int` vector out of u8: `{stmt}`"))
            })?;
            return Ok(AsmInst::Int(vec_num));
        }
        if mnem == "push" {
            if !prefixes.is_empty() {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm prefix on `push` in `{stmt}`"
                )));
            }
            let op = parse_operand(raw_operands[0], att_syntax, slots)?;
            match op {
                AsmOperand::Reg { size, .. } => {
                    let eff_size = att_size.unwrap_or(size);
                    if eff_size != GprSize::B64 {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm non-64-bit `push` register in `{stmt}`"
                        )));
                    }
                    return Ok(AsmInst::Unary {
                        op: AsmUnOp::Push,
                        prefixes,
                        dst: op,
                        size: eff_size,
                    });
                }
                AsmOperand::Imm(imm_v) => {
                    let imm32 = i32::try_from(imm_v).map_err(|_| {
                        CodegenError::unsupported(&format!(
                            "inline asm `push` immediate out of i32: `{stmt}`"
                        ))
                    })?;
                    return Ok(AsmInst::PushImm(imm32));
                }
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `push` operand in `{stmt}`"
                    )));
                }
            }
        }
        let un_op = match mnem {
            "inc" => AsmUnOp::Inc,
            "dec" => AsmUnOp::Dec,
            "neg" => AsmUnOp::Neg,
            "not" => AsmUnOp::Not,
            "bswap" => AsmUnOp::Bswap,
            "pop" => AsmUnOp::Pop,
            "div" => AsmUnOp::Div,
            "idiv" => AsmUnOp::Idiv,
            "mul" => AsmUnOp::Mul,
            "imul" => AsmUnOp::Imul,
            _ => {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm 1-operand instruction `{stmt}`"
                )));
            }
        };
        let op = parse_operand(raw_operands[0], att_syntax, slots)?;
        let eff_size = match op {
            AsmOperand::Reg { size, .. } => att_size.unwrap_or(size),
            AsmOperand::MemBaseDisp { size, .. } => {
                if matches!(un_op, AsmUnOp::Bswap | AsmUnOp::Pop) {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm non-register unary operand in `{stmt}`"
                    )));
                }
                att_size.or(size).unwrap_or(GprSize::B64)
            }
            _ => {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm unary operand in `{stmt}`"
                )));
            }
        };
        if un_op == AsmUnOp::Pop && eff_size != GprSize::B64 {
            return Err(CodegenError::unsupported(&format!(
                "inline asm non-64-bit `pop` register in `{stmt}`"
            )));
        }
        validate_unary_prefixes(un_op, &op, prefixes, stmt)?;
        return Ok(AsmInst::Unary {
            op: un_op,
            prefixes,
            dst: op,
            size: eff_size,
        });
    }

    if raw_operands.len() == 3 {
        if !prefixes.is_empty() {
            return Err(CodegenError::unsupported(&format!(
                "inline asm prefix on 3-operand instruction `{stmt}`"
            )));
        }
        if mnem == "sha256rnds2" {
            let (dst_s, src_s, imp_s) = if att_syntax {
                (raw_operands[2], raw_operands[1], raw_operands[0])
            } else {
                (raw_operands[0], raw_operands[1], raw_operands[2])
            };
            let dst = parse_operand(dst_s, att_syntax, slots)?;
            let src = parse_operand(src_s, att_syntax, slots)?;
            let imp = parse_operand(imp_s, att_syntax, slots)?;
            let imp_is_xmm0 = match imp {
                AsmOperand::VecReg {
                    reg: AsmVecRegRef::Fixed(v),
                    width: VecWidth::V128,
                } => v == VecReg::XMM0,
                AsmOperand::VecReg {
                    reg: AsmVecRegRef::Op(op_idx),
                    width: VecWidth::V128,
                } => matches!(
                    m_ops.get(usize::from(op_idx)),
                    Some(Operand::Use(_, Constraint::Fixed(p))) if *p == preg_xmm(0)
                ),
                _ => false,
            };
            if !imp_is_xmm0 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `sha256rnds2` third operand must be `xmm0` in `{stmt}`"
                )));
            }
            let width = validate_vec_bin_operands(AsmVecBinOp::Sha256rnds2, dst, src, stmt)?;
            return Ok(AsmInst::VecBinary {
                op: AsmVecBinOp::Sha256rnds2,
                width,
                dst,
                src,
            });
        }
        if let Some(imm_op) = match mnem {
            "pclmulqdq" => Some(AsmVecBinImmOp::Pclmulqdq),
            "sha1rnds4" => Some(AsmVecBinImmOp::Sha1rnds4),
            "cmpps" => Some(AsmVecBinImmOp::Cmpps),
            _ => None,
        } {
            let (dst_s, src_s, imm_s) = if att_syntax {
                (raw_operands[2], raw_operands[1], raw_operands[0])
            } else {
                (raw_operands[0], raw_operands[1], raw_operands[2])
            };
            let dst_op = parse_operand(dst_s, att_syntax, slots)?;
            let src_op = parse_operand(src_s, att_syntax, slots)?;
            let imm_op_parsed = parse_operand(imm_s, att_syntax, slots)?;
            let (
                AsmOperand::VecReg {
                    reg: dst_r,
                    width: VecWidth::V128,
                },
                AsmOperand::Imm(imm_v),
            ) = (dst_op, imm_op_parsed)
            else {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnem}` requires (xmm, xmm/mem, imm8) in `{stmt}`"
                )));
            };
            if !matches!(
                src_op,
                AsmOperand::VecReg {
                    width: VecWidth::V128,
                    ..
                } | AsmOperand::MemBaseDisp { .. }
            ) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnem}` requires xmm/mem src in `{stmt}`"
                )));
            }
            let imm8 = u8::try_from(imm_v).map_err(|_| {
                CodegenError::unsupported(&format!(
                    "inline asm `{mnem}` immediate out of u8 range in `{stmt}`"
                ))
            })?;
            return Ok(AsmInst::VecBinaryImm {
                op: imm_op,
                width: VecWidth::V128,
                dst: dst_r,
                src: src_op,
                imm: imm8,
            });
        }
        if mnem == "imul" {
            let (dst_s, src_s, imm_s) = if att_syntax {
                (raw_operands[2], raw_operands[1], raw_operands[0])
            } else {
                (raw_operands[0], raw_operands[1], raw_operands[2])
            };
            let dst = parse_operand(dst_s, att_syntax, slots)?;
            let src = parse_operand(src_s, att_syntax, slots)?;
            let imm = parse_operand(imm_s, att_syntax, slots)?;
            let (
                AsmOperand::Reg {
                    reg: dst_r,
                    size: dst_sz,
                },
                AsmOperand::Reg { reg: src_r, .. },
                AsmOperand::Imm(imm_v),
            ) = (dst, src, imm)
            else {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm 3-operand imul form `{stmt}`"
                )));
            };
            let imm32 = i32::try_from(imm_v).map_err(|_| {
                CodegenError::unsupported(&format!(
                    "inline asm imul immediate out of i32: `{stmt}`"
                ))
            })?;
            return Ok(AsmInst::Imul3 {
                size: att_size.unwrap_or(dst_sz),
                dst: dst_r,
                src: src_r,
                imm: imm32,
            });
        }
        if let Some(vec_op) = parse_vec_tern_op(mnem) {
            let (dst_s, src1_s, src2_s) = if att_syntax {
                (raw_operands[2], raw_operands[1], raw_operands[0])
            } else {
                (raw_operands[0], raw_operands[1], raw_operands[2])
            };
            let dst_op = parse_operand(dst_s, att_syntax, slots)?;
            let src1_op = parse_operand(src1_s, att_syntax, slots)?;
            let src2_op = parse_operand(src2_s, att_syntax, slots)?;
            let (
                AsmOperand::VecReg {
                    reg: dst_r,
                    width: dst_w,
                },
                AsmOperand::VecReg {
                    reg: src1_r,
                    width: src1_w,
                },
            ) = (dst_op, src1_op)
            else {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm 3-operand vector instruction `{stmt}` requires vector dst/src1"
                )));
            };
            let src2_w = match src2_op {
                AsmOperand::VecReg { width, .. } => Some(width),
                AsmOperand::MemBaseDisp { .. } => None,
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm 3-operand vector instruction `{stmt}` requires vector/mem src2"
                    )));
                }
            };
            if dst_w != src1_w || src2_w.is_some_and(|w| w != dst_w) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm 3-operand vector width mismatch in `{stmt}`"
                )));
            }
            let scalar_only = is_scalar_fma_op(vec_op);
            if scalar_only && dst_w != VecWidth::V128 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm scalar FMA instruction `{stmt}` requires xmm operands"
                )));
            }
            if matches!(vec_op, AsmVecTernOp::Vperm { .. })
                && dst_w != VecWidth::V256
            {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm AVX2 instruction `{stmt}` requires ymm operands"
                )));
            }
            if !matches!(dst_w, VecWidth::V128 | VecWidth::V256)
                && !matches!(vec_op, AsmVecTernOp::Vpermi2 { .. })
            {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm VEX instruction `{stmt}` requires xmm/ymm operands"
                )));
            }
            return Ok(AsmInst::VecTernary {
                op: vec_op,
                width: dst_w,
                dst: dst_r,
                src1: src1_r,
                src2: src2_op,
            });
        }
        return Err(CodegenError::unsupported(&format!(
            "inline asm 3-operand instruction `{stmt}`"
        )));
    }

    if raw_operands.len() == 4 {
        if !prefixes.is_empty() {
            return Err(CodegenError::unsupported(&format!(
                "inline asm prefix on 4-operand instruction `{stmt}`"
            )));
        }
        if mnem == "vpclmulqdq" {
            let (raw_dst, raw_src1, raw_src2, raw_imm) = if att_syntax {
                (raw_operands[3], raw_operands[2], raw_operands[1], raw_operands[0])
            } else {
                (raw_operands[0], raw_operands[1], raw_operands[2], raw_operands[3])
            };
            let dst_op = parse_operand(raw_dst, att_syntax, slots)?;
            let src1_op = parse_operand(raw_src1, att_syntax, slots)?;
            let src2_op = parse_operand(raw_src2, att_syntax, slots)?;
            let imm_op = parse_operand(raw_imm, att_syntax, slots)?;
            let (
                AsmOperand::VecReg {
                    reg: dst_r,
                    width: dst_w,
                },
                AsmOperand::VecReg {
                    reg: src1_r,
                    width: src1_w,
                },
                AsmOperand::Imm(imm_v),
            ) = (dst_op, src1_op, imm_op)
            else {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `vpclmulqdq` requires (vec, vec, vec/mem, imm8) in `{stmt}`"
                )));
            };
            let src2_w = match src2_op {
                AsmOperand::VecReg { width, .. } => Some(width),
                AsmOperand::MemBaseDisp { .. } => None,
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `vpclmulqdq` requires vec/mem src2 in `{stmt}`"
                    )));
                }
            };
            if dst_w != src1_w || src2_w.is_some_and(|w| w != dst_w) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `vpclmulqdq` vector width mismatch in `{stmt}`"
                )));
            }
            let imm8 = u8::try_from(imm_v).map_err(|_| {
                CodegenError::unsupported(&format!(
                    "inline asm `vpclmulqdq` immediate out of u8 range in `{stmt}`"
                ))
            })?;
            return Ok(AsmInst::VecTernaryImm {
                op: AsmVecTernImmOp::Vpclmulqdq,
                width: dst_w,
                dst: dst_r,
                src1: src1_r,
                src2: src2_op,
                imm: imm8,
            });
        }
        let fma4_opcode = match mnem {
            "vfmaddps" => Some(0x68u8),
            "vfmaddpd" => Some(0x69u8),
            "vfmaddss" => Some(0x6Au8),
            "vfmaddsd" => Some(0x6Bu8),
            "vfmsubps" => Some(0x6Cu8),
            "vfmsubpd" => Some(0x6Du8),
            "vfmsubss" => Some(0x6Eu8),
            "vfmsubsd" => Some(0x6Fu8),
            "vfnmaddps" => Some(0x78u8),
            "vfnmaddpd" => Some(0x79u8),
            "vfnmaddss" => Some(0x7Au8),
            "vfnmaddsd" => Some(0x7Bu8),
            "vfnmsubps" => Some(0x7Cu8),
            "vfnmsubpd" => Some(0x7Du8),
            "vfnmsubss" => Some(0x7Eu8),
            "vfnmsubsd" => Some(0x7Fu8),
            _ => None,
        };
        if let Some(opcode) = fma4_opcode {
            let (raw_dst, raw_src1, raw_src2, raw_src3) = if att_syntax {
                (raw_operands[3], raw_operands[2], raw_operands[1], raw_operands[0])
            } else {
                (raw_operands[0], raw_operands[1], raw_operands[2], raw_operands[3])
            };
            let parse_v = |s: &str| -> Result<(AsmVecRegRef, VecWidth), CodegenError> {
                match parse_operand(s, att_syntax, slots)? {
                    AsmOperand::VecReg { reg, width } => Ok((reg, width)),
                    _ => Err(CodegenError::unsupported(&format!(
                        "inline asm FMA4 instruction `{stmt}` requires xmm/ymm register operands"
                    ))),
                }
            };
            let (dst, dst_w) = parse_v(raw_dst)?;
            let (src1, src1_w) = parse_v(raw_src1)?;
            let (src2, src2_w) = parse_v(raw_src2)?;
            let (src3, src3_w) = parse_v(raw_src3)?;
            if !matches!(dst_w, VecWidth::V128 | VecWidth::V256) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm FMA4 instruction `{stmt}` requires xmm/ymm operands"
                )));
            }
            if dst_w != src1_w || dst_w != src2_w || dst_w != src3_w {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm FMA4 operand width mismatch in `{stmt}`"
                )));
            }
            if (opcode & 2) != 0 && dst_w != VecWidth::V128 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm scalar FMA4 instruction `{stmt}` requires xmm operands"
                )));
            }
            return Ok(AsmInst::VecQuaternary {
                opcode,
                width: dst_w,
                dst,
                src1,
                src2,
                src3,
            });
        }
        return Err(CodegenError::unsupported(&format!(
            "inline asm 4-operand instruction `{stmt}`"
        )));
    }

    if raw_operands.len() != 2 {
        return Err(CodegenError::unsupported(&format!(
            "inline asm instruction `{stmt}`"
        )));
    }

    let (dst_raw, src_raw) = if att_syntax {
        (raw_operands[1], raw_operands[0])
    } else {
        (raw_operands[0], raw_operands[1])
    };
    let dst = parse_operand(dst_raw, att_syntax, slots)?;
    let src = parse_operand(src_raw, att_syntax, slots)?;

    if let Some(vec_op) = parse_vec_bin_op(mnem) {
        if !prefixes.is_empty() {
            return Err(CodegenError::unsupported(&format!(
                "inline asm prefix on vector instruction `{stmt}`"
            )));
        }
        let width = validate_vec_bin_operands(vec_op, dst, src, stmt)?;
        return Ok(AsmInst::VecBinary {
            op: vec_op,
            width,
            dst,
            src,
        });
    }

    if matches!(dst, AsmOperand::VecReg { .. }) || matches!(src, AsmOperand::VecReg { .. }) {
        return Err(CodegenError::unsupported(&format!(
            "inline asm vector operand in scalar instruction `{stmt}`"
        )));
    }

    let bin_op = match mnem {
        "mov" => AsmBinOp::Mov,
        "xor" => AsmBinOp::Xor,
        "add" => AsmBinOp::Add,
        "sub" => AsmBinOp::Sub,
        "and" => AsmBinOp::And,
        "or" => AsmBinOp::Or,
        "shl" | "sal" => AsmBinOp::Shl,
        "shr" => AsmBinOp::Shr,
        "sar" => AsmBinOp::Sar,
        "rol" => AsmBinOp::Rol,
        "ror" => AsmBinOp::Ror,
        "popcnt" => AsmBinOp::Popcnt,
        "lzcnt" => AsmBinOp::Lzcnt,
        "tzcnt" => AsmBinOp::Tzcnt,
        "bsf" => AsmBinOp::Bsf,
        "bsr" => AsmBinOp::Bsr,
        "bts" => AsmBinOp::Bts,
        "btr" => AsmBinOp::Btr,
        "btc" => AsmBinOp::Btc,
        "xchg" => AsmBinOp::Xchg,
        "xadd" => AsmBinOp::Xadd,
        "cmpxchg" => AsmBinOp::Cmpxchg,
        "cmp" => AsmBinOp::Cmp,
        "test" => AsmBinOp::Test,
        "imul" => AsmBinOp::Imul,
        "lea" => AsmBinOp::Lea,
        _ => {
            return Err(CodegenError::unsupported(&format!(
                "inline asm mnemonic `{raw_mnemonic}`"
            )));
        }
    };

    validate_binary_prefixes(bin_op, &dst, &src, prefixes, stmt)?;

    let size = att_size
        .or_else(|| operand_size(&dst))
        .or_else(|| operand_size(&src))
        .unwrap_or(GprSize::B64);

    Ok(AsmInst::Binary {
        op: bin_op,
        prefixes,
        size,
        dst,
        src,
    })
}

fn parse_vec_bin_op(mnem: &str) -> Option<AsmVecBinOp> {
    match mnem {
        "pcmpeqb" => Some(AsmVecBinOp::Pcmpeqb),
        "pcmpeqw" => Some(AsmVecBinOp::Pcmpeqw),
        "pcmpeqd" => Some(AsmVecBinOp::Pcmpeqd),
        "pcmpeqq" => Some(AsmVecBinOp::Pcmpeqq),
        "pxor" => Some(AsmVecBinOp::Pxor),
        "por" => Some(AsmVecBinOp::Por),
        "pand" => Some(AsmVecBinOp::Pand),
        "pandn" => Some(AsmVecBinOp::Pandn),
        "paddb" => Some(AsmVecBinOp::Paddb),
        "paddw" => Some(AsmVecBinOp::Paddw),
        "paddd" => Some(AsmVecBinOp::Paddd),
        "paddq" => Some(AsmVecBinOp::Paddq),
        "psubb" => Some(AsmVecBinOp::Psubb),
        "psubw" => Some(AsmVecBinOp::Psubw),
        "psubd" => Some(AsmVecBinOp::Psubd),
        "psubq" => Some(AsmVecBinOp::Psubq),
        "pmulhuw" => Some(AsmVecBinOp::Pmulhuw),
        "pmulhw" => Some(AsmVecBinOp::Pmulhw),
        "pmaddwd" => Some(AsmVecBinOp::Pmaddwd),
        "pmaddubsw" => Some(AsmVecBinOp::Pmaddubsw),
        "psadbw" => Some(AsmVecBinOp::Psadbw),
        "packsswb" => Some(AsmVecBinOp::Packsswb),
        "packuswb" => Some(AsmVecBinOp::Packuswb),
        "packssdw" => Some(AsmVecBinOp::Packssdw),
        "packusdw" => Some(AsmVecBinOp::Packusdw),
        "pshufb" => Some(AsmVecBinOp::Pshufb),
        "sha1nexte" => Some(AsmVecBinOp::Sha1nexte),
        "sha1msg1" => Some(AsmVecBinOp::Sha1msg1),
        "sha1msg2" => Some(AsmVecBinOp::Sha1msg2),
        "sha256msg1" => Some(AsmVecBinOp::Sha256msg1),
        "sha256msg2" => Some(AsmVecBinOp::Sha256msg2),
        "sha256rnds2" => Some(AsmVecBinOp::Sha256rnds2),
        "movdqa" => Some(AsmVecBinOp::Movdqa),
        "movdqu" => Some(AsmVecBinOp::Movdqu),
        "movaps" => Some(AsmVecBinOp::Movaps),
        "movups" => Some(AsmVecBinOp::Movups),
        "movsd" => Some(AsmVecBinOp::Movsd),
        "movss" => Some(AsmVecBinOp::Movss),
        "addss" => Some(AsmVecBinOp::Addss),
        "addsd" => Some(AsmVecBinOp::Addsd),
        "subss" => Some(AsmVecBinOp::Subss),
        "subsd" => Some(AsmVecBinOp::Subsd),
        "mulss" => Some(AsmVecBinOp::Mulss),
        "mulsd" => Some(AsmVecBinOp::Mulsd),
        "divss" => Some(AsmVecBinOp::Divss),
        "divsd" => Some(AsmVecBinOp::Divsd),
        "sqrtss" => Some(AsmVecBinOp::Sqrtss),
        "sqrtsd" => Some(AsmVecBinOp::Sqrtsd),
        "minss" => Some(AsmVecBinOp::Minss),
        "minsd" => Some(AsmVecBinOp::Minsd),
        "maxss" => Some(AsmVecBinOp::Maxss),
        "maxsd" => Some(AsmVecBinOp::Maxsd),
        "ucomiss" => Some(AsmVecBinOp::Ucomiss),
        "ucomisd" => Some(AsmVecBinOp::Ucomisd),
        "minps" => Some(AsmVecBinOp::Minps),
        "maxps" => Some(AsmVecBinOp::Maxps),
        "cvtps2dq" => Some(AsmVecBinOp::Cvtps2dq),
        "phminposuw" => Some(AsmVecBinOp::Phminposuw),
        "pmulhrsw" => Some(AsmVecBinOp::Pmulhrsw),
        "vcvtps2dq" => Some(AsmVecBinOp::Vcvtps2dq),
        "pmovmskb" => Some(AsmVecBinOp::Pmovmskb),
        "vmovdqa" => Some(AsmVecBinOp::Vmovdqa),
        "vmovdqu" => Some(AsmVecBinOp::Vmovdqu),
        "vmovaps" => Some(AsmVecBinOp::Vmovaps),
        "vmovups" => Some(AsmVecBinOp::Vmovups),
        "vpmovmskb" => Some(AsmVecBinOp::Vpmovmskb),
        _ => None,
    }
}

fn parse_vec_tern_op(mnem: &str) -> Option<AsmVecTernOp> {
    match mnem {
        "vpcmpeqb" => Some(AsmVecTernOp::Vpcmpeqb),
        "vpcmpeqw" => Some(AsmVecTernOp::Vpcmpeqw),
        "vpcmpeqd" => Some(AsmVecTernOp::Vpcmpeqd),
        "vpcmpeqq" => Some(AsmVecTernOp::Vpcmpeqq),
        "vpxor" => Some(AsmVecTernOp::Vpxor),
        "vpor" => Some(AsmVecTernOp::Vpor),
        "vpand" => Some(AsmVecTernOp::Vpand),
        "vpandn" => Some(AsmVecTernOp::Vpandn),
        "vpaddb" => Some(AsmVecTernOp::Vpaddb),
        "vpaddw" => Some(AsmVecTernOp::Vpaddw),
        "vpaddd" => Some(AsmVecTernOp::Vpaddd),
        "vpaddq" => Some(AsmVecTernOp::Vpaddq),
        "vpsubb" => Some(AsmVecTernOp::Vpsubb),
        "vpsubw" => Some(AsmVecTernOp::Vpsubw),
        "vpsubd" => Some(AsmVecTernOp::Vpsubd),
        "vpsubq" => Some(AsmVecTernOp::Vpsubq),
        "vpmulhuw" => Some(AsmVecTernOp::Vpmulh { unsigned: true }),
        "vpmulhw" => Some(AsmVecTernOp::Vpmulh { unsigned: false }),
        "vpmaddwd" => Some(AsmVecTernOp::Vpmadd { ub_sw: false }),
        "vpmaddubsw" => Some(AsmVecTernOp::Vpmadd { ub_sw: true }),
        "vpsadbw" => Some(AsmVecTernOp::Vpsadbw),
        "vpacksswb" => Some(AsmVecTernOp::Vpack { signed: true, to_byte: true }),
        "vpackuswb" => Some(AsmVecTernOp::Vpack { signed: false, to_byte: true }),
        "vpackssdw" => Some(AsmVecTernOp::Vpack { signed: true, to_byte: false }),
        "vpackusdw" => Some(AsmVecTernOp::Vpack { signed: false, to_byte: false }),
        "vpermd" => Some(AsmVecTernOp::Vperm { float: false }),
        "vpermps" => Some(AsmVecTernOp::Vperm { float: true }),
        "vminps" => Some(AsmVecTernOp::Vminps),
        "vmaxps" => Some(AsmVecTernOp::Vmaxps),
        "vpmulhrsw" => Some(AsmVecTernOp::Vpmulhrsw),
        "vpermi2b" => Some(AsmVecTernOp::Vpermi2 { word: false }),
        "vpermi2w" => Some(AsmVecTernOp::Vpermi2 { word: true }),
        "vpshufb" => Some(AsmVecTernOp::Vpshufb),
        _ => parse_fma3_op(mnem),
    }
}

fn parse_fma3_op(mnem: &str) -> Option<AsmVecTernOp> {
    let (base, tail) = if let Some(r) = mnem.strip_prefix("vfnmsub") {
        (0x9Eu8, r)
    } else if let Some(r) = mnem.strip_prefix("vfnmadd") {
        (0x9Cu8, r)
    } else if let Some(r) = mnem.strip_prefix("vfmsub") {
        (0x9Au8, r)
    } else {
        (0x98u8, mnem.strip_prefix("vfmadd")?)
    };
    let (order_off, suffix) = if let Some(s) = tail.strip_prefix("132") {
        (0x00u8, s)
    } else if let Some(s) = tail.strip_prefix("213") {
        (0x10u8, s)
    } else {
        (0x20u8, tail.strip_prefix("231")?)
    };
    let (scalar, double) = match suffix {
        "ss" => (true, false),
        "sd" => (true, true),
        "ps" => (false, false),
        "pd" => (false, true),
        _ => return None,
    };
    let opcode = base + order_off + u8::from(scalar);
    Some(AsmVecTernOp::Fma3 {
        opcode,
        double,
        scalar,
    })
}

const fn is_scalar_fma_op(op: AsmVecTernOp) -> bool {
    matches!(op, AsmVecTernOp::Fma3 { scalar: true, .. })
}

fn validate_vec_bin_operands(
    op: AsmVecBinOp,
    dst: AsmOperand,
    src: AsmOperand,
    stmt: &str,
) -> Result<VecWidth, CodegenError> {
    match op {
        AsmVecBinOp::Pmovmskb => match (dst, src) {
            (AsmOperand::Reg { .. }, AsmOperand::VecReg { width: VecWidth::V128, .. }) => {
                Ok(VecWidth::V128)
            }
            _ => Err(CodegenError::unsupported(&format!(
                "inline asm `pmovmskb` requires (gpr, xmm) in `{stmt}`"
            ))),
        },
        AsmVecBinOp::Vpmovmskb => match (dst, src) {
            (
                AsmOperand::Reg { .. },
                AsmOperand::VecReg {
                    width: w @ (VecWidth::V128 | VecWidth::V256),
                    ..
                },
            ) => Ok(w),
            _ => Err(CodegenError::unsupported(&format!(
                "inline asm `vpmovmskb` requires (gpr, xmm/ymm) in `{stmt}`"
            ))),
        },
        AsmVecBinOp::Vcvtps2dq => match (dst, src) {
            (
                AsmOperand::VecReg {
                    width: dw @ (VecWidth::V128 | VecWidth::V256),
                    ..
                },
                AsmOperand::VecReg { width: sw, .. },
            ) if dw == sw => Ok(dw),
            (
                AsmOperand::VecReg {
                    width: dw @ (VecWidth::V128 | VecWidth::V256),
                    ..
                },
                AsmOperand::MemBaseDisp { .. },
            ) => Ok(dw),
            _ => Err(CodegenError::unsupported(&format!(
                "inline asm `vcvtps2dq` requires (vec, vec/mem) in `{stmt}`"
            ))),
        },
        AsmVecBinOp::Vmovdqa | AsmVecBinOp::Vmovdqu | AsmVecBinOp::Vmovaps | AsmVecBinOp::Vmovups => {
            match (dst, src) {
                (
                    AsmOperand::VecReg {
                        width: dw @ (VecWidth::V128 | VecWidth::V256),
                        ..
                    },
                    AsmOperand::VecReg { width: sw, .. },
                ) if dw == sw => Ok(dw),
                (
                    AsmOperand::VecReg {
                        width: dw @ (VecWidth::V128 | VecWidth::V256),
                        ..
                    },
                    AsmOperand::MemBaseDisp { .. },
                ) => Ok(dw),
                (
                    AsmOperand::MemBaseDisp { .. },
                    AsmOperand::VecReg {
                        width: sw @ (VecWidth::V128 | VecWidth::V256),
                        ..
                    },
                ) => Ok(sw),
                _ => Err(CodegenError::unsupported(&format!(
                    "inline asm VEX move operand form in `{stmt}`"
                ))),
            }
        }
        AsmVecBinOp::Movdqa
        | AsmVecBinOp::Movdqu
        | AsmVecBinOp::Movaps
        | AsmVecBinOp::Movups
        | AsmVecBinOp::Movsd
        | AsmVecBinOp::Movss => match (dst, src) {
            (
                AsmOperand::VecReg { width: VecWidth::V128, .. },
                AsmOperand::VecReg { width: VecWidth::V128, .. } | AsmOperand::MemBaseDisp { .. },
            )
            | (AsmOperand::MemBaseDisp { .. }, AsmOperand::VecReg { width: VecWidth::V128, .. }) => {
                Ok(VecWidth::V128)
            }
            _ => Err(CodegenError::unsupported(&format!(
                "inline asm SSE move operand form in `{stmt}`"
            ))),
        },
        _ => match (dst, src) {
            (
                AsmOperand::VecReg { width: VecWidth::V128, .. },
                AsmOperand::VecReg { width: VecWidth::V128, .. } | AsmOperand::MemBaseDisp { .. },
            ) => Ok(VecWidth::V128),
            _ => Err(CodegenError::unsupported(&format!(
                "inline asm SSE vector instruction requires (xmm, xmm/mem) in `{stmt}`"
            ))),
        },
    }
}

fn operand_size(op: &AsmOperand) -> Option<GprSize> {
    match *op {
        AsmOperand::Reg { size, .. } => Some(size),
        AsmOperand::MemBaseDisp { size, .. } => size,
        AsmOperand::VecReg { .. } | AsmOperand::Imm(_) => None,
    }
}

fn strip_att_size_suffix(mnem: &str) -> (&str, Option<GprSize>) {
    // Exact mnemonics whose last letter is NOT a size suffix (`sub`, `rol`, `shl`, `sal`, `imul`, `bswap`, `add`, `and`, `or`, `xor`, `cmp`, `test`, `mov`, `lea`, `inc`, `dec`, `neg`, `not`, `shr`, `sar`, `ror`, `bsf`, `bsr`, `xchg`, `popcnt`, `lzcnt`, `tzcnt`).
    const SCALAR_EXACT: &[&str] = &[
        "mov", "xor", "add", "sub", "and", "or", "shl", "sal", "shr", "sar", "rol", "ror", "inc",
        "dec", "neg", "not", "bswap", "popcnt", "lzcnt", "tzcnt", "bsf", "bsr", "bts", "btr",
        "btc", "xchg", "xadd", "cmpxchg", "cmp", "test", "mul", "imul", "div", "idiv", "lea",
        "push", "pop", "int",
    ];
    let is_vec_exact = |name: &str| {
        matches!(
            name,
            "pmulhuw"
                | "pmulhw"
                | "vpmulhuw"
                | "vpmulhw"
                | "pmaddwd"
                | "pmaddubsw"
                | "psadbw"
                | "packsswb"
                | "packuswb"
                | "packssdw"
                | "packusdw"
                | "vpmaddwd"
                | "vpmaddubsw"
                | "vpsadbw"
                | "vpacksswb"
                | "vpackuswb"
                | "vpackssdw"
                | "vpackusdw"
                | "vpermd"
                | "vpermps"
                | "pclmulqdq"
                | "vpclmulqdq"
                | "sha1nexte"
                | "sha1msg1"
                | "sha1msg2"
                | "sha1rnds4"
                | "sha256msg1"
                | "sha256msg2"
                | "sha256rnds2"
        )
    };
    if SCALAR_EXACT.contains(&mnem) || is_vec_exact(mnem) {
        return (mnem, None);
    }
    if let Some((stem, last)) = mnem.split_at_checked(mnem.len().saturating_sub(1)) {
        let sz = match last {
            "b" => Some(GprSize::B8),
            "w" => Some(GprSize::B16),
            "l" => Some(GprSize::B32),
            "q" => Some(GprSize::B64),
            _ => None,
        };
        if let Some(sz) = sz
            && SCALAR_EXACT.contains(&stem)
        {
            return (stem, Some(sz));
        }
    }
    (mnem, None)
}

fn split_operands(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut start = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '[' | '(' | '{' => depth += 1,
            ']' | ')' | '}' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                let p = s[start..idx].trim();
                if !p.is_empty() {
                    parts.push(p);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

pub(super) fn parse_operand(
    raw: &str,
    att_syntax: bool,
    slots: &[ArgSlot],
) -> Result<AsmOperand, CodegenError> {
    let mut s = raw.trim();

    // Optional Intel size qualifier: `qword ptr`, `dword ptr`, `word ptr`, `byte ptr`,
    // `xmmword ptr`, `ymmword ptr`, `oword ptr`.
    let mut mem_size_hint = None;
    if !att_syntax {
        let lower = s.to_ascii_lowercase();
        for (prefix, sz) in [
            ("xmmword ptr", None),
            ("ymmword ptr", None),
            ("oword ptr", None),
            ("qword ptr", Some(GprSize::B64)),
            ("dword ptr", Some(GprSize::B32)),
            ("word ptr", Some(GprSize::B16)),
            ("byte ptr", Some(GprSize::B8)),
        ] {
            if lower.starts_with(prefix) {
                let after = &s[prefix.len()..];
                if after.starts_with(char::is_whitespace) || after.starts_with('[') {
                    mem_size_hint = sz;
                    s = after.trim();
                    break;
                }
            }
        }
    }

    // Intel memory operand: `[base]` or `[base + disp]` or `[base - disp]`.
    if !att_syntax && s.starts_with('[') && s.ends_with(']') {
        let inner = s[1..s.len() - 1].trim();
        let (base, disp) = parse_intel_mem_inner(inner, slots)?;
        return Ok(AsmOperand::MemBaseDisp {
            base,
            disp,
            size: mem_size_hint,
        });
    }

    // AT&T memory operand: `disp(base)` or `(base)`.
    if att_syntax
        && s.ends_with(')')
        && let Some(lparen) = s.find('(')
    {
        let disp_str = s[..lparen].trim();
        let base_str = s[lparen + 1..s.len() - 1].trim();
        let disp = if disp_str.is_empty() {
            0i32
        } else {
            let v = parse_int_literal(disp_str)?;
            i32::try_from(v).map_err(|_| {
                CodegenError::unsupported(&format!("inline asm displacement overflow `{raw}`"))
            })?
        };
        let (base, base_sz) = parse_reg_token(base_str, true, slots)?;
        if base_sz != GprSize::B64 {
            return Err(CodegenError::unsupported(&format!(
                "inline asm non-64-bit memory base register `{raw}`"
            )));
        }
        return Ok(AsmOperand::MemBaseDisp {
            base,
            disp,
            size: None,
        });
    }

    // Immediate `$imm` or escaped `$$imm` (AT&T syntax or LLVM-escaped Intel immediate
    // such as `int $0x29` / `int $$0x29`), excluding `${N}` placeholders.
    if let Some(after_dollar) = s.strip_prefix("$$").or_else(|| s.strip_prefix('$'))
        && !after_dollar.starts_with('{')
    {
        return Ok(AsmOperand::Imm(parse_int_literal(after_dollar)?));
    }

    // Placeholder `${N}` / `${N:mod}` or `{N}` / `{N:mod}`.
    if let Some((idx, modifier)) = parse_placeholder(s) {
        let slot = slots.get(idx).copied().ok_or_else(|| {
            CodegenError::new(format!(
                "wz-x86_64: inline asm placeholder index {idx} out of range (have {})",
                slots.len()
            ))
        })?;
        return match slot {
            ArgSlot::Gpr {
                op_idx,
                default_size,
            } => {
                let sz = apply_modifier(default_size, modifier)?;
                Ok(AsmOperand::Reg {
                    reg: AsmRegRef::Op(op_idx),
                    size: sz,
                })
            }
            ArgSlot::Const(v) => {
                let v64 = i64::try_from(v).map_err(|_| {
                    CodegenError::unsupported("inline asm constant operand out of i64 range")
                })?;
                Ok(AsmOperand::Imm(v64))
            }
            ArgSlot::Vec {
                op_idx,
                default_width,
            } => {
                let width = apply_vec_modifier(default_width, modifier)?;
                Ok(AsmOperand::VecReg {
                    reg: AsmVecRegRef::Op(op_idx),
                    width,
                })
            }
            ArgSlot::Sym(_) | ArgSlot::FixedKReg(_) => Err(CodegenError::unsupported(
                "inline asm symbol/opmask operand inside instruction",
            )),
        };
    }

    // Direct register token (with optional `%` in AT&T syntax).
    if let Ok((reg, size)) = parse_reg_token(s, att_syntax, slots) {
        return Ok(AsmOperand::Reg { reg, size });
    }

    // Direct vector register token (`xmm0..15`, `ymm0..15`, with optional `%` in AT&T syntax).
    if let Some((reg, width)) = parse_vec_reg_token(s, att_syntax) {
        return Ok(AsmOperand::VecReg { reg, width });
    }

    // Bare integer immediate (Intel syntax).
    if !att_syntax
        && let Ok(v) = parse_int_literal(s)
    {
        return Ok(AsmOperand::Imm(v));
    }

    Err(CodegenError::unsupported(&format!(
        "inline asm operand `{raw}`"
    )))
}

fn parse_intel_mem_inner(inner: &str, slots: &[ArgSlot]) -> Result<(AsmRegRef, i32), CodegenError> {
    // Find top-level `+` or `-` outside `{...}`.
    let mut depth = 0usize;
    let mut split: Option<(usize, i32)> = None;
    for (idx, ch) in inner.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            '+' if depth == 0 && idx > 0 => {
                split = Some((idx, 1));
                break;
            }
            '-' if depth == 0 && idx > 0 => {
                split = Some((idx, -1));
                break;
            }
            _ => {}
        }
    }
    if let Some((pos, sign)) = split {
        let base_s = inner[..pos].trim();
        let disp_s = inner[pos + 1..].trim();
        let (base, base_sz) = parse_reg_token(base_s, false, slots)?;
        if base_sz != GprSize::B64 {
            return Err(CodegenError::unsupported(&format!(
                "inline asm non-64-bit memory base register `[{inner}]`"
            )));
        }
        let mag = if let Some((idx, _)) = parse_placeholder(disp_s) {
            match slots.get(idx) {
                Some(ArgSlot::Const(v)) => i64::try_from(*v).map_err(|_| {
                    CodegenError::unsupported("inline asm displacement constant overflow")
                })?,
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm memory expression `[{inner}]`"
                    )));
                }
            }
        } else {
            parse_int_literal(disp_s)?
        };
        let signed = mag.checked_mul(i64::from(sign)).ok_or_else(|| {
            CodegenError::unsupported(&format!("inline asm displacement overflow `[{inner}]`"))
        })?;
        let disp = i32::try_from(signed).map_err(|_| {
            CodegenError::unsupported(&format!("inline asm displacement overflow `[{inner}]`"))
        })?;
        Ok((base, disp))
    } else {
        let (base, base_sz) = parse_reg_token(inner, false, slots)?;
        if base_sz != GprSize::B64 {
            return Err(CodegenError::unsupported(&format!(
                "inline asm non-64-bit memory base register `[{inner}]`"
            )));
        }
        Ok((base, 0))
    }
}

pub(super) fn parse_reg_token(
    raw: &str,
    att_syntax: bool,
    slots: &[ArgSlot],
) -> Result<(AsmRegRef, GprSize), CodegenError> {
    let s = raw.trim();
    if let Some((idx, modifier)) = parse_placeholder(s) {
        let Some(ArgSlot::Gpr {
            op_idx,
            default_size,
        }) = slots.get(idx).copied()
        else {
            return Err(CodegenError::unsupported(&format!(
                "inline asm non-GPR placeholder `{raw}`"
            )));
        };
        let sz = apply_modifier(default_size, modifier)?;
        return Ok((AsmRegRef::Op(op_idx), sz));
    }
    let name = if att_syntax {
        s.strip_prefix("%%")
            .or_else(|| s.strip_prefix('%'))
            .unwrap_or(s)
    } else {
        s
    };
    let lower = name.to_ascii_lowercase();
    if let Some((g, sz)) = parse_gpr_name(&lower) {
        Ok((AsmRegRef::Fixed(g), sz))
    } else {
        Err(CodegenError::unsupported(&format!(
            "inline asm register `{raw}`"
        )))
    }
}

pub(super) fn parse_placeholder(s: &str) -> Option<(usize, Option<char>)> {
    let inner = s
        .strip_prefix("${")
        .or_else(|| s.strip_prefix('{'))?
        .strip_suffix('}')?;
    if let Some((idx_s, mod_s)) = inner.split_once(':') {
        let idx = idx_s.parse::<usize>().ok()?;
        let mut chars = mod_s.chars();
        let m = chars.next()?;
        if chars.next().is_some() {
            return None;
        }
        Some((idx, Some(m)))
    } else {
        let idx = inner.parse::<usize>().ok()?;
        Some((idx, None))
    }
}

fn apply_modifier(default_size: GprSize, modifier: Option<char>) -> Result<GprSize, CodegenError> {
    match modifier {
        None => Ok(default_size),
        Some('r' | 'q') => Ok(GprSize::B64),
        Some('e' | 'k') => Ok(GprSize::B32),
        Some('x' | 'w') => Ok(GprSize::B16),
        Some('l' | 'b') => Ok(GprSize::B8),
        Some(other) => Err(CodegenError::unsupported(&format!(
            "inline asm template modifier `:{other}`"
        ))),
    }
}

fn apply_vec_modifier(
    default_width: VecWidth,
    modifier: Option<char>,
) -> Result<VecWidth, CodegenError> {
    match modifier {
        None | Some('v') => Ok(default_width),
        Some('x') => Ok(VecWidth::V128),
        Some('y') => Ok(VecWidth::V256),
        Some('z') => Ok(VecWidth::V512),
        Some(other) => Err(CodegenError::unsupported(&format!(
            "inline asm vector template modifier `:{other}`"
        ))),
    }
}

fn parse_vec_reg_token(raw: &str, att_syntax: bool) -> Option<(AsmVecRegRef, VecWidth)> {
    let s = raw.trim();
    let name = if att_syntax {
        s.strip_prefix("%%")
            .or_else(|| s.strip_prefix('%'))
            .unwrap_or(s)
    } else {
        s
    };
    let lower = name.to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix("xmm")
        && let Ok(n) = rest.parse::<u8>()
        && n < 32
    {
        return Some((AsmVecRegRef::Fixed(VecReg::new(n)), VecWidth::V128));
    }
    if let Some(rest) = lower.strip_prefix("ymm")
        && let Ok(n) = rest.parse::<u8>()
        && n < 32
    {
        return Some((AsmVecRegRef::Fixed(VecReg::new(n)), VecWidth::V256));
    }
    if let Some(rest) = lower.strip_prefix("zmm")
        && let Ok(n) = rest.parse::<u8>()
        && n < 32
    {
        return Some((AsmVecRegRef::Fixed(VecReg::new(n)), VecWidth::V512));
    }
    None
}

pub(super) fn parse_int_literal(raw: &str) -> Result<i64, CodegenError> {
    let s = raw.trim();
    let (neg, body) = if let Some(rest) = s.strip_prefix('-') {
        (true, rest.trim())
    } else if let Some(rest) = s.strip_prefix('+') {
        (false, rest.trim())
    } else {
        (false, s)
    };
    let parsed: i128 = if let Some(hex) = body
        .strip_prefix("0x")
        .or_else(|| body.strip_prefix("0X"))
    {
        i128::from_str_radix(hex, 16)
    } else if let Some(bin) = body
        .strip_prefix("0b")
        .or_else(|| body.strip_prefix("0B"))
    {
        i128::from_str_radix(bin, 2)
    } else {
        body.parse::<i128>()
    }
    .map_err(|_| CodegenError::unsupported(&format!("inline asm immediate `{raw}`")))?;
    let signed = if neg { -parsed } else { parsed };
    i64::try_from(signed)
        .or_else(|_| u64::try_from(signed).map(|u| u as i64))
        .map_err(|_| CodegenError::unsupported(&format!("inline asm immediate overflow `{raw}`")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_x86_wrapped_constraints_and_strips_block_comments() {
        assert_eq!(normalize_constraint_str("X86(xmm_reg)"), "xmm_reg");
        assert_eq!(normalize_constraint_str("x86(reg)"), "reg");
        assert_eq!(normalize_constraint_str("X86(reg_abcd)"), "reg_abcd");
        assert_eq!(normalize_constraint_str("X86(reg_byte)"), "reg_byte");
        assert_eq!(normalize_constraint_str("X86(ymm_reg)"), "ymm_reg");
        assert_eq!(normalize_constraint_str("X86(zmm_reg)"), "zmm_reg");
        assert_eq!(normalize_constraint_str("X86(%xmm0)"), "xmm0");

        let empty = parse_template("/* {0} */", false, &[], &[]).unwrap();
        assert!(empty.is_empty());

        let multi = parse_template("/* line1\n {0} */ nop /* tail */ ; pause", false, &[], &[]).unwrap();
        assert_eq!(
            multi,
            vec![AsmInst::Zero(AsmZeroOp::Nop), AsmInst::Zero(AsmZeroOp::Pause)]
        );

        let line_then_block = parse_template("// /* not a block\nnop", false, &[], &[]).unwrap();
        assert_eq!(line_then_block, vec![AsmInst::Zero(AsmZeroOp::Nop)]);

        assert!(parse_template("/* unterminated", false, &[], &[]).is_err());
    }

    #[test]
    fn parses_sse2_avx_and_fma3_vector_templates_intel_and_att() {
        let slots = [
            ArgSlot::Vec {
                op_idx: 0,
                default_width: VecWidth::V128,
            },
            ArgSlot::Vec {
                op_idx: 1,
                default_width: VecWidth::V128,
            },
            ArgSlot::Vec {
                op_idx: 2,
                default_width: VecWidth::V128,
            },
            ArgSlot::Gpr {
                op_idx: 3,
                default_size: GprSize::B32,
            },
        ];

        // compiler_builtins Intel FMA3 pattern: `vfmadd213sd ${0}, ${1}, ${2}`
        let fma_intel = parse_template("vfmadd213sd ${0}, ${1}, ${2}", false, &slots, &[]).unwrap();
        assert_eq!(
            fma_intel,
            vec![AsmInst::VecTernary {
                op: AsmVecTernOp::Fma3 {
                    opcode: 0xA9,
                    double: true,
                    scalar: true,
                },
                width: VecWidth::V128,
                dst: AsmVecRegRef::Op(0),
                src1: AsmVecRegRef::Op(1),
                src2: AsmOperand::VecReg {
                    reg: AsmVecRegRef::Op(2),
                    width: VecWidth::V128,
                },
            }]
        );

        // AT&T reverses all 3 operands: `vfmadd213sd ${2}, ${1}, ${0}` -> dst=0, src1=1, src2=2
        let fma_att = parse_template("vfmadd213sd ${2}, ${1}, ${0}", true, &slots, &[]).unwrap();
        assert_eq!(fma_att, fma_intel);

        // constant_time_eq SSE2 pattern: `pcmpeqb {0}, {1}; pmovmskb {3}, {0}`
        let ct_intel = parse_template("pcmpeqb {0}, {1}; pmovmskb {3}, {0}", false, &slots, &[]).unwrap();
        assert_eq!(
            ct_intel,
            vec![
                AsmInst::VecBinary {
                    op: AsmVecBinOp::Pcmpeqb,
                    width: VecWidth::V128,
                    dst: AsmOperand::VecReg {
                        reg: AsmVecRegRef::Op(0),
                        width: VecWidth::V128,
                    },
                    src: AsmOperand::VecReg {
                        reg: AsmVecRegRef::Op(1),
                        width: VecWidth::V128,
                    },
                },
                AsmInst::VecBinary {
                    op: AsmVecBinOp::Pmovmskb,
                    width: VecWidth::V128,
                    dst: AsmOperand::Reg {
                        reg: AsmRegRef::Op(3),
                        size: GprSize::B32,
                    },
                    src: AsmOperand::VecReg {
                        reg: AsmVecRegRef::Op(0),
                        width: VecWidth::V128,
                    },
                },
            ]
        );

        // AT&T reverses 2-operand SSE2 instructions too.
        let ct_att = parse_template("pcmpeqb {1}, {0}; pmovmskb {0}, {3}", true, &slots, &[]).unwrap();
        assert_eq!(ct_att, ct_intel);

        // Literal YMM 3-operand VEX + 2-operand VEX move & movemask.
        let avx2_insts = parse_template(
            "vpxor ymm0, ymm1, ymm2; vmovdqu ymm3, ymmword ptr [rax + 32]; vpmovmskb eax, ymm0",
            false,
            &[],
            &[],
        )
        .unwrap();
        assert_eq!(avx2_insts.len(), 3);
        assert!(matches!(
            avx2_insts[0],
            AsmInst::VecTernary {
                op: AsmVecTernOp::Vpxor,
                width: VecWidth::V256,
                ..
            }
        ));
        assert!(matches!(
            avx2_insts[2],
            AsmInst::VecBinary {
                op: AsmVecBinOp::Vpmovmskb,
                width: VecWidth::V256,
                ..
            }
        ));
    }

    #[test]
    fn parses_unary_div_idiv_mul_imul_inc_dec_bswap_intel_and_att_reg_and_mem() {
        let slots = [
            ArgSlot::Gpr {
                op_idx: 0,
                default_size: GprSize::B64,
            },
            ArgSlot::Gpr {
                op_idx: 1,
                default_size: GprSize::B32,
            },
        ];

        // compiler_builtins `u128_div_rem` pattern: `div ${0}`
        let intel = parse_template(
            "div ${0}; idiv qword ptr [${0} + 8]; mul ${1}; imul dword ptr [${0}]; inc qword ptr [${0}]; dec byte ptr [${0}]; bswap ${0}",
            false,
            &slots,
            &[],
        )
        .unwrap();
        assert_eq!(
            intel,
            vec![
                AsmInst::Unary {
                    op: AsmUnOp::Div,
                    prefixes: AsmPrefixes::default(),
                    dst: AsmOperand::Reg {
                        reg: AsmRegRef::Op(0),
                        size: GprSize::B64,
                    },
                    size: GprSize::B64,
                },
                AsmInst::Unary {
                    op: AsmUnOp::Idiv,
                    prefixes: AsmPrefixes::default(),
                    dst: AsmOperand::MemBaseDisp {
                        base: AsmRegRef::Op(0),
                        disp: 8,
                        size: Some(GprSize::B64),
                    },
                    size: GprSize::B64,
                },
                AsmInst::Unary {
                    op: AsmUnOp::Mul,
                    prefixes: AsmPrefixes::default(),
                    dst: AsmOperand::Reg {
                        reg: AsmRegRef::Op(1),
                        size: GprSize::B32,
                    },
                    size: GprSize::B32,
                },
                AsmInst::Unary {
                    op: AsmUnOp::Imul,
                    prefixes: AsmPrefixes::default(),
                    dst: AsmOperand::MemBaseDisp {
                        base: AsmRegRef::Op(0),
                        disp: 0,
                        size: Some(GprSize::B32),
                    },
                    size: GprSize::B32,
                },
                AsmInst::Unary {
                    op: AsmUnOp::Inc,
                    prefixes: AsmPrefixes::default(),
                    dst: AsmOperand::MemBaseDisp {
                        base: AsmRegRef::Op(0),
                        disp: 0,
                        size: Some(GprSize::B64),
                    },
                    size: GprSize::B64,
                },
                AsmInst::Unary {
                    op: AsmUnOp::Dec,
                    prefixes: AsmPrefixes::default(),
                    dst: AsmOperand::MemBaseDisp {
                        base: AsmRegRef::Op(0),
                        disp: 0,
                        size: Some(GprSize::B8),
                    },
                    size: GprSize::B8,
                },
                AsmInst::Unary {
                    op: AsmUnOp::Bswap,
                    prefixes: AsmPrefixes::default(),
                    dst: AsmOperand::Reg {
                        reg: AsmRegRef::Op(0),
                        size: GprSize::B64,
                    },
                    size: GprSize::B64,
                },
            ]
        );

        // AT&T syntax with explicit size suffixes (`divq`, `idivl`, `mulw`, `imulb`, `incq`, `decl`, `bswapl`)
        let att = parse_template(
            "divq ${0}; idivl 8(${0}); mulw %cx; imulb (%rsi); incq (${0}); decl %eax; bswapl ${1}",
            true,
            &slots,
            &[],
        )
        .unwrap();
        assert_eq!(att.len(), 7);
        assert_eq!(att[0], intel[0]);
        assert!(matches!(
            att[1],
            AsmInst::Unary {
                op: AsmUnOp::Idiv,
                dst: AsmOperand::MemBaseDisp {
                    base: AsmRegRef::Op(0),
                    disp: 8,
                    size: None
                },
                size: GprSize::B32,
                ..
            }
        ));
        assert!(matches!(
            att[2],
            AsmInst::Unary {
                op: AsmUnOp::Mul,
                dst: AsmOperand::Reg {
                    reg: AsmRegRef::Fixed(Gpr::Rcx),
                    size: GprSize::B16
                },
                size: GprSize::B16,
                ..
            }
        ));
        assert!(matches!(
            att[3],
            AsmInst::Unary {
                op: AsmUnOp::Imul,
                dst: AsmOperand::MemBaseDisp {
                    base: AsmRegRef::Fixed(Gpr::Rsi),
                    disp: 0,
                    size: None
                },
                size: GprSize::B8,
                ..
            }
        ));
        assert!(matches!(
            att[6],
            AsmInst::Unary {
                op: AsmUnOp::Bswap,
                size: GprSize::B32,
                ..
            }
        ));

        // Verify implicit `rax`/`rdx` reservation for 1-op div/mul (only `rax` for B8).
        let mut gprs_64 = PRegSet::empty();
        let mut vecs = 0u32;
        let mut wide = false;
        collect_literal_fixed_regs(&intel[0], &mut gprs_64, &mut vecs, &mut wide);
        assert!(gprs_64.contains(preg_gpr(Gpr::Rax)));
        assert!(gprs_64.contains(preg_gpr(Gpr::Rdx)));

        let mut gprs_8 = PRegSet::empty();
        collect_literal_fixed_regs(&att[3], &mut gprs_8, &mut vecs, &mut wide);
        assert!(gprs_8.contains(preg_gpr(Gpr::Rax)));
        assert!(!gprs_8.contains(preg_gpr(Gpr::Rdx)));
        assert!(gprs_8.contains(preg_gpr(Gpr::Rsi)));
    }

    #[test]
    fn parses_pmulhuw_sha_pclmul_and_avx2_pack_madd_templates() {
        let insts = parse_template(
            "pmulhuw xmm1, xmm2; sha256msg1 xmm1, xmm2; sha256msg2 xmm1, xmm2; \
             sha256rnds2 xmm1, xmm2, xmm0; sha1nexte xmm1, xmm2; sha1msg1 xmm1, xmm2; \
             sha1msg2 xmm1, xmm2; sha1rnds4 xmm1, xmm2, 3; pclmulqdq xmm1, xmm2, 0x11; \
             vpmulhuw ymm0, ymm1, ymm2; vpermd ymm0, ymm1, ymm2; vpmaddwd ymm0, ymm1, ymm2; \
             vpmaddubsw ymm0, ymm1, ymm2; vpsadbw ymm0, ymm1, ymm2; vpackuswb ymm0, ymm1, ymm2; \
             vpclmulqdq ymm0, ymm1, ymm2, 0x10; vpclmulqdq zmm0, zmm1, zmm2, 0x01",
            false,
            &[],
            &[],
        )
        .unwrap();
        assert_eq!(insts.len(), 17);
        assert!(matches!(insts[0], AsmInst::VecBinary { op: AsmVecBinOp::Pmulhuw, .. }));
        assert!(matches!(insts[3], AsmInst::VecBinary { op: AsmVecBinOp::Sha256rnds2, .. }));
        assert!(matches!(insts[7], AsmInst::VecBinaryImm { op: AsmVecBinImmOp::Sha1rnds4, imm: 3, .. }));
        assert!(matches!(insts[8], AsmInst::VecBinaryImm { op: AsmVecBinImmOp::Pclmulqdq, imm: 0x11, .. }));
        assert!(matches!(insts[10], AsmInst::VecTernary { op: AsmVecTernOp::Vperm { float: false }, width: VecWidth::V256, .. }));
        assert!(matches!(insts[15], AsmInst::VecTernaryImm { op: AsmVecTernImmOp::Vpclmulqdq, width: VecWidth::V256, imm: 0x10, .. }));
        assert!(matches!(insts[16], AsmInst::VecTernaryImm { op: AsmVecTernImmOp::Vpclmulqdq, width: VecWidth::V512, imm: 0x01, .. }));

        // Verify `sha256rnds2` reserves implicit `xmm0` bank.
        let mut gprs = PRegSet::empty();
        let mut vecs = 0u32;
        let mut wide = false;
        collect_literal_fixed_regs(&insts[3], &mut gprs, &mut vecs, &mut wide);
        assert_ne!(vecs & 1, 0, "sha256rnds2 must mark xmm0 bank as used");
    }

    #[test]
    fn parses_hle_prefixes_lock_ops_and_scalar_sse2_fma_templates() {
        let slots = [
            ArgSlot::Gpr {
                op_idx: 0,
                default_size: GprSize::B64,
            },
            ArgSlot::Gpr {
                op_idx: 1,
                default_size: GprSize::B64,
            },
            ArgSlot::Vec {
                op_idx: 2,
                default_width: VecWidth::V128,
            },
            ArgSlot::Vec {
                op_idx: 3,
                default_width: VecWidth::V128,
            },
            ArgSlot::Vec {
                op_idx: 4,
                default_width: VecWidth::V128,
            },
        ];

        // parking_lot HLE templates (multi-line standalone prefixes).
        let cx = parse_template("xacquire\nlock\ncmpxchg [{0}], {1}", false, &slots, &[]).unwrap();
        assert_eq!(cx.len(), 1);
        assert!(matches!(
            cx[0],
            AsmInst::Binary {
                op: AsmBinOp::Cmpxchg,
                prefixes: AsmPrefixes {
                    lock: true,
                    xacquire: true,
                    xrelease: false,
                },
                size: GprSize::B64,
                dst: AsmOperand::MemBaseDisp { base: AsmRegRef::Op(0), disp: 0, size: None },
                src: AsmOperand::Reg { reg: AsmRegRef::Op(1), size: GprSize::B64 },
            }
        ));
        let mut gprs = PRegSet::empty();
        let mut vecs = 0u32;
        let mut wide = false;
        collect_literal_fixed_regs(&cx[0], &mut gprs, &mut vecs, &mut wide);
        assert!(gprs.contains(preg_gpr(Gpr::Rax)), "cmpxchg must reserve implicit rax");

        let xa = parse_template("xrelease\nlock\nxadd [{0}], {1}", false, &slots, &[]).unwrap();
        assert_eq!(xa.len(), 1);
        assert!(matches!(
            xa[0],
            AsmInst::Binary {
                op: AsmBinOp::Xadd,
                prefixes: AsmPrefixes {
                    lock: true,
                    xacquire: false,
                    xrelease: true,
                },
                size: GprSize::B64,
                ..
            }
        ));

        // Same-line HLE + AT&T equivalents.
        let cx_inline =
            parse_template("xacquire lock cmpxchg [{0}], {1}", false, &slots, &[]).unwrap();
        assert_eq!(cx_inline, cx);
        let xa_att =
            parse_template("xrelease\nlock\nxaddb %cl, ({0})", true, &slots, &[]).unwrap();
        assert!(matches!(
            xa_att[0],
            AsmInst::Binary {
                op: AsmBinOp::Xadd,
                prefixes: AsmPrefixes { lock: true, xacquire: false, xrelease: true },
                size: GprSize::B8,
                dst: AsmOperand::MemBaseDisp { .. },
                src: AsmOperand::Reg { reg: AsmRegRef::Fixed(Gpr::Rcx), size: GprSize::B8 },
            }
        ));

        // event-listener `lock not qword ptr [{0}]` + other lockable 1-op & 2-op ops.
        let lock_un = parse_template(
            "lock not qword ptr [{0}]; lock neg dword ptr [{0}]; lock inc word ptr [{0}]; lock dec byte ptr [{0}]; lock bts qword ptr [{0}], 3; lock btr dword ptr [{0}], {1:e}; lock btc qword ptr [{0}], 7",
            false,
            &slots,
            &[],
        )
        .unwrap();
        assert_eq!(lock_un.len(), 7);
        assert!(matches!(
            lock_un[0],
            AsmInst::Unary {
                op: AsmUnOp::Not,
                prefixes: AsmPrefixes { lock: true, xacquire: false, xrelease: false },
                size: GprSize::B64,
                ..
            }
        ));
        assert!(matches!(
            lock_un[4],
            AsmInst::Binary { op: AsmBinOp::Bts, prefixes: AsmPrefixes { lock: true, .. }, .. }
        ));
        assert!(matches!(
            lock_un[5],
            AsmInst::Binary { op: AsmBinOp::Btr, prefixes: AsmPrefixes { lock: true, .. }, .. }
        ));
        assert!(matches!(
            lock_un[6],
            AsmInst::Binary { op: AsmBinOp::Btc, prefixes: AsmPrefixes { lock: true, .. }, .. }
        ));
        let lock_not_att = parse_template("lock notl ({0})", true, &slots, &[]).unwrap();
        assert!(matches!(
            lock_not_att[0],
            AsmInst::Unary { op: AsmUnOp::Not, prefixes: AsmPrefixes { lock: true, .. }, size: GprSize::B32, .. }
        ));

        // Scalar SSE2 + FMA3 + FMA4 ops used by `libm`.
        let fp = parse_template(
            "sqrtss {2}, {2}; sqrtsd {3}, {3}; addss {2}, {3}; mulsd {2}, {3}; ucomisd {2}, {3}; \
             vfmadd213ss {2}, {3}, {4}; vfmadd213sd {2}, {3}, {4}; \
             vfmaddss {2}, {2}, {3}, {4}; vfmaddsd {2}, {2}, {3}, {4}",
            false,
            &slots,
            &[],
        )
        .unwrap();
        assert_eq!(fp.len(), 9);
        assert!(matches!(fp[0], AsmInst::VecBinary { op: AsmVecBinOp::Sqrtss, width: VecWidth::V128, .. }));
        assert!(matches!(fp[1], AsmInst::VecBinary { op: AsmVecBinOp::Sqrtsd, width: VecWidth::V128, .. }));
        assert!(matches!(
            fp[5],
            AsmInst::VecTernary {
                op: AsmVecTernOp::Fma3 {
                    opcode: 0xA9,
                    double: false,
                    scalar: true
                },
                ..
            }
        ));
        assert!(matches!(
            fp[6],
            AsmInst::VecTernary {
                op: AsmVecTernOp::Fma3 {
                    opcode: 0xA9,
                    double: true,
                    scalar: true
                },
                ..
            }
        ));
        assert!(matches!(fp[7], AsmInst::VecQuaternary { opcode: 0x6A, width: VecWidth::V128, .. }));
        assert!(matches!(fp[8], AsmInst::VecQuaternary { opcode: 0x6B, width: VecWidth::V128, .. }));

        // Invalid prefix combinations must fail closed.
        assert!(parse_template("xacquire\nxrelease\ncmpxchg [{0}], {1}", false, &slots, &[]).is_err());
        assert!(parse_template("lock", false, &slots, &[]).is_err());
        assert!(parse_template("lock not {0}", false, &slots, &[]).is_err());
        assert!(parse_template("lock cmp [{0}], {1}", false, &slots, &[]).is_err());
        assert!(parse_template("lock mov [{0}], {1}", false, &slots, &[]).is_err());
        assert!(parse_template("xacquire cmpxchg [{0}], {1}", false, &slots, &[]).is_err());

        // `xchg` permits prefixes with a memory operand on either side, never reg-reg.
        assert!(parse_template("lock xchg [{0}], {1}", false, &slots, &[]).is_ok());
        assert!(parse_template("xacquire xchg {1}, [{0}]", false, &slots, &[]).is_ok());
        assert!(parse_template("xrelease xchg ({0}), %rcx", true, &slots, &[]).is_ok());
        assert!(parse_template("lock xchg {0}, {1}", false, &slots, &[]).is_err());

        // FMA4 rejects width mismatches and non-XMM scalar operands.
        let wide_slots = [
            ArgSlot::Vec {
                op_idx: 0,
                default_width: VecWidth::V256,
            },
            ArgSlot::Vec {
                op_idx: 1,
                default_width: VecWidth::V128,
            },
        ];
        assert!(parse_template("vfmaddps {0}, {0}, {1}, {1}", false, &wide_slots, &[]).is_err());
        assert!(parse_template("vfmaddss {0}, {0}, {0}, {0}", false, &wide_slots, &[]).is_err());
        assert!(parse_template("vfmaddsd {0}, {0}, {0}, {0}", false, &wide_slots, &[]).is_err());
    }

    #[test]
    fn vzeroupper_clobbers_wide_vectors_and_cmpxchg_avoids_rax_in_pick_abcd() {
        use crate::isel::ModuleInfo;
        use wz_ir::{CallingConv, FunctionMeta, ModuleBuilder, Signature};
        use crate::SymRef;
        use wz_target::{CpuFeatures, TargetSpec, X86_64Features};

        for (with_avx512, expected_zmm) in [(false, false), (true, true)] {
            let mut feats = X86_64Features::x86_64_v3();
            if with_avx512 {
                feats.avx512f = true;
            }
            let mut target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
            target.features = CpuFeatures::X86_64(feats);
            let mut mb = ModuleBuilder::new(target);
            let fid = mb.declare_function_with_meta(
                "vzu_test",
                Signature::new(vec![], vec![], CallingConv::C),
                FunctionMeta::new(target.features),
            );
            {
                let mut fb = mb.build_function(fid);
                let bb = fb.create_block();
                fb.switch_to_block(bb);
                let _ = fb.inline_asm(
                    wz_ir::AsmData {
                        template: "vzeroupper".into(),
                        operands: vec![],
                        clobbers: vec![],
                        options: wz_ir::AsmOptions {
                            nomem: true,
                            nostack: true,
                            preserves_flags: true,
                            ..wz_ir::AsmOptions::default()
                        },
                    },
                    TypeId::VOID,
                );
                fb.ret(&[]);
                fb.finish();
            }
            let m = mb.finish();
            let mi = ModuleInfo::new(&m, vec![SymRef(0)], vec![], vec![], 1);
            let lowered = crate::isel::lower_function(&mi, &m.functions[0]).unwrap();
            let clobber = lowered
                .vcode
                .insts
                .iter()
                .filter(|i| matches!(i.kind, MKind::InlineAsm(_)))
                .flat_map(|i| {
                    let s = i.ops_start as usize;
                    &lowered.vcode.ops[s..s + i.ops_len as usize]
                })
                .find_map(|op| match op {
                    Operand::CallClobberSet(set) => Some(*set),
                    _ => None,
                })
                .expect("vzeroupper must emit CallClobberSet");
            for n in 0..16u8 {
                if n == SCRATCH_VEC_IDX {
                    assert!(!clobber.contains(preg_ymm(n)));
                    assert!(!clobber.contains(preg_zmm(n)));
                } else {
                    assert!(clobber.contains(preg_ymm(n)), "missing ymm{n} clobber");
                    assert_eq!(
                        clobber.contains(preg_zmm(n)),
                        expected_zmm,
                        "unexpected zmm{n} clobber state"
                    );
                }
            }
        }

        // Verify `cmpxchg` template avoids picking `rax` for `reg_abcd`.
        let mut target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        target.features = CpuFeatures::X86_64(X86_64Features::x86_64_v3());
        let mut mb = ModuleBuilder::new(target);
        let fid = mb.declare_function_with_meta(
            "cmpxchg_abcd",
            Signature::new(vec![TypeId::PTR, TypeId::I64], vec![TypeId::I64], CallingConv::C),
            FunctionMeta::new(target.features),
        );
        {
            let mut fb = mb.build_function(fid);
            let bb = fb.create_block();
            fb.switch_to_block(bb);
            let ptr = fb.param(0);
            let newv = fb.param(1);
            let res = fb
                .inline_asm(
                    wz_ir::AsmData {
                        template: "lock cmpxchg [{0}], {1}".into(),
                        operands: vec![
                            AsmOperandKind::In {
                                constraint: "reg".into(),
                                value: ptr,
                            },
                            AsmOperandKind::In {
                                constraint: "reg_abcd".into(),
                                value: newv,
                            },
                            AsmOperandKind::LateOut {
                                constraint: "rax".into(),
                                ty: TypeId::I64,
                            },
                        ],
                        clobbers: vec![],
                        options: wz_ir::AsmOptions {
                            nostack: true,
                            ..wz_ir::AsmOptions::default()
                        },
                    },
                    TypeId::I64,
                )
                .unwrap();
            fb.ret(&[res]);
            fb.finish();
        }
        let m = mb.finish();
        let mi = ModuleInfo::new(&m, vec![SymRef(0)], vec![], vec![], 1);
        let lowered = crate::isel::lower_function(&mi, &m.functions[0]).unwrap();
        let asm_inst = lowered
            .vcode
            .insts
            .iter()
            .find(|i| matches!(i.kind, MKind::InlineAsm(_)))
            .expect("missing InlineAsm");
        let s = asm_inst.ops_start as usize;
        let fixed_uses: Vec<_> = lowered.vcode.ops[s..s + asm_inst.ops_len as usize]
            .iter()
            .filter_map(|op| match op {
                Operand::Use(_, Constraint::Fixed(p)) => Some(*p),
                _ => None,
            })
            .collect();
        assert!(
            !fixed_uses.contains(&preg_gpr(Gpr::Rax)),
            "reg_abcd must not pick rax when template contains cmpxchg: {fixed_uses:?}"
        );
    }
}
