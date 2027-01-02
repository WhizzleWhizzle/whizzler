//! Clean-room AArch64 inline assembly (`Opcode::InlineAsm`) lowering and
//! template parser (`05-wz-regalloc-and-arm64.md` §6.8).
//!
//! Zero `unsafe`. Maps `AsmOperandKind` constraints (`reg`, `vreg`, `vreg_low16`,
//! explicit `x0..x30`/`w0..w30` and `v0..v30`/`d0..d30`/`s0..s30`/`q0..q30`,
//! `Const`, `Sym`) and clobbers (`clobber_abi("C" | "aapcs64" | "system")` and
//! explicit registers) onto `wz-regalloc` constraints, parses standard AArch64
//! instruction templates, and fails closed with [`CodegenError::unsupported`]
//! on any unparsed or unsupported mnemonic or operand form.

use wz_ir::{AsmData, AsmOperandKind, GlobalRef, Inst, TypeId};
use wz_regalloc::{Constraint, Operand, PReg, PRegSet, RegClass, VReg};
use wz_target::Os;
use crate::CodegenError;
use crate::abi::{Part, type_parts};
use crate::enc::{A64Inst, Gpr, Size, SysReg, VReg as PhysVReg, materialize_imm64, try_encode};
use crate::enc::{AddSubOp, AddrMode, CarryOp, CcmpRhs, Cond, CondCmpOp, CondSelOp};
use crate::enc::{AtomicPairOp, BarrierKind, BarrierOpt, DataProc1Op, PstateField};
use crate::enc::{LdStOp, LogicImmOp, LogicOp, MemSize, PairMode, PairOp, RegExtend, Shift};
use crate::enc::{Crypto2Op, Crypto3Op, ElemSize, FpBinOp, FpMemSize, FpSize, FpTernOp, FpUnaryOp};
use crate::enc::{VArr, VecBinOp, VecIndexedOp, VecShiftOp, VecUnOp};
use crate::regs::{pv, px};
use crate::vcode::{
    AsmDataReg, AsmFpr, AsmGpr, AsmMemOff, AsmRhs, AsmStep, AsmUnOp, InlineAsmData, MKind, MemOp,
    OpList,
};
use super::Lower;
#[path = "asm_br.rs"]
pub(crate) mod asm_br;
#[cfg(test)]
#[path = "asm_branch_tests.rs"]
mod asm_branch_tests;
#[path = "asm_dataproc.rs"]
mod asm_dataproc;
#[path = "asm_forms/mod.rs"]
pub(crate) mod forms;
#[path = "asm_late.rs"]
pub(crate) mod asm_late;
#[path = "asm_vector_ops.rs"]
mod asm_vector_ops;

#[derive(Clone, Copy, Debug)]
enum ParsedConstraint {
    AnyReg(RegClass),
    VRegLow16,
    FixedGpr(PReg, Size),
    FixedVec(PReg, VecMod),
    ScratchGpr(Gpr, Size),
    ScratchVec(PhysVReg, VecMod),
}

impl ParsedConstraint {
    fn reg_class(self) -> RegClass {
        match self {
            ParsedConstraint::AnyReg(cls) => cls,
            ParsedConstraint::FixedGpr(_, _) | ParsedConstraint::ScratchGpr(_, _) => RegClass::Gpr64,
            ParsedConstraint::VRegLow16
            | ParsedConstraint::FixedVec(_, _)
            | ParsedConstraint::ScratchVec(_, _) => RegClass::Vec128,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum VecMod {
    V,
    Q,
    D,
    S,
    H,
    B,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum ArgSlot {
    Gpr { op_idx: u16, default_size: Size },
    Vec { op_idx: u16, default_mod: VecMod },
    SveZ { op_idx: u16 },
    SveP { op_idx: u16 },
    FixedGpr(Gpr, Size),
    FixedVec(PhysVReg, VecMod),
    Const(i128),
    Function(crate::enc::SymRef),
    Data(crate::enc::SymRef),
    LabelPlaceholder,
}

impl Lower<'_> {
    pub(crate) fn lower_inline_asm(&mut self, inst: &Inst) -> Result<(), CodegenError> {
        let asm: AsmData = self
            .f
            .aux_asm
            .get(inst.aux as usize)
            .cloned()
            .ok_or_else(|| CodegenError::new("wz-arm64: invalid InlineAsm index".into()))?;
        let os = self.mi.m.target.os;

        let parsed_clobs = asm_late::parse_arm64_clobbers(
            &asm.clobbers, os, self.call_clobber_set(), "inline asm",
        )?;
        let (literal_gprs, literal_vecs) = asm_late::collect_template_literal_regs(&asm.template, os);
        let mut explicit_fixed_gprs = PRegSet::empty();
        let mut explicit_fixed_vecs = PRegSet::empty();
        let mut fixed_vecs_used = PRegSet::empty();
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
                match parse_constraint(c, os) {
                    Ok(ParsedConstraint::FixedGpr(p, _)) => { explicit_fixed_gprs.insert(p); }
                    Ok(ParsedConstraint::FixedVec(p, _)) => { explicit_fixed_vecs.insert(p); fixed_vecs_used.insert(p); }
                    _ => {}
                }
            }
        }
        let in_low16_avoid = parsed_clobs.early_clobber_vecs.union(literal_vecs);
        let out_low16_avoid = parsed_clobs.explicit_clobber_vecs.union(in_low16_avoid);
        let mut pre_steps: Vec<AsmStep> = Vec::new();
        let mut post_steps: Vec<AsmStep> = Vec::new();

        let pick_vreg_low16 = |used: &mut PRegSet, exclude: PRegSet| -> Result<PReg, CodegenError> {
            // Prefer caller-saved v0..=v7 first, then v8..=v15.
            for n in 0..16u8 {
                let p = pv(n);
                if !used.contains(p) && !exclude.contains(p) {
                    used.insert(p);
                    return Ok(p);
                }
            }
            Err(CodegenError::unsupported(
                "inline asm exhausted available `vreg_low16` registers",
            ))
        };

        let mut o = OpList::default();
        let mut arg_slots: Vec<ArgSlot> = Vec::with_capacity(asm.operands.len());
        let mut out_vregs: Vec<(VReg, TypeId)> = Vec::new();

        for op in &asm.operands {
            match op {
                AsmOperandKind::In { constraint, value } => {
                    let parsed = parse_constraint(constraint, os)?;
                    let expected_class = parsed.reg_class();
                    let in_v = self.asm_in_vreg(*value, expected_class, constraint)?;
                    let ty = self.ty(*value);
                    let slot = match parsed {
                        ParsedConstraint::AnyReg(RegClass::Gpr64) => {
                            let idx = o.push_unbounded(Operand::Use(in_v, Constraint::AnyReg));
                            ArgSlot::Gpr {
                                op_idx: idx,
                                default_size: default_gpr_size(ty),
                            }
                        }
                        ParsedConstraint::FixedGpr(p, sz) => {
                            let idx = o.push_unbounded(Operand::Use(in_v, Constraint::Fixed(p)));
                            ArgSlot::Gpr {
                                op_idx: idx,
                                default_size: sz,
                            }
                        }
                        ParsedConstraint::AnyReg(RegClass::ScalableVec) => {
                            let idx = o.push_unbounded(Operand::Use(in_v, Constraint::AnyReg));
                            ArgSlot::SveZ { op_idx: idx }
                        }
                        ParsedConstraint::AnyReg(RegClass::Predicate) => {
                            let idx = o.push_unbounded(Operand::Use(in_v, Constraint::AnyReg));
                            ArgSlot::SveP { op_idx: idx }
                        }
                        ParsedConstraint::AnyReg(_) => {
                            let idx = o.push_unbounded(Operand::Use(in_v, Constraint::AnyReg));
                            ArgSlot::Vec { op_idx: idx, default_mod: default_vec_mod(ty) }
                        }
                        ParsedConstraint::VRegLow16 => {
                            let p = pick_vreg_low16(&mut fixed_vecs_used, in_low16_avoid)?;
                            let idx = o.push_unbounded(Operand::Use(in_v, Constraint::Fixed(p)));
                            ArgSlot::Vec { op_idx: idx, default_mod: default_vec_mod(ty) }
                        }
                        ParsedConstraint::FixedVec(p, vm) => {
                            let idx = o.push_unbounded(Operand::Use(in_v, Constraint::Fixed(p)));
                            ArgSlot::Vec { op_idx: idx, default_mod: vm }
                        }
                        ParsedConstraint::ScratchGpr(g, sz) => {
                            let idx = o.push_unbounded(Operand::Use(in_v, Constraint::AnyReg));
                            pre_steps.push(AsmStep::Mov { size: Size::X, rd: AsmGpr::Fixed(g), src: AsmRhs::Reg(AsmGpr::Op(idx)) });
                            ArgSlot::FixedGpr(g, sz)
                        }
                        ParsedConstraint::ScratchVec(v, vm) => {
                            let idx = o.push_unbounded(Operand::Use(in_v, Constraint::AnyReg));
                            pre_steps.push(AsmStep::VMov { rd: AsmFpr::Fixed(v), rn: AsmFpr::Op(idx) });
                            ArgSlot::FixedVec(v, vm)
                        }
                    };
                    arg_slots.push(slot);
                }
                AsmOperandKind::Out { constraint, ty }
                | AsmOperandKind::LateOut { constraint, ty } => {
                    let is_late = matches!(op, AsmOperandKind::LateOut { .. });
                    let parsed = parse_constraint(constraint, os)?;
                    check_asm_out_type(*ty, parsed.reg_class(), constraint)?;
                    let (class, c, default_size, default_vm) = match parsed {
                        ParsedConstraint::AnyReg(cls) => (cls, Constraint::AnyReg, default_gpr_size(*ty), default_vec_mod(*ty)),
                        ParsedConstraint::VRegLow16 => {
                            let p = pick_vreg_low16(&mut fixed_vecs_used, out_low16_avoid)?;
                            (RegClass::Vec128, Constraint::Fixed(p), Size::X, default_vec_mod(*ty))
                        }
                        ParsedConstraint::FixedGpr(p, sz) => (RegClass::Gpr64, Constraint::Fixed(p), sz, VecMod::D),
                        ParsedConstraint::FixedVec(p, vm) => (RegClass::Vec128, Constraint::Fixed(p), Size::X, vm),
                        ParsedConstraint::ScratchGpr(_, sz) => (RegClass::Gpr64, Constraint::AnyReg, sz, VecMod::D),
                        ParsedConstraint::ScratchVec(_, vm) => (RegClass::Vec128, Constraint::AnyReg, Size::X, vm),
                    };
                    let out_v = self.vc.new_vreg(class);
                    let oper = if is_late { Operand::Def(out_v, c) } else { Operand::EarlyClobber(out_v, c) };
                    let idx = o.push_unbounded(oper);
                    if *ty != TypeId::VOID { out_vregs.push((out_v, *ty)); }
                    match parsed {
                        ParsedConstraint::ScratchGpr(g, sz) => {
                            post_steps.push(AsmStep::Mov { size: Size::X, rd: AsmGpr::Op(idx), src: AsmRhs::Reg(AsmGpr::Fixed(g)) });
                            arg_slots.push(ArgSlot::FixedGpr(g, sz));
                        }
                        ParsedConstraint::ScratchVec(v, vm) => {
                            post_steps.push(AsmStep::VMov { rd: AsmFpr::Op(idx), rn: AsmFpr::Fixed(v) });
                            arg_slots.push(ArgSlot::FixedVec(v, vm));
                        }
                        _ if class == RegClass::Gpr64 => arg_slots.push(ArgSlot::Gpr { op_idx: idx, default_size }),
                        _ if class == RegClass::ScalableVec => arg_slots.push(ArgSlot::SveZ { op_idx: idx }),
                        _ if class == RegClass::Predicate => arg_slots.push(ArgSlot::SveP { op_idx: idx }),
                        _ => arg_slots.push(ArgSlot::Vec { op_idx: idx, default_mod: default_vm }),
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
                    let is_late = matches!(op, AsmOperandKind::InLateOut { .. });
                    let parsed = parse_constraint(constraint, os)?;
                    let expected_class = parsed.reg_class();
                    let in_v = self.asm_in_vreg(*in_value, expected_class, constraint)?;
                    check_asm_out_type(*out_ty, expected_class, constraint)?;
                    let slot_ty = if *out_ty == TypeId::VOID {
                        self.ty(*in_value)
                    } else {
                        *out_ty
                    };
                    let (class, use_c, default_size, default_vm) = match parsed {
                        ParsedConstraint::AnyReg(cls) => (cls, Constraint::AnyReg, default_gpr_size(slot_ty), default_vec_mod(slot_ty)),
                        ParsedConstraint::VRegLow16 => {
                            let p = pick_vreg_low16(&mut fixed_vecs_used, out_low16_avoid)?;
                            (RegClass::Vec128, Constraint::Fixed(p), Size::X, default_vec_mod(slot_ty))
                        }
                        ParsedConstraint::FixedGpr(p, sz) => (RegClass::Gpr64, Constraint::Fixed(p), sz, VecMod::D),
                        ParsedConstraint::FixedVec(p, vm) => (RegClass::Vec128, Constraint::Fixed(p), Size::X, vm),
                        ParsedConstraint::ScratchGpr(_, sz) => (RegClass::Gpr64, Constraint::AnyReg, sz, VecMod::D),
                        ParsedConstraint::ScratchVec(_, vm) => (RegClass::Vec128, Constraint::AnyReg, Size::X, vm),
                    };
                    let effective_in = if is_late { in_v } else { let copy_v = self.vc.new_vreg(class); self.mov(copy_v, in_v); copy_v };
                    let out_v = self.vc.new_vreg(class);
                    let use_idx = o.push_unbounded(Operand::Use(effective_in, use_c));
                    let def_c = match use_c { Constraint::Fixed(p) => Constraint::Fixed(p), _ => Constraint::Tied(usize::from(use_idx)) };
                    o.push_unbounded(Operand::Def(out_v, def_c));
                    if *out_ty != TypeId::VOID { out_vregs.push((out_v, *out_ty)); }
                    match parsed {
                        ParsedConstraint::ScratchGpr(g, sz) => {
                            pre_steps.push(AsmStep::Mov { size: Size::X, rd: AsmGpr::Fixed(g), src: AsmRhs::Reg(AsmGpr::Op(use_idx)) });
                            post_steps.push(AsmStep::Mov { size: Size::X, rd: AsmGpr::Op(use_idx), src: AsmRhs::Reg(AsmGpr::Fixed(g)) });
                            arg_slots.push(ArgSlot::FixedGpr(g, sz));
                        }
                        ParsedConstraint::ScratchVec(v, vm) => {
                            pre_steps.push(AsmStep::VMov { rd: AsmFpr::Fixed(v), rn: AsmFpr::Op(use_idx) });
                            post_steps.push(AsmStep::VMov { rd: AsmFpr::Op(use_idx), rn: AsmFpr::Fixed(v) });
                            arg_slots.push(ArgSlot::FixedVec(v, vm));
                        }
                        _ if class == RegClass::Gpr64 => arg_slots.push(ArgSlot::Gpr { op_idx: use_idx, default_size }),
                        _ if class == RegClass::ScalableVec => arg_slots.push(ArgSlot::SveZ { op_idx: use_idx }),
                        _ if class == RegClass::Predicate => arg_slots.push(ArgSlot::SveP { op_idx: use_idx }),
                        _ => arg_slots.push(ArgSlot::Vec { op_idx: use_idx, default_mod: default_vm }),
                    }
                }
                AsmOperandKind::Const(val) => arg_slots.push(ArgSlot::Const(*val)),
                AsmOperandKind::Label(_) => return Err(CodegenError::unsupported("inline asm label operand (asm_goto)")),
                AsmOperandKind::Sym(gref) => arg_slots.push(match *gref {
                    GlobalRef::Func(id) => ArgSlot::Function(*self.mi.func_syms.get(id.index())
                        .ok_or_else(|| CodegenError::new("wz-arm64: inline asm references invalid FuncId".into()))?),
                    GlobalRef::Data(id) => ArgSlot::Data(*self.mi.data_syms.get(id.index())
                        .ok_or_else(|| CodegenError::new("wz-arm64: inline asm references invalid DataId".into()))?),
                }),
            }
        }

        asm_late::append_early_clobber_guards(
            &mut self.vc, &mut o, os,
            parsed_clobs.early_clobber_gprs, parsed_clobs.early_clobber_vecs,
            literal_gprs, literal_vecs, explicit_fixed_gprs, explicit_fixed_vecs,
        );
        if !parsed_clobs.clobber_set.is_empty() {
            o.clobbers = Some(parsed_clobs.clobber_set);
        }

        let sym_lookup = |name: &str| asm_late::resolve_module_sym(self.mi, name);
        let (mut steps, label_count) = parse_template_with_syms(&asm.template, &arg_slots, &sym_lookup)?;
        for step in &steps {
            asm_late::validate_arm64_asm_step(step, &o)?;
        }
        let touches_lr = asm_late::steps_or_clobbers_touch_lr(&steps, &asm.clobbers);
        if !pre_steps.is_empty() || !post_steps.is_empty() {
            pre_steps.extend(steps);
            pre_steps.extend(post_steps);
            steps = pre_steps;
        }
        self.emit(
            MKind::InlineAsm(Box::new(InlineAsmData {
                steps,
                label_count,
                pure_asm: asm.options.pure_asm,
                nomem: asm.options.nomem,
                may_unwind: asm.options.may_unwind,
                noreturn: asm.options.noreturn,
            })),
            o,
        );
        if touches_lr && let Some(last) = self.vc.insts.last_mut() {
            last.is_call = true;
        }
        if super::inline_asm_may_clobber_vec(&asm) {
            self.block_vconst_cache.clear();
            self.fconst_hoist.block_fconst_cache.clear();
        }
        if inst.result.is_valid() {
            let ty = self.ty(inst.result);
            if ty == TypeId::TOKEN {
                if out_vregs.len() < 2 {
                    return Err(CodegenError::new(format!(
                        "wz-arm64: token inline asm requires >= 2 outputs, found {}",
                        out_vregs.len()
                    )));
                }
                // Canonicalize outputs (including GPR<->Vec bitcasts and narrow integer zext).
                let mut canon = Vec::with_capacity(out_vregs.len());
                for (v, out_ty) in out_vregs {
                    canon.push(self.canon_asm_out(v, out_ty));
                }
                self.multi_results.insert(inst.result, canon);
            } else {
                let parts = type_parts(ty)?;
                if parts.len() != out_vregs.len() {
                    return Err(CodegenError::new(format!(
                        "wz-arm64: inline asm output count {} does not match result type {ty}",
                        out_vregs.len()
                    )));
                }
                if !out_vregs.is_empty() {
                    // Canonicalize outputs (both single- and multi-output).
                    let mut canon = Vec::with_capacity(out_vregs.len());
                    for (v, out_ty) in out_vregs {
                        canon.push(self.canon_asm_out(v, out_ty));
                    }
                    self.set(inst.result, canon);
                }
            }
        }

        Ok(())
    }

    fn canon_asm_out(&mut self, v: VReg, out_ty: TypeId) -> VReg {
        let actual_cls = self.vc.classes[v.index()];
        match (actual_cls, out_ty) {
            (RegClass::Vec128, TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::PTR) => {
                let (size, int_size) = if matches!(out_ty, TypeId::I64 | TypeId::PTR) {
                    (FpSize::D, Size::X)
                } else {
                    (FpSize::S, Size::W)
                };
                let g = self.new_g();
                self.real(|o| A64Inst::FmovToGpr {
                    size,
                    int_size,
                    rd: o.dg(g),
                    rn: o.uv(v),
                });
                match super::int_bits(out_ty) {
                    Some(bits) if bits < 32 => self.zext_from(g, bits),
                    _ => g,
                }
            }
            (RegClass::Gpr64, TypeId::F16 | TypeId::F32 | TypeId::F64) => {
                let (size, int_size) = if out_ty == TypeId::F64 { (FpSize::D, Size::X) } else { (FpSize::S, Size::W) };
                let fv = self.new_f();
                self.real(|o| A64Inst::FmovFromGpr { size, int_size, rd: o.dv(fv), rn: o.ug(v) });
                fv
            }
            _ => match super::int_bits(out_ty) {
                Some(bits) if bits < 64 => self.zext_from(v, bits),
                _ => v,
            },
        }
    }

    fn asm_in_vreg(
        &mut self,
        value: wz_ir::ValueId,
        expected_class: RegClass,
        constraint: &str,
    ) -> Result<VReg, CodegenError> {
        let regs = self.regs(value)?;
        if regs.len() != 1 {
            return Err(CodegenError::unsupported(&format!(
                "inline asm multi-register input of type {}",
                self.ty(value)
            )));
        }
        let v = regs[0];
        let actual_class = self.vc.classes[v.index()];
        if actual_class == expected_class {
            return Ok(v);
        }
        let ty = self.ty(value);
        if actual_class == RegClass::Gpr64
            && expected_class == RegClass::Vec128
            && matches!(
                ty,
                TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::PTR
            )
        {
            let (size, int_size) = if matches!(ty, TypeId::I64 | TypeId::PTR) {
                (FpSize::D, Size::X)
            } else {
                (FpSize::S, Size::W)
            };
            let fv = self.new_f();
            self.real(|o| A64Inst::FmovFromGpr {
                size,
                int_size,
                rd: o.dv(fv),
                rn: o.ug(v),
            });
            return Ok(fv);
        }
        if actual_class == RegClass::Vec128
            && expected_class == RegClass::Gpr64
            && matches!(ty, TypeId::F16 | TypeId::F32 | TypeId::F64)
        {
            let (size, int_size) = if ty == TypeId::F64 { (FpSize::D, Size::X) } else { (FpSize::S, Size::W) };
            let g = self.new_g();
            self.real(|o| A64Inst::FmovToGpr { size, int_size, rd: o.dg(g), rn: o.uv(v) });
            return Ok(g);
        }
        Err(CodegenError::unsupported(&format!(
            "inline asm input register class mismatch for constraint `{constraint}` and type {ty}"
        )))
    }
}

fn check_asm_out_type(
    ty: TypeId,
    expected_class: RegClass,
    constraint: &str,
) -> Result<(), CodegenError> {
    if ty == TypeId::VOID {
        return Ok(());
    }
    let parts = type_parts(ty)?;
    if parts.len() != 1 {
        return Err(CodegenError::unsupported(&format!(
            "inline asm multi-register output of type {ty}"
        )));
    }
    let actual_class = match parts[0] {
        Part::Gpr => RegClass::Gpr64,
        Part::Fp(_) | Part::Vec => RegClass::Vec128,
        Part::ScalableVec => RegClass::ScalableVec, Part::Predicate => RegClass::Predicate,
    };
    if actual_class != expected_class {
        let convertible = (actual_class == RegClass::Gpr64
            && expected_class == RegClass::Vec128
            && matches!(ty, TypeId::I8 | TypeId::I16 | TypeId::I32 | TypeId::I64 | TypeId::PTR))
            || (actual_class == RegClass::Vec128
                && expected_class == RegClass::Gpr64
                && matches!(ty, TypeId::F16 | TypeId::F32 | TypeId::F64));
        if !convertible {
            return Err(CodegenError::unsupported(&format!(
                "inline asm output register class mismatch for constraint `{constraint}` and type {ty}"
            )));
        }
    }
    Ok(())
}

fn default_gpr_size(ty: TypeId) -> Size {
    match ty {
        TypeId::I1 | TypeId::I8 | TypeId::I16 | TypeId::I32 => Size::W,
        _ => Size::X,
    }
}

fn default_vec_mod(ty: TypeId) -> VecMod {
    match ty {
        TypeId::I1 | TypeId::I8 => VecMod::B,
        TypeId::F16 | TypeId::I16 => VecMod::H,
        TypeId::F32 | TypeId::I32 => VecMod::S,
        TypeId::F64 | TypeId::I64 | TypeId::PTR => VecMod::D,
        _ => VecMod::Q,
    }
}

fn is_allocatable_gpr(n: u8, os: Os) -> bool {
    match n {
        0..=15 | 19..=28 => true,
        18 => os == Os::Linux,
        _ => false,
    }
}

fn parse_gpr_reg_name(s: &str) -> Option<(u8, Size)> {
    match s {
        "fp" => return Some((29, Size::X)),
        "lr" => return Some((30, Size::X)),
        _ => {}
    }
    let (sz, rest) = match s.as_bytes().first()? {
        b'x' => (Size::X, &s[1..]),
        b'w' => (Size::W, &s[1..]),
        _ => return None,
    };
    let n: u8 = rest.parse().ok()?;
    (n <= 30).then_some((n, sz))
}

fn parse_vec_reg_name(s: &str) -> Option<(u8, VecMod)> {
    let (vm, rest) = match s.as_bytes().first()? {
        b'v' => (VecMod::V, &s[1..]),
        b'q' => (VecMod::Q, &s[1..]),
        b'd' => (VecMod::D, &s[1..]),
        b's' => (VecMod::S, &s[1..]),
        b'h' => (VecMod::H, &s[1..]),
        b'b' => (VecMod::B, &s[1..]),
        _ => return None,
    };
    let n: u8 = rest.parse().ok()?;
    (n <= 31).then_some((n, vm))
}

fn parse_constraint(raw: &str, os: Os) -> Result<ParsedConstraint, CodegenError> {
    let owned = raw.trim().to_ascii_lowercase();
    let norm = owned
        .strip_prefix("aarch64(")
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(owned.as_str())
        .trim();
    match norm {
        "reg" => return Ok(ParsedConstraint::AnyReg(RegClass::Gpr64)),
        "vreg" => return Ok(ParsedConstraint::AnyReg(RegClass::Vec128)),
        "vreg_low16" => return Ok(ParsedConstraint::VRegLow16),
        _ => {}
    }
    if let Some((n, sz)) = parse_gpr_reg_name(norm) {
        if matches!(n, 16 | 17) {
            return Ok(ParsedConstraint::ScratchGpr(Gpr::new(n), sz));
        }
        if !is_allocatable_gpr(n, os) {
            return Err(CodegenError::unsupported(&format!(
                "inline asm reserved GPR constraint `{raw}`"
            )));
        }
        return Ok(ParsedConstraint::FixedGpr(px(n), sz));
    }
    if let Some((n, vm)) = parse_vec_reg_name(norm) {
        if n == 31 {
            return Ok(ParsedConstraint::ScratchVec(PhysVReg::new(31), vm));
        }
        return Ok(ParsedConstraint::FixedVec(pv(n), vm));
    }
    Err(CodegenError::unsupported(&format!(
        "inline asm constraint `{raw}`"
    )))
}

// ---------------------------------------------------------------- template parser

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
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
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

#[derive(Debug, PartialEq)]
enum AsmLabelTarget {
    Numeric(u32, bool),
    Named(String),
}

#[derive(Debug, PartialEq)]
enum ParsedStmt {
    Step(AsmStep),
    Branch { cond: Option<Cond>, target: AsmLabelTarget },
    Bl { target: AsmLabelTarget },
    Cbz { size: Size, nonzero: bool, rt: AsmGpr, target: AsmLabelTarget },
    Adr { rd: AsmGpr, target: AsmLabelTarget },
}

fn parse_label_target(tok: &str) -> Result<AsmLabelTarget, CodegenError> {
    let t = tok.trim();
    if let Some(d) = t.strip_suffix('b').or_else(|| t.strip_suffix('B'))
        && !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())
        && let Ok(num) = d.parse::<u32>()
    {
        return Ok(AsmLabelTarget::Numeric(num, false));
    }
    if let Some(d) = t.strip_suffix('f').or_else(|| t.strip_suffix('F'))
        && !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())
        && let Ok(num) = d.parse::<u32>()
    {
        return Ok(AsmLabelTarget::Numeric(num, true));
    }
    if let Some(name) = asm_late::parse_named_label_ref(t) {
        return Ok(AsmLabelTarget::Named(name));
    }
    Err(CodegenError::unsupported(&format!("inline asm branch target `{tok}`")))
}

#[cfg(test)]
fn parse_template(template: &str, slots: &[ArgSlot]) -> Result<(Vec<AsmStep>, u32), CodegenError> {
    parse_template_with_syms(template, slots, &|_| None)
}

fn parse_template_with_syms(
    template: &str,
    slots: &[ArgSlot],
    sym_lookup: &dyn Fn(&str) -> Option<crate::enc::SymRef>,
) -> Result<(Vec<AsmStep>, u32), CodegenError> {
    let cleaned = strip_asm_comments(template)?;
    let mut steps = Vec::new();
    let mut label_count = 0u32;
    let mut defined_labels: Vec<(u32, usize, u32)> = Vec::new();
    let mut named_labels: Vec<(String, u32)> = Vec::new();
    let mut pending_branches: Vec<(usize, AsmLabelTarget)> = Vec::new();

    for raw_stmt in cleaned.split(['\n', ';']) {
        let mut stmt = raw_stmt.trim();
        while let Some((lbl, rest)) = asm_late::strip_any_leading_label(stmt) {
            let slot = label_count;
            label_count += 1;
            if let Ok(num) = lbl.parse::<u32>() {
                defined_labels.push((num, steps.len(), slot));
            } else {
                named_labels.push((lbl, slot));
            }
            steps.push(AsmStep::Label(slot));
            stmt = rest.trim();
        }
        if stmt.is_empty() || stmt.starts_with('#') {
            continue;
        }
        let mut head = stmt.splitn(2, |c: char| c.is_ascii_whitespace());
        let first = head.next().unwrap_or("");
        if first.eq_ignore_ascii_case(".arch_extension") {
            let ext = head.next().unwrap_or("").trim();
            if !ext.is_empty()
                && ext
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            {
                continue;
            }
            return Err(CodegenError::unsupported(&format!(
                "inline asm directive `{stmt}`"
            )));
        }
        if first.len() > 5
            && first[..5].eq_ignore_ascii_case(".cfi_")
            && matches!(
                first.to_ascii_lowercase().as_str(),
                ".cfi_startproc"
                    | ".cfi_endproc"
                    | ".cfi_def_cfa"
                    | ".cfi_def_cfa_offset"
                    | ".cfi_def_cfa_register"
                    | ".cfi_offset"
                    | ".cfi_restore"
                    | ".cfi_rel_offset"
                    | ".cfi_adjust_cfa_offset"
                    | ".cfi_escape"
                    | ".cfi_remember_state"
                    | ".cfi_restore_state"
                    | ".cfi_undefined"
                    | ".cfi_same_value"
            )
        {
            continue;
        }
        match parse_statement_with_syms(stmt, slots, sym_lookup)? {
            ParsedStmt::Step(step) => { validate_asm_step(&step, stmt)?; steps.push(step); }
            ParsedStmt::Branch { cond, target } => {
                let step = AsmStep::Branch { cond, label_slot: 0 };
                validate_asm_step(&step, stmt)?;
                pending_branches.push((steps.len(), target));
                steps.push(step);
            }
            ParsedStmt::Bl { target } => {
                let step = AsmStep::Bl { label_slot: 0 };
                validate_asm_step(&step, stmt)?;
                pending_branches.push((steps.len(), target));
                steps.push(step);
            }
            ParsedStmt::Cbz { size, nonzero, rt, target } => {
                let step = AsmStep::Cbz { size, nonzero, rt, label_slot: 0 };
                validate_asm_step(&step, stmt)?;
                pending_branches.push((steps.len(), target));
                steps.push(step);
            }
            ParsedStmt::Adr { rd, target } => {
                let step = AsmStep::Adr { rd, label_slot: 0 };
                validate_asm_step(&step, stmt)?;
                pending_branches.push((steps.len(), target));
                steps.push(step);
            }
        }
    }

    for (step_idx, target) in pending_branches {
        let slot = match target {
            AsmLabelTarget::Numeric(label_num, forward) => {
                let found = if forward {
                    defined_labels.iter().find(|&&(num, pos, _)| num == label_num && pos > step_idx).map(|&(_, _, s)| s)
                } else {
                    defined_labels.iter().rev().find(|&&(num, pos, _)| num == label_num && pos < step_idx).map(|&(_, _, s)| s)
                };
                found.ok_or_else(|| CodegenError::unsupported(&format!("inline asm undefined numeric label `{label_num}{}`", if forward { 'f' } else { 'b' })))?
            }
            AsmLabelTarget::Named(ref name) => {
                if let Some(&(_, s)) = named_labels.iter().find(|(n, _)| n == name) {
                    s
                } else if let Some(sym) = sym_lookup(name) {
                    match steps[step_idx] {
                        AsmStep::Bl { .. } => { steps[step_idx] = AsmStep::CallSym(sym); continue; }
                        AsmStep::Branch { cond: None, .. } => { steps[step_idx] = AsmStep::BranchSym(sym); continue; }
                        _ => return Err(CodegenError::unsupported(&format!("inline asm undefined label `{name}`"))),
                    }
                } else {
                    return Err(CodegenError::unsupported(&format!("inline asm undefined label `{name}`")));
                }
            }
        };
        match &mut steps[step_idx] {
            AsmStep::Branch { label_slot, .. } | AsmStep::Bl { label_slot } | AsmStep::Cbz { label_slot, .. } | AsmStep::Adr { label_slot, .. } => *label_slot = slot,
            _ => unreachable!(),
        }
    }

    Ok((steps, label_count))
}

/// Splits an operand list on top-level commas (not inside `[...]`).
fn split_operands(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        match ch {
            '[' => depth += 1,
            ']' => depth -= 1,
            ',' if depth == 0 => {
                let part = s[start..i].trim();
                if !part.is_empty() {
                    out.push(part);
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn parse_statement(stmt: &str, slots: &[ArgSlot]) -> Result<ParsedStmt, CodegenError> {
    parse_statement_with_syms(stmt, slots, &|_| None)
}

fn parse_statement_with_syms(
    stmt: &str,
    slots: &[ArgSlot],
    sym_lookup: &dyn Fn(&str) -> Option<crate::enc::SymRef>,
) -> Result<ParsedStmt, CodegenError> {
    parse_statement_base(stmt, slots)
        .or_else(|e| {
            let mut s = stmt.splitn(2, |c: char| c.is_ascii_whitespace());
            let mn = s.next().unwrap_or("").to_ascii_lowercase();
            let rest = s.next().unwrap_or("").trim();
            let ops = if rest.is_empty() { Vec::new() } else { split_operands(rest) };
            let e = match super::asm_neon_ext::try_parse_ext(&mn, &ops, slots) {
                Some(Ok(step)) => return Ok(ParsedStmt::Step(step)),
                Some(Err(err)) => err,
                None => e,
            };
            if let Some(res) = asm_late::try_parse_sym_page_op(&mn, &ops, slots, sym_lookup) {
                return res.map(ParsedStmt::Step);
            }
            forms::step(&mn, &ops)
                .or_else(|| asm_late::try_parse_deferred(&mn, &ops, slots))
                .map(ParsedStmt::Step)
                .ok_or(e)
        })
        .and_then(|ps| {
            if let ParsedStmt::Step(ref step) = ps {
                validate_asm_step(step, stmt)?;
            }
            Ok(ps)
        })
}

fn parse_statement_base(stmt: &str, slots: &[ArgSlot]) -> Result<ParsedStmt, CodegenError> {
    let mut split = stmt.splitn(2, |c: char| c.is_ascii_whitespace());
    let mnemonic = split.next().unwrap_or("").to_ascii_lowercase();
    let rest = split.next().unwrap_or("").trim();
    let ops = if rest.is_empty() {
        Vec::new()
    } else {
        split_operands(rest)
    };

    if matches!(mnemonic.as_str(), "b" | "bl") && ops.len() == 1 {
        let is_call = mnemonic == "bl";
        if let Some((idx, None)) = parse_placeholder(ops[0]) {
            let Some(&ArgSlot::Function(sym)) = slots.get(idx) else {
                return Err(CodegenError::unsupported("inline asm branch requires a function symbol"));
            };
            let step = if is_call { AsmStep::CallSym(sym) } else { AsmStep::BranchSym(sym) };
            return Ok(ParsedStmt::Step(step));
        }
        let target = parse_label_target(ops[0])?;
        return Ok(if is_call { ParsedStmt::Bl { target } } else { ParsedStmt::Branch { cond: None, target } });
    }
    if ops.len() == 1
        && let Some(cond_s) = mnemonic.strip_prefix("b.").or_else(|| (mnemonic.len() == 3 && mnemonic.starts_with('b')).then_some(&mnemonic[1..]))
        && let Some(cond) = parse_cond_opt(cond_s)
    {
        return Ok(ParsedStmt::Branch { cond: Some(cond), target: parse_label_target(ops[0])? });
    }
    if matches!(mnemonic.as_str(), "cbz" | "cbnz") && ops.len() == 2 {
        let (rt, size) = parse_gpr_operand(ops[0], slots)?;
        return Ok(ParsedStmt::Cbz { size, nonzero: mnemonic == "cbnz", rt, target: parse_label_target(ops[1])? });
    }
    if mnemonic == "adr" && ops.len() == 2 {
        let (rd, size) = parse_gpr_operand(ops[0], slots)?;
        if size != Size::X {
            return Err(CodegenError::unsupported("inline asm `adr` requires 64-bit destination register"));
        }
        return Ok(ParsedStmt::Adr { rd, target: parse_label_target(ops[1])? });
    }

    let step = match mnemonic.as_str() {
        ".inst" | ".word" | ".4byte" | ".long" if ops.len() == 1 => {
            let imm = parse_const_expr(ops[0], slots)?;
            let word = if let Ok(u) = u32::try_from(imm) {
                u
            } else if let Ok(s) = i32::try_from(imm) {
                s as u32
            } else {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` value `{imm:#x}` out of 32-bit range"
                )));
            };
            Ok(AsmStep::Raw(A64Inst::RawWord(word)))
        }
        // 0-operand / hint / barrier / system instructions
        "ret" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::ret())),
        "ret" if ops.len() == 1 => {
            let (rn, sz) = parse_gpr_operand(ops[0], slots)?;
            if sz != Size::X {
                return Err(CodegenError::unsupported(
                    "inline asm `ret` requires 64-bit register",
                ));
            }
            Ok(AsmStep::Ret(rn))
        }
        "br" if ops.len() == 1 => {
            let (rn, sz) = parse_gpr_operand(ops[0], slots)?;
            if sz != Size::X {
                return Err(CodegenError::unsupported(
                    "inline asm `br` requires 64-bit register",
                ));
            }
            Ok(AsmStep::Br(rn))
        }
        "blr" if ops.len() == 1 => {
            let (rn, sz) = parse_gpr_operand(ops[0], slots)?;
            if sz != Size::X {
                return Err(CodegenError::unsupported(
                    "inline asm `blr` requires 64-bit register",
                ));
            }
            Ok(AsmStep::Blr(rn))
        }
        "nop" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Nop)),
        "yield" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 1 })),
        "wfe" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 2 })),
        "wfi" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 3 })),
        "sev" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 4 })),
        "sevl" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 5 })),
        "dgh" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 6 })),
        "xpaclri" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 7 })),
        "pacia1716" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 8 })),
        "pacib1716" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 10 })),
        "autia1716" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 12 })),
        "autib1716" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 14 })),
        "esb" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 16 })),
        "psb" if ops.len() == 1 && ops[0].trim().eq_ignore_ascii_case("csync") => {
            Ok(AsmStep::Raw(A64Inst::Hint { imm: 17 }))
        }
        "tsb" if ops.len() == 1 && ops[0].trim().eq_ignore_ascii_case("csync") => {
            Ok(AsmStep::Raw(A64Inst::Hint { imm: 18 }))
        }
        "csdb" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 20 })),
        "paciaz" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 24 })),
        "paciasp" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 25 })),
        "pacibz" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 26 })),
        "pacibsp" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 27 })),
        "autiaz" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 28 })),
        "autiasp" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 29 })),
        "autibz" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 30 })),
        "autibsp" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 31 })),
        "bti" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Hint { imm: 32 })),
        "bti" if ops.len() == 1 => {
            let imm = match ops[0].trim().to_ascii_lowercase().as_str() {
                "c" => 34,
                "j" => 36,
                "jc" => 38,
                other => {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `bti` target `{other}`"
                    )));
                }
            };
            Ok(AsmStep::Raw(A64Inst::Hint { imm }))
        }
        "hint" if ops.len() == 1 => {
            let imm = parse_imm(ops[0], slots)?;
            if !(0..=127).contains(&imm) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `hint` immediate `{imm}` out of 7-bit range"
                )));
            }
            Ok(AsmStep::Raw(A64Inst::Hint { imm: imm as u8 }))
        }
        "clrex" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Clrex)),
        "isb" if ops.is_empty() || (ops.len() == 1 && ops[0].eq_ignore_ascii_case("sy")) => {
            Ok(AsmStep::Raw(A64Inst::Isb))
        }
        "sb" if ops.is_empty() => Ok(AsmStep::Raw(A64Inst::Sb)),
        "dmb" if ops.len() == 1 => {
            let opt = parse_barrier_opt(ops[0])?;
            Ok(AsmStep::Raw(A64Inst::Barrier {
                kind: BarrierKind::Dmb,
                opt,
            }))
        }
        "dsb" if ops.len() == 1 => {
            let opt = parse_barrier_opt(ops[0])?;
            Ok(AsmStep::Raw(A64Inst::Barrier {
                kind: BarrierKind::Dsb,
                opt,
            }))
        }
        "brk" if ops.len() == 1 => {
            let imm = parse_imm(ops[0], slots)?;
            let imm16 = u16::try_from(imm).map_err(|_| {
                CodegenError::unsupported(&format!("inline asm `brk` immediate `{imm}` out of u16 range"))
            })?;
            Ok(AsmStep::Raw(A64Inst::Brk { imm: imm16 }))
        }
        "svc" if ops.len() == 1 => {
            let imm = parse_imm(ops[0], slots)?;
            let imm16 = u16::try_from(imm).map_err(|_| {
                CodegenError::unsupported(&format!("inline asm `svc` immediate `{imm}` out of u16 range"))
            })?;
            Ok(AsmStep::Raw(A64Inst::Svc { imm: imm16 }))
        }
        "udf" if ops.len() == 1 => {
            let imm = parse_imm(ops[0], slots)?;
            let imm16 = u16::try_from(imm).map_err(|_| {
                CodegenError::unsupported(&format!("inline asm `udf` immediate `{imm}` out of u16 range"))
            })?;
            Ok(AsmStep::Raw(A64Inst::Udf { imm: imm16 }))
        }
        "dc" if ops.len() == 2 => {
            let (rt, sz) = parse_gpr_operand(ops[1], slots)?;
            if sz != Size::X {
                return Err(CodegenError::unsupported(
                    "inline asm `dc` requires 64-bit register",
                ));
            }
            let base_word = match ops[0].trim().to_ascii_lowercase().as_str() {
                "zva" => 0xD50B_7420u32,
                "ivac" => 0xD508_7620u32,
                "cvac" => 0xD50B_7A20u32,
                "cvau" => 0xD50B_7B20u32,
                "cvap" => 0xD50B_7C20u32,
                "cvadp" => 0xD50B_7D20u32,
                "civac" => 0xD50B_7E20u32,
                other => {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `dc` op `{other}`"
                    )));
                }
            };
            Ok(AsmStep::SysCache { base_word, rt })
        }
        "ic" if ops.len() == 2 => {
            let (rt, sz) = parse_gpr_operand(ops[1], slots)?;
            if sz != Size::X {
                return Err(CodegenError::unsupported(
                    "inline asm `ic` requires 64-bit register",
                ));
            }
            let base_word = match ops[0].trim().to_ascii_lowercase().as_str() {
                "ivau" => 0xD50B_7520u32,
                other => {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `ic` op `{other}`"
                    )));
                }
            };
            Ok(AsmStep::SysCache { base_word, rt })
        }
        "mrs" if ops.len() == 2 => {
            let (rt, sz) = parse_gpr_operand(ops[0], slots)?;
            if sz != Size::X {
                return Err(CodegenError::unsupported("inline asm `mrs` requires 64-bit register"));
            }
            let reg = forms::sysreg(ops[1], false)?;
            Ok(AsmStep::Mrs { rt, reg })
        }
        "msr" if ops.len() == 2 => {
            if ops[0].trim().eq_ignore_ascii_case("dit")
                && let Ok(imm) = parse_imm(ops[1], slots)
            {
                if !(0..=15).contains(&imm) {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `msr dit` immediate `{imm}` out of 4-bit range"
                    )));
                }
                return Ok(ParsedStmt::Step(AsmStep::Raw(A64Inst::MsrImm {
                    field: PstateField::Dit,
                    imm: imm as u8,
                })));
            }
            let reg = forms::sysreg(ops[0], true)?;
            let (rt, sz) = parse_gpr_operand(ops[1], slots)?;
            if sz != Size::X {
                return Err(CodegenError::unsupported("inline asm `msr` requires 64-bit register"));
            }
            Ok(AsmStep::Msr { reg, rt })
        }
        "mov" if ops.len() == 2 => {
            if ops[0].contains('.') {
                let (rd, dst) = parse_vec_arranged_operand(ops[0], slots)?;
                let (rn, src) = parse_vec_arranged_operand(ops[1], slots)?;
                let step = match (dst, src) {
                    (VArr::B16, VArr::B16) => AsmStep::VMov { rd, rn },
                    // MOV .8b aliases ORR with Q=0, clearing the upper half even for rd == rn.
                    (VArr::B8, VArr::B8) => AsmStep::VecBin(VecBinOp::Orr, VArr::B8, rd, rn, rn),
                    _ => return Err(CodegenError::unsupported(
                        "inline asm vector `mov` requires matching 8b/16b arrangements",
                    )),
                };
                return Ok(ParsedStmt::Step(step));
            }
            let (rd, sz) = parse_gpr_operand(ops[0], slots)?;
            let src = parse_rhs(ops[1], sz, slots)?;
            // An immediate move to ZR must be a single MOVZ/MOVN instruction.
            if matches!(rd, AsmGpr::Fixed(r) if r.is_zr())
                && matches!(src, AsmRhs::Imm(_))
                && let Some(step) = forms::step(&mnemonic, &ops)
            {
                return Ok(ParsedStmt::Step(step));
            }
            Ok(AsmStep::Mov { size: sz, rd, src })
        }
        "sqdmulh" | "sqrdmulh" if ops.len() == 3 => {
            let (rd, a0) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, a1) = parse_vec_arranged_operand(ops[1], slots)?;
            if a0 != a1 || !matches!(a0, VArr::H4 | VArr::H8 | VArr::S2 | VArr::S4) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires matching 4h/8h/2s/4s arrangements"
                )));
            }
            if ops[2].contains('[') {
                let (rm, elem, idx) = parse_vec_indexed_operand(ops[2], slots)?;
                if a0.elem() != elem {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` indexed operand element mismatch"
                    )));
                }
                let op = if mnemonic == "sqdmulh" {
                    VecIndexedOp::Sqdmulh
                } else {
                    VecIndexedOp::Sqrdmulh
                };
                return Ok(ParsedStmt::Step(AsmStep::VecIndexed(
                    op, a0, rd, rn, rm, idx,
                )));
            }
            let (rm, a2) = parse_vec_arranged_operand(ops[2], slots)?;
            if a0 != a2 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires matching 4h/8h/2s/4s arrangements"
                )));
            }
            let op = if mnemonic == "sqdmulh" {
                VecBinOp::Sqdmulh
            } else {
                VecBinOp::Sqrdmulh
            };
            Ok(AsmStep::VecBin(op, a0, rd, rn, rm))
        }
        "mul" if ops.len() == 3 && ops[2].contains('[') => {
            let (rd, a0) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, a1) = parse_vec_arranged_operand(ops[1], slots)?;
            let (rm, elem, idx) = parse_vec_indexed_operand(ops[2], slots)?;
            if a0 != a1
                || !matches!(a0, VArr::H4 | VArr::H8 | VArr::S2 | VArr::S4)
                || a0.elem() != elem
            {
                return Err(CodegenError::unsupported(
                    "inline asm indexed `mul` requires matching 4h/8h/2s/4s and `.h[i]`/`.s[i]`",
                ));
            }
            Ok(AsmStep::VecIndexed(VecIndexedOp::Mul, a0, rd, rn, rm, idx))
        }
        "dup" if ops.len() == 2 && ops[1].contains('[') => {
            let (rd, a0) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, elem, idx) = parse_vec_indexed_operand(ops[1], slots)?;
            if a0.elem() != elem {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `dup` arrangement/element mismatch for `{stmt}`"
                )));
            }
            Ok(AsmStep::VecDupElem(a0, rd, rn, idx))
        }
        "umaxp" | "uminp" | "smaxp" | "sminp" | "addp" if ops.len() == 3 => {
            let (rd, a0) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, a1) = parse_vec_arranged_operand(ops[1], slots)?;
            let (rm, a2) = parse_vec_arranged_operand(ops[2], slots)?;
            let valid_arr = if mnemonic == "addp" {
                matches!(
                    a0,
                    VArr::B8 | VArr::B16 | VArr::H4 | VArr::H8 | VArr::S2 | VArr::S4 | VArr::D2
                )
            } else {
                matches!(
                    a0,
                    VArr::B8 | VArr::B16 | VArr::H4 | VArr::H8 | VArr::S2 | VArr::S4
                )
            };
            if a0 != a1 || a0 != a2 || !valid_arr {
                let allowed = if mnemonic == "addp" {
                    "8b/16b/4h/8h/2s/4s/2d"
                } else {
                    "8b/16b/4h/8h/2s/4s"
                };
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires matching {allowed} arrangements"
                )));
            }
            let op = match mnemonic.as_str() {
                "umaxp" => VecBinOp::Umaxp,
                "uminp" => VecBinOp::Uminp,
                "smaxp" => VecBinOp::Smaxp,
                "sminp" => VecBinOp::Sminp,
                _ => VecBinOp::Addp,
            };
            Ok(AsmStep::VecBin(op, a0, rd, rn, rm))
        }
        "xtn" | "sqxtn" | "uqxtn" if ops.len() == 2 => {
            let (rd, dst_arr) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, src_arr) = parse_vec_arranged_operand(ops[1], slots)?;
            let valid = matches!(
                (dst_arr, src_arr),
                (VArr::B8, VArr::H8) | (VArr::H4, VArr::S4) | (VArr::S2, VArr::D2)
            );
            if !valid {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires (8b, 8h), (4h, 4s), or (2s, 2d) arrangements"
                )));
            }
            let op = match mnemonic.as_str() {
                "xtn" => VecUnOp::Xtn,
                "sqxtn" => VecUnOp::Sqxtn,
                _ => VecUnOp::Uqxtn,
            };
            Ok(AsmStep::VecUn(op, dst_arr, rd, rn))
        }
        "xtn2" | "sqxtn2" | "uqxtn2" if ops.len() == 2 => {
            let (rd, dst_arr) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, src_arr) = parse_vec_arranged_operand(ops[1], slots)?;
            let valid = matches!(
                (dst_arr, src_arr),
                (VArr::B16, VArr::H8) | (VArr::H8, VArr::S4) | (VArr::S4, VArr::D2)
            );
            if !valid {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires (16b, 8h), (8h, 4s), or (4s, 2d) arrangements"
                )));
            }
            let op = match mnemonic.as_str() {
                "xtn2" => VecUnOp::Xtn,
                "sqxtn2" => VecUnOp::Sqxtn,
                _ => VecUnOp::Uqxtn,
            };
            Ok(AsmStep::VecUn(op, dst_arr, rd, rn))
        }
        "sshl" | "ushl" if ops.len() == 3 => {
            let (rd, a0) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, a1) = parse_vec_arranged_operand(ops[1], slots)?;
            let (rm, a2) = parse_vec_arranged_operand(ops[2], slots)?;
            let valid_arr = matches!(
                a0,
                VArr::B8 | VArr::B16 | VArr::H4 | VArr::H8 | VArr::S2 | VArr::S4 | VArr::D2
            );
            if a0 != a1 || a0 != a2 || !valid_arr {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires matching 8b/16b/4h/8h/2s/4s/2d arrangements"
                )));
            }
            let op = if mnemonic == "sshl" {
                VecBinOp::Sshl
            } else {
                VecBinOp::Ushl
            };
            Ok(AsmStep::VecBin(op, a0, rd, rn, rm))
        }
        "cmeq" if ops.len() == 3 => {
            let (rd, a0) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, a1) = parse_vec_arranged_operand(ops[1], slots)?;
            if a0 != a1 {
                return Err(CodegenError::unsupported(
                    "inline asm `cmeq` requires matching vector arrangements",
                ));
            }
            if let Ok(0) = parse_imm(ops[2], slots) {
                return Ok(ParsedStmt::Step(AsmStep::VecUn(VecUnOp::CmeqZero, a0, rd, rn)));
            }
            let (rm, a2) = parse_vec_arranged_operand(ops[2], slots)?;
            if a0 != a2 {
                return Err(CodegenError::unsupported(
                    "inline asm `cmeq` requires matching vector arrangements",
                ));
            }
            Ok(AsmStep::VecBin(VecBinOp::Cmeq, a0, rd, rn, rm))
        }
        "shrn" if ops.len() == 3 => {
            let (rd, dst_arr) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, src_arr) = parse_vec_arranged_operand(ops[1], slots)?;
            let valid = matches!(
                (dst_arr, src_arr),
                (VArr::B8, VArr::H8) | (VArr::H4, VArr::S4) | (VArr::S2, VArr::D2)
            );
            if !valid {
                return Err(CodegenError::unsupported(
                    "inline asm `shrn` requires (8b, 8h), (4h, 4s), or (2s, 2d) arrangements",
                ));
            }
            let imm = parse_imm(ops[2], slots)?;
            let max_shift = i128::from(dst_arr.elem().bits());
            if !(1..=max_shift).contains(&imm) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `shrn` shift immediate `{imm}` out of 1..={max_shift} range"
                )));
            }
            Ok(AsmStep::VecShiftImm(VecShiftOp::Shrn, dst_arr, rd, rn, imm as u8))
        }
        "uxtl" | "uxtl2" | "sxtl" | "sxtl2" if ops.len() == 2 => {
            let (rd, dst_arr) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, src_arr) = parse_vec_arranged_operand(ops[1], slots)?;
            let is_part2 = mnemonic.ends_with('2');
            let valid = if is_part2 {
                matches!(
                    (dst_arr, src_arr),
                    (VArr::H8, VArr::B16) | (VArr::S4, VArr::H8) | (VArr::D2, VArr::S4)
                )
            } else {
                matches!(
                    (dst_arr, src_arr),
                    (VArr::H8, VArr::B8) | (VArr::S4, VArr::H4) | (VArr::D2, VArr::S2)
                )
            };
            if !valid {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` invalid vector arrangements"
                )));
            }
            let op = if mnemonic.starts_with('u') {
                VecShiftOp::Ushll
            } else {
                VecShiftOp::Sshll
            };
            Ok(AsmStep::VecShiftImm(op, src_arr, rd, rn, 0))
        }
        "ushr" | "sshr" if ops.len() == 3 => {
            let (rd, a0) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, a1) = parse_vec_arranged_operand(ops[1], slots)?;
            let valid_arr = matches!(
                a0,
                VArr::B8 | VArr::B16 | VArr::H4 | VArr::H8 | VArr::S2 | VArr::S4 | VArr::D2
            );
            if a0 != a1 || !valid_arr {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires matching 8b/16b/4h/8h/2s/4s/2d arrangements"
                )));
            }
            let imm = parse_imm(ops[2], slots)?;
            let max_shift = i128::from(a0.elem().bits());
            if !(1..=max_shift).contains(&imm) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` shift immediate `{imm}` out of 1..={max_shift} range"
                )));
            }
            let op = if mnemonic == "ushr" {
                VecShiftOp::Ushr
            } else {
                VecShiftOp::Sshr
            };
            Ok(AsmStep::VecShiftImm(op, a0, rd, rn, imm as u8))
        }
        "mla" | "mls" if ops.len() == 3 => {
            let (rd, a0) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, a1) = parse_vec_arranged_operand(ops[1], slots)?;
            if ops[2].contains('[') {
                let (rm, elem, idx) = parse_vec_indexed_operand(ops[2], slots)?;
                if a0 != a1
                    || !matches!(a0, VArr::H4 | VArr::H8 | VArr::S2 | VArr::S4)
                    || a0.elem() != elem
                {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm indexed `{mnemonic}` requires matching 4h/8h/2s/4s and `.h[i]`/`.s[i]`"
                    )));
                }
                let op = if mnemonic == "mla" {
                    VecIndexedOp::Mla
                } else {
                    VecIndexedOp::Mls
                };
                return Ok(ParsedStmt::Step(AsmStep::VecIndexed(
                    op, a0, rd, rn, rm, idx,
                )));
            }
            let (rm, a2) = parse_vec_arranged_operand(ops[2], slots)?;
            let valid_arr = matches!(
                a0,
                VArr::B8 | VArr::B16 | VArr::H4 | VArr::H8 | VArr::S2 | VArr::S4
            );
            if a0 != a1 || a0 != a2 || !valid_arr {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires matching 8b/16b/4h/8h/2s/4s arrangements"
                )));
            }
            let op = if mnemonic == "mla" {
                VecBinOp::Mla
            } else {
                VecBinOp::Mls
            };
            Ok(AsmStep::VecBin(op, a0, rd, rn, rm))
        }
        "aese" | "aesd" | "aesmc" | "aesimc" if ops.len() == 2 => {
            let (rd, a0) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, a1) = parse_vec_arranged_operand(ops[1], slots)?;
            if a0 != VArr::B16 || a1 != VArr::B16 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires `.16b` arrangements"
                )));
            }
            let op = match mnemonic.as_str() {
                "aese" => Crypto2Op::Aese,
                "aesd" => Crypto2Op::Aesd,
                "aesmc" => Crypto2Op::Aesmc,
                _ => Crypto2Op::Aesimc,
            };
            Ok(AsmStep::Crypto2(op, rd, rn))
        }
        "sha1h" if ops.len() == 2 => {
            let (rd, m0) = parse_vec_operand(ops[0], slots)?;
            let (rn, m1) = parse_vec_operand(ops[1], slots)?;
            if m0 != VecMod::S || m1 != VecMod::S {
                return Err(CodegenError::unsupported(
                    "inline asm `sha1h` requires scalar `s` operands",
                ));
            }
            Ok(AsmStep::Crypto2(Crypto2Op::Sha1h, rd, rn))
        }
        "sha1su1" | "sha256su0" if ops.len() == 2 => {
            let (rd, a0) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, a1) = parse_vec_arranged_operand(ops[1], slots)?;
            if a0 != VArr::S4 || a1 != VArr::S4 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires `.4s` arrangements"
                )));
            }
            let op = if mnemonic == "sha1su1" {
                Crypto2Op::Sha1su1
            } else {
                Crypto2Op::Sha256su0
            };
            Ok(AsmStep::Crypto2(op, rd, rn))
        }
        "sha512su0" if ops.len() == 2 => {
            let (rd, a0) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, a1) = parse_vec_arranged_operand(ops[1], slots)?;
            if a0 != VArr::D2 || a1 != VArr::D2 {
                return Err(CodegenError::unsupported(
                    "inline asm `sha512su0` requires `.2d` arrangements",
                ));
            }
            Ok(AsmStep::Crypto2(Crypto2Op::Sha512su0, rd, rn))
        }
        "sha1c" | "sha1p" | "sha1m" if ops.len() == 3 => {
            let (rd, m0) = parse_vec_operand(ops[0], slots)?;
            let (rn, m1) = parse_vec_operand(ops[1], slots)?;
            let (rm, a2) = parse_vec_arranged_operand(ops[2], slots)?;
            if m0 != VecMod::Q || m1 != VecMod::S || a2 != VArr::S4 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires (q, s, v.4s) operands"
                )));
            }
            let op = match mnemonic.as_str() {
                "sha1c" => Crypto3Op::Sha1c,
                "sha1p" => Crypto3Op::Sha1p,
                _ => Crypto3Op::Sha1m,
            };
            Ok(AsmStep::Crypto3(op, rd, rn, rm))
        }
        "sha1su0" | "sha256su1" if ops.len() == 3 => {
            let (rd, a0) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, a1) = parse_vec_arranged_operand(ops[1], slots)?;
            let (rm, a2) = parse_vec_arranged_operand(ops[2], slots)?;
            if a0 != VArr::S4 || a1 != VArr::S4 || a2 != VArr::S4 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires `.4s` arrangements"
                )));
            }
            let op = if mnemonic == "sha1su0" {
                Crypto3Op::Sha1su0
            } else {
                Crypto3Op::Sha256su1
            };
            Ok(AsmStep::Crypto3(op, rd, rn, rm))
        }
        "sha256h" | "sha256h2" if ops.len() == 3 => {
            let (rd, m0) = parse_vec_operand(ops[0], slots)?;
            let (rn, m1) = parse_vec_operand(ops[1], slots)?;
            let (rm, a2) = parse_vec_arranged_operand(ops[2], slots)?;
            if m0 != VecMod::Q || m1 != VecMod::Q || a2 != VArr::S4 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires (q, q, v.4s) operands"
                )));
            }
            let op = if mnemonic == "sha256h" {
                Crypto3Op::Sha256h
            } else {
                Crypto3Op::Sha256h2
            };
            Ok(AsmStep::Crypto3(op, rd, rn, rm))
        }
        "sha512h" | "sha512h2" if ops.len() == 3 => {
            let (rd, m0) = parse_vec_operand(ops[0], slots)?;
            let (rn, m1) = parse_vec_operand(ops[1], slots)?;
            let (rm, a2) = parse_vec_arranged_operand(ops[2], slots)?;
            if m0 != VecMod::Q || m1 != VecMod::Q || a2 != VArr::D2 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires (q, q, v.2d) operands"
                )));
            }
            let op = if mnemonic == "sha512h" {
                Crypto3Op::Sha512h
            } else {
                Crypto3Op::Sha512h2
            };
            Ok(AsmStep::Crypto3(op, rd, rn, rm))
        }
        "sha512su1" if ops.len() == 3 => {
            let (rd, a0) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, a1) = parse_vec_arranged_operand(ops[1], slots)?;
            let (rm, a2) = parse_vec_arranged_operand(ops[2], slots)?;
            if a0 != VArr::D2 || a1 != VArr::D2 || a2 != VArr::D2 {
                return Err(CodegenError::unsupported(
                    "inline asm `sha512su1` requires `.2d` arrangements",
                ));
            }
            Ok(AsmStep::Crypto3(Crypto3Op::Sha512su1, rd, rn, rm))
        }
        "mvn" | "neg" | "rbit" | "rev" | "rev16" | "rev32" | "clz" if ops.len() == 2 => {
            let (rd, sz) = parse_gpr_operand(ops[0], slots)?;
            let (rn, sz2) = parse_gpr_operand(ops[1], slots)?;
            check_same_size(sz, sz2, &mnemonic)?;
            let op = match mnemonic.as_str() {
                "mvn" => AsmUnOp::Mvn,
                "neg" => AsmUnOp::Neg,
                "rbit" => AsmUnOp::Rbit,
                "rev" => AsmUnOp::Rev,
                "rev16" => AsmUnOp::Rev16,
                "rev32" => {
                    if sz != Size::X {
                        return Err(CodegenError::unsupported("inline asm `rev32` requires 64-bit register"));
                    }
                    AsmUnOp::Rev32
                }
                _ => AsmUnOp::Clz,
            };
            Ok(AsmStep::UnOp { op, size: sz, rd, rn })
        }
        _ if asm_dataproc::matches_dataproc(&mnemonic, &ops) => asm_dataproc::parse_dataproc(&mnemonic, &ops, slots),
        "movi" | "ins" | "fcmgt" | "bsl" | "zip1" | "zip2" | "ubfx" | "sdot" | "udot" => asm_vector_ops::parse(&mnemonic, &ops, slots),
        "ldr" | "str" if ops.len() == 3 => asm_vector_ops::parse(&mnemonic, &ops, slots),
        "add" | "adds" | "sub" | "subs" if ops.len() == 3 => {
            let (rd, sz) = parse_gpr_operand(ops[0], slots)?;
            let (rn, sz2) = parse_gpr_operand(ops[1], slots)?;
            check_same_size(sz, sz2, &mnemonic)?;
            let rhs = parse_rhs(ops[2], sz, slots)?;
            if let AsmRhs::Imm(v) = rhs {
                let valid = v < 4096 || ((v & 0xfff) == 0 && (v >> 12) < 4096);
                if !valid {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` immediate `{v}` out of 12-bit range"
                    )));
                }
            }
            // A stack pointer selects the extended-register encoding even
            // when the source omitted the default UXTW/UXTX modifier.
            if matches!(rhs, AsmRhs::Reg(_))
                && [rd, rn].iter().any(|r| matches!(r, AsmGpr::Fixed(g) if g.is_sp()))
                && let Some(step) = forms::step(&mnemonic, &ops)
            {
                return Ok(ParsedStmt::Step(step));
            }
            let op = match mnemonic.as_str() {
                "add" => AddSubOp::Add,
                "adds" => AddSubOp::Adds,
                "sub" => AddSubOp::Sub,
                _ => AddSubOp::Subs,
            };
            Ok(AsmStep::AddSub {
                op,
                size: sz,
                rd,
                rn,
                rhs,
            })
        }
        "and" | "ands" | "orr" | "eor" | "bic" if ops.len() == 3 => {
            if mnemonic != "ands" && ops[0].contains('.') {
                let (rd, a0) = parse_vec_arranged_operand(ops[0], slots)?;
                let (rn, a1) = parse_vec_arranged_operand(ops[1], slots)?;
                let (rm, a2) = parse_vec_arranged_operand(ops[2], slots)?;
                if a0 != a1 || a0 != a2 || !matches!(a0, VArr::B8 | VArr::B16) {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm vector `{mnemonic}` requires matching 8b/16b arrangements"
                    )));
                }
                let op = match mnemonic.as_str() {
                    "and" => VecBinOp::And,
                    "orr" => VecBinOp::Orr,
                    "eor" => VecBinOp::Eor,
                    _ => VecBinOp::Bic,
                };
                return Ok(ParsedStmt::Step(AsmStep::VecBin(op, a0, rd, rn, rm)));
            }
            let (rd, sz) = parse_gpr_operand(ops[0], slots)?;
            let (rn, sz2) = parse_gpr_operand(ops[1], slots)?;
            check_same_size(sz, sz2, &mnemonic)?;
            let rhs = parse_rhs(ops[2], sz, slots)?;
            if let AsmRhs::Imm(v) = rhs
                && (mnemonic == "bic" || crate::enc::BitmaskImm::new(v, sz).is_none())
            {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` immediate `{v:#x}` is not a valid ARM64 bitmask"
                )));
            }
            let op = match mnemonic.as_str() {
                "and" => LogicOp::And,
                "ands" => LogicOp::Ands,
                "orr" => LogicOp::Orr,
                "eor" => LogicOp::Eor,
                _ => LogicOp::Bic,
            };
            Ok(AsmStep::Logic {
                op,
                size: sz,
                rd,
                rn,
                rhs,
            })
        }
        "lsl" | "lsr" | "asr" | "ror" if ops.len() == 3 => {
            let (rd, sz) = parse_gpr_operand(ops[0], slots)?;
            let (rn, sz2) = parse_gpr_operand(ops[1], slots)?;
            check_same_size(sz, sz2, &mnemonic)?;
            let rhs = parse_rhs(ops[2], sz, slots)?;
            if let AsmRhs::Imm(v) = rhs
                && v >= u64::from(sz.bits())
            {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` shift immediate `{v}` out of range"
                )));
            }
            let shift = match mnemonic.as_str() {
                "lsl" => Shift::Lsl,
                "lsr" => Shift::Lsr,
                "asr" => Shift::Asr,
                _ => Shift::Ror,
            };
            Ok(AsmStep::Shift {
                shift,
                size: sz,
                rd,
                rn,
                rhs,
            })
        }
        "cmp" | "cmn" if ops.len() == 2 => {
            let (rn, sz) = parse_gpr_operand(ops[0], slots)?;
            let rhs = parse_rhs(ops[1], sz, slots)?;
            if let AsmRhs::Imm(v) = rhs {
                let valid = v < 4096 || ((v & 0xfff) == 0 && (v >> 12) < 4096);
                if !valid {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` immediate `{v}` out of 12-bit range"
                    )));
                }
            }
            if matches!(rn, AsmGpr::Fixed(r) if r.is_sp())
                && matches!(rhs, AsmRhs::Reg(_))
                && let Some(step) = forms::step(&mnemonic, &ops)
            {
                return Ok(ParsedStmt::Step(step));
            }
            Ok(AsmStep::Cmp {
                is_cmn: mnemonic == "cmn",
                size: sz,
                rn,
                rhs,
            })
        }
        "tst" if ops.len() == 2 => {
            let (rn, sz) = parse_gpr_operand(ops[0], slots)?;
            let rhs = parse_rhs(ops[1], sz, slots)?;
            if let AsmRhs::Imm(v) = rhs
                && crate::enc::BitmaskImm::new(v, sz).is_none()
            {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `tst` immediate `{v:#x}` is not a valid ARM64 bitmask"
                )));
            }
            Ok(AsmStep::Tst { size: sz, rn, rhs })
        }
        "ldr" | "str" | "ldrb" | "strb" | "ldrh" | "strh" | "ldrsw" if ops.len() == 2 => {
            let load = mnemonic.starts_with("ldr");
            if matches!(mnemonic.as_str(), "ldr" | "str")
                && let Ok((fpr, vm)) = parse_vec_operand(ops[0], slots)
            {
                let fsz = match vm {
                    VecMod::B => FpMemSize::B,
                    VecMod::H => FpMemSize::H,
                    VecMod::S => FpMemSize::S,
                    VecMod::D => FpMemSize::D,
                    VecMod::Q => FpMemSize::Q,
                    VecMod::V => {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm `{mnemonic}` requires b/h/s/d/q register, not `{}`",
                            ops[0]
                        )));
                    }
                };
                let (rn, off) = parse_ldst_mem_operand(ops[1], slots, fsz.log2())?;
                return Ok(ParsedStmt::Step(AsmStep::LdSt {
                    load,
                    op: MemOp::Fp(fsz),
                    rt: AsmDataReg::Fpr(fpr),
                    rn,
                    off,
                }));
            }
            let (rt, sz) = parse_gpr_operand(ops[0], slots)?;
            let op = match (mnemonic.as_str(), sz) {
                ("ldr", Size::X) => LdStOp::LdrX,
                ("ldr", Size::W) => LdStOp::LdrW,
                ("str", Size::X) => LdStOp::StrX,
                ("str", Size::W) => LdStOp::StrW,
                ("ldrb", Size::W) => LdStOp::Ldrb,
                ("strb", Size::W) => LdStOp::Strb,
                ("ldrh", Size::W) => LdStOp::Ldrh,
                ("strh", Size::W) => LdStOp::Strh,
                ("ldrsw", Size::X) => LdStOp::Ldrsw,
                _ => return Err(CodegenError::unsupported("incorrect load/store register width")),
            };
            let (rn, off) = parse_ldst_mem_operand(ops[1], slots, op.log2())?;
            Ok(AsmStep::LdSt {
                load,
                op: MemOp::Int(op),
                rt: AsmDataReg::Gpr(rt),
                rn,
                off,
            })
        }
        "prfm" | "prfum" if ops.len() == 2 => {
            let prfop = parse_prfop(ops[0], slots)?;
            if mnemonic == "prfum" {
                let (rn, off) = parse_mem_operand(ops[1], slots)?;
                if !(-256..=255).contains(&off) {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `prfum` offset `{off}` out of simm9 range"
                    )));
                }
                Ok(AsmStep::Prfm {
                    prfop,
                    rn,
                    off: AsmMemOff::Imm(off),
                    unscaled: true,
                })
            } else {
                let (rn, off) = parse_ldst_mem_operand(ops[1], slots, 3)?;
                Ok(AsmStep::Prfm {
                    prfop,
                    rn,
                    off,
                    unscaled: false,
                })
            }
        }
        "negs" if ops.len() == 2 => {
            let (rd, sz) = parse_gpr_operand(ops[0], slots)?;
            let (rm, sz2) = parse_gpr_operand(ops[1], slots)?;
            check_same_size(sz, sz2, &mnemonic)?;
            Ok(AsmStep::AddSub {
                op: AddSubOp::Subs,
                size: sz,
                rd,
                rn: AsmGpr::Fixed(Gpr::ZR),
                rhs: AsmRhs::Reg(rm),
            })
        }
        "ngc" | "ngcs" if ops.len() == 2 => {
            let (rd, sz) = parse_gpr_operand(ops[0], slots)?;
            let (rm, sz2) = parse_gpr_operand(ops[1], slots)?;
            check_same_size(sz, sz2, &mnemonic)?;
            let op = if mnemonic == "ngc" {
                CarryOp::Sbc
            } else {
                CarryOp::Sbcs
            };
            Ok(AsmStep::AddSubCarry {
                op,
                size: sz,
                rd,
                rn: AsmGpr::Fixed(Gpr::ZR),
                rm,
            })
        }
        "adc" | "adcs" | "sbc" | "sbcs" if ops.len() == 3 => {
            let (rd, sz) = parse_gpr_operand(ops[0], slots)?;
            let (rn, sz1) = parse_gpr_operand(ops[1], slots)?;
            let (rm, sz2) = parse_gpr_operand(ops[2], slots)?;
            check_same_size(sz, sz1, &mnemonic)?;
            check_same_size(sz, sz2, &mnemonic)?;
            let op = match mnemonic.as_str() {
                "adc" => CarryOp::Adc,
                "adcs" => CarryOp::Adcs,
                "sbc" => CarryOp::Sbc,
                _ => CarryOp::Sbcs,
            };
            Ok(AsmStep::AddSubCarry {
                op,
                size: sz,
                rd,
                rn,
                rm,
            })
        }
        "csel" | "csinc" | "csinv" | "csneg" if ops.len() == 4 => {
            let (rd, sz) = parse_gpr_operand(ops[0], slots)?;
            let (rn, sz1) = parse_gpr_operand(ops[1], slots)?;
            let (rm, sz2) = parse_gpr_operand(ops[2], slots)?;
            check_same_size(sz, sz1, &mnemonic)?;
            check_same_size(sz, sz2, &mnemonic)?;
            let cond = parse_cond(ops[3])?;
            let op = match mnemonic.as_str() {
                "csel" => CondSelOp::Csel,
                "csinc" => CondSelOp::Csinc,
                "csinv" => CondSelOp::Csinv,
                _ => CondSelOp::Csneg,
            };
            Ok(AsmStep::CondSelect {
                op,
                size: sz,
                rd,
                rn,
                rm,
                cond,
            })
        }
        "cset" | "csetm" if ops.len() == 2 => {
            let (rd, sz) = parse_gpr_operand(ops[0], slots)?;
            let cond = parse_cond(ops[1])?;
            if matches!(cond, Cond::Al | Cond::Nv) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` does not allow condition `{}`",
                    ops[1]
                )));
            }
            let op = if mnemonic == "cset" {
                CondSelOp::Csinc
            } else {
                CondSelOp::Csinv
            };
            Ok(AsmStep::CondSelect {
                op,
                size: sz,
                rd,
                rn: AsmGpr::Fixed(Gpr::ZR),
                rm: AsmGpr::Fixed(Gpr::ZR),
                cond: cond.invert(),
            })
        }
        "cinc" | "cinv" | "cneg" if ops.len() == 3 => {
            let (rd, sz) = parse_gpr_operand(ops[0], slots)?;
            let (rn, sz1) = parse_gpr_operand(ops[1], slots)?;
            check_same_size(sz, sz1, &mnemonic)?;
            let cond = parse_cond(ops[2])?;
            if matches!(cond, Cond::Al | Cond::Nv) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` does not allow condition `{}`",
                    ops[2]
                )));
            }
            let op = match mnemonic.as_str() {
                "cinc" => CondSelOp::Csinc,
                "cinv" => CondSelOp::Csinv,
                _ => CondSelOp::Csneg,
            };
            Ok(AsmStep::CondSelect {
                op,
                size: sz,
                rd,
                rn,
                rm: rn,
                cond: cond.invert(),
            })
        }
        "ccmp" | "ccmn" if ops.len() == 4 => {
            let (rn, sz) = parse_gpr_operand(ops[0], slots)?;
            let rhs = parse_rhs(ops[1], sz, slots)?;
            if let AsmRhs::Imm(v) = rhs
                && v > 31
            {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` immediate `{v}` exceeds 5-bit range"
                )));
            }
            let nzcv = parse_imm(ops[2], slots)?;
            if !(0..=15).contains(&nzcv) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` nzcv `{nzcv}` out of 4-bit range"
                )));
            }
            let cond = parse_cond(ops[3])?;
            let op = if mnemonic == "ccmp" {
                CondCmpOp::Ccmp
            } else {
                CondCmpOp::Ccmn
            };
            Ok(AsmStep::CondCompare(op, sz, rn, rhs, nzcv as u8, cond))
        }
        "fcvt" if ops.len() == 2 => {
            let (rd, to) = parse_scalar_fp_operand(ops[0], slots)?;
            let (rn, from) = parse_scalar_fp_operand(ops[1], slots)?;
            if from == to {
                return Err(CodegenError::unsupported(
                    "inline asm `fcvt` requires differing precisions",
                ));
            }
            Ok(AsmStep::FpCvt { from, to, rd, rn })
        }
        "fmov" | "fabs" | "fneg" | "fsqrt" | "frintn" | "frintp" | "frintm" | "frintz"
        | "frinta" | "frintx" | "frinti" | "fcvtzs" | "fcvtzu" | "fcvtns" | "fcvtnu"
        | "fcvtas" | "fcvtau" | "fcvtms" | "fcvtmu" | "fcvtps" | "fcvtpu" | "scvtf" | "ucvtf"
        | "frecpe" | "frsqrte"
            if ops.len() == 2 =>
        {
            if ops[0].contains('.') {
                let (rd, a0) = parse_vec_arranged_operand(ops[0], slots)?;
                let (rn, a1) = parse_vec_arranged_operand(ops[1], slots)?;
                if a0 != a1 || !matches!(a0, VArr::H4 | VArr::H8 | VArr::S2 | VArr::S4 | VArr::D2) {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm vector `{mnemonic}` requires matching 4h/8h/2s/4s/2d arrangements"
                    )));
                }
                let op = match mnemonic.as_str() {
                    "fabs" => VecUnOp::Fabs,
                    "fneg" => VecUnOp::Fneg,
                    "fsqrt" => VecUnOp::Fsqrt,
                    "frintn" => VecUnOp::Frintn,
                    "frintm" => VecUnOp::Frintm,
                    "frintp" => VecUnOp::Frintp,
                    "frintz" => VecUnOp::Frintz,
                    "frinta" => VecUnOp::Frinta,
                    "frintx" => VecUnOp::Frintx,
                    "frinti" => VecUnOp::Frinti,
                    "fcvtzs" => VecUnOp::Fcvtzs,
                    "fcvtzu" => VecUnOp::Fcvtzu,
                    "fcvtns" => VecUnOp::Fcvtns,
                    "fcvtnu" => VecUnOp::Fcvtnu,
                    "fcvtas" => VecUnOp::Fcvtas,
                    "fcvtau" => VecUnOp::Fcvtau,
                    "fcvtms" => VecUnOp::Fcvtms,
                    "fcvtmu" => VecUnOp::Fcvtmu,
                    "fcvtps" => VecUnOp::Fcvtps,
                    "fcvtpu" => VecUnOp::Fcvtpu,
                    "scvtf" => VecUnOp::Scvtf,
                    "ucvtf" => VecUnOp::Ucvtf,
                    "frecpe" => VecUnOp::Frecpe,
                    "frsqrte" => VecUnOp::Frsqrte,
                    _ => {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm vector `{mnemonic}` is not supported"
                        )));
                    }
                };
                return Ok(ParsedStmt::Step(AsmStep::VecUn(op, a0, rd, rn)));
            }
            if matches!(mnemonic.as_str(), "scvtf" | "ucvtf") {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm scalar `{mnemonic}` is not supported"
                )));
            }
            let (rd, s0) = parse_scalar_fp_operand(ops[0], slots)?;
            let (rn, s1) = parse_scalar_fp_operand(ops[1], slots)?;
            if s0 != s1 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` operand precision mismatch"
                )));
            }
            let op = match mnemonic.as_str() {
                "fmov" => FpUnaryOp::Fmov,
                "fabs" => FpUnaryOp::Fabs,
                "fneg" => FpUnaryOp::Fneg,
                "fsqrt" => FpUnaryOp::Fsqrt,
                "frintn" => FpUnaryOp::Frintn,
                "frintp" => FpUnaryOp::Frintp,
                "frintm" => FpUnaryOp::Frintm,
                "frintz" => FpUnaryOp::Frintz,
                "frinta" => FpUnaryOp::Frinta,
                "frintx" => FpUnaryOp::Frintx,
                "frinti" => FpUnaryOp::Frinti,
                "frecpe" => FpUnaryOp::Frecpe,
                "frsqrte" => FpUnaryOp::Frsqrte,
                "fcvtns" => FpUnaryOp::Fcvtns,
                "fcvtnu" => FpUnaryOp::Fcvtnu,
                "fcvtas" => FpUnaryOp::Fcvtas,
                "fcvtau" => FpUnaryOp::Fcvtau,
                "fcvtms" => FpUnaryOp::Fcvtms,
                "fcvtmu" => FpUnaryOp::Fcvtmu,
                "fcvtps" => FpUnaryOp::Fcvtps,
                "fcvtpu" => FpUnaryOp::Fcvtpu,
                "fcvtzs" => FpUnaryOp::Fcvtzs,
                "fcvtzu" => FpUnaryOp::Fcvtzu,
                _ => unreachable!(),
            };
            Ok(AsmStep::FpUnary {
                op,
                size: s0,
                rd,
                rn,
            })
        }
        "fadd" | "fsub" | "fmul" | "fdiv" | "fmax" | "fmin" | "fmaxnm" | "fminnm" | "fnmul"
        | "frecps" | "frsqrts" | "fmaxp" | "fminp" | "fmaxnmp" | "fminnmp" | "faddp" | "fmla"
        | "fmls" | "fmulx"
            if ops.len() == 3 =>
        {
            if ops[0].contains('.') {
                let (rd, a0) = parse_vec_arranged_operand(ops[0], slots)?;
                let (rn, a1) = parse_vec_arranged_operand(ops[1], slots)?;
                if a0 != a1 {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm vector `{mnemonic}` operand arrangement mismatch"
                    )));
                }
                if ops[2].contains('[')
                    && matches!(mnemonic.as_str(), "fmla" | "fmls" | "fmul" | "fmulx")
                {
                    if matches!(mnemonic.as_str(), "fmla" | "fmls" | "fmul")
                        && matches!(a0, VArr::S2 | VArr::S4 | VArr::D2)
                    {
                        let (rm, elem, idx) = parse_vec_indexed_operand(ops[2], slots)?;
                        if a0.elem() != elem {
                            return Err(CodegenError::unsupported(&format!(
                                "inline asm indexed `{mnemonic}` requires matching 2s/4s/2d and `.s[i]`/`.d[i]`"
                            )));
                        }
                        let op = match mnemonic.as_str() {
                            "fmla" => VecIndexedOp::Fmla,
                            "fmls" => VecIndexedOp::Fmls,
                            "fmul" => VecIndexedOp::Fmul,
                            _ => unreachable!(),
                        };
                        return Ok(ParsedStmt::Step(AsmStep::VecIndexed(
                            op, a0, rd, rn, rm, idx,
                        )));
                    }
                    let (rm, elem_ch, idx) = parse_vec_elem_operand(ops[2], slots)?;
                    let (u, op4) = match mnemonic.as_str() {
                        "fmla" => (0u32, 0b0001u32),
                        "fmls" => (0, 0b0101),
                        "fmul" => (0, 0b1001),
                        "fmulx" => (1, 0b1001),
                        _ => unreachable!(),
                    };
                    let (base_word, rm_low16) = match (a0, elem_ch) {
                        (VArr::H4 | VArr::H8, 'h') if idx < 8 => {
                            let h = ((idx >> 2) & 1) as u32;
                            let l = ((idx >> 1) & 1) as u32;
                            let m = (idx & 1) as u32;
                            (
                                0x0f00_0000
                                    | (a0.q() << 30)
                                    | (u << 29)
                                    | (l << 21)
                                    | (m << 20)
                                    | (op4 << 12)
                                    | (h << 11),
                                true,
                            )
                        }
                        (VArr::S2 | VArr::S4, 's') if idx < 4 => {
                            let h = ((idx >> 1) & 1) as u32;
                            let l = (idx & 1) as u32;
                            (
                                0x0f80_0000
                                    | (a0.q() << 30)
                                    | (u << 29)
                                    | (l << 21)
                                    | (op4 << 12)
                                    | (h << 11),
                                false,
                            )
                        }
                        (VArr::D2, 'd') if idx < 2 => {
                            let h = (idx & 1) as u32;
                            (
                                0x4fc0_0000 | (u << 29) | (op4 << 12) | (h << 11),
                                false,
                            )
                        }
                        _ => {
                            return Err(CodegenError::unsupported(&format!(
                                "inline asm indexed `{mnemonic}` unsupported arrangement/lane `{}`",
                                ops[2]
                            )));
                        }
                    };
                    return Ok(ParsedStmt::Step(AsmStep::RawVec3 {
                        base_word,
                        rd,
                        rn,
                        rm,
                        rm_low16,
                    }));
                }
                let (rm, a2) = parse_vec_arranged_operand(ops[2], slots)?;
                if a0 != a2
                    || !matches!(a0, VArr::H4 | VArr::H8 | VArr::S2 | VArr::S4 | VArr::D2)
                {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm vector `{mnemonic}` requires matching 4h/8h/2s/4s/2d arrangements"
                    )));
                }
                if mnemonic == "fmulx" {
                    let base_word = match a0 {
                        VArr::H4 | VArr::H8 => 0x0e40_1c00 | (a0.q() << 30),
                        VArr::S2 | VArr::S4 | VArr::D2 => {
                            let sz = u32::from(a0 == VArr::D2);
                            0x0e20_dc00 | (a0.q() << 30) | (sz << 22)
                        }
                        _ => unreachable!(),
                    };
                    return Ok(ParsedStmt::Step(AsmStep::RawVec3 {
                        base_word,
                        rd,
                        rn,
                        rm,
                        rm_low16: false,
                    }));
                }
                let op = match mnemonic.as_str() {
                    "fadd" => VecBinOp::Fadd,
                    "fsub" => VecBinOp::Fsub,
                    "fmul" => VecBinOp::Fmul,
                    "fdiv" => VecBinOp::Fdiv,
                    "fmax" => VecBinOp::Fmax,
                    "fmin" => VecBinOp::Fmin,
                    "fmaxnm" => VecBinOp::Fmaxnm,
                    "fminnm" => VecBinOp::Fminnm,
                    "fmaxp" => VecBinOp::Fmaxp,
                    "fminp" => VecBinOp::Fminp,
                    "fmaxnmp" => VecBinOp::Fmaxnmp,
                    "fminnmp" => VecBinOp::Fminnmp,
                    "faddp" => VecBinOp::Faddp,
                    "frecps" => VecBinOp::Frecps,
                    "frsqrts" => VecBinOp::Frsqrts,
                    "fmla" => VecBinOp::Fmla,
                    "fmls" => VecBinOp::Fmls,
                    _ => {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm vector `{mnemonic}` is not supported"
                        )));
                    }
                };
                return Ok(ParsedStmt::Step(AsmStep::VecBin(op, a0, rd, rn, rm)));
            }
            if matches!(
                mnemonic.as_str(),
                "fmaxp" | "fminp" | "fmaxnmp" | "fminnmp" | "faddp" | "fmla" | "fmls" | "fmulx"
            ) {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm scalar `{mnemonic}` is not supported"
                )));
            }
            let (rd, s0) = parse_scalar_fp_operand(ops[0], slots)?;
            let (rn, s1) = parse_scalar_fp_operand(ops[1], slots)?;
            let (rm, s2) = parse_scalar_fp_operand(ops[2], slots)?;
            if s0 != s1 || s0 != s2 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` operand precision mismatch"
                )));
            }
            let op = match mnemonic.as_str() {
                "fadd" => FpBinOp::Fadd,
                "fsub" => FpBinOp::Fsub,
                "fmul" => FpBinOp::Fmul,
                "fdiv" => FpBinOp::Fdiv,
                "fmax" => FpBinOp::Fmax,
                "fmin" => FpBinOp::Fmin,
                "fmaxnm" => FpBinOp::Fmaxnm,
                "fminnm" => FpBinOp::Fminnm,
                "fnmul" => FpBinOp::Fnmul,
                "frecps" => FpBinOp::Frecps,
                "frsqrts" => FpBinOp::Frsqrts,
                _ => unreachable!(),
            };
            Ok(AsmStep::FpBinary {
                op,
                size: s0,
                rd,
                rn,
                rm,
            })
        }
        "fcadd" | "fcmla" if ops.len() == 4 => {
            let (rd, a0) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, a1) = parse_vec_arranged_operand(ops[1], slots)?;
            if a0 != a1 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` operand arrangement mismatch"
                )));
            }
            let rot = parse_const_expr(ops[3], slots)?;
            if mnemonic == "fcmla" && ops[2].contains('[') {
                let (rm, elem_ch, idx) = parse_vec_elem_operand(ops[2], slots)?;
                let rot_bits = match rot {
                    0 => 0u32,
                    90 => 1,
                    180 => 2,
                    270 => 3,
                    _ => {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm `fcmla` rotation `{rot}` must be 0/90/180/270"
                        )));
                    }
                };
                let (base_word, rm_low16) = match (a0, elem_ch) {
                    (VArr::H4 | VArr::H8, 'h') if idx < 4 => {
                        let h = ((idx >> 1) & 1) as u32;
                        let l = (idx & 1) as u32;
                        (
                            0x2f40_1000
                                | (a0.q() << 30)
                                | (l << 21)
                                | (rot_bits << 13)
                                | (h << 11),
                            false,
                        )
                    }
                    (VArr::S4, 's') if idx < 2 => {
                        let h = (idx & 1) as u32;
                        (0x6f80_1000 | (rot_bits << 13) | (h << 11), false)
                    }
                    _ => {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm indexed `fcmla` unsupported arrangement/lane `{}`",
                            ops[2]
                        )));
                    }
                };
                return Ok(ParsedStmt::Step(AsmStep::RawVec3 {
                    base_word,
                    rd,
                    rn,
                    rm,
                    rm_low16,
                }));
            }
            let (rm, a2) = parse_vec_arranged_operand(ops[2], slots)?;
            if a0 != a2
                || !matches!(a0, VArr::H4 | VArr::H8 | VArr::S2 | VArr::S4 | VArr::D2)
            {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires matching 4h/8h/2s/4s/2d arrangements"
                )));
            }
            let q = a0.q();
            let sz = a0.size();
            let base_word = if mnemonic == "fcadd" {
                let rot_bit = match rot {
                    90 => 0u32,
                    270 => 1,
                    _ => {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm `fcadd` rotation `{rot}` must be 90 or 270"
                        )));
                    }
                };
                0x2e00_e400 | (q << 30) | (sz << 22) | (rot_bit << 12)
            } else {
                let rot_bits = match rot {
                    0 => 0u32,
                    90 => 1,
                    180 => 2,
                    270 => 3,
                    _ => {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm `fcmla` rotation `{rot}` must be 0/90/180/270"
                        )));
                    }
                };
                0x2e00_c400 | (q << 30) | (sz << 22) | (rot_bits << 11)
            };
            Ok(AsmStep::RawVec3 {
                base_word,
                rd,
                rn,
                rm,
                rm_low16: false,
            })
        }
        "fmadd" | "fmsub" | "fnmadd" | "fnmsub" if ops.len() == 4 => {
            let (rd, s0) = parse_scalar_fp_operand(ops[0], slots)?;
            let (rn, s1) = parse_scalar_fp_operand(ops[1], slots)?;
            let (rm, s2) = parse_scalar_fp_operand(ops[2], slots)?;
            let (ra, s3) = parse_scalar_fp_operand(ops[3], slots)?;
            if s0 != s1 || s0 != s2 || s0 != s3 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` operand precision mismatch"
                )));
            }
            let op = match mnemonic.as_str() {
                "fmadd" => FpTernOp::Fmadd,
                "fmsub" => FpTernOp::Fmsub,
                "fnmadd" => FpTernOp::Fnmadd,
                _ => FpTernOp::Fnmsub,
            };
            Ok(AsmStep::FpTernary(op, s0, rd, rn, rm, ra))
        }
        "fcvtl" | "fcvtl2" if ops.len() == 2 => {
            let (rd, dst_arr) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, src_arr) = parse_vec_arranged_operand(ops[1], slots)?;
            let (op, valid) = if mnemonic == "fcvtl" {
                (
                    VecUnOp::Fcvtl,
                    matches!((dst_arr, src_arr), (VArr::S4, VArr::H4) | (VArr::D2, VArr::S2)),
                )
            } else {
                (
                    VecUnOp::Fcvtl2,
                    matches!((dst_arr, src_arr), (VArr::S4, VArr::H8) | (VArr::D2, VArr::S4)),
                )
            };
            if !valid {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` invalid vector arrangements"
                )));
            }
            Ok(AsmStep::VecUn(op, dst_arr, rd, rn))
        }
        "fcvtn" | "fcvtn2" if ops.len() == 2 => {
            let (rd, dst_arr) = parse_vec_arranged_operand(ops[0], slots)?;
            let (rn, src_arr) = parse_vec_arranged_operand(ops[1], slots)?;
            let (op, valid) = if mnemonic == "fcvtn" {
                (
                    VecUnOp::Fcvtn,
                    matches!((dst_arr, src_arr), (VArr::H4, VArr::S4) | (VArr::S2, VArr::D2)),
                )
            } else {
                (
                    VecUnOp::Fcvtn2,
                    matches!((dst_arr, src_arr), (VArr::H8, VArr::S4) | (VArr::S4, VArr::D2)),
                )
            };
            if !valid {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` invalid vector arrangements"
                )));
            }
            Ok(AsmStep::VecUn(op, dst_arr, rd, rn))
        }
        "ldar" | "ldarb" | "ldarh" if ops.len() == 2 => {
            let (rt, sz) = parse_gpr_operand(ops[0], slots)?;
            let rn = parse_zero_mem_operand(ops[1], slots)?;
            let size = match (mnemonic.as_str(), sz) {
                ("ldar", Size::X) => MemSize::X,
                ("ldar", Size::W) => MemSize::W,
                ("ldarb", Size::W) => MemSize::B,
                ("ldarh", Size::W) => MemSize::H,
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` operand width mismatch"
                    )));
                }
            };
            Ok(AsmStep::LoadAcquire { size, rt, rn })
        }
        "stlr" | "stlrb" | "stlrh" if ops.len() == 2 => {
            let (rt, sz) = parse_gpr_operand(ops[0], slots)?;
            let rn = parse_zero_mem_operand(ops[1], slots)?;
            let size = match (mnemonic.as_str(), sz) {
                ("stlr", Size::X) => MemSize::X,
                ("stlr", Size::W) => MemSize::W,
                ("stlrb", Size::W) => MemSize::B,
                ("stlrh", Size::W) => MemSize::H,
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` operand width mismatch"
                    )));
                }
            };
            Ok(AsmStep::StoreRelease { size, rt, rn })
        }
        "ldp" | "stp" | "ldpsw" if ops.len() == 3 || ops.len() == 4 => {
            let (rn, mode, off) = if ops.len() == 4 {
                let rn = parse_zero_mem_operand(ops[2], slots)?;
                let imm = parse_imm(ops[3], slots)?;
                let off64 = i64::try_from(imm).map_err(|_| {
                    CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` post-index offset `{imm}` out of range"
                    ))
                })?;
                (rn, PairMode::PostIndex, off64)
            } else if let Some(pre) = ops[2].trim().strip_suffix('!') {
                let (rn, off64) = parse_mem_operand(pre, slots)?;
                (rn, PairMode::PreIndex, off64)
            } else {
                let (rn, off64) = parse_mem_operand(ops[2], slots)?;
                (rn, PairMode::Offset, off64)
            };
            let offset = i16::try_from(off).map_err(|_| {
                CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` offset `{off}` out of range"
                ))
            })?;
            if mnemonic != "ldpsw"
                && let (Ok((rt, m0)), Ok((rt2, m1))) = (
                    parse_vec_operand(ops[0], slots),
                    parse_vec_operand(ops[1], slots),
                )
            {
                if m0 != m1 {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` FP operand width mismatch"
                    )));
                }
                let size = match m0 {
                    VecMod::S => FpMemSize::S,
                    VecMod::D => FpMemSize::D,
                    VecMod::Q => FpMemSize::Q,
                    _ => {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm `{mnemonic}` FP pair requires s/d/q registers"
                        )));
                    }
                };
                return Ok(ParsedStmt::Step(AsmStep::LoadStorePairFp {
                    load: mnemonic == "ldp",
                    size,
                    rt,
                    rt2,
                    rn,
                    mode,
                    offset,
                }));
            }
            let (rt, sz0) = parse_gpr_operand(ops[0], slots)?;
            let (rt2, sz1) = parse_gpr_operand(ops[1], slots)?;
            check_same_size(sz0, sz1, &mnemonic)?;
            let op = match (mnemonic.as_str(), sz0) {
                ("ldp", Size::X) => PairOp::LdpX,
                ("ldp", Size::W) => PairOp::LdpW,
                ("stp", Size::X) => PairOp::StpX,
                ("stp", Size::W) => PairOp::StpW,
                ("ldpsw", Size::X) => PairOp::Ldpsw,
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` operand width mismatch"
                    )));
                }
            };
            Ok(AsmStep::LoadStorePair {
                op,
                rt,
                rt2,
                rn,
                mode,
                offset,
            })
        }
        "ldxr" | "ldxrb" | "ldxrh" | "ldaxr" | "ldaxrb" | "ldaxrh" if ops.len() == 2 => {
            let (rt, sz) = parse_gpr_operand(ops[0], slots)?;
            let rn = parse_zero_mem_operand(ops[1], slots)?;
            let acquire = mnemonic.starts_with("lda");
            let size = match (mnemonic.as_str(), sz) {
                ("ldxr" | "ldaxr", Size::X) => MemSize::X,
                ("ldxr" | "ldaxr", Size::W) => MemSize::W,
                ("ldxrb" | "ldaxrb", Size::W) => MemSize::B,
                ("ldxrh" | "ldaxrh", Size::W) => MemSize::H,
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` operand width mismatch"
                    )));
                }
            };
            Ok(AsmStep::LoadExclusive {
                acquire,
                size,
                rt,
                rn,
            })
        }
        "stxr" | "stxrb" | "stxrh" | "stlxr" | "stlxrb" | "stlxrh" if ops.len() == 3 => {
            let (rs, sz_s) = parse_gpr_operand(ops[0], slots)?;
            if sz_s != Size::W {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` status operand must be 32-bit"
                )));
            }
            let (rt, sz_t) = parse_gpr_operand(ops[1], slots)?;
            let rn = parse_zero_mem_operand(ops[2], slots)?;
            let release = mnemonic.starts_with("stl");
            let size = match (mnemonic.as_str(), sz_t) {
                ("stxr" | "stlxr", Size::X) => MemSize::X,
                ("stxr" | "stlxr", Size::W) => MemSize::W,
                ("stxrb" | "stlxrb", Size::W) => MemSize::B,
                ("stxrh" | "stlxrh", Size::W) => MemSize::H,
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` operand width mismatch"
                    )));
                }
            };
            Ok(AsmStep::StoreExclusive {
                release,
                size,
                rs,
                rt,
                rn,
            })
        }
        "ldxp" | "ldaxp" if ops.len() == 3 => {
            let (rt, sz0) = parse_gpr_operand(ops[0], slots)?;
            let (rt2, sz1) = parse_gpr_operand(ops[1], slots)?;
            check_same_size(sz0, sz1, &mnemonic)?;
            let rn = parse_zero_mem_operand(ops[2], slots)?;
            Ok(AsmStep::LoadExclusivePair {
                acquire: mnemonic == "ldaxp",
                size: sz0,
                rt,
                rt2,
                rn,
            })
        }
        "stxp" | "stlxp" if ops.len() == 4 => {
            let (rs, sz_s) = parse_gpr_operand(ops[0], slots)?;
            if sz_s != Size::W {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` status operand must be 32-bit"
                )));
            }
            let (rt, sz0) = parse_gpr_operand(ops[1], slots)?;
            let (rt2, sz1) = parse_gpr_operand(ops[2], slots)?;
            check_same_size(sz0, sz1, &mnemonic)?;
            let rn = parse_zero_mem_operand(ops[3], slots)?;
            Ok(AsmStep::StoreExclusivePair {
                release: mnemonic == "stlxp",
                size: sz0,
                rs,
                rt,
                rt2,
                rn,
            })
        }
        "cas" | "casa" | "casl" | "casal" | "casb" | "casab" | "caslb" | "casalb" | "cash"
        | "casah" | "caslh" | "casalh"
            if ops.len() == 3 =>
        {
            let (rs, sz0) = parse_gpr_operand(ops[0], slots)?;
            let (rt, sz1) = parse_gpr_operand(ops[1], slots)?;
            check_same_size(sz0, sz1, &mnemonic)?;
            let rn = parse_zero_mem_operand(ops[2], slots)?;
            let tail = &mnemonic[3..];
            let (ord_s, size) = if let Some(o) = tail.strip_suffix('b') {
                if sz0 != Size::W {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` operand width mismatch"
                    )));
                }
                (o, MemSize::B)
            } else if let Some(o) = tail.strip_suffix('h') {
                if sz0 != Size::W {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` operand width mismatch"
                    )));
                }
                (o, MemSize::H)
            } else {
                (tail, if sz0 == Size::X { MemSize::X } else { MemSize::W })
            };
            let (acquire, release) = match ord_s {
                "" => (false, false),
                "a" => (true, false),
                "l" => (false, true),
                "al" => (true, true),
                _ => unreachable!(),
            };
            Ok(AsmStep::Cas(size, acquire, release, rs, rt, rn))
        }
        "casp" | "caspa" | "caspl" | "caspal" if ops.len() == 5 => {
            let (rs, sz0) = parse_gpr_operand(ops[0], slots)?;
            let (rs2, sz1) = parse_gpr_operand(ops[1], slots)?;
            let (rt, sz2) = parse_gpr_operand(ops[2], slots)?;
            let (rt2, sz3) = parse_gpr_operand(ops[3], slots)?;
            check_same_size(sz0, sz1, &mnemonic)?;
            check_same_size(sz0, sz2, &mnemonic)?;
            check_same_size(sz0, sz3, &mnemonic)?;
            let rn = parse_zero_mem_operand(ops[4], slots)?;
            let check_even_pair = |a: AsmGpr, b: AsmGpr| -> Result<(), CodegenError> {
                match (a, b) {
                    (AsmGpr::Fixed(ga), AsmGpr::Fixed(gb))
                        if !ga.is_sp()
                            && !ga.is_zr()
                            && !gb.is_sp()
                            && !gb.is_zr()
                            && ga.index().is_multiple_of(2)
                            && gb.index() == ga.index() + 1 =>
                    {
                        Ok(())
                    }
                    _ => Err(CodegenError::unsupported(&format!(
                        "inline asm `{mnemonic}` requires fixed consecutive even/odd register pairs"
                    ))),
                }
            };
            check_even_pair(rs, rs2)?;
            check_even_pair(rt, rt2)?;
            let (acquire, release) = match &mnemonic[4..] {
                "" => (false, false),
                "a" => (true, false),
                "l" => (false, true),
                "al" => (true, true),
                _ => unreachable!(),
            };
            Ok(AsmStep::Casp(sz0, acquire, release, rs, rt, rn))
        }
        "ldiapp" | "stilp" if ops.len() == 3 => {
            let (rt, sz0) = parse_gpr_operand(ops[0], slots)?;
            let (rt2, sz1) = parse_gpr_operand(ops[1], slots)?;
            if sz0 != Size::X || sz1 != Size::X {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires 64-bit registers"
                )));
            }
            let rn = parse_zero_mem_operand(ops[2], slots)?;
            Ok(AsmStep::LoadStorePairOrdered {
                load: mnemonic == "ldiapp",
                rt,
                rt2,
                rn,
            })
        }
        "swpp" | "swppa" | "swppl" | "swppal" | "ldclrp" | "ldclrpa" | "ldclrpl" | "ldclrpal"
        | "ldsetp" | "ldsetpa" | "ldsetpl" | "ldsetpal"
            if ops.len() == 3 =>
        {
            let (rt, sz0) = parse_gpr_operand(ops[0], slots)?;
            let (rt2, sz1) = parse_gpr_operand(ops[1], slots)?;
            if sz0 != Size::X || sz1 != Size::X {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{mnemonic}` requires 64-bit registers"
                )));
            }
            let rn = parse_zero_mem_operand(ops[2], slots)?;
            let (op, tail) = if let Some(t) = mnemonic.strip_prefix("swpp") {
                (AtomicPairOp::Swpp, t)
            } else if let Some(t) = mnemonic.strip_prefix("ldclrp") {
                (AtomicPairOp::Ldclrp, t)
            } else {
                (AtomicPairOp::Ldsetp, &mnemonic[6..])
            };
            let (acquire, release) = match tail {
                "" => (false, false),
                "a" => (true, false),
                "l" => (false, true),
                "al" => (true, true),
                _ => unreachable!(),
            };
            Ok(AsmStep::AtomicPair128(op, acquire, release, rt, rt2, rn))
        }
        _ => Err(CodegenError::unsupported(&format!(
            "inline asm instruction `{stmt}`"
        ))),
    }?;
    Ok(ParsedStmt::Step(step))
}

#[cfg(test)]
pub(super) fn parse_template_for_test(template: &str) -> Result<Vec<AsmStep>, CodegenError> {
    parse_template(template, &[]).map(|(s, _)| s)
}

fn parse_cond_opt(tok: &str) -> Option<Cond> {
    match tok.trim().to_ascii_lowercase().as_str() {
        "eq" => Some(Cond::Eq),
        "ne" => Some(Cond::Ne),
        "hs" | "cs" => Some(Cond::Hs),
        "lo" | "cc" => Some(Cond::Lo),
        "mi" => Some(Cond::Mi),
        "pl" => Some(Cond::Pl),
        "vs" => Some(Cond::Vs),
        "vc" => Some(Cond::Vc),
        "hi" => Some(Cond::Hi),
        "ls" => Some(Cond::Ls),
        "ge" => Some(Cond::Ge),
        "lt" => Some(Cond::Lt),
        "gt" => Some(Cond::Gt),
        "le" => Some(Cond::Le),
        "al" => Some(Cond::Al),
        "nv" => Some(Cond::Nv),
        _ => None,
    }
}

fn parse_cond(tok: &str) -> Result<Cond, CodegenError> {
    parse_cond_opt(tok).ok_or_else(|| {
        CodegenError::unsupported(&format!("inline asm condition code `{tok}`"))
    })
}

fn parse_scalar_fp_operand(tok: &str, slots: &[ArgSlot]) -> Result<(AsmFpr, FpSize), CodegenError> {
    let (fpr, vm) = parse_vec_operand(tok, slots)?;
    let size = match vm {
        VecMod::H => FpSize::H,
        VecMod::S => FpSize::S,
        VecMod::D => FpSize::D,
        _ => {
            return Err(CodegenError::unsupported(&format!(
                "inline asm scalar FP operand `{tok}` requires h/s/d register"
            )));
        }
    };
    Ok((fpr, size))
}

fn parse_zero_mem_operand(tok: &str, slots: &[ArgSlot]) -> Result<AsmGpr, CodegenError> {
    let (rn, off) = parse_mem_operand(tok, slots)?;
    if off != 0 {
        return Err(CodegenError::unsupported(&format!(
            "inline asm atomic memory operand `{tok}` does not allow non-zero offset"
        )));
    }
    Ok(rn)
}

fn check_same_size(a: Size, b: Size, mnemonic: &str) -> Result<(), CodegenError> {
    if a != b {
        return Err(CodegenError::unsupported(&format!(
            "inline asm `{mnemonic}` operand width mismatch"
        )));
    }
    Ok(())
}

fn parse_barrier_opt(tok: &str) -> Result<BarrierOpt, CodegenError> {
    match tok.trim().to_ascii_lowercase().as_str() {
        "sy" => Ok(BarrierOpt::Sy),
        "st" => Ok(BarrierOpt::St),
        "ld" => Ok(BarrierOpt::Ld),
        "ish" => Ok(BarrierOpt::Ish),
        "ishst" => Ok(BarrierOpt::IshSt),
        "ishld" => Ok(BarrierOpt::IshLd),
        "nsh" => Ok(BarrierOpt::Nsh),
        "osh" => Ok(BarrierOpt::Osh),
        other => Err(CodegenError::unsupported(&format!(
            "inline asm barrier option `{other}`"
        ))),
    }
}

fn parse_generic_sysreg(low: &str) -> Option<SysReg> {
    // Format: `s<op0>_<op1>_c<crn>_c<crm>_<op2>` (`op0 in 0..=3`, `op1/op2 in 0..=7`, `crn/crm in 0..=15`).
    let rest = low.strip_prefix('s')?;
    let mut parts = rest.split('_');
    let op0: u8 = parts.next()?.parse().ok()?;
    let op1: u8 = parts.next()?.parse().ok()?;
    let crn: u8 = parts.next()?.strip_prefix('c')?.parse().ok()?;
    let crm: u8 = parts.next()?.strip_prefix('c')?.parse().ok()?;
    let op2: u8 = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    if op0 > 3 || op1 > 7 || crn > 15 || crm > 15 || op2 > 7 {
        return None;
    }
    Some(SysReg::Raw {
        op0,
        op1,
        crn,
        crm,
        op2,
    })
}

/// Parses `{N}`, `{N:mod}`, `${N}`, or `${N:mod}`.
fn parse_placeholder(tok: &str) -> Option<(usize, Option<&str>)> {
    let inner = tok
        .strip_prefix("${")
        .or_else(|| tok.strip_prefix('{'))?
        .strip_suffix('}')?;
    match inner.split_once(':') {
        Some((idx_s, m)) => Some((idx_s.parse().ok()?, Some(m))),
        None => Some((inner.parse().ok()?, None)),
    }
}

pub(super) fn parse_gpr_operand(tok: &str, slots: &[ArgSlot]) -> Result<(AsmGpr, Size), CodegenError> {
    let t = tok.trim();
    if let Some((idx, modifier)) = parse_placeholder(t) {
        let Some(&slot) = slots.get(idx) else {
            return Err(CodegenError::unsupported(&format!(
                "inline asm operand index `{idx}` out of bounds"
            )));
        };
        match slot {
            ArgSlot::Gpr { op_idx, default_size } => {
                let sz = match modifier {
                    None => default_size,
                    Some("x" | "X") => Size::X,
                    Some("w" | "W") => Size::W,
                    Some(m) => {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm GPR modifier `:{m}`"
                        )));
                    }
                };
                return Ok((AsmGpr::Op(op_idx), sz));
            }
            ArgSlot::FixedGpr(g, default_size) => {
                let sz = match modifier {
                    None => default_size,
                    Some("x" | "X") => Size::X,
                    Some("w" | "W") => Size::W,
                    Some(m) => return Err(CodegenError::unsupported(&format!("inline asm GPR modifier `:{m}`"))),
                };
                return Ok((AsmGpr::Fixed(g), sz));
            }
            _ => {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm operand `{t}` is not a GPR"
                )));
            }
        }
    }
    let low = t.to_ascii_lowercase();
    match low.as_str() {
        "xzr" => return Ok((AsmGpr::Fixed(Gpr::ZR), Size::X)),
        "wzr" => return Ok((AsmGpr::Fixed(Gpr::ZR), Size::W)),
        "sp" => return Ok((AsmGpr::Fixed(Gpr::SP), Size::X)),
        "wsp" => return Ok((AsmGpr::Fixed(Gpr::SP), Size::W)),
        _ => {}
    }
    if let Some((n, sz)) = parse_gpr_reg_name(&low) {
        return Ok((AsmGpr::Fixed(Gpr::new(n)), sz));
    }
    Err(CodegenError::unsupported(&format!(
        "inline asm GPR operand `{tok}`"
    )))
}

fn parse_vec_operand(tok: &str, slots: &[ArgSlot]) -> Result<(AsmFpr, VecMod), CodegenError> {
    let t = tok.trim();
    if t.contains('.') {
        return Err(CodegenError::unsupported(&format!(
            "inline asm vector operand `{tok}` must not have an arrangement or lane suffix"
        )));
    }
    if let Some((idx, modifier)) = parse_placeholder(t) {
        let Some(&slot) = slots.get(idx) else {
            return Err(CodegenError::unsupported(&format!(
                "inline asm operand index `{idx}` out of bounds"
            )));
        };
        if let ArgSlot::Vec { op_idx, default_mod } = slot {
            let vm = match modifier {
                None => default_mod,
                Some("v" | "V") => VecMod::V,
                Some("q" | "Q") => VecMod::Q,
                Some("d" | "D") => VecMod::D,
                Some("s" | "S") => VecMod::S,
                Some("h" | "H") => VecMod::H,
                Some("b" | "B") => VecMod::B,
                Some(m) => {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm vector modifier `:{m}`"
                    )));
                }
            };
            return Ok((AsmFpr::Op(op_idx), vm));
        }
        if let ArgSlot::FixedVec(v, default_mod) = slot {
            let vm = match modifier {
                None => default_mod,
                Some("v" | "V") => VecMod::V, Some("q" | "Q") => VecMod::Q, Some("d" | "D") => VecMod::D,
                Some("s" | "S") => VecMod::S, Some("h" | "H") => VecMod::H, Some("b" | "B") => VecMod::B,
                Some(m) => return Err(CodegenError::unsupported(&format!("inline asm vector modifier `:{m}`"))),
            };
            return Ok((AsmFpr::Fixed(v), vm));
        }
    }
    let low = t.to_ascii_lowercase();
    if let Some((n, vm)) = parse_vec_reg_name(&low) {
        return Ok((AsmFpr::Fixed(PhysVReg::new(n)), vm));
    }
    Err(CodegenError::unsupported(&format!(
        "inline asm vector operand `{tok}`"
    )))
}

fn parse_vec_arranged_operand(tok: &str, slots: &[ArgSlot]) -> Result<(AsmFpr, VArr), CodegenError> {
    let t = tok.trim();
    let Some((base, suffix)) = t.split_once('.') else {
        return Err(CodegenError::unsupported(&format!(
            "inline asm vector operand `{tok}` requires an arrangement suffix"
        )));
    };
    let arr = match suffix.to_ascii_lowercase().as_str() {
        "8b" => VArr::B8,
        "16b" => VArr::B16,
        "4h" => VArr::H4,
        "8h" => VArr::H8,
        "2s" => VArr::S2,
        "4s" => VArr::S4,
        "2d" => VArr::D2,
        other => {
            return Err(CodegenError::unsupported(&format!(
                "inline asm vector arrangement `.{other}`"
            )));
        }
    };
    if let Some((idx, modifier)) = parse_placeholder(base) {
        let Some(&slot) = slots.get(idx) else {
            return Err(CodegenError::unsupported(&format!(
                "inline asm operand index `{idx}` out of bounds"
            )));
        };
        if let ArgSlot::Vec { op_idx, .. } = slot {
            return match modifier {
                None | Some("v" | "V") => Ok((AsmFpr::Op(op_idx), arr)),
                Some(m) => Err(CodegenError::unsupported(&format!(
                    "inline asm vector modifier `:{m}` requires `:v`"
                ))),
            };
        }
        if let ArgSlot::FixedVec(v, _) = slot {
            return match modifier {
                None | Some("v" | "V") => Ok((AsmFpr::Fixed(v), arr)),
                Some(m) => Err(CodegenError::unsupported(&format!("inline asm vector modifier `:{m}` requires `:v`"))),
            };
        }
    }
    let low = base.to_ascii_lowercase();
    if let Some((n, VecMod::V)) = parse_vec_reg_name(&low) {
        return Ok((AsmFpr::Fixed(PhysVReg::new(n)), arr));
    }
    Err(CodegenError::unsupported(&format!(
        "inline asm vector operand `{tok}`"
    )))
}

fn parse_vec_indexed_operand(
    tok: &str,
    slots: &[ArgSlot],
) -> Result<(AsmFpr, ElemSize, u8), CodegenError> {
    let t = tok.trim();
    let Some(lb) = t.find('[') else {
        return Err(CodegenError::unsupported(&format!(
            "inline asm indexed vector operand `{tok}` missing `[index]`"
        )));
    };
    let Some(inner) = t[lb + 1..].strip_suffix(']') else {
        return Err(CodegenError::unsupported(&format!(
            "inline asm indexed vector operand `{tok}` malformed `[index]`"
        )));
    };
    let head = t[..lb].trim();
    let Some((base, suffix)) = head.split_once('.') else {
        return Err(CodegenError::unsupported(&format!(
            "inline asm indexed vector operand `{tok}` requires `.b`/`.h`/`.s`/`.d`"
        )));
    };
    let elem = match suffix.to_ascii_lowercase().as_str() {
        "b" => ElemSize::B,
        "h" => ElemSize::H,
        "s" => ElemSize::S,
        "d" => ElemSize::D,
        other => {
            return Err(CodegenError::unsupported(&format!(
                "inline asm indexed vector element `.{other}`"
            )));
        }
    };
    let max_lanes = 16i128 >> elem.log2();
    let idx = parse_imm(inner, slots)?;
    if !(0..max_lanes).contains(&idx) {
        return Err(CodegenError::unsupported(&format!(
            "inline asm vector lane index `{idx}` out of 0..{max_lanes} for `{tok}`"
        )));
    }
    if let Some((op_slot, modifier)) = parse_placeholder(base) {
        let Some(&slot) = slots.get(op_slot) else {
            return Err(CodegenError::unsupported(&format!(
                "inline asm operand index `{op_slot}` out of bounds"
            )));
        };
        if let ArgSlot::Vec { op_idx, .. } = slot {
            return match modifier {
                None | Some("v" | "V") => Ok((AsmFpr::Op(op_idx), elem, idx as u8)),
                Some(m) => Err(CodegenError::unsupported(&format!(
                    "inline asm vector modifier `:{m}` requires `:v`"
                ))),
            };
        }
    }
    let low = base.to_ascii_lowercase();
    if let Some((n, VecMod::V)) = parse_vec_reg_name(&low) {
        return Ok((AsmFpr::Fixed(PhysVReg::new(n)), elem, idx as u8));
    }
    Err(CodegenError::unsupported(&format!(
        "inline asm indexed vector operand `{tok}`"
    )))
}

fn parse_vec_elem_operand(
    tok: &str,
    slots: &[ArgSlot],
) -> Result<(AsmFpr, char, u8), CodegenError> {
    let t = tok.trim();
    let Some((base, suffix)) = t.split_once('.') else {
        return Err(CodegenError::unsupported(&format!(
            "inline asm vector element operand `{tok}` requires `.elem[idx]`"
        )));
    };
    let Some((elem_s, rest)) = suffix.split_once('[') else {
        return Err(CodegenError::unsupported(&format!(
            "inline asm vector element operand `{tok}` missing `[idx]`"
        )));
    };
    let Some(idx_s) = rest.trim().strip_suffix(']') else {
        return Err(CodegenError::unsupported(&format!(
            "inline asm vector element operand `{tok}` missing closing `]`"
        )));
    };
    let elem_ch = match elem_s.trim().to_ascii_lowercase().as_str() {
        "b" => 'b',
        "h" => 'h',
        "s" => 's',
        "d" => 'd',
        other => {
            return Err(CodegenError::unsupported(&format!(
                "inline asm vector element type `.{other}`"
            )));
        }
    };
    let idx_val = parse_const_expr(idx_s, slots)?;
    let idx = u8::try_from(idx_val).map_err(|_| {
        CodegenError::unsupported(&format!(
            "inline asm vector lane index `{idx_val}` out of range"
        ))
    })?;
    if let Some((op_idx_num, modifier)) = parse_placeholder(base) {
        let Some(&slot) = slots.get(op_idx_num) else {
            return Err(CodegenError::unsupported(&format!(
                "inline asm operand index `{op_idx_num}` out of bounds"
            )));
        };
        if let ArgSlot::Vec { op_idx, .. } = slot {
            return match modifier {
                None | Some("v" | "V") => Ok((AsmFpr::Op(op_idx), elem_ch, idx)),
                Some(m) => Err(CodegenError::unsupported(&format!(
                    "inline asm vector element modifier `:{m}` requires `:v`"
                ))),
            };
        }
    }
    let low = base.to_ascii_lowercase();
    if let Some((n, VecMod::V)) = parse_vec_reg_name(&low) {
        return Ok((AsmFpr::Fixed(PhysVReg::new(n)), elem_ch, idx));
    }
    Err(CodegenError::unsupported(&format!(
        "inline asm vector element operand `{tok}`"
    )))
}

struct ConstExprParser<'a> {
    src: &'a [u8],
    pos: usize,
    slots: &'a [ArgSlot],
}

impl<'a> ConstExprParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn eat_str(&mut self, s: &[u8]) -> bool {
        self.skip_ws();
        if self.src[self.pos..].starts_with(s) {
            self.pos += s.len();
            true
        } else {
            false
        }
    }

    fn parse_bitor(&mut self) -> Result<i128, CodegenError> {
        let mut lhs = self.parse_bitxor()?;
        while self.eat_str(b"|") {
            let rhs = self.parse_bitxor()?;
            lhs |= rhs;
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<i128, CodegenError> {
        let mut lhs = self.parse_bitand()?;
        while self.eat_str(b"^") {
            let rhs = self.parse_bitand()?;
            lhs ^= rhs;
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<i128, CodegenError> {
        let mut lhs = self.parse_shift()?;
        while self.eat_str(b"&") {
            let rhs = self.parse_shift()?;
            lhs &= rhs;
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<i128, CodegenError> {
        let mut lhs = self.parse_addsub()?;
        loop {
            if self.eat_str(b"<<") {
                let rhs = self.parse_addsub()?;
                let sh = u32::try_from(rhs).ok().filter(|&s| s < 128).ok_or_else(|| {
                    CodegenError::unsupported(&format!(
                        "inline asm shift count `{rhs}` out of range"
                    ))
                })?;
                lhs = lhs.wrapping_shl(sh);
            } else if self.eat_str(b">>") {
                let rhs = self.parse_addsub()?;
                let sh = u32::try_from(rhs).ok().filter(|&s| s < 128).ok_or_else(|| {
                    CodegenError::unsupported(&format!(
                        "inline asm shift count `{rhs}` out of range"
                    ))
                })?;
                lhs = lhs.wrapping_shr(sh);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_addsub(&mut self) -> Result<i128, CodegenError> {
        let mut lhs = self.parse_muldiv()?;
        loop {
            if self.eat_str(b"+") {
                lhs = lhs.wrapping_add(self.parse_muldiv()?);
            } else if self.eat_str(b"-") {
                lhs = lhs.wrapping_sub(self.parse_muldiv()?);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_muldiv(&mut self) -> Result<i128, CodegenError> {
        let mut lhs = self.parse_unary()?;
        loop {
            if self.eat_str(b"*") {
                lhs = lhs.wrapping_mul(self.parse_unary()?);
            } else if self.eat_str(b"/") {
                let rhs = self.parse_unary()?;
                if rhs == 0 {
                    return Err(CodegenError::unsupported("inline asm division by zero"));
                }
                lhs = lhs.wrapping_div(rhs);
            } else if self.eat_str(b"%") {
                let rhs = self.parse_unary()?;
                if rhs == 0 {
                    return Err(CodegenError::unsupported("inline asm modulo by zero"));
                }
                lhs = lhs.wrapping_rem(rhs);
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<i128, CodegenError> {
        if self.eat_str(b"+") {
            self.parse_unary()
        } else if self.eat_str(b"-") {
            Ok(self.parse_unary()?.wrapping_neg())
        } else if self.eat_str(b"~") {
            Ok(!self.parse_unary()?)
        } else {
            self.parse_atom()
        }
    }

    fn parse_atom(&mut self) -> Result<i128, CodegenError> {
        self.skip_ws();
        if self.eat_str(b"(") {
            let v = self.parse_bitor()?;
            if !self.eat_str(b")") {
                return Err(CodegenError::unsupported("inline asm unclosed `(` in constant expression"));
            }
            return Ok(v);
        }
        // Placeholder `${N}` or `{N}`
        if self.src[self.pos..].starts_with(b"${") || self.src[self.pos..].starts_with(b"{") {
            let start = self.pos;
            while self.pos < self.src.len() && self.src[self.pos] != b'}' {
                self.pos += 1;
            }
            if self.pos >= self.src.len() {
                return Err(CodegenError::unsupported("inline asm unclosed placeholder in constant expression"));
            }
            self.pos += 1;
            let tok = std::str::from_utf8(&self.src[start..self.pos])
                .map_err(|_| CodegenError::unsupported("inline asm invalid utf8"))?;
            if let Some((idx, None)) = parse_placeholder(tok)
                && let Some(ArgSlot::Const(v)) = self.slots.get(idx)
            {
                return Ok(*v);
            }
            return Err(CodegenError::unsupported(&format!(
                "inline asm constant expression placeholder `{tok}` is not a Const operand"
            )));
        }
        let start = self.pos;
        while self.pos < self.src.len()
            && (self.src[self.pos].is_ascii_alphanumeric() || self.src[self.pos] == b'_')
        {
            self.pos += 1;
        }
        if self.pos == start {
            let rem = std::str::from_utf8(&self.src[self.pos..]).unwrap_or("");
            return Err(CodegenError::unsupported(&format!(
                "inline asm invalid constant expression near `{rem}`"
            )));
        }
        let tok = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| CodegenError::unsupported("inline asm invalid utf8"))?;
        if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
            i128::from_str_radix(hex, 16)
        } else if let Some(bin) = tok.strip_prefix("0b").or_else(|| tok.strip_prefix("0B")) {
            i128::from_str_radix(bin, 2)
        } else if let Some(oct) = tok.strip_prefix("0o").or_else(|| tok.strip_prefix("0O")) {
            i128::from_str_radix(oct, 8)
        } else {
            tok.parse::<i128>()
        }
        .map_err(|_| CodegenError::unsupported(&format!("inline asm invalid integer literal `{tok}`")))
    }
}

pub(super) fn parse_const_expr(tok: &str, slots: &[ArgSlot]) -> Result<i128, CodegenError> {
    let t = tok.trim().strip_prefix('#').unwrap_or(tok.trim());
    let mut p = ConstExprParser {
        src: t.as_bytes(),
        pos: 0,
        slots,
    };
    let val = p.parse_bitor()?;
    if p.peek().is_some() {
        return Err(CodegenError::unsupported(&format!(
            "inline asm trailing tokens in constant expression `{tok}`"
        )));
    }
    Ok(val)
}

pub(super) fn parse_imm(tok: &str, slots: &[ArgSlot]) -> Result<i128, CodegenError> {
    let t = tok.trim().strip_prefix('#').unwrap_or(tok.trim());
    if let Some((idx, None)) = parse_placeholder(t) {
        if let Some(ArgSlot::Const(v)) = slots.get(idx) {
            return Ok(*v);
        }
        return Err(CodegenError::unsupported(&format!(
            "inline asm immediate placeholder `{tok}` is not a Const operand"
        )));
    }
    let (neg, body) = match t.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, t),
    };
    let mag: i128 = if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        i128::from_str_radix(hex, 16)
    } else if let Some(bin) = body.strip_prefix("0b").or_else(|| body.strip_prefix("0B")) {
        i128::from_str_radix(bin, 2)
    } else {
        body.parse::<i128>()
    }
    .map_err(|_| CodegenError::unsupported(&format!("inline asm immediate `{tok}`")))?;
    if neg {
        mag.checked_neg()
            .ok_or_else(|| CodegenError::unsupported(&format!("inline asm immediate `{tok}` out of range")))
    } else {
        Ok(mag)
    }
}

fn check_imm_for_size(v: i128, size: Size) -> Result<u64, CodegenError> {
    match size {
        Size::W => {
            if let Ok(u) = u32::try_from(v) {
                Ok(u64::from(u))
            } else if let Ok(s) = i32::try_from(v) {
                Ok(u64::from(s as u32))
            } else {
                Err(CodegenError::unsupported(&format!(
                    "inline asm immediate `{v}` out of 32-bit range"
                )))
            }
        }
        Size::X => {
            if let Ok(u) = u64::try_from(v) {
                Ok(u)
            } else if let Ok(s) = i64::try_from(v) {
                Ok(s as u64)
            } else {
                Err(CodegenError::unsupported(&format!(
                    "inline asm immediate `{v}` out of 64-bit range"
                )))
            }
        }
    }
}

fn parse_rhs(tok: &str, expected_size: Size, slots: &[ArgSlot]) -> Result<AsmRhs, CodegenError> {
    let t = tok.trim();
    if t.starts_with('#')
        || t.starts_with('-')
        || t.as_bytes().first().is_some_and(u8::is_ascii_digit)
    {
        let v = parse_imm(t, slots)?;
        return Ok(AsmRhs::Imm(check_imm_for_size(v, expected_size)?));
    }
    if let Some((idx, None)) = parse_placeholder(t)
        && let Some(ArgSlot::Const(v)) = slots.get(idx)
    {
        return Ok(AsmRhs::Imm(check_imm_for_size(*v, expected_size)?));
    }
    let (r, sz) = parse_gpr_operand(t, slots)?;
    check_same_size(expected_size, sz, "alu")?;
    Ok(AsmRhs::Reg(r))
}

/// Dry-runs AArch64 encoding for `step` with `x0`/`v0` substituted for dynamic operands
/// while preserving fixed `SP`/`ZR` registers so every illegal register-31 slot fails closed.
fn validate_asm_step(step: &AsmStep, stmt: &str) -> Result<(), CodegenError> {
    let dummy_g = |r: AsmGpr| match r {
        AsmGpr::Op(_) => Gpr::new(0),
        AsmGpr::Fixed(g) => g,
    };
    let dummy_f = |r: AsmFpr| match r {
        AsmFpr::Op(_) => PhysVReg::new(0),
        AsmFpr::Fixed(v) => v,
    };
    let check = |inst: &A64Inst| -> Result<(), CodegenError> {
        try_encode(inst).map(|_| ()).map_err(|err| {
            CodegenError::unsupported(&format!("inline asm `{stmt}`: {err}"))
        })
    };
    match *step {
        AsmStep::Raw(inst) => check(&inst),
        AsmStep::RawVec3 {
            base_word,
            rd,
            rn,
            rm,
            rm_low16,
        } => {
            let rm_v = dummy_f(rm);
            if rm_low16 && rm_v.hw() >= 16 {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm `{stmt}`: indexed .h operand requires v0..v15"
                )));
            }
            let rm_bits = if rm_low16 { rm_v.hw() & 0xF } else { rm_v.hw() };
            check(&A64Inst::RawWord(
                base_word | (rm_bits << 16) | (dummy_f(rn).hw() << 5) | dummy_f(rd).hw(),
            ))
        }
        AsmStep::Mrs { rt, reg } => check(&A64Inst::Mrs { rt: dummy_g(rt), reg }),
        AsmStep::Msr { reg, rt } => check(&A64Inst::Msr { reg, rt: dummy_g(rt) }),
        AsmStep::Mov { size, rd, src } => {
            let rd = dummy_g(rd);
            match src {
                AsmRhs::Reg(rn) => check(&A64Inst::mov(size, rd, dummy_g(rn))),
                AsmRhs::Imm(v) => {
                    if rd.is_sp() || rd.is_zr() {
                        return Err(CodegenError::unsupported(&format!(
                            "inline asm `{stmt}`: SP/ZR not allowed as immediate `mov` destination"
                        )));
                    }
                    for inst in materialize_imm64(rd, v, size).iter() {
                        check(inst)?;
                    }
                    Ok(())
                }
            }
        }
        AsmStep::UnOp { op, size, rd, rn } => {
            let rd = dummy_g(rd);
            let rn = dummy_g(rn);
            let inst = match op {
                AsmUnOp::Mvn => A64Inst::mvn(size, rd, rn),
                AsmUnOp::Neg => A64Inst::neg(size, rd, rn),
                AsmUnOp::Rbit => A64Inst::DataProc1 { op: DataProc1Op::Rbit, size, rd, rn },
                AsmUnOp::Rev => A64Inst::DataProc1 { op: DataProc1Op::Rev, size, rd, rn },
                AsmUnOp::Rev16 => A64Inst::DataProc1 { op: DataProc1Op::Rev16, size, rd, rn },
                AsmUnOp::Rev32 => A64Inst::DataProc1 { op: DataProc1Op::Rev32, size, rd, rn },
                AsmUnOp::Clz => A64Inst::DataProc1 { op: DataProc1Op::Clz, size, rd, rn },
            };
            check(&inst)
        }
        AsmStep::DataProc2(op, size, rd, rn, rm) => check(&A64Inst::DataProc2 {
            op,
            size,
            rd: dummy_g(rd),
            rn: dummy_g(rn),
            rm: dummy_g(rm),
        }),
        AsmStep::DataProc3(op, size, rd, rn, rm, ra) => check(&A64Inst::DataProc3 {
            op,
            size,
            rd: dummy_g(rd),
            rn: dummy_g(rn),
            rm: dummy_g(rm),
            ra: dummy_g(ra),
        }),
        AsmStep::AddSub { op, size, rd, rn, rhs } => {
            let rd = dummy_g(rd);
            let rn = dummy_g(rn);
            let inst = match rhs {
                AsmRhs::Reg(rm) => A64Inst::add_reg(op, size, rd, rn, dummy_g(rm)),
                AsmRhs::Imm(v) => {
                    let (imm12, lsl12) = if v < 4096 {
                        (v as u16, false)
                    } else {
                        ((v >> 12) as u16, true)
                    };
                    A64Inst::AddSubImm { op, size, rd, rn, imm12, lsl12 }
                }
            };
            check(&inst)
        }
        AsmStep::Logic { op, size, rd, rn, rhs } => {
            let rd = dummy_g(rd);
            let rn = dummy_g(rn);
            let inst = match rhs {
                AsmRhs::Reg(rm) => A64Inst::logic(op, size, rd, rn, dummy_g(rm)),
                AsmRhs::Imm(v) => {
                    let iop = match op {
                        LogicOp::And => LogicImmOp::And,
                        LogicOp::Orr => LogicImmOp::Orr,
                        LogicOp::Eor => LogicImmOp::Eor,
                        LogicOp::Ands => LogicImmOp::Ands,
                        _ => {
                            return Err(CodegenError::unsupported(&format!(
                                "inline asm `{stmt}`: immediate form unsupported"
                            )));
                        }
                    };
                    A64Inst::logic_imm(iop, size, rd, rn, v).ok_or_else(|| {
                        CodegenError::unsupported(&format!(
                            "inline asm `{stmt}`: invalid bitmask immediate"
                        ))
                    })?
                }
            };
            check(&inst)
        }
        AsmStep::Shift { shift, size, rd, rn, rhs } => {
            let rd = dummy_g(rd);
            let rn = dummy_g(rn);
            let inst = match rhs {
                AsmRhs::Reg(rm) => A64Inst::shift_reg(shift, size, rd, rn, dummy_g(rm)),
                AsmRhs::Imm(v) => {
                    let sh = v as u8;
                    match shift {
                        Shift::Lsl => A64Inst::lsl_imm(size, rd, rn, sh),
                        Shift::Lsr => A64Inst::lsr_imm(size, rd, rn, sh),
                        Shift::Asr => A64Inst::asr_imm(size, rd, rn, sh),
                        Shift::Ror => A64Inst::ror_imm(size, rd, rn, sh),
                    }
                }
            };
            check(&inst)
        }
        AsmStep::Cmp { is_cmn, size, rn, rhs } => {
            let rn = dummy_g(rn);
            let op = if is_cmn { AddSubOp::Adds } else { AddSubOp::Subs };
            let inst = match rhs {
                AsmRhs::Reg(rm) => A64Inst::add_reg(op, size, Gpr::ZR, rn, dummy_g(rm)),
                AsmRhs::Imm(v) => {
                    let (imm12, lsl12) = if v < 4096 {
                        (v as u16, false)
                    } else {
                        ((v >> 12) as u16, true)
                    };
                    A64Inst::AddSubImm { op, size, rd: Gpr::ZR, rn, imm12, lsl12 }
                }
            };
            check(&inst)
        }
        AsmStep::Tst { size, rn, rhs } => {
            let rn = dummy_g(rn);
            let inst = match rhs {
                AsmRhs::Reg(rm) => A64Inst::tst(size, rn, dummy_g(rm)),
                AsmRhs::Imm(v) => A64Inst::logic_imm(LogicImmOp::Ands, size, Gpr::ZR, rn, v)
                    .ok_or_else(|| {
                        CodegenError::unsupported(&format!(
                            "inline asm `{stmt}`: invalid bitmask immediate"
                        ))
                    })?,
            };
            check(&inst)
        }
        AsmStep::LdSt { load, op, rt, rn, off } => {
            let rn = dummy_g(rn);
            let mode = match off {
                AsmMemOff::Imm(_) => AddrMode::Scaled(0),
                AsmMemOff::Reg {
                    rm,
                    extend,
                    shifted,
                } => AddrMode::Reg {
                    rm: dummy_g(rm),
                    extend,
                    shifted,
                },
            };
            match (op, rt) {
                (MemOp::Int(iop), AsmDataReg::Gpr(g)) => {
                    check(&A64Inst::ldst(iop, dummy_g(g), rn, mode))
                }
                (MemOp::Fp(fsz), AsmDataReg::Fpr(f)) => check(&A64Inst::LoadStoreFp {
                    load,
                    size: fsz,
                    rt: dummy_f(f),
                    rn,
                    mode,
                }),
                _ => Err(CodegenError::unsupported(&format!(
                    "inline asm `{stmt}`: register class mismatch"
                ))),
            }
        }
        AsmStep::Prfm {
            prfop,
            rn,
            off,
            unscaled,
        } => {
            let rn = dummy_g(rn);
            let mode = match off {
                AsmMemOff::Imm(offset) if unscaled => AddrMode::Unscaled(offset as i16),
                AsmMemOff::Imm(_) => AddrMode::Scaled(0),
                AsmMemOff::Reg {
                    rm,
                    extend,
                    shifted,
                } => AddrMode::Reg {
                    rm: dummy_g(rm),
                    extend,
                    shifted,
                },
            };
            check(&A64Inst::Prfm { prfop, rn, mode })
        }
        AsmStep::VMov { rd, rn } => check(&A64Inst::vmov(dummy_f(rd), dummy_f(rn))),
        AsmStep::VecBin(op, arr, rd, rn, rm) => {
            check(&A64Inst::vec(op, arr, dummy_f(rd), dummy_f(rn), dummy_f(rm)))
        }
        AsmStep::VecIndexed(op, arr, rd, rn, rm, index) => check(&A64Inst::VecIndexed {
            op,
            arr,
            rd: dummy_f(rd),
            rn: dummy_f(rn),
            rm: dummy_f(rm),
            index,
        }),
        AsmStep::VecDupElem(arr, rd, rn, index) => check(&A64Inst::VecDupElement {
            arr,
            rd: dummy_f(rd),
            rn: dummy_f(rn),
            index,
        }),
        AsmStep::VecUn(op, arr, rd, rn) => {
            check(&A64Inst::vec_un(op, arr, dummy_f(rd), dummy_f(rn)))
        }
        AsmStep::VecShiftImm(op, arr, rd, rn, shift) => check(&A64Inst::VecShiftImm {
            op,
            arr,
            rd: dummy_f(rd),
            rn: dummy_f(rn),
            shift,
        }),
        AsmStep::Crypto2(op, rd, rn) => check(&A64Inst::Crypto2 {
            op,
            rd: dummy_f(rd),
            rn: dummy_f(rn),
        }),
        AsmStep::Crypto3(op, rd, rn, rm) => check(&A64Inst::Crypto3 {
            op,
            rd: dummy_f(rd),
            rn: dummy_f(rn),
            rm: dummy_f(rm),
        }),
        AsmStep::FpUnary { op, size, rd, rn } => check(&A64Inst::FpUnary {
            op,
            size,
            rd: dummy_f(rd),
            rn: dummy_f(rn),
        }),
        AsmStep::FpBinary {
            op,
            size,
            rd,
            rn,
            rm,
        } => check(&A64Inst::FpBinary {
            op,
            size,
            rd: dummy_f(rd),
            rn: dummy_f(rn),
            rm: dummy_f(rm),
        }),
        AsmStep::FpTernary(op, size, rd, rn, rm, ra) => check(&A64Inst::FpTernary {
            op,
            size,
            rd: dummy_f(rd),
            rn: dummy_f(rn),
            rm: dummy_f(rm),
            ra: dummy_f(ra),
        }),
        AsmStep::FpCvt { from, to, rd, rn } => check(&A64Inst::FpCvt {
            from,
            to,
            rd: dummy_f(rd),
            rn: dummy_f(rn),
        }),
        AsmStep::CondSelect {
            op,
            size,
            rd,
            rn,
            rm,
            cond,
        } => check(&A64Inst::CondSelect {
            op,
            size,
            rd: dummy_g(rd),
            rn: dummy_g(rn),
            rm: dummy_g(rm),
            cond,
        }),
        AsmStep::CondCompare(op, size, rn, rhs, nzcv, cond) => {
            let rhs = match rhs {
                AsmRhs::Reg(rm) => CcmpRhs::Reg(dummy_g(rm)),
                AsmRhs::Imm(v) => CcmpRhs::Imm(v as u8),
            };
            check(&A64Inst::CondCompare {
                op,
                size,
                rn: dummy_g(rn),
                rhs,
                nzcv,
                cond,
            })
        }
        AsmStep::AddSubCarry {
            op,
            size,
            rd,
            rn,
            rm,
        } => check(&A64Inst::AddSubCarry {
            op,
            size,
            rd: dummy_g(rd),
            rn: dummy_g(rn),
            rm: dummy_g(rm),
        }),
        AsmStep::LoadAcquire { size, rt, rn } => check(&A64Inst::LoadAcquire {
            size,
            rt: dummy_g(rt),
            rn: dummy_g(rn),
        }),
        AsmStep::StoreRelease { size, rt, rn } => check(&A64Inst::StoreRelease {
            size,
            rt: dummy_g(rt),
            rn: dummy_g(rn),
        }),
        AsmStep::LoadStorePair {
            op,
            rt,
            rt2,
            rn,
            mode,
            offset,
        } => {
            let r1 = dummy_g(rt);
            let r2 = match rt2 {
                AsmGpr::Op(_) => {
                    if r1 == Gpr::new(1) {
                        Gpr::new(2)
                    } else {
                        Gpr::new(1)
                    }
                }
                AsmGpr::Fixed(g) => g,
            };
            let base = match rn {
                AsmGpr::Op(_) => Gpr::new(3),
                AsmGpr::Fixed(g) => g,
            };
            check(&A64Inst::LoadStorePair {
                op,
                rt: r1,
                rt2: r2,
                rn: base,
                mode,
                offset,
            })
        }
        AsmStep::LoadStorePairFp {
            load,
            size,
            rt,
            rt2,
            rn,
            mode,
            offset,
        } => {
            let v1 = dummy_f(rt);
            let v2 = match rt2 {
                AsmFpr::Op(_) => {
                    if v1 == PhysVReg::new(1) {
                        PhysVReg::new(2)
                    } else {
                        PhysVReg::new(1)
                    }
                }
                AsmFpr::Fixed(v) => v,
            };
            check(&A64Inst::LoadStorePairFp {
                load,
                size,
                rt: v1,
                rt2: v2,
                rn: dummy_g(rn),
                mode,
                offset,
            })
        }
        AsmStep::RawGpr { .. } => Ok(()), // Operand widths and immediates checked when encoding the base word.
        AsmStep::SysCache { base_word, rt } => {
            let rt = dummy_g(rt);
            if rt.is_sp() {
                return Err(CodegenError::unsupported("inline asm cache op cannot use SP"));
            }
            check(&A64Inst::RawWord(base_word | rt.hw()))
        }
        AsmStep::LoadExclusive {
            acquire,
            size,
            rt,
            rn,
        } => check(&A64Inst::LoadExclusive {
            acquire,
            size,
            rt: dummy_g(rt),
            rn: dummy_g(rn),
        }),
        AsmStep::StoreExclusive {
            release,
            size,
            rs,
            rt,
            rn,
        } => check(&A64Inst::StoreExclusive {
            release,
            size,
            rs: dummy_g(rs),
            rt: dummy_g(rt),
            rn: dummy_g(rn),
        }),
        AsmStep::LoadExclusivePair {
            acquire,
            size,
            rt,
            rt2,
            rn,
        } => {
            let r1 = dummy_g(rt);
            let r2 = match rt2 {
                AsmGpr::Op(_) => {
                    if r1 == Gpr::new(1) {
                        Gpr::new(2)
                    } else {
                        Gpr::new(1)
                    }
                }
                AsmGpr::Fixed(g) => g,
            };
            check(&A64Inst::LoadExclusivePair {
                acquire,
                size,
                rt: r1,
                rt2: r2,
                rn: dummy_g(rn),
            })
        }
        AsmStep::StoreExclusivePair {
            release,
            size,
            rs,
            rt,
            rt2,
            rn,
        } => check(&A64Inst::StoreExclusivePair {
            release,
            size,
            rs: dummy_g(rs),
            rt: dummy_g(rt),
            rt2: dummy_g(rt2),
            rn: dummy_g(rn),
        }),
        AsmStep::Cas(size, acquire, release, rs, rt, rn) => check(&A64Inst::Cas {
            size,
            acquire,
            release,
            rs: dummy_g(rs),
            rt: dummy_g(rt),
            rn: dummy_g(rn),
        }),
        AsmStep::Casp(size, acquire, release, rs, rt, rn) => check(&A64Inst::Casp {
            size,
            acquire,
            release,
            rs: dummy_g(rs),
            rt: dummy_g(rt),
            rn: dummy_g(rn),
        }),
        AsmStep::LoadStorePairOrdered { load, rt, rt2, rn } => {
            let r1 = dummy_g(rt);
            let r2 = match rt2 {
                AsmGpr::Op(_) => {
                    if r1 == Gpr::new(1) {
                        Gpr::new(2)
                    } else {
                        Gpr::new(1)
                    }
                }
                AsmGpr::Fixed(g) => g,
            };
            check(&A64Inst::LoadStorePairOrdered {
                load,
                rt: r1,
                rt2: r2,
                rn: dummy_g(rn),
            })
        }
        AsmStep::AtomicPair128(op, acquire, release, rt, rt2, rn) => check(&A64Inst::AtomicPair128 {
            op,
            acquire,
            release,
            rt: dummy_g(rt),
            rt2: dummy_g(rt2),
            rn: dummy_g(rn),
        }),
        AsmStep::Label(_) => Ok(()),
        AsmStep::BranchSym(_) => check(&A64Inst::B { offset: 0 }),
        AsmStep::CallSym(_) => check(&A64Inst::Bl { offset: 0 }),
        AsmStep::Branch { cond, .. } => match cond {
            Some(cond) => check(&A64Inst::BCond { cond, offset: 0 }),
            None => check(&A64Inst::B { offset: 0 }),
        },
        AsmStep::Bl { .. } => check(&A64Inst::Bl { offset: 0 }),
        AsmStep::Cbz {
            size,
            nonzero,
            rt,
            ..
        } => check(&A64Inst::Cbz {
            nonzero,
            size,
            rt: dummy_g(rt),
            offset: 0,
        }),
        AsmStep::Adr { rd, .. } => check(&A64Inst::Adr {
            rd: dummy_g(rd),
            offset: 0,
        }),
        AsmStep::Ret(rn) => check(&A64Inst::Ret { rn: dummy_g(rn) }),
        AsmStep::Br(rn) => check(&A64Inst::Br { rn: dummy_g(rn) }),
        AsmStep::Blr(rn) => check(&A64Inst::Blr { rn: dummy_g(rn) }),
        AsmStep::AdrpSym { rd, .. } => check(&A64Inst::Adrp { rd: dummy_g(rd), pages: 0 }),
        AsmStep::AddPageOffSym { rd, rn, .. } => check(&A64Inst::add_imm(AddSubOp::Add, Size::X, dummy_g(rd), dummy_g(rn), 0)),
        AsmStep::Deferred(_) | AsmStep::ReferenceSym(_) | AsmStep::Align(_) => Ok(()),
    }
}

/// Parses a single register-concrete AArch64 assembly statement (used by `global_asm!`).
pub(crate) fn parse_fixed_asm_statement(stmt: &str) -> Result<AsmStep, CodegenError> {
    match parse_statement(stmt, &[])? {
        ParsedStmt::Step(step) => Ok(step),
        ParsedStmt::Branch { .. }
        | ParsedStmt::Bl { .. }
        | ParsedStmt::Cbz { .. }
        | ParsedStmt::Adr { .. } => {
            Err(CodegenError::unsupported(&format!(
                "global_asm numeric branch `{stmt}`"
            )))
        }
    }
}

/// Parses a fixed (non-placeholder) AArch64 GPR name (`x0..x30`, `w0..w30`, `sp`, `wsp`, `xzr`, `wzr`, `fp`, `lr`).
pub(crate) fn parse_fixed_gpr(tok: &str) -> Result<(Gpr, Size), CodegenError> {
    match parse_gpr_operand(tok, &[])? {
        (AsmGpr::Fixed(g), sz) => Ok((g, sz)),
        (AsmGpr::Op(_), _) => Err(CodegenError::unsupported(&format!(
            "global_asm placeholder operand `{tok}`"
        ))),
    }
}

/// Parses an AArch64 condition code (`eq`, `ne`, `cs`/`hs`, `cc`/`lo`, ...).
pub(crate) fn parse_cond_code(s: &str) -> Option<Cond> {
    parse_cond_opt(s)
}

/// Splits an assembly operand list on top-level commas (outside `[...]`).
pub(crate) fn split_asm_operands(s: &str) -> Vec<&str> {
    split_operands(s)
}

fn parse_ldst_mem_operand(
    tok: &str,
    slots: &[ArgSlot],
    log2_size: u32,
) -> Result<(AsmGpr, AsmMemOff), CodegenError> {
    let inner = tok
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| CodegenError::unsupported(&format!("inline asm memory operand `{tok}`")))?;
    let parts = split_operands(inner);
    match parts.as_slice() {
        [base] => {
            let (rn, sz) = parse_gpr_operand(base, slots)?;
            if sz != Size::X {
                return Err(CodegenError::unsupported("inline asm base address must be 64-bit"));
            }
            Ok((rn, AsmMemOff::Imm(0)))
        }
        [base, second] => {
            let (rn, sz) = parse_gpr_operand(base, slots)?;
            if sz != Size::X {
                return Err(CodegenError::unsupported("inline asm base address must be 64-bit"));
            }
            let s = second.trim();
            let is_const_placeholder = parse_placeholder(s)
                .is_some_and(|(idx, m)| m.is_none() && matches!(slots.get(idx), Some(ArgSlot::Const(_))));
            if s.starts_with('#')
                || s.starts_with('-')
                || s.as_bytes().first().is_some_and(u8::is_ascii_digit)
                || is_const_placeholder
            {
                let imm = parse_imm(s, slots)?;
                let off64 = i64::try_from(imm).map_err(|_| {
                    CodegenError::unsupported(&format!("inline asm memory offset `{imm}` out of range"))
                })?;
                return Ok((rn, AsmMemOff::Imm(off64)));
            }
            let (rm, idx_sz) = parse_gpr_operand(s, slots)?;
            if idx_sz != Size::X {
                return Err(CodegenError::unsupported(&format!(
                    "inline asm register-indexed memory operand `{tok}` requires 64-bit index or explicit extend"
                )));
            }
            Ok((
                rn,
                AsmMemOff::Reg {
                    rm,
                    extend: RegExtend::Lsl,
                    shifted: false,
                },
            ))
        }
        [base, idx, ext] => {
            let (rn, sz) = parse_gpr_operand(base, slots)?;
            if sz != Size::X {
                return Err(CodegenError::unsupported("inline asm base address must be 64-bit"));
            }
            let (rm, idx_sz) = parse_gpr_operand(idx, slots)?;
            let mut ext_split = ext.trim().splitn(2, |c: char| c.is_ascii_whitespace());
            let ext_kind = ext_split.next().unwrap_or("").to_ascii_lowercase();
            let shift_part = ext_split.next().unwrap_or("").trim();
            let extend = match (ext_kind.as_str(), idx_sz) {
                ("lsl", Size::X) => RegExtend::Lsl,
                ("sxtx", Size::X) => RegExtend::Sxtx,
                ("uxtw", Size::W) => RegExtend::Uxtw,
                ("sxtw", Size::W) => RegExtend::Sxtw,
                _ => {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm memory index extend `{ext}` for `{tok}`"
                    )));
                }
            };
            let shifted = if shift_part.is_empty() {
                if extend == RegExtend::Lsl {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm memory `lsl` requires shift amount in `{tok}`"
                    )));
                }
                false
            } else {
                let sh = parse_imm(shift_part, slots)?;
                if sh == 0 {
                    false
                } else if sh == i128::from(log2_size) && log2_size > 0 {
                    true
                } else {
                    return Err(CodegenError::unsupported(&format!(
                        "inline asm memory index shift `{sh}` invalid for access size in `{tok}`"
                    )));
                }
            };
            Ok((
                rn,
                AsmMemOff::Reg {
                    rm,
                    extend,
                    shifted,
                },
            ))
        }
        _ => Err(CodegenError::unsupported(&format!(
            "inline asm memory operand `{tok}`"
        ))),
    }
}

fn parse_mem_operand(tok: &str, slots: &[ArgSlot]) -> Result<(AsmGpr, i64), CodegenError> {
    let inner = tok
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| {
            CodegenError::unsupported(&format!("inline asm memory operand `{tok}`"))
        })?;
    let parts = split_operands(inner);
    match parts.as_slice() {
        [base] => {
            let (rn, sz) = parse_gpr_operand(base, slots)?;
            if sz != Size::X {
                return Err(CodegenError::unsupported("inline asm base address must be 64-bit"));
            }
            Ok((rn, 0))
        }
        [base, off] => {
            let (rn, sz) = parse_gpr_operand(base, slots)?;
            if sz != Size::X {
                return Err(CodegenError::unsupported("inline asm base address must be 64-bit"));
            }
            let imm = parse_imm(off, slots)?;
            let off64 = i64::try_from(imm).map_err(|_| {
                CodegenError::unsupported(&format!("inline asm memory offset `{imm}` out of range"))
            })?;
            Ok((rn, off64))
        }
        _ => Err(CodegenError::unsupported(&format!(
            "inline asm memory operand `{tok}`"
        ))),
    }
}

fn parse_prfop(tok: &str, slots: &[ArgSlot]) -> Result<u8, CodegenError> {
    let norm = tok.trim().to_ascii_lowercase();
    let named = match norm.as_str() {
        "pldl1keep" => Some(0b0_0000),
        "pldl1strm" => Some(0b0_0001),
        "pldl2keep" => Some(0b0_0010),
        "pldl2strm" => Some(0b0_0011),
        "pldl3keep" => Some(0b0_0100),
        "pldl3strm" => Some(0b0_0101),
        "plil1keep" => Some(0b0_1000),
        "plil1strm" => Some(0b0_1001),
        "plil2keep" => Some(0b0_1010),
        "plil2strm" => Some(0b0_1011),
        "plil3keep" => Some(0b0_1100),
        "plil3strm" => Some(0b0_1101),
        "pstl1keep" => Some(0b1_0000),
        "pstl1strm" => Some(0b1_0001),
        "pstl2keep" => Some(0b1_0010),
        "pstl2strm" => Some(0b1_0011),
        "pstl3keep" => Some(0b1_0100),
        "pstl3strm" => Some(0b1_0101),
        _ => None,
    };
    if let Some(op) = named {
        return Ok(op);
    }
    if let Ok(imm) = parse_imm(tok, slots)
        && (0..=31).contains(&imm)
    {
        return Ok(imm as u8);
    }
    Err(CodegenError::unsupported(&format!(
        "inline asm prefetch op `{tok}`"
    )))
}

#[cfg(test)]
mod tests {
    use wz_ir::{
        AsmData, AsmOperandKind, AsmOptions, CallingConv, FunctionBuilder, Module, Opcode,
        Signature, TypeId, verify_module,
    };
    use wz_target::TargetSpec;

    use crate::{ModuleCtx, compile_module};

    #[test]
    fn prfm_and_prfum_inline_asm_encode_exact_words() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64],
            vec![],
            CallingConv::AppleAapcs64,
        );
        let fid = m.define_function("asm_prfm", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let p0 = f.params[0];
        let p1 = f.params[1];
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        b.inline_asm(
            AsmData {
                template: concat!(
                    "prfm pldl1keep, [{0}]\n",
                    "prfm pldl1keep, [{0}, #64]\n",
                    "prfm pstl2strm, [sp, #16]\n",
                    "prfum pldl1keep, [{0}, #-16]\n",
                    "prfm pldl1keep, [{0}, {1}, lsl #3]"
                )
                .to_owned(),
                operands: vec![
                    AsmOperandKind::In {
                        constraint: "x0".to_owned(),
                        value: p0,
                    },
                    AsmOperandKind::In {
                        constraint: "x1".to_owned(),
                        value: p1,
                    },
                ],
                clobbers: Vec::new(),
                options: AsmOptions {
                    nostack: true,
                    preserves_flags: true,
                    ..AsmOptions::default()
                },
            },
            TypeId::VOID,
        );
        b.ret(&[]);
        verify_module(&m).expect("prfm inline asm must verify");

        let func_syms = [crate::enc::SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module(&m, &ctx).expect("wz-arm64 must compile prfm/prfum asm");
        let words: Vec<u32> = compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        for expected in [
            0xf980_0000u32, // prfm pldl1keep, [x0]
            0xf980_2000u32, // prfm pldl1keep, [x0, #64]
            0xf980_0bf3u32, // prfm pstl2strm, [sp, #16]
            0xf89f_0000u32, // prfum pldl1keep, [x0, #-16]
            0xf8a1_7800u32, // prfm pldl1keep, [x0, x1, lsl #3]
        ] {
            assert!(
                words.contains(&expected),
                "missing expected prfm word {expected:#010x} in {words:#010x?}"
            );
        }
    }

    #[test]
    fn xpaclri_generic_sysregs_pac_bti_br_and_fp_pairs_encode_exact_words() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR],
            vec![],
            CallingConv::AppleAapcs64,
        );
        let fid = m.define_function("asm_pac_sysreg_fp_pair", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let p0 = f.params[0];
        let p1 = f.params[1];
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        b.inline_asm(
            AsmData {
                template: concat!(
                    "xpaclri\n",
                    "mrs x0, S3_3_C2_C4_0\n",
                    "mrs x1, S3_3_C2_C4_1\n",
                    "mrs x2, ID_AA64ISAR0_EL1\n",
                    "mrs x3, CTR_EL0\n",
                    "stp d8, d9, [{0}, #112]\n",
                    "ldp d14, d15, [{1}, #160]\n",
                    "bti c\n",
                    "bti j\n",
                    "bti jc\n",
                    "paciasp\n",
                    "autiasp\n",
                    "stp x29, x30, [sp, -16]!\n",
                    "stp d8, d9, [sp, -16]!\n",
                    "ldp d8, d9, [sp], 16\n",
                    "ldp x29, x30, [sp], 16\n",
                    "dc cvau, x0\n",
                    "ic ivau, x1\n",
                    "dc civac, x2\n",
                    "dc zva, x3\n",
                    ".cfi_startproc simple\n",
                    ".cfi_endproc\n",
                    "adr x3, 2f\n",
                    "br x30\n",
                    "2:"
                )
                .to_owned(),
                operands: vec![
                    AsmOperandKind::In {
                        constraint: "x0".to_owned(),
                        value: p0,
                    },
                    AsmOperandKind::In {
                        constraint: "x1".to_owned(),
                        value: p1,
                    },
                ],
                clobbers: Vec::new(),
                options: AsmOptions {
                    nostack: true,
                    preserves_flags: true,
                    ..AsmOptions::default()
                },
            },
            TypeId::VOID,
        );
        b.ret(&[]);
        verify_module(&m).expect("asm must verify");

        let func_syms = [crate::enc::SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module(&m, &ctx).expect("wz-arm64 must compile new asm ops");
        let words: Vec<u32> = compiled.functions[0].bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        for expected in [
            0xd503_20ffu32, // xpaclri
            0xd53b_2400u32, // mrs x0, S3_3_C2_C4_0 (RNDR)
            0xd53b_2421u32, // mrs x1, S3_3_C2_C4_1 (RNDRRS)
            0xd538_0602u32, // mrs x2, ID_AA64ISAR0_EL1
            0xd53b_0023u32, // mrs x3, CTR_EL0
            0x6d07_2408u32, // stp d8, d9, [x0, #112]
            0x6d4a_3c2eu32, // ldp d14, d15, [x1, #160]
            0xd503_245fu32, // bti c
            0xd503_249fu32, // bti j
            0xd503_24dfu32, // bti jc
            0xd503_233fu32, // paciasp
            0xd503_23bfu32, // autiasp
            0xa9bf_7bfdu32, // stp x29, x30, [sp, #-16]!
            0x6dbf_27e8u32, // stp d8, d9, [sp, #-16]!
            0x6cc1_27e8u32, // ldp d8, d9, [sp], #16
            0xa8c1_7bfdu32, // ldp x29, x30, [sp], #16
            0xd50b_7b20u32, // dc cvau, x0
            0xd50b_7521u32, // ic ivau, x1
            0xd50b_7e22u32, // dc civac, x2
            0xd50b_7423u32, // dc zva, x3
            0x1000_0043u32, // adr x3, #8 (skips adr + br -> 2:)
            0xd61f_03c0u32, // br x30
        ] {
            assert!(
                words.contains(&expected),
                "missing expected word {expected:#010x} in {words:#010x?}"
            );
        }
    }

    #[test]
    fn widening_i16_sext_mul_add_fuses_to_smlal_and_smlal2() {
        use wz_ir::{InstFlags, LaneType, VecWidth};
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let v16 = TypeId::vec(VecWidth::V128, LaneType::I16);
        let v32 = TypeId::vec(VecWidth::V256, LaneType::I32);
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::PTR],
            vec![TypeId::I32],
            CallingConv::AppleAapcs64,
        );
        let fid = m.define_function("widening_smlal", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let p0 = f.params[0];
        let p1 = f.params[1];
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let a = b.load(p0, v16, 2);
        let w = b.load(p1, v16, 2);
        let acc0 = b.const_zero(v32);
        let ea = b.cast(Opcode::SExt, a, v32);
        let ew = b.cast(Opcode::SExt, w, v32);
        let prod = b.binop(Opcode::Mul, InstFlags::NONE, ea, ew);
        let acc1 = b.binop(Opcode::Add, InstFlags::NONE, acc0, prod);
        let sum = b.vec_reduce(Opcode::VecReduceAdd, acc1);
        b.ret(&[sum]);
        verify_module(&m).expect("widening smlal IR must verify");

        let func_syms = [crate::enc::SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module(&m, &ctx).expect("wz-arm64 must compile widening smlal");
        let words: Vec<u32> = compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        // smlal.4s mask:  (word & 0xffe0_fc00) == 0x0e60_8000
        // smlal2.4s mask: (word & 0xffe0_fc00) == 0x4e60_8000
        let has_smlal = words.iter().any(|&w| (w & 0xffe0_fc00) == 0x0e60_8000);
        let has_smlal2 = words.iter().any(|&w| (w & 0xffe0_fc00) == 0x4e60_8000);
        assert!(has_smlal, "expected smlal.4s in {words:#010x?}");
        assert!(has_smlal2, "expected smlal2.4s in {words:#010x?}");
    }

    #[test]
    fn token_multi_output_inline_asm_four_outputs_and_narrow_zext() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64],
            vec![TypeId::I64],
            CallingConv::AppleAapcs64,
        );
        let fid = m.define_function("asm_four_token_outs", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let p0 = f.params[0];
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let tok = b
            .inline_asm(
                AsmData {
                    template:
                        "add {0:x}, {4:x}, #1; add {1:w}, {4:w}, #2; mov {2:x}, {4:x}; mov {3:x}, {4:x}"
                            .to_owned(),
                    operands: vec![
                        AsmOperandKind::Out {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I64,
                        },
                        AsmOperandKind::LateOut {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I32,
                        },
                        AsmOperandKind::Out {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I16,
                        },
                        AsmOperandKind::Out {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I8,
                        },
                        AsmOperandKind::In {
                            constraint: "reg".to_owned(),
                            value: p0,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        nomem: true,
                        nostack: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::TOKEN,
            )
            .expect("token result");

        let o0 = b.extract_result(tok, 0);
        let o1 = b.extract_result(tok, 1);
        let o2 = b.extract_result(tok, 2);
        let o3 = b.extract_result(tok, 3);
        let o1_64 = b.cast(Opcode::ZExt, o1, TypeId::I64);
        let o2_64 = b.cast(Opcode::ZExt, o2, TypeId::I64);
        let o3_64 = b.cast(Opcode::ZExt, o3, TypeId::I64);
        let s01 = b.add(o0, o1_64);
        let s23 = b.add(o2_64, o3_64);
        let sum = b.add(s01, s23);
        b.ret(&[sum]);

        verify_module(&m).expect("4-output TOKEN inline asm must verify");

        let func_syms = [crate::enc::SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module(&m, &ctx).expect("wz-arm64 must compile 4-output TOKEN asm");
        let bytes = &compiled.functions[0].bytes;
        let ws: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // Verify narrow i8 (`and wD, wN, #0xff`) and i16 (`and wD, wN, #0xffff`) canonicalization.
        assert!(
            ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1200_1C00),
            "expected `and w, #0xff` zext for i8 output in 4-output TOKEN asm: {ws:#x?}"
        );
        assert!(
            ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x1200_3C00),
            "expected `and w, #0xffff` zext for i16 output in 4-output TOKEN asm: {ws:#x?}"
        );
    }

    #[test]
    fn aarch64_wrapped_constraints_and_block_comment_barriers() {
        use super::{Os, ParsedConstraint, RegClass, parse_constraint, parse_template};
        assert!(matches!(
            parse_constraint("AArch64(reg)", Os::MacOs),
            Ok(ParsedConstraint::AnyReg(RegClass::Gpr64))
        ));
        assert!(matches!(
            parse_constraint("AArch64(vreg)", Os::MacOs),
            Ok(ParsedConstraint::AnyReg(RegClass::Vec128))
        ));
        assert!(matches!(
            parse_constraint("AArch64(vreg_low16)", Os::MacOs),
            Ok(ParsedConstraint::VRegLow16)
        ));
        assert!(parse_template("/*${0}*/", &[]).unwrap().0.is_empty());
        assert!(parse_template("/*${0:w}*/", &[]).unwrap().0.is_empty());
        assert!(parse_template("/*${0:v}*/", &[]).unwrap().0.is_empty());
        assert_eq!(
            parse_template("/* line1\n${0}*/ nop /* tail */ ; yield", &[])
                .unwrap()
                .0
                .len(),
            2
        );
        assert_eq!(
            parse_template("// /* not a block\nnop", &[]).unwrap().0.len(),
            1
        );
        assert!(parse_template("# ${0}", &[]).unwrap().0.is_empty());
        assert!(parse_template(".arch_extension lse\nnop", &[]).unwrap().0.len() == 1);
        assert!(parse_template("/* unterminated", &[]).is_err());
    }

    #[test]
    fn dit_sb_and_crc32_inline_asm_encodings_match_aarch64_spec() {
        use crate::enc::{A64Inst, DataProc2Op, Gpr, PstateField, Size, SysReg, encode};

        // Verified against `clang -target arm64-apple-darwin` + `objdump -d`.
        assert_eq!(encode(&A64Inst::Sb), 0xD503_30FF);
        assert_eq!(
            encode(&A64Inst::Mrs {
                rt: Gpr::new(0),
                reg: SysReg::Dit,
            }),
            0xD53B_42A0
        );
        assert_eq!(
            encode(&A64Inst::Msr {
                reg: SysReg::Dit,
                rt: Gpr::new(0),
            }),
            0xD51B_42A0
        );
        assert_eq!(
            encode(&A64Inst::MsrImm {
                field: PstateField::Dit,
                imm: 0,
            }),
            0xD503_405F
        );
        assert_eq!(
            encode(&A64Inst::MsrImm {
                field: PstateField::Dit,
                imm: 1,
            }),
            0xD503_415F
        );
        let (r0, r1, r2) = (Gpr::new(0), Gpr::new(1), Gpr::new(2));
        for (op, sz, want) in [
            (DataProc2Op::Crc32b, Size::W, 0x1AC2_4020),
            (DataProc2Op::Crc32h, Size::W, 0x1AC2_4420),
            (DataProc2Op::Crc32w, Size::W, 0x1AC2_4820),
            (DataProc2Op::Crc32x, Size::X, 0x9AC2_4C20),
            (DataProc2Op::Crc32cb, Size::W, 0x1AC2_5020),
            (DataProc2Op::Crc32ch, Size::W, 0x1AC2_5420),
            (DataProc2Op::Crc32cw, Size::W, 0x1AC2_5820),
            (DataProc2Op::Crc32cx, Size::X, 0x9AC2_5C20),
        ] {
            assert_eq!(
                encode(&A64Inst::DataProc2 {
                    op,
                    size: sz,
                    rd: r0,
                    rn: r1,
                    rm: r2,
                }),
                want
            );
        }

        // End-to-end compile through `inline_asm` template parser + regalloc + emitter.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I32, TypeId::I64],
            vec![TypeId::I32],
            CallingConv::AppleAapcs64,
        );
        let fid = m.define_function("asm_dit_and_crc32", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let p_crc = f.params[0];
        let p_data = f.params[1];
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let saved_dit = b
            .inline_asm(
                AsmData {
                    template: "mrs {0:x}, dit\nmsr dit, #1\nsb\ndsb nsh\nisb sy".to_owned(),
                    operands: vec![AsmOperandKind::LateOut {
                        constraint: "reg".to_owned(),
                        ty: TypeId::I64,
                    }],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        nostack: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::I64,
            )
            .unwrap();
        let crc_out = b
            .inline_asm(
                AsmData {
                    template: "crc32b ${0:w}, ${0:w}, ${1:w}; crc32h ${0:w}, ${0:w}, ${1:w}; crc32w ${0:w}, ${0:w}, ${1:w}; crc32x ${0:w}, ${0:w}, ${1:x}; crc32cw ${0:w}, ${0:w}, ${1:w}".to_owned(),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "reg".to_owned(),
                            in_value: p_crc,
                            out_ty: TypeId::I32,
                        },
                        AsmOperandKind::In {
                            constraint: "reg".to_owned(),
                            value: p_data,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::I32,
            )
            .unwrap();
        let _ = b.inline_asm(
            AsmData {
                template: "msr dit, {0:x}".to_owned(),
                operands: vec![AsmOperandKind::In {
                    constraint: "reg".to_owned(),
                    value: saved_dit,
                }],
                clobbers: Vec::new(),
                options: AsmOptions {
                    nostack: true,
                    ..AsmOptions::default()
                },
            },
            TypeId::VOID,
        );
        b.ret(&[crc_out]);
        verify_module(&m).expect("dit/sb/crc32 asm module must verify");

        let func_syms = [crate::enc::SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module(&m, &ctx).expect("wz-arm64 must compile dit/sb/crc32 asm");
        let ws: Vec<u32> = compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert!(ws.contains(&0xD503_415F), "missing `msr dit, #1`: {ws:#x?}");
        assert!(ws.contains(&0xD503_30FF), "missing `sb`: {ws:#x?}");
        assert!(
            ws.iter().any(|&w| (w & 0xFFFF_FFE0) == 0xD53B_42A0),
            "missing `mrs x, dit`: {ws:#x?}"
        );
        assert!(
            ws.iter().any(|&w| (w & 0xFFFF_FFE0) == 0xD51B_42A0),
            "missing `msr dit, x`: {ws:#x?}"
        );
        assert!(
            ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x1AC0_4800),
            "missing `crc32w`: {ws:#x?}"
        );
        assert!(
            ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x9AC0_4C00),
            "missing `crc32x`: {ws:#x?}"
        );
    }

    #[test]
    fn neon_cmeq_and_shrn_inline_asm_compiles_cleanly() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::V128_I8, TypeId::V128_I8],
            vec![TypeId::V128_I8],
            CallingConv::AppleAapcs64,
        );
        let fid = m.define_function("asm_neon_ct_eq", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let pa = f.params[0];
        let pb = f.params[1];
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let eq = b
            .inline_asm(
                AsmData {
                    template: "cmeq ${0:v}.16b, ${1:v}.16b, ${2:v}.16b".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::V128_I8,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: pa,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: pb,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::V128_I8,
            )
            .unwrap();
        let masked = b
            .inline_asm(
                AsmData {
                    template: "and ${0:v}.16b, ${1:v}.16b, ${2:v}.16b".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::V128_I8,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: eq,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: pa,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::V128_I8,
            )
            .unwrap();
        let shrunk = b
            .inline_asm(
                AsmData {
                    template: "shrn ${0:v}.8b, ${1:v}.8h, #{2}".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::V128_I8,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: masked,
                        },
                        AsmOperandKind::Const(4),
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::V128_I8,
            )
            .unwrap();
        b.ret(&[shrunk]);
        verify_module(&m).expect("neon cmeq/and/shrn module must verify");

        let func_syms = [crate::enc::SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module(&m, &ctx).expect("wz-arm64 must compile cmeq/and/shrn asm");
        let ws: Vec<u32> = compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // `shrn vD.8b, vN.8h, #4` -> 0x0F0C_8400 | (rn << 5) | rd
        assert!(
            ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x0F0C_8400),
            "missing `shrn v.8b, v.8h, #4`: {ws:#x?}"
        );
    }

    #[test]
    fn armv8_crypto_encodings_and_vreg_gpr_fmov_coercion() {
        use crate::enc::{A64Inst, Crypto2Op, Crypto3Op, VReg as PhysVReg, encode};

        let (v0, v1, v2) = (PhysVReg::new(0), PhysVReg::new(1), PhysVReg::new(2));
        for (op, want) in [
            (Crypto2Op::Aese, 0x4E28_4820),
            (Crypto2Op::Aesd, 0x4E28_5820),
            (Crypto2Op::Aesmc, 0x4E28_6820),
            (Crypto2Op::Aesimc, 0x4E28_7820),
            (Crypto2Op::Sha1h, 0x5E28_0820),
            (Crypto2Op::Sha1su1, 0x5E28_1820),
            (Crypto2Op::Sha256su0, 0x5E28_2820),
            (Crypto2Op::Sha512su0, 0xCEC0_8020),
        ] {
            assert_eq!(encode(&A64Inst::Crypto2 { op, rd: v0, rn: v1 }), want);
        }
        for (op, want) in [
            (Crypto3Op::Sha1c, 0x5E02_0020),
            (Crypto3Op::Sha1p, 0x5E02_1020),
            (Crypto3Op::Sha1m, 0x5E02_2020),
            (Crypto3Op::Sha1su0, 0x5E02_3020),
            (Crypto3Op::Sha256h, 0x5E02_4020),
            (Crypto3Op::Sha256h2, 0x5E02_5020),
            (Crypto3Op::Sha256su1, 0x5E02_6020),
            (Crypto3Op::Sha512h, 0xCE62_8020),
            (Crypto3Op::Sha512h2, 0xCE62_8420),
            (Crypto3Op::Sha512su1, 0xCE62_8820),
        ] {
            assert_eq!(
                encode(&A64Inst::Crypto3 {
                    op,
                    rd: v0,
                    rn: v1,
                    rm: v2,
                }),
                want
            );
        }

        // Verify `vreg` lateout with `I64` (as used by `constant_time_eq` `shrn` -> `uint8x8_t`)
        // and `sha256h` / `sha1h` with `u32` `vreg` coercion compile and verify regalloc.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::V128_I8, TypeId::I32],
            vec![TypeId::I64],
            CallingConv::AppleAapcs64,
        );
        let fid = m.define_function("asm_vreg_i64_and_sha", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let pv = f.params[0];
        let pe = f.params[1];
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let h_u32 = b
            .inline_asm(
                AsmData {
                    template: "sha1h {0:s}, {1:s}".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "AArch64(vreg)".to_owned(),
                            ty: TypeId::I32,
                        },
                        AsmOperandKind::In {
                            constraint: "AArch64(vreg)".to_owned(),
                            value: pe,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::I32,
            )
            .unwrap();
        let mask_u64 = b
            .inline_asm(
                AsmData {
                    template: "shrn ${0:v}.8b, ${1:v}.8h, #{2}".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "AArch64(vreg)".to_owned(),
                            ty: TypeId::I64,
                        },
                        AsmOperandKind::In {
                            constraint: "AArch64(vreg)".to_owned(),
                            value: pv,
                        },
                        AsmOperandKind::Const(4),
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::I64,
            )
            .unwrap();
        let h64 = b.cast(Opcode::ZExt, h_u32, TypeId::I64);
        let res = b.add(mask_u64, h64);
        b.ret(&[res]);
        verify_module(&m).expect("vreg-i64 and sha1h module must verify");

        let func_syms = [crate::enc::SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module(&m, &ctx).expect("wz-arm64 must compile vreg<->i64/i32 coercion");
        let ws: Vec<u32> = compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // `sha1h sD, sN` -> 0x5E28_0800 | (rn << 5) | rd
        assert!(
            ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x5E28_0800),
            "missing `sha1h`: {ws:#x?}"
        );
    }

    #[test]
    fn fcvtl_fcvtn_encodings_and_fp_atomic_label_inline_asm() {
        use crate::enc::{A64Inst, VArr, VReg as PhysVReg, VecUnOp, encode};

        let (v0, v1) = (PhysVReg::new(0), PhysVReg::new(1));
        // Verified against `clang -target arm64-apple-darwin` + `objdump -d`.
        for (op, arr, want) in [
            (VecUnOp::Fcvtl, VArr::S4, 0x0E21_7820),
            (VecUnOp::Fcvtl, VArr::D2, 0x0E61_7820),
            (VecUnOp::Fcvtl2, VArr::S4, 0x4E21_7820),
            (VecUnOp::Fcvtl2, VArr::D2, 0x4E61_7820),
            (VecUnOp::Fcvtn, VArr::H4, 0x0E21_6820),
            (VecUnOp::Fcvtn, VArr::S2, 0x0E61_6820),
            (VecUnOp::Fcvtn2, VArr::H8, 0x4E21_6820),
            (VecUnOp::Fcvtn2, VArr::S4, 0x4E61_6820),
        ] {
            assert_eq!(encode(&A64Inst::vec_un(op, arr, v0, v1)), want);
        }
        let (x0, x1, x2) = (
            crate::enc::Gpr::new(0),
            crate::enc::Gpr::new(1),
            crate::enc::Gpr::new(2),
        );
        assert_eq!(
            encode(&A64Inst::LoadStorePairOrdered {
                load: true,
                rt: x0,
                rt2: x1,
                rn: x2,
            }),
            0xD941_1840
        );
        assert_eq!(
            encode(&A64Inst::LoadStorePairOrdered {
                load: false,
                rt: x0,
                rt2: x1,
                rn: x2,
            }),
            0xD901_1840
        );
        for (op, a, r, want) in [
            (crate::enc::AtomicPairOp::Swpp, false, false, 0x1921_8040),
            (crate::enc::AtomicPairOp::Swpp, true, false, 0x19A1_8040),
            (crate::enc::AtomicPairOp::Swpp, false, true, 0x1961_8040),
            (crate::enc::AtomicPairOp::Swpp, true, true, 0x19E1_8040),
            (crate::enc::AtomicPairOp::Ldclrp, false, false, 0x1921_1040),
            (crate::enc::AtomicPairOp::Ldclrp, true, true, 0x19E1_1040),
            (crate::enc::AtomicPairOp::Ldsetp, false, false, 0x1921_3040),
            (crate::enc::AtomicPairOp::Ldsetp, true, true, 0x19E1_3040),
        ] {
            assert_eq!(
                encode(&A64Inst::AtomicPair128 {
                    op,
                    acquire: a,
                    release: r,
                    rt: x0,
                    rt2: x1,
                    rn: x2,
                }),
                want
            );
        }

        // End-to-end compile covering `# ${0}`, `.arch_extension`, `.inst`, numeric label loops,
        // `ldar`/`ldp`/`ldaxp`/`stlxp`/`caspal`/`csel`/`ccmp`/`adds`/`adc`/`negs`/`ngc`,
        // scalar `fcvt`/`fsqrt`/`frintn`/`fmadd`, and vector `fcvtl`/`fcvtn`.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::PTR, TypeId::I64, TypeId::F32, TypeId::V128_F32],
            vec![TypeId::I64],
            CallingConv::AppleAapcs64,
        );
        let fid = m.define_function("asm_ga_inline_asm_coverage", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let p_ptr = f.params[0];
        let p_val = f.params[1];
        let p_f32 = f.params[2];
        let p_vec = f.params[3];
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);

        // zeroize-style `# ${0}` comment barrier
        let _ = b.inline_asm(
            AsmData {
                template: "# ${0}".to_owned(),
                operands: vec![AsmOperandKind::In {
                    constraint: "reg".to_owned(),
                    value: p_ptr,
                }],
                clobbers: Vec::new(),
                options: AsmOptions {
                    nostack: true,
                    preserves_flags: true,
                    ..AsmOptions::default()
                },
            },
            TypeId::VOID,
        );

        // cmov-style uppercase condition `csel`
        let csel_out = b
            .inline_asm(
                AsmData {
                    template: "cmp ${1:x}, #0\ncsel ${0:x}, ${1:x}, ${2:x}, NE".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I64,
                        },
                        AsmOperandKind::In {
                            constraint: "reg".to_owned(),
                            value: p_val,
                        },
                        AsmOperandKind::In {
                            constraint: "reg".to_owned(),
                            value: p_ptr,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        nomem: true,
                        nostack: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::I64,
            )
            .unwrap();

        // portable-atomic-style `.arch_extension`, `ldar`, `ldp`, numeric label loop + `ldaxp`/`stlxp`/`cbnz` + `caspal`
        let atomic_tok = b
            .inline_asm(
                AsmData {
                    template: concat!(
                        ".arch_extension lse\n",
                        "ldar ${0:x}, [${2:x}]\n",
                        "ldp ${0:x}, ${1:x}, [${2:x}]\n",
                        "2:\n",
                        "ldaxp ${0:x}, ${1:x}, [${2:x}]\n",
                        "adds ${3:x}, ${0:x}, #1\n",
                        "adc ${4:x}, ${1:x}, xzr\n",
                        "stlxp ${5:w}, ${3:x}, ${4:x}, [${2:x}]\n",
                        "cbnz ${5:w}, 2b\n",
                        "caspal x6, x7, x4, x5, [${2:x}]\n",
                        "cmp ${0:x}, ${1:x}\n",
                        "ccmp ${0:x}, #0, #0, eq\n",
                        "negs ${3:x}, ${0:x}\n",
                        "ngc ${4:x}, ${1:x}\n",
                        ".inst 0xd503201f"
                    )
                    .to_owned(),
                    operands: vec![
                        AsmOperandKind::Out {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I64,
                        },
                        AsmOperandKind::Out {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I64,
                        },
                        AsmOperandKind::In {
                            constraint: "reg".to_owned(),
                            value: p_ptr,
                        },
                        AsmOperandKind::Out {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I64,
                        },
                        AsmOperandKind::Out {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I64,
                        },
                        AsmOperandKind::Out {
                            constraint: "reg".to_owned(),
                            ty: TypeId::I32,
                        },
                    ],
                    clobbers: vec!["x4".into(), "x5".into(), "x6".into(), "x7".into()],
                    options: AsmOptions {
                        nostack: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::TOKEN,
            )
            .unwrap();
        let atomic_out = b.extract_result(atomic_tok, 0);

        // libm / half style `frintn`, `fsqrt`, `fmadd`, `fcvt`, `fcvtn`, `fcvtl`
        let f_tok = b
            .inline_asm(
                AsmData {
                    template: concat!(
                        "frintn ${0:s}, ${0:s}\n",
                        "fsqrt ${0:s}, ${0:s}\n",
                        "fmadd ${0:s}, ${0:s}, ${0:s}, ${0:s}\n",
                        "fcvt ${1:h}, ${0:s}\n",
                        "fcvt ${0:s}, ${1:h}"
                    )
                    .to_owned(),
                    operands: vec![
                        AsmOperandKind::InOut {
                            constraint: "vreg".to_owned(),
                            in_value: p_f32,
                            out_ty: TypeId::F32,
                        },
                        AsmOperandKind::Out {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::F16,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::TOKEN,
            )
            .unwrap();
        let f_out = b.extract_result(f_tok, 0);

        let _v_out = b
            .inline_asm(
                AsmData {
                    template: "fcvtn ${0:v}.4h, ${1:v}.4s\nfcvtl ${0:v}.4s, ${0:v}.4h".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::V128_F32,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: p_vec,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::V128_F32,
            )
            .unwrap();

        let f_bits = b.cast(Opcode::Bitcast, f_out, TypeId::I32);
        let f_ext = b.cast(Opcode::ZExt, f_bits, TypeId::I64);
        let sum0 = b.add(csel_out, atomic_out);
        let sum = b.add(sum0, f_ext);
        b.ret(&[sum]);

        verify_module(&m).expect("GA inline asm module must verify");

        let func_syms = [crate::enc::SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        compile_module(&m, &ctx).expect("wz-arm64 must compile all GA inline asm patterns");
    }

    #[test]
    fn scalar_f16_and_i128_atomics_compile_and_verify() {
        use wz_ir::{AtomicOrder, AtomicRmwOp, InstFlags};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);

        // 1. Scalar f16 load, store, fadd, fcvt, bitcast, select
        let sig_f16 = Signature::new(
            vec![TypeId::PTR, TypeId::F16, TypeId::F16, TypeId::I1],
            vec![TypeId::F16],
            CallingConv::AppleAapcs64,
        );
        let f_f16 = m.define_function("scalar_f16_ops", sig_f16, None);
        {
            let f = m.defined_func_mut(f_f16).unwrap();
            let bb = f.create_block();
            let (p, a, b_arg, cond) = (f.params[0], f.params[1], f.params[2], f.params[3]);
            let mut bd = FunctionBuilder::new(f);
            bd.switch_to_block(bb);
            let loaded = bd.load(p, TypeId::F16, 2);
            let sum = bd.binop(Opcode::FAdd, InstFlags::NONE, loaded, a);
            let neg = bd.unop(Opcode::FNeg, InstFlags::NONE, sum);
            let abs = bd.unop(Opcode::FAbs, InstFlags::NONE, neg);
            let chosen = bd.select(cond, abs, b_arg);
            let as_f32 = bd.cast(Opcode::FPExt, chosen, TypeId::F32);
            let back_f16 = bd.cast(Opcode::FPTrunc, as_f32, TypeId::F16);
            let bits = bd.cast(Opcode::Bitcast, back_f16, TypeId::I16);
            let roundtrip = bd.cast(Opcode::Bitcast, bits, TypeId::F16);
            bd.store(p, roundtrip, 2);
            bd.ret(&[roundtrip]);
        }

        // 2. i128 atomic load, store, RMW (Add, Sub, And, Nand, Or, Xor, Xchg, Max, Min, UMax, UMin)
        let sig_a128 = Signature::new(
            vec![TypeId::PTR, TypeId::I128],
            vec![TypeId::I128],
            CallingConv::AppleAapcs64,
        );
        let f_a128 = m.define_function("atomic_i128_ops", sig_a128, None);
        {
            let f = m.defined_func_mut(f_a128).unwrap();
            let bb = f.create_block();
            let (p, v) = (f.params[0], f.params[1]);
            let mut bd = FunctionBuilder::new(f);
            bd.switch_to_block(bb);
            let loaded = bd.atomic_load(p, TypeId::I128, 16, AtomicOrder::SeqCst);
            bd.atomic_store(p, loaded, 16, AtomicOrder::SeqCst);
            let mut acc = loaded;
            for op in [
                AtomicRmwOp::Xchg,
                AtomicRmwOp::Add,
                AtomicRmwOp::Sub,
                AtomicRmwOp::And,
                AtomicRmwOp::Nand,
                AtomicRmwOp::Or,
                AtomicRmwOp::Xor,
                AtomicRmwOp::Max,
                AtomicRmwOp::Min,
                AtomicRmwOp::UMax,
                AtomicRmwOp::UMin,
            ] {
                let prev = bd.atomic_rmw(op, p, v, 16, AtomicOrder::AcqRel);
                acc = bd.add(acc, prev);
            }
            bd.ret(&[acc]);
        }

        verify_module(&m).expect("f16 and i128 atomic module must verify");
        let func_syms = [crate::enc::SymRef(0), crate::enc::SymRef(1)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 2,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        compile_module(&m, &ctx).expect("wz-arm64 must compile scalar f16 and i128 atomics");
    }

    #[test]
    fn neon_pairwise_and_64bit_sqdmulh_encodings_and_asm() {
        use crate::enc::{A64Inst, VArr, VReg as PhysVReg, VecBinOp, encode, try_encode};

        let (v0, v1, v2, v5) = (
            PhysVReg::new(0),
            PhysVReg::new(1),
            PhysVReg::new(2),
            PhysVReg::new(5),
        );
        // Exact ARMv8-A bit patterns:
        assert_eq!(encode(&A64Inst::vec(VecBinOp::Umaxp, VArr::B16, v5, v5, v5)), 0x6E25_A4A5);
        assert_eq!(encode(&A64Inst::vec(VecBinOp::Smaxp, VArr::B8, v0, v1, v2)), 0x0E22_A420);
        assert_eq!(encode(&A64Inst::vec(VecBinOp::Sminp, VArr::H4, v0, v1, v2)), 0x0E62_AC20);
        assert_eq!(encode(&A64Inst::vec(VecBinOp::Umaxp, VArr::S4, v0, v1, v2)), 0x6EA2_A420);
        assert_eq!(encode(&A64Inst::vec(VecBinOp::Uminp, VArr::S2, v0, v1, v2)), 0x2EA2_AC20);
        assert_eq!(encode(&A64Inst::vec(VecBinOp::Addp, VArr::D2, v0, v1, v2)), 0x4EE2_BC20);
        assert_eq!(encode(&A64Inst::vec(VecBinOp::Sqdmulh, VArr::H4, v0, v1, v2)), 0x0E62_B420);
        assert_eq!(encode(&A64Inst::vec(VecBinOp::Sqrdmulh, VArr::S2, v0, v1, v2)), 0x2EA2_B420);
        assert!(try_encode(&A64Inst::vec(VecBinOp::Umaxp, VArr::D2, v0, v1, v2)).is_err());

        // End-to-end compile with 64-bit `sqdmulh`/`sqrdmulh` (`2s`/`4h` with `I64` `vreg`)
        // and pairwise `umaxp`/`uminp`/`smaxp`/`sminp`/`addp` (including `addp .2d`).
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64, TypeId::V128_I8, TypeId::V128_I64],
            vec![TypeId::I64],
            CallingConv::AppleAapcs64,
        );
        let fid = m.define_function("asm_neon_pairwise_sqdmulh", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (pa, pb, pv, pd) = (f.params[0], f.params[1], f.params[2], f.params[3]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let q1 = b
            .inline_asm(
                AsmData {
                    template: "sqdmulh ${0:v}.2s, ${1:v}.2s, ${2:v}.2s".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::I64,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: pa,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: pb,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::I64,
            )
            .unwrap();
        let q2 = b
            .inline_asm(
                AsmData {
                    template: "sqrdmulh ${0:v}.4h, ${1:v}.4h, ${2:v}.4h".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::I64,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: q1,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: pb,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::I64,
            )
            .unwrap();
        let p_vec = b
            .inline_asm(
                AsmData {
                    template: concat!(
                        "umaxp ${0:v}.16b, ${1:v}.16b, ${1:v}.16b\n",
                        "uminp ${0:v}.8b, ${0:v}.8b, ${0:v}.8b\n",
                        "smaxp ${0:v}.4h, ${0:v}.4h, ${0:v}.4h\n",
                        "sminp ${0:v}.8h, ${0:v}.8h, ${0:v}.8h\n",
                        "umaxp ${0:v}.2s, ${0:v}.2s, ${0:v}.2s\n",
                        "uminp ${0:v}.4s, ${0:v}.4s, ${0:v}.4s\n",
                        "addp ${0:v}.16b, ${0:v}.16b, ${0:v}.16b\n",
                        "addp ${0:v}.2d, ${0:v}.2d, ${2:v}.2d"
                    )
                    .to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: pv,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: pd,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::V128_I64,
            )
            .unwrap();
        let lo = b.vec_extract_lane(p_vec, 0);
        let out = b.add(q2, lo);
        b.ret(&[out]);
        verify_module(&m).expect("pairwise and 64-bit sqdmulh module must verify");

        let func_syms = [crate::enc::SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module(&m, &ctx).expect("wz-arm64 must compile pairwise & sqdmulh");
        let ws: Vec<u32> = compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert!(ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x0EA0_B400), "missing sqdmulh.2s");
        assert!(ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x2E60_B400), "missing sqrdmulh.4h");
        assert!(ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x6E20_A400), "missing umaxp.16b");
        assert!(ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x4EE0_BC00), "missing addp.2d");
        // Verify lane-0 I64 VecExtractLane emits `fmov xD, dN` (0x9E66_0000).
        assert!(
            ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x9E66_0000),
            "expected `fmov xD, dN` for lane-0 I64 extract: {ws:#x?}"
        );

        // `umaxp .2d` must fail closed.
        let mut bad_m = Module::new(target);
        let bad_sig = Signature::new(
            vec![TypeId::V128_I64],
            vec![TypeId::V128_I64],
            CallingConv::AppleAapcs64,
        );
        let bad_fid = bad_m.define_function("asm_bad_umaxp_2d", bad_sig, None);
        let bad_f = bad_m.defined_func_mut(bad_fid).unwrap();
        let bad_bb = bad_f.create_block();
        let bad_p = bad_f.params[0];
        let mut bad_b = FunctionBuilder::new(bad_f);
        bad_b.switch_to_block(bad_bb);
        let bad_out = bad_b
            .inline_asm(
                AsmData {
                    template: "umaxp ${0:v}.2d, ${1:v}.2d, ${1:v}.2d".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: bad_p,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions::default(),
                },
                TypeId::V128_I64,
            )
            .unwrap();
        bad_b.ret(&[bad_out]);
        assert!(compile_module(&bad_m, &ctx).is_err(), "umaxp .2d must be rejected");
    }

    #[test]
    fn neon_64bit_uxtl_sxtl_ushr_sshr_mla_mls_asm() {
        use crate::enc::{A64Inst, VArr, VReg as PhysVReg, VecBinOp, VecShiftOp, encode};

        let (v0, v1, v2) = (PhysVReg::new(0), PhysVReg::new(1), PhysVReg::new(2));
        assert_eq!(
            encode(&A64Inst::VecShiftImm { op: VecShiftOp::Ushll, arr: VArr::B8, rd: v0, rn: v1, shift: 0 }),
            0x2F08_A420
        );
        assert_eq!(
            encode(&A64Inst::VecShiftImm { op: VecShiftOp::Sshll, arr: VArr::H4, rd: v0, rn: v1, shift: 0 }),
            0x0F10_A420
        );
        assert_eq!(
            encode(&A64Inst::VecShiftImm { op: VecShiftOp::Ushr, arr: VArr::S2, rd: v0, rn: v1, shift: 4 }),
            0x2F3C_0420
        );
        assert_eq!(
            encode(&A64Inst::VecShiftImm { op: VecShiftOp::Sshr, arr: VArr::S2, rd: v0, rn: v1, shift: 4 }),
            0x0F3C_0420
        );
        assert_eq!(
            encode(&A64Inst::vec(VecBinOp::Mla, VArr::S2, v0, v1, v2)),
            0x0EA2_9420
        );
        assert_eq!(
            encode(&A64Inst::vec(VecBinOp::Mls, VArr::S2, v0, v1, v2)),
            0x2EA2_9420
        );

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::I64, TypeId::I64, TypeId::V128_I8],
            vec![TypeId::I64],
            CallingConv::AppleAapcs64,
        );
        let fid = m.define_function("asm_neon_64bit_ops", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (pa, pb, pv) = (f.params[0], f.params[1], f.params[2]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let wide = b
            .inline_asm(
                AsmData {
                    template: concat!(
                        "uxtl ${0:v}.8h, ${1:v}.8b\n",
                        "sxtl ${0:v}.4s, ${1:v}.4h\n",
                        "uxtl2 ${0:v}.8h, ${2:v}.16b\n",
                        "sxtl2 ${0:v}.2d, ${2:v}.4s"
                    )
                    .to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: pa,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: pv,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::V128_I64,
            )
            .unwrap();
        let shifted = b
            .inline_asm(
                AsmData {
                    template: concat!(
                        "ushr ${0:v}.2s, ${1:v}.2s, #4\n",
                        "sshr ${0:v}.2s, ${0:v}.2s, #3\n",
                        "mla ${0:v}.2s, ${1:v}.2s, ${2:v}.2s\n",
                        "mls ${0:v}.2s, ${1:v}.2s, ${2:v}.2s"
                    )
                    .to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::I64,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: pa,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: pb,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::I64,
            )
            .unwrap();
        let lo = b.vec_extract_lane(wide, 0);
        let out = b.add(shifted, lo);
        b.ret(&[out]);
        verify_module(&m).expect("neon 64-bit ops module must verify");

        let func_syms = [crate::enc::SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled = compile_module(&m, &ctx).expect("wz-arm64 must compile uxtl/sxtl/ushr/sshr/mla/mls");
        let ws: Vec<u32> = compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert!(ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x2F08_A400), "missing uxtl.8h");
        assert!(ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x0F10_A400), "missing sxtl.4s");
        assert!(ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x6F08_A400), "missing uxtl2.8h");
        assert!(ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x4F20_A400), "missing sxtl2.2d");
        assert!(ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x2F3C_0400), "missing ushr.2s #4");
        assert!(ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x0F3D_0400), "missing sshr.2s #3");
        assert!(ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x0EA0_9400), "missing mla.2s");
        assert!(ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x2EA0_9400), "missing mls.2s");

        // `mla .2d` must fail closed.
        let mut bad_m = Module::new(target);
        let bad_sig = Signature::new(
            vec![TypeId::V128_I64],
            vec![TypeId::V128_I64],
            CallingConv::AppleAapcs64,
        );
        let bad_fid = bad_m.define_function("asm_bad_mla_2d", bad_sig, None);
        let bad_f = bad_m.defined_func_mut(bad_fid).unwrap();
        let bad_bb = bad_f.create_block();
        let bad_p = bad_f.params[0];
        let mut bad_b = FunctionBuilder::new(bad_f);
        bad_b.switch_to_block(bad_bb);
        let bad_out = bad_b
            .inline_asm(
                AsmData {
                    template: "mla ${0:v}.2d, ${1:v}.2d, ${1:v}.2d".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: bad_p,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions::default(),
                },
                TypeId::V128_I64,
            )
            .unwrap();
        bad_b.ret(&[bad_out]);
        assert!(compile_module(&bad_m, &ctx).is_err(), "mla .2d must be rejected");
    }

    #[test]
    fn neon_float_fcvt_frecp_frsqrt_sshl_sqxtn_encodings_and_asm() {
        use crate::enc::{
            A64Inst, FpBinOp, FpSize, FpUnaryOp, VArr, VReg as PhysVReg, VecBinOp, VecUnOp,
            encode, try_encode,
        };

        let (v0, v1, v2) = (PhysVReg::new(0), PhysVReg::new(1), PhysVReg::new(2));

        // Verified bit-for-bit against `clang -target aarch64-apple-darwin` + `objdump -d`.
        for (op, arr, want) in [
            (VecUnOp::Fcvtns, VArr::S2, 0x0E21_A820),
            (VecUnOp::Fcvtns, VArr::S4, 0x4E21_A820),
            (VecUnOp::Fcvtns, VArr::D2, 0x4E61_A820),
            (VecUnOp::Fcvtnu, VArr::S2, 0x2E21_A820),
            (VecUnOp::Fcvtnu, VArr::S4, 0x6E21_A820),
            (VecUnOp::Fcvtnu, VArr::D2, 0x6E61_A820),
            (VecUnOp::Fcvtas, VArr::S2, 0x0E21_C820),
            (VecUnOp::Fcvtas, VArr::S4, 0x4E21_C820),
            (VecUnOp::Fcvtas, VArr::D2, 0x4E61_C820),
            (VecUnOp::Fcvtau, VArr::S2, 0x2E21_C820),
            (VecUnOp::Fcvtau, VArr::S4, 0x6E21_C820),
            (VecUnOp::Fcvtau, VArr::D2, 0x6E61_C820),
            (VecUnOp::Fcvtms, VArr::S2, 0x0E21_B820),
            (VecUnOp::Fcvtms, VArr::S4, 0x4E21_B820),
            (VecUnOp::Fcvtms, VArr::D2, 0x4E61_B820),
            (VecUnOp::Fcvtmu, VArr::S2, 0x2E21_B820),
            (VecUnOp::Fcvtmu, VArr::S4, 0x6E21_B820),
            (VecUnOp::Fcvtmu, VArr::D2, 0x6E61_B820),
            (VecUnOp::Fcvtps, VArr::S2, 0x0EA1_A820),
            (VecUnOp::Fcvtps, VArr::S4, 0x4EA1_A820),
            (VecUnOp::Fcvtps, VArr::D2, 0x4EE1_A820),
            (VecUnOp::Fcvtpu, VArr::S2, 0x2EA1_A820),
            (VecUnOp::Fcvtpu, VArr::S4, 0x6EA1_A820),
            (VecUnOp::Fcvtpu, VArr::D2, 0x6EE1_A820),
            (VecUnOp::Fcvtzs, VArr::S2, 0x0EA1_B820),
            (VecUnOp::Fcvtzs, VArr::S4, 0x4EA1_B820),
            (VecUnOp::Fcvtzs, VArr::D2, 0x4EE1_B820),
            (VecUnOp::Fcvtzu, VArr::S2, 0x2EA1_B820),
            (VecUnOp::Fcvtzu, VArr::S4, 0x6EA1_B820),
            (VecUnOp::Fcvtzu, VArr::D2, 0x6EE1_B820),
            (VecUnOp::Frecpe, VArr::S2, 0x0EA1_D820),
            (VecUnOp::Frecpe, VArr::S4, 0x4EA1_D820),
            (VecUnOp::Frecpe, VArr::D2, 0x4EE1_D820),
            (VecUnOp::Frsqrte, VArr::S2, 0x2EA1_D820),
            (VecUnOp::Frsqrte, VArr::S4, 0x6EA1_D820),
            (VecUnOp::Frsqrte, VArr::D2, 0x6EE1_D820),
            (VecUnOp::Frintn, VArr::S2, 0x0E21_8820),
            (VecUnOp::Frintn, VArr::S4, 0x4E21_8820),
            (VecUnOp::Frintn, VArr::D2, 0x4E61_8820),
            (VecUnOp::Sqxtn, VArr::B8, 0x0E21_4820),
            (VecUnOp::Sqxtn, VArr::B16, 0x4E21_4820),
            (VecUnOp::Sqxtn, VArr::H4, 0x0E61_4820),
            (VecUnOp::Sqxtn, VArr::S2, 0x0EA1_4820),
            (VecUnOp::Uqxtn, VArr::B8, 0x2E21_4820),
            (VecUnOp::Uqxtn, VArr::H8, 0x6E61_4820),
            (VecUnOp::Uqxtn, VArr::S4, 0x6EA1_4820),
        ] {
            assert_eq!(
                encode(&A64Inst::vec_un(op, arr, v0, v1)),
                want,
                "{op:?}.{arr:?} encoding mismatch"
            );
        }

        for (op, arr, want) in [
            (VecBinOp::Frecps, VArr::S2, 0x0E22_FC20),
            (VecBinOp::Frecps, VArr::S4, 0x4E22_FC20),
            (VecBinOp::Frecps, VArr::D2, 0x4E62_FC20),
            (VecBinOp::Frsqrts, VArr::S2, 0x0EA2_FC20),
            (VecBinOp::Frsqrts, VArr::S4, 0x4EA2_FC20),
            (VecBinOp::Frsqrts, VArr::D2, 0x4EE2_FC20),
            (VecBinOp::Fmax, VArr::S2, 0x0E22_F420),
            (VecBinOp::Fmax, VArr::S4, 0x4E22_F420),
            (VecBinOp::Fmax, VArr::D2, 0x4E62_F420),
            (VecBinOp::Fmin, VArr::S2, 0x0EA2_F420),
            (VecBinOp::Fmin, VArr::S4, 0x4EA2_F420),
            (VecBinOp::Fmin, VArr::D2, 0x4EE2_F420),
            (VecBinOp::Fmaxnm, VArr::S2, 0x0E22_C420),
            (VecBinOp::Fmaxnm, VArr::S4, 0x4E22_C420),
            (VecBinOp::Fmaxnm, VArr::D2, 0x4E62_C420),
            (VecBinOp::Fminnm, VArr::S2, 0x0EA2_C420),
            (VecBinOp::Fminnm, VArr::S4, 0x4EA2_C420),
            (VecBinOp::Fminnm, VArr::D2, 0x4EE2_C420),
            (VecBinOp::Fmaxp, VArr::S2, 0x2E22_F420),
            (VecBinOp::Fmaxp, VArr::S4, 0x6E22_F420),
            (VecBinOp::Fmaxp, VArr::D2, 0x6E62_F420),
            (VecBinOp::Fminp, VArr::S2, 0x2EA2_F420),
            (VecBinOp::Fminp, VArr::S4, 0x6EA2_F420),
            (VecBinOp::Fminp, VArr::D2, 0x6EE2_F420),
            (VecBinOp::Fmaxnmp, VArr::S2, 0x2E22_C420),
            (VecBinOp::Fmaxnmp, VArr::S4, 0x6E22_C420),
            (VecBinOp::Fmaxnmp, VArr::D2, 0x6E62_C420),
            (VecBinOp::Fminnmp, VArr::S2, 0x2EA2_C420),
            (VecBinOp::Fminnmp, VArr::S4, 0x6EA2_C420),
            (VecBinOp::Fminnmp, VArr::D2, 0x6EE2_C420),
            (VecBinOp::Sshl, VArr::B8, 0x0E22_4420),
            (VecBinOp::Sshl, VArr::B16, 0x4E22_4420),
            (VecBinOp::Sshl, VArr::H4, 0x0E62_4420),
            (VecBinOp::Sshl, VArr::H8, 0x4E62_4420),
            (VecBinOp::Sshl, VArr::S2, 0x0EA2_4420),
            (VecBinOp::Sshl, VArr::S4, 0x4EA2_4420),
            (VecBinOp::Sshl, VArr::D2, 0x4EE2_4420),
            (VecBinOp::Ushl, VArr::B8, 0x2E22_4420),
            (VecBinOp::Ushl, VArr::B16, 0x6E22_4420),
            (VecBinOp::Ushl, VArr::D2, 0x6EE2_4420),
        ] {
            assert_eq!(
                encode(&A64Inst::vec(op, arr, v0, v1, v2)),
                want,
                "{op:?}.{arr:?} encoding mismatch"
            );
        }

        // Scalar Advanced SIMD encodings (`h`/`s`/`d`).
        for (op, sz, want) in [
            (FpUnaryOp::Frecpe, FpSize::H, 0x5EF9_D820),
            (FpUnaryOp::Frsqrte, FpSize::H, 0x7EF9_D820),
            (FpUnaryOp::Frecpe, FpSize::S, 0x5EA1_D820),
            (FpUnaryOp::Frecpe, FpSize::D, 0x5EE1_D820),
            (FpUnaryOp::Frsqrte, FpSize::S, 0x7EA1_D820),
            (FpUnaryOp::Frsqrte, FpSize::D, 0x7EE1_D820),
            (FpUnaryOp::Fcvtns, FpSize::S, 0x5E21_A820),
            (FpUnaryOp::Fcvtns, FpSize::D, 0x5E61_A820),
            (FpUnaryOp::Fcvtnu, FpSize::S, 0x7E21_A820),
            (FpUnaryOp::Fcvtnu, FpSize::D, 0x7E61_A820),
            (FpUnaryOp::Fcvtas, FpSize::S, 0x5E21_C820),
            (FpUnaryOp::Fcvtas, FpSize::D, 0x5E61_C820),
            (FpUnaryOp::Fcvtau, FpSize::S, 0x7E21_C820),
            (FpUnaryOp::Fcvtau, FpSize::D, 0x7E61_C820),
            (FpUnaryOp::Fcvtms, FpSize::S, 0x5E21_B820),
            (FpUnaryOp::Fcvtms, FpSize::D, 0x5E61_B820),
            (FpUnaryOp::Fcvtmu, FpSize::S, 0x7E21_B820),
            (FpUnaryOp::Fcvtmu, FpSize::D, 0x7E61_B820),
            (FpUnaryOp::Fcvtps, FpSize::S, 0x5EA1_A820),
            (FpUnaryOp::Fcvtps, FpSize::D, 0x5EE1_A820),
            (FpUnaryOp::Fcvtpu, FpSize::S, 0x7EA1_A820),
            (FpUnaryOp::Fcvtpu, FpSize::D, 0x7EE1_A820),
            (FpUnaryOp::Fcvtzs, FpSize::S, 0x5EA1_B820),
            (FpUnaryOp::Fcvtzs, FpSize::D, 0x5EE1_B820),
            (FpUnaryOp::Fcvtzu, FpSize::S, 0x7EA1_B820),
            (FpUnaryOp::Fcvtzu, FpSize::D, 0x7EE1_B820),
        ] {
            assert_eq!(
                encode(&A64Inst::FpUnary {
                    op,
                    size: sz,
                    rd: v0,
                    rn: v1,
                }),
                want,
                "scalar {op:?}.{sz:?} encoding mismatch"
            );
        }
        for (op, size, want) in [
            (FpBinOp::Frecps, FpSize::H, 0x5E42_3C20),
            (FpBinOp::Frecps, FpSize::S, 0x5E22_FC20),
            (FpBinOp::Frecps, FpSize::D, 0x5E62_FC20),
            (FpBinOp::Frsqrts, FpSize::H, 0x5EC2_3C20),
            (FpBinOp::Frsqrts, FpSize::S, 0x5EA2_FC20),
            (FpBinOp::Frsqrts, FpSize::D, 0x5EE2_FC20),
        ] {
            let inst = A64Inst::FpBinary { op, size, rd: v0, rn: v1, rm: v2 };
            assert_eq!(try_encode(&inst).unwrap(), want, "scalar {op:?}.{size:?}");
        }

        // End-to-end compile through inline_asm parser + regalloc + emitter for .2s, .4s, .2d & scalar.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![
                TypeId::V128_F32,
                TypeId::V128_F32,
                TypeId::V128_F64,
                TypeId::I64,
                TypeId::F32,
                TypeId::F64,
            ],
            vec![TypeId::I64],
            CallingConv::AppleAapcs64,
        );
        let fid = m.define_function("asm_neon_float_suite", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (pa, pb, pd, p64, pf32, pf64) = (
            f.params[0],
            f.params[1],
            f.params[2],
            f.params[3],
            f.params[4],
            f.params[5],
        );
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let v_4s = b
            .inline_asm(
                AsmData {
                    template: concat!(
                        "fmax {0:v}.4s, {1:v}.4s, {2:v}.4s\n",
                        "fmin {0:v}.4s, {0:v}.4s, {2:v}.4s\n",
                        "fmaxnm {0:v}.4s, {0:v}.4s, {2:v}.4s\n",
                        "fminnm {0:v}.4s, {0:v}.4s, {2:v}.4s\n",
                        "fmaxp {0:v}.4s, {0:v}.4s, {2:v}.4s\n",
                        "fminp {0:v}.4s, {0:v}.4s, {2:v}.4s\n",
                        "frintn {0:v}.4s, {0:v}.4s\n",
                        "frintm {0:v}.4s, {0:v}.4s\n",
                        "frintp {0:v}.4s, {0:v}.4s\n",
                        "frintz {0:v}.4s, {0:v}.4s\n",
                        "frinta {0:v}.4s, {0:v}.4s\n",
                        "frecpe {0:v}.4s, {0:v}.4s\n",
                        "frecps {0:v}.4s, {0:v}.4s, {2:v}.4s\n",
                        "frsqrte {0:v}.4s, {0:v}.4s\n",
                        "frsqrts {0:v}.4s, {0:v}.4s, {2:v}.4s\n",
                        "fcvtns {0:v}.4s, {0:v}.4s\n",
                        "scvtf {0:v}.4s, {0:v}.4s\n",
                        "fcvtnu {0:v}.4s, {0:v}.4s\n",
                        "ucvtf {0:v}.4s, {0:v}.4s\n",
                        "fcvtas {0:v}.4s, {0:v}.4s\n",
                        "fcvtau {0:v}.4s, {0:v}.4s\n",
                        "fcvtms {0:v}.4s, {0:v}.4s\n",
                        "fcvtmu {0:v}.4s, {0:v}.4s\n",
                        "fcvtps {0:v}.4s, {0:v}.4s\n",
                        "fcvtpu {0:v}.4s, {0:v}.4s\n",
                        "fcvtzs {0:v}.4s, {0:v}.4s\n",
                        "fcvtzu {0:v}.4s, {0:v}.4s\n",
                        "sshl {0:v}.4s, {0:v}.4s, {0:v}.4s\n",
                        "ushl {0:v}.4s, {0:v}.4s, {0:v}.4s"
                    )
                    .to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::V128_I32,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: pa,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: pb,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::V128_I32,
            )
            .unwrap();
        let v_2d = b
            .inline_asm(
                AsmData {
                    template: concat!(
                        "fmax {0:v}.2d, {1:v}.2d, {1:v}.2d\n",
                        "fmin {0:v}.2d, {0:v}.2d, {1:v}.2d\n",
                        "frintn {0:v}.2d, {0:v}.2d\n",
                        "frecpe {0:v}.2d, {0:v}.2d\n",
                        "frecps {0:v}.2d, {0:v}.2d, {1:v}.2d\n",
                        "frsqrte {0:v}.2d, {0:v}.2d\n",
                        "frsqrts {0:v}.2d, {0:v}.2d, {1:v}.2d\n",
                        "fcvtns {0:v}.2d, {0:v}.2d\n",
                        "sshl {0:v}.2d, {0:v}.2d, {0:v}.2d"
                    )
                    .to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::V128_I64,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: pd,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::V128_I64,
            )
            .unwrap();
        let v_2s = b
            .inline_asm(
                AsmData {
                    template: concat!(
                        "fmax {0:v}.2s, {1:v}.2s, {1:v}.2s\n",
                        "fmin {0:v}.2s, {0:v}.2s, {1:v}.2s\n",
                        "frintn {0:v}.2s, {0:v}.2s\n",
                        "frecpe {0:v}.2s, {0:v}.2s\n",
                        "frecps {0:v}.2s, {0:v}.2s, {1:v}.2s\n",
                        "frsqrte {0:v}.2s, {0:v}.2s\n",
                        "frsqrts {0:v}.2s, {0:v}.2s, {1:v}.2s\n",
                        "fcvtns {0:v}.2s, {0:v}.2s\n",
                        "fcvtzs {0:v}.2s, {0:v}.2s\n",
                        "sqxtn {0:v}.2s, {2:v}.2d\n",
                        "uqxtn {0:v}.4h, {3:v}.4s"
                    )
                    .to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::I64,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: p64,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: v_2d,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: v_4s,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::I64,
            )
            .unwrap();
        let sc_s = b
            .inline_asm(
                AsmData {
                    template: concat!(
                        "frecpe {0:s}, {1:s}\n",
                        "frecps {0:s}, {0:s}, {1:s}\n",
                        "frsqrte {0:s}, {0:s}\n",
                        "frsqrts {0:s}, {0:s}, {1:s}\n",
                        "fcvtns {0:s}, {0:s}"
                    )
                    .to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::I32,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: pf32,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::I32,
            )
            .unwrap();
        let sc_d = b
            .inline_asm(
                AsmData {
                    template: concat!(
                        "frecpe {0:d}, {1:d}\n",
                        "frecps {0:d}, {0:d}, {1:d}\n",
                        "frsqrte {0:d}, {0:d}\n",
                        "frsqrts {0:d}, {0:d}, {1:d}\n",
                        "fcvtns {0:d}, {0:d}"
                    )
                    .to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::I64,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: pf64,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::I64,
            )
            .unwrap();
        let sc_s64 = b.cast(Opcode::ZExt, sc_s, TypeId::I64);
        let sum0 = b.add(v_2s, sc_s64);
        let sum1 = b.add(sum0, sc_d);
        b.ret(&[sum1]);
        verify_module(&m).expect("neon float inline asm module must verify");

        let func_syms = [crate::enc::SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        let compiled =
            compile_module(&m, &ctx).expect("wz-arm64 must compile neon float inline asm suite");
        let ws: Vec<u32> = compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // Verify key instruction words were emitted (masking rd/rn/rm register fields).
        assert!(ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x4E20_F400), "missing fmax.4s");
        assert!(ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x4EA0_F400), "missing fmin.4s");
        assert!(ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x4E21_8800), "missing frintn.4s");
        assert!(ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x4E21_A800), "missing fcvtns.4s");
        assert!(ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x4EA1_B800), "missing fcvtzs.4s");
        assert!(ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x4EA1_D800), "missing frecpe.4s");
        assert!(ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x4E20_FC00), "missing frecps.4s");
        assert!(ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x6EA1_D800), "missing frsqrte.4s");
        assert!(ws.iter().any(|&w| (w & 0xFFE0_FC00) == 0x4EA0_FC00), "missing frsqrts.4s");
        assert!(ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x0E21_A800), "missing fcvtns.2s");
        assert!(ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x4E61_A800), "missing fcvtns.2d");
        assert!(ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x5EA1_D800), "missing scalar frecpe s");
        assert!(ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x5EE1_D800), "missing scalar frecpe d");
        assert!(ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x5E21_A800), "missing scalar fcvtns s");
        assert!(ws.iter().any(|&w| (w & 0xFFFF_FC00) == 0x5E61_A800), "missing scalar fcvtns d");
    }

    #[test]
    fn naked_function_emits_exact_asm_without_prologue_epilogue_or_brk() {
        use wz_ir::{AsmData, AsmOptions, FunctionBuilder, ModuleBuilder, verify_module};
        use wz_target::{CallingConv, TargetSpec};

        use crate::{ModuleCtx, compile_module};

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        // Include both pointer and narrow integer params to ensure naked lowering
        // emits zero parameter canonicalization (`zext_from`) instructions.
        let fid = mb.declare_function(
            "naked_fiber_switch",
            vec![TypeId::PTR, TypeId::I8],
            vec![],
            CallingConv::Naked,
        );
        let mut m = mb.finish();
        let f = m.defined_func_mut(fid).unwrap();
        let entry = f.create_block();
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(entry);
        let data = AsmData {
            template: "\
                .cfi_startproc simple\n\
                .cfi_def_cfa_offset 0\n\
                stp x29, x30, [sp, #-16]!\n\
                stp d8, d9, [sp, #-16]!\n\
                ldp d8, d9, [sp], #16\n\
                ldp x29, x30, [sp], #16\n\
                ret\n\
                .cfi_endproc"
                .into(),
            operands: Vec::new(),
            clobbers: Vec::new(),
            options: AsmOptions {
                noreturn: true,
                ..AsmOptions::default()
            },
        };
        let _ = b.inline_asm(data, TypeId::VOID);
        b.unreachable();
        verify_module(&m).expect("naked_asm module must verify");

        let func_syms = [crate::enc::SymRef(0)];
        let ctx = ModuleCtx {
            func_syms: &func_syms,
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            // Non-zero patchable_min_prefix must NOT inject NOPs or prologues into naked fns.
            patchable_min_prefix: 4,
            outline_size_opt: true,
        };
        let compiled = compile_module(&m, &ctx).expect("wz-arm64 must compile naked_asm function");
        let ws: Vec<u32> = compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(
            ws,
            vec![
                0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
                0x6DBF_27E8, // stp d8, d9, [sp, #-16]!
                0x6CC1_27E8, // ldp d8, d9, [sp], #16
                0xA8C1_7BFD, // ldp x29, x30, [sp], #16
                0xD65F_03C0, // ret
            ],
            "naked function must emit exact body with zero prologue/epilogue/NOP/brk"
        );
    }

    #[test]
    fn word_const_expr_fcmla_and_fp16_indexed_fmla_match_clang() {
        use super::{
            A64Inst, ArgSlot, AsmStep, ParsedStmt, PhysVReg, VecMod, parse_statement, try_encode,
        };
        let slots = [
            ArgSlot::Vec { op_idx: 0, default_mod: VecMod::V },
            ArgSlot::Vec { op_idx: 1, default_mod: VecMod::V },
            ArgSlot::Vec { op_idx: 2, default_mod: VecMod::V },
            ArgSlot::Const(12),
        ];
        // 1. Apple AMX `.word` constant expressions (from gemm-common)
        assert_eq!(
            parse_statement(".word (0x201000 + (17 << 5) + 0)", &slots).unwrap(),
            ParsedStmt::Step(AsmStep::Raw(A64Inst::RawWord(0x0020_1220)))
        );
        assert_eq!(
            parse_statement(".word (0x201000 + (17 << 5) + 1)", &slots).unwrap(),
            ParsedStmt::Step(AsmStep::Raw(A64Inst::RawWord(0x0020_1221)))
        );
        assert_eq!(
            parse_statement(".word (0x201000 + ({3} << 5))", &slots).unwrap(),
            ParsedStmt::Step(AsmStep::Raw(A64Inst::RawWord(0x0020_1180)))
        );

        let enc_raw = |stmt: &str, rd: u32, rn: u32, rm: u32| -> u32 {
            match parse_statement(stmt, &slots).unwrap() {
                ParsedStmt::Step(AsmStep::RawVec3 { base_word, .. }) => {
                    base_word | (rm << 16) | (rn << 5) | rd
                }
                ParsedStmt::Step(AsmStep::VecBin(op, arr, _, _, _)) => {
                    try_encode(&A64Inst::vec(
                        op,
                        arr,
                        PhysVReg::new(rd as u8),
                        PhysVReg::new(rn as u8),
                        PhysVReg::new(rm as u8),
                    ))
                    .unwrap()
                }
                ParsedStmt::Step(AsmStep::VecIndexed(op, arr, _, _, _, index)) => {
                    try_encode(&A64Inst::VecIndexed {
                        op,
                        arr,
                        rd: PhysVReg::new(rd as u8),
                        rn: PhysVReg::new(rn as u8),
                        rm: PhysVReg::new(rm as u8),
                        index,
                    })
                    .unwrap()
                }
                other => panic!("unexpected step for `{stmt}`: {other:?}"),
            }
        };

        // 2. Dynamic-slot `fcmla` & `fcadd` (bare & `#`-prefixed rotations, vector & indexed)
        assert_eq!(enc_raw("fcmla ${0:v}.4s, ${1:v}.4s, ${2:v}.4s, 0", 0, 1, 2), 0x6E82_C420);
        assert_eq!(enc_raw("fcmla ${0:v}.4s, ${1:v}.4s, ${2:v}.4s, 90", 0, 1, 2), 0x6E82_CC20);
        assert_eq!(enc_raw("fcmla ${0:v}.4s, ${1:v}.4s, ${2:v}.4s, 180", 0, 1, 2), 0x6E82_D420);
        assert_eq!(enc_raw("fcmla ${0:v}.4s, ${1:v}.4s, ${2:v}.4s, 270", 0, 1, 2), 0x6E82_DC20);
        assert_eq!(enc_raw("fcmla ${0:v}.2d, ${1:v}.2d, ${2:v}.2d, 0", 0, 1, 2), 0x6EC2_C420);
        assert_eq!(enc_raw("fcmla ${0:v}.2d, ${1:v}.2d, ${2:v}.2d, #90", 0, 1, 2), 0x6EC2_CC20);
        assert_eq!(enc_raw("fcmla ${0:v}.2d, ${1:v}.2d, ${2:v}.2d, 270", 0, 1, 2), 0x6EC2_DC20);
        assert_eq!(enc_raw("fcmla ${0:v}.8h, ${1:v}.8h, ${2:v}.8h, 90", 0, 1, 2), 0x6E42_CC20);
        assert_eq!(enc_raw("fcmla ${0:v}.4h, ${1:v}.4h, ${2:v}.4h, 180", 0, 1, 2), 0x2E42_D420);
        assert_eq!(enc_raw("fcmla ${0:v}.4h, ${1:v}.4h, ${2:v}.h[1], 90", 0, 1, 2), 0x2F62_3020);
        assert_eq!(enc_raw("fcmla ${0:v}.8h, ${1:v}.8h, ${2:v}.h[3], 270", 0, 1, 2), 0x6F62_7820);
        assert_eq!(enc_raw("fcmla ${0:v}.4s, ${1:v}.4s, ${2:v}.s[1], 270", 0, 1, 2), 0x6F82_7820);
        assert_eq!(enc_raw("fcadd ${0:v}.4s, ${1:v}.4s, ${2:v}.4s, #90", 0, 1, 2), 0x6E82_E420);
        assert_eq!(enc_raw("fcadd ${0:v}.2d, ${1:v}.2d, ${2:v}.2d, 270", 0, 1, 2), 0x6EC2_F420);

        // 3. FP16 vector + indexed `fadd`/`fmul`/`fmla`/`fmls`/`fmulx`
        assert_eq!(enc_raw("fadd ${0:v}.8h, ${1:v}.8h, ${2:v}.8h", 0, 1, 2), 0x4E42_1420);
        assert_eq!(enc_raw("fmul ${0:v}.8h, ${1:v}.8h, ${2:v}.8h", 0, 1, 2), 0x6E42_1C20);
        assert_eq!(enc_raw("fmla ${0:v}.8h, ${1:v}.8h, ${2:v}.8h", 0, 1, 2), 0x4E42_0C20);
        assert_eq!(enc_raw("fmla ${0:v}.4h, ${1:v}.4h, ${2:v}.4h", 0, 1, 2), 0x0E42_0C20);
        assert_eq!(enc_raw("fmls ${0:v}.8h, ${1:v}.8h, ${2:v}.8h", 0, 1, 2), 0x4EC2_0C20);
        assert_eq!(enc_raw("fmla ${0:v}.8h, ${1:v}.8h, ${2:v}.h[0]", 0, 1, 2), 0x4F02_1020);
        assert_eq!(enc_raw("fmla ${0:v}.8h, ${1:v}.8h, ${2:v}.h[1]", 0, 1, 2), 0x4F12_1020);
        assert_eq!(enc_raw("fmla ${0:v}.8h, ${1:v}.8h, ${2:v}.h[4]", 0, 1, 2), 0x4F02_1820);
        assert_eq!(enc_raw("fmla ${0:v}.8h, ${1:v}.8h, ${2:v}.h[7]", 0, 1, 2), 0x4F32_1820);
        assert_eq!(enc_raw("fmla ${0:v}.4h, ${1:v}.4h, ${2:v}.h[3]", 0, 1, 2), 0x0F32_1020);
        assert_eq!(enc_raw("fmls ${0:v}.8h, ${1:v}.8h, ${2:v}.h[5]", 0, 1, 2), 0x4F12_5820);
        assert_eq!(enc_raw("fmul ${0:v}.8h, ${1:v}.8h, ${2:v}.h[2]", 0, 1, 2), 0x4F22_9020);
        assert_eq!(enc_raw("fmulx ${0:v}.8h, ${1:v}.8h, ${2:v}.h[6]", 0, 1, 2), 0x6F22_9820);
        assert_eq!(enc_raw("fmla ${0:v}.4s, ${1:v}.4s, ${2:v}.s[0]", 0, 1, 2), 0x4F82_1020);
        assert_eq!(enc_raw("fmla ${0:v}.4s, ${1:v}.4s, ${2:v}.s[3]", 0, 1, 2), 0x4FA2_1820);
        assert_eq!(enc_raw("fmla ${0:v}.2s, ${1:v}.2s, ${2:v}.s[1]", 0, 1, 2), 0x0FA2_1020);
        assert_eq!(enc_raw("fmla ${0:v}.2d, ${1:v}.2d, ${2:v}.d[0]", 0, 1, 2), 0x4FC2_1020);
        assert_eq!(enc_raw("fmla ${0:v}.2d, ${1:v}.2d, ${2:v}.d[1]", 0, 1, 2), 0x4FC2_1820);
        assert_eq!(enc_raw("fmls ${0:v}.4s, ${1:v}.4s, ${2:v}.s[2]", 0, 1, 2), 0x4F82_5820);
        assert_eq!(enc_raw("fmul ${0:v}.4s, ${1:v}.4s, ${2:v}.s[1]", 0, 1, 2), 0x4FA2_9020);
        assert_eq!(enc_raw("fmul ${0:v}.2d, ${1:v}.2d, ${2:v}.d[1]", 0, 1, 2), 0x4FC2_9820);
        // Reject v16..v31 in 4-bit indexed .h operand
        assert!(parse_statement("fmla v0.8h, v1.8h, v16.h[0]", &slots).is_err());
    }

    #[test]
    fn neon_indexed_element_and_dup_encodings_match_clang() {
        use super::parse_template_for_test;
        use crate::enc::{A64Inst, try_encode};
        use crate::vcode::{AsmFpr, AsmStep};

        let encode_step = |stmt: &str| -> u32 {
            let steps = parse_template_for_test(stmt)
                .unwrap_or_else(|e| panic!("failed to parse `{stmt}`: {e:?}"));
            assert_eq!(steps.len(), 1, "expected 1 step for `{stmt}`");
            match steps[0] {
                AsmStep::VecIndexed(
                    op,
                    arr,
                    AsmFpr::Fixed(rd),
                    AsmFpr::Fixed(rn),
                    AsmFpr::Fixed(rm),
                    index,
                ) => try_encode(&A64Inst::VecIndexed {
                    op,
                    arr,
                    rd,
                    rn,
                    rm,
                    index,
                })
                .unwrap_or_else(|e| panic!("failed to encode `{stmt}`: {e:?}")),
                AsmStep::VecDupElem(arr, AsmFpr::Fixed(rd), AsmFpr::Fixed(rn), index) => {
                    try_encode(&A64Inst::VecDupElement {
                        arr,
                        rd,
                        rn,
                        index,
                    })
                    .unwrap_or_else(|e| panic!("failed to encode `{stmt}`: {e:?}"))
                }
                AsmStep::VecShiftImm(op, arr, AsmFpr::Fixed(rd), AsmFpr::Fixed(rn), shift) => {
                    try_encode(&A64Inst::VecShiftImm {
                        op,
                        arr,
                        rd,
                        rn,
                        shift,
                    })
                    .unwrap_or_else(|e| panic!("failed to encode `{stmt}`: {e:?}"))
                }
                ref other => panic!("unexpected step for `{stmt}`: {other:?}"),
            }
        };

        // All 38 words verified verbatim against `clang -target arm64-apple-darwin` + `objdump -d`.
        let cases: &[(&str, u32)] = &[
            ("sqdmulh v5.4h, v13.4h, v11.h[5]", 0x0f5b_c9a5),
            ("sqdmulh v5.8h, v13.8h, v11.h[6]", 0x4f6b_c9a5),
            ("sqdmulh v5.2s, v13.2s, v29.s[3]", 0x0fbd_c9a5),
            ("sqdmulh v5.4s, v13.4s, v29.s[1]", 0x4fbd_c1a5),
            ("sqrdmulh v5.4h, v13.4h, v11.h[5]", 0x0f5b_d9a5),
            ("sqrdmulh v5.8h, v13.8h, v11.h[6]", 0x4f6b_d9a5),
            ("sqrdmulh v5.2s, v13.2s, v29.s[3]", 0x0fbd_d9a5),
            ("sqrdmulh v5.4s, v13.4s, v29.s[1]", 0x4fbd_d1a5),
            ("mul v5.4h, v13.4h, v11.h[5]", 0x0f5b_89a5),
            ("mul v5.8h, v13.8h, v11.h[6]", 0x4f6b_89a5),
            ("mul v5.2s, v13.2s, v29.s[3]", 0x0fbd_89a5),
            ("mul v5.4s, v13.4s, v29.s[1]", 0x4fbd_81a5),
            ("mla v5.4h, v13.4h, v11.h[5]", 0x2f5b_09a5),
            ("mla v5.8h, v13.8h, v11.h[6]", 0x6f6b_09a5),
            ("mla v5.2s, v13.2s, v29.s[3]", 0x2fbd_09a5),
            ("mla v5.4s, v13.4s, v29.s[1]", 0x6fbd_01a5),
            ("mls v5.4h, v13.4h, v11.h[5]", 0x2f5b_49a5),
            ("mls v5.8h, v13.8h, v11.h[6]", 0x6f6b_49a5),
            ("mls v5.2s, v13.2s, v29.s[3]", 0x2fbd_49a5),
            ("mls v5.4s, v13.4s, v29.s[1]", 0x6fbd_41a5),
            ("fmul v5.2s, v13.2s, v29.s[3]", 0x0fbd_99a5),
            ("fmul v5.4s, v13.4s, v29.s[1]", 0x4fbd_91a5),
            ("fmul v5.2d, v13.2d, v29.d[1]", 0x4fdd_99a5),
            ("fmla v5.2s, v13.2s, v29.s[3]", 0x0fbd_19a5),
            ("fmla v5.4s, v13.4s, v29.s[1]", 0x4fbd_11a5),
            ("fmla v5.2d, v13.2d, v29.d[1]", 0x4fdd_19a5),
            ("fmls v5.2s, v13.2s, v29.s[3]", 0x0fbd_59a5),
            ("fmls v5.4s, v13.4s, v29.s[1]", 0x4fbd_51a5),
            ("fmls v5.2d, v13.2d, v29.d[1]", 0x4fdd_59a5),
            ("dup v5.8b, v29.b[11]", 0x0e17_07a5),
            ("dup v5.16b, v29.b[11]", 0x4e17_07a5),
            ("dup v5.4h, v29.h[5]", 0x0e16_07a5),
            ("dup v5.8h, v29.h[5]", 0x4e16_07a5),
            ("dup v5.2s, v29.s[3]", 0x0e1c_07a5),
            ("dup v5.4s, v29.s[3]", 0x4e1c_07a5),
            ("dup v5.2d, v29.d[1]", 0x4e18_07a5),
            ("ushr v5.4s, v13.4s, #13", 0x6f33_05a5),
            ("sshr v5.2s, v13.2s, #7", 0x0f39_05a5),
        ];
        for &(stmt, want) in cases {
            let got = encode_step(stmt);
            assert_eq!(got, want, "encoding mismatch for `{stmt}`: got {got:#010x}, want {want:#010x}");
        }

        // Halfword indexed forms MUST fail closed for `rm >= 16`.
        for bad in [
            "sqdmulh v5.4h, v13.4h, v16.h[0]",
            "sqrdmulh v5.8h, v13.8h, v20.h[3]",
            "mul v5.4h, v13.4h, v31.h[7]",
            "mla v5.8h, v13.8h, v16.h[1]",
            "mls v5.4h, v13.4h, v29.h[2]",
            "sqdmulh v5.4h, v13.4h, v11.h[8]",
            "mul v5.4s, v13.4s, v11.s[4]",
            "fmul v5.2d, v13.2d, v11.d[2]",
            "dup v5.16b, v11.b[16]",
        ] {
            assert!(
                parse_template_for_test(bad).is_err(),
                "expected `{bad}` to fail closed"
            );
        }

        // End-to-end compile using `${N:v}` templates with `vreg_low16` for `.h[i]` and `vreg` for `.s[i]`.
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut m = Module::new(target);
        let sig = Signature::new(
            vec![TypeId::V128_I32, TypeId::V128_I16, TypeId::V128_I16],
            vec![TypeId::V128_I32],
            CallingConv::AppleAapcs64,
        );
        let fid = m.define_function("asm_indexed_neon_templates", sig, None);
        let f = m.defined_func_mut(fid).unwrap();
        let bb = f.create_block();
        let (ps, ph, pk) = (f.params[0], f.params[1], f.params[2]);
        let mut b = FunctionBuilder::new(f);
        b.switch_to_block(bb);
        let out_v = b
            .inline_asm(
                AsmData {
                    template: concat!(
                        "sqdmulh ${0:v}.4s, ${1:v}.4s, ${1:v}.s[2]\n",
                        "sqrdmulh ${0:v}.8h, ${2:v}.8h, ${3:v}.h[5]\n",
                        "mla ${0:v}.4s, ${1:v}.4s, ${1:v}.s[0]\n",
                        "dup ${0:v}.4s, ${1:v}.s[3]\n"
                    )
                    .to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::V128_I32,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: ps,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: ph,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg_low16".to_owned(),
                            value: pk,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::V128_I32,
            )
            .unwrap();
        b.ret(&[out_v]);
        verify_module(&m).expect("indexed neon template module must verify");
        let ctx = ModuleCtx {
            func_syms: &[crate::enc::SymRef(0)],
            data_syms: &[],
            extern_data: &[],
            first_free_sym: 1,
            pic: true,
            emit_debug: false,
            verify_regalloc: true,
            force_dwarf_unwind: false,
            patchable_min_prefix: 0,
            outline_size_opt: false,
        };
        compile_module(&m, &ctx).expect("wz-arm64 must compile indexed NEON templates");

        // Negative guard: unrestricted `vreg` on `.h[idx]` must fail closed in `lower_inline_asm`.
        let mut bad_m = Module::new(target);
        let bad_sig = Signature::new(
            vec![TypeId::V128_I16, TypeId::V128_I16],
            vec![TypeId::V128_I16],
            CallingConv::AppleAapcs64,
        );
        let bad_fid = bad_m.define_function("asm_indexed_h_unrestricted", bad_sig, None);
        let bad_f = bad_m.defined_func_mut(bad_fid).unwrap();
        let bad_bb = bad_f.create_block();
        let (bh0, bh1) = (bad_f.params[0], bad_f.params[1]);
        let mut bad_b = FunctionBuilder::new(bad_f);
        bad_b.switch_to_block(bad_bb);
        let bad_out = bad_b
            .inline_asm(
                AsmData {
                    template: "sqdmulh ${0:v}.8h, ${1:v}.8h, ${2:v}.h[0]".to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::V128_I16,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: bh0,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: bh1,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions::default(),
                },
                TypeId::V128_I16,
            )
            .unwrap();
        bad_b.ret(&[bad_out]);
        assert!(
            compile_module(&bad_m, &ctx).is_err(),
            "unrestricted vreg on `.h[idx]` must fail closed"
        );

        // `"vreg_low16"` produces valid clang-verified `sqdmulh.8h` and `mla.8h` encodings.
        let mut lo_m = Module::new(target);
        let lo_sig = Signature::new(
            vec![TypeId::V128_I16, TypeId::V128_I16],
            vec![TypeId::V128_I16],
            CallingConv::AppleAapcs64,
        );
        let lo_fid = lo_m.define_function("asm_vreg_low16_h6", lo_sig, None);
        let lo_f = lo_m.defined_func_mut(lo_fid).unwrap();
        let lo_bb = lo_f.create_block();
        let (lh0, lh1) = (lo_f.params[0], lo_f.params[1]);
        let mut lo_b = FunctionBuilder::new(lo_f);
        lo_b.switch_to_block(lo_bb);
        let lo_out = lo_b
            .inline_asm(
                AsmData {
                    template: concat!(
                        "sqdmulh ${0:v}.8h, ${1:v}.8h, ${2:v}.h[6]\n",
                        "mla ${0:v}.8h, ${1:v}.8h, ${2:v}.h[6]"
                    )
                    .to_owned(),
                    operands: vec![
                        AsmOperandKind::LateOut {
                            constraint: "vreg".to_owned(),
                            ty: TypeId::V128_I16,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg".to_owned(),
                            value: lh0,
                        },
                        AsmOperandKind::In {
                            constraint: "vreg_low16".to_owned(),
                            value: lh1,
                        },
                    ],
                    clobbers: Vec::new(),
                    options: AsmOptions {
                        pure_asm: true,
                        nomem: true,
                        nostack: true,
                        preserves_flags: true,
                        ..AsmOptions::default()
                    },
                },
                TypeId::V128_I16,
            )
            .unwrap();
        lo_b.ret(&[lo_out]);
        verify_module(&lo_m).expect("vreg_low16 inline asm module must verify");
        let lo_compiled =
            compile_module(&lo_m, &ctx).expect("wz-arm64 must compile vreg_low16 inline asm");
        let lo_ws: Vec<u32> = lo_compiled.functions[0]
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // Mask Rd/Rn/Rm[3:0] (index=6 keeps H=1, L=1, M=0); Rm[3:0] encodes v0..=v15.
        assert!(
            lo_ws.iter().any(|&w| (w & 0xFFF0_FC00) == 0x4F60_C800),
            "missing valid sqdmulh.8h [6] with vreg_low16: {lo_ws:#x?}"
        );
        assert!(
            lo_ws.iter().any(|&w| (w & 0xFFF0_FC00) == 0x6F60_0800),
            "missing valid mla.8h [6] with vreg_low16: {lo_ws:#x?}"
        );
    }
}
